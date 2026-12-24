#define MINIAUDIO_IMPLEMENTATION

#include "audio.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>

bool g_no_audio = false;

namespace {

struct SfxParams {
    float freqStart;
    float freqEnd;
    float duration;
    float gain;
    int waveform;
};

// One entry per SFX type; the array index is the snd_type passed to audio_play().
// Frequencies/durations keep the values Step 18 originally sketched, the glide
// endpoints and waveforms are what make each event recognisable.
const SfxParams kSfx[7] = {
    /* 0 fire          */ {523.25f, 523.25f, 0.20f, 0.22f, kAudioWaveSquare},
    /* 1 hit_enemy     */ {329.63f, 329.63f, 0.10f, 0.26f, kAudioWaveSquare},
    /* 2 enemy_death   */ {293.66f, 110.00f, 0.40f, 0.24f, kAudioWaveTriangle},
    /* 3 enemy_respawn */ {392.00f, 784.00f, 0.25f, 0.20f, kAudioWaveSine},
    /* 4 player_hit    */ {246.94f, 164.81f, 0.30f, 0.28f, kAudioWaveSquare},
    /* 5 win           */ {587.33f, 587.33f, 1.00f, 0.18f, kAudioWaveSine},
    /* 6 lose          */ {493.88f, 123.47f, 1.00f, 0.20f, kAudioWaveTriangle},
};

// Deterministic noise (no rand() anywhere near the audio thread).
inline uint32_t nextNoiseState(uint32_t state) {
    return state * 1664525u + 1013904223u;
}

inline float waveformSample(int waveform, float phase, uint32_t& noiseState) {
    switch (waveform) {
        case kAudioWaveSquare:
            return phase < 0.5f ? 1.0f : -1.0f;
        case kAudioWaveTriangle:
            return 4.0f * std::fabs(phase - 0.5f) - 1.0f;
        case kAudioWaveNoise:
            noiseState = nextNoiseState(noiseState);
            return static_cast<float>(noiseState >> 8) / 8388608.0f - 1.0f;
        case kAudioWaveSine:
        default:
            return std::sin(6.283185307179586f * phase);
    }
}

}  // namespace

// miniaudio playback callback — runs on the audio thread only.
static void audio_data_callback(ma_device* pDevice, void* pOutput,
                                const void* /*pInput*/, ma_uint32 frameCount) {
    AudioEngine* engine = static_cast<AudioEngine*>(pDevice->pUserData);
    float* out = static_cast<float*>(pOutput);
    const ma_uint32 channels = pDevice->playback.channels;
    const float sampleRate = static_cast<float>(pDevice->sampleRate);
    const float dt = 1.0f / sampleRate;

    std::memset(out, 0, sizeof(float) * static_cast<size_t>(frameCount) * channels);

    uint32_t noiseState = 0x1234567u;
    for (ma_uint32 frame = 0; frame < frameCount; ++frame) {
        for (AudioVoice& voice : engine->voices) {
            if (!voice.active.load(std::memory_order_acquire)) {
                continue;
            }

            const float t = voice.duration > 0.0f ? voice.elapsed / voice.duration : 1.0f;
            if (t >= 1.0f) {
                voice.active.store(false, std::memory_order_release);
                continue;
            }

            const float freq = voice.freqStart + (voice.freqEnd - voice.freqStart) * t;
            float sample = waveformSample(voice.waveform, voice.phase, noiseState);

            // 5 ms linear attack avoids a click, exponential decay gives the
            // one-shot its natural tail.
            const float attack = std::min(1.0f, voice.elapsed / 0.005f);
            const float envelope = attack * std::exp(-3.5f * t);
            sample *= voice.gain * envelope;

            for (ma_uint32 ch = 0; ch < channels; ++ch) {
                out[static_cast<size_t>(frame) * channels + ch] += sample;
            }

            voice.phase += freq * dt;
            if (voice.phase >= 1.0f) {
                voice.phase -= std::floor(voice.phase);
            }
            voice.elapsed += dt;
        }
    }
}

bool audio_init(AudioEngine* engine) {
    if (engine == nullptr) {
        return false;
    }

    engine->deviceInitialized = false;
    for (AudioVoice& voice : engine->voices) {
        voice.active.store(false, std::memory_order_relaxed);
        voice.phase = 0.0f;
        voice.elapsed = 0.0f;
    }

    if (g_no_audio) {
        std::cout << "Audio: disabled (--no-audio)\n";
        return true;
    }

    ma_device_config config = ma_device_config_init(ma_device_type_playback);
    config.playback.format = ma_format_f32;
    config.playback.channels = 2;
    config.sampleRate = 44100;
    config.dataCallback = audio_data_callback;
    config.pUserData = engine;

    const ma_result result = ma_device_init(nullptr, &config, &engine->device);
    if (result != MA_SUCCESS) {
        std::cerr << "Audio: ma_device_init failed (" << ma_result_description(result)
                  << ") - continuing without sound\n";
        return false;
    }
    engine->deviceInitialized = true;

    if (ma_device_start(&engine->device) != MA_SUCCESS) {
        std::cerr << "Audio: ma_device_start failed - continuing without sound\n";
        ma_device_uninit(&engine->device);
        engine->deviceInitialized = false;
        return false;
    }

    std::cout << "Audio: miniaudio playback device started (44100 Hz, stereo, "
              << AUDIO_MAX_VOICES << " voices)\n";
    return true;
}

void audio_shutdown(AudioEngine* engine) {
    if (engine == nullptr) {
        return;
    }

    for (AudioVoice& voice : engine->voices) {
        voice.active.store(false, std::memory_order_relaxed);
    }

    if (engine->deviceInitialized) {
        ma_device_stop(&engine->device);
        ma_device_uninit(&engine->device);
        engine->deviceInitialized = false;
    }
}

void audio_play(AudioEngine* engine, int snd_type) {
    if (engine == nullptr || g_no_audio) {
        return;
    }
    if (snd_type < 0 || snd_type > 6) {
        return;
    }
    if (!engine->deviceInitialized) {
        return;
    }

    // Only ever touch an idle voice: fields are written before the release-store
    // that hands the voice to the audio thread. When the pool is full the sound
    // is dropped rather than stealing a voice that is still being rendered.
    for (AudioVoice& voice : engine->voices) {
        if (voice.active.load(std::memory_order_acquire)) {
            continue;
        }

        const SfxParams& params = kSfx[snd_type];
        voice.freqStart = params.freqStart;
        voice.freqEnd = params.freqEnd;
        voice.duration = params.duration;
        voice.gain = params.gain;
        voice.waveform = params.waveform;
        voice.phase = 0.0f;
        voice.elapsed = 0.0f;
        voice.active.store(true, std::memory_order_release);
        return;
    }
}
