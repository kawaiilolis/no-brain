#pragma once

// Step 18: procedural SFX on top of miniaudio (single-header, public domain / MIT0).
//
// The engine owns one playback device plus a small pool of one-shot voices.
// audio_play() only *arms* a voice; the miniaudio audio thread performs the
// actual synthesis, so no DSP work ever runs on the render/recording threads.

#include "miniaudio.h"

#include <atomic>

// Simultaneous one-shot voices. Events are sparse (fire is cooldown-limited),
// so this is comfortably more than the game needs.
#ifndef AUDIO_MAX_VOICES
#define AUDIO_MAX_VOICES 8
#endif

// Waveform selectors for a voice.
enum AudioWaveform {
    kAudioWaveSine = 0,
    kAudioWaveSquare = 1,
    kAudioWaveTriangle = 2,
    kAudioWaveNoise = 3,
};

// Global no-audio flag. Set from the --no-audio command-line flag *before*
// audio_init() runs; audio_play() also checks it as a second guard.
extern bool g_no_audio;

// One-shot voice. `active` is the only field touched from both threads:
//   - game thread: write the parameters, then release-store active = true
//   - audio thread: acquire-load active, synthesize, release-store active = false
// The remaining fields are only written while the voice is inactive, so the
// release/acquire pair on `active` is enough to order them.
struct AudioVoice {
    std::atomic<bool> active{false};
    float phase = 0.0f;       // oscillator phase in [0, 1)
    float elapsed = 0.0f;     // seconds played so far
    float freqStart = 440.0f; // Hz at t = 0
    float freqEnd = 440.0f;   // Hz at t = duration (glide)
    float duration = 0.2f;    // seconds
    float gain = 0.25f;       // 0..1 peak level
    int waveform = kAudioWaveSine;
};

typedef struct {
    ma_device device;
    bool deviceInitialized;
    AudioVoice voices[AUDIO_MAX_VOICES];
} AudioEngine;

// Public API
bool audio_init(AudioEngine* engine);
void audio_shutdown(AudioEngine* engine);
void audio_play(AudioEngine* engine, int snd_type);  // 0=fire, 1=hit_enemy, 2=enemy_death, 3=enemy_respawn, 4=player_hit, 5=win, 6=lose
