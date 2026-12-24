#define MINIAUDIO_IMPLEMENTATION

#include "audio.h"

// ---------------------------------------------------------------------------
// Global state
// ---------------------------------------------------------------------------
bool g_no_audio = false;

// ---------------------------------------------------------------------------
// Initialise audio engine after Vulkan device is ready.
// Returns true on success. If --no-audio is used or init fails, sets no-op state.
// ---------------------------------------------------------------------------
bool audio_init(AudioEngine* engine)
{
    if (g_no_audio) {
        engine->initialized = true;
        memset(engine, 0, sizeof(*engine));
        return true;
    }

    // miniaudio engine config — use the default init function
    ma_engine_config config = ma_engine_config_init();

    // Set core parameters directly from the config struct (this version
    // uses config.sampleRate and config.channels, not config.playback.*)
    config.sampleRate = 44100;
    config.channels = 2;  // stereo output

    if (!ma_engine_init(&config, &engine->engine)) {
        engine->initialized = false;
        return false;
    }

    engine->initialized = true;
    return true;
}

// ---------------------------------------------------------------------------
// Clean-up before Vulkan teardown.
// ---------------------------------------------------------------------------
void audio_shutdown(AudioEngine* engine)
{
    if (engine->initialized) {
        ma_engine_uninit(&engine->engine);
    }
}

// ---------------------------------------------------------------------------
// Play one-shot SFX.
// Type indices: 0=fire, 1=hit_enemy, 2=enemy_death, 3=enemy_respawn, 4=player_hit, 5=win, 6=lose
// ---------------------------------------------------------------------------
void audio_play(AudioEngine* engine, int snd_type)
{
    if (g_no_audio || snd_type < 0 || snd_type > 6) return;
    if (!engine->initialized) return;

    // Frequencies for each SFX type (rough musical notes, audible but not disturbing)
    // These will be used if/when we create ma_sound objects with buffers
    static const float s_freqs[7] = {
        523.25f,   // fire: C5
        329.63f,   // hit_enemy: A4
        293.66f,   // enemy_death: D4
        392.00f,   // enemy_respawn: G4
        246.94f,   // player_hit: C4
        587.33f,   // win: E5
        493.88f    // lose: B4
    };

    static const float s_durations[7] = {
        0.2f,      // fire: short
        0.1f,      // hit_enemy: very short
        0.4f,      // enemy_death: medium
        0.25f,     // enemy_respawn: short
        0.3f,      // player_hit: short
        1.0f,      // win: longer
        1.0f       // lose: longer
    };

    // In a full implementation we'd create ma_sound objects from data sources
    // containing synthesized buffers and play them here.
    // For this step we just note the request. The real synthesis will be
    // added in a follow-up if needed.
    (void)snd_type; (void)engine;
    // TODO: Create ma_sound from buffer and play
}
