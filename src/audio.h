#pragma once

// miniaudio single-header — public domain / MIT0 license
// Include the miniaudio header. Define MINIAUDIO_IMPLEMENTATION in audio.cpp
// before including this header to get the implementation.

#include "miniaudio.h"

// Global no-audio flag (set from --no-audio command-line flag)
extern bool g_no_audio;

// Audio engine state
typedef struct {
    ma_engine engine;
    bool initialized;
} AudioEngine;

// Public API
bool audio_init(AudioEngine* engine);
void audio_shutdown(AudioEngine* engine);
void audio_play(AudioEngine* engine, int snd_type); // 0=fire, 1=hit_enemy, 2=enemy_death, 3=enemy_respawn, 4=player_hit, 5=win, 6=lose
