#ifndef POKKA_FFI_H
#define POKKA_FFI_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct PokkaHandle PokkaHandle;

/*
 * Streaming audio chunk callback.
 * Invoked synchronously on the calling thread with mono 24 kHz float32 samples in [-1, 1].
 * Return false to abort synthesis immediately (barge-in cancel).
 */
typedef bool (*PokkaAudioCallback)(const float* pcm, size_t n_samples, void* user_data);

const char* pokka_version(void);

PokkaHandle* pokka_new(const char* model_dir, int cpu_threads, char** err_out);
void pokka_free(PokkaHandle* handle);
void pokka_free_string(char* str);

const char* pokka_last_error(const PokkaHandle* handle);
int pokka_sample_rate(const PokkaHandle* handle);
char* pokka_model_version(const PokkaHandle* handle);
bool pokka_has_mimi_encoder(const PokkaHandle* handle);
char* pokka_voices_json(const PokkaHandle* handle);

bool pokka_add_voice_safetensors(
    PokkaHandle* handle,
    const char* voice_id,
    const char* safetensors_path
);

/*
 * Encodes a reference WAV (24 kHz or auto-resampled mono, clipped to 10 s) into a
 * Pokka voice_latents .safetensors file using the bundle's Mimi encoder, and registers
 * voice_id on the live handle.
 */
bool pokka_encode_voice_wav(
    PokkaHandle* handle,
    const char* voice_id,
    const char* wav_path,
    const char* out_safetensors_path
);

/*
 * Synthesizes text (and optional Japanese accented katakana reading string using ' and /)
 * and streams 24 kHz float32 PCM chunks to cb.
 */
bool pokka_speak_stream(
    PokkaHandle* handle,
    const char* text,
    const char* ja_reading,
    const char* lang,
    const char* variety,
    const char* voice_id,
    float temp,
    int chunk_frames,
    uint64_t seed,
    PokkaAudioCallback cb,
    void* user_data
);

#ifdef __cplusplus
}
#endif

#endif /* POKKA_FFI_H */
