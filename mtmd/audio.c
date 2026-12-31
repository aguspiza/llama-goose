// miniaudio behind mtmd's audio decoding (mtmd-helper.cpp's
// decode_audio_from_buf): WAV, MP3 and FLAC as mono f32 samples at the
// model's rate, through miniaudio's own resampler, as llama.cpp's build
// configures it.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define MINIAUDIO_IMPLEMENTATION
#define MA_NO_ENCODING
#define MA_NO_DEVICE_IO
#define MA_NO_RESOURCE_MANAGER
#define MA_NO_NODE_GRAPH
#define MA_NO_ENGINE
#define MA_NO_GENERATION
#define MA_API static
#include "miniaudio/miniaudio.h"

typedef struct { const unsigned char * data; int64_t len; } lg_text;
typedef struct { float * data; int64_t len; } lg_fbuf;

static float * decoded = NULL;
static int64_t n_decoded = 0;

// The samples of the audio file in buf, decoded and kept for mtmd_audio_take:
// their number (the decoder's length, the frames it did not read zero), -1
// if it cannot be decoded.
int64_t mtmd_audio_decode(lg_text buf, int64_t sample_rate) {
    free(decoded);
    decoded = NULL;
    n_decoded = 0;
    ma_decoder_config cfg = ma_decoder_config_init(ma_format_f32, 1, (ma_uint32) sample_rate);
    ma_decoder dec;
    if (ma_decoder_init_memory(buf.data, (size_t) buf.len, &cfg, &dec) != MA_SUCCESS) { return -1; }
    ma_uint64 n = 0;
    ma_uint64 n_read = 0;
    if (ma_decoder_get_length_in_pcm_frames(&dec, &n) != MA_SUCCESS) { ma_decoder_uninit(&dec); return -1; }
    decoded = (float *) calloc(n > 0 ? (size_t) n : 1, sizeof(float));
    if (ma_decoder_read_pcm_frames(&dec, decoded, n, &n_read) != MA_SUCCESS) {
        ma_decoder_uninit(&dec);
        free(decoded);
        decoded = NULL;
        return -1;
    }
    ma_decoder_uninit(&dec);
    n_decoded = (int64_t) n;
    return n_decoded;
}

// The samples mtmd_audio_decode kept, into out (as many as it said), then forgotten.
void mtmd_audio_take(lg_fbuf out) {
    if (decoded && out.len == n_decoded) { memcpy(out.data, decoded, (size_t) n_decoded * sizeof(float)); }
    free(decoded);
    decoded = NULL;
    n_decoded = 0;
}

// mtmd_helper_get_media_meta's audio length: in seconds, from the decoder at
// the file's own rate and channels; -1 when unknown, -2 when it cannot be decoded.
double mtmd_audio_duration(lg_text buf) {
    ma_decoder_config cfg = ma_decoder_config_init(ma_format_f32, 0, 0);
    ma_decoder dec;
    if (ma_decoder_init_memory(buf.data, (size_t) buf.len, &cfg, &dec) != MA_SUCCESS) { return -2.0; }
    float duration = -1.0f;
    ma_uint64 n = 0;
    if (ma_decoder_get_length_in_pcm_frames(&dec, &n) == MA_SUCCESS && dec.outputSampleRate > 0) {
        duration = (float) ((double) n / dec.outputSampleRate);
    }
    ma_decoder_uninit(&dec);
    return (double) duration;
}
