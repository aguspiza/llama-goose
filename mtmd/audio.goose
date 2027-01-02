// The audio side of mtmd: for generation, the FFT and the streaming inverse
// STFT that turns a codec's spectrum frames into samples (LFM3-Audio's
// decoder ends there); for input, the file decoded and whisper's and Gemma
// 4's log-mel spectrograms. Not the other preprocessors.
// port-of: tools/mtmd/mtmd-audio.cpp (mtmd_audio_cache's tables, fft_impl, mtmd_audio_streaming_istft, the whisper, gemma4a, qwen3a, conformer, cohere_asr_v2, lfm3a, dots3note and higgs_audio preprocessors, parakeet's log_mel) tools/mtmd/mtmd-audio.h
// port-of: tools/mtmd/mtmd-helper.cpp (mtmd_helper_get_media_meta for audio)
import std;
import math;
import .clip;
namespace mtmd;

let PI: f64 = 3.14159265358979323846;

// mtmd_audio_cache's tables: the sine and cosine of each of n steps of a
// turn, and a Hann window.
fn fill_sin_cos_table(sin_vals: f32[>..]&, cos_vals: f32[>..]&, n: i64) {
    sin_vals.clear();
    cos_vals.clear();
    for i in n {
        let theta: f64 = (2.0 * PI * i) / n;
        sin_vals.push(sin(theta as f32));
        cos_vals.push(cos(theta as f32));
    }
}

fn fill_hann_window(hann_window: f32[>..]&, length: i64, periodic: bool) {
    hann_window.clear();
    let offset: i64 = if periodic { 0 } else { -1 };
    for i in length {
        let a: f64 = (2.0 * PI * i) / (length + offset);
        hann_window.push((0.5 * (1.0 - cos(a as f32) as f64)) as f32);
    }
}

// fft_impl<true, false>, the inverse FFT of N complex values (interleaved
// real and imaginary) scaled by 1/N: N = n_sub * n_odd, n_sub a power of
// two; a batched DFT of the odd size into bit-reversed blocks, then radix-2
// stages. out holds 2 * N values and the scratch after them.
fn ifft(sin_vals: const f32[:], cos_vals: const f32[:], inp: const f32[:], n: i64, out: f32[:]) {
    fft_impl(sin_vals, cos_vals, inp, n, out, true, false);
}

// fft_impl<false, true> (mtmd_audio_fft): the FFT of N real values.
fn fft_real(sin_vals: const f32[:], cos_vals: const f32[:], inp: const f32[:], n: i64, out: f32[:]) {
    fft_impl(sin_vals, cos_vals, inp, n, out, false, true);
}

// fft_impl: inverse (scaled by 1/N) or forward, of complex input (interleaved)
// or of real input.
fn fft_impl(sin_vals: const f32[:], cos_vals: const f32[:], inp: const f32[:], n: i64, out: f32[:], inverse: bool, real: bool) {
    let n_sin_cos_vals = sin_vals.len;
    let sign: f32 = if inverse { 1.0 } else { -1.0 };
    let scale: f32 = if inverse { 0.5 } else { 1.0 };
    let n_in = if real { 1 } else { 2 };      // floats per input value
    var n_odd = n;
    while n_odd % 2 == 0 { n_odd /= 2; }
    let n_sub = n / n_odd;
    let scratch = 2 * n;
    var len = 2 * n_odd;
    if n_odd > 1 {
        let sin_cos_step = n_sin_cos_vals / n_odd;
        let dft_scale: f32 = if inverse { 1.0 / n_odd } else { 1.0 };
        for k in n_odd {
            for i in 2 * n_sub { out[scratch + i] = 0.0; }
            var idx = 0;
            for nn in n_odd {
                let cos_val = cos_vals[idx];
                let sin_val = sin_vals[idx];
                let x = nn * n_sub * n_in;
                for r in n_sub {
                    if real {
                        out[scratch + 2 * r] += inp[x + r] * cos_val;
                        out[scratch + 2 * r + 1] += sign * inp[x + r] * sin_val;
                    } else {
                        let re = inp[x + 2 * r];
                        let im = inp[x + 2 * r + 1];
                        out[scratch + 2 * r] += re * cos_val - sign * im * sin_val;
                        out[scratch + 2 * r + 1] += sign * re * sin_val + im * cos_val;
                    }
                }
                idx += k * sin_cos_step;
                if idx >= n_sin_cos_vals { idx -= n_sin_cos_vals; }
            }
            var j = 0;
            for r in n_sub {
                out[2 * (j * n_odd + k)] = out[scratch + 2 * r] * dft_scale;
                out[2 * (j * n_odd + k) + 1] = out[scratch + 2 * r + 1] * dft_scale;
                j = bitrev_next(j, n_sub / 2);
            }
        }
    } else if n == 1 {
        out[0] = inp[0];
        out[1] = if real { 0.0 } else { inp[1] };
        return;
    } else {
        let half_n = n / 2;
        var r = 0;
        for j in half_n {
            let a = r * n_in;
            let b = (r + half_n) * n_in;
            if real {
                out[4 * j] = scale * (inp[a] + inp[b]);
                out[4 * j + 1] = 0.0;
                out[4 * j + 2] = scale * (inp[a] - inp[b]);
                out[4 * j + 3] = 0.0;
            } else {
                out[4 * j] = scale * (inp[a] + inp[b]);
                out[4 * j + 1] = scale * (inp[a + 1] + inp[b + 1]);
                out[4 * j + 2] = scale * (inp[a] - inp[b]);
                out[4 * j + 3] = scale * (inp[a + 1] - inp[b + 1]);
            }
            r = bitrev_next(r, half_n / 2);
        }
        len = 4;
    }
    while len <= n {
        let half = len / 2;
        let sin_cos_step = n_sin_cos_vals / len;
        for k in half {
            out[scratch + 2 * k] = cos_vals[k * sin_cos_step];
            out[scratch + 2 * k + 1] = sign * sin_vals[k * sin_cos_step];
        }
        var i = 0;
        while i < n {
            let even = 2 * i;
            let odd = even + 2 * half;
            for k in half {
                let re = out[scratch + 2 * k];
                let im = out[scratch + 2 * k + 1];
                let re_even = out[even + 2 * k];
                let im_even = out[even + 2 * k + 1];
                let re_odd = out[odd + 2 * k];
                let im_odd = out[odd + 2 * k + 1];
                out[even + 2 * k] = scale * (re_even + re * re_odd - im * im_odd);
                out[even + 2 * k + 1] = scale * (im_even + re * im_odd + im * re_odd);
                out[odd + 2 * k] = scale * (re_even - re * re_odd + im * im_odd);
                out[odd + 2 * k + 1] = scale * (im_even - re * im_odd - im * re_odd);
            }
            i += len;
        }
        len *= 2;
    }
}

// j = bitrev(r) for r = 0, 1, ...: 1 added to j from its highest bit h.
fn bitrev_next(j_in: i64, h_in: i64) -> i64 {
    var j = j_in;
    var h = h_in;
    while j & h != 0 {
        j ^= h;
        h >>= 1;
    }
    return j | h;
}

// mtmd_audio_streaming_istft: spectrum frames ([n_bins x 2], real and
// imaginary) into samples, a hop at a time, overlapped and added under the
// window, the centering padding dropped.
root struct Istft {
    n_fft: i64 = 0,
    hop_length: i64 = 0,
    n_fft_bins: i64 = 0,
    padding_to_remove: i64 = 0,
    sin_vals: f32[>..] = [],
    cos_vals: f32[>..] = [],
    hann_window: f32[>..] = [],
    overlap_buffer: f32[>..] = [],
    window_sum_buffer: f32[>..] = [],
    ifft_in: f32[>..] = [],
    ifft_out: f32[>..] = [],
}

fn istft_init(s: Istft&, n_fft: i64, hop_length: i64) {
    guard n_fft > 0 && hop_length > 0 && hop_length <= n_fft else { abort("istft: invalid sizes"); }
    s.n_fft = n_fft;
    s.hop_length = hop_length;
    s.n_fft_bins = n_fft / 2 + 1;
    s.padding_to_remove = (n_fft - hop_length) / 2;
    s.overlap_buffer.clear();
    s.overlap_buffer.resize(n_fft, 0.0);
    s.window_sum_buffer.clear();
    s.window_sum_buffer.resize(n_fft, 0.0);
    s.ifft_in.clear();
    s.ifft_in.resize(n_fft * 2, 0.0);
    s.ifft_out.clear();
    s.ifft_out.resize(n_fft * 2 * 4, 0.0);
    fill_sin_cos_table(s.sin_vals, s.cos_vals, n_fft);
    fill_hann_window(s.hann_window, n_fft, true);
}

// The samples of one frame (up to hop_length), appended to out.
fn istft_process_frame(s: Istft&, frame: const f32[:], out: f32[>..]&) {
    let n_fft = s.n_fft;
    let hop = s.hop_length;
    for j in s.n_fft_bins {
        s.ifft_in[j * 2] = frame[j * 2];
        s.ifft_in[j * 2 + 1] = frame[j * 2 + 1];
    }
    // the negative frequencies, mirrored and conjugated
    for j in 1..s.n_fft_bins - 1 {
        let m = n_fft - j;
        s.ifft_in[m * 2] = s.ifft_in[j * 2];
        s.ifft_in[m * 2 + 1] = -s.ifft_in[j * 2 + 1];
    }
    ifft(s.sin_vals, s.cos_vals, s.ifft_in, n_fft, s.ifft_out);
    for j in n_fft {
        let w = s.hann_window[j];
        s.window_sum_buffer[j] += w * w;
        s.overlap_buffer[j] += s.ifft_out[j * 2] * w;
    }
    let first = out.len;
    for i in hop {
        let ws = s.window_sum_buffer[i];
        out.push(if ws > 1e-8 { s.overlap_buffer[i] / ws } else { s.overlap_buffer[i] });
    }
    shift_left(s.overlap_buffer, hop);
    shift_left(s.window_sum_buffer, hop);
    // the padding of the first frames dropped
    let to_remove = min(s.padding_to_remove, hop);
    s.padding_to_remove -= to_remove;
    if to_remove > 0 {
        for i in first..out.len - to_remove { out[i] = out[i + to_remove]; }
        out.resize(out.len - to_remove, 0.0);
    }
}

// The rest of the overlap, appended to out (flush).
fn istft_flush(s: Istft&, out: f32[>..]&) {
    var remaining = s.n_fft - s.hop_length;
    while remaining > 0 {
        let chunk = min(remaining, s.hop_length);
        for i in chunk {
            let ws = s.window_sum_buffer[i];
            out.push(if ws > 1e-8 { s.overlap_buffer[i] / ws } else { s.overlap_buffer[i] });
        }
        shift_left(s.overlap_buffer, chunk);
        shift_left(s.window_sum_buffer, chunk);
        remaining -= chunk;
    }
}

// buf moved n places to the left, zeros after.
fn shift_left(buf: f32[>..]&, n: i64) {
    for i in buf.len - n { buf[i] = buf[i + n]; }
    for i in buf.len - n..buf.len { buf[i] = 0.0; }
}

//
// audio input: the file decoded (mtmd-helper.cpp's decode_audio_from_buf),
// whisper's log-mel spectrogram (mtmd_audio_preprocessor_whisper)
//

extern fn c_audio_decode(buf: const u8[:], sample_rate: i64) -> i64 = "mtmd_audio_decode";
extern fn c_audio_take(out: f32[:]) = "mtmd_audio_take";

// is_audio_file: a WAV, an MP3 (an ID3 tag or an MPEG sync word) or a FLAC.
fn is_audio_file(b: const u8[:]) -> bool {
    guard b.len >= 12 else { return false; }
    let wav = b[..4] == "RIFF" && b[8..12] == "WAVE";
    let mp3 = b[..3] == "ID3" || (b[0] == 0xFF && (b[1] & 0xE0) == 0xE0);
    let flac = b[..4] == "fLaC";
    return wav || mp3 || flac;
}

extern fn c_audio_duration(buf: const u8[:]) -> f64 = "mtmd_audio_duration";

// mtmd_helper_get_media_meta for an audio file: its length in seconds, or
// -1 when b is no audio file, cannot be decoded or has no known length.
fn audio_duration(b: const u8[:]) -> f64 {
    guard is_audio_file(b) else { return -1.0; }
    let d = c_audio_duration(b);
    return if d < 0.0 { -1.0 } else { d };
}

// The file's samples, mono at sample_rate (miniaudio's resampler), into out; false if it cannot be decoded.
fn decode_audio(b: const u8[:], sample_rate: i64, out: f32[>..]&) -> bool {
    let n = c_audio_decode(b, sample_rate);
    guard n >= 0 else { return false; }
    out.clear();
    out.resize(n, 0.0);
    c_audio_take(out[..]);
    return true;
}

// mtmd_audio_cache::fill_mel_filterbank_matrix from 0 Hz to half the rate:
// Slaney's scale with its area norm (librosa's default), or HTK's without:
// n_mel triangles over the n_fft / 2 + 1 bins, mel after mel.
fn fill_mel_filterbank(filters: f32[>..]&, n_mel: i64, n_fft: i64, sample_rate: i64, htk: bool = false, fmin_in: f32 = 0.0,
                       fmax_in: f32 = 0.0) {
    let fmin: f64 = fmin_in;
    let fmax: f64 = if fmax_in <= 0.0 { (0.5 as f32 * sample_rate) as f64 } else { fmax_in };
    let min_log_hz: f64 = 1000.0;
    let lin_slope: f64 = 3.0 / 200.0;
    let min_log_mel = min_log_hz * lin_slope;
    let log_step = log(6.4 as f64) / 27.0;
    fn hz_to_mel(f: f64) -> f64 {
        if htk { return 2595.0 * log10(1.0 + f / 700.0); }
        return if f < min_log_hz { f * lin_slope } else { min_log_mel + log(f / min_log_hz) / log_step };
    }
    fn mel_to_hz(m: f64) -> f64 {
        if htk { return 700.0 * (pow(10.0, m / 2595.0) - 1.0); }
        return if m < min_log_mel { m / lin_slope } else { min_log_hz * exp((m - min_log_mel) * log_step) };
    }
    let bin_hz_step = sample_rate as f64 / n_fft as f64;
    let m_lo = hz_to_mel(fmin);
    let m_hi = hz_to_mel(fmax);
    var hz_pts: f64[>..] = [];
    for i in n_mel + 2 { hz_pts.push(mel_to_hz(m_lo + (m_hi - m_lo) * (i as f64 / (n_mel + 1) as f64))); }
    let n_fft_bins = n_fft / 2 + 1;
    filters.clear();
    filters.resize(n_mel * n_fft_bins, 0.0);
    for m in n_mel {
        let f_left = hz_pts[m];
        let f_center = hz_pts[m + 1];
        let f_right = hz_pts[m + 2];
        let denom_l = max(1e-30, f_center - f_left);
        let denom_r = max(1e-30, f_right - f_center);
        let enorm = if htk { 1.0 } else { 2.0 / max(1e-30, f_right - f_left) };
        for k in n_fft_bins {
            let f = k as f64 * bin_hz_step;
            var w: f64 = 0.0;
            if f >= f_left && f <= f_center {
                w = (f - f_left) / denom_l;
            } else if f > f_center && f <= f_right {
                w = (f_right - f) / denom_r;
            }
            filters[m * n_fft_bins + k] = (w * enorm * 1.0) as f32;
        }
    }
}

// whisper's tables (its mtmd_audio_cache), filled for the first audio encoder
var whisper_sin: f32[>..] = [];
var whisper_cos: f32[>..] = [];
var whisper_hann: f32[>..] = [];
var whisper_filters: f32[>..] = [];

let WHISPER_FRAMES_PER_CHUNK = 3000;

// mtmd_audio_preprocessor_whisper::process: the samples' log-mel spectrogram
// (log_mel_spectrogram: reflected at the start, 30 s of silence after, clamped
// to 8 below its peak and scaled), cut into chunks of 3000 frames, the last
// partial one (silence) dropped; each chunk [n_mel, 3000], mel after mel, into
// out, its frames into lens. false if the audio is empty.
fn whisper_mels(c: Clip&, samples_in: const f32[:], out: f32[>..]&, lens: i64[>..]&) -> bool {
    guard samples_in.len > 0 else { return false; }
    whisper_tables(c);
    // reflection padding needs one sample plus half an FFT window
    var smpl: f32[>..] = [];
    smpl.append(samples_in);
    let min_samples = c.audio_n_fft / 2 + 1;
    if smpl.len < min_samples { smpl.resize(min_samples, 0.0); }
    let n = smpl.len;
    let frame_size = (c.audio_n_fft / 2) * 2;
    let hop = c.audio_hop_len;
    let pad_end = c.audio_sample_rate * 30;
    let half = frame_size / 2;
    var padded: f32[>..] = [];
    padded.resize(n + pad_end + 2 * half, 0.0);
    for i in n { padded[half + i] = smpl[i]; }
    for i in half { padded[i] = smpl[half - i]; }
    let n_len = (padded.len - frame_size) / hop + 1;
    let n_mel = c.n_mel_bins;
    var full: f32[>..] = [];
    full.resize(n_mel * n_len, 0.0);
    log_mel(c, padded, whisper_hann, n_len, whisper_sin, whisper_cos, whisper_filters, full);
    var mmax: f64 = -1e20;
    for v in full { if v as f64 > mmax { mmax = v as f64; } }
    mmax -= 8.0;
    for i in full.len {
        if (full[i] as f64) < mmax { full[i] = mmax as f32; }
        full[i] = ((full[i] as f64 + 4.0) / 4.0) as f32;
    }
    guard n_len > WHISPER_FRAMES_PER_CHUNK else { abort("whisper: the mel is too short"); }
    // rounded up, so a partial audio frame is not dropped with the padding
    let n_audio_frames = (n - 1) / hop + 1;
    out.clear();
    lens.clear();
    var off = 0;
    while off < n_audio_frames {
        guard n_len - off >= WHISPER_FRAMES_PER_CHUNK else { break; }
        for j in n_mel { out.append(full[j * n_len + off..j * n_len + off + WHISPER_FRAMES_PER_CHUNK]); }
        lens.push(WHISPER_FRAMES_PER_CHUNK);
        off += WHISPER_FRAMES_PER_CHUNK;
    }
    return lens.len > 0;
}

// whisper's tables (mtmd_audio_preprocessor_whisper::initialize), Qwen3-ASR's too
fn whisper_tables(c: Clip&) {
    guard whisper_filters.len == 0 else { return; }
    fill_sin_cos_table(whisper_sin, whisper_cos, c.audio_n_fft);
    fill_hann_window(whisper_hann, c.audio_window_len, true);
    fill_mel_filterbank(whisper_filters, c.n_mel_bins, c.audio_n_fft, c.audio_sample_rate);
}

// Higgs-Audio's chunks: each 4 s on its own (its hparams.audio_chunk_len)
let HIGGS_AUDIO_CHUNK_SECONDS = 4;

// mtmd_audio_preprocessor_higgs_audio::process, dots3note's log-mel in
// chunks of 4 s: each chunk reflected by half an FFT at its start, and at
// its end only if it is whole (the reference zero-pads a partial chunk to
// the chunk's length), through whisper's log-mel; its whole hops kept,
// clamped to 8 below their peak and scaled; [n_mel, frames], mel after
// mel, into out, its frames into lens. A tail of fewer than 3 frames gives
// no token and is dropped; false if the audio is empty or no chunk has 3.
fn higgs_audio_mels(c: Clip&, samples: const f32[:], out: f32[>..]&, lens: i64[>..]&) -> bool {
    guard samples.len > 0 else { return false; }
    whisper_tables(c);
    let half = c.audio_n_fft / 2;
    let hop = c.audio_hop_len;
    let chunk_samples = HIGGS_AUDIO_CHUNK_SECONDS * c.audio_sample_rate;
    let frame_size = (c.audio_n_fft / 2) * 2;
    let n_mel = c.n_mel_bins;
    out.clear();
    lens.clear();
    var start = 0;
    while start < samples.len {
        let n_chunk = min(chunk_samples, samples.len - start);
        let chunk = samples[start..start + n_chunk];
        start += chunk_samples;
        let n_valid = n_chunk / hop;
        if n_valid == 0 { continue; }
        var padded: f32[>..] = [];
        padded.resize(n_chunk + 2 * half, 0.0);
        for i in half {
            let src = half - i;
            if src < n_chunk { padded[i] = chunk[src]; }
        }
        for i in n_chunk { padded[half + i] = chunk[i]; }
        if n_chunk == chunk_samples {
            for i in half {
                let src = n_chunk - 2 - i;
                if src >= 0 { padded[n_chunk + half + i] = chunk[src]; }
            }
        }
        let n_len = (padded.len - frame_size) / hop + 1;
        var full: f32[>..] = [];
        full.resize(n_mel * n_len, 0.0);
        log_mel(c, padded, whisper_hann, n_len, whisper_sin, whisper_cos, whisper_filters, full);
        guard n_len >= n_valid else { abort("higgs_audio: fewer mel frames than hops"); }
        var mmax: f64 = -1e20;
        for m in n_mel {
            for t in n_valid { mmax = max(mmax, full[m * n_len + t]); }
        }
        mmax -= 8.0;
        for m in n_mel {
            for t in n_valid { out.push(((max(full[m * n_len + t] as f64, mmax) + 4.0) / 4.0) as f32); }
        }
        lens.push(n_valid);
    }
    // a tail under 3 frames gives no token, the reference drops it too
    if lens.len > 1 && lens[lens.len - 1] < 3 {
        out.resize(out.len - n_mel * lens[lens.len - 1], 0.0);
        lens.pop();
    }
    return lens.len > 0 && lens[lens.len - 1] >= 3;
}

// Qwen3-ASR's mel frames per forward pass (n_window_infer)
let QWEN3A_WINDOW = 800;

// mtmd_audio_preprocessor_qwen3a::process (WhisperFeatureExtractor without
// truncation): the samples reflected by half a window at each end into
// whisper's log-mel spectrogram, its last frame dropped (at least one kept),
// clamped to 8 below the kept frames' peak and scaled, cut into windows of
// 800 frames; each window [n_mel, frames], mel after mel, into out, its
// frames into lens. false if the audio is empty.
fn qwen3a_mels(c: Clip&, samples: const f32[:], out: f32[>..]&, lens: i64[>..]&) -> bool {
    let n = samples.len;
    guard n > 0 else { return false; }
    whisper_tables(c);
    let half = c.audio_n_fft / 2;
    var padded: f32[>..] = [];
    padded.resize(n + 2 * half, 0.0);
    for i in half {
        let src = half - i;
        if src < n { padded[i] = samples[src]; }
        let src_end = n - 2 - i;
        if src_end >= 0 { padded[n + half + i] = samples[src_end]; }
    }
    for i in n { padded[half + i] = samples[i]; }
    let frame_size = (c.audio_n_fft / 2) * 2;
    let n_len = (padded.len - frame_size) / c.audio_hop_len + 1;
    let n_mel = c.n_mel_bins;
    var full: f32[>..] = [];
    full.resize(n_mel * n_len, 0.0);
    log_mel(c, padded, whisper_hann, n_len, whisper_sin, whisper_cos, whisper_filters, full);
    let n_eff = max(1, min(n_len - 1, n / c.audio_hop_len));
    var mmax: f64 = -1e20;
    for m in n_mel {
        for t in n_eff { mmax = max(mmax, full[m * n_len + t] as f64); }
    }
    mmax -= 8.0;
    for i in full.len { full[i] = ((max(full[i] as f64, mmax) + 4.0) / 4.0) as f32; }
    out.clear();
    lens.clear();
    var off = 0;
    while off < n_eff {
        let win = min(QWEN3A_WINDOW, n_eff - off);
        for m in n_mel { out.append(full[m * n_len + off..m * n_len + off + win]); }
        lens.push(win);
        off += QWEN3A_WINDOW;
    }
    return true;
}

// LFM2-Audio's tables (mtmd_audio_preprocessor_conformer::initialize):
// NeMo's symmetric Hann window, centered in the FFT's frame with zeros
// around it (log_mel_spectrogram pads it); Slaney's mel filters
var lfm2a_sin: f32[>..] = [];
var lfm2a_cos: f32[>..] = [];
var lfm2a_hann: f32[>..] = [];
var lfm2a_filters: f32[>..] = [];

let LFM2A_CHUNK_SECONDS = 30;   // mtmd_graph_conformer::max_chunk_seconds

// mtmd_audio_even_chunk_len: the length of n_samples cut into equal chunks
// of at most max_samples, so that no chunk is a short tail
fn even_chunk_len(n_samples: i64, max_samples: i64) -> i64 {
    guard max_samples > 0 && n_samples > max_samples else { return n_samples; }
    let n_chunks = (n_samples + max_samples - 1) / max_samples;
    return (n_samples + n_chunks - 1) / n_chunks;
}

// mtmd_audio_preprocessor_conformer::process: the audio cut into even
// chunks of at most 30 s, each on its own: half a frame of zeros at each
// end, preemphasis (0.97), its log-mel spectrogram (the floor added before
// the natural log), each mel normalized over the chunk's whole frames
// (mean, unbiased deviation plus 1e-5), the frames after them zero; each
// [n_mel, frames], mel after mel, into out, its frames into lens. false if
// the audio is empty or a chunk too short to normalize.
fn lfm2a_mels(c: Clip&, samples: const f32[:], out: f32[>..]&, lens: i64[>..]&) -> bool {
    guard samples.len > 0 else { return false; }
    let frame_size = (c.audio_n_fft / 2) * 2;
    if lfm2a_filters.len == 0 {
        fill_sin_cos_table(lfm2a_sin, lfm2a_cos, c.audio_n_fft);
        var w: f32[>..] = [];
        fill_hann_window(w, c.audio_window_len, false);
        lfm2a_hann.clear();
        lfm2a_hann.resize(frame_size, 0.0);
        let at = (frame_size - c.audio_window_len) / 2;
        for i in w.len { lfm2a_hann[at + i] = w[i]; }
        fill_mel_filterbank(lfm2a_filters, c.n_mel_bins, c.audio_n_fft, c.audio_sample_rate);
    }
    let hop = c.audio_hop_len;
    let n_mel = c.n_mel_bins;
    let n_chunk = even_chunk_len(samples.len, LFM2A_CHUNK_SECONDS * c.audio_sample_rate);
    out.clear();
    lens.clear();
    var start = 0;
    while start < samples.len {
        let len = min(n_chunk, samples.len - start);
        let half = frame_size / 2;
        var padded: f32[>..] = [];
        padded.resize(len + 2 * half, 0.0);
        for i in len { padded[half + i] = samples[start + i]; }
        var prev = padded[half];
        var i = half + 1;
        while i + half < padded.len {
            let cur = padded[i];
            padded[i] = cur - 0.97 * prev;
            prev = cur;
            i++;
        }
        let n_len = (padded.len - frame_size) / hop + 1;
        var full: f32[>..] = [];
        full.resize(n_mel * n_len, 0.0);
        log_mel(c, padded, lfm2a_hann, n_len, lfm2a_sin, lfm2a_cos, lfm2a_filters, full);
        let n_eff = len / hop;
        if n_eff <= 1 {
            write_stderr(str("log_mel_spectrogram: audio too short for per-feature normalization (n=", n_eff, ")\n"));
            return false;
        }
        for m in n_mel {
            let row = m * n_len;
            var mean: f64 = 0.0;
            for j in n_eff { mean += full[row + j] as f64; }
            mean /= n_eff as f64;
            var v: f64 = 0.0;
            for j in n_eff {
                let d = full[row + j] as f64 - mean;
                v += d * d;
            }
            v /= (n_eff - 1) as f64;
            let mstd = sqrt(v) + 1e-5;
            for j in n_eff { full[row + j] = ((full[row + j] as f64 - mean) / mstd) as f32; }
            for j in n_eff..n_len { full[row + j] = 0.0; }
        }
        out.append(full);
        lens.push(n_len);
        start += n_chunk;
    }
    return true;
}

// Cohere Transcribe 2's tables, from its file: the window (window_len) and
// the mel filters [n_mel, n_fft / 2 + 1] (mtmd_audio_preprocessor_parakeet)
var cohere_window: f32[>..] = [];
var cohere_mel_filters: f32[>..] = [];
var cohere_sin: f32[>..] = [];
var cohere_cos: f32[>..] = [];
var cohere_hann: f32[>..] = [];

let COHERE_CHUNK_SECONDS = 35;  // mtmd_graph_cohere_asr_v2::max_chunk_seconds

var spk_sin: f32[>..] = [];
var spk_cos: f32[>..] = [];
var spk_hann: f32[>..] = [];
var spk_filters: f32[>..] = [];

// mtmd_audio_preprocessor_qwen3tts_spk (mel_spectrogram of modeling_qwen3_tts):
// the samples reflect-padded by (n_fft - hop) / 2 at each end, the log-mel
// spectrogram of them without its own padding, the whole clip one mel; false
// if the clip is too short (at least 5 frames for the encoder's convolutions).
fn qwen3tts_spk_mels(c: Clip&, samples: const f32[:], out: f32[>..]&, lens: i64[>..]&) -> bool {
    guard samples.len > 0 else { return false; }
    if spk_filters.len == 0 {
        fill_sin_cos_table(spk_sin, spk_cos, c.audio_n_fft);
        fill_hann_window(spk_hann, c.audio_window_len, true);
        fill_mel_filterbank(spk_filters, c.n_mel_bins, c.audio_n_fft, c.audio_sample_rate);
    }
    let npad = (c.audio_n_fft - c.audio_hop_len) / 2;
    guard samples.len >= npad + 1 else { return false; }
    let n = samples.len;
    var padded: f32[>..] = [];
    for i in npad { padded.push(samples[npad - i]); }
    padded.append(samples);
    for i in npad { padded.push(samples[n - 2 - i]); }
    let frame_size = (c.audio_n_fft / 2) * 2;
    let n_len = (padded.len - frame_size) / c.audio_hop_len + 1;
    if n_len <= 4 {
        write_stderr(str("process: audio too short (", n_len, " frames, need at least 5)\n"));
        return false;
    }
    out.clear();
    lens.clear();
    out.resize(c.n_mel_bins * n_len, 0.0);
    log_mel(c, padded, spk_hann, n_len, spk_sin, spk_cos, spk_filters, out);
    lens.push(n_len);
    return true;
}

var lfm3a_sin: f32[>..] = [];
var lfm3a_cos: f32[>..] = [];
var lfm3a_hann: f32[>..] = [];
var lfm3a_filters: f32[>..] = [];

// mtmd_audio_preprocessor_lfm3a: the samples padded on the right so that the
// last frame drops none, whisper's log-mel spectrogram of them without its
// padding (a periodic Hann window, the power, log10 over a floor of 1e-12),
// each value (v + 4) / 4; the whole clip one mel, which the encoder takes
// in pieces. false if the audio is empty.
fn lfm3a_mels(c: Clip&, samples: const f32[:], out: f32[>..]&, lens: i64[>..]&) -> bool {
    guard samples.len > 0 else { return false; }
    if lfm3a_filters.len == 0 {
        fill_sin_cos_table(lfm3a_sin, lfm3a_cos, c.audio_n_fft);
        fill_hann_window(lfm3a_hann, c.audio_window_len, true);
        fill_mel_filterbank(lfm3a_filters, c.n_mel_bins, c.audio_n_fft, c.audio_sample_rate);
    }
    let win = c.audio_window_len;
    let hop = c.audio_hop_len;
    let n_padded = if samples.len > win { samples.len + (hop - (samples.len - win) % hop) % hop } else { win };
    var padded: f32[>..] = [];
    padded.append(samples);
    padded.resize(n_padded, 0.0);
    let frame_size = (c.audio_n_fft / 2) * 2;
    let n_len = (n_padded - frame_size) / hop + 1;
    out.clear();
    lens.clear();
    out.resize(c.n_mel_bins * n_len, 0.0);
    log_mel(c, padded, lfm3a_hann, n_len, lfm3a_sin, lfm3a_cos, lfm3a_filters, out);
    for i in out.len { out[i] = (out[i] + 4.0) / 4.0; }
    lens.push(n_len);
    return true;
}

// cohere_asr_v2_split (CohereAsrFeatureExtractor._split_audio_chunks_energy):
// chunks of at most chunk_size samples, each cut at the quietest window of
// win samples in its last search_size; their ends into ends
fn cohere_split(samples: const f32[:], chunk_size: i64, search_size: i64, win: i64, ends: i64[>..]&) {
    let n = samples.len;
    var idx = 0;
    while idx < n {
        if idx + chunk_size >= n {
            ends.push(n);
            break;
        }
        let s0 = idx + chunk_size - search_size;
        let s1 = idx + chunk_size;
        var split = (s0 + s1) / 2;
        if s1 - s0 > win {
            var min_energy: f64 = 1.0 / 0.0;
            var i = s0;
            while i + win < s1 {
                var energy: f64 = 0.0;
                for j in win { energy += samples[i + j] as f64 * samples[i + j]; }
                if energy < min_energy {
                    min_energy = energy;
                    split = i;
                }
                i += win;
            }
        }
        split = max(idx + 1, min(split, n));
        ends.push(split);
        idx = split;
    }
}

// mtmd_audio_preprocessor_cohere_asr_v2::process: the audio cut at quiet
// points into chunks of at most 35 s (none under 30 s); each chunk's
// samples with preemphasis (0.97, from the last one back), half a frame of
// zeros at each end, its log-mel spectrogram (the file's window and filters,
// the floor added before the natural log), its whole frames kept and each
// mel normalized over them; a chunk of fewer than 2 frames is skipped. Each
// [n_mel, frames], mel after mel, into out, its frames into lens; false
// when no chunk is left.
fn cohere_mels(c: Clip&, samples: const f32[:], out: f32[>..]&, lens: i64[>..]&) -> bool {
    let frame_size = (c.audio_n_fft / 2) * 2;
    if cohere_sin.len == 0 {
        fill_sin_cos_table(cohere_sin, cohere_cos, c.audio_n_fft);
        // log_mel_spectrogram pads a shorter window to the frame, centered
        cohere_hann.clear();
        cohere_hann.resize(frame_size, 0.0);
        let at = (frame_size - cohere_window.len) / 2;
        for i in cohere_window.len { cohere_hann[at + i] = cohere_window[i]; }
    }
    let sr = c.audio_sample_rate;
    let chunk_size = COHERE_CHUNK_SECONDS * sr;
    let search_size = 5 * sr;
    var ends: i64[>..] = [];
    if samples.len <= chunk_size - search_size { ends.push(samples.len); } else { cohere_split(samples, chunk_size, search_size, sr / 10, ends); }
    let hop = c.audio_hop_len;
    let n_mel = c.n_mel_bins;
    out.clear();
    lens.clear();
    var start = 0;
    for end in ends {
        let n_cur = end - start;
        let n_frames = n_cur / hop;
        if n_frames >= 2 {
            var pre: f32[>..] = [];
            pre.append(samples[start..end]);
            var i = n_cur - 1;
            while i > 0 {
                pre[i] = pre[i] - 0.97 * pre[i - 1];
                i--;
            }
            let half = frame_size / 2;
            var padded: f32[>..] = [];
            padded.resize(n_cur + 2 * half, 0.0);
            for j in n_cur { padded[half + j] = pre[j]; }
            let n_len = (padded.len - frame_size) / hop + 1;
            var full: f32[>..] = [];
            full.resize(n_mel * n_len, 0.0);
            log_mel(c, padded, cohere_hann, n_len, cohere_sin, cohere_cos, cohere_mel_filters, full);
            for m in n_mel {
                let row = m * n_len;
                var sum: f64 = 0.0;
                for t in n_frames { sum += full[row + t] as f64; }
                let mean = sum / n_frames as f64;
                var sq: f64 = 0.0;
                for t in n_frames {
                    let d = full[row + t] as f64 - mean;
                    sq += d * d;
                }
                let denom = sqrt(sq / (n_frames - 1) as f64) + 1e-5;
                for t in n_frames { out.push(((full[row + t] as f64 - mean) / denom) as f32); }
            }
            lens.push(n_frames);
        }
        start = end;
    }
    return lens.len > 0;
}

// Gemma 4's tables: a periodic Hann window of window_len in an FFT of n_fft,
// zeros after it; HTK's mel filters
var gemma4a_sin: f32[>..] = [];
var gemma4a_cos: f32[>..] = [];
var gemma4a_hann: f32[>..] = [];
var gemma4a_filters: f32[>..] = [];

let GEMMA4A_SEGMENT_SECONDS = 30;

// mtmd_audio_preprocessor_gemma4a::process: each 30 s segment on its own,
// half a window of zeros before it (semicausal) and as many after as
// PyTorch's frames need, into its log-mel spectrogram [n_mel, frames], mel
// after mel, into out, its frames into lens. false if a segment is too short
// for a frame.
fn gemma4a_mels(c: Clip&, samples: const f32[:], out: f32[>..]&, lens: i64[>..]&) -> bool {
    guard samples.len > 0 else { return false; }
    if gemma4a_filters.len == 0 {
        fill_sin_cos_table(gemma4a_sin, gemma4a_cos, c.audio_n_fft);
        gemma4a_hann.clear();
        gemma4a_hann.resize(c.audio_n_fft, 0.0);
        let pi: f32 = PI as f32;
        for i in c.audio_window_len {
            let a: f32 = 2.0 * pi * i / c.audio_window_len;
            gemma4a_hann[i] = 0.5 - 0.5 * cos(a);
        }
        fill_mel_filterbank(gemma4a_filters, c.n_mel_bins, c.audio_n_fft, c.audio_sample_rate, true);
    }
    let seg = GEMMA4A_SEGMENT_SECONDS * c.audio_sample_rate;
    let hop = c.audio_hop_len;
    let frame_size = (c.audio_n_fft / 2) * 2;
    let pad_left = c.audio_window_len / 2;
    out.clear();
    lens.clear();
    var off = 0;
    while off < samples.len {
        let chunk_len = min(seg, samples.len - off);
        // PyTorch's unfold(frame_length + 1, hop) over the left-padded segment
        let pt_frames = (chunk_len + pad_left - (c.audio_window_len + 1)) / hop + 1;
        let n_padded = (pt_frames - 1) * hop + c.audio_n_fft;
        let total_pad = max(n_padded - chunk_len, pad_left);
        var padded: f32[>..] = [];
        padded.resize(total_pad + chunk_len, 0.0);
        for i in chunk_len { padded[pad_left + i] = samples[off + i]; }
        let n_len = (padded.len - frame_size) / hop + 1;
        if n_len <= 0 {
            write_stderr(str("log_mel_spectrogram: invalid mel dimensions n_mel=", c.n_mel_bins, " n_len=", n_len, "\n"));
            return false;
        }
        let at = out.len;
        out.resize(at + c.n_mel_bins * n_len, 0.0);
        log_mel(c, padded, gemma4a_hann, n_len, gemma4a_sin, gemma4a_cos, gemma4a_filters, out[at..]);
        // PyTorch's frames: the same count, see the padding
        guard n_len == pt_frames else { abort("gemma4a: the mel's frames"); }
        lens.push(n_len);
        off += seg;
    }
    return true;
}
