// The audio side of mtmd that generation needs: the FFT and the streaming
// inverse STFT that turns a codec's spectrum frames into samples
// (LFM3-Audio's decoder ends there). Audio input (the mel spectrogram, the
// preprocessors) is not ported yet.
// port-of: tools/mtmd/mtmd-audio.cpp (mtmd_audio_cache's tables, fft_impl, mtmd_audio_streaming_istft) tools/mtmd/mtmd-audio.h
import std;
import math;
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
    let n_sin_cos_vals = sin_vals.len;
    let sign: f32 = 1.0;
    let scale: f32 = 0.5;
    var n_odd = n;
    while n_odd % 2 == 0 { n_odd /= 2; }
    let n_sub = n / n_odd;
    let scratch = 2 * n;
    var len = 2 * n_odd;
    if n_odd > 1 {
        let sin_cos_step = n_sin_cos_vals / n_odd;
        let dft_scale: f32 = 1.0 / n_odd;
        for k in n_odd {
            for i in 2 * n_sub { out[scratch + i] = 0.0; }
            var idx = 0;
            for nn in n_odd {
                let cos_val = cos_vals[idx];
                let sin_val = sin_vals[idx];
                let x = nn * n_sub * 2;
                for r in n_sub {
                    let re = inp[x + 2 * r];
                    let im = inp[x + 2 * r + 1];
                    out[scratch + 2 * r] += re * cos_val - sign * im * sin_val;
                    out[scratch + 2 * r + 1] += sign * re * sin_val + im * cos_val;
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
        out[1] = inp[1];
        return;
    } else {
        let half_n = n / 2;
        var r = 0;
        for j in half_n {
            let a = r * 2;
            let b = (r + half_n) * 2;
            out[4 * j] = scale * (inp[a] + inp[b]);
            out[4 * j + 1] = scale * (inp[a + 1] + inp[b + 1]);
            out[4 * j + 2] = scale * (inp[a] - inp[b]);
            out[4 * j + 3] = scale * (inp[a + 1] - inp[b + 1]);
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
