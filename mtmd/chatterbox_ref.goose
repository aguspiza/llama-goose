// Chatterbox's voice from a clip (a speaker file): the clip's features as
// mtmd_audio_preprocessor_chatterbox_ref makes them (Turbo's loudness
// normalized to -27 LUFS first): Kaldi's fbank for the CAMPPlus x-vector,
// the S3 tokenizer's log-mels of the first 10 s (the flow's reference
// tokens) and of the first 15 s (the talker's reference rows), the S3Gen
// prompt features at 24 kHz, and the voice encoder's mel of the clip with
// its silences trimmed; then the x-vector (CAMPPlus), the tokens (the S3
// tokenizer, its FSQ read in base 3), the voice encoder (a 3-layer LSTM over
// windows of 160 frames) and the talker's conditioning rows.
// port-of: tools/mtmd/mtmd-audio.cpp (mtmd_audio_preprocessor_chatterbox_ref and its helpers: the Kaldi fbank, the S3 tokenizer's and matcha's log-mels, the 3/2 upsampler, the silence trim, the voice encoder's mel, the loudness)
// port-of: tools/mtmd/models/chatterbox-spkenc.cpp
// port-of: tools/mtmd/mtmd.cpp (cbx_ref_encode, cbx_ref_xvec, cbx_ref_tokenize, cbx_ref_cond)
import std;
import math;
import ggml from "../ggml";
import ggml.gguf;
import llama from "../llama";
import .gen_audio;
import .audio;
import .kokoro;
import .chatterbox;
namespace mtmd;

let CBX_REF_SR = 16000;
let CBX_FLT_EPSILON: f64 = 1.1920928955078125e-07;

// a frame of x from start through win, reflected at the edges (mtmd_audio_reflect_frame); the rest zero
fn cbx_reflect_frame(x: const f32[:], start: i64, win: const f32[:], dst: f32[:]) {
    for i in dst.len { dst[i] = 0.0; }
    let n = x.len;
    for i in win.len {
        var idx = start + i;
        if idx < 0 { idx = -idx; }
        if idx >= n { idx = 2 * n - 2 - idx; }
        dst[i] = x[idx] * win[i];
    }
}

// a mel cache: the FFT's tables, the window, the filters
root struct CbxMel { n_mel: i64 = 0, n_fft: i64 = 0, sin_vals: f32[>..] = [], cos_vals: f32[>..] = [], win: f32[>..] = [], filters: f32[>..] = [] }

fn cbx_mel_init(c: CbxMel&, n_fft: i64, n_mel: i64, sr: i64, fmax: f32) {
    c.n_mel = n_mel;
    c.n_fft = n_fft;
    fill_sin_cos_table(c.sin_vals, c.cos_vals, n_fft);
    fill_hann_window(c.win, n_fft, true);
    fill_mel_filterbank(c.filters, n_mel, n_fft, sr, false, 0.0, fmax);
}

// mtmd_audio_mel_energies: the frame in fft_in's power (or magnitude) spectrum through the filters
fn cbx_mel_energies(c: CbxMel&, fft_in: f32[:], fft_out: f32[:], magnitude: bool, mel: f64[>..]&) {
    let n_bins = c.n_fft / 2 + 1;
    fft_real(c.sin_vals, c.cos_vals, fft_in, c.n_fft, fft_out);
    for k in n_bins {
        let p: f32 = fft_out[2 * k] * fft_out[2 * k] + fft_out[2 * k + 1] * fft_out[2 * k + 1];
        fft_out[k] = if magnitude { sqrt(p + 1e-9) } else { p };
    }
    mel.clear();
    mel.resize(c.n_mel, 0.0);
    for m in c.n_mel {
        for k in n_bins { mel[m] += (c.filters[m * n_bins + k] * fft_out[k]) as f64; }
    }
}

// the S3 tokenizer's whisper-style log-mel, mel major; frames n / 160
fn cbx_s3tok_log_mel(c: CbxMel&, samples: const f32[:], out: f32[>..]&) -> i64 {
    let n_fft = 400;
    let hop = 160;
    let n_mel = c.n_mel;
    let n_frames = samples.len / hop;
    guard n_frames > 0 else { return 0; }
    var fft_in: f32[>..] = [];
    fft_in.resize(n_fft * 2, 0.0);
    var fft_out: f32[>..] = [];
    fft_out.resize(n_fft * 8, 0.0);
    var e: f64[>..] = [];
    var mel: f64[>..] = [];
    mel.resize(n_mel * n_frames, 0.0);
    for fr in n_frames {
        cbx_reflect_frame(samples, fr * hop - n_fft / 2, c.win, fft_in);
        cbx_mel_energies(c, fft_in, fft_out, false, e);
        for m in n_mel { mel[m * n_frames + fr] = log10(max(e[m], 1e-10)); }
    }
    var mx: f64 = mel[0];
    for v in mel { if v > mx { mx = v; } }
    out.clear();
    for v in mel { out.push(((max(v, mx - 8.0) + 4.0) / 4.0) as f32); }
    return n_frames;
}

// 16 kHz -> 24 kHz: a Hann-windowed sinc cut just under the source's Nyquist
fn cbx_upsample_3_2(samples: const f32[:], out: f32[>..]&) {
    let w = 16;
    let fc: f64 = 0.495;
    let n_out = samples.len * 3 / 2;
    out.clear();
    out.resize(n_out, 0.0);
    for n in n_out {
        let t: f64 = (2 * n) as f64 / 3.0;
        let k0 = floor(t) as i64 - w + 1;
        var acc: f64 = 0.0;
        for k in k0..k0 + 2 * w {
            if k < 0 || k >= samples.len { continue; }
            let x = t - k as f64;
            let s = if x == 0.0 { 1.0 } else { sin(2.0 * CBX_PI * fc * x) / (CBX_PI * x) };
            acc += samples[k] as f64 * s * 0.5 * (1.0 + cos(CBX_PI * x / (w + 1) as f64));
        }
        out[n] = acc as f32;
    }
}

// matcha's log-mel of S3Gen's prompt features, frame major
fn cbx_matcha_log_mel(c: CbxMel&, samples: const f32[:], out: f32[>..]&) -> i64 {
    let n_fft = 1920;
    let hop = 480;
    let padding = (n_fft - hop) / 2;
    let n_mel = 80;
    let n = samples.len;
    let n_frames = 1 + (n + 2 * padding - n_fft) / hop;
    guard n > padding && n_frames > 0 else { return 0; }
    var fft_in: f32[>..] = [];
    fft_in.resize(n_fft * 2, 0.0);
    var fft_out: f32[>..] = [];
    fft_out.resize(n_fft * 8, 0.0);
    var e: f64[>..] = [];
    out.clear();
    out.resize(n_mel * n_frames, 0.0);
    for fr in n_frames {
        cbx_reflect_frame(samples, fr * hop - padding, c.win, fft_in);
        cbx_mel_energies(c, fft_in, fft_out, true, e);
        for m in n_mel { out[fr * n_mel + m] = log(max(e[m] as f32, 1e-5)); }
    }
    return n_frames;
}

// librosa.effects.trim: not silent where the window's rms is within top_db of the peak; [start, end)
fn cbx_trim_silence(samples: const f32[:], top_db: f32) -> i64, i64 {
    let win = 2048;
    let hop = 512;
    let n = samples.len;
    let n_fr = 1 + n / hop;
    var rms: f64[>..] = [];
    var mx: f64 = 0.0;
    for fr in n_fr {
        var acc: f64 = 0.0;
        for i in win {
            let idx = fr * hop - win / 2 + i;
            if idx >= 0 && idx < n { acc += samples[idx] as f64 * samples[idx] as f64; }
        }
        let r = sqrt(acc / win as f64);
        rms.push(r);
        mx = max(mx, r);
    }
    let thr = mx * pow(10.0, -top_db as f64 / 20.0);
    var first = -1;
    var last = -1;
    for r, fr in rms {
        if r > thr {
            if first < 0 { first = fr; }
            last = fr;
        }
    }
    guard first >= 0 else { return 0, 0; }
    return first * hop, min((last + 1) * hop, n);
}

// the voice encoder's power mel, frame major, no log
fn cbx_ve_mel(c: CbxMel&, samples: const f32[:], out: f32[>..]&) -> i64 {
    let n_fft = 400;
    let hop = 160;
    let n_mel = 40;
    let n = samples.len;
    let n_frames = 1 + n / hop;
    guard n >= 2 else { return 0; }
    var fft_in: f32[>..] = [];
    fft_in.resize(n_fft * 2, 0.0);
    var fft_out: f32[>..] = [];
    fft_out.resize(n_fft * 8, 0.0);
    var e: f64[>..] = [];
    out.clear();
    out.resize(n_mel * n_frames, 0.0);
    for fr in n_frames {
        cbx_reflect_frame(samples, fr * hop - n_fft / 2, c.win, fft_in);
        cbx_mel_energies(c, fft_in, fft_out, false, e);
        for m in n_mel { out[fr * n_mel + m] = e[m] as f32; }
    }
    return n_frames;
}

// ITU-R BS.1770's integrated loudness of a mono signal, as pyloudnorm's; -inf for none
fn cbx_lufs(samples: const f32[:], sample_rate: i64) -> f32 {
    var y: f64[>..] = [];
    for v in samples { y.push(v as f64); }
    fn biquad(b0: f64, b1: f64, b2: f64, a1: f64, a2: f64) {
        var x1: f64 = 0.0;
        var x2: f64 = 0.0;
        var y1: f64 = 0.0;
        var y2: f64 = 0.0;
        for i in y.len {
            let x0 = y[i];
            let v = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
            y[i] = v;
            x2 = x1;
            x1 = x0;
            y2 = y1;
            y1 = v;
        }
    }
    let sr: f64 = sample_rate as f64;
    // a high shelf: f0 1681.97 Hz, +4 dB, Q 0.7072
    {
        let a = pow(10.0, 3.99984385397 / 40.0);
        let w0 = 2.0 * CBX_PI * 1681.9744509555319 / sr;
        let alpha = sin(w0) / (2.0 * 0.7071752369554196);
        let c = cos(w0);
        let sq = 2.0 * sqrt(a) * alpha;
        let b0 = a * ((a + 1.0) + (a - 1.0) * c + sq);
        let b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * c);
        let b2 = a * ((a + 1.0) + (a - 1.0) * c - sq);
        let a0 = (a + 1.0) - (a - 1.0) * c + sq;
        let a1 = 2.0 * ((a - 1.0) - (a + 1.0) * c);
        let a2 = (a + 1.0) - (a - 1.0) * c - sq;
        biquad(b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0);
    }
    // a high pass: f0 38.14 Hz, Q 0.5003
    {
        let w0 = 2.0 * CBX_PI * 38.13547087602444 / sr;
        let alpha = sin(w0) / (2.0 * 0.5003270373238773);
        let c = cos(w0);
        let b0 = (1.0 + c) / 2.0;
        let b1 = -(1.0 + c);
        let b2 = (1.0 + c) / 2.0;
        let a0 = 1.0 + alpha;
        let a1 = -2.0 * c;
        let a2 = 1.0 - alpha;
        biquad(b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0);
    }
    let win = (0.4 * sr) as i64;
    let hop = win / 4;
    let neg_inf: f32 = -1.0 / 0.0;
    guard samples.len >= win else { return neg_inf; }
    let n_blocks = 1 + (samples.len - win) / hop;
    var z: f64[>..] = [];
    for b in n_blocks {
        var acc: f64 = 0.0;
        for i in win { acc += y[b * hop + i] * y[b * hop + i]; }
        z.push(acc / win as f64);
    }
    fn gated_mean(thr_lufs: f64) -> f64 {
        var acc: f64 = 0.0;
        var n = 0;
        for v in z {
            if -0.691 + 10.0 * log10(max(v, 1e-30)) > thr_lufs {
                acc += v;
                n++;
            }
        }
        return if n > 0 { acc / n as f64 } else { 0.0 };
    }
    let z_abs = gated_mean(-70.0);
    guard z_abs > 0.0 else { return neg_inf; }
    let thr_rel = -0.691 + 10.0 * log10(z_abs) - 10.0;
    let z_rel = gated_mean(thr_rel);
    guard z_rel > 0.0 else { return neg_inf; }
    return (-0.691 + 10.0 * log10(z_rel)) as f32;
}

// Kaldi's fbank at 16 kHz (torchaudio's kaldi.fbank, CAMPPlus's: the povey window, 512-point FFT,
// the Nyquist bin left out of the banks, the DC removed, preemphasis 0.97, the log energies less
// their mean over time); mel major. The frames.
fn cbx_kaldi_fbank(pcm: const f32[:], n_mel: i64, out: f32[>..]&) -> i64 {
    let frame_len = 400;
    let hop = 160;
    let n_fft = 512;
    let n_bins = n_fft / 2 + 1;
    let sr: f64 = CBX_REF_SR as f64;
    var c = CbxMel { n_mel: n_mel, n_fft: n_fft, .. };
    fill_sin_cos_table(c.sin_vals, c.cos_vals, n_fft);
    for i in frame_len {
        let cc = cos(2.0 * CBX_PI * i as f64 / (frame_len - 1) as f64);
        c.win.push(pow(0.5 - 0.5 * cc, 0.85) as f32);
    }
    fn melf(f: f64) -> f64 { 1127.0 * log(1.0 + f / 700.0) }
    let mel_lo = melf(20.0);
    let mel_hi = melf(sr / 2.0);
    let delta = (mel_hi - mel_lo) / (n_mel + 1) as f64;
    let bin_hz = sr / n_fft as f64;
    c.filters.resize(n_mel * n_bins, 0.0);
    for m in n_mel {
        let left = mel_lo + m as f64 * delta;
        let center = left + delta;
        let right = center + delta;
        for i in n_bins - 1 {
            let f = melf(bin_hz * i as f64);
            if f > left && f < right {
                let w = if f <= center { (f - left) / (center - left) } else { (right - f) / (right - center) };
                c.filters[m * n_bins + i] = w as f32;
            }
        }
    }
    guard pcm.len >= frame_len else { return 0; }
    let n_frames = 1 + (pcm.len - frame_len) / hop;
    out.clear();
    out.resize(n_mel * n_frames, 0.0);
    var fft_in: f32[>..] = [];
    fft_in.resize(n_fft * 2, 0.0);
    var fft_out: f32[>..] = [];
    fft_out.resize(n_fft * 8, 0.0);
    var e: f64[>..] = [];
    var x: f32[>..] = [];
    x.resize(frame_len, 0.0);
    for fr in n_frames {
        for i in frame_len { x[i] = pcm[fr * hop + i] * 1.0; }
        var mean: f64 = 0.0;
        for i in frame_len { mean += x[i] as f64; }
        mean /= frame_len as f64;
        for i in fft_in.len { fft_in[i] = 0.0; }
        fft_in[0] = ((x[0] as f64 - mean) * (1.0 - 0.97) * c.win[0] as f64) as f32;
        for i in 1..frame_len {
            fft_in[i] = (((x[i] as f64 - mean) - 0.97 * (x[i - 1] as f64 - mean)) * c.win[i] as f64) as f32;
        }
        cbx_mel_energies(c, fft_in, fft_out, false, e);
        for m in n_mel { out[m * n_frames + fr] = log(max(e[m], CBX_FLT_EPSILON)) as f32; }
    }
    for m in n_mel {
        var mean: f64 = 0.0;
        for fr in n_frames { mean += out[m * n_frames + fr] as f64; }
        mean /= n_frames as f64;
        for fr in n_frames { out[m * n_frames + fr] -= mean as f32; }
    }
    return n_frames;
}

//
// the x-vector (models/chatterbox-spkenc.cpp: CAMPPlus over the fbank)
//

fn cbx_bn_eps() -> f32 { 1e-5 }

// a batch norm over the channels of x [C, T]; without its weight (affine=False) the mean and
// deviation alone
fn cbx_bn1d(k: NamedGen&, gg: GG&, p: const u8[:], x: ggml::Tensor) -> ggml::Tensor {
    let ctx = gg.ctx;
    let mean = kt(k, str(p, ".running_mean"));
    let sd = ggml::sqrt(ctx, ggml::scale_bias(ctx, kt(k, str(p, ".running_var")), 1.0, cbx_bn_eps()));
    guard kt_has(k, str(p, ".weight")) else { return ggml::div(ctx, ggml::sub(ctx, x, mean), sd); }
    let a = ggml::div(ctx, kt(k, str(p, ".weight")), sd);
    let shift = ggml::sub(ctx, kt(k, str(p, ".bias")), ggml::mul(ctx, mean, a));
    return ggml::add(ctx, ggml::mul(ctx, x, a), shift);
}

// a batch norm over a conv2d's channels [W=T, H=F, C, 1]
fn cbx_bn2d(k: NamedGen&, gg: GG&, p: const u8[:], x: ggml::Tensor) -> ggml::Tensor {
    let ctx = gg.ctx;
    let c = ggml::ne(x, 2);
    let mean = ggml::reshape_4d(ctx, kt(k, str(p, ".running_mean")), 1, 1, c, 1);
    let vr = ggml::reshape_4d(ctx, kt(k, str(p, ".running_var")), 1, 1, c, 1);
    let w = ggml::reshape_4d(ctx, kt(k, str(p, ".weight")), 1, 1, c, 1);
    let b = ggml::reshape_4d(ctx, kt(k, str(p, ".bias")), 1, 1, c, 1);
    let a = ggml::div(ctx, w, ggml::sqrt(ctx, ggml::scale_bias(ctx, vr, 1.0, cbx_bn_eps())));
    let shift = ggml::sub(ctx, b, ggml::mul(ctx, mean, a));
    return ggml::add(ctx, ggml::mul(ctx, x, a), shift);
}

// FCM's residual 2d block, strided on the frequencies alone
fn cbx_res2d(k: NamedGen&, gg: GG&, p: const u8[:], x: ggml::Tensor, stride: i64) -> ggml::Tensor {
    let ctx = gg.ctx;
    var cur = ggml::conv_2d(ctx, kt(k, str(p, ".conv1.weight")), x, 1, stride as! i32, 1, 1, 1, 1);
    cur = ggml::relu(ctx, cbx_bn2d(k, gg, str(p, ".bn1"), cur));
    cur = ggml::conv_2d(ctx, kt(k, str(p, ".conv2.weight")), cur, 1, 1, 1, 1, 1, 1);
    cur = cbx_bn2d(k, gg, str(p, ".bn2"), cur);
    var res = x;
    if kt_has(k, str(p, ".shortcut.0.weight")) {
        res = ggml::conv_2d(ctx, kt(k, str(p, ".shortcut.0.weight")), x, 1, stride as! i32, 0, 0, 1, 1);
        res = cbx_bn2d(k, gg, str(p, ".shortcut.1"), res);
    }
    return ggml::relu(ctx, ggml::add(ctx, cur, res));
}

// a CAM dense TDNN layer: a bottleneck, then a context-gated convolution; [C_in, T] -> [growth, T]
fn cbx_cam_layer(k: NamedGen&, gg: GG&, p: const u8[:], x: ggml::Tensor, dil: i64, segfix: ggml::Tensor) -> ggml::Tensor {
    let ctx = gg.ctx;
    var h = ggml::relu(ctx, cbx_bn1d(k, gg, str(p, ".nonlinear1.batchnorm"), x));
    h = cbx_conv1d(gg, kt(k, str(p, ".linear1.weight")), ggml::NONE, h, 1, 0, 0);
    h = ggml::relu(ctx, cbx_bn1d(k, gg, str(p, ".nonlinear2.batchnorm"), h));
    let lw = kt(k, str(p, ".cam_layer.linear_local.weight"));
    let padding = (ggml::ne(lw, 0) - 1) / 2 * dil;
    let y = cbx_conv1d_dil(gg, lw, ggml::NONE, h, padding, dil);
    // the context: the global mean plus the ceil-mode means of segments of 100
    let t = ggml::ne(h, 1);
    let c = ggml::ne(h, 0);
    let s = (t + 99) / 100;
    let ht = ggml::cont(ctx, ggml::transpose(ctx, h));
    let gmean = ggml::cont(ctx, ggml::transpose(ctx, ggml::mean(ctx, ht)));
    var padded = ht;
    if s * 100 != t { padded = ggml::pad_lr(ctx, ht, 0, (s * 100 - t) as! i32, 0, 0, 0, 0, 0, 0); }
    var pooled = ggml::pool_1d(ctx, padded, ggml::OP_POOL_AVG, 100, 100, 0);
    pooled = ggml::mul(ctx, pooled, segfix);
    var ex = ggml::interpolate(ctx, pooled, s * 100, c, 1, 1, 0);
    ex = ggml::cont(ctx, ggml::view_2d(ctx, ex, t, c, ggml::nb(ex, 1), 0));
    let seg = ggml::cont(ctx, ggml::transpose(ctx, ex));
    var context = ggml::add(ctx, seg, gmean);
    context = cbx_conv1d(gg, kt(k, str(p, ".cam_layer.linear1.weight")), kt(k, str(p, ".cam_layer.linear1.bias")), context, 1, 0, 0);
    context = ggml::relu(ctx, context);
    context = cbx_conv1d(gg, kt(k, str(p, ".cam_layer.linear2.weight")), kt(k, str(p, ".cam_layer.linear2.bias")), context, 1, 0, 0);
    return ggml::mul(ctx, y, ggml::sigmoid(ctx, context));
}

// the fbank [T, 80] (mel major) -> the raw x-vector [192]
fn cbx_xvec(k: NamedGen&, fbank: const f32[:], t: i64, out: f32[>..]&) {
    var gg = cbx_graph_new();
    let ctx = gg.ctx;
    let t1 = (t - 1) / 2 + 1;
    let s = (t1 + 99) / 100;
    let segfix = ggml::new_tensor_1d(ctx, ggml::TYPE_F32, s);
    ggml::set_name(segfix, "inp_segfix");
    ggml::set_input(segfix);
    let inp = kinput(gg, "inp_raw", ggml::TYPE_F32, t, 80);
    // FCM's 2d front: [T, 80, 1] -> [T, 10, 32] -> [320, T]
    var x = ggml::reshape_4d(ctx, inp, t, 80, 1, 1);
    x = ggml::conv_2d(ctx, kt(k, "a.spk.head.conv1.weight"), x, 1, 1, 1, 1, 1, 1);
    x = ggml::relu(ctx, cbx_bn2d(k, gg, "a.spk.head.bn1", x));
    x = cbx_res2d(k, gg, "a.spk.head.layer1.0", x, 2);
    x = cbx_res2d(k, gg, "a.spk.head.layer1.1", x, 1);
    x = cbx_res2d(k, gg, "a.spk.head.layer2.0", x, 2);
    x = cbx_res2d(k, gg, "a.spk.head.layer2.1", x, 1);
    x = ggml::conv_2d(ctx, kt(k, "a.spk.head.conv2.weight"), x, 1, 2, 1, 1, 1, 1);
    x = ggml::relu(ctx, cbx_bn2d(k, gg, "a.spk.head.bn2", x));
    x = ggml::reshape_2d(ctx, x, t, 320);
    x = ggml::cont(ctx, ggml::transpose(ctx, x));
    // a TDNN of 5 strided 2 over time, then the three CAM dense blocks
    x = cbx_conv1d(gg, kt(k, "a.spk.xvector.tdnn.linear.weight"), ggml::NONE, x, 2, 2, 2);
    x = ggml::relu(ctx, cbx_bn1d(k, gg, "a.spk.xvector.tdnn.nonlinear.batchnorm", x));
    let block_dil = [1, 2, 2];
    for bi in 1..4 {
        let bp = str("a.spk.xvector.block", bi);
        var li = 1;
        while kt_has(k, str(bp, ".tdnnd", li, ".linear1.weight")) {
            let o = cbx_cam_layer(k, gg, str(bp, ".tdnnd", li), x, block_dil[bi - 1], segfix);
            x = ggml::concat(ctx, x, o, 0);
            li++;
        }
        let tp = str("a.spk.xvector.transit", bi);
        x = ggml::relu(ctx, cbx_bn1d(k, gg, str(tp, ".nonlinear.batchnorm"), x));
        x = cbx_conv1d(gg, kt(k, str(tp, ".linear.weight")), ggml::NONE, x, 1, 0, 0);
    }
    x = ggml::relu(ctx, cbx_bn1d(k, gg, "a.spk.xvector.out_nonlinear.batchnorm", x));
    // statistics pooling: the mean and the unbiased deviation over time -> [1024, 1]
    let xt = ggml::cont(ctx, ggml::transpose(ctx, x));
    let mean = ggml::mean(ctx, xt);
    let m2 = ggml::mean(ctx, ggml::mul(ctx, xt, xt));
    var variance = ggml::sub(ctx, m2, ggml::mul(ctx, mean, mean));
    variance = ggml::scale(ctx, variance, t1 as f32 / (t1 - 1) as f32);
    let sd = ggml::sqrt(ctx, ggml::relu(ctx, variance));
    let stats = ggml::concat(ctx, ggml::cont(ctx, ggml::transpose(ctx, mean)), ggml::cont(ctx, ggml::transpose(ctx, sd)), 0);
    let dw = ggml::reshape_2d(ctx, kt(k, "a.spk.xvector.dense.linear.weight"), 1024, 192);
    var emb = ggml::mul_mat(ctx, dw, stats);
    emb = cbx_bn1d(k, gg, "a.spk.xvector.dense.nonlinear.batchnorm", emb);
    emb = ggml::cont(ctx, ggml::reshape_1d(ctx, emb, 192));
    koutput(gg, "out_xvec", emb);
    kokoro_alloc(k, gg);
    var sf: f32[>..] = [];
    sf.resize(s, 1.0);
    sf[s - 1] = 100.0 / (t1 - (s - 1) * 100) as f32;
    ggml::backend_set_f32(segfix, sf);
    ggml::backend_set_f32(inp, fbank);
    kokoro_compute(k, gg);
    kokoro_get(emb, out);
    ggml::free(gg.ctx);
}

//
// the S3 tokenizer (build_s3tok) and its FSQ
//

// a log-mel [T, 128] (mel major) -> its tokens, and the talker's speech rows of them when rows
fn cbx_s3tok(k: NamedGen&, fa: bool, mel: const f32[:], t: i64, codes: i32[>..]&, rows: f32[>..]&, want_rows: bool) {
    var gg = cbx_graph_new();
    let ctx = gg.ctx;
    let n_head = 20;
    let d_head = 64;
    let t1 = (t - 1) / 2 + 1;
    let t2 = (t1 - 1) / 2 + 1;
    let inp = kinput(gg, "inp_raw", ggml::TYPE_F32, t, 128);
    let pos = ggml::new_tensor_1d(ctx, ggml::TYPE_I32, t2);
    ggml::set_name(pos, "inp_pos");
    ggml::set_input(pos);
    var x = ggml::cont(ctx, ggml::transpose(ctx, inp));
    x = cbx_conv1d(gg, kt(k, "a.s3tok.encoder.conv1.weight"), kt(k, "a.s3tok.encoder.conv1.bias"), x, 2, 1, 1);
    x = ggml::gelu_erf(ctx, x);
    x = cbx_conv1d(gg, kt(k, "a.s3tok.encoder.conv2.weight"), kt(k, "a.s3tok.encoder.conv2.bias"), x, 2, 1, 1);
    x = ggml::gelu_erf(ctx, x);
    var bi = 0;
    while kt_has(k, str("a.s3tok.encoder.blocks.", bi, ".attn_ln.weight")) {
        let p = str("a.s3tok.encoder.blocks.", bi);
        var res = x;
        var cur = cbx_norm(k, gg, str(p, ".attn_ln"), x);
        var q = cbx_lin(k, gg, str(p, ".attn.query"), cur);
        var kk = ggml::mul_mat(ctx, kt(k, str(p, ".attn.key.weight")), cur);
        var v = cbx_lin(k, gg, str(p, ".attn.value"), cur);
        // FSMN's memory: a depthwise convolution over time on v plus v, added to the attention's output
        var fsm = ggml::cont(ctx, ggml::transpose(ctx, v));
        {
            let w = kt(k, str(p, ".attn.fsmn_block.weight"));
            let m = ggml::conv_1d_dw(ctx, w, fsm, 1, ((ggml::ne(w, 0) - 1) / 2) as! i32, 1);
            fsm = ggml::add(ctx, ggml::reshape_2d(ctx, m, ggml::ne(fsm, 0), ggml::ne(fsm, 1)), fsm);
        }
        fsm = ggml::cont(ctx, ggml::transpose(ctx, fsm));
        q = ggml::reshape_3d(ctx, q, d_head, n_head, t2);
        kk = ggml::reshape_3d(ctx, kk, d_head, n_head, t2);
        v = ggml::reshape_3d(ctx, v, d_head, n_head, t2);
        q = ggml::rope_ext(ctx, q, pos, ggml::NONE, d_head as! i32, ggml::ROPE_TYPE_NEOX, 0, 10000.0, 1.0, 0.0, 1.0, 0.0, 0.0);
        kk = ggml::rope_ext(ctx, kk, pos, ggml::NONE, d_head as! i32, ggml::ROPE_TYPE_NEOX, 0, 10000.0, 1.0, 0.0, 1.0, 0.0, 0.0);
        let o = cbx_attn(gg, fa, kt(k, str(p, ".attn.out.weight")), kt(k, str(p, ".attn.out.bias")), q, kk, v, 1.0 / sqrt(d_head as f32));
        x = ggml::add(ctx, res, ggml::add(ctx, o, fsm));
        res = x;
        cur = cbx_norm(k, gg, str(p, ".mlp_ln"), x);
        cur = cbx_lin(k, gg, str(p, ".mlp.0"), cur);
        cur = ggml::gelu_erf(ctx, cur);
        cur = cbx_lin(k, gg, str(p, ".mlp.2"), cur);
        x = ggml::add(ctx, res, cur);
        bi++;
    }
    x = cbx_lin(k, gg, "a.s3tok.quantizer._codebook.project_down", x);
    x = ggml::tanh(ctx, x);
    koutput(gg, "out_fsq", x);
    kokoro_alloc(k, gg);
    var pp: i32[>..] = [];
    for i in t2 { pp.push(i as! i32); }
    ggml::backend_set_i32(pos, pp);
    ggml::backend_set_f32(inp, mel);
    kokoro_compute(k, gg);
    var h: f32[>..] = [];
    kokoro_get(x, h);
    ggml::free(gg.ctx);
    // FSQ rounded to base 3: h in (-1, 1) gives the digits 0, 1, 2
    let n_tok = h.len / 8;
    codes.clear();
    for tt in n_tok {
        var code: i32 = 0;
        var i = 7;
        while i >= 0 {
            let d = round(h[tt * 8 + i] * 0.9990000128746033) as i32 + 1;
            code = code * 3 + d;
            i--;
        }
        codes.push(code);
    }
    rows.clear();
    if want_rows {
        let tab = kt(k, "a.gen.code.out_embd.weight");
        let n_e = ggml::ne(tab, 0);
        var all = kokoro_read_any(k, "a.gen.code.out_embd.weight");
        // the multilingual variant adds its learned positions, as its perceiver expects
        let pos = kokoro_read_any(k, "a.gen.t3.speech_pos_emb");
        for c, t in codes {
            let r0 = rows.len;
            rows.append(all[c * n_e..(c + 1) * n_e]);
            if pos.len > 0 { for j in n_e { rows[r0 + j] += pos[t * n_e + j]; } }
        }
    }
}

//
// the voice from a clip (cbx_ref_encode)
//

// the voice encoder (embeds_from_wavs): a 3-layer LSTM over each window of 160 frames, the
// windows' normalized embeddings averaged and normalized; then the speaker's conditioning row
fn cbx_ve_row(k: NamedGen&, mel: const f32[:], n_frames: i64, row: f32[>..]&) -> bool {
    let n_mel = 40;
    let n_partial = 160;
    let n_h = 256;
    let step = round(16000.0 as f64 / 1.3 / n_partial as f64) as i64;
    if n_frames < n_partial || mel.len < n_frames * n_mel {
        write_stderr("cbx_ref_cond: voice encoder mel too short\n");
        return false;
    }
    let n_wins = (n_frames - n_partial) / step + 1;
    var w_ih: f32[>..] = [];
    var w_hh: f32[>..] = [];
    var b_ih: f32[>..] = [];
    var b_hh: f32[>..] = [];
    var ih0: i64[>..] = [];
    for l in 3 {
        let n_in = if l == 0 { n_mel } else { n_h };
        ih0.push(w_ih.len);
        w_ih.append(kokoro_read(k, str("a.ve.lstm.weight_ih_l", l), 4 * n_h * n_in));
        w_hh.append(kokoro_read(k, str("a.ve.lstm.weight_hh_l", l), 4 * n_h * n_h));
        b_ih.append(kokoro_read(k, str("a.ve.lstm.bias_ih_l", l), 4 * n_h));
        b_hh.append(kokoro_read(k, str("a.ve.lstm.bias_hh_l", l), 4 * n_h));
    }
    let w_proj = kokoro_read(k, "a.ve.proj.weight", n_h * n_h);
    let b_proj = kokoro_read(k, "a.ve.proj.bias", n_h);
    var ve: f32[>..] = [];
    ve.resize(n_h, 0.0);
    var h: f32[>..] = [];
    h.resize(3 * n_h, 0.0);
    var c: f32[>..] = [];
    c.resize(3 * n_h, 0.0);
    var g: f32[>..] = [];
    g.resize(4 * n_h, 0.0);
    var inb: f32[>..] = [];
    for p in n_wins {
        for i in h.len { h[i] = 0.0; c[i] = 0.0; }
        for t in n_partial {
            inb.clear();
            inb.append(mel[(p * step + t) * n_mel..(p * step + t + 1) * n_mel]);
            var n_in = n_mel;
            for l in 3 {
                for j in 4 * n_h {
                    var acc: f64 = (b_ih[l * 4 * n_h + j] + b_hh[l * 4 * n_h + j]) as f64;      // summed in float, as llama.cpp
                    let wi = ih0[l] + j * n_in;
                    for i in n_in { acc += w_ih[wi + i] as f64 * inb[i] as f64; }
                    let wh = (l * 4 * n_h + j) * n_h;
                    for i in n_h { acc += w_hh[wh + i] as f64 * h[l * n_h + i] as f64; }
                    g[j] = acc as f32;
                }
                // torch's gate order: input, forget, cell, output
                for i in n_h {
                    let gi: f32 = 1.0 / (1.0 + exp(-g[i]));
                    let gf: f32 = 1.0 / (1.0 + exp(-g[i + n_h]));
                    let gc = tanh(g[i + 2 * n_h]);
                    let go: f32 = 1.0 / (1.0 + exp(-g[i + 3 * n_h]));
                    c[l * n_h + i] = gf * c[l * n_h + i] + gi * gc;
                    h[l * n_h + i] = go * tanh(c[l * n_h + i]);
                }
                inb.clear();
                inb.append(h[l * n_h..(l + 1) * n_h]);
                n_in = n_h;
            }
        }
        // the window's embedding: projected, relu'd, normalized
        var e: f32[>..] = [];
        var norm: f64 = 0.0;
        for o in n_h {
            var acc: f64 = b_proj[o] as f64;
            for i in n_h { acc += w_proj[o * n_h + i] as f64 * h[2 * n_h + i] as f64; }
            let v = max(acc, 0.0) as f32;
            e.push(v);
            norm += v as f64 * v as f64;
        }
        norm = sqrt(norm);
        for o in n_h { ve[o] += (e[o] as f64 / norm) as f32; }
    }
    var norm: f64 = 0.0;
    for v in ve { norm += v as f64 * v as f64; }
    norm = sqrt(norm);
    for o in n_h { ve[o] = (ve[o] as f64 / norm) as f32; }
    // the speaker's projection row
    let n_e = ggml::ne(kt(k, "a.cenc.spkr_enc.weight"), 1);
    let w_spkr = kokoro_read(k, "a.cenc.spkr_enc.weight", n_e * n_h);
    let b_spkr = kokoro_read(k, "a.cenc.spkr_enc.bias", n_e);
    row.clear();
    for o in n_e {
        var acc: f64 = b_spkr[o] as f64;
        for i in n_h { acc += w_spkr[o * n_h + i] as f64 * ve[i] as f64; }
        row.push(acc as f32);
    }
    return true;
}

// The multilingual conditioning's perceiver (cbx_ref_cond): its shared attention block as cross
// attention of the query over the reference speech rows, then as self attention; 32 rows of n_e.
fn cbx_perceiver(k: NamedGen&, pse: const f32[:], n_e: i64, out: f32[>..]&) {
    let n_head = 4;
    let n_ee = n_e * n_e;
    let query = kokoro_read_any(k, "a.cenc.perceiver.pre_attention_query");
    let ln_w = kokoro_read(k, "a.cenc.perceiver.attn.norm.weight", n_e);
    let ln_b = kokoro_read(k, "a.cenc.perceiver.attn.norm.bias", n_e);
    let wq = kokoro_read(k, "a.cenc.perceiver.attn.to_q.weight", n_ee);
    let bq = kokoro_read(k, "a.cenc.perceiver.attn.to_q.bias", n_e);
    let wk = kokoro_read(k, "a.cenc.perceiver.attn.to_k.weight", n_ee);
    let bk = kokoro_read(k, "a.cenc.perceiver.attn.to_k.bias", n_e);
    let wv = kokoro_read(k, "a.cenc.perceiver.attn.to_v.weight", n_ee);
    let bv = kokoro_read(k, "a.cenc.perceiver.attn.to_v.bias", n_e);
    let wo = kokoro_read(k, "a.cenc.perceiver.attn.proj_out.weight", n_ee);
    let bo = kokoro_read(k, "a.cenc.perceiver.attn.proj_out.bias", n_e);
    let d_head = n_e / n_head;
    fn layer_norm(x: const f32[:], o: f32[:]) {
        var mean: f64 = 0.0;
        var v: f64 = 0.0;
        for i in n_e { mean += x[i] as f64; }
        mean /= n_e as f64;
        for i in n_e { v += (x[i] as f64 - mean) * (x[i] as f64 - mean); }
        let sd = sqrt(v / n_e as f64 + 1e-5);
        for i in n_e { o[i] = ((x[i] as f64 - mean) / sd * ln_w[i] as f64 + ln_b[i] as f64) as f32; }
    }
    fn linear(w: const f32[:], b: const f32[:], x: const f32[:], n_rows: i64, o: f32[>..]&) {
        o.clear();
        o.resize(n_rows * n_e, 0.0);
        for r in n_rows {
            for oo in n_e {
                var acc: f64 = b[oo] as f64;
                for i in n_e { acc += w[oo * n_e + i] as f64 * x[r * n_e + i] as f64; }
                o[r * n_e + oo] = acc as f32;
            }
        }
    }
    fn attn_block(x1: const f32[:], n1: i64, x2: const f32[:], n2: i64, o: f32[>..]&) {
        var nx1: f32[>..] = [];
        nx1.resize(n1 * n_e, 0.0);
        var nx2: f32[>..] = [];
        nx2.resize(n2 * n_e, 0.0);
        for r in n1 { layer_norm(x1[r * n_e..(r + 1) * n_e], nx1[r * n_e..(r + 1) * n_e]); }
        for r in n2 { layer_norm(x2[r * n_e..(r + 1) * n_e], nx2[r * n_e..(r + 1) * n_e]); }
        var q: f32[>..] = [];
        var kk: f32[>..] = [];
        var v: f32[>..] = [];
        linear(wq, bq, nx1, n1, q);
        linear(wk, bk, nx2, n2, kk);
        linear(wv, bv, nx2, n2, v);
        var ctxt: f32[>..] = [];
        ctxt.resize(n1 * n_e, 0.0);
        var sc: f64[>..] = [];
        sc.resize(n2, 0.0);
        for hd in n_head {
            let off = hd * d_head;
            for t in n1 {
                var mx: f64 = -1e30;
                for s2 in n2 {
                    var acc: f64 = 0.0;
                    for i in d_head { acc += q[t * n_e + off + i] as f64 * kk[s2 * n_e + off + i] as f64; }
                    sc[s2] = acc / sqrt(d_head as f64);
                    mx = max(mx, sc[s2]);
                }
                var sum: f64 = 0.0;
                for s2 in n2 {
                    sc[s2] = exp(sc[s2] - mx);
                    sum += sc[s2];
                }
                for i in d_head {
                    var acc: f64 = 0.0;
                    for s2 in n2 { acc += sc[s2] * v[s2 * n_e + off + i] as f64; }
                    ctxt[t * n_e + off + i] = (acc / sum) as f32;
                }
            }
        }
        linear(wo, bo, ctxt, n1, o);
        for i in o.len { o[i] += x1[i]; }
    }
    let n_q = query.len / n_e;
    var pre: f32[>..] = [];
    attn_block(query, n_q, pse, pse.len / n_e, pre);
    attn_block(pre, n_q, pre, n_q, out);
}

// A speaker clip (its bytes, any format decode_audio takes) into the voice: the talker's
// conditioning rows (the speaker row, then the reference speech rows; multilingual: the
// speaker row, the perceiver's rows over the reference speech, the emotion row) and the
// flow's reference.
fn cbx_encode_speaker(k: NamedGen&, fa: bool, bytes: const u8[:]) -> bool {
    var pcm: f32[>..] = [];
    guard decode_audio(bytes, CBX_REF_SR, pcm) else { return false; }
    let mtl = kt_has(k, "a.cenc.perceiver.pre_attention_query");
    // Turbo normalizes the whole clip's loudness first
    let lufs = if mtl { -1.0 / 0.0 } else { cbx_lufs(pcm, CBX_REF_SR) };
    if lufs != -1.0 / 0.0 {
        let gain = pow(10.0 as f32, (-27.0 - lufs) / 20.0);
        if gain == gain && gain - gain == 0.0 && gain > 0.0 { for i in pcm.len { pcm[i] *= gain; } }
    }
    let gen_cap = 10 * CBX_REF_SR;
    let t3_cap = (if mtl { 6 } else { 15 }) * CBX_REF_SR;
    // [0] the fbank of the flow-capped clip -> the x-vector
    var fb: f32[>..] = [];
    let n_fb = cbx_kaldi_fbank(pcm[..min(pcm.len, gen_cap)], 80, fb);
    guard n_fb > 0 else { return false; }
    cbx_xvec(k, fb, n_fb, cbx_spk_xvec);
    // [1], [2] the S3 tokenizer's log-mels at the flow's and the talker's caps, padded to whole tokens of 40 ms
    var s3c = CbxMel { .. };
    cbx_mel_init(s3c, 400, 128, CBX_REF_SR, 0.0);
    fn s3_entry(cap: i64, mel: f32[>..]&) -> i64 {
        var clip: f32[>..] = [];
        clip.append(pcm[..min(pcm.len, cap)]);
        clip.resize((clip.len + 639) / 640 * 640, 0.0);
        return cbx_s3tok_log_mel(s3c, clip, mel);
    }
    var mel1: f32[>..] = [];
    let n1 = s3_entry(gen_cap, mel1);
    var mel2: f32[>..] = [];
    let n2 = s3_entry(t3_cap, mel2);
    guard n1 > 0 && n2 > 0 else { return false; }
    var t3_codes: i32[>..] = [];
    var t3_rows: f32[>..] = [];
    var none: f32[>..] = [];
    cbx_s3tok(k, fa, mel1, n1, cbx_spk_tokens, none, false);
    cbx_s3tok(k, fa, mel2, n2, t3_codes, t3_rows, true);
    // [3] S3Gen's prompt features of the flow-capped clip at 24 kHz
    {
        var clip: f32[>..] = [];
        clip.append(pcm[..min(pcm.len, gen_cap)]);
        clip.resize((clip.len + 639) / 640 * 640, 0.0);
        var pcm24: f32[>..] = [];
        cbx_upsample_3_2(clip, pcm24);
        var mc = CbxMel { .. };
        cbx_mel_init(mc, 1920, 80, 24000, 8000.0);
        let n3 = cbx_matcha_log_mel(mc, pcm24, cbx_spk_feat);
        guard n3 > 0 else { return false; }
        if n3 != 2 * cbx_spk_tokens.len {
            write_stderr(str("cbx_ref_encode: reference mel length ", n3, " does not match ", cbx_spk_tokens.len, " codes\n"));
            return false;
        }
    }
    // [4] the voice encoder's mel of the clip with its silences trimmed, padded to the grid of
    // windows of 160 frames (rate 1.3)
    var ve_mel: f32[>..] = [];
    var n4 = 0;
    {
        let t0, t1 = cbx_trim_silence(pcm, 20.0);
        guard t1 > t0 else { return false; }
        var vc = CbxMel { .. };
        cbx_mel_init(vc, 400, 40, CBX_REF_SR, 8000.0);
        let n_frames = cbx_ve_mel(vc, pcm[t0..t1], ve_mel);
        guard n_frames > 0 else { return false; }
        let n_mel = 40;
        let n_partial = 160;
        let step = round(16000.0 as f64 / 1.3 / n_partial as f64) as i64;
        var n_wins = max(n_frames - n_partial + step, 0) / step;
        let rem = max(n_frames - n_partial + step, 0) % step;
        if n_wins == 0 || (rem + n_partial - step) as f64 / n_partial as f64 >= 0.8 { n_wins++; }
        n4 = n_partial + step * (n_wins - 1);
        ve_mel.resize(n4 * n_mel, 0.0);
    }
    var spk_row: f32[>..] = [];
    guard cbx_ve_row(k, ve_mel, n4, spk_row) else { return false; }
    cbx_spk_rows.clear();
    cbx_spk_rows.append(spk_row);
    if mtl {
        let n_e = spk_row.len;
        var p32: f32[>..] = [];
        cbx_perceiver(k, t3_rows, n_e, p32);
        cbx_spk_rows.append(p32);
        // the emotion row, at the reference's exaggeration of 0.5
        let emo = kokoro_read(k, "a.cenc.emotion_adv_fc.weight", n_e);
        for i in n_e { cbx_spk_rows.push(emo[i] * 0.5); }
    } else {
        cbx_spk_rows.append(t3_rows);
    }
    return true;
}
