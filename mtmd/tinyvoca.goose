// tiny-voca's speech, from its mmproj: the phonemes' encoder states (the text
// model, fed rows of phoneme, stress and voice), a duration for each token
// (two convolutions), the states repeated into frames through the prosody
// stack (pitch, voicing, energy) and the acoustic stack, whose heads give each
// frame's cepstra and gains; a harmonic source (a band-limited pulse train at
// the pitch) and a noise source filtered by them, summed at 24 kHz. The two
// stacks are text models of the tiny-voca architecture over the mmproj's
// layers, each run in a context of its own.
// port-of: tools/mtmd/models/tiny-voca.cpp
// port-of: tools/mtmd/mtmd-model.cpp (tiny_voca) tools/mtmd/mtmd.cpp (mtmd_tiny_voca_stack_load, tiny_voca_stack, mtmd_gen_wav_tiny_voca) tools/mtmd/mtmd-helper-gen.cpp (tiny_voca_gen_audio_pipeline)
import std;
import math;
import ggml from "../ggml";
import ggml.gguf;
import llama from "../llama";
import llama.vocab;
import llama.model;
import llama.context;
import llama.sampler;
import common.tts_g2p;
import .gen_audio;
import .audio;
import .kokoro;
namespace mtmd;

let TV_N_PROSODY_LAYER = 2;
let TV_N_ACOUSTIC_LAYER = 5;
let TV_N_MAX_TOKENS = 512;
let TV_N_MAX_FRAMES = 3000;
let TV_HOP = 256;            // samples per frame
let TV_N_CEP_CAUSAL = 80;
let TV_N_CEP_ANTI = 16;
let TV_N_NOISE_CEP = 32;
let TV_HARM_FFT = 512;
let TV_HARM_HOP = 128;
let TV_HARM_STEPS = 2;       // TV_HOP / TV_HARM_HOP
let TV_NOISE_FFT = 256;
let TV_NOISE_HOP = 64;
let TV_NOISE_STEPS = 4;      // TV_HOP / TV_NOISE_HOP
let TV_N_VOC = 134;          // the causal and anti-causal cepstra, the harmonic gains, the noise's cepstra and gains
let TV_ROPE_THETA: f32 = 10000.0;
let TV_SAMPLE_RATE: f32 = 24000.0;
let TV_HARMONIC_LIMIT: f32 = 0.47;   // the highest harmonic, relative to the sample rate
let TV_F0_REF: f32 = 200.0;          // Hz, log F0 is predicted relative to it
let TV_F0_MIN: f32 = 50.0;
let TV_F0_MAX: f32 = 600.0;
let TV_MAX_DUR: f32 = 400.0;         // frames a token, before the speed
let TV_PI: f64 = 3.14159265358979323846;

// the mmproj, its host tables and the stacks
var tv_token_class: f32[>..] = [];
var tv_frame_pos_w: f32[>..] = [];
var tv_frame_pos_b: f32[>..] = [];
var tv_prosody_head_w: f32[>..] = [];
var tv_prosody_head_b: f32[>..] = [];
var tv_prosody_proj_w: f32[>..] = [];
var tv_prosody_proj_b: f32[>..] = [];
var tv_tok_emb: f32[>..] = [];
var tv_str_emb: f32[>..] = [];
var tv_eps: f32 = 0.0;


// Whether the mmproj generates tiny-voca's audio.
fn is_tiny_voca(path: const u8[:]) -> bool {
    let meta = gguf::init_from_file(path);
    guard meta.p != 0 else { return false; }
    var proj: u8[>..] = [];
    let pid = gguf::find_key(meta, "clip.gen.audio.projector_type");
    if pid >= 0 { gguf::get_val_str(meta, pid, proj); }
    return proj == "tiny_voca";
}

fn tv_key_u32(k: NamedGen&, key: const u8[:]) -> u32 {
    let id = gguf::find_key(k.meta, key);
    guard id >= 0 else { abort(str("mmproj: key not found: ", key)); }
    return gguf::get_val_u32(k.meta, id) as! u32;
}

// mtmd_tiny_voca_stack_load: the layers under prefix as a tiny-voca text model,
// n_layer of them, its keys made from the mmproj's
fn tv_stack_load(k: NamedGen&, m: model::Model&, path: const u8[:], prefix: const u8[:], n_layer: i64, gpu: bool) {
    let keys = gguf::init_empty();
    gguf::set_val_str(keys, "general.architecture", "tiny-voca");
    gguf::set_val_str(keys, "tokenizer.ggml.model", "none");
    gguf::set_val_u32(keys, "tiny-voca.vocab_size", 1);
    gguf::set_val_u32(keys, "tiny-voca.context_length", TV_N_MAX_FRAMES as! u32);
    gguf::set_val_u32(keys, "tiny-voca.embedding_length", tv_key_u32(k, "clip.gen.audio.embedding_length"));
    gguf::set_val_u32(keys, "tiny-voca.feed_forward_length", tv_key_u32(k, "clip.gen.audio.feed_forward_length"));
    gguf::set_val_u32(keys, "tiny-voca.block_count", n_layer as! u32);
    gguf::set_val_u32(keys, "tiny-voca.attention.head_count", tv_key_u32(k, "clip.gen.audio.attention.head_count"));
    gguf::set_val_u32(keys, "tiny-voca.attention.head_count_kv", tv_key_u32(k, "clip.gen.audio.attention.head_count"));
    gguf::set_val_f32(keys, "tiny-voca.attention.layer_norm_epsilon", tv_eps);
    gguf::set_val_f32(keys, "tiny-voca.rope.freq_base", TV_ROPE_THETA);
    gguf::set_val_bool(keys, "tiny-voca.attention.causal", false);
    // its tensors: 18 a layer and the output norm's two
    var n_tensors = 0;
    var name: u8[>..] = [];
    for id in gguf::get_n_tensors(k.meta) {
        name.clear();
        gguf::get_tensor_name(k.meta, id, name);
        if starts_with(name, str(prefix, "blk.")) || starts_with(name, str(prefix, "output_norm.")) { n_tensors++; }
    }
    if n_tensors != n_layer * 18 + 2 { abort(str("tiny_voca: unexpected tensors under ", prefix, " in the mmproj")); }
    model::load_owned(m, path, prefix, keys, gpu);
}

// The mmproj (mtmd_init_from_file): its tensors, the tables the host reads, the
// letter-to-sound model, the two stacks.
fn tv_load(k: NamedGen&, pro: model::Model&, aco: model::Model&, path: const u8[:], n_threads: i32, use_gpu: bool) {
    kokoro_load(k, path, n_threads, use_gpu);
    let eid = gguf::find_key(k.meta, "clip.gen.audio.attention.layer_norm_epsilon");
    guard eid >= 0 else { abort("mmproj: key not found: clip.gen.audio.attention.layer_norm_epsilon"); }
    tv_eps = gguf::get_val_f32(k.meta, eid);
    let n_embd = k.n_embd;
    let harm_w = kt(k, "a.gen.voc.harmonic.weight");
    let noise_w = kt(k, "a.gen.voc.noise.weight");
    let dur_out_w = kt(k, "a.gen.dur.out.weight");
    if ggml::ne(harm_w, 0) != n_embd || ggml::ne(harm_w, 1) != TV_N_CEP_CAUSAL + TV_N_CEP_ANTI + TV_HARM_STEPS ||
       ggml::ne(noise_w, 0) != n_embd || ggml::ne(noise_w, 1) != TV_N_NOISE_CEP + TV_NOISE_STEPS || ggml::ne(dur_out_w, 1) != 2 {
        abort("load_tensors: tiny_voca: unexpected head shape\n");
    }
    let n_vocab = ggml::ne(kt(k, "a.gen.tok_embd.weight"), 1);
    tv_token_class.clear();
    tv_token_class.append(kokoro_read(k, "a.gen.token_class", n_vocab));
    tv_frame_pos_w.clear();
    tv_frame_pos_w.append(kokoro_read(k, "a.gen.frame_pos.weight", 3 * n_embd));
    tv_frame_pos_b.clear();
    tv_frame_pos_b.append(kokoro_read(k, "a.gen.frame_pos.bias", n_embd));
    tv_prosody_head_w.clear();
    tv_prosody_head_w.append(kokoro_read(k, "a.gen.prosody_head.weight", 3 * n_embd));
    tv_prosody_head_b.clear();
    tv_prosody_head_b.append(kokoro_read(k, "a.gen.prosody_head.bias", 3));
    tv_prosody_proj_w.clear();
    tv_prosody_proj_w.append(kokoro_read(k, "a.gen.prosody_proj.weight", 3 * n_embd));
    tv_prosody_proj_b.clear();
    tv_prosody_proj_b.append(kokoro_read(k, "a.gen.prosody_proj.bias", n_embd));
    tv_tok_emb.clear();
    tv_tok_emb.append(kokoro_read(k, "a.gen.tok_embd.weight", n_vocab * n_embd));
    tv_str_emb.clear();
    tv_str_emb.append(kokoro_read(k, "a.gen.stress_embd.weight", 3 * n_embd));
    // the unknown-word model, optional
    tts_g2p::clear();
    if kt_has(k, "a.gen.g2p.embed.weight") {
        let e = kt(k, "a.gen.g2p.embed.weight");
        guard kt_has(k, "a.gen.g2p.gru.weight_hh_l0") && ggml::ne(e, 1) == tts_g2p::N_LETTER + 1 else { abort("load_tensors: tiny_voca: unexpected g2p model\n"); }
        let w = ggml::ne(e, 0);
        let h = ggml::ne(kt(k, "a.gen.g2p.gru.weight_hh_l0"), 0);
        tts_g2p::n_width = w;
        tts_g2p::n_hidden = h;
        tts_g2p::embd.append(kokoro_read(k, "a.gen.g2p.embed.weight", w * (tts_g2p::N_LETTER + 1)));
        tts_g2p::slot.append(kokoro_read(k, "a.gen.g2p.slot", w * tts_g2p::N_SLOT));
        var il = 0;
        while kt_has(k, str("a.gen.g2p.gru.weight_ih_l", il)) {
            for dir in ["", "_reverse"] {
                let sfx = str("_l", il, dir);
                tts_g2p::w_ih.append(kokoro_read(k, str("a.gen.g2p.gru.weight_ih", sfx), (if il == 0 { w } else { 2 * h }) * 3 * h));
                tts_g2p::w_hh.append(kokoro_read(k, str("a.gen.g2p.gru.weight_hh", sfx), h * 3 * h));
                tts_g2p::b_ih.append(kokoro_read(k, str("a.gen.g2p.gru.bias_ih", sfx), 3 * h));
                tts_g2p::b_hh.append(kokoro_read(k, str("a.gen.g2p.gru.bias_hh", sfx), 3 * h));
                tts_g2p::n_dirs++;
            }
            il++;
        }
        tts_g2p::out_w.append(kokoro_read(k, "a.gen.g2p.out.weight", 2 * h * (tts_g2p::N_SYMBOL + 1)));
        tts_g2p::out_b.append(kokoro_read(k, "a.gen.g2p.out.bias", tts_g2p::N_SYMBOL + 1));
    }
    let gpu = k.gpu_backend.p != 0;
    tv_stack_load(k, pro, path, "a.gen.prosody.", TV_N_PROSODY_LAYER, gpu);
    tv_stack_load(k, aco, path, "a.gen.acoustic.", TV_N_ACOUSTIC_LAYER, gpu);
}

// a same-length convolution of 3 taps: x [T, IC], w [3, IC, OC] -> [T, OC]
fn tv_conv3(gg: GG&, x: ggml::Tensor, w: ggml::Tensor, b: ggml::Tensor) -> ggml::Tensor {
    let ctx = gg.ctx;
    let col = ggml::im2col(ctx, w, x, 1, 0, 1, 0, 1, 0, false, ggml::TYPE_F32);
    let y = ggml::mul_mat(ctx, ggml::reshape_2d(ctx, col, ggml::ne(col, 0), ggml::ne(col, 1) * ggml::ne(col, 2)),
                          ggml::reshape_2d(ctx, w, ggml::ne(w, 0) * ggml::ne(w, 1), ggml::ne(w, 2)));
    return ggml::add(ctx, y, ggml::reshape_2d(ctx, b, 1, ggml::ne(b, 0)));
}

fn tv_norm(gg: GG&, cur: ggml::Tensor, w: ggml::Tensor, b: ggml::Tensor) -> ggml::Tensor {
    let ctx = gg.ctx;
    return ggml::add(ctx, ggml::mul(ctx, ggml::norm(ctx, cur, tv_eps), w), b);
}

// mtmd_graph_tiny_voca: rows of n_embd features -> the duration predictor's two
// outputs a row (dur), or the source-filter heads' TV_N_VOC
fn tv_graph(k: NamedGen&, feats: const f32[:], dur: bool, out: f32[>..]&) {
    var gg = gen_graph_new();
    let ctx = gg.ctx;
    let n_rows = feats.len / k.n_embd;
    let inp = kinput(gg, "inp_feats", ggml::TYPE_F32, k.n_embd, n_rows);
    var cur = ggml::NONE;
    if dur {
        // (conv, gelu, layer norm) twice, then a linear layer
        cur = ggml::cont(ctx, ggml::transpose(ctx, inp));
        cur = tv_conv3(gg, cur, kt(k, "a.gen.dur.conv1.weight"), kt(k, "a.gen.dur.conv1.bias"));
        cur = ggml::gelu_erf(ctx, ggml::cont(ctx, ggml::transpose(ctx, cur)));
        cur = tv_norm(gg, cur, kt(k, "a.gen.dur.norm1.weight"), kt(k, "a.gen.dur.norm1.bias"));
        cur = tv_conv3(gg, ggml::cont(ctx, ggml::transpose(ctx, cur)), kt(k, "a.gen.dur.conv2.weight"), kt(k, "a.gen.dur.conv2.bias"));
        cur = ggml::gelu_erf(ctx, ggml::cont(ctx, ggml::transpose(ctx, cur)));
        cur = tv_norm(gg, cur, kt(k, "a.gen.dur.norm2.weight"), kt(k, "a.gen.dur.norm2.bias"));
        cur = ggml::add(ctx, ggml::mul_mat(ctx, kt(k, "a.gen.dur.out.weight"), cur), kt(k, "a.gen.dur.out.bias"));
    } else {
        let h = ggml::add(ctx, ggml::mul_mat(ctx, kt(k, "a.gen.voc.harmonic.weight"), inp), kt(k, "a.gen.voc.harmonic.bias"));
        let n = ggml::add(ctx, ggml::mul_mat(ctx, kt(k, "a.gen.voc.noise.weight"), inp), kt(k, "a.gen.voc.noise.bias"));
        cur = ggml::concat(ctx, h, n, 0);
    }
    koutput(gg, "out_feats", cur);
    kokoro_alloc(k, gg);
    ggml::backend_set_f32(inp, feats);
    kokoro_compute(k, gg);
    kokoro_get(cur, out);
    ggml::free(gg.ctx);
}

// tiny_voca_stack: rows through a stack, in a context of its own (its rows in one
// ubatch, not causal, flash attention as mtmd's default resolves it)
fn tv_stack(m: model::Model&, inp: const f32[:], n_threads: i32, out: f32[>..]&) {
    let n_embd = m.hp.n_embd as i64;
    let n_rows = inp.len / n_embd;
    var c = context::Context { n_threads: n_threads, n_threads_batch: n_threads, n_ubatch: n_rows, n_seq_max: 1,
                               embeddings: true, attention_type: 1, .. };
    c.pooling = context::Pooling.None;
    context::init(c, m, n_rows);
    var pos: i64[>..] = [];
    for i in n_rows { pos.push(i); }
    var logits: f32[>..] = [];
    context::decode_embd(c, m, inp, pos, 0, logits, n_rows, false);
    out.clear();
    out.append(context::embd_out[..n_rows * n_embd]);
    context::drop_graph();
    context::free(c);
}

// std::normal_distribution<float>(0, 1) over mt19937 (libstdc++: Marsaglia's polar
// method, a second value saved; generate_canonical<float, 24>: uniform_f32)
struct TvNormal { saved: f32 = 0.0, has_saved: bool = false }

fn tv_normal(d: TvNormal&, r: sampler::Mt19937&) -> f32 {
    if d.has_saved {
        d.has_saved = false;
        return d.saved;
    }
    var x: f32 = 0.0;
    var y: f32 = 0.0;
    var r2: f32 = 0.0;
    while true {
        x = (2.0 * sampler::uniform_f32(r) as f64 - 1.0) as f32;
        y = (2.0 * sampler::uniform_f32(r) as f64 - 1.0) as f32;
        r2 = x * x + y * y;
        if !(r2 > 1.0 || r2 == 0.0) { break; }
    }
    let mult = sqrt(-2.0 * log(r2) / r2);
    d.saved = x * mult;
    d.has_saved = true;
    return y * mult;
}

// nearbyint in the default rounding: to the nearest, ties to even
fn tv_rint(x: f64) -> f64 {
    let f = floor(x);
    let d = x - f;
    if d > 0.5 { return f + 1.0; }
    if d < 0.5 { return f; }
    return if floor(f / 2.0) * 2.0 == f { f } else { f + 1.0 };
}

// a band-limited pulse train of unit power, the F0 of each frame interpolated in the log domain
fn tv_pulse_train(f0: const f32[:], out: f32[>..]&) {
    let n_frames = f0.len;
    var knots: f64[>..] = [];
    for v in f0 { knots.push(log(max(v as f64, 1.0))); }
    knots.push(knots[n_frames - 1]);
    out.clear();
    out.resize(n_frames * TV_HOP, 0.0);
    var acc: f64 = 0.0;
    let sr: f64 = TV_SAMPLE_RATE;
    let limit: f64 = TV_HARMONIC_LIMIT;
    for n in n_frames * TV_HOP {
        let low = n / TV_HOP;
        let w: f64 = (n - low * TV_HOP) as f64 / TV_HOP;
        let freq = exp(knots[low] * (1.0 - w) + knots[low + 1] * w);
        acc += freq / sr;
        let theta = (2.0 * TV_PI * acc) % (2.0 * TV_PI);
        let harmonics = max(limit * sr / freq, 1.0);
        let whole = floor(harmonics);
        let denom = 2.0 * sin(theta / 2.0);
        let core = if abs(denom) < 1e-7 { whole } else { sin((whole + 0.5) * theta) / denom - 0.5 };
        let wave = core + (harmonics - whole) * cos((whole + 1.0) * theta);
        out[n] = (wave * sqrt(2.0 / harmonics)) as f32;
    }
}

// a time-varying filter: the STFT of src (centred, zero padded), each frame times
// exp(rfft(its cepstrum)), then the ISTFT. harm: the harmonic branch's cepstra (else the noise's).
fn tv_filter(src: const f32[:], n_fft: i64, hop: i64, voc: const f32[:], n_frames: i64, harm: bool, out: f32[>..]&) {
    let n_bins = n_fft / 2 + 1;
    let n_src = src.len;
    let n_pad = n_src + n_fft / 2;
    let n_stft = 1 + n_pad / hop;
    let n_full = n_pad + n_fft;
    var sin_vals: f32[>..] = [];
    var cos_vals: f32[>..] = [];
    fill_sin_cos_table(sin_vals, cos_vals, n_fft);
    var win: f32[>..] = [];
    fill_hann_window(win, n_fft, true);
    var x: f32[>..] = [];
    x.resize(n_full, 0.0);
    for v, i in src { x[n_fft / 2 + i] = v; }
    var ola: f32[>..] = [];
    ola.resize(n_full, 0.0);
    var env: f32[>..] = [];
    env.resize(n_full, 0.0);
    var fin: f32[>..] = [];
    fin.resize(8 * n_fft, 0.0);
    var fout: f32[>..] = [];
    fout.resize(8 * n_fft, 0.0);
    var rin: f32[>..] = [];
    rin.resize(8 * n_fft, 0.0);
    var rout: f32[>..] = [];
    rout.resize(8 * n_fft, 0.0);
    var cbuf: f32[>..] = [];
    cbuf.resize(n_fft, 0.0);
    var resp: f32[>..] = [];
    resp.resize(2 * n_bins, 0.0);
    // liftering: coefficient i scaled by 1 / (1 + i / 4), the gain (coefficient 0) by 2
    fn lifter(i: i64, first: i64) -> f32 { if i == 0 && first == 0 { 2.0 } else { 1.0 / (1.0 + (i + first) as f32 / 4.0) } }
    let split = TV_N_CEP_CAUSAL + TV_N_CEP_ANTI;
    for j in n_stft {
        for i in n_fft { cbuf[i] = 0.0; }
        if harm {
            // the envelope interpolated between frames, a gain per sub-frame
            let s = min(j, TV_HARM_STEPS * n_frames - 1);
            let here = (s / TV_HARM_STEPS) * TV_N_VOC;
            let next = min((s + 1) / TV_HARM_STEPS, n_frames - 1) * TV_N_VOC;
            for i in TV_N_CEP_CAUSAL { cbuf[i] = 0.5 * (voc[here + i] + voc[next + i]) * lifter(i, 0); }
            cbuf[0] += voc[here + split + s % TV_HARM_STEPS];
            for i in TV_N_CEP_ANTI {
                cbuf[TV_HARM_FFT - 1 - i] = 0.5 * (voc[here + TV_N_CEP_CAUSAL + i] + voc[next + TV_N_CEP_CAUSAL + i]) * lifter(i, 1);
            }
        } else {
            // an envelope a frame, a gain per sub-frame
            let s = min(j, TV_NOISE_STEPS * n_frames - 1);
            let row = (s / TV_NOISE_STEPS) * TV_N_VOC + split + TV_HARM_STEPS;
            for i in TV_N_NOISE_CEP { cbuf[i] = voc[row + i] * lifter(i, 0); }
            cbuf[0] += voc[row + TV_N_NOISE_CEP + s % TV_NOISE_STEPS];
        }
        // the response of this frame
        for i in n_fft { rin[i] = cbuf[i]; }
        fft_real(sin_vals, cos_vals, rin, n_fft, rout);
        for k in n_bins {
            let mag = exp(clamp(rout[2 * k], -14.0, 6.0));
            resp[2 * k] = mag * cos(rout[2 * k + 1]);
            resp[2 * k + 1] = mag * sin(rout[2 * k + 1]);
        }
        // the spectrum of the source's frame
        let seg = j * hop;
        for i in n_fft { fin[i] = x[seg + i] * win[i]; }
        fft_real(sin_vals, cos_vals, fin, n_fft, fout);
        // filtered, mirrored for the complex inverse FFT; irfft ignores the imaginary parts of DC and Nyquist
        for k in n_bins {
            let a = fout[2 * k];
            let b = fout[2 * k + 1];
            let c = resp[2 * k];
            let d = resp[2 * k + 1];
            rin[2 * k] = a * c - b * d;
            rin[2 * k + 1] = if k == 0 || k == n_fft / 2 { 0.0 } else { a * d + b * c };
        }
        for k in 1..n_fft - n_bins + 1 {
            rin[2 * (n_fft - k)] = rin[2 * k];
            rin[2 * (n_fft - k) + 1] = -rin[2 * k + 1];
        }
        ifft(sin_vals, cos_vals, rin, n_fft, rout);
        for i in n_fft {
            ola[seg + i] += rout[2 * i] * win[i];
            env[seg + i] += win[i] * win[i];
        }
    }
    out.clear();
    out.resize(n_src, 0.0);
    for i in n_src {
        let k = i + n_fft / 2;      // the centre padding dropped
        out[i] = if env[k] > 1e-11 { ola[k] / env[k] } else { 0.0 };
    }
}

// mtmd_graph_tiny_voca::synth: frames' parameters [n_frames, TV_N_VOC] and F0 (Hz) -> samples
fn tv_synth(voc: const f32[:], f0: const f32[:], rng: sampler::Mt19937&, audio: f32[>..]&) {
    let n_frames = f0.len;
    assert(n_frames > 0 && voc.len == n_frames * TV_N_VOC);
    var pulses: f32[>..] = [];
    tv_pulse_train(f0, pulses);
    var noise: f32[>..] = [];
    var dist = TvNormal { .. };
    for _ in n_frames * TV_HOP { noise.push(tv_normal(dist, rng)); }
    var harm_out: f32[>..] = [];
    var noise_out: f32[>..] = [];
    tv_filter(pulses, TV_HARM_FFT, TV_HARM_HOP, voc, n_frames, true, harm_out);
    tv_filter(noise, TV_NOISE_FFT, TV_NOISE_HOP, voc, n_frames, false, noise_out);
    audio.clear();
    for i in pulses.len { audio.push(harm_out[i] + noise_out[i]); }
}

// mtmd_gen_wav_tiny_voca: a sentence's tokens and states (the voice row, encoder half then
// frame half, then each token's encoder state) into samples, appended to pcm
fn tv_gen_wav(k: NamedGen&, pro: model::Model&, aco: model::Model&, codes: const i32[:], feats: const f32[:], speed: f32, n_threads: i32, rng: sampler::Mt19937&,
              pcm: f32[>..]&) -> bool {
    let n_embd = k.n_embd;
    let n_tok = codes.len;
    if n_tok == 0 || feats.len != (2 + n_tok) * n_embd {
        write_stderr("mtmd_gen_wav_tiny_voca: tiny_voca requires the phoneme tokens, the voice row and the encoder state of each token\n");
        return false;
    }
    if n_tok > TV_N_MAX_TOKENS {
        write_stderr(str("mtmd_gen_wav_tiny_voca: the utterance has ", n_tok, " tokens, at most ", TV_N_MAX_TOKENS, " are allowed, split the text\n"));
        return false;
    }
    if !(speed >= 0.25 && speed <= 4.0) {
        write_stderr("mtmd_gen_wav_tiny_voca: speed must be between 0.25 and 4\n");
        return false;
    }
    for t in codes {
        if t < 0 || t >= tv_token_class.len {
            write_stderr(str("mtmd_gen_wav_tiny_voca: token out of range (", t, ")\n"));
            return false;
        }
    }
    let frame_voice = feats[n_embd..2 * n_embd];
    let hidden = feats[2 * n_embd..];
    var dur_out: f32[>..] = [];
    tv_graph(k, hidden, true, dur_out);
    // frames a token: a phone at least one, a pause token only when its presence logit is > 0
    var dur: i64[>..] = [];
    var n_frames = 0;
    let dur_hi = log1p(TV_MAX_DUR);
    for i in n_tok {
        let o0 = clamp(dur_out[2 * i], 0.0, dur_hi);
        let frames = max(1.0, tv_rint(expm1(o0) as f64 / speed as f64));
        let phone = tv_token_class[codes[i]] > 0.0;
        let d = if phone || dur_out[2 * i + 1] > 0.0 { frames as i64 } else { 0 };
        dur.push(d);
        n_frames += d;
    }
    if n_frames < 1 || n_frames > TV_N_MAX_FRAMES {
        write_stderr(str("mtmd_gen_wav_tiny_voca: the utterance has ", n_frames, " frames, it must have 1 to ", TV_N_MAX_FRAMES, ", split the text\n"));
        return false;
    }
    // the token states repeated by their duration, with the place inside the token and the frame voice
    var x: f32[>..] = [];
    x.resize(n_frames * n_embd, 0.0);
    var owner: i64[>..] = [];
    var f = 0;
    for i in n_tok {
        for o in dur[i] {
            let rel: f32 = (o as f32 + 0.5) / dur[i] as f32;
            let feat0 = rel;
            let feat1 = 1.0 - rel;
            let feat2: f32 = log1p(dur[i] as f32) / 4.0;
            for c in n_embd {
                let w = c * 3;
                x[f * n_embd + c] = hidden[i * n_embd + c] + tv_frame_pos_b[c] + tv_frame_pos_w[w] * feat0 + tv_frame_pos_w[w + 1] * feat1 +
                                    tv_frame_pos_w[w + 2] * feat2 + frame_voice[c];
            }
            owner.push(i);
            f++;
        }
    }
    var h_pro: f32[>..] = [];
    tv_stack(pro, x, n_threads, h_pro);
    // pitch, voicing and energy; a vowel's frames always voiced
    var f0: f32[>..] = [];
    for fr in n_frames {
        var p: f32[3] = [0.0, 0.0, 0.0];
        let h = fr * n_embd;
        for kk in 3 {
            var acc = tv_prosody_head_b[kk];
            for c in n_embd { acc += tv_prosody_head_w[kk * n_embd + c] * h_pro[h + c]; }
            p[kk] = acc;
        }
        if tv_token_class[codes[owner[fr]]] == 2.0 { p[1] = max(p[1], 2.0); }
        f0.push(clamp(TV_F0_REF * exp(p[0]), TV_F0_MIN, TV_F0_MAX));
        // the acoustic stack is conditioned on the clamped pitch and energy, and the voicing decided
        let c0 = clamp(p[0], -2.0, 1.5);
        let c1: f32 = if p[1] > 0.0 { 1.0 } else { 0.0 };
        let c2 = clamp(p[2], -4.5, 3.0);
        for c in n_embd {
            let w = c * 3;
            x[fr * n_embd + c] = h_pro[h + c] + tv_prosody_proj_b[c] + tv_prosody_proj_w[w] * c0 + tv_prosody_proj_w[w + 1] * c1 +
                                 tv_prosody_proj_w[w + 2] * c2;
        }
    }
    var h_ac: f32[>..] = [];
    tv_stack(aco, x, n_threads, h_ac);
    var voc: f32[>..] = [];
    tv_graph(k, h_ac, false, voc);
    if voc.len != n_frames * TV_N_VOC {
        write_stderr("mtmd_gen_wav_tiny_voca: source-filter heads failed\n");
        return false;
    }
    var audio: f32[>..] = [];
    tv_synth(voc, f0, rng, audio);
    pcm.append(audio);
    return true;
}

//
// the pipeline (tiny_voca_gen_audio_pipeline)
//

struct TvPhone { tok: i32, stress: i32 }

// the vocabulary's text of each token (token_of), the special ones
fn tv_find(text: const u8[:]) -> i32 {
    for id in vocab::n_tokens() { if vocab::token_text(id) == text { return id as! i32; } }
    return -1;
}

// whether a token's text is one of the characters of chars (strstr)
fn tv_is_any(id: i32, chars: const u8[:]) -> bool {
    let text = vocab::token_text(id);
    guard text.len > 0 else { return false; }
    return find(chars, text) >= 0;
}

fn tv_is_space(c: u8) -> bool { c == ' ' || c == '\t' || c == '\n' || c == 11 || c == 12 || c == '\r' }

// The phonemes of prompt into sentences, each encoded by the text model, then spoken;
// the samples of the whole text, scaled to a peak of 0.99 at most. 0, or the stage that
// failed: 1 the input (set_input), 2 the encoder (step_prompt), 3 the audio (get_output).
fn tv_speak(k: NamedGen&, pro: model::Model&, aco: model::Model&, c: context::Context&, m: model::Model&, prompt: const u8[:], voice: const u8[:], seed: u32, speed: f32,
            pcm: f32[>..]&, t_vocoder_us: i64&) -> i32 {
    let n_embd = k.n_embd;
    let tok_bos = tv_find("<bos>");
    let tok_eos = tv_find("<eos>");
    let tok_sp = tv_find("<sp>");
    let tok_unk = tv_find("<unk>");
    let tok_dot = tv_find(".");
    if tok_bos < 0 || tok_eos < 0 || tok_sp < 0 || tok_unk < 0 || tok_dot < 0 {
        write_stderr("mtmd_helper_gen_audio: the backbone and the mmproj are not a tiny-voca pair\n");
        return 1;
    }
    let voice_row = kokoro_read_any(k, str("voice.", voice));
    if voice_row.len != 2 * n_embd {
        write_stderr(str("mtmd_helper_gen_audio: unknown voice \"", voice, "\"\n"));
        return 1;
    }
    // symbols -> (token, stress); the begin and end tokens added a sentence
    var phones: TvPhone[>..] = [];
    var explicit_ends = false;
    var n_unknown = 0;
    var i = 0;
    while i < prompt.len {
        while i < prompt.len && tv_is_space(prompt[i]) { i++; }
        var j = i;
        while j < prompt.len && !tv_is_space(prompt[j]) { j++; }
        if j == i { break; }
        var sym = prompt[i..j];
        i = j;
        var stress: i32 = 0;
        if sym.len >= 2 && sym[0] == 0xcb && sym[1] == 0x88 { stress = 1; }        // ˈ primary
        else if sym.len >= 2 && sym[0] == 0xcb && sym[1] == 0x8c { stress = 2; }   // ˌ secondary
        if stress > 0 { sym = sym[2..]; }
        if sym == "<eos>" {
            // a sentence's end, as the template split the text
            explicit_ends = true;
            phones.push(TvPhone { tok: tok_eos, stress: 0 });
            continue;
        }
        if sym == "<bos>" || sym == "<pad>" { continue; }
        let id = tv_find(sym);
        if id < 0 {
            n_unknown++;
            phones.push(TvPhone { tok: tok_unk, stress: 0 });
            continue;
        }
        phones.push(TvPhone { tok: id, stress: stress });
    }
    if n_unknown > 0 {
        write_stderr(str("mtmd_helper_gen_audio: ", n_unknown, " symbols of the prompt are not phonemes of the model, they are read as <unk>\n"));
    }
    // cut after each sentence's end, then the long sentences at weaker breaks
    let n_max = min(min(c.n_ctx_seq, c.n_ubatch), m.hp.n_ctx_train as i64);
    if n_max < 8 {
        write_stderr("mtmd_helper_gen_audio: the context is too small\n");
        return 1;
    }
    // the phones of the sentence that starts at pos, cut after a weaker break past n_cut
    fn split_len(pos: i64, n_cut: i64) -> i64 {
        var n_left = phones.len - pos;
        if explicit_ends {
            for len in n_left {
                if phones[pos + len].tok == tok_eos {
                    n_left = len;
                    break;
                }
            }
        } else {
            for len in 1..min(n_left, n_cut) + 1 {
                if tv_is_any(phones[pos + len - 1].tok, "!.?\xe2\x80\xa6") { return len; }
            }
        }
        if n_left <= n_cut { return n_left; }
        for breaks in [":;", ",\xe2\x80\x94"] {
            var len = n_cut;
            while len > 1 {
                if tv_is_any(phones[pos + len - 1].tok, breaks) { return len; }
                len--;
            }
        }
        var len = n_cut;
        while len > 1 {
            if phones[pos + len - 1].tok == tok_sp { return len; }
            len--;
        }
        return n_cut;
    }
    // the sentences: their tokens and the encoder's input rows, one after another
    var seg_toks: i32[>..] = [];
    var seg_tok_end: i64[>..] = [];
    var seg_embd: f32[>..] = [];
    var pos = 0;
    while pos < phones.len {
        while pos < phones.len && (phones[pos].tok == tok_sp || phones[pos].tok == tok_eos) { pos++; }
        if pos == phones.len { break; }
        let len = split_len(pos, n_max - 3);
        // <bos> phones <eos>; without a final mark the last word breaks off, so a full stop is
        // added (not when the template has split the text: it adds the stop where the reference does)
        let t0 = seg_toks.len;
        var stress: i32[>..] = [0];
        seg_toks.push(tok_bos);
        var end = pos + len;
        while end > pos && phones[end - 1].tok == tok_sp { end--; }
        for q in pos..end {
            seg_toks.push(phones[q].tok);
            stress.push(phones[q].stress);
        }
        let last = seg_toks[seg_toks.len - 1];
        if !explicit_ends && (!tv_is_any(last, "!.?\xe2\x80\xa6,;:") || vocab::token_text(last).len == 0) {
            seg_toks.push(tok_dot);
            stress.push(0);
        }
        seg_toks.push(tok_eos);
        stress.push(0);
        seg_tok_end.push(seg_toks.len);
        for q in seg_toks.len - t0 {
            let t = seg_toks[t0 + q];
            for ch in n_embd {
                seg_embd.push(tv_tok_emb[t * n_embd + ch] + tv_str_emb[stress[q] * n_embd + ch] + voice_row[ch]);
            }
        }
        pos += len;
    }
    if seg_tok_end.len == 0 {
        write_stderr("mtmd_helper_gen_audio: the prompt has no phoneme\n");
        return 1;
    }
    var rng = sampler::Mt19937 { mt: [0; 624], index: 0 };
    sampler::mt_seed(rng, sampler::rng_seed(seed));
    // the encoder, not causal: a whole sentence a call; its states after the voice row
    var seg_feats: f32[>..] = [];
    var seg_feat_end: i64[>..] = [];
    for e, sgi in seg_tok_end {
        let t0 = if sgi == 0 { 0 } else { seg_tok_end[sgi - 1] };
        let n = e - t0;
        var positions: i64[>..] = [];
        for q in n { positions.push(q); }
        var logits: f32[>..] = [];
        context::decode_embd(c, m, seg_embd[t0 * n_embd..e * n_embd], positions, 0, logits, c.n_ubatch, false);
        seg_feats.append(voice_row);
        seg_feats.append(context::embd_out[..n * n_embd]);
        seg_feat_end.push(seg_feats.len);
    }
    // the audio (decode_audio), sentence after sentence
    t_vocoder_us = ggml::time_us();
    for e, sgi in seg_tok_end {
        let t0 = if sgi == 0 { 0 } else { seg_tok_end[sgi - 1] };
        let f0 = if sgi == 0 { 0 } else { seg_feat_end[sgi - 1] };
        if !tv_gen_wav(k, pro, aco, seg_toks[t0..e], seg_feats[f0..seg_feat_end[sgi]], speed, c.n_threads, rng, pcm) { return 3; }
    }
    // the model can peak past 1.0: the reference scales the whole text down to a peak of 0.99
    var peak: f32 = 0.0;
    for v in pcm { peak = max(peak, abs(v)); }
    if peak > 0.99 {
        for q in pcm.len { pcm[q] *= 0.99 / peak; }
    }
    return 0;
}
