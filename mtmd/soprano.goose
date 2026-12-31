// Soprano's speech, from its mmproj: Vocos over the hidden states the text
// model (a Qwen3) generates, one a frame. The frames are upsampled by 4
// (bilinear, the corners aligned), through ConvNeXt blocks into STFT
// frames (log-magnitudes and phases), and the streaming ISTFT turns them
// into samples at 32 kHz. A long utterance goes through the graph in pieces
// of at most 128 frames that overlap by the convolutions' reach.
// port-of: tools/mtmd/models/soprano.cpp
// port-of: tools/mtmd/mtmd-model.cpp (soprano) tools/mtmd/mtmd.cpp (mtmd_gen_wav_soprano) tools/mtmd/mtmd-helper-gen.cpp (soprano_gen_audio_pipeline)
import std;
import math;
import ggml from "../ggml";
import ggml.gguf;
import .gen_audio;
import .audio;
import .kokoro;
namespace mtmd;

let SOP_UPSCALE = 4;        // SopranoDecoder's default
let SOP_N_FRAMES_MAX = 128; // frames per graph
let SOP_HOP = 512;
let SOP_SAMPLE_RATE = 32000;

// Whether the mmproj generates Soprano's audio.
fn is_soprano(path: const u8[:]) -> bool {
    let meta = gguf::init_from_file(path);
    guard meta.p != 0 else { return false; }
    var proj: u8[>..] = [];
    let pid = gguf::find_key(meta, "clip.gen.audio.projector_type");
    if pid >= 0 { gguf::get_val_str(meta, pid, proj); }
    return proj == "soprano";
}

fn sop_eps(k: NamedGen&) -> f32 {
    let id = gguf::find_key(k.meta, "clip.gen.audio.attention.layer_norm_epsilon");
    guard id >= 0 else { abort("mmproj: key not found: clip.gen.audio.attention.layer_norm_epsilon"); }
    return gguf::get_val_f32(k.meta, id);
}

fn sop_n_layer(k: NamedGen&) -> i64 {
    let id = gguf::find_key(k.meta, "clip.gen.audio.block_count");
    guard id >= 0 else { abort("mmproj: key not found: clip.gen.audio.block_count"); }
    return gguf::get_val_u32(k.meta, id);
}

fn sop_norm(gg: GG&, cur: ggml::Tensor, w: ggml::Tensor, b: ggml::Tensor, eps: f32) -> ggml::Tensor {
    let ctx = gg.ctx;
    return ggml::add(ctx, ggml::mul(ctx, ggml::norm(ctx, cur, eps), w), b);
}

// n_frames rows of features -> the polar STFT frames of their 4 (n_frames - 1) + 1
// upsampled frames, as [real, imaginary] pairs of each bin
fn soprano_graph(k: NamedGen&, feats: const f32[:], n_frames: i64, out: f32[>..]&) {
    var gg = gen_graph_new();
    let ctx = gg.ctx;
    let eps = sop_eps(k);
    let n_inp = k.n_embd;
    let n_up = SOP_UPSCALE * (n_frames - 1) + 1;
    let inp = kinput(gg, "inp_feats", ggml::TYPE_F32, n_inp, n_frames);
    var cur = ggml::cont(ctx, ggml::transpose(ctx, inp));
    cur = ggml::interpolate(ctx, cur, n_up, n_inp, 1, 1, 1 | (1 << 8));    // bilinear, the corners aligned
    let input_w = kt(k, "a.gen.wav.input.weight");
    if ggml::n_dims(input_w) == 3 {
        let kw = ggml::ne(input_w, 0);
        cur = ggml::conv_1d(ctx, input_w, cur, 1, (kw / 2) as! i32, 1);
        cur = ggml::cont(ctx, ggml::transpose(ctx, cur));
    } else {
        cur = ggml::cont(ctx, ggml::transpose(ctx, cur));
        cur = ggml::mul_mat(ctx, input_w, cur);
    }
    cur = ggml::add(ctx, cur, kt(k, "a.gen.wav.input.bias"));
    cur = sop_norm(gg, cur, kt(k, "a.gen.wav.norm.weight"), kt(k, "a.gen.wav.norm.bias"), eps);
    for il in sop_n_layer(k) {
        let p = str("a.gen.wav.up.blk.", il, ".");
        let dw = kt(k, str(p, "dwconv.weight"));
        let kw = ggml::ne(dw, 0);
        let residual = cur;
        cur = ggml::cont(ctx, ggml::transpose(ctx, cur));
        cur = ggml::conv_1d_dw(ctx, dw, cur, 1, (kw / 2) as! i32, 1);
        cur = ggml::cont(ctx, ggml::transpose(ctx, cur));
        cur = ggml::add(ctx, cur, kt(k, str(p, "dwconv.bias")));
        cur = sop_norm(gg, cur, kt(k, str(p, "norm.weight")), kt(k, str(p, "norm.bias")), eps);
        cur = ggml::add(ctx, ggml::mul_mat(ctx, kt(k, str(p, "pw1.weight")), cur), kt(k, str(p, "pw1.bias")));
        cur = ggml::gelu_erf(ctx, cur);
        cur = ggml::add(ctx, ggml::mul_mat(ctx, kt(k, str(p, "pw2.weight")), cur), kt(k, str(p, "pw2.bias")));
        cur = ggml::add(ctx, residual, ggml::mul(ctx, cur, kt(k, str(p, "gamma"))));
    }
    cur = sop_norm(gg, cur, kt(k, "a.gen.wav.output_norm.weight"), kt(k, "a.gen.wav.output_norm.bias"), eps);
    let output_w = kt(k, "a.gen.wav.output.weight");
    cur = ggml::add(ctx, ggml::mul_mat(ctx, output_w, cur), kt(k, "a.gen.wav.output.bias"));
    // the head: n_fft/2 + 1 log-magnitudes, then as many phases
    let n_bins = ggml::ne(output_w, 1) / 2;
    var mag = ggml::view_2d(ctx, cur, n_bins, n_up, ggml::nb(cur, 1), 0);
    var phase = ggml::view_2d(ctx, cur, n_bins, n_up, ggml::nb(cur, 1), n_bins * 4);
    mag = ggml::clamp(ctx, ggml::exp(ctx, ggml::cont(ctx, mag)), 0.0, 100.0);
    phase = ggml::cont(ctx, phase);
    var re = ggml::mul(ctx, mag, ggml::cos(ctx, phase));
    var im = ggml::mul(ctx, mag, ggml::sin(ctx, phase));
    re = ggml::reshape_3d(ctx, re, 1, n_bins, n_up);
    im = ggml::reshape_3d(ctx, im, 1, n_bins, n_up);
    let res = ggml::concat(ctx, re, im, 0);
    koutput(gg, "out_audio", res);
    kokoro_alloc(k, gg);
    ggml::backend_set_f32(inp, feats);
    kokoro_compute(k, gg);
    kokoro_get(res, out);
    ggml::free(gg.ctx);
}

// mtmd_gen_wav_soprano: the frames of features (at least two) into samples, appended to pcm.
fn soprano_gen_wav(k: NamedGen&, feats: const f32[:], pcm: f32[>..]&) -> bool {
    let n_embd = k.n_embd;
    if feats.len < 2 * n_embd || feats.len % n_embd != 0 {
        write_stderr("mtmd_gen_wav_soprano: soprano requires at least 2 frames of features, without codes\n");
        return false;
    }
    let n_frames = feats.len / n_embd;
    let output_w = kt(k, "a.gen.wav.output.weight");
    let n_row = ggml::ne(output_w, 1);
    // the convolutions' reach on the upsampled frames, then in input frames
    let input_w = kt(k, "a.gen.wav.input.weight");
    var n_ctx_up = if ggml::n_dims(input_w) == 3 { ggml::ne(input_w, 0) / 2 } else { 0 };
    for il in sop_n_layer(k) { n_ctx_up += ggml::ne(kt(k, str("a.gen.wav.up.blk.", il, ".dwconv.weight")), 0) / 2; }
    let n_ctx = (n_ctx_up + SOP_UPSCALE - 1) / SOP_UPSCALE;
    let n_core = SOP_N_FRAMES_MAX - 2 * n_ctx - 1;
    guard n_core > 0 else { abort("soprano: the convolutions reach past a piece"); }
    // a piece gives the upsampled frames [upscale * s, upscale * e), the last one the final frame too
    var spectrum: f32[>..] = [];
    var spec: f32[>..] = [];
    var s = 0;
    while s < n_frames - 1 {
        let a = max(0, s - n_ctx);
        let last = n_frames - a <= SOP_N_FRAMES_MAX;
        let e = if last { n_frames - 1 } else { s + n_core };
        let b = min(n_frames - 1, e + n_ctx);
        soprano_graph(k, feats[a * n_embd..(b + 1) * n_embd], b + 1 - a, spec);
        let r0 = SOP_UPSCALE * (s - a);
        let r1 = SOP_UPSCALE * (e - a) + (if last { 1 } else { 0 });
        guard spec.len >= r1 * n_row else { abort("soprano: a piece too short"); }
        spectrum.append(spec[r0 * n_row..r1 * n_row]);
        s = e;
    }
    // decode_spectrum: the streaming ISTFT, n_fft from the head
    let n_fft = n_row - 2;
    var st = Istft { .. };
    istft_init(st, n_fft, SOP_HOP);
    var out: f32[>..] = [];
    let n_spec = spectrum.len / n_row;
    for i in n_spec { istft_process_frame(st, spectrum[i * n_row..(i + 1) * n_row], out); }
    istft_flush(st, out);
    // the shared ISTFT drops (n_fft - hop) / 2 samples, torch.istft(center=True) n_fft / 2
    let drop = SOP_HOP / 2;
    for i in out.len - drop { out[i] = out[i + drop]; }
    out.resize(out.len - drop, 0.0);
    out.resize((n_spec - 1) * SOP_HOP, 0.0);
    pcm.append(out);
    return true;
}
