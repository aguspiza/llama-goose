// Kokoro-82M's speech, from its mmproj: StyleTTS2's prosody predictor and
// iSTFTNet's decoder. The backbone (the text model, PL-BERT) gives each
// phoneme's hidden state; then three graphs (the text encoder's CNN, the F0
// and energy curves, the decoder down to STFT frames) with the host's work
// between them: the LSTMs, the durations and the alignment, the harmonic
// source and its STFT, and the inverse STFT. The graphs keep activations as
// [T, C], the layout of ggml's conv ops. The tensors are looked up by the
// reference modules' names (a.gen.<module>.*); a voice is a table of style
// rows (voice.<name>), the row picked by the number of phonemes.
// port-of: tools/mtmd/models/kokoro.cpp
// port-of: tools/mtmd/mtmd-model.cpp (kokoro) tools/mtmd/mtmd-subcontext.cpp (encode_kokoro) tools/mtmd/mtmd-helper-gen.cpp (kokoro_gen_audio_pipeline)
import std;
import math;
import ggml from "../ggml";
import ggml.gguf;
import llama from "../llama";
import llama.backend;
import llama.vocab;
import llama.model;
import llama.context;
import llama.sampler;
import .clip;
import .gen_audio;
import .helper_gen;
namespace mtmd;

let KOK_N_HIDDEN = 512;
let KOK_N_HARM = 9;         // the fundamental and 8 overtones
let KOK_UPS = 300;          // samples per F0 step: the upsampling 10 * 6, times the ISTFT's hop
let KOK_N_FFT = 20;
let KOK_HOP = 5;
let KOK_SR: f32 = 24000.0;
let KOK_N_STYLE = 128;      // a voice row: the decoder's style, then the predictor's
let KOK_N_VOICE_ROW = 256;
let KOK_N_TOK_MAX = 512;    // AdaIN normalizes over the whole utterance: one call holds at most this
let KOK_N_FRAMES_MAX = 2048;
let KOK_PI: f32 = 3.141592653589793;
let KOK_SAMPLE_RATE = 24000;

// An mmproj whose tensors are looked up by their names (Kokoro's, Soprano's).
struct NamedGen {
    meta: gguf::Ctx = gguf::Ctx { p: 0 },
    ctx_meta: ggml::Ctx = ggml::Ctx { p: 0 },
    ctx: ggml::Ctx = ggml::Ctx { p: 0 },
    buf: ggml::Buffer = ggml::Buffer { p: 0 },
    backend: ggml::Backend = ggml::Backend { p: 0 },
    gpu_backend: ggml::Backend = ggml::Backend { p: 0 },
    sched: ggml::Sched = ggml::Sched { p: 0 },
    galloc: ggml::Gallocr = ggml::Gallocr { p: 0 },
    n_threads: i32 = 0,
    n_embd: i64 = 0,            // the backbone's width (projection_dim)
    default_voice: u8[..64] = [],
}

// The voices' names (the voice.<name> tensors), sorted as std::map keeps them.
var kok_voices: u8[>..] = [];
var kok_voice_ends: i64[>..] = [];

fn kok_voice(i: i64) -> const u8[:] {
    let s = if i == 0 { 0 } else { kok_voice_ends[i - 1] };
    return kok_voices[s..kok_voice_ends[i]];
}

fn kok_bytes_less(a: const u8[:], b: const u8[:]) -> bool {
    for i in min(a.len, b.len) { if a[i] != b[i] { return a[i] < b[i]; } }
    return a.len < b.len;
}

// Whether the mmproj generates Kokoro's audio.
fn is_kokoro(path: const u8[:]) -> bool {
    let meta = gguf::init_from_file(path);
    guard meta.p != 0 else { return false; }
    var proj: u8[>..] = [];
    let pid = gguf::find_key(meta, "clip.gen.audio.projector_type");
    if pid >= 0 { gguf::get_val_str(meta, pid, proj); }
    return proj == "kokoro";
}

// Loads the mmproj: every tensor by its name, the voices' names (logged with voices).
fn kokoro_load(k: NamedGen&, path: const u8[:], n_threads: i32, use_gpu: bool, voices: bool = true) {
    k.ctx_meta = ggml::Ctx { p: 0 };
    k.meta = gguf::init_with_tensors(path, true, k.ctx_meta);
    guard k.meta.p != 0 else { abort(str("failed to load the mmproj ", path)); }
    let pd = gguf::find_key(k.meta, "clip.gen.audio.projection_dim");
    guard pd >= 0 else { abort("mmproj: key not found: clip.gen.audio.projection_dim"); }
    k.n_embd = gguf::get_val_u32(k.meta, pd);
    var dv: u8[>..] = [];
    let did = gguf::find_key(k.meta, "clip.gen.audio.default_voice");
    if did >= 0 { gguf::get_val_str(k.meta, did, dv); }
    k.default_voice.clear();
    k.default_voice.append(dv[..min(dv.len, k.default_voice.cap)]);

    k.ctx = ggml::init((gguf::get_n_tensors(k.meta) + 1) * ggml::tensor_overhead(), true);
    kok_voices.clear();
    kok_voice_ends.clear();
    var names: u8[>..] = [];
    var ends: i64[>..] = [];
    var t = ggml::get_first_tensor(k.ctx_meta);
    while t.p != 0 {
        var name: u8[>..] = [];
        ggml::tensor_name(t, name);
        let d = ggml::dup_tensor(k.ctx, t);
        ggml::set_name(d, name);
        // (chatterbox's voice.<name>.ref_* and reverb's voice.<name>.text tensors are a voice's parts, not voices)
        if starts_with(name, "voice.") && find(name[6..], ".") < 0 {
            names.append(name[6..]);
            ends.push(names.len);
        }
        t = ggml::get_next_tensor(k.ctx_meta, t);
    }
    // std::map's order: by the bytes
    var order: i64[>..] = [];
    for i in ends.len {
        var j = order.len;
        let si = if i == 0 { 0 } else { ends[i - 1] };
        while j > 0 {
            let o = order[j - 1];
            let so = if o == 0 { 0 } else { ends[o - 1] };
            if !kok_bytes_less(names[si..ends[i]], names[so..ends[o]]) { break; }
            j--;
        }
        order.push(i);
        var q = order.len - 1;
        while q > j { order[q] = order[q - 1]; q--; }
        order[j] = i;
    }
    for o in order {
        let so = if o == 0 { 0 } else { ends[o - 1] };
        kok_voices.append(names[so..ends[o]]);
        kok_voice_ends.push(kok_voices.len);
    }
    if voices { write_stderr(str("load_tensors: ", kok_voice_ends.len, " predefined voices\n")); }

    k.backend = ggml::backend_cpu_init();
    let dev = if use_gpu { gpu_device() } else { -1 };
    if dev >= 0 {
        let d = ggml::dev_get(dev);
        k.gpu_backend = ggml::dev_init(d, 0);
        k.buf = ggml::backend_alloc_ctx_tensors_from_buft(k.ctx, ggml::dev_buffer_type(d));
        k.sched = llama::sched_new(k.gpu_backend, k.backend, ggml::dev_buffer_type(d),
                                   ggml::backend_get_default_buffer_type(k.backend), GEN_MAX_NODES);
    } else {
        k.buf = ggml::backend_alloc_ctx_tensors(k.ctx, k.backend);
        k.galloc = ggml::gallocr_new(k.backend);
    }
    // the weights' buffer, so that the scheduler runs their ops where they are
    ggml::backend_buffer_set_usage(k.buf, 1);
    guard gguf::load_tensor_data(k.meta, k.ctx, path) else { abort(str("failed to read the tensors of ", path)); }
    k.n_threads = n_threads;
}

// Frees what kokoro_load made (mtmd_free).
fn kokoro_free(k: NamedGen&) {
    if k.sched.p != 0 { ggml::sched_free(k.sched); }
    if k.galloc.p != 0 { ggml::gallocr_free(k.galloc); }
    if k.buf.p != 0 { ggml::backend_buffer_free(k.buf); }
    if k.gpu_backend.p != 0 { ggml::backend_free(k.gpu_backend); }
    if k.backend.p != 0 { ggml::backend_free(k.backend); }
    if k.ctx.p != 0 { ggml::free(k.ctx); }
    if k.ctx_meta.p != 0 { ggml::free(k.ctx_meta); }
    if k.meta.p != 0 { gguf::free(k.meta); }
    kok_voices.clear();
    kok_voice_ends.clear();
    k = NamedGen { .. };
}

// mtmd_gen_audio_voice_name: the default voice first, the others in their order; "" past the last.
fn kokoro_voice_name(k: NamedGen&, idx: i64) -> const u8[:] {
    var def = -1;
    for i in kok_voice_ends.len { if kok_voice(i) == k.default_voice[..] { def = i; } }
    if def >= 0 && idx == 0 { return kok_voice(def); }
    var n = if def >= 0 { 1 } else { 0 };
    for i in kok_voice_ends.len {
        if i == def { continue; }
        if n == idx { return kok_voice(i); }
        n++;
    }
    return "";
}

fn kokoro_n_voices() -> i64 { kok_voice_ends.len }

fn kokoro_has_voice(name: const u8[:]) -> bool { kokoro_find_voice(name).len > 0 }

// The voice of that name, matched without case (mtmd_gen_audio_get_voice); "" if none.
fn kokoro_find_voice(name: const u8[:]) -> const u8[:] {
    for i in kok_voice_ends.len {
        let v = kok_voice(i);
        guard v.len == name.len else { continue; }
        var same = true;
        for c, j in v { if to_lower(c) != to_lower(name[j]) { same = false; } }
        if same { return v; }
    }
    return "";
}

fn kt(k: NamedGen&, name: const u8[:]) -> ggml::Tensor {
    let t = ggml::get_tensor(k.ctx, name);
    if t.p == 0 { abort(str("kokoro: missing tensor ", name)); }
    return t;
}

fn kt_has(k: NamedGen&, name: const u8[:]) -> bool { ggml::get_tensor(k.ctx, name).p != 0 }

// cbx_read_tensor: a tensor's values, as floats (F32 or F16), n of them, or empty.
fn kokoro_read_any(k: NamedGen&, name: const u8[:]) -> f32[>..] {
    var out: f32[>..] = [];
    let t = ggml::get_tensor(k.ctx, name);
    guard t.p != 0 else { return out; }
    let n = ggml::nelements(t);
    out.resize(n, 0.0);
    let ty = ggml::tensor_type(t);
    if ty == ggml::TYPE_F32 {
        ggml::backend_get_f32(t, out, 0);
    } else if ty == ggml::TYPE_F16 {
        var b: u8[>..] = [];
        b.resize(2 * n, 0);
        ggml::backend_get_bytes(t, b, 0);
        ggml::to_float(ggml::TYPE_F16, b, out);
    } else {
        out.clear();
    }
    return out;
}

// kokoro_read: n values, or the error of an unexpected tensor.
fn kokoro_read(k: NamedGen&, name: const u8[:], n: i64) -> f32[>..] {
    let v = kokoro_read_any(k, name);
    if v.len != n { abort(str("kokoro: unexpected tensor ", name)); }
    return v;
}

//
// the graphs (mtmd_graph_kokoro)
//

// x [T, IC] -> [T_out, OC], with the bias if the module has one
fn kconv(k: NamedGen&, gg: GG&, name: const u8[:], x: ggml::Tensor, stride: i64, padding: i64, dil: i64) -> ggml::Tensor {
    var y = ggml::conv_1d(gg.ctx, kt(k, str(name, ".weight")), x, stride as! i32, padding as! i32, dil as! i32);
    let bn = str(name, ".bias");
    if kt_has(k, bn) {
        let b = kt(k, bn);
        y = ggml::add(gg.ctx, y, ggml::reshape_2d(gg.ctx, b, 1, ggml::ne(b, 0)));
    }
    return y;
}

// AdaIN1d: an instance norm over time, then the style's scale and shift
fn kadain(k: NamedGen&, gg: GG&, name: const u8[:], x: ggml::Tensor, style: ggml::Tensor) -> ggml::Tensor {
    let ctx = gg.ctx;
    let n_ch = ggml::ne(x, 1);
    let h = ggml::add(ctx, ggml::mul_mat(ctx, kt(k, str(name, ".fc.weight")), style), kt(k, str(name, ".fc.bias")));
    let gamma = ggml::reshape_2d(ctx, ggml::view_1d(ctx, h, n_ch, 0), 1, n_ch);
    let beta = ggml::reshape_2d(ctx, ggml::view_1d(ctx, h, n_ch, n_ch * ggml::element_size(h)), 1, n_ch);
    let xn = ggml::norm(ctx, x, 1e-5);
    return ggml::add(ctx, ggml::add(ctx, xn, ggml::mul(ctx, xn, gamma)), beta);
}

// x + sin^2(alpha x) / alpha, alpha per channel
fn ksnake(k: NamedGen&, gg: GG&, name: const u8[:], x: ggml::Tensor) -> ggml::Tensor {
    let ctx = gg.ctx;
    var alpha = kt(k, name);
    alpha = ggml::reshape_2d(ctx, alpha, 1, ggml::ne(alpha, 0));
    var sx = ggml::sin(ctx, ggml::mul(ctx, x, alpha));
    sx = ggml::div(ctx, ggml::mul(ctx, sx, sx), alpha);
    return ggml::add(ctx, x, sx);
}

// a [T, C] and b [T, C] -> [2T, C], a on the even steps
fn kinterleave(gg: GG&, a: ggml::Tensor, b: ggml::Tensor) -> ggml::Tensor {
    let ctx = gg.ctx;
    let n_t = ggml::ne(a, 0);
    let n_ch = ggml::ne(a, 1);
    let ab = ggml::concat(ctx, ggml::reshape_3d(ctx, ggml::cont(ctx, a), 1, n_t, n_ch),
                          ggml::reshape_3d(ctx, ggml::cont(ctx, b), 1, n_t, n_ch), 0);
    return ggml::reshape_2d(ctx, ggml::cont(ctx, ab), 2 * n_t, n_ch);
}

// AdainResBlk1d; upsample doubles the length
fn kadain_resblk(k: NamedGen&, gg: GG&, name: const u8[:], x: ggml::Tensor, style: ggml::Tensor, upsample: bool) -> ggml::Tensor {
    let ctx = gg.ctx;
    let n_t = ggml::ne(x, 0);
    let n_ch = ggml::ne(x, 1);
    var r = kadain(k, gg, str(name, ".norm1"), x, style);
    r = ggml::leaky_relu(ctx, r, 0.2, false);
    if upsample {
        // a depthwise ConvTranspose1d (kernel 3, stride 2, padding 1, output padding 1), its weight
        // stored as [C, 3]: y[2i] = w1 x[i], y[2i+1] = w2 x[i] + w0 x[i+1]
        let w = kt(k, str(name, ".pool.weight"));
        let b = kt(k, str(name, ".pool.bias"));
        fn tap(j: i64) -> ggml::Tensor {
            return ggml::reshape_2d(ctx, ggml::view_1d(ctx, w, n_ch, j * n_ch * ggml::element_size(w)), 1, n_ch);
        }
        var next = ggml::cont(ctx, ggml::view_2d(ctx, r, n_t - 1, n_ch, ggml::nb(r, 1), ggml::element_size(r)));
        next = ggml::zero_pad(ctx, next, 1, 0, 0, 0);
        let even = ggml::mul(ctx, r, tap(1));
        let odd = ggml::add(ctx, ggml::mul(ctx, r, tap(2)), ggml::mul(ctx, next, tap(0)));
        r = ggml::add(ctx, kinterleave(gg, even, odd), ggml::reshape_2d(ctx, b, 1, n_ch));
    }
    r = kconv(k, gg, str(name, ".conv1"), r, 1, 1, 1);
    r = kadain(k, gg, str(name, ".norm2"), r, style);
    r = ggml::leaky_relu(ctx, r, 0.2, false);
    r = kconv(k, gg, str(name, ".conv2"), r, 1, 1, 1);
    var sc = if upsample { kinterleave(gg, x, x) } else { x };
    if kt_has(k, str(name, ".conv1x1.weight")) { sc = kconv(k, gg, str(name, ".conv1x1"), sc, 1, 0, 1); }
    return ggml::scale(ctx, ggml::add(ctx, r, sc), 0.7071067811865476);
}

// the generator's AdaINResBlock1: three units, dilations 1, 3 and 5 on convs1
fn kgen_resblock(k: NamedGen&, gg: GG&, name: const u8[:], x0: ggml::Tensor, style: ggml::Tensor) -> ggml::Tensor {
    let dil: i64[3] = [1, 3, 5];
    var x = x0;
    for j in 3 {
        let kw = ggml::ne(kt(k, str(name, ".convs1.", j, ".weight")), 0);
        var xt = kadain(k, gg, str(name, ".adain1.", j), x, style);
        xt = ksnake(k, gg, str(name, ".alpha1.", j), xt);
        xt = kconv(k, gg, str(name, ".convs1.", j), xt, 1, (kw * dil[j] - dil[j]) / 2, dil[j]);
        xt = kadain(k, gg, str(name, ".adain2.", j), xt, style);
        xt = ksnake(k, gg, str(name, ".alpha2.", j), xt);
        xt = kconv(k, gg, str(name, ".convs2.", j), xt, 1, (kw - 1) / 2, 1);
        x = ggml::add(gg.ctx, xt, x);
    }
    return x;
}

fn kinput(gg: GG&, name: const u8[:], typ: i32, ne0: i64, ne1: i64) -> ggml::Tensor {
    let t = ggml::new_tensor_2d(gg.ctx, typ, ne0, ne1);
    ggml::set_name(t, name);
    ggml::set_input(t);
    return t;
}

fn koutput(gg: GG&, name: const u8[:], t: ggml::Tensor) {
    ggml::set_name(t, name);
    ggml::set_output(t);
    ggml::build_forward_expand(gg.gf, t);
}

fn kokoro_alloc(k: NamedGen&, gg: GG&) {
    if k.sched.p != 0 {
        ggml::sched_reset(k.sched);
        guard ggml::sched_alloc_graph(k.sched, gg.gf) else { abort("mtmd: failed to allocate compute graph"); }
    } else {
        guard ggml::gallocr_alloc_graph(k.galloc, gg.gf) else { abort("mtmd: failed to allocate compute graph"); }
    }
}

fn kokoro_compute(k: NamedGen&, gg: GG&) {
    ggml::backend_cpu_set_n_threads(k.backend, k.n_threads);
    let status = if k.sched.p != 0 { ggml::sched_graph_compute(k.sched, gg.gf) } else { ggml::backend_graph_compute(k.backend, gg.gf) };
    guard status == 0 else { abort("mtmd: ggml_backend_sched_graph_compute failed"); }
}

fn kokoro_get(t: ggml::Tensor, out: f32[>..]&) {
    out.clear();
    out.resize(ggml::nelements(t), 0.0);
    ggml::backend_get_f32(t, out, 0);
}

// tokens -> the text encoder's CNN output [C, n_tok]
fn kokoro_text(k: NamedGen&, tokens: const i32[:], out: f32[>..]&) {
    var gg = gen_graph_new();
    let ctx = gg.ctx;
    let p = "a.gen.text.";
    let n_tok = tokens.len;
    let inp = kinput(gg, "inp_tokens", ggml::TYPE_I32, n_tok, 1);
    let tok = ggml::reshape_1d(ctx, inp, n_tok);
    var x = ggml::get_rows(ctx, kt(k, str(p, "embedding.weight")), tok);     // [C, T]
    var i = 0;
    while kt_has(k, str(p, "cnn.", i, ".0.weight")) {
        let q = str(p, "cnn.", i);
        let kw = ggml::ne(kt(k, str(q, ".0.weight")), 0);
        x = kconv(k, gg, str(q, ".0"), ggml::cont(ctx, ggml::transpose(ctx, x)), 1, (kw - 1) / 2, 1);
        // a LayerNorm over the channels
        x = ggml::norm(ctx, ggml::cont(ctx, ggml::transpose(ctx, x)), 1e-5);
        x = ggml::add(ctx, ggml::mul(ctx, x, kt(k, str(q, ".1.gamma"))), kt(k, str(q, ".1.beta")));
        x = ggml::leaky_relu(ctx, x, 0.2, false);
        i++;
    }
    koutput(gg, "out_text", x);
    kokoro_alloc(k, gg);
    ggml::backend_set_i32(inp, tokens);
    kokoro_compute(k, gg);
    kokoro_get(x, out);
    ggml::free(gg.ctx);
}

// the shared LSTM's output [C, n_frames] -> the F0 and energy curves, 2 steps per frame
fn kokoro_f0n(k: NamedGen&, shared: const f32[:], n_frames: i64, style_v: const f32[:], f0: f32[>..]&, en: f32[>..]&) {
    var gg = gen_graph_new();
    let ctx = gg.ctx;
    let p = "a.gen.pred.";
    let inp = kinput(gg, "inp_x", ggml::TYPE_F32, KOK_N_HIDDEN, n_frames);
    let inp_style = kinput(gg, "inp_style", ggml::TYPE_F32, KOK_N_STYLE, 1);
    let style = ggml::reshape_1d(ctx, inp_style, KOK_N_STYLE);
    let x = ggml::cont(ctx, ggml::transpose(ctx, inp));
    var outs: ggml::Tensor[2] = [ggml::NONE, ggml::NONE];
    for curve, ci in ["F0", "N"] {
        var cur = x;
        for i in 3 {
            let q = str(p, curve, ".", i);
            cur = kadain_resblk(k, gg, q, cur, style, kt_has(k, str(q, ".pool.weight")));
        }
        cur = kconv(k, gg, str(p, curve, "_proj"), cur, 1, 0, 1);
        koutput(gg, if ci == 0 { "out_f0" } else { "out_n" }, cur);
        outs[ci] = cur;
    }
    kokoro_alloc(k, gg);
    ggml::backend_set_f32(inp, shared);
    ggml::backend_set_f32(inp_style, style_v);
    kokoro_compute(k, gg);
    kokoro_get(outs[0], f0);
    kokoro_get(outs[1], en);
    ggml::free(gg.ctx);
}

// the aligned text features, F0, energy and the source's STFT -> conv_post's output [n_fft + 2, n_har]
fn kokoro_dec(k: NamedGen&, asr_v: const f32[:], n_frames: i64, f0_v: const f32[:], en_v: const f32[:], har_v: const f32[:],
              n_har: i64, style_v: const f32[:], spec: f32[>..]&) {
    var gg = gen_graph_new();
    let ctx = gg.ctx;
    let p = "a.gen.dec.";
    let inp_asr = kinput(gg, "inp_asr", ggml::TYPE_F32, KOK_N_HIDDEN, n_frames);
    let inp_f0 = kinput(gg, "inp_f0", ggml::TYPE_F32, 2 * n_frames, 1);
    let inp_en = kinput(gg, "inp_n", ggml::TYPE_F32, 2 * n_frames, 1);
    let inp_har = kinput(gg, "inp_har", ggml::TYPE_F32, KOK_N_FFT + 2, n_har);
    let inp_style = kinput(gg, "inp_style", ggml::TYPE_F32, KOK_N_STYLE, 1);
    let style = ggml::reshape_1d(ctx, inp_style, KOK_N_STYLE);
    let asr = ggml::cont(ctx, ggml::transpose(ctx, inp_asr));
    let har = ggml::cont(ctx, ggml::transpose(ctx, inp_har));
    let f0 = kconv(k, gg, str(p, "F0_conv"), inp_f0, 2, 1, 1);
    let en = kconv(k, gg, str(p, "N_conv"), inp_en, 2, 1, 1);

    var x = ggml::concat(ctx, ggml::concat(ctx, asr, f0, 1), en, 1);
    x = kadain_resblk(k, gg, str(p, "encode"), x, style, false);
    let asr_res = kconv(k, gg, str(p, "asr_res.0"), asr, 1, 0, 1);
    var i = 0;
    while kt_has(k, str(p, "decode.", i, ".conv1.weight")) {
        let q = str(p, "decode.", i);
        x = ggml::concat(ctx, ggml::concat(ctx, ggml::concat(ctx, x, asr_res, 1), f0, 1), en, 1);
        x = kadain_resblk(k, gg, q, x, style, kt_has(k, str(q, ".pool.weight")));
        i++;
    }

    let g = str(p, "generator.");
    var n_ups = 0;
    while kt_has(k, str(g, "ups.", n_ups, ".weight")) { n_ups++; }
    for u in n_ups {
        let up_w = kt(k, str(g, "ups.", u, ".weight"));
        let up_b = kt(k, str(g, "ups.", u, ".bias"));
        // the transposed conv has a kernel of 2 * stride, and torch's padding stride / 2
        let stride = ggml::ne(up_w, 0) / 2;
        let trim = stride / 2;
        x = ggml::leaky_relu(ctx, x, 0.1, false);
        // the source's STFT brought to the rate of this stage
        let src_k = ggml::ne(kt(k, str(g, "noise_convs.", u, ".weight")), 0);
        let src_s = if src_k > 1 { src_k / 2 } else { 1 };
        var src = kconv(k, gg, str(g, "noise_convs.", u), har, src_s, if src_k > 1 { (src_s + 1) / 2 } else { 0 }, 1);
        src = kgen_resblock(k, gg, str(g, "noise_res.", u), src, style);
        x = ggml::conv_transpose_1d(ctx, up_w, x, stride as! i32, 0, 1);
        x = ggml::cont(ctx, ggml::view_2d(ctx, x, ggml::ne(x, 0) - 2 * trim, ggml::ne(x, 1), ggml::nb(x, 1), trim * ggml::element_size(x)));
        x = ggml::add(ctx, x, ggml::reshape_2d(ctx, up_b, 1, ggml::ne(up_b, 0)));
        if u == n_ups - 1 { x = ggml::pad_reflect_1d(ctx, x, 1, 0); }
        x = ggml::add(ctx, x, src);
        var acc = ggml::NONE;
        for j in 3 {
            let r = kgen_resblock(k, gg, str(g, "resblocks.", u * 3 + j), x, style);
            acc = if acc.p != 0 { ggml::add(ctx, acc, r) } else { r };
        }
        let third: f32 = 1.0 / 3.0;
        x = ggml::scale(ctx, acc, third);
    }
    x = ggml::leaky_relu(ctx, x, 0.01, false);
    x = kconv(k, gg, str(g, "conv_post"), x, 1, 3, 1);
    let out = ggml::cont(ctx, ggml::transpose(ctx, x));
    koutput(gg, "out_spec", out);
    kokoro_alloc(k, gg);
    ggml::backend_set_f32(inp_asr, asr_v);
    ggml::backend_set_f32(inp_style, style_v);
    ggml::backend_set_f32(inp_f0, f0_v);
    ggml::backend_set_f32(inp_en, en_v);
    ggml::backend_set_f32(inp_har, har_v);
    kokoro_compute(k, gg);
    kokoro_get(out, spec);
    ggml::free(gg.ctx);
}

//
// the host's side
//

fn ksigmoid(x: f32) -> f32 {
    let one: f32 = 1.0;
    return one / (one + exp(-x));
}

// y = W x, W row-major [n_out, n_in]: eight partial sums, then the rest, then the eight
fn kmatvec(w: const f32[:], x: const f32[:], n_out: i64, n_in: i64, y: f32[:]) {
    for o in n_out {
        let row = o * n_in;
        var acc: f32[8] = [0.0; 8];
        var i = 0;
        while i + 8 <= n_in {
            for j in 8 { acc[j] += w[row + i + j] * x[i + j]; }
            i += 8;
        }
        var sum: f32 = 0.0;
        while i < n_in {
            sum += w[row + i] * x[i];
            i++;
        }
        for j in 8 { sum += acc[j]; }
        y[o] = sum;
    }
}

// a bidirectional LSTM of one layer (torch's layout, the gates i f g o): x [n_t, n_in] -> y [n_t, 2 * n_h]
fn klstm(k: NamedGen&, name: const u8[:], x: const f32[:], n_t: i64, n_in: i64, y: f32[>..]&) {
    let n_h = KOK_N_HIDDEN / 2;
    y.clear();
    y.resize(n_t * 2 * n_h, 0.0);
    var gi: f32[>..] = [];
    var gh: f32[>..] = [];
    var h: f32[>..] = [];
    var c: f32[>..] = [];
    gi.resize(4 * n_h, 0.0);
    gh.resize(4 * n_h, 0.0);
    h.resize(n_h, 0.0);
    c.resize(n_h, 0.0);
    for dir in 2 {
        let sfx = if dir == 0 { "" } else { "_reverse" };
        let w_ih = kokoro_read(k, str(name, ".weight_ih_l0", sfx), 4 * n_h * n_in);
        let w_hh = kokoro_read(k, str(name, ".weight_hh_l0", sfx), 4 * n_h * n_h);
        let bias = kokoro_read(k, str(name, ".bias_l0", sfx), 4 * n_h);
        for j in n_h { h[j] = 0.0; c[j] = 0.0; }
        for s in n_t {
            let t = if dir == 0 { s } else { n_t - 1 - s };
            kmatvec(w_ih, x[t * n_in..(t + 1) * n_in], 4 * n_h, n_in, gi);
            kmatvec(w_hh, h, 4 * n_h, n_h, gh);
            let out = t * 2 * n_h + dir * n_h;
            for j in n_h {
                let ig = ksigmoid(gi[j] + gh[j] + bias[j]);
                let fg = ksigmoid(gi[n_h + j] + gh[n_h + j] + bias[n_h + j]);
                let gg = tanh(gi[2 * n_h + j] + gh[2 * n_h + j] + bias[2 * n_h + j]);
                let og = ksigmoid(gi[3 * n_h + j] + gh[3 * n_h + j] + bias[3 * n_h + j]);
                c[j] = fg * c[j] + ig * gg;
                h[j] = og * tanh(c[j]);
                y[out + j] = h[j];
            }
        }
    }
}

// the rows of x repeated by their durations: [n_tok, n_ch] -> [n_frames, n_ch]
fn kalign(x: const f32[:], dur: const i64[:], n_ch: i64) -> f32[>..] {
    var y: f32[>..] = [];
    for d, t in dur {
        for _ in d { y.append(x[t * n_ch..(t + 1) * n_ch]); }
    }
    return y;
}

// nearbyintf in the default rounding mode: halves to even
fn kround_even(x: f32) -> f32 {
    let r = floor(x);
    let d = x - r;
    if d > 0.5 { return r + 1.0; }
    if d < 0.5 { return r; }
    let half: f32 = r * 0.5;
    return if floor(half) == half { r } else { r + 1.0 };
}

// The prosody: the durations, the shared LSTM's output and the aligned text
// features ([n_frames, 512] each, into shared and asr); the number of frames.
fn kokoro_prosody(k: NamedGen&, bert: const f32[:], n_embd: i64, text_cnn: const f32[:], n_tok: i64, style: const f32[:],
                  speed: f32, shared: f32[>..]&, asr: f32[>..]&) -> i64 {
    let n_h = KOK_N_HIDDEN;
    let n_cat = n_h + KOK_N_STYLE;
    // bert_encoder, each row followed by the style
    let enc_w = kokoro_read(k, "a.gen.bert_enc.weight", n_h * n_embd);
    let enc_b = kokoro_read(k, "a.gen.bert_enc.bias", n_h);
    var x: f32[>..] = [];
    x.resize(n_tok * n_cat, 0.0);
    for t in n_tok {
        let row = t * n_cat;
        kmatvec(enc_w, bert[t * n_embd..(t + 1) * n_embd], n_h, n_embd, x[row..row + n_h]);
        for j in n_h { x[row + j] += enc_b[j]; }
        for j in KOK_N_STYLE { x[row + n_h + j] = style[j]; }
    }

    // the DurationEncoder: an LSTM, an AdaLayerNorm, the style again
    var y: f32[>..] = [];
    var gamma_beta: f32[>..] = [];
    gamma_beta.resize(2 * n_h, 0.0);
    var il = 0;
    while kt_has(k, str("a.gen.pred.text_encoder.lstms.", 2 * il, ".weight_ih_l0")) {
        klstm(k, str("a.gen.pred.text_encoder.lstms.", 2 * il), x, n_tok, n_cat, y);
        let norm = str("a.gen.pred.text_encoder.lstms.", 2 * il + 1, ".fc");
        let fc_w = kokoro_read(k, str(norm, ".weight"), 2 * n_h * KOK_N_STYLE);
        let fc_b = kokoro_read(k, str(norm, ".bias"), 2 * n_h);
        kmatvec(fc_w, style, 2 * n_h, KOK_N_STYLE, gamma_beta);
        for t in n_tok {
            let src = t * n_h;
            let dst = t * n_cat;
            var mean: f64 = 0.0;
            var vr: f64 = 0.0;
            for j in n_h { mean += y[src + j]; }
            mean /= n_h;
            for j in n_h { vr += (y[src + j] - mean) * (y[src + j] - mean); }
            let scale: f64 = 1.0 / sqrt(vr / n_h + 1e-5);
            for j in n_h {
                let v = ((y[src + j] - mean) * scale) as f32;
                let one: f32 = 1.0;
                x[dst + j] = (one + gamma_beta[j] + fc_b[j]) * v + gamma_beta[n_h + j] + fc_b[n_h + j];
            }
        }
        il++;
    }

    // the durations: frames per token
    klstm(k, "a.gen.pred.lstm", x, n_tok, n_cat, y);
    let n_bins = ggml::ne(kt(k, "a.gen.pred.duration_proj.linear_layer.weight"), 1);
    let proj_w = kokoro_read(k, "a.gen.pred.duration_proj.linear_layer.weight", n_bins * n_h);
    let proj_b = kokoro_read(k, "a.gen.pred.duration_proj.linear_layer.bias", n_bins);
    var dur: i64[>..] = [];
    var logits: f32[>..] = [];
    logits.resize(n_bins, 0.0);
    var n_frames = 0;
    for t in n_tok {
        kmatvec(proj_w, y[t * n_h..(t + 1) * n_h], n_bins, n_h, logits);
        var sum: f32 = 0.0;
        for j in n_bins { sum += ksigmoid(logits[j] + proj_b[j]); }
        // halves rounded to even, as torch.round
        let d = max(1, kround_even(sum / speed) as! i64);
        dur.push(d);
        n_frames += d;
    }

    let aligned = kalign(x, dur, n_cat);
    klstm(k, "a.gen.pred.shared", aligned, n_frames, n_cat, shared);
    // the text encoder's LSTM, on the CNN's output
    klstm(k, "a.gen.text.lstm", text_cnn[..n_tok * n_h], n_tok, n_h, y);
    asr.clear();
    asr.append(kalign(y, dur, n_h));
    return n_frames;
}

// std::normal_distribution<float> as libstdc++ draws it: Marsaglia's polar
// method over generate_canonical<float> (one 32-bit draw, divided by 2^32),
// the second value kept for the next call.
struct KGauss { saved: f32 = 0.0, has_saved: bool = false }

fn kcanonical(rng: sampler::Mt19937&) -> f32 {
    let sum = sampler::mt_next(rng) as f32;
    let tmp: f32 = 4294967296.0;
    var ret = sum / tmp;
    if ret >= 1.0 { ret = 0.99999994; }
    return ret;
}

fn kgauss(gs: KGauss&, rng: sampler::Mt19937&) -> f32 {
    if gs.has_saved {
        gs.has_saved = false;
        return gs.saved;
    }
    var x: f32 = 0.0;
    var y: f32 = 0.0;
    var r2: f32 = 0.0;
    loop {
        let two: f32 = 2.0;
        x = two * kcanonical(rng) - 1.0;
        y = two * kcanonical(rng) - 1.0;
        r2 = x * x + y * y;
        if !(r2 > 1.0 || r2 == 0.0) { break; }
    }
    let m2: f32 = -2.0;
    let mult = sqrt(m2 * log(r2) / r2);
    gs.saved = x * mult;
    gs.has_saved = true;
    return y * mult;
}

// The number of the source's STFT frames for n_frames frames: F0 has 2 steps a frame.
fn kokoro_n_har_of(n_frames: i64) -> i64 { 2 * n_frames * KOK_UPS / KOK_HOP + 1 }

// hn-nsf's source: f0 [2 * n_frames] -> the harmonic source, then its STFT as [n_har, 22]
// rows of magnitudes and phases; the number of rows.
fn kokoro_har_source(k: NamedGen&, f0: const f32[:], rng: sampler::Mt19937&, har: f32[>..]&) -> i64 {
    let n_f0 = f0.len;
    let n_wav = n_f0 * KOK_UPS;
    let lin_w = kokoro_read(k, "a.gen.dec.generator.m_source.l_linear.weight", KOK_N_HARM);
    let lin_b = kokoro_read(k, "a.gen.dec.generator.m_source.l_linear.bias", 1);
    let ups: f32 = KOK_UPS;
    // SineGen: the phase adds up at the F0 rate, then it is interpolated to the sample rate
    // (the reference's random start phase is dropped by its own downsampling)
    var phase: f32[>..] = [];
    phase.resize(n_f0 * KOK_N_HARM, 0.0);
    for h in KOK_N_HARM {
        var cum: f32 = 0.0;
        let hf: f32 = h + 1;
        for i in n_f0 {
            var rad = f0[i] * hf / KOK_SR;
            rad -= floor(rad);
            cum += rad;
            let two: f32 = 2.0;
            phase[i * KOK_N_HARM + h] = cum * two * KOK_PI * ups;
        }
    }
    var gs = KGauss { .. };
    var src: f32[>..] = [];
    src.resize(n_wav, 0.0);
    let half: f32 = 0.5;
    let zero: f32 = 0.0;
    let one: f32 = 1.0;
    for t in n_wav {
        let tf: f32 = t;
        let pos = max(zero, (tf + half) / ups - half);
        let i0 = min(pos as! i64, n_f0 - 1);
        let i1 = min(i0 + 1, n_f0 - 1);
        let i0f: f32 = i0;
        let frac = pos - i0f;
        let uv: f32 = if f0[t / KOK_UPS] > 10.0 { 1.0 } else { 0.0 };    // the voiced threshold
        let a: f32 = 0.003;
        let b: f32 = 0.1;
        let three: f32 = 3.0;
        let namp = uv * a + (one - uv) * b / three;
        var merged = lin_b[0];
        for h in KOK_N_HARM {
            let ph = (one - frac) * phase[i0 * KOK_N_HARM + h] + frac * phase[i1 * KOK_N_HARM + h];
            let s = b * sin(ph) * uv;
            let g = kgauss(gs, rng);
            merged += lin_w[h] * (s + namp * g);
        }
        src[t] = tanh(merged);
    }

    // the STFT: a periodic Hann window, centered with reflect padding
    let n_bins = KOK_N_FFT / 2 + 1;
    let n_har = n_wav / KOK_HOP + 1;
    guard n_f0 % 2 == 0 && n_har == kokoro_n_har_of(n_f0 / 2) else { abort("kokoro: har_source: unexpected F0 length"); }
    var win: f32[20] = [0.0; 20];
    var tab_cos: f32[20] = [0.0; 20];
    var tab_sin: f32[20] = [0.0; 20];
    let nfft: f32 = KOK_N_FFT;
    for i in KOK_N_FFT {
        let two: f32 = 2.0;
        let fi: f32 = i;
        win[i] = half - half * cos(two * KOK_PI * fi / nfft);
        tab_cos[i] = cos(two * KOK_PI * fi / nfft);
        tab_sin[i] = sin(two * KOK_PI * fi / nfft);
    }
    har.clear();
    har.resize(n_har * 2 * n_bins, 0.0);
    var frame: f32[20] = [0.0; 20];
    for fr in n_har {
        for i in KOK_N_FFT {
            var idx = fr * KOK_HOP - KOK_N_FFT / 2 + i;
            if idx < 0 { idx = -idx; }
            if idx >= n_wav { idx = 2 * (n_wav - 1) - idx; }
            frame[i] = src[idx] * win[i];
        }
        let out = fr * 2 * n_bins;
        for kb in n_bins {
            var re: f32 = 0.0;
            var im: f32 = 0.0;
            for i in KOK_N_FFT {
                let a = (kb * i) % KOK_N_FFT;
                re += frame[i] * tab_cos[a];
                im -= frame[i] * tab_sin[a];
            }
            har[out + kb] = sqrt(re * re + im * im);
            har[out + n_bins + kb] = atan2(im, re);
        }
    }
    return n_har;
}

// conv_post's rows [n_frames, 22] -> the waveform: magnitude exp(x), phase sin(x), a Hann overlap-add
fn kokoro_istft(spec: const f32[:], audio: f32[>..]&) {
    let n_bins = KOK_N_FFT / 2 + 1;
    let n_frames = spec.len / (2 * n_bins);
    let n_out = (n_frames - 1) * KOK_HOP;
    var win: f32[20] = [0.0; 20];
    var tab_cos: f32[20] = [0.0; 20];
    var tab_sin: f32[20] = [0.0; 20];
    let half: f32 = 0.5;
    let nfft: f32 = KOK_N_FFT;
    for i in KOK_N_FFT {
        let two: f32 = 2.0;
        let fi: f32 = i;
        win[i] = half - half * cos(two * KOK_PI * fi / nfft);
        tab_cos[i] = cos(two * KOK_PI * fi / nfft);
        tab_sin[i] = sin(two * KOK_PI * fi / nfft);
    }
    var acc: f32[>..] = [];
    var wsum: f32[>..] = [];
    acc.resize(max(n_out, 0) + KOK_N_FFT, 0.0);
    wsum.resize(max(n_out, 0) + KOK_N_FFT, 0.0);
    var re: f32[11] = [0.0; 11];
    var im: f32[11] = [0.0; 11];
    for fr in n_frames {
        let row = fr * 2 * n_bins;
        for kb in n_bins {
            let mag = exp(spec[row + kb]);
            let ph = sin(spec[row + n_bins + kb]);
            re[kb] = mag * cos(ph);
            im[kb] = mag * sin(ph);
        }
        for i in KOK_N_FFT {
            var v: f32 = 0.0;
            for kb in n_bins {
                let a = (kb * i) % KOK_N_FFT;
                let w: f32 = if kb == 0 || kb == KOK_N_FFT / 2 { 1.0 } else { 2.0 };
                v += w * (re[kb] * tab_cos[a] - im[kb] * tab_sin[a]);
            }
            let o = fr * KOK_HOP + i;
            acc[o] += v / nfft * win[i];
            wsum[o] += win[i] * win[i];
        }
    }
    audio.clear();
    audio.resize(max(n_out, 0), 0.0);
    for i in audio.len {
        let j = i + KOK_N_FFT / 2;      // the centering's pad dropped
        audio[i] = if wsum[j] > 1e-11 { acc[j] / wsum[j] } else { 0.0 };
    }
}

// encode_kokoro: an utterance's phoneme tokens and their features (the voice row, then the
// backbone's state of each token) into its audio, appended to audio; false (logged) on bad input.
fn kokoro_encode(k: NamedGen&, tokens: const i32[:], feats: const f32[:], speed: f32, rng: sampler::Mt19937&, audio: f32[>..]&) -> bool {
    let n_embd = k.n_embd;
    let n_tok = tokens.len;
    if n_tok < 2 || feats.len != 2 * KOK_N_STYLE + n_tok * n_embd {
        write_stderr(str("encode_kokoro: expected a voice row of ", 2 * KOK_N_STYLE, " values, then ", n_embd,
                         " values for each of the ", n_tok, " tokens\n"));
        return false;
    }
    if n_tok > KOK_N_TOK_MAX {
        write_stderr(str("encode_kokoro: ", n_tok, " tokens, at most ", KOK_N_TOK_MAX, " are allowed, split the text\n"));
        return false;
    }
    let n_vocab = ggml::ne(kt(k, "a.gen.text.embedding.weight"), 1);
    for t in tokens {
        if t < 0 || t >= n_vocab {
            write_stderr(str("encode_kokoro: phoneme token out of range (", t, ", vocabulary size ", n_vocab, ")\n"));
            return false;
        }
    }
    let style_dec = feats[..KOK_N_STYLE];
    let style_pred = feats[KOK_N_STYLE..2 * KOK_N_STYLE];
    let bert = feats[2 * KOK_N_STYLE..];

    var text_cnn: f32[>..] = [];
    kokoro_text(k, tokens, text_cnn);
    var shared: f32[>..] = [];
    var asr: f32[>..] = [];
    let n_frames = kokoro_prosody(k, bert, n_embd, text_cnn, n_tok, style_pred, speed, shared, asr);
    if n_frames > KOK_N_FRAMES_MAX {
        write_stderr(str("encode_kokoro: the utterance has ", n_frames, " frames, at most ", KOK_N_FRAMES_MAX,
                         " are allowed, split the text or raise the speed\n"));
        return false;
    }
    var f0: f32[>..] = [];
    var en: f32[>..] = [];
    kokoro_f0n(k, shared, n_frames, style_pred, f0, en);
    var har: f32[>..] = [];
    let n_har = kokoro_har_source(k, f0, rng, har);
    var spec: f32[>..] = [];
    kokoro_dec(k, asr, n_frames, f0, en, har, n_har, style_dec, spec);
    var out: f32[>..] = [];
    kokoro_istft(spec, out);
    audio.append(out);
    return true;
}

//
// the pipeline (kokoro_gen_audio_pipeline)
//

// is_any: the token's text is in chars (and not empty)
fn kok_is_any(id: i32, chars: const u8[:]) -> bool {
    let t = vocab::token_text(id);
    return t.len > 0 && find(chars, t) >= 0;
}

// split_len: the length of the segment that starts at pos, a long text cut at the last
// sentence end that fits, else at a weaker break
fn kok_split_len(ph: const i32[:], pos: i64, n_max: i64) -> i64 {
    if ph.len - pos <= n_max { return ph.len - pos; }
    for breaks in ["!.?\xe2\x80\xa6", ":;", ",\xe2\x80\x94", " "] {
        var len = n_max;
        while len > 1 {
            if kok_is_any(ph[pos + len - 1], breaks) { return len; }
            len--;
        }
    }
    return n_max;
}

// The speech of a prompt of phonemes in voice, into audio (24 kHz): its segments (each a
// whole one for the backbone and the generator, a pad at each end), the voice's row for
// each, the backbone's states, then the generator's audio of each; false (logged) on failure.
fn kokoro_speak(k: NamedGen&, c: context::Context&, m: model::Model&, prompt: const u8[:], voice: const u8[:], seed: u32,
                speed: f32, audio: f32[>..]&) -> bool {
    // one token per phoneme character, unknown characters dropped as the reference does
    // (an unordered_map: of tokens with the same text, the last)
    var phonemes: i32[>..] = [];
    var i = 0;
    while i < prompt.len {
        let ch = prompt[i];
        let n = if ch < 0x80 { 1 } else if ch < 0xE0 { 2 } else if ch < 0xF0 { 3 } else { 4 };
        let piece = prompt[i..min(i + n, prompt.len)];
        var id = vocab::n_tokens() - 1;
        while id >= 0 {
            if vocab::is_normal(id) && vocab::token_text(id) == piece { break; }
            id--;
        }
        if id >= 0 { phonemes.push(id as! i32); }
        i += n;
    }
    if phonemes.len == 0 {
        write_stderr("mtmd_helper_gen_audio: the prompt has no phoneme the model knows\n");
        return false;
    }
    // a voice is a table of style rows, the row picked by the number of phonemes
    let table = kokoro_read_any(k, str("voice.", voice));
    if table.len < KOK_N_VOICE_ROW || table.len % KOK_N_VOICE_ROW != 0 {
        write_stderr(str("mtmd_helper_gen_audio: unknown voice \"", voice, "\"\n"));
        return false;
    }
    // the backbone takes a whole segment in one batch, padded at both ends
    let n_max = min(min(c.n_ctx_seq, c.n_ubatch), m.hp.n_ctx_train);
    if n_max < 3 {
        write_stderr("mtmd_helper_gen_audio: the context is too small\n");
        return false;
    }
    let pad_tok = vocab::special_bos_id;
    var rng = sampler::Mt19937 { .. };
    sampler::mt_seed(rng, if seed == 0xFFFFFFFF { time_ns() as! u32 } else { seed });
    let n_embd = m.hp.n_embd as i64;
    var pos = 0;
    while pos < phonemes.len {
        let len = kok_split_len(phonemes, pos, n_max - 2);
        var toks: i32[>..] = [];
        toks.push(pad_tok);
        toks.append(phonemes[pos..pos + len]);
        toks.push(pad_tok);
        let row = min(len - 1, table.len / KOK_N_VOICE_ROW - 1);
        var feats: f32[>..] = [];
        feats.append(table[row * KOK_N_VOICE_ROW..(row + 1) * KOK_N_VOICE_ROW]);
        // the backbone: the encoder is not causal, one whole segment per call
        var p: i64[>..] = [];
        var seqs: u64[>..] = [];
        var outs: i32[>..] = [];
        for t in toks.len {
            p.push(t);
            seqs.push(1);
            outs.push(t as! i32);
        }
        var lg: f32[>..] = [];
        context::decode_all_outputs(c, m, toks, p, seqs, lg, outs, c.n_ubatch);
        feats.append(context::embd_out[..toks.len * n_embd]);
        if !kokoro_encode(k, toks, feats, speed, rng, audio) { return false; }
        pos += len;
        // a segment does not start with a space
        while pos < phonemes.len && kok_is_any(phonemes[pos], " ") { pos++; }
    }
    return true;
}
