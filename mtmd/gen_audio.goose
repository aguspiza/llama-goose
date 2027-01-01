// Audio generation from an mmproj (its gen-audio part, "clip.gen.audio"):
// so far LFM3-Audio's (lfm3a_gen). Two graphs: GEN_CODE, a MaskGIT pass of
// the depthformer over a frame's codebooks from the text model's hidden
// state (logits per codebook, and the embedding of the frame's codes fed
// back to the text model), and GEN_WAV, the codec decoder of a frame's codes
// into STFT frames, whose inverse runs on the host. The decoder keeps its
// short convolutions' taps, its attention window and its position between
// calls (the gen state).
// port-of: tools/mtmd/models/lfm3a-gen.cpp
// port-of: tools/mtmd/mtmd-model.cpp (lfm3a_gen) tools/mtmd/mtmd-subcontext.cpp (lfm3a_gen) tools/mtmd/mtmd.cpp (mtmd_gen_audio_*)
import std;
import math;
import ggml from "../ggml";
import ggml.gguf;
import llama from "../llama";
import llama.backend;
import .clip;
import .audio;
namespace mtmd;

// One block of the depthformer or of the codec decoder: a short convolution
// or a gated attention, with LFM3's sandwich norms.
struct GenLayer {
    ln_1_w: ggml::Tensor = ggml::NONE,
    attn_post_norm_w: ggml::Tensor = ggml::NONE,
    ln_2_w: ggml::Tensor = ggml::NONE,
    ff_post_norm_w: ggml::Tensor = ggml::NONE,
    ff_gate_w: ggml::Tensor = ggml::NONE,
    ff_up_w: ggml::Tensor = ggml::NONE,
    ff_down_w: ggml::Tensor = ggml::NONE,
    conv_pw1_w: ggml::Tensor = ggml::NONE,
    conv_dw_w: ggml::Tensor = ggml::NONE,
    conv_pw2_w: ggml::Tensor = ggml::NONE,
    q_w: ggml::Tensor = ggml::NONE,
    k_w: ggml::Tensor = ggml::NONE,
    v_w: ggml::Tensor = ggml::NONE,
    o_w: ggml::Tensor = ggml::NONE,
    q_norm: ggml::Tensor = ggml::NONE,
    k_norm: ggml::Tensor = ggml::NONE,
    attn_gate_w: ggml::Tensor = ggml::NONE,
}

// LiquidCodecConfig's, fixed by mtmd's loader
let WAV_N_LAYER = 8;
let WAV_N_EMBD = 512;
let WAV_EPS: f32 = 1e-5;
let WAV_ROPE_THETA: f32 = 1000000.0;
let WAV_SWA = 30;                // decoder_window
let WAV_FRAME_STACK = 6;         // STFT frames per codec frame
let GEN_SAMPLE_RATE = 24000;
let GEN_N_FFT = 1280;
let GEN_HOP = 320;
let GEN_MAX_NODES = 8192;

// The gen-audio subcontext (mtmd_subcontext of the GEN_AUDIO modality) and
// its gen state.
struct GenAudio {
    meta: gguf::Ctx = gguf::Ctx { p: 0 },
    ctx_meta: ggml::Ctx = ggml::Ctx { p: 0 },
    ctx: ggml::Ctx = ggml::Ctx { p: 0 },
    buf: ggml::Buffer = ggml::Buffer { p: 0 },
    backend: ggml::Backend = ggml::Backend { p: 0 },       // the CPU's
    gpu_backend: ggml::Backend = ggml::Backend { p: 0 },
    sched: ggml::Sched = ggml::Sched { p: 0 },             // with a GPU, else galloc
    galloc: ggml::Gallocr = ggml::Gallocr { p: 0 },
    n_threads: i32 = 0,
    // hparams
    n_embd: i64 = 0,
    n_head: i64 = 0,
    n_head_kv: i64 = 0,
    n_layer: i64 = 0,
    eps: f32 = 0.0,
    rope_theta: f32 = 1000000.0,
    temp: f32 = 0.4,             // the speech codes' sampling, the model card's
    top_k: i64 = 0,
    penalty_repeat: f32 = 1.2,
    penalty_last_n: i64 = 64,
    default_voice: u8[..64] = [],
    wav_n_head: i64 = 0,
    wav_n_head_kv: i64 = 0,
    // the depthformer
    proj_in_w: ggml::Tensor = ggml::NONE,
    proj_in_b: ggml::Tensor = ggml::NONE,
    embd_w: ggml::Tensor = ggml::NONE,       // [n_embd, n_vocab, n_cb], tied to the head
    out_embd_w: ggml::Tensor = ggml::NONE,   // [n_mmproj_embd, n_vocab * n_cb]
    norm_w: ggml::Tensor = ggml::NONE,
    head_norm_w: ggml::Tensor = ggml::NONE,
    mask_embd: ggml::Tensor = ggml::NONE,
    layers: GenLayer[..8] = [],
    // the codec decoder
    quant_cb_w: ggml::Tensor = ggml::NONE,
    quant_out_w: ggml::Tensor = ggml::NONE,
    quant_out_b: ggml::Tensor = ggml::NONE,
    tfm_in_w: ggml::Tensor = ggml::NONE,
    tfm_in_b: ggml::Tensor = ggml::NONE,
    tfm_out_w: ggml::Tensor = ggml::NONE,
    tfm_out_b: ggml::Tensor = ggml::NONE,
    tfm_norm_w: ggml::Tensor = ggml::NONE,
    wav_layers: GenLayer[..8] = [],
    // the gen state: "pos", then each decoder layer's conv taps or keys and values
    st_ctx: ggml::Ctx = ggml::Ctx { p: 0 },
    st_buf: ggml::Buffer = ggml::Buffer { p: 0 },
    slots: ggml::Tensor[..32] = [],
}

// The ISTFT of the one gen state's decoder.
var gen_istft = Istft { .. };

fn gen_key_u32(g: GenAudio&, key: const u8[:], required: bool = true) -> i64 {
    let id = gguf::find_key(g.meta, key);
    if id < 0 {
        if required { abort(str("mmproj: key not found: ", key)); }
        return 0;
    }
    return gguf::get_val_u32(g.meta, id);
}

// The tensor of the file named, loaded with the others (get_tensor).
fn gen_tensor(g: GenAudio&, name: const u8[:], required: bool = true) -> ggml::Tensor {
    let t = ggml::get_tensor(g.ctx_meta, name);
    if t.p == 0 {
        if required { abort(str("load_tensors: unable to find tensor ", name)); }
        return ggml::NONE;
    }
    let d = ggml::dup_tensor(g.ctx, t);
    ggml::set_name(d, name);
    return d;
}

fn gen_layer_tensor(g: GenAudio&, prefix: const u8[:], il: i64, name: const u8[:], required: bool = false) -> ggml::Tensor {
    return gen_tensor(g, str(prefix, ".blk.", il, ".", name, ".weight"), required);
}

// Whether the mmproj generates audio, and LFM3-Audio's way (mtmd_gen_audio_get_info).
fn has_gen_audio(path: const u8[:]) -> bool {
    let meta = gguf::init_from_file(path);
    guard meta.p != 0 else { abort(str("failed to load the mmproj ", path)); }
    let id = gguf::find_key(meta, "clip.has_gen_audio_encoder");
    return id >= 0 && gguf::get_val_bool(meta, id);
}

// Frees what load_gen_audio made (mtmd_free).
fn free_gen_audio(g: GenAudio&) {
    if g.st_buf.p != 0 { ggml::backend_buffer_free(g.st_buf); }
    if g.st_ctx.p != 0 { ggml::free(g.st_ctx); }
    if g.sched.p != 0 { ggml::sched_free(g.sched); }
    if g.galloc.p != 0 { ggml::gallocr_free(g.galloc); }
    if g.buf.p != 0 { ggml::backend_buffer_free(g.buf); }
    if g.gpu_backend.p != 0 { ggml::backend_free(g.gpu_backend); }
    if g.backend.p != 0 { ggml::backend_free(g.backend); }
    if g.ctx.p != 0 { ggml::free(g.ctx); }
    if g.ctx_meta.p != 0 { ggml::free(g.ctx_meta); }
    if g.meta.p != 0 { gguf::free(g.meta); }
    g = GenAudio { .. };
}

// Loads the gen-audio part of an mmproj (mtmd_model_load of the GEN_AUDIO
// modality): its hyperparameters, and its weights on the GPU with use_gpu
// (as clip's), else on the CPU.
fn load_gen_audio(g: GenAudio&, path: const u8[:], n_threads: i32, use_gpu: bool) {
    g.ctx_meta = ggml::Ctx { p: 0 };
    g.meta = gguf::init_with_tensors(path, true, g.ctx_meta);
    guard g.meta.p != 0 else { abort(str("failed to load the mmproj ", path)); }
    var proj: u8[>..] = [];
    let pid = gguf::find_key(g.meta, "clip.gen.audio.projector_type");
    if pid >= 0 { gguf::get_val_str(g.meta, pid, proj); }
    guard proj == "lfm3a_gen" else { abort(str("mmproj: audio generation of projector type '", proj, "' is not ported yet")); }

    g.n_embd = gen_key_u32(g, "clip.gen.audio.embedding_length");
    g.n_head = gen_key_u32(g, "clip.gen.audio.attention.head_count");
    g.n_layer = gen_key_u32(g, "clip.gen.audio.block_count");
    g.n_head_kv = g.n_head;
    let kv = gguf::find_key(g.meta, "clip.gen.audio.attention.head_count_kv");
    if kv >= 0 { g.n_head_kv = gguf::get_val_u32(g.meta, kv); }
    let eid = gguf::find_key(g.meta, "clip.gen.audio.attention.layer_norm_epsilon");
    guard eid >= 0 else { abort("mmproj: key not found: clip.gen.audio.attention.layer_norm_epsilon"); }
    g.eps = gguf::get_val_f32(g.meta, eid);
    var dv: u8[>..] = [];
    let did = gguf::find_key(g.meta, "clip.gen.audio.default_voice");
    if did >= 0 { gguf::get_val_str(g.meta, did, dv); }
    g.default_voice.clear();
    g.default_voice.append(dv[..min(dv.len, g.default_voice.cap)]);
    // the speech codes' sampling: the converter writes the model card's
    let t_id = gguf::find_key(g.meta, "clip.gen.audio.sampling.temp");
    if t_id >= 0 { g.temp = gguf::get_val_f32(g.meta, t_id); }
    let k_id = gguf::find_key(g.meta, "clip.gen.audio.sampling.top_k");
    if k_id >= 0 { g.top_k = gguf::get_val_i32(g.meta, k_id); }
    let r_id = gguf::find_key(g.meta, "clip.gen.audio.sampling.penalty_repeat");
    if r_id >= 0 { g.penalty_repeat = gguf::get_val_f32(g.meta, r_id); }
    let n_id = gguf::find_key(g.meta, "clip.gen.audio.sampling.penalty_last_n");
    if n_id >= 0 { g.penalty_last_n = gguf::get_val_i32(g.meta, n_id); }
    guard g.n_layer <= g.layers.cap else { abort("mmproj: too many depthformer layers"); }

    g.ctx = ggml::init((gguf::get_n_tensors(g.meta) + 1) * ggml::tensor_overhead(), true);
    // the depthformer's layers (the generic loop, prefix a.gen.code)
    g.layers.clear();
    for il in g.n_layer {
        let p = "a.gen.code";
        var ly = GenLayer { .. };
        ly.k_w = gen_layer_tensor(g, p, il, "attn_k");
        ly.q_w = gen_layer_tensor(g, p, il, "attn_q");
        ly.v_w = gen_layer_tensor(g, p, il, "attn_v");
        ly.o_w = gen_layer_tensor(g, p, il, "attn_out", true);
        ly.k_norm = gen_layer_tensor(g, p, il, "attn_k_norm");
        ly.q_norm = gen_layer_tensor(g, p, il, "attn_q_norm");
        ly.ln_1_w = gen_layer_tensor(g, p, il, "ln1");
        ly.ln_2_w = gen_layer_tensor(g, p, il, "ln2");
        ly.attn_post_norm_w = gen_layer_tensor(g, p, il, "attn_post_norm");
        ly.ff_post_norm_w = gen_layer_tensor(g, p, il, "ffn_post_norm");
        ly.ff_up_w = gen_layer_tensor(g, p, il, "ffn_up", true);
        ly.ff_gate_w = gen_layer_tensor(g, p, il, "ffn_gate");
        ly.ff_down_w = gen_layer_tensor(g, p, il, "ffn_down", true);
        g.layers.push(ly);
    }
    for il in g.n_layer { g.layers[il].attn_gate_w = gen_layer_tensor(g, "a.gen.code", il, "attn_gate", true); }
    g.proj_in_w = gen_tensor(g, "a.gen.code.proj_in.weight");
    g.proj_in_b = gen_tensor(g, "a.gen.code.proj_in.bias");
    g.embd_w = gen_tensor(g, "a.gen.code.embd.weight");
    g.out_embd_w = gen_tensor(g, "a.gen.code.out_embd.weight");
    g.norm_w = gen_tensor(g, "a.gen.code.output_norm.weight");
    g.head_norm_w = gen_tensor(g, "a.gen.code.head_norm.weight");
    g.mask_embd = gen_tensor(g, "a.gen.code.mask_embd");
    // the codec decoder: the FSQ table, one projection over the codebooks, LFM3 blocks
    g.quant_cb_w = gen_tensor(g, "a.gen.wav.quant.first.codebook.weight");
    g.quant_out_w = gen_tensor(g, "a.gen.wav.quant.first.out_proj.weight");
    g.quant_out_b = gen_tensor(g, "a.gen.wav.quant.first.out_proj.bias");
    g.tfm_in_w = gen_tensor(g, "a.gen.wav.tfm.in_proj.weight");
    g.tfm_in_b = gen_tensor(g, "a.gen.wav.tfm.in_proj.bias");
    g.tfm_out_w = gen_tensor(g, "a.gen.wav.tfm.out_proj.weight");
    g.tfm_out_b = gen_tensor(g, "a.gen.wav.tfm.out_proj.bias");
    g.tfm_norm_w = gen_tensor(g, "a.gen.wav.tfm.output_norm.weight");
    g.wav_layers.clear();
    for il in WAV_N_LAYER {
        let p = "a.gen.wav.tfm";
        var ly = GenLayer { .. };
        ly.ln_1_w = gen_layer_tensor(g, p, il, "ln1", true);
        ly.attn_post_norm_w = gen_layer_tensor(g, p, il, "attn_post_norm", true);
        ly.ln_2_w = gen_layer_tensor(g, p, il, "ln2", true);
        ly.ff_post_norm_w = gen_layer_tensor(g, p, il, "ffn_post_norm", true);
        ly.ff_gate_w = gen_layer_tensor(g, p, il, "ffn_gate", true);
        ly.ff_up_w = gen_layer_tensor(g, p, il, "ffn_up", true);
        ly.ff_down_w = gen_layer_tensor(g, p, il, "ffn_down", true);
        ly.conv_pw1_w = gen_layer_tensor(g, p, il, "conv_pw1");
        ly.conv_dw_w = gen_layer_tensor(g, p, il, "conv_dw");
        ly.conv_pw2_w = gen_layer_tensor(g, p, il, "conv_pw2");
        ly.q_w = gen_layer_tensor(g, p, il, "attn_q");
        ly.k_w = gen_layer_tensor(g, p, il, "attn_k");
        ly.v_w = gen_layer_tensor(g, p, il, "attn_v");
        ly.o_w = gen_layer_tensor(g, p, il, "attn_out");
        ly.q_norm = gen_layer_tensor(g, p, il, "attn_q_norm");
        ly.k_norm = gen_layer_tensor(g, p, il, "attn_k_norm");
        ly.attn_gate_w = gen_layer_tensor(g, p, il, "attn_gate");
        let is_conv = ly.conv_pw1_w.p != 0 && ly.conv_dw_w.p != 0 && ly.conv_pw2_w.p != 0;
        let is_attn = ly.q_w.p != 0 && ly.k_w.p != 0 && ly.v_w.p != 0 && ly.o_w.p != 0 && ly.q_norm.p != 0 &&
                      ly.k_norm.p != 0 && ly.attn_gate_w.p != 0;
        guard is_conv != is_attn else { abort(str("load_tensors: codec layer ", il, " is neither a conv nor an attention block")); }
        if is_attn {
            let d_head = ggml::ne(ly.q_norm, 0);
            g.wav_n_head = ggml::ne(ly.q_w, 1) / d_head;
            g.wav_n_head_kv = ggml::ne(ly.k_w, 1) / d_head;
        }
        g.wav_layers.push(ly);
    }

    g.backend = ggml::backend_cpu_init();
    let dev = if use_gpu { gpu_device() } else { -1 };
    if dev >= 0 {
        let d = ggml::dev_get(dev);
        g.gpu_backend = ggml::dev_init(d, 0);
        g.buf = ggml::backend_alloc_ctx_tensors_from_buft(g.ctx, ggml::dev_buffer_type(d));
        g.sched = llama::sched_new(g.gpu_backend, g.backend, ggml::dev_buffer_type(d),
                                   ggml::backend_get_default_buffer_type(g.backend), GEN_MAX_NODES);
    } else {
        g.buf = ggml::backend_alloc_ctx_tensors(g.ctx, g.backend);
        g.galloc = ggml::gallocr_new(g.backend);
    }
    // the weights' buffer, as mtmd marks it: the scheduler runs an op where its weight is
    ggml::backend_buffer_set_usage(g.buf, 1);
    guard gguf::load_tensor_data(g.meta, g.ctx, path) else { abort(str("failed to read the tensors of ", path)); }
    g.n_threads = n_threads;
    gen_state_init(g);
}

// The embedding the text model reads (n_mmproj_embd).
fn gen_n_mmproj_embd(g: GenAudio&) -> i64 { ggml::ne(g.out_embd_w, 0) }
fn gen_n_cb(g: GenAudio&) -> i64 { ggml::ne(g.embd_w, 2) }
fn gen_n_vocab(g: GenAudio&) -> i64 { ggml::ne(g.embd_w, 1) }

// The predefined voices of LFM3-Audio, named in the "tts" template's prompt
// (mtmd's one-off for it): the default first, then by name.
fn gen_voice_name(g: GenAudio&, idx: i64) -> const u8[:] {
    let names = ["female", "male"];
    var def = -1;
    for n, i in names { if n == g.default_voice { def = i; } }
    if def >= 0 && idx == 0 { return names[def]; }
    var k = if def >= 0 { 1 } else { 0 };
    for n, i in names {
        guard i != def else { continue; }
        if k == idx { return n; }
        k++;
    }
    return "";
}

// The voice of that name, matched without case (mtmd_gen_audio_get_voice); "" if none.
fn gen_find_voice(g: GenAudio&, name: const u8[:]) -> const u8[:] {
    for i in 2 {
        let n = gen_voice_name(g, i);
        guard n.len == name.len else { continue; }
        var same = true;
        for c, j in n { if to_lower(c) != to_lower(name[j]) { same = false; } }
        if same { return n; }
    }
    return "";
}

fn to_lower(c: u8) -> u8 { if c >= 'A' && c <= 'Z' { c + 32 } else { c } }

//
// the gen state (mtmd_subcontext::gen_state_init)
//

// The state slots of the decoder (list_lfm3a_gen_state_slots), made zero.
fn gen_state_init(g: GenAudio&) {
    let prefix = WAV_SWA - 1;
    g.st_ctx = ggml::init(32 * ggml::tensor_overhead(), true);
    g.slots.clear();
    g.slots.push(ggml::new_tensor_2d(g.st_ctx, ggml::TYPE_F32, 1, 1));
    for ly in g.wav_layers {
        if ly.conv_dw_w.p != 0 {
            g.slots.push(ggml::new_tensor_2d(g.st_ctx, ggml::TYPE_F32, ggml::ne(ly.conv_dw_w, 0) - 1, WAV_N_EMBD));
        } else {
            g.slots.push(ggml::new_tensor_2d(g.st_ctx, ggml::TYPE_F32, ggml::ne(ly.k_w, 1), prefix));
            g.slots.push(ggml::new_tensor_2d(g.st_ctx, ggml::TYPE_F32, ggml::ne(ly.v_w, 1), prefix));
        }
    }
    g.st_buf = if g.gpu_backend.p != 0 { ggml::backend_alloc_ctx_tensors(g.st_ctx, g.gpu_backend) }
               else { ggml::backend_alloc_ctx_tensors(g.st_ctx, g.backend) };
    ggml::backend_buffer_clear(g.st_buf, 0);
    istft_init(gen_istft, GEN_N_FFT, GEN_HOP);
}

// mtmd_gen_state_reset: the decoder's state zero, the ISTFT anew.
fn gen_state_reset(g: GenAudio&) {
    ggml::backend_buffer_clear(g.st_buf, 0);
    istft_init(gen_istft, GEN_N_FFT, GEN_HOP);
}

//
// the graphs (mtmd_graph_lfm3a_gen)
//

struct GG { ctx: ggml::Ctx, gf: ggml::Graph }

fn gen_norm(gg: GG&, cur: ggml::Tensor, w: ggml::Tensor, eps: f32) -> ggml::Tensor {
    var t = ggml::rms_norm(gg.ctx, cur, eps);
    if w.p != 0 { t = ggml::mul(gg.ctx, t, w); }
    return t;
}

// build_ffn with a gate, SiLU, no biases.
fn gen_ffn(gg: GG&, cur: ggml::Tensor, ly: GenLayer) -> ggml::Tensor {
    let ctx = gg.ctx;
    let tmp = ggml::mul_mat(ctx, ly.ff_up_w, cur);
    var t = ggml::mul_mat(ctx, ly.ff_gate_w, cur);
    t = ggml::swiglu_split(ctx, t, tmp);
    return ggml::mul_mat(ctx, ly.ff_down_w, t);
}

// build_attn without flash attention (mtmd's choice for this subcontext):
// q, k, v [d_head, n_head(_kv), n_pos]; the output projection left to the caller.
fn gen_attn(gg: GG&, q_cur: ggml::Tensor, k_cur: ggml::Tensor, v_cur: ggml::Tensor, kq_mask: ggml::Tensor, kq_scale: f32) -> ggml::Tensor {
    let ctx = gg.ctx;
    ggml::build_forward_order(gg.gf, q_cur);
    ggml::build_forward_order(gg.gf, k_cur);
    ggml::build_forward_order(gg.gf, v_cur);
    let q = ggml::permute(ctx, q_cur, 0, 2, 1, 3);
    let k = ggml::permute(ctx, k_cur, 0, 2, 1, 3);
    let v = ggml::cont(ctx, ggml::permute(ctx, v_cur, 1, 2, 0, 3));
    var kq = ggml::mul_mat(ctx, k, q);
    kq = ggml::soft_max_ext(ctx, kq, kq_mask, kq_scale, 0.0);
    let kqv = ggml::mul_mat(ctx, v, kq);
    let cur = ggml::permute(ctx, kqv, 0, 2, 1, 3);
    return ggml::cont_2d(ctx, cur, ggml::ne(cur, 0) * ggml::ne(cur, 1), ggml::ne(cur, 2) * ggml::ne(cur, 3));
}

// A pre-norm LFM block around op's output (build_lfm_layer).
fn gen_layer_pre(gg: GG&, inpL: ggml::Tensor, ly: GenLayer, eps: f32) -> ggml::Tensor {
    return gen_norm(gg, inpL, ly.ln_1_w, eps);
}

fn gen_layer_post(gg: GG&, inpL_in: ggml::Tensor, op_out: ggml::Tensor, ly: GenLayer, eps: f32) -> ggml::Tensor {
    let ctx = gg.ctx;
    var cur = op_out;
    if ly.attn_post_norm_w.p != 0 { cur = gen_norm(gg, cur, ly.attn_post_norm_w, eps); }
    let inpL = ggml::add(ctx, cur, inpL_in);
    cur = gen_norm(gg, inpL, ly.ln_2_w, eps);
    cur = gen_ffn(gg, cur, ly);
    if ly.ff_post_norm_w.p != 0 { cur = gen_norm(gg, cur, ly.ff_post_norm_w, eps); }
    return ggml::add(ctx, inpL, cur);
}

// GQA with q/k RMSNorm, NEOX rope, an optional cached K/V prefix and the
// per-head sigmoid gate (build_lfm_attn); k_all, v_all: the keys and values
// with the cached ones.
fn gen_lfm_attn(gg: GG&, cur: ggml::Tensor, ly: GenLayer, n_head: i64, n_head_kv: i64, eps: f32, rope_theta: f32,
                inp_pos: ggml::Tensor, kq_mask: ggml::Tensor, k_cache: ggml::Tensor, v_cache: ggml::Tensor) -> ggml::Tensor, ggml::Tensor, ggml::Tensor {
    let ctx = gg.ctx;
    let n_pos = ggml::ne(cur, 1);
    let head_dim = ggml::ne(ly.q_norm, 0);
    var q = ggml::reshape_3d(ctx, ggml::mul_mat(ctx, ly.q_w, cur), head_dim, n_head, n_pos);
    var kc = ggml::reshape_3d(ctx, ggml::mul_mat(ctx, ly.k_w, cur), head_dim, n_head_kv, n_pos);
    let vc = ggml::mul_mat(ctx, ly.v_w, cur);
    q = gen_norm(gg, q, ly.q_norm, eps);
    kc = gen_norm(gg, kc, ly.k_norm, eps);
    q = ggml::rope_ext(ctx, q, inp_pos, ggml::NONE, head_dim as i32, ggml::ROPE_TYPE_NEOX, 0, rope_theta, 1.0, 0.0, 1.0, 0.0, 0.0);
    kc = ggml::rope_ext(ctx, kc, inp_pos, ggml::NONE, head_dim as i32, ggml::ROPE_TYPE_NEOX, 0, rope_theta, 1.0, 0.0, 1.0, 0.0, 0.0);
    var k = ggml::reshape_2d(ctx, kc, head_dim * n_head_kv, n_pos);
    var v = vc;
    if k_cache.p != 0 {
        k = ggml::concat(ctx, k_cache, k, 1);
        v = ggml::concat(ctx, v_cache, v, 1);
    }
    let n_kv = ggml::ne(k, 1);
    var attn = gen_attn(gg, q, ggml::reshape_3d(ctx, k, head_dim, n_head_kv, n_kv), ggml::reshape_3d(ctx, v, head_dim, n_head_kv, n_kv),
                        kq_mask, 1.0 / sqrt(head_dim as f32));
    let gate = ggml::sigmoid(ctx, ggml::mul_mat(ctx, ly.attn_gate_w, cur));
    attn = ggml::mul(ctx, ggml::reshape_3d(ctx, attn, head_dim, n_head, n_pos), ggml::reshape_3d(ctx, gate, 1, n_head, n_pos));
    attn = ggml::mul_mat(ctx, ly.o_w, ggml::reshape_2d(ctx, attn, head_dim * n_head, n_pos));
    return attn, k, v;
}

// The short convolution: in_proj, b * x, a causal depthwise convolution over
// [state | b * x], c * that, out_proj (build_lfm_conv); and the state out.
fn gen_lfm_conv(gg: GG&, cur: ggml::Tensor, ly: GenLayer, conv_state: ggml::Tensor) -> ggml::Tensor, ggml::Tensor {
    let ctx = gg.ctx;
    let n_embd_c = ggml::ne(cur, 0);
    let n_pos = ggml::ne(cur, 1);
    let bcx = ggml::mul_mat(ctx, ly.conv_pw1_w, cur);
    let nb1 = ggml::nb(bcx, 1);
    let b = ggml::view_2d(ctx, bcx, n_embd_c, n_pos, nb1, 0);
    let c = ggml::view_2d(ctx, bcx, n_embd_c, n_pos, nb1, ggml::row_size(ggml::tensor_type(bcx), n_embd_c));
    let x = ggml::view_2d(ctx, bcx, n_embd_c, n_pos, nb1, ggml::row_size(ggml::tensor_type(bcx), 2 * n_embd_c));
    var bx = ggml::cont(ctx, ggml::transpose(ctx, ggml::mul(ctx, b, x)));
    bx = ggml::concat(ctx, conv_state, bx, 0);
    let d_conv = ggml::ne(conv_state, 0);
    let st_out = ggml::cont(ctx, ggml::view_2d(ctx, bx, d_conv, n_embd_c, ggml::nb(bx, 1), n_pos * ggml::nb(bx, 0)));
    var out = ggml::ssm_conv(ctx, ggml::reshape_3d(ctx, bx, ggml::ne(bx, 0), n_embd_c, 1), ly.conv_dw_w);
    out = ggml::mul(ctx, c, ggml::reshape_2d(ctx, out, n_embd_c, n_pos));
    return ggml::mul_mat(ctx, ly.conv_pw2_w, out), st_out;
}

// The inputs and outputs of a GEN_CODE graph; inp_raw and inp_mask are
// absent when every code is known (only the feedback embedding).
struct CodeGraph { inp_codes: ggml::Tensor, inp_raw: ggml::Tensor, inp_mask: ggml::Tensor, logits: ggml::Tensor, fb: ggml::Tensor }

// build_gen_code: one MaskGIT pass, the hidden state and the known codes
// into the logits of every codebook; the feedback embedding of the codes.
fn build_gen_code(gg: GG&, g: GenAudio&, all_known: bool) -> CodeGraph {
    let ctx = gg.ctx;
    let n_cb = gen_n_cb(g);
    let n_vocab = gen_n_vocab(g);
    let n_embd = g.n_embd;
    let n_mmproj = gen_n_mmproj_embd(g);
    var cg = CodeGraph { inp_codes: ggml::new_tensor_1d(ctx, ggml::TYPE_I32, n_cb), inp_raw: ggml::NONE, inp_mask: ggml::NONE,
                         logits: ggml::NONE, fb: ggml::NONE };
    ggml::set_name(cg.inp_codes, "inp_codes");
    ggml::set_input(cg.inp_codes);
    var fb = ggml::get_rows(ctx, g.out_embd_w, cg.inp_codes);
    fb = ggml::sum_rows(ctx, ggml::cont(ctx, ggml::transpose(ctx, fb)));
    fb = ggml::reshape_2d(ctx, fb, n_mmproj, 1);
    ggml::set_name(fb, "gen_embd");
    cg.fb = fb;
    guard !all_known else { return cg; }

    cg.inp_raw = ggml::new_tensor_1d(ctx, ggml::TYPE_F32, n_mmproj);
    ggml::set_name(cg.inp_raw, "inp_raw");
    ggml::set_input(cg.inp_raw);
    cg.inp_mask = ggml::new_tensor_2d(ctx, ggml::TYPE_F32, 1, n_cb);
    ggml::set_name(cg.inp_mask, "inp_mask");
    ggml::set_input(cg.inp_mask);
    // one position per codebook: the projected hidden state, plus the code's
    // embedding or the mask's
    var cur = ggml::add(ctx, ggml::mul_mat(ctx, g.proj_in_w, cg.inp_raw), g.proj_in_b);
    cur = ggml::reshape_2d(ctx, cur, n_embd, n_cb);
    var tok = ggml::get_rows(ctx, ggml::reshape_2d(ctx, g.embd_w, n_embd, n_vocab * n_cb), cg.inp_codes);
    tok = ggml::mul(ctx, tok, cg.inp_mask);
    let msk = ggml::mul(ctx, ggml::repeat(ctx, g.mask_embd, cur), ggml::scale_bias(ctx, cg.inp_mask, -1.0, 1.0));
    cur = ggml::add(ctx, cur, ggml::add(ctx, tok, msk));
    // bidirectional: no mask, no state
    let inp_pos = ggml::cast(ctx, ggml::arange(ctx, 0.0, n_cb, 1.0), ggml::TYPE_I32);
    for ly in g.layers {
        let x = gen_layer_pre(gg, cur, ly, g.eps);
        let attn, _, _ = gen_lfm_attn(gg, x, ly, g.n_head, g.n_head_kv, g.eps, g.rope_theta, inp_pos,
                                      ggml::NONE, ggml::NONE, ggml::NONE);
        cur = gen_layer_post(gg, cur, attn, ly, g.eps);
    }
    cur = gen_norm(gg, cur, g.norm_w, g.eps);
    cur = gen_norm(gg, cur, g.head_norm_w, g.eps);     // per codebook
    var logits = ggml::mul_mat(ctx, g.embd_w, ggml::reshape_3d(ctx, cur, n_embd, 1, n_cb));
    logits = ggml::reshape_2d(ctx, logits, n_vocab, n_cb);
    ggml::set_name(logits, "out_feats");
    ggml::set_output(logits);
    ggml::build_forward_expand(gg.gf, logits);
    cg.logits = logits;
    return cg;
}

// The inputs and outputs of a GEN_WAV graph.
struct WavGraph {
    inp_codes: ggml::Tensor,
    inp_pos: ggml::Tensor,
    kq_mask: ggml::Tensor,
    feats: ggml::Tensor,
    st_in: ggml::Tensor[..32],    // in the order of the slots
    st_out: ggml::Tensor[..32],
}

// build_gen_wav: a window of n_frames frames of codes into polar STFT
// frames, [2 * n_bins, n_frames * WAV_FRAME_STACK].
fn build_gen_wav(gg: GG&, g: GenAudio&, n_frames: i64) -> WavGraph {
    let ctx = gg.ctx;
    let n_cb = gen_n_cb(g);
    let n_fs = WAV_FRAME_STACK;
    let n_pos = n_fs * n_frames;
    let prefix = WAV_SWA - 1;
    var wg = WavGraph { inp_codes: ggml::new_tensor_1d(ctx, ggml::TYPE_I32, n_cb * n_frames), inp_pos: ggml::NONE, kq_mask: ggml::NONE,
                        feats: ggml::NONE, st_in: [], st_out: [] };
    ggml::set_name(wg.inp_codes, "inp_codes");
    ggml::set_input(wg.inp_codes);
    for s in g.slots {
        let t = ggml::new_tensor_2d(ctx, ggml::TYPE_F32, ggml::ne(s, 0), ggml::ne(s, 1));
        ggml::set_input(t);
        wg.st_in.push(t);
    }
    // FSQ decode: every codebook shares the level table, one projection over a frame's code vectors
    var q = ggml::get_rows(ctx, g.quant_cb_w, wg.inp_codes);
    q = ggml::reshape_2d(ctx, q, ggml::ne(q, 0) * n_cb, n_frames);
    var cur = ggml::add(ctx, ggml::mul_mat(ctx, g.quant_out_w, q), g.quant_out_b);
    cur = ggml::add(ctx, ggml::mul_mat(ctx, g.tfm_in_w, cur), g.tfm_in_b);
    let n_embd_dec = ggml::ne(cur, 0);
    // nearest-exact upsampling: every frame becomes n_fs decoder positions
    cur = ggml::repeat_4d(ctx, ggml::reshape_3d(ctx, cur, n_embd_dec, 1, n_frames), n_embd_dec, n_fs, n_frames, 1);
    cur = ggml::reshape_2d(ctx, cur, n_embd_dec, n_pos);
    wg.inp_pos = ggml::new_tensor_1d(ctx, ggml::TYPE_I32, n_pos);
    ggml::set_name(wg.inp_pos, "positions");
    ggml::set_input(wg.inp_pos);
    wg.st_out.push(ggml::scale_bias(ctx, wg.st_in[0], 1.0, n_pos));
    // a sliding-window causal mask over [cached window | this chunk]
    wg.kq_mask = ggml::new_tensor_2d(ctx, ggml::TYPE_F32, prefix + n_pos, n_pos);
    ggml::set_input(wg.kq_mask);
    var si = 1;
    for ly in g.wav_layers {
        let x = gen_layer_pre(gg, cur, ly, WAV_EPS);
        var op_out = ggml::NONE;
        if ly.conv_dw_w.p != 0 {
            let o, st = gen_lfm_conv(gg, x, ly, wg.st_in[si]);
            wg.st_out.push(st);
            op_out = o;
            si += 1;
        } else {
            let o, k, v = gen_lfm_attn(gg, x, ly, g.wav_n_head, g.wav_n_head_kv, WAV_EPS, WAV_ROPE_THETA, wg.inp_pos, wg.kq_mask,
                                       wg.st_in[si], wg.st_in[si + 1]);
            // this chunk's tail of the window, kept for the next call
            wg.st_out.push(ggml::cont(ctx, ggml::view_2d(ctx, k, ggml::ne(k, 0), prefix, ggml::nb(k, 1), n_pos * ggml::nb(k, 1))));
            wg.st_out.push(ggml::cont(ctx, ggml::view_2d(ctx, v, ggml::ne(v, 0), prefix, ggml::nb(v, 1), n_pos * ggml::nb(v, 1))));
            op_out = o;
            si += 2;
        }
        cur = gen_layer_post(gg, cur, op_out, ly, WAV_EPS);
    }
    cur = gen_norm(gg, cur, g.tfm_norm_w, WAV_EPS);
    cur = ggml::add(ctx, ggml::mul_mat(ctx, g.tfm_out_w, cur), g.tfm_out_b);
    for s in wg.st_out {
        ggml::set_output(s);
        ggml::build_forward_expand(gg.gf, s);
    }
    ggml::set_name(cur, "out_feats");
    ggml::set_output(cur);
    ggml::build_forward_expand(gg.gf, cur);
    wg.feats = cur;
    return wg;
}

//
// running them (mtmd_subcontext::encode, mtmd_gen_audio_process)
//

fn gen_graph_new() -> GG {
    let gctx = ggml::init(GEN_MAX_NODES * ggml::tensor_overhead() + ggml::graph_overhead_custom(GEN_MAX_NODES, false), true);
    return GG { ctx: gctx, gf: ggml::new_graph_custom(gctx, GEN_MAX_NODES, false) };
}

fn gen_alloc(g: GenAudio&, gg: GG&) {
    if g.sched.p != 0 {
        ggml::sched_reset(g.sched);
        guard ggml::sched_alloc_graph(g.sched, gg.gf) else { abort("mtmd: failed to allocate compute graph"); }
    } else {
        guard ggml::gallocr_alloc_graph(g.galloc, gg.gf) else { abort("mtmd: failed to allocate compute graph"); }
    }
}

fn gen_compute(g: GenAudio&, gg: GG&) {
    ggml::backend_cpu_set_n_threads(g.backend, g.n_threads);
    let status = if g.sched.p != 0 { ggml::sched_graph_compute(g.sched, gg.gf) } else { ggml::backend_graph_compute(g.backend, gg.gf) };
    guard status == 0 else { abort("mtmd: ggml_backend_sched_graph_compute failed"); }
}

// GEN_CODE: codes (-1 for a masked codebook) and the hidden state h_state
// into the logits of each codebook (n_vocab each, into logits, unless every
// code is known) and the feedback embedding (into embd).
fn gen_code(g: GenAudio&, h_state: const f32[:], codes: const i32[:], logits: f32[>..]&, embd: f32[>..]&) {
    let n_cb = gen_n_cb(g);
    let n_vocab = gen_n_vocab(g);
    guard codes.len == n_cb else { abort("gen_code: one code per codebook"); }
    var all_known = true;
    for c in codes { if c < 0 { all_known = false; } }
    var gg = gen_graph_new();
    let cg = build_gen_code(gg, g, all_known);
    ggml::build_forward_expand(gg.gf, cg.fb);
    gen_alloc(g, gg);
    // rows of the merged per-codebook tables; a masked codebook takes row 0, the mask drops it
    var rows: i32[>..] = [];
    var mask: f32[>..] = [];
    for c, i in codes {
        guard c < n_vocab else { abort(str("encode: code out of range (", c, ", vocab ", n_vocab, ")")); }
        rows.push((if c < 0 { 0 } else { c }) + (i * n_vocab) as i32);
        mask.push(if c < 0 { 0.0 } else { 1.0 });
    }
    if cg.inp_raw.p != 0 { ggml::backend_set_f32(cg.inp_raw, h_state); }
    ggml::backend_set_i32(cg.inp_codes, rows);
    if cg.inp_mask.p != 0 { ggml::backend_set_f32(cg.inp_mask, mask); }
    gen_compute(g, gg);
    logits.clear();
    if cg.logits.p != 0 {
        logits.resize(ggml::nelements(cg.logits), 0.0);
        ggml::backend_get_f32(cg.logits, logits, 0);
    }
    embd.clear();
    embd.resize(ggml::nelements(cg.fb), 0.0);
    ggml::backend_get_f32(cg.fb, embd, 0);
    ggml::free(gg.ctx);
}

// GEN_WAV: the codes of whole frames through the decoder, its STFT frames
// through the ISTFT, the samples appended to pcm (mtmd_gen_wav_lfm3a). No
// codes: the ISTFT's tail, the padding past the last frame dropped, and the
// state reset.
fn gen_wav(g: GenAudio&, codes: const i32[:], pcm: f32[>..]&) {
    let n_bins = GEN_N_FFT / 2 + 1;
    if codes.len == 0 {
        let n_trim = (GEN_N_FFT - GEN_HOP) / 2;
        let first = pcm.len;
        istft_flush(gen_istft, pcm);
        pcm.resize(pcm.len - min(pcm.len - first, n_trim), 0.0);
        gen_state_reset(g);
        return;
    }
    let n_cb = gen_n_cb(g);
    guard codes.len % n_cb == 0 else { abort("gen_wav: whole frames of codes"); }
    let n_codes = ggml::ne(g.quant_cb_w, 1);
    for c in codes {
        guard c >= 0 && c < n_codes else { abort(str("encode: code out of range (", c, ", codebook size ", n_codes, ")")); }
    }
    let n_frames = codes.len / n_cb;
    var gg = gen_graph_new();
    let wg = build_gen_wav(gg, g, n_frames);
    gen_alloc(g, gg);
    ggml::backend_set_i32(wg.inp_codes, codes);
    for s, i in g.slots { ggml::backend_tensor_copy(s, wg.st_in[i]); }
    // the "pos" slot leads the state
    var base_f: f32[..1] = [0.0];
    ggml::backend_get_f32(g.slots[0], base_f[..], 0);
    let base = base_f[0] as i64;
    let n_pos = ggml::ne(wg.inp_pos, 0);
    var positions: i32[>..] = [];
    for i in n_pos { positions.push((base + i) as i32); }
    ggml::backend_set_i32(wg.inp_pos, positions);
    // key j holds position base - prefix + j
    let window = WAV_SWA;
    let prefix = window - 1;
    let n_kv = prefix + n_pos;
    var mask: f32[>..] = [];
    mask.resize(n_kv * n_pos, -1.0 / 0.0);
    for qi in n_pos {
        for j in max(0, qi + prefix - window + 1)..qi + prefix + 1 {
            if base - prefix + j >= 0 { mask[qi * n_kv + j] = 0.0; }
        }
    }
    ggml::backend_set_f32(wg.kq_mask, mask);
    gen_compute(g, gg);
    var feats: f32[>..] = [];
    feats.resize(ggml::nelements(wg.feats), 0.0);
    ggml::backend_get_f32(wg.feats, feats, 0);
    for s, i in wg.st_out { ggml::backend_tensor_copy(s, g.slots[i]); }
    ggml::free(gg.ctx);
    // [2 * n_bins, n_stft_frames]: the log magnitude, then the phase
    guard feats.len % (2 * n_bins) == 0 else { abort("gen_wav: the decoder's frames"); }
    let n_stft = feats.len / (2 * n_bins);
    var spec: f32[>..] = [];
    spec.resize(2 * n_bins, 0.0);
    for f in n_stft {
        let fr = f * 2 * n_bins;
        for j in n_bins {
            let mag = exp(feats[fr + j]);
            spec[2 * j] = mag * cos(feats[fr + n_bins + j]);
            spec[2 * j + 1] = mag * sin(feats[fr + n_bins + j]);
        }
        istft_process_frame(gen_istft, spec, pcm);
    }
}
