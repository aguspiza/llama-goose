// Qwen3-TTS: the talker (a qwen3tts text model) samples each frame's first
// code, the mmproj's code predictor the other 15 on the device, and code2wav
// turns the codes into 24 kHz samples, a window of 72 frames at a time with
// its state carried across windows.
//
// port-of: tools/mtmd/models/qwen3tts-gen.cpp (the code predictor and code2wav: not the reference encoder)
// port-of: tools/mtmd/mtmd-helper-gen.cpp (qwen3tts_gen_audio_pipeline, a speaker reference's embedding: not its reference codes)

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
import .gen_audio;
import .clip;
import .helper_gen;
namespace mtmd;

// mtmd_model's hyperparameters for qwen3tts_gen, fixed there
let Q3_ROPE_THETA: f32 = 1000000.0;
let Q3_WAV_N_LAYER = 8;
let Q3_WAV_N_HEAD = 16;
let Q3_WAV_N_HEAD_KV = 16;
let Q3_WAV_EPS: f32 = 1e-5;
let Q3_WAV_ROPE_THETA: f32 = 10000.0;
let Q3_WAV_SWA = 72;             // frames per window, the attention's window
let Q3_WAV_N_UP = 2;
let Q3_WAV_N_DAC = 4;
let Q3_WAV_N_RES = 3;
let Q3_SAMPLE_RATE = 24000;
let Q3_MAX_NODES = 8192;

// One block of the code predictor or of code2wav's transformer.
struct Q3Layer {
    q_w: ggml::Tensor = ggml::NONE, k_w: ggml::Tensor = ggml::NONE, v_w: ggml::Tensor = ggml::NONE, o_w: ggml::Tensor = ggml::NONE,
    q_norm: ggml::Tensor = ggml::NONE, k_norm: ggml::Tensor = ggml::NONE,
    ln_1_w: ggml::Tensor = ggml::NONE, ln_2_w: ggml::Tensor = ggml::NONE,
    ls_1_w: ggml::Tensor = ggml::NONE, ls_2_w: ggml::Tensor = ggml::NONE,
    ff_gate_w: ggml::Tensor = ggml::NONE, ff_up_w: ggml::Tensor = ggml::NONE, ff_down_w: ggml::Tensor = ggml::NONE,
}

// An upsample block: a transposed convolution and a ConvNeXt block.
struct Q3Up {
    conv_w: ggml::Tensor = ggml::NONE, conv_b: ggml::Tensor = ggml::NONE,
    dwconv_w: ggml::Tensor = ggml::NONE, dwconv_b: ggml::Tensor = ggml::NONE,
    norm_w: ggml::Tensor = ggml::NONE, norm_b: ggml::Tensor = ggml::NONE,
    pw1_w: ggml::Tensor = ggml::NONE, pw1_b: ggml::Tensor = ggml::NONE,
    pw2_w: ggml::Tensor = ggml::NONE, pw2_b: ggml::Tensor = ggml::NONE,
    gamma: ggml::Tensor = ggml::NONE,
}

// A residual unit of a DAC block: SnakeBeta, a dilated convolution, SnakeBeta, a 1x1 one.
struct Q3Res {
    act1_alpha: ggml::Tensor = ggml::NONE, act1_beta: ggml::Tensor = ggml::NONE,
    conv1_w: ggml::Tensor = ggml::NONE, conv1_b: ggml::Tensor = ggml::NONE,
    act2_alpha: ggml::Tensor = ggml::NONE, act2_beta: ggml::Tensor = ggml::NONE,
    conv2_w: ggml::Tensor = ggml::NONE, conv2_b: ggml::Tensor = ggml::NONE,
}

// A DAC block: SnakeBeta, a transposed convolution, the residual units.
struct Q3Dac {
    snake_alpha: ggml::Tensor = ggml::NONE, snake_beta: ggml::Tensor = ggml::NONE,
    conv_w: ggml::Tensor = ggml::NONE, conv_b: ggml::Tensor = ggml::NONE,
}

// The gen subcontext of a qwen3tts_gen mmproj, and its gen state (the RNG of
// the draws, code2wav's state slots on the host).
root struct Q3 {
    meta: gguf::Ctx = gguf::Ctx { p: 0 },
    ctx_meta: ggml::Ctx = ggml::Ctx { p: 0 },
    ctx: ggml::Ctx = ggml::Ctx { p: 0 },
    buf: ggml::Buffer = ggml::Buffer { p: 0 },
    backend: ggml::Backend = ggml::Backend { p: 0 },
    gpu_backend: ggml::Backend = ggml::Backend { p: 0 },
    sched: ggml::Sched = ggml::Sched { p: 0 },
    galloc: ggml::Gallocr = ggml::Gallocr { p: 0 },
    n_threads: i32 = 0,
    flash_attn: bool = true,
    // the code predictor
    n_embd: i64 = 0,
    n_head: i64 = 0,
    n_head_kv: i64 = 0,
    eps: f32 = 0.0,
    proj_in_w: ggml::Tensor = ggml::NONE, proj_in_b: ggml::Tensor = ggml::NONE,
    embd_w: ggml::Tensor = ggml::NONE,       // [n_embd_talker, vocab, n_acoustic]
    head_w: ggml::Tensor = ggml::NONE,       // [n_embd, vocab, n_acoustic]
    out_embd_w: ggml::Tensor = ggml::NONE,   // [n_embd_talker, vocab0]: code 0's
    norm_w: ggml::Tensor = ggml::NONE,
    layers: Q3Layer[>..],
    // code2wav
    quant_first_cb: ggml::Tensor = ggml::NONE, quant_first_out: ggml::Tensor = ggml::NONE,
    quant_rest_cb: ggml::Tensor = ggml::NONE, quant_rest_out: ggml::Tensor = ggml::NONE,
    pre_conv_w: ggml::Tensor = ggml::NONE, pre_conv_b: ggml::Tensor = ggml::NONE,
    tfm_in_w: ggml::Tensor = ggml::NONE, tfm_in_b: ggml::Tensor = ggml::NONE,
    tfm_out_w: ggml::Tensor = ggml::NONE, tfm_out_b: ggml::Tensor = ggml::NONE,
    tfm_norm_w: ggml::Tensor = ggml::NONE,
    wav_layers: Q3Layer[>..],
    up: Q3Up[>..],
    dac_entry_w: ggml::Tensor = ggml::NONE, dac_entry_b: ggml::Tensor = ggml::NONE,
    dac: Q3Dac[>..],
    res: Q3Res[>..],                          // dac block i's unit r at i * Q3_WAV_N_RES + r
    post_alpha: ggml::Tensor = ggml::NONE, post_beta: ggml::Tensor = ggml::NONE,
    post_conv_w: ggml::Tensor = ggml::NONE, post_conv_b: ggml::Tensor = ggml::NONE,
    // the gen state: the draws' RNG, code2wav's slots (each ne0 x ne1, at st_at[i] in st)
    rng: sampler::Mt19937 = sampler::Mt19937 { .. },
    st_ne0: i64[>..],
    st_ne1: i64[>..],
    st_at: i64[>..],
    st: f32[>..],
}

var q3 = Q3 { .. };

fn q3_tensor(name: const u8[:], required: bool = true) -> ggml::Tensor {
    let t = ggml::get_tensor(q3.ctx_meta, name);
    if t.p == 0 {
        if required { abort(str("load_tensors: unable to find tensor ", name)); }
        return ggml::NONE;
    }
    let d = ggml::dup_tensor(q3.ctx, t);
    ggml::set_name(d, name);
    return d;
}

fn q3_key_u32(key: const u8[:]) -> i64 {
    let id = gguf::find_key(q3.meta, key);
    guard id >= 0 else { abort(str("mmproj: key not found: ", key)); }
    return gguf::get_val_u32(q3.meta, id);
}

// Whether the mmproj's generator is Qwen3-TTS's.
fn is_qwen3tts(path: const u8[:]) -> bool {
    let meta = gguf::init_from_file(path);
    guard meta.p != 0 else { abort(str("failed to load the mmproj ", path)); }
    var proj: u8[>..] = [];
    let pid = gguf::find_key(meta, "clip.gen.audio.projector_type");
    if pid >= 0 { gguf::get_val_str(meta, pid, proj); }
    gguf::free(meta);
    return proj == "qwen3tts_gen";
}

// Loads the gen part of a qwen3tts mmproj (mtmd_model_load of GEN_AUDIO):
// the code predictor, code2wav; the weights on the GPU with use_gpu.
fn q3_load(path: const u8[:], n_threads: i32, use_gpu: bool, flash_attn: bool) {
    q3.ctx_meta = ggml::Ctx { p: 0 };
    q3.meta = gguf::init_with_tensors(path, true, q3.ctx_meta);
    guard q3.meta.p != 0 else { abort(str("failed to load the mmproj ", path)); }
    q3.n_embd = q3_key_u32("clip.gen.audio.embedding_length");
    q3.n_head = q3_key_u32("clip.gen.audio.attention.head_count");
    q3.n_head_kv = q3_key_u32("clip.gen.audio.attention.head_count_kv");
    let n_layer = q3_key_u32("clip.gen.audio.block_count");
    let eid = gguf::find_key(q3.meta, "clip.gen.audio.attention.layer_norm_epsilon");
    guard eid >= 0 else { abort("mmproj: key not found: clip.gen.audio.attention.layer_norm_epsilon"); }
    q3.eps = gguf::get_val_f32(q3.meta, eid);
    q3.ctx = ggml::init((gguf::get_n_tensors(q3.meta) + 1) * ggml::tensor_overhead(), true);
    fn lt(prefix: const u8[:], il: i64, name: const u8[:], required: bool = true) -> ggml::Tensor {
        return q3_tensor(str(prefix, ".blk.", il, ".", name, ".weight"), required);
    }
    q3.layers.clear();
    for il in n_layer {
        let p = "a.gen.code";
        q3.layers.push(Q3Layer { q_w: lt(p, il, "attn_q"), k_w: lt(p, il, "attn_k"), v_w: lt(p, il, "attn_v"), o_w: lt(p, il, "attn_out"),
                                 q_norm: lt(p, il, "attn_q_norm", false), k_norm: lt(p, il, "attn_k_norm", false),
                                 ln_1_w: lt(p, il, "ln1"), ln_2_w: lt(p, il, "ln2"),
                                 ff_gate_w: lt(p, il, "ffn_gate"), ff_up_w: lt(p, il, "ffn_up"), ff_down_w: lt(p, il, "ffn_down") });
    }
    q3.proj_in_w = q3_tensor("a.gen.code.proj_in.weight", false);
    q3.proj_in_b = q3_tensor("a.gen.code.proj_in.bias", false);
    q3.embd_w = q3_tensor("a.gen.code.embd.weight");
    q3.head_w = q3_tensor("a.gen.code.head.weight");
    q3.out_embd_w = q3_tensor("a.gen.code.out_embd.weight");
    q3.norm_w = q3_tensor("a.gen.code.output_norm.weight");
    // code2wav (load_code2wav with its projections)
    q3.quant_first_cb = q3_tensor("a.gen.wav.quant.first.codebook.weight");
    q3.quant_first_out = q3_tensor("a.gen.wav.quant.first.out_proj.weight");
    q3.quant_rest_cb = q3_tensor("a.gen.wav.quant.rest.codebook.weight");
    q3.quant_rest_out = q3_tensor("a.gen.wav.quant.rest.out_proj.weight");
    q3.pre_conv_w = q3_tensor("a.gen.wav.pre_conv.weight");
    q3.pre_conv_b = q3_tensor("a.gen.wav.pre_conv.bias");
    q3.tfm_in_w = q3_tensor("a.gen.wav.tfm.in_proj.weight");
    q3.tfm_in_b = q3_tensor("a.gen.wav.tfm.in_proj.bias");
    q3.tfm_out_w = q3_tensor("a.gen.wav.tfm.out_proj.weight");
    q3.tfm_out_b = q3_tensor("a.gen.wav.tfm.out_proj.bias");
    q3.tfm_norm_w = q3_tensor("a.gen.wav.tfm.output_norm.weight");
    q3.wav_layers.clear();
    for il in Q3_WAV_N_LAYER {
        let p = "a.gen.wav.tfm";
        q3.wav_layers.push(Q3Layer { q_w: lt(p, il, "attn_q"), k_w: lt(p, il, "attn_k"), v_w: lt(p, il, "attn_v"), o_w: lt(p, il, "attn_out"),
                                     ln_1_w: lt(p, il, "ln1"), ln_2_w: lt(p, il, "ln2"), ls_1_w: lt(p, il, "ls1"), ls_2_w: lt(p, il, "ls2"),
                                     ff_gate_w: lt(p, il, "ffn_gate"), ff_up_w: lt(p, il, "ffn_up"), ff_down_w: lt(p, il, "ffn_down") });
    }
    q3.up.clear();
    for il in Q3_WAV_N_UP {
        fn ut(name: const u8[:]) -> ggml::Tensor { q3_tensor(str("a.gen.wav.up.blk.", il, ".", name)) }
        q3.up.push(Q3Up { conv_w: ut("conv.weight"), conv_b: ut("conv.bias"), dwconv_w: ut("dwconv.weight"), dwconv_b: ut("dwconv.bias"),
                          norm_w: ut("norm.weight"), norm_b: ut("norm.bias"), pw1_w: ut("pw1.weight"), pw1_b: ut("pw1.bias"),
                          pw2_w: ut("pw2.weight"), pw2_b: ut("pw2.bias"), gamma: ut("gamma") });
    }
    q3.dac_entry_w = q3_tensor("a.gen.wav.dac.entry.weight");
    q3.dac_entry_b = q3_tensor("a.gen.wav.dac.entry.bias");
    q3.dac.clear();
    q3.res.clear();
    for il in Q3_WAV_N_DAC {
        fn dt(name: const u8[:]) -> ggml::Tensor { q3_tensor(str("a.gen.wav.dac.blk.", il, ".", name)) }
        q3.dac.push(Q3Dac { snake_alpha: dt("snake.alpha"), snake_beta: dt("snake.beta"), conv_w: dt("conv.weight"), conv_b: dt("conv.bias") });
        for ir in Q3_WAV_N_RES {
            fn rt(name: const u8[:]) -> ggml::Tensor { q3_tensor(str("a.gen.wav.dac.blk.", il, ".res.", ir, ".", name)) }
            q3.res.push(Q3Res { act1_alpha: rt("act1.alpha"), act1_beta: rt("act1.beta"), conv1_w: rt("conv1.weight"), conv1_b: rt("conv1.bias"),
                                act2_alpha: rt("act2.alpha"), act2_beta: rt("act2.beta"), conv2_w: rt("conv2.weight"), conv2_b: rt("conv2.bias") });
        }
    }
    q3.post_alpha = q3_tensor("a.gen.wav.dac.post_snake.alpha");
    q3.post_beta = q3_tensor("a.gen.wav.dac.post_snake.beta");
    q3.post_conv_w = q3_tensor("a.gen.wav.dac.post_conv.weight");
    q3.post_conv_b = q3_tensor("a.gen.wav.dac.post_conv.bias");

    q3.backend = ggml::backend_cpu_init();
    let dev = if use_gpu { gpu_device() } else { -1 };
    if dev >= 0 {
        let d = ggml::dev_get(dev);
        q3.gpu_backend = ggml::dev_init(d, 0);
        q3.buf = ggml::backend_alloc_ctx_tensors_from_buft(q3.ctx, ggml::dev_buffer_type(d));
        q3.sched = llama::sched_new(q3.gpu_backend, q3.backend, ggml::dev_buffer_type(d),
                                    ggml::backend_get_default_buffer_type(q3.backend), Q3_MAX_NODES);
    } else {
        q3.buf = ggml::backend_alloc_ctx_tensors(q3.ctx, q3.backend);
        q3.galloc = ggml::gallocr_new(q3.backend);
    }
    ggml::backend_buffer_set_usage(q3.buf, 1);
    guard gguf::load_tensor_data(q3.meta, q3.ctx, path) else { abort(str("failed to read the tensors of ", path)); }
    q3.n_threads = n_threads;
    q3.flash_attn = flash_attn;
    q3_state_slots();
}

// Frees what q3_load made (mtmd_free).
fn q3_free() {
    if q3.sched.p != 0 { ggml::sched_free(q3.sched); }
    if q3.galloc.p != 0 { ggml::gallocr_free(q3.galloc); }
    if q3.buf.p != 0 { ggml::backend_buffer_free(q3.buf); }
    if q3.gpu_backend.p != 0 { ggml::backend_free(q3.gpu_backend); }
    if q3.backend.p != 0 { ggml::backend_free(q3.backend); }
    if q3.ctx.p != 0 { ggml::free(q3.ctx); }
    if q3.ctx_meta.p != 0 { ggml::free(q3.ctx_meta); }
    if q3.meta.p != 0 { gguf::free(q3.meta); }
    q3.sched = ggml::Sched { p: 0 };
    q3.galloc = ggml::Gallocr { p: 0 };
    q3.buf = ggml::Buffer { p: 0 };
    q3.gpu_backend = ggml::Backend { p: 0 };
    q3.backend = ggml::Backend { p: 0 };
    q3.ctx = ggml::Ctx { p: 0 };
    q3.ctx_meta = ggml::Ctx { p: 0 };
    q3.meta = gguf::Ctx { p: 0 };
    q3.layers.clear();
    q3.wav_layers.clear();
    q3.up.clear();
    q3.dac.clear();
    q3.res.clear();
}

// code2wav's state slots (list_c2w_state_slots), in their order: the RoPE
// position, each layer's keys and values of the last W - 1 frames, each
// stateful convolution's left context or overlap tail.
fn q3_state_slots() {
    q3.st_ne0.clear();
    q3.st_ne1.clear();
    fn slot(ne0: i64, ne1: i64) {
        q3.st_ne0.push(ne0);
        q3.st_ne1.push(ne1);
    }
    slot(1, 1);
    let d_head = ggml::ne(q3.wav_layers[0].q_w, 1) / Q3_WAV_N_HEAD;
    let kv_ch = d_head * Q3_WAV_N_HEAD_KV;
    for _ in Q3_WAV_N_LAYER {
        slot(kv_ch, Q3_WAV_SWA - 1);
        slot(kv_ch, Q3_WAV_SWA - 1);
    }
    slot(ggml::ne(q3.pre_conv_w, 0) - 1, ggml::ne(q3.pre_conv_w, 1));
    for u in q3.up { slot(ggml::ne(u.dwconv_w, 0) - 1, ggml::ne(u.dwconv_w, 2)); }
    slot(ggml::ne(q3.dac_entry_w, 0) - 1, ggml::ne(q3.dac_entry_w, 1));
    for b, il in q3.dac {
        slot(ggml::ne(b.conv_w, 0) / 2, ggml::ne(b.conv_w, 1));
        for ir in Q3_WAV_N_RES {
            let r = q3.res[il * Q3_WAV_N_RES + ir];
            slot((ggml::ne(r.conv1_w, 0) - 1) * Q3_DILATIONS[ir], ggml::ne(r.conv1_w, 1));
        }
    }
    slot(ggml::ne(q3.post_conv_w, 0) - 1, ggml::ne(q3.post_conv_w, 1));
    q3.st_at.clear();
    var at = 0;
    for ne0, i in q3.st_ne0 {
        q3.st_at.push(at);
        at += ne0 * q3.st_ne1[i];
    }
    q3.st.clear();
    q3.st.resize(at, 0.0);
}

let Q3_DILATIONS: i64[3] = [1, 3, 9];

// mtmd_gen_state_init: the draws' RNG seeded, code2wav's state zero.
fn q3_state_init(seed: u32) {
    sampler::mt_seed(q3.rng, seed);
    for i in q3.st.len { q3.st[i] = 0.0; }
}

//
// the graphs (mtmd_graph_qwen3tts_gen)
//

struct Q3G { ctx: ggml::Ctx, gf: ggml::Graph }

fn q3_graph_new() -> Q3G {
    let gctx = ggml::init(Q3_MAX_NODES * ggml::tensor_overhead() + ggml::graph_overhead_custom(Q3_MAX_NODES, false), true);
    return Q3G { ctx: gctx, gf: ggml::new_graph_custom(gctx, Q3_MAX_NODES, false) };
}

fn q3_alloc(gg: Q3G&) {
    if q3.sched.p != 0 {
        ggml::sched_reset(q3.sched);
        guard ggml::sched_alloc_graph(q3.sched, gg.gf) else { abort("mtmd: failed to allocate compute graph"); }
    } else {
        guard ggml::gallocr_alloc_graph(q3.galloc, gg.gf) else { abort("mtmd: failed to allocate compute graph"); }
    }
}

fn q3_compute(gg: Q3G&) {
    ggml::backend_cpu_set_n_threads(q3.backend, q3.n_threads);
    let status = if q3.sched.p != 0 { ggml::sched_graph_compute(q3.sched, gg.gf) } else { ggml::backend_graph_compute(q3.backend, gg.gf) };
    guard status == 0 else { abort("mtmd: ggml_backend_sched_graph_compute failed"); }
}

// mtmd_graph::build_attn: q, k, v [d_head, n_head, n_pos, 1] into the
// output projection; the mask F16 with flash attention.
fn q3_attn(gg: Q3G&, o_w: ggml::Tensor, q_cur: ggml::Tensor, k_cur: ggml::Tensor, v_cur: ggml::Tensor, kq_mask: ggml::Tensor,
           kq_scale: f32) -> ggml::Tensor {
    let ctx = gg.ctx;
    ggml::build_forward_order(gg.gf, q_cur);
    ggml::build_forward_order(gg.gf, k_cur);
    ggml::build_forward_order(gg.gf, v_cur);
    let q = ggml::permute(ctx, q_cur, 0, 2, 1, 3);
    var cur = ggml::NONE;
    if q3.flash_attn {
        let kf = if ggml::tensor_type(k_cur) == ggml::TYPE_F16 { k_cur } else { ggml::cast(ctx, k_cur, ggml::TYPE_F16) };
        let vf = if ggml::tensor_type(v_cur) == ggml::TYPE_F16 { v_cur } else { ggml::cast(ctx, v_cur, ggml::TYPE_F16) };
        let k = ggml::permute(ctx, kf, 0, 2, 1, 3);
        let v = ggml::permute(ctx, vf, 0, 2, 1, 3);
        cur = ggml::flash_attn_ext(ctx, q, k, v, kq_mask, kq_scale, 0.0, 0.0);
        ggml::prec_set_acc(cur, ggml::PREC_F32);
        cur = ggml::reshape_2d(ctx, cur, ggml::ne(cur, 0) * ggml::ne(cur, 1), ggml::ne(cur, 2) * ggml::ne(cur, 3));
    } else {
        let k = ggml::permute(ctx, k_cur, 0, 2, 1, 3);
        let v = ggml::cont(ctx, ggml::permute(ctx, v_cur, 1, 2, 0, 3));
        let kq = ggml::soft_max_ext(ctx, ggml::mul_mat(ctx, k, q), kq_mask, kq_scale, 0.0);
        cur = ggml::permute(ctx, ggml::mul_mat(ctx, v, kq), 0, 2, 1, 3);
        cur = ggml::cont_2d(ctx, cur, ggml::ne(cur, 0) * ggml::ne(cur, 1), ggml::ne(cur, 2) * ggml::ne(cur, 3));
    }
    return ggml::mul_mat(ctx, o_w, cur);
}

//
// the code predictor (code_gen)
//

// A constant i32 with no upload (const_i32): an element of anchor times 0 plus value.
fn q3_const_i32(ctx: ggml::Ctx, anchor: ggml::Tensor, value: f32) -> ggml::Tensor {
    var v = ggml::view_1d(ctx, anchor, 1, 0);
    if ggml::tensor_type(v) != ggml::TYPE_F32 { v = ggml::cast(ctx, v, ggml::TYPE_F32); }
    return ggml::cast(ctx, ggml::scale_bias(ctx, v, 0.0, value), ggml::TYPE_I32);
}

// A new cache with its row row_idx set to value (cache_set): value appended
// as the last row, the rows gathered back into place.
fn q3_cache_set(ctx: ggml::Ctx, cache: ggml::Tensor, row_idx: i64, value: ggml::Tensor) -> ggml::Tensor {
    let n_embd = ggml::ne(cache, 0);
    let n_cache = ggml::ne(cache, 1);
    guard row_idx >= 0 && row_idx < n_cache else { abort("cache_set: row out of range"); }
    let cache_ext = ggml::concat(ctx, cache, ggml::reshape_2d(ctx, value, n_embd, 1), 1);
    var idx = q3_const_i32(ctx, cache, n_cache as f32);
    if row_idx > 0 {
        let prefix = ggml::cast(ctx, ggml::arange(ctx, 0.0, row_idx as f32, 1.0), ggml::TYPE_I32);
        idx = ggml::concat(ctx, prefix, idx, 0);
    }
    if row_idx < n_cache - 1 {
        let suffix = ggml::cast(ctx, ggml::arange(ctx, (row_idx + 1) as f32, n_cache as f32, 1.0), ggml::TYPE_I32);
        idx = ggml::concat(ctx, idx, suffix, 0);
    }
    return ggml::get_rows(ctx, cache_ext, idx);
}

// The causal mask's row of a query at pos, over n_kv_pad keys (causal_mask_row).
fn q3_mask_row(ctx: ggml::Ctx, n_kv_pad: i64, pos: i64) -> ggml::Tensor {
    let ones = ggml::fill(ctx, ggml::new_tensor_2d(ctx, ggml::TYPE_F32, n_kv_pad, n_kv_pad), 1.0);
    let keep = ggml::tri(ctx, ones, ggml::TRI_TYPE_LOWER_DIAG);
    let row = ggml::view_1d(ctx, keep, n_kv_pad, pos * ggml::nb(keep, 1));
    var mask = ggml::reshape_4d(ctx, ggml::log(ctx, row), n_kv_pad, 1, 1, 1);
    if q3.flash_attn { mask = ggml::cast(ctx, mask, ggml::TYPE_F16); }
    return mask;
}

// The talker's width to the predictor's (project_in).
fn q3_project_in(ctx: ggml::Ctx, cur_in: ggml::Tensor) -> ggml::Tensor {
    guard q3.proj_in_w.p != 0 else { return cur_in; }
    var cur = ggml::mul_mat(ctx, q3.proj_in_w, cur_in);
    if q3.proj_in_b.p != 0 { cur = ggml::add(ctx, cur, q3.proj_in_b); }
    return cur;
}

// Top-k, top-p, then a draw where the cumulated probabilities cross
// inp_rand (do_sampling): the code's id, i32 [1].
fn q3_sampling(ctx: ggml::Ctx, logits_in: ggml::Tensor, inp_rand: ggml::Tensor, top_k: i64, top_p: f32) -> ggml::Tensor {
    let logits = ggml::reshape_1d(ctx, logits_in, ggml::nelements(logits_in));
    let n_vocab = ggml::ne(logits, 0);
    fn sort_by(a: ggml::Tensor, idx: ggml::Tensor) -> ggml::Tensor {
        return ggml::reshape_1d(ctx, ggml::get_rows(ctx, ggml::reshape_2d(ctx, a, 1, ggml::ne(a, 0)), idx), ggml::ne(idx, 0));
    }
    var cur = logits;
    var candidates = ggml::NONE;
    if top_k > 0 && top_k < n_vocab {
        let idx = ggml::top_k(ctx, cur, top_k as i32);
        candidates = idx;
        cur = sort_by(cur, idx);
    }
    if top_p < 1.0 {
        let sorted_idx = ggml::argsort(ctx, cur, ggml::SORT_ORDER_DESC);
        let sorted_logits = sort_by(cur, sorted_idx);
        candidates = if candidates.p != 0 { sort_by(candidates, sorted_idx) } else { sorted_idx };
        let cdf = ggml::cumsum(ctx, ggml::soft_max(ctx, sorted_logits));
        // keep_mask[i] = 1 once cdf[i] crosses top_p, the crossing element kept too
        var keep_mask = ggml::step(ctx, ggml::scale_bias(ctx, cdf, -1.0, top_p));
        var idxf = ggml::sum(ctx, keep_mask);
        idxf = ggml::clamp(ctx, idxf, 0.0, (ggml::ne(keep_mask, 0) - 1) as f32);
        let ones = ggml::scale_bias(ctx, idxf, 0.0, 1.0);
        var keep_2d = ggml::reshape_2d(ctx, keep_mask, 1, ggml::ne(keep_mask, 0));
        keep_2d = ggml::set_rows(ctx, keep_2d, ones, ggml::cast(ctx, idxf, ggml::TYPE_I32));
        keep_mask = ggml::reshape_1d(ctx, keep_2d, ggml::ne(keep_mask, 0));
        cur = ggml::add(ctx, sorted_logits, ggml::log(ctx, keep_mask));
    }
    let cumsum = ggml::cumsum(ctx, ggml::soft_max(ctx, cur));
    let cross_mask = ggml::step(ctx, ggml::sub(ctx, cumsum, inp_rand));
    let idxf = ggml::sum(ctx, cross_mask);
    var idx = ggml::cast(ctx, ggml::scale_bias(ctx, idxf, -1.0, ggml::ne(cross_mask, 0) as f32), ggml::TYPE_I32);
    if candidates.p != 0 { idx = ggml::get_rows(ctx, ggml::reshape_2d(ctx, candidates, 1, ggml::ne(candidates, 0)), idx); }
    return idx;
}

// A predictor layer at position pos (layer_forward), its keys and values
// written into the layer's caches at row pos.
fn q3_layer(gg: Q3G&, cur_in: ggml::Tensor, ly: Q3Layer, inp_pos: ggml::Tensor, kq_mask: ggml::Tensor,
            k_cache: ggml::Tensor[>..]&, v_cache: ggml::Tensor[>..]&, il: i64, n_kv_pad: i64, pos: i64) -> ggml::Tensor {
    let ctx = gg.ctx;
    let d_head = ggml::ne(ly.q_w, 1) / q3.n_head;
    let kq_scale: f32 = 1.0 / sqrt(d_head as f32);
    let h = ggml::mul(ctx, ggml::rms_norm(ctx, cur_in, q3.eps), ly.ln_1_w);
    var q = ggml::mul_mat(ctx, ly.q_w, h);
    var k = ggml::mul_mat(ctx, ly.k_w, h);
    let v = ggml::mul_mat(ctx, ly.v_w, h);
    q = ggml::reshape_3d(ctx, q, d_head, q3.n_head, 1);
    k = ggml::reshape_3d(ctx, k, d_head, q3.n_head_kv, 1);
    if ly.q_norm.p != 0 {
        q = ggml::mul(ctx, ggml::rms_norm(ctx, q, q3.eps), ly.q_norm);
        k = ggml::mul(ctx, ggml::rms_norm(ctx, k, q3.eps), ly.k_norm);
    }
    q = ggml::rope_ext(ctx, q, inp_pos, ggml::NONE, d_head as i32, ggml::ROPE_TYPE_NEOX, 0, Q3_ROPE_THETA, 1.0, 0.0, 1.0, 0.0, 0.0);
    k = ggml::rope_ext(ctx, k, inp_pos, ggml::NONE, d_head as i32, ggml::ROPE_TYPE_NEOX, 0, Q3_ROPE_THETA, 1.0, 0.0, 1.0, 0.0, 0.0);
    k_cache[il] = q3_cache_set(ctx, k_cache[il], pos, ggml::reshape_1d(ctx, k, d_head * q3.n_head_kv));
    v_cache[il] = q3_cache_set(ctx, v_cache[il], pos, v);
    let q_cur = ggml::reshape_4d(ctx, q, d_head, q3.n_head, 1, 1);
    let k_cur = ggml::reshape_4d(ctx, k_cache[il], d_head, q3.n_head_kv, n_kv_pad, 1);
    let v_cur = ggml::reshape_4d(ctx, v_cache[il], d_head, q3.n_head_kv, n_kv_pad, 1);
    var cur = ggml::add(ctx, cur_in, q3_attn(gg, ly.o_w, q_cur, k_cur, v_cur, kq_mask, kq_scale));
    let h2 = ggml::mul(ctx, ggml::rms_norm(ctx, cur, q3.eps), ly.ln_2_w);
    let gu = ggml::swiglu_split(ctx, ggml::mul_mat(ctx, ly.ff_gate_w, h2), ggml::mul_mat(ctx, ly.ff_up_w, h2));
    return ggml::add(ctx, cur, ggml::mul_mat(ctx, ly.ff_down_w, gu));
}

// All the layers at pos, over cur.
fn q3_layers(gg: Q3G&, cur_in: ggml::Tensor, k_cache: ggml::Tensor[>..]&, v_cache: ggml::Tensor[>..]&, n_kv_pad: i64, pos: i64) -> ggml::Tensor {
    let kq_mask = q3_mask_row(gg.ctx, n_kv_pad, pos);
    let inp_pos = q3_const_i32(gg.ctx, k_cache[0], pos as f32);
    var cur = cur_in;
    for ly, il in q3.layers { cur = q3_layer(gg, cur, ly, inp_pos, kq_mask, k_cache, v_cache, il, n_kv_pad, pos); }
    return cur;
}

// This position's code from head g's logits (the final norm first).
fn q3_head_sample(gg: Q3G&, cur_in: ggml::Tensor, g: i64, inp_rand: ggml::Tensor, top_k: i64, top_p: f32) -> ggml::Tensor {
    let ctx = gg.ctx;
    let cur = ggml::mul(ctx, ggml::rms_norm(ctx, cur_in, q3.eps), q3.norm_w);
    let hw = q3.head_w;
    let head_g = ggml::view_2d(ctx, hw, ggml::ne(hw, 0), ggml::ne(hw, 1), ggml::nb(hw, 1), g * ggml::nb(hw, 2));
    return q3_sampling(ctx, ggml::mul_mat(ctx, head_g, cur), inp_rand, top_k, top_p);
}

// Row g - 1 of the predictor's codebook tables, as a view.
fn q3_embd_table(ctx: ggml::Ctx, g: i64) -> ggml::Tensor {
    let e = q3.embd_w;
    return ggml::view_2d(ctx, e, ggml::ne(e, 0), ggml::ne(e, 1), ggml::nb(e, 1), (g - 1) * ggml::nb(e, 2));
}

// GEN_CODE: the talker's hidden state and code 0 into the frame's 16 codes
// and the sum of their embeddings (the next frame's input), one uniform
// draw a codebook from the gen state's RNG.
fn q3_gen_code(h_state: const f32[:], code0: i32, top_k: i64, top_p: f32, codes: i32[>..]&, embd: f32[>..]&) {
    let vocab0 = ggml::ne(q3.out_embd_w, 1);
    guard code0 >= 0 && code0 < vocab0 else { abort(str("encode: code0 out of range (", code0, ", vocab ", vocab0, ")")); }
    var gg = q3_graph_new();
    let ctx = gg.ctx;
    let n_mmproj_embd = ggml::ne(q3.out_embd_w, 0);
    let h = ggml::new_tensor_1d(ctx, ggml::TYPE_F32, n_mmproj_embd);
    ggml::set_name(h, "inp_raw");
    ggml::set_input(h);
    let inp_code0 = ggml::new_tensor_1d(ctx, ggml::TYPE_I32, 1);
    ggml::set_name(inp_code0, "inp_code0");
    ggml::set_input(inp_code0);
    let code0_embd = ggml::reshape_1d(ctx, ggml::get_rows(ctx, q3.out_embd_w, inp_code0), n_mmproj_embd);
    let n_acoustic = ggml::ne(q3.head_w, 2);
    let n_codes = n_acoustic + 1;
    let n_kv_pad = n_codes;
    let d_head = ggml::ne(q3.layers[0].q_w, 1) / q3.n_head;
    // zero-filled caches, so that the masked rows hold no garbage
    var k_cache: ggml::Tensor[>..] = [];
    var v_cache: ggml::Tensor[>..] = [];
    for _ in q3.layers.len {
        k_cache.push(ggml::fill(ctx, ggml::new_tensor_2d(ctx, ggml::TYPE_F32, d_head * q3.n_head_kv, n_kv_pad), 0.0));
        v_cache.push(ggml::fill(ctx, ggml::new_tensor_2d(ctx, ggml::TYPE_F32, d_head * q3.n_head_kv, n_kv_pad), 0.0));
    }
    var out_cache = ggml::new_tensor_2d(ctx, ggml::TYPE_I32, 1, n_codes);
    out_cache = q3_cache_set(ctx, out_cache, 0, inp_code0);
    var rands: ggml::Tensor[>..] = [];
    let r0 = ggml::new_tensor_1d(ctx, ggml::TYPE_F32, 1);
    ggml::set_name(r0, "inp_rand_0");
    ggml::set_input(r0);
    rands.push(r0);
    // prefill: position 0 the hidden state, seeding the caches; position 1 code 0, sampled by head 0
    q3_layers(gg, q3_project_in(ctx, h), k_cache, v_cache, n_kv_pad, 0);
    let c1 = q3_layers(gg, q3_project_in(ctx, code0_embd), k_cache, v_cache, n_kv_pad, 1);
    out_cache = q3_cache_set(ctx, out_cache, 1, q3_head_sample(gg, c1, 0, r0, top_k, top_p));
    for g in 1..n_acoustic {
        let r = ggml::new_tensor_1d(ctx, ggml::TYPE_F32, 1);
        ggml::set_name(r, str("inp_rand_", g));
        ggml::set_input(r);
        rands.push(r);
        // step g: the code at row g embedded by table g - 1, sampled by head g into row g + 1
        let code_in = ggml::view_1d(ctx, out_cache, 1, g * ggml::nb(out_cache, 1));
        var cur = ggml::reshape_1d(ctx, ggml::get_rows(ctx, q3_embd_table(ctx, g), code_in), ggml::ne(q3.embd_w, 0));
        cur = q3_project_in(ctx, cur);
        cur = q3_layers(gg, cur, k_cache, v_cache, n_kv_pad, g + 1);
        out_cache = q3_cache_set(ctx, out_cache, g + 1, q3_head_sample(gg, cur, g, r, top_k, top_p));
    }
    let out_codes = ggml::cont(ctx, out_cache);
    var out_embd = code0_embd;
    for g in 1..n_acoustic + 1 {
        let code_g = ggml::view_1d(ctx, out_cache, 1, g * ggml::nb(out_cache, 1));
        let e = ggml::reshape_1d(ctx, ggml::get_rows(ctx, q3_embd_table(ctx, g), code_g), ggml::ne(q3.embd_w, 0));
        out_embd = ggml::add(ctx, out_embd, e);
    }
    out_embd = ggml::reshape_2d(ctx, out_embd, ggml::ne(out_embd, 0), 1);
    ggml::build_forward_expand(gg.gf, out_codes);
    ggml::build_forward_expand(gg.gf, out_embd);
    q3_alloc(gg);
    ggml::backend_set_f32(h, h_state);
    let c0: i32[1] = [code0];
    ggml::backend_set_i32(inp_code0, c0[..]);
    for r in rands {
        let x: f32[1] = [sampler::uniform_f32(q3.rng)];
        ggml::backend_set_f32(r, x[..]);
    }
    q3_compute(gg);
    codes.clear();
    codes.resize(n_codes, 0);
    ggml::backend_get_i32(out_codes, codes, 0);
    embd.clear();
    embd.resize(ggml::nelements(out_embd), 0.0);
    ggml::backend_get_f32(out_embd, embd, 0);
    ggml::free(gg.ctx);
}

//
// code2wav
//

// code2wav's graph state: the slots' inputs, and the outputs to write back.
root struct Q3State { ins: ggml::Tensor[>..], outs: ggml::Tensor[>..], out_slot: i64[>..] }

fn q3_state_out(s: Q3State&, slot: i64, t: ggml::Tensor) {
    s.outs.push(t);
    s.out_slot.push(slot);
}

// A causal convolution of stride 1 (causal_conv1d): the slot's left context
// before x [T, IC] in place of zeros, its new one kept; slot -1 for K == 1.
fn q3_conv1d(gg: Q3G&, s: Q3State&, x: ggml::Tensor, w: ggml::Tensor, b: ggml::Tensor, dilation: i64, slot: i64) -> ggml::Tensor {
    let ctx = gg.ctx;
    let npad = (ggml::ne(w, 0) - 1) * dilation;
    var x_full = x;
    if npad > 0 { x_full = ggml::concat(ctx, s.ins[slot], x, 0); }
    var y = ggml::conv_1d(ctx, w, x_full, 1, 0, dilation as i32);
    y = ggml::reshape_2d(ctx, y, ggml::ne(y, 0), ggml::ne(y, 1));
    if b.p != 0 { y = ggml::add(ctx, y, ggml::reshape_2d(ctx, b, 1, ggml::ne(b, 0))); }
    if npad > 0 {
        q3_state_out(s, slot, ggml::cont(ctx, ggml::view_2d(ctx, x_full, npad, ggml::ne(x_full, 1), ggml::nb(x_full, 1),
                                                           (ggml::ne(x_full, 0) - npad) * ggml::nb(x_full, 0))));
    }
    return y;
}

// The depthwise one (causal_conv1d_dw).
fn q3_conv1d_dw(gg: Q3G&, s: Q3State&, x: ggml::Tensor, w: ggml::Tensor, b: ggml::Tensor, slot: i64) -> ggml::Tensor {
    let ctx = gg.ctx;
    let npad = ggml::ne(w, 0) - 1;
    var x_full = x;
    if npad > 0 { x_full = ggml::concat(ctx, s.ins[slot], x, 0); }
    var y = ggml::conv_1d_dw(ctx, w, x_full, 1, 0, 1);
    y = ggml::reshape_2d(ctx, y, ggml::ne(y, 0), ggml::ne(y, 1));
    if b.p != 0 { y = ggml::add(ctx, y, ggml::reshape_2d(ctx, b, 1, ggml::ne(b, 0))); }
    if npad > 0 {
        q3_state_out(s, slot, ggml::cont(ctx, ggml::view_2d(ctx, x_full, npad, ggml::ne(x_full, 1), ggml::nb(x_full, 1),
                                                           (ggml::ne(x_full, 0) - npad) * ggml::nb(x_full, 0))));
    }
    return y;
}

// A causal transposed convolution (causal_conv_transpose1d): a product and
// col2im's scatter-add, the (kernel - stride) overlap with the slot's tail
// added, the new tail kept; slot -1 when the kernel is the stride.
fn q3_conv_t1d(gg: Q3G&, s: Q3State&, x: ggml::Tensor, w: ggml::Tensor, b: ggml::Tensor, stride: i64, slot: i64) -> ggml::Tensor {
    let ctx = gg.ctx;
    let k = ggml::ne(w, 0);
    let oc = ggml::ne(w, 1);
    let trim = k - stride;
    let emit_len = ggml::ne(x, 0) * stride;
    let w2 = ggml::cont(ctx, ggml::transpose(ctx, ggml::reshape_2d(ctx, w, k * oc, ggml::ne(w, 2))));
    let xt = ggml::cont(ctx, ggml::transpose(ctx, x));
    let y = ggml::col2im_1d(ctx, ggml::mul_mat(ctx, w2, xt), stride as i32, oc as i32, 0);
    var out = y;
    if trim > 0 {
        let head = ggml::add(ctx, ggml::view_2d(ctx, y, trim, ggml::ne(y, 1), ggml::nb(y, 1), 0), s.ins[slot]);
        if emit_len > trim {
            let middle = ggml::view_2d(ctx, y, emit_len - trim, ggml::ne(y, 1), ggml::nb(y, 1), trim * ggml::nb(y, 0));
            out = ggml::concat(ctx, head, middle, 0);
        } else {
            out = head;
        }
        q3_state_out(s, slot, ggml::cont(ctx, ggml::view_2d(ctx, y, trim, ggml::ne(y, 1), ggml::nb(y, 1), emit_len * ggml::nb(y, 0))));
    }
    if b.p != 0 { out = ggml::add(ctx, out, ggml::reshape_2d(ctx, b, 1, ggml::ne(b, 0))); }
    return out;
}

// SnakeBeta (snake): x + sin(alpha * x)^2 * inv_beta, over x [T, C].
fn q3_snake(gg: Q3G&, x: ggml::Tensor, alpha: ggml::Tensor, beta: ggml::Tensor) -> ggml::Tensor {
    let ctx = gg.ctx;
    let a = ggml::reshape_2d(ctx, alpha, 1, ggml::ne(alpha, 0));
    let b = ggml::reshape_2d(ctx, beta, 1, ggml::ne(beta, 0));
    ggml::build_forward_expand(gg.gf, a);
    ggml::build_forward_expand(gg.gf, b);
    var t = ggml::sin(ctx, ggml::mul(ctx, x, a));
    t = ggml::sqr(ctx, t);
    t = ggml::mul(ctx, t, b);
    return ggml::add(ctx, x, t);
}

// A code2wav transformer layer over the window's N frames (tfm_layer_forward):
// the keys and values of the last W - 1 frames before them, the positions
// from the state's counter, a banded causal mask.
fn q3_tfm_layer(gg: Q3G&, s: Q3State&, cur_in: ggml::Tensor, ly: Q3Layer, il: i64) -> ggml::Tensor {
    let ctx = gg.ctx;
    let d_head = ggml::ne(ly.q_w, 1) / Q3_WAV_N_HEAD;
    let kq_scale: f32 = 1.0 / sqrt(d_head as f32);
    let w = Q3_WAV_SWA;
    let n = ggml::ne(cur_in, 1);
    let prefix = w - 1;
    let total_kv = prefix + n;
    let h = ggml::mul(ctx, ggml::rms_norm(ctx, cur_in, Q3_WAV_EPS), ly.ln_1_w);
    var q = ggml::mul_mat(ctx, ly.q_w, h);
    var k = ggml::mul_mat(ctx, ly.k_w, h);
    let v = ggml::mul_mat(ctx, ly.v_w, h);
    q = ggml::reshape_3d(ctx, q, d_head, Q3_WAV_N_HEAD, n);
    k = ggml::reshape_3d(ctx, k, d_head, Q3_WAV_N_HEAD_KV, n);
    let base = ggml::reshape_1d(ctx, s.ins[0], 1);
    let pos = ggml::cast(ctx, ggml::add(ctx, ggml::arange(ctx, 0.0, n as f32, 1.0), base), ggml::TYPE_I32);
    q = ggml::rope_ext(ctx, q, pos, ggml::NONE, d_head as i32, ggml::ROPE_TYPE_NEOX, 0, Q3_WAV_ROPE_THETA, 1.0, 0.0, 1.0, 0.0, 0.0);
    k = ggml::rope_ext(ctx, k, pos, ggml::NONE, d_head as i32, ggml::ROPE_TYPE_NEOX, 0, Q3_WAV_ROPE_THETA, 1.0, 0.0, 1.0, 0.0, 0.0);
    if il == 0 { q3_state_out(s, 0, ggml::scale_bias(ctx, s.ins[0], 1.0, n as f32)); }
    let k_new = ggml::reshape_2d(ctx, k, d_head * Q3_WAV_N_HEAD_KV, n);
    let v_new = ggml::reshape_2d(ctx, v, d_head * Q3_WAV_N_HEAD_KV, n);
    let sk = 1 + 2 * il;
    let k_full = ggml::concat(ctx, s.ins[sk], k_new, 1);
    let v_full = ggml::concat(ctx, s.ins[sk + 1], v_new, 1);
    q3_state_out(s, sk, ggml::cont(ctx, ggml::view_2d(ctx, k_full, ggml::ne(k_full, 0), prefix, ggml::nb(k_full, 1), n * ggml::nb(k_full, 1))));
    q3_state_out(s, sk + 1, ggml::cont(ctx, ggml::view_2d(ctx, v_full, ggml::ne(v_full, 0), prefix, ggml::nb(v_full, 1), n * ggml::nb(v_full, 1))));
    // key j is seen by query i iff 0 <= (prefix + i) - j < W, and on a cold start only real state
    let pos_k = ggml::reshape_2d(ctx, ggml::arange(ctx, 0.0, total_kv as f32, 1.0), total_kv, 1);
    let pos_q = ggml::reshape_2d(ctx, ggml::arange(ctx, prefix as f32, (prefix + n) as f32, 1.0), 1, n);
    let diff = ggml::sub(ctx, ggml::repeat_4d(ctx, pos_q, total_kv, n, 1, 1), pos_k);
    let causal_keep = ggml::step(ctx, ggml::scale_bias(ctx, diff, 1.0, 0.5));
    let in_window = ggml::step(ctx, ggml::scale_bias(ctx, diff, -1.0, w as f32 - 0.5));
    var keep = ggml::mul(ctx, causal_keep, in_window);
    let warm = ggml::step(ctx, ggml::scale_bias(ctx, ggml::add(ctx, pos_k, base), 1.0, 0.5 - prefix as f32));
    keep = ggml::mul(ctx, keep, warm);
    var mask = ggml::reshape_4d(ctx, ggml::log(ctx, keep), total_kv, n, 1, 1);
    if q3.flash_attn { mask = ggml::cast(ctx, mask, ggml::TYPE_F16); }
    let q_cur = ggml::reshape_4d(ctx, q, d_head, Q3_WAV_N_HEAD, n, 1);
    let k_cur = ggml::reshape_4d(ctx, k_full, d_head, Q3_WAV_N_HEAD_KV, total_kv, 1);
    let v_cur = ggml::reshape_4d(ctx, v_full, d_head, Q3_WAV_N_HEAD_KV, total_kv, 1);
    var attn = q3_attn(gg, ly.o_w, q_cur, k_cur, v_cur, mask, kq_scale);
    if ly.ls_1_w.p != 0 { attn = ggml::mul(ctx, attn, ly.ls_1_w); }
    let cur = ggml::add(ctx, cur_in, attn);
    let h2 = ggml::mul(ctx, ggml::rms_norm(ctx, cur, Q3_WAV_EPS), ly.ln_2_w);
    let gu = ggml::swiglu_split(ctx, ggml::mul_mat(ctx, ly.ff_gate_w, h2), ggml::mul_mat(ctx, ly.ff_up_w, h2));
    var down = ggml::mul_mat(ctx, ly.ff_down_w, gu);
    if ly.ls_2_w.p != 0 { down = ggml::mul(ctx, down, ly.ls_2_w); }
    return ggml::add(ctx, cur, down);
}

// A ConvNeXt block (convnext_block): the depthwise convolution, a LayerNorm,
// pw1, GELU, pw2, the layer scale, the residual; x [T, C].
fn q3_convnext(gg: Q3G&, s: Q3State&, x: ggml::Tensor, u: Q3Up, slot: i64) -> ggml::Tensor {
    let ctx = gg.ctx;
    let h = q3_conv1d_dw(gg, s, x, u.dwconv_w, u.dwconv_b, slot);
    var hc = ggml::cont(ctx, ggml::transpose(ctx, h));
    hc = ggml::add(ctx, ggml::mul(ctx, ggml::norm(ctx, hc, 1e-6), u.norm_w), u.norm_b);
    var g = ggml::add(ctx, ggml::mul_mat(ctx, u.pw1_w, hc), u.pw1_b);
    g = ggml::gelu(ctx, g);
    g = ggml::add(ctx, ggml::mul_mat(ctx, u.pw2_w, g), u.pw2_b);
    g = ggml::mul(ctx, g, u.gamma);
    return ggml::add(ctx, x, ggml::cont(ctx, ggml::transpose(ctx, g)));
}

// The window's codes [N, 16] (group after group) into samples (code2wav::decode).
fn q3_decode(gg: Q3G&, s: Q3State&, inp_codes: ggml::Tensor) -> ggml::Tensor {
    let ctx = gg.ctx;
    let t = ggml::ne(inp_codes, 0);
    fn group_ids(g: i64) -> ggml::Tensor { ggml::view_1d(ctx, inp_codes, t, g * ggml::nb(inp_codes, 1)) }
    // 1. the codebooks: code 0's and the others' sums, projected apart, added
    let sem_out = ggml::mul_mat(ctx, q3.quant_first_out, ggml::get_rows(ctx, q3.quant_first_cb, group_ids(0)));
    var acc = ggml::NONE;
    let rc = q3.quant_rest_cb;
    for g in 1..ggml::ne(rc, 2) + 1 {
        let cb_g = ggml::view_2d(ctx, rc, ggml::ne(rc, 0), ggml::ne(rc, 1), ggml::nb(rc, 1), (g - 1) * ggml::nb(rc, 2));
        let e = ggml::get_rows(ctx, cb_g, group_ids(g));
        acc = if acc.p != 0 { ggml::add(ctx, acc, e) } else { e };
    }
    let hidden = ggml::add(ctx, sem_out, ggml::mul_mat(ctx, q3.quant_rest_out, acc));
    // 2. pre_conv, T first
    var x = ggml::cont(ctx, ggml::transpose(ctx, hidden));
    var slot = 1 + 2 * Q3_WAV_N_LAYER;
    x = q3_conv1d(gg, s, x, q3.pre_conv_w, q3.pre_conv_b, 1, slot);
    slot++;
    // 3. the transformer, C first
    var cur = ggml::cont(ctx, ggml::transpose(ctx, x));
    cur = ggml::add(ctx, ggml::mul_mat(ctx, q3.tfm_in_w, cur), q3.tfm_in_b);
    for ly, il in q3.wav_layers { cur = q3_tfm_layer(gg, s, cur, ly, il); }
    cur = ggml::mul(ctx, ggml::rms_norm(ctx, cur, Q3_WAV_EPS), q3.tfm_norm_w);
    cur = ggml::add(ctx, ggml::mul_mat(ctx, q3.tfm_out_w, cur), q3.tfm_out_b);
    // 4. the upsample blocks, T first (kernel == stride: no tail)
    x = ggml::cont(ctx, ggml::transpose(ctx, cur));
    for u in q3.up {
        x = q3_conv_t1d(gg, s, x, u.conv_w, u.conv_b, 2, -1);
        x = q3_convnext(gg, s, x, u, slot);
        slot++;
    }
    // 5. the DAC decoder
    x = q3_conv1d(gg, s, x, q3.dac_entry_w, q3.dac_entry_b, 1, slot);
    slot++;
    for blk, il in q3.dac {
        let stride = ggml::ne(blk.conv_w, 0) / 2;
        x = q3_snake(gg, x, blk.snake_alpha, blk.snake_beta);
        x = q3_conv_t1d(gg, s, x, blk.conv_w, blk.conv_b, stride, slot);
        slot++;
        for ir in Q3_WAV_N_RES {
            let r = q3.res[il * Q3_WAV_N_RES + ir];
            var hh = q3_snake(gg, x, r.act1_alpha, r.act1_beta);
            hh = q3_conv1d(gg, s, hh, r.conv1_w, r.conv1_b, Q3_DILATIONS[ir], slot);
            slot++;
            hh = q3_snake(gg, hh, r.act2_alpha, r.act2_beta);
            hh = q3_conv1d(gg, s, hh, r.conv2_w, r.conv2_b, 1, -1);
            x = ggml::add(ctx, x, hh);
        }
    }
    x = q3_snake(gg, x, q3.post_alpha, q3.post_beta);
    x = q3_conv1d(gg, s, x, q3.post_conv_w, q3.post_conv_b, 1, slot);
    x = ggml::clamp(ctx, x, -1.0, 1.0);
    return ggml::reshape_1d(ctx, x, ggml::ne(x, 0));
}

// GEN_WAV: whole frames of 16 codes (frame after frame), at most a window,
// through code2wav, padded with code 0 to a window; the samples of the
// frames given appended to pcm, the state carried.
fn q3_gen_wav(codes: const i32[:], pcm: f32[>..]&) {
    let n_codes = ggml::ne(q3.head_w, 2) + 1;
    let n_frames_w = Q3_WAV_SWA;
    let n_frames = codes.len / n_codes;
    guard codes.len % n_codes == 0 && n_frames > 0 && n_frames <= n_frames_w else { abort("gen_wav: whole frames, at most a window"); }
    let vocab_first = ggml::ne(q3.quant_first_cb, 1);
    let vocab_rest = ggml::ne(q3.quant_rest_cb, 1);
    for f in n_frames {
        for g in n_codes {
            let c = codes[f * n_codes + g];
            let vocab = if g == 0 { vocab_first } else { vocab_rest };
            guard c >= 0 && c < vocab else { abort(str("encode: code out of range (frame ", f, ", group ", g, ", code ", c, ", vocab ", vocab, ")")); }
        }
    }
    var gg = q3_graph_new();
    let ctx = gg.ctx;
    let inp_codes = ggml::new_tensor_2d(ctx, ggml::TYPE_I32, n_frames_w, n_codes);
    ggml::set_name(inp_codes, "inp_codes");
    ggml::set_input(inp_codes);
    var s = Q3State { ins: [], outs: [], out_slot: [] };
    for ne0, i in q3.st_ne0 {
        let t = ggml::new_tensor_2d(ctx, ggml::TYPE_F32, ne0, q3.st_ne1[i]);
        ggml::set_name(t, str("state_in_", i));
        ggml::set_input(t);
        s.ins.push(t);
    }
    let out_audio = q3_decode(gg, s, inp_codes);
    ggml::build_forward_expand(gg.gf, out_audio);
    for t in s.outs { ggml::build_forward_expand(gg.gf, t); }
    q3_alloc(gg);
    // frame-major to group-major, rear-padded with code 0
    var grouped: i32[>..] = [];
    grouped.resize(n_frames_w * n_codes, 0);
    for f in n_frames { for g in n_codes { grouped[g * n_frames_w + f] = codes[f * n_codes + g]; } }
    ggml::backend_set_i32(inp_codes, grouped);
    for t, i in s.ins {
        let at = q3.st_at[i];
        ggml::backend_set_f32(t, q3.st[at..at + q3.st_ne0[i] * q3.st_ne1[i]]);
    }
    q3_compute(gg);
    var audio: f32[>..] = [];
    audio.resize(ggml::nelements(out_audio), 0.0);
    ggml::backend_get_f32(out_audio, audio, 0);
    for t, i in s.outs {
        let slot = s.out_slot[i];
        let at = q3.st_at[slot];
        var vals: f32[>..] = [];
        vals.resize(q3.st_ne0[slot] * q3.st_ne1[slot], 0.0);
        ggml::backend_get_f32(t, vals, 0);
        for v, j in vals { q3.st[at + j] = v; }
    }
    ggml::free(gg.ctx);
    if n_frames < n_frames_w {
        let hop = audio.len / n_frames_w;
        audio.resize(n_frames * hop, 0.0);
    }
    pcm.append(audio);
}

//
// the pipeline (qwen3tts_gen_audio_pipeline)
//

// --tts-lang's codes, the names of the codec_language tokens (tts_lang_codes)
fn q3_lang_name(lang: const u8[:]) -> const u8[:] {
    let codes = ["zh", "en", "de", "it", "pt", "es", "ja", "ko", "fr", "ru"];
    let names = ["chinese", "english", "german", "italian", "portuguese", "spanish", "japanese", "korean", "french", "russian"];
    for code, i in codes { if code == lang { return names[i]; } }
    return lang;
}

// The generation's state.
var q3_pos: i64 = 0;
var q3_seq: i64 = 0;                     // the sequence spoken on
var q3_prompt: f32[>..] = [];            // the prompt's rows, n_embd each
var q3_n_prompt: i64 = 0;
var q3_prompt_pos: i64 = 0;
var q3_top_k: i64 = 50;
var q3_top_p: f32 = 1.0;
var q3_codes_buf: i32[>..] = [];         // the frames' codes not yet through code2wav
var q3_overlay: f32[>..] = [];           // tts_pad's row, added to each frame's embedding
var q3_pcm: f32[>..] = [];
var q3_h_state: f32[>..] = [];
var q3_codec_0: i32 = 0;
var q3_codec_eos: i32 = 0;
var q3_window_frames = 72;               // hparams.wav_tfm_swa

// A token's row of the text model's embeddings, as floats (llama_model_get_tok_embd).
fn q3_tok_row(m: model::Model&, t: i32, out: f32[>..]&) {
    let e = m.tok_embd;
    let n = ggml::ne(e, 0);
    let ty = ggml::tensor_type(e);
    var row: f32[>..] = [];
    row.resize(n, 0.0);
    if ty == ggml::TYPE_F32 {
        ggml::backend_get_f32(e, row, t * n);
    } else {
        var b: u8[>..] = [];
        b.resize(ggml::row_size(ty, n), 0);
        ggml::backend_get_bytes(e, b, t * ggml::nb(e, 1));
        ggml::to_float(ty, b, row);
    }
    out.append(row);
}

// set_input: the prompt's rows (the role's tokens, the codec's think and
// language rows over tts_pad, the text over codec_pad, its end and the
// codec's start), the draws seeded. False (with llama.cpp's message) if it
// cannot be spoken.
fn q3_set_input(m: model::Model&, text: const u8[:], lang_in: const u8[:], seed: u32, top_k: i64, top_p: f32, seq: i64 = 0,
                spk: const f32[:] = [], ref_text: const u8[:] = "") -> bool {
    q3_codec_0 = find_special_token("<|codec_0|>");
    let codec_bos = find_special_token("<|codec_bos|>");
    q3_codec_eos = find_special_token("<|codec_eos_token|>");
    let codec_pad = find_special_token("<|codec_pad|>");
    let c_think = find_special_token("<|codec_think|>");
    let c_think_b = find_special_token("<|codec_think_bos|>");
    let c_think_e = find_special_token("<|codec_think_eos|>");
    let tts_pad = find_special_token("<tts_pad>");
    let tts_bos = find_special_token("<tts_text_bos>");
    let tts_eos = find_special_token("<tts_text_eod>");
    let specials: i32[10] = [q3_codec_0, codec_bos, q3_codec_eos, codec_pad, c_think, c_think_b, c_think_e, tts_pad, tts_bos, tts_eos];
    for t in specials {
        if t == vocab::TOKEN_NULL {
            write_stderr("mtmd_helper_gen_audio: missing a required special token in vocab\n");
            return false;
        }
    }
    let lang = q3_lang_name(if lang_in.len > 0 { lang_in } else { "english" });
    let c_lang = find_special_token(str("<|codec_language_", lang, "|>"));
    if c_lang == vocab::TOKEN_NULL {
        write_stderr(str("mtmd_helper_gen_audio: unknown language '", lang, "'\n"));
        return false;
    }
    // the chat wrap; its slices [0:3] the role, [3:-5] the utterance
    var ids: i32[>..] = [];
    vocab::tokenize(str("<|im_start|>assistant\n", text, "<|im_end|>\n<|im_start|>assistant\n"), false, true, ids);
    if ids.len < 8 {
        write_stderr("mtmd_helper_gen_audio: tokenization failed\n");
        return false;
    }
    let n_e = m.hp.n_embd as i64;
    // cloning with the reference transcript needs the reference encoder's codes, which this mmproj lacks
    if ref_text.len > 0 {
        write_stderr("mtmd_helper_gen_audio: no reference codes (mmproj without reference encoder, or clip too long), cloning from the speaker embedding only\n");
    }
    q3_prompt.clear();
    var a: f32[>..] = [];
    var b: f32[>..] = [];
    fn push_sum(x: i32, y: i32) {
        a.clear();
        b.clear();
        q3_tok_row(m, x, a);
        q3_tok_row(m, y, b);
        for i in n_e { a[i] += b[i]; }
        q3_prompt.append(a);
    }
    for i in 3 { q3_tok_row(m, ids[i], q3_prompt); }
    push_sum(tts_pad, c_think);
    push_sum(tts_pad, c_think_b);
    push_sum(tts_pad, c_lang);
    push_sum(tts_pad, c_think_e);
    if spk.len > 0 {
        // the speaker's embedding over tts_pad
        a.clear();
        q3_tok_row(m, tts_pad, a);
        for i in n_e { a[i] += spk[i]; }
        q3_prompt.append(a);
    }
    push_sum(tts_bos, codec_pad);
    for i in 3..ids.len - 5 { push_sum(ids[i], codec_pad); }
    push_sum(tts_eos, codec_pad);
    push_sum(tts_pad, codec_bos);
    q3_n_prompt = q3_prompt.len / n_e;
    q3_prompt_pos = 0;
    q3_pos = 0;
    q3_seq = seq;
    q3_top_k = if top_k > 0 { top_k } else { 50 };
    q3_top_p = if top_p > 0.0 { top_p } else { 1.0 };
    q3_state_init(seed);
    q3_codes_buf.clear();
    q3_pcm.clear();
    q3_overlay.clear();
    q3_tok_row(m, tts_pad, q3_overlay);
    return true;
}

// The positions of n rows from pos0, M-RoPE's four sections alike (set_position_mrope_1d).
fn q3_positions(pos0: i64, n: i64, pos: i64[>..]&, planes: i64[>..]&) {
    pos.clear();
    planes.clear();
    for i in n { pos.push(pos0 + i); }
    for _ in 4 { for i in n { planes.push(pos0 + i); } }
}

// step_prompt: at most n_batch of the prompt's rows decoded; the rows left.
fn q3_step_prompt(c: context::Context&, m: model::Model&, n_batch: i64, logits: f32[>..]&) -> i64 {
    guard q3_prompt_pos < q3_n_prompt else { return 0; }
    let n = min(n_batch, q3_n_prompt - q3_prompt_pos);
    let n_e = m.hp.n_embd as i64;
    var pos: i64[>..] = [];
    var planes: i64[>..] = [];
    q3_positions(q3_pos, n, pos, planes);
    context::decode_embd(c, m, q3_prompt[q3_prompt_pos * n_e..(q3_prompt_pos + n) * n_e], pos, q3_seq, logits, c.n_ubatch, true, planes);
    q3_pos += n;
    q3_prompt_pos += n;
    q3_h_state.clear();
    q3_h_state.append(context::embd_out[context::embd_out.len - n_e..]);
    return q3_n_prompt - q3_prompt_pos;
}

// flush_gen_wav: the codes buffered through code2wav.
fn q3_flush() {
    guard q3_codes_buf.len > 0 else { return; }
    q3_gen_wav(q3_codes_buf, q3_pcm);
    q3_codes_buf.clear();
}

// step_gen: the talker's token sampled; false at the end of speech (codec_eos
// or an end of generation). Else the frame's codes, a window of them through
// code2wav, their embedding (with tts_pad's) decoded for the next hidden
// state and logits.
fn q3_step_gen(c: context::Context&, m: model::Model&, sampled: i32, logits: f32[>..]&) -> bool {
    if sampled == q3_codec_eos || vocab::is_eog(sampled) { return false; }
    var codes: i32[>..] = [];
    var fb: f32[>..] = [];
    q3_gen_code(q3_h_state, sampled - q3_codec_0, q3_top_k, q3_top_p, codes, fb);
    q3_codes_buf.append(codes);
    if q3_codes_buf.len / codes.len >= q3_window_frames { q3_flush(); }
    let n_e = m.hp.n_embd as i64;
    for i in n_e { fb[i] += q3_overlay[i]; }
    var pos: i64[>..] = [];
    var planes: i64[>..] = [];
    q3_positions(q3_pos, 1, pos, planes);
    context::decode_embd(c, m, fb[..n_e], pos, q3_seq, logits, c.n_ubatch, true, planes);
    q3_pos += 1;
    q3_h_state.clear();
    q3_h_state.append(context::embd_out[context::embd_out.len - n_e..]);
    return true;
}

// encode_speaker: a speaker clip's bytes decoded at the encoder's rate,
// its mel through the speaker encoder into one embedding; false (with
// llama.cpp's message) if it cannot be.
fn q3_encode_speaker(bytes: const u8[:], out: f32[>..]&) -> bool {
    if !has_audio {
        write_stderr("mtmd_helper_gen_audio: mmproj has no speaker/audio encoder\n");
        return false;
    }
    var samples: f32[>..] = [];
    guard decode_audio(bytes, aclip.audio_sample_rate, samples) else { return false; }
    var mels: f32[>..] = [];
    var lens: i64[>..] = [];
    if !qwen3tts_spk_mels(aclip, samples, mels, lens) {
        write_stderr("Unable to preprocess audio\n");
        return false;
    }
    encode_audio(aclip, mels, lens[0], out);
    return true;
}
