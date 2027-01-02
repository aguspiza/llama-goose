// Pocket TTS (and Phonon, built on it): the backbone (a pockettts text
// model) emits no token; each of its hidden states goes through the mmproj's
// flow net (SimpleMLPAdaLN, lsd_decode from gaussian noise) into a 32-d
// latent and an end-of-speech score, the latent projected back as the next
// input row. The latents, 8 at a time, through mimi's decoder (the depthwise
// upsample, a causal transformer over a window of 250 frames, SEANet's
// decoder) into 24 kHz samples, its state carried across the calls. A voice
// is a table of the backbone's rows (voice.<name>) before the text. Not yet:
// the voice encoder of a speaker file (pockettts-spkenc.cpp).
// port-of: tools/mtmd/models/pockettts-gen.cpp
// port-of: tools/mtmd/models/pockettts-seanet.cpp (the decoder, the transformer, mimi_decode: not the encoder)
// port-of: tools/mtmd/mtmd-helper-gen.cpp (pockettts_gen_audio_pipeline)
import std;
import math;
import ggml from "../ggml";
import ggml.gguf;
import llama from "../llama";
import llama.vocab;
import llama.model;
import llama.context;
import llama.sampler;
import .gen_audio;
import .helper_gen;
import .kokoro;
import .qwen3tts;
import .tinyvoca;
namespace mtmd;

// mtmd_model's hyperparameters for pockettts_gen, fixed there
let PKT_SAMPLE_RATE = 24000;
let PKT_RATIOS: i64[3] = [4, 5, 6];       // SEANet's, the encoder's order
let PKT_N_STAGE = 3;
let PKT_DOWNSAMPLE = 16;
let PKT_TFM_CONTEXT = 250;
let PKT_ROPE_THETA: f32 = 10000.0;
let PKT_N_FRAMES_MAX = 8;                 // latents per GEN_WAV graph
let PKT_WINDOW_FRAMES = 8;                // latents buffered before a GEN_WAV
let PKT_MAX_CHUNK_TOKENS = 50;            // MAX_TOKEN_PER_CHUNK of the reference
let PKT_FRAME_RATE: f64 = 12.5;

// Whether the mmproj generates Pocket TTS's audio.
fn is_pockettts(path: const u8[:]) -> bool {
    let meta = gguf::init_from_file(path);
    guard meta.p != 0 else { return false; }
    var proj: u8[>..] = [];
    let pid = gguf::find_key(meta, "clip.gen.audio.projector_type");
    if pid >= 0 { gguf::get_val_str(meta, pid, proj); }
    gguf::free(meta);
    return proj == "pockettts_gen";
}

// The mmproj's keys the graphs use (load_hparams of pockettts_gen).
var pkt_n_head: i64 = 0;
var pkt_n_layer: i64 = 0;
var pkt_eps: f32 = 0.0;
var pkt_eos_threshold: f32 = -4.0;
var pkt_time_rms_norm = false;
var pkt_variant: u8[>..] = [];
var pkt_n_blocks: i64 = 0;                // the flow net's AdaLN blocks

// the gen state: the noise's RNG, the decoder's slots (each ne0 x ne1, at st_at[i] in st)
var pkt_rng = sampler::Mt19937 { mt: [0; 624], index: 624 };
var pkt_st_ne0: i64[>..] = [];
var pkt_st_ne1: i64[>..] = [];
var pkt_st_at: i64[>..] = [];
var pkt_st: f32[>..] = [];

fn pkt_key_u32(k: NamedGen&, key: const u8[:]) -> i64 {
    let id = gguf::find_key(k.meta, key);
    guard id >= 0 else { abort(str("mmproj: key not found: ", key)); }
    return gguf::get_val_u32(k.meta, id);
}

// Loads the mmproj (every tensor by its name, the voices) and its keys.
fn pkt_load(k: NamedGen&, path: const u8[:], n_threads: i32, use_gpu: bool) {
    kokoro_load(k, path, n_threads, use_gpu, false);
    pkt_n_head = pkt_key_u32(k, "clip.gen.audio.attention.head_count");
    pkt_n_layer = pkt_key_u32(k, "clip.gen.audio.block_count");
    let eid = gguf::find_key(k.meta, "clip.gen.audio.attention.layer_norm_epsilon");
    guard eid >= 0 else { abort("mmproj: key not found: clip.gen.audio.attention.layer_norm_epsilon"); }
    pkt_eps = gguf::get_val_f32(k.meta, eid);
    // flow_lm's defaults (default_parameters.py); derived models (phonon) set them
    pkt_eos_threshold = -4.0;
    let tid = gguf::find_key(k.meta, "clip.gen.audio.eos_threshold");
    if tid >= 0 { pkt_eos_threshold = gguf::get_val_f32(k.meta, tid); }
    pkt_time_rms_norm = false;
    let rid = gguf::find_key(k.meta, "clip.gen.audio.flow.time_rms_norm");
    if rid >= 0 { pkt_time_rms_norm = gguf::get_val_bool(k.meta, rid); }
    pkt_variant.clear();
    let vid = gguf::find_key(k.meta, "clip.gen.audio.model_variant");
    if vid >= 0 { gguf::get_val_str(k.meta, vid, pkt_variant); }
    pkt_n_blocks = 0;
    while kt_has(k, str("a.gen.flow.blk.", pkt_n_blocks, ".norm.weight")) { pkt_n_blocks++; }
    pkt_state_slots(k);
}

// The decoder's state slots (list_pockettts_state_slots), in their order: the
// RoPE position, each layer's keys and values of the last 249 frames, the
// upsample's overlap tail, each stateful convolution's left context or tail.
let PKT_SLOT_POS = 0;
fn pkt_slot_k(il: i64) -> i64 { 1 + 2 * il }
fn pkt_slot_up() -> i64 { 1 + 2 * pkt_n_layer }
fn pkt_slot_dec_in() -> i64 { pkt_slot_up() + 1 }
fn pkt_slot_dec_up(i: i64) -> i64 { pkt_slot_dec_in() + 1 + 2 * i }
fn pkt_slot_dec_out() -> i64 { pkt_slot_dec_in() + 1 + 2 * PKT_N_STAGE }

fn pkt_state_slots(k: NamedGen&) {
    pkt_st_ne0.clear();
    pkt_st_ne1.clear();
    fn slot(ne0: i64, ne1: i64) {
        pkt_st_ne0.push(ne0);
        pkt_st_ne1.push(ne1);
    }
    slot(1, 1);
    let n_embd_a = ggml::ne(kt(k, "a.gen.wav.tfm.blk.0.attn_q.weight"), 1);
    for _ in pkt_n_layer {
        slot(n_embd_a, PKT_TFM_CONTEXT - 1);
        slot(n_embd_a, PKT_TFM_CONTEXT - 1);
    }
    let up = kt(k, "a.gen.wav.upsample.weight");
    slot(ggml::ne(up, 0) - PKT_DOWNSAMPLE, ggml::ne(up, 2));
    let conv_in = kt(k, "a.gen.wav.seanet.conv_in.weight");
    slot(ggml::ne(conv_in, 0) - 1, ggml::ne(conv_in, 1));
    for i in PKT_N_STAGE {
        let sc = kt(k, str("a.gen.wav.seanet.blk.", i, ".scale_conv.weight"));
        let r1 = kt(k, str("a.gen.wav.seanet.blk.", i, ".res_conv1.weight"));
        let stride = PKT_RATIOS[PKT_N_STAGE - 1 - i];
        slot(ggml::ne(sc, 0) - stride, ggml::ne(sc, 1));
        slot(ggml::ne(r1, 0) - 1, ggml::ne(r1, 1));
    }
    let conv_out = kt(k, "a.gen.wav.seanet.conv_out.weight");
    slot(ggml::ne(conv_out, 0) - 1, ggml::ne(conv_out, 1));
    pkt_st_at.clear();
    var at = 0;
    for ne0, i in pkt_st_ne0 {
        pkt_st_at.push(at);
        at += ne0 * pkt_st_ne1[i];
    }
    pkt_st.clear();
    pkt_st.resize(at, 0.0);
}

// mtmd_gen_state_init: the RNG seeded (random for the default seed), the state zero.
fn pkt_state_init(seed: u32) {
    sampler::mt_seed(pkt_rng, sampler::rng_seed(seed));
    pkt_state_reset();
}

// mtmd_gen_state_reset: the slots zero, the RNG's stream kept.
fn pkt_state_reset() {
    for i in pkt_st.len { pkt_st[i] = 0.0; }
}

//
// GEN_CODE: the flow net (mtmd_graph_pockettts_gen)
//

// AdaLN's modulation: x * (1 + scale) + shift
fn pkt_modulate(gg: GG&, x: ggml::Tensor, shift: ggml::Tensor, scl: ggml::Tensor) -> ggml::Tensor {
    let cur = ggml::mul(gg.ctx, x, ggml::scale_bias(gg.ctx, scl, 1.0, 1.0));
    return ggml::add(gg.ctx, cur, shift);
}

// TimestepEmbedder: t is a constant of the graph
fn pkt_time_embed(k: NamedGen&, gg: GG&, i: i64, t: f32) -> ggml::Tensor {
    let ctx = gg.ctx;
    let p = str("a.gen.flow.time.", i);
    let args = ggml::scale(ctx, kt(k, str(p, ".freqs")), t);
    let emb = ggml::concat(ctx, ggml::cos(ctx, args), ggml::sin(ctx, args), 0);
    var cur = ggml::mul_mat(ctx, kt(k, str(p, ".up.weight")), emb);
    cur = ggml::add(ctx, cur, kt(k, str(p, ".up.bias")));
    cur = ggml::silu(ctx, cur);
    cur = ggml::mul_mat(ctx, kt(k, str(p, ".down.weight")), cur);
    cur = ggml::add(ctx, cur, kt(k, str(p, ".down.bias")));
    let norm = kt(k, str(p, ".norm"));
    if pkt_time_rms_norm {
        cur = ggml::rms_norm(ctx, cur, 1e-5);
        return ggml::mul(ctx, cur, norm);
    }
    // this "RMSNorm" divides by the unbiased variance, not the mean square,
    // and rescales the input, not the centered value (_rms_norm() in mlp.py)
    let n = ggml::ne(cur, 0);
    let mean = ggml::mean(ctx, cur);
    let dev = ggml::sub(ctx, cur, mean);
    var v = ggml::mean(ctx, ggml::sqr(ctx, dev));
    v = ggml::scale_bias(ctx, v, n as f32 / (n - 1) as f32, 1e-5);
    cur = ggml::div(ctx, cur, ggml::sqrt(ctx, v));
    return ggml::mul(ctx, cur, norm);
}

// one velocity evaluation: v(cond, s, t, x)
fn pkt_flow_forward(k: NamedGen&, gg: GG&, cond: ggml::Tensor, x: ggml::Tensor, s: f32, t: f32) -> ggml::Tensor {
    let ctx = gg.ctx;
    var cur = ggml::mul_mat(ctx, kt(k, "a.gen.flow.input_proj.weight"), x);
    cur = ggml::add(ctx, cur, kt(k, "a.gen.flow.input_proj.bias"));
    // the two time conditions averaged, then added to the projected backbone state
    var ts = ggml::add(ctx, pkt_time_embed(k, gg, 0, s), pkt_time_embed(k, gg, 1, t));
    ts = ggml::scale(ctx, ts, 1.0 / 2.0);
    var c = ggml::mul_mat(ctx, kt(k, "a.gen.flow.cond_embd.weight"), cond);
    c = ggml::add(ctx, c, kt(k, "a.gen.flow.cond_embd.bias"));
    let y = ggml::add(ctx, ts, c);
    let n_ch = if pkt_n_blocks > 0 { ggml::ne(kt(k, "a.gen.flow.blk.0.norm.weight"), 0) } else { 0 };
    for il in pkt_n_blocks {
        let p = str("a.gen.flow.blk.", il);
        var md = ggml::mul_mat(ctx, kt(k, str(p, ".ada.weight")), ggml::silu(ctx, y));
        md = ggml::add(ctx, md, kt(k, str(p, ".ada.bias")));
        let shift = ggml::view_1d(ctx, md, n_ch, 0);
        let scl = ggml::view_1d(ctx, md, n_ch, n_ch * ggml::nb(md, 0));
        let gate = ggml::view_1d(ctx, md, n_ch, 2 * n_ch * ggml::nb(md, 0));
        var h = ggml::norm(ctx, cur, 1e-6);
        h = ggml::mul(ctx, h, kt(k, str(p, ".norm.weight")));
        h = ggml::add(ctx, h, kt(k, str(p, ".norm.bias")));
        h = pkt_modulate(gg, h, shift, scl);
        h = ggml::mul_mat(ctx, kt(k, str(p, ".up.weight")), h);
        h = ggml::add(ctx, h, kt(k, str(p, ".up.bias")));
        h = ggml::silu(ctx, h);
        h = ggml::mul_mat(ctx, kt(k, str(p, ".down.weight")), h);
        h = ggml::add(ctx, h, kt(k, str(p, ".down.bias")));
        cur = ggml::add(ctx, cur, ggml::mul(ctx, gate, h));
    }
    // the final layer: a norm without weights, only the modulation
    var md = ggml::mul_mat(ctx, kt(k, "a.gen.flow.final.ada.weight"), ggml::silu(ctx, y));
    md = ggml::add(ctx, md, kt(k, "a.gen.flow.final.ada.bias"));
    let shift = ggml::view_1d(ctx, md, n_ch, 0);
    let scl = ggml::view_1d(ctx, md, n_ch, n_ch * ggml::nb(md, 0));
    cur = ggml::norm(ctx, cur, 1e-6);
    cur = pkt_modulate(gg, cur, shift, scl);
    cur = ggml::mul_mat(ctx, kt(k, "a.gen.flow.final.proj.weight"), cur);
    return ggml::add(ctx, cur, kt(k, "a.gen.flow.final.proj.bias"));
}

// GEN_CODE: the backbone's hidden state into the next latent (feats), its row
// for the backbone (embd) and whether the end of speech is crossed. temp: the
// noise's variance (none at 0).
fn pkt_gen_code(k: NamedGen&, h_state: const f32[:], temp: f32, feats: f32[>..]&, embd: f32[>..]&) -> bool {
    var gg = gen_graph_new();
    let ctx = gg.ctx;
    let n_embd = ggml::ne(kt(k, "a.gen.input_linear.weight"), 1);
    let inp = ggml::new_tensor_4d(ctx, ggml::TYPE_F32, n_embd, 1, 1, 1);
    ggml::set_name(inp, "inp_raw");
    ggml::set_input(inp);
    let h = ggml::reshape_2d(ctx, inp, n_embd, 1);
    // the end-of-speech probe, thresholded on the host
    var eos = ggml::mul_mat(ctx, kt(k, "a.gen.out_eos.weight"), h);
    eos = ggml::add(ctx, eos, kt(k, "a.gen.out_eos.bias"));
    ggml::set_output(eos);
    ggml::build_forward_expand(gg.gf, eos);
    let n_latent = ggml::ne(kt(k, "a.gen.input_linear.weight"), 0);
    let noise = ggml::new_tensor_2d(ctx, ggml::TYPE_F32, n_latent, 1);
    ggml::set_name(noise, "inp_noise");
    ggml::set_input(noise);
    // lsd_decode: one step (flow_n_step) from the noise
    let v = pkt_flow_forward(k, gg, h, noise, 0.0, 1.0);
    let cur = ggml::add(ctx, noise, ggml::scale(ctx, v, 1.0));
    ggml::set_output(cur);
    ggml::build_forward_expand(gg.gf, cur);
    // the same latent, projected into the backbone's input space
    var e = ggml::mul_mat(ctx, kt(k, "a.gen.input_linear.weight"), cur);
    if kt_has(k, "a.gen.input_linear.bias") { e = ggml::add(ctx, e, kt(k, "a.gen.input_linear.bias")); }
    ggml::build_forward_expand(gg.gf, e);
    kokoro_alloc(k, gg);
    ggml::backend_set_f32(inp, h_state[..n_embd]);
    // flow matching starts from gaussian noise, std = sqrt(temp)
    var nz: f32[>..] = [];
    nz.resize(n_latent, 0.0);
    if temp > 0.0 {
        var d = TvNormal { .. };
        let sd = sqrt(temp);
        for i in n_latent { nz[i] = tv_normal(d, pkt_rng) * sd + 0.0; }
    }
    ggml::backend_set_f32(noise, nz);
    kokoro_compute(k, gg);
    var score: f32[>..] = [];
    kokoro_get(eos, score);
    kokoro_get(cur, feats);
    kokoro_get(e, embd);
    ggml::free(gg.ctx);
    return score[0] > pkt_eos_threshold;
}

//
// GEN_WAV: mimi's decoder (mtmd_graph_pockettts_seanet)
//

// the graph's state: the slots' inputs, and the outputs to write back
root struct PktState { ins: ggml::Tensor[>..], outs: ggml::Tensor[>..], out_slot: i64[>..] }

fn pkt_state_out(s: PktState&, slot: i64, t: ggml::Tensor) {
    s.outs.push(t);
    s.out_slot.push(slot);
}

fn pkt_div_ceil(a: i64, b: i64) -> i64 { a / b + (if a % b != 0 { 1 } else { 0 }) }

// A causal convolution, x [T, IC], w [K, IC, OC] -> [T / stride, OC]: the
// slot's left context before x, its new one kept; without a slot (-1) the
// whole K - stride padding on the left, the tail so that no frame is lost.
fn pkt_conv1d(gg: GG&, s: PktState&, x_in: ggml::Tensor, w: ggml::Tensor, b: ggml::Tensor, stride: i64, dilation: i64, slot: i64) -> ggml::Tensor {
    let ctx = gg.ctx;
    let k_size = (ggml::ne(w, 0) - 1) * dilation + 1;
    let p_total = k_size - stride;
    let n_frames = pkt_div_ceil(ggml::ne(x_in, 0) - k_size + p_total, stride);
    let ideal_len = n_frames * stride + k_size - p_total;
    let p_extra = ideal_len - ggml::ne(x_in, 0);
    var x = x_in;
    if slot >= 0 && p_total > 0 {
        x = ggml::concat(ctx, s.ins[slot], x, 0);
        pkt_state_out(s, slot, ggml::cont(ctx, ggml::view_2d(ctx, x, p_total, ggml::ne(x, 1), ggml::nb(x, 1),
                                                           (ggml::ne(x, 0) - p_total) * ggml::nb(x, 0))));
    } else {
        x = ggml::pad_lr(ctx, x, p_total as i32, p_extra as i32, 0, 0, 0, 0, 0, 0);
    }
    var y = ggml::conv_1d(ctx, w, x, stride as i32, 0, dilation as i32);
    y = ggml::reshape_2d(ctx, y, ggml::ne(y, 0), ggml::ne(y, 1));
    if b.p != 0 { y = ggml::add(ctx, y, ggml::reshape_2d(ctx, b, 1, ggml::ne(b, 0))); }
    return y;
}

// A causal transposed convolution, x [T, IC], w [K, OC/groups, IC] ->
// [T * stride, OC]: each step's [K, OC] window scatter-added by col2im, the
// K - stride overlap with the slot's tail added and the new tail kept.
fn pkt_conv_t1d(gg: GG&, s: PktState&, x: ggml::Tensor, w: ggml::Tensor, b: ggml::Tensor, stride: i64, slot: i64) -> ggml::Tensor {
    let ctx = gg.ctx;
    let kk = ggml::ne(w, 0);
    let t = ggml::ne(x, 0);
    let p_total = kk - stride;
    let depthwise = ggml::ne(w, 1) == 1 && ggml::ne(w, 2) > 1;
    let oc = if depthwise { ggml::ne(w, 2) } else { ggml::ne(w, 1) };
    let emit_len = t * stride;
    var col = ggml::NONE;
    if depthwise {
        // one group a channel: a batched product scales the kernel by each step
        let krn = ggml::reshape_3d(ctx, w, 1, kk, oc);
        let xs = ggml::reshape_3d(ctx, x, 1, t, oc);
        col = ggml::mul_mat(ctx, krn, xs);
        col = ggml::cont(ctx, ggml::permute(ctx, col, 0, 2, 1, 3));
        col = ggml::reshape_2d(ctx, col, kk * oc, t);
    } else {
        let w2 = ggml::cont(ctx, ggml::transpose(ctx, ggml::reshape_2d(ctx, w, kk * oc, ggml::ne(w, 2))));
        let xt = ggml::cont(ctx, ggml::transpose(ctx, x));
        col = ggml::mul_mat(ctx, w2, xt);
    }
    let full = ggml::col2im_1d(ctx, col, stride as i32, oc as i32, 0);
    var out = ggml::NONE;
    if slot < 0 || p_total == 0 {
        out = ggml::cont(ctx, ggml::view_2d(ctx, full, emit_len, ggml::ne(full, 1), ggml::nb(full, 1), 0));
    } else {
        let head = ggml::add(ctx, ggml::view_2d(ctx, full, p_total, ggml::ne(full, 1), ggml::nb(full, 1), 0), s.ins[slot]);
        if emit_len > p_total {
            let rest = ggml::view_2d(ctx, full, emit_len - p_total, ggml::ne(full, 1), ggml::nb(full, 1), p_total * ggml::nb(full, 0));
            out = ggml::concat(ctx, head, rest, 0);
        } else {
            out = head;
        }
        pkt_state_out(s, slot, ggml::cont(ctx, ggml::view_2d(ctx, full, p_total, ggml::ne(full, 1), ggml::nb(full, 1), emit_len * ggml::nb(full, 0))));
    }
    if b.p != 0 { out = ggml::add(ctx, out, ggml::reshape_2d(ctx, b, 1, ggml::ne(b, 0))); }
    return out;
}

// A residual unit: ELU, the dilated convolution (its slot), ELU, the pointwise one.
fn pkt_res_unit(k: NamedGen&, gg: GG&, s: PktState&, x: ggml::Tensor, i: i64, slot: i64) -> ggml::Tensor {
    let ctx = gg.ctx;
    let p = str("a.gen.wav.seanet.blk.", i);
    var h = ggml::elu(ctx, x);
    h = pkt_conv1d(gg, s, h, kt(k, str(p, ".res_conv1.weight")), kt(k, str(p, ".res_conv1.bias")), 1, 1, slot);
    h = ggml::elu(ctx, h);
    h = pkt_conv1d(gg, s, h, kt(k, str(p, ".res_conv2.weight")), kt(k, str(p, ".res_conv2.bias")), 1, 1, -1);
    return ggml::add(ctx, x, h);
}

// SEANet's decoder, x [T, dim] -> [T * hop, 1], streaming through its slots.
fn pkt_seanet_decode(k: NamedGen&, gg: GG&, s: PktState&, x: ggml::Tensor) -> ggml::Tensor {
    let ctx = gg.ctx;
    var cur = pkt_conv1d(gg, s, x, kt(k, "a.gen.wav.seanet.conv_in.weight"), kt(k, "a.gen.wav.seanet.conv_in.bias"), 1, 1, pkt_slot_dec_in());
    for i in PKT_N_STAGE {
        // the decoder mirrors the encoder: the ratios walked backwards
        let stride = PKT_RATIOS[PKT_N_STAGE - 1 - i];
        let p = str("a.gen.wav.seanet.blk.", i);
        cur = ggml::elu(ctx, cur);
        cur = pkt_conv_t1d(gg, s, cur, kt(k, str(p, ".scale_conv.weight")), kt(k, str(p, ".scale_conv.bias")), stride, pkt_slot_dec_up(i));
        cur = pkt_res_unit(k, gg, s, cur, i, pkt_slot_dec_up(i) + 1);
    }
    cur = ggml::elu(ctx, cur);
    return pkt_conv1d(gg, s, cur, kt(k, "a.gen.wav.seanet.conv_out.weight"), kt(k, "a.gen.wav.seanet.conv_out.bias"), 1, 1, pkt_slot_dec_out());
}

// mtmd_graph::build_attn: q, k, v [d_head, n_head, n, 1] into the output
// projection; the mask F16 with flash attention.
fn pkt_attn(gg: GG&, fa: bool, o_w: ggml::Tensor, q_cur: ggml::Tensor, k_cur: ggml::Tensor, v_cur: ggml::Tensor, kq_mask: ggml::Tensor,
            kq_scale: f32) -> ggml::Tensor {
    let ctx = gg.ctx;
    ggml::build_forward_order(gg.gf, q_cur);
    ggml::build_forward_order(gg.gf, k_cur);
    ggml::build_forward_order(gg.gf, v_cur);
    let q = ggml::permute(ctx, q_cur, 0, 2, 1, 3);
    var cur = ggml::NONE;
    if fa {
        let kf = if ggml::tensor_type(k_cur) == ggml::TYPE_F16 { k_cur } else { ggml::cast(ctx, k_cur, ggml::TYPE_F16) };
        let vf = if ggml::tensor_type(v_cur) == ggml::TYPE_F16 { v_cur } else { ggml::cast(ctx, v_cur, ggml::TYPE_F16) };
        cur = ggml::flash_attn_ext(ctx, q, ggml::permute(ctx, kf, 0, 2, 1, 3), ggml::permute(ctx, vf, 0, 2, 1, 3), kq_mask, kq_scale, 0.0, 0.0);
        ggml::prec_set_acc(cur, ggml::PREC_F32);
        cur = ggml::reshape_2d(ctx, cur, ggml::ne(cur, 0) * ggml::ne(cur, 1), ggml::ne(cur, 2) * ggml::ne(cur, 3));
    } else {
        let kk = ggml::permute(ctx, k_cur, 0, 2, 1, 3);
        let v = ggml::cont(ctx, ggml::permute(ctx, v_cur, 1, 2, 0, 3));
        let kq = ggml::soft_max_ext(ctx, ggml::mul_mat(ctx, kk, q), kq_mask, kq_scale, 0.0);
        cur = ggml::permute(ctx, ggml::mul_mat(ctx, v, kq), 0, 2, 1, 3);
        cur = ggml::cont_2d(ctx, cur, ggml::ne(cur, 0) * ggml::ne(cur, 1), ggml::ne(cur, 2) * ggml::ne(cur, 3));
    }
    return ggml::mul_mat(ctx, o_w, cur);
}

// mimi's transformer, pre-norm blocks with a layer scale on both residuals,
// causal over a window of 250 frames: x [dim, n] -> [dim, n], its positions,
// keys and values carried by the slots.
fn pkt_transformer(k: NamedGen&, gg: GG&, s: PktState&, fa: bool, cur_in: ggml::Tensor) -> ggml::Tensor {
    let ctx = gg.ctx;
    let n_pos = ggml::ne(cur_in, 1);
    let d_head = ggml::ne(cur_in, 0) / pkt_n_head;
    let prefix = PKT_TFM_CONTEXT - 1;
    let n_kv = prefix + n_pos;
    let kq_scale: f32 = 1.0 / sqrt(d_head as f32);
    // the positions continue across calls, the counter in the state
    let base = ggml::reshape_1d(ctx, s.ins[PKT_SLOT_POS], 1);
    let inp_pos = ggml::cast(ctx, ggml::add(ctx, ggml::arange(ctx, 0.0, n_pos as f32, 1.0), base), ggml::TYPE_I32);
    pkt_state_out(s, PKT_SLOT_POS, ggml::scale_bias(ctx, s.ins[PKT_SLOT_POS], 1.0, n_pos as f32));
    // a banded causal mask over [the cached prefix | this chunk], without the rows that hold no frame yet
    let pos_k = ggml::reshape_2d(ctx, ggml::arange(ctx, 0.0, n_kv as f32, 1.0), n_kv, 1);
    let pos_q = ggml::reshape_2d(ctx, ggml::arange(ctx, prefix as f32, (prefix + n_pos) as f32, 1.0), 1, n_pos);
    let diff = ggml::sub(ctx, ggml::repeat_4d(ctx, pos_q, n_kv, n_pos, 1, 1), pos_k);
    var keep = ggml::mul(ctx, ggml::step(ctx, ggml::scale_bias(ctx, diff, 1.0, 0.5)),
                         ggml::step(ctx, ggml::scale_bias(ctx, diff, -1.0, PKT_TFM_CONTEXT as f32 - 0.5)));
    keep = ggml::mul(ctx, keep, ggml::step(ctx, ggml::scale_bias(ctx, ggml::add(ctx, pos_k, base), 1.0, 0.5 - prefix as f32)));
    var kq_mask = ggml::reshape_4d(ctx, ggml::log(ctx, keep), n_kv, n_pos, 1, 1);
    if fa { kq_mask = ggml::cast(ctx, kq_mask, ggml::TYPE_F16); }
    var cur = cur_in;
    for il in pkt_n_layer {
        let p = str("a.gen.wav.tfm.blk.", il);
        var inp = cur;
        cur = ggml::norm(ctx, cur, pkt_eps);
        cur = ggml::add(ctx, ggml::mul(ctx, cur, kt(k, str(p, ".ln1.weight"))), kt(k, str(p, ".ln1.bias")));
        var q = ggml::mul_mat(ctx, kt(k, str(p, ".attn_q.weight")), cur);
        var kc = ggml::mul_mat(ctx, kt(k, str(p, ".attn_k.weight")), cur);
        let v = ggml::mul_mat(ctx, kt(k, str(p, ".attn_v.weight")), cur);
        q = ggml::reshape_3d(ctx, q, d_head, pkt_n_head, n_pos);
        kc = ggml::reshape_3d(ctx, kc, d_head, pkt_n_head, n_pos);
        q = ggml::rope_ext(ctx, q, inp_pos, ggml::NONE, d_head as i32, ggml::ROPE_TYPE_NORMAL, 0, PKT_ROPE_THETA, 1.0, 0.0, 1.0, 0.0, 0.0);
        kc = ggml::rope_ext(ctx, kc, inp_pos, ggml::NONE, d_head as i32, ggml::ROPE_TYPE_NORMAL, 0, PKT_ROPE_THETA, 1.0, 0.0, 1.0, 0.0, 0.0);
        // the cached window before, this chunk's tail kept for the next call
        let sk = pkt_slot_k(il);
        let k_full = ggml::concat(ctx, s.ins[sk], ggml::reshape_2d(ctx, kc, d_head * pkt_n_head, n_pos), 1);
        let v_full = ggml::concat(ctx, s.ins[sk + 1], v, 1);
        pkt_state_out(s, sk, ggml::cont(ctx, ggml::view_2d(ctx, k_full, ggml::ne(k_full, 0), prefix, ggml::nb(k_full, 1), n_pos * ggml::nb(k_full, 1))));
        pkt_state_out(s, sk + 1, ggml::cont(ctx, ggml::view_2d(ctx, v_full, ggml::ne(v_full, 0), prefix, ggml::nb(v_full, 1), n_pos * ggml::nb(v_full, 1))));
        let q_cur = ggml::reshape_4d(ctx, q, d_head, pkt_n_head, n_pos, 1);
        let k_cur = ggml::reshape_4d(ctx, k_full, d_head, pkt_n_head, n_kv, 1);
        let v_cur = ggml::reshape_4d(ctx, v_full, d_head, pkt_n_head, n_kv, 1);
        cur = pkt_attn(gg, fa, kt(k, str(p, ".attn_out.weight")), q_cur, k_cur, v_cur, kq_mask, kq_scale);
        cur = ggml::mul(ctx, cur, kt(k, str(p, ".ls1.weight")));
        cur = ggml::add(ctx, cur, inp);
        inp = cur;
        cur = ggml::norm(ctx, cur, pkt_eps);
        cur = ggml::add(ctx, ggml::mul(ctx, cur, kt(k, str(p, ".ln2.weight"))), kt(k, str(p, ".ln2.bias")));
        cur = ggml::mul_mat(ctx, kt(k, str(p, ".ffn_up.weight")), cur);
        cur = ggml::gelu(ctx, cur);
        cur = ggml::mul_mat(ctx, kt(k, str(p, ".ffn_down.weight")), cur);
        cur = ggml::mul(ctx, cur, kt(k, str(p, ".ls2.weight")));
        cur = ggml::add(ctx, cur, inp);
    }
    return cur;
}

// GEN_WAV of at most 8 latents [32, n] (frame after frame): denormalized, the
// quantizer's up-projection, mimi's decoder; the samples appended to pcm,
// the state carried.
fn pkt_gen_wav_piece(k: NamedGen&, fa: bool, feats: const f32[:], pcm: f32[>..]&) {
    let n_latent = ggml::ne(kt(k, "a.gen.input_linear.weight"), 0);
    let n_frames = feats.len / n_latent;
    var gg = gen_graph_new();
    let ctx = gg.ctx;
    let inp = ggml::new_tensor_2d(ctx, ggml::TYPE_F32, n_latent, n_frames);
    ggml::set_name(inp, "inp_feats");
    ggml::set_input(inp);
    var cur = ggml::add(ctx, ggml::mul(ctx, inp, kt(k, "a.gen.emb_std")), kt(k, "a.gen.emb_mean"));
    cur = ggml::mul_mat(ctx, kt(k, "a.gen.wav.quant_out.weight"), cur);
    var s = PktState { ins: [], outs: [], out_slot: [] };
    for ne0, i in pkt_st_ne0 {
        let t = ggml::new_tensor_2d(ctx, ggml::TYPE_F32, ne0, pkt_st_ne1[i]);
        ggml::set_name(t, str("state_in_", i));
        ggml::set_input(t);
        s.ins.push(t);
    }
    // mimi_decode: the model's frame rate to the encoder's, depthwise
    cur = ggml::cont(ctx, ggml::transpose(ctx, cur));
    cur = pkt_conv_t1d(gg, s, cur, kt(k, "a.gen.wav.upsample.weight"), ggml::NONE, PKT_DOWNSAMPLE, pkt_slot_up());
    cur = ggml::cont(ctx, ggml::transpose(ctx, cur));
    cur = pkt_transformer(k, gg, s, fa, cur);
    cur = ggml::cont(ctx, ggml::transpose(ctx, cur));
    cur = pkt_seanet_decode(k, gg, s, cur);
    for t in s.outs {
        ggml::set_output(t);
        ggml::build_forward_expand(gg.gf, t);
    }
    // [n_samples, 1] -> [n_samples], clamped as the reference's output
    cur = ggml::reshape_1d(ctx, cur, ggml::ne(cur, 0));
    cur = ggml::clamp(ctx, cur, -1.0, 1.0);
    ggml::set_output(cur);
    ggml::build_forward_expand(gg.gf, cur);
    kokoro_alloc(k, gg);
    ggml::backend_set_f32(inp, feats);
    for t, i in s.ins {
        let at = pkt_st_at[i];
        ggml::backend_set_f32(t, pkt_st[at..at + pkt_st_ne0[i] * pkt_st_ne1[i]]);
    }
    kokoro_compute(k, gg);
    var audio: f32[>..] = [];
    kokoro_get(cur, audio);
    var vals: f32[>..] = [];
    for t, i in s.outs {
        let slot = s.out_slot[i];
        let at = pkt_st_at[slot];
        kokoro_get(t, vals);
        for v, j in vals { pkt_st[at + j] = v; }
    }
    ggml::free(gg.ctx);
    pcm.append(audio);
}

// GEN_WAV: the latents in pieces of at most 8, the state carried between them.
fn pkt_gen_wav(k: NamedGen&, fa: bool, feats: const f32[:], pcm: f32[>..]&) {
    let piece = PKT_N_FRAMES_MAX * ggml::ne(kt(k, "a.gen.input_linear.weight"), 0);
    var at = 0;
    while at < feats.len {
        let end = min(at + piece, feats.len);
        pkt_gen_wav_piece(k, fa, feats[at..end], pcm);
        at = end;
    }
}

//
// the pipeline (pockettts_gen_audio_pipeline)
//

// the settings of the reference's per-pack yaml (pockettts_pack_settings): the
// frames after the end of speech, a padding of short texts, and for chunks of
// at most short_max_words words their own frames after it
struct PktPack { frames_after_eos: i64 = 0, pad_short_text: bool = false, short_max_words: i64 = 0, frames_after_eos_short: i64 = 0 }

fn pkt_pack(variant: const u8[:]) -> PktPack {
    let names = ["english", "english_2026-01", "english_2026-04", "french_24l", "italian", "phonon"];
    let packs = [PktPack { }, PktPack { pad_short_text: true }, PktPack { }, PktPack { frames_after_eos: 8 }, PktPack { },
                 // processor_config.json gives 1 and 3, +1 as the frame that crosses the threshold is dropped
                 PktPack { frames_after_eos: 2, short_max_words: 4, frames_after_eos_short: 4 }];
    for name, i in names { if name == variant { return packs[i]; } }
    write_stderr(str("mtmd_helper_gen_audio: no tuned settings for pocket-tts variant \"", variant, "\"\n"));
    return PktPack { };
}

// The generation's state.
var pkt_pack_cur = PktPack { };
var pkt_seq: i64 = 0;
var pkt_pos: i64 = 0;
var pkt_temp: f32 = -1.0;                 // the caller's noise scale, < 0 for the model's (0.3)
var pkt_prompt: f32[>..] = [];            // the prompt's rows, n_embd each
var pkt_n_prompt: i64 = 0;
var pkt_prompt_pos: i64 = 0;
var pkt_chunks: i32[>..] = [];            // the text's chunks of tokens, one after another
var pkt_chunk_ends: i64[>..] = [];
var pkt_chunk_idx: i64 = 0;
var pkt_n_voice_pos: i64 = 0;             // the positions the voice's rows hold
var pkt_chunk_budget: i64 = 0;
var pkt_step_idx: i64 = 0;
var pkt_eos_step: i64 = -1;
var pkt_frames_after_eos: i64 = 3;
var pkt_audio_bos: i32 = 0;
var pkt_feats: f32[>..] = [];             // the latents not yet decoded
var pkt_pcm: f32[>..] = [];
var pkt_h_state: f32[>..] = [];

fn pkt_chunk(i: i64) -> const i32[:] {
    let s = if i == 0 { 0 } else { pkt_chunk_ends[i - 1] };
    return pkt_chunks[s..pkt_chunk_ends[i]];
}

// count_words: the words between spaces
fn pkt_count_words(s: const u8[:]) -> i64 {
    var n = 0;
    var in_word = false;
    for ch in s {
        if ch == ' ' {
            in_word = false;
        } else if !in_word {
            in_word = true;
            n++;
        }
    }
    return n;
}

fn pkt_is_alnum(c: u8) -> bool { (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') }

// prepare_text: prepare_text_prompt()'s normalization of the reference; "" when only spaces
fn pkt_prepare_text(input: const u8[:], pad_short: bool) -> u8[>..] {
    var s: u8[>..] = [];
    for ch in input {
        s.push(match ch {
            '\n', '\r' => ' ',
            ';' => ',',
            _ => ch,
        });
    }
    var b = 0;
    while b < s.len && s[b] == ' ' { b++; }
    var out: u8[>..] = [];
    guard b < s.len else { return out; }
    var e = s.len - 1;
    while s[e] == ' ' { e--; }
    out.append(s[b..e + 1]);
    if out[0] >= 'a' && out[0] <= 'z' { out[0] = out[0] - 'a' + 'A'; }
    if pkt_is_alnum(out[out.len - 1]) { out.push('.'); }
    if pad_short && pkt_count_words(out) < 5 {
        var padded: u8[>..] = [];
        for _ in 8 { padded.push(' '); }
        padded.append(out);
        return padded;
    }
    return out;
}

// punct_ids: the tokens of the pieces the reference splits on, the dummy prefix's dropped
fn pkt_punct_ids(s: const u8[:]) -> i32[>..] {
    var ids: i32[>..] = [];
    vocab::tokenize(s, false, false, ids);
    var out: i32[>..] = [];
    if ids.len > 1 { out.append(ids[1..]); }
    return out;
}

// split_on: cuts after runs of boundary tokens, so punctuation stays with its sentence
fn pkt_split_on(ids: const i32[:], boundary: const i32[:], out: i32[>..]&, ends: i64[>..]&) {
    var start = 0;
    var prev_was_boundary = false;
    for t, i in ids {
        var is_boundary = false;
        for x in boundary { if x == t { is_boundary = true; } }
        if !is_boundary && prev_was_boundary {
            out.append(ids[start..i]);
            ends.push(out.len);
            start = i;
        }
        prev_was_boundary = is_boundary;
    }
    out.append(ids[start..]);
    ends.push(out.len);
}

// split_chunks: long inputs degrade badly, so each chunk of at most 50 tokens
// restarts from the voice (split_into_best_sentences() of the reference)
fn pkt_split_chunks(ids: const i32[:]) {
    pkt_chunks.clear();
    pkt_chunk_ends.clear();
    if ids.len <= PKT_MAX_CHUNK_TOKENS {
        pkt_chunks.append(ids);
        pkt_chunk_ends.push(pkt_chunks.len);
        return;
    }
    let eos_punct = pkt_punct_ids(".!...?");
    let mid_punct = pkt_punct_ids(",;:");
    // the sentences, an oversized one split again on weaker punctuation
    var sent: i32[>..] = [];
    var sent_ends: i64[>..] = [];
    pkt_split_on(ids, eos_punct, sent, sent_ends);
    var seg: i32[>..] = [];
    var seg_ends: i64[>..] = [];
    var sub: i32[>..] = [];
    var sub_ends: i64[>..] = [];
    for i in sent_ends.len {
        let s0 = if i == 0 { 0 } else { sent_ends[i - 1] };
        let one = sent[s0..sent_ends[i]];
        sub.clear();
        sub_ends.clear();
        if one.len > PKT_MAX_CHUNK_TOKENS { pkt_split_on(one, mid_punct, sub, sub_ends); }
        if sub_ends.len > 1 {
            for j in sub_ends.len {
                let u0 = if j == 0 { 0 } else { sub_ends[j - 1] };
                seg.append(sub[u0..sub_ends[j]]);
                seg_ends.push(seg.len);
            }
        } else {
            seg.append(one);
            seg_ends.push(seg.len);
        }
    }
    // the segments packed into chunks of at most 50
    for i in seg_ends.len {
        let s0 = if i == 0 { 0 } else { seg_ends[i - 1] };
        let one = seg[s0..seg_ends[i]];
        if one.len == 0 { continue; }
        let last = pkt_chunk_ends.len;
        let last_len = if last == 0 { 0 } else { pkt_chunk_ends[last - 1] - (if last == 1 { 0 } else { pkt_chunk_ends[last - 2] }) };
        if last > 0 && last_len + one.len <= PKT_MAX_CHUNK_TOKENS {
            pkt_chunks.append(one);
            pkt_chunk_ends[last - 1] = pkt_chunks.len;
        } else {
            pkt_chunks.append(one);
            pkt_chunk_ends.push(pkt_chunks.len);
        }
    }
    if pkt_chunk_ends.len == 0 {
        pkt_chunks.append(ids);
        pkt_chunk_ends.push(pkt_chunks.len);
    }
    for i in pkt_chunk_ends.len {
        let n = pkt_chunk(i).len;
        if n > PKT_MAX_CHUNK_TOKENS {
            write_stderr(str("mtmd_helper_gen_audio: chunk of ", n, " tokens exceeds the ", PKT_MAX_CHUNK_TOKENS,
                             " token budget, generation may skip words\n"));
        }
    }
}

// count_chunk_words: the words of the chunk's text
fn pkt_count_chunk_words(ids: const i32[:]) -> i64 {
    var text: u8[>..] = [];
    var piece: u8[>..] = [];
    for t in ids {
        piece.clear();
        vocab::token_to_piece(t, piece, 0, false);
        text.append(piece);
    }
    return pkt_count_words(text);
}

// arm_chunk_budget: _estimate_max_gen_len() and the tail after the end of speech, in frames
fn pkt_arm_chunk_budget(idx: i64) {
    let ids = pkt_chunk(idx);
    let n_tok = ids.len;
    pkt_chunk_budget = ceil((n_tok as f64 / 3.0 + 2.0) * PKT_FRAME_RATE) as i64;
    // the pack may pin the tail, else the reference guesses it from the tokens
    if pkt_pack_cur.short_max_words > 0 {
        pkt_frames_after_eos = if pkt_count_chunk_words(ids) <= pkt_pack_cur.short_max_words { pkt_pack_cur.frames_after_eos_short } else { pkt_pack_cur.frames_after_eos };
    } else {
        pkt_frames_after_eos = if pkt_pack_cur.frames_after_eos > 0 { pkt_pack_cur.frames_after_eos } else if n_tok <= 6 { 5 } else { 3 };
    }
    pkt_step_idx = 0;
    pkt_eos_step = -1;
}

// set_input: the voice's rows (the bos before them if the vocab has it), the
// first chunk's tokens and the audio bos; temp < 0 keeps the model's. False
// (with llama.cpp's message) if it cannot be spoken.
fn pkt_set_input(k: NamedGen&, m: model::Model&, text: const u8[:], voice: const u8[:], seed: u32, temp: f32, seq: i64 = 0) -> bool {
    pkt_seq = seq;
    pkt_pos = 0;
    pkt_feats.clear();
    pkt_pcm.clear();
    pkt_chunk_idx = 0;
    // ensure_cache: the bos before the voice is optional
    let bos_before_voice = find_special_token("<|bos_before_voice|>");
    pkt_audio_bos = find_special_token("<|audio_bos|>");
    if pkt_audio_bos == vocab::TOKEN_NULL {
        write_stderr("mtmd_helper_gen_audio: missing <|audio_bos|> in vocab\n");
        return false;
    }
    var rows: f32[>..] = [];
    if voice.len > 0 { rows = kokoro_read_any(k, str("voice.", voice)); }
    pkt_pack_cur = pkt_pack(pkt_variant);
    let prepared = pkt_prepare_text(text, pkt_pack_cur.pad_short_text);
    if prepared.len == 0 {
        write_stderr("mtmd_helper_gen_audio: empty prompt\n");
        return false;
    }
    var ids: i32[>..] = [];
    vocab::tokenize(prepared, false, false, ids);
    if ids.len == 0 {
        write_stderr("mtmd_helper_gen_audio: tokenization failed\n");
        return false;
    }
    pkt_split_chunks(ids);
    // (its LOG_INF of the chunks is below mtmd's log level)
    // voice, text, then the audio bos that starts the generation
    pkt_prompt.clear();
    if rows.len > 0 {
        if bos_before_voice != vocab::TOKEN_NULL { q3_tok_row(m, bos_before_voice, pkt_prompt); }
        pkt_prompt.append(rows);
    }
    let n_e = m.hp.n_embd as i64;
    // every later chunk rewinds to here and prompts again, so the voice stays primed
    pkt_n_voice_pos = pkt_prompt.len / n_e;
    for t in pkt_chunk(0) { q3_tok_row(m, t, pkt_prompt); }
    q3_tok_row(m, pkt_audio_bos, pkt_prompt);
    pkt_arm_chunk_budget(0);
    pkt_n_prompt = pkt_prompt.len / n_e;
    pkt_prompt_pos = 0;
    pkt_temp = temp;
    pkt_state_init(seed);
    return true;
}

fn pkt_positions(pos0: i64, n: i64) -> i64[>..] {
    var pos: i64[>..] = [];
    for i in n { pos.push(pos0 + i); }
    return pos;
}

fn pkt_keep_h_state(m: model::Model&) {
    let n_e = m.hp.n_embd as i64;
    pkt_h_state.clear();
    pkt_h_state.append(context::embd_out[context::embd_out.len - n_e..]);
}

// step_prompt: at most n_batch of the prompt's rows decoded; the rows left.
fn pkt_step_prompt(c: context::Context&, m: model::Model&, n_batch: i64, logits: f32[>..]&) -> i64 {
    guard pkt_prompt_pos < pkt_n_prompt else { return 0; }
    let n = min(n_batch, pkt_n_prompt - pkt_prompt_pos);
    let n_e = m.hp.n_embd as i64;
    context::decode_embd(c, m, pkt_prompt[pkt_prompt_pos * n_e..(pkt_prompt_pos + n) * n_e], pkt_positions(pkt_pos, n), pkt_seq, logits, c.n_ubatch);
    pkt_pos += n;
    pkt_prompt_pos += n;
    pkt_keep_h_state(m);
    return pkt_n_prompt - pkt_prompt_pos;
}

// flush_gen_wav: the latents buffered through the decoder.
fn pkt_flush(k: NamedGen&, fa: bool) {
    guard pkt_feats.len > 0 else { return; }
    pkt_gen_wav(k, fa, pkt_feats, pkt_pcm);
    pkt_feats.clear();
}

// finish_chunk: the chunk's audio out and the decoder restarted; false when it
// was the last, else the next chunk prompted on top of the voice.
fn pkt_finish_chunk(k: NamedGen&, fa: bool, c: context::Context&, m: model::Model&, logits: f32[>..]&) -> bool {
    pkt_flush(k, fa);
    // the next chunk's audio is not continuous with this one
    pkt_state_reset();
    guard pkt_chunk_idx + 1 < pkt_chunk_ends.len else { return false; }
    pkt_chunk_idx++;
    // this chunk's text and audio dropped, the voice kept
    context::seq_rm(c, pkt_seq, pkt_n_voice_pos, -1);
    pkt_pos = pkt_n_voice_pos;
    var rows: f32[>..] = [];
    for t in pkt_chunk(pkt_chunk_idx) { q3_tok_row(m, t, rows); }
    q3_tok_row(m, pkt_audio_bos, rows);
    pkt_arm_chunk_budget(pkt_chunk_idx);
    let n_e = m.hp.n_embd as i64;
    let n_rows = rows.len / n_e;
    context::decode_embd(c, m, rows, pkt_positions(pkt_pos, n_rows), pkt_seq, logits, c.n_ubatch);
    pkt_pos += n_rows;
    pkt_keep_h_state(m);
    return true;
}

// step_gen: the hidden state through the flow net; false at the end of the
// last chunk. Else a latent buffered (8 of them through the decoder) and fed
// back, or the next chunk prompted: the next hidden state and logits.
fn pkt_step_gen(k: NamedGen&, fa: bool, c: context::Context&, m: model::Model&, logits: f32[>..]&) -> bool {
    var feats: f32[>..] = [];
    var embd: f32[>..] = [];
    let is_eos = pkt_gen_code(k, pkt_h_state, if pkt_temp >= 0.0 { pkt_temp } else { 0.3 }, feats, embd);
    if is_eos && pkt_eos_step < 0 { pkt_eos_step = pkt_step_idx; }
    // the frame of the stopping step is dropped (_autoregressive_generation()); the
    // budget is the reference's fallback for a chunk whose end of speech never comes
    let chunk_done = (pkt_eos_step >= 0 && pkt_step_idx >= pkt_eos_step + pkt_frames_after_eos) || pkt_step_idx >= pkt_chunk_budget;
    if chunk_done {
        if pkt_eos_step < 0 { write_stderr(str("mtmd_helper_gen_audio: chunk ", pkt_chunk_idx, " hit its budget without end-of-speech\n")); }
        return pkt_finish_chunk(k, fa, c, m, logits);
    }
    pkt_feats.append(feats);
    pkt_step_idx++;
    if feats.len > 0 && pkt_feats.len / feats.len >= PKT_WINDOW_FRAMES { pkt_flush(k, fa); }
    let n_e = m.hp.n_embd as i64;
    context::decode_embd(c, m, embd[..n_e], pkt_positions(pkt_pos, 1), pkt_seq, logits, c.n_ubatch);
    pkt_pos++;
    pkt_keep_h_state(m);
    return true;
}
