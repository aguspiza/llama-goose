// Chatterbox's speech, from its mmproj: the speech tokens the text model
// (a GPT-2, the talker) samples after a voice's conditioning rows and the
// text, through S3Gen: the flow encoder (a conformer over the voice's
// reference tokens and the new ones, upsampled to the mel rate), the flow
// matching estimator (a U-Net of causal blocks and transformers; meanflow's
// two Euler steps for Turbo, ten with classifier-free guidance otherwise)
// from noise to a mel spectrogram conditioned on the voice's reference mel
// and speaker vector, then HiFT: the pitch predicted from the mel, a
// harmonic source from it (on the host), the vocoder over the mel and the
// source's STFT, and the inverse STFT at 24 kHz. Not yet: a speaker file
// (the voice encoder, the x-vector and the S3 tokenizer of a clip), the
// multilingual variant (its guidance and position tables).
// port-of: tools/mtmd/models/chatterbox-gen.cpp (the flow encoder, the estimator, the vocoder)
// port-of: tools/mtmd/mtmd-subcontext.cpp (chatterbox's TTS stages: its inputs, the source, the STFTs)
// port-of: tools/mtmd/mtmd-model.cpp (chatterbox) tools/mtmd/mtmd.cpp (chatterbox's GEN_WAV) tools/mtmd/mtmd-helper-gen.cpp (chatterbox_gen_audio_pipeline)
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
import .kokoro;
namespace mtmd;

let CBX_SAMPLE_RATE = 24000;
let CBX_N_GEN_TOKENS_MAX = 1003;      // max_new_tokens of the reference talker, and the 3 silence tokens Turbo appends
let CBX_N_REF_TOKENS_MAX = 250;       // 10 s of reference at 25 tokens a second
let CBX_MAX_NEW_TOKENS = 1000;
let CBX_MAX_NODES = 65536;
let CBX_PI: f64 = 3.14159265358979323846;

// Whether the mmproj generates Chatterbox's audio.
fn is_chatterbox(path: const u8[:]) -> bool {
    let meta = gguf::init_from_file(path);
    guard meta.p != 0 else { return false; }
    var proj: u8[>..] = [];
    let pid = gguf::find_key(meta, "clip.gen.audio.projector_type");
    if pid >= 0 { gguf::get_val_str(meta, pid, proj); }
    return proj == "chatterbox";
}

fn cbx_has(k: NamedGen&, name: const u8[:]) -> bool { kt_has(k, name) }

// the graph, larger than the generators' default
fn cbx_graph_new() -> GG {
    let gctx = ggml::init(CBX_MAX_NODES * ggml::tensor_overhead() + ggml::graph_overhead_custom(CBX_MAX_NODES, false), true);
    return GG { ctx: gctx, gf: ggml::new_graph_custom(gctx, CBX_MAX_NODES, false) };
}

// x [C, T]: W x + b
fn cbx_linear(gg: GG&, w: ggml::Tensor, b: ggml::Tensor, x: ggml::Tensor) -> ggml::Tensor {
    let y = ggml::mul_mat(gg.ctx, w, x);
    return if b.p != 0 { ggml::add(gg.ctx, y, b) } else { y };
}

fn cbx_lin(k: NamedGen&, gg: GG&, p: const u8[:], x: ggml::Tensor, bias: bool = true) -> ggml::Tensor {
    return cbx_linear(gg, kt(k, str(p, ".weight")), if bias { kt(k, str(p, ".bias")) } else { ggml::NONE }, x);
}

// a convolution over time, zero padding pad_l and pad_r: x [C, T] -> [OC, T_out], kernel [K, IC, OC]
fn cbx_conv1d(gg: GG&, w: ggml::Tensor, b: ggml::Tensor, x: ggml::Tensor, stride: i64, pad_l: i64, pad_r: i64) -> ggml::Tensor {
    let ctx = gg.ctx;
    var xt = ggml::cont(ctx, ggml::transpose(ctx, x));
    if pad_l > 0 || pad_r > 0 { xt = ggml::pad_lr(ctx, xt, pad_l as! i32, pad_r as! i32, 0, 0, 0, 0, 0, 0); }
    var y = ggml::conv_1d(ctx, w, xt, stride as! i32, 0, 1);
    y = ggml::cont(ctx, ggml::transpose(ctx, y));
    return if b.p != 0 { ggml::add(ctx, y, b) } else { y };
}

// a dilated convolution, the padding on both sides: x [C, T] -> [OC, T]
fn cbx_conv1d_dil(gg: GG&, w: ggml::Tensor, b: ggml::Tensor, x: ggml::Tensor, padding: i64, dil: i64) -> ggml::Tensor {
    let ctx = gg.ctx;
    let xt = ggml::cont(ctx, ggml::transpose(ctx, x));
    var y = ggml::conv_1d(ctx, w, xt, 1, padding as! i32, dil as! i32);
    y = ggml::cont(ctx, ggml::transpose(ctx, y));
    return if b.p != 0 { ggml::add(ctx, y, b) } else { y };
}

fn cbx_norm(k: NamedGen&, gg: GG&, p: const u8[:], x: ggml::Tensor) -> ggml::Tensor {
    let ctx = gg.ctx;
    return ggml::add(ctx, ggml::mul(ctx, ggml::norm(ctx, x, 1e-5), kt(k, str(p, ".weight"))), kt(k, str(p, ".bias")));
}

// Transformer-XL's relative shift: bd [2T-1, T, H] -> [T, T, H], out[j, i, h] = bd[(T-1) - i + j, i, h]
fn cbx_rel_shift(gg: GG&, bd: ggml::Tensor, t: i64) -> ggml::Tensor {
    let ctx = gg.ctx;
    let h = ggml::ne(bd, 2);
    var p = ggml::pad_lr(ctx, bd, 1, 0, 0, 0, 0, 0, 0, 0);
    p = ggml::reshape_3d(ctx, p, t, 2 * t, h);
    p = ggml::view_3d(ctx, p, t, 2 * t - 1, h, ggml::nb(p, 1), ggml::nb(p, 2), ggml::nb(p, 1));
    p = ggml::cont(ctx, p);
    p = ggml::reshape_3d(ctx, p, 2 * t - 1, t, h);
    p = ggml::view_3d(ctx, p, t, t, h, ggml::nb(p, 1), ggml::nb(p, 2), 0);
    return ggml::cont(ctx, p);
}

// espnet's relative-position self-attention block, pre-norm: x [512, T], pos [512, 2T-1]
fn cbx_enc_layer(k: NamedGen&, gg: GG&, p: const u8[:], x_in: ggml::Tensor, pos: ggml::Tensor, t: i64) -> ggml::Tensor {
    let ctx = gg.ctx;
    let n_head = 8;
    let d_head = 64;
    let scale: f32 = 1.0 / sqrt(d_head as f32);
    var x = x_in;
    var res = x;
    var cur = cbx_norm(k, gg, str(p, ".norm_mha"), x);
    var q = cbx_lin(k, gg, str(p, ".self_attn.linear_q"), cur);
    var kk = cbx_lin(k, gg, str(p, ".self_attn.linear_k"), cur);
    var v = cbx_lin(k, gg, str(p, ".self_attn.linear_v"), cur);
    var pe = cbx_lin(k, gg, str(p, ".self_attn.linear_pos"), pos, false);
    q = ggml::reshape_3d(ctx, q, d_head, n_head, t);
    kk = ggml::reshape_3d(ctx, kk, d_head, n_head, t);
    v = ggml::reshape_3d(ctx, v, d_head, n_head, t);
    pe = ggml::reshape_3d(ctx, pe, d_head, n_head, 2 * t - 1);
    let u = kt(k, str(p, ".self_attn.pos_bias_u"));
    let w = kt(k, str(p, ".self_attn.pos_bias_v"));
    var qu = ggml::add(ctx, q, ggml::reshape_3d(ctx, u, d_head, n_head, 1));
    var qv = ggml::add(ctx, q, ggml::reshape_3d(ctx, w, d_head, n_head, 1));
    qu = ggml::cont(ctx, ggml::permute(ctx, qu, 0, 2, 1, 3));
    qv = ggml::cont(ctx, ggml::permute(ctx, qv, 0, 2, 1, 3));
    kk = ggml::cont(ctx, ggml::permute(ctx, kk, 0, 2, 1, 3));
    v = ggml::cont(ctx, ggml::permute(ctx, v, 0, 2, 1, 3));
    pe = ggml::cont(ctx, ggml::permute(ctx, pe, 0, 2, 1, 3));
    let ac = ggml::mul_mat(ctx, kk, qu);
    var bd = ggml::mul_mat(ctx, pe, qv);
    bd = cbx_rel_shift(gg, bd, t);
    let scores = ggml::scale(ctx, ggml::add(ctx, ac, bd), scale);
    let probs = ggml::soft_max(ctx, scores);
    var o = ggml::mul_mat(ctx, ggml::cont(ctx, ggml::transpose(ctx, v)), probs);
    o = ggml::cont(ctx, ggml::permute(ctx, o, 0, 2, 1, 3));
    o = ggml::reshape_2d(ctx, o, n_head * d_head, t);
    o = cbx_lin(k, gg, str(p, ".self_attn.linear_out"), o);
    x = ggml::add(ctx, res, o);
    res = x;
    cur = cbx_norm(k, gg, str(p, ".norm_ff"), x);
    cur = cbx_lin(k, gg, str(p, ".feed_forward.w_1"), cur);
    cur = ggml::silu(ctx, cur);
    cur = cbx_lin(k, gg, str(p, ".feed_forward.w_2"), cur);
    return ggml::add(ctx, res, cur);
}

// mish: x tanh(softplus(x))
fn cbx_mish(gg: GG&, x: ggml::Tensor) -> ggml::Tensor {
    return ggml::mul(gg.ctx, x, ggml::tanh(gg.ctx, ggml::softplus(gg.ctx, x)));
}

// a causal block: a convolution left-padded, a layer norm over the channels, mish
fn cbx_causal_block(k: NamedGen&, gg: GG&, p: const u8[:], x_in: ggml::Tensor) -> ggml::Tensor {
    let w = kt(k, str(p, ".block.0.weight"));
    var x = cbx_conv1d(gg, w, kt(k, str(p, ".block.0.bias")), x_in, 1, ggml::ne(w, 0) - 1, 0);
    x = cbx_norm(k, gg, str(p, ".block.2"), x);
    return cbx_mish(gg, x);
}

// a resnet block conditioned on the time: x [C, T], temb [1024]
fn cbx_resnet(k: NamedGen&, gg: GG&, p: const u8[:], x: ggml::Tensor, temb: ggml::Tensor) -> ggml::Tensor {
    var h = cbx_causal_block(k, gg, str(p, ".block1"), x);
    let tproj = cbx_lin(k, gg, str(p, ".mlp.1"), cbx_mish(gg, temb));
    h = ggml::add(gg.ctx, h, tproj);
    h = cbx_causal_block(k, gg, str(p, ".block2"), h);
    let res = cbx_conv1d(gg, kt(k, str(p, ".res_conv.weight")), kt(k, str(p, ".res_conv.bias")), x, 1, 0, 0);
    return ggml::add(gg.ctx, h, res);
}

// mtmd_graph::build_attn: q, k, v [d_head, n_head, T] into the output projection (no mask)
fn cbx_attn(gg: GG&, fa: bool, wo: ggml::Tensor, wo_b: ggml::Tensor, q_cur: ggml::Tensor, k_cur: ggml::Tensor, v_cur: ggml::Tensor,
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
        cur = ggml::flash_attn_ext(ctx, q, ggml::permute(ctx, kf, 0, 2, 1, 3), ggml::permute(ctx, vf, 0, 2, 1, 3), ggml::NONE, kq_scale, 0.0, 0.0);
        ggml::prec_set_acc(cur, ggml::PREC_F32);
        cur = ggml::reshape_2d(ctx, cur, ggml::ne(cur, 0) * ggml::ne(cur, 1), ggml::ne(cur, 2) * ggml::ne(cur, 3));
    } else {
        let kk = ggml::permute(ctx, k_cur, 0, 2, 1, 3);
        let v = ggml::cont(ctx, ggml::permute(ctx, v_cur, 1, 2, 0, 3));
        let kq = ggml::soft_max_ext(ctx, ggml::mul_mat(ctx, kk, q), ggml::NONE, kq_scale, 0.0);
        cur = ggml::permute(ctx, ggml::mul_mat(ctx, v, kq), 0, 2, 1, 3);
        cur = ggml::cont_2d(ctx, cur, ggml::ne(cur, 0) * ggml::ne(cur, 1), ggml::ne(cur, 2) * ggml::ne(cur, 3));
    }
    cur = ggml::mul_mat(ctx, wo, cur);
    return if wo_b.p != 0 { ggml::add(ctx, cur, wo_b) } else { cur };
}

// a diffusers transformer block, full attention: x [256, T]
fn cbx_tfm_block(k: NamedGen&, gg: GG&, fa: bool, p: const u8[:], x_in: ggml::Tensor) -> ggml::Tensor {
    let ctx = gg.ctx;
    let n_head = 8;
    let d_head = 64;
    let t = ggml::ne(x_in, 1);
    var cur = cbx_norm(k, gg, str(p, ".norm1"), x_in);
    let q = ggml::reshape_3d(ctx, ggml::mul_mat(ctx, kt(k, str(p, ".attn1.to_q.weight")), cur), d_head, n_head, t);
    let kk = ggml::reshape_3d(ctx, ggml::mul_mat(ctx, kt(k, str(p, ".attn1.to_k.weight")), cur), d_head, n_head, t);
    let v = ggml::reshape_3d(ctx, ggml::mul_mat(ctx, kt(k, str(p, ".attn1.to_v.weight")), cur), d_head, n_head, t);
    let x = ggml::add(ctx, x_in, cbx_attn(gg, fa, kt(k, str(p, ".attn1.to_out.0.weight")), kt(k, str(p, ".attn1.to_out.0.bias")),
                                          q, kk, v, 1.0 / sqrt(d_head as f32)));
    cur = cbx_norm(k, gg, str(p, ".norm3"), x);
    cur = cbx_lin(k, gg, str(p, ".ff.net.0.proj"), cur);
    cur = ggml::gelu_erf(ctx, cur);
    cur = cbx_lin(k, gg, str(p, ".ff.net.2"), cur);
    return ggml::add(ctx, x, cur);
}

// an estimator stage: its resnet, its transformers, the boundary convolution
fn cbx_stage(k: NamedGen&, gg: GG&, fa: bool, p: const u8[:], x_in: ggml::Tensor, temb: ggml::Tensor) -> ggml::Tensor {
    var x = cbx_resnet(k, gg, str(p, ".0"), x_in, temb);
    var j = 0;
    while cbx_has(k, str(p, ".1.", j, ".norm1.weight")) {
        x = cbx_tfm_block(k, gg, fa, str(p, ".1.", j), x);
        j++;
    }
    return x;
}

// one estimator evaluation: x_noise, mu, cond [80, T], spks [80], temb [1024]
fn cbx_estimator(k: NamedGen&, gg: GG&, fa: bool, x_noise: ggml::Tensor, mu: ggml::Tensor, spks: ggml::Tensor, cond: ggml::Tensor,
                 temb: ggml::Tensor, t: i64) -> ggml::Tensor {
    let ctx = gg.ctx;
    var x = ggml::concat(ctx, x_noise, mu, 0);
    let spks_b = ggml::repeat(ctx, ggml::reshape_2d(ctx, spks, 80, 1), ggml::new_tensor_2d(ctx, ggml::TYPE_F32, 80, t));
    x = ggml::concat(ctx, x, spks_b, 0);
    x = ggml::concat(ctx, x, cond, 0);
    x = ggml::cont(ctx, x);
    // down
    x = cbx_stage(k, gg, fa, "a.gen.est.down_blocks.0", x, temb);
    let skip = x;
    let dw = kt(k, "a.gen.est.down_blocks.0.2.weight");
    x = cbx_conv1d(gg, dw, kt(k, "a.gen.est.down_blocks.0.2.bias"), x, 1, ggml::ne(dw, 0) - 1, 0);
    // mid
    var i = 0;
    while cbx_has(k, str("a.gen.est.mid_blocks.", i, ".0.block1.block.0.weight")) {
        x = cbx_stage(k, gg, fa, str("a.gen.est.mid_blocks.", i), x, temb);
        i++;
    }
    // up, with the skip
    x = ggml::concat(ctx, x, skip, 0);
    x = cbx_stage(k, gg, fa, "a.gen.est.up_blocks.0", x, temb);
    let uw = kt(k, "a.gen.est.up_blocks.0.2.weight");
    x = cbx_conv1d(gg, uw, kt(k, "a.gen.est.up_blocks.0.2.bias"), x, 1, ggml::ne(uw, 0) - 1, 0);
    x = cbx_causal_block(k, gg, "a.gen.est.final_block", x);
    return cbx_conv1d(gg, kt(k, "a.gen.est.final_proj.weight"), kt(k, "a.gen.est.final_proj.bias"), x, 1, 0, 0);
}

// espnet's relative positions: entry k the sinusoid of relative position (T-1) - k, d = 512
fn cbx_fill_pos(t: i64, out: f32[>..]&) {
    let d = 512;
    out.clear();
    out.resize((2 * t - 1) * d, 0.0);
    for kk in 2 * t - 1 {
        let rel: f64 = (t - 1 - kk) as f64;
        for i in d / 2 {
            let div = exp(-(2 * i) as f64 * log(10000.0) / d as f64);
            out[kk * d + 2 * i] = sin(rel * div) as f32;
            out[kk * d + 2 * i + 1] = cos(rel * div) as f32;
        }
    }
}

// The flow's TTS graph (MTMD_SUBCTX_GEN_PROCESS_TTS): the reference tokens and the new ones
// into the mel of the new ones (the prompt's frames cut) and its pitch, mel [80, T], f0 [T].
fn cbx_flow(k: NamedGen&, fa: bool, tokens: const i32[:], prompt_feat: const f32[:], xvec: const f32[:], rng: sampler::Mt19937&,
            mel_out: f32[>..]&, f0_out: f32[>..]&) {
    var gg = cbx_graph_new();
    let ctx = gg.ctx;
    let t1 = tokens.len;
    let t2 = 2 * t1;
    let n_prompt_mel = prompt_feat.len / 80;
    let inp_tokens = kinput(gg, "inp_tokens", ggml::TYPE_I32, t1, 1);
    let pos1 = kinput(gg, "inp_pos1", ggml::TYPE_F32, 512, 2 * t1 - 1);
    let pos2 = kinput(gg, "inp_pos2", ggml::TYPE_F32, 512, 2 * t2 - 1);
    var x = ggml::get_rows(ctx, kt(k, "a.gen.flow.input_embedding.weight"), ggml::reshape_1d(ctx, inp_tokens, t1));
    // embed: a linear layer and a layer norm, then espnet's xscale
    x = cbx_lin(k, gg, "a.gen.fenc.embed.out.0", x);
    x = cbx_norm(k, gg, "a.gen.fenc.embed.out.1", x);
    x = ggml::scale(ctx, x, sqrt(512.0 as f32));
    // pre-lookahead: a convolution of 4 padded 3 on the right, leaky 0.01, one of 3 padded 2 on the left, residual
    {
        let res = x;
        var cur = cbx_conv1d(gg, kt(k, "a.gen.fenc.pre_lookahead_layer.conv1.weight"), kt(k, "a.gen.fenc.pre_lookahead_layer.conv1.bias"), x, 1, 0, 3);
        cur = ggml::leaky_relu(ctx, cur, 0.01, false);
        cur = cbx_conv1d(gg, kt(k, "a.gen.fenc.pre_lookahead_layer.conv2.weight"), kt(k, "a.gen.fenc.pre_lookahead_layer.conv2.bias"), cur, 1, 2, 0);
        x = ggml::add(ctx, res, cur);
    }
    var i = 0;
    while cbx_has(k, str("a.gen.fenc.encoders.", i, ".norm_mha.weight")) {
        x = cbx_enc_layer(k, gg, str("a.gen.fenc.encoders.", i), x, pos1, t1);
        i++;
    }
    // upsampled twice: repeated, padded 4 on the left, a convolution of 5
    {
        var xt = ggml::cont(ctx, ggml::transpose(ctx, x));
        xt = ggml::interpolate(ctx, xt, 2 * t1, 512, 1, 1, 0);
        xt = ggml::pad_lr(ctx, xt, 4, 0, 0, 0, 0, 0, 0, 0);
        let y = ggml::conv_1d(ctx, kt(k, "a.gen.fenc.up_layer.conv.weight"), xt, 1, 0, 1);
        x = ggml::cont(ctx, ggml::transpose(ctx, y));
        x = ggml::add(ctx, x, kt(k, "a.gen.fenc.up_layer.conv.bias"));
    }
    x = cbx_lin(k, gg, "a.gen.fenc.up_embed.out.0", x);
    x = cbx_norm(k, gg, "a.gen.fenc.up_embed.out.1", x);
    x = ggml::scale(ctx, x, sqrt(512.0 as f32));
    i = 0;
    while cbx_has(k, str("a.gen.fenc.up_encoders.", i, ".norm_mha.weight")) {
        x = cbx_enc_layer(k, gg, str("a.gen.fenc.up_encoders.", i), x, pos2, t2);
        i++;
    }
    x = cbx_norm(k, gg, "a.gen.fenc.after_norm", x);
    let mu = cbx_lin(k, gg, "a.gen.flow.encoder_proj", x);
    // the solver unrolled: meanflow's 2 Euler steps without guidance (its time embeddings mix t
    // and r), else 10 on the cosine schedule with a guidance of 0.7
    let meanflow = cbx_has(k, "a.gen.est.time_embed_mixer.weight");
    let n_steps = if meanflow { 2 } else { 10 };
    var span: f32[>..] = [];
    for s in n_steps + 1 {
        let u: f32 = s as f32 / n_steps as f32;
        span.push(if meanflow { u } else { 1.0 - cos(u * 3.14159265358979323846 as f32 / 2.0) });
    }
    let noise = kinput(gg, "inp_noise", ggml::TYPE_F32, 80, t2);
    let temb_sin = kinput(gg, "inp_temb", ggml::TYPE_F32, 320, n_steps + 1);
    fn time_mlp(e: ggml::Tensor) -> ggml::Tensor {
        var y = cbx_lin(k, gg, "a.gen.est.time_mlp.linear_1", e);
        y = ggml::silu(ctx, y);
        return cbx_lin(k, gg, "a.gen.est.time_mlp.linear_2", y);
    }
    fn span_emb(s: i64) -> ggml::Tensor { ggml::view_2d(ctx, temb_sin, 320, 1, ggml::nb(temb_sin, 1), s * ggml::nb(temb_sin, 1)) }
    fn step_temb(s: i64) -> ggml::Tensor {
        guard meanflow else { return time_mlp(span_emb(s)); }
        let e = ggml::concat(ctx, time_mlp(span_emb(s)), time_mlp(span_emb(s + 1)), 0);
        return ggml::mul_mat(ctx, kt(k, "a.gen.est.time_embed_mixer.weight"), e);
    }
    // the voice's mel-rate conditions: its reference features then zeros, and its speaker vector
    let pf = kinput(gg, "inp_prompt_feat", ggml::TYPE_F32, 80, n_prompt_mel);
    let cond = ggml::pad_lr(ctx, pf, 0, 0, 0, (t2 - n_prompt_mel) as! i32, 0, 0, 0, 0);
    let xv = ggml::new_tensor_1d(ctx, ggml::TYPE_F32, 192);
    ggml::set_name(xv, "inp_xvec");
    ggml::set_input(xv);
    let n2 = ggml::sqrt(ctx, ggml::sum(ctx, ggml::mul(ctx, xv, xv)));
    let unit = ggml::div(ctx, xv, n2);
    var spks = cbx_lin(k, gg, "a.gen.flow.spk_embed_affine_layer", ggml::reshape_2d(ctx, unit, 192, 1));
    spks = ggml::cont(ctx, ggml::reshape_1d(ctx, spks, 80));
    let cfg: f32 = 0.7;
    let mu_zero = if meanflow { ggml::NONE } else { ggml::scale(ctx, mu, 0.0) };
    let cond_zero = if meanflow { ggml::NONE } else { ggml::scale(ctx, cond, 0.0) };
    let spks_zero = if meanflow { ggml::NONE } else { ggml::scale(ctx, spks, 0.0) };
    var mx = noise;
    for s in n_steps {
        let temb = step_temb(s);
        var d = cbx_estimator(k, gg, fa, mx, mu, spks, cond, temb, t2);
        if !meanflow {
            let du = cbx_estimator(k, gg, fa, mx, mu_zero, spks_zero, cond_zero, temb, t2);
            d = ggml::add(ctx, ggml::scale(ctx, d, 1.0 + cfg), ggml::scale(ctx, du, -cfg));
        }
        mx = ggml::add(ctx, mx, ggml::scale(ctx, d, span[s + 1] - span[s]));
    }
    // the prompt's frames cut, at the mel rate
    var mel = ggml::view_2d(ctx, mx, 80, t2 - n_prompt_mel, ggml::nb(mx, 1), n_prompt_mel * ggml::nb(mx, 1));
    mel = ggml::cont(ctx, mel);
    koutput(gg, "out_mel", mel);
    // the pitch: 5 (convolutions of 3 and elu), the absolute of a linear layer
    var fx = mel;
    var j = 0;
    while cbx_has(k, str("a.gen.hift.f0_predictor.condnet.", j, ".weight")) {
        fx = cbx_conv1d(gg, kt(k, str("a.gen.hift.f0_predictor.condnet.", j, ".weight")), kt(k, str("a.gen.hift.f0_predictor.condnet.", j, ".bias")), fx, 1, 1, 1);
        fx = ggml::elu(ctx, fx);
        j += 2;
    }
    fx = cbx_lin(k, gg, "a.gen.hift.f0_predictor.classifier", fx);
    fx = ggml::abs(ctx, fx);
    koutput(gg, "out_f0", fx);

    kokoro_alloc(k, gg);
    ggml::backend_set_i32(inp_tokens, tokens);
    var pos: f32[>..] = [];
    cbx_fill_pos(t1, pos);
    ggml::backend_set_f32(pos1, pos);
    cbx_fill_pos(t2, pos);
    ggml::backend_set_f32(pos2, pos);
    ggml::backend_set_f32(pf, prompt_feat);
    ggml::backend_set_f32(xv, xvec);
    // the noise, and the time embeddings of the span points (matcha's: the sines, then the cosines, at 1000)
    var nd = TvNormal { .. };
    var nz: f32[>..] = [];
    for _ in 80 * t2 { nz.push(tv_normal(nd, rng)); }
    ggml::backend_set_f32(noise, nz);
    var te: f32[>..] = [];
    te.resize(320 * (n_steps + 1), 0.0);
    for s in n_steps + 1 {
        let u: f64 = s as f64 / n_steps as f64;
        let tt = if meanflow { u } else { 1.0 - cos(u * CBX_PI / 2.0) };
        for q in 160 {
            let div = exp(-q as f64 * log(10000.0) / 159.0);
            te[s * 320 + q] = sin(1000.0 * tt * div) as f32;
            te[s * 320 + q + 160] = cos(1000.0 * tt * div) as f32;
        }
    }
    ggml::backend_set_f32(temb_sin, te);
    kokoro_compute(k, gg);
    kokoro_get(mel, mel_out);
    kokoro_get(fx, f0_out);
    ggml::free(gg.ctx);
}

// snake with a per-channel alpha: x + sin^2(alpha x) / alpha
fn cbx_snake(gg: GG&, x: ggml::Tensor, alpha: ggml::Tensor) -> ggml::Tensor {
    let ctx = gg.ctx;
    var sx = ggml::sin(ctx, ggml::mul(ctx, x, alpha));
    sx = ggml::mul(ctx, sx, sx);
    sx = ggml::div(ctx, sx, alpha);
    return ggml::add(ctx, x, sx);
}

// a HiFi-GAN snake resblock: dilations 1, 3, 5 on convs1, 1 on convs2
fn cbx_hift_res(k: NamedGen&, gg: GG&, p: const u8[:], x_in: ggml::Tensor) -> ggml::Tensor {
    let dil = [1, 3, 5];
    var x = x_in;
    var j = 0;
    while cbx_has(k, str(p, ".convs1.", j, ".weight")) {
        let d = dil[j % 3];
        let c1 = kt(k, str(p, ".convs1.", j, ".weight"));
        let c2 = kt(k, str(p, ".convs2.", j, ".weight"));
        let p1 = (ggml::ne(c1, 0) - 1) / 2 * d;
        let p2 = (ggml::ne(c2, 0) - 1) / 2;
        var xt = cbx_snake(gg, x, kt(k, str(p, ".activations1.", j, ".alpha")));
        xt = cbx_conv1d_dil(gg, c1, kt(k, str(p, ".convs1.", j, ".bias")), xt, p1, d);
        xt = cbx_snake(gg, xt, kt(k, str(p, ".activations2.", j, ".alpha")));
        xt = cbx_conv1d_dil(gg, c2, kt(k, str(p, ".convs2.", j, ".bias")), xt, p2, 1);
        x = ggml::add(gg.ctx, x, xt);
        j++;
    }
    return x;
}

// the vocoder (MTMD_SUBCTX_GEN_PROCESS_TTS_VOCODE): mel [80, T] and the source's STFT
// [18, T_stft] -> conv_post's output [18, T_stft2]
fn cbx_vocoder(k: NamedGen&, mel: const f32[:], sstft: const f32[:], out: f32[>..]&) {
    var gg = cbx_graph_new();
    let ctx = gg.ctx;
    let n_mel = mel.len / 80;
    let n_stft = sstft.len / 18;
    let inp_mel = kinput(gg, "inp_mel", ggml::TYPE_F32, 80, n_mel);
    let inp_sstft = kinput(gg, "inp_sstft", ggml::TYPE_F32, 18, n_stft);
    var x = cbx_conv1d_dil(gg, kt(k, "a.gen.hift.conv_pre.weight"), kt(k, "a.gen.hift.conv_pre.bias"), inp_mel, 3, 1);
    var n_ups = 0;
    while cbx_has(k, str("a.gen.hift.ups.", n_ups, ".weight")) { n_ups++; }
    for i in n_ups {
        let uk = kt(k, str("a.gen.hift.ups.", i, ".weight"));
        let kw = ggml::ne(uk, 0);
        let s = kw / 2;
        let pp = (kw - s) / 2;
        x = ggml::leaky_relu(ctx, x, 0.1, false);
        // the transposed convolution, torch's padding cut on both sides
        var xt = ggml::cont(ctx, ggml::transpose(ctx, x));
        xt = ggml::conv_transpose_1d(ctx, uk, xt, s as! i32, 0, 1);
        xt = ggml::cont(ctx, ggml::view_2d(ctx, xt, ggml::ne(xt, 0) - 2 * pp, ggml::ne(xt, 1), ggml::nb(xt, 1), pp * ggml::element_size(xt)));
        x = ggml::cont(ctx, ggml::transpose(ctx, xt));
        x = ggml::add(ctx, x, kt(k, str("a.gen.hift.ups.", i, ".bias")));
        if i + 1 == n_ups {
            var xr = ggml::cont(ctx, ggml::transpose(ctx, x));
            xr = ggml::pad_reflect_1d(ctx, xr, 1, 0);
            x = ggml::cont(ctx, ggml::transpose(ctx, xr));
        }
        // the source injected: a strided convolution over the source's STFT, one resblock
        let sk = kt(k, str("a.gen.hift.source_downs.", i, ".weight"));
        let skw = ggml::ne(sk, 0);
        let ss = if skw > 1 { skw / 2 } else { 1 };
        let sp = if skw > 1 { ss / 2 } else { 0 };
        var st = ggml::cont(ctx, ggml::transpose(ctx, inp_sstft));
        st = ggml::conv_1d(ctx, sk, st, ss as! i32, sp as! i32, 1);
        var si = ggml::cont(ctx, ggml::transpose(ctx, st));
        si = ggml::add(ctx, si, kt(k, str("a.gen.hift.source_downs.", i, ".bias")));
        si = cbx_hift_res(k, gg, str("a.gen.hift.source_resblocks.", i), si);
        // the lengths aligned: the last stage's reflection pad adds a step
        if ggml::ne(si, 1) != ggml::ne(x, 1) {
            let n = min(ggml::ne(si, 1), ggml::ne(x, 1));
            si = ggml::cont(ctx, ggml::view_2d(ctx, si, ggml::ne(si, 0), n, ggml::nb(si, 1), 0));
            x = ggml::cont(ctx, ggml::view_2d(ctx, x, ggml::ne(x, 0), n, ggml::nb(x, 1), 0));
        }
        x = ggml::add(ctx, x, si);
        var acc = cbx_hift_res(k, gg, str("a.gen.hift.resblocks.", 3 * i), x);
        acc = ggml::add(ctx, acc, cbx_hift_res(k, gg, str("a.gen.hift.resblocks.", 3 * i + 1), x));
        acc = ggml::add(ctx, acc, cbx_hift_res(k, gg, str("a.gen.hift.resblocks.", 3 * i + 2), x));
        x = ggml::scale(ctx, acc, 1.0 / 3.0);
    }
    x = ggml::leaky_relu(ctx, x, 0.01, false);
    x = cbx_conv1d_dil(gg, kt(k, "a.gen.hift.conv_post.weight"), kt(k, "a.gen.hift.conv_post.bias"), x, 3, 1);
    koutput(gg, "out_spec", x);
    kokoro_alloc(k, gg);
    ggml::backend_set_f32(inp_mel, mel);
    ggml::backend_set_f32(inp_sstft, sstft);
    kokoro_compute(k, gg);
    kokoro_get(x, out);
    ggml::free(gg.ctx);
}

// GEN_WAV: the voice's reference tokens, features and speaker vector, and the talker's codes,
// into samples (the flow, HiFT's source and vocoder, the inverse STFT, the reference's trim_fade)
fn cbx_gen_wav(k: NamedGen&, fa: bool, codes: const i32[:], ref_tokens: const i32[:], ref_feat: const f32[:], ref_spk: const f32[:],
               rng: sampler::Mt19937&, audio: f32[>..]&) -> bool {
    if codes.len == 0 {
        write_stderr("mtmd_gen_audio_process: codes required for gen_wav\n");
        return false;
    }
    if ref_tokens.len == 0 {
        write_stderr("mtmd_gen_audio_process: gen_wav needs a voice reference, see mtmd_gen_state_set_ref()\n");
        return false;
    }
    if codes.len > CBX_N_GEN_TOKENS_MAX {
        write_stderr(str("mtmd_gen_audio_process: too many speech tokens (", codes.len, ", max ", CBX_N_GEN_TOKENS_MAX, ")\n"));
        return false;
    }
    if ref_tokens.len > CBX_N_REF_TOKENS_MAX || ref_feat.len != 2 * 80 * ref_tokens.len {
        write_stderr(str("mtmd_gen_audio_process: unexpected voice reference (", ref_tokens.len, " tokens, max ", CBX_N_REF_TOKENS_MAX,
                         ", ", ref_feat.len, " mel values)\n"));
        return false;
    }
    var tokens: i32[>..] = [];
    tokens.append(ref_tokens);
    tokens.append(codes);
    let n_codes = ggml::ne(kt(k, "a.gen.flow.input_embedding.weight"), 1);
    for t in tokens {
        if t < 0 || t >= n_codes {
            write_stderr(str("encode: speech token out of range (", t, ", codebook size ", n_codes, ")\n"));
            return false;
        }
    }
    var mel: f32[>..] = [];
    var f0: f32[>..] = [];
    cbx_flow(k, fa, tokens, ref_feat, ref_spk, rng, mel, f0);
    let n_mel_out = f0.len;
    // SineGen: F0 upsampled 480 times, 9 harmonics with their phases summed, gated by the voicing
    // with noise, merged by l_linear and tanh
    let ups_total = 480;
    let sr: f64 = 24000.0;
    let n_wav = n_mel_out * ups_total;
    let lw = kokoro_read(k, "a.gen.hift.m_source.l_linear.weight", 9);
    let lb = kokoro_read(k, "a.gen.hift.m_source.l_linear.bias", 1)[0];
    var phase: f64[9] = [0.0; 9];
    for h in 1..9 { phase[h] = sampler::uniform_f64(rng) * (CBX_PI - -CBX_PI) + -CBX_PI; }
    var snd = TvNormal { .. };
    var src: f32[>..] = [];
    src.resize(n_wav, 0.0);
    var cum: f64[9] = [0.0; 9];
    for t in n_wav {
        let f = f0[t / ups_total];
        let uv: f32 = if f > 10.0 { 1.0 } else { 0.0 };
        let namp: f32 = uv * 0.003 + (1.0 - uv) * 0.1 / 3.0;
        var merged = lb;
        for h in 9 {
            cum[h] += f as f64 * (h + 1) as f64 / sr;
            cum[h] -= floor(cum[h]);
            var sine: f32 = 0.1 * sin(2.0 * CBX_PI * cum[h] + phase[h]) as f32;
            sine = sine * uv + namp * tv_normal(snd, rng);
            merged += lw[h] * sine;
        }
        src[t] = tanh(merged);
    }
    // the source's STFT: n_fft 16, hop 4, a Hann window, centred (reflect padded)
    let n_fft = 16;
    let hop = 4;
    let n_bins = 9;
    var win: f32[>..] = [];
    for q in n_fft { win.push(0.5 - 0.5 * cos(2.0 * 3.14159265358979323846 as f32 * q as f32 / n_fft as f32)); }
    let n_stft = n_wav / hop + 1;
    var sstft: f32[>..] = [];
    sstft.resize(n_stft * 18, 0.0);
    for fr in n_stft {
        let c0 = fr * hop - n_fft / 2;
        for kk in n_bins {
            var re: f64 = 0.0;
            var im: f64 = 0.0;
            for q in n_fft {
                var idx = c0 + q;
                if idx < 0 { idx = -idx; }
                if idx >= n_wav { idx = 2 * (n_wav - 1) - idx; }
                let v: f64 = src[idx] as f64 * win[q] as f64;
                let a = 2.0 * CBX_PI * kk as f64 * q as f64 / n_fft as f64;
                re += v * cos(a);
                im -= v * sin(a);
            }
            sstft[fr * 18 + kk] = re as f32;
            sstft[fr * 18 + 9 + kk] = im as f32;
        }
    }
    var spec: f32[>..] = [];
    cbx_vocoder(k, mel, sstft, spec);
    // the inverse STFT: the magnitude a clipped exp, the phase a sine, Hann's overlap-add
    let n_frames_out = spec.len / 18;
    let n_out = (n_frames_out - 1) * hop;
    var acc: f64[>..] = [];
    acc.resize(n_out + n_fft, 0.0);
    var wsum: f64[>..] = [];
    wsum.resize(n_out + n_fft, 0.0);
    var frame: f64[16] = [0.0; 16];
    for fr in n_frames_out {
        for q in n_fft {
            var v: f64 = 0.0;
            for kk in n_bins {
                let mag = min(exp(spec[fr * 18 + kk] as f64), 1e2);
                let ph = sin(spec[fr * 18 + 9 + kk] as f64);
                let re = mag * cos(ph);
                let im = mag * sin(ph);
                let a = 2.0 * CBX_PI * kk as f64 * q as f64 / n_fft as f64;
                let w: f64 = if kk == 0 || kk == n_fft / 2 { 1.0 } else { 2.0 };
                v += w * (re * cos(a) - im * sin(a));
            }
            frame[q] = v / n_fft as f64;
        }
        let o = fr * hop;
        for q in n_fft {
            acc[o + q] += frame[q] * win[q] as f64;
            wsum[o + q] += win[q] as f64 * win[q] as f64;
        }
    }
    audio.clear();
    audio.resize(min(n_out - n_fft / 2, n_wav), 0.0);
    for q in audio.len {
        let j = q + n_fft / 2;      // the centring pad dropped
        let v = if wsum[j] > 1e-11 { acc[j] / wsum[j] } else { 0.0 };
        audio[q] = max(-0.99, min(0.99, v)) as f32;
    }
    // the reference's trim_fade: 20 ms of silence, then 20 ms of fade in
    let n_trim = 24000 / 50;
    var q = 0;
    while q < 2 * n_trim && q < audio.len {
        let g: f64 = if q < n_trim { 0.0 } else { (cos(CBX_PI * (1.0 - (q - n_trim) as f64 / n_trim as f64)) + 1.0) / 2.0 };
        audio[q] *= g as f32;
        q++;
    }
    return true;
}

//
// the pipeline (chatterbox_gen_audio_pipeline): Turbo's, and the multilingual
// one's learned positions and classifier-free guidance
//

var cbx_prompt: f32[>..] = [];       // the prompt's rows: the voice's conditioning, the text, the speech bos
var cbx_n_prompt = 0;
var cbx_prompt_pos = 0;
var cbx_pos = 0;
var cbx_seq = 0;
var cbx_speech_base: i32 = -1;
var cbx_codes: i32[>..] = [];
var cbx_ref_tokens: i32[>..] = [];
var cbx_ref_feat: f32[>..] = [];
var cbx_ref_spk: f32[>..] = [];
var cbx_rng = sampler::Mt19937 { mt: [0; 624], index: 0 };
var cbx_pcm: f32[>..] = [];
// a speaker clip's conditioning rows and reference (mtmd/chatterbox_ref.goose's cbx_encode_speaker);
// empty: a voice's
var cbx_spk_rows: f32[>..] = [];
var cbx_spk_tokens: i32[>..] = [];
var cbx_spk_feat: f32[>..] = [];
var cbx_spk_xvec: f32[>..] = [];
// multilingual: its learned position tables, the unconditioned prompt and sequence, the
// speech positions used, the conditioned logits of the step
var cbx_mtl = false;
var cbx_text_pos: f32[>..] = [];
var cbx_speech_pos: f32[>..] = [];
var cbx_uncond: f32[>..] = [];
var cbx_seq_uncond = 0;
var cbx_ar_idx = 0;
var cbx_cond_logits: f32[>..] = [];
let CBX_TEXT_START: i32 = 255;       // start_text_token and stop_text_token of the reference
let CBX_TEXT_STOP: i32 = 0;

// the guidance of the reference: cond + 0.5 * (cond - uncond), into logits (the uncond ones)
fn cbx_cfg_apply(logits: f32[>..]&) {
    for i in cbx_cond_logits.len { logits[i] = cbx_cond_logits[i] + 0.5 * (cbx_cond_logits[i] - logits[i]); }
}

// a row of a position table, added to r
fn cbx_add_pos(r: f32[:], tab: const f32[:], idx: i64) {
    let n = r.len;
    for j in n { r[j] += tab[idx * n + j]; }
}

// a row of the talker's token embeddings (llama_model_get_tok_embd's)
fn cbx_tok_row(m: model::Model&, t: i32, out: f32[>..]&) {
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

// set_input: the voice's conditioning rows and reference, the text's token rows (tokenized
// as they are: the converter baked its preprocessing in), the speech bos. false with llama.cpp's error.
fn cbx_set_input(k: NamedGen&, c: context::Context&, m: model::Model&, text: const u8[:], voice: const u8[:], seed: u32, seq: i64 = 0,
                 lang: const u8[:] = "") -> bool {
    cbx_prompt.clear();
    cbx_codes.clear();
    cbx_pcm.clear();
    cbx_seq = seq;
    cbx_speech_base = -1;
    for id in vocab::n_tokens() { if vocab::token_text(id) == "<|speech_0|>" { cbx_speech_base = id as! i32; break; } }
    if cbx_speech_base < 0 {
        write_stderr("mtmd_helper_gen_audio: fused speech tokens not found in vocab\n");
        return false;
    }
    // multilingual: the learned position tables
    cbx_mtl = cbx_has(k, "a.gen.t3.text_pos_emb");
    if cbx_mtl {
        cbx_text_pos = kokoro_read_any(k, "a.gen.t3.text_pos_emb");
        cbx_speech_pos = kokoro_read_any(k, "a.gen.t3.speech_pos_emb");
    }
    sampler::mt_seed(cbx_rng, sampler::rng_seed(seed));
    if cbx_mtl {
        // the unconditioned sequence lives half a sequence space away from the conditioned one
        let n_seq_max = c.n_seq_max;
        cbx_seq_uncond = n_seq_max / 2 + seq;
        if !m.hp.classifier_free_guidance || seq >= n_seq_max / 2 {
            write_stderr(str("mtmd_helper_gen_audio: multilingual chatterbox needs a backbone with classifier_free_guidance and a paired cfg sequence ",
                             "(n_seq_max = ", n_seq_max, ", seq_id = ", seq, ")\n"));
            return false;
        }
    }
    context::seq_rm(c, seq, 0, -1);
    if cbx_mtl { context::seq_rm(c, cbx_seq_uncond, 0, -1); }
    // a voice's tensors, or the speaker clip's encoding
    let from_clip = voice.len == 0 && cbx_spk_rows.len > 0;
    guard voice.len > 0 || from_clip else {
        write_stderr("mtmd_helper_gen_audio: chatterbox requires a speaker reference or a voice\n");
        return false;
    }
    cbx_ref_tokens.clear();
    cbx_ref_feat.clear();
    cbx_ref_spk.clear();
    if from_clip {
        cbx_prompt.append(cbx_spk_rows);
        cbx_ref_tokens.append(cbx_spk_tokens);
        cbx_ref_feat.append(cbx_spk_feat);
        cbx_ref_spk.append(cbx_spk_xvec);
    } else {
        let ids = kokoro_read_any(k, str("voice.", voice, ".ref_tokens"));
        for v in ids { cbx_ref_tokens.push(v as i32); }
        cbx_ref_feat.append(kokoro_read_any(k, str("voice.", voice, ".ref_feat")));
        cbx_ref_spk.append(kokoro_read_any(k, str("voice.", voice, ".ref_spk")));
        cbx_prompt.append(kokoro_read_any(k, str("voice.", voice)));
    }
    // the text as it is (the converter baked its preprocessing in); the multilingual one after its language tag
    var txt: u8[>..] = [];
    if cbx_mtl && lang.len > 0 {
        txt.push('[');
        for ch in lang { txt.push(to_lower(ch)); }
        txt.push(']');
    }
    txt.append(text);
    var toks: i32[>..] = [];
    vocab::tokenize(txt, false, true, toks);
    if toks.len < 1 {
        write_stderr("mtmd_helper_gen_audio: tokenization failed\n");
        return false;
    }
    let n_e = m.hp.n_embd as i64;
    if cbx_mtl {
        // only the multilingual prompt wraps the text in start and stop tokens
        var wrapped: i32[>..] = [CBX_TEXT_START];
        wrapped.append(toks);
        wrapped.push(CBX_TEXT_STOP);
        toks.clear();
        toks.append(wrapped);
        if toks.len > cbx_text_pos.len / n_e {
            write_stderr(str("mtmd_helper_gen_audio: prompt too long (", toks.len, " tokens, max ", cbx_text_pos.len / n_e, ")\n"));
            return false;
        }
    }
    let text0 = cbx_prompt.len / n_e;
    for t, i in toks {
        cbx_tok_row(m, t, cbx_prompt);
        if cbx_mtl { cbx_add_pos(cbx_prompt[(text0 + i) * n_e..(text0 + i + 1) * n_e], cbx_text_pos, i); }
    }
    // the speech bos opens the stream
    cbx_tok_row(m, vocab::special_bos_id, cbx_prompt);
    if cbx_mtl { cbx_add_pos(cbx_prompt[cbx_prompt.len - n_e..], cbx_speech_pos, 0); }
    cbx_ar_idx = 1;
    cbx_n_prompt = cbx_prompt.len / n_e;
    cbx_uncond.clear();
    if cbx_mtl {
        // the unconditioned prompt: the text rows zero, with their learned positions
        cbx_uncond.append(cbx_prompt);
        for i in toks.len {
            let r = cbx_uncond[(text0 + i) * n_e..(text0 + i + 1) * n_e];
            for j in n_e { r[j] = 0.0; }
            cbx_add_pos(r, cbx_text_pos, i);
        }
    }
    cbx_prompt_pos = 0;
    cbx_pos = 0;
    return true;
}

// step_prompt: the prompt's rows through the talker, n_batch at a time, positions from 0;
// the last one's logits. The rows left.
fn cbx_step_prompt(c: context::Context&, m: model::Model&, n_batch: i64, logits: f32[>..]&) -> i64 {
    // the multilingual unconditioned prompt follows the conditioned one
    let n_total = if cbx_mtl { 2 * cbx_n_prompt } else { cbx_n_prompt };
    guard cbx_prompt_pos < n_total else { return 0; }
    let uncond = cbx_prompt_pos >= cbx_n_prompt;
    let p0 = if uncond { cbx_prompt_pos - cbx_n_prompt } else { cbx_prompt_pos };
    let n = min(n_batch, cbx_n_prompt - p0);
    let last = p0 + n == cbx_n_prompt;
    let n_e = m.hp.n_embd as i64;
    var pos: i64[>..] = [];
    for i in n { pos.push(p0 + i); }
    let rows = if uncond { cbx_uncond[p0 * n_e..(p0 + n) * n_e] } else { cbx_prompt[p0 * n_e..(p0 + n) * n_e] };
    context::decode_embd(c, m, rows, pos, if uncond { cbx_seq_uncond } else { cbx_seq }, logits, c.n_ubatch, true, [], last);
    cbx_prompt_pos += n;
    if last && cbx_mtl {
        if !uncond {
            cbx_cond_logits.clear();
            cbx_cond_logits.append(logits);
        } else {
            cbx_cfg_apply(logits);
        }
    }
    if cbx_prompt_pos >= n_total {
        cbx_pos = cbx_n_prompt;
        cbx_prompt.clear();
        cbx_uncond.clear();
        return 0;
    }
    return n_total - cbx_prompt_pos;
}

// step_gen: the token sampled; false at the end of speech (an end of generation, or 1000 codes).
// A speech token's code kept, its row decoded for the next logits.
fn cbx_step_gen(c: context::Context&, m: model::Model&, sampled: i32, logits: f32[>..]&) -> bool {
    let n_e = m.hp.n_embd as i64;
    // the multilingual speech positions end the stream too
    if vocab::is_eog(sampled) || cbx_codes.len >= CBX_MAX_NEW_TOKENS || (cbx_mtl && cbx_ar_idx >= cbx_speech_pos.len / n_e) { return false; }
    if sampled >= cbx_speech_base && sampled - cbx_speech_base < 6561 { cbx_codes.push(sampled - cbx_speech_base); }
    var e: f32[>..] = [];
    cbx_tok_row(m, sampled, e);
    if cbx_mtl {
        // the token's row and its learned speech position
        cbx_add_pos(e, cbx_speech_pos, cbx_ar_idx);
        cbx_ar_idx++;
    }
    var pos: i64[>..] = [cbx_pos];
    context::decode_embd(c, m, e, pos, cbx_seq, logits, c.n_ubatch, true);
    if cbx_mtl {
        // the guidance: the token feeds both sequences
        cbx_cond_logits.clear();
        cbx_cond_logits.append(logits);
        context::decode_embd(c, m, e, pos, cbx_seq_uncond, logits, c.n_ubatch, true);
        cbx_cfg_apply(logits);
    }
    cbx_pos++;
    return true;
}

// flush_gen_wav: Turbo's silence tail of 3 tokens, then one GEN_WAV over the utterance.
fn cbx_flush(k: NamedGen&, fa: bool) -> bool {
    guard cbx_codes.len > 0 else { return true; }
    if !cbx_mtl { for _ in 3 { cbx_codes.push(4299); } }
    if !cbx_gen_wav(k, fa, cbx_codes, cbx_ref_tokens, cbx_ref_feat, cbx_ref_spk, cbx_rng, cbx_pcm) {
        write_stderr("mtmd_helper_gen_audio: gen_wav decode failed\n");
        return false;
    }
    cbx_codes.clear();
    return true;
}
