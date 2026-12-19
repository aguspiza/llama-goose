// The op that reads each weight, by its name in the GGUF, as llama.cpp's
// LLM_TENSOR_INFOS gives it (with LLM_TENSOR_NAMES): the loader asks each
// device whether it runs that op on the weight to pick its buffer type.
// One list per op; %d stands for a number (a layer, a block).
// port-of: src/llama-arch.cpp (LLM_TENSOR_INFOS)
import std;
namespace llama;

// The ops llama_model_loader's weight_buft_supported knows (GGML_OP_*), and
// ADD_ID, which a bias of an experts' weight takes.
enum WeightOp { None, GetRows, SetRows, MulMat, MulMatId, Add, AddId, Mul, Div, Rope, SsmConv, SsmScan, RwkvWkv6, Im2col, Scale }

let NONE_TENSORS = [
    "dec.blk.%d.cross_attn_rel_b", "masked_embd_centroids", "masked_embd_ordering",
];
let GET_ROWS_TENSORS = [
    "token_embd", "position_embd", "token_types", "blk.%d.attn_compressor_ape", "value_embd",
    "dec.blk.%d.attn_rel_b", "enc.blk.%d.attn_rel_b", "per_layer_token_embd", "blk.%d.indexer_compressor_ape",
    "blk.%d.ffn_gate_tid2eid", "blk.%d.nextn.embed_tokens", "blk.%d.ffn_exp_embd", "markov_w1", "mask_embd",
    "selector_predecessor", "selector_successor",
];
let SET_ROWS_TENSORS = [
    "d2t",
];
let MUL_MAT_TENSORS = [
    "token_embd_proj", "output", "cls", "cls.output", "decision.proj_memory", "decision.proj_question",
    "decision.proj_option_question", "decision.proj_global", "decision.proj_option_context",
    "decision.proj_option_lexical", "decision.scorer", "decision.scorer_out", "decision.key", "decision.query",
    "decision.option_mlp", "decision.query_mlp", "dense_2", "dense_3", "output_res_query", "blk.%d.attn_q",
    "blk.%d.attn_k", "blk.%d.attn_v", "blk.%d.attn_qkv", "blk.%d.attn_output", "blk.%d.attn_gate",
    "blk.%d.attn_rel", "blk.%d.attn_rel_bias", "blk.%d.attn_sink_proj", "blk.%d.attn_k_conv_proj",
    "blk.%d.attn_v_conv_proj", "blk.%d.attn_res_query", "blk.%d.ffn_gate", "blk.%d.ffn_down", "blk.%d.ffn_up",
    "blk.%d.ffn_down_shexp", "blk.%d.ffn_gate_shexp", "blk.%d.ffn_up_shexp", "blk.%d.attn_q_a", "blk.%d.attn_q_b",
    "blk.%d.attn_kv_a_mqa", "blk.%d.attn_kv_b", "blk.%d.attn_kv", "blk.%d.attn_output_a", "blk.%d.attn_output_b",
    "output_hc_fn", "output_hc_down", "output_hc_up", "blk.%d.hc_attn_fn", "blk.%d.hc_ffn_fn",
    "blk.%d.hc_attn_down", "blk.%d.hc_attn_up", "blk.%d.hc_attn_inject", "blk.%d.hc_ffn_down", "blk.%d.hc_ffn_up",
    "blk.%d.hc_ffn_inject", "blk.%d.hc_attn_down_inject", "blk.%d.hc_ffn_down_inject", "blk.%d.attn_qkv_gate",
    "blk.%d.ssm_beta_alpha", "blk.%d.ple_key", "blk.%d.ple_value", "blk.%d.ple_conv1d", "blk.%d.attn_compressor_kv",
    "blk.%d.attn_compressor_gate", "blk.%d.attn_k_b", "blk.%d.attn_v_b", "dec.blk.%d.attn_q", "dec.blk.%d.attn_k",
    "dec.blk.%d.attn_v", "dec.blk.%d.attn_o", "dec.blk.%d.cross_attn_q", "dec.blk.%d.cross_attn_k",
    "dec.blk.%d.cross_attn_v", "dec.blk.%d.cross_attn_o", "dec.blk.%d.ffn_gate", "dec.blk.%d.ffn_down",
    "dec.blk.%d.ffn_up", "enc.blk.%d.attn_q", "enc.blk.%d.attn_k", "enc.blk.%d.attn_v", "enc.blk.%d.attn_o",
    "enc.blk.%d.ffn_gate", "enc.blk.%d.ffn_down", "enc.blk.%d.ffn_up", "blk.%d.ffn_gate_inp_shexp",
    "blk.%d.ffn_gate_inp", "blk.%d.ssm_in", "blk.%d.ssm_x", "blk.%d.ssm_dt", "blk.%d.ssm_out", "blk.%d.ssm_alpha",
    "blk.%d.ssm_ba", "blk.%d.time_mix_w1", "blk.%d.time_mix_w2", "blk.%d.time_mix_a1", "blk.%d.time_mix_a2",
    "blk.%d.time_mix_v1", "blk.%d.time_mix_v2", "blk.%d.time_mix_g1", "blk.%d.time_mix_g2",
    "blk.%d.time_mix_decay_w1", "blk.%d.time_mix_decay_w2", "blk.%d.time_mix_key", "blk.%d.time_mix_value",
    "blk.%d.time_mix_receptance", "blk.%d.time_mix_gate", "blk.%d.time_mix_output", "blk.%d.channel_mix_key",
    "blk.%d.channel_mix_receptance", "blk.%d.channel_mix_value", "blk.%d.ssm_f_a", "blk.%d.ssm_f_b",
    "blk.%d.ssm_beta", "blk.%d.ssm_rda", "blk.%d.ssm_g_a", "blk.%d.ssm_g", "blk.%d.ffn_routed_down",
    "blk.%d.ffn_routed_up", "blk.%d.attn_ve_gate", "blk.%d.mudd_down", "blk.%d.mudd_up", "blk.%d.ssm_g_b",
    "blk.%d.ffn_norm_ada_down", "blk.%d.ffn_norm_ada_up", "per_layer_model_proj", "altup_proj", "altup_unembd_proj",
    "blk.%d.inp_gate", "blk.%d.proj", "blk.%d.altup_correct_coef", "blk.%d.altup_predict_coef",
    "blk.%d.altup_router", "blk.%d.laurel_l", "blk.%d.laurel_r", "posnet.%d.attn_q", "posnet.%d.attn_k",
    "posnet.%d.attn_v", "posnet.%d.attn_output", "convnext.%d.pw1", "convnext.%d.pw2", "blk.%d.shortconv.in_proj",
    "blk.%d.shortconv.out_proj", "blk.%d.vis_attn_qkv", "blk.%d.vis_attn_output", "blk.%d.vis_gate",
    "blk.%d.vis_down", "blk.%d.vis_up", "blk.%d.indexer.proj", "blk.%d.indexer.attn_k", "blk.%d.indexer.attn_q_b",
    "blk.%d.indexer.q_proj", "blk.%d.indexer.k_proj", "blk.%d.indexer_compressor_kv",
    "blk.%d.indexer_compressor_gate", "blk.%d.indexer_compressor_value", "nextn.pre_projection",
    "nextn.post_projection", "blk.%d.nextn.eh_proj", "blk.%d.nextn.shared_head_head", "blk.%d.nextn.hc_head_down",
    "blk.%d.nextn.hc_head_up", "blk.%d.ffn_latent_down", "blk.%d.ffn_latent_up", "blk.%d.ffn_res_query",
    "blk.%d.loop_msg_query", "blk.%d.loop_q_ctrl_down", "blk.%d.loop_q_ctrl_gain", "blk.%d.loop_q_ctrl_forget",
    "blk.%d.loop_k_ctrl_down", "blk.%d.loop_k_ctrl_gain", "blk.%d.loop_k_ctrl_forget", "blk.%d.loop_v_ctrl_down",
    "blk.%d.loop_v_ctrl_gain", "blk.%d.loop_v_ctrl_forget", "blk.%d.loop_ffn_ctrl_down",
    "blk.%d.loop_ffn_ctrl_gain", "blk.%d.loop_ffn_ctrl_forget", "depth_mem_state_write", "depth_mem_meta_write",
    "depth_mem_entry_bias", "depth_mem_query", "depth_mem_key", "depth_mem_value", "depth_mem_out",
    "depth_mem_route_state", "depth_mem_route_retr", "depth_mem_route_diff", "depth_mem_route_hist",
    "depth_mem_route", "depth_mem_stream_gate", "cont_hidden_state", "cont_hidden_retr", "cont_hidden_diff",
    "cont_hidden_route", "cont_hidden", "cont_output", "hc_head_read", "blk.%d.hc_moe_read", "blk.%d.hc_attn_mix",
    "blk.%d.hc_attn_read", "blk.%d.hc_attn_write", "blk.%d.hc_ffn_mix", "blk.%d.hc_ffn_read", "blk.%d.hc_ffn_write",
    "blk.%d.attn_pass_lora_down", "blk.%d.attn_pass_lora_up", "fc", "markov_w2", "conf_proj", "joint_proj",
    "markov_ctx_mix", "blk.%d.engram_kv", "blk.%d.attn_conv_proj", "blk.%d.ffn_conv_proj", "selector_hidden",
    "blk.%d.ctx_mix", "blk.%d.attn_k_ctx", "blk.%d.attn_v_ctx", "lilicorr.token_proj", "lilicorr.pass_hidden_proj",
    "lilicorr.context_proj", "lilicorr.layers.%d.attn.in_proj", "lilicorr.factor_input_proj", "lilicorr.out_head",
    "lilicorr.in_head", "lilicorr.anchor_out_head", "blk.%d.cca_conv_grp", "blk.%d.ffn_router_fc1",
    "blk.%d.ffn_router_fc2", "blk.%d.ffn_router_out", "blk.%d.attn_v_gate",
];
let MUL_MAT_ID_TENSORS = [
    "blk.%d.ffn_down_exps", "blk.%d.ffn_gate_exps", "blk.%d.ffn_up_exps", "blk.%d.ffn_gate_up_exps",
    "blk.%d.ffn_down_chexps", "blk.%d.ffn_gate_chexps", "blk.%d.ffn_up_chexps", "blk.%d.attn_v_exps",
];
let ADD_TENSORS = [
    "hrm.z_l_init", "output_hc_base", "blk.%d.hc_attn_base", "blk.%d.hc_ffn_base", "blk.%d.time_mix_lerp_w",
    "blk.%d.time_mix_lerp_k", "blk.%d.time_mix_lerp_v", "blk.%d.time_mix_lerp_r", "blk.%d.time_mix_lerp_g",
    "blk.%d.time_mix_lerp_fused", "blk.%d.time_mix_decay", "blk.%d.time_mix_w0", "blk.%d.time_mix_a0",
    "blk.%d.time_mix_v0", "blk.%d.exp_probs_b", "blk.%d.exp_probs_b_vl", "stream_embd", "blk.%d.engram_kv_b",
    "blk.%d.engram_hc_scale", "lilicorr.slot_embedding", "lilicorr.rank_embedding", "lilicorr.attention_bias",
];
let MUL_TENSORS = [
    "token_embd_norm", "cls.norm", "decision.hidden_norm", "decision.option_summary_norm", "decision.field_norm",
    "decision.option_norm", "decision.scales", "decision.query_norm", "output_norm", "dec.output_norm",
    "enc.output_norm", "blk.%d.attn_resid_alpha", "blk.%d.attn_resid_beta", "blk.%d.attn_q_clip",
    "blk.%d.attn_rel_clip", "blk.%d.attn_q_inp_norm", "blk.%d.attn_k_inp_norm", "blk.%d.attn_v_inp_norm",
    "blk.%d.attn_kv_a_norm", "output_hc_scale", "output_hc_norm", "blk.%d.hc_attn_scale", "blk.%d.hc_ffn_scale",
    "blk.%d.hc_attn_norm", "blk.%d.hc_ffn_norm", "blk.%d.ple_norm_key", "blk.%d.ple_norm_query",
    "blk.%d.ple_norm_conv", "blk.%d.attn_compressor_norm", "blk.%d.attn_ssmax", "blk.%d.ssm_dt_norm",
    "blk.%d.ssm_b_norm", "blk.%d.ssm_c_norm", "blk.%d.ssm_d", "blk.%d.ssm_norm", "blk.%d.ssm_conv1d_q",
    "blk.%d.ssm_conv1d_k", "blk.%d.ssm_conv1d_v", "blk.%d.attn_res_score", "blk.%d.ffn_res_score",
    "output_res_score", "blk.%d.ffn_routed_norm", "blk.%d.attn_xsa_alpha", "blk.%d.attn_resid_scale",
    "blk.%d.ffn_resid_scale", "blk.%d.time_mix_lerp_x", "blk.%d.time_mix_ln", "blk.%d.channel_mix_lerp_k",
    "blk.%d.channel_mix_lerp_r", "blk.%d.time_mix_k_k", "blk.%d.time_mix_k_a", "blk.%d.time_mix_r_k",
    "blk.%d.attn_norm", "blk.%d.attn_norm_2", "blk.%d.attn_output_norm", "blk.%d.post_attention_norm",
    "blk.%d.ffn_norm", "blk.%d.pre_ffw_norm_2", "blk.%d.post_ffw_norm_1", "blk.%d.post_ffw_norm_2",
    "blk.%d.post_ffw_norm", "blk.%d.ffn_norm_exps", "blk.%d.attn_q_norm", "blk.%d.attn_k_norm",
    "blk.%d.layer_output_norm", "blk.%d.layer_output_scale", "blk.%d.attn_vres_lambda", "blk.%d.attn_q_a_norm",
    "blk.%d.attn_sub_norm", "blk.%d.ffn_sub_norm", "dec.blk.%d.attn_norm", "dec.blk.%d.cross_attn_norm",
    "dec.blk.%d.cross_attn_norm_kv", "dec.blk.%d.cross_attn_q_norm", "dec.blk.%d.cross_attn_k_norm",
    "dec.blk.%d.ffn_norm", "enc.blk.%d.attn_norm", "enc.blk.%d.ffn_norm", "per_layer_proj_norm", "blk.%d.post_norm",
    "blk.%d.altup_correct_scale", "blk.%d.altup_router_norm", "blk.%d.laurel_post_norm", "posnet.%d.norm",
    "posnet.%d.norm1", "posnet.%d.norm2", "posnet.%d.attn_norm", "convnext.%d.norm", "convnext.%d.gamma",
    "blk.%d.indexer.k_norm", "blk.%d.indexer.q_norm", "blk.%d.indexer.ssmax", "blk.%d.indexer_compressor_norm",
    "blk.%d.nextn.enorm", "blk.%d.nextn.hnorm", "blk.%d.nextn.shared_head_norm", "blk.%d.nextn.hc_head_norm",
    "blk.%d.attn_pass_gate", "blk.%d.ffn_pre_exp_norm", "blk.%d.ffn_post_exp_norm", "blk.%d.ffn_post_shexp_norm",
    "blk.%d.ffn_resid_alpha", "blk.%d.ffn_resid_beta", "fc_norm", "markov_ctx_norm", "blk.%d.engram_gate",
    "blk.%d.engram_lookup_norm", "blk.%d.engram_pre_gamma", "blk.%d.attn_conv_base", "blk.%d.ffn_conv_base",
    "blk.%d.ctx_norm", "blk.%d.attn_k_ctx_norm", "lilicorr.output_norm", "lilicorr.anchor_norm", "blk.%d.cca_temp",
    "res_scale_in", "blk.%d.attn_res_scale_hs", "blk.%d.ffn_res_scale_hs", "blk.%d.ffn_router_eda",
    "blk.%d.ffn_router_norm",
];
let DIV_TENSORS = [
    "blk.%d.ffn.act",
];
let ROPE_TENSORS = [
    "rope_freqs", "rope_factors_long", "rope_factors_short",
];
let SSM_CONV_TENSORS = [
    "blk.%d.attn_k_conv", "blk.%d.attn_v_conv", "blk.%d.attn_post_conv", "blk.%d.ssm_conv1d",
    "blk.%d.shortconv.conv", "blk.%d.ffn_post_conv",
];
let SSM_SCAN_TENSORS = [
    "blk.%d.ssm_a",
];
let RWKV_WKV6_TENSORS = [
    "blk.%d.time_mix_first",
];
let IM2COL_TENSORS = [
    "conv1d", "posnet.%d.conv1", "posnet.%d.conv2", "convnext.%d.dw",
];
let SCALE_TENSORS = [
    "blk.%d.attn_sinks",
];

// Whether name, with its numbers as %d, is pattern.
fn name_is(name: const u8[:], pattern: const u8[:]) -> bool {
    var i = 0;
    var j = 0;
    while i < name.len && j < pattern.len {
        if pattern[j] == '%' && j + 1 < pattern.len && pattern[j + 1] == 'd' {
            guard name[i] >= '0' && name[i] <= '9' else { return false; }
            while i < name.len && name[i] >= '0' && name[i] <= '9' { i++; }
            j += 2;
        } else {
            guard name[i] == pattern[j] else { return false; }
            i++;
            j++;
        }
    }
    return i == name.len && j == pattern.len;
}

// Whether name is in a list, its op into op.
fn op_of(name: const u8[:], op: WeightOp&) -> bool {
    for p in NONE_TENSORS { if name_is(name, p) { op = WeightOp.None; return true; } }
    for p in GET_ROWS_TENSORS { if name_is(name, p) { op = WeightOp.GetRows; return true; } }
    for p in SET_ROWS_TENSORS { if name_is(name, p) { op = WeightOp.SetRows; return true; } }
    for p in MUL_MAT_TENSORS { if name_is(name, p) { op = WeightOp.MulMat; return true; } }
    for p in MUL_MAT_ID_TENSORS { if name_is(name, p) { op = WeightOp.MulMatId; return true; } }
    for p in ADD_TENSORS { if name_is(name, p) { op = WeightOp.Add; return true; } }
    for p in MUL_TENSORS { if name_is(name, p) { op = WeightOp.Mul; return true; } }
    for p in DIV_TENSORS { if name_is(name, p) { op = WeightOp.Div; return true; } }
    for p in ROPE_TENSORS { if name_is(name, p) { op = WeightOp.Rope; return true; } }
    for p in SSM_CONV_TENSORS { if name_is(name, p) { op = WeightOp.SsmConv; return true; } }
    for p in SSM_SCAN_TENSORS { if name_is(name, p) { op = WeightOp.SsmScan; return true; } }
    for p in RWKV_WKV6_TENSORS { if name_is(name, p) { op = WeightOp.RwkvWkv6; return true; } }
    for p in IM2COL_TENSORS { if name_is(name, p) { op = WeightOp.Im2col; return true; } }
    for p in SCALE_TENSORS { if name_is(name, p) { op = WeightOp.Scale; return true; } }
    return false;
}

// The op of the weight called name (its base, then the base without the
// suffix: .weight, .bias), None for a name not in the lists. Two names
// stand for two tensors each, which the architecture tells apart:
// blk.%d.ssm_a, read by ssm_scan (scan) or else by mul (llama.cpp's
// LLM_TENSOR_SSM_A, SSM_A_NOSCAN), and blk.%d.indexer_compressor_ape, added
// (kpool_ape: glm5-next's INDEXER_KPOOL_APE) or else read by get_rows. A
// bias is added, by add_id when its weight is an experts' (the loader's rule).
fn tensor_op(name: const u8[:], scan: bool, kpool_ape: bool) -> WeightOp {
    // the base's length: the name's, or up to its suffix
    var cut = name.len;
    var o = WeightOp.None;
    if !op_of(name, o) {
        cut = name.len - 1;
        while cut >= 0 && name[cut] != '.' { cut--; }
        guard cut > 0 && op_of(name[..cut], o) else { return WeightOp.None; }
    }
    if name_is(name[..cut], "blk.%d.ssm_a") && !scan { o = WeightOp.Mul; }
    if name_is(name[..cut], "blk.%d.indexer_compressor_ape") && kpool_ape { o = WeightOp.Add; }
    if cut < name.len && name[cut + 1..] == "bias" { o = if o == WeightOp.MulMatId { WeightOp.AddId } else { WeightOp.Add }; }
    return o;
}
