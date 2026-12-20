// llama.cpp's quantization (llama_model_quantize): a model's tensors, in the
// order of their names, converted to the type the file type (Q4_K_M, ...)
// picks for each (or kept), and written to a new GGUF file with the
// metadata of the first. The numbers themselves are in quant.c. Searching
// types for a target size (--target-bpw, --target-size, target_bpw_type) is
// not ported yet. The loader's log of the metadata is here too, which only
// llama-quantize prints in this port.
// port-of: src/llama-quant.cpp (but target_bpw_type), src/llama-quant.h, src/llama-impl.cpp (gguf_kv_to_str, llama_format_tensor_shape; the rest is the port's own logging)
import std;
import os;
import ffi;
import binary;
import exception;
import ggml from "../ggml";
import ggml.gguf;
import platform from "./platform";
import .unicode;
import .ecma_regex;
import .split;
import .model;
namespace quant;

// llama_ftype
let FT_ALL_F32 = 0;
let FT_F16 = 1;
let FT_Q4_0 = 2;
let FT_Q4_1 = 3;
let FT_Q8_0 = 7;
let FT_Q5_0 = 8;
let FT_Q5_1 = 9;
let FT_Q2_K = 10;
let FT_Q3_K_S = 11;
let FT_Q3_K_M = 12;
let FT_Q3_K_L = 13;
let FT_Q4_K_S = 14;
let FT_Q4_K_M = 15;
let FT_Q5_K_S = 16;
let FT_Q5_K_M = 17;
let FT_Q6_K = 18;
let FT_IQ2_XXS = 19;
let FT_IQ2_XS = 20;
let FT_Q2_K_S = 21;
let FT_IQ3_XS = 22;
let FT_IQ3_XXS = 23;
let FT_IQ1_S = 24;
let FT_IQ4_NL = 25;
let FT_IQ3_S = 26;
let FT_IQ3_M = 27;
let FT_IQ2_S = 28;
let FT_IQ2_M = 29;
let FT_IQ4_XS = 30;
let FT_IQ1_M = 31;
let FT_BF16 = 32;
let FT_TQ1_0 = 36;
let FT_TQ2_0 = 37;
let FT_MXFP4_MOE = 38;
let FT_Q1_0 = 40;
let FT_Q2_0 = 41;
let FT_PTQ1_0 = 143;

// ggml_type
let T_F32: i32 = 0;
let T_F16: i32 = 1;
let T_Q4_0: i32 = 2;
let T_Q4_1: i32 = 3;
let T_Q5_0: i32 = 6;
let T_Q5_1: i32 = 7;
let T_Q8_0: i32 = 8;
let T_Q2_K: i32 = 10;
let T_Q3_K: i32 = 11;
let T_Q4_K: i32 = 12;
let T_Q5_K: i32 = 13;
let T_Q6_K: i32 = 14;
let T_IQ2_XXS: i32 = 16;
let T_IQ2_XS: i32 = 17;
let T_IQ3_XXS: i32 = 18;
let T_IQ1_S: i32 = 19;
let T_IQ4_NL: i32 = 20;
let T_IQ3_S: i32 = 21;
let T_IQ2_S: i32 = 22;
let T_IQ4_XS: i32 = 23;
let T_IQ1_M: i32 = 29;
let T_BF16: i32 = 30;
let T_TQ1_0: i32 = 34;
let T_TQ2_0: i32 = 35;
let T_MXFP4: i32 = 39;
let T_Q1_0: i32 = 41;
let T_Q2_0: i32 = 42;
let T_F8_E4M3: i32 = 43;
let T_PTQ1_0: i32 = 143;
let T_COUNT: i32 = 144;

let GGML_QNT_VERSION: u32 = 2;
let GGUF_DEFAULT_ALIGNMENT = 32;

// The numbers of a tensor (quant.c): read from fin at offset, quantized and
// written to fout; the bytes written, or below 0 (-1 invalid, -2 read, -3 write).
extern fn quantize_tensor(fin: u64, offset: i64, src_type: i32, ne0: i64, ne1: i64, ne2: i64, ne3: i64, typ: i32, fout: u64,
                          imatrix: const f32[:], nthread: i32, max_buf_size: i64) -> i64 = "lg_quantize_tensor";
extern fn c_hardware_concurrency() -> i64 = "lg_hardware_concurrency";

// llama_model_quantize_params
struct Params {
    nthread: i64 = 0,
    ftype: i64 = FT_Q8_0,
    output_tensor_type: i32 = T_COUNT,
    token_embedding_type: i32 = T_COUNT,
    allow_requantize: bool = false,
    quantize_output_tensor: bool = true,
    only_copy: bool = false,
    pure: bool = false,
    keep_split: bool = false,
    dry_run: bool = false,
    max_buf_size: i64 = 8589934592,
}

var params = Params { .. };

// The imatrix (params.imatrix): each entry's name and values; the counts of
// the activations and statistics llama-quantize passes too (only
// target_bpw_type reads them), -1 for none.
var imatrix_names: u8[>..] = [];
var imatrix_name_end: i64[>..] = [];
var imatrix_values: f32[>..] = [];
var imatrix_value_end: i64[>..] = [];
var n_activations = -1;
var n_statistics = -1;

fn add_imatrix(name: const u8[:], values: const f32[:]) {
    imatrix_names.append(name);
    imatrix_name_end.push(imatrix_names.len);
    imatrix_values.append(values);
    imatrix_value_end.push(imatrix_values.len);
}

fn imatrix_find(name: const u8[:]) -> i64 {
    for i in imatrix_name_end.len {
        let from = if i == 0 { 0 } else { imatrix_name_end[i - 1] };
        if imatrix_names[from..imatrix_name_end[i]] == name { return i; }
    }
    return -1;
}

fn imatrix_of(i: i64) -> const f32[:] {
    let from = if i == 0 { 0 } else { imatrix_value_end[i - 1] };
    return imatrix_values[from..imatrix_value_end[i]];
}

// --override-kv (params.kv_overrides): key, kind (0 int, 1 float, 2 bool, 3 str) and value
var kv_keys: u8[>..] = [];
var kv_key_end: i64[>..] = [];
var kv_kinds: i64[>..] = [];
var kv_ints: i64[>..] = [];
var kv_floats: f64[>..] = [];
var kv_strs: u8[>..] = [];
var kv_str_end: i64[>..] = [];

fn add_kv_override(key: const u8[:], kind: i64, i: i64, f: f64, s: const u8[:]) {
    kv_keys.append(key);
    kv_key_end.push(kv_keys.len);
    kv_kinds.push(kind);
    kv_ints.push(i);
    kv_floats.push(f);
    kv_strs.append(s);
    kv_str_end.push(kv_strs.len);
}

// --tensor-type (params.tt_overrides): a regex of the tensors' names and its type
var tt_patterns: u8[>..] = [];
var tt_pattern_end: i64[>..] = [];
var tt_types: i32[>..] = [];

fn add_tensor_type(pattern: const u8[:], typ: i32) {
    tt_patterns.append(pattern);
    tt_pattern_end.push(tt_patterns.len);
    tt_types.push(typ);
}

// --prune-layers, sorted and each once
var prune_layers: i64[>..] = [];

fn slice_of(buf: const u8[:], ends: const i64[:], i: i64) -> const u8[:] {
    let from = if i == 0 { 0 } else { ends[i - 1] };
    return buf[from..ends[i]];
}

// An error of the quantization: its what(), which llama_model_quantize prints.
struct Fail {}
var err: u8[>..] = [];

fn fail(msg: const u8[:]) {
    err.clear();
    err.append(msg);
    exception::throw(Fail {});
}

fn log(s: const u8[:]) { write_stderr(s); }

fn type_name(t: i32) -> u8[>..] { ffi::cstr(ggml::type_name(t)) }

// printf's %*s: right-aligned in width w, left-aligned for -w
fn padw(out: u8[>..]&, w: i64, s: const u8[:]) {
    if w < 0 { out.append(s); }
    for k in max(0, abs(w) - s.len) { out.push(' '); }
    if w > 0 { out.append(s); }
}

fn fmt2(out: u8[>..]&, v: f64) { number_fmt(out, 0, 2, v); }

// "%*.*f"
fn number_fmt(out: u8[>..]&, width: i64, prec: i64, v: f64) {
    var buf: u8[64] = [0; 64];
    let n = c_fmt_f(buf[..], width, prec, v);
    out.append(buf[..n]);
}
extern fn c_fmt_f(out: u8[:], width: i64, prec: i64, v: f64) -> i64 = "lg_q_fmt_f";

//
// the loader's log of the metadata (llama_model_loader's constructor)
//

// std::to_string of a gguf value of type t at p
fn data_to_str(out: u8[>..]&, t: i32, p: u64, i: i64) {
    let size = match t { 0, 1, 7 => 1, 2, 3 => 2, 4, 5, 6 => 4, 10, 11, 12 => 8, _ => 0 };
    guard size > 0 else { format(out, "unknown type ", t); return; };
    let b = ffi::bytes(p + (i * size) as! u64, size);
    match t {
        0 => format(out, b[0]),
        1 => format(out, b[0] as! i8),
        2 => { let v, _ = binary::read_u16le(b, 0); format(out, v); },
        3 => { let v, _ = binary::read_i16le(b, 0); format(out, v); },
        4 => { let v, _ = binary::read_u32le(b, 0); format(out, v); },
        5 => { let v, _ = binary::read_i32le(b, 0); format(out, v); },
        10 => { let v, _ = binary::read_u64le(b, 0); format(out, v); },
        11 => { let v, _ = binary::read_i64le(b, 0); format(out, v); },
        6 => { let v, _ = binary::read_f32le(b, 0); number_fmt(out, 0, 6, v); },
        12 => { let v, _ = binary::read_f64le(b, 0); number_fmt(out, 0, 6, v); },
        _ => out.append(if b[0] != 0 { "true" } else { "false" }),
    }
}

// gguf_kv_to_str: an array's first elements while the text is at most max_len
fn kv_to_str(meta: gguf::Ctx, i: i64, max_len: i64, out: u8[>..]&) {
    let t = gguf::get_kv_type(meta, i);
    if t == gguf::STRING { gguf::get_val_str(meta, i, out); return; }
    if t != gguf::ARRAY { data_to_str(out, t, gguf::get_val_data(meta, i), 0); return; }
    let at = gguf::get_arr_type(meta, i);
    let n = gguf::get_arr_n(meta, i);
    let data = if at == gguf::STRING { 0 } else { gguf::get_arr_data(meta, i) };
    out.push('[');
    var j = 0;
    var s: u8[>..] = [];
    while j < n && out.len <= max_len {
        if j > 0 { out.append(", "); }
        if at == gguf::STRING {
            s.clear();
            gguf::get_arr_str(meta, i, j, s);
            out.push('"');
            for c in s {
                if c == '\\' || c == '"' { out.push('\\'); }
                out.push(c);
            }
            out.push('"');
        } else if at == gguf::ARRAY {
            out.append("???");
        } else {
            data_to_str(out, at, data, j);
        }
        j++;
    }
    if j == n { out.push(']'); }
}

fn gguf_type_name(t: i32) -> u8[>..] { ffi::cstr(gguf::type_name(t)) }

// llama_model_loader's "loaded meta data" line, its dump of the keys and
// values, and the count of tensors of each type
fn log_meta(meta: gguf::Ctx, path: const u8[:]) {
    let n_kv = gguf::get_n_kv(meta);
    let n_tensors = gguf::get_n_tensors(meta);
    let fver = gguf::get_version(meta);
    let vname = match fver { 1 => "GGUF V1 (support until nov 2023)", 2 => "GGUF V2", 3 => "GGUF V3 (latest)", _ => "unknown" };
    var o: u8[>..] = [];
    format(o, "llama_model_loader: loaded meta data with ", n_kv, " key-value pairs and ", n_tensors, " tensors from ",
           path, " (version ", vname, ")\n");
    o.append("llama_model_loader: Dumping metadata keys/values. Note: KV overrides do not apply in this output.\n");
    var name: u8[>..] = [];
    var tname: u8[>..] = [];
    var value: u8[>..] = [];
    for i in n_kv {
        name.clear();
        gguf::get_key(meta, i, name);
        let t = gguf::get_kv_type(meta, i);
        tname.clear();
        if t == gguf::ARRAY {
            format(tname, gguf_type_name(t), "[", gguf_type_name(gguf::get_arr_type(meta, i)), ",", gguf::get_arr_n(meta, i), "]");
        } else {
            tname.append(gguf_type_name(t));
        }
        value.clear();
        kv_to_str(meta, i, 40, value);
        if value.len > 40 { value.resize(37, 0); value.append("..."); }
        o.append("llama_model_loader: - kv ");
        format_int(o, i, 10, 3, ' ');
        o.append(": ");
        padw(o, 42, name);
        o.push(' ');
        padw(o, -16, tname);
        o.append(" = ");
        for c in value { if c == '\n' { o.append("\\n"); } else { o.push(c); } }
        o.push('\n');
    }
    // the tensors of each type, by the type's number
    var n_type: i64[64] = [0; 64];
    for k in n_tensors { n_type[gguf::get_tensor_type(meta, k)]++; }
    for t in 64 {
        if n_type[t] == 0 { continue; }
        o.append("llama_model_loader: - type ");
        padw(o, 4, type_name(t as! i32));
        o.append(": ");
        format_int(o, n_type[t], 10, 4, ' ');
        o.append(" tensors\n");
    }
    log(o);
}

// llama_format_tensor_shape: the four dimensions, "%6d" each
fn format_shape(out: u8[>..]&, t: ggml::Tensor) {
    for d in 4 {
        if d > 0 { out.append(", "); }
        format_int(out, ggml::ne(t, d as! i32), 10, 6, ' ');
    }
}

//
// the choice of types
//

enum Category {
    TokenEmbd, AttentionQ, AttentionV, AttentionK, AttentionQkv, AttentionKvB, AttentionOutput, AttentionGate,
    FfnUp, FfnGate, FfnDown, FfnLatent, Output, Other,
}

fn contains(s: const u8[:], sub: const u8[:]) -> bool {
    guard s.len >= sub.len else { return false; }
    for i in s.len - sub.len + 1 { if s[i..i + sub.len] == sub { return true; } }
    return false;
}

fn starts_with(s: const u8[:], p: const u8[:]) -> bool { s.len >= p.len && s[..p.len] == p }

fn is_token_embd(name: const u8[:]) -> bool { name == "token_embd.weight" || name == "per_layer_token_embd.weight" }

fn category_of(name: const u8[:]) -> Category {
    if name == "output.weight" { return Category.Output; }
    if is_token_embd(name) { return Category.TokenEmbd; }
    if contains(name, "attn_qkv.weight") || contains(name, "attn_qkv_gate.weight") { return Category.AttentionQkv; }
    if contains(name, "attn_kv_b.weight") { return Category.AttentionKvB; }
    if contains(name, "attn_v.weight") { return Category.AttentionV; }
    if contains(name, "attn_k.weight") { return Category.AttentionK; }
    if contains(name, "attn_q.weight") { return Category.AttentionQ; }
    if contains(name, "attn_output.weight") { return Category.AttentionOutput; }
    if contains(name, "ffn_up") { return Category.FfnUp; }
    if contains(name, "ffn_gate") { return Category.FfnGate; }
    if contains(name, "ffn_latent") { return Category.FfnLatent; }
    if contains(name, "attn_gate.weight") { return Category.AttentionGate; }
    if contains(name, "ffn_down") { return Category.FfnDown; }
    return Category.Other;
}

fn is_expert(name: const u8[:]) -> bool { contains(name, "_exps.") || contains(name, "_chexps.") }

fn is_attn_v(c: Category) -> bool { c == Category.AttentionV || c == Category.AttentionQkv || c == Category.AttentionKvB }

// The model, as llama_quant_model_from_metadata reads it: what the choice of
// types looks at.
struct Model {
    arch: u8[..64],
    n_layer_all: i64,
    n_expert: i64,
    n_head: i64,
    n_head_kv: i64,
    is_70b: bool,
}

fn n_gqa(m: Model&) -> i64 { if m.n_head_kv == 0 { 0 } else { m.n_head / m.n_head_kv } }

// quantize_state_impl
struct State {
    n_attention_wv: i64 = 0,
    n_ffn_down: i64 = 0,
    n_ffn_gate: i64 = 0,
    n_ffn_up: i64 = 0,
    i_attention_wv: i64 = 0,
    i_ffn_down: i64 = 0,
    i_ffn_gate: i64 = 0,
    i_ffn_up: i64 = 0,
    n_fallback: i64 = 0,
    has_imatrix: bool = false,
    has_tied_embeddings: bool = true,
}

// the regexes of --tensor-type, compiled once
var tt_stack: ecma::Frame[>..<] = [];

// tensor_type_override_for: the type of the first pattern that finds the name, or T_COUNT
fn override_for(name: const u8[:]) -> i32 {
    for k in tt_types.len {
        var insts: ecma::Inst[>..] = [];
        var items: ecma::Item[>..] = [];
        var classes: ecma::Class[>..] = [];
        ecma::compile(unicode::cpts_from_utf8(slice_of(tt_patterns, tt_pattern_end, k)), insts, items, classes);
        let prog = ecma::Prog { insts: insts, items: items, classes: classes };
        let text = unicode::cpts_from_utf8(name);
        let s, e = ecma::search(prog, text, 0, text.len, 0, false, false, tt_stack);
        if s >= 0 { return tt_types[k]; }
    }
    return T_COUNT;
}

// tensor_allows_quantization
fn allows_quantization(m: Model&, t: ggml::Tensor, name: const u8[:]) -> bool {
    if params.only_copy { return false; }
    if ggml::n_dims(t) < 2 { return false; }
    let arch = m.arch[..];
    var q = name.len >= 6 && name[name.len - 6..] == "weight";
    q = q && !contains(name, "_norm.weight");
    q = q && (params.quantize_output_tensor || name != "output.weight");
    q = q && !contains(name, "ffn_gate_inp.weight");
    q = q && !contains(name, "ffn_gate_tid2eid.weight");
    q = q && !contains(name, "engram_gate.weight");
    if arch == "hy_v4_flash" {
        // ggml_add operands
        for s in ["engram_kv_b.weight", "engram_hc_scale.weight", "indexer_compressor_ape.weight"] { q = q && !contains(name, s); }
    }
    q = q && !contains(name, "altup") && !contains(name, "laurel");
    q = q && !contains(name, "per_layer_model_proj");
    if arch == "limite" {
        q = q && !contains(name, "attn_gate.weight") && !contains(name, "attn_ve_gate.weight") && !contains(name, "mudd_");
    }
    if arch == "inkling2" || arch == "inkling2_loop" {
        q = q && !contains(name, "_conv.weight") && !contains(name, "_clip.weight") && !contains(name, "_res_query.weight") &&
            !contains(name, "attn_rel_bias.weight") && !contains(name, ".loop_");
    }
    if arch == "zaya1" { q = q && !contains(name, "ffn_router_") && !contains(name, "cca_conv_grp"); }
    q = q && name != "position_embd.weight" && name != "token_types.weight";
    q = q && !contains(name, "ssm_conv1d") && !contains(name, "shortconv.conv.weight");
    q = q && !contains(name, "conv2d_spatial.weight");
    q = q && !starts_with(name, "a.conv1d.") && !contains(name, "conv_dw") && !starts_with(name, "a.gen.wav.quant.");
    q = q && !contains(name, "indexer.k_proj.weight") && !contains(name, "indexer.q_proj.weight");
    if arch == "metis16" {
        // rfind(prefix, 0) == npos: the name does not start with it
        q = q && !starts_with(name, "depth_mem_") && !starts_with(name, "cont_") && !contains(name, "stream_embd") &&
            !contains(name, "attn_pass_lora") && !contains(name, "ffn_exp_embd") && !contains(name, "hc_");
    }
    if arch == "kimi-k31" {
        q = q && !contains(name, "indexer.attn_q_b") && !contains(name, "indexer.attn_k") && !contains(name, "indexer.proj");
    }
    if arch == "glm5-next" {
        for s in ["hc_", "indexer.attn_q_b", "indexer.attn_k", "indexer.proj", "indexer_compressor_gate", "indexer_compressor_ape",
                  "ssm_f_a.weight", "ssm_f_b.weight", "ssm_g_a.weight", "ssm_g_b.weight", "ssm_beta.weight",
                  "attn_kv_a_mqa.weight", "attn_k_b.weight", "attn_v_b.weight"] {
            q = q && !contains(name, s);
        }
    }
    if arch == "xing4_0" { q = q && !contains(name, "hc_"); }
    if arch == "raon1" {
        // the mHC selectors and the small RDA gate projections
        for s in ["hc_", "ssm_f_a.weight", "ssm_f_b.weight", "ssm_beta.weight", "ssm_rda.weight"] { q = q && !contains(name, s); }
    }
    if arch == "vllm-decision2" { q = q && !starts_with(name, "decision."); }
    for s in ["time_mix_first.weight", "time_mix_w0.weight", "time_mix_w1.weight", "time_mix_w2.weight", "time_mix_v0.weight",
              "time_mix_v1.weight", "time_mix_v2.weight", "time_mix_a0.weight", "time_mix_a1.weight", "time_mix_a2.weight",
              "time_mix_g1.weight", "time_mix_g2.weight", "time_mix_decay_w1.weight", "time_mix_decay_w2.weight",
              "time_mix_lerp_fused.weight", "attn_rel_b.weight", ".position_embd", "sam.pos_embd", "sam.neck.", "sam.net_",
              ".rel_pos", ".patch_embd", ".patch_merger", "a.rvq.codebook", "mm.a.code_embd"] {
        q = q && !contains(name, s);
    }
    return q;
}

// fallback_type_for: the block-size-32 type for one whose blocks do not fit
fn fallback_type_for(t: i32) -> i32 {
    if t == T_IQ1_S || t == T_IQ1_M || t == T_IQ2_XXS || t == T_IQ2_XS || t == T_IQ2_S || t == T_IQ3_XXS || t == T_IQ3_S ||
       t == T_IQ4_XS { return T_IQ4_NL; }
    if t == T_Q2_0 || t == T_Q2_K || t == T_Q3_K || t == T_TQ1_0 || t == T_TQ2_0 || t == T_PTQ1_0 { return T_Q4_0; }
    if t == T_Q4_K { return T_Q5_0; }
    if t == T_Q5_K { return T_Q5_1; }
    if t == T_Q6_K { return T_Q8_0; }
    if ggml::blck_size(t) <= 32 { return T_COUNT; }
    fail(str("no tensor type fallback is defined for type ", type_name(t)));
    return T_COUNT;
}

// tensor_type_fallback: a type whose blocks the rows hold
fn type_fallback(qs: State&, t: ggml::Tensor, name: const u8[:], target: i32) -> i32 {
    let ncols = ggml::ne(t, 0);
    let qk_k = ggml::blck_size(target);
    if ncols % qk_k == 0 { return target; }
    qs.n_fallback++;
    var o: u8[>..] = [];
    o.append("warning: ");
    padw(o, -36, name);
    o.append(" - ncols ");
    format_int(o, ncols, 10, 6, ' ');
    o.append(" not divisible by ");
    format_int(o, qk_k, 10, 3, ' ');
    o.append(" (required for type ");
    padw(o, 7, type_name(target));
    o.append(") ");
    var fb = fallback_type_for(target);
    if fb == T_COUNT || ncols % ggml::blck_size(fb) != 0 {
        o.append("(WARNING: must use F16 due to unusual shape) ");
        fb = T_F16;
    }
    o.append("-> falling back to ");
    padw(o, 7, type_name(fb));
    o.push('\n');
    log(o);
    return fb;
}

fn use_more_bits(i_layer: i64, n_layers: i64) -> bool {
    i_layer < n_layers / 8 || i_layer >= 7 * n_layers / 8 || (i_layer - n_layers / 8) % 3 == 2
}

// layer_info: with experts, the layer from the name ("blk.%d.")
fn layer_info(m: Model&, i_layer: i64, n_layer: i64, name: const u8[:]) -> i64 {
    if m.n_expert <= 1 { return i_layer; }
    // the blocks of a decision head have their own numbering: block N is treated as backbone layer N
    if starts_with(name, "dec.blk.") {
        var j = 8;
        var d: i64 = 0;
        while j < name.len && name[j] >= '0' && name[j] <= '9' { d = d * 10 + (name[j] - '0'); j++; }
        if j > 8 && j < name.len && name[j] == '.' { return d; }
    }
    var ok = starts_with(name, "blk.");
    var i = 4;
    var neg = false;
    if ok && i < name.len && (name[i] == '-' || name[i] == '+') { neg = name[i] == '-'; i++; }
    let d0 = i;
    var v = 0;
    while ok && i < name.len && name[i] >= '0' && name[i] <= '9' { v = v * 10 + (name[i] - '0'); i++; }
    ok = ok && i > d0 && i < name.len && name[i] == '.';
    if !ok { fail(str("Failed to determine layer for tensor ", name)); }
    let il = if neg { -v } else { v };
    if il < 0 || il >= n_layer { fail(str("Bad layer ", il, " for tensor ", name, ". Must be in [0, ", n_layer, ")")); }
    return il;
}

fn bits_per_weight(t: i32) -> f64 { 8.0 * ggml::type_size(t) / ggml::blck_size(t) }

fn ft_in(ft: i64, a: const i64[:]) -> bool { for x in a { if x == ft { return true; } } return false; }

// llama_tensor_get_type_impl: the type for the tensor's category, the file type and the model
fn get_type_impl(qs: State&, m: Model&, new_type0: i32, t: ggml::Tensor, name: const u8[:], ftype: i64, cat: Category) -> i32 {
    var new_type = new_type0;
    let arch = m.arch[..];
    let falcon = arch == "falcon";
    if arch == "glm5-next" && (contains(name, "attn_q_a") || contains(name, "attn_q_b") || contains(name, "nextn.eh_proj")) {
        if new_type != T_F32 && new_type != T_BF16 && new_type != T_F16 { return T_Q8_0; }
    }
    // raon1: at Q6_K and Q8_0 the MLA latent projections keep the source's type
    if arch == "raon1" && (ftype == FT_Q6_K || ftype == FT_Q8_0) &&
       (contains(name, "attn_kv_a_mqa.weight") || contains(name, "attn_k_b.weight") || contains(name, "attn_v_b.weight")) {
        return ggml::tensor_type(t);
    }
    if arch == "muse-spark" && (cat == Category.FfnLatent || cat == Category.AttentionGate) {
        let bpw: f64 = 8.0 * ggml::type_size(new_type) / ggml::blck_size(new_type);
        let bpw_q8: f64 = 8.0 * ggml::type_size(T_Q8_0) / ggml::blck_size(T_Q8_0);
        if ggml::is_quantized(new_type) && bpw < bpw_q8 { new_type = T_Q8_0; }
    }
    if cat == Category.Output || (qs.has_tied_embeddings && cat == Category.TokenEmbd) {
        if params.output_tensor_type < T_COUNT { new_type = params.output_tensor_type; }
        else {
            let nx = ggml::ne(t, 0);
            let qk_k = ggml::blck_size(new_type);
            if ftype == FT_MXFP4_MOE { new_type = T_Q8_0; }
            else if falcon || nx % qk_k != 0 { new_type = T_Q8_0; }
            else if ft_in(ftype, [FT_IQ2_XXS, FT_IQ2_XS, FT_IQ3_XXS, FT_IQ1_S, FT_IQ2_S, FT_IQ2_M, FT_IQ1_M]) { new_type = T_Q5_K; }
            else if new_type != T_Q8_0 { new_type = T_Q6_K; }
        }
    } else if ftype == FT_MXFP4_MOE {
        new_type = if is_expert(name) { T_MXFP4 } else { T_Q8_0 };
    } else if cat == Category.TokenEmbd {
        if params.token_embedding_type < T_COUNT { new_type = params.token_embedding_type; }
        else {
            if ft_in(ftype, [FT_IQ2_XXS, FT_IQ2_XS, FT_IQ1_S, FT_IQ1_M]) { new_type = T_Q2_K; }
            else if ftype == FT_IQ2_S || ftype == FT_IQ2_M { new_type = T_IQ3_S; }
            else if ftype == FT_IQ3_XXS { new_type = T_IQ3_S; }
            else if ft_in(ftype, [FT_TQ1_0, FT_TQ2_0, FT_Q2_0, FT_PTQ1_0]) { new_type = T_Q4_K; }
        }
    } else if ft_in(ftype, [FT_IQ2_XXS, FT_IQ2_XS, FT_IQ1_S, FT_IQ2_S, FT_IQ2_M, FT_IQ1_M]) {
        if is_attn_v(cat) {
            if n_gqa(m) >= 4 || m.n_expert >= 4 { new_type = T_Q4_K; }
            else { new_type = if ftype == FT_IQ2_S || ftype == FT_IQ2_M { T_IQ3_S } else { T_Q2_K }; }
            qs.i_attention_wv++;
        } else if m.n_expert == 8 && cat == Category.AttentionK { new_type = T_Q4_K; }
        else if cat == Category.FfnDown {
            if qs.i_ffn_down < qs.n_ffn_down / 8 {
                new_type = if ftype == FT_IQ2_S || ftype == FT_IQ2_M { T_IQ3_S } else { T_Q2_K };
            }
            qs.i_ffn_down++;
        } else if cat == Category.AttentionOutput {
            if m.n_expert == 8 { new_type = T_Q5_K; }
            else {
                if ftype == FT_IQ1_S || ftype == FT_IQ1_M { new_type = T_IQ2_XXS; }
                else if ftype == FT_IQ2_S || ftype == FT_IQ2_M { new_type = T_IQ3_S; }
            }
        }
    } else if is_attn_v(cat) {
        if ftype == FT_Q2_K { new_type = if n_gqa(m) >= 4 { T_Q4_K } else { T_Q3_K }; }
        else if ftype == FT_Q2_K_S && n_gqa(m) >= 4 { new_type = T_Q4_K; }
        else if ftype == FT_IQ3_XXS {
            new_type = if n_gqa(m) >= 4 { T_Q4_K } else if !qs.has_imatrix { T_IQ3_S } else { T_IQ3_XXS };
        }
        else if (ftype == FT_IQ3_XS || ftype == FT_IQ3_S) && n_gqa(m) >= 4 { new_type = T_Q4_K; }
        else if ftype == FT_IQ3_M { new_type = T_Q4_K; }
        else if ftype == FT_Q3_K_M { new_type = if qs.i_attention_wv < 2 { T_Q5_K } else { T_Q4_K }; }
        else if ftype == FT_Q3_K_L { new_type = T_Q5_K; }
        else if (ftype == FT_IQ4_NL || ftype == FT_IQ4_XS) && n_gqa(m) >= 4 { new_type = T_Q5_K; }
        else if (ftype == FT_Q4_K_M || ftype == FT_Q5_K_M) && use_more_bits(qs.i_attention_wv, qs.n_attention_wv) { new_type = T_Q6_K; }
        else if ftype == FT_Q4_K_S && qs.i_attention_wv < 4 { new_type = T_Q5_K; }
        if m.is_70b {
            if new_type == T_Q3_K || new_type == T_Q4_K { new_type = T_Q5_K; }
        }
        if m.n_expert == 8 { new_type = T_Q8_0; }
        qs.i_attention_wv++;
    } else if cat == Category.AttentionK {
        if m.n_expert == 8 { new_type = T_Q8_0; }
        else if ftype == FT_IQ3_XS { new_type = T_IQ3_XXS; }
        else if ftype == FT_IQ3_XXS { new_type = T_IQ2_S; }
    } else if cat == Category.AttentionQ {
        if ftype == FT_IQ3_XS { new_type = T_IQ3_XXS; }
        else if ftype == FT_IQ3_XXS { new_type = T_IQ2_S; }
    } else if cat == Category.FfnDown {
        let n_layer = qs.n_ffn_down;
        let i_layer = layer_info(m, qs.i_ffn_down, n_layer, name);
        if ftype == FT_Q2_K { new_type = T_Q3_K; }
        else if ftype == FT_Q2_K_S { if i_layer < n_layer / 8 { new_type = T_Q4_K; } }
        else if ftype == FT_IQ3_XXS && !qs.has_imatrix { new_type = if i_layer < n_layer / 8 { T_Q4_K } else { T_Q3_K }; }
        else if ftype == FT_Q3_K_M {
            new_type = if i_layer < n_layer / 16 { T_Q5_K } else if !falcon || use_more_bits(i_layer, n_layer) { T_Q4_K } else { T_Q3_K };
        }
        else if ftype == FT_IQ3_M && (i_layer < n_layer / 8 || (m.n_expert == 8 && use_more_bits(i_layer, n_layer))) { new_type = T_Q4_K; }
        else if ftype == FT_Q3_K_L { new_type = if falcon { T_Q4_K } else { T_Q5_K }; }
        else if ftype == FT_Q4_K_M {
            if falcon {
                new_type = if i_layer < n_layer / 16 { T_Q6_K } else if use_more_bits(i_layer, n_layer) { T_Q5_K } else { T_Q4_K };
            } else if use_more_bits(i_layer, n_layer) { new_type = T_Q6_K; }
        }
        else if i_layer < n_layer / 8 && (ftype == FT_IQ4_NL || ftype == FT_IQ4_XS) && !qs.has_imatrix { new_type = T_Q5_K; }
        else if ftype == FT_Q5_K_M && use_more_bits(i_layer, n_layer) { new_type = T_Q6_K; }
        else if ftype == FT_Q4_K_S && !falcon && i_layer < n_layer / 8 { new_type = T_Q5_K; }
        else if (ftype == FT_Q4_0 || ftype == FT_Q5_0) && qs.has_imatrix && i_layer < n_layer / 8 {
            new_type = if ftype == FT_Q4_0 { T_Q4_1 } else { T_Q5_1 };
        }
        qs.i_ffn_down++;
    } else if cat == Category.AttentionOutput {
        if !falcon {
            if m.n_expert == 8 {
                if ft_in(ftype, [FT_Q2_K, FT_IQ3_XS, FT_IQ3_XXS, FT_Q3_K_S, FT_Q3_K_M, FT_IQ4_NL, FT_Q4_K_S, FT_Q4_K_M, FT_IQ3_S,
                                 FT_IQ3_M, FT_IQ4_XS]) { new_type = T_Q5_K; }
            } else {
                if ftype == FT_Q2_K { new_type = T_Q3_K; }
                else if ftype == FT_IQ3_XXS { new_type = T_IQ3_S; }
                else if ftype == FT_Q3_K_M { new_type = T_Q4_K; }
                else if ftype == FT_Q3_K_L { new_type = T_Q5_K; }
                else if ftype == FT_IQ3_M { new_type = T_Q4_K; }
            }
        } else if ftype == FT_Q3_K_L { new_type = T_Q4_K; }
    } else if cat == Category.AttentionQkv {
        if ftype == FT_Q3_K_M || ftype == FT_Q3_K_L || ftype == FT_IQ3_M { new_type = T_Q4_K; }
        else if ftype == FT_Q4_K_M { new_type = T_Q5_K; }
        else if ftype == FT_Q5_K_M { new_type = T_Q6_K; }
    } else if cat == Category.FfnGate {
        let n_layer = qs.n_ffn_gate;
        let i_layer = layer_info(m, qs.i_ffn_gate, n_layer, name);
        if ftype == FT_IQ3_XS && i_layer >= n_layer / 8 && i_layer < 7 * n_layer / 8 { new_type = T_IQ3_XXS; }
        qs.i_ffn_gate++;
    } else if cat == Category.FfnUp {
        let n_layer = qs.n_ffn_up;
        let i_layer = layer_info(m, qs.i_ffn_up, n_layer, name);
        if ftype == FT_IQ3_XS && i_layer >= n_layer / 8 && i_layer < 7 * n_layer / 8 { new_type = T_IQ3_XXS; }
        qs.i_ffn_up++;
    }
    // raon1: floors for the dense attention projections and the shared expert, raised to only,
    // after the counters, so that the rest of the mixture does not change
    if arch == "raon1" && ggml::is_quantized(new_type) {
        let k_4_5 = ft_in(ftype, [FT_Q4_K_S, FT_Q4_K_M, FT_Q5_K_S, FT_Q5_K_M]);
        // IQ4_XS/NL and the 1-3 bit K and IQ mixtures (not Q2_0, TQ1_0, TQ2_0 or Q1_0)
        let low = ft_in(ftype, [FT_IQ4_XS, FT_IQ4_NL, FT_Q3_K_S, FT_Q3_K_M, FT_Q3_K_L, FT_IQ3_XXS, FT_IQ3_XS, FT_IQ3_S, FT_IQ3_M,
                                FT_Q2_K, FT_Q2_K_S, FT_IQ2_XXS, FT_IQ2_XS, FT_IQ2_S, FT_IQ2_M, FT_IQ1_S, FT_IQ1_M]);
        var floor = T_COUNT;
        if cat == Category.AttentionOutput || cat == Category.AttentionGate {
            floor = if k_4_5 { T_Q8_0 } else if low { T_Q6_K } else { T_COUNT };
        } else if contains(name, "attn_q_a.weight") || contains(name, "attn_q_b.weight") || contains(name, "attn_k_b.weight") ||
                  contains(name, "attn_kv_a_mqa.weight") || contains(name, "attn_v_b.weight") || contains(name, "_shexp.weight") {
            floor = if k_4_5 || low { T_Q6_K } else { T_COUNT };
        } else if cat == Category.AttentionQ || cat == Category.AttentionK || cat == Category.AttentionV || contains(name, "ssm_g.weight") {
            floor = if k_4_5 { T_Q6_K } else { T_COUNT };
        }
        if floor != T_COUNT && bits_per_weight(new_type) < bits_per_weight(floor) { new_type = floor; }
    }
    return new_type;
}

// llama_tensor_get_type
fn get_type(qs: State&, m: Model&, t: ggml::Tensor, name: const u8[:], default_type: i32, cat: Category) -> i32 {
    if !allows_quantization(m, t, name) { return ggml::tensor_type(t); }
    if params.token_embedding_type < T_COUNT && cat == Category.TokenEmbd {
        // per_layer_token_embd follows --token-embedding-type unless a --tensor-type names it
        let named = name == "per_layer_token_embd.weight" && override_for(name) != T_COUNT;
        if !named { return params.token_embedding_type; }
    }
    if params.output_tensor_type < T_COUNT && cat == Category.Output { return params.output_tensor_type; }
    var new_type = default_type;
    if ggml::is_quantized(default_type) {
        let manual_type = override_for(name);
        let manual = manual_type != T_COUNT;
        if manual && manual_type != new_type {
            var o = str("llama_tensor_get_type: ");
            padw(o, -36, name);
            o.append(str(" - applying manual override: ", type_name(new_type), " -> ", type_name(manual_type), "\n"));
            log(o);
            new_type = manual_type;
        }
        if !manual && !params.pure { new_type = get_type_impl(qs, m, new_type, t, name, params.ftype, cat); }
        new_type = type_fallback(qs, t, name, new_type);
    }
    return new_type;
}

// tensor_requires_imatrix
fn requires_imatrix(name: const u8[:], t: i32, ftype: i64) -> bool {
    if is_token_embd(name) || name == "output.weight" { return false; }
    if t == T_IQ3_XXS || t == T_IQ2_XXS || t == T_IQ2_XS || t == T_IQ2_S || t == T_IQ1_M || t == T_IQ1_S { return true; }
    if t == T_Q2_K { return ftype == FT_Q2_K_S; }
    return false;
}

// llama_ftype_get_default_type
fn default_type_of(ftype: i64) -> i32 {
    return match ftype {
        2 => T_Q4_0, 3 => T_Q4_1, 8 => T_Q5_0, 9 => T_Q5_1, 7 => T_Q8_0, 1 => T_F16, 32 => T_BF16, 0 => T_F32,
        40 => T_Q1_0, 41 => T_Q2_0, 38 => T_MXFP4,
        21, 10 => T_Q2_K, 22 => T_IQ3_S, 11, 12, 13 => T_Q3_K, 14, 15 => T_Q4_K, 16, 17 => T_Q5_K, 18 => T_Q6_K,
        36 => T_TQ1_0, 37 => T_TQ2_0, 143 => T_PTQ1_0,
        19 => T_IQ2_XXS, 20 => T_IQ2_XS, 28 => T_IQ2_XS, 29 => T_IQ2_S, 23 => T_IQ3_XXS, 24 => T_IQ1_S, 31 => T_IQ1_M,
        25 => T_IQ4_NL, 30 => T_IQ4_XS, 26, 27 => T_IQ3_S,
        _ => T_COUNT,
    };
}

//
// the driver
//

// The value of a u32 key (an array's first), or def.
fn key_u32(meta: gguf::Ctx, key: const u8[:], def: i64) -> i64 {
    let id = gguf::find_key(meta, key);
    if id < 0 { return def; }
    let t = gguf::get_kv_type(meta, id);
    if t == gguf::UINT32 { return gguf::get_val_u32(meta, id); }
    if t == gguf::INT32 { return gguf::get_val_i32(meta, id); }
    if t == gguf::ARRAY && gguf::get_arr_n(meta, id) > 0 {
        var first: i32[1] = [0];
        gguf::get_arr_i32(meta, id, first);
        return first[0];
    }
    return def;
}

// remap_layer: with layers pruned, a block's new number ("" if pruned)
fn remap_layer(name: const u8[:], mapped: i64[>..]&, next_id: i64&, out: u8[>..]&) {
    out.clear();
    if prune_layers.len == 0 { out.append(name); return; }
    // the first "blk.<digits>."
    var at = -1;
    var d0 = 0;
    var d1 = 0;
    for i in name.len {
        guard starts_with(name[i..], "blk.") else { continue; }
        var j = i + 4;
        while j < name.len && name[j] >= '0' && name[j] <= '9' { j++; }
        if j > i + 4 && j < name.len && name[j] == '.' { at = i; d0 = i + 4; d1 = j; break; }
    }
    if at < 0 { out.append(name); return; }
    var blk = 0;
    for c in name[d0..d1] { blk = blk * 10 + (c - '0'); }
    // mapped[blk]: -2 not seen yet, -1 pruned, otherwise its new number
    while mapped.len <= blk { mapped.push(-2); }
    if mapped[blk] == -2 {
        var pruned = false;
        for p in prune_layers { if p == blk { pruned = true; } }
        if pruned { mapped[blk] = -1; }
        else if blk < prune_layers[0] { mapped[blk] = blk; next_id = blk + 1; }
        else { mapped[blk] = next_id; next_id++; }
    }
    if mapped[blk] == -1 { return; }
    out.append(name[..d0]);
    format(out, mapped[blk]);
    out.append(name[d1..]);
}

// remap_imatrix: the name the imatrix knows a renumbered block by
fn remap_imatrix(name: const u8[:], mapped: const i64[:], out: u8[>..]&) {
    out.clear();
    var any = false;
    for v in mapped { if v != -2 { any = true; } }
    if !any { out.append(name); return; }
    for i in name.len {
        guard starts_with(name[i..], "blk.") else { continue; }
        var j = i + 4;
        while j < name.len && name[j] >= '0' && name[j] <= '9' { j++; }
        guard j > i + 4 && j < name.len && name[j] == '.' else { continue; }
        var blk = 0;
        for c in name[i + 4..j] { blk = blk * 10 + (c - '0'); }
        for orig, k in mapped {
            if orig >= 0 && orig == blk {
                out.append(name[..i + 4]);
                format(out, k);
                out.append(name[j..]);
                return;
            }
        }
        abort(str("remap_imatrix: imatrix mapping error for ", name));
    }
    out.append(name);
}

// One tensor of the input: its id in the file, its tensor, and what was decided for it.
struct Weight {
    id: i64,
    t: ggml::Tensor,
    target: i32,
    cat: Category,
    allows: bool,
    needs_imatrix: bool,
    unused_kv: bool,
}

fn write_zeros(f: u64, n: i64) {
    var z: u8[>..] = [];
    z.resize(n, 0);
    guard platform::file_write(f, z) else { fail("basic_ios::clear: iostream error"); };
}

fn mib(v: i64) -> u8[>..] { var o: u8[>..] = []; fmt2(o, v / 1024.0 / 1024.0); return o; }

// llama_model_quantize_impl
fn quantize_impl(fname_inp: const u8[:], fname_out: const u8[:]) {
    var ftype = params.ftype;
    var nthread = params.nthread;
    if nthread <= 0 { nthread = c_hardware_concurrency(); }
    let default_type = default_type_of(ftype);
    if default_type == T_COUNT { fail(str("invalid output file type ", ftype, "\n")); }

    // the loader: the metadata and the tensors' shapes
    var ctx = ggml::Ctx { p: 0 };
    let meta = gguf::init_with_tensors(fname_inp, true, ctx);
    if meta.p == 0 { fail(str("llama_model_loader: failed to load model from ", fname_inp)); }
    let split_count = key_u32(meta, "split.count", 0);
    if split_count > 1 { fail("a model in several files is not supported by this port yet"); }
    var m = Model { arch: [], n_layer_all: 0, n_expert: 0, n_head: 0, n_head_kv: 0, is_70b: false };
    {
        let id = gguf::find_key(meta, "general.architecture");
        var arch: u8[>..] = [];
        if id >= 0 { gguf::get_val_str(meta, id, arch); }
        m.arch.append(arch);
    }
    let a = m.arch[..];
    log_meta(meta, fname_inp);
    m.n_layer_all = key_u32(meta, str(a, ".block_count"), 0);
    m.n_expert = key_u32(meta, str(a, ".expert_count"), 0);
    m.n_head = key_u32(meta, str(a, ".attention.head_count"), 0);
    m.n_head_kv = key_u32(meta, str(a, ".attention.head_count_kv"), m.n_head);
    // what the architectures' load_arch_hparams change of it, or say: nanbeige's
    // loops repeat the blocks; phi3 warns of a sliding window it does not use
    if a == "nanbeige" {
        let n_loops = key_u32(meta, str(a, ".num_loops"), 1);
        if n_loops > 1 { m.n_layer_all *= n_loops; }
    }
    if a == "phi3" && key_u32(meta, str(a, ".attention.sliding_window"), 0) > 0 {
        log("load_arch_hparams: Phi SWA is currently disabled - results might be suboptimal for some models (see https://github.com/ggml-org/llama.cpp/pull/13676)\n");
    }
    m.is_70b = (a == "llama" && m.n_expert != 8 && m.n_layer_all == 80 && m.n_head != m.n_head_kv) ||
               ((a == "deci" || a == "olmo" || a == "qwen2") && m.n_layer_all == 80) || (a == "jais2" && m.n_layer_all == 68);

    var qs = State { .. };
    if params.only_copy {
        let fid = gguf::find_key(meta, "general.file_type");
        ftype = if fid >= 0 { gguf::get_val_u32(meta, fid) } else { 0 };
    }
    var o: u8[>..] = [];
    if imatrix_name_end.len > 0 {
        format(o, "llama_model_quantize_impl: have importance matrix data with ", imatrix_name_end.len, " entries");
        qs.has_imatrix = true;
        for v in imatrix_values {
            if !(v == v && v - v == 0.0) {
                var f: u8[>..] = [];
                number_fmt(f, 0, 6, v);
                fail(str("imatrix contains non-finite value ", f, "\n"));
            }
        }
    }
    if n_activations >= 0 { format(o, " - ", n_activations, " activations"); }
    if n_statistics >= 0 { format(o, " and ", n_statistics, " statistics"); }
    o.push('\n');
    log(o);

    let ctx_out = gguf::init_empty();
    gguf::set_kv(ctx_out, meta);
    gguf::set_val_u32(ctx_out, "general.quantization_version", GGML_QNT_VERSION);
    gguf::set_val_u32(ctx_out, "general.file_type", ftype as! u32);
    gguf::remove_key(ctx_out, "split.no");
    gguf::remove_key(ctx_out, "split.count");
    gguf::remove_key(ctx_out, "split.tensors.count");
    for k in kv_kinds.len {
        let key = slice_of(kv_keys, kv_key_end, k);
        match kv_kinds[k] {
            0 => gguf::set_val_u32(ctx_out, key, abs(kv_ints[k]) as! u32),
            1 => gguf::set_val_f32(ctx_out, key, kv_floats[k] as! f32),
            2 => gguf::set_val_bool(ctx_out, key, kv_ints[k] != 0),
            _ => gguf::set_val_str(ctx_out, key, slice_of(kv_strs, kv_str_end, k)),
        }
    }

    // the first layer without its own kv cache
    var n_unused_kv_from = -1;
    {
        let n_block = key_u32(meta, str(a, ".block_count"), 0);
        let n_shared = key_u32(meta, str(a, ".attention.shared_kv_layers"), 0);
        if n_shared > 0 && n_shared <= n_block { n_unused_kv_from = n_block - n_shared; }
    }

    // the weights, by name (llama_model_loader's weights_map), pruned and renumbered
    let n_file = gguf::get_n_tensors(meta);
    // llama_model_loader's n_elements: every tensor of the file, before any is renamed
    var n_elements = 0;
    {
        var nm: u8[>..] = [];
        for i in n_file {
            nm.clear();
            gguf::get_tensor_name(meta, i, nm);
            n_elements += ggml::nelements(ggml::get_tensor(ctx, nm));
        }
    }
    var names: u8[>..] = [];
    var from: i64[>..] = [];
    var order: i64[>..] = [];
    for i in n_file {
        from.push(names.len);
        gguf::get_tensor_name(meta, i, names);
        order.push(i);
    }
    from.push(names.len);
    sort(order) { x, y => model::weight_before(names[from[x]..from[x + 1]], names[from[y]..from[y + 1]]) };
    var mapped: i64[>..] = [];
    var blk_id = 0;
    var ws: Weight[>..] = [];
    var newname: u8[>..] = [];
    for i in order {
        let orig = names[from[i]..from[i + 1]];
        remap_layer(orig, mapped, blk_id, newname);
        if newname.len == 0 {
            log(str("llama_model_quantize_impl: pruning tensor ", orig, "\n"));
            continue;
        }
        let t = ggml::get_tensor(ctx, orig);
        if newname != orig {
            ggml::set_name(t, newname);
            log(str("llama_model_quantize_impl: tensor ", orig, " remapped to ", newname, "\n"));
        }
        // ^blk\.(\d+)\.attn_[kv]\.weight$ of the original name
        var unused = false;
        if n_unused_kv_from >= 0 && starts_with(orig, "blk.") {
            var j = 4;
            var n = 0;
            while j < orig.len && orig[j] >= '0' && orig[j] <= '9' { n = n * 10 + (orig[j] - '0'); j++; }
            let rest = orig[j..];
            unused = j > 4 && (rest == ".attn_k.weight" || rest == ".attn_v.weight") && n >= n_unused_kv_from;
        }
        ws.push(Weight { id: i, t: t, target: 0, cat: Category.Other, allows: false, needs_imatrix: false, unused_kv: unused });
    }
    if prune_layers.len > 0 { gguf::set_val_u32(ctx_out, str(a, ".block_count"), blk_id as! u32); }

    // init_quantize_state_counters
    var tname: u8[>..] = [];
    for k in ws.len {
        tname.clear();
        ggml::tensor_name(ws[k].t, tname);
        ws[k].cat = category_of(tname);
        if is_attn_v(ws[k].cat) { qs.n_attention_wv++; }
        if ws[k].cat == Category.Output { qs.has_tied_embeddings = false; }
    }
    qs.n_ffn_down = m.n_layer_all;
    qs.n_ffn_gate = m.n_layer_all;
    qs.n_ffn_up = m.n_layer_all;

    var will_require_imatrix = false;
    var imname: u8[>..] = [];
    var imnames: u8[>..] = [];        // each weight's imatrix name
    var imname_end: i64[>..] = [];
    for k in ws.len {
        let t = ws[k].t;
        gguf::add_tensor(ctx_out, t);
        tname.clear();
        ggml::tensor_name(t, tname);
        let allows = allows_quantization(m, t, tname);
        var target = if allows { get_type(qs, m, t, tname, default_type, ws[k].cat) } else { ggml::tensor_type(t) };
        if allows && ws[k].unused_kv {
            target = type_fallback(qs, t, tname, T_Q4_0);
            log(str("llama_model_quantize_impl: unused tensor (", tname, " shares an earlier layer's kv cache) - converting to ",
                    type_name(target), "\n"));
        }
        if target != ggml::tensor_type(t) && ggml::needs_scale(target) {
            fail(str("cannot quantize ", tname, " to ", type_name(target), ": this type needs a weight scale that llama-quantize does not compute"));
        }
        ws[k].allows = allows;
        ws[k].target = target;
        ws[k].needs_imatrix = requires_imatrix(tname, target, ftype);
        let w = ws[k];
        remap_imatrix(tname, mapped, imname);
        imnames.append(imname);
        imname_end.push(imnames.len);
        if imatrix_name_end.len == 0 && w.allows && w.needs_imatrix {
            if params.dry_run { will_require_imatrix = true; }
            else {
                log(str("\n============================================================================\n",
                        " ERROR: this quantization requires an importance matrix!\n",
                        "        - offending tensor: ", tname, "\n",
                        "        - target type: ", type_name(w.target), "\n",
                        "============================================================================\n\n"));
                fail("this quantization requires an imatrix!");
            }
        }
    }

    // the quantizable tensors the imatrix has no data for
    if imatrix_name_end.len > 0 {
        var missing: u8[>..] = [];
        var n_missing = 0;
        for w, k in ws {
            tname.clear();
            ggml::tensor_name(w.t, tname);
            if !w.allows || w.unused_kv { continue; }
            if is_token_embd(tname) || tname == "output.weight" { continue; }
            if imatrix_find(slice_of(imnames, imname_end, k)) < 0 {
                missing.append(str("llama_model_quantize_impl:     ", tname, "\n"));
                n_missing++;
            }
        }
        if n_missing > 0 {
            log(str("llama_model_quantize_impl: ", n_missing, " quantizable tensors have no imatrix data:\n", missing));
        }
    }

    var total_size_org = 0;
    var total_size_new = 0;
    var fin: u64 = 0;
    var fout: u64 = 0;
    var path: u8[>..] = [];
    if !params.dry_run {
        fin = platform::file_open(fname_inp, "rb");
        if fin == 0 { fail(str("failed to open ", fname_inp)); }
        path.append(fname_out);
        if params.keep_split {
            path.clear();
            llama::split_path(path, fname_out, 0, 1);
        }
        fout = platform::file_open(path, "wb");
        if fout == 0 { fail("basic_ios::clear: iostream error"); }
        write_zeros(fout, gguf::get_meta_size(ctx_out));
    }

    let data_offset = gguf::get_data_offset(meta);
    for w, idx in ws {
        tname.clear();
        ggml::tensor_name(w.t, tname);
        let tensor_size = ggml::nbytes(w.t);
        let cur_type = ggml::tensor_type(w.t);
        let new_type = w.target;
        o.clear();
        o.push('[');
        format_int(o, idx + 1, 10, 4, ' ');
        o.push('/');
        format_int(o, n_file, 10, 4, ' ');
        o.append("] ");
        padw(o, -36, tname);
        o.append(" - [");
        format_shape(o, w.t);
        o.append("], type = ");
        padw(o, 6, type_name(cur_type));
        o.append(", ");
        log(o);
        let quantize = cur_type != new_type;
        var new_size = 0;
        if params.dry_run {
            if quantize {
                new_size = ggml::nrows(w.t) * ggml::row_size(new_type, ggml::ne(w.t, 0));
                log(str("size = ", mib(tensor_size), " MiB -> ", mib(new_size), " MiB (", type_name(new_type), ")\n"));
                if !will_require_imatrix && w.needs_imatrix { will_require_imatrix = true; }
            } else {
                new_size = tensor_size;
                log(str("size = ", mib(new_size), " MiB\n"));
            }
            total_size_org += tensor_size;
            total_size_new += new_size;
            continue;
        }
        let offset = data_offset + gguf::get_tensor_offset(meta, w.id);
        if !quantize {
            new_size = tensor_size;
            log(str("size = ", mib(tensor_size), " MiB\n"));
            guard platform::file_copy(fin, offset, tensor_size, fout) == 0 else { fail("basic_ios::clear: iostream error"); };
        } else {
            var imatrix: const f32[:] = imatrix_values[0..0];
            var have_imatrix = false;
            if imatrix_name_end.len > 0 {
                let k = imatrix_find(slice_of(imnames, imname_end, idx));
                if k < 0 {
                    log(str("\n====== llama_model_quantize_impl: did not find imatrix data for ", tname, "\n"));
                } else {
                    let vals = imatrix_of(k);
                    let want = ggml::ne(w.t, 0) * ggml::ne(w.t, 2) * ggml::ne(w.t, 3);
                    if vals.len == want {
                        imatrix = vals;
                        have_imatrix = true;
                    } else {
                        log(str("\n====== llama_model_quantize_impl: imatrix size ", vals.len, " is different from tensor size ", want,
                                " for ", tname, "\n"));
                        if !is_token_embd(tname) {
                            fail(str("imatrix size ", vals.len, " is different from tensor size ", want, " for ", tname));
                        }
                    }
                }
            }
            if !have_imatrix && w.needs_imatrix {
                log(str("\n\n============================================================\n",
                        "Missing importance matrix for tensor ", tname, " in a very low-bit quantization\n",
                        "The result will be garbage, so bailing out\n",
                        "============================================================\n\n"));
                fail(str("Missing importance matrix for tensor ", tname, " in a very low-bit quantization"));
            }
            if ggml::is_quantized(cur_type) && !params.allow_requantize {
                fail(str("requantizing from type ", type_name(cur_type), " is disabled"));
            }
            o.clear();
            o.append("converting to ");
            padw(o, 7, type_name(new_type));
            o.push(' ');
            log(o);
            // llama_tensor_dequantize_impl's check
            if cur_type != T_F32 && cur_type != T_F16 && cur_type != T_BF16 && !ggml::is_quantized(cur_type) && !ggml::needs_scale(cur_type) {
                fail(str("cannot dequantize/convert tensor type ", type_name(cur_type)));
            }
            new_size = quantize_tensor(fin, offset, cur_type, ggml::ne(w.t, 0), ggml::ne(w.t, 1), ggml::ne(w.t, 2), ggml::ne(w.t, 3),
                                       new_type, fout, imatrix, nthread as! i32, params.max_buf_size);
            if new_size == -1 { fail("quantized data validation failed"); }
            if new_size < -1 { fail("basic_ios::clear: iostream error"); }
            log(str("size = ", mib(tensor_size), " MiB -> ", mib(new_size), " MiB\n"));
        }
        total_size_org += tensor_size;
        total_size_new += new_size;
        gguf::set_tensor_type(ctx_out, tname, new_type);
        let tid = gguf::find_tensor(ctx_out, tname);
        guard gguf::get_tensor_size(ctx_out, tid) == new_size else { abort("GGML_ASSERT(gguf_get_tensor_size(...) == new_size) failed"); };
        write_zeros(fout, (new_size + GGUF_DEFAULT_ALIGNMENT - 1) / GGUF_DEFAULT_ALIGNMENT * GGUF_DEFAULT_ALIGNMENT - new_size);
    }

    if !params.dry_run {
        // the metadata, now with the tensors' types and sizes, over the zeros
        guard platform::file_seek(fout, 0) else { fail("basic_ios::clear: iostream error"); };
        var data: u8[>..] = [];
        data.resize(gguf::get_meta_size(ctx_out), 0);
        gguf::get_meta_data(ctx_out, data);
        guard platform::file_write(fout, data) else { fail("basic_ios::clear: iostream error"); };
        platform::file_close(fout);
        platform::file_close(fin);
    }

    o.clear();
    o.append("llama_model_quantize_impl: model size  = ");
    number_fmt(o, 8, 2, total_size_org / 1024.0 / 1024.0);
    o.append(" MiB (");
    number_fmt(o, 7, 4, total_size_org * 8.0 / n_elements);
    o.append(" BPW)\nllama_model_quantize_impl: quant size  = ");
    number_fmt(o, 8, 2, total_size_new / 1024.0 / 1024.0);
    o.append(" MiB (");
    number_fmt(o, 7, 4, total_size_new * 8.0 / n_elements);
    o.append(" BPW)\n");
    log(o);
    if imatrix_name_end.len == 0 && params.dry_run && will_require_imatrix {
        log("llama_model_quantize_impl: WARNING: dry run completed successfully, but actually completing this quantization will require an imatrix!\n");
    }
    if qs.n_fallback > 0 {
        log(str("llama_model_quantize_impl: WARNING: ", qs.n_fallback, " of ", n_file, " tensor(s) required fallback quantization\n"));
    }
}

// llama_model_quantize: 0, or 1 after printing why it failed
fn quantize(fname_inp: const u8[:], fname_out: const u8[:]) -> i64 {
    var failed = false;
    fn body() { quantize_impl(fname_inp, fname_out); }
    exception::try<Fail>(body) { f =>
        log(str("llama_model_quantize: failed to quantize: ", err, "\n"));
        failed = true;
    };
    return if failed { 1 } else { 0 };
}
