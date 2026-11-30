// llama.cpp's llama-export-lora: a model with LoRA adapters merged into its
// weights (base + scale * B·A on the CPU, through ggml), written as a new
// GGUF file in F16 (F32 and BF16 tensors keep their type).
//   export_lora -m base-model.gguf --lora lora-file.gguf [--lora-scaled f.gguf:0.5] [-o merged.gguf]
// port-of: tools/export-lora/export-lora.cpp
import std;
import os;
import ffi;
import ggml from "../ggml";
import ggml_cpu from "../ggml/cpu";
import ggml_shim from "../llama/ggml_shim";
import ggml.gguf;
import llama from "../llama";
import platform from "../llama/platform";
import common from "../common";
import common.console;
import common.arg;

let GGUF_DEFAULT_ALIGNMENT = 32;
let LLAMA_FTYPE_MOSTLY_F16: u32 = 1;
let GGML_DEFAULT_GRAPH_SIZE = 2048;

var g_verbose = false;

fn out(s: const u8[:]) { write_stdout(s); }

// An error the program reports and exits with (the std::runtime_error main catches).
fn fail(msg: const u8[:]) {
    flush_stdout();
    write_stderr(str(msg, "\n"));
    exit(1);
}

fn cstr(p: u64) -> u8[>..] {
    var s: u8[>..] = [];
    ffi::cstr(p, s);
    return s;
}

fn type_name(t: i32) -> u8[>..] { cstr(ggml::type_name(t)) }

fn ne_string(t: ggml::Tensor) -> u8[>..] {
    return str(ggml::ne(t, 0), ", ", ggml::ne(t, 1), ", ", ggml::ne(t, 2), ", ", ggml::ne(t, 3));
}

// A GGUF file: its metadata, its tensors (made without data) by name, as a
// std::map orders them, and the file to read their data from.
struct Input {
    meta: gguf::Ctx,
    ctx: ggml::Ctx,
    f: u64,
    alpha: f32,
    scale: f32,
    names_from: i64, names_to: i64,     // its names in all_names: sorted, each ended by a NUL
}

var inputs: Input[>..] = [];
var all_names: u8[>..] = [];

fn get_kv_str(meta: gguf::Ctx, key: const u8[:]) -> u8[>..] {
    var v: u8[>..] = [];
    let id = gguf::find_key(meta, key);
    if id >= 0 { gguf::get_val_str(meta, id, v); }
    return v;
}

fn get_kv_f32(meta: gguf::Ctx, key: const u8[:]) -> f32 {
    let id = gguf::find_key(meta, key);
    return if id < 0 { 0.0 } else { gguf::get_val_f32(meta, id) };
}

// file_input: opens fname and reads its metadata and tensors.
fn open_input(fname: const u8[:], scale: f32) -> i64 {
    let f = platform::file_open(fname, "rb");
    if f == 0 { fail(str("failed to open input gguf from ", fname)); }
    var ctx = ggml::Ctx { p: 0 };
    let meta = gguf::init_with_tensors(fname, true, ctx);
    if meta.p == 0 { fail(str("failed to load input GGUF from ", fname)); }
    let alpha = get_kv_f32(meta, "adapter.lora.alpha");
    out(str("file_input: loaded gguf from ", fname, "\n"));
    // the names, sorted (std::map); printed in the file's order
    var names: u8[>..] = [];
    var ends: i64[>..] = [];
    var name: u8[>..] = [];
    for i in gguf::get_n_tensors(meta) {
        name.clear();
        gguf::get_tensor_name(meta, i, name);
        if g_verbose { out(str("file_input: ", name, "\n")); }
        names.append(name);
        ends.push(names.len);
    }
    var order: i64[>..] = [];
    for k in ends.len { order.push(k); }
    fn nm(k: i64) -> const u8[:] { names[if k == 0 { 0 } else { ends[k - 1] }..ends[k]] }
    sort(order) { a, b => compare(nm(a), nm(b)) < 0 };
    let from = all_names.len;
    for k in order {
        all_names.append(nm(k));
        all_names.push(0);
    }
    inputs.push(Input { meta: meta, ctx: ctx, f: f, alpha: alpha, scale: scale, names_from: from, names_to: all_names.len });
    return inputs.len - 1;
}

fn get_tensor(i: i64, name: const u8[:]) -> ggml::Tensor { ggml::get_tensor(inputs[i].ctx, name) }

fn n_tensors(i: i64) -> i64 { gguf::get_n_tensors(inputs[i].meta) }

// read_tensor_data: the tensor's bytes from its file into buf.
fn read_tensor_data(i: i64, name: const u8[:], buf: u8[>..]&) {
    let t = get_tensor(i, name);
    if t.p == 0 { fail(str("cannot find tensor with name: ", name)); }
    let len = ggml::nbytes(t);
    if buf.len < len { buf.resize(len, 0); }
    let id = gguf::find_tensor(inputs[i].meta, name);
    let offset = gguf::get_data_offset(inputs[i].meta) + gguf::get_tensor_offset(inputs[i].meta, id);
    if !platform::file_read(inputs[i].f, offset, buf[..len]) {
        fail(str("failed to read data for tensor ", name, ", input file may be truncated"));
    }
}

fn check_metadata_lora(a: i64) {
    let general_type = get_kv_str(inputs[a].meta, "general.type");
    if general_type != "adapter" { fail(str("expect general.type to be 'adapter', but got: ", general_type)); }
    let adapter_type = get_kv_str(inputs[a].meta, "adapter.type");
    if adapter_type != "lora" { fail(str("expect adapter.type to be 'lora', but got: ", adapter_type)); }
    let arch_base = get_kv_str(inputs[0].meta, "general.architecture");
    let arch_lora = get_kv_str(inputs[a].meta, "general.architecture");
    if arch_base != arch_lora { fail("model arch and LoRA arch mismatch"); }
}

fn get_out_tensor_type(t: ggml::Tensor) -> i32 {
    let ty = ggml::tensor_type(t);
    return if ty == ggml::TYPE_F32 { ggml::TYPE_F32 } else if ty == 30 { 30 } else { ggml::TYPE_F16 };   // 30: GGML_TYPE_BF16
}

fn zeros(fout: u64, n: i64) {
    var z: u8[>..] = [];
    z.resize(n, 0);
    platform::file_write(fout, z);
}

fn pad_to(n: i64, a: i64) -> i64 { (n + a - 1) / a * a }

var read_buf: u8[>..] = [];
var backend = ggml::Backend { p: 0 };
var allocr = ggml::Gallocr { p: 0 };
var n_threads: i32 = 1;

fn copy_tensor(fout: u64, base: ggml::Tensor, name: const u8[:]) {
    out(str("copy_tensor :  ", name, " [", ne_string(base), "]\n"));
    let len = ggml::nbytes(base);
    read_tensor_data(0, name, read_buf);
    platform::file_write(fout, read_buf[..len]);
    zeros(fout, pad_to(len, GGUF_DEFAULT_ALIGNMENT) - len);
}

fn merge_tensor(fout: u64, base: ggml::Tensor, outt: ggml::Tensor, name_base: const u8[:]) {
    let name_lora_a = str(name_base, ".lora_a");
    let name_lora_b = str(name_base, ".lora_b");
    out(str("merge_tensor : ", name_base, " [", ne_string(base), "]\n"));
    let n_ad = inputs.len - 1;
    let ctx = ggml::init(ggml::tensor_overhead() * (2 + n_ad * 2), true);
    let inp_base = ggml::new_tensor_4d(ctx, ggml::TYPE_F32, ggml::ne(base, 0), ggml::ne(base, 1), ggml::ne(base, 2), ggml::ne(base, 3));
    var inp_a: ggml::Tensor[>..] = [];
    var inp_b: ggml::Tensor[>..] = [];
    for k in n_ad {
        let t_a = get_tensor(k + 1, name_lora_a);
        let t_b = get_tensor(k + 1, name_lora_b);
        if ggml::is_quantized(ggml::tensor_type(t_a)) || ggml::is_quantized(ggml::tensor_type(t_b)) {
            fail("quantized LoRA adapters is not supported, please retry with f16 or f32");
        }
        inp_a.push(ggml::dup_tensor(ctx, t_a));
        inp_b.push(ggml::dup_tensor(ctx, t_b));
    }
    let buffer = ggml::backend_alloc_ctx_tensors(ctx, backend);

    // load base tensor to backend buffer
    read_tensor_data(0, name_base, read_buf);
    let bt = ggml::tensor_type(base);
    if bt != ggml::TYPE_F32 {
        // optionally dequantize it
        out(str("merge_tensor :   + dequantize base tensor from ", type_name(bt), " to F32\n"));
        let nels = ggml::nelements(inp_base);
        var deq: f32[>..] = [];
        deq.resize(nels, 0.0);
        ggml::to_float(bt, read_buf, deq);
        ggml::backend_set_bytes(inp_base, bytes_of(deq), 0);
    } else {
        ggml::backend_set_bytes(inp_base, read_buf[..ggml::nbytes(inp_base)], 0);
    }
    // load lora tensors to backend buffer
    for k in n_ad {
        read_tensor_data(k + 1, name_lora_a, read_buf);
        ggml::backend_set_bytes(inp_a[k], read_buf[..ggml::nbytes(inp_a[k])], 0);
        read_tensor_data(k + 1, name_lora_b, read_buf);
        ggml::backend_set_bytes(inp_b[k], read_buf[..ggml::nbytes(inp_b[k])], 0);
    }

    // build graph
    let ctx0 = ggml::init(ggml::tensor_overhead() * GGML_DEFAULT_GRAPH_SIZE + ggml::graph_overhead(), true);
    let gf = ggml::new_graph_custom(ctx0, GGML_DEFAULT_GRAPH_SIZE, false);
    var cur = inp_base;
    for k in n_ad {
        var delta = ggml::NONE;
        let is_tok_embd = starts_with(name_base, "token_embd");
        if is_tok_embd {
            out("merge_tensor :     detected token embeddings tensor\n");
            delta = ggml::mul_mat(ctx0, ggml::cast(ctx0, inp_b[k], ggml::TYPE_F32), ggml::cast(ctx0, inp_a[k], ggml::TYPE_F32));
        } else {
            delta = ggml::mul_mat(ctx0, ggml::cont(ctx0, ggml::transpose(ctx0, ggml::cast(ctx0, inp_a[k], ggml::TYPE_F32))),
                                  ggml::cast(ctx0, inp_b[k], ggml::TYPE_F32));
        }
        // scale
        let alpha = inputs[k + 1].alpha;
        let rank: f32 = ggml::ne(inp_b[k], 0);
        let scale = if alpha != 0.0 { inputs[k + 1].scale * alpha / rank } else { inputs[k + 1].scale };
        delta = ggml::scale(ctx0, delta, scale);
        cur = ggml::add(ctx0, delta, cur);
        var line: u8[>..] = [];
        format(line, "merge_tensor :   + merging from adapter[", k, "] type=", type_name(ggml::tensor_type(inp_a[k])), "\n");
        line.append("merge_tensor :     input_scale=");
        number_f6(line, inputs[k + 1].scale);
        line.append(" calculated_scale=");
        number_f6(line, scale);
        format(line, " rank=", ggml::ne(inp_b[k], 0), "\n");
        out(line);
    }
    cur = ggml::cast(ctx0, cur, ggml::tensor_type(outt));
    out(str("merge_tensor :   + output type is ", type_name(ggml::tensor_type(outt)), "\n"));
    ggml::build_forward_expand(gf, cur);

    // compute
    ggml::gallocr_alloc_graph(allocr, gf);
    ggml::backend_cpu_set_n_threads(backend, n_threads);
    ggml::backend_graph_compute(backend, gf);

    // write data to output file
    let result = ggml::graph_node(gf, -1);
    let len = ggml::nbytes(result);
    if read_buf.len < len { read_buf.resize(len, 0); }
    ggml::backend_get_bytes(result, read_buf[..len], 0);
    platform::file_write(fout, read_buf[..len]);
    zeros(fout, pad_to(len, GGUF_DEFAULT_ALIGNMENT) - len);
    ggml::free(ctx0);
    ggml::free(ctx);
    ggml::backend_buffer_free(buffer);
}

extern fn c_fmt_f(out: u8[:], width: i64, prec: i64, v: f64) -> i64 = "common_fmt_f";

// printf's %f
fn number_f6(line: u8[>..]&, v: f32) {
    var buf: u8[512] = [0; 512];
    let n = c_fmt_f(buf[..], 0, 6, v);
    line.append(buf[..min(n, 511)]);
}

struct Trans { inp: ggml::Tensor, outt: ggml::Tensor, is_copy: bool, name_from: i64, name_to: i64 }

fn main() {
    let args = console::utf8_args();
    arg::params.out_file.clear();
    arg::params.out_file.append("ggml-lora-merged-f16.gguf");
    arg::usage_text.append(str("\nexample usage:\n\n  ", args[0], " -m base-model.gguf --lora lora-file.gguf -o merged-model.gguf\n\n"));
    if !arg::parse(args, arg::Example.ExportLora) { exit(1); }
    let p .= arg::params;
    g_verbose = p.verbosity > 1;
    n_threads = if p.n_threads > 0 { p.n_threads as! i32 } else { llama::default_threads() };

    // lora_merge_ctx: the base model, the output file, the adapters
    open_input(p.model_path, 0.0);
    let fout = platform::file_open(p.out_file, "wb");
    if fout == 0 { fail("basic_ios::clear: iostream error"); }
    if gguf::find_key(inputs[0].meta, "split.count") >= 0 { fail("split model is not yet supported"); }
    var start = 0;
    var k = 0;
    for ch, j in p.lora_paths {
        if ch != 0 { continue; }
        let a = open_input(p.lora_paths[start..j], p.lora_scales[k]);
        check_metadata_lora(a);
        start = j + 1;
        k++;
    }
    let ctx_out = gguf::init_empty();
    let ctx_out_ggml = ggml::init(n_tensors(0) * ggml::tensor_overhead(), true);
    backend = ggml::backend_cpu_init();
    allocr = ggml::gallocr_new(backend);

    // run_merge: the metadata, forced to f16 for now
    gguf::set_kv(ctx_out, inputs[0].meta);
    gguf::set_val_u32(ctx_out, "general.file_type", LLAMA_FTYPE_MOSTLY_F16);
    // check if all lora adapters have the same tensors
    let err_no_subset_adapter = "Input adapters do not have the same list of tensors. This is not yet supported. Please merge the adapter one-by-one instead of merging all at once.";
    if inputs.len > 2 {
        for i in 2..inputs.len {
            if n_tensors(1) != n_tensors(i) { fail(err_no_subset_adapter); }
            var s = inputs[i].names_from;
            for c, j in all_names[inputs[i].names_from..inputs[i].names_to] {
                if c != 0 { continue; }
                let at = inputs[i].names_from + j;
                if get_tensor(1, all_names[s..at]).p == 0 { fail(err_no_subset_adapter); }
                s = at + 1;
            }
        }
    }
    // mapping base tensor to out tensor (same shape with base, but different type)
    var trans: Trans[>..] = [];
    var s = inputs[0].names_from;
    let n_ad = inputs.len - 1;
    while s < inputs[0].names_to {
        var e = s;
        while all_names[e] != 0 { e++; }
        let name = all_names[s..e];
        var t_a = true;
        var t_b = true;
        for a in n_ad {
            t_a = t_a && get_tensor(a + 1, str(name, ".lora_a")).p != 0;
            t_b = t_b && get_tensor(a + 1, str(name, ".lora_b")).p != 0;
        }
        let base_tensor = get_tensor(0, name);
        if !t_a && !t_b {
            // only copy
            let cpy = ggml::dup_tensor(ctx_out_ggml, base_tensor);
            ggml::set_name(cpy, name);
            trans.push(Trans { inp: cpy, outt: cpy, is_copy: true, name_from: s, name_to: e });
            gguf::add_tensor(ctx_out, cpy);
        } else if t_a && t_b {
            // need merging
            let ot = ggml::new_tensor_4d(ctx_out_ggml, get_out_tensor_type(base_tensor), ggml::ne(base_tensor, 0),
                                         ggml::ne(base_tensor, 1), ggml::ne(base_tensor, 2), ggml::ne(base_tensor, 3));
            ggml::set_name(ot, name);
            trans.push(Trans { inp: base_tensor, outt: ot, is_copy: false, name_from: s, name_to: e });
            gguf::add_tensor(ctx_out, ot);
        } else {
            fail(str("tensor ", name, " missing either lora_a or lora_b"));
        }
        s = e + 1;
    }
    // placeholder for the meta data
    zeros(fout, gguf::get_meta_size(ctx_out));
    // process base model tensors
    var n_merged = 0;
    for t in trans {
        let name = all_names[t.name_from..t.name_to];
        if !t.is_copy {
            merge_tensor(fout, t.inp, t.outt, name);
            n_merged++;
        } else {
            copy_tensor(fout, t.inp, name);
        }
    }
    // write output metadata
    var data: u8[>..] = [];
    data.resize(gguf::get_meta_size(ctx_out), 0);
    gguf::get_meta_data(ctx_out, data);
    platform::file_seek(fout, 0);
    platform::file_write(fout, data);
    platform::file_close(fout);
    out(str("run_merge : merged ", n_merged, " tensors with lora adapters\n"));
    out(str("run_merge : wrote ", trans.len, " tensors to output file\n"));
    out(str("done, output file is ", p.out_file, "\n"));
}
