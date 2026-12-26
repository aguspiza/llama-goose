// llama.cpp's tools/results: the logits of every token of a prompt, written
// to a GGUF file with the tokens and the model's path (-o); with --check,
// compared with such a file instead, by their normalized mean squared error.
//   results -m model.gguf -p "..." -o results.gguf [--check]
// port-of: tools/results/results.cpp
import std;
import os;
import binary;
import ggml from "../ggml";
import ggml_cpu from "../ggml/cpu";
import ggml_shim from "../llama/ggml_shim";
import ggml.gguf;
import llama from "../llama";
import platform from "../llama/platform";
import llama.vocab;
import llama.model;
import llama.context;
import common from "../common";
import common.console;
import common.number;
import common.fit;
import common.arg;
import common.cvec;
import common.adapters;

// mse(a, b) / mse(a, 0), each term as C computes it: the floats' products,
// summed in double
fn nmse(a: const f32[:], b: const f32[:]) -> f64 {
    assert(a.len == b.len);
    var mse_a_b: f64 = 0.0;
    var mse_a_0: f64 = 0.0;
    for i in a.len {
        let d: f32 = a[i] - b[i];
        let dd: f32 = d * d;
        let aa: f32 = a[i] * a[i];
        mse_a_b += dd;
        mse_a_0 += aa;
    }
    return mse_a_b / mse_a_0;
}

// The bytes of the tensor `name` in the GGUF file path, from its data.
fn load_tensor_data(meta: gguf::Ctx, file: const u8[:], name: const u8[:], size: i64) -> const u8[:] {
    let tid = gguf::find_tensor(meta, name);
    let offset = gguf::get_data_offset(meta) + gguf::get_tensor_offset(meta, tid);
    assert(size == gguf::get_tensor_size(meta, tid));
    guard offset + size <= file.len else { abort("fread failed"); }
    return file[offset..offset + size];
}

fn main() {
    let args = console::utf8_args();
    if !arg::parse(args, arg::Example.Results) { exit(1); }
    let p = arg::params;
    if p.out_file.len == 0 {
        write_stderr("main: an output file must be specified");
        exit(1);
    }

    // common_init_from_params
    var m = model::Model { .. };
    model::n_gpu_layers = p.n_gpu_layers;
    var c = context::Context { .. };
    arg::context_flash_attn(c);
    c.n_ubatch = min(p.n_ubatch, p.n_batch);
    c.n_threads = if p.n_threads > 0 { p.n_threads as! i32 } else { llama::default_threads() };
    let n_ctx = fit::apply(c, p.model_path, p.n_ctx);
    model::load(m, p.model_path);
    // the LoRA adapters, before the context (common_init_result): without them, no context
    if !adapters::load(m) || !adapters::context_ok(c, m) {
        adapters::no_context();
        // (llama.cpp's program goes on with no context and crashes)
        exit(1);
    }
    context::init(c, m, n_ctx);
    // the control vectors (common_init_from_params), without them if they cannot be, nor the adapters
    if cvec::apply(m) { adapters::apply(); }
    let n_vocab = vocab::n_tokens();

    // get_logits: the prompt with BOS as the vocab adds it, every token an output
    var tokens: i32[>..] = [];
    vocab::tokenize(p.prompt, true, false, tokens);
    assert(tokens.len <= c.n_ctx);
    var pos: i64[>..] = [];
    var seqs: u64[>..] = [];
    var outputs: i32[>..] = [];
    for t, i in tokens { pos.push(i); seqs.push(1); outputs.push(i as! i32); }
    var logits: f32[>..] = [];
    context::decode_seqs(c, m, tokens, pos, seqs, logits, outputs, c.n_ubatch);
    assert(logits.len == tokens.len * n_vocab);

    if p.check {
        write_stderr(str("main: loading results from ", p.out_file, "...\n"));
        let meta = gguf::init_from_file(p.out_file);
        guard meta.p != 0 else { abort("failed to open results file"); }
        var path_model: u8[>..] = [];
        gguf::get_val_str(meta, gguf::find_key(meta, "path_model"), path_model);
        assert(path_model == p.model_path);
        var file: u8[>..] = [];
        guard read_file(p.out_file, file) else { abort("failed to open results file"); }
        let tbytes = load_tensor_data(meta, file, "tokens", tokens.len * 4);
        for t, i in tokens {
            let d, _ = binary::read_i32le(tbytes, 4 * i);
            assert(d == t);
        }
        let lbytes = load_tensor_data(meta, file, "logits", logits.len * 4);
        var disk: f32[>..] = [];
        for i in logits.len {
            let x, _ = binary::read_f32le(lbytes, 4 * i);
            disk.push(x);
        }
        let v = nmse(disk, logits);
        var line: u8[>..] = [];
        line.append("main: NMSE=");
        var buf: u8[64] = [0; 64];
        let n = number::c_fmt_exp(buf[..], 3, v);
        line.append(buf[..n]);
        line.push('\n');
        write_stderr(line);
        if v > 1e-6 {
            write_stdout("\x1b[1;31mFAIL\x1b[0m\n");
            exit(1);
        }
        write_stdout("\x1b[1;32mOK\x1b[0m\n");
        return;
    }

    // the tokens and the logits, as tensors of a context that holds them
    let size_tokens = tokens.len * 4 + ggml::tensor_overhead();
    let size_logits = logits.len * 4 + ggml::tensor_overhead();
    let ctx = ggml::init(size_tokens + size_logits, false);
    let out = gguf::init_empty();
    gguf::set_val_str(out, "path_model", p.model_path);
    let t_tokens = ggml::new_tensor_1d(ctx, ggml::TYPE_I32, tokens.len);
    ggml::set_name(t_tokens, "tokens");
    ggml::tensor_set_data(t_tokens, bytes_of(tokens));
    gguf::add_tensor(out, t_tokens);
    let t_logits = ggml::new_tensor_2d(ctx, ggml::TYPE_F32, tokens.len, n_vocab);
    ggml::set_name(t_logits, "logits");
    ggml::tensor_set_data(t_logits, bytes_of(logits));
    gguf::add_tensor(out, t_logits);
    write_stderr(str("main: writing results to ", p.out_file, "...\n"));
    guard gguf::write_to_file(out, p.out_file, false) else { abort(str("failed to write ", p.out_file)); }
}
