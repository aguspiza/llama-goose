// llama.cpp's llama-cvector-generator: a control vector from pairs of
// positive and negative prompts. Each pair is run through the model and the
// output of every layer but the last (the nodes named l_out, read by the
// scheduler's eval callback) kept; their differences, without the rows of
// no difference, give each layer's direction, by PCA (power iteration in a
// ggml graph, from a random start seeded by the clock) or by their mean.
//   cvector_generator -m model.gguf [--positive-file p.txt --negative-file n.txt] [--method mean] [-o out.gguf]
// port-of: tools/cvector-generator/cvector-generator.cpp
// port-of: tools/cvector-generator/mean.hpp
// port-of: tools/cvector-generator/pca.hpp
import std;
import os;
import ffi;
import math;
import ggml from "../ggml";
import ggml_cpu from "../ggml/cpu";
import ggml_shim from "../llama/ggml_shim";
import ggml.gguf;
import llama from "../llama";
import platform from "../llama/platform";
import llama.vocab;
import llama.model;
import llama.backend;
import llama.context;
import common from "../common";
import common.download;
import common.console;
import common.arg;
import common.cvec;
import common.adapters;
import common.fit;
import common.number;
import eval_hook from "./eval_hook";

let GGML_DEFAULT_GRAPH_SIZE = 2048;

fn out(s: const u8[:]) { write_stdout(s); }

fn f6(line: u8[>..]&, v: f32) { number::fmt_f(line, 0, 6, v); }

//
// callback_data: what the eval callback keeps of each run (in globals: the
// callback makes nothing on a data stack, ADR 0008)
//

var cb_n_tokens = 0;
var cb_is_eval_pos = true;
var cb_name: u8[>..] = [];
// the l_out tensors of a run, one layer after another: [n_embd, n_tokens] each
var pos_data: f32[>..] = [];
var neg_data: f32[>..] = [];
var pos_ne0: i64[>..] = [];       // per layer saved: ne0 and ne1
var pos_ne1: i64[>..] = [];
var neg_ne0: i64[>..] = [];
var neg_ne1: i64[>..] = [];

export "eval_hook_node" fn cb_eval(tp: i64, ask: bool) -> bool {
    let t = ggml::Tensor { p: tp };
    cb_name.clear();
    ggml::tensor_name(t, cb_name);
    let is_l_out = cb_name.len >= 5 && cb_name[..5] == "l_out";
    if ask { return is_l_out; }
    if !is_l_out || ggml::ne(t, 1) != cb_n_tokens { return true; }
    // save_tensor_for_layer
    assert(ggml::tensor_type(t) == ggml::TYPE_F32);
    let ne0 = ggml::ne(t, 0);
    let ne1 = ggml::ne(t, 1);
    let n = ne0 * ne1;
    if cb_is_eval_pos {
        let at = pos_data.len;
        pos_data.resize(at + n, 0.0);
        ggml::backend_get_f32(t, pos_data[at..at + n], 0);
        pos_ne0.push(ne0);
        pos_ne1.push(ne1);
    } else {
        let at = neg_data.len;
        neg_data.resize(at + n, 0.0);
        ggml::backend_get_f32(t, neg_data[at..at + n], 0);
        neg_ne0.push(ne0);
        neg_ne1.push(ne1);
    }
    return true;
}

// The differences of the layers so far, without their rows of no
// difference, appended to the layers' rows (calc_diff, filter_nonzero_rows,
// concat_diff_tmp).
struct Chunk { layer: i64, from: i64, n_rows: i64 }
var diff_rows: f32[>..] = [];
var chunks: Chunk[>..] = [];

fn calc_diff(n_layers: i64) {
    guard pos_ne0.len == n_layers - 1 else { abort("GGML_ASSERT((int) diff_filtered.size() == n_layers - 1) failed"); }
    var off = 0;
    for il in pos_ne0.len {
        let ne0 = pos_ne0[il];
        let ne1 = pos_ne1[il];
        let n = ne0 * ne1;
        for j in n { pos_data[off + j] -= neg_data[off + j]; }
        // a row is "all zeros" when none of its values is above eps (a negative one is not)
        let eps: f32 = 1e-6;
        let from = diff_rows.len;
        var n_nonzero = 0;
        for row in ne1 {
            var zero = true;
            for col in ne0 { if pos_data[off + row * ne0 + col] > eps { zero = false; break; } }
            if !zero {
                diff_rows.append(pos_data[off + row * ne0..off + (row + 1) * ne0]);
                n_nonzero++;
            }
        }
        guard n_nonzero > 0 else { abort("GGML_ASSERT(n_nonzero_rows > 0) failed"); }
        chunks.push(Chunk { layer: il, from: from, n_rows: n_nonzero });
        off += n;
    }
}

fn reset() {
    pos_data.clear();
    neg_data.clear();
    pos_ne0.clear();
    pos_ne1.clear();
    neg_ne0.clear();
    neg_ne1.clear();
}

// print_debug_tensor: its name, type and shape, and its first six values
fn print_debug_tensor(name: const u8[:], ne0: i64, ne1: i64, data: const f32[:]) {
    var line: u8[>..] = [];
    format(line, "print_debug_tensor: ", name, " (f32): [", ne0, ", ", ne1, "]\n");
    format(line, "print_debug_tensor: ", name, "[0] = [");
    for i in 6 {
        line.push(' ');
        f6(line, if i < data.len { data[i] } else { 0.0 });
        line.push(',');
    }
    line.append(" ... ]\n");
    out(line);
}

// ctrlvec_load_prompt_file: its lines (std::ifstream's text mode on
// Windows), the empty ones skipped, their escapes processed; NUL-separated.
fn load_prompt_file(path: const u8[:], dst: u8[>..]&) -> i64 {
    var data: u8[>..] = [];
    if !read_file(path, data) {
        write_stderr(str("error: unable to open file: ", path, "\n"));
        exit(1);
    }
    if arg::DIR_SEP == '\\' {
        var n = 0;
        var i = 0;
        while i < data.len {
            let c = data[i];
            if c == 0x1A { break; }
            if c == '\r' && i + 1 < data.len && data[i + 1] == '\n' { i++; continue; }
            data[n] = c;
            n++;
            i++;
        }
        data.resize(n, 0);
    }
    var count = 0;
    var start = 0;
    while start < data.len {
        var end = start;
        while end < data.len && data[end] != '\n' { end++; }
        if end > start {
            var line: u8[>..] = [];
            line.append(data[start..end]);
            arg::process_escapes(line);
            dst.append(line);
            dst.push(0);
            count++;
        }
        start = end + 1;
    }
    return count;
}

fn nth(list: const u8[:], k: i64) -> const u8[:] {
    var start = 0;
    var i = 0;
    for c, j in list {
        if c != 0 { continue; }
        if i == k { return list[start..j]; }
        i++;
        start = j + 1;
    }
    return list[0..0];
}

fn tokens_to_str(tokens: const i32[:]) -> u8[>..] {
    var s: u8[>..] = [];
    for t in tokens { vocab::token_to_piece(t, s, 0, true); }
    return s;
}

//
// mean
//

fn run_mean(v_diff: const f32[:], v_from: const i64[:], n_rows: const i64[:], n_embd: i64, v_final: f32[>..]&) {
    out("run: Running mean...\n");
    for il in v_from.len {
        let base = v_from[il];
        let nr = n_rows[il];
        for ic in n_embd {
            var f: f32 = 0.0;
            for ir in nr { f += v_diff[base + ir * n_embd + ic]; }
            f /= nr;
            v_final[il * n_embd + ic] = f;
        }
        // normalize output vector
        var norm: f32 = 0.0;
        for i in n_embd {
            let f = v_final[il * n_embd + i];
            norm += f * f;
        }
        let n64: f64 = norm;
        norm = sqrt(n64) as! f32;
        for i in n_embd { v_final[il * n_embd + i] = v_final[il * n_embd + i] / norm; }
        out(str("run: Done layer ", il + 1, " / ", v_from.len, "\n"));
    }
}

//
// PCA (power iteration)
//

// std::default_random_engine (minstd_rand0) with std::uniform_real_distribution<float>(0, 1), as libstdc++ draws it
var rng_x: i64 = 1;

fn rng_seed(s: u64) {
    rng_x = (s % 2147483647) as! i64;
    if rng_x == 0 { rng_x = 1; }
}

fn rng_uniform() -> f32 {
    rng_x = rng_x * 16807 % 2147483647;
    let r: f32 = 2147483648.0;
    var v: f32 = (rng_x - 1) / r;
    if v >= 1.0 { v = 0.99999994; }   // nextafter(1.0f, 0.0f)
    return v;
}

fn power_iteration(n_threads: i32, n_batch: i64, n_iterations: i64, i_layer: i64, n_layers: i64,
                   input: const f32[:], n_samples: i64, n_embd: i64, output: f32[:]) {
    // pca_model
    let backend = ggml::backend_cpu_init();
    let ctx = ggml::init(ggml::tensor_overhead() * 4, true);
    let dev_input = ggml::new_tensor_2d(ctx, ggml::TYPE_F32, n_samples, n_embd);
    let dev_square = ggml::new_tensor_2d(ctx, ggml::TYPE_F32, n_embd, n_embd);
    let dev_eigenvector = ggml::new_tensor_1d(ctx, ggml::TYPE_F32, n_embd);
    ggml::set_name(dev_input, "dev_input");
    ggml::set_name(dev_square, "dev_square");
    ggml::set_name(dev_eigenvector, "dev_eigenvector");
    let buffer = ggml::backend_alloc_ctx_tensors(ctx, backend);
    ggml::backend_set_f32(dev_input, input);
    // initialize eigenvector to random normalized vector
    var random_vec: f32[>..] = [];
    rng_seed((number::c_time() & 0xFFFFFFFF) as! u64);   // static_cast<unsigned int>(std::time(0))
    var sum_sqr: f32 = 0.0;
    for i in n_embd {
        let f = rng_uniform();
        sum_sqr += f * f;
        random_vec.push(f);
    }
    let random_vec_norm: f32 = sqrt(sum_sqr);
    for i in n_embd { random_vec[i] /= random_vec_norm; }
    ggml::backend_set_f32(dev_eigenvector, random_vec);

    let allocr = ggml::gallocr_new(backend);
    let tolerance: f32 = 1e-7;
    var last_eigenvector = ggml::NONE;
    let n_iters = n_iterations / n_batch;
    var eigenvectors: ggml::Tensor[>..] = [];
    var distances: f32[>..] = [];
    // the graph's context lives until the next one is made: its tensors (the
    // eigenvectors) are read after (llama.cpp's is a static buffer)
    var ctx_prev = ggml::Ctx { p: 0 };
    for iter in n_iters {
        let calc_square = iter == 0;
        // build_graph_piter
        if ctx_prev.p != 0 { ggml::free(ctx_prev); }
        let ctx0 = ggml::init(ggml::tensor_overhead() * GGML_DEFAULT_GRAPH_SIZE + ggml::graph_overhead(), true);
        ctx_prev = ctx0;
        let gf = ggml::new_graph_custom(ctx0, GGML_DEFAULT_GRAPH_SIZE, false);
        var tmp_square = ggml::NONE;
        if calc_square {
            tmp_square = ggml::mul_mat(ctx0, dev_input, dev_input);
            ggml::set_name(tmp_square, "tmp_square");
        }
        var old_eigen = dev_eigenvector;
        let input_square = if calc_square { tmp_square } else { dev_square };
        var dist_t: ggml::Tensor[>..] = [];
        eigenvectors.clear();
        for i in n_batch {
            var b_tensor = ggml::mul_mat(ctx0, input_square, old_eigen);
            ggml::set_name(b_tensor, "b_tensor");
            b_tensor = ggml::div_inplace(ctx0, b_tensor, ggml::sqrt_inplace(ctx0, ggml::sum_rows(ctx0, ggml::sqr(ctx0, b_tensor))));
            ggml::set_name(b_tensor, str("b_tensor_norm_", i));
            let new_sub_old = ggml::add(ctx0, old_eigen, ggml::scale(ctx0, b_tensor, -1.0));
            let distance = ggml::sqrt_inplace(ctx0, ggml::sum_rows(ctx0, ggml::sqr_inplace(ctx0, new_sub_old)));
            ggml::set_name(distance, str("distance_", i));
            old_eigen = b_tensor;
            ggml::build_forward_expand(gf, distance);
            eigenvectors.push(b_tensor);
            dist_t.push(distance);
        }
        // compute_piter
        ggml::gallocr_alloc_graph(allocr, gf);
        ggml::backend_cpu_set_n_threads(backend, n_threads);
        ggml::backend_graph_compute(backend, gf);
        distances.clear();
        var d: f32[1] = [0.0];
        for t in dist_t {
            ggml::backend_get_f32(t, d[..], 0);
            distances.push(d[0]);
        }
        for k in distances.len {
            last_eigenvector = eigenvectors[k];
            if distances[k] < tolerance { break; }
        }
        if calc_square { ggml::backend_tensor_copy(tmp_square, dev_square); }
        ggml::backend_tensor_copy(last_eigenvector, dev_eigenvector);
        out(str("power_iteration: layer ", i_layer + 1, "/", n_layers, ", iteration: ", iter + 1, " / total: ", n_iters,
                " (batch = ", n_batch, ") ...\n"));
    }
    ggml::backend_get_f32(last_eigenvector, output, 0);
    if ctx_prev.p != 0 { ggml::free(ctx_prev); }
    ggml::gallocr_free(allocr);
    ggml::free(ctx);
    ggml::backend_buffer_free(buffer);
    ggml::backend_free(backend);
}

fn main() {
    let args = console::utf8_args();
    arg::params.out_file.clear();
    arg::params.out_file.append("control_vector.gguf");
    let a0 = args[0];
    arg::usage_text.append(str("\nexample usage:\n",
                               "\n    CPU only:   ", a0, " -m ./llama-3.Q4_K_M.gguf\n",
                               "\n    with GPU:   ", a0, " -m ./llama-3.Q4_K_M.gguf -ngl 99\n",
                               "\n    advanced:   ", a0, " -m ./llama-3.Q4_K_M.gguf -ngl 99 --pca-iter 2000 --pca-batch 100\n",
                               "\n    using mean: ", a0, " -m ./llama-3.Q4_K_M.gguf --method mean\n",
                               "\n"));
    if !arg::parse(args, arg::Example.CvectorGenerator) { exit(1); }
    let p .= arg::params;
    if p.n_pca_iterations % p.n_pca_batch != 0 {
        write_stderr("PCA iterations must by multiply of PCA batch size\n");
        exit(1);
    }

    var m = model::Model { .. };
    model::n_gpu_layers = p.n_gpu_layers;
    let n_threads = if p.n_threads > 0 { p.n_threads as! i32 } else { llama::default_threads() };
    var c = context::Context { n_threads: n_threads, .. };
    arg::context_flash_attn(c);
    c.n_ubatch = min(p.n_ubatch, p.n_batch);
    c.cpu_sched = true;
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
    // pass the callback to the backend scheduler
    eval_hook::set(c.sched);

    let n_layers = m.hp.n_layer as i64;
    let n_embd = m.hp.n_embd as i64;
    // get model hint param (a.k.a model arch name)
    var model_hint: u8[>..] = [];
    let ak = gguf::find_key(m.meta, "general.architecture");
    if ak >= 0 { gguf::get_val_str(m.meta, ak, model_hint); }
    if model_hint.len > 127 { model_hint.resize(127, 0); }

    // prepare_entries
    var positive: u8[>..] = [];
    var negative: u8[>..] = [];
    let n_pos = load_prompt_file(p.cvector_positive_file, positive);
    let n_neg = load_prompt_file(p.cvector_negative_file, negative);
    var n_entries = n_pos;
    if n_pos != n_neg {
        write_stderr("number of positive and negative prompts must be equal\n");
        n_entries = 0;
    } else if n_pos == 0 {
        write_stderr("must provide at least one prompt pair\n");
    }

    // pretokenize everything
    var pad_tokens: i32[>..] = [];
    vocab::tokenize(" ", false, false, pad_tokens);
    let pad_tok = pad_tokens[pad_tokens.len - 1];
    var toks_pos: i32[>..] = [];
    var toks_neg: i32[>..] = [];
    var from_pos: i64[>..] = [];
    var from_neg: i64[>..] = [];
    var max_len: i64[>..] = [];
    var n_total_tokens = 0;
    var tp: i32[>..] = [];
    var tn: i32[>..] = [];
    for i in n_entries {
        tp.clear();
        tn.clear();
        vocab::tokenize(nth(positive, i), vocab::add_bos, true, tp);
        vocab::tokenize(nth(negative, i), vocab::add_bos, true, tn);
        let ml = max(tp.len, tn.len);
        while tp.len < ml { tp.push(pad_tok); }
        while tn.len < ml { tn.push(pad_tok); }
        from_pos.push(toks_pos.len);
        toks_pos.append(tp);
        from_neg.push(toks_neg.len);
        toks_neg.append(tn);
        max_len.push(ml);
        n_total_tokens += 2 * ml;
    }
    out(str("n_total_tokens: ", n_total_tokens, "\n"));

    var logits: f32[>..] = [];
    for i in n_entries {
        let ml = max_len[i];
        let pos = toks_pos[from_pos[i]..from_pos[i] + ml];
        let neg = toks_neg[from_neg[i]..from_neg[i] + ml];
        cb_n_tokens = ml;
        out(str("Evaluating prompt[", i + 1, "/", n_entries, "]: \"", tokens_to_str(pos), "\" - \"", tokens_to_str(neg),
                "\" (", ml, " tokens)\n"));
        cb_is_eval_pos = true;
        context::clear(c);
        context::decode(c, m, pos, logits);
        cb_is_eval_pos = false;
        context::clear(c);
        context::decode(c, m, neg, logits);
        // calculate diff and remove all zero rows, then concat
        calc_diff(n_layers);
        reset();
    }

    // done with the model
    out("Done evaluate prompts, unload model...\n");
    let use_pca = !p.cvector_mean;

    // build_v_diff: each layer's rows together, transposed for PCA
    out("build_v_diff\n");
    var v_diff: f32[>..] = [];
    var v_from: i64[>..] = [];
    var v_rows: i64[>..] = [];
    for il in n_layers - 1 {
        var rows: f32[>..] = [];
        for ch in chunks {
            if ch.layer == il { rows.append(diff_rows[ch.from..ch.from + ch.n_rows * n_embd]); }
        }
        let n_rows = rows.len / n_embd;
        v_from.push(v_diff.len);
        v_rows.push(n_rows);
        if use_pca {
            // [n_rows, n_embd]: element (ir, ic) at ic * n_rows + ir
            let at = v_diff.len;
            v_diff.resize(at + rows.len, 0.0);
            for ir in n_rows { for ic in n_embd { v_diff[at + ic * n_rows + ir] = rows[ir * n_embd + ic]; } }
            print_debug_tensor(str("diff_", il), n_rows, n_embd, v_diff[at..]);
        } else {
            let at = v_diff.len;
            v_diff.append(rows);
            print_debug_tensor(str("diff_", il), n_embd, n_rows, v_diff[at..]);
        }
    }

    var v_final: f32[>..] = [];
    v_final.resize((n_layers - 1) * n_embd, 0.0);
    if use_pca {
        out("run_pca: Running PCA...\n");
        for il in n_layers - 1 {
            let n_rows = v_rows[il];
            power_iteration(n_threads, p.n_pca_batch, p.n_pca_iterations, il, n_layers - 1,
                            v_diff[v_from[il]..v_from[il] + n_rows * n_embd], n_rows, n_embd,
                            v_final[il * n_embd..(il + 1) * n_embd]);
            out(str("run_pca: Done layer ", il + 1, " / ", n_layers - 1, "\n"));
        }
    } else {
        run_mean(v_diff, v_from, v_rows, n_embd, v_final);
    }

    // export_gguf
    let meta = gguf::init_empty();
    gguf::set_val_str(meta, "general.architecture", "controlvector");
    gguf::set_val_str(meta, "controlvector.model_hint", model_hint);
    gguf::set_val_i32(meta, "controlvector.layer_count", (n_layers - 1) as! i32);
    let ctx_out = ggml::init(ggml::tensor_overhead() * (n_layers - 1) + 16 * (n_layers - 1) * pad16(n_embd * 4), false);
    for il in n_layers - 1 {
        let t = ggml::new_tensor_1d(ctx_out, ggml::TYPE_F32, n_embd);
        let name = str("direction.", il + 1);
        ggml::set_name(t, name);
        ggml::write_f32(t, v_final[il * n_embd..(il + 1) * n_embd]);
        gguf::add_tensor(meta, t);
        print_debug_tensor(name, n_embd, 1, v_final[il * n_embd..(il + 1) * n_embd]);
        out(str("Added tensor: ", name, "\n"));
    }
    out("export_gguf: writing file...\n");
    gguf::write_to_file(meta, p.out_file, false);
    out(str("export_gguf: wrote file '", p.out_file, "'\n"));
    gguf::free(meta);
    ggml::free(ctx_out);
}

fn pad16(n: i64) -> i64 { (n + 15) / 16 * 16 }
