// llama.cpp's tools/batched-bench: the time to decode prompts of -npp
// tokens and then generate -ntg tokens, for -npl sequences at once, each
// combination a row (markdown, or JSON lines with --output-format jsonl).
//   batched_bench -m model.gguf -c 2048 -b 2048 -ub 512 -npp 128,256 -ntg 128 -npl 1,2,4 [-pps] [-tgs]
// port-of: tools/batched-bench/batched-bench.cpp, tools/batched-bench/main.cpp
import std;
import os;
import ggml from "../ggml";
import ggml_cpu from "../ggml/cpu";
import ggml_shim from "../llama/ggml_shim";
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

// rand() of the C library, as std::rand(): the tokens it draws are not shown
extern fn c_rand() -> i32 = "rand";

// llama_process in batches of n_batch tokens (decode_helper); the logits of
// the tokens out marks
fn decode_helper(c: context::Context&, m: model::Model&, tokens: const i32[:], pos: const i64[:], seqs: const u64[:],
                 out: const bool[:], n_batch: i64, n_ubatch: i64) {
    var logits: f32[>..] = [];
    var outputs: i32[>..] = [];
    var i = 0;
    while i < tokens.len {
        let n = min(n_batch, tokens.len - i);
        outputs.clear();
        for k in n { if out[i + k] { outputs.push(k as i32); } }
        context::decode_seqs(c, m, tokens[i..i + n], pos[i..i + n], seqs[i..i + n], logits, outputs, n_ubatch);
        i += n;
    }
}

fn main() {
    let args = console::utf8_args();
    arg::usage_text.append(str("\nexample usage:\n\n    ", args[0],
                               " -m model.gguf -c 2048 -b 2048 -ub 512 -npp 128,256,512 -ntg 128,256 -npl 1,2,4,8,16,32 [-pps]\n\n"));
    if !arg::parse(args, arg::Example.Bench) { exit(1); }
    let p = arg::params;
    let is_pp_shared = p.is_pp_shared;
    let is_tg_separate = p.is_tg_separate;
    let n_threads = if p.n_threads > 0 { p.n_threads as! i32 } else { llama::default_threads() };   // postprocess_cpu_params

    var m = model::Model { .. };
    model::n_gpu_layers = p.n_gpu_layers;
    var c = context::Context { .. };
    arg::context_flash_attn(c);
    c.unified = p.kv_unified;
    // enough sequences for every -npl
    c.n_seq_max = if p.n_pl.len == 0 { 1 } else { max(p.n_pl[..]) };
    c.n_ubatch = min(p.n_ubatch, p.n_batch);
    c.n_threads = n_threads;
    let n_ctx = fit::apply(c, p.model_path, p.n_ctx);
    model::load(m, p.model_path);
    if !context::init_checks(c, m) { write_stderr("main: error: failed to create the llama_context\n"); exit(1); }
    context::init(c, m, n_ctx);
    let n_vocab = vocab::n_tokens();
    let n_kv_max = c.n_ctx;
    let n_batch = p.n_batch;
    let n_ubatch = c.n_ubatch;

    var tokens: i32[>..] = [];
    var pos: i64[>..] = [];
    var seqs: u64[>..] = [];
    var out: bool[>..] = [];
    fn clear_batch() { tokens.clear(); pos.clear(); seqs.clear(); out.clear(); }
    fn add(t: i32, ps: i64, s: i64, logits: bool) { tokens.push(t); pos.push(ps); seqs.push(1 << s); out.push(logits); }
    fn rand_token() -> i32 { c_rand() % n_vocab as! i32 }

    // warm up
    for i in 16 { add(rand_token(), i, 0, false); }
    decode_helper(c, m, tokens, pos, seqs, out, n_batch, n_ubatch);

    var o: u8[>..] = [];
    let fa = match p.flash_attn { Auto => -1, Disabled => 0, Enabled => 1 };
    if !p.batched_bench_output_jsonl {
        format(o, "\nllama_batched_bench: n_kv_max = ", n_kv_max, ", n_batch = ", n_batch, ", n_ubatch = ", p.n_ubatch,
               ", flash_attn = ", fa, ", is_pp_shared = ", if is_pp_shared { 1 } else { 0 },
               ", is_tg_separate = ", if is_tg_separate { 1 } else { 0 }, ", n_gpu_layers = ", p.n_gpu_layers,
               ", n_threads = ", n_threads, ", n_threads_batch = ", n_threads, "\n\n");
        o.append("|    PP |     TG |    B |   N_KV |   T_PP s | S_PP t/s |   T_TG s | S_TG t/s |      T s |    S t/s |\n");
        o.append("|-------|--------|------|--------|----------|----------|----------|----------|----------|----------|\n");
        write_stdout(o);
        o.clear();
    }

    for pp in p.n_pp {
        for tg in p.n_tg {
            for pl in p.n_pl {
                let n_ctx_req = if is_pp_shared { (if p.kv_unified { pp } else { pl * pp }) + pl * tg } else { pl * (pp + tg) };
                if n_ctx_req > n_kv_max { continue; }

                clear_batch();
                for j in (if is_pp_shared { 1 } else { pl }) {
                    for i in pp { add(rand_token(), i, j, i == pp - 1); }
                }
                context::clear(c);

                let t_pp_start = ggml::time_us();
                decode_helper(c, m, tokens, pos, seqs, out, n_batch, n_ubatch);
                let t_pp_end = ggml::time_us();

                if is_pp_shared {
                    for i in 1..pl { context::seq_cp(c, 0, i, -1, -1); }
                    if !p.kv_unified {
                        // one dummy token to apply the memory copy
                        clear_batch();
                        add(rand_token(), pp, 0, true);
                        decode_helper(c, m, tokens, pos, seqs, out, n_batch, n_ubatch);
                        context::seq_rm(c, 0, pp, -1);
                    }
                }

                let t_tg_start = ggml::time_us();
                if is_tg_separate {
                    // 0 0 0 ... 1 1 1 ... 2 2 2 ...
                    for j in pl {
                        for i in tg {
                            clear_batch();
                            add(rand_token(), pp + i, j, true);
                            decode_helper(c, m, tokens, pos, seqs, out, n_batch, n_ubatch);
                        }
                    }
                } else {
                    // 0123 0123 0123 ...
                    for i in tg {
                        clear_batch();
                        for j in pl { add(rand_token(), pp + i, j, true); }
                        decode_helper(c, m, tokens, pos, seqs, out, n_batch, n_ubatch);
                    }
                }
                let t_tg_end = ggml::time_us();

                // as llama.cpp: floats
                let t_pp: f32 = (t_pp_end - t_pp_start) / 1000000.0;
                let t_tg: f32 = (t_tg_end - t_tg_start) / 1000000.0;
                let t: f32 = t_pp + t_tg;
                let speed_pp: f32 = (if is_pp_shared { pp } else { pl * pp }) / t_pp;
                let speed_tg: f32 = (pl * tg) / t_tg;
                let speed: f32 = ((if is_pp_shared { pp } else { pl * pp }) + pl * tg) / t;

                if p.batched_bench_output_jsonl {
                    format(o, "{\"n_kv_max\": ", n_kv_max, ", \"n_batch\": ", n_batch, ", \"n_ubatch\": ", p.n_ubatch,
                           ", \"flash_attn\": ", fa, ", \"is_pp_shared\": ", if is_pp_shared { 1 } else { 0 },
                           ", \"n_gpu_layers\": ", p.n_gpu_layers, ", \"n_threads\": ", n_threads, ", \"n_threads_batch\": ", n_threads,
                           ", \"pp\": ", pp, ", \"tg\": ", tg, ", \"pl\": ", pl, ", \"n_kv\": ", n_ctx_req, ", \"t_pp\": ");
                    number::fmt_f(o, 0, 6, t_pp);
                    o.append(", \"speed_pp\": ");
                    number::fmt_f(o, 0, 6, speed_pp);
                    o.append(", \"t_tg\": ");
                    number::fmt_f(o, 0, 6, t_tg);
                    o.append(", \"speed_tg\": ");
                    number::fmt_f(o, 0, 6, speed_tg);
                    o.append(", \"t\": ");
                    number::fmt_f(o, 0, 6, t);
                    o.append(", \"speed\": ");
                    number::fmt_f(o, 0, 6, speed);
                    o.append("}\n");
                } else {
                    o.push('|');
                    format_int(o, pp, 10, 6, ' ');
                    o.append(" | ");
                    format_int(o, tg, 10, 6, ' ');
                    o.append(" | ");
                    format_int(o, pl, 10, 4, ' ');
                    o.append(" | ");
                    format_int(o, n_ctx_req, 10, 6, ' ');
                    o.append(" | ");
                    number::fmt_f(o, 8, 3, t_pp);
                    o.append(" | ");
                    number::fmt_f(o, 8, 2, speed_pp);
                    o.append(" | ");
                    number::fmt_f(o, 8, 3, t_tg);
                    o.append(" | ");
                    number::fmt_f(o, 8, 2, speed_tg);
                    o.append(" | ");
                    number::fmt_f(o, 8, 3, t);
                    o.append(" | ");
                    number::fmt_f(o, 8, 2, speed);
                    o.append(" |\n");
                }
                write_stdout(o);
                o.clear();
                flush_stdout();
            }
        }
    }
    write_stdout("\n");
}
