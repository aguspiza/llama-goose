// llama.cpp's examples/embedding: the embeddings of the prompt's lines (one
// per line, or per token without pooling), several lines in one batch, each
// a sequence of a cache unified for them, normalized, then printed: a part
// of each and their cosine similarities, or as JSON, arrays or plain lines.
//   embedding -m model.gguf -p "text" [--pooling mean|cls|last|none]
//             [--embd-normalize N] [--embd-output-format json|json+|array|raw]
// The arguments are llama-embedding's (common/arg; -h lists them). With
// rank pooling (a reranker) a line is a query and a document, split at
// --cls-separator. Not ported: a stream per sequence (-np without -kvu),
// and more than 64 lines in one batch.
// port-of: examples/embedding/embedding.cpp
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
import common.download;
import common.arg;
import common.fit;
import common.cvec;
import common.adapters;
import common.embd;
import common.number;
import llama.sampler;

// llama_max_parallel_sequences: the sequences a batch may hold
let MAX_SEQ = 256;

// split_lines: s cut at each separator, the last part included.
fn split_lines(s: const u8[:], sep: const u8[:], out: u8[>..]&) {
    var start = 0;
    loop {
        let at = if sep.len > 0 { find(s[start..], sep) } else { -1 };
        if at < 0 { break; }
        out.append(s[start..start + at]);
        out.push(0);
        start += at + sep.len;
    }
    out.append(s[start..]);
    out.push(0);
}

fn nth(list: const u8[:], n: i64) -> const u8[:] {
    var start = 0;
    var k = 0;
    for b, i in list {
        guard b == 0 else { continue; }
        if k == n { return list[start..i]; }
        k++;
        start = i + 1;
    }
    return "";
}

// printf's %W.Ps: at most P bytes of s, right-aligned in W.
fn fmt_s(out: u8[>..]&, width: i64, prec: i64, s: const u8[:]) {
    let t = s[..min(prec, s.len)];
    for _ in t.len..width { out.push(' '); }
    out.append(t);
}

fn fmt_f(out: u8[>..]&, width: i64, prec: i64, v: f32) { number::fmt_f(out, width, prec, v); }

fn main() {
    let args = console::utf8_args();
    if !arg::parse(args, arg::Example.Embedding) { exit(1); }
    var p = arg::params;
    p.embedding = true;
    // more sequences than lines are known: the cache unified for any number of them
    if p.n_parallel == 1 {
        write_stderr("main: n_parallel == 1 -> unified KV cache is enabled\n");
        p.kv_unified = true;
        p.n_parallel = MAX_SEQ;
    }
    guard p.kv_unified else { abort("embeddings with a stream per sequence (-np without -kvu): not ported yet"); }

    // the whole context in a batch; one ubatch, unless the attention is said to be causal
    var n_batch = p.n_batch;
    if n_batch < p.n_ctx {
        write_stderr(str("main: setting batch size to ", p.n_ctx, "\n"));
        n_batch = p.n_ctx;
    }
    let n_ubatch = if p.attention_type != 0 { n_batch } else { p.n_ubatch };

    var c = context::Context { .. };
    arg::context_params(c);
    c.unified = true;
    c.n_seq_max = min(p.n_parallel, 64);
    c.n_pool = max(64, p.n_parallel);
    c.embeddings = true;
    c.n_ubatch = min(n_batch, n_ubatch);
    // common_init_from_params: --fit, then the model
    let n_ctx = fit::apply(c, p.model_path, p.n_ctx);
    var m = model::Model { .. };
    model::n_gpu_layers = p.n_gpu_layers;
    model::load(m, p.model_path);
    // the LoRA adapters, before the context (common_init_result): without them, no context
    guard adapters::load(m) else {
        adapters::no_context();
        // (llama.cpp's program goes on with no context and crashes)
        exit(1);
    }
    c.pooling = context::resolve_pooling(p.pooling_type, m.hp);
    // the context's (llama_context): its batch no larger than the context, its ubatch than
    // that, with a causal attention (cparams.causal_attn: the model's, unless --attention)
    let n_ctx_req = if n_ctx > 0 { n_ctx } else { m.hp.n_ctx_train as i64 };
    let causal = if p.attention_type < 0 { m.hp.causal_attn } else { p.attention_type == 0 };
    if causal { c.n_ubatch = min(n_ctx_req, c.n_ubatch); }
    if !adapters::context_ok(c, m) {
        adapters::no_context();
        exit(1);
    }
    context::init(c, m, n_ctx_req);
    // the control vectors (common_init_from_params), without them if they cannot be, nor the adapters
    if cvec::apply(m) { adapters::apply(); }
    let pooling = c.pooling;
    if model::has_encoder(m) { abort("encoder models: not ported here"); }
    if c.n_ctx > m.hp.n_ctx_train {
        write_stderr(str("main: warning: model was trained on only ", m.hp.n_ctx_train, " context tokens (", c.n_ctx, " specified)\n"));
    }

    var prompts: u8[>..] = [];
    split_lines(p.prompt, p.embd_sep, prompts);
    var n_prompts = 0;
    for b in prompts { if b == 0 { n_prompts++; } }

    // the lines' tokens, and where each starts
    var inputs: i32[>..] = [];
    var starts: i64[>..] = [];
    // a reranker's pairs: through the model's rerank template, else with its EOS and SEP between them
    var rerank_tmpl: u8[>..] = [];
    let has_rerank_tmpl = sampler::meta_str(m.meta, "tokenizer.chat_template.rerank", rerank_tmpl);
    fn replace_all(t: u8[>..]&, what: const u8[:], with: const u8[:]) {
        var o: u8[>..] = [];
        var i = 0;
        while i < t.len {
            if i + what.len <= t.len && t[i..i + what.len] == what { o.append(with); i += what.len; } else { o.push(t[i]); i++; }
        }
        t.clear();
        t.append(o);
    }
    for k in n_prompts {
        var inp: i32[>..] = [];
        let prompt = nth(prompts, k);
        if pooling == context::Pooling.Rank && find(prompt, p.cls_sep) >= 0 {
            var pairs: u8[>..] = [];
            split_lines(prompt, p.cls_sep, pairs);
            var final_prompt: u8[>..] = [];
            if has_rerank_tmpl {
                final_prompt.append(rerank_tmpl);
                replace_all(final_prompt, "{query}", nth(pairs, 0));
                replace_all(final_prompt, "{document}", nth(pairs, 1));
            } else {
                var n_pairs = 0;
                for b in pairs { if b == 0 { n_pairs++; } }
                for i in n_pairs {
                    final_prompt.append(nth(pairs, i));
                    if i != n_pairs - 1 {
                        if vocab::add_eos { vocab::token_to_piece(vocab::special_eos_id, final_prompt, 0, true); }
                        if vocab::add_sep { vocab::token_to_piece(vocab::special_sep_id, final_prompt, 0, true); }
                    }
                }
            }
            vocab::tokenize(final_prompt, true, true, inp);
        } else {
            vocab::tokenize(prompt, true, true, inp);
        }
        if inp.len > n_batch {
            write_stderr(str("main: number of tokens in input line (", inp.len, ") exceeds batch size (", n_batch, "), increase batch size and re-run\n"));
            exit(1);
        }
        starts.push(inputs.len);
        inputs.append(inp);
    }
    starts.push(inputs.len);
    fn input(k: i64) -> const i32[:] { inputs[starts[k]..starts[k + 1]] }
    for k in n_prompts {
        let inp = input(k);
        if inp.len == 0 || (inp[inp.len - 1] != vocab::special_sep_id && inp[inp.len - 1] != vocab::special_eos_id) {
            write_stderr("main: last token in the prompt is not SEP or EOS\n");
            write_stderr("main: 'tokenizer.ggml.add_eos_token' should be set to 'true' in the GGUF header\n");
        }
    }
    if p.verbose_prompt {
        for k in n_prompts {
            let inp = input(k);
            write_stderr(str("main: prompt ", k, ": '", nth(prompts, k), "'\n"));
            write_stderr(str("main: number of tokens in prompt = ", inp.len, "\n"));
            var o: u8[>..] = [];
            for t in inp {
                var pc: u8[>..] = [];
                vocab::token_to_piece(t, pc, 0, true);
                let id = str(t);
                for _ in id.len..6 { o.push(' '); }
                o.append(str(id, " -> '", pc, "'\n"));
            }
            o.append("\n\n");
            write_stdout(o);
        }
    }

    let n_embd_count = if pooling == context::Pooling.None { inputs.len } else { n_prompts };
    let n_embd = model::n_embd_out(m.hp);
    var emb: f32[>..] = [];
    emb.resize(n_embd_count * n_embd, 0.0);

    // batch_decode: the batch's sequences, their embeddings normalized from out on
    var tokens: i32[>..] = [];
    var pos: i64[>..] = [];
    var seqs: u64[>..] = [];
    var logits: f32[>..] = [];
    fn batch_decode(out: i64, n_seq: i64) {
        context::clear(c);
        write_stderr(str("batch_decode: n_tokens = ", tokens.len, ", n_seq = ", n_seq, "\n"));
        var outputs: i32[>..] = [];
        for i in tokens.len { outputs.push(i as i32); }
        context::decode_seqs(c, m, tokens, pos, seqs, logits, outputs, c.n_ubatch);
        for i in tokens.len {
            if pooling == context::Pooling.None {
                embd::normalize(context::embd_out[i * n_embd..(i + 1) * n_embd], emb[(out + i) * n_embd..(out + i + 1) * n_embd], p.embd_normalize);
            } else {
                // a reranker's scores, n_cls_out of them (llama.cpp reads n_embd from there: past them)
                let s = ctz(seqs[i]);
                let e = context::embeddings_seq(s);
                embd::normalize(e, emb[(out + s) * n_embd..(out + s) * n_embd + e.len], p.embd_normalize);
            }
        }
    }
    var e = 0;
    var s = 0;
    for k in n_prompts {
        let inp = input(k);
        if tokens.len + inp.len > n_batch || s >= MAX_SEQ {
            batch_decode(e, s);
            e += if pooling == context::Pooling.None { tokens.len } else { s };
            s = 0;
            tokens.clear();
            pos.clear();
            seqs.clear();
        }
        guard s < 64 else { abort("more than 64 lines in one batch: not ported yet"); }
        for t, j in inp { tokens.push(t); pos.push(j); seqs.push(1 << s as! u64); }
        s++;
    }
    batch_decode(e, s);

    let int16 = p.embd_normalize == 0;
    fn value(o: u8[>..]&, j: i64, i: i64, width: i64) { fmt_f(o, width, if int16 { 0 } else { 6 }, emb[j * n_embd + i]); }
    var o: u8[>..] = [];
    if p.embd_out.len == 0 {
        o.push('\n');
        if pooling == context::Pooling.None {
            for j in n_embd_count {
                o.append(str("embedding ", j, ": "));
                for i in min(3, n_embd) { value(o, j, i, if int16 { 6 } else { 9 }); o.push(' '); }
                o.append(" ... ");
                for i in n_embd - 3..n_embd { value(o, j, i, if int16 { 6 } else { 9 }); o.push(' '); }
                o.push('\n');
            }
        } else if pooling == context::Pooling.Rank {
            let n_cls = m.hp.n_cls_out;
            for j in n_embd_count {
                for i in n_cls {
                    o.append(str("rerank score ", j, ": "));
                    fmt_f(o, 8, 3, emb[j * n_embd + i]);
                    if n_cls > 1 {
                        var label: u8[>..] = [];
                        model::cls_label(m, i, label);
                        if label.len == 0 { label.append(str(i)); }
                        o.append(str(" [", label, "]"));
                    }
                    o.push('\n');
                }
            }
        } else {
            // the start of each, or the whole of a single prompt's
            for j in n_prompts {
                o.append(str("embedding ", j, ": "));
                for i in if n_prompts > 1 { min(16, n_embd) } else { n_embd } { value(o, j, i, if int16 { 6 } else { 9 }); o.push(' '); }
                o.push('\n');
            }
            if n_prompts > 1 {
                o.append("\ncosine similarity matrix:\n\n");
                for i in n_prompts { fmt_s(o, 6, 6, nth(prompts, i)); o.push(' '); }
                o.push('\n');
                for i in n_prompts {
                    for j in n_prompts {
                        fmt_f(o, 6, 2, embd::similarity_cos(emb[i * n_embd..(i + 1) * n_embd], emb[j * n_embd..(j + 1) * n_embd]));
                        o.push(' ');
                    }
                    fmt_s(o, 1, 10, nth(prompts, i));
                    o.push('\n');
                }
            }
        }
    }
    let fmt = p.embd_out;
    if fmt == "json" || fmt == "json+" || fmt == "array" {
        let not_array = fmt != "array";
        o.append(if not_array { "{\n  \"object\": \"list\",\n  \"data\": [\n" } else { "[" });
        for j in n_embd_count {
            if not_array { o.append(str("    {\n      \"object\": \"embedding\",\n      \"index\": ", j, ",\n      \"embedding\": ")); }
            o.push('[');
            for i in n_embd {
                fmt_f(o, 1, if int16 { 0 } else { 7 }, emb[j * n_embd + i]);
                if i + 1 < n_embd { o.push(','); }
            }
            o.append(if not_array { "]\n    }" } else { "]" });
            if j + 1 < n_embd_count { o.append(if not_array { ",\n" } else { "," }); }
        }
        o.append(if not_array { "\n  ]" } else { "]\n" });
        if fmt == "json+" && n_prompts > 1 {
            o.append(",\n  \"cosineSimilarity\": [\n");
            for i in n_embd_count {
                o.append("    [");
                for j in n_embd_count {
                    fmt_f(o, 6, 2, embd::similarity_cos(emb[i * n_embd..(i + 1) * n_embd], emb[j * n_embd..(j + 1) * n_embd]));
                    if j + 1 < n_embd_count { o.append(", "); }
                }
                o.append(" ]");
                if i + 1 < n_embd_count { o.append(",\n"); }
            }
            o.append("\n  ]");
        }
        if not_array { o.append("\n}\n"); }
    } else if fmt == "raw" {
        let cols = if pooling == context::Pooling.Rank { min(n_embd, m.hp.n_cls_out) } else { n_embd };
        for j in n_embd_count {
            for i in cols {
                fmt_f(o, 1, if int16 { 0 } else { 7 }, emb[j * n_embd + i]);
                if i + 1 < cols { o.push(' '); }
            }
            o.push('\n');
        }
    }
    o.push('\n');
    write_stdout(o);
}
