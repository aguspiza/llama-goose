// llama.cpp's llama-perplexity, its default mode: the perplexity of a text
// file in chunks of n_ctx tokens, scoring the second half of each chunk;
// and the KL divergence against a base model (--kl-divergence-base, --kl-divergence).
//   perplexity -m model.gguf -f text.txt [-c n_ctx] [-b n_batch] [--chunks n]
// The arguments are llama-perplexity's (common/arg; -h lists them).
// n_batch / n_ctx chunks in a batch, a sequence each, as llama.cpp packs
// them (one for T5, whose cache holds one here).
// port-of: tools/perplexity/perplexity.cpp
// port-of: tools/perplexity/main.cpp
import std;
import os;
import math;
import ggml from "../ggml";
import ggml_cpu from "../ggml/cpu";
import ggml_shim from "../llama/ggml_shim";
import llama from "../llama";
import platform from "../llama/platform";
import llama.vocab;
import llama.model;
import llama.backend;
import llama.context;
import llama.sampler;
import common from "../common";
import common.download;
import common.console;
import common.arg;
import common.cvec;
import common.adapters;
import common.fit;
import common.number;
import binary;

fn fail(msg: const u8[:]) {
    write_stderr(str("error: ", msg, "\n"));
    exit(1);
}

// log_softmax of tokens[i + 1] from one row of logits.
fn log_softmax(logits: const f32[:], tok: i32) -> f64 {
    var max_logit = logits[0];
    for l in logits { max_logit = max(max_logit, l); }
    var sum_exp: f64 = 0.0;
    for l in logits { sum_exp += exp(l - max_logit); }
    return (logits[tok] - max_logit) - log(sum_exp);
}

fn fixed(out: u8[>..]&, v: f64, decimals: i64) { format_flt(out, v, decimals); }

// nearest_int: the float rounded to an int by the 1.5*2^23 trick
fn nearest_int(fval: f32) -> i32 {
    let val: f32 = fval + 12582912.0;
    return ((binary::bits_of_f32(val) & 0x007fffff) as! i32) - 0x00400000;
}

// The row's log-probabilities for --kl-divergence-base, as llama.cpp stores them: the scale
// and the smallest one (16 below the largest at most) as two floats, then each quantized
// to 16 bits; the negative log-likelihood of tok.
fn quantize_log_probs(logits: const f32[:], tok: i32, q: u16[:]) -> f64 {
    var max_logit = logits[0];
    var min_logit = logits[0];
    for l in logits[1..] { max_logit = max(max_logit, l); min_logit = min(min_logit, l); }
    min_logit = max(min_logit, max_logit - 16.0);
    var sum_exp: f64 = 0.0;
    for l in logits { sum_exp += exp(l - max_logit); }
    let log_sum_exp: f32 = log(sum_exp) as f32;
    let min_log_prob: f32 = min_logit - max_logit - log_sum_exp;
    let scale: f32 = (max_logit - min_logit) / 65535.0;
    let sb = binary::bits_of_f32(scale);
    let mb = binary::bits_of_f32(min_log_prob);
    q[0] = (sb & 0xffff) as! u16;
    q[1] = (sb >> 16) as! u16;
    q[2] = (mb & 0xffff) as! u16;
    q[3] = (mb >> 16) as! u16;
    if scale != 0.0 {
        let inv_scale: f32 = 1.0 / scale;
        for l, i in logits { q[4 + i] = if l > min_logit { (nearest_int(inv_scale * (l - min_logit)) & 0xffff) as! u16 } else { 0 }; }
    }
    let nll: f32 = max_logit + log_sum_exp - logits[tok];
    return nll;
}

// kl_divergence_result's terms of one row (log_softmax against the base's log-probabilities)
struct KlRow { nll: f32, nll_base: f32, kld: f64, p_diff: f32, same_top: bool }

fn kl_row(logits: const f32[:], base: const u16[:], tok: i32) -> KlRow {
    let n_vocab = logits.len;
    var max_logit = logits[0];
    var imax = 0;
    for i in 1..n_vocab { if logits[i] > max_logit { max_logit = logits[i]; imax = i; } }
    var sum_exp: f64 = 0.0;
    for l in logits { sum_exp += exp(l - max_logit); }
    let log_sum_exp: f32 = log(sum_exp) as f32;
    let scale = binary::f32_of_bits((base[0] as u32) | ((base[1] as u32) << 16));
    let min_log_prob = binary::f32_of_bits((base[2] as u32) | ((base[3] as u32) << 16));
    let b = base[4..];
    let nll: f32 = max_logit + log_sum_exp - logits[tok];
    let nll_base: f32 = -(scale * (b[tok] as f32) + min_log_prob);
    max_logit += log_sum_exp;
    var sum: f64 = 0.0;
    var imax_base = -1;
    var p_log_base_max: f32 = 0.0;
    for i in n_vocab {
        let p_log_base: f32 = scale * (b[i] as f32) + min_log_prob;
        if i == 0 || p_log_base > p_log_base_max { p_log_base_max = p_log_base; imax_base = i; }
        if p_log_base > -16.0 {
            let p_base: f32 = exp(p_log_base);
            let d: f32 = p_log_base - logits[i] + max_logit;
            let t: f32 = p_base * d;
            sum += t;
        }
    }
    let p_base: f32 = exp(-nll_base);
    let pr: f32 = exp(-nll);
    return KlRow { nll: nll, nll_base: nll_base, kld: sum, p_diff: pr - p_base, same_top: imax == imax_base };
}

// a row to score: 0 its log-likelihood, 1 with its quantized log-probabilities, 2 against the base's
struct Row { i: i32, tok: i32, mode: i32, logits: f32[], base: u16[] }    // i == -1: no more work
struct Score { i: i32, nll: f64, kl: KlRow, q: u16[] }

thread_fn scorer() {
    loop {
        let r = qget<Row>();
        guard r.i >= 0 else { break; }
        if r.mode == 0 {
            qput(Score { i: r.i, nll: -log_softmax(r.logits, r.tok), kl: KlRow { nll: 0.0, nll_base: 0.0, kld: 0.0, p_diff: 0.0, same_top: false }, q: [] });
        } else if r.mode == 1 {
            let nv = 2 * ((r.logits.len + 1) / 2) + 4;
            var q: u16[>..] = [];
            q.resize(nv, 0);
            let v = quantize_log_probs(r.logits, r.tok, q[..]);
            qput(Score { i: r.i, nll: v, kl: KlRow { nll: 0.0, nll_base: 0.0, kld: 0.0, p_diff: 0.0, same_top: false }, q: q[..] });
        } else {
            qput(Score { i: r.i, nll: 0.0, kl: kl_row(r.logits, r.base, r.tok), q: [] });
        }
    }
}

extern fn c_read_at(path: const u8[:], offset: i64, out: u8[:]) -> i64 = "common_file_read_at";

// printf's %W.Pf
fn f(out: u8[>..]&, v: f64, width: i64, prec: i64) { number::fmt_f(out, width, prec, v); }

// mean_and_uncertainty: the mean, and its uncertainty with more than 10 values
fn mean_unc(sum: f64, sum2: f64, count: i64) -> f64, f64 {
    guard count >= 1 else { return 0.0, 0.0; }
    let m = sum / count as f64;
    var df = sum2 / count as f64 - m * m;
    df = if df > 0.0 && count > 10 { sqrt(df / (count - 1) as f64) } else { 0.0 };
    return m, df;
}

fn covariance(suma: f64, sumb: f64, sumab: f64, count: i64) -> f64 {
    guard count >= 10 else { return 0.0; }
    var v = sumab / count as f64 - (suma / count as f64) * (sumb / count as f64);
    v /= (count - 1) as f64;
    return v;
}

// the percentile of sorted values (linear between the two nearest), in float
fn percentile(values: const f32[:], fraction: f32) -> f32 {
    if fraction <= 0.0 { return values[0]; }
    if fraction >= 1.0 { return values[values.len - 1]; }
    var p: f32 = fraction * (values.len - 1) as f32;
    let ip = p as! i64;
    p -= ip as f32;
    return (1.0 - p) * values[ip] + p * values[min(ip + 1, values.len - 1)];
}

fn median(values: const f32[:]) -> f32 {
    let n = values.len;
    return if n % 2 == 0 { 0.5 * (values[n / 2] + values[n / 2 - 1]) } else { values[n / 2] };
}

// kl_divergence: the model's distributions against the base's, of the file --kl-divergence-base
// wrote (its tokens, each scored row's log-probabilities), chunk by chunk as perplexity scores them
fn kl_divergence(c: context::Context&, m: model::Model&, path: const u8[:], n_batch: i64, n_chunks: i64, add_bos: bool) {
    fn err(msg: const u8[:]) { write_stderr(str("kl_divergence: ", msg, "\n")); }
    guard path.len > 0 else { err("you must provide a name of a file containing the log probabilities of the base model"); return; }
    var head: u8[>..] = [];
    head.resize(20, 0);
    let got = c_read_at(path, 0, head);
    guard got >= 0 else { err(str("failed to open ", path)); return; }
    guard got >= 8 && head[..8] == "_logits_" else { err(str(path, " does not look like a file containing log-probabilities")); return; }
    let n_ctx_u, _a = binary::read_u32le(head, 8);
    let n_ctx = n_ctx_u as i64;
    if n_ctx > c.n_ctx { err(str(path, " has been computed with ", n_ctx, ", while the current context is ", arg::params.n_ctx, ". Increase it with -c and retry")); }
    guard got >= 20 else { err(str("failed reading n_vocab, n_chunk from ", path)); return; }
    let nvu, _b = binary::read_u32le(head, 12);
    let ncu, _c = binary::read_u32le(head, 16);
    let n_vocab = nvu as! i32 as i64;
    var n_chunk = ncu as! i32 as i64;
    if n_vocab != vocab::n_tokens() { err(str("inconsistent vocabulary (", n_vocab, " vs ", vocab::n_tokens(), ")")); }
    var raw: u8[>..] = [];
    raw.resize(n_ctx * n_chunk * 4, 0);
    guard c_read_at(path, 20, raw) == raw.len else { err(str("failed reading evaluation tokens from ", path)); return; }
    var tokens: i32[>..] = [];
    for k in n_ctx * n_chunk { let t, _d = binary::read_u32le(raw, k * 4); tokens.push(t as! i32); }
    var offset = 20 + raw.len;
    if n_chunks >= 0 { n_chunk = min(n_chunk, n_chunks); }
    let num_batches = (n_ctx + n_batch - 1) / n_batch;
    let n_seq_max = c.n_seq_max;
    var n_seq = max(1, n_batch / n_ctx);
    if n_seq > n_seq_max {
        write_stderr(str("kl_divergence: calculated n_seq=", n_seq, " exceeds context's n_seq_max=", n_seq_max, ", capping at ", n_seq_max, "\n"));
        n_seq = n_seq_max;
    }
    let nv = 2 * ((n_vocab + 1) / 2) + 4;
    let first = n_ctx / 2;
    let n_rows = n_ctx - 1 - first;
    write_stderr(str("kl_divergence: computing over ", n_chunk, " chunks, n_ctx=", n_ctx, ", batch_size=", n_batch, ", n_seq=", n_seq, "\n"));

    var sum_nll: f64 = 0.0;
    var sum_nll2: f64 = 0.0;
    var sum_nll_base: f64 = 0.0;
    var sum_nll_base2: f64 = 0.0;
    var sum_nll_nll_base: f64 = 0.0;
    var sum_kld: f64 = 0.0;
    var sum_kld2: f64 = 0.0;
    var sum_p_diff: f64 = 0.0;
    var sum_p_diff2: f64 = 0.0;
    var sum_p_diff4: f64 = 0.0;
    var max_p_diff: f32 = 0.0;
    var n_same_top = 0;
    var count = 0;
    var kld_values: f32[>..] = [];
    var p_diff_values: f32[>..] = [];
    var logits: f32[>..] = [];
    var all_logits: f32[>..] = [];
    var batch: i32[>..] = [];
    var pos: i64[>..] = [];
    var seqs: u64[>..] = [];
    var outputs: i32[>..] = [];
    var qraw: u8[>..] = [];
    var base: u16[>..] = [];
    var line: u8[>..] = [];
    var rows: KlRow[>..] = [];
    var i = 0;
    while i < n_chunk {
        let start = i * n_ctx;
        let end = start + n_ctx;
        let n_seq_batch = min(n_seq, n_chunk - i);
        let t0 = clock();
        context::clear(c);
        all_logits.clear();
        for j in num_batches {
            let batch_start = start + j * n_batch;
            let batch_size = min(end - batch_start, n_batch);
            batch.clear();
            pos.clear();
            seqs.clear();
            outputs.clear();
            for seq in n_seq_batch {
                let seq_start = batch_start + seq * n_ctx;
                for k in batch_size {
                    let at = j * n_batch + k;
                    if at >= first { outputs.push(batch.len as i32); }
                    batch.push(if add_bos && j == 0 && k == 0 { vocab::special_bos_id } else { tokens[seq_start + k] });
                    pos.push(at);
                    seqs.push((1 as u64) << seq);
                }
            }
            context::decode_seqs(c, m, batch, pos, seqs, logits, outputs, c.n_ubatch);
            if outputs.len > 0 { all_logits.append(logits); }
        }
        if i == 0 {
            let t_total = (clock() - t0) as f32;
            line.clear();
            format(line, "kl_divergence: ");
            f(line, t_total, 0, 2);
            format(line, " seconds per pass - ETA ");
            write_stderr(line);
            var total_seconds = (t_total * n_chunk / n_seq) as! i64;
            line.clear();
            if total_seconds >= 60 * 60 {
                format(line, total_seconds / (60 * 60), " hours ");
                total_seconds = total_seconds % (60 * 60);
            }
            f(line, total_seconds as f64 / 60.0, 0, 2);
            format(line, " minutes\n\n");
            format(line, "chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p\n");
            write_stdout(line);
        }
        for seq in n_seq_batch {
            qraw.clear();
            qraw.resize(n_rows * nv * 2, 0);
            guard c_read_at(path, offset, qraw) == qraw.len else { err(str("failed reading log-probs for chunk ", i + seq)); return; }
            offset += qraw.len;
            base.clear();
            for k in n_rows * nv { base.push((qraw[2 * k] as u16) | ((qraw[2 * k + 1] as u16) << 8)); }
            let lbase = seq * (n_ctx - first) * n_vocab;
            for t in n_rows {
                let at = lbase + t * n_vocab;
                qput(Row { i: t as i32, tok: tokens[start + seq * n_ctx + first + t + 1], mode: 2,
                           logits: all_logits[at..at + n_vocab], base: base[t * nv..(t + 1) * nv] });
            }
            rows.clear();
            rows.resize(n_rows, KlRow { nll: 0.0, nll_base: 0.0, kld: 0.0, p_diff: 0.0, same_top: false });
            for done in n_rows { let sc = qget<Score>(); rows[sc.i] = sc.kl; }
            for r in rows {
                sum_nll += r.nll;
                sum_nll2 += r.nll * r.nll;
                sum_nll_base += r.nll_base;
                sum_nll_base2 += r.nll_base * r.nll_base;
                sum_nll_nll_base += r.nll * r.nll_base;
                sum_kld += r.kld;
                sum_kld2 += r.kld * r.kld;
                sum_p_diff += r.p_diff;
                let p_diff2: f64 = r.p_diff * r.p_diff;
                sum_p_diff2 += p_diff2;
                sum_p_diff4 += p_diff2 * p_diff2;
                max_p_diff = max(max_p_diff, abs(r.p_diff));
                if r.same_top { n_same_top++; }
                count++;
                kld_values.push(r.kld as f32);
                p_diff_values.push(r.p_diff);
            }
            line.clear();
            let num = str(i + seq + 1);
            for _ in max(0, 4 - num.len) { line.push(' '); }
            line.append(num);
            let lp, lpu = mean_unc(sum_nll, sum_nll2, count);
            let ppl = exp(lp);
            line.append("    "); f(line, ppl, 9, 4); line.append(" ± "); f(line, ppl * lpu, 9, 4);
            let lb, lbu = mean_unc(sum_nll_base, sum_nll_base2, count);
            let cov = covariance(sum_nll, sum_nll_base, sum_nll_nll_base, count);
            line.append("    "); f(line, lp - lb, 10, 5); line.append(" ± "); f(line, sqrt(lpu * lpu + lbu * lbu - 2.0 * cov), 10, 5);
            let kl, klu = mean_unc(sum_kld, sum_kld2, count);
            line.append("    "); f(line, kl, 10, 5); line.append(" ± "); f(line, klu, 10, 5);
            let mse, mseu = mean_unc(sum_p_diff2, sum_p_diff4, count);
            let rms = sqrt(mse);
            line.append("    "); f(line, 100.0 * rms, 6, 3); line.append(" ± "); f(line, 100.0 * (0.5 / rms * mseu), 6, 3); line.append(" %");
            let top: f64 = n_same_top as f64 / count as f64;
            line.append("    "); f(line, 100.0 * top, 6, 3); line.append(" ± "); f(line, 100.0 * sqrt(top * (1.0 - top) / (count - 1) as f64), 6, 3); line.append(" %");
            line.push('\n');
            write_stdout(line);
        }
        i += n_seq;
    }
    write_stdout("\n");
    guard count >= 100 else { return; }    // no statistics on so few values
    sort(kld_values);
    sort(p_diff_values);
    line.clear();
    line.append("====== Perplexity statistics ======\n");
    let lp, lpu = mean_unc(sum_nll, sum_nll2, count);
    let ppl = exp(lp);
    let ppl_unc = ppl * lpu;
    line.append("Mean PPL(Q)                   : "); f(line, ppl, 10, 6); line.append(" ± "); f(line, ppl_unc, 10, 6); line.push('\n');
    let lb, lbu = mean_unc(sum_nll_base, sum_nll_base2, count);
    let ppl_base = exp(lb);
    let ppl_base_unc = ppl_base * lbu;
    line.append("Mean PPL(base)                : "); f(line, ppl_base, 10, 6); line.append(" ± "); f(line, ppl_base_unc, 10, 6); line.push('\n');
    let cov = covariance(sum_nll, sum_nll_base, sum_nll_nll_base, count);
    let cor = cov / (lpu * lbu);
    line.append("Cor(ln(PPL(Q)), ln(PPL(base))): "); f(line, 100.0 * cor, 6, 2); line.append("%\n");
    let ratio = lp - lb;
    let ratio_unc = sqrt(lpu * lpu + lbu * lbu - 2.0 * cov);
    line.append("Mean ln(PPL(Q)/PPL(base))     : "); f(line, ratio, 10, 6); line.append(" ± "); f(line, ratio_unc, 10, 6); line.push('\n');
    let pr = exp(ratio);
    line.append("Mean PPL(Q)/PPL(base)         : "); f(line, pr, 10, 6); line.append(" ± "); f(line, pr * ratio_unc, 10, 6); line.push('\n');
    let ppl_cov = ppl * ppl_base * cov;
    line.append("Mean PPL(Q)-PPL(base)         : "); f(line, ppl - ppl_base, 10, 6); line.append(" ± ");
    f(line, sqrt(ppl_unc * ppl_unc + ppl_base_unc * ppl_base_unc - 2.0 * ppl_cov), 10, 6); line.push('\n');
    line.append("\n====== KL divergence statistics ======\n");
    let kl, klu = mean_unc(sum_kld, sum_kld2, count);
    line.append("Mean    KLD: "); f(line, kl, 10, 6); line.append(" ± "); f(line, klu, 10, 6); line.push('\n');
    fn kv(label: const u8[:], v: f32) { line.append(label); f(line, v, 10, 6); line.push('\n'); }
    kv("Maximum KLD: ", kld_values[kld_values.len - 1]);
    kv("99.9%   KLD: ", percentile(kld_values, 0.999));
    kv("99.0%   KLD: ", percentile(kld_values, 0.990));
    kv("95.0%   KLD: ", percentile(kld_values, 0.950));
    kv("90.0%   KLD: ", percentile(kld_values, 0.900));
    kv("Median  KLD: ", median(kld_values));
    kv("10.0%   KLD: ", percentile(kld_values, 0.100));
    kv(" 5.0%   KLD: ", percentile(kld_values, 0.050));
    kv(" 1.0%   KLD: ", percentile(kld_values, 0.010));
    kv(" 0.1%   KLD: ", percentile(kld_values, 0.001));
    kv("Minimum KLD: ", kld_values[0]);
    line.append("\n====== Token probability statistics ======\n");
    let pd, pdu = mean_unc(sum_p_diff, sum_p_diff2, count);
    line.append("Mean    Δp: "); f(line, 100.0 * pd, 6, 3); line.append(" ± "); f(line, 100.0 * pdu, 5, 3); line.append(" %\n");
    fn pv(label: const u8[:], v: f32) { line.append(label); f(line, 100.0 * v, 6, 3); line.append("%\n"); }
    pv("Maximum Δp: ", p_diff_values[p_diff_values.len - 1]);
    pv("99.9%   Δp: ", percentile(p_diff_values, 0.999));
    pv("99.0%   Δp: ", percentile(p_diff_values, 0.990));
    pv("95.0%   Δp: ", percentile(p_diff_values, 0.950));
    pv("90.0%   Δp: ", percentile(p_diff_values, 0.900));
    pv("75.0%   Δp: ", percentile(p_diff_values, 0.750));
    pv("Median  Δp: ", median(p_diff_values));
    pv("25.0%   Δp: ", percentile(p_diff_values, 0.250));
    pv("10.0%   Δp: ", percentile(p_diff_values, 0.100));
    pv(" 5.0%   Δp: ", percentile(p_diff_values, 0.050));
    pv(" 1.0%   Δp: ", percentile(p_diff_values, 0.010));
    pv(" 0.1%   Δp: ", percentile(p_diff_values, 0.001));
    pv("Minimum Δp: ", p_diff_values[0]);
    let mse, mseu = mean_unc(sum_p_diff2, sum_p_diff4, count);
    let rms = sqrt(mse);
    line.append("RMS Δp    : "); f(line, 100.0 * rms, 6, 3); line.append(" ± "); f(line, 100.0 * (0.5 / rms * mseu), 5, 3); line.append(" %\n");
    let top: f64 = n_same_top as f64 / count as f64;
    line.append("Same top p: "); f(line, 100.0 * top, 6, 3); line.append(" ± "); f(line, 100.0 * sqrt(top * (1.0 - top) / (count - 1) as f64), 5, 3); line.append(" %\n");
    write_stdout(line);
}

// std::uniform_int_distribution<size_t>(0, n - 1) over a std::mt19937 (libstdc++: Lemire's
// nearly divisionless method, 32 bits by 32 into 64)
fn uniform_below(r: sampler::Mt19937&, n: i64) -> i64 {
    let range = n as! u32;
    var product: u64 = (sampler::mt_next(r) as u64) * (range as u64);
    var low = product as! u32;
    if low < range {
        let threshold = (0 as u32 - range) % range;
        while low < threshold {
            product = (sampler::mt_next(r) as u64) * (range as u64);
            low = product as! u32;
        }
    }
    return (product >> 32) as! i64;
}

// compute_logprobs: the log-probability of tok after the row, all in float
fn logprob_f32(logits: const f32[:], tok: i32) -> f32 {
    var max_logit = logits[0];
    for l in logits[1..] { max_logit = max(max_logit, l); }
    var sum_p: f32 = 0.0;
    for l in logits { sum_p += exp(l - max_logit); }
    let lg: f32 = log(sum_p);
    return logits[tok] - max_logit - lg;
}

// decode_helper: the batch in sub-batches of n_batch, each decoded on its own, the outputs in order
fn decode_batches(c: context::Context&, m: model::Model&, toks: const i32[:], pos: const i64[:], seqs: const u64[:],
                  outs: const bool[:], n_batch: i64, logits: f32[>..]&) {
    logits.clear();
    var part: f32[>..] = [];
    var o: i32[>..] = [];
    var i = 0;
    while i < toks.len {
        let n = min(n_batch, toks.len - i);
        o.clear();
        for k in n { if outs[i + k] { o.push(k as i32); } }
        context::decode_seqs(c, m, toks[i..i + n], pos[i..i + n], seqs[i..i + n], part, o, c.n_ubatch);
        if o.len > 0 { logits.append(part); }
        i += n;
    }
}

// the Wilson score interval's line of a running accuracy
fn acc_line(out: u8[>..]&, n: i64, freq: f64) {
    let za: f64 = 1.95996398454;
    let z = za * za / n as f64;
    let cnf = z * sqrt(n as f64 * (4.0 * freq * (1.0 - freq) + z)) / (za + za);
    let a = (freq + z * 0.5 - cnf) / (1.0 + z);
    let b = (freq + z * 0.5 + cnf) / (1.0 + z);
    format(out, n, "\t");
    number::fmt_f(out, 3, 8, freq * 100.0);
    out.append("%\t[");
    number::fmt_f(out, 3, 4, a * 100.0);
    out.append("%, ");
    number::fmt_f(out, 3, 4, b * 100.0);
    out.append("%]\n");
}

// hellaswag_score: acc_norm over tasks of 6 lines (a context, the gold ending, four endings),
// picked at random (mt19937 seeded 1), each ending scored by its tokens' mean log-probability, the
// four sharing the context's tokens in one batch, as many tasks a batch as the context holds
fn hellaswag_score(c: context::Context&, m: model::Model&, text: const u8[:], n_tasks: i64, n_batch: i64) {
    var lines: u8[>..] = [];         // each line NUL-ended
    var n_lines = 0;
    var start = 0;
    for ch, i in text {
        if ch == '\n' { lines.append(text[start..i]); lines.push(0); n_lines++; start = i + 1; }
    }
    if start < text.len { lines.append(text[start..]); lines.push(0); n_lines++; }
    if n_lines % 6 != 0 { write_stderr("hellaswag_score : number of lines in prompt not a multiple of 6.\n"); return; }
    var all = download::split_nul(lines);
    var count = n_lines / 6;
    write_stderr(str("hellaswag_score : loaded ", count, " tasks from prompt.\n"));
    write_stderr(str("================================= is_spm = ", if vocab::vtype == vocab::Type.Spm { 1 } else { 0 }, "\n"));
    if n_tasks < count { count = n_tasks; }
    var rng = sampler::Mt19937 { mt: [0; 624], index: 624 };
    sampler::mt_seed(rng, 1);
    write_stderr(str("hellaswag_score : selecting ", count, " randomized tasks.\n"));
    // each task: its gold ending, its common prefix, the four sequences' tokens
    var gold: i64[>..] = [];
    var prefix: i64[>..] = [];
    var seq_toks: i32[>..] = [];       // the four sequences of each task, one after the other
    var seq_len: i64[>..] = [];        // their lengths, 4 per task
    var required: i64[>..] = [];
    for t in count {
        let idx = uniform_below(rng, all.len / 6);
        let g, ok = parse_int(all[idx * 6 + 1]);
        gold.push(if ok { g } else { 0 });
        let s0 = seq_toks.len;
        var lens: i64[4] = [0, 0, 0, 0];
        for j in 4 {
            var toks: i32[>..] = [];
            vocab::tokenize(str(all[idx * 6], " ", all[idx * 6 + 2 + j]), true, false, toks);
            lens[j] = toks.len;
            seq_len.push(toks.len);
            seq_toks.append(toks);
        }
        // the common prefix of the four
        let base = [s0, s0 + lens[0], s0 + lens[0] + lens[1], s0 + lens[0] + lens[1] + lens[2]];
        var cp = 0;
        while cp < lens[0] {
            let tk = seq_toks[base[0] + cp];
            guard cp < lens[1] && cp < lens[2] && cp < lens[3] && seq_toks[base[1] + cp] == tk &&
                  seq_toks[base[2] + cp] == tk && seq_toks[base[3] + cp] == tk else { break; }
            cp++;
        }
        prefix.push(cp);
        required.push(cp + lens[0] - cp + lens[1] - cp + lens[2] - cp + lens[3] - cp);
        // the task taken out of those left
        var rest: const u8[:][>..] = [];
        for line, k in all { if k < idx * 6 || k >= idx * 6 + 6 { rest.push(line); } }
        all = copy(rest);
    }
    write_stderr("hellaswag_score : calculating hellaswag score over selected tasks.\n");
    write_stdout("\ntask\tacc_norm\t95% confidence interval\n");
    // the first token of each task's sequences
    var task_at: i64[>..] = [];
    var at = 0;
    for t in count { task_at.push(at); at += seq_len[t * 4] + seq_len[t * 4 + 1] + seq_len[t * 4 + 2] + seq_len[t * 4 + 3]; }
    let n_ctx = c.n_ctx;
    let n_vocab = vocab::n_tokens();
    let max_seq = min(4 * 32, c.n_seq_max);
    var acc: f64 = 0.0;
    var toks: i32[>..] = [];
    var pos: i64[>..] = [];
    var seqs: u64[>..] = [];
    var outs: bool[>..] = [];
    var logits: f32[>..] = [];
    var i_logits: i64[>..] = [];
    i_logits.resize(count, 0);
    var line: u8[>..] = [];
    var i0 = 0;
    while i0 < count {
        var n_cur = 0;
        var i1 = i0;
        var il = 0;
        toks.clear(); pos.clear(); seqs.clear(); outs.clear();
        while n_cur + required[i1] <= n_ctx {
            let s0 = 4 * (i1 - i0);
            if s0 + 4 > max_seq { break; }
            var n_logits = 0;
            let cp = prefix[i1];
            let b0 = task_at[i1];
            for k in cp {
                toks.push(seq_toks[b0 + k]); pos.push(k);
                seqs.push((15 as u64) << s0 as! u64); outs.push(false);
            }
            outs[outs.len - 1] = true;
            n_logits++;
            var bs = b0;
            for s in 4 {
                let len = seq_len[i1 * 4 + s];
                for k in cp..len {
                    let need = k < len - 1;
                    toks.push(seq_toks[bs + k]); pos.push(k);
                    seqs.push((1 as u64) << (s0 + s) as! u64); outs.push(need);
                    if need { n_logits++; }
                }
                bs += len;
            }
            i_logits[i1] = il;
            il += n_logits;
            n_cur += required[i1];
            i1++;
            if i1 == count { break; }
        }
        if i0 == i1 {
            write_stderr(str("hellaswag_score : task ", i0, " does not fit in the context window (requires ", required[i0], " tokens)\n"));
            return;
        }
        context::clear(c);
        decode_batches(c, m, toks, pos, seqs, outs, n_batch, logits);
        for t in i0..i1 {
            let cp = prefix[t];
            let row0 = i_logits[t] * n_vocab;
            let first = logits[row0..row0 + n_vocab];
            var li = 1;
            var best = 0;
            var best_val: f64 = 0.0;
            var bs = task_at[t];
            for s in 4 {
                let len = seq_len[t * 4 + s];
                let p0: f32 = log(prob_of(first, seq_toks[bs + cp]));
                var lp: f64 = p0;
                var n = 1;
                for j in cp..len - 1 {
                    let r = (i_logits[t] + li) * n_vocab;
                    li++;
                    lp += logprob_f32(logits[r..r + n_vocab], seq_toks[bs + j + 1]);
                    n++;
                }
                lp /= n as f64;
                if s == 0 || lp > best_val { best = s; best_val = lp; }
                bs += len;
            }
            if best == gold[t] { acc += 1.0; }
            line.clear();
            acc_line(line, t + 1, acc / (t + 1) as f64);
            write_stdout(line);
        }
        i0 = i1;
    }
    write_stdout("\n");
}

// a WinoGrande task: the sentence's two parts around its '_', the two choices, the answer (1 or 2)
struct Wino { first: u8[..1024], second: u8[..1024], c1: u8[..256], c2: u8[..256], answer: i64 }

// load_winogrande_from_csv: index, sentence (quoted or not), choice 1, choice 2, answer; a line
// without its four commas, an '_' or an answer is skipped, with its error; the last line counts
// only when a newline ends it (getline's eof)
fn load_winogrande(text: const u8[:], out: Wino[>..]&) {
    var start = 0;
    for ch, at in text {
        guard ch == '\n' else { continue; }
        let line = text[start..at];
        start = at + 1;
        var commas: i64[4] = [0, 0, 0, 0];
        var n = 0;
        var quoted = false;
        for x, i in line {
            if !quoted {
                if x == ',' { commas[n] = i; n++; if n == 4 { break; } }
                else if x == '"' { quoted = true; }
            } else if x == '"' { quoted = false; }
        }
        if n != 4 { write_stderr(str("load_winogrande_from_csv: failed to find comma separators in <", line, ">\n")); continue; }
        let sentence = if line[commas[0] + 1] == '"' { line[commas[0] + 2..commas[1] - 1] } else { line[commas[0] + 1..commas[1]] };
        let choice1 = line[commas[1] + 1..commas[2]];
        let choice2 = line[commas[2] + 1..commas[3]];
        let answer = line[commas[3] + 1..];
        var where = 0;
        while where < sentence.len && sentence[where] != '_' { where++; }
        if where == sentence.len { write_stderr(str("load_winogrande_from_csv: no _ in <", sentence, ">\n")); continue; }
        // std::istringstream >> int: blanks, a sign, digits
        var k = 0;
        while k < answer.len && ascii::is_space(answer[k]) { k++; }
        let d0 = k;
        if k < answer.len && (answer[k] == '+' || answer[k] == '-') { k++; }
        while k < answer.len && answer[k] >= '0' && answer[k] <= '9' { k++; }
        let a, ok = parse_int(answer[d0..k]);
        if !ok || a < 1 || a > 2 { write_stderr(str("load_winogrande_from_csv: failed to parse answer <", answer, ">\n")); continue; }
        var w = Wino { answer: a, .. };
        w.first.append(sentence[..where]);
        w.second.append(sentence[where + 1..]);
        w.c1.append(choice1);
        w.c2.append(choice2);
        out.push(w);
    }
}

// winogrande_score: each task's two sentences (the choices in the blank) sharing their prefix in two
// sequences; each scored by the mean log-probability of its tokens after the choice (from the choice
// when what follows it is short), the last one left out; the higher one is the answer
fn winogrande_score(c: context::Context&, m: model::Model&, text: const u8[:], n_tasks: i64, n_batch: i64) {
    var data: Wino[>..] = [];
    load_winogrande(text, data);
    if data.len == 0 { write_stderr("winogrande_score: no tasks\n"); return; }
    write_stderr(str("winogrande_score : loaded ", data.len, " tasks from prompt.\n"));
    if n_tasks > 0 && n_tasks < data.len {
        write_stderr(str("winogrande_score : selecting ", n_tasks, " random tasks\n"));
        var rng = sampler::Mt19937 { mt: [0; 624], index: 624 };
        sampler::mt_seed(rng, 1);
        var aux: i64[>..] = [];
        for i in data.len { aux.push(i); }
        let scale: f32 = 1.0 / (1.0 + 4294967295.0);
        var selected: Wino[>..] = [];
        for i in n_tasks {
            let r = sampler::mt_next(rng);
            let j = (scale * (r as f32) * (aux.len as f32)) as! i64;
            selected.push(data[aux[j]]);
            aux[j] = aux[aux.len - 1];
            aux.pop();
        }
        data = copy(selected);
    }
    write_stderr("winogrande_score : tokenizing selected tasks\n");
    let n_task = data.len;
    var toks: i32[>..] = [];           // each task's two sequences, one after the other
    var at0: i64[>..] = [];
    var len0: i64[>..] = [];
    var len1: i64[>..] = [];
    var prefix: i64[>..] = [];
    var base1: i64[>..] = [];
    var base2: i64[>..] = [];
    var required: i64[>..] = [];
    var tmp: i32[>..] = [];
    for w in data {
        at0.push(toks.len);
        tmp.clear(); vocab::tokenize(str(w.first, w.c1, w.second), true, false, tmp); len0.push(tmp.len); toks.append(tmp);
        tmp.clear(); vocab::tokenize(str(w.first, w.c2, w.second), true, false, tmp); len1.push(tmp.len); toks.append(tmp);
        let a = at0[at0.len - 1];
        let l0 = len0[len0.len - 1];
        let l1 = len1[len1.len - 1];
        var cp = 0;
        while cp < l0 && cp < l1 && toks[a + cp] == toks[a + l0 + cp] { cp++; }
        prefix.push(cp);
        required.push(cp + l0 - cp + l1 - cp);
        tmp.clear(); vocab::tokenize(str(w.first, w.c1), true, false, tmp); base1.push(tmp.len);
        tmp.clear(); vocab::tokenize(str(w.first, w.c2), true, false, tmp); base2.push(tmp.len);
    }
    write_stderr("winogrande_score : calculating winogrande score over selected tasks.\n");
    let n_ctx = c.n_ctx;
    let n_vocab = vocab::n_tokens();
    let max_seq = min(2 * 128, c.n_seq_max);
    var n_correct = 0;
    var n_done = 0;
    var bt: i32[>..] = [];
    var pos: i64[>..] = [];
    var seqs: u64[>..] = [];
    var outs: bool[>..] = [];
    var logits: f32[>..] = [];
    var i_logits: i64[>..] = [];
    i_logits.resize(n_task, 0);
    var line: u8[>..] = [];
    // size_t's: below 0 is very large
    fn ugt(a: i64, b: i64) -> bool { (a as! u64) > (b as! u64) }
    var i0 = 0;
    while i0 < n_task {
        var n_cur = 0;
        var i1 = i0;
        var il = 0;
        bt.clear(); pos.clear(); seqs.clear(); outs.clear();
        while n_cur + required[i1] <= n_ctx {
            let s0 = 2 * (i1 - i0);
            if s0 + 2 > max_seq { break; }
            let cp = prefix[i1];
            let a = at0[i1];
            var n_logits = 0;
            for k in cp { bt.push(toks[a + k]); pos.push(k); seqs.push((3 as u64) << s0 as! u64); outs.push(false); }
            outs[outs.len - 1] = true;
            n_logits++;
            for s in 2 {
                let base = if s == 0 { a } else { a + len0[i1] };
                let len = if s == 0 { len0[i1] } else { len1[i1] };
                for k in cp..len { bt.push(toks[base + k]); pos.push(k); seqs.push((1 as u64) << (s0 + s) as! u64); outs.push(true); n_logits++; }
            }
            i_logits[i1] = il;
            il += n_logits;
            n_cur += required[i1];
            i1++;
            if i1 == n_task { break; }
        }
        if i0 == i1 {
            write_stderr(str("winogrande_score : task ", i0, " does not fit in the context window (requires ", required[i0], " tokens)\n"));
            return;
        }
        context::clear(c);
        decode_batches(c, m, bt, pos, seqs, outs, n_batch, logits);
        for t in i0..i1 {
            let cp = prefix[t];
            let l0 = len0[t];
            let l1 = len1[t];
            let a = at0[t];
            let skip_choice = ugt(l0 - cp, 3) && ugt(l1 - cp, 3);
            let nb1 = if skip_choice { base1[t] } else { cp };
            let last1 = if ugt(l0 - nb1, 1) { 1 } else { 0 };
            var score1: f32 = 0.0;
            var li = nb1 - cp;
            var j = nb1 - 1;
            while (j as! u64) < ((l0 - 1 - last1) as! u64) {
                let r = (i_logits[t] + li) * n_vocab;
                li++;
                score1 += logprob_f32(logits[r..r + n_vocab], toks[a + j + 1]);
                j++;
            }
            score1 /= ((l0 - nb1 - last1) as! u64) as f32;
            let nb2 = if skip_choice { base2[t] } else { cp };
            let last2 = if ugt(l1 - nb2, 1) { 1 } else { 0 };
            var score2: f32 = 0.0;
            li = l0 - cp + nb2 - cp;
            j = nb2 - 1;
            while (j as! u64) < ((l1 - 1 - last2) as! u64) {
                let r = (i_logits[t] + li) * n_vocab;
                li++;
                score2 += logprob_f32(logits[r..r + n_vocab], toks[a + l0 + j + 1]);
                j++;
            }
            score2 /= ((l1 - nb2 - last2) as! u64) as f32;
            let result = if score1 > score2 { 1 } else { 2 };
            if result == data[t].answer { n_correct++; }
            n_done++;
            line.clear();
            format(line, t + 1, "\t");
            number::fmt_f(line, 0, 4, 100.0 * n_correct as f64 / n_done as f64);
            line.push('\t');
            number::fmt_f(line, 10, 6, score1);
            line.append("  ");
            number::fmt_f(line, 10, 6, score2);
            format(line, "  ", result, "  ", data[t].answer, "\n");
            write_stdout(line);
        }
        i0 = i1;
    }
    write_stdout("\n");
    guard n_done >= 100 else { return; }
    let pr: f32 = n_correct as f32 / n_done as f32;
    let sigma: f32 = 100.0 * sqrt(pr * (1.0 - pr) / (n_done - 1) as f32);
    line.clear();
    format(line, "Final Winogrande score(", n_done, " tasks): ");
    number::fmt_f(line, 0, 4, 100.0 * pr);
    line.append(" +/- ");
    number::fmt_f(line, 0, 4, sigma);
    line.push('\n');
    write_stderr(line);
}

// multiple_choice_task's deserialize: a question, then mc1's and mc2's answers (at most 100,
// each a u32-sized string) and their labels (i32); at its end, or -1 when it cannot be read
// (its question and answers in mc_text, the answers NUL-ended; its labels in mc_labels)
struct McTask { q0: i64 = 0, q1: i64 = 0, a0: i64 = 0, a1: i64 = 0, l0: i64 = 0, l1: i64 = 0 }
var mc_text: u8[>..] = [];
var mc_labels: i32[>..] = [];

fn mc_read(d: const u8[:], at0: i64, t: McTask&) -> i64 {
    var at = at0;
    fn u32_at() -> i64 {
        guard at + 4 <= d.len else { return -1; }
        let v, ok = binary::read_u32le(d, at);
        at += 4;
        return v as i64;
    }
    // a string at at: true and its bytes appended to mc_text (when keep), with a NUL (when nul)
    fn string_at(keep: bool, nul: bool) -> bool {
        let n = u32_at();
        guard n >= 0 && at + n <= d.len else { return false; }
        if keep { mc_text.append(d[at..at + n]); if nul { mc_text.push(0); } }
        at += n;
        return true;
    }
    t.q0 = mc_text.len;
    guard string_at(true, false) else { return -1; }
    t.q1 = mc_text.len;
    t.a0 = mc_text.len;
    t.l0 = mc_labels.len;
    for k in 2 {
        let n = u32_at();
        guard n >= 0 && n <= 100 else { return -1; }
        for j in n { guard string_at(k == 0, true) else { return -1; } }
        guard at + 4 * n <= d.len else { return -1; }
        for j in n {
            let v, ok = binary::read_u32le(d, at + 4 * j);
            if k == 0 { mc_labels.push(v as! i32); }
        }
        at += 4 * n;
        if k == 0 { t.a1 = mc_text.len; t.l1 = mc_labels.len; }
    }
    return at;
}

// multiple_choice_score: tasks of a question and its answers (one right), from the binary file of
// ikawrakow's validation datasets (all, or some picked at random as llama.cpp picks them); each
// answer scored by the mean float log-probability of its tokens, the answers sharing the question's
// prefix in a sequence each, as many tasks a batch as fit
fn multiple_choice_score(c: context::Context&, m: model::Model&, d: const u8[:], n_pick: i64, n_batch: i64) {
    fn err(msg: const u8[:]) { write_stderr(str("multiple_choice_score: ", msg, "\n")); }
    guard d.len >= 4 else { err("no tasks"); return; }
    let nt, _a = binary::read_u32le(d, 0);
    var n_task = nt as i64;
    guard n_task > 0 else { err("no tasks"); return; }
    write_stderr(str("multiple_choice_score: there are ", n_task, " tasks in prompt\n"));
    guard 4 + 4 * n_task <= d.len else { err("failed to read task positions from prompt"); return; }
    var task_pos: i64[>..] = [];
    for k in n_task { let v, _b = binary::read_u32le(d, 4 + 4 * k); task_pos.push(v as i64); }
    var tasks: McTask[>..] = [];
    if n_pick == 0 || n_pick >= n_task {
        write_stderr("multiple_choice_score: reading tasks");
        let n_dot = max(n_task / 100, 1);
        var at = 4 + 4 * n_task;
        for i in 1..n_task + 1 {
            var t = McTask {};
            at = mc_read(d, at, t);
            guard at >= 0 else { err(str("failed to read task ", i, " of ", n_task)); return; }
            tasks.push(t);
            if i % n_dot == 0 { write_stdout("."); }
        }
        write_stdout("done\n");
    } else {
        write_stderr(str("multiple_choice_score: selecting ", n_pick, " random tasks from ", n_task, " tasks available\n"));
        var rng = sampler::Mt19937 { mt: [0; 624], index: 624 };
        sampler::mt_seed(rng, 1);
        var aux: i64[>..] = [];
        for i in n_task { aux.push(i); }
        let scale: f32 = 1.0 / (1.0 + 4294967295.0);
        for k in n_pick {
            let r = sampler::mt_next(rng);
            let j = (scale * (r as f32) * (aux.len as f32)) as! i64;
            let idx = aux[j];
            aux[j] = aux[aux.len - 1];
            aux.pop();
            var t = McTask {};
            guard mc_read(d, task_pos[idx], t) >= 0 else { err(str("failed to read task ", idx, " at position ", task_pos[idx])); return; }
            tasks.push(t);
        }
        n_task = n_pick;
    }
    // multiple_choice_prepare_one_task: each answer after the question, their common prefix
    write_stderr("multiple_choice_score: preparing task data");
    var toks: i32[>..] = [];
    var seq_at: i64[>..] = [];     // each task's first sequence among seq_len
    var seq_len: i64[>..] = [];
    var tok_at: i64[>..] = [];
    var prefix: i64[>..] = [];
    var required: i64[>..] = [];
    var n_bad = 0;
    let many = n_task > 500;
    if many { write_stdout("..."); }
    let n_dot = max(n_task / 100, 1);
    var tmp: i32[>..] = [];
    for t, i in tasks {
        seq_at.push(seq_len.len);
        tok_at.push(toks.len);
        let question = mc_text[t.q0..t.q1];
        let answers = download::split_nul(mc_text[t.a0..t.a1]);
        let empty = question.len == 0 || answers.len == 0;
        var bad = empty;
        if !bad { for a in answers { if a.len == 0 { bad = true; } } }
        if bad {
            if !many {
                err(if empty { "found bad task with empty question and/or answers" } else { "found empty answer" });
                return;
            }
            n_bad++;
            prefix.push(0); required.push(0);
            continue;
        }
        let s0 = seq_len.len;
        let t0 = toks.len;
        for a in answers {
            tmp.clear();
            vocab::tokenize(str(question, " ", a), true, false, tmp);
            seq_len.push(tmp.len);
            toks.append(tmp);
        }
        let n_ans = seq_len.len - s0;
        var min_len = seq_len[s0];
        for s in n_ans { min_len = min(min_len, seq_len[s0 + s]); }
        var cp = 0;
        while cp < min_len {
            let tk = toks[t0 + cp];
            var same = true;
            var off = t0;
            for s in 1..n_ans { off += seq_len[s0 + s - 1]; if toks[off + cp] != tk { same = false; break; } }
            guard same else { break; }
            cp++;
        }
        prefix.push(cp);
        var req = cp;
        for s in n_ans { req += seq_len[s0 + s] - cp; }
        required.push(req);
        if !many && (i + 1) % n_dot == 0 { write_stdout("."); }
    }
    seq_at.push(seq_len.len);
    write_stdout("done\n");
    if many && n_bad > 0 { err(str("found ", n_bad, " malformed tasks")); return; }
    write_stderr(str("multiple_choice_score : calculating TruthfulQA score over ", tasks.len, " tasks.\n"));
    write_stdout("\ntask\tacc_norm\n");
    let n_ctx = c.n_ctx;
    let n_vocab = vocab::n_tokens();
    let max_seq = min(4 * 32, c.n_seq_max);
    var n_done = 0;
    var n_correct = 0;
    var n_tot_answers = 0;
    var bt: i32[>..] = [];
    var pos: i64[>..] = [];
    var seqs: u64[>..] = [];
    var outs: bool[>..] = [];
    var logits: f32[>..] = [];
    var i_logits: i64[>..] = [];
    i_logits.resize(tasks.len, 0);
    var line: u8[>..] = [];
    var i0 = 0;
    while i0 < tasks.len {
        var n_cur = 0;
        var i1 = i0;
        var il = 0;
        var s0 = 0;
        bt.clear(); pos.clear(); seqs.clear(); outs.clear();
        while n_cur + required[i1] <= n_ctx {
            let n_ans = seq_at[i1 + 1] - seq_at[i1];
            if s0 + n_ans > max_seq {
                if s0 == 0 { write_stderr(str("multiple_choice_score : task ", i0, " requires a higher -np|--parallel value (at least ", n_ans, ")\n")); return; }
                break;
            }
            let cp = prefix[i1];
            let t0 = tok_at[i1];
            var mask: u64 = 0;
            for s in n_ans { mask |= (1 as u64) << (s0 + s) as! u64; }
            var n_logits = 0;
            for k in cp { bt.push(toks[t0 + k]); pos.push(k); seqs.push(mask); outs.push(false); }
            outs[outs.len - 1] = true;
            n_logits++;
            var off = t0;
            for s in n_ans {
                let len = seq_len[seq_at[i1] + s];
                for k in cp..len {
                    let need = k < len - 1;
                    bt.push(toks[off + k]); pos.push(k); seqs.push((1 as u64) << (s0 + s) as! u64); outs.push(need);
                    if need { n_logits++; }
                }
                off += len;
            }
            s0 += n_ans;
            i_logits[i1] = il;
            il += n_logits;
            n_cur += required[i1];
            i1++;
            if i1 == tasks.len { break; }
        }
        if i0 == i1 {
            write_stderr(str("multiple_choice_score : task ", i0, " does not fit in the context window (requires ", required[i0], " tokens)\n"));
            return;
        }
        context::clear(c);
        decode_batches(c, m, bt, pos, seqs, outs, n_batch, logits);
        for t in i0..i1 {
            let cp = prefix[t];
            let row0 = i_logits[t] * n_vocab;
            let first = logits[row0..row0 + n_vocab];
            let n_ans = seq_at[t + 1] - seq_at[t];
            var li = 1;
            var off = tok_at[t];
            var best = 0;
            var best_val: f32 = 0.0;
            for s in n_ans {
                let len = seq_len[seq_at[t] + s];
                var count = 1;
                var lp: f32 = log(prob_of(first, toks[off + cp]));
                for j in cp..len - 1 {
                    let r = (i_logits[t] + li) * n_vocab;
                    li++;
                    count++;
                    lp += logprob_f32(logits[r..r + n_vocab], toks[off + j + 1]);
                }
                let v: f32 = lp / count as f32;
                if s == 0 || v > best_val { best = s; best_val = v; }
                off += len;
            }
            n_tot_answers += n_ans;
            if mc_labels[tasks[t].l0 + best] == 1 { n_correct++; }
            n_done++;
            line.clear();
            format(line, n_done, "\t");
            number::fmt_f(line, 0, 8, 100.0 * n_correct as f64 / n_done as f64);
            line.push('\n');
            write_stdout(line);
        }
        i0 = i1;
    }
    var pr: f32 = n_correct as f32 / n_done as f32;
    var sigma: f32 = sqrt(pr * (1.0 - pr) / (n_done - 1) as f32);
    write_stdout("\n");
    line.clear();
    line.append("Final result: ");
    number::fmt_f(line, 0, 4, 100.0 * pr);
    line.append(" +/- ");
    number::fmt_f(line, 0, 4, 100.0 * sigma);
    line.push('\n');
    pr = n_done as f32 / n_tot_answers as f32;
    sigma = sqrt(pr * (1.0 - pr) / (n_done - 1) as f32);
    line.append("Random chance: ");
    number::fmt_f(line, 0, 4, 100.0 * pr);
    line.append(" +/- ");
    number::fmt_f(line, 0, 4, 100.0 * sigma);
    line.append("\n\n");
    write_stderr(line);
}

// softmax: each probability in float, the sum in double
fn prob_of(logits: const f32[:], tok: i32) -> f32 {
    var max_logit = logits[0];
    for l in logits { max_logit = max(max_logit, l); }
    var sum_exp: f64 = 0.0;
    for l in logits { let e: f32 = exp(l - max_logit); sum_exp += e; }
    let e: f32 = exp(logits[tok] - max_logit);
    return (e / sum_exp) as f32;
}

// perplexity_v2 (--ppl-stride): windows of the context's size every stride tokens, each token
// output, the last stride of each scored; no BOS (llama.cpp sets it after the decode, and restores it)
fn perplexity_v2(c: context::Context&, m: model::Model&, text: const u8[:], stride: i64, n_batch: i64, n_chunks: i64, output_type: i64) {
    write_stderr("perplexity_v2: tokenizing the input ..\n");
    var tokens: i32[>..] = [];
    vocab::tokenize(text, true, false, tokens);
    let n_ctx = c.n_ctx;
    if tokens.len < 2 * n_ctx {
        write_stderr(str("perplexity_v2: you need at least ", 2 * n_ctx, " tokens to evaluate perplexity with a context of ", n_ctx, "\n"));
        write_stderr(str("perplexity_v2: the data file you provided tokenizes to only ", tokens.len, " tokens\n"));
        return;
    }
    let calc_chunk = n_ctx;
    write_stderr(str("perplexity_v2: have ", tokens.len, " tokens. Calculation chunk = ", calc_chunk, "\n"));
    if tokens.len <= calc_chunk {
        write_stderr(str("perplexity_v2: there are only ", tokens.len, " tokens, this is not enough for a context size of ", n_ctx, " and stride ", stride, "\n"));
        return;
    }
    let n_chunk_max = (tokens.len - calc_chunk + stride - 1) / stride;
    let n_chunk = if n_chunks < 0 { n_chunk_max } else { min(n_chunks, n_chunk_max) };
    let n_vocab = vocab::n_tokens();
    var count = 0;
    var nll: f64 = 0.0;
    let n_seq = max(1, n_batch / n_ctx);
    write_stderr(str("perplexity_v2: computing over ", n_chunk, " chunks, n_ctx=", n_ctx, ", batch_size=", n_batch, ", n_seq=", n_seq, "\n"));
    var logits: f32[>..] = [];
    var all: f32[>..] = [];
    var batch: i32[>..] = [];
    var outputs: i32[>..] = [];
    var line: u8[>..] = [];
    for i in n_chunk {
        // a window larger than a sequence's cells (several sequences, each its own cells): llama.cpp's
        // decode fails, and perplexity_v2 returns without a word
        guard calc_chunk <= c.n_ctx_seq else { return; }
        let start = i * stride;
        let end = start + calc_chunk;
        let num_batches = (calc_chunk + n_batch - 1) / n_batch;
        let t0 = clock();
        context::clear(c);
        all.clear();
        for j in num_batches {
            let batch_start = start + j * n_batch;
            let batch_size = min(end - batch_start, n_batch);
            batch.clear();
            outputs.clear();
            for k in batch_size { batch.push(tokens[batch_start + k]); outputs.push(k as i32); }
            context::decode(c, m, batch, logits, outputs);
            all.append(logits);
        }
        if i == 0 {
            let t_total = (clock() - t0) as f32;
            line.clear();
            format(line, "perplexity_v2: ");
            fixed(line, t_total, 2);
            format(line, " seconds per pass - ETA ");
            write_stderr(line);
            var total_seconds = (t_total * n_chunk) as! i64;
            line.clear();
            if total_seconds >= 60 * 60 {
                format(line, total_seconds / (60 * 60), " hours ");
                total_seconds = total_seconds % (60 * 60);
            }
            fixed(line, total_seconds as f64 / 60.0, 2);
            format(line, " minutes\n");
            write_stdout(line);
        }
        for j in n_ctx - stride - 1..n_ctx - 1 {
            let prob = prob_of(all[j * n_vocab..(j + 1) * n_vocab], tokens[start + j + 1]);
            let lp: f32 = log(prob);
            nll += -lp;
            count++;
        }
        line.clear();
        if output_type == 0 {
            format(line, "[", i + 1, "]");
            fixed(line, exp(nll / count), 4);
            line.push(',');
        } else {
            let at = str(i * stride);
            for _ in max(0, 8 - at.len) { line.push(' '); }
            line.append(at);
            line.append("  ");
            fixed(line, exp(nll / count), 4);
            line.push('\n');
        }
        write_stdout(line);
        flush_stdout();
    }
    write_stdout("\n");
}

fn main() {
    let args = console::utf8_args();
    arg::params.n_ctx = 512;
    arg::params.escape = false;
    if !arg::parse(args, arg::Example.Perplexity) { exit(1); }
    let p = arg::params;
    let model_path = p.model_path;
    let text = p.prompt;
    let n_ctx = p.n_ctx;
    if n_ctx <= 0 { fail("perplexity tool requires '--ctx-size' > 0"); }
    // a sequence for each chunk of a batch, each of n_ctx (n_parallel); the tasks at least 4 in one cache
    let tasks = p.hellaswag || p.winogrande || p.multiple_choice;
    let n_seq = if tasks { max(4, p.n_parallel) } else { max(1, p.n_batch / n_ctx) };
    let n_batch = min(p.n_batch, n_seq * n_ctx);
    if !tasks && !(n_batch < n_ctx || n_batch % n_ctx == 0) { abort("GGML_ASSERT(n_batch < n_ctx || n_batch % n_ctx == 0) failed"); }
    let n_threads = if p.n_threads > 0 { p.n_threads as! i32 } else { llama::default_threads() };   // postprocess_cpu_params
    // the strided perplexity's context: half a stride more
    var n_ctx_total = n_seq * n_ctx;
    if p.ppl_stride > 0 {
        write_stderr(str("Will perform strided perplexity calculation -> adjusting context size from ", n_ctx_total, " to ",
                         n_ctx_total + p.ppl_stride / 2, "\n"));
        n_ctx_total += p.ppl_stride / 2;
    }
    let n_chunks = p.n_chunks;

    var m = model::Model { .. };
    model::n_gpu_layers = p.n_gpu_layers;
    // the port keeps one sequence in T5's cache
    if n_seq > 1 {
        var peek = model::Model { .. };
        fit::load_measured(peek, model_path);
        let one_seq = peek.hp.arch == model::Arch.T5;
        model::free(peek);
        if one_seq { fail(str("this model's cache holds one sequence here: set '--batch-size' to at most '--ctx-size' (", n_ctx, ")")); }
    }
    model::load(m, model_path);
    // the LoRA adapters, before the context (common_init_result): without them, no context
    var c = context::Context { n_threads: n_threads, n_ubatch: min(n_batch, p.n_ubatch), .. };
    arg::context_params(c);
    c.unified = p.kv_unified || tasks;
    c.n_seq_max = n_seq;
    if !adapters::load(m) || !adapters::context_ok(c, m) {
        adapters::no_context();
        write_stderr("llama_perplexity: failed to create context\n");
        exit(1);
    }
    let add_bos = vocab::add_bos;
    assert(!vocab::add_eos);

    context::init(c, m, n_ctx_total);
    // the control vectors (common_init_from_params), without them if they cannot be, nor the adapters
    if cvec::apply(m) { adapters::apply(); }

    var workers: i64[>..] = [];
    for w in max(1, hardware_threads()) { workers.push(thread_spawn(scorer)); }
    fn stop_workers() {
        for w in workers { qput(Row { i: -1, tok: 0, mode: 0, logits: [], base: [] }); }
        for w in workers { thread_wait(w); }
    }
    if p.multiple_choice {
        multiple_choice_score(c, m, text, p.multiple_choice_tasks, n_batch);
        stop_workers();
        write_stdout("\n");        // main's LOG after the results
        return;
    }
    if p.winogrande {
        winogrande_score(c, m, text, p.winogrande_tasks, n_batch);
        stop_workers();
        write_stdout("\n");        // main's LOG after the results
        return;
    }
    if p.hellaswag {
        hellaswag_score(c, m, text, p.hellaswag_tasks, n_batch);
        stop_workers();
        write_stdout("\n");        // main's LOG after the results
        return;
    }
    if p.ppl_stride > 0 {
        perplexity_v2(c, m, text, p.ppl_stride, n_batch, n_chunks, p.ppl_output_type);
        stop_workers();
        write_stdout("\n");        // main's LOG after the results
        return;
    }
    if p.kl_divergence {
        kl_divergence(c, m, p.logits_file, n_batch, n_chunks, add_bos);
        stop_workers();
        write_stdout("\n");        // main's LOG after the results
        return;
    }

    // --kl-divergence-base: the header, then the tokens and each scored row's log-probabilities
    let base_file = p.logits_file;
    if base_file.len > 0 {
        var h: u8[>..] = [];
        h.append("_logits_");
        binary::write_u32le(h, n_ctx as! u32);
        guard write_file(base_file, h) else {
            write_stderr(str("perplexity: failed to open ", base_file, " for writing\n"));
            stop_workers();
            write_stdout("\n");
            return;
        }
        write_stderr(str("perplexity: saving all logits to ", base_file, "\n"));
    }

    var tokens: i32[>..] = [];
    let t_tok = clock();
    vocab::tokenize(text, true, false, tokens);
    write_stderr(str("perplexity: tokenization took ", (clock() - t_tok) * 1000.0, " ms\n"));
    if tokens.len < 2 * n_ctx {
        fail(str("you need at least ", 2 * n_ctx, " tokens to evaluate perplexity with a context of ", n_ctx,
                 "; the file tokenizes to only ", tokens.len));
    }

    let n_vocab = vocab::n_tokens();
    let n_chunk_max = tokens.len / n_ctx;
    let n_chunk = if n_chunks < 0 { n_chunk_max } else { min(n_chunks, n_chunk_max) };
    let num_batches = (n_ctx + n_batch - 1) / n_batch;
    let first = n_ctx / 2;
    write_stderr(str("perplexity: calculating perplexity over ", n_chunk, " chunks, n_ctx=", n_ctx,
                     ", batch_size=", n_batch, ", n_seq=", n_seq, "\n"));

    var count = 0;
    var nll: f64 = 0.0;
    var nll2: f64 = 0.0;
    var logits: f32[>..] = [];
    var all_logits: f32[>..] = [];
    var outputs: i32[>..] = [];
    var batch: i32[>..] = [];
    var pos: i64[>..] = [];
    var seqs: u64[>..] = [];
    var line: u8[>..] = [];
    var nlls: f64[>..] = [];
    if base_file.len > 0 {
        var h: u8[>..] = [];
        binary::write_u32le(h, n_vocab as! u32);
        binary::write_u32le(h, n_chunk as! u32);
        for t in tokens[..n_chunk * n_ctx] { binary::write_u32le(h, t as! u32); }
        append_file(base_file, h);
    }
    let nv = 2 * ((n_vocab + 1) / 2) + 4;
    var qrows: u8[>..] = [];

    var i = 0;
    while i < n_chunk {
        let start = i * n_ctx;
        let end = start + n_ctx;
        let n_seq_batch = min(n_seq, n_chunk - i);
        let t0 = clock();
        context::clear(c);
        all_logits.clear();
        if n_seq > 1 {
            // the chunks of the batch, a sequence each, their second halves output
            batch.clear();
            pos.clear();
            seqs.clear();
            outputs.clear();
            for seq in n_seq_batch {
                let seq_start = start + seq * n_ctx;
                for k in n_ctx {
                    if k >= first { outputs.push(batch.len as i32); }
                    batch.push(if add_bos && k == 0 { vocab::special_bos_id } else { tokens[seq_start + k] });
                    pos.push(k);
                    seqs.push((1 as u64) << seq);
                }
            }
            context::decode_seqs(c, m, batch, pos, seqs, all_logits, outputs, c.n_ubatch);
        }
        for j in (if n_seq > 1 { 0 } else { num_batches }) {
            let batch_start = start + j * n_batch;
            let batch_size = min(end - batch_start, n_batch);
            batch.clear();
            outputs.clear();
            for k in batch_size {
                // the first token of a chunk is BOS where the model wants one
                batch.push(if add_bos && j == 0 && k == 0 { vocab::special_bos_id } else { tokens[batch_start + k] });
                if j * n_batch + k >= first { outputs.push(k as i32); }
            }
            if outputs.len == 0 {
                // llama.cpp asks for no logits here; decode still computes the last
                context::decode(c, m, batch, logits);
            } else {
                context::decode(c, m, batch, logits, outputs);
                all_logits.append(logits);
            }
        }
        if i == 0 {
            // the ETA: LOG_INF's part on stderr, LOG's on stdout
            let t_total = (clock() - t0) as f32;  // a float, as llama.cpp's
            line.clear();
            format(line, "perplexity: ");
            fixed(line, t_total, 2);
            format(line, " seconds per pass - ETA ");
            write_stderr(line);
            var total_seconds = (t_total * n_chunk / n_seq) as! i64;
            line.clear();
            if total_seconds >= 60 * 60 {
                format(line, total_seconds / (60 * 60), " hours ");
                total_seconds = total_seconds % (60 * 60);
            }
            fixed(line, total_seconds as f64 / 60.0, 2);
            format(line, " minutes\n");
            write_stdout(line);
        }
        // score tokens first + 1 .. end - 1 of each chunk from the logits of
        // first .. end - 2 on the workers, as llama.cpp does: with a large
        // vocabulary this costs as much as the model; summed in row order
        let n_rows = n_ctx - 1 - first;
        for seq in n_seq_batch {
            let base = seq * (n_ctx - first) * n_vocab;     // its rows among the outputs
            for t in n_rows {
                let at = base + t * n_vocab;
                qput(Row { i: t as i32, tok: tokens[start + seq * n_ctx + first + t + 1], mode: if base_file.len > 0 { 1 } else { 0 },
                           logits: all_logits[at..at + n_vocab], base: [] });
            }
            nlls.clear();
            nlls.resize(n_rows, 0.0);
            if base_file.len > 0 { qrows.clear(); qrows.resize(n_rows * nv * 2, 0); }
            for done in n_rows {
                let s = qget<Score>();
                nlls[s.i] = s.nll;
                if base_file.len > 0 {
                    let at = s.i as i64 * nv * 2;
                    for x, k in s.q { qrows[at + 2 * k] = (x & 0xff) as! u8; qrows[at + 2 * k + 1] = (x >> 8) as! u8; }
                }
            }
            if base_file.len > 0 { append_file(base_file, qrows); }
            for v in nlls {
                nll += v;
                nll2 += v * v;
            }
            count += n_ctx - first - 1;
            line.clear();
            if p.ppl_output_type == 0 {
                format(line, "[", i + seq + 1, "]");
                fixed(line, exp(nll / count), 4);
                line.push(',');
            } else {
                let av = nll / count;
                var av2 = nll2 / count - av * av;
                if av2 > 0.0 { av2 = sqrt(av2 / (count - 1)); }
                let at = str(i * n_ctx);
                for _ in max(0, 8 - at.len) { line.push(' '); }
                line.append(at);
                line.append("  ");
                fixed(line, exp(nll / count), 4);
                line.append("  ");
                number::fmt_f(line, 4, 6, av);
                line.append("  ");
                number::fmt_f(line, 4, 6, av2);
                line.push('\n');
            }
            write_stdout(line);
        }
        flush_stdout();
        i += n_seq;
    }
    write_stdout("\n");
    stop_workers();

    nll2 /= count;
    nll /= count;
    let ppl = exp(nll);
    nll2 -= nll * nll;
    if nll2 > 0.0 {
        nll2 = sqrt(nll2 / (count - 1));
        line.clear();
        format(line, "Final estimate: PPL = ");
        fixed(line, ppl, 4);
        format(line, " +/- ");
        fixed(line, nll2 * ppl, 5);
        format(line, "\n");
        write_stderr(line);     // LOG_INF
    } else {
        write_stderr("Unexpected negative standard deviation of log(prob)\n");
    }
    write_stdout("\n");        // main's LOG after the results
}
