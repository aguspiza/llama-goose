// Sampling: the chain llama.cpp's common_sampler builds, and its grammar.
// A given seed draws the same tokens as llama.cpp: the RNG is std::mt19937
// and the uniform draws follow libstdc++'s generate_canonical.
// Sorting is stable, by logit, but the top-k of 128 or fewer, which is
// libstdc++'s std::partial_sort: tokens with exactly equal logits come out
// in its order. Only a full sort's equal logits may come out in another.
// port-of: src/llama-sampler.cpp common/sampling.cpp common/reasoning-budget.cpp
import std;
import ggml from "../ggml";
import ggml.gguf;
import math;
import os;
import .vocab;
import .grammar;
namespace sampler;

let DEFAULT_SEED: u32 = 0xFFFFFFFF;

//
// std::mt19937
//

struct Mt19937 { mt: u32[624], index: i64 }

fn mt_seed(r: Mt19937&, seed: u32) {
    r.mt[0] = seed;
    for i in 1..624 {
        let prev = r.mt[i - 1];
        r.mt[i] = 1812433253 * (prev ^ (prev >> 30)) + i as u32;
    }
    r.index = 624;
}

fn mt_next(r: Mt19937&) -> u32 {
    if r.index >= 624 {
        for i in 624 {
            let y = (r.mt[i] & 0x80000000) | (r.mt[(i + 1) % 624] & 0x7FFFFFFF);
            var v = r.mt[(i + 397) % 624] ^ (y >> 1);
            if y & 1 != 0 { v ^= 0x9908B0DF; }
            r.mt[i] = v;
        }
        r.index = 0;
    }
    var y = r.mt[r.index];
    r.index += 1;
    y ^= y >> 11;
    y ^= (y << 7) & 0x9D2C5680;
    y ^= (y << 15) & 0xEFC60000;
    y ^= y >> 18;
    return y;
}

// std::uniform_real_distribution<double>(0, 1): generate_canonical<double, 53>
// takes two 32-bit draws.
fn uniform_f64(r: Mt19937&) -> f64 {
    let lo: f64 = mt_next(r);
    let hi: f64 = mt_next(r);
    let ret = (lo + hi * 4294967296.0) / 18446744073709551616.0;
    return if ret >= 1.0 { 0.9999999999999999 } else { ret };
}

// std::uniform_real_distribution<float>(0, 1): one draw.
fn uniform_f32(r: Mt19937&) -> f32 {
    let g: f32 = mt_next(r);
    let ret = g / 4294967296.0;
    return if ret >= 1.0 { 0.99999994 } else { ret };
}

// get_rng_seed: the default seed means "pick one".
fn rng_seed(seed: u32) -> u32 {
    if seed != DEFAULT_SEED { return seed; }
    return (random_seed() & 0xFFFFFFFF) as! u32;
}

//
// candidates
//

struct Cand { id: i32, logit: f32, p: f32 }

// The candidates: cands[start..start + size], as llama_token_data_array.
struct Cands { start: i64, size: i64, selected: i64, sorted: bool }

let NEG_INF: f32 = -1.0 / 0.0;

fn view(c: Cand[>..]&, a: Cands) -> Cand[:] { c[a.start..a.start + a.size] }

// Sorts by logit, highest first (the partial sorts of llama.cpp, in full).
fn sort_desc(xs: Cand[:]) { stable_sort(xs) { a, b => a.logit > b.logit }; }

// llama_token_data_array_partial_sort_inplace: the k highest logits in
// xs[..k], sorted, the rest left: of a vocab of 150,000 tokens the samplers
// keep 40. Up to 128 llama.cpp's std::partial_sort (libstdc++'s heap select
// and heap sort), beyond its sort by buckets, so that equal logits (all the
// tokens a grammar refuses, or Chatterbox's suppressed ones) come out in its
// order: top-p's cut can depend on it.
fn top_k_desc(xs: Cand[:], k: i64) {
    if k > 128 {
        var res: Cand[>..] = [];
        bucket_partial_sort(xs, k, res);
        for i in k { xs[i] = res[i]; }
        return;
    }
    partial_sort_desc(xs, k);
}

// llama_token_data_array_partial_sort: the candidates by buckets of their
// logit (128 over -10..10), those of the buckets holding the npartial
// highest into res, each bucket above the last sorted (std::sort), the last
// one partially (std::partial_sort) up to npartial.
fn bucket_partial_sort(xs: const Cand[:], npartial: i64, res: Cand[>..]&) {
    let nbuckets = 128;
    let bucket_low: f32 = -10.0;
    let bucket_high: f32 = 10.0;
    let bucket_scale: f32 = nbuckets as f32 / (bucket_high - bucket_low);
    let bucket_inter: f32 = -bucket_low * bucket_scale;
    var bucket_idx: i64[>..] = [];
    var histo: i64[>..] = [];
    histo.resize(nbuckets, 0);
    for x in xs {
        // int(bucket_scale * val + bucket_inter), clamped (-inf to the lowest bucket)
        let f = bucket_scale * x.logit + bucket_inter;
        let ib = if !(f > 0.0) { 0 } else if f >= (nbuckets - 1) as f32 { nbuckets - 1 } else { f as i64 };
        bucket_idx.push(ib);
        histo[ib] += 1;
    }
    var nhave = 0;
    var ib = nbuckets - 1;
    while ib >= 0 {
        nhave += histo[ib];
        if nhave >= npartial { break; }
        ib -= 1;
    }
    ib = max(ib, 0);
    res.clear();
    res.resize(nhave, Cand { .. });
    var ptrs: i64[>..] = [];
    var at = 0;
    var j = nbuckets - 1;
    while j >= ib {
        ptrs.push(at);
        at += histo[j];
        j -= 1;
    }
    for x, i in xs {
        let b = bucket_idx[i];
        if b >= ib {
            res[ptrs[nbuckets - 1 - b]] = x;
            ptrs[nbuckets - 1 - b] += 1;
        }
    }
    var p = 0;
    var ndone = 0;
    j = nbuckets - 1;
    while j > ib {
        std_sort_desc(res[p..p + histo[j]]);
        p += histo[j];
        ndone += histo[j];
        j -= 1;
    }
    partial_sort_desc(res[p..p + histo[ib]], npartial - ndone);
}

// std::partial_sort(xs, xs + k, xs + len), comp a.logit > b.logit
fn partial_sort_desc(xs: Cand[:], k: i64) {
    guard k > 0 else { return; }
    // __heap_select: a heap of the first k by comp (a.logit > b.logit), the
    // lowest logit on top, which each higher token replaces
    make_heap(xs, k);
    for i in k..xs.len {
        if xs[i].logit > xs[0].logit { pop_heap(xs, k, i); }
    }
    // __sort_heap
    var last = k;
    while last > 1 {
        last -= 1;
        pop_heap(xs, last, last);
    }
}

// libstdc++'s std::sort (introsort: the median of three as the pivot, a heap
// sort once 2 log2(n) levels are used up, runs of at most 16 left, then an
// insertion sort), comp a.logit > b.logit
fn std_sort_desc(xs: Cand[:]) {
    let n = xs.len;
    guard n > 1 else { return; }
    var lg = 0;
    var x = n;
    while x > 1 { x >>= 1; lg++; }
    std_introsort(xs, 0, n, 2 * lg);
    if n > 16 {
        std_insertion(xs, 0, 16);
        for i in 16..n { std_linear_insert(xs, i); }
    } else {
        std_insertion(xs, 0, n);
    }
}

recursive fn std_introsort(xs: Cand[:], first: i64, last0: i64, depth0: i64) {
    var last = last0;
    var depth = depth0;
    while last - first > 16 {
        if depth == 0 {
            // __partial_sort(first, last, last)
            partial_sort_desc(xs[first..last], last - first);
            return;
        }
        depth--;
        let mid = first + (last - first) / 2;
        std_median_to_first(xs, first, first + 1, mid, last - 1);
        // __unguarded_partition(first + 1, last, first)
        var lo = first + 1;
        var hi = last;
        var cut = 0;
        while true {
            while xs[lo].logit > xs[first].logit { lo++; }
            hi--;
            while xs[first].logit > xs[hi].logit { hi--; }
            if !(lo < hi) { cut = lo; break; }
            let t = xs[lo];
            xs[lo] = xs[hi];
            xs[hi] = t;
            lo++;
        }
        std_introsort(xs, cut, last, depth);
        last = cut;
    }
}

fn std_median_to_first(xs: Cand[:], result: i64, a: i64, b: i64, c: i64) {
    fn comp(i: i64, j: i64) -> bool { xs[i].logit > xs[j].logit }
    fn swap(i: i64, j: i64) { let t = xs[i]; xs[i] = xs[j]; xs[j] = t; }
    if comp(a, b) {
        if comp(b, c) { swap(result, b); } else if comp(a, c) { swap(result, c); } else { swap(result, a); }
    } else if comp(a, c) { swap(result, a); }
    else if comp(b, c) { swap(result, c); }
    else { swap(result, b); }
}

fn std_insertion(xs: Cand[:], first: i64, last: i64) {
    guard first != last else { return; }
    for i in first + 1..last {
        if xs[i].logit > xs[first].logit {
            let v = xs[i];
            var j = i;
            while j > first { xs[j] = xs[j - 1]; j--; }
            xs[first] = v;
        } else {
            std_linear_insert(xs, i);
        }
    }
}

// __unguarded_linear_insert
fn std_linear_insert(xs: Cand[:], at: i64) {
    let v = xs[at];
    var last = at;
    var next = at - 1;
    while v.logit > xs[next].logit {
        xs[last] = xs[next];
        last = next;
        next--;
    }
    xs[last] = v;
}

// libstdc++'s heap of stl_heap.h over h[..len], with comp(a, b) = a.logit > b.logit.
fn make_heap(h: Cand[:], len: i64) {
    guard len >= 2 else { return; }
    var parent = (len - 2) / 2;
    while true {
        adjust_heap(h, parent, len, h[parent]);
        if parent == 0 { return; }
        parent -= 1;
    }
}

// __pop_heap(first, first + len, result): the top to h[result], and
// h[result]'s value sifted into the heap.
fn pop_heap(h: Cand[:], len: i64, result: i64) {
    let value = h[result];
    h[result] = h[0];
    adjust_heap(h, 0, len, value);
}

fn adjust_heap(h: Cand[:], hole0: i64, len: i64, value: Cand) {
    var hole = hole0;
    let top = hole0;
    var child = hole0;
    while child < (len - 1) / 2 {
        child = 2 * (child + 1);
        if h[child].logit > h[child - 1].logit { child -= 1; }
        h[hole] = h[child];
        hole = child;
    }
    if (len & 1) == 0 && child == (len - 2) / 2 {
        child = 2 * (child + 1);
        h[hole] = h[child - 1];
        hole = child - 1;
    }
    // __push_heap
    var parent = (hole - 1) / 2;
    while hole > top && h[parent].logit > value.logit {
        h[hole] = h[parent];
        hole = parent;
        parent = (hole - 1) / 2;
    }
    h[hole] = value;
}

fn temp_impl(xs: Cand[:], temp: f32) {
    guard xs.len > 0 else { return; }
    if temp <= 0.0 {
        // keep the token with the highest logit; the rest become -inf
        var max_i = 0;
        var max_l = xs[0].logit;
        for i in 1..xs.len {
            if xs[i].logit > max_l {
                xs[max_i].logit = NEG_INF;
                max_i = i;
                max_l = xs[i].logit;
            } else {
                xs[i].logit = NEG_INF;
            }
        }
        return;
    }
    for &x in xs { x.logit /= temp; }
}

fn softmax_impl(c: Cand[>..]&, a: Cands&, do_sort: bool) {
    assert(a.size > 0);
    if do_sort && !a.sorted {
        top_k_desc(view(c, a), a.size);
        a.sorted = true;
    }
    let xs = view(c, a);
    var max_l = xs[0].logit;
    if !a.sorted { for x in xs { max_l = max(max_l, x.logit); } }
    var cum_sum: f32 = 0.0;
    for &x in xs {
        let p = expf(x.logit - max_l);
        x.p = p;
        cum_sum += p;
    }
    for &x in xs { x.p /= cum_sum; }
}

fn expf(x: f32) -> f32 { exp(x) }
fn logf(x: f32) -> f32 { log(x) }

//
// the samplers
//

enum Kind {
    LogitBias, Penalties, TopNSigma, TopK, Typical, TopP, MinP, Xtc, TempExt, Greedy, Dist, Dry,
    Infill, AdaptiveP, Mirostat, MirostatV2,
}

// One sampler of the chain, with its parameters (a, b, c, k, n by kind), its
// RNG and mirostat's running target mu.
// adaptive-p: a its target, b its decay, mu and c its weighted sum and total weight, k the token it
// drew (pending_token_id), pf that token's probability before the transform
struct Sampler { kind: Kind, a: f32, b: f32, c: f32, k: i64, min_keep: i64, rng: Mt19937, seed: u32, n: i64, mu: f32, pf: f32 }

// A token's logit bias (llama_logit_bias).
struct Bias { token: i32, bias: f32 }

// The parameters common_params_sampling gives, with its defaults.
struct Params {
    seed: u32 = 0xFFFFFFFF,
    n_probs: i64 = 0,
    min_keep: i64 = 0,
    top_k: i64 = 40,
    top_p: f32 = 0.95,
    min_p: f32 = 0.05,
    xtc_probability: f32 = 0.0,
    xtc_threshold: f32 = 0.10,
    typ_p: f32 = 1.0,
    temp: f32 = 0.80,
    dynatemp_range: f32 = 0.0,
    dynatemp_exponent: f32 = 1.0,
    penalty_last_n: i64 = 64,
    penalty_repeat: f32 = 1.0,
    penalty_freq: f32 = 0.0,
    penalty_present: f32 = 0.0,
    dry_multiplier: f32 = 0.0,
    dry_base: f32 = 1.75,
    dry_allowed_length: i64 = 2,
    dry_penalty_last_n: i64 = 64,
    // the sequence breakers, each ended by a NUL: newline, colon, quote, star
    dry_breakers: u8[..256] = [10, 0, 58, 0, 34, 0, 42, 0],
    mirostat: i64 = 0,
    mirostat_tau: f32 = 5.0,
    mirostat_eta: f32 = 0.10,
    top_n_sigma: f32 = -1.0,
    adaptive_target: f32 = -1.0,
    adaptive_decay: f32 = 0.90,
    // the configurable part of the chain, in order (common_sampler_type)
    order: Kind[..16] = [Kind.Penalties, Kind.Dry, Kind.TopNSigma, Kind.TopK, Kind.Typical,
                        Kind.TopP, Kind.MinP, Kind.Xtc, Kind.TempExt],
    // the parameters the user gave (USER_* bits): the model's own
    // recommendations (general.sampling.*) do not override them
    user_set: u64 = 0,
    // -l's biases, then with --ignore-eos the end-of-generation tokens' (-inf)
    logit_bias: Bias[..1024] = [],
    ignore_eos: bool = false,
}

let USER_SAMPLERS: u64 = 1;
let USER_TOP_K: u64 = 2;
let USER_TOP_P: u64 = 4;
let USER_MIN_P: u64 = 8;
let USER_XTC_PROBABILITY: u64 = 16;
let USER_XTC_THRESHOLD: u64 = 32;
let USER_TEMP: u64 = 64;
let USER_PENALTY_LAST_N: u64 = 128;
let USER_PENALTY_REPEAT: u64 = 256;
let USER_MIROSTAT: u64 = 512;
let USER_MIROSTAT_TAU: u64 = 1024;
let USER_MIROSTAT_ETA: u64 = 2048;

// A metadata value as llama_model_meta_val_str gives it (gguf_kv_to_str),
// for the numeric types and strings; false if the key is absent.
fn meta_str(meta: gguf::Ctx, key: const u8[:], out: u8[>..]&) -> bool {
    let id = gguf::find_key(meta, key);
    guard id >= 0 else { return false; }
    out.clear();
    match gguf::get_kv_type(meta, id) {
        gguf::UINT8 => format(out, gguf::get_val_u8(meta, id)),
        gguf::INT8 => format(out, gguf::get_val_i8(meta, id)),
        gguf::UINT16 => format(out, gguf::get_val_u16(meta, id)),
        gguf::INT16 => format(out, gguf::get_val_i16(meta, id)),
        gguf::UINT32 => format(out, gguf::get_val_u32(meta, id)),
        gguf::INT32 => format(out, gguf::get_val_i32(meta, id)),
        gguf::UINT64 => format(out, gguf::get_val_u64(meta, id)),
        gguf::INT64 => format(out, gguf::get_val_i64(meta, id)),
        gguf::FLOAT32 => format_flt(out, gguf::get_val_f32(meta, id), 6),     // std::to_string
        gguf::FLOAT64 => format_flt(out, gguf::get_val_f64(meta, id), 6),
        gguf::BOOL => out.append(if gguf::get_val_bool(meta, id) { "true" } else { "false" }),
        gguf::STRING => gguf::get_val_str(meta, id, out),
        _ => { return false; },
    }
    return true;
}

// The model's recommended sampling (common_params_sampling_apply_model_defaults).
fn apply_model_defaults(p: Params&, meta: gguf::Ctx) {
    var buf: u8[>..] = [];
    fn get_int(key: const u8[:], dst: i64&, bit: u64) {
        guard p.user_set & bit == 0 && meta_str(meta, key, buf) else { return; }
        let v, ok = parse_int(trim(buf));
        if ok { dst = v; }
    }
    fn get_float(key: const u8[:], dst: f32&, bit: u64) {
        guard p.user_set & bit == 0 && meta_str(meta, key, buf) else { return; }
        let v, ok = parse_flt(trim(buf));
        if ok { dst = v as f32; }
    }
    if p.user_set & USER_SAMPLERS == 0 && meta_str(meta, "general.sampling.sequence", buf) {
        var order: Kind[..16] = [];
        each_split(buf, ';') { if order.len < order.cap { let k, ok = kind_from_name(trim(it)); if ok { order.push(k); } } };
        if order.len > 0 { p.order = order; }
    }
    get_int("general.sampling.top_k", p.top_k, USER_TOP_K);
    get_float("general.sampling.top_p", p.top_p, USER_TOP_P);
    get_float("general.sampling.min_p", p.min_p, USER_MIN_P);
    get_float("general.sampling.xtc_probability", p.xtc_probability, USER_XTC_PROBABILITY);
    get_float("general.sampling.xtc_threshold", p.xtc_threshold, USER_XTC_THRESHOLD);
    get_float("general.sampling.temp", p.temp, USER_TEMP);
    get_int("general.sampling.penalty_last_n", p.penalty_last_n, USER_PENALTY_LAST_N);
    get_float("general.sampling.penalty_repeat", p.penalty_repeat, USER_PENALTY_REPEAT);
    get_int("general.sampling.mirostat", p.mirostat, USER_MIROSTAT);
    get_float("general.sampling.mirostat_tau", p.mirostat_tau, USER_MIROSTAT_TAU);
    get_float("general.sampling.mirostat_eta", p.mirostat_eta, USER_MIROSTAT_ETA);
    // then common_init_result's --ignore-eos: the end-of-generation tokens banned by logit biases
    if p.ignore_eos && vocab::special_eos_id == vocab::TOKEN_NULL {
        write_stderr("cmn  common_init_: vocab does not have an EOS token, ignoring --ignore-eos\n");
        p.ignore_eos = false;
    }
    if p.ignore_eos {
        for i in vocab::n_tokens() {
            if vocab::is_eog(i as i32) { add_bias(p, Bias { token: i as i32, bias: NEG_INF }); }
        }
    }
}

// An end-of-generation token banned (-inf), which common_sampler_init refuses with a grammar.
fn eog_banned(p: Params&) -> bool {
    for lb in p.logit_bias { if lb.bias == NEG_INF && vocab::is_eog(lb.token) { return true; } }
    return false;
}

fn add_bias(p: Params&, b: Bias) {
    guard p.logit_bias.len < p.logit_bias.cap else { abort("more than 1024 logit biases: not supported"); }
    p.logit_bias.push(b);
}

// common_sampler_types_from_names, with its alternative names (the canonical
// ones in kebab case and without dashes, nucleus, temp, typ), in any case;
// ok false if unknown.
fn kind_from_name(name0: const u8[:]) -> Kind, bool {
    var name: u8[>..] = [];
    for c in name0 { name.push(if c >= 'A' && c <= 'Z' { c + 32 } else { c }); }
    if name == "dry" { return Kind.Dry, true; }
    if name == "top_k" || name == "top-k" || name == "topk" { return Kind.TopK, true; }
    if name == "top_p" || name == "top-p" || name == "topp" || name == "nucleus" { return Kind.TopP, true; }
    if name == "top_n_sigma" || name == "top-n-sigma" || name == "topnsigma" { return Kind.TopNSigma, true; }
    if name == "min_p" || name == "min-p" || name == "minp" { return Kind.MinP, true; }
    if name == "xtc" { return Kind.Xtc, true; }
    if name == "typ_p" || name == "typ-p" || name == "typp" || name == "typ" { return Kind.Typical, true; }
    if name == "temperature" || name == "temp" { return Kind.TempExt, true; }
    if name == "penalties" { return Kind.Penalties, true; }
    if name == "infill" { return Kind.Infill, true; }
    if name == "adaptive_p" || name == "adaptive-p" || name == "adaptivep" { return Kind.AdaptiveP, true; }
    return Kind.Dist, false;
}

// common_sampler_types_from_chars, for one char; ok false if unknown.
fn kind_from_char(c: u8) -> Kind, bool {
    let kind = match c {
        'd' => Kind.Dry, 'k' => Kind.TopK, 'y' => Kind.Typical, 'p' => Kind.TopP, 's' => Kind.TopNSigma,
        'm' => Kind.MinP, 't' => Kind.TempExt, 'x' => Kind.Xtc, 'i' => Kind.Infill, 'e' => Kind.Penalties,
        'a' => Kind.AdaptiveP, _ => { return Kind.Dist, false; },
    };
    return kind, true;
}

// common_sampler_type_to_str
fn type_to_str(kind: Kind) -> const u8[:] {
    return match kind {
        Dry => "dry", TopK => "top_k", Typical => "typ_p", TopP => "top_p", TopNSigma => "top_n_sigma",
        MinP => "min_p", Xtc => "xtc", TempExt => "temperature", Penalties => "penalties",
        Infill => "infill", AdaptiveP => "adaptive_p", _ => "",
    };
}

// common_sampler_type_to_chr
fn type_to_chr(kind: Kind) -> u8 {
    return match kind {
        Dry => 'd', TopK => 'k', Typical => 'y', TopP => 'p', TopNSigma => 's', MinP => 'm',
        Xtc => 'x', TempExt => 't', Infill => 'i', Penalties => 'e', AdaptiveP => 'a', _ => '?',
    };
}

struct Count { id: i32, n: i32 }

// The chain and its state: the penalties' window of recent tokens, and how
// often each appears in it (sorted by token).
struct Chain {
    samplers: Sampler[..16],
    prev: i32[..4096],           // the last penalty_last_n accepted tokens, oldest first
    counts: Count[..4096],
    dry_last: i32[..4096],       // the last dry_penalty_last_n accepted tokens, oldest first
    biases: Bias[..1024],        // the logit-bias sampler's: the parameters' (the model's suppressed tokens follow, -inf,
                                 // from vocab::suppress_tokens: Chatterbox's are its whole text vocabulary)
    has_grammar: bool = false,   // the tokens are checked against the grammar (llama/grammar.goose)
    grammar_lazy: bool = false,  // the grammar waits for a trigger
    rb: Budget,                  // the reasoning budget, when rb.on
}

//
// the reasoning budget (common/reasoning-budget.cpp): it counts the tokens
// of a reasoning block, from a start sequence to an end one, and past the
// budget forces the end (a message, then the first end sequence); while a
// block is open, a lazy grammar is not applied
//

enum BudgetState { Idle, Counting, Forcing, WaitingUtf8, Done }

// token_matcher: token sequences (lens[i] tokens each, one after the other
// in toks), and the tokens seen since the last match, as many as the longest
// sequence. Those stand for the Aho-Corasick automaton's state: the longest
// sequence that ends them is the longest that ends at the state.
struct Matcher { toks: i32[..256], lens: i64[..8], seen: i32[..64] }

// Adds a sequence (token_matcher::collect): neither an empty one nor one it
// has already. False when it has no room.
fn matcher_add(mt: Matcher&, seq: const i32[:]) -> bool {
    guard seq.len > 0 else { return true; }
    var at = 0;
    for n in mt.lens {
        if n == seq.len && mt.toks[at..at + n] == seq { return true; }
        at += n;
    }
    guard mt.lens.len < mt.lens.cap && mt.toks.len + seq.len <= mt.toks.cap && seq.len <= mt.seen.cap else { return false; }
    mt.toks.append(seq);
    mt.lens.push(seq.len);
    return true;
}

// token_matcher::advance: the index of the longest sequence that ends at
// token, or -1; a match starts the matching again.
fn matcher_advance(mt: Matcher&, token: i32) -> i64 {
    var longest = 0;
    for n in mt.lens { longest = max(longest, n); }
    guard longest > 0 else { return -1; }
    if mt.seen.len == longest { mt.seen.remove_at(0); }
    mt.seen.push(token);
    var found = -1;
    var found_len = 0;
    var at = 0;
    for n, i in mt.lens {
        if n > found_len && n <= mt.seen.len && mt.toks[at..at + n] == mt.seen[mt.seen.len - n..] {
            found = i;
            found_len = n;
        }
        at += n;
    }
    if found >= 0 { mt.seen.clear(); }
    return found;
}

// The sequence i.
fn matcher_seq(mt: Matcher&, i: i64) -> const i32[:] {
    var at = 0;
    for k in i { at += mt.lens[k]; }
    return mt.toks[at..at + mt.lens[i]];
}

struct Budget {
    on: bool = false,
    start: Matcher,
    end: Matcher,
    forced: i32[..1024],         // the message and the first end sequence
    budget: i64 = 0,             // the tokens a block may have
    remaining: i64 = 0,
    state: BudgetState = BudgetState.Idle,
    force_pos: i64 = 0,          // the next forced token
    end_match: i64 = -1,         // the end sequence that made it Done, or -1
}

// common_reasoning_budget_init: a budget over the start sequence, the end
// ones (end_lens[i] tokens each, in ends), the tokens forced past it, and the
// budget (negative: unlimited); then the generation prompt's tokens taken.
// False when a sequence has no room.
fn budget_init(ch: Chain&, start: const i32[:], ends: const i32[:], end_lens: const i64[:], forced: const i32[:], budget: i64, prefill: const i32[:]) -> bool {
    ch.rb = Budget { start: Matcher { .. }, end: Matcher { .. }, .. };
    guard matcher_add(ch.rb.start, start) else { return false; }
    var at = 0;
    for n in end_lens {
        guard matcher_add(ch.rb.end, ends[at..at + n]) else { return false; }
        at += n;
    }
    guard forced.len <= ch.rb.forced.cap else { return false; }
    ch.rb.forced.append(forced);
    ch.rb.budget = if budget < 0 { 2147483647 } else { budget };
    ch.rb.remaining = ch.rb.budget;
    ch.rb.on = true;
    for t in prefill { budget_accept(ch.rb, t); }
    return true;
}

fn budget_force(rb: Budget&) {
    rb.state = BudgetState.Forcing;
    rb.force_pos = 0;
}

// A block starts: the budget counts again (and forces at once when it is 0).
fn budget_start(rb: Budget&) {
    rb.state = BudgetState.Counting;
    rb.remaining = rb.budget;
    if rb.remaining <= 0 { budget_force(rb); }
}

// common_utf8_is_complete
fn utf8_is_complete(s: const u8[:]) -> bool {
    guard s.len > 0 else { return true; }
    for i in 1..min(4, s.len) + 1 {
        let c = s[s.len - i];
        if (c & 0xC0) != 0x80 {
            let expected = if c >= 0xF0 { 4 } else if c >= 0xE0 { 3 } else if c >= 0xC0 { 2 } else { 1 };
            return i >= expected;
        }
    }
    return false;
}

// common_reasoning_budget_accept
fn budget_accept(rb: Budget&, token: i32) {
    match rb.state {
        Idle => {
            if matcher_advance(rb.start, token) >= 0 { budget_start(rb); }
        },
        Counting, WaitingUtf8 => {
            let m = matcher_advance(rb.end, token);
            if m >= 0 {
                rb.state = BudgetState.Done;
                rb.end_match = m;
                return;
            }
            var pc: u8[>..] = [];
            vocab::token_to_piece(token, pc, 0, false);
            let complete = utf8_is_complete(pc);
            if rb.state == BudgetState.WaitingUtf8 {
                if complete {
                    budget_force(rb);
                    rb.end.seen.clear();
                }
            } else {
                rb.remaining--;
                if rb.remaining <= 0 {
                    if complete { budget_force(rb); } else { rb.state = BudgetState.WaitingUtf8; }
                    rb.end.seen.clear();
                }
            }
        },
        Forcing => {
            // the end sequence among the forced tokens, so that Done names it too
            let m = matcher_advance(rb.end, token);
            rb.force_pos++;
            // an end tag in the prompt already ("<think></think>") ends the forcing too
            if m >= 0 || rb.force_pos >= rb.forced.len {
                rb.state = BudgetState.Done;
                rb.end_match = m;
            }
        },
        Done => {
            // a new start tag: some models write several blocks, each with its own budget
            if matcher_advance(rb.start, token) >= 0 {
                budget_start(rb);
                rb.end.seen.clear();
                rb.end_match = -1;
            }
        },
    }
}

// common_reasoning_budget_apply: while forcing, every token but the forced one is -inf.
fn budget_apply(rb: Budget&, cands: Cand[:]) {
    guard rb.state == BudgetState.Forcing && rb.force_pos < rb.forced.len else { return; }
    let forced = rb.forced[rb.force_pos];
    for &c in cands { if c.id != forced { c.logit = NEG_INF; } }
}

// grammar_should_apply: a lazy grammar waits out a reasoning block.
fn grammar_should_apply(ch: Chain&) -> bool {
    guard ch.has_grammar else { return false; }
    guard ch.rb.on && ch.grammar_lazy else { return true; }
    return ch.rb.state == BudgetState.Idle || ch.rb.state == BudgetState.Done;
}

// Constrains the chain's tokens to a GBNF grammar, whose start symbol is
// root: false, and grammar::err, if it does not parse.
fn set_grammar(ch: Chain&, text: const u8[:], root: const u8[:]) -> bool {
    ch.has_grammar = grammar::init(text, root, true);
    return ch.has_grammar;
}

// DRY's sequence breakers, processed as llama.cpp's multimap: a token that
// starts one, and the tokens (dry_tails[start..start + len]) that must
// follow it for the breaker to be complete; sorted by token. There is one
// chain per program, so they live here.
struct DryHead { token: i32, start: i64, len: i64 }
var dry_heads: DryHead[>..] = [];
var dry_tails: i32[>..] = [];

// The DRY breakers' head tokens and tails (llama_sampler_init_dry's
// get_overlapping_token_sequences): every token whose text holds a breaker
// starts one with no tail; a token whose text ends with the start of a
// breaker starts one whose tail is the rest of the breaker, tokenized (at
// most 20 tokens).
fn dry_process_breakers(breakers: const u8[:]) {
    dry_heads.clear();
    dry_tails.clear();
    let n_vocab = vocab::n_tokens();
    // the text of each token, once
    var words: u8[>..] = [];
    var ends: i64[>..] = [];
    for t in n_vocab {
        vocab::detokenize([t as i32], false, true, words);
        ends.push(words.len);
    }
    var seen: u8[>..] = [];
    var heads: DryHead[>..] = [];
    var start = 0;
    var n_breakers = 0;
    for c, i in breakers {
        guard c == 0 else { continue; }
        let brk = breakers[start..min(i, start + 40)];
        start = i + 1;
        guard brk.len > 0 else { continue; }
        // each distinct breaker once, at most 128 of them
        var dup = false;
        each_split(seen, 0) { if it == brk { dup = true; } };
        guard !dup else { continue; }
        seen.append(brk);
        seen.push(0);
        n_breakers += 1;
        guard n_breakers <= 128 else { break; }
        // the tails, by how much of the breaker the token's end matched
        var tail_start: i64[41] = [-1; 41];
        var tail_len: i64[41] = [0; 41];
        var w0 = 0;
        for t in n_vocab {
            let word = words[w0..ends[t]];
            w0 = ends[t];
            if find(word, brk) >= 0 {
                heads.push(DryHead { token: t as i32, start: 0, len: 0 });
                continue;
            }
            for pos in word.len {
                guard word[pos] == brk[0] else { continue; }
                var m = 1;
                var ok = true;
                while m < brk.len && m + pos < word.len {
                    if word[pos + m] != brk[m] { ok = false; break; }
                    m += 1;
                }
                guard ok else { continue; }
                if tail_start[m] < 0 {
                    var ids: i32[>..] = [];
                    vocab::tokenize(brk[m..], false, false, ids);
                    tail_start[m] = dry_tails.len;
                    tail_len[m] = min(ids.len, 20);
                    dry_tails.append(ids[..tail_len[m]]);
                }
                // not twice the same tail for a token
                var have = false;
                for h in heads {
                    if h.token == t as i32 && h.len == tail_len[m] && dry_tails[h.start..h.start + h.len] == dry_tails[tail_start[m]..tail_start[m] + tail_len[m]] { have = true; break; }
                }
                if !have { heads.push(DryHead { token: t as i32, start: tail_start[m], len: tail_len[m] }); }
            }
        }
    }
    stable_sort(heads) { a, b => a.token < b.token };
    dry_heads.append(heads);
}

// The first entry of dry_heads for token, or dry_heads.len.
fn dry_first(token: i32) -> i64 { lower_bound(dry_heads) { it.token < token } }

fn count_of(ch: Chain&, id: i32) -> i32 {
    let i = lower_bound(ch.counts) { it.id < id };
    return if i < ch.counts.len && ch.counts[i].id == id { ch.counts[i].n } else { 0 };
}

fn count_add(ch: Chain&, id: i32, d: i32) {
    let i = lower_bound(ch.counts) { it.id < id };
    if i < ch.counts.len && ch.counts[i].id == id {
        ch.counts[i].n += d;
        if ch.counts[i].n == 0 {
            for k in i..ch.counts.len - 1 { ch.counts[k] = ch.counts[k + 1]; }
            ch.counts.pop();
        }
        return;
    }
    assert(d > 0);
    ch.counts.push(Count { id: id, n: 0 });
    var k = ch.counts.len - 1;
    while k > i { ch.counts[k] = ch.counts[k - 1]; k -= 1; }
    ch.counts[i] = Count { id: id, n: d };
}

fn new_sampler(kind: Kind) -> Sampler { Sampler { kind: kind, rng: Mt19937 { mt: [0; 624], index: 624 }, .. } }

fn seeded(kind: Kind, seed: u32) -> Sampler {
    var s = new_sampler(kind);
    s.seed = seed;
    mt_seed(s.rng, rng_seed(seed));
    return s;
}

// common_sampler_init, without grammars.
fn init(ch: Chain&, p: Params) {
    ch.samplers.clear();
    ch.grammar_lazy = false;
    ch.rb.on = false;
    ch.prev.clear();
    ch.counts.clear();
    // the logit biases: the user's, then the model's suppressed tokens (-inf)
    ch.biases.clear();
    ch.biases.append(p.logit_bias);
    if ch.biases.len > 0 || vocab::suppress_tokens.len > 0 { ch.samplers.push(new_sampler(Kind.LogitBias)); }
    ch.dry_last.clear();
    guard p.penalty_last_n <= 4096 else { abort("penalty_last_n above 4096: not supported"); }
    if p.mirostat == 1 || p.mirostat == 2 {
        // the temperature, then mirostat, which draws the token
        var t = new_sampler(Kind.TempExt);
        t.a = p.temp;
        ch.samplers.push(t);
        var m = seeded(if p.mirostat == 1 { Kind.Mirostat } else { Kind.MirostatV2 }, p.seed);
        m.a = p.mirostat_tau;
        m.b = p.mirostat_eta;
        m.mu = 2.0 * p.mirostat_tau;
        m.k = 100;
        m.n = vocab::n_tokens();
        ch.samplers.push(m);
        return;
    }
    guard p.mirostat == 0 else { abort("unknown mirostat version"); }
    // adaptive-p draws the token, as dist would: at the chain's end, in its place
    var use_adaptive_p = false;
    for kind in p.order {
        var s = new_sampler(kind);
        match kind {
            Dry => {
                // a DRY sampler that cannot penalize anything is left out
                let last_n = max(p.dry_penalty_last_n, 0);
                guard p.dry_multiplier != 0.0 && p.dry_base >= 1.0 && last_n != 0 else { continue; }
                guard last_n <= 4096 else { abort("dry_penalty_last_n above 4096: not supported"); }
                s.a = p.dry_multiplier; s.b = p.dry_base; s.k = p.dry_allowed_length; s.n = last_n;
                dry_process_breakers(p.dry_breakers);
            },
            Penalties => {
                s.k = if p.penalty_last_n < 0 { 0 } else { p.penalty_last_n };
                s.a = p.penalty_repeat; s.b = p.penalty_freq; s.c = p.penalty_present;
            },
            TopNSigma => { s.a = p.top_n_sigma; },
            TopK => { s.k = p.top_k; },
            Typical => { s.a = p.typ_p; s.min_keep = p.min_keep; },
            TopP => { s.a = p.top_p; s.min_keep = p.min_keep; },
            MinP => { s.a = p.min_p; s.min_keep = p.min_keep; },
            Xtc => {
                s = seeded(Kind.Xtc, p.seed);
                s.a = p.xtc_probability; s.b = p.xtc_threshold; s.min_keep = p.min_keep;
            },
            TempExt => { s.a = p.temp; s.b = p.dynatemp_range; s.c = p.dynatemp_exponent; },
            Infill => {},
            AdaptiveP => { use_adaptive_p = true; continue; },
            _ => { abort("a sampler that cannot be in the chain's order"); },
        }
        ch.samplers.push(s);
    }
    if use_adaptive_p {
        var s = seeded(Kind.AdaptiveP, p.seed);
        s.a = p.adaptive_target;
        s.b = min(max(p.adaptive_decay, 0.0), 0.99);
        adaptive_p_reset(s);
        ch.samplers.push(s);
        return;
    }
    // greedy when the chain ends in temp 0 or top-k 1 (and no probabilities are asked for)
    let greedy = p.n_probs == 0 && p.order.len > 0 && (match p.order[p.order.len - 1] {
        TempExt => p.temp == 0.0 && p.dynatemp_range == 0.0,
        TopK => p.top_k == 1,
        _ => false,
    });
    ch.samplers.push(if greedy { new_sampler(Kind.Greedy) } else { seeded(Kind.Dist, p.seed) });
}

fn penalties_disabled(s: Sampler&) -> bool { s.k == 0 || (s.a == 1.0 && s.b == 0.0 && s.c == 0.0) }

fn apply(ch: Chain&, c: Cand[>..]&, s: Sampler&, a: Cands&) {
    match s.kind {
        LogitBias => {
            // the candidates still at their token's index first, then a search for the rest,
            // each candidate taking the first of those that names it
            var to_search: Bias[>..] = [];
            fn one(lb: Bias) {
                if lb.token >= 0 && a.size > lb.token && c[a.start + lb.token].id == lb.token {
                    c[a.start + lb.token].logit += lb.bias;
                } else {
                    to_search.push(lb);
                }
            }
            for lb in ch.biases { one(lb); }
            for t in vocab::suppress_tokens { one(Bias { token: t, bias: NEG_INF }); }
            guard to_search.len > 0 else { return; }
            for &x in view(c, a) {
                for lb in to_search { if x.id == lb.token { x.logit += lb.bias; break; } }
            }
        },
        Penalties => {
            guard !penalties_disabled(s) else { return; }
            for &x in view(c, a) {
                let count = count_of(ch, x.id);
                guard count > 0 else { continue; }
                if x.logit <= 0.0 { x.logit *= s.a; } else { x.logit /= s.a; }
                x.logit -= count * s.b + (if count > 0 { 1.0 } else { 0.0 }) * s.c;
            }
            a.sorted = false;
        },
        TopNSigma => {
            guard s.a > 0.0 && a.size > 1 else { return; }
            let xs = view(c, a);
            var mx = xs[0].logit;
            var sum: f32 = 0.0;
            var valid = 0;
            for x in xs {
                if x.logit != NEG_INF { mx = max(mx, x.logit); sum += x.logit; valid += 1; }
            }
            let mean: f32 = if valid > 0 { sum / valid } else { 0.0 };
            var acc: f32 = 0.0;
            for x in xs {
                // pow(float, int) is a double, and float += double adds in double
                if x.logit != NEG_INF { acc = (acc + pow((x.logit - mean) as f64, 2.0)) as f32; }
            }
            let sd: f32 = if valid > 0 { sqrt(acc / valid) } else { 0.0 };
            for &x in xs { if x.logit < mx - s.a * sd { x.logit = NEG_INF; } }
        },
        TopK => {
            guard s.k > 0 else { return; }
            let k = min(s.k, a.size);
            if !a.sorted { top_k_desc(view(c, a), k); a.sorted = true; }
            a.size = k;
        },
        Typical => {
            guard s.a < 1.0 else { return; }
            softmax_impl(c, a, true);
            let xs = view(c, a);
            var entropy: f32 = 0.0;
            for x in xs { entropy += -x.p * logf(x.p); }
            var order: i64[>..] = [];
            var shifted: f32[>..] = [];
            for x, i in xs { order.push(i); shifted.push(abs(-logf(x.p) - entropy)); }
            stable_sort(order) { i, j => shifted[i] < shifted[j] };
            var cum_sum: f32 = 0.0;
            var last_idx = order.len;
            for idx, i in order {
                cum_sum += xs[idx].p;
                if cum_sum > s.a && (s.min_keep == 0 || i >= s.min_keep - 1) { last_idx = i + 1; break; }
            }
            var kept: Cand[>..] = [];
            for i in last_idx { kept.push(xs[order[i]]); }
            for x, i in kept { xs[i] = x; }
            a.size = kept.len;
            a.sorted = false;
        },
        TopP => {
            guard s.a < 1.0 else { return; }
            softmax_impl(c, a, false);
            // unsorted, over 1024: the 256 highest by buckets first, all of them if the
            // cut is past them (llama.cpp's adaptive top-k sorting)
            let xs = view(c, a);
            var buf: Cand[>..] = [];
            var use_buf = false;
            var k = a.size;
            if !a.sorted && a.size > 1024 {
                k = min(256, a.size);
                bucket_partial_sort(xs, k, buf);
                use_buf = true;
            } else if !a.sorted {
                top_k_desc(xs, a.size);
                a.sorted = true;
            }
            var cum_sum: f32 = 0.0;
            var last_idx = a.size;
            for i in a.size {
                cum_sum += if use_buf { buf[i].p } else { xs[i].p };
                if cum_sum >= s.a && i + 1 >= s.min_keep { last_idx = i + 1; break; }
                if use_buf && i == k - 1 {
                    k = a.size;
                    bucket_partial_sort(xs, k, buf);
                }
            }
            if use_buf {
                for i in last_idx { xs[i] = buf[i]; }
                a.sorted = true;
            }
            a.size = last_idx;
        },
        MinP => {
            guard s.a > 0.0 && a.size > 0 else { return; }
            var applied = false;
            if !a.sorted {
                let xs = view(c, a);
                var max_logit: f32 = -3.4028234663852886e38;
                for x in xs { max_logit = max(max_logit, x.logit); }
                let min_logit = max_logit + logf(s.a);
                var kept = 0;
                for x in xs { if x.logit >= min_logit { kept += 1; } }
                if kept > 0 && kept >= s.min_keep {
                    var n = 0;
                    for i in xs.len { if xs[i].logit >= min_logit { xs[n] = xs[i]; n += 1; } }
                    a.size = n;
                    applied = true;
                }
            }
            if !applied {
                if !a.sorted { top_k_desc(view(c, a), a.size); a.sorted = true; }
                let xs = view(c, a);
                let min_logit = xs[0].logit + logf(s.a);
                var i = 1;
                while i < xs.len {
                    if xs[i].logit < min_logit && i >= s.min_keep { break; }
                    i += 1;
                }
                a.size = i;
            }
        },
        Xtc => {
            guard s.a > 0.0 && s.b <= 0.5 && a.size >= 2 else { return; }
            let chance = uniform_f32(s.rng);
            guard chance <= s.a else { return; }
            softmax_impl(c, a, true);
            let xs = view(c, a);
            var pos_last = 0;
            for x, i in xs { if x.p >= s.b { pos_last = i; } else { break; } }
            if a.size - pos_last >= s.min_keep && pos_last > 0 {
                a.start += pos_last;
                a.size -= pos_last;
            }
        },
        TempExt => {
            let temp = s.a;
            let delta = s.b;
            if delta > 0.0 {
                let min_temp = max(0.0, temp - delta);
                let max_temp = temp + delta;
                guard a.size > 1 else { return; }
                let max_entropy = -logf(1.0 / a.size);
                softmax_impl(c, a, true);
                var entropy: f32 = 0.0;
                for x in view(c, a) { if x.p > 0.0 { entropy -= x.p * logf(x.p); } }
                let normalized = entropy / max_entropy;
                let dyn_temp: f32 = min_temp + (max_temp - min_temp) * pow(normalized, s.c);
                temp_impl(view(c, a), dyn_temp);
                let xs = view(c, a);
                let max_l: f64 = xs[0].logit;
                var cum: f64 = 0.0;
                for &x in xs { let p = exp(x.logit - max_l); x.p = p as f32; cum += p; }
                for &x in xs { x.p = (x.p / cum) as f32; }
            } else {
                temp_impl(view(c, a), temp);
            }
        },
        Dry => { dry_apply(ch, c, s, a); },
        Infill => { infill_apply(c, a); },
        AdaptiveP => {
            softmax_impl(c, a, false);
            // a negative target: a draw from the distribution as it is
            if s.a < 0.0 {
                a.selected = discrete(view(c, a), s.rng);
                return;
            }
            let xs = view(c, a);
            var orig: f32[>..] = [];
            for x in xs { orig.push(x.p); }
            // the target for this step, from the moving average of the tokens drawn
            let target = min(max(s.a, 0.0), 1.0);
            let adapted: f32 = min(max(if s.c == 0.0 { target } else { 2.0 * target - (s.mu / s.c) }, 0.0), 1.0);
            // quadratic near the target, linear in the tails (what is -inf stays so)
            for &x in xs {
                guard x.logit != NEG_INF else { continue; }
                let dist = abs((x.p - adapted) * ADAPTIVE_INV_WIDTH);
                x.logit = ADAPTIVE_PEAK - ADAPTIVE_SHARPNESS * dist * dist / (1.0 + dist);
            }
            softmax_impl(c, a, false);
            let idx = discrete(view(c, a), s.rng);
            a.selected = idx;
            s.k = view(c, a)[idx].id;
            s.pf = orig[idx];
        },
        Mirostat => {
            softmax_impl(c, a, true);
            // the exponent of the Zipf law the top m tokens follow
            let xs = view(c, a);
            var sum_ti_bi: f32 = 0.0;
            var sum_ti_sq: f32 = 0.0;
            var i = 0;
            while i < s.k - 1 && i < a.size - 1 {
                let t_i = logf(((i + 2) as f32) / (i + 1));
                let b_i = logf(xs[i].p / xs[i + 1].p);
                sum_ti_bi += t_i * b_i;
                sum_ti_sq += t_i * t_i;
                i += 1;
            }
            let s_hat = sum_ti_bi / sum_ti_sq;
            // k from s_hat and the target surprise
            let epsilon_hat = s_hat - 1.0;
            let n_vocab: f32 = s.n;
            let two: f32 = 2.0;
            let kf: f32 = pow((epsilon_hat * pow(two, s.mu)) / (1.0 - pow(n_vocab, -epsilon_hat)), 1.0 / s_hat);
            // int(k), as x86 converts: what is out of range becomes INT_MIN
            let ki: i64 = if kf != kf || kf >= 2147483648.0 || kf < -2147483648.0 { -2147483648 } else { kf as! i32 };
            let kk = min(max(ki, 1), a.size);
            if !a.sorted { top_k_desc(view(c, a), kk); a.sorted = true; }
            a.size = kk;
            softmax_impl(c, a, true);
            mirostat_draw(c, s, a);
        },
        MirostatV2 => {
            softmax_impl(c, a, true);
            // the tokens whose surprise is above mu go
            let xs = view(c, a);
            var n = 0;
            while n < xs.len && !(-log2(xs[n].p) > s.mu) { n += 1; }
            a.size = max(n, 1);
            softmax_impl(c, a, true);
            mirostat_draw(c, s, a);
        },
        Greedy => {
            let xs = view(c, a);
            a.selected = 0;
            for i in 1..xs.len { if xs[i].logit > xs[a.selected].logit { a.selected = i; } }
        },
        _ => {     // Kind.Dist
            if a.size == 0 { a.selected = -1; return; }
            a.selected = 0;
            let xs = view(c, a);
            if a.size == 1 {
                uniform_f64(s.rng);       // keep the RNG aligned with backend sampling
                xs[0].p = 1.0;
                return;
            }
            var max_l = xs[0].logit;
            if !a.sorted { for x in xs { max_l = max(max_l, x.logit); } }
            var sum_cum: f64 = 0.0;
            for &x in xs {
                let p = expf(x.logit - max_l);
                x.p = p;
                sum_cum += p;
            }
            let rnd = uniform_f64(s.rng);
            var sum_run: f64 = 0.0;
            let sum_tgt = sum_cum * rnd;
            var found = false;
            for &x, i in xs {
                if !found {
                    sum_run += x.p;
                    if sum_run >= sum_tgt { a.selected = i; found = true; }
                }
                x.p = (x.p / sum_cum) as f32;
            }
            if !found { a.selected = a.size - 1; }
        },
    }
}

// adaptive-p's transform (llama_sampler_adaptive_p_apply)
let ADAPTIVE_PEAK: f32 = 5.0;
let ADAPTIVE_SHARPNESS: f32 = 10.0;
let ADAPTIVE_INV_WIDTH: f32 = 1.0 / (0.3 as f32);

// llama_sampler_adaptive_p_reset: the moving average back to its start, the RNG seeded again
fn adaptive_p_reset(s: Sampler&) {
    s.mu = s.a / (1.0 - s.b);
    s.c = 1.0 / (1.0 - s.b);
    s.k = vocab::TOKEN_NULL;
    mt_seed(s.rng, rng_seed(s.seed));
}

// llama_sampler_infill_apply: for fill-in-the-middle, the end of the text when its tokens
// together are not three times as likely as the end-of-generation ones; else the tokens that
// begin like a likelier one merged into it, and those below a threshold left out, twice.
fn infill_apply(c: Cand[>..]&, a: Cands&) {
    softmax_impl(c, a, true);
    var xs = view(c, a);
    var p_txt: f32 = 0.0;
    var p_eog: f32 = 0.0;
    for x in xs { if vocab::is_eog(x.id) { p_eog += x.p; } else { p_txt += x.p; } }
    let n_f: f32 = a.size;
    if 3.0 * p_eog * n_f > p_txt {
        // the end-of-generation tokens alone
        var n = 0;
        var p_sum: f32 = 0.0;
        for i in xs.len {
            guard vocab::is_eog(xs[i].id) else { continue; }
            p_sum += xs[i].p;
            xs[n] = xs[i];
            n++;
        }
        a.size = n;
        for &x in view(c, a) { x.p /= p_sum; }
        return;
    }
    // a token whose text begins another's: the likelier of the two takes the other's probability
    var p0: u8[>..] = [];
    var p1: u8[>..] = [];
    for i0 in xs.len {
        for i1 in xs.len {
            if xs[i0].logit == NEG_INF { break; }
            guard i0 != i1 && xs[i1].logit != NEG_INF else { continue; }
            p0.clear();
            p1.clear();
            vocab::token_to_piece(xs[i0].id, p0, 0, false);
            vocab::token_to_piece(xs[i1].id, p1, 0, false);
            guard p0.len > 0 && p0.len <= p1.len && p1[..p0.len] == p0[..] else { continue; }
            var dst = i0;
            var src = i1;
            if xs[i1].p > xs[i0].p {
                dst = i1;
                src = i0;
            }
            xs[dst].p += xs[src].p;
            xs[src].logit = NEG_INF;
            xs[src].p = 0.0;
        }
    }
    // those below 0.2 out, the end-of-generation ones kept
    var n_non_eog = 0;
    var n = 0;
    var p_sum: f32 = 0.0;
    let thold: f32 = 0.2;
    for i in xs.len {
        let eog = vocab::is_eog(xs[i].id);
        guard !(xs[i].p < thold && !eog) else { continue; }
        if !eog { n_non_eog++; }
        p_sum += xs[i].p;
        xs[n] = xs[i];
        n++;
    }
    a.size = n;
    // nothing but the end of the text: a single end-of-turn token (or end of sequence)
    if n_non_eog == 0 {
        a.size = 1;
        var id = vocab::special_eot_id;
        if id == vocab::TOKEN_NULL { id = vocab::special_eos_id; }
        c[a.start].id = id;
        c[a.start].logit = 1.0;
        return;
    }
    xs = view(c, a);
    for &x in xs { x.p /= p_sum; }
    // then those below 1 / (n_non_eog + 1) out
    // 1.0 / (n_non_eog + 1) in double, as C++ divides it, kept in a float
    let one: f64 = 1.0;
    let thold2: f32 = (one / (n_non_eog + 1)) as f32;
    n = 0;
    p_sum = 0.0;
    for i in xs.len {
        let eog = vocab::is_eog(xs[i].id);
        guard !(xs[i].p < thold2 && !eog) else { continue; }
        p_sum += xs[i].p;
        xs[n] = xs[i];
        n++;
    }
    a.size = n;
    for &x in view(c, a) { x.p /= p_sum; }
}

// Mirostat's draw (llama_sample_dist: std::discrete_distribution over the
// probabilities), and its update of mu from the surprise of the token drawn.
fn mirostat_draw(c: Cand[>..]&, s: Sampler&, a: Cands&) {
    let xs = view(c, a);
    a.selected = discrete(xs, s.rng);
    let observed: f32 = -log2(xs[a.selected].p);
    let e = observed - s.a;
    s.mu = s.mu - s.b * e;
}

// std::discrete_distribution<int>(p...)(rng), as libstdc++ has it: the
// weights normalized in double, and the first cumulative sum not below a
// uniform draw (the last one being 1); with fewer than two weights, 0 and
// no draw.
fn discrete(xs: const Cand[:], rng: Mt19937&) -> i64 {
    guard xs.len >= 2 else { return 0; }
    var sum: f64 = 0.0;
    for x in xs { sum += x.p; }
    let u = uniform_f64(rng);
    var cum: f64 = 0.0;
    for x, i in xs {
        cum += x.p / sum;
        let cp = if i == xs.len - 1 { 1.0 } else { cum };
        if cp >= u { return i; }
    }
    return xs.len - 1;
}

// DRY ("don't repeat yourself"): a token that would extend a sequence
// repeated from earlier in the window, by more than dry_allowed_length
// tokens, is penalized by multiplier * base^(extra length); the sequence
// breakers end what counts as one sequence. llama_sampler_dry_apply.
fn dry_apply(ch: Chain&, c: Cand[>..]&, s: Sampler&, a: Cands&) {
    let n_last = ch.dry_last.len;
    let last_n_repeat = min(n_last, s.n);
    guard last_n_repeat > s.k else { return; }
    // the i-th token from the end
    fn rat(i: i64) -> i32 { ch.dry_last[n_last - 1 - i] }

    // 1: the last breaker limits how long a repeat can be
    var rep_limit = last_n_repeat;
    for i in last_n_repeat {
        let token = rat(i);
        var h = dry_first(token);
        guard h < dry_heads.len && dry_heads[h].token == token else { continue; }
        var longest = -1;
        while h < dry_heads.len && dry_heads[h].token == token {
            let e = dry_heads[h];
            h += 1;
            guard e.len > longest && e.len <= i else { continue; }
            var ok = true;
            for off in e.len {
                if dry_tails[e.start + off] != rat(i - off - 1) { ok = false; break; }
            }
            if ok { longest = e.len; }
        }
        if longest >= 0 {
            rep_limit = i - longest;
            break;
        }
    }
    guard rep_limit >= s.k else { return; }

    // 2: for each position, how long a suffix of the window repeats there
    // (the Z-algorithm, backwards)
    var repeat_count: i64[>..] = [];
    for i in last_n_repeat { repeat_count.push(0); }
    let last = last_n_repeat - 1;
    var rt = 0;
    var lt = 0;
    for k in 1..last_n_repeat {
        if k > rt {
            var n = 0;
            while n + k < last_n_repeat && rat(n) == rat(n + k) { n += 1; }
            repeat_count[last - k] = min(n, rep_limit);
            if n > 0 { lt = k; rt = k + n - 1; }
        } else {
            let p = k - lt;
            let right_part_len = rt - k + 1;
            if repeat_count[last - p] < right_part_len {
                repeat_count[last - k] = min(repeat_count[last - p], rep_limit);
            } else {
                var i = rt + 1;
                while i < last_n_repeat && rat(i) == rat(i - k) { i += 1; }
                repeat_count[last - k] = min(i - k, rep_limit);
                lt = k;
                rt = i - 1;
            }
        }
    }

    // 3: the longest repeat each next token would extend
    var max_repeat: Count[>..] = [];       // by token
    for i in last_n_repeat - 1 {
        let len = repeat_count[i];
        guard len >= s.k else { continue; }
        let token = rat(last_n_repeat - 2 - i);
        let j = lower_bound(max_repeat) { it.id < token };
        if j < max_repeat.len && max_repeat[j].id == token {
            if max_repeat[j].n < len { max_repeat[j].n = len as i32; }
        } else {
            max_repeat.push(Count { id: token, n: len as i32 });
            var q = max_repeat.len - 1;
            while q > j { max_repeat[q] = max_repeat[q - 1]; q -= 1; }
            max_repeat[j] = Count { id: token, n: len as i32 };
        }
    }

    // 4: the penalties, the exponent clamped so that base^exp stays a float
    let float_max_log: f32 = 88.7228391;
    var max_exponent = 0;
    if s.b > 1.000001 { max_exponent = (float_max_log / logf(s.b)) as! i32; }
    for &x in view(c, a) {
        let j = lower_bound(max_repeat) { it.id < x.id };
        guard j < max_repeat.len && max_repeat[j].id == x.id else { continue; }
        // a token that is a whole breaker is not penalized
        var h = dry_first(x.id);
        var single = false;
        while h < dry_heads.len && dry_heads[h].token == x.id {
            if dry_heads[h].len == 0 { single = true; break; }
            h += 1;
        }
        guard !single else { continue; }
        var repeat_exp: i64 = max_repeat[j].n - s.k;
        if max_exponent > 0 && repeat_exp > max_exponent { repeat_exp = max_exponent; }
        // std::pow(float, int) is a double
        let penalty = (s.a * pow(s.b as f64, repeat_exp)) as f32;
        x.logit -= penalty;
    }
    a.sorted = false;
}

// llama_sampler_reset of the chain: the penalties and DRY forget what they
// saw, and the samplers that draw start their generators again from their
// seeds (a new random one for the default seed).
fn reset(ch: Chain&) {
    ch.prev.clear();
    ch.counts.clear();
    ch.dry_last.clear();
    for &s in ch.samplers {
        if s.kind == Kind.Dist || s.kind == Kind.Xtc || s.kind == Kind.Mirostat || s.kind == Kind.MirostatV2 {
            mt_seed(s.rng, rng_seed(s.seed));
        }
        if s.kind == Kind.Mirostat || s.kind == Kind.MirostatV2 { s.mu = 2.0 * s.a; }
        if s.kind == Kind.AdaptiveP { adaptive_p_reset(s); }
    }
}

// The windows of the penalties and DRY: their accept.
fn accept(ch: Chain&, token: i32) {
    for &s in ch.samplers {
        // adaptive-p: the probability the token it drew had, into its moving average
        if s.kind == Kind.AdaptiveP {
            if s.k == token {
                s.mu = s.pf + s.b * s.mu;
                s.c = 1.0 + s.b * s.c;
            }
            s.k = vocab::TOKEN_NULL;
            continue;
        }
        if s.kind == Kind.Dry {
            if ch.dry_last.len >= s.n {
                for i in 0..ch.dry_last.len - 1 { ch.dry_last[i] = ch.dry_last[i + 1]; }
                ch.dry_last.pop();
            }
            ch.dry_last.push(token);
            continue;
        }
        guard s.kind == Kind.Penalties && s.k > 0 else { continue; }

        count_add(ch, token, 1);
        if ch.prev.len >= s.k {
            let old = ch.prev[0];
            for i in 0..ch.prev.len - 1 { ch.prev[i] = ch.prev[i + 1]; }
            ch.prev.pop();
            count_add(ch, old, -1);
        }
        ch.prev.push(token);
    }
}

// The chain run over all the logits: the token it selects.
fn run_chain(ch: Chain&, cands: Cand[>..]&, logits: const f32[:], with_grammar: bool) -> i32 {
    cands.clear();
    for l, i in logits { cands.push(Cand { id: i as i32, logit: l, p: 0.0 }); }
    // the reasoning budget first
    if ch.rb.on { budget_apply(ch.rb, cands[..]); }
    if with_grammar {
        // the grammar first: what it cannot take is -inf
        var ids: i32[>..] = [];
        for c in cands { ids.push(c.id); }
        var rejected: bool[>..] = [];
        grammar::reject_tokens(ids, rejected);
        for r, i in rejected { if r { cands[i].logit = NEG_INF; } }
    }
    var a = Cands { start: 0, size: cands.len, selected: -1, sorted: false };
    for &s in ch.samplers { apply(ch, cands, s, a); }
    assert(a.selected >= 0 && a.selected < a.size);
    last = a;
    return cands[a.start + a.selected].id;
}

// The candidates the chain left, in cands, after the last token sampled (the sampler's cur_p).
var last = Cands { start: 0, size: 0, selected: -1, sorted: false };

// common_sampler_get_candidates(do_sort): those candidates, by probability,
// highest first. (llama.cpp's std::sort can order equal probabilities
// another way; here they stay in the chain's order.)
fn candidates(cands: Cand[>..]&) -> Cand[:] {
    let xs = view(cands, last);
    if !last.sorted {
        stable_sort(xs) { a, b => a.p > b.p };
        last.sorted = true;
    }
    return xs;
}

// common_sampler_sample and common_sampler_accept: a token from the logits,
// then accepted. With a grammar, the chain's token is checked against it,
// and if the grammar cannot take it, the chain runs again on what the
// grammar allows (rejection sampling). cands is scratch for the candidates.
// With forced, a token sampled before for this place, that one is accepted.
fn sample(ch: Chain&, cands: Cand[>..]&, logits: const f32[:], forced: i32 = -1) -> i32 {
    // whether the grammar applies, before the budget takes the token
    let with_grammar = grammar_should_apply(ch);
    var token = run_chain(ch, cands, logits, false);
    if with_grammar {
        var rejected: bool[>..] = [];
        grammar::reject_tokens([token], rejected);
        if rejected[0] { token = run_chain(ch, cands, logits, true); }
    }
    if forced >= 0 { token = forced; }
    if ch.rb.on {
        budget_accept(ch.rb, token);
        // a block ended: the grammar takes its end sequence, which may hold the trigger
        if ch.has_grammar && !with_grammar && ch.rb.state == BudgetState.Done && ch.rb.end_match >= 0 {
            for t in matcher_seq(ch.rb.end, ch.rb.end_match) {
                grammar::accept_impl(t);
                // refused (soft_fail): the exception leaves the chain as it was
                if grammar::refused { return token; }
            }
        }
    }
    if with_grammar {
        grammar::accept_impl(token);
        if grammar::refused { return token; }
    }
    accept(ch, token);
    return token;
}

