// llama.cpp's speculative decoding, what drafts the tokens: the n-gram
// types, which look for what followed the last tokens earlier in the
// history (--spec-type ngram-simple, ngram-map-k, ngram-map-k4v, ngram-mod,
// ngram-cache), and draft-simple, a small model of the same vocabulary
// (-md), which tools/server.goose runs in a worker thread (ADR 0020). The
// program decodes a draft with the token before it in one batch, and keeps
// what the model would have sampled.
// Not ported: the types with a draft head (draft-mtp, draft-eagle3,
// draft-dflash and its kin), the statistics (only logged at -lv 4),
// --spec-synth-*.
// port-of: common/speculative.cpp (ngram-*, draft-simple's parameters), common/ngram-map.cpp, common/ngram-mod.cpp
import std;
import os;
import .ngram_cache;
import .number;

namespace speculative;

enum Type {
    None, DraftSimple, DraftEagle3, DraftMtp, DraftDflash, DraftDspark, DraftDflash2, DraftLilicorr,
    NgramSimple, NgramMapK, NgramMapK4v, NgramMod, NgramCache,
}

let TYPES = [
    Type.None, Type.DraftSimple, Type.DraftEagle3, Type.DraftMtp, Type.DraftDflash, Type.DraftDspark,
    Type.DraftDflash2, Type.DraftLilicorr, Type.NgramSimple, Type.NgramMapK, Type.NgramMapK4v, Type.NgramMod,
    Type.NgramCache,
];

// the type's number in enum common_speculative_type
fn type_number(t: Type) -> i64 {
    for x, i in TYPES { if x == t { return i; } }
    return -1;
}

// common_speculative_type_to_str
fn type_to_str(t: Type) -> const u8[:] {
    return match t {
        None => "none", DraftSimple => "draft-simple", DraftEagle3 => "draft-eagle3", DraftMtp => "draft-mtp",
        DraftDflash => "draft-dflash", DraftDspark => "draft-dspark", DraftDflash2 => "draft-dflash2",
        DraftLilicorr => "draft-lilicorr", NgramSimple => "ngram-simple", NgramMapK => "ngram-map-k",
        NgramMapK4v => "ngram-map-k4v", NgramMod => "ngram-mod", NgramCache => "ngram-cache",
    };
}

// common_speculative_type_from_name; false if unknown.
fn type_from_name(name: const u8[:]) -> Type, bool {
    for t in TYPES { if type_to_str(t) == name { return t, true; } }
    return Type.None, false;
}

fn is_ported(t: Type) -> bool {
    return match t { NgramSimple, NgramMapK, NgramMapK4v, NgramMod, NgramCache, DraftSimple => true, _ => false };
}

// An n-gram of n tokens looked up, and the m after it drafted.
struct MapParams { n: i64 = 12, m: i64 = 48, min_hits: i64 = 1 }

root struct Params {
    types: Type[>..] = [Type.None],
    mod_match: i64 = 24,
    mod_max: i64 = 64,
    mod_min: i64 = 48,
    simple: MapParams = MapParams { .. },
    map_k: MapParams = MapParams { .. },
    map_k4v: MapParams = MapParams { .. },
    draft_n_max: i64 = 3,           // draft-simple: the longest and shortest draft,
    draft_n_min: i64 = 0,
    draft_p_min: f32 = 0.0,         // and the least probability of its tokens
    draft_ngl: i64 = -1,            // its model's layers on the GPU, threads and ubatch (0: the main model's)
    draft_threads: i64 = -1,
    draft_threads_batch: i64 = -1,    // -tbd: the main context's batch threads when not given
    draft_n_ubatch: i64 = 0,
    lookup_static: u8[>..] = [],    // the files of ngram-cache
    lookup_dynamic: u8[>..] = [],
    draft_model: u8[>..] = [],      // -md
}

// common_speculative_type_name_str
fn types_str(types: const Type[:], out: u8[>..]&) {
    for t, i in types {
        if i > 0 { out.push(','); }
        out.append(type_to_str(t));
    }
}

// The drafters at work, first the one tried first; and for each sequence
// the one its last draft is from.
var impls: Type[..5] = [];
var last_impl: i64[>..] = [];

// whether inp has at j the n-gram of its last n - 1 tokens and sampled
fn same_ngram(inp: const i32[:], j: i64, n: i64, sampled: i32) -> bool {
    return j + n <= inp.len && inp[j + n - 1] == sampled && inp[j..j + n - 1] == inp[inp.len - n + 1..];
}

//
// ngram-simple: the last time the n-gram was seen
//

var simple = MapParams { .. };

fn simple_draft(inp: const i32[:], sampled: i32, out: i32[>..]&) {
    let n = simple.n;
    guard inp.len > n + simple.m + 1 else { return; }
    var j = inp.len - n - 1;
    while j > 0 && !same_ngram(inp, j, n, sampled) { j--; }
    guard j > 0 else { return; }
    let len = min(simple.m, inp.len - (j + n));
    if len >= n { out.append(inp[j + n..j + n + len]); }
}

//
// ngram-map-k and ngram-map-k4v: the n-grams seen, found by their hash; how
// many tokens after each were accepted, and for k4v up to 4 different
// continuations, drafted when one is twice as frequent as the others
//

let MAX_VALUES = 4;
let HASH_SIZE = 262144;
let MAX_COUNT = 16380;

struct Value { idx: i64 = 0, num: i64 = 0, n_accepted: i64 = -1 }
struct Key { map: i64, id: i64, idx: i64, stat_idx: i64, num: i64, values: Value[4] }
struct Map {
    p: MapParams,
    key_only: bool,
    size_last_begin: i64 = 0,       // the history's size at the last begin
    last_key: i64 = -1,             // the last draft's key (its id) and value
    last_value: i64 = 0,
    idx_last_check: i64 = 0,
    hash_last_idx: i64 = 0,         // the last n-gram added to the hashes
}
var maps: Map[>..] = [];            // each sequence's for map-k, then for map-k4v
var keys: Key[>..] = [];            // of all the maps
var n_keys = 0;                     // made so far
var hashes: u32[>..] = [];          // HASH_SIZE for each map: where an n-gram with that hash is, 0 none

fn first_map(kind: Type) -> i64 {
    return if kind == Type.NgramMapK || maps[0].key_only == false { 0 } else { last_impl.len };
}

let LCG: u32 = 2654435761;

fn map_hash(ts: const i32[:]) -> u32 {
    var h: u32 = 0;
    for t in ts { h = h * LCG + t as! u32; }
    return h;
}

// common_ngram_map_begin: a history of size tokens; what is known past the
// part it shares with the last one is forgotten.
fn map_begin(mi: i64, size: i64) {
    let mp = maps[mi];
    var cut = mp.size_last_begin;
    if cut > size { cut = max(0, size - mp.p.n - mp.p.m); }
    if size < mp.idx_last_check {
        for &h in hashes[mi * HASH_SIZE..(mi + 1) * HASH_SIZE] { if h >= cut { h = 0; } }
        maps[mi].hash_last_idx = max(0, cut - 1);
        var kept = 0;
        for i in keys.len {
            var key = copy(keys[i]);
            if key.map == mi {
                if key.idx >= cut { continue; }
                if !mp.key_only {
                    // the values left, moved together
                    var j = MAX_VALUES - 1;
                    while j >= 0 {
                        if key.values[j].idx != 0 && key.values[j].idx >= cut {
                            for k in j..MAX_VALUES - 1 { key.values[k] = key.values[k + 1]; }
                            key.values[MAX_VALUES - 1].idx = 0;
                            key.values[MAX_VALUES - 1].num = 0;
                        }
                        j--;
                    }
                    if key.values[0].idx == 0 { continue; }
                }
            }
            keys[kept] = key;
            kept++;
        }
        keys.pop_n(keys.len - kept);
    }
    maps[mi].idx_last_check = size;
    maps[mi].size_last_begin = size;
}

// common_ngram_map_draft
fn map_draft(mi: i64, inp: const i32[:], sampled: i32, out: i32[>..]&) {
    maps[mi].last_key = -1;
    let mp = maps[mi];
    let n = mp.p.n;
    let m = mp.p.m;
    guard inp.len >= 2 * n + m else { return; }
    assert(mp.idx_last_check <= inp.len);
    maps[mi].idx_last_check = inp.len;

    // the n-gram earlier in the history: by its hash, else in what has none
    // yet, before the last begin and then after it
    let hs = hashes[mi * HASH_SIZE..(mi + 1) * HASH_SIZE];
    let last = inp.len - n - m - 1;
    let last_begin = mp.size_last_begin - n - m - 1;
    var at = 0;
    let h = map_hash(inp[inp.len - n + 1..]) * LCG + sampled as! u32;
    let known = hs[h % HASH_SIZE] as i64;
    if known != 0 && known < last && same_ngram(inp, known, n, sampled) { at = known; }
    fn search(from: i64, down_to: i64) {
        var j = from;
        while at == 0 && j > down_to {
            if same_ngram(inp, j, n, sampled) { at = j; }
            j--;
        }
    }
    let after_begin = max(mp.size_last_begin, mp.hash_last_idx);
    search(last_begin, mp.hash_last_idx);
    search(last, after_begin);

    // the hashes of the n-grams since the last draft, in the same order
    fn add_hashes(from: i64, down_to: i64) {
        var j = from;
        while j > down_to {
            let b = map_hash(inp[j..j + n]) % HASH_SIZE;
            if hs[b] == 0 { hs[b] = j as u32; }
            j--;
        }
    }
    add_hashes(last_begin, mp.hash_last_idx);
    add_hashes(last, after_begin);
    maps[mi].hash_last_idx = max(last, mp.hash_last_idx);
    guard at != 0 else { return; }

    // its key (llama.cpp may read past the history for one near its end; here it is another n-gram)
    var ki = -1;
    for key, i in keys {
        if key.map == mi && same_ngram(inp, key.idx, n, sampled) { ki = i; break; }
    }
    if ki < 0 {
        ki = keys.len;
        keys.push(Key { map: mi, id: n_keys, idx: at, stat_idx: 0, num: 0, values: [Value { n_accepted: m, .. }; 4] });
        n_keys++;
    }
    let key = &keys[ki];
    key.num = min(key.num + 1, MAX_COUNT);

    var v = 0;
    if !mp.key_only {
        guard key.num >= mp.p.min_hits else { return; }
        // what followed it each time, up to this one
        for i in key.stat_idx..at + 1 {
            guard same_ngram(inp, i, n, sampled) else { continue; }
            for &val in key.values {
                if val.idx == 0 {
                    val.idx = i + n;
                    val.num = 0;
                    val.n_accepted = m;
                } else if inp[i + n..i + n + m] != inp[val.idx..val.idx + m] { continue; }
                val.num = min(val.num + 1, MAX_COUNT);
                break;
            }
        }
        key.stat_idx = at;
        var most = 0;
        var sum = 0;
        for val, i in key.values {
            if val.num > most { most = val.num; v = i; }
            sum += val.num;
        }
        let others = sum - key.values[v].num;
        if others > 0 && most < 2 * others { return; }
    }
    out.append(inp[at + n..at + n + min(m, key.values[v].n_accepted)]);
    maps[mi].last_key = key.id;
    maps[mi].last_value = v;
}

// common_ngram_map_accept: the next draft of this continuation is as long as what was accepted.
fn map_accept(mi: i64, n_accepted: i64) {
    guard maps[mi].last_key >= 0 else { return; }
    for &key in keys { if key.id == maps[mi].last_key { key.values[maps[mi].last_value].n_accepted = n_accepted; } }
}

//
// ngram-mod: the token after each n-gram, in a table by the n-gram's hash
// alone that all the sequences share
//

let MOD_SIZE = 4 * 1024 * 1024;
let MOD_EMPTY: i32 = -1;

struct ModSeq { i_last: i64 = 0, n_draft_last: i64 = 0, n_low: i64 = 0 }

var mod_n = 0;
var mod_max = 0;
var mod_min = 0;
var mod_table: i32[>..] = [];
var mod_used = 0;
var mod_seqs: ModSeq[>..] = [];

fn mod_idx(ts: const i32[:]) -> i64 {
    var h: u64 = 0;
    for t in ts { h = h * 6364136223846793005 + t as! u64; }
    return (h % MOD_SIZE) as i64;
}

fn mod_reset() {
    mod_table.clear();
    mod_table.resize(MOD_SIZE, MOD_EMPTY);
    mod_used = 0;
}

// The n-grams of inp from from on.
fn mod_add(inp: const i32[:], from: i64) {
    for i in from..inp.len - mod_n {
        let at = mod_idx(inp[i..i + mod_n]);
        if mod_table[at] == MOD_EMPTY { mod_used++; }
        mod_table[at] = inp[i + mod_n];
    }
}

fn mod_begin(s: i64, inp: const i32[:]) {
    mod_seqs[s].i_last = 0;
    mod_seqs[s].n_draft_last = 0;
    guard inp.len >= mod_n else { return; }
    mod_add(inp, 0);
    mod_seqs[s].i_last = inp.len - mod_n;
    let f = mod_used as f64 / MOD_SIZE;
    if f > 0.25 {
        var line: u8[>..] = "spec        begin: ngram_mod occupancy ";
        number::fmt_f(line, 0, 2, f);
        line.append(" exceeds threshold (0.25) - resetting\n");
        write_stderr(line);
        mod_reset();
    }
}

fn mod_draft(s: i64, inp: const i32[:], sampled: i32, out: i32[>..]&) {
    mod_seqs[s].n_draft_last = 0;
    guard inp.len >= mod_n else { return; }
    if mod_seqs[s].i_last + 32 < inp.len {
        mod_add(inp, mod_seqs[s].i_last);
        mod_seqs[s].i_last = inp.len - mod_n;
    }
    var hist: i32[>..] = [];
    hist.append(inp[inp.len - mod_n + 1..]);
    hist.push(sampled);
    for i in mod_max {
        let t = mod_table[mod_idx(hist[i..])];
        if t == MOD_EMPTY {
            if i < mod_min { return; }
            break;
        }
        hist.push(t);
    }
    out.append(hist[mod_n..]);
    mod_seqs[s].n_draft_last = out.len;
}

fn mod_accept(s: i64, n_accepted: i64) {
    guard mod_seqs[s].n_draft_last > 0 else { return; }
    if n_accepted as f64 / mod_seqs[s].n_draft_last >= 0.25 { mod_seqs[s].n_low = 0; return; }
    mod_seqs[s].n_low++;
    if mod_seqs[s].n_low >= 5 {
        mod_reset();
        mod_seqs[s].n_low = 0;
        mod_seqs[s].i_last = 0;
    }
}

//
// ngram-cache: how often each token followed the last ones (ngram_cache.goose)
//

let CACHE_DRAFT = 8;

struct CacheSeq { context: i64, size: i64 = 0 }

var cache_seqs: CacheSeq[>..] = [];
var cache_dynamic = 0;
var cache_static = 0;
var cache_path: u8[>..] = [];       // the dynamic cache's file, which finish() saves

fn cache_init(p: Params&, n_seq: i64) {
    for _ in n_seq { cache_seqs.push(CacheSeq { context: ngram_cache::create(), .. }); }
    cache_dynamic = ngram_cache::create();
    cache_static = ngram_cache::create();
    cache_path.clear();
    cache_path.append(p.lookup_dynamic);
    if p.lookup_static.len > 0 && !ngram_cache::load(cache_static, p.lookup_static) {
        write_stderr(str("spec common_specu: failed to open static lookup cache: ", p.lookup_static, "\n"));
        abort("Couldn't read static lookup cache");
    }
    if p.lookup_dynamic.len > 0 && !ngram_cache::load(cache_dynamic, p.lookup_dynamic) {
        if file_exists(p.lookup_dynamic) {
            write_stderr(str("spec common_specu: failed to open dynamic lookup cache: ", p.lookup_dynamic, "\n"));
            abort("Couldn't read dynamic lookup cache");
        }
        write_stderr(str("spec common_specu: dynamic lookup cache file does not exist: ", p.lookup_dynamic, ", starting with empty cache\n"));
    }
}

fn cache_draft(s: i64, inp: const i32[:], sampled: i32, out: i32[>..]&) {
    var hist: i32[>..] = [];
    hist.append(inp);
    hist.push(sampled);
    let n = hist.len;
    if cache_seqs[s].size < n {
        ngram_cache::update(cache_seqs[s].context, hist, n - cache_seqs[s].size);
        cache_seqs[s].size = n;
    }
    ngram_cache::draft(hist, CACHE_DRAFT, cache_seqs[s].context, cache_dynamic, cache_static);
    out.append(hist[n..]);
}

//
// all of them
//

// common_speculative_n_max: the longest draft p's drafters make.
fn n_max(p: Params&) -> i64 {
    var n = 0;
    for t in p.types {
        n = max(n, match t {
            NgramSimple => p.simple.m, NgramMapK => p.map_k.m, NgramMapK4v => p.map_k4v.m,
            NgramMod => p.mod_max, NgramCache => CACHE_DRAFT, DraftSimple => max(0, p.draft_n_max), _ => 0,
        });
    }
    return n;
}

// common_speculative_init, for n_seq sequences: without a drafter in p.types
// there is nothing to draft with. has_draft: the program has the draft
// model that draft-simple needs; without it, nothing drafts and init gives
// the error that llama-server logs.
fn init(p: Params&, n_seq: i64, has_draft: bool) -> const u8[:] {
    impls.clear();
    last_impl.clear();
    last_impl.resize(n_seq, -1);
    maps.clear();
    keys.clear();
    mod_seqs.clear();
    cache_seqs.clear();
    // in the order they are tried
    for kind in [Type.NgramSimple, Type.NgramMapK, Type.NgramMapK4v, Type.NgramMod, Type.NgramCache, Type.DraftSimple] {
        guard contains(p.types, kind) else { continue; }
        if kind == Type.DraftSimple && !has_draft {
            impls.clear();
            return "draft-simple requires a draft context";
        }
        match kind {
            NgramSimple => { simple = p.simple; },
            NgramMapK, NgramMapK4v => {
                let mp = if kind == Type.NgramMapK { p.map_k } else { p.map_k4v };
                for _ in n_seq { maps.push(Map { p: mp, key_only: kind == Type.NgramMapK, .. }); }
            },
            NgramMod => {
                mod_n = p.mod_match;
                mod_max = p.mod_max;
                mod_min = p.mod_min;
                mod_reset();
                mod_seqs.resize(n_seq, ModSeq { .. });
                if mod_n < 16 {
                    write_stderr(str("spec common_specu: ngram_mod n_match=", mod_n, " is too small - poor quality is possible, see: https://github.com/ggml-org/llama.cpp/pull/19164\n"));
                }
            },
            NgramCache => { cache_init(p, n_seq); },
            _ => {},
        }
        impls.push(kind);
    }
    hashes.clear();
    hashes.resize(maps.len * HASH_SIZE, 0);
    return "";
}

// common_speculative_begin: sequence s generates from here, after the tokens inp.
fn begin(s: i64, inp: const i32[:]) {
    for im in impls {
        match im {
            NgramMapK, NgramMapK4v => { map_begin(first_map(im) + s, inp.len); },
            NgramMod => { mod_begin(s, inp); },
            NgramCache => { cache_seqs[s].size = 0; },
            _ => {},
        }
    }
}

// Drafter i's draft for sequence s, after the tokens inp and the one sampled
// last: at most n_max tokens (common_speculative_draft goes through the
// drafters, each for all the sequences without a draft yet).
fn draft(i: i64, s: i64, inp: const i32[:], sampled: i32, n_max: i64, out: i32[>..]&) {
    match impls[i] {
        NgramSimple => { simple_draft(inp, sampled, out); },
        NgramMapK, NgramMapK4v => { map_draft(first_map(impls[i]) + s, inp, sampled, out); },
        NgramMod => { mod_draft(s, inp, sampled, out); },
        NgramCache => { cache_draft(s, inp, sampled, out); },
        _ => {},
    }
    guard out.len > 0 else { return; }
    last_impl[s] = i;
    if n_max > 0 && out.len > n_max { out.resize(n_max, 0); }
}

// common_speculative_accept: n_accepted tokens of the last draft of sequence s were right.
fn accept(s: i64, n_accepted: i64) {
    guard last_impl[s] >= 0 else { return; }
    let kind = impls[last_impl[s]];
    match kind {
        NgramMapK, NgramMapK4v => { map_accept(first_map(kind) + s, n_accepted); },
        NgramMod => { mod_accept(s, n_accepted); },
        _ => {},
    }
}

// The end (common_speculative_free): ngram-cache saves what it saw.
fn finish() {
    guard cache_path.len > 0 && cache_seqs.len > 0 else { return; }
    for cs in cache_seqs { ngram_cache::merge(cache_dynamic, cs.context); }
    write_stderr(str("spec ~common_spec: saving dynamic lookup cache at ", cache_path, "\n"));
    ngram_cache::save(cache_dynamic, cache_path);
}
