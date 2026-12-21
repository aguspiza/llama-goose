// llama.cpp's n-gram caches: how often each token followed each n-gram of 1
// to 4 tokens, in the history at hand (context), in those of earlier runs
// (dynamic, a file) and in a corpus (static, a file); a draft takes the
// token that followed often enough.
// llama.cpp keeps them in std::unordered_map, and the order it goes through
// one shows: the first of the tokens with the same count is drafted, and a
// file has the n-grams in that order. order() gives libstdc++'s.
// port-of: common/ngram-cache.cpp
import std;
import os;
import binary;
import dictionary;

namespace ngram_cache;

let NGRAM_MIN = 1;
let NGRAM_MAX = 4;
let NGRAM_STATIC = 2;
let TOKEN_NULL: i32 = -1;

// An n-gram of a cache; the tokens after a shorter one are TOKEN_NULL.
struct Gram { cache: i64, t: i32[4] }

// common_ngram_hash_function (std::hash<int> for a token), which unordered_map's order depends on
fn token_hash(t: i32) -> u64 { t as! u64 }
fn gram_hash(g: Gram) -> u64 {
    var h: u64 = 0;
    for t in g.t { h ^= token_hash(t) * 11400714819323198485; }
    return h;
}
fn hash(g: Gram) -> u64 { hash_mix(gram_hash(g) ^ g.cache as! u64) }

// The tokens that followed an n-gram: items from first on, in the order they came.
struct Part { gram: Gram, first: i64, last: i64, n: i64 }
struct Item { token: i32, count: i32, next: i64 }

var index = dictionary<Gram, i64> {};   // an n-gram's part
var parts: Part[>..] = [];              // of all the caches, in the order they came
var items: Item[>..] = [];
var n_caches = 0;

// A new, empty cache.
fn create() -> i64 {
    n_caches++;
    return n_caches - 1;
}

fn part_of(g: Gram) -> i64 {
    let p = index.get(g);
    return if p { p } else { -1 };
}

fn item_of(p: i64, token: i32) -> i64 {
    var i = if p < 0 { -1 } else { parts[p].first };
    while i >= 0 && items[i].token != token { i = items[i].next; }
    return i;
}

fn add(g: Gram, token: i32, count: i32) {
    var p = part_of(g);
    if p < 0 {
        p = parts.len;
        parts.push(Part { gram: g, first: -1, last: -1, n: 0 });
        index.insert(g, p);
    }
    let i = item_of(p, token);
    if i >= 0 { items[i].count += count; return; }
    let at = items.len;
    items.push(Item { token: token, count: count, next: -1 });
    if parts[p].n == 0 { parts[p].first = at; } else { items[parts[p].last].next = at; }
    parts[p].last = at;
    parts[p].n++;
}

// The sizes libstdc++'s prime policy gives a map that grows an element at a time.
let BUCKETS = [13, 29, 59, 127, 257, 541, 1109, 2357, 5087, 10273, 20753, 42043, 85229, 172933, 351061,
               712697, 1447153, 2938679, 5967347, 12117689, 24607243, 49969847];

// The order in which libstdc++'s unordered_map goes through the elements
// whose hashes are hs, inserted in hs' order: one list, where an element goes
// before those of its bucket, or first of all if the bucket is empty; a map
// that is full inserts them again, in the list's order, in more buckets.
fn order(hs: const u64[:], out: i64[>..]&) {
    var next: i64[>..] = [];
    next.resize(hs.len, -1);
    var head = -1;
    var n_buckets: u64 = 1;
    var before: i64[>..] = [];      // the element before each bucket's first, -1 at the head, -2 empty
    fn link(i: i64) {
        let b = hs[i] % n_buckets;
        if before[b] >= 0 {
            next[i] = next[before[b]];
            next[before[b]] = i;
            return;
        }
        next[i] = head;
        head = i;
        if before[b] == -2 {
            if next[i] >= 0 { before[hs[next[i]] % n_buckets] = i; }
            before[b] = -1;
        }
    }
    var size = 0;
    for i in hs.len {
        if i == 0 || i == BUCKETS[size - 1] {
            n_buckets = BUCKETS[size] as u64;
            size++;
            before.clear();
            before.resize(n_buckets as i64, -2);
            var j = head;
            head = -1;
            while j >= 0 {
                let after = next[j];
                link(j);
                j = after;
            }
        }
        link(i);
    }
    var i = head;
    while i >= 0 { out.push(i); i = next[i]; }
}

// The items of a part, in unordered_map's order.
fn items_of(p: i64, out: i64[>..]&) {
    guard p >= 0 else { return; }
    var hs: u64[>..] = [];
    var at: i64[>..] = [];
    var i = parts[p].first;
    while i >= 0 {
        hs.push(token_hash(items[i].token));
        at.push(i);
        i = items[i].next;
    }
    var o: i64[>..] = [];
    order(hs, o);
    for j in o { out.push(at[j]); }
}

// The parts of a cache, in unordered_map's order.
fn parts_of(cache: i64, out: i64[>..]&) {
    var hs: u64[>..] = [];
    var at: i64[>..] = [];
    for p, i in parts {
        if p.gram.cache == cache { hs.push(gram_hash(p.gram)); at.push(i); }
    }
    var o: i64[>..] = [];
    order(hs, o);
    for j in o { out.push(at[j]); }
}

// The n-gram of ts, 1 to 4 tokens.
fn gram(cache: i64, ts: const i32[:]) -> Gram {
    var g = Gram { cache: cache, t: [TOKEN_NULL; 4] };
    for t, i in ts { g.t[i] = t; }
    return g;
}

// common_ngram_cache_update: the last n_new tokens of inp, after the n-grams before them.
fn update(cache: i64, inp: const i32[:], n_new: i64) {
    for size in NGRAM_MIN..NGRAM_MAX + 1 {
        for i in max(inp.len - n_new, size)..inp.len { add(gram(cache, inp[i - size..i]), inp[i], 1); }
    }
}

// The least samples and percentage a draft needs, by the n-gram's size.
let LAX_SAMPLES = [2, 2, 1, 1];
let LAX_PERCENT = [66, 50, 50, 50];
let STRICT_SAMPLES = [4, 3, 2, 2];
let STRICT_PERCENT = [75, 66, 66, 66];

// try_draft with the static cache alone
fn try_static(p: i64) -> i32 {
    var token = TOKEN_NULL;
    var most = 0;
    var sum = 0;
    var is: i64[>..] = [];
    items_of(p, is);
    for i in is {
        let n: i64 = items[i].count;
        if n > most { token = items[i].token; most = n; }
        sum += n;
    }
    if sum < LAX_SAMPLES[NGRAM_STATIC - 1] || 100 * most < LAX_PERCENT[NGRAM_STATIC - 1] * sum { return TOKEN_NULL; }
    return token;
}

// try_draft with a cache of histories, the longest n-gram first, its counts
// weighted by the static cache's. (llama.cpp reads out of bounds for an
// n-gram longer than hist; here it has no match.)
fn try_primary(cache: i64, hist: const i32[:], part_static: i64, samples: const i64[:], percent: const i64[:]) -> i32 {
    var size = NGRAM_MAX + 1;
    while size > NGRAM_MIN {
        size--;
        guard size <= hist.len else { continue; }
        let p = part_of(gram(cache, hist[hist.len - size..]));
        guard p >= 0 else { continue; }
        var token = TOKEN_NULL;
        var most = 0;
        var most_static = 0;
        var sum = 0;
        var is: i64[>..] = [];
        items_of(p, is);
        for i in is {
            let n: i64 = items[i].count;
            let j = item_of(part_static, items[i].token);
            let n_static = if j >= 0 { 100 * items[j].count as i64 } else { 1 };
            if n * n_static > most * most_static { token = items[i].token; most = n; most_static = n_static; }
            sum += n;
        }
        if sum >= samples[size - 1] && 100 * most >= percent[size - 1] * sum { return token; }
    }
    return TOKEN_NULL;
}

// common_ngram_cache_draft: up to n_draft tokens after hist, which they are added to.
fn draft(hist: i32[>..]&, n_draft: i64, context: i64, dynamic: i64, static_: i64) {
    guard hist.len >= NGRAM_STATIC else { return; }
    for _ in n_draft {
        let ps = part_of(gram(static_, hist[hist.len - NGRAM_STATIC..]));
        var token = try_primary(context, hist, ps, LAX_SAMPLES, LAX_PERCENT);
        if token == TOKEN_NULL { token = try_primary(dynamic, hist, ps, STRICT_SAMPLES, STRICT_PERCENT); }
        if token == TOKEN_NULL { token = try_static(ps); }
        guard token != TOKEN_NULL else { return; }
        hist.push(token);
    }
}

// common_ngram_cache_save: each n-gram's 4 tokens, how many followed it, and those with their counts.
fn save(cache: i64, path: const u8[:]) {
    var out: u8[>..] = [];
    var ps: i64[>..] = [];
    parts_of(cache, ps);
    for p in ps {
        for t in parts[p].gram.t { binary::write_i32le(out, t); }
        binary::write_i32le(out, parts[p].n as i32);
        var is: i64[>..] = [];
        items_of(p, is);
        for i in is {
            binary::write_i32le(out, items[i].token);
            binary::write_i32le(out, items[i].count);
        }
    }
    write_file(path, out);
}

// common_ngram_cache_load: false if the file cannot be read.
fn load(cache: i64, path: const u8[:]) -> bool {
    var data: u8[>..] = [];
    guard read_file(path, data) else { return false; }
    var at = 0;
    fn next() -> i32 {
        let v, ok = binary::read_i32le(data, at);
        assert(ok);
        at += 4;
        return v;
    }
    while at < data.len {
        var g = gram(cache, []);
        for &t in g.t { t = next(); }
        let n = next();
        assert(n > 0);
        for _ in n {
            let token = next();
            let count = next();
            assert(count > 0);
            add(g, token, count);
        }
    }
    return true;
}

// common_ngram_cache_merge: the counts of cache from added to those of cache to.
// A new n-gram takes the tokens as they came: a copy of its unordered_map.
fn merge(to: i64, from: i64) {
    var ps: i64[>..] = [];
    parts_of(from, ps);
    for p in ps {
        var g = parts[p].gram;
        g.cache = to;
        var is: i64[>..] = [];
        if part_of(g) >= 0 {
            items_of(p, is);
        } else {
            var i = parts[p].first;
            while i >= 0 { is.push(i); i = items[i].next; }
        }
        for i in is { add(g, items[i].token, items[i].count); }
    }
}
