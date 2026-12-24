// llama.cpp's llama-imatrix: the importance matrix of a model over a text,
// the sums of the squares (and of the values) of the activations each matrix
// product's weights meet, per column, collected by the scheduler's eval
// callback; saved as GGUF (with per-tensor statistics) or as the legacy .dat,
// merged with earlier files (--in-file), or shown (--show-statistics).
//   imatrix -m model.gguf -f text.txt [-o imatrix.gguf] [-c n_ctx] [--chunks n]
// The arguments are llama-imatrix's (common/arg; -h lists them). Not ported:
// the NextN (MTP) layers (--nextn on a model that has them, --model-draft).
// The collected entries are kept as libstdc++'s std::unordered_map keeps
// m_stats (its hash, buckets and list), so that what is printed in their
// order comes out in llama.cpp's.
// port-of: tools/imatrix/imatrix.cpp
import std;
import os;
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
import common.imatrix_loader;
import eval_hook from "./eval_hook";

let INT_MAX: i64 = 2147483647;

fn log_inf(s: const u8[:]) { write_stderr(s); }
fn log_wrn(s: const u8[:]) { write_stderr(s); }
fn log_err(s: const u8[:]) { write_stderr(s); }
fn log_out(s: const u8[:]) { write_stdout(s); }

fn usage_text(argv0: const u8[:]) -> u8[>..] {
    return str("\nexample usage:\n",
               "\n    ", argv0, " \\\n",
               "       -m model.gguf -f some-text.txt [-o imatrix.gguf] [--output-format {gguf,dat}] [--no-ppl] \\\n",
               "       [--process-output] [--nextn] [--model-draft draft.gguf] [--chunk 123] [--save-frequency 0] \\\n",
               "       [--output-frequency 10] [--in-file imatrix-prev-0.gguf,imatrix-prev-1.gguf,...] \\\n",
               "       [--parse-special] [--show-statistics] [--dkl-probe] [--probe-chunks 2] [...]\n",
               "\n");
}

// printf's %Ws and %-Ws: s padded with spaces to w bytes.
fn pad_left(out: u8[>..]&, s: const u8[:], w: i64) {
    for _ in max(0, w - s.len) { out.push(' '); }
    out.append(s);
}

fn pad_right(out: u8[>..]&, s: const u8[:], w: i64) {
    out.append(s);
    for _ in max(0, w - s.len) { out.push(' '); }
}

fn fmt_f(out: u8[>..]&, w: i64, p: i64, v: f64) { number::fmt_f(out, w, p, v); }

fn find_sub(s: const u8[:], p: const u8[:]) -> i64 {
    var i = 0;
    while i + p.len <= s.len {
        if s[i..i + p.len] == p { return i; }
        i++;
    }
    return -1;
}


fn nan_f() -> f32 { let z: f32 = 0.0; return z / z * -1.0; }   // quiet_NaN, positive

extern fn log2f(x: f32) -> f32;

//
// m_stats: std::unordered_map<std::string, Stats>, as libstdc++ keeps it
//

// An entry: its name, its key's hash, the next entry in the table's list,
// and its Stats: values (the sums of squares), activations (the sums) and
// counts, as spans of the arrays below (an empty one has length 0).
struct Stat {
    name_from: i64, name_to: i64,
    hash: u64,
    next: i64,                       // -1 at the list's end
    vals_from: i64, n_vals: i64,
    acts_from: i64, n_acts: i64,
    cnt_from: i64, n_cnt: i64,
}

var stats: Stat[>..] = [];
var snames: u8[>..] = [];
var vals: f32[>..] = [];
var acts: f32[>..] = [];
var cnts: i64[>..] = [];
// per bucket, the entry before its first one: -1 for the list's head
// (before_begin), -2 for an empty bucket
var buckets: i64[>..] = [-2];
var head = -1;

fn sname(i: i64) -> const u8[:] { snames[stats[i].name_from..stats[i].name_to] }

// std::_Hash_bytes (64-bit size_t), seed 0xc70f6907: std::hash<std::string>.
fn hash_bytes(s: const u8[:]) -> u64 {
    let mul: u64 = 0xc6a4a7935bd1e995;
    let n = s.len;
    let n8 = n & ~7;
    var h: u64 = 0xc70f6907 ^ (n as! u64 * mul);
    var p = 0;
    while p < n8 {
        var d: u64 = 0;
        for k in 8 { d |= (s[p + k] as u64) << (8 * k); }
        d *= mul;
        d = d ^ (d >> 47);
        d *= mul;
        h ^= d;
        h *= mul;
        p += 8;
    }
    if n & 7 != 0 {
        var d: u64 = 0;
        var k = (n & 7) - 1;
        while k >= 0 { d = (d << 8) + s[n8 + k]; k--; }
        h ^= d;
        h *= mul;
    }
    h = h ^ (h >> 47);
    h *= mul;
    h = h ^ (h >> 47);
    return h;
}

fn bucket_of(h: u64) -> i64 { (h % (buckets.len as! u64)) as! i64 }

// _Hashtable::find: the entry named name, or -1.
fn find(name: const u8[:]) -> i64 {
    let h = hash_bytes(name);
    let b = bucket_of(h);
    let before = buckets[b];
    guard before != -2 else { return -1; }
    var p = if before == -1 { head } else { stats[before].next };
    while p != -1 {
        if stats[p].hash == h && sname(p) == name { return p; }
        let nx = stats[p].next;
        if nx == -1 || bucket_of(stats[nx].hash) != b { break; }
        p = nx;
    }
    return -1;
}

// _M_rehash_aux (unique keys): the list taken apart and each entry put at
// the head of its new bucket, or of the list when its bucket is new.
var nb: i64[>..] = [];   // rehash's new buckets (a global: the callback makes nothing on a data stack)

fn rehash(n: i64) {
    nb.clear();
    nb.resize(n, -2);
    var p = head;
    head = -1;
    var bbegin = 0;
    while p != -1 {
        let nx = stats[p].next;
        let b = (stats[p].hash % (n as! u64)) as! i64;
        if nb[b] == -2 {
            stats[p].next = head;
            head = p;
            nb[b] = -1;
            if stats[p].next != -1 { nb[bbegin] = p; }
            bbegin = b;
        } else if nb[b] == -1 {
            stats[p].next = head;
            head = p;
        } else {
            let before = nb[b];
            stats[p].next = stats[before].next;
            stats[before].next = p;
        }
        p = nx;
    }
    buckets.clear();
    buckets.append(nb);
}

// The bucket counts libstdc++'s _Prime_rehash_policy grows an empty table to
// as it takes one entry after another: on the n-th, the count beside it.
let GROWTH: i64[..] = [1, 13, 14, 29, 30, 59, 60, 127, 128, 257, 258, 541, 542, 1109, 1110, 2357, 2358, 5087,
                       5088, 10273, 10274, 20753, 20754, 42043, 42044, 85229, 85230, 172933, 172934, 351061];

// m_stats[name]: the entry, made empty if there is none.
fn entry(name: const u8[:]) -> i64 {
    let found = find(name);
    if found >= 0 { return found; }
    let n_elt = stats.len + 1;
    var k = 0;
    while k < GROWTH.len {
        if GROWTH[k] == n_elt { rehash(GROWTH[k + 1]); }
        k += 2;
    }
    if n_elt > GROWTH[GROWTH.len - 2] { abort("imatrix: too many entries"); }
    let h = hash_bytes(name);
    let i = stats.len;
    let from = snames.len;
    snames.append(name);
    stats.push(Stat { name_from: from, name_to: snames.len, hash: h, next: -1,
                      vals_from: 0, n_vals: 0, acts_from: 0, n_acts: 0, cnt_from: 0, n_cnt: 0 });
    // _M_insert_bucket_begin
    let b = bucket_of(h);
    let before = buckets[b];
    if before == -2 {
        stats[i].next = head;
        head = i;
        if stats[i].next != -1 { buckets[bucket_of(stats[stats[i].next].hash)] = i; }
        buckets[b] = -1;
    } else if before == -1 {
        stats[i].next = head;
        head = i;
    } else {
        stats[i].next = stats[before].next;
        stats[before].next = i;
    }
    return i;
}

// The entries in the table's order.
fn table_order() -> i64[>..] {
    var out: i64[>..] = [];
    var p = head;
    while p != -1 { out.push(p); p = stats[p].next; }
    return out;
}

fn set_vals(i: i64, n: i64) { stats[i].vals_from = vals.len; stats[i].n_vals = n; vals.resize(vals.len + n, 0.0); }
fn set_acts(i: i64, n: i64) { stats[i].acts_from = acts.len; stats[i].n_acts = n; acts.resize(acts.len + n, 0.0); }

// counts.resize(n, fill)
fn resize_counts(i: i64, n: i64, fill: i64) {
    let old = stats[i].n_cnt;
    if n <= old { stats[i].n_cnt = n; return; }
    let from = cnts.len;
    for k in old { cnts.push(cnts[stats[i].cnt_from + k]); }
    for _ in n - old { cnts.push(fill); }
    stats[i].cnt_from = from;
    stats[i].n_cnt = n;
}

fn count(i: i64, k: i64) -> i64 { cnts[stats[i].cnt_from + k] }

//
// IMatrixCollector
//

var datasets: u8[>..] = [];          // m_datasets, each ended by a NUL
var last_chunk = 0;                  // m_last_chunk
var chunk_size_loaded = 0;           // m_chunk_size
var n_layer_nextn = 0;
// m_params: the fields the collector reads
var p_n_ctx = 512;
var p_n_parallel = 1;
var p_out_file: u8[>..] = [];
var p_prompt_file: u8[>..] = [];
var p_imat_dat = 0;
var p_n_out_freq = 10;
var p_n_save_freq = 0;
var p_process_output = false;
var p_load_mtp = false;

fn set_params(p: arg::Params&) {
    p_n_ctx = p.n_ctx;
    p_n_parallel = p.n_parallel;
    p_out_file.clear();
    p_out_file.append(p.out_file);
    p_prompt_file.clear();
    p_prompt_file.append(p.prompt_file);
    p_imat_dat = p.imat_dat;
    p_n_out_freq = p.n_out_freq;
    p_n_save_freq = p.n_save_freq;
    p_process_output = p.process_output;
    p_load_mtp = p.load_mtp;
}

fn e_chunk_size() -> i64 { if chunk_size_loaded > 0 { chunk_size_loaded } else { c_div(p_n_ctx, p_n_parallel) } }

// C's integer division, toward zero.
fn c_div(a: i64, b: i64) -> i64 {
    let q = abs(a) / abs(b);
    return if (a < 0) != (b < 0) { -q } else { q };
}

fn c_mod(a: i64, b: i64) -> i64 { a - c_div(a, b) * b }

// Round to nearest instead of truncating
fn rows_to_chunks(n_rows: i64, chunk_size: i64) -> i64 { c_div(n_rows + c_div(chunk_size, 2), chunk_size) }

// remove any prefix and suffixes from the name
// CUDA0#blk.0.attn_k.weight#0 => blk.0.attn_k.weight
fn filter_tensor_name(name: const u8[:], out: u8[>..]&) {
    out.clear();
    var p = -1;
    for c, k in name { if c == '#' { p = k; break; } }
    if p < 0 { out.append(name); return; }
    let rest = name[p + 1..];
    var q = -1;
    for c, k in rest { if c == '#' { q = k; break; } }
    out.append(if q >= 0 { rest[..q] } else { rest });
}

var src1_data: f32[>..] = [];
var ids_data: i32[>..] = [];
var touched: bool[>..] = [];

fn all_finite(from: i64, n: i64) -> bool {
    for k in n { if !is_finite(vals[from + k]) { return false; } }
    return true;
}

fn after_counts(n_chunk: i64) {
    guard n_chunk > last_chunk else { return; }
    let chunk_step = n_chunk - last_chunk;
    last_chunk = n_chunk;
    if c_div(c_mod(last_chunk, p_n_out_freq), chunk_step) == 0 { request_save(-1); }
    if p_n_save_freq > 0 && c_div(c_mod(last_chunk, p_n_save_freq), chunk_step) == 0 { request_save(last_chunk); }
}

// The saves the callback asks for. The callback makes nothing on a data
// stack: an export fn that C calls back starts at stack 0, where the frames
// of the Goose code that called into C keep their own data, and would write
// over it (a Goose bug). So a save asked for in the middle of a graph keeps
// the entries as they stand (in globals), and flush_saves writes the file
// once the graph is done, as llama.cpp would have written it then.
struct SaveReq { n_chunk: i64, last_chunk: i64, data: i64 }
struct SnapData { head: i64, stats_from: i64, n_stats: i64, vals_from: i64, n_vals: i64, acts_from: i64, n_acts: i64,
                  cnts_from: i64, n_cnts: i64, bk_from: i64, n_bk: i64 }
var save_reqs: SaveReq[>..] = [];
var snaps: SnapData[>..] = [];
var snap_stats: Stat[>..] = [];
var snap_vals: f32[>..] = [];
var snap_acts: f32[>..] = [];
var snap_cnts: i64[>..] = [];
var snap_bk: i64[>..] = [];
var changed = true;            // the entries since the last snapshot

fn request_save(n_chunk: i64) {
    if changed || snaps.len == 0 {
        snaps.push(SnapData { head: head, stats_from: snap_stats.len, n_stats: stats.len, vals_from: snap_vals.len,
                              n_vals: vals.len, acts_from: snap_acts.len, n_acts: acts.len, cnts_from: snap_cnts.len,
                              n_cnts: cnts.len, bk_from: snap_bk.len, n_bk: buckets.len });
        snap_stats.append(stats);
        snap_vals.append(vals);
        snap_acts.append(acts);
        snap_cnts.append(cnts);
        snap_bk.append(buckets);
        changed = false;
    }
    save_reqs.push(SaveReq { n_chunk: n_chunk, last_chunk: last_chunk, data: snaps.len - 1 });
}

var keep_stats: Stat[>..] = [];
var keep_vals: f32[>..] = [];
var keep_acts: f32[>..] = [];
var keep_cnts: i64[>..] = [];
var keep_bk: i64[>..] = [];

// The saves asked for during the last graph, each of the entries as they were.
fn flush_saves() {
    guard save_reqs.len > 0 else { return; }
    keep_stats.clear(); keep_stats.append(stats);
    keep_vals.clear(); keep_vals.append(vals);
    keep_acts.clear(); keep_acts.append(acts);
    keep_cnts.clear(); keep_cnts.append(cnts);
    keep_bk.clear(); keep_bk.append(buckets);
    let keep_head = head;
    let keep_last = last_chunk;
    for r in save_reqs {
        let d = snaps[r.data];
        stats.clear(); stats.append(snap_stats[d.stats_from..d.stats_from + d.n_stats]);
        vals.clear(); vals.append(snap_vals[d.vals_from..d.vals_from + d.n_vals]);
        acts.clear(); acts.append(snap_acts[d.acts_from..d.acts_from + d.n_acts]);
        cnts.clear(); cnts.append(snap_cnts[d.cnts_from..d.cnts_from + d.n_cnts]);
        buckets.clear(); buckets.append(snap_bk[d.bk_from..d.bk_from + d.n_bk]);
        head = d.head;
        last_chunk = r.last_chunk;
        save_imatrix(r.n_chunk);
    }
    stats.clear(); stats.append(keep_stats);
    vals.clear(); vals.append(keep_vals);
    acts.clear(); acts.append(keep_acts);
    cnts.clear(); cnts.append(keep_cnts);
    buckets.clear(); buckets.append(keep_bk);
    head = keep_head;
    last_chunk = keep_last;
    save_reqs.clear();
    snaps.clear();
    snap_stats.clear();
    snap_vals.clear();
    snap_acts.clear();
    snap_cnts.clear();
    snap_bk.clear();
    changed = true;
}

var cb_raw: u8[>..] = [];
var cb_wname: u8[>..] = [];
var cb_msg: u8[>..] = [];

// IMatrixCollector::collect_imatrix, the scheduler's callback for each node.
export "eval_hook_node" fn collect(tp: i64, ask: bool) -> bool {
    let t = ggml::Tensor { p: tp };
    let kind = ggml::mul_mat_kind(t);
    // when ask is true, the scheduler wants to know if we are interested in data from this tensor
    // if we return true, a follow-up call will be made with ask=false in which we can do the actual collection
    if ask {
        if kind == 2 { return true; }   // collect all indirect matrix multiplications
        if kind != 1 { return false; }
    }
    let src0 = ggml::src(t, 0);
    let src1 = ggml::src(t, 1);
    cb_raw.clear();
    ggml::tensor_name(src0, cb_raw);
    filter_tensor_name(cb_raw, cb_wname);
    let wname: const u8[:] = cb_wname;
    let chunk_size = c_div(p_n_ctx, p_n_parallel);
    if ask {
        // why are small batches ignored (<16 tokens)?
        if ggml::ne(src1, 1) < 16 || ggml::tensor_type(src1) != ggml::TYPE_F32 { return false; }
        let is_output = wname == "output.weight" || wname == "token_embd.weight" || wname == "nextn.post_projection.weight";
        let is_nextn = wname == "nextn.pre_projection.weight";
        return starts_with(wname, "blk.") || (p_process_output && is_output) || (p_load_mtp && is_nextn);
    }

    changed = true;
    // the data, copied from wherever it is
    let n1 = ggml::nbytes(src1) / 4;
    src1_data.resize(n1, 0.0);
    ggml::backend_get_f32(src1, src1_data[..], 0);
    assert(ggml::nb(src1, 0) == 4);
    let ne10 = ggml::ne(src1, 0);
    let nb11 = ggml::nb(src1, 1) / 4;
    let nb12 = ggml::nb(src1, 2) / 4;
    let nb13 = ggml::nb(src1, 3) / 4;

    if kind == 2 {
        //   ids  -> [n_experts_used, n_tokens]
        //   src1 -> [cols, n_expert_used, n_tokens]
        let ids = ggml::src(t, 2);
        let n_as = ggml::ne(src0, 2);
        let n_ids = ggml::ne(ids, 0);
        assert(ggml::ne(ids, 1) == ggml::ne(src1, 2));
        // the extra dimension would need to be stored somewhere to be reflected in the imatrix file
        if ggml::nrows(src1) != ggml::ne(src1, 1) * ggml::ne(src1, 2) {
            cb_msg.clear();
            format(cb_msg, "collect_imatrix: tensor has more than 3 dimensions: ", wname);
            log_err(cb_msg);
            abort("GGML_ASSERT(false)");
        }
        ids_data.resize(ggml::nbytes(ids) / 4, 0);
        ggml::backend_get_i32(ids, ids_data[..], 0);
        let e = entry(wname);
        if stats[e].n_cnt == 1 && n_as > 1 {
            // broadcast, when loading an old imatrix
            resize_counts(e, n_as, count(e, 0));
        }
        if stats[e].n_vals == 0 {
            set_acts(e, ne10 * n_as);
            set_vals(e, ne10 * n_as);
            resize_counts(e, n_as, 0);
        } else if stats[e].n_vals != ne10 * n_as {
            cb_msg.clear();
            format(cb_msg, "collect_imatrix: inconsistent size for ", wname, " (", stats[e].n_vals, " vs ", ne10 * n_as, ")\n");
            log_err(cb_msg);
            exit(1);
        } else if stats[e].n_cnt != n_as {
            cb_msg.clear();
            format(cb_msg, "collect_imatrix: inconsistent expert count for ", wname, " (", stats[e].n_cnt, " vs ", n_as, ")\n");
            log_err(cb_msg);
            exit(1);
        }
        let n_tokens = ggml::ne(src1, 2);
        let has_act = stats[e].n_acts > 0;
        let idb0 = ggml::nb(ids, 0) / 4;
        let idb1 = ggml::nb(ids, 1) / 4;
        touched.clear();
        touched.resize(n_as, false);
        let vf = stats[e].vals_from;
        let af = stats[e].acts_from;
        let cf = stats[e].cnt_from;
        // single pass over the routing ids
        for idx in n_ids {
            for row in n_tokens {
                let ex = ids_data[row * idb1 + idx * idb0] as i64;
                assert(ex >= 0 && ex < n_as);
                let i11 = idx % ggml::ne(src1, 1);
                let x0 = i11 * nb11 + row * nb12;
                cnts[cf + ex] += 1;
                touched[ex] = true;
                let a0 = vf + ex * ne10;
                for j in ne10 {
                    let x = src1_data[x0 + j];
                    vals[a0 + j] += x * x;
                }
                if has_act {
                    let b0 = af + ex * ne10;
                    for j in ne10 { acts[b0 + j] += src1_data[x0 + j]; }
                }
            }
        }
        // check for non-finite values, only checking experts that were routed to and touched
        for ex in n_as {
            if touched[ex] && !all_finite(vf + ex * ne10, ne10) {
                cb_msg.clear();
                format(cb_msg, "collect_imatrix: non-finite values detected in ", wname, "\n");
                log_err(cb_msg);
                exit(1);
            }
        }
        for ex in n_as { after_counts(rows_to_chunks(count(e, ex), chunk_size)); }
    } else {
        let e = entry(wname);
        let n_mat = ggml::ne(src0, 2) * ggml::ne(src0, 3);
        // use a single count per dense tensor
        // (necessary when merging older GGUF-imatrix files with 3d tensors)
        if stats[e].n_cnt > 1 {
            var all_equal = true;
            for k in 1..stats[e].n_cnt {
                if count(e, 0) != count(e, k) { all_equal = false; break; }
            }
            if all_equal { resize_counts(e, 1, 0); }
        }
        if stats[e].n_vals == 0 {
            set_acts(e, ne10 * n_mat);
            set_vals(e, ne10 * n_mat);
            resize_counts(e, 1, 0);
        } else if stats[e].n_vals != ne10 * n_mat {
            cb_msg.clear();
            format(cb_msg, "collect_imatrix: inconsistent size for ", wname, " (", stats[e].n_vals, " vs ", ne10 * n_mat, ")\n");
            log_err(cb_msg);
            exit(1);
        }
        let has_act = stats[e].n_acts > 0;
        let vf = stats[e].vals_from;
        let af = stats[e].acts_from;
        let ne02 = ggml::ne(src0, 2);
        let ne03 = ggml::ne(src0, 3);
        for i3 in ggml::ne(src1, 3) {
            for i2 in ggml::ne(src1, 2) {
                // handle 3D+ tensors, but flatten 3D+ activations when model tensor is 2D
                let mat_id = (i3 % ne03) * ne02 + (i2 % ne02);
                let a0 = vf + mat_id * ne10;
                let b0 = af + mat_id * ne10;
                for row in ggml::ne(src1, 1) {
                    let x0 = row * nb11 + i2 * nb12 + i3 * nb13;
                    for j in ne10 {
                        let x = src1_data[x0 + j];
                        vals[a0 + j] += x * x;
                    }
                    if has_act {
                        for j in ne10 { acts[b0 + j] += src1_data[x0 + j]; }
                    }
                }
            }
        }
        // check for non-finite values
        if !all_finite(vf, stats[e].n_vals) {
            cb_msg.clear();
            format(cb_msg, "collect_imatrix: non-finite values detected in ", wname, "\n");
            log_err(cb_msg);
            exit(1);
        }
        // only 1 count in practice, except when a tensor is used for both MUL_MAT_ID and MUL_MAT
        let add = ggml::nrows(src1) / n_mat;
        for k in stats[e].n_cnt {
            cnts[stats[e].cnt_from + k] += add;
            after_counts(rows_to_chunks(count(e, k), chunk_size));
        }
    }
    return true;
}

fn partial_warning(fn_name: const u8[:], i: i64, n_all: i64, n_zeros: i64) {
    let a: f32 = 100.0;
    let pct = a * (n_all - n_zeros) / n_all;
    var line: u8[>..] = [];
    format(line, fn_name, ": entry '");
    pad_left(line, sname(i), 40);
    line.append("' has partial data (");
    fmt_f(line, 0, 2, pct);
    line.append("%)\n");
    log_wrn(line);
}

fn n_zeros_of(i: i64) -> i64 {
    var n = 0;
    for k in stats[i].n_cnt { if count(i, k) == 0 { n++; } }
    return n;
}

fn sort_names(ids: i64[>..]&) {
    sort(ids) { a, b => compare(sname(a), sname(b)) < 0 };
}

fn put_i32(out: u8[>..]&, v: i64) {
    let u = (v & 0xFFFFFFFF) as! u32;
    for k in 4 { out.push(((u >> (8 * k)) & 0xFF) as! u8); }
}

fn put_f32(out: u8[>..]&, v: f32) {
    let a = [v];
    out.append(bytes_of(a));
}

fn save_imatrix_legacy(ncall_arg: i64) {
    var fname: u8[>..] = [];
    fname.append(p_out_file);
    if ncall_arg > 0 { format(fname, ".at_", ncall_arg); }
    // warn when writing imatrix entries that do not have full data
    // this can happen with MoE models where some of the experts end up not being exercised by the provided training data
    var n_entries = 0;
    var to_store: i64[>..] = [];
    var is_first = true;
    for i in table_order() {
        let n_all = stats[i].n_cnt;
        if n_all == 0 { continue; }
        let n_zeros = n_zeros_of(i);
        if n_zeros != 0 && is_first {
            log_inf("\n");
            is_first = false;
        }
        if n_zeros == n_all {
            var line: u8[>..] = [];
            line.append("save_imatrix_legacy: entry '");
            pad_left(line, sname(i), 40);
            line.append("' has no data - skipping\n");
            log_wrn(line);
            continue;
        }
        if n_zeros > 0 { partial_warning("save_imatrix_legacy", i, n_all, n_zeros); }
        n_entries++;
        to_store.push(i);
    }
    if to_store.len < stats.len {
        log_wrn(str("save_imatrix_legacy: storing only ", to_store.len, " out of ", stats.len, " entries\n"));
    }
    // deterministic tensor name order
    sort_names(to_store);
    let chunk_size = e_chunk_size();
    var out: u8[>..] = [];
    put_i32(out, n_entries);
    for i in to_store {
        let name = sname(i);
        put_i32(out, name.len);
        out.append(name);
        // ceiling division to avoid accidental zeros
        var mx = count(i, 0);
        for k in stats[i].n_cnt { mx = max(mx, count(i, k)); }
        let ncall = c_div(mx + (chunk_size - 1), chunk_size) & 0xFFFFFFFF;
        let ncall32 = if ncall >= 2147483648 { ncall - 4294967296 } else { ncall };
        put_i32(out, ncall32);
        let nval = stats[i].n_vals;
        let nmat = stats[i].n_cnt;
        put_i32(out, nval);
        if nval > 0 && nmat > 0 {
            for k in nval {
                var cnt = count(i, k / (nval / nmat)) as! f32;
                var value = vals[stats[i].vals_from + k];
                if cnt == 0.0 {
                    // store 1 for partial data
                    value = 1.0;
                    cnt = 1.0;
                }
                put_f32(out, (value / cnt) * ncall32);
            }
        }
    }
    // Write the number of call the matrix was computed with
    put_i32(out, last_chunk);
    // Write the input filename at the end of the file to later on specify it in quantize
    // When there is no prompt but there were other imatrix files loaded, use the last dataset
    var ds: u8[>..] = [];
    ds.append(p_prompt_file);
    if p_prompt_file.len == 0 && datasets.len > 0 {
        var start = 0;
        var last_from = 0;
        var last_to = 0;
        for c, k in datasets {
            if c == 0 { last_from = start; last_to = k; start = k + 1; }
        }
        ds.append(datasets[last_from..last_to]);
    }
    put_i32(out, ds.len);
    out.append(ds);
    let f = platform::file_open(fname, "wb");
    if f != 0 {
        platform::file_write(f, out);
        platform::file_close(f);
    }
    log_out("\n");     // LOGV(1, "\n")
}

fn pad16(n: i64) -> i64 { (n + 15) / 16 * 16 }   // GGML_PAD(n, GGML_MEM_ALIGN)

fn save_imatrix(n_chunk: i64) {
    if p_imat_dat > 0 {
        save_imatrix_legacy(n_chunk);
        return;
    }
    var fname: u8[>..] = [];
    fname.append(p_out_file);
    // only warn when `--output-format gguf` is not specified
    if p_imat_dat == 0 && !ends_with(fname, ".gguf") {
        log_wrn("\nsave_imatrix: saving imatrix using GGUF format with a different suffix than .gguf\n");
        log_wrn("save_imatrix: if you want the previous imatrix format, use --output-format dat\n");
    }
    if n_chunk > 0 { format(fname, ".at_", n_chunk); }

    // write imatrix entries even if they don't have full data. (can be corrected when reading)
    // this can happen with MoE models where some of the experts end up not being exercised by the provided training data
    var to_store: i64[>..] = [];
    var data_size = 0;
    var is_first = true;
    let order = table_order();
    let ov = ggml::tensor_overhead();
    for i in order {
        let n_all = stats[i].n_cnt;
        let n_zeros = n_zeros_of(i);
        if n_zeros != 0 && is_first {
            log_inf("\n");
            is_first = false;
        }
        if n_zeros > 0 { partial_warning("save_imatrix", i, n_all, n_zeros); }
        to_store.push(i);
        data_size += pad16(ov + 4 * stats[i].n_acts);
        data_size += pad16(ov + 4 * stats[i].n_vals);
        data_size += pad16(ov + 4 * stats[i].n_cnt);
        data_size += pad16(ov + 4 * 10);
    }
    // deterministic tensor name order
    sort_names(to_store);

    // Compute per-tensor statistics
    clear_tstats();
    for i in order { compute_vector_statistics(i); }
    if tstats.len > 0 { compute_tensor_statistics(nextn_layer_start(n_layer_nextn)); }

    let ctx = ggml::init(data_size, false);
    let meta = gguf::init_empty();
    var ds: u8[>..] = [];
    ds.append(datasets);
    if p_prompt_file.len > 0 { ds.append(p_prompt_file); ds.push(0); }
    gguf::set_val_str(meta, "general.type", "imatrix");
    // Write the dataset paths
    gguf::set_arr_str(meta, "imatrix.datasets", ds);
    // Write the number of chunks the matrix was computed with
    gguf::set_val_u32(meta, "imatrix.chunk_count", (last_chunk & 0xFFFFFFFF) as! u32);
    gguf::set_val_u32(meta, "imatrix.chunk_size", (e_chunk_size() & 0xFFFFFFFF) as! u32);
    // Write how many of the top layers are NextN layers, so statistics can tell them apart
    if n_layer_nextn > 0 { gguf::set_val_u32(meta, "imatrix.n_layer_nextn", n_layer_nextn as! u32); }
    // Define the schema for the tensor statistics (for use in quantize.cpp)
    var schema: u8[>..] = [];
    for s in ["sum_sq", "mean", "elements", "std_deviation", "skewness", "kurtosis", "gain", "h_norm", "l2_dist", "cossim",
              "pearson", "covariance"] {
        schema.append(s);
        schema.push(0);
    }
    gguf::set_arr_str(meta, "imatrix.stats_schema", schema);

    var buf: f32[>..] = [];
    for i in to_store {
        let name = sname(i);
        let nval = stats[i].n_vals;
        let nmat = stats[i].n_cnt;
        if nval > 0 && nmat > 0 {
            let in_sum2 = ggml::new_tensor_2d(ctx, ggml::TYPE_F32, nval / nmat, nmat);
            let counts = ggml::new_tensor_2d(ctx, ggml::TYPE_F32, 1, nmat);
            ggml::set_name(in_sum2, str(name, ".in_sum2"));
            ggml::set_name(counts, str(name, ".counts"));
            ggml::write_f32(in_sum2, vals[stats[i].vals_from..stats[i].vals_from + nval]);
            buf.clear();
            for k in nmat { buf.push(count(i, k)); }
            ggml::write_f32(counts, buf);
            gguf::add_tensor(meta, in_sum2);
            gguf::add_tensor(meta, counts);
            if stats[i].n_acts > 0 {
                let nact = stats[i].n_acts;
                let in_sum = ggml::new_tensor_2d(ctx, ggml::TYPE_F32, nact / nmat, nmat);
                ggml::set_name(in_sum, str(name, ".in_sum"));
                ggml::write_f32(in_sum, acts[stats[i].acts_from..stats[i].acts_from + nact]);
                gguf::add_tensor(meta, in_sum);
            }
        } else {
            log_wrn(str("save_imatrix: no data for tensor ", name, "\n"));
        }
        // Store per-tensor statistics as a small 1D tensor
        buf.clear();
        buf.resize(12, 0.0);
        let k = ts_of(i);
        if k >= 0 {
            let ts = tstats[k];
            buf[0] = ts.sum as! f32;
            buf[1] = ts.mean;
            buf[2] = ts.elements;
            buf[3] = ts.std_deviation;
            buf[4] = ts.skewness;
            buf[5] = ts.kurtosis;
            buf[6] = ts.gain;
            let hundred: f32 = 100.0;
            buf[7] = if ts.elements > 1 { hundred * (ts.entropy / log2f(ts.elements)) } else { nan_f() };
            buf[8] = ts.l2_dist;
            buf[9] = ts.cossim;
            buf[10] = ts.pearson;
            buf[11] = ts.covariance;
        }
        let st = ggml::new_tensor_1d(ctx, ggml::TYPE_F32, 12);
        ggml::set_name(st, str(name, ".stats"));
        ggml::write_f32(st, buf);
        gguf::add_tensor(meta, st);
    }
    gguf::write_to_file(meta, fname, false);
    log_out("\n");     // LOGV(1, "\n")
    gguf::free(meta);
    ggml::free(ctx);
}

//
// Statistics
//

struct TStat {
    stat: i64,                       // the entry
    legacy: bool,
    sum: f64,
    mean: f32,
    elements: i64,
    std_deviation: f32,
    skewness: f32,
    kurtosis: f32,
    gain: f32,
    entropy: f32,
    l2_dist: f32,
    cossim: f32,
    pearson: f32,
    covariance: f32,
    cov_sum: f64,
    var_c_sum: f64,
    var_p_sum: f64,
    dot_prod: f64,
    norm1_sq: f64,
    norm2_sq: f64,
    l2_dist_sq: f64,
    sum_prev: f64,
    elements_prev: i64,
    n_features: i64,
}

var tstats: TStat[>..] = [];

fn tname(k: i64) -> const u8[:] { sname(tstats[k].stat) }

var ts_index: i64[>..] = [];     // per entry, its statistics in tstats, or -1

fn ts_of(stat: i64) -> i64 { if stat < ts_index.len { ts_index[stat] } else { -1 } }

fn clear_tstats() {
    tstats.clear();
    ts_index.clear();
    ts_index.resize(stats.len, -1);
}

// process_tensor_name: the layer (after "blk") and the tensor's name between
// the layer and "weight", from the parts between dots as std::getline splits.
fn process_tensor_name(input: const u8[:], layer: u8[>..]&, tensor: u8[>..]&) {
    layer.clear();
    tensor.clear();
    var from: i64[>..] = [];
    var to: i64[>..] = [];
    var start = 0;
    while start < input.len {
        var end = start;
        while end < input.len && input[end] != '.' { end++; }
        from.push(start);
        to.push(end);
        start = end + 1;
    }
    let n = from.len;
    fn part(i: i64) -> const u8[:] { input[from[i]..to[i]] }
    for i in n {
        if part(i) == "blk" && i + 1 < n {
            layer.append(part(i + 1));
            break;
        }
    }
    for i in n {
        if part(i) == "weight" && i > 0 {
            var j = 0;
            while j < n {
                if part(j) == "blk" {
                    j += if n > 4 { 1 } else { 2 };
                    j++;
                    continue;
                }
                if j == i { break; }
                if tensor.len > 0 { tensor.push('.'); }
                tensor.append(part(j));
                j++;
            }
            break;
        }
    }
    if tensor.len == 0 { tensor.append(input); }
    if layer.len == 0 { layer.append("-"); }
}

// std::stoi: ok false where it throws.
fn stoi(s: const u8[:], ok: bool&) -> i64 {
    var good = 0;
    let v = number::c_stoi(s, 10, good);
    ok = good != 0;
    return v;
}

fn compute_vector_statistics(e: i64) -> bool {
    let legacy = stats[e].n_acts == 0;
    let n_mat = stats[e].n_cnt;
    let len = if legacy { stats[e].n_vals } else { stats[e].n_acts };
    if n_mat == 0 || len == 0 || len % n_mat != 0 {
        log_err(str("compute_vector_statistics: data size mismatch or empty for tensor ", sname(e), "\n"));
        return false;
    }
    if !legacy && stats[e].n_vals != len {
        log_err(str("compute_vector_statistics: activations/values size mismatch for ", sname(e), "\n"));
        return false;
    }
    let row_size = len / n_mat;
    let vf = stats[e].vals_from;
    let af = stats[e].acts_from;
    var sum: f64 = 0.0;
    var mean: f64 = 0.0;
    var sum_sq_diff: f64 = 0.0;
    var sum_cu_diff: f64 = 0.0;
    var sum_qd_diff: f64 = 0.0;
    var sum_energy: f64 = 0.0;
    var valid_n = 0;

    // Mean
    for i in n_mat {
        let c = count(e, i) as! f32;
        if c <= 0.0 { continue; }
        let inv_c: f64 = 1.0 / (c as f64);
        let off = i * row_size;
        for j in row_size {
            let v_act: f64 = if legacy { 0.0 } else { acts[af + off + j] * inv_c };
            let v_val: f64 = vals[vf + off + j] * inv_c;
            let v = if legacy { v_val } else { v_act };   // Use activation average for non-legacy
            if !is_finite(v) || !is_finite(v_val) { continue; }
            sum += v_val;
            valid_n++;
            let delta = v - mean;
            mean += delta / valid_n;
            if v_val > 0.0 { sum_energy += v_val; }
        }
    }
    if valid_n == 0 { return false; }

    var entropy: f64 = 0.0;
    // Std Dev, Skew, Kurtosis, Entropy
    let inv_sum_energy: f64 = if sum_energy > 0.0 { 1.0 / sum_energy } else { 0.0 };
    let two: f64 = 2.0;
    let log2_inv: f64 = 1.0 / log(two);
    for i in n_mat {
        let c = count(e, i) as! f32;
        if c <= 0.0 { continue; }
        let inv_c: f64 = 1.0 / (c as f64);
        let off = i * row_size;
        for j in row_size {
            let v_act: f64 = if legacy { 0.0 } else { acts[af + off + j] * inv_c };
            let v_val: f64 = vals[vf + off + j] * inv_c;
            let v = if legacy { v_val } else { v_act };
            if !is_finite(v) || !is_finite(v_val) { continue; }
            let diff = v - mean;
            sum_sq_diff += diff * diff;
            sum_cu_diff += diff * diff * diff;
            sum_qd_diff += diff * diff * diff * diff;
            // Entropy (Distribution of Energy)
            if inv_sum_energy > 0.0 {
                let v_energy: f64 = vals[vf + off + j] * inv_c;
                let p = max(0.0, v_energy) * inv_sum_energy;
                if p > 1e-10 { entropy -= p * log(p) * log2_inv; }
            }
        }
    }
    let nd = valid_n as! f64;
    let variance: f64 = if valid_n > 1 { sum_sq_diff / nd } else { 0.0 };
    let std_deviation: f32 = sqrt(max(variance, 0.0) as! f32);
    var skewness: f32 = 0.0;
    var kurtosis: f32 = 0.0;
    let tiny: f32 = 1e-10;
    if std_deviation > tiny {
        let m2 = sum_sq_diff / nd;
        skewness = (sum_cu_diff / nd / (m2 * sqrt(m2))) as! f32;
        kurtosis = (sum_qd_diff / nd / (m2 * m2) - 3.0) as! f32;
    }
    let fnan = nan_f();
    ts_index[e] = tstats.len;
    tstats.push(TStat { stat: e, legacy: legacy, sum: sum, mean: mean as! f32, elements: valid_n,
                        std_deviation: std_deviation, skewness: skewness, kurtosis: kurtosis, gain: fnan,
                        entropy: entropy as! f32, l2_dist: fnan, cossim: fnan, pearson: fnan, covariance: fnan,
                        cov_sum: 0.0, var_c_sum: 0.0, var_p_sum: 0.0, dot_prod: 0.0, norm1_sq: 0.0, norm2_sq: 0.0,
                        l2_dist_sq: 0.0, sum_prev: 0.0, elements_prev: 0, n_features: 0 });
    return true;
}

fn nextn_layer_start(n_nextn: i64) -> i64 {
    var max_blk = -1;
    var first = INT_MAX;
    var layer: u8[>..] = [];
    var name: u8[>..] = [];
    for k in tstats.len {
        process_tensor_name(tname(k), layer, name);
        var ok = false;
        let blk = stoi(layer, ok);
        if !ok { continue; }
        max_blk = max(max_blk, blk);
        if starts_with(name, "nextn.") { first = min(first, blk); }
    }
    if n_nextn > 0 && max_blk >= 0 { return max(0, max_blk + 1 - n_nextn); }
    return first;
}

fn layer_label(blk: i64, nextn_start: i64) -> u8[>..] {
    if blk < 0 || blk == INT_MAX { return "-"; }
    if blk >= nextn_start { return str("mtp", blk - nextn_start); }
    return str(blk);
}

// compute_tensor_averages: each matrix's sums over its count, NaN where it
// has none; empty when none has.
fn compute_tensor_averages(e: i64, use_activations: bool, vec: f32[>..]&) {
    vec.clear();
    let n_mat = stats[e].n_cnt;
    guard n_mat > 0 else { return; }
    let len = if use_activations { stats[e].n_acts } else { stats[e].n_vals };
    if len == 0 || len % n_mat != 0 { return; }
    let row = len / n_mat;
    vec.resize(len, nan_f());
    var has_valid = false;
    let src_from = if use_activations { stats[e].acts_from } else { stats[e].vals_from };
    for m in n_mat {
        let c = count(e, m) as! f32;
        let off = m * row;
        if c <= 0.0 { continue; }
        has_valid = true;
        let one: f32 = 1.0;
        let scale = one / c;
        for j in row {
            let s = if use_activations { acts[src_from + off + j] } else { vals[src_from + off + j] };
            vec[off + j] = s * scale;
        }
    }
    if !has_valid { vec.clear(); }
}

fn clamp1(v: f32) -> f32 { if v < -1.0 { -1.0 } else if 1.0 < v { 1.0 } else { v } }

fn find_tstat(name: const u8[:]) -> i64 {
    let e = find(name);
    guard e >= 0 else { return -1; }
    return ts_of(e);
}

fn compute_tensor_statistics(nextn_start: i64) {
    let fnan = nan_f();
    let tiny: f64 = 1e-10 as f32;
    var layer: u8[>..] = [];
    var dummy: u8[>..] = [];
    var curr_avg: f32[>..] = [];
    var prev_avg: f32[>..] = [];
    for k in tstats.len {
        let name = tname(k);
        process_tensor_name(name, layer, dummy);
        var ok = false;
        let blk = stoi(layer, ok);
        if !ok { continue; }
        if blk <= 0 { continue; }
        if blk == nextn_start { continue; }
        let blk_first = if blk > nextn_start { nextn_start } else { 0 };
        let blk_start_pos = find_sub(name, str("blk.", layer));
        if blk_start_pos < 0 { continue; }
        var it = -1;
        var prev = blk - 1;
        while prev >= blk_first && it < 0 {
            var tn: u8[>..] = [];
            tn.append(name[..blk_start_pos]);
            format(tn, "blk.", prev);
            tn.append(name[min(name.len, blk_start_pos + layer.len + 4)..]);
            it = find_tstat(tn);
            prev--;
        }
        if it < 0 {
            log_wrn(str("compute_tensor_statistics: no preceding-layer tensor for '", name, "'\n"));
            continue;
        }
        let pk = it;
        // one side may not have no activation sums so compare both on the energy
        let use_activations = !tstats[k].legacy && !tstats[pk].legacy;
        compute_tensor_averages(tstats[k].stat, use_activations, curr_avg);
        compute_tensor_averages(tstats[pk].stat, use_activations, prev_avg);
        if curr_avg.len == 0 || curr_avg.len != prev_avg.len { continue; }

        var dot_prod: f64 = 0.0;
        var norm1_sq: f64 = 0.0;
        var norm2_sq: f64 = 0.0;
        var l2_dist_sq: f64 = 0.0;
        var sum_c: f64 = 0.0;
        var sum_p: f64 = 0.0;
        let n = curr_avg.len;
        var valid_n = 0;
        // Sums for Means
        for i in n {
            let c_val: f64 = curr_avg[i];
            let p_val: f64 = prev_avg[i];
            if is_finite(c_val) && is_finite(p_val) {
                sum_c += c_val;
                sum_p += p_val;
                valid_n++;
            }
        }
        if valid_n == 0 { continue; }
        let nd = valid_n as! f64;
        let mean_c = sum_c / nd;
        let mean_p = sum_p / nd;
        var cov_sum: f64 = 0.0;
        var var_c_sum: f64 = 0.0;
        var var_p_sum: f64 = 0.0;
        // Metrics
        for i in n {
            let c_val: f64 = curr_avg[i];
            let p_val: f64 = prev_avg[i];
            if !is_finite(c_val) || !is_finite(p_val) { continue; }
            // Cosine Similarity & L2 Distance
            dot_prod += c_val * p_val;
            norm1_sq += c_val * c_val;
            norm2_sq += p_val * p_val;
            let diff = c_val - p_val;
            l2_dist_sq += diff * diff;
            // Pearson (Centered stats)
            let dc = c_val - mean_c;
            let dp = p_val - mean_p;
            cov_sum += dc * dp;
            var_c_sum += dc * dc;
            var_p_sum += dp * dp;
        }
        tstats[k].n_features = valid_n;
        tstats[k].dot_prod = dot_prod;
        tstats[k].norm1_sq = norm1_sq;
        tstats[k].norm2_sq = norm2_sq;
        tstats[k].cov_sum = cov_sum;
        tstats[k].var_c_sum = var_c_sum;
        tstats[k].var_p_sum = var_p_sum;
        tstats[k].l2_dist_sq = l2_dist_sq;
        tstats[k].l2_dist = sqrt(l2_dist_sq) as! f32;
        if valid_n > 1 { tstats[k].covariance = (cov_sum / nd) as! f32; }
        if norm1_sq > 0.0 && norm2_sq > 0.0 {
            tstats[k].cossim = clamp1((dot_prod / (sqrt(norm1_sq) * sqrt(norm2_sq))) as! f32);
        } else {
            tstats[k].cossim = if norm1_sq == 0.0 && norm2_sq == 0.0 { fnan } else { 0.0 };
        }
        if var_c_sum > 0.0 && var_p_sum > 0.0 {
            tstats[k].pearson = clamp1((cov_sum / (sqrt(var_c_sum) * sqrt(var_p_sum))) as! f32);
        } else {
            tstats[k].pearson = if var_c_sum == 0.0 && var_p_sum == 0.0 { fnan } else { 0.0 };
        }
        let prev_sum = tstats[pk].sum;
        let prev_elements = tstats[pk].elements;
        if prev_sum > tiny {
            let cur = tstats[k];
            tstats[k].gain = (sqrt(cur.sum / cur.elements) / sqrt(prev_sum / prev_elements)) as! f32;
            tstats[k].sum_prev = prev_sum;
            tstats[k].elements_prev = prev_elements;
        } else {
            tstats[k].gain = if tstats[k].sum <= tiny { 1.0 } else { fnan };
        }
    }
}

//
// Loading (IMatrixCollector::load_imatrix)
//

fn load_imatrix(file_name: const u8[:]) -> bool {
    imatrix::reset();
    if !imatrix::load(file_name) { return false; }
    let is_legacy = imatrix::is_legacy;
    if imatrix::n_layer_nextn > 0 {
        if n_layer_nextn == 0 { n_layer_nextn = imatrix::n_layer_nextn; }
        else if n_layer_nextn != imatrix::n_layer_nextn {
            log_wrn(str("load_imatrix: NextN layer count mismatch in ", file_name, ": ", imatrix::n_layer_nextn, " != ",
                        n_layer_nextn, ", using ", n_layer_nextn, "\n"));
        }
    }
    if !is_legacy && imatrix::chunk_size > 0 {
        if chunk_size_loaded == 0 { chunk_size_loaded = imatrix::chunk_size; }
        else if chunk_size_loaded != imatrix::chunk_size {
            log_wrn(str("load_imatrix: chunk size mismatch in ", file_name, ": ", imatrix::chunk_size, " != ",
                        chunk_size_loaded, ", using ", chunk_size_loaded, "\n"));
        }
    }
    let chunk_size = e_chunk_size();
    for le in imatrix::entries {
        let e = entry(imatrix::entry_name(le));
        let sums = imatrix::entry_sums(le);
        let lcounts = imatrix::entry_counts(le);
        if is_legacy {
            if stats[e].n_vals == 0 {
                set_vals(e, sums.len);
                resize_counts(e, 1, 0);
            }
            for j in sums.len { vals[stats[e].vals_from + j] += sums[j] * chunk_size; }
            for j in stats[e].n_cnt { cnts[stats[e].cnt_from + j] += lcounts[0] * chunk_size; }
            stats[e].n_acts = 0;
        } else {
            // GGUF format: raw sums and counts, accumulate directly
            let lacts = imatrix::entry_acts(le);
            let nval = sums.len;
            let ncounts = lcounts.len;
            let nact = lacts.len;
            let first_contribution = stats[e].n_vals == 0;
            if stats[e].n_vals == 0 { set_vals(e, nval); }
            else if nval != stats[e].n_vals {
                log_err(str("load_imatrix: mismatched sums size for ", sname(e), ": ", nval, " != ", stats[e].n_vals, "\n"));
                return false;
            }
            if stats[e].n_cnt == 0 { resize_counts(e, ncounts, 0); }
            else if stats[e].n_cnt == 1 && ncounts > 1 { resize_counts(e, ncounts, count(e, 0)); }
            else if ncounts != stats[e].n_cnt {
                log_err(str("load_imatrix: mismatched counts size for ", sname(e), ": ", ncounts, " != ", stats[e].n_cnt, "\n"));
                return false;
            }
            for j in nval { vals[stats[e].vals_from + j] += sums[j]; }
            for j in ncounts { cnts[stats[e].cnt_from + j] += lcounts[j]; }
            if nact > 0 && (first_contribution || stats[e].n_acts > 0) {
                if nact != nval {
                    log_err(str("load_imatrix: mismatched activations size for ", sname(e), ": ", nact, " != ", nval, "\n"));
                    return false;
                }
                if stats[e].n_acts == 0 { set_acts(e, nact); }
                else if nact != stats[e].n_acts {
                    log_err(str("load_imatrix: mismatched activations size for ", sname(e), ": ", nact, " != ", stats[e].n_acts, "\n"));
                    return false;
                }
                for j in nact { acts[stats[e].acts_from + j] += lacts[j]; }
            } else {
                stats[e].n_acts = 0;
            }
        }
    }
    datasets.append(imatrix::datasets);
    // Calculate the last chunk count
    var max_count = 0;
    for i in stats.len {
        for k in stats[i].n_cnt { max_count = max(max_count, count(i, k)); }
    }
    last_chunk = rows_to_chunks(max_count, chunk_size);
    return true;
}

//
// show_statistics
//

struct LayerStats { layer: i64, layer_sum: f32, n: i64 }

fn blk_of(ts: i64, lay: const u8[:], output: i64, other: i64) -> i64 {
    var ok = false;
    let blk = stoi(lay, ok);
    if ok { return blk; }
    return if find_sub(tname(ts), "output") >= 0 { output } else { other };
}

fn fmt_or(out: u8[>..]&, w: i64, p: i64, v: f64) { fmt_f(out, w, p, v); }

fn map_get(m: LayerStats[>..]&, layer: i64) -> i64 {
    for x, k in m { if x.layer == layer { return k; } }
    var at = m.len;
    for x, k in m { if x.layer > layer { at = k; break; } }
    m.push(LayerStats { layer: 0, layer_sum: 0.0, n: 0 });
    var k = m.len - 1;
    while k > at { m[k] = m[k - 1]; k--; }
    m[at] = LayerStats { layer: layer, layer_sum: 0.0, n: 0 };
    return at;
}

struct LayerAgg {
    layer: i64,
    sum_dot_prod: f64, sum_norm1_sq: f64, sum_norm2_sq: f64, sum_l2_dist_sq: f64,
    sum_cov: f64, sum_var_c: f64, sum_var_p: f64,
    sum_energy_curr: f64, sum_energy_prev: f64,
    sum_elements_curr: i64, sum_elements_prev: i64, sum_n_features: i64,
    n_tensors: i64,
}

struct LayerOut { layer: i64, cossim: f32, l2_dist: f32, pearson: f32, covariance: f32, gain: f32 }

fn compute_layer_statistics(order: const i64[:], out: LayerOut[>..]&) {
    let fnan = nan_f();
    var laggr: LayerAgg[>..] = [];
    var lay: u8[>..] = [];
    var dummy: u8[>..] = [];
    for k in order {
        let ts = tstats[k];
        process_tensor_name(tname(k), lay, dummy);
        var ok = false;
        var blk = stoi(lay, ok);
        if !ok { blk = -1; }
        if blk <= 0 { continue; }
        if ts.norm1_sq == 0.0 && ts.norm2_sq == 0.0 && ts.l2_dist_sq == 0.0 { continue; }
        var a = -1;
        for x, j in laggr { if x.layer == blk { a = j; } }
        if a < 0 {
            var at = laggr.len;
            for x, j in laggr { if x.layer > blk { at = j; break; } }
            laggr.push(LayerAgg { layer: 0, sum_dot_prod: 0.0, sum_norm1_sq: 0.0, sum_norm2_sq: 0.0, sum_l2_dist_sq: 0.0,
                                  sum_cov: 0.0, sum_var_c: 0.0, sum_var_p: 0.0, sum_energy_curr: 0.0, sum_energy_prev: 0.0,
                                  sum_elements_curr: 0, sum_elements_prev: 0, sum_n_features: 0, n_tensors: 0 });
            var j = laggr.len - 1;
            while j > at { laggr[j] = laggr[j - 1]; j--; }
            laggr[at] = LayerAgg { layer: blk, sum_dot_prod: 0.0, sum_norm1_sq: 0.0, sum_norm2_sq: 0.0, sum_l2_dist_sq: 0.0,
                                   sum_cov: 0.0, sum_var_c: 0.0, sum_var_p: 0.0, sum_energy_curr: 0.0, sum_energy_prev: 0.0,
                                   sum_elements_curr: 0, sum_elements_prev: 0, sum_n_features: 0, n_tensors: 0 };
            a = at;
        }
        laggr[a].sum_dot_prod += ts.dot_prod;
        laggr[a].sum_norm1_sq += ts.norm1_sq;
        laggr[a].sum_norm2_sq += ts.norm2_sq;
        laggr[a].sum_l2_dist_sq += ts.l2_dist_sq;
        laggr[a].sum_cov += ts.cov_sum;
        laggr[a].sum_var_c += ts.var_c_sum;
        laggr[a].sum_var_p += ts.var_p_sum;
        laggr[a].n_tensors += 1;
        if ts.n_features > 0 { laggr[a].sum_n_features += ts.n_features; }
        // skip tensors with no match in a previous layer
        if ts.elements_prev > 0 {
            laggr[a].sum_energy_curr += ts.sum;
            laggr[a].sum_energy_prev += ts.sum_prev;
            laggr[a].sum_elements_curr += ts.elements;
            laggr[a].sum_elements_prev += ts.elements_prev;
        }
    }
    for agg in laggr {
        if agg.n_tensors == 0 { continue; }
        var cossim: f32 = 0.0;
        if agg.sum_norm1_sq > 0.0 && agg.sum_norm2_sq > 0.0 {
            cossim = clamp1((agg.sum_dot_prod / (sqrt(agg.sum_norm1_sq) * sqrt(agg.sum_norm2_sq))) as! f32);
        } else if agg.sum_norm1_sq == 0.0 && agg.sum_norm2_sq == 0.0 {
            cossim = fnan;
        }
        var gain = fnan;
        if agg.sum_elements_curr > 0 && agg.sum_elements_prev > 0 && agg.sum_energy_prev > 0.0 {
            let rms_curr = sqrt(agg.sum_energy_curr / agg.sum_elements_curr);
            let rms_prev = sqrt(agg.sum_energy_prev / agg.sum_elements_prev);
            gain = (rms_curr / rms_prev) as! f32;
        }
        let cov = if agg.sum_n_features > 0 { (agg.sum_cov / agg.sum_n_features) as! f32 } else { fnan };
        var pearson: f32 = 0.0;
        if agg.sum_var_c > 0.0 && agg.sum_var_p > 0.0 {
            pearson = clamp1((agg.sum_cov / (sqrt(agg.sum_var_c) * sqrt(agg.sum_var_p))) as! f32);
        } else if agg.sum_var_c == 0.0 && agg.sum_var_p == 0.0 {
            pearson = fnan;
        }
        out.push(LayerOut { layer: agg.layer, cossim: cossim, l2_dist: sqrt(agg.sum_l2_dist_sq) as! f32,
                            pearson: pearson, covariance: cov, gain: gain });
    }
}

fn label_fmt(s: const u8[:], w: i64) -> u8[>..] {
    if s.len <= w { return str(s); }
    return str("..", s[s.len - (w - 2)..]);
}

fn show_statistics(p: arg::Params&) -> bool {
    let fnan = nan_f();
    set_params(p);
    guard p.in_files.len > 0 else { return false; }
    var in0_end = 0;
    while p.in_files[in0_end] != 0 { in0_end++; }
    let in0 = p.in_files[..in0_end];
    // Load and process data
    if !load_imatrix(in0) { return false; }
    clear_tstats();
    for i in table_order() { compute_vector_statistics(i); }
    if tstats.len == 0 { return false; }
    var n_legacy = 0;
    for ts in tstats { if ts.legacy { n_legacy++; } }
    if n_legacy > 0 && n_legacy < tstats.len {
        log_wrn(str("show_statistics: ", n_legacy, " of ", tstats.len, " tensors have no activation data, using the legacy layout\n"));
    }
    let legacy = n_legacy > 0;
    let nextn_start = nextn_layer_start(n_layer_nextn);
    compute_tensor_statistics(nextn_start);

    // Sorting logic (Layer index -> Tensor Name)
    var order: i64[>..] = [];
    var lay_of: i64[>..] = [];
    var nm_from: i64[>..] = [];
    var nm_to: i64[>..] = [];
    var nms: u8[>..] = [];
    var lay: u8[>..] = [];
    var nm: u8[>..] = [];
    for k in tstats.len {
        process_tensor_name(tname(k), lay, nm);
        order.push(k);
        lay_of.push(blk_of(k, lay, INT_MAX, INT_MAX - 1));
        nm_from.push(nms.len);
        nms.append(nm);
        nm_to.push(nms.len);
    }
    sort(order) { a, b =>
        if lay_of[a] != lay_of[b] { lay_of[a] < lay_of[b] }
        else { compare(nms[nm_from[a]..nm_to[a]], nms[nm_from[b]..nm_to[b]]) < 0 }
    };

    var ls: LayerStats[>..] = [];
    let w_lay = 6;
    let w_nam = 40;    // Should be wide enough for most tensor names
    let sep = " | ";
    var line: u8[>..] = [];
    format(line, "\nComputing tensor statistics for ", in0, " (", tstats.len, " tensors)\n");
    log_out(line);

    line.clear();
    line.push('\n');
    pad_left(line, "Layer", w_lay);
    line.append(sep);
    pad_right(line, "Tensor", w_nam);
    line.append(sep);
    pad_left(line, "Mean", 10);
    pad_left(line, "StdDev", 10);
    pad_left(line, "Skew", 12);
    pad_left(line, "Kurt", 12);
    pad_left(line, "H Norm", 9);
    line.append(sep);
    pad_left(line, "∑ E[A²]", 17);
    pad_left(line, "Gain", 8);
    line.append(sep);
    if !legacy { pad_left(line, "L2 Dist", 12); }
    pad_left(line, "PCC", 10);
    pad_left(line, "Cov", 10);
    line.push('\n');
    for _ in if legacy { 153 } else { 165 } { line.push('-'); }
    line.push('\n');
    log_out(line);

    // Tensor Statistics
    for k in order {
        let ts = tstats[k];
        process_tensor_name(tname(k), lay, nm);
        let h_norm: f32 = if ts.elements > 1 { let h: f32 = 100.0; h * (ts.entropy / log2f(ts.elements)) } else { fnan };
        let blk = blk_of(k, lay, INT_MAX, -1);
        let label = layer_label(blk, nextn_start);
        line.clear();
        pad_left(line, label, w_lay);
        line.append(sep);
        pad_right(line, label_fmt(tname(k), w_nam), w_nam);
        line.append(sep);
        fmt_f(line, 10, 4, ts.mean);
        fmt_f(line, 10, 4, ts.std_deviation);
        fmt_f(line, 12, 4, ts.skewness);
        fmt_f(line, 12, 4, ts.kurtosis);
        fmt_f(line, 8, 2, h_norm);
        line.push('%');
        line.append(sep);
        fmt_f(line, 14, 4, ts.sum);
        fmt_f(line, 8, 2, ts.gain);
        line.append(sep);
        if !legacy { fmt_f(line, 12, 4, ts.l2_dist); }
        fmt_f(line, 10, 4, ts.pearson);
        fmt_f(line, 10, 4, ts.covariance);
        line.push('\n');
        log_out(line);
        // Aggregate Layer Stats
        let l = map_get(ls, blk);
        ls[l].layer_sum = (ls[l].layer_sum + ts.sum) as! f32;
        ls[l].n = (ls[l].n + ts.elements) & 0xFFFFFFFF;
        if ls[l].n >= 2147483648 { ls[l].n -= 4294967296; }
    }

    // Layer Statistics
    var lstats: LayerOut[>..] = [];
    compute_layer_statistics(order, lstats);
    var layers = 0;
    var trunk_layers = 0;
    var mn = INT_MAX;
    var mx = -1;
    for x in ls {
        if x.layer >= 0 && x.layer < 9999 && x.n > 0 {
            layers++;
            if x.layer < nextn_start {
                trunk_layers++;
                mn = min(x.layer, mn);
                mx = max(x.layer, mx);
            }
        }
    }
    if trunk_layers > 0 {
        let expected = mx - mn + 1;
        if trunk_layers != expected {
            log_wrn(str("\nshow_statistics: layer sequence gap detected (found ", trunk_layers, " layers in range ", mn, "-", mx,
                        ", expected ", expected, "); layer statistics will not be shown\n"));
            return false;
        }
    }
    line.clear();
    format(line, "\nComputing layer statistics for ", in0, " (", layers, " layers)\n\n");
    pad_left(line, "Layer", w_lay);
    line.append(sep);
    pad_left(line, "∑ E[A²]", 17);
    pad_left(line, "Gain", 8);
    line.append(sep);
    if !legacy { pad_left(line, "L2 Dist", 12); }
    pad_left(line, "CosSim", 9);
    pad_left(line, "PCC", 9);
    pad_left(line, "Cov", 12);
    line.push('\n');
    for _ in if legacy { 64 } else { 76 } { line.push('-'); }
    line.push('\n');
    log_out(line);

    for x in ls {
        if x.layer < 0 || x.n == 0 { continue; }
        var lgn = fnan;
        var ll2 = fnan;
        var lcs = fnan;
        var lpc = fnan;
        var lcv = fnan;
        if x.layer != 0 && x.layer != INT_MAX {
            for o in lstats {
                if o.layer == x.layer { lgn = o.gain; ll2 = o.l2_dist; lcs = o.cossim; lpc = o.pearson; lcv = o.covariance; }
            }
        }
        line.clear();
        pad_left(line, layer_label(x.layer, nextn_start), w_lay);
        line.append(sep);
        fmt_f(line, 14, 4, x.layer_sum);
        fmt_f(line, 8, 2, lgn);
        line.append(sep);
        if !legacy { fmt_f(line, 12, 4, ll2); }
        fmt_f(line, 9, 4, lcs);
        fmt_f(line, 9, 4, lpc);
        fmt_f(line, 12, 4, lcv);
        line.push('\n');
        log_out(line);
    }
    log_out("\n");
    return true;
}

//
// compute_imatrix
//

// log_softmax of tokens[i + 1] from one row of logits.
fn log_softmax(logits: const f32[:], tok: i32) -> f64 {
    var max_logit = logits[0];
    for l in logits { max_logit = max(max_logit, l); }
    var sum_exp: f64 = 0.0;
    for l in logits { sum_exp += exp(l - max_logit); }
    return (logits[tok] - max_logit) - log(sum_exp);
}

struct Row { i: i32, tok: i32, logits: f32[] }    // i == -1: no more work
struct Score { i: i32, nll: f64 }

thread_fn scorer() {
    loop {
        let r = qget<Row>();
        guard r.i >= 0 else { break; }
        qput(Score { i: r.i, nll: -log_softmax(r.logits, r.tok) });
    }
}

fn compute_imatrix(c: context::Context&, m: model::Model&, p: arg::Params&, n_ctx: i64) -> bool {
    let add_bos = vocab::add_bos;
    assert(!vocab::add_eos);
    let t1 = clock();
    log_inf("compute_imatrix: tokenizing the input ..\n");
    var tokens: i32[>..] = [];
    vocab::tokenize(p.prompt, true, p.parse_special, tokens);
    var gb: u8[64] = [0; 64];
    let gn = number::c_fmt_g(gb[..], (clock() - t1) * 1000.0);
    log_inf(str("compute_imatrix: tokenization took ", gb[..gn], " ms\n"));
    if p.i_chunk > 0 {
        if (p.i_chunk + 2) * n_ctx >= tokens.len {
            log_err(str("compute_imatrix: there will be not enough tokens left after removing ", p.i_chunk, " chunks\n"));
            return false;
        }
        log_inf(str("compute_imatrix: removing initial ", p.i_chunk, " chunks (", p.i_chunk * n_ctx, " tokens)\n"));
        var rest: i32[>..] = [];
        rest.append(tokens[p.i_chunk * n_ctx..]);
        tokens.clear();
        tokens.append(rest);
    }
    if tokens.len < 2 * n_ctx {
        log_err(str("compute_imatrix: you need at least ", 2 * n_ctx, " tokens for a context of ", n_ctx, " tokens\n"));
        log_err(str("compute_imatrix: the data file you provided tokenizes to only ", tokens.len, " tokens\n"));
        return false;
    }
    let n_chunk_max = tokens.len / n_ctx;
    let n_chunk = if p.n_chunks < 0 { n_chunk_max } else { min(p.n_chunks, n_chunk_max) };
    let n_vocab = vocab::n_tokens();
    let n_batch = p.n_batch;
    var count = 0;
    var nll: f64 = 0.0;
    var nll2: f64 = 0.0;
    let num_batches = (n_ctx + n_batch - 1) / n_batch;
    let n_seq = max(1, n_batch / n_ctx);
    assert(n_batch < n_ctx || n_batch % n_ctx == 0);
    assert(p.n_ctx == n_seq * n_ctx);
    log_inf(str("compute_imatrix: computing over ", n_chunk, " chunks, n_ctx=", n_ctx, ", batch_size=", n_batch, ", n_seq=", n_seq, "\n"));

    var workers: i64[>..] = [];
    if p.compute_ppl { for w in max(1, hardware_threads()) { workers.push(thread_spawn(scorer)); } }
    var logits: f32[>..] = [];
    var all_logits: f32[>..] = [];
    var batch: i32[>..] = [];
    var pos: i64[>..] = [];
    var seqs: u64[>..] = [];
    var outputs: i32[>..] = [];
    var nlls: f64[>..] = [];
    var line: u8[>..] = [];
    var i = 0;
    while i < n_chunk {
        let start = i * n_ctx;
        let end = start + n_ctx;
        let n_seq_batch = min(n_seq, n_chunk - i);
        let t_start = clock();
        // clear the KV cache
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
                    // add BOS token for the first batch of each chunk
                    let tok = if add_bos && j == 0 && k == 0 { vocab::special_bos_id } else { tokens[seq_start + k] };
                    // NOTE: specifying all logits to get activations for the output.weight tensor
                    //       and also for the perplexity calculation.
                    outputs.push(batch.len as i32);
                    batch.push(tok);
                    pos.push(j * n_batch + k);
                    seqs.push((1 as u64) << seq);
                }
            }
            context::decode_seqs(c, m, batch, pos, seqs, logits, outputs, c.n_ubatch);
            flush_saves();
            if p.compute_ppl && num_batches > 1 { all_logits.append(logits[..batch_size * n_vocab]); }
        }
        if i == 0 {
            let t_total = (clock() - t_start) as! f32;
            line.clear();
            line.append("compute_imatrix: ");
            fmt_f(line, 0, 2, t_total);
            line.append(" seconds per pass - ETA ");
            log_inf(line);
            var total_seconds = (t_total * n_chunk / n_seq) as! i64;
            line.clear();
            if total_seconds >= 60 * 60 {
                format(line, total_seconds / (60 * 60), " hours ");
                total_seconds = total_seconds % (60 * 60);
            }
            fmt_f(line, 0, 2, total_seconds / 60.0);
            line.append(" minutes\n");
            log_out(line);
        }
        if p.compute_ppl {
            let first = n_ctx / 2;
            for seq in n_seq_batch {
                let base = if num_batches > 1 { 0 } else { seq * n_ctx * n_vocab };
                let n_rows = n_ctx - 1 - first;
                for t in n_rows {
                    let at = base + (first + t) * n_vocab;
                    let row = if num_batches > 1 { all_logits[at..at + n_vocab] } else { logits[at..at + n_vocab] };
                    qput(Row { i: t as i32, tok: tokens[start + seq * n_ctx + first + t + 1], logits: row });
                }
                nlls.clear();
                nlls.resize(n_rows, 0.0);
                for _ in n_rows {
                    let s = qget<Score>();
                    nlls[s.i] = s.nll;
                }
                for v in nlls {
                    nll += v;
                    nll2 += v * v;
                }
                count += n_ctx - first - 1;
                line.clear();
                format(line, "[", i + seq + 1, "]");
                fmt_f(line, 0, 4, exp(nll / count));
                line.push(',');
                log_out(line);
            }
            flush_stdout();
        }
        i += n_seq;
    }
    log_out("\n");
    for w in workers { qput(Row { i: -1, tok: 0, logits: [] }); }
    for w in workers { thread_wait(w); }
    if p.compute_ppl {
        nll2 /= count;
        nll /= count;
        let ppl = exp(nll);
        nll2 -= nll * nll;
        if nll2 > 0.0 {
            nll2 = sqrt(nll2 / (count - 1));
            line.clear();
            line.append("Final estimate: PPL = ");
            fmt_f(line, 0, 4, ppl);
            line.append(" +/- ");
            fmt_f(line, 0, 5, nll2 * ppl);
            line.push('\n');
            log_out(line);
        } else {
            log_out("Unexpected negative standard deviation of log(prob)\n");
        }
    }
    return true;
}

// model_read_file_shape: whether the file has the trunk's layers and NextN ones.
fn read_shape(path: const u8[:], has_trunk: bool&, has_nextn: bool&, n_nextn_layers: i64&) {
    has_trunk = false;
    has_nextn = false;
    n_nextn_layers = 0;
    let meta = gguf::init_from_file(path);
    guard meta.p != 0 else { return; }
    let ak = gguf::find_key(meta, "general.architecture");
    if ak >= 0 && gguf::get_kv_type(meta, ak) == gguf::STRING {
        var arch: u8[>..] = [];
        gguf::get_val_str(meta, ak, arch);
        let nk = gguf::find_key(meta, str(arch, ".nextn_predict_layers"));
        if nk >= 0 && gguf::get_kv_type(meta, nk) == gguf::UINT32 { n_nextn_layers = gguf::get_val_u32(meta, nk); }
    }
    var name: u8[>..] = [];
    for i in gguf::get_n_tensors(meta) {
        name.clear();
        gguf::get_tensor_name(meta, i, name);
        if find_sub(name, ".nextn.") >= 0 { has_nextn = true; }
        else if starts_with(name, "blk.0.") { has_trunk = true; }
    }
    gguf::free(meta);
}

fn main() {
    let args = console::utf8_args();
    arg::params.out_file.clear();
    arg::params.out_file.append("imatrix.gguf");
    arg::params.n_ctx = 512;
    arg::params.escape = false;
    arg::usage_text.append(usage_text(args[0]));
    if !arg::parse(args, arg::Example.Imatrix) { exit(1); }
    var p = arg::params;

    // set_params before show_statistics so load_imatrix has valid n_ctx/n_parallel
    set_params(p);
    if p.show_statistics {
        if !show_statistics(p) { exit(1); }
        exit(0);
    }
    let n_ctx = p.n_ctx;
    if n_ctx <= 0 {
        log_err("main: imatrix tool requires '--ctx-size' > 0\n");
        exit(1);
    }
    let n_seq = max(1, p.n_batch / n_ctx);
    let n_kv = n_seq * n_ctx;
    if p.load_mtp && n_seq > 1 {
        log_err(str("main: '--nextn' and '--model-draft' need a single sequence per batch, set '--batch-size' to at most '--ctx-size' (", n_ctx, ")\n"));
        exit(1);
    }
    p.n_parallel = n_seq;
    p.n_ctx = n_kv;
    p.n_batch = min(p.n_batch, n_kv);
    set_params(p);

    var start = 0;
    for ch, k in p.in_files {
        if ch != 0 { continue; }
        let in_file = p.in_files[start..k];
        log_inf(str("main : loading imatrix from '", in_file, "'\n"));
        if !load_imatrix(in_file) {
            log_err(str("main : failed to load ", in_file, "\n"));
            exit(1);
        }
        start = k + 1;
    }
    if p.prompt.len == 0 {
        log_inf("No prompt provided; combining precomputed matrices only.\n");
        if p.in_files.len == 0 {
            log_err("Error: No prompt provided and no precomputed matrices (--in-file) to combine.\n");
            exit(1);
        }
        var n_in = 0;
        for ch in p.in_files { if ch == 0 { n_in++; } }
        if n_in == 1 { log_inf(str("main : saving imatrix to '", p.out_file, "'\n")); }
        else { log_inf(str("main : saving combined imatrix to '", p.out_file, "'\n")); }
        save_imatrix(-1);
        exit(0);
    }

    var has_trunk = false;
    var has_nextn = false;
    var n_nextn_layers = 0;
    read_shape(p.model_path, has_trunk, has_nextn, n_nextn_layers);
    if !has_trunk && (n_nextn_layers > 0 || has_nextn) {
        log_err(str("main: '", p.model_path, "' is a NextN draft, use with --model-draft/-md\n"));
        exit(1);
    }

    var m = model::Model { .. };
    model::n_gpu_layers = p.n_gpu_layers;
    // the port keeps one sequence in a recurrent model's cache, and in T5's
    // (the model measured, before the context is fitted to it)
    if p.n_parallel > 1 {
        var peek = model::Model { .. };
        fit::load_measured(peek, p.model_path);
        let one_seq = context::any_recurrent(peek) || peek.hp.arch == model::Arch.T5;
        model::free(peek);
        if one_seq {
            log_err(str("main: this model's cache holds one sequence here: set '--batch-size' to at most '--ctx-size' (", n_ctx, ")\n"));
            exit(1);
        }
    }
    let n_threads = if p.n_threads > 0 { p.n_threads as! i32 } else { llama::default_threads() };   // postprocess_cpu_params
    var c = context::Context { n_threads: n_threads, .. };
    arg::context_flash_attn(c);
    c.unified = p.kv_unified;
    c.n_seq_max = p.n_parallel;
    c.n_ubatch = min(p.n_ubatch, p.n_batch);
    c.cpu_sched = true;
    let n_ctx_fit = fit::apply(c, p.model_path, p.n_ctx);
    model::load(m, p.model_path);
    // the LoRA adapters, before the context (common_init_result): without them, no context
    if !adapters::load(m) {
        adapters::no_context();
        write_stderr("main : failed to init\n");
        exit(1);
    }
    context::init(c, m, n_ctx_fit);
    // the control vectors (common_init_from_params), without them if they cannot be, nor the adapters
    if cvec::apply(m) { adapters::apply(); }
    // pass the callback to the backend scheduler
    // it will be executed for each node during the graph computation
    eval_hook::set(c.sched);
    let n_ctx_train = m.hp.n_ctx_train as i64;
    if p.n_ctx > n_ctx_train {
        log_wrn(str("main: model was trained on only ", n_ctx_train, " context tokens (", p.n_ctx, " specified)\n"));
    }
    if p.load_mtp {
        if n_nextn_layers == 0 {
            log_wrn("main: the model has no NextN layers, '--nextn' has no effect\n");
        } else {
            log_err("main: NextN layers: not ported\n");
            exit(1);
        }
    }
    if !compute_imatrix(c, m, p, n_ctx) { exit(1); }
    save_imatrix(-1);
    log_out("\n");
}
