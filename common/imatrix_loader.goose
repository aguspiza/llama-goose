// An importance matrix (common_imatrix), from llama-imatrix's GGUF file or
// the legacy .dat one: for each tensor (by name, as a std::map orders them)
// the sums of the squared activations, the counts, and, when saved, the
// sums of the activations and their statistics.
// port-of: common/imatrix-loader.cpp, common/imatrix-loader.h
import std;
import os;
import binary;
import ggml from "../ggml";
import ggml.gguf;
namespace imatrix;

// An entry: its parts of the arrays below, [from, to).
struct Entry {
    name_from: i64, name_to: i64,
    sums_from: i64, sums_to: i64,
    counts_from: i64, counts_to: i64,
    acts_from: i64, acts_to: i64,
    stats_from: i64, stats_to: i64,
}

var names: u8[>..] = [];
var sums: f32[>..] = [];
var counts: i64[>..] = [];
var acts: f32[>..] = [];
var stats: f32[>..] = [];
var entries: Entry[>..] = [];
var datasets: u8[>..] = [];       // each ended by a NUL
var stats_schema: u8[>..] = [];   // each ended by a NUL
var chunk_count: i64 = 0;
var chunk_size: i64 = 0;
var n_layer_nextn: i64 = 0;
var is_legacy = false;
var has_metadata = false;

// Empty, for the next file.
fn reset() {
    names.clear();
    sums.clear();
    counts.clear();
    acts.clear();
    stats.clear();
    entries.clear();
    datasets.clear();
    stats_schema.clear();
    chunk_count = 0;
    chunk_size = 0;
    n_layer_nextn = 0;
    is_legacy = false;
    has_metadata = false;
}

fn entry_name(e: Entry) -> const u8[:] { names[e.name_from..e.name_to] }
fn entry_sums(e: Entry) -> const f32[:] { sums[e.sums_from..e.sums_to] }
fn entry_counts(e: Entry) -> const i64[:] { counts[e.counts_from..e.counts_to] }
fn entry_acts(e: Entry) -> const f32[:] { acts[e.acts_from..e.acts_to] }
fn entry_stats(e: Entry) -> const f32[:] { stats[e.stats_from..e.stats_to] }

fn log_err(s: const u8[:]) { write_stderr(s); }

fn load_legacy(fname: const u8[:]) -> bool {
    var data: u8[>..] = [];
    if !read_file(fname, data) {
        log_err(str("common_imatrix_load_legacy: failed to open ", fname, "\n"));
        return false;
    }
    var at = 0;
    fn i32_at(ok: bool&) -> i64 {
        let v, good = binary::read_i32le(data, at);
        if !good { ok = false; return 0; }
        at += 4;
        return v;
    }
    var ok = true;
    let n_entries = i32_at(ok);
    if !ok || n_entries < 1 {
        log_err(str("common_imatrix_load_legacy: no data in file ", fname, "\n"));
        return false;
    }
    for i in n_entries {
        let len = i32_at(ok);
        if !ok || len < 0 || at + len > data.len {
            log_err(str("common_imatrix_load_legacy: failed reading name for entry ", i + 1, " from ", fname, "\n"));
            return false;
        }
        // the name up to its first NUL, as std::string{ char* } reads it
        var name_end = at;
        while name_end < at + len && data[name_end] != 0 { name_end++; }
        let name_from = names.len;
        names.append(data[at..name_end]);
        at += len;
        let ncall = i32_at(ok);
        let nval = i32_at(ok);
        if !ok || nval < 1 {
            log_err(str("common_imatrix_load_legacy: failed reading number of values for entry ", i, "\n"));
            return false;
        }
        if at + nval * 4 > data.len {
            log_err(str("common_imatrix_load_legacy: failed reading data for entry ", i, "\n"));
            return false;
        }
        let sums_from = sums.len;
        for k in nval {
            let v, _ = binary::read_f32le(data, at + 4 * k);
            sums.push(v);
        }
        at += nval * 4;
        let counts_from = counts.len;
        counts.push(ncall);
        entries.push(Entry { name_from: name_from, name_to: names.len, sums_from: sums_from, sums_to: sums.len,
                             counts_from: counts_from, counts_to: counts.len, acts_from: 0, acts_to: 0, stats_from: 0, stats_to: 0 });
    }
    // the trailing chunk count and dataset name are optional
    if at < data.len {
        var ok2 = true;
        chunk_count = i32_at(ok2);
        if ok2 {
            let len = i32_at(ok2);
            if ok2 && len > 0 && at + len <= data.len {
                var e = at;
                while e < at + len && data[e] != 0 { e++; }
                datasets.append(data[at..e]);
                datasets.push(0);
            }
        }
    }
    chunk_size = 0;
    is_legacy = true;
    sort_entries();
    return true;
}

// the entries by name, as common_imatrix's std::map has them
fn sort_entries() {
    sort(entries) { a, b => compare(names[a.name_from..a.name_to], names[b.name_from..b.name_to]) < 0 };
}

fn ends_with(s: const u8[:], suffix: const u8[:]) -> bool { s.len >= suffix.len && s[s.len - suffix.len..] == suffix }

// common_imatrix_load
fn load(fname: const u8[:]) -> bool {
    var ctx = ggml::Ctx { p: 0 };
    let meta = gguf::init_with_tensors(fname, false, ctx);
    if meta.p == 0 { return load_legacy(fname); }
    let n_entries = gguf::get_n_tensors(meta);
    if n_entries < 1 {
        log_err(str("common_imatrix_load: no data in file ", fname, "\n"));
        return false;
    }
    let datasets_key = gguf::find_key(meta, "imatrix.datasets");
    let chunk_count_key = gguf::find_key(meta, "imatrix.chunk_count");
    let chunk_size_key = gguf::find_key(meta, "imatrix.chunk_size");
    let nextn_key = gguf::find_key(meta, "imatrix.n_layer_nextn");
    if datasets_key != -1 && gguf::get_kv_type(meta, datasets_key) == gguf::ARRAY && gguf::get_arr_type(meta, datasets_key) == gguf::STRING {
        for i in gguf::get_arr_n(meta, datasets_key) {
            gguf::get_arr_str(meta, datasets_key, i, datasets);
            datasets.push(0);
        }
    }
    has_metadata = datasets_key != -1 && chunk_count_key != -1 && chunk_size_key != -1;
    chunk_count = if chunk_count_key != -1 { gguf::get_val_u32(meta, chunk_count_key) } else { 0 };
    chunk_size = if chunk_size_key != -1 { gguf::get_val_u32(meta, chunk_size_key) } else { 0 };
    n_layer_nextn = if nextn_key != -1 { gguf::get_val_u32(meta, nextn_key) } else { 0 };
    let schema_idx = gguf::find_key(meta, "imatrix.stats_schema");
    if schema_idx != -1 && gguf::get_kv_type(meta, schema_idx) == gguf::ARRAY && gguf::get_arr_type(meta, schema_idx) == gguf::STRING {
        for i in gguf::get_arr_n(meta, schema_idx) {
            gguf::get_arr_str(meta, schema_idx, i, stats_schema);
            stats_schema.push(0);
        }
    } else {
        if schema_idx != -1 {
            write_stderr(str("common_imatrix_load: imatrix.stats_schema in ", fname, " is not an array of strings, using the default order\n"));
        }
        for s in ["sum_sq", "mean", "elements", "std_deviation", "skewness", "kurtosis", "gain", "h_norm", "l2_dist", "cossim",
                  "pearson", "covariance"] {
            stats_schema.append(s);
            stats_schema.push(0);
        }
    }

    // the tensors <name>.in_sum, .in_sum2, .counts and .stats of each name
    var tname: u8[>..] = [];
    var bases: u8[>..] = [];
    var base_end: i64[>..] = [];
    for i in n_entries {
        tname.clear();
        gguf::get_tensor_name(meta, i, tname);
        for suffix in [".in_sum", ".in_sum2", ".counts", ".stats"] {
            if ends_with(tname, suffix) {
                let base = tname[..tname.len - suffix.len];
                var seen = false;
                for k in base_end.len {
                    let from = if k == 0 { 0 } else { base_end[k - 1] };
                    if bases[from..base_end[k]] == base { seen = true; }
                }
                if !seen {
                    bases.append(base);
                    base_end.push(bases.len);
                }
                break;
            }
        }
    }
    var f: f32[>..] = [];
    for k in base_end.len {
        let from = if k == 0 { 0 } else { base_end[k - 1] };
        let base = bases[from..base_end[k]];
        let in_sum = ggml::get_tensor(ctx, str(base, ".in_sum"));
        let in_sum2 = ggml::get_tensor(ctx, str(base, ".in_sum2"));
        let cnt = ggml::get_tensor(ctx, str(base, ".counts"));
        let st = ggml::get_tensor(ctx, str(base, ".stats"));
        if in_sum2.p == 0 || cnt.p == 0 || (in_sum.p != 0 && ggml::nelements(in_sum) != ggml::nelements(in_sum2)) {
            log_err(str("common_imatrix_load: mismatched sums and counts for ", base, "\n"));
            return false;
        }
        if ggml::tensor_type(in_sum2) != 0 || ggml::tensor_type(cnt) != 0 {
            log_err(str("common_imatrix_load: sums and counts for ", base, " must be F32\n"));
            return false;
        }
        let nval = ggml::nelements(in_sum2);
        let name_from = names.len;
        names.append(base);
        let sums_from = sums.len;
        f.resize(nval, 0.0);
        ggml::read_f32(in_sum2, f);
        sums.append(f);
        let counts_from = counts.len;
        let ncounts = ggml::nelements(cnt);
        f.resize(ncounts, 0.0);
        ggml::read_f32(cnt, f);
        for v in f[..ncounts] { counts.push(lround(v)); }
        let acts_from = acts.len;
        if in_sum.p != 0 && ggml::nelements(in_sum) == nval {
            f.resize(nval, 0.0);
            ggml::read_f32(in_sum, f);
            acts.append(f[..nval]);
        }
        let stats_from = stats.len;
        if st.p != 0 && ggml::tensor_type(st) == 0 {
            let n_stats = ggml::nelements(st);
            f.resize(n_stats, 0.0);
            ggml::read_f32(st, f);
            stats.append(f[..n_stats]);
        }
        entries.push(Entry { name_from: name_from, name_to: names.len, sums_from: sums_from, sums_to: sums.len,
                             counts_from: counts_from, counts_to: counts.len, acts_from: acts_from, acts_to: acts.len,
                             stats_from: stats_from, stats_to: stats.len });
    }
    sort_entries();
    gguf::free(meta);
    ggml::free(ctx);
    return true;
}

// std::lround: half away from zero
fn lround(v: f32) -> i64 {
    let d: f64 = v;
    return if d >= 0.0 { (d + 0.5) as! i64 } else { -((-d + 0.5) as! i64) };
}
