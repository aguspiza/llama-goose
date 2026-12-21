// The n-gram drafters of common/speculative.goose on made-up token
// histories, against what llama.cpp's gave (tests/data/ngram_cases.txt,
// whose format is in scripts/extract_ngram_cases.cpp).
//   speculative [tests/data/ngram_cases.txt]
import std;
import os;
import common from "../common";
import common.speculative;

var failed = 0;
var n_drafts = 0;
let ROOM = 100000;
var hist: i32[>..] = [];                // both sequences' histories, ROOM for each
var len: i64[2] = [0; 2];
var case = -1;

fn cache_file(n: i64) -> u8[>..] { str("tests/data/ngram_cache_", n, ".tmp") }

fn fnv(data: const u8[:]) -> u64 {
    var h: u64 = 14695981039346656037;
    for b in data { h = (h ^ b) * 1099511628211; }
    return h;
}

// One line of the cases.
fn run(line: const u8[:]) {
    var nums: i64[>..] = [];
    var names: u8[>..] = [];
    var want_at = -1;
    each_split(line[2..], ' ') { w =>
        if w == "=" { want_at = nums.len; }
        else if w.len > 0 {
            let v, ok = parse_int(w);
            if ok { nums.push(v); } else { names.append(w); }
        }
    };
    match line[0] {
        'C' => {
            case++;
            var p = speculative::Params { .. };
            each_split(names, ',') { let t, _ = speculative::type_from_name(it); p.types.push(t); };
            p.mod_match = nums[0];
            p.mod_max = nums[1];
            p.mod_min = nums[2];
            p.simple = speculative::MapParams { n: nums[3], m: nums[4], .. };
            p.map_k = speculative::MapParams { n: nums[5], m: nums[6], min_hits: nums[7] };
            p.map_k4v = speculative::MapParams { n: nums[8], m: nums[9], min_hits: nums[10] };
            let dynamic = nums[11];
            if names == "ngram-cache" {
                p.lookup_dynamic.append(cache_file(case));
                if dynamic >= 0 {
                    var bytes: u8[>..] = [];
                    read_file(cache_file(dynamic), bytes);
                    write_file(cache_file(case), bytes);
                }
                if nums[12] >= 0 { p.lookup_static.append(cache_file(nums[12])); }
            }
            speculative::init(p, 2, false);
        },
        'H', 'P' => {
            let s = nums[0];
            if line[0] == 'H' { len[s] = 0; }
            for t in nums[1..] { hist[s * ROOM + len[s]] = t as! i32; len[s]++; }
            if line[0] == 'H' { speculative::begin(s, hist[s * ROOM..s * ROOM + len[s]]); }
        },
        'D' => {
            let s = nums[0];
            var got: i32[>..] = [];
            for i in speculative::impls.len {
                if got.len == 0 { speculative::draft(i, s, hist[s * ROOM..s * ROOM + len[s]], nums[2] as! i32, nums[1], got); }
            }
            n_drafts++;
            var same = got.len == nums.len - want_at;
            if same { for t, i in got { if t != nums[want_at + i] { same = false; } } }
            if !same {
                failed++;
                if failed < 10 { print("case ", case, " (", speculative::type_to_str(speculative::impls[0]), ") draft ", n_drafts, ": ", got, " want ", nums[want_at..]); }
            }
        },
        'A' => { speculative::accept(nums[0], nums[1]); },
        'F' => {
            speculative::finish();
            var bytes: u8[>..] = [];
            read_file(cache_file(case), bytes);
            if bytes.len != nums[0] || !ends_with(line, str(fnv(bytes))) { failed++; print("case ", case, ": the cache's file differs, ", bytes.len, " bytes"); }
        },
        _ => { abort("a line of another kind"); },
    }
}

fn main() {
    var data: u8[>..] = [];
    let args = args();
    let path = if args.len > 1 { args[1] } else { "tests/data/ngram_cases.txt" };
    if !read_file(path, data) { abort("cannot read the cases"); }
    hist.resize(2 * ROOM, 0);
    each_split(data, '\n') { if it.len > 0 { run(it); } };
    for n in case + 1 { delete_file(cache_file(n)); }
    print(n_drafts, " drafts, ", failed, " failed");
    if failed > 0 { exit(1); }
}
