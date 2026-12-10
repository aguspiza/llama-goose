// sampler: the top k candidates, taken without sorting the others. Up to 128
// they come out in the order libstdc++'s std::partial_sort gives them, equal
// logits too (tests/data/partial_sort.txt, made by
// scripts/extract_partial_sort.cpp from the same draws); beyond, as the first
// k of all of them stably sorted.
import std;
import ggml from "../ggml";
import ggml_cpu from "../ggml/cpu";
import ggml_shim from "../llama/ggml_shim";
import ggml.gguf;
import llama from "../llama";
import platform from "../llama/platform";
import llama.sampler;

var failed = 0;

// n candidates whose logits take 50 values, drawn from rng.
fn draw(rng: sampler::Mt19937&, n: i64, out: sampler::Cand[>..]&) {
    for i in n { out.push(sampler::Cand { id: i as i32, logit: sampler::mt_next(rng) % 50, p: 0.0 }); }
}

fn main() {
    var data: u8[>..] = [];
    if !read_file(str(resource_dir(), "/data/partial_sort.txt"), data) && !read_file("tests/data/partial_sort.txt", data) {
        write_stderr("no tests/data/partial_sort.txt\n");
        exit(1);
    }
    // each line: n, k, the ids of the k kept in order
    var nums: i64[>..] = [];
    var cur = -1;
    for ch in data {
        if ch >= '0' && ch <= '9' {
            cur = (if cur < 0 { 0 } else { cur }) * 10 + (ch - '0');
        } else {
            if cur >= 0 { nums.push(cur); cur = -1; }
            if ch == 10 { nums.push(-1); }
        }
    }
    var rng = sampler::Mt19937 { mt: [0; 624], index: 624 };
    sampler::mt_seed(rng, 7);
    var at = 0;
    var cases = 0;
    while at < nums.len {
        let n = nums[at];
        let k = nums[at + 1];
        var top: sampler::Cand[>..] = [];
        draw(rng, n, top);
        sampler::top_k_desc(top, k);
        for i in k {
            if top[i].id != nums[at + 2 + i] {
                failed++;
                print("FAIL n ", n, " k ", k, " at ", i, ": token ", top[i].id, ", not ", nums[at + 2 + i]);
                break;
            }
        }
        cases++;
        at += 2 + k + 1;
    }
    // beyond 128: a stable sort
    sampler::mt_seed(rng, 8);
    for n in [300, 5000] {
        for k in [200, 300, 5000] {
            guard k <= n else { continue; }
            var all: sampler::Cand[>..] = [];
            draw(rng, n, all);
            var top: sampler::Cand[>..] = [];
            top.append(all);
            sampler::sort_desc(all);
            sampler::top_k_desc(top, k);
            for i in k {
                if top[i].id != all[i].id {
                    failed++;
                    print("FAIL n ", n, " k ", k, " at ", i, ": token ", top[i].id, ", not ", all[i].id);
                    break;
                }
            }
        }
    }
    if failed > 0 { print(failed, " failed"); exit(1); }
    print("sampler: all passed (", cases, " partial sorts)");
}
