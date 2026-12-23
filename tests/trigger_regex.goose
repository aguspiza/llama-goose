// The lazy grammar trigger patterns of llama/trigger_regex.goose on made-up
// outputs, against where llama.cpp's std::regex started the grammar
// (tests/data/regex_cases.txt, written by scripts/gen-regex-cases.sh).
//   trigger_regex [tests/data/regex_cases.txt]
import std;
import os;
import llama from "../llama";
import llama.trigger_regex;

fn unhex(h: const u8[:]) -> u8[>..] {
    var o: u8[>..] = [];
    guard h != "-" else { return o; }
    fn d(c: u8) -> i64 { if c >= 'a' { c - 'a' + 10 } else { c - '0' } }
    var i = 0;
    while i + 1 < h.len {
        o.push((d(h[i]) * 16 + d(h[i + 1])) as! u8);
        i += 2;
    }
    return o;
}

fn main() {
    let args = args();
    let path = if args.len > 1 { args[1] } else { "tests/data/regex_cases.txt" };
    var text: u8[>..] = [];
    guard read_file(path, text) else { abort(str("cannot read ", path)); }
    var n = 0;
    var failed = 0;
    fn case(f: const u8[:]) {
        let s1 = find(f, " ");
        let s2 = s1 + 1 + find(f[s1 + 1..], " ");
        let pattern = unhex(f[..s1]);
        let input = unhex(f[s1 + 1..s2]);
        let want, ok = parse_int(f[s2 + 1..]);
        assert(ok);
        let got = trigger_regex::find(pattern, input);
        n++;
        if got != want {
            failed++;
            if failed <= 20 { write_stderr(str("pattern '", pattern, "' input '", input, "': ", got, ", llama.cpp ", want, "\n")); }
        }
    }
    each_split(text, '\n') { if it.len > 0 { case(it); } };
    write_stdout(str(n, " cases, ", failed, " failed\n"));
    flush_stdout();
    if failed > 0 { exit(1); }
}
