// llama.cpp's tools/llama-bench: the speed of a model at reading prompts
// (-p, pp), generating tokens (-n, tg) or both (-pg), at a depth of the
// cache already filled (-d), for every combination of the parameters given
// (several values each, comma-separated or ranges), each test repeated -r
// times; a markdown table, or CSV, JSON, JSON lines or SQL (-o, -oe).
//   llama_bench -m model.gguf [-p 512] [-n 128] [-ngl 99] [-r 5] [-o md]
// The parameters this port cannot run yet (another KV cache type, -fa off,
// -nkvo 1, -sm row, other devices, --fit, -hf, a second model to load) are
// parsed as llama.cpp does and refused when a test needs them.
// port-of: tools/llama-bench/llama-bench.cpp, tools/llama-bench/main.cpp
import std;
import os;
import math;
import ffi;
import exception;
import ggml from "../ggml";
import ggml_cpu from "../ggml/cpu";
import ggml_shim from "../llama/ggml_shim";
import ggml.gguf;
import llama from "../llama";
import platform from "../llama/platform";
import llama.vocab;
import llama.model;
import llama.context;
import common from "../common";
import common.console;
import common.number;
import common.ctype;

// rand() of the C library, as std::rand(): the tokens it draws are not shown
extern fn c_rand() -> i32 = "rand";

// The parse's helpers, after common/arg's (whose own the program cannot
// import without its parse: Goose checks their throws on a call path with
// no handler then). An exception of an argument: its what() in err.
struct Bad {}
var err: u8[>..] = [];

fn invalid(msg: const u8[:]) {
    err.clear();
    err.append(msg);
    exception::throw(Bad {});
}

let FFN_EXPS_REGEX = "\\.ffn_(up|down|gate|gate_up)_(ch|)exps";    // LLM_FFN_EXPS_REGEX

fn is_truthy(v: const u8[:]) -> bool { v == "on" || v == "enabled" || v == "true" || v == "1" }
fn is_falsey(v: const u8[:]) -> bool { v == "off" || v == "disabled" || v == "false" || v == "0" }
fn is_autoy(v: const u8[:]) -> bool { v == "auto" || v == "-1" }

fn strip(s: const u8[:]) -> const u8[:] {
    var a = 0;
    var b = s.len;
    while a < b && ascii::is_space(s[a]) { a++; }
    while b > a && ascii::is_space(s[b - 1]) { b--; }
    return s[a..b];
}

// std::stoi, std::stof, std::stoul: the number at the start of the text
fn stoi(v: const u8[:]) -> i64 {
    var ok = 0;
    let n = number::c_stoi(v, 10, ok);
    if ok == 0 { invalid("stoi"); }
    return n;
}

extern fn c_stof(s: const u8[:], used: i64&) -> f32 = "arg_stof";
extern fn c_stoul(s: const u8[:], used: i64&) -> u64 = "arg_stoul";

fn stof(v: const u8[:]) -> f32 {
    var used = 0;
    let f = c_stof(v, used);
    if used <= 0 { invalid("stof"); }
    return f;
}

// string_split<int>: the values between commas (a last empty one left out),
// each read as `stream >> int` reads it
fn split_ints(v: const u8[:], out: i64[>..]&) {
    var start = 0;
    while start < v.len {
        var end = start;
        while end < v.len && v[end] != ',' { end++; }
        let tok = v[start..end];
        var i = 0;
        while i < tok.len && ascii::is_space(tok[i]) { i++; }
        var neg = false;
        if i < tok.len && (tok[i] == '+' || tok[i] == '-') { neg = tok[i] == '-'; i++; }
        let d0 = i;
        var x = 0;
        var ok = true;
        while i < tok.len && tok[i] >= '0' && tok[i] <= '9' {
            if ok {
                x = x * 10 + (tok[i] - '0');
                if x > 2147483648 { ok = false; }
            }
            i++;
        }
        if i == d0 || !ok || (!neg && x > 2147483647) { invalid(str("invalid value: \"", tok, "\"")); }
        out.push(if neg { -x } else { x });
        start = end + 1;
    }
}

// common_print_available_devices
fn print_devices() {
    var out = str("Available devices:\n");
    var any = false;
    for i in ggml::dev_count() {
        let dev = ggml::dev_get(i);
        guard ggml::dev_type(dev) != ggml::DEV_TYPE_CPU else { continue; }
        var free = 0;
        var total = 0;
        ggml::dev_memory(dev, free, total);
        out.append("  ");
        ffi::cstr(ggml::dev_name(dev), out);
        out.append(": ");
        ffi::cstr(ggml::dev_description(dev), out);
        out.append(str(" (", total / (1024 * 1024), " MiB, ", free / (1024 * 1024), " MiB free)\n"));
        any = true;
    }
    if !any { out.append("  (none)\n"); }
    write_stdout(out);
}

// this port's build, as --version prints it
let BUILD_COMMIT = "goose";
let BUILD_NUMBER = 0;

enum Format { None, Csv, Json, Jsonl, Markdown, Sql }

fn format_str(f: Format) -> const u8[:] {
    match f { None => "none", Csv => "csv", Json => "json", Jsonl => "jsonl", Markdown => "md", Sql => "sql" }
}

fn format_from_str(s: const u8[:], f: Format&) -> bool {
    if s == "none" { f = Format.None; }
    else if s == "csv" { f = Format.Csv; }
    else if s == "json" { f = Format.Json; }
    else if s == "jsonl" { f = Format.Jsonl; }
    else if s == "md" { f = Format.Markdown; }
    else if s == "sql" { f = Format.Sql; }
    else { return false; }
    return true;
}

let SPLIT_MODES = ["none", "layer", "row", "tensor"];
let LOAD_MODES = ["auto", "none", "mmap", "mlock", "mmap+mlock", "dio"];
let LAZY_MODES = ["off", "auto", "on"];
// the KV cache types llama-bench takes: their ggml_type and name
let KV_TYPES = [1, 30, 43, 8, 2, 3, 6, 7, 20];
let KV_TYPE_NAMES = ["f16", "bf16", "f8_e4m3", "q8_0", "q4_0", "q4_1", "q5_0", "q5_1", "iq4_nl"];

// Strings kept one after another, each ended by a NUL: a list of them.
fn list_add(l: u8[>..]&, s: const u8[:]) { l.append(s); l.push(0); }
fn list_len(l: const u8[:]) -> i64 { var n = 0; for c in l { if c == 0 { n++; } } return n; }
fn list_get(l: const u8[:], i: i64) -> const u8[:] {
    var k = 0;
    var start = 0;
    for c, j in l {
        if c == 0 {
            if k == i { return l[start..j]; }
            k++;
            start = j + 1;
        }
    }
    abort("list index");
    return l[0..0];
}

// cmd_params: each test parameter's values
var models: u8[>..] = [];
var n_prompt: i64[>..] = [];
var n_gen: i64[>..] = [];
var n_pg: i64[>..] = [];          // pairs: prompt, generation
var n_depth: i64[>..] = [];
var n_batch: i64[>..] = [];
var n_ubatch: i64[>..] = [];
var type_k: i64[>..] = [];        // indices of KV_TYPES
var type_v: i64[>..] = [];
var n_threads: i64[>..] = [];
var cpu_mask: u8[>..] = [];
var cpu_strict: i64[>..] = [];
var poll: i64[>..] = [];
var n_gpu_layers: i64[>..] = [];
var n_cpu_moe: i64[>..] = [];
var split_mode: i64[>..] = [];    // indices of SPLIT_MODES
var load_mode: i64[>..] = [];     // of LOAD_MODES
var lazy_mode: i64[>..] = [];     // of LAZY_MODES
var main_gpu: i64[>..] = [];
var no_kv_offload: i64[>..] = [];
var flash_attn: i64[>..] = [];    // -1 auto, 0 off, 1 on
var devices: u8[>..] = [];        // each as devices_to_string writes it
var tensor_split: u8[>..] = [];   // each as get_values writes it ("0.00/1.00")
var buft_overrides: u8[>..] = []; // each as get_values writes it ("none", "pattern=CPU;...")
var embeddings: i64[>..] = [];
var no_op_offload: i64[>..] = [];
var no_host: i64[>..] = [];
var repack: i64[>..] = [];
var fit_target: i64[>..] = [];
var fit_min_ctx: i64[>..] = [];
var numa = 0;
var reps = 5;
var prio = 0;
var delay = 0;
var verbose = false;
var progress = false;
var no_warmup = false;
var hf_given = false;
var output_format = Format.Markdown;
var output_format_stderr = Format.None;

// what the default of a list is, to tell whether it was changed
fn is_default(v: const i64[:], d: i64) -> bool { v.len == 1 && v[0] == d }
fn is_default_str(l: const u8[:], d: const u8[:]) -> bool { list_len(l) == 1 && list_get(l, 0) == d }

fn n_threads_default() -> i64 { llama::default_threads() }

fn join_ints(v: const i64[:], out: u8[>..]&) {
    for x, i in v { if i > 0 { out.push(','); } format(out, x); }
}

fn print_usage(exe: const u8[:]) {
    ggml::dev_count();   // llama_supports_rpc looks the registry up
    var o: u8[>..] = [];
    format(o, "usage: ", exe, " [options]\n\noptions:\n  -h, --help\n");
    o.append("  --version                                   show version and build info\n");
    o.append("  --numa <distribute|isolate|numactl>         numa mode (default: disabled)\n");
    o.append("  -r, --repetitions <n>                       number of times to repeat each test (default: 5)\n");
    o.append("  --prio <-1|0|1|2|3>                         process/thread priority (default: 0)\n");
    o.append("  --delay <0...N> (seconds)                   delay between each test (default: 0)\n");
    o.append("  -o, --output <csv|json|jsonl|md|sql>        output format printed to stdout (default: md)\n");
    o.append("  -oe, --output-err <csv|json|jsonl|md|sql>   output format printed to stderr (default: none)\n");
    o.append("  --list-devices                              list available devices and exit\n");
    o.append("  -v, --verbose                               verbose output\n");
    o.append("  --progress                                  print test progress indicators\n");
    o.append("  --no-warmup                                 skip warmup runs before benchmarking\n");
    o.append("  -fitt, --fit-target <MiB>                   fit model to device memory with this margin per device in MiB (default: off)\n");
    o.append("  -fitc, --fit-ctx <n>                        minimum ctx size for --fit-target (default: 0)\n");
    o.append("\ntest parameters:\n");
    o.append("  -m, --model <filename>                            (default: models/7B/ggml-model-q4_0.gguf)\n");
    o.append("  -hf, -hfr, --hf-repo <user>/<model>[:quant]       Hugging Face model repository; quant is optional, case-insensitive\n");
    o.append("                                                    default to Q4_K_M, or falls back to the first file in the repo if Q4_K_M doesn't exist.\n");
    o.append("                                                    example: ggml-org/GLM-4.7-Flash-GGUF:Q4_K_M\n");
    o.append("                                                    (default: unused)\n");
    o.append("  -hff, --hf-file <file>                            Hugging Face model file. If specified, it will override the quant in --hf-repo\n");
    o.append("                                                    (default: unused)\n");
    o.append("  -hft, --hf-token <token>                          Hugging Face access token\n");
    o.append("                                                    (default: value from HF_TOKEN environment variable)\n");
    o.append("  --offline                                         Offline mode: forces use of cache, prevents network access\n");
    o.append("                                                    (default: disabled)\n");
    o.append("  -p, --n-prompt <n>                                (default: 512)\n");
    o.append("  -n, --n-gen <n>                                   (default: 128)\n");
    o.append("  -pg <pp,tg>                                       (default: )\n");
    o.append("  -d, --n-depth <n>                                 (default: 0)\n");
    o.append("  -b, --batch-size <n>                              (default: 2048)\n");
    o.append("  -ub, --ubatch-size <n>                            (default: 512)\n");
    o.append("  -ctk, --cache-type-k <t>                          (default: f16)\n");
    o.append("  -ctv, --cache-type-v <t>                          (default: f16)\n");
    format(o, "  -t, --threads <n>                                 (default: ", n_threads_default(), ")\n");
    o.append("  -C, --cpu-mask <hex,hex>                          (default: 0x0)\n");
    o.append("  --cpu-strict <0|1>                                (default: 0)\n");
    o.append("  --poll <0...100>                                  (default: 50)\n");
    o.append("  -ngl, --n-gpu-layers <n>                          (default: -1)\n");
    o.append("  -ncmoe, --n-cpu-moe <n>                           (default: 0)\n");
    o.append("  -sm, --split-mode <none|layer|row|tensor>         (default: layer)\n");
    o.append("  -mg, --main-gpu <i>                               (default: 0)\n");
    o.append("  -nkvo, --no-kv-offload <0|1>                      (default: 0)\n");
    o.append("  -fa, --flash-attn <on|off|auto>                   (default: auto)\n");
    o.append("  -dev, --device <dev0/dev1/...>                    (default: auto)\n");
    o.append("  -lm, --load-mode <auto|none|mmap|mlock|mmap+mlock|dio> (default: auto)\n");
    o.append("  -lzm, --lazy-mode <on|auto|off>                   (default: auto)\n");
    o.append("  -embd, --embeddings <0|1>                         (default: 0)\n");
    o.append("  -ts, --tensor-split <ts0/ts1/..>                  (default: 0)\n");
    o.append("  -ot --override-tensor <tensor name pattern>=<buffer type>;...\n");
    o.append("                                                    (default: disabled)\n");
    o.append("  -nopo, --no-op-offload <0|1>                      (default: 0)\n");
    o.append("  --no-host <0|1>                                   (default: 0)\n");
    o.append("  --repack <0|1>                                    (default: 1)\n");
    o.append("\nMultiple values can be given for each parameter by separating them with ','\n");
    o.append("or by specifying the parameter multiple times. Ranges can be given as\n");
    o.append("'first-last' or 'first-last+step' or 'first-last*mult'.\n");
    write_stdout(o);
}

// string_split<std::string>: every part between delim, the empty ones too
fn split_parts(s: const u8[:], delim: u8, out: u8[>..]&) {
    var start = 0;
    for c, i in s {
        if c == delim { list_add(out, s[start..i]); start = i + 1; }
    }
    list_add(out, s[start..]);
}

// string_split<bool>: each part read as `stream >> bool`: an integer, 0 or 1
fn split_bools(v: const u8[:], out: i64[>..]&) {
    var ints: i64[>..] = [];
    split_ints(v, ints);
    var start = 0;
    for x in ints {
        if x != 0 && x != 1 {
            // the token whose value is not a bool
            var k = 0;
            var tok_start = 0;
            for c, j in v {
                if c == ',' {
                    if k == out.len { invalid(str("invalid value: \"", v[tok_start..j], "\"")); }
                    k++;
                    tok_start = j + 1;
                }
            }
            invalid(str("invalid value: \"", v[tok_start..], "\""));
        }
        out.push(x);
    }
}

// std::stoi of digits a regex matched: out of range is the only error
fn stoi_digits(s: const u8[:]) -> i64 { stoi(s) }

// parse_int_range: first[-last[(+|*)step]], comma-separated
fn parse_int_range(s: const u8[:], allow_negative: bool, out: i64[>..]&) {
    var at = 0;
    fn digits(from: i64) -> i64 { var i = from; while i < s.len && s[i] >= '0' && s[i] <= '9' { i++; } i }
    while at < s.len {
        // (-?\d+)
        var i = at;
        if allow_negative && i < s.len && s[i] == '-' { i++; }
        let e1 = digits(i);
        guard e1 > i else { break; }
        let first = stoi_digits(s[at..e1]);
        var last = first;
        var op: u8 = '+';
        var step = 1;
        var end = e1;
        // (?:-(\d+)(?:([\+|\*])(\d+))?)?
        if end < s.len && s[end] == '-' {
            let e2 = digits(end + 1);
            if e2 > end + 1 {
                last = stoi_digits(s[end + 1..e2]);
                end = e2;
                if end < s.len && (s[end] == '+' || s[end] == '|' || s[end] == '*') {
                    let e3 = digits(end + 1);
                    if e3 > end + 1 {
                        op = s[end];
                        step = stoi_digits(s[end + 1..e3]);
                        end = e3;
                    }
                }
            }
        }
        // (?:,|$)
        if end < s.len && s[end] != ',' { break; }
        var x = first;
        while x <= last {
            out.push(x);
            let prev = x;
            if op == '+' { x += step; }
            else if op == '*' { x *= step; }
            else { invalid("invalid range format"); }
            if x <= prev { invalid("invalid range"); }
        }
        at = if end < s.len { end + 1 } else { end };
    }
    if at != s.len { invalid("invalid range format"); }
}

fn ieq(a: const u8[:], b: const u8[:]) -> bool {
    guard a.len == b.len else { return false; }
    for c, i in a {
        let x = if c >= 'A' && c <= 'Z' { c + 32 } else { c };
        let y = if b[i] >= 'A' && b[i] <= 'Z' { b[i] + 32 } else { b[i] };
        if x != y { return false; }
    }
    return true;
}

// parse_devices_arg, written as devices_to_string writes the devices
fn parse_devices(value: const u8[:], out: u8[>..]&) {
    let trimmed = strip(value);
    if trimmed.len == 0 { invalid("no devices specified"); }
    if trimmed == "auto" { out.append("auto"); return; }
    var names: u8[>..] = [];
    split_parts(trimmed, '/', names);
    if list_len(names) == 1 && strip(list_get(names, 0)) == "none" { out.append("none"); return; }
    for k in list_len(names) {
        let name = strip(list_get(names, k));
        if name.len == 0 { invalid("invalid device specification"); }
        var found = false;
        for i in ggml::dev_count() {
            let dev = ggml::dev_get(i);
            var dn: u8[>..] = [];
            ffi::cstr(ggml::dev_name(dev), dn);
            if ieq(dn, name) {
                if ggml::dev_type(dev) == ggml::DEV_TYPE_CPU { break; }
                if k > 0 { out.push('/'); }
                out.append(dn);
                found = true;
                break;
            }
        }
        if !found { invalid(str("invalid device: ", name)); }
    }
}

// -ts: each value split at ';' and '/', as sregex_token_iterator splits it
// (an empty first part kept, an empty last one left out), read by std::stof;
// written as get_values writes it: the values up to the last above 0, "%.2f"
fn parse_tensor_split(ts: const u8[:], out: u8[>..]&) {
    var vals: f32[>..] = [];
    var start = 0;
    var i = 0;
    var any_sep = false;
    while i <= ts.len {
        if i == ts.len || ts[i] == ';' || ts[i] == '/' {
            let part = ts[start..i];
            if i < ts.len || part.len > 0 || !any_sep { vals.push(stof(part)); }
            if i < ts.len {
                any_sep = true;
                while i < ts.len && (ts[i] == ';' || ts[i] == '/') { i++; }
                start = i;
                continue;
            }
        }
        i++;
    }
    guard vals.len <= 16 else { abort("GGML_ASSERT(split_arg.size() <= llama_max_devices()) failed"); }
    var max_nonzero = 0;
    for v, k in vals { if v > 0.0 { max_nonzero = k; } }
    for k in max_nonzero + 1 {
        if k > 0 { out.push('/'); }
        number::fmt_f(out, 0, 2, if k < vals.len { vals[k] } else { 0.0 });
    }
}

// The buffer types -ot names: each device's, by name, as a std::map orders them.
fn buft_names(out: u8[>..]&) {
    var names: u8[>..] = [];
    for i in ggml::dev_count() {
        let buft = ggml::dev_buffer_type(ggml::dev_get(i));
        guard buft.p != 0 else { continue; }
        list_add(names, ffi::cstr(ggml::buft_name(buft)));
    }
    // sorted, each once
    let n = list_len(names);
    var order: i64[>..] = [];
    for k in n { order.push(k); }
    sort(order) { a, b => compare(list_get(names, a), list_get(names, b)) < 0 };
    var prev: u8[>..] = [];
    for k, j in order {
        let s = list_get(names, k);
        if j > 0 && s == prev { continue; }
        list_add(out, s);
        prev.clear();
        prev.append(s);
    }
}

// -ot: groups between commas, overrides between semicolons, each
// <pattern>=<buffer type>; a group written as get_values writes it
fn parse_overrides(value: const u8[:]) -> bool {
    var bufts: u8[>..] = [];
    buft_names(bufts);
    var groups: u8[>..] = [];
    split_parts(value, ',', groups);
    for g in list_len(groups) {
        let group = list_get(groups, g);
        var repr: u8[>..] = [];
        // the overrides up to the first empty one
        var start = 0;
        var i = 0;
        while true {
            var end = start;
            while end < group.len && group[end] != ';' { end++; }
            guard end > start else { break; }
            let ov = group[start..end];
            var eq = 0;
            while eq < ov.len && ov[eq] != '=' { eq++; }
            if eq >= ov.len { return false; }
            let name = ov[..eq];
            let buft = ov[eq + 1..];
            var known = false;
            for k in list_len(bufts) { if list_get(bufts, k) == buft { known = true; } }
            if !known {
                var o = str("error: unrecognized buffer type '", buft, "'\nAvailable buffer types:\n");
                for k in list_len(bufts) { o.append(str("  ", list_get(bufts, k), "\n")); }
                write_stdout(o);
                return false;
            }
            if repr.len > 0 { repr.push(';'); }
            repr.append(str(name, "=", buft));
            start = if end < group.len { end + 1 } else { end };
            i++;
        }
        list_add(buft_overrides, if repr.len > 0 { repr[..] } else { "none" });
    }
    return true;
}

// The options llama-bench tests before -rpc.
let BEFORE_RPC = ["-h", "--help", "--version", "-m", "--model", "-hf", "-hfr", "--hf-repo", "-hff", "--hf-file",
                  "-hft", "--hf-token", "--offline", "-p", "--n-prompt", "-n", "--n-gen", "-pg", "-d", "--n-depth",
                  "-b", "--batch-size", "-ub", "--ubatch-size", "-ctk", "--cache-type-k", "-ctv", "--cache-type-v",
                  "-dev", "--device", "--list-devices", "-t", "--threads", "-C", "--cpu-mask", "--cpu-strict",
                  "--poll", "-ngl", "--n-gpu-layers", "-ncmoe", "--n-cpu-moe"];

fn is_before_rpc(a: const u8[:]) -> bool {
    for o in BEFORE_RPC { if o == a { return true; } }
    return false;
}

fn parse_params(args: const u8[:][:]) {
    let exe = args[0];
    var arg_: u8[>..] = [];
    var invalid_param = false;
    var i = 1;
    while i < args.len {
        arg_.clear();
        let is_long = args[i].len >= 2 && args[i][..2] == "--";
        for c in args[i] { arg_.push(if is_long && c == '_' { '-' } else { c }); }
        let a = arg_[..];
        // the value of an option, or none left: invalid
        fn next() -> bool { i++; if i >= args.len { invalid_param = true; return false; } return true; }
        var failed = false;
        fn body() {
            // an option the chain reaches -rpc's test with calls llama_supports_rpc,
            // which makes the registry
            if !is_before_rpc(a) { ggml::dev_count(); }
            if a == "-h" || a == "--help" {
                print_usage(exe);
                exit(0);
            } else if a == "--version" {
                write_stderr("version: 1.0.0-dev (build 0, commit goose)\nbuilt with Goose for this target\n");
                exit(0);
            } else if a == "-m" || a == "--model" {
                if !next() { return; }
                split_parts(args[i], ',', models);
            } else if a == "-hf" || a == "-hfr" || a == "--hf-repo" || a == "-hff" || a == "--hf-file" {
                if !next() { return; }
                hf_given = true;
            } else if a == "-hft" || a == "--hf-token" {
                if !next() { return; }
            } else if a == "--offline" {
            } else if a == "-p" || a == "--n-prompt" {
                if !next() { return; }
                parse_int_range(args[i], false, n_prompt);
            } else if a == "-n" || a == "--n-gen" {
                if !next() { return; }
                parse_int_range(args[i], false, n_gen);
            } else if a == "-pg" {
                if !next() { return; }
                var p: u8[>..] = [];
                split_parts(args[i], ',', p);
                if list_len(p) != 2 { invalid_param = true; return; }
                n_pg.push(stoi(list_get(p, 0)));
                n_pg.push(stoi(list_get(p, 1)));
            } else if a == "-d" || a == "--n-depth" {
                if !next() { return; }
                parse_int_range(args[i], false, n_depth);
            } else if a == "-b" || a == "--batch-size" {
                if !next() { return; }
                parse_int_range(args[i], false, n_batch);
            } else if a == "-ub" || a == "--ubatch-size" {
                if !next() { return; }
                parse_int_range(args[i], false, n_ubatch);
            } else if a == "-ctk" || a == "--cache-type-k" || a == "-ctv" || a == "--cache-type-v" {
                if !next() { return; }
                var p: u8[>..] = [];
                split_parts(args[i], ',', p);
                var types: i64[>..] = [];
                for k in list_len(p) {
                    var t = -1;
                    for n, j in KV_TYPE_NAMES { if n == list_get(p, k) { t = j; } }
                    if t < 0 { invalid_param = true; return; }
                    types.push(t);
                }
                if a == "-ctk" || a == "--cache-type-k" { type_k.append(types); } else { type_v.append(types); }
            } else if a == "-dev" || a == "--device" {
                if !next() { return; }
                var combos: u8[>..] = [];
                split_parts(args[i], ',', combos);
                for k in list_len(combos) {
                    var d: u8[>..] = [];
                    var bad = false;
                    fn one() { parse_devices(list_get(combos, k), d); }
                    exception::try<Bad>(one) { f =>
                        write_stderr(str("error: ", err, "\n"));
                        bad = true;
                    };
                    if bad { invalid_param = true; return; }
                    list_add(devices, d);
                }
            } else if a == "--list-devices" {
                print_devices();
                exit(0);
            } else if a == "-t" || a == "--threads" {
                if !next() { return; }
                parse_int_range(args[i], false, n_threads);
            } else if a == "-C" || a == "--cpu-mask" {
                if !next() { return; }
                split_parts(args[i], ',', cpu_mask);
            } else if a == "--cpu-strict" {
                if !next() { return; }
                split_bools(args[i], cpu_strict);
            } else if a == "--poll" {
                if !next() { return; }
                parse_int_range(args[i], false, poll);
            } else if a == "-ngl" || a == "--n-gpu-layers" {
                if !next() { return; }
                parse_int_range(args[i], true, n_gpu_layers);
            } else if a == "-ncmoe" || a == "--n-cpu-moe" {
                if !next() { return; }
                parse_int_range(args[i], false, n_cpu_moe);
            } else if a == "-sm" || a == "--split-mode" || a == "-lm" || a == "--load-mode" || a == "-lzm" || a == "--lazy-mode" {
                if !next() { return; }
                let names = if a == "-sm" || a == "--split-mode" { SPLIT_MODES[..] } else if a == "-lm" || a == "--load-mode" { LOAD_MODES[..] } else { LAZY_MODES[..] };
                var p: u8[>..] = [];
                split_parts(args[i], ',', p);
                var modes: i64[>..] = [];
                for k in list_len(p) {
                    var t = -1;
                    for n, j in names { if n == list_get(p, k) { t = j; } }
                    if t < 0 { invalid_param = true; return; }
                    modes.push(t);
                }
                if a == "-sm" || a == "--split-mode" { split_mode.append(modes); }
                else if a == "-lm" || a == "--load-mode" { load_mode.append(modes); }
                else { lazy_mode.append(modes); }
            } else if a == "-mg" || a == "--main-gpu" {
                if !next() { return; }
                var v: i64[>..] = [];
                parse_int_range(args[i], false, v);
                main_gpu.clear();
                main_gpu.append(v);
            } else if a == "-nkvo" || a == "--no-kv-offload" {
                if !next() { return; }
                split_bools(args[i], no_kv_offload);
            } else if a == "--numa" {
                if !next() { return; }
                let v = args[i];
                if v == "distribute" || v == "" { numa = 1; }
                else if v == "isolate" { numa = 2; }
                else if v == "numactl" { numa = 3; }
                else { invalid_param = true; return; }
            } else if a == "-fa" || a == "--flash-attn" {
                if !next() { return; }
                var p: u8[>..] = [];
                split_parts(args[i], ',', p);
                var types: i64[>..] = [];
                for k in list_len(p) {
                    let v = list_get(p, k);
                    if is_truthy(v) { types.push(1); }
                    else if is_falsey(v) { types.push(0); }
                    else if is_autoy(v) { types.push(-1); }
                    else { invalid_param = true; return; }
                }
                flash_attn.append(types);
            } else if a == "-embd" || a == "--embeddings" {
                if !next() { return; }
                split_bools(args[i], embeddings);
            } else if a == "-nopo" || a == "--no-op-offload" {
                if !next() { return; }
                split_bools(args[i], no_op_offload);
            } else if a == "--no-host" {
                if !next() { return; }
                split_bools(args[i], no_host);
            } else if a == "--repack" {
                if !next() { return; }
                split_bools(args[i], repack);
            } else if a == "-ts" || a == "--tensor-split" {
                if !next() { return; }
                var p: u8[>..] = [];
                // std::getline's parts: a last empty one left out
                var start = 0;
                let v = args[i];
                for c, j in v { if c == ',' { list_add(p, v[start..j]); start = j + 1; } }
                if start < v.len { list_add(p, v[start..]); }
                for k in list_len(p) {
                    var s: u8[>..] = [];
                    parse_tensor_split(list_get(p, k), s);
                    list_add(tensor_split, s);
                }
            } else if a == "-ot" || a == "--override-tensor" {
                if !next() { return; }
                if !parse_overrides(args[i]) { invalid_param = true; return; }
            } else if a == "-r" || a == "--repetitions" {
                if !next() { return; }
                reps = stoi(args[i]);
            } else if a == "--prio" {
                if !next() { return; }
                prio = stoi(args[i]);
            } else if a == "--delay" {
                if !next() { return; }
                delay = stoi(args[i]);
            } else if a == "-o" || a == "--output" {
                if !next() { return; }
                invalid_param = !format_from_str(args[i], output_format);
            } else if a == "-oe" || a == "--output-err" {
                if !next() { return; }
                invalid_param = !format_from_str(args[i], output_format_stderr);
            } else if a == "-v" || a == "--verbose" {
                verbose = true;
            } else if a == "--progress" {
                progress = true;
            } else if a == "--no-warmup" {
                no_warmup = true;
            } else if a == "-fitt" || a == "--fit-target" || a == "-fitc" || a == "--fit-ctx" {
                if !next() { return; }
                var p: u8[>..] = [];
                split_parts(args[i], ',', p);
                for k in list_len(p) {
                    var used = 0;
                    let n = c_stoul(list_get(p, k), used);
                    if used <= 0 { invalid(if a == "-fitt" || a == "--fit-target" { "stoull" } else { "stoul" }); }
                    if a == "-fitt" || a == "--fit-target" { fit_target.push(n as! i64); } else { fit_min_ctx.push(n as! i64); }
                }
            } else {
                invalid_param = true;
            }
        }
        exception::try<Bad>(body) { f =>
            write_stderr(str("error: ", err, "\n"));
            failed = true;
        };
        if failed { invalid_param = true; }
        if invalid_param { break; }
        i++;
    }
    if invalid_param {
        write_stderr(str("error: invalid parameter for argument: ", arg_, "\n"));
        print_usage(exe);
        exit(1);
    }
    if hf_given { die("-hf is not supported by this port yet"); }

    // the defaults
    if models.len == 0 { list_add(models, "models/7B/ggml-model-q4_0.gguf"); }
    if n_prompt.len == 0 { n_prompt.push(512); }
    if n_gen.len == 0 { n_gen.push(128); }
    if n_depth.len == 0 { n_depth.push(0); }
    if n_batch.len == 0 { n_batch.push(2048); }
    if n_ubatch.len == 0 { n_ubatch.push(512); }
    if type_k.len == 0 { type_k.push(0); }
    if type_v.len == 0 { type_v.push(0); }
    if n_gpu_layers.len == 0 { n_gpu_layers.push(-1); }
    if n_cpu_moe.len == 0 { n_cpu_moe.push(0); }
    if split_mode.len == 0 { split_mode.push(1); }
    if load_mode.len == 0 { load_mode.push(0); }
    if lazy_mode.len == 0 { lazy_mode.push(1); }
    if main_gpu.len == 0 { main_gpu.push(0); }
    if no_kv_offload.len == 0 { no_kv_offload.push(0); }
    if flash_attn.len == 0 { flash_attn.push(-1); }
    if devices.len == 0 { list_add(devices, "auto"); }
    if tensor_split.len == 0 { list_add(tensor_split, "0.00"); }
    if buft_overrides.len == 0 { list_add(buft_overrides, "none"); }
    if embeddings.len == 0 { embeddings.push(0); }
    if no_op_offload.len == 0 { no_op_offload.push(0); }
    if no_host.len == 0 { no_host.push(0); }
    if repack.len == 0 { repack.push(1); }
    if n_threads.len == 0 { n_threads.push(n_threads_default()); }
    if cpu_mask.len == 0 { list_add(cpu_mask, "0x0"); }
    if cpu_strict.len == 0 { cpu_strict.push(0); }
    if poll.len == 0 { poll.push(50); }
    if fit_target.len == 0 { fit_target.push(0); }
    if fit_min_ctx.len == 0 { fit_min_ctx.push(0); }
}

fn die(msg: const u8[:]) {
    write_stderr(str("error: ", msg, "\n"));
    exit(1);
}

// cmd_params_instance: one test's parameters
struct Inst {
    model: i64,
    n_prompt: i64,
    n_gen: i64,
    n_depth: i64,
    n_batch: i64,
    n_ubatch: i64,
    type_k: i64,
    type_v: i64,
    n_threads: i64,
    cpu_mask: i64,
    cpu_strict: i64,
    poll: i64,
    n_gpu_layers: i64,
    n_cpu_moe: i64,
    split_mode: i64,
    load_mode: i64,
    lazy_mode: i64,
    main_gpu: i64,
    no_kv_offload: i64,
    flash_attn: i64,
    devices: i64,
    tensor_split: i64,
    overrides: i64,
    embeddings: i64,
    no_op_offload: i64,
    no_host: i64,
    repack: i64,
    fit_target: i64,
    fit_min_ctx: i64,
}

fn equal_mparams(a: Inst, b: Inst) -> bool {
    a.model == b.model && a.n_gpu_layers == b.n_gpu_layers && a.n_cpu_moe == b.n_cpu_moe &&
    a.split_mode == b.split_mode && a.main_gpu == b.main_gpu &&
    list_get(tensor_split, a.tensor_split) == list_get(tensor_split, b.tensor_split) &&
    a.load_mode == b.load_mode && a.lazy_mode == b.lazy_mode &&
    list_get(devices, a.devices) == list_get(devices, b.devices) && a.no_host == b.no_host && a.repack == b.repack &&
    list_get(buft_overrides, a.overrides) == list_get(buft_overrides, b.overrides)
}

// get_cmd_params_instances: in the order that loads each model the fewest times
fn instances(out: Inst[>..]&) {
    for m in list_len(models) {
    for fpt in fit_target { for fpc in fit_min_ctx { for nl in n_gpu_layers { for ncmoe in n_cpu_moe {
    for sm in split_mode { for lm in load_mode { for lzm in lazy_mode { for mg in main_gpu {
    for devs in list_len(devices) { for ts in list_len(tensor_split) { for ot in list_len(buft_overrides) {
    for noh in no_host { for rpk in repack { for embd in embeddings { for nopo in no_op_offload {
    for nb in n_batch { for nub in n_ubatch { for tk in type_k { for tv in type_v { for nkvo in no_kv_offload {
    for fa in flash_attn { for nt in n_threads { for cm in list_len(cpu_mask) { for cs in cpu_strict {
    for nd in n_depth { for pl in poll {
        let base = Inst {
            model: m, n_prompt: 0, n_gen: 0, n_depth: nd, n_batch: nb, n_ubatch: nub, type_k: tk, type_v: tv,
            n_threads: nt, cpu_mask: cm, cpu_strict: cs, poll: pl, n_gpu_layers: nl, n_cpu_moe: ncmoe,
            split_mode: sm, load_mode: lm, lazy_mode: lzm, main_gpu: mg, no_kv_offload: nkvo, flash_attn: fa,
            devices: devs, tensor_split: ts, overrides: ot, embeddings: embd, no_op_offload: nopo, no_host: noh,
            repack: rpk, fit_target: fpt, fit_min_ctx: fpc,
        };
        for np in n_prompt {
            if np == 0 { continue; }
            var x = base;
            x.n_prompt = np;
            out.push(x);
        }
        for ng in n_gen {
            if ng == 0 { continue; }
            var x = base;
            x.n_gen = ng;
            out.push(x);
        }
        for k in n_pg.len / 2 {
            let pp = n_pg[2 * k];
            let tg = n_pg[2 * k + 1];
            if pp == 0 && tg == 0 { continue; }
            var x = base;
            x.n_prompt = pp;
            x.n_gen = tg;
            out.push(x);
        }
    } } } } } } } } } } } } } } } } } } } } } } } } } } }
}

//
// a test's results
//

let FIELDS = ["build_commit", "build_number", "cpu_info", "gpu_info", "backends",
              "model_filename", "model_type", "model_size", "model_n_params", "n_batch",
              "n_ubatch", "n_threads", "cpu_mask", "cpu_strict", "poll",
              "type_k", "type_v", "n_gpu_layers", "n_cpu_moe", "split_mode",
              "main_gpu", "no_kv_offload", "flash_attn", "devices", "tensor_split",
              "tensor_buft_overrides", "load_mode", "lazy_mode",
              "embeddings",
              "no_op_offload", "no_host", "repack", "fit_target", "fit_min_ctx",
              "n_prompt", "n_gen", "n_depth",
              "test_time", "avg_ns", "stddev_ns", "avg_ts", "stddev_ts"];

enum FieldType { String, Bool, Int, Float }

fn field_type(f: const u8[:]) -> FieldType {
    if f == "build_number" || f == "n_batch" || f == "n_ubatch" || f == "n_threads" || f == "poll" ||
       f == "model_size" || f == "model_n_params" || f == "n_gpu_layers" || f == "main_gpu" || f == "n_prompt" ||
       f == "n_gen" || f == "n_depth" || f == "avg_ns" || f == "stddev_ns" || f == "no_op_offload" ||
       f == "n_cpu_moe" || f == "fit_target" || f == "fit_min_ctx" || f == "flash_attn" {
        return FieldType.Int;
    }
    if f == "f16_kv" || f == "no_kv_offload" || f == "cpu_strict" || f == "embeddings" || f == "no_host" || f == "repack" {
        return FieldType.Bool;
    }
    if f == "avg_ts" || f == "stddev_ts" { return FieldType.Float; }
    return FieldType.String;
}

// what every test shares: the devices, the backends, the model
var cpu_info: u8[>..] = [];
var gpu_info: u8[>..] = [];
var backends: u8[>..] = [];
var model_type: u8[>..] = [];
var model_size = 0;
var model_n_params = 0;

fn devices_info() {
    var first_cpu = true;
    var first_gpu = true;
    for i in ggml::dev_count() {
        let dev = ggml::dev_get(i);
        let t = ggml::dev_type(dev);
        if t == ggml::DEV_TYPE_CPU || t == 3 {
            if !first_cpu { cpu_info.append(", "); }
            ffi::cstr(ggml::dev_description(dev), cpu_info);
            first_cpu = false;
        } else if t == ggml::DEV_TYPE_GPU || t == ggml::DEV_TYPE_IGPU {
            if !first_gpu { gpu_info.append(", "); }
            ffi::cstr(ggml::dev_description(dev), gpu_info);
            first_gpu = false;
        }
    }
    // get_backend: the registry's backends but the CPU, RPC once if it has devices
    var rpc_used = false;
    for i in ggml::reg_count() {
        let reg = ggml::reg_get(i);
        var name: u8[>..] = [];
        ffi::cstr(ggml::reg_name(reg), name);
        if name.len >= 3 && name[..3] == "RPC" {
            if ggml::reg_dev_count(reg) > 0 { rpc_used = true; }
        } else if name != "CPU" {
            if backends.len > 0 { backends.push(','); }
            backends.append(name);
        }
    }
    if rpc_used {
        if backends.len > 0 { backends.push(','); }
        backends.append("RPC");
    }
    if backends.len == 0 { backends.append("CPU"); }
}

struct Test {
    inst: Inst,
    n_batch: i64,
    n_ubatch: i64,
    test_time: u8[..64],
}

var samples_ns: i64[>..] = [];   // the current test's

fn avg_ns() -> i64 {
    guard samples_ns.len > 0 else { return 0; }
    var sum: u64 = 0;
    for s in samples_ns { sum += s as! u64; }
    return (sum / samples_ns.len as! u64) as! i64;
}

// stdev<uint64_t>: in unsigned integers, the difference wrapping when below 0
fn stdev_ns() -> i64 {
    let n = samples_ns.len;
    guard n > 1 else { return 0; }
    let mean = avg_ns() as! u64;
    var sq_sum: u64 = 0;
    for s in samples_ns { sq_sum += (s as! u64) * (s as! u64); }
    let a = sq_sum / (n - 1) as! u64;
    let b = mean * mean * n as! u64 / (n - 1) as! u64;
    let d: f64 = if a >= b { (a - b) as f64 } else { 18446744073709551616.0 - (b - a) as f64 };
    return sqrt(d) as! i64;
}

fn get_ts(t: Test&, out: f64[>..]&) {
    let n_tokens = t.inst.n_prompt + t.inst.n_gen;
    for s in samples_ns { out.push(1e9 * n_tokens / s); }
}

fn avg_d(v: const f64[:]) -> f64 {
    guard v.len > 0 else { return 0.0; }
    var sum = 0.0;
    for x in v { sum += x; }
    return sum / v.len;
}

fn stdev_d(v: const f64[:]) -> f64 {
    guard v.len > 1 else { return 0.0; }
    let mean = avg_d(v);
    var sq_sum = 0.0;
    for x in v { sq_sum += x * x; }
    let n: f64 = v.len;
    return sqrt(sq_sum / (n - 1.0) - mean * mean * n / (n - 1.0));
}

fn to_string_f(out: u8[>..]&, v: f64) { number::fmt_f(out, 0, 6, v); }

// test::get_values, each into vals (a list) in the order of FIELDS
fn get_values(t: Test&, vals: u8[>..]&) {
    let x = t.inst;
    var ts: f64[>..] = [];
    get_ts(t, ts);
    var s: u8[>..] = [];
    fn add(v: const u8[:]) { list_add(vals, v); }
    fn add_i(v: i64) { s.clear(); format(s, v); list_add(vals, s); }
    add(BUILD_COMMIT);
    add_i(BUILD_NUMBER);
    add(cpu_info);
    add(gpu_info);
    add(backends);
    add(list_get(models, x.model));
    add(model_type);
    add_i(model_size);
    add_i(model_n_params);
    add_i(t.n_batch);
    add_i(t.n_ubatch);
    add_i(x.n_threads);
    add(list_get(cpu_mask, x.cpu_mask));
    add_i(x.cpu_strict);
    add_i(x.poll);
    add(KV_TYPE_NAMES[x.type_k]);
    add(KV_TYPE_NAMES[x.type_v]);
    add_i(x.n_gpu_layers);
    add_i(x.n_cpu_moe);
    add(SPLIT_MODES[x.split_mode]);
    add_i(x.main_gpu);
    add_i(x.no_kv_offload);
    add_i(x.flash_attn);
    add(list_get(devices, x.devices));
    add(list_get(tensor_split, x.tensor_split));
    add(list_get(buft_overrides, x.overrides));
    add(LOAD_MODES[x.load_mode]);
    add(LAZY_MODES[x.lazy_mode]);
    add_i(x.embeddings);
    add_i(x.no_op_offload);
    add_i(x.no_host);
    add_i(x.repack);
    add_i(x.fit_target);
    add_i(x.fit_min_ctx);
    add_i(x.n_prompt);
    add_i(x.n_gen);
    add_i(x.n_depth);
    add(t.test_time);
    s.clear(); format(s, avg_ns() as! u64); add(s);
    s.clear(); format(s, stdev_ns() as! u64); add(s);
    s.clear(); to_string_f(s, avg_d(ts)); add(s);
    s.clear(); to_string_f(s, stdev_d(ts)); add(s);
}

fn get_value(vals: const u8[:], field: const u8[:]) -> const u8[:] {
    for f, k in FIELDS { if f == field { return list_get(vals, k); } }
    abort("no such field");
    return vals[0..0];
}

//
// printers
//

fn write_to(err: bool, s: const u8[:]) {
    if err { write_stderr(s); } else { write_stdout(s); flush_stdout(); }
}

fn escape_csv(out: u8[>..]&, v: const u8[:]) {
    out.push('"');
    for c in v {
        if c == '"' { out.push('"'); }
        out.push(c);
    }
    out.push('"');
}

// escape_json: a byte of 0x80 and above is a negative char there, so below
// 0x20 too, and "\\u%04x" of it fills the 8 bytes of its buffer: ￿f
fn escape_json(out: u8[>..]&, v: const u8[:]) {
    for c in v {
        if c == '"' { out.append("\\\""); }
        else if c == '\\' { out.append("\\\\"); }
        else if c >= 0x80 { out.append("\\ufffff"); }
        else if c <= 0x1f { out.append("\\u00"); format_int(out, c, 16, 2, '0'); }
        else { out.push(c); }
    }
}

fn format_json_value(out: u8[>..]&, field: const u8[:], v: const u8[:]) {
    match field_type(field) {
        String => { out.push('"'); escape_json(out, v); out.push('"'); },
        Bool => out.append(if v == "0" { "false" } else { "true" }),
        _ => out.append(v),
    }
}

// an ostream's double: "%g"
fn fmt_g(out: u8[>..]&, v: f64) {
    var buf: u8[64] = [0; 64];
    let n = number::c_fmt_g(buf[..], v);
    out.append(buf[..n]);
}

fn join_samples(out: u8[>..]&, t: Test&) -> u8[>..] {
    var ts: u8[>..] = [];
    var vs: f64[>..] = [];
    get_ts(t, vs);
    for v, k in vs { if k > 0 { ts.append(", "); } fmt_g(ts, v); }
    for s, k in samples_ns { if k > 0 { out.append(", "); } format(out, s); }
    return ts;
}

// markdown: the fields chosen, their widths and names
var md_fields: u8[>..] = [];

fn md_width(f: const u8[:]) -> i64 {
    if f == "model" { return -30; }
    if f == "t/s" { return 20; }
    if f == "size" || f == "params" { return 10; }
    if f == "n_gpu_layers" { return 3; }
    if f == "n_threads" { return 7; }
    if f == "n_batch" { return 7; }
    if f == "n_ubatch" { return 8; }
    if f == "type_k" || f == "type_v" { return 6; }
    if f == "split_mode" { return 6; }
    if f == "load_mode" { return 10; }
    if f == "flash_attn" { return 3; }
    if f == "devices" { return -12; }
    if f == "test" { return 15; }
    if f == "no_op_offload" { return 4; }
    if f == "no_host" { return 4; }
    if f == "repack" { return 3; }
    let w = max(f.len, 10);
    return if field_type(f) == FieldType.String { -w } else { w };
}

fn md_name(f: const u8[:]) -> const u8[:] {
    if f == "n_gpu_layers" { return "ngl"; }
    if f == "split_mode" { return "sm"; }
    if f == "n_threads" { return "threads"; }
    if f == "no_kv_offload" { return "nkvo"; }
    if f == "flash_attn" { return "fa"; }
    if f == "load_mode" { return "lm"; }
    if f == "embeddings" { return "embd"; }
    if f == "no_op_offload" { return "nopo"; }
    if f == "no_host" { return "noh"; }
    if f == "repack" { return "rpk"; }
    if f == "devices" { return "dev"; }
    if f == "tensor_split" { return "ts"; }
    if f == "tensor_buft_overrides" { return "ot"; }
    if f == "fit_target" { return "fitt"; }
    if f == "fit_min_ctx" { return "fitc"; }
    return f;
}

// " %*s |": right-aligned for a width above 0, left-aligned below
fn pad_cell(out: u8[>..]&, width: i64, v: const u8[:]) {
    out.push(' ');
    let w = abs(width);
    if width < 0 { out.append(v); }
    for k in max(0, w - v.len) { out.push(' '); }
    if width > 0 { out.append(v); }
    out.append(" |");
}

fn print_header(f: Format, err: bool) {
    var o: u8[>..] = [];
    match f {
        Csv => {
            for fl, k in FIELDS { if k > 0 { o.push(','); } o.append(fl); }
            o.push('\n');
        },
        Json => o.append("[\n"),
        Markdown => {
            md_fields.clear();
            list_add(md_fields, "model");
            list_add(md_fields, "size");
            list_add(md_fields, "params");
            list_add(md_fields, "backend");
            let is_cpu_backend = contains(backends, "CPU") || contains(backends, "BLAS") || contains(backends, "ZenDNN");
            if !is_cpu_backend { list_add(md_fields, "n_gpu_layers"); }
            if !is_default(n_cpu_moe, 0) { list_add(md_fields, "n_cpu_moe"); }
            if !is_default(n_threads, n_threads_default()) || is_cpu_backend { list_add(md_fields, "n_threads"); }
            if !is_default_str(cpu_mask, "0x0") { list_add(md_fields, "cpu_mask"); }
            if !is_default(cpu_strict, 0) { list_add(md_fields, "cpu_strict"); }
            if !is_default(poll, 50) { list_add(md_fields, "poll"); }
            if !is_default(n_batch, 2048) { list_add(md_fields, "n_batch"); }
            if !is_default(n_ubatch, 512) { list_add(md_fields, "n_ubatch"); }
            if !is_default(type_k, 0) { list_add(md_fields, "type_k"); }
            if !is_default(type_v, 0) { list_add(md_fields, "type_v"); }
            if !is_default(main_gpu, 0) { list_add(md_fields, "main_gpu"); }
            if !is_default(split_mode, 1) { list_add(md_fields, "split_mode"); }
            if !is_default(no_kv_offload, 0) { list_add(md_fields, "no_kv_offload"); }
            if !is_default(flash_attn, -1) { list_add(md_fields, "flash_attn"); }
            if !is_default_str(devices, "auto") { list_add(md_fields, "devices"); }
            if !is_default_str(tensor_split, "0.00") { list_add(md_fields, "tensor_split"); }
            if !is_default_str(buft_overrides, "none") { list_add(md_fields, "tensor_buft_overrides"); }
            if !is_default(load_mode, 0) { list_add(md_fields, "load_mode"); }
            if !is_default(lazy_mode, 1) { list_add(md_fields, "lazy_mode"); }
            if !is_default(embeddings, 0) { list_add(md_fields, "embeddings"); }
            if !is_default(no_op_offload, 0) { list_add(md_fields, "no_op_offload"); }
            if !is_default(no_host, 0) { list_add(md_fields, "no_host"); }
            if !is_default(repack, 1) { list_add(md_fields, "repack"); }
            if !is_default(fit_target, 0) { list_add(md_fields, "fit_target"); }
            if !is_default(fit_min_ctx, 0) { list_add(md_fields, "fit_min_ctx"); }
            list_add(md_fields, "test");
            list_add(md_fields, "t/s");
            o.push('|');
            for k in list_len(md_fields) {
                let fl = list_get(md_fields, k);
                pad_cell(o, md_width(fl), md_name(fl));
            }
            o.append("\n|");
            for k in list_len(md_fields) {
                let w = md_width(list_get(md_fields, k));
                o.push(' ');
                for j in abs(w) - 1 { o.push('-'); }
                o.append(if w > 0 { ": |" } else { "- |" });
            }
            o.push('\n');
        },
        Sql => {
            o.append("CREATE TABLE IF NOT EXISTS llama_bench (\n");
            for fl, k in FIELDS {
                let ty = match field_type(fl) { String => "TEXT", Float => "REAL", _ => "INTEGER" };
                o.append(str("  ", fl, " ", ty, if k < FIELDS.len - 1 { "," } else { "" }, "\n"));
            }
            o.append(");\n\n");
        },
        _ => {},
    }
    write_to(err, o);
}

fn contains(s: const u8[:], sub: const u8[:]) -> bool {
    guard s.len >= sub.len else { return false; }
    for i in s.len - sub.len + 1 { if s[i..i + sub.len] == sub { return true; } }
    return false;
}

var json_first = [true, true];

fn print_test(f: Format, err: bool, t: Test&) {
    var vals: u8[>..] = [];
    get_values(t, vals);
    var o: u8[>..] = [];
    match f {
        Csv => {
            for k in FIELDS.len { if k > 0 { o.push(','); } escape_csv(o, list_get(vals, k)); }
            o.push('\n');
        },
        Json => {
            let which = if err { 1 } else { 0 };
            if json_first[which] { json_first[which] = false; } else { o.append(",\n"); }
            o.append("  {\n");
            for fl, k in FIELDS {
                o.append(str("    \"", fl, "\": "));
                format_json_value(o, fl, list_get(vals, k));
                o.append(",\n");
            }
            o.append("    \"samples_ns\": [ ");
            let ts = join_samples(o, t);
            o.append(str(" ],\n    \"samples_ts\": [ ", ts, " ]\n  }"));
        },
        Jsonl => {
            o.push('{');
            for fl, k in FIELDS {
                o.append(str("\"", fl, "\": "));
                format_json_value(o, fl, list_get(vals, k));
                o.append(", ");
            }
            o.append("\"samples_ns\": [ ");
            let ts = join_samples(o, t);
            o.append(str(" ],\"samples_ts\": [ ", ts, " ]}\n"));
        },
        Markdown => {
            o.push('|');
            var ts: f64[>..] = [];
            get_ts(t, ts);
            for k in list_len(md_fields) {
                let fl = list_get(md_fields, k);
                var v: u8[>..] = [];
                if fl == "model" { v.append(model_type); }
                else if fl == "size" {
                    if model_size < 1024 * 1024 * 1024 { number::fmt_f(v, 0, 2, model_size / 1024.0 / 1024.0); v.append(" MiB"); }
                    else { number::fmt_f(v, 0, 2, model_size / 1024.0 / 1024.0 / 1024.0); v.append(" GiB"); }
                } else if fl == "params" {
                    if model_n_params < 1000 * 1000 * 1000 { number::fmt_f(v, 0, 2, model_n_params / 1e6); v.append(" M"); }
                    else { number::fmt_f(v, 0, 2, model_n_params / 1e9); v.append(" B"); }
                } else if fl == "backend" { v.append(backends); }
                else if fl == "test" {
                    let x = t.inst;
                    if x.n_prompt > 0 && x.n_gen == 0 { format(v, "pp", x.n_prompt); }
                    else if x.n_gen > 0 && x.n_prompt == 0 { format(v, "tg", x.n_gen); }
                    else { format(v, "pp", x.n_prompt, "+tg", x.n_gen); }
                    if x.n_depth > 0 { format(v, " @ d", x.n_depth); }
                } else if fl == "t/s" {
                    number::fmt_f(v, 0, 2, avg_d(ts));
                    v.append(" ± ");
                    number::fmt_f(v, 0, 2, stdev_d(ts));
                } else { v.append(get_value(vals, fl)); }
                // the width counts "±" as one, its two bytes as two
                pad_cell(o, md_width(fl) + (if fl == "t/s" { 1 } else { 0 }), v);
            }
            o.push('\n');
        },
        Sql => {
            o.append("INSERT INTO llama_bench (");
            for fl, k in FIELDS { if k > 0 { o.append(", "); } o.append(fl); }
            o.append(") VALUES (");
            for k in FIELDS.len { o.append(str("'", list_get(vals, k), "'", if k < FIELDS.len - 1 { ", " } else { "" })); }
            o.append(");\n");
        },
        _ => {},
    }
    write_to(err, o);
}

fn print_footer(f: Format, err: bool) {
    match f {
        Json => write_to(err, "\n]\n"),
        Markdown => write_to(err, str("\nbuild: ", BUILD_COMMIT, " (", BUILD_NUMBER, ")\n")),
        _ => {},
    }
}

//
// the tests
//

fn test_prompt(c: context::Context&, m: model::Model&, n_tokens_total: i64, nb: i64) {
    let n_vocab = vocab::n_tokens() as! i32;
    var tokens: i32[>..] = [];
    var pos: i64[>..] = [];
    var seqs: u64[>..] = [];
    var logits: f32[>..] = [];
    var n_processed = 0;
    while n_processed < n_tokens_total {
        let n = min(n_tokens_total - n_processed, nb);
        tokens.clear();
        pos.clear();
        seqs.clear();
        tokens.push(if n_processed == 0 && vocab::add_bos { vocab::special_bos_id } else { c_rand() % n_vocab });
        for i in 1..n { tokens.push(c_rand() % n_vocab); }
        // llama_batch_get_one: after the cache's last position, the last token's logits
        for i in n { pos.push(c.n_past + i); seqs.push(1); }
        logits.clear();
        let outputs = [(n - 1) as! i32];
        context::decode_seqs(c, m, tokens, pos, seqs, logits, outputs, c.n_ubatch);
        n_processed += n;
    }
}

fn test_gen(c: context::Context&, m: model::Model&, n: i64) {
    let n_vocab = vocab::n_tokens() as! i32;
    var token = if vocab::add_bos { vocab::special_bos_id } else { c_rand() % n_vocab };
    var logits: f32[>..] = [];
    let outputs: i32[1] = [0];
    for i in n {
        logits.clear();
        let tokens = [token];
        let pos = [c.n_past];
        let seqs: u64[1] = [1];
        context::decode_seqs(c, m, tokens, pos, seqs, logits, outputs, c.n_ubatch);
        token = c_rand() % n_vocab;
    }
}

// What a test needs that this port does not run yet.
fn unsupported(x: Inst) -> const u8[:] {
    if x.fit_target != 0 || x.fit_min_ctx != 0 { return "--fit-target/--fit-ctx"; }
    if x.type_k != 0 || x.type_v != 0 { return "a KV cache type other than f16"; }
    if x.flash_attn == 0 { return "-fa off"; }
    if x.no_kv_offload != 0 { return "-nkvo 1"; }
    if x.no_op_offload != 0 { return "-nopo 1"; }
    if x.embeddings != 0 { return "-embd 1"; }
    if x.no_host != 0 { return "--no-host 1"; }
    if x.split_mode >= 2 { return "-sm row/tensor"; }
    if x.main_gpu != 0 { return "-mg other than 0"; }
    if list_get(cpu_mask, x.cpu_mask) != "0x0" || x.cpu_strict != 0 || x.poll != 50 { return "-C/--cpu-strict/--poll"; }
    let d = list_get(devices, x.devices);
    if d != "auto" {
        // the one GPU the model goes to by default, named
        let g = model::gpu_device();
        var name: u8[>..] = [];
        if g >= 0 { ffi::cstr(ggml::dev_name(ggml::dev_get(g)), name); }
        if g < 0 || d != name { return "-dev other than the default device"; }
    }
    let ts = list_get(tensor_split, x.tensor_split);
    if contains(ts, "/") { return "-ts over several devices"; }
    let ot = list_get(buft_overrides, x.overrides);
    if ot != "none" {
        // only to the CPU
        each_split(ot, ';') { if !(it.len >= 4 && it[it.len - 4..] == "=CPU") { return "-ot to a buffer type other than CPU"; } };
    }
    return "";
}

// to_llama_mparams, into the globals model::load reads
fn apply_mparams(x: Inst) {
    model::n_gpu_layers = x.n_gpu_layers;
    model::load_mode = match x.load_mode { 0 => model::LoadMode.Auto, 1 => model::LoadMode.None, 2 => model::LoadMode.Mmap,
                                          3 => model::LoadMode.Mlock, 4 => model::LoadMode.MmapMlock, _ => model::LoadMode.Dio };
    model::lazy_mode = match x.lazy_mode { 0 => model::LazyMode.Off, 1 => model::LazyMode.Auto, _ => model::LazyMode.On };
    model::repack = x.repack != 0;
    model::cpu_overrides.clear();
    let ot = list_get(buft_overrides, x.overrides);
    if ot != "none" {
        each_split(ot, ';') {
            if model::cpu_overrides.len > 0 { model::cpu_overrides.push(','); }
            model::cpu_overrides.append(it[..it.len - 4]);
        };
    }
    for i in x.n_cpu_moe {
        if model::cpu_overrides.len > 0 { model::cpu_overrides.push(','); }
        model::cpu_overrides.append(str("blk\\.", i, FFN_EXPS_REGEX));
    }
}

fn main() {
    let args = console::utf8_args();
    parse_params(args);
    // the registry's devices, made when it is first used (llama.cpp's static
    // build registers its backends then): the CPU device looked up
    ggml::dev_count();

    if !verbose { llama::quiet = true; }
    if numa != 0 { die("--numa is not supported by this port yet"); }
    if prio != 0 { die("--prio is not supported by this port yet"); }

    devices_info();
    if output_format != Format.None { print_header(output_format, false); }
    if output_format_stderr != Format.None { print_header(output_format_stderr, true); }

    var insts: Inst[>..] = [];
    instances(insts);

    var m = model::Model { .. };
    var loaded = false;
    var prev = Inst { .. };
    var cstate_depth = 0;
    for x, idx in insts {
        let params_idx = idx + 1;
        if progress { write_stderr(str("llama-bench: benchmark ", params_idx, "/", insts.len, ": starting\n")); }
        let why = unsupported(x);
        if why.len > 0 { die(str(why, " is not supported by this port yet")); }

        // the same model between tests when possible
        if !loaded || !equal_mparams(x, prev) {
            if loaded { die("loading a second model (another -m, -ngl, -ncmoe, -lm, -lzm, --repack, -ot) is not supported by this port yet"); }
            apply_mparams(x);
            model::load(m, list_get(models, x.model));
            model_type.clear();
            model::desc(m, model_type);
            model_size = model::size(m);
            model_n_params = model::n_params(m);
            loaded = true;
            prev = x;
        }

        var c = context::Context { .. };
        c.n_ubatch = min(x.n_ubatch, x.n_batch);
        c.n_threads = x.n_threads as! i32;
        context::init(c, m, x.n_prompt + x.n_gen + x.n_depth);

        var t = Test { inst: x, n_batch: x.n_batch, n_ubatch: x.n_ubatch, test_time: [] };
        // RFC 3339 (msvcrt's strftime has no %F: empty there, as in llama.cpp)
        var buf: u8[128] = [0; 128];
        let n = number::c_strftime_utc(buf[..], "%FT%TZ", time_ns() / 1000000000);
        t.test_time.append(buf[..n]);
        samples_ns.clear();

        context::clear(c);
        if delay > 0 { sleep(delay); }

        // warmup
        if !no_warmup {
            if x.n_prompt > 0 {
                if progress { write_stderr(str("llama-bench: benchmark ", params_idx, "/", insts.len, ": warmup prompt run\n")); }
                test_prompt(c, m, x.n_prompt, x.n_batch);
            }
            if x.n_gen > 0 {
                if progress { write_stderr(str("llama-bench: benchmark ", params_idx, "/", insts.len, ": warmup generation run\n")); }
                test_gen(c, m, 1);
            }
        }

        for i in reps {
            context::clear(c);
            if x.n_depth > 0 {
                // llama.cpp keeps the state at the depth of the last test that read
                // one and restores it; this port reads the depth again (not timed)
                let is_cached = x.n_depth == cstate_depth;
                if progress {
                    write_stderr(str("llama-bench: benchmark ", params_idx, "/", insts.len, ": depth run ", i + 1, "/", reps,
                                     if is_cached { " (cached)\n" } else { "\n" }));
                }
                test_prompt(c, m, x.n_depth, x.n_batch);
                cstate_depth = x.n_depth;
            }
            let t_start = time_ns();
            if x.n_prompt > 0 {
                if progress { write_stderr(str("llama-bench: benchmark ", params_idx, "/", insts.len, ": prompt run ", i + 1, "/", reps, "\n")); }
                test_prompt(c, m, x.n_prompt, x.n_batch);
            }
            if x.n_gen > 0 {
                if progress { write_stderr(str("llama-bench: benchmark ", params_idx, "/", insts.len, ": generation run ", i + 1, "/", reps, "\n")); }
                test_gen(c, m, x.n_gen);
            }
            samples_ns.push(time_ns() - t_start);
        }

        if output_format != Format.None { print_test(output_format, false, t); }
        if output_format_stderr != Format.None { print_test(output_format_stderr, true, t); }
        context::free(c);
    }

    if output_format != Format.None { print_footer(output_format, false); }
    if output_format_stderr != Format.None { print_footer(output_format_stderr, true); }
}
