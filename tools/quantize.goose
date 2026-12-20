// llama.cpp's tools/quantize: a model converted to a file type (Q4_K_M,
// IQ4_XS, ...): each tensor to the type the file type picks for it, with an
// importance matrix for the low-bit ones (--imatrix), or a dry run that
// shows the sizes.
//   quantize [options] model-f32.gguf [model-quant.gguf] type [nthreads]
// --target-bpw, --target-size, --target-exclude, --target-scoring and
// --state-file (the search for a target size) are parsed but not supported yet.
// port-of: tools/quantize/quantize.cpp, tools/quantize/main.cpp
import std;
import os;
import ffi;
import ggml from "../ggml";
import ggml_cpu from "../ggml/cpu";
import ggml_shim from "../llama/ggml_shim";
import ggml.gguf;
import llama from "../llama";
import platform from "../llama/platform";
import llama.quant;
import common from "../common";
import common.console;
import common.number;
import common.imatrix_loader;

// QUANT_OPTIONS: name, llama_ftype, description
let QUANT_NAMES = ["Q1_0", "Q2_0", "Q4_0", "Q4_1", "MXFP4_MOE", "Q5_0", "Q5_1", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ2_M", "IQ1_S",
                   "IQ1_M", "TQ1_0", "TQ2_0", "PTQ1_0", "Q2_K", "Q2_K_S", "IQ3_XXS", "IQ3_S", "IQ3_M", "Q3_K", "IQ3_XS", "Q3_K_S", "Q3_K_M",
                   "Q3_K_L", "IQ4_NL", "IQ4_XS", "Q4_K", "Q4_K_S", "Q4_K_M", "Q5_K", "Q5_K_S", "Q5_K_M", "Q6_K", "Q8_0", "F16",
                   "BF16", "F32", "COPY"];
let QUANT_FTYPES = [40, 41, 2, 3, 38, 8, 9, 19, 20, 28, 29, 24, 31, 36, 37, 143, 10, 21, 23, 26, 27, 12, 22, 11, 12, 13, 25, 30, 15, 14,
                    15, 17, 16, 17, 18, 7, 1, 32, 0, 0];
let QUANT_DESCS = [" 1.125 bpw quantization", " 2.25 bpw quantization (group 64)", " 4.34G, +0.4685 ppl @ Llama-3-8B",
                   " 4.78G, +0.4511 ppl @ Llama-3-8B", " MXFP4 MoE", " 5.21G, +0.1316 ppl @ Llama-3-8B",
                   " 5.65G, +0.1062 ppl @ Llama-3-8B", " 2.06 bpw quantization", " 2.31 bpw quantization",
                   " 2.5  bpw quantization", " 2.7  bpw quantization", " 1.56 bpw quantization", " 1.75 bpw quantization",
                   " 1.69 bpw ternarization", " 2.06 bpw ternarization", " 1.75 bpw ternarization (group 128)", " 2.96G, +3.5199 ppl @ Llama-3-8B",
                   " 2.96G, +3.1836 ppl @ Llama-3-8B", " 3.06 bpw quantization", " 3.44 bpw quantization",
                   " 3.66 bpw quantization mix", "alias for Q3_K_M", " 3.3 bpw quantization", " 3.41G, +1.6321 ppl @ Llama-3-8B",
                   " 3.74G, +0.6569 ppl @ Llama-3-8B", " 4.03G, +0.5562 ppl @ Llama-3-8B", " 4.50 bpw non-linear quantization",
                   " 4.25 bpw non-linear quantization", "alias for Q4_K_M", " 4.37G, +0.2689 ppl @ Llama-3-8B",
                   " 4.58G, +0.1754 ppl @ Llama-3-8B", "alias for Q5_K_M", " 5.21G, +0.1049 ppl @ Llama-3-8B",
                   " 5.33G, +0.0569 ppl @ Llama-3-8B", " 6.14G, +0.0217 ppl @ Llama-3-8B", " 7.96G, +0.0026 ppl @ Llama-3-8B",
                   "14.00G, +0.0020 ppl @ Mistral-7B", "14.00G, -0.0050 ppl @ Mistral-7B", "26.00G              @ 7B",
                   "only copy tensors, no quantizing"];

fn lower(c: u8) -> u8 { if c >= 'A' && c <= 'Z' { c + 32 } else { c } }

fn striequals(a: const u8[:], b: const u8[:]) -> bool {
    guard a.len == b.len else { return false; }
    for c, i in a { if lower(c) != lower(b[i]) { return false; } }
    return true;
}

// try_parse_ftype: a name (any case), or a number that is one's ftype; the option's index
fn try_parse_ftype(s: const u8[:]) -> i64 {
    var up = str(s);
    to_upper(up);
    for n, i in QUANT_NAMES { if striequals(n, up) { return i; } }
    var ok = 0;
    let v = number::c_stoi(up, 10, ok);
    if ok != 0 {
        for f, i in QUANT_FTYPES { if f == v { return i; } }
    }
    return -1;
}

fn usage(exe: const u8[:]) {
    var o: u8[>..] = [];
    format(o, "usage: ", exe, " [--help] [--allow-requantize] [--leave-output-tensor] [--pure] [--imatrix] [--include-weights]\n");
    o.append("       [--exclude-weights] [--output-tensor-type] [--token-embedding-type] [--tensor-type] [--tensor-type-file] [--prune-layers]\n");
    o.append("       [--keep-split] [--override-kv] [--dry-run] [--max-buffer-size] [--target-bpw] [--target-size] [--target-exclude]\n");
    o.append("       [--target-scoring] [--state-file] model-f32.gguf [model-quant.gguf] type [nthreads]\n\n");
    o.append("  --allow-requantize\n");
    o.append("                                      allow requantizing tensors that have already been quantized\n");
    o.append("                                      WARNING: this can severely reduce quality compared to quantizing\n");
    o.append("                                               from 16bit or 32bit!\n");
    o.append("  --leave-output-tensor\n");
    o.append("                                      leave output.weight un(re)quantized\n");
    o.append("                                      increases model size but may also increase quality, especially when requantizing\n");
    o.append("  --pure\n");
    o.append("                                      disable k-quant mixtures and quantize all tensors to the same type\n");
    o.append("  --imatrix file_name\n");
    o.append("                                      use data in file_name as importance matrix for quant optimizations\n");
    o.append("  --include-weights tensor_name\n");
    o.append("                                      use importance matrix for this/these tensor(s)\n");
    o.append("  --exclude-weights tensor_name\n");
    o.append("                                      do not use importance matrix for this/these tensor(s)\n");
    o.append("  --output-tensor-type ggml_type\n");
    o.append("                                      use this ggml_type for the output.weight tensor\n");
    o.append("  --token-embedding-type ggml_type\n");
    o.append("                                      use this ggml_type for the token embeddings tensor\n");
    o.append("  --tensor-type tensor_name=ggml_type\n");
    o.append("                                      quantize this tensor to this ggml_type\n");
    o.append("                                      this is an advanced option to selectively quantize tensors; may be specified multiple times.\n");
    o.append("                                      example: --tensor-type attn_q=q8_0\n");
    o.append("  --tensor-type-file tensor_types.txt\n");
    o.append("                                      list of tensors to quantize to a specific ggml_type\n");
    o.append("                                      this is an advanced option to selectively quantize a long list of tensors.\n");
    o.append("                                      the file should use the same format as above, separated by spaces or newlines.\n");
    o.append("  --prune-layers L0,L1,L2...\n");
    o.append("                                      comma-separated list of layer numbers to prune from the model\n");
    o.append("                                      WARNING: this is an advanced option, use with care.\n");
    o.append("  --keep-split\n");
    o.append("                                      generate quantized model in the same shards as input\n");
    o.append("  --override-kv KEY=TYPE:VALUE\n");
    o.append("                                      override model metadata by key in the quantized model; may be specified multiple times.\n");
    o.append("                                      WARNING: this is an advanced option, use with care.\n");
    o.append("  --dry-run\n");
    o.append("                                      calculate and show the final quantization size without performing quantization\n");
    o.append("                                      example: llama-quantize --dry-run model-f32.gguf Q4_K\n");
    o.append("  --max-buffer-size MiB\n");
    o.append("                                      max amount of tensor rows kept in memory while quantizing one tensor (default: 8192)\n");
    o.append("                                      lower it to quantize models with very large tensors on a machine with little RAM\n\n");
    o.append("  --target-bpw n\n");
    o.append("                                      target a bits per weight (bpw); must be a number between 0.0 and 16.0, 0 means the smallest possible model\n");
    o.append("                                      advanced option to automatically select quantization types to achieve a total bits per weight (bpw) target\n\n");
    o.append("  --target-size n\n");
    o.append("                                      target a file size; must be 0 or more, 0 means the smallest possible model\n");
    o.append("                                      advanced option to automatically select quantization types to achieve a total file size\n");
    o.append("                                      allowed units: b, k|kib, m|mib, g|gib, t|tib; defaults to b (bytes) if none is provided\n\n");
    o.append("  --state-file [filename]\n");
    o.append("                                      file name to use/save; if none is provided, the default name will be used\n\n");
    o.append("  --target-exclude type[,type...]\n");
    o.append("                                      comma-separated ggml_type (names or ordinals) that automatic quant type selection must ignore\n");
    o.append("                                      advanced option for --target-bpw/--target-size; may be specified multiple times\n\n");
    o.append("  --target-scoring auto|estimated|measured\n");
    o.append("                                      how automatic quant type selection scores each tensor (default: auto)\n");
    o.append("                                      estimated: from tensor's weights and the imatrix statistics\n");
    o.append("                                      measured: from degrade-one dKLs (llama-imatrix --dkl-probe stores them in the imatrix)\n");
    o.append("                                      auto: measured if the imatrix has them, estimated otherwise\n");
    o.append("                                      advanced option for --target-bpw/--target-size\n\n");
    o.append("note: --include-weights and --exclude-weights cannot be used together\n");
    o.append("      --target-bpw and --target-size cannot be used together\n");
    o.append("      --exclude-weights excludes tensor NAMES, while --target-exclude excludes quant TYPES\n\n");
    o.append("-----------------------------------------------------------------------------\n");
    o.append(" allowed quantization types\n");
    o.append("-----------------------------------------------------------------------------\n\n");
    for n, i in QUANT_NAMES {
        if n != "COPY" {
            o.append("  ");
            format_int(o, QUANT_FTYPES[i], 10, 2, ' ');
            o.append("  or  ");
        } else {
            o.append("          ");
        }
        o.append(n);
        for k in max(0, 7 - n.len) { o.push(' '); }
        o.append(str(" : ", QUANT_DESCS[i], "\n"));
    }
    write_stdout(o);
    exit(1);
}

// parse_ggml_type: a type's name, any case; TYPE_COUNT with a message if none
fn parse_ggml_type(arg: const u8[:]) -> i32 {
    for t in ggml::TYPE_COUNT {
        let name = ffi::cstr(ggml::type_name(t));
        if name.len > 0 && striequals(name, arg) { return t; }
    }
    write_stderr(str("\nparse_ggml_type: invalid ggml_type '", arg, "'\n\n"));
    return ggml::TYPE_COUNT;
}

// parse_tensor_type: <name>=<type>, the name lowercased
fn parse_tensor_type(data: const u8[:]) -> bool {
    var sep = -1;
    for c, i in data { if c == '=' { sep = i; break; } }
    if sep < 0 { write_stdout(str("\nparse_tensor_type: malformed tensor type '", data, "'\n\n")); return false; }
    if sep == 0 { write_stdout("\nparse_tensor_type: missing tensor name\n\n"); return false; }
    if data.len - sep == 1 { write_stdout("\nparse_tensor_type: missing quantization type\n\n"); return false; }
    var tn = str(data[..sep]);
    to_lower(tn);
    let t = parse_ggml_type(data[sep + 1..]);
    quant::add_tensor_type(tn, t);
    if t == ggml::TYPE_COUNT {
        write_stdout(str("\nparse_tensor_type: invalid quantization type '", data[sep + 1..], "'\n\n"));
        return false;
    }
    return true;
}

// parse_tensor_type_file: the file's words, each a --tensor-type
fn parse_tensor_type_file(filename: const u8[:]) -> bool {
    var text: u8[>..] = [];
    if !read_file(filename, text) {
        write_stdout(str("\nparse_tensor_type_file: failed to open file '", filename, "': No such file or directory\n\n"));
        return false;
    }
    var i = 0;
    while i < text.len {
        while i < text.len && (text[i] == ' ' || (text[i] >= '\t' && text[i] <= '\r')) { i++; }
        let s = i;
        while i < text.len && !(text[i] == ' ' || (text[i] >= '\t' && text[i] <= '\r')) { i++; }
        if i > s && !parse_tensor_type(text[s..i]) { return false; }
    }
    return true;
}

// parse_layer_prune: ids, comma-separated, sorted and each once
fn parse_layer_prune(data: const u8[:]) -> bool {
    var start = 0;
    var ids: i64[>..] = [];
    var i = 0;
    while i <= data.len {
        if i == data.len || data[i] == ',' {
            let tok = data[start..i];
            var ok = 0;
            var id = number::c_stoi(tok, 10, ok);
            if ok == 0 { id = -1; }
            if id < 0 {
                write_stdout(str("\nparse_layer_prune: invalid layer id '", tok, "'\n\n"));
                return false;
            }
            ids.push(id);
            start = i + 1;
        }
        i++;
    }
    sort(ids);
    for v, k in ids { if k == 0 || v != ids[k - 1] { quant::prune_layers.push(v); } }
    return true;
}

// string_parse_kv_override: KEY=TYPE:VALUE into quant's overrides
fn parse_kv_override(data: const u8[:]) -> bool {
    var sep = -1;
    for c, i in data { if c == '=' { sep = i; break; } }
    if sep < 0 || sep >= 128 {
        write_stderr(str("cmn  string_parse: string_parse_kv_override: malformed KV override '", data, "'\n"));
        return false;
    }
    let key = data[..sep];
    let v = data[sep + 1..];
    fn starts(p: const u8[:]) -> bool { v.len >= p.len && v[..p.len] == p }
    if starts("int:") {
        var ok = 0;
        let n = number::c_stoi(v[4..], 10, ok);
        quant::add_kv_override(key, 0, if ok != 0 { n } else { 0 }, 0.0, "");
    } else if starts("float:") {
        var used = 0;
        let f = number::c_strtod(v[6..], used);
        quant::add_kv_override(key, 1, 0, if used > 0 { f } else { 0.0 }, "");
    } else if starts("bool:") {
        let b = v[5..];
        if b == "true" { quant::add_kv_override(key, 2, 1, 0.0, ""); }
        else if b == "false" { quant::add_kv_override(key, 2, 0, 0.0, ""); }
        else {
            write_stderr(str("cmn  string_parse: string_parse_kv_override: invalid boolean value for KV override '", data, "'\n"));
            return false;
        }
    } else if starts("str:") {
        if v.len - 4 > 127 {
            write_stderr(str("cmn  string_parse: string_parse_kv_override: malformed KV override '", data, "', value cannot exceed 127 chars\n"));
            return false;
        }
        quant::add_kv_override(key, 3, 0, 0.0, v[4..]);
    } else {
        write_stderr(str("cmn  string_parse: string_parse_kv_override: invalid type for KV override '", data, "'\n"));
        return false;
    }
    return true;
}

// std::filesystem::path(p).filename()
fn filename_of(p: const u8[:]) -> const u8[:] {
    var at = 0;
    for c, i in p { if c == '/' || c == '\\' { at = i + 1; } }
    return p[at..];
}

fn contains(s: const u8[:], sub: const u8[:]) -> bool {
    guard s.len >= sub.len else { return false; }
    for i in s.len - sub.len + 1 { if s[i..i + sub.len] == sub { return true; } }
    return false;
}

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
    return l[0..0];
}

fn list_len(l: const u8[:]) -> i64 { var n = 0; for c in l { if c == 0 { n++; } } return n; }

// prepare_imatrix (load_imatrix, then --exclude-weights/--include-weights):
// the values into quant's imatrix; the chunk count, or -1 without a file
fn prepare_imatrix(file: const u8[:], included: const u8[:], excluded: const u8[:], n_entries: i64&) -> i64 {
    if file.len == 0 { return -1; }
    if !imatrix::load(file) {
        write_stderr(str("load_imatrix: failed to load imatrix from '", file, "'\n"));
        exit(1);
    }
    if !imatrix::is_legacy && !imatrix::has_metadata {
        write_stderr(str("load_imatrix: missing imatrix metadata in file ", file, "\n"));
        exit(1);
    }
    var values: f32[>..] = [];
    var n_values = 0;
    var n_act = 0;
    var n_stat = 0;
    // which entries the weights' filters keep
    fn kept(name: const u8[:]) -> bool {
        for k in list_len(excluded) { if contains(name, list_get(excluded, k)) { return false; } }
        if list_len(included) > 0 {
            for k in list_len(included) { if contains(name, list_get(included, k)) { return true; } }
            return false;
        }
        return true;
    }
    for e in imatrix::entries {
        let name = imatrix::entry_name(e);
        let counts = imatrix::entry_counts(e);
        let sums = imatrix::entry_sums(e);
        let ncounts = counts.len;
        if ncounts == 0 {
            write_stderr(str("load_imatrix: no counts for entry '", name, "', skipping\n"));
            continue;
        }
        let nsums = sums.len;
        if nsums == 0 { continue; }
        let ne0 = nsums / ncounts;
        values.clear();
        if !imatrix::is_legacy {
            for j in ncounts {
                let count: f32 = counts[j];
                for i in ne0 { values.push(if count > 0.0 { sums[j * ne0 + i] / count } else { 1.0 }); }
            }
        } else {
            let ncall = counts[0];
            for i in nsums { values.push(if ncall > 0 { sums[i] / ncall } else { sums[i] }); }
        }
        guard kept(name) else { continue; }
        quant::add_imatrix(name, values);
        n_values++;
        if imatrix::entry_acts(e).len > 0 { n_act++; }
        if imatrix::entry_stats(e).len > 0 { n_stat++; }
    }
    if imatrix::datasets.len > 0 {
        var o = str("load_imatrix: imatrix datasets=['", list_get(imatrix::datasets, 0), "'");
        for i in 1..list_len(imatrix::datasets) { o.append(str(", '", list_get(imatrix::datasets, i), "'")); }
        o.append("]\n");
        write_stdout(o);
    }
    // the count of load_imatrix's map, before the weights' filters
    var n_loaded = 0;
    for e in imatrix::entries { if imatrix::entry_counts(e).len > 0 && imatrix::entry_sums(e).len > 0 { n_loaded++; } }
    write_stdout(str("load_imatrix: loaded ", n_loaded, " importance matrix entries from ", file, " computed on ",
                     imatrix::chunk_count, " chunks\n"));
    if n_values > 0 {
        quant::n_activations = if n_act > 0 { n_act } else { -1 };
        quant::n_statistics = if n_stat > 0 { n_stat } else { -1 };
    }
    n_entries = n_values;
    return imatrix::chunk_count;
}

fn main() {
    let args = console::utf8_args();
    let exe = args[0];
    if args.len < 3 { usage(exe); }
    var p = quant::Params { .. };
    var imatrix_file: u8[>..] = [];
    var included: u8[>..] = [];
    var excluded: u8[>..] = [];
    var target_given = false;
    var target_bpw_given = false;
    var target_size_given = false;
    var target_scoring_given = false;
    var i = 1;
    while i < args.len && args[i].len >= 2 && args[i][..2] == "--" {
        let a = args[i];
        let last = i == args.len - 1;
        if a == "--leave-output-tensor" { p.quantize_output_tensor = false; }
        else if a == "--output-tensor-type" || a == "--token-embedding-type" {
            if last { usage(exe); }
            i++;
            let t = parse_ggml_type(args[i]);
            if t == ggml::TYPE_COUNT { usage(exe); }
            if a == "--output-tensor-type" { p.output_tensor_type = t; } else { p.token_embedding_type = t; }
        }
        else if a == "--tensor-type" { if last { usage(exe); } i++; if !parse_tensor_type(args[i]) { usage(exe); } }
        else if a == "--tensor-type-file" { if last { usage(exe); } i++; if !parse_tensor_type_file(args[i]) { usage(exe); } }
        else if a == "--target-bpw" { if last { usage(exe); } i++; target_given = true; target_bpw_given = true; }
        else if a == "--target-size" { if last { usage(exe); } i++; target_given = true; target_size_given = true; }
        else if a == "--target-exclude" { if last { usage(exe); } i++; target_given = true; }
        else if a == "--target-scoring" {
            if last { usage(exe); }
            i++;
            // parse_target_scoring: a name, any case
            var name: u8[>..] = [];
            for ch0 in args[i] { name.push(if ch0 >= 'A' && ch0 <= 'Z' { ch0 + 32 } else { ch0 }); }
            if name != "auto" && name != "estimated" && name != "measured" {
                write_stdout(str("\nparse_target_scoring: invalid scoring '", args[i], "' for --target-scoring\n\n"));
                usage(exe);
            }
            target_scoring_given = true;
        }
        else if a == "--state-file" {
            if i + 1 < args.len && args[i + 1].len > 0 && args[i + 1][0] != '-' { i++; }
            target_given = true;
        }
        else if a == "--prune-layers" { if last { usage(exe); } i++; if !parse_layer_prune(args[i]) { usage(exe); } }
        else if a == "--override-kv" { if last { usage(exe); } i++; if !parse_kv_override(args[i]) { usage(exe); } }
        else if a == "--dry-run" { p.dry_run = true; }
        else if a == "--allow-requantize" { p.allow_requantize = true; }
        else if a == "--pure" { p.pure = true; }
        else if a == "--imatrix" { if last { usage(exe); } i++; imatrix_file.clear(); imatrix_file.append(args[i]); }
        else if a == "--include-weights" { if last { usage(exe); } i++; included.append(args[i]); included.push(0); }
        else if a == "--exclude-weights" { if last { usage(exe); } i++; excluded.append(args[i]); excluded.push(0); }
        else if a == "--keep-split" { p.keep_split = true; }
        else if a == "--max-buffer-size" {
            if last { usage(exe); }
            i++;
            var ok = 0;
            var mib = number::c_stoi(args[i], 10, ok);
            if ok == 0 { mib = 0; }
            if mib <= 0 {
                write_stderr(str("llama_quantize: invalid --max-buffer-size '", args[i], "'\n"));
                exit(1);
            }
            p.max_buf_size = mib * 1024 * 1024;
        }
        else { usage(exe); }
        i++;
    }
    if args.len - i < 2 {
        write_stdout(str(exe, ": bad arguments\n"));
        usage(exe);
    }
    if list_len(included) > 0 && list_len(excluded) > 0 { usage(exe); }
    if target_bpw_given && target_size_given { usage(exe); }
    if target_scoring_given && !target_bpw_given && !target_size_given {
        write_stderr("llama_quantize: --target-scoring needs --target-bpw or --target-size\n");
        exit(1);
    }
    if target_given {
        write_stderr("llama_quantize: --target-bpw, --target-size, --target-exclude, --target-scoring and --state-file are not supported by this port yet\n");
        exit(1);
    }

    var n_values = 0;
    let m_last_call = prepare_imatrix(imatrix_file, included, excluded, n_values);
    if n_values > 0 {
        quant::add_kv_override("quantize.imatrix.file", 3, 0, 0.0, filename_of(imatrix_file)[..min(127, filename_of(imatrix_file).len)]);
        if imatrix::datasets.len > 0 {
            let ds = filename_of(list_get(imatrix::datasets, 0));
            quant::add_kv_override("quantize.imatrix.dataset", 3, 0, 0.0, ds[..min(127, ds.len)]);
        }
        quant::add_kv_override("quantize.imatrix.entries_count", 0, n_values, 0.0, "");
        if m_last_call > 0 { quant::add_kv_override("quantize.imatrix.chunks_count", 0, m_last_call, 0.0, ""); }
    }

    // llama_backend_init: the registry, and its devices' lines
    ggml::dev_count();

    let fname_inp = args[i];
    i++;
    var fname_out: u8[>..] = [];
    var ftype_str: u8[>..] = [];
    let k = try_parse_ftype(args[i]);
    if k >= 0 {
        // <input> <ftype>: [input's directory]/ggml-model-<ftype>[.gguf]
        p.ftype = QUANT_FTYPES[k];
        ftype_str.append(QUANT_NAMES[k]);
        if !p.dry_run {
            var dir = 0;
            for c, j in fname_inp { if c == '/' || c == '\\' { dir = j + 1; } }
            fname_out.append(fname_inp[..dir]);
            fname_out.append(str("ggml-model-", ftype_str));
            if !p.keep_split { fname_out.append(".gguf"); }
        }
        i++;
        if ftype_str == "COPY" { p.only_copy = true; }
    } else {
        // <input> <output> <ftype>
        fname_out.append(args[i]);
        if p.keep_split && contains(fname_out, ".gguf") { fname_out.resize(fname_out.len - 5, 0); }
        i++;
        if args.len <= i {
            write_stderr("llama_quantize: missing ftype\n");
            exit(1);
        }
        let k2 = try_parse_ftype(args[i]);
        if k2 < 0 {
            write_stderr(str("llama_quantize: invalid ftype '", args[i], "'\n"));
            exit(1);
        }
        p.ftype = QUANT_FTYPES[k2];
        ftype_str.append(QUANT_NAMES[k2]);
        if ftype_str == "COPY" { p.only_copy = true; }
        i++;
    }
    if args.len > i {
        var ok = 0;
        let n = number::c_stoi(args[i], 10, ok);
        if ok == 0 {
            write_stderr(str("llama_quantize: invalid nthread '", args[i], "' (stoi)\n"));
            exit(1);
        }
        p.nthread = n;
    }
    if !p.dry_run && fname_inp == fname_out[..] {
        write_stderr(str("llama_quantize: error: input and output files are the same: '", fname_inp, "'\n"));
        exit(1);
    }

    write_stderr("version: 1.0.0-dev (build 0, commit goose)\nbuilt with Goose for this target\n");
    var o: u8[>..] = [];
    if p.dry_run { o.append(str("llama_quantize: calculating quantization size for '", fname_inp, "' as ", ftype_str)); }
    else { o.append(str("llama_quantize: quantizing '", fname_inp, "' to '", fname_out, "' as ", ftype_str)); }
    if p.nthread > 0 { o.append(str(" using ", p.nthread, " threads")); }
    o.push('\n');
    write_stderr(o);

    let t_main_start = ggml::time_us();
    quant::params = p;
    let t_start = ggml::time_us();
    if quant::quantize(fname_inp, fname_out) != 0 {
        write_stderr(str("llama_quantize: failed to quantize model from '", fname_inp, "'\n"));
        exit(1);
    }
    let t_quantize = ggml::time_us() - t_start;
    let t_main_end = ggml::time_us();
    o.clear();
    o.append("\nllama_quantize: quantize time = ");
    number::fmt_f(o, 8, 2, t_quantize / 1000.0);
    o.append(" ms\nllama_quantize:    total time = ");
    number::fmt_f(o, 8, 2, (t_main_end - t_main_start) / 1000.0);
    o.append(" ms\n");
    write_stdout(o);
}
