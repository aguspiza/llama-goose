// llama.cpp's tools/gguf-split: a GGUF file split into several, by tensors
// (--split-max-tensors) or by size (--split-max-size), or such splits
// merged back into one (--merge).
//   gguf_split [--split|--merge] [--split-max-tensors N|--split-max-size N(M|G)] [--no-tensor-first-split] [--dry-run] GGUF_IN GGUF_OUT
// port-of: tools/gguf-split/gguf-split.cpp
import std;
import os;
import ggml from "../ggml";
import ggml_cpu from "../ggml/cpu";
import ggml_shim from "../llama/ggml_shim";
import ggml.gguf;
import llama from "../llama";
import platform from "../llama/platform";
import llama.split;
import common from "../common";
import common.console;

let KV_SPLIT_NO = "split.no";
let KV_SPLIT_COUNT = "split.count";
let KV_SPLIT_TENSORS_COUNT = "split.tensors.count";
let GGUF_DEFAULT_ALIGNMENT = 32;

enum Operation { None, Split, Merge }
enum Mode { None, Tensor, Size }

struct Params {
    operation: Operation = Operation.None,
    mode: Mode = Mode.None,
    n_bytes_split: i64 = 0,
    n_split_tensors: i64 = 128,
    no_tensor_first_split: bool = false,
    dry_run: bool = false,
    delete_splits: bool = false,
}

// GGUF_IN and GGUF_OUT
var input: u8[>..] = [];
var output: u8[>..] = [];

fn gguf_pad(n: i64) -> i64 { (n + GGUF_DEFAULT_ALIGNMENT - 1) / GGUF_DEFAULT_ALIGNMENT * GGUF_DEFAULT_ALIGNMENT }

fn print_usage(executable: const u8[:]) {
    var o: u8[>..] = [];
    format(o, "\nusage: ", executable, " [options] GGUF_IN GGUF_OUT\n\nApply a GGUF operation on IN to OUT.\noptions:\n");
    o.append("  -h, --help              show this help message and exit\n");
    o.append("  --version               show version and build info\n");
    o.append("  --split                 split GGUF to multiple GGUF (enabled by default)\n");
    o.append("  --merge                 merge multiple GGUF to a single GGUF\n");
    format(o, "  --split-max-tensors     max tensors in each split (default: ", 128, ")\n");
    o.append("  --split-max-size N(M|G) max size per split\n");
    o.append("  --no-tensor-first-split do not add tensors to the first split (disabled by default)\n");
    o.append("  --dry-run               only print out a split plan and exit, without writing any new files\n");
    o.append("  --delete-splits         delete the split files during merge to free up disk space WARNING: this option is unsafe and will leave you in an unrecoverable state if something fails during the merge\n\n");
    write_stdout(o);
}

// The leading integer of s, as sscanf's %d and atoi read it (0 if none).
fn leading_int(s: const u8[:]) -> i64 {
    var i = 0;
    while i < s.len && (s[i] == ' ' || (s[i] >= '\t' && s[i] <= '\r')) { i++; }
    var neg = false;
    if i < s.len && (s[i] == '-' || s[i] == '+') { neg = s[i] == '-'; i++; }
    var n = 0;
    while i < s.len && s[i] >= '0' && s[i] <= '9' { n = n * 10 + (s[i] - '0'); i++; }
    return if neg { -n } else { n };
}

// A parse error: its message, the usage, and exit.
fn fail(executable: const u8[:], msg: const u8[:]) {
    write_stderr(str(msg, "\n"));
    print_usage(executable);
    exit(1);
}

// "128M" or "4G" as a number of bytes
fn str_to_n_bytes(executable: const u8[:], s: const u8[:]) -> i64 {
    let n = leading_int(s);
    let unit = s[s.len - 1];
    if unit != 'M' && unit != 'G' {
        fail(executable, str("error: supported units are M (megabytes) or G (gigabytes), but got: ", s[s.len - 1..]));
    }
    if n <= 0 { fail(executable, "error: size must be a positive value"); }
    return if unit == 'M' { n * 1000 * 1000 } else { n * 1000 * 1000 * 1000 };
}

fn parse(args: const u8[:][:], p: Params&) {
    let exe = args[0];
    var arg: u8[>..] = [];
    var invalid_param = false;
    var i = 1;
    while i < args.len && args[i].len >= 2 && args[i][..2] == "--" {
        arg.clear();
        for c in args[i] { arg.push(if c == '_' { '-' } else { c }); }
        var found = false;
        if arg == "-h" || arg == "--help" {
            print_usage(exe);
            exit(0);
        } else if arg == "--version" {
            write_stderr("version: 1.0.0-dev (build 0, commit goose)\nbuilt with Goose for this target\n");
            exit(0);
        } else if arg == "--dry-run" {
            found = true;
            p.dry_run = true;
        } else if arg == "--no-tensor-first-split" {
            found = true;
            p.no_tensor_first_split = true;
        } else if arg == "--merge" {
            found = true;
            if p.operation != Operation.None && p.operation != Operation.Merge {
                fail(exe, "error: either --split or --merge can be specified, but not both");
            }
            p.operation = Operation.Merge;
        } else if arg == "--split" {
            found = true;
            if p.operation != Operation.None && p.operation != Operation.Split {
                fail(exe, "error: either --split or --merge can be specified, but not both");
            }
            p.operation = Operation.Split;
        } else if arg == "--split-max-tensors" {
            i++;
            if i >= args.len { invalid_param = true; break; }
            found = true;
            if p.mode != Mode.None && p.mode != Mode.Tensor {
                fail(exe, "error: either --split-max-tensors or --split-max-size can be specified, but not both");
            }
            p.mode = Mode.Tensor;
            p.n_split_tensors = leading_int(args[i]);
        } else if arg == "--split-max-size" {
            i++;
            if i >= args.len { invalid_param = true; break; }
            found = true;
            if p.mode != Mode.None && p.mode != Mode.Size {
                fail(exe, "error: either --split-max-tensors or --split-max-size can be specified, but not both");
            }
            p.mode = Mode.Size;
            p.n_bytes_split = str_to_n_bytes(exe, args[i]);
        } else if arg == "--delete-splits" {
            found = true;
            p.delete_splits = true;
        }
        if !found { fail(exe, str("error: unknown argument: ", arg)); }
        i++;
    }
    if p.operation == Operation.None { p.operation = Operation.Split; }
    if p.mode == Mode.None { p.mode = Mode.Tensor; }
    if invalid_param { fail(exe, str("error: invalid parameter for argument: ", arg)); }
    if args.len - i != 2 { fail(exe, "error: bad arguments"); }
    input.append(args[i]);
    output.append(args[i + 1]);
}

// The metadata of ctx as a file starts with it, written to f.
fn write_meta(ctx: gguf::Ctx, f: u64) {
    var data: u8[>..] = [];
    data.resize(gguf::get_meta_size(ctx), 0);
    gguf::get_meta_data(ctx, data);
    guard platform::file_write(f, data) else { abort("failed to write the metadata"); }
}

fn write_zeros(f: u64, n: i64) {
    var z: u8[>..] = [];
    z.resize(n, 0);
    guard platform::file_write(f, z) else { abort("failed to write the padding"); }
}

// n bytes of f_in from offset to f_out (only read if 0); a read that fails
// exits with the message llama.cpp's func gives
fn copy_or_exit(func: const u8[:], f_in: u64, offset: i64, n: i64, f_out: u64) {
    let r = platform::file_copy(f_in, offset, n, f_out);
    if r == 1 {
        write_stderr(str(func, ": failed to read ", n, " bytes at offset ", offset, ", input file may be truncated\n"));
        exit(1);
    }
    guard r == 0 else { abort("failed to write a tensor"); }
}

fn split(p: Params&) {
    let f_input = platform::file_open(input, "rb");
    if f_input == 0 {
        write_stderr(str("gguf_split:  failed to open input GGUF from ", input, "\n"));
        exit(1);
    }
    var ctx_meta: ggml::Ctx = ggml::Ctx { p: 0 };
    let ctx_gguf = gguf::init_with_tensors(input, true, ctx_meta);
    if ctx_gguf.p == 0 {
        write_stderr(str("gguf_split:  failed to load input GGUF from ", input, "\n"));
        exit(1);
    }
    let n_tensors = gguf::get_n_tensors(ctx_gguf);

    // the outputs, each with its list of tensors, made before any is written
    var ctx_outs: gguf::Ctx[>..] = [];
    var ctx_out = gguf::Ctx { p: 0 };
    var i_split = -1;
    fn new_ctx_out(allow_no_tensors: bool) {
        i_split++;
        if ctx_out.p != 0 {
            if gguf::get_n_tensors(ctx_out) == 0 && !allow_no_tensors {
                write_stderr("error: one of splits have 0 tensors. Maybe size or tensors limit is too small\n");
                exit(1);
            }
            ctx_outs.push(ctx_out);
        }
        ctx_out = gguf::init_empty();
        // all the metadata in the first split only
        if i_split == 0 { gguf::set_kv(ctx_out, ctx_gguf); }
        gguf::set_val_u16(ctx_out, KV_SPLIT_NO, i_split as! u16);
        gguf::set_val_u16(ctx_out, KV_SPLIT_COUNT, 0);   // placeholder
        gguf::set_val_i32(ctx_out, KV_SPLIT_TENSORS_COUNT, n_tensors as! i32);
    }
    fn should_split(i_tensor: i64, next_size: i64) -> bool {
        if p.mode == Mode.Size { return next_size > p.n_bytes_split; }
        return i_tensor > 0 && i_tensor < n_tensors && i_tensor % p.n_split_tensors == 0;
    }

    new_ctx_out(false);
    if p.no_tensor_first_split { new_ctx_out(true); }
    var name: u8[>..] = [];
    var curr_tensors_size = 0;   // the tensors' size alone, without the metadata
    for i in n_tensors {
        name.clear();
        gguf::get_tensor_name(ctx_gguf, i, name);
        let t = ggml::get_tensor(ctx_meta, name);
        let n_bytes = gguf_pad(ggml::nbytes(t));
        let next_tensors_size = curr_tensors_size + n_bytes;
        if should_split(i, next_tensors_size) {
            new_ctx_out(false);
            curr_tensors_size = n_bytes;
        } else {
            curr_tensors_size = next_tensors_size;
        }
        gguf::add_tensor(ctx_out, t);
    }
    ctx_outs.push(ctx_out);
    for c in ctx_outs { gguf::set_val_u16(c, KV_SPLIT_COUNT, ctx_outs.len as! u16); }

    // print_info: each split's real size (metadata and tensors), in megabytes
    var o: u8[>..] = [];
    format(o, "n_split: ", ctx_outs.len, "\n");
    for c, k in ctx_outs {
        var total_size = gguf::get_meta_size(c);
        for i in gguf::get_n_tensors(c) {
            name.clear();
            gguf::get_tensor_name(c, i, name);
            total_size += ggml::nbytes(ggml::get_tensor(ctx_meta, name));
        }
        o.append("split ");
        format_int(o, k + 1, 10, 5, '0');
        format(o, ": n_tensors = ", gguf::get_n_tensors(c), ", total_size = ", total_size / 1000 / 1000, "M\n");
    }
    write_stdout(o);

    if !p.dry_run {
        var path: u8[>..] = [];
        for c, k in ctx_outs {
            path.clear();
            llama::split_path(path, output, k, ctx_outs.len);
            write_stdout(str("Writing file ", path, " ... "));
            flush_stdout();
            let fout = platform::file_open(path, "wb");
            guard fout != 0 else { abort(str("failed to open ", path)); }
            write_meta(c, fout);
            for i in gguf::get_n_tensors(c) {
                name.clear();
                gguf::get_tensor_name(c, i, name);
                let n_bytes = ggml::nbytes(ggml::get_tensor(ctx_meta, name));
                let i_in = gguf::find_tensor(ctx_gguf, name);
                let offset = gguf::get_data_offset(ctx_gguf) + gguf::get_tensor_offset(ctx_gguf, i_in);
                copy_or_exit("copy_file_to_file", f_input, offset, n_bytes, fout);
                write_zeros(fout, gguf_pad(n_bytes) - n_bytes);
            }
            write_stdout("done\n");
            flush_stdout();
            platform::file_close(fout);
        }
    }
    platform::file_close(f_input);
    write_stderr(str("gguf_split: ", ctx_outs.len, " gguf split written with a total of ", n_tensors, " tensors.\n"));
}

fn merge(p: Params&) {
    write_stderr(str("gguf_merge: ", input, " -> ", output, "\n"));
    var n_split = 1;
    var total_tensors = 0;

    // not over an existing file
    let probe = platform::file_open(output, "rb");
    if probe != 0 {
        platform::file_close(probe);
        write_stderr(str("gguf_merge: output file ", output, " already exists\n"));
        exit(1);
    }

    let ctx_out = gguf::init_empty();
    var ctx_metas: ggml::Ctx[>..] = [];
    var ctx_ggufs: gguf::Ctx[>..] = [];
    var split_path: u8[>..] = [];
    split_path.append(input);
    var split_prefix: u8[>..] = [];
    var name: u8[>..] = [];

    // first the keys and the tensors' metadata
    var i_split = 0;
    while i_split < n_split {
        if i_split > 0 {
            split_path.clear();
            llama::split_path(split_path, split_prefix, i_split, n_split);
        }
        write_stderr(str("gguf_merge: reading metadata ", split_path, " ..."));
        var ctx_meta: ggml::Ctx = ggml::Ctx { p: 0 };
        let ctx_gguf = gguf::init_with_tensors(split_path, true, ctx_meta);
        if ctx_gguf.p == 0 {
            write_stderr(str("\ngguf_merge:  failed to load input GGUF from ", input, "\n"));
            exit(1);
        }
        ctx_ggufs.push(ctx_gguf);
        ctx_metas.push(ctx_meta);

        // the same set of splits as the first one
        if i_split > 0 {
            let key_split_no = gguf::find_key(ctx_gguf, KV_SPLIT_NO);
            let key_split_count = gguf::find_key(ctx_gguf, KV_SPLIT_COUNT);
            if key_split_no < 0 || gguf::get_val_u16(ctx_gguf, key_split_no) != i_split ||
               key_split_count < 0 || gguf::get_val_u16(ctx_gguf, key_split_count) != n_split {
                write_stderr(str("\ngguf_merge: ", split_path, " is not split ", i_split + 1, " of ", n_split, "\n"));
                exit(1);
            }
        }

        if i_split == 0 {
            let key_n_split = gguf::find_key(ctx_gguf, KV_SPLIT_COUNT);
            if key_n_split < 0 {
                write_stderr(str("\ngguf_merge: input file does not contain ", KV_SPLIT_COUNT, " metadata\n"));
                exit(1);
            }
            n_split = gguf::get_val_u16(ctx_gguf, key_n_split);
            if n_split < 1 {
                write_stderr(str("\ngguf_merge: input file does not contain a valid split count ", n_split, "\n"));
                exit(1);
            }
            // the name has to be the first split's, and gives the prefix
            if !llama::split_prefix(split_prefix, split_path, i_split, n_split) {
                write_stderr(str("\ngguf_merge: unexpected input file name: ", split_path, " i_split=", i_split,
                                 " n_split=", n_split, "\n"));
                exit(1);
            }
            // so that merging the output again does not merge
            gguf::set_val_u16(ctx_gguf, KV_SPLIT_COUNT, 0);
            gguf::set_kv(ctx_out, ctx_gguf);
        }

        let n_tensors = gguf::get_n_tensors(ctx_gguf);
        for i in n_tensors {
            name.clear();
            gguf::get_tensor_name(ctx_gguf, i, name);
            gguf::add_tensor(ctx_out, ggml::get_tensor(ctx_meta, name));
        }
        total_tensors += n_tensors;
        write_stderr("\x1b[3Ddone\n");
        i_split++;
    }

    // no tensor missing
    let key_n_tensors = gguf::find_key(ctx_ggufs[0], KV_SPLIT_TENSORS_COUNT);
    if key_n_tensors < 0 || gguf::get_val_i32(ctx_ggufs[0], key_n_tensors) != total_tensors {
        write_stderr(str("gguf_merge: splits contain ", total_tensors, " tensors, which does not match ",
                         KV_SPLIT_TENSORS_COUNT, "\n"));
        exit(1);
    }

    // zeros where the metadata goes, written at the end
    var fout: u64 = 0;
    if !p.dry_run {
        fout = platform::file_open(output, "wb");
        guard fout != 0 else { abort(str("failed to open ", output)); }
        write_zeros(fout, gguf::get_meta_size(ctx_out));
    }

    // then the tensors' data
    var merge_error = false;
    for k in n_split {
        split_path.clear();
        llama::split_path(split_path, split_prefix, k, n_split);
        let f_input = platform::file_open(split_path, "rb");
        if f_input == 0 {
            write_stderr(str("gguf_merge:  failed to open input GGUF from ", split_path, "\n"));
            if fout != 0 { platform::file_close(fout); }
            exit(1);
        }
        write_stderr(str("gguf_merge: writing tensors ", split_path, " ..."));
        let ctx_gguf = ctx_ggufs[k];
        let ctx_meta = ctx_metas[k];
        for i in gguf::get_n_tensors(ctx_gguf) {
            name.clear();
            gguf::get_tensor_name(ctx_gguf, i, name);
            let n_bytes = ggml::nbytes(ggml::get_tensor(ctx_meta, name));
            let offset = gguf::get_data_offset(ctx_gguf) + gguf::get_tensor_offset(ctx_gguf, i);
            // read with --dry-run too
            copy_or_exit("gguf_merge", f_input, offset, n_bytes, fout);
            if !p.dry_run { write_zeros(fout, gguf_pad(n_bytes) - n_bytes); }
        }
        platform::file_close(f_input);
        write_stderr("\x1b[3Ddone\n");

        if !p.dry_run && p.delete_splits {
            if delete_file(split_path) {
                write_stderr(str("gguf_merge: deleted file ", split_path, "\n"));
            } else {
                merge_error = true;
                write_stderr(str("error: failed to delete ", split_path, "\n"));
            }
        }
    }
    if !p.dry_run {
        guard platform::file_seek(fout, 0) else { abort("failed to seek the output"); }
        write_meta(ctx_out, fout);
        platform::file_close(fout);
    }

    write_stderr(str("gguf_merge: ", output, " merged from ", n_split, " split with ", total_tensors, " tensors.\n"));
    if merge_error { exit(1); }
}

fn main() {
    let args = console::utf8_args();
    var p = Params { .. };
    parse(args, p);
    match p.operation {
        Split => split(p),
        Merge => merge(p),
        None => { print_usage(args[0]); exit(1); },
    }
}
