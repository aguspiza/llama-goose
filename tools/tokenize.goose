// llama.cpp's tools/tokenize: a prompt's tokens, each with its piece, or
// their ids as a list; the model's vocabulary alone is loaded.
//   tokenize -m model.gguf -p "Hello world" [--ids] [--show-count]
// port-of: tools/tokenize/tokenize.cpp
import std;
import os;
import ggml from "../ggml";
import ggml_cpu from "../ggml/cpu";
import ggml_shim from "../llama/ggml_shim";
import ggml.gguf;
import llama from "../llama";
import platform from "../llama/platform";
import llama.vocab;
import common from "../common";
import common.arg;
import common.console;

// write_utf8_cstr_to_stdout: the piece up to its first NUL (a C string), to
// the console as UTF-16 when stdout is one; there, bytes that are not UTF-8
// are written in hex, and the result is false.
fn write_utf8_cstr(s: const u8[:]) -> bool {
    var n = 0;
    while n < s.len && s[n] != 0 { n++; }
    let text = s[..n];
    flush_stdout();
    let r = console::write_console_utf8(text);
    if r == 0 { write_stdout(text); return true; }
    if r == 1 { return true; }
    if r == 3 { abort("MultiByteToWideChar() failed in an unexpected way."); }
    var hex: u8[>..] = [];
    hex.push('<');
    for c, i in text {
        if i > 0 { hex.push(' '); }
        format_uint(hex, c, 16, 2, '0');
    }
    hex.push('>');
    write_stdout(hex);
    return false;
}

fn main() {
    let args = console::utf8_args();
    arg::usage_text.append(str("\nexample usage:\n\n  ", args[0], " -m your_model.gguf -p \"Hello world\"\n\n  ",
                               args[0], " -m your_model.gguf -f prompt.txt --ids\n\n  cat prompt.txt | ",
                               args[0], " -m your_model.gguf --stdin --show-count\n\n"));
    if !arg::parse(args, arg::Example.Tokenize) { exit(1); }
    let p = arg::params;

    // -f and -p both land in the prompt, --stdin takes precedence
    let use_stdin = p.tokenize_stdin;
    let use_file = p.prompt_file.len > 0;
    if !use_stdin && !use_file && p.prompt.len == 0 {
        write_stderr("error: must specify one of: --stdin, --file or --prompt\n");
        exit(1);
    }
    var prompt: u8[>..] = [];
    if use_file {
        // the file verbatim (common's -f strips a trailing newline), its
        // escapes processed as -p's are
        if !read_file(p.prompt_file, prompt) {
            write_stderr(str("error: could not open file '", p.prompt_file, "' for reading\n"));
            exit(1);
        }
        if p.escape { arg::process_escapes(prompt); }
    } else if !use_stdin {
        prompt.append(p.prompt);
    }

    // the vocabulary alone, no weights
    let ctx = gguf::init_from_file(p.model_path);
    if ctx.p == 0 {
        write_stderr(str("error: could not load model from file '", p.model_path, "'.\n"));
        exit(1);
    }
    vocab::load(ctx);

    // stdin read once the model is loaded, its escapes processed as -p's are
    if use_stdin {
        read_stdin(prompt);
        if p.escape { arg::process_escapes(prompt); }
    }

    let add_bos = vocab::add_bos && !p.tokenize_no_bos;
    var tokens: i32[>..] = [];
    vocab::tokenize(prompt, add_bos, p.parse_special, tokens);

    var out: u8[>..] = [];
    if p.tokenize_ids { out.push('['); }
    var piece: u8[>..] = [];
    for t, i in tokens {
        if p.tokenize_ids {
            if i > 0 { out.append(", "); }
            format(out, t);
        } else {
            format_int(out, t, 10, 6, ' ');
            out.append(" -> '");
            write_stdout(out);
            out.clear();
            piece.clear();
            vocab::token_to_piece(t, piece, 0, true);
            let valid = write_utf8_cstr(piece);
            out.append(if valid { "'\n" } else { "' (utf-8 decode failure)\n" });
        }
    }
    if p.tokenize_ids { out.append("]\n"); }
    if p.tokenize_show_count { format(out, "Total number of tokens: ", tokens.len, "\n"); }
    write_stdout(out);
}
