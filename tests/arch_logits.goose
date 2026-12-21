// The logits of one of test-llama-archs' tiny models (random weights, no
// tokenizer) against llama.cpp's (tests/data/arch_logits.txt, written by
// scripts/gen-arch-logits.sh): a prompt of 80 fixed tokens, all of them
// output, then 4 tokens one at a time, each call's logits hashed (FNV-1a of
// their bytes); then the context's state and sequence 0's, hashed with their
// sizes, and the logits of one more token after the memory is cleared and
// sequence 0's state set back; last, with the memory cleared, the prompt
// again with only its last token output and one token after it; and the
// first token alone, the memory cleared. Exits 0 when all match, 1 when one does not,
// 2 when the port has no such architecture or llama.cpp could not run the model.
//   arch_logits <model.gguf>
import std;
import os;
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
import common.console;

fn fnv1a_bytes(v: const u8[:]) -> u64 {
    var h: u64 = 1469598103934665603;
    for b in v {
        h ^= b;
        h *= 1099511628211;
    }
    return h;
}

fn fnv1a(v: const f32[:]) -> u64 { fnv1a_bytes(bytes_of(v)) }

fn hex16(h: u64) -> u8[>..] {
    var s: u8[>..] = [];
    var k = 60;
    while k >= 0 {
        let d = ((h >> k) & 15) as! u8;
        s.push(if d < 10 { '0' + d } else { 'a' + d - 10 });
        k -= 4;
    }
    return s;
}

fn base_name(path: const u8[:]) -> const u8[:] {
    var s = 0;
    for c, k in path { if c == '/' || c == '\\' { s = k + 1; } }
    return path[s..];
}

fn main() {
    let args = console::utf8_args();
    guard args.len == 2 else { write_stderr("usage: arch_logits <model.gguf>\n"); exit(1); }
    let path = args[1];
    let name = base_name(path);
    // the expected lines of this model
    var data: u8[>..] = [];
    if !read_file(str(resource_dir(), "/data/arch_logits.txt"), data) && !read_file("tests/data/arch_logits.txt", data) {
        write_stderr("no tests/data/arch_logits.txt\n");
        exit(1);
    }
    var expected: u8[>..] = [];      // "<what> <hash>" lines of this model
    each_split(data, 10) {
        if it.len > name.len && it[..name.len] == name && it[name.len] == ' ' {
            expected.append(it[name.len + 1..]);
            expected.push(10);
        }
    };
    if expected.len == 0 || (expected.len >= 5 && expected[..5] == "error") {
        write_stdout(str(name, ": skipped (llama.cpp: ", if expected.len == 0 { "no line" } else { "error" }, ")\n"));
        exit(2);
    }
    // the architecture, before loading: an unknown one aborts the loader
    let meta = gguf::init_from_file(path);
    guard meta.p != 0 else { write_stderr(str(name, ": cannot read\n")); exit(1); }
    var arch: u8[>..] = [];
    gguf::get_val_str(meta, gguf::find_key(meta, "general.architecture"), arch);
    gguf::free(meta);
    if model::arch_from_name(arch) == model::Arch.Unknown {
        write_stdout(str(name, ": skipped (", arch, " not ported)\n"));
        exit(2);
    }

    var m = model::Model { .. };
    // the CPU alone, as the static build the expected logits come from
    model::use_gpu = false;
    model::n_gpu_layers = 0;
    model::load(m, path);
    var c = context::Context { n_threads: 4, .. };
    c.n_ubatch = 64;
    c.cpu_sched = true;    // a scheduler, as llama.cpp's (and LLAMA_GOOSE_TRACE_NODES then traces)
    context::init(c, m, m.hp.n_ctx_train);
    let n_vocab = vocab::n_tokens();
    let n_prompt = 80;
    let n_steps = 4;
    var tokens: i32[>..] = [];
    for i in n_prompt + n_steps + 1 { tokens.push(((i * 31 + 7) % n_vocab) as i32); }
    var outputs: i32[>..] = [];
    for i in n_prompt { outputs.push(i as i32); }
    var logits: f32[>..] = [];
    var got: u8[>..] = [];
    context::decode(c, m, tokens[..n_prompt], logits, outputs);
    let first = logits[0];
    let n_logits = logits.len;
    format(got, "prompt ", hex16(fnv1a(logits)), "\n");
    for s in n_steps {
        context::decode(c, m, tokens[n_prompt + s..n_prompt + s + 1], logits);
        format(got, "step", s, " ", hex16(fnv1a(logits)), "\n");
    }
    // the state, of the memories the port writes
    if context::state_supported(m) {
        var state: u8[>..] = [];
        context::state_get_data(c, m, state);
        format(got, "state ", hex16(fnv1a_bytes(state)), "\n");
        var seq: u8[>..] = [];
        context::state_seq_get_data(c, m, 0, seq);
        format(got, "seqstate ", hex16(fnv1a_bytes(seq)), "\n");
        context::clear(c);
        if context::state_seq_set_data(c, m, 0, seq) != seq.len {
            format(got, "error restore\n");
        } else {
            context::decode(c, m, tokens[n_prompt + n_steps..n_prompt + n_steps + 1], logits);
            format(got, "restored ", hex16(fnv1a(logits)), "\n");
        }
    }
    context::clear(c);
    context::decode(c, m, tokens[..n_prompt], logits);
    format(got, "last ", hex16(fnv1a(logits)), "\n");
    context::decode(c, m, tokens[n_prompt..n_prompt + 1], logits);
    format(got, "laststep ", hex16(fnv1a(logits)), "\n");
    context::clear(c);
    context::decode(c, m, tokens[..1], logits);
    format(got, "first ", hex16(fnv1a(logits)), "\n");
    // the expected lines without their first values
    var want: u8[>..] = [];
    each_split(expected, 10) {
        // the state's lines when the port writes its memory
        let is_state = (it.len >= 6 && it[..6] == "state ") || (it.len >= 9 && it[..9] == "seqstate ") ||
                       (it.len >= 9 && it[..9] == "restored ") || (it.len >= 13 && it[..13] == "error restore");
        if it.len > 0 && (!is_state || context::state_supported(m)) {
            var sp = 0;
            var n_sp = 0;
            for ch, k in it { if ch == ' ' { n_sp++; if n_sp == 2 { sp = k; break; } } }
            want.append(if sp > 0 { it[..sp] } else { it });
            want.push(10);
        }
    };
    if got == want {
        write_stdout(str(name, ": ok\n"));
        exit(0);
    }
    write_stdout(str(name, ": DIFFERENT\n  llama.cpp:\n", expected, "  port (n_vocab ", n_vocab, ", ", n_logits,
                     " logits, the first ", first, "):\n", got));
    exit(1);
}
