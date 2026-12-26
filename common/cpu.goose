// The CPU parameters of the programs' threads: a mask of CPUs from hex,
// the warning when it has fewer than the threads, the process's priority.
// port-of: common/common.cpp (parse_cpu_mask, set_process_priority, and postprocess_cpu_params' warning)
import std;
import llama from "../llama";
namespace cpu;

// GGML_MAX_N_THREADS: the CPUs a mask can name
let MAX_N_THREADS = 512;

// parse_cpu_mask: a hex mask (0x optional, up to 128 digits, the rest ignored; CPU 0 its
// last bit) added to p's
fn parse_cpu_mask(mask: const u8[:], p: llama::CpuParams&) -> bool {
    let start = if mask.len >= 2 && mask[..2] == "0x" { 2 } else { 0 };
    let num_digits = min(mask.len - start, 128);
    var n = num_digits * 4 - 1;
    for i in start..start + num_digits {
        let c = mask[i];
        let id = match c {
            '0'..':' => c - '0',       // the end excluded
            'a'..'g' => c - 'a' + 10,
            'A'..'G' => c - 'A' + 10,
            _ => 255,
        };
        if id == 255 {
            var b: u8[>..] = [];
            b.push(c);
            write_stderr(str("cmn  parse_cpu_ma: Invalid hex character '", b, "' at position ", i, "\n"));
            return false;
        }
        for k in 4 { if id & ((8 as u8) >> k as! u8) != 0 { p.mask[n - k] = 1; } }
        n -= 4;
    }
    return true;
}

// postprocess_cpu_params' warning: fewer CPUs in p's mask than threads
fn warn_cpu_mask(p: llama::CpuParams, n_threads: i64) {
    var n_set = 0;
    for b in p.mask { if b != 0 { n_set++; } }
    if n_set > 0 && n_set < n_threads {
        write_stderr(str("cmn  postprocess_: Not enough set bits in CPU mask (", n_set, ") to satisfy requested thread count: ", n_threads, "\n"));
    }
}

extern fn c_set_process_priority(prio: i32, msg: u8[:]) -> i64 = "arg_set_process_priority";
extern fn c_dir_sep() -> i64 = "arg_dir_sep";    // '\\' on Windows

// set_process_priority: false when it cannot, the warning written
fn set_process_priority(prio: i32) -> bool {
    guard prio != 0 else { return true; }
    var msg: u8[256] = [0; 256];
    let e = c_set_process_priority(prio, msg[..]);
    guard e != 0 else { return true; }
    if c_dir_sep() == '\\' {
        write_stderr(str("cmn  set_process_: failed to set process priority class ", prio, " : (", e, ")\n"));
    } else {
        var len = 0;
        while msg[len] != 0 { len++; }
        write_stderr(str("cmn  set_process_: failed to set process priority ", prio, " : ", msg[..len], " (", e, ")\n"));
    }
    return false;
}
