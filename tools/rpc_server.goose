// llama.cpp's ggml-rpc-server: exposes this host's ggml devices to the RPC
// backend of a llama.cpp on another host, through ggml's RPC server
// (ggml/rpc, built from ggml-rpc.cpp unchanged).
//   rpc_server [-H host] [-p port] [-d dev1,dev2] [-t threads] [-c]
// port-of: tools/rpc/rpc-server.cpp
import std;
import os;
import ffi;
import ggml from "../ggml";
import ggml_cpu from "../ggml/cpu";
import ggml_shim from "../llama/ggml_shim";
import ggml_rpc from "../ggml/rpc";
import llama from "../llama";
import common from "../common";
import common.console;
import rpc from "./rpc";


root struct Params {
    host: u8[>..] = "127.0.0.1",
    port: i64 = 50052,
    use_cache: bool = false,
    n_threads: i64 = 1,
    devices: u8[>..] = [],      // each ended by a NUL
}

fn print_usage(argv0: const u8[:], p: Params&) {
    write_stderr(str("Usage: ", argv0, " [options]\n\n",
                     "options:\n",
                     "  -h, --help                       show this help message and exit\n",
                     "  -t, --threads N                  number of threads for the CPU device (default: ", p.n_threads, ")\n",
                     "  -d, --device <dev1,dev2,...>     comma-separated list of devices\n",
                     "  -H, --host HOST                  host to bind to (default: ", p.host, ")\n",
                     "  -p, --port PORT                  port to bind to (default: ", p.port, ")\n",
                     "  -c, --cache                      enable local file cache\n",
                     "\n"));
}

// An exception nothing catches: libstdc++'s terminate handler, then abort.
fn terminate(what: const u8[:], msg: const u8[:]) {
    write_stderr(str("terminate called after throwing an instance of '", what, "'\n  what():  ", msg, "\n"));
    exit(3);
}

// std::stoi: blanks, a sign, digits; none is std::invalid_argument, past an
// int (a 32-bit long on Windows) std::out_of_range.
fn stoi(s: const u8[:]) -> i64 {
    var i = 0;
    while i < s.len && (s[i] == ' ' || (s[i] >= 9 && s[i] <= 13)) { i++; }
    var neg = false;
    if i < s.len && (s[i] == '+' || s[i] == '-') { neg = s[i] == '-'; i++; }
    let d0 = i;
    var v = 0;
    var big = false;
    while i < s.len && s[i] >= '0' && s[i] <= '9' {
        if !big { v = v * 10 + (s[i] - '0'); if v > 2147483648 { big = true; } }
        i++;
    }
    if i == d0 { terminate("std::invalid_argument", "stoi"); }
    if big || (!neg && v > 2147483647) { terminate("std::out_of_range", "stoi"); }
    return if neg { -v } else { v };
}

// The pieces of s between runs of ',' and '/', as std::sregex_token_iterator
// over [,/]+ gives them: an empty one before a leading run, none after a
// trailing one.
fn split_devices(s: const u8[:], out: u8[>..]&) {
    fn sep(c: u8) -> bool { c == ',' || c == '/' }
    var start = 0;
    var i = 0;
    var any = false;
    while i < s.len {
        if sep(s[i]) {
            out.append(s[start..i]);
            out.push(0);
            any = true;
            while i < s.len && sep(s[i]) { i++; }
            start = i;
        } else {
            i++;
        }
    }
    if !any || start < s.len { out.append(s[start..]); out.push(0); }
}

fn parse(args: const u8[:][>..]&, p: Params&) -> bool {
    var i = 1;
    while i < args.len {
        let arg = args[i];
        if arg == "-H" || arg == "--host" {
            i++;
            if i >= args.len { return false; }
            p.host.clear();
            p.host.append(args[i]);
        } else if arg == "-t" || arg == "--threads" {
            i++;
            if i >= args.len { return false; }
            p.n_threads = stoi(args[i]);
            if p.n_threads <= 0 {
                write_stderr(str("error: invalid number of threads: ", p.n_threads, "\n"));
                return false;
            }
        } else if arg == "-d" || arg == "--device" {
            i++;
            if i >= args.len { return false; }
            split_devices(args[i], p.devices);
        } else if arg == "-p" || arg == "--port" {
            i++;
            if i >= args.len { return false; }
            p.port = stoi(args[i]);
            if p.port <= 0 || p.port > 65535 { return false; }
        } else if arg == "-c" || arg == "--cache" {
            p.use_cache = true;
        } else if arg == "-h" || arg == "--help" {
            print_usage(args[0], p);
            exit(0);
        } else {
            write_stderr(str("error: unknown argument: ", arg, "\n"));
            print_usage(args[0], p);
            exit(0);
        }
        i++;
    }
    return true;
}

fn cstr(p: u64) -> u8[>..] {
    var out: u8[>..] = [];
    ffi::cstr(p, out);
    return out;
}

// get_devices: those named, else every device that is not a CPU or an
// accelerator, else the CPU.
fn get_devices(p: Params&, devs: i64[>..]&) {
    var start = 0;
    for c, k in p.devices {
        if c != 0 { continue; }
        let name = p.devices[start..k];
        start = k + 1;
        let dev = rpc::dev_by_name(name);
        if dev != 0 {
            devs.push(dev);
            continue;
        }
        write_stderr(str("error: unknown device: ", name, "\n"));
        write_stderr("available devices:\n");
        for i in ggml::dev_count() {
            let d = ggml::dev_get(i);
            var free = 0;
            var total = 0;
            ggml::dev_memory(d, free, total);
            write_stdout(str("  ", cstr(ggml::dev_name(d)), ": ", cstr(ggml::dev_description(d)), " (",
                             total / 1024 / 1024, " MiB, ", free / 1024 / 1024, " MiB free)\n"));
        }
        devs.clear();
        return;
    }
    if devs.len == 0 {
        // Try non-CPU devices first
        for i in ggml::dev_count() {
            let d = ggml::dev_get(i);
            let t = ggml::dev_type(d);
            if t != ggml::DEV_TYPE_CPU && t != 3 { devs.push(d.p); }    // 3: GGML_BACKEND_DEVICE_TYPE_ACCEL
        }
    }
    // If there are no accelerators, fallback to CPU device
    if devs.len == 0 {
        for i in ggml::dev_count() {
            let d = ggml::dev_get(i);
            if ggml::dev_type(d) == ggml::DEV_TYPE_CPU { devs.push(d.p); break; }
        }
    }
}

let SEP: u8 = rpc::dir_sep() as! u8;

// path / name, as std::filesystem joins them: no separator added after one.
fn join(path: u8[>..]&, name: const u8[:]) {
    if path.len > 0 && path[path.len - 1] != '/' && path[path.len - 1] != SEP { path.push(SEP); }
    path.append(name);
}

// fs_get_cache_directory() / "rpc"
fn cache_directory() -> u8[>..] {
    var dir: u8[>..] = [];
    if env("LLAMA_CACHE", dir) && dir.len > 0 {
        join(dir, "rpc");
        return dir;
    }
    dir.clear();
    if SEP == '\\' {
        if !env("LOCALAPPDATA", dir) || dir.len == 0 {
            terminate("std::runtime_error", "Failed to find %LOCALAPPDATA% directory");
        }
    } else {
        var home: u8[>..] = [];
        if env("XDG_CACHE_HOME", dir) && dir.len > 0 {
        } else if env("HOME", home) && home.len > 0 {
            dir.clear();
            dir.append(home);
            join(dir, ".cache");
        } else {
            terminate("std::runtime_error", "Failed to find $HOME directory");
        }
    }
    join(dir, "llama.cpp");
    join(dir, "rpc");
    return dir;
}

// std::filesystem::create_directories: each missing level.
fn create_directories(path: const u8[:]) -> bool {
    var i = 0;
    while i <= path.len {
        if i == path.len || path[i] == '/' || path[i] == '\\' {
            let part = path[..i];
            if part.len > 0 && part[part.len - 1] != ':' && !make_dir(part) { return false; }
        }
        i++;
    }
    return true;
}

fn main() {
    let args = console::utf8_args();
    rpc::load_all();
    var p = Params { .. };
    p.n_threads = max(1, hardware_threads() / 2);
    if !parse(args, p) {
        write_stderr("Invalid parameters\n");
        exit(1);
    }
    if p.host != "127.0.0.1" {
        write_stderr(str("\n",
                         "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n",
                         "WARNING: Host ('", p.host, "') is != '127.0.0.1'\n",
                         "         Never expose the RPC server to an open network!\n",
                         "         This is an experimental feature and is not secure!\n",
                         "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n",
                         "\n"));
    }
    var devs: i64[>..] = [];
    get_devices(p, devs);
    if devs.len == 0 {
        write_stderr("No devices found\n");
        exit(1);
    }
    let endpoint = str(p.host, ":", p.port);
    var cache_dir: u8[>..] = [];
    if p.use_cache {
        cache_dir = cache_directory();
        if !create_directories(cache_dir) {
            write_stderr(str("Failed to create cache directory: ", cache_dir, "\n"));
            exit(1);
        }
    }
    // ggml_backend_reg_by_name("RPC"): the port's registry has no RPC backend, its own reg instead
    let reg = ggml_rpc::reg();
    if reg == 0 {
        write_stderr("Failed to find RPC backend\n");
        exit(1);
    }
    if !rpc::start_server(reg, endpoint, cache_dir, p.n_threads, devs) {
        write_stderr("Failed to obtain RPC backend start server function\n");
        exit(1);
    }
}
