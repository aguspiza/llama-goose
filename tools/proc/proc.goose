// A child process, and Ctrl+C, for llama-cli: proc.c's calls.
// port-of: tools/cli/cli-server.h tools/cli/cli.cpp (the signal handler)
// port-of: common/subproc.cpp (the server as a child process; common_subproc over vendor/sheredom/subprocess.h)
import std;
namespace proc;

// From now on a Ctrl+C is counted, not fatal; a second one before the count
// is taken ends the program.
extern fn catch_interrupts() = "proc_catch_interrupts";
// The Ctrl+C counted since the last take; the count starts again at 0.
extern fn take_interrupts() -> i64 = "proc_take_interrupts";
extern fn interrupts() -> i64 = "proc_interrupts";
// Starts a command line with its output discarded: a handle, 0 if it can't.
extern fn spawn(cmdline: const u8[:]) -> i64 = "proc_spawn";
extern fn c_alive(h: i64) -> i64 = "proc_alive";
extern fn kill(h: i64) = "proc_kill";
extern fn c_exe_path(out: u8[:]) -> i64 = "proc_exe_path";

fn alive(h: i64) -> bool { c_alive(h) != 0 }

// This program's path.
fn exe_path() -> u8[>..] {
    var buf: u8[>..] = [];
    buf.resize(16384, 0);
    let n = c_exe_path(buf);
    buf.resize(n, 0);
    return buf;
}

// A child server (common_subproc, server_subproc): its arguments, and its
// environment when given (each NUL-ended), in dir cwd when given: its number, -1 if it can't.
extern fn child_spawn(args: const u8[:], env: const u8[:], cwd: const u8[:]) -> i64 = "proc_child_spawn";
// From its stdout (0) or stderr (1), without waiting: the bytes read, 0 none now, -1 closed.
extern fn child_read(k: i64, stream: i64, buf: u8[:]) -> i64 = "proc_child_read";
extern fn c_child_write(k: i64, s: const u8[:]) -> i64 = "proc_child_write";
extern fn child_close_stdin(k: i64) = "proc_child_close_stdin";
extern fn c_child_alive(k: i64) -> i64 = "proc_child_alive";
extern fn child_terminate(k: i64) = "proc_child_terminate";
// Waits for it to end: its exit code.
extern fn child_join(k: i64) -> i64 = "proc_child_join";
extern fn c_environment(out: u8[:]) -> i64 = "proc_environment";

fn child_write(k: i64, s: const u8[:]) -> bool { c_child_write(k, s) != 0 }
fn child_alive(k: i64) -> bool { c_child_alive(k) != 0 }

// This process's environment, each NAME=VALUE NUL-ended.
fn environment() -> u8[>..] {
    var buf: u8[>..] = [];
    let n = c_environment(buf);
    buf.resize(n, 0);
    let m = c_environment(buf);
    buf.resize(m, 0);
    return buf;
}

// A child of the router (server_role): stdout kept for its commands, the
// rest of stdout sent to stderr; a command line written to it.
extern fn c_reserve_stdout() -> i64 = "proc_reserve_stdout";
extern fn cmd_write(s: const u8[:]) = "proc_cmd_write";
extern fn cmd_file() -> u64 = "proc_cmd_file";
fn reserve_stdout() -> bool { c_reserve_stdout() != 0 }

// A flag a thread sets when it is done (the router's proxies): a number, -1 none free.
extern fn flag_new() -> i64 = "proc_flag_new";
extern fn flag_done(k: i64) = "proc_flag_done";
extern fn c_flag_is_done(k: i64) -> i64 = "proc_flag_is_done";
extern fn flag_free(k: i64) = "proc_flag_free";
fn flag_is_done(k: i64) -> bool { c_flag_is_done(k) != 0 }
