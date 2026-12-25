// tools/proc: a child process with its stdin written and its stdout and
// stderr read without waiting, its environment and exit code (the test runs
// itself as the child).
import std;
import os;
import proc from "../tools/proc";

var failed = 0;

fn check(name: const u8[:], ok: bool) {
    if !ok { failed++; print("FAIL ", name); }
}

fn main() {
    let args = args();
    if args.len > 1 && args[1] == "child" {
        // the child: its environment's PROC_TEST, a line of stdin back, then exit 7
        var v: u8[>..] = [];
        let has = env("PROC_TEST", v);
        write_stderr(str("err ", v, "\n"));
        var line: u8[>..] = [];
        read_line(line);
        write_stdout(str("out ", line, "\n"));
        exit(7);
    }
    var argv: u8[>..] = [];
    argv.append(proc::exe_path());
    argv.push(0);
    argv.append("child");
    argv.push(0);
    var envp = proc::environment();
    check("environment", envp.len > 0);
    envp.append("PROC_TEST=yes");
    envp.push(0);
    let k = proc::child_spawn(argv, envp, "");
    check("spawn", k >= 0);
    check("write", proc::child_write(k, "hello\n"));
    var out: u8[>..] = [];
    var err: u8[>..] = [];
    var buf: u8[>..] = [];
    buf.resize(4096, 0);
    var closed = 0;
    for _ in 2000 {
        let n = proc::child_read(k, 0, buf);
        if n > 0 { out.append(buf[..n]); }
        let m = proc::child_read(k, 1, buf);
        if m > 0 { err.append(buf[..m]); }
        if n < 0 && m < 0 { break; }
        if n == 0 && m == 0 { sleep_ms(5); }
    }
    let code = proc::child_join(k);
    check("stdout", out == "out hello\n" || out == "out hello\r\n");
    check("stderr", err == "err yes\n" || err == "err yes\r\n");
    check("exit code", code == 7);
    if failed > 0 { print(failed, " failed"); print(out); print(err); exit(1); }
}
