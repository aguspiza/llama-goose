#!/usr/bin/env python3
"""Start a server from a saved slot, so a long first prompt (an agent's
system prompt and tools) is not computed again in every session. It uses
the server's own API: --slot-save-path, then POST /slots/0?action=restore
once /health answers, and POST /slots/0?action=save to keep a slot.

    scripts/warm-start.py serve DIR NAME PORT server.exe args...
        starts the server with --slot-save-path DIR on PORT, restores DIR/NAME
        into slot 0 if it exists, and runs until the server stops (Ctrl-C).
    scripts/warm-start.py save NAME PORT
        saves slot 0 of the server on PORT as NAME, after a first session.
    scripts/warm-start.py demo DIR server.exe args...
        the whole case, timed: one request with a long system prompt, the
        slot saved, the server started again from it, and a request with the
        same system prompt and another question.

The server is llama.cpp's llama-server or tools/server.exe, given -m model
and its other options in args. A request that lands in another slot does
not find the restored prompt: with one slot (-np 1) every request finds it.
"""
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

DEMO_PORT = 18441


def call(port, method, path, body=None, timeout=600):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def wait_ready(port, proc):
    while proc.poll() is None:
        try:
            if call(port, "GET", "/health", timeout=5)[0] == 200:
                return True
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            pass
        time.sleep(0.2)
    return False


def start(dir, port, server, args, log):
    os.makedirs(dir, exist_ok=True)
    cmd = [server, *args, "--port", str(port), "--slot-save-path", dir + "/"]
    proc = subprocess.Popen(cmd, stdout=log, stderr=log)
    if not wait_ready(port, proc):
        sys.exit(f"the server stopped before it was ready: {' '.join(cmd)}")
    return proc


def restore(dir, name, port):
    if not os.path.exists(os.path.join(dir, name)):
        print(f"no {name} in {dir}: the first prompt is computed, then save it")
        return
    status, r = call(port, "POST", "/slots/0?action=restore", {"filename": name})
    if status != 200:
        sys.exit(f"restore failed ({status}): {r}")
    print(f"restored {r['n_restored']} tokens ({r['n_read']} bytes) "
          f"in {r['timings']['restore_ms']:.0f} ms")


def save(name, port):
    status, r = call(port, "POST", "/slots/0?action=save", {"filename": name})
    if status != 200:
        sys.exit(f"save failed ({status}): {r}")
    print(f"saved {r['n_saved']} tokens ({r['n_written']} bytes) "
          f"in {r['timings']['save_ms']:.0f} ms")


def serve(dir, name, port, server, args):
    proc = start(dir, port, server, args, None)
    restore(dir, name, port)
    try:
        proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        proc.wait()


# A system prompt as long as an agent's, the same in every run.
def long_system_prompt():
    rules = [f"Rule {i}: when a task mentions item {i}, check its owner, its date and its "
             f"state, and answer with the three of them in one line." for i in range(1, 121)]
    return "You are a careful assistant.\n" + "\n".join(rules)


def ask(port, question):
    body = {"messages": [{"role": "system", "content": long_system_prompt()},
                         {"role": "user", "content": question}],
            "max_tokens": 8, "temperature": 0}
    t = time.time()
    status, r = call(port, "POST", "/v1/chat/completions", body)
    if status != 200:
        sys.exit(f"request failed ({status}): {r}")
    tm = r["timings"]
    print(f"  {tm['prompt_n']} prompt tokens computed, {tm.get('cache_n', 0)} from the cache, "
          f"{tm['prompt_ms']:.0f} ms of prompt, {time.time() - t:.1f} s in all")


def demo(dir, server, args):
    name = "warm-start-demo.bin"
    path = os.path.join(dir, name)
    if os.path.exists(path):
        os.remove(path)
    with open(os.path.join(dir, "warm-start-demo.log"), "w") as log:
        print("1. a cold server, the first question:")
        proc = start(dir, DEMO_PORT, server, args, log)
        ask(DEMO_PORT, "What is the state of item 7?")
        save(name, DEMO_PORT)
        proc.terminate()
        proc.wait()
        print("2. a new server, started from the saved slot, another question:")
        proc = start(dir, DEMO_PORT, server, args, log)
        restore(dir, name, DEMO_PORT)
        ask(DEMO_PORT, "Who owns item 42?")
        proc.terminate()
        proc.wait()


def main(argv):
    if len(argv) >= 5 and argv[0] == "serve":
        serve(argv[1], argv[2], int(argv[3]), argv[4], argv[5:])
    elif len(argv) == 3 and argv[0] == "save":
        save(argv[1], int(argv[2]))
    elif len(argv) >= 3 and argv[0] == "demo":
        os.makedirs(argv[1], exist_ok=True)
        demo(argv[1], argv[2], argv[3:])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
