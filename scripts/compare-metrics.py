#!/usr/bin/env python3
"""Compare GET /metrics and POST /props of llama.cpp's llama-server and of
the Goose server: the same requests to both, one at a time, each followed
by GET /metrics, whose lines are compared in their order, the values of the
times and rates excepted. Both run the same model with the same arguments
and --metrics (scripts/compare-server.sh's ports):
    scripts/compare-metrics.py [ref_port] [goose_port] [completion|spec|embeddings|disk|plain]
spec repeats text for n-gram drafts (--spec-type ngram-simple), embeddings
needs --embeddings, disk a --cache-disk of each server's own (one slot,
-c 4096 --cache-ram 30 --cache-disk-min-tokens 64), plain is a server
without --metrics nor --props."""
import json
import sys
import time
import urllib.request

REF = int(sys.argv[1]) if len(sys.argv) > 1 else 18431
GOOSE = int(sys.argv[2]) if len(sys.argv) > 2 else 18432
MODE = sys.argv[3] if len(sys.argv) > 3 else "completion"
# what a clock gives: times and rates
TIMED = ("_seconds_total ", "prompt_tokens_seconds ", "predicted_tokens_seconds ")


def call(port, method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data, {"Content-Type": "application/json"},
                                 method=method)
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return r.status, dict(r.headers), r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read().decode("utf-8", "replace")


def metrics_view(resp):
    """The status, the content type, whether there is a start time, and the
    lines with the timed values blanked."""
    status, headers, text = resp
    lines = []
    for line in text.split("\n"):
        if not line.startswith("#") and any(t in line for t in TIMED):
            line = line[:line.rindex(" ")] + " <timed>"
        lines.append(line)
    return status, headers.get("Content-Type"), "Process-Start-Time-Unix" in headers, lines


def completion_cases():
    yield "POST", "/completion", {"prompt": "Hello", "n_predict": 5, "seed": 1}
    yield "POST", "/completion", {"prompt": "Hello", "n_predict": 5, "seed": 1}
    yield "POST", "/completion", {"prompt": "The capital of France is", "n_predict": 12, "temperature": 0}
    yield "POST", "/completion", {"prompt": "Count: 1, 2, 3,", "n_predict": 20, "stop": [" 6"], "temperature": 0}
    yield "POST", "/completion", {"prompt": "Once upon a time", "n_predict": 6, "stream": True, "seed": 3}
    yield "POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "Say hi"}], "max_tokens": 6,
                                           "temperature": 0}
    yield "POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "Say hi"}], "max_tokens": 6,
                                           "temperature": 0}
    yield "POST", "/completion", {"prompt": "word " * 700, "n_predict": 3, "temperature": 0}
    yield "POST", "/completion", {"prompt": "", "n_predict": 4}
    yield "POST", "/completion", {"prompt": [999999999], "n_predict": 4}
    yield "POST", "/completion", {"prompt": "Hi", "n_predict": 0}
    yield "POST", "/tokenize", {"content": "Hello"}
    yield "POST", "/props", {}


def spec_cases():
    text = "The quick brown fox jumps over the lazy dog. " * 6
    yield "POST", "/completion", {"prompt": text, "n_predict": 40, "temperature": 0}
    yield "POST", "/completion", {"prompt": "Repeat: a b c d e f a b c d e f a b c d e f", "n_predict": 30,
                                  "temperature": 0}


def embeddings_cases():
    yield "POST", "/embedding", {"content": "Hello world"}
    yield "POST", "/v1/embeddings", {"input": ["one", "two", "three"]}


def disk_cases():
    # long prompts the RAM cache drops to the disk, one loaded back; a short one not saved
    topics = ["the sea", "mountains", "the city", "a forest"]
    for t in topics + topics[:1]:
        yield "POST", "/completion", {"prompt": f"Write about {t}. " + "Some words to fill the prompt. " * 25,
                                      "n_predict": 2, "temperature": 0}
    yield "POST", "/completion", {"prompt": "Short.", "n_predict": 2, "temperature": 0}
    yield "POST", "/completion", {"prompt": "Write about the sky. " + "Other words. " * 60, "n_predict": 2,
                                  "temperature": 0}


def plain_cases():
    yield "POST", "/props", {}
    yield "POST", "/props", {"x": 1}


def main():
    n_diff = 0
    cases = {"completion": completion_cases, "spec": spec_cases, "embeddings": embeddings_cases,
             "disk": disk_cases, "plain": plain_cases}[MODE]
    for method, path, body in [("GET", "/metrics", None)] + list(cases()):
        if path != "/metrics":
            a, z = (call(port, method, path, body) for port in (REF, GOOSE))
            if MODE == "disk":
                time.sleep(1.5)     # each file's time apart (whole seconds on Windows)
            # of the request, its status, and its body for /props
            if path == "/props":
                a, z = (a[0], a[2]), (z[0], z[2])
            else:
                a, z = a[0], z[0]
            same = a == z
            n_diff += not same
            print(f"{'same' if same else 'DIFF'} {method} {path} {json.dumps(body)[:80]}")
            if not same:
                print(f"  llama-server: {a}\n  port:         {z}")
        a, z = (metrics_view(call(port, "GET", "/metrics")) for port in (REF, GOOSE))
        same = a == z
        n_diff += not same
        print(f"{'same' if same else 'DIFF'} GET /metrics")
        if not same:
            if a[:3] != z[:3]:
                print(f"  llama-server: {a[:3]}\n  port:         {z[:3]}")
            for x, y in zip(a[3], z[3]):
                if x != y:
                    print(f"  llama-server: {x}\n  port:         {y}")
            if len(a[3]) != len(z[3]):
                print(f"  {len(a[3])} lines, {len(z[3])} lines")
    print(f"{n_diff} different")
    sys.exit(n_diff != 0)


main()
