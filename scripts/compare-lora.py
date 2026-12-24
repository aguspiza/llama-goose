#!/usr/bin/env python3
"""Compare llama.cpp's llama-server and the Goose server with LoRA adapters:
GET and POST /lora-adapters, requests with their own `lora`, the server's
scales changed between requests, and the slots and prompt cache that keep
the state of each config. Both run the same model with two adapters, the
same arguments (scripts/compare-server.sh's ports), e.g.
    --lora a.gguf,b.gguf -np 2 --slots -c 2048
    scripts/compare-lora.py [ref_port] [goose_port] [server|disk|alora]
disk: long prompts of several configs that the RAM cache drops to the
disk, which keeps those of the server's config at its start, then the disk
cache's counters (/metrics); each server with a --cache-disk of its own,
-np 1 -c 4096 --cache-ram 30 --cache-disk-min-tokens 64 --metrics.
alora: two aLoRA adapters (invocation tokens) and a plain one, in that
order: chats whose prompt has an invocation, prompts without one, two
aLoRAs at once, an aLoRA with the plain one.
The responses are compared whole, members in their order, but for the
times and the generated ids."""
import json
import sys
import threading
import time
import urllib.request

REF = int(sys.argv[1]) if len(sys.argv) > 1 else 18431
GOOSE = int(sys.argv[2]) if len(sys.argv) > 2 else 18432
MODE = sys.argv[3] if len(sys.argv) > 3 else "server"
# the media marker is random, per request; "ui": the port has no web UI; build_info: the port's build
VOLATILE = {"created", "timings", "system_fingerprint", "media_marker", "ui", "build_info"}


class Obj(list):
    pass


def call(port, method, path, body=None, raw=None):
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data, {"Content-Type": "application/json"},
                                 method=method)
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            status, text = r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        status, text = e.code, e.read().decode("utf-8", "replace")
    if text.startswith("data: "):
        return status, [strip(json.loads(line[6:], object_pairs_hook=Obj)) for line in text.splitlines()
                        if line.startswith("data: ") and line[6:] != "[DONE]"]
    try:
        return status, strip(json.loads(text, object_pairs_hook=Obj))
    except ValueError:
        return status, text


def strip(v):
    if isinstance(v, Obj):
        return Obj((k, strip(x)) for k, x in v if k not in VOLATILE and not (k == "id" and isinstance(x, str)))
    if isinstance(v, list):
        return [strip(x) for x in v]
    return v


P = "The capital of France is"
Q = "Write a short list of fruits:\n1."


def cmpl(prompt, lora=None, n=12, **kw):
    body = {"prompt": prompt, "n_predict": n, "temperature": 0, **kw}
    if lora is not None:
        body["lora"] = lora
    return "POST", "/completion", body


def cases():
    yield "GET", "/lora-adapters", None
    yield cmpl(P)
    yield cmpl(P, [{"id": 0, "scale": 0.5}])
    yield cmpl(P, [])
    yield cmpl(P, [{"id": 1, "scale": 1.0}, {"id": 0, "scale": 0}])
    yield cmpl(P, [{"id": 1, "scale": 2}, {"id": 1, "scale": 0.25}, {"id": 0, "scale": -1}])
    yield cmpl(P, [{"id": 5, "scale": 1.0}])
    yield cmpl(P, [{"scale": 1.0}, 3, {"id": "a", "scale": "b"}])
    yield cmpl(P, "x")
    yield cmpl(P, {"id": 0})
    # the same prompt with the first config again: the prompt cache's state of it
    yield cmpl(P)
    yield cmpl(Q, [{"id": 0, "scale": 1.0}], n=16)
    yield cmpl(Q, [{"id": 0, "scale": 1.0}], n=16)
    yield cmpl(Q, n=16, stream=True)
    yield "POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "Say hi"}], "max_tokens": 8,
                                           "temperature": 0, "lora": [{"id": 1, "scale": 0.7}]}
    yield "POST", "/v1/completions", {"prompt": P, "max_tokens": 6, "temperature": 0, "lora": [{"id": 0, "scale": 1}]}
    yield "GET", "/props", None
    # the server's scales
    yield "POST", "/lora-adapters", [{"id": 0, "scale": 0.2}]
    yield "GET", "/lora-adapters", None
    yield cmpl(P)
    yield cmpl(P, [{"id": 0, "scale": 1.0}, {"id": 1, "scale": 1.0}])
    yield "POST", "/lora-adapters", [{"id": 1, "scale": 0.5}, {"id": 0, "scale": 0.0}, {"id": 9, "scale": 3}]
    yield "GET", "/lora-adapters", None
    yield cmpl(Q, n=8)
    yield "POST", "/lora-adapters", {"id": 0, "scale": 1}
    yield "POST", "/lora-adapters", []
    yield "GET", "/lora-adapters", None
    yield cmpl(P)
    yield "POST", "/lora-adapters", [{"id": 0, "scale": 1}, {"id": 1, "scale": 1}]
    yield cmpl(P)


def disk_cases():
    topics = ["the sea", "mountains", "the city", "a forest", "the desert"]
    configs = [None, [{"id": 0, "scale": 1.0}], None, [{"id": 1, "scale": 0.5}], [{"id": 0, "scale": 1}, {"id": 1, "scale": 1}]]
    for t, lora in zip(topics, configs):
        yield cmpl(f"Write about {t}. " + "Some words to fill the prompt. " * 25, lora, n=2)
    yield cmpl("Write about the sea. " + "Some words to fill the prompt. " * 25, None, n=2)
    yield "POST", "/lora-adapters", [{"id": 0, "scale": 0.5}]
    for t in ["the sky", "rivers", "the moon"]:
        yield cmpl(f"Write about {t}. " + "Other words to fill the prompt. " * 25, None, n=2)
    yield cmpl("Write about the city. " + "Some words to fill the prompt. " * 25, [{"id": 0, "scale": 1}, {"id": 1, "scale": 1}], n=2)


def chat(text, lora=None, n=12):
    body = {"messages": [{"role": "user", "content": text}], "max_tokens": n, "temperature": 0}
    if lora is not None:
        body["lora"] = lora
    return "POST", "/v1/chat/completions", body


def alora_cases():
    yield "GET", "/lora-adapters", None
    yield chat("Name a colour.", [{"id": 0, "scale": 1}])
    yield chat("Name a colour.", [{"id": 0, "scale": 1}])
    yield chat("Name a colour. And an animal.", [{"id": 0, "scale": 1}])
    yield chat("Name a colour.")
    yield chat("Name a colour.", [{"id": 1, "scale": 0.8}])
    yield chat("Name a colour.", [])
    yield cmpl(P, [{"id": 0, "scale": 1}])
    yield cmpl(P, [{"id": 0, "scale": 1}])
    yield chat("Name a colour.", [{"id": 0, "scale": 1}, {"id": 1, "scale": 1}])
    yield chat("Name a colour.", [{"id": 0, "scale": 1}, {"id": 2, "scale": 1}])
    yield chat("Name a colour.", [{"id": 2, "scale": 1}])
    yield chat("Name a colour.", [{"id": 0, "scale": 1}])
    yield "POST", "/lora-adapters", [{"id": 1, "scale": 1}]
    yield chat("Name a fruit.")
    yield chat("Name a fruit.", [{"id": 0, "scale": 1}])
    yield cmpl("<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nHello<|im_end|>\n<|im_start|>assistant\n",
               [{"id": 0, "scale": 1}])


def disk_metrics(port):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics") as r:
        text = r.read().decode()
    return [line for line in text.splitlines()
            if line.startswith("llamacpp:prompt_cache_disk") and "seconds" not in line]


def concurrent(port):
    """Two requests at once with other configs: never in one batch. Which
    slot each takes depends on which arrives first: the slot is left out."""
    out = [None, None]
    reqs = [cmpl(P, [{"id": 0, "scale": 1.0}], n=16), cmpl(Q, [{"id": 1, "scale": 1.0}], n=16)]

    def go(i):
        out[i] = call(port, *reqs[i])
    ts = [threading.Thread(target=go, args=(i,)) for i in range(2)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return [(s, Obj((k, x) for k, x in r if k != "id_slot") if isinstance(r, Obj) else r) for s, r in out]


def first_diff(a, b, at=""):
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        for i, (x, y) in enumerate(zip(a, b)):
            if x != y:
                return first_diff(x, y, f"{at}/{x[0] if isinstance(a, Obj) else i}")
        if len(a) != len(b):
            return f"{at}: {len(a)} items, {len(b)} items"
    return f"{at}: {json.dumps(a)[:300]} | {json.dumps(b)[:300]}"


def main():
    n_diff = 0
    if MODE == "disk":
        for method, path, body in disk_cases():
            a, z = (call(port, method, path, body) for port in (REF, GOOSE))
            time.sleep(1.5)     # each file's time apart (whole seconds on Windows)
            same = a == z
            n_diff += not same
            print(f"{'same' if same else 'DIFF'} {method} {path} {json.dumps(body)[:90] if body is not None else ''}")
            if not same:
                print(f"  llama-server | port at {first_diff(a, z)}")
        a, z = disk_metrics(REF), disk_metrics(GOOSE)
        n_diff += a != z
        print(f"{'same' if a == z else 'DIFF'} the disk cache's counters")
        if a != z:
            print("\n".join(f"  {x} | {y}" for x, y in zip(a, z) if x != y))
        print(f"{n_diff} different")
        sys.exit(n_diff != 0)
    for method, path, body in (alora_cases() if MODE == "alora" else cases()):
        for m, p, b in [(method, path, body), ("GET", "/slots", None)]:
            a, z = (call(port, m, p, b) for port in (REF, GOOSE))
            same = a == z
            n_diff += not same
            print(f"{'same' if same else 'DIFF'} {m} {p} {json.dumps(b)[:90] if b is not None else ''}")
            if not same:
                print(f"  llama-server | port at {first_diff(a, z)}")
    for _ in range(2 if MODE == "server" else 0):
        a, z = concurrent(REF), concurrent(GOOSE)
        same = a == z
        n_diff += not same
        print(f"{'same' if same else 'DIFF'} two requests at once, other configs")
        if not same:
            print(f"  llama-server | port: {a} | {z}")
    print(f"{n_diff} different")
    sys.exit(n_diff != 0)


main()
