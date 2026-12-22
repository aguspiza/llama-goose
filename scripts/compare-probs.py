#!/usr/bin/env python3
"""Compare the token probabilities (n_probs, post_sampling_probs, a chat's
logprobs) of llama.cpp's llama-server and of the Goose server: the same
requests to both, the responses compared less what changes from run to run.
Both run the same model (scripts/compare-server.sh's ports):
    scripts/compare-probs.py [ref_port] [goose_port]"""
import json
import sys
import urllib.request

REF = int(sys.argv[1]) if len(sys.argv) > 1 else 18431
GOOSE = int(sys.argv[2]) if len(sys.argv) > 2 else 18432
VOLATILE = {"created", "id", "timings", "system_fingerprint", "build_info", "cached_tokens"}


def call(port, path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")


def clean(v):
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items() if k not in VOLATILE}
    if isinstance(v, list):
        return [clean(x) for x in v]
    return v


def parse(text, stream):
    if not stream:
        try:
            return clean(json.loads(text))
        except ValueError:
            return text
    return [p if p == "[DONE]" else clean(json.loads(p))
            for p in (b.strip()[6:] for b in text.split("\n\n") if b.strip().startswith("data: "))]


def cases():
    fox = "The quick brown fox jumps over the lazy dog. " * 3
    g = {"temperature": 0, "n_predict": 24}
    yield "/completion", {"prompt": fox, **g, "n_probs": 5}
    yield "/completion", {"prompt": fox, **g, "n_probs": 3, "stream": True}
    yield "/completion", {"prompt": fox, **g, "n_probs": 4, "post_sampling_probs": True, "temperature": 0.8, "seed": 3, "top_k": 20}
    yield "/completion", {"prompt": fox, **g, "n_probs": 4, "post_sampling_probs": True}
    yield "/completion", {"prompt": fox, **g, "n_probs": 6, "temperature": 0.7, "seed": 11}
    yield "/completion", {"prompt": fox, **g, "n_probs": 2, "stop": ["lazy"]}
    yield "/completion", {"prompt": fox, **g, "logprobs": 3}
    yield "/completion", {"prompt": "Emojis and CJK: 🦊🐶 狐狸和狗, ", **g, "n_probs": 3, "n_predict": 16}
    yield "/completion", {"prompt": "Emojis and CJK: 🦊🐶 狐狸和狗, ", **g, "n_probs": 3, "n_predict": 16, "stream": True}
    yield "/completion", {"prompt": fox, **g, "n_probs": 200, "n_predict": 3}
    yield "/v1/completions", {"prompt": fox, "max_tokens": 16, "temperature": 0, "logprobs": 3}
    yield "/v1/completions", {"prompt": fox, "max_tokens": 16, "temperature": 0, "logprobs": 3, "stream": True}
    chat = {"messages": [{"role": "user", "content": "Name three animals."}], "max_tokens": 24, "temperature": 0}
    yield "/v1/chat/completions", {**chat, "logprobs": True}
    yield "/v1/chat/completions", {**chat, "logprobs": True, "top_logprobs": 2}
    yield "/v1/chat/completions", {**chat, "logprobs": True, "top_logprobs": 2, "stream": True}
    yield "/v1/chat/completions", {**chat, "top_logprobs": 2}
    yield "/v1/chat/completions", {**chat, "logprobs": False}


def main():
    n_diff = 0
    for path, body in cases():
        stream = body.get("stream", False)
        a, b = ((s, parse(t, stream)) for s, t in (call(p, path, body) for p in (REF, GOOSE)))
        if a != b:
            n_diff += 1
            print(f"DIFF {path} {json.dumps(body)[:120]}")
            print(f"  llama-server: {json.dumps(a)[:700]}")
            print(f"  port:         {json.dumps(b)[:700]}")
        else:
            print(f"same {path} {json.dumps(body)[:100]}")
    print(f"{n_diff} different")
    sys.exit(n_diff != 0)


main()
