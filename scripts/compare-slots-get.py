#!/usr/bin/env python3
"""Compare GET /slots of llama.cpp's llama-server and of the Goose server:
the same requests to both, one at a time, each followed by GET /slots, the
responses compared, members in their order. Both run the same model with
the same arguments (scripts/compare-server.sh's ports), e.g. -np 2 -c 2048
--slot-save-path DIR, --embeddings for the embeddings cases, a reranker
with --rerank for the rerank ones:
    scripts/compare-slots-get.py [ref_port] [goose_port] [completion|embeddings|rerank]
The task numbers count every task llama-server makes, the NEXT_RESPONSE of
each step among them, so they match only with requests one at a time."""
import json
import sys
import urllib.request

REF = int(sys.argv[1]) if len(sys.argv) > 1 else 18431
GOOSE = int(sys.argv[2]) if len(sys.argv) > 2 else 18432
MODE = sys.argv[3] if len(sys.argv) > 3 else "completion"
# what differs from run to run: times, and the generated ids (strings; a slot's or task's id is a number)
VOLATILE = {"created", "timings", "system_fingerprint"}


class Obj(list):
    pass


def call(port, method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data, {"Content-Type": "application/json"},
                                 method=method)
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            status, text = r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        status, text = e.code, e.read().decode("utf-8", "replace")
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


def completion_cases():
    yield "GET", "/slots", None
    yield "GET", "/slots?fail_on_no_slot=1", None
    yield "POST", "/completion", {"prompt": "Hello", "n_predict": 5, "seed": 1}
    yield "POST", "/completion", {"prompt": "Hello there my friend", "n_predict": 8, "stop": ["x"], "seed": 2}
    yield "POST", "/completion", {"prompt": "The capital of France is", "n_predict": 12, "temperature": 0,
                                  "top_k": 5, "repeat_penalty": 1.1, "n_probs": 2, "seed": 7}
    yield "POST", "/completion", {"prompt": "Count: 1, 2, 3,", "n_predict": 20, "stop": [" 6"], "temperature": 0}
    yield "POST", "/completion", {"prompt": "Write a list:\n1.", "n_predict": 16, "temperature": 0}
    yield "POST", "/completion", {"prompt": "Once upon a time", "n_predict": 6, "stream": True, "seed": 3}
    yield "POST", "/v1/completions", {"prompt": "Once upon a time", "max_tokens": 4, "seed": 4}
    yield "POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "Say hi"}], "max_tokens": 6,
                                           "temperature": 0}
    yield "POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "Say hi"}], "max_tokens": 3,
                                           "logprobs": True, "top_logprobs": 2, "stream": True, "seed": 5}
    yield "POST", "/infill", {"input_prefix": "def f(x):\n    ", "input_suffix": "\n    return y\n", "n_predict": 4,
                              "temperature": 0}
    # errors: a task, or none
    yield "POST", "/completion", {"prompt": "", "n_predict": 4}
    yield "POST", "/completion", {"prompt": [999999999], "n_predict": 4}
    yield "POST", "/completion", {"prompt": "word " * 1100, "n_predict": 4}
    yield "POST", "/completion", {"prompt": "Hi", "n_predict": 4, "n_probs": "x"}
    yield "POST", "/completion", {"prompt": "Hi", "grammar": "root ::= ["}
    yield "POST", "/completion", {"n_predict": 4}
    yield "POST", "/v1/chat/completions/control", {"id": "chatcmpl-x", "action": "reasoning_end"}
    yield "POST", "/v1/chat/completions/control", {"id": "chatcmpl-x", "action": "other"}
    yield "POST", "/slots/0?action=save", {"filename": "compare-slots.bin"}
    yield "POST", "/slots/1?action=erase", {}
    yield "POST", "/slots/0?action=restore", {"filename": "compare-slots.bin"}
    yield "POST", "/slots/0?action=save", {"filename": "../x"}
    yield "POST", "/slots/0?action=other", {}
    yield "POST", "/completion", {"prompt": "Hello", "n_predict": 3, "id_slot": 1, "seed": 6}
    yield "POST", "/tokenize", {"content": "Hello"}
    yield "GET", "/props", None
    yield "POST", "/completion", {"prompt": "Hello again", "n_predict": 2, "seed": 7}


def embeddings_cases():
    yield "GET", "/slots", None
    yield "POST", "/embedding", {"content": "Hello world"}
    yield "POST", "/v1/embeddings", {"input": ["one", "two", "three"]}
    yield "POST", "/v1/embeddings", {"input": ["a b", "c", "d e f", "g", "h"]}
    yield "POST", "/v1/embeddings", {"input": ""}
    # not an input that fails: llama-server launches the request's tasks before one fails, the
    # port refuses the request first, and the slots' last tasks and the numbering differ after
    yield "POST", "/completion", {"prompt": "Hello", "n_predict": 3, "seed": 8}


def rerank_cases():
    q = "What is the capital of France?"
    yield "GET", "/slots", None
    yield "POST", "/rerank", {"query": q, "documents": ["Paris is the capital of France.", "Bananas are yellow."]}
    yield "POST", "/rerank", {"query": q, "documents": ["a", "b", "c", "d", "e"], "top_n": 2}
    yield "POST", "/v1/embeddings", {"input": q}


def first_diff(a, b, at=""):
    """Where a and b first differ, and their values there."""
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        for i, (x, y) in enumerate(zip(a, b)):
            if x != y:
                return first_diff(x, y, f"{at}/{x[0] if isinstance(a, Obj) else i}")
        if len(a) != len(b):
            return f"{at}: {len(a)} items, {len(b)} items"
    return f"{at}: {json.dumps(a)[:300]} | {json.dumps(b)[:300]}"


def main():
    n_diff = 0
    cases = {"completion": completion_cases, "embeddings": embeddings_cases, "rerank": rerank_cases}[MODE]()
    for method, path, body in cases:
        for m, p, b in [(method, path, body)] + ([("GET", "/slots", None)] if path != "/slots" else []):
            a, z = (call(port, m, p, b) for port in (REF, GOOSE))
            # of the request, its status: its response is other scripts' to compare
            if not p.startswith("/slots") or m != "GET":
                a, z = a[0], z[0]
            same = a == z
            n_diff += not same
            label = f"{m} {p} {json.dumps(b)[:80] if b is not None else ''}"
            print(f"{'same' if same else 'DIFF'} {label}")
            if not same:
                print(f"  llama-server | port at {first_diff(a, z)}")
    print(f"{n_diff} different")
    sys.exit(n_diff != 0)


main()
