#!/usr/bin/env python3
"""Compare /infill (fill in the middle) of llama.cpp's llama-server and of
the Goose server: the same requests to both, the responses compared less
what changes from run to run. Both run the same model, one with FIM tokens
(scripts/compare-server.sh's ports):
    scripts/compare-infill.py [ref_port] [goose_port]"""
import json
import sys
import urllib.request

REF = int(sys.argv[1]) if len(sys.argv) > 1 else 18431
GOOSE = int(sys.argv[2]) if len(sys.argv) > 2 else 18432
VOLATILE = {"timings", "id_slot", "tokens_cached"}


def call(port, body, raw=None):
    data = raw if raw is not None else json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/infill", data, {"Content-Type": "application/json"})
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
    return [clean(json.loads(l[6:])) for l in text.split("\n") if l.startswith("data: ")]


def cases():
    base = {"n_predict": 24, "temperature": 0}
    pre = "def add(a, b):\n    \"\"\"Add two numbers.\"\"\"\n"
    suf = "\n\nprint(add(2, 3))\n"
    yield {**base, "input_prefix": pre, "input_suffix": suf}
    yield {**base, "input_prefix": pre, "input_suffix": suf, "stream": True}
    yield {**base, "input_prefix": pre, "input_suffix": suf, "prompt": "    return"}
    yield {**base, "input_prefix": pre, "input_suffix": suf, "prompt": 5}
    yield {**base, "input_prefix": [pre, 13], "input_suffix": [suf]}
    yield {**base, "input_prefix": pre, "input_suffix": suf,
           "input_extra": [{"filename": "util.py", "text": "def sub(a, b):\n    return a - b\n"}, {"text": "# no name\n"}]}
    yield {**base, "input_prefix": pre * 200, "input_suffix": suf * 200, "prompt": "    return"}
    yield {**base, "input_prefix": pre, "input_suffix": suf, "n_predict": 2, "seed": 3, "temperature": 0.8}
    # errors
    yield {**base, "input_prefix": pre}
    yield {**base, "input_suffix": suf}
    yield {**base}
    yield {**base, "input_prefix": 5, "input_suffix": suf}
    yield {**base, "input_prefix": [pre, {}], "input_suffix": suf}
    yield {**base, "input_prefix": pre, "input_suffix": suf, "input_extra": {}}
    yield {**base, "input_prefix": pre, "input_suffix": suf, "input_extra": [{"filename": "a"}]}
    yield {**base, "input_prefix": pre, "input_suffix": suf, "input_extra": [{"text": "x", "filename": 1}]}
    yield {**base, "input_prefix": pre, "input_suffix": suf, "input_extra": "x", "prompt": 1}


def main():
    n_diff = 0
    for body in cases():
        stream = body.get("stream", False)
        a, b = ((s, parse(t, stream and s == 200)) for s, t in (call(p, body) for p in (REF, GOOSE)))
        same = a == b
        n_diff += not same
        print(f"{'same' if same else 'DIFF'} {json.dumps(body)[:120]}")
        if not same:
            print(f"  llama-server: {json.dumps(a)[:1200]}")
            print(f"  port:         {json.dumps(b)[:1200]}")
    print(f"{n_diff} different")
    sys.exit(n_diff != 0)


main()
