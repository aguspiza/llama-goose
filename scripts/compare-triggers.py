#!/usr/bin/env python3
"""Compare lazy grammars started by regular expressions (grammar_triggers of
type 2, a pattern searched for, and 3, a pattern the whole output matches)
in llama.cpp's llama-server and in the Goose server: the same /completion
requests to both, the responses compared. Both run the same model
(scripts/compare-server.sh's ports):
    scripts/compare-triggers.py [ref_port] [goose_port]"""
import json
import sys
import urllib.request

REF = int(sys.argv[1]) if len(sys.argv) > 1 else 18431
GOOSE = int(sys.argv[2]) if len(sys.argv) > 2 else 18432
VOLATILE = {"timings", "id_slot", "tokens_cached"}


def call(port, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/completion", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return r.status, {k: v for k, v in json.loads(r.read()).items() if k not in VOLATILE}
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")


def lazy(prompt, grammar, triggers, n=24):
    return {"prompt": prompt, "n_predict": n, "temperature": 0, "grammar": grammar, "grammar_lazy": True,
            "grammar_triggers": [{"type": t, "value": v} for t, v in triggers]}


def cases():
    paris = 'root ::= "Paris, of course." [a-z ]*'
    yield lazy("The capital of France is", paris, [(2, "\\s+(P)")])
    yield lazy("The capital of France is", paris, [(2, "(Par)is")])
    yield lazy("The capital of France is", paris, [(2, "P")])
    yield lazy("The capital of France is", paris, [(2, "zzz(P)")])
    yield lazy("The capital of France is", paris, [(3, "\\s*(P)[\\s\\S]*")])
    yield lazy("The capital of France is", paris, [(3, "^[\\s\\S]*?(Paris)$")])
    yield lazy("The capital of France is", paris, [(1, "Paris"), (2, "\\s(P)")])
    yield lazy("The capital of France is", paris, [(2, "(?!xyz) (P)")])
    nums = 'root ::= [0-9]+ ("." [0-9]+)? " " [a-z ]*'
    yield lazy("Two plus two equals", nums, [(2, "\\s+(\\d)")])
    yield lazy("List three fruits:", 'root ::= "apple, pear, plum" [a-z ,]*', [(2, "(\\n)?(\\d|-|\\*)")], 32)
    yield lazy("List three fruits:", 'root ::= "apple" [a-z ,]*', [(2, "[a-z]+(,)")], 32)
    # the patterns that do not parse, as std::regex refuses them
    for bad in ["(P", "P)", "[a", "a{2", "a{2,1}", "*a", "(?<a)", "\\", "[b-a]", "\\x4", "{2}"]:
        yield lazy("The capital of France is", paris, [(2, bad)])
    yield lazy("The capital of France is", paris, [(2, "a**(P)")])


def main():
    n_diff = 0
    for body in cases():
        a, b = call(REF, body), call(GOOSE, body)
        same = a == b
        n_diff += not same
        print(f"{'same' if same else 'DIFF'} {json.dumps(body['grammar_triggers'])}: {json.dumps(a)[:160]}")
        if not same:
            print(f"  port: {json.dumps(b)[:400]}")
    print(f"{n_diff} different")
    sys.exit(n_diff != 0)


main()
