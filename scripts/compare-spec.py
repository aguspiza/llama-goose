#!/usr/bin/env python3
"""Compare the speculative decoding of llama.cpp's llama-server and of the
Goose port: the same requests to both, whose texts, tokens and numbers of
drafted and accepted tokens must be the same.

    compare-spec.py REF_PORT PORT

scripts/compare-spec.sh starts the servers, once for each --spec-type.
"""
import json
import sys
import urllib.request

FOX = ("The quick brown fox jumps over the lazy dog, and the lazy dog sleeps under the old oak tree by the river. "
       "In the morning the fox comes back to look for the hens, but the farmer has closed the gate of the yard. ")
CODE = """def area(shape, a, b):
    if shape == "square":
        return a * a
    if shape == "rectangle":
        return a * b
    if shape == "triangle":
        return a * b / 2
    raise ValueError("unknown shape: " + shape)
"""
LIST = 'root ::= "[" item ("," " "? item)* "]"\nitem ::= "\\"" [a-z ]+ "\\""'


def cases():
    greedy = {"temperature": 0, "n_predict": 160, "return_tokens": True}
    yield "greedy", "/completion", {"prompt": FOX * 3, **greedy}
    yield "goes on", "/completion", {"prompt": FOX * 3 + FOX[:60], **greedy}
    yield "limit", "/completion", {"prompt": FOX * 2, **greedy, "n_predict": 37}
    yield "stop", "/completion", {"prompt": FOX * 3, **greedy, "stop": ["the farmer"]}
    yield "sampled", "/completion", {"prompt": FOX * 3, **greedy, "temperature": 0.8, "seed": 42}
    yield "penalties", "/completion", {"prompt": FOX * 3, **greedy, "repeat_penalty": 1.05, "seed": 7, "temperature": 0.5}
    yield "code", "/completion", {"prompt": CODE + "\n\n# the same function, with type hints\n", **greedy}
    yield "shorter", "/completion", {"prompt": FOX, **greedy}
    yield "grammar", "/completion", {"prompt": 'Colors: ["red", "green", "blue", "red", "green", "blue", "red", "green", "blue"]\nColors: ',
                                     **greedy, "grammar": LIST, "n_predict": 80}
    yield "stream", "/completion", {"prompt": FOX * 3, **greedy, "stream": True}
    yield "chat", "/v1/chat/completions", {
        "messages": [{"role": "user", "content": "Write this function again, with a circle too:\n" + CODE}],
        "temperature": 0, "max_tokens": 400}
    yield "no cache", "/completion", {"prompt": CODE * 2 + CODE[:100], **greedy, "cache_prompt": False, "n_predict": 300}


def call(port, path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        text = r.read().decode()
    if not body.get("stream"):
        return [json.loads(text)]
    return [json.loads(line[6:]) for line in text.split("\n") if line.startswith("data: {")]


def result(events):
    """The text, the tokens, and the drafted and accepted counts."""
    texts, tokens = [], []
    for e in events:
        if "choices" in e:
            texts.append(json.dumps(e["choices"][0]["message"], sort_keys=True))
        else:
            texts.append(e.get("content", ""))
            tokens += e.get("tokens", [])
    t = events[-1].get("timings", {})
    return texts, tokens, t.get("predicted_n"), t.get("draft_n", 0), t.get("draft_n_accepted", 0)


def main():
    ref_port, port = sys.argv[1:3]
    n_diff = n_drafted = n_accepted = 0
    for name, path, body in cases():
        a, b = (result(call(p, path, body)) for p in (ref_port, port))
        n_drafted += a[3]
        n_accepted += a[4]
        if a != b:
            n_diff += 1
            print(f"  DIFF {name}: (predicted, drafted, accepted) {a[2:]} and {b[2:]}")
            print(f"    llama-server: {''.join(a[0])!r}\n    port:         {''.join(b[0])!r}")
    print(f"  {n_diff} different, {n_drafted} tokens drafted, {n_accepted} accepted")
    sys.exit(n_diff != 0)


main()
