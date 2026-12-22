#!/usr/bin/env python3
"""Compare /v1/chat/completions/control (the reasoning_end action) of
llama.cpp's llama-server and of the Goose server, with a reasoning model
(Qwen3): its errors, a control on a request that did not arm it, and one
that ends a streamed reasoning. Where the reasoning ends depends on when the
control arrives, so of that one the shape is compared: the control's answer,
a reasoning shorter than the same request's without control, and an answer
after it. Both run the same model (scripts/compare-server.sh's ports):
    scripts/compare-control.py [ref_port] [goose_port]"""
import json
import sys
import urllib.request

REF = int(sys.argv[1]) if len(sys.argv) > 1 else 18431
GOOSE = int(sys.argv[2]) if len(sys.argv) > 2 else 18432
CHAT = {"messages": [{"role": "user", "content": "Explain in detail why the sky is blue."}],
        "max_tokens": 400, "temperature": 0, "stream": True}


def call(port, path, body, raw=None):
    data = raw if raw is not None else json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode())


def stream(port, body, control_after=None):
    """The stream's reasoning and content, and the control's answer, sent
    after control_after reasoning chunks."""
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    reasoning, content, answer, n = "", "", None, 0
    with urllib.request.urlopen(req, timeout=600) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            for c in chunk.get("choices", []):
                d = c.get("delta", {})
                if d.get("reasoning_content"):
                    reasoning += d["reasoning_content"]
                    n += 1
                if d.get("content"):
                    content += d["content"]
            if control_after is not None and answer is None and n >= control_after:
                answer = call(port, "/v1/chat/completions/control", {"id": chunk["id"], "action": "reasoning_end"})
    return reasoning, content, answer


def shape(port):
    full, _, _ = stream(port, CHAT)
    not_armed = stream(port, CHAT, control_after=3)[2]
    reasoning, content, answer = stream(port, {**CHAT, "reasoning_control": True}, control_after=3)
    return {"not armed": not_armed, "armed": answer, "reasoning shorter": len(reasoning) < len(full),
            "answer after it": len(content) > 0}


def main():
    n_diff = 0
    errors = [({}, None), ({"id": "chatcmpl-x"}, None), ({"id": "chatcmpl-x", "action": "stop"}, None),
              ({"id": "chatcmpl-none", "action": "reasoning_end"}, None)]
    for body, raw in errors:
        a, b = (call(p, "/v1/chat/completions/control", body, raw) for p in (REF, GOOSE))
        same = a == b
        n_diff += not same
        print(f"{'same' if same else 'DIFF'} {body if raw is None else raw}: {a}" + ("" if same else f" / port {b}"))
    a, b = shape(REF), shape(GOOSE)
    same = a == b
    n_diff += not same
    print(f"{'same' if same else 'DIFF'} live: {a}" + ("" if same else f" / port {b}"))
    print(f"{n_diff} different")
    sys.exit(n_diff != 0)


main()
