#!/usr/bin/env python3
"""Compare the Anthropic Messages API (/v1/messages, /v1/messages/count_tokens)
of llama.cpp's llama-server and of the Goose server: the same requests to
both, the responses and the stream's events compared less what changes from
run to run. Both run the same model (scripts/compare-server.sh's ports):
    scripts/compare-anthropic.py [ref_port] [goose_port]"""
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
    events = []
    for block in text.split("\n\n"):
        if not block.strip():
            continue
        ev = {}
        for line in block.split("\n"):
            if line.startswith("event: "):
                ev["event"] = line[7:]
            elif line.startswith("data: "):
                ev["data"] = clean(json.loads(line[6:]))
        events.append(ev)
    return events


TOOLS = [{"name": "get_weather", "description": "The weather in a city",
          "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}]


def cases():
    base = {"max_tokens": 48, "temperature": 0}
    hi = [{"role": "user", "content": "Say hello in three languages."}]
    yield "/v1/messages", {**base, "messages": hi}
    yield "/v1/messages", {**base, "messages": hi, "stream": True}
    yield "/v1/messages", {**base, "system": "You are terse.", "messages": hi}
    yield "/v1/messages", {**base, "system": [{"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1.101.e51; cc_entrypoint=cli; cch=a5145;"},
                                              {"type": "text", "text": "You are terse."}], "messages": hi}
    yield "/v1/messages", {**base, "messages": [{"role": "user", "content": [{"type": "text", "text": "Count to five."}]},
                                                {"role": "assistant", "content": [{"type": "text", "text": "1, 2, 3"}]},
                                                {"role": "user", "content": "Go on."}]}
    yield "/v1/messages", {**base, "messages": hi, "stop_sequences": ["llo"]}
    yield "/v1/messages", {**base, "messages": hi, "stop_sequences": ["llo"], "stream": True}
    weather = [{"role": "user", "content": "What is the weather in Paris? Use the tool."}]
    yield "/v1/messages", {**base, "max_tokens": 300, "messages": weather, "tools": TOOLS}
    yield "/v1/messages", {**base, "max_tokens": 300, "messages": weather, "tools": TOOLS, "stream": True}
    yield "/v1/messages", {**base, "max_tokens": 300, "messages": weather, "tools": TOOLS, "tool_choice": {"type": "any"}}
    yield "/v1/messages", {**base, "max_tokens": 300, "messages": weather, "tools": TOOLS,
                           "tool_choice": {"type": "tool", "name": "get_weather"}, "stream": True}
    turn = weather + [
        {"role": "assistant", "content": [{"type": "thinking", "thinking": "I should call the tool."},
                                          {"type": "tool_use", "id": "call_1", "name": "get_weather", "input": {"city": "Paris"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_1", "content": "Sunny, 21 C"}]}]
    yield "/v1/messages", {**base, "max_tokens": 120, "messages": turn, "tools": TOOLS}
    turn2 = turn[:2] + [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_1",
                                                      "content": [{"type": "text", "text": "Sunny, "}, {"type": "text", "text": "21 C"}]}]}]
    yield "/v1/messages", {**base, "max_tokens": 120, "messages": turn2, "tools": TOOLS, "stream": True}
    yield "/v1/messages", {**base, "max_tokens": 200, "messages": hi, "thinking": {"type": "enabled", "budget_tokens": 1000}}
    yield "/v1/messages", {**base, "messages": hi, "extra_params": {"seed": 5, "temperature": 0.9}}
    yield "/v1/messages", {**base, "messages": hi, "metadata": {"user_id": "u1"}, "top_k": 1}
    yield "/v1/messages", {**base}
    yield "/v1/messages", {**base, "messages": weather, "tools": TOOLS, "tool_choice": {"type": "tool"}}
    yield "/v1/messages/count_tokens", {"messages": hi}
    yield "/v1/messages/count_tokens", {"system": "You are terse.", "messages": weather, "tools": TOOLS}


def main():
    n_diff = 0
    for path, body in cases():
        stream = body.get("stream", False)
        a, b = ((s, parse(t, stream and s == 200)) for s, t in (call(p, path, body) for p in (REF, GOOSE)))
        if a != b:
            n_diff += 1
            print(f"DIFF {path} {json.dumps(body)[:140]}")
            print(f"  llama-server: {json.dumps(a)[:900]}")
            print(f"  port:         {json.dumps(b)[:900]}")
        else:
            print(f"same {path} {json.dumps(body)[:100]}")
    print(f"{n_diff} different")
    sys.exit(n_diff != 0)


main()
