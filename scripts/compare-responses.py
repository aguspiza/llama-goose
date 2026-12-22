#!/usr/bin/env python3
"""Compare the OpenAI Responses API (/v1/responses, /v1/responses/input_tokens,
/v1/chat/completions/input_tokens) of llama.cpp's llama-server and of the
Goose server: the same requests to both, the responses and the stream's
events compared, members in their order, less what changes from run to run
(times, timings); the random ids are numbered in the order they first appear,
so the same id must be where it was. Both run the same model
(scripts/compare-server.sh's ports):
    scripts/compare-responses.py [ref_port] [goose_port]"""
import json
import re
import sys
import urllib.request

REF = int(sys.argv[1]) if len(sys.argv) > 1 else 18431
GOOSE = int(sys.argv[2]) if len(sys.argv) > 2 else 18432
VOLATILE = {"created", "created_at", "completed_at", "timings", "system_fingerprint", "build_info", "cached_tokens"}
RANDOM_ID = re.compile(r"^(resp|rs|msg|fc|call|fc_call)_([A-Za-z0-9]+)$")


def call(port, path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")


class Obj(list):
    """An object's members as they came, [key, value] pairs."""


def clean(v, ids):
    """Objects as {"members": [[key, value]...]} (their order counts), the
    volatile members left out, each random id as its prefix and its number."""
    if isinstance(v, Obj):
        return {"members": [[k, clean(x, ids)] for k, x in v if k not in VOLATILE]}
    if isinstance(v, list):
        return [clean(x, ids) for x in v]
    if isinstance(v, str):
        m = RANDOM_ID.match(v)
        if m and len(m.group(2)) >= 8:
            return f"{m.group(1)}_#{ids.setdefault(m.group(2), len(ids))}"
    return v


def loads(text, ids):
    return clean(json.loads(text, object_pairs_hook=Obj), ids)


def parse(text, stream):
    ids = {}
    if not stream:
        try:
            return loads(text, ids)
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
                ev["data"] = loads(line[6:], ids)
        events.append(ev)
    return events


TOOLS = [{"type": "function", "name": "get_weather", "description": "The weather in a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}]


def cases():
    base = {"max_output_tokens": 300, "temperature": 0}
    hi = "Say hello in three languages."
    yield "/v1/responses", {**base, "input": hi}
    yield "/v1/responses", {**base, "input": hi, "stream": True}
    yield "/responses", {**base, "input": hi, "instructions": "You are terse."}
    # cut by max_output_tokens: incomplete, in the reasoning or in the text
    yield "/v1/responses", {**base, "input": hi, "max_output_tokens": 20}
    yield "/v1/responses", {**base, "input": hi, "max_output_tokens": 20, "stream": True}
    yield "/v1/responses", {**base, "input": hi, "max_output_tokens": 300, "extra_params": {"chat_template_kwargs": {"enable_thinking": False}},
                            "stream": True}
    yield "/v1/responses", {**base, "max_output_tokens": 8, "input": hi, "extra_params": {"chat_template_kwargs": {"enable_thinking": False}}}
    yield "/v1/responses", {**base, "input": [
        {"role": "developer", "content": "Answer with one word."},
        {"role": "user", "content": [{"type": "input_text", "text": "Count to five."}]},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "1, 2, 3"}]},
        {"role": "user", "content": "Go on."}]}
    yield "/v1/responses", {**base, "input": hi, "stop": ["llo"], "stream": True}
    weather = [{"role": "user", "content": "What is the weather in Paris? Use the tool."}]
    yield "/v1/responses", {**base, "input": weather, "tools": TOOLS}
    yield "/v1/responses", {**base, "input": weather, "tools": TOOLS, "stream": True}
    yield "/v1/responses", {**base, "input": weather, "tools": TOOLS + [{"type": "web_search"}], "tool_choice": "required"}
    turn = weather + [
        {"type": "reasoning", "summary": [], "content": [{"type": "reasoning_text", "text": "I should call the tool."}]},
        {"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": "{\"city\":\"Paris\"}"},
        {"type": "function_call_output", "call_id": "call_1", "output": "Sunny, 21 C"}]
    yield "/v1/responses", {**base, "input": turn, "tools": TOOLS}
    turn2 = weather + [
        {"type": "message", "role": "assistant", "content": "Let me look."},
        {"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": "{\"city\":\"Paris\"}"},
        {"type": "function_call_output", "call_id": "call_1", "output": [{"type": "input_text", "text": "Sunny, 21 C"}]}]
    yield "/v1/responses", {**base, "input": turn2, "tools": TOOLS, "stream": True}
    yield "/v1/responses", {**base, "input": "Give a JSON object with a key name.", "text": {"format": {"type": "json_object"}}}
    yield "/v1/responses", {**base, "input": "A city.", "text": {"format": {"type": "json_schema", "name": "city", "schema": {
        "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}}
    yield "/v1/responses", {**base, "input": hi, "reasoning": {"effort": "low"}, "extra_params": {"seed": 5, "temperature": 0.9}}
    yield "/v1/responses", {**base, "input": hi, "timings_per_token": True, "stream": True, "max_output_tokens": 6}
    # cut by the indentation and by the time limit
    no_think = {"chat_template_kwargs": {"enable_thinking": False}}
    yield "/v1/responses", {**base, "input": "Write a Python function that adds two numbers.", "extra_params": {**no_think, "n_indent": 2}}
    yield "/v1/responses", {**base, "input": "List three colors, one per line.", "extra_params": {**no_think, "t_max_predict_ms": 1},
                            "stream": True}
    # errors
    yield "/v1/responses", {**base}
    yield "/v1/responses", {**base, "input": hi, "previous_response_id": "resp_1"}
    yield "/v1/responses", {**base, "input": 5}
    yield "/v1/responses", {**base, "input": [{"foo": 1}]}
    yield "/v1/responses", {**base, "input": [{"role": "user", "content": [{"type": "input_file", "file_id": "f"}]}]}
    yield "/v1/responses", {**base, "input": [{"role": "user", "content": [{"type": "input_text"}]}]}
    yield "/v1/responses", {**base, "input": [{"type": "reasoning", "summary": [], "content": []}]}
    yield "/v1/responses", {**base, "input": hi, "tools": {}}
    yield "/v1/responses", {**base, "input": hi, "text": "x"}
    yield "/v1/responses", {**base, "input": hi, "text": {"format": {"type": "yaml"}}}
    # token counts
    yield "/v1/responses/input_tokens", {"input": hi}
    yield "/responses/input_tokens", {"input": weather, "instructions": "You are terse.", "tools": TOOLS}
    yield "/v1/chat/completions/input_tokens", {"messages": [{"role": "user", "content": hi}]}


def main():
    n_diff = 0
    for path, body in cases():
        stream = body.get("stream", False)
        a, b = ((s, parse(t, stream and s == 200)) for s, t in (call(p, path, body) for p in (REF, GOOSE)))
        if a != b:
            n_diff += 1
            print(f"DIFF {path} {json.dumps(body)[:140]}")
            print(f"  llama-server: {json.dumps(a)[:1500]}")
            print(f"  port:         {json.dumps(b)[:1500]}")
        else:
            print(f"same {path} {json.dumps(body)[:100]}")
    print(f"{n_diff} different")
    sys.exit(n_diff != 0)


main()
