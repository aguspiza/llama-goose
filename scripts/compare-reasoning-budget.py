#!/usr/bin/env python3
"""Compare the reasoning budget (common/reasoning-budget.cpp) of llama.cpp's
llama-server and of the Goose server: the same requests to both, with a
reasoning model (Qwen3), the responses compared less what changes from run
to run. Both run the same model (scripts/compare-server.sh's ports):
    scripts/compare-reasoning-budget.py [ref_port] [goose_port]
With "cli" after the ports, the cases for servers started with
--reasoning-budget 12 --reasoning-budget-message " Stop.":
    scripts/compare-reasoning-budget.py 18431 18432 cli"""
import json
import sys
import urllib.request

REF = int(sys.argv[1]) if len(sys.argv) > 1 else 18431
GOOSE = int(sys.argv[2]) if len(sys.argv) > 2 else 18432
CLI = len(sys.argv) > 3 and sys.argv[3] == "cli"
VOLATILE = {"created", "created_at", "completed_at", "id", "timings", "system_fingerprint", "build_info", "cached_tokens", "tokens_cached", "tool_calls_id"}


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
    out = []
    for line in text.split("\n"):
        if line.startswith("data: ") and line != "data: [DONE]":
            out.append(clean(json.loads(line[6:])))
        elif line.startswith("event: "):
            out.append(line)
    return out


TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "The weather in a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]


def cases():
    chat = "/v1/chat/completions"
    hi = [{"role": "user", "content": "Say hello in three languages."}]
    base = {"messages": hi, "max_tokens": 120, "temperature": 0}
    if CLI:
        # the command line's budget and message, and a request's in their place
        yield chat, base
        yield chat, {**base, "stream": True}
        yield chat, {**base, "thinking_budget_tokens": -1}
        yield chat, {**base, "reasoning_budget_tokens": 4, "reasoning_budget_message": " Enough."}
        yield chat, {**base, "reasoning_budget_tokens": 30}
        return
    for n in (0, 1, 5, 30):
        yield chat, {**base, "thinking_budget_tokens": n}
    yield chat, {**base, "reasoning_budget_tokens": 8, "stream": True}
    yield chat, {**base, "reasoning_budget_tokens": 10, "reasoning_budget_message": " Time is up, answering now."}
    yield chat, {**base, "reasoning_budget_tokens": 6, "thinking_budget_tokens": 50}
    yield chat, {**base, "reasoning_budget_tokens": "abc", "thinking_budget_tokens": 7}
    yield chat, {**base, "reasoning_budget_tokens": True}
    yield chat, {**base, "reasoning_budget_tokens": -5}
    yield chat, {**base, "reasoning_budget_tokens": 12, "reasoning_budget_start_tag": 5}
    yield chat, {**base, "reasoning_budget_tokens": 9, "reasoning_control": True}
    yield chat, {**base, "reasoning_budget_tokens": 9, "chat_template_kwargs": {"enable_thinking": False}}
    # tools: the lazy grammar waits out the reasoning, with and without a budget
    weather = [{"role": "user", "content": "What is the weather in Paris? Use the tool."}]
    yield chat, {"messages": weather, "tools": TOOLS, "max_tokens": 300, "temperature": 0}
    yield chat, {"messages": weather, "tools": TOOLS, "max_tokens": 300, "temperature": 0, "thinking_budget_tokens": 20}
    yield chat, {"messages": weather, "tools": TOOLS, "max_tokens": 300, "temperature": 0, "thinking_budget_tokens": 20, "stream": True}
    think_tool = [{"role": "user", "content": "Explain how you would write <tool_call> tags, then call get_weather for Rome."}]
    yield chat, {"messages": think_tool, "tools": TOOLS, "max_tokens": 400, "temperature": 0}
    # the Anthropic and Responses APIs
    yield "/v1/messages", {"messages": hi, "max_tokens": 120, "temperature": 0, "thinking": {"type": "enabled", "budget_tokens": 16}}
    yield "/v1/messages", {"messages": hi, "max_tokens": 120, "temperature": 0, "thinking": {"type": "enabled", "budget_tokens": 16},
                           "stream": True}
    yield "/v1/responses", {"input": "Say hello in three languages.", "max_output_tokens": 120, "temperature": 0,
                            "extra_params": {"thinking_budget_tokens": 8}}
    # /completion with the tags given by the request
    prompt = "<|im_start|>user\nSay hello in three languages.<|im_end|>\n<|im_start|>assistant\n"
    comp = {"prompt": prompt, "n_predict": 80, "temperature": 0}
    yield "/completion", {**comp, "reasoning_budget_tokens": 8, "reasoning_budget_start_tag": "<think>",
                          "reasoning_budget_end_tags": ["</think>"], "reasoning_budget_message": " Done."}
    yield "/completion", {**comp, "reasoning_budget_tokens": 8, "reasoning_budget_start_tag": "<think>",
                          "reasoning_budget_end_tag": "</think>"}
    yield "/completion", {**comp, "reasoning_budget_tokens": 0, "reasoning_budget_start_tag": "<think>",
                          "reasoning_budget_end_tags": ["</think>", "\n</think>"], "reasoning_budget_message": ""}
    yield "/completion", {**comp, "reasoning_budget_tokens": 8, "reasoning_budget_end_tags": [3]}


def main():
    n_diff = 0
    for path, body in cases():
        stream = body.get("stream", False)
        a, b = ((s, parse(t, stream and s == 200)) for s, t in (call(p, path, body) for p in (REF, GOOSE)))
        if a != b:
            n_diff += 1
            print(f"DIFF {path} {json.dumps(body)[:160]}")
            print(f"  llama-server: {json.dumps(a)[:1500]}")
            print(f"  port:         {json.dumps(b)[:1500]}")
        else:
            print(f"same {path} {json.dumps(body)[:120]}")
    print(f"{n_diff} different")
    sys.exit(n_diff != 0)


main()
