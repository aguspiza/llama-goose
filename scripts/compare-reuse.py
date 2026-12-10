#!/usr/bin/env python3
"""Ten chats with six long system prompts, alternated, sent to llama.cpp's
llama-server and to the Goose server in turn: each reply and how many of
its prompt's tokens each evaluates and takes from the cache compared, so
that the slots each picks, the prompt cache in RAM (--cache-ram), the idle
slots it keeps and the checkpoints it restores must agree.
    scripts/compare-reuse.py [ref_port] [goose_port]"""
import json
import sys
import urllib.error
import urllib.request

ports = [int(p) for p in sys.argv[1:3]] if len(sys.argv) > 2 else [18431, 18432]


def system(k):
    return f"You are assistant number {k}.\n" + "\n".join(
        f"Rule {i}: when a task mentions item {i * k}, check its owner, its date and its state." for i in range(1, 41))


plan = [(1, "What is item 7?"), (2, "Who owns item 4?"), (3, "When is item 9 due?"), (1, "And item 8?"),
        (4, "Is item 2 ready?"), (5, "List item 5."), (2, "And item 6?"), (6, "Hello."), (3, "And item 1?"),
        (1, "And item 3?")]
fails = 0
for k, q in plan:
    row = []
    for port in ports:
        body = {"messages": [{"role": "system", "content": system(k)}, {"role": "user", "content": q}],
                "max_tokens": 6, "temperature": 0}
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                res = json.loads(r.read())
        except urllib.error.HTTPError as e:
            # an error (a prompt past a small context): its status and message compared
            row.append((e.code, json.loads(e.read()).get("error", {}).get("message"), None))
            continue
        t = res["timings"]
        row.append((res["choices"][0]["message"].get("content"), t["prompt_n"], t.get("cache_n")))
    ok = row[0] == row[1]
    fails += not ok
    print("same" if ok else "DIFF", k, q, row if not ok else row[0][1:])
print("all the same" if fails == 0 else f"{fails} different")
sys.exit(1 if fails else 0)
