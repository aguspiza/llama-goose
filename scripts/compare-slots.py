#!/usr/bin/env python3
"""Send the same slot actions to llama.cpp's llama-server and to the Goose
server and compare: the responses (less their timings), the slot files byte
for byte, how much of a restored slot a later request reuses, the errors,
and each server restoring the other's file. Both run the same model with
one slot and their own --slot-save-path:
    llama-server -m model.gguf -np 1 --port 18431 --cache-ram 0 --slot-save-path ref/
    tools/server.exe -m model.gguf -np 1 --port 18432 --slot-save-path goose/
    scripts/compare-slots.py ref_port goose_port ref_dir goose_dir"""
import json
import os
import shutil
import sys
import urllib.error
import urllib.request

REF, GOOSE = int(sys.argv[1]), int(sys.argv[2])
REF_DIR, GOOSE_DIR = sys.argv[3], sys.argv[4]

SYSTEM = "You are a careful assistant.\n" + "\n".join(
    f"Rule {i}: when a task mentions item {i}, check its owner, its date and its state." for i in range(1, 61))


def call(port, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def chat(port, question):
    status, r = call(port, "/v1/chat/completions", {
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}],
        "max_tokens": 8, "temperature": 0})
    t = r.pop("timings", {})
    for k in ("created", "id", "system_fingerprint", "build_info"):
        r.pop(k, None)
    return status, r, (t.get("prompt_n"), t.get("cache_n"))


def clean(r):
    r = dict(r)
    r.pop("timings", None)
    return r


fails = 0


def same(what, a, b):
    global fails
    if a == b:
        print(f"same: {what}")
    else:
        fails += 1
        print(f"DIFF: {what}\n  llama.cpp: {a}\n  goose:     {b}")


def same_files(what, name):
    a = open(os.path.join(REF_DIR, name), "rb").read()
    b = open(os.path.join(GOOSE_DIR, name), "rb").read()
    if a == b:
        same(what, len(a), len(b))
        return
    # the sizes and where they part, not the bytes
    at = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), min(len(a), len(b)))
    same(what, f"{len(a)} bytes", f"{len(b)} bytes, apart from byte {at}")


def both(what, path, body=None):
    a = call(REF, path, body)
    b = call(GOOSE, path, body)
    same(what, (a[0], clean(a[1])), (b[0], clean(b[1])))


def both_chat(what, question):
    a = chat(REF, question)
    b = chat(GOOSE, question)
    same(what, a, b)


both_chat("a first chat", "What is the state of item 7?")
both("save", "/slots/0?action=save", {"filename": "s1.bin"})
same_files("the saved files", "s1.bin")
both("erase", "/slots/0?action=erase")
both("restore", "/slots/0?action=restore", {"filename": "s1.bin"})
both_chat("a chat after the restore (its prompt_n and cache_n too)", "Who owns item 42?")
both("save again", "/slots/0?action=save", {"filename": "s2.bin"})
same_files("the files saved again", "s2.bin")
both("a filename that climbs out", "/slots/0?action=save", {"filename": "../x.bin"})
both("no filename", "/slots/0?action=save", {})
both("another action", "/slots/0?action=dump", {"filename": "s1.bin"})
both("a slot that is not there", "/slots/7?action=erase")
both("a slot id that is no number", "/slots/x?action=erase")
both("a file that is not there", "/slots/0?action=restore", {"filename": "none.bin"})
# each from the other's file
shutil.copy(os.path.join(REF_DIR, "s1.bin"), os.path.join(GOOSE_DIR, "cross.bin"))
shutil.copy(os.path.join(GOOSE_DIR, "s1.bin"), os.path.join(REF_DIR, "cross.bin"))
both("restore the other's file", "/slots/0?action=restore", {"filename": "cross.bin"})
both_chat("a chat after it", "What is the date of item 99?")
print("all the same" if fails == 0 else f"{fails} different")
sys.exit(1 if fails else 0)
