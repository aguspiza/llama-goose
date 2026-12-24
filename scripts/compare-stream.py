#!/usr/bin/env python3
"""Compare llama.cpp's llama-server and the Goose server's resumable
streams (X-Conversation-Id, GET and DELETE /v1/stream, POST
/v1/streams/lookup): streams replayed whole and from an offset, followed
while they are made, a client that leaves mid-stream and the generation
that goes on, a stop, the errors. Both run the same model with the same
arguments (scripts/compare-server.sh's ports):
    scripts/compare-stream.py [ref_port] [goose_port]
The events are compared with their times, ids and build left out; the
replays and byte counts are checked against each server's own stream,
since the build's name differs in length."""
import http.client
import json
import socket
import sys
import threading
import time

REF = int(sys.argv[1]) if len(sys.argv) > 1 else 18431
GOOSE = int(sys.argv[2]) if len(sys.argv) > 2 else 18432
# total_bytes: checked against each server's own stream, whose times and build differ in length
VOLATILE = {"created", "system_fingerprint", "timings", "started_at", "completed_at", "total_bytes"}


def request(port, method, path, body=None, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    data = body if isinstance(body, (bytes, type(None))) else json.dumps(body).encode()
    c.request(method, path, data, {"Content-Type": "application/json", **(headers or {})})
    r = c.getresponse()
    out = r.status, r.getheader("Content-Type"), r.read()
    c.close()
    return out


def chat(text, n, stream=True):
    return {"messages": [{"role": "user", "content": text}], "max_tokens": n, "temperature": 0, "stream": stream}


def strip(v):
    if isinstance(v, dict):
        return {k: strip(x) for k, x in v.items() if k not in VOLATILE and not (k == "id" and isinstance(x, str))}
    if isinstance(v, list):
        return [strip(x) for x in v]
    return v


def events(raw):
    """The events of an SSE body, their JSON stripped."""
    out = []
    for line in raw.decode("utf-8", "replace").split("\n"):
        if line.startswith("data: "):
            d = line[6:]
            try:
                out.append(strip(json.loads(d)))
            except ValueError:
                out.append(d)
    return out


def body_of(raw):
    try:
        return strip(json.loads(raw))
    except ValueError:
        return raw.decode("utf-8", "replace")


def partial(port, path, body, headers, n_bytes):
    """A request whose client reads n_bytes of the response and leaves."""
    s = socket.create_connection(("127.0.0.1", port))
    data = json.dumps(body).encode()
    head = "".join(f"{k}: {v}\r\n" for k, v in headers.items())
    s.sendall(f"POST {path} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n{head}"
              f"Content-Length: {len(data)}\r\n\r\n".encode() + data)
    got = b""
    while len(got) < n_bytes:
        b = s.recv(4096)
        if not b:
            break
        got += b
    s.close()


def wait_done(port, conv):
    for _ in range(600):
        st, _, b = request(port, "POST", "/v1/streams/lookup", {"conversation_ids": [conv]})
        v = json.loads(b)
        if v and v[0]["is_done"]:
            return
        time.sleep(0.1)


n_diff = 0


def check(label, a, z):
    global n_diff
    same = a == z
    n_diff += not same
    print(f"{'same' if same else 'DIFF'} {label}")
    if not same:
        print(f"  llama-server: {json.dumps(a)[:400]}\n  port:         {json.dumps(z)[:400]}")


def both(f):
    return f(REF), f(GOOSE)


def main():
    conv = {"X-Conversation-Id": "conv-1"}
    check("lookup, none", *both(lambda p: body_of(request(p, "POST", "/v1/streams/lookup", {"conversation_ids": ["conv-1"]})[2])))
    orig = {}

    def streamed(p):
        st, ct, b = request(p, "POST", "/v1/chat/completions", chat("Name three colours.", 24), conv)
        orig[p] = b
        return st, ct, events(b)
    check("a stream with a conversation id", *both(streamed))

    def lookup(p, ids):
        st, ct, b = request(p, "POST", "/v1/streams/lookup", {"conversation_ids": ids})
        v = json.loads(b)
        sizes_ok = all(e["total_bytes"] == len(orig.get(p, b"")) for e in v if e["conversation_id"] == "conv-1")
        return st, ct, strip(v), sizes_ok
    check("lookup, its total_bytes its stream's length", *both(lambda p: lookup(p, ["conv-1", "other", ""])))

    def replay(p, q):
        st, ct, b = request(p, "GET", f"/v1/stream?{q}")
        return st, ct, b
    for q, cut in [("conv_id=conv-1", 0), ("conv_id=conv-1&from=0", 0), ("conv_id=conv%2D1&from=0", 0)]:
        def r(p):
            st, ct, b = replay(p, q)
            return st, ct, events(b), b == orig[p][cut:]
        check(f"GET /v1/stream?{q}: the stream again", *both(r))

    def from_third(p):
        at = [i for i in range(len(orig[p])) if orig[p].startswith(b"data: ", i)][3]
        st, ct, b = replay(p, f"conv_id=conv-1&from={at}")
        return st, ct, events(b), b == orig[p][at:]
    check("GET /v1/stream from the fourth event", *both(from_third))
    check("GET /v1/stream past its end", *both(lambda p: replay(p, "conv_id=conv-1&from=99999999")))
    for q in ["conv_id=conv-1&from=x", "conv_id=conv-1&from=99999999999999999999999", "from=0", "conv_id=nothere",
              "conv_id=", "conv_id=conv-1&from=-5"]:
        check(f"GET /v1/stream?{q}", *both(lambda p: (lambda r: (r[0], r[1], body_of(r[2])))(replay(p, q))))

    # a client that leaves: the generation goes on into its session
    def left(p):
        partial(p, "/v1/chat/completions", chat("Count from one to twenty in words.", 48), {"X-Conversation-Id": "conv-2"}, 300)
        wait_done(p, "conv-2")
        st, ct, b = replay(p, "conv_id=conv-2")
        return st, ct, events(b)
    check("a client gone mid-stream: the whole stream in its session", *both(left))

    # a reader following a stream while it is made
    def follow(p):
        out = {}

        def produce():
            out["p"] = request(p, "POST", "/v1/chat/completions", chat("Write a short poem about the sea.", 48), {"X-Conversation-Id": "conv-3"})[2]
        t = threading.Thread(target=produce)
        t.start()
        for _ in range(200):
            v = json.loads(request(p, "POST", "/v1/streams/lookup", {"conversation_ids": ["conv-3"]})[2])
            if v:
                break
            time.sleep(0.02)
        st, ct, b = replay(p, "conv_id=conv-3&from=0")
        t.join()
        return st, ct, events(b), b == out["p"]
    check("GET /v1/stream while the stream is made", *both(follow))

    # a stop: the generation cancelled, the session gone
    check("DELETE /v1/stream", *both(lambda p: request(p, "DELETE", "/v1/stream?conv_id=conv-2")))
    check("lookup after it", *both(lambda p: body_of(request(p, "POST", "/v1/streams/lookup", {"conversation_ids": ["conv-2"]})[2])))
    check("DELETE /v1/stream of none", *both(lambda p: request(p, "DELETE", "/v1/stream?conv_id=nothere")))
    check("DELETE /v1/stream without an id", *both(lambda p: (lambda r: (r[0], r[1], body_of(r[2])))(request(p, "DELETE", "/v1/stream"))))

    def stop(p):
        out = {}

        def produce():
            out["p"] = request(p, "POST", "/v1/chat/completions", chat("Tell a long story.", 400), {"X-Conversation-Id": "conv-4"})[2]
        t = threading.Thread(target=produce)
        t.start()
        for _ in range(400):
            v = json.loads(request(p, "POST", "/v1/streams/lookup", {"conversation_ids": ["conv-4"]})[2])
            if v and v[0]["total_bytes"] > 0:
                break
            time.sleep(0.02)
        d = request(p, "DELETE", "/v1/stream?conv_id=conv-4")
        t.join()
        ended = b"[DONE]" in out["p"]
        after = body_of(request(p, "POST", "/v1/streams/lookup", {"conversation_ids": ["conv-4"]})[2])
        return d, ended, after
    check("DELETE /v1/stream mid-stream: stopped, without [DONE]", *both(stop))
    check("a completion after it", *both(lambda p: body_of(request(p, "POST", "/completion", {"prompt": "Hello", "n_predict": 4, "temperature": 0})[2])))

    # not streamed: no session; a model in the id; a body that is not JSON
    check("not streamed, with an id", *both(lambda p: body_of(request(p, "POST", "/v1/chat/completions", chat("Hi", 4, False), {"X-Conversation-Id": "conv-5"})[2])))
    check("lookup of it", *both(lambda p: body_of(request(p, "POST", "/v1/streams/lookup", {"conversation_ids": ["conv-5"]})[2])))
    check("an id with a model", *both(lambda p: events(request(p, "POST", "/completion", {"prompt": "Hi", "n_predict": 4, "temperature": 0, "stream": True}, {"x-conversation-id": "conv-6::some/model"})[2])))
    check("lookup by its id", *both(lambda p: body_of(request(p, "POST", "/v1/streams/lookup", {"conversation_ids": ["conv-6", "conv-6::some"]})[2])))
    check("a new stream of an id replaces its session", *both(lambda p: (events(request(p, "POST", "/v1/chat/completions", chat("Name a fruit.", 8), conv)[2]),
                                                                         body_of(request(p, "POST", "/v1/streams/lookup", {"conversation_ids": ["conv-1"]})[2]))))
    for b in [b"x{", b"[1]", b'{"conversation_ids": "conv-1"}', b'{"conversation_ids": [1, null, "conv-1"]}']:
        check(f"lookup {b.decode()}", *both(lambda p: (lambda r: (r[0], r[1], body_of(r[2])))(request(p, "POST", "/v1/streams/lookup", b))))
    print(f"{n_diff} different")
    sys.exit(n_diff != 0)


main()
