#!/usr/bin/env python3
"""Compare /rerank of llama.cpp's llama-server and of the Goose server: the
same requests to both, the responses compared, members in their order. Both
run the same reranker with --rerank (scripts/compare-server.sh's ports):
    scripts/compare-rerank.py [ref_port] [goose_port]"""
import json
import sys
import urllib.request

REF = int(sys.argv[1]) if len(sys.argv) > 1 else 18431
GOOSE = int(sys.argv[2]) if len(sys.argv) > 2 else 18432


class Obj(list):
    pass


def call(port, path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            status, text = r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        status, text = e.code, e.read().decode("utf-8", "replace")
    try:
        return status, json.loads(text, object_pairs_hook=Obj)
    except ValueError:
        return status, text


def cases():
    q = "What is the capital of France?"
    docs = ["Paris is the capital of France.", "Bananas are yellow.", "France is a country in Europe.",
            "The Eiffel Tower is in Paris.", "Berlin is the capital of Germany.", "Cats sleep a lot."]
    yield "/rerank", {"query": q, "documents": docs[:3]}
    yield "/v1/rerank", {"query": q, "documents": docs}
    yield "/reranking", {"query": q, "documents": docs, "top_n": 2}
    yield "/v1/reranking", {"query": q, "documents": docs, "top_n": 0, "model": "my-reranker"}
    yield "/rerank", {"query": q, "texts": docs[:4]}
    yield "/rerank", {"query": q, "texts": docs[:4], "return_text": True, "top_n": 3}
    yield "/rerank", {"query": {"text": [q, " Answer briefly."]}, "documents": [{"text": d} for d in docs[:3]]}
    yield "/rerank", {"query": q, "documents": [docs[0]] * 9}
    # errors
    yield "/rerank", {"documents": docs}
    yield "/rerank", {"query": q}
    yield "/rerank", {"query": q, "documents": []}
    yield "/rerank", {"query": q, "documents": "x"}
    yield "/rerank", {"query": q, "documents": docs, "top_n": -1}
    yield "/rerank", {"query": 5, "documents": docs}
    yield "/rerank", {"query": q, "documents": [{"text": 5}]}
    yield "/rerank", {"query": q, "documents": [{"text": ["a", 1]}]}
    yield "/rerank", {"query": q, "documents": [{"text": "a", "video": "v.mp4"}]}
    yield "/rerank", {"query": q, "documents": [{"text": "a", "image": "data:image/png;base64,AAAA"}]}
    yield "/rerank", {"query": q, "documents": [{"text": "a", "image": 5}]}
    yield "/v1/embeddings", {"input": q}


def main():
    n_diff = 0
    for path, body in cases():
        a, b = (call(p, path, body) for p in (REF, GOOSE))
        same = a == b
        n_diff += not same
        print(f"{'same' if same else 'DIFF'} {path} {json.dumps(body)[:100]}")
        if not same:
            print(f"  llama-server: {json.dumps(a)[:600]}")
            print(f"  port:         {json.dumps(b)[:600]}")
    print(f"{n_diff} different")
    sys.exit(n_diff != 0)


main()
