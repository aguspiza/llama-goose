#!/usr/bin/env python3
"""Compare the embeddings of llama.cpp's llama-server and of the Goose server
(/embedding, /embeddings, /v1/embeddings): the same requests to both, the
responses compared, members in their order. Both run the same model with
--embeddings and a --pooling (scripts/compare-server.sh's ports); a
completion before and after checks that generation goes on as before.
With an image (both servers given --mmproj, and LLAMA_MEDIA_MARKER=<__media__>
in their environment), inputs of OAI content parts with it too:
    scripts/compare-embeddings.py [ref_port] [goose_port] [image]"""
import base64
import json
import sys
import urllib.request

REF = int(sys.argv[1]) if len(sys.argv) > 1 else 18431
GOOSE = int(sys.argv[2]) if len(sys.argv) > 2 else 18432
IMAGE = sys.argv[3] if len(sys.argv) > 3 else None
VOLATILE = {"timings", "id_slot", "tokens_cached", "system_fingerprint", "created", "id"}


class Obj(list):
    pass


def clean(v):
    if isinstance(v, Obj):
        return [[k, clean(x)] for k, x in v if k not in VOLATILE]
    if isinstance(v, list):
        return [clean(x) for x in v]
    return v


def call(port, path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            status, text = r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        status, text = e.code, e.read().decode("utf-8", "replace")
    try:
        return status, clean(json.loads(text, object_pairs_hook=Obj))
    except ValueError:
        return status, text


def cases():
    hi = "The quick brown fox jumps over the lazy dog."
    done = {"prompt": "The sky is", "n_predict": 8, "temperature": 0}
    yield "/completion", done
    yield "/embedding", {"content": hi}
    yield "/embeddings", {"input": hi}
    yield "/v1/embeddings", {"input": hi}
    yield "/v1/embeddings", {"input": [hi], "model": "my-model"}
    yield "/v1/embeddings", {"input": [9707, 1879, 11]}
    yield "/v1/embeddings", {"input": hi, "encoding_format": "base64"}
    yield "/v1/embeddings", {"input": hi, "encoding_format": "float"}
    yield "/v1/embeddings", {"content": hi}
    for norm in (-1, 0, 1, 3):
        yield "/embedding", {"content": hi, "embd_normalize": norm}
    yield "/completion", done
    yield "/embedding", {"content": "Short."}
    # several inputs: a task each, in one batch, more than the slots waiting for one
    three = [hi, "A second, longer sentence about the weather today.", "Third."]
    yield "/v1/embeddings", {"input": three}
    yield "/embedding", {"content": three}
    yield "/v1/embeddings", {"input": three + ["Four.", "Five is here.", "And six"]}
    yield "/v1/embeddings", {"input": [[9707, 1879], [785, 3974, 13876]]}
    yield "/v1/embeddings", {"input": three, "encoding_format": "base64"}
    yield "/completion", done
    # OAI content parts, text only
    yield "/v1/embeddings", {"input": {"content": [{"type": "text", "text": hi}]}}
    yield "/v1/embeddings", {"input": [{"content": [{"type": "text", "text": "One. "}, {"type": "text", "text": "Two."}]}, hi]}
    yield "/v1/embeddings", {"input": {"content": [{"type": "text", "text": 5}, {"type": "text", "text": hi}]}}


# after the others: an input that fails a task's checks is launched by llama-server (its slot taken)
# and refused first by the port, and the slots differ after it
def error_cases():
    hi = "The quick brown fox jumps over the lazy dog."
    yield "/v1/embeddings", {}
    yield "/v1/embeddings", {"input": hi, "encoding_format": "yaml"}
    yield "/v1/embeddings", {"input": hi, "encoding_format": 5}
    yield "/v1/embeddings", {"input": []}
    yield "/v1/embeddings", {"input": ""}
    yield "/v1/embeddings", {"input": hi, "embd_normalize": "x"}
    yield "/v1/embeddings", {"input": hi * 200}
    yield "/v1/embeddings", {"input": [hi, ""]}
    yield "/v1/embeddings", {"input": [hi, hi * 200]}
    yield "/v1/embeddings", {"input": {"content": hi}}
    yield "/v1/embeddings", {"input": {"content": [{"type": "x"}]}}
    yield "/v1/embeddings", {"input": {"content": [{"type": "input_audio", "input_audio": {"data": "AAAA"}}]}}
    yield "/v1/embeddings", {"input": {"content": [{"type": "media_marker", "text": "<__media__>"}]}}
    yield "/v1/embeddings", {"input": {"content": [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAAA"}}]}}


def media_parts(path):
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}}, \
        {"type": "text", "text": "A picture of something."}


def media_cases(path):
    image, text = media_parts(path)
    yield "/v1/embeddings", {"input": {"content": [image, text]}}
    yield "/v1/embeddings", {"input": {"content": [text, image]}}
    yield "/embedding", {"content": [{"content": [image]}]}
    yield "/v1/embeddings", {"input": [{"content": [image, text]}, "Only text.", {"content": [text, image, text]}]}
    yield "/v1/embeddings", {"input": [{"content": [image]}, {"content": [image]}, {"content": [image]},
                                       {"content": [image]}, {"content": [image]}]}
    yield "/completion", {"prompt": "The sky is", "n_predict": 8, "temperature": 0}


def media_error_cases(path):
    image, text = media_parts(path)
    yield "/v1/embeddings", {"input": {"content": [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAAA"}}]}}
    yield "/v1/embeddings", {"input": {"content": [{"type": "image_url", "image_url": {"url": ""}}]}}
    yield "/v1/embeddings", {"input": {"content": [{"type": "image_url", "image_url": {"url": "file://x.jpg"}}]}}
    # not video: llama-server built with a video decoder reads it, the port reads none
    # two images in an input: past a ubatch with gemma-3's 256 tokens each, an error there
    yield "/v1/embeddings", {"input": {"content": [image, image, text]}}


def main():
    n_diff = 0
    # the inputs that fail last (error_cases); an image's embedding depends on its slot, in
    # llama-server too, so the images come first
    media, media_errors = (list(media_cases(IMAGE)), list(media_error_cases(IMAGE))) if IMAGE else ([], [])
    for path, body in media + list(cases()) + list(error_cases()) + media_errors:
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
