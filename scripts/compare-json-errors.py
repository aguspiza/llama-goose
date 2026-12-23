#!/usr/bin/env python3
"""Compare the errors of llama.cpp's llama-server and of the Goose server for
request bodies that are not JSON (nlohmann's parse errors: the message, the
line and column, what was read last): the same bytes to both, the responses
compared. Both run the same model (scripts/compare-server.sh's ports):
    scripts/compare-json-errors.py [ref_port] [goose_port]"""
import http.client
import sys

REF = int(sys.argv[1]) if len(sys.argv) > 1 else 18431
GOOSE = int(sys.argv[2]) if len(sys.argv) > 2 else 18432

BODIES = [
    b"{bad", b"", b"   ", b"\n\n", b"{", b"[", b"[1,2", b'{"content":}', b'{"content" 1}', b'{"content":1,}',
    b"[1,]", b"tru", b"nul", b"fals", b"01", b"1.", b"1.e5", b"1e", b"1e+", b"-", b"-a", b"--1",
    b'"abc', b'"\\x"', b'"\\u12"', b'"\\u12g4"', b'"\\uD800"', b'"\\uDC00"', b'"\\uD800\\u0041"', b'"\\uD800x"',
    b'"a\nb"', b'"a\tb"', b'"a\x01b"', b'"a\x1fb"', b'"\xff"', b'"\xc3\x28"', b'"\xe0\x80\x80"', b'"\xed\xa0\x80"',
    b'"\xf0\x80\x80\x80"', b'"\xf4\x90\x80\x80"', b'"\xc3', b"\xef\xbb\xbf{}", b"\xef\xbb{}", b"\xef{}",
    b"{} x", b"{}{}", b'{"content":"hi"} ,', b"1e999", b'{"content":[1e999]}', b"1" + b"0" * 400,
    b'{"content":"a\x00b"}', b"\x00", b"{\n  \"content\": \"hi\",\n  bad\n}", b"{\r\n\"a\":\t@}", b"[[[[[",
    b'{"content":"hi"', b'{"a":{"b":[1,2,{"c":}]}}', b"[1 2]", b'{"a":1 "b":2}', b"'single'", b"NaN",
    b"Infinity", b"+1", b".5", b"0x10", b"[true,false,null,nulL]", b'{"content":"\xe2\x82\xac"} trailing',
]


def call(port, body):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    conn.request("POST", "/tokenize", body=body, headers={"Content-Type": "application/json"})
    r = conn.getresponse()
    return r.status, r.read().decode("utf-8", "replace")


def main():
    n_diff = 0
    for body in BODIES:
        a, b = call(REF, body), call(GOOSE, body)
        same = a == b
        n_diff += not same
        print(f"{'same' if same else 'DIFF'} {body[:50]!r}")
        if not same:
            print(f"  llama-server: {a}")
            print(f"  port:         {b}")
    print(f"{n_diff} different")
    sys.exit(n_diff != 0)


main()
