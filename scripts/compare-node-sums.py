#!/usr/bin/env python3
"""Compares llama.cpp's tensors with the port's, node by node, to find the
first one whose values differ.

    llama-eval-callback -m model.gguf -p "..." [args] > ref.log 2>&1
    LLAMA_GOOSE_TRACE_NODES=1 tools/completion.exe -m model.gguf -p "..." -n 1 [args] 2> port.log
    scripts/compare-node-sums.py ref.log port.log [--show N]

llama-eval-callback (examples/eval-callback, built by the Vulkan workflow)
prints each node's name, op, shape and sum while it evaluates the prompt;
LLAMA_GOOSE_TRACE_NODES makes the port's scheduler print the op, shape and
sum of each node it runs (llama/shim.c), so it needs a scheduler: a GPU in
the registry, with any -ngl. Both run the nodes one at a time, with no
fusion. The port goes on to the tokens it generates, llama-eval-callback
stops after the prompt: the comparison stops where the shorter log ends.
Quantized tensors have no sum on either side.
"""
import argparse
import re


def ref_nodes(path):
    """(name, op, shape, sum) of each node llama-eval-callback summed."""
    head = re.compile(r"common_debug_cb_eval:\s+(.+?) = \((\w+)\)\s+(\w+)\(.*\) = \{([^}]*)\}\s*$")
    nodes, cur = [], None
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = head.match(line)
            if m:
                cur = (m.group(1), m.group(3), m.group(4).replace(" ", ""))
                continue
            m = re.match(r"\s+sum = (\S+)", line)
            if m and cur:
                nodes.append(cur + (m.group(1),))
                cur = None
    return nodes


def port_nodes(path):
    """(op, shape, sum) of each TRACE line of the port's stderr."""
    nodes = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            p = line.split()
            if len(p) == 6 and p[0] == "TRACE" and p[3] == "sum":
                nodes.append((p[1], p[2], p[5]))
    return nodes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ref", help="llama-eval-callback's log")
    ap.add_argument("port", help="the port's stderr with LLAMA_GOOSE_TRACE_NODES=1")
    ap.add_argument("--show", type=int, default=12, help="the differing nodes to print (default 12)")
    a = ap.parse_args()
    ref, port = ref_nodes(a.ref), port_nodes(a.port)
    n = min(len(ref), len(port))
    print(f"{len(ref)} nodes in llama.cpp's log, {len(port)} in the port's; comparing {n}")
    shown = 0
    for i in range(n):
        (name, op, shape, s), g = ref[i], port[i]
        if (op, shape, s) != g:
            if shown == 0 and (op, shape) != g[:2]:
                print("the graphs differ here (op or shape); compare GGML_SCHED_DEBUG=2 first")
            print(f"#{i} {name}: llama.cpp {op} {shape} sum {s} | port {g[0]} {g[1]} sum {g[2]}")
            shown += 1
            if shown >= a.show:
                break
    if shown == 0:
        print("the same")
    return 1 if shown else 0


if __name__ == "__main__":
    raise SystemExit(main())
