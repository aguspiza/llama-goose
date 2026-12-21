#!/usr/bin/env bash
# Runs llama.cpp's llama-completion and tools/completion with the same
# arguments and the same stdin, and compares what they write to stdout.
#   [IN=turns.txt] scripts/compare-completion.sh args...
# LLAMA_CPP_BIN is the directory of llama.cpp's binaries (default
# ../llama.cpp/build/bin). Fix the seed (-s) for the outputs to agree.
# llama.cpp writes stdout in text mode on Windows, so its \r\n are read as \n.
# A program that fails is compared too: its stdout and its exit status.
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
bin=${LLAMA_CPP_BIN:-$root/../llama.cpp/build/bin}
in=${IN:-/dev/null}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

ref_rc=0
goose_rc=0
"$bin/llama-completion" "$@" < "$in" 2> "$tmp/ref.err" > "$tmp/ref.raw" || ref_rc=$?
tr -d '\r' < "$tmp/ref.raw" > "$tmp/ref.out"
"$root/tools/completion" "$@" < "$in" > "$tmp/goose.out" 2> "$tmp/goose.err" || goose_rc=$?
if [[ $ref_rc != "$goose_rc" ]]; then
    echo "exit status differs: $ref_rc and $goose_rc"
    tail -n 3 "$tmp/ref.err" "$tmp/goose.err"
    exit 1
elif cmp -s "$tmp/ref.out" "$tmp/goose.out"; then
    echo "same output ($(wc -c < "$tmp/ref.out") bytes, exit status $ref_rc)"
else
    echo "outputs differ:"
    diff "$tmp/ref.out" "$tmp/goose.out" | head -40
    exit 1
fi
