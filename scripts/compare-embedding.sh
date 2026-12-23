#!/usr/bin/env bash
# Runs llama.cpp's llama-embedding and tools/embedding with the same
# arguments, and compares what they write to stdout, for each case of a
# list (the pooling types, the normalizations, the output formats, several
# lines, several ubatches).
#   scripts/compare-embedding.sh model.gguf [args for every case...]
# LLAMA_CPP_BIN is the directory of llama.cpp's binaries (default
# ../llama.cpp/build/bin). llama.cpp writes stdout in text mode on Windows,
# so its \r\n are read as \n. A program that fails is compared too: its
# stdout and its exit status.
set -uo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
bin=${LLAMA_CPP_BIN:-$root/../llama.cpp/build/bin}
model=$1
shift
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
lines=$'The cat sat on the mat.\nA dog ran in the park.\nQuantum physics is hard.'

n_diff=0
compare() {
    local ref_rc=0 goose_rc=0
    "$bin/llama-embedding" -m "$model" "$@" 2> "$tmp/ref.err" > "$tmp/ref.raw" || ref_rc=$?
    tr -d '\r' < "$tmp/ref.raw" > "$tmp/ref.out"
    "$root/tools/embedding" -m "$model" "$@" > "$tmp/goose.out" 2> "$tmp/goose.err" || goose_rc=$?
    if [[ $ref_rc != "$goose_rc" ]]; then
        echo "DIFF (exit status $ref_rc and $goose_rc): ${*:0:12}"
        tail -n 2 "$tmp/ref.err" "$tmp/goose.err"
        n_diff=$((n_diff + 1))
    elif cmp -s "$tmp/ref.out" "$tmp/goose.out"; then
        echo "same ($(wc -c < "$tmp/ref.out") bytes): ${*:1:12}"
    else
        echo "DIFF: ${*:1:12}"
        diff "$tmp/ref.out" "$tmp/goose.out" | head -6 | cut -c1-160
        n_diff=$((n_diff + 1))
    fi
}

for pool in mean cls last none; do
    compare "$@" --pooling $pool -p "Hello world"
    compare "$@" --pooling $pool -p "$lines"
done
for norm in -1 0 1 2 3; do
    compare "$@" --pooling mean --embd-normalize $norm -p "$lines"
done
for fmt in json json+ array raw; do
    compare "$@" --pooling mean --embd-output-format $fmt -p "$lines"
    compare "$@" --pooling last --embd-output-format $fmt --embd-normalize 0 -p "Hello world"
done
compare "$@" --pooling none --embd-output-format json -p "Hi there"
compare "$@" --pooling mean --embd-separator "<#sep#>" -p "first<#sep#>second line<#sep#>third"
compare "$@" --pooling cls --verbose-prompt -p "$lines"
# a pooled batch in several ubatches (--attention causal -ub 8) fails an
# assertion in llama.cpp; the port refuses it: not compared
# the errors
compare "$@" --pooling bogus -p "x"
compare "$@" --attention bogus -p "x"
echo "$n_diff different"
exit $((n_diff != 0))
