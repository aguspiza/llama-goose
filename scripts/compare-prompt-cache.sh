#!/usr/bin/env bash
# Runs llama.cpp's llama-completion and tools/completion through the same
# --prompt-cache steps, each side with its own session file, and compares
# their stdout and their session files byte for byte after each step:
#   1. a prompt, the file created
#   2. a longer prompt from the same start: the file's prefix reused, saved again
#   3. the same prompt again: an exact match, its last token replayed
#   4. --prompt-cache-all: the generated tokens saved too
#   5. --prompt-cache-ro with another prompt: the file read, not written
#   6. each side from the other's file
#     scripts/compare-prompt-cache.sh model.gguf [args...]
# LLAMA_CPP_BIN is the directory of llama.cpp's binaries (default
# ../llama.cpp/build/bin). The args go to both (-t, -c, -ngl ...).
set -uo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
bin=${LLAMA_CPP_BIN:-$root/../llama.cpp/build/bin}
goose=$root/tools/completion
[[ -f $goose.exe ]] && goose=$goose.exe
model=$1
shift
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

p1="The three primary colors are"
p2="The three primary colors are red, yellow and blue. Mixing two of them gives"
p3="A short list of fruits:"
common=(-m "$model" -n 12 -no-cnv --temp 0 "$@")
fail=0

run() {   # side session args...
    local side=$1 session=$2
    shift 2
    if [[ $side == ref ]]; then
        "$bin/llama-completion" "${common[@]}" --prompt-cache "$session" "$@" 2> "$tmp/ref.err" | tr -d '\r' > "$tmp/ref.out"
    else
        GGML_VK_VISIBLE_DEVICES=-1 "$goose" "${common[@]}" --prompt-cache "$session" "$@" \
            > "$tmp/goose.out" 2> "$tmp/goose.err"
    fi
}

step() {   # name args...
    local name=$1
    shift
    run ref "$tmp/ref.bin" "$@"
    run goose "$tmp/goose.bin" "$@"
    local what=""
    # each side names its own file
    sed -i -E "s#'[^']*/(ref|goose)\.bin'#'SESSION'#g" "$tmp/ref.out" "$tmp/goose.out"
    cmp -s "$tmp/ref.out" "$tmp/goose.out" || what="stdout"
    if [[ -f $tmp/ref.bin || -f $tmp/goose.bin ]] && ! cmp -s "$tmp/ref.bin" "$tmp/goose.bin"; then
        what="$what session"
    fi
    if [[ -z $what ]]; then
        echo "same: $name"
    else
        echo "DIFF ($what): $name"
        diff "$tmp/ref.out" "$tmp/goose.out" | head -10
        fail=1
    fi
}

step "1 created" -p "$p1"
step "2 prefix reused" -p "$p2"
step "3 exact match" -p "$p2"
step "4 --prompt-cache-all" -p "$p1" --prompt-cache-all
step "5 --prompt-cache-ro" -p "$p3" --prompt-cache-ro
# 6: each from the other's file, read only
cp "$tmp/ref.bin" "$tmp/cross-goose.bin"
cp "$tmp/goose.bin" "$tmp/cross-ref.bin"
run ref "$tmp/cross-ref.bin" -p "$p2" --prompt-cache-ro
run goose "$tmp/cross-goose.bin" -p "$p2" --prompt-cache-ro
if cmp -s "$tmp/ref.out" "$tmp/goose.out"; then echo "same: 6 the other's file"; else echo "DIFF (stdout): 6 the other's file"; fail=1; fi
exit $fail
