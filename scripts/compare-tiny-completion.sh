#!/usr/bin/env bash
# Runs scripts/compare-completion.sh on every tiny model of
# tests/data/arch_logits_passing.txt (test-llama-archs' models, in
# LLAMA_TINY_MODELS), with a short and a long prompt and the arguments given,
# and prints the models whose output differs.
#   LLAMA_TINY_MODELS=<dir> [LLAMA_CPP_BIN=<dir>] scripts/compare-tiny-completion.sh [args...]
# Their vocabulary is test-llama-archs' TEST one: 5 bytes a token, ids out as hex.
# Compare against the same backend: the port runs on the GPU when there is
# one, so LLAMA_CPP_BIN should then be a Vulkan build.
set -uo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
models=${LLAMA_TINY_MODELS:?set LLAMA_TINY_MODELS to the tiny models directory}
prompt=$(head -c 400 "$root/README.md" | tr '\n\r' '  ')
n_same=0
n_diff=0
while read -r name; do
    [[ -z $name || $name == \#* ]] && continue
    for n in 12 300; do
        if out=$("$root/scripts/compare-completion.sh" -m "$models/$name" -c 256 -n 16 --temp 0 -no-cnv -t 4 \
                 -p "${prompt:0:$n}" "$@" 2>&1); then
            n_same=$((n_same + 1))
        else
            n_diff=$((n_diff + 1))
            echo "$name (prompt of $n bytes): $(head -n 2 <<< "$out" | tr '\n' ' ')"
        fi
    done
done < "$root/tests/data/arch_logits_passing.txt"
echo "$n_same same, $n_diff different"
[[ $n_diff == 0 ]]
