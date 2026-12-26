#!/usr/bin/env bash
# Check the port-of lines (scripts/check-port-of.sh), that ggml/ is
# llama.cpp's (scripts/check-ggml.sh) and that every program of tools/
# typechecks, then build and run every program in tests/; each exits
# non-zero on failure.
# tokenizer_0 runs once per test vocab of llama.cpp (LLAMA_CPP_DIR/models,
# default ../llama.cpp/models), since a process holds one vocab; arch_logits
# once per tiny model of tests/data/arch_logits_passing.txt, when
# LLAMA_TINY_MODELS holds test-llama-archs' models.
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
models=${LLAMA_CPP_DIR:-$root/../llama.cpp}/models
failed=0
cd "$root"          # tests read tests/data

run() {
    if "$@" > /dev/null 2>&1; then :; else failed=$((failed + 1)); echo "FAILED: ${*#$root/}"; fi
}

# every llama.cpp source named on a port-of line or in not-ported.txt
"$root/scripts/check-port-of.sh" || failed=$((failed + 1))
# ggml/: llama.cpp's ggml unchanged, and the .goose and .build that build it
"$root/scripts/check-ggml.sh" || failed=$((failed + 1))
# every program of tools/ typechecks (the tests below build a few of them)
goose=${GOOSE:-$HOME/goose/goose.exe}     # as scripts/build.sh's
for program in "$root"/tools/*.goose; do
    "$goose" check "$program" > /dev/null 2>&1 || { failed=$((failed + 1)); echo "FAILED: goose check ${program#$root/}"; }
done

for program in "$root"/tests/*.goose; do
    "$root/scripts/build.sh" "$program" > /dev/null
    exe=${program%.goose}
    [[ -e $exe.exe ]] && exe=$exe.exe
    if [[ $program == */tokenizer_0.goose ]]; then
        for inp in "$models"/ggml-vocab-*.gguf.inp; do
            [[ -e $inp ]] || continue
            case $inp in *bert*) continue ;; esac     # WPM: not ported yet
            run "$exe" "${inp%.inp}"
        done
    elif [[ $program == */arch_logits.goose ]]; then
        # test-llama-archs' tiny models (`test-llama-archs -o <dir>`, in
        # LLAMA_TINY_MODELS) whose logits the port gives as llama.cpp does
        [[ -n ${LLAMA_TINY_MODELS:-} && -d $LLAMA_TINY_MODELS ]] || continue
        while read -r name; do
            [[ -z $name || $name == \#* ]] && continue
            run "$exe" "$LLAMA_TINY_MODELS/$name"
        done < "$root/tests/data/arch_logits_passing.txt"
    else
        run "$exe"
    fi
done
[[ $failed == 0 ]] && echo "all tests passed" || { echo "$failed failed"; exit 1; }
