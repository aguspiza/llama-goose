#!/usr/bin/env bash
# Regenerate tests/data/arch_logits.txt: the logits llama.cpp gives for the
# tiny models of test-llama-archs (scripts/extract_arch_logits.cpp), which
# tests/arch_logits.goose compares the port's with.
#   scripts/gen-arch-logits.sh <llama.cpp source dir> <its build dir> <tiny models dir>
# The build must have static libraries (BUILD_SHARED_LIBS=OFF); the tiny
# models come from its test-llama-archs: `test-llama-archs -o <dir>`.
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
src=$1
build=$2
models=$3
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

g++ -O1 -std=c++17 -I"$src/include" -I"$src/ggml/include" -I"$src/common" -I"$src/vendor" \
    "$root/scripts/extract_arch_logits.cpp" \
    "$build/common/libllama-common.a" "$build/common/libllama-common-base.a" \
    "$build/src/libllama.a" "$build/ggml/src/ggml.a" "$build/ggml/src/ggml-cpu.a" "$build/ggml/src/ggml-base.a" \
    -o "$tmp/extract.exe"
"$tmp/extract.exe" "$root/tests/data/arch_logits.txt" "$models"/*.gguf
echo "wrote tests/data/arch_logits.txt"
