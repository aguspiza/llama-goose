#!/usr/bin/env bash
# Regenerate tests/data/regex_cases.txt from where llama.cpp's lazy grammar
# trigger patterns start the grammar (run after a sync with upstream).
#   scripts/gen-regex-cases.sh <llama.cpp source dir> <its build dir>
# The build must have static libraries (BUILD_SHARED_LIBS=OFF).
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
src=$1
build=$2
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

g++ -O1 -std=c++17 -I"$src/include" -I"$src/ggml/include" -I"$src/src" \
    "$root/scripts/extract_regex_cases.cpp" \
    "$build/src/libllama.a" "$build/ggml/src/ggml.a" "$build/ggml/src/ggml-cpu.a" "$build/ggml/src/ggml-base.a" \
    -o "$tmp/extract.exe"
"$tmp/extract.exe" "$root/tests/data/regex_cases.txt"
echo "wrote tests/data/regex_cases.txt"
