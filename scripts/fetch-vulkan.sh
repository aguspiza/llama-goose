#!/usr/bin/env bash
# Downloads what building ggml's Vulkan backend needs beyond its sources (the
# ggml-vulkan-gen artifact of .github/workflows/vulkan.yml: the shaders
# compiled to SPIR-V, the Vulkan and SPIR-V headers) into llama/ggml_build/gen.
# With it there, ggml/cpu's build compiles the backend in, and the programs
# find the Vulkan devices; without it, they are built for the CPU alone.
#   scripts/fetch-vulkan.sh [run-id]     (default: the latest successful run)
#   scripts/fetch-vulkan.sh --remove     back to the CPU alone
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
gen=$root/llama/ggml_build/gen
# goose build's cache keeps the wrappers' objects built with or without gen/
# (their dependencies are the headers that existed then): built again
forget_objects() {
    find "${GOOSE_HOME:-$HOME/.goose}/build/pkg" \( -name 'backend_reg-*' -o -name 'vulkan*-*' \) -delete 2>/dev/null || true
}
if [[ ${1:-} == --remove ]]; then
    rm -rf "$gen"
    forget_objects
    exit 0
fi
run=${1:-$(gh run list --workflow=vulkan.yml --status success --limit 1 --json databaseId --jq '.[0].databaseId')}
[[ -n $run ]] || { echo "no successful run of vulkan.yml" >&2; exit 1; }
rm -rf "$gen"
mkdir -p "$gen"
gh run download "$run" -n ggml-vulkan-gen -D "$gen"

commit=$(cat "$gen/COMMIT")
[[ $commit == "$(cat "$root/UPSTREAM")" ]] || echo "warning: the shaders are of llama.cpp $commit, not of UPSTREAM" >&2

# one #include for each shader's source
(cd "$gen/shaders" && ls ./*.comp.cpp) | sed 's|^\./\(.*\)|#include "\1"|' > "$gen/shaders.inc"
# the defines CMake compiled ggml-vulkan.cpp with (which shader features glslc had)
python -I "$root/scripts/vulkan-defines.py" "$gen/compile_commands.json" > "$gen/defines.h"
forget_objects
echo "llama/ggml_build/gen: $(wc -l < "$gen/shaders.inc") shaders, $(grep -c define "$gen/defines.h") defines, from run $run"
