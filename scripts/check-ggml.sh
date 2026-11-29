#!/usr/bin/env bash
# ggml/ holds llama.cpp's ggml as it is at the commit in UPSTREAM, and the
# Goose that builds and binds it (.goose and .build files), nothing else:
# every other file there must be in llama.cpp at that commit, at the same
# path and with the same content. The port's own C, wrappers and generated
# files go elsewhere. Every file in ggml/ is checked, tracked or not. Run by
# scripts/test.sh.
#
# LLAMA_CPP_DIR  a llama.cpp clone that has the commit (default ../llama.cpp)
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
llama=$(cd "${LLAMA_CPP_DIR:-$root/../llama.cpp}" && pwd)
rev=$(cat "$root/UPSTREAM")

# llama.cpp's ggml files at the commit: path -> blob
declare -A blob=()
while read -r _ _ id path; do blob[$path]=$id; done < <(git -C "$llama" ls-tree -r "$rev" -- ggml)

problems=()
others=()
while IFS= read -r path; do
    case $path in
        *.goose | *.build) ;;
        *) if [[ -z ${blob[$path]:-} ]]; then problems+=("not in llama.cpp's ggml: $path")
           else others+=("$path"); fi ;;
    esac
done < <(cd "$root" && find ggml -type f | sort)

# the same content: the blob each file would be in this repository
if (( ${#others[@]} )); then
    mapfile -t ids < <(cd "$root" && printf '%s\n' "${others[@]}" | git hash-object --stdin-paths)
    for i in "${!others[@]}"; do
        [[ ${ids[$i]} == "${blob[${others[$i]}]}" ]] || problems+=("differs from llama.cpp's: ${others[$i]}")
    done
fi

if (( ${#problems[@]} )); then
    printf 'ggml: %s\n' "${problems[@]}" >&2
    echo "ggml: ${#problems[@]} file(s) that are not llama.cpp's ggml at ${rev:0:9}, nor .goose or .build" >&2
    exit 1
fi
echo "ggml: llama.cpp's ggml at ${rev:0:9} unchanged, and ${#others[@]} files; the rest .goose and .build"
