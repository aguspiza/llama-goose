#!/usr/bin/env bash
# Starts llama.cpp's llama-server and tools/server on one model, each with
# one slot and a --slot-save-path of its own, runs scripts/compare-slots.py
# and stops them.
#     scripts/compare-slots.sh model.gguf [args...]
# LLAMA_CPP_BIN is the directory of llama.cpp's binaries (default
# ../llama.cpp/build/bin). The args go to both (-t, -c ...).
set -uo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
bin=${LLAMA_CPP_BIN:-$root/../llama.cpp/build/bin}
goose=$root/tools/server
[[ -f $goose.exe ]] && goose=$goose.exe
model=$1
shift
tmp=$(mktemp -d)
# the servers take the directories as the platform writes them
native=$tmp
[[ $goose == *.exe ]] && native=$(cd "$tmp" && pwd -W)
mkdir -p "$tmp/ref" "$tmp/goose"

"$bin/llama-server" -m "$model" -np 1 --port 18431 --cache-ram 0 --slot-save-path "$native/ref" "$@" \
    > "$tmp/ref.log" 2>&1 &
ref_pid=$!
GGML_VK_VISIBLE_DEVICES=-1 "$goose" -m "$model" -np 1 --port 18432 --slot-save-path "$native/goose" "$@" \
    > "$tmp/goose.log" 2>&1 &
goose_pid=$!
trap 'kill $ref_pid $goose_pid 2> /dev/null; wait $ref_pid $goose_pid 2> /dev/null; rm -rf "$tmp"' EXIT

for port in 18431 18432; do
    for _ in $(seq 1 600); do
        curl -fs "http://127.0.0.1:$port/health" > /dev/null 2>&1 && break
        sleep 0.2
    done
done
py=$(command -v python3 || command -v python)
"$py" "$root/scripts/compare-slots.py" 18431 18432 "$native/ref" "$native/goose"
