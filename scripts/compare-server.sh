#!/usr/bin/env bash
# Starts llama.cpp's llama-server and tools/server on one model, with their
# defaults (4 slots, the prompt cache in RAM), runs scripts/compare-server.py
# and scripts/compare-reuse.py, and stops them.
#     scripts/compare-server.sh model.gguf [args...]
# LLAMA_CPP_BIN is the directory of llama.cpp's binaries (default
# ../llama.cpp/build/bin). The args go to both (-t, -c, -np ...).
set -uo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
bin=${LLAMA_CPP_BIN:-$root/../llama.cpp/build/bin}
goose=$root/tools/server
[[ -f $goose.exe ]] && goose=$goose.exe
model=$1
shift
tmp=$(mktemp -d)

"$bin/llama-server" -m "$model" --port 18431 "$@" > "$tmp/ref.log" 2>&1 &
ref_pid=$!
GGML_VK_VISIBLE_DEVICES=-1 "$goose" -m "$model" --port 18432 "$@" > "$tmp/goose.log" 2>&1 &
goose_pid=$!
trap 'kill $ref_pid $goose_pid 2> /dev/null; wait $ref_pid $goose_pid 2> /dev/null; rm -rf "$tmp"' EXIT

for port in 18431 18432; do
    for _ in $(seq 1 600); do
        curl -fs "http://127.0.0.1:$port/health" > /dev/null 2>&1 && break
        sleep 0.2
    done
done
py=$(command -v python3 || command -v python)
"$py" "$root/scripts/compare-server.py" 18431 18432
rc=$?
"$py" "$root/scripts/compare-reuse.py" 18431 18432 || rc=1
# a failure: the end of each server's log, to see which one stopped and why
if (( rc != 0 )); then
    echo "--- llama-server's log"
    tail -n 15 "$tmp/ref.log"
    echo "--- tools/server's log"
    tail -n 15 "$tmp/goose.log"
fi
exit $rc
