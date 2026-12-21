#!/usr/bin/env bash
# Compares the speculative decoding of llama.cpp's llama-server and of
# tools/server on one model, type by type (scripts/compare-spec.py).
#     scripts/compare-spec.sh model.gguf [args...]
# LLAMA_CPP_BIN is the directory of llama.cpp's binaries (default
# ../llama.cpp/build/bin). The args go to both (-t, -c, -np ...); with a
# --spec-type among them, that is the only run. SPEC_TYPES is the runs'
# options, one run a line.
set -uo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
bin=${LLAMA_CPP_BIN:-$root/../llama.cpp/build/bin}
goose=$root/tools/server
[[ -f $goose.exe ]] && goose=$goose.exe
model=$1
shift
tmp=$(mktemp -d)
ref_pid= goose_pid=
stop() { kill $ref_pid $goose_pid 2> /dev/null; wait $ref_pid $goose_pid 2> /dev/null; }
trap 'stop; rm -rf "$tmp"' EXIT
py=$(command -v python3 || command -v python)

types=${SPEC_TYPES:-"--spec-type ngram-simple
--spec-type ngram-simple --spec-ngram-simple-size-n 4 --spec-ngram-simple-size-m 16
--spec-type ngram-map-k
--spec-type ngram-map-k --spec-ngram-map-k-size-n 5 --spec-ngram-map-k-size-m 12
--spec-type ngram-map-k4v
--spec-type ngram-map-k4v --spec-ngram-map-k4v-size-n 3 --spec-ngram-map-k4v-size-m 8
--spec-type ngram-mod --spec-ngram-mod-n-match 16 --spec-ngram-mod-n-min 4
--spec-type ngram-cache
--spec-type ngram-map-k4v,ngram-mod --spec-type ngram-cache"}

[[ " $* " == *" --spec-type "* ]] && types=

rc=0
while read -r line; do
    read -ra spec <<< "$line"
    echo "${spec[*]}"
    "$bin/llama-server" -m "$model" --port 18431 "$@" "${spec[@]}" > "$tmp/ref.log" 2>&1 &
    ref_pid=$!
    GGML_VK_VISIBLE_DEVICES=-1 "$goose" -m "$model" --port 18432 "$@" "${spec[@]}" > "$tmp/goose.log" 2>&1 &
    goose_pid=$!
    for port in 18431 18432; do
        for _ in $(seq 1 600); do
            curl -fs "http://127.0.0.1:$port/health" > /dev/null 2>&1 && break
            sleep 0.2
        done
    done
    if ! "$py" "$root/scripts/compare-spec.py" 18431 18432; then
        rc=1
        echo "--- llama-server's log"; tail -n 5 "$tmp/ref.log"
        echo "--- tools/server's log"; tail -n 5 "$tmp/goose.log"
    fi
    stop
done <<< "$types"
exit $rc
