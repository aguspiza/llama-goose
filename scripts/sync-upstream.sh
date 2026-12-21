#!/usr/bin/env bash
# Weekly sync with llama.cpp: list what changed upstream since the commit in
# UPSTREAM, sorted by what has to happen to it here.
#
#   scripts/sync-upstream.sh            report only; writes sync-report.md
#   scripts/sync-upstream.sh --apply    also copy ggml and move UPSTREAM forward
#
# LLAMA_CPP_DIR  a llama.cpp clone to fetch into (default ../llama.cpp); only
#                `git fetch` runs there, its branches and files stay as they are
# UPSTREAM_URL   repository and branch to follow (default the fork's master)
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
llama=$(cd "${LLAMA_CPP_DIR:-$root/../llama.cpp}" && pwd)
url=${UPSTREAM_URL:-https://github.com/aguspiza/llama.cpp.git}
branch=${UPSTREAM_BRANCH:-master}
apply=false
[[ ${1:-} == --apply ]] && apply=true

old=$(cat "$root/UPSTREAM")
git -C "$llama" fetch -q "$url" "$branch"
new=$(git -C "$llama" rev-parse FETCH_HEAD)

if [[ $old == "$new" ]]; then
    echo "Already at $new; nothing to do."
    exit 0
fi

# What this port does with each source: the `port-of:` lines and not-ported.txt.
. "$root/scripts/port-of.sh"
load_port_of "$root"
load_not_ported "$root"

port=() todo=() unknown=() vendored=() ignored=()
while IFS=$'\t' read -r status path rest; do
    path=${rest:-$path}            # renames: take the new name
    ported_of "$path"
    not_ported_of "$path"
    if [[ -n $by ]]; then
        port+=("$status $path -> $by")
    elif [[ $path == ggml/include/* || $path == ggml/src/ggml-cpu/* || $path =~ ^ggml/src/[^/]+$ ]]; then
        vendored+=("$status $path")
    elif followed "$path" && [[ -n $why ]]; then
        todo+=("$status $path ($why)")
    elif followed "$path"; then
        unknown+=("$status $path")
    else
        ignored+=("$status $path")
    fi
done < <(git -C "$llama" diff --name-status "$old" "$new")

section() {
    local title=$1; shift
    echo "## $title ($#)"
    echo
    for item in "$@"; do echo "- $item"; done
    echo
}

report=$root/sync-report.md
{
    echo "# Sync $(git -C "$llama" log -1 --format=%h "$old") -> $(git -C "$llama" log -1 --format='%h (%cd)' --date=short "$new")"
    echo
    echo "See one file's changes with: git -C $llama diff $old $new -- <path>"
    echo
    section "Ported files to convert again" "${port[@]}"
    section "Not ported (not-ported.txt)" "${todo[@]}"
    section "New: to name on a port-of line or in not-ported.txt" "${unknown[@]}"
    section "ggml (copied as is with --apply)" "${vendored[@]}"
    echo "## Ignored: docs, CI, other backends, scripts (${#ignored[@]})"
} > "$report"

echo "Changes from ${old:0:9} to ${new:0:9}: ${#port[@]} to convert again, ${#todo[@]} not ported, ${#unknown[@]} new to classify, ${#vendored[@]} in ggml, ${#ignored[@]} ignored."
echo "Report: $report"

$apply || exit 0

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
git -C "$llama" archive "$new" ggml/include ggml/src ggml/CMakeLists.txt | tar -x -C "$tmp"
rm -rf "$root/ggml/include" "$root/ggml/src"
cp -r "$tmp/ggml/include" "$tmp/ggml/src" "$root/ggml/"
# goose build caches a package's object by its source file alone: one whose
# headers or included sources changed (ggml.h's ops, the files llama/ggml_build wraps)
# would stay as built before. Forget them all; the next build makes them again.
find "${GOOSE_HOME:-$HOME/.goose}/build/pkg/local" -name '*.o' -delete 2>/dev/null || true

# What CMake would generate from ggml/src/ggml-version.h.in.
ver() { sed -n -E "s/^set\(GGML_VERSION_$1 ([0-9]+)\)/\1/p" "$tmp/ggml/CMakeLists.txt"; }
major=$(ver MAJOR); minor=$(ver MINOR); patch=$(ver PATCH)
version=$major.$minor.$patch
{ echo "// What CMake generates from src/ggml-version.h.in."
  sed -e "s/@GGML_VERSION@/$version/" -e "s/@GGML_BUILD_COMMIT@/${new:0:9}/" \
      -e "s/@GGML_VERSION_MAJOR@/$major/" -e "s/@GGML_VERSION_MINOR@/$minor/" -e "s/@GGML_VERSION_PATCH@/$patch/" \
      "$tmp/ggml/src/ggml-version.h.in"; } > "$root/llama/ggml_build/ggml-version.h"

# Sources ggml's CMake builds for an x86 CPU that the sidecars do not compile,
# themselves or through a wrapper in llama/ggml_build/.
covered=$( { sed -n -E 's#^ *"src/([^"]+)",#\1#p' "$root/ggml/ggml.build"
             sed -n -E 's#^ *"\.\./src/([^"]+)",#\1#p' "$root/ggml/cpu/ggml_cpu.build"
             sed -n -E 's#^\#include "\.\./\.\./ggml/src/([^"]+)"#\1#p' "$root/llama/ggml_build/"*.c* ; } | sort -u)
missing=$( { sed -n -E 's#^ +(ggml[A-Za-z0-9_.-]*\.(c|cpp)|gguf\.cpp)\)?$#\1#p' "$root/ggml/src/CMakeLists.txt"
             grep -o -E 'ggml-cpu/[A-Za-z0-9_/-]+\.(c|cpp)' "$root/ggml/src/ggml-cpu/CMakeLists.txt" ; } \
           | grep -v -E 'arch/(arm|loongarch|powerpc|riscv|s390|wasm)|kleidiai|spacemit|cpu-feats|/cmake/' \
           | sort -u | comm -23 - <(echo "$covered"))
if [[ -n $missing ]]; then
    echo "ggml builds sources that ggml/ggml.build does not list; add them:"
    echo "$missing" | sed 's/^/  /'
fi

# The generated Goose: the Unicode tables and the BPE pre-tokenizers.
git -C "$llama" archive "$new" src/unicode-data.cpp src/llama-vocab.h src/llama-vocab.cpp | tar -x -C "$tmp"
python -I "$root/scripts/gen-unicode-data.py" "$tmp/src/unicode-data.cpp" "$root/llama/unicode_data.goose"
python -I "$root/scripts/gen-vocab-pre.py" "$tmp/src" "$root/llama/vocab_pre.goose"
# the pre-tokenizers' reference splits, which tests/unicode.goose compares with
git -C "$llama" archive "$new" tests/pre-tokenizer | tar -x -C "$tmp"
rm -rf "$root/tests/data/pre-tokenizer"
cp -r "$tmp/tests/pre-tokenizer" "$root/tests/data/pre-tokenizer"
# the tests' cases come from a llama.cpp build: scripts/gen-chat-cases.sh,
# gen-jinja-cases.sh, gen-grammar-cases.sh, gen-schema-cases.sh,
# gen-autoparser-cases.sh, gen-peg-chat-cases.sh and gen-ngram-cases.sh

echo "$new" > "$root/UPSTREAM"
echo "ggml copied at ggml $version; UPSTREAM is now ${new:0:9}. Next: scripts/test.sh"
