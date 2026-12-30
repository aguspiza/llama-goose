#!/usr/bin/env bash
# Check the port-of lines (scripts/check-port-of.sh), that ggml/ is
# llama.cpp's (scripts/check-ggml.sh) and that every program of tools/
# typechecks, then run every program in tests/, built with gcc or run
# through TinyCC (see `built` below); each exits non-zero on failure.
# tokenizer_0 runs once per test vocab of llama.cpp (LLAMA_CPP_DIR/models,
# default ../llama.cpp/models), since a process holds one vocab; arch_logits
# once per tiny model of tests/data/arch_logits_passing.txt, when
# LLAMA_TINY_MODELS holds test-llama-archs' models.
#     scripts/test.sh [--quick]
# Each typecheck and test that passes is written down with the fingerprint
# of what it reads (.test-cache/passed): its program, the packages it
# imports, the compiler and, for a test, tests/data and its models.
# --quick skips those whose fingerprint has not changed since they passed.
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
models=${LLAMA_CPP_DIR:-$root/../llama.cpp}/models
quick=0
[[ ${1:-} == --quick ]] && quick=1
failed=0
skipped=0
cd "$root"          # tests read tests/data

cache=$root/.test-cache
mkdir -p "$cache"
touch "$cache/passed"

run() {
    if "$@" > /dev/null 2>&1; then :; else failed=$((failed + 1)); echo "FAILED: ${*#$root/}"; return 1; fi
}

# A directory's or a file's content as git sees it: the index, the changes
# not staged and the untracked files; memoized, the tree does not change
# while the tests run.
declare -A state_of
state() {
    [[ -z ${state_of[$1]:-} ]] || return 0
    state_of[$1]=$({ git ls-files -s -- "$1"; git diff --no-ext-diff -- "$1"
                     git ls-files -o --exclude-standard -z -- "$1" | xargs -0 -r sha1sum; } | sha1sum | cut -c1-40)
}

# The sources a program reads, following its imports: a package
# (`import x from "dir"`) is its whole directory, so a change anywhere in it
# counts; a file of the same directory (`import .x;`) is that file. A fetched
# package (`from "github.com/...@version"`) is pinned by the import itself.
declare -A seen_file seen_dir imports_of files_of
# a file's imports, "D dir" or "F file" a line, read once
imports() {
    local f=$1 d line p out=""
    d=$(dirname "$f")
    while IFS= read -r line; do
        if [[ $line =~ from\ \"([^\"]+)\" ]]; then
            p=${BASH_REMATCH[1]}
            [[ $p == *@* ]] && continue
            out+="D $(cd "$d/$p" && pwd)"$'\n'
        elif [[ $line =~ ^[[:space:]]*import\ \.([A-Za-z0-9_]+)\; ]]; then
            out+="F $d/${BASH_REMATCH[1]}.goose"$'\n'
        fi
    done < <(grep -E '^[[:space:]]*import ' "$f" || true)
    imports_of[$f]="$out."
}
scan() {
    local f=$1 kind target
    [[ -f $f && -z ${seen_file[$f]:-} ]] || return 0
    seen_file[$f]=1
    [[ -n ${imports_of[$f]:-} ]] || imports "$f"
    while read -r kind target; do
        case $kind in
            D) add_dir "$target" ;;
            F) scan "$target" ;;
        esac
    done <<< "${imports_of[$f]%.}"
}
add_dir() {
    [[ -z ${seen_dir[$1]:-} ]] || return 0
    seen_dir[$1]=1
    [[ -n ${files_of[$1]:-} ]] || files_of[$1]="$(find "$1" -name '*.goose')."
    local g
    while IFS= read -r g; do [[ -z $g ]] || scan "$g"; done <<< "${files_of[$1]%.}"
}

# The fingerprint, in key, of a program (its sources) and of what else it
# reads ($2...); in this shell, not a subshell, so that the memos last.
goose=${GOOSE:-$HOME/goose/goose.exe}     # as scripts/build.sh's
toolchain="$(stat -c '%s %Y' "$goose") $(gcc --version 2> /dev/null | head -1) $(sha1sum < scripts/build.sh)"
fingerprint() {
    seen_file=()
    seen_dir=()
    scan "$1"
    local f d rel inside text
    text="$toolchain"$'\n'"$(printf '%s\n' "${@:2}")"$'\n'
    for d in $(printf '%s\n' "${!seen_dir[@]}" | sort); do
        rel=${d#$root/}
        state "$rel"
        text+="$rel ${state_of[$rel]}"$'\n'
    done
    for f in $(printf '%s\n' "${!seen_file[@]}" | sort); do
        inside=0
        for d in "${!seen_dir[@]}"; do [[ $f == "$d"/* ]] && { inside=1; break; }; done
        [[ $inside == 1 ]] || text+="$(sha1sum "$f")"$'\n'
    done
    key=$(sha1sum <<< "$text" | cut -c1-40)
}

# Whether item passed with this fingerprint; writing down that it did.
passed() { grep -qxF "$1 $2" "$cache/passed"; }
record() {
    { grep -v -F "$1 " "$cache/passed" || true; echo "$1 $2"; } > "$cache/passed.new"
    mv "$cache/passed.new" "$cache/passed"
}

# every llama.cpp source named on a port-of line or in not-ported.txt
"$root/scripts/check-port-of.sh" || failed=$((failed + 1))
# ggml/: llama.cpp's ggml unchanged, and the .goose and .build that build it
"$root/scripts/check-ggml.sh" || failed=$((failed + 1))
# every program of tools/ typechecks (the tests below build a few of them)
for program in "$root"/tools/*.goose; do
    item=check:${program#$root/}
    fingerprint "$program"
    if [[ $quick == 1 ]] && passed "$item" "$key"; then skipped=$((skipped + 1)); continue; fi
    if "$goose" check "$program" > /dev/null 2>&1; then record "$item" "$key"
    else failed=$((failed + 1)); echo "FAILED: goose check ${program#$root/}"; fi
done

state tests/data
data=${state_of[tests/data]}
# The tests built with gcc; the others run through TinyCC (`goose test.goose`),
# with no gcc: 36 s for them after a change instead of 188 s. Built:
# arch_logits and tokenizer_0 run once per model or vocab, which TinyCC would
# compile each time; ggml_smoke and preset call ggml's C, whose packages
# TinyCC's run links apart (ggml-cpu's DLL misses ggml's symbols); net and
# proc start threads and processes.
built=" arch_logits tokenizer_0 ggml_smoke preset net proc "
for program in "$root"/tests/*.goose; do
    item=test:${program#$root/}
    inputs=()
    if [[ $program == */tokenizer_0.goose ]]; then
        inputs=("$(ls -l --time-style=+%s "$models"/ggml-vocab-* 2> /dev/null || true)")
    elif [[ $program == */arch_logits.goose ]]; then
        # test-llama-archs' tiny models (`test-llama-archs -o <dir>`, in
        # LLAMA_TINY_MODELS) whose logits the port gives as llama.cpp does
        [[ -n ${LLAMA_TINY_MODELS:-} && -d $LLAMA_TINY_MODELS ]] || continue
        inputs=("$(ls -l --time-style=+%s "$LLAMA_TINY_MODELS")")
    fi
    fingerprint "$program" "$data" "${inputs[@]}"
    if [[ $quick == 1 ]] && passed "$item" "$key"; then skipped=$((skipped + 1)); continue; fi
    name=$(basename "$program" .goose)
    if [[ $built != *" $name "* ]]; then
        if run "$goose" "$program"; then record "$item" "$key"; fi
        continue
    fi
    "$root/scripts/build.sh" "$program" > /dev/null
    exe=${program%.goose}
    [[ -e $exe.exe ]] && exe=$exe.exe
    ok=1
    if [[ $program == */tokenizer_0.goose ]]; then
        for inp in "$models"/ggml-vocab-*.gguf.inp; do
            [[ -e $inp ]] || continue
            case $inp in *bert*) continue ;; esac     # WPM: not ported yet
            run "$exe" "${inp%.inp}" || ok=0
        done
    elif [[ $program == */arch_logits.goose ]]; then
        while read -r name; do
            [[ -z $name || $name == \#* ]] && continue
            run "$exe" "$LLAMA_TINY_MODELS/$name" || ok=0
        done < "$root/tests/data/arch_logits_passing.txt"
    else
        run "$exe" || ok=0
    fi
    [[ $ok == 1 ]] && record "$item" "$key"
done
[[ $skipped == 0 ]] || echo "skipped $skipped unchanged since they passed (--quick)"
[[ $failed == 0 ]] && echo "all tests passed" || { echo "$failed failed"; exit 1; }
