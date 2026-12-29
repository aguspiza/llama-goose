#!/usr/bin/env bash
# Build Goose programs with MinGW gcc at -O1 -march=native.
#   scripts/build.sh tools/simple.goose [more.goose ...]
# This runs goose build's own commands (from --dry-run), with the program's
# C at the level of OPT.
# -O1 compiles the program's C about 4 times faster than -O3 and runs as
# fast: the heavy work is in ggml, whose C gets -O3 from its sidecar and is
# compiled once. -O0 makes the per-token Goose code slow.
# GOOSE  the Goose compiler, v2026.4 (default: ~/goose/goose.exe; the
#        `goose` on PATH may be a different program with the same name)
# OPT    gcc's optimization level for the program's C (default 1)
# MARCH  gcc's -march for the program's C (default native; a release takes
#        one that other CPUs run, with ggml/cpu/ggml_cpu.build's set alike)
set -euo pipefail

opt=${OPT:-1}
march=${MARCH:-native}
goose=${GOOSE:-$HOME/goose/goose.exe}
export GOOSE_CC=gcc
# MinGW: gcc spills 32-byte AVX values to the stack with aligned moves, which
# Win64 does not align for, and the program crashes; this makes them unaligned.
# Its math headers also make gcc warn, harmlessly, about each math function
# the program's C declares ("optimization attribute ... follows definition").
windows=$([[ $(uname -s) == MINGW* || $(uname -s) == MSYS* ]] && echo 1 || true)
avx_fix=$([[ -n $windows ]] && echo '-Wa,-muse-unaligned-vector-move -Wno-attributes' || true)

gen_lib=$(dirname "$0")/../llama/ggml_build/gen/lib

# What a link command reads: the command itself, the program's C by content,
# each object and library by size and time, and each link-cc.rsp by content
# with the same for the files it names.
link_key() {
    local f
    {
        echo "$1"
        for f in $(grep -o '[^ "]*\.c\b' <<< "$1"); do sha1sum "$f"; done
        for f in $(grep -oE '[^ "@]*\.(o|a|lib)\b' <<< "$1"); do echo "$f $(stat -c '%s %Y' "$f")"; done
        for f in $(grep -o '@[^ "]*\.rsp' <<< "$1" | cut -c2-); do
            cat "$f"
            while read -r obj; do
                obj=${obj//\"/}
                if [[ -f $obj ]]; then echo "$obj $(stat -c '%s %Y' "$obj")"; fi
            done < "$f"
        done
    } | sha1sum | cut -c1-40
}

for program in "$@"; do
    # the dry run checks the program, reports its errors and writes its C;
    # it prints the commands that would compile the packages' C and then
    # the program's, and link
    cmds=$("$goose" build --dry-run "$program" | grep -- ' -o ')
    link=$(tail -1 <<< "$cmds")
    # the runtime is built by goose build itself: on its first use, a whole
    # goose build (it costs a second compile of the program, at -O0)
    for obj in $(grep -o '[^ "]*/build/runtime/[^ "]*\.o' <<< "$link"); do
        [[ -f $obj ]] || { "$goose" build -O0 "$program" > /dev/null; break; }
    done
    # and so is a package's directory the first time (a new package, or one
    # moved): its goose.h, which its C includes, and its link-cc.rsp
    for rsp in $(grep -o '@[^ "]*link-cc\.rsp' <<< "$link" | cut -c2-); do
        [[ -f $rsp && -f $(dirname "$rsp")/include/goose.h ]] || { "$goose" build -O0 "$program" > /dev/null; break; }
    done
    # the packages' objects that are missing or older than their source
    while read -r cmd; do
        src=$(grep -o -- ' -c [^ ]*' <<< "$cmd" | cut -c5- | tr -d '"')
        obj=$(grep -o -- ' -o [^ ]*' <<< "$cmd" | cut -c5- | tr -d '"')
        if [[ ! -f $obj || $src -nt $obj ]]; then eval "$cmd"; fi
    done < <(head -n -1 <<< "$cmds")
    # each package's objects are named by a hash of their source, and the
    # link reads them from the package's link-cc.rsp, which only a whole
    # goose build writes: its objects are put there, its libraries kept
    for rsp in $(grep -o '@[^ "]*link-cc\.rsp' <<< "$link" | cut -c2-); do
        dir=$(dirname "$rsp")
        objs=$(head -n -1 <<< "$cmds" | grep -o -- ' -o [^ ]*' | cut -c5- | tr -d '"' | grep -F "$dir/" || true)
        [[ -n $objs ]] || continue
        { sed 's/.*/"&"/' <<< "$objs"; grep -v '\.o"$' "$rsp" || true; } > "$rsp.new"
        mv "$rsp.new" "$rsp"
    done
    link=${link/ -O2 / -O$opt -march=$march $avx_fix }
    # the program's C, the command and each file it links (by size and time,
    # its packages' objects and libraries through their link-cc.rsp) as they
    # were when this executable was built: nothing to compile again
    exe=$(grep -o -- ' -o [^ ]*' <<< "$link" | tail -1 | cut -c5- | tr -d '"')
    stamp=$(dirname "$(grep -o '[^ "]*\.c' <<< "$link" | head -1)")/link.stamp
    key=$(link_key "$link")
    if [[ -f $exe && -f $stamp && $(cat "$stamp") == "$key $(stat -c '%s %Y' "$exe")" ]]; then :; else
        eval "$link"
        echo "$key $(stat -c '%s %Y' "$exe")" > "$stamp"
    fi
    # MinGW: the C++ runtime the program links to, beside it, as llama.cpp's
    # programs and the release ship theirs: else Windows loads the first
    # libstdc++-6.dll on PATH (Git's is another gcc's), and ggml-rpc's
    # std::ofstream crashed in it
    if [[ -n $windows ]]; then
        rt=$(dirname "$(command -v gcc)")
        for dll in libstdc++-6.dll libgcc_s_seh-1.dll libwinpthread-1.dll; do
            dst=$(dirname "$program")/$dll
            [[ -f $rt/$dll ]] && ! cmp -s "$rt/$dll" "$dst" && cp "$rt/$dll" "$dst"
        done
    fi
    # the Vulkan shaders' compiler, when the Vulkan backend is built in (decisions/0017)
    shaderc=$gen_lib/ggml-vulkan-shaderc.dll
    [[ -n $windows ]] || shaderc=$gen_lib/libggml-vulkan-shaderc.so
    if [[ -f $shaderc ]]; then
        dst=$(dirname "$program")/$(basename "$shaderc")
        cmp -s "$shaderc" "$dst" || cp "$shaderc" "$dst"
    fi
    echo "built ${program%.goose}${windows:+.exe}"
done
