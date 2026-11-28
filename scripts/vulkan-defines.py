"""Prints, as #defines, the -D flags CMake compiled ggml-vulkan.cpp with,
from a compile_commands.json (scripts/fetch-vulkan.sh)."""
import json
import shlex
import sys

for entry in json.load(open(sys.argv[1], encoding="utf-8")):
    if not entry["file"].replace("\\", "/").endswith("ggml-vulkan/ggml-vulkan.cpp"):
        continue
    args = entry["arguments"] if "arguments" in entry else shlex.split(entry["command"], posix=False)
    for a in args:
        if not a.startswith("-D"):
            continue
        name, _, value = a[2:].partition("=")
        # the backend's own feature switches; not the build's (NDEBUG, the library's export macros)
        if name.startswith("GGML_VULKAN"):
            print(f"#define {name} {value}".rstrip())
    break
