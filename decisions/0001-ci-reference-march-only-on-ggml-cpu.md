# ADR 0001 — The CI reference gives -march to ggml-cpu alone

- **Date:** 2026-11-29
- **Status:** accepted

## Context

The Vulkan reference (`llama-cpp-vulkan`, built by `.github/workflows/vulkan.yml`)
cannot be built on this machine, and its CPU part has to give the numbers the
local reference gives, which is built with CMake's default `GGML_NATIVE`. The
runner's CPU is not the local Zen 2, so `-march=native` there means another
CPU. With `-march=znver2` in `CMAKE_C_FLAGS`, ggml-base was built for Zen 2 too:
its `dequantize_row_q8_0` and `quantize_row_q8_0_ref` came out otherwise, and
qwen2.5's text on the CPU (`--no-repack`) differed from the local build's.

## Decision

The workflow configures with `GGML_NATIVE=ON` and replaces the
`-march=native` that ggml-cpu's CMakeLists gives with what it means on the
Zen 2 (`-march=znver2 -mtune=znver2` and the cache sizes, from
`gcc -march=native -###`). Everything else is built for any x86-64, as CMake
builds it locally. Same compiler as the local one: MinGW-Builds gcc 15.2.0.

## Alternatives discarded

- `-march=znver2` for all the code (`CMAKE_C_FLAGS`): changes ggml-base's
  quantization, as above.
- `GGML_NATIVE=OFF` with `GGML_AVX2`, `GGML_FMA`...: other flags than
  `-march=native`, so other code than the local build's.
- A self-hosted runner on this machine: it would expose the machine to the
  workflow, and the reference only needs the same flags, not the same CPU.

## Consequences

The workflow's llama.cpp and the local one agree byte for byte on the CPU
(checked with `--device none --no-repack`), so a GPU difference is the
port's. The reference is tied to this CPU: another machine needs its own
`-march` in the workflow, and a sed on ggml-cpu's CMakeLists that a change
upstream could break (the workflow fails if the replacement is not found).
