# ADR 0034 — Ultravox keeps llama.cpp's stack padding, and fails as it does

- **Date:** 2026-12-31
- **Status:** superseded by [ADR 0035](0035-the-port-fixes-what-llama-cpp-gets-wrong.md)

## Context

Ultravox's and Voxtral's projectors stack the whisper encoder's frames,
`proj_stack_factor` of them a row (`mtmd_graph::build_stack`). llama.cpp
pads the features to whole rows with `GGML_PAD(total_elements, stride)`.
`GGML_PAD` rounds up with a bit mask, which is right only when the stride
is a power of two. Voxtral's stride is 1280 × 4. A 30 s chunk's 1500 frames
fill whole rows, so the mask leaves the length as it is. Ultravox's stride
is 1280 × 8. Its 1500 frames round to 1 914 880 values, fewer than the
1 920 000 there are. The graph then gives 187 rows where the chunk counts
188, and `llama-mtmd-cli` aborts on every Ultravox input: `encode: expected
output 188 tokens, got 187`, `Invalid number of output tokens`. The code is
the same on llama.cpp's master at the time of writing (2026-12-31).

## Decision

`build_stack` computes the padded length as llama.cpp does, with the bit
mask. `encode_audio` checks the tokens out of the graph against the
chunk's count, as llama.cpp's subcontext does, and aborts with the same
message. Ultravox therefore fails in the port where it fails in llama.cpp.
When the sync brings llama.cpp's fix, the port takes it with the rest.

The rest of Ultravox's graph was checked by a test: with the rounding made
a true ceiling on both sides (llama.cpp's `build_stack` and the port's),
reverted after, `llama-mtmd-cli` and `mtmd_cli` gave the same text for four
inputs.

## Options ruled out

- A true ceiling in the port alone. Ultravox would work in the port and
  not in llama.cpp, so the port's output could not be compared with
  llama.cpp's. The target is llama.cpp's output, and here that output is
  the abort.
- Leaving Ultravox out. Its projector is ported and checked, and it will
  work as soon as llama.cpp's rounding is fixed.
