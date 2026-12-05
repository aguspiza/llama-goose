# ADR 0014 — -fa off stores V transposed, as llama.cpp does

- **Date:** 2026-12-05
- **Status:** accepted (amends ADR 0012, whose `-fa off` it ports)

## Context

ADR 0012 refused `-fa off`: llama.cpp makes the V cache transposed when
flash attention is off from the start (`v_trans`), and the port's cache
was not. The transposed cache is written one value element at a time
(`cpy_v`: `set_rows` of rows one element wide, at indices
`stream * kv_size * width + j * kv_size + cell`), read through a view whose
first dimension is the cells (`get_v`), and given to KQV as it is. When the
layers' value widths differ (gemma-4's two head sizes, a hybrid's recurrent
layers with no heads), every layer's is padded to the widest, with
llama.cpp's warning once per cache. Grok, whose flash attention
`llama_init_from_model` turns off, gets it too. The server's checkpoints
of the sliding-window layers save a transposed layer's values element row
by element row.

mtmd's encoders (the image and audio ones, the TTS generator's) take
`-fa` as well: off, they run their own attention without flash attention,
with F32 masks; the port's run with it always.

## Decision

`-fa off` (and `llama-bench -fa 0`) makes the port's V cache transposed as
llama.cpp's, in `make_cache`, `build_kqv`, the decode's inputs and the
server's checkpoints; the attention without flash attention reads it with
no copy. T5's encoder mask, its cross-attention mask and its cross
attention follow the context's flash attention as llama.cpp's do.
mtmd's image encoder takes `-fa` as llama.cpp's does (its attention
without flash attention: KQ, its softmax, KQV over a contiguous V); the
TTS generator already ran without it, as llama-tts's (which leaves mtmd's
`-fa` at `auto`, off for LFM3-Audio's generator). At first `mtmd_cli`,
`tts` and the server with `--mmproj` refused `-fa off` until the encoder
had it (the same day).

## Discarded

- Allowing `-fa off` everywhere with the encoders kept on flash attention:
  the text model's numbers would be llama.cpp's, the image's or the
  speech's not, with nothing to say so.
- The transposed cache for the other caches with values (MSA's, the
  DeepSeek ones): llama.cpp asserts there that the cache is not transposed,
  and so does the port (MSA's message); MLA's and DeepSeek 4's caches hold
  keys only.

## Consequences

Every program takes `-fa off` and writes llama.cpp's output with it. What
is left is the log: llama.cpp reserves the worst-case graph's compute
buffer when it makes the context, which without flash attention at a
128k context fails to pin host memory and says so; the port allocates
each graph's.
