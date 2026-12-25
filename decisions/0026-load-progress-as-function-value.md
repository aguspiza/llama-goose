# ADR 0026 — The loading progress is a function value given to the loader

- **Date:** 2026-12-25
- **Status:** accepted

## Context

A server run by a router tells it how far the loading has gone: llama.cpp
gives its loaders a `progress_callback` (`llama_model_params`,
`mtmd_context_params`). The server's callback reports a sample on its
stdout, throttled to one every 200 ms (`load_progress_callback`). The
port's loaders (`llama/weights.goose`, `gguf::load_tensor_data` for the
mmproj) had no such hook. Goose has no function pointers. A function value
is a compile-time parameter, and the generic function that takes it is
compiled again for each one.

## Options

- A C function pointer that the loader calls, set by the server. The
  pointer would have to reach Goose code: a Goose `export` called back from C
  corrupts its callers in Goose 2026.4.
- The loader puts each sample on a queue, and a thread of the server
  writes them. The thread can be late: its last sample could follow the
  `ready` the main thread writes.
- The loader takes a function value.

## Decision

The loader takes a function value. `model::load_reporting`,
`llama::load_weights`, `mtmd::load_clip_reporting` and
`gguf::load_tensor_data_reporting` take a `Progress: fn(f32)` and call it as
llama.cpp's loaders call their callback. `model::load`, `mtmd::load_clip`
and `gguf::load_tensor_data` are the same functions with a progress that
does nothing, so their callers are unchanged. The server's progress
functions are named per stage (`text_progress`, `spec_progress`,
`mmproj_progress`). The draft model's thread writes its own samples, given
the stages' names in `DraftInit`.

## Consequences

- The server compiles the loaders once more for each of its progress
  functions; the other programs compile them as before.
- A new loader that should report needs a `Progress` parameter down to the
  loop that reads the weights.
