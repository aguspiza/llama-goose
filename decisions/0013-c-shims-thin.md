# ADR 0013 — The port's own C is one-call wrappers, the OS and callbacks

- **Date:** 2026-12-05
- **Status:** accepted

## Context

Besides ggml, unchanged, the port has C of its own: the wrappers Goose
needs to call ggml (structs by value, fields through a pointer), and code
that grew there because it was quicker to write next to ggml's API than to
bind it. The weights' placement and reads (`lg_load_weights`, some 400
lines) lived in `llama/shim.c`, with static arrays for the mapping and the
locked memory; a use-after-free there (the threadpool, e229890) was found
late, since Goose checks none of it.

## Decision

The logic goes to Goose, and C keeps three kinds of code:

- one-call wrappers: a field set or read through a pointer, a C string
  made from a Goose slice, a function pointer called (the CPU's extra
  buffer types), an array of tensors passed as ggml takes it;
- the operating system's side: mapping a file, locking memory, direct I/O,
  reading a file at an offset into a tensor (with the copy a device buffer
  needs), threads, processes, sockets, libcurl loaded at run time;
- callbacks C calls back: ggml's log and the scheduler's eval callback,
  libcurl's progress and body ones. A Goose `export` function called from
  C starts at the bottom of the data stack and overwrites its callers'
  locals (the Goose export re-entry bug), so they stay C.

`llama/weights.goose` places and reads the weights (llama.cpp's
`load_tensors` buffers and `load_all_data`) and reads a lazy tensor's
rows ahead; the mapping, the buffers over it and the locks are Goose
globals. `gguf::load_tensor_data` (an mmproj's weights) walks the
context's tensors in Goose; the last response's header is looked up in
Goose (`common/download`). `llama/shim.c` went from 840 lines to 295.

## Discarded

- Leaving the loader in C: it is logic of llama.cpp's, ported, and the C
  around it is where the port's one memory error was.
- Moving the callbacks to Goose: the export re-entry bug makes them
  overwrite the stack they are called from.
- The quantization threads (`llama/quant.c`) in Goose: Goose threads share
  no memory, and llama.cpp's quantize splits one tensor's rows among them.

## Consequences

`scripts/test.sh`, the regression list and the tools give the same output
before and after each move (compared byte for byte against the previous
build, the timings apart). The C that is left changes only where an OS or
a C API does.
