# ADR 0027 — A sleeping server frees what loading made and loads it again

- **Date:** 2026-12-25
- **Status:** accepted

## Context

With `--sleep-idle-seconds N`, llama-server goes to sleep after N seconds
with nothing to do. It frees the model, its context, the draft model, the
mmproj and the slots. The next request that uses the model loads them all
again (`handle_sleeping_state`, `load_model` with `is_resume`). The port
loaded everything once, in `setup()`, into globals, and had no way to free
the mmproj, the LoRA adapters or the control vector. Three things made a
naive reload leak memory on each cycle:

- The vocabulary appended each load's texts to buffers it never emptied.
  This dates from when its tables were dictionaries keyed by those texts.
- A draft-model worker started again on each wake left its thread's memory
  behind.
- The pages the loading had used stayed committed to the data stacks.

## Options

- Keep the model and free only the context: llama-server frees all of it,
  and the memory it gives back is the point of sleeping.
- Run the whole `setup()` again: it also parses the arguments, renders the
  chat templates and sets the media marker, which llama-server does once
  (`init()` is not called on resume).
- Split the loading out of `setup()` (`load_target`), with a function that
  undoes it (`unload_target`).

## Decision

The loading is split out of `setup()` into `load_target`, and
`unload_target` frees what it made. They take the same steps as
llama-server's `load_model` and `destroy()`. On resume, `load_target` uses
what the first load settled: the context's size and `ctx_shift`. These are
the params llama-server propagates back.

- The vocabulary empties its texts and merges when it loads again. Its
  tables hold ids, and nothing keeps a slice of the old texts (the PEG
  parser and the chat templates copy theirs).
- The draft worker stays. On sleep it gets `Unload`: it frees its model and
  context, gives its pages back, and waits for the next `DraftInit`.
- Each thread calls `trim_memory()` after freeing.
- `/health`, `/props`, `/metrics` and `/models` answer while asleep:
  `/props` (with `is_sleeping`) and `/models` as they were when the server
  went to sleep, as llama-server caches them. The routes that use the
  model (llama-server's `create_response()` without `bypass_sleep`) wake
  the server. A request for a slot also wakes it from the engine loop,
  since a sleeping server has no slots.

## Consequences

- Five sleep and wake cycles keep the same private memory. With Qwen3 0.6B
  it is 74 MiB asleep against about 600 MiB awake, and 11 MiB asleep for
  llama-server. The rest is the port's data stacks: the chat templates, the
  arguments, the server's tables.
- Emptying the vocabulary's texts also stops the startup waste: the
  measuring loads (`fit`) appended the texts once each. Qwen3 0.6B's server
  uses about 140 MiB less once loaded (743 MiB private before, 604 after).
