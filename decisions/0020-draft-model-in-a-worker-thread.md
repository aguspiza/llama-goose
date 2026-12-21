# ADR 0020 — The draft model runs in a worker thread

- **Date:** 2026-12-21
- **Status:** accepted

## Context

With `-md`, llama-server keeps two models, the one it serves and a small
one that drafts tokens for it, each with its own context. The port's
model, context and vocabulary keep their state in module globals
(`llama/context.goose`, `llama/model.goose`, `llama/vocab.goose`, about 120
of them). A second model loaded in the same program would overwrite the
first one's.

## Options

- Run the draft model in a Goose worker thread (`thread_fn`). Goose compiles
  a worker as a separate program with its own copy of every global it uses,
  so the draft model gets its own model, context and vocabulary without
  changing how `llama/` keeps them. The server talks to the worker through
  typed queues: the batches to decode, the drafts to make, the cells to
  remove.
- Swap the globals: save all of `llama/`'s globals to a buffer and load the
  other model's before each call, as the server already swaps each
  request's state (`tools/stash`).
- Turn the globals into fields of the `Context` and `Model` structs.

## Decision

The worker thread.

- It changes nothing in how the model and the context are written: the
  isolation comes from the language, not from a list to keep up to date.
- The swap would need a list of every global of `llama/`, which each
  upstream sync can make incomplete. A global left out would mix the two
  models without any error.
- Moving the globals into structs touches every function of `llama/`, for no
  gain in what the port does.

A worker can copy only flat globals, and two places of `llama/` were not
flat. The vocabulary looked tokens and BPE merges up in dictionaries keyed
by slices of their text. These are now hash tables of ids that compare with
the text. deepseek4's compressor plans were a root struct of lists. They
are now runs of seven global lists. A test program with two Qwen3 0.6B in
two threads, both on Vulkan, gave the same tokens in each.

## Consequences

- The server is compiled with `llama/` twice, once for the worker, so it
  takes longer to build.
- The two models run one after the other, as in llama-server: the worker
  waits on its queue while the server decodes.
- Everything llama-server does to the draft context has to go through the
  queue. That covers removing cells, copying a sequence for prompt sharing,
  the states of the prompt cache and of the slot files, and the
  checkpoints.
