# ADR 0016 — The prompt cache's states kept in ggml's CPU buffers

- **Date:** 2026-12-10
- **Status:** accepted

## Context

llama-server's prompt cache in RAM (`--cache-ram`, 8192 MiB by default)
keeps the sequence state of each prompt a slot gives up
(`llama_state_seq_get_data`): the keys and values of every cell, hundreds of
MB for a model of a few GB. llama.cpp keeps them in `std::vector`s on the
heap.

Goose has no heap. A program's growable data lives on data stacks, and each
stack reserves 2 GB of address space. The port's first version kept the
states in a `slice_pool<u8>`. On GitHub, minicpm3 4B and Nemotron 3 Nano 4B
aborted with "slice_pool.alloc_copy: pool would outgrow its data stack" by
the third long prompt, below the cache's 8 GiB limit.

## Decision

Each cache entry keeps its state in a ggml CPU buffer of its own: a context
with one I32 tensor of the state's size rounded up to 4 bytes, allocated
from the CPU's default buffer type, written with
`ggml_backend_tensor_set` and read back into a local array when the entry is
loaded. Freeing the entry frees the buffer and the context. The tokens and
the checkpoints stay in slice pools: a checkpoint holds only the
sliding-window cells or the recurrent state, not every cell. A model whose
checkpoints together outgrow 2 GB would need the same move for them.

## Discarded

- **A smaller default limit, below the data stack's 2 GB:** the cache would
  drop entries that llama-server keeps, and the slots and reused tokens
  would differ from llama-server's on any model large enough.
- **A pool per entry, or several data stacks:** each stack reserves 2 GB
  of address space whatever it holds. A pool spread over stacks is the
  allocator the CPU buffer type already is.
- **Files on disk:** a save and a restore would cost a write and a read of
  the state where llama-server copies memory, and the cache's timings would
  depend on the disk.
