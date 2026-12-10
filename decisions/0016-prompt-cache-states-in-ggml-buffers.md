# ADR 0016 — The prompt cache's states and the checkpoints kept in ggml's CPU buffers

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
loaded. Freeing the entry frees the buffer and the context. The context
checkpoints are kept the same way, one buffer each, and an entry copies its
slot's checkpoints buffer to buffer (`ggml_backend_tensor_copy`). Only the
tokens stay in a slice pool.

The checkpoints first stayed in a slice pool, since a checkpoint holds only
the sliding-window cells or the recurrent state, not every cell. Nemotron 3
Nano 4B outgrew it all the same: its Mamba-2 state is tens of MB, a slot
keeps up to 32 checkpoints, and every cache entry keeps a copy of its
slot's.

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
