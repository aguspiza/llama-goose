# ADR 0024 — A recurrent state per sequence, without rollback snapshots

- **Date:** 2026-12-25
- **Status:** accepted

## Context

Until now the port kept one recurrent state, so a recurrent or hybrid model
held one sequence: the server gave it one slot, and perplexity, imatrix,
batched and parallel refused several sequences. llama.cpp's
`llama_memory_recurrent` has a cell per sequence (`mem_size =
max(1, n_seq_max)`). Each cell holds a state's position, the cell it is
copied from, and its sequences. `find_slot` puts the sequence sets of each
ubatch in consecutive cells, and the graph reads and writes `n_seqs`
states from the head on. It can also keep `n_rs_seq` snapshots per
sequence, so that speculative decoding can roll back (`common_context_can_seq_rm`
then gives `RS`). The ubatches are split by `split_equal`: sequential for a
pure recurrent memory, and for a hybrid unless its attention cache is
unified. With every token an output (embeddings) they are split by
`split_seq`.

## Options

- Keep one sequence: no server slots, and none of the programs' batching.
- Port the cells and the splits, and also the rollback snapshots.
- Port the cells and the splits without the snapshots.
- For a model without attention layers, keep the KV cache's cells as the
  record of positions, as the one-sequence port did; or give it none, as
  `llama_memory_recurrent` has none.

## Decision

The cells and the splits, without snapshots (`n_rs_seq` stays 0, as
llama-server leaves it). With no snapshots, the memory cannot forget a
sequence's last tokens, so `common_context_can_seq_rm` says `FULL`. The
server then does what llama-server does with `FULL`:

- each slot keeps a copy of its state before a draft;
- it makes context checkpoints;
- it shares a prompt between slots exactly: the donor stops its prompt
  where the shared tokens end, and the waiting slot copies the whole
  sequence and its checkpoints.

The state before a draft is kept per slot in a CPU buffer (ADR 0016's
`Blob`), reused while its size is the same.

A model without attention layers has no KV cells. Its positions are its
states', and a batch always fits, as in llama.cpp. When the cells were kept,
`-np 4` without `-kvu` split the context into streams of 256 cells. A
prompt longer than that did not fit there, although llama.cpp takes it.

`split_seq` is ported for batches whose sequences come one after another,
as every program here makes them. A batch where a later token of the
ubatch's sequences comes after another sequence's would be gathered out of
order. The port refuses it ("not ported yet"), since no program here makes
such a batch.

The `RS` snapshots are left for when a program needs them: llama-server
does not ask for them, and the port's outputs match without them
(docs/verification.md).
