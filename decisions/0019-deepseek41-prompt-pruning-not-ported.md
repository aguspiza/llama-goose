# ADR 0019 — deepseek41's prompt pruning is not ported

- **Date:** 2026-12-21
- **Status:** accepted

## Context

llama.cpp efa8709c5 prunes rows from deepseek41's prompt processing.
Below we call the last layer that writes its own compressed rows (its kv
source is itself) the pruning layer. After that layer, a ubatch computes
only the tokens that are close enough to their sequence's first output:
the sliding window plus the compressor's lag (`n_swa + n_rs_seq`).

The raw-window cells that the pruned tokens leave stale are masked
(`get_cells_in_pos_range`). The pruning changes logits:

- The kept tokens near the start of the kept range no longer see the
  masked cells.
- Their hidden states change from the next layer on.
- llama.cpp notes that the logits then depend on how the batch is split.

The change is about 440 lines in llama.cpp:

- an input that packs the kept rows;
- a copy of the raw mask with the stale cells masked;
- the K indices of the kept rows;
- views of every per-token tensor at the pruning layer;
- the DSpark target features padded back to every token.

The only deepseek41 model the port can run is test-llama-archs' tiny one.
Its kv source layers are 2 and 4, and it has 6 layers. Only layer 5 comes
after the pruning layer. In that layer, the output token's window is kept
whole, and nothing reads the kept tokens' attention afterwards. So the
output's logits do not change: the case of `tests/arch_logits` that
outputs only the last token gives the same hash with or without pruning.

A real DeepSeek V4.1 is far too large for the machines and the CI runners
that compare (the same reason as for clef, clef2 and nemochonk in
not-ported.txt).

## Decision

The port computes every row in every layer, as before efa8709c5.

## Consequences

- **Tiny model:** the same logits as llama.cpp, which every case of
  `tests/arch_logits` checks.
- **Real model with layers after the pruning layer:** the port's logits
  would differ from llama.cpp's whenever a prompt is longer than the kept
  window. Its prompt processing would also be slower.
- **Porting it later:** it needs a model on which the pruning is visible.
  That would be a tiny model with more than one layer after its pruning
  layer, which test-llama-archs does not make, or a real model.

## Discarded

- **Port it unchecked.** The code would follow llama.cpp's line by line,
  but no comparison could show that it does. A slip in the mask of the
  stale cells would only show up on a model the port cannot run.
- **Edit the tiny model's GGUF to move the pruning layer earlier.** Its
  kv source layers must share a compression ratio, and they don't: layer 2
  compresses at a ratio of 2 and layer 4 at a ratio of 1. Moving the
  candidate source would also take its tensors out of the layers that read
  them. This makes a model that llama.cpp itself does not make, so it would
  not check llama.cpp's own case.
