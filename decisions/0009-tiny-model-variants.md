# ADR 0009 — Variants of the tiny models for the paths their defaults skip

- **Date:** 2026-12-01
- **Status:** accepted

## Context

The architectures without a small real model are checked on the tiny
models of llama.cpp's `test-llama-archs` alone: random weights, every
optional tensor, and the hyperparameters that test sets for every
architecture. Some of those defaults turn a path off. DeepSeek's sparse
attention (DSA) keeps, for each token, the top k cells its lightning
indexer scores; the tiny models' `attention.indexer.top_k` is 131072, more
than the 84 tokens the test decodes, so every cell is kept and the
attention's logits are those of plain MLA. A port that skipped the
indexer would give the same logits.

## Decision

`scripts/gen-arch-logits.sh` makes variants of the tiny models before it
extracts llama.cpp's logits: a copy of a model with one key changed in
place (`scripts/gguf-set-u32.py`). The first is `deepseek32-topk8-moe.gguf`,
whose indexer keeps 8 cells. The variant is compared as any tiny model
(`tests/data/arch_logits.txt`, `arch_logits_passing.txt`).

## Discarded

- Trusting the tiny model alone: its logits cannot tell a selection from
  none.
- A model of our own making (another converter): the variant has the same
  tensors and keys as llama.cpp's own model, but one value, so a
  difference can only come from the path it turns on.
- Changing `test-llama-archs`: that is llama.cpp's source, which the port
  follows and does not change.
