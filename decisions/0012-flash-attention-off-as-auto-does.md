# ADR 0012 — Flash attention turned off as -fa auto does, -fa off refused

- **Date:** 2026-12-05
- **Status:** accepted; its refusal of `-fa off` superseded by ADR 0014;
  its untransposed cache after `auto` turns flash attention off superseded
  by llama.cpp 8f3abefc7, which makes the cache again with V transposed

## Context

llama.cpp's `-fa` takes `on`, `off` and `auto`, the default. With `auto`,
`resolve_fused_ops` reserves a graph of one token per sequence, lets the
scheduler split it, and turns flash attention off for the context when the
flash attention of a layer goes to another device than the layer's: with
Vulkan and some layers left on the CPU (`-ngl N`), the CPU layers'
attention is scheduled on the GPU, so it is off. Without flash attention
the attention is the unfused one (`build_attn_mha`: KQ, its softmax, KQV)
and the masks are F32.

The V cache's layout depends on when it is decided. llama.cpp stores V
transposed when flash attention is off from the start (`-fa off`:
`v_trans`), so that KQV reads it as it is. With `auto` it makes the cache
before resolving it, while flash attention still counts as on: turned off
then, the cache stays untransposed, and `build_attn_mha` transposes V into
a contiguous copy in the graph (`v_cont`).

The port had flash attention always on, and took `-fa off` without doing
it; tools/tts with `-ngl 10` wrote another WAV than llama-tts.

## Decision

`context::init` resolves `auto` as `resolve_fused_ops` does (the same probe
graph, `ggml_backend_sched_split_graph`, the node's backend against its
layer's device, the same warnings), and the attention without flash
attention is the port's `build_attn_mha_no_fa`, which grok already used,
over the untransposed cache. `-fa on` keeps it on. `-fa off` is refused as
not ported: its transposed cache is not.

## Discarded

- `-fa off` over the untransposed cache, transposed in the graph: the
  values KQV reads are the same, but on Vulkan the product of the
  contiguous copy is not the product of the transposed cache's view
  (LFM3-Audio's speech parted after a few frames).
- The transposed cache now: another `set_rows` over a transposed view for
  its writes, another view for its reads, in the cache code of every
  architecture and in measure, for an option that is not the default.
- Keeping flash attention on: the numbers of partial offload, the default
  with a model larger than the GPU, differ from llama.cpp's.

## Since llama.cpp 8f3abefc7

`sched_reserve` makes the memory again, still empty, with V transposed when
`auto` turns flash attention off, as `-fa off` lays it out. `context::init`
and `measure` do the same (`remake_cache_v_trans`), so that the attention
over partial offload is `-fa off`'s and `--fit` measures that cache.

## Consequences

Partial offload computes what llama.cpp's does. `-fa off`, and
`llama-bench -fa 0` (ADR 0007), wait for the transposed V cache.
