# ADR 0002 — `-ngl 0` with a GPU keeps the GPU as the model's device

- **Date:** 2026-11-29
- **Status:** accepted

## Context

With a GPU in the registry and `-ngl 0`, the port used to run as on a machine
without one: weights in the CPU's buffers, repacked, and no scheduler.
llama.cpp keeps the GPU as the model's device: the weights go in its host
buffer type (`Vulkan_Host`, no repack), the cache on the CPU, and the graphs
through `ggml_backend_sched`, which offloads the products of large batches
(32 tokens or more) to the GPU (`op_offload`). The texts parted on long
prompts (Qwen3 with 3000 bytes).

## Decision

As llama.cpp: with a GPU found, the model takes it as its device whatever
`-ngl` says, with no layer offloaded at `-ngl 0`, and the context schedules
over the GPU and the CPU.

## Alternatives discarded

- The CPU alone at `-ngl 0` (what it did): simpler, and what a user might
  expect from "no layers offloaded", but other numbers than llama.cpp's,
  which the port is held to.
- An option to choose: llama.cpp has one already (`--device none`), to port
  when needed, not a behaviour of its own.

## Consequences

`-ngl 0` matches llama.cpp on 66 of the 68 models of the regression list.
On a machine with a GPU the CPU's repacked kernels are no longer used unless
there is none; a pure CPU run on such a machine needs `--device none` once
it is ported.
