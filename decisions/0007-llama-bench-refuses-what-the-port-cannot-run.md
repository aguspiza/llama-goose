# ADR 0007 — llama-bench refuses the tests the port cannot run

- **Date:** 2026-11-30
- **Status:** accepted

## Context

`llama-bench` takes some forty parameters, each with several values, and
runs a test for every combination. Several of them change what the port
does not do yet: KV cache types other than f16, attention without flash
attention (`-fa 0`), the cache off the GPU (`-nkvo 1`), ops not offloaded
(`-nopo 1`), splitting rows or tensors over several GPUs (`-sm row`,
`-sm tensor`, `-mg`, `-ts`, `-dev`), CPU affinity and polling (`-C`,
`--cpu-strict`, `--poll`), NUMA, priorities, `--fit-target`, `-hf`, and
loading a second model (another `-m`, `-ngl`, `-ncmoe`, `-lm`, `-lzm`,
`--repack` or `-ot`) until the port could free a model. Its table prints
each test's parameters next to its speed.

## Decision

`tools/llama_bench` parses every parameter as llama.cpp does (the same
values, errors and usage) and prints them as llama.cpp does, but a test
whose parameters the port cannot run stops the program with
`error: <what> is not supported by this port yet`, before it runs.

One part is done differently and said so in the code: a test at a depth
(`-d`) reads the depth's tokens again for each repetition, where llama.cpp
restores the cache's state from the last test at that depth (the port has
no state saving yet). The depth is not timed, so the results are the same;
the progress lines still say "(cached)" where llama.cpp's do.

## Alternatives discarded

- Running the test anyway with what the port has (f16 for `-ctk q8_0`,
  flash attention for `-fa 0`): the table would print one configuration and
  measure another.
- Leaving those parameters out of the parser: the usage, the errors and the
  table's columns would no longer be llama.cpp's.

## Consequences

Each such parameter becomes supported by removing its line from
`unsupported()` once the port does it. Loading another model was the first:
`model::free` gives back the weights, the mapping and the locked memory, and
the vocabulary starts again from its defaults (keeping the earlier texts its
tables pointed into). `-fa 0` followed, with the transposed V cache (ADR
0014).
