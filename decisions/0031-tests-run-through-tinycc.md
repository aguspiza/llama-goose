# ADR 0031 — Most tests run through TinyCC, not built with gcc

- **Date:** 2026-12-30
- **Status:** accepted

## Context

After a change that reaches a test's C (most changes in `llama/` reach all
of them), `scripts/test.sh` built each test with gcc before running it:
Goose writes the C, and gcc compiles it at `-O1`, up to a minute for the
tests that import the whole of `llama/`. `goose test.goose` instead runs the
program in-process through TinyCC, with no gcc, as goose-prop's tests run.
For the 14 tests that can (all but six), that took 36 s after a change to
`llama/context.goose`, against 188 s built and run with gcc.

## Decision

`scripts/test.sh` runs a test through TinyCC unless it is in its `built`
list, which says why each one is there:

- `arch_logits` and `tokenizer_0` run once per tiny model (166) or test
  vocab: TinyCC would compile the program again each time, and its
  unoptimized code is slower on 166 graphs;
- `ggml_smoke` and `preset` call ggml's C: TinyCC's run builds a DLL for
  each package with C, and ggml-cpu's does not find ggml's symbols (it
  fails to link);
- `net` and `proc` start threads and processes, which a TinyCC run has not.

## Options ruled out

- Building every test with gcc, as before: the slow path after every change.
- TinyCC for all of them: the six above fail to link, or run slower.

## Consequences

- TinyCC is another C compiler: a test can fail under it where gcc
  passes (a float computed another way, say). That shows as a failure, not
  as a pass; the tools and the comparisons with llama.cpp are still built
  with gcc, as the releases are.
- A new test runs through TinyCC unless it is added to `built`.
