# ADR 0022 — The control vector is added where a layer's output is named

- **Date:** 2026-12-24
- **Status:** accepted

## Context

llama.cpp adds a control vector (`--control-vector`) to a layer's output
with `build_cvec(cur, il)`, written into each architecture's graph: 156
calls in `src/models`. In 150 of them the next line names the result
`l_out` (`cb(cur, "l_out", il)`). The port's builders already name that
tensor through one helper, `l_out(b, t, il)` in `llama/context.goose`,
called at the end of the layers of most architectures.

## Options

- Add the vector inside `l_out`, and handle the architectures that differ
  apart: those that name `l_out` without adding the vector, and those that
  add it to a tensor named otherwise.
- Add a `cvec_apply` call beside every `l_out` call and wherever else
  llama.cpp has `build_cvec`, as llama.cpp writes it.

## Decision

Inside `l_out`, with exceptions.

- One place adds the vector for the architectures that do the obvious
  thing, and no builder ported later can forget it.
- The exceptions are few and named in the code: inkling2 adds none (a
  `Build` flag, `no_cvec`); qwen4exp and hy_v4 add it to their
  hyper-connection residual, which they do not name `l_out` here, with an
  explicit `cvec_apply`. Upstream files that look like exceptions are not:
  bitnet names `l_out` twice and adds the vector before the second, and
  lfm2's graph adds it (only its decision graph, not ported, does not).
- The cost is that a new exception must be found. The check finds it:
  `compare-tiny-completion.sh`'s loop, each of the 166 tiny models given a
  random control vector of its width and layers, against
  `llama-completion` (docs/verification.md). That loop found lfm2 and
  hy_v4 when this was first written.
