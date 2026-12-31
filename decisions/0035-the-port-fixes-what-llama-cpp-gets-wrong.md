# ADR 0035 — The port fixes what llama.cpp gets wrong and adds what it lacks, and says so

- **Date:** 2026-12-31
- **Status:** accepted; supersedes [ADR 0034](0034-ultravox-keeps-llama-cpps-stack-padding.md)

## Context

Until now the target was llama.cpp's output byte for byte, its bugs
included. ADR 0034 kept a bug on purpose: `build_stack` rounds the stacked
frames with `GGML_PAD`, a bit mask that is wrong for strides that are not
powers of two. As a result Ultravox aborts on every input, in llama.cpp and
in the port alike. With most of llama.cpp ported, copying a bug like that
buys nothing: nobody can use the result. Gus decided (2026-12-31) that the
port starts doing better where llama.cpp is wrong, and that it may also add
what llama.cpp does not have.

## Decision

Everything llama.cpp does right is still matched byte for byte. Where
llama.cpp is wrong, the port does it right. Wrong means a bug its own code
shows, a crash, or a result that no input can make right. The difference
is then on purpose and written down three times:

- in the code, at the place that differs;
- in docs/verification.md's "Where the port differs on purpose", with how
  the fix was checked: llama.cpp with the same fix applied as a test, or
  the model's reference implementation;
- in an ADR when the choice is not obvious.

What llama.cpp does not have (a feature, an endpoint, a model it cannot
run) the port may add. It is written down the same way: in README.md as the
port's own, in docs/verification.md's "What the port adds" with how it was
checked (against the model's or the API's reference, since llama.cpp has
nothing to compare with), and in an ADR for its design. An addition leaves
every output llama.cpp gives unchanged: it is off by default, or reached
only where llama.cpp refuses or has nothing.

The weekly sync still compares with llama.cpp. When llama.cpp fixes the
same thing, the entry goes away.

The first case: `build_stack` rounds up with a true ceiling, so Ultravox
works. It was checked against `llama-mtmd-cli` with the same ceiling,
applied as a test and reverted: same text for the mp3 (its threads and
`-t 4`), the 8 s cut and the 45 s WAV.

## Options ruled out

- Keeping llama.cpp's bugs (ADR 0034). The port stays comparable, but
  copies failures that serve no one.
- Matching llama.cpp alone, adding nothing. That keeps the port a copy,
  and its users wait for llama.cpp for things the port could have.
- Fixing without writing it down. A difference nobody can find looks like
  a bug in the port at the next comparison, and the sync cannot tell it
  apart.
