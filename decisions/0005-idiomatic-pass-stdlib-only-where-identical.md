# ADR 0005 — The idiomatic pass uses the stdlib only where it does exactly what llama.cpp does

- **Date:** 2026-11-30
- **Status:** accepted

## Context

The port was written function by function against llama.cpp, with its own
helpers where they were quicker to write than to look up: string search,
hex digits, bit counts, UTF-8, whitespace. After the port, the plan was a
pass for Goose idiom, the stdlib and external packages. Many of the
helpers look like stdlib functions but are not the same: llama.cpp's
whitespace is C's `isspace` (with `\v` and `\f`), the stdlib's `trim` takes
four bytes; its UTF-8 decoders fail or substitute where the WHATWG decoder
of `each_utf8` substitutes otherwise; a code point's hex value is not a
byte's.

## Decision

A helper is replaced by the stdlib's only where the two give the same
result for every input the port passes (checked against the stdlib's
source, not its name). Where they differ, the port's stays, with a comment
saying what llama.cpp function it follows. Copies of one helper are
merged. Each piece is checked as any change: `scripts/test.sh`, then the
regression by stages, the server and the clients.

## Alternatives discarded

- Replacing by name, as the stdlib's functions read the same: output
  parity with llama.cpp is the port's goal, and a whitespace or UTF-8
  difference changes a prompt or a parse without failing a build.
- Changing llama.cpp's behaviour where the stdlib's seems better: the
  port follows llama.cpp, differences are bugs until shown otherwise.
- Leaving the helpers as they are: they hide which code is llama.cpp's
  rules and which is plumbing the stdlib already has.

## Consequences

Some look-alike helpers remain, each saying why. The stdlib's versions
come with their own speed (`popcount`, `ctz`, `find` with a first-byte
test) and their tests.
