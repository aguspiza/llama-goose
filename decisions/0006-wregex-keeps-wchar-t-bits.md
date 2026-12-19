# ADR 0006 — The pre-tokenizer's wregex path keeps the bits a wchar_t keeps

- **Date:** 2026-11-30
- **Status:** superseded (2026-12-19): llama.cpp 8f3abefc7 no longer runs
  any pre-tokenizer regex through `std::regex`; its own engine
  (`llama-vocab-regex.cpp`, ported in `llama/vocab_regex.goose`) works on
  whole codepoints on every platform, and so does the port

## Context

llama.cpp runs a pre-tokenizer regex without Unicode categories through
`std::wregex`, on `std::wstring wtext(cpts.begin(), cpts.end())`. On Windows
a `wchar_t` is 16 bits, so a codepoint past U+FFFF loses its high bits there
(U+1F999 becomes U+F999), and the whitespace test that follows sees what is
left. AFMoE's CJK range takes U+F900–U+FAFF, so on Windows llama.cpp splits
" 🦙" into " " and "🦙", and on Linux keeps it whole. The port had Linux's
behaviour, and `llama-tokenize` on this machine gave other tokens for
Trinity.

## Decision

The port does what llama.cpp does on the same platform: on that path it
keeps as many bits of each codepoint (of the text and of the pattern) as a
`wchar_t` has, which `llama/platform` (C, `sizeof(wchar_t)`) tells.

## Alternatives discarded

- Linux's behaviour everywhere: what llama.cpp means to do, but not what it
  does on Windows, where the port is compared and used.
- Windows' behaviour everywhere: wrong against llama.cpp on Linux and macOS.
- Fixing it in llama.cpp first: worth reporting, but the port follows the
  llama.cpp it is compared with.

## Consequences

Tokens match llama.cpp on each platform, including its defect on Windows.
If llama.cpp fixes it, the port drops the truncation in the next sync. The
check lives in a package of its own, so the tokenizer still needs no ggml.
