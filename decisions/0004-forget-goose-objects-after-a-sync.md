# ADR 0004 — Forget goose build's cached objects after a sync

- **Date:** 2026-11-29
- **Status:** accepted, until a Goose release rebuilds C whose headers changed

## Context

goose build caches a package's C objects by the compiled file and the flags,
not by the headers or the files it `#include`s. After a sync changed
`ggml.h`'s `enum ggml_op`, the object of a wrapper that included
`ggml-cpu.cpp` stayed as built before: the CPU backend's `supports_op` took
SCALE for OUT_PROD and crashed, only when the scheduler asked it (layers
offloaded in part). `scripts/build.sh`, which runs goose build's commands
itself, rebuilds an object only when its own source is newer, so it has the
same blind spot.

## Decision

`scripts/sync-upstream.sh --apply` deletes every cached object of the local
packages (`$GOOSE_HOME/build/pkg/local/**/*.o`) after it copies ggml; the
next build makes them again (about 4 minutes). The fix in Goose itself,
dependency files from the compiler hashed into the build's stamp, is
upstream as aardappel/goose#444.

## Alternatives discarded

- Tracking headers in `scripts/build.sh`: it would duplicate in a shell
  script what goose build has to do anyway, and goose build would still be
  wrong.
- Deleting only the objects of the files that changed: which objects a
  header change reaches is what the cache cannot tell; all of them is
  cheap enough once a week.
- Living with it: a stale object fails far from its cause, as a crash or as
  numbers that look like a porting bug.

## Consequences

A sync costs a full rebuild of ggml. Between syncs, an edit to a header the
port's own C includes is still not seen: delete the objects by hand. Once a
Goose release has #444, this ADR is superseded and the deletion can go,
together with `scripts/build.sh`'s own check if it learns the same.
