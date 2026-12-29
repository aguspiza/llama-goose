# ADR 0030 — Builds and test runs skip what has not changed, by fingerprint

- **Date:** 2026-12-29
- **Status:** accepted

## Context

`scripts/test.sh` took about 20 minutes, one step after another: 23
typechecks of `tools/` (15 to 25 s each), 20 test programs built (Goose
writes each one's C, then gcc compiles it, every time) and run, 166 tiny
models among them. Most changes touch one package, and most of that time
went to programs that do not import it, or whose C came out the same.

## Decisions

- `scripts/build.sh` writes down, beside the program's C
  (`link.stamp` in goose build's directory for it), what its last link
  read: the command, the program's C by content, each object and library
  by size and time, and each package's `link-cc.rsp` with the files it
  names; and the executable's size and time. When all of it is the same,
  gcc does not run again. Goose still writes the C (the dry run), which is
  what tells whether it changed.
- `scripts/test.sh` writes down, for each typecheck and test that passes,
  a fingerprint of what it reads (`.test-cache/passed`, not in git): the
  Goose compiler, gcc's version and `scripts/build.sh`; the program and,
  following its imports, each package directory it imports, as git sees
  it (the index, the changes not staged and the untracked files); for a
  test, `tests/data` and the listing of its models. `--quick` skips those
  whose fingerprint has not changed since they passed. A full run checks
  everything, as before, and writes the fingerprints down too.

## Options ruled out

- The dependencies file by file: Goose has no option that lists the files
  a program reads, and `import x from "dir"` makes the whole directory a
  package whose files import each other by name. A directory is the
  smallest unit that is sure to hold everything a package reads; a change
  anywhere in `llama/` re-runs every program that imports it, which is
  most of them, and is right.
- Hashing the objects and libraries by content: they are tens of MB; their
  names already carry a hash of their source (goose build's), and size
  and time say when one was compiled again.
- Running the steps in parallel: also faster, but `scripts/build.sh`
  rewrites the packages' shared `link-cc.rsp` files, which two builds at
  once would race on.

## Consequences

- An input the fingerprint does not see (a model's file changed in place
  with the same size and time, an environment variable a test reads) is
  not noticed by `--quick`; a full run checks it.
- `scripts/test.sh` before a commit stays a full run (AGENTS.md); `--quick`
  is for the runs in between.
