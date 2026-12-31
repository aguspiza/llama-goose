# AGENTS.md

How work is done in this port of llama.cpp to Goose. What it is and what is
done is in [README.md](README.md); how each part is checked, in
[docs/verification.md](docs/verification.md).

## Porting a llama.cpp source

- The Goose (or C) file that ports a llama.cpp source names it on a
  `// port-of:` line, with a note in parentheses when it ports only part of
  it: `// port-of: common/chat.cpp (format_single)`. A header counts as ported
  with its `.c` or `.cpp`.
- Porting more of a source into a file that already exists counts too: add
  the source to that file's `port-of:` line in the same change.
- Every source that is not ported is in [not-ported.txt](not-ported.txt), with
  why (not ported yet, replaced by something here, not needed). Porting one
  means moving it from there to a `port-of:` line.
- `scripts/check-port-of.sh`, part of `scripts/test.sh`, fails when a source
  of `src/`, `common/`, `tools/` or `include/` at the commit in `UPSTREAM` is in
  neither, when it is in both, or when either names a file llama.cpp does not
  have. The weekly sync (`scripts/sync-upstream.sh`) relies on these lines to
  say which upstream changes have to be converted again, so a missing one
  hides an upstream fix.

## Writing the Goose

- The idiomatic Goose for the job, unless it costs performance (measured,
  not guessed; then say so in a comment): a `match` over an enum or a set
  of values, not a chain of `if x.kind == ... else if x.kind == ...`; the
  standard library before hand-written loops; types that say what a value
  is. The C++ it ports is the reference for behaviour, not for style.

## Checking a change

- The target is llama.cpp's output byte for byte: the same text, logits, JSON
  and log lines, from the same arguments. A difference is a bug here until
  shown otherwise; the few known ones are written down in
  docs/verification.md with their reason.
- Where llama.cpp is wrong (a bug its own code shows, a crash, a result no
  input can make right), the port does it right, on purpose and written
  down: a comment where it differs, an entry in docs/verification.md's
  "Where the port differs on purpose" with how it was checked (llama.cpp
  with the same fix as a test, or the model's reference implementation),
  and an ADR when the choice is not obvious
  ([ADR 0035](decisions/0035-the-port-fixes-what-llama-cpp-gets-wrong.md)).
- What llama.cpp does not have, the port may add, written down the same
  way: in README.md as the port's own, in docs/verification.md's "What the
  port adds" with how it was checked (the model's or the API's reference),
  an ADR for the design. It leaves every output llama.cpp does give as it
  is: an addition is off, or unreachable, where llama.cpp has an answer.
- Regressions over many models go in stages: one model, then 10, then the
  rest, each run in its own temporary directory.
- Fix the root cause. A workaround is only a test to learn something: say so,
  keep a backup, and revert it.
- `scripts/test.sh` passes before a commit.
- `ggml/` holds llama.cpp's ggml as it is at the commit in `UPSTREAM`, and
  the `.goose` and `.build` files that bind and build it, nothing else: the
  port's own C, the wrappers that `#include` ggml's sources and the files
  generated for its build go in `llama/` (`llama/ggml_build`,
  `llama/ggml_shim`). `scripts/check-ggml.sh`, part of `scripts/test.sh`,
  checks it.

## Finding where a difference starts

What found the differences so far, roughly from the cheapest step to the
most specific:

- The text first: `scripts/compare-completion.sh` (stdout against
  `llama-completion`, the same arguments), then narrowing by the arguments:
  `-ngl`, `-ub`, `-fa`, the prompt's length, `-t`. Run each side twice to
  rule out a nondeterminism.
- The graph and where each node runs: `GGML_SCHED_DEBUG=2` on both sides
  (ggml's scheduler, so with a GPU in the registry) prints every node with
  its op, sizes, backend and inputs. Align the two lists by op (Python's
  `difflib`) before comparing backends: a node more or less on one side
  shifts all the rest.
- The values: `llama-eval-callback` (built by the Vulkan workflow) against
  `LLAMA_GOOSE_TRACE_NODES=1`, compared by `scripts/compare-node-sums.py`,
  which names the first node whose sum differs. `LLAMA_GOOSE_TRACE=1`
  sums layer 0's tensors on the CPU alone.
- A compute buffer of another size with the same graph: ggml-alloc's
  trace (`AT_PRINTF` in `ggml/src/ggml-alloc.c` to stderr, as a test on
  both sides, on llama.cpp's CPU build, reverted after) lists each
  allocation, reuse and free; compared without the names (the port's
  inputs are `leaf_N`), the first one apart names the node. An `add`
  whose operands are the other way round was the cause twice: the same
  sum, but the memory of its first operand reused.
- `ggml/` itself: `scripts/check-ggml.sh` names any file there that is not
  llama.cpp's at `UPSTREAM`, byte for byte, nor a `.goose` or `.build`.
- The build, when the same code gives other numbers: compare the compile
  commands (`compile_commands.json` of a CMake build) and, function by
  function, the disassembly (`objdump -d --disassemble=<symbol>`). A flag
  that reaches more of the code than CMake gives it (`-march` for ggml-base
  too) is enough to change a quantization.
- A crash in ggml's C: gdb, on ggml built with `-g` as a test (its
  `.build` flags, reverted after). goose build caches a package's objects
  by the compiled file alone, not its headers: after ggml's headers change,
  delete them (`find "${GOOSE_HOME:-$HOME/.goose}/build/pkg/local" -name '*.o' -delete`), as
  `scripts/sync-upstream.sh` does. The Goose side has no `#line` yet, so
  gdb shows the generated C's names (`context_build_graph_g7_2359`).
- ggml-vulkan's switches (`GGML_VK_DISABLE_FUSION` and the other
  `GGML_VK_*`) rule out a GPU path quickly.

## Builds on other compilers and systems

What this machine cannot build or run is built and tested by GitHub
Actions: `.github/workflows/vulkan.yml` (llama.cpp's Vulkan reference, its
shaders and `llama-eval-callback`), `release.yml` (the release builds and
the Linux checks). A change to a dependency is tested the same way, with
its own workflow on a fork.

## Writing it down

- A decision the code does not explain (a trade-off, a deviation from the
  obvious, an approach ruled out) gets an ADR in `decisions/`, numbered,
  with what was discarded and why.

- A change to what is ported updates its row in README.md ("What is missing",
  "What is ported", "Programs") and docs/verification.md: what it does and how
  it was compared, with the results.
- No local paths, user names or machine details in the repository: commits,
  docs, scripts and comments refer to files relative to the repository or to
  `../llama.cpp`.
