# ADR 0008 — llama-imatrix collects in Goose, through an exported callback

- **Date:** 2026-11-30
- **Status:** accepted

## Context

`llama-imatrix` sets an eval callback on the scheduler: ggml calls it
before each node to ask whether the program wants it, splits the graph
there, and calls it again with the node computed. For each matrix product
the callback adds the squares and the values of the activations (`src1`)
into per-tensor sums, and when a count of rows crosses a chunk it saves the
file in the middle of the graph. Goose has no function pointers, so a C
function has to be what ggml calls. Without a GPU the port computed graphs
with ggml's graph allocator, which calls no callback.

The sums are kept in a `std::unordered_map<std::string, Stats>`, and
llama-imatrix prints its warnings (partial data of experts, a tensor with
no preceding layer) while walking that map, so their order is libstdc++'s
hash table order.

A use after free in the port's own C (the thread pool, e229890) had just
shown that bugs live in the C that Goose does not check.

## Decision

- The collector, the saving and the statistics are Goose
  (`tools/imatrix.goose`). The C is a trampoline of a few lines
  (`tools/eval_hook/eval_hook.c`) that ggml calls and that calls the
  Goose `export fn eval_hook_node` (the collector), on the thread that runs the graph.
- Without a GPU, a context made with `cpu_sched` computes through a
  scheduler over the CPU alone, as llama_context does, so that the callback
  is called; other programs keep the graph allocator.
- The map is kept as libstdc++ keeps it: `std::_Hash_bytes` as the hash,
  the bucket counts its `_Prime_rehash_policy` grows to (taken from
  libstdc++ itself), insertion at the head of a bucket or of the list, and
  its rehash. The warnings then come out in llama.cpp's order (84 lines
  with SmallThinker's experts).

- The callback makes nothing on a data stack: its state is in globals, its
  names and messages in global buffers. The C wrapper of an `export fn`
  (Goose 2026.4) calls the function with stack index 0, so when C calls it
  back from inside an `extern` call, its locals are put where the frames
  of the Goose code that called into C keep theirs, and write over them (a
  thread id of `compute_imatrix` came back as the bytes `blk.0.at`). A
  save asked for in the middle of a graph keeps the entries as they stand
  (a snapshot, in globals), and the file is written from it when the graph
  is done, as llama.cpp would have written it then. The generated C shows
  the callback's tree taking `gs_sp` without any `GS(gs_sp + k)`.

## Alternatives discarded

- The collector in C, with Goose reading the sums afterwards: more of the
  port in unchecked C, and the saves in the middle of a graph would need
  the C to copy every sum at that moment for Goose to write later.
- Computing the whole graph and reading the products' inputs afterwards:
  the allocator reuses their memory, so they are gone by then.
- Sorting the entries by name before printing: simpler, but the warnings
  would come out in another order than llama.cpp's.

- Saving from inside the callback, as llama.cpp does: correct only once
  Goose's export wrappers start above the stacks in use; until then it
  corrupted the caller's data.

## Consequences

A change to the callback that puts anything on a data stack (a local
growable array, a `str(...)`) brings the corruption back: the generated C
is what tells. Once the export wrapper is fixed upstream, the saves can be
written from the callback again and the snapshots dropped.

The hash table emulation depends on libstdc++'s policy, which the
reference build (MinGW gcc 15.2) uses; a llama.cpp built with another
standard library prints its warnings in another order. The files are not
affected: they are written in name order.
