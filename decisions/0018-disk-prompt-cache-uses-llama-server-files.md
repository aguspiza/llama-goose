# ADR 0018 — The prompt cache on disk writes llama-server's files, under its names

- **Date:** 2026-12-20
- **Status:** accepted

## Context

llama.cpp 571cefad8 added a prompt cache on disk to llama-server
(`--cache-disk PATH`). A prompt that the RAM cache drops is saved to a file
named `{compat}-{prompt hash}.cache`. The prompt hash is a SHA-256 of the
tokens. `compat` is 16 hex digits of a SHA-256 over these inputs:

- `llama_state_seq_compat_id`, an FNV-1a hash of the state's layout: the
  `llm_arch` value, the RoPE parameters of each layer, and each cache's
  sizes and types;
- the paths, sizes and modification times of the model and mmproj files;
- the draft model, adapters and control vectors.

The server logs the file names, and several servers can share the
directory. A file whose compat id differs is ignored.

The port could have computed its own compat id, which would have been
simpler. Its files would then not be llama-server's, and every log line
that names a file would differ from llama-server's.

## Decision

The port writes the same files, with the same names:

- **Same bytes.** The header, tokens, state and checkpoints are written as
  `server_prompt_cache_disk::save` writes them. The state is already
  llama.cpp's bytes (`llama_state_seq_get_data`).
- **Same layout hash.** `state_seq_compat_id` in `llama/context.goose`
  hashes the same bytes as `llama_io_write_layout`.
- **`llm_arch` values.** The port's `Arch` enum is in a different order, so
  `llm_arch_value` looks the arch's name up in `LLM_ARCH_ORDER`. That table
  lists `llm_arch`'s names in `llama-arch.h`'s order, taken from
  `llama-arch.cpp`. A sync that changes `llama-arch.h` has to regenerate
  it. `context.goose`'s `port-of:` line names `llama-arch.cpp` for this, and
  an arch missing from the table aborts.
- **File times.** They come from `std::filesystem` as libstdc++ reads and
  writes them (`llama/platform/platform.c`). The count is in nanoseconds
  from 2174-01-01. On Windows it is whole seconds, because libstdc++ uses
  `_wstat64` and `_wutime64` there.
- **Lock.** The directory's lock is `common_file_lock`'s: a lock on the
  first byte of `.lock`.

With these, the files, their names and the log lines match llama-server's
byte for byte, and the two servers can share a directory.

## Consequences

- **Not ported:** draft models, LoRA adapters and control vectors. Their
  part of the compat id is written as "none".
- **Images:** a prompt with images is not cached, as in the port's RAM
  cache. A file of llama-server's that holds images is skipped and still
  counts towards the size limit.
- **Metrics:** `/metrics` is not ported, so the disk cache's counters are
  not either.
- **Eviction order on Windows:** files are ordered by when they were last
  used, which has one-second resolution there. Files used within the same
  second can be evicted in either order, depending on when each request
  arrives. This is so in llama-server too.
