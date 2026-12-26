# ADR 0029 — A download child's progress is written to the router by the C of the downloads

- **Date:** 2026-12-26
- **Status:** accepted

## Context

A router's download child (`POST /models`) tells the router how far each
file is: llama.cpp's `server_download_progress` is a callback the
transfer calls with every piece it receives, and it writes a line to the
router's pipe (one every 100 ms per file at most), and asks whether the
router stopped the download. The port's transfers run in C
(`common/http.c`, over libcurl), and Goose 2026.4 cannot be called back
from C: an exported function called from C corrupts its callers (the same
limit keeps imatrix's and cvector's graph callbacks out).

## Options

- A Goose callback for the transfer: not possible with this Goose.
- The transfer run piece by piece from Goose (a call per chunk, Goose
  writing the progress): libcurl's easy interface gives no such loop
  without its multi interface, and each chunk would cross into Goose.
- The C of the downloads writes the progress itself: Goose gives it the
  router's pipe (the `FILE *` the child reserved for its commands) and the
  line's prefix once, and the transfer's progress function writes the
  lines, throttled as llama.cpp throttles them; the start, the resume
  offset and the end, which Goose's `download_file` knows, are written by
  the same C at its request. The router's stop is a flag in that C, set by
  the child's thread that reads the router's commands, which the progress
  function reads to abort the transfer.

## Decision

The third. The lines are those of `server_notify_download_progress`; the
router reads them as any other command of the child. Outside a download
child no pipe is given, and the downloads report nothing, as before.

## Consequences

- The throttle and the JSON of those lines live in C (`common/http.c`), not
  in the server's Goose; a change to the line's format upstream has to be
  made there.
- Once Goose can be called back from C, the callback can move to
  `tools/server.goose`, with the instance's own progress (the files a
  model's instance pulls while it loads, which still report nothing).
