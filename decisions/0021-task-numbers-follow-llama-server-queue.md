# ADR 0021 — Task numbers follow llama-server's task queue

- **Date:** 2026-12-23
- **Status:** accepted

## Context

`GET /slots` shows each slot's task number (`id_task`), and the server's
log lines name tasks by number too. llama-server takes every number from
one counter, `server_queue::get_new_id`, and not only for requests: an
embeddings request takes one for each input, a slot action, a control and a
`GET /slots` take one, each step posts a `NEXT_RESPONSE` task while a slot
is at work, and a reader whose task fails, or whose client leaves, posts a
`CANCEL` for each of its tasks. Before this change the port numbered only
the requests that were given a slot, so its numbers drifted from
llama-server's after the first step.

## Options

- Count as llama-server's queue does: a number for each of those tasks, at
  the point where llama-server takes it. The steps and the cancels have no
  task in the port, so they only advance the counter.
- Keep the port's own numbering and leave `id_task` out of the comparison.
- For an embeddings request whose input fails, run it as llama-server does:
  launch its tasks, let the one that fails do so in its step, cancel the
  others in the step after, and number each of those steps.

## Decision

Count as llama-server's queue does, everywhere but in the steps of an
embeddings request that fails.

- `id_task` is part of `GET /slots`' response, and the target is
  llama-server's response byte for byte. A count that only advances costs
  nothing at run time.
- The comparison needs the same order of checks as `launch_slot_with_task`,
  so `start` now picks the slot and updates the prompt cache before it
  checks the tokens and makes the sampler. That order also gives
  llama-server's error when a request has both invalid tokens and invalid
  parameters.
- The port refuses an embeddings request that would fail before it
  launches any of its tasks (`route_embeddings`). Running it as
  llama-server does would mean launching tasks only to cancel some of them
  halfway, for one counter after a failed request. The port numbers that
  request's tasks and their cancels, not the steps between them. The
  difference is listed in docs/verification.md.

Numbers match only with one request at a time. With requests at the same
time, llama-server's depend on when each arrives against its steps, and so
do the port's.
