# ADR 0025 — The router passes each request on in a thread of its own

- **Date:** 2026-12-25
- **Status:** accepted

## Context

In router mode (no model given), llama-server starts a child server for a
model and passes the requests that name it on to that child
(`server_models::proxy_request`). Each request is proxied in the
`httplib` thread that received it, so a long generation does not hold up
the others. The port's server is laid out differently:

- goose-http's workers are event loops that serve many connections each;
- the engine thread runs the models;
- Goose threads share no memory.

Its HTTP client (`tools/net`) keeps the request in progress in globals,
one request at a time.

## Options

- Proxy in the engine thread: pump every child connection from its loop,
  with a decoder state per connection kept by hand.
- Proxy in the worker that received the request: one blocking call stalls
  every other connection of that worker.
- A thread per proxied request.

## Decision

A thread per proxied request (`proxy_main` in `tools/server.goose`).

- Each Goose thread has its own globals, so each thread has its own
  `net` client state.
- The thread writes the child's response straight into the worker's
  mailbox, the same messages the engine sends for a stream.
- The engine keeps the router's state:
  - the models and their children;
  - the queue of llama-server's scheduler;
  - the requests waiting for a model to come up.
- A thread tells the engine it is done through a flag in C
  (`proc::flag_*`). The engine then joins the thread and counts the
  model's request as finished, which the `--models-max` eviction needs.

The children are the port's own server, started with llama-server's
arguments and environment. The child side of the protocol is ported:

- stdout carries the state commands only (`server_reserve_stdout`);
- the child reports `ready` with its model's info;
- it exits on the router's command, or when its stdin closes.

With `--models-memory-margin`, a child of its own measures each model
(`LLAMA_SERVER_CHILD_ROLE=measure`), one at a time. A load that waits for
its model's measure, or for an idle model to unload, waits in the engine,
which polls the children meanwhile: the other requests wait with it, where
llama-server blocks only the request's thread.

The stream routes: `GET /v1/stream` is passed on by a proxy thread like
any request, though not counted as the model's work, as llama-server does
not count it. `POST /v1/streams/lookup` and `DELETE /v1/stream` ask the
children from the engine, each answer awaited at most 250 ms (llama-server's
`STREAM_LOOKUP_TIMEOUT_MS`), rather than from a thread of their own: a
child answers them from its own engine without decoding, and the router's
other requests wait at most that long per child asked.

Not ported yet:

- the downloads' progress events, and the draft sidecars of `-hf`;
- (`POST` and `DELETE /models` are ported);
- the service socket.
