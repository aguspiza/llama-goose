# ADR 0033 — Gemma 4's audio graph keeps the stream's state, at zero

- **Date:** 2026-12-30
- **Status:** accepted

## Context

llama.cpp builds one graph for Gemma 4's audio conformer (`gemma4a`), for
a whole clip and for its realtime stream (`mtmd_audio_stream`). The graph
takes the stream's state as inputs: the position reached, the last frame
of each subsampling convolution, the last 12 keys and values of each
block's attention and the last 4 inputs of each depthwise convolution
(`list_gemma4a_state_slots`). It also computes the next state as outputs,
which it expands before the embeddings. Without a stream the state inputs
are zero: a cold start. The port has no audio stream (the realtime API is
not ported).

## Decision

`build_gemma4a` builds the same graph: the `state_in_*` inputs, set to
zero (`gemma4a_inputs`), and the `state_out_*` nodes, computed and not
read. The mask still counts no cached position. With the same graph, the
1556 nodes can be set against `llama-mtmd-cli`'s `MTMD_DEBUG_GRAPH` log one
by one, and that is how the one difference was found (the FFN's SiLU).
The compute buffer is planned from the same nodes as llama.cpp's.

## Options ruled out

- A graph without the state. A zero-width concat, a zero pad in place of
  the state's frame, and no `state_out_*` nodes give the same embeddings
  with fewer nodes. But the node lists would no longer line up
  with llama.cpp's. The buffer sizes would differ too, and a later port of
  the stream would have to put the state back.
