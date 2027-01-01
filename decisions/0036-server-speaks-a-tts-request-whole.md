# ADR 0036 — The server generates a TTS request's speech whole when the request gets its slot

- **Date:** 2027-01-01
- **Status:** accepted

## Context

llama-server's `/tts` and `/v1/audio/speech` give a request a slot, like a
completion. Then `process_tts_slots` advances the slot one step in each
pass of the server's loop, between the batches of the other slots. A step
is a piece of the prompt through the backbone or a generated frame. The
generator keeps its state per slot (`mtmd_helper_gen_audio`). Several TTS
requests can run at once, interleaved with text generation.

The port's speech generators (Kokoro's, Soprano's and LFM3-Audio's in `mtmd/`, as
`tools/tts` uses them) run a whole utterance in one call. Their state is in
globals, one utterance at a time. Stepping them per slot would need that
state per slot. Goose has no arrays of growable arrays, so it would go in
arenas indexed by slot. It would also need the server's step to call the
generators between batches.

## Decision

A TTS request waits for a free slot, as a completion does. When it has the
slot, the server generates the speech whole on it, in one go, and then
answers. Meanwhile the other slots wait.

The output is llama-server's byte for byte: the same prompt, sampler and
sequence go through the backbone. A stream from llama-server is one chunk
for Kokoro and Soprano too, because their pipelines decode the utterance
only after the last frame (`get_output` after `flush`).

## Consequences

- The slots generating text pause while a speech is generated. Kokoro takes
  about a second for a sentence, Soprano a few. llama-server would
  interleave them.
- Two TTS requests run one after the other, not together.
- LFM3-Audio's generator streams its frames as it goes in llama-server
  (`get_output` returns the audio since the last call, after a WAV header of
  unknown length). Here it sends one chunk with the same bytes in total.
  Stepping per slot is the way to stream it as llama-server does, if that is
  ever needed.

## Discarded

- Stepping the generators per slot now, as llama-server does: it needs the
  generators' state moved into per-slot arenas, and it gives the same bytes.
