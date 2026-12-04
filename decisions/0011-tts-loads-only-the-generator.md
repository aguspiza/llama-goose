# ADR 0011 — tts loads only the mmproj's generator

- **Date:** 2026-12-04
- **Status:** accepted

## Context

llama-tts loads the whole mmproj through `mtmd_init_from_file`. LFM3-Audio's
mmproj holds two encoders: the audio input one (`lfm3a`, a conformer that
turns speech into embeddings, for speech recognition) and the generator
(`lfm3a_gen`: the depthformer and the codec decoder). Text to speech runs
the generator alone; llama.cpp loads the input encoder anyway, warms its
graph up, and logs `init_audio`'s warning that audio input is experimental.

llama.cpp also warms the text model up before the prompt (`common_init`: a
decode of BOS and EOS, then the memory cleared). With the context computing
embeddings, that decode logs the batch allocator's warning that every token
is made an output.

## Decision

`tools/tts` loads the generator's tensors alone (the `a.gen.*` its loader
names) and none of the input encoder, whose graph and preprocessing are not
ported. It prints `init_audio`'s warning when the mmproj has an audio
encoder, since llama-tts prints it for that mmproj whatever the program
does with it.

It does no warmup, as none of the port's programs does: the warmup changes
nothing that is computed after it (the cache is cleared), and the WAV files
are the same bytes. Its warning is the one line of llama-tts's default log
the port does not print; the comparison drops it.

## Discarded

- Loading the input encoder's tensors without its graph: memory taken for
  nothing the program runs, to match a log line the port gets right without
  it.
- Running the warmup decode for its warning: a decode of two tokens over the
  whole context for a line of log, and the other programs' logs would then
  differ from tts's on the same point.

## Consequences

`tools/tts` takes less memory than llama-tts: the input encoder's weights
and its compute buffer. Porting audio input
(`mtmd-audio.cpp`'s preprocessing, `models/lfm3a.cpp`) would load the
encoder the same way llama.cpp does.
