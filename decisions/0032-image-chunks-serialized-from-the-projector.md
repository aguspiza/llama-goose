# ADR 0032 — A prompt's images are serialized from the projector, not from mtmd's chunks

- **Date:** 2026-12-30
- **Status:** accepted

## Context

llama-server's slot files and disk prompt cache hold a prompt's images as
`mtmd_input_chunk_save` writes them: for each image chunk, its tokens'
`nx` and `ny`, its position type, `image_idx`, `n_temporal_merge`, its id,
and each entry of its batch (`add_viewsep`, `add_newline`, `lead_pad`,
`suffix_type`, the anyres grid, the preprocessed size, `audio_n_ctx`); no
pixels. The port's mtmd keeps none of that per chunk: a slot's image is a
`Media` (start, tokens, positions, id, preprocessed size, image index).

## Decision

`media_chunk_save` computes the fields from the projector: the tokens'
grid, `MTMD_POS_TYPE_MROPE` and a temporal merge of 2 for Qwen2/2.5/3-VL;
the grid, `MTMD_POS_TYPE_HUNYUANVL` and the image's index for HunyuanVL;
else the tokens' number by 1, the normal type, a merge of 1. A chunk always
has one entry, of the preprocessed size, every flag 0. That is what
llama-server writes for every projector ported here: the files of 14 models
are the same byte for byte (docs/verification.md). `media_chunk_load` reads
any version mtmd reads, and gives up (`Cannot load media chunk from server
tokens state`) on what no model here makes: an audio chunk, a canvas
(MiniCPM-V 4.7) or another position type.

## Options ruled out

- Keeping mtmd's chunk fields in `Media` (or in mtmd's chunks) and writing
  them back: ten fields per entry that are constant for every projector
  ported, kept and copied for nothing. A projector that sets one of them
  (DeepSeek-OCR's `add_viewsep`, DeepSeek 4's `lead_pad`, MiniCPM-V 4.7's
  suffixes) adds it where it is set, with its own comparison.
- Reading the fields from the file into the port's `Media` as they are,
  to write them again unchanged: a prompt mixes images from the file and
  from requests, which need the projector's values anyway.
