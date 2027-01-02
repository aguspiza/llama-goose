# ADR 0037 — DeepSeek-OCR's tile positions are resized as its reference does

- **Date:** 2027-01-02
- **Status:** accepted

## Context

DeepSeek-OCR's CLIP ViT has a table of 257 learned positions: the CLS
token's in row 0, then a 16x16 grid for the patches of a 1024-pixel
overview. A 640-pixel tile gives 10x10 patches, so the grid has to be
resized. The reference (`get_abs_pos` in the model's `deepencoder.py`)
keeps row 0 for the CLS token, views rows 1 to 256 as the 16x16 grid,
resizes it bicubic with antialiasing over its two sides, and puts the CLS
position first again.

llama.cpp's `models/deepseekocr.cpp` (at `UPSTREAM`) does it another way
on every count. It resizes rows 0 to 255, so the CLS row is taken in and
the last patch row left out. It resizes the `[n_embd, 256]` table over the
axes as they lie, not over the grid's sides. It takes the CLS position
from an offset of 256 bytes, which is a quarter of a row into row 0, not a
row. And it appends that position last, while the CLS token is first in
the sequence. The overview needs no resize and is right. So are images of
640 pixels or less, which have no tiles. Every larger image has its tiles
encoded with positions that no input can make right.

## Decision

The port resizes a tile's positions the reference's way. The CLS position
is row 0 and stays first. Rows 1 to 256 are viewed as 16x16, permuted so
that the sides come first, resized with ggml's bicubic, and laid back as
rows ([ADR 0035](0035-the-port-fixes-what-llama-cpp-gets-wrong.md)).

ggml's bicubic has no antialiasing (ggml only has it for bilinear), so the
16-to-10 downscale is not the reference's bit for bit. The rest is.

## Discarded

- **Keep llama.cpp's way**, for byte-for-byte parity: its tiles' features
  are wrong for every image over 640 pixels. The ported version was kept
  for one commit (1c0c783) so that the rest of the encoder could be
  checked byte for byte first.
- **Resample on the host with the reference's antialiased bicubic**, as
  HunyuanOCR's positions are resampled: exact, but it cannot be checked
  here, because the reference needs PyTorch. It would also add an input
  that llama.cpp, fixed the same way as a test, does not have.

## How it was checked

llama.cpp was built with the same change to `deepseekocr.cpp` as a test,
then reverted and rebuilt. Against it, the port gives the same text on
300x1200 (four rows of a tile, also with `-fa off`), on 3000x200 (a row of
nine tiles), on 2875x1500 (a row of two) and on the jpeg (the overview
alone, unchanged). The text improves: on the 2875x1500 diagram it reads
"Column-major" and "Row-major", where llama.cpp as it is gives only the
`ne..` labels. On 300x1200 it reads the subtitle and "Eagle Has Landed"
whole.

## Reported

Reported upstream on 2027-01-02 with the fix above: ggml-org/llama.cpp#36613.
