# ADR 0028 — Diffusion models are decoded without memory, through the usual graphs

- **Date:** 2026-12-25
- **Status:** accepted

## Context

llama.cpp's diffusion models (dream, llada, llada-moe, rnd1) have no
memory: `create_memory` makes none for them, so a decode attends only to
the batch's own tokens (`build_attn_inp_no_cache`), and their attention is
not causal. Their graphs are those of qwen2, llama and qwen3moe in all
else. `llama-diffusion-cli` decodes the whole sequence at every step. Other
programs (`llama-simple`) decode them too, each batch on its own. The
port's decode writes every ubatch into its KV cache and reads the cache
back.

## Options

- Decode them with the cache, emptied before each call. The keys read back
  are in the cache's type (F16), not the F32 llama.cpp attends with, so the
  logits differ.
- A graph builder of their own for each of the four, as the T5 encoder
  has: four more copies of graphs the port already has.
- A switch in the graph's build (`Build.no_cache`). The attention
  (`build_kqv`) then takes the batch's keys and values, padded with zeros
  to the mask's width, as llama.cpp's no-cache attention does. The arch
  builders stay as they are.

## Decision

`Build.no_cache` and `context::decode_ubatch_no_cache`. Every decode of a
diffusion model goes there, in any program, with a mask that lets each
token see its sequence's tokens of the ubatch. `decode_no_cache` is the
diffusion program's call: positions from 0, every token an output. The
arch builders take them as qwen2's (dream), llama's (llada) and qwen3moe's
(llada-moe, rnd1). Where llama.cpp loads a tensor but its graph does not
read it (llada's biases and rope factors, dream's output bias), the port
loads it too and leaves it out of the layer.

test-llama-archs' tiny models of these four have no mask token, so
`llama-diffusion-cli` refuses them. They are checked on copies with
`tokenizer.ggml.mask_token_id` added, through both programs' text.

## Consequences

- The context still allocates a KV cache that these models never use.
  Only memory and the context's log lines show it.
- A sliding window without memory aborts as not ported. None of the four
  has one.
