# ADR 0023 — LoRA pairs are found by the weight's tensor, in the port's mm

- **Date:** 2026-12-24
- **Status:** accepted

## Context

llama.cpp adds a LoRA adapter's product, `scale * B (A x)`, in
`build_lora_mm` and `build_lora_mm_id`. Each looks the weight up in each
applied adapter by the weight tensor's *name*: a string built and hashed
for every product, every graph. The port's builders already make every
weight product through two helpers, `mm` and `mm_id` in
`llama/context.goose`. The applied adapters are an
`std::unordered_map<llama_adapter_lora *, float>`. With more than one
adapter, the order the deltas are added in is the map's, which depends on
the adapters' heap addresses.

## Options

- Look the pair up by name, as llama.cpp does.
- Find each pair's model tensor by name once, when the adapter is loaded
  (`ggml_get_tensor` on the model's context, as `model.get_tensor`), and
  look the pair up by that tensor in the graph: a dictionary keyed by the
  adapter's number and the tensor's address.
- For two adapters or more, reproduce libstdc++'s iteration order, or add
  them in the order given.

## Decision

By the tensor, and in the order given.

- A name and a tensor are the same weight here: the model's weights are
  in one ggml context with unique names, and none of the copies the port
  makes (the rope factors duplicated on the GPU) is a weight LoRA files
  name. An integer key costs nothing while the graph is built.
- The map's order cannot be reproduced: it follows addresses the
  allocator gives. With one adapter, which is the usual case, there is no
  order. With two or more, the sum of their deltas can differ in the last
  bits from llama.cpp's; the text compared so far is the same
  (docs/verification.md).
- The loader writes llama.cpp's warnings and errors, not its INFO lines
  (the metadata dump, the buffer sizes, the count of tensors loaded):
  llama.cpp's programs leave them out at the default verbosity.
