# ADR 0015 — Each weight's buffer type chosen by the op llama.cpp's table gives it

- **Date:** 2026-12-05
- **Status:** accepted

## Context

llama.cpp's loader gives each weight a list of buffer types: an offloaded
layer's starts with the GPU's, followed by the CPU list. The CPU list holds
the GPU's host type, the CPU's extra ones (`CPU_REPACK`) and then the CPU's.
The weight goes in the first type whose device runs the op that reads it
(`select_weight_buft`, `weight_buft_supported`). The op comes from
`LLM_TENSOR_INFOS` in `llama-arch.cpp`, a table of 404 tensor kinds and 14
ops, through the enum each architecture's `create_tensor` names.

The port asked this question only of the CPU's extra types, and only for
two hand-kept lists: the weights read by mul_mat and the experts read by
mul_mat_id. A weight of an offloaded layer always went to the GPU, and the
rest to the host type. So mamba's and Jamba's `ssm_a`, which Vulkan cannot
run SSM_SCAN with, stayed on the GPU or in pinned memory, while llama.cpp
moves it to plain CPU memory. llama-fit-params' breakdown therefore
differed for both models.

## Decision

`llama/tensor_info.goose` ports the table as one list of names per op,
generated from `llama-arch.cpp` (LLM_TENSOR_NAMES joined with
LLM_TENSOR_INFOS), with `%d` for a number. `tensor_op` looks a GGUF name
up whole and then without its suffix. A `.bias` gets the loader's rule: add,
or add_id for an experts' weight. `load_weights` walks llama.cpp's list for
every weight, built as `make_cpu_buft_list` and `make_gpu_buft_list` build
it. It asks each device with the same made-up inputs `weight_buft_supported`
builds, and turns the host type into the CPU's under mmap. The tied
output's copy and the rope factors' GPU copies are chosen the same way,
with mul_mat and rope. The two hand lists are gone.

Two names in the table stand for two kinds each, and the architecture
tells them apart. `blk.%d.ssm_a` is read by ssm_scan in mamba, mamba2,
Jamba, Falcon-H1, granite-hybrid, metis16, nemotron-h(-moe) and plamo2, and
by mul in the rest. `blk.%d.indexer_compressor_ape` is added in glm5-next
and read by get_rows in deepseek4. `model::weight_ops` holds both
architecture lists, taken from the `create_tensor` calls.

## Discarded

- **Asking only for the ops whose support varies** (ssm_scan, the
  products): fewer lines, but every other weight would keep going to the
  GPU unasked. A Vulkan build that cannot run one of them, or a weight
  type its get_rows lacks, would then differ from llama.cpp unnoticed.
- **The op beside each `tensor(...)` call in `model.goose`**, as each
  `create_tensor` names its enum: some 1,700 call sites to change.
  llama.cpp's own op for a kind lives in one table anyway, and the name in
  the GGUF is enough to find it everywhere but the two shared names above.
