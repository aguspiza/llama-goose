# ADR 0010 — --fit measures the model before it is loaded

- **Date:** 2026-12-02
- **Status:** accepted

## Context

llama.cpp's `--fit` (`common_fit_params`, called by `common_fit_apply`
before `common_model_load`) picks three things: the context size, the
layers on the GPU (`-ngl`) and, for a MoE model, the tensors left in host
memory (`-ot`). Each step loads the model and a context with `no_alloc`
(the weights placed in buffers of no memory, nothing read) and reads the
memory each device would take; the search loads them again for each
number of layers it tries. `llama-fit-params` prints what it picks.

The port's `--fit` used to run after the model was loaded: it projected
the host memory from the weights already placed and could only cut the
context. `-ngl` and `-ot` change how the weights are placed, so they have
to be known before the load.

## Decision

`fit::apply` runs before `model::load`, as `common_fit_apply` does. Each
measure loads the model with `model::no_alloc` (`llama/weights.goose`'s `load_weights` places
every tensor as for a real load, gives each buffer type a buffer of no
memory and returns the sizes; nothing is read) and measures a context
with `context::measure`: the cache's tensors in buffers of no memory, and
the scheduler's `reserve_size` of the worst-case graph on each backend.
The search is `common_params_fit_impl`'s, for the one GPU the port
offloads to.

The server and imatrix size their context from the model: the port keeps
one sequence in a recurrent model's or T5's cache, where llama.cpp keeps
several. They load the model once measured (`fit::load_measured`) to know
that before they fit.

## Discarded

- Fitting after the load, and loading again when `-ngl` or `-ot` change:
  the weights read twice, and the measures of llama.cpp's search (logged
  at `-lv 4`) not reproduced.
- Sizes computed from the GGUF alone, without placing the tensors: the
  placement rules (the CPU's repacked buffer types, the GPU's host buffer
  type, a tied output's copy) would be written twice, once in `load.c` and
  once for the fit; `no_alloc` uses the loader's, as llama.cpp does.
- For the server and imatrix, telling a recurrent model by its
  architecture's name: hybrid models decide it layer by layer from their
  hyperparameters, which only the loaded model has.

## Consequences

A program that fits reads the model's metadata and builds its graph once
per measure: about 0.2 s for Qwen3 0.6B when it fits, a few seconds when
the search tries every number of layers, as llama.cpp's takes. With a GPU,
programs now also pick `-ngl` and `-ot` when the model does not fit in
its free memory, as llama.cpp's do.
