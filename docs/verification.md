# How llama.goose is checked against llama.cpp

Every part of the port is compared with what llama.cpp makes of the same
input: the same tokens, the same grammar text, the same bytes of generated
text. This page keeps the notes on each part; the [README](../README.md)
has the summary.

## Where the port differs on purpose

Where llama.cpp is wrong, the port does it right
([ADR 0035](../decisions/0035-the-port-fixes-what-llama-cpp-gets-wrong.md)):

| What | llama.cpp at `UPSTREAM` | The port | Checked |
|---|---|---|---|
| Ultravox's audio (`build_stack`) | `GGML_PAD` rounds the stacked frames with a bit mask, wrong for Ultravox's stride of 10240: 187 rows where the chunk counts 188, and `llama-mtmd-cli` aborts on every input (`Invalid number of output tokens`); reported as [ggml-org/llama.cpp#36403](https://github.com/ggml-org/llama.cpp/issues/36403) | rounds up truly | `llama-mtmd-cli` with the same rounding as a test (reverted): the same text for the mp3 (its threads, `-t 4`), the 8 s cut and the 45 s WAV |
| PLM's attention (`models/plm.cpp`) | V goes to `build_attn` as `{n_embd_head_v * n_head, n_tokens}`, which the KV cache's `cpy_v` reads as `n_tokens` heads of one token: with flash attention (the default, `auto`) `ggml_set_rows` aborts loading the model, on every input; `-fa off` copies it right; reported as [ggml-org/llama.cpp#36489](https://github.com/ggml-org/llama.cpp/issues/36489) | V by head, `{n_embd_head_v, n_head, n_tokens}`, as MiniCPM3's | llama.cpp with the same V as a test (reverted), on the CPU: `compare-completion.sh` the same for three prompts, AGENTS.md (7 KB) and a seed, `compare-server.sh` all the same, perplexity (`-c 128 --chunks 4`, with `-fa off` and `-b 128` too) the same; llama.cpp as it is with `-fa off`: the same text on the CPU and on Vulkan (`-ngl 99`, `-ngl 10`), the server all the same. The regressions over 68 models now give PLM's text where llama.cpp aborts: a difference on purpose |
| DeepSeek-OCR's tile positions (`models/deepseekocr.cpp`) | the CLIP's learned positions resized for a 640-pixel tile from rows 0 to 255 (the CLS row in, the last patch row out), over the `[n_embd, 256]` table's axes as they lie, the CLS one from a 256-byte offset and put last: wrong for every image over 640 pixels | the reference's `get_abs_pos`: the CLS row first, rows 1..256 as a 16x16 grid resized bicubic over its sides (ggml's bicubic, without the reference's antialiasing) ([ADR 0037](../decisions/0037-deepseek-ocr-tile-positions-as-the-reference.md)) | `llama-mtmd-cli` with the same resize as a test (reverted): the same text on 300x1200 (with `-fa off` too), 3000x200, 2875x1500 and the jpeg; the 2875x1500 diagram's text reads its "Column-major" and "Row-major", which llama.cpp as it is misses |

## What the port adds

What llama.cpp does not have, the port may add ([ADR
0035](../decisions/0035-the-port-fixes-what-llama-cpp-gets-wrong.md)), each
checked against its own reference. None yet.

## Status in detail

| Part | State | Checked against llama.cpp |
|---|---|---|
| ggml (C, CPU backend) | built by `goose build`, unchanged | `tests/ggml_smoke` |
| Unicode, pre-tokenizer splits | ported | `tests/unicode` (llama.cpp's test-unicode): every type's split of 3864 texts byte for byte as llama.cpp's, see [The pre-tokenizers](#the-pre-tokenizers) |
| SPM and BPE tokenizers | ported | all 15 SPM/BPE test vocabs give identical tokens (`tests/tokenizer_0`); `tools/tokenize` on the 68 models of the regression list |
| UGM, RWKV, PLaMo2 and PLaMo3 tokenizers | ported | through `tools/simple` with T5, RWKV and PLaMo 2 and 3 models |
| WPM tokenizer | ported | `tools/tokenize` on bge-small-en-v1.5 and nomic-embed-text-v1.5: 11 texts (accents, case, punctuation, CJK, emoji, a word with no tokens, ligatures, the special tokens) each with and without special tokens and BOS, ids and pieces: 66 the same |
| model loading, KV cache (unified for several sequences, as `-kvu`, or a stream per sequence), recurrent states, decode; T5's encoder | ported for 65 architectures (see [Architectures](../README.md#architectures)); a recurrent state per sequence; T5 holds one sequence | `tools/simple`, `tools/perplexity`, `tools/batched`, `tools/parallel` |
| other architectures | not yet (see [Architectures](../README.md#architectures)) | |
| sampling: penalties, DRY, top-k, typical, top-p, min-p, XTC, top-n-sigma, temperature (dynamic too), mirostat 1 and 2, adaptive-p, infill, greedy, dist; the model's recommended settings | ported | `tools/completion` |
| GBNF grammars: the parser, the engine, constrained sampling (rejection sampling, as common_sampler) | ported | `tests/grammar`: the 526 cases of `test-grammar-parser.cpp` and `test-grammar-integration.cpp`; `tools/completion --grammar` |
| JSON schema to grammar | ported | `tests/json_schema`: the 87 cases of `test-json-schema-to-grammar.cpp`, the same grammar text; `tools/completion -j`/`-jf` |
| lazy grammars (word, token and regex triggers) | ported | through the tool call grammars below; the regex triggers by `tests/trigger_regex` and `scripts/compare-triggers.py` |
| built-in chat templates (`llama_chat_apply_template`, 54 of them, and their detection from a Jinja source) | ported | `tests/chat_template`, `tools/simple_chat` |
| Jinja engine (`common/jinja`: lexer, parser, runtime, builtins, input marks as a bitmask, caps) | ported | `tests/jinja`: all 539 cases of `test-jinja.cpp` (the TTS normalization's with its test dictionaries), and its caps, stats, string-parts, custom-mark, `value_mark_input` and dictionary-search checks |
| Jinja chat templates (`common_chat_templates_init`/`apply`, the prompt) | ported | `tests/chat_template`, `tools/completion --jinja` |
| PEG parsers (`common/peg-parser`) | ported | `tests/peg`: test-gbnf-generation's cases and parse cases of test-basic |
| tool call and reasoning parsers: the differential autoparser, the 24 dedicated handlers of `common/parsers`, their grammars and triggers, and the output parsed back into a message | ported | `tests/autoparser`: llama.cpp's analysis of all 87 templates of `models/templates`; `tests/chat_peg`: all 648 cases of test-chat.cpp's `test_template_output_peg_parsers` (prompt and the mark of each of its parts, grammar, triggers, and the messages of whole and cut outputs), and its `test_inkling2_media_blocks` and `test_media_marker_marks` |
| `llama-completion`: text, conversation (`-cnv`, the default with a chat template), interactive, reverse prompts, the console's colors, session files (`--prompt-cache`, `--prompt-cache-all`, `--prompt-cache-ro`) | ported | `tools/completion`; the session files with `scripts/compare-prompt-cache.sh` ([below](#session-files---prompt-cache)) |
| a context's state (`llama_state_*`: all of it or a sequence's, in memory or in a file; the KV, sliding-window, recurrent and hybrid memories) | ported; not the indexer, compressed and sparse caches (DSA, DeepSeek 4, MiniMax-M3, GLM-5-Next, Qwen4-exp) | the same bytes on 135 tiny models of `test-llama-archs` ([below](#architectures-by-test-llama-archs-tiny-models)), through `--prompt-cache` and through the server's slot files ([below](#slot-files---slot-save-path)) |
| `llama-server`: `/completion`, `/v1/completions`, `/v1/chat/completions` (tools, reasoning, `response_format`, streaming), `/apply-template`, `/tokenize`, `/detokenize`, `/props`, `/models`, `/health`; the prompt cache | ported, with llama-server's 4 slots in one KV cache (`-np` for another number): the requests of the slots at work are decoded together, a batch at a time, a client that leaves stops its generation, and `/health` and CORS preflights are answered meanwhile; except a cache split per slot, embeddings, rerank, infill, token probabilities, multimodal, the web UI and the other APIs (Anthropic, Responses) | `scripts/compare-server.sh`: 31 requests and ten chats through the prompt cache, the same responses, slots included, on 67 of the 68 models of the regression list (PLM is the other) |
| `llama-cli`: the chat over a server it starts (or `--server-base`), with reasoning shown apart, `/regen`, `/clear`, `/read`, `/glob`, Ctrl+C to stop a reply, images and audio (`--image`, `--audio`, `/image`, `/audio`) | ported; `/video` too, which the port's server never offers; the server runs as a child process, not a thread (Goose threads cannot hold the vocab's and Jinja's slices) | `tools/cli`, by hand with LFM2.5 and LFM3; with Qwen3-ASR 0.6B, stdout against llama-cli's (the same arguments, output not a terminal): `--audio` with `-st`, `/audio` and its error from standard input, text alone, `--server-base` with trailing slashes, the same but for the build line and the speeds (an extra empty line after "Loading model..." and the missing "Waiting for server..." fixed then) |
| images in `llama-server` (`--mmproj`: `image_url`, `multimodal_data`, `--media-path`) and in `llama-cli` (`--image`, `/image`) | ported for SigLIP with the gemma3 and idefics3 projectors, http(s) URLs too; not audio, video | [below](#images---mmproj) |
| downloads (`common/download`: `-hf`, `-hff`, `-hft`, `--offline`, into the Hugging Face cache) | ported, through libcurl loaded at run time; not `-mu`, Docker, the cache's lock files | [below](#downloads--hf) |
| `--fit` (`common/fit`) and `llama-fit-params`: the context left to the model (no `-c`, as llama.cpp's default) cut, then the GPU's layers (`-ngl`) and a MoE model's tensors left in host memory (`-ot`) picked, to leave `-fitt` MiB of the GPU's free memory (of the host memory's total without one), measured before the model is loaded | ported for one GPU or none; not several devices, a draft model | [below](#--fit) |
| loading the weights: `-lm auto\|none\|mmap\|mlock\|mmap+mlock\|dio`, `-lzm on\|auto\|off`, `--repack`/`-nr`, `-dev`, `-ot`, `-cmoe`, `-ncmoe` and their `LLAMA_ARG_*` variables; the tied output's copy (`TENSOR_DUPLICATED`); the unused tensors left out; each weight's buffer type by the op that reads it (`weight_buft_supported`) | ported; the overrides go to the `CPU` buffer type alone, `-dev` takes `none` or the GPU the port offloads to | [below](#loading-the-weights) |
| `llama-tts`: text to speech (`mtmd`'s audio generation: the model's `tts` template, the generator's depthformer and codec decoder, the ISTFT, the WAV file); a context that computes embeddings (every token output, its hidden state kept) | ported for LFM3-Audio, Kokoro, Soprano, Qwen3-TTS (a speaker file too), tiny-voca, Chatterbox Turbo and Multilingual V3 (a speaker file too), Pocket TTS and Phonon, Reverb-TTS (their voices); not the other speech models, audio input | [below](#toolstts) |
| flash attention: `-fa auto` turned off as llama.cpp's `resolve_fused_ops` turns it off (some layers on the CPU), the unfused attention, `-fa on` | ported; not `-fa off` | [below](#flash-attention) |
| Vulkan (`llama/ggml_build`): the backend built in, its devices, the models offloaded to it, the image encoder | all the layers or some on one GPU; not several GPUs | [below](#vulkan) |
| the argument parser (`common/arg`): llama.cpp's options for each program, their `LLAMA_ARG_*` variables, `-h`, `--completion-bash`, the errors | ported; the options of what is not ported fail; no config files or remote presets | [below](#the-argument-parser) |

## The argument parser

`common/arg` is llama.cpp's `common/arg.cpp`: `arg_opts.goose` holds the
options of `common_params_parser_init` (generated once from it, then kept by
hand), each with its names, value hints, environment variable, the programs
that show it and its help, whose defaults are those of the program's
`common_params`. As in llama.cpp, the environment variables are read first,
then the command line overrides them; a `--` name may be written with `_`.
`-h` prints the options by section, and `--completion-bash` the bash
completion script. The programs set their defaults before parsing, as
llama.cpp's do (`perplexity`'s `-c 512`, `batched`'s prompt, ...).

`-h` gives the same bytes as llama.cpp's program for `completion`,
`perplexity`, `batched`, `parallel`, `mtmd_cli` and the server (all their
options, the cli's 583 lines too, for which there is no llama-cli build to
compare with). At llama.cpp 8f3abefc7 too, with `--moe-cache-fit`,
`--ui-agent` and `--service-sock` (the server's), and imatrix's `--dkl-probe`
and `--probe-chunks`, which fail as not ported. With `completion`, these give the same message and exit
code as `llama-completion`: an unknown argument, a missing value, `-n abc`
and `-c 99999999999` (`stoi`), `--temp x` (`stof`), `--color maybe`,
`--repeat-penalty 0`, `--dry-penalty-last-n -2`, `-ot foo`, `-ot a=GPU`,
no model, and the variables: `LLAMA_ARG_N_PREDICT=abc`,
`LLAMA_ARG_FLASH_ATTN=bad`, `LLAMA_ARG_CONTEXT_SHIFT=maybe`, a variable the
command line overrides (its warning) and `LLAMA_ARG_NO_CONTEXT_SHIFT`. The
programs give the same output as before through it: completion's text
(short and long prompts, samplers, `--samplers`, `--sampling-seq`, `-r`,
`-f`, `-st`, `--jinja`, variables for `-n` and `-c`) on Qwen3, and greedy
with a short and a long prompt on 66 of the 68 models of the regression
list (not PLM and flan-t5, as below), perplexity's, batched's and parallel's on
Qwen3, mtmd_cli's on SmolVLM and gemma-3 4B, and the server's 29 requests
on Qwen3 and the image cases on SmolVLM.

The files the options read (`-f`, `--grammar-file`, `--json-schema-file`,
`--chat-template-file`) are read as llama.cpp's `std::ifstream` reads them,
in text mode on Windows: each `\r\n` as `\n`, nothing from a Ctrl+Z on.
Read byte for byte, a text with `\r\n` line ends gave other tokens, and
perplexity printed 57.7282 for its first chunk of 128 tokens where
llama-perplexity printed 57.4986; it prints 57.4986 now.

The threads' CPU parameters (`-C`, `-Cr`, `--cpu-strict`, `--prio`,
`--poll`, their `-batch` ones and the draft's) are parsed as llama.cpp
parses them (the hex mask, CPU 0 its last bit; a range with either end
left out), the batch's taken from the generation's when `-tb` is not
given, the warning of a mask with fewer CPUs than threads written for each
of the four sets, as postprocess_cpu_params writes it; each context's
threadpool takes them (ggml_threadpool_params_from_cpu_params), the batch
its own one, the other paused, when the two differ (common_threadpools),
and the process its priority (set_process_priority). As in llama.cpp, the
draft model's context takes the main one's, its own only checked.
`--numa` calls ggml_numa_init in the programs that call llama_numa_init.
Compared with llama-completion on Qwen3 0.6B: 17 invalid arguments (hex,
ranges out of bounds or with no dash, priorities, `stoul`/`stoull`, the
draft's, which llama-completion does not take) the same
message, usage and exit code; a mask of 2 CPUs for 4 threads the same four
warnings; masks with and without strict placement, `-Cr`, `--poll 0`,
`--prio 1`, a batch mask, `-t 2 -tb 4` with a range, priority and polling
of its own, `--numa distribute`: the same text. With `--prio 2` the
process runs at a high priority class. llama.cpp's log also writes "llama
threadpool init"; the port does not (its log, block 6). Four threads on two
CPUs with polling are slow in both (each waits spinning for the others).

The differences, all known:

- The options of what is not ported (speculative
  decoding outside the server, devices and RPC, the router
  server, ...) are listed in `-h`, but fail when given, as an invalid value
  named "not ported", where llama.cpp takes them.
- The system config files (`config.ini`, read through `common/preset`) and
  the remote presets of `-hf` repositories are not read.
- `--version` prints the port's build, not llama.cpp's.
- llama.cpp writes its warning about an argument given twice through its
  log, with a time stamp and a level before it and on its own thread, so
  after the other warnings; the port writes it plainly, in order.
- llama.cpp writes its text in Windows text mode (`\r\n`).

## Vulkan

`llama/ggml_build` compiles ggml's Vulkan backend (its sources unchanged) when
`llama/ggml_build/gen` holds the shaders that llama.cpp's build compiles with
glslc (`scripts/fetch-vulkan.sh`, from `.github/workflows/vulkan.yml`), with
the defines CMake gave it, and ggml's registry then registers it, as
llama.cpp's build does with `GGML_USE_VULKAN`. The few Vulkan functions the
backend calls by name are taken from the loader at run time, so the
programs link no Vulkan library. `--list-devices` prints the same devices as
the workflow's llama-completion on the Radeon iGPU here
(`Vulkan0: AMD Radeon(TM) Graphics (16335 MiB, 15518 MiB free)`); the
backend's two `ggml_vulkan:` lines on stderr, which llama.cpp's log keeps
quiet, are the difference.

With a GPU in the registry, the model's layers go to it as llama.cpp's
`load_tensors` places them: the repeating layers and the output layer in
the device's buffer type (`Vulkan0`), the input layer in its host buffer
type (`Vulkan_Host`, pinned memory, first in llama.cpp's CPU list when
there is a GPU), a tied output as a copy on the GPU. A device that cannot
load from a mapping (the iGPU here) reads the weights (`--load-mode none`),
as llama.cpp resolves `auto`. The cache goes on the GPU, and the graphs run
through `ggml_backend_sched` over the GPU's backend and the CPU's, with the
host buffer type for the CPU's part: llama_context's scheduler. Qwen3
0.6B's buffers are llama.cpp's (`Vulkan0` 372.65 MiB, `Vulkan_Host` 121.71
MiB), and its text is the same as the workflow's llama-completion's with
`-ngl 99` (greedy with a short prompt and a 570-token one, and sampling with
a seed), in the same time (4.2 s against 5.0 s, loading included, for 128
tokens after the 570). Greedy, with a short and a 3000-byte prompt, 66 of
the 68 models of the regression list write the same text as
llama-completion's on the GPU with `-ngl 99` (dfm-mimir, hrm_text with 128
layers, then offloaded in part); the others, flan-t5 and PLM, are as on the
CPU. `--context-shift` (`-c 256`, 300 tokens) gives the same text too.

The rope factors (`rope_freqs`, `rope_factors_long`, `rope_factors_short`)
are layer 0's, and every layer reads them: with layer 0 on the CPU and
others offloaded, those get a copy of their own in the GPU's buffer, read
from the same data, as llama.cpp's `TENSOR_DUPLICATED` makes one per buffer
type. Without it the scheduler copied the CPU's tensor into each GPU split
of the graph (four splits for minicpm3 4B with `-ngl 10`, against
llama.cpp's one), and minicpm3 wrote another text in 4 to 7 runs of 12
(ggml-vulkan racing on those copies: `GGML_VK_DISABLE_ASYNC` and the other
switches hid it); now its 12 runs are llama-completion's, as are Phi-3.5's
8, the weights' buffer sizes (minicpm3: `Vulkan0` 482.11 MiB, `Vulkan_Host`
2018.72 MiB) and llama-fit-params' choice for both. 67 of the 68 models
write llama-completion's text with `-ngl 10` (PLM the other).

bitnet multiplies by its token embeddings themselves at the output
(`models/bitnet.cpp`), where the other models with no output weight take a
copy of them (TENSOR_DUPLICATED): the port made the copy for bitnet too, 38
MiB more on the GPU (`Vulkan0` 429.28 MiB against 390.83). It makes none
now; the same text with `-ngl 99`, `10`, `0` and on the CPU, and
llama-fit-params' breakdown.

The graphs' order and inputs are llama.cpp's in three more places, which
changed no value but the compute buffers' sizes: granite's embedding scale
is made in the input's function, before the graph takes the embeddings
(`build_inp_embd`; it came after the first recurrent state's gather); the
recurrent states' `s_copy` views are made once for the graph, not in each
layer (48 inputs of mamba2's GPU split against llama.cpp's 8); and the
values' cells are an input of their own beside the keys'
(`attn_inp_v_idxs`). llama-fit-params' breakdown (`-fitp on`) is the same
for 62 of the 68 models of the regression list (60 before, with bitnet's
copy and mamba2). Not yet: mamba and Jamba, whose `ssm_a` llama.cpp keeps
in CPU memory because Vulkan cannot run SSM_SCAN with it
(`weight_buft_supported`, which the port asks only of the CPU's extra
buffer types), granite-4.0-h's compute buffer, still 1 MiB larger with the
same nodes, splits and inputs, flan-t5 (T5's graphs are not measured), and
plamo-2 and PLM, which llama-fit-params stops on. The same text with
`-ngl 99`, `-ngl 10` and on the CPU alone (67 of 68, PLM the other).

Each weight's buffer type is now chosen as llama.cpp's loader chooses it
([ADR 0015](../decisions/0015-weights-placed-by-the-op-table.md)): the
first of its layer's list (the GPU's for an offloaded layer, then the
GPU's host type, `CPU_REPACK`, the CPU's) whose device runs the op
`LLM_TENSOR_INFOS` gives the weight, asked with `weight_buft_supported`'s
made-up inputs. Before, only the CPU's extra types were asked, and only
of the products. mamba's and Jamba's `ssm_a` now go to CPU memory as
llama.cpp's do, and llama-fit-params' breakdown (`-fitp on`) is the same
for 64 of the 68 models. The other four: granite-4.0-h's compute buffer
(1 MiB), flan-t5 (T5's graphs are not measured), plamo-2 (both stop on
the same assert, whose message names each build's path) and PLM, which
llama.cpp does not load. The same text with `-ngl 99`, `-ngl 10` and on
the CPU alone (67 of 68, PLM the other).

T5's decoder graph is measured and reserved too: before an encode, its
cross-attention reads an encoder output as long as the training context,
as llama.cpp's `build_inp_cross_embd` sizes it. flan-t5's breakdown is
then llama-fit-params' (`Vulkan0 115 6 76`, the host's 7 MiB of compute),
65 of the 68 models; its text is the same with `-ngl 99`, `-ngl 10`,
`-fa off` and on the CPU alone.

granite-4.0-h's compute buffer was 1 MiB larger (1048 against 1047 MiB;
on the CPU 1050 against 1048.88, with `-c 512` 1.5 MiB smaller) with the
same nodes, splits and inputs. ggml-alloc's own trace (`AT_PRINTF`, turned
on as a test on both sides and reverted) put the first allocation apart
at the end of layer 0: the residual sum's operands were the other way
round from granite-hybrid.cpp's (`cur + ffn_inp`), and so were Jamba's
`ffn_inp` (`inpL + cur`). The same values, but ggml-alloc reuses the first
operand's memory for the sum. With both in their file's order,
llama-fit-params' breakdown is the same for granite-4.0-h, Jamba and
Falcon-H1 with `-ngl 99`, `10`, `0` and `-c 512`: 66 of the 68 models,
plamo-2 (the same assert on both sides) and PLM (not loaded by llama.cpp)
the other two. Their text is the same with `-ngl 99`, `-ngl 10` and on the
CPU alone. The CPU's compute buffer, to the hundredth of a MiB
llama.cpp's `sched_reserve` prints with `-lv 4`, is the same for 67 of the
68 models with `-c 4096` (read from the port's allocator as a test, since
reverted; PLM loads on neither side).

The accumulation precision llama.cpp's load_tensors gives some weights'
products (`llama_prec_policy`) is set as there: glm4's `wo` and `ffn_down`
in BF16 or F32, as it has numerical issues with F16 accumulators. On the CPU
nothing changes; on Vulkan, without it, GLM-OCR's 3000-byte prompt went on
with other text. Found with the workflow's `llama-eval-callback` against
the sums of the port's nodes (a test callback of the scheduler, since
reverted): the first node apart was layer 0's `attn_output` product, from
the same inputs.

A buffer type's weights go in as many buffers as its largest one allows
(`ggml_backend_buft_alloc_buffer_n`, as `ggml_backend_alloc_ctx_tensors_from_buft`
does): the Vulkan device here takes no single buffer of a 4B model's 2.6 GB.
A tensor out of a block goes to the layer llama.cpp's `create_tensor` gives
it: the input layer's (`token_embd`, `per_layer_token_embd`, ...) to the CPU,
the repeating ones made with layer 0 (`per_layer_model_proj`, `rope_freqs`,
...) to layer 0's device, the rest (`altup_proj`, ...) to the output
layer's; gemma-3n, gemma-4 and minicpm3 then have llama.cpp's buffers and
text. The server's 29 requests are the same as llama-server's with
`-ngl 99`, on Qwen3 and gemma-3 270M, and on the CPU with `-ngl 0`; so are
llama-parallel's clients (one cache, and a stream each), llama-batched's
sequences and llama-perplexity's.

As llama.cpp resolves its fused ops, attention over a unified cache's rows
(`ggml_flash_attn_ext_rows`) is used when the cache's device runs it:
Vulkan does not, so its several sequences attend to the whole cache with a
dense mask, as llama-server does there. `--fit` fits the context to the
GPU's free memory when the model is offloaded, counting its weights there,
the cache and the compute buffer as the CPU's graph would take it (llama.cpp
measures the GPU's): the context it picks can differ from llama.cpp's
(125952 cells for llama-parallel's 4 streams of Qwen3 here).

With only some of the layers offloaded (`-ngl N`), the last N - 1
repeating layers and the output layer go to the GPU, and the rest stay in
the GPU's host buffer type (no repack), also with `-ngl 0`, as llama.cpp
keeps them when there is a GPU; each layer's cache is on its layer's
device. A layer's norm (`build_norm`'s "norm", with a weight) is set on
that layer's device when the ubatch has fewer than 32 tokens or all is
offloaded, as llama_context's graph callback does: without it the scheduler
gave the norms of Qwen3's CPU layers to the GPU, and split a 3-token prompt
in 169 parts where llama.cpp's splits it in 57. With it, the scheduler's
node by node assignment (`GGML_SCHED_DEBUG=2`) is llama.cpp's, and the text
too: greedy, with a short and a 3000-byte prompt, with `-ngl 10` and with
`-ngl 0` 66 of the 68 models of the regression list write the same text as
the workflow's llama-completion (Qwen3 and qwen2.5 also with `-ngl 1` and
`20`); the others are flan-t5 and PLM, as on the CPU. The recurrent layers have the nodes of llama.cpp's `build_rs` for
their one state: the state set to zero before its first ubatch (`rs_z`), the
rows read, and the extra states (none) copied. They change nothing for one
sequence, but without them the scheduler placed their neighbours otherwise,
and the long prompts of plamo-2 and Falcon-H1 went on with other text.
Since llama.cpp 8f3abefc7 (7b74cb92d) the layers read the state from the
cache: gathered and moved into its cell first, with no rows when it is
already there (every ubatch after the first), and RWKV's shift state is
read before the new one is stored over it.
With `-ngl 10` on Qwen3 and gemma-3 270M, the server's 29 requests are the
same as llama-server's (one chat request, with no limit, goes on for over
3000 tokens in both), and so are llama-parallel's clients (one cache, and a
stream each) and llama-perplexity's chunks; mtmd_cli writes llama-mtmd-cli's
text about an image with SmolVLM 256M and gemma-3 4B.

The workflow's llama.cpp is built as the local reference is (MinGW-Builds'
gcc 15.2.0, ggml-cpu with what `-march=native` is on its Zen 2 and the rest
for any x86-64), so its CPU part can be compared. With `-march=znver2` for
all the code, ggml-base's `dequantize_row_q8_0` and `quantize_row_q8_0_ref`
were compiled otherwise, and qwen2.5's text on the CPU differed from the
local build's with `--no-repack`. Not ported: several GPUs.

The image encoder (`--mmproj`) runs on the GPU too unless
`--no-mmproj-offload`, as mtmd_backends does: the first GPU (else integrated
one), its weights in the device's buffer type, the graph scheduled over it
and the CPU with their default buffer types. mtmd_cli gives the same text
as the workflow's llama-mtmd-cli with SmolVLM and gemma-3 4B, both ways, and
the server's image cases with SmolVLM are as on the CPU (38 of 40, the
other two the `video` modality).

## tools/simple

`tools/simple` is llama.cpp's `examples/simple`. With gemma-3 270M (Q8_0)
and greedy sampling it writes byte for byte the text llama.cpp's
`llama-simple` writes, over 200 generated tokens on four prompts, at the
same speed (77-93 tokens/s on both, on a Ryzen 7 5700U).

The same text needs the same number of threads once the cache holds 512
cells or more (a context of more than 256 tokens): ggml then splits the
attention of a single token over the threads and adds their parts, so the
last bits of the logits depend on how many there are, in llama.cpp too
(`llama-completion -t 4` and `-t 8` part ways after some 270 tokens with
Qwen3 0.6B). `llama-simple` runs on ggml's fixed 4 threads and `tools/simple`
on half the logical CPUs, as `llama-completion` and `llama-server` do, which
is faster; so on a machine where that is not 4, the two write the same text
up to 256 tokens of context, and beyond it with `tools/simple` built for 4
threads. `tools/completion` and `tools/server` take their originals' number
of threads, and write the same at any length.

Checked the same way, all byte for byte over 150 generated tokens and three
prompts each, at llama.cpp's speed: gemma-3 270M (Q8_0), LFM2.5 230M (Q8_0
and Q4_K_M; lfm2 mixes attention with short convolutions that keep a
recurrent state) and MiniCPM5 2B (llama architecture, Q4_K_M).

## tools/completion

`tools/completion` gives the same text as `llama-completion` with these
architectures too (checked with qwen3, gemma2, granitehybrid and phi3, text
and conversation), given the same `-c`: without it llama-completion fits the
context to the free memory (`common/fit`, not ported), and Phi-3.5's rope
factors depend on the context's size.

`tools/completion` is llama.cpp's `llama-completion`. With a fixed seed it
writes the same text as `llama-completion` (eight runs over the three
architectures, with penalties, typical, XTC, dynamic temperature,
top-n-sigma, and the sampling settings a GGUF recommends): the RNG is
`std::mt19937` and the uniform draws follow libstdc++, and a top-k of 128 or
fewer is libstdc++'s `std::partial_sort` (heap select, heap sort), which
leaves equal logits in an order of its own: flan-t5's, every one `-inf`
under a JSON grammar its vocab cannot write, gave another token with the
stable sort the port used before (`tests/sampler` checks it against
`scripts/extract_partial_sort.cpp`'s orders). Beyond 128 (a top-k of 0 or
more than 128, softmax's sort, top-p's sort of all of them) it is
llama.cpp's sort by buckets: 128 buckets of the logit over -10..10,
libstdc++'s `std::sort` (introsort) in each full bucket and
`std::partial_sort` in the last one, with top-p's first try on the best
256 when the candidates are not sorted yet; the port sorted them all
stably before, and the two orders of equal logits put top-p's cut one
candidate apart (Chatterbox's speech, whose top-k is 1000;
`tests/data/partial_sort_buckets.txt`, from the same script's `buckets`,
holds llama.cpp's orders for 14 cases, the logits in one bucket and over
many). In conversation mode
it reads the user's turns from stdin; with the built-in templates (the
default, as in `llama-completion`) and with `--jinja`, three-turn chats on
the three models, in English and Spanish, with and without colors, give
the same bytes as `llama-completion` fed the same lines.
`scripts/compare-completion.sh` runs both and compares (llama.cpp writes
stdout in Windows text mode, `\r\n`, which it reads as `\n`).

`adaptive-p` (`--samplers ...;adaptive_p`, `--adaptive-target`,
`--adaptive-decay`) takes dist's place at the chain's end: it moves each
token's logit by how far its probability is from a target that a moving
average of the tokens drawn adapts, then draws as `std::discrete_distribution`
does; a negative target draws from the distribution as it is. `infill`
keeps the end of the text when the other tokens are not three times as
likely, else merges each token into a likelier one whose text it begins,
and leaves out those under 0.2 and then under 1/(n + 1). Against
`llama-completion` with Qwen3 0.6B and a seed: ten runs of adaptive-p
(targets 0.1 to 0.9, decays 0 to 0.99, a negative target, with penalties,
top-p, min-p and temperature) and of infill (after top-k and top-p, before
temperature, DRY, min-p and adaptive-p), the same text; in the server the
`samplers` list and string, `adaptive_target` and `adaptive_decay` (and
its 0 to 0.99 hard limits, with llama-server's message), the same
responses.

A prompt longer than a ubatch (512 tokens) is decoded in ubatches of 512,
as `llama_decode` splits a batch: one graph over the whole batch gave other
logits (the matrix products sum in another order), and with Qwen3 a
570-token prompt then went on with other text. A ubatch with no output asked
for computes none, as llama_decode's (its last rows are of no token); one
with the last token's before, then dropped, had a graph of other shapes
there. Greedy, with a short prompt
and a 3000-byte one, 66 of the 68 models of the regression list write the
same text as `llama-completion` (the two others are PLM and flan-t5, as
below). An encoder-decoder model's prompt goes through its encoder, the
decoder starting from its start token, as in `llama-completion`: flan-t5
writes its text now (greedy and with a seed, a short prompt, a translation
and an 818-token one with `-ub 1024`, on the CPU and the GPU, with `-fa`
auto, on and off), and a prompt longer than a ubatch stops both with
llama.cpp's `encode` error and exit code 1 (`tools/simple` and
`llama-simple` too). Since 8f3abefc7 a prompt longer than a batch (2048)
aborts llama-completion in `common_batch::get_sub_batch` before the
encoder, and tools/completion aborts there too, through `ggml_abort`
(the same message, its path given as `common/common.cpp`). With it, 67 of the 68 models write the same text with
`-ngl 99`; PLM is the other.

At llama.cpp 8f3abefc7, on GitHub (`regression.yml` with
`scripts/compare-completion.sh`, `-t 4 -c 4096 -n 64 --temp 0 -no-cnv`),
67 of the 68 models write llama-completion's text and end with its exit
status with `-p Hello` and with this repository's AGENTS.md as the prompt
(1500 tokens): gpt2 past its 1024 positions and flan-t5 past a batch abort
on both sides, after the same text. PLM is the other: llama.cpp aborts
loading it, the port fails with an error.

Past the context, with `--context-shift` (`-c 256`, 600 tokens, greedy, 8
threads), `tools/completion` writes the same text as `llama-completion` on
66 of the 68 models of the regression list: a shift drops half the tokens
after `--keep`, moves the rest back, and rotates their keys by the distance
(the K-shift graph, with each architecture's rope; through f32 for the
models whose K norm's weight comes after the rope). The two others: PLM,
which llama.cpp does not load either, and flan-t5, which `tools/completion`
did not run then (its encoder was not called there; it is now). Self-extend (`-gan 4 -gaw
128` and `-gan 2 -gaw 256`, `-c 1024`) gives the same text with Qwen3. The
server's context shift, with the default `n_keep` and `n_discard` and with
others, gives the same responses as llama-server's with Qwen3 and gemma-3
270M, whose sliding-window layers can shift only when their cache is as big
as the base one, as in llama.cpp.

### The prompt cache in RAM (--cache-ram)

`--cache-ram N` (8192 MiB by default, as llama-server's; -1 no limit, 0
none) keeps the prompts slots give up: each one's tokens, its sequence's
state (`llama_state_seq_get_data`) and its checkpoints (`server_prompt_cache`).
A slot picked for a request that keeps less than half of its prompt, the
least recently used one, or one for which the cache holds a better start
(an entry keeping at least a quarter of itself and more of both prompts)
saves its prompt and takes that entry's; the oldest entries go when the
cache is over its size, then over the context's cells at its bytes per
token. After a request takes its slot, the slots at rest are saved too
(`--cache-idle-slots`) and, with the unified KV cache of the default 4
slots, emptied, before the request's prompt is processed: done after it,
the cells a checkpoint restores landed elsewhere in the cache, and gemma-3's
sliding-window attention summed them in another order.
`scripts/compare-server.sh` starts both servers with their defaults (the
cache on) and runs `scripts/compare-server.py` and `scripts/compare-reuse.py`
(ten chats over six 1000-token system prompts, alternated: each reply and
its evaluated and cached tokens): with `-c 4096`, the 29 requests and the
ten chats are the same with Qwen3 0.6B and gemma-3 270M (4 slots) and
LFM2.5 230M (one slot). The first run over the 68 models on GitHub found
a grammar that refuses the generation prompt (gemma 1.1 with a JSON object
`response_format`) aborting the server; it now fails the request with
llama-server's 400, `Failed to initialize samplers: std::exception`, as
`common_sampler_init` catches it. The states and the checkpoints are kept
in ggml CPU buffers ([ADR 0016](../decisions/0016-prompt-cache-states-in-ggml-buffers.md)):
in slice pools, minicpm3 4B and Nemotron 3 Nano 4B (its checkpoints) aborted
when a pool outgrew its 2 GB data stack. granite-4.0-h 350M, a hybrid with
checkpoints, gives the same requests, chats and slot files. The same run
found four differences of the server outside the cache, now llama-server's:
a prompt that tokenizes to nothing (stablelm 2's template with no messages)
is answered with an empty completion and its slot released (`empty prompt -
releasing slot`), and only an empty list of prompts is a 400; a template
that fails in a handler of its own (dfm-mimir's, with no messages) is a
500, as its `std::runtime_error`, while the handlers' invalid arguments and
the autoparser's failures stay 400; the error of a single comparison names
its operator's place in the template (the parser kept a token's index as
the position); and `/models` counts every tensor of the file in `n_params`
and `size`, the unused ones too (GLM-OCR's next-token layer).
`compare-server.py` now sends 31 requests, an empty prompt and an empty list
of prompts among them: the same with stablelm 2, dfm-mimir and GLM-OCR.
flan-t5 stopped the server at its first request: llama-server never runs
the encoder, its requests read what the warmup of `common_init_from_params`
encoded (the end-of-sequence token, sequence 0's), which
`llama_memory_clear` leaves. The server warms up as it does (`--warmup`,
on by default), the decoder's cross attention sees only the encoder's
tokens of its own sequences (`llm_graph_input_attn_cross`), and a token
the grammar refuses while a slot generates fails the request with a 500,
`got exception: ...`, as `iterate` catches it, instead of stopping the
server. flan-t5 gives the same 31 requests and the same chats with one
slot; with four, llama-server stops while loading it
(`GGML_ASSERT(use_flash_attn || kv_rows == nullptr)` in `llama-graph.cpp`).
Over the 68 models on GitHub (`-t 4 -c 4096 -np 1`), the 31 requests and
the ten chats are the same on 67; PLM, which neither loads, is the other.
Nine of them ran again with `--cache-ram 2048`: with the default 8192 MiB,
each server reaches about 7.7 GB with minicpm3 4B, llama-server as much as
the port, and the two of them together outgrew the runner's 16 GB.
At llama.cpp 8f3abefc7 (`-t 4 -c 4096 -np 1 --cache-ram 2048`, all 68 on
GitHub) the requests and chats are the same again on 67; PLM is the other.

A prompt with images is kept too, with its images (their ids, sizes and
positions; their embeddings are in the state): an entry is compared with a
new prompt as a slot is (`get_common_prefix`, an image the same when its id
and its number of tokens are), and the slot that takes it back takes its
images. Two chats with different images, alternated on one slot (three
turns each, then a text prompt and the first chat's first prompt again,
each turn taking the other chat's prompt back from the cache), give
llama-server's replies and cached tokens with SmolVLM 256M, Qwen2-VL 2B
(M-RoPE), HunyuanOCR (XD-RoPE, the image's index) and gemma-3 4B (a
sliding window); MiniCPM-V 2.6 gives the same `compare-server.py` and
`compare-reuse.py` with the cache as without it ([below](#toolsmtmd_cli)).

### Prompt sharing between slots

With prompt sharing (llama.cpp 7de71dc21), a request whose prompt starts
like that of a busy slot can take that start instead of processing it
again. It waits until the busy slot has processed what they share, then
its sequence gets those cells too (`server_slot_sched::select_donor`,
`start_waiting_slots`). The busy slot has to give at least 256 tokens more
than the request's slot already has.

It is on, as in llama-server, with two slots or more on a unified KV cache
whose attention reads each sequence's cells as rows. The reasons for which
it is off are llama-server's, printed the same: a single slot, no
`--kv-unified`, `--context-shift`, a sliding window. A model whose memory cannot forget a
sequence's last tokens (a recurrent state, in the model or the draft) shares
exactly, as llama-server does ("enabled (copy at the end of the shared tokens
only)"): the busy slot stops its prompt where the shared tokens end, and the
waiting slot copies its whole sequence and its checkpoints from there; the
shareable start of a slot whose state is past it is that of its newest
checkpoint before it (`get_shareable_prefix`).

Compared with `llama-server` on Qwen3 0.6B, requests sent while another
processes a 1000 or 1500 token prompt that starts as theirs, the same
prompt or another ending:

- one request waiting, `-np 2 -kvu`;
- two waiting for the same slot, `-np 3 -kvu`;
- three waiting, the default 4 slots, on the CPU and on Vulkan.

The lines that say a request waits and what it copies are the same, but for
the task numbers, which the port counts differently. So are the replies and
their cached and evaluated tokens, and the line of each disabled case:
`-np 2` without `-kvu`, gemma-2 (a sliding window), `--context-shift`.

A prompt with images is shared too: an image is the same when its id and
its number of tokens are, the copy takes the donor's images, and a waiting
request keeps its own (their chunks) until it starts, to encode those it
does not copy. Long prompts with the jpeg of llama.cpp's tests at their
start or in their middle, and requests waiting with the same image or
another one after the shared text, give llama-server's replies, cached
tokens and log lines with SmolVLM 256M (one and three waiting), Qwen2-VL
2B (M-RoPE) and LFM2-VL 450M (copied exactly, a hybrid's checkpoints).

### The prompt cache on disk (--cache-disk)

`--cache-disk PATH` (llama.cpp 571cefad8) keeps the prompts the RAM cache
drops in a directory, one file each, and loads one back when it is a
better start than the slot or the RAM cache by more than
`--cache-disk-min-tokens` (1024 by default) tokens. That also works after a
restart. The server saves its RAM cache and its idle slots on the way
out (Ctrl+C, Ctrl+Break). `--cache-disk-max-size` removes the files used
longest ago.

The files and their names are llama-server's
([ADR 0018](../decisions/0018-disk-prompt-cache-uses-llama-server-files.md)):

- the context's `llama_state_seq_compat_id`;
- the model's path, size and time;
- the checkpoints of the last request and those at the first and last user
  messages.

Compared with `llama-server` (CPU), each run starting with the directory
the last one left. `-c 4096 --cache-disk-min-tokens 64`, 1.5 s between
requests:

- Qwen3 0.6B, one slot, `--cache-ram 30`:
  - three prompts;
  - three more, two of which load a file;
  - three with `--cache-disk-max-size 60`.
- granite-4.0-h 350M, a hybrid with checkpoints, `--cache-ram 150`: chats
  with a system prompt, one and two turns.
- Qwen3 with two slots:
  - two runs of four prompts;
  - a run after a file with a bad header, a file cut short and a `.tmp`
    left in the directory.

Every reply and its cached tokens, every log line of the cache (the files
counted at the start, saved, loaded, removed) and the files left are the
same. The files are the same byte for byte.

The one second between requests keeps every file's time distinct. On
Windows a file's time has whole seconds, so two files used within one
second can be removed in either order, by llama-server too: in one run
without the pause llama-server removed a file the port kept.

The same runs found the RAM cache's warning about a state over its limit
printing bytes; it now prints MiB as llama-server's does.

A prompt with images is kept too, its images serialized as in the slot
files, its name the hash of its tokens and its images' starts, tokens and
ids (`server_tokens::get_hash`). One slot, `--cache-ram 5` (SmolVLM 256M)
and `--cache-ram 16` (Qwen2-VL 2B), two chats with different images, a
text prompt, the chats again; then a restart and the chats once more: the
same replies, cached tokens and lines of the disk cache (two files saved,
loaded back, counted at the start) and the same files byte for byte.

Not ported: a draft model's state.

`tool_choice` takes, as llama.cpp at 8f3abefc7 does, a function by name
(`{"type": "function", "function": {"name": ...}}`) or a subset of the
tools (`{"type": "allowed_tools", ...}`, auto or required), which restrict
the tool rules of the parsers. Fifteen requests against llama-server
(Qwen3 0.6B, thinking on and off: the strings, both forms, the
validation errors and json's own for a missing key) give the same
responses and tool calls.

`--no-chat-input-special` tokenizes each part of a chat prompt on its own,
the user's input (Jinja's input mark) without its special tokens, BOS and
EOS around the whole; refused with `--no-jinja`, and with a multimodal
model not ported yet. Three requests against llama-server with the flag
(special tokens typed in the user's text, and none) give the same prompt
token counts and answers.

`--grammar`, `--grammar-file`, `-j` and `-jf` are each request's default, as
llama-server takes its sampling from the command line's: a completion
follows them unless the request sets its own `grammar` or `json_schema`. A
chat request with none of its own (no `response_format`, no tools in use)
gives `-j`'s schema to the template, and a schema's grammar the template
does not use is dropped (`apply_sampling`, 57577675a); a user's grammar is
kept and not fed the generation prompt. Eleven requests against
llama-server (Qwen3 0.6B: completions with no constraint, a schema and a
grammar; chats with thinking on and off, tools with `auto` and `none`,
`response_format` text and json_object, a grammar and a schema) and
`/props` give the same responses with `-j`, with `--grammar` and with
neither.

When the unified KV cache is full at a batch of one token
(`--kv-unified-preempt`, on by default, a537382b2), a slot at rest gives up
its cells, else the newest request that holds cells and has no image is
paused: its tokens of the batch dropped, its cells freed, its tokens
decoded again once the others leave room (after a request has ended) and
it goes on where it was; new requests wait while one is paused. llama.cpp's
test cases (Qwen3 0.6B, `-c 256 -np 4 -kvu`, 4 requests at once of 70, 90,
40 and 80 tokens) pause as many requests (1, 1, 2 and 0) on both sides,
all answered; with `--no-kv-unified-preempt` all four fail with "Context
size has been exceeded." on both. The texts depend on which requests share
a batch, which changes with their arrival from one run to the next in
llama-server too; the port's are among llama-server's.

### Token probabilities (n_probs, logprobs)

With `n_probs` (or `logprobs` in `/completion` and `/v1/completions`, a
chat's `logprobs` with `top_logprobs`, 20 by default), each token sent comes
with its probability and those of the `n_probs` most likely, as llama-server
gives them (`populate_token_probs`): the softmax of the model's logits, the
first `n_probs` sorted as `std::partial_sort` sorts them, or with
`post_sampling_probs` what the samplers left, those of probability 0 left
out. They are in `completion_probabilities`, or `logprobs.content` in the
OpenAI formats, with each text cut to valid UTF-8 and its bytes; a stop word's
tokens are left out of the final response. A token whose text ends inside a
UTF-8 character gets none, as in llama-server.

`scripts/compare-probs.py` sends 17 requests to both servers (Qwen3 0.6B):
greedy, sampled, after the samplers, with a stop word, `n_probs` 200, emoji
and CJK text, streaming, the OpenAI completion and chat formats, and the
errors. The responses are the same, with and without speculative decoding
(`ngram-mod`), whose accepted tokens get the probabilities of their own
logits. It found that nlohmann reads a boolean as the number 0 or 1, so a
chat's `"logprobs": false` is `n_probs` 0 rather than an error: every
numeric field of a request takes booleans now.

Not the same in one case: llama-server sorts the post-sampling candidates
with `std::sort`, which can order equal probabilities another way; the port
keeps them in the chain's order.

### The Anthropic Messages API (/v1/messages)

`/v1/messages` takes an Anthropic request and converts it to a chat
completion's, as llama-server does (`server_chat_convert_anthropic_to_oai`):
the system prompt, whose Claude Code `cch=` stamp becomes `fffff` so that
the prompt cache works; text, thinking, image, `tool_use` and `tool_result`
blocks as messages, tool calls and tool messages; the tools, `tool_choice`,
`stop_sequences`, `max_tokens` (4096 if missing), `thinking` as a reasoning
budget, `output_config.effort`, `extra_params`. The response is Anthropic's,
with thinking, text and `tool_use` blocks, `stop_reason` and the usage; a
stream is named events (`message_start`, `content_block_start`, `_delta`,
`_stop`, `message_delta`, `message_stop`), and the final ones start a block
again when the last chunk has more of it, as llama-server's do.
`/v1/messages/count_tokens` gives the converted prompt's tokens.

`scripts/compare-anthropic.py` sends 21 requests to both servers (Qwen3
0.6B): text, streamed or not, the two kinds of system prompt, several
turns, stop sequences, tools with each `tool_choice`, a turn with a tool
result (a string, and blocks), thinking, `extra_params`, the errors and the
token counts. The responses and the events are the same.

On GitHub the server's requests are the same on 66 of the 68 models with
these two changes, PLM and gemma-3n E2B the others. gemma-3n differs on
`main` too, on the same runs: a sampled request (`seed` 3) repeated from the
cache gives another text there, not here. It passed every run before, so it
follows the runner the job gets; not found yet. The regression prints the
runner's CPU now (`regression.yml`): with the Responses API and the
reasoning budget the server's requests are the same on 67 of the 68 models
(PLM the other), gemma-3n among them on an AMD EPYC 9V74, and
`tools/completion` on all 68; with `/infill` 67 again, gemma-3n the same on
an AMD EPYC 7763. With the embeddings, gemma-3n differed on an Intel Xeon
6975P-C (AMX, AVX-512 FP16) and was the same on an AMD EPYC 7763 in the
next run: the difference follows that CPU so far, the next thing to look
at being llama.cpp's and the port's kernels there (the AMX and FP16 paths
of ggml-cpu). With the embeddings the server's requests are the same on 67
of the 68 models (PLM the other). `tools/completion` differs on gemma-3n
too, on Intel Xeon 6973P-C and 6975P-C runners: the same commit, run twice
on gemma-3n alone, differed on a 6975P-C and was the same on an AMD EPYC
9V74. So the difference follows the CPU, not the code. With the port's
program C built for x86-64-v3 (`regression.yml`'s `march`; ggml-cpu still
native, as the reference's), gemma-3n still differed on a 6975P-C and was
the same on an Intel Xeon Platinum 8573C and on AMD EPYC 7763, 9V45 and
9V74: not the program's own code, then, but ggml on what only the 6975P-C
(Granite Rapids) has of those, AMX-FP16 among it. The regression prints
how both builds compile ggml-cpu: on a 6975P-C the same (`-O3
-march=native -DNDEBUG`; llama.cpp's `-std=gnu11`, the port's `-fPIC`,
neither of which changes a float). AMX is not it either: the 8573C has it
too, and is the same there.

What differs settles it: on those runners the first step (a prompt from
an empty cache) is the same, and the steps that restore gemma-3n's state
from the prompt cache give nonsense on both sides, llama.cpp's included
("Mixing two of them gives burial** ইহা`؟. ومع"), each other nonsense;
here and on the other runners both give the right text ("you a secondary
color"). So llama.cpp itself goes wrong there, in the ggml both build, on
that CPU after a restored state, and the two wrong outputs part; the port
is not where the difference starts. Not followed further: a matter for
ggml on Granite Rapids.

A `thinking` with a `budget_tokens` is the reasoning budget (below).

### The OpenAI Responses API (/v1/responses)

`/v1/responses` (and `/responses`) takes a Responses request and converts it
to a chat completion's, as llama-server does
(`server_chat_convert_responses_to_chatcmpl`): `instructions` as the system
message, `input` as a text or as items (input messages with text and image
parts, assistant messages, `function_call`, `function_call_output` and
`reasoning` items, the last three merged into the assistant message before
them), the function tools (others skipped), `max_output_tokens`,
`reasoning.effort`, `text.format` as the `response_format`, and
`extra_params` merged into the body. The converted body keeps the order of
the request's members, as llama.cpp's JSON objects do. The response is a
Responses object with reasoning, message and `function_call` items, its
status and usage; a stream is named events (`response.created`,
`response.output_item.added`, the text, reasoning and arguments deltas, the
`.done` events and `response.completed`). A response cut short is
`incomplete`, with its reason: the token limit, the context, the
indentation (`n_indent`) or the time (`t_max_predict_ms`). These four were
one stop type in the port, `limit` in `/completion`'s `stop_type`, and are
four now, as in llama.cpp; with that, a stop string found on the token that
also passes the time limit stays a `word` stop, as in llama-server.
`/v1/responses/input_tokens` and `/v1/chat/completions/input_tokens` give the
converted prompt's tokens.

`scripts/compare-responses.py` sends 33 requests to both servers (Qwen3
0.6B): text, streamed or not, instructions, several turns with each kind of
item, stop strings, tools (with a non-function one), a turn with a tool
result (a string, and parts), the JSON formats, `reasoning`, `extra_params`,
the timings of each token, the cuts by tokens (in the reasoning and in the
text), indentation and time, the errors and the token counts. The responses
and the events are the same, members in their order, the random ids where
they were. A server with `-c 128 --no-context-shift` gives the same
`context_limit` response on both.

### The reasoning budget (--reasoning-budget, thinking_budget_tokens)

The reasoning budget (`common/reasoning-budget.cpp`, in
`llama/sampler.goose`) counts the tokens of a reasoning block, from the
template's start tag to one of its end tags, and past the budget forces the
end: the message, then the first end tag, one token at a time, the others
at -inf (after the last character of a cut UTF-8 sequence). A new start tag
counts again. The tags are matched as token sequences, the longest that
ends at a token, as llama.cpp's Aho-Corasick matcher does; the generation
prompt's tokens go through it first. A chat takes the budget from
`reasoning_budget_tokens`, `thinking_budget_tokens` or `--reasoning-budget`,
the message from `reasoning_budget_message` or
`--reasoning-budget-message`, and the tags from the template; a
`/completion` from `reasoning_budget_start_tag`, `reasoning_budget_end_tags`
and `reasoning_budget_message`. The budget also exists, unlimited, with a
lazy grammar (the tool calls'), which waits out a reasoning block: a tool
call written while the model reasons does not start the grammar, as in
llama-server, where before the port applied it. `reasoning_control` creates
it too, so that `/v1/chat/completions/control` (`{"id", "action":
"reasoning_end"}`) can end the reasoning of a request at work: the server
serves it between two steps of the generation, finds the slot by its
completion id and forces the end at the next token.

`scripts/compare-reasoning-budget.py` sends 26 requests to both servers
(Qwen3 0.6B): budgets of 0, 1, 5 and 30 tokens, streamed or not, with a
message, the two names together, values of the wrong type, out of range,
reasoning off, tools with and without a budget (and a reasoning that writes
the tool call tag), Anthropic's `budget_tokens`, the Responses API,
`/completion` with its own tags, one end tag or two, and an end tag of the
wrong type; with `cli`, five more against servers started with
`--reasoning-budget 12 --reasoning-budget-message " Stop."`. The responses
are the same, with `--spec-type ngram-mod` on both too, and the earlier comparisons (server, prompt reuse,
probabilities, Anthropic, Responses) still are.

`scripts/compare-control.py` sends the control's errors (no id, an unknown
action, an id no request has), the same; then a control to a streamed
request that did not arm it, and one to a request that did, after its third
reasoning chunk. Where that reasoning ends depends on when the control
arrives, so it is compared by its shape: the same answers, a reasoning
shorter than without the control, and an answer after it, on both.

A body that is not JSON is refused on every route with nlohmann's message,
as llama-server's (`common_json::parse` throws it): before the body is
parsed, `jdoc::parse_error_of` goes through it as nlohmann's lexer and
parser do, and gives the first error's message: its line and column (in
bytes), the context (value, object key, object separator, array, object),
the lexer's error (each of the string's, the number's, the literal's, the
BOM's) with what was read last since the last string or number, control
characters as `<U+XXXX>`, or the token found and the one expected, and a
number out of range (`out_of_range.406`). A UTF-8 BOM before the JSON is
skipped, as nlohmann skips it. A chat's tool call whose arguments are not
JSON fails with that message too, after "Failed to parse tool call
arguments as JSON: " (`func_args_not_string`). `scripts/compare-json-errors.py`
sends 69 bodies to both (cut objects and arrays, trailing commas and text,
every string error, ill-formed UTF-8, bad numbers and literals, NUL bytes,
several lines, BOMs) and 4 chats with such arguments: the responses are
the same.

### Fill in the middle (/infill)

`/infill` builds llama-server's fill-in-the-middle prompt
(`format_prompt_infill`): the repository token and `myproject`, each
`input_extra` chunk after a file separator and its name (or a `--- snippet
---` line when the model has no separator), the separator and `filename`,
then the FIM prefix, `input_prefix` (its end, up to three quarters of a
batch), `prompt`, the FIM suffix, `input_suffix` (its start, in the quarter
left) and the FIM middle token; the extra chunks take the end of what the
context leaves past a batch and twice `-n`; `--spm-infill` puts the suffix
first. Then it is a completion. llama-server checks `prompt`,
`input_prefix` and `input_suffix` but goes on, the completion's response in
place of the error: a `prompt` that is not a string is none, and a missing
prefix or suffix fails when it is read (the suffix first, as GCC evaluates
the arguments); the port does the same. Its task is an infill's
(`SERVER_TASK_TYPE_INFILL`), not a completion's: it keeps no context
checkpoints, which llama-server makes only for completions, and is not
decoded in the batch of a completion.

`scripts/compare-infill.py` sends 17 requests to both servers: text,
streamed, with a `prompt` (and one not a string), a prefix of text and
tokens, extra chunks with and without a name, a prefix and suffix longer
than a batch, sampling, and the errors (no prefix, no suffix, neither,
values of the wrong type, `input_extra` not an array or its chunks wrong).
The responses are the same with Qwen3 0.6B (repository and file
separators), Refact 1.6B (a repository token, no separator) and GPT-2 (no
FIM tokens: every request refused, 501), and, since the infill keeps no
checkpoints, with granite-4.0-h 350M (a hybrid) and StarCoder2 3B (a
sliding window).

### Speculative decoding (--spec-type ngram-*)

The n-gram types draft the tokens that followed the last ones earlier in
the history, with no second model (`common/speculative.goose`,
`common/ngram_cache.goose`). The server decodes a draft in the batch of the
token before it and keeps what it would have sampled, as llama-server does:

- each token is sampled from its own logits until one is not the draft's
  (`common_sampler_sample_and_accept_n`), and the cells of the rest are
  removed;
- a recurrent or hybrid model cannot remove its last tokens: its state is
  saved before each draft, and when a part of the draft is wrong the state
  and the sampler go back, and the tokens that were right are decoded
  again. The caches whose state the port does not save (DSA, DeepSeek 4,
  MiniMax-M3) refuse `--spec-type` when the server starts.

`ngram-cache` counts in `std::unordered_map`, whose order llama.cpp shows:
of the tokens seen as often, it drafts the first one the map gives, and the
file of `-lcd` has the n-grams in the map's order. `ngram_cache::order`
gives libstdc++'s order, so both are the same as with a llama.cpp built by
gcc.

How it was compared:

- `tests/speculative` runs every type on made-up histories of two
  sequences, with turns that go on or start over: 4680 drafts, and the three
  files that `-lcd` saves, the same as llama.cpp's
  (`scripts/gen-ngram-cases.sh` regenerates `tests/data/ngram_cases.txt`).
- `scripts/compare-spec.sh` sends 12 requests to `llama-server` and
  `tools/server` for each of 9 sets of options: greedy, sampled, with
  penalties, a grammar, stop strings, a limit, streaming and a chat. The
  texts, the tokens, `draft_n` and `draft_n_accepted` are the same.
  So they are on Qwen3 0.6B with the 9 sets, and with `ngram-map-k4v` and
  `ngram-cache` on gemma-3 4B (a sliding window), Mamba 130M, RWKV7 1.5B and
  granite-4.0-h 350M (recurrent and hybrid); on Falcon-H1 0.5B with
  `ngram-simple` and `ngram-cache`. All on the CPU.
- On GitHub (`regression.yml` with `scripts/compare-spec.sh`, `-t 4 -c 4096
  -np 1 --spec-type ngram-map-k4v,ngram-cache`) the 12 requests are the same
  on 67 of the 68 models of the regression list; PLM is the other, which
  llama-server does not load.

On a chat that copies 3000 characters of code with one name changed (600
tokens, Qwen3 0.6B, `-t 8`), in tokens per second:

| `--spec-type` | port, CPU | llama-server, CPU | port, Vulkan (iGPU) |
|---|---:|---:|---:|
| none | 38 | 39 | 50 |
| `ngram-mod` | 161 | 163 | 122 |
| `ngram-map-k4v` | 61 | 62 | 59 |

A text that repeats nothing gets no drafts and no gain.

With a draft model (`-md`, `--spec-type draft-simple`), a smaller model of
the same vocabulary drafts, greedily, up to `--spec-draft-n-max` tokens (3).
It runs in a Goose worker thread with its own model, context and vocabulary
([ADR 0020](../decisions/0020-draft-model-in-a-worker-thread.md)). The
server sends it every batch the model decodes, the cells removed, copied and
moved, and the drafts to make, and waits for each answer. Two things of the
port's C kept one copy per process, which a second model overwrote: the CPU
backend's thread pool, now each model's, and the memory of a graph's nodes,
now one per thread. llama-server checks the two vocabularies the same way
(type, BOS and EOS, sizes within 128, the texts of the tokens from 5 on),
and without `--spec-type draft-simple` it does not draft with the model.

Compared with `scripts/compare-spec.sh` (the 12 requests, `-t 4 -c 4096
--cache-ram 0`), the texts, tokens and draft counts are llama-server's:

- Qwen3 0.6B as its own draft (1509 tokens drafted, 1441 accepted);
- Qwen3-VL 2B with Qwen3 0.6B as the draft (1710, 1268);
- `ngram-mod,draft-simple` with `--spec-draft-n-max 8` (2559, 1863).

The draft context's state goes with the target's wherever llama-server
keeps a prompt: in the RAM prompt cache (`data.drft`, counted in an entry's
size), in its disk files (`size_drft`, and the draft context's
`llama_state_seq_compat_id` and the speculative types in the file names'
hash), and in slot files, as the `SDFT` block after the checkpoints (no
speculative state: only EAGLE-3 and MTP keep one). The worker gets and sets
it; the bytes go through its queue eight to an `i64`. The draft model now
loads before the prompt cache, as in `load_model`, whose disk files need
it. With Qwen3 0.6B as its own draft: `compare-spec.sh` with the RAM cache
on (1509 drafted, 1440 accepted, the same), `compare-server.py` 31/31 and
`compare-reuse.py` the same; the disk cache (`compare-metrics.py disk`,
`--cache-ram 60`) saves the same four files byte for byte and loads the same
one; `compare-slots.sh` the same, files included; and a slot file saved
with a draft model restored without one (its draft state dropped, as
llama-server logs it) and one saved without restored with one (the draft
empty), the same responses and log lines.

With a sliding window, the model's or the draft's, a context checkpoint
keeps the draft context's partial state too (`data_dft`, `PARTIAL_ONLY`:
its window; nothing for a draft without one), restored with the target's,
and carried in the RAM cache, the disk files and the slot files; a slot
file's draft checkpoints are test-loaded, and dropped if they do not fit
the draft context, as `load_slot_checkpoints` does. With gemma-3 4B and
gemma-3 270M as its draft: `compare-spec.sh` (1388 drafted, 948 accepted),
`compare-server.py` 31/31, `compare-reuse.py`, `compare-slots.sh` (files
byte for byte, four checkpoints with their draft states) and the disk cache
(`--cache-ram 120`: four files byte for byte, one loaded back): the same.
With an image projector the draft model decodes each image too, as
mtmd's decode callback hands it to `common_speculative_process`: the
target's embeddings when they are as wide as the draft's input, else zero
rows of its width (and llama-server's warning, once), which keep its
positions contiguous. SmolVLM 256M as its own draft (the embeddings) and
gemma-3 4B with gemma-3 270M (zero rows): the chats with images, the same
texts, draft counts and cached tokens (one image, the same again from the
cache, two images, text), and `compare-server.py` with the image 40/42, as
without a draft (the two `/models`).

A recurrent draft model cannot take back what it drafted with `seq_rm`
(its memory removes whole sequences only, `COMMON_CONTEXT_SEQ_RM_TYPE_FULL`,
as `n_rs_seq` is 0 with `draft-simple`): its state before a draft is kept
(the speculative checkpoint's `data_dft`) and restored after it, and when a
recurrent model goes back to its state before a draft not all accepted,
the draft model goes back too, then both forget what follows. A draft
model's draft now keeps the recurrent model's state before it too, as the
n-grams' did. granite-4.0-h 350M and LFM2.5 230M, each its own draft:
`compare-spec.sh` (395 drafted, 384 accepted; 294, 279), `compare-server.py`
31/31 with one slot, `compare-reuse.py`, `compare-slots.sh` (files byte
for byte) and, for granite, the disk cache (`--cache-ram 200`: four files
byte for byte, one loaded back): the same. Not yet: a recurrent state in
only one of the model and the draft model (no pair of models here to
compare it with), an encoder.

The slot log lines name their function in 12 characters, as `SLT_INF`
does (`load_slot_ch`, `launch_slot_`), and a save logs the checkpoints it
appends.

The flat globals the worker needs (the vocabulary's hash tables, deepseek4's
plans) and the thread pool and graph memory of each model left the other
programs as they were: on GitHub, completion (`-p Hello`) and the server
are the same on 67 of the 68 models, PLM the other, as before.

With a draft that large for its target it does not pay, in llama-server
either: on the chat that copies code (600 tokens, `-t 8`), Qwen3-VL 2B makes
16.7 tokens per second alone on the CPU and 9.1 with Qwen3 0.6B drafting
(llama-server 17.4 and 9.9), 20.9 and 13.4 on Vulkan, though 439 of the 480
drafted tokens are accepted. Decoding the draft model costs about as much as
the batches save. It pays with a target several times larger than its draft.

Not yet with a draft model: the prompt cache in RAM and on disk and the
slot files, which keep the draft's state too in llama-server; models with
checkpoints (a sliding window, a recurrent state), as the target or as the
draft; an image projector. The server refuses them when it starts.

Not ported: the types with a draft head (`draft-mtp`, `draft-eagle3`,
`draft-dflash` and its kin), the probabilistic draft
(`--spec-draft-sampling probabilistic`), the `--spec-synth-*` benchmark
options, and the statistics llama-server logs at `-lv 4`.

### Slot files (--slot-save-path)

`POST /slots/:id?action=save` with `{"filename": ...}` writes what
llama-server writes: the slot's tokens (serialized as `server_tokens`
does: a marker, its version, the tokens, each image's start and chunk) and its sequence's state
(`llama_state_seq_save_file`), then its context checkpoints (`SCKP`, each
one's token count, positions and partial state). `restore` reads them
back, the checkpoints too, and `erase` empties the slot. A slot id past the
slots wraps around, as `get_slot_by_id` does, and an action on a slot at
work waits until its request ends. `scripts/compare-slots.py` sends a
chat, a save, an erase, a restore, a chat that reuses the restored slot, a
second save, six errors (a filename that climbs out, none, another action,
a slot past the slots, an id that is no number, a file that is not there),
and a restore of the other server's file, with one slot: the same
responses, less their timings, the same files byte for byte, and the same
tokens evaluated after the restore, with Qwen3 0.6B, LFM2.5 230M (a hybrid,
its checkpoints in the file) and gemma-3 270M (its sliding-window cells).
`scripts/warm-start.py demo` (a 3989-token system prompt, LFM2.5) gives on
`tools/server` what it gives on llama-server: a file of 49364332 bytes, and
513 tokens evaluated after the restore, 3473 from the cache.

A slot that holds images saves them as `mtmd_input_chunk_save` does: each
image's tokens (their grid under M-RoPE and HunyuanVL's XD-RoPE, their
number else), position type, temporal merge, index, id (the SHA-256 of its
file in hex) and one entry of its preprocessed size, no pixels ([ADR 0032](../decisions/0032-image-chunks-serialized-from-the-projector.md)); a restore
reads them back (`mtmd_input_chunk_load`, `server_tokens::validate`), and
a file with images fails without `--mmproj` as llama-server's: `Cannot
restore media tokens without an mmproj`. After a chat with the jpeg of
llama.cpp's tests, the slot files are llama-server's byte for byte with
SmolVLM 256M, Qwen2-VL 2B, Qwen2.5-VL 3B, Qwen3-VL 2B, InternVL3 1B,
LFM2-VL 450M, LightOnOCR 1B, dots.ocr, HunyuanOCR, gemma-3 4B, gemma-4 E2B,
granite-vision 3.2 2B, MiniCPM-V 2.6 and 4.6, granite-docling 258M,
PaddleOCR-VL 1.8, LFM3-Omni 2B, GLM-OCR, Mage-VL-Cowork 4B, Youtu-VL 4B and DeepSeek-OCR. PaddleOCR-VL and LFM3-Omni found the
chunk's fields taken from the projector where llama.cpp takes them from
elsewhere: the position type (M-RoPE, its grid of tokens) is the text
model's RoPE's (`mtmd_context`'s `pos_type`), not Qwen-VL's alone, and the
temporal merge is `mtmd_model::n_temporal_merge`'s, 2 for LFM3-VL too; with
SmolVLM, Qwen2-VL, HunyuanOCR, LFM2-VL, PaddleOCR-VL, GLM-OCR, Mage-VL and Youtu-VL, a restore of the file and the
chat and its follow-up after it give the same replies and cached tokens,
and so does the error without the mmproj. The same files found the KV
cells of an image's tokens keeping the PLE token where llama.cpp keeps
`LLAMA_TOKEN_NULL` (a model without PLE): the cells' token is in the
state of a model whose cells keep their 2D positions (M-RoPE).

On GitHub (`regression.yml` with `scripts/compare-slots.sh`, `-c 4096`) the
first run over the 68 models found three things the server did otherwise,
none of them in the slot files themselves:

- a slot's context is at most the model's training context, as
  `n_ctx_slot` caps it (gpt2's 1024 and flan-t5's 512 positions: the
  request is refused as exceeding the context, with `n_prompt_tokens` and
  `n_ctx` in the error, instead of reading past the position embeddings);
- thinking is on only when the template supports it, as `load_model` probes
  it (`common_chat_templates_support_enable_thinking`: a user's "test"
  applied with it): EXAONE 4.0 and Hunyuan closed their empty thought;
- a template's message delimiters are its handler's list, every role in
  order (`common_chat_msg_delimiters`), and a position is the start of the
  first that matches there, as `split` takes it: the Qwen3-Coder handler,
  which LFM3's template picks, and MiniCPM5's, Kimi-K3's and Cohere2 MoE's
  declared none, so their user messages made no checkpoint, and a tool
  result that begins as a user message (`<|im_start|>user\n<tool_response>`)
  is a tool's.

At llama.cpp 8f3abefc7 (`-t 4 -c 4096 --cache-ram 2048`) the slot files and
the responses are the same on 67 of the 68 models; PLM, which llama.cpp does
not load, is the other.

### GET /slots (--slots, --no-slots)

`GET /slots` lists the slots as llama-server's `SERVER_TASK_TYPE_SLOT_GET`
does (`server_slot::to_json` with `only_metrics`, as
`LLAMA_SERVER_SLOTS_DEBUG` is not ported): each one's id, context,
whether it drafts and whether it is at work; once it has had a task, that
task's number, its tokens, the prompt tokens processed and taken from the
cache, its parameters (`task_params::to_json` with `only_metrics`) and the
next token's state, or, once it is idle, its last task's (`task_prev`)
with those counts reset as `reset` leaves them. An embedding's or rerank's
parameters are `task_params`' defaults, not the command line's.
`?fail_on_no_slot=1` fails with a 503 when every slot is at work, and
`--no-slots` turns it off with llama-server's 501.

The task numbers are llama-server's: one counter (`server_queue`'s
`get_new_id`) for each request's task, an embeddings request's input,
a slot action, a control, a `GET /slots`, the `NEXT_RESPONSE` each step
posts while a slot is at work, and the `CANCEL` a reader posts for each of
its tasks when one fails (`server_response_reader::stop`) or its client
leaves ([ADR 0021](../decisions/0021-task-numbers-follow-llama-server-queue.md)).
For that `start` now does what `launch_slot_with_task` does in its order: the slot chosen and the prompt cache updated, then the prompt's
tokens checked, then the sampler; so a request with invalid tokens and
invalid parameters fails with the parameters' error, as llama-server's.

`scripts/compare-slots-get.py` sends requests one at a time, each followed
by `GET /slots`, and compares those responses member by member (of the
requests, their status). With Qwen3 0.6B, `-np 2 -c 2048 --slot-save-path`:
27 requests (completions with seeds, stops, `n_probs`, a stream, the OAI
completion and chat with `logprobs`, `/infill`, an empty prompt, invalid
tokens, a prompt past the context, invalid parameters, a grammar that does
not parse, no prompt, two controls, a save, erase and restore, two invalid
slot actions, `id_slot`, `/tokenize`, `/props`) and `?fail_on_no_slot=1`:
57 responses the same; again with `--spec-type ngram-simple` and with
llama-server's 4 slots. With `--embeddings --pooling mean` (and `--temp
0.5 --top-k 3 -n 9`, which the embeddings' parameters do not take), an
input, three, five, an empty one and a completion; with Qwen3-Reranker, two `/rerank`
requests and a refused `/v1/embeddings`: the same. `--no-slots` gives the
same 501, byte for byte, and a slot at work mid-generation the same
members in the same order.

A known difference: after an embeddings request whose input fails
(invalid tokens, too large), the numbers of the tasks that follow and the
slots' last tasks differ. llama-server launches the request's tasks and
cancels them when the first one fails, some during a step; the port
refuses the request before any is launched, numbering its tasks and their
cancels but not the steps between.

### Resumable streams (X-Conversation-Id, /v1/stream)

A streamed completion (completion, chat, infill, messages, responses) of a
request with an `X-Conversation-Id` header also goes to a session of that
id in the engine (`server-stream.cpp`): its last 4 MiB, the front dropped
past that. Its generation goes on when its client leaves, and stops when
`DELETE /v1/stream?conv_id=` cancels it (204, also for an id with none).
`GET /v1/stream?conv_id=&from=` replays it from an offset and follows it
until it ends; `POST /v1/streams/lookup` lists the sessions of the ids it
is given (an id's own and its `<id>::<model>` ones) with their state,
size and times. A new stream of an id replaces its session; a session is
dropped 300 s after its stream ends (checked every 60 s, when the engine
next wakes). A request not streamed keeps none, as llama-server evicts its
at once.

`scripts/compare-stream.py` against llama-server, Qwen3 0.6B, `-np 2` and
4 slots: 35 checks the same (events without their times, ids and build;
the replays and sizes against each server's own stream): a stream with an
id, its lookup, its replay whole, from 0, by an encoded id and from its
fourth event, past its end, the errors of `from` (not a number, too large,
negative) and of the id (none, empty, unknown: llama-server's generic
404), a client gone after 300 bytes and the whole stream in the session
afterwards, a reader following a stream as it is made, `DELETE` of a
finished stream, of none and without an id, `DELETE` mid-stream (the
stream ends without `[DONE]`, the session gone, a completion after it), a
request not streamed, an id with a model, a stream that replaces a
session, and lookups with bodies that are not JSON, not an object, not a
list or with other values in the list.

### GET /metrics (--metrics), POST /props (--props)

`GET /metrics` gives llama-server's Prometheus text
(`server_task_result_metrics::to_metrics`), with its content type and its
`Process-Start-Time-Unix` (`ggml_time_us` at the start, as llama-server's
is): the counters since the start (`server_metrics`) and the gauges, whose
rates come from buckets each `/metrics` resets. They are counted where
llama-server counts them: after each decode of the batch's parts, the
prompt tokens in it, the busy slots and the longest sequence of a slot
(`metrics_post_decode`), the tokens taken from the cache at a prompt's
start, the generation of a request as its slot is released (its drafts,
those accepted and their positions), a request paused when the KV cache is
full, and the disk prompt cache's saves, loads, evictions and skips. A
value is printed in full when it is a whole number, else as an ostream
prints a double (`%g`). `POST /props` changes nothing, as in llama-server:
with `--props` it answers `{"success":true}`, without it the same 501.

`scripts/compare-metrics.py` sends requests one at a time, each followed by
`GET /metrics`, and compares its lines, the values of the times and rates
excepted (their lines must be there), and its status, content type and
start-time field. With Qwen3 0.6B, `-np 2 -c 2048 --metrics --props`: 13
requests (completions, one again from the cache, a stream, two chats, a
prompt of 700 words, an empty one, invalid tokens, `n_predict` 0,
`/tokenize`, `POST /props`); `--spec-type ngram-simple`, two prompts that
repeat themselves (38 tokens drafted, 17 accepted, by position);
`--embeddings --pooling mean`, one input and three; `--cache-disk` (each
server its own directory, one slot, `-c 4096 --cache-ram 30
--cache-disk-min-tokens 64`), six long prompts the RAM cache sends to the
disk, one loaded back, and a short one, also with `--cache-disk-max-size`
45 (evictions) and 15 (every save skipped for the quota); and a server
without `--metrics` nor `--props`, whose 501s are the same. All the same,
the disk files too.

### The KV cache's types (-ctk, -ctv)

`-ctk` and `-ctv` take llama.cpp's cache types (f32, f16, bf16, q8_0,
q4_0, q4_1, iq4_nl, q5_0, q5_1; not f8_e4m3, whose per-layer scales are
not ported), for the cache, for deepseek4's compressed caches and for
the DSA indexer's, as llama.cpp's sub-caches take `type_k`.
`llama_init_from_model`'s checks are ported (`context::init_checks`,
before the context is made, and in `--fit`'s measure): MLA needs K's
type for V; a quantized V needs flash attention (`auto` turns it on);
grok turns flash attention off first; a quantized type's block must
divide the heads. A context they refuse gives llama.cpp's errors, and
`failed to create context` twice as `common_init` writes it. A quantized
cache rotates (llama_kv_cache's attention rotation, `LLAMA_ATTN_ROT_DISABLE`
off): with a quantized K, a Walsh-Hadamard matrix of 64 doubled while it
divides the heads, by which Q and K are multiplied before the cache;
with a quantized V, one of 64 for V and back for the output; per cache
(the sliding-window layers' own apart), each layer's matrix in its
cache's buffer, the product with ggml's `GGML_HINT_SRC0_IS_HADAMARD`. As
in llama.cpp, MLA's attention without a sliding window and DSA's
(`llm_graph_input_attn_k_dsa`, its sliding-window pair, a hybrid's
`llm_graph_input_attn_k`) do not rotate; an indexer alone does not stop
it (minimax-m3's dense layers, qwen4exp's). The architectures with their
own attention rotate as theirs do: minimax-m3's sparse layers (Q, K, V
and the output); deepseek4's queries, window keys and output by the
window's rotation, and its compressed rows, as its compressor writes
them, by their cache's own (CSA, HCA); deepseek41's the same for the
window, its compressed rows rotated when read (in F32, then cast to K's
type; through F32 too when the rotation is off). Deepseek4's compressor
and indexer queries rotate with the hint as well, as
`llama_mul_mat_hadamard` does there. The session files carry the rotations (`n_rot_k`, `n_rot_v`), and
a file of another type is refused as llama.cpp refuses it, with its
error and the program going on (it aborted before). Deepseek41's raw keys
repeated over the tokens use doubling concats when quantized, as
llama.cpp's (no REPEAT kernel for them).

Compared with `llama-completion` (`scripts/compare-completion.sh`, 12 to
40 tokens, greedy): Qwen3 0.6B with 9 sets (q8_0 both with `-fa on`, K
alone, q4_0 both, V alone with `-fa auto`, V with `-fa off` (the error),
q5_1 and iq4_nl, bf16 and f32, an unknown type, K with `-fa off`), gemma
3 270M (sliding window), granite-4.0-h, mamba, gemma 2: the same; every
tiny model of test-llama-archs with q8_0 both and `-fa on`: 165 of 170
before the fixes above, then the 5 (grok, deepseek4 and 41) the same
too; a session written by llama-completion and read by the port, for
Qwen3 and gemma 3, and one of another type refused alike. The tiny
deepseek4, deepseek41, minimax-m3 and qwen4exp models (and their top-k
variants) with q4_0 both, q8_0 both and a q4_0 V alone: the same text
greedy (12 tokens) and sampled at temperature 1 (40 tokens after a
269-token prompt, which reaches the compressed caches, three seeds);
the rotation turned off on the port's side alone (`LLAMA_ATTN_ROT_DISABLE=1`)
changes deepseek4's text in 5 of 6 runs, so the comparison sees it. Every tiny model with q4_0 both and `-fa on`: 170 of 170 the same.

### Common options: -l, --ignore-eos, --swa-full, -tb

`--no-op-offload` makes the scheduler keep the ops on host tensors on the
CPU (ggml_backend_sched_new's op_offload): with the GPU in the registry and
`-ngl 0`, Qwen3 0.6B's prompt of 30 short sentences runs in 5 splits
instead of 1101, and the text is the same as llama-completion's on the CPU
build, with the option and without it.

`-l TOKEN_ID(+/-)BIAS` is read as llama.cpp's stringstream reads it (an
int, the sign, the rest by `std::stof`; anything else is `invalid input
format`), and `--ignore-eos` adds, after the model's recommended sampling,
a bias of -inf for each end-of-generation token (common_init_result; a
vocabulary without EOS ignores it, with llama.cpp's warning). The logit-bias
sampler applies them, then the model's suppressed tokens, in llama.cpp's
two passes (the candidates still at their token's index, then a search in
which each candidate takes the first bias that names it). `--ignore-eos`
with a grammar is refused when the arguments are parsed; an EOG banned by
`-l` with a grammar ends llama-completion as its uncaught exception does
(`terminate`, exit status 3). The server takes them as each request's
defaults: a request's `logit_bias` replaces the list, `ignore_eos: true`
appends the EOG biases to it again (shown twice in `generation_settings`
when the defaults have them, as llama-server shows them).
`--swa-full` makes the sliding-window layers' cache as large as the base
one (its warning, `llama_kv_cache_iswa` or `_dsa_iswa`); the server then
counts the model as one without a window (no checkpoints for it, prompt
sharing allowed; deepseek4's still checkpoints, as its cache cannot remove
part of a sequence), and turns it off with llama-server's warning for a
model without a window. `-tb` and `-tbd` give a ubatch of more than one
token its own thread count and threadpool (`graph_compute`'s batched),
the draft's defaulting to the main context's.

Compared with `llama-completion` (`scripts/compare-completion.sh`):
Qwen3 0.6B sampled with biases (one, three of them, a token outside the
vocabulary), `--ignore-eos` on a chat prompt that ends (195 bytes against
93 without it), 7 malformed `-l` values, and both refusals with a grammar:
the same. `--swa-full -ub 64` on every tiny model, 24 tokens sampled after
a 269-token prompt with `-c 1024`: 166 of 170 the same; the 4 diffusion
models refuse the prompt on both sides (a model without memory decodes as
`encode`, in one ubatch: the port split it before, now it fails as
llama.cpp with `failed to eval`), but llama-completion's stdout at that
exit depends on its log thread (511 bytes with stderr to the null device,
502 to a file), the port's is the 511. `-tb` with five sets of `-t` and
`-tb` (Qwen3, 64 tokens sampled after the long prompt): the same, and
`-t 1 -tb 8` evaluates the prompt in a third of `-t 1`'s time. The server
(`llama-server`, Qwen3) with `-l 15043+1.5 --ignore-eos`, a bias outside
the vocabulary, and none: 7 requests each (`ignore_eos` true, false and
absent, a request's `logit_bias`, a grammar with and without biases),
the same content and `generation_settings`.

### Rope and YaRN (--rope-*, --yarn-*)

`--rope-scaling`, `--rope-scale`, `--rope-freq-base`, `--rope-freq-scale`,
`--yarn-orig-ctx`, `--yarn-ext-factor`, `--yarn-attn-factor`,
`--yarn-beta-fast` and `--yarn-beta-slow` override the model's rope as
llama_context's cparams do (`context::resolve_rope`, which also gives the
model's own values when none is given: the scaling type's consequences,
YaRN's attention factor with deepseek2's and olmo2's own, the n_ctx_train
llama_init_from_model adjusts for a custom YaRN scaling). The graphs read
the context's settings where llama.cpp's `get_rope_params` reads its
cparams (every layer but the sliding-window ones, which keep the model's
`_swa` values), the hyperparameters keep the file's (`print_info`, the
long and short rope factors' choice); the session files' compatibility
id takes the context's. `--fit`'s measure now builds its context with
the KV cache's types, `--swa-full` and these (it measured an F16 cache
before).

Compared with llama.cpp on every tiny model: `llama-completion`'s text
(12 tokens, greedy) and `llama-embedding`'s hidden states (`--pooling
none`, JSON, a 20-word prompt; they change with the overrides where the
text of a tiny model mostly does not), with none, `--rope-freq-base 5000
--rope-freq-scale 0.5`, `--rope-scaling yarn --rope-scale 4
--yarn-orig-ctx 128`, `--rope-scaling none`, and YaRN with each of its
four factors given: the text the same on all 170 in every set; the
hidden states 162 of 170 in every set (the other 8, deepseek4 and 41 and
the diffusion models, are not taken by the port's embedding yet), but
aion with `--rope-freq-scale 0.5`: its tiny `n_ctx_orig_yarn` and the
custom YaRN scaling leave `n_ctx_train` at 32, below the prompt, and
llama-embedding aborts (`GGML_ASSERT(n_outputs_max <=
cparams.n_outputs_max)`) where the port embeds it. The comparison found
exaone4's and olmo2's sliding-window layers (the context's base, their
own `get_rope_params`), maion-coder's (the model's), hy_v4_flash's queries
and keys (the layer's scale), and `n_ctx_train` adjusted before the cache
was made, and in `--fit`'s measure only after the context is (the size a
LongRoPE model's factors are chosen by). Qwen3 0.6B's text changes with the
base, as llama.cpp's.

### --override-kv

`--override-kv KEY=TYPE:VALUE,...` is read as `string_parse_kv_override`
(int by `atol`, float by `atof`, bool `true` or `false`, str under 128
bytes; its errors, then `Invalid type for KV override`), and the loader's
reads of single values take an override of the type asked for instead of
the file's, as `get_key` does (the model's hyperparameters and the
tokenizer's flags, ids and names); one of another type is warned about
(`Bad metadata override type`) and the file's value read. A per-layer
key given as a scalar takes it too, an array not (`get_key_or_arr`).
Compared with `llama-completion` (Qwen3 0.6B, gemma 2 2B, greedy): two
float keys (the rope base, the norm epsilon), a key of the wrong type,
`add_bos_token=bool:false`, `eos_token_id`, a tokenizer name llama.cpp
does not know, and three malformed overrides: the same text and exit
status; `llama-server` with the rope base overridden: the same content.
Known difference: `block_count` below the file's makes llama.cpp refuse
the file (`done_getting_tensors: wrong number of tensors`); the port loads
the layers it asks for and ignores the rest, as it does every tensor no
loader asks for (it does not have llama.cpp's flags for the tensors it
skips on purpose). The server's draft model, loaded by its own thread, does
not take the overrides.

### Session files (--prompt-cache)

`--prompt-cache FILE` loads the session file when there is one: its tokens
that begin the prompt are not decoded again, the rest of the memory is
forgotten, and the last of them is decoded again for its logits, which the
file does not keep. With the prompt's last batch the session is saved
before its last token (`common_prompt_batch_decode`), `--prompt-cache-all`
saves the generated tokens at the end too, and `--prompt-cache-ro` reads
without writing. A recurrent or hybrid memory never keeps a part of the
file's prefix: llama-completion's `llama_memory_seq_rm` over every
sequence (-1) is refused by the recurrent memory, whose check takes -1 as
unsigned, and the memory is cleared; the port does the same.

`scripts/compare-prompt-cache.sh` runs both programs through six steps,
each with its own file: a prompt that creates it, a longer one from the
same start, the same one again (an exact match), `--prompt-cache-all`,
`--prompt-cache-ro` with another prompt, and each program from the other's
file. Greedy, `-c 512`, 8 threads: the same stdout and the same session
file, byte for byte, at every step on the first 10 models of the
regression list (gemma3, LFM2.5, MiniCPM5, LFM3, qwen2.5, Qwen3, gemma2,
stablelm, SmolLM3, granite): attention alone, sliding windows, and the
hybrids of LFM2.5 and LFM3. On GitHub (`.github/workflows/regression.yml`,
Linux, both built on the same runner, `-t 4 -c 512`), all 68 models of
`scripts/regression-models.txt` give the same at every step: the
recurrent ones (mamba, mamba2, RWKV 6 and 7) and the hybrids (Jamba,
Falcon-H1, granite-4.0-h, plamo-2, Nemotron-H) among them. PLM, which
llama.cpp does not load, fails the same way on both sides. At llama.cpp
8f3abefc7 the same again on all 68, once flan-t5's dense position bias
(`kq_b`) was added to the mask in attention without flash attention, as
`build_attn_mha` does: without it, its session file differed.

## What bit-identical results need from the build

Q4_0 models crashed in ggml's 8x8 repack kernels, in this port and in
llama.cpp's own MinGW build: gcc spills AVX values to the stack with aligned
moves that Win64 does not align for. The CPU backend is now compiled with
`-Wa,-muse-unaligned-vector-move`, as the programs already were.

Two details matter for bit-identical results. The weights read by mul_mat
go to the CPU's repack buffers, as llama.cpp places them. And ggml's base
is compiled without `-march=native`, as CMake compiles it, while its CPU
backend is compiled with it: with FMA, gcc fuses the multiply-adds of the
reference quantizers and their results differ in the last bits.

## tools/batched_bench

`tools/batched_bench` is llama.cpp's `llama-batched-bench`: after 16 tokens
of warm-up, for each prompt length (`-npp`), generation length (`-ntg`) and
number of sequences (`-npl`) that fit the context, it times the prompts'
decode and the generation, with one shared prompt copied to every sequence
(`-pps`), the sequences generated one after another (`-tgs`), and one cache
or a stream each (`-kvu`); the tokens are drawn with the C library's
`rand()`, as `std::rand()`. Its header, table and JSON lines
(`--output-format jsonl`) are llama.cpp's (the numbers printed as `printf`
prints them); the rows (PP, TG, B, N_KV) are the same, for `-pps`, `-tgs`
and `-kvu` on Qwen3 0.6B. The times, against the workflow's
`llama-batched-bench` on the GPU: the prompts at the same speed (530-590
t/s), the generation some 6% slower (49-51 against 53-55 t/s with one
sequence, 93-97 against 99-104 with four). Measured the same way on
`tools/completion` (the time of 257 tokens less that of 1), a token takes
18.2-18.6 ms against llama-completion's 17.5-18.3, a gap near the 5% the
runs vary by; its GPU time per graph is the same (16.9 against 16.6 ms,
`GGML_VK_PERF_LOGGER`). Where the rest goes is still to be found.

## tools/quantize

`tools/quantize` is llama.cpp's `llama-quantize`: each tensor, in the order
of the loader's `weights_map` (by block, then by name), converted to the
type the file type picks for it (`llama/quant.goose`, from
`src/llama-quant.cpp`) or copied, into a new GGUF file with the first's
metadata; the conversion itself (slabs of rows, dequantized and quantized
over threads by ggml) is `llama/quant.c`. The loader's dump of the metadata
is printed as llama.cpp prints it. The search for a target size
(`--target-bpw`, `--target-size`, `--target-exclude`, `--target-scoring`,
`--state-file`) is refused, not ported yet, after llama-quantize's checks
of the arguments (an unknown scoring, `--target-scoring` alone).
imatrix's `--dkl-probe`, which measures what that search scores, is listed
in `-h` and refused too.

Against the workflow's `llama-quantize`, the same arguments, with the times
masked (stderr's `\r\n` read as `\n`), the files are identical byte for byte
and so are stdout, stderr and the exit codes:
- Qwen3 0.6B (Q4_K_M, `--allow-requantize`) to Q8_0, Q4_K_M, Q4_0, Q5_K_S,
  Q6_K, IQ4_XS, IQ4_NL, Q3_K_M, Q2_K, F16, BF16, COPY and `15`; with
  `--pure`, `--leave-output-tensor`, `--output-tensor-type` and
  `--token-embedding-type`, `--tensor-type` (regexes), `--prune-layers`
  (two sets), `--keep-split`, `--max-buffer-size 1` (a slab of one row),
  `--override-kv` of the four kinds;
- with an importance matrix from the workflow's `llama-imatrix`, GGUF and
  legacy `.dat`: IQ2_XXS, IQ2_XS, IQ3_XXS, Q2_K_S, IQ1_S, IQ1_M, IQ2_M,
  IQ3_M, Q4_0, `--include-weights` and `--exclude-weights`; IQ2_XXS without
  one stops with llama.cpp's error, and its dry run warns as llama.cpp's;
- flan-t5-small (F16) to Q4_K_M, Q8_0 (four threads) and IQ4_XS;
- `--dry-run` on the 68 models of the regression list, as Q4_K_M and
  Q3_K_M (the first 10) or Q4_K_M, IQ2_M, Q2_K and MXFP4_MOE (the rest):
  the same types, sizes and logs for all, once nanbeige's loops counted its
  blocks again and phi3's warning about its sliding window was printed, as
  their `load_arch_hparams` do (dflash, dspark, eagle3 and minimax-m3 log
  there too, and are not in the list); gemma 3 270M, LFM2.5 and granite
  3.1 1B-A400M (experts) quantized for real to Q4_K_M and IQ4_XS: the same
  files;
- 20 argument errors (usage, an unknown option or type, a malformed
  `--tensor-type` or `--override-kv`, a bad layer id, `--max-buffer-size 0`,
  a missing or invalid file type, the same input and output, a file that
  does not exist, requantizing without `--allow-requantize`).

One difference is known: with `--override-kv`, llama.cpp's loader prints
`validate_override: Using metadata override ...` for each overridden key it
reads while it loads the hyperparameters; the port reads none of them that
way, so it prints no such line (the file is the same).

## tools/imatrix

`tools/imatrix` is llama.cpp's `llama-imatrix`. The scheduler's eval
callback hands each matrix product to a Goose collector (an `export fn`,
called by the few lines of `tools/eval_hook`), which adds the squares
and the values of its input into per-tensor sums, per expert for
`MUL_MAT_ID`, and saves the file when a count of rows crosses a chunk, in
the middle of a graph as llama.cpp does. Without a GPU the context computes
through a scheduler over the CPU alone, so that the callback is called.
The sums are kept in the order of libstdc++'s `std::unordered_map`, whose
walk sets the order of the warnings ([ADR 0008](../decisions/0008-imatrix-collector-in-goose.md)).
Several chunks go in one batch, one sequence each, as llama.cpp packs them
(`-b` over `-c`); T5 holds one sequence in the port, so for it it stops
and asks for `-b` at most `-c`. The NextN layers
(`--nextn` on a model with them, `--model-draft`) are not ported.

Against the workflow's `llama-imatrix`, the same arguments, each in its own
directory, every file they write is identical byte for byte, and so are
stdout (the ETA, a time, masked) and the tool's own lines on stderr (the
loader's and `common_log`'s other lines, with their timestamps, are not
compared, as for the other programs):
- Qwen3 0.6B: `-c 128` with 16 chunks per batch and with one (`-b 128`),
  `-c 256 -b 128` (two batches per chunk), `-ub 64`, `--chunk 2`,
  `--parse-special`, `--process-output`, `--no-ppl`, `--output-format dat`,
  `-ofreq 2 --save-frequency 2` (the copies, one saved halfway through a
  ubatch), `--in-file` merged into a new run, and files combined without a
  prompt (GGUF with `.dat`, two GGUF, to `.dat`); `--show-statistics` of a
  GGUF and of a `.dat`; `-h`; the errors (no file, no prompt, a bad format,
  too few tokens, `-c 0`);
- granite 3.1 1B-A400M and SmallThinker 4B-A0.6B (experts): the same files,
  GGUF and `.dat`, and the same warnings of partial data, in the same order;
- the 66 models of the regression list, `-c 128 --chunks 2` (16 chunks
  per batch, on the GPU): 54 the same; the 9 recurrent and hybrid ones
  (mamba, mamba2, RWKV 6 and 7, Falcon-H1, Jamba, granite 4.0-H, plamo-2,
  Nemotron 3) the same with `-b 128`, which the port asks them for;
  MiniCPM 2B
  the same file, with a perplexity that differs past its 14th digit (below);
  PLM and flan-t5 stop in both (flan-t5 at the same assertion, with exit
  code 3 there and 1 here).

A perplexity printed with all its digits (MiniCPM 2B's, over 10^100) can
differ in its last ones: llama.cpp adds its threads' partial sums in the
order they finish, the port adds the rows in order.

## Control vectors (--control-vector)

`--control-vector FNAME`, `--control-vector-scaled FNAME:SCALE` (comma
lists) and `--control-vector-layer-range START END`, taken by every
program as llama.cpp's and applied by those that call
`common_init_from_params` there (`tools/completion`, `perplexity`,
`embedding`, `parallel`, `imatrix`, `mtmd_cli`, `tts`, `results`,
`cvector_generator`, the server and `cli` through it): the files' `direction.N` tensors read and summed by their
strengths (`common_control_vector_load`), then, after the context is made,
a tensor for each layer but the first in its layer's buffer, zero where the
files give none, added to that layer's output from START (1) to END (the
layers) (`llama_adapter_cvec`). A file that is not right, or a width that is
not the model's, is reported as llama.cpp reports it, and the program goes
on without the vectors and, the server, without its warmup, as
`common_init_from_params` returns there with its context. The vector is
added where the layer's output is named `l_out`
([ADR 0022](../decisions/0022-control-vector-in-l-out.md)). The server's
disk cache names its files with the vectors, their strengths and range,
as llama-server's.

Compared with `llama-completion`: the 166 tiny models of
`arch_logits_passing.txt` each with a random vector of its width and
layers, greedy, two prompts: 332 of 332 the same (the loop found that
lfm2 and hy_v4 add the vector and inkling2 not). Qwen3 0.6B: a vector, two
with strengths (also 0 and with plain `--control-vector`), two summed, a
layer range and the `0 0` default, and the errors (another width, layer 0,
a name not `direction.N`, F16, 2-D, a layer past the model's, no file, two
widths, `FNAME:SCALE` without a scale): the same text and exit status, and
the same warnings on stderr. The server with a vector: `compare-server.py`
31/31, and its disk cache's four files and their names byte for byte.
`perplexity` (3 chunks of 128), `embedding` (mean pooling), `parallel` (2
clients, 4 sequences) and `imatrix` (its file, byte for byte), with Qwen3
and a vector and without: the same as llama.cpp's. Each against its
llama.cpp program, in its own directory, stdout without its `\r` and the
vectors' lines of stderr without llama.cpp's timestamps: `results` (a
vector, two scaled with a layer range, another width: the file byte for
byte), `mtmd_cli` with SmolVLM 256M and the test jpeg (a vector, scaled, a
layer range, another width), `tts` with LFM3-Audio (the WAV byte for
byte), `cvector_generator` (`--method mean`, its file byte for byte) and
`cli` with Qwen3 (the reply the same; the rest as without a vector):
the same. `tokenize` and `batched` take the options and do nothing with
them, as llama.cpp's.

## LoRA adapters (--lora)

`--lora FNAME` and `--lora-scaled FNAME:SCALE` (comma lists), taken by
every program and applied by those that call `common_init_from_params` in
llama.cpp (the server and `cli` through it, `tools/completion`,
`perplexity`, `embedding`, `parallel`, `imatrix`, `mtmd_cli`, `tts`,
`results`, `cvector_generator`). `llama/lora.goose` is
`llama_adapter_lora_init`: the file's `general.type`, architecture and
`adapter.type`, its `.lora_a` and `.lora_b` pairs (`_norm.weight`
skipped), each weight's shapes, then A and B in a buffer of the weight's
type (the CPU's when the weight is in a repacking one, with llama.cpp's
warning). The adapters are loaded after the model and before the context,
and applied after the control vectors (not when those fail); one that
cannot be loaded leaves the program without a context, with llama.cpp's
errors. The graph adds `scale * B (A x)` to each product of a weight with
a pair (`mm`, `mm_id`: the experts by the same ids) and, for
`token_embd`, `B` times A's rows to the embeddings; the scale is
`scale * alpha / rank`, or the scale with no alpha. Pairs are found by the
weight's tensor, and two adapters are added in the order given
([ADR 0023](../decisions/0023-lora-pairs-by-weight-tensor.md)). Not
written: the INFO lines (the metadata dump, the buffer sizes, the
tensors loaded), which llama.cpp's programs leave out too.

Compared with `llama-completion`: the 166 tiny models of
`arch_logits_passing.txt`, each with a random adapter on all of its
matrices (3982 pairs, `token_embd` too where the output is its own),
greedy, two prompts: 332 of 332 the same. Qwen3 0.6B (stdout, exit status
and the adapters' lines of stderr): an adapter on every layer's matrices,
one on the attention in F16 without alpha, one on the FFN, scaled by 0.5,
0 and -1.5, two at once (also one of them scaled), one with a norm
tensor, one with aLoRA tokens, a prompt of 3000 bytes, with a control
vector and with one of another width (no adapter then), and the errors
(`general.type`, architecture, `adapter.type`, a suffix, half a pair, a
weight the model lacks, a shape, B not transposed, no file, `FNAME:SCALE`
without a scale): the same. Against their llama.cpp programs, each in its
own directory, with an adapter, one scaled and a broken one: `perplexity`
(its chunks), `embedding`, `parallel` (`-c 2048`), `imatrix` and
`results` (their files byte for byte), `cvector_generator` (its file),
`mtmd_cli` with SmolVLM 256M and an image, `tts` with LFM3-Audio (the
WAV): the same, but that with a broken adapter llama.cpp's `embedding`,
`parallel`, `results` and `cvector_generator` go on with no context and
crash, where the port's exit with 1 after the same errors. On the GPU
(Vulkan, against llama.cpp's Vulkan build): Qwen3 with an adapter and with
two, `-ngl 99` and `-ngl 10` (the adapters of the offloaded weights in the
GPU's buffer): the same text.

The server (`server-context.cpp`'s adapters): the server's scales, which
`POST /lora-adapters` sets (the adapters it does not name at 0) and
`GET /lora-adapters` lists, with each adapter's path, task name and
prompt prefix; a request's own `lora` (`[{id, scale}]`, the others at 0;
shown in its `generation_settings` and `/slots`), else the server's; a
slot of one config never in a batch with another's, the batch's applied
before it is decoded; a slot's state, a RAM cache entry and the disk
cache kept with the config they were made with, and not reused by a task
of another (the slot's state cleared, an entry skipped, a save to the disk
skipped and counted when its config is not the start's); the disk cache's
file names with the adapters' files and scales; `--lora-init-without-apply`
(the warmup without them, the first batch with the server's). An aLoRA
(an adapter with `adapter.alora.invocation_tokens`), when a task's
adapters are all aLoRAs and one only: from where its invocation last
starts in the prompt (off when it is not there), the tokens before it
processed without it in a batch that ends there, the cache kept up to it
and across aLoRA configs, its request never paused nor given a donor;
two at once an error; `GET /lora-adapters` lists its invocation's tokens
and text. `scripts/compare-lora.py` against llama-server, Qwen3
0.6B with two adapters, `-np 2 --slots`: 30 requests (the default config,
a request's own, empty, with an unknown id, malformed entries, not an
array, streamed, chat and OpenAI completions, the server's scales changed
and listed, a body not an array), each followed by `GET /slots`, and two
requests of other configs at once, twice: the same (with
`--lora-init-without-apply` too); its `disk` mode, 11 requests of five
configs through a RAM cache of 30 MiB to the disk, the server's scales
changed halfway: the same responses and counters, and the three files and
their names byte for byte; its `alora` mode, two aLoRAs (one invoked by
`<|im_start|>assistant`) and a plain adapter, `-np 1` and `-np 2`: 17
requests (chats that invoke it, prompts that do not, the cache across
them, two aLoRAs, an aLoRA with the plain one, the server's scales), each
followed by `GET /slots`: the same, and the aLoRA changes the replies.
`compare-embeddings.py` with an adapter: the same. A broken adapter or none at the path: the same errors and exit
status.

## tools/cvector_generator

`tools/cvector_generator` is llama.cpp's `llama-cvector-generator`. Each
prompt pair is decoded and the scheduler's eval callback (`tools/eval_hook`,
as llama-imatrix's, making nothing on a data stack) keeps the layers'
outputs, the nodes llama.cpp names `l_out`: the port's graphs now name them
too, where each architecture's llama.cpp graph does (the layer's output; a
feed-forward layer's alone in nemotron_h; none in plamo2). Their
differences, without the rows with no value above 1e-6, give each layer's
direction by their mean or by PCA: power iteration in a ggml graph on the
CPU, from a random start drawn as libstdc++'s `std::default_random_engine`
and `uniform_real_distribution<float>` draw it (the same values as a g++
build for the same seed), seeded with `time(0)` at each layer.

Against the workflow's `llama-cvector-generator`, each in its own directory
with the default prompt files, `-c 512`:
- `--method mean`: the same file and stdout on 57 of the 66 models of the
  regression list; the others stop in both (the layer count's assertion on
  dfm-mimir, gemma-4, Nemotron 3 and plamo-2, a full ggml context on
  RWKV 6 and 7 and gemma-3n where the port stops at the layer count, PLM
  and flan-t5), with exit code 3 there and 1 here;
- PCA (`--pca-iter 100 --pca-batch 20`, both run at once): the layers whose
  PCA starts in the same second on both sides give the same direction (20,
  13 and 11 of Qwen3's 27 in three runs), the others another start, often
  the same direction with the sign flipped; the rest of the output is the
  same. The seed is the clock, so llama.cpp's own runs differ as well;
- the errors: an unknown `--method`, PCA iterations not a multiple of the
  batch, a missing prompt file; prompt files of different lengths (the
  same file; llama.cpp prints six values of an empty tensor, from memory it
  never wrote). `-h` differs in the program's path alone.

## tools/export_lora

`tools/export_lora` is llama.cpp's `llama-export-lora`: the base model's
tensors in name order, each copied or, where every adapter has its
`.lora_a` and `.lora_b`, dequantized to F32 and added `scale * B·A` per
adapter (`B·A` the other way round for `token_embd`) in one ggml graph on
the CPU, then cast to F16 (F32 and BF16 keep theirs). `--lora`,
`--lora-scaled`, `-v` and `-lv` are taken only by it; the other programs
still refuse them as not ported.

Against the workflow's `llama-export-lora`, each in its own directory, with
synthetic adapters for Qwen3 0.6B (F32 rank 8 with an alpha, F16 rank 4
without, one of `token_embd`): the merged files are identical byte for
byte, and so are stdout, stderr and the exit codes, for one adapter, two
at once, `--lora-scaled`, the token embeddings with `-t 3`, `-lv 1` (no
tensor list), `-v` and the default output name; and for the errors: no
base file, a model given as an adapter (the output left empty, as there),
adapters of different tensors, an architecture mismatch, a malformed
`--lora-scaled` and a scale that is not a number. `-h` differs in the
program's path alone.

## tools/rpc_server

`tools/rpc_server` is llama.cpp's `ggml-rpc-server`: its arguments, the
devices it picks, and ggml's RPC server itself (`ggml/rpc` builds
`ggml-rpc.cpp`, `transport.cpp` and `log.cpp` unchanged, with CMake's
defines), reached through the RPC backend's reg as llama.cpp reaches it.
The RPC backend is not in the port's registry, as in no build the port is
compared with. The reference is the workflow's `llama-cpp-rpc`, a CPU build
with `GGML_RPC` (a Vulkan one would add `--rpc` to every program's options);
the port's server is run with `-d CPU` to serve the same device:
- the same output and exit code for `-h`, starting (`-d CPU`, `-t 2`, a
  device named twice, `CPU/`), `-H localhost` (its warning), `-c` with
  `LLAMA_CACHE` (the cache's path), and the errors: an unknown device (the
  port lists its Vulkan device too), `-t 0`, `-t abc` and a number past an
  int (libstdc++'s `terminate` message, exit code 3), `-p 0`, `-p 70000`,
  a missing value, an unknown argument;
- the workflow's `llama-completion --rpc` with all the layers on the
  server (`-ngl 99`), greedy: the same text from either server, on Qwen3
  0.6B, qwen2.5 0.5B, granite 3.1 1B-A400M (experts) and gemma-2 2B with a
  3000-byte prompt, and on Qwen3 with `-t 2 -c`, whose cache gets the same
  file.

`scripts/build.sh` puts the C++ runtime the programs link to
(`libstdc++-6.dll` and the rest, from the gcc that built them) beside them,
as llama.cpp's build and the release do: Windows otherwise loads the first
one on PATH, which in Git's shell is another gcc's, and ggml-rpc's
`std::ofstream` crashed the server in it.

## tools/llama_bench

`tools/llama_bench` is llama.cpp's `llama-bench`: every combination of the
parameters given (each a list or a range: `1-64*2`), each test timed `-r`
times after a warm-up, as a markdown table, CSV, JSON, JSON lines or SQL
(`-o`, and `-oe` to stderr). The model's description (`llama_model_desc`:
the architecture, the type each architecture's `load_arch_hparams` gives it,
the file type, guessed as the loader guesses it), size and parameters are
the model's own now (`model::desc`, `size`, `n_params`). What the port
cannot run yet is refused before the test runs
([ADR 0007](../decisions/0007-llama-bench-refuses-what-the-port-cannot-run.md)),
and a depth is read again instead of restored from a saved state (not
timed).

Against the workflow's `llama-bench`, the same arguments, with the times,
the build's commit and number masked (stderr's `\r\n` read as `\n`):
- the description, size and parameters of the 68 models of the regression
  list: the same for 66; flan-t5-small fails in both (llama-bench does not
  run the encoder), and PLM is an architecture the port does not have (and
  fails in llama.cpp too);
- `-p 16 -n 4 -d 0,8 -o jsonl --progress` on the 68 models: the same
  output and progress lines for 66, the same two failing (minicpm3 and
  gemma-4 crashed at first: making the second context's thread pool freed
  the first before the CPU backend paused it, `lg_use_threadpool`, now in
  the other order);
- on Qwen3 0.6B, the five formats, `-oe`, `-pg`, a depth, `-b`/`-ub`/`-t`
  lists, `-fa 1,auto`, every parameter at its default given explicitly,
  `-dev vulkan0 -ts 1 -ot ...=CPU`, `-ngl 0`: the same output and progress
  lines;
- 30 argument errors (ranges with a 0 step, `|` as the operation, a
  negative or non-numeric value, an unknown cache type, device, buffer type
  or format, a bool of 2, a missing value, `--help`, `--list-devices`): the
  same messages, usage, exit code, and the Vulkan lines where llama.cpp
  prints them (the registry made where llama.cpp first uses it);
- a model loaded again between tests (`model::free`, then `model::load`):
  `-ngl 0,99,10`, `-m` Qwen3, gemma 3 and LFM2.5 together, `-lm
  auto,none,mmap`, `--repack 0,1`, `-ot` groups, `-lzm on,off,auto` with
  `-lm mlock`: the same output; gemma-4 E2B (3 GB) loaded six times in a
  run, with no memory left behind;
- the threads' parameters (`-C` lists with `--cpu-strict 0,1 --poll
  0,50`, `--prio 1`, `--numa distribute`), now run rather than refused:
  the same output; an invalid mask the same error (llama.cpp's line of
  parse_cpu_mask after it, written by its log's thread).

The speed, its defaults (pp512, tg128, five repetitions) on Qwen3 0.6B, two
runs each: llama.cpp 569.0–576.0 and 63.6–65.2 t/s, the port 568.8–569.2
and 64.3–65.6 t/s. Measured again on 2026-12-05, generation was 3 to 5%
below (64.0–64.8 against 66.3–68.4 t/s), with the build of 2026-11-30 as
well, and at the reference's pace once the logits were not read: the port
waited for the graph, then went back to the GPU for them. As
llama_context::decode does, the outputs are now read without waiting
(`ggml_backend_tensor_get_async`, right after the graph's
`ggml_backend_sched_graph_compute_async`) into a buffer of the GPU's
pinned host memory (llama.cpp's `buf_output`), then one wait for both, and
copied out; the logits' array is only zeroed when its size changes.
Three runs each, alternated: tg128 69.0–69.6 against 68.3–68.9 t/s and
pp512 551–571 against 551–571 (`-fa 1`), 64.2–65.3 against 64.6–65.5 and
637–656 against 634–649 (`-fa 0`). The same outputs as before: the 68
models with `-ngl 99` and `-ngl 10`, perplexity, parallel, tts (logits and
embeddings), mtmd_cli and the server.

## tools/gguf_split

`tools/gguf_split` is llama.cpp's `llama-gguf-split`: a GGUF file split into
files of at most `--split-max-tensors` tensors or `--split-max-size` bytes
(the metadata in the first, `--no-tensor-first-split` leaving it without
tensors), or a split's files merged back into one (`--merge`, deleting each
after it is copied with `--delete-splits`); `--dry-run` prints the plan.
The tensors are copied in pieces of 64 MiB (`llama/platform`), not read
whole. Against the workflow's `llama-gguf-split`, the same arguments, 23
cases each on Qwen3 0.6B and granite 3.1 2B: splitting by tensors and by
size, with no tensors first, a dry run, a 1M limit (226 files); merging,
dry, with `--delete-splits`, onto an existing file, with a file that is not
of the set, a truncated one, a missing one, a file that is not a split, a
name that is not the first split's; and the argument errors. The files are
identical byte for byte (the merge cut short by the truncated split too),
and so are stdout, stderr (llama.cpp's `\r\n` read as `\n`, as
`scripts/compare-completion.sh` reads them) and the exit codes. `--version`
prints the port's line, as the other programs do.

## tools/results

`tools/results` is llama.cpp's `llama-results`: the prompt is decoded with
every token an output, and its tokens, logits and the model's path are
written to a GGUF file (`-o`); with `--check` the file is read back instead
and compared with the logits by their normalized mean squared error, OK
below 1e-6. Against the workflow's `llama-results`, the same arguments: the
files are identical byte for byte on Qwen3 0.6B (a short prompt, `-ngl` 0,
10 and 99) and on Qwen3 0.6B, gemma 3 270M, LFM2.5 230M, granite 3.1 2B and
SmolLM3 with a 3000-byte prompt (`-ngl` 0 and 99); each side's `--check` of
the other's file prints OK. The CPU-only reference is not comparable: the
port keeps the GPU with `-ngl 0`, as the Vulkan build does.

## tools/tokenize

`tools/tokenize` is llama.cpp's `llama-tokenize`: the vocabulary alone is
loaded (no weights), and a prompt from `-p`, `-f` (read verbatim, its
escapes processed) or `--stdin` is written as its tokens and pieces, or as
a list of ids with `--ids`; `--no-bos`, `--no-parse-special` (special tokens
are parsed by default there) and `--show-count` as in llama.cpp. On a
Windows console a piece goes out as UTF-16, and one that is not UTF-8 in
hex, as `write_utf8_cstr_to_stdout` writes it.

On the 68 models of the regression list, seven runs each (a prompt with
accents, CJK, an emoji, a special token and `<0x41>`, with `--ids`,
`--show-count`, `--no-bos`, `--no-parse-special`, a file with and without
escapes, stdin) write what `llama-tokenize` writes. It found a difference in
the tokenizer itself: a pre-tokenizer regex that llama.cpp runs through
`std::wregex` gets the codepoints copied into a `std::wstring`, whose
`wchar_t` is 16 bits on Windows: an emoji (U+1F999) becomes U+F999, which
AFMoE's CJK range then takes, and so Trinity split " 🦙" as " " and "🦙".
The port kept the bits a `wchar_t` keeps there (ADR 0006), until llama.cpp
8f3abefc7 replaced `std::regex` with its own engine, which works on whole
codepoints everywhere (below).

### The pre-tokenizers

At 8f3abefc7 a BPE pre-tokenizer's patterns are built in C++ with the
small language of `llama-vocab-regex.h` (sets, `+`, `|`, `opt`, `rep`,
lookaheads, `icase`) and matched by its own engine: Thompson's construction
and a Pike VM, leftmost-first, with no backtracking. `llama/vocab_regex.goose`
ports the engine; `scripts/gen-vocab-pre.py` translates
`llama_vocab_get_bpe_pre` into Goose calls of it (`llama/vocab_pre.goose`),
choosing set union or alternation for `|` and the conversions from a
character or a set as C++'s overloads do, so a new pre-tokenizer upstream
needs no hand conversion; `llama/unicode.goose` has the hand-written
splitters (gpt2, the llama3 family, kimi-k2, flint, raon, youtu, digits,
CJK) that stand for some of the patterns. `tests/unicode` is llama.cpp's
test-unicode: NFC and UTF-8, the engine on a few patterns (case classes,
`icase` with Unicode case folding, byte encoding, a lookahead with empty
matches), each splitter against the engine on 300 random texts of many
scripts (22200 splits), long runs, and every pre-tokenizer against Hugging
Face's splits of the 3864 texts of `tests/data/pre-tokenizer` (179367
splits; the texts where llama.cpp differs from Hugging Face are left out,
as llama.cpp's test does). Against llama.cpp itself, `tests/unicode --dump`
and `scripts/dump_pre_splits.cpp` (built on the reference's `libllama.a`)
write every type's split of every text, those left out included: the
270480 lines are the same. The 15 SPM and BPE test vocabs give the same
tokens, and `tools/tokenize --ids` the same ids as `llama-tokenize` on
16 local models of as many pre-tokenizers (gpt2, qwen2, k2-horizon,
spark2.5, gemma-4, tiny-aya, exaone4, tekken, afmoe, t5, jais, hunyuan,
smollm3, bloom, phi-3, internlm2).

## tools/perplexity

`--kl-divergence-base FILE` (`--save-all-logits`) writes, as the perplexity
is computed, the file llama-perplexity writes: `_logits_`, `n_ctx`,
`n_vocab`, `n_chunk`, the tokens, then each scored row's log-probabilities
(its scale and smallest value as two floats, each quantized to 16 bits by
the 1.5*2^23 rounding trick); its perplexity is the one that form gives.
`--kl-divergence` reads such a file (its tokens, so no text is needed),
decodes the chunks as the perplexity does (several in a batch, a sequence
each, capped at the context's), and compares the model's distributions
with the base's: each chunk's PPL, ln(PPL(Q)/PPL(base)), KL divergence, the
RMS of the change of the right token's probability and the share of the
same top token, with their uncertainties, then (from 100 rows) the
perplexity, KL and Δp statistics with their percentiles, in llama.cpp's
float and double arithmetic. The rows are summed in their order, where
llama.cpp sums each of its threads' share as the thread ends. Compared
with llama-perplexity: the base file of LFM2.5 230M Q8_0 (`-c 256`, 4
chunks of the README, 66.6 MB) and of Qwen3 0.6B (`-c 128`, 3 chunks), the
same bytes, and the same stdout; the KL of LFM2.5 Q4_K_M against its Q8_0
base, the same stdout with `-b 1024` (four chunks a batch), `-b 64` (four
batches a chunk; but for the ETA), `--chunks 2`, a file of a larger
`n_ctx` than `-c` (its error, then the same results), a file of fewer
than 100 rows (no statistics), each program reading the other's file, and
no file, a file of another kind and one that is missing (their errors);
Qwen3's KL against its own base, the same.

`--hellaswag` (`--hellaswag-tasks`, 400 by default) scores HellaSwag's
tasks of 6 lines, picked at random as llama.cpp picks them (std::mt19937
seeded 1, `uniform_int_distribution` as libstdc++ draws it: Lemire's
method), each ending by the mean log-probability of its tokens (the first
by a float softmax, the others in float as `compute_logprobs`), the four
endings of a task sharing its common prefix in four sequences, as many
tasks a batch as fit (at least 4 sequences, a unified cache, sub-batches
of `-b`); the running acc_norm with its Wilson interval. Compared with
llama-perplexity over `hellaswag_val_full.txt` (scripts/get-hellaswag.sh):
LFM2.5 230M and Qwen3 0.6B with 40 tasks, LFM2.5 with `-np 8` (two tasks a
batch), `-b 64`, `-c 16` (a task that does not fit) and a file whose lines
are not a multiple of 6: the same stdout.

`--winogrande` (`--winogrande-tasks`, all by default) reads the CSV as
llama.cpp does (four commas outside quotes, the blank `_`, an answer of 1
or 2, the last line only when a newline ends it), picks the tasks at
random with llama.cpp's float arithmetic over mt19937, puts each task's
two sentences in two sequences sharing their prefix, and scores each by
the mean float log-probability of its tokens after the choice (from the
choice when what follows it is three tokens or fewer), the last token
left out, with llama.cpp's `size_t` arithmetic; then the final score
from 100 tasks. Compared with llama-perplexity over
`winogrande-debiased-eval.csv` (scripts/get-winogrande.sh): LFM2.5 with
150 tasks (and the final score), Qwen3 with 120, LFM2.5 with `-np 16 -b
64`, and a file that is not that CSV: the same stdout and score.

`--multiple-choice` (`--multiple-choice-tasks`, all by default) reads the
binary datasets of ikawrakow/validation-datasets-for-llama.cpp from `-bf`
(now ported: the file as it is, its size told on stderr): the tasks'
offsets, each task's question and answers (u32-sized strings) and labels,
all of them or some picked at random with llama.cpp's float arithmetic
over mt19937, seeking to each; each answer after the question, the
answers sharing their prefix in a sequence each (`-np` at least as many,
else llama.cpp's error), scored by the mean float log-probability of its
tokens; the progress dots, the running accuracy, then the final result
and random chance. Compared with llama-perplexity (LFM2.5 230M): all of
ARC-Challenge's validation tasks with `-np 4` (the error at its first task
of 5 answers) and `-np 8`, 120 random tasks of TruthfulQA with `-np 16`,
and all 817 of TruthfulQA's with `-np 16` (the tasks prepared at once past 500): the same stdout and final lines.

`--ppl-stride N` is perplexity_v2: the context half a stride larger,
windows of the context's size every N tokens, each token output and the
last N of each scored by a float softmax and a float log; no BOS (llama.cpp
sets it after the decode and restores it before scoring). A window larger
than a sequence's cells (several sequences of their own cells, with a
`-b` above `-c`) fails llama.cpp's decode, and perplexity_v2 returns
without a word; the port does the same. `--ppl-output-type 1` prints a
line per chunk, its position and perplexity (with the mean and deviation
of the log-likelihood in the default mode). Compared with
llama-perplexity (LFM2.5 230M Q4_K_M and Qwen3 0.6B, the README): strides
of 64, 32 and 50 with `-b` 256, 128 and 100 (one or several batches a
window), output type 1 in both modes, a window that does not fit and a
text too short: the same stdout but for the ETA's time.

`tools/perplexity` is llama-perplexity's default mode. Over the first chunks of llama.cpp's README at `-c 512`, with
`-b 512` and `-b 128`, it prints the same perplexities as llama-perplexity
for all three architectures. It scores the logits on a pool of Goose
threads, as llama.cpp does with its own; with gemma3's 262k-token
vocabulary that is as much work as the model. Run time is within 10% of
llama-perplexity's (4.9 s against 5.4 s for gemma-3-270m, 4 chunks).
Both tools default to llama.cpp's thread count (half the logical CPUs
above 4); `-t` sets it. Its stdout is llama-perplexity's but for the ETA's
time (the ETA after the first chunk, the chunks, the blank lines), and
"Final estimate" goes to stderr, as `LOG_INF`. `n_batch / n_ctx` chunks go
in one batch, a sequence each in a context of that many times `n_ctx`, as
llama.cpp packs them; T5 holds one sequence in the port, so for it it
stops and asks for `-b` at most `-c`, as imatrix does. Against llama-perplexity, Qwen3 0.6B and gemma-3-270m on llama.cpp's
README: `-c 128` (16 chunks a batch), `-c 512` (4), `-b 512` (1), `-b 128`
(4 batches a chunk), `-c 256 -b 1024 -t 4`: every chunk's perplexity and
the final estimate the same, and the line that states `n_ctx`,
`batch_size` and `n_seq`; the time of 32 chunks of 128 with gemma-3-270m,
three runs each, alternating, 5.9 to 6.5 s against 5.8 to 5.9 s.

## tools/batched and tools/parallel

`tools/batched` and `tools/parallel` are examples/batched and
examples/parallel, on one cache unified for all the sequences with `-kvu`,
else split into a stream per sequence. Each cell of the cache
keeps a position and the set of sequences it belongs to, so a shared prompt
is stored once, and cells are taken as `llama_kv_cache::find_slot` takes
them. When a batch has tokens of several sequences, each sequence's queries
attend to the rows of its own cells (`ggml_flash_attn_ext_rows`), as in
llama.cpp. The logits depend on which tokens share a batch, so both sides
must decode the same batches to be compared: `tools/parallel` with 3
clients, 5 requests, a shared system prompt and greedy sampling logs the
same requests and responses as llama-parallel on 23 attention-only models
of the table above (gemma-3's sliding window among them), and on Qwen3 0.6B
also with a seed, without the shared prompt and with `--junk`;
`tools/batched` writes the same 4 sequences as llama-batched.

At llama.cpp 8f3abefc7 the rows of a single sequence are listed in the
order of their positions, those of several in cell order (`get_seq_cells`):
a freed cell taken again does not change the order of the attention sum.
And a cell shared by several sequences is taken again once the window
hides it from all of them, each losing the positions up to it (ce94c097b).

Without `-kvu`, each sequence has a stream of `n_ctx / n_seq_max` cells
(padded to 256) of its own, in the same tensors, one stream after another,
as `llama_kv_cache` with `n_stream > 1`: a batch splits into ubatches of the
same number of tokens of consecutive sequences (`split_equal`, sequential),
each sequence's queries attend to its stream's cells through a view of the
streams the ubatch touches, and copying a sequence to another stream copies
the stream's cells, keys and values. `tools/parallel` without `-kvu` logs
the same requests and responses as llama-parallel with Qwen3 0.6B (3 and 4
clients, 40 to 128 tokens, also with `-pps`) and gemma-3 270M, whose
sliding-window layers have a stream each too; with a context too small for
the prompts, both retry with smaller batches and fail alike. `tools/batched`
without `-kvu` fails as llama-batched does, since its prompt belongs to all
the sequences at once.

With several streams llama.cpp's cache tensors are `[n_embd, cells,
n_stream]`, and a ubatch's keys and values are written through a reshape of
them into rows (`cpy_k`, `cpy_v`). The port writes through the same reshape:
without it, ggml-vulkan's reordering of the graph (`graph_optimize`, which
follows views) placed nodes otherwise, fused others, and gemma-3n's and
gemma-4's logits moved by up to 1.4 (found by llama-imatrix, whose values
then matched with `GGML_VK_DISABLE_GRAPH_OPTIMIZE` only). `tools/parallel`
without `-kvu` (3 clients, 5 requests, greedy) then logs the same requests
and responses as llama-parallel on Qwen3, gemma-3 4B, gemma-3n, gemma-4,
Trinity Nano and tiny-aya.

### Recurrent models with several sequences

A recurrent model keeps a state per sequence, as `llama_memory_recurrent`
([ADR 0024](../decisions/0024-recurrent-state-per-sequence.md)). Each
sequence has a cell, and `find_slot` puts each ubatch's sequence sets in
consecutive cells from the head. The graph copies the states each set
starts from (`s_copy`), zeroes a new one, and reads and writes `n_seqs`
states from the head on. Each recurrent builder works on `[.., n_seq_tokens,
n_seqs]`: lfm2's short convolution, mamba and mamba2 (with falcon-h1,
granite-hybrid, jamba and nemotron-h), the gated delta nets (qwen35,
qwen3next, zonos3, clover), KDA (kimi, bailingmoe3), plamo2, raon1, zaya1,
qwen4exp's PLE convolution, inkling2's convolutions, minimax-01's lightning
attention (its decays per sequence, written at each sequence's index in
the ubatch as llama.cpp writes them), rwkv6, rwkv7 and arwkv7 (rwkv7's time
mix with one row of shift, RMS norms and qwen's SwiGLU: ARWKV-R1-1B5 Q4_K_M,
the three prompts, a prompt of 2000 characters in ubatches of 64 and
perplexity at `-c 128`, the same). A batch splits as
llama.cpp splits it: `split_equal`, sequential for a pure recurrent memory
and for a hybrid with a stream per sequence, not for a hybrid's unified
cache; `split_seq` with embeddings. A model without attention layers has no
KV cells: its positions are its states'. A state saved or loaded
(`llama_state_*`, slot files) holds the cells of its sequence.

The two fixes this needed outside the recurrent code:

- On the CPU alone, attention over the cache's rows (`fused_kv_rows`) is
  now resolved as llama.cpp's probe resolves it there: on with a unified
  cache, or with QSA and one sequence. Before, it was left on, and qwen4exp
  with several streams asserted.
- A model whose attention layers all have a sliding window (the tiny
  lfm2) reads only the window cache's rows. With `-kvu`, the port then
  wrote the dense mask in place of those rows.

Compared on the 30 recurrent tiny models of test-llama-archs:

- One sequence, against llama-completion (two prompt lengths): 60/60.
- `tools/parallel -np 2 -ns 4` and `-np 4`, the responses (llama-parallel
  writes them to stderr): 29/30. kimi-linear is the other, where
  llama-parallel fails an assertion (`ggml_can_repeat`) and the port answers.
- With `-kvu`, np 2 and 4: 26/30 at first. kimi-k31 (also topk8) and
  mistral-large4 (also topk8) failed on the port's main branch too, recurrent
  or not. The DSA attention reads a dense mask over the cells, in every
  graph (`llm_graph_input_attn_k_dsa`). The port's decoding did, but its
  reserved graphs gave those models the rows of a unified cache. Now one
  test (`reads_rows`) decides for every graph. deepseek32, dots3note,
  glm-dsa, mistral-large4, kimi-k31, glm5-next and xing4_0 (with and
  without topk8) then give llama-parallel's responses with and without
  `-kvu`.
- inkling2 and minimax-01, recurrent too, were not in the first list:
  np 1, 2 and 4 and `-kvu`, the same.
- Over all 170 tiny models, two more were found, neither of them recurrent.
  grok with `-kvu` stopped: the context measured for the fit kept flash
  attention, which `llama_init_from_model` turns off for Grok. hy_v4_flash
  with a stream per sequence failed an assertion: llama.cpp makes its
  cache unified there, with a warning ("needs a unified KV cache"), and now
  the port does too. Both now give llama-parallel's responses and lines.
  Besides kimi-linear, the rest that differ are dream, llada and rnd1
  (diffusion models, which only `tools/diffusion_cli` runs); gpt2, mpt and starcoder, where both sides fail
  the same assertion; and deepseek4 and deepseek41 with `-kvu` (their
  compressed caches with several sequences in one cache, not ported).
- moshi with `-np 4` differed at first. Every layer of it has a window, and
  the port's check that a batch fits did not count the cells the window
  hides. Its streams of 256 cells then seemed too small for the prompts,
  and the port retried with smaller batches until it failed. Now, with
  such a cache, the check places the batch's ubatches in their cells and
  takes them back, as `llama_kv_cache::prepare` does: 169/170 with `-np 4`
  (kimi-linear is the other).
- With a context smaller than a batch (`-c 256` or `-c 512`, `-np 4`),
  llama-parallel stops in `common_batch::get_sub_batch`. Its batch holds the
  context's `n_batch`, at most the `n_ctx` given, so the parallel's batch
  of 972 tokens does not fit in it. The port stops with the same message
  and exit status (on Qwen2 and moshi's tiny models).
- `tools/batched -np 2 -kvu` on minimax-01: llama-batched fails an
  assertion (`set_rows`, an index out of range) and the port answers. On
  mamba and mamba2, both fail (coupled sequences need the non-sequential
  split a pure recurrent memory does not make); only how much of stdout
  llama.cpp writes first changes from run to run.
- `tools/batched -np 2 -kvu`: qwen4exp (also topk8) is the exception.
  llama.cpp fails an assertion there (its PLE n-gram embeddings do not take
  tokens shared by several sequences), and the port stops with the same
  message.

On real models, against llama.cpp's programs:

- `tools/parallel -np 1` and `-np 2`: the same responses with RWKV-6 1.6B
  and RWKV-7 1.5B.
- `tools/perplexity -c 128 -b 512` (four chunks a batch): every chunk's
  perplexity and the final estimate are the same, on LFM2.5 230M, Mamba
  130M, granite-4.0-h 350M, RWKV-6 and RWKV-7.
- `tools/imatrix`, the same arguments: the GGUF files are identical byte
  for byte, on LFM2.5, Mamba and granite-4.0-h.
- The server (`scripts/compare-server.sh`, 31 requests and ten chats
  through the prompt cache): the same on LFM2.5 with 4 slots in one cache
  and with `-np 4`, and on granite-4.0-h and Mamba 130M with 4 slots.
- `scripts/compare-slots.sh` on LFM2.5, with 1 and 2 slots: the same,
  each server restoring the other's files.
- `scripts/compare-spec.sh` on LFM2.5 with 4 slots: 0 different in the 9
  runs.
- Prompt sharing, exact (a 4400-token prompt and one to three requests
  sent while it is processed): the same waits, copies, replies, cached and
  evaluated tokens on LFM2.5 and granite-4.0-h. Qwen3 0.6B, not exact,
  stays the same.

Over the 68 models of the regression list on GitHub, this branch gives
the same as before. The server's requests (`-np 1`, and its 4 slots) and
the slot files: 66/68. completion's `--prompt-cache`: 67/68. PLM differs
as always. gemma-3n differs on Intel Xeon runners (6975P-C, 6973P-C, and
now also a Platinum 8573C), as on the main branch, and is the same when
run again on an AMD EPYC 9V45.

Four requests at once differ from the same four served one after another
on both servers, since which tokens share a ubatch changes the states' last
bits. The port's replies are among the ones llama-server gives from run to
run.

## tools/embedding

`tools/embedding` is examples/embedding: each line of the prompt a sequence
of one batch, in a cache unified for them, every token output; with pooling
(`--pooling`, else the model's), one row per sequence. The context pools as
llama.cpp's graph does (`build_pooling`): mean as the product of the
transposed hidden states and a matrix of each sequence's weights, cls and
last as the rows of a sequence's first and last position, the head left
out of the graph, with as many pooled rows as llama.cpp's context gives
(the larger of 64 and its sequences: 256 here), so that the graph is the
same. The rows are normalized as `common_embd_normalize` does (each product
in float, the sums in double) and printed in llama-embedding's formats.

`scripts/compare-embedding.sh` runs 26 cases on both: each pooling type
(and none) on one line and on three, each normalization (-1, 0, 1, 2, 3),
the formats `json`, `json+`, `array` and `raw` (with the int16 range too),
a separator of its own, `--verbose-prompt`, and the errors of `--pooling`
and `--attention`. The output is the same, byte for byte, on Qwen3 0.6B and
InternLM2.5 1.8B. Each architecture names its hidden state before the head
(`t_embd`), as each of llama.cpp's models does: the builders that end in
the model's head name the hidden state they give it (`lm_head`), minicpm3
the one before the head's scale, as llama.cpp's. Over the local models
(mean pooling on three lines, last on one), 55 give the same output as
llama-embedding: ERNIE 4.5, EXAONE 3.5 and 4, GLM-OCR, K2-Horizon, Mellum,
MiniCPM 2B and 3, Nanbeige, Nemotron-Mini, OLMo and OLMo 2, OpenELM, Phi
3.5 and 2, Qwen, Qwen2-VL, Qwen2.5, Qwen3, Qwen3-VL, Refact, SmallThinker,
SmolLM3, SmolVLM, Spark, Trinity, AFM, BitNet, BLOOMZ, gemma 1, 2, 3, 3n
and 4, glm-edge, GPT-2, granite 3.1, InternLM2.5, Jais, limite, Ministral
3, openPangu, PLaMo 3, Pythia, Replit, StableLM 2, StarCoder 2, Hunyuan,
tiny-aya and others; the hybrids (Falcon-H1, Jamba, granite-4.0-h, PLaMo 2)
and the models that are recurrent only (Mamba, Mamba 2, RWKV 6 and 7) on
one line, their cache holding one sequence. Those last failed at first: in
a unified cache the port set the attention's rows, which a model without
attention layers does not have in its graph; it sets them only when the
graph has them now. The builders that do not end in the head refuse
embeddings.

It runs `--fit` before it loads the model, as `common_init_from_params`
does for llama-embedding (it did not: the context's size could then differ,
with a custom YaRN scaling for one). qwen35's embeddings are its projection
(`cls.output`, of `embedding_length_out` rows when the model gives it), as
llama.cpp's graph makes them; the port gave the hidden state before it.
Every tiny model of test-llama-archs with `--pooling none` (the hidden
states in JSON, a 20-word prompt): 162 of 170 the same; the 8 others are
deepseek4 and 41 and the diffusion models, which the port's embedding does
not take yet (it exits with an error where llama-embedding gives them).
llama-embedding's JSON can come out cut at its exit (its log thread), so
these runs take the longest of up to three of llama.cpp's.

`--attention non-causal` (and `causal`): the context's attention type
(cparams.causal_attn) reaches the mask of every ubatch, the model's own
setting when it is not given. scripts/compare-embedding.sh with
`--attention non-causal` and with `--attention causal`, on Qwen3 0.6B
Q4_K_M, bge-small-en-v1.5 Q8_0 (whose output llama.cpp does not change
either) and llama-embed's tiny models: 0 different in each.

Not ported: rank pooling (rerankers, with their classifier head), a stream
per sequence (`-np` without `-kvu`), and more than 64
lines in one batch (the port's sequences are bits of a 64-bit word). A
batch pooled by its mean in several ubatches (`--attention causal` with a
small `-ub`) fails an assertion in llama.cpp; the port refuses it.

### The server's embeddings (/embedding, /v1/embeddings)

With `--embeddings`, `/embedding`, `/embeddings` and `/v1/embeddings` give
an input's embedding as llama-server does (`handle_embeddings_impl`): the
text or tokens of `input` (or `content`, which is not OAI's), the
pooling's row normalized (`embd_normalize`, else `--embd-normalize`), or
each token's hidden state without pooling (not OAI's then), floats or
base64 (`encoding_format`), the request's `model`. The task keeps no cache
(`is_stateless`): its slot forgets its tokens when it answers. Its prompt
is read in one ubatch, or with last pooling in as many batches as it
takes (`can_split`), and only slots of one task share a batch
(`can_batch_with`): an embedding never shares one with a completion, nor
`/infill` with `/completion` (the port mixed those before). The context
outputs every token's hidden state for that batch (`llama_set_embeddings`)
and pools it; with `--embeddings` the outputs of a batch are its tokens
(`n_outputs_max`).

Several inputs in one request are a task each (`rd.post_tasks`), given
the free slots in their order (`get_available_slot`) and decoded in one
batch, as llama-server does, since a batch's sums are not the same for
other neighbours; those beyond the slots wait for one (deferred), and the
answers are put back in the inputs' order. The errors a task would fail
with are found first, in their order. Without pooling a batch of several
ubatches keeps the hidden states of all of them, as llama.cpp's output
buffer does.

`scripts/compare-embeddings.py` sends 30 requests to both (Qwen3 0.6B),
with each pooling (mean, cls, last, none): the three routes, a text, an
array of one, tokens, base64, each normalization, a model's name, three
inputs, six (more than the slots), arrays of tokens, completions before,
between and after, and the errors (no input, a wrong format, an empty
input, an input longer than a ubatch, alone and among others); a server
without `--embeddings` refuses them alike. The responses are the same,
and compare-server's 31 requests still are.

An input can be OAI content parts (`{"content": [...]}`,
`tokenize_oai_content_array`): their texts joined, a marker for each image,
and the images through mtmd as in a chat. The images are encoded as the
request comes, since its tasks wait for slots and mtmd's chunks are the
last request's by then; each task takes its own, decoded on their own
before its text as `process_mtmd_chunk` does. The errors are
llama-server's, with its status: an image that is no image, bare base64
that decodes to nothing, and audio are runtime errors there (500s), not
an array of parts and a part of another type are 400s. With
`LLAMA_MEDIA_MARKER=<__media__>`, `scripts/compare-embeddings.py` adds 8
cases of text parts, and with an image (its third argument, both servers
given `--mmproj`) 10 more: an image before a text and after it, alone,
among inputs of text, five inputs of the image (more than the slots), two
images in one input, a completion after them, and the errors of a bad
image, an empty URL, a `file://` URL and two images in one input (past a
ubatch with gemma-3). The inputs that fail go last: llama-server launches
their tasks and so takes slots the port does not (above), and an input with
an image gives another embedding in another slot, in llama-server too (the
same request twice in a row gives two values there, and the port the same
two). The slots each task takes and the task numbers are the same in both
logs (`launch_slot_: ... processing task`, which the port now writes too) up
to the first input that fails. With SmolVLM 256M (mean, last and
cls pooling) and gemma-3 4B (mean), on the jpeg of llama.cpp's tests: the
same. gemma-3 found that the port made context checkpoints for any task
(a sliding window): an embedding's prompt was cut 4 tokens before its end
for one, and only its last part was read; llama-server makes them only for
completions, and so does the port now (gemma-3 270M, the 38 cases the same). Not video, which llama-server built with a video decoder reads, nor
images in `/rerank`.

### Reranking (/rerank, --rerank)

Rank pooling is a reranker's (`build_pooling`'s rank): the last token's row
of each sequence of the ubatch (a causal reranker), through the
classifier's head (`cls.output`), and qwen3's softmax over its labels (yes,
no); a row of `n_cls_out` scores per sequence. With `--rerank` (embeddings,
rank pooling) `/rerank`, `/reranking`, `/v1/rerank` and `/v1/reranking`
score each document against the query, as llama-server does
(`handle_rerank_impl`): a task for each document, the model's rerank
template filled with them (`format_rerank_template`), or the query and the
document between the vocabulary's BOS, EOS and SEP; the first score of
each, sorted highest first, cut to `top_n`, in Jina's format, or TEI's
(`texts`, `return_text`). A causal reranker's prompt can be split across
batches (`can_split`). `tools/embedding --pooling rank` prints the scores
(`rerank score i: ...`), a line's query and document split at
`--cls-separator`.

`scripts/compare-rerank.py` sends 20 requests to both (Qwen3-Reranker 0.6B
Q8_0, ggml-org's conversion): the four routes, three and six documents and
nine (more than the slots), `top_n`, a model's name, TEI's format with and
without the texts, objects with texts, and the errors (no query, no or
empty documents, a negative `top_n`, items of the wrong types, a video, an
image without `--mmproj`); `/v1/embeddings` refuses rank pooling alike. The
responses are the same. `tools/embedding --pooling rank --embd-normalize -1`
prints the same scores as llama-embedding, as text and raw. With another
normalization llama-embedding normalizes n_embd floats from a row of
`n_cls_out` (past its end); the port normalizes the scores.


The encoders bert and nomic-bert (models/bert.cpp) have no memory, as
llama.cpp's create_memory makes none for them: a decode reads its ubatch on
its own, each token seeing the others of its sequence (the path of the
diffusion models), with the pooling of the other models, and the hidden
states as the output, there being no head. bert adds the embeddings of the
first token type and of the positions (those made first in the graph, as
ggml_build_forward_order puts them), nomic-bert ropes Q and K and has a
SwiGLU feed-forward without biases. Their attention is not causal
(`attention.causal`), so that, as llama_context sizes it, the batch is not
cut to the context, nor the ubatch. Compared with llama-embedding on
bge-small-en-v1.5 Q8_0 (cls pooling) and nomic-embed-text-v1.5 Q4_K_M
(mean): three sentences and 16 lines of 783 tokens (past bge's context of
512), each with the model's pooling, `--pooling` mean, cls, last and none,
`--embd-normalize` 0, -1 and 1, the json, json+ and array formats, `-b 256`,
`-ub 64` and another separator: 56 the same, stdout byte for byte. And the
server (`--embedding`): `/v1/embeddings` of a text, a list, 300 words,
tokens, base64 and an empty input, `/embedding` of one and of a list,
`/tokenize` with pieces, `/detokenize`, and `/completion` and `/infill`,
which llama-server refuses for a model without memory ("the current context
does not support logits computation"; the port's diffusion models are now
refused so too): 13 the same on each model. A bert reranker's head (rank
pooling): the first token's row, as an encoder's cls input takes it
(encode's causal_attn is false), through the classifier's dense layer and
its tanh when it has one (`cls`), then `cls.output`. ms-marco-MiniLM-L4-v2
Q8_0 (`cls.output` alone) against llama-embedding (`--pooling rank`, the
scores raw and as json; normalized, the known difference above) and
llama-server (`--rerank`, `scripts/compare-rerank.py`'s 20 requests): the
same.

jina-bert-v2 (the graph of bert.cpp): no positions but ALiBi (a maximum
bias of 8: the mask without memory holds minus each pair's distance, as
llama.cpp's no-cache input does with use_alibi), Q and K normed when the
model has their norms, a second norm after the attention's when it has
one, and a GELU feed-forward by a gate beside the up (GEGLU when the up
holds the gate: not checked, no such small model). Compared on
jina-embeddings-v2-small-en Q8_0: llama-embedding throws out_of_range on
this model before it reads a prompt (it asks for the text of the EOS it
adds, `tokenizer.ggml.add_eos_token`, and the vocabulary has none), where
the port writes the embeddings: a known difference. With a copy whose
`add_eos_token` is false (which a WPM vocabulary does not read to
tokenize): three sentences and 783 tokens, the model's mean pooling, cls,
none, `--embd-normalize -1`, json, `-b 256`, `-fa on` and `off`: 16 the
same; the server's 13 requests on the model itself, the same.

nomic-bert-moe: nomic-bert's graph with a feed-forward of experts every
`moe_every_n_layers` layers (the 2nd, 4th...: GELU experts, softmax gating,
the weights not normalized), bert's GELU with biases in the others; its
tokenizer UGM. nomic-embed-text-v2-moe Q4_K_M against llama-embedding: four
sentences (one in German, one with CJK) and 783 tokens, mean, cls, none,
`--embd-normalize -1`, json, `-b 256`, `-fa on` and `off`: 16 the same; the
server's 13 requests, the same.

modern-bert (models/modern-bert.cpp): pre-norm layers with LayerNorms
without bias (the first layer's attention reading its input unnormed), a
fused QKV, the rope of each layer's kind (the window's base in two layers
of three), GEGLU (erf) feed-forwards, the hidden states normed as the
output. Its window is symmetric (LLAMA_SWA_TYPE_SYMMETRIC: a token sees
those within n_swa/2 of it, before or after), the mask of the window's
layers in the path without memory. modernbert-embed-base Q8_0 (BPE, the
modern-bert pre-tokenizer) against llama-embedding: three sentences, 16
lines of 783 tokens and one text of about 560 tokens (past the window of
128), mean, cls, none, `--embd-normalize -1`, json, `-b 256`, `-fa on` and
`off`: 24 the same; the server's 13 requests, the same. Its rerankers: the
mean of the tokens (`classifier.pooling_type`, mean when not given) through
the dense layer, its activation (`classifier.activation`: GELU when not
given; tanh, GELU or SiLU as given), the head's norm (`cls.norm`), then the
output. gte-reranker-modernbert-base Q8_0 against llama-embedding
(`--pooling rank`, raw scores) and llama-server (`compare-rerank.py`'s 20
requests): the same. Refused at load, as not ported: a decision model's
head (`decision_block_count`), an activation other than GEGLU
(`hidden_act`).

Rank pooling's scores are read as llama_context::encode reads them:
`n_cls_out` floats of each sequence from `n_cls_out` times its place on, in
the flat pooled tensor, a row of its own only with a classifier's head: rank
pooling of a model without one (bge-small) scores the second sequence with
the first one's second float, as llama.cpp does, where the port read the
second row. bge-small, nomic-embed, ms-marco-MiniLM, the XLM-R classifier,
gte-reranker-modernbert and Qwen3-Reranker (llama-embedding and
`compare-rerank.py`): the same.

jina-bert-v3 (bert.cpp's graph, roped as nomic-bert, bert's GELU
feed-forward with biases; UGM): jina-embeddings-v3 Q4_K_M (its task
adapters are not in the GGUF) against llama-embedding: four sentences and
783 tokens, mean, cls, none, `--embd-normalize -1`, json, `-b 256`, `-fa
on` and `off`: 16 the same; the server's 13 requests, the same.

neo-bert (models/neo-bert.cpp): llama's layers without causality (RMS
pre-norms, a fused QKV, the normal rope), a SwiGLU in one up tensor, the
encoder's final norm (`enc.output_norm`). NeoBERT Q8_0 (WPM, cls pooling)
against llama-embedding: three sentences and 783 tokens, cls, mean, none,
`--embd-normalize -1`, json, `-b 256`, `-fa on` and `off`: 16 the same; the
server's 13 requests, the same. A bert GGUF of an XLM-R classifier (UGM,
three labels, published as "EuroBERT"): its default and mean pooling and
the rank scores with their labels, the same.

gemma-embedding (EmbeddingGemma): gemma3's graph without its head, its
window symmetric, its attention not causal, the queries scaled by one over
the square root of the head; the sentence-transformers' dense projections
(`dense_2`, `dense_3`) after the pooling (build_dense_out), or of each
token's row without pooling, which then gives no logits. The path without
memory now scales the token rows too (`scale_rows`, gemma's square root of
n_embd), which it left at zero. embeddinggemma-300M Q8_0 (SPM) against
llama-embedding: three sentences, 595 tokens in 16 lines and one text of
1628 tokens (past the window of 512), mean, cls, none, `--embd-normalize
-1`, json, `-b 256`, `-fa on` and `off`: 24 the same; the server's 13
requests, the same.

gemma-embedding2 (EmbeddingGemma 2, its text): gemma4's dense layers as an
encoder (the window symmetric, a head size and a rope size for each kind
of layer, KV heads per layer, Q and K normed, V RMS-normed, no scaling but
the norms'), the per-layer inputs projected from the embeddings alone,
gated by each layer's output, the layer's output scale; the output normed
and projected to `embedding_length_out`. embeddinggemma-2 Q8_0 (gemma4's
tokenizer) against llama-embedding: three sentences, 16 lines and one text
of about 6000 characters (past the window of 1024), mean, cls, none,
`--embd-normalize -1`, json, `-b 256`, `-fa on` and `off`: 24 the same; the
server's 13 requests, the same. Not yet: its mmproj (images), eurobert,
for which no GGUF was found to compare with.

llama-embed: llama's layers without the head, the hidden states the
output; its attention reads the batch alone (llm_graph_input_attn_no_cache),
causal unless the model or `--attention` says otherwise, while its
create_memory makes a KV cache as llama's, whose cells the batch takes and
the graph does not read. Its only GGUFs are 8B, and test-llama-archs skips
it ("Embedding (?) models produce inconsistent results"): its dense and MoE
tiny models were written with that skip lifted as a test (`arch_supported`
returning true, reverted after) by `test-llama-archs -o <dir> -a
llama-embed`. scripts/compare-embedding.sh on both, on the CPU
(`GGML_VK_VISIBLE_DEVICES=-1`, llama.cpp's CPU build), with the defaults,
`-fa off`, `--attention causal` and `non-causal`: 0 different in each. On
Vulkan (llama.cpp's Vulkan build has no llama-embedding: its llama-server's
`/embedding` without pooling, on two sentences, 10 tokens): every value the
same at the 7 digits the port's array prints (the largest gap 5e-8); there
the rows of the same token at two positions differ, in both, as the GPU's
flash attention gives them. Its tiny models are not in tests/arch_logits:
llama.cpp gives them no logits. With `-b 64` llama-embedding aborts
(`GGML_ASSERT(n_outputs_max <= cparams.n_outputs_max)`, as with aion above)
where the port embeds them; and once in a few runs llama-embedding's
output comes out without its last line's end (its log thread at exit).
The `--fit` and flash attention probes build these graphs with the batch's
shape too: with the cache's rows, t5encoder's failed `ggml_can_repeat` on
Vulkan.

t5encoder: t5's encoder alone (relative position buckets between the
batch's positions, bidirectional; no rope; the GELU-gated or ReLU
feed-forward), run through llama_decode as llama-embed is: its create_memory
makes a KV cache its graph does not read, and its mask is causal unless
the model or `--attention` says otherwise. Its tiny model (written as
llama-embed's, test-llama-archs skipping it too) and t5-v1_1-xxl-encoder
Q3_K_S (city96's, UGM tokenizer) against llama-embedding on the CPU:
scripts/compare-embedding.sh with the defaults, `-fa off`, `--attention
causal` and `non-causal`, 0 different in each (the real model: with the
defaults); a text of 443 tokens without pooling, JSON, `-fa on`, `off` and
`--attention non-causal`: the same 19 MB. On Vulkan against llama-server's
`/embedding` (two sentences, no pooling): every value the same at the 7
digits printed, on both models.
## tools/mtmd_cli

`tools/mtmd_cli` is llama-mtmd-cli's single turn: the prompt and its images
through the chat template, the images decoded by Wuffs through its stb
interface, as RGBA with the alpha dropped (llama.cpp's `vendor/wuffs`,
unchanged), resized as Pillow does in fixed point, sliced, and
encoded by a vision transformer whose embeddings the text model reads in
place of tokens. So far the SigLIP encoder with the projectors of gemma3
(the image fitted in a square, average-pooled, its tokens attending to each
other) and idefics3 (SmolVLM: a grid of slices and an overview, the pixel
shuffle). Its embeddings are the same bytes as `MTMD_DEBUG_EMBEDDINGS` dumps,
and its responses, greedy, are the same as llama-mtmd-cli's with SmolVLM
256M and gemma-3 4B, on the jpeg of llama.cpp's tests and on images of
600x600, 600x400 (padded slices) and 1300x900 (a 3x2 grid). With Wuffs (llama.cpp
8f3abefc7) and the keys and values cast to F16 before their permutation in
flash attention, SmolVLM's responses are the same on that jpeg, a
quality-80 one, an RGB, a grey and an RGBA PNG (alpha across the width),
and gemma-3 4B's on the jpeg and the RGBA PNG. granite-docling 258M
(idefics3's projector, Q8_0 and the mmproj Q8_0) gives llama-mtmd-cli's text
on the jpeg at `-t 4` and at `-t 8 -fa off`, and on a 2875x1500 png.

Without `--jinja` (llama-mtmd-cli's default) the prompt goes through the
built-in template the model's names (common_chat_templates_apply_legacy),
with `--jinja` through the model's Jinja template: for Qwen2-VL they differ
by the default system message the Jinja one adds.

Qwen2-VL and Qwen3-VL: patches of both frames' kernels, merged 2x2, rotated
by `rope_multi` in vision mode, the image resized bicubically to keep its
ratio within the token limits; Qwen3-VL's learned positions resized and its
deepstack features beside each embedding (`llama_model_n_embd_inp`). The
text model reads the image at M-RoPE positions (time, row, column) and its
cells keep each token's column and row, which the causal mask compares
within an image. With Qwen2-VL 2B and Qwen3-VL 2B (Q4_K_M, the mmproj Q8_0)
on the jpeg of llama.cpp's tests, 48 tokens greedy: the same text as
llama-mtmd-cli at `-t 4` and `-t 8`, `-fa off`, and for Qwen2-VL with
`--jinja` too; Qwen2-VL's embeddings the same bytes as
`MTMD_DEBUG_EMBEDDINGS` dumps, with and without flash attention.

Qwen2.5-VL: Qwen2-VL's encoder with RMS norms, a gated SiLU FFN and window
attention. Its 2x2 blocks go window after window (112 pixels a side,
`inv_window_idx`), each patch's M-RoPE position with them, and all layers
but every `n_wa_pattern`-th attend within their window through a mask (F16
with flash attention, the lowest float outside); the merger's output goes
back in order (`window_idx`). With Qwen2.5-VL 3B (Q4_K_M, the mmproj Q8_0)
on the jpeg of llama.cpp's tests, 48 tokens greedy: the same text as
llama-mtmd-cli at `-t 4` and `-t 8`, `-fa off` at both, and `--jinja`; in
the server, a chat with the image, its follow-up from the cache and
`multimodal_data` with `n_probs` give llama-server's bytes.
Qwen2.5-Omni 3B's vision (the mmproj's `qwen2.5o`, read as Qwen2.5-VL's;
Q4_K_M and the mmproj Q8_0): the same text on the jpeg at `-t 4` and at
`-t 8 -fa off`.

InternVL: a ViT with a CLS token before the patches (dropped after it) and
each layer's attention and FFN outputs scaled (`ls1`, `ls2`), the pixel
shuffle, and a projector of a norm (eps 1e-5) and a GELU MLP. An image
larger than a tile (448) is resized into the candidate of 1 to 12 tiles
that keeps most of its pixels and wastes least (llava-uhd's
`select_best_resolution`, padded keeping its ratio) and cut into tiles;
the tiles, then the overview, each 256 tokens between `<img>` and `</img>`.
llama-mtmd-cli encodes the tiles in one batch, the port one by one: the
same embeddings. With InternVL3 1B (Q8_0, the mmproj Q8_0), 48 tokens
greedy: the same text as llama-mtmd-cli on the jpeg of llama.cpp's tests
(2x2 tiles) at `-t 4` and `-t 8`, `-fa off` and `--jinja`, on a 128x128
png (the overview alone) and on a 2875x1500 one (more tiles); in the
server, a chat with the image, its follow-up from the cache and
`multimodal_data` with `n_probs` give llama-server's bytes,
`scripts/compare-server.py` with the image 40 of 42 the same (the two
`/models`, video, as for the others) and `scripts/compare-reuse.py` all.
InternVL2.5 1B (Q8_0, the mmproj Q8_0): the same text on the jpeg at
`-t 4`, and at `-t 8 -fa off`.

LFM2-VL: SigLIP with its learned positions resized to the image's patches
(bilinear, antialiased), the pixel unshuffle, an optional norm and a GELU
MLP. An image is resized to `smart_resize`'s size (multiples of 32, 64 to
256 tokens, Python's rounding in doubles) with torchvision's bilinear
weights (Pillow's, rounded to int16 as torchvision does); one larger than
the bound of the pixels by more than the tolerance (2) is also stretched to
the grid of 2 to 10 tiles of 512 closest to its ratio and cut, each tile
after `<|img_row_R_col_C|>`, the whole image after `<|img_thumbnail|>`, all
between `<|image_start|>` and `<|image_end|>`. With LFM2-VL 450M (Q8_0, the
mmproj Q8_0), 48 tokens greedy: the same text as llama-mtmd-cli on the jpeg
of llama.cpp's tests (one tile, 234 tokens) at `-t 4` and `-t 8`, `-fa off`
and `--jinja`, on a 128x128 png (enlarged to 64 tokens' pixels), a 550x368
jpg, and a 2875x1500 png (4x2 tiles and the thumbnail); in the server, a
chat with the jpeg, its follow-up from the cache and `multimodal_data`
give llama-server's bytes, `scripts/compare-server.py` with the 2875x1500
png 40 of 42 the same (the two `/models`) and `scripts/compare-reuse.py`
all.

LightOnOCR: Pixtral's ViT (RMS norms, a 2D RoPE of each patch's row and
column in two halves of each head, the products with the weights asking
for BF16 accumulation), the merger (an RMS norm, each 2x2 block of patches
side by side through im2col, a product) and a GELU MLP. An image is
resized bicubic, padded on black keeping its ratio, to its longest edge
(at most 1540) rounded up to multiples of 28, within 46x46x4 patches, and
read between `<|im_start|>` and `<|im_end|>`. With LightOnOCR 1B (Q8_0,
the mmproj Q8_0), 48 tokens greedy: the same text as llama-mtmd-cli on the
jpeg of llama.cpp's tests (644x504, 414 tokens) at `-t 4` and `-t 8`,
`-fa off` and `--jinja`, on a 128x128 png and on a 2875x1500 one; in the
server, the chat, its follow-up from the cache and `multimodal_data` give
llama-server's bytes, `scripts/compare-server.py` 40 of 42 the same (the
two `/models`) and `scripts/compare-reuse.py` all.

dots.ocr: a ViT with a fused QKV, RMS norms, M-RoPE of vision over each
patch's row and column and a post-trunk norm, then the merger (a norm, the
2x2 patches side by side, an MLP with the exact GELU); the image resized as
Qwen-VL's, within the file's bounds of the pixels and at most 46x46 tokens,
between `<|img|>` and `<|endofimg|>`. Its text model is qwen2, so the image
takes positions as tokens. With dots.ocr (Q8_0, the mmproj Q8_0) and the
prompt `OCR`, 48 tokens greedy: the same text as llama-mtmd-cli on the jpeg
of llama.cpp's tests at `-t 4` and `-t 8`, `-fa off` and `--jinja`, on a
128x128 png and on a 2875x1500 one; in the server, the chat, its follow-up
from the cache and `multimodal_data` give llama-server's bytes,
`scripts/compare-server.py` 40 of 42 the same (the two `/models`) and
`scripts/compare-reuse.py` all. The 128x128 png found that `mtmd_cli`
wrote the pieces without the special tokens: llama-mtmd-cli writes them
(`common_token_to_piece`'s default), here `<|endofassistant|>`.

PaddleOCR-VL: a ViT with its learned positions resized (bilinear with
antialiasing) and M-RoPE of vision over each patch's row and column, then
the mlp_AR projector (a norm, the 2x2 patches side by side, a GELU MLP); the
image resized bicubic to smart_resize's size (`std::round`) and padded on
black keeping its ratio (`PAD_CEIL`), within the file's bounds of the
pixels, between `<|IMAGE_START|>` and `<|IMAGE_END|>`. Its text model
(paddleocr) reads it under M-RoPE. With PaddleOCR-VL 1.8 (BF16, the mmproj
BF16), `--jinja` (its template is its own: without it llama-mtmd-cli stops
on the custom template) and the prompt `OCR:`, 48 tokens greedy: the same
text as llama-mtmd-cli on the jpeg of llama.cpp's tests at `-t 4` and
`-t 8`, on pngs of 3000x200, 300x1200, 40x30 and 517x389 (scaled up and
padded), on a 2875x1500 one (96 tokens) and with the prompts `Table
Recognition:` and `Describe this image.`; on the iGPU (Vulkan) against
llama.cpp's Vulkan build, the jpeg, two of the pngs, `-ngl 0` and
`--no-mmproj-offload`, the same. In the server, the chat, its follow-up
from the cache and `multimodal_data` give llama-server's bytes,
`scripts/compare-server.py` 40 of 42 the same (the two `/models`: the
port has no video input) and `scripts/compare-reuse.py` all.

GLM-OCR (GLM4V's encoder): both frames' patch kernels over the image, the
patches in 2x2 blocks, a ViT with RMS norms, Q and K normed by head after
the fused QKV and M-RoPE of vision, then the projector: each 2x2 block
through a convolution of its size, a product, a norm, GELU (erf) and a
gated SiLU FFN; the image resized bicubic to smart_resize's size
(`std::round`) and padded on black keeping its ratio (`PAD_CEIL`), 8 to
2116 tokens, between `<|begin_of_image|>` and `<|end_of_image|>`. Its text
model (glm4, M-RoPE from its sections) reads it under M-RoPE. GLM-4.1V's
learned positions are not ported: a file with them stops at loading. With
GLM-OCR (Q8_0, the mmproj Q8_0) and the prompt `Text Recognition:`, 48
tokens greedy: the same text as llama-mtmd-cli on the jpeg of llama.cpp's
tests at `-t 4` and `-t 8`, with and without `--jinja`, `-fa off`, on pngs
of 3000x200, 300x1200, 40x30 and 517x389, on a 2875x1500 one (96 tokens)
and with the prompts `Table Recognition:` and `Describe this image.`; on
the iGPU (Vulkan) against llama.cpp's Vulkan build, the jpeg, two of the
pngs, the 2875x1500 one, `-ngl 0` and `--no-mmproj-offload`, the same. In
the server, the chat, its follow-up from the cache and `multimodal_data`
give llama-server's bytes, `scripts/compare-server.py` 40 of 42 the same
(the two `/models`: the port has no video input) and
`scripts/compare-reuse.py` all.

Mage-VL: the patches through im2col in F32 (not rounded to F16 as by a
convolution), in 2x2 blocks, a ViT with a fused QKV and its own RoPE (each
pair of a head rotated twice by M-RoPE over [t, row, column], the
frequencies the two halves of `v.rope_freqs`, the even outputs from one and
the odd from the other), then the four patches of each block side by side
through a GELU (erf) MLP; the image resized bicubic, not padded, to
smart_resize's size with Python's rounding, within the file's bounds of the
pixels and at most 2116 tokens, between `<|vision_start|>` and
`<|vision_end|>`. Its text model is qwen3's, so the image takes a position
a token. With Mage-VL-Cowork 4B (Q4_K_M, the mmproj Q8_0), `-c 8192`
(both sides fail to reserve the 262144 of its training) and the prompt
`Describe this image.`, 48 tokens greedy: the same text as llama-mtmd-cli
on the jpeg of llama.cpp's tests at `-t 4` and `-t 8`, with and without
`--jinja`, `-fa off`, on pngs of 3000x200, 300x1200, 40x30 and 517x389,
on a 2875x1500 one (64 tokens) and with a question on the date; on the
iGPU (Vulkan) against llama.cpp's Vulkan build, the jpeg, two of the pngs,
the 2875x1500 one, `-ngl 0` and `--no-mmproj-offload`, the same. In the server, the chat, its follow-up
from the cache and `multimodal_data` give llama-server's bytes,
`scripts/compare-server.py` 40 of 42 the same (the two `/models`: the
port has no video input) and `scripts/compare-reuse.py` all.

Youtu-VL: the patches cut out of the image by reshapes (its conv3d as a
product), each 2x2 block's in order, a ViT with M-RoPE of vision over each
patch's row and column that attends within windows of 256 pixels but in
the layers of `wa_layer_indexes` (the windows' order undone after, as
Qwen2.5-VL's), then the merger: an RMS norm, the four patches of each block
side by side through a GELU MLP. The image is resized bilinear, not padded,
its scale lowered by 0.02 until its patches fit (each edge aligned up), 1
to 2116 tokens, between `<|vision_start|>` and `<|vision_end|>`. Its text
model is deepseek2's (dense, MLA), which gives llama-completion's text on
its own too. With Youtu-VL 4B (Q4_K_M, the mmproj Q8_0), `-c 8192` and
`--jinja` (without it both sides stop on the custom template), the prompt
`Describe this image.`, 48 tokens greedy: the same text as llama-mtmd-cli
on the jpeg of llama.cpp's tests at `-t 4` and `-t 8`, `-fa off`, on pngs
of 3000x200, 300x1200, 40x30 and 517x389, on a 2875x1500 one (64 tokens)
and with a question on the date; on the iGPU (Vulkan) against llama.cpp's
Vulkan build, the jpeg, two of the pngs, the 2875x1500 one, `-ngl 0` and
`--no-mmproj-offload`, the same. In the server, the chat, its follow-up
from the cache and `multimodal_data` give llama-server's bytes,
`scripts/compare-server.py` 40 of 42 the same (the two `/models`: the
port has no video input) and `scripts/compare-reuse.py` all.

DeepSeek-OCR: SAM (16-pixel patches with their learned positions, blocks
of attention within 14-patch windows but in layers 2, 5, 8 and 11, with
relative positions added as a mask, the neck and two stride-2
convolutions, the convolutions through im2col in F32 for an F32 kernel),
then a CLIP ViT over SAM's features with its CLS token, both side by side
through the projector. The overview is the image fit and padded gray into
1024 pixels (`PAD_NEAREST`: the size and the offset rounded), its
embeddings a newline a row and the view separator after; an image over
640 pixels is also resized to the grid of 2 to 9 tiles nearest its aspect,
each row of tiles one image (the tiles one under the other), its
embeddings the tiles' rows side by side with a newline each, the rows
first and the overview last, `\n` after. llama-mtmd-cli encodes an
image's rows in one batch, the port one row at a time: the rows do not
see each other, the same embeddings. Its text model is deepseek2-ocr.
A tile's CLIP positions (10x10 patches from the 16x16 table) are resized
as the reference does, not as llama.cpp does ("Where the port differs on
purpose", [ADR 0037](../decisions/0037-deepseek-ocr-tile-positions-as-the-reference.md));
the comparisons of images with tiles below are against llama.cpp with the
same resize as a test. With DeepSeek-OCR (Q8_0, the mmproj Q8_0), `--jinja` (without
it both sides stop on the custom template) and the prompt `Free OCR.`, 48
tokens greedy: the same text as llama-mtmd-cli on the jpeg of llama.cpp's
tests (488x640, the overview alone) at `-t 4` and `-t 8`, on pngs of
40x30 and 517x389 (the overview alone), 300x1200 (four rows of a tile)
with `-fa off` too, 3000x200 (a row of tiles) and 2875x1500 (96 tokens),
and with the prompt `<|grounding|>Convert the document to markdown.`; on
the iGPU (Vulkan) against llama.cpp's Vulkan build, the jpeg, 300x1200,
40x30, 3000x200, `-ngl 0` and `--no-mmproj-offload`, the same. In the server, the chat, its follow-up
from the cache and `multimodal_data` give llama-server's bytes with the
jpeg and, with llama.cpp's resize of the tiles' positions still in
(1c0c783), with 300x1200 (five chunks), `scripts/compare-server.py` 40 of
42 the same (the two `/models`: the port has no video input) and
`scripts/compare-reuse.py` all; the slot files after a chat are
llama-server's byte for byte with either image (the overview's
`add_viewsep` set; 300x1200's before the resize too), and a restore of
either gives the same replies.

HunyuanOCR: a ViT with its learned positions resampled on the host
(bilinear, the scale (target + 0.1) / grid), then the perceiver: an RMS
norm, a 2x2 and a 1x1 convolution with GELU between, a newline embedding
after each row, a product to the text model's width, the image's begin and
end embeddings around it, an RMS norm. The image is resized lanczos to
smart_resize's size (`std::round`), 256 to 2116 tokens, between its
placeholders 100 and 101. The text model (hunyuan_vl, M-RoPE) reads the
image as HunyuanVL lays it out: the begin and end at their sequential
position in every plane, each row's tokens and newline at (position, its
column, its row, the image's index among the prompt's images), one position
a token. With HunyuanOCR (Q8_0, the mmproj Q8_0) and the prompt `OCR`, 48
tokens greedy: the same text as llama-mtmd-cli on the jpeg of llama.cpp's
tests at `-t 4` and `-t 8`, `-fa off` and `--jinja`, on a 128x128 png and
with two images in the message (the second one's index 1); in the server,
the chat, its follow-up from the cache and `multimodal_data` give
llama-server's bytes, `scripts/compare-server.py` 40 of 42 the same (the
two `/models`) and `scripts/compare-reuse.py` all. hunyuan_vl's text is so
checked with a real model too.

gemma4's vision encoder (E2B): the pixels to [-1, 1], the patches with the
learned positions of their column and of their row (two tables), a ViT with
RMS norms, Q and K normed per head, V normed, a 2D RoPE in NEOX's order
(theta 100), the attention unscaled, post norms after the attention and the
FFN, and every product with a weight clamped at both ends by the file's
scalars (Gemma4ClippableLinear); then 3x3 average pooling scaled by
sqrt(n_embd), the standardization, an RMS norm and the projection. The
image is resized bicubic to smart_resize's size (`std::round`), 70 to 280
tokens, between `<|image>` and `<image|>`. The text model reads an
image's rows with the padding token's per-layer embedding for each
(`[TAG_GEMMA4_IMG_PADDING]`), which the port's gemma4 did not do with
embeddings in place of tokens. With gemma-4-E2B-it Q4_K_M and its mmproj
Q8_0, 48 tokens greedy with `--jinja`: the same text as llama-mtmd-cli on
the jpeg of llama.cpp's tests at `-t 4` and `-t 8`, and `-fa off`, on a
128x128 png and on a 2875x1500 one; without `--jinja` both stop at the
same error. In the server, the chat, its follow-up from the cache and
`multimodal_data` give llama-server's bytes, `scripts/compare-server.py`
40 of 42 the same (the two `/models`: this mmproj holds an audio encoder
too, which llama-server lists with video and the port reads neither) and
`scripts/compare-reuse.py` all.

LLaVA's MLP projector (granite-vision 3.2 2B): a SigLIP ViT with learned
positions read by index (the CLS token, if any, after the patches), its
layers up to the deepest feature layer, the outputs of the feature layers
side by side, the patches' rows and a GELU MLP. An image larger than a
tile (384) is resized into the best of the file's `image_grid_pinpoints`
(llava-uhd's `select_best_resolution`, padded on black keeping its ratio)
and cut into tiles, read before the overview, with no tokens around them.
With granite-vision-3.2-2b Q4_K_M and its mmproj F16, 48 tokens greedy:
the same text as llama-mtmd-cli on the jpeg of llama.cpp's tests (2x2
tiles and the overview) at `-t 4` and `-t 8`, `-fa off` and `--jinja`, on
a 128x128 png (the overview alone) and on a 2875x1500 one; in the server, the chat, its follow-up
from the cache and `multimodal_data` give llama-server's bytes,
`scripts/compare-server.py` 40 of 42 the same (the two `/models`) and
`scripts/compare-reuse.py` all.

MobileVLM V2's LDPv2 projector (`ldpv2`): LLaVA's ViT (CLIP ViT-L/14 at
336, its quick GELU), the patches' rows through the GELU MLP, then as a
24x24 grid a 2x2 average pool and a depthwise 3x3 convolution (PEG) whose
output, with its bias, is added to the pooled grid: 144 tokens, none
around them. The image resized bicubic keeping its ratio to 336x336 and
padded with llava's gray (122, 116, 104; `image_pad_color`, which the
port's padded resize now takes, black by default). The file has no chat
template: `mtmd_cli` now takes `--chat-template` as `llama-mtmd-cli` does
(the model's otherwise, and its error and hints when there is neither),
and stops at the legacy templates' text (`###` for deepseek, `ASSISTANT:`
for vicuna, `check_antiprompt`). With MobileVLM_V2-1.7B (Q4_K, its mmproj
F16) and `--chat-template deepseek` the same text as `llama-mtmd-cli` for
12 inputs: the jpeg of llama.cpp's tests (`-fa off`, `-t 4`, 600 tokens),
exa.png, matmul.png, 517x389, 40x30, 300x1200 and 3000x200 pngs, two images,
`--chat-template vicuna` and `chatml`; without a template both stop with
the same error. In the server, deepseek's template drops the media marker:
the chat is refused as by llama-server (below).

MobileVLM's LDP projector (`ldp`): the same ViT, preprocessing and
templates as LDPv2's, the GELU MLP (`mm.model.mlp.1`, `.3`), then as a
24x24 grid two MobileNetV3 blocks (`mm.model.mb_block.1`, `.2`): a
depthwise 3x3 convolution, LayerNorm, hardswish, squeeze and excite (the
global average, fc1, ReLU, fc2, hardsigmoid, times the hardswish), the
pointwise convolution and LayerNorm; the first with stride 1 and the grid
added after it, the second with stride 2: 144 tokens. With MobileVLM-1.7B
(Q4_K, its mmproj F16) and `--chat-template deepseek` the same text as
`llama-mtmd-cli` for 12 inputs: the jpeg of llama.cpp's tests (`-fa off`,
`-t 4`, 400 tokens), exa.png, matmul.png, 517x389, 40x30, 300x1200 and
3000x200 pngs, two images and `--chat-template vicuna`; in the server,
`multimodal_data` with its probabilities, the refused chats and text alone
as llama-server's.

The server keeps a request's media files as they came and decodes them
when its prompt is tokenized (`load_mtmd_bitmaps`); a chat counts its
markers first (`tokenize_chat_prompt`) and, one for each file or not,
fails with llama-server's `number of media markers in the prompt (N) does
not match number of media files (M)`. Before, the port decoded each file
as it read the request and answered `Failed to tokenize prompt`, or the
broken file's `Failed to load image or audio file` where llama-server
counts the markers first. Checked with MobileVLM (deepseek: one image, two,
a broken one, text alone) and LFM2-VL 450M (one image, two, a broken one,
a good and a broken one, text alone) against llama-server, the same status
and bytes; `scripts/compare-server.py` 40 of 42 (the two `/models`), the
image chat, its follow-up and `multimodal_data` and the 43
transcriptions with Higgs-Audio the same as before.

glm-edge-v's adapter (`adapter`, `PROJECTOR_TYPE_GLM_EDGE`): LLaVA's ViT
(SigLIP at 672, with the patches' bias, every layer and the post-norm, no
CLS token and no llava projector), then the patches as a 48x48 grid
through a 2x2 convolution of stride 2, a linear product, a LayerNorm, GELU,
the gated MLP (SwiGLU) and the image's begin and end embeddings
(`adapter.boi`, `adapter.eoi`) around its 576 tokens; the image resized
bicubic keeping its ratio and padded on black to 672x672; no text tokens
around it. With glm-edge-v-2b (Q4_K_M, its mmproj F16) the same text as
`llama-mtmd-cli` for 11 inputs: the jpeg of llama.cpp's tests (`-fa off`,
`-t 4`, 400 tokens), exa.png, matmul.png, 517x389, 40x30, 300x1200 and
3000x200 pngs, two images. With `--jinja` `llama-mtmd-cli` aborts before
the prompt (`type must be string, but is array`): the template takes only
typed content and no system role, and the example it logs
(`common_chat_format_example`) has a system message, which
`system_message_not_supported` joins to the next as strings while they
are already lists of parts. The port's `mtmd_cli` does not log that example
(the logging is not ported), so it answers: a known difference. In the
server, a chat with one image, two, a broken one and text alone give
llama-server's bytes; with a system message both refuse it with that
error, a 400 as llama-server's (a JSON type error is an invalid request
there; the port answered a 500 before).

Janus-Pro's aligner (`janus_pro`): SigLIP's ViT (384, patches of 16) and
a two-layer FFN with the file's activation (GELU), 576 tokens, none
around them; the image resized bicubic keeping its ratio and padded with
gray (127, 127, 127) to 384x384. Its template is not one of the built-in
ones: without `--jinja` both stop with `this custom template is not
supported, try using --jinja`. With Janus-Pro-1B (Q4_K_M, its mmproj Q8_0)
and `--jinja` the same text as `llama-mtmd-cli` for 11 inputs: the jpeg of
llama.cpp's tests (`-fa off`, `-t 4`, 400 tokens), exa.png, matmul.png,
517x389, 40x30, 300x1200 and 3000x200 pngs, two images. In the server, a
chat with one image, two, a broken one, text alone and a system message,
the follow-up from the cache and `multimodal_data` give llama-server's
bytes.

MiniCPM-V's resampler (2.6; 2.5's tokens too, unchecked): a SigLIP ViT with
its learned positions picked by bucket (70 a side), then the resampler: the
file's queries attend (heads of 128) over the ViT's output projected and
normed, the keys with 2D sincos positions of each patch's row and column,
then a norm and the projection, 64 tokens a slice. An image larger than a
tile (448) gets an overview at about a tile's area (multiples of 14) and is
refined to the grid of up to 9 slices whose ratio's log is closest to its
own (llava-uhd's `get_best_grid`, `get_refine_size`), padded on black and
cut; `<image>` the overview `</image>`, then `<slice>` each slice
`</slice>`, a newline between rows. With MiniCPM-V 2.6 (Q2_K, the mmproj
F16), 48 tokens greedy: the same text as llama-mtmd-cli on the jpeg of
llama.cpp's tests (2x1 slices of 364x560) at `-t 4` and `-t 8`, `-fa off`
and `--jinja`, on a 128x128 png (the overview stretched to a tile), a
550x368 jpg and a 2875x1500 png. In the server, the chat, its follow-up from
the cache and `multimodal_data` give llama-server's bytes, and
`scripts/compare-server.py` 40 of 42 the same (the two `/models`),
`scripts/compare-reuse.py` all, with the RAM prompt cache and without it
(`--cache-ram 0`). Before the RAM cache kept prompts with images, two more
differed: llama-server took a prompt with an image back from it (221 of
222 tokens cached, the last one decoded alone) where the port decoded 208,
and the last bits of the logits changed, which a Q2_K model turned into
another word.

MiniCPM-V 4.6's merger (`minicpmv4_6`): the SigLIP ViT with its learned
positions by bucket; with a merge of 4, after the layer of the file's
`wa_layer_indexes` the ViT merger (an attention within each 2x2 window,
the windows' tokens next to each other and the block-diagonal mask, then
each 2x2 block's four rows normed through a GELU (tanh) MLP plus their
mean) and the rest of the layers over a quarter of the tokens; the
post-norm and the final merger (each 2x2 block's rows normed through a
GELU (erf) MLP); a merge of 2 has the final merger alone. The slicing is
2.6's llava-uhd aligned to 4 patches (56), rounding half to even (Python's
`round`), with no padding, and an image of at most a tile's area gets
only its overview; `<image_id>N</image_id>` before each image's `<image>`.
Its text model is `qwen35`, with M-RoPE: the overview's and the slices'
chunks keep the normal positions, one a token in every plane, as
llama.cpp's `split_batch_to_chunk` makes them (with the grid's positions
the text differed with the embeddings byte-equal, found by the nodes of
the text model on both sides, a CPU scheduler for the port's trace and
the debug callback in `llama-mtmd-cli`, as a test, reverted after). With
MiniCPM-V-4.6 (Q4_K_M, its mmproj Q8_0) the same text as `llama-mtmd-cli`
for 12 inputs: the jpeg of llama.cpp's tests (3 chunks; `-fa off`, `-t 4`,
`--jinja`, 400 tokens), exa.png, matmul.png, 517x389, 40x30 (the overview
alone, its embeddings byte for byte), 300x1200 and 3000x200 pngs, two
images. In the server, a chat with one image, two, a broken one, text
alone and a system message, the follow-up from the cache and
`multimodal_data` with its probabilities give llama-server's bytes;
`scripts/compare-server.py` 40 of 42 the same (the two `/models`).

The recurrent memory warns of a non-consecutive position only when the
ubatch has one position a token (llama.cpp's `ubatch.n_pos == 1`): under
M-RoPE, an image's tokens share their first plane and the port printed
the warning for every image; checked with MiniCPM-V 4.6, whose `qwen35`
is hybrid.

A batch whose logits nobody reads computes none, as llama.cpp's: a media
chunk (mtmd's helper sets no logits for it), `mtmd_cli`'s text chunks
before the last (`logits_last`), and the server's batches where no slot
asks for an output. Before, the port computed the last token's row
(`result_output` of the whole vocabulary) in each of them. Checked by the
nodes of MiniCPM-V 4.6's prompt (0, 0, 1 and 1 rows of logits on both
sides, the text the same) and, in the server, `scripts/compare-server.py`
40 of 42 with LFM2-VL (the two `/models`) and 31 of 31 with Qwen3 0.6B at
`-np 2`, with and without `-kvu`, the image chat and `multimodal_data`, and
the 43 transcriptions with Higgs-Audio.

Audio input (llama.cpp's whisper encoder with Qwen2-Audio's projector,
`qwen2a`, Qwen2.5-Omni's audio side): a WAV, MP3 or FLAC file decoded by
miniaudio (llama.cpp's `vendor/miniaudio`, unchanged, configured as
`mtmd-helper.cpp` does) to mono samples at 16 kHz; their log-mel
spectrogram as `mtmd_audio_preprocessor_whisper` makes it, the DFT and the
mel filters as ggml products (`mtmd_audio_log_mel`); a chunk for each 30 s
between `<|audio_bos|>` and `<|audio_eos|>`, each through two convolutions,
the transformer, the average pool and the projector, at the same position
in the four planes of M-RoPE. With Qwen2.5-Omni 3B (Q4_K_M, its mmproj
Q8_0) the same text as `llama-mtmd-cli`: the mp3 of llama.cpp's tests
(`-t 4`, `-t 8`, `-fa off`, `--jinja`), a 45 s stereo WAV at 44.1 kHz (two
chunks, resampled and mixed down), one of 30 s, one of 5 ms, and the mp3
with the jpeg. Audio given to an mmproj without an audio encoder fails as
in `llama-mtmd-cli`: `This model does not support audio input`.

In the server, audio comes as a chat's `input_audio` parts (their `data`,
or a `url` as an image's) and in `multimodal_data`; `/props` and `/models`
list the audio modality. Its chunks are kept, shared and saved as an
image's, serialized as `mtmd_input_chunk_save` writes an audio chunk (its
tokens, id and mel's size). With Qwen2.5-Omni 3B and the mp3 (one slot): a
chat and its follow-up from the cache, `multimodal_data` with `n_probs`, a
`data:audio` url, the same replies, cached tokens and probabilities as
llama-server, and the same slot file byte for byte; `/props` and `/models`
differ only in `video`, which llama-server, built with a video decoder,
lists.

Gemma 4's audio encoder (`gemma4a`, a conformer): each 30 s of samples on
its own, half a window of zeros before them, their log-mel spectrogram as
`mtmd_audio_preprocessor_gemma4a` makes it (a 20 ms Hann window in a 512
FFT, HTK's mel filters, the magnitude's natural log), between `<|audio>` and
`<audio|>`; the subsampling's two convolutions, the 12 blocks (half-step
FFNs, attention over blocks of 12 positions with relative positions and a
softcap, the depthwise convolution), the products clamped as the file
says. The encoder's streaming state is not ported: its inputs are zero, as
llama.cpp's without a stream, and its outputs computed but not read
([ADR 0033](../decisions/0033-gemma4a-graph-keeps-the-stream-state.md)). With
gemma-4 E2B (Q4_K_M, its mmproj Q8_0, `--jinja`) all 1556 nodes of the
encoder have the same sums as `llama-mtmd-cli`'s (`MTMD_DEBUG_GRAPH`
against the port's node trace, on a CPU scheduler as a test), and the same
text: the mp3 (its threads, `-t 4`, `-fa off`), the 45 s, 30 s and 5 ms WAVs,
30 s and 80 samples (a second segment of one frame), and the mp3 with the
jpeg; 30 s and one sample fails as there (`invalid mel dimensions`). In the
server, the same as above: replies, cached tokens, probabilities and the
slot file; `/props` and `/models` apart from `video`.

Qwen3-ASR's audio encoder (`qwen3a`): the samples reflected by half a
window at each end into whisper's log-mel spectrogram, its last frame
dropped, scaled over the frames kept, cut into windows of 800 frames, each
an audio chunk between `<|audio_start|>` and `<|audio_end|>`; each 100
frames through three stride-2 2D convolutions into 13 tokens with the
first 13 learned positions, the padding's tokens dropped, whisper's
transformer and a two-layer MLP. Its text model is `qwen3vl`, with the
interleaved M-RoPE: as in llama.cpp, the media's positions are M-RoPE's
when the text model's RoPE is (`mtmd_context`'s `pos_type`), not when the
projector is Qwen-VL's, so the audio's tokens take their position in all
four planes; the fourth reaches two of each head's frequencies. With
Qwen3-ASR 0.6B (Q8_0, its mmproj Q8_0) the encoder's nodes have the same
sums as `llama-mtmd-cli`'s (as for gemma4a), and the same text: the mp3
(its threads, `-t 4`, `-fa off`), the mp3 at 16 kHz whole and cut at 8 s,
8 s and one sample, 8 s less one, 8 s and a hop, 16 s, 30 s and 80 samples,
100 and 1599 samples, and the 45 s, 30 s and 5 ms WAVs. In the server, the
same as for Qwen2.5-Omni: replies, cached tokens, probabilities and the
slot file byte for byte (before the positions followed the text model, the
probabilities differed in the third decimal while the text was the same).

Voxtral's and Ultravox's projectors, after whisper's encoder: its frames
stacked (`build_stack`, 4 a row for Voxtral, 8 for Ultravox), then
Voxtral's two products with GELU (erf) between them, or Ultravox's RMS
norm, product, swapped SwiGLU, RMS norm and product; Voxtral's audio after
`[BEGIN_AUDIO]`, Ultravox's with no marker. With Voxtral Mini 3B (Q4_K_M,
its mmproj Q8_0) the same text as `llama-mtmd-cli` for 12 inputs: the mp3
(its threads, `-t 4`, `-fa off`), the 16 kHz WAVs whole, cut at 8 s, 8 s
and one sample, 16 s, 30 s, 100 and 1599 samples, and the 45 s, 30 s and
5 ms WAVs; in the server, the transcriptions (`basic`, `language`,
`prompt`, streamed, `max_tokens`) the same. With Ultravox v0.5 (Llama 3.2
1B Q4_K_M, its mmproj F16) `llama-mtmd-cli` aborts on every input
(`expected output 188 tokens, got 187`): `build_stack` pads with
`GGML_PAD`, a bit mask that is wrong for Ultravox's stride of 10240. The
port rounds up truly, a difference on purpose (see [Where the port differs
on purpose](#where-the-port-differs-on-purpose)); with the same rounding in
llama.cpp as a test (reverted after), the text was the same for the mp3
(default threads and `-t 4`), the 8 s cut and the 45 s WAV. The check of
the tokens out of the graph (the subcontext's) is kept.

GLM-ASR's projector (`glma`), after whisper's encoder: a LayerNorm with
its bias, the frames stacked 4 a row (`build_stack`; whisper's 1500
positions divide by 4, so llama.cpp's `GGML_PAD` does not round here), two
products with biases and GELU (erf) between them, the audio's begin and end
embeddings (`v.boi`, `v.eoi`) around it; no marker in the text. Its tokens
are the frames halved, divided by 4 and two more. With GLM-ASR-Nano-2512
(Q4_K, its mmproj Q8_0) the same text as `llama-mtmd-cli` for 17 inputs:
speech of 35 s, 70 s, 16 s and 30 s, `-fa off`, `-t 4`, `--jinja`, two
audios in one prompt, the WAVs of 1, 100, 399, 400, 401, 1599 and 128000
samples, the 5 ms and 30 s WAVs and the 4 min one; in the server, the
transcriptions 43 of 43 (`basic`, `language`, `prompt`, streamed,
`max_tokens`, the multipart and error cases).

Higgs-Audio's encoder (`higgs_audio`): the audio in chunks of 4 s, each
on its own (dots3note's log-mel: reflected by half an FFT at its start,
at its end only when the chunk is whole, its whole hops kept, clamped to 8
below their peak and scaled; a tail of fewer than 3 frames dropped);
whisper's encoder with the average pool, then a depthwise convolution
(kernel 3, stride 2), linear, ReLU and linear; all the chunks between one
`<|audio_bos|>` and `<|audio_eos|>`. Not its stream (llama.cpp's
`mtmd_audio_stream`). With higgs-audio-v3-stt (Q4_K_M, its mmproj Q8_0)
the same text as `llama-mtmd-cli` for 29 inputs: speech of 35 s, 70 s,
16 s and 30 s, `-fa off`, `-t 4`, `--jinja`, two audios in one prompt, the
same speech cut at 159, 160, 479, 480, 64000, 64001, 64159, 64160, 64479,
64480, 128000, 128320 and 128480 samples (around the 4 s chunks and the
3-frame tail), the WAVs of 1, 100, 399, 400, 401 and 1599 samples, the 5 ms,
30 s and 4 min ones; those without 3 frames fail as in llama.cpp (`Unable
to preprocess audio`). In the server, the transcriptions 43 of 43.

LFM2-Audio's encoder (`lfm2a`, NeMo's FastConformer): the audio cut into
even chunks of at most 30 s (`mtmd_audio_even_chunk_len`), each with half
a frame of zeros at each end, preemphasis (0.97), a 25 ms symmetric Hann
window centered in a 512 FFT, the natural log of the mel power plus its
floor (`scale_bias`, not a clamp), each mel normalized over the chunk's
whole frames; no marker around the audio. The graph: the mel as an image
through a convolution and two depthwise and pointwise ones (stride 2 each,
ReLU), flattened and projected; 17 blocks of a half-step FFN, the
attention with Transformer-XL's relative positions (the sinusoids an
input, `pos_bias_u`/`pos_bias_v`, the shifted scores), the convolution
module (GLU, the depthwise convolution through `ssm_conv`, SiLU), a
half-step FFN and a norm; the adapter. With LFM2-Audio 1.5B (Q8_0, its
mmproj Q8_0) the same text as `llama-mtmd-cli` for 13 inputs: the mp3 (its
threads, `-t 4`, `-fa off`), the 16 kHz WAVs whole, cut at 8 s, 8 s and one
sample, 16 s, 30 s and 1599 samples, and the 45 s, 30 s WAVs; 100 samples
and 5 ms fail as in llama.cpp (`audio too short for per-feature
normalization (n=0)`).

Kokoro's backbone (`kokoro`, Kokoro-82M F32): PL-BERT, an ALBERT whose one
layer runs 12 times, with token and position embeddings of width 128
projected to 768. The phonemes of a sentence (one token per character, the
pad at both ends, as Kokoro's pipeline in `mtmd-helper-gen.cpp` makes them)
through a context that outputs every token's hidden state: the 34 rows the
same as llama.cpp's (their sums and first values, to six decimals; a C++
program over libllama, since `llama-embedding` stops on Kokoro's vocabulary
with an `unordered_map::at`). The generator in the mmproj is not ported yet.

Cohere Transcribe 2 (`cohere_asr_v2`): an encoder-decoder model. Its
audio encoder is mtmd's: the audio cut at its quietest 100 ms in the last
5 s of each 35 s (none under 30 s), each chunk with preemphasis (from the
last sample back), half a frame of zeros at each end, the log-mel with the
file's window and mel filters (the floor added before the natural log),
its whole frames normalized per mel; the subsampling (stride 8, SiLU), a
conformer whose attention norms q and k before NEOX rope, the convolution
module through `ssm_conv`, the final norm and the bridge to the decoder's
width. The decoder (`src/models/cohere-asr-v2.cpp`): self-attention with q
and k normed and roped, a cross attention without GQA over what
`llama_encode` kept, a gated FFN, the output tied to the embeddings. Its
encoder graph copies its input, so `llama_encode` of embeddings keeps them
as they are, of tokens their embedding rows. mtmd puts the decoder start
token, not BOS, on the first text chunk after the media. `mtmd_cli`
encodes a media chunk for the cross attention (no decoder position) and,
with several, answers each on its own (memory and sampler reset), as
`llama-mtmd-cli`; the server encodes it and counts its positions (as
llama-server's `pos_next`), never reuses the prompt cache of an
encoder-decoder model (T5's neither, as llama-server's `!is_enc_dec`), and refuses more than one media chunk (`this
encoder-decoder model takes a single media chunk`). With
cohere-transcribe-2.0-nano (Q8_0, its mmproj Q8_0): `llama-simple`'s three
prompts byte for byte; `llama-mtmd-cli --jinja` the same text for 13
inputs (the mp3, its threads, `-t 4`, `-fa off`, the 16 kHz WAVs whole and
cut, 1599 samples, the 45 s, 30 s WAVs, 35 s and 70 s of speech, cut and
answered chunk by chunk; 100 samples and 5 ms fail alike); the server's
transcriptions (the preset's `<|verbatim|><|xx|>`, `language`, `prompt`,
streamed, `max_tokens`, `temperature`, errors) 12 of 12, and the 70 s
audio's 400.

LFM3-Omni's encoders. The vision's (`lfm3vl`): an image above
`image_input_max_pixels`, if the file sets one, scaled down to it first;
stretched to Qwen2-VL's `smart_resize` size (in double, half to even) with
torchvision's weights; the patches through both frames' kernels, RMS-normed
in raster order; each block a conv block (`in_proj` into three, the first
times the third through a 3x3 depthwise convolution where the block has
one, times the second) or an attention one (GQA, q and k normed, the 2D
RoPE of qwen3vl's positions); the projector's LayerNorm, the 2x2 blocks
merged and its MLP; `<|vision_start|>` and `<|vision_end|>` around it. The
audio's (`lfm3a`): whisper's log-mel without its padding (the samples padded
on the right to a whole hop, log10 over 1e-12, `(v + 4) / 4`), the whole
clip one chunk, encoded in pieces of 3000 frames whose state (the next
position, each strided convolution's left column, each short convolution's
taps, each attention's keys and values of its 32-frame window) carries
from one piece to the next, from zero (`encode_audio_pieces`); the
downsampler (three stride-2 convolutions, SiLU), blocks of a short
convolution or a windowed attention (NEOX RoPE, q and k normed) and a
gated FFN, the final norm and the projector; inside the image's markers
when the mmproj has a vision encoder. The loader swaps an FFN's up and
down only for llama.cpp's legacy projectors (`is_ffn_swapped`); the port
swapped them for all but qwen3vl, which the tiny model (FFN as wide as
the embeddings) would have hit. With LFM3-Omni-2B (Q4_K_M, its mmproj
Q8_0) the same text as `llama-mtmd-cli` for 24 inputs: the jpeg (`-t 4`,
`-fa off`, `--jinja`), images of 40x30, 300x1200, 3000x200, 517x389, a
128x128 png and the 2875x1500 one, two images, the mp3 (`-fa off`), the
16 kHz WAV whole and cut at 100, 399, 400, 401 and 1599 samples and at 8 s,
an 80-sample WAV, 35 s, 70 s (`-fa off`) and 248 s of audio (2, 3 and 9
pieces), an image with an audio; one sample fails alike. The server's
transcriptions 43 of 43, the image chats (`cmp.py`: two turns, the cache,
`/completion` with its probabilities) the same for three images, and
`scripts/compare-server.py` with the image 40 of 42 (the two `/models`).
With tinyLFM3-Omni-for-testing (Q2_K, random weights, whose text is only
newlines) the embeddings byte for byte (`MTMD_DEBUG_EMBEDDINGS`'s dump, the
same dump in the port as a test, reverted) for two images, the mp3, 70 s
of audio and, with `-fa off`, an image and 35 s.

The server's `/v1/audio/transcriptions` (OpenAI's transcriptions API): a
`multipart/form-data` body is read as cpp-httplib reads it (the boundary,
the parts' headers and `Content-Disposition` parameters, `filename*`, the
limits), its text fields become the request's JSON (by name, as httplib's
multimap keeps them, a name given twice an array), its files are kept
(the last of a name). The `file` and the fields become a chat
(`convert_transcriptions_to_chatcmpl`): the model's template picks the
system and user text (`common_chat_get_asr_prompt`: LFM2, LFM3, VibeVoice,
Qwen3-ASR, Cohere Transcribe, else "Transcribe audio to text" and the
language), the audio is a `media_marker` part, `stream`, `max_tokens` and
`temperature` get their types back from the form's text (`std::stoul`,
`std::stof`). The answer is `transcript.text.done` with the content
parsed out of the reply, left-stripped, and its usage; streamed, the
content's `transcript.text.delta` events, then the done event and `[DONE]`.
A `media_marker` part in any other request is refused as in llama-server
(`unsupported content[].type`; the port used to take it). Compared with
llama-server, the same requests to both (`stream`, `language`, `prompt`,
`max_tokens`, `temperature`, `response_format`, a field or a file twice, no
file, a file that is no audio, `filename*`, upper-case headers, a quoted
`;`, a quoted boundary, a preamble and an epilogue, bad UTF-8 in a field
or a name (httplib's exception handler: a 500 in text), broken forms (a
400 with no body), a JSON body, a form to `/v1/chat/completions` and
`/completion`): status, `Content-Type` and body byte for byte, 43 of 43
with Qwen3-ASR 0.6B, and the transcriptions with Qwen2.5-Omni 3B and
Gemma 4 E2B (`--seed 42`), also through a router (the model in a form
field).

A transcription takes a slot like a chat: it waits for one when all are
at work, and it wakes a sleeping server (both were missing: it was
served at once, and crashed with no slot free; asleep, it was refused
with "does not support audio input"). Waiting for a slot had a bug of
its own, for every request: with no slot left at work the engine waited
for a new job before serving the requests in line, so with `-np 1` a
second request hung until another came. Compared with llama-server,
Qwen3-ASR 0.6B: a transcription of `test-2.mp3` while a 200-token
`/completion` holds the one slot, and after `--sleep-idle-seconds 2`,
the same text, served after the completion; five `/completion`s at once
with `-np 1` and `-np 2`, the same content, slot and token count each.

## tools/tts

`tools/tts` is llama-tts with LFM3-Audio: the text through the model's
`tts` template (a voice, `female` by default, and a language), the prompt
through the text model in a context that computes embeddings (every token
an output, as llama.cpp's batch allocator makes them, its hidden state kept
beside the logits); then, frame after frame, the 12 codebooks sampled by
MaskGIT in a random order (libstdc++'s `std::shuffle` over `std::mt19937`,
three passes of the depthformer revealing 4 each, top-k at the model's
temperature or argmax with `--temp 0`, the repetition penalty), their
embedding fed back to the text model, and the codes through the codec
decoder (short convolutions and a sliding-window attention whose state
carries over from frame to frame) into STFT frames, which the host's
inverse STFT (mtmd's FFT, in the same order of operations) turns into
samples, until the end-of-audio code or `-n` frames. The mmproj's audio
input encoder is not loaded, nor the text model warmed up
([ADR 0011](../decisions/0011-tts-loads-only-the-generator.md)).

`cmptts.sh` (llama-tts and tools/tts, the same arguments, each in its own
directory): the WAV files the same bytes, stdout the same, and stderr but
for the timings, the loader's lines and the warmup's warning. On the CPU
(`-dev none --no-mmproj-offload` against the CPU build): "Hello world" with
`--temp 0 -s 42` (15 frames) and sampled (`-s 42`), a sentence sampled with
`-s 7` (184364 bytes), `--tts-voice Male --tts-lang es` in Spanish, `-n 5`,
`-t 4`, `--temp 0.7 -c 4096`, a prompt of over 512 tokens (two batches,
`-n 6`); no `-p`, no `-mm` and an unknown voice (the errors); `-h` (the same
but for the program's path).
On the GPU (the defaults: every layer and the mmproj on Vulkan0, against
the workflow's llama-tts): "Hello world" with `--temp 0` and sampled, the
sentence with `-s 7`, the Spanish male voice, `--no-mmproj-offload`, the
Q8_0 model, the long prompt: the same bytes.

With some layers offloaded (`-ngl 10`, and with `-c 2048`) the same bytes
too, with llama.cpp's flash attention turned off ([below](#flash-attention)),
and the same two warnings that pinned memory could not be allocated: both
reserve the worst-case compute buffer when they make the context (8 GiB of
host memory without flash attention at the trained context; below).

Kokoro-82M (`mtmd/kokoro.goose`): its `tts` template turns English into
phonemes (above, in the Jinja section), one token for each; a long text is
cut into segments of at most `n_ubatch - 2` phonemes at the last sentence
end, else a weaker break, each padded at both ends and given the row of the
voice's table its length picks. The backbone (PL-BERT) gives each token's
hidden state; then three graphs and the host's work between them, as
`mtmd-subcontext.cpp`'s `encode_kokoro`: the text encoder's CNN; the
prosody on the host (the LSTMs in llama.cpp's order of operations, its
matrix-vector product with eight partial sums, the durations rounded to
even); the F0 and energy curves; the harmonic source (the phase summed per
F0 step, `std::normal_distribution<float>` as libstdc++ draws it from the
generation's `std::mt19937`: Marsaglia's polar method over
`generate_canonical`) and its STFT; the decoder (AdaIN residual blocks,
snakes, transposed convolutions) into STFT frames, and the inverse STFT.
With `cmptts.sh`, on the CPU: "Hello world" with `-s 42`, a sentence of
money, a time and a date (`-s 7`), British English with `bf_emma`, a long
word with `am_adam -t 4`, a single letter, an unknown voice (the error and
the list), and a text of 2500 bytes in several segments (10.5 MB of WAV):
the same bytes, and the same stdout and stderr. On the GPU (the mmproj on
Vulkan, against the workflow's llama-tts), "Hello world", the sentence,
`am_adam` and the long text: the same bytes. That needed the mmproj's
buffer marked as weights, as llama.cpp's mtmd marks it, so that the
scheduler runs the ops of a weight where the weight is: without it the
first nodes of a graph, which read only its inputs, ran on the CPU. The
images' and audio's encoders (`mtmd/clip.goose`) and LFM3-Audio's generator
mark theirs too now; their graphs begin with an op on a weight, which is
why they had llama.cpp's splits already: on Vulkan, `tools/mtmd_cli`
against the workflow's `llama-mtmd-cli` with SmolVLM 256M, LFM2-VL 450M,
InternVL3 1B, Qwen3-ASR 0.6B and gemma-4 E2B's audio, and LFM3's speech
against its llama-tts, the same text and bytes before and after.

Soprano 1.1 80M (`mtmd/soprano.goose`; its text model a Qwen3): `[STOP]
[TEXT]` the text `[START]` through the backbone, then a token sampled at
each step and fed back, the hidden state before it a frame, until an end
of generation or `-n`; the frames through Vocos (upsampled by 4,
bilinear with the corners aligned; ConvNeXt blocks) in pieces of at most
128 frames that overlap by the convolutions' reach, and the streaming
ISTFT. With `cmptts.sh` on the CPU (Q8_0): "Hello world" with `-s 42`, a
text of four sentences (308 frames, three pieces), `--temp 0`, `-t 4`,
`-n 10` and `-n 1` (the error of fewer than two frames): the same bytes,
stdout and stderr; on Vulkan "Hello world" and the long text: the same.

Qwen3-TTS 12Hz 1.7B Base (`mtmd/qwen3tts.goose`; its text model the
talker, qwen3tts): the prompt's rows (the role's tokens, the codec's think
and language rows over `<tts_pad>`, the text over `<|codec_pad|>`, its end
and the codec's start) through the talker with M-RoPE's positions alike;
then at each step the talker's token is the frame's first code, the
mmproj's code predictor the other 15 on the device (its caches rebuilt by
`get_rows`, top-k and top-p, a uniform draw a codebook from the gen state's
`std::mt19937`), the codes' embeddings with `<tts_pad>`'s fed back, until
`<|codec_eos_token|>`; code2wav a window of 72 frames at a time (RVQ
decode, a causal convolution, a transformer over the window and the last
71 frames' keys and values, two upsampling blocks with ConvNeXt, the DAC
decoder with SnakeBeta), its state carried between windows, the last
window padded with code 0 and its samples cut. The talker's head (3072
codes) is smaller than the vocabulary: its logits are padded in front with
-inf, as llama.cpp's qwen3vl graph does (the tiny model of
test-llama-archs has the whole head, which is why the padding was
missing). With `cmp.sh` on the CPU (Q4_K_M, the mmproj Q8_0): "Hello, this
is a test." with `-s 42`, a text of two sentences (156 frames, three
windows), two other seeds, `-t 4`, `--top-p 0.8` (the predictor's top-p),
Spanish (`--tts-lang es`) and `-fa off` (the talker's only: llama-tts
gives mtmd no flash attention type, its generator keeps auto's): the same
WAV bytes; on Vulkan against the workflow's llama-tts, a short text, the
long one (146 frames), `-ngl 0` and `--no-mmproj-offload`: the same. In
the server (`/tts`, `/v1/audio/speech`; the mmproj's speaker encoder is
its audio input, which `/props` reports as llama-server's does, but audio
in a request fails as not ported): 15 requests against llama-server's
(seeds, `temperature` 0, `top_k` and `top_p`, a repetition penalty, `pcm`
and `pcm16`, a stream, `n_predict` 1 and 20, Spanish, a long text, the
refused `speed`, an invalid `speaker_ref_b64`, the refused `/completion`):
the same status, headers and bytes; the one without a seed differs as
llama-server's own runs do. They found that the server turned on the
context's embeddings without reserving its compute buffers again, as
llama.cpp's `llama_set_embeddings` does (`sched_need_reserve`): a graph
that fit the last reservation reused its layout, where the hidden states
were scratch, and the talker's came out `-inf` (with 4 sequences; `-np 4`
in `tools/tts` showed it too). `context::set_embeddings` reserves them
again on a toggle; the server's embedding batches take it too
(`compare-server.py` 31 of 31 and `compare-embeddings.py` all the same on
Qwen3 0.6B). A speaker reference: the clip decoded at 24 kHz, its log-mel
spectrogram (reflect-padded by 384 samples, a 1024-point FFT, a hop of
256, the magnitude, the natural log over 1e-5) through the speaker encoder
(ECAPA-TDNN: a TDNN, three SE-Res2Net blocks, attentive statistics
pooling, the projection) into one embedding, a row over `<tts_pad>` after
the think rows; a transcript (`--tts-speaker-text`, `speaker_ref_text`)
gives llama.cpp's warning, as this mmproj has no reference encoder for its
codes. `tools/tts` with `--tts-speaker-file`: a 1.6 s WAV of llama-tts's
own speech, with and without a transcript, a 13 s one and the mp3 of
llama.cpp's tests (16 kHz, resampled), the same WAV bytes; on Vulkan the
short WAV and the mp3, the same. The server: `speaker_ref_b64` with the
WAV, with a transcript and with the mp3 (on `/v1/audio/speech`), and a
multipart `speaker_ref`: llama-server's bytes.

tiny-voca (`mtmd/tinyvoca.goose`, `common/tts_g2p.goose`; its text model
the phoneme encoder, tiny-voca): the template's phonemes (a word not in
its lexicon through the mmproj's letter-to-sound model, `tts_g2p`: a
bidirectional GRU over two positions a letter, read greedily as CTC, its
products summed in double as llama.cpp's) into sentences, each encoded at
once from rows of phoneme, stress and voice; a duration a token (two
convolutions of 3 taps through `im2col`), the states repeated into
frames through the prosody stack (pitch, voicing, energy) and the
acoustic stack, whose heads give each frame's cepstra and gains; a
band-limited pulse train at the pitch and a noise (`std::normal_distribution`
over the gen state's `std::mt19937`, libstdc++'s polar method) filtered by
them (a real FFT, `fft_impl` with a real input, and the inverse) and
summed, the whole text scaled to a peak of 0.99. The stacks are text
models of the tiny-voca architecture over the mmproj's layers, as
`mtmd_owned_llama_load` makes them (`model::load_owned`: keys of their own,
the tensors read from the mmproj), each run in a context of its own, not
causal, flash attention auto as mtmd's default; the weights' buffer types
are chosen by their names past the prefix, as llama.cpp renames them
(with the prefix an F32 norm weight went to the CPU's repack buffer and
its copy crashed). With `cmp.sh` on the CPU (F32): "Hello world" with
`-s 42`, three sentences, unknown words (the letter-to-sound model),
numbers and abbreviations, the voice F2, an unknown voice (the error and
the names on stdout), `-t 4`, `-fa off` and a text of 3000 characters
(178 s, cut into sentences): the same WAV bytes, stdout and exit status;
on Vulkan "Hello world", the three sentences, the unknown words,
`--no-mmproj-offload`, `-ngl 0` and the long text: the same. The server
([below](#text-to-speech-tts-v1audiospeech)) speaks it too.

Chatterbox Turbo (`mtmd/chatterbox.goose`; its talker a GPT-2): the
voice's conditioning rows (`voice.<name>`, 376 of them for `default`), the
text's token rows and the speech bos through the talker, then a token
sampled at each step and its row fed back until an end of generation (the
model suppresses its whole text vocabulary: the sampler applies the
model's suppressed tokens from the vocabulary after the user's biases, no
longer a list of 1536 at most); the speech codes, with 3 silence tokens,
after the voice's 250 reference tokens through S3Gen: the flow encoder
(a conformer with espnet's relative positions, upsampled to the mel rate),
meanflow's two Euler steps through the estimator (causal blocks with
mish, transformer blocks, the time embeddings mixed), from the gen
state's `std::mt19937` noise, conditioned on the reference mel and the
speaker vector; the pitch from the mel, HiFT's harmonic source on the host
(phases from `uniform_real_distribution<double>`, noise from
`normal_distribution<float>`), the source's STFT, the vocoder, the
inverse STFT and the reference's trim_fade. With `cmp.sh` on the CPU
(Q8_0, the mmproj F16): "Hello world" with `-s 42` (55 frames), another
seed, `--temp 0` (512 frames, as the limit stops it), `-t 4`, `-n 10`,
three sentences (284 frames) and an unknown voice: the same WAV bytes,
stdout and exit status; on Vulkan "Hello world", the other seed,
`--no-mmproj-offload`, `-ngl 0` and the three sentences: the same. A
speaker file (`--tts-speaker-file`, `mtmd/chatterbox_ref.goose`): the clip
normalized to -27 LUFS, then Kaldi's fbank through CAMPPlus (the
x-vector), the first 10 s through the S3 tokenizer (its FSQ codes, the
flow's reference tokens), the first 15 s into the talker's reference
rows, matcha's log-mel at 24 kHz (the flow's reference mel) and the voice
encoder's LSTM over the clip with its silences trimmed (the speaker
embedding); spk.wav (4 s), a clip of 13 s and `test-2.mp3`, on the CPU,
and spk.wav and the mp3 on Vulkan: the same WAV, and a voice with a file
fails as llama-tts fails.

Chatterbox Multilingual V3 (ggml-org's chatterbox-GGUF; its talker a
llama with `classifier_free_guidance`): the context's sequences doubled in
a unified cache, as `common_init_from_params` does for a guided model; the
text after its language tag (`[es]`, lowered) between the start and stop
tokens, each row with its learned text position, the speech bos with the
first speech one; the unconditioned prompt (the text rows zero, their
positions kept) on the paired sequence, and at each step the token's row
with its speech position fed to both, the logits mixed as `cond + 0.5 *
(cond - uncond)`; the stream ends at an end of generation or past the
speech positions, no silence tail; S3Gen's classic solver (10 Euler
steps on the cosine schedule with a guidance of 0.7). A speaker file: no
loudness normalization, the talker's clip capped at 6 s, its speech rows
with their learned positions through the perceiver (cross then self
attention of its query), then the emotion row at 0.5. With `cmp.sh` on
the CPU: two seeds, Spanish, `--tts-lang FR`, no language, `--temp 0`,
`-t 4`, `-n 20`, `--tts-voice DEFAULT`, a text of 188 frames, spk.wav,
the mp3 with French, the clip of 13 s and a file with a voice (the
error): the same WAV bytes, stdout and exit status; on Vulkan the
default voice, Spanish, spk.wav and `--no-mmproj-offload`: the same; and
Turbo's cases again: the same.

Pocket TTS and Phonon, built on it (`mtmd/pockettts.goose`; the backbone
a pockettts text model): a voice's rows (`voice.<name>`, the bos before
them when the vocab has one), the text as the reference prepares it
(newlines to spaces, `;` to `,`, the first letter upper, a final `.`, the
pack's padding of short texts) in chunks of at most 50 tokens cut after
runs of punctuation, and the audio bos through the backbone; then each
hidden state through the flow net (the two time embeddings, the AdaLN
blocks, one lsd_decode step from `normal_distribution<float>` noise of
variance `temp`, 0.3 by default) into a 32-d latent fed back through
`input_linear`, and an end-of-speech score over the mmproj's threshold,
after which the pack's frames (Phonon: 2, or 4 for a chunk of four
words or fewer) end the chunk, or its budget of (tokens / 3 + 2) * 12.5
frames; a next chunk drops its text from the cache and starts again
after the voice, the decoder restarted. The latents, 8 at a time,
through mimi's decoder with its 14 state slots: the depthwise
upsample's overlap, the transformer's keys and values of 249 frames and
its position, SEANet's causal convolutions' left contexts and the
transposed ones' tails. Phonon 31M (gradium/phonon-31m-en, converted with
llama.cpp's `convert_hf_to_gguf.py`) on the CPU, with `cmp.sh`: two seeds,
`--temp 0` and `0.8`, `-t 4`, `-n 10`, a text of 83 tokens (two chunks,
200 frames), a sentence of 63 tokens without a full stop (cut at its commas), a short one
(its own tail), a text to normalize, `--tts-voice default`, an unknown
voice, a speaker file (refused: no audio input), `-ub 32` and an empty
text: the same WAV bytes, stdout and exit status; on Vulkan two seeds,
`--temp 0`, the two chunks, `--no-mmproj-offload`, `-ngl 0` and the
short text: the same. Pocket TTS English without voice cloning
(kyutai/pocket-tts-without-voice-cloning, four of its voices; its time
embeddings' "RMSNorm" over the unbiased variance, no default voice, a
backbone of 1024): the first voice by default, `vera`, `giovanni`,
`--temp 0`, a short text, the two chunks, an unknown voice and `VERA`
(matched without case, as `mtmd_gen_audio_get_voice` does): the same on
the CPU, five of them on Vulkan too. Not yet: a speaker file through its
voice encoder (kyutai/pocket-tts's, gated).

Reverb-TTS (`mtmd/reverb.goose`; the backbone a non-causal qwen3, its
mmproj reverb_gen): a voice's frames (`voice.<name>`, 165 rows for the
default), its transcript (`.text`) and speaking time (`.speech`); the text
cleaned (no brackets, single spaces) and cut at sentence ends into pieces
of about 375 frames when it needs more than 750, each piece's frames
estimated from its weight by unicode category at the voice's pace; a piece
is its prompt (the language and the text between the special tokens, then
the voice's frames) decoded as one mixed batch, then 8 passes over its
frames (their codes through the code tables into rows after the prompt,
the hidden states through the heads, a log-softmax over 1025): the most
confident codes of codebooks 0-1 committed with gumbel noise from the
piece's `std::mt19937` (`seed + piece`), a quarter of the new ones'
count of the doubted ones masked again; two more passes for codebooks 2-3
and 4-7 (the second with a guidance of 0.5 against the first); the codes
through the RVQ and the snake VAE (`snake-vae.cpp`, the odd strides
cropped one less) in tiles of 64 frames with 16 of context, 0.2 s cut at
the end and the silences trimmed. Reverb-TTS fp16 (software-mansion's,
converted with llama.cpp's `convert_hf_to_gguf.py`) with `cmp.sh` on the
CPU: two seeds, `en_female_narrator`, `EN_MALE_ANGRY`, a Spanish voice
with `--tts-lang es`, `--tts-lang spanish`, an unknown language (the
warning), a short text (under 50 frames), one with brackets and newlines,
`-t 4`, an unknown voice, an empty text, `-ub 128` (the prompt does not
fit: the error) and a text of 41 s (more than 750 frames: cut in pieces): the same WAV bytes,
stdout and exit status; on Vulkan two voices, the short text,
`--no-mmproj-offload` and `-ngl 0`: the same. The time is about llama-tts's
(three alternated runs each, within the machine's noise).
A speaker clip with its transcript (`--tts-speaker-file`,
`--tts-speaker-text`) in place of a voice: the clip at 24 kHz (raised to
-20 dBFS when quieter than -40, its speaking time without the silent
edges), its first 20 s through the codec's encoder (the DAC encoder, the
resample to 16 kHz, HuBERT's mean of its hidden states, the semantic
encoder, the RVQ by the nearest entry, every product with F32
activations as the reference's), its codes' embeddings the voice's rows:
spk.wav, the clip of 13 s, `test-2.mp3`, a quiet clip and one of 22 s
(its warning; with `-ub 1024`, and at 512 the error of a prompt that
does not fit) on the CPU, spk.wav and the mp3 on Vulkan: the same; a
clip without its transcript and one with a voice fail as llama-tts
fails.

The backbone takes a batch of tokens and embeddings together
(`context::decode_mixed`, a `llama_batch_ext` with both): a ubatch of the
two kinds goes in through `build_inp_embd`'s third way, the token rows'
ids and places set among the rows given (`llm_graph_input_embd::set_input`
of a mixed ubatch), one of a kind the usual way.

A voice is matched without case for Kokoro, tiny-voca and Chatterbox too
(`--tts-voice AF_HEART`, `f2`, `DEFAULT`: llama-tts's WAV; the port
refused them before), the template given the name as typed and the
generator the voice's own, as llama-tts does.

Every speech loop accepted each token twice (the sampler accepts what it
samples, as `common_sampler_sample` and `common_sampler_accept` together,
and the loop accepted it again), so a penalty window of 512 reached back
256 tokens: Chatterbox's server speech with a speaker file (a repetition
penalty of 1.05, 513 codes) gave other codes from the 274th. Fixed in
`tools/tts`, the server's speech and `tools/mtmd_cli`, which accepted
twice too (LFM2-VL with `--repeat-penalty 1.3 --repeat-last-n 16`: the
same text as llama-mtmd-cli); Kokoro, Soprano, LFM3-Omni, Qwen3-TTS (with
a speaker file too), tiny-voca and Chatterbox still give llama-tts's WAV. The server speaks it too
([below](#text-to-speech-tts-v1audiospeech)).

## tools/diffusion_cli

`tools/diffusion_cli` is llama-diffusion-cli: the prompt (through the
model's chat template) and mask tokens up to `-ub` decoded together, without a cache, each token seeing every other one
(`context::decode_no_cache`, llama.cpp's `build_attn_inp_no_cache`: the
keys and values of the batch padded to 256, cast to F16 for flash
attention); at each step every masked place sampled (top-k, top-p, the
temperature, a draw) and the most confident ones, or those the RNG picks
(`std::mt19937` from the seed), take their token. As llama.cpp's program
it does not pass `--diffusion-alg-temp` or `--diffusion-cfg-scale` on, so
they change nothing.

The tiny models of test-llama-archs for dream, llada, llada-moe and rnd1
have no mask token; a copy of each with `tokenizer.ggml.mask_token_id = 5`
added runs on both programs. On those four, with `-p hello
--diffusion-steps 8 -ub 32 -t 4 -s 42`, 16 sets of arguments: the five
algorithms with `--diffusion-eps 0.001`, `--diffusion-block-length` 8 and
16 (with the entropy and the original algorithm too), `-fa off` and `-fa
on`, `--temp 0`, `--top-p 0.5 --top-k 0`, `--diffusion-add-gumbel-noise 1`,
`--diffusion-visual`, a system prompt, and `-ub 64 --diffusion-steps 16`:
the parameters printed, the progress and the text are the same in all 64
runs (stderr but for llama.cpp's log prefixes, the timings and the
loader's lines). `-h` is llama-diffusion-cli's, byte for byte. The other
programs decode these models the same way, each ubatch on its own
([ADR 0028](../decisions/0028-diffusion-models-without-memory.md)):
`tools/simple` gives llama-simple's text on the four.

## Flash attention

`-fa on`, `auto` (the default) and `off` are llama.cpp's. With `auto`,
`context::init` resolves it as `resolve_fused_ops` does: a graph of one
token per sequence over the whole cache, split by the scheduler
(`ggml_backend_sched_split_graph`); a flash attention node on another
backend than its layer's device turns it off for the context, with
llama.cpp's two warnings. On Vulkan that is the case when some layers stay
on the CPU (`-ngl N`): their attention is scheduled on the GPU. Without flash
attention the attention is `build_attn_mha`'s unfused one (KQ, its softmax,
KQV, MLA's absorbed values), its masks F32
([ADR 0012](../decisions/0012-flash-attention-off-as-auto-does.md)). Since
llama.cpp 8f3abefc7 the cache, still empty, is made again with V
transposed, as `-fa off` lays it out (`sched_reserve`'s recreate; before,
V stayed untransposed and the graph transposed it), in `--fit`'s measure
too. At 8f3abefc7, on this machine's Vulkan, `auto` keeps flash attention
on with `-ngl 10`, in llama.cpp and here: the layers on the CPU attend on
the CPU. Of the 68 models, Nemotron 3 Nano 4B with
`-ngl 10` is the one where it turns off (its layer 32's attention goes to
the GPU): with `-c 4096`, its text with `Hello` and with AGENTS.md is
llama-completion's, and so are the two warnings and the V padding one. Its
memory breakdown from `fit_params -fitp on` is llama-fit-params' with 22 and
23 layers. With `-fitt` 13000, 13450, 13550 and 14000, `--fit` chooses the
same layers as llama.cpp (30, 23, 21, 15). At 13500, llama.cpp reads 15517
MiB free and the port 15518, so 23 layers (2017 MiB) fit only here.

qwen4exp's PLE conv is the direct depthwise conv when the layers' device runs
it, as `resolve_fused_ops` probes it (llama.cpp d820375bd). When the probe
turns it off, it falls back to im2col and a product, with llama.cpp's
warnings: for example a GPU without a BF16 kernel, which the real model's
conv weights need. Here no device turns it off (the tiny models' weights
are not BF16), so the fallback is transcribed and not compared. Forced on
the CPU, it gives other logits than the direct conv the reference used:
the product sums in another order.

Node by node (`compare-node-sums.py`, LFM3-Audio, `-ngl 10`): the same
nodes in the same order and on the same backends as llama.cpp's
(`GGML_SCHED_DEBUG=2`, which the port prints again when it is set: ggml's
debug messages were dropped). The KQV of the unfused attention is added to
the graph where it is made, as llama.cpp's `build_attn_mha` does: without
it the next layer's recurrent state came first and the scheduler split the
graph otherwise. For a unified cache, attention over its rows comes after, as in
llama.cpp: off without flash attention, else its own probe (with Qwen3 and
`-ngl 10` the GPU's layer 19 sends it to the CPU: off, with llama.cpp's
warnings); the port used to ask the GPU whether it runs the op instead.

With `-ngl 10`, 66 of the 68 models of the regression list write the same
text as the workflow's llama-completion (greedy, a short prompt, 64
tokens), and with `-ngl 0`, where flash attention stays on on both sides;
the others are flan-t5 and PLM, as before. tools/tts with LFM3-Audio and
`-ngl 10` writes llama-tts's WAV (above), and with `-fa on -ngl 10` too.
Before the transposed cache (below), `-fa off` over the untransposed V,
transposed in the graph, gave another WAV on Vulkan (28 frames against 30). With Qwen3 and `-ngl 10`, the server's
requests are the same as llama-server's (`compare-server.py`, its four
slots in one cache, attention over the rows off on both sides), 28 of 28:
the 29th, a chat with no limit, was stopped after llama-server's 50
minutes and 19000 tokens. tools/parallel with `-kvu` and with a stream per
sequence writes llama-parallel's clients on Qwen3 and gemma-3 270M (`-ngl
10`). `--fit`'s measures resolve it too: llama-fit-params' output is the same
on Qwen3 (`-fitt 14700`: 16 layers) and LFM3-Audio (`-fitt 14000`); with
LFM3-Audio left in part on the CPU (`-fitt 15600`, `-fitt 15000 -c 8192`)
every step's measure is llama.cpp's too (`-lv 4`), once lfm3's residual
sums took llama.cpp's operand order (`models/lfm3.cpp`: `cur + prev`,
`ffn_out + cur`, the other way round in `lfm2.cpp`): the same values, but
the last layer's two `GET_ROWS` came in another order in the graph and its
buffers came out other sizes (the GPU's 262 MiB against 254 with 23
layers, 463 against 475 with none; with flash attention always on it was
314).

`-fa off` from the start makes the V cache transposed, as llama.cpp's
`v_trans` ([ADR 0014](../decisions/0014-fa-off-transposes-the-v-cache.md)):
written one value element at a time (`set_rows` of one-element rows at
`stream * kv_size * width + j * kv_size + cell`), read through a view whose
first dimension is the cells, given to KQV with no copy. When the layers'
value widths differ (gemma-4, the hybrids' recurrent layers with no heads)
every layer's is padded to the widest, with llama.cpp's warning once per
cache (twice with a sliding-window one). Grok gets it as llama.cpp's
`llama_init_from_model` turns its flash attention off. T5's encoder and
cross-attention masks are F32 and its cross attention unfused without
flash attention. mtmd's image encoder takes `-fa` as llama.cpp's does:
off, its attention is KQ, its softmax and KQV over a contiguous V
(`mtmd_graph::build_attn`); the TTS generator runs without flash attention
in both, llama-tts leaving mtmd's `-fa` at `auto`, which LFM3-Audio's
generator resolves to off.

With `-fa off`, against llama.cpp: 67 of the 68 models of the regression
list write `llama-completion`'s text on the CPU alone and with `-ngl 99`
(PLM the other; flan-t5's with `-ngl 99` once its encoder ran, above), and
gemma-3 270M, Qwen3, gemma-4 E2B and LFM2.5 with `-ngl 10`; the padding
warnings are llama.cpp's (gemma-4 twice, LFM2.5 once). Perplexity on
Qwen3 (`-c 512 -b 512`, three chunks) is the same with `-fa off`, `on` and
`auto`, on the CPU alone and with `-ngl 0` and `99` against the workflow's
build. tools/parallel with `-kvu` and with a stream per sequence on Qwen3
and gemma-3 270M; the server on gemma-3 270M, 29 of 29 requests, and
seven chats past the sliding window whose last restores a checkpoint of
the transposed cache (checked with a trace, removed); llama-bench's
`-fa 0,1,auto -p 16 -n 4 -o jsonl` on Qwen3, gemma-4 and LFM2.5 (times
masked); llama-fit-params on Qwen3, gemma-4 and LFM2.5, with and without
`-fitt 14700`; llama-mtmd-cli's text with SmolVLM 256M and gemma-3 4B on
the GPU and with SmolVLM on the CPU alone (with `-fa off` it is another
text than with `on`: 274 bytes against 272 for SmolVLM), the server's 40
image requests on SmolVLM (38 the same, the two `/models` as with `auto`),
and llama-tts's WAV with LFM3-Audio on the GPU (greedy, sampled, `-ngl
10`) and the CPU, with llama-tts's "ggml_vulkan: Failed to allocate pinned
memory" once or twice on the GPU (below). Speed on Qwen3 0.6B, `-fa 0`,
with the outputs read as llama.cpp reads them (in tools/llama_bench, below):
pp512 637-656 against llama.cpp's 634-649 t/s, tg128 64.2-65.3 against
64.6-65.5.

The compute buffers are reserved when the context is made, as
llama.cpp's `sched_reserve` does: the graphs of the worst case (a ubatch
of `n_ubatch` tokens over every sequence and the whole cache, then one
token per sequence, then the first again) given to
`ggml_backend_sched_reserve` (`ggml_gallocr_reserve` on the CPU alone), so
that the graphs run later fit in them; the port used to grow them graph by
graph. Without flash attention at a 128k context the host's part is some
8 GiB, and ggml-vulkan, failing to pin that much, says so once or twice,
as with llama.cpp (LFM3-Audio's tts, `-fa off`, and `-ngl 10`). The same
text after it: 67 of the 68 models with `-ngl 99` and on the CPU alone
with `-fa off`, Qwen3 with `-ngl 10`; parallel, perplexity (CPU and GPU),
llama-bench (`-fa 0,1`), llama-fit-params and the server (29 requests and
the sliding-window chats) as before. Not reserved: minimax-m3's and
deepseek4's graphs, whose shapes come
from the plans the host makes for each ubatch (their tiny models crashed on
an empty plan); their buffers grow graph by graph as before.

A CPU-only comparison against a CPU build of llama.cpp needs the GPU hidden
from the port (`GGML_VK_VISIBLE_DEVICES=-1`): with it in the registry, even
`-ngl 0` offloads the products of large batches, as the workflow's
llama.cpp does.

## --fit

Without `-c`, completion, parallel, mtmd_cli and the server take the
model's trained context (for each stream), as llama.cpp's programs do since
their default became 0. Before the model is loaded, `common/fit` measures
it ([ADR 0010](../decisions/0010-fit-measures-before-loading.md)): the
model loaded with `no_alloc` (each tensor placed as a real load places it,
in buffers of no memory, nothing read) and a context's cache and compute
buffers (the scheduler's `reserve_size` of the worst-case graph, a ubatch
of 512 tokens over every sequence, on each backend), summed by device as
`llama_get_memory_breakdown` gives them. When they would leave less than
`-fitt` MiB (1024) of the GPU's free memory (of the host memory's total
without a GPU), it cuts the context, then picks the GPU's layers from the
back and, for a MoE model, leaves the experts of its layers in host memory
first (`-ot`), then moves them in as they fit, the first partial layer
overflowing its feed forward (attention only), its gate and down, or its
down. `-c`, `-ngl` or `-ot` given are kept, with llama.cpp's warning.
`tools/fit_params` prints what it picks, or with `-fitp on` the memory.

`scripts`' comparison (`cmpfitp.sh`, the workflow's `llama-fit-params`
against `tools/fit_params`, the same arguments, one after the other):
stdout identical, and stderr too at `-lv 4` (every measure's memory table
and every step of the search), but for the numbers that follow the free
memory, which moves by a MiB from one run to the next, and the time taken:
- Qwen3 0.6B: no arguments (`-c 40960 -ngl -1`), `-fitp on` (Vulkan0 372
  4480 344, Host 121 0 48), `-fit off`, `-fitt 14700` (the context cut to
  4096, 16 layers), `-fitt 15200` and `16000` (0 layers), `-c 8192`,
  `-c 0` (the full context kept, 3 layers), `-np 2` (streams), `-ngl 10`
  and `-ot blk\.1\.=CPU` (the user's, kept; with `-fitt 14700` the
  failure), `-fitc 8192`, `-dev Vulkan0`, `-dev Vulkan9` (the error);
  without the GPU (`-dev none`): `-fitp on` (Host 167 4480 346, CPU_REPACK
  204), `-fitt 29000` (24064), `-np 2`, `-np 3 -kvu`, `-fitt 31900` and
  `-c 32768 -fitt 30500` (the failures); `-h` (329 lines);
- granite 3.1 1B-A400M (MoE), `-c 4096`: `-fitt 15000` (25 layers, the
  first partial one's up kept: UP), `14700` (its gate too: GATE), `15200`
  (the dense layers alone, 15 of them), `15450` (none); no `-c` with
  `-fitt 15000`; `-fitp on`;
- SmallThinker 4B-A0.6B (MoE), `-c 4096`: `-fitt 14000` and `13300` (the
  first partial layer's attention alone: ATTN; its up: UP), `14800`.

A model that cannot be read stops the port with its runtime error, as in
the other programs, where llama.cpp's fit logs it and goes on.

The programs fit before they load, as llama.cpp's do, and then load what
was picked. With Qwen3 0.6B on the GPU: completion's text the same as
llama-completion's (`compare-completion.sh`) with no flags, `-ngl 0`,
`-ngl 10`, `-c 512`, `-fitt 14700` (4096 cells and 16 layers, the same
model buffers, 256.66 MiB on Vulkan0 and 237.70 in Vulkan_Host) and
`-fitt 15200`; parallel's with and without `-fitt 14700`; results' logits
with `-fitt 14700`, NMSE 0. Through the servers' `/props` (`cmpfitv.sh`,
against the workflow's llama-server): no flags (40960), `-fitt 14700`
(4096), `-np 2 -fitt 14700`, and without the GPU (`-dev none`) the host
memory's cases of the table below, `-fitt 29000` (26624), `-np 2` (13312)
and `-fitt 31900` (4096, with the warning). With a GPU and the output layer
left on the CPU (`-ngl 0`, or fewer layers than all), a tied output is
read from the token embeddings in the GPU's host buffer, as llama.cpp
places it, not from a copy in CPU_REPACK.

For the compute buffer to be
llama.cpp's to the byte, the port's input embeddings now build the graph as
llama.cpp's `build_inp_embd` does: the token rows, the embeddings given and
the mixed batch all in it, one computed (`ggml_build_forward_select`), and
gemma's scale of the token rows as an input. The text of every model is
unchanged (tools/simple: 67 of the 68 models, as before, PLM being one llama.cpp
cannot load; mtmd_cli with SmolVLM and
gemma-3 4B).

Qwen3 0.6B, with `-fitt 29000` so that the cut is reached on a machine of
32 GB: llama-completion projects 167 + 4480 + 346.77 MiB (weights, cache,
compute) at 40960 cells and 928 MiB at 4096, and picks 24064; the port
projects the same and picks 24064. Through the servers' `/props`
(`cmpfit.sh`), the same context and the same warning in each case:

| model | flags | n_ctx of a slot |
|---|---|---|
| Qwen3 0.6B | (none) / `-fit off` | 40960 |
| | `-fitt 29000` / `30500` | 26624 / 13056 |
| | `-np 2 -fitt 29000` (streams) | 13312 |
| | `-np 3 -kvu -fitt 29000` | 26624 |
| | `-fitt 30500 -fitc 8192` | 13056 |
| | `-c 32768 -fitt 30500` / `-c 0 -fitt 30500` | 32768 / 40960, with the warning |
| | `-fitt 31900` | 4096, with the warning |
| gemma-3 270M (SWA) | `-fitt 31000` / `-np 2 -fitt 31500` | 32768 / 32768 |
| LFM2.5 230M (hybrid) | `-fitt 31500` | 44544 |
| Jamba 3B (hybrid) | `-fitt 29000` | 262144 |

## Loading the weights

`common/arg` reads the flags in every program but `simple` and
`simple_chat`, and `llama/load.c` holds the OS's part
(mapping, prefetch, mlock, unbuffered reads). As llama.cpp does:

- `-lm auto` (the default) and `mmap` map the file: the tensors of the
  plain CPU buffer type point into the mapping (`CPU_Mapped`), and only the
  ones repacked into `CPU_REPACK` are copied. `none` reads them into host
  buffers; `mlock` locks those buffers, `mmap+mlock` the mapping; `dio`
  reads with unbuffered I/O (`FILE_FLAG_NO_BUFFERING`, `O_DIRECT`), at the
  file system's alignment. `--repack`/`-nr` turns `CPU_REPACK` on or off.
- `-ot <pattern>=CPU`, `-cmoe` and `-ncmoe N` are checked (an unknown buffer
  type lists the ones there are and fails), and, with mmap, a match gives
  llama.cpp's warning to use `--load-mode none`. With the CPU alone they
  move nothing.
- `-lzm`: gemma4's per-layer token embeddings stay in the mapping whatever
  the mode (with `auto`, above 4 GiB), out of the prefetch and of mlock, and
  the rows of each batch's tokens are read ahead before it is decoded.
- When the output is the token embeddings, and mul_mat takes another buffer
  type than get_rows, the output is a copy of them in that buffer type
  (llama.cpp's `TENSOR_DUPLICATED`): gemma-3n's `CPU_REPACK` grows from
  861.75 to 1149.75 MiB, as llama.cpp's.
- The tensors no loader asks for (GLM-OCR's MTP layer, 220 MiB) are neither
  placed nor read, with llama.cpp's warning; the server's `/models` counts
  only the ones loaded.
- A head the port gives nothing from is loaded as llama.cpp loads it:
  qwen3's and qwen3vl's classifier (`cls.output.weight`, for rank
  pooling) and qwen35's embedding projection (`cls.output.weight` and
  `.bias`). test-llama-archs' qwen35 model has the projection: the GPU's
  model buffer was 4.90 MiB without it, and is 5.15 MiB with it, as
  llama-fit-params' 5 MiB (`-fitp on`) shows; the logits are unchanged.

- The weights' scales (llama.cpp's `llama_weight_scales`): each weight a
  product reads takes the file's `<base>.scale` and `<base>.input_scale`, and
  `context::mm` passes them to `ggml_mul_mat_ext` (`mm_id` to
  `ggml_mul_mat_id_ext`). Every product by a weight goes through `mm`, as
  llama.cpp's graphs now go through `build_lora_mm`. The scales are checked
  as llama.cpp's loader checks them: F32, a weight's scalar or one per
  output channel (and per expert), an input's scalar or one per expert, and
  a weight of a type that needs one (FP8, NVFP4) fails without it. The
  weights that take none (`TENSOR_NO_SCALE`: gemma4's router, inkling2's
  and zaya1's queries) keep theirs for what they are. A scale is placed
  with its weight, in the CPU's own buffer type when the weight is
  repacked, and the weight's buffer type is chosen by asking for the
  product with its scale. The tiny models `qwen3-scaled-dense` and
  `qwen3moe-scaled-moe` (`scripts/gguf-add-scales.py`, made by
  `gen-arch-logits.sh`) carry each kind of scale: their logits are
  llama.cpp's (the port without this change gives others), and their text
  through `tools/completion` against llama.cpp's Vulkan build is the same,
  with and without flash attention (the input scale counts only on the GPU,
  which quantizes the activations with it). No model with FP8 or NVFP4
  weights was run: their products are ggml's, and the port's part of them
  is the path above. The FP8 KV cache's scales (`attn_k.k_scale`) are not
  ported, since `-ctk` and `-ctv` are not.

`cmpload.sh` runs llama-completion and tools/completion with the same flags
and compares the text and the loader's lines (the buffers and their sizes,
the warnings of mlock, unbuffered I/O, the overrides and the unused
tensors). Over the 68 models, with the default and with `-lm none`: 134 of
136 the same; the two others are flan-t5, whose text completion did not give
before either (its encoder). Qwen3 0.6B with each mode, `-nr`, `-ot`
(`CPU`, and an unknown type), `-cmoe`, `-ncmoe 2`, and through the
`LLAMA_ARG_*` variables; granite MoE, gemma-3n, mamba, Jamba; gemma-4 with
`-lzm on`, `auto`, `off`, and `on` with `none` and `mmap+mlock`: all the
same. mlock fails on Windows for the 167.90 MiB buffer of Qwen3 with the same
warning as llama.cpp's. tools/simple: 67 of the 68 models as before (PLM is
one llama.cpp cannot load); mtmd_cli with SmolVLM and gemma-3 4B, and
parallel with `-kvu` and with a stream per sequence: the same. The server
(`compare-server.py`, Qwen3), with the default and with `-lm none`: 29 of 29
the same. `--fit` (`cmpfit.sh`): Qwen3 `-fitt 29000` 26624 (with `-lm none`
too) and gemma-3n `-fitt 28000` 32768, as llama-server's.

## Architectures by test-llama-archs' tiny models

llama.cpp's `tests/test-llama-archs.cpp` writes, with `-o <dir>`, a GGUF of
random weights for each architecture it knows (150, dense and MoE, a few MB
each), with no tokenizer and every optional tensor and setting its loader
reads: biases everywhere, the weights' `.scale`, `input_scale`, `k_scale`
and `v_scale`, `rope_freqs`, the logit softcaps. `scripts/gen-arch-logits.sh`
builds `scripts/extract_arch_logits.cpp` against a static llama.cpp build
and writes `tests/data/arch_logits.txt`: for each model, a prompt of 80
fixed tokens, all of them output (two ubatches of 64, past a sliding
window of 32), then 4 tokens one at a time, each call's logits hashed.
`tests/arch_logits` runs a model the same way (4 threads, as there) and
compares; `scripts/test.sh` runs it on the models of
`tests/data/arch_logits_passing.txt` when `LLAMA_TINY_MODELS` holds them.
At llama.cpp 8f3abefc7 the tiny models and `tests/data/arch_logits.txt`
were made again (test-llama-archs makes new ones: gemma4 with experts
among them), and 158 give llama.cpp's logits, every architecture ported (164 with the six new ones below);
what the new ones found is in the sync's commits: command-r's and
cohere2's untied lm_head, exaone4's sliding window from the GGUF,
qwen2vl's RMS epsilon, grovemoe's adjugate experts, llama4's rope
pattern, spark2_5's erf GELU, gemma4's experts, inkling2's relative bias
given to flash attention by index (`ggml_flash_attn_ext_set_bias`),
qwen4exp's biases, direct depthwise PLE conv and QSA over lists of cells
(`ggml_flash_attn_ext_rows`, a list per group of tokens, when the cache
has one sequence), and kolibri1 renamed bienenelfe1. The op that reads
each weight (`llama/tensor_info.goose`, how the loader picks its buffer
type) is now written by `scripts/gen-tensor-info.py` from llama.cpp's
`LLM_TENSOR_INFOS`. llama.cpp's im2col fallback of the PLE conv for a
device without `conv_2d_dw` is not ported. Architectures new at
8f3abefc7: aion (qwen3 with sliding-window layers flagged one by one, roped
with a base of their own and none of YaRN's extrapolation, as its
`get_rope_params`), apertus (Q/K norms before the rope, an up projection
through xIELU, `ggml_xielu`, with parameters per layer; a head shorter than
the vocabulary, `vocab_size_out`, padded with -FLT_MAX, which the tiny
model does not have), ergo (sliding windows by a pattern, the full layers
NoPE, norms after the attention and the feed-forward and residuals scaled
per channel; ReLU² experts, each output normed, then times its own
expert's weight, `build_moe_ffn`'s ergo branch, beside a normed shared
expert), minicpm5_moe (a sigmoid gate on the attention's output before its
projection, leading dense layers, then experts chosen with a selection bias
and shared experts), raon1 (Raon delta attention, kimi's with write and
erase gates apart and the ratio folded into V, and NoPE MLA over a K-only
cache, inside mHC streams whose combination is a doubly stochastic chart
from Helmert coordinates; SiTU feed-forwards and experts). Its
quantization rules (`llama-quant.cpp`: the mHC selectors and RDA gates
kept, the MLA latents at their source type at Q6_K and Q8_0, floors for
the attention and the shared expert) give llama-quantize's file, byte for
byte, from its tiny model at Q4_K_M, Q3_K_M, Q6_K and Q8_0. And
hy_v4_flash: hy_v4's hyper-connections (the fused `dsv4_hc_pre`/`post`)
around gated MLA with sinks; its sparse layers keep the cells of the pools
a lightning indexer picks (`llama_kv_cache::set_input_kpool`: kpool
consecutive cells of each sequence, pooled by a softmax of their gate plus a
position embedding, normed and roped at the first member) and the token's
own pool, through the fused top-k mask; the sliding-window ones a cache of
their own; sandwich norms, latent experts, M-RoPE (the weights' interleaved
pairs reordered for the kernels, the fourth position t) and Engram (each
row normed, its validity an input). Its quantization rules give
llama-quantize's file at Q4_K_M and Q8_0.
After the 4 tokens both write the context's state (`llama_state_get_data`)
and sequence 0's (`llama_state_seq_get_data`), hashed, then clear the
memory, set sequence 0's state back and decode one more token. On the 157
passing models the two states and those logits are the same, except on the
22 of the 11 architectures whose caches have formats the port does not
write yet (DSA's indexer, DeepSeek 4's compressed caches, MiniMax-M3's
sparse one, GLM-5-Next's k-pool, Qwen4-exp's QSA), where the port skips
them. Two things the comparison found: a recurrent layer of llama.cpp has
its second state even when it is empty (LFM2's convolutions: 0 values, its
type and row size still written), and a text token under M-RoPE keeps its
position as its 2D one (x and y), not 0.

Then, the memory cleared, the prompt again with only its last token output
(`last`, the rows a graph computes for the outputs alone, past the first
ubatch with none), one token after it (`laststep`), and the first token
alone on an empty memory (`first`, no compressed row visible yet). Added
in the sync, the case found 11 models apart, all on `last`: llama.cpp
crops the last layer to the output rows earlier than it did, before the
gate and the output projection (4c0ad42e6 afmoe and laguna, 4b6414fa9
qwen35 and qwen35moe, 3bf411934 spark2_5, k2-horizon, muse-glimmer,
ricursive and muse-spark), which changes the rows a matrix product sees;
and cogvlm's graph crops nothing, so llama_context's copy of the first
n_outputs rows gives the ubatch's first token's logits, not the last's
(the port now reads those rows, `n_logits_read`). All 164 pass the three
cases. deepseek41's prompt pruning (efa8709c5: past the last layer that
writes its own compressed rows, only the tokens within the window plus the
compressor's lag of each sequence's first output) is not ported: on the
tiny model only the last layer is past it, where pruning leaves the
output's logits as they are, so `last` cannot tell the two apart
([ADR 0019](../decisions/0019-deepseek41-prompt-pruning-not-ported.md)).

The tiny models through `tools/completion`, against `llama-completion`
(`scripts/compare-tiny-completion.sh`, which runs
`scripts/compare-completion.sh` on each with a prompt of 12 bytes and one of
300, 16 tokens generated, the arguments it is given added): their
vocabulary is test-llama-archs' TEST one (a rolling hash of each 5 bytes,
modulo the vocabulary; ids written back in hex), ported for this. The port
runs on the GPU, so the comparison is against the Vulkan build: against the
CPU build 9 of the 328 runs differ by the backend alone. What it found:
deepseek4 crashed and deepseek41 aborted in the graphs only allocated
(probes, measure, reserve), built from empty plans of the compressed
caches; llama.cpp gives them reserve plans (`dsv4_build_reserve_comp_plan`:
every cell under the mask, a block per ratio tokens and one per sequence),
which the port now builds (`ds_reserve_plans`). minimax-m3 aborted for the
same reason, its sparse attention's positions left at 0 there (llama.cpp's
`get_n_pos`, at least 256). And deepseek4's and deepseek41's attention had
no path without flash attention: with `-fa off` the window and the
compressed rows go through `build_attn_mha`'s (masks in F32), deepseek41's
indexer through its unfused scores, in chunks of queries near 2^26 scores,
and without the gathered keys of few queries. With `-fa off` the DSA
family (deepseek32, dots3note, glm-dsa, hy_v4, kimi-k31, mistral-large4)
aborted too: llama.cpp gives its lightning indexer a mask of its own,
always F16 (`self_attn_mask_lid`), and the port now does when the
attention's is F32; and minimax-m3's sparse attention runs only with flash
attention (it reads V untransposed), dense attention without it, as
llama.cpp's `msa_enabled`. All 328 runs give `llama-completion`'s output,
and with `-fa off` too.

The first run: of the 146 models llama.cpp runs (the 4 diffusion ones it
does not decode), 83 are of architectures the port has not ported, and the
52 of ported ones all differ, since the port's graphs take the optional
tensors and settings only where the real models it was checked with have
them. The list of passing models starts empty and grows as each
architecture takes them.

The first node apart, by the traces of both sides (`EXTRACT_TRACE=1` and
`LLAMA_GOOSE_TRACE_NODES=1`, on a CPU scheduler), was the weights' scale:
llama.cpp loads the `.scale` of every weight its load_tensors names, if the
file has one, and `build_lora_mm` multiplies the product by it
(`get_w_scale`). The port now does the same (`model::load_weight_scales`,
`context::mm`): 45 of the 52 tiny models of ported architectures give
llama.cpp's logits, and the real models' text is unchanged (greedy, a
3000-byte prompt, 9 models of the regression list).

Then each model apart, by its first node apart, and the variants that
aborted with "not ported yet", ported as llama.cpp's loaders and graphs do:

- The experts' scales, one per expert (`build_lora_mm_id`, `context::mm_id`):
  afmoe, minicpm and smallthinker's MoE models.
- The scales a graph passes for a layer (`build_ffn`'s `ffn_*_s`, the
  layer's own `.scale`) and where it passes none (hrm_text's FFN); gpt2's
  output bias; limite's pattern as a UINT32 array.
- llama and mistral3 with experts (`build_moe_ffn`); refact, which loads
  them but whose graph calls `build_ffn` with no weights: the activation
  alone; ernie4_5, which loads its dense FFN even with `expert_count`.
- granite's deepstack mapping (Granite4 Vision): the token rows alone
  scaled, a view of the input added before the layers it targets;
  granitemoe's own loader, with no rope switch and no mapping.
- k2-horizon's per-head Q/K norms, output gate (softplus in base 2),
  experts after the leading dense layers and value experts (MoVA).
- hunyuan-dense and ernie4_5 read rope sections but keep their NEOX and
  normal rope; qwen35's `attention.recurrent_layers`, and the biases of its
  attention layers' Q, K and V.

67 tiny models now give llama.cpp's logits: every one of an architecture
the port has, but the four llama.cpp does not decode (the diffusion
models). The 68 models of the regression list (`tools/simple` against
`llama-simple`, three prompts, on the GPU) all write the same text but PLM,
whose architecture is not ported. dfm-mimir differed there before: the
port's `simple` offloaded all layers where `llama-simple` passes `-ngl 99`,
fewer than hrm_text's 129; it takes `-ngl` and 99 now.

The architectures with no model of 4 GB or less in Q4 are ported and
checked on their tiny model alone, each one's logits the same as
llama.cpp's: qwen3moe and qwen2moe (qwen3's and qwen2's graphs with
experts; qwen2moe's weights not normalized and its shared expert times a
sigmoid gate), olmoe (Q and K normed over all their heads), phimoe (phi3's
graph with biased norms and experts); xverse, orion, baichuan and seed_oss
on llama's graph (orion's LayerNorms with biases, baichuan's rope only on
its 7B), plamo (attention and feed-forward side by side), command-r on
cohere2's graph, talkie and codeshell (on the classic graph, with rope),
jais2 (the classic graph with a squared ReLU), falcon, and hunyuan_vl on
hunyuan-dense's graph with M-RoPE, paddleocr on llama's with M-RoPE, lfm2moe on
lfm2's with experts, ernie4_5-moe (its loader gives experts to every layer
after the dense ones, its graph uses them in every n-th: the others are
the activation alone, as llama.cpp's `build_ffn` without weights), dbrx
on llama's graph with LayerNorms, grok (without flash attention, as
`llama_init_from_model` turns it off for it). The scores' product without
flash attention accumulates in BF16, as `build_attn_mha`'s (it was F32). qwen3vlmoe: qwen3vl's
graph with experts. deepseek: llama's graph with shared experts;
dots1: qwen3's with deepseek's experts;
bailingmoe: llama's with shared experts in every layer;
arctic: a dense feed-forward and experts side by side;
hunyuan-moe: hunyuan-dense's graph with experts and a shared expert. cogvlm:
the text's weights or, for embeddings, the visual expert's, with a plain
rope also when the cache is shifted (its `get_rope_params`). bienenelfe1 (kolibri1 until llama.cpp renamed it): its
experts chosen outside `build_moe_ffn`, by the router's logits plus a bias.
grovemoe: its experts, then its chunk experts (one per group of experts)
on their output, as `build_moe_ffn`'s grovemoe branch picks them. flint: attention
sinks (`ggml_flash_attn_ext_add_sinks`, and `ggml_soft_max_add_sinks`
without flash attention), rope on the layers of its pattern. muse-glimmer:
a sigmoid gate on the attention's output and norms after both halves. exaone-moe:
flint's graph without sinks, with rope factors. maple: the experts' SwiGLU
clamped (`ggml_swiglu_clamp`, its `swiglu_clamp_exp`). qwen35moe: the experts'
gate and up in one tensor (`ffn_gate_up_exps`), a shared expert behind a
sigmoid gate. bailingmoe2: dots1's graph with a fused QKV. glm4moe:
the NextN layers not loaded, as glm4's; its `ffn_down_shexp` accumulates in
BF16 too. minimax-m2: olmoe's graph with a selection bias. ricursive: the
embeddings mixed into the values, a clamped SwiGLU in the feed-forward.
granite_swa: granite's graph with sliding windows and attention sinks (its
only small real GGUF, granite-swash-3b-a600m, does not load in llama.cpp).
gpt-oss: the experts' biases (`ggml_add_id`) and OpenAI's SwiGLU
(`ggml_swiglu_oai`), weighted by a softmax of the chosen ones. flint's
experts' down product now has llama.cpp's rescaling of its input by a
power of two per row (`build_amax_src1_f16`, for `llm_arch_mmid_down_bf16`):
without it its logits were the same on the CPU (a power of two scales
exactly), but the graph had 66 nodes fewer, and with quantized experts the
input of their product would have been quantized otherwise. cogvlm, as
limite, has no mixed batches (`llm_arch_supports_mixed_batch`), and llama
and falcon refuse a `rope.dimension_count` other than the head's size, as
llama.cpp's loader does. deci: llama's graph; its layers without attention or
without feed-forward (Nemotron's NAS) abort as not ported, as no tiny model
has them. cohere2moe: cohere2's parallel layers, the experts and the
shared experts averaged. muse-spark: weighted residuals and experts in a latent
space, each expert's output normed (`build_moe_ffn`'s `post_exp_norm`). beam: the
full layers' queries scaled by `(1 + (pos + 1) / length) ^ scale`
(`attn_temp_pow`; the attention temperature now also takes its position
offset), residuals scaled by depth. llama4: chunked attention
(`LLAMA_SWA_TYPE_CHUNKED`: a token sees its chunk of `n_swa` positions;
the mask, the free cells and the rows of the sliding-window cache now go
through one `swa_masked`), its experts weighing their input. Its tiny
model's chunks are of 8192 positions, more than the test's 84, so the
chunks' mask is not exercised by it. deepseek2 and mistral4: multi-head latent
attention, its cache the latent keys alone, the values a view of them
(`build_attn_inp_k`), each head's value out of the latent after the
attention (`v_mla`), YaRN's mscale in the scores' scale; deepseek2's own
mscale (`TAG_DEEPSEEK2_YARN_LOG_MUL_FIX`). The models without MLA
(`attn_kv_b`) abort as not ported: the tiny models have MLA. deepseek2 is
checked with a real model too, Youtu-VL-4B-Instruct (Q4_K_M, dense in
every layer): `tools/simple`'s text is `llama-simple`'s on the three
prompts, 100 tokens each, and `tools/completion`'s llama-completion's.
deepseek2-ocr (DeepSeek-OCR's text model): deepseek2's experts and shared
experts after a dense layer, with plain attention (Q, K and V, no MLA) and
NEOX's rope over the whole head without YaRN (its `get_rope_params`, a
layer's rope type now the kind of layer's, for the K-shift too). With
DeepSeek-OCR (Q8_0): `llama-simple`'s text on the three prompts, 100
tokens each; llama-completion's on two prompts (64 tokens), with `-fa
off`, on the iGPU (Vulkan) and with `-c 128 --context-shift` past the
context (200 tokens, the K-shift). qwen3next:
qwen35's gated delta nets with beta and alpha in one product (`ssm_ba`)
and the key heads repeated to the value heads'; its legacy `ssm_in` (no
`attn_qkv`) aborts as not ported. hy_v3: flint's graph without sinks or
rope pattern, the router's bias `exp_probs_b` without a `.bias` suffix,
sigmoid gating by default; its NextN layers are neither loaded nor run.
domynedge: sliding-window layers with heads and a rope of their own
size, rope on the layers of `attention.rope_pattern`, Q normed without a
weight and K with one, norms after the attention and the FFN;
`build_qkv` takes the layer's head size. maion-coder: qwen3's attention
roped on the sliding-window layers alone, norms after the attention and
the FFN, every `interleave_moe_layer_step`-th layer's experts in a
latent space (`ffn_latent_down`, `ffn_latent_up`) routed on the full
one. moshi: llama's layers without the FFN's scales, every layer
attending to the same window through the one cache (`llama_kv_cache`
with `n_swa`, not the iSWA pair), the logits of the input-only tokens
past the head's -inf. pockettts: LayerNorms with biases, rope, a GELU
FFN without gate, the logits through the embeddings' table (it has no
head; its audio comes from the mmproj's flow net, [below](#toolstts)).
nemotron_h_moe: nemotron_h's loader and graph, as llama.cpp reuses them;
its tiny model has no experts, and the experts of both (and the MTP
head) still abort as not ported. laguna: qwen3's attention with a
softplus gate per head or per element before the output projection, the
sliding-window layers roped without YaRN (`get_rope_params`:
`context::rope_params`, which the cache's shift uses and the graph
applies with `rope_rp`), experts with a selection bias and a shared
expert, their down product's input rescaled per row
(`llm_arch_mmid_down_bf16`). mellum: qwen3's attention, the
sliding-window layers roped without YaRN, experts alone with the down
product's input rescaled per row; its NextN layers are neither loaded
nor run. mimo2: Q, K and V without the biases the file may carry (its
graph adds none), the model's head sizes and the layer's head counts, a
sink per head, the attention's output scaled by `attention.value_scale`,
a dense FFN where the layer has no router, otherwise experts with a
selection bias; its NextN layers are neither loaded nor run. qwen3tts:
qwen3vl's text model, as llama.cpp reuses it (its audio comes from the
mmproj, not ported). zaya1: attention and a recurrent state in every
layer (as falcon-h1): Q and K convolved with the previous tokens' (a
depthwise then a grouped two-tap convolution, their history in one
state) plus their heads' means, l2-normed, K by a temperature per head;
V half the token's and half the previous token's (the other state);
residuals with scales and biases; a router MLP over the layer's input
and the previous layer's router state, choosing one expert or none.
zonos3: qwen35's gated delta nets (their l2 norms with an eps of 1e-6)
and attention layers with Q normed by a weight per head and a sigmoid
gate per head, a dense FFN or experts in a latent space routed on the
RMS-normed input; each sublayer's input is a softmax-weighted sum of
every earlier output (`ggml_dsv4_hc_pre`, now bound). clover_moe:
qwen3next's gated attention and qwen35's gated delta nets (their l2
norms with an eps of 1e-6), experts with a gated shared expert when it
has one. bailingmoe3: MLA attention layers (deepseek2's, MROPE when the
file has rope sections) with a sigmoid gate per head, kimi delta
attention where a layer has no KV heads (Q, K and V each projected and
convolved with its slice of the state, a gate per element bounded below,
the gated delta net), experts with a selection bias and a shared expert;
the products llama.cpp makes with `ggml_mul_mat` alone skip the weights'
scales here too. llama.cpp's `build_ffn` clamps every SwiGLU at the
layer's `swiglu_clamp_shexp` when set: `build_ffn_swiglu` takes that
limit (`model::get_f32_per_layer` reads it, and maple's
`swiglu_clamp_exp`). Its real model Ling-3.0-tiny (MXFP4_MOE, in the
download cache) asserted, then wrote another text: its MLA value is the
key's first `kv_lora_rank` values (512), which the tiny model's
`value_length` happens to equal but Ling's (128) does not; and its experts
are chosen within the 4 best of 8 groups (DeepSeek V3's routing,
`expert_group_count` and `expert_group_used_count`, now in
`build_moe_ffn` for every architecture), which the tiny model has none of.
Now 5 runs (greedy and sampled, `-t 4` and `-t 8`, `-fa off`, `-b 64 -ub
32`, up to 200 tokens) give `llama-completion`'s text. kimi-linear: MLA attention layers without rope and
bailingmoe3's kimi delta attention (now `context::build_kda` for both)
with its gate a softplus of two projections and Q, K and V maybe from
one product; experts with a selection bias and a shared expert; its
models without the MLA cache (`attn_kv_b`) or with a low-rank Q abort as
not ported. kimi-k3: kimi-linear's layers (its KDA gate, with a bound, a
sigmoid of minus the gate times the bound) with an optional sigmoid gate
on the attention's output, SiTU feed-forwards (`Ffn.Situ` in
`build_moe_ffn` too), routed experts in a latent space with a norm, a
shared expert; every `attn_res.block_size` layers bank their input, and
each sublayer's input is mixed over the banked ones
(`ggml_dsv4_hc_pre`). minimax-01: attention layers and lightning
attention ones (Q, K and V from one product through SiLU, the state's
part and the batch's causal part decayed per head, the new state the old
one decayed plus the batch's, a norm and a sigmoid gate), its slopes and
decays new graph inputs set on the host as `llm_graph_input_la` does;
the residuals are the normed inputs scaled by `residual_scale`; experts
alone. deepseek32: deepseek2's layers with a lightning indexer each: its
own queries and per-head weights score the cells against one key per
cell, kept in a cache of its own in the MLA cache's cells and rotated by
a Walsh-Hadamard matrix (`llama_kv_cache_dsa`, `lid_k_hdmd`), and the
attention keeps the top k (`ggml_top_k_mask`, the flash attention told
`n_kv_max`); DSA's graphs read the cells, not unified rows. Its tiny
model's top k keeps every cell, so a variant keeping 8
(`deepseek32-topk8-moe.gguf`, ADR 0009) checks the selection: both give
llama.cpp's logits. The fallback for a device without `TOP_K_MASK`
(`ggml_set_rows` on the mask) is not ported: the CPU and Vulkan have it.
glm-dsa: deepseek32's graph with the indexer's rope NORM, an indexer
only in the layers `attention.indexer.types` says (every one before GLM
5.2, then one every fourth), the others reusing the last top k, sigmoid
gating by default; its tiny model and a variant keeping 8 cells
(`glm-dsa-topk8-moe.gguf`) give llama.cpp's logits. Their indexer is in
every layer, so the reuse is not checked. mistral-large4: MLA attention
with Q without low rank, rope on the layers of `attention.rope_pattern`
(zeros in place of the roped dimensions elsewhere, the model's rope
factors), some layers reading another's cache
(`attention.kv_source_map`), the queries and the indexer's scaled by
scalable softmaxes of log(pos + 1), the indexer's Q LayerNormed, an
indexer in the layers `attention.indexer.types` says and the others
reusing the last top k, the final logits softcapped. Its tiny model
(rope pattern [1, 1, 0, 0], indexers [1, 0, 1, 1], sources [0, 1, 2, 2])
and a variant keeping 8 cells give llama.cpp's logits. dots3note: MLA
attention whose sliding-window layers have their own sizes
(`kv_lora_rank_swa`, `key_length_mla_swa`, `value_length_mla_swa`) and
window (the iSWA pair of `llama_kv_cache_dsa_iswa`: the indexer's cache
with the full layers'), the full layers keeping the indexer's top k, K's
roped part RMS-normed, a sigmoid gate per head before the output
projection, every layer's rope with the trained scale; its tiny model
and a variant keeping 8 cells give llama.cpp's logits. hy_v4:
independent hyper-connections (`hyper_connection.count` streams, each
sublayer's input their weighted sum from the streams' RMS norm and its
output added to each with a weight, the streams mixed into the output),
MLA attention with a sink per head and a sigmoid gate per value, DSA's
indexer in the layers `attention.indexer.types` says (its keys not
rotated: `lid_k_hdmd` is false for it; its rope on the last `n_rot`
dimensions, `ggml_rope_set_offset`), experts with a fused clamped SwiGLU
(`ggml_swiglu_clamp`, as maple's); its tiny model and a variant keeping
8 cells give llama.cpp's logits. The path without an indexer
(`indexer.top_k` 0) is ported, not checked. kimi-k31: kimi-k3's layers
with DSA's indexer in the MLA ones (no rope, no rotation of its keys, a
cache of its own beside the recurrent states and the MLA cache:
`llama_memory_hybrid_idx`), the layers without one reusing the last
mask; its tiny model and a variant keeping 8 cells give llama.cpp's
logits. xing4_0: deepseek2's MLA attention and experts inside DeepSeek
V4's manifold-constrained hyper-connections (four streams; each
sublayer's input their sigmoid-weighted sum, its output written back
with weights and the streams mixed by a Sinkhorn-normalised matrix),
with the fused ops llama.cpp resolves on the CPU and Vulkan
(`ggml_dsv4_hc_pre`, `_comb`, `_post`, now bound); the output the
streams' mean. The unfused fallback, for a device without those ops, is
not ported. inkling2: attention whose scores carry a learned bias per
relative distance and head (a graph input per cache with each token's
distance to each cell, as `llama_kv_cache::set_input_relative_pos` sets
it; the bias added to the cells' mask, a mask per head for flash
attention; sinks from the input subtracted, a zero sink), Q and K
l2-clipped, K and V convolved over the previous tokens with the state
beside the cache (a dynamic part per head in the full layers), the full
layers' Q scaled by the position's log, each sublayer's input a softmax
mix of the blocks' inputs, routed experts with SiTU and their weights'
sum plus 1e-20, the router and the head accumulated in F32 (a list of
its own in `model::apply_prec`), the logits softcapped and the padded
vocabulary cut; its batches are not mixed
(`llm_arch_supports_mixed_batch`). metis16: hc_mult streams mixed over
passes of the physical layers (attention without rope plus a per-pass
LoRA of the QKV, or mamba2), each later pass's layers the physical ones'
weights with their own scales (mamba's `ssm_in` and `ssm_out` products
take the layer's scale, as `build_lora_mm` with `layer.ssm_in_s`; the
other products the weight's), a depth memory of entries written by the
attention layers and each pass's end and read by every layer's router,
latent experts with a shared expert, a continuation head; the output the
streams' mean. minimax-m3: minimax-m2's attention with per-head Q and K
norms and a partial rope, leading dense layers then routed experts and a
shared one with swigluoai, and in the layers with an indexer MiniMax
Sparse Attention (`llama_kv_cache_msa`: the indexer's keys in a cache
beside the main one): the indexer scores each block of positions (its
keys gathered by a map from positions to cells), the top k blocks and
the local ones (a bias) are kept; in a batch by a mask of their cells,
in a decode by gathering their cells for one flash attention over the
groups and streams. The inputs (the maps between positions and cells,
the positions' mask, the bias) are set on the host as
`llm_graph_input_msa` sets them. Its tiny model keeps every block, so a
variant keeping 4 (`minimax-m3-topk4-moe.gguf`, from
`scripts/gen-arch-logits.sh`) checks the selection; both give
llama.cpp's logits. glm5-next: kimi delta attention layers (kimi-k3's,
with an output gate from two products and its l2 norm's eps at 1e-6) and
nope MLA ones inside mHC streams (xing4_0's fused ops, the pre weights
plus eps), dense layers then DeepSeek's experts, the output the streams'
mean. Its MLA layers attend to the cells a k-pool DSA indexer keeps
(`llama_memory_hybrid_idx`'s k-pool): the indexer's cache holds each
token's key and gate and, in a pool's last row, the pool's key (a
softmax over the gate plus a position embedding, pooled when the pool
completes); the lightning indexer scores the pools, and the fused top-k
mask keeps the top pools' cells and the incomplete tail's. The pools,
which ones a ubatch pools again (those its tokens fall in, those a
sequence edit made stale) and the indexer's inputs are set on the host
as `set_input_kpool` sets them; the layout is grouped again from the
cells at each ubatch, where llama.cpp extends the one it keeps, with the
same pools. The tiny model keeps every pool, so a variant keeping 2
(`glm5-next-topk8-moe.gguf`) checks the selection; both give llama.cpp's
logits. qwen4exp: hc residual streams mixed by low-rank gates in place
of the norms (the fused `ggml_dsv4_hc_pre_gated` and `ggml_dsv4_hc_post`
with the identity mix; the final mixer, unfused, as the output norm),
PLE n-gram hash embeddings into a linear layer (each token's rows of the
table hashed on the host from its n-grams, the tokens before it read
from the cache's cells, which now keep their tokens; the table's scale
read after the load; a dilated causal convolution with its history in a
row of its own of the recurrent cache), gated delta nets with a sigmoid
output gate, qwen35's gated attention without the projections' biases,
experts and a gated shared one. Its attention layers keep the cells QSA
picks: glm5-next's k-pool by cell order (blocks of consecutive cells,
the token's rank giving its visible blocks and tail), the pooled key the
members' mean, normed and rotated to the first member's position. The
tiny model keeps every block, so a variant keeping 2
(`qwen4exp-topk8-moe.gguf`) checks the selection; both give llama.cpp's
logits. deepseek4: mHC streams (xing4_0's fused ops, the pre weights
plus eps; the head's mix unfused), MQA attention with sinks over a
window of raw keys plus, in the CSA layers, the compressed keys DSA's
indexer keeps (its queries rotated, its keys compressed too) and, in the
HCA layers, all the compressed ones; the output rotated back and
projected by groups through a low rank; routed experts scored by
sqrt(softplus) and a shared one, their clamped SwiGLU fused.
`llama_kv_cache_dsv4`: the raw keys in the window cache (keys only), the
compressed caches and the compressors' states per sequence; each
ubatch's plans (the blocks its tokens complete, the state rows they read
and persist into, how many blocks each token sees; CSA's and the
indexer's windows overlapping) built on the host as
`dsv4_build_comp_plan` builds them, without the rollback snapshots
(`n_rs_seq` 0) nor tokens of several sequences, and a unified cache with
several sequences refused. The tiny model keeps every block, so a
variant keeping 8 (`deepseek4-topk8-moe.gguf`) checks the selection;
both give llama.cpp's logits. deepseek41: deepseek4's attention (no Q
norm) with V4.1's cache: CSA ratio 2 and HCA ratio 1 without overlap,
each compressed row the latent and its index key ([kv | index K]),
written by the kv source layers and read by the layers after them; the
index source layers' top k (the candidate source picks blocks of rows,
pinning the newest, and the later sources score inside them) reused by
the layers after them; for at most 32 queries in one stream the picked
rows sorted and gathered (one attention stream per query), else masked.
Engram: qwen4exp's n-gram hash with a set of constants per Engram layer
and a token map, its rows gated per stream into the streams. Single-pass
mHC: a sublayer's streams collapsed by the previous sublayer's pre mix,
the output by the last one; the router in F32. The tiny model keeps
every row and block, so a variant keeping 8 rows in 2 blocks
(`deepseek41-topk8-moe.gguf`) checks both selections; both give
llama.cpp's logits. The accumulation precision some weights' products
get (`llama_prec_policy`: glm4's and jais2's `wo` and `ffn_down`) is now
set in `context::mm`, as `build_lora_mm` sets it, on every product of
those weights rather than at two call sites.

## Downloads (-hf)

`common/download` asks the Hub for the branch's commit and the file tree,
picks the files as llama.cpp does, and downloads them (a HEAD, then up to
3 attempts that resume the partial file) into huggingface_hub's cache:
the blob named by its hash, linked from the commit's snapshot, or moved
there when Windows refuses the link (llama.cpp's "degraded mode"). The
reference build here has no TLS, so the downloads themselves were checked
by hash, and the choice and the cache through llama.cpp reading what the
port wrote:

- `mtmd_cli -hf ggml-org/SmolVLM-256M-Instruct-GGUF` downloads the model and
  its mmproj, both Q8_0 (the repository has no Q4_K_M); llama-mtmd-cli
  `--offline` on that cache loads the same files and writes the same
  caption as the port.
- A partial file of 50 MB left in `blobs/` is completed, and the model's
  SHA-256 is its oid.
- On fake cached repositories, with `--offline`, both pick the same model
  and mmproj for no tag, `:q8_0`, `:F16` beside a BF16, `:BF16`, a split
  model in a subdirectory with mmprojs above, beside and elsewhere, a repo
  with neither Q4_K_M nor Q8_0, `-hff`, and both refuse an unknown file.
- completion, perplexity, cli (through its server) and the server load a
  model by `-hf`; an unknown repository and a missing quant fail with the
  Hub's message and the list of GGUF files.
- With MSYS2's libcurl (OpenSSL, the Windows certificate store), as the
  Windows release ships it, beside the program and with MinGW off PATH.

## Chat templates

`tests/chat_template` applies every built-in template, and the template of
every case in llama.cpp's `test-chat-template.cpp`, to its conversation,
and compares with what libllama writes (180 checks); it also renders each
case's Jinja template through `common/chat_apply.goose` and compares with what
libcommon's `common_chat_templates_apply` writes (35 checks). The cases and
llama.cpp's answers are in `tests/data/chat_cases.txt`;
`scripts/gen-chat-cases.sh` regenerates it from a llama.cpp build.

## Grammars

`llama/grammar.goose` is llama.cpp's GBNF grammars: the same parse (rule
ids and elements, compared by `tests/grammar` with what llama.cpp's parser
makes of each test grammar), the same pushdown stacks, and the same
rejection of the candidate tokens, code point by code point. With the
grammars of llama.cpp's `grammars/` (JSON, lists, arithmetic, chess, C,
Japanese) and a conversation with a grammar, `tools/completion --grammar`
writes the same text as `llama-completion` on the three models.
`scripts/gen-grammar-cases.sh` regenerates `tests/data/grammar_cases.txt`.

A lazy grammar starts on a token, a word, or a regular expression (the
chat formats' pattern triggers: functionary's `>>>(?!all)`, gpt-oss's
channels, the autoparser's for a call without a marker; and a request's
`grammar_triggers` of type 2 and 3). `llama/trigger_regex.goose` matches
them as llama.cpp's `std::regex` does (ECMAScript, libstdc++): a
backtracking machine that tries alternatives and repetitions in the
pattern's order, lazy repetitions, lookaheads, `^` and `$` at the text's
ends, and a quantifier of a quantifier as libstdc++ takes it; a pattern
from `^` to `$` must match the whole output (`regex_match`), another is
searched for (`regex_search`), and the grammar starts at the first group
that matched something, else at the match (`llama_grammar_trigger_pattern::find`).
Words and patterns are tried in the order given. A pattern that does not
parse fails with libstdc++'s message. `tests/trigger_regex` runs 1036
cases (28 patterns, 37 outputs) against what llama.cpp's `find` gave
(`scripts/gen-regex-cases.sh`, `tests/data/regex_cases.txt`): all the
same. `scripts/compare-triggers.py` sends 23 lazy grammars started by
patterns (and 11 patterns that do not parse) to both servers: the same
responses.

## Tool calls and reasoning

`common/chat_apply.goose` is `common_chat_templates_apply` with Jinja the
whole way: the conversation and tools as OpenAI JSON, the template's
workarounds, and the output's parser from `common/parsers` (in
`common/chat_parsers.goose`) or from the differential autoparser
(`common/autoparser.goose`), which renders the template with pairs of sample
conversations and reads its markers off the differences. The PEG parsers
(`common/peg.goose`) also write the grammar; their GBNF names carry parser
ids, so the parsers are made in the order GCC evaluates the C++ expressions
(right operand of `+` first), and the grammars come out the same text.
The prompt keeps the mark of each part, as llama.cpp's `common_chat_prompt`
does: 0 for template text, else `MARK_INPUT` and `MARK_MEDIA` for the text
of `media_marker` content parts (split out of the messages' strings before
the render), and a continued message's reasoning and content marked as
input again. `tests/chat_peg` runs test-chat.cpp's 648 PEG cases against
what llama.cpp makes of them, the marks included
(`scripts/gen-peg-chat-cases.sh`), and `tests/autoparser` the analysis of
every template (`scripts/gen-autoparser-cases.sh`).

## JSON schemas

`common/json_schema.goose` is `json-schema-to-grammar.cpp` with the schema
model of `json-schema.cpp`: the schema is read with the standard library's
`json` into a table of values, parsed into schema nodes, and each node
becomes a rule. `tests/json_schema` compares the grammar text with what
llama.cpp writes for every case of its test, errors and warnings included
(`scripts/gen-schema-cases.sh` regenerates `tests/data/schema_cases.txt`),
and `tools/completion -j` writes the same text as `llama-completion`.

## Jinja

`common/jinja*.goose` is llama.cpp's Jinja engine, the one its chat
templates run on. Its values are indices into arenas (llama.cpp shares
them through `shared_ptr`), strings keep which parts came from the user's
input (a bitmask: `MARK_INPUT` and the bits a caller adds, kept through
`split`, `join` and `tojson`), and errors are `exception::throw`s with
llama.cpp's messages.
`tests/jinja` renders every template case of llama.cpp's `test-jinja.cpp`
and compares with what llama.cpp's engine makes of it (output, error, or
not implemented); `scripts/gen-jinja-cases.sh` regenerates
`tests/data/jinja_cases.txt`. A task template (`tts`) also has the text
normalization of `common/chat-tts-norm.cpp` (`common/jinja_tts_norm`):
`tts_norm_scan` and `tts_norm_sub` over llama.cpp's own pattern language
(its parser's errors, a PEG matcher with no backtracking, the classes by
their codepoint ranges), `tts_dict` over the model's dictionaries
(`tokenizer.tts_dicts`, read by `tools/tts`; std::lower_bound's search,
which keys in any order do not break; nlohmann's message for a value that
is not JSON) and `tts_g2p`, tiny-voca's letter-to-sound model when its
mmproj is loaded (none without). `sort` and `dictsort` order as libstdc++'s
`std::sort` does (introsort, a heap sort past its depth, the final
insertion sort), which llama.cpp's engine calls: equal keys keep its
order. The port had the insertion sort alone, the same up to 16 items;
Kokoro's `tts` template, which sorts its beam search's candidates by their
score, found it. `tests/data/jinja_sort.txt` holds four templates over 40,
50, 300 and 1000 items with equal keys and what llama.cpp's engine renders
of them (three of them differed before). The 69 cases of `test-jinja.cpp` that use them
(the patterns, the dictionaries, 28 sentences of ZONOS3's `tts` template
in eight languages and two of MiniMax Music 3's) are in the cases file,
with the test dictionaries; the C++ checks of the dictionary search (a
large dictionary, random keys in any order) are in `tests/jinja` (a key
without a value cannot be stored here). With LFM3-Omni's tiny test model
given dictionaries and a `tts` template that calls the four functions
(gguf-py), `tools/tts` writes llama-tts's WAV, and the same error for a
dictionary whose values do not match its keys. Numbers and dates go through libc
(`common/shim.c`: `snprintf`, `strtod`, `strftime`), as in llama.cpp.
`tools/simple_chat` is examples/simple-chat with a `-s` seed: with the seed
fixed in llama.cpp's too, three-turn chats in English and Spanish give the
same bytes on all three models. Like simple-chat it runs 4 threads
(libllama's default, not common's): ggml's flash attention splits a long
KV cache by thread, so the thread count changes the last bits.

## tools/server

`tools/server` is `llama-server`, over [Plod](https://github.com/kaitk/plod)
and [goose-http](https://github.com/kaitk/goose-http) (HTTP/1.1 with
keep-alive and chunked responses, worker threads) and `common/jdoc` (JSON
written as nlohmann writes it). Goose threads may only use flat globals, and
the model, vocab and templates are not flat, so the program's first thread
loads them and serves the requests, as the lane Plod's workers send them to.
The workers answer `/health`, CORS preflights, and 503 "Loading model" until
the model is loaded; request bodies cross to the main thread as goose-http
shared blobs, and responses come back as mail messages, the events of a
stream as they are generated.

A request that generates takes a slot, as in llama-server: 4 of them by
default, each a sequence of one KV cache they share; with `-np`, each has a
stream of the cache to itself unless `-kvu` is given (without `-c`, of the
context the model was trained with, as `common_fit_params` sets it when the
memory holds it). The cache keeps the slot's
last prompt for a request that starts as it does (the slot is chosen as
llama-server chooses it: the most similar prompt, else an empty slot, else
the one used longest ago). The main thread runs the slots at work together:
each step decodes one batch, with the token each generating slot sampled last
and the next tokens of the prompts, and samples a token for each slot. The
sampler, the grammar, the chat parser and the response so far are globals,
as they were with one slot, so each request's are kept as bytes while the
globals hold another's (`tools/stash`: the server lists them once, and the
list both writes them and reads them back). Requests beyond the slots wait
in their order; the others (`/props`, `/tokenize`, ...) are served between
steps. At each step the main thread checks whether each client is still
there, and frees the slot of one that is not. When the cache is full, a slot
not at work gives up its cells, as in llama-server. A recurrent model
has a state per slot (see tools/batched and tools/parallel). A model whose
file names a decoder start token (`<arch>.decoder_start_token_id`, as
`common_get_gguf_info`'s `is_enc_dec` checks it) gets one slot, with
llama-server's warning; an encoder-decoder model downloaded with `-hf` and
more than one slot stops after its load, as llama-server's `load_model`
does. The tiny models of test-llama-archs all have that key: through
`scripts/compare-server.sh` (llama-dense and mistral-large4, `-np 4 -kvu`)
they gave 26 of 31 requests the same before, the slot chosen apart and the
file type `unknown, may not work` where llama-server guesses it (`(guessed)
all F32`, now `llama_model_ftype`'s as the port's loader guesses it), and
31 of 31 now.

The API keys are llama-server's: any of `--api-key`'s and
`--api-key-file`'s (one a line, `#` lines comments), from `Authorization`
with or without `Bearer `, else `X-Api-Key`, with the `unauthorized` log
line; only `/health`, `/v1/health` and `/` go without one (`/models` did
here, which llama-server no longer leaves open). `-sps` sets the
similarity a slot's prompt needs (0: the slot by LRU alone),
`--no-cache-prompt` the requests' default `cache_prompt`, `--tags` the
model's tags in `/v1/models`, whose `aliases` are now every `--alias`.
Compared with llama-server (scratchpad `opttest.py`, Qwen3 0.6B): 17
requests (keys right, wrong, missing and in each field; `/models` and
`/v1/models`; 6 completions whose slots and cached tokens follow `-sps`)
under 4 sets of options (keys from a file with CRLF, with `--api-key`
too, `-np 2` and 3, `-sps` 0, 0.5 and 0.9, `--no-cache-prompt`, aliases
and tags): 17 of 17 the same in each, and the number of `unauthorized`
lines. `-cms` sets the fewest tokens between two context checkpoints
(8192 before, fixed): granite-4.0-h 350M with chats of long user turns,
one diverging at the second turn and one at the third (scratchpad
`cmstest.py`), reuses the same tokens as llama-server with `-cms` unset,
100 and 0 (22, 575 or 1129 of 1143, by the option), 4 of 4 in each.
`--kv-unified-per-slot N` sizes the KV pool to the slots times N without
`-c` (as `server_prepare_params` does, in the measure child too) and caps
each slot's context at N, with llama-server's lines about the cap and the
one about a slot context beyond the training context (which the port did
not write). Compared on Qwen3 0.6B (scratchpad `perslot.py`: `/props`'
`n_ctx` and slots, `/slots`' `n_ctx`, a prompt too long for a slot and
one that fits) with the pool sized from it, a cap under the streams', one
over them, and `-np` auto: the same in the 4, and the log lines.
`--cache-reuse N` (and a request's `n_cache_reuse`) moves, past the
common prefix, each chunk of at least N cached tokens that the prompt has
next to where the prompt has it (its cells shifted with `seq_add`), not
with an mmproj, a context that cannot shift, nor cells copied from or to
another slot (`shares_cells`); it turns prompt sharing off, as
llama-server does. A request's `id_slot` now takes that slot (wrapped
around), through the same checks of the cache, and waits for it when it
is at work (deferred, as a slot action is). That wait never ended: the
engine, with nothing at work, waited for a new job before it served the
deferred ones, which now it does not. Compared on Qwen3 0.6B (scratchpad
`reusetest.py`: 6 prompts that insert, drop and reorder blocks of 30
facts on slot 0, with `n_cache_reuse` 0, 4 and 64 in some; content,
cached tokens and slot) with `--cache-reuse` 8 and 16, without it, and
with `-sps 0`, under 1, 2 and 4 slots: 6 of 6 the same in each; and two
requests at once for slot 0 (scratchpad `defertest.py`): both on slot 0,
the second after the first with its 8 tokens reused, as llama-server.
`-to` sets the time a request's head, each piece of its body and each
write may take, 600 s by default as llama-server's (goose-http's own were
10 s), and `--threads-http` the HTTP workers. A body sent 3 s after its
head (scratchpad `slowtest.py`) is answered by both, and with `-to 2` cut
by both: llama-server's httplib closes the connection, goose-http answers
408 first. `--api-prefix` serves the routes under the prefix alone (the
rest 404), the API key checked against the whole path, so that
`<prefix>/health` needs it where the bare `/health` does not, as
llama-server's public endpoints are the bare ones; the 401's body is now
the middleware's (`message`, `type`, `code`). Compared with `/api` and
with `/api/v2` and a key: 8 routes, each with a key, without one, with
one without `Bearer` and one in `X-Api-Key` (32 requests): the same in
each, but `/props`' build and media marker. Not ported: `--reuse-port`
(goose-http gives each worker its own `SO_REUSEPORT` listener on Linux,
and has none on Windows), `--sse-ping-interval` (the pings of a stream
that waits, which goose-http's workers would need their own waits for).

The chat template's kwargs are llama-server's: those of the command line
(`--chat-template-kwargs`, `enable_thinking` from `--reasoning on|off`,
`--reasoning-effort`, `--reasoning-preserve`, and `preserve_reasoning`
true when none is given, as `common_params_parse` sets it), then the
request's `chat_template_kwargs` over them, one value a key, in the order
of a `std::map`; `enable_thinking` read from the merged ones, and a
request's `reasoning_effort` `none` or `off` turning thinking off (the
kwarg kept only when the template lists that level). At startup the lines
about preserving reasoning, and the deprecation warnings of
`--chat-template-kwargs`. Compared with llama-server on LFM3 1.7B (whose
template preserves reasoning; scratchpad `kwtest.py`): 8 `/apply-template`
requests with a history that has reasoning (the request's
`preserve_reasoning`, other kwargs, `enable_thinking` as a boolean and as
a string, `reasoning_effort` `off`, `none` and `high`) under 5 sets of
options (none, `--no-reasoning-preserve`, `--reasoning off`,
`--reasoning-effort high`, `--chat-template-kwargs` with
`preserve_reasoning`): 8 of 8 the same in each, and the log lines.
`--skip-chat-parsing` applies the template without its reasoning format
and parses the answer as content after the generation prompt, reasoning
and tool calls included, as `common_chat_templates_apply_jinja` does when
`force_pure_content` is set, with its warning. Compared on Qwen3 0.6B
(scratchpad `puretest.py`: `/apply-template`, a chat, one with tools, one
with `reasoning_format`) with and without it: 4 of 4 the same each time,
and the warnings, 4 of them.

CORS is llama-server's pre-routing handler's, on the HTTP workers: every
answer's `Access-Control-Allow-Origin` (the request's own origin with
`--cors-origins *` and credentials, `*` without them, the origin when it is
one of a list's, with `Vary: Origin`, none for `localhost`), the preflight
(`OPTIONS`, with `--cors-methods`, `--cors-headers` and
`--cors-credentials`), and with any `--cors-origins` but `*` the
cross-origin requests refused (an Origin not allowed, a cross-site request
without one, a `Host` not loopback on a loopback server: the DNS rebinding
guard), with its log line. A router's child refuses the requests a
browser sends it straight (compared: the same 403 and log line, and the
request through the router answered). The workers carry these settings in their
`App`, which is flat. Whether the connection is loopback is the first
`--host`'s, as goose-http does not give a connection's local address.
Compared with llama-server (scratchpad `corstest.py`: 13 requests with and
without `Origin`, `Sec-Fetch-*` and another `Host`; status, body and the
CORS fields, the order of the fields aside) under 5 sets of options
(none, `--no-cors-credentials`, `--cors-origins localhost`, a list of two,
one with other methods and headers): 13 of 13 the same in each, the log
lines too. The routes of the features not ported (`/cors-proxy`,
`/tools`, `/tools/tasks*`) answer llama-server's 403 `feature_disabled`,
as when they are off, here and in the router.

`scripts/compare-server.py` sends 29 requests to it and to llama.cpp's
`llama-server`, both with their 4 slots, and compares the responses, less
ids, times and the cached-token counts: completions with and without
streaming, stop strings, grammars and JSON schemas, chat with tool calls
(streamed as deltas), prefilled assistant messages and errors. All 29 are
the same, the slot each request got included, with Qwen3 0.6B and Qwen2.5
0.5B, also with a context of 256 tokens, where slots are purged; with gemma-4
E2B and gemma-3 270M (also with 256 tokens), whose sliding-window layers'
cells the server saves as context checkpoints, splitting the prompts as
llama-server does to make them, and evaluates a later prompt from; and with
Mamba 130M and LFM2.5 230M (a hybrid) with one slot. With `-np 2`, a stream per slot, all 29 are the
same too with Qwen3 0.6B and gemma-3 270M; with `-c 1024 -np 4 --context-shift`,
slots of 256 cells, the four context-shift requests of Qwen3 are the same,
shifted as many times. A recurrent state is checkpointed as llama-server
checkpoints it, and a checkpoint holds what llama_state_seq_get_data writes
with LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY (the sliding-window layers' cells,
the recurrent state): three chats with one 2669-token system prompt to
LFM2.5 with one slot evaluate 2669, 513 and 516 tokens on both servers, the
rest from the cache (from the last checkpoint before the question), and on
gemma-3 270M 3049, 12 and 15. The sliding-window layers
keep a smaller cache of their own, as llama.cpp's `llama_kv_cache_iswa`: with
gemma-3 270M, 1500 tokens of llama-completion and 3 clients of 700 tokens of
llama-parallel, past the windows, where that cache overwrites its cells, are
the same. Requests served at
the same time are not compared with llama-server's, since which batch a
token falls in depends on when each request arrives, and that changes the
last bits of its logits; in a test build that decoded one slot per batch,
four requests at once gave the responses of the same four served one after
another.

### Text to speech (/tts, /v1/audio/speech)

With Kokoro's, Soprano's or tiny-voca's mmproj the server loads the generator
alone, as llama-server's mtmd does (no encoder; tiny-voca's with its
letter-to-sound model and its two frame stacks); with LFM3-Omni's, LFM3-Audio's
generator beside its encoders. It loads the model's `tts` template with
its dictionaries (`common/tts_prompt.goose`, shared with `tools/tts`).
`/tts` and the OpenAI speech API (`/v1/audio/speech`, `/audio/speech`) take
the request as `handle_tts_impl` does: a form's fields turned back into
numbers and booleans (`parse_tts_body`), OpenAI's `voice` object,
`response_format` and `stream_format` (`convert_speech_to_tts`), the TTS
schema's fields and limits, the voice check, the speaker reference refused
(Kokoro and Soprano have no voice encoder; LFM3-Audio decodes it and
ignores it, with llama.cpp's warning), and the delivery checks of
`mtmd_helper_gen_audio_set_input` (a speed for Kokoro and tiny-voca alone). The backbone
runs on a slot with embeddings on and every token an output
(`server_output_limits`). Soprano's sampler is the server's, with its TTS
defaults (a repetition penalty of 1.05 over 512 tokens). A model without a
chat template only speaks: `/completion` and the chats are a 501, and
`/v1/models` lists `audio` as its only output. The speech is generated whole
once the request has its slot
([ADR 0036](../decisions/0036-server-speaks-a-tts-request-whole.md)). A
stream of LFM3-Audio's WAV has the header of unknown length
(`UINT32_MAX`) that its pipeline sends first, in the same one chunk. A
launch whose input the generator refuses leaves the slot's time of last use
as it was, as llama-server does not release that slot, and the next
request's slot is the same.

Compared with llama-server (`-dev none --no-mmproj-offload`, a seed in each
request): Kokoro-82M, 31 requests: `/tts` and `/v1/audio/speech` in WAV,
float PCM and 16-bit PCM, streamed (`stream`, `stream_format`), a voice by
name and as `{"id": ...}`, a speed (and one given as a string), a text of
four sentences (1 MB of WAV), `raw_prompt`, `lang`, `instructions`; the
errors: an empty `input`, an unknown voice, `loudness`, `cfg_scale`,
`flow_steps` (out of its limits, and in them), `speed` 0, `top_p` and
`top_k` strings that are no number or too large, a `speaker_ref_b64` that
is no base64 or is with a voice, `mp3`, `stream_format` `sse`, a text with
no phoneme, an empty body, a body that is no object, `/completion`,
`/infill` and a chat. The status, `Content-Type`, the length or chunking
and the body are the same. Soprano 1.1 80M, 16 requests: sampled, greedy,
`top_k` and `top_p`, `repeat_penalty`, PCM, streamed, `n_predict` 1 (the
error of fewer than two frames) and 20, `max_tokens` as a string, a speed
and a speaker reference (the errors), a voice, a long text, a completion,
and a speech after it: the same. On Vulkan (the defaults, against the
workflow's llama-server) five of Kokoro's and four of Soprano's: the same.
tiny-voca, 14 requests on the CPU and on Vulkan: seeds, the voice F2 and
an unknown one, speeds 1.5, 0.5 and 0.1 (past its range: llama-server's
"failed to finalize TTS output", as the pipeline checks it when it
speaks), PCM, 16-bit PCM, a stream, `/v1/audio/speech` with unknown
words and with a speed, an empty `input` and `/completion`: the same
status, headers and bytes; `/props` but `ui`, `media_marker` and
`build_info`. Chatterbox Turbo, 14 requests on the CPU and on Vulkan:
seeds, `temperature` 0 with `n_predict` 40, `top_k` and `top_p`, the
voice `default` and an unknown one, a speed (refused), PCM, 16-bit PCM, a
stream (the header of unknown length, as its pipeline sends), `n_predict`
10, `/v1/audio/speech`, an empty `input` and `/completion`: the same;
`/props` reports its speaker encoder as an audio input, as llama-server's
does. With a speaker reference: spk.wav as `speaker_ref_b64` (seed 42,
513 codes) and as a `multipart/form-data` file, the mp3 in base64, a voice
with a reference (the error) and a request after them (the default voice
again): the same.
Pocket TTS English without voice cloning, 16 requests on the CPU and on
Vulkan: seeds, `temperature` 0 and 0.8 (the flow's noise; the backbone's
sampler runs and its token is not used), the voices `vera` and
`GIOVANNI` (matched without case, the template given the name as sent)
and an unknown one, a speed (refused), PCM, 16-bit PCM, a stream (the
header of unknown length), `n_predict` 10, a text of two chunks,
`/v1/audio/speech`, an empty `input` and `/completion`; a speaker
reference in base64 and as a form's file (no voice encoder: the 400 of
llama-server), a form with a voice: the same status, headers and bytes;
`/props` (its four voices) but `ui`, `media_marker` and `build_info`.
Phonon, 7 of them on the CPU: the same. Kokoro's `AF_HEART` and
`af_heart`, Chatterbox's `DEFAULT`: the same.
Reverb-TTS, 17 requests on the CPU (15 of them on Vulkan too): seeds, two voices (`EN_MALE_ANGRY`
matched without case), a Spanish voice with `lang`, an unknown voice,
`speed` 1.5 and 0.7 and `flow_steps` 4 (both its pipeline takes), PCM,
16-bit PCM, a stream (the whole WAV in one chunk, as its pipeline gives
it), `/v1/audio/speech`, a `cfg_scale` (refused), an empty `input`,
`/completion` with a seed and a speaker reference without its transcript
(llama-server's 500) and a request after it: the same status, headers and bytes
(the completion's but for its timings); `/props` but
`ui`, `media_marker` and `build_info` (its clip encoder an audio input,
as llama-server's). A speaker reference with its transcript (spk.wav and
the mp3 in base64, spk.wav as a form's file), one without it and one
with a voice (the errors) and a request after them, on the CPU and on
Vulkan: the same.
Chatterbox Multilingual V3, 17 requests on the CPU (the context's
sequences doubled for its guidance, the unconditioned one of slot s at
`n_seq_max / 2 + s`): seeds, Spanish, `FR`, no language, `temperature` 0,
the voice `default` and an unknown one, `n_predict` 20, PCM, a stream,
`/v1/audio/speech`, an empty `input`, `/completion`, a speaker reference
in base64 and as a form's file, and a request after them: the same status,
headers and bytes; `/props` but `ui`, `media_marker` and `build_info`. On
Vulkan the same 17 with `-c 104448`: the same. Without `-c`, llama-server
fits the context to the device with the mmproj's worst-case memory
(`mtmd_get_memory_usage`, 1700 MiB here) added to the target, which the
port does for an encoder's mmproj ([below](#the-fit-with-an-mmproj)) but
not yet for a speech generator's: it fits 117760 cells where llama-server
fits 104448, and on this machine's iGPU the longest request then runs out
of device memory (`ErrorOutOfDeviceMemory`).

### The fit with an mmproj

Before it fits the context (`--fit`, not on a resume), the server keeps
the mmproj's worst-case memory free too, as llama-server adds
`mtmd_get_memory_usage` to `fit_params_target`
(`mtmd::mmproj_fit_usage`): the mmproj loaded without its data, its
warmup graphs reserved on its scheduler and not computed (the image of
`warmup_image_size`, as each projector sets it, DeepSeek-OCR's widest row
of tiles too, and the audio encoder's `warmup_audio_size` frames), the
largest buffer of each backend kept; with a GPU its share is the weights
each model takes (those `load_tensors`' common part names without a
prefix, `v.patch_embd.*` and the like, once for each model; not the host
tables read with `get_vector`) and the GPU's compute, without one only
the compute, as the weights' buffer type names no device of the list; an
mmproj kept on the host beside a GPU adds nothing. Compared with the
`[mtmd] adding X MiB to fit_params_target` lines of llama-server at `-lv
5`: 26 mmproj on Vulkan (LFM2-VL, Qwen2-VL, Qwen2.5-VL, Qwen3-VL,
InternVL 2.5 and 3, SmolVLM, granite-docling, gemma-3, MobileVLM,
Youtu-VL, DeepSeek-OCR, GLM-OCR, HunyuanOCR, LightOnOCR, Mage-VL,
MiniCPM-V 4.6, PaddleOCR-VL, dots.ocr, gemma-4 E2B with its audio,
Qwen2.5-Omni, Ultravox, Voxtral, Qwen3-ASR, Cohere Transcribe,
LFM2-Audio) and 9 on the CPU: the same to the hundredth of a MiB; the
context fitted with `-fitt 13000` (Qwen2-VL, 18688 cells) and on the CPU
the same. With LFM2-VL and `-fitt 14200` on Vulkan the port fits one step
of 256 cells more, as it does without an mmproj: a difference of the
text model's fit, not of the mmproj's share. Not yet: a speech
generator's mmproj (its generator's reserves, `warmup_steps`).
LFM3-Omni's tiny test model, 16 requests: sampled and greedy (both with a
seed: MaskGIT's order is random), the male voice, Spanish, PCM, streamed in
WAV, in float PCM and through `stream_format`, an unknown voice, a speed,
a speaker reference that is no audio (the errors), a longer speech, then two
completions and a chat (the same but for the timings, from the same slot);
a speaker reference that is a WAV (ignored), and `multipart/form-data`
forms with their fields as strings (a stream, a file, a seed and a
temperature that are no number, `top_k` and `top_p`): the same; Kokoro with
the same forms: the same. LFM3-Omni 2B (Q4_K_M, mmproj Q8_0) on the CPU and
on Vulkan, a sentence and a stream with the male voice: the same.
`/props` the same but for `ui` (the port has no web UI) and LFM3-Omni's
`video` (not ported), with Kokoro's 54 voices and LFM3's two; asleep (`--sleep-idle-seconds 2`) and woken by the next `/tts`: the
same speech before and after.

Two bugs of the port showed there. Kokoro's graph gave no logits:
llama.cpp's reuses the token table as a head "so a sampler can still run",
and the server's context, without embeddings, read the hidden states as
logits and crashed. A chat to Kokoro tokenizes text with bytes its
vocabulary has no token for: llama.cpp throws `unordered_map::at` (a 500),
and the port aborted. Now the server fails the request with that message,
and the other programs still abort, as llama.cpp ends with the exception
uncaught.

### Router mode (no model given)

A server given no model is a router ([ADR 0025](../decisions/0025-router-proxies-in-threads.md)).
It lists the models of the download cache, of `--models-dir` and of
`--models-preset`: each is a preset (`common/preset.goose`, ported from
`common/preset.cpp`), with the router's own options over it. Each model's
command line comes from its preset: its options in the order of their
first names, each under its last one, with `--host`, `--port`, `--alias`
and `--log-colors` set. A model is loaded on `POST /models/load`, or when a
request names it (unless `--no-models-autoload` or `?autoload=false`).
Loading starts the port's own server as a child, which:

- reports `ready` on its stdout;
- writes its log to stderr, which the router prints after `[port]`;
- exits on the router's command or when its stdin closes.

The requests that name a model pass on to its child, the response coming
back as it is made. With `--models-max`, the queue and the eviction of the
idle model used longest ago are llama-server's.

Compared with llama-server's router, on a `--models-dir` holding a single
file (Mamba 130M) and a directory (Qwen3 0.6B), plus the download cache's
7 models, with `-t 4 -c 2048`:

- `GET /models`: the same entries (ids, statuses, arguments, presets,
  sources, `context_length`), but for the times, the program's path and
  the ports.
- 18 requests, the same responses:
  - the errors: a model not named, not found, not loaded with
    `autoload=false`, already running, not running;
  - `/models/load`, a chat, a streamed completion, `/tokenize`, `/props`
    of a model;
  - a model loaded by the request that names it;
  - `/models/unload`, and each model's entry after each step.
- With `--models-max 1`: a request for a second model queues, the first is
  evicted, the second loads and answers, and a load of the first then
  makes room. The statuses after each step are the same, and so are the
  router's 16 log lines (but for the ports).
- `GET /props` without `?model=`: the same but for `build_info`.
- `GET /models/sse` while a model is loaded and unloaded: the same events
  (`model_status`, then `status_change` loaded with the child's info, and
  unloaded with its exit code), but for the info's `created`.
- The loading progress each child reports (`status_change` loading with
  `progress`: the stages, the current one and its share read), from the
  text model, the draft model and the mmproj, the first and last sample of
  each stage and one every 200 ms of the others, as llama-server's
  `load_progress_callback`: with SmolVLM 256M, itself as the draft
  (`--spec-type draft-simple`) and its mmproj, the same 9 lines on the
  child's stdout; with Gemma 3 4B read without a mapping (`-lm none`), the
  same lines but for the samples in between, whose number and values
  depend on the time the reads take.

`DELETE /models?model=<repo:tag>` removes a model of the download cache
(server_models::remove): its instance stopped first (the request waits for
it to exit), the entry gone from the list (its slot kept, marked, so that
the indices of the router's waits and queues stay), and its files with
`common_download_remove`: the snapshot entries of its tag that no other
tag's plan loads, then the blobs no entry leads to (the whole repository
without a tag). `&sidecar=<kind>` removes that sidecar's files alone, and a
name with no model but an unfinished download (`unfinished-downloads.json`
in the cache, kept as llama.cpp keeps it) removes that and its partial
files. `GET /models` now lists each model's `sidecars` on disk as the
offline plan resolves them, an unfinished download's `incomplete_sidecars`,
and each unfinished download with no model as `incomplete`. Compared with
llama-server's router, `--offline`, each over its own copy of a cache with
LFM2.5 230M (two tags), gemma 3 270M, a model with an mmproj and an
unfinished download: 13 steps (the errors of a model not named, not found,
without a tag, an unknown sidecar; a tag of a repository holding another
one; a sidecar twice; an unfinished download twice; a loaded model; the
model of the sidecar), the same responses, the same `GET /models` after
each (but for the times, the program's path and the children's ports),
the same files left in each cache and the same `unfinished-downloads.json`.

`POST /models {"model": "<repo:tag>", "sidecars": [...]}` downloads a model
of the Hub into the cache (post_router_models): its repository's format
checked, its plan (the Hub's files, the cache's when the Hub cannot be
reached) resolving something, then a child of the download role (the
server itself, `LLAMA_SERVER_CHILD_ROLE=download`, the repository in
`LLAMA_ARG_HF_REPO`, the mmproj and the drafts by `LLAMA_ARG_MMPROJ_AUTO`
and `LLAMA_ARG_SPEC_TYPE`) pulls it as `-hf` does and reports how it went.
The entry is `downloading`, then `downloaded`; the next request reloads
the list (load_models' reload: the downloaded entry erased, the sources
read again, the new models added, `models_reload` sent), and the model
is the cache's again. A download over a model already there is a resume,
refused for one downloading, running, or not from the cache; `DELETE` of
one downloading cancels it. The list follows the mapping's order (by
name) after a reload as before. Compared with llama-server's router over
copies of the cache, `--offline` and `HF_ENDPOINT` at an address that
does not answer (so that nothing is downloaded; the plans come from the
cache): 12 steps (the errors: no model, not a string, a repository
without '/', one that resolves nothing, an unknown sidecar; a download
of a cached model twice, with and without sidecars, of a model loaded,
of a tag removed before), the same responses, the same `GET /models`
after each but for the times, the program's path and the ports, the same
files in each cache; and the same `/models/sse` events for a download and
a removal (`model_status` downloading, `download_finished`,
`models_reload`, `model_remove`). The router's earlier comparisons (18
requests, the stream routes' 21) are still the same. Not yet: a child
that fails is told by its exit rather than by its report (the same
`download_failed` event and state), and `-hf`'s draft sidecars (`mtp`,
`dflash`, `eagle3`, `dspark`), which the port's downloads do not pull yet.

Each file of a download child tells the router how far it is
(server_download_progress): its start, its resume offset once the HEAD
gives its size, its bytes every thousandth of the file (one update every
100 ms per file at most, the first always), and its end; a file in the
cache starts and ends at once. The C of the downloads writes those lines
to the router's pipe itself (Goose cannot be called back from C, see the
LoRA callbacks), and the router keeps each file's `done` and `total` in
the entry's `progress`, by URL, and sends it as `download_progress`. The
router's stop now cancels the transfer (is_cancelled: libcurl's progress
function aborts it, no attempt follows), its partial file kept, so that a
later `POST /models` resumes it; `POST /models/unload` of a model that is
downloading stops it so, the request waiting for the download's end, and
`?wait=1` waits until an unloaded instance is down. The list is reloaded
after a download only by the routes that look a model up as llama.cpp's
get_meta and get_all_meta do (`GET /models`, `/models/load`,
`/models/unload`, the requests passed on, the stream routes of a known
conversation), not by `POST` and `DELETE /models` or `/models/sse`: a
`POST /models` after a paused download sent a `models_reload` of its own.
Compared with llama-server's router through a Hub of one repository
served locally (`HF_ENDPOINT`, LFM2.5 230M Q4_K_M at 20 MB/s, ranges
answered; this machine's llama-server has no TLS): a download, the same
`/models/sse` events, the same 86 `download_progress` and the same `GET
/models`; a download paused at about 20 MB by `/models/unload` and
resumed by another `POST /models`, the same events but for the byte at
which each stopped, the same responses, a partial file kept in each, the
same `GET /models`. DELETE's 13 steps, POST's 12, the SSE events, the
router's 18 requests and the stream routes' 21 are still the same (but
for a child's port).

A child's log reaches the router as it is written: every program now
writes stderr unbuffered, as llama.cpp's logger flushes each message, where
the C runtime had held it back until the program ended when stderr is a
pipe.

`--models-memory-margin` (server_models_sched's memory accounting): a
child measures each model at the smallest context --fit may pick and at
the one it picks (`common_measure_memory`, `fit::measure_rows`), one at a
time. Its report (`measuring`) gives the min and max of the model's memory
in `/models` and in a `model_memory` event; the running instance's report
replaces the estimate (`effective`). A model loads only where its min fits
on each device beside what the running ones hold, the margin kept free;
the idle ones used longest ago are unloaded first. Compared with
llama-server's router (`--models-dir` with Qwen3 0.6B and Mamba 130M, the
download cache's 7 models, `-c 2048 --models-memory-margin 512`):

- the measure child's report, byte for byte but for the line end, on 9
  sets of arguments (Qwen3 0.6B, Mamba 130M, Gemma 3 4B, Granite 4.0-H;
  `-np 2` and `-np 3` with and without `-kvu`, `-c 8192`, `-c 0`, `-fit
  off`);
- the router's lines about the measures, the `model_memory` events and
  `/models`' `memory` through a load and an unload, for the 7 models,
  Ling-3.0-tiny (bailingmoe3) too since the fix below.

The reference here is built for the CPU, where only the host's memory is
reported and nothing limits a load. On the iGPU (Vulkan) the port alone
was checked: the models' needs on `Vulkan0` logged, and with a margin too
large for two models a second load unloads the first, then loads anyway
with a warning, as llama-server's `make_room` does.

Fixed on the way: the worst-case graph of a context with several streams
counted one output per token rounded to a multiple of the streams, where
llama.cpp counts the tokens before rounding (a compute buffer 0.6 MiB too
large with `-np 3`). And with a unified cache over several sequences
(`-np` auto, or `-np 4 -kvu`), Ling-3.0-tiny's compute buffer was 32 KiB
larger: ggml-alloc's trace on both sides (as a test, reverted) showed an
input more, the list of each sequence's cache rows (`flash_attn_ext_rows`),
which llama.cpp never builds for MLA's K-only cache
(`llm_graph_input_attn_k`, a dense mask over the cache); `reads_rows` now
says so. The trace showed too three copies (`cont`) per layer that
bailingmoe3's graph does not make: its delta net's output, the gated one
and the MLA output are reshaped. Since then the trace's allocations are
llama.cpp's one by one, but for a free after the graph's last product (the
final norm, which llama.cpp keeps), which leaves the buffer's size as it is.

The stream routes go through the router too: it remembers the model of
each request's `X-Conversation-Id` (before the wait for its model, whose
request a `DELETE /v1/stream` then cancels), passes `GET /v1/stream` on to
that model's child (503 while it loads, 404 without one), asks each child
that serves some of `POST /v1/streams/lookup`'s ids for those alone
(250 ms each) and puts their answers one after the other, and passes
`DELETE /v1/stream` on (204 always). A session's request that waited for
its model reads its child's answer to the end when its client leaves.
Compared with llama-server's router (`--models-dir` with Qwen3 0.6B and
Mamba 130M, scratchpad `rstream.py`): 21 requests the same (the errors
without an id, of an unknown one, of a bad body; a session started with
the model's load, replayed from 0 and from 50, looked up alone and with
another, deleted; the stop of a request whose model loads; a `GET` while
it loads), all but the sessions' `total_bytes`, which follows the length
of the timings in their events; the router's log lines about them the
same too.

Each model's `architecture` in `/models` comes from its files, read
without a download, as `update_caps` reads them: the input modalities from
its mmproj (`clip.has_vision_encoder`, `has_audio_encoder`; the one of
`--models-dir`'s folder, of its preset, or the one the download cache
holds beside a cached model, none with `--no-mmproj`), the output ones
from its `decision.type` and whether it speaks; a loaded model's child then
gives its own. Compared with llama-server's router (`--models-dir` with
SmolVLM 256M and gemma-3 4B in folders with their mmproj, Qwen3 0.6B, and
the download cache's models; scratchpad `capstest.py`): every model's the
same at startup (`image` for the two), and through a load and an unload of
SmolVLM and of Qwen3 but for `video`, which llama-server's child adds and
the port's does not read (see the images' notes). The cache's mmproj is
not exercised: none of the cached models has one.

Found on the way: the timings of a response were the port's clock in ms
with all its decimals, where llama.cpp subtracts whole microseconds
(`ggml_time_us`, so `"prompt_ms":19.257`), and `predicted_per_token_ms`
and `predicted_per_second` counted every token where llama.cpp now
counts the generation's steps, the first token's coming from the
prompt's logits (`n_gen_steps`, 0 without a divisor). Both are
llama.cpp's now.

Every 404 now has the body of llama-server's error handler,
`{"error":{"message":"File Not Found","type":"not_found_error","code":404}}`,
as `httplib` replaces any 404's body.

### Sleeping (--sleep-idle-seconds)

After `--sleep-idle-seconds` with nothing to do, the server frees the
model, its context, the draft model, the mmproj, the adapters and the
slots, and loads them again for the next request that uses the model
([ADR 0027](../decisions/0027-server-sleep-frees-and-reloads.md)).
`/health`, `/props`, `/metrics` and `/models` answer meanwhile. Compared
with llama-server, both with `--sleep-idle-seconds 2`:

- Qwen3 0.6B, 11 requests with sleeps between them: a completion before,
  after waking and again; `/props` (`is_sleeping` false, true, false),
  `/models` and `/health` while asleep; `/slots`; a chat and `/tokenize`
  after waking. The responses are the same but for the times, and `/slots`'
  task ids, which follow the requests each server had served before.
- The same completion across sleeps, with the same text: with a LoRA
  adapter and `--cache-disk` (the same file, byte for byte, and the same
  log lines of the disk cache at each load); with a control vector
  (SmolVLM 256M); with SmolVLM as its own draft model (`--spec-type
  draft-simple`) and its mmproj, where a chat with an image gives the same
  answer before and after.
- Router mode, its child given `--sleep-idle-seconds 2`: the same
  `/models/sse` events (loaded, sleeping, the loading progress of the
  wake, loaded without info), `sleeping` in `/models`, the same answer.
- Memory: five cycles keep the same private bytes (Qwen3 0.6B: 74 MiB
  asleep, llama-server 11 MiB).

`/models/sse` of a server with one model (`server_models_sse` with
`replay_last`): its status changes (loading with the progress, loaded with
the model's info and memory, sleeping, loaded again on waking), the last
one first to a new client. The memory is `server_model_memory`: the
context's size and, for the GPU, the host and the other buffer types, the
bytes of the weights, the cache and the compute buffers
(`context::memory_rows`, `common_memory_breakdown_rows`). The same events
as llama-server's through a sleep and a wake, and the first one a client
gets after the load the same bytes but for `created`, with Qwen3 0.6B,
Mamba 130M and Gemma 3 4B (whose sliding-window layers have a cache of
their own). While the model first loads the workers let `/models/sse`
through (every other route but `/health` answers 503, as llama-server's
middleware does), and the clients that come are taken at each progress
report: a client from the start, through the load, a sleep and a wake,
gets the same 10 events as llama-server's, byte for byte but for
`created`. A router's child now sends that memory with `ready`, and the
router passes it on in its own `status_change`, as llama-server's does.

### Images (--mmproj)

With an mmproj the server reads images as llama-server does: a chat
message's `image_url` parts (a `data:` URL or bare base64; `file://` under
`--media-path`; an http(s) URL, see below) and `/completion`'s `multimodal_data`
become markers in the prompt (a chat's a new one for each request, as
`oaicompat_chat_params_parse` makes it so that the text cannot hold one,
`LLAMA_MEDIA_MARKER` or not), and `mtmd` turns them into the image's
tokens, `TOKEN_NULL` in the slot's tokens with the image beside them, its
id the SHA-256 of its file (llama.cpp's `vendor/hash/sha256`, unchanged).
A slot's cache is reused up to the first image that is not the same; an
image the cache lacks is encoded when its request takes the slot and
decoded on its own when the slot reaches it, before the batch of the step,
as `process_mtmd_chunk`. Context shift is turned off, as llama-server turns
it off. `scripts/compare-server.py` with an image (the third argument, and
`LLAMA_MEDIA_MARKER=<__media__>` for both servers; a chat's marker is
random on both, the same for the comparison) adds 11 requests: chat
with one image, the same image again from the cache, streamed, two images
in one message, text after them, `multimodal_data`, `/apply-template`, and
the errors of a bad image, a `file://` URL without `--media-path` and more
markers than images. With SmolVLM 256M and gemma-3 4B, on the jpeg of llama.cpp's tests: 40 of the 42 requests the same; the other two are `/models`, where llama-server, built with a video decoder, lists `video` among the input modalities, and this port reads no video.

An http(s) URL is downloaded as `handle_media` does it, through
`common_remote_get_content` with a `resolve_host`: each hop's host
resolved (getaddrinfo, as httplib's `hosted_at`) and refused when one of
its addresses is not public (`server_addr_is_public`) unless
`--media-allow-private-urls`, the connection pinned to the first address
(libcurl's `CURLOPT_RESOLVE`, for httplib's
`set_direct_hostname_addr_map`), the redirects followed by hand, 5 at
most, each against the URL it came from (`common_http_resolve_location`),
10 MB at most and 10 s without data; the URL's user and password go as
basic authentication, as httplib's `set_basic_auth`. A local Python server
(an image, a 404, a 302 with and without a `Location`, absolute, relative,
`//` and chained redirects, 5 and 6 of them, a loop, an 11 MB file,
basic authentication with and without the user, a refused port) and the
URLs that fail before a request (no scheme, another scheme, a port that
is no number or too large, an unclosed IPv6 literal, a host that does
not resolve, `127.0.0.1`, `localhost` and `[::1]` without the flag), to
both servers with SmolVLM 256M: the same 22 responses, statuses and
errors, and the same `handle_media` log lines. An https URL is
downloaded too; the reference built here has no TLS (llama-server then
answers that HTTPS is not supported), and the port's answer from the
https URL is the one both give from the same image over http.
`tests/net.goose` checks the public and private ranges.

The chat's media errors have llama-server's status too, which follows the
exception's type: bare base64 that decodes to nothing, an image without
`--mmproj`, audio and video are runtime errors (500s, `server_error`); an
image that is no image is a 400 there, as the chat's tokenizing catches it.

Two bugs this found. The vision encoder built its graph in the memory of the
text model's, which a context keeps from one decode to the next: the first
graph the text model reused after an image ran on overwritten tensors (the
encoder now has memory of its own). And a step that decodes an image keeps
no checkpoint, but cuts its batch where a checkpoint would go as any other
step does; the port cut it only in the steps with no image, and the
different ubatches changed the last bits of the logits.

Qwen2-VL and Qwen3-VL in the server: an image takes max(nx, ny) positions
of M-RoPE, fewer than its tokens, so a slot's token is at the position of
`server_tokens::pos_next` (its index, past the positions of the images
before it), which the batch, the cache's removals and copies and a
checkpoint's restore get; `size_up_to_pos` goes back from a position to the
tokens. The image itself is decoded with its planes (`add_mtmd_chunk`).
With Qwen2-VL 2B and Qwen3-VL 2B (Q4_K_M, the mmproj Q8_0, `-t 4 -c 4096
-np 1`), on the jpeg of llama.cpp's tests: a chat with the image, its
follow-up from the cache (455 and 353 tokens cached, the text after the
image at the shifted positions) and `multimodal_data` with `n_probs` give
llama-server's text, usage and probabilities, the same bytes. And
`scripts/compare-server.py` with the image (4 slots, `-c 8192`): 40 of the
42 requests the same for each, the other two `/models` (video, as above);
`scripts/compare-reuse.py` all the same.

`/detokenize` with `with_pieces` writes a piece as a string when it is
whole UTF-8 sequences by their bytes' structure (`is_valid_utf8`, now
`common/utf8`, which `common_parse_utf8_codepoint`'s readers in the Jinja
builtins and the JSON schemas share), else as its bytes; it used to take
nlohmann's stricter reading, which turns overlong forms and surrogates
into bytes where llama.cpp keeps a string. `tests/utf8` checks both.

## The console and tracing

Goose programs get their arguments in the Windows code page, where
llama.cpp's get UTF-8 from their manifest; `console::utf8_args` reads the
command line as UTF-8 (a Japanese prompt failed before it).

`LLAMA_GOOSE_TRACE=1` prints sums of layer 0's tensors to compare with
llama.cpp's eval callback.

`LLAMA_GOOSE_TRACE_NODES=1` makes the scheduler's eval callback print the
op, shape and sum of every node it runs (`llama/shim.c`), summed as
llama.cpp's `common_debug_cb_eval` sums them; it needs the scheduler, so a
GPU in the registry, with any `-ngl`. `scripts/compare-node-sums.py` sets
it against `llama-eval-callback`'s log, node by node, and names the first
that differs: that is how glm4's precision was found, and that a ubatch with
no output computed one. The branches of an input that
`ggml_build_forward_select` leaves aside (the mixed batch's, for a text
batch) read inputs neither side sets: their sums can differ, and change
nothing.
