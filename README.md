# llama.goose

**[llama.cpp](https://github.com/ggml-org/llama.cpp) ported to
[Goose](https://aardappel.github.io/goose/).** The tokenizers, the model
graphs, sampling, grammars, chat templates, tool calls and `llama-server`
are rewritten in Goose; ggml, the tensor library under them, stays the C it
is and is built by `goose build`.

It writes the same text as llama.cpp, byte for byte, at about the same
speed. It builds with a tenth of the CPU time, without CMake, into binaries
a third of the size. It is a work in progress: it runs on the CPU only, and
a good part of llama.cpp is [not ported yet](#what-is-missing).

Follows llama.cpp `dfdfca22b` (2026-11-24), ggml 1.0.0.

## At a glance

| | llama.goose | llama.cpp |
|---|---|---|
| Generated text | the same bytes, checked on 65 architectures | the reference |
| Building server, completion, perplexity, simple and cli | 151 s, on one core | about 1,600 CPU-seconds |
| `server` binary | 6.0 MB | 17.6 MB |
| Server speed, one request (Qwen3 0.6B) | 66 tokens/s | 67 tokens/s |
| Server speed, four requests at once | 130 tokens/s | 138 tokens/s |
| Build system | `goose build` and one shell script | CMake |
| Backends | CPU | CPU, CUDA, Vulkan, Metal, ... |
| Architectures | 148 (82 checked on their tiny model alone) | more than a hundred |
| Platforms checked | Windows, MinGW-w64 gcc | Windows, Linux, macOS, Android, ... |

Where the figures come from: [Numbers](#numbers).

## What you get

- **The same output.** Each of the 65 architectures writes, with greedy
  sampling, the bytes `llama-simple` writes; with a seed, `tools/completion`
  writes what `llama-completion` writes; the server gives `llama-server`'s
  responses to 29 requests. llama.cpp's own test cases for grammars, JSON
  schemas, Jinja, chat templates and tool calls are run against what
  llama.cpp makes of them. See [How it is checked](#how-it-is-checked).
- **Short builds.** A program is one C file that gcc compiles on one core:
  73 s for the server, 4 to 36 s for the others. ggml is compiled once and
  cached.
- **Small binaries.** 3 to 6 MB, where llama.cpp's are 6 to 18 MB.
- **The same speed.** The kernels, the weights and the KV cache are ggml's
  on both sides, and the code around them keeps what llama.cpp does per
  token: a thread pool that stays, a graph run again while its shape
  holds, a partial sort for top-k.
- **No CMake.** The Goose compiler and gcc; `scripts/build.sh` builds a
  program, `scripts/test.sh` builds and runs the tests.
- **Source to read.** About 34,000 lines of Goose (`llama/` 12,700,
  `common/` 15,300, `tools/` 5,500). Each file starts with the llama.cpp
  sources it ports, and a script reports every week which of them changed
  upstream.

## What is missing

Compared with llama.cpp at the same commit. ❌ is not ported; 🟡 is ported
in part.

| Area | Missing |
|---|---|
| 🟡 GPU | Vulkan's backend builds in (see [Building](#building)), and the models run on it on one device, all their layers offloaded or some (`-ngl`, by default all of them, as llama.cpp's; the rest stay on the CPU). `-fa auto` turns flash attention off where llama.cpp does (some layers on the CPU), `-fa on` keeps it, and `-fa off` stores the V cache transposed and runs the image encoder without it, as llama.cpp does ([ADR 0012](decisions/0012-flash-attention-off-as-auto-does.md), [ADR 0014](decisions/0014-fa-off-transposes-the-v-cache.md)). Not several GPUs, nor the other backends: CUDA, Metal, SYCL, OpenCL, ... |
| 🟡 Platforms | Built and checked on Windows with MinGW-w64 gcc only. `goose build` with MSVC does not find the C headers yet. Linux and macOS have their branches in the code and have not been checked. |
| 🟡 Architectures | 164 are ported: 70 checked with a real model's text, kokoro (Kokoro-82M's PL-BERT phoneme encoder, the backbone of its speech) with its per-token embeddings and `tools/tts`'s WAV, tiny-voca (tiny-voca's phoneme encoder and the frame stacks of its mmproj) with `tools/tts`'s WAV, bert, nomic-bert, nomic-bert-moe, jina-bert-v2, jina-bert-v3, modern-bert, neo-bert, gemma-embedding, gemma-embedding2 and t5encoder with a real model's embeddings (bge-small-en-v1.5, nomic-embed-text-v1.5 and v2-moe, jina-embeddings-v2-small-en and v3, modernbert-embed-base, NeoBERT, embeddinggemma-300M and -2, t5-v1_1-xxl-encoder), 82 with no model of 4 GB or less in Q4 on the tiny model of llama.cpp's `test-llama-archs` alone. Not yet most of those without a small model (the large mixtures of experts, the 7B and larger dense models), nor the experts of gemma4 and nemotron_h. The tiny models of every ported architecture give llama.cpp's logits, the four diffusion ones its `llama-diffusion-cli` text. deepseek41's prompt pruning is not ported ([ADR 0019](decisions/0019-deepseek41-prompt-pruning-not-ported.md)). [The list](#architectures). |
| 🟡 Other kinds of model | Encoders: bert, nomic-bert, nomic-bert-moe, jina-bert-v2, jina-bert-v3, modern-bert (not its decision models), neo-bert, gemma-embedding and gemma-embedding2 (text), with their WPM tokenizer, for embeddings (`tools/embedding`, the server's `/embedding` and `/v1/embeddings`) and bert's rerankers (`/rerank`); t5encoder (t5's encoder alone, UGM tokenizer) and llama-embed in `tools/embedding`; not yet eurobert (no GGUF of it to compare with), nor the audio decoders. |
| 🟡 Multimodal | Images through the SigLIP encoder, with the projectors of gemma3, idefics3 (SmolVLM) and lfm2 (LFM2-VL, its tiles and thumbnail), InternVL's (an image's tiles and its overview) LightOnOCR's (Pixtral's ViT with 2D RoPE, without Pixtral's [IMG_BREAK]), dots.ocr's, PaddleOCR-VL's (checked with 1.8), GLM-OCR's (GLM4V's encoder without GLM-4.1V's learned positions), Mage-VL's (checked with Cowork 4B), Youtu-VL's (its windows of attention, checked with 4B), DeepSeek-OCR's (SAM and a CLIP ViT, the overview and rows of tiles; the tiles' positions resized as its reference does, not as llama.cpp, [ADR 0037](decisions/0037-deepseek-ocr-tile-positions-as-the-reference.md)), HunyuanOCR's, gemma4's (checked with E2B) LLaVA's MLP projector with the pinpoints' slicing (granite-vision), MobileVLM's LDP and MobileVLM V2's LDPv2 projectors (checked with 1.7B each), glm-edge-v's adapter (checked with 2B), Janus-Pro's aligner (checked with 1B) and MiniCPM-V's resampler (2.5 and 2.6, checked with 2.6) and 4.6's merger (checked with 4.6), in `tools/mtmd_cli`, the server (`--mmproj`: `image_url` parts, `data:`, `file://` and http(s) URLs (public addresses only unless `--media-allow-private-urls`), in chats and embeddings' inputs, and `multimodal_data`) and the cli (`--image`, `/image`). Qwen2-VL's, Qwen2.5-VL's and Qwen3-VL's encoders (M-RoPE positions, the 2D causal mask, Qwen2.5-VL's window attention, Qwen3-VL's deepstack) and LFM3-Omni's (its conv and attention blocks, checked with 2B) in `tools/mtmd_cli` and the server. Audio (WAV, MP3, FLAC) through whisper's encoder with Qwen2-Audio's projector (Qwen2.5-Omni's audio side), Gemma 4's conformer (checked with E2B), Qwen3-ASR's encoder (checked with 0.6B), Voxtral's projector (checked with Mini 3B), Ultravox's (which llama.cpp aborts on; the port fixes its rounding, [ADR 0035](decisions/0035-the-port-fixes-what-llama-cpp-gets-wrong.md)), GLM-ASR's (checked with Nano), Higgs-Audio's (in chunks of 4 s, not streamed; checked with v3 STT), LFM2-Audio's conformer (checked with 1.5B) and Cohere Transcribe 2's encoder with its decoder (checked with nano), LFM3-Omni's (in pieces of 30 s that carry its state, checked with 2B) in `tools/mtmd_cli` and the server (`input_audio` parts, `multimodal_data`). Speech generated by LFM3-Audio's generator, Kokoro-82M's (its English G2P template, PL-BERT backbone, prosody predictor and iSTFTNet decoder) Soprano's (Vocos over its Qwen3's hidden states) and Qwen3-TTS's (its code predictor and code2wav; a speaker reference through its speaker encoder, not the reference codes of a transcript), tiny-voca's, Chatterbox's, Turbo and Multilingual V3 (its guidance; a speaker file through its voice encoder, x-vector and S3 tokenizer), Pocket TTS's and Phonon's (their voices) and Reverb-TTS's (a speaker clip through its codec's encoder), in `tools/tts` and the server (`/tts`, `/v1/audio/speech`). Not the other 31 encoders of `mtmd` (LLaVA's other projectors, MiniCPM-V 4.7, Pixtral, the other audio encoders, ...), the other speech generators (Zonos3, VoxCPM2, Fish Audio S2 Pro, Drama 3, YuE2, MiniMax Music 3, Hibiki; Pocket TTS's voice encoder), nor video. |
| 🟡 Adapters and state | A context's state is saved and loaded with llama.cpp's bytes (`llama_state_*`, the session files of `--prompt-cache`, the server's slot files of `--slot-save-path`), but not the state of the indexer, compressed and sparse caches (the DSA, DeepSeek 4, MiniMax-M3, GLM-5-Next and Qwen4-exp families). |
| 🟡 KV cache | One cache unified for all the sequences (llama.cpp's `-kvu`), or split into a stream per sequence (llama.cpp's default with `-np` and no `-kvu`). The sliding-window layers keep a smaller cache of their own. The server checkpoints them and a recurrent state, as llama-server does. Context shift (`--context-shift`, in `completion` and the server) and self-extend (`-gan`, `-gaw`) move a sequence's positions and rotate its keys. A recurrent model keeps a state per sequence, as llama.cpp's `llama_memory_recurrent`, without its rollback snapshots ([ADR 0024](decisions/0024-recurrent-state-per-sequence.md)); T5 holds one sequence. Not yet deepseek4's and deepseek41's compressed caches with several sequences in one unified cache (`-kvu`). |
| 🟡 `llama-server` | Not the web UI, nor the endpoints [Programs](#programs) does not name. Speculative decoding: a draft model (`-md`) not yet with an encoder, nor with a recurrent state in only one of the model and the draft; no MTP, EAGLE-3 or DFlash. A draft model given without `--spec-type draft-simple` is not loaded: llama-server loads it and does not use it. Router mode (no model given) lists, loads, unloads and proxies the models of the download cache, `--models-dir` and `--models-preset`, with `--models-max` and `--models-memory-margin` (each model measured by a child of its own, the idle ones unloaded for a model that would not fit on its device), and their events on `/models/sse`, each child's loading progress and memory among them; and the stream routes (`/v1/stream`, `/v1/streams/lookup`) to the child that serves each conversation, and each model's modalities from its mmproj and its file; its downloads (`POST /models`, by a child of the download role) and `DELETE /models` (a model's files, a sidecar's, an unfinished download's), with each file's progress (`download_progress`) and a download paused by `/models/unload`; not the progress of the files a model's instance pulls as it loads, nor the service socket; with a speech generator's mmproj, `--fit` does not yet count its worst-case memory (`mtmd_get_memory_usage`; an encoder's it does), so on a GPU it fits a larger context than llama-server ([ADR 0025](decisions/0025-router-proxies-in-threads.md), [ADR 0029](decisions/0029-download-progress-written-by-c.md)). |
| 🟡 `llama-cli` | No video (the port's server reads none). |
| 🟡 `common/` | The argument parser takes all of llama.cpp's options, but those of what is not ported (the draft model outside the server, several devices, ...) fail as an invalid value; it reads no config files (`config.ini`) and no remote presets. Downloads with `-hf` are ported (see [Quick start](#quick-start)), but not from a plain URL (`-mu`) or Docker, nor the cache's lock files. `--fit` is ported for the one GPU the port offloads to, or the host memory without one: the context, the layers on the GPU and the tensors left in host memory, measured before the model is loaded ([ADR 0010](decisions/0010-fit-measures-before-loading.md)); not for several devices or a draft model. So are the KV cache's types (`-ctk`, `-ctv`: quantized, with llama.cpp's attention rotation, the architectures' own too; not FP8), `--swa-full`, the batch's threads (`-tb`, `-tbd`), the CPUs, placement, priority and polling of the threads (`-C`, `-Cr`, `--cpu-strict`, `--prio`, `--poll` and their `-batch` ones; the draft's only checked, as in llama.cpp), `--numa`, the logit biases (`-l`) and `--ignore-eos`, for the programs and as the server's defaults, `--override-kv`, `--no-op-offload`, and the rope's and YaRN's overrides (`--rope-*`, `--yarn-*`). So are the flags of where and how the weights are loaded: `-lm` (mmap, mlock, direct I/O), `-lzm`, `--repack`/`-nr`, `-dev` (`none`, or that GPU), and `-ot`, `-cmoe`, `-ncmoe` (to the CPU). |
| ❌ Other programs | The rest of llama.cpp's tools and examples. |

## What is ported

| Part | Checked against llama.cpp by |
|---|---|
| ✅ ggml: unchanged C, built by `goose build` | `tests/ggml_smoke` |
| ✅ Tokenizers: SPM, BPE, UGM, RWKV, PLaMo2, PLaMo3, test-llama-archs' TEST; Unicode and the pre-tokenizer splits | the same tokens on llama.cpp's 15 SPM and BPE test vocabs; the others through their models |
| ✅ Models: loading (the weights' scales too: per tensor, channel or expert, and the inputs'), the graphs of 65 architectures, the KV cache for several sequences, recurrent states, T5's encoder | the same text as `llama-simple`, the same perplexities as `llama-perplexity`, the same batches as `llama-batched` and `llama-parallel` |
| ✅ Sampling: penalties, DRY, top-k, typical, top-p, min-p, XTC, top-n-sigma, temperature (dynamic too), mirostat 1 and 2, adaptive-p, infill, greedy, dist; the settings a model recommends | the same text as `llama-completion` with a seed |
| ✅ Grammars: GBNF, lazy grammars, JSON schema to grammar | the 526 cases of llama.cpp's grammar tests and the 87 of its JSON schema test: the same parse, the same grammar text |
| ✅ Chat templates: the 54 built-in ones and the Jinja engine, with the task templates' text normalization (`tts_norm_scan`, `tts_norm_sub`, `tts_dict`) | the 539 cases of `test-jinja.cpp` (ZONOS3's and MiniMax Music 3's `tts` templates among them); 215 checks of prompts against libllama and libcommon |
| ✅ Tool calls and reasoning: the PEG parsers, the differential autoparser, the 24 dedicated handlers | llama.cpp's analysis of its 87 templates; the 648 cases of `test-chat.cpp` |
| ✅ The argument parser: llama.cpp's options and their `LLAMA_ARG_*` variables, `-h`, `--completion-bash` | the same `-h` as each of llama.cpp's programs, byte for byte; the same errors |

### Programs

| Program | llama.cpp's | What it does |
|---|---|---|
| `tools/simple` | `llama-simple` | greedy generation from a prompt |
| `tools/simple_chat` | `llama-simple-chat` | a chat with the model's template |
| `tools/completion` | `llama-completion` | text and conversation, interactive, reverse prompts, grammars, JSON schemas, `--jinja`, colors, session files (`--prompt-cache`, `-all`, `-ro`); an encoder-decoder model's prompt through its encoder (T5) |
| `tools/perplexity` | `llama-perplexity` | its default mode, `--ppl-stride`, `--ppl-output-type` and the KL divergence against a base model (`--kl-divergence-base`, `--kl-divergence`), HellaSwag, WinoGrande and multiple choice (`-bf`) |
| `tools/batched`, `tools/parallel` | `llama-batched`, `llama-parallel` | several sequences in one batch |
| `tools/embedding` | `llama-embedding` | the embeddings of lines, pooled (mean, cls, last) or per token, normalized; their cosine similarities, JSON, arrays or plain lines; a reranker's scores (rank pooling) |
| `tools/server` | `llama-server` | `/completion`, `/v1/completions`, `/infill` (`--spm-infill`), `/embedding` and `/v1/embeddings` (`--embeddings`, `--pooling`), `/rerank` (`--rerank`), `/v1/chat/completions` (tools, reasoning, `response_format`, streaming), `/apply-template`, `/tokenize`, `/detokenize`, `/props` (`POST` with `--props`), `/models`, `/health`, `/metrics` (`--metrics`), `/slots` (`--no-slots`), `/slots/:id` (`save`, `restore`, `erase` with `--slot-save-path`), `/lora-adapters` (LoRA and aLoRA adapters, a request's own `lora`), `/v1/stream` and `/v1/streams/lookup` (a stream kept for its `X-Conversation-Id`, replayed, followed, stopped); 4 slots decoded together, the start of a prompt copied from a busy slot (prompt sharing), the prompt cache of each slot, the one in RAM (`--cache-ram`, [ADR 0016](decisions/0016-prompt-cache-states-in-ggml-buffers.md)) and the one on disk, in llama-server's files (`--cache-disk`, [ADR 0018](decisions/0018-disk-prompt-cache-uses-llama-server-files.md)); token probabilities (`n_probs`, `post_sampling_probs`, a chat's `logprobs`); the Anthropic Messages API (`/v1/messages`, `/v1/messages/count_tokens`); the OpenAI Responses API (`/v1/responses`, `/v1/responses/input_tokens`) and `/v1/chat/completions/input_tokens`; OpenAI's transcriptions (`/v1/audio/transcriptions` and `/audio/transcriptions`, a `multipart/form-data` body, streamed or not); text to speech with Kokoro's, Soprano's, LFM3-Audio's, Qwen3-TTS's, tiny-voca's, Chatterbox Turbo's, Pocket TTS's, Phonon's and Reverb-TTS's mmproj (`/tts`, OpenAI's `/v1/audio/speech` and `/audio/speech`: WAV, float or 16-bit PCM, streamed or not, a form's fields, the voices in `/props`; the speech generated whole once the request has its slot, [ADR 0036](decisions/0036-server-speaks-a-tts-request-whole.md)); the reasoning budget (`--reasoning-budget`, `thinking_budget_tokens`, `/v1/chat/completions/control`); speculative decoding from n-grams (`--spec-type ngram-simple`, `ngram-map-k`, `ngram-map-k4v`, `ngram-mod`, `ngram-cache`) and with a draft model (`-md`, `--spec-type draft-simple`, [ADR 0020](decisions/0020-draft-model-in-a-worker-thread.md)); images and audio with `--mmproj`; sleeping after `--sleep-idle-seconds` idle, the model freed and loaded again by the next request that needs it ([ADR 0027](decisions/0027-server-sleep-frees-and-reloads.md)); `/models/sse` of a server with one model (its status changes, the loading's progress and the memory it takes, the last one sent first to a new client); the API keys (`--api-key`, `--api-key-file`), `-sps`, `--no-cache-prompt`, `--tags`, `-cms`, `--kv-unified-per-slot`, `--cache-reuse`, a request's `id_slot`, `-to`, `--threads-http`, `--api-prefix`; the template kwargs of the command line (`--chat-template-kwargs`, `--reasoning`, `--reasoning-effort`, `--reasoning-preserve`) under the request's, `--skip-chat-parsing`; CORS as llama-server's (`--cors-origins`, `--cors-methods`, `--cors-headers`, `--cors-credentials`: the allowed origin echoed, preflights, cross-origin requests refused), and the 403 of the features it does not have (`/cors-proxy`, `/tools`) as llama-server's when they are off |
| `tools/cli` | `llama-cli` | the chat over a server it starts, with reasoning shown apart, `/regen`, `/clear`, `/read`, `/glob`, `/image`, `/audio` (and `--image`, `--audio`) |
| `tools/mtmd_cli` | `llama-mtmd-cli` | a prompt and its images and audio (`--mmproj`, `--image`, `--audio`, `--chat-template`), one turn |
| `tools/batched_bench` | `llama-batched-bench` | prompts of `-npp` tokens and `-ntg` generated, for `-npl` sequences at once (`-pps`, `-tgs`, `-kvu`), a table or JSON lines |
| `tools/results` | `llama-results` | the logits of every token of a prompt to a GGUF file (`-o`), or compared with one by their NMSE (`--check`) |
| `tools/cvector_generator` | `llama-cvector-generator` | a control vector from pairs of positive and negative prompts, by PCA or their mean (`--method`), the layers' outputs read by the scheduler's eval callback |
| `tools/export_lora` | `llama-export-lora` | a model with LoRA adapters merged into its weights (`--lora`, `--lora-scaled`), written in F16 |
| `tools/gguf_split` | `llama-gguf-split` | a GGUF file split by tensors or by size, or its splits merged back (`--merge`, `--delete-splits`), `--dry-run` |
| `tools/llama_bench` | `llama-bench` | prompt and generation speed for every combination of the parameters, at a depth (`-d`); markdown, CSV, JSON, JSON lines or SQL; what the port cannot run yet (other KV cache types, several devices) is refused ([ADR 0007](decisions/0007-llama-bench-refuses-what-the-port-cannot-run.md)) |
| `tools/quantize` | `llama-quantize` | a model to another file type (Q4_K_M, IQ4_XS, F16, ...), with an importance matrix (GGUF or `.dat`), `--pure`, `--tensor-type`, `--prune-layers`, `--override-kv`, `--dry-run`; not the search for a target size (`--target-bpw`, `--target-size`) |
| `tools/imatrix` | `llama-imatrix` | the importance matrix of a model over a text, GGUF (with each tensor's statistics) or `.dat`, saved every `-ofreq` chunks and copied every `--save-frequency`; merged with earlier files (`--in-file`); `--show-statistics`; not the NextN layers (`--nextn` on a model that has them, `--model-draft`); T5 takes one sequence per batch (`-b` at most `-c`) ([ADR 0008](decisions/0008-imatrix-collector-in-goose.md)) |
| `tools/rpc_server` | `ggml-rpc-server` | this host's devices served to the RPC backend of a llama.cpp elsewhere (ggml's server, unchanged), `-d`, `-t`, `-H`, `-p`, the local cache (`-c`); the port's own programs have no RPC client yet |
| `tools/fit_params` | `llama-fit-params` | the `-c`, `-ngl` and `-ot` that `--fit` picks on the free memory now, as arguments; with `-fitp on`, the memory of the model, the context and the compute buffers on each device and the host; `-lv 4` logs each step |
| `tools/tts` | `llama-tts` | text to speech into a WAV file, with LFM3-Audio, Kokoro, Soprano, Qwen3-TTS, tiny-voca, Chatterbox (Turbo and Multilingual V3), Pocket TTS, Phonon or Reverb-TTS and its mmproj: the text through the model's `tts` template (with its dictionaries for `tts_dict`), a voice (`--tts-voice`) and a language (`--tts-lang`), `-n` frames at most, a speaker file for Qwen3-TTS, Chatterbox (Turbo and Multilingual V3) and Reverb-TTS (`--tts-speaker-file`); not the other speech models ([ADR 0011](decisions/0011-tts-loads-only-the-generator.md)) |
| `tools/diffusion_cli` | `llama-diffusion-cli` | text from a diffusion model (dream, llada, llada-moe, rnd1): the prompt and mask tokens decoded together, their places filled step by step by confidence, entropy, margin, at random or as the timesteps say (`--diffusion-eps`), or block by block (`--diffusion-block-length`); `--diffusion-visual` ([ADR 0028](decisions/0028-diffusion-models-without-memory.md)) |
| `tools/tokenize` | `llama-tokenize` | a prompt's tokens and their pieces, or their ids (`--ids`), from `-p`, `-f` or `--stdin`; the vocabulary alone is loaded |

## Quick start

It needs the Goose compiler, v2026.4 (not the `goose` AI agent that may be
on PATH), and MinGW-w64 gcc.

```bash
scripts/build.sh tools/server.goose        # GOOSE=path/to/goose.exe to pick the compiler
tools/server -m model.gguf --port 8080

curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Hello"}]}'
```

The first build compiles ggml (about 1.5 minutes) and caches it. More in
[Building](#building).

In place of `-m model.gguf`, the programs that take llama.cpp's common
flags (all but `simple` and `simple_chat`) download a model from Hugging
Face as llama.cpp does: `-hf <user>/<model>[:quant]` picks the repository's
file for the quant (Q4_K_M, else Q8_0, else the first, when none is given),
with its split parts and, for `mtmd_cli`, its mmproj (unless
`--no-mmproj`); `-hff` names the file, `-hft` (or `HF_TOKEN`) the token, and
`--offline` takes it from the cache only. The cache is huggingface_hub's,
shared with llama.cpp (`LLAMA_CACHE`, `HF_HUB_CACHE`, `HF_HOME` move it).
The requests go through libcurl, loaded when the first one is made: the
Windows release has it beside the programs, and on Linux it is the
system's `libcurl.so.4`.

## Numbers

Measured on 2026-11-13 on a Ryzen 7 5700U (8 cores, 16 threads) with
Windows 11, MinGW-w64 gcc 15.2 and Goose v2026.4. llama.cpp is a CPU-only
`Release` build with the same gcc.

**Build time**, with ggml already compiled and cached. Each Goose program
is one C file, compiled by one gcc process at `-O1`:

| Program | Lines of C | Build |
|---|---:|---:|
| `tools/server` | 646k | 73 s |
| `tools/completion` | 272k | 36 s |
| `tools/perplexity` | 128k | 19 s |
| `tools/simple` | 128k | 19 s |
| `tools/cli` | 18k | 4 s |
| `scripts/test.sh` (build and run every test) | | 109 s |

Goose writes the server's C in about 5 s; gcc takes the rest (a little over
twice as long at `-O3`, for no gain in speed: see [Building](#building)).
llama.cpp
spent about 1,600 CPU-seconds on the same tools without ggml (`common/`,
`src/`, the server, cpp-httplib, mtmd), spread over 16 cores, in its
`.ninja_log` of 2026-11-05. So the Goose build costs about ten times less
CPU. The comparison flatters Goose: the C++ side has the architectures,
argument parsing and multimodal that are not ported yet.

**Binary size**, without symbols:

| Program | llama.goose | llama.cpp |
|---|---:|---:|
| server | 6.0 MB | 17.6 MB |
| completion | 3.9 MB | 10.1 MB |
| perplexity | 3.0 MB | 10.1 MB |
| simple | 3.0 MB | 6.0 MB |

Here too part of the difference is what is not ported yet.

**Speed**, Qwen3 0.6B Q4_K_M, 8 threads, 200 tokens per request:

| | llama.goose | llama.cpp |
|---|---:|---:|
| server, one request | 66 tokens/s | 67 tokens/s |
| server, four requests at once, in all | 130 tokens/s | 138 tokens/s |
| completion | 67 tokens/s | 67 tokens/s |

The two programs were run in turns in one session, and each figure is the
median of five or six runs. Read the columns against each other, not as
what the machine can do: single runs vary by about 5%, and the machine's
state moves both programs by 10% from one session to another (earlier the
same day the server gave 73 tokens/s for one request, and llama-server
77). A model this small is where the code around ggml shows; with MiniCPM5
2B, at some 100 ms per token, no difference was measured.

**Memory** is ggml's on both sides: the weights and the KV cache.

## How it is checked

- **Text.** `tools/simple` against `llama-simple` on three prompts for each
  architecture, greedy; `tools/completion` against `llama-completion` with
  seeds, samplers, grammars and conversations, and its session files byte
  for byte (`scripts/compare-prompt-cache.sh`); `tools/perplexity`,
  `tools/batched` and `tools/parallel` against theirs.
- **The server.** `scripts/compare-server.py` sends 31 requests to it and
  to `llama-server`, both with their 4 slots, and compares the responses:
  completions with and without streaming, stop strings, grammars, JSON
  schemas, chat with tool calls, errors; `scripts/compare-server.sh` adds
  ten chats through the prompt cache, the same on 67 of the 68 models of
  the regression list. `scripts/compare-slots.py` saves,
  erases and restores a slot on both and compares the files byte for byte.
  `scripts/compare-spec.sh` compares their speculative decoding, down to
  the number of tokens drafted and accepted.
- **llama.cpp's tests.** `tests/` runs the cases of llama.cpp's own tests
  (tokenizers, grammars, JSON schemas, Jinja, chat templates, tool call
  parsers) and compares with what llama.cpp answered, kept in
  `tests/data/` and regenerated from a llama.cpp build by `scripts/gen-*`.

One thing to know when comparing: once a context holds more than 256
tokens, ggml splits the attention of a single token over the threads, and
the last bits of the logits depend on how many there are, in llama.cpp
too. The same text then needs the same `-t`.

The notes on each part are in [docs/verification.md](docs/verification.md).

## Architectures

Each one writes, with greedy sampling, byte for byte the text llama.cpp's
`llama-simple` writes on three prompts (`The capital of France is`,
`def fibonacci(n):`, `Once upon a time, in a small village`), 60 to 150
tokens each. The models are the smallest GGUFs found on Hugging Face; none
over 4 GB in Q4.

<details>
<summary>The 70 architectures and the model each was checked with</summary>

| Architecture | Model checked | Notes |
|---|---|---|
| afmoe | Trinity-Nano-Preview Q4_K_M | gated attention, sliding windows, experts with a selection bias |
| arcee | AFM-4.5B Q4_K_M | YaRN, ReLU² |
| arwkv7 | ARWKV-R1-1B5 Q4_K_M | rwkv7's time mix, qwen's feed-forward |
| bitnet | bitnet_b1_58-large Q4_K_M | |
| bloom | bloomz-560m Q8_0 | ALiBi |
| chatglm | glm-edge-1.5b-chat, glm-edge-4b-chat Q4_K_M | |
| cohere2 | tiny-aya-global Q4_K_M | sliding windows; attention and feed-forward side by side |
| cohere_asr_v2 | cohere-transcribe-2.0-nano Q8_0 | Cohere Transcribe 2's decoder: a cross attention over mtmd's audio (`llama_encode` of embeddings); also its audio through `tools/mtmd_cli` and the server |
| deepseek2 | Youtu-VL-4B-Instruct Q4_K_M (text) | multi-head latent attention (MLA, absorbed), here dense in every layer; also through `tools/mtmd_cli` and the server |
| deepseek2-ocr | DeepSeek-OCR Q8_0 (text) | deepseek2's experts without MLA, NEOX over the whole head |
| ernie4_5 | ERNIE-4.5-0.3B-PT Q4_K_M | |
| exaone | EXAONE-3.5-2.4B-Instruct Q4_K_M | |
| exaone4 | EXAONE-4.0-1.2B Q4_K_M | |
| falcon-h1 | Falcon-H1-0.5B-Instruct Q4_K_M | attention and mamba2 side by side |
| gemma | gemma-1.1-2b-it Q4_K_M | |
| gemma2 | gemma-2-2b-it Q4_K_M | attention soft-capping |
| gemma3 | gemma-3-270m-it Q8_0 | |
| gemma3n | gemma-3n-E2B-it Q4_K_M | AltUp, Laurel, per-layer inputs, shared KV |
| gemma4 | gemma-4-E2B-it Q4_K_M | head sizes per layer kind, shared KV |
| glm4 | GLM-OCR Q8_0 (text) | M-RoPE; the NextN layer is not run |
| gpt2 | gpt2 Q8_0 | |
| gptneox | pythia-410m Q8_0 | |
| granite | granite-3.1-2b-instruct Q4_K_M | |
| granitehybrid | granite-4.0-h-350m Q4_K_M | mamba2 and attention |
| granitemoe | granite-3.1-1b-a400m-instruct Q4_K_M | experts |
| hrm_text | DFM-Mimir-v1.5 Q4_K_M | a low and a high stack run in cycles, each pass with its own cache |
| hunyuan-dense | Hunyuan-0.5B-Instruct Q4_K_M | |
| hunyuan_vl | HunyuanOCR Q8_0 (text, through `tools/mtmd_cli`) | hunyuan-dense's graph, M-RoPE with rope sections (XD-RoPE) |
| internlm2 | internlm2_5-1_8b-chat Q4_K_M | |
| jais | jais-family-590m-chat Q8_0 | ALiBi |
| jamba | AI21-Jamba-Reasoning-3B Q4_K_M | mamba and attention |
| k2-horizon | K2-Horizon-1B, K2-Horizon-4B Q4_K_M | RMS norms over groups |
| lfm2 | LFM2.5-230M Q8_0/Q4_K_M, LFM2.5-1.2B-Thinking Q4_0 | |
| lfm3 | LFM3-1.7B, LFM3-Omni-2B, LFM3-Audio-2B (text) | |
| limite | limite-1b-violetto Q4_K_M | value embeddings, exclusive self attention, dense connections across layers |
| llama | MiniCPM5 2B, Mellum-4b Q4_K_M | |
| maincoder | Maincoder-1B Q4_K_M | |
| mamba | mamba-130m F16 | |
| mamba2 | mamba2-130m Q8_0 | |
| minicpm | MiniCPM-2B-sft Q4_K_M | granite's graph |
| minicpm3 | MiniCPM3-4B Q4_K_M | low rank Q and KV |
| mistral3 | Ministral-3-3B-Instruct-2512 Q4_K_M | YaRN, attention temperature |
| mpt | replit-code-v1_5-3b Q4_0 | ALiBi |
| nanbeige | Nanbeige4.2-3B Q4_K_M | layers that run twice |
| nemotron | Nemotron-Mini-4B-Instruct Q4_K_M | |
| nemotron_h | Nemotron3-Nano-4B Q4_K_M | mamba2, attention and feed-forward layers |
| olmo | OLMo-1B-0724-hf Q4_K_M | |
| olmo2 | OLMo-2-0425-1B-Instruct Q4_K_M | |
| openelm | OpenELM-270M-Instruct Q8_0 | |
| pangu-embedded | openPangu-Embedded-1B-V1.1 Q4_K_M | |
| phi2 | phi-2 Q4_K_M | |
| phi3 | Phi-3.5-mini-instruct Q4_K_M | long and short rope factors |
| plamo2 | plamo-2-1b Q4_K_M | PLaMo2 tokenizer |
| plamo3 | plamo-3-translate-0.8b Q4_K_M | PLaMo3 tokenizer, sliding windows |
| plm | PLM-1.8B-Instruct Q4_K_M | low rank KV; V by head, where llama.cpp aborts with flash attention (docs/verification.md) |
| qwen | Qwen-1_8B-Chat Q4_K_M | |
| qwen2 | Qwen2.5-0.5B-Instruct Q4_K_M | |
| qwen2vl | Qwen2-VL-2B-Instruct Q4_K_M (text) | M-RoPE |
| qwen3 | Qwen3-0.6B Q4_K_M | |
| qwen35 | Agents-A1-4B Q4_K_M, Qwen3.5-4B Q4_0 | gated delta nets |
| qwen3vl | Qwen3-VL-2B-Instruct Q4_K_M (text) | IMROPE, deepstack |
| refact | Refact-1_6-base Q4_K_M | ALiBi |
| rwkv6 | RWKV-v6-World-v2.1-1.6B Q4_K_M | RWKV tokenizer |
| rwkv7 | rwkv7-g1h-1.5b Q4_K_M | |
| smallthinker | SmallThinker-4B-A0.6B-Instruct Q4_0 | experts |
| smollm3 | SmolLM3-3B Q4_K_M | |
| spark2_5 | Spark-X2.5-1.7B Q4_K_M | a gate per head, rope sizes per layer kind |
| stablelm | stablelm-2-zephyr-1_6b Q4_K_M | |
| starcoder | tiny_starcoder_py Q8_0 | |
| starcoder2 | starcoder2-3b Q4_K_M | |
| t5 | flan-t5-small F16 | encoder and decoder, UGM tokenizer |

</details>

<details>
<summary>Checked with test-llama-archs' tiny model alone</summary>

These have no model of 4 GB or less in Q4. Their tiny model (random
weights, every optional tensor) gives llama.cpp's logits, byte for byte
(`tests/arch_logits`, see docs/verification.md).

| Architecture | Notes |
|---|---|
| aion | qwen3 with sliding-window layers flagged one by one, roped with a base of their own and no YaRN |
| apertus | Q/K norms before the rope, an up projection through xIELU (its parameters per layer), the head shorter than the vocabulary padded with -FLT_MAX |
| arctic | a dense feed-forward and, beside it, experts on the layer's input |
| baichuan | llama's layers; rope only on the 7B, ALiBi on the 13B |
| bailingmoe | llama's layers, experts and shared experts in every layer |
| bailingmoe2 | dots1's graph with a fused QKV |
| bailingmoe3 | MLA attention with a gate per head, kimi delta attention, experts chosen within groups and a shared expert with SwiGLU limits; Ling-3.0-tiny (MXFP4_MOE, larger than 4 GB) gives llama-completion's text too |
| beam | gated attention, temperature-scaled queries on full layers, depth-scaled residuals, experts |
| clover_moe | qwen3next's gated attention, gated delta nets, experts with an optional gated shared expert |
| codeshell | LayerNorms and biases, rope, GELU |
| cogvlm | the text's weights or the visual expert's, a plain rope, every token's logits |
| cohere2moe | cohere2's parallel layers, experts averaged with shared experts |
| command-r | cohere2's layers, every one roped; Q/K norms on the larger models |
| dbrx | LayerNorms, fused QKV clamped, experts |
| deci | llama's layers with biases; not the layers without attention or feed-forward |
| deepseek | llama's layers, experts and shared experts after the leading dense ones |
| deepseek32 | deepseek2's layers with a lightning indexer and top-k sparse attention (checked with a variant keeping 8 cells) |
| deepseek4 | mHC streams, MQA over a window plus compressed keys (CSA picked by DSA's indexer, HCA all) with sinks, grouped low-rank output, sqrt-softplus experts (checked with a variant keeping 8 blocks) |
| deepseek41 | deepseek4's attention with V4.1's cache (compressed rows shared across layers, candidate blocks then top k), Engram n-gram embeddings, single-pass mHC (checked with a variant keeping 8 rows in 2 blocks) |
| domynedge | sliding windows with heads of their own size, rope by a pattern, norms after the attention and the FFN |
| dots1 | qwen3's attention, experts with a selection bias and shared experts |
| dots3note | MLA with sliding-window layers of their own sizes, DSA's indexer in the full ones, a gate per head (checked with a variant keeping 8 cells) |
| dream | diffusion: qwen2's layers, each token seeing every other one, no cache; checked by `tools/diffusion_cli`'s text |
| ernie4_5-moe | experts every n-th layer after the dense ones, a shared expert |
| ergo | sliding windows by a pattern with NoPE full layers, norms after the attention and the FFN, residuals scaled per channel, ReLU² experts each normed with its own weight, a normed shared expert |
| exaone-moe | flint's graph without sinks, with rope factors |
| falcon | fused QKV; the feed-forward reads the attention's norm |
| flint | sliding windows, rope by pattern, attention sinks, experts and a shared expert |
| glm-dsa | deepseek32's sparse attention, an indexer in some layers and the others reusing its top k (checked with a variant keeping 8 cells) |
| glm4moe | optional Q/K norms, M-RoPE with sections, experts with a selection bias and shared experts |
| glm5-next | kimi delta attention and nope MLA layers inside mHC streams, a k-pool DSA indexer (pooled keys of 4 tokens, checked with a variant keeping 2 pools) |
| gpt-oss | sliding windows, attention sinks, experts with biases and OpenAI's SwiGLU |
| granite_swa | granite's graph with sliding windows, attention sinks, rope by pattern, experts |
| grok | attention without flash attention, scores softcapped; GELU experts beside a dense feed-forward |
| grovemoe | qwen3's attention, experts then chunk experts on their output |
| hunyuan-moe | hunyuan-dense's attention, experts and a shared expert |
| hy_v3 | qwen3's attention, a sigmoid router with a selection bias, experts with gate and up merged or apart, a shared expert |
| hy_v4 | hyper-connections, MLA with sinks and an output gate, DSA's indexer in some layers (checked with a variant keeping 8 cells) |
| hy_v4_flash | hy_v4's hyper-connections around gated MLA with sinks, DSA layers picking the cells of pooled keys and sliding-window layers, sandwich norms, latent experts, M-RoPE, Engram n-gram embeddings |
| inkling2 | relative attention bias, convolved K and V, residual mixes over blocks, SiTU experts |
| jais2 | LayerNorms and biases, rope, squared ReLU; wo and ffn_down accumulate in BF16 |
| kimi-k3 | kimi delta attention and MLA without rope, SiTU feed-forwards, latent experts, residuals mixed over banked inputs |
| kimi-k31 | kimi-k3 with DSA's indexer in the MLA layers (checked with a variant keeping 8 cells) |
| kimi-linear | MLA attention without rope, kimi delta attention, experts and a shared expert |
| bienenelfe1 (was kolibri1) | sliding windows with rope, full layers without; experts chosen by a biased router, a shared expert |
| laguna | a softplus gate on the attention's output, sliding windows roped without YaRN, experts with a selection bias and a shared expert |
| lfm2moe | lfm2's layers, experts with a selection bias after the leading dense ones |
| llada | diffusion: llama's layers, its biases and rope factors loaded but not added; checked by `tools/diffusion_cli`'s text |
| llada-moe | diffusion: Q and K norms per head, experts whose weights are not normalized; checked by `tools/diffusion_cli`'s text |
| llama-embed | llama's layers without their head, attending to the batch alone (no cache read, the KV cache made all the same); checked by its hidden states, pooled and not, against `llama-embedding` (its tiny model written with test-llama-archs' skip of it lifted, see docs/verification.md) |
| llama4 | chunked attention with rope and full layers without, temperature-scaled queries, experts weighing their input |
| maion-coder | rope on the sliding-window layers alone, norms after the attention and the FFN, experts in a latent space routed on the full one |
| maple | sliding windows, Q/K norms, experts with a clamped SwiGLU |
| mellum | qwen3's attention, sliding windows roped without YaRN, experts alone |
| metis16 | streams over passes of shared layers (attention with a per-pass LoRA, or mamba2), a depth memory written and read across layers and passes, latent experts routed with its features, a continuation head |
| mimo2 | sliding windows, a sink per head, the attention's output scaled, experts with a selection bias |
| minimax-01 | attention and lightning attention layers, scaled normed residuals, experts |
| minicpm5_moe | a sigmoid gate on the attention before its projection, leading dense layers, experts with a selection bias and shared experts |
| minimax-m2 | olmoe's graph, experts with a selection bias |
| minimax-m3 | minimax-m2's attention with per-head QK norms and a partial rope, swigluoai experts, MiniMax Sparse Attention over blocks of positions (checked with a variant keeping 4 blocks) |
| mistral-large4 | MLA with rope on a pattern, shared caches and scalable softmaxes, DSA's indexer in some layers (checked with a variant keeping 8 cells) |
| mistral4 | deepseek2's graph; the experts' down input rescaled (amax) |
| moshi | llama's layers, every one attending to the same window through one cache; -inf logits for the input-only tokens |
| muse-glimmer | sliding windows, a sigmoid gate on the attention, post norms, scaled and softcapped logits |
| muse-spark | muse-glimmer's attention, weighted residuals, experts in a latent space |
| nemotron_h_moe | nemotron_h's trunk; its experts and MTP head not yet |
| olmoe | experts; Q and K normed over all heads |
| orion | llama's layers with biased LayerNorms |
| paddleocr | ernie4_5's layers with an output bias, M-RoPE |
| phimoe | phi3's layers with biased norms, experts |
| plamo | attention and feed-forward side by side on one norm |
| pockettts | LayerNorms with biases, rope, a GELU FFN; the embeddings' table as its head; Pocket TTS's and Phonon's speech in `tools/tts` and the server |
| qwen2moe | experts, a shared expert with a sigmoid gate |
| qwen35moe | qwen35's layers, experts (gate and up merged) and a gated shared expert |
| qwen3moe | experts |
| qwen3next | qwen35's gated delta nets with beta and alpha fused, a gated attention with NEOX rope, experts |
| qwen3tts | qwen3vl's text model; a head smaller than the vocabulary padded in front with -inf (checked with Qwen3-TTS 1.7B through `tools/tts`) |
| qwen3vlmoe | qwen3vl's graph with experts |
| qwen4exp | low-rank gated hyper-connections, PLE n-gram hash embeddings, gated delta nets, qwen35's gated attention over QSA's blocks (checked with a variant keeping 2 blocks) |
| raon1 | Raon delta attention (write and erase gates apart) and NoPE MLA over a K-only cache inside mHC streams mixed through Helmert coordinates, SiTU feed-forwards and experts |
| ricursive | the embeddings mixed into the values, a gated attention, post norms, a clamped SwiGLU |
| rnd1 | diffusion: qwen3moe's layers; checked by `tools/diffusion_cli`'s text |
| seed_oss | llama's layers |
| talkie | norms without weights, the embeddings added to every layer, scaled logits |
| xing4_0 | MLA and experts inside manifold-constrained hyper-connections (DeepSeek V4's) |
| xverse | llama's layers |
| zaya1 | convolved Q and K with recurrent states beside the cache, a router MLP choosing one expert or none |
| zonos3 | gated delta nets and gated attention, latent experts, each input routed over every earlier output |

</details>

<details>
<summary>Not ported yet, and why</summary>

- The ones without a model of 4 GB or less in Q4: bailingmoe3 (Moon-Beam-8B-A1B,
  4.9 GB), apertus, mellum, the 7B and larger dense models (chameleon, ...)
  and the large mixtures of experts (deepseek32 and later, minimax, kimi,
  step35, laguna, ...). Their graphs reuse much of what is ported (experts,
  MLA, YaRN).
- graniteswitch: only a BF16
  preview, and its adapter router is not ported. qwen4exp: only a
  random-weight test file, on which llama.cpp asserts. gptj: llama.cpp has
  the name but no graph.
- Embedding and encoder-only models (bert family, t5encoder, llama-embed, the
  embedding gemmas) and audio decoders: they need `llama-embedding` or their own
  programs, not `llama-simple`.
- The experts of gemma4 and nemotron_h, limite with four taps, and the MTP
  layers some models carry; they abort with "not ported yet".

</details>

## Layout

```
UPSTREAM            the llama.cpp commit this port follows
LICENSE             MIT
licenses/           llama.cpp's and its ggml's license (MIT), which the port keeps
ggml/               ggml, copied unchanged from llama.cpp, and the .goose and
                    .build files of its two Goose packages, nothing else
                    (scripts/check-ggml.sh):
  ggml.goose          bindings (extern fn), and gguf.goose
  ggml.build          the base's C, built as CMake builds it (not native)
  cpu/                package ggml_cpu: the CPU backend, built -march=native,
                      and the registry of backends, with Vulkan when built in
llama/              libllama in Goose (package `llama`), and the port's C:
  shim.c, load.c      the C behind backend.goose: one-call wrappers, the OS's
                      side of loading (mapping, mlock, reads), scheduling
  weights.goose       the weights placed in llama.cpp's buffer types and read
  tensor_info.goose   the op that reads each weight (LLM_TENSOR_INFOS), which
                      picks its buffer type
  ggml_shim/          package ggml_shim: the calls Goose cannot make directly
                      to ggml (structs by value, fields through a pointer)
  platform/           package platform: what the port needs of the platform's C
                      (files read and written in pieces)
  ggml_build/         what building ggml takes beyond its sources: the
                      generated ggml-version.h, the Vulkan backend's wrappers
                      and loader, and its shaders in gen/ (scripts/fetch-vulkan.sh)
  unicode.goose       the hand-written pre-tokenizer splitters, NFD/NFC
                      (unicode_data.* generated)
  vocab_regex.goose   the pre-tokenizers' regex engine (Pike VM) and its sets
                      and expressions, which vocab_pre.goose builds
  ecma_regex.goose    a backtracking matcher with std::regex's rules (the
                      tensor patterns of -ot and quantize)
  vocab.goose         vocabularies and tokenizers (vocab_pre.goose generated)
  model.goose         hyperparameters and weights
  context.goose       KV cache, graphs, decode
  sampler.goose       the sampler chain
  grammar.goose       GBNF grammars
  chat.goose          the built-in chat templates
common/             llama.cpp's common/ (package `common`): the Jinja engine, chat
                    templates and their parsers, PEG, JSON schemas, JSON documents, the console,
                    the Hugging Face downloads
tools/              the programs, and the packages they share (net/, proc/, stash/)
scripts/            build, test, compare with llama.cpp, weekly sync, generators
tests/              Goose programs that exit non-zero on failure; data/ has llama.cpp's answers
docs/               the notes on each check, and the study written before the port
```

Every Goose file ported from llama.cpp starts with a line naming its
sources, which is how the sync script knows what to convert again:

```goose
// port-of: src/llama-vocab.cpp src/unicode.cpp
```

## Building

Goose's own compiler, v2026.4 (not the `goose` AI agent that may be on
PATH), and MinGW gcc. `goose build` with MSVC does not find the C headers
yet. The server's HTTP packages, goose-http and Plod, are fetched by the
compiler at the versions `tools/server.goose` names, the first time it is
built.

```
scripts/build.sh tests/ggml_smoke.goose     # GOOSE=path/to/goose.exe to pick the compiler
scripts/test.sh                             # typecheck tools/, build and run everything in tests/
scripts/test.sh --quick                     # only what changed since it last passed
```

`scripts/build.sh` runs goose build's own commands (from `--dry-run`), with
the program's C at `-O1 -march=native` (`OPT=3` for another level,
`MARCH=x86-64-v3` for another instruction set). ggml gets `-O3` from its
sidecar.

A program whose C, objects and libraries are the same as at its last build
is not compiled again. `scripts/test.sh --quick` skips each typecheck and
test whose program, imported packages, compiler and data have not changed
since it last passed ([ADR 0030](decisions/0030-tests-skip-what-has-not-changed.md));
a commit still takes a full run.
Most tests run through TinyCC (`goose test.goose`), with no gcc; the six
that cannot are built ([ADR 0031](decisions/0031-tests-run-through-tinycc.md)).

`.github/workflows/release.yml` builds the tools for Windows x64 at
`x86-64-v3` (AVX2), ggml's CPU backend too, with the MinGW DLLs they need,
and publishes the zip as the release of each tag `v*`. It compiles only the package objects that are
missing, so the program's C is compiled once, not twice as a `goose build`
followed by the optimized compile would. v2026.4 names a package's objects
by a hash, and only a whole `goose build` writes the response files that
list them for the link, so `scripts/build.sh` writes those itself.

`scripts/fetch-vulkan.sh` downloads the last run of
`.github/workflows/vulkan.yml` (a manual run, which builds llama.cpp with
Vulkan at `UPSTREAM`): the shaders compiled to SPIR-V and the Vulkan
headers, into `llama/ggml_build/gen`. With them there, the build compiles ggml's
Vulkan backend into the programs; no Vulkan SDK is needed, and the programs
load the Vulkan loader when they start, so they run where there is none
(with no Vulkan device). `scripts/fetch-vulkan.sh --remove` goes back to the
CPU alone.

ggml's C is compiled once (about 1.5 minutes) and cached under `~/.goose`.
After that each program takes a few seconds to a minute ([Numbers](#numbers)):
well under a second to a few seconds for Goose to write its C, the
rest gcc on that one file.

Goose keeps arrays of up to 256 elements in static data and builds larger
ones element by element when the program starts. gcc took 30 s to optimize
that function for the Unicode tables, so they are one binary file the
program embeds (`embed_file`).

<details>
<summary>Why <code>-O1</code> (measured on 2026-11-05)</summary>

**`-O1` is the default.** Goose code compiled at `-O1` runs as fast as at
`-O3`: the heavy work is in ggml, which stays at `-O3`. At `-O0` the Goose
code that runs per token (parsing, sampling, grammars) slows generation by
a third.

| | `-O3` | `-O1` | `-O0` |
|---|---:|---:|---:|
| server, LFM3 1.7B Q4_K_M, chat, 300 tokens: prompt | 114 t/s | 115 t/s | 114 t/s |
| server, same: generation | 22.5 t/s | 22.5 t/s | 15.0 t/s |
| completion, LFM2.5 230M Q8_0, 300 tokens | 67.3 t/s | 67.7 t/s | |
| perplexity, gemma-3 270M, 4 chunks of 512 | 4.6 s | 4.6 s | |

The output is the same at every level (same text, same perplexity).

</details>

## Weekly sync with upstream

```
scripts/sync-upstream.sh            # report only: sync-report.md
scripts/sync-upstream.sh --apply    # copy ggml, regenerate ggml-version.h, move UPSTREAM
scripts/test.sh
```

The script fetches the fork's `master` into `../llama.cpp` (only a `git
fetch`: no branch or file there changes) and sorts every file changed since
`UPSTREAM` into:

- **ported files to convert again**, each with the files here that port it
  (their `// port-of:` lines),
- **not ported**, each with why ([not-ported.txt](not-ported.txt)),
- **new**, a source of `src/`, `common/`, `tools/` or `include/` in neither,
  to name on a `port-of:` line or in `not-ported.txt`,
- **ggml**, copied unchanged by `--apply`, which also warns when ggml starts
  building a source that `ggml/ggml.build` does not list,
- **ignored**: docs, CI, other backends, scripts.

`git -C ../llama.cpp diff <old> <new> -- <path>` shows what changed in one
file, and the report prints that command with both commits filled in.
`scripts/check-port-of.sh`, which `scripts/test.sh` runs, fails when a
source at the commit in `UPSTREAM` is in neither or in both, so that the
report's sorting stays true; [AGENTS.md](AGENTS.md) says how.

## Background

[docs/feasibility-study.md](docs/feasibility-study.md) is the study written
before the port: where llama.cpp's build time goes, what Goose could and
could not change, and the plan that was followed.

## License

MIT ([LICENSE](LICENSE)). The port is a translation of llama.cpp and builds
its ggml: their MIT license, The ggml authors', is in
[licenses/LICENSE-llama.cpp](licenses/LICENSE-llama.cpp).
