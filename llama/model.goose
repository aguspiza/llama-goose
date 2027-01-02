// A model: its hyperparameters and its weights, loaded from a GGUF file.
// So far: afmoe, arcee, bitnet, bloom, chatglm, cohere2, ernie4_5, falcon-h1, gemma3n, gemma4, exaone, exaone4, gemma, gemma2, gemma3, glm4, gpt2,
// gptneox, granite, granitehybrid, granitemoe, hrm_text, hunyuan-dense, jamba, internlm2, jais, k2-horizon, limite, llama, mistral3,
// maincoder, mamba, mamba2, minicpm, minicpm3, nemotron_h, mpt, nanbeige, nemotron, olmo, olmo2, openelm, pangu-embedded, phi2, qwen, refact,
// phi3, plamo2, plamo3, qwen2vl, qwen3vl, rwkv6, rwkv7, smallthinker, spark2_5, t5, smollm3, stablelm, starcoder, starcoder2, lfm2 (attention and short convolutions), lfm3, qwen2, qwen3 and qwen35
// (attention and gated delta nets).
// port-of: src/llama-model.cpp src/llama-hparams.cpp src/llama-hparams.h src/llama-model-loader.cpp src/models/lfm3.cpp src/models/qwen2.cpp src/models/qwen3.cpp src/models/aion.cpp src/models/apertus.cpp src/models/ergo.cpp src/models/minicpm5-moe.cpp src/models/raon1-mini.cpp src/models/hy-v4-flash.cpp src/models/qwen35.cpp src/models/gemma2.cpp
// port-of: src/models/phi2.cpp src/models/phi3.cpp src/models/stablelm.cpp src/models/smollm3.cpp src/models/granite.cpp
// port-of: src/models/internlm2.cpp src/models/exaone.cpp src/models/ernie4-5.cpp src/models/arcee.cpp src/models/olmo2.cpp
// port-of: src/models/exaone4.cpp src/models/hunyuan-dense.cpp src/models/hunyuan-vl.cpp
// port-of: src/models/gpt2.cpp src/models/starcoder.cpp src/models/gptneox.cpp src/models/starcoder2.cpp src/models/bloom.cpp src/models/openelm.cpp
// port-of: src/models/mistral3.cpp src/models/granite-moe.cpp src/models/smallthinker.cpp
// port-of: src/models/gemma.cpp src/models/olmo.cpp src/models/qwen.cpp src/models/refact.cpp src/models/mpt.cpp src/models/jais.cpp src/models/nemotron.cpp
// port-of: src/models/maincoder.cpp src/models/nanbeige.cpp src/models/bitnet.cpp src/models/chatglm.cpp
// port-of: src/models/mamba.cpp src/models/mamba2.cpp src/models/mamba-base.cpp
// port-of: src/models/falcon-h1.cpp src/models/granite-hybrid.cpp src/models/jamba.cpp src/models/plamo2.cpp
// port-of: src/models/rwkv6.cpp src/models/rwkv6-base.cpp src/models/rwkv7.cpp src/models/rwkv7-base.cpp src/models/minicpm3.cpp src/models/plm.cpp
// port-of: src/models/qwen2vl.cpp src/models/qwen3vl.cpp src/models/nemotron-h.cpp src/models/afmoe.cpp src/models/gemma3n.cpp src/models/gemma4.cpp src/models/t5.cpp src/models/cohere-asr-v2.cpp
// port-of: src/models/minicpm.cpp src/models/plamo3.cpp src/models/cohere2.cpp src/models/pangu-embed.cpp src/models/limite.cpp src/models/hrm-text.cpp src/models/spark2-5.cpp src/models/k2-horizon.cpp src/models/glm4.cpp
// port-of: src/models/qwen3moe.cpp src/models/qwen2moe.cpp src/models/olmoe.cpp src/models/phimoe.cpp
// port-of: src/models/xverse.cpp src/models/orion.cpp src/models/baichuan.cpp src/models/plamo.cpp src/models/seed-oss.cpp
// port-of: src/models/command-r.cpp src/models/talkie.cpp src/models/codeshell.cpp src/models/jais2.cpp src/models/falcon.cpp
// port-of: src/models/paddleocr.cpp src/models/lfm2moe.cpp src/models/ernie4-5-moe.cpp src/models/dbrx.cpp src/models/grok.cpp src/models/qwen3vlmoe.cpp src/models/deepseek.cpp src/models/dots1.cpp src/models/bailingmoe.cpp src/models/arctic.cpp src/models/hunyuan-moe.cpp src/models/cogvlm.cpp src/models/bienenelfe1.cpp src/models/grovemoe.cpp src/models/flint.cpp src/models/muse-glimmer.cpp src/models/exaone-moe.cpp src/models/maple.cpp src/models/qwen35moe.cpp src/models/bailingmoe2.cpp src/models/glm4-moe.cpp src/models/minimax-m2.cpp src/models/ricursive.cpp src/models/granite-swa.cpp src/models/openai-moe.cpp src/models/deci.cpp src/models/cohere2moe.cpp src/models/muse-spark.cpp src/models/beam.cpp src/models/llama4.cpp src/models/deepseek2.cpp src/models/deepseek2ocr.cpp src/models/mistral4.cpp src/models/qwen3next.cpp src/models/hy-v3.cpp src/models/domyn-edge.cpp src/models/maion-coder.cpp src/models/moshi.cpp src/models/pockettts.cpp src/models/laguna.cpp src/models/mellum.cpp src/models/mimo2.cpp src/models/qwen3tts.cpp src/models/zaya1.cpp src/models/zonos3.cpp src/models/clover-moe.cpp src/models/kimi-linear.cpp src/models/kimi-k3.cpp src/models/minimax-01.cpp src/models/deepseek32.cpp (its trunk: not the MTP head) src/models/glm-dsa.cpp (its trunk: not the MTP head) src/models/mistral-large4.cpp src/models/dots3note.cpp (its trunk: not the MTP head) src/models/hy-v4.cpp src/models/kimi-k31.cpp src/models/xing4-0.cpp (its trunk: not the MTP head) src/models/inkling2.cpp src/models/metis16.cpp src/models/minimax-m3.cpp src/models/glm5-next.cpp (its trunk: not the MTP head) src/models/qwen4exp.cpp (its trunk: not the MTP head) src/models/deepseek4.cpp (its trunk: not the MTP head) src/models/deepseek41.cpp src/models/bailingmoe3.cpp (its trunk: not the MTP head) src/models/nemotron-h-moe.cpp (its trunk: not the MTP head) src/models/dream.cpp src/models/llada.cpp src/models/llada-moe.cpp src/models/rnd1.cpp src/models/bert.cpp src/models/nomic-bert.cpp src/models/jina-bert-v2.cpp src/models/nomic-bert-moe.cpp src/models/jina-bert-v3.cpp src/models/neo-bert.cpp src/models/gemma-embedding.cpp src/models/gemma-embedding2.cpp (its text encoder: not its mmproj) src/models/arwkv7.cpp src/models/modern-bert.cpp (not a decision model's head; GEGLU alone) src/models/kokoro.cpp
// port-of: src/llama-arch.cpp (the architectures' names, their tensors' names)
import std;
import math;
import ffi;
import ggml from "../ggml";
import ggml.gguf;
import .vocab;
import .backend;
import .unicode;
import .ecma_regex;
namespace model;

let MAX_LAYERS = 512;

// enum llama_expert_gating_func_type
enum Gating { None, Softmax, Sigmoid, SoftmaxWeight, SqrtSoftplus }

// The gating of the GGUF's expert_gating_func value.
fn gating_of(v: u32) -> Gating {
    match v { 1 => Gating.Softmax, 2 => Gating.Sigmoid, 3 => Gating.SoftmaxWeight, 4 => Gating.SqrtSoftplus, _ => Gating.None }
}

// enum llama_swa_type
enum Swa { None, Standard, Chunked, Symmetric }

enum Arch {
    Unknown, Gemma3, Llama, Lfm2, Lfm3, Qwen2, Qwen3, Qwen35, Gemma2, Phi2, Phi3, Stablelm,
    Smollm3, Granite, Internlm2, Exaone, Ernie4_5, Arcee, Olmo2, Exaone4, HunyuanDense, Gpt2,
    Starcoder, Gptneox, Starcoder2, Bloom, Openelm, Mistral3, GraniteMoe, Smallthinker, Gemma,
    Olmo, Qwen, Refact, Mpt, Jais, Nemotron, Maincoder, Nanbeige, Bitnet, Chatglm, Mamba,
    Mamba2, FalconH1, GraniteHybrid, Jamba, Plamo2, Rwkv6, Rwkv7, Minicpm3, Qwen2vl, Qwen3vl,
    NemotronH, Afmoe, Gemma3n, Gemma4, T5, Minicpm, Plamo3, Cohere2, PanguEmbed, Limite,
    HrmText, Spark2_5, K2Horizon, Glm4, Qwen3moe, Qwen2moe, Olmoe, Phimoe, Xverse, Orion, Baichuan, Plamo, SeedOss, CommandR, Talkie, Codeshell, Jais2, Falcon, HunyuanVl, Paddleocr, Lfm2moe, Ernie4_5Moe, Dbrx, Grok, Qwen3vlmoe, Deepseek, Dots1, Bailingmoe, Arctic, HunyuanMoe, Cogvlm, Bienenelfe1, Grovemoe, Flint, MuseGlimmer, ExaoneMoe, Maple, Qwen35moe, Bailingmoe2, Glm4moe, MinimaxM2, Ricursive, GraniteSwa, GptOss, Deci, Cohere2moe, MuseSpark, Beam, Llama4, Deepseek2, Deepseek2Ocr, Mistral4, Qwen3next, HyV3, DomynEdge, MaionCoder, Moshi, Pockettts, NemotronHMoe, Laguna, Mellum, Mimo2, Qwen3tts, Zaya1, Zonos3, CloverMoe, Bailingmoe3, KimiLinear, KimiK3, Minimax01, Deepseek32, GlmDsa, MistralLarge4, Dots3note, HyV4, KimiK31, Xing4_0, Inkling2, Metis16, MinimaxM3, Glm5Next, Qwen4exp, Deepseek4, Deepseek41, Aion, Apertus, Ergo, Minicpm5Moe, Raon1, HyV4Flash,
    Dream, Llada, LladaMoe, Rnd1, Bert, NomicBert, JinaBertV2, NomicBertMoe, ModernBert, JinaBertV3, NeoBert, GemmaEmbedding, GemmaEmbedding2, Arwkv7, CohereAsrV2, Kokoro, Plm, LlamaEmbed, T5encoder, TinyVoca,
}

struct HParams {
    arch: Arch,
    pooling_type: i64 = -1,      // the model's pooling (llama_pooling_type), -1 unspecified
    causal_attn: bool = true,    // attention.causal: false for an encoder (bert)
    classifier_free_guidance: bool = false,  // a guided model (Chatterbox multilingual): its sequences paired
    cls_pool_mean: bool = false, // rank pooling over the mean of the tokens (classifier.pooling_type mean)
    cls_act: i32 = 0,            // act_cls, after the classifier's dense layer: 0 tanh, 1 GELU (erf), 2 SiLU
    n_cls_out: i64 = 1,          // a classifier's outputs: its labels', else one
    n_embd_out_key: u32 = 0,     // embedding_length_out: the embeddings' size when not n_embd (n_embd_out)
    n_ctx_train: u32,
    n_embd: u32,
    n_layer: u32,
    n_head: u32[..512],
    n_head_kv: u32[..512],
    n_ff: u32[..512],
    n_ff_exp: u32[..512],        // the experts' feed-forward size per layer (k2-horizon)
    is_swa: bool[..512],
    kv_source: i64[..512],       // the layer whose cache layer il reads (itself, or gemma3n's shared ones)
    n_layer_kv_from_start: i64 = -1,
    n_altup: i64 = 4,            // gemma3n's AltUp: the inputs,
    i_altup_act: i64 = 0,        // the active one,
    n_embd_altup: i64 = 256,     // the per-layer inputs' size
    is_recr: bool[..512],        // a recurrent layer (lfm2's short convolutions)
    n_shortconv_l_cache: u32,
    n_loops: u32 = 1,            // nanbeige: the layers run this many times,
    n_layer_phys: u32,           // n_layer / n_loops of them stored
    skip_loop_final_norm: bool,  // without the output norm between runs
    n_expert: u32,               // MoE: the experts,
    n_expert_used: u32,          // how many each token uses,
    n_expert_groups: u32 = 0,    // the experts' groups, and those a token's choice keeps (DeepSeek V3's)
    n_group_used: u32 = 0,
    n_ff_shexp: u32,             // the shared expert's size,
    expert_weights_scale: f32,   // a scale of the experts' weights
    expert_gating_func: Gating = Gating.None,  // and how the router's logits become them
    expert_weights_norm: bool,   // the weights divided by their sum
    n_expert_shared: u32,
    n_layer_dense_lead: u32,     // the first layers without experts
    n_moe_layer_step: u32,       // ernie4_5-moe: experts in every n-th layer
    f_attn_out_scale: f32,       // grok: the scores' multiplier before their softcap
    f_attn_value_scale: f32,     // mimo2: the attention's output scaled, 0 none
    n_router_hidden: u32,        // zaya1: the router's width,
    n_cca_qk: u32,               // and its convolved Q and K's
    n_ff_chexp: u32,             // grovemoe: the chunk experts' size,
    expert_group_scale: f32,     // their output's scale,
    n_group_experts: u32,        // and the experts per group
    rope_pattern: bool[..512],   // flint: the layers that rope
    swiglu_clamp_exp: f32[..512],    // maple: the experts' SwiGLU limit per layer, 0 none
    swiglu_clamp_shexp: f32[..512],  // bailingmoe3: the dense and shared FFNs' limit per layer, 0 none
    n_embd_head_kda: u32,        // bailingmoe3: kimi delta attention's head size,
    kda_gate_lower_bound: f32,   // and its gate's bound
    n_embd_head_la: u32,         // minimax-01: lightning attention's head size
    indexer_n_head: u32,         // DSA's lightning indexer: its heads, their size, the keys it keeps
    indexer_head_size: u32,
    indexer_top_k: u32,
    indexer_block_size: u32,    // minimax-m3's sparse attention: the blocks of positions it picks, the local ones it keeps
    indexer_local_blocks: u32,
    indexer_kpool: u32,          // glm5-next's indexer: the tokens a pooled key stands for, whether it also keeps
    indexer_kpool_select_tail: bool,     // the incomplete pool's, the widths of its cache's rows
    indexer_kpool_row: u32,
    indexer_kpool_by_order: bool,    // qwen4exp: pools of consecutive cells in order, not of positions
    compress_ratios: u32[..512],     // qwen4exp: the layers' QSA block size, 0 none
    hc_low_rank: u32,                // qwen4exp's hyper-connections: their gates' rank
    dsv4_o_group_count: u32,         // deepseek4: the output projection's groups and rank, the compressed
    dsv4_o_lora_rank: u32,           // layers' rope base, the hash-routed layers
    dsv4_compress_rope_base: f32,
    dsv4_hash_layer_count: u32,
    dsv41_kv_src: i32[..512],        // deepseek41: each compressed layer's kv and top-k source layers, -1 none;
    dsv41_topk_src: i32[..512],      // the candidate blocks' source layer (-1 none), its top blocks and block size;
    dsv41_cand_src: i32,             // the Engram pad token
    dsv41_cand_topk_blocks: u32,
    dsv41_cand_block_size: u32,
    engram_pad_id: u32,
    is_ple: bool[..512],             // qwen4exp's PLE n-gram embeddings: the layer that reads them,
    ple_ngram_size: u32,             // the n-grams, the heads per n-gram, the convolution's kernel,
    ple_heads_per_ngram: u32,
    ple_conv_kernel: u32,
    ple_eos_token_id: u32,
    ple_image_token_id: u32,
    ple_n_heads: i64,
    ple_mult: u64[..32],             // the hash's multipliers, each head's rows in the table
    ple_head_off: u64[..32],
    ple_head_vocab: u64[..32],
    n_lora_kv_swa: u32,          // dots3note: the sliding-window layers' MLA sizes
    hc_mult: u32,                // hy_v4's hyper-connections: the residual streams,
    hc_eps: f32,                 // the eps of their weights,
    hc_magnitude: f32,           // their output weights' scale
    hc_sinkhorn_iters: u32,      // xing4_0's manifold-constrained ones: the Sinkhorn iterations of their mix
    expert_weights_norm_eps: f32,    // inkling2: added to the experts' weights' sum, 0: the F16 clamp
    f_qk_clip: f32,              // inkling2: Q and K's l2 norm scale,
    n_relative: u32,             // the relative attention's size, its reach (the full layers'),
    n_relative_extent: u32,
    f_relative_clip: f32,        // its l2 norm scale,
    n_log_scale_floor: u32,      // the positions' log scale,
    f_log_scale_alpha: f32,
    n_vocab_padded: u32,         // the embeddings' rows, and the logits it returns
    n_vocab_unpadded: u32,
    n_sconv_channels: u32,       // its convolutions' channels in the recurrent state
    ssm_norm_eps: f32,           // mamba2's grouped norm eps (metis16's), 0: the model's RMS eps
    metis_n_pass: u32,           // metis16: the passes over the physical layers,
    metis_n_mem: u32,            // its depth memory's width, its routing features',
    metis_n_route: u32,
    metis_pass_lora_rank: u32,   // the attention's per-pass LoRA rank,
    metis_cont_limit: f32,       // the continuation logit's bound
    n_embd_head_k_mla_swa: u32,
    n_embd_head_v_mla_swa: u32,
    indexer_full: bool[..512],   // glm-dsa: the layers with an indexer of their own (is_indexer_full);
                                 // the others reuse the last one's top k
    n_expert_latent: u32,        // kimi-k3: the routed experts' width,
    attn_res_block_size: u32,    // the layers between banked residuals,
    situ_beta: f32,              // SiTU's betas
    situ_linear_beta: f32,
    swiglu_clamp: f32[..512],        // ricursive: the feed-forward's
    xielu_alpha_n: f32[..512],       // apertus: xIELU's parameters per layer
    xielu_alpha_p: f32[..512],
    xielu_beta: f32[..512],
    xielu_eps: f32[..512],
    n_vocab_out: u32 = 0,            // vocab_size_out: the head's rows, the rest of the vocabulary -FLT_MAX
    f_norm_rms_eps_latent: f32 = 0.0,  // raon1: the Q and KV latents' RMS norms
    rope_scaling_longrope: bool,     // rope.scaling.type longrope: long and short factors
    f_post_norm_eps: f32,            // muse-spark: the post norms' epsilon,
    moe_latent_size: u32,            // and the experts' latent size
    n_value_expert: u32,         // k2-horizon's MoVA: the value experts,
    n_value_expert_used: u32,    // and how many each token uses
    ssm_d_conv: u32,             // gated delta nets: the convolution's width,
    ssm_d_inner: u32,            // the values' size,
    ssm_d_state: u32,            // a head's size,
    ssm_dt_rank: u32,            // the value heads
    ssm_n_group: u32,            // and the key heads
    n_lora_q: u32,               // minicpm3: the ranks of its Q and KV LoRA
    n_lora_kv: u32,
    wkv_head_size: u32,          // rwkv: a head's size,
    token_shift_count: u32 = 2,  // the shifted inputs a layer keeps
    rescale_every_n_layers: u32, // rwkv6: halve the residual every n layers
    moe_every_n_layers: u32 = 0, // nomic-bert-moe: the experts in every n-th layer (the 1st, n+1st...)
    ssm_dt_b_c_rms: bool,        // mamba: dt, B and C RMS-normed (FalconMamba)
    rope_sections: i32[4],
    n_deepstack_layers: u32,     // qwen3vl: image features added to its first layers
    deepstack_map: i32[..512],   // granite vision: the feature each layer adds, -1 none
    n_embd_head_k: u32,
    n_embd_head_v: u32,
    n_rot: u32,
    n_embd_head_k_swa: u32,      // the sliding window layers' head and rope sizes
    n_embd_head_v_swa: u32,
    n_rot_swa: u32,
    n_embd_per_layer: u32,       // gemma4's per-layer inputs
    n_rel_attn_bkts: u32,        // t5: the relative position buckets,
    dec_start_token_id: i32 = -1, // the decoder's first token,
    dec_n_layer: u32,            // and its layers
    n_ctx_orig_yarn: u32,
    rope_type: i32,
    rope_freq_base_train: f32,
    rope_freq_scale_train: f32,
    rope_freq_base_train_swa: f32 = 10000.0,
    rope_freq_scale_train_swa: f32 = 1.0,
    yarn_ext_factor: f32 = -1.0,     // the file's: a context resolves its own (context::resolve_rope)
    yarn_attn_factor: f32 = 1.0,
    yarn_beta_fast: f32 = 32.0,
    yarn_beta_slow: f32 = 1.0,
    rope_attn_factor: f32 = 1.0,
    rope_scaling_alpha: f32,
    rope_scaling_yarn: bool,
    rope_scaling_none: bool,
    rope_yarn_log_mul: f32,
    n_swa: u32,
    swa_type: Swa = Swa.None,
    f_norm_rms_eps: f32,
    f_norm_eps: f32,             // LayerNorm's
    f_logit_scale: f32,          // granite: the logits divided by it,
    f_residual_scale: f32,       // each residual branch scaled by it,
    f_embedding_scale: f32,      // and the input embeddings
    n_no_rope_layer_step: u32,   // smollm3: every n-th layer without rope
    rope_finetuned: bool = true, // granite: false, no rope at all
    f_attention_scale: f32,
    attn_soft_cap: bool,
    f_attn_temp_scale: f32,      // mistral3: queries scaled by their position,
    n_attn_temp_floor_scale: u32, // in steps of this many
    f_attn_temp_offset: f32,     // added to the position,
    attn_temp_pow: bool,         // beam: (1 + (pos + offset) / length) ^ scale instead
    use_kq_norm: bool,           // llama4: Q and K RMS-normed (without weight) after the rope
    n_embd_head_k_mla: u32,      // deepseek2's MLA: the heads' sizes before the
    n_embd_head_v_mla: u32,      // absorption (0: not MLA)
    f_clamp_kqv: f32,            // olmo, mpt: Q, K and V clamped to ±this
    f_max_alibi_bias: f32,       // bloom: ALiBi instead of rope
    use_par_res: bool,           // gptneox: attention and feed-forward in parallel
    f_attn_logit_softcapping: f32 = 50.0,
    f_final_logit_softcapping: f32,
    f_xsa_eps: f32,                          // limite: exclusive self attention's,
    final_logit_sigmoid_capping: f32[3],     // the logits' scale * sigmoid((x + shift) / temperature),
    n_mudd_ff: u32,                          // and the dense connections across layers:
    n_mudd_taps: u32,                        // each layer mixes this many earlier inputs,
    mudd_tap_idx: i32[..512],                // [n_layer][n_mudd_taps], -1: none
    n_hrm_layers_per_stack: u32,             // hrm_text: a low and a high stack of this many layers,
    n_hrm_h_cycles: u32,                     // the high one run this many times,
    n_hrm_l_cycles: u32,                     // the low one this many times before each
    n_norm_groups: u32,                      // k2-horizon: RMS norms over this many slices
}

// A layer's head and rope sizes: the sliding window ones on such layers.
fn head_k(hp: HParams&, il: i64) -> i64 { if hp.is_swa[il] { hp.n_embd_head_k_swa } else { hp.n_embd_head_k } }
fn head_v(hp: HParams&, il: i64) -> i64 { if hp.is_swa[il] { hp.n_embd_head_v_swa } else { hp.n_embd_head_v } }
fn rot(hp: HParams&, il: i64) -> i64 { if hp.is_swa[il] { hp.n_rot_swa } else { hp.n_rot } }

// Multi-head latent attention: one compressed key per token, whose first
// n_lora_kv values are its value (llama_hparams::is_mla).
fn is_mla(hp: HParams&) -> bool { hp.n_embd_head_k_mla != 0 && hp.n_embd_head_v_mla != 0 }

// The architectures whose indexer keys llama.cpp always rotates by a
// Walsh-Hadamard matrix (lid_k_hdmd).
fn lid_k_hdmd(hp: HParams&) -> bool {
    let a = hp.arch;
    return a == Arch.Deepseek32 || a == Arch.GlmDsa || a == Arch.Dots3note || a == Arch.MistralLarge4 || a == Arch.Deepseek4;
}

// The architectures whose attention reads llama.cpp's DSA input (llm_graph_input_attn_k_dsa,
// its sliding-window pair or a hybrid's llm_graph_input_attn_k): their build_attn rotates nothing.
fn dsa_attention(hp: HParams&) -> bool {
    return match hp.arch {
        Deepseek32, GlmDsa, HyV4, Dots3note, HyV4Flash, MistralLarge4, Glm5Next, KimiK31 => true,
        _ => false
    };
}

// llama_hparams::n_embd_out: the size of the embeddings a context gives
// llama_model_n_embd_inp: qwen3vl takes its deepstack features beside each input embedding
fn n_embd_inp(hp: HParams&) -> i64 { hp.n_embd as i64 * (1 + hp.n_deepstack_layers as i64) }
fn n_embd_out(hp: HParams&) -> i64 { if hp.n_embd_out_key > 0 { hp.n_embd_out_key as i64 } else { hp.n_embd as i64 } }

fn n_embd_k_gqa(hp: HParams&, il: i64) -> i64 { head_k(hp, il) * hp.n_head_kv[il] }
fn n_embd_v_gqa(hp: HParams&, il: i64) -> i64 { head_v(hp, il) * hp.n_head_kv[il] }

// A layer's tensors; p == 0 for the ones its architecture or file lacks.
struct Layer {
    attn_norm: ggml::Tensor,
    attn_norm_b: ggml::Tensor,
    attn_sub_norm: ggml::Tensor,     // bitnet: norms before attn_output and ffn_down
    ffn_sub_norm: ggml::Tensor,
    wqkv: ggml::Tensor,
    wq: ggml::Tensor,
    wk: ggml::Tensor,
    wv: ggml::Tensor,
    bqkv: ggml::Tensor,
    bq: ggml::Tensor,
    bk: ggml::Tensor,
    bv: ggml::Tensor,
    wo: ggml::Tensor,
    bo: ggml::Tensor,
    rope_freqs: ggml::Tensor,
    rope_long: ggml::Tensor,         // phi3, granite: the factors past n_ctx_orig_yarn
    rope_short: ggml::Tensor,        // and up to it
    attn_post_norm: ggml::Tensor,
    attn_q_norm: ggml::Tensor,
    attn_k_norm: ggml::Tensor,
    ffn_norm: ggml::Tensor,
    ffn_norm_b: ggml::Tensor,
    ffn_gate: ggml::Tensor,
    ffn_up: ggml::Tensor,
    ffn_down: ggml::Tensor,
    ffn_gate_b: ggml::Tensor,
    ffn_up_b: ggml::Tensor,
    ffn_down_b: ggml::Tensor,
    ffn_post_norm: ggml::Tensor,
    ffn_gate_inp_s: ggml::Tensor,    // gemma4: the router's input scale,
    ffn_pre_norm_2: ggml::Tensor,    // the experts' norm before them,
    ffn_post_norm_1: ggml::Tensor,   // the shared expert's norm after it,
    ffn_post_norm_2: ggml::Tensor,   // and the experts' after them
    out_scale: ggml::Tensor,         // gemma4: the layer's output times this
    ffn_act: ggml::Tensor,           // mpt: the GELU's output divided by these scales
    attn_q_norm_b: ggml::Tensor,
    attn_k_norm_b: ggml::Tensor,
    attn_gate: ggml::Tensor,         // lfm3: a sigmoid gate per head on the attention's output; qwen35: z
    shortconv_conv: ggml::Tensor,
    shortconv_in_proj: ggml::Tensor,
    shortconv_out_proj: ggml::Tensor,
    ffn_gate_inp_shexp: ggml::Tensor,  // qwen2moe: the shared expert's sigmoid gate
    ffn_norm_exps: ggml::Tensor,     // arctic: the experts' own norm
    attn_sinks: ggml::Tensor,        // flint: a sink per head
    attn_vres_lambda: ggml::Tensor,  // ricursive: the values' mix of the embeddings
    attn_gate_b: ggml::Tensor,       // beam: the gate's bias per head
    attn_resid_alpha: ggml::Tensor,  // muse-spark: the residuals' weights,
    attn_resid_beta: ggml::Tensor,
    ffn_resid_alpha: ggml::Tensor,
    ffn_resid_beta: ggml::Tensor,
    ffn_latent_down: ggml::Tensor,   // the experts' latent space,
    ffn_latent_up: ggml::Tensor,
    ffn_pre_exp_norm: ggml::Tensor,  // and its norms
    ffn_post_exp_norm: ggml::Tensor,
    ffn_post_shexp_norm: ggml::Tensor,  // ergo: the shared expert's output norm
    ssm_rda: ggml::Tensor,           // raon1: the write gate's delta over beta, and the output gate
    engram_kv_b: ggml::Tensor,       // hy_v4_flash: Engram's key-value bias, its rows' norm, the value's gamma, the streams' offsets
    engram_lookup_norm: ggml::Tensor,
    engram_pre_gamma: ggml::Tensor,
    engram_hc_scale: ggml::Tensor,
    indexer_kpool_value: ggml::Tensor,  // hy_v4_flash: the k-pool's value projection
    ssm_g: ggml::Tensor,
    ffn_gate_up_exps: ggml::Tensor,  // the experts' gate and up in one tensor
    ffn_gate_inp_b: ggml::Tensor,    // gpt-oss: the router's bias, and the experts'
    ffn_up_exps_b: ggml::Tensor,
    ffn_gate_exps_b: ggml::Tensor,
    ffn_down_exps_b: ggml::Tensor,
    ffn_gate_chexps: ggml::Tensor,   // grovemoe: the chunk experts
    ffn_down_chexps: ggml::Tensor,
    ffn_up_chexps: ggml::Tensor,
    visexp_attn_wqkv: ggml::Tensor,  // cogvlm: the weights the image embeddings go through
    visexp_attn_wo: ggml::Tensor,
    visexp_ffn_gate: ggml::Tensor,
    visexp_ffn_down: ggml::Tensor,
    visexp_ffn_up: ggml::Tensor,
    attn_v_gate: ggml::Tensor,       // k2-horizon's MoVA: the value router,
    attn_v_gate_b: ggml::Tensor,     // its bias of the choice,
    attn_v_exps: ggml::Tensor,       // and the value experts
    ffn_gate_inp: ggml::Tensor,      // MoE: the router,
    ffn_exp_probs_b: ggml::Tensor,   // a bias of its choice,
    ffn_up_exps: ggml::Tensor,       // the experts,
    ffn_gate_exps: ggml::Tensor,
    ffn_down_exps: ggml::Tensor,
    ffn_up_shexp: ggml::Tensor,      // and a shared expert
    ffn_gate_shexp: ggml::Tensor,
    ffn_down_shexp: ggml::Tensor,
    attn_q_a_norm: ggml::Tensor,     // minicpm3's low rank Q and KV
    attn_kv_a_norm: ggml::Tensor,
    wq_a: ggml::Tensor,
    wq_b: ggml::Tensor,
    wkv_a_mqa: ggml::Tensor,
    wk_b: ggml::Tensor,              // deepseek2's MLA: K's projection out of the latent, absorbed into Q,
    wv_b: ggml::Tensor,              // and V's, after the attention
    wkv_b: ggml::Tensor,
    per_layer_inp_gate: ggml::Tensor,    // gemma3n's AltUp and Laurel
    per_layer_proj: ggml::Tensor,
    per_layer_post_norm: ggml::Tensor,
    altup_correct_coef: ggml::Tensor,
    altup_correct_scale: ggml::Tensor,
    altup_predict_coef: ggml::Tensor,
    altup_router: ggml::Tensor,
    altup_router_norm: ggml::Tensor,
    laurel_l: ggml::Tensor,
    laurel_r: ggml::Tensor,
    laurel_post_norm: ggml::Tensor,
    attn_norm_enc: ggml::Tensor,     // t5's encoder layers
    attn_rel_b_enc: ggml::Tensor,
    wq_enc: ggml::Tensor,
    wk_enc: ggml::Tensor,
    wv_enc: ggml::Tensor,
    wo_enc: ggml::Tensor,
    ffn_norm_enc: ggml::Tensor,
    ffn_gate_enc: ggml::Tensor,
    ffn_down_enc: ggml::Tensor,
    ffn_up_enc: ggml::Tensor,
    attn_rel_b: ggml::Tensor,        // and its decoder's
    attn_norm_cross: ggml::Tensor,
    wq_cross: ggml::Tensor,
    wk_cross: ggml::Tensor,
    wv_cross: ggml::Tensor,
    wo_cross: ggml::Tensor,
    attn_q_norm_cross: ggml::Tensor,    // cohere_asr_v2: the cross attention's q and k normed per head
    attn_k_norm_cross: ggml::Tensor,
    attn_norm_2: ggml::Tensor,       // rwkv; jina-bert-v2: a second norm after the attention's
    attn_norm_2_b: ggml::Tensor,
    time_mix_w0: ggml::Tensor,
    time_mix_w1: ggml::Tensor,
    time_mix_w2: ggml::Tensor,
    time_mix_a0: ggml::Tensor,
    time_mix_a1: ggml::Tensor,
    time_mix_a2: ggml::Tensor,
    time_mix_v0: ggml::Tensor,
    time_mix_v1: ggml::Tensor,
    time_mix_v2: ggml::Tensor,
    time_mix_g1: ggml::Tensor,
    time_mix_g2: ggml::Tensor,
    time_mix_k_k: ggml::Tensor,
    time_mix_k_a: ggml::Tensor,
    time_mix_r_k: ggml::Tensor,
    time_mix_lerp_x: ggml::Tensor,
    time_mix_lerp_w: ggml::Tensor,
    time_mix_lerp_k: ggml::Tensor,
    time_mix_lerp_v: ggml::Tensor,
    time_mix_lerp_r: ggml::Tensor,
    time_mix_lerp_g: ggml::Tensor,
    time_mix_lerp_fused: ggml::Tensor,
    time_mix_first: ggml::Tensor,
    time_mix_decay: ggml::Tensor,
    time_mix_decay_w1: ggml::Tensor,
    time_mix_decay_w2: ggml::Tensor,
    time_mix_key: ggml::Tensor,
    time_mix_key_b: ggml::Tensor,
    time_mix_value: ggml::Tensor,
    time_mix_value_b: ggml::Tensor,
    time_mix_receptance: ggml::Tensor,
    time_mix_receptance_b: ggml::Tensor,
    time_mix_gate: ggml::Tensor,
    time_mix_ln: ggml::Tensor,
    time_mix_ln_b: ggml::Tensor,
    time_mix_output: ggml::Tensor,
    channel_mix_lerp_k: ggml::Tensor,
    channel_mix_lerp_r: ggml::Tensor,
    channel_mix_key: ggml::Tensor,
    channel_mix_value: ggml::Tensor,
    channel_mix_receptance: ggml::Tensor,
    ssm_conv1d: ggml::Tensor,        // qwen35's gated delta nets, mamba's state space models
    ssm_conv1d_b: ggml::Tensor,
    ssm_in: ggml::Tensor,
    ssm_beta_alpha: ggml::Tensor,    // qwen3next: beta and alpha's projections in one
    ssm_x: ggml::Tensor,
    ssm_dt: ggml::Tensor,            // qwen35: a bias; mamba: a weight,
    ssm_dt_b: ggml::Tensor,          // and its bias
    ssm_d: ggml::Tensor,
    ssm_dt_norm: ggml::Tensor,       // jamba
    ssm_b_norm: ggml::Tensor,
    ssm_c_norm: ggml::Tensor,
    ssm_a: ggml::Tensor,
    ssm_beta: ggml::Tensor,
    ssm_alpha: ggml::Tensor,
    ssm_norm: ggml::Tensor,
    ssm_out: ggml::Tensor,
    attn_ve_gate: ggml::Tensor,      // limite
    attn_xsa_alpha: ggml::Tensor,
    attn_resid_scale: ggml::Tensor,
    ffn_resid_scale: ggml::Tensor,
    attn_resid_scale_b: ggml::Tensor,    // zaya1: the residuals' scales and biases,
    ffn_resid_scale_b: ggml::Tensor,
    attn_res_hs: ggml::Tensor,
    ffn_res_hs: ggml::Tensor,
    cca_conv_grp: ggml::Tensor,          // the convolution of Q and K's heads in groups,
    cca_conv_grp_b: ggml::Tensor,
    cca_temp: ggml::Tensor,
    router_eda: ggml::Tensor,            // the router's MLP
    router_norm: ggml::Tensor,
    router_fc1: ggml::Tensor,
    router_fc1_b: ggml::Tensor,
    router_fc2: ggml::Tensor,
    router_fc2_b: ggml::Tensor,
    router_out: ggml::Tensor,
    ssm_q_conv: ggml::Tensor,            // bailingmoe3's KDA: Q, K and V's convolutions, the gate's projections
    ssm_k_conv: ggml::Tensor,
    ssm_v_conv: ggml::Tensor,
    ssm_f_a: ggml::Tensor,
    ssm_g_a: ggml::Tensor,
    ssm_f_b: ggml::Tensor,               // kimi-linear: the gates' second projections
    ssm_g_b: ggml::Tensor,
    indexer_kpool_gate: ggml::Tensor,    // glm5-next: the k-pool's gate and position embedding
    wkv: ggml::Tensor,                   // deepseek4: the attention's shared key-value, its grouped output,
    wo_a: ggml::Tensor,
    wo_b: ggml::Tensor,
    attn_comp_wkv: ggml::Tensor,         // its compressors' values, scores, position embedding and norm,
    attn_comp_wgate: ggml::Tensor,
    attn_comp_ape: ggml::Tensor,
    attn_comp_norm: ggml::Tensor,
    indexer_comp_wkv: ggml::Tensor,      // and the indexer's
    indexer_comp_wgate: ggml::Tensor,
    indexer_comp_ape: ggml::Tensor,
    indexer_comp_norm: ggml::Tensor,
    ffn_exp_probs_b_vl: ggml::Tensor,    // the images' routing bias
    engram_kv: ggml::Tensor,             // deepseek41: an Engram layer's key-value and gate
    engram_gate: ggml::Tensor,
    hc_attn_norm: ggml::Tensor,          // qwen4exp: the low-rank hyper-connections' norm, gate and inject,
    hc_attn_down: ggml::Tensor,          // before the attention and before the experts
    hc_attn_up: ggml::Tensor,
    hc_attn_inject: ggml::Tensor,
    hc_ffn_norm: ggml::Tensor,
    hc_ffn_down: ggml::Tensor,
    hc_ffn_up: ggml::Tensor,
    hc_ffn_inject: ggml::Tensor,
    ple_key: ggml::Tensor,               // its PLE layer's key, value, norms and convolution
    ple_value: ggml::Tensor,
    ple_norm_key: ggml::Tensor,
    ple_norm_query: ggml::Tensor,
    ple_norm_conv: ggml::Tensor,
    ple_conv1d: ggml::Tensor,
    indexer_kpool_ape: ggml::Tensor,
    indexer_attn_q_b: ggml::Tensor,      // DSA's lightning indexer
    indexer_attn_k: ggml::Tensor,
    indexer_k_norm: ggml::Tensor,
    indexer_k_norm_b: ggml::Tensor,
    indexer_proj: ggml::Tensor,
    indexer_q_norm: ggml::Tensor,        // mistral-large4: the indexer's Q norm, its scalable softmax's
    indexer_q_norm_b: ggml::Tensor,      // scale and bias per head, and the attention's
    indexer_ssmax_s: ggml::Tensor,
    indexer_ssmax_b: ggml::Tensor,
    attn_ssmax_s: ggml::Tensor,
    attn_ssmax_b: ggml::Tensor,
    hc_attn_fn: ggml::Tensor,            // hy_v4: the hyper-connections' mixes around the attention and the FFN
    hc_attn_base: ggml::Tensor,
    hc_attn_scale: ggml::Tensor,
    hc_ffn_fn: ggml::Tensor,
    hc_ffn_base: ggml::Tensor,
    hc_ffn_scale: ggml::Tensor,
    attn_q_clip: ggml::Tensor,           // inkling2's relative attention, convolutions and residual queries
    attn_sink_proj: ggml::Tensor,
    attn_rel: ggml::Tensor,
    attn_rel_bias: ggml::Tensor,
    attn_rel_clip: ggml::Tensor,
    attn_k_conv: ggml::Tensor,
    attn_v_conv: ggml::Tensor,
    attn_post_conv: ggml::Tensor,
    ffn_post_conv: ggml::Tensor,
    attn_q_inp_norm: ggml::Tensor,
    attn_k_inp_norm: ggml::Tensor,
    attn_v_inp_norm: ggml::Tensor,
    attn_k_conv_proj: ggml::Tensor,
    attn_v_conv_proj: ggml::Tensor,
    attn_res_query: ggml::Tensor,
    ffn_res_query: ggml::Tensor,
    hc_attn_mix: ggml::Tensor,           // metis16: the streams' mixes per pass, the attention's per-pass LoRA,
    hc_attn_read: ggml::Tensor,
    hc_attn_write: ggml::Tensor,
    hc_ffn_mix: ggml::Tensor,
    hc_ffn_read: ggml::Tensor,
    hc_ffn_write: ggml::Tensor,
    attn_pass_lora_down: ggml::Tensor,
    attn_pass_lora_up: ggml::Tensor,
    attn_pass_gate: ggml::Tensor,
    ffn_exp_embd: ggml::Tensor,          // the experts' route embeddings
    ffn_routed_down: ggml::Tensor,       // kimi-k3: the routed experts' latent projections and norm
    ffn_routed_up: ggml::Tensor,
    ffn_routed_norm: ggml::Tensor,
    attn_res_score: ggml::Tensor,        // zonos3: the queries over the earlier outputs
    ffn_res_score: ggml::Tensor,
    mudd_down: ggml::Tensor,
    mudd_up: ggml::Tensor,
    mudd_up_b: ggml::Tensor,
}

struct Model {
    hp: HParams,
    meta: gguf::Ctx,
    ctx: ggml::Ctx,          // the weights' tensors
    bufs: ggml::Buffer[8],   // and the buffers allocated for their data, ending with p == 0
    buf_sizes: i64[8],       // and the size of each (with no_alloc, what it would take)
    host_weight_bytes: i64 = 0,   // the weights' host memory, as --fit counts it
    gpu_weight_bytes: i64 = 0,    // and the GPU's
    lazy_ple: bool = false,       // per_layer_tok_embd read as it is used (--lazy-mode)
    backend: ggml::Backend,
    threadpool: u64 = 0,          // the CPU backend's threads (llama::use_threadpool), each model's own
    threadpool_batch: u64 = 0,    // and those of a batch, when -tb gives it another count (else 0)
    gpu: i64 = -1,                // the registry's device the layers are offloaded to, or -1
    gpu_backend: ggml::Backend,
    gpu_buft: ggml::Buft,         // its buffer type, and its host one (pinned memory)
    host_buft: ggml::Buft,
    n_gpu_layers: i64 = 0,        // the layers offloaded, the output one counted
    i_gpu_start: i64 = 0,         // the first layer offloaded; those before stay on the CPU
    tok_embd: ggml::Tensor,
    pos_embd: ggml::Tensor,  // gpt2, starcoder: learned positions
    tok_norm: ggml::Tensor,  // bloom: a LayerNorm of the embeddings
    tok_norm_b: ggml::Tensor,
    tok_embd_proj: ggml::Tensor,         // kokoro: the embeddings' width to n_embd
    tok_embd_proj_b: ggml::Tensor,
    type_embd: ggml::Tensor, // bert: the token types' embeddings
    output_norm: ggml::Tensor,
    output_norm_enc: ggml::Tensor,       // t5's encoder
    altup_proj: ggml::Tensor,            // gemma3n
    altup_unembd_proj: ggml::Tensor,
    per_layer_tok_embd: ggml::Tensor,
    hc_head_norm: ggml::Tensor,  // qwen4exp: the final mixer, in place of the output norm
    hc_head_down: ggml::Tensor,
    hc_head_up: ggml::Tensor,
    per_layer_model_proj: ggml::Tensor,
    per_layer_tok_embd_s: ggml::Tensor,         // qwen4exp: the PLE table's scale, its value read after the load
    per_layer_tok_embd_scale: f32 = 1.0,
    per_layer_proj_norm: ggml::Tensor,
    output_norm_b: ggml::Tensor,
    output: ggml::Tensor,
    output_b: ggml::Tensor,
    cls: ggml::Tensor,           // a classifier's dense layer before the output (bert's), and its bias
    cls_b: ggml::Tensor,
    cls_norm: ggml::Tensor,      // modern-bert: a LayerNorm after it (the classifier's head norm)
    dense_2_out: ggml::Tensor,   // gemma-embedding: the dense projections of the embeddings (build_dense_out)
    dense_3_out: ggml::Tensor,
    cls_out: ggml::Tensor,       // a classifier's (a reranker's) output projection, and its bias
    cls_out_b: ggml::Tensor,
    res_scale_in: ggml::Tensor,  // zaya1: the embeddings' scale and bias
    res_scale_in_b: ggml::Tensor,
    output_res_score: ggml::Tensor,  // zonos3
    hc_head_fn: ggml::Tensor,    // hy_v4: the streams' mix into the output
    output_res_query: ggml::Tensor,  // inkling2
    stream_embd: ggml::Tensor,   // metis16: the streams' embeddings, its depth memory, its continuation head
    depth_mem_state_write: ggml::Tensor,
    depth_mem_meta_write: ggml::Tensor,
    depth_mem_entry_bias: ggml::Tensor,
    depth_mem_query: ggml::Tensor,
    depth_mem_query_b: ggml::Tensor,
    depth_mem_key: ggml::Tensor,
    depth_mem_key_b: ggml::Tensor,
    depth_mem_value: ggml::Tensor,
    depth_mem_value_b: ggml::Tensor,
    depth_mem_out: ggml::Tensor,
    depth_mem_out_b: ggml::Tensor,
    depth_mem_route_state: ggml::Tensor,
    depth_mem_route_retr: ggml::Tensor,
    depth_mem_route_diff: ggml::Tensor,
    depth_mem_route_hist: ggml::Tensor,
    depth_mem_route_b: ggml::Tensor,
    depth_mem_stream_gate: ggml::Tensor,
    depth_mem_stream_gate_b: ggml::Tensor,
    cont_hidden_state: ggml::Tensor,
    cont_hidden_retr: ggml::Tensor,
    cont_hidden_diff: ggml::Tensor,
    cont_hidden_route: ggml::Tensor,
    cont_hidden_b: ggml::Tensor,
    cont_output: ggml::Tensor,
    cont_output_b: ggml::Tensor,
    hc_head_base: ggml::Tensor,
    hc_head_scale: ggml::Tensor,
    value_embd: ggml::Tensor,    // limite
    hrm_z_l_init: ggml::Tensor,  // hrm_text: the low stack's first state
    layers: Layer[..512],
}

//
// metadata
//

fn arch_name_of(arch: Arch) -> const u8[:] {
    match arch { Gemma3 => "gemma3", Llama => "llama", Lfm2 => "lfm2", Lfm3 => "lfm3",
            Qwen2 => "qwen2", Qwen3 => "qwen3", Qwen35 => "qwen35", Gemma2 => "gemma2",
            Phi2 => "phi2", Phi3 => "phi3", Stablelm => "stablelm", Smollm3 => "smollm3", Granite => "granite",
            Internlm2 => "internlm2", Exaone => "exaone", Ernie4_5 => "ernie4_5", Arcee => "arcee", Olmo2 => "olmo2", Exaone4 => "exaone4", HunyuanDense => "hunyuan-dense",
            Gpt2 => "gpt2", Starcoder => "starcoder", Gptneox => "gptneox", Starcoder2 => "starcoder2", Bloom => "bloom", Openelm => "openelm", Mistral3 => "mistral3",
            GraniteMoe => "granitemoe", Smallthinker => "smallthinker",
            Gemma => "gemma", Olmo => "olmo", Qwen => "qwen", Refact => "refact", Mpt => "mpt", Jais => "jais", Nemotron => "nemotron",
            Maincoder => "maincoder", Nanbeige => "nanbeige", Bitnet => "bitnet", Chatglm => "chatglm", Mamba => "mamba", Mamba2 => "mamba2",
            FalconH1 => "falcon-h1", GraniteHybrid => "granitehybrid", Jamba => "jamba", Plamo2 => "plamo2", Rwkv6 => "rwkv6", Rwkv7 => "rwkv7", Minicpm3 => "minicpm3", Qwen2vl => "qwen2vl", Qwen3vl => "qwen3vl", NemotronH => "nemotron_h", Afmoe => "afmoe", Gemma3n => "gemma3n", Gemma4 => "gemma4", T5 => "t5", Minicpm => "minicpm", Plamo3 => "plamo3", Cohere2 => "cohere2", PanguEmbed => "pangu-embedded", Limite => "limite", HrmText => "hrm_text", Spark2_5 => "spark2_5", K2Horizon => "k2-horizon", Glm4 => "glm4", Qwen3moe => "qwen3moe", Qwen2moe => "qwen2moe", Olmoe => "olmoe", Phimoe => "phimoe", Xverse => "xverse", Orion => "orion", Baichuan => "baichuan", Plamo => "plamo", SeedOss => "seed_oss", CommandR => "command-r", Talkie => "talkie", Codeshell => "codeshell", Jais2 => "jais2", Falcon => "falcon", HunyuanVl => "hunyuan_vl", Paddleocr => "paddleocr", Lfm2moe => "lfm2moe", Ernie4_5Moe => "ernie4_5-moe", Dbrx => "dbrx", Grok => "grok", Qwen3vlmoe => "qwen3vlmoe", Deepseek => "deepseek", Dots1 => "dots1", Bailingmoe => "bailingmoe", Arctic => "arctic", HunyuanMoe => "hunyuan-moe", Cogvlm => "cogvlm", Bienenelfe1 => "bienenelfe1", Grovemoe => "grovemoe", Flint => "flint", MuseGlimmer => "muse-glimmer", ExaoneMoe => "exaone-moe", Maple => "maple", Qwen35moe => "qwen35moe", Bailingmoe2 => "bailingmoe2", Glm4moe => "glm4moe", MinimaxM2 => "minimax-m2", Ricursive => "ricursive", GraniteSwa => "granite_swa", GptOss => "gpt-oss", Deci => "deci", Cohere2moe => "cohere2moe", MuseSpark => "muse-spark", Beam => "beam", Llama4 => "llama4", Deepseek2 => "deepseek2", Deepseek2Ocr => "deepseek2-ocr", Mistral4 => "mistral4", Qwen3next => "qwen3next", HyV3 => "hy_v3", DomynEdge => "domynedge", MaionCoder => "maion-coder", Moshi => "moshi", Pockettts => "pockettts", NemotronHMoe => "nemotron_h_moe", Laguna => "laguna", Mellum => "mellum", Mimo2 => "mimo2", Qwen3tts => "qwen3tts", Zaya1 => "zaya1", Zonos3 => "zonos3", CloverMoe => "clover_moe", Bailingmoe3 => "bailingmoe3", KimiLinear => "kimi-linear", KimiK3 => "kimi-k3", Minimax01 => "minimax-01", Deepseek32 => "deepseek32", GlmDsa => "glm-dsa", MistralLarge4 => "mistral-large4", Dots3note => "dots3note", HyV4 => "hy_v4", KimiK31 => "kimi-k31", Xing4_0 => "xing4_0", Inkling2 => "inkling2", Metis16 => "metis16", MinimaxM3 => "minimax-m3", Glm5Next => "glm5-next", Qwen4exp => "qwen4exp", Deepseek4 => "deepseek4", Deepseek41 => "deepseek41", Aion => "aion", Apertus => "apertus", Ergo => "ergo", Minicpm5Moe => "minicpm5_moe", Raon1 => "raon1", HyV4Flash => "hy_v4_flash", Dream => "dream", Llada => "llada", LladaMoe => "llada-moe", Rnd1 => "rnd1", Bert => "bert", NomicBert => "nomic-bert", JinaBertV2 => "jina-bert-v2", NomicBertMoe => "nomic-bert-moe", ModernBert => "modern-bert", JinaBertV3 => "jina-bert-v3", NeoBert => "neo-bert", GemmaEmbedding => "gemma-embedding", GemmaEmbedding2 => "gemma-embedding2", Arwkv7 => "arwkv7", CohereAsrV2 => "cohere_asr_v2", Kokoro => "kokoro", Plm => "plm", LlamaEmbed => "llama-embed", T5encoder => "t5encoder", TinyVoca => "tiny-voca", _ => "unknown" }
}

// llm_type_name of the type each architecture's load_arch_hparams gives the
// model, from its layers and sizes ("?B" when it knows none).
fn type_name(m: Model&) -> const u8[:] {
    let hp = m.hp;
    let nl = hp.n_layer;
    let ne = hp.n_embd;
    let nff = hp.n_ff[0];
    let U = "?B";
    return match hp.arch {
        Gemma3 => match nl { 18 => "270M", 26 => "1B", 32 => "8B", 34 => "4B", 48 => "12B", 62 => "27B", _ => U },
        Llama, LlamaEmbed => if hp.n_expert == 8 { match nl { 32 => "8x7B", 56 => "8x22B", _ => U } } else {
            match nl {
                16 => "1B", 22 => "1B", 26 => "3B", 28 => "3B", 30 => "256M",
                32 => { let nv = vocab::n_tokens(); if nv == 49152 { "3B" } else if nv < 40000 { "7B" } else { "8B" } },
                36 => "8B", 40 => "13B", 48 => "34B", 60 => "30B",
                80 => if hp.n_head[0] == hp.n_head_kv[0] { "65B" } else { "70B" },
                _ => U,
            }
        },
        Lfm2moe => match nl { 24 => "8B.A1B", 40 => "24B.A2B", _ => U },
        Lfm2 => match nff { 2560 => "230M", 4608 => "350M", 6912 => "700M", 8192 => "1.2B", 10752 => "2.6B", _ => U },
        Lfm3 => if nff == 7680 { "1.7B" } else { U },
        Qwen2 => match nl {
            24 => if ne == 1024 { "0.5B" } else { "1B" }, 28 => if ne == 1536 { "1.5B" } else { "7B" },
            32 => "7B", 36 => "3B", 40 => if hp.n_head[0] == 20 { "4B" } else { "13B" },
            48 => "14B", 64 => "32B", 80 => "70B", _ => U,
        },
        Qwen3 => match nl {
            28 => if ne == 1024 { "0.6B" } else { "1.7B" }, 36 => if ne == 2560 { "4B" } else { "8B" },
            40 => "14B", 64 => "32B", _ => U,
        },
        Qwen35 => match nl {
            24 => if ne == 1024 { "0.8B" } else { "2B" }, 32 => if ne == 2560 { "4B" } else { "9B" }, 64 => "27B", _ => U,
        },
        Gemma2 => match nl { 26 => "2B", 42 => "9B", 46 => "27B", _ => U },
        Phi2 => match nl { 24 => "1B", 32 => "3B", _ => U },
        Phi3 => match nl { 24 => "1B", 32 => "3B", 40 => "14B", _ => U },
        Stablelm => match nl { 24 => "1B", 32 => "3B", 40 => "12B", _ => U },
        Smollm3 => if nl == 36 { "3B" } else { U },
        Granite => match nl {
            32 => "3B", 40 => match ne { 2048 => "2B", 2560 => "3B", 4096 => "8B", _ => U }, 64 => "30B", _ => U,
        },
        Internlm2 => match nl { 32 => "7B", 48 => "20B", _ => U },
        Exaone => if nl == 32 { "8B" } else { U },
        Ernie4_5, Paddleocr, Ernie4_5Moe => match nl { 18 => "0.3B", 28 => "21B.A3B", 54 => "300B.A47B", _ => U },
        Arcee => if nl == 36 { "4B" } else { U },
        Olmo2 => match nl { 16 => "1B", 32 => "7B", 40 => "13B", 64 => "32B", _ => U },
        Exaone4 => match nl { 30 => "1.2B", 64 => "32B", _ => U },
        HunyuanDense, HunyuanVl => match ne { 1024 => "0.5B", 2048 => "1.8B", 3072 => "4B", 4096 => "7B", _ => U },
        Gpt2 => match nl { 12 => "0.1B", 24 => "0.4B", 36 => "0.8B", 48 => "1.5B", _ => U },
        Starcoder => match nl { 24 => "1B", 36 => "3B", 42 => "7B", 40 => "15B", _ => U },
        Gptneox => match nl {
            6 => match nff { 512 => "14M", 2048 => "70M", _ => U },
            12 => if nff == 3072 { "160M" } else { U },
            16 => if nff == 8192 { "1B" } else { U },
            24 => match nff { 4096 => "410M", 8192 => "1.4B", _ => U },
            32 => match nff { 10240 => "2.8B", 16384 => "6.9B", _ => U },
            36 => if nff == 20480 { "12B" } else { U },
            44 => if nff == 24576 { "20B" } else { U },
            _ => U,
        },
        Starcoder2 => match nl { 30 => "3B", 32 => "7B", 40 => "15B", 52 => "20B", 88 => "34B", _ => U },
        Bloom => match nl { 24 => "1B", 30 => match ne { 2560 => "3B", 4096 => "7B", _ => U }, _ => U },
        Openelm => match nl { 16 => "270M", 20 => "450M", 28 => "1B", 36 => "3B", _ => U },
        Mistral3 => match nl { 26 => "3B", 34 => "8B", 40 => "14B", _ => U },
        GraniteMoe => match nl { 24 => "1B.A400M", 32 => "3B.A800M", _ => U },
        Smallthinker => match nl { 32 => "4B", 52 => "20B", _ => U },
        Gemma => match nl { 18 => "2B", 28 => "7B", _ => U },
        Olmo => match nl { 22 => "1B", 32 => "7B", 80 => "70B", _ => U },
        Qwen => match nl { 32 => "7B", 40 => "13B", _ => U },
        Refact => if nl == 32 { "1B" } else { U },
        Mpt => match nl { 32 => "7B", 48 => "30B", _ => U },
        Jais => match nl { 24 => "1.3B", 40 => "13B", _ => U },
        Nemotron => if nl == 32 { "4B" } else { U },
        Maincoder => if nl == 32 { "1B" } else { U },
        Bitnet => if nl == 26 { "3B" } else { U },
        Chatglm => match nl {
            28 => if hp.n_head[0] == 16 { "1.5B" } else { "6B" }, 40 => if hp.n_head[0] == 24 { "4B" } else { "9B" }, _ => U,
        },
        Mamba => match nl {
            24 => if ne == 768 { "0.1B" } else { U }, 48 => match ne { 1024 => "0.4B", 1536 => "0.8B", 2048 => "1.5B", _ => U },
            64 => if ne == 2560 { "3B" } else { U }, _ => U,
        },
        Mamba2 => match nl {
            24 => if ne == 768 { "0.1B" } else { U }, 48 => match ne { 1024 => "0.4B", 1536 => "0.8B", 2048 => "1.5B", _ => U },
            64 => match ne { 2560 => "3B", 4096 => "7B", _ => U }, _ => U,
        },
        FalconH1 => match nl { 36 => "0.5B", 24 => "1.5B", 66 => "1B", 32 => "3B", 44 => "7B", 72 => "34B", _ => U },
        GraniteHybrid => match ne {
            768 => "350M", 1536 => if nff == 512 { "7B.A1B" } else { "1B" }, 2048 => "3B", 2560 => "3B", 4096 => "32B.A9B", _ => U,
        },
        Plamo2 => match nl { 16 => "1B", 32 => match ne { 2048 => "2B", 4096 => "8B", _ => U }, _ => U },
        Rwkv6 => match nl { 24 => "1.6B", 32 => match ne { 2560 => "3B", 4096 => "7B", _ => U }, 61 => "14B", 64 => "32B", _ => U },
        Rwkv7, Arwkv7 => match nl {
            12 => if ne == 768 { "190M" } else { U }, 24 => match ne { 1024 => "450M", 2048 => "1.5B", _ => U },
            28 => match ne { 1536 => "1.5B", 3584 => "7B", _ => U }, 32 => match ne { 2560 => "2.9B", 4096 => "7B", _ => U },
            61 => if ne == 4096 { "14B" } else { U }, _ => U,
        },
        Minicpm3 => if nl == 62 { "4B" } else { U },
        Plm => if nl == 32 { "1.8B" } else { U },
        Qwen3vl, Qwen3tts => match nl { 28 => "1.7B", 36 => if ne == 2560 { "4B" } else { "8B" }, 64 => "32B", _ => U },
        // 88 layers: the same experts in each (the loader takes no other), so not 75B.A9B
        NemotronH, NemotronHMoe => match nl { 52 => "31B.A3.5B", 56 => "9B", 88 => "120B.A12B", _ => U },
        Afmoe => match nl { 56 => "6B", 32 => "26B", _ => U },
        Gemma3n => match nl { 30 => "E2B", 35 => "E4B", _ => U },
        Gemma4 => match nl { 30 => "26B.A4B", 35 => "E2B", 42 => "E4B", 60 => "31B", _ => U },
        T5 => match nl {
            6 => "60M", 8 => "80M", 12 => match nff { 3072 => "220M", 2048 => "250M", _ => U },
            24 => match nff { 4096 => "770M", 2816 => "780M", 16384 => "3B", 5120 => "3B", 65536 => "11B", 10240 => "11B", _ => U },
            _ => U,
        },
        Minicpm => match nl { 52 => "1B", 40 => "2B", _ => U },
        Plamo3 => if nl == 24 { "2B" } else { U },
        Cohere2 => if nl == 32 { "8B" } else { U },
        Cohere2moe => if nl == 49 { "30B.A3B" } else { U },
        PanguEmbed => match nl { 26 => "1B", 34 => "7B", _ => U },
        Limite => if nl == 48 { "1B" } else { U },
        HrmText => if ne == 1536 { "1B" } else { U },
        Spark2_5 => if nl == 28 { "1.7B" } else { U },
        K2Horizon => match nl { 28 => "1B", 36 => match ne { 2560 => "4B", 4096 => "7B", _ => U }, 48 => "36B", 64 => "32B", _ => U },
        Glm4 => match nl { 17 => "1B", 40 => "9B", 61 => "32B", _ => U },
        Glm4moe => match nl { 46 => "106B.A12B", 48 => "102B.A12B", 92 => "355B.A32B", _ => U },
        Qwen3moe, Qwen3vlmoe => match nl { 48 => "30B.A3B", 94 => "235B.A22B", _ => U },
        Qwen2moe => match nl { 24 => "A2.7B", 28 => "57B.A14B", _ => U },
        Olmoe => if nl == 16 { "A1.7B" } else { U },
        MinimaxM2 => if nl == 62 { "230B.A10B" } else { U },
        Ricursive => if nl == 80 { "65B" } else { U },
        GraniteSwa => match nl { 32 => "3B", 40 => "3B", _ => U },
        GptOss => match nl { 24 => "20B", 36 => "120B", _ => U },
        Deci => match nl { 32 => "7B", 80 => "70B", 162 => "405B", _ => U },
        Phimoe => if nl == 32 { "16x3.8B" } else { U },
        Xverse => match nl { 32 => "7B", 40 => "13B", 80 => "65B", _ => U },
        Orion => if nl == 40 { "14B" } else { U },
        Baichuan => match nl { 32 => "7B", 40 => "13B", _ => U },
        Plamo => if nl == 40 { "13B" } else { U },
        SeedOss => if nl == 64 { "36B" } else { U },
        CommandR => if nl == 40 { "35B" } else { U },
        Talkie => if nl == 40 { "13B" } else { U },
        Codeshell => if nl == 42 { "7B" } else { U },
        Jais2 => match nl { 32 => "8B", 68 => "70B", _ => U },
        Falcon => match nl { 32 => "7B", 60 => "40B", _ => U },
        Dbrx => if nl == 40 { "16x12B" } else { U },
        Grok => if nl == 64 { "314B" } else { U },
        Deepseek => match hp.n_ff_exp[0] { 1408 => "16B", 1792 => "20B", _ => U },
        Dots1 => if nl == 62 { "142B" } else { U },
        Bailingmoe => match nl { 28 => "16B", 88 => "290B", _ => U },
        Bailingmoe2 => match nl { 20 => "16B.A1B", 32 => "100B.A6B", _ => U },
        Arctic => if hp.n_expert == 128 && nl == 35 { "10B+128x3.66B" } else { U },
        HunyuanMoe => if nl == 32 { "A13B" } else { U },
        Cogvlm => if nl == 32 { "13B" } else { U },
        Bienenelfe1 => if nl == 50 { "78B.A3.5B" } else { U },
        Grovemoe => if nl == 48 { "30B.A3B" } else { U },
        Flint => U,
        MuseGlimmer => if nl == 52 { "30B" } else { U },
        MuseSpark => if nl == 62 { "816B.A42B" } else { U },
        Beam => U,
        Deepseek2, Mistral4 => match nl { 27 => "16B", 47 => "30B.A3B", 60 => "236B", 61 => "671B", _ => U },
        Deepseek2Ocr => match nl { 12 => "3B", _ => U },
        Llama4 => match hp.n_expert {
            0 => match ne { 2048 => "140M", 4096 => "360M", 6144 => "950M", _ => U },
            16 => "17Bx16E (Scout)", 128 => "17Bx128E (Maverick)", _ => U,
        },
        ExaoneMoe => match nl { 32 => "30B.A3B", 48 => "235B.A22B", _ => U },
        Maple => if nl == 24 { "20B" } else { U },
        Qwen3next => if nl == 48 { "80B.A3B" } else { U },
        HyV3 => if nl == 48 { "30B.A3B" } else { U },
        DomynEdge => if nl == 36 { "4B" } else { U },
        MaionCoder => U,
        Zaya1 => if nl == 40 { "8B.A1B" } else { U },
        Zonos3 => if nl == 11 { "0.8B" } else { U },
        CloverMoe => if nl == 40 { "35B.A3B" } else { U },
        KimiLinear => if nl == 27 { "48B.A3B" } else { U },
        KimiK3, KimiK31 => if nl == 93 { "2.8T.A50B" } else { U },
        Minimax01 => if nl == 80 { "456B" } else { U },
        Deepseek32 => if nl == 61 { "685B.A37B" } else { U },
        GlmDsa => if nl == 78 { "744B.A40B" } else { U },
        MistralLarge4 => U,
        Dots3note => if nl == 46 { "288B.A19B" } else { U },
        HyV4, Xing4_0, Inkling2 => U,
        Qwen4exp => if nl == 48 { "A3B" } else { U },
        Glm5Next => if nl == 45 { "320B.A18B" } else { U },
        MinimaxM3 => if nl == 60 { "428B.A23B" } else { U },
        Metis16 => { let n_phys = nl / max(hp.metis_n_pass, 1); match n_phys { 12 => "3B", 20 => "10B", _ => U } },
        Bailingmoe3 => match nl { 24 => if ne == 1536 && hp.n_expert == 128 { "7.9B.A1.3B" } else { U },
                                  42 => if ne == 2560 && hp.n_expert == 512 { "124B.A5.1B" } else { U }, _ => U },
        Mimo2 => if nl == 48 { "310B.A15B" } else { U },
        Mellum => if nl == 28 { "12B.A2.5B" } else { U },
        Laguna => match nl { 40 => "30B.A3B", 48 => "118B.A8B", 70 => "230B.A10B", _ => U },
        Moshi => match nl { 16 => "1B", 24 => "2B", _ => U },
        Pockettts => match nl { 6 => "109M", 24 => "335M", _ => U },
        Qwen35moe => match nl { 40 => "35B.A3B", 48 => "122B.A10B", 60 => "397B.A17B", _ => U },
        Apertus => match nl { 32 => "8B", 80 => "70B", _ => U },
        Raon1 => if nl == 25 { "29B.A4B" } else { U },
        Dream => if nl == 28 { "7B" } else { U },
        Llada => if nl == 32 { "8B" } else { U },
        LladaMoe => if nl == 16 { "A1.7B" } else { U },
        Rnd1 => if nl == 48 { "30B.A3B" } else { U },
        Bert => match nl { 3 => "17M", 6 => "22M", 12 => match hp.n_embd { 384 => "33M", 768 => "109M", _ => U }, 24 => "335M", _ => U },
        NomicBert => if nl == 12 { "137M" } else { U },
        JinaBertV2 => match nl { 4 => "33M", 12 => "137M", _ => U },
        NomicBertMoe => if nl == 12 { "475M" } else { U },
        ModernBert => match nl { 12 => "47M", 22 => "149M", 28 => "395M", _ => U },
        JinaBertV3 => if nl == 24 { "558M" } else { U },
        NeoBert => if nl == 28 { "250M" } else { U },
        GemmaEmbedding, GemmaEmbedding2 => if nl == 24 { "0.3B" } else { U },
        // jamba, nanbeige, qwen2vl: none
        _ => U,
    };
}

// llama_ftype_name of a llama_ftype, with LLAMA_FTYPE_GUESSED (1024) as "(guessed) "
fn ftype_name(ft: i64, out: u8[>..]&) {
    if (ft & 1024) != 0 { out.append("(guessed) "); }
    out.append(match ft & ~1024 {
        0 => "all F32", 1 => "F16", 32 => "BF16", 40 => "Q1_0", 41 => "Q2_0", 42 => "F8_E4M3", 2 => "Q4_0", 3 => "Q4_1",
        8 => "Q5_0", 9 => "Q5_1", 7 => "Q8_0", 38 => "MXFP4 MoE", 39 => "NVFP4", 10 => "Q2_K - Medium", 21 => "Q2_K - Small",
        11 => "Q3_K - Small", 12 => "Q3_K - Medium", 13 => "Q3_K - Large", 14 => "Q4_K - Small", 15 => "Q4_K - Medium",
        16 => "Q5_K - Small", 17 => "Q5_K - Medium", 18 => "Q6_K", 36 => "TQ1_0 - 1.69 bpw ternary",
        37 => "TQ2_0 - 2.06 bpw ternary", 143 => "PTQ1_0 - 1.75 bpw ternary", 19 => "IQ2_XXS - 2.0625 bpw", 20 => "IQ2_XS - 2.3125 bpw", 28 => "IQ2_S - 2.5 bpw",
        29 => "IQ2_M - 2.7 bpw", 22 => "IQ3_XS - 3.3 bpw", 23 => "IQ3_XXS - 3.0625 bpw", 24 => "IQ1_S - 1.5625 bpw",
        31 => "IQ1_M - 1.75 bpw", 25 => "IQ4_NL - 4.5 bpw", 30 => "IQ4_XS - 4.25 bpw", 26 => "IQ3_S - 3.4375 bpw",
        27 => "IQ3_S mix - 3.66 bpw",
        _ => "unknown, may not work",
    });
}

// llama_model_loader's weight_name_comparer: the tensors of no block first,
// then by block ("blk.%d."), then by name.
fn weight_layer(name: const u8[:]) -> i64 {
    guard name.len >= 4 && name[..4] == "blk." else { return -1; };
    var i = 4;
    while i < name.len && (name[i] == ' ' || (name[i] >= '\t' && name[i] <= '\r')) { i++; }
    var neg = false;
    if i < name.len && (name[i] == '-' || name[i] == '+') { neg = name[i] == '-'; i++; }
    let d0 = i;
    var v = 0;
    while i < name.len && name[i] >= '0' && name[i] <= '9' { v = v * 10 + (name[i] - '0'); i++; }
    guard i > d0 else { return -1; };
    return if neg { -v } else { v };
}

fn weight_before(a: const u8[:], b: const u8[:]) -> bool {
    let la = weight_layer(a);
    let lb = weight_layer(b);
    if la != lb { return la < lb; }
    return compare(a, b) < 0;
}

// The model's llama_ftype: general.file_type, or guessed, as the loader does,
// from the type most of its tensors have (the first to reach that count, by name).
fn ftype(m: Model&) -> i64 {
    let id = gguf::find_key(m.meta, "general.file_type");
    if id >= 0 { return gguf::get_val_u32(m.meta, id); }
    // the tensors' names one after another, from[i] where tensor i's starts
    var names: u8[>..] = [];
    var from: i64[>..] = [];
    var ids: i64[>..] = [];
    for i in gguf::get_n_tensors(m.meta) {
        from.push(names.len);
        gguf::get_tensor_name(m.meta, i, names);
        ids.push(i);
    }
    from.push(names.len);
    sort(ids) { a, b => weight_before(names[from[a]..from[a + 1]], names[from[b]..from[b + 1]]) };
    var n_type: i64[64] = [0; 64];
    var n_type_max = 0;
    var type_max = 0;
    for i in ids {
        let t: i64 = gguf::get_tensor_type(m.meta, i);
        n_type[t]++;
        if n_type_max < n_type[t] { n_type_max = n_type[t]; type_max = t; }
    }
    let ft = match type_max {
        0 => 0, 1 => 1, 30 => 32, 2 => 2, 3 => 3, 6 => 8, 7 => 9, 8 => 7, 10 => 10, 11 => 12, 12 => 15, 13 => 17, 14 => 18,
        34 => 36, 35 => 37, 143 => 143, 16 => 19, 17 => 20, 22 => 28, 18 => 23, 19 => 24, 29 => 31, 20 => 25, 23 => 30, 21 => 26,
        40 => 39, 41 => 40, 42 => 41, 43 => 42,
        _ => 0,
    };
    return ft | 1024;
}

// llama_model_desc: "<arch> <type> <ftype>"
fn desc(m: Model&, out: u8[>..]&) {
    out.append(arch_name_of(m.hp.arch));
    out.push(' ');
    out.append(type_name(m));
    out.push(' ');
    ftype_name(ftype(m), out);
}

// llama_model_size and llama_model_n_params: every tensor of the file
fn size(m: Model&) -> i64 {
    var n = 0;
    for i in gguf::get_n_tensors(m.meta) { n += gguf::get_tensor_size(m.meta, i); }
    return n;
}

fn n_params(m: Model&) -> i64 {
    var n = 0;
    var name: u8[>..] = [];
    for i in gguf::get_n_tensors(m.meta) {
        name.clear();
        gguf::get_tensor_name(m.meta, i, name);
        n += ggml::nelements(ggml::get_tensor(m.ctx, name));
    }
    return n;
}

fn arch_from_name(name: const u8[:]) -> Arch {
    if name == "gemma3" { return Arch.Gemma3; }
    if name == "llama" { return Arch.Llama; }
    if name == "llama-embed" { return Arch.LlamaEmbed; }
    if name == "t5encoder" { return Arch.T5encoder; }
    if name == "tiny-voca" { return Arch.TinyVoca; }
    if name == "lfm2" { return Arch.Lfm2; }
    if name == "lfm3" { return Arch.Lfm3; }
    if name == "qwen2" { return Arch.Qwen2; }
    if name == "qwen3" { return Arch.Qwen3; }
    if name == "aion" { return Arch.Aion; }
    if name == "apertus" { return Arch.Apertus; }
    if name == "ergo" { return Arch.Ergo; }
    if name == "minicpm5_moe" { return Arch.Minicpm5Moe; }
    if name == "raon1" { return Arch.Raon1; }
    if name == "hy_v4_flash" { return Arch.HyV4Flash; }
    if name == "dream" { return Arch.Dream; }
    if name == "llada" { return Arch.Llada; }
    if name == "llada-moe" { return Arch.LladaMoe; }
    if name == "bert" { return Arch.Bert; }
    if name == "nomic-bert" { return Arch.NomicBert; }
    if name == "jina-bert-v2" { return Arch.JinaBertV2; }
    if name == "nomic-bert-moe" { return Arch.NomicBertMoe; }
    if name == "modern-bert" { return Arch.ModernBert; }
    if name == "jina-bert-v3" { return Arch.JinaBertV3; }
    if name == "neo-bert" { return Arch.NeoBert; }
    if name == "gemma-embedding" { return Arch.GemmaEmbedding; }
    if name == "gemma-embedding2" { return Arch.GemmaEmbedding2; }
    if name == "rnd1" { return Arch.Rnd1; }
    if name == "qwen3moe" { return Arch.Qwen3moe; }
    if name == "qwen2moe" { return Arch.Qwen2moe; }
    if name == "olmoe" { return Arch.Olmoe; }
    if name == "minimax-m2" { return Arch.MinimaxM2; }
    if name == "ricursive" { return Arch.Ricursive; }
    if name == "granite_swa" { return Arch.GraniteSwa; }
    if name == "gpt-oss" { return Arch.GptOss; }
    if name == "deci" { return Arch.Deci; }
    if name == "cohere2moe" { return Arch.Cohere2moe; }
    if name == "phimoe" { return Arch.Phimoe; }
    if name == "xverse" { return Arch.Xverse; }
    if name == "orion" { return Arch.Orion; }
    if name == "baichuan" { return Arch.Baichuan; }
    if name == "plamo" { return Arch.Plamo; }
    if name == "seed_oss" { return Arch.SeedOss; }
    if name == "command-r" { return Arch.CommandR; }
    if name == "talkie" { return Arch.Talkie; }
    if name == "codeshell" { return Arch.Codeshell; }
    if name == "jais2" { return Arch.Jais2; }
    if name == "falcon" { return Arch.Falcon; }
    if name == "hunyuan_vl" { return Arch.HunyuanVl; }
    if name == "paddleocr" { return Arch.Paddleocr; }
    if name == "lfm2moe" { return Arch.Lfm2moe; }
    if name == "ernie4_5-moe" { return Arch.Ernie4_5Moe; }
    if name == "dbrx" { return Arch.Dbrx; }
    if name == "grok" { return Arch.Grok; }
    if name == "qwen35" { return Arch.Qwen35; }
    if name == "qwen35moe" { return Arch.Qwen35moe; }
    if name == "qwen3next" { return Arch.Qwen3next; }
    if name == "hy_v3" { return Arch.HyV3; }
    if name == "domynedge" { return Arch.DomynEdge; }
    if name == "maion-coder" { return Arch.MaionCoder; }
    if name == "laguna" { return Arch.Laguna; }
    if name == "mellum" { return Arch.Mellum; }
    if name == "mimo2" { return Arch.Mimo2; }
    if name == "moshi" { return Arch.Moshi; }
    if name == "pockettts" { return Arch.Pockettts; }
    if name == "gemma2" { return Arch.Gemma2; }
    if name == "phi2" { return Arch.Phi2; }
    if name == "phi3" { return Arch.Phi3; }
    if name == "stablelm" { return Arch.Stablelm; }
    if name == "smollm3" { return Arch.Smollm3; }
    if name == "granite" { return Arch.Granite; }
    if name == "internlm2" { return Arch.Internlm2; }
    if name == "exaone" { return Arch.Exaone; }
    if name == "ernie4_5" { return Arch.Ernie4_5; }
    if name == "arcee" { return Arch.Arcee; }
    if name == "olmo2" { return Arch.Olmo2; }
    if name == "exaone4" { return Arch.Exaone4; }
    if name == "hunyuan-dense" { return Arch.HunyuanDense; }
    if name == "gpt2" { return Arch.Gpt2; }
    if name == "starcoder" { return Arch.Starcoder; }
    if name == "gptneox" { return Arch.Gptneox; }
    if name == "starcoder2" { return Arch.Starcoder2; }
    if name == "bloom" { return Arch.Bloom; }
    if name == "openelm" { return Arch.Openelm; }
    if name == "mistral3" { return Arch.Mistral3; }
    if name == "granitemoe" { return Arch.GraniteMoe; }
    if name == "smallthinker" { return Arch.Smallthinker; }
    if name == "gemma" { return Arch.Gemma; }
    if name == "olmo" { return Arch.Olmo; }
    if name == "qwen" { return Arch.Qwen; }
    if name == "refact" { return Arch.Refact; }
    if name == "mpt" { return Arch.Mpt; }
    if name == "jais" { return Arch.Jais; }
    if name == "nemotron" { return Arch.Nemotron; }
    if name == "maincoder" { return Arch.Maincoder; }
    if name == "nanbeige" { return Arch.Nanbeige; }
    if name == "bitnet" { return Arch.Bitnet; }
    if name == "chatglm" { return Arch.Chatglm; }
    if name == "mamba" { return Arch.Mamba; }
    if name == "mamba2" { return Arch.Mamba2; }
    if name == "falcon-h1" { return Arch.FalconH1; }
    if name == "granitehybrid" { return Arch.GraniteHybrid; }
    if name == "jamba" { return Arch.Jamba; }
    if name == "plamo2" { return Arch.Plamo2; }
    if name == "rwkv6" { return Arch.Rwkv6; }
    if name == "rwkv7" { return Arch.Rwkv7; }
    if name == "arwkv7" { return Arch.Arwkv7; }
    if name == "minicpm3" { return Arch.Minicpm3; }
    if name == "qwen2vl" { return Arch.Qwen2vl; }
    if name == "qwen3vl" { return Arch.Qwen3vl; }
    if name == "qwen3tts" { return Arch.Qwen3tts; }
    if name == "zaya1" { return Arch.Zaya1; }
    if name == "zonos3" { return Arch.Zonos3; }
    if name == "clover_moe" { return Arch.CloverMoe; }
    if name == "bailingmoe3" { return Arch.Bailingmoe3; }
    if name == "kimi-linear" { return Arch.KimiLinear; }
    if name == "kimi-k3" { return Arch.KimiK3; }
    if name == "minimax-01" { return Arch.Minimax01; }
    if name == "deepseek32" { return Arch.Deepseek32; }
    if name == "glm-dsa" { return Arch.GlmDsa; }
    if name == "mistral-large4" { return Arch.MistralLarge4; }
    if name == "dots3note" { return Arch.Dots3note; }
    if name == "hy_v4" { return Arch.HyV4; }
    if name == "kimi-k31" { return Arch.KimiK31; }
    if name == "xing4_0" { return Arch.Xing4_0; }
    if name == "inkling2" { return Arch.Inkling2; }
    if name == "metis16" { return Arch.Metis16; }
    if name == "minimax-m3" { return Arch.MinimaxM3; }
    if name == "glm5-next" { return Arch.Glm5Next; }
    if name == "qwen4exp" { return Arch.Qwen4exp; }
    if name == "deepseek4" { return Arch.Deepseek4; }
    if name == "deepseek41" { return Arch.Deepseek41; }
    if name == "qwen3vlmoe" { return Arch.Qwen3vlmoe; }
    if name == "deepseek" { return Arch.Deepseek; }
    if name == "dots1" { return Arch.Dots1; }
    if name == "bailingmoe" { return Arch.Bailingmoe; }
    if name == "bailingmoe2" { return Arch.Bailingmoe2; }
    if name == "arctic" { return Arch.Arctic; }
    if name == "hunyuan-moe" { return Arch.HunyuanMoe; }
    if name == "cogvlm" { return Arch.Cogvlm; }
    if name == "bienenelfe1" { return Arch.Bienenelfe1; }
    if name == "grovemoe" { return Arch.Grovemoe; }
    if name == "flint" { return Arch.Flint; }
    if name == "muse-glimmer" { return Arch.MuseGlimmer; }
    if name == "muse-spark" { return Arch.MuseSpark; }
    if name == "beam" { return Arch.Beam; }
    if name == "llama4" { return Arch.Llama4; }
    if name == "deepseek2" { return Arch.Deepseek2; }
    if name == "deepseek2-ocr" { return Arch.Deepseek2Ocr; }
    if name == "mistral4" { return Arch.Mistral4; }
    if name == "exaone-moe" { return Arch.ExaoneMoe; }
    if name == "maple" { return Arch.Maple; }
    if name == "nemotron_h" { return Arch.NemotronH; }
    if name == "nemotron_h_moe" { return Arch.NemotronHMoe; }
    if name == "afmoe" { return Arch.Afmoe; }
    if name == "gemma3n" { return Arch.Gemma3n; }
    if name == "gemma4" { return Arch.Gemma4; }
    if name == "t5" { return Arch.T5; }
    if name == "cohere_asr_v2" { return Arch.CohereAsrV2; }
    if name == "kokoro" { return Arch.Kokoro; }
    if name == "plm" { return Arch.Plm; }
    if name == "minicpm" { return Arch.Minicpm; }
    if name == "plamo3" { return Arch.Plamo3; }
    if name == "cohere2" { return Arch.Cohere2; }
    if name == "pangu-embedded" { return Arch.PanguEmbed; }
    if name == "limite" { return Arch.Limite; }
    if name == "hrm_text" { return Arch.HrmText; }
    if name == "spark2_5" { return Arch.Spark2_5; }
    if name == "k2-horizon" { return Arch.K2Horizon; }
    if name == "glm4" { return Arch.Glm4; }
    if name == "glm4moe" { return Arch.Glm4moe; }
    return Arch.Unknown;
}

// "<arch>.<key>"
fn akey(m: Model&, key: const u8[:]) -> u8[>..] { str(arch_name_of(m.hp.arch), ".", key) }

fn get_u32(m: Model&, key: const u8[:], v: u32&, required: bool = true) -> bool {
    let k = akey(m, key);
    let o = vocab::override_of(k, vocab::KvType.Int);
    if o >= 0 { v = vocab::kv_overrides[o].i as! u32; return true; }
    let id = vocab::key_of_type(m.meta, k, gguf::UINT32);
    if id < 0 {
        if required { abort(str("key not found in model: ", k)); }
        return false;
    }
    v = gguf::get_val_u32(m.meta, id);
    return true;
}

fn get_f32(m: Model&, key: const u8[:], v: f32&, required: bool = true) -> bool {
    let k = akey(m, key);
    let o = vocab::override_of(k, vocab::KvType.Float);
    if o >= 0 { v = vocab::kv_overrides[o].f as f32; return true; }
    let id = vocab::key_of_type(m.meta, k, gguf::FLOAT32);
    if id < 0 {
        if required { abort(str("key not found in model: ", k)); }
        return false;
    }
    v = gguf::get_val_f32(m.meta, id);
    return true;
}

fn get_str(m: Model&, key: const u8[:], out: u8[>..]&) -> bool {
    return vocab::get_str(m.meta, akey(m, key), out);
}

// A per-layer value given as one number or as an array of n (get_key_or_arr).
fn get_u32_or_arr(m: Model&, key: const u8[:], out: u32[..512]&, n: i64, required: bool = true) -> bool {
    let k = akey(m, key);
    let id = gguf::find_key(m.meta, k);
    if id < 0 {
        if required { abort(str("key not found in model: ", k)); }
        return false;
    }
    if gguf::get_kv_type(m.meta, id) == gguf::ARRAY {
        let at = gguf::get_arr_type(m.meta, id);
        guard at == gguf::UINT32 || at == gguf::INT32 else { abort(str("invalid array type for ", k)); }
        guard gguf::get_arr_n(m.meta, id) == n else { abort(str("array length ", gguf::get_arr_n(m.meta, id), " for key ", k, " != ", n)); }
        var vals: i32[>..] = [];
        vals.resize(n, 0);
        gguf::get_arr_i32(m.meta, id, vals);
        for i in n { out[i] = vals[i] as u32; }
        return true;
    }
    var v: u32 = 0;
    get_u32(m, key, v);
    for i in n { out[i] = v; }
    return true;
}

// An optional key of one flag per layer, an array of n (of bools, bytes or
// integers) or one value for all (get_key_or_arr into an array of bools).
fn get_bool_or_arr(m: Model&, key: const u8[:], out: bool[..512]&, n: i64) {
    let k = akey(m, key);
    let id = gguf::find_key(m.meta, k);
    guard id >= 0 else { return; }
    if gguf::get_kv_type(m.meta, id) != gguf::ARRAY {
        var v: u32 = 0;
        get_u32(m, key, v);
        for i in n { out[i] = v != 0; }
        return;
    }
    guard gguf::get_arr_n(m.meta, id) == n else { abort(str("key ", k, " has wrong array length; expected ", n, ", got ", gguf::get_arr_n(m.meta, id))); }
    let at = gguf::get_arr_type(m.meta, id);
    if at == gguf::UINT32 || at == gguf::INT32 {
        var vals: i32[>..] = [];
        vals.resize(n, 0);
        gguf::get_arr_i32(m.meta, id, vals);
        for i in n { out[i] = vals[i] != 0; }
    } else {
        var vals: u8[>..] = [];
        vals.resize(n, 0);
        gguf::get_arr_u8(m.meta, id, vals);
        for i in n { out[i] = vals[i] != 0; }
    }
}

fn load_hparams(m: Model&) {
    let hp .= m.hp;
    get_u32(m, "context_length", hp.n_ctx_train);
    get_u32(m, "embedding_length", hp.n_embd);
    get_u32(m, "embedding_length_out", hp.n_embd_out_key, false);
    get_u32(m, "block_count", hp.n_layer);
    guard hp.n_layer > 0 && hp.n_layer <= MAX_LAYERS else { abort("bad block_count"); }
    let n = hp.n_layer as i64;
    for i in n { hp.n_head.push(0); hp.n_head_kv.push(0); hp.n_ff.push(0); hp.is_swa.push(false); hp.is_recr.push(false); hp.kv_source.push(i); }
    get_u32_or_arr(m, "feed_forward_length", hp.n_ff, n, false);
    get_u32(m, "expert_count", hp.n_expert, false);
    {
        var pt: u32 = 0;
        if get_u32(m, "pooling_type", pt, false) { hp.pooling_type = pt; }
        vocab::get_bool(m.meta, akey(m, "attention.causal"), hp.causal_attn);
        vocab::get_bool(m.meta, akey(m, "classifier_free_guidance"), hp.classifier_free_guidance);
        var cpt: u32 = 0;
        if get_u32(m, "classifier.pooling_type", cpt, false) { hp.cls_pool_mean = cpt == 1; }
        var act: u8[>..] = [];
        if vocab::get_str(m.meta, akey(m, "classifier.activation"), act) {
            // LLM_CLS_ACT_TYPES_FROM_STRING
            hp.cls_act = if act == "gelu" { 1 } else if act == "silu" { 2 } else if act == "tanh" { 0 }
                         else { abort("unsupported classifier activation"); 0 };
        }
        let n_labels = arr_len(m, "classifier.output_labels");
        if n_labels > 0 { hp.n_cls_out = n_labels; }
    }
    {
        var used: u32[..512] = [];
        for i in n { used.push(0); }
        get_u32_or_arr(m, "expert_used_count", used, n, false);
        for u in used { if u != used[0] { abort("a number of experts per layer: not ported yet"); } }
        hp.n_expert_used = used[0];
    }
    get_u32(m, "expert_group_count", hp.n_expert_groups, false);
    get_u32(m, "expert_group_used_count", hp.n_group_used, false);
    get_u32_or_arr(m, "attention.head_count", hp.n_head, n, false);
    for i in n { hp.n_head_kv[i] = hp.n_head[i]; }
    get_u32_or_arr(m, "attention.head_count_kv", hp.n_head_kv, n, false);

    hp.n_ctx_orig_yarn = hp.n_ctx_train;
    get_u32(m, "rope.scaling.original_context_length", hp.n_ctx_orig_yarn, false);
    hp.rope_freq_base_train = 10000.0;
    get_f32(m, "rope.freq_base", hp.rope_freq_base_train, false);
    {
        var scaling: u8[>..] = [];
        if get_str(m, "rope.scaling.type", scaling) {
            guard scaling == "none" || scaling == "linear" || scaling == "yarn" || scaling == "longrope" else {
                abort(str("unknown rope scaling type: ", scaling));
            }
            hp.rope_scaling_yarn = scaling == "yarn";
            hp.rope_scaling_none = scaling == "none";
            hp.rope_scaling_longrope = scaling == "longrope";
        }
    }
    var ropescale: f32 = 0.0;
    if !get_f32(m, "rope.scaling.factor", ropescale, false) { get_f32(m, "rope.scale_linear", ropescale, false); }
    hp.rope_freq_scale_train = if ropescale == 0.0 { 1.0 } else { 1.0 / ropescale };
    get_f32(m, "rope.scaling.attn_factor", hp.rope_attn_factor, false);
    get_f32(m, "rope.scaling.alpha", hp.rope_scaling_alpha, false);

    if hp.n_head[0] > 0 {
        hp.n_embd_head_k = hp.n_embd / hp.n_head[0];
        get_u32(m, "attention.key_length", hp.n_embd_head_k, false);
        hp.n_embd_head_v = hp.n_embd / hp.n_head[0];
        get_u32(m, "attention.value_length", hp.n_embd_head_v, false);
        hp.n_rot = hp.n_embd_head_k;
        get_u32(m, "rope.dimension_count", hp.n_rot, false);
        if (hp.arch == Arch.Llama || hp.arch == Arch.Deci || hp.arch == Arch.Falcon || hp.arch == Arch.LlamaEmbed) && hp.n_rot != hp.n_embd_head_k {
            abort(str("invalid n_rot: ", hp.n_rot, ", expected ", hp.n_embd_head_k));
        }
        hp.n_embd_head_k_swa = hp.n_embd_head_k;
        hp.n_embd_head_v_swa = hp.n_embd_head_v;
        get_u32(m, "attention.key_length_swa", hp.n_embd_head_k_swa, false);
        get_u32(m, "attention.value_length_swa", hp.n_embd_head_v_swa, false);
        hp.n_rot_swa = hp.n_rot;
        get_u32(m, "rope.dimension_count_swa", hp.n_rot_swa, false);
    }

    match hp.arch {
        Gemma3 => load_hparams_gemma3(m),
        GemmaEmbedding => {
            // models/gemma-embedding.cpp: gemma3's, its window symmetric and its attention not causal
            load_hparams_gemma3(m);
            guard m.hp.n_swa > 0 else { abort("key not found in model: gemma-embedding.attention.sliding_window"); }
            m.hp.swa_type = Swa.Symmetric;
            m.hp.causal_attn = false;
            m.hp.f_attention_scale = 1.0 / sqrt(m.hp.n_embd_head_k as f32);
        },
        GemmaEmbedding2 => {
            // models/gemma-embedding2.cpp: gemma4's layers as an encoder
            let hp .= m.hp;
            hp.swa_type = Swa.Symmetric;
            load_swa_pattern(m, 6);
            hp.causal_attn = false;
            hp.f_attention_scale = 1.0;     // the q norm makes the scaling unnecessary
            get_f32(m, "rope.freq_base_swa", hp.rope_freq_base_train_swa, false);
            get_u32(m, "attention.sliding_window", hp.n_swa);
            get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
            get_u32(m, "embedding_length_per_layer_input", hp.n_embd_per_layer);
            if hp.n_embd_head_k != hp.n_embd_head_v { abort("EmbeddingGemma2 requires n_embd_head_k == n_embd_head_v"); }
            if hp.n_embd_head_k_swa != hp.n_embd_head_v_swa { abort("EmbeddingGemma2 requires n_embd_head_k_swa == n_embd_head_v_swa"); }
            hp.rope_type = ggml::ROPE_TYPE_NEOX;
        },
        Llama, LlamaEmbed => load_hparams_llama(m),
        Lfm2 => load_hparams_lfm2(m),
        Grok => {
            let hp .= m.hp;
            hp.yarn_beta_fast = 8.0;
            hp.f_logit_scale = 0.5773502691896257;
            hp.f_embedding_scale = 78.38367176906169;
            hp.f_attn_out_scale = 0.08838834764831845;
            hp.f_attn_logit_softcapping = 30.0;
            hp.f_final_logit_softcapping = 0.0;
            get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
            get_f32(m, "logit_scale", hp.f_logit_scale, false);
            get_f32(m, "embedding_scale", hp.f_embedding_scale, false);
            get_f32(m, "attention.output_scale", hp.f_attn_out_scale, false);
            get_f32(m, "attn_logit_softcapping", hp.f_attn_logit_softcapping, false);
            get_f32(m, "final_logit_softcapping", hp.f_final_logit_softcapping, false);
            get_f32(m, "rope.scaling.yarn_ext_factor", hp.yarn_ext_factor, false);
            get_f32(m, "rope.scaling.yarn_attn_factor", hp.yarn_attn_factor, false);
            get_f32(m, "rope.scaling.yarn_beta_fast", hp.yarn_beta_fast, false);
            get_f32(m, "rope.scaling.yarn_beta_slow", hp.yarn_beta_slow, false);
            hp.rope_type = ggml::ROPE_TYPE_NEOX;
        },
        Deepseek, Dots1, Bailingmoe, Bailingmoe2 => {
            let hp .= m.hp;
            if hp.arch == Arch.Bailingmoe2 {
                var n_nextn: u32 = 0;
                if get_u32(m, "nextn_predict_layers", n_nextn, false) && n_nextn > 0 { abort("bailingmoe2 MTP layers: not ported yet"); }
                get_u32(m, "expert_shared_feed_forward_length", hp.n_ff_shexp, false);
            }
            get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
            get_u32(m, "leading_dense_block_count", hp.n_layer_dense_lead, false);
            hp.n_ff_exp.clear();
            for i in hp.n_layer as i64 { hp.n_ff_exp.push(0); }
            get_u32_or_arr(m, "expert_feed_forward_length", hp.n_ff_exp, hp.n_layer);
            get_u32(m, "expert_shared_count", hp.n_expert_shared);
            get_f32(m, "expert_weights_scale", hp.expert_weights_scale, false);
            if hp.arch != Arch.Deepseek { vocab::get_bool(m.meta, akey(m, "expert_weights_norm"), hp.expert_weights_norm); }
            if hp.arch == Arch.Dots1 || hp.arch == Arch.Bailingmoe2 {
                var gating: u32 = 0;
                get_u32(m, "expert_gating_func", gating, hp.arch == Arch.Bailingmoe2);
                hp.expert_gating_func = gating_of(gating);
            }
            hp.rope_type = if hp.arch == Arch.Dots1 || hp.arch == Arch.Bailingmoe2 { ggml::ROPE_TYPE_NEOX } else { ggml::ROPE_TYPE_NORMAL };
        },
        Dbrx => {
            get_f32(m, "attention.layer_norm_epsilon", m.hp.f_norm_eps);
            get_f32(m, "attention.clamp_kqv", m.hp.f_clamp_kqv);
            m.hp.rope_type = ggml::ROPE_TYPE_NEOX;
        },
        Ernie4_5Moe => {
            // ernie4_5's loader
            if gguf::find_key(m.meta, akey(m, "rope.dimension_sections")) >= 0 { load_rope_sections(m); }
            get_f32(m, "attention.layer_norm_rms_epsilon", m.hp.f_norm_rms_eps);
            get_u32(m, "expert_shared_feed_forward_length", m.hp.n_ff_shexp, false);
            get_u32(m, "interleave_moe_layer_step", m.hp.n_moe_layer_step);
            get_u32(m, "leading_dense_block_count", m.hp.n_layer_dense_lead, false);
            m.hp.rope_type = ggml::ROPE_TYPE_NORMAL;
        },
        Lfm2moe => {
            get_u32(m, "shortconv.l_cache", m.hp.n_shortconv_l_cache);
            get_f32(m, "attention.layer_norm_rms_epsilon", m.hp.f_norm_rms_eps);
            get_u32(m, "leading_dense_block_count", m.hp.n_layer_dense_lead, false);
            var gating: u32 = 0;
            get_u32(m, "expert_gating_func", gating);
            m.hp.expert_gating_func = gating_of(gating);
            for il in m.hp.n_layer as i64 { m.hp.is_recr[il] = m.hp.n_head_kv[il] == 0; }
            m.hp.rope_type = ggml::ROPE_TYPE_NEOX;
        },
        Lfm3 => load_hparams_lfm3(m),
        Qwen2, Qwen3, Dream => load_hparams_qwen(m),
        Llada => load_hparams_llama(m),
        LladaMoe, Rnd1 => load_hparams_diffusion_moe(m),
        Bert, NomicBert, JinaBertV2, NomicBertMoe, JinaBertV3 => load_hparams_bert(m),
        ModernBert => load_hparams_modern_bert(m),
        NeoBert => {
            get_f32(m, "attention.layer_norm_rms_epsilon", m.hp.f_norm_rms_eps);
            m.hp.rope_type = ggml::ROPE_TYPE_NORMAL;
        },
        Aion => load_hparams_aion(m),
        Apertus => load_hparams_apertus(m),
        Ergo => load_hparams_ergo(m),
        Minicpm5Moe => load_hparams_minicpm5_moe(m),
        Raon1 => load_hparams_raon1(m),
        HyV4Flash => load_hparams_hy_v4_flash(m),
        Qwen35, Qwen35moe, Qwen3next => load_hparams_qwen35(m),
        Gemma2 => load_hparams_gemma2(m),
        Phi2, Stablelm => load_hparams_layernorm(m),
        Phi3, Phimoe => load_hparams_phi3(m),
        Xverse, Arctic => load_hparams_rms(m, ggml::ROPE_TYPE_NORMAL),
        Cohere2moe => {
            let hp .= m.hp;
            let found_norm = get_f32(m, "attention.layer_norm_epsilon", hp.f_norm_eps, false);
            let found_norm_rms = get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, false);
            if !found_norm && !found_norm_rms { abort("missing Cohere2 MoE norm epsilon"); }
            if !found_norm_rms { hp.f_norm_rms_eps = 0.0; }
            var n_nextn: u32 = 0;
            if get_u32(m, "nextn_predict_layers", n_nextn, false) && n_nextn > 0 { abort("cohere2moe MTP layers: not ported yet"); }
            get_u32(m, "attention.sliding_window", hp.n_swa);
            get_f32(m, "logit_scale", hp.f_logit_scale);
            get_u32(m, "leading_dense_block_count", hp.n_layer_dense_lead);
            hp.n_ff_exp.clear();
            for i in hp.n_layer as i64 { hp.n_ff_exp.push(0); }
            get_u32_or_arr(m, "expert_feed_forward_length", hp.n_ff_exp, hp.n_layer);
            get_u32(m, "expert_shared_feed_forward_length", hp.n_ff_shexp, false);
            get_u32(m, "expert_shared_count", hp.n_expert_shared, false);
            vocab::get_bool(m.meta, akey(m, "expert_weights_norm"), hp.expert_weights_norm);
            get_f32(m, "expert_weights_scale", hp.expert_weights_scale, false);
            var gating: u32 = 0;
            get_u32(m, "expert_gating_func", gating, false);
            hp.expert_gating_func = gating_of(gating);
            if hp.expert_gating_func == Gating.None { hp.expert_gating_func = Gating.Sigmoid; }
            hp.swa_type = Swa.Standard;
            load_swa_pattern(m, 4, true);
            hp.rope_pattern.clear();
            for il in hp.n_layer as i64 { hp.rope_pattern.push(hp.is_swa[il] || il < hp.n_layer_dense_lead); }
            hp.rope_freq_base_train_swa = hp.rope_freq_base_train;
            hp.rope_freq_scale_train_swa = hp.rope_freq_scale_train;
            get_f32(m, "rope.freq_base_swa", hp.rope_freq_base_train_swa, false);
            hp.rope_type = ggml::ROPE_TYPE_NORMAL;
        },
        Deci => {
            load_hparams_rms(m, ggml::ROPE_TYPE_NORMAL);
            // the layers without attention, with its output projection alone or without a
            // feed-forward (Nemotron's NAS), and longrope's factors, are not ported yet
            for il in m.hp.n_layer as i64 {
                if m.hp.n_head[il] == 0 || m.hp.n_head_kv[il] == 0 || m.hp.n_ff[il] == 0 {
                    abort("deci layers without attention or feed-forward: not ported yet");
                }
            }
            if m.hp.rope_scaling_longrope { abort("deci with longrope factors: not ported yet"); }
        },
        GptOss => {
            let hp .= m.hp;
            get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
            hp.n_ff_exp.clear();
            for i in hp.n_layer as i64 { hp.n_ff_exp.push(0); }
            get_u32_or_arr(m, "expert_feed_forward_length", hp.n_ff_exp, hp.n_layer);
            get_u32(m, "attention.sliding_window", hp.n_swa);
            hp.swa_type = Swa.Standard;
            load_swa_pattern(m, 2);
            hp.rope_freq_base_train_swa = hp.rope_freq_base_train;
            hp.rope_freq_scale_train_swa = hp.rope_freq_scale_train;
            get_f32(m, "rope.freq_base_swa", hp.rope_freq_base_train_swa, false);
            hp.rope_type = ggml::ROPE_TYPE_NEOX;
        },
        GraniteSwa => {
            let hp .= m.hp;
            get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
            get_f32(m, "logit_scale", hp.f_logit_scale);
            get_f32(m, "residual_scale", hp.f_residual_scale, false);
            get_f32(m, "embedding_scale", hp.f_embedding_scale, false);
            get_f32(m, "attention.scale", hp.f_attention_scale, false);
            let kp = akey(m, "attention.sliding_window_pattern");
            let ip = gguf::find_key(m.meta, kp);
            guard ip >= 0 && gguf::get_kv_type(m.meta, ip) == gguf::ARRAY else { abort(str("array key not found in model: ", kp)); }
            hp.swa_type = Swa.Standard;
            load_swa_pattern(m, 0);
            get_u32(m, "attention.sliding_window", hp.n_swa);
            // the deepstack mapping (Granite Vision), as granite's
            var vals: i32[>..] = [];
            let id = gguf::find_key(m.meta, akey(m, "deepstack_mapping"));
            if id >= 0 && gguf::get_kv_type(m.meta, id) == gguf::ARRAY {
                vals.resize(gguf::get_arr_n(m.meta, id), 0);
                gguf::get_arr_i32(m.meta, id, vals);
            }
            hp.deepstack_map.clear();
            for i in 512 { hp.deepstack_map.push(if i < vals.len { vals[i] } else { -1 }); }
            var unique: i32[>..] = [];
            for v in vals { if v >= 0 && !contains(unique, v) { unique.push(v); } }
            hp.n_deepstack_layers = unique.len as u32;
            for v in unique {
                if v > unique.len { abort(str("Invalid deepstack index: ", v, " > ", unique.len)); }
            }
            // the layers that rope: all, or as an array says
            hp.rope_pattern.clear();
            for i in hp.n_layer as i64 { hp.rope_pattern.push(true); }
            let ir = gguf::find_key(m.meta, akey(m, "attention.rope_pattern"));
            if ir >= 0 && gguf::get_kv_type(m.meta, ir) == gguf::ARRAY {
                var rp: i32[>..] = [];
                rp.resize(gguf::get_arr_n(m.meta, ir), 0);
                gguf::get_arr_i32(m.meta, ir, rp);
                for i in min(rp.len, hp.n_layer) { hp.rope_pattern[i] = rp[i] != 0; }
            }
            get_u32(m, "expert_shared_feed_forward_length", hp.n_ff_shexp, false);
            hp.rope_type = ggml::ROPE_TYPE_NORMAL;
        },
        Ricursive => {
            let hp .= m.hp;
            get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
            get_f32(m, "embedding_scale", hp.f_embedding_scale, false);
            hp.swiglu_clamp.clear();
            for i in hp.n_layer as i64 { hp.swiglu_clamp.push(0.0); }
            let kc = akey(m, "swiglu_clamp");
            let ic = gguf::find_key(m.meta, kc);
            if ic >= 0 {
                if gguf::get_kv_type(m.meta, ic) == gguf::ARRAY {
                    guard gguf::get_arr_n(m.meta, ic) == hp.n_layer else { abort(str("key ", kc, " has wrong array length")); }
                    gguf::get_arr_f32(m.meta, ic, hp.swiglu_clamp);
                } else {
                    var v: f32 = 0.0;
                    get_f32(m, "swiglu_clamp", v);
                    for i in hp.n_layer as i64 { hp.swiglu_clamp[i] = v; }
                }
            }
            for il in hp.n_layer as i64 {
                let v = hp.swiglu_clamp[il];
                if !(v >= 0.0 && v < 1.0 / 0.0) {
                    abort(str("ricursive: swiglu_clamp for layer ", il, " must be finite and non-negative, got ", v));
                }
            }
            if hp.n_embd_head_k != hp.n_embd_head_v { abort("ricursive: key_length and value_length must be equal"); }
            get_u32(m, "attention.sliding_window", hp.n_swa);
            if hp.n_swa == 0 { abort("ricursive: sliding_window must be > 0"); }
            hp.swa_type = Swa.Standard;
            let kp = akey(m, "attention.sliding_window_pattern");
            let ip = gguf::find_key(m.meta, kp);
            if ip >= 0 && gguf::get_kv_type(m.meta, ip) == gguf::ARRAY && gguf::get_arr_n(m.meta, ip) != hp.n_layer {
                abort(str("ricursive: sliding_window_pattern has ", gguf::get_arr_n(m.meta, ip), " entries, expected ", hp.n_layer));
            }
            load_swa_pattern(m, 5);
            var any = false;
            for il in hp.n_layer as i64 { if hp.is_swa[il] { any = true; } }
            if !any { abort("ricursive: no sliding window layer, the model would have no positional encoding"); }
            var pattern: u32[..512] = [];
            for il in hp.n_layer as i64 { pattern.push(if hp.is_swa[il] { 1 } else { 0 }); }
            get_u32_or_arr(m, "attention.rope_pattern", pattern, hp.n_layer, false);
            hp.rope_pattern.clear();
            for il in hp.n_layer as i64 {
                hp.rope_pattern.push(pattern[il] != 0);
                if hp.rope_pattern[il] != hp.is_swa[il] {
                    abort(str("ricursive: layer ", il, " has ", if hp.rope_pattern[il] { "RoPE" } else { "no RoPE" }, " but ",
                              if hp.is_swa[il] { "a sliding window" } else { "no sliding window" }));
                }
            }
            hp.rope_freq_base_train_swa = hp.rope_freq_base_train;
            hp.rope_freq_scale_train_swa = hp.rope_freq_scale_train;
            get_f32(m, "rope.freq_base_swa", hp.rope_freq_base_train_swa, false);
            hp.rope_type = ggml::ROPE_TYPE_NEOX;
        },
        Maple => {
            let hp .= m.hp;
            get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
            get_u32(m, "attention.sliding_window", hp.n_swa);
            hp.n_ff_exp.clear();
            for i in hp.n_layer as i64 { hp.n_ff_exp.push(0); }
            get_u32_or_arr(m, "expert_feed_forward_length", hp.n_ff_exp, hp.n_layer);
            let k = akey(m, "attention.sliding_window_pattern");
            let id = gguf::find_key(m.meta, k);
            guard id >= 0 && gguf::get_kv_type(m.meta, id) == gguf::ARRAY else { abort(str("array key not found in model: ", k)); }
            hp.swa_type = Swa.Standard;
            load_swa_pattern(m, 0);
            hp.rope_freq_base_train_swa = hp.rope_freq_base_train;
            hp.rope_freq_scale_train_swa = hp.rope_freq_scale_train;
            get_f32(m, "rope.freq_base_swa", hp.rope_freq_base_train_swa, false);
            get_f32_per_layer(m, "swiglu_clamp_exp", hp.swiglu_clamp_exp);
            hp.rope_type = ggml::ROPE_TYPE_NEOX;
        },
        ExaoneMoe => {
            let hp .= m.hp;
            var n_nextn: u32 = 0;
            if get_u32(m, "nextn_predict_layers", n_nextn, false) && n_nextn > 0 { abort("exaone-moe MTP layers: not ported yet"); }
            hp.n_swa = 128;
            hp.swa_type = Swa.Standard;
            load_swa_pattern(m, 4);
            hp.rope_pattern.clear();
            for i in hp.n_layer as i64 { hp.rope_pattern.push(hp.is_swa[i]); }
            hp.rope_freq_base_train_swa = hp.rope_freq_base_train;
            hp.rope_freq_scale_train_swa = hp.rope_freq_scale_train;
            get_f32(m, "rope.freq_base_swa", hp.rope_freq_base_train_swa, false);
            get_u32(m, "attention.sliding_window", hp.n_swa);
            get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
            get_u32(m, "expert_shared_count", hp.n_expert_shared, false);
            hp.n_ff_exp.clear();
            for i in hp.n_layer as i64 { hp.n_ff_exp.push(0); }
            get_u32_or_arr(m, "expert_feed_forward_length", hp.n_ff_exp, hp.n_layer);
            get_u32(m, "expert_shared_feed_forward_length", hp.n_ff_shexp, false);
            var gating: u32 = 0;
            get_u32(m, "expert_gating_func", gating);
            hp.expert_gating_func = gating_of(gating);
            get_f32(m, "expert_weights_scale", hp.expert_weights_scale, false);
            vocab::get_bool(m.meta, akey(m, "expert_weights_norm"), hp.expert_weights_norm);
            get_u32(m, "leading_dense_block_count", hp.n_layer_dense_lead, false);
            hp.rope_type = ggml::ROPE_TYPE_NEOX;
        },
        Deepseek2Ocr => {
            // deepseek2's without MLA
            let hp .= m.hp;
            get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
            get_u32(m, "leading_dense_block_count", hp.n_layer_dense_lead, false);
            hp.n_ff_exp.clear();
            for i in hp.n_layer as i64 { hp.n_ff_exp.push(0); }
            get_u32_or_arr(m, "expert_feed_forward_length", hp.n_ff_exp, hp.n_layer);
            get_u32(m, "expert_shared_count", hp.n_expert_shared);
            get_f32(m, "expert_weights_scale", hp.expert_weights_scale, false);
            vocab::get_bool(m.meta, akey(m, "expert_weights_norm"), hp.expert_weights_norm);
            var gating: u32 = 0;
            get_u32(m, "expert_gating_func", gating, false);
            hp.expert_gating_func = gating_of(gating);
            if hp.expert_gating_func == Gating.None { hp.expert_gating_func = Gating.Softmax; }
            hp.rope_type = ggml::ROPE_TYPE_NORMAL;
        },
        Deepseek2, Mistral4 => {
            // mistral4 reuses deepseek2's loader and graph
            let hp .= m.hp;
            var n_vocab: u32 = 0;
            if !get_u32(m, "vocab_size", n_vocab, false) {
                let it = gguf::find_key(m.meta, "tokenizer.ggml.tokens");
                if it >= 0 { n_vocab = gguf::get_arr_n(m.meta, it) as u32; }
            }
            let is_lite = hp.n_layer == 27 || hp.n_layer == 26 || (hp.n_layer == 48 && n_vocab == 128256);
            get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
            get_u32(m, "leading_dense_block_count", hp.n_layer_dense_lead, false);
            if !is_lite { get_u32(m, "attention.q_lora_rank", hp.n_lora_q); }
            get_u32(m, "attention.kv_lora_rank", hp.n_lora_kv);
            get_u32(m, "attention.key_length_mla", hp.n_embd_head_k_mla, false);
            get_u32(m, "attention.value_length_mla", hp.n_embd_head_v_mla, false);
            hp.n_ff_exp.clear();
            for i in hp.n_layer as i64 { hp.n_ff_exp.push(0); }
            get_u32_or_arr(m, "expert_feed_forward_length", hp.n_ff_exp, hp.n_layer);
            get_u32(m, "expert_shared_count", hp.n_expert_shared);
            get_f32(m, "expert_weights_scale", hp.expert_weights_scale, false);
            vocab::get_bool(m.meta, akey(m, "expert_weights_norm"), hp.expert_weights_norm);
            var gating: u32 = 0;
            get_u32(m, "expert_gating_func", gating, false);
            hp.expert_gating_func = gating_of(gating);
            if hp.expert_gating_func == Gating.None {
                hp.expert_gating_func = if (hp.n_layer == 47 || hp.n_layer == 48) && n_vocab == 154880 { Gating.Sigmoid } else { Gating.Softmax };
            }
            if get_f32(m, "rope.scaling.yarn_log_multiplier", hp.rope_yarn_log_mul, false) { hp.rope_yarn_log_mul /= 0.1; }
            get_f32(m, "attention.temperature_scale", hp.f_attn_temp_scale, false);
            get_u32(m, "attention.temperature_length", hp.n_attn_temp_floor_scale, false);
            hp.f_attn_temp_offset = 0.0;
            var n_nextn: u32 = 0;
            if get_u32(m, "nextn_predict_layers", n_nextn, false) && n_nextn > 0 { abort(str(arch_name_of(hp.arch), " MTP layers: not ported yet")); }
            if !is_mla(hp) { abort(str(arch_name_of(hp.arch), " without MLA (attn_kv_b): not ported yet")); }
            hp.rope_type = ggml::ROPE_TYPE_NORMAL;
        },
        Llama4 => {
            let hp .= m.hp;
            get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
            hp.n_ff_exp.clear();
            for i in hp.n_layer as i64 { hp.n_ff_exp.push(0); }
            get_u32_or_arr(m, "expert_feed_forward_length", hp.n_ff_exp, hp.n_layer);
            get_u32(m, "interleave_moe_layer_step", hp.n_moe_layer_step);
            hp.n_no_rope_layer_step = 4;
            let found_swa = get_u32(m, "attention.sliding_window", hp.n_swa, false);
            if found_swa && hp.n_swa == 0 {
                hp.swa_type = Swa.None;
                hp.n_no_rope_layer_step = 0;    // always use rope
            } else {
                // chunked attention: 3 chunked layers, 1 full
                hp.swa_type = Swa.Chunked;
                hp.n_swa = 8192;
                hp.n_attn_temp_floor_scale = 8192;
                hp.f_attn_temp_scale = 0.1;
                hp.f_attn_temp_offset = 1.0;
                load_swa_pattern(m, 4);
                hp.rope_freq_base_train_swa = hp.rope_freq_base_train;
                hp.rope_freq_scale_train_swa = hp.rope_freq_scale_train;
                get_f32(m, "rope.freq_base_swa", hp.rope_freq_base_train_swa, false);
            }
            hp.rope_pattern.clear();
            for il in hp.n_layer as i64 { hp.rope_pattern.push(hp.n_no_rope_layer_step == 0 || (il + 1) % hp.n_no_rope_layer_step != 0); }
            get_bool_or_arr(m, "attention.rope_pattern", hp.rope_pattern, hp.n_layer);
            hp.use_kq_norm = hp.n_expert != 128;     // not the 17B with 128 experts
            hp.rope_type = ggml::ROPE_TYPE_NORMAL;
        },
        Beam => {
            let hp .= m.hp;
            get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
            get_u32(m, "leading_dense_block_count", hp.n_layer_dense_lead);
            hp.n_ff_exp.clear();
            for i in hp.n_layer as i64 { hp.n_ff_exp.push(0); }
            get_u32_or_arr(m, "expert_feed_forward_length", hp.n_ff_exp, hp.n_layer);
            var gating: u32 = 0;
            get_u32(m, "expert_gating_func", gating, false);
            hp.expert_gating_func = gating_of(gating);
            get_f32(m, "expert_weights_scale", hp.expert_weights_scale);
            if !vocab::get_bool(m.meta, akey(m, "expert_weights_norm"), hp.expert_weights_norm) {
                abort(str("key not found in model: ", akey(m, "expert_weights_norm")));
            }
            hp.f_final_logit_softcapping = 0.0;     // absent key: no softcap
            get_f32(m, "final_logit_softcapping", hp.f_final_logit_softcapping, false);
            if hp.expert_gating_func == Gating.None { hp.expert_gating_func = Gating.Sigmoid; }
            if hp.n_layer_dense_lead > hp.n_layer { abort("beam: leading_dense_block_count exceeds the layer count"); }
            get_u32(m, "attention.sliding_window", hp.n_swa);
            let kp = akey(m, "attention.sliding_window_pattern");
            let ip = gguf::find_key(m.meta, kp);
            guard ip >= 0 && gguf::get_kv_type(m.meta, ip) == gguf::ARRAY else { abort(str("array key not found in model: ", kp)); }
            if hp.n_swa == 0 || gguf::get_arr_n(m.meta, ip) != hp.n_layer {
                abort("beam: requires a positive sliding window and a sliding window pattern for each layer");
            }
            hp.swa_type = Swa.Standard;
            load_swa_pattern(m, 0);
            var any = false;
            for il in hp.n_layer as i64 { if hp.is_swa[il] { any = true; } }
            if !any { abort("beam: sliding window pattern has no sliding window layer"); }
            hp.rope_freq_base_train_swa = hp.rope_freq_base_train;
            hp.rope_freq_scale_train_swa = hp.rope_freq_scale_train;
            get_f32(m, "rope.freq_base_swa", hp.rope_freq_base_train_swa, false);
            hp.f_attn_temp_scale = 0.1;
            var length: u32 = 2048;
            get_f32(m, "attention.temperature_scale", hp.f_attn_temp_scale, false);
            get_u32(m, "attention.temperature_length", length, false);
            if hp.f_attn_temp_scale == 0.0 { abort("beam: attention.temperature_scale must be nonzero"); }
            if length == 0 { abort("beam: attention.temperature_length must be positive"); }
            hp.n_attn_temp_floor_scale = length;
            hp.f_attn_temp_offset = 1.0;
            hp.attn_temp_pow = true;
            hp.rope_type = ggml::ROPE_TYPE_NEOX;
        },
        MuseSpark => {
            let hp .= m.hp;
            get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
            get_f32(m, "post_norm_epsilon", hp.f_post_norm_eps);
            get_u32(m, "attention.sliding_window", hp.n_swa);
            get_f32(m, "rope.freq_base_swa", hp.rope_freq_base_train_swa);
            get_f32(m, "final_logit_softcapping", hp.f_final_logit_softcapping);
            get_f32(m, "logit_scale", hp.f_logit_scale);
            get_u32(m, "moe_latent_size", hp.moe_latent_size);
            get_f32(m, "expert_weights_scale", hp.expert_weights_scale);
            var gating: u32 = 0;
            get_u32(m, "expert_gating_func", gating);
            hp.expert_gating_func = gating_of(gating);
            if !vocab::get_bool(m.meta, akey(m, "expert_weights_norm"), hp.expert_weights_norm) {
                abort(str("key not found in model: ", akey(m, "expert_weights_norm")));
            }
            let kp = akey(m, "attention.sliding_window_pattern");
            let ip = gguf::find_key(m.meta, kp);
            guard ip >= 0 && gguf::get_kv_type(m.meta, ip) == gguf::ARRAY else { abort(str("array key not found in model: ", kp)); }
            hp.swa_type = Swa.Standard;
            load_swa_pattern(m, 0);
            hp.rope_type = ggml::ROPE_TYPE_NORMAL;
        },
        MuseGlimmer => {
            let hp .= m.hp;
            get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
            get_u32(m, "attention.sliding_window", hp.n_swa);
            get_f32(m, "final_logit_softcapping", hp.f_final_logit_softcapping, false);
            get_f32(m, "logit_scale", hp.f_logit_scale);
            hp.rope_freq_base_train_swa = hp.rope_freq_base_train;
            get_f32(m, "rope.freq_base_swa", hp.rope_freq_base_train_swa, false);
            hp.swa_type = Swa.Standard;
            load_swa_pattern(m, 4);
            hp.rope_type = ggml::ROPE_TYPE_NORMAL;
        },
        Flint => {
            let hp .= m.hp;
            get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
            get_u32(m, "leading_dense_block_count", hp.n_layer_dense_lead);
            hp.n_ff_exp.clear();
            for i in hp.n_layer as i64 { hp.n_ff_exp.push(0); }
            get_u32_or_arr(m, "expert_feed_forward_length", hp.n_ff_exp, hp.n_layer);
            get_u32(m, "expert_shared_count", hp.n_expert_shared);
            get_f32(m, "expert_weights_scale", hp.expert_weights_scale, false);
            if !vocab::get_bool(m.meta, akey(m, "expert_weights_norm"), hp.expert_weights_norm) {
                abort(str("key not found in model: ", akey(m, "expert_weights_norm")));
            }
            var gating: u32 = 0;
            get_u32(m, "expert_gating_func", gating);
            hp.expert_gating_func = gating_of(gating);
            get_u32(m, "expert_shared_feed_forward_length", hp.n_ff_shexp);
            // the sliding windows and the layers that rope, each an array
            for key in ["attention.sliding_window_pattern", "attention.rope_pattern"] {
                let id = gguf::find_key(m.meta, akey(m, key));
                guard id >= 0 && gguf::get_kv_type(m.meta, id) == gguf::ARRAY else { abort(str("array key not found in model: ", akey(m, key))); }
            }
            load_swa_pattern(m, 0);
            load_rope_pattern(m);
            get_u32(m, "attention.sliding_window", hp.n_swa);
            hp.swa_type = Swa.Standard;
            hp.rope_freq_base_train_swa = hp.rope_freq_base_train;
            hp.rope_freq_scale_train_swa = hp.rope_freq_scale_train;
            hp.rope_type = ggml::ROPE_TYPE_NEOX;
        },
        Mimo2 => {
            // the NextN (MTP) layers at the end are not run, nor loaded
            let hp .= m.hp;
            get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
            var n_nextn: u32 = 0;
            get_u32(m, "nextn_predict_layers", n_nextn, false);
            assert(n_nextn <= hp.n_layer);
            hp.n_layer -= n_nextn;
            hp.swa_type = Swa.Standard;
            hp.n_ff_exp.clear();
            for i in hp.n_layer as i64 + n_nextn { hp.n_ff_exp.push(0); }
            get_u32_or_arr(m, "expert_feed_forward_length", hp.n_ff_exp, hp.n_layer as i64 + n_nextn);
            get_u32(m, "attention.sliding_window", hp.n_swa);
            get_f32(m, "rope.freq_base_swa", hp.rope_freq_base_train_swa, false);
            let id = gguf::find_key(m.meta, akey(m, "attention.sliding_window_pattern"));
            guard id >= 0 && gguf::get_kv_type(m.meta, id) == gguf::ARRAY else { abort(str("array key not found in model: ", akey(m, "attention.sliding_window_pattern"))); }
            load_swa_pattern(m, 0);
            var value_scale: f32 = 0.0;
            if get_f32(m, "attention.value_scale", value_scale, false) && value_scale != 1.0 { hp.f_attn_value_scale = value_scale; }
            hp.rope_type = ggml::ROPE_TYPE_NEOX;
        },
        Mellum => {
            // the NextN (MTP) layers at the end are not run, nor loaded
            let hp .= m.hp;
            get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
            var n_nextn: u32 = 0;
            get_u32(m, "nextn_predict_layers", n_nextn, false);
            assert(n_nextn <= hp.n_layer);
            hp.n_layer -= n_nextn;
            hp.n_ff_exp.clear();
            for i in hp.n_layer as i64 + n_nextn { hp.n_ff_exp.push(0); }
            get_u32_or_arr(m, "expert_feed_forward_length", hp.n_ff_exp, hp.n_layer as i64 + n_nextn);
            get_u32(m, "attention.sliding_window", hp.n_swa, false);
            hp.expert_weights_norm = true;
            vocab::get_bool(m.meta, akey(m, "expert_weights_norm"), hp.expert_weights_norm);
            var gating: u32 = 1;      // softmax
            get_u32(m, "expert_gating_func", gating, false);
            hp.expert_gating_func = gating_of(gating);
            if hp.n_swa > 0 {
                hp.swa_type = Swa.Standard;
                load_swa_pattern(m, 4);
                // the sliding-window layers rope without YaRN (get_rope_params too)
                hp.rope_freq_base_train_swa = hp.rope_freq_base_train;
                hp.rope_freq_scale_train_swa = 1.0;
                get_f32(m, "rope.freq_base_swa", hp.rope_freq_base_train_swa, false);
            } else {
                hp.swa_type = Swa.None;
            }
            hp.rope_type = ggml::ROPE_TYPE_NEOX;
        },
        Laguna => {
            let hp .= m.hp;
            get_f32(m, "rope.scaling.yarn_beta_fast", hp.yarn_beta_fast, false);
            get_f32(m, "rope.scaling.yarn_beta_slow", hp.yarn_beta_slow, false);
            get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
            get_u32(m, "leading_dense_block_count", hp.n_layer_dense_lead);
            hp.n_ff_exp.clear();
            for i in hp.n_layer as i64 { hp.n_ff_exp.push(0); }
            get_u32_or_arr(m, "expert_feed_forward_length", hp.n_ff_exp, hp.n_layer);
            var gating: u32 = 0;
            get_u32(m, "expert_gating_func", gating, false);
            // a sigmoid router by default
            hp.expert_gating_func = if gating == 0 { Gating.Sigmoid } else { gating_of(gating) };
            get_f32(m, "expert_weights_scale", hp.expert_weights_scale, false);
            vocab::get_bool(m.meta, akey(m, "expert_weights_norm"), hp.expert_weights_norm);
            hp.n_expert_shared = 1;
            get_u32(m, "expert_shared_count", hp.n_expert_shared, false);
            get_u32(m, "expert_shared_feed_forward_length", hp.n_ff_shexp, false);
            if hp.n_ff_shexp == 0 { hp.n_ff_shexp = hp.n_ff_exp[0] * hp.n_expert_shared; }
            hp.n_swa = 0;
            get_u32(m, "attention.sliding_window", hp.n_swa, false);
            if hp.n_swa > 0 {
                hp.swa_type = Swa.Standard;
                load_swa_pattern(m, 4, true);       // full layers at il % 4 == 0
                // the sliding-window layers rope without YaRN's scaling (get_rope_params too)
                hp.rope_freq_base_train_swa = hp.rope_freq_base_train;
                hp.rope_freq_scale_train_swa = 1.0;
                get_f32(m, "rope.freq_base_swa", hp.rope_freq_base_train_swa, false);
            }
            hp.rope_type = ggml::ROPE_TYPE_NEOX;
        },
        Pockettts => {
            get_f32(m, "attention.layer_norm_epsilon", m.hp.f_norm_eps);
            m.hp.rope_type = ggml::ROPE_TYPE_NORMAL;
        },
        Moshi => {
            // every layer's window, kept by the one cache (context::init)
            let hp .= m.hp;
            get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
            get_u32(m, "attention.sliding_window", hp.n_swa);
            hp.rope_type = ggml::ROPE_TYPE_NORMAL;
        },
        MaionCoder => {
            let hp .= m.hp;
            get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
            hp.n_ff_exp.clear();
            for i in hp.n_layer as i64 { hp.n_ff_exp.push(0); }
            get_u32_or_arr(m, "expert_feed_forward_length", hp.n_ff_exp, hp.n_layer);
            get_u32(m, "interleave_moe_layer_step", hp.n_moe_layer_step);
            get_u32(m, "moe_latent_size", hp.moe_latent_size);
            if hp.n_moe_layer_step == 0 || hp.moe_latent_size == 0 || hp.n_expert == 0 {
                abort("maion-coder requires a positive MoE layer step, latent size and expert count");
            }
            get_u32(m, "attention.sliding_window", hp.n_swa);
            let id = gguf::find_key(m.meta, akey(m, "attention.sliding_window_pattern"));
            if hp.n_swa == 0 || id < 0 || gguf::get_kv_type(m.meta, id) != gguf::ARRAY || gguf::get_arr_n(m.meta, id) != hp.n_layer {
                abort("maion-coder requires a positive sliding window and a sliding window pattern for each layer");
            }
            load_swa_pattern(m, 0);
            // rope on the sliding-window layers alone
            hp.rope_pattern.clear();
            for i in hp.n_layer as i64 { hp.rope_pattern.push(hp.is_swa[i]); }
            hp.swa_type = Swa.Standard;
            hp.rope_freq_base_train_swa = hp.rope_freq_base_train;
            hp.rope_freq_scale_train_swa = hp.rope_freq_scale_train;
            hp.rope_type = ggml::ROPE_TYPE_NEOX;
        },
        DomynEdge => {
            let hp .= m.hp;
            get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
            get_u32(m, "attention.sliding_window", hp.n_swa);
            // required: the base loader defaults it to n_rot
            get_u32(m, "rope.dimension_count_swa", hp.n_rot_swa);
            if hp.n_rot_swa > hp.n_embd_head_k_swa { abort(str("invalid n_rot_swa: ", hp.n_rot_swa, ", max ", hp.n_embd_head_k_swa)); }
            hp.swa_type = Swa.Standard;
            for key in ["attention.sliding_window_pattern", "attention.rope_pattern"] {
                let id = gguf::find_key(m.meta, akey(m, key));
                guard id >= 0 && gguf::get_kv_type(m.meta, id) == gguf::ARRAY else { abort(str("array key not found in model: ", akey(m, key))); }
            }
            load_swa_pattern(m, 0);
            load_rope_pattern(m);
            hp.rope_freq_base_train_swa = hp.rope_freq_base_train;
            hp.rope_freq_scale_train_swa = hp.rope_freq_scale_train;
            hp.rope_type = ggml::ROPE_TYPE_NEOX;
        },
        HyV3 => {
            // the NextN (MTP) layers at the end are not run, nor loaded
            let hp .= m.hp;
            get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
            var n_nextn: u32 = 0;
            get_u32(m, "nextn_predict_layers", n_nextn, false);
            assert(n_nextn <= hp.n_layer);
            hp.n_layer -= n_nextn;
            hp.n_ff_exp.clear();
            for i in hp.n_layer as i64 + n_nextn { hp.n_ff_exp.push(0); }
            get_u32_or_arr(m, "expert_feed_forward_length", hp.n_ff_exp, hp.n_layer as i64 + n_nextn);
            get_u32(m, "expert_shared_feed_forward_length", hp.n_ff_shexp, false);
            var gating: u32 = 0;
            get_u32(m, "expert_gating_func", gating, false);
            // a sigmoid router by default
            hp.expert_gating_func = if gating == 0 { Gating.Sigmoid } else { gating_of(gating) };
            get_f32(m, "expert_weights_scale", hp.expert_weights_scale, false);
            vocab::get_bool(m.meta, akey(m, "expert_weights_norm"), hp.expert_weights_norm);
            hp.rope_type = ggml::ROPE_TYPE_NEOX;
        },
        Grovemoe => {
            let hp .= m.hp;
            hp.n_ff_exp.clear();
            for i in hp.n_layer as i64 { hp.n_ff_exp.push(0); }
            get_u32_or_arr(m, "expert_feed_forward_length", hp.n_ff_exp, hp.n_layer);
            get_u32(m, "expert_chunk_feed_forward_length", hp.n_ff_chexp, false);
            get_f32(m, "expert_group_scale", hp.expert_group_scale);
            get_u32(m, "experts_per_group", hp.n_group_experts);
            get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
            hp.rope_type = ggml::ROPE_TYPE_NEOX;
        },
        Bienenelfe1 => {
            let hp .= m.hp;
            get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
            hp.n_ff_exp.clear();
            for i in hp.n_layer as i64 { hp.n_ff_exp.push(0); }
            get_u32_or_arr(m, "expert_feed_forward_length", hp.n_ff_exp, hp.n_layer);
            get_u32(m, "expert_shared_count", hp.n_expert_shared);
            get_u32(m, "expert_shared_feed_forward_length", hp.n_ff_shexp);
            if !vocab::get_bool(m.meta, akey(m, "expert_weights_norm"), hp.expert_weights_norm) {
                abort(str("key not found in model: ", akey(m, "expert_weights_norm")));
            }
            var gating: u32 = 0;
            get_u32(m, "expert_gating_func", gating);
            hp.expert_gating_func = gating_of(gating);
            get_u32(m, "attention.sliding_window", hp.n_swa);
            if hp.n_swa == 0 || hp.n_expert_shared != 1 || hp.n_ff_shexp == 0 {
                abort("Bienenelfe-1: invalid sliding window or shared expert configuration");
            }
            hp.swa_type = Swa.Standard;
            let k = akey(m, "attention.sliding_window_pattern");
            let id = gguf::find_key(m.meta, k);
            guard id >= 0 && gguf::get_kv_type(m.meta, id) == gguf::ARRAY else { abort(str("array key not found in model: ", k)); }
            load_swa_pattern(m, 0);
            hp.rope_freq_base_train_swa = hp.rope_freq_base_train;
            hp.rope_freq_scale_train_swa = hp.rope_freq_scale_train;
            hp.rope_type = ggml::ROPE_TYPE_NEOX;
        },
        HunyuanMoe => {
            get_u32(m, "expert_shared_feed_forward_length", m.hp.n_ff_shexp, false);
            load_hparams_rms(m, ggml::ROPE_TYPE_NEOX);
        },
        Plamo, SeedOss, Cogvlm => load_hparams_rms(m, ggml::ROPE_TYPE_NEOX),
        CommandR => {
            get_f32(m, "logit_scale", m.hp.f_logit_scale, false);
            get_f32(m, "attention.layer_norm_epsilon", m.hp.f_norm_eps);
            m.hp.rope_type = ggml::ROPE_TYPE_NORMAL;
        },
        Talkie => {
            load_hparams_rms(m, ggml::ROPE_TYPE_NEOX);
            get_f32(m, "logit_scale", m.hp.f_logit_scale);
        },
        Codeshell, Jais2, Falcon => {
            get_f32(m, "attention.layer_norm_epsilon", m.hp.f_norm_eps);
            m.hp.rope_type = ggml::ROPE_TYPE_NEOX;
        },
        Orion => {
            get_f32(m, "attention.layer_norm_epsilon", m.hp.f_norm_eps);
            m.hp.rope_type = ggml::ROPE_TYPE_NEOX;
        },
        Baichuan => {
            load_hparams_rms(m, ggml::ROPE_TYPE_NORMAL);
            // the 13B (40 layers) uses ALiBi; only the 7B (32) ropes (context::has_rope)
            if m.hp.n_layer == 40 { m.hp.f_max_alibi_bias = 8.0; }
        },
        Smollm3 => load_hparams_smollm3(m),
        Granite => load_hparams_granite(m),
        Internlm2, Ernie4_5, Arcee => load_hparams_rms(m, ggml::ROPE_TYPE_NORMAL),
        Exaone => load_hparams_rms(m, ggml::ROPE_TYPE_NEOX),
        Olmo2 => load_hparams_olmo2(m),
        Exaone4 => load_hparams_exaone4(m),
        HunyuanDense, HunyuanVl => load_hparams_hunyuan_dense(m),
        Paddleocr => {
            // ernie4_5's loader, with M-RoPE
            if gguf::find_key(m.meta, akey(m, "rope.dimension_sections")) >= 0 { load_rope_sections(m); }
            load_hparams_rms(m, ggml::ROPE_TYPE_MROPE);
        },
        Gpt2, Starcoder, Gptneox, Starcoder2, Bloom => load_hparams_classic(m),
        Openelm => load_hparams_rms(m, ggml::ROPE_TYPE_NEOX),
        Mistral3 => load_hparams_mistral3(m),
        GraniteMoe => load_hparams_granite(m),
        Smallthinker => load_hparams_smallthinker(m),
        Gemma, Qwen => load_hparams_rms(m, ggml::ROPE_TYPE_NEOX),
        Refact => load_hparams_refact(m),
        Olmo, Mpt, Jais, Nemotron => load_hparams_classic(m),
        Maincoder, Chatglm => load_hparams_rms(m, ggml::ROPE_TYPE_NORMAL),
        Bitnet => load_hparams_rms(m, ggml::ROPE_TYPE_NEOX),
        Nanbeige => load_hparams_nanbeige(m),
        Mamba, Mamba2 => load_hparams_mamba(m),
        FalconH1 => load_hparams_falcon_h1(m),
        GraniteHybrid => load_hparams_granite_hybrid(m),
        Jamba => load_hparams_jamba(m),
        Plamo2 => load_hparams_plamo2(m),
        Rwkv6, Rwkv7, Arwkv7 => load_hparams_rwkv(m),
        Minicpm3 => load_hparams_minicpm3(m),
        Plm => load_hparams_plm(m),
        Qwen2vl, Qwen3vl, Qwen3vlmoe, Qwen3tts => load_hparams_qwenvl(m),
        MinimaxM3 => {
            let hp .= m.hp;
            get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
            get_u32(m, "leading_dense_block_count", hp.n_layer_dense_lead, false);
            hp.n_ff_exp.clear();
            for i in hp.n_layer as i64 { hp.n_ff_exp.push(0); }
            get_u32_or_arr(m, "expert_feed_forward_length", hp.n_ff_exp, hp.n_layer);
            get_u32(m, "expert_shared_count", hp.n_expert_shared);
            get_f32(m, "expert_weights_scale", hp.expert_weights_scale, false);
            vocab::get_bool(m.meta, akey(m, "expert_weights_norm"), hp.expert_weights_norm);
            var gating: u32 = 0;
            get_u32(m, "expert_gating_func", gating);
            hp.expert_gating_func = gating_of(gating);
            get_u32(m, "attention.indexer.head_count", hp.indexer_n_head);
            get_u32(m, "attention.indexer.key_length", hp.indexer_head_size);
            get_u32(m, "attention.indexer.top_k", hp.indexer_top_k);
            get_u32(m, "attention.indexer.block_size", hp.indexer_block_size);
            get_u32(m, "attention.indexer.local_blocks", hp.indexer_local_blocks);
            // GGUFs without the indexer's types: the leading dense layers have none
            var types: u32[..512] = [];
            for il in hp.n_layer as i64 { types.push(if il >= hp.n_layer_dense_lead { 1 } else { 0 }); }
            get_u32_or_arr(m, "attention.indexer.types", types, hp.n_layer, false);
            hp.indexer_full.clear();
            for il in hp.n_layer as i64 { hp.indexer_full.push(types[il] != 0); }
            if hp.indexer_block_size == 0 { abort("minimax-m3: indexer block size 0"); }
            hp.rope_type = ggml::ROPE_TYPE_NEOX;
        },
        Glm5Next => {
            let hp .= m.hp;
            get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
            hp.f_norm_eps = 1e-5;       // the indexer keys' LayerNorm
            get_f32(m, "attention.layer_norm_epsilon", hp.f_norm_eps, false);
            get_u32(m, "attention.key_length_mla", hp.n_embd_head_k_mla);
            get_u32(m, "attention.value_length_mla", hp.n_embd_head_v_mla);
            get_u32(m, "attention.q_lora_rank", hp.n_lora_q);
            get_u32(m, "attention.kv_lora_rank", hp.n_lora_kv);
            get_u32(m, "ssm.conv_kernel", hp.ssm_d_conv);
            get_u32(m, "kda.head_dim", hp.n_embd_head_kda);
            hp.kda_gate_lower_bound = -1.0 / 0.0;
            get_f32(m, "kda.gate_lower_bound", hp.kda_gate_lower_bound, false);
            for il in hp.n_layer as i64 { hp.is_recr[il] = hp.n_head_kv[il] == 0; }
            hp.n_ff_exp.clear();
            for i in hp.n_layer as i64 { hp.n_ff_exp.push(0); }
            get_u32_or_arr(m, "expert_feed_forward_length", hp.n_ff_exp, hp.n_layer);
            get_u32(m, "expert_shared_count", hp.n_expert_shared);
            get_u32(m, "leading_dense_block_count", hp.n_layer_dense_lead, false);
            get_f32(m, "expert_weights_scale", hp.expert_weights_scale, false);
            vocab::get_bool(m.meta, akey(m, "expert_weights_norm"), hp.expert_weights_norm);
            var gating: u32 = 0;
            get_u32(m, "expert_gating_func", gating, false);
            hp.expert_gating_func = gating_of(gating);
            if hp.expert_gating_func == Gating.None { hp.expert_gating_func = Gating.Sigmoid; }
            get_f32_per_layer(m, "swiglu_clamp_exp", hp.swiglu_clamp_exp, false);
            if gguf::find_key(m.meta, akey(m, "swiglu_clamp_shexp")) >= 0 {
                get_f32_per_layer(m, "swiglu_clamp_shexp", hp.swiglu_clamp_shexp);
            } else {
                hp.swiglu_clamp_shexp.clear();
                for x in hp.swiglu_clamp_exp { hp.swiglu_clamp_shexp.push(x); }
            }
            get_u32(m, "attention.indexer.head_count", hp.indexer_n_head);
            get_u32(m, "attention.indexer.key_length", hp.indexer_head_size);
            get_u32(m, "attention.indexer.top_k", hp.indexer_top_k);
            get_u32(m, "attention.indexer.kpool", hp.indexer_kpool);
            vocab::get_bool(m.meta, akey(m, "attention.indexer.kpool_select_tail"), hp.indexer_kpool_select_tail);
            hp.indexer_kpool_row = 3;   // key | gate | pooled
            if hp.indexer_kpool <= 1 || hp.indexer_top_k % hp.indexer_kpool != 0 { abort("glm5-next: bad indexer kpool / top k"); }
            var types: u32[..512] = [];
            for il in hp.n_layer as i64 { types.push(1); }
            get_u32_or_arr(m, "attention.indexer.types", types, hp.n_layer, false);
            hp.indexer_full.clear();
            for il in hp.n_layer as i64 { hp.indexer_full.push(types[il] != 0); }
            get_u32(m, "hyper_connection.count", hp.hc_mult);
            get_u32(m, "hyper_connection.sinkhorn_iterations", hp.hc_sinkhorn_iters);
            get_f32(m, "hyper_connection.epsilon", hp.hc_eps);
            if hp.hc_mult != 4 { abort("mHC with hc_mult != 4 is not supported"); }
            hp.rope_type = -1;
        },
        Qwen4exp => {
            let hp .= m.hp;
            hp.n_ff_exp.clear();
            for i in hp.n_layer as i64 { hp.n_ff_exp.push(0); }
            get_u32_or_arr(m, "expert_feed_forward_length", hp.n_ff_exp, hp.n_layer, false);
            get_u32(m, "expert_shared_feed_forward_length", hp.n_ff_shexp, false);
            get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
            load_rope_sections(m);
            get_u32(m, "ssm.conv_kernel", hp.ssm_d_conv);
            get_u32(m, "ssm.inner_size", hp.ssm_d_inner);
            get_u32(m, "ssm.state_size", hp.ssm_d_state);
            get_u32(m, "ssm.time_step_rank", hp.ssm_dt_rank);
            get_u32(m, "ssm.group_count", hp.ssm_n_group);
            get_u32(m, "hyper_connection.count", hp.hc_mult);
            get_u32(m, "hyper_connection.low_rank", hp.hc_low_rank);
            if hp.hc_mult <= 1 { abort(str(akey(m, "hyper_connection.count"), " must be greater than one, got ", hp.hc_mult)); }
            get_u32(m, "attention.indexer.head_count", hp.indexer_n_head);
            get_u32(m, "attention.indexer.key_length", hp.indexer_head_size);
            get_u32(m, "attention.indexer.top_k", hp.indexer_top_k);
            hp.compress_ratios.clear();
            for il in hp.n_layer as i64 { hp.compress_ratios.push(0); }
            get_u32_or_arr(m, "attention.compress_ratios", hp.compress_ratios, hp.n_layer, false);
            // QSA pools the keys of blocks of compress_ratio cells, one size for the model
            hp.indexer_kpool = 0;
            for r in hp.compress_ratios {
                guard r != 0 else { continue; }
                if hp.indexer_kpool != 0 && r != hp.indexer_kpool { abort("QSA layers must share one compress ratio"); }
                hp.indexer_kpool = r;
            }
            if hp.indexer_kpool == 1 || (hp.indexer_kpool > 0 && hp.indexer_top_k % hp.indexer_kpool != 0) {
                abort("QSA needs a compress ratio above 1 that divides the budget");
            }
            hp.indexer_kpool_row = 2;   // raw key | pooled key
            hp.indexer_kpool_by_order = true;
            hp.indexer_kpool_select_tail = true;
            hp.indexer_full.clear();
            for il in hp.n_layer as i64 { hp.indexer_full.push(true); }
            // PLE n-gram hash embeddings
            hp.is_ple.clear();
            for il in hp.n_layer as i64 { hp.is_ple.push(false); }
            hp.ple_n_heads = 0;
            let id_layers = gguf::find_key(m.meta, akey(m, "ple.layers"));
            if id_layers >= 0 && gguf::get_arr_n(m.meta, id_layers) > 0 {
                let n_ple = gguf::get_arr_n(m.meta, id_layers);
                if n_ple != 1 { abort("only one PLE layer is supported"); }
                var layers: u32[..512] = [];
                layers.push(0);
                get_u32_or_arr(m, "ple.layers", layers, 1);
                if layers[0] >= hp.n_layer { abort("PLE layer out of range"); }
                hp.is_ple[layers[0]] = true;
                get_u32(m, "ple.ngram_size", hp.ple_ngram_size);
                get_u32(m, "ple.heads_per_ngram", hp.ple_heads_per_ngram);
                get_u32(m, "ple.conv_kernel", hp.ple_conv_kernel);
                get_u32(m, "ple.eos_token_id", hp.ple_eos_token_id);
                get_u32(m, "ple.image_token_id", hp.ple_image_token_id, false);
                get_u32(m, "embedding_length_per_layer_input", hp.n_embd_per_layer);
                hp.ple_n_heads = (hp.ple_ngram_size - 1) * hp.ple_heads_per_ngram;
                if hp.ple_ngram_size < 2 || hp.ple_ngram_size > 8 { abort("PLE n-gram size out of range"); }
                if hp.ple_n_heads == 0 || hp.ple_n_heads > 32 { abort("PLE head count out of range"); }
                get_u64_arr(m, "ple.layer_multipliers", hp.ple_mult, hp.ple_ngram_size);
                get_u64_arr(m, "ple.head_offsets", hp.ple_head_off, hp.ple_n_heads);
                get_u64_arr(m, "ple.head_vocab_sizes", hp.ple_head_vocab, hp.ple_n_heads);
            }
            // linear attention everywhere but every full_attention_interval-th layer
            var recr: u32[..512] = [];
            if gguf::find_key(m.meta, akey(m, "attention.recurrent_layers")) >= 0 {
                for il in hp.n_layer as i64 { recr.push(0); }
                get_u32_or_arr(m, "attention.recurrent_layers", recr, hp.n_layer);
                for il in hp.n_layer as i64 { hp.is_recr[il] = recr[il] != 0; }
            } else {
                var interval: u32 = 4;
                get_u32(m, "full_attention_interval", interval, false);
                for il in hp.n_layer as i64 { hp.is_recr[il] = (il + 1) % interval != 0; }
            }
            for il in hp.n_layer as i64 { if hp.is_ple[il] && !hp.is_recr[il] { abort(str("PLE layer ", il, " is not a linear attention layer")); } }
            hp.rope_type = ggml::ROPE_TYPE_IMROPE;
        },
        Deepseek4, Deepseek41 => {
            let hp .= m.hp;
            var n_nextn: u32 = 0;
            if get_u32(m, "nextn_predict_layers", n_nextn, false) && n_nextn > 0 && hp.n_layer > n_nextn &&
               ggml::get_tensor(m.ctx, str("blk.", hp.n_layer - n_nextn, ".nextn.eh_proj.weight")).p != 0 {
                abort("deepseek4 MTP layers: not ported yet");
            }
            get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
            get_u32(m, "attention.q_lora_rank", hp.n_lora_q);
            get_u32(m, "attention.sliding_window", hp.n_swa);
            hp.n_ff_exp.clear();
            for i in hp.n_layer as i64 { hp.n_ff_exp.push(0); }
            get_u32_or_arr(m, "expert_feed_forward_length", hp.n_ff_exp, hp.n_layer);
            get_u32(m, "expert_shared_count", hp.n_expert_shared);
            get_f32(m, "expert_weights_scale", hp.expert_weights_scale);
            vocab::get_bool(m.meta, akey(m, "expert_weights_norm"), hp.expert_weights_norm);
            get_f32_per_layer(m, "swiglu_clamp_exp", hp.swiglu_clamp_exp);
            if gguf::find_key(m.meta, akey(m, "swiglu_clamp_shexp")) >= 0 {
                get_f32_per_layer(m, "swiglu_clamp_shexp", hp.swiglu_clamp_shexp);
            } else {
                hp.swiglu_clamp_shexp.clear();
                for x in hp.swiglu_clamp_exp { hp.swiglu_clamp_shexp.push(x); }
            }
            get_u32(m, "attention.indexer.head_count", hp.indexer_n_head);
            get_u32(m, "attention.indexer.key_length", hp.indexer_head_size);
            get_u32(m, "attention.indexer.top_k", hp.indexer_top_k);
            get_u32(m, "attention.output_group_count", hp.dsv4_o_group_count);
            get_u32(m, "attention.output_lora_rank", hp.dsv4_o_lora_rank);
            get_f32(m, "attention.compress_rope_freq_base", hp.dsv4_compress_rope_base);
            get_u32(m, "hyper_connection.count", hp.hc_mult);
            get_u32(m, "hyper_connection.sinkhorn_iterations", hp.hc_sinkhorn_iters);
            get_f32(m, "hyper_connection.epsilon", hp.hc_eps);
            get_u32(m, "hash_layer_count", hp.dsv4_hash_layer_count);
            hp.compress_ratios.clear();
            for il in hp.n_layer as i64 { hp.compress_ratios.push(0); }
            get_u32_or_arr(m, "attention.compress_ratios", hp.compress_ratios, hp.n_layer);
            var gating: u32 = 0;
            get_u32(m, "expert_gating_func", gating);
            hp.expert_gating_func = gating_of(gating);
            if hp.expert_gating_func != Gating.SqrtSoftplus { abort("DeepSeek-V4 loader currently expects sqrtsoftplus MoE scoring"); }
            // every layer's attention over a window (set_swa_pattern(0))
            hp.swa_type = Swa.Standard;
            hp.is_swa.clear();
            for il in hp.n_layer as i64 { hp.is_swa.push(true); }
            hp.indexer_full.clear();
            for il in hp.n_layer as i64 { hp.indexer_full.push(false); }
            hp.rope_type = ggml::ROPE_TYPE_NORMAL;
            if hp.arch == Arch.Deepseek41 {
                if hp.indexer_top_k == 0 { abort("DeepSeek-V4.1 indexer top_k must be > 0"); }
                // each compressed layer reads the kv / top-k of the latest source layer at or before it
                var kv_src: i32[>..] = [];
                var idx_src: i32[>..] = [];
                get_u32_list(m, "attention.kv_source_layers", kv_src);
                get_u32_list(m, "attention.indexer.source_layers", idx_src);
                hp.dsv41_kv_src.clear();
                hp.dsv41_topk_src.clear();
                var last_kv: i32 = -1;
                var last_idx: i32 = -1;
                for il in hp.n_layer as i64 {
                    let ratio = hp.compress_ratios[il];
                    var is_kv = false;
                    var is_idx = false;
                    for x in kv_src { if x == il { is_kv = true; } }
                    for x in idx_src { if x == il { is_idx = true; } }
                    if (is_kv || is_idx) && ratio == 0 { abort(str("DeepSeek-V4.1 source layer ", il, " has compress ratio 0")); }
                    if is_kv { last_kv = il as i32; }
                    if is_idx { last_idx = il as i32; }
                    hp.dsv41_kv_src.push(-1);
                    hp.dsv41_topk_src.push(-1);
                    guard ratio != 0 else { continue; }
                    if ratio > 2 || last_kv < 0 || last_idx < last_kv || hp.compress_ratios[last_kv] != ratio || hp.compress_ratios[last_idx] != ratio {
                        abort(str("DeepSeek-V4.1 layer ", il, ": ratio ", ratio, " without a matching kv/index source"));
                    }
                    hp.dsv41_kv_src[il] = last_kv;
                    hp.dsv41_topk_src[il] = last_idx;
                }
                hp.dsv41_cand_src = -1;
                let idc = vocab::key_of_type(m.meta, akey(m, "attention.indexer.candidate_source_layer"), gguf::INT32);
                if idc >= 0 {
                    hp.dsv41_cand_src = gguf::get_val_i32(m.meta, idc);
                    get_u32(m, "attention.indexer.candidate_top_k_blocks", hp.dsv41_cand_topk_blocks);
                    get_u32(m, "attention.indexer.candidate_block_size", hp.dsv41_cand_block_size);
                    let cs = hp.dsv41_cand_src;
                    if cs >= hp.n_layer as i32 || hp.dsv41_topk_src[cs] != cs || hp.dsv41_cand_block_size == 0 || hp.dsv41_cand_topk_blocks == 0 {
                        abort("DeepSeek-V4.1 invalid candidate selection (source must be an index source, block size and top-k blocks > 0)");
                    }
                }
                // Engram: qwen4exp's n-gram hash with a set of constants per Engram layer, back to back
                hp.is_ple.clear();
                for il in hp.n_layer as i64 { hp.is_ple.push(false); }
                hp.ple_n_heads = 0;
                let ide = gguf::find_key(m.meta, akey(m, "ple.layers"));
                if ide >= 0 && gguf::get_arr_n(m.meta, ide) > 0 {
                    var e_layers: i32[>..] = [];
                    get_u32_list(m, "ple.layers", e_layers);
                    get_u32(m, "ple.ngram_size", hp.ple_ngram_size);
                    get_u32(m, "ple.heads_per_ngram", hp.ple_heads_per_ngram);
                    get_u32(m, "embedding_length_per_layer_input", hp.n_embd_per_layer);
                    get_u32(m, "engram.pad_token_id", hp.engram_pad_id);
                    get_u32_list(m, "engram.token_map", engram_token_map);
                    let n_e = e_layers.len;
                    let n_gram = hp.ple_ngram_size as i64;
                    let n_cols = if n_gram >= 2 { (n_gram - 1) * hp.ple_heads_per_ngram } else { 0 };
                    if n_cols == 0 || hp.n_embd_per_layer == 0 || n_e * n_gram > 32 || n_e * n_cols > 32 || hp.engram_pad_id >= engram_token_map.len {
                        abort("DeepSeek-V4.1 engram metadata is inconsistent");
                    }
                    get_u64_arr(m, "ple.layer_multipliers", hp.ple_mult, n_e * n_gram);
                    get_u64_arr(m, "ple.head_offsets", hp.ple_head_off, n_e * n_cols);
                    get_u64_arr(m, "ple.head_vocab_sizes", hp.ple_head_vocab, n_e * n_cols);
                    for e in n_e {
                        if e_layers[e] >= hp.n_layer as i32 || (e > 0 && e_layers[e] <= e_layers[e - 1]) { abort("DeepSeek-V4.1 engram layer out of range or out of order"); }
                        hp.is_ple[e_layers[e]] = true;
                    }
                    hp.ple_n_heads = n_cols;
                }
            }
        },
        Metis16 => {
            let hp .= m.hp;
            load_ssm(m, true);
            get_f32(m, "ssm.norm_epsilon", hp.ssm_norm_eps);
            get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
            hp.n_ff_exp.clear();
            for i in hp.n_layer as i64 { hp.n_ff_exp.push(0); }
            get_u32_or_arr(m, "expert_feed_forward_length", hp.n_ff_exp, hp.n_layer);
            get_u32(m, "expert_shared_feed_forward_length", hp.n_ff_shexp);
            get_u32(m, "moe_latent_size", hp.moe_latent_size);
            get_u32(m, "hyper_connection.count", hp.hc_mult);
            get_u32(m, "metis.pass_count", hp.metis_n_pass);
            get_u32(m, "metis.memory_length", hp.metis_n_mem);
            get_u32(m, "metis.route_length", hp.metis_n_route);
            get_u32(m, "attention.pass_lora_rank", hp.metis_pass_lora_rank);
            get_f32(m, "metis.continuation_logit_limit", hp.metis_cont_limit);
            let n_pass = hp.metis_n_pass;
            if n_pass < 1 || hp.n_layer % n_pass != 0 { abort(str("metis16: ", hp.n_layer, " layers do not split into ", n_pass, " passes")); }
            let n_phys = (hp.n_layer / n_pass) as i64;
            var has_attn = false;
            for il in hp.n_layer as i64 {
                if hp.n_head_kv[il] != hp.n_head_kv[il % n_phys] { abort(str("metis16: layer ", il, " does not repeat the layout of layer ", il % n_phys)); }
                hp.is_recr[il] = hp.n_head_kv[il] == 0;
                has_attn = has_attn || !hp.is_recr[il];
            }
            if !has_attn { abort("metis16: at least one attention layer is required"); }
            hp.rope_type = -1;
        },
        Inkling2 => {
            let hp .= m.hp;
            get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
            get_f32(m, "attention.qk_clip", hp.f_qk_clip);
            get_u32(m, "attn_res.block_size", hp.attn_res_block_size);
            get_u32(m, "shortconv.l_cache", hp.n_shortconv_l_cache);
            get_u32(m, "attention.relative_length", hp.n_relative);
            get_u32(m, "attention.relative_extent", hp.n_relative_extent);
            get_f32(m, "attention.relative_clip", hp.f_relative_clip);
            get_u32(m, "attention.log_scale_floor", hp.n_log_scale_floor);
            get_f32(m, "attention.log_scale_alpha", hp.f_log_scale_alpha);
            get_u32(m, "vocab_size", hp.n_vocab_padded);
            get_u32(m, "vocab_size_unpadded", hp.n_vocab_unpadded);
            hp.n_ff_exp.clear();
            for i in hp.n_layer as i64 { hp.n_ff_exp.push(0); }
            get_u32_or_arr(m, "expert_feed_forward_length", hp.n_ff_exp, hp.n_layer);
            get_f32(m, "activation.situ_beta", hp.situ_beta);
            get_f32(m, "activation.situ_linear_beta", hp.situ_linear_beta);
            get_f32(m, "expert_weights_scale", hp.expert_weights_scale, false);
            hp.f_final_logit_softcapping = 0.0;
            get_f32(m, "final_logit_softcapping", hp.f_final_logit_softcapping, false);
            get_u32(m, "attention.sliding_window", hp.n_swa);
            let id = gguf::find_key(m.meta, akey(m, "attention.sliding_window_pattern"));
            guard id >= 0 && gguf::get_kv_type(m.meta, id) == gguf::ARRAY else { abort(str("array key not found in model: ", akey(m, "attention.sliding_window_pattern"))); }
            let n_pattern = gguf::get_arr_n(m.meta, id);
            load_swa_pattern(m, 0);
            if n_pattern != hp.n_layer || hp.n_relative == 0 || hp.n_relative_extent == 0 || hp.n_swa == 0 ||
               hp.attn_res_block_size == 0 || hp.n_log_scale_floor == 0 || hp.n_shortconv_l_cache < 2 ||
               hp.n_shortconv_l_cache > 64 || hp.n_vocab_unpadded == 0 || hp.n_vocab_unpadded > hp.n_vocab_padded {
                abort("inkling2: invalid dimensions, vocabulary, or layer pattern");
            }
            for v in [hp.f_norm_rms_eps, hp.f_qk_clip, hp.f_relative_clip, hp.situ_beta, hp.situ_linear_beta] {
                if !(v > 0.0) || v == 1.0 / 0.0 { abort("inkling2: normalization, clipping and scaling parameters must be finite and positive"); }
            }
            if !(hp.f_log_scale_alpha >= 0.0) || hp.f_log_scale_alpha == 1.0 / 0.0 { abort("inkling2: invalid logarithmic scale"); }
            hp.swa_type = Swa.Standard;
            hp.expert_weights_norm_eps = 1e-20;
            var n_channels_max: i64 = 0;
            for il in hp.n_layer as i64 {
                if hp.n_head_kv[il] == 0 || hp.n_head[il] % hp.n_head_kv[il] != 0 || head_k(hp, il) != head_v(hp, il) ||
                   hp.n_expert_used == 0 || hp.n_expert_used > hp.n_expert || hp.n_ff_exp[il] == 0 {
                    abort("inkling2: invalid attention or expert dimensions");
                }
                n_channels_max = max(n_channels_max, 2 * n_embd_k_gqa(hp, il) + 2 * hp.n_embd);
            }
            hp.n_sconv_channels = n_channels_max as u32;
            // the convolutions' state beside every layer's cache
            for il in hp.n_layer as i64 { hp.is_recr[il] = true; }
            hp.rope_type = -1;
        },
        Xing4_0 => {
            // the NextN (MTP) layers at the end are not run, nor loaded
            let hp .= m.hp;
            var n_nextn: u32 = 0;
            get_u32(m, "nextn_predict_layers", n_nextn, false);
            assert(n_nextn <= hp.n_layer);
            hp.n_layer -= n_nextn;
            get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
            get_u32(m, "leading_dense_block_count", hp.n_layer_dense_lead, false);
            get_u32(m, "attention.q_lora_rank", hp.n_lora_q);
            get_u32(m, "attention.kv_lora_rank", hp.n_lora_kv);
            get_u32(m, "attention.key_length_mla", hp.n_embd_head_k_mla, false);
            get_u32(m, "attention.value_length_mla", hp.n_embd_head_v_mla, false);
            hp.n_ff_exp.clear();
            for i in hp.n_layer as i64 + n_nextn { hp.n_ff_exp.push(0); }
            get_u32_or_arr(m, "expert_feed_forward_length", hp.n_ff_exp, hp.n_layer as i64 + n_nextn);
            get_u32(m, "expert_shared_count", hp.n_expert_shared);
            get_f32(m, "expert_weights_scale", hp.expert_weights_scale, false);
            vocab::get_bool(m.meta, akey(m, "expert_weights_norm"), hp.expert_weights_norm);
            var gating: u32 = 0;
            get_u32(m, "expert_gating_func", gating, false);
            hp.expert_gating_func = if gating == 0 { Gating.Softmax } else { gating_of(gating) };
            get_u32(m, "hyper_connection.count", hp.hc_mult);
            get_u32(m, "hyper_connection.sinkhorn_iterations", hp.hc_sinkhorn_iters);
            get_f32(m, "hyper_connection.epsilon", hp.hc_eps);
            if hp.hc_mult != 4 { abort("xing4_0 requires 4 residual streams"); }
            if get_f32(m, "rope.scaling.yarn_log_multiplier", hp.rope_yarn_log_mul, false) { hp.rope_yarn_log_mul /= 0.1; }
            if !is_mla(hp) { abort("xing4_0 requires MLA"); }
            if hp.n_lora_q == 0 { abort("xing4_0 requires q_lora_rank"); }
            hp.rope_type = ggml::ROPE_TYPE_NORMAL;
        },
        HyV4 => {
            let hp .= m.hp;
            get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
            get_u32(m, "leading_dense_block_count", hp.n_layer_dense_lead, false);
            get_u32(m, "attention.q_lora_rank", hp.n_lora_q);
            get_u32(m, "attention.kv_lora_rank", hp.n_lora_kv);
            get_u32(m, "attention.key_length_mla", hp.n_embd_head_k_mla);
            get_u32(m, "attention.value_length_mla", hp.n_embd_head_v_mla);
            hp.n_ff_exp.clear();
            for i in hp.n_layer as i64 { hp.n_ff_exp.push(0); }
            get_u32_or_arr(m, "expert_feed_forward_length", hp.n_ff_exp, hp.n_layer);
            get_u32(m, "expert_shared_count", hp.n_expert_shared);
            get_f32(m, "expert_weights_scale", hp.expert_weights_scale, false);
            vocab::get_bool(m.meta, akey(m, "expert_weights_norm"), hp.expert_weights_norm);
            var gating: u32 = 0;
            get_u32(m, "expert_gating_func", gating, false);
            hp.expert_gating_func = gating_of(gating);
            get_f32_per_layer(m, "swiglu_clamp_exp", hp.swiglu_clamp_exp, false);
            get_u32(m, "hyper_connection.count", hp.hc_mult);
            get_f32(m, "hyper_connection.epsilon", hp.hc_eps);
            get_f32(m, "hyper_connection.magnitude", hp.hc_magnitude);
            get_u32(m, "attention.indexer.head_count", hp.indexer_n_head, false);
            get_u32(m, "attention.indexer.key_length", hp.indexer_head_size, false);
            get_u32(m, "attention.indexer.top_k", hp.indexer_top_k, false);
            hp.indexer_full.clear();
            for il in hp.n_layer as i64 { hp.indexer_full.push(false); }
            if hp.indexer_top_k > 0 {
                hp.f_norm_eps = hp.f_norm_rms_eps;
                if hp.indexer_n_head == 0 || hp.indexer_head_size <= hp.n_rot { abort("hy_v4: bad indexer head count / key length"); }
                var types: u32[..512] = [];
                for il in hp.n_layer as i64 { types.push(0); }
                get_u32_or_arr(m, "attention.indexer.types", types, hp.n_layer, false);
                for il in hp.n_layer as i64 { hp.indexer_full[il] = types[il] != 0; }
                if !hp.indexer_full[0] { abort("hy_v4: layer 0 must own an indexer, nothing precedes it to share"); }
            }
            if !is_mla(hp) { abort("hy_v4 requires MLA"); }
            hp.rope_type = ggml::ROPE_TYPE_NORMAL;
        },
        Dots3note => {
            // the NextN (MTP) layers at the end are not run, nor loaded
            let hp .= m.hp;
            var n_nextn: u32 = 0;
            get_u32(m, "nextn_predict_layers", n_nextn, false);
            assert(n_nextn <= hp.n_layer);
            hp.n_layer -= n_nextn;
            get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
            hp.f_norm_eps = 1e-6;       // the indexer keys' LayerNorm
            get_u32(m, "expert_shared_count", hp.n_expert_shared);
            hp.n_ff_exp.clear();
            for i in hp.n_layer as i64 + n_nextn { hp.n_ff_exp.push(0); }
            get_u32_or_arr(m, "expert_feed_forward_length", hp.n_ff_exp, hp.n_layer as i64 + n_nextn);
            get_u32(m, "leading_dense_block_count", hp.n_layer_dense_lead);
            get_f32(m, "expert_weights_scale", hp.expert_weights_scale, false);
            vocab::get_bool(m.meta, akey(m, "expert_weights_norm"), hp.expert_weights_norm);
            var gating: u32 = 0;
            get_u32(m, "expert_gating_func", gating);
            hp.expert_gating_func = gating_of(gating);
            get_u32(m, "attention.q_lora_rank", hp.n_lora_q);
            get_u32(m, "attention.kv_lora_rank", hp.n_lora_kv);
            get_u32(m, "attention.key_length_mla", hp.n_embd_head_k_mla);
            get_u32(m, "attention.value_length_mla", hp.n_embd_head_v_mla);
            get_u32(m, "attention.kv_lora_rank_swa", hp.n_lora_kv_swa);
            get_u32(m, "attention.key_length_mla_swa", hp.n_embd_head_k_mla_swa);
            get_u32(m, "attention.value_length_mla_swa", hp.n_embd_head_v_mla_swa);
            hp.swa_type = Swa.Standard;
            get_u32(m, "attention.sliding_window", hp.n_swa);
            get_f32(m, "rope.freq_base_swa", hp.rope_freq_base_train_swa);
            let id = gguf::find_key(m.meta, akey(m, "attention.sliding_window_pattern"));
            guard id >= 0 && gguf::get_kv_type(m.meta, id) == gguf::ARRAY else { abort(str("array key not found in model: ", akey(m, "attention.sliding_window_pattern"))); }
            load_swa_pattern(m, 0);
            get_u32(m, "attention.indexer.head_count", hp.indexer_n_head);
            get_u32(m, "attention.indexer.key_length", hp.indexer_head_size);
            get_u32(m, "attention.indexer.top_k", hp.indexer_top_k);
            var types: u32[..512] = [];
            for il in hp.n_layer as i64 { types.push(0); }
            get_u32_or_arr(m, "attention.indexer.types", types, hp.n_layer);
            hp.indexer_full.clear();
            for il in hp.n_layer as i64 { hp.indexer_full.push(types[il] != 0); }
            if !is_mla(hp) { abort("DOTS3NOTE architecture requires MLA"); }
            hp.rope_type = ggml::ROPE_TYPE_NORMAL;
        },
        MistralLarge4 => {
            let hp .= m.hp;
            hp.n_ff_exp.clear();
            for i in hp.n_layer as i64 { hp.n_ff_exp.push(0); }
            get_u32_or_arr(m, "expert_feed_forward_length", hp.n_ff_exp, hp.n_layer);
            get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
            get_f32(m, "attention.layer_norm_epsilon", hp.f_norm_eps);     // the indexer's LayerNorms
            get_u32(m, "expert_shared_count", hp.n_expert_shared);
            get_u32(m, "leading_dense_block_count", hp.n_layer_dense_lead, false);
            get_f32(m, "expert_weights_scale", hp.expert_weights_scale, false);
            vocab::get_bool(m.meta, akey(m, "expert_weights_norm"), hp.expert_weights_norm);
            var gating: u32 = 0;
            get_u32(m, "expert_gating_func", gating);
            hp.expert_gating_func = gating_of(gating);
            get_u32(m, "attention.q_lora_rank", hp.n_lora_q, false);
            get_u32(m, "attention.kv_lora_rank", hp.n_lora_kv);
            get_u32(m, "attention.key_length_mla", hp.n_embd_head_k_mla);
            get_u32(m, "attention.value_length_mla", hp.n_embd_head_v_mla);
            get_u32(m, "attention.indexer.head_count", hp.indexer_n_head);
            get_u32(m, "attention.indexer.key_length", hp.indexer_head_size);
            get_u32(m, "attention.indexer.top_k", hp.indexer_top_k);
            let n = hp.n_layer as i64;
            var types: u32[..512] = [];
            for il in n { types.push(1); }
            get_u32_or_arr(m, "attention.indexer.types", types, hp.n_layer, false);
            hp.indexer_full.clear();
            for il in n { hp.indexer_full.push(types[il] != 0); }
            if !hp.indexer_full[0] { abort("the first layer must have a full indexer"); }
            // the layers that rope (every one by default), and those that read another's cache
            var pattern: u32[..512] = [];
            for il in n { pattern.push(1); }
            get_u32_or_arr(m, "attention.rope_pattern", pattern, hp.n_layer, false);
            hp.rope_pattern.clear();
            for il in n { hp.rope_pattern.push(pattern[il] != 0); }
            var src: u32[..512] = [];
            for il in n { src.push(il as u32); }
            get_u32_or_arr(m, "attention.kv_source_map", src, hp.n_layer, false);
            for il in n { hp.kv_source[il] = src[il]; }
            for il in n {
                let s = hp.kv_source[il];
                if s > il || hp.kv_source[s] != s || hp.rope_pattern[s] != hp.rope_pattern[il] {
                    abort(str("invalid KV source layer ", s, " for layer ", il));
                }
            }
            hp.f_final_logit_softcapping = 0.0;
            get_f32(m, "final_logit_softcapping", hp.f_final_logit_softcapping, false);
            get_f32(m, "rope.scaling.yarn_log_multiplier", hp.rope_yarn_log_mul, false);
            // the queries' scalable softmax reads the attention temperature: log(pos + 1) + 1
            hp.n_attn_temp_floor_scale = 1;
            hp.f_attn_temp_scale = 1.0;
            hp.f_attn_temp_offset = 0.0;
            if !is_mla(hp) { abort("MISTRAL_LARGE4 architecture requires MLA"); }
            hp.rope_type = ggml::ROPE_TYPE_NORMAL;
        },
        GlmDsa => {
            // the NextN (MTP) layers at the end are not run, nor loaded
            let hp .= m.hp;
            var n_nextn: u32 = 0;
            get_u32(m, "nextn_predict_layers", n_nextn, false);
            assert(n_nextn <= hp.n_layer);
            hp.n_layer -= n_nextn;
            hp.n_ff_exp.clear();
            for i in hp.n_layer as i64 + n_nextn { hp.n_ff_exp.push(0); }
            get_u32_or_arr(m, "expert_feed_forward_length", hp.n_ff_exp, hp.n_layer as i64 + n_nextn);
            get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
            if gguf::find_key(m.meta, akey(m, "rope.dimension_sections")) >= 0 { load_rope_sections(m); }
            get_u32(m, "expert_shared_count", hp.n_expert_shared);
            get_u32(m, "leading_dense_block_count", hp.n_layer_dense_lead, false);
            get_f32(m, "expert_weights_scale", hp.expert_weights_scale, false);
            vocab::get_bool(m.meta, akey(m, "expert_weights_norm"), hp.expert_weights_norm);
            get_u32(m, "attention.q_lora_rank", hp.n_lora_q);
            get_u32(m, "attention.kv_lora_rank", hp.n_lora_kv);
            get_u32(m, "attention.key_length_mla", hp.n_embd_head_k_mla, false);
            get_u32(m, "attention.value_length_mla", hp.n_embd_head_v_mla, false);
            get_u32(m, "attention.indexer.head_count", hp.indexer_n_head);
            get_u32(m, "attention.indexer.key_length", hp.indexer_head_size);
            get_u32(m, "attention.indexer.top_k", hp.indexer_top_k);
            var gating: u32 = 0;
            get_u32(m, "expert_gating_func", gating, false);
            hp.expert_gating_func = if gating == 0 { Gating.Sigmoid } else { gating_of(gating) };
            // every layer an indexer before GLM 5.2 (1M context), else one every 4th after the first two
            var types: u32[..512] = [];
            for il in hp.n_layer as i64 {
                let full = hp.n_ctx_train < 1048576 || il < 2 || (il - 2) % 4 == 0;
                types.push(if full { 1 } else { 0 });
            }
            get_u32_or_arr(m, "attention.indexer.types", types, hp.n_layer, false);
            hp.indexer_full.clear();
            for il in hp.n_layer as i64 { hp.indexer_full.push(types[il] != 0); }
            if !is_mla(hp) { abort("GLM_DSA architecture requires MLA"); }
            hp.rope_type = ggml::ROPE_TYPE_NORMAL;
        },
        Deepseek32 => {
            // the NextN (MTP) layers at the end are not run, nor loaded
            let hp .= m.hp;
            var n_nextn: u32 = 0;
            get_u32(m, "nextn_predict_layers", n_nextn, false);
            assert(n_nextn <= hp.n_layer);
            hp.n_layer -= n_nextn;
            hp.n_ff_exp.clear();
            for i in hp.n_layer as i64 + n_nextn { hp.n_ff_exp.push(0); }
            get_u32_or_arr(m, "expert_feed_forward_length", hp.n_ff_exp, hp.n_layer as i64 + n_nextn);
            get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
            hp.f_norm_eps = 1e-6;       // the indexer keys' LayerNorm
            if gguf::find_key(m.meta, akey(m, "rope.dimension_sections")) >= 0 { load_rope_sections(m); }
            get_u32(m, "expert_shared_count", hp.n_expert_shared);
            get_u32(m, "leading_dense_block_count", hp.n_layer_dense_lead, false);
            get_f32(m, "expert_weights_scale", hp.expert_weights_scale, false);
            vocab::get_bool(m.meta, akey(m, "expert_weights_norm"), hp.expert_weights_norm);
            get_u32(m, "attention.q_lora_rank", hp.n_lora_q);
            get_u32(m, "attention.kv_lora_rank", hp.n_lora_kv);
            get_u32(m, "attention.key_length_mla", hp.n_embd_head_k_mla, false);
            get_u32(m, "attention.value_length_mla", hp.n_embd_head_v_mla, false);
            get_u32(m, "attention.indexer.head_count", hp.indexer_n_head);
            get_u32(m, "attention.indexer.key_length", hp.indexer_head_size);
            get_u32(m, "attention.indexer.top_k", hp.indexer_top_k);
            var gating: u32 = 0;
            get_u32(m, "expert_gating_func", gating);
            hp.expert_gating_func = gating_of(gating);
            if get_f32(m, "rope.scaling.yarn_log_multiplier", hp.rope_yarn_log_mul, false) { hp.rope_yarn_log_mul /= 0.1; }
            if !is_mla(hp) { abort("DEEPSEEK32 architecture requires MLA"); }
            hp.indexer_full.clear();
            for il in hp.n_layer as i64 { hp.indexer_full.push(true); }
            hp.rope_type = ggml::ROPE_TYPE_NORMAL;
        },
        Minimax01 => {
            let hp .= m.hp;
            get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
            get_f32(m, "residual_scale", hp.f_residual_scale);
            hp.n_embd_head_la = hp.n_embd_head_k;
            // the lightning attention layers, given or every one but each full_attention_interval-th
            var recr: u32[..512] = [];
            for il in hp.n_layer as i64 { recr.push(0); }
            if get_u32_or_arr(m, "attention.recurrent_layers", recr, hp.n_layer, false) {
                for il in hp.n_layer as i64 { hp.is_recr[il] = recr[il] != 0; }
            } else {
                var interval: u32 = 8;
                get_u32(m, "full_attention_interval", interval, false);
                for il in hp.n_layer as i64 { hp.is_recr[il] = (il + 1) % interval != 0; }
            }
            hp.rope_type = ggml::ROPE_TYPE_NEOX;
        },
        KimiK3, KimiK31 => {
            let hp .= m.hp;
            get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
            get_u32(m, "attention.key_length_mla", hp.n_embd_head_k_mla);
            get_u32(m, "attention.value_length_mla", hp.n_embd_head_v_mla);
            get_u32(m, "attention.q_lora_rank", hp.n_lora_q, false);
            get_u32(m, "attention.kv_lora_rank", hp.n_lora_kv);
            get_u32(m, "ssm.conv_kernel", hp.ssm_d_conv);
            get_u32(m, "kda.head_dim", hp.n_embd_head_kda);
            hp.kda_gate_lower_bound = -1.0 / 0.0;
            get_f32(m, "kda.gate_lower_bound", hp.kda_gate_lower_bound, false);
            for il in hp.n_layer as i64 { hp.is_recr[il] = hp.n_head_kv[il] == 0; }
            hp.n_ff_exp.clear();
            for i in hp.n_layer as i64 { hp.n_ff_exp.push(0); }
            get_u32_or_arr(m, "expert_feed_forward_length", hp.n_ff_exp, hp.n_layer);
            get_u32(m, "expert_shared_count", hp.n_expert_shared);
            get_u32(m, "leading_dense_block_count", hp.n_layer_dense_lead, false);
            get_f32(m, "expert_weights_scale", hp.expert_weights_scale, false);
            vocab::get_bool(m.meta, akey(m, "expert_weights_norm"), hp.expert_weights_norm);
            var gating: u32 = 0;
            get_u32(m, "expert_gating_func", gating);
            hp.expert_gating_func = gating_of(gating);
            get_u32(m, "expert_latent_length", hp.n_expert_latent, false);
            get_u32(m, "attn_res.block_size", hp.attn_res_block_size);
            get_f32(m, "activation.situ_beta", hp.situ_beta);
            get_f32(m, "activation.situ_linear_beta", hp.situ_linear_beta);
            if hp.arch == Arch.KimiK31 {
                // DSA's indexer in the MLA layers
                hp.f_norm_eps = 1e-5;       // the indexer keys' LayerNorm
                get_f32(m, "attention.layer_norm_epsilon", hp.f_norm_eps, false);
                get_u32(m, "attention.indexer.head_count", hp.indexer_n_head);
                get_u32(m, "attention.indexer.key_length", hp.indexer_head_size);
                get_u32(m, "attention.indexer.top_k", hp.indexer_top_k);
                var types: u32[..512] = [];
                for il in hp.n_layer as i64 { types.push(1); }
                get_u32_or_arr(m, "attention.indexer.types", types, hp.n_layer, false);
                hp.indexer_full.clear();
                for il in hp.n_layer as i64 { hp.indexer_full.push(types[il] != 0); }
                if hp.indexer_top_k > 0 {
                    assert(hp.indexer_n_head > 0 && hp.indexer_head_size > 0);
                    if hp.n_lora_q == 0 { abort("the indexer queries come from the MLA q latent"); }
                }
            }
            hp.rope_type = -1;
        },
        KimiLinear => {
            let hp .= m.hp;
            get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
            get_u32(m, "attention.key_length_mla", hp.n_embd_head_k_mla);
            get_u32(m, "attention.value_length_mla", hp.n_embd_head_v_mla);
            get_u32(m, "attention.kv_lora_rank", hp.n_lora_kv);
            get_u32(m, "ssm.conv_kernel", hp.ssm_d_conv);
            get_u32(m, "kda.head_dim", hp.n_embd_head_kda);
            for il in hp.n_layer as i64 { hp.is_recr[il] = hp.n_head_kv[il] == 0; }    // the KDA layers
            hp.n_ff_exp.clear();
            for i in hp.n_layer as i64 { hp.n_ff_exp.push(0); }
            get_u32_or_arr(m, "expert_feed_forward_length", hp.n_ff_exp, hp.n_layer);
            get_u32(m, "expert_shared_count", hp.n_expert_shared);
            get_u32(m, "leading_dense_block_count", hp.n_layer_dense_lead, false);
            get_f32(m, "expert_weights_scale", hp.expert_weights_scale, false);
            var gating: u32 = 0;
            get_u32(m, "expert_gating_func", gating);
            hp.expert_gating_func = gating_of(gating);
            hp.rope_type = -1;
        },
        Bailingmoe3 => {
            // the NextN (MTP) layers at the end are not run, nor loaded
            let hp .= m.hp;
            get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
            get_u32(m, "attention.key_length_mla", hp.n_embd_head_k_mla);
            get_u32(m, "attention.value_length_mla", hp.n_embd_head_v_mla);
            get_u32(m, "attention.kv_lora_rank", hp.n_lora_kv);
            get_u32(m, "attention.q_lora_rank", hp.n_lora_q, false);
            get_u32(m, "ssm.conv_kernel", hp.ssm_d_conv);
            get_u32(m, "kda.head_dim", hp.n_embd_head_kda);
            var safe_gate = true;
            vocab::get_bool(m.meta, akey(m, "kda.safe_gate"), safe_gate);
            get_f32(m, "kda.gate_lower_bound", hp.kda_gate_lower_bound);
            if gguf::find_key(m.meta, akey(m, "rope.dimension_sections")) >= 0 { load_rope_sections(m); }
            var n_nextn: u32 = 0;
            get_u32(m, "nextn_predict_layers", n_nextn, false);
            assert(n_nextn <= hp.n_layer);
            hp.n_layer -= n_nextn;
            hp.n_ff_exp.clear();
            for i in hp.n_layer as i64 + n_nextn { hp.n_ff_exp.push(0); }
            get_u32_or_arr(m, "expert_feed_forward_length", hp.n_ff_exp, hp.n_layer as i64 + n_nextn);
            get_u32(m, "expert_shared_feed_forward_length", hp.n_ff_shexp, false);
            get_u32(m, "expert_shared_count", hp.n_expert_shared);
            get_u32(m, "leading_dense_block_count", hp.n_layer_dense_lead);
            get_f32(m, "expert_weights_scale", hp.expert_weights_scale, false);
            vocab::get_bool(m.meta, akey(m, "expert_weights_norm"), hp.expert_weights_norm);
            var gating: u32 = 0;
            get_u32(m, "expert_gating_func", gating);
            hp.expert_gating_func = gating_of(gating);
            get_f32_per_layer(m, "swiglu_clamp_exp", hp.swiglu_clamp_exp, false);
            get_f32_per_layer(m, "swiglu_clamp_shexp", hp.swiglu_clamp_shexp, false);
            if hp.n_ff_shexp == 0 { hp.n_ff_shexp = hp.n_ff_exp[0] * max(1, hp.n_expert_shared); }
            assert(safe_gate);
            assert(hp.kda_gate_lower_bound < 0.0);
            for il in hp.n_layer as i64 { hp.is_recr[il] = hp.n_head_kv[il] == 0; }
            // MROPE when the file has rope sections (the VL ones), else NORM
            hp.rope_type = if hp.rope_sections[0] > 0 && hp.rope_sections[1] > 0 { ggml::ROPE_TYPE_MROPE } else { ggml::ROPE_TYPE_NORMAL };
        },
        CloverMoe => {
            let hp .= m.hp;
            if hp.n_embd_head_k != hp.n_embd_head_v { abort("Clover requires equal key and value head sizes"); }
            hp.n_ff_exp.clear();
            for i in hp.n_layer as i64 { hp.n_ff_exp.push(0); }
            get_u32_or_arr(m, "expert_feed_forward_length", hp.n_ff_exp, hp.n_layer);
            get_u32(m, "expert_shared_count", hp.n_expert_shared);
            if hp.n_expert_shared > 0 { get_u32(m, "expert_shared_feed_forward_length", hp.n_ff_shexp); }
            get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
            get_u32(m, "ssm.conv_kernel", hp.ssm_d_conv);
            get_u32(m, "ssm.inner_size", hp.ssm_d_inner);
            get_u32(m, "ssm.state_size", hp.ssm_d_state);
            get_u32(m, "ssm.time_step_rank", hp.ssm_dt_rank);
            get_u32(m, "ssm.group_count", hp.ssm_n_group);
            var recr: u32[..512] = [];
            for il in hp.n_layer as i64 { recr.push(0); }
            if get_u32_or_arr(m, "attention.recurrent_layers", recr, hp.n_layer, false) {
                for il in hp.n_layer as i64 { hp.is_recr[il] = recr[il] != 0; }
            } else {
                var interval: u32 = 0;
                get_u32(m, "full_attention_interval", interval);
                if interval == 0 { abort("Clover requires a positive full attention interval"); }
                for il in hp.n_layer as i64 { hp.is_recr[il] = (il + 1) % interval != 0; }
            }
            var has_full = false;
            var has_linear = false;
            for il in hp.n_layer as i64 { has_full = has_full || !hp.is_recr[il]; has_linear = has_linear || hp.is_recr[il]; }
            if !has_full || !has_linear { abort("Clover requires both full and linear attention layers"); }
            if hp.ssm_dt_rank == 0 || hp.ssm_n_group == 0 || hp.ssm_d_state == 0 || hp.ssm_dt_rank % hp.ssm_n_group != 0 ||
               hp.ssm_d_inner != hp.ssm_d_state as i64 * hp.ssm_dt_rank || hp.ssm_d_conv == 0 {
                abort("Clover has invalid gated delta net dimensions");
            }
            hp.rope_type = ggml::ROPE_TYPE_NEOX;
        },
        Zonos3 => {
            let hp .= m.hp;
            get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
            get_u32(m, "ssm.conv_kernel", hp.ssm_d_conv);
            get_u32(m, "ssm.inner_size", hp.ssm_d_inner);
            get_u32(m, "ssm.state_size", hp.ssm_d_state);
            get_u32(m, "ssm.time_step_rank", hp.ssm_dt_rank);
            get_u32(m, "ssm.group_count", hp.ssm_n_group);
            var recr: u32[..512] = [];
            for il in hp.n_layer as i64 { recr.push(0); }
            if get_u32_or_arr(m, "attention.recurrent_layers", recr, hp.n_layer, false) {
                for il in hp.n_layer as i64 { hp.is_recr[il] = recr[il] != 0; }
            } else {
                var interval: u32 = 0;
                get_u32(m, "full_attention_interval", interval);
                if interval == 0 { abort("zonos3: full_attention_interval must be > 0"); }
                for il in hp.n_layer as i64 { hp.is_recr[il] = (il + 1) % interval != 0; }
            }
            get_u32(m, "leading_dense_block_count", hp.n_layer_dense_lead);
            hp.n_ff_exp.clear();
            for i in hp.n_layer as i64 { hp.n_ff_exp.push(0); }
            get_u32_or_arr(m, "expert_feed_forward_length", hp.n_ff_exp, hp.n_layer);
            get_u32(m, "moe_latent_size", hp.moe_latent_size);
            hp.expert_gating_func = Gating.SoftmaxWeight;
            hp.expert_weights_norm = false;
            hp.rope_type = ggml::ROPE_TYPE_NORMAL;
        },
        Zaya1 => {
            let hp .= m.hp;
            get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
            get_u32(m, "ssm.conv_kernel", hp.ssm_d_conv);
            get_u32(m, "router_hidden_size", hp.n_router_hidden);
            hp.n_ff_exp.clear();
            for i in hp.n_layer as i64 { hp.n_ff_exp.push(0); }
            get_u32_or_arr(m, "expert_feed_forward_length", hp.n_ff_exp, hp.n_layer);
            if hp.ssm_d_conv != 2 { abort("zaya1: only ssm.conv_kernel == 2 is supported"); }
            for il in hp.n_layer as i64 {
                if hp.n_head_kv[il] != 2 || hp.n_embd_head_v != hp.n_embd_head_k || hp.n_expert_used != 1 {
                    abort("zaya1: only 2 kv heads of equal k/v size and 1 used expert are supported");
                }
            }
            hp.n_cca_qk = (hp.n_head[0] + hp.n_head_kv[0]) * hp.n_embd_head_k;
            for il in hp.n_layer as i64 { hp.is_recr[il] = true; }
            hp.rope_type = ggml::ROPE_TYPE_NEOX;
        },
        NemotronH, NemotronHMoe => load_hparams_nemotron_h(m),
        Afmoe => load_hparams_afmoe(m),
        Gemma3n => load_hparams_gemma3n(m),
        Gemma4 => load_hparams_gemma4(m),
        T5 => load_hparams_t5(m),
        T5encoder => load_hparams_t5encoder(m),
        CohereAsrV2 => load_hparams_cohere_asr_v2(m),
        Kokoro => get_f32(m, "attention.layer_norm_epsilon", m.hp.f_norm_eps),
        TinyVoca => {
            get_f32(m, "attention.layer_norm_epsilon", m.hp.f_norm_eps);
            m.hp.rope_type = ggml::ROPE_TYPE_NORMAL;
        },
        Minicpm => load_hparams_minicpm(m),
        Plamo3 => load_hparams_plamo3(m),
        Cohere2 => load_hparams_cohere2(m),
        PanguEmbed => load_hparams_pangu_embed(m),
        Limite => load_hparams_limite(m),
        HrmText => load_hparams_hrm_text(m),
        Spark2_5 => load_hparams_spark2_5(m),
        K2Horizon => load_hparams_k2_horizon(m),
        Glm4, Glm4moe => load_hparams_glm4(m),
        Qwen3moe, Olmoe => load_hparams_qwen(m),
        MinimaxM2 => {
            var gating: u32 = 0;
            get_u32(m, "expert_gating_func", gating, false);
            m.hp.expert_gating_func = gating_of(gating);
            load_hparams_qwen(m);
        },
        Qwen2moe => {
            get_u32(m, "expert_shared_feed_forward_length", m.hp.n_ff_shexp, false);
            load_hparams_qwen(m);
        },
        _ => abort("unknown architecture"),
    }
}

fn set_swa_pattern(hp: HParams&, n_pattern: u32, dense_first: bool) {
    for il in hp.n_layer as i64 {
        hp.is_swa[il] = if dense_first { n_pattern == 0 || il % n_pattern != 0 }
                        else { n_pattern == 0 || il % n_pattern < n_pattern - 1 };
    }
}

// A value for every layer, or one for all (get_key_or_arr of floats); left
// at zeros when the key is missing and not required.
fn get_f32_per_layer(m: Model&, key: const u8[:], out: f32[..512]&, required: bool = true, prefixed: bool = true) {
    let n = m.hp.n_layer as i64;
    out.clear();
    for i in n { out.push(0.0); }
    let k = if prefixed { akey(m, key) } else { str(key) };
    let id = gguf::find_key(m.meta, k);
    if id < 0 {
        if required { abort(str("key not found in model: ", k)); }
        return;
    }
    if gguf::get_kv_type(m.meta, id) == gguf::ARRAY {
        guard gguf::get_arr_n(m.meta, id) == n else { abort(str("key ", k, " has wrong array length")); }
        var vals: f32[>..] = [];
        vals.resize(n, 0.0);
        gguf::get_arr_f32(m.meta, id, vals);
        for v, i in vals { out[i] = v; }
    } else {
        let v = gguf::get_val_f32(m.meta, id);
        for i in n { out[i] = v; }
    }
}

// The layers that rope, an array (attention.rope_pattern).
fn load_rope_pattern(m: Model&) {
    let hp .= m.hp;
    let id = gguf::find_key(m.meta, akey(m, "attention.rope_pattern"));
    var vals: i32[>..] = [];
    vals.resize(gguf::get_arr_n(m.meta, id), 0);
    gguf::get_arr_i32(m.meta, id, vals);
    hp.rope_pattern.clear();
    for i in hp.n_layer as i64 { hp.rope_pattern.push(i < vals.len && vals[i] != 0); }
}

fn load_swa_pattern(m: Model&, n_pattern_default: u32, dense_first: bool = false) {
    let k = akey(m, "attention.sliding_window_pattern");
    let id = gguf::find_key(m.meta, k);
    if id >= 0 && gguf::get_kv_type(m.meta, id) == gguf::ARRAY {
        // get_arr: an array of bools or bytes, or of 32-bit integers (test-llama-archs writes those)
        let n = gguf::get_arr_n(m.meta, id);
        let at = gguf::get_arr_type(m.meta, id);
        if at == gguf::UINT32 || at == gguf::INT32 {
            var vals: i32[>..] = [];
            vals.resize(n, 0);
            gguf::get_arr_i32(m.meta, id, vals);
            for i in min(n, m.hp.n_layer) { m.hp.is_swa[i] = vals[i] != 0; }
        } else {
            var vals: u8[>..] = [];
            vals.resize(n, 0);
            gguf::get_arr_u8(m.meta, id, vals);
            for i in min(n, m.hp.n_layer) { m.hp.is_swa[i] = vals[i] != 0; }
        }
        return;
    }
    var n_pattern = n_pattern_default;
    get_u32(m, "attention.sliding_window_pattern", n_pattern, false);
    set_swa_pattern(m.hp, n_pattern, dense_first);
}

// The architectures whose only key of their own is the RMS norm's epsilon:
// models/internlm2.cpp, exaone.cpp, ernie4-5.cpp (dense), arcee.cpp.
fn load_hparams_rms(m: Model&, rope_type: i32) {
    get_f32(m, "attention.layer_norm_rms_epsilon", m.hp.f_norm_rms_eps);
    // ernie4_5 reads the sections (paddleocr's) but its rope is a normal one
    if m.hp.arch == Arch.Ernie4_5 && gguf::find_key(m.meta, akey(m, "rope.dimension_sections")) >= 0 { load_rope_sections(m); }
    m.hp.rope_type = rope_type;
}

// models/olmo2.cpp
fn load_hparams_olmo2(m: Model&) {
    let hp .= m.hp;
    get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
    if get_u32(m, "attention.sliding_window", hp.n_swa, false) && hp.n_swa > 0 {
        hp.swa_type = Swa.Standard;
        load_swa_pattern(m, 4);
        hp.rope_freq_base_train_swa = hp.rope_freq_base_train;
        hp.rope_freq_scale_train_swa = 1.0;    // see build_olmo2
        get_f32(m, "rope.freq_base_swa", hp.rope_freq_base_train_swa, false);
    } else {
        hp.swa_type = Swa.None;
    }
    hp.rope_type = ggml::ROPE_TYPE_NEOX;
}

// models/exaone4.cpp: the 32B mixes sliding window layers (with rope) and
// full ones (without).
fn load_hparams_exaone4(m: Model&) {
    let hp .= m.hp;
    let found_swa = get_u32(m, "attention.sliding_window", hp.n_swa, false);
    if found_swa && hp.n_swa > 0 { load_swa_pattern(m, 4); }
    var swa_any = false;
    for il in hp.n_layer as i64 { if hp.is_swa[il] { swa_any = true; } }
    if swa_any {
        // the full attention layers do not use RoPE (context::has_rope)
        hp.swa_type = Swa.Standard;
        hp.rope_freq_base_train_swa = hp.rope_freq_base_train;
        hp.rope_freq_scale_train_swa = hp.rope_freq_scale_train;
        get_f32(m, "rope.freq_base_swa", hp.rope_freq_base_train_swa, false);
    } else {
        hp.swa_type = Swa.None;
    }
    get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
    var n_nextn: u32 = 0;
    if get_u32(m, "nextn_predict_layers", n_nextn, false) && n_nextn > 0 { abort("exaone4 MTP layers: not ported yet"); }
    hp.rope_type = ggml::ROPE_TYPE_NEOX;
}

// models/hunyuan-vl.cpp, which hunyuan-dense reuses
fn load_hparams_hunyuan_dense(m: Model&) {
    let hp .= m.hp;
    get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
    // the sections (hunyuan-vl's loader): hunyuan_vl's M-RoPE when they are
    // set; hunyuan-dense's rope is NEOX all the same
    if gguf::find_key(m.meta, akey(m, "rope.dimension_sections")) >= 0 { load_rope_sections(m); }
    if hp.rope_scaling_alpha > 0.0 {
        let dim: f32 = hp.n_embd_head_k;
        hp.rope_freq_base_train = hp.rope_freq_base_train * pow(hp.rope_scaling_alpha, dim / (dim - 2.0));
    }
    let use_mrope = hp.rope_sections[0] > 0 && hp.rope_sections[1] > 0;
    hp.rope_type = if hp.arch == Arch.HunyuanVl && use_mrope { ggml::ROPE_TYPE_MROPE } else { ggml::ROPE_TYPE_NEOX };
}

// The state space model's sizes (mamba, mamba2 and the hybrids).
fn load_ssm(m: Model&, groups: bool) {
    let hp .= m.hp;
    get_u32(m, "ssm.conv_kernel", hp.ssm_d_conv);
    get_u32(m, "ssm.inner_size", hp.ssm_d_inner);
    get_u32(m, "ssm.state_size", hp.ssm_d_state);
    get_u32(m, "ssm.time_step_rank", hp.ssm_dt_rank);
    if groups { get_u32(m, "ssm.group_count", hp.ssm_n_group); }
}

// models/mamba.cpp, models/mamba2.cpp: every layer recurrent, no attention.
fn load_hparams_mamba(m: Model&) {
    let hp .= m.hp;
    load_ssm(m, hp.arch == Arch.Mamba2);
    if hp.arch == Arch.Mamba { vocab::get_bool(m.meta, akey(m, "ssm.dt_b_c_rms"), hp.ssm_dt_b_c_rms); }
    get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
    for il in hp.n_layer as i64 { hp.is_recr[il] = true; }
    hp.rope_type = -1;
}

// models/falcon-h1.cpp: attention and a mamba2 side by side in every layer.
fn load_hparams_falcon_h1(m: Model&) {
    let hp .= m.hp;
    get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
    load_ssm(m, true);
    for il in hp.n_layer as i64 { hp.is_recr[il] = true; }
    hp.rope_type = ggml::ROPE_TYPE_NEOX;
}

// models/granite-hybrid.cpp: granite's attention layers, mamba2 where a
// layer has no KV heads.
fn load_hparams_granite_hybrid(m: Model&) {
    let hp .= m.hp;
    get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
    get_f32(m, "logit_scale", hp.f_logit_scale, false);
    get_f32(m, "residual_scale", hp.f_residual_scale, false);
    get_f32(m, "embedding_scale", hp.f_embedding_scale, false);
    get_f32(m, "attention.scale", hp.f_attention_scale, false);
    load_ssm(m, true);
    vocab::get_bool(m.meta, akey(m, "rope.scaling.finetuned"), hp.rope_finetuned);
    for il in hp.n_layer as i64 { hp.is_recr[il] = hp.n_head_kv[il] == 0; }
    get_u32(m, "expert_shared_feed_forward_length", hp.n_ff_shexp, false);
    hp.rope_type = ggml::ROPE_TYPE_NORMAL;
}

// models/jamba.cpp: mamba layers where a layer has no KV heads; attention
// without positions.
fn load_hparams_jamba(m: Model&) {
    let hp .= m.hp;
    load_ssm(m, false);
    get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
    for il in hp.n_layer as i64 { hp.is_recr[il] = hp.n_head_kv[il] == 0; }
    hp.rope_type = -1;
}

// models/plamo2.cpp: its own mamba layers where a layer has no KV heads.
fn load_hparams_plamo2(m: Model&) {
    let hp .= m.hp;
    get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
    load_ssm(m, true);
    for il in hp.n_layer as i64 { hp.is_recr[il] = hp.n_head_kv[il] == 0; }
    hp.rope_type = ggml::ROPE_TYPE_NEOX;
}

// models/rwkv6.cpp, models/rwkv7.cpp: every layer recurrent.
fn load_hparams_rwkv(m: Model&) {
    let hp .= m.hp;
    get_f32(m, "attention.layer_norm_epsilon", hp.f_norm_eps, false);
    get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, false);
    get_u32(m, "wkv.head_size", hp.wkv_head_size);
    if hp.arch == Arch.Rwkv6 { get_u32(m, "rescale_every_n_layers", hp.rescale_every_n_layers, false); }
    get_u32(m, "token_shift_count", hp.token_shift_count, false);
    // arwkv7 shifts the attention's input alone (its feed-forward is qwen's)
    guard hp.token_shift_count == 2 || hp.arch == Arch.Arwkv7 else { abort("GGML_ASSERT(hparams.token_shift_count == 2) failed"); }
    for il in hp.n_layer as i64 { hp.is_recr[il] = true; }
    hp.rope_type = -1;
}

// models/minicpm3.cpp: queries and keys through low rank projections (MLA).
fn load_hparams_minicpm3(m: Model&) {
    get_f32(m, "attention.layer_norm_rms_epsilon", m.hp.f_norm_rms_eps);
    get_u32(m, "attention.q_lora_rank", m.hp.n_lora_q);
    get_u32(m, "attention.kv_lora_rank", m.hp.n_lora_kv);
    m.hp.rope_type = ggml::ROPE_TYPE_NEOX;
}

// models/plm.cpp: MiniCPM3's attention with the query in one product
fn load_hparams_plm(m: Model&) {
    get_f32(m, "attention.layer_norm_rms_epsilon", m.hp.f_norm_rms_eps);
    get_u32(m, "attention.kv_lora_rank", m.hp.n_lora_kv);
    m.hp.rope_type = ggml::ROPE_TYPE_NORMAL;
}

// models/nemotron-h.cpp: mamba2 layers, attention layers (without rope) and
// feed-forward layers, each on its own.
fn load_hparams_nemotron_h(m: Model&) {
    let hp .= m.hp;
    load_ssm(m, true);
    for il in hp.n_layer as i64 { hp.is_recr[il] = hp.n_head_kv[il] == 0 && hp.n_ff[il] == 0; }
    get_f32(m, "attention.layer_norm_epsilon", hp.f_norm_eps);
    if !get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, false) { hp.f_norm_rms_eps = hp.f_norm_eps; }
    var n_nextn: u32 = 0;
    if get_u32(m, "nextn_predict_layers", n_nextn, false) && n_nextn > 0 { abort(str(arch_name_of(hp.arch), " MTP layers: not ported yet")); }
    if hp.n_expert > 0 { abort(str(arch_name_of(hp.arch), " with experts (MoE): not ported yet")); }
    hp.rope_type = -1;
}

// models/afmoe.cpp: gated attention, sliding windows, a mixture of experts
// after the first dense layers.
fn load_hparams_afmoe(m: Model&) {
    let hp .= m.hp;
    get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
    get_u32(m, "leading_dense_block_count", hp.n_layer_dense_lead, false);
    get_u32(m, "expert_shared_count", hp.n_expert_shared);
    var gating: u32 = 0;
    get_u32(m, "expert_gating_func", gating, false);
    hp.expert_gating_func = gating_of(gating);
    get_f32(m, "expert_weights_scale", hp.expert_weights_scale, false);
    vocab::get_bool(m.meta, akey(m, "expert_weights_norm"), hp.expert_weights_norm);
    var n_groups: u32 = 0;
    if get_u32(m, "expert_group_count", n_groups, false) && n_groups > 1 { abort("expert groups: not ported yet"); }
    get_u32(m, "attention.sliding_window", hp.n_swa, false);
    if hp.n_swa > 0 {
        hp.swa_type = Swa.Standard;
        load_swa_pattern(m, 4);
        hp.rope_freq_base_train_swa = hp.rope_freq_base_train;
        hp.rope_freq_scale_train_swa = hp.rope_freq_scale_train;
        get_f32(m, "rope.freq_base_swa", hp.rope_freq_base_train_swa, false);
    } else {
        hp.swa_type = Swa.None;
    }
    if hp.expert_gating_func == Gating.None { hp.expert_gating_func = Gating.Sigmoid; }
    hp.n_no_rope_layer_step = 4;    // llama_hparams' default
    hp.rope_type = ggml::ROPE_TYPE_NEOX;
}

// models/gemma3n.cpp: the layers past the 20th read the cache of the last
// layer before them of the same kind (sliding window or not).
fn load_hparams_gemma3n(m: Model&) {
    let hp .= m.hp;
    hp.swa_type = Swa.Standard;
    load_swa_pattern(m, 5);
    hp.n_layer_kv_from_start = 20;
    hp.f_attention_scale = 1.0;
    for il in hp.n_layer_kv_from_start..hp.n_layer as i64 {
        hp.kv_source[il] = hp.n_layer_kv_from_start - (if hp.is_swa[il] { 2 } else { 1 });
    }
    get_f32(m, "rope.freq_base_swa", hp.rope_freq_base_train_swa, false);
    get_u32(m, "attention.sliding_window", hp.n_swa);
    get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
    hp.f_final_logit_softcapping = 30.0;     // llama_hparams' default
    hp.rope_type = ggml::ROPE_TYPE_NEOX;
}

// models/gemma4.cpp: its last shared_kv_layers read the cache of the last
// layer before them of the same kind; full and sliding window layers have
// their own head sizes.
fn load_hparams_gemma4(m: Model&) {
    let hp .= m.hp;
    hp.swa_type = Swa.Standard;
    {
        let k = akey(m, "attention.sliding_window_pattern");
        let id = gguf::find_key(m.meta, k);
        guard id >= 0 && gguf::get_kv_type(m.meta, id) == gguf::ARRAY else { abort(str("key not found in model: ", k)); }
        load_swa_pattern(m, 0);
    }
    var n_kv_shared: u32 = 0;
    get_u32(m, "attention.shared_kv_layers", n_kv_shared, false);
    hp.n_layer_kv_from_start = hp.n_layer as i64 - n_kv_shared;
    hp.f_attention_scale = 1.0;      // no scaling before attention
    guard hp.n_layer_kv_from_start >= 2 else { abort("GGML_ASSERT(hparams.n_layer_kv_from_start >= 2) failed"); }
    for il in hp.n_layer_kv_from_start..hp.n_layer as i64 {
        hp.kv_source[il] = hp.n_layer_kv_from_start - (if hp.is_swa[il] { 2 } else { 1 });
    }
    get_f32(m, "rope.freq_base_swa", hp.rope_freq_base_train_swa, false);
    hp.n_ff_exp.clear();
    for i in hp.n_layer as i64 { hp.n_ff_exp.push(0); }
    get_u32_or_arr(m, "expert_feed_forward_length", hp.n_ff_exp, hp.n_layer, false);
    get_u32(m, "attention.sliding_window", hp.n_swa);
    get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
    get_u32(m, "embedding_length_per_layer_input", hp.n_embd_per_layer);
    get_u32(m, "attention.key_length_swa", hp.n_embd_head_k_swa);
    get_u32(m, "attention.value_length_swa", hp.n_embd_head_v_swa);
    hp.f_final_logit_softcapping = 30.0;     // llama_hparams' default
    get_f32(m, "final_logit_softcapping", hp.f_final_logit_softcapping, false);
    if hp.n_embd_head_k != hp.n_embd_head_v { abort("Gemma 4 requires n_embd_head_k == n_embd_head_v"); }
    if hp.n_embd_head_k_swa != hp.n_embd_head_v_swa { abort("Gemma 4 requires n_embd_head_k_swa == n_embd_head_v_swa"); }
    hp.rope_type = ggml::ROPE_TYPE_NEOX;
}

// models/t5.cpp: an encoder and a decoder; relative position buckets
// instead of rope.
fn load_hparams_t5(m: Model&) {
    let hp .= m.hp;
    get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
    get_u32(m, "attention.relative_buckets_count", hp.n_rel_attn_bkts);
    var dec_start: u32 = 0;
    if get_u32(m, "decoder_start_token_id", dec_start, false) { hp.dec_start_token_id = dec_start as i32; }
    hp.dec_n_layer = hp.n_layer;
    get_u32(m, "decoder_block_count", hp.dec_n_layer, false);
    guard hp.dec_n_layer == hp.n_layer else { abort("t5 with a decoder of its own depth: not ported yet"); }
    hp.rope_type = -1;
}

// models/cohere-asr-v2.cpp: Cohere Transcribe 2's decoder; its encoder is
// mtmd's, whose embeddings llama_encode keeps for the cross attention.
fn load_hparams_cohere_asr_v2(m: Model&) {
    let hp .= m.hp;
    get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
    var dec_start: u32 = 0;
    if get_u32(m, "decoder_start_token_id", dec_start, false) { hp.dec_start_token_id = dec_start as i32; }
    hp.dec_n_layer = hp.n_layer;
    hp.rope_type = ggml::ROPE_TYPE_NEOX;
}

// models/t5encoder.cpp: t5's encoder alone; its type unknown
fn load_hparams_t5encoder(m: Model&) {
    let hp .= m.hp;
    get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
    get_u32(m, "attention.relative_buckets_count", hp.n_rel_attn_bkts);
    hp.rope_type = -1;
}

// Whether the model encodes its input first, then decodes (llama_model_has_encoder
// with a decoder: t5encoder has none, and runs its encoder through llama_decode).
fn has_encoder(m: Model&) -> bool { m.hp.arch == Arch.T5 || m.hp.arch == Arch.CohereAsrV2 }

// The decoder's first token, or -1 (llama_model_decoder_start_token).
fn decoder_start_token(m: Model&) -> i32 { m.hp.dec_start_token_id }

// Whether layer il keeps keys and values: an attention layer, or any layer
// of falcon-h1 or zaya1 (llama_memory_hybrid's attention filter).
fn has_kv(hp: HParams&, il: i64) -> bool {
    if hp.kv_source[il] != il { return false; }     // gemma3n: it reads another layer's
    if hp.arch == Arch.NemotronH || hp.arch == Arch.NemotronHMoe { return !hp.is_recr[il] && hp.n_ff[il] == 0; }     // not its feed-forward layers
    return !hp.is_recr[il] || hp.arch == Arch.FalconH1 || hp.arch == Arch.Zaya1 || hp.arch == Arch.Inkling2;
}

// models/nanbeige.cpp: the stored layers may run several times (loops),
// each run with its own cells in the cache.
fn load_hparams_nanbeige(m: Model&) {
    let hp .= m.hp;
    get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
    get_u32(m, "num_loops", hp.n_loops, false);
    guard hp.n_loops >= 1 else { abort("nanbeige: num_loops must be >= 1"); }
    vocab::get_bool(m.meta, akey(m, "skip_loop_final_norm"), hp.skip_loop_final_norm);
    hp.n_layer_phys = hp.n_layer;
    guard hp.n_layer_phys * hp.n_loops <= MAX_LAYERS else { abort("nanbeige: too many layers with its loops"); }
    for j in 1..hp.n_loops as i64 {
        for i in hp.n_layer_phys as i64 {
            hp.n_head.push(hp.n_head[i]);
            hp.n_head_kv.push(hp.n_head_kv[i]);
            hp.n_ff.push(hp.n_ff[i]);
            hp.is_swa.push(hp.is_swa[i]);
            hp.is_recr.push(hp.is_recr[i]);
            hp.kv_source.push(hp.n_layer_phys * j + i);
        }
    }
    hp.n_layer = hp.n_layer_phys * hp.n_loops;
    hp.rope_type = ggml::ROPE_TYPE_NORMAL;
}

// models/refact.cpp: ALiBi instead of rope.
fn load_hparams_refact(m: Model&) {
    get_f32(m, "attention.layer_norm_rms_epsilon", m.hp.f_norm_rms_eps);
    m.hp.f_max_alibi_bias = 8.0;
    m.hp.rope_type = -1;
}

// models/gpt2.cpp, starcoder.cpp, gptneox.cpp, starcoder2.cpp, bloom.cpp,
// olmo.cpp, mpt.cpp, jais.cpp, nemotron.cpp: LayerNorm; some without rope
// (gpt2, starcoder, bloom, mpt, jais: learned positions or ALiBi).
fn load_hparams_classic(m: Model&) {
    let hp .= m.hp;
    get_f32(m, "attention.layer_norm_epsilon", hp.f_norm_eps);
    match hp.arch {
        Olmo => { get_f32(m, "attention.clamp_kqv", hp.f_clamp_kqv, false); },
        Mpt => {
            get_f32(m, "attention.clamp_kqv", hp.f_clamp_kqv, false);
            get_f32(m, "attention.max_alibi_bias", hp.f_max_alibi_bias, false);
        },
        Jais => { get_f32(m, "attention.max_alibi_bias", hp.f_max_alibi_bias, false); },
        Gptneox => {
            guard vocab::get_bool(m.meta, akey(m, "use_parallel_residual"), hp.use_par_res) else {
                abort(str("key not found in model: ", akey(m, "use_parallel_residual")));
            }
        },
        Bloom => { hp.f_max_alibi_bias = 8.0; },
        _ => {},
    }
    hp.rope_type = if hp.arch == Arch.Gptneox || hp.arch == Arch.Starcoder2 || hp.arch == Arch.Nemotron { ggml::ROPE_TYPE_NEOX }
                   else if hp.arch == Arch.Olmo { ggml::ROPE_TYPE_NORMAL } else { -1 };
}

// models/mistral3.cpp
fn load_hparams_mistral3(m: Model&) {
    let hp .= m.hp;
    get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
    get_f32(m, "attention.temperature_scale", hp.f_attn_temp_scale, false);
    get_f32(m, "rope.scaling.yarn_beta_fast", hp.yarn_beta_fast, false);
    get_f32(m, "rope.scaling.yarn_beta_slow", hp.yarn_beta_slow, false);
    get_f32(m, "rope.scaling.yarn_log_multiplier", hp.rope_yarn_log_mul, false);
    var n_delay: u32 = 0;
    if get_u32(m, "realtime_delay_tokens", n_delay, false) { abort("mistral3 realtime (Voxtral): not ported yet"); }
    if hp.f_attn_temp_scale != 0.0 {
        hp.n_attn_temp_floor_scale = hp.n_ctx_orig_yarn;
        guard hp.n_attn_temp_floor_scale != 0 else { abort("invalid n_ctx_orig_yarn for attention temperature scaling"); }
    }
    hp.rope_type = ggml::ROPE_TYPE_NORMAL;
}

// models/smallthinker.cpp: the router reads the layer's input, before its norm.
fn load_hparams_smallthinker(m: Model&) {
    let hp .= m.hp;
    if get_u32(m, "attention.sliding_window", hp.n_swa, false) && hp.n_swa > 0 {
        hp.swa_type = Swa.Standard;
        hp.n_swa = 4096;
        load_swa_pattern(m, 4, true);
        hp.rope_freq_base_train_swa = hp.rope_freq_base_train;
        hp.rope_freq_scale_train_swa = hp.rope_freq_scale_train;
        get_f32(m, "rope.freq_base_swa", hp.rope_freq_base_train_swa, false);
        hp.n_no_rope_layer_step = 4;
    } else {
        hp.swa_type = Swa.None;
        hp.n_no_rope_layer_step = hp.n_layer;
    }
    get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
    var gating: u32 = 0;
    get_u32(m, "expert_gating_func", gating, false);
    hp.expert_gating_func = gating_of(gating);
    guard hp.n_expert > 0 && hp.n_expert_used > 0 else { abort("n_expert and n_expert_used must be > 0 for SMALLTHINKER"); }
    hp.rope_type = ggml::ROPE_TYPE_NEOX;
}

// models/phi2.cpp, models/stablelm.cpp
fn load_hparams_layernorm(m: Model&) {
    get_f32(m, "attention.layer_norm_epsilon", m.hp.f_norm_eps);
    m.hp.rope_type = ggml::ROPE_TYPE_NEOX;
}

// models/phi3.cpp: llama.cpp turns its sliding window off.
fn load_hparams_phi3(m: Model&) {
    get_f32(m, "attention.layer_norm_rms_epsilon", m.hp.f_norm_rms_eps);
    m.hp.n_swa = 0;
    m.hp.swa_type = Swa.None;
    m.hp.rope_type = ggml::ROPE_TYPE_NEOX;
}

// models/smollm3.cpp
fn load_hparams_smollm3(m: Model&) {
    get_f32(m, "attention.layer_norm_rms_epsilon", m.hp.f_norm_rms_eps);
    m.hp.n_no_rope_layer_step = 4;
    m.hp.rope_type = ggml::ROPE_TYPE_NORMAL;
}

// models/granite.cpp
fn load_hparams_granite(m: Model&) {
    let hp .= m.hp;
    get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
    get_f32(m, "logit_scale", hp.f_logit_scale);
    get_f32(m, "residual_scale", hp.f_residual_scale, false);
    get_f32(m, "embedding_scale", hp.f_embedding_scale, false);
    get_f32(m, "attention.scale", hp.f_attention_scale, false);
    // granitemoe (models/granite-moe.cpp) reads no deepstack mapping nor
    // rope switch: its rope is always on
    if hp.arch == Arch.Granite {
        // Granite4 Vision: the deepstack feature each layer adds, and how
        // many there are (the unique indices)
        var vals: i32[>..] = [];
        let id = gguf::find_key(m.meta, akey(m, "deepstack_mapping"));
        if id >= 0 {
            let n = gguf::get_arr_n(m.meta, id);
            guard n <= 512 else { abort(str("array length ", n, " for key ", akey(m, "deepstack_mapping"), " > 512")); }
            vals.resize(n, 0);
            gguf::get_arr_i32(m.meta, id, vals);
        }
        hp.deepstack_map.clear();
        for i in 512 { hp.deepstack_map.push(if i < vals.len { vals[i] } else { -1 }); }
        var unique: i32[>..] = [];
        for v in vals { if v >= 0 && !contains(unique, v) { unique.push(v); } }
        hp.n_deepstack_layers = unique.len as u32;
        for v in unique {
            if v > unique.len { abort(str("Invalid deepstack index: ", v, " > ", unique.len)); }
        }
        vocab::get_bool(m.meta, akey(m, "rope.scaling.finetuned"), hp.rope_finetuned);
    }
    get_u32(m, "expert_shared_feed_forward_length", hp.n_ff_shexp, false);    // granitemoe's shared expert
    hp.rope_type = ggml::ROPE_TYPE_NORMAL;
}

// models/minicpm.cpp: granite's graph, with defaults for the older GGUFs
fn load_hparams_minicpm(m: Model&) {
    let hp .= m.hp;
    hp.f_embedding_scale = 12.0;
    hp.f_residual_scale = 1.4 / sqrt(hp.n_layer as f32);
    hp.f_logit_scale = if hp.n_embd != 0 { 256.0 / hp.n_embd } else { 1.0 };
    get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
    get_f32(m, "embedding_scale", hp.f_embedding_scale, false);
    get_f32(m, "residual_scale", hp.f_residual_scale, false);
    get_f32(m, "logit_scale", hp.f_logit_scale, false);
    hp.rope_finetuned = true;
    hp.rope_type = ggml::ROPE_TYPE_NORMAL;
}

// models/plamo3.cpp
fn load_hparams_plamo3(m: Model&) {
    let hp .= m.hp;
    get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
    if get_u32(m, "attention.sliding_window", hp.n_swa, false) && hp.n_swa > 0 {
        hp.swa_type = Swa.Standard;
        get_f32(m, "rope.freq_base_swa", hp.rope_freq_base_train_swa, false);
        load_swa_pattern(m, 8);
    } else {
        hp.swa_type = Swa.None;
    }
    hp.rope_type = ggml::ROPE_TYPE_NEOX;
}

// models/cohere2.cpp: sliding windows; only their layers have rope
fn load_hparams_cohere2(m: Model&) {
    let hp .= m.hp;
    hp.swa_type = Swa.Standard;
    load_swa_pattern(m, 4);
    hp.rope_freq_base_train_swa = hp.rope_freq_base_train;
    hp.rope_freq_scale_train_swa = hp.rope_freq_scale_train;
    get_f32(m, "rope.freq_base_swa", hp.rope_freq_base_train_swa, false);
    get_u32(m, "attention.sliding_window", hp.n_swa);
    get_f32(m, "logit_scale", hp.f_logit_scale);
    get_f32(m, "attention.layer_norm_epsilon", hp.f_norm_eps);
    hp.rope_type = ggml::ROPE_TYPE_NORMAL;
}

// models/pangu-embed.cpp
fn load_hparams_pangu_embed(m: Model&) {
    get_f32(m, "attention.layer_norm_rms_epsilon", m.hp.f_norm_rms_eps);
    m.hp.rope_type = ggml::ROPE_TYPE_NEOX;
}

// models/limite.cpp: value embeddings, exclusive self attention, gates per
// head, learned residual scales, dense (MUDD) connections across layers.
fn load_hparams_limite(m: Model&) {
    let hp .= m.hp;
    get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
    get_f32(m, "attention.scale", hp.f_attention_scale);
    get_f32(m, "attention.xsa_epsilon", hp.f_xsa_eps, false);
    let kc = akey(m, "final_logit_sigmoid_capping");
    let idc = gguf::find_key(m.meta, kc);
    if idc >= 0 {
        let n = gguf::get_arr_n(m.meta, idc);
        guard n <= 3 else { abort(str("array length ", n, " for key ", kc, " > 3")); }
        var vals: f32[>..] = [];
        vals.resize(n, 0.0);
        gguf::get_arr_f32(m.meta, idc, vals);
        for i in n { hp.final_logit_sigmoid_capping[i] = vals[i]; }
    }
    hp.swa_type = Swa.Standard;
    get_u32(m, "attention.sliding_window", hp.n_swa);
    load_swa_pattern(m, 4);
    get_u32(m, "mudd.tap_count", hp.n_mudd_taps, false);
    if hp.n_mudd_taps > 0 {
        get_u32(m, "mudd.feed_forward_length", hp.n_mudd_ff);
        let k = akey(m, "mudd.tap_indices");
        let id = gguf::find_key(m.meta, k);
        guard id >= 0 else { abort(str("key not found in model: ", k)); }
        let n = gguf::get_arr_n(m.meta, id);
        guard n <= 512 else { abort(str("array length ", n, " for key ", k, " > 512")); }
        var vals: i32[>..] = [];
        vals.resize(n, 0);
        gguf::get_arr_i32(m.meta, id, vals);
        for i in 512 { hp.mudd_tap_idx.push(if i < n { vals[i] } else { -1 }); }
    }
    hp.rope_type = ggml::ROPE_TYPE_NORMAL;
}

// models/hrm-text.cpp: a low and a high stack of layers, alternated over
// the same tokens. Each pass has its own cache slots: block_count of them.
fn load_hparams_hrm_text(m: Model&) {
    let hp .= m.hp;
    get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
    get_f32(m, "embedding_scale", hp.f_embedding_scale, false);
    get_u32(m, "hrm.layers_per_stack", hp.n_hrm_layers_per_stack);
    get_u32(m, "hrm.h_cycles", hp.n_hrm_h_cycles);
    get_u32(m, "hrm.l_cycles", hp.n_hrm_l_cycles);
    assert(hp.n_hrm_layers_per_stack > 0 && hp.n_hrm_h_cycles > 0 && hp.n_hrm_l_cycles > 0);
    assert(hp.n_layer == hp.n_hrm_layers_per_stack * hp.n_hrm_h_cycles * (hp.n_hrm_l_cycles + 1));
    hp.rope_type = ggml::ROPE_TYPE_NEOX;
}

// models/spark2-5.cpp: sliding windows with their own rope, a gate per head
fn load_hparams_spark2_5(m: Model&) {
    let hp .= m.hp;
    get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
    get_u32(m, "attention.sliding_window", hp.n_swa);
    hp.swa_type = Swa.Standard;
    let k = akey(m, "attention.sliding_window_pattern");
    let id = gguf::find_key(m.meta, k);
    guard id >= 0 && gguf::get_kv_type(m.meta, id) == gguf::ARRAY else { abort(str("key not found in model: ", k)); }
    load_swa_pattern(m, 0);
    hp.rope_freq_base_train_swa = hp.rope_freq_base_train;
    hp.rope_freq_scale_train_swa = hp.rope_freq_scale_train;
    get_f32(m, "rope.freq_base_swa", hp.rope_freq_base_train_swa, false);
    hp.rope_type = ggml::ROPE_TYPE_NEOX;
}

// models/k2-horizon.cpp: group RMS norms, optional per-head Q/K norms and
// output gate, experts after the leading dense layers and, in those, the
// value experts of MoVA.
fn load_hparams_k2_horizon(m: Model&) {
    let hp .= m.hp;
    get_f32(m, "rope.scaling.yarn_beta_fast", hp.yarn_beta_fast, false);
    get_f32(m, "rope.scaling.yarn_beta_slow", hp.yarn_beta_slow, false);
    get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
    get_u32(m, "attention.group_norm_groups", hp.n_norm_groups, false);
    if hp.n_norm_groups == 0 { hp.n_norm_groups = 1; }
    if hp.n_expert > 0 {
        let n = hp.n_layer as i64;
        hp.n_ff_exp.clear();
        for i in n { hp.n_ff_exp.push(0); }
        get_u32_or_arr(m, "expert_feed_forward_length", hp.n_ff_exp, n);
        get_u32(m, "leading_dense_block_count", hp.n_layer_dense_lead, false);
        get_u32(m, "expert_shared_count", hp.n_expert_shared, false);
        get_u32(m, "expert_shared_feed_forward_length", hp.n_ff_shexp, false);
        get_f32(m, "expert_weights_scale", hp.expert_weights_scale, false);
        vocab::get_bool(m.meta, akey(m, "expert_weights_norm"), hp.expert_weights_norm);
        var gating: u32 = 0;
        get_u32(m, "expert_gating_func", gating, false);
        hp.expert_gating_func = gating_of(gating);
        if hp.expert_gating_func == Gating.None { hp.expert_gating_func = Gating.Sigmoid; }
    }
    // MoVA
    get_u32(m, "attention.value_expert_count", hp.n_value_expert, false);
    get_u32(m, "attention.value_expert_used_count", hp.n_value_expert_used, false);
    if hp.n_value_expert > 0 {
        assert(hp.n_value_expert <= 512 && hp.n_value_expert_used > 0 && hp.n_value_expert_used <= hp.n_value_expert);
    } else {
        assert(hp.n_value_expert_used == 0);
    }
    hp.rope_type = ggml::ROPE_TYPE_NEOX;
}

// models/glm4.cpp: M-RoPE when the file has rope sections (GLM-OCR). The
// NextN (MTP) layers at the end are not run, nor loaded.
fn load_hparams_glm4(m: Model&) {
    let hp .= m.hp;
    get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
    if gguf::find_key(m.meta, akey(m, "rope.dimension_sections")) >= 0 { load_rope_sections(m); }
    var n_nextn: u32 = 0;
    get_u32(m, "nextn_predict_layers", n_nextn, false);
    assert(n_nextn <= hp.n_layer);
    hp.n_layer -= n_nextn;
    let use_mrope = hp.rope_sections[0] > 0 && hp.rope_sections[1] > 0;
    if hp.arch == Arch.Glm4moe {
        // models/glm4-moe.cpp: experts after the leading dense layers, sigmoid gating by default
        hp.n_ff_exp.clear();
        for i in hp.n_layer as i64 + n_nextn { hp.n_ff_exp.push(0); }
        get_u32_or_arr(m, "expert_feed_forward_length", hp.n_ff_exp, hp.n_layer as i64 + n_nextn);
        get_u32(m, "expert_shared_count", hp.n_expert_shared);
        get_u32(m, "leading_dense_block_count", hp.n_layer_dense_lead, false);
        get_f32(m, "expert_weights_scale", hp.expert_weights_scale, false);
        vocab::get_bool(m.meta, akey(m, "expert_weights_norm"), hp.expert_weights_norm);
        var gating: u32 = 0;
        get_u32(m, "expert_gating_func", gating, false);
        hp.expert_gating_func = gating_of(gating);
        if hp.expert_gating_func == Gating.None { hp.expert_gating_func = Gating.Sigmoid; }
        hp.rope_type = if use_mrope { ggml::ROPE_TYPE_MROPE } else { ggml::ROPE_TYPE_NEOX };
        return;
    }
    hp.rope_type = if use_mrope { ggml::ROPE_TYPE_MROPE } else { ggml::ROPE_TYPE_NORMAL };
}

// models/gemma2.cpp
fn load_hparams_gemma2(m: Model&) {
    let hp .= m.hp;
    hp.swa_type = Swa.Standard;
    hp.n_swa = 4096;      // gemma 2's default
    load_swa_pattern(m, 2);
    hp.attn_soft_cap = true;
    hp.rope_freq_base_train_swa = hp.rope_freq_base_train;
    hp.rope_freq_scale_train_swa = hp.rope_freq_scale_train;
    get_f32(m, "rope.freq_base_swa", hp.rope_freq_base_train_swa, false);
    get_u32(m, "attention.sliding_window", hp.n_swa, false);
    get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
    get_f32(m, "attn_logit_softcapping", hp.f_attn_logit_softcapping, false);
    hp.f_final_logit_softcapping = 30.0;
    get_f32(m, "final_logit_softcapping", hp.f_final_logit_softcapping, false);
    // ref: https://github.com/google/gemma_pytorch/blob/014acb7ac4563a5f77c76d7ff98f31b568c16508/gemma/config.py#L173
    let is_27b = hp.n_layer == 46;
    hp.f_attention_scale = if is_27b { 1.0 / sqrt((hp.n_embd / hp.n_head[0]) as f32) }
                           else { 1.0 / sqrt(hp.n_embd_head_k as f32) };
    hp.rope_type = ggml::ROPE_TYPE_NEOX;
}

fn load_hparams_gemma3(m: Model&) {
    let found_swa = get_u32(m, "attention.sliding_window", m.hp.n_swa, false);
    if found_swa && m.hp.n_swa > 0 {
        m.hp.swa_type = Swa.Standard;
        load_swa_pattern(m, 6);
        get_f32(m, "rope.freq_base_swa", m.hp.rope_freq_base_train_swa, false);
    } else {
        m.hp.swa_type = Swa.None;
    }
    m.hp.f_final_logit_softcapping = 0.0;
    get_f32(m, "final_logit_softcapping", m.hp.f_final_logit_softcapping, false);
    get_f32(m, "attention.layer_norm_rms_epsilon", m.hp.f_norm_rms_eps);
    // ref: https://github.com/google/gemma_pytorch/blob/014acb7ac4563a5f77c76d7ff98f31b568c16508/gemma/config.py#L289
    let is_27b = m.hp.n_layer == 62;
    m.hp.f_attention_scale = if is_27b { 1.0 / sqrt((m.hp.n_embd / m.hp.n_head[0]) as f32) }
                             else { 1.0 / sqrt(m.hp.n_embd_head_k as f32) };
    m.hp.rope_type = ggml::ROPE_TYPE_NEOX;
}

// models/llama.cpp
fn load_hparams_llama(m: Model&) {
    get_f32(m, "attention.layer_norm_rms_epsilon", m.hp.f_norm_rms_eps);
    m.hp.rope_type = ggml::ROPE_TYPE_NORMAL;
}

// models/bert.cpp, nomic-bert.cpp, jina-bert-v2.cpp: the LayerNorms' epsilon (the rope NEOX;
// jina-bert-v2 has none, but ALiBi of 8)
fn load_hparams_bert(m: Model&) {
    let hp .= m.hp;
    get_f32(m, "attention.layer_norm_epsilon", hp.f_norm_eps);
    hp.rope_type = ggml::ROPE_TYPE_NEOX;
    if hp.arch == Arch.JinaBertV2 {
        hp.f_max_alibi_bias = 8.0;
        hp.rope_type = -1;
    }
    if hp.arch == Arch.NomicBertMoe { get_u32(m, "moe_every_n_layers", hp.moe_every_n_layers, false); }
}

// models/modern-bert.cpp: a window around each token (symmetric) in two layers of three, with
// its own rope base; the feed-forward GEGLU (erf). Not yet: a decision model's head, an
// activation other than GEGLU (hidden_act), a classifier (a reranker)
fn load_hparams_modern_bert(m: Model&) {
    let hp .= m.hp;
    if get_u32(m, "attention.sliding_window", hp.n_swa, false) && hp.n_swa > 0 {
        hp.swa_type = Swa.Symmetric;
        get_f32(m, "rope.freq_base_swa", hp.rope_freq_base_train_swa, false);
        load_swa_pattern(m, 3, true);
    }
    get_f32(m, "attention.layer_norm_epsilon", hp.f_norm_eps);
    var act: u8[>..] = [];
    if vocab::get_str(m.meta, akey(m, "hidden_act"), act) && act != "geglu_erf" { abort(str("modern-bert: hidden_act ", act, ": not ported yet")); }
    var n_dec: u32 = 0;
    if get_u32(m, "decision_block_count", n_dec, false) && n_dec > 0 { abort("modern-bert: a decision model: not ported yet"); }
    // a reranker: the mean of the tokens unless said otherwise, GELU after the dense layer
    var cpt: u32 = 0;
    if !get_u32(m, "classifier.pooling_type", cpt, false) { hp.cls_pool_mean = true; }
    var act: u8[>..] = [];
    if !vocab::get_str(m.meta, akey(m, "classifier.activation"), act) { hp.cls_act = 1; }
    hp.rope_type = ggml::ROPE_TYPE_NEOX;
}

fn load_tensors_modern_bert(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.tok_norm = tensor(m, "token_embd_norm.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    for il in m.hp.n_layer as i64 {
        // the first layer's attention reads its input unnormed
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm", il != 0), .. };
        ly.wqkv = layer_tensor(m, il, "attn_qkv");
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.ffn_up = layer_tensor(m, il, "ffn_up");
        ly.ffn_down = layer_tensor(m, il, "ffn_down");
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        m.layers.push(ly);
    }
    m.cls_out = tensor(m, "cls.output.weight", false);
    m.cls_out_b = tensor(m, "cls.output.bias", false);
    m.cls = tensor(m, "cls.weight", false);
    m.cls_norm = tensor(m, "cls.norm.weight", false);
}

// models/neo-bert.cpp: RMS pre-norms, a fused QKV without bias, a SwiGLU feed-forward in
// one up tensor, the final norm the encoder's (enc.output_norm); a classifier for rank pooling
fn load_tensors_neo_bert(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.cls = tensor(m, "cls.weight", false);
    m.cls_b = tensor(m, "cls.bias", false);
    m.cls_out = tensor(m, "cls.output.weight", false);
    m.cls_out_b = tensor(m, "cls.output.bias", false);
    m.output_norm_enc = tensor(m, "enc.output_norm.weight");
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        ly.wqkv = layer_tensor(m, il, "attn_qkv");
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        ly.ffn_up = layer_tensor(m, il, "ffn_up");
        ly.ffn_down = layer_tensor(m, il, "ffn_down");
        m.layers.push(ly);
    }
}

// models/kokoro.cpp: the PL-BERT phoneme encoder of Kokoro's pipeline (an ALBERT): token and
// position embeddings of a small width (the token rows padded to n_embd by the converter),
// normed, projected to n_embd; one layer, stored once, applied n_layer times (here the same
// tensors in each of m.layers); no head, the token embeddings stand for its output
fn load_tensors_kokoro(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.pos_embd = tensor(m, "position_embd.weight");
    m.tok_norm = tensor(m, "token_embd_norm.weight");
    m.tok_norm_b = tensor(m, "token_embd_norm.bias");
    m.tok_embd_proj = tensor(m, "token_embd_proj.weight");
    m.tok_embd_proj_b = tensor(m, "token_embd_proj.bias");
    m.output = m.tok_embd;
    var ly = Layer { attn_norm: layer_tensor(m, 0, "attn_output_norm"), .. };
    load_qkv(m, 0, ly);
    ly.wo = layer_tensor(m, 0, "attn_output");
    ly.bo = layer_bias(m, 0, "attn_output");
    ly.attn_norm_b = layer_bias(m, 0, "attn_output_norm");
    ly.ffn_up = layer_tensor(m, 0, "ffn_up");
    ly.ffn_up_b = layer_bias(m, 0, "ffn_up");
    ly.ffn_down = layer_tensor(m, 0, "ffn_down");
    ly.ffn_down_b = layer_bias(m, 0, "ffn_down");
    ly.ffn_norm = layer_tensor(m, 0, "layer_output_norm");
    ly.ffn_norm_b = layer_bias(m, 0, "layer_output_norm");
    for il in m.hp.n_layer as i64 { m.layers.push(ly); }
}

// models/tiny-voca.cpp: LayerNorms with biases, a biased attention, a depthwise
// convolution of 7 taps over time before a GELU feed-forward; no head, the token
// embeddings stand in for it
fn load_tensors_tiny_voca(m: Model&) {
    // (mtmd's frame stacks have none: their input is embeddings, their logits unread)
    m.tok_embd = tensor(m, "token_embd.weight", owned_prefix.len == 0);
    m.output_norm = tensor(m, "output_norm.weight");
    m.output_norm_b = tensor(m, "output_norm.bias");
    m.output = m.tok_embd;
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        ly.attn_norm_b = layer_bias(m, il, "attn_norm");
        load_qkv(m, il, ly);
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.bo = layer_bias(m, il, "attn_output");
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        ly.ffn_norm_b = layer_bias(m, il, "ffn_norm");
        ly.ssm_conv1d = layer_tensor(m, il, "ssm_conv1d");
        ly.ssm_conv1d_b = layer_bias(m, il, "ssm_conv1d");
        ly.ffn_up = layer_tensor(m, il, "ffn_up");
        ly.ffn_up_b = layer_bias(m, il, "ffn_up");
        ly.ffn_down = layer_tensor(m, il, "ffn_down");
        ly.ffn_down_b = layer_bias(m, il, "ffn_down");
        m.layers.push(ly);
    }
}

// nomic-bert-moe: the layers of experts (moe_every_n_layers)
fn bert_moe_layer(hp: HParams&, il: i64) -> bool { hp.moe_every_n_layers > 0 && il % hp.moe_every_n_layers as i64 == 1 }

// models/bert.cpp, nomic-bert.cpp: the embeddings of the tokens, of their type and (bert)
// of their position, normed; each layer's attention (biased) and feed-forward (bert: GELU
// with biases; nomic-bert: SwiGLU), each followed by its LayerNorm (attn_output_norm and
// layer_output_norm, kept in attn_norm and ffn_norm)
fn load_tensors_bert(m: Model&) {
    let arch = m.hp.arch;
    let jina = arch == Arch.JinaBertV2;
    if vocab::n_token_types == 0 && !jina { abort(str(arch_name_of(arch), " model needs to define token type count")); }
    m.tok_embd = tensor(m, "token_embd.weight");
    m.type_embd = tensor(m, "token_types.weight", jina);
    if arch == Arch.Bert { m.pos_embd = tensor(m, "position_embd.weight"); }
    if arch == Arch.Bert {
        // a reranker's classifier head: a dense layer (with tanh), then the output's
        m.cls = tensor(m, "cls.weight", false);
        m.cls_b = tensor(m, "cls.bias", false);
        m.cls_out = tensor(m, "cls.output.weight", false);
        m.cls_out_b = tensor(m, "cls.output.bias", false);
    }
    if jina {
        m.cls = tensor(m, "cls.weight", false);
        m.cls_b = tensor(m, "cls.bias", false);
    }
    m.tok_norm = tensor(m, "token_embd_norm.weight");
    m.tok_norm_b = tensor(m, "token_embd_norm.bias");
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_output_norm"), .. };
        load_qkv(m, il, ly);
        if jina {
            ly.attn_q_norm = layer_tensor(m, il, "attn_q_norm", false);
            ly.attn_q_norm_b = layer_bias(m, il, "attn_q_norm");
            ly.attn_k_norm = layer_tensor(m, il, "attn_k_norm", false);
            ly.attn_k_norm_b = layer_bias(m, il, "attn_k_norm");
            ly.attn_norm_2 = layer_tensor(m, il, "attn_norm_2", false);
            ly.attn_norm_2_b = layer_bias(m, il, "attn_norm_2");
            ly.ffn_gate = layer_tensor(m, il, "ffn_gate", false);
        }
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.bo = layer_tensor(m, il, "attn_output", jina, "bias");
        ly.attn_norm_b = layer_tensor(m, il, "attn_output_norm", true, "bias");
        if bert_moe_layer(m.hp, il) {
            ly.ffn_up_exps = layer_tensor(m, il, "ffn_up_exps");
            ly.ffn_down_exps = layer_tensor(m, il, "ffn_down_exps");
            ly.ffn_gate_inp = layer_tensor(m, il, "ffn_gate_inp");
        } else {
            ly.ffn_up = layer_tensor(m, il, "ffn_up");
            ly.ffn_up_b = layer_bias(m, il, "ffn_up");
            ly.ffn_down = layer_tensor(m, il, "ffn_down");
            ly.ffn_down_b = layer_tensor(m, il, "ffn_down", jina, "bias");
        }
        if arch == Arch.NomicBert { ly.ffn_gate = layer_tensor(m, il, "ffn_gate"); }
        ly.ffn_norm = layer_tensor(m, il, "layer_output_norm");
        ly.ffn_norm_b = layer_tensor(m, il, "layer_output_norm", true, "bias");
        m.layers.push(ly);
    }
}

// models/llada-moe.cpp, rnd1.cpp: qwen3moe's settings, the experts' size
// per layer
fn load_hparams_diffusion_moe(m: Model&) {
    let hp .= m.hp;
    hp.n_ff_exp.clear();
    for i in hp.n_layer as i64 { hp.n_ff_exp.push(0); }
    get_u32_or_arr(m, "expert_feed_forward_length", hp.n_ff_exp, hp.n_layer, false);
    load_hparams_qwen(m);
}

// models/qwen2.cpp, models/qwen3.cpp
fn load_hparams_qwen(m: Model&) {
    get_f32(m, "attention.layer_norm_rms_epsilon", m.hp.f_norm_rms_eps);
    m.hp.rope_type = ggml::ROPE_TYPE_NEOX;
}

// models/aion.cpp: qwen3 with a sliding window on the layers its pattern
// flags (one flag per layer), roped with a base of their own.
fn load_hparams_aion(m: Model&) {
    let hp .= m.hp;
    get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
    get_u32(m, "attention.sliding_window", hp.n_swa);
    let id = gguf::find_key(m.meta, akey(m, "attention.sliding_window_pattern"));
    let n_pattern = if id >= 0 && gguf::get_kv_type(m.meta, id) == gguf::ARRAY { gguf::get_arr_n(m.meta, id) } else { 0 };
    if n_pattern != hp.n_layer || hp.n_swa == 0 || hp.n_swa > 2147483647 {
        abort("Aion requires a positive sliding window and one attention flag per layer");
    }
    load_swa_pattern(m, 0);
    var any = false;
    for il in hp.n_layer as i64 { any = any || hp.is_swa[il]; }
    hp.swa_type = if any { Swa.Standard } else { Swa.None };
    get_f32(m, "rope.freq_base_swa", hp.rope_freq_base_train_swa);
    hp.rope_type = ggml::ROPE_TYPE_NEOX;
}

// models/apertus.cpp: QK-normed attention and an up projection through
// xIELU, whose parameters (keys without the architecture's prefix) can
// change per layer.
fn load_hparams_apertus(m: Model&) {
    let hp .= m.hp;
    get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
    get_f32_per_layer(m, "xielu.alpha_n", hp.xielu_alpha_n, true, false);
    get_f32_per_layer(m, "xielu.alpha_p", hp.xielu_alpha_p, true, false);
    get_f32_per_layer(m, "xielu.beta", hp.xielu_beta, true, false);
    get_f32_per_layer(m, "xielu.eps", hp.xielu_eps, true, false);
    get_u32(m, "vocab_size_out", hp.n_vocab_out, false);
    hp.rope_type = ggml::ROPE_TYPE_NEOX;
}

// models/ergo.cpp: sliding windows by a pattern, the full layers NoPE (the
// sliding ones rope), leading dense layers, then experts with a selection
// bias and a shared expert.
fn load_hparams_ergo(m: Model&) {
    let hp .= m.hp;
    get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
    get_u32(m, "leading_dense_block_count", hp.n_layer_dense_lead);
    hp.n_ff_exp.clear();
    for i in hp.n_layer as i64 { hp.n_ff_exp.push(0); }
    get_u32_or_arr(m, "expert_feed_forward_length", hp.n_ff_exp, hp.n_layer);
    get_u32(m, "expert_shared_feed_forward_length", hp.n_ff_shexp);
    var gating: u32 = 0;
    get_u32(m, "expert_gating_func", gating, false);
    hp.expert_gating_func = if gating == 0 { Gating.Sigmoid } else { gating_of(gating) };
    get_f32(m, "expert_weights_scale", hp.expert_weights_scale);
    if !vocab::get_bool(m.meta, akey(m, "expert_weights_norm"), hp.expert_weights_norm) {
        abort(str("key not found in model: ", akey(m, "expert_weights_norm")));
    }
    if hp.n_layer_dense_lead > hp.n_layer { abort("ergo: leading_dense_block_count exceeds the layer count"); }
    get_u32(m, "attention.sliding_window", hp.n_swa);
    hp.swa_type = Swa.Standard;
    load_swa_pattern(m, 4);
    hp.rope_freq_base_train_swa = hp.rope_freq_base_train;
    hp.rope_freq_scale_train_swa = hp.rope_freq_scale_train;
    hp.rope_type = ggml::ROPE_TYPE_NORMAL;
}

// models/minicpm5-moe.cpp: leading dense layers, then experts chosen with a
// selection bias (sigmoid by default) and shared experts.
fn load_hparams_minicpm5_moe(m: Model&) {
    let hp .= m.hp;
    if hp.n_embd_head_k != hp.n_embd_head_v { abort("MiniCPM5 MoE requires equal key and value head sizes"); }
    get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
    get_u32(m, "leading_dense_block_count", hp.n_layer_dense_lead);
    hp.n_ff_exp.clear();
    for i in hp.n_layer as i64 { hp.n_ff_exp.push(0); }
    get_u32_or_arr(m, "expert_feed_forward_length", hp.n_ff_exp, hp.n_layer);
    get_u32(m, "expert_shared_count", hp.n_expert_shared);
    get_f32(m, "expert_weights_scale", hp.expert_weights_scale);
    if !vocab::get_bool(m.meta, akey(m, "expert_weights_norm"), hp.expert_weights_norm) {
        abort(str("key not found in model: ", akey(m, "expert_weights_norm")));
    }
    var gating: u32 = 0;
    get_u32(m, "expert_gating_func", gating, false);
    hp.expert_gating_func = if gating == 0 { Gating.Sigmoid } else { gating_of(gating) };
    hp.rope_type = ggml::ROPE_TYPE_NEOX;
}

// models/raon1-mini.cpp: Raon delta attention layers (head_count_kv 0)
// and NoPE MLA layers (one KV head) inside mHC streams mixed through
// Helmert coordinates; SiTU feed-forwards, experts with a selection bias.
fn load_hparams_raon1(m: Model&) {
    let hp .= m.hp;
    get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
    get_u32(m, "attention.key_length_mla", hp.n_embd_head_k_mla);
    get_u32(m, "attention.value_length_mla", hp.n_embd_head_v_mla);
    get_u32(m, "attention.q_lora_rank", hp.n_lora_q);
    get_u32(m, "attention.kv_lora_rank", hp.n_lora_kv);
    get_u32(m, "ssm.conv_kernel", hp.ssm_d_conv);
    get_u32(m, "kda.head_dim", hp.n_embd_head_kda);
    get_f32(m, "kda.gate_lower_bound", hp.kda_gate_lower_bound, false);
    var n_rda = 0;
    for il in hp.n_layer as i64 {
        hp.is_recr[il] = hp.n_head_kv[il] == 0;
        if hp.is_recr[il] { n_rda++; }
        if !hp.is_recr[il] && hp.n_head_kv[il] != 1 {
            abort(str("Raon-1 mini MLA layers must have one KV head, layer ", il, " has ", hp.n_head_kv[il]));
        }
    }
    if n_rda == 0 || n_rda == hp.n_layer {
        abort(str("Raon-1 mini needs both RDA and MLA layers, got ", n_rda, " RDA of ", hp.n_layer, " layers"));
    }
    hp.n_ff_exp.clear();
    for i in hp.n_layer as i64 { hp.n_ff_exp.push(0); }
    get_u32_or_arr(m, "expert_feed_forward_length", hp.n_ff_exp, hp.n_layer);
    get_u32(m, "expert_shared_count", hp.n_expert_shared);
    get_u32(m, "leading_dense_block_count", hp.n_layer_dense_lead);
    get_f32(m, "expert_weights_scale", hp.expert_weights_scale);
    if !vocab::get_bool(m.meta, akey(m, "expert_weights_norm"), hp.expert_weights_norm) {
        abort(str("key not found in model: ", akey(m, "expert_weights_norm")));
    }
    var gating: u32 = 0;
    get_u32(m, "expert_gating_func", gating);
    hp.expert_gating_func = gating_of(gating);
    get_f32(m, "attention.latent_norm_rms_epsilon", hp.f_norm_rms_eps_latent);
    get_u32(m, "ssm.time_step_rank", hp.ssm_dt_rank);
    get_u32(m, "hyper_connection.count", hp.hc_mult);
    get_f32(m, "hyper_connection.epsilon", hp.hc_eps);
    get_f32(m, "hyper_connection.magnitude", hp.hc_magnitude);
    get_f32(m, "activation.situ_beta", hp.situ_beta);
    get_f32(m, "activation.situ_linear_beta", hp.situ_linear_beta);
    // the Raon router normalizes the chosen scores by their sum + 1e-20
    hp.expert_weights_norm_eps = 1e-20;
    let bad = "invalid Raon-1 mini hyperparameters: ";
    if hp.hc_mult < 2 || hp.hc_mult > 8 { abort(str(bad, "hyper_connection.count ", hp.hc_mult, " is not in [2, 8]")); }
    if hp.ssm_d_conv != 4 { abort(str(bad, "ssm.conv_kernel ", hp.ssm_d_conv, " is not 4")); }
    if hp.ssm_dt_rank == 0 { abort(str(bad, "ssm.time_step_rank is 0")); }
    if hp.n_lora_q == 0 || hp.n_lora_kv == 0 { abort(str(bad, "q_lora_rank or kv_lora_rank is 0")); }
    if hp.n_embd_head_v != hp.n_lora_kv { abort(str(bad, "the MLA value length ", hp.n_embd_head_v, " is not kv_lora_rank ", hp.n_lora_kv)); }
    if hp.n_embd_head_k_mla <= hp.n_rot { abort(str(bad, "the MLA key length ", hp.n_embd_head_k_mla, " is not larger than the RoPE dimension ", hp.n_rot)); }
    if !(hp.f_norm_rms_eps_latent > 0.0 && hp.hc_eps > 0.0) { abort(str(bad, "a normalization epsilon is not positive")); }
    if !(hp.hc_magnitude > 0.0) { abort(str(bad, "hyper_connection.magnitude is not positive")); }
    if !(hp.situ_beta > 0.0 && hp.situ_linear_beta > 0.0) { abort(str(bad, "a SiTU beta is not positive")); }
    if hp.n_layer_dense_lead > hp.n_layer { abort(str(bad, "leading_dense_block_count ", hp.n_layer_dense_lead, " is larger than block_count ", hp.n_layer)); }
    let hd = hp.n_embd_head_kda;
    if hd != 16 && hd != 32 && hd != 64 && hd != 128 { abort(str(bad, "RDA head dimension ", hd, " is not 16, 32, 64 or 128")); }
    hp.rope_type = -1;
}

// The length of an array key of the architecture, -1 when missing.
// llama_model_cls_label: the classifier's label i, empty if it has none.
fn cls_label(m: Model&, i: i64, out: u8[>..]&) {
    let id = gguf::find_key(m.meta, akey(m, "classifier.output_labels"));
    if id >= 0 && gguf::get_kv_type(m.meta, id) == gguf::ARRAY && i < gguf::get_arr_n(m.meta, id) { gguf::get_arr_str(m.meta, id, i, out); }
}

fn arr_len(m: Model&, key: const u8[:]) -> i64 {
    let id = gguf::find_key(m.meta, akey(m, key));
    return if id >= 0 && gguf::get_kv_type(m.meta, id) == gguf::ARRAY { gguf::get_arr_n(m.meta, id) } else { -1 };
}

// models/hy-v4-flash.cpp: hy_v4's iHC, gated MLA with sinks over one
// geometry for its sparse (DSA, a pooled indexer) and sliding-window layers,
// sandwich norms, latent experts, optional M-RoPE and Engram.
fn load_hparams_hy_v4_flash(m: Model&) {
    let hp .= m.hp;
    get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
    get_u32(m, "leading_dense_block_count", hp.n_layer_dense_lead, false);
    get_u32(m, "attention.q_lora_rank", hp.n_lora_q);
    get_u32(m, "attention.kv_lora_rank", hp.n_lora_kv);
    get_u32(m, "attention.key_length_mla", hp.n_embd_head_k_mla);
    get_u32(m, "attention.value_length_mla", hp.n_embd_head_v_mla);
    hp.n_ff_exp.clear();
    for i in hp.n_layer as i64 { hp.n_ff_exp.push(0); }
    get_u32_or_arr(m, "expert_feed_forward_length", hp.n_ff_exp, hp.n_layer);
    get_u32(m, "expert_shared_count", hp.n_expert_shared);
    get_f32(m, "expert_weights_scale", hp.expert_weights_scale, false);
    vocab::get_bool(m.meta, akey(m, "expert_weights_norm"), hp.expert_weights_norm);
    var gating: u32 = 0;
    get_u32(m, "expert_gating_func", gating, false);
    hp.expert_gating_func = gating_of(gating);
    get_u32(m, "expert_latent_length", hp.n_expert_latent, false);
    // the routed experts only; the shared and dense FFNs are not clamped
    get_f32_per_layer(m, "swiglu_clamp_exp", hp.swiglu_clamp_exp, false);
    get_u32(m, "hyper_connection.count", hp.hc_mult);
    get_f32(m, "hyper_connection.epsilon", hp.hc_eps);
    get_f32(m, "hyper_connection.magnitude", hp.hc_magnitude);
    hp.swa_type = Swa.Standard;
    get_u32(m, "attention.sliding_window", hp.n_swa);
    get_f32(m, "rope.freq_base_swa", hp.rope_freq_base_train_swa);
    hp.rope_freq_scale_train_swa = hp.rope_freq_scale_train;
    let idp = gguf::find_key(m.meta, akey(m, "attention.sliding_window_pattern"));
    guard idp >= 0 && gguf::get_kv_type(m.meta, idp) == gguf::ARRAY else { abort(str("key not found in model: ", akey(m, "attention.sliding_window_pattern"))); }
    load_swa_pattern(m, 0);
    // the sections only for the VL path (M-RoPE); a text-only file runs the normal rope
    if gguf::find_key(m.meta, akey(m, "rope.dimension_sections")) >= 0 { load_rope_sections(m); }
    let mrope = hp.rope_sections[0] != 0 || hp.rope_sections[1] != 0 || hp.rope_sections[2] != 0 || hp.rope_sections[3] != 0;
    if mrope {
        let s = hp.rope_sections;
        if s[0] < 0 || s[1] < 0 || s[2] < 0 || s[3] < 0 || 2 * (s[0] + s[1] + s[2] + s[3]) as i64 != hp.n_rot {
            abort("hy_v4_flash: rope sections must sum to n_rot / 2");
        }
    }
    // the sparse layers select their context with a pooled indexer
    get_u32(m, "attention.indexer.top_k", hp.indexer_top_k);
    get_u32(m, "attention.indexer.head_count", hp.indexer_n_head);
    get_u32(m, "attention.indexer.key_length", hp.indexer_head_size);
    get_u32(m, "attention.indexer.kpool", hp.indexer_kpool);
    vocab::get_bool(m.meta, akey(m, "attention.indexer.kpool_select_tail"), hp.indexer_kpool_select_tail);
    hp.indexer_kpool_row = 2;   // value | gate
    var types: u32[..512] = [];
    for il in hp.n_layer as i64 { types.push(0); }
    get_u32_or_arr(m, "attention.indexer.types", types, hp.n_layer, false);
    hp.indexer_full.clear();
    var any = false;
    for il in hp.n_layer as i64 { hp.indexer_full.push(types[il] != 0); any = any || types[il] != 0; }
    if !any { abort("hy_v4_flash: no layer owns an indexer"); }
    if hp.indexer_kpool < 2 || hp.indexer_top_k % hp.indexer_kpool != 0 {
        abort(str("hy_v4_flash: indexer top_k ", hp.indexer_top_k, " must be a multiple of the pool size ", hp.indexer_kpool));
    }
    if hp.indexer_kpool_select_tail && hp.indexer_top_k / hp.indexer_kpool < 2 {
        abort("hy_v4_flash: indexer top_k must reserve at least one history group and one tail group");
    }
    for il in hp.n_layer as i64 {
        guard hp.indexer_full[il] else { continue; }
        if hp.is_swa[il] { abort(str("hy_v4_flash: layer ", il, " is a sliding-window layer and cannot own an indexer")); }
        if hp.n_rot >= hp.indexer_head_size {
            abort(str("hy_v4_flash: layer ", il, " indexer key length ", hp.indexer_head_size, " must be larger than the rope dimension ", hp.n_rot));
        }
    }
    if !is_mla(hp) { abort("hy_v4_flash requires MLA"); }
    var swa_any = false;
    for il in hp.n_layer as i64 { swa_any = swa_any || hp.is_swa[il]; }
    if !swa_any { abort("hy_v4_flash: no sliding-window layer, expected a hybrid stack"); }
    // both layer types share one MLA geometry, only the head count differs
    var k_swa: u32 = 0;
    var v_swa: u32 = 0;
    get_u32(m, "attention.key_length_mla_swa", k_swa, false);
    get_u32(m, "attention.value_length_mla_swa", v_swa, false);
    if (k_swa != 0 && k_swa != hp.n_embd_head_k_mla) || (v_swa != 0 && v_swa != hp.n_embd_head_v_mla) {
        abort(str("hy_v4_flash: needs one MLA geometry for both layer types, but the sliding-window layers declare key/value ",
                  k_swa, "/", v_swa, " against ", hp.n_embd_head_k_mla, "/", hp.n_embd_head_v_mla));
    }
    for il in hp.n_layer as i64 {
        if hp.n_head_kv[il] != 1 { abort(str("hy_v4_flash: layer ", il, " has n_head_kv ", hp.n_head_kv[il], ", expected 1 for MLA")); }
    }
    // Engram (optional): deepseek41's n-gram hash tables, one module per Engram layer
    hp.is_ple.clear();
    for il in hp.n_layer as i64 { hp.is_ple.push(false); }
    hp.ple_n_heads = 0;
    let ide = gguf::find_key(m.meta, akey(m, "ple.layers"));
    if ide >= 0 && gguf::get_arr_n(m.meta, ide) > 0 {
        var e_layers: i32[>..] = [];
        get_u32_list(m, "ple.layers", e_layers);
        get_u32(m, "ple.ngram_size", hp.ple_ngram_size);
        get_u32(m, "ple.heads_per_ngram", hp.ple_heads_per_ngram);
        get_u32(m, "embedding_length_per_layer_input", hp.n_embd_per_layer);
        let n_e = e_layers.len;
        let n_gram = hp.ple_ngram_size as i64;
        let n_cols = if n_gram >= 2 { (n_gram - 1) * hp.ple_heads_per_ngram } else { 0 };
        let ok = arr_len(m, "ple.layer_multipliers") == n_e * n_gram && arr_len(m, "ple.head_vocab_sizes") == n_e * n_cols &&
                 arr_len(m, "ple.head_offsets") == n_e * n_cols;
        get_u32(m, "engram.pad_token_id", hp.engram_pad_id);
        get_u32_list(m, "engram.token_map", engram_token_map);
        if n_cols == 0 || hp.n_embd_per_layer == 0 || !ok || n_e * n_cols > 32 || n_e * n_gram > 32 || hp.engram_pad_id >= engram_token_map.len {
            abort("hy_v4_flash engram metadata is inconsistent");
        }
        get_u64_arr(m, "ple.layer_multipliers", hp.ple_mult, n_e * n_gram);
        get_u64_arr(m, "ple.head_offsets", hp.ple_head_off, n_e * n_cols);
        get_u64_arr(m, "ple.head_vocab_sizes", hp.ple_head_vocab, n_e * n_cols);
        for e in n_e {
            if e_layers[e] >= hp.n_layer as i32 || (e > 0 && e_layers[e] <= e_layers[e - 1]) {
                abort(str("hy_v4_flash engram layer ", e_layers[e], " is out of range or out of order"));
            }
            hp.is_ple[e_layers[e]] = true;
        }
        for col in n_e * n_cols {
            // a bucket count of 0 traps in the hash; row ids are int32
            if hp.ple_head_vocab[col] < 2 || hp.ple_head_off[col] > 2147483647 || hp.ple_head_vocab[col] > 2147483647 - hp.ple_head_off[col] {
                abort(str("hy_v4_flash engram head ", col, ": bucket range out of range"));
            }
        }
        hp.ple_n_heads = n_cols;
    }
    hp.rope_type = if mrope { ggml::ROPE_TYPE_IMROPE } else { ggml::ROPE_TYPE_NORMAL };
}

// The four M-RoPE sections (get_key_or_arr of rope.dimension_sections).
fn load_rope_sections(m: Model&) {
    let k = akey(m, "rope.dimension_sections");
    let id = gguf::find_key(m.meta, k);
    guard id >= 0 else { abort(str("key not found in model: ", k)); }
    let n = gguf::get_arr_n(m.meta, id);
    guard n >= 4 else { abort(str("array length ", n, " for key ", k, " < 4")); }
    var vals: i32[>..] = [];
    vals.resize(n, 0);
    gguf::get_arr_i32(m.meta, id, vals);
    for i in 4 { m.hp.rope_sections[i] = vals[i]; }
}

// models/qwen2vl.cpp, models/qwen3vl.cpp: the text model, with M-RoPE
// (qwen3tts.cpp: qwen3vl's).
// qwen2vl does not read the norm's epsilon (it stays 0, as in llama.cpp).
fn load_hparams_qwenvl(m: Model&) {
    let hp .= m.hp;
    if hp.arch == Arch.Qwen2vl { get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps); }
    if hp.arch == Arch.Qwen3vl || hp.arch == Arch.Qwen3vlmoe || hp.arch == Arch.Qwen3tts {
        get_u32(m, "n_deepstack_layers", hp.n_deepstack_layers, false);
        get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
    }
    load_rope_sections(m);
    hp.rope_type = if hp.arch == Arch.Qwen2vl { ggml::ROPE_TYPE_MROPE } else { ggml::ROPE_TYPE_IMROPE };
}

// models/qwen35.cpp: every full_attention_interval-th layer attends, the
// others are gated delta nets.
fn load_hparams_qwen35(m: Model&) {
    let hp .= m.hp;
    get_f32(m, "attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps);
    // qwen3next: no rope sections, a NEOX rope
    if hp.arch != Arch.Qwen3next { load_rope_sections(m); }
    get_u32(m, "ssm.conv_kernel", hp.ssm_d_conv);
    get_u32(m, "ssm.inner_size", hp.ssm_d_inner);
    get_u32(m, "ssm.state_size", hp.ssm_d_state);
    get_u32(m, "ssm.time_step_rank", hp.ssm_dt_rank);
    get_u32(m, "ssm.group_count", hp.ssm_n_group);
    var n_nextn: u32 = 0;
    if get_u32(m, "nextn_predict_layers", n_nextn, false) && n_nextn > 0 { abort(str(arch_name_of(hp.arch), " MTP layers: not ported yet")); }
    if hp.arch == Arch.Qwen35moe || hp.arch == Arch.Qwen3next { get_u32(m, "expert_shared_feed_forward_length", hp.n_ff_shexp, false); }
    // the recurrent (linear attention) layers, given or every one but each
    // full_attention_interval-th
    var recr: u32[..512] = [];
    for il in hp.n_layer as i64 { recr.push(0); }
    if get_u32_or_arr(m, "attention.recurrent_layers", recr, hp.n_layer, false) {
        for il in hp.n_layer as i64 { hp.is_recr[il] = recr[il] != 0; }
    } else {
        var interval: u32 = 4;
        get_u32(m, "full_attention_interval", interval, false);
        for il in hp.n_layer as i64 { hp.is_recr[il] = (il + 1) % interval != 0; }
    }
    hp.rope_type = if hp.arch == Arch.Qwen3next { ggml::ROPE_TYPE_NEOX } else { ggml::ROPE_TYPE_IMROPE };
}

// models/lfm2.cpp: a layer without KV heads is a short convolution.
fn load_hparams_lfm2(m: Model&) {
    get_u32(m, "shortconv.l_cache", m.hp.n_shortconv_l_cache);
    get_f32(m, "attention.layer_norm_rms_epsilon", m.hp.f_norm_rms_eps);
    for il in m.hp.n_layer as i64 { m.hp.is_recr[il] = m.hp.n_head_kv[il] == 0; }
    var n_decision: u32 = 0;
    if get_u32(m, "decision.block_count", n_decision, false) && n_decision > 0 { abort("lfm2 decision heads: not ported yet"); }
    if get_u32(m, "attention.sliding_window", m.hp.n_swa, false) && m.hp.n_swa > 0 {
        m.hp.swa_type = Swa.Standard;
        for il in m.hp.n_layer as i64 { m.hp.is_swa[il] = !m.hp.is_recr[il]; }
    }
    m.hp.rope_type = ggml::ROPE_TYPE_NEOX;
}

// models/lfm3.cpp: lfm2's short convolutions, and attention that mixes
// full and sliding window layers.
fn load_hparams_lfm3(m: Model&) {
    get_u32(m, "shortconv.l_cache", m.hp.n_shortconv_l_cache);
    get_f32(m, "attention.layer_norm_rms_epsilon", m.hp.f_norm_rms_eps);
    for il in m.hp.n_layer as i64 { m.hp.is_recr[il] = m.hp.n_head_kv[il] == 0; }
    load_swa_pattern(m, 0);
    var any = false;
    for s in m.hp.is_swa { if s { any = true; } }
    guard any else { abort("LFM3 requires sliding window attention layers"); }
    m.hp.swa_type = Swa.Standard;
    get_u32(m, "attention.sliding_window", m.hp.n_swa);
    get_f32(m, "rope.freq_base_swa", m.hp.rope_freq_base_train_swa);
    var causal = true;
    if vocab::get_bool(m.meta, akey(m, "attention.causal"), causal) && !causal { abort("lfm3 decision models: not ported yet"); }
    m.hp.rope_type = ggml::ROPE_TYPE_NEOX;
}

// The size of a recurrent layer's convolution state (n_embd_r).
fn n_embd_r(hp: HParams&) -> i64 {
    if hp.wkv_head_size != 0 { return hp.token_shift_count as i64 * hp.n_embd; }     // rwkv
    if hp.n_sconv_channels != 0 { return hp.n_sconv_channels as i64 * (hp.n_shortconv_l_cache - 1); }    // inkling2
    if hp.n_shortconv_l_cache != 0 { return hp.n_embd as i64 * (hp.n_shortconv_l_cache - 1); }
    if hp.n_cca_qk != 0 { return 2 * (hp.ssm_d_conv as i64 - 1) * hp.n_cca_qk; }      // zaya1: both convolutions' history
    if hp.n_embd_head_kda != 0 {
        // KDA: Q, K and V's convolutions' history
        let d_inner = hp.n_head[0] as i64 * hp.n_embd_head_kda;
        return 3 * (if hp.ssm_d_conv > 0 { hp.ssm_d_conv as i64 - 1 } else { 3 }) * d_inner;
    }
    let d_conv: i64 = if hp.ssm_d_conv > 0 { hp.ssm_d_conv as i64 - 1 } else { 0 };
    return d_conv * (hp.ssm_d_inner + 2 * hp.ssm_n_group as i64 * hp.ssm_d_state);
}

// qwen4exp's PLE layer: its convolution's history, a row of its own (ple_conv_state)
fn ple_conv_state(hp: HParams&) -> i64 {
    guard hp.ple_n_heads > 0 && hp.ple_conv_kernel > 0 else { return 0; }
    return (hp.ple_conv_kernel as i64 - 1) * hp.ple_ngram_size * hp.hc_mult * hp.n_embd;
}

// A u64 array key's first n values.
fn get_u64_arr(m: Model&, key: const u8[:], out: u64[..32]&, n: i64) {
    let k = akey(m, key);
    let id = gguf::find_key(m.meta, k);
    guard id >= 0 && gguf::get_kv_type(m.meta, id) == gguf::ARRAY else { abort(str("array key not found in model: ", k)); }
    if gguf::get_arr_n(m.meta, id) < n { abort(str(k, " has ", gguf::get_arr_n(m.meta, id), " entries, but at least ", n, " are required")); }
    var all: u64[>..] = [];
    all.resize(gguf::get_arr_n(m.meta, id), 0);
    gguf::get_arr_u64(m.meta, id, all);
    out.clear();
    for i in n { out.push(all[i]); }
}

// The size of a recurrent layer's other state, a gated delta net's (n_embd_s).
fn n_embd_s(hp: HParams&) -> i64 {
    if hp.wkv_head_size != 0 { return hp.n_embd as i64 * hp.wkv_head_size; }       // rwkv
    if hp.n_cca_qk != 0 { return n_embd_v_gqa(hp, 0) / 2; }                           // zaya1: the previous token's delayed value
    if hp.n_embd_head_kda != 0 { return hp.n_embd_head_kda as i64 * hp.n_embd_head_kda * hp.n_head[0]; }   // KDA
    if hp.n_embd_head_la != 0 { return hp.n_embd_head_la as i64 * hp.n_embd_head_la * hp.n_head[0]; }      // lightning attention
    return hp.ssm_d_state as i64 * hp.ssm_d_inner;
}

//
// tensors
//

// The tensors the architecture's loader asked for, sorted once the model
// is loaded: the others of the file are left out (llama.cpp's unused tensors).
var used_tensors: i64[>..] = [];

fn tensor(m: Model&, name: const u8[:], required: bool = true) -> ggml::Tensor {
    let t = if owned_prefix.len > 0 { ggml::get_tensor(m.ctx, str(owned_prefix, name)) } else { ggml::get_tensor(m.ctx, name) };
    if t.p == 0 && required { abort(str("missing tensor '", name, "'")); }
    if t.p != 0 { used_tensors.push(t.p); }
    return t;
}

// Whether the model reads t (a tensor of its file).
fn is_used(t: ggml::Tensor) -> bool {
    let at = lower_bound(used_tensors) { it < t.p };
    return at < used_tensors.len && used_tensors[at] == t.p;
}

// The tensors of the file no loader asked for.
fn unused_tensors(m: Model&) -> ggml::Tensor[>..] {
    sort(used_tensors);
    var out: ggml::Tensor[>..] = [];
    var name: u8[>..] = [];
    for id in gguf::get_n_tensors(m.meta) {
        name.clear();
        gguf::get_tensor_name(m.meta, id, name);
        let t = ggml::get_tensor(m.ctx, name);
        if t.p != 0 && !is_used(t) { out.push(t); }
    }
    return out;
}

// The weights' scales (llama_weight_scales): the "<base>.scale" and
// "<base>.input_scale" of each weight the model reads with mul_mat or
// mul_mat_id, when the file has them (llama_model_base::create_tensor),
// checked as llama_model_loader::create_tensor does. context::mm passes them
// to ggml_mul_mat_ext: the weight's, scalar or one per output channel (and
// per expert), and the input's, scalar or one per expert.
var w_scale_w: i64[>..] = [];     // the scaled weights, sorted,
var w_scale_s: i64[>..] = [];     // and their scales
var w_in_scale_w: i64[>..] = [];  // the weights with an input scale, sorted,
var w_in_scale_s: i64[>..] = [];  // and those scales

fn ggml_type_label(t: ggml::Tensor) -> u8[>..] { ffi::cstr(ggml::type_name(ggml::tensor_type(t))) }

fn load_weight_scales(m: Model&) {
    sort(used_tensors);
    var ws: i64[>..] = [];      // weight, scale pairs
    var wis: i64[>..] = [];     // weight, input scale pairs
    var name: u8[>..] = [];
    for p in copy(used_tensors) {
        let w = ggml::Tensor { p: p };
        name.clear();
        ggml::tensor_name(w, name);
        guard name.len > 7 && name[name.len - 7..] == ".weight" else { continue; }
        let base = name[..name.len - 7];
        let op = llama::tensor_op(name, false, false);
        guard op == llama::WeightOp.MulMat || op == llama::WeightOp.MulMatId else { continue; }
        if !llama::takes_scale(base, m.hp.arch == Arch.Gemma4) {
            if ggml::needs_scale(ggml::tensor_type(w)) {
                abort(str("tensor '", name, "' takes no weight scale, so type ", ggml_type_label(w),
                          " is not supported; re-convert the model"));
            }
            continue;
        }
        let s_name = str(base, ".scale");
        let s = ggml::get_tensor(m.ctx, s_name);
        if s.p == 0 && ggml::needs_scale(ggml::tensor_type(w)) {
            abort(str("tensor '", name, "' of type ", ggml_type_label(w), " requires a weight scale, but '",
                      s_name, "' is missing; re-convert the model"));
        }
        if s.p != 0 {
            let ok = if op == llama::WeightOp.MulMat {
                ggml::is_scalar(s) || (ggml::is_vector(s) && ggml::ne(s, 0) == ggml::ne(w, 1))
            } else {
                ggml::is_scalar(s) || (ggml::is_vector(s) && ggml::ne(s, 0) == ggml::ne(w, 2)) ||
                (ggml::ne(s, 0) == ggml::ne(w, 1) && ggml::ne(s, 1) == ggml::ne(w, 2) && ggml::ne(s, 2) == 1 && ggml::ne(s, 3) == 1)
            };
            if !ok {
                let what = if op == llama::WeightOp.MulMat { "scalar or have one value per output channel" }
                           else { "scalar, per expert or per output channel and expert" };
                abort(str("weight scale tensor '", s_name, "' must be ", what));
            }
            if ggml::tensor_type(s) != ggml::TYPE_F32 { abort(str("scale tensor ", s_name, " must be F32")); }
            used_tensors.push(s.p);
            ws.push(w.p);
            ws.push(s.p);
        }
        let i_name = str(base, ".input_scale");
        let si = ggml::get_tensor(m.ctx, i_name);
        if si.p != 0 {
            if ggml::tensor_type(si) != ggml::TYPE_F32 { abort(str("scale tensor ", i_name, " must be F32")); }
            if !ggml::is_scalar(si) && !(op == llama::WeightOp.MulMatId && ggml::is_vector(si) && ggml::ne(si, 0) == ggml::ne(w, 2)) {
                abort(str("input scale tensor ", i_name, " must be scalar or have one value per expert"));
            }
            used_tensors.push(si.p);
            wis.push(w.p);
            wis.push(si.p);
        }
    }
    sort(used_tensors);
    // every tensor of a type that needs a scale has one (done_getting_tensors)
    for p in used_tensors {
        let t = ggml::Tensor { p: p };
        guard ggml::needs_scale(ggml::tensor_type(t)) else { continue; }
        name.clear();
        ggml::tensor_name(t, name);
        let base = if name.len > 7 && name[name.len - 7..] == ".weight" { name[..name.len - 7] } else { name[..] };
        let s = ggml::get_tensor(m.ctx, str(base, ".scale"));
        if s.p == 0 || !is_used(s) {
            abort(str("tensor '", name, "' of type ", ggml_type_label(t), " requires a weight scale, but '",
                      base, ".scale' is missing or not used by this architecture; re-convert the model"));
        }
    }
    fn sorted_pairs(pairs: const i64[:], keys: i64[>..]&, vals: i64[>..]&) {
        var order: i64[>..] = [];
        for k in pairs.len / 2 { order.push(k); }
        sort(order) { a, b => pairs[2 * a] < pairs[2 * b] };
        keys.clear();
        vals.clear();
        for k in order { keys.push(pairs[2 * k]); vals.push(pairs[2 * k + 1]); }
    }
    sorted_pairs(ws, w_scale_w, w_scale_s);
    sorted_pairs(wis, w_in_scale_w, w_in_scale_s);
}

// llama_prec_policy: the accumulation precision load_tensors gives some
// weights' products (glm4's and jais2's wo and ffn_down in BF16 or F32,
// as they have numerical issues with F16 accumulators), which
// build_lora_mm applies (context::mm). On the CPU it changes nothing.
var prec_acc_w: i64[>..] = [];     // the weights, sorted
var prec_f32_w: i64[>..] = [];     // those accumulated in F32 (inkling2's router and head), sorted

fn load_prec_policy(m: Model&) {
    prec_acc_w.clear();
    prec_f32_w.clear();
    if m.hp.arch == Arch.Deepseek41 {
        // the router in F32, as the reference computes it
        for ly in m.layers { if ly.ffn_gate_inp.p != 0 { prec_f32_w.push(ly.ffn_gate_inp.p); } }
        sort(prec_f32_w);
    }
    if m.hp.arch == Arch.Inkling2 {
        // the router in F32 (expert_router_f32), and the head
        for ly in m.layers { if ly.ffn_gate_inp.p != 0 { prec_f32_w.push(ly.ffn_gate_inp.p); } }
        prec_f32_w.push(m.output.p);
        sort(prec_f32_w);
    }
    guard m.hp.arch == Arch.Glm4 || m.hp.arch == Arch.Jais2 || m.hp.arch == Arch.Glm4moe else { return; }
    for ly in m.layers {
        if ly.wo.p != 0 { prec_acc_w.push(ly.wo.p); }
        if ly.ffn_down.p != 0 { prec_acc_w.push(ly.ffn_down.p); }
        if ly.ffn_down_shexp.p != 0 { prec_acc_w.push(ly.ffn_down_shexp.p); }      // glm4moe's
    }
    sort(prec_acc_w);
}

fn apply_prec(res: ggml::Tensor, w: ggml::Tensor) {
    if prec_f32_w.len > 0 {
        let at32 = lower_bound(prec_f32_w) { it < w.p };
        if at32 < prec_f32_w.len && prec_f32_w[at32] == w.p { ggml::prec_set_acc(res, ggml::PREC_F32); }
    }
    guard prec_acc_w.len > 0 else { return; }
    let at = lower_bound(prec_acc_w) { it < w.p };
    if at < prec_acc_w.len && prec_acc_w[at] == w.p { ggml::prec_set_acc(res, ggml::PREC_BF16); }
}

// The scale in keys/vals of weight w, or of the weight it is a view of,
// whose scale must then be per tensor (llama_weight_scales::get), or NONE.
fn scale_of(keys: const i64[:], vals: const i64[:], w: ggml::Tensor) -> ggml::Tensor {
    fn find(t: ggml::Tensor) -> ggml::Tensor {
        let at = lower_bound(keys) { it < t.p };
        return if at < keys.len && keys[at] == t.p { ggml::Tensor { p: vals[at] } } else { ggml::NONE };
    }
    let s = find(w);
    guard s.p == 0 else { return s; }
    let src = ggml::view_src(w);
    guard src.p != 0 else { return ggml::NONE; }
    let sv = find(src);
    // only per-tensor scales are supported for views of a weight
    assert(sv.p == 0 || ggml::nelements(sv) == 1);
    return sv;
}

// The weight's scale (get_weight_scale), or NONE.
fn w_scale(w: ggml::Tensor) -> ggml::Tensor { scale_of(w_scale_w, w_scale_s, w) }

// The scale of the weight's input (get_input_scale), or NONE.
fn w_input_scale(w: ggml::Tensor) -> ggml::Tensor { scale_of(w_in_scale_w, w_in_scale_s, w) }

fn layer_tensor(m: Model&, il: i64, name: const u8[:], required: bool = true, suffix: const u8[:] = "weight") -> ggml::Tensor {
    return tensor(m, str("blk.", il, ".", name, ".", suffix), required);
}

fn layer_bias(m: Model&, il: i64, name: const u8[:]) -> ggml::Tensor { layer_tensor(m, il, name, false, "bias") }

// Q, K and V: one fused tensor or three, each with an optional bias
// (create_tensor_qkv).
fn load_qkv(m: Model&, il: i64, ly: Layer&) {
    ly.wqkv = layer_tensor(m, il, "attn_qkv", false);
    if ly.wqkv.p != 0 {
        ly.bqkv = layer_bias(m, il, "attn_qkv");
    } else {
        ly.wq = layer_tensor(m, il, "attn_q");
        ly.wk = layer_tensor(m, il, "attn_k");
        ly.wv = layer_tensor(m, il, "attn_v");
    }
    ly.bq = layer_bias(m, il, "attn_q");
    ly.bk = layer_bias(m, il, "attn_k");
    ly.bv = layer_bias(m, il, "attn_v");
}

fn load_tensors_llama(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight", false);
    if m.output.p == 0 { m.output = m.tok_embd; }
    let rope_freqs = tensor(m, "rope_freqs.weight", false);   // one, shared by every layer
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        load_qkv(m, il, ly);
        ly.wo = layer_tensor(m, il, "attn_output");
        if m.hp.arch != Arch.Ernie4_5 { ly.bo = layer_bias(m, il, "attn_output"); }   // ernie4_5's graph does not add it
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        ly.rope_freqs = rope_freqs;
        if m.hp.n_expert > 0 && (m.hp.arch == Arch.Llama || m.hp.arch == Arch.LlamaEmbed || m.hp.arch == Arch.Mistral3) {
            // the router and the experts (their graphs have no shared expert)
            ly.ffn_gate_inp = layer_tensor(m, il, "ffn_gate_inp");
            ly.ffn_gate_exps = layer_tensor(m, il, "ffn_gate_exps", false);
            ly.ffn_down_exps = layer_tensor(m, il, "ffn_down_exps");
            ly.ffn_up_exps = layer_tensor(m, il, "ffn_up_exps");
            m.layers.push(ly);
            continue;
        }
        ly.ffn_gate = layer_tensor(m, il, "ffn_gate");
        ly.ffn_down = layer_tensor(m, il, "ffn_down");
        ly.ffn_up = layer_tensor(m, il, "ffn_up");
        ly.ffn_gate_b = layer_bias(m, il, "ffn_gate");
        ly.ffn_down_b = layer_bias(m, il, "ffn_down");
        ly.ffn_up_b = layer_bias(m, il, "ffn_up");
        if m.hp.arch == Arch.Llada {
            // models/llada.cpp: loaded, but its graph adds none of the biases and
            // its rope takes no factors (get_rope_params)
            ly.bo = ggml::NONE;
            ly.ffn_gate_b = ggml::NONE;
            ly.ffn_down_b = ggml::NONE;
            ly.ffn_up_b = ggml::NONE;
            ly.rope_freqs = ggml::NONE;
        }
        m.layers.push(ly);
    }
}

// models/apertus.cpp: the head as long as vocab_size_out when given, the
// rope factors (longrope's or rope_freqs), Q and K norms with biases the
// graph does not read.
fn load_tensors_apertus(m: Model&) {
    let n_vocab = vocab::n_tokens();
    let n_vocab_out = if m.hp.n_vocab_out > 0 { m.hp.n_vocab_out as i64 } else { n_vocab };
    if n_vocab_out > n_vocab { abort("output vocabulary size exceeds tokenizer vocabulary size"); }
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight");
    let longrope = m.hp.rope_scaling_longrope;
    let rope_freqs = if longrope { ggml::NONE } else { tensor(m, "rope_freqs.weight", false) };   // one, shared by every layer
    let rope_long = if longrope { tensor(m, "rope_factors_long.weight", false) } else { ggml::NONE };
    let rope_short = if longrope { tensor(m, "rope_factors_short.weight", false) } else { ggml::NONE };
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), rope_freqs: rope_freqs, rope_long: rope_long, rope_short: rope_short, .. };
        load_qkv(m, il, ly);
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.bo = layer_bias(m, il, "attn_output");
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        ly.ffn_down = layer_tensor(m, il, "ffn_down");
        ly.ffn_up = layer_tensor(m, il, "ffn_up");
        ly.attn_q_norm = layer_tensor(m, il, "attn_q_norm");
        layer_bias(m, il, "attn_q_norm");
        ly.attn_k_norm = layer_tensor(m, il, "attn_k_norm");
        layer_bias(m, il, "attn_k_norm");
        m.layers.push(ly);
    }
}

// models/ergo.cpp: norms after the attention and the feed-forward, the
// residuals scaled per channel; experts without a gate, each output normed
// with the weight of its expert.
fn load_tensors_ergo(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight");
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        ly.attn_post_norm = layer_tensor(m, il, "post_attention_norm");
        ly.attn_resid_scale = layer_tensor(m, il, "attn_resid_scale");
        load_qkv(m, il, ly);
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.attn_q_norm = layer_tensor(m, il, "attn_q_norm");
        ly.attn_k_norm = layer_tensor(m, il, "attn_k_norm");
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        ly.ffn_post_norm = layer_tensor(m, il, "post_ffw_norm");
        ly.ffn_resid_scale = layer_tensor(m, il, "ffn_resid_scale");
        if il < m.hp.n_layer_dense_lead {
            ly.ffn_up = layer_tensor(m, il, "ffn_up");
            ly.ffn_down = layer_tensor(m, il, "ffn_down");
        } else {
            ly.ffn_gate_inp = layer_tensor(m, il, "ffn_gate_inp");
            ly.ffn_exp_probs_b = layer_tensor(m, il, "exp_probs_b", true, "bias");
            ly.ffn_up_exps = layer_tensor(m, il, "ffn_up_exps");
            ly.ffn_down_exps = layer_tensor(m, il, "ffn_down_exps");
            ly.ffn_post_exp_norm = layer_tensor(m, il, "ffn_post_exp_norm");
            ly.ffn_up_shexp = layer_tensor(m, il, "ffn_up_shexp");
            ly.ffn_down_shexp = layer_tensor(m, il, "ffn_down_shexp");
            ly.ffn_post_shexp_norm = layer_tensor(m, il, "ffn_post_shexp_norm");
        }
        m.layers.push(ly);
    }
}

// models/minicpm5-moe.cpp: a sigmoid gate on the attention's output before
// its projection; the experts after the dense layers.
fn load_tensors_minicpm5_moe(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight", false);
    if m.output.p == 0 { m.output = m.tok_embd; }
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        load_qkv(m, il, ly);
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.attn_gate = layer_tensor(m, il, "attn_gate");
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        if il >= m.hp.n_layer_dense_lead {
            ly.ffn_gate_inp = layer_tensor(m, il, "ffn_gate_inp");
            ly.ffn_exp_probs_b = layer_tensor(m, il, "exp_probs_b", true, "bias");
            ly.ffn_gate_exps = layer_tensor(m, il, "ffn_gate_exps");
            ly.ffn_down_exps = layer_tensor(m, il, "ffn_down_exps");
            ly.ffn_up_exps = layer_tensor(m, il, "ffn_up_exps");
            if m.hp.n_expert_shared > 0 {
                ly.ffn_gate_shexp = layer_tensor(m, il, "ffn_gate_shexp");
                ly.ffn_down_shexp = layer_tensor(m, il, "ffn_down_shexp");
                ly.ffn_up_shexp = layer_tensor(m, il, "ffn_up_shexp");
            }
        } else {
            ly.ffn_gate = layer_tensor(m, il, "ffn_gate");
            ly.ffn_down = layer_tensor(m, il, "ffn_down");
            ly.ffn_up = layer_tensor(m, il, "ffn_up");
        }
        m.layers.push(ly);
    }
}

// models/raon1-mini.cpp
fn load_tensors_raon1(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight");
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        ly.hc_attn_fn = layer_tensor(m, il, "hc_attn_fn");
        ly.hc_attn_base = layer_tensor(m, il, "hc_attn_base");
        ly.hc_attn_scale = layer_tensor(m, il, "hc_attn_scale");
        ly.hc_ffn_fn = layer_tensor(m, il, "hc_ffn_fn");
        ly.hc_ffn_base = layer_tensor(m, il, "hc_ffn_base");
        ly.hc_ffn_scale = layer_tensor(m, il, "hc_ffn_scale");
        if m.hp.is_recr[il] {
            ly.ssm_q_conv = layer_tensor(m, il, "ssm_conv1d_q");
            ly.ssm_k_conv = layer_tensor(m, il, "ssm_conv1d_k");
            ly.ssm_v_conv = layer_tensor(m, il, "ssm_conv1d_v");
            load_qkv(m, il, ly);
            ly.ssm_f_a = layer_tensor(m, il, "ssm_f_a");
            ly.ssm_f_b = layer_tensor(m, il, "ssm_f_b");
            ly.ssm_beta = layer_tensor(m, il, "ssm_beta");
            ly.ssm_rda = layer_tensor(m, il, "ssm_rda");
            ly.ssm_a = tensor(m, str("blk.", il, ".ssm_a"));
            ly.ssm_dt = layer_tensor(m, il, "ssm_dt", true, "bias");
            ly.ssm_g = layer_tensor(m, il, "ssm_g");
            ly.ssm_norm = layer_tensor(m, il, "ssm_norm");
            ly.wo = layer_tensor(m, il, "attn_output");
        } else {
            ly.attn_q_a_norm = layer_tensor(m, il, "attn_q_a_norm");
            ly.attn_kv_a_norm = layer_tensor(m, il, "attn_kv_a_norm");
            ly.wq_a = layer_tensor(m, il, "attn_q_a");
            ly.wq_b = layer_tensor(m, il, "attn_q_b");
            ly.wkv_a_mqa = layer_tensor(m, il, "attn_kv_a_mqa");
            ly.wk_b = layer_tensor(m, il, "attn_k_b");
            ly.wv_b = layer_tensor(m, il, "attn_v_b");
            ly.attn_gate = layer_tensor(m, il, "attn_gate");
            ly.wo = layer_tensor(m, il, "attn_output");
        }
        if il < m.hp.n_layer_dense_lead {
            ly.ffn_gate = layer_tensor(m, il, "ffn_gate");
            ly.ffn_down = layer_tensor(m, il, "ffn_down");
            ly.ffn_up = layer_tensor(m, il, "ffn_up");
        } else {
            ly.ffn_gate_inp = layer_tensor(m, il, "ffn_gate_inp");
            ly.ffn_exp_probs_b = layer_tensor(m, il, "exp_probs_b", true, "bias");
            ly.ffn_gate_exps = layer_tensor(m, il, "ffn_gate_exps");
            ly.ffn_down_exps = layer_tensor(m, il, "ffn_down_exps");
            ly.ffn_up_exps = layer_tensor(m, il, "ffn_up_exps");
            if m.hp.n_expert_shared > 0 {
                ly.ffn_gate_shexp = layer_tensor(m, il, "ffn_gate_shexp");
                ly.ffn_down_shexp = layer_tensor(m, il, "ffn_down_shexp");
                ly.ffn_up_shexp = layer_tensor(m, il, "ffn_up_shexp");
            }
        }
        m.layers.push(ly);
    }
}

// models/hy-v4-flash.cpp (the MTP block not loaded)
fn load_tensors_hy_v4_flash(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight");
    m.hc_head_fn = tensor(m, "output_hc_fn.weight");
    m.hc_head_base = tensor(m, "output_hc_base.weight");
    m.hc_head_scale = tensor(m, "output_hc_scale.weight");
    if m.hp.ple_n_heads > 0 { m.per_layer_tok_embd = tensor(m, "per_layer_token_embd.weight"); }
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        ly.attn_sinks = layer_tensor(m, il, "attn_sinks");
        ly.wq_a = layer_tensor(m, il, "attn_q_a");
        ly.attn_q_a_norm = layer_tensor(m, il, "attn_q_a_norm");
        ly.wq_b = layer_tensor(m, il, "attn_q_b");
        ly.wkv_a_mqa = layer_tensor(m, il, "attn_kv_a_mqa");
        ly.attn_kv_a_norm = layer_tensor(m, il, "attn_kv_a_norm");
        ly.wk_b = layer_tensor(m, il, "attn_k_b");
        ly.wv_b = layer_tensor(m, il, "attn_v_b");
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.attn_gate = layer_tensor(m, il, "attn_gate");
        ly.attn_post_norm = layer_tensor(m, il, "post_attention_norm");
        ly.hc_attn_fn = layer_tensor(m, il, "hc_attn_fn");
        ly.hc_attn_base = layer_tensor(m, il, "hc_attn_base");
        ly.hc_attn_scale = layer_tensor(m, il, "hc_attn_scale");
        ly.hc_ffn_fn = layer_tensor(m, il, "hc_ffn_fn");
        ly.hc_ffn_base = layer_tensor(m, il, "hc_ffn_base");
        ly.hc_ffn_scale = layer_tensor(m, il, "hc_ffn_scale");
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        ly.ffn_post_norm = layer_tensor(m, il, "post_ffw_norm");
        if m.hp.indexer_full[il] {
            ly.indexer_attn_k = layer_tensor(m, il, "indexer.attn_k");
            ly.indexer_k_norm = layer_tensor(m, il, "indexer.k_norm");
            ly.indexer_kpool_value = layer_tensor(m, il, "indexer_compressor_value");
            ly.indexer_kpool_gate = layer_tensor(m, il, "indexer_compressor_gate");
            ly.indexer_kpool_ape = layer_tensor(m, il, "indexer_compressor_ape");
            ly.indexer_comp_norm = layer_tensor(m, il, "indexer_compressor_norm");
            ly.indexer_attn_q_b = layer_tensor(m, il, "indexer.attn_q_b");
            ly.indexer_proj = layer_tensor(m, il, "indexer.proj");
        }
        if m.hp.ple_n_heads > 0 && m.hp.is_ple[il] {
            ly.engram_kv = layer_tensor(m, il, "engram_kv");
            ly.engram_kv_b = layer_tensor(m, il, "engram_kv_b");
            ly.engram_gate = layer_tensor(m, il, "engram_gate");
            ly.engram_lookup_norm = layer_tensor(m, il, "engram_lookup_norm");
            ly.engram_pre_gamma = layer_tensor(m, il, "engram_pre_gamma");
            ly.engram_hc_scale = layer_tensor(m, il, "engram_hc_scale");
        }
        if il < m.hp.n_layer_dense_lead {
            ly.ffn_gate = layer_tensor(m, il, "ffn_gate");
            ly.ffn_down = layer_tensor(m, il, "ffn_down");
            ly.ffn_up = layer_tensor(m, il, "ffn_up");
        } else {
            if m.hp.n_expert == 0 || m.hp.n_expert_used == 0 { abort("hy_v4_flash: n_expert and n_expert_used must be > 0"); }
            ly.ffn_gate_inp = layer_tensor(m, il, "ffn_gate_inp");
            ly.ffn_exp_probs_b = layer_tensor(m, il, "exp_probs_b", false, "bias");
            if m.hp.n_expert_latent > 0 {
                ly.ffn_routed_down = layer_tensor(m, il, "ffn_routed_down");
                ly.ffn_routed_up = layer_tensor(m, il, "ffn_routed_up");
            }
            ly.ffn_gate_exps = layer_tensor(m, il, "ffn_gate_exps");
            ly.ffn_up_exps = layer_tensor(m, il, "ffn_up_exps");
            ly.ffn_down_exps = layer_tensor(m, il, "ffn_down_exps");
            ly.ffn_gate_shexp = layer_tensor(m, il, "ffn_gate_shexp");
            ly.ffn_down_shexp = layer_tensor(m, il, "ffn_down_shexp");
            ly.ffn_up_shexp = layer_tensor(m, il, "ffn_up_shexp");
        }
        m.layers.push(ly);
    }
}

// qwen2: llama's layers with Q, K and V biases and an optional output
// bias; qwen3: no biases, Q and K normed per head.
fn load_tensors_qwen(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight", false);
    if m.hp.arch == Arch.Qwen2 || m.hp.arch == Arch.Qwen2vl { m.output_b = tensor(m, "output.bias", false); }
    if m.hp.arch == Arch.Dream { tensor(m, "output.bias", false); }     // loaded, but its graph adds no output bias
    // qwen3's and qwen3vl's classifier, which rank pooling reads (a reranker's)
    if m.hp.arch == Arch.Qwen3 || m.hp.arch == Arch.Aion || m.hp.arch == Arch.Qwen3vl { m.cls_out = tensor(m, "cls.output.weight", false); }
    if m.output.p == 0 {
        if m.hp.arch == Arch.Qwen2moe || m.hp.arch == Arch.LladaMoe { abort("missing tensor 'output.weight'"); }   // required there
        m.output = m.tok_embd;
    }
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        load_qkv(m, il, ly);
        ly.wo = layer_tensor(m, il, "attn_output");
        if m.hp.arch == Arch.Qwen3 || m.hp.arch == Arch.Aion || m.hp.arch == Arch.Qwen3vl || m.hp.arch == Arch.Qwen3moe ||
           m.hp.arch == Arch.Qwen3vlmoe || m.hp.arch == Arch.Qwen3tts || m.hp.arch == Arch.LladaMoe || m.hp.arch == Arch.Rnd1 {
            ly.attn_k_norm = layer_tensor(m, il, "attn_k_norm");
            ly.attn_q_norm = layer_tensor(m, il, "attn_q_norm");
        }
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        if m.hp.arch == Arch.Qwen3moe || m.hp.arch == Arch.Qwen2moe || m.hp.arch == Arch.Qwen3vlmoe ||
           m.hp.arch == Arch.LladaMoe || m.hp.arch == Arch.Rnd1 {
            // every layer's feed-forward is the experts; qwen2moe's with a
            // gated shared expert
            let name = if m.hp.arch == Arch.Qwen2moe { "QWEN2MOE" } else { "QWEN3MOE" };
            ly.ffn_gate_inp = layer_tensor(m, il, "ffn_gate_inp");
            if m.hp.n_expert == 0 { abort(str("n_expert must be > 0 for ", name)); }
            if m.hp.n_expert_used == 0 { abort(str("n_expert_used must be > 0 for ", name)); }
            ly.ffn_gate_exps = layer_tensor(m, il, "ffn_gate_exps");
            ly.ffn_down_exps = layer_tensor(m, il, "ffn_down_exps");
            ly.ffn_up_exps = layer_tensor(m, il, "ffn_up_exps");
            if m.hp.arch == Arch.Qwen2moe {
                ly.ffn_gate_inp_shexp = layer_tensor(m, il, "ffn_gate_inp_shexp");
                ly.ffn_gate_shexp = layer_tensor(m, il, "ffn_gate_shexp");
                ly.ffn_down_shexp = layer_tensor(m, il, "ffn_down_shexp");
                ly.ffn_up_shexp = layer_tensor(m, il, "ffn_up_shexp");
            }
            m.layers.push(ly);
            continue;
        }
        ly.ffn_gate = layer_tensor(m, il, "ffn_gate");
        ly.ffn_down = layer_tensor(m, il, "ffn_down");
        ly.ffn_up = layer_tensor(m, il, "ffn_up");
        m.layers.push(ly);
    }
}

fn load_tensors_qwen35(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight", false);
    if m.output.p == 0 { m.output = m.tok_embd; }
    // qwen35's embedding projection: the embeddings are its output
    if m.hp.arch == Arch.Qwen35 {
        m.cls_out = tensor(m, "cls.output.weight", false);
        m.cls_out_b = tensor(m, "cls.output.bias", false);
    }
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        ly.attn_post_norm = layer_tensor(m, il, "post_attention_norm");
        if !m.hp.is_recr[il] {
            load_qkv(m, il, ly);
            ly.wo = layer_tensor(m, il, "attn_output");
            ly.attn_q_norm = layer_tensor(m, il, "attn_q_norm");
            ly.attn_k_norm = layer_tensor(m, il, "attn_k_norm");
        } else {
            ly.wqkv = layer_tensor(m, il, "attn_qkv", false);
            ly.attn_gate = layer_tensor(m, il, "attn_gate", false);
            ly.ssm_conv1d = layer_tensor(m, il, "ssm_conv1d");
            ly.ssm_dt = layer_bias(m, il, "ssm_dt");
            ly.ssm_a = tensor(m, str("blk.", il, ".ssm_a"));
            if m.hp.arch == Arch.Qwen3next {
                // the legacy fused projection, used only without attn_qkv
                ly.ssm_in = layer_tensor(m, il, "ssm_in", false);
                ly.ssm_beta_alpha = layer_tensor(m, il, "ssm_ba");
            } else {
                ly.ssm_beta = layer_tensor(m, il, "ssm_beta");
                ly.ssm_alpha = layer_tensor(m, il, "ssm_alpha");
            }
            ly.ssm_norm = layer_tensor(m, il, "ssm_norm");
            ly.ssm_out = layer_tensor(m, il, "ssm_out");
            if ly.ssm_dt.p == 0 { abort(str("missing tensor 'blk.", il, ".ssm_dt.bias'")); }
            if ly.wqkv.p == 0 || ly.attn_gate.p == 0 { abort(str(arch_name_of(m.hp.arch), " without attn_qkv and attn_gate: not ported yet")); }
        }
        if m.hp.arch == Arch.Qwen35moe || m.hp.arch == Arch.Qwen3next || m.hp.arch == Arch.CloverMoe {
            // the routed experts (gate and up merged, or apart) and a gated shared expert
            // (clover_moe's only when it has one)
            ly.ffn_gate_inp = layer_tensor(m, il, "ffn_gate_inp");
            ly.ffn_down_exps = layer_tensor(m, il, "ffn_down_exps");
            ly.ffn_gate_up_exps = layer_tensor(m, il, "ffn_gate_up_exps", false);
            if ly.ffn_gate_up_exps.p == 0 {
                ly.ffn_gate_exps = layer_tensor(m, il, "ffn_gate_exps");
                ly.ffn_up_exps = layer_tensor(m, il, "ffn_up_exps");
            }
            if m.hp.arch != Arch.CloverMoe || m.hp.n_expert_shared > 0 {
                ly.ffn_gate_inp_shexp = layer_tensor(m, il, "ffn_gate_inp_shexp");
                ly.ffn_gate_shexp = layer_tensor(m, il, "ffn_gate_shexp");
                ly.ffn_up_shexp = layer_tensor(m, il, "ffn_up_shexp");
                ly.ffn_down_shexp = layer_tensor(m, il, "ffn_down_shexp");
            }
            m.layers.push(ly);
            continue;
        }
        ly.ffn_gate = layer_tensor(m, il, "ffn_gate");
        ly.ffn_down = layer_tensor(m, il, "ffn_down");
        ly.ffn_up = layer_tensor(m, il, "ffn_up");
        m.layers.push(ly);
    }
}

// models/phi2.cpp: LayerNorm, fused QKV, a GELU feed-forward in parallel
// with the attention.
fn load_tensors_phi2(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output_norm_b = tensor(m, "output_norm.bias");
    m.output = tensor(m, "output.weight");
    m.output_b = tensor(m, "output.bias");
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        ly.attn_norm_b = layer_tensor(m, il, "attn_norm", true, "bias");
        load_qkv(m, il, ly);
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.bo = layer_tensor(m, il, "attn_output", true, "bias");
        ly.ffn_down = layer_tensor(m, il, "ffn_down");
        ly.ffn_down_b = layer_tensor(m, il, "ffn_down", true, "bias");
        ly.ffn_up = layer_tensor(m, il, "ffn_up");
        ly.ffn_up_b = layer_tensor(m, il, "ffn_up", true, "bias");
        m.layers.push(ly);
    }
}

// models/phi3.cpp: fused QKV, and the gate and up of the SwiGLU in one tensor.
fn load_tensors_phi3(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight", false);
    if m.output.p == 0 { m.output = m.tok_embd; }
    let rope_long = tensor(m, "rope_factors_long.weight", false);
    let rope_short = tensor(m, "rope_factors_short.weight", false);
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        load_qkv(m, il, ly);
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        ly.ffn_down = layer_tensor(m, il, "ffn_down");
        ly.ffn_up = layer_tensor(m, il, "ffn_up");
        ly.rope_long = rope_long;
        ly.rope_short = rope_short;
        if tensor(m, str("blk.", il, ".ffn_gate_inp.weight"), false).p != 0 { abort("phi3 with experts (MoE): not ported yet"); }
        m.layers.push(ly);
    }
}

// models/stablelm.cpp
fn load_tensors_stablelm(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm_b = tensor(m, "output_norm.bias");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight");
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        ly.attn_norm_b = layer_tensor(m, il, "attn_norm", true, "bias");
        load_qkv(m, il, ly);
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.attn_q_norm = layer_tensor(m, il, "attn_q_norm", false);
        ly.attn_k_norm = layer_tensor(m, il, "attn_k_norm", false);
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm", false);
        ly.ffn_norm_b = layer_bias(m, il, "ffn_norm");
        ly.ffn_gate = layer_tensor(m, il, "ffn_gate");
        ly.ffn_down = layer_tensor(m, il, "ffn_down");
        ly.ffn_up = layer_tensor(m, il, "ffn_up");
        m.layers.push(ly);
    }
}

// models/smollm3.cpp, models/granite.cpp: llama's layers, with optional
// biases; granite's rope factors (longrope: long and short).
fn load_tensors_smollm3_granite(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight", false);
    if m.output.p == 0 { m.output = m.tok_embd; }
    let granite = m.hp.arch == Arch.Granite || m.hp.arch == Arch.GraniteMoe || m.hp.arch == Arch.Minicpm;
    var rope_freqs = ggml::NONE;
    var rope_long = ggml::NONE;
    var rope_short = ggml::NONE;
    if granite {
        rope_freqs = tensor(m, "rope_freqs.weight", false);
        rope_long = tensor(m, "rope_factors_long.weight", false);
        rope_short = tensor(m, "rope_factors_short.weight", false);
    }
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        load_qkv(m, il, ly);
        ly.wo = layer_tensor(m, il, "attn_output");
        if granite { ly.bo = layer_bias(m, il, "attn_output"); }
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        if m.hp.n_expert > 0 {
            // granitemoe
            ly.ffn_gate_inp = layer_tensor(m, il, "ffn_gate_inp");
            ly.ffn_gate_exps = layer_tensor(m, il, "ffn_gate_exps", false);
            ly.ffn_down_exps = layer_tensor(m, il, "ffn_down_exps");
            ly.ffn_up_exps = layer_tensor(m, il, "ffn_up_exps");
            if m.hp.n_ff_shexp > 0 {
                ly.ffn_gate_shexp = layer_tensor(m, il, "ffn_gate_shexp");
                ly.ffn_up_shexp = layer_tensor(m, il, "ffn_up_shexp");
                ly.ffn_down_shexp = layer_tensor(m, il, "ffn_down_shexp");
            }
            ly.rope_freqs = rope_freqs;
            ly.rope_long = rope_long;
            ly.rope_short = rope_short;
            m.layers.push(ly);
            continue;
        }
        ly.ffn_gate = layer_tensor(m, il, "ffn_gate");
        ly.ffn_down = layer_tensor(m, il, "ffn_down");
        ly.ffn_up = layer_tensor(m, il, "ffn_up");
        if granite {
            ly.ffn_gate_b = layer_bias(m, il, "ffn_gate");
            ly.ffn_down_b = layer_bias(m, il, "ffn_down");
            ly.ffn_up_b = layer_bias(m, il, "ffn_up");
            ly.rope_freqs = rope_freqs;
            ly.rope_long = rope_long;
            ly.rope_short = rope_short;
        }
        m.layers.push(ly);
    }
}

// models/arcee.cpp: llama's attention, a ReLU² feed-forward without gate.
fn load_tensors_arcee(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight", false);
    if m.output.p == 0 { m.output = m.tok_embd; }
    let rope_freqs = tensor(m, "rope_freqs.weight", false);
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        load_qkv(m, il, ly);
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        ly.rope_freqs = rope_freqs;
        ly.ffn_down = layer_tensor(m, il, "ffn_down");
        ly.ffn_up = layer_tensor(m, il, "ffn_up");
        m.layers.push(ly);
    }
}

// models/olmo2.cpp, models/exaone4.cpp: norms after the attention and the
// feed-forward, not before; Q and K normed.
fn load_tensors_post_norm(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    let olmo2 = m.hp.arch == Arch.Olmo2;
    m.output = tensor(m, "output.weight", olmo2);
    if m.output.p == 0 { m.output = m.tok_embd; }
    let rope_freqs = if olmo2 { ggml::NONE } else { tensor(m, "rope_freqs.weight", false) };
    for il in m.hp.n_layer as i64 {
        var ly = Layer { .. };
        load_qkv(m, il, ly);
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.rope_freqs = rope_freqs;
        ly.attn_q_norm = layer_tensor(m, il, "attn_q_norm");
        ly.attn_k_norm = layer_tensor(m, il, "attn_k_norm");
        ly.attn_post_norm = layer_tensor(m, il, "post_attention_norm");
        ly.ffn_gate = layer_tensor(m, il, "ffn_gate");
        ly.ffn_up = layer_tensor(m, il, "ffn_up");
        ly.ffn_down = layer_tensor(m, il, "ffn_down");
        ly.ffn_post_norm = layer_tensor(m, il, "post_ffw_norm");
        m.layers.push(ly);
    }
}

// models/hunyuan-vl.cpp
fn load_tensors_hunyuan_dense(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight", false);
    if m.output.p == 0 { m.output = m.tok_embd; }
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        load_qkv(m, il, ly);
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.attn_k_norm = layer_tensor(m, il, "attn_k_norm");
        ly.attn_q_norm = layer_tensor(m, il, "attn_q_norm");
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        if m.hp.arch == Arch.HunyuanMoe {
            // models/hunyuan-moe.cpp: experts and a shared one in every layer
            ly.ffn_gate_inp = layer_tensor(m, il, "ffn_gate_inp");
            ly.ffn_gate_exps = layer_tensor(m, il, "ffn_gate_exps");
            ly.ffn_down_exps = layer_tensor(m, il, "ffn_down_exps");
            ly.ffn_up_exps = layer_tensor(m, il, "ffn_up_exps");
            ly.ffn_gate_shexp = layer_tensor(m, il, "ffn_gate_shexp");
            ly.ffn_up_shexp = layer_tensor(m, il, "ffn_up_shexp");
            ly.ffn_down_shexp = layer_tensor(m, il, "ffn_down_shexp");
        } else {
            ly.ffn_gate = layer_tensor(m, il, "ffn_gate");
            ly.ffn_down = layer_tensor(m, il, "ffn_down");
            ly.ffn_up = layer_tensor(m, il, "ffn_up");
        }
        m.layers.push(ly);
    }
}

// models/gpt2.cpp, starcoder.cpp, gptneox.cpp, starcoder2.cpp, bloom.cpp:
// LayerNorms with biases, a GELU feed-forward without gate, biases everywhere.
fn load_tensors_classic(m: Model&) {
    let arch = m.hp.arch;
    m.tok_embd = tensor(m, "token_embd.weight");
    if arch == Arch.Gpt2 || arch == Arch.Starcoder || arch == Arch.Mpt { m.pos_embd = tensor(m, "position_embd.weight", arch != Arch.Mpt); }
    if arch == Arch.Bloom {
        m.tok_norm = tensor(m, "token_embd_norm.weight");
        m.tok_norm_b = tensor(m, "token_embd_norm.bias");
    }
    m.output_norm = tensor(m, "output_norm.weight");
    m.output_norm_b = tensor(m, "output_norm.bias", arch != Arch.Mpt);
    m.output = tensor(m, "output.weight", arch == Arch.Gptneox || arch == Arch.Jais || arch == Arch.Nemotron);
    if arch == Arch.Gpt2 { m.output_b = tensor(m, "output.bias", false); }
    if m.output.p == 0 { m.output = m.tok_embd; }
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        let opt = arch == Arch.Mpt || arch == Arch.Nemotron;     // their biases may be missing
        ly.attn_norm_b = layer_tensor(m, il, "attn_norm", arch != Arch.Mpt, "bias");
        if arch == Arch.Starcoder2 || arch == Arch.Nemotron {
            load_qkv(m, il, ly);
        } else {
            ly.wqkv = layer_tensor(m, il, "attn_qkv");
            ly.bqkv = layer_tensor(m, il, "attn_qkv", arch != Arch.Mpt, "bias");
        }
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.bo = layer_tensor(m, il, "attn_output", !opt, "bias");
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        ly.ffn_norm_b = layer_tensor(m, il, "ffn_norm", arch != Arch.Mpt, "bias");
        ly.ffn_down = layer_tensor(m, il, "ffn_down");
        ly.ffn_down_b = layer_tensor(m, il, "ffn_down", !opt, "bias");
        ly.ffn_up = layer_tensor(m, il, "ffn_up");
        ly.ffn_up_b = layer_tensor(m, il, "ffn_up", !opt, "bias");
        if arch == Arch.Jais {
            ly.ffn_gate = layer_tensor(m, il, "ffn_gate");
            ly.ffn_gate_b = layer_tensor(m, il, "ffn_gate", true, "bias");
        }
        if arch == Arch.Mpt {
            ly.attn_q_norm = layer_tensor(m, il, "attn_q_norm", false);
            ly.attn_q_norm_b = layer_bias(m, il, "attn_q_norm");
            ly.attn_k_norm = layer_tensor(m, il, "attn_k_norm", false);
            ly.attn_k_norm_b = layer_bias(m, il, "attn_k_norm");
            ly.ffn_act = tensor(m, str("blk.", il, ".ffn.act.scales"), false);
        }
        m.layers.push(ly);
    }
}

// models/openelm.cpp: heads and feed-forward sizes per layer.
fn load_tensors_openelm(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = m.tok_embd;
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        ly.wqkv = layer_tensor(m, il, "attn_qkv");
        ly.attn_q_norm = layer_tensor(m, il, "attn_q_norm");
        ly.attn_k_norm = layer_tensor(m, il, "attn_k_norm");
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        ly.ffn_gate = layer_tensor(m, il, "ffn_gate");
        ly.ffn_down = layer_tensor(m, il, "ffn_down");
        ly.ffn_up = layer_tensor(m, il, "ffn_up");
        m.layers.push(ly);
    }
}

// models/smallthinker.cpp
fn load_tensors_smallthinker(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight", false);
    if m.output.p == 0 { m.output = m.tok_embd; }
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        load_qkv(m, il, ly);
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        ly.ffn_gate_inp = layer_tensor(m, il, "ffn_gate_inp");
        ly.ffn_gate_exps = layer_tensor(m, il, "ffn_gate_exps");
        ly.ffn_down_exps = layer_tensor(m, il, "ffn_down_exps");
        ly.ffn_up_exps = layer_tensor(m, il, "ffn_up_exps");
        m.layers.push(ly);
    }
}

// models/gemma.cpp
fn load_tensors_gemma(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = m.tok_embd;
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        load_qkv(m, il, ly);
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        ly.ffn_gate = layer_tensor(m, il, "ffn_gate");
        ly.ffn_up = layer_tensor(m, il, "ffn_up");
        ly.ffn_down = layer_tensor(m, il, "ffn_down");
        m.layers.push(ly);
    }
}

// models/olmo.cpp: LayerNorms without weights.
fn load_tensors_olmo(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output = tensor(m, "output.weight", false);
    if m.output.p == 0 { m.output = m.tok_embd; }
    for il in m.hp.n_layer as i64 {
        var ly = Layer { .. };
        load_qkv(m, il, ly);
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.ffn_gate = layer_tensor(m, il, "ffn_gate");
        ly.ffn_down = layer_tensor(m, il, "ffn_down");
        ly.ffn_up = layer_tensor(m, il, "ffn_up");
        m.layers.push(ly);
    }
}

// models/refact.cpp: it loads optional biases its graph does not add.
fn load_tensors_refact(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight", false);
    if m.output.p == 0 { m.output = m.tok_embd; }
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        load_qkv(m, il, ly);
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        if m.hp.n_expert > 0 {
            ly.ffn_gate_inp = layer_tensor(m, il, "ffn_gate_inp");
            ly.ffn_gate_exps = layer_tensor(m, il, "ffn_gate_exps", false);
            ly.ffn_down_exps = layer_tensor(m, il, "ffn_down_exps");
            ly.ffn_up_exps = layer_tensor(m, il, "ffn_up_exps");
            m.layers.push(ly);
            continue;
        }
        ly.ffn_gate = layer_tensor(m, il, "ffn_gate");
        ly.ffn_down = layer_tensor(m, il, "ffn_down");
        ly.ffn_up = layer_tensor(m, il, "ffn_up");
        m.layers.push(ly);
    }
}

// models/nanbeige.cpp: llama's layers, stored once and repeated per loop.
fn load_tensors_nanbeige(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight", false);
    if m.output.p == 0 { m.output = m.tok_embd; }
    let rope_freqs = tensor(m, "rope_freqs.weight", false);
    let n_phys = m.hp.n_layer_phys as i64;
    for il in n_phys {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        load_qkv(m, il, ly);
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.rope_freqs = rope_freqs;
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        ly.ffn_gate = layer_tensor(m, il, "ffn_gate");
        ly.ffn_down = layer_tensor(m, il, "ffn_down");
        ly.ffn_up = layer_tensor(m, il, "ffn_up");
        m.layers.push(ly);
    }
    for i in n_phys..m.hp.n_layer as i64 { m.layers.push(m.layers[i % n_phys]); }
}

// models/bitnet.cpp: ternary weights; norms before attn_output and
// ffn_down (the matmuls' scales: load_weight_scales).
fn load_tensors_bitnet(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = m.tok_embd;
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        ly.attn_sub_norm = layer_tensor(m, il, "attn_sub_norm");
        ly.wq = layer_tensor(m, il, "attn_q");
        ly.wk = layer_tensor(m, il, "attn_k");
        ly.wv = layer_tensor(m, il, "attn_v");
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        ly.ffn_sub_norm = layer_tensor(m, il, "ffn_sub_norm");
        ly.ffn_gate = layer_tensor(m, il, "ffn_gate");
        ly.ffn_down = layer_tensor(m, il, "ffn_down");
        ly.ffn_up = layer_tensor(m, il, "ffn_up");
        m.layers.push(ly);
    }
}

// models/chatglm.cpp: the gate and up of the SwiGLU in one tensor.
fn load_tensors_chatglm(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight", false);
    if m.output.p == 0 { m.output = m.tok_embd; }
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        load_qkv(m, il, ly);
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        ly.ffn_up = layer_tensor(m, il, "ffn_up");
        ly.ffn_down = layer_tensor(m, il, "ffn_down");
        m.layers.push(ly);
    }
}

// A mamba or mamba2 layer's tensors (mamba.cpp, mamba2.cpp).
fn load_mamba_layer(m: Model&, il: i64, ly: Layer&, mamba2: bool) {
    ly.ssm_in = layer_tensor(m, il, "ssm_in");
    ly.ssm_conv1d = layer_tensor(m, il, "ssm_conv1d");
    ly.ssm_conv1d_b = layer_tensor(m, il, "ssm_conv1d", true, "bias");
    ly.ssm_dt_b = layer_tensor(m, il, "ssm_dt", true, "bias");
    ly.ssm_a = tensor(m, str("blk.", il, ".ssm_a"));
    ly.ssm_d = tensor(m, str("blk.", il, ".ssm_d"));
    ly.ssm_out = layer_tensor(m, il, "ssm_out");
    if mamba2 {
        ly.ssm_norm = layer_tensor(m, il, "ssm_norm", m.hp.arch == Arch.Mamba2);
    } else {
        ly.ssm_x = layer_tensor(m, il, "ssm_x");
        ly.ssm_dt = layer_tensor(m, il, "ssm_dt");
        ly.ssm_dt_norm = layer_tensor(m, il, "ssm_dt_norm", false);
        ly.ssm_b_norm = layer_tensor(m, il, "ssm_b_norm", false);
        ly.ssm_c_norm = layer_tensor(m, il, "ssm_c_norm", false);
    }
}

// models/falcon-h1.cpp, granite-hybrid.cpp, jamba.cpp
fn load_tensors_hybrid(m: Model&) {
    let arch = m.hp.arch;
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight", false);
    if m.output.p == 0 { m.output = m.tok_embd; }
    let rope_freqs = tensor(m, "rope_freqs.weight", false);
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        if m.hp.is_recr[il] {
            load_mamba_layer(m, il, ly, arch != Arch.Jamba);
            if arch != Arch.Jamba { ly.ssm_conv1d_b = layer_bias(m, il, "ssm_conv1d"); }   // optional there
        }
        if has_kv(m.hp, il) {
            load_qkv(m, il, ly);
            ly.wo = layer_tensor(m, il, "attn_output");
            if arch == Arch.GraniteHybrid { ly.bo = layer_bias(m, il, "attn_output"); }
        }
        // falcon-h1's ffn_norm has no ".weight"
        ly.ffn_norm = if arch == Arch.FalconH1 { tensor(m, str("blk.", il, ".ffn_norm")) } else { layer_tensor(m, il, "ffn_norm") };
        if arch != Arch.Jamba { ly.rope_freqs = rope_freqs; }
        ly.ffn_gate_inp = layer_tensor(m, il, "ffn_gate_inp", false);
        if ly.ffn_gate_inp.p != 0 || (arch == Arch.GraniteHybrid && m.hp.n_expert > 0) {
            ly.ffn_gate_inp = layer_tensor(m, il, "ffn_gate_inp");
            ly.ffn_gate_exps = layer_tensor(m, il, "ffn_gate_exps", arch == Arch.Jamba);
            ly.ffn_down_exps = layer_tensor(m, il, "ffn_down_exps");
            ly.ffn_up_exps = layer_tensor(m, il, "ffn_up_exps");
            if arch == Arch.GraniteHybrid && m.hp.n_ff_shexp > 0 {
                ly.ffn_gate_shexp = layer_tensor(m, il, "ffn_gate_shexp");
                ly.ffn_up_shexp = layer_tensor(m, il, "ffn_up_shexp");
                ly.ffn_down_shexp = layer_tensor(m, il, "ffn_down_shexp");
            }
        } else {
            ly.ffn_gate = layer_tensor(m, il, "ffn_gate");
            ly.ffn_down = layer_tensor(m, il, "ffn_down");
            ly.ffn_up = layer_tensor(m, il, "ffn_up");
            if arch != Arch.Jamba {
                ly.ffn_gate_b = layer_bias(m, il, "ffn_gate");
                ly.ffn_down_b = layer_bias(m, il, "ffn_down");
                ly.ffn_up_b = layer_bias(m, il, "ffn_up");
            }
        }
        m.layers.push(ly);
    }
}

// models/plamo2.cpp: some norms have no ".weight" in their names.
fn load_tensors_plamo2(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight", false);
    if m.output.p == 0 { m.output = m.tok_embd; }
    fn bare(il: i64, name: const u8[:]) -> ggml::Tensor { tensor(m, str("blk.", il, ".", name)) }
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        if m.hp.is_recr[il] {
            ly.ssm_in = layer_tensor(m, il, "ssm_in");
            ly.ssm_conv1d = layer_tensor(m, il, "ssm_conv1d");
            ly.ssm_x = layer_tensor(m, il, "ssm_x");
            ly.ssm_dt = layer_tensor(m, il, "ssm_dt");
            ly.ssm_dt_b = layer_tensor(m, il, "ssm_dt", true, "bias");
            ly.ssm_a = bare(il, "ssm_a");
            ly.ssm_d = bare(il, "ssm_d");
            ly.ssm_out = layer_tensor(m, il, "ssm_out");
            ly.ssm_dt_norm = bare(il, "ssm_dt_norm");
            ly.ssm_b_norm = bare(il, "ssm_b_norm");
            ly.ssm_c_norm = bare(il, "ssm_c_norm");
        } else {
            ly.wqkv = layer_tensor(m, il, "attn_qkv");
            ly.attn_q_norm = layer_tensor(m, il, "attn_q_norm");
            ly.attn_k_norm = layer_tensor(m, il, "attn_k_norm");
            ly.wo = layer_tensor(m, il, "attn_output");
        }
        ly.attn_post_norm = bare(il, "post_attention_norm");
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        ly.ffn_down = layer_tensor(m, il, "ffn_down");
        ly.ffn_up = layer_tensor(m, il, "ffn_up");
        ly.ffn_post_norm = bare(il, "post_ffw_norm");
        m.layers.push(ly);
    }
}

// models/minicpm3.cpp
fn load_tensors_minicpm3(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight", false);
    if m.output.p == 0 { m.output = m.tok_embd; }
    let rope_long = tensor(m, "rope_factors_long.weight", false);
    let rope_short = tensor(m, "rope_factors_short.weight", false);
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        ly.attn_q_a_norm = layer_tensor(m, il, "attn_q_a_norm");
        ly.attn_kv_a_norm = layer_tensor(m, il, "attn_kv_a_norm");
        ly.wq_a = layer_tensor(m, il, "attn_q_a");
        ly.wq_b = layer_tensor(m, il, "attn_q_b");
        ly.wkv_a_mqa = layer_tensor(m, il, "attn_kv_a_mqa");
        ly.wkv_b = layer_tensor(m, il, "attn_kv_b");
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        ly.ffn_gate = layer_tensor(m, il, "ffn_gate");
        ly.ffn_down = layer_tensor(m, il, "ffn_down");
        ly.ffn_up = layer_tensor(m, il, "ffn_up");
        ly.rope_long = rope_long;
        ly.rope_short = rope_short;
        m.layers.push(ly);
    }
}

// models/plm.cpp: the token embeddings as the output too
fn load_tensors_plm(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = m.tok_embd;
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        ly.wq = layer_tensor(m, il, "attn_q");
        ly.wkv_a_mqa = layer_tensor(m, il, "attn_kv_a_mqa");
        ly.attn_kv_a_norm = layer_tensor(m, il, "attn_kv_a_norm");
        ly.wkv_b = layer_tensor(m, il, "attn_kv_b");
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        ly.ffn_down = layer_tensor(m, il, "ffn_down");
        ly.ffn_up = layer_tensor(m, il, "ffn_up");
        m.layers.push(ly);
    }
}

// models/nemotron-h.cpp (without experts)
fn load_tensors_nemotron_h(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight", false);
    if m.output.p == 0 { m.output = m.tok_embd; }
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        if m.hp.is_recr[il] {
            load_mamba_layer(m, il, ly, true);
            ly.ssm_conv1d_b = layer_bias(m, il, "ssm_conv1d");
        } else if m.hp.n_ff[il] == 0 {
            load_qkv(m, il, ly);
            ly.wo = layer_tensor(m, il, "attn_output");
            ly.bo = layer_bias(m, il, "attn_output");
        } else {
            ly.ffn_down = layer_tensor(m, il, "ffn_down");
            ly.ffn_up = layer_tensor(m, il, "ffn_up");
            ly.ffn_down_b = layer_bias(m, il, "ffn_down");
            ly.ffn_up_b = layer_bias(m, il, "ffn_up");
        }
        m.layers.push(ly);
    }
}

// models/plamo3.cpp
fn load_tensors_plamo3(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight", false);
    if m.output.p == 0 { m.output = m.tok_embd; }
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        ly.wqkv = layer_tensor(m, il, "attn_qkv");
        ly.attn_q_norm = layer_tensor(m, il, "attn_q_norm");
        ly.attn_k_norm = layer_tensor(m, il, "attn_k_norm");
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.attn_post_norm = tensor(m, str("blk.", il, ".post_attention_norm"));    // no ".weight"
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        ly.ffn_post_norm = tensor(m, str("blk.", il, ".post_ffw_norm"));
        ly.ffn_up = layer_tensor(m, il, "ffn_up");
        ly.ffn_down = layer_tensor(m, il, "ffn_down");
        m.layers.push(ly);
    }
}

// models/cohere2.cpp
fn load_tensors_cohere2(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    // an untied lm_head, else the input token embeddings
    m.output = tensor(m, "output.weight", false);
    if m.output.p == 0 { m.output = m.tok_embd; }
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        // the larger command-r models: Q and K normed per head
        if m.hp.arch == Arch.CommandR && m.hp.n_layer >= 64 {
            ly.attn_q_norm = layer_tensor(m, il, "attn_q_norm");
            ly.attn_k_norm = layer_tensor(m, il, "attn_k_norm");
        }
        load_qkv(m, il, ly);
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.ffn_gate = layer_tensor(m, il, "ffn_gate");
        ly.ffn_down = layer_tensor(m, il, "ffn_down");
        ly.ffn_up = layer_tensor(m, il, "ffn_up");
        m.layers.push(ly);
    }
}

// models/cohere2moe.cpp: cohere2's layers, experts (gate and up merged or
// apart) and shared experts after the leading dense ones
fn load_tensors_cohere2moe(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight", false);
    if m.output.p == 0 { m.output = m.tok_embd; }
    if m.hp.n_expert == 0 { abort("n_expert must be > 0 for Cohere2Moe"); }
    if m.hp.n_expert_used == 0 { abort("n_expert_used must be > 0 for Cohere2Moe"); }
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        load_qkv(m, il, ly);
        ly.wo = layer_tensor(m, il, "attn_output");
        if il < m.hp.n_layer_dense_lead {
            ly.ffn_gate = layer_tensor(m, il, "ffn_gate");
            ly.ffn_down = layer_tensor(m, il, "ffn_down");
            ly.ffn_up = layer_tensor(m, il, "ffn_up");
        } else {
            ly.ffn_gate_inp = layer_tensor(m, il, "ffn_gate_inp");
            ly.ffn_down_exps = layer_tensor(m, il, "ffn_down_exps");
            ly.ffn_gate_up_exps = layer_tensor(m, il, "ffn_gate_up_exps", false);
            if ly.ffn_gate_up_exps.p == 0 {
                ly.ffn_gate_exps = layer_tensor(m, il, "ffn_gate_exps");
                ly.ffn_up_exps = layer_tensor(m, il, "ffn_up_exps");
            }
            if m.hp.n_expert_shared > 0 {
                ly.ffn_gate_shexp = layer_tensor(m, il, "ffn_gate_shexp");
                ly.ffn_down_shexp = layer_tensor(m, il, "ffn_down_shexp");
                ly.ffn_up_shexp = layer_tensor(m, il, "ffn_up_shexp");
            }
        }
        m.layers.push(ly);
    }
}

// models/pangu-embed.cpp: llama's layers, biased attention
fn load_tensors_pangu_embed(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight", false);
    if m.output.p == 0 { m.output = m.tok_embd; }
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        load_qkv(m, il, ly);
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.bo = layer_tensor(m, il, "attn_output", true, "bias");
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        ly.ffn_gate = layer_tensor(m, il, "ffn_gate");
        ly.ffn_down = layer_tensor(m, il, "ffn_down");
        ly.ffn_up = layer_tensor(m, il, "ffn_up");
        m.layers.push(ly);
    }
}

// models/limite.cpp
fn load_tensors_limite(m: Model&) {
    let hp .= m.hp;
    m.tok_embd = tensor(m, "token_embd.weight");
    m.value_embd = tensor(m, "value_embd.weight");
    m.output = tensor(m, "output.weight", false);
    if m.output.p == 0 { m.output = m.tok_embd; }
    let n_taps = hp.n_mudd_taps as i64;
    for il in hp.n_layer as i64 {
        var ly = Layer { .. };
        load_qkv(m, il, ly);
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.attn_gate = layer_tensor(m, il, "attn_gate", false);
        ly.attn_ve_gate = layer_tensor(m, il, "attn_ve_gate", false);
        ly.attn_xsa_alpha = layer_tensor(m, il, "attn_xsa_alpha", false);
        ly.attn_resid_scale = layer_tensor(m, il, "attn_resid_scale");
        ly.ffn_resid_scale = layer_tensor(m, il, "ffn_resid_scale");
        ly.ffn_gate = layer_tensor(m, il, "ffn_gate");
        ly.ffn_down = layer_tensor(m, il, "ffn_down");
        ly.ffn_up = layer_tensor(m, il, "ffn_up");
        if n_taps > 0 && hp.mudd_tap_idx[il * n_taps] >= 0 {
            // rows [0, n_taps) mix the attention's input, rows [n_taps, 2 * n_taps) the residual
            ly.mudd_down = layer_tensor(m, il, "mudd_down");
            ly.mudd_up = layer_tensor(m, il, "mudd_up");
            ly.mudd_up_b = layer_tensor(m, il, "mudd_up", true, "bias");
        }
        m.layers.push(ly);
    }
}

// models/hrm-text.cpp: blocks [0, lps) are the low stack, [lps, 2 lps) the
// high one; every pass's slots alias them.
fn load_tensors_hrm_text(m: Model&) {
    let hp .= m.hp;
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output = tensor(m, "output.weight", false);
    if m.output.p == 0 { m.output = m.tok_embd; }
    m.hrm_z_l_init = tensor(m, "hrm.z_l_init");
    let lps = hp.n_hrm_layers_per_stack as i64;
    let n_l = hp.n_hrm_l_cycles as i64;
    var stacks: Layer[>..] = [];
    for bid in 2 * lps {
        var ly = Layer { .. };
        load_qkv(m, bid, ly);
        ly.attn_gate = layer_tensor(m, bid, "attn_gate");
        ly.wo = layer_tensor(m, bid, "attn_output");
        ly.ffn_gate = layer_tensor(m, bid, "ffn_gate");
        ly.ffn_down = layer_tensor(m, bid, "ffn_down");
        ly.ffn_up = layer_tensor(m, bid, "ffn_up");
        stacks.push(ly);
    }
    for h in hp.n_hrm_h_cycles as i64 {
        for l in n_l + 1 {
            let base = if l == n_l { lps } else { 0 };
            for il in lps { m.layers.push(stacks[base + il]); }
        }
    }
}

// models/spark2-5.cpp
fn load_tensors_spark2_5(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight", false);
    if m.output.p == 0 { m.output = m.tok_embd; }
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        load_qkv(m, il, ly);
        ly.attn_gate = layer_tensor(m, il, "attn_gate");
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        ly.ffn_gate = layer_tensor(m, il, "ffn_gate");
        ly.ffn_up = layer_tensor(m, il, "ffn_up");
        ly.ffn_down = layer_tensor(m, il, "ffn_down");
        m.layers.push(ly);
    }
}

// models/k2-horizon.cpp
fn load_tensors_k2_horizon(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight", false);
    if m.output.p == 0 { m.output = m.tok_embd; }
    let hp .= m.hp;
    for il in hp.n_layer as i64 {
        let is_moe_layer = hp.n_expert > 0 && il >= hp.n_layer_dense_lead;
        let is_mova_layer = is_moe_layer && hp.n_value_expert > 0;
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        ly.wq = layer_tensor(m, il, "attn_q");
        ly.wk = layer_tensor(m, il, "attn_k");
        // one norm weight per head
        ly.attn_q_norm = layer_tensor(m, il, "attn_q_norm", false);
        ly.attn_k_norm = layer_tensor(m, il, "attn_k_norm", false);
        if is_mova_layer {
            ly.attn_v_gate = layer_tensor(m, il, "attn_v_gate");
            ly.attn_v_gate_b = layer_bias(m, il, "attn_v_gate");
            ly.attn_v_exps = layer_tensor(m, il, "attn_v_exps");
        } else {
            ly.wv = layer_tensor(m, il, "attn_v");
        }
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.attn_gate = layer_tensor(m, il, "attn_gate", false);
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        if is_moe_layer {
            if hp.n_ff_exp[il] == 0 { abort("K2 Horizon MoE layer requires expert_feed_forward_length"); }
            ly.ffn_gate_inp = layer_tensor(m, il, "ffn_gate_inp");
            ly.ffn_exp_probs_b = layer_tensor(m, il, "exp_probs_b", false, "bias");
            ly.ffn_up_exps = layer_tensor(m, il, "ffn_up_exps");
            ly.ffn_gate_exps = layer_tensor(m, il, "ffn_gate_exps");
            ly.ffn_down_exps = layer_tensor(m, il, "ffn_down_exps");
            if hp.n_expert_shared > 0 {
                ly.ffn_up_shexp = layer_tensor(m, il, "ffn_up_shexp");
                ly.ffn_gate_shexp = layer_tensor(m, il, "ffn_gate_shexp");
                ly.ffn_down_shexp = layer_tensor(m, il, "ffn_down_shexp");
            }
        } else {
            ly.ffn_up = layer_tensor(m, il, "ffn_up");
            ly.ffn_gate = layer_tensor(m, il, "ffn_gate");
            ly.ffn_down = layer_tensor(m, il, "ffn_down");
        }
        m.layers.push(ly);
    }
}

// models/olmoe.cpp, minimax-m2.cpp: full-width Q/K norms, experts in every
// layer (minimax-m2's with a selection bias)
fn load_tensors_olmoe(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight");
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        load_qkv(m, il, ly);
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.attn_q_norm = layer_tensor(m, il, "attn_q_norm");
        ly.attn_k_norm = layer_tensor(m, il, "attn_k_norm");
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        ly.ffn_gate_inp = layer_tensor(m, il, "ffn_gate_inp");
        if m.hp.n_expert == 0 { abort("n_expert must be > 0"); }
        if m.hp.n_expert_used == 0 { abort("n_expert_used must be > 0"); }
        ly.ffn_gate_exps = layer_tensor(m, il, "ffn_gate_exps");
        ly.ffn_down_exps = layer_tensor(m, il, "ffn_down_exps");
        ly.ffn_up_exps = layer_tensor(m, il, "ffn_up_exps");
        if m.hp.arch == Arch.MinimaxM2 { ly.ffn_exp_probs_b = layer_tensor(m, il, "exp_probs_b", true, "bias"); }
        m.layers.push(ly);
    }
}

// models/phimoe.cpp: phi3's layers with biased norms and experts
fn load_tensors_phimoe(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output_norm_b = tensor(m, "output_norm.bias");
    m.output = tensor(m, "output.weight");
    m.output_b = tensor(m, "output.bias");
    let rope_long = tensor(m, "rope_factors_long.weight", false);     // one, shared by every layer
    let rope_short = tensor(m, "rope_factors_short.weight", false);
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        ly.attn_norm_b = layer_tensor(m, il, "attn_norm", true, "bias");
        load_qkv(m, il, ly);
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.bo = layer_tensor(m, il, "attn_output", true, "bias");
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        ly.ffn_norm_b = layer_tensor(m, il, "ffn_norm", true, "bias");
        ly.ffn_gate_inp = layer_tensor(m, il, "ffn_gate_inp");
        ly.ffn_gate_exps = layer_tensor(m, il, "ffn_gate_exps");
        ly.ffn_down_exps = layer_tensor(m, il, "ffn_down_exps");
        ly.ffn_up_exps = layer_tensor(m, il, "ffn_up_exps");
        ly.rope_long = rope_long;
        ly.rope_short = rope_short;
        m.layers.push(ly);
    }
}

// models/xverse.cpp, orion.cpp, baichuan.cpp, plamo.cpp, seed-oss.cpp:
// llama's layers with no optional tensor but Q, K and V's biases; orion's
// norms with biases, plamo's one norm for attention and feed-forward,
// seed_oss's feed-forward norm named post_attention_norm and its output
// tied if missing.
fn load_tensors_plain(m: Model&) {
    let arch = m.hp.arch;
    let orion = arch == Arch.Orion;
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    if orion { m.output_norm_b = tensor(m, "output_norm.bias"); }
    m.output = tensor(m, "output.weight", arch != Arch.SeedOss);
    if m.output.p == 0 { m.output = m.tok_embd; }
    if arch == Arch.Moshi {
        // the last entries of the vocabulary are input-only: the head has no logits for them
        let n_vocab_out = ggml::ne(m.output, 1);
        if n_vocab_out < 1 || n_vocab_out > ggml::ne(m.tok_embd, 1) {
            abort(str("tensor 'output.weight' has invalid head size ", n_vocab_out, " (vocab size ", ggml::ne(m.tok_embd, 1), ")"));
        }
    }
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        if orion { ly.attn_norm_b = layer_tensor(m, il, "attn_norm", true, "bias"); }
        load_qkv(m, il, ly);
        ly.wo = layer_tensor(m, il, "attn_output");
        if arch == Arch.SeedOss { ly.ffn_norm = layer_tensor(m, il, "post_attention_norm"); }
        else if arch != Arch.Plamo { ly.ffn_norm = layer_tensor(m, il, "ffn_norm"); }
        if orion { ly.ffn_norm_b = layer_tensor(m, il, "ffn_norm", true, "bias"); }
        ly.ffn_gate = layer_tensor(m, il, "ffn_gate");
        ly.ffn_down = layer_tensor(m, il, "ffn_down");
        ly.ffn_up = layer_tensor(m, il, "ffn_up");
        m.layers.push(ly);
    }
}

// models/talkie.cpp: norms without weights, a scale per head of Q, the
// embeddings' skip connection into every layer
fn load_tensors_talkie(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output = tensor(m, "output.weight");
    for il in m.hp.n_layer as i64 {
        var ly = Layer { .. };
        load_qkv(m, il, ly);
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.attn_q_norm = layer_tensor(m, il, "attn_q_norm");
        ly.ffn_gate = layer_tensor(m, il, "ffn_gate");
        ly.ffn_up = layer_tensor(m, il, "ffn_up");
        ly.ffn_down = layer_tensor(m, il, "ffn_down");
        ly.out_scale = layer_tensor(m, il, "layer_output_scale");
        m.layers.push(ly);
    }
}

// models/codeshell.cpp, jais2.cpp: LayerNorms and biases everywhere,
// rope, a feed-forward without gate; codeshell's embeddings are the
// output's if missing, jais2's output the embeddings
fn load_tensors_codeshell(m: Model&) {
    let jais2 = m.hp.arch == Arch.Jais2;
    m.tok_embd = tensor(m, "token_embd.weight", jais2);
    if m.tok_embd.p == 0 { m.tok_embd = tensor(m, "output.weight"); }
    m.output_norm = tensor(m, "output_norm.weight");
    m.output_norm_b = tensor(m, "output_norm.bias");
    m.output = tensor(m, "output.weight", !jais2);
    if m.output.p == 0 { m.output = m.tok_embd; }
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        ly.attn_norm_b = layer_tensor(m, il, "attn_norm", true, "bias");
        load_qkv(m, il, ly);
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.bo = layer_tensor(m, il, "attn_output", true, "bias");
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        ly.ffn_norm_b = layer_tensor(m, il, "ffn_norm", true, "bias");
        ly.ffn_down = layer_tensor(m, il, "ffn_down");
        ly.ffn_down_b = layer_tensor(m, il, "ffn_down", true, "bias");
        ly.ffn_up = layer_tensor(m, il, "ffn_up");
        ly.ffn_up_b = layer_tensor(m, il, "ffn_up", true, "bias");
        m.layers.push(ly);
    }
}

// models/ernie4-5.cpp, as paddleocr and ernie4_5-moe reuse it: llama's
// layers with an optional output bias, no other; ernie4_5-moe's experts
fn load_tensors_ernie4_5(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight", false);
    if m.output.p == 0 { m.output = m.tok_embd; }
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        load_qkv(m, il, ly);
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.bo = layer_bias(m, il, "attn_output");
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        if m.hp.arch == Arch.Ernie4_5Moe && il >= m.hp.n_layer_dense_lead {
            // the experts, and a shared one; the graph uses them only in
            // every n_moe_layer_step-th layer
            ly.ffn_gate_inp = layer_tensor(m, il, "ffn_gate_inp");
            ly.ffn_exp_probs_b = layer_tensor(m, il, "exp_probs_b", false, "bias");
            ly.ffn_gate_exps = layer_tensor(m, il, "ffn_gate_exps", false);
            ly.ffn_down_exps = layer_tensor(m, il, "ffn_down_exps");
            ly.ffn_up_exps = layer_tensor(m, il, "ffn_up_exps");
            if m.hp.n_ff_shexp > 0 {
                ly.ffn_gate_shexp = layer_tensor(m, il, "ffn_gate_shexp");
                ly.ffn_down_shexp = layer_tensor(m, il, "ffn_down_shexp");
                ly.ffn_up_shexp = layer_tensor(m, il, "ffn_up_shexp");
            }
        } else {
            ly.ffn_gate = layer_tensor(m, il, "ffn_gate");
            ly.ffn_down = layer_tensor(m, il, "ffn_down");
            ly.ffn_up = layer_tensor(m, il, "ffn_up");
        }
        m.layers.push(ly);
    }
}

// models/grok.cpp: GELU experts, an optional dense feed-forward beside
// them, norms after the attention and the feed-forward
fn load_tensors_grok(m: Model&) {
    if m.hp.n_expert == 0 { abort("grok model cannot have zero experts"); }
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight", false);
    if m.output.p == 0 { m.output = m.tok_embd; }
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        load_qkv(m, il, ly);
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.attn_post_norm = layer_tensor(m, il, "attn_output_norm");
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        ly.ffn_gate = layer_tensor(m, il, "ffn_gate", false);
        ly.ffn_down = layer_tensor(m, il, "ffn_down", false);
        ly.ffn_up = layer_tensor(m, il, "ffn_up", false);
        ly.ffn_gate_inp = layer_tensor(m, il, "ffn_gate_inp");
        ly.ffn_gate_exps = layer_tensor(m, il, "ffn_gate_exps", false);
        ly.ffn_down_exps = layer_tensor(m, il, "ffn_down_exps");
        ly.ffn_up_exps = layer_tensor(m, il, "ffn_up_exps");
        ly.ffn_post_norm = layer_tensor(m, il, "layer_output_norm", false);
        if ly.ffn_post_norm.p == 0 { ly.ffn_post_norm = layer_tensor(m, il, "post_ffw_norm"); }
        m.layers.push(ly);
    }
}

// models/deepseek.cpp, dots1.cpp, bailingmoe.cpp: llama's layers, experts
// and shared ones after the leading dense layers (in every layer for
// bailingmoe); dots1's Q and K normed, a selection bias
fn load_tensors_deepseek(m: Model&) {
    // bailingmoe2: dots1's layers with a fused QKV
    let bm2 = m.hp.arch == Arch.Bailingmoe2;
    let dots1 = m.hp.arch == Arch.Dots1 || bm2;
    let n_dense = if m.hp.arch == Arch.Bailingmoe { 0 } else { m.hp.n_layer_dense_lead as i64 };
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight", m.hp.arch != Arch.Deepseek);
    if m.output.p == 0 { m.output = m.tok_embd; }
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        if bm2 { ly.wqkv = layer_tensor(m, il, "attn_qkv"); } else { load_qkv(m, il, ly); }
        ly.wo = layer_tensor(m, il, "attn_output");
        if dots1 {
            ly.attn_k_norm = layer_tensor(m, il, "attn_k_norm");
            ly.attn_q_norm = layer_tensor(m, il, "attn_q_norm");
        }
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        if il < n_dense {
            ly.ffn_gate = layer_tensor(m, il, "ffn_gate");
            ly.ffn_down = layer_tensor(m, il, "ffn_down");
            ly.ffn_up = layer_tensor(m, il, "ffn_up");
        } else {
            ly.ffn_gate_inp = layer_tensor(m, il, "ffn_gate_inp");
            if dots1 { ly.ffn_exp_probs_b = layer_tensor(m, il, "exp_probs_b", false, "bias"); }
            if m.hp.n_expert == 0 { abort("n_expert must be > 0"); }
            if m.hp.n_expert_used == 0 { abort("n_expert_used must be > 0"); }
            ly.ffn_gate_exps = layer_tensor(m, il, "ffn_gate_exps");
            ly.ffn_down_exps = layer_tensor(m, il, "ffn_down_exps");
            ly.ffn_up_exps = layer_tensor(m, il, "ffn_up_exps");
            ly.ffn_gate_shexp = layer_tensor(m, il, "ffn_gate_shexp");
            ly.ffn_down_shexp = layer_tensor(m, il, "ffn_down_shexp");
            ly.ffn_up_shexp = layer_tensor(m, il, "ffn_up_shexp");
        }
        m.layers.push(ly);
    }
}

// models/deepseek2.cpp: low-rank Q (but the lite models), the keys and
// values compressed to one latent (MLA, its key and value projections
// absorbed), experts with shared experts after the leading dense layers
fn load_tensors_deepseek2(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight", false);
    if m.output.p == 0 { m.output = m.tok_embd; }
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        if m.hp.n_lora_q > 0 { ly.attn_q_a_norm = layer_tensor(m, il, "attn_q_a_norm"); }
        ly.attn_kv_a_norm = layer_tensor(m, il, "attn_kv_a_norm");
        if m.hp.n_lora_q > 0 {
            ly.wq_a = layer_tensor(m, il, "attn_q_a");
            ly.wq_b = layer_tensor(m, il, "attn_q_b");
        } else {
            ly.wq = layer_tensor(m, il, "attn_q");
        }
        ly.wkv_a_mqa = layer_tensor(m, il, "attn_kv_a_mqa");
        ly.wk_b = layer_tensor(m, il, "attn_k_b");
        ly.wv_b = layer_tensor(m, il, "attn_v_b");
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        if il < m.hp.n_layer_dense_lead {
            ly.ffn_gate = layer_tensor(m, il, "ffn_gate");
            ly.ffn_down = layer_tensor(m, il, "ffn_down");
            ly.ffn_up = layer_tensor(m, il, "ffn_up");
        } else {
            ly.ffn_gate_inp = layer_tensor(m, il, "ffn_gate_inp");
            ly.ffn_exp_probs_b = layer_tensor(m, il, "exp_probs_b", false, "bias");
            if m.hp.n_expert == 0 { abort("n_expert must be > 0"); }
            if m.hp.n_expert_used == 0 { abort("n_expert_used must be > 0"); }
            ly.ffn_down_exps = layer_tensor(m, il, "ffn_down_exps");
            ly.ffn_gate_up_exps = layer_tensor(m, il, "ffn_gate_up_exps", false);
            if ly.ffn_gate_up_exps.p == 0 {
                ly.ffn_gate_exps = layer_tensor(m, il, "ffn_gate_exps");
                ly.ffn_up_exps = layer_tensor(m, il, "ffn_up_exps");
            }
            ly.ffn_gate_shexp = layer_tensor(m, il, "ffn_gate_shexp");
            ly.ffn_down_shexp = layer_tensor(m, il, "ffn_down_shexp");
            ly.ffn_up_shexp = layer_tensor(m, il, "ffn_up_shexp");
        }
        m.layers.push(ly);
    }
}

// models/deepseek2ocr.cpp: deepseek2's layers without MLA: Q, K and V, a
// dense FFN in the leading layers, experts with shared experts after
fn load_tensors_deepseek2ocr(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight", false);
    if m.output.p == 0 { m.output = m.tok_embd; }
    for il in m.hp.n_layer as i64 {
        var ly = Layer { .. };
        load_qkv(m, il, ly);
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        ly.attn_norm = layer_tensor(m, il, "attn_norm");
        if il < m.hp.n_layer_dense_lead {
            ly.ffn_down = layer_tensor(m, il, "ffn_down");
            ly.ffn_up = layer_tensor(m, il, "ffn_up");
            ly.ffn_gate = layer_tensor(m, il, "ffn_gate");
        } else {
            ly.ffn_gate_inp = layer_tensor(m, il, "ffn_gate_inp");
            ly.ffn_exp_probs_b = layer_tensor(m, il, "exp_probs_b", false, "bias");
            if m.hp.n_expert == 0 { abort("n_expert must be > 0"); }
            if m.hp.n_expert_used == 0 { abort("n_expert_used must be > 0"); }
            ly.ffn_down_exps = layer_tensor(m, il, "ffn_down_exps");
            ly.ffn_gate_up_exps = layer_tensor(m, il, "ffn_gate_up_exps", false);
            if ly.ffn_gate_up_exps.p == 0 {
                ly.ffn_gate_exps = layer_tensor(m, il, "ffn_gate_exps");
                ly.ffn_up_exps = layer_tensor(m, il, "ffn_up_exps");
            }
            ly.ffn_gate_shexp = layer_tensor(m, il, "ffn_gate_shexp");
            ly.ffn_down_shexp = layer_tensor(m, il, "ffn_down_shexp");
            ly.ffn_up_shexp = layer_tensor(m, il, "ffn_up_shexp");
        }
        m.layers.push(ly);
    }
}

// models/llama4.cpp: llama's layers, experts with a shared expert in every
// interleave_moe_layer_step-th layer
fn load_tensors_llama4(m: Model&) {
    if m.hp.n_expert == 0 { abort("llama4 model cannot have zero experts"); }
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight", false);
    if m.output.p == 0 { m.output = m.tok_embd; }
    let rope_freqs = tensor(m, "rope_freqs.weight", false);   // one, shared by every layer
    for il in m.hp.n_layer as i64 {
        let is_moe_layer = m.hp.n_moe_layer_step > 0 && (il + 1) % m.hp.n_moe_layer_step == 0;
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        load_qkv(m, il, ly);
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        ly.rope_freqs = rope_freqs;
        if is_moe_layer {
            ly.ffn_gate_inp = layer_tensor(m, il, "ffn_gate_inp");
            ly.ffn_gate_exps = layer_tensor(m, il, "ffn_gate_exps");
            ly.ffn_down_exps = layer_tensor(m, il, "ffn_down_exps");
            ly.ffn_up_exps = layer_tensor(m, il, "ffn_up_exps");
            ly.ffn_gate_shexp = layer_tensor(m, il, "ffn_gate_shexp");
            ly.ffn_down_shexp = layer_tensor(m, il, "ffn_down_shexp");
            ly.ffn_up_shexp = layer_tensor(m, il, "ffn_up_shexp");
        } else {
            ly.ffn_gate = layer_tensor(m, il, "ffn_gate");
            ly.ffn_down = layer_tensor(m, il, "ffn_down");
            ly.ffn_up = layer_tensor(m, il, "ffn_up");
        }
        m.layers.push(ly);
    }
}

// models/beam.cpp: Q/K norms, a gate with a bias per head, norms after both
// halves, experts after the leading dense layers
fn load_tensors_beam(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight", false);
    if m.output.p == 0 { m.output = m.tok_embd; }
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        ly.attn_post_norm = layer_tensor(m, il, "post_attention_norm");
        load_qkv(m, il, ly);
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.attn_q_norm = layer_tensor(m, il, "attn_q_norm");
        ly.attn_k_norm = layer_tensor(m, il, "attn_k_norm");
        ly.attn_gate = layer_tensor(m, il, "attn_gate");
        ly.attn_gate_b = layer_tensor(m, il, "attn_gate", true, "bias");
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        ly.ffn_post_norm = layer_tensor(m, il, "post_ffw_norm");
        if il < m.hp.n_layer_dense_lead {
            ly.ffn_gate = layer_tensor(m, il, "ffn_gate");
            ly.ffn_down = layer_tensor(m, il, "ffn_down");
            ly.ffn_up = layer_tensor(m, il, "ffn_up");
        } else {
            ly.ffn_gate_inp = layer_tensor(m, il, "ffn_gate_inp");
            ly.ffn_exp_probs_b = layer_tensor(m, il, "exp_probs_b", true, "bias");
            ly.ffn_gate_exps = layer_tensor(m, il, "ffn_gate_exps");
            ly.ffn_down_exps = layer_tensor(m, il, "ffn_down_exps");
            ly.ffn_up_exps = layer_tensor(m, il, "ffn_up_exps");
        }
        m.layers.push(ly);
    }
}

// models/muse-spark.cpp: muse-glimmer's attention, weighted residuals, and
// experts in a latent space with norms before and after them
fn load_tensors_muse_spark(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight");
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        load_qkv(m, il, ly);
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.attn_q_norm = layer_tensor(m, il, "attn_q_norm");
        ly.attn_k_norm = layer_tensor(m, il, "attn_k_norm");
        ly.attn_gate = layer_tensor(m, il, "attn_gate");
        ly.attn_resid_alpha = layer_tensor(m, il, "attn_resid_alpha");
        ly.attn_resid_beta = layer_tensor(m, il, "attn_resid_beta");
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        ly.ffn_post_norm = layer_tensor(m, il, "post_ffw_norm");
        ly.ffn_resid_alpha = layer_tensor(m, il, "ffn_resid_alpha");
        ly.ffn_resid_beta = layer_tensor(m, il, "ffn_resid_beta");
        ly.ffn_gate_inp = layer_tensor(m, il, "ffn_gate_inp");
        ly.ffn_exp_probs_b = layer_tensor(m, il, "exp_probs_b", true, "bias");
        ly.ffn_latent_down = layer_tensor(m, il, "ffn_latent_down");
        ly.ffn_latent_up = layer_tensor(m, il, "ffn_latent_up");
        ly.ffn_pre_exp_norm = layer_tensor(m, il, "ffn_pre_exp_norm");
        ly.ffn_post_exp_norm = layer_tensor(m, il, "ffn_post_exp_norm");
        ly.ffn_gate_exps = layer_tensor(m, il, "ffn_gate_exps");
        ly.ffn_up_exps = layer_tensor(m, il, "ffn_up_exps");
        ly.ffn_down_exps = layer_tensor(m, il, "ffn_down_exps");
        m.layers.push(ly);
    }
}

// models/muse-glimmer.cpp: Q/K norms, a sigmoid gate on the attention's
// output, norms after the attention and the feed-forward
fn load_tensors_muse_glimmer(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight");
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        ly.attn_post_norm = layer_tensor(m, il, "post_attention_norm");
        load_qkv(m, il, ly);
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.attn_q_norm = layer_tensor(m, il, "attn_q_norm");
        ly.attn_k_norm = layer_tensor(m, il, "attn_k_norm");
        ly.attn_gate = layer_tensor(m, il, "attn_gate");
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        ly.ffn_post_norm = layer_tensor(m, il, "post_ffw_norm");
        ly.ffn_gate = layer_tensor(m, il, "ffn_gate");
        ly.ffn_down = layer_tensor(m, il, "ffn_down");
        ly.ffn_up = layer_tensor(m, il, "ffn_up");
        m.layers.push(ly);
    }
}

// models/flint.cpp, exaone-moe.cpp: qwen3's attention (flint's with a sink
// per head, exaone-moe's with rope factors), experts and a shared expert
// after the leading dense layers
fn load_tensors_flint(m: Model&) {
    let flint = m.hp.arch == Arch.Flint;
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight");
    let rope_freqs = if flint { ggml::NONE } else { tensor(m, "rope_freqs.weight", false) };   // one, shared by every layer
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        load_qkv(m, il, ly);
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.rope_freqs = rope_freqs;
        ly.attn_k_norm = layer_tensor(m, il, "attn_k_norm");
        ly.attn_q_norm = layer_tensor(m, il, "attn_q_norm");
        if flint { ly.attn_sinks = layer_tensor(m, il, "attn_sinks"); }
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        if il < m.hp.n_layer_dense_lead {
            ly.ffn_gate = layer_tensor(m, il, "ffn_gate");
            ly.ffn_down = layer_tensor(m, il, "ffn_down");
            ly.ffn_up = layer_tensor(m, il, "ffn_up");
        } else {
            ly.ffn_gate_inp = layer_tensor(m, il, "ffn_gate_inp");
            ly.ffn_exp_probs_b = layer_tensor(m, il, "exp_probs_b", false, "bias");
            if m.hp.n_expert == 0 { abort("n_expert must be > 0"); }
            if m.hp.n_expert_used == 0 { abort("n_expert_used must be > 0"); }
            ly.ffn_gate_exps = layer_tensor(m, il, "ffn_gate_exps");
            ly.ffn_down_exps = layer_tensor(m, il, "ffn_down_exps");
            ly.ffn_up_exps = layer_tensor(m, il, "ffn_up_exps");
            ly.ffn_gate_shexp = layer_tensor(m, il, "ffn_gate_shexp");
            ly.ffn_down_shexp = layer_tensor(m, il, "ffn_down_shexp");
            ly.ffn_up_shexp = layer_tensor(m, il, "ffn_up_shexp");
        }
        m.layers.push(ly);
    }
}

// models/metis16.cpp: the physical layers (attention or mamba2, latent
// experts) run in passes, the logical layers past the first pass the same
// tensors; streams mixed per pass, a depth memory, a continuation head
fn load_tensors_metis16(m: Model&) {
    let hp .= m.hp;
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight", false);
    if m.output.p == 0 { m.output = m.tok_embd; }
    m.stream_embd = tensor(m, "stream_embd.weight");
    m.depth_mem_state_write = tensor(m, "depth_mem_state_write.weight");
    m.depth_mem_meta_write = tensor(m, "depth_mem_meta_write.weight");
    m.depth_mem_entry_bias = tensor(m, "depth_mem_entry_bias.weight");
    m.depth_mem_query = tensor(m, "depth_mem_query.weight");
    m.depth_mem_query_b = tensor(m, "depth_mem_query.bias");
    m.depth_mem_key = tensor(m, "depth_mem_key.weight");
    m.depth_mem_key_b = tensor(m, "depth_mem_key.bias");
    m.depth_mem_value = tensor(m, "depth_mem_value.weight");
    m.depth_mem_value_b = tensor(m, "depth_mem_value.bias");
    m.depth_mem_out = tensor(m, "depth_mem_out.weight");
    m.depth_mem_out_b = tensor(m, "depth_mem_out.bias");
    m.depth_mem_route_state = tensor(m, "depth_mem_route_state.weight");
    m.depth_mem_route_retr = tensor(m, "depth_mem_route_retr.weight");
    m.depth_mem_route_diff = tensor(m, "depth_mem_route_diff.weight");
    m.depth_mem_route_hist = tensor(m, "depth_mem_route_hist.weight");
    m.depth_mem_route_b = tensor(m, "depth_mem_route.bias");
    m.depth_mem_stream_gate = tensor(m, "depth_mem_stream_gate.weight");
    m.depth_mem_stream_gate_b = tensor(m, "depth_mem_stream_gate.bias");
    m.cont_hidden_state = tensor(m, "cont_hidden_state.weight");
    m.cont_hidden_retr = tensor(m, "cont_hidden_retr.weight");
    m.cont_hidden_diff = tensor(m, "cont_hidden_diff.weight");
    m.cont_hidden_route = tensor(m, "cont_hidden_route.weight");
    m.cont_hidden_b = tensor(m, "cont_hidden.bias");
    m.cont_output = tensor(m, "cont_output.weight");
    m.cont_output_b = tensor(m, "cont_output.bias");
    let n_phys = (hp.n_layer / hp.metis_n_pass) as i64;
    for il in n_phys {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        ly.hc_attn_mix = layer_tensor(m, il, "hc_attn_mix");
        ly.hc_attn_read = layer_tensor(m, il, "hc_attn_read");
        ly.hc_attn_write = layer_tensor(m, il, "hc_attn_write");
        ly.hc_ffn_mix = layer_tensor(m, il, "hc_ffn_mix");
        ly.hc_ffn_read = layer_tensor(m, il, "hc_ffn_read");
        ly.hc_ffn_write = layer_tensor(m, il, "hc_ffn_write");
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        if hp.is_recr[il] {
            ly.ssm_in = layer_tensor(m, il, "ssm_in");
            ly.ssm_conv1d = layer_tensor(m, il, "ssm_conv1d");
            ly.ssm_conv1d_b = layer_tensor(m, il, "ssm_conv1d", true, "bias");
            ly.ssm_dt_b = layer_tensor(m, il, "ssm_dt", true, "bias");
            ly.ssm_norm = layer_tensor(m, il, "ssm_norm");
            ly.ssm_out = layer_tensor(m, il, "ssm_out");
            ly.ssm_a = tensor(m, str("blk.", il, ".ssm_a"));
            ly.ssm_d = tensor(m, str("blk.", il, ".ssm_d"));
        } else {
            ly.wqkv = layer_tensor(m, il, "attn_qkv");
            ly.wo = layer_tensor(m, il, "attn_output");
            ly.attn_pass_lora_down = layer_tensor(m, il, "attn_pass_lora_down");
            ly.attn_pass_lora_up = layer_tensor(m, il, "attn_pass_lora_up");
            ly.attn_pass_gate = layer_tensor(m, il, "attn_pass_gate");
        }
        ly.ffn_latent_down = layer_tensor(m, il, "ffn_latent_down");
        ly.ffn_latent_up = layer_tensor(m, il, "ffn_latent_up");
        ly.ffn_gate_inp = layer_tensor(m, il, "ffn_gate_inp");
        ly.ffn_gate_inp_b = layer_tensor(m, il, "ffn_gate_inp", true, "bias");
        ly.ffn_exp_probs_b = layer_tensor(m, il, "exp_probs_b", true, "bias");
        ly.ffn_exp_embd = layer_tensor(m, il, "ffn_exp_embd");
        ly.ffn_gate_up_exps = layer_tensor(m, il, "ffn_gate_up_exps");
        ly.ffn_down_exps = layer_tensor(m, il, "ffn_down_exps");
        ly.ffn_gate_shexp = layer_tensor(m, il, "ffn_gate_shexp");
        ly.ffn_up_shexp = layer_tensor(m, il, "ffn_up_shexp");
        ly.ffn_down_shexp = layer_tensor(m, il, "ffn_down_shexp");
        m.layers.push(ly);
    }
    // the later passes' logical layers share the physical layers' weights, and so their scales
    for il in n_phys..hp.n_layer as i64 {
        let ly = m.layers[il % n_phys];
        m.layers.push(ly);
    }
}

// models/deepseek41.cpp
fn load_tensors_deepseek41(m: Model&) {
    let hp .= m.hp;
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight");
    if hp.ple_n_heads > 0 { m.per_layer_tok_embd = tensor(m, "per_layer_token_embd.weight"); }
    for il in hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        ly.attn_sinks = layer_tensor(m, il, "attn_sinks");
        ly.wq_a = layer_tensor(m, il, "attn_q_a");
        ly.attn_q_a_norm = layer_tensor(m, il, "attn_q_a_norm");
        ly.wq_b = layer_tensor(m, il, "attn_q_b");
        ly.wkv = layer_tensor(m, il, "attn_kv");
        ly.attn_kv_a_norm = layer_tensor(m, il, "attn_kv_a_norm");
        ly.wo_a = layer_tensor(m, il, "attn_output_a");
        ly.wo_b = layer_tensor(m, il, "attn_output_b");
        ly.hc_attn_fn = layer_tensor(m, il, "hc_attn_fn");
        ly.hc_attn_base = layer_tensor(m, il, "hc_attn_base");
        ly.hc_attn_scale = layer_tensor(m, il, "hc_attn_scale");
        ly.hc_ffn_fn = layer_tensor(m, il, "hc_ffn_fn");
        ly.hc_ffn_base = layer_tensor(m, il, "hc_ffn_base");
        ly.hc_ffn_scale = layer_tensor(m, il, "hc_ffn_scale");
        if hp.dsv41_kv_src[il] == il {
            ly.attn_comp_wkv = layer_tensor(m, il, "attn_compressor_kv");
            ly.attn_comp_norm = layer_tensor(m, il, "attn_compressor_norm");
            if hp.compress_ratios[il] > 1 { ly.attn_comp_wgate = layer_tensor(m, il, "attn_compressor_gate"); }
            ly.indexer_attn_k = layer_tensor(m, il, "indexer.attn_k");
            ly.indexer_k_norm = layer_tensor(m, il, "indexer.k_norm");
        }
        if hp.dsv41_topk_src[il] == il {
            ly.indexer_attn_q_b = layer_tensor(m, il, "indexer.attn_q_b");
            ly.indexer_proj = layer_tensor(m, il, "indexer.proj");
        }
        if hp.is_ple[il] {
            ly.engram_kv = layer_tensor(m, il, "engram_kv");
            ly.engram_gate = layer_tensor(m, il, "engram_gate");
        }
        ly.ffn_gate_inp = layer_tensor(m, il, "ffn_gate_inp");
        ly.ffn_exp_probs_b = layer_tensor(m, il, "exp_probs_b", true, "bias");
        ly.ffn_exp_probs_b_vl = layer_tensor(m, il, "exp_probs_b_vl", false, "bias");   // images only, not ported
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        ly.ffn_gate_exps = layer_tensor(m, il, "ffn_gate_exps");
        ly.ffn_down_exps = layer_tensor(m, il, "ffn_down_exps");
        ly.ffn_up_exps = layer_tensor(m, il, "ffn_up_exps");
        ly.ffn_gate_shexp = layer_tensor(m, il, "ffn_gate_shexp");
        ly.ffn_down_shexp = layer_tensor(m, il, "ffn_down_shexp");
        ly.ffn_up_shexp = layer_tensor(m, il, "ffn_up_shexp");
        m.layers.push(ly);
    }
}

// a u32 array key of any length
fn get_u32_list(m: Model&, key: const u8[:], out: i32[>..]&) {
    let k = akey(m, key);
    let id = gguf::find_key(m.meta, k);
    guard id >= 0 && gguf::get_kv_type(m.meta, id) == gguf::ARRAY else { abort(str("array key not found in model: ", k)); }
    out.clear();
    out.resize(gguf::get_arr_n(m.meta, id), 0);
    gguf::get_arr_i32(m.meta, id, out);
}

// deepseek41: the Engram token map (engram.token_map)
var engram_token_map: i32[>..] = [];

// models/deepseek4.cpp
fn load_tensors_deepseek4(m: Model&) {
    let hp .= m.hp;
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight");
    m.hc_head_fn = tensor(m, "output_hc_fn.weight");
    m.hc_head_base = tensor(m, "output_hc_base.weight");
    m.hc_head_scale = tensor(m, "output_hc_scale.weight");
    for il in hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        ly.attn_sinks = layer_tensor(m, il, "attn_sinks");
        ly.wq_a = layer_tensor(m, il, "attn_q_a");
        ly.attn_q_a_norm = layer_tensor(m, il, "attn_q_a_norm");
        ly.wq_b = layer_tensor(m, il, "attn_q_b");
        ly.wkv = layer_tensor(m, il, "attn_kv");
        ly.attn_kv_a_norm = layer_tensor(m, il, "attn_kv_a_norm");
        ly.wo_a = layer_tensor(m, il, "attn_output_a");
        ly.wo_b = layer_tensor(m, il, "attn_output_b");
        ly.hc_attn_fn = layer_tensor(m, il, "hc_attn_fn");
        ly.hc_attn_base = layer_tensor(m, il, "hc_attn_base");
        ly.hc_attn_scale = layer_tensor(m, il, "hc_attn_scale");
        ly.hc_ffn_fn = layer_tensor(m, il, "hc_ffn_fn");
        ly.hc_ffn_base = layer_tensor(m, il, "hc_ffn_base");
        ly.hc_ffn_scale = layer_tensor(m, il, "hc_ffn_scale");
        let ratio = hp.compress_ratios[il];
        if ratio != 0 {
            ly.attn_comp_wkv = layer_tensor(m, il, "attn_compressor_kv");
            ly.attn_comp_wgate = layer_tensor(m, il, "attn_compressor_gate");
            ly.attn_comp_ape = layer_tensor(m, il, "attn_compressor_ape");
            ly.attn_comp_norm = layer_tensor(m, il, "attn_compressor_norm");
            if ratio == 4 {
                ly.indexer_proj = layer_tensor(m, il, "indexer.proj");
                ly.indexer_attn_q_b = layer_tensor(m, il, "indexer.attn_q_b");
                ly.indexer_comp_wkv = layer_tensor(m, il, "indexer_compressor_kv");
                ly.indexer_comp_wgate = layer_tensor(m, il, "indexer_compressor_gate");
                ly.indexer_comp_ape = layer_tensor(m, il, "indexer_compressor_ape");
                ly.indexer_comp_norm = layer_tensor(m, il, "indexer_compressor_norm");
            } else if ratio != 128 {
                abort("DeepSeek-V4 loader only supports compression ratios 0, 4, and 128");
            }
        }
        ly.ffn_gate_inp = layer_tensor(m, il, "ffn_gate_inp");
        if il < hp.dsv4_hash_layer_count { abort("deepseek4's hash-routed layers: not ported yet"); }
        ly.ffn_exp_probs_b = layer_tensor(m, il, "exp_probs_b", true, "bias");
        ly.ffn_exp_probs_b_vl = layer_tensor(m, il, "exp_probs_b_vl", false, "bias");   // images only, not ported
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        ly.ffn_gate_exps = layer_tensor(m, il, "ffn_gate_exps");
        ly.ffn_down_exps = layer_tensor(m, il, "ffn_down_exps");
        ly.ffn_up_exps = layer_tensor(m, il, "ffn_up_exps");
        ly.ffn_gate_shexp = layer_tensor(m, il, "ffn_gate_shexp");
        ly.ffn_down_shexp = layer_tensor(m, il, "ffn_down_shexp");
        ly.ffn_up_shexp = layer_tensor(m, il, "ffn_up_shexp");
        m.layers.push(ly);
    }
}

// models/qwen4exp.cpp
fn load_tensors_qwen4exp(m: Model&) {
    let hp .= m.hp;
    m.tok_embd = tensor(m, "token_embd.weight");
    m.hc_head_norm = tensor(m, "output_hc_norm.weight");
    m.hc_head_down = tensor(m, "output_hc_down.weight");
    m.hc_head_up = tensor(m, "output_hc_up.weight");
    m.output = tensor(m, "output.weight", false);
    if m.output.p == 0 { m.output = m.tok_embd; }
    if hp.ple_n_heads > 0 {
        m.per_layer_tok_embd = tensor(m, "per_layer_token_embd.weight");
        // an FP8 table keeps its checkpoint bytes: its scale applies after the gather
        m.per_layer_tok_embd_s = tensor(m, "per_layer_token_embd.scale", false);
        if m.per_layer_tok_embd_s.p != 0 && ggml::tensor_type(m.per_layer_tok_embd_s) != ggml::TYPE_F32 {
            abort("per_layer_token_embd.scale must be F32");
        }
    }
    for il in hp.n_layer as i64 {
        var ly = Layer { hc_attn_norm: layer_tensor(m, il, "hc_attn_norm"), .. };
        ly.hc_attn_up = layer_tensor(m, il, "hc_attn_up");
        if layer_tensor(m, il, "hc_attn_down_inject", false).p != 0 { abort("qwen4exp with merged hc down|inject: not ported yet"); }
        ly.hc_attn_down = layer_tensor(m, il, "hc_attn_down");
        ly.hc_attn_inject = layer_tensor(m, il, "hc_attn_inject");
        ly.hc_ffn_norm = layer_tensor(m, il, "hc_ffn_norm");
        ly.hc_ffn_up = layer_tensor(m, il, "hc_ffn_up");
        ly.hc_ffn_down = layer_tensor(m, il, "hc_ffn_down");
        ly.hc_ffn_inject = layer_tensor(m, il, "hc_ffn_inject");
        if !hp.is_recr[il] {
            load_qkv(m, il, ly);
            ly.wo = layer_tensor(m, il, "attn_output");
            ly.attn_q_norm = layer_tensor(m, il, "attn_q_norm");
            ly.attn_k_norm = layer_tensor(m, il, "attn_k_norm");
            ly.indexer_attn_q_b = layer_tensor(m, il, "indexer.q_proj");
            ly.indexer_attn_k = layer_tensor(m, il, "indexer.k_proj");
            ly.indexer_q_norm = layer_tensor(m, il, "indexer.q_norm");
            ly.indexer_k_norm = layer_tensor(m, il, "indexer.k_norm");
        } else {
            if layer_tensor(m, il, "attn_qkv_gate", false).p != 0 || layer_tensor(m, il, "ssm_ba", false).p != 0 {
                abort("qwen4exp with merged linear attention weights: not ported yet");
            }
            ly.wqkv = layer_tensor(m, il, "attn_qkv");
            ly.attn_gate = layer_tensor(m, il, "attn_gate");
            ly.ssm_conv1d = layer_tensor(m, il, "ssm_conv1d");
            ly.ssm_dt = layer_tensor(m, il, "ssm_dt", true, "bias");
            ly.ssm_a = tensor(m, str("blk.", il, ".ssm_a"));
            ly.ssm_beta = layer_tensor(m, il, "ssm_beta");
            ly.ssm_alpha = layer_tensor(m, il, "ssm_alpha");
            ly.ssm_norm = layer_tensor(m, il, "ssm_norm");
            ly.ssm_out = layer_tensor(m, il, "ssm_out");
        }
        if hp.is_ple[il] {
            ly.ple_key = layer_tensor(m, il, "ple_key");
            ly.ple_value = layer_tensor(m, il, "ple_value");
            ly.ple_norm_key = layer_tensor(m, il, "ple_norm_key");
            ly.ple_norm_query = layer_tensor(m, il, "ple_norm_query");
            ly.ple_norm_conv = layer_tensor(m, il, "ple_norm_conv");
            ly.ple_conv1d = layer_tensor(m, il, "ple_conv1d");
        }
        ly.ffn_gate_inp = layer_tensor(m, il, "ffn_gate_inp");
        ly.ffn_down_exps = layer_tensor(m, il, "ffn_down_exps");
        ly.ffn_gate_up_exps = layer_tensor(m, il, "ffn_gate_up_exps", false);
        if ly.ffn_gate_up_exps.p == 0 {
            ly.ffn_gate_exps = layer_tensor(m, il, "ffn_gate_exps");
            ly.ffn_up_exps = layer_tensor(m, il, "ffn_up_exps");
        }
        ly.ffn_gate_inp_shexp = layer_tensor(m, il, "ffn_gate_inp_shexp");
        ly.ffn_gate_shexp = layer_tensor(m, il, "ffn_gate_shexp");
        ly.ffn_up_shexp = layer_tensor(m, il, "ffn_up_shexp");
        ly.ffn_down_shexp = layer_tensor(m, il, "ffn_down_shexp");
        m.layers.push(ly);
    }
}

// models/glm5-next.cpp
fn load_tensors_glm5_next(m: Model&) {
    let hp .= m.hp;
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight");
    for il in hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        ly.hc_attn_fn = layer_tensor(m, il, "hc_attn_fn");
        ly.hc_attn_base = layer_tensor(m, il, "hc_attn_base");
        ly.hc_attn_scale = layer_tensor(m, il, "hc_attn_scale");
        ly.hc_ffn_fn = layer_tensor(m, il, "hc_ffn_fn");
        ly.hc_ffn_base = layer_tensor(m, il, "hc_ffn_base");
        ly.hc_ffn_scale = layer_tensor(m, il, "hc_ffn_scale");
        if hp.is_recr[il] {
            ly.ssm_q_conv = layer_tensor(m, il, "ssm_conv1d_q");
            ly.ssm_k_conv = layer_tensor(m, il, "ssm_conv1d_k");
            ly.ssm_v_conv = layer_tensor(m, il, "ssm_conv1d_v");
            load_qkv(m, il, ly);
            if ly.wqkv.p != 0 { abort("glm5-next with a fused attn_qkv: not ported yet"); }
            ly.ssm_f_a = layer_tensor(m, il, "ssm_f_a");
            ly.ssm_f_b = layer_tensor(m, il, "ssm_f_b");
            ly.ssm_beta = layer_tensor(m, il, "ssm_beta");
            ly.ssm_a = tensor(m, str("blk.", il, ".ssm_a"));
            ly.ssm_dt = layer_tensor(m, il, "ssm_dt", true, "bias");
            ly.ssm_g_a = layer_tensor(m, il, "ssm_g_a");
            ly.ssm_g_b = layer_tensor(m, il, "ssm_g_b");
            ly.ssm_norm = layer_tensor(m, il, "ssm_norm");
            ly.wo = layer_tensor(m, il, "attn_output");
        } else {
            ly.attn_q_a_norm = layer_tensor(m, il, "attn_q_a_norm");
            ly.attn_kv_a_norm = layer_tensor(m, il, "attn_kv_a_norm");
            ly.wq_a = layer_tensor(m, il, "attn_q_a");
            ly.wq_b = layer_tensor(m, il, "attn_q_b");
            ly.wkv_a_mqa = layer_tensor(m, il, "attn_kv_a_mqa");
            ly.wk_b = layer_tensor(m, il, "attn_k_b");
            ly.wv_b = layer_tensor(m, il, "attn_v_b");
            ly.wo = layer_tensor(m, il, "attn_output");
            let full = hp.indexer_full[il];
            ly.indexer_k_norm = layer_tensor(m, il, "indexer.k_norm", full);
            ly.indexer_k_norm_b = layer_tensor(m, il, "indexer.k_norm", full, "bias");
            ly.indexer_proj = layer_tensor(m, il, "indexer.proj", full);
            ly.indexer_attn_k = layer_tensor(m, il, "indexer.attn_k", full);
            ly.indexer_attn_q_b = layer_tensor(m, il, "indexer.attn_q_b", full);
            ly.indexer_kpool_gate = layer_tensor(m, il, "indexer_compressor_gate", full);
            ly.indexer_kpool_ape = layer_tensor(m, il, "indexer_compressor_ape", full);
        }
        if il < hp.n_layer_dense_lead {
            ly.ffn_gate = layer_tensor(m, il, "ffn_gate");
            ly.ffn_down = layer_tensor(m, il, "ffn_down");
            ly.ffn_up = layer_tensor(m, il, "ffn_up");
        } else {
            ly.ffn_gate_inp = layer_tensor(m, il, "ffn_gate_inp");
            ly.ffn_exp_probs_b = layer_tensor(m, il, "exp_probs_b", true, "bias");
            ly.ffn_gate_exps = layer_tensor(m, il, "ffn_gate_exps");
            ly.ffn_down_exps = layer_tensor(m, il, "ffn_down_exps");
            ly.ffn_up_exps = layer_tensor(m, il, "ffn_up_exps");
            ly.ffn_gate_shexp = layer_tensor(m, il, "ffn_gate_shexp");
            ly.ffn_down_shexp = layer_tensor(m, il, "ffn_down_shexp");
            ly.ffn_up_shexp = layer_tensor(m, il, "ffn_up_shexp");
        }
        m.layers.push(ly);
    }
}

// models/minimax-m3.cpp
fn load_tensors_minimax_m3(m: Model&) {
    let hp .= m.hp;
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight");
    for il in hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        load_qkv(m, il, ly);
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.attn_q_norm = layer_tensor(m, il, "attn_q_norm");
        ly.attn_k_norm = layer_tensor(m, il, "attn_k_norm");
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        if il < hp.n_layer_dense_lead {
            ly.ffn_gate = layer_tensor(m, il, "ffn_gate");
            ly.ffn_down = layer_tensor(m, il, "ffn_down");
            ly.ffn_up = layer_tensor(m, il, "ffn_up");
        } else {
            ly.ffn_gate_inp = layer_tensor(m, il, "ffn_gate_inp");
            ly.ffn_exp_probs_b = layer_tensor(m, il, "exp_probs_b", true, "bias");
            ly.ffn_gate_exps = layer_tensor(m, il, "ffn_gate_exps");
            ly.ffn_down_exps = layer_tensor(m, il, "ffn_down_exps");
            ly.ffn_up_exps = layer_tensor(m, il, "ffn_up_exps");
            ly.ffn_gate_shexp = layer_tensor(m, il, "ffn_gate_shexp");
            ly.ffn_down_shexp = layer_tensor(m, il, "ffn_down_shexp");
            ly.ffn_up_shexp = layer_tensor(m, il, "ffn_up_shexp");
        }
        if hp.indexer_full[il] {
            ly.indexer_attn_q_b = layer_tensor(m, il, "indexer.q_proj");
            ly.indexer_attn_k = layer_tensor(m, il, "indexer.k_proj");
            ly.indexer_q_norm = layer_tensor(m, il, "indexer.q_norm");
            ly.indexer_k_norm = layer_tensor(m, il, "indexer.k_norm");
        }
        m.layers.push(ly);
    }
}

// models/inkling2.cpp: attention with a relative bias and convolved K and V,
// residual queries over the blocks' inputs, routed experts with SiTU
fn load_tensors_inkling2(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.tok_norm = tensor(m, "token_embd_norm.weight");
    m.output = tensor(m, "output.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output_res_query = tensor(m, "output_res_query.weight");
    for il in m.hp.n_layer as i64 {
        var ly = Layer { wq: layer_tensor(m, il, "attn_q"), .. };
        ly.wk = layer_tensor(m, il, "attn_k");
        ly.wv = layer_tensor(m, il, "attn_v");
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.attn_gate = layer_tensor(m, il, "attn_gate");
        ly.attn_q_clip = layer_tensor(m, il, "attn_q_clip");
        ly.attn_sink_proj = layer_tensor(m, il, "attn_sink_proj");
        ly.attn_rel = layer_tensor(m, il, "attn_rel");
        ly.attn_rel_bias = layer_tensor(m, il, "attn_rel_bias");
        ly.attn_rel_clip = layer_tensor(m, il, "attn_rel_clip");
        ly.attn_k_conv = layer_tensor(m, il, "attn_k_conv");
        ly.attn_v_conv = layer_tensor(m, il, "attn_v_conv");
        ly.attn_post_conv = layer_tensor(m, il, "attn_post_conv");
        ly.ffn_post_conv = layer_tensor(m, il, "ffn_post_conv");
        if m.hp.is_swa[il] {
            ly.attn_norm = layer_tensor(m, il, "attn_norm");
        } else {
            ly.attn_q_inp_norm = layer_tensor(m, il, "attn_q_inp_norm");
            ly.attn_k_inp_norm = layer_tensor(m, il, "attn_k_inp_norm");
            ly.attn_v_inp_norm = layer_tensor(m, il, "attn_v_inp_norm");
            ly.attn_k_conv_proj = layer_tensor(m, il, "attn_k_conv_proj");
            ly.attn_v_conv_proj = layer_tensor(m, il, "attn_v_conv_proj");
        }
        if il > 0 { ly.attn_res_query = layer_tensor(m, il, "attn_res_query"); }
        ly.ffn_res_query = layer_tensor(m, il, "ffn_res_query");
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        ly.ffn_gate_inp = layer_tensor(m, il, "ffn_gate_inp");
        ly.ffn_exp_probs_b = layer_tensor(m, il, "exp_probs_b", false, "bias");
        ly.ffn_gate_up_exps = layer_tensor(m, il, "ffn_gate_up_exps");
        ly.ffn_down_exps = layer_tensor(m, il, "ffn_down_exps");
        m.layers.push(ly);
    }
}

// models/xing4-0.cpp: MLA attention and experts, manifold-constrained
// hyper-connections around every sublayer
fn load_tensors_xing4_0(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight", false);
    if m.output.p == 0 { m.output = m.tok_embd; }
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        ly.attn_q_a_norm = layer_tensor(m, il, "attn_q_a_norm");
        ly.attn_kv_a_norm = layer_tensor(m, il, "attn_kv_a_norm");
        ly.wq_a = layer_tensor(m, il, "attn_q_a");
        ly.wq_b = layer_tensor(m, il, "attn_q_b");
        ly.wkv_a_mqa = layer_tensor(m, il, "attn_kv_a_mqa");
        ly.wk_b = layer_tensor(m, il, "attn_k_b");
        ly.wv_b = layer_tensor(m, il, "attn_v_b");
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.hc_attn_fn = layer_tensor(m, il, "hc_attn_fn");
        ly.hc_attn_base = layer_tensor(m, il, "hc_attn_base");
        ly.hc_attn_scale = layer_tensor(m, il, "hc_attn_scale");
        ly.hc_ffn_fn = layer_tensor(m, il, "hc_ffn_fn");
        ly.hc_ffn_base = layer_tensor(m, il, "hc_ffn_base");
        ly.hc_ffn_scale = layer_tensor(m, il, "hc_ffn_scale");
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        if il < m.hp.n_layer_dense_lead {
            ly.ffn_gate = layer_tensor(m, il, "ffn_gate");
            ly.ffn_down = layer_tensor(m, il, "ffn_down");
            ly.ffn_up = layer_tensor(m, il, "ffn_up");
        } else {
            ly.ffn_gate_inp = layer_tensor(m, il, "ffn_gate_inp");
            ly.ffn_exp_probs_b = layer_tensor(m, il, "exp_probs_b", false, "bias");
            if m.hp.n_expert == 0 { abort("n_expert must be > 0"); }
            if m.hp.n_expert_used == 0 { abort("n_expert_used must be > 0"); }
            ly.ffn_down_exps = layer_tensor(m, il, "ffn_down_exps");
            ly.ffn_gate_up_exps = layer_tensor(m, il, "ffn_gate_up_exps", false);
            if ly.ffn_gate_up_exps.p == 0 {
                ly.ffn_gate_exps = layer_tensor(m, il, "ffn_gate_exps");
                ly.ffn_up_exps = layer_tensor(m, il, "ffn_up_exps");
            }
            ly.ffn_gate_shexp = layer_tensor(m, il, "ffn_gate_shexp");
            ly.ffn_down_shexp = layer_tensor(m, il, "ffn_down_shexp");
            ly.ffn_up_shexp = layer_tensor(m, il, "ffn_up_shexp");
        }
        m.layers.push(ly);
    }
}

// models/hy-v4.cpp: MLA attention with a sink per head and an output gate,
// DSA's indexer in some layers; hyper-connections around every sublayer
fn load_tensors_hy_v4(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight");
    m.hc_head_fn = tensor(m, "output_hc_fn.weight");
    m.hc_head_base = tensor(m, "output_hc_base.weight");
    m.hc_head_scale = tensor(m, "output_hc_scale.weight");
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        ly.attn_sinks = layer_tensor(m, il, "attn_sinks");
        ly.wq_a = layer_tensor(m, il, "attn_q_a");
        ly.attn_q_a_norm = layer_tensor(m, il, "attn_q_a_norm");
        ly.wq_b = layer_tensor(m, il, "attn_q_b");
        ly.wkv_a_mqa = layer_tensor(m, il, "attn_kv_a_mqa");
        ly.attn_kv_a_norm = layer_tensor(m, il, "attn_kv_a_norm");
        ly.wk_b = layer_tensor(m, il, "attn_k_b");
        ly.wv_b = layer_tensor(m, il, "attn_v_b");
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.attn_gate = layer_tensor(m, il, "attn_gate");
        if m.hp.indexer_top_k > 0 && m.hp.indexer_full[il] {
            ly.indexer_attn_q_b = layer_tensor(m, il, "indexer.attn_q_b");
            ly.indexer_attn_k = layer_tensor(m, il, "indexer.attn_k");
            ly.indexer_k_norm = layer_tensor(m, il, "indexer.k_norm");
            ly.indexer_k_norm_b = layer_tensor(m, il, "indexer.k_norm", true, "bias");
            ly.indexer_proj = layer_tensor(m, il, "indexer.proj");
        }
        ly.hc_attn_fn = layer_tensor(m, il, "hc_attn_fn");
        ly.hc_attn_base = layer_tensor(m, il, "hc_attn_base");
        ly.hc_attn_scale = layer_tensor(m, il, "hc_attn_scale");
        ly.hc_ffn_fn = layer_tensor(m, il, "hc_ffn_fn");
        ly.hc_ffn_base = layer_tensor(m, il, "hc_ffn_base");
        ly.hc_ffn_scale = layer_tensor(m, il, "hc_ffn_scale");
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        if il < m.hp.n_layer_dense_lead {
            ly.ffn_gate = layer_tensor(m, il, "ffn_gate");
            ly.ffn_down = layer_tensor(m, il, "ffn_down");
            ly.ffn_up = layer_tensor(m, il, "ffn_up");
        } else {
            ly.ffn_gate_inp = layer_tensor(m, il, "ffn_gate_inp");
            ly.ffn_exp_probs_b = layer_tensor(m, il, "exp_probs_b", false, "bias");
            if m.hp.n_expert == 0 { abort("n_expert must be > 0"); }
            if m.hp.n_expert_used == 0 { abort("n_expert_used must be > 0"); }
            ly.ffn_gate_exps = layer_tensor(m, il, "ffn_gate_exps");
            ly.ffn_up_exps = layer_tensor(m, il, "ffn_up_exps");
            ly.ffn_down_exps = layer_tensor(m, il, "ffn_down_exps");
            ly.ffn_gate_shexp = layer_tensor(m, il, "ffn_gate_shexp");
            ly.ffn_down_shexp = layer_tensor(m, il, "ffn_down_shexp");
            ly.ffn_up_shexp = layer_tensor(m, il, "ffn_up_shexp");
        }
        m.layers.push(ly);
    }
}

// models/dots3note.cpp: MLA attention (the sliding-window layers' sizes of
// their own) with K's roped part normed and a gate per head; DSA's indexer in
// the full layers; experts with a selection bias and a shared expert
fn load_tensors_dots3note(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight", false);
    if m.output.p == 0 { m.output = m.tok_embd; }
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        ly.attn_q_a_norm = layer_tensor(m, il, "attn_q_a_norm");
        ly.attn_kv_a_norm = layer_tensor(m, il, "attn_kv_a_norm");
        ly.attn_k_norm = layer_tensor(m, il, "attn_k_norm");
        ly.wq_a = layer_tensor(m, il, "attn_q_a");
        ly.wq_b = layer_tensor(m, il, "attn_q_b");
        ly.wkv_a_mqa = layer_tensor(m, il, "attn_kv_a_mqa");
        ly.wk_b = layer_tensor(m, il, "attn_k_b");
        ly.wv_b = layer_tensor(m, il, "attn_v_b");
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.attn_gate = layer_tensor(m, il, "attn_gate");
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        if m.hp.indexer_full[il] {
            ly.indexer_k_norm = layer_tensor(m, il, "indexer.k_norm");
            ly.indexer_k_norm_b = layer_tensor(m, il, "indexer.k_norm", true, "bias");
            ly.indexer_proj = layer_tensor(m, il, "indexer.proj");
            ly.indexer_attn_k = layer_tensor(m, il, "indexer.attn_k");
            ly.indexer_attn_q_b = layer_tensor(m, il, "indexer.attn_q_b");
        }
        if il < m.hp.n_layer_dense_lead {
            ly.ffn_gate = layer_tensor(m, il, "ffn_gate");
            ly.ffn_down = layer_tensor(m, il, "ffn_down");
            ly.ffn_up = layer_tensor(m, il, "ffn_up");
        } else {
            if m.hp.n_expert == 0 || m.hp.n_expert_used == 0 { abort("n_expert and n_expert_used must be > 0"); }
            ly.ffn_gate_inp = layer_tensor(m, il, "ffn_gate_inp");
            ly.ffn_exp_probs_b = layer_tensor(m, il, "exp_probs_b", true, "bias");
            ly.ffn_gate_exps = layer_tensor(m, il, "ffn_gate_exps");
            ly.ffn_down_exps = layer_tensor(m, il, "ffn_down_exps");
            ly.ffn_up_exps = layer_tensor(m, il, "ffn_up_exps");
            ly.ffn_gate_shexp = layer_tensor(m, il, "ffn_gate_shexp");
            ly.ffn_down_shexp = layer_tensor(m, il, "ffn_down_shexp");
            ly.ffn_up_shexp = layer_tensor(m, il, "ffn_up_shexp");
        }
        m.layers.push(ly);
    }
}

// models/mistral-large4.cpp: MLA attention without low-rank Q, rope on a
// pattern of layers, some reading another's cache, scalable softmaxes; an
// indexer in some layers, the others reusing the last one's top k
fn load_tensors_mistral_large4(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight");
    let rope_freqs = tensor(m, "rope_freqs.weight");    // one, shared by every layer
    if m.hp.n_expert > 0 && m.hp.n_expert_used == 0 { abort("n_expert_used must be > 0"); }
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        ly.rope_freqs = rope_freqs;
        ly.wq = layer_tensor(m, il, "attn_q");
        if m.hp.kv_source[il] == il {
            ly.wkv_a_mqa = layer_tensor(m, il, "attn_kv_a_mqa");
            ly.attn_kv_a_norm = layer_tensor(m, il, "attn_kv_a_norm");
        }
        ly.wk_b = layer_tensor(m, il, "attn_k_b");
        ly.wv_b = layer_tensor(m, il, "attn_v_b");
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.attn_ssmax_s = layer_tensor(m, il, "attn_ssmax");
        ly.attn_ssmax_b = layer_tensor(m, il, "attn_ssmax", true, "bias");
        if m.hp.indexer_full[il] {
            ly.indexer_q_norm = layer_tensor(m, il, "indexer.q_norm");
            ly.indexer_q_norm_b = layer_tensor(m, il, "indexer.q_norm", true, "bias");
            ly.indexer_attn_q_b = layer_tensor(m, il, "indexer.attn_q_b");
            ly.indexer_attn_k = layer_tensor(m, il, "indexer.attn_k");
            ly.indexer_k_norm = layer_tensor(m, il, "indexer.k_norm");
            ly.indexer_k_norm_b = layer_tensor(m, il, "indexer.k_norm", true, "bias");
            ly.indexer_proj = layer_tensor(m, il, "indexer.proj");
            ly.indexer_ssmax_s = layer_tensor(m, il, "indexer.ssmax");
            ly.indexer_ssmax_b = layer_tensor(m, il, "indexer.ssmax", true, "bias");
        }
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        if il < m.hp.n_layer_dense_lead {
            ly.ffn_gate = layer_tensor(m, il, "ffn_gate");
            ly.ffn_down = layer_tensor(m, il, "ffn_down");
            ly.ffn_up = layer_tensor(m, il, "ffn_up");
        } else {
            if m.hp.n_expert == 0 { abort("n_expert must be > 0"); }
            if m.hp.n_expert_used == 0 { abort("n_expert_used must be > 0"); }
            ly.ffn_gate_inp = layer_tensor(m, il, "ffn_gate_inp");
            ly.ffn_gate_exps = layer_tensor(m, il, "ffn_gate_exps");
            ly.ffn_down_exps = layer_tensor(m, il, "ffn_down_exps");
            ly.ffn_up_exps = layer_tensor(m, il, "ffn_up_exps");
            ly.ffn_gate_shexp = layer_tensor(m, il, "ffn_gate_shexp");
            ly.ffn_down_shexp = layer_tensor(m, il, "ffn_down_shexp");
            ly.ffn_up_shexp = layer_tensor(m, il, "ffn_up_shexp");
        }
        m.layers.push(ly);
    }
}

// models/deepseek32.cpp: deepseek2's layers with a lightning indexer each;
// glm-dsa.cpp: in the layers that have one
fn load_tensors_deepseek32(m: Model&) {
    load_tensors_deepseek2(m);
    for il in m.hp.n_layer as i64 {
        if !m.hp.indexer_full[il] { continue; }
        let ly .= m.layers[il];
        ly.indexer_k_norm = layer_tensor(m, il, "indexer.k_norm");
        ly.indexer_k_norm_b = layer_tensor(m, il, "indexer.k_norm", true, "bias");
        ly.indexer_proj = layer_tensor(m, il, "indexer.proj");
        ly.indexer_attn_k = layer_tensor(m, il, "indexer.attn_k");
        ly.indexer_attn_q_b = layer_tensor(m, il, "indexer.attn_q_b");
    }
}

// models/minimax-01.cpp: attention layers, and lightning attention ones with
// Q, K and V in one product, a norm and an output gate; experts alone
fn load_tensors_minimax_01(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight", false);
    if m.output.p == 0 { m.output = m.tok_embd; }
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        if !m.hp.is_recr[il] {
            load_qkv(m, il, ly);
        } else {
            ly.attn_norm_2 = layer_tensor(m, il, "attn_norm_2");
            ly.wqkv = layer_tensor(m, il, "attn_qkv");
            ly.attn_gate = layer_tensor(m, il, "attn_gate");
        }
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        ly.ffn_gate_inp = layer_tensor(m, il, "ffn_gate_inp");
        ly.ffn_gate_exps = layer_tensor(m, il, "ffn_gate_exps", false);
        ly.ffn_down_exps = layer_tensor(m, il, "ffn_down_exps");
        ly.ffn_up_exps = layer_tensor(m, il, "ffn_up_exps");
        m.layers.push(ly);
    }
}

// models/kimi-k3.cpp: kimi-linear's layers with an optional output gate on
// the attention, SiTU feed-forwards, routed experts in a latent space, the
// residuals mixed over banked layer inputs
fn load_tensors_kimi_k3(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight");
    let res = m.hp.attn_res_block_size > 0;
    if res { m.output_res_score = tensor(m, "output_res_score.weight"); }
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        if res {
            ly.attn_res_score = layer_tensor(m, il, "attn_res_score");
            ly.ffn_res_score = layer_tensor(m, il, "ffn_res_score");
        }
        if m.hp.is_recr[il] {
            ly.ssm_q_conv = layer_tensor(m, il, "ssm_conv1d_q");
            ly.ssm_k_conv = layer_tensor(m, il, "ssm_conv1d_k");
            ly.ssm_v_conv = layer_tensor(m, il, "ssm_conv1d_v");
            load_qkv(m, il, ly);
            if ly.wqkv.p != 0 { abort("kimi-k3 with a fused attn_qkv: not ported yet"); }
            ly.ssm_f_a = layer_tensor(m, il, "ssm_f_a");
            ly.ssm_f_b = layer_tensor(m, il, "ssm_f_b");
            ly.ssm_beta = layer_tensor(m, il, "ssm_beta");
            ly.ssm_a = tensor(m, str("blk.", il, ".ssm_a"));
            ly.ssm_dt = layer_tensor(m, il, "ssm_dt", true, "bias");
            ly.ssm_g_a = layer_tensor(m, il, "ssm_g");       // one projection
            ly.ssm_norm = layer_tensor(m, il, "ssm_norm");
            ly.wo = layer_tensor(m, il, "attn_output");
        } else {
            ly.attn_q_a_norm = layer_tensor(m, il, "attn_q_a_norm", false);
            ly.attn_kv_a_norm = layer_tensor(m, il, "attn_kv_a_norm");
            if ly.attn_q_a_norm.p != 0 {
                ly.wq_a = layer_tensor(m, il, "attn_q_a");
                ly.wq_b = layer_tensor(m, il, "attn_q_b");
            } else {
                ly.wq = layer_tensor(m, il, "attn_q");
            }
            ly.wkv_a_mqa = layer_tensor(m, il, "attn_kv_a_mqa");
            if layer_tensor(m, il, "attn_kv_b", false).p != 0 { abort("kimi-k3 without the MLA cache (attn_kv_b): not ported yet"); }
            ly.wk_b = layer_tensor(m, il, "attn_k_b");
            ly.wv_b = layer_tensor(m, il, "attn_v_b");
            ly.attn_gate = layer_tensor(m, il, "attn_gate", false);
            ly.wo = layer_tensor(m, il, "attn_output");
            if m.hp.arch == Arch.KimiK31 && m.hp.indexer_top_k > 0 && m.hp.indexer_full[il] {
                ly.indexer_attn_q_b = layer_tensor(m, il, "indexer.attn_q_b");
                ly.indexer_attn_k = layer_tensor(m, il, "indexer.attn_k");
                ly.indexer_k_norm = layer_tensor(m, il, "indexer.k_norm");
                ly.indexer_k_norm_b = layer_tensor(m, il, "indexer.k_norm", true, "bias");
                ly.indexer_proj = layer_tensor(m, il, "indexer.proj");
            }
        }
        if il < m.hp.n_layer_dense_lead {
            ly.ffn_gate = layer_tensor(m, il, "ffn_gate");
            ly.ffn_down = layer_tensor(m, il, "ffn_down");
            ly.ffn_up = layer_tensor(m, il, "ffn_up");
        } else {
            ly.ffn_gate_inp = layer_tensor(m, il, "ffn_gate_inp");
            ly.ffn_exp_probs_b = layer_tensor(m, il, "exp_probs_b", true, "bias");
            ly.ffn_gate_exps = layer_tensor(m, il, "ffn_gate_exps");
            ly.ffn_down_exps = layer_tensor(m, il, "ffn_down_exps");
            ly.ffn_up_exps = layer_tensor(m, il, "ffn_up_exps");
            if m.hp.n_expert_latent > 0 {
                ly.ffn_routed_down = layer_tensor(m, il, "ffn_routed_down");
                ly.ffn_routed_up = layer_tensor(m, il, "ffn_routed_up");
                ly.ffn_routed_norm = layer_tensor(m, il, "ffn_routed_norm", false);
            }
            ly.ffn_gate_shexp = layer_tensor(m, il, "ffn_gate_shexp", false);
            ly.ffn_down_shexp = layer_tensor(m, il, "ffn_down_shexp", false);
            ly.ffn_up_shexp = layer_tensor(m, il, "ffn_up_shexp", false);
        }
        m.layers.push(ly);
    }
}

// models/kimi-linear.cpp: MLA attention layers without rope, kimi delta
// attention where a layer has no KV heads; experts with a selection bias and a
// shared expert after the leading dense layers
fn load_tensors_kimi_linear(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight");
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        if m.hp.is_recr[il] {
            ly.ssm_q_conv = layer_tensor(m, il, "ssm_conv1d_q");
            ly.ssm_k_conv = layer_tensor(m, il, "ssm_conv1d_k");
            ly.ssm_v_conv = layer_tensor(m, il, "ssm_conv1d_v");
            load_qkv(m, il, ly);
            ly.ssm_f_a = layer_tensor(m, il, "ssm_f_a");
            ly.ssm_f_b = layer_tensor(m, il, "ssm_f_b");
            ly.ssm_beta = layer_tensor(m, il, "ssm_beta");
            ly.ssm_a = tensor(m, str("blk.", il, ".ssm_a"));
            ly.ssm_dt = layer_tensor(m, il, "ssm_dt", true, "bias");
            ly.ssm_g_a = layer_tensor(m, il, "ssm_g_a");
            ly.ssm_g_b = layer_tensor(m, il, "ssm_g_b");
            ly.ssm_norm = layer_tensor(m, il, "ssm_norm");
            ly.wo = layer_tensor(m, il, "attn_output");
        } else {
            ly.attn_q_a_norm = layer_tensor(m, il, "attn_q_a_norm", false);
            ly.attn_kv_a_norm = layer_tensor(m, il, "attn_kv_a_norm");
            if ly.attn_q_a_norm.p != 0 {
                ly.wq_a = layer_tensor(m, il, "attn_q_a");
                ly.wq_b = layer_tensor(m, il, "attn_q_b");
            } else {
                ly.wq = layer_tensor(m, il, "attn_q");
            }
            ly.wkv_a_mqa = layer_tensor(m, il, "attn_kv_a_mqa");
            if layer_tensor(m, il, "attn_kv_b", false).p != 0 { abort("kimi-linear without the MLA cache (attn_kv_b): not ported yet"); }
            ly.wk_b = layer_tensor(m, il, "attn_k_b");
            ly.wv_b = layer_tensor(m, il, "attn_v_b");
            ly.wo = layer_tensor(m, il, "attn_output");
        }
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        if il < m.hp.n_layer_dense_lead {
            ly.ffn_gate = layer_tensor(m, il, "ffn_gate");
            ly.ffn_down = layer_tensor(m, il, "ffn_down");
            ly.ffn_up = layer_tensor(m, il, "ffn_up");
        } else {
            ly.ffn_gate_inp = layer_tensor(m, il, "ffn_gate_inp");
            ly.ffn_gate_exps = layer_tensor(m, il, "ffn_gate_exps");
            ly.ffn_down_exps = layer_tensor(m, il, "ffn_down_exps");
            ly.ffn_up_exps = layer_tensor(m, il, "ffn_up_exps");
            ly.ffn_gate_shexp = layer_tensor(m, il, "ffn_gate_shexp", false);
            ly.ffn_down_shexp = layer_tensor(m, il, "ffn_down_shexp", false);
            ly.ffn_up_shexp = layer_tensor(m, il, "ffn_up_shexp", false);
            ly.ffn_exp_probs_b = layer_tensor(m, il, "exp_probs_b", true, "bias");
        }
        m.layers.push(ly);
    }
}

// models/bailingmoe3.cpp: MLA attention layers with a gate per head, kimi
// delta attention (KDA) where a layer has no KV heads; experts with a
// selection bias and a shared expert after the leading dense layers
fn load_tensors_bailingmoe3(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight", false);
    if m.output.p == 0 { m.output = m.tok_embd; }
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        if m.hp.is_recr[il] {
            ly.ssm_q_conv = layer_tensor(m, il, "ssm_conv1d_q");
            ly.ssm_k_conv = layer_tensor(m, il, "ssm_conv1d_k");
            ly.ssm_v_conv = layer_tensor(m, il, "ssm_conv1d_v");
            load_qkv(m, il, ly);
            ly.ssm_f_a = layer_tensor(m, il, "ssm_f_a");
            ly.ssm_beta = layer_tensor(m, il, "ssm_beta");
            ly.ssm_a = tensor(m, str("blk.", il, ".ssm_a"));
            ly.ssm_dt = layer_tensor(m, il, "ssm_dt", true, "bias");
            ly.ssm_g_a = layer_tensor(m, il, "ssm_g_a");
            ly.ssm_norm = layer_tensor(m, il, "ssm_norm");
            ly.wo = layer_tensor(m, il, "attn_output");
        } else {
            if m.hp.n_lora_q > 0 {
                ly.wq_a = layer_tensor(m, il, "attn_q_a");
                ly.attn_q_a_norm = layer_tensor(m, il, "attn_q_a_norm");
                ly.wq_b = layer_tensor(m, il, "attn_q_b");
            } else {
                ly.wq = layer_tensor(m, il, "attn_q");
            }
            ly.wkv_a_mqa = layer_tensor(m, il, "attn_kv_a_mqa");
            ly.attn_kv_a_norm = layer_tensor(m, il, "attn_kv_a_norm");
            ly.wk_b = layer_tensor(m, il, "attn_k_b");
            ly.wv_b = layer_tensor(m, il, "attn_v_b");
            ly.attn_gate = layer_tensor(m, il, "attn_gate");
            ly.wo = layer_tensor(m, il, "attn_output");
        }
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        if il < m.hp.n_layer_dense_lead {
            ly.ffn_gate = layer_tensor(m, il, "ffn_gate");
            ly.ffn_up = layer_tensor(m, il, "ffn_up");
            ly.ffn_down = layer_tensor(m, il, "ffn_down");
        } else {
            ly.ffn_gate_inp = layer_tensor(m, il, "ffn_gate_inp");
            ly.ffn_exp_probs_b = layer_tensor(m, il, "exp_probs_b", true, "bias");
            ly.ffn_gate_exps = layer_tensor(m, il, "ffn_gate_exps");
            ly.ffn_up_exps = layer_tensor(m, il, "ffn_up_exps");
            ly.ffn_down_exps = layer_tensor(m, il, "ffn_down_exps");
            ly.ffn_gate_shexp = layer_tensor(m, il, "ffn_gate_shexp");
            ly.ffn_up_shexp = layer_tensor(m, il, "ffn_up_shexp");
            ly.ffn_down_shexp = layer_tensor(m, il, "ffn_down_shexp");
        }
        m.layers.push(ly);
    }
}

// models/zonos3.cpp: gated delta nets and gated attention layers, experts in
// a latent space, the residuals routed over every earlier output
fn load_tensors_zonos3(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output_res_score = tensor(m, "output_res_score.weight");
    m.output = m.tok_embd;
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        ly.attn_res_score = layer_tensor(m, il, "attn_res_score");
        ly.ffn_res_score = layer_tensor(m, il, "ffn_res_score");
        if m.hp.is_recr[il] {
            ly.wqkv = layer_tensor(m, il, "attn_qkv");
            ly.attn_gate = layer_tensor(m, il, "attn_gate");     // z
            ly.ssm_conv1d = layer_tensor(m, il, "ssm_conv1d");
            ly.ssm_dt = layer_tensor(m, il, "ssm_dt", true, "bias");
            ly.ssm_a = tensor(m, str("blk.", il, ".ssm_a"));
            ly.ssm_alpha = layer_tensor(m, il, "ssm_alpha");
            ly.ssm_beta = layer_tensor(m, il, "ssm_beta");
            ly.ssm_norm = layer_tensor(m, il, "ssm_norm");
            ly.ssm_out = layer_tensor(m, il, "ssm_out");
        } else {
            load_qkv(m, il, ly);
            ly.wo = layer_tensor(m, il, "attn_output");
            ly.attn_q_norm = layer_tensor(m, il, "attn_q_norm");
            ly.attn_gate = layer_tensor(m, il, "attn_gate");     // a gate per head
        }
        if il < m.hp.n_layer_dense_lead {
            ly.ffn_gate = layer_tensor(m, il, "ffn_gate");
            ly.ffn_up = layer_tensor(m, il, "ffn_up");
            ly.ffn_down = layer_tensor(m, il, "ffn_down");
        } else {
            ly.ffn_gate_inp = layer_tensor(m, il, "ffn_gate_inp");
            ly.ffn_exp_probs_b = layer_tensor(m, il, "exp_probs_b", true, "bias");
            ly.ffn_latent_down = layer_tensor(m, il, "ffn_latent_down");
            ly.ffn_latent_up = layer_tensor(m, il, "ffn_latent_up");
            ly.ffn_gate_exps = layer_tensor(m, il, "ffn_gate_exps");
            ly.ffn_up_exps = layer_tensor(m, il, "ffn_up_exps");
            ly.ffn_down_exps = layer_tensor(m, il, "ffn_down_exps");
        }
        m.layers.push(ly);
    }
}

// models/zaya1.cpp: attention over Q and K convolved with the previous tokens'
// (a recurrent state beside the cache), experts chosen by a router MLP with
// a "skip" choice
fn load_tensors_zaya1(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.res_scale_in = tensor(m, "res_scale_in.weight");
    m.res_scale_in_b = tensor(m, "res_scale_in.bias");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight", false);
    if m.output.p == 0 { m.output = m.tok_embd; }
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        load_qkv(m, il, ly);
        ly.ssm_conv1d = layer_tensor(m, il, "ssm_conv1d");
        ly.ssm_conv1d_b = layer_tensor(m, il, "ssm_conv1d", true, "bias");
        ly.cca_conv_grp = layer_tensor(m, il, "cca_conv_grp");
        ly.cca_conv_grp_b = layer_tensor(m, il, "cca_conv_grp", true, "bias");
        ly.cca_temp = layer_tensor(m, il, "cca_temp");
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.attn_res_hs = layer_tensor(m, il, "attn_res_scale_hs");
        ly.attn_resid_scale = layer_tensor(m, il, "attn_resid_scale");
        ly.attn_resid_scale_b = layer_tensor(m, il, "attn_resid_scale", true, "bias");
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        ly.ffn_gate_inp = layer_tensor(m, il, "ffn_gate_inp");
        ly.ffn_gate_inp_b = layer_tensor(m, il, "ffn_gate_inp", true, "bias");
        ly.router_eda = layer_tensor(m, il, "ffn_router_eda", il != 0);
        ly.router_norm = layer_tensor(m, il, "ffn_router_norm");
        ly.router_fc1 = layer_tensor(m, il, "ffn_router_fc1");
        ly.router_fc1_b = layer_tensor(m, il, "ffn_router_fc1", true, "bias");
        ly.router_fc2 = layer_tensor(m, il, "ffn_router_fc2");
        ly.router_fc2_b = layer_tensor(m, il, "ffn_router_fc2", true, "bias");
        ly.router_out = layer_tensor(m, il, "ffn_router_out");
        ly.ffn_exp_probs_b = layer_tensor(m, il, "exp_probs_b", true, "bias");
        ly.ffn_gate_up_exps = layer_tensor(m, il, "ffn_gate_up_exps");
        ly.ffn_down_exps = layer_tensor(m, il, "ffn_down_exps");
        ly.ffn_res_hs = layer_tensor(m, il, "ffn_res_scale_hs");
        ly.ffn_resid_scale = layer_tensor(m, il, "ffn_resid_scale");
        ly.ffn_resid_scale_b = layer_tensor(m, il, "ffn_resid_scale", true, "bias");
        m.layers.push(ly);
    }
}

// models/mimo2.cpp: attention with an optional sink per head, a dense FFN
// where the layer has no router, otherwise experts with a selection bias
fn load_tensors_mimo2(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight");
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        load_qkv(m, il, ly);
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.attn_sinks = layer_tensor(m, il, "attn_sinks", false);
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        ly.ffn_gate = layer_tensor(m, il, "ffn_gate", false);
        ly.ffn_down = layer_tensor(m, il, "ffn_down", false);
        ly.ffn_up = layer_tensor(m, il, "ffn_up", false);
        ly.ffn_gate_inp = layer_tensor(m, il, "ffn_gate_inp", false);
        ly.ffn_gate_exps = layer_tensor(m, il, "ffn_gate_exps", false);
        ly.ffn_down_exps = layer_tensor(m, il, "ffn_down_exps", false);
        ly.ffn_up_exps = layer_tensor(m, il, "ffn_up_exps", false);
        ly.ffn_exp_probs_b = layer_tensor(m, il, "exp_probs_b", false, "bias");
        m.layers.push(ly);
    }
}

// models/mellum.cpp: qwen3's attention, experts alone
fn load_tensors_mellum(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight");
    if m.hp.n_expert == 0 { abort("n_expert must be > 0 for Mellum"); }
    if m.hp.n_expert_used == 0 { abort("n_expert_used must be > 0 for Mellum"); }
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        load_qkv(m, il, ly);
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.attn_k_norm = layer_tensor(m, il, "attn_k_norm");
        ly.attn_q_norm = layer_tensor(m, il, "attn_q_norm");
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        ly.ffn_gate_inp = layer_tensor(m, il, "ffn_gate_inp");
        ly.ffn_gate_exps = layer_tensor(m, il, "ffn_gate_exps");
        ly.ffn_down_exps = layer_tensor(m, il, "ffn_down_exps");
        ly.ffn_up_exps = layer_tensor(m, il, "ffn_up_exps");
        m.layers.push(ly);
    }
}

// models/laguna.cpp: qwen3's attention with a softplus gate per head or per
// element on its output, experts with a selection bias and a shared expert
// after the leading dense layers
fn load_tensors_laguna(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight", false);
    if m.output.p == 0 { m.output = m.tok_embd; }
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        load_qkv(m, il, ly);
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.attn_q_norm = layer_tensor(m, il, "attn_q_norm");
        ly.attn_k_norm = layer_tensor(m, il, "attn_k_norm");
        ly.attn_gate = layer_tensor(m, il, "attn_gate");
        let n_gate = ggml::ne(ly.attn_gate, 1);
        let n_head = m.hp.n_head[il] as i64;
        if n_gate != n_head && n_gate != m.hp.n_embd_head_k * n_head {
            abort(str("Laguna: unexpected attention gate width ", n_gate, " at layer ", il, " (expected ", n_head,
                      " per-head or ", m.hp.n_embd_head_k * n_head, " per-element)"));
        }
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        if il >= m.hp.n_layer_dense_lead {
            ly.ffn_gate_inp = layer_tensor(m, il, "ffn_gate_inp");
            ly.ffn_exp_probs_b = layer_tensor(m, il, "exp_probs_b", true, "bias");
            ly.ffn_gate_exps = layer_tensor(m, il, "ffn_gate_exps");
            ly.ffn_up_exps = layer_tensor(m, il, "ffn_up_exps");
            ly.ffn_down_exps = layer_tensor(m, il, "ffn_down_exps");
            ly.ffn_gate_shexp = layer_tensor(m, il, "ffn_gate_shexp");
            ly.ffn_up_shexp = layer_tensor(m, il, "ffn_up_shexp");
            ly.ffn_down_shexp = layer_tensor(m, il, "ffn_down_shexp");
        } else {
            ly.ffn_gate = layer_tensor(m, il, "ffn_gate");
            ly.ffn_up = layer_tensor(m, il, "ffn_up");
            ly.ffn_down = layer_tensor(m, il, "ffn_down");
        }
        m.layers.push(ly);
    }
}

// models/pockettts.cpp: LayerNorms with biases, a GELU FFN; no head of its
// own, the embeddings' table in its place
fn load_tensors_pockettts(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output_norm_b = tensor(m, "output_norm.bias");
    m.output = m.tok_embd;
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        ly.attn_norm_b = layer_tensor(m, il, "attn_norm", true, "bias");
        load_qkv(m, il, ly);
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        ly.ffn_norm_b = layer_tensor(m, il, "ffn_norm", true, "bias");
        ly.ffn_down = layer_tensor(m, il, "ffn_down");
        ly.ffn_up = layer_tensor(m, il, "ffn_up");
        m.layers.push(ly);
    }
}

// models/maion-coder.cpp: qwen3's attention with norms after it and the FFN;
// every n_moe_layer_step-th layer has experts in a latent space
fn load_tensors_maion_coder(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight");
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        load_qkv(m, il, ly);
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.attn_q_norm = layer_tensor(m, il, "attn_q_norm");
        ly.attn_k_norm = layer_tensor(m, il, "attn_k_norm");
        ly.attn_post_norm = layer_tensor(m, il, "post_attention_norm");
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        ly.ffn_post_norm = layer_tensor(m, il, "post_ffw_norm");
        if (il + 1) % m.hp.n_moe_layer_step == 0 {
            ly.ffn_gate_inp = layer_tensor(m, il, "ffn_gate_inp");
            ly.ffn_latent_down = layer_tensor(m, il, "ffn_latent_down");
            ly.ffn_gate_exps = layer_tensor(m, il, "ffn_gate_exps");
            ly.ffn_up_exps = layer_tensor(m, il, "ffn_up_exps");
            ly.ffn_down_exps = layer_tensor(m, il, "ffn_down_exps");
            ly.ffn_latent_up = layer_tensor(m, il, "ffn_latent_up");
        } else {
            ly.ffn_gate = layer_tensor(m, il, "ffn_gate");
            ly.ffn_up = layer_tensor(m, il, "ffn_up");
            ly.ffn_down = layer_tensor(m, il, "ffn_down");
        }
        m.layers.push(ly);
    }
}

// models/domyn-edge.cpp: K normed with a weight, Q without; norms after the
// attention and the FFN
fn load_tensors_domyn_edge(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight", false);
    if m.output.p == 0 { m.output = m.tok_embd; }
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        ly.attn_post_norm = layer_tensor(m, il, "post_attention_norm");
        load_qkv(m, il, ly);
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.attn_k_norm = layer_tensor(m, il, "attn_k_norm");
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        ly.ffn_post_norm = layer_tensor(m, il, "post_ffw_norm");
        ly.ffn_gate = layer_tensor(m, il, "ffn_gate");
        ly.ffn_up = layer_tensor(m, il, "ffn_up");
        ly.ffn_down = layer_tensor(m, il, "ffn_down");
        m.layers.push(ly);
    }
}

// models/hy-v3.cpp: qwen3's attention; a dense FFN where the layer has no
// router, otherwise experts (gate and up merged or apart) and a shared expert
fn load_tensors_hy_v3(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight", false);
    if m.output.p == 0 { m.output = m.tok_embd; }
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        load_qkv(m, il, ly);
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.attn_q_norm = layer_tensor(m, il, "attn_q_norm");
        ly.attn_k_norm = layer_tensor(m, il, "attn_k_norm");
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        ly.ffn_gate = layer_tensor(m, il, "ffn_gate", false);
        ly.ffn_down = layer_tensor(m, il, "ffn_down", false);
        ly.ffn_up = layer_tensor(m, il, "ffn_up", false);
        ly.ffn_gate_inp = layer_tensor(m, il, "ffn_gate_inp", false);
        ly.ffn_exp_probs_b = tensor(m, str("blk.", il, ".exp_probs_b"), false);
        ly.ffn_down_exps = layer_tensor(m, il, "ffn_down_exps", false);
        ly.ffn_gate_up_exps = layer_tensor(m, il, "ffn_gate_up_exps", false);
        if ly.ffn_gate_up_exps.p == 0 {
            ly.ffn_gate_exps = layer_tensor(m, il, "ffn_gate_exps", false);
            ly.ffn_up_exps = layer_tensor(m, il, "ffn_up_exps", false);
        }
        ly.ffn_gate_shexp = layer_tensor(m, il, "ffn_gate_shexp", false);
        ly.ffn_up_shexp = layer_tensor(m, il, "ffn_up_shexp", false);
        ly.ffn_down_shexp = layer_tensor(m, il, "ffn_down_shexp", false);
        m.layers.push(ly);
    }
}

// models/openai-moe.cpp: a sink per head, experts with biases
fn load_tensors_gpt_oss(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight");
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        ly.attn_post_norm = layer_tensor(m, il, "post_attention_norm");
        load_qkv(m, il, ly);
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.attn_sinks = layer_tensor(m, il, "attn_sinks");
        ly.ffn_gate_inp = layer_tensor(m, il, "ffn_gate_inp");
        ly.ffn_gate_exps = layer_tensor(m, il, "ffn_gate_exps");
        ly.ffn_down_exps = layer_tensor(m, il, "ffn_down_exps");
        ly.ffn_up_exps = layer_tensor(m, il, "ffn_up_exps");
        ly.bo = layer_tensor(m, il, "attn_output", true, "bias");
        ly.ffn_gate_inp_b = layer_tensor(m, il, "ffn_gate_inp", true, "bias");
        ly.ffn_gate_exps_b = layer_tensor(m, il, "ffn_gate_exps", true, "bias");
        ly.ffn_down_exps_b = layer_tensor(m, il, "ffn_down_exps", true, "bias");
        ly.ffn_up_exps_b = layer_tensor(m, il, "ffn_up_exps", true, "bias");
        m.layers.push(ly);
    }
}

// models/granite-swa.cpp: granite's layers with a sink per head, the
// experts' gate and up merged or apart, a shared expert with up and gate in
// one tensor
fn load_tensors_granite_swa(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight", false);
    if m.output.p == 0 { m.output = m.tok_embd; }
    let longrope = m.hp.rope_scaling_longrope;
    let rope_freqs = if longrope { ggml::NONE } else { tensor(m, "rope_freqs.weight", false) };   // one, shared by every layer
    let rope_long = if longrope { tensor(m, "rope_factors_long.weight", false) } else { ggml::NONE };
    let rope_short = if longrope { tensor(m, "rope_factors_short.weight", false) } else { ggml::NONE };
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        load_qkv(m, il, ly);
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.bo = layer_bias(m, il, "attn_output");
        ly.attn_sinks = layer_tensor(m, il, "attn_sinks");
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        ly.rope_freqs = rope_freqs;
        ly.rope_long = rope_long;
        ly.rope_short = rope_short;
        if m.hp.n_expert == 0 {
            ly.ffn_gate = layer_tensor(m, il, "ffn_gate");
            ly.ffn_down = layer_tensor(m, il, "ffn_down");
            ly.ffn_up = layer_tensor(m, il, "ffn_up");
            ly.ffn_gate_b = layer_bias(m, il, "ffn_gate");
            ly.ffn_down_b = layer_bias(m, il, "ffn_down");
            ly.ffn_up_b = layer_bias(m, il, "ffn_up");
        } else {
            ly.ffn_gate_inp = layer_tensor(m, il, "ffn_gate_inp");
            ly.ffn_down_exps = layer_tensor(m, il, "ffn_down_exps");
            ly.ffn_gate_up_exps = layer_tensor(m, il, "ffn_gate_up_exps", false);
            if ly.ffn_gate_up_exps.p == 0 {
                ly.ffn_gate_exps = layer_tensor(m, il, "ffn_gate_exps");
                ly.ffn_up_exps = layer_tensor(m, il, "ffn_up_exps");
            }
            if m.hp.n_ff_shexp > 0 {
                ly.ffn_up_shexp = layer_tensor(m, il, "ffn_up_shexp");
                ly.ffn_down_shexp = layer_tensor(m, il, "ffn_down_shexp");
            }
        }
        m.layers.push(ly);
    }
}

// models/ricursive.cpp: Q/K norms, an optional gate on the attention and
// mix of the embeddings into the values, norms after both halves
fn load_tensors_ricursive(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight", false);
    if m.output.p == 0 { m.output = m.tok_embd; }
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        ly.wq = layer_tensor(m, il, "attn_q");
        ly.wk = layer_tensor(m, il, "attn_k");
        ly.wv = layer_tensor(m, il, "attn_v");
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.attn_q_norm = layer_tensor(m, il, "attn_q_norm");
        ly.attn_k_norm = layer_tensor(m, il, "attn_k_norm");
        ly.attn_gate = layer_tensor(m, il, "attn_gate", false);
        ly.attn_vres_lambda = layer_tensor(m, il, "attn_vres_lambda", false);
        ly.attn_post_norm = layer_tensor(m, il, "post_attention_norm");
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        ly.ffn_gate = layer_tensor(m, il, "ffn_gate");
        ly.ffn_up = layer_tensor(m, il, "ffn_up");
        ly.ffn_down = layer_tensor(m, il, "ffn_down");
        ly.ffn_post_norm = layer_tensor(m, il, "post_ffw_norm");
        m.layers.push(ly);
    }
    for il in 1..m.hp.n_layer as i64 {
        if (m.layers[il].attn_gate.p == 0) != (m.layers[0].attn_gate.p == 0) {
            abort(str("ricursive: attn_gate must be present in all layers or in none (layers 0 and ", il, " differ)"));
        }
        if (m.layers[il].attn_vres_lambda.p == 0) != (m.layers[0].attn_vres_lambda.p == 0) {
            abort(str("ricursive: attn_vres_lambda must be present in all layers or in none (layers 0 and ", il, " differ)"));
        }
    }
}

// models/maple.cpp: qwen3's layers with experts in each
fn load_tensors_maple(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight");
    if m.hp.n_expert == 0 { abort("n_expert must be > 0 for Maple"); }
    if m.hp.n_expert_used == 0 { abort("n_expert_used must be > 0 for Maple"); }
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        load_qkv(m, il, ly);
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.attn_q_norm = layer_tensor(m, il, "attn_q_norm");
        ly.attn_k_norm = layer_tensor(m, il, "attn_k_norm");
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        ly.ffn_gate_inp = layer_tensor(m, il, "ffn_gate_inp");
        ly.ffn_gate_exps = layer_tensor(m, il, "ffn_gate_exps");
        ly.ffn_down_exps = layer_tensor(m, il, "ffn_down_exps");
        ly.ffn_up_exps = layer_tensor(m, il, "ffn_up_exps");
        m.layers.push(ly);
    }
}

// models/grovemoe.cpp: qwen3's layers, experts and chunk experts
fn load_tensors_grovemoe(m: Model&) {
    if m.hp.n_group_experts == 0 || m.hp.n_expert % m.hp.n_group_experts != 0 { abort("n_group_experts must be > 0 and divide n_expert for GROVEMOE"); }
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight", false);
    if m.output.p == 0 { m.output = m.tok_embd; }
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        load_qkv(m, il, ly);
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.attn_k_norm = layer_tensor(m, il, "attn_k_norm");
        ly.attn_q_norm = layer_tensor(m, il, "attn_q_norm");
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        ly.ffn_gate_inp = layer_tensor(m, il, "ffn_gate_inp");
        ly.ffn_gate_exps = layer_tensor(m, il, "ffn_gate_exps");
        ly.ffn_down_exps = layer_tensor(m, il, "ffn_down_exps");
        ly.ffn_up_exps = layer_tensor(m, il, "ffn_up_exps");
        ly.ffn_gate_chexps = layer_tensor(m, il, "ffn_gate_chexps");
        ly.ffn_down_chexps = layer_tensor(m, il, "ffn_down_chexps");
        ly.ffn_up_chexps = layer_tensor(m, il, "ffn_up_chexps");
        m.layers.push(ly);
    }
}

// models/bienenelfe1.cpp: norms after the attention and the feed-forward,
// experts with a selection bias and a shared expert in every layer
fn load_tensors_bienenelfe1(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight");
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        ly.attn_post_norm = layer_tensor(m, il, "post_attention_norm");
        load_qkv(m, il, ly);
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.attn_q_norm = layer_tensor(m, il, "attn_q_norm");
        ly.attn_k_norm = layer_tensor(m, il, "attn_k_norm");
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        ly.ffn_post_norm = layer_tensor(m, il, "post_ffw_norm");
        ly.ffn_gate_inp = layer_tensor(m, il, "ffn_gate_inp");
        ly.ffn_exp_probs_b = layer_tensor(m, il, "exp_probs_b", true, "bias");
        ly.ffn_gate_exps = layer_tensor(m, il, "ffn_gate_exps");
        ly.ffn_up_exps = layer_tensor(m, il, "ffn_up_exps");
        ly.ffn_down_exps = layer_tensor(m, il, "ffn_down_exps");
        ly.ffn_gate_shexp = layer_tensor(m, il, "ffn_gate_shexp");
        ly.ffn_up_shexp = layer_tensor(m, il, "ffn_up_shexp");
        ly.ffn_down_shexp = layer_tensor(m, il, "ffn_down_shexp");
        m.layers.push(ly);
    }
}

// models/cogvlm.cpp: a set of weights for the text and one for the image
// embeddings (the visual expert)
fn load_tensors_cogvlm(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight", false);
    if m.output.p == 0 { m.output = m.tok_embd; }
    let rope_freqs = tensor(m, "rope_freqs.weight", false);   // one, shared by every layer
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        ly.wqkv = layer_tensor(m, il, "attn_qkv");
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.visexp_attn_wqkv = layer_tensor(m, il, "vis_attn_qkv");
        ly.visexp_attn_wo = layer_tensor(m, il, "vis_attn_output");
        ly.rope_freqs = rope_freqs;
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        ly.ffn_gate = layer_tensor(m, il, "ffn_gate");
        ly.ffn_down = layer_tensor(m, il, "ffn_down");
        ly.ffn_up = layer_tensor(m, il, "ffn_up");
        ly.visexp_ffn_gate = layer_tensor(m, il, "vis_gate");
        ly.visexp_ffn_down = layer_tensor(m, il, "vis_down");
        ly.visexp_ffn_up = layer_tensor(m, il, "vis_up");
        m.layers.push(ly);
    }
}

// models/arctic.cpp: a dense feed-forward and, beside it, experts with
// their own norm
fn load_tensors_arctic(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight", false);
    if m.output.p == 0 { m.output = m.tok_embd; }
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        load_qkv(m, il, ly);
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        ly.ffn_gate = layer_tensor(m, il, "ffn_gate");
        ly.ffn_down = layer_tensor(m, il, "ffn_down");
        ly.ffn_up = layer_tensor(m, il, "ffn_up");
        ly.ffn_gate_inp = layer_tensor(m, il, "ffn_gate_inp");
        ly.ffn_norm_exps = layer_tensor(m, il, "ffn_norm_exps");
        ly.ffn_gate_exps = layer_tensor(m, il, "ffn_gate_exps");
        ly.ffn_down_exps = layer_tensor(m, il, "ffn_down_exps");
        ly.ffn_up_exps = layer_tensor(m, il, "ffn_up_exps");
        m.layers.push(ly);
    }
}

// models/dbrx.cpp: LayerNorms without bias, fused QKV, experts
fn load_tensors_dbrx(m: Model&) {
    if m.hp.n_expert == 0 { abort("DBRX model cannot have zero experts"); }
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight");
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        ly.wqkv = layer_tensor(m, il, "attn_qkv");
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.ffn_norm = layer_tensor(m, il, "attn_output_norm");
        ly.ffn_gate_inp = layer_tensor(m, il, "ffn_gate_inp");
        ly.ffn_gate_exps = layer_tensor(m, il, "ffn_gate_exps");
        ly.ffn_down_exps = layer_tensor(m, il, "ffn_down_exps");
        ly.ffn_up_exps = layer_tensor(m, il, "ffn_up_exps");
        m.layers.push(ly);
    }
}

// models/falcon.cpp: fused QKV, a second attention norm on the 40B,
// attention and feed-forward side by side
fn load_tensors_falcon(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output_norm_b = tensor(m, "output_norm.bias");
    m.output = tensor(m, "output.weight", false);
    if m.output.p == 0 { m.output = m.tok_embd; }
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        ly.attn_norm_b = layer_tensor(m, il, "attn_norm", true, "bias");
        ly.attn_norm_2 = layer_tensor(m, il, "attn_norm_2", false);
        ly.attn_norm_2_b = layer_tensor(m, il, "attn_norm_2", false, "bias");
        ly.wqkv = layer_tensor(m, il, "attn_qkv");
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.ffn_down = layer_tensor(m, il, "ffn_down");
        ly.ffn_up = layer_tensor(m, il, "ffn_up");
        m.layers.push(ly);
    }
}

// models/glm4-moe.cpp: optional Q/K norms, a norm after the attention,
// experts with a selection bias and shared experts after the leading dense
// layers; the NextN (MTP) layers at the end are not loaded
fn load_tensors_glm4moe(m: Model&) {
    if m.hp.n_expert == 0 { abort("n_expert must be > 0 for GLM4_MOE MoE layers"); }
    if m.hp.n_expert_used == 0 { abort("n_expert_used must be > 0 for GLM4_MOE MoE layers"); }
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight", false);
    if m.output.p == 0 { m.output = m.tok_embd; }
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        load_qkv(m, il, ly);
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.attn_q_norm = layer_tensor(m, il, "attn_q_norm", false);
        ly.attn_k_norm = layer_tensor(m, il, "attn_k_norm", false);
        ly.attn_post_norm = layer_tensor(m, il, "post_attention_norm");
        if il >= m.hp.n_layer_dense_lead {
            ly.ffn_gate_inp = layer_tensor(m, il, "ffn_gate_inp");
            ly.ffn_exp_probs_b = layer_tensor(m, il, "exp_probs_b", true, "bias");
            ly.ffn_gate_exps = layer_tensor(m, il, "ffn_gate_exps");
            ly.ffn_down_exps = layer_tensor(m, il, "ffn_down_exps");
            ly.ffn_up_exps = layer_tensor(m, il, "ffn_up_exps");
            if m.hp.n_expert_shared > 0 {
                ly.ffn_gate_shexp = layer_tensor(m, il, "ffn_gate_shexp");
                ly.ffn_down_shexp = layer_tensor(m, il, "ffn_down_shexp");
                ly.ffn_up_shexp = layer_tensor(m, il, "ffn_up_shexp");
            }
        } else {
            ly.ffn_gate = layer_tensor(m, il, "ffn_gate");
            ly.ffn_down = layer_tensor(m, il, "ffn_down");
            ly.ffn_up = layer_tensor(m, il, "ffn_up");
        }
        m.layers.push(ly);
    }
}

// models/glm4.cpp
fn load_tensors_glm4(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight", false);
    if m.output.p == 0 { m.output = m.tok_embd; }
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        load_qkv(m, il, ly);
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.attn_post_norm = layer_tensor(m, il, "post_attention_norm");
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        ly.ffn_down = layer_tensor(m, il, "ffn_down");
        ly.ffn_up = layer_tensor(m, il, "ffn_up");
        ly.ffn_post_norm = layer_tensor(m, il, "post_ffw_norm");
        m.layers.push(ly);
    }
}

// models/afmoe.cpp
fn load_tensors_afmoe(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight", false);
    if m.output.p == 0 { m.output = m.tok_embd; }
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        ly.attn_post_norm = layer_tensor(m, il, "post_attention_norm");
        load_qkv(m, il, ly);
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.attn_q_norm = layer_tensor(m, il, "attn_q_norm");
        ly.attn_k_norm = layer_tensor(m, il, "attn_k_norm");
        ly.attn_gate = layer_tensor(m, il, "attn_gate");
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        ly.ffn_post_norm = layer_tensor(m, il, "post_ffw_norm");
        if il >= m.hp.n_layer_dense_lead {
            ly.ffn_gate_inp = layer_tensor(m, il, "ffn_gate_inp");
            ly.ffn_exp_probs_b = layer_tensor(m, il, "exp_probs_b", true, "bias");
            ly.ffn_gate_exps = layer_tensor(m, il, "ffn_gate_exps");
            ly.ffn_down_exps = layer_tensor(m, il, "ffn_down_exps");
            ly.ffn_up_exps = layer_tensor(m, il, "ffn_up_exps");
            if m.hp.n_expert_shared > 0 {
                ly.ffn_gate_shexp = layer_tensor(m, il, "ffn_gate_shexp");
                ly.ffn_down_shexp = layer_tensor(m, il, "ffn_down_shexp");
                ly.ffn_up_shexp = layer_tensor(m, il, "ffn_up_shexp");
            }
        } else {
            ly.ffn_gate = layer_tensor(m, il, "ffn_gate");
            ly.ffn_down = layer_tensor(m, il, "ffn_down");
            ly.ffn_up = layer_tensor(m, il, "ffn_up");
        }
        m.layers.push(ly);
    }
}

// models/gemma3n.cpp
fn load_tensors_gemma3n(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output = tensor(m, "output.weight", false);
    if m.output.p == 0 { m.output = m.tok_embd; }
    m.altup_proj = tensor(m, "altup_proj.weight");
    m.altup_unembd_proj = tensor(m, "altup_unembd_proj.weight");
    m.per_layer_tok_embd = tensor(m, "per_layer_token_embd.weight");
    m.per_layer_model_proj = tensor(m, "per_layer_model_proj.weight");
    m.per_layer_proj_norm = tensor(m, "per_layer_proj_norm.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    for il in m.hp.n_layer as i64 {
        fn w(name: const u8[:]) -> ggml::Tensor { layer_tensor(m, il, name) }
        var ly = Layer { attn_norm: w("attn_norm"), .. };
        load_qkv(m, il, ly);
        ly.wo = w("attn_output");
        ly.attn_q_norm = w("attn_q_norm");
        ly.attn_k_norm = w("attn_k_norm");
        ly.attn_post_norm = w("post_attention_norm");
        ly.ffn_norm = w("ffn_norm");
        ly.ffn_gate = w("ffn_gate");
        ly.ffn_up = w("ffn_up");
        ly.ffn_down = w("ffn_down");
        ly.ffn_post_norm = w("post_ffw_norm");
        ly.per_layer_inp_gate = w("inp_gate");
        ly.per_layer_proj = w("proj");
        ly.per_layer_post_norm = w("post_norm");
        ly.altup_correct_coef = w("altup_correct_coef");
        ly.altup_correct_scale = w("altup_correct_scale");
        ly.altup_predict_coef = w("altup_predict_coef");
        ly.altup_router = w("altup_router");
        ly.altup_router_norm = w("altup_router_norm");
        ly.laurel_l = w("laurel_l");
        ly.laurel_r = w("laurel_r");
        ly.laurel_post_norm = w("laurel_post_norm");
        m.layers.push(ly);
    }
}

// models/gemma4.cpp
fn load_tensors_gemma4(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output = tensor(m, "output.weight", false);
    if m.output.p == 0 { m.output = m.tok_embd; }
    if m.hp.n_embd_per_layer > 0 {
        m.per_layer_tok_embd = tensor(m, "per_layer_token_embd.weight");
        m.per_layer_model_proj = tensor(m, "per_layer_model_proj.weight");
        m.per_layer_proj_norm = tensor(m, "per_layer_proj_norm.weight");
    }
    m.output_norm = tensor(m, "output_norm.weight");
    let rope_freqs = tensor(m, "rope_freqs.weight", false);
    for il in m.hp.n_layer as i64 {
        fn w(name: const u8[:], required: bool = true) -> ggml::Tensor { layer_tensor(m, il, name, required) }
        let kv = has_kv(m.hp, il);
        var ly = Layer { attn_norm: w("attn_norm"), .. };
        ly.wqkv = w("attn_qkv", false);
        if ly.wqkv.p == 0 {
            ly.wq = w("attn_q");
            ly.wk = w("attn_k", kv);
            ly.wv = w("attn_v", false);      // absent: v is k
        }
        ly.wo = w("attn_output");
        ly.attn_q_norm = w("attn_q_norm");
        ly.attn_k_norm = w("attn_k_norm", kv);
        ly.attn_post_norm = w("post_attention_norm");
        ly.out_scale = w("layer_output_scale", false);
        if !m.hp.is_swa[il] {
            // proportional rope on the full attention layers
            if rope_freqs.p == 0 { abort("missing tensor 'rope_freqs.weight'"); }
            ly.rope_freqs = rope_freqs;
        }
        ly.ffn_norm = w("ffn_norm");
        ly.ffn_gate = w("ffn_gate");
        ly.ffn_up = w("ffn_up");
        ly.ffn_down = w("ffn_down");
        ly.ffn_post_norm = w("post_ffw_norm");
        // the router: its layers have experts, and the feed-forward above is their shared expert
        ly.ffn_gate_inp = w("ffn_gate_inp", false);
        if ly.ffn_gate_inp.p != 0 {
            ly.ffn_gate_inp_s = layer_tensor(m, il, "ffn_gate_inp", true, "scale");
            ly.ffn_pre_norm_2 = w("pre_ffw_norm_2");
            ly.ffn_post_norm_1 = w("post_ffw_norm_1");
            ly.ffn_post_norm_2 = w("post_ffw_norm_2");
            ly.ffn_gate_up_exps = w("ffn_gate_up_exps", false);
            if ly.ffn_gate_up_exps.p == 0 {
                ly.ffn_gate_exps = w("ffn_gate_exps");
                ly.ffn_up_exps = w("ffn_up_exps");
            }
            ly.ffn_down_exps = w("ffn_down_exps");
        }
        if m.hp.n_embd_per_layer > 0 {
            ly.per_layer_inp_gate = w("inp_gate");
            ly.per_layer_proj = w("proj");
            ly.per_layer_post_norm = w("post_norm");
        }
        m.layers.push(ly);
    }
}

// models/t5.cpp
// models/t5encoder.cpp: the encoder's tensors, the head loaded (the token
// embeddings without one) though the graph does not read it
fn load_tensors_t5encoder(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm_enc = tensor(m, "enc.output_norm.weight");
    m.output = tensor(m, "output.weight", false);
    if m.output.p == 0 { m.output = m.tok_embd; }
    for il in m.hp.n_layer as i64 {
        fn e(name: const u8[:], required: bool = true) -> ggml::Tensor { tensor(m, str("enc.blk.", il, ".", name, ".weight"), required) }
        var ly = Layer { attn_norm_enc: e("attn_norm"), .. };
        ly.attn_rel_b_enc = e("attn_rel_b", false);
        ly.wq_enc = e("attn_q");
        ly.wk_enc = e("attn_k");
        ly.wv_enc = e("attn_v");
        ly.wo_enc = e("attn_o");
        ly.ffn_norm_enc = e("ffn_norm");
        ly.ffn_gate_enc = e("ffn_gate", false);
        ly.ffn_down_enc = e("ffn_down");
        ly.ffn_up_enc = e("ffn_up");
        m.layers.push(ly);
    }
}

fn load_tensors_t5(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm_enc = tensor(m, "enc.output_norm.weight");
    m.output_norm = tensor(m, "dec.output_norm.weight");
    m.output = tensor(m, "output.weight", false);
    if m.output.p == 0 { m.output = m.tok_embd; }
    for il in m.hp.n_layer as i64 {
        fn e(name: const u8[:], required: bool = true) -> ggml::Tensor { tensor(m, str("enc.blk.", il, ".", name, ".weight"), required) }
        fn d(name: const u8[:], required: bool = true) -> ggml::Tensor { tensor(m, str("dec.blk.", il, ".", name, ".weight"), required) }
        var ly = Layer { attn_norm_enc: e("attn_norm"), .. };
        ly.attn_rel_b_enc = e("attn_rel_b", false);
        ly.wq_enc = e("attn_q");
        ly.wk_enc = e("attn_k");
        ly.wv_enc = e("attn_v");
        ly.wo_enc = e("attn_o");
        ly.ffn_norm_enc = e("ffn_norm");
        ly.ffn_gate_enc = e("ffn_gate", false);
        ly.ffn_down_enc = e("ffn_down");
        ly.ffn_up_enc = e("ffn_up");
        ly.attn_norm = d("attn_norm");
        ly.attn_rel_b = d("attn_rel_b", false);
        ly.wq = d("attn_q");
        ly.wk = d("attn_k");
        ly.wv = d("attn_v");
        ly.wo = d("attn_o");
        ly.attn_norm_cross = d("cross_attn_norm");
        ly.wq_cross = d("cross_attn_q");
        ly.wk_cross = d("cross_attn_k");
        ly.wv_cross = d("cross_attn_v");
        ly.wo_cross = d("cross_attn_o");
        ly.ffn_norm = d("ffn_norm");
        ly.ffn_gate = d("ffn_gate", false);
        ly.ffn_down = d("ffn_down");
        ly.ffn_up = d("ffn_up");
        m.layers.push(ly);
    }
}

// models/cohere-asr-v2.cpp: self-attention with q and k normed, a cross
// attention without GQA, a gated FFN; the output tied to the embeddings
fn load_tensors_cohere_asr_v2(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = m.tok_embd;
    for il in m.hp.n_layer as i64 {
        fn d(name: const u8[:]) -> ggml::Tensor { tensor(m, str("dec.blk.", il, ".", name, ".weight"), true) }
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        load_qkv(m, il, ly);
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.attn_q_norm = layer_tensor(m, il, "attn_q_norm");
        ly.attn_k_norm = layer_tensor(m, il, "attn_k_norm");
        ly.attn_norm_cross = d("cross_attn_norm");
        ly.wq_cross = d("cross_attn_q");
        ly.wk_cross = d("cross_attn_k");
        ly.wv_cross = d("cross_attn_v");
        ly.wo_cross = d("cross_attn_o");
        ly.attn_q_norm_cross = d("cross_attn_q_norm");
        ly.attn_k_norm_cross = d("cross_attn_k_norm");
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        ly.ffn_gate = layer_tensor(m, il, "ffn_gate");
        ly.ffn_down = layer_tensor(m, il, "ffn_down");
        ly.ffn_up = layer_tensor(m, il, "ffn_up");
        m.layers.push(ly);
    }
}

// models/rwkv6.cpp, models/rwkv7.cpp
fn load_tensors_rwkv(m: Model&) {
    let rwkv7 = m.hp.arch == Arch.Rwkv7;
    m.tok_embd = tensor(m, "token_embd.weight");
    m.tok_norm = tensor(m, "token_embd_norm.weight");
    m.tok_norm_b = tensor(m, "token_embd_norm.bias");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output_norm_b = tensor(m, "output_norm.bias");
    m.output = tensor(m, "output.weight");
    for il in m.hp.n_layer as i64 {
        fn w(name: const u8[:], required: bool = true) -> ggml::Tensor { layer_tensor(m, il, name, required) }
        var ly = Layer { attn_norm: w("attn_norm"), .. };
        ly.attn_norm_b = layer_tensor(m, il, "attn_norm", true, "bias");
        ly.attn_norm_2 = w("attn_norm_2");
        ly.attn_norm_2_b = layer_tensor(m, il, "attn_norm_2", true, "bias");
        ly.time_mix_w1 = w("time_mix_w1");
        ly.time_mix_w2 = w("time_mix_w2");
        ly.time_mix_lerp_fused = w("time_mix_lerp_fused", rwkv7);
        ly.time_mix_key = w("time_mix_key");
        ly.time_mix_value = w("time_mix_value");
        ly.time_mix_receptance = w("time_mix_receptance");
        ly.time_mix_ln = w("time_mix_ln");
        ly.time_mix_ln_b = layer_tensor(m, il, "time_mix_ln", true, "bias");
        ly.time_mix_output = w("time_mix_output");
        ly.channel_mix_lerp_k = w("channel_mix_lerp_k");
        ly.channel_mix_key = w("channel_mix_key");
        ly.channel_mix_value = w("channel_mix_value");
        if rwkv7 {
            ly.time_mix_w0 = w("time_mix_w0");
            ly.time_mix_a0 = w("time_mix_a0");
            ly.time_mix_a1 = w("time_mix_a1");
            ly.time_mix_a2 = w("time_mix_a2");
            ly.time_mix_v0 = w("time_mix_v0");
            ly.time_mix_v1 = w("time_mix_v1");
            ly.time_mix_v2 = w("time_mix_v2");
            ly.time_mix_g1 = w("time_mix_g1");
            ly.time_mix_g2 = w("time_mix_g2");
            ly.time_mix_k_k = w("time_mix_k_k");
            ly.time_mix_k_a = w("time_mix_k_a");
            ly.time_mix_r_k = w("time_mix_r_k");
        } else {
            ly.time_mix_lerp_x = w("time_mix_lerp_x");
            ly.time_mix_lerp_w = w("time_mix_lerp_w", false);
            ly.time_mix_lerp_k = w("time_mix_lerp_k", false);
            ly.time_mix_lerp_v = w("time_mix_lerp_v", false);
            ly.time_mix_lerp_r = w("time_mix_lerp_r", false);
            ly.time_mix_lerp_g = w("time_mix_lerp_g", false);
            if ly.time_mix_lerp_fused.p == 0 && ly.time_mix_lerp_w.p == 0 {
                abort("GGML_ASSERT(!(layer.time_mix_lerp_fused == NULL && layer.time_mix_lerp_w == NULL)) failed");
            }
            ly.time_mix_first = w("time_mix_first");
            ly.time_mix_decay = w("time_mix_decay");
            ly.time_mix_decay_w1 = w("time_mix_decay_w1");
            ly.time_mix_decay_w2 = w("time_mix_decay_w2");
            ly.time_mix_gate = w("time_mix_gate");
            ly.channel_mix_lerp_r = w("channel_mix_lerp_r");
            ly.channel_mix_receptance = w("channel_mix_receptance");
        }
        m.layers.push(ly);
    }
}

// models/arwkv7.cpp: rwkv7's time mix (its gate, its group norm optional), RMS norms, qwen's
// SwiGLU feed-forward in place of the channel mix
fn load_tensors_arwkv7(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight");
    for il in m.hp.n_layer as i64 {
        fn w(name: const u8[:], required: bool = true) -> ggml::Tensor { layer_tensor(m, il, name, required) }
        var ly = Layer { attn_norm: w("attn_norm"), .. };
        ly.time_mix_w0 = w("time_mix_w0");
        ly.time_mix_w1 = w("time_mix_w1");
        ly.time_mix_w2 = w("time_mix_w2");
        ly.time_mix_a0 = w("time_mix_a0");
        ly.time_mix_a1 = w("time_mix_a1");
        ly.time_mix_a2 = w("time_mix_a2");
        ly.time_mix_v0 = w("time_mix_v0");
        ly.time_mix_v1 = w("time_mix_v1");
        ly.time_mix_v2 = w("time_mix_v2");
        ly.time_mix_g1 = w("time_mix_g1", false);
        ly.time_mix_g2 = w("time_mix_g2", false);
        ly.time_mix_lerp_fused = w("time_mix_lerp_fused");
        ly.time_mix_k_k = w("time_mix_k_k");
        ly.time_mix_k_a = w("time_mix_k_a");
        ly.time_mix_r_k = w("time_mix_r_k");
        ly.time_mix_key = w("time_mix_key");
        ly.time_mix_value = w("time_mix_value");
        ly.time_mix_receptance = w("time_mix_receptance");
        ly.time_mix_ln = w("time_mix_ln", false);
        ly.time_mix_ln_b = layer_tensor(m, il, "time_mix_ln", false, "bias");
        ly.time_mix_output = w("time_mix_output");
        ly.ffn_norm = w("ffn_norm");
        ly.ffn_gate = w("ffn_gate");
        ly.ffn_down = w("ffn_down");
        ly.ffn_up = w("ffn_up");
        m.layers.push(ly);
    }
}

// models/mamba.cpp, models/mamba2.cpp
fn load_tensors_mamba(m: Model&) {
    let mamba2 = m.hp.arch == Arch.Mamba2;
    if !mamba2 && 2 * m.hp.n_embd != m.hp.ssm_d_inner { abort("only an expansion factor of 2 is supported for now"); }
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight", false);
    if m.output.p == 0 { m.output = m.tok_embd; }
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        load_mamba_layer(m, il, ly, mamba2);
        m.layers.push(ly);
    }
}

fn load_tensors_gemma2(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = m.tok_embd;
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        load_qkv(m, il, ly);
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.attn_post_norm = layer_tensor(m, il, "post_attention_norm");
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        ly.ffn_gate = layer_tensor(m, il, "ffn_gate");
        ly.ffn_up = layer_tensor(m, il, "ffn_up");
        ly.ffn_down = layer_tensor(m, il, "ffn_down");
        ly.ffn_post_norm = layer_tensor(m, il, "post_ffw_norm");
        m.layers.push(ly);
    }
}

// models/gemma-embedding2.cpp: gemma4's dense layers, their per-layer inputs projected from the
// embeddings alone, the output a projection to embedding_length_out
fn load_tensors_gemma_embedding2(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.per_layer_model_proj = tensor(m, "per_layer_model_proj.weight");
    m.per_layer_proj_norm = tensor(m, "per_layer_proj_norm.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight");
    for il in m.hp.n_layer as i64 {
        fn w(name: const u8[:]) -> ggml::Tensor { layer_tensor(m, il, name) }
        var ly = Layer { attn_norm: w("attn_norm"), .. };
        ly.wq = w("attn_q");
        ly.wk = w("attn_k");
        ly.wv = w("attn_v");
        ly.wo = w("attn_output");
        ly.attn_q_norm = w("attn_q_norm");
        ly.attn_k_norm = w("attn_k_norm");
        ly.attn_post_norm = w("post_attention_norm");
        ly.ffn_norm = w("ffn_norm");
        ly.ffn_gate = w("ffn_gate");
        ly.ffn_up = w("ffn_up");
        ly.ffn_down = w("ffn_down");
        ly.ffn_post_norm = w("post_ffw_norm");
        ly.per_layer_inp_gate = w("inp_gate");
        ly.per_layer_proj = w("proj");
        ly.per_layer_post_norm = w("post_norm");
        ly.out_scale = w("layer_output_scale");
        m.layers.push(ly);
    }
}

fn load_tensors_gemma3(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    if m.hp.arch == Arch.GemmaEmbedding {
        // the sentence-transformers' dense projections after the pooling
        m.dense_2_out = tensor(m, "dense_2.weight", false);
        m.dense_3_out = tensor(m, "dense_3.weight", false);
    }
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight", false);
    if m.output.p == 0 { m.output = m.tok_embd; }       // tied to the input embeddings
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        load_qkv(m, il, ly);
        ly.wo = layer_tensor(m, il, "attn_output");
        ly.attn_post_norm = layer_tensor(m, il, "post_attention_norm");
        ly.attn_q_norm = layer_tensor(m, il, "attn_q_norm");
        ly.attn_k_norm = layer_tensor(m, il, "attn_k_norm");
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        ly.ffn_gate = layer_tensor(m, il, "ffn_gate");
        ly.ffn_up = layer_tensor(m, il, "ffn_up");
        ly.ffn_down = layer_tensor(m, il, "ffn_down");
        ly.ffn_post_norm = layer_tensor(m, il, "post_ffw_norm");
        m.layers.push(ly);
    }
}

fn load_tensors_lfm2(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "token_embd_norm.weight");    // llama.cpp's fix for a wrong tensor name
    m.output = tensor(m, "output.weight", false);
    if m.output.p == 0 { m.output = m.tok_embd; }
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        if tensor(m, str("blk.", il, ".ffn_gate_inp.weight"), false).p != 0 && m.hp.arch == Arch.Lfm2 {
            abort("lfm2 with experts (MoE): not ported yet");
        }
        if m.hp.arch == Arch.Lfm2moe && il >= m.hp.n_layer_dense_lead {
            // lfm2moe's layers after the leading dense ones: experts
            ly.ffn_gate_inp = layer_tensor(m, il, "ffn_gate_inp");
            ly.ffn_gate_exps = layer_tensor(m, il, "ffn_gate_exps");
            ly.ffn_down_exps = layer_tensor(m, il, "ffn_down_exps");
            ly.ffn_up_exps = layer_tensor(m, il, "ffn_up_exps");
            ly.ffn_exp_probs_b = layer_tensor(m, il, "exp_probs_b", true, "bias");
        } else {
            ly.ffn_gate = layer_tensor(m, il, "ffn_gate");
            ly.ffn_down = layer_tensor(m, il, "ffn_down");
            ly.ffn_up = layer_tensor(m, il, "ffn_up");
        }
        if !m.hp.is_recr[il] {
            ly.attn_q_norm = layer_tensor(m, il, "attn_q_norm");
            ly.attn_k_norm = layer_tensor(m, il, "attn_k_norm");
            load_qkv(m, il, ly);
            ly.wo = layer_tensor(m, il, "attn_output");
        } else {
            ly.shortconv_conv = layer_tensor(m, il, "shortconv.conv");
            ly.shortconv_in_proj = layer_tensor(m, il, "shortconv.in_proj");
            ly.shortconv_out_proj = layer_tensor(m, il, "shortconv.out_proj");
        }
        m.layers.push(ly);
    }
}

fn load_tensors_lfm3(m: Model&) {
    m.tok_embd = tensor(m, "token_embd.weight");
    m.output_norm = tensor(m, "output_norm.weight");
    m.output = tensor(m, "output.weight", false);
    if m.output.p == 0 { m.output = m.tok_embd; }
    let rope_freqs = tensor(m, "rope_freqs.weight", false);
    for il in m.hp.n_layer as i64 {
        var ly = Layer { attn_norm: layer_tensor(m, il, "attn_norm"), .. };
        ly.ffn_norm = layer_tensor(m, il, "ffn_norm");
        // absent when the model has no sandwich norms
        ly.attn_post_norm = layer_tensor(m, il, "post_attention_norm", false);
        ly.ffn_post_norm = layer_tensor(m, il, "post_ffw_norm", false);
        if (ly.attn_post_norm.p == 0) != (ly.ffn_post_norm.p == 0) { abort("LFM3 requires both post norms or neither"); }
        ly.ffn_gate = layer_tensor(m, il, "ffn_gate");
        ly.ffn_down = layer_tensor(m, il, "ffn_down");
        ly.ffn_up = layer_tensor(m, il, "ffn_up");
        if !m.hp.is_recr[il] {
            ly.attn_q_norm = layer_tensor(m, il, "attn_q_norm");
            ly.attn_k_norm = layer_tensor(m, il, "attn_k_norm");
            load_qkv(m, il, ly);
            ly.wo = layer_tensor(m, il, "attn_output");
            ly.attn_gate = layer_tensor(m, il, "attn_gate");
            if !m.hp.is_swa[il] {
                if rope_freqs.p == 0 { abort("missing tensor 'rope_freqs.weight'"); }
                ly.rope_freqs = rope_freqs;
            }
        } else {
            ly.shortconv_conv = layer_tensor(m, il, "shortconv.conv");
            ly.shortconv_in_proj = layer_tensor(m, il, "shortconv.in_proj");
            ly.shortconv_out_proj = layer_tensor(m, il, "shortconv.out_proj");
        }
        m.layers.push(ly);
    }
}

// What the loader's choice of buffer types takes of the model: the ops of
// the weights that tell two tensors apart by their architecture (ssm_a read
// by ssm_scan: LLM_TENSOR_SSM_A; glm5-next's INDEXER_KPOOL_APE) and the
// hparams of weight_buft_supported's inputs.
fn weight_ops(m: Model&) -> llama::WeightOps {
    let hp = m.hp;
    let a = hp.arch;
    let scan = a == Arch.Mamba || a == Arch.Mamba2 || a == Arch.Jamba || a == Arch.FalconH1 || a == Arch.GraniteHybrid ||
               a == Arch.Metis16 || a == Arch.NemotronH || a == Arch.NemotronHMoe || a == Arch.Plamo2;
    return llama::WeightOps {
        ssm_scan: scan,
        kpool_ape: a == Arch.Glm5Next,
        router_no_scale: a == Arch.Gemma4,
        n_expert_used: hp.n_expert_used,
        n_embd_head_v: hp.n_embd_head_v,
        n_head: hp.n_head[0],
        ssm_d_state: hp.ssm_d_state,
        ssm_d_inner: hp.ssm_d_inner,
        ssm_n_group: hp.ssm_n_group,
        n_embd_inp: hp.n_embd + hp.n_embd * hp.n_deepstack_layers,
    };
}

// llama_load_mode: how the weights get to memory. Auto is mmap on the CPU.
enum LoadMode { Auto, None, Mmap, Mlock, MmapMlock, Dio }

// llama_lazy_mode: whether the tensors an architecture marks (gemma4's
// per-layer embeddings) are read from the file as they are used, rows
// read ahead for each batch; Auto only for those above 4 GiB.
enum LazyMode { Off, Auto, On }

// What llama_model_params says of loading the weights (common/arg sets
// them from the flags): the mode, whether they may go in the CPU's repack
// buffers (use_extra_bufts), and the patterns, comma-separated, of the
// tensors overridden to the CPU buffer type (tensor_buft_overrides, which
// on the CPU alone place nothing elsewhere). n_gpu_layers: the layers
// offloaded to a GPU (-ngl), the output layer counted; below 0, all of them.
var load_mode = LoadMode.Auto;
var n_gpu_layers = -1;
var lazy_mode = LazyMode.Auto;
var repack = true;
var cpu_overrides: u8[>..] = [];
// llama_model_params' no_alloc: the weights placed in buffers of no memory
// and not read, the model only measured (--fit)
var no_alloc = false;

// The GPU the layers go to, as llama_model_load_from_file picks devices: the
// first GPU, or with none, the first integrated one; -1 when there is
// neither. Only one device: the layers are not split among several.
var use_gpu = true;      // false: the CPU alone, as llama.cpp's -dev none

fn gpu_device() -> i64 {
    guard use_gpu else { return -1; }
    var igpu = -1;
    for i in ggml::dev_count() {
        let t = ggml::dev_type(ggml::dev_get(i));
        if t == ggml::DEV_TYPE_GPU { return i; }
        if t == ggml::DEV_TYPE_IGPU && igpu < 0 { igpu = i; }
    }
    return igpu;
}

// llama_model::load_tensors' devices: the input layer on the CPU, the last
// n_gpu_layers of the repeating layers and the output layer on the GPU (in
// m.gpu, with m.n_gpu_layers). The tensors offloaded into gpu, by the layer
// llama.cpp's create_tensor gives them: blk.N.'s the N-th; the input
// layer's (LLM_TENSOR_LAYER_INPUT) the CPU; the repeating ones out of a
// block, made with layer 0, its device; the rest the output layer's.
// Whether the output layer is offloaded.
let INPUT_TENSORS = ["token_embd", "position_embd", "token_types", "value_embd", "per_layer_token_embd",
                     "masked_embd_centroids", "masked_embd_ordering", "mask_embd"];
let LAYER0_TENSORS = ["per_layer_model_proj", "per_layer_proj_norm", "rope_freqs", "rope_factors_long",
                      "rope_factors_short", "token_embd_norm", "token_embd_proj", "hrm.z_l_init", "res_scale_in",
                      "conv1d", "nextn.pre_projection"];

// Whether name is base.<suffix> (or base itself) for one of the bases.
fn any_base<B>(name: const u8[:], bases: B) -> bool {
    for b in bases {
        if name == b || (starts_with(name, b) && name.len > b.len && name[b.len] == '.') { return true; }
    }
    return false;
}

fn offload(m: Model&, over: const bool[:], gpu: ggml::Tensor[>..]&) -> bool {
    let dev = gpu_device();
    guard dev >= 0 else { return false; }
    let n_layer = m.hp.n_layer as i64;
    let ngl = if n_gpu_layers < 0 { n_layer + 1 } else { n_gpu_layers };
    let i_gpu_start = max(n_layer + 1 - ngl, 0);
    let act = min(ngl, n_layer + 1);
    fn offloaded(il: i64) -> bool { il >= i_gpu_start && il - i_gpu_start < act }
    // with no layer offloaded (-ngl 0) the GPU is still the model's device:
    // the weights in its host buffers, and the large batches' products on it
    m.gpu = dev;
    m.n_gpu_layers = act;
    m.i_gpu_start = i_gpu_start;
    var name: u8[>..] = [];
    for id in gguf::get_n_tensors(m.meta) {
        name.clear();
        gguf::get_tensor_name(m.meta, id, name);
        // an owned model's: its names past the prefix, the file's others not its own
        if owned_prefix.len > 0 {
            guard starts_with(name, owned_prefix) else { continue; }
            var rest: u8[>..] = [];
            rest.append(name[owned_prefix.len..]);
            name.clear();
            name.append(rest);
        }
        var il = -1;
        if starts_with(name, "blk.") {
            var k = 4;
            il = 0;
            while k < name.len && name[k] >= '0' && name[k] <= '9' { il = il * 10 + (name[k] - '0'); k++; }
        } else if any_base(name, INPUT_TENSORS) {
            il = -1;
        } else if any_base(name, LAYER0_TENSORS) {
            il = 0;
        } else {
            il = n_layer;
        }
        // a tensor overridden to the CPU goes where the CPU's layers' do
        guard il >= 0 && offloaded(il) && !over[id] else { continue; }
        let t = if owned_prefix.len > 0 { ggml::get_tensor(m.ctx, str(owned_prefix, name)) } else { ggml::get_tensor(m.ctx, name) };
        if t.p != 0 { gpu.push(t); }
    }
    return offloaded(n_layer);
}

// llama_load_mode's number, as the loader's C takes it; Auto resolved.
fn mode_number(mode: LoadMode) -> i32 {
    match mode { Auto, Mmap => 1, None => 0, Mlock => 2, MmapMlock => 3, Dio => 4 }
}

// Which tensors (by their id in the GGUF) a pattern of cpu_overrides
// matches (std::regex_search): overridden to the CPU, as llama.cpp's loader
// takes tensor_buft_overrides.
fn overridden_tensors(m: Model&, found: bool[>..]&) {
    var stack: ecma::Frame[>..<] = [];
    var name: u8[>..] = [];
    found.clear();
    found.resize(gguf::get_n_tensors(m.meta), false);
    guard cpu_overrides.len > 0 else { return; }
    each_split(cpu_overrides, ',') {
        let pattern = it;
        var insts: ecma::Inst[>..] = [];
        var items: ecma::Item[>..] = [];
        var classes: ecma::Class[>..] = [];
        ecma::compile(unicode::cpts_from_utf8(pattern), insts, items, classes);
        let prog = ecma::Prog { insts: insts, items: items, classes: classes };
        for id in gguf::get_n_tensors(m.meta) {
            name.clear();
            gguf::get_tensor_name(m.meta, id, name);
            let text = unicode::cpts_from_utf8(name);
            let s, e = ecma::search(prog, text, 0, text.len, 0, false, false, stack);
            if s >= 0 { found[id] = true; }
        }
    };
}

// llama_model_free: the weights, their tensors and metadata, and the model's
// backends, so that another model can be loaded (into a new Model).
fn free(m: Model&) {
    llama::free_weights(m.bufs);
    if m.gpu >= 0 { ggml::backend_free(m.gpu_backend); }
    ggml::backend_free(m.backend);
    ggml::free(m.ctx);
    gguf::free(m.meta);
    m = Model { .. };
}

// llm_arch_is_diffusion
fn is_diffusion(m: Model&) -> bool {
    return match m.hp.arch { Dream, Llada, LladaMoe, Rnd1 => true, _ => false };
}

// A model whose create_memory makes none (the diffusion models, and the encoders of
// the BERT family): each ubatch read on its own, in one pass
fn no_memory(m: Model&) -> bool {
    return match m.hp.arch { Dream, Llada, LladaMoe, Rnd1, Bert, NomicBert, JinaBertV2, NomicBertMoe, ModernBert, JinaBertV3, NeoBert, GemmaEmbedding, GemmaEmbedding2, Kokoro, TinyVoca => true, _ => false };
}

// A model whose create_memory makes a KV cache its graph does not read
// (llm_graph_input_attn_no_cache): llama-embed and t5encoder; the batch's
// cells taken all the same, each ubatch attending to itself alone
fn cache_unread(m: Model&) -> bool {
    return match m.hp.arch { LlamaEmbed, T5encoder => true, _ => false };
}

// Loads a model, and its vocabulary into the vocab module.
fn load(m: Model&, path: const u8[:]) { load_reporting(m, path, no_progress); }

// mtmd_owned_llama_load: a model of the layers under prefix in the file at path (an
// mmproj's <prefix>blk.* and <prefix>output_norm.* tensors, read from there), its keys
// those of keys (a GGUF of keys alone), without a vocabulary; its layers on the GPU with
// gpu, else as -ngl 0 places them; none of the program's overrides (-ot); quiet.
var owned_prefix: u8[>..] = [];
var owned_keys = gguf::Ctx { p: 0 };

fn load_owned(m: Model&, path: const u8[:], prefix: const u8[:], keys: gguf::Ctx, gpu: bool) {
    owned_prefix.clear();
    owned_prefix.append(prefix);
    llama::name_prefix.append(prefix);
    owned_keys = keys;
    var overrides: u8[>..] = [];
    overrides.append(cpu_overrides);
    cpu_overrides.clear();
    let ngl = n_gpu_layers;
    n_gpu_layers = if gpu { -1 } else { 0 };
    let q = llama::quiet;
    llama::quiet = true;
    load_reporting(m, path, no_progress);
    llama::quiet = q;
    n_gpu_layers = ngl;
    cpu_overrides.append(overrides);
    owned_prefix.clear();
    llama::name_prefix.clear();
    owned_keys = gguf::Ctx { p: 0 };
}
fn no_progress(v: f32) {}

// As load, with Progress(the share of the weights read) before each tensor
// and 1 at the end (llama_model_params' progress_callback).
fn load_reporting<Progress: fn(f32)>(m: Model&, path: const u8[:]) {
    used_tensors.clear();
    m.ctx = ggml::Ctx { p: 0 };
    m.meta = gguf::init_with_tensors(path, true, m.ctx);
    guard m.meta.p != 0 else { abort(str("failed to load model from ", path)); }

    // an owned model's keys, apart from its tensors' file
    let data_meta = m.meta;
    if owned_keys.p != 0 { m.meta = owned_keys; }
    var arch: u8[>..] = [];
    guard vocab::get_str(m.meta, "general.architecture", arch) else { abort("key not found in model: general.architecture"); }
    m.hp.arch = arch_from_name(arch);
    guard m.hp.arch != Arch.Unknown else { abort(str("unknown model architecture: '", arch, "'")); }

    load_hparams(m);
    if owned_keys.p == 0 { vocab::load(m.meta); }
    m.meta = data_meta;

    match m.hp.arch {
        Gemma3, GemmaEmbedding => load_tensors_gemma3(m),
        GemmaEmbedding2 => load_tensors_gemma_embedding2(m),
        Llama, LlamaEmbed, Deci, Llada => load_tensors_llama(m),
        Lfm2, Lfm2moe => load_tensors_lfm2(m),
        Lfm3 => load_tensors_lfm3(m),
        Qwen2, Qwen3, Aion, Dream, LladaMoe, Rnd1 => load_tensors_qwen(m),
        Bert, NomicBert, JinaBertV2, NomicBertMoe, JinaBertV3 => load_tensors_bert(m),
        ModernBert => load_tensors_modern_bert(m),
        NeoBert => load_tensors_neo_bert(m),
        Apertus => load_tensors_apertus(m),
        Ergo => load_tensors_ergo(m),
        Minicpm5Moe => load_tensors_minicpm5_moe(m),
        Raon1 => load_tensors_raon1(m),
        HyV4Flash => load_tensors_hy_v4_flash(m),
        Qwen35, Qwen35moe, Qwen3next, CloverMoe => load_tensors_qwen35(m),
        Gemma2 => load_tensors_gemma2(m),
        Phi2 => load_tensors_phi2(m),
        Phi3 => load_tensors_phi3(m),
        Stablelm => load_tensors_stablelm(m),
        Smollm3, Granite, GraniteMoe, Minicpm => load_tensors_smollm3_granite(m),
        Smallthinker => load_tensors_smallthinker(m),
        Gemma => load_tensors_gemma(m),
        Olmo => load_tensors_olmo(m),
        Qwen => load_tensors_qwen(m),
        Refact => load_tensors_refact(m),
        Mpt, Jais, Nemotron => load_tensors_classic(m),
        Maincoder => load_tensors_hunyuan_dense(m),
        Nanbeige => load_tensors_nanbeige(m),
        Bitnet => load_tensors_bitnet(m),
        Chatglm => load_tensors_chatglm(m),
        Mamba, Mamba2 => load_tensors_mamba(m),
        FalconH1, GraniteHybrid, Jamba => load_tensors_hybrid(m),
        Plamo2 => load_tensors_plamo2(m),
        Rwkv6, Rwkv7 => load_tensors_rwkv(m),
        Arwkv7 => load_tensors_arwkv7(m),
        Minicpm3 => load_tensors_minicpm3(m),
        Plm => load_tensors_plm(m),
        Qwen2vl, Qwen3vl, Qwen3vlmoe, Qwen3tts => load_tensors_qwen(m),
        NemotronH, NemotronHMoe => load_tensors_nemotron_h(m),
        Afmoe => load_tensors_afmoe(m),
        Gemma3n => load_tensors_gemma3n(m),
        Gemma4 => load_tensors_gemma4(m),
        T5 => load_tensors_t5(m),
        T5encoder => load_tensors_t5encoder(m),
        CohereAsrV2 => load_tensors_cohere_asr_v2(m),
        Kokoro => load_tensors_kokoro(m),
        TinyVoca => load_tensors_tiny_voca(m),
        Plamo3 => load_tensors_plamo3(m),
        Cohere2 => load_tensors_cohere2(m),
        Cohere2moe => load_tensors_cohere2moe(m),
        PanguEmbed => load_tensors_pangu_embed(m),
        Limite => load_tensors_limite(m),
        HrmText => load_tensors_hrm_text(m),
        Spark2_5 => load_tensors_spark2_5(m),
        K2Horizon => load_tensors_k2_horizon(m),
        Glm4 => load_tensors_glm4(m),
        Glm4moe => load_tensors_glm4moe(m),
        Qwen3moe, Qwen2moe => load_tensors_qwen(m),
        Olmoe, MinimaxM2 => load_tensors_olmoe(m),
        Phimoe => load_tensors_phimoe(m),
        Xverse, Orion, Baichuan, Plamo, SeedOss, Moshi => load_tensors_plain(m),
        CommandR => load_tensors_cohere2(m),
        Talkie => load_tensors_talkie(m),
        Codeshell, Jais2 => load_tensors_codeshell(m),
        Falcon => load_tensors_falcon(m),
        Dbrx => load_tensors_dbrx(m),
        Arctic => load_tensors_arctic(m),
        Cogvlm => load_tensors_cogvlm(m),
        Bienenelfe1 => load_tensors_bienenelfe1(m),
        Grovemoe => load_tensors_grovemoe(m),
        Maple => load_tensors_maple(m),
        Ricursive => load_tensors_ricursive(m),
        GraniteSwa => load_tensors_granite_swa(m),
        GptOss => load_tensors_gpt_oss(m),
        Flint, ExaoneMoe => load_tensors_flint(m),
        HyV3 => load_tensors_hy_v3(m),
        DomynEdge => load_tensors_domyn_edge(m),
        MaionCoder => load_tensors_maion_coder(m),
        Pockettts => load_tensors_pockettts(m),
        Laguna => load_tensors_laguna(m),
        Mellum => load_tensors_mellum(m),
        Mimo2 => load_tensors_mimo2(m),
        Zaya1 => load_tensors_zaya1(m),
        Zonos3 => load_tensors_zonos3(m),
        Bailingmoe3 => load_tensors_bailingmoe3(m),
        KimiLinear => load_tensors_kimi_linear(m),
        KimiK3, KimiK31 => load_tensors_kimi_k3(m),
        Minimax01 => load_tensors_minimax_01(m),
        Deepseek32, GlmDsa => load_tensors_deepseek32(m),
        MistralLarge4 => load_tensors_mistral_large4(m),
        Dots3note => load_tensors_dots3note(m),
        HyV4 => load_tensors_hy_v4(m),
        Xing4_0 => load_tensors_xing4_0(m),
        Inkling2 => load_tensors_inkling2(m),
        Metis16 => load_tensors_metis16(m),
        MinimaxM3 => load_tensors_minimax_m3(m),
        Glm5Next => load_tensors_glm5_next(m),
        Qwen4exp => load_tensors_qwen4exp(m),
        Deepseek4 => load_tensors_deepseek4(m),
        Deepseek41 => load_tensors_deepseek41(m),
        MuseGlimmer => load_tensors_muse_glimmer(m),
        MuseSpark => load_tensors_muse_spark(m),
        Beam => load_tensors_beam(m),
        Llama4 => load_tensors_llama4(m),
        Deepseek2, Mistral4 => load_tensors_deepseek2(m),
        Deepseek2Ocr => load_tensors_deepseek2ocr(m),
        Deepseek, Dots1, Bailingmoe, Bailingmoe2 => load_tensors_deepseek(m),
        Grok => load_tensors_grok(m),
        Paddleocr, Ernie4_5Moe => load_tensors_ernie4_5(m),
        Internlm2, Exaone, Ernie4_5, Mistral3 => load_tensors_llama(m),
        Arcee => load_tensors_arcee(m),
        Olmo2, Exaone4 => load_tensors_post_norm(m),
        HunyuanDense, HunyuanVl, HunyuanMoe => load_tensors_hunyuan_dense(m),
        Gpt2, Starcoder, Gptneox, Starcoder2, Bloom => load_tensors_classic(m),
        Openelm => load_tensors_openelm(m),
        _ => abort("unknown architecture"),
    }
    load_weight_scales(m);
    load_prec_policy(m);

    m.backend = ggml::backend_cpu_init();
    llama::set_quiet(if llama::quiet { 1 } else { 0 });
    var over: bool[>..] = [];
    overridden_tensors(m, over);
    let overridden = contains(over, true);
    // the token embeddings as the output: a copy where the product needs one
    // (TENSOR_DUPLICATED), but bitnet's reads them as they are (models/bitnet.cpp
    // multiplies by model.tok_embd itself)
    let tied = if m.output.p != 0 && m.output.p == m.tok_embd.p && m.hp.arch != Arch.Bitnet { m.tok_embd } else { ggml::NONE };
    var output = m.output;
    // TENSOR_READ_LAZY: gemma4's per-layer embeddings
    let ple = m.per_layer_tok_embd;
    m.lazy_ple = m.hp.arch == Arch.Gemma4 && ple.p != 0 &&
                 (lazy_mode == LazyMode.On || (lazy_mode == LazyMode.Auto && ggml::nbytes(ple) > 4 * 1024 * 1024 * 1024));
    let lazy = if m.lazy_ple { ple } else { ggml::NONE };
    var gpu_tensors: ggml::Tensor[>..] = [];
    let output_gpu = offload(m, over, gpu_tensors);
    var mode = load_mode;
    // a device that cannot load from a mapping (an iGPU's Vulkan): read, as llama.cpp does
    if m.gpu >= 0 && mode == LoadMode.Auto && !llama::dev_mmap_support(m.gpu) { mode = LoadMode.None; }
    let unused = unused_tensors(m);
    // the rope factors, layer 0's, read by every layer (llama.cpp's TENSOR_DUPLICATED):
    // with layer 0 on the CPU and others offloaded, a copy on the GPU for those
    let n_layer = m.hp.n_layer as i64;
    var dup_src: ggml::Tensor[>..] = [];
    if m.gpu >= 0 && m.i_gpu_start > 0 && m.i_gpu_start < n_layer {
        for name in ["rope_freqs.weight", "rope_factors_long.weight", "rope_factors_short.weight"] {
            let t = ggml::get_tensor(m.ctx, name);
            if t.p != 0 && is_used(t) { dup_src.push(t); }
        }
    }
    var copies: ggml::Tensor[>..] = [];
    guard llama::load_weights(m.meta, m.ctx, path, weight_ops(m), mode_number(mode),
                             repack, overridden, tied, lazy, unused, m.gpu, gpu_tensors, output_gpu,
                             no_alloc, m.bufs, m.buf_sizes, m.host_weight_bytes, output, dup_src, copies, Progress) else { abort(str("failed to load the tensors of ", path)); }
    for d, k in copies {
        guard d.p != 0 else { continue; }
        let src = dup_src[k];
        for il in m.i_gpu_start..n_layer {
            if m.layers[il].rope_freqs.p == src.p { m.layers[il].rope_freqs = d; }
            if m.layers[il].rope_long.p == src.p { m.layers[il].rope_long = d; }
            if m.layers[il].rope_short.p == src.p { m.layers[il].rope_short = d; }
        }
    }
    if m.per_layer_tok_embd_s.p != 0 && !no_alloc {
        var v: f32[>..] = [0.0];
        ggml::backend_get_f32(m.per_layer_tok_embd_s, v, 0);
        m.per_layer_tok_embd_scale = v[0];
    }
    if m.gpu >= 0 {
        let dev = ggml::dev_get(m.gpu);
        m.gpu_backend = ggml::dev_init(dev, 0);
        m.gpu_buft = ggml::dev_buffer_type(dev);
        m.host_buft = ggml::dev_host_buffer_type(dev);
        for buf, k in m.bufs {
            guard buf.p != 0 else { break; }
            if ggml::backend_buffer_get_type(buf).p == m.gpu_buft.p { m.gpu_weight_bytes += m.buf_sizes[k]; }
        }
    }
    if tied.p != 0 { m.output = output; }
    print_info(m);
}

fn print_info(m: Model&) {
    let hp .= m.hp;
    var out: u8[>..] = [];
    format(out, "print_info: arch                  = ", arch_name_of(hp.arch), "\n");
    format(out, "print_info: n_ctx_train           = ", hp.n_ctx_train, "\n");
    format(out, "print_info: n_embd                = ", hp.n_embd, "\n");
    format(out, "print_info: n_layer               = ", hp.n_layer, "\n");
    format(out, "print_info: n_head                = ", hp.n_head[0], "\n");
    format(out, "print_info: n_head_kv             = ", hp.n_head_kv[0], "\n");
    format(out, "print_info: n_rot                 = ", hp.n_rot, "\n");
    format(out, "print_info: n_swa                 = ", hp.n_swa, "\n");
    format(out, "print_info: n_embd_head_k         = ", hp.n_embd_head_k, "\n");
    format(out, "print_info: n_embd_head_v         = ", hp.n_embd_head_v, "\n");
    format(out, "print_info: f_norm_rms_eps        = ", hp.f_norm_rms_eps, "\n");
    format(out, "print_info: f_attn_scale          = ", hp.f_attention_scale, "\n");
    format(out, "print_info: n_ff                  = ", hp.n_ff[0], "\n");
    format(out, "print_info: rope type             = ", hp.rope_type, "\n");
    format(out, "print_info: freq_base_train       = ", hp.rope_freq_base_train, "\n");
    format(out, "print_info: freq_scale_train      = ", hp.rope_freq_scale_train, "\n");
    format(out, "print_info: n_ctx_orig_yarn       = ", hp.n_ctx_orig_yarn, "\n");
    if !llama::quiet { write_stderr(out); }
}
