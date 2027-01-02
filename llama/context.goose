// A context: a model's KV cache, and the decoding of batches of tokens
// through the model's graph; flash attention, as llama.cpp picks on the
// CPU. The cache holds several sequences when the model has attention only
// (not recurrent layers, not T5's decoder): one cache unified for all of
// them, or split into a stream of cells for each (llama.cpp's default with
// several sequences, without -kvu). The graph of each architecture follows llama.cpp's
// src/models/<arch>.cpp operation by operation.
// port-of: src/llama-context.cpp src/llama-io.cpp src/llama-graph.cpp src/llama-kv-cache.cpp src/models/gemma3.cpp src/models/llama.cpp src/models/llama-embed.cpp src/models/t5encoder.cpp src/models/tiny-voca.cpp
// port-of: src/llama-arch.cpp (llm_arch's values, for llama_state_seq_compat_id)
// port-of: src/llama-adapter.cpp (llama_adapter_cvec: the control vector; the LoRA adapters' products)
// port-of: src/models/lfm2.cpp src/models/lfm-base.cpp src/llama-memory-recurrent.cpp src/models/lfm3.cpp
// port-of: src/models/phi2.cpp src/models/phi3.cpp src/models/stablelm.cpp src/models/smollm3.cpp src/models/granite.cpp
// port-of: src/models/mistral3.cpp src/models/granite-moe.cpp src/models/smallthinker.cpp
// port-of: src/models/mamba.cpp src/models/mamba2.cpp src/models/mamba-base.cpp
// port-of: src/models/falcon-h1.cpp src/models/granite-hybrid.cpp src/models/jamba.cpp src/models/plamo2.cpp
// port-of: src/models/rwkv6.cpp src/models/rwkv6-base.cpp src/models/rwkv7.cpp src/models/rwkv7-base.cpp src/models/minicpm3.cpp src/models/plm.cpp
// port-of: src/models/qwen2vl.cpp src/models/qwen3vl.cpp src/models/nemotron-h.cpp src/models/afmoe.cpp src/models/gemma3n.cpp src/models/gemma4.cpp src/models/t5.cpp src/models/minicpm.cpp src/models/plamo3.cpp src/models/cohere2.cpp src/models/pangu-embed.cpp src/models/limite.cpp src/models/hrm-text.cpp src/models/spark2-5.cpp src/models/k2-horizon.cpp src/models/glm4.cpp src/models/cohere-asr-v2.cpp
// port-of: src/models/maincoder.cpp src/models/nanbeige.cpp src/models/bitnet.cpp src/models/chatglm.cpp
// port-of: src/models/gemma.cpp src/models/olmo.cpp src/models/qwen.cpp src/models/refact.cpp src/models/mpt.cpp src/models/jais.cpp src/models/nemotron.cpp
// port-of: src/models/gpt2.cpp src/models/starcoder.cpp src/models/gptneox.cpp src/models/starcoder2.cpp src/models/bloom.cpp src/models/openelm.cpp
// port-of: src/models/arcee.cpp src/models/olmo2.cpp src/models/exaone4.cpp src/models/hunyuan-vl.cpp
// port-of: src/models/gemma2.cpp src/models/qwen2.cpp src/models/qwen3.cpp src/models/qwen35.cpp src/models/delta-net-base.cpp
// port-of: src/llama-kv-cache-iswa.cpp src/llama-kv-cache-dsa.cpp src/llama-kv-cache-dsa-iswa.cpp src/llama-kv-cache-msa.cpp src/llama-kv-cache-dsv4.cpp (no rollback, no coupled sequences) src/llama-memory-hybrid-idx.cpp src/llama-kv-cells.h src/llama-memory.cpp src/llama-memory-hybrid.cpp src/llama-memory-hybrid-iswa.cpp
// port-of: src/llama-cparams.cpp src/llama-batch.cpp (the ubatches' split) src/models/models.h
// port-of: src/models/qwen3moe.cpp src/models/qwen2moe.cpp src/models/olmoe.cpp src/models/phimoe.cpp
// port-of: src/models/xverse.cpp src/models/orion.cpp src/models/baichuan.cpp src/models/plamo.cpp src/models/seed-oss.cpp
// port-of: src/models/command-r.cpp src/models/talkie.cpp src/models/codeshell.cpp src/models/jais2.cpp src/models/falcon.cpp
// port-of: src/models/paddleocr.cpp src/models/lfm2moe.cpp src/models/ernie4-5-moe.cpp src/models/dbrx.cpp src/models/grok.cpp src/models/qwen3vlmoe.cpp src/models/deepseek.cpp src/models/dots1.cpp src/models/bailingmoe.cpp src/models/arctic.cpp src/models/hunyuan-moe.cpp src/models/cogvlm.cpp src/models/bienenelfe1.cpp src/models/grovemoe.cpp src/models/flint.cpp src/models/muse-glimmer.cpp src/models/exaone-moe.cpp src/models/maple.cpp src/models/qwen35moe.cpp src/models/bailingmoe2.cpp src/models/glm4-moe.cpp src/models/minimax-m2.cpp src/models/ricursive.cpp src/models/granite-swa.cpp src/models/openai-moe.cpp src/models/deci.cpp src/models/cohere2moe.cpp src/models/muse-spark.cpp src/models/beam.cpp src/models/llama4.cpp src/models/deepseek2.cpp src/models/deepseek2ocr.cpp src/models/mistral4.cpp src/models/qwen3next.cpp src/models/hy-v3.cpp src/models/domyn-edge.cpp src/models/maion-coder.cpp src/models/moshi.cpp src/models/pockettts.cpp src/models/laguna.cpp src/models/mellum.cpp src/models/mimo2.cpp src/models/qwen3tts.cpp src/models/zaya1.cpp src/models/zonos3.cpp src/models/clover-moe.cpp src/models/kimi-linear.cpp src/models/kimi-k3.cpp src/models/minimax-01.cpp src/models/deepseek32.cpp (its trunk: not the MTP head) src/models/glm-dsa.cpp (its trunk: not the MTP head) src/models/mistral-large4.cpp src/models/dots3note.cpp (its trunk: not the MTP head) src/models/hy-v4.cpp src/models/kimi-k31.cpp src/models/xing4-0.cpp (its trunk: not the MTP head) src/models/inkling2.cpp src/models/metis16.cpp src/models/minimax-m3.cpp src/models/glm5-next.cpp (its trunk: not the MTP head) src/models/qwen4exp.cpp (its trunk: not the MTP head) src/models/deepseek4.cpp (its trunk: not the MTP head) src/models/deepseek41.cpp src/models/bailingmoe3.cpp (its trunk: not the MTP head) src/models/nemotron-h-moe.cpp (its trunk: not the MTP head) src/models/dream.cpp src/models/llada.cpp src/models/llada-moe.cpp src/models/rnd1.cpp src/models/bert.cpp src/models/nomic-bert.cpp src/models/jina-bert-v2.cpp src/models/nomic-bert-moe.cpp src/models/jina-bert-v3.cpp src/models/neo-bert.cpp src/models/gemma-embedding.cpp src/models/gemma-embedding2.cpp (its text encoder: not its mmproj) src/models/arwkv7.cpp src/models/modern-bert.cpp (not a decision model's head; GEGLU alone)
import std;
import math;
import os;
import ffi;
import ggml from "../ggml";
import .model;
import .backend;
import .lora;
import .memory_recurrent;
import .weights;
namespace context;

let MAX_NODES = 8192;

// The graph's nodes: the LoRA adapters' products added (graph_max_nodes).
fn max_nodes() -> i64 { MAX_NODES + lora::n_nodes() }

struct Context {
    n_ctx: i64,                  // the cells of all the streams (llama_n_ctx)
    n_ctx_seq: i64,              // those of one stream: the context of a sequence (llama_n_ctx_seq)
    n_threads: i32 = 0,          // 0: llama::default_threads()
    n_threads_batch: i32 = 0,    // a ubatch of more than one token's (-tb); 0: n_threads
    cpu: llama::CpuParams = llama::CpuParams { .. },          // where and how they run (-C, --prio, --poll...)
    cpu_batch: llama::CpuParams = llama::CpuParams { .. },    // and those of the batch (-Cb...)
    type_k: i32 = 1,             // the cache's ggml types (-ctk, -ctv), f16 by default
    type_v: i32 = 1,
    kv_ctx: ggml::Ctx,
    kv_buf: ggml::Buffer,
    kv_ctx_cpu: ggml::Ctx,       // with the model offloaded in part: the cache of the layers left on the CPU
    kv_buf_cpu: ggml::Buffer,
    k: ggml::Tensor[..512],      // per attention layer: [n_embd_k_gqa, n_ctx], f16, stream after stream
    v: ggml::Tensor[..512],
    // a quantized cache's Hadamard rotations of each layer's K (with Q) and V (with the output), [n_rot, n_rot], f32
    rot_k: ggml::Tensor[..512],
    rot_v: ggml::Tensor[..512],
    n_rot_k: i64[2] = [0; 2],    // of the base cache and the sliding-window one's (llama_kv_cache's n_rot_k, n_rot_v)
    n_rot_v: i64[2] = [0; 2],
    r: ggml::Tensor[..512],      // per recurrent layer: its convolution's state, [n_embd_r, 1], f32
    s: ggml::Tensor[..512],      // and a gated delta net's, [n_embd_s, 1], f32
    p: ggml::Tensor[..512],      // qwen4exp's PLE layer: its convolution's history, [ple_conv_state, 1], f32
    // deepseek4 (llama_kv_cache_dsv4): per compressed layer its compressed keys (CSA's or HCA's),
    // the indexer's, its compressor's state (values and scores) and the indexer compressor's;
    // the compressed caches' cells per stream
    ds_ck: ggml::Tensor[..512],
    ds_crot: ggml::Tensor[..512],    // a quantized cache: the compressed caches' rotations, per layer
    ds_lk: ggml::Tensor[..512],
    ds_skv: ggml::Tensor[..512],
    ds_ssc: ggml::Tensor[..512],
    ds_lkv: ggml::Tensor[..512],
    ds_lsc: ggml::Tensor[..512],
    ds_csa_cells: i64 = 0,
    ds_hca_cells: i64 = 0,
    k_lid: ggml::Tensor[..512],  // DSA: per indexer layer its keys, [indexer_head_size, n_ctx], f16, in the cells of k
    lid_rot: ggml::Tensor,       // and their Hadamard rotation, [n_rot, n_rot], f32
    n_past: i64,                 // sequence 0's next position: its last + 1
    unified: bool = false,       // several sequences in one cache (kv_unified), each attending to its own
    swa_full: bool = false,      // the sliding-window layers' cache as large as the base one (--swa-full)
    op_offload: bool = true,     // ops on host tensors offloaded to the GPU (cparams.op_offload, --no-op-offload)
    rope_in: RopeOverrides,      // --rope-* and --yarn-*
    cp: RopeCparams,             // what the graphs' rope reads (resolve_rope)
                                 // cells' rows when fused_kv_rows; else each has a stream of its own
    fused_kv_rows: bool = true,  // resolved by init: the cache's device runs attention over rows
    fused_conv_2d_dw: bool = true,   // resolved by init: the layers' device runs the direct depthwise conv (qwen4exp's PLE)
    n_seq_max: i64 = 1,          // the sequences, and the tokens of a ubatch, that size
    n_outputs_max: i64 = 0,      // the most outputs of a ubatch (cparams.n_outputs_max), 0 for its every
                                 // token: only for measure's worst case
    n_ubatch: i64 = 512,         // the sliding-window layers' cache
    n_swa_cells: i64,            // that cache's cells in a stream, 0 without one
    n_enc: i64,
    galloc: ggml::Gallocr,
    sched: ggml::Sched,          // with the model offloaded: the GPU's and the CPU's backends, instead of galloc
    cpu_sched: bool = false,     // without a GPU, a scheduler over the CPU alone instead of galloc, for
                                 // an eval callback (sched_set_eval_callback) the program sets on it
    flash_attn: bool = true,     // cparams.flash_attn; with auto (flash_attn_auto), resolved by init
    flash_attn_auto: bool = true,
    attention_type: i64 = -1,    // llama_attention_type (--attention): -1 the model's, 0 causal, 1 non-causal
    v_trans: bool = false,       // the V cache transposed (llama_kv_cache's v_trans): flash attention
                                 // off from the start (not by -fa auto's probe)
    embeddings: bool = false,    // cparams.embeddings, pooling none: every token is output, and its
                                 // hidden state (t_embd) kept in embd_out with its logits
    pooling: Pooling = Pooling.None,   // cparams.pooling_type, resolved (resolve_pooling): with embeddings
                                 // and mean, cls or last, one row per sequence in embeddings_seq, no logits
    n_pool: i64 = 64,            // the pooled rows of a graph (llm_graph_n_pooled): max(64, the sequences
                                 // llama.cpp's context was given), so that the graph's shape is fixed
    enc_seqs: u64 = 0,           // t5: the sequences of the encoder's tokens (cross.seq_ids_enc), a bit each
    embd_enc: f32[>..],          // t5: the encoder's output, [n_embd, n_enc]
}

// With c.embeddings, the hidden states of the last decode's outputs, n_embd each.
var embd_out: f32[>..] = [];

// llama_pooling_type
enum Pooling { None, Mean, Cls, Last, Rank }

// The context's pooling (llama_context's constructor): the one asked for (-1
// for unspecified), else the model's, else none.
fn resolve_pooling(asked: i64, hp: model::HParams&) -> Pooling {
    let t = if asked >= 0 { asked } else if hp.pooling_type >= 0 { hp.pooling_type } else { 0 };
    return match t { 1 => Pooling.Mean, 2 => Pooling.Cls, 3 => Pooling.Last, 4 => Pooling.Rank, _ => Pooling.None };
}

// llm_graph_pools_spans: the pooling that makes one row per sequence.
fn pools(c: Context&) -> bool {
    return c.embeddings && c.pooling != Pooling.None;
}

// With pooling, each sequence's row of the last decode (embd_seq): embd_seq_n
// floats for each of the sequences whose bits embd_seq_has holds.
var embd_seq: f32[>..] = [];
var embd_seq_n = 0;
var embd_seq_has: u64 = 0;
// the last decode_seqs failed (llama_decode's error return): a model without memory, whose
// batch is encode's, given more than a ubatch
var decode_failed = false;

// llama_get_embeddings_seq: sequence s's row, empty if the last decode had none.
fn embeddings_seq(s: i64) -> const f32[:] {
    guard (embd_seq_has >> s as! u64) & 1 != 0 else { return embd_seq[..0]; }
    return embd_seq[s * embd_seq_n..(s + 1) * embd_seq_n];
}

// The flash attention nodes of the graph built last and their layers
// (llm_graph_result's fused nodes), for resolve_flash_attn's probe.
var fa_nodes: ggml::Tensor[>..] = [];
var fa_layers: i64[>..] = [];
var fa_rows: bool[>..] = [];         // over the cache's rows (flash_attn_ext_rows)
var dw_nodes: ggml::Tensor[>..] = [];   // the direct depthwise convs (LLM_FUSED_OP_CONV_2D_DW), and their layers
var dw_layers: i64[>..] = [];

// llama.cpp pads the context to 256 cells.
fn pad_to(n: i64, to: i64) -> i64 { (n + to - 1) / to * to }

// The widest values of a layer (n_embd_v_gqa_max), and whether they differ
// between layers (is_n_embd_v_gqa_variable): those of a layer without
// attention, 0, too.
fn n_embd_v_gqa_max(hp: model::HParams&) -> i64 {
    var w = model::n_embd_v_gqa(hp, 0);
    for il in hp.n_layer as i64 { w = max(w, model::n_embd_v_gqa(hp, il)); }
    return w;
}
fn n_embd_v_gqa_variable(hp: model::HParams&) -> bool {
    for il in hp.n_layer as i64 { if model::n_embd_v_gqa(hp, il) != model::n_embd_v_gqa(hp, 0) { return true; } }
    return false;
}

// The cache's tensors for n_ctx cells (padded, and split among the
// streams), made in c.kv_ctx without their data: llama_kv_cache's sizes.
fn make_cache(c: Context&, m: model::Model&, n_ctx: i64) {
    c.n_ctx = pad_to(n_ctx, 256);
    // without a unified cache, each sequence its stream: n_ctx split among them, each part padded
    n_stream = if !c.unified && c.n_seq_max > 1 { c.n_seq_max } else { 1 };
    c.n_ctx_seq = c.n_ctx;
    if n_stream > 1 {
        c.n_ctx_seq = pad_to(c.n_ctx / n_stream, 256);
        c.n_ctx = c.n_ctx_seq * n_stream;
    }
    let n_layer = m.hp.n_layer as i64;
    // the recurrent memory: a cell per sequence (llama_memory_recurrent's mem_size)
    rec_on = any_recurrent(m);
    rec::init(if rec_on { c.n_seq_max } else { 1 });
    c.kv_ctx = ggml::init((9 * n_layer + 1) * ggml::tensor_overhead(), true);
    c.kv_ctx_cpu = ggml::init((9 * n_layer + 1) * ggml::tensor_overhead(), true);
    // llama_kv_cache_iswa: the sliding-window layers keep their own cache, of the
    // cells their windows need, plus a ubatch's, padded to 256
    c.n_swa_cells = 0;
    if m.hp.swa_type != model::Swa.None && m.hp.arch != model::Arch.T5 {
        let n_seq = if c.unified { c.n_seq_max } else { 1 };
        c.n_swa_cells = pad_to(min(c.n_ctx_seq, m.hp.n_swa * n_seq + c.n_ubatch), 256);
        if c.swa_full {
            let who = if model::dsa_attention(m.hp) { "llama_kv_cache_dsa_iswa" } else { "llama_kv_cache_iswa" };
            write_stderr(str(who, ": using full-size SWA cache (ref: https://github.com/ggml-org/llama.cpp/pull/13194#issuecomment-2868343055)\n"));
            c.n_swa_cells = c.n_ctx_seq;
        }
    }
    for il in n_layer {
        // keys and values for attention, a state for a recurrent layer; falcon-h1's layers have both
        var k = ggml::NONE;
        var v = ggml::NONE;
        var r = ggml::NONE;
        var s = ggml::NONE;
        // a layer's cache on its device: the CPU for those not offloaded
        let kctx = if m.gpu >= 0 && il < m.i_gpu_start { c.kv_ctx_cpu } else { c.kv_ctx };
        if model::has_kv(m.hp, il) {
            let n_cells = n_stream * (if c.n_swa_cells > 0 && m.hp.is_swa[il] { c.n_swa_cells } else { c.n_ctx_seq });
            k = ggml::new_tensor_2d(kctx, c.type_k, model::n_embd_k_gqa(m.hp, il), n_cells);
            ggml::set_name(k, str("cache_k_l", il));
            // MLA: the values are a view of the keys
            // deepseek4's raw cache: keys only, the values the same (dsv4_make_k_only)
            if !model::is_mla(m.hp) && m.hp.arch != model::Arch.Deepseek4 && m.hp.arch != model::Arch.Deepseek41 {
                // transposed, every layer's as wide as the widest ([TAG_V_CACHE_VARIABLE])
                let n_embd_v = if c.v_trans { n_embd_v_gqa_max(m.hp) } else { model::n_embd_v_gqa(m.hp, il) };
                v = ggml::new_tensor_2d(kctx, c.type_v, n_embd_v, n_cells);
                ggml::set_name(v, str("cache_v_l", il));
            }
        }
        if m.hp.is_recr[il] {
            // a state per cell of the recurrent memory: one per sequence
            r = ggml::new_tensor_2d(kctx, ggml::TYPE_F32, model::n_embd_r(m.hp), rec::size);
            ggml::set_name(r, str("cache_r_l", il));
            if model::n_embd_s(m.hp) > 0 {
                s = ggml::new_tensor_2d(kctx, ggml::TYPE_F32, model::n_embd_s(m.hp), rec::size);
                ggml::set_name(s, str("cache_s_l", il));
            }
        }
        c.k.push(k);
        c.v.push(v);
        c.r.push(r);
        c.s.push(s);
        var p = ggml::NONE;
        if m.hp.is_recr[il] && model::ple_conv_state(m.hp) > 0 && m.hp.is_ple[il] {
            p = ggml::new_tensor_2d(kctx, ggml::TYPE_F32, model::ple_conv_state(m.hp), rec::size);
            ggml::set_name(p, str("cache_ple_r_l", il));
        }
        c.p.push(p);
        // deepseek4's compressed caches and compressor states, per sequence (never unified)
        var ck = ggml::NONE;
        var lk = ggml::NONE;
        var skv = ggml::NONE;
        var ssc = ggml::NONE;
        var lkv = ggml::NONE;
        var lsc = ggml::NONE;
        if m.hp.arch == model::Arch.Deepseek41 && m.hp.dsv41_kv_src[il] == il {
            let ns = c.n_seq_max;
            let d = m.hp.n_embd_head_k as i64;
            let row = d + m.hp.indexer_head_size;
            c.ds_csa_cells = pad_to(max(1, (c.n_ctx_seq + 1) / 2), 256);
            c.ds_hca_cells = pad_to(max(1, c.n_ctx_seq), 256);
            let ratio = m.hp.compress_ratios[il] as i64;
            ck = ggml::new_tensor_2d(kctx, c.type_k, row, ns * (if ratio == 2 { c.ds_csa_cells } else { c.ds_hca_cells }));
            skv = ggml::new_tensor_2d(kctx, ggml::TYPE_F32, d, ratio * ns);
            ssc = ggml::new_tensor_2d(kctx, ggml::TYPE_F32, d, ratio * ns);
        }
        if m.hp.arch == model::Arch.Deepseek4 {
            let ns = c.n_seq_max;
            let d = m.hp.n_embd_head_k as i64;
            c.ds_csa_cells = pad_to(max(1, (c.n_ctx_seq + 3) / 4), 256);
            c.ds_hca_cells = pad_to(max(1, (c.n_ctx_seq + 127) / 128), 256);
            let ratio = m.hp.compress_ratios[il];
            if ratio == 4 {
                let n_idx = m.hp.indexer_head_size as i64;
                // the compressed caches and the indexer's: K's type (llama_kv_cache_dsv4's sub-caches)
                ck = ggml::new_tensor_2d(kctx, c.type_k, d, ns * c.ds_csa_cells);
                lk = ggml::new_tensor_2d(kctx, c.type_k, n_idx, ns * c.ds_csa_cells);
                skv = ggml::new_tensor_2d(kctx, ggml::TYPE_F32, 2 * d, 8 * ns);
                ssc = ggml::new_tensor_2d(kctx, ggml::TYPE_F32, 2 * d, 8 * ns);
                lkv = ggml::new_tensor_2d(kctx, ggml::TYPE_F32, 2 * n_idx, 8 * ns);
                lsc = ggml::new_tensor_2d(kctx, ggml::TYPE_F32, 2 * n_idx, 8 * ns);
            } else if ratio == 128 {
                ck = ggml::new_tensor_2d(kctx, c.type_k, d, ns * c.ds_hca_cells);
                skv = ggml::new_tensor_2d(kctx, ggml::TYPE_F32, d, 128 * ns);
                ssc = ggml::new_tensor_2d(kctx, ggml::TYPE_F32, d, 128 * ns);
            }
        }
        c.ds_ck.push(ck);
        c.ds_lk.push(lk);
        c.ds_skv.push(skv);
        c.ds_ssc.push(ssc);
        c.ds_lkv.push(lkv);
        c.ds_lsc.push(lsc);
        // llama_kv_cache_dsa's indexer cache: one key per cell, the same cells
        var k_lid = ggml::NONE;
        if m.hp.indexer_top_k > 0 && m.hp.indexer_full[il] && !m.hp.is_recr[il] {
            // a k-pool indexer's rows: the token's parts and the pooled key side by side
            let n_row = m.hp.indexer_head_size * (if m.hp.indexer_kpool > 0 { m.hp.indexer_kpool_row } else { 1 });
            k_lid = ggml::new_tensor_2d(kctx, c.type_k, n_row, n_stream * c.n_ctx_seq);
            ggml::set_name(k_lid, str("cache_k_l", il));
        }
        c.k_lid.push(k_lid);
    }
    // the indexer keys' rotation (lid_k_hdmd): 64 doubled while it divides the head
    make_rotations(c, m);
    c.lid_rot = ggml::NONE;
    if m.hp.indexer_top_k > 0 && model::lid_k_hdmd(m.hp) {
        let n = lid_rot_size(m.hp.indexer_head_size);
        c.lid_rot = ggml::new_tensor_2d(c.kv_ctx, ggml::TYPE_F32, n, n);
        ggml::set_name(c.lid_rot, "cache_k_rot_l0");
    }
    kv_on = has_attn_cache(c, m);
}

// The indexer keys' rotation into its tensor (after the cache's buffers are cleared),
// and the quantized cache's
fn set_lid_rot(c: Context&) {
    var rot: f32[>..] = [];
    if c.lid_rot.p != 0 {
        gen_hadamard(ggml::ne(c.lid_rot, 0), rot);
        ggml::backend_set_f32(c.lid_rot, rot);
    }
    for t in c.rot_k { if t.p != 0 { gen_hadamard(ggml::ne(t, 0), rot); ggml::backend_set_f32(t, rot); } }
    for t in c.rot_v { if t.p != 0 { gen_hadamard(ggml::ne(t, 0), rot); ggml::backend_set_f32(t, rot); } }
    for t in c.ds_crot { if t.p != 0 { gen_hadamard(ggml::ne(t, 0), rot); ggml::backend_set_f32(t, rot); } }
}

// llama_kv_cache's attention rotation, for the base cache and the sliding-window
// layers' own: with a quantized K (V), a Walsh-Hadamard rotation of each head's
// keys and queries (values and output) in blocks of n_rot, 64 doubled while it
// divides the heads (64 for V), when every layer's heads are of one size, a
// multiple of 64; not with LLAMA_ATTN_ROT_DISABLE.
fn make_rotations(c: Context&, m: model::Model&) {
    let hp .= m.hp;
    let n_layer = hp.n_layer as i64;
    c.rot_k.clear();
    c.rot_v.clear();
    for il in n_layer { c.rot_k.push(ggml::NONE); c.rot_v.push(ggml::NONE); }
    var env_v: u8[>..] = [];
    var disable = false;
    if env("LLAMA_ATTN_ROT_DISABLE", env_v) {
        let v, ok = parse_int(env_v);        // atoi: a number, else 0
        disable = ok && v != 0;
    }
    // (llama.cpp's info line: "attention rotation force disabled (LLAMA_ATTN_ROT_DISABLE)")
    let mla = model::is_mla(hp);
    for g in 2 {
        // the layers of this cache: the sliding-window ones in the second when they have their own
        let swa = g == 1;
        guard !swa || c.n_swa_cells > 0 else { c.n_rot_k[g] = 0; c.n_rot_v[g] = 0; continue; }
        var head_k_all = 0;
        var head_v_all = 0;
        var any = false;
        for il in n_layer {
            guard model::has_kv(hp, il) && hp.kv_source[il] == il && (c.n_swa_cells > 0 && hp.is_swa[il]) == swa else { continue; }
            any = true;
            let hk = model::head_k(hp, il);
            if head_k_all == 0 { head_k_all = hk; } else if head_k_all > 0 && head_k_all != hk { head_k_all = -1; }
            if !mla {
                let hv = model::head_v(hp, il);
                if head_v_all == 0 { head_v_all = hv; } else if head_v_all > 0 && head_v_all != hv { head_v_all = -1; }
            }
        }
        var n_rot_k = 0;
        var n_rot_v = 0;
        if any && !disable {
            if head_k_all > 0 && ggml::is_quantized(c.type_k) && hp.n_embd_head_k % 64 == 0 {
                n_rot_k = 64;
                while head_k_all % (2 * n_rot_k) == 0 { n_rot_k *= 2; }
            }
            if head_v_all > 0 && ggml::is_quantized(c.type_v) && hp.n_embd_head_v % 64 == 0 { n_rot_v = 64; }
        }
        c.n_rot_k[g] = n_rot_k;
        c.n_rot_v[g] = n_rot_v;
        for il in n_layer {
            guard model::has_kv(hp, il) && hp.kv_source[il] == il && (c.n_swa_cells > 0 && hp.is_swa[il]) == swa else { continue; }
            let kctx = if m.gpu >= 0 && il < m.i_gpu_start { c.kv_ctx_cpu } else { c.kv_ctx };
            if n_rot_k > 0 && c.k[il].p != 0 {
                c.rot_k[il] = ggml::new_tensor_2d(kctx, ggml::TYPE_F32, n_rot_k, n_rot_k);
                ggml::set_name(c.rot_k[il], str("cache_k_rot_l", il));
            }
            if n_rot_v > 0 && c.v[il].p != 0 {
                c.rot_v[il] = ggml::new_tensor_2d(kctx, ggml::TYPE_F32, n_rot_v, n_rot_v);
                ggml::set_name(c.rot_v[il], str("cache_v_rot_l", il));
            }
        }
    }
    // deepseek4's compressed caches (CSA, HCA: llama_kv_cache_dsv4's sub-caches), each its own, of its rows' size
    c.ds_crot.clear();
    for il in n_layer {
        var rot = ggml::NONE;
        if c.ds_ck[il].p != 0 && !disable && ggml::is_quantized(c.type_k) && hp.n_embd_head_k % 64 == 0 {
            let n = lid_rot_size(ggml::ne(c.ds_ck[il], 0));
            let kctx = if m.gpu >= 0 && il < m.i_gpu_start { c.kv_ctx_cpu } else { c.kv_ctx };
            rot = ggml::new_tensor_2d(kctx, ggml::TYPE_F32, n, n);
            ggml::set_name(rot, str("cache_ck_rot_l", il));
        }
        c.ds_crot.push(rot);
    }
}

// llama_mul_mat_hadamard: cur rotated in blocks of the rotation's size
fn mul_mat_hadamard(ctx: ggml::Ctx, cur: ggml::Tensor, rot: ggml::Tensor) -> ggml::Tensor {
    let n = ggml::ne(rot, 0);
    var res = if !ggml::is_contiguous(cur) { ggml::cont_2d(ctx, cur, n, ggml::nelements(cur) / n) }
              else { ggml::reshape_2d(ctx, cur, n, ggml::nelements(cur) / n) };
    res = ggml::mul_mat(ctx, rot, res);
    ggml::mul_mat_set_hint(res, ggml::HINT_SRC0_IS_HADAMARD);
    return ggml::reshape_4d(ctx, res, ggml::ne(cur, 0), ggml::ne(cur, 1), ggml::ne(cur, 2), ggml::ne(cur, 3));
}

fn lid_rot_size(head: i64) -> i64 {
    var n: i64 = 64;
    while head % (2 * n) == 0 { n *= 2; }
    return n;
}

// The orthonormal Walsh-Hadamard matrix of size n (ggml_gen_hadamard).
fn gen_hadamard(n: i64, data: f32[>..]&) {
    data.clear();
    data.resize(n * n, 0.0);
    let nf: f32 = n;
    data[0] = (1.0 / sqrt(nf) as f64) as f32;
    var s: i64 = 1;
    while s < n {
        for i in s {
            for j in s {
                let val = data[i * n + j];
                data[(i + s) * n + j] = val;
                data[i * n + j + s] = val;
                data[(i + s) * n + j + s] = -val;
            }
        }
        s *= 2;
    }
}

// The cache's tensors made again with V transposed, after auto flash
// attention resolved to disabled (sched_reserve's recreate of the memory,
// still empty, llama.cpp 8f3abefc7): without flash attention V laid out for
// it costs a transpose per layer and token. Their buffers are the caller's;
// quiet: no warning (measure's, which common_fit_params' logs keep quiet).
fn remake_cache_v_trans(c: Context&, m: model::Model&, quiet: bool) {
    ggml::free(c.kv_ctx);
    ggml::free(c.kv_ctx_cpu);
    c.k.clear();
    c.v.clear();
    c.r.clear();
    c.s.clear();
    c.p.clear();
    c.ds_ck.clear();
    c.ds_lk.clear();
    c.ds_skv.clear();
    c.ds_ssc.clear();
    c.ds_lkv.clear();
    c.ds_lsc.clear();
    c.k_lid.clear();
    c.v_trans = true;
    make_cache(c, m, c.n_ctx);
    if !quiet { warn_v_padding(c, m); }
}

// llama_kv_cache's warning, the sliding-window layers' cache's too
fn warn_v_padding(c: Context&, m: model::Model&) {
    var has_v = false;
    for t in c.v { if t.p != 0 { has_v = true; } }
    if c.v_trans && has_v && n_embd_v_gqa_variable(m.hp) {
        for _ in (if c.n_swa_cells > 0 { 2 } else { 1 }) {
            write_stderr(str("llama_kv_cache: the V embeddings have different sizes across layers and FA is not enabled - padding V cache to ",
                             n_embd_v_gqa_max(m.hp), "\n"));
        }
    }
}

fn hy4_needs_unified(c: Context&, m: model::Model&) -> bool {
    return m.hp.arch == model::Arch.HyV4Flash && !c.unified && c.n_seq_max > 1;
}

// llama_init_from_model's checks of the cache's types, false (after its
// error) when it makes no context: MLA's one cache needs K's type for V;
// a quantized V needs flash attention (auto turns it on); a quantized
// type's block must divide the heads it stores.
fn init_checks(c: Context&, m: model::Model&, warn: bool = true) -> bool {
    let hp .= m.hp;
    // grok: no flash attention, before the checks that need it (fit's measures write no warnings)
    if hp.arch == model::Arch.Grok && (c.flash_attn || c.flash_attn_auto) {
        if warn { write_stderr("llama_init_from_model: flash_attn is not compatible with Grok - forcing off\n"); }
        c.flash_attn = false;
        c.flash_attn_auto = false;
        c.v_trans = true;
    }
    let tk = ffi::cstr(ggml::type_name(c.type_k));
    let tv = ffi::cstr(ggml::type_name(c.type_v));
    if (model::is_mla(hp) || hp.arch == model::Arch.Deepseek4 || hp.arch == model::Arch.Deepseek41) && c.type_k != c.type_v {
        write_stderr(str("llama_init_from_model: model does not support different K (", tk, ") and V (", tv, ") cache types\n"));
        return false;
    }
    if ggml::is_quantized(c.type_v) && !(c.flash_attn && !c.flash_attn_auto) {
        if c.flash_attn_auto {
            // (with llama.cpp's info line "enabling flash_attn since it is required for quantized V cache")
            c.flash_attn = true;
            c.flash_attn_auto = false;
            c.v_trans = false;
        } else {
            write_stderr("llama_init_from_model: quantized V cache requires flash_attn to be enabled\n");
            return false;
        }
    }
    let fa_on = c.flash_attn || c.flash_attn_auto;
    if fa_on && ggml::is_quantized(c.type_k) {
        let bs = ggml::blck_size(c.type_k);
        for il in hp.n_layer as i64 {
            if model::head_k(hp, il) % bs != 0 {
                write_stderr(str("llama_init_from_model: K cache type ", tk, " with block size ", bs, " does not divide n_embd_head_k=", model::head_k(hp, il), "\n"));
                return false;
            }
        }
    }
    if fa_on && ggml::is_quantized(c.type_v) {
        let bs = ggml::blck_size(c.type_v);
        for il in hp.n_layer as i64 {
            if model::head_v(hp, il) % bs != 0 {
                write_stderr(str("llama_init_from_model: V cache type ", tv, " with block size ", bs, " does not divide n_embd_head_v=", model::head_v(hp, il), "\n"));
                return false;
            }
        }
    }
    return true;
}

// n_ctx 0: the model's trained context (llama_context's default).
// llama_context's rope settings (cparams): the overrides over the model's, the scaling
// type's consequences and YaRN's attention factor (get_yarn_attn_factor).
fn resolve_rope(c: Context&, m: model::Model&) {
    let hp .= m.hp;
    let o = c.rope_in;
    var cp = RopeCparams { .. };
    cp.ext_factor = if o.ext_factor >= 0.0 { o.ext_factor } else { hp.yarn_ext_factor };
    cp.attn_factor = if o.attn_factor >= 0.0 { o.attn_factor } else { hp.yarn_attn_factor };
    cp.beta_fast = if o.beta_fast >= 0.0 { o.beta_fast } else { hp.yarn_beta_fast };
    cp.beta_slow = if o.beta_slow >= 0.0 { o.beta_slow } else { hp.yarn_beta_slow };
    cp.freq_base = if o.freq_base == 0.0 { hp.rope_freq_base_train } else { o.freq_base };
    cp.freq_scale = if o.freq_scale == 0.0 { hp.rope_freq_scale_train } else { o.freq_scale };
    cp.n_ctx_orig = if o.orig_ctx != 0 { o.orig_ctx } else if hp.n_ctx_orig_yarn != 0 { hp.n_ctx_orig_yarn as i64 } else { hp.n_ctx_train as i64 };
    let train = if hp.rope_scaling_yarn { RopeScaling.Yarn } else if hp.rope_scaling_none { RopeScaling.None }
                else if hp.rope_scaling_longrope { RopeScaling.LongRope } else { RopeScaling.Linear };
    let scaling = if o.scaling == RopeScaling.Unspecified { train } else { o.scaling };
    if scaling == RopeScaling.None { cp.freq_scale = 1.0; }    // never scale if the scaling type is none
    if cp.ext_factor < 0.0 { cp.ext_factor = if scaling == RopeScaling.Yarn { 1.0 } else { 0.0 }; }
    cp.attn_factor = yarn_attn_factor(m, cp, train, scaling);
    if cp.ext_factor != 0.0 {
        // ggml's rope scales by this factor with YaRN on; cancel it
        let factor: f32 = 1.0 / cp.freq_scale;
        cp.attn_factor *= 1.0 / (1.0 + 0.1 * log(factor));
    }
    cp.attn_factor *= hp.rope_attn_factor;
    c.cp = cp;
}

// llama_init_from_model, once the context is made: a custom YaRN scaling re-adjusts the
// model's n_ctx_train (the next contexts' default size)
fn adjust_yarn_ctx(c: Context&, m: model::Model&) {
    let train = m.hp.rope_scaling_yarn;
    let scaling = if c.rope_in.scaling == RopeScaling.Unspecified { train } else { c.rope_in.scaling == RopeScaling.Yarn };
    if scaling && c.cp.freq_scale != m.hp.rope_freq_scale_train {
        m.hp.n_ctx_train = (c.cp.n_ctx_orig as f32 / c.cp.freq_scale) as! u32;
    }
}

// llama_model::get_yarn_attn_factor, with deepseek2's and olmo2's own
fn yarn_attn_factor(m: model::Model&, cp: RopeCparams, train: RopeScaling, scaling: RopeScaling) -> f32 {
    let hp .= m.hp;
    guard cp.ext_factor != 0.0 else { return cp.attn_factor; }
    // [TAG_DEEPSEEK2_YARN_LOG_MUL_FIX]: mscale == mscale_all_dim, the magnitude cancels out to 1
    if hp.arch == model::Arch.Deepseek2 && hp.rope_yarn_log_mul != 0.0 && hp.rope_yarn_log_mul != 1.0 { return 1.0; }
    // old OLMo 3 converters stored the final YaRN magnitude in rope.scaling.attn_factor
    if hp.arch == model::Arch.Olmo2 && hp.rope_attn_factor != 1.0 && train == RopeScaling.Yarn && scaling == RopeScaling.Yarn {
        var buf: u8[64] = [0; 64];
        let n = llama::fmt_f(buf[..], 0, 4, hp.rope_attn_factor);
        write_stderr(str("get_yarn_attn_factor: applying legacy rope.scaling.attn_factor = ", buf[..n], " as the final YaRN magnitude\n"));
        return 1.0;
    }
    fn get_mscale(scale: f32, mscale: f32) -> f32 { if scale <= 1.0 { 1.0 } else { 0.1 * mscale * log(scale) + 1.0 } }
    let factor: f32 = 1.0 / cp.freq_scale;
    // ref: https://github.com/huggingface/transformers/blob/6d00f6b0a5679c36510f203e4226e36f517c3032/src/transformers/modeling_rope_utils.py#L336-L348
    // (mscale assumed 1)
    if hp.rope_yarn_log_mul != 0.0 { return get_mscale(factor, 1.0) / get_mscale(factor, hp.rope_yarn_log_mul); }
    return get_mscale(factor, 1.0);
}

fn init(c: Context&, m: model::Model&, n_ctx: i64) {
    resolve_rope(c, m);
    // llama_context: the Hy4 flash pools gather their members from a single KV stream
    if hy4_needs_unified(c, m) {
        write_stderr("llama_context: hy_v4_flash needs a unified KV cache, the sequences share n_ctx\n");
        c.unified = true;
    }
    // llama_init_from_model
    if m.hp.arch == model::Arch.Grok && (c.flash_attn || c.flash_attn_auto) {
        write_stderr("llama_init_from_model: flash_attn is not compatible with Grok - forcing off\n");
        c.flash_attn = false;
        c.flash_attn_auto = false;
        c.v_trans = true;
    }
    make_cache(c, m, if n_ctx > 0 { n_ctx } else { m.hp.n_ctx_train as i64 });
    warn_v_padding(c, m);
    if c.n_threads <= 0 { c.n_threads = llama::default_threads(); }
    if c.n_threads_batch <= 0 { c.n_threads_batch = c.n_threads; }
    // common_threadpools::init: the batch's own pool when it differs, the other paused then
    let own_batch = !llama::same_pool(c.cpu, c.n_threads, c.cpu_batch, c.n_threads_batch);
    let cb = c.cpu_batch;
    m.threadpool_batch = llama::batch_threadpool(if own_batch { c.n_threads_batch } else { 0 }, cb.mask[..],
                                                 if cb.strict { 1 } else { 0 }, cb.prio, cb.poll, m.threadpool_batch);
    let cm = c.cpu;
    m.threadpool = llama::use_threadpool(m.backend, c.n_threads, cm.mask[..], if cm.strict { 1 } else { 0 }, cm.prio, cm.poll,
                                         if own_batch { 1 } else { 0 }, m.threadpool);
    drop_graph();
    if m.gpu >= 0 {
        // the cache of the offloaded layers on the GPU (offload_kqv); the
        // graphs scheduled over the GPU and the CPU, as llama_context does
        let n_layer = m.hp.n_layer as i64;
        if m.i_gpu_start < n_layer { c.kv_buf = ggml::backend_alloc_ctx_tensors_from_buft(c.kv_ctx, m.gpu_buft); }
        if m.i_gpu_start > 0 {
            c.kv_buf_cpu = ggml::backend_alloc_ctx_tensors(c.kv_ctx_cpu, m.backend);
            ggml::backend_buffer_clear(c.kv_buf_cpu, 0);
        }
        let cpu_buft = if m.host_buft.p != 0 { m.host_buft } else { ggml::backend_get_default_buffer_type(m.backend) };
        c.sched = llama::sched_new(m.gpu_backend, m.backend, m.gpu_buft, cpu_buft, max_nodes(), c.op_offload);
        // resolve_fused_ops: a device without attention over rows attends to the
        // whole unified cache with a dense mask
        // (any layer on the GPU then decides it)
        let fa_auto = c.flash_attn_auto;
        resolve_fused_attn(c, m, false);
        if fa_auto && !c.flash_attn && !c.v_trans {
            if c.kv_buf.p != 0 { ggml::backend_buffer_free(c.kv_buf); c.kv_buf = ggml::Buffer { p: 0 }; }
            if c.kv_buf_cpu.p != 0 { ggml::backend_buffer_free(c.kv_buf_cpu); c.kv_buf_cpu = ggml::Buffer { p: 0 }; }
            remake_cache_v_trans(c, m, false);
            if m.i_gpu_start < n_layer { c.kv_buf = ggml::backend_alloc_ctx_tensors_from_buft(c.kv_ctx, m.gpu_buft); }
            if m.i_gpu_start > 0 {
                c.kv_buf_cpu = ggml::backend_alloc_ctx_tensors(c.kv_ctx_cpu, m.backend);
                ggml::backend_buffer_clear(c.kv_buf_cpu, 0);
            }
        }
    } else {
        c.kv_buf = ggml::backend_alloc_ctx_tensors(c.kv_ctx, m.backend);
        // the CPU alone: the probe of attention over rows passes
        c.fused_kv_rows = auto_fkvr(c, m);
        if c.cpu_sched { c.sched = llama::sched_new_cpu(m.backend, max_nodes()); } else { c.galloc = ggml::gallocr_new(m.backend); }
    }
    if c.kv_buf.p != 0 { ggml::backend_buffer_clear(c.kv_buf, 0); }
    // attention over the cache's rows is flash attention's
    if !c.flash_attn { c.fused_kv_rows = false; }
    set_lid_rot(c);
    c.n_past = 0;
    rec::clear();
    cell_pos.clear();
    let n_cells = c.n_ctx + n_stream * c.n_swa_cells;
    cell_pos.resize(n_cells, -1);
    cell_seqs.clear();
    cell_seqs.resize(n_cells, 0);
    cell_shift.clear();
    cell_shift.resize(n_cells, 0);
    cell_tok.clear();
    cell_tok.resize(n_cells, -1);
    cell_x.clear();
    cell_x.resize(n_cells, 0);
    cell_y.clear();
    cell_y.resize(n_cells, 0);
    has_shift = false;
    caches.clear();
    for st in n_stream {
        let row0 = st * c.n_ctx_seq;
        // moshi: every layer attends to the same window, masked by the one cache
        let swa = if m.hp.arch == model::Arch.Moshi { m.hp.n_swa } else { 0 };
        caches.push(Cache { lo: row0, row0: row0, size: c.n_ctx_seq, swa: swa, chunked: false, strm: st, head: 0, n_used: 0 });
    }
    if c.n_swa_cells > 0 {
        for st in n_stream {
            let row0 = st * c.n_swa_cells;
            caches.push(Cache { lo: c.n_ctx + row0, row0: row0, size: c.n_swa_cells, swa: m.hp.n_swa, chunked: m.hp.swa_type == model::Swa.Chunked,
                                 strm: st, head: 0, n_used: 0 });
        }
    }
    reserve(c, m);
    adjust_yarn_ctx(c, m);
}

// resolve_fused_ops for flash attention: with -fa auto, its probe over the
// whole cache with a dense mask; then, for a unified cache, flash attention
// over the cache's rows (off without flash attention), its probe. Each
// turns its op off for the context when one of its nodes goes to another
// device than its layer's.
fn resolve_fused_attn(c: Context&, m: model::Model&, quiet: bool) {
    c.fused_kv_rows = false;
    if c.flash_attn_auto {
        c.flash_attn = resolve_probe(c, m, quiet, Probe.Fa);
        c.flash_attn_auto = false;
    }
    if auto_fkvr(c, m) {
        c.fused_kv_rows = c.flash_attn;
        if c.fused_kv_rows { c.fused_kv_rows = resolve_probe(c, m, quiet, Probe.FaRows); }
    }
    // only the PLE conv uses the direct depthwise conv; without it, im2col and a product
    if m.hp.ple_conv_kernel > 0 { c.fused_conv_2d_dw = resolve_probe(c, m, quiet, Probe.ConvDw); }
}

// cparams.auto_fkvr: a unified cache attends to the cells of each sequence
// only; the k-pool (QSA) selection attends through row lists whenever the
// cache has a single stream
fn auto_fkvr(c: Context&, m: model::Model&) -> bool {
    return c.unified || (m.hp.indexer_kpool > 0 && c.n_seq_max == 1);
}

// llama_uses_kv_rows: whether the attention of a unified cache reads the
// rows of each sequence's cells (kv_rows_active: its graph's flash
// attention is the fused one over rows), so that sequences can share cells.
fn uses_kv_rows(c: Context&, m: model::Model&) -> bool {
    return c.unified && c.fused_kv_rows && c.flash_attn && has_attn_cache(c, m) && reads_rows(m);
}

// Whether a model's attention reads a unified cache's rows: not T5's, nor
// DSA's (a mask over the cells, llm_graph_input_attn_k_dsa), nor MLA's (the
// K-only cache's input, llm_graph_input_attn_k, has a dense mask), nor
// inkling2's (a bias per cell), in every graph, the reserved ones too.
fn reads_rows(m: model::Model&) -> bool {
    return m.hp.arch != model::Arch.T5 && m.hp.indexer_top_k == 0 && !model::is_mla(m.hp) && m.hp.arch != model::Arch.Inkling2;
}

// The fused ops resolve_probe checks: flash attention over the whole
// cache, over its rows, and the direct depthwise conv.
enum Probe { Fa, FaRows, ConvDw }

// A probe (resolve_fused_ops' resolve): a graph of one token per sequence
// over the whole cache, over its rows or not, split by the scheduler; false
// if one of the op's nodes goes to another device than its layer's
// (model.dev_layer), with llama.cpp's warnings (none when quiet).
fn resolve_probe(c: Context&, m: model::Model&, quiet: bool, op: Probe) -> bool {
    let probe_name = match op { Fa => "Flash Attention", FaRows => "Flash Attention over K/V rows", ConvDw => "direct depthwise conv" };
    let n_seqs = c.n_seq_max;
    let rows = op == Probe.FaRows;
    // the probe of an op other than flash attention: with flash attention over rows as resolved
    // llama-embed, t5encoder: their graph without the cache, the batch's keys padded to 256
    let no_cache = model::cache_unread(m);
    let use_rows = (if op == Probe.ConvDw { c.fused_kv_rows } else { rows }) && reads_rows(m) && !no_cache;
    let sh = Shape {
        n_tokens: n_seqs,
        n_outputs: n_seqs,
        n_kv: if no_cache { pad_to(n_seqs, 256) } else { c.n_ctx_seq },
        n_kv_swa: c.n_swa_cells,
        // a unified cache without its rows: one stream, one dense mask
        n_slices: if use_rows || !c.unified { n_seqs } else { 1 },
        n_rows: if use_rows { c.n_ctx } else { 0 },
        n_rows_swa: if use_rows { c.n_swa_cells } else { 0 },
        n_enc: 0,
        n_stream: if c.unified { 1 } else { n_seqs },
        s0: 0,
        n_slice_outputs: if prune_shared(m.hp) { 1 } else { 0 },
        embd: false,
        rs_z: 0,
        rs_n: rec::size,
        n_seqs: if rec_on { n_seqs } else { 1 },
        msa_n_ps: msa_positions(c, m),
        kp_n_pool: if m.hp.indexer_kpool > 0 { kp_pad(c.n_ctx_seq / m.hp.indexer_kpool * n_seqs) } else { 0 },
        kp_n_new: if m.hp.indexer_kpool > 0 { max(c.n_ctx_seq / m.hp.indexer_kpool * n_seqs, 1) } else { 0 },
        kp_n_group: kp_sel_group(c, m, n_seqs, n_seqs),
        no_cache: no_cache,
    };
    kept_slice_outputs = sh.n_slice_outputs;
    build_graph(c, m, sh, false, false, true);
    var name_layer: u8[>..] = [];
    var name_fa: u8[>..] = [];
    var mismatch = false;
    let nodes = if op == Probe.ConvDw { dw_nodes[..] } else { fa_nodes[..] };
    for t, k in nodes {
        guard op == Probe.ConvDw || fa_rows[k] == rows else { continue; }
        let il = if op == Probe.ConvDw { dw_layers[k] } else { fa_layers[k] };
        let on_gpu_fa = ggml::sched_get_tensor_backend(c.sched, t).p == m.gpu_backend.p;
        let on_gpu_layer = m.gpu >= 0 && il >= m.i_gpu_start && il - m.i_gpu_start < m.n_gpu_layers;
        guard on_gpu_fa != on_gpu_layer else { continue; }
        var gpu_name: u8[>..] = [];
        ffi::cstr(ggml::dev_name(ggml::dev_get(m.gpu)), gpu_name);
        name_layer.append(if on_gpu_layer { gpu_name[..] } else { "CPU" });
        name_fa.append(if on_gpu_fa { gpu_name[..] } else { "CPU" });
        if !quiet {
            write_stderr(str("resolve_fused_ops: layer ", il, " is assigned to device ", name_layer, " but ", probe_name,
                             " is assigned to device ", name_fa, " (usually due to missing support)\n"));
        }
        mismatch = true;
        break;
    }
    drop_graph();
    if mismatch && !quiet { write_stderr(str("resolve_fused_ops: ", probe_name, " not supported, set to disabled\n")); }
    return !mismatch;
}

// llama_free: the cache's buffers, the graphs' allocator and the control
// vector, so that the program can make another context (a new Context: init
// fills its arrays).
fn free(c: Context&) {
    drop_graph();
    for b in cvec_bufs { ggml::backend_buffer_free(b); }
    for x in cvec_ctxs { ggml::free(x); }
    cvec_bufs.clear();
    cvec_ctxs.clear();
    cvec_t.clear();
    cvec_start = -1;
    cvec_end = -1;
    if c.sched.p != 0 { ggml::sched_free(c.sched); }
    if c.galloc.p != 0 { ggml::gallocr_free(c.galloc); }
    if c.kv_buf.p != 0 { ggml::backend_buffer_free(c.kv_buf); }
    if c.kv_buf_cpu.p != 0 { ggml::backend_buffer_free(c.kv_buf_cpu); }
    ggml::free(c.kv_ctx);
    ggml::free(c.kv_ctx_cpu);
    c = Context { .. };
}

// The memory of a model and a context, as llama_get_memory_breakdown gives
// it with no_alloc and common/fit sums it by device: the weights, the cache
// and the compute buffers on the GPU, and in host memory (CPU_REPACK's are
// neither, as llama.cpp's --fit counts them).
struct Memory {
    gpu_model: i64 = 0,
    gpu_context: i64 = 0,
    gpu_compute: i64 = 0,
    host_model: i64 = 0,
    host_context: i64 = 0,
    host_compute: i64 = 0,
}

// The memory a context like `like` (its sequences, whether unified, its
// ubatch and outputs) of n_ctx cells would take with the model, measured as
// llama_context measures it with no_alloc: the cache, and the compute
// buffers of its worst-case graph (graph_reserve: a ubatch of n_ubatch
// tokens over every sequence, over the whole cache; a unified cache's rows
// are all its cells), on each backend of the scheduler. Nothing is
// allocated. Before init: it makes the streams.
fn measure(like: Context&, m: model::Model&, n_ctx: i64) -> Memory {
    var t = Context { type_k: like.type_k, type_v: like.type_v, unified: like.unified, swa_full: like.swa_full,
                     op_offload: like.op_offload,
                     rope_in: like.rope_in, n_seq_max: like.n_seq_max, n_outputs_max: like.n_outputs_max,
                     n_ubatch: like.n_ubatch, flash_attn: like.flash_attn, flash_attn_auto: like.flash_attn_auto,
                     v_trans: like.v_trans, embeddings: like.embeddings, .. };
    resolve_rope(t, m);
    // llama_context and llama_init_from_model (init writes their warnings): one stream for
    // hy_v4_flash, no flash attention for Grok
    if hy4_needs_unified(t, m) { t.unified = true; }
    if m.hp.arch == model::Arch.Grok {
        t.flash_attn = false;
        t.flash_attn_auto = false;
        t.v_trans = true;
    }
    make_cache(t, m, n_ctx);
    var mem = Memory { gpu_model: m.gpu_weight_bytes, host_model: m.host_weight_bytes };
    let n_layer = m.hp.n_layer as i64;
    let cpu_buft = ggml::backend_get_default_buffer_type(m.backend);
    var dummy = ggml::Buffer { p: 0 };
    var dummy_cpu = ggml::Buffer { p: 0 };
    if m.gpu >= 0 {
        if m.i_gpu_start < n_layer { dummy = llama::dummy_alloc(t.kv_ctx, m.gpu_buft, mem.gpu_context); }
        if m.i_gpu_start > 0 { dummy_cpu = llama::dummy_alloc(t.kv_ctx_cpu, cpu_buft, mem.host_context); }
        t.sched = llama::sched_new(m.gpu_backend, m.backend, m.gpu_buft, if m.host_buft.p != 0 { m.host_buft } else { cpu_buft }, max_nodes(),
                                   t.op_offload);
        let fa_auto = t.flash_attn_auto;
        resolve_fused_attn(t, m, true);
        if fa_auto && !t.flash_attn && !t.v_trans {
            if dummy.p != 0 { ggml::backend_buffer_free(dummy); dummy = ggml::Buffer { p: 0 }; }
            if dummy_cpu.p != 0 { ggml::backend_buffer_free(dummy_cpu); dummy_cpu = ggml::Buffer { p: 0 }; }
            remake_cache_v_trans(t, m, true);
            if m.i_gpu_start < n_layer { dummy = llama::dummy_alloc(t.kv_ctx, m.gpu_buft, mem.gpu_context); }
            if m.i_gpu_start > 0 { dummy_cpu = llama::dummy_alloc(t.kv_ctx_cpu, cpu_buft, mem.host_context); }
        }
    } else {
        dummy = llama::dummy_alloc(t.kv_ctx, cpu_buft, mem.host_context);
        t.galloc = ggml::gallocr_new(m.backend);
        t.fused_kv_rows = t.flash_attn && auto_fkvr(t, m);
    }
    let sh = worst_shape(t, m, false);
    kept_slice_outputs = sh.n_slice_outputs;
    let compute = build_graph(t, m, sh, false, true);
    // the scheduler's: the GPU's buffer, and the CPU's, in host memory
    if t.sched.p != 0 {
        mem.gpu_compute = measured_sizes[0];
        mem.host_compute = measured_sizes[1];
    } else {
        mem.host_compute = compute;
    }
    drop_graph();
    if t.sched.p != 0 { ggml::sched_free(t.sched); }
    if t.galloc.p != 0 { ggml::gallocr_free(t.galloc); }
    if dummy.p != 0 { ggml::backend_buffer_free(dummy); }
    if dummy_cpu.p != 0 { ggml::backend_buffer_free(dummy_cpu); }
    ggml::free(t.kv_ctx);
    ggml::free(t.kv_ctx_cpu);
    // llama_init_from_model's, as for the context measured
    adjust_yarn_ctx(t, m);
    return mem;
}

// The memory of the context and its model as common_memory_breakdown_rows
// gives it (llama_context::memory_breakdown): the GPU's row, the host's, and
// the other buffer types' (CPU_REPACK's weights), with the bytes of the
// weights, of the cache and of the compute buffers on each.
enum MemKind { Device, Host, BufferType }
struct MemRow { kind: MemKind, name: u8[..64], total: i64 = 0, free: i64 = 0, model: i64 = 0, context: i64 = 0, compute: i64 = 0 }

fn memory_rows(c: Context&, m: model::Model&, rows: MemRow[>..]&) {
    rows.clear();
    var dev = MemRow { kind: MemKind.Device, name: [] };
    var host = MemRow { kind: MemKind.Host, name: [] };
    host.name.append("Host");
    host.model = m.host_weight_bytes;
    dev.model = m.gpu_weight_bytes;
    fn on_gpu(buf: ggml::Buffer) -> bool { m.gpu >= 0 && ggml::backend_buffer_get_type(buf).p == m.gpu_buft.p }
    for buf in [c.kv_buf, c.kv_buf_cpu] {
        guard buf.p != 0 else { continue; }
        if on_gpu(buf) { dev.context += ggml::backend_buffer_get_size(buf); } else { host.context += ggml::backend_buffer_get_size(buf); }
    }
    if c.sched.p != 0 {
        dev.compute = ggml::sched_get_buffer_size(c.sched, m.gpu_backend);
        host.compute = ggml::sched_get_buffer_size(c.sched, m.backend);
    } else if c.galloc.p != 0 {
        host.compute = ggml::gallocr_get_buffer_size(c.galloc, 0);
    }
    if m.gpu >= 0 {
        let gd = ggml::dev_get(m.gpu);
        dev.name.append(ffi::cstr(ggml::dev_name(gd)));
        ggml::dev_memory(gd, dev.free, dev.total);
        rows.push(dev);
    }
    rows.push(host);
    // the weights in the other buffer types, by the buffer type's address (a std::map)
    var others: MemRow[>..] = [];
    var keys: i64[>..] = [];
    for buf, k in m.bufs {
        guard buf.p != 0 else { break; }
        let bt = ggml::backend_buffer_get_type(buf);
        guard !ggml::buft_is_host(bt) && !on_gpu(buf) else { continue; }
        var at = -1;
        for key, j in keys { if key == bt.p { at = j; } }
        if at < 0 {
            var r = MemRow { kind: MemKind.BufferType, name: [] };
            r.name.append(ffi::cstr(ggml::buft_name(bt)));
            others.push(r);
            keys.push(bt.p);
            at = others.len - 1;
        }
        others[at].model += m.buf_sizes[k];
    }
    var order: i64[>..] = [];
    for k in keys.len { order.push(k); }
    stable_sort(order) { a, b => keys[a] < keys[b] };
    for k in order { rows.push(others[k]); }
}

// The worst case's shape (sched_reserve's graph_reserve over the whole
// cache, init_full): a ubatch of n_ubatch tokens over every sequence, its
// outputs n_outputs_max's; with tg, one token per sequence, each an output.
fn worst_shape(t: Context&, m: model::Model&, tg: bool) -> Shape {
    let n_seqs = t.n_seq_max;
    // llama-embed, t5encoder: their graph without the cache, the batch's keys padded to 256
    let no_cache = model::cache_unread(m);
    let use_rows = t.unified && t.fused_kv_rows && t.flash_attn && reads_rows(m) && !no_cache;
    let n_tokens = if tg { n_seqs } else { pad_to(min(t.n_ctx, t.n_ubatch), n_seqs) };
    // the outputs of the tokens before they are rounded to a multiple of the sequences (n_outputs_pp)
    let n_outputs_pp = min(t.n_ctx, t.n_ubatch);
    let n_outputs = if tg { n_seqs } else if t.n_outputs_max > 0 { min(n_outputs_pp, t.n_outputs_max) } else { n_outputs_pp };
    // a slice for each sequence: of the rows, or a stream each
    let n_slices = if use_rows || !t.unified { n_seqs } else { 1 };
    return Shape {
        n_tokens: n_tokens,
        n_outputs: n_outputs,
        n_kv: if no_cache { pad_to(n_tokens, 256) } else { t.n_ctx_seq },
        n_kv_swa: t.n_swa_cells,
        n_slices: n_slices,
        n_rows: if use_rows { t.n_ctx } else { 0 },
        n_rows_swa: if use_rows { t.n_swa_cells } else { 0 },
        n_enc: 0,
        n_stream: if t.unified { 1 } else { n_seqs },
        s0: 0,
        n_slice_outputs: if prune_shared(m.hp) { (n_outputs + n_slices - 1) / n_slices } else { 0 },
        embd: false,
        rs_z: 0,
        rs_n: rec::size,
        n_seqs: if rec_on { n_seqs } else { 1 },
        // minimax-m3: the positions of the cache as it is (get_n_pos, at least 256)
        msa_n_ps: msa_positions(t, m),
        // the k-pool's largest: every pool the cache can hold
        kp_n_pool: if m.hp.indexer_kpool > 0 { kp_pad(t.n_ctx_seq / m.hp.indexer_kpool * n_seqs) } else { 0 },
        kp_n_new: if m.hp.indexer_kpool > 0 { max(t.n_ctx_seq / m.hp.indexer_kpool * n_seqs, 1) } else { 0 },
        kp_n_group: kp_sel_group(t, m, n_tokens, n_seqs),
        no_cache: no_cache,
    };
}

// The tokens per list of QSA's cells (llm_graph_input_kpool::sel_group): 0,
// the mask over the cells, without flash attention over rows; else a list
// each with few tokens per sequence (decode, drafts), and one per 8 tokens
// (the flash attention kernels' query tile) for a prompt.
fn kp_sel_group(c: Context&, m: model::Model&, n_tokens: i64, n_seqs_unq: i64) -> i64 {
    guard m.hp.indexer_kpool > 0 && c.flash_attn && c.fused_kv_rows else { return 0; }
    return if n_tokens <= 8 * n_seqs_unq && n_tokens <= 64 { 1 } else { 8 };
}

fn seqs_all(seqs: const u64[:]) -> u64 {
    var all: u64 = 0;
    for s in seqs { all |= s; }
    return all;
}

// sched_reserve: the compute buffers allocated for the worst case when the
// context is made (the prompt's graph, the generation's, the prompt's
// again), so that no graph has to grow them. Not reserved: the graphs of
// minimax-m3 and deepseek4, whose shapes come from plans the host makes
// for each ubatch (their buffers grow graph by graph).
fn reserve(c: Context&, m: model::Model&) {
    let a = m.hp.arch;
    guard a != model::Arch.MinimaxM3 && a != model::Arch.Deepseek4 && a != model::Arch.Deepseek41 else { return; }
    for tg in [false, true, false] {
        let sh = worst_shape(c, m, tg);
        kept_slice_outputs = sh.n_slice_outputs;
        build_graph(c, m, sh, false, false, false, true);
    }
    drop_graph();
}

// llama_set_embeddings: turning the embeddings on or off changes the
// graph's outputs (the hidden states kept or not), so the compute buffers
// are reserved again (sched_need_reserve); else a graph that fits the last
// reservation reuses its layout, where the hidden states were scratch.
fn set_embeddings(c: Context&, m: model::Model&, value: bool) {
    guard c.embeddings != value else { return; }
    c.embeddings = value;
    reserve(c, m);
}

// The cache's cells (llama_kv_cells), for the one context of a program: the
// position each holds, -1 when empty, and its sequences, a bit each; those of
// the base cache, then those of the sliding-window layers' own.
var cell_pos: i64[>..] = [];
var cell_seqs: u64[>..] = [];
// How far each cell's position moved since its keys were last rotated, and
// whether any did: the next decode rotates them first (llama_kv_cells' shift).
var cell_shift: i64[>..] = [];
var has_shift = false;
// The recurrent state's cell: the last position written to it (its pos), -1 empty.
var rec_on = false;      // the model has recurrent layers: rec's cells are in use
var kv_on = true;        // and attention layers: the cache's cells are

// A cache: its cells, cell_pos[lo..lo + size]. With a window (swa > 0), the
// cells a sequence's next token cannot see are free to overwrite.
struct Cache {
    lo: i64,                     // its first cell in cell_pos
    row0: i64,                   // and in its layers' tensors
    size: i64,
    swa: u32,
    chunked: bool,               // the window: the chunk of swa positions the token is in
    strm: i64,                   // its stream
    head: i64,                   // where the search for free cells starts
    n_used: i64,                 // the cells not empty
}
// the base caches, one per stream, then the sliding-window layers' ones
var caches: Cache[..128] = [];
var n_stream = 1;

// The stream of sequence s (seq_to_stream): its own, or the one of a unified cache.
fn stream_of(s: i64) -> i64 { if n_stream > 1 { s } else { 0 } }
fn base_cache(s: i64) -> i64 { stream_of(s) }
// the sliding-window layers' cache of sequence s, the base one without a window
fn swa_cache(s: i64) -> i64 { if caches.len > n_stream { n_stream + stream_of(s) } else { stream_of(s) } }

// The inputs of one graph, set after it is allocated.
struct Inputs {
    tokens: ggml::Tensor,
    ple_token0: ggml::Tensor = ggml::NONE,   // gemma4 with embeddings: the padding token (id 0), whose
                                             // per-layer row every row reads ([TAG_GEMMA4_IMG_PADDING])
    embd: ggml::Tensor,          // embeddings in place of tokens: [n_embd, n_tokens] (an image's)
    mixed_tokens: ggml::Tensor = ggml::NONE,  // a mixed ubatch: its token rows' ids, their rows, all the rows given
    mixed_slots: ggml::Tensor = ggml::NONE,
    mixed_embd: ggml::Tensor = ggml::NONE,
    pos: ggml::Tensor,
    out_ids: ggml::Tensor,
    kv_idxs: ggml::Tensor,
    kv_idxs_swa: ggml::Tensor,   // the cells of the sliding-window layers' cache
    v_idxs: ggml::Tensor = ggml::NONE,       // the values' cells, apart from the keys' (build_input_v_idxs);
                                             // with v_trans each value element's place
    v_idxs_swa: ggml::Tensor = ggml::NONE,
    mask: ggml::Tensor,
    mask_lid: ggml::Tensor = ggml::NONE,     // DSA: the indexer's, F16 when the attention's is F32 (self_attn_mask_lid)
    mask_swa: ggml::Tensor,
    s_copy: ggml::Tensor,        // the recurrent state rows to read: [0]
    // its views, made once for the graph (build_rs_inp_impl): the ubatch's
    // sequences', and the tail past the first
    s_copy_main: ggml::Tensor = ggml::NONE,
    s_copy_tail: ggml::Tensor = ggml::NONE,
    s_copy_rows: ggml::Tensor = ggml::NONE,  // the rows gathered: none when the state is in place
    attn_scale: ggml::Tensor,    // mistral3: [1, 1, n_tokens], the queries' scales
    pos_bucket: ggml::Tensor,    // t5: [n_kv, n_tokens], the relative position buckets
    cross_embd: ggml::Tensor,    // t5: the encoder's output
    cross_mask: ggml::Tensor,    // t5: [n_enc, n_tokens]
    rows: ggml::Tensor,          // unified: [n_kv_rows, n_slices], the cells each slice of tokens attends to
    rows_swa: ggml::Tensor,
    // gemma4 (llm_graph_input_gemma4_prune): the token rows the layers that share
    // another's cache compute, the rows of them kept for the output, and the masks of those rows
    prune_ids: ggml::Tensor,
    prune_keep: ggml::Tensor,
    out_mask: ggml::Tensor,
    out_mask_swa: ggml::Tensor,
    scale_rows: ggml::Tensor = ggml::NONE,   // gemma: each row's scale, the token rows' only (inp_scale_rows)
    conv_idx: ggml::Tensor = ggml::NONE,     // tiny-voca: [d_conv * n_tokens], the row of each tap of its convolution
    // minimax-01's lightning attention (llm_graph_input_la): the heads' slopes, and
    // the decays of Q, K and of each pair of tokens, as exponents
    la_slopes: ggml::Tensor = ggml::NONE,
    la_q_decay: ggml::Tensor = ggml::NONE,
    la_k_decay: ggml::Tensor = ggml::NONE,
    la_diag_decay: ggml::Tensor = ggml::NONE,
    // inkling2 (llm_graph_input_mem_hybrid_iswa_rel): each token's distance to each cell, clipped at the extent
    rel_pos: ggml::Tensor = ggml::NONE,
    rel_pos_swa: ggml::Tensor = ggml::NONE,
    // pooling (llm_graph_input_mean, llm_graph_input_cls): [n_tokens, n_pool], each
    // sequence's weights of the tokens; [n_pool], each sequence's row
    pool_mean: ggml::Tensor = ggml::NONE,
    pool_cls: ggml::Tensor = ggml::NONE,
    ple_rows: ggml::Tensor = ggml::NONE,     // qwen4exp: each token's rows of the PLE table
    engram_ids: ggml::Tensor[..64] = [],     // deepseek41: each Engram layer's rows of its table, the candidate blocks' pin
    cand_pin: ggml::Tensor = ggml::NONE,
    kp_new_pool_pos: ggml::Tensor = ggml::NONE,  // qwen4exp: the M-RoPE position of each new pool's first member
    // minimax-m3's sparse attention (llm_graph_input_msa): the local blocks' bias, the positions'
    // visibility, each position's cell (as an index, and as a value to gather), each cell's block
    msa_bias: ggml::Tensor = ggml::NONE,
    msa_pos_mask: ggml::Tensor = ggml::NONE,
    msa_pos_slot_i: ggml::Tensor = ggml::NONE,
    msa_pos_slot_f: ggml::Tensor = ggml::NONE,
    msa_cell_blk: ggml::Tensor = ggml::NONE,
    // deepseek4's compressed caches (llm_graph_input_dsv4): per plan (csa, hca, lid) its window
    // positions, persisted rows (sources, destinations), read rows, written rows, block positions, mask
    ds: ggml::Tensor[24] = [ggml::NONE, ggml::NONE, ggml::NONE, ggml::NONE, ggml::NONE, ggml::NONE, ggml::NONE, ggml::NONE,
                            ggml::NONE, ggml::NONE, ggml::NONE, ggml::NONE, ggml::NONE, ggml::NONE, ggml::NONE, ggml::NONE,
                            ggml::NONE, ggml::NONE, ggml::NONE, ggml::NONE, ggml::NONE, ggml::NONE, ggml::NONE, ggml::NONE],
    // glm5-next's k-pool indexer (llm_graph_input_kpool): each pool's pooled row and member cells,
    // each token's visible pools and incomplete tail, the pools pooled again and their rows
    kp_pool_cells: ggml::Tensor = ggml::NONE,
    kp_pool_idxs: ggml::Tensor = ggml::NONE,
    kp_pool_mask: ggml::Tensor = ggml::NONE,
    kp_tail_idxs: ggml::Tensor = ggml::NONE,
    kp_new_pool_idxs: ggml::Tensor = ggml::NONE,
    kp_new_pool_rep: ggml::Tensor = ggml::NONE,
    // hy_v4_flash's pooled indexer (llm_graph_input_pool): every pool's member cells and first
    // member's position, each token's visible pools and its own pool's cells; Engram's validity
    hf_pool_idxs: ggml::Tensor = ggml::NONE,
    hf_pool_pos: ggml::Tensor = ggml::NONE,
    hf_pool_mask: ggml::Tensor = ggml::NONE,
    hf_tail_idxs: ggml::Tensor = ggml::NONE,
    engram_valid: ggml::Tensor[..64] = [],
}

// Per graph: what the graph builders read.
// The rope's settings of a context (llama_cparams'): the model's, or the command line's
// overrides, and YaRN's derived from them.
struct RopeCparams {
    freq_base: f32 = 0.0,
    freq_scale: f32 = 0.0,
    ext_factor: f32 = 0.0,
    attn_factor: f32 = 1.0,
    beta_fast: f32 = 0.0,
    beta_slow: f32 = 0.0,
    n_ctx_orig: i64 = 0,
}

enum RopeScaling { Unspecified, None, Linear, Yarn, LongRope }

// The command line's (common_params): 0, -1 or Unspecified for the model's own.
struct RopeOverrides {
    scaling: RopeScaling = RopeScaling.Unspecified,
    freq_base: f32 = 0.0,
    freq_scale: f32 = 0.0,
    ext_factor: f32 = -1.0,
    attn_factor: f32 = -1.0,
    beta_fast: f32 = -1.0,
    beta_slow: f32 = -1.0,
    orig_ctx: i64 = 0,
}

struct Build {
    ctx: ggml::Ctx,
    cp: RopeCparams,
    gf: ggml::Graph,
    n_tokens: i64,
    n_kv: i64,
    n_kv_swa: i64,               // n_kv of the sliding-window layers' cache
    n_stream: i64 = 1,           // the streams of the ubatch, s0 the first: a slice of its tokens each
    mt_bank_k: ggml::Tensor = ggml::NONE,    // metis16: its depth memory's keys and transposed values so far
    mt_bank_vt: ggml::Tensor = ggml::NONE,
    msa_n_ps: i64 = 0,           // minimax-m3: the positions its sparse attention spans, whole blocks
    kp_n_pool: i64 = 0,          // glm5-next: the pools the indexer scores, padded, and those pooled again
    kp_n_new: i64 = 0,
    kp_n_group: i64 = 0,         // qwen4exp: tokens per list of QSA's cells, 0 for the mask
    s0: i64 = 0,
    embd_in: bool = false,       // embeddings in place of tokens: inp_embd's branch
    n_mix: i64 = -1,             // a mixed ubatch (tokens among embeddings): its token rows; -1 not mixed
    no_cache: bool = false,      // no memory: the attention reads the batch's own keys and values
    tok_scale: f32 = 1.0,        // the token rows' scale (inp_embd)
    t_inp_embd: ggml::Tensor = ggml::NONE,   // the input's rows before any scale (res->t_inp_embd)
    t_embd: ggml::Tensor = ggml::NONE,       // the output rows' hidden state before the head (res->t_embd)
    t_pooled: ggml::Tensor = ggml::NONE,     // with pooling, a row per sequence (res->t_embd_pooled)
    inp: Inputs,
    // with the model offloaded: the scheduler, and whether each layer's norm
    // is set on its layer's device (fewer than 32 tokens or all offloaded)
    sched: ggml::Sched = ggml::Sched { p: 0 },
    norm_on_dev: bool = false,
    no_cvec: bool = false,       // the architecture adds no control vector to its layers' outputs
    rs_z: i64 = -1,              // the recurrent state slot set to zero first, -1 none (get_rs_z)
    rs_n: i64 = 1,               // the recurrent memory's cells the ubatch touches (get_n_rs), from rs_head
    rs_head: i64 = 0,
    n_seqs: i64 = 1,             // the ubatch's sequences, n_tokens / n_seqs tokens each (ubatch.n_seqs)
    rs_in_place: bool = false,   // their states are in their cells already (get_rs_in_place)
    // LLAMA_GOOSE_TRACE=1: tensors whose sums decode prints, to compare
    // with llama.cpp's eval callback
    tracing: bool,
    traced: ggml::Tensor[..64],
}

fn trace(b: Build&, name: const u8[:], t: ggml::Tensor) {
    guard b.tracing && b.traced.len < b.traced.cap else { return; }
    ggml::set_name(t, name);
    ggml::set_output(t);
    b.traced.push(t);
}

// cb(cur, "l_out", il): the layer's output named as llama.cpp names it, for
// an eval callback that looks for it (llama-cvector-generator's), the
// control vector added first (build_cvec), as most architectures do
fn l_out(b: Build&, t: ggml::Tensor, il: i64) -> ggml::Tensor {
    let r = if b.no_cvec { t } else { cvec_apply(b, t, il) };
    ggml::set_name(r, str("l_out-", il));
    return r;
}

//
// the control vector (llama_adapter_cvec): a direction for each layer but the
// first, in its layer's buffer, zero where the vectors give none, added to
// the outputs of the layers from cvec_start to cvec_end
//

var cvec_t: ggml::Tensor[>..] = [];
var cvec_ctxs: ggml::Ctx[>..] = [];
var cvec_bufs: ggml::Buffer[>..] = [];
var cvec_start = -1;
var cvec_end = -1;

// llama_adapter_cvec::apply_to
fn cvec_apply(b: Build&, t: ggml::Tensor, il: i64) -> ggml::Tensor {
    guard il >= 1 && il >= cvec_start && il <= cvec_end && il < cvec_t.len else { return t; }
    return ggml::add(b.ctx, t, cvec_t[il]);
}

// llama_adapter_cvec::apply (llama_set_adapter_cvec): data holds layer 1's
// direction first; false if its width is not the model's.
fn set_cvec(m: model::Model&, data: const f32[:], n_embd: i64, il_start: i64, il_end: i64) -> bool {
    if n_embd != m.hp.n_embd {
        write_stderr("apply: control vector n_embd does not match model\n");
        return false;
    }
    let n_layer = m.hp.n_layer as i64;
    if cvec_t.len == 0 {
        // a context for each buffer type: the CPU's, and the GPU's for the layers offloaded
        var bufts: ggml::Buft[>..] = [];
        cvec_t.push(ggml::Tensor { p: 0 });       // never a tensor for layer 0
        for il in 1..n_layer {
            let buft = if m.n_gpu_layers > 0 && il >= m.i_gpu_start { m.gpu_buft } else { ggml::backend_get_default_buffer_type(m.backend) };
            var k = 0;
            while k < bufts.len && bufts[k].p != buft.p { k++; }
            if k == bufts.len {
                bufts.push(buft);
                cvec_ctxs.push(ggml::init(n_layer * ggml::tensor_overhead(), true));
            }
            cvec_t.push(ggml::new_tensor_1d(cvec_ctxs[k], ggml::TYPE_F32, n_embd));
        }
        for buft, k in bufts {
            let buf = ggml::backend_alloc_ctx_tensors_from_buft(cvec_ctxs[k], buft);
            ggml::backend_buffer_clear(buf, 0);
            cvec_bufs.push(buf);
        }
    }
    cvec_start = il_start;
    cvec_end = il_end;
    for il in 1..n_layer {
        let off = n_embd * (il - 1);
        if off + n_embd <= data.len { ggml::backend_set_f32(cvec_t[il], data[off..off + n_embd]); }
    }
    return true;
}

// llama_set_adapters_lora: the adapters a context applies, by number, with
// their scales; the graph kept is not the one to run when they change.
fn set_loras(ads: const i64[:], scales: const f32[:]) {
    if lora::set_active(ads, scales) { drop_graph(); }
}

fn print_traced(b: Build&) {
    for t in b.traced {
        var vals: f32[>..] = [];
        vals.resize(ggml::nelements(t), 0.0);
        ggml::backend_get_f32(t, vals, 0);
        var s: f64 = 0.0;
        var s2: f64 = 0.0;
        for v, i in vals { s += v; s2 += v as f64 * v * (i % 7 + 1); }
        var name: u8[>..] = [];
        ggml::tensor_name(t, name);
        write_stderr(str("SUM ", name, " ", s, " ", s2, "\n"));
    }
}

// llm_graph_context::build_rs: the state at rs_z set to zero first (a view
// of no size when none is), then the ubatch's n_seqs states read through
// s_copy into their cells from rs_head, and the extra states (those of
// rs_head + n_seqs on) copied back.
fn rs_states(b: Build&, s: ggml::Tensor, state_size: i64) -> ggml::Tensor {
    let states = ggml::reshape_2d(b.ctx, s, state_size, ggml::ne(s, 1));
    let z = if b.rs_z >= 0 { 1 } else { 0 };
    let state_zero = ggml::view_1d(b.ctx, states, state_size * z, b.rs_z * ggml::nb(states, 1) * z);
    ggml::build_forward_expand(b.gf, ggml::fill_inplace(b.ctx, state_zero, 0.0));
    return states;
}

// The extra states copied: states_all read from the first i0 = n_rs - its rows.
fn rs_copy_extra(b: Build&, s: ggml::Tensor, states_all: ggml::Tensor, state_size: i64, i0: i64) {
    let ctx = b.ctx;
    let n_extra = b.rs_n - b.n_seqs;
    let extra = ggml::view_2d(ctx, states_all, state_size, n_extra, ggml::nb(states_all, 1), (b.n_seqs - i0) * ggml::nb(states_all, 1));
    ggml::build_forward_expand(b.gf, ggml::cpy(ctx, extra,
        ggml::view_2d(ctx, s, state_size, n_extra, ggml::nb(s, 1), (b.rs_head + b.n_seqs) * ggml::nb(s, 1))));
}

// build_rs without a getter of its own: the state gathered and moved into
// its cell, then read from the cache (a view the readers must take before
// the new state is stored over it). In place, the gather and the move have
// no rows.
fn build_rs(b: Build&, s: ggml::Tensor, state_size: i64) -> ggml::Tensor {
    let ctx = b.ctx;
    let states = rs_states(b, s, state_size);
    let n_rows = ggml::ne(b.inp.s_copy_rows, 0);
    let states_all = ggml::get_rows(ctx, states, b.inp.s_copy_rows);
    let n_move = if b.rs_in_place { 0 } else { b.n_seqs };
    let at = b.rs_head * ggml::nb(states, 1);
    ggml::build_forward_expand(b.gf, ggml::cpy(ctx,
        ggml::view_2d(ctx, states_all, state_size, n_move, ggml::nb(states_all, 1), 0),
        ggml::view_2d(ctx, states, state_size, n_move, ggml::nb(states, 1), at)));
    let out = ggml::view_2d(ctx, states, state_size, b.n_seqs, ggml::nb(states, 1), at);
    ggml::build_forward_expand(b.gf, out);
    rs_copy_extra(b, s, states_all, state_size, b.rs_n - n_rows);
    return out;
}

// build_rs with mamba's getter: the scan reads the states itself, and the
// gather is of s_copy's tail (no rows for one sequence).
fn build_rs_scan(b: Build&, s: ggml::Tensor, state_size: i64, d_state: i64, head_dim: i64, n_head: i64,
                 x: ggml::Tensor, dt: ggml::Tensor, a: ggml::Tensor, bm: ggml::Tensor, cm: ggml::Tensor, k: i64) -> ggml::Tensor {
    let ctx = b.ctx;
    let states = rs_states(b, s, state_size);
    let ssm = ggml::reshape_4d(ctx, states, d_state, head_dim, n_head, ggml::ne(states, 1));
    let y = ggml::ssm_scan(ctx, ssm, x, dt, a, bm, cm, b.inp.s_copy_main, k);
    ggml::build_forward_expand(b.gf, y);
    rs_copy_extra(b, s, ggml::get_rows(ctx, states, b.inp.s_copy_tail), state_size, 1);
    return y;
}

// build_conv_state_store (without rollback snapshots): the last n_cols
// columns of each sequence's conv_x [n_cols + n_seq_tokens, channels,
// n_seqs] stored as the states of its cells, from rs_head, at offs in each row.
fn conv_state_store(b: Build&, s: ggml::Tensor, conv_x: ggml::Tensor, n_cols: i64, offs: i64) {
    let ctx = b.ctx;
    let n = ggml::ne(conv_x, 0) - n_cols;
    let channels = ggml::ne(conv_x, 1);
    let n_seqs = ggml::ne(conv_x, 2);
    let row_size = ggml::nb(s, 1);
    let last = ggml::view_3d(ctx, conv_x, n_cols, channels, n_seqs, ggml::nb(conv_x, 1), ggml::nb(conv_x, 2),
                             ggml::row_size(ggml::tensor_type(conv_x), n));
    let cell = ggml::view_2d(ctx, s, n_cols * channels, n_seqs, row_size, b.rs_head * row_size + offs);
    ggml::build_forward_expand(b.gf, ggml::cpy(ctx, last, cell));
}

// A layer's norm runs on that layer's device, not the one the scheduler
// would give it from the layer before (graph_get_cb's "norm").
fn norm_on_layer_dev(b: Build&, m: model::Model&, t: ggml::Tensor, il: i64) {
    guard b.sched.p != 0 && b.norm_on_dev && il != -1 else { return; }
    let be = if il < m.i_gpu_start { m.backend } else { m.gpu_backend };
    if ggml::backend_supports_op(be, t) { ggml::sched_set_tensor_backend(b.sched, t, be); }
}

fn build_norm_rms(b: Build&, m: model::Model&, cur: ggml::Tensor, w: ggml::Tensor, il: i64) -> ggml::Tensor {
    let n = ggml::rms_norm(b.ctx, cur, m.hp.f_norm_rms_eps);
    if w.p != 0 { norm_on_layer_dev(b, m, n, il); }
    return if w.p != 0 { ggml::mul(b.ctx, n, w) } else { n };
}

// LayerNorm, with an optional weight and bias (build_norm, LLM_NORM).
fn build_norm_ln(b: Build&, m: model::Model&, cur: ggml::Tensor, w: ggml::Tensor, bias: ggml::Tensor, il: i64) -> ggml::Tensor {
    var n = ggml::norm(b.ctx, cur, m.hp.f_norm_eps);
    if w.p != 0 || bias.p != 0 { norm_on_layer_dev(b, m, n, il); }
    if w.p != 0 { n = ggml::mul(b.ctx, n, w); }
    return add_bias(b, n, bias);
}

// The layer's rope factors: its own, or the long or short ones by the
// context's size (llama_model::get_rope_factors).
fn rope_factors(m: model::Model&, c: Context&, ly: model::Layer) -> ggml::Tensor {
    if ly.rope_freqs.p != 0 { return ly.rope_freqs; }
    if c.n_ctx_seq > m.hp.n_ctx_orig_yarn { return ly.rope_long; }    // the model's, not the context's
    return ly.rope_short;
}

// A model weight's product (build_lora_mm): with the weight's and its
// input's scales, when the file has them (model::w_scale, w_input_scale);
// NVFP4 accumulated in BF16 at least, then the weight's precision policy.
fn mm(b: Build&, w: ggml::Tensor, cur: ggml::Tensor) -> ggml::Tensor {
    var res = ggml::mul_mat_ext(b.ctx, w, cur, model::w_scale(w), model::w_input_scale(w));
    if ggml::tensor_type(w) == ggml::TYPE_NVFP4 { ggml::prec_set_acc(res, ggml::PREC_BF16); }
    model::apply_prec(res, w);
    // the LoRA adapters applied: scale * B (A cur) added for each with a pair for w
    for ad, i in lora::active {
        let k = lora::find(ad, w);
        if k < 0 { continue; }
        let p = lora::pairs[k];
        let ab_cur = ggml::mul_mat(b.ctx, p.b, ggml::mul_mat(b.ctx, p.a, cur));
        res = ggml::add(b.ctx, res, ggml::scale(b.ctx, ab_cur, lora::scale_of(ad, p, lora::active_scale[i])));
    }
    return res;
}

fn add_bias(b: Build&, cur: ggml::Tensor, bias: ggml::Tensor) -> ggml::Tensor {
    if bias.p != 0 { ggml::add(b.ctx, cur, bias) } else { cur }
}

// Q, K and V as [head, n_head(_kv), n_tokens] (build_qkv).
fn build_qkv(b: Build&, m: model::Model&, ly: model::Layer, cur: ggml::Tensor, il: i64,
             head_in: i64 = -1) -> ggml::Tensor, ggml::Tensor, ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let head = if head_in >= 0 { head_in } else { hp.n_embd_head_k as i64 };
    let n_head = hp.n_head[il] as i64;
    let n_head_kv = hp.n_head_kv[il] as i64;
    if ly.wqkv.p != 0 {
        var qkv = mm(b, ly.wqkv, cur);
        if ly.bqkv.p != 0 {
            qkv = ggml::add(ctx, qkv, ly.bqkv);
        } else if ly.bq.p != 0 && ly.bk.p != 0 && ly.bv.p != 0 {
            abort("fused QKV with separate biases: not ported yet");
        }
        if hp.f_clamp_kqv > 0.0 { qkv = ggml::clamp(ctx, qkv, -hp.f_clamp_kqv, hp.f_clamp_kqv); }
        let ty = ggml::tensor_type(qkv);
        let nb1 = ggml::nb(qkv, 1);
        let q = ggml::view_4d(ctx, qkv, head, n_head, b.n_tokens, 1, ggml::row_size(ty, head), nb1, nb1 * b.n_tokens, 0);
        let k = ggml::view_4d(ctx, qkv, head, n_head_kv, b.n_tokens, 1, ggml::row_size(ty, head), nb1, nb1 * b.n_tokens,
                              ggml::row_size(ty, head * n_head));
        let v = ggml::view_4d(ctx, qkv, head, n_head_kv, b.n_tokens, 1, ggml::row_size(ty, head), nb1, nb1 * b.n_tokens,
                              ggml::row_size(ty, head * (n_head + n_head_kv)));
        return q, k, v;
    }
    var q = add_bias(b, mm(b, ly.wq, cur), ly.bq);
    var k = add_bias(b, mm(b, ly.wk, cur), ly.bk);
    var v = add_bias(b, mm(b, ly.wv, cur), ly.bv);
    if hp.f_clamp_kqv > 0.0 {
        q = ggml::clamp(ctx, q, -hp.f_clamp_kqv, hp.f_clamp_kqv);
        k = ggml::clamp(ctx, k, -hp.f_clamp_kqv, hp.f_clamp_kqv);
        v = ggml::clamp(ctx, v, -hp.f_clamp_kqv, hp.f_clamp_kqv);
    }
    return ggml::reshape_3d(ctx, q, head, n_head, b.n_tokens),
           ggml::reshape_3d(ctx, k, head, n_head_kv, b.n_tokens),
           ggml::reshape_3d(ctx, v, head, n_head_kv, b.n_tokens);
}

// Q, K and V as [head * n_head(_kv), n_tokens], not split into heads
// (build_qkv with reshape false); q_mult: Q's heads that many times as
// wide (qwen35's query and gate).
fn build_qkv_2d(b: Build&, m: model::Model&, ly: model::Layer, cur: ggml::Tensor, il: i64,
                q_mult: i64 = 1) -> ggml::Tensor, ggml::Tensor, ggml::Tensor {
    let ctx = b.ctx;
    if ly.wqkv.p != 0 {
        let hp .= m.hp;
        let n_embd_q = hp.n_embd_head_k * q_mult * hp.n_head[il];
        let n_embd_k = hp.n_embd_head_k as i64 * hp.n_head_kv[il];
        let n_embd_v = hp.n_embd_head_v as i64 * hp.n_head_kv[il];
        let qkv = add_bias(b, mm(b, ly.wqkv, cur), ly.bqkv);
        let ty = ggml::tensor_type(qkv);
        let nb1 = ggml::nb(qkv, 1);
        return ggml::cont(ctx, ggml::view_2d(ctx, qkv, n_embd_q, b.n_tokens, nb1, 0)),
               ggml::cont(ctx, ggml::view_2d(ctx, qkv, n_embd_k, b.n_tokens, nb1, ggml::row_size(ty, n_embd_q))),
               ggml::cont(ctx, ggml::view_2d(ctx, qkv, n_embd_v, b.n_tokens, nb1, ggml::row_size(ty, n_embd_q + n_embd_k)));
    }
    return add_bias(b, mm(b, ly.wq, cur), ly.bq),
           add_bias(b, mm(b, ly.wk, cur), ly.bk),
           add_bias(b, mm(b, ly.wv, cur), ly.bv);
}

enum Ffn { Silu, Gelu, Relu, SwigluOai, Situ, ReluSqr }

// The experts' product (build_lora_mm_id), with the scales as mm.
fn mm_id(b: Build&, w: ggml::Tensor, cur: ggml::Tensor, ids: ggml::Tensor) -> ggml::Tensor {
    var res = ggml::mul_mat_id_ext(b.ctx, w, cur, ids, model::w_scale(w), model::w_input_scale(w));
    if ggml::tensor_type(w) == ggml::TYPE_NVFP4 { ggml::prec_set_acc(res, ggml::PREC_BF16); }
    model::apply_prec(res, w);
    // the LoRA adapters, their experts picked by the same ids
    for ad, i in lora::active {
        let k = lora::find(ad, w);
        if k < 0 { continue; }
        let p = lora::pairs[k];
        let ab_cur = ggml::mul_mat_id(b.ctx, p.b, ggml::mul_mat_id(b.ctx, p.a, cur, ids), ids);
        res = ggml::add(b.ctx, res, ggml::scale(b.ctx, ab_cur, lora::scale_of(ad, p, lora::active_scale[i])));
    }
    return res;
}

// A mixture of experts: the router picks n_expert_used experts per token and
// weighs their outputs (build_moe_ffn). probs_in: the router's logits, when
// they come from elsewhere (smallthinker).
fn build_moe_ffn(b: Build&, m: model::Model&, ly: model::Layer, cur: ggml::Tensor, op: Ffn, norm_w: bool,
                 w_scale: f32, gating: model::Gating, probs_in: ggml::Tensor = ggml::NONE,
                 selected_in: ggml::Tensor = ggml::NONE, n_expert_in: i64 = -1, n_used_in: i64 = -1,
                 il: i64 = -1, post_exp_norm: ggml::Tensor = ggml::NONE, post_exp_norm_eps: f32 = 0.0) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_embd = ggml::ne(cur, 0);
    let n_tokens = ggml::ne(cur, 1);
    // the experts, and those used: the model's, or grovemoe's chunk experts
    let n_expert = if n_expert_in >= 0 { n_expert_in } else { hp.n_expert as i64 };
    let n_expert_used = if n_used_in >= 0 { n_used_in } else { hp.n_expert_used as i64 };
    let grove = hp.arch == model::Arch.Grovemoe;

    // llama4 weighs the experts' input, not their output
    let weight_before_ffn = hp.arch == model::Arch.Llama4;
    var logits = if probs_in.p != 0 { probs_in } else { mm(b, ly.ffn_gate_inp, cur) };   // [n_expert, n_tokens]
    if ly.ffn_gate_inp_b.p != 0 { logits = ggml::add(ctx, logits, ly.ffn_gate_inp_b); }
    var probs = match gating {
        Softmax => ggml::soft_max(ctx, logits),
        Sigmoid => ggml::sigmoid(ctx, logits),
        SoftmaxWeight => logits,
        SqrtSoftplus => ggml::sqrt(ctx, ggml::softplus(ctx, logits)),
        _ => { abort(str("expert gating function ", gating, ": not ported yet")); },
    };
    // a bias of the choice only: the weights come from the unbiased probabilities
    var selection_probs = if ly.ffn_exp_probs_b.p != 0 && selected_in.p == 0 { ggml::add(ctx, probs, ly.ffn_exp_probs_b) } else { probs };
    if weight_before_ffn { selection_probs = logits; }       // llama4 chooses by the logits, sigmoid after
    if grove { selection_probs = ggml::sigmoid(ctx, logits); }
    // the n_group_used groups of experts whose two best score highest, the others out of the choice
    if hp.n_expert_groups > 1 && n_tokens > 0 {
        let n_groups = hp.n_expert_groups as i64;
        let n_per_group = n_expert / n_groups;
        let groups = ggml::reshape_3d(ctx, selection_probs, n_per_group, n_groups, n_tokens);
        var scores = ggml::argsort_top_k(ctx, groups, 2);
        scores = ggml::get_rows(ctx, ggml::reshape_4d(ctx, groups, 1, n_per_group, n_groups, n_tokens), scores);
        scores = ggml::sum_rows(ctx, ggml::reshape_3d(ctx, scores, ggml::ne(scores, 1), ggml::ne(scores, 2), ggml::ne(scores, 3)));
        scores = ggml::reshape_2d(ctx, scores, ggml::ne(scores, 1), ggml::ne(scores, 2));
        let kept = ggml::argsort_top_k(ctx, scores, hp.n_group_used as i32);
        selection_probs = ggml::get_rows(ctx, groups, kept);
        selection_probs = ggml::set_rows(ctx, ggml::fill(ctx, groups, NEG_INF), selection_probs, kept);
        selection_probs = ggml::reshape_2d(ctx, selection_probs, n_expert, n_tokens);
    }
    // the experts chosen, or those given (bienenelfe1)
    var selected = if selected_in.p != 0 { selected_in } else { ggml::argsort_top_k(ctx, selection_probs, n_expert_used as i32) };
    // grovemoe's chunk experts: the probabilities all the experts'
    let chunks = grove && n_expert != hp.n_expert;
    probs = ggml::reshape_3d(ctx, probs, 1, if chunks { hp.n_expert as i64 } else { n_expert }, n_tokens);
    var weights = ggml::get_rows(ctx, probs, selected);                         // [1, n_expert_used, n_tokens]
    if chunks {
        // the weights are indexed by the experts, the ids below select an expert's group (the adjugate experts)
        let f_sel = ggml::cast(ctx, selected, ggml::TYPE_F32);
        selected = ggml::cast(ctx, ggml::scale(ctx, f_sel, 1.0 / hp.n_group_experts), ggml::TYPE_I32);
    }
    if gating == model::Gating.SoftmaxWeight {
        weights = ggml::reshape_2d(ctx, weights, n_expert_used, n_tokens);
        weights = ggml::soft_max(ctx, weights);
        weights = ggml::reshape_3d(ctx, weights, 1, n_expert_used, n_tokens);
    }
    if norm_w {
        weights = ggml::reshape_2d(ctx, weights, n_expert_used, n_tokens);
        var sum = ggml::sum_rows(ctx, weights);
        if hp.expert_weights_norm_eps > 0.0 { sum = ggml::scale_bias(ctx, sum, 1.0, hp.expert_weights_norm_eps); }
        else { sum = ggml::clamp(ctx, sum, 6.103515625e-5, 1.0 / 0.0); }    // no division by zero: the smallest F16
        weights = ggml::div(ctx, weights, sum);
        weights = ggml::reshape_3d(ctx, weights, 1, n_expert_used, n_tokens);
    }
    if w_scale != 0.0 && w_scale != 1.0 { weights = ggml::scale(ctx, weights, w_scale); }
    ggml::build_forward_expand(b.gf, weights);

    var x = ggml::reshape_3d(ctx, cur, n_embd, 1, n_tokens);
    if weight_before_ffn { x = ggml::mul(ctx, ggml::repeat_4d(ctx, x, n_embd, n_expert_used, n_tokens, 1), weights); }
    var up = ggml::NONE;                                                        // [n_ff, n_expert_used, n_tokens]
    var h = ggml::NONE;
    if ly.ffn_gate_up_exps.p != 0 {
        // gate and up in one product, then their halves
        let gate_up = mm_id(b, ly.ffn_gate_up_exps, x, selected);
        let n_ff = ggml::ne(gate_up, 0) / 2;
        h = ggml::view_3d(ctx, gate_up, n_ff, ggml::ne(gate_up, 1), ggml::ne(gate_up, 2), ggml::nb(gate_up, 1), ggml::nb(gate_up, 2), 0);
        up = ggml::view_3d(ctx, gate_up, n_ff, ggml::ne(gate_up, 1), ggml::ne(gate_up, 2), ggml::nb(gate_up, 1), ggml::nb(gate_up, 2),
                           n_ff * ggml::nb(gate_up, 0));
    } else {
        up = mm_id(b, ly.ffn_up_exps, x, selected);
        if ly.ffn_up_exps_b.p != 0 { up = ggml::add_id(ctx, up, ly.ffn_up_exps_b, selected); }
        h = if ly.ffn_gate_exps.p != 0 { mm_id(b, ly.ffn_gate_exps, x, selected) } else { up };
        if ly.ffn_gate_exps_b.p != 0 { h = ggml::add_id(ctx, h, ly.ffn_gate_exps_b, selected); }
    }
    let has_gate = ly.ffn_gate_exps.p != 0 || ly.ffn_gate_up_exps.p != 0;
    // the experts' SwiGLU clamped at a limit (swiglu_clamp_exp, with separate gate and up): fused for maple
    let limit: f32 = if il >= 0 && il < hp.swiglu_clamp_exp.len && ly.ffn_gate_exps.p != 0 { hp.swiglu_clamp_exp[il] } else { 0.0 };
    h = match op {
        Silu => if has_gate && limit > 1e-6 {
                    if hp.arch == model::Arch.Maple || hp.arch == model::Arch.HyV4 || hp.arch == model::Arch.Deepseek4 ||
                       hp.arch == model::Arch.Glm5Next || hp.arch == model::Arch.Deepseek41 || hp.arch == model::Arch.HyV4Flash { ggml::swiglu_clamp(ctx, h, up, limit) }
                    else {
                        let up_c = ggml::clamp(ctx, up, -limit, limit);
                        let act = ggml::clamp(ctx, ggml::silu(ctx, h), -1.0 / 0.0, limit);
                        ggml::mul(ctx, act, up_c)
                    }
                } else if has_gate { ggml::swiglu_split(ctx, h, up) } else { ggml::silu(ctx, h) },
        Gelu => if has_gate { ggml::geglu_split(ctx, h, up) } else { ggml::gelu(ctx, h) },
        Relu => if has_gate { ggml::reglu_split(ctx, h, up) } else { ggml::relu(ctx, h) },
        SwigluOai => ggml::swiglu_oai(ctx, h, up, 1.702, 7.0),
        Situ => kimi_k3_situ(ctx, h, up, hp.situ_beta, hp.situ_linear_beta),
        ReluSqr => { assert(!has_gate); ggml::sqr(ctx, ggml::relu(ctx, h)) },   // gated: not in llama.cpp either
    };
    // llm_arch_mmid_down_bf16: the down product's input scaled by a power of
    // two per row so that its F16 sums stay in range (build_amax_src1_f16)
    let use_amax = hp.arch == model::Arch.Flint || hp.arch == model::Arch.Mistral4 || hp.arch == model::Arch.Laguna ||
                   hp.arch == model::Arch.Mellum;
    var amax_s = ggml::NONE;
    if use_amax {
        let n = ggml::ne(h, 0);
        let amax = ggml::pool_1d(ctx, ggml::abs(ctx, h), ggml::OP_POOL_MAX, n as i32, n as i32, 0);
        var e = ggml::scale(ctx, amax, 1.0 / 1024.0);
        e = ggml::log(ctx, e);
        e = ggml::scale(ctx, e, 1.4426950408889634);
        e = ggml::ceil(ctx, e);
        e = ggml::clamp(ctx, e, 0.0, 127.0);
        e = ggml::scale(ctx, e, 0.6931471805599453);
        e = ggml::exp(ctx, e);
        h = ggml::div(ctx, h, e);
        amax_s = e;
    }
    var experts = mm_id(b, ly.ffn_down_exps, h, selected);                    // [n_embd, n_expert_used, n_tokens]
    if amax_s.p != 0 { experts = ggml::mul(ctx, experts, amax_s); }
    if ly.ffn_down_exps_b.p != 0 { experts = ggml::add_id(ctx, experts, ly.ffn_down_exps_b, selected); }
    // an expert's output scaled by a norm's weight, then normed, before the router's weights;
    // ergo's: normed, then times its own expert's weight
    if post_exp_norm.p != 0 && hp.arch != model::Arch.Ergo {
        experts = ggml::mul(ctx, experts, post_exp_norm);
        experts = ggml::rms_norm(ctx, experts, post_exp_norm_eps);
    } else if post_exp_norm.p != 0 {
        assert(ggml::ne(post_exp_norm, 1) == n_expert);
        var ids = if ggml::is_contiguous(selected) { selected } else { ggml::cont(ctx, selected) };
        ids = ggml::reshape_1d(ctx, ids, n_expert_used * n_tokens);
        var norm_w = ggml::get_rows(ctx, post_exp_norm, ids);
        norm_w = ggml::reshape_3d(ctx, norm_w, ggml::ne(experts, 0), n_expert_used, n_tokens);
        experts = ggml::rms_norm(ctx, experts, post_exp_norm_eps);
        experts = ggml::mul(ctx, experts, norm_w);
    }
    if !weight_before_ffn { experts = ggml::mul(ctx, experts, weights); }
    ggml::build_forward_expand(b.gf, experts);

    // the experts' outputs, added up: their views first, then the adds
    var views: ggml::Tensor[>..] = [];
    for i in n_expert_used {
        views.push(ggml::view_2d(ctx, experts, n_embd, n_tokens, ggml::nb(experts, 2), i * ggml::nb(experts, 1)));
        ggml::build_forward_expand(b.gf, views[i]);
    }
    var moe_out = views[0];
    for i in 1..n_expert_used {
        moe_out = ggml::add(ctx, moe_out, views[i]);
        ggml::build_forward_expand(b.gf, moe_out);
    }
    if n_expert_used == 1 { moe_out = ggml::cont(ctx, moe_out); }   // not a view
    return moe_out;
}

// The SwiGLU feed-forward, gate and up in parallel, with optional biases (build_ffn).
// limit: swiglu_clamp_shexp's for the layer (build_ffn clamps up and the
// gate's SiLU at it), 0 none.
// oai: swigluoai's activation (LLM_FFN_SWIGLU_OAI_MOE) in place of SwiGLU.
// fused_clamp: the clamped SwiGLU in one op (ggml_swiglu_clamp), deepseek4's
fn build_ffn_swiglu(b: Build&, ly: model::Layer, cur: ggml::Tensor, limit: f32 = 0.0,
                    oai: bool = false, fused_clamp: bool = false) -> ggml::Tensor {
    let ctx = b.ctx;
    let up = add_bias(b, mm(b, ly.ffn_up, cur), ly.ffn_up_b);
    let gate = add_bias(b, mm(b, ly.ffn_gate, cur), ly.ffn_gate_b);
    var h = ggml::NONE;
    if oai {
        h = ggml::swiglu_oai(ctx, gate, up, 1.702, 7.0);
    } else if limit > 1e-6 && fused_clamp {
        h = ggml::swiglu_clamp(ctx, gate, up, limit);
    } else if limit > 1e-6 {
        let up_c = ggml::clamp(ctx, up, -limit, limit);
        let act = ggml::clamp(ctx, ggml::silu(ctx, gate), -1.0 / 0.0, limit);
        h = ggml::mul(ctx, act, up_c);
    } else {
        h = ggml::swiglu_split(ctx, gate, up);
    }
    return add_bias(b, mm(b, ly.ffn_down, h), ly.ffn_down_b);
}

// Writes k and v of this batch into the layer's cache, and attends over the
// first n_kv cells; q, k, v are [head, n_head(_kv), n_tokens].
fn build_attn(b: Build&, m: model::Model&, c: Context&, il: i64, wo: ggml::Tensor, wo_b: ggml::Tensor,
              q: ggml::Tensor, k_cur: ggml::Tensor, v_cur: ggml::Tensor, kq_scale: f32,
              sinks: ggml::Tensor = ggml::NONE, v_mla: ggml::Tensor = ggml::NONE,
              mask_in: ggml::Tensor = ggml::NONE, n_kv_max: i64 = -1) -> ggml::Tensor {
    let cur = mm(b, wo, build_kqv(b, m, c, il, q, k_cur, v_cur, kq_scale, ggml::NONE, sinks, v_mla, mask_in, n_kv_max));
    return add_bias(b, cur, wo_b);
}

// build_attn before the output projection: the heads' outputs, [head * n_head, n_tokens].
fn build_kqv(b: Build&, m: model::Model&, c: Context&, il: i64,
             q: ggml::Tensor, k_cur: ggml::Tensor, v_cur: ggml::Tensor, kq_scale: f32,
             kq_b: ggml::Tensor = ggml::NONE, sinks: ggml::Tensor = ggml::NONE,
             v_mla: ggml::Tensor = ggml::NONE, mask_in: ggml::Tensor = ggml::NONE,
             n_kv_max: i64 = -1, bias: ggml::Tensor = ggml::NONE, bias_idxs: ggml::Tensor = ggml::NONE,
             rows_in: ggml::Tensor = ggml::NONE) -> ggml::Tensor {
    if b.no_cache { return build_kqv_no_cache(b, m, c, il, q, k_cur, v_cur, kq_scale, kq_b, sinks, v_mla); }
    // a quantized cache's rotations (build_attn): Q and K by K's, V by V's, the output back by V's
    // (by K's with MLA, whose values are the keys)
    // (not by MLA's input without a sliding window, llm_graph_input_attn_k, nor DSA's: their build_attn has none)
    let src = m.hp.kv_source[il];
    let mla_src = src < c.v.len && c.v[src].p == 0;
    let rotates = !(mla_src && c.n_swa_cells == 0) && !model::dsa_attention(m.hp);
    let krot = if rotates && src < c.rot_k.len { c.rot_k[src] } else { ggml::NONE };
    let vrot = if rotates && src < c.rot_v.len { c.rot_v[src] } else { ggml::NONE };
    guard krot.p != 0 || vrot.p != 0 else {
        return build_kqv_cached(b, m, c, il, q, k_cur, v_cur, kq_scale, kq_b, sinks, v_mla, mask_in, n_kv_max, bias, bias_idxs, rows_in);
    }
    let ctx = b.ctx;
    var qr = q;
    var kr = k_cur;
    var vr = v_cur;
    if krot.p != 0 {
        qr = mul_mat_hadamard(ctx, qr, krot);
        if kr.p != 0 { kr = mul_mat_hadamard(ctx, kr, krot); }
    }
    if vrot.p != 0 && vr.p != 0 { vr = mul_mat_hadamard(ctx, vr, vrot); }
    var cur = build_kqv_cached(b, m, c, il, qr, kr, vr, kq_scale, kq_b, sinks, v_mla, mask_in, n_kv_max, bias, bias_idxs, rows_in);
    let mla = c.v[src].p == 0;
    let orot = if mla { krot } else { vrot };
    if orot.p != 0 { cur = mul_mat_hadamard(ctx, cur, orot); }
    return cur;
}

fn build_kqv_cached(b: Build&, m: model::Model&, c: Context&, il: i64,
                    q: ggml::Tensor, k_cur: ggml::Tensor, v_cur: ggml::Tensor, kq_scale: f32,
                    kq_b: ggml::Tensor, sinks: ggml::Tensor, v_mla: ggml::Tensor, mask_in: ggml::Tensor,
                    n_kv_max: i64, bias: ggml::Tensor, bias_idxs: ggml::Tensor, rows_in: ggml::Tensor) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_embd_k = model::n_embd_k_gqa(hp, il);
    let n_embd_v = model::n_embd_v_gqa(hp, il);
    ggml::build_forward_expand(b.gf, q);
    // the cache this layer reads: its own, or (gemma3n) an earlier layer's, with no k and v of its own
    let src = hp.kv_source[il];
    // the sliding-window layers' own cache, or the base one
    let own_swa = c.n_swa_cells > 0 && hp.is_swa[il];
    let n_kv = if own_swa { b.n_kv_swa } else { b.n_kv };
    let n_cells = if own_swa { c.n_swa_cells } else { c.n_ctx_seq };     // a stream's
    let kv_idxs = if own_swa { b.inp.kv_idxs_swa } else { b.inp.kv_idxs };
    if src == il {
        // in llama.cpp's order: k after v (for the rope's fusion with its store), but k first
        // with a sliding-window cache (build_attn_iswa_impl)
        if c.n_swa_cells > 0 {
            ggml::build_forward_expand(b.gf, k_cur);
            ggml::build_forward_expand(b.gf, v_cur);
        } else {
            ggml::build_forward_expand(b.gf, v_cur);
            ggml::build_forward_expand(b.gf, k_cur);
        }
        // heads and their values merged into rows; k and v may be views of a fused QKV (cpy_k, cpy_v)
        let k_rows = ggml::view_2d(ctx, k_cur, n_embd_k, b.n_tokens, ggml::nb(k_cur, 2), 0);
        // with several streams llama.cpp's cache is [n_embd, cells, n_stream], merged into rows by a
        // reshape (cpy_k, cpy_v): the same node here, which ggml-vulkan's reordering of the graph sees
        let k_dst = if n_stream > 1 { ggml::reshape_2d(ctx, c.k[il], ggml::ne(c.k[il], 0), ggml::ne(c.k[il], 1)) } else { c.k[il] };
        ggml::build_forward_expand(b.gf, ggml::set_rows(ctx, k_dst, k_rows, kv_idxs));
        if c.v[il].p != 0 && c.v_trans {
            ggml::build_forward_expand(b.gf, cpy_v_trans(b, c.v[il], v_cur, n_embd_v, if own_swa { b.inp.v_idxs_swa } else { b.inp.v_idxs }));
        } else if c.v[il].p != 0 {
            let v_rows = ggml::view_2d(ctx, v_cur, n_embd_v, b.n_tokens, ggml::nb(v_cur, 2), 0);
            let v_dst = if n_stream > 1 { ggml::reshape_2d(ctx, c.v[il], ggml::ne(c.v[il], 0), ggml::ne(c.v[il], 1)) } else { c.v[il] };
            ggml::build_forward_expand(b.gf, ggml::set_rows(ctx, v_dst, v_rows, if own_swa { b.inp.v_idxs_swa } else { b.inp.v_idxs }));
        }
    }
    let cache_k = c.k[src];
    // MLA: no values of their own, a view of the keys' first values
    let mla = c.v[src].p == 0;
    let cache_v = if mla { cache_k } else { c.v[src] };
    let tk = ggml::tensor_type(cache_k);
    let tv = ggml::tensor_type(cache_v);
    let n_head_kv = hp.n_head_kv[il] as i64;
    let hk = model::head_k(hp, il);
    // MLA: the value is the key's first n_lora_kv values, whatever value_length says (Ling's 128)
    let hv = if mla { hp.n_lora_kv as i64 } else { model::head_v(hp, il) };
    // the cells of the ubatch's streams (get_k, get_v)
    let k = ggml::view_4d(ctx, cache_k, hk, n_head_kv, n_kv, b.n_stream,
                          ggml::row_size(tk, hk), ggml::row_size(tk, n_embd_k),
                          ggml::row_size(tk, n_embd_k * n_cells), ggml::row_size(tk, n_embd_k * n_cells) * b.s0);
    // transposed: [n_kv, n_head_kv, head] of a stream's [cells] rows, one per value element
    let v_trans = c.v_trans && !mla;
    let w_v = ggml::ne(cache_v, 0);
    let v = if mla { ggml::view_4d(ctx, k, hv, ggml::ne(k, 1), ggml::ne(k, 2), ggml::ne(k, 3), ggml::nb(k, 1), ggml::nb(k, 2), ggml::nb(k, 3), 0) }
            else if v_trans { ggml::view_4d(ctx, cache_v, n_kv, n_head_kv, hv, b.n_stream,
                                            ggml::row_size(tv, n_cells * hv), ggml::row_size(tv, n_cells),
                                            ggml::row_size(tv, n_cells * w_v), ggml::row_size(tv, n_cells * w_v) * b.s0) }
            else { ggml::view_4d(ctx, cache_v, hv, n_head_kv, n_kv, b.n_stream,
                                 ggml::row_size(tv, hv), ggml::row_size(tv, n_embd_v),
                                 ggml::row_size(tv, n_embd_v * n_cells), ggml::row_size(tv, n_embd_v * n_cells) * b.s0) };

    // qwen4exp's QSA: a list of cells per group of tokens
    let rows = if rows_in.p != 0 { rows_in } else if hp.is_swa[il] { b.inp.rows_swa } else { b.inp.rows };
    // with rows, or streams, the tokens split into slices, each attending to its own cells
    let n_slices = if rows.p != 0 { ggml::ne(rows, 1) } else { b.n_stream };
    let n_tps = ggml::ne(q, 2) / n_slices;
    let qs = ggml::view_4d(ctx, q, ggml::ne(q, 0), ggml::ne(q, 1), n_tps, n_slices,
                           ggml::nb(q, 1), ggml::nb(q, 2), ggml::nb(q, 2) * n_tps, 0);
    let qp = ggml::permute(ctx, qs, 0, 2, 1, 3);
    let kp = ggml::permute(ctx, k, 0, 2, 1, 3);
    let vp = ggml::permute(ctx, v, 0, 2, 1, 3);
    // DSA: the mask of the indexer's top k
    let mask = if mask_in.p != 0 { mask_in } else if hp.is_swa[il] { b.inp.mask_swa } else { b.inp.mask };
    // grok: no flash attention (llama_init_from_model turns it off); nor with it off
    // a bias by index (inkling2's relative positions) goes into flash attention, a dense one does not
    if kq_b.p != 0 || hp.arch == model::Arch.Grok || !c.flash_attn || (bias.p != 0 && bias_idxs.p == 0) {
        guard rows.p == 0 else { abort("attention over K/V rows needs flash attention"); }
        let out = build_attn_mha_no_fa(b, m, qp, kp, vp, if bias.p != 0 { bias } else { kq_b }, mask, kq_scale, sinks, v_mla, v_trans,
                                       bias_idxs, n_slices);
        if il == 0 { trace(b, "kqv_out-0", out); if v_cur.p != 0 { trace(b, "Vcur-0", v_cur); } }
        ggml::build_forward_expand(b.gf, out);
        return out;
    }
    let softcap: f32 = if hp.attn_soft_cap { hp.f_attn_logit_softcapping } else { 0.0 };
    var cur = if rows.p != 0 { ggml::flash_attn_ext_rows(ctx, qp, kp, vp, mask, rows, kq_scale, hp.f_max_alibi_bias, softcap) }
              else { ggml::flash_attn_ext(ctx, qp, kp, vp, mask, kq_scale, hp.f_max_alibi_bias, softcap) };
    fa_nodes.push(cur);
    fa_layers.push(il);
    fa_rows.push(rows.p != 0);
    if bias.p != 0 { ggml::flash_attn_ext_set_bias(cur, bias, bias_idxs); }
    if sinks.p != 0 { ggml::flash_attn_ext_add_sinks(cur, sinks); }
    ggml::prec_set_acc(cur, ggml::PREC_F32);
    if n_kv_max >= 0 { ggml::flash_attn_ext_set_n_kv_max(cur, n_kv_max as i32); }
    if v_mla.p != 0 {
        // MLA: each head's value out of the latent, [n_tokens] in dimension 1 for the product
        cur = ggml::permute(ctx, cur, 0, 2, 1, 3);
        cur = mm(b, v_mla, cur);
        cur = ggml::permute(ctx, cur, 0, 2, 1, 3);
        cur = ggml::cont(ctx, cur);
    }
    cur = ggml::reshape_2d(ctx, cur, ggml::ne(cur, 0) * ggml::ne(cur, 1), ggml::ne(cur, 2) * ggml::ne(cur, 3));
    if il == 0 { trace(b, "kqv_out-0", cur); if v_cur.p != 0 { trace(b, "Vcur-0", v_cur); } }
    ggml::build_forward_expand(b.gf, cur);
    return cur;
}

// build_attn of llm_graph_input_attn_no_cache: no cache, the batch's keys
// and values, padded with zeros to the mask's width (TAG_NO_CACHE_PAD);
// with flash attention cast to F16, as build_attn_mha casts them.
fn build_kqv_no_cache(b: Build&, m: model::Model&, c: Context&, il: i64, q: ggml::Tensor, k_cur: ggml::Tensor,
                      v_cur: ggml::Tensor, kq_scale: f32, kq_b: ggml::Tensor, sinks: ggml::Tensor,
                      v_mla: ggml::Tensor) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    ggml::build_forward_expand(b.gf, q);
    ggml::build_forward_expand(b.gf, k_cur);
    ggml::build_forward_expand(b.gf, v_cur);
    let mask = if hp.is_swa[il] { b.inp.mask_swa } else { b.inp.mask };
    let n_kv_pad = ggml::ne(mask, 0) - ggml::ne(k_cur, 2);
    let k = ggml::pad_ext(ctx, k_cur, 0, 0, n_kv_pad as i32, 0);
    let v = ggml::pad_ext(ctx, v_cur, 0, 0, n_kv_pad as i32, 0);
    let bias = if kq_b.p != 0 { ggml::pad_ext(ctx, kq_b, n_kv_pad as i32, 0, 0, 0) } else { kq_b };
    let qp = ggml::permute(ctx, q, 0, 2, 1, 3);
    var kp = ggml::permute(ctx, k, 0, 2, 1, 3);
    var vp = ggml::permute(ctx, v, 0, 2, 1, 3);
    guard c.flash_attn && bias.p == 0 && v_mla.p == 0 else {
        let out = build_attn_mha_no_fa(b, m, qp, kp, vp, bias, mask, kq_scale, sinks, v_mla);
        ggml::build_forward_expand(b.gf, out);
        return out;
    }
    kp = ggml::cast(ctx, kp, ggml::TYPE_F16);
    vp = ggml::cast(ctx, vp, ggml::TYPE_F16);
    let softcap: f32 = if hp.attn_soft_cap { hp.f_attn_logit_softcapping } else { 0.0 };
    var cur = ggml::flash_attn_ext(ctx, qp, kp, vp, mask, kq_scale, hp.f_max_alibi_bias, softcap);
    fa_nodes.push(cur);
    fa_layers.push(il);
    fa_rows.push(false);
    if sinks.p != 0 { ggml::flash_attn_ext_add_sinks(cur, sinks); }
    ggml::prec_set_acc(cur, ggml::PREC_F32);
    cur = ggml::reshape_2d(ctx, cur, ggml::ne(cur, 0) * ggml::ne(cur, 1), ggml::ne(cur, 2) * ggml::ne(cur, 3));
    ggml::build_forward_expand(b.gf, cur);
    return cur;
}

// Attention without flash attention (build_attn_mha); q, k: [head, n_tokens
// or n_kv, n_head], v the same or, v_trans, [n_kv, head, n_head]; the
// result: [head * n_head, n_tokens].
fn build_attn_mha_no_fa(b: Build&, m: model::Model&, q: ggml::Tensor, k: ggml::Tensor, v: ggml::Tensor,
                        bias: ggml::Tensor, mask_in: ggml::Tensor, kq_scale: f32, sinks: ggml::Tensor = ggml::NONE,
                        v_mla: ggml::Tensor = ggml::NONE, v_trans: bool = false,
                        bias_idxs: ggml::Tensor = ggml::NONE, n_stream: i64 = 1) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    // the bias added to the mask, in the mask's type; one by index made dense first: bias[idx[key, query], head, query]
    var mask = mask_in;
    if bias.p != 0 {
        var dense = bias;
        if bias_idxs.p != 0 {
            let table = ggml::cont(ctx, ggml::permute(ctx, bias, 1, 0, 2, 3));
            dense = ggml::get_rows(ctx, table, bias_idxs);
            dense = ggml::reshape_4d(ctx, dense, ggml::ne(q, 2), ggml::ne(bias_idxs, 0), ggml::ne(q, 1), n_stream);
            dense = ggml::permute(ctx, dense, 2, 0, 1, 3);
        }
        dense = ggml::cast(ctx, dense, ggml::tensor_type(mask));
        mask = ggml::add(ctx, dense, mask);
    }
    var kq = ggml::mul_mat(ctx, k, q);
    ggml::prec_set_acc(kq, ggml::PREC_BF16);     // as build_attn_mha
    if hp.arch == model::Arch.Grok {
        // the attention output multiplier, then 30 * tanh(kq / 30)
        kq = ggml::tanh(ctx, ggml::scale(ctx, kq, hp.f_attn_out_scale / hp.f_attn_logit_softcapping));
        kq = ggml::scale(ctx, kq, hp.f_attn_logit_softcapping);
    }
    if hp.attn_soft_cap {
        kq = ggml::scale(ctx, kq, 1.0 / hp.f_attn_logit_softcapping);
        kq = ggml::tanh(ctx, kq);
        kq = ggml::scale(ctx, kq, hp.f_attn_logit_softcapping);
    }
    kq = ggml::soft_max_ext(ctx, kq, mask, kq_scale, hp.f_max_alibi_bias);
    if sinks.p != 0 { ggml::soft_max_add_sinks(kq, sinks); }
    let vt = if v_trans { v } else { ggml::cont(ctx, ggml::transpose(ctx, v)) };
    var kqv = ggml::mul_mat(ctx, vt, kq);
    // MLA's absorption: each head's value out of the latent
    if v_mla.p != 0 { kqv = mm(b, v_mla, kqv); }
    let cur = ggml::permute(ctx, kqv, 0, 2, 1, 3);
    return ggml::cont_2d(ctx, cur, ggml::ne(cur, 0) * ggml::ne(cur, 1), ggml::ne(cur, 2) * ggml::ne(cur, 3));
}

// cpy_v with v_trans: v_cur [head, n_head_kv, n_tokens], its n_embd_v
// values of each token made contiguous (and padded to the cache's width),
// written element by element into cache (a stream's [cells] rows, one per
// value element) at v_idxs.
fn cpy_v_trans(b: Build&, cache: ggml::Tensor, v_cur_in: ggml::Tensor, n_embd_v: i64, v_idxs: ggml::Tensor) -> ggml::Tensor {
    let ctx = b.ctx;
    let n_tokens = ggml::ne(v_cur_in, 2);
    var v_cur = if ggml::row_size(ggml::tensor_type(v_cur_in), n_embd_v) == ggml::nb(v_cur_in, 2) { ggml::reshape_2d(ctx, v_cur_in, n_embd_v, n_tokens) }
                else { ggml::cont_2d(ctx, v_cur_in, n_embd_v, n_tokens) };
    if n_embd_v < ggml::ne(cache, 0) { v_cur = ggml::zero_pad(ctx, v_cur, (ggml::ne(cache, 0) - n_embd_v) as i32, 0, 0, 0); }
    let v_view = ggml::reshape_2d(ctx, cache, 1, ggml::nelements(cache));
    v_cur = ggml::reshape_2d(ctx, v_cur, 1, ggml::nelements(v_cur));
    return ggml::set_rows(ctx, v_view, v_cur, v_idxs);
}

// set_input_v_idxs with v_trans: the place of each value element of each
// token, its cache row r (a stream's first row plus the cell) taken apart
// into the stream's block of w rows of kv_size cells.
fn v_trans_idxs(rows: const i64[:], kv_size: i64, w: i64, out: i64[>..]&) {
    for r in rows {
        let strm = r / kv_size;
        let cell = r % kv_size;
        for j in w { out.push(strm * kv_size * w + j * kv_size + cell); }
    }
}

// The relative position bucket of x seen from y (llama_relative_position_bucket).
fn relative_position_bucket(x: i64, y: i64, n_buckets_in: i64, bidirectional: bool) -> i32 {
    let max_distance: i64 = 128;
    var n_buckets = n_buckets_in;
    if bidirectional { n_buckets >>= 1; }
    let max_exact = n_buckets >> 1;
    var relative_position = (x - y) as i32;
    var relative_bucket: i32 = 0;
    if bidirectional {
        relative_bucket += if relative_position > 0 { n_buckets as i32 } else { 0 };
        relative_position = abs(relative_position);
    } else {
        relative_position = -min(relative_position, 0);
    }
    // floorf(max_exact + logf(1.0 * rp / max_exact) * (n_buckets - max_exact) / log(1.0 * max_distance / max_exact))
    // the types of the C++: logf of a double, times an int64 in float, over a double log
    let rp: f64 = relative_position;
    let me: f64 = max_exact;
    let md: f64 = max_distance;
    let ratio: f64 = 1.0 * rp / me;
    let lf: f32 = log(ratio as f32);
    let nb: f32 = n_buckets - max_exact;
    let num: f32 = lf * nb;
    let den: f64 = log(1.0 * md / me);
    let large_f: f64 = me + num / den;
    var if_large = floor(large_f as f32) as i32;
    if_large = min(if_large, (n_buckets - 1) as i32);
    relative_bucket += if relative_position < max_exact { relative_position } else { if_large };
    return relative_bucket;
}

// The bias of the attention scores from the buckets (build_pos_bias): [n_kv, n_tokens, n_head].
fn build_pos_bias(b: Build&, pos_bucket: ggml::Tensor, attn_rel_b: ggml::Tensor) -> ggml::Tensor {
    let ctx = b.ctx;
    let p1d = ggml::reshape_1d(ctx, pos_bucket, ggml::ne(pos_bucket, 0) * ggml::ne(pos_bucket, 1));
    var bias = ggml::get_rows(ctx, attn_rel_b, p1d);
    bias = ggml::reshape_3d(ctx, bias, ggml::ne(bias, 0), ggml::ne(pos_bucket, 0), ggml::ne(pos_bucket, 1));
    bias = ggml::permute(ctx, bias, 2, 0, 1, 3);
    return ggml::cont(ctx, bias);
}

// A t5 feed-forward: GELU-gated with a gate, ReLU without.
fn build_ffn_t5(b: Build&, up_w: ggml::Tensor, gate_w: ggml::Tensor, down_w: ggml::Tensor, cur: ggml::Tensor) -> ggml::Tensor {
    let ctx = b.ctx;
    let up = mm(b, up_w, cur);
    let h = if gate_w.p != 0 { ggml::geglu_split(ctx, mm(b, gate_w, cur), up) } else { ggml::relu(ctx, up) };
    return mm(b, down_w, h);
}

// The decoder's cross attention over the encoder's output (build_attn with
// llm_graph_input_attn_cross): q from cur, k and v from cross_embd, each
// [n_embd_head, heads, rows]; cohere_asr_v2 norms q and k per head.
fn build_cross_attn(b: Build&, m: model::Model&, c: Context&, ly: model::Layer, il: i64, cur: ggml::Tensor, n_head_kv: i64,
                    kq_scale: f32) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_embd_head = hp.n_embd_head_v as i64;
    let embd_enc = b.inp.cross_embd;
    let n_enc = ggml::ne(embd_enc, 1);
    var q = mm(b, ly.wq_cross, cur);
    var k = mm(b, ly.wk_cross, embd_enc);
    var v = mm(b, ly.wv_cross, embd_enc);
    q = ggml::reshape_3d(ctx, q, n_embd_head, hp.n_head[il], b.n_tokens);
    k = ggml::reshape_3d(ctx, k, n_embd_head, n_head_kv, n_enc);
    v = ggml::reshape_3d(ctx, v, n_embd_head, n_head_kv, n_enc);
    if ly.attn_q_norm_cross.p != 0 { q = build_norm_rms(b, m, q, ly.attn_q_norm_cross, il); }
    if ly.attn_k_norm_cross.p != 0 { k = build_norm_rms(b, m, k, ly.attn_k_norm_cross, il); }
    ggml::build_forward_expand(b.gf, q);
    ggml::build_forward_expand(b.gf, k);
    ggml::build_forward_expand(b.gf, v);
    let qp = ggml::permute(ctx, q, 0, 2, 1, 3);
    let kp = ggml::permute(ctx, k, 0, 2, 1, 3);
    let vp = ggml::permute(ctx, v, 0, 2, 1, 3);
    var att = ggml::NONE;
    if c.flash_attn {
        att = ggml::flash_attn_ext(ctx, qp, ggml::cast(ctx, kp, ggml::TYPE_F16), ggml::cast(ctx, vp, ggml::TYPE_F16),
                                   b.inp.cross_mask, kq_scale, hp.f_max_alibi_bias, 0.0);
        ggml::prec_set_acc(att, ggml::PREC_F32);
        att = ggml::reshape_2d(ctx, att, ggml::ne(att, 0) * ggml::ne(att, 1), ggml::ne(att, 2) * ggml::ne(att, 3));
    } else {
        att = build_attn_mha_no_fa(b, m, qp, kp, vp, ggml::NONE, b.inp.cross_mask, kq_scale);
    }
    return mm(b, ly.wo_cross, att);
}

// models/cohere-asr-v2.cpp, the decoder: self-attention with q and k normed
// and NEOX rope, the cross attention over mtmd's embeddings, a gated FFN
fn build_cohere_asr_v2(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_embd_head = hp.n_embd_head_v as i64;
    assert(n_embd_head == hp.n_embd_head_k);
    let kq_scale: f32 = 1.0 / sqrt(n_embd_head as f32);
    let n_layer = hp.n_layer as i64;
    var inpL = inp_embd(b, m);
    for il in n_layer {
        let ly = m.layers[il];
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);
        {
            var q, k, v = build_qkv(b, m, ly, cur, il);
            q = build_norm_rms(b, m, q, ly.attn_q_norm, il);
            k = build_norm_rms(b, m, k, ly.attn_k_norm, il);
            q = rope(b, m, q, b.cp.freq_base, b.cp.freq_scale);
            k = rope(b, m, k, b.cp.freq_base, b.cp.freq_scale);
            cur = build_attn(b, m, c, il, ly.wo, ggml::NONE, q, k, v, kq_scale);
        }
        var inpCA = ggml::add(ctx, cur, inpL);
        // the cross attention, no rope, no GQA
        cur = build_norm_rms(b, m, inpCA, ly.attn_norm_cross, il);
        cur = build_cross_attn(b, m, c, ly, il, cur, hp.n_head[il], kq_scale);
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpCA = ggml::get_rows(ctx, inpCA, b.inp.out_ids);
        }
        let ffn_inp = ggml::add(ctx, cur, inpCA);
        cur = build_norm_rms(b, m, ffn_inp, ly.ffn_norm, il);
        cur = build_ffn_swiglu(b, ly, cur);
        inpL = l_out(b, ggml::add(ctx, cur, ffn_inp), il);
    }
    let cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    return lm_head(b, m, cur);
}

// models/t5.cpp, the decoder
fn build_t5_dec(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_embd_head = hp.n_embd_head_v as i64;
    let n_tokens = b.n_tokens;
    let n_layer = hp.dec_n_layer as i64;

    var inpL = inp_embd(b, m);
    for il in n_layer {
        let ly = m.layers[il];
        var inpSA = inpL;
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);
        {
            let q, k, v = build_qkv(b, m, ly, cur, il);
            let rel_b = if ly.attn_rel_b.p != 0 { ly.attn_rel_b } else { m.layers[0].attn_rel_b };
            let kq_b = build_pos_bias(b, b.inp.pos_bucket, rel_b);
            cur = add_bias(b, mm(b, ly.wo, build_kqv(b, m, c, il, q, k, v, 1.0, kq_b)), ly.bo);
        }
        cur = ggml::add(ctx, cur, inpSA);
        var inpCA = cur;
        cur = build_norm_rms(b, m, cur, ly.attn_norm_cross, il);
        cur = build_cross_attn(b, m, c, ly, il, cur, hp.n_head_kv[il], 1.0);
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpCA = ggml::get_rows(ctx, inpCA, b.inp.out_ids);
        }
        let ffn_inp = ggml::add(ctx, cur, inpCA);
        cur = build_norm_rms(b, m, ffn_inp, ly.ffn_norm, il);
        cur = build_ffn_t5(b, ly.ffn_up, ly.ffn_gate, ly.ffn_down, cur);
        inpL = l_out(b, ggml::add(ctx, cur, ffn_inp), il);
    }
    let cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    return lm_head(b, m, cur);
}

// models/t5.cpp, the encoder: its output for every token, [n_embd, n_tokens]
fn build_t5_enc(b: Build&, m: model::Model&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_embd_head = hp.n_embd_head_v as i64;
    let n_tokens = b.n_tokens;
    let n_layer = hp.n_layer as i64;

    var inpL = inp_embd(b, m);
    for il in n_layer {
        let ly = m.layers[il];
        var inpSA = inpL;
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm_enc, il);
        {
            var q = mm(b, ly.wq_enc, cur);
            var k = mm(b, ly.wk_enc, cur);
            var v = mm(b, ly.wv_enc, cur);
            q = ggml::reshape_3d(ctx, q, n_embd_head, hp.n_head[il], n_tokens);
            k = ggml::reshape_3d(ctx, k, n_embd_head, hp.n_head_kv[il], n_tokens);
            v = ggml::reshape_3d(ctx, v, n_embd_head, hp.n_head_kv[il], n_tokens);
            let rel_b = if ly.attn_rel_b_enc.p != 0 { ly.attn_rel_b_enc } else { m.layers[0].attn_rel_b_enc };
            var kq_b = build_pos_bias(b, b.inp.pos_bucket, rel_b);
            ggml::build_forward_expand(b.gf, q);
            ggml::build_forward_expand(b.gf, k);
            ggml::build_forward_expand(b.gf, v);
            // no cache: k, v and the bias padded with zeros to the mask's width
            let n_kv_pad = ggml::ne(b.inp.mask, 0) - ggml::ne(k, 2);
            k = ggml::pad_ext(ctx, k, 0, 0, n_kv_pad as i32, 0);
            v = ggml::pad_ext(ctx, v, 0, 0, n_kv_pad as i32, 0);
            kq_b = ggml::pad_ext(ctx, kq_b, n_kv_pad as i32, 0, 0, 0);
            let att = build_attn_mha_no_fa(b, m, ggml::permute(ctx, q, 0, 2, 1, 3), ggml::permute(ctx, k, 0, 2, 1, 3),
                                           ggml::permute(ctx, v, 0, 2, 1, 3), kq_b, b.inp.mask, 1.0);
            cur = mm(b, ly.wo_enc, att);
        }
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpSA = ggml::get_rows(ctx, inpSA, b.inp.out_ids);
        }
        let ffn_inp = ggml::add(ctx, cur, inpSA);
        cur = build_norm_rms(b, m, ffn_inp, ly.ffn_norm_enc, il);
        cur = build_ffn_t5(b, ly.ffn_up_enc, ly.ffn_gate_enc, ly.ffn_down_enc, cur);
        inpL = l_out(b, ggml::add(ctx, cur, ffn_inp), il);
    }
    return build_norm_rms(b, m, inpL, m.output_norm_enc, -1);
}

// Runs tokens, at positions 0.., through the model's encoder, without its
// causal mask, and keeps its output for the decoder's cross attention
// (llama_encode); false, with llama.cpp's error, when they are more than a
// ubatch (the encoder reads them in one pass).
// encode's batch, read in one pass: false (with llama.cpp's error) when it exceeds a ubatch
fn encoder_fits(c: Context&, n_tokens: i64) -> bool {
    guard n_tokens > c.n_ubatch else { return true; }
    write_stderr(str("encode: the encoder reads the batch in one pass, n_tokens = ", n_tokens, " > n_ubatch = ", c.n_ubatch,
                     ", increase n_ubatch (-ub)\n"));
    return false;
}

fn encode(c: Context&, m: model::Model&, tokens: const i32[:]) -> bool {
    let n_tokens = tokens.len;
    guard n_tokens > 0 else { abort("encode: no tokens"); }
    guard encoder_fits(c, n_tokens) else { return false; }
    if m.hp.arch == model::Arch.CohereAsrV2 { return encode_rows(c, m, tokens); }
    let n_kv = pad_to(n_tokens, 256);
    drop_graph();
    let gctx = ggml::init_graph(max_nodes() * ggml::tensor_overhead() + ggml::graph_overhead_custom(max_nodes(), false));
    var b = Build {
        ctx: gctx,
        cp: c.cp,
        gf: ggml::new_graph_custom(gctx, max_nodes(), false),
        n_tokens: n_tokens,
        n_kv: n_kv,
        n_kv_swa: n_kv,
        inp: Inputs {
            tokens: ggml::new_tensor_1d(gctx, ggml::TYPE_I32, n_tokens),
            embd: ggml::NONE,
            pos: ggml::NONE,
            out_ids: ggml::new_tensor_1d(gctx, ggml::TYPE_I32, n_tokens),
            kv_idxs: ggml::NONE,
            kv_idxs_swa: ggml::NONE,
            mask: ggml::new_tensor_2d(gctx, if c.flash_attn { ggml::TYPE_F16 } else { ggml::TYPE_F32 }, n_kv, n_tokens),
            mask_swa: ggml::NONE,
            s_copy: ggml::NONE,
            attn_scale: ggml::NONE,
            pos_bucket: ggml::new_tensor_2d(gctx, ggml::TYPE_I32, n_tokens, n_tokens),
            cross_embd: ggml::NONE,
            cross_mask: ggml::NONE,
            rows: ggml::NONE,
            rows_swa: ggml::NONE,
            prune_ids: ggml::NONE,
            prune_keep: ggml::NONE,
            out_mask: ggml::NONE,
            out_mask_swa: ggml::NONE,
        },
        tracing: false,
        traced: [],
    };
    on_sched(b, c, m);
    ggml::set_input(b.inp.tokens);
    ggml::set_input(b.inp.out_ids);
    ggml::set_input(b.inp.mask);
    ggml::set_input(b.inp.pos_bucket);
    let out = build_t5_enc(b, m);
    ggml::set_output(out);
    ggml::build_forward_expand(b.gf, out);
    guard alloc_graph(c, b.gf) else { abort("encode: failed to allocate the graph"); }

    ggml::backend_set_i32(b.inp.tokens, tokens);
    var ids: i32[>..] = [];
    for t in n_tokens { ids.push(t as i32); }
    ggml::backend_set_i32(b.inp.out_ids, ids);
    var mask: f32[>..] = [];
    for t in n_tokens { for j in n_kv { mask.push(if j < n_tokens { 0.0 } else { NEG_INF }); } }
    set_mask(b.inp.mask, mask);
    var buckets: i32[>..] = [];
    for j in n_tokens { for i in n_tokens { buckets.push(relative_position_bucket(i, j, m.hp.n_rel_attn_bkts, true)); } }
    ggml::backend_set_i32(b.inp.pos_bucket, buckets);

    guard compute_graph(c, m, b.gf, tokens.len > 1) else { abort("encode: graph compute failed"); }
    c.embd_enc.clear();
    c.embd_enc.resize(ggml::nelements(out), 0.0);
    ggml::backend_get_f32(out, c.embd_enc, 0);
    c.n_enc = n_tokens;
    c.enc_seqs = 1;                 // the tokens are sequence 0's
    ggml::free(gctx);
    return true;
}

// cohere_asr_v2's encoder (its graph<true>): the input's rows as they are,
// the tokens' embeddings, kept for the cross attention
fn encode_rows(c: Context&, m: model::Model&, tokens: const i32[:]) -> bool {
    let n_tokens = tokens.len;
    let gctx = ggml::init_graph(16 * ggml::tensor_overhead() + ggml::graph_overhead());
    let gf = ggml::new_graph(gctx);
    let inp = ggml::new_tensor_1d(gctx, ggml::TYPE_I32, n_tokens);
    ggml::set_input(inp);
    let out = ggml::cont(gctx, ggml::get_rows(gctx, m.tok_embd, inp));
    ggml::set_output(out);
    ggml::build_forward_expand(gf, out);
    guard alloc_graph(c, gf) else { abort("encode: failed to allocate the graph"); }
    ggml::backend_set_i32(inp, tokens);
    guard compute_graph(c, m, gf, n_tokens > 1) else { abort("encode: graph compute failed"); }
    var e: f32[>..] = [];
    e.resize(ggml::nelements(out), 0.0);
    ggml::backend_get_f32(out, e, 0);
    ggml::free(gctx);
    return encode_embd(c, m, e, n_tokens);
}

// llama_encode of embeddings (cohere_asr_v2's audio from mtmd), n_tokens rows of
// n_embd, sequence 0's: its encoder graph copies them, so they are kept as they are
fn encode_embd(c: Context&, m: model::Model&, embd: const f32[:], n_tokens: i64) -> bool {
    guard n_tokens > 0 else { abort("encode: no tokens"); }
    guard encoder_fits(c, n_tokens) else { return false; }
    guard m.hp.arch == model::Arch.CohereAsrV2 else { abort("encode: embeddings for this model: not ported yet"); }
    c.embd_enc.clear();
    c.embd_enc.append(embd[..n_tokens * m.hp.n_embd as i64]);
    c.n_enc = n_tokens;
    c.enc_seqs = 1;
    return true;
}

// The first layer's input (build_inp_embd): the graph has the three ways in
// of a ubatch and computes one (ggml_build_forward_select), so that it and
// its buffer are llama.cpp's whatever the batch holds: the token rows, the
// embeddings given (b.embd_in), and the mixed one, token rows set among
// given embeddings (b.n_mix of them). A model whose input is wider
// than n_embd (qwen3vl's deepstack features) has its token rows padded, and
// gets the first n_embd of each row. tok_scale scales the token rows only.
fn inp_embd(b: Build&, m: model::Model&, tok_scale: f32 = 1.0) -> ggml::Tensor {
    let ctx = b.ctx;
    let hp .= m.hp;
    let n_embd = hp.n_embd as i64;
    let n_embd_inp = n_embd * (1 + hp.n_deepstack_layers as i64);
    let n_tokens = b.n_tokens;
    let has_mixed = hp.arch != model::Arch.Limite && hp.arch != model::Arch.Cogvlm && hp.arch != model::Arch.Inkling2;      // llm_arch_supports_mixed_batch
    b.inp.embd = ggml::new_tensor_2d(ctx, ggml::TYPE_F32, n_embd_inp, n_tokens);
    ggml::set_input(b.inp.embd);
    // llm_graph_n_tok_rows: all of them unless the ubatch is mixed
    let n_tok_rows = if b.n_mix >= 0 { b.n_mix } else { n_tokens };
    var mixed_tokens = ggml::NONE;
    if has_mixed {
        mixed_tokens = ggml::new_tensor_1d(ctx, ggml::TYPE_I32, n_tok_rows);
        ggml::set_input(mixed_tokens);
        b.inp.mixed_tokens = mixed_tokens;
    }
    // the GET_ROWS first in the graph
    let embd0 = ggml::get_rows(ctx, m.tok_embd, b.inp.tokens);
    ggml::build_forward_order(b.gf, embd0);
    var embd2 = ggml::NONE;
    if has_mixed {
        embd2 = ggml::get_rows(ctx, m.tok_embd, mixed_tokens);
        ggml::build_forward_order(b.gf, embd2);
    }
    fn build_tok(tok: ggml::Tensor, ids: ggml::Tensor) -> ggml::Tensor {
        var cur = tok;
        // the LoRA adapters of the embeddings: B (not transposed) times A's rows
        for ad, i in lora::active {
            let k = lora::find(ad, m.tok_embd);
            if k < 0 { continue; }
            let p = lora::pairs[k];
            let delta = ggml::scale(ctx, ggml::mul_mat(ctx, p.b, ggml::get_rows(ctx, p.a, ids)),
                                    lora::scale_of(ad, p, lora::active_scale[i]));
            cur = ggml::add(ctx, cur, delta);
        }
        if n_embd_inp != n_embd { return ggml::pad_ext(ctx, cur, (n_embd_inp - n_embd) as i32, 0, 0, 0); }
        return cur;
    }
    var inps: ggml::Tensor[..3] = [];
    inps.push(build_tok(embd0, b.inp.tokens));
    inps.push(b.inp.embd);
    if has_mixed {
        let slots = ggml::new_tensor_1d(ctx, ggml::TYPE_I64, n_tok_rows);
        ggml::set_input(slots);
        let membd = ggml::new_tensor_2d(ctx, ggml::TYPE_F32, n_embd_inp, n_tokens);
        ggml::set_input(membd);
        b.inp.mixed_slots = slots;
        b.inp.mixed_embd = membd;
        // set_rows writes into its destination: a copy of the input
        let tok = build_tok(embd2, mixed_tokens);
        inps.push(ggml::set_rows(ctx, ggml::dup(ctx, membd), tok, slots));
    }
    guard b.n_mix < 0 || has_mixed else { abort("mixed token/embd ubatch is not supported here"); }
    var cur = ggml::build_forward_select(b.gf, inps, if b.n_mix >= 0 { 2 } else if b.embd_in { 1 } else { 0 });
    if n_embd_inp != n_embd { cur = ggml::view_2d(ctx, cur, n_embd, n_tokens, ggml::nb(cur, 1), 0); }
    b.t_inp_embd = cur;
    // granite's scale (f_embedding_scale); a deepstack model's scales the token rows only
    let scale_tok_only = hp.f_embedding_scale != 0.0 && hp.n_deepstack_layers > 0;
    if hp.f_embedding_scale != 0.0 && !scale_tok_only {
        if !ggml::is_contiguous(cur) { cur = ggml::cont(ctx, cur); }
        cur = ggml::scale(ctx, cur, hp.f_embedding_scale);
    }
    b.tok_scale = tok_scale * (if scale_tok_only { hp.f_embedding_scale } else { 1.0 });
    if b.tok_scale != 1.0 {
        b.inp.scale_rows = ggml::new_tensor_2d(ctx, ggml::TYPE_F32, 1, n_tokens);
        ggml::set_input(b.inp.scale_rows);
        if !ggml::is_contiguous(cur) { cur = ggml::cont(ctx, cur); }
        cur = ggml::mul(ctx, cur, b.inp.scale_rows);
    }
    // the embeddings made at once in the graph
    ggml::build_forward_expand(b.gf, cur);
    return cur;
}

fn rope(b: Build&, m: model::Model&, x: ggml::Tensor, freq_base: f32, freq_scale: f32,
        factors: ggml::Tensor = ggml::NONE, n_rot: i64 = -1) -> ggml::Tensor {
    let hp .= m.hp;
    let n_dims = if n_rot >= 0 { n_rot } else { hp.n_rot as i64 };
    return ggml::rope_ext(b.ctx, x, b.inp.pos, factors, n_dims as i32, hp.rope_type,
                          b.cp.n_ctx_orig as i32, freq_base, freq_scale, b.cp.ext_factor, b.cp.attn_factor,
                          b.cp.beta_fast, b.cp.beta_slow);
}

// models/apertus.cpp: Q and K normed before the rope, the feed-forward an up
// projection through xIELU; the logits past vocab_size_out -FLT_MAX.
fn build_apertus(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_embd_head = hp.n_embd_head_v as i64;
    assert(n_embd_head == hp.n_embd_head_k && n_embd_head == hp.n_rot);
    let n_layer = hp.n_layer as i64;
    let kq_scale = if hp.f_attention_scale == 0.0 { 1.0 / sqrt(n_embd_head as f32) } else { hp.f_attention_scale };
    var inpL = inp_embd(b, m);
    for il in n_layer {
        let ly = m.layers[il];
        var inpSA = inpL;
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);
        var q, k, v = build_qkv(b, m, ly, cur, il);
        q = build_norm_rms(b, m, q, ly.attn_q_norm, il);
        k = build_norm_rms(b, m, k, ly.attn_k_norm, il);
        let factors = rope_factors(m, c, ly);
        q = rope(b, m, q, b.cp.freq_base, b.cp.freq_scale, factors);
        k = rope(b, m, k, b.cp.freq_base, b.cp.freq_scale, factors);
        cur = build_attn(b, m, c, il, ly.wo, ly.bo, q, k, v, kq_scale);
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpSA = ggml::get_rows(ctx, inpSA, b.inp.out_ids);
        }
        let ffn_inp = ggml::add(ctx, cur, inpSA);
        cur = build_norm_rms(b, m, ffn_inp, ly.ffn_norm, il);
        let up = mm(b, ly.ffn_up, cur);
        cur = mm(b, ly.ffn_down, ggml::xielu(ctx, up, hp.xielu_alpha_n[il], hp.xielu_alpha_p[il], hp.xielu_beta[il], hp.xielu_eps[il]));
        inpL = l_out(b, ggml::add(ctx, cur, ffn_inp), il);
    }
    var cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    cur = lm_head(b, m, cur);
    let n_vocab = vocab::n_tokens();
    if hp.n_vocab_out > 0 && hp.n_vocab_out < n_vocab {
        let padding = ggml::fill(ctx, ggml::new_tensor_2d(ctx, ggml::TYPE_F32, n_vocab - hp.n_vocab_out, ggml::ne(cur, 1)), -3.4028234663852886e38);
        cur = ggml::concat(ctx, cur, padding, 0);
    }
    return cur;
}

// models/ergo.cpp
fn build_ergo(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_embd_head = hp.n_embd_head_v as i64;
    assert(n_embd_head == hp.n_embd_head_k);
    let n_layer = hp.n_layer as i64;
    let kq_scale = 1.0 / sqrt(n_embd_head as f32);
    var inpL = inp_embd(b, m);
    for il in n_layer {
        let ly = m.layers[il];
        var inpSA = inpL;
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);
        var q, k, v = build_qkv(b, m, ly, cur, il);
        q = build_norm_rms(b, m, q, ly.attn_q_norm, il);
        k = build_norm_rms(b, m, k, ly.attn_k_norm, il);
        if has_rope(hp, il) {
            let rp = rope_params(m, c, il);
            q = rope_rp(b, m, q, rp);
            k = rope_rp(b, m, k, rp);
        }
        cur = build_attn(b, m, c, il, ly.wo, ggml::NONE, q, k, v, kq_scale);
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpSA = ggml::get_rows(ctx, inpSA, b.inp.out_ids);
        }
        // the branch gate is merged into the post norm weight
        cur = build_norm_rms(b, m, cur, ly.attn_post_norm, il);
        let ffn_inp = ggml::add(ctx, cur, ggml::mul(ctx, inpSA, ly.attn_resid_scale));
        cur = build_norm_rms(b, m, ffn_inp, ly.ffn_norm, il);
        if il < hp.n_layer_dense_lead {
            cur = build_ffn_relu_sqr(b, ly, cur);
        } else {
            let moe_out = build_moe_ffn(b, m, ly, cur, Ffn.ReluSqr, hp.expert_weights_norm, hp.expert_weights_scale,
                                        hp.expert_gating_func, ggml::NONE, ggml::NONE, -1, -1, il, ly.ffn_post_exp_norm, hp.f_norm_rms_eps);
            var shexp = build_ffn_relu_sqr(b, model::Layer { ffn_up: ly.ffn_up_shexp, ffn_down: ly.ffn_down_shexp, .. }, cur);
            shexp = build_norm_rms(b, m, shexp, ly.ffn_post_shexp_norm, il);
            cur = ggml::add(ctx, moe_out, shexp);
        }
        cur = build_norm_rms(b, m, cur, ly.ffn_post_norm, il);
        inpL = l_out(b, ggml::add(ctx, cur, ggml::mul(ctx, ffn_inp, ly.ffn_resid_scale)), il);
    }
    let cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    return lm_head(b, m, cur);
}

// models/minicpm5-moe.cpp
fn build_minicpm5_moe(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_embd_head = hp.n_embd_head_v as i64;
    let n_layer = hp.n_layer as i64;
    let kq_scale = 1.0 / sqrt(n_embd_head as f32);
    var inpL = inp_embd(b, m);
    for il in n_layer {
        let ly = m.layers[il];
        var inpSA = inpL;
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);
        let attn_inp = cur;
        var q, k, v = build_qkv(b, m, ly, cur, il);
        let gate = mm(b, ly.attn_gate, attn_inp);
        let rp = rope_params(m, c, il);
        q = rope_rp(b, m, q, rp);
        k = rope_rp(b, m, k, rp);
        cur = build_kqv(b, m, c, il, q, k, v, kq_scale);
        // the attention's output times sigmoid(gate), before its projection
        cur = ggml::mul(ctx, cur, ggml::sigmoid(ctx, gate));
        cur = mm(b, ly.wo, cur);
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpSA = ggml::get_rows(ctx, inpSA, b.inp.out_ids);
        }
        let ffn_inp = ggml::add(ctx, cur, inpSA);
        cur = build_norm_rms(b, m, ffn_inp, ly.ffn_norm, il);
        if il >= hp.n_layer_dense_lead {
            let moe_out = build_moe_ffn(b, m, ly, cur, Ffn.Silu, hp.expert_weights_norm, hp.expert_weights_scale,
                                        hp.expert_gating_func, ggml::NONE, ggml::NONE, -1, -1, il);
            cur = if hp.n_expert_shared > 0 {
                ggml::add(ctx, moe_out, build_ffn_swiglu(b, model::Layer { ffn_up: ly.ffn_up_shexp, ffn_gate: ly.ffn_gate_shexp,
                                                                           ffn_down: ly.ffn_down_shexp, .. }, cur))
            } else { moe_out };
        } else {
            cur = build_ffn_swiglu(b, ly, cur);
        }
        inpL = l_out(b, ggml::add(ctx, cur, ffn_inp), il);
    }
    let cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    return lm_head(b, m, cur);
}

// Raon delta attention (raon1's build_rda_layer): kimi delta attention whose
// write gate differs from its erase gate, the ratio folded into V; Q and K
// L2-normed; the output RMS-normed and gated.
fn build_rda(b: Build&, m: model::Model&, c: Context&, ly: model::Layer, cur: ggml::Tensor, il: i64) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_tokens = b.n_tokens;
    let n_head = hp.n_head[0] as i64;
    let head_dim = hp.n_embd_head_kda as i64;
    let d_inner = n_head * head_dim;
    let d_conv = hp.ssm_d_conv as i64;
    let conv_states_all = c.r[il];
    let conv_state_all = build_rs(b, conv_states_all, ggml::ne(conv_states_all, 0));
    var q = kda_causal_conv1d(b, conv_states_all, conv_state_all, 0, mm(b, ly.wq, cur), ggml::NONE, ly.ssm_q_conv, d_conv, head_dim, n_head);
    var k = kda_causal_conv1d(b, conv_states_all, conv_state_all, 1, mm(b, ly.wk, cur), ggml::NONE, ly.ssm_k_conv, d_conv, head_dim, n_head);
    var v = kda_causal_conv1d(b, conv_states_all, conv_state_all, 2, mm(b, ly.wv, cur), ggml::NONE, ly.ssm_v_conv, d_conv, head_dim, n_head);
    // the decay gate (build_rda_gate) from x = f_b(f_a(cur)) + dt_b; ssm_a holds -exp(A_log)
    var g1 = ggml::add(ctx, mm(b, ly.ssm_f_b, mm(b, ly.ssm_f_a, cur)), ly.ssm_dt);
    g1 = ggml::mul(ctx, ggml::reshape_3d(ctx, g1, head_dim, n_head, n_tokens), ggml::reshape_3d(ctx, ly.ssm_a, 1, n_head, 1));
    if hp.kda_gate_lower_bound > -1.0 / 0.0 {
        // not a clamp: the bound swaps the activation
        g1 = ggml::scale(ctx, ggml::sigmoid(ctx, ggml::scale(ctx, g1, -1.0)), hp.kda_gate_lower_bound);
    } else {
        g1 = ggml::neg(ctx, ggml::softplus(ctx, ggml::neg(ctx, g1)));
    }
    g1 = ggml::reshape_4d(ctx, g1, head_dim, n_head, n_tokens / b.n_seqs, b.n_seqs);
    // erase gate sigmoid(beta), write gate sigmoid(beta + delta)
    var beta = ggml::reshape_4d(ctx, mm(b, ly.ssm_beta, cur), 1, n_head, n_tokens / b.n_seqs, b.n_seqs);
    let delta = ggml::reshape_4d(ctx, mm(b, ly.ssm_rda, cur), 1, n_head, n_tokens / b.n_seqs, b.n_seqs);
    let erase = ggml::softplus(ctx, ggml::neg(ctx, beta));
    let write = ggml::softplus(ctx, ggml::neg(ctx, ggml::add(ctx, beta, delta)));
    v = ggml::mul(ctx, v, ggml::exp(ctx, ggml::sub(ctx, erase, write)));
    beta = ggml::sigmoid(ctx, beta);
    // HF's F.normalize(eps=1e-6)
    q = ggml::l2_norm(ctx, q, 1e-6);
    k = ggml::l2_norm(ctx, k, 1e-6);
    var g2 = mm(b, ly.ssm_g, cur);
    var out = ggml::cont(ctx, kda_recurrent(b, m, c, il, q, k, v, g1, beta));
    g2 = ggml::reshape_3d(ctx, g2, head_dim, n_head, n_tokens);
    out = build_norm_rms(b, m, ggml::reshape_3d(ctx, out, head_dim, n_head, n_tokens), ly.ssm_norm, il);
    out = ggml::mul(ctx, out, ggml::sigmoid(ctx, g2));
    return mm(b, ly.wo, ggml::cont_2d(ctx, out, d_inner, n_tokens));
}

// raon1's mHC before a sublayer (build_hc_pre): the mixes over the streams'
// RMS; pre weighs the streams into the input, post the output into each
// stream, comb (the identity plus a doubly stochastic chart from (hc-1)^2
// Helmert coordinates) the streams into each other.
fn raon1_hc_pre(b: Build&, m: model::Model&, x: ggml::Tensor, hc_fn: ggml::Tensor, scale: ggml::Tensor, base: ggml::Tensor,
                helmert: ggml::Tensor, identity: ggml::Tensor, chart_base: ggml::Tensor,
                post: ggml::Tensor&, comb: ggml::Tensor&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let hc = hp.hc_mult as i64;
    let nm = hc - 1;
    let n_embd = hp.n_embd as i64;
    let nt = ggml::ne(x, 2);
    let flat = ggml::reshape_2d(ctx, x, n_embd * hc, nt);
    let rms = ggml::sqrt(ctx, ggml::scale_bias(ctx, ggml::mean(ctx, ggml::sqr(ctx, flat)), 1.0, hp.hc_eps));
    let mixes = ggml::div(ctx, mm(b, hc_fn, flat), rms);
    let pre = ggml::sigmoid(ctx, raon1_affine(ctx, mixes, scale, base, 0, hc, 0));
    post = ggml::scale(ctx, ggml::sigmoid(ctx, raon1_affine(ctx, mixes, scale, base, hc, hc, 1)), hp.hc_magnitude);
    let z = ggml::cont_3d(ctx, raon1_affine(ctx, mixes, scale, base, 2 * hc, nm * nm, 2), nm, nm, nt);
    var e = ggml::mul_mat(ctx, helmert, z);
    e = ggml::mul_mat(ctx, helmert, ggml::cont(ctx, ggml::transpose(ctx, e)));
    var ratio = ggml::neg(ctx, ggml::div(ctx, e, chart_base));
    ratio = ggml::reshape_2d(ctx, ratio, hc * hc, nt);
    var rho = ggml::pool_1d(ctx, ratio, ggml::OP_POOL_MAX, (hc * hc) as i32, (hc * hc) as i32, 0);
    rho = ggml::scale_bias(ctx, ggml::clamp(ctx, rho, 0.0, 1.0 / 0.0), 1.0, 1.0);
    rho = ggml::reshape_3d(ctx, rho, 1, 1, nt);
    let phi = ggml::add(ctx, ggml::div(ctx, e, rho), chart_base);
    let gamma = ggml::sigmoid(ctx, ggml::view_1d(ctx, scale, 1, 3 * ggml::nb(scale, 0)));
    comb = ggml::add(ctx, ggml::mul(ctx, ggml::sub(ctx, phi, identity), gamma), identity);
    return ggml::dsv4_hc_pre(ctx, x, pre);
}

// width mixes from offset on, times scale[si], plus their base
fn raon1_affine(ctx: ggml::Ctx, mixes: ggml::Tensor, scale: ggml::Tensor, base: ggml::Tensor, offset: i64, width: i64, si: i64) -> ggml::Tensor {
    let z = ggml::view_2d(ctx, mixes, width, ggml::ne(mixes, 1), ggml::nb(mixes, 1), offset * ggml::nb(mixes, 0));
    let a = ggml::view_1d(ctx, scale, 1, si * ggml::nb(scale, 0));
    let bs = ggml::view_1d(ctx, base, width, offset * ggml::nb(base, 0));
    return ggml::add(ctx, ggml::mul(ctx, z, a), bs);
}

// raon1's NoPE MLA layer (build_mla_layer): latents RMS-normed with their
// own epsilon, attention over the K-only cache with V from the latent, a
// sigmoid gate on the output.
fn build_raon1_mla(b: Build&, m: model::Model&, c: Context&, ly: model::Layer, cur: ggml::Tensor, il: i64) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_tokens = b.n_tokens;
    let n_head = hp.n_head[il] as i64;
    let nr = hp.n_rot as i64;
    let nk = hp.n_embd_head_k_mla as i64;
    let nn = nk - nr;
    let rank = hp.n_lora_kv as i64;
    let eps = hp.f_norm_rms_eps_latent;
    var q = ggml::mul(ctx, ggml::rms_norm(ctx, mm(b, ly.wq_a, cur), eps), ly.attn_q_a_norm);
    q = mm(b, ly.wq_b, q);
    let kv = mm(b, ly.wkv_a_mqa, cur);
    var latent = ggml::view_2d(ctx, kv, rank, n_tokens, ggml::nb(kv, 1), 0);
    latent = ggml::mul(ctx, ggml::rms_norm(ctx, latent, eps), ly.attn_kv_a_norm);
    // NoPE: the "rope" dims of q and k concatenated as they are
    let extra = ggml::view_3d(ctx, kv, nr, 1, n_tokens, ggml::nb(kv, 1), ggml::nb(kv, 1), rank * ggml::nb(kv, 0));
    var q_nope = ggml::view_3d(ctx, q, nn, n_head, n_tokens, nk * ggml::nb(q, 0), ggml::nb(q, 1), 0);
    let q_extra = ggml::view_3d(ctx, q, nr, n_head, n_tokens, nk * ggml::nb(q, 0), ggml::nb(q, 1), nn * ggml::nb(q, 0));
    q_nope = ggml::permute(ctx, q_nope, 0, 2, 1, 3);
    q_nope = mm(b, ly.wk_b, q_nope);
    q_nope = ggml::permute(ctx, q_nope, 0, 2, 1, 3);
    q = ggml::concat(ctx, q_nope, q_extra, 0);
    latent = ggml::reshape_3d(ctx, latent, rank, 1, n_tokens);
    let k = ggml::concat(ctx, latent, extra, 0);
    var out = build_kqv(b, m, c, il, q, k, latent, 1.0 / sqrt(nk as f32), ggml::NONE, ggml::NONE, ly.wv_b);
    out = ggml::mul(ctx, out, ggml::sigmoid(ctx, mm(b, ly.attn_gate, cur)));
    return mm(b, ly.wo, out);
}

// raon1's SiTU feed-forward (build_situ_ffn)
fn raon1_situ_ffn(b: Build&, m: model::Model&, cur: ggml::Tensor, up: ggml::Tensor, gate: ggml::Tensor, down: ggml::Tensor) -> ggml::Tensor {
    let u = mm(b, up, cur);
    let g = mm(b, gate, cur);
    return mm(b, down, kimi_k3_situ(b.ctx, g, u, m.hp.situ_beta, m.hp.situ_linear_beta));
}

// models/raon1-mini.cpp
fn build_raon1(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_tokens = b.n_tokens;
    let n_embd = hp.n_embd as i64;
    let hc = hp.hc_mult as i64;
    let nm = hc - 1;
    // the Helmert basis [nm, hc], the identity and the chart's base
    var helmert = ggml::NONE;
    for i in hc {
        var row = ggml::NONE;
        for j in nm {
            let v: f32 = (if i <= j { 1.0 } else if i == j + 1 { -((j + 1) as f32) } else { 0.0 }) / sqrt(((j + 1) * (j + 2)) as f32);
            let cell = ggml::fill(ctx, ggml::new_tensor_1d(ctx, ggml::TYPE_F32, 1), v);
            row = if row.p != 0 { ggml::concat(ctx, row, cell, 0) } else { cell };
        }
        row = ggml::reshape_2d(ctx, row, nm, 1);
        helmert = if helmert.p != 0 { ggml::concat(ctx, helmert, row, 1) } else { row };
    }
    let identity = ggml::diag(ctx, ggml::fill(ctx, ggml::new_tensor_1d(ctx, ggml::TYPE_F32, hc), 1.0));
    let chart_base = ggml::scale_bias(ctx, identity, 0.5, 0.5 / hc);

    var inp = inp_embd(b, m);
    inp = ggml::reshape_3d(ctx, inp, n_embd, 1, n_tokens);
    inp = ggml::repeat_4d(ctx, inp, n_embd, hc, n_tokens, 1);
    for il in n_layer {
        let ly = m.layers[il];
        var post = ggml::NONE;
        var comb = ggml::NONE;
        var cur = raon1_hc_pre(b, m, inp, ly.hc_attn_fn, ly.hc_attn_scale, ly.hc_attn_base, helmert, identity, chart_base, post, comb);
        cur = build_norm_rms(b, m, cur, ly.attn_norm, il);
        cur = if hp.is_recr[il] { build_rda(b, m, c, ly, cur, il) } else { build_raon1_mla(b, m, c, ly, cur, il) };
        inp = ggml::dsv4_hc_post(ctx, cur, inp, post, comb);
        cur = raon1_hc_pre(b, m, inp, ly.hc_ffn_fn, ly.hc_ffn_scale, ly.hc_ffn_base, helmert, identity, chart_base, post, comb);
        cur = build_norm_rms(b, m, cur, ly.ffn_norm, il);
        if il < hp.n_layer_dense_lead {
            cur = raon1_situ_ffn(b, m, cur, ly.ffn_up, ly.ffn_gate, ly.ffn_down);
        } else {
            var moe = build_moe_ffn(b, m, ly, cur, Ffn.Situ, hp.expert_weights_norm, hp.expert_weights_scale, hp.expert_gating_func,
                                    ggml::NONE, ggml::NONE, -1, -1, il);
            if ly.ffn_gate_shexp.p != 0 { moe = ggml::add(ctx, moe, raon1_situ_ffn(b, m, cur, ly.ffn_up_shexp, ly.ffn_gate_shexp, ly.ffn_down_shexp)); }
            cur = moe;
        }
        inp = l_out(b, ggml::dsv4_hc_post(ctx, cur, inp, post, comb), il);
    }
    // the streams' mean
    var cur = ggml::NONE;
    for i in hc {
        let x = ggml::view_2d(ctx, inp, n_embd, n_tokens, ggml::nb(inp, 2), i * ggml::nb(inp, 1));
        cur = if cur.p != 0 { ggml::add(ctx, cur, x) } else { x };
    }
    cur = ggml::scale(ctx, cur, 1.0 / hc);
    cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
    cur = build_norm_rms(b, m, cur, m.output_norm, -1);
    return lm_head(b, m, cur);
}

// hy_v4_flash: the weights keep the reference's interleaved rope pairs,
// the M-RoPE kernels need NeoX halves (q and k get the same reorder).
fn hf_rope_to_neox(ctx: ggml::Ctx, x: ggml::Tensor) -> ggml::Tensor {
    let n_rot = ggml::ne(x, 0);
    var y = ggml::reshape_4d(ctx, ggml::cont(ctx, x), 2, n_rot / 2, ggml::ne(x, 1), ggml::ne(x, 2));
    y = ggml::cont(ctx, ggml::permute(ctx, y, 1, 0, 2, 3));
    return ggml::reshape_3d(ctx, y, n_rot, ggml::ne(y, 2), ggml::ne(y, 3));
}

// hy_v4_flash's rope of x at pos (M-RoPE's four planes, the last one t):
// the base and scale given (the layer's, or the indexer's: the context's scale), the context's YaRN.
fn hf_rope(b: Build&, m: model::Model&, x: ggml::Tensor, pos: ggml::Tensor, n_rot: i64, freq_base: f32, freq_scale: f32) -> ggml::Tensor {
    let hp .= m.hp;
    if hp.rope_type == ggml::ROPE_TYPE_IMROPE {
        return ggml::rope_multi(b.ctx, hf_rope_to_neox(b.ctx, x), pos, ggml::NONE, n_rot as i32, hp.rope_sections, hp.rope_type,
                                b.cp.n_ctx_orig as i32, freq_base, freq_scale, b.cp.ext_factor,
                                b.cp.attn_factor, b.cp.beta_fast, b.cp.beta_slow);
    }
    return ggml::rope_ext(b.ctx, ggml::cont(b.ctx, x), pos, ggml::NONE, n_rot as i32, hp.rope_type, b.cp.n_ctx_orig as i32,
                          freq_base, freq_scale, b.cp.ext_factor, b.cp.attn_factor, b.cp.beta_fast, b.cp.beta_slow);
}

// the trailing n_rot of each indexer head roped, the front left as it is (build_indexer_rope)
fn hf_indexer_rope(b: Build&, m: model::Model&, x: ggml::Tensor, pos: ggml::Tensor, freq_base: f32) -> ggml::Tensor {
    let ctx = b.ctx;
    let n_idx = m.hp.indexer_head_size as i64;
    let n_rot = m.hp.n_rot as i64;
    let n_nope = n_idx - n_rot;
    let tx = ggml::tensor_type(x);
    let front = ggml::view_3d(ctx, x, n_nope, ggml::ne(x, 1), ggml::ne(x, 2), ggml::nb(x, 1), ggml::nb(x, 2), 0);
    let back = ggml::view_3d(ctx, x, n_rot, ggml::ne(x, 1), ggml::ne(x, 2), ggml::nb(x, 1), ggml::nb(x, 2), ggml::row_size(tx, n_nope));
    return ggml::concat(ctx, ggml::cont(ctx, front), hf_rope(b, m, back, pos, n_rot, freq_base, b.cp.freq_scale), 0);
}

// the cells a token of a sparse layer attends to (build_pool_select): its
// key's value and gate into the indexer's cache, every pool pooled from its
// members (a per-channel softmax of the gate plus a position embedding),
// normed and roped at its first member; the top pools by the lightning
// indexer and the token's own pool, as the fused top-k mask
fn hf_pool_select(b: Build&, m: model::Model&, c: Context&, ly: model::Layer, cur: ggml::Tensor, qr: ggml::Tensor, pos: ggml::Tensor,
                  freq_base: f32, il: i64) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_tokens = b.n_tokens;
    let n_ih = hp.indexer_n_head as i64;
    let n_idx = hp.indexer_head_size as i64;
    let kpool = hp.indexer_kpool as i64;
    let n_pool = ggml::ne(b.inp.hf_pool_idxs, 1);
    var iq = mm(b, ly.indexer_attn_q_b, qr);
    iq = ggml::reshape_3d(ctx, iq, n_idx, n_ih, n_tokens);
    iq = hf_indexer_rope(b, m, iq, pos, freq_base);
    var ik = mm(b, ly.indexer_attn_k, cur);
    ik = build_norm_rms(b, m, ik, ly.indexer_k_norm, il);
    let iv = mm(b, ly.indexer_kpool_value, ik);
    let ig = mm(b, ly.indexer_kpool_gate, ik);
    let packed = ggml::reshape_3d(ctx, ggml::concat(ctx, iv, ig, 0), 2 * n_idx, 1, n_tokens);
    let cache = c.k_lid[il];
    let rows_in = ggml::view_2d(ctx, packed, 2 * n_idx, n_tokens, ggml::nb(packed, 2), 0);
    ggml::build_forward_expand(b.gf, ggml::set_rows(ctx, cache, rows_in, b.inp.kv_idxs));
    let k_lid = ggml::view_2d(ctx, cache, 2 * n_idx, b.n_kv, ggml::nb(cache, 1), 0);
    var rows = ggml::get_rows(ctx, k_lid, ggml::reshape_1d(ctx, b.inp.hf_pool_idxs, kpool * n_pool));
    rows = ggml::reshape_3d(ctx, rows, 2 * n_idx, kpool, n_pool);
    var pv = ggml::view_3d(ctx, rows, n_idx, kpool, n_pool, ggml::nb(rows, 1), ggml::nb(rows, 2), 0);
    let pg = ggml::view_3d(ctx, rows, n_idx, kpool, n_pool, ggml::nb(rows, 1), ggml::nb(rows, 2), ggml::row_size(ggml::tensor_type(rows), n_idx));
    var logits = ggml::add(ctx, pg, ly.indexer_kpool_ape);
    logits = ggml::cont(ctx, ggml::permute(ctx, logits, 1, 0, 2, 3));
    var probs = ggml::soft_max(ctx, ggml::reshape_2d(ctx, logits, kpool, n_idx * n_pool));
    probs = ggml::reshape_3d(ctx, probs, kpool, n_idx, n_pool);
    pv = ggml::cont(ctx, ggml::permute(ctx, pv, 1, 0, 2, 3));
    var pooled = ggml::sum_rows(ctx, ggml::mul(ctx, probs, pv));
    pooled = ggml::reshape_2d(ctx, pooled, n_idx, n_pool);
    pooled = build_norm_rms(b, m, pooled, ly.indexer_comp_norm, il);
    pooled = hf_indexer_rope(b, m, ggml::reshape_3d(ctx, pooled, n_idx, 1, n_pool), b.inp.hf_pool_pos, freq_base);
    var weights = mm(b, ly.indexer_proj, cur);
    let n_w: f32 = n_idx * n_ih;
    weights = ggml::scale(ctx, weights, 1.0 / sqrt(n_w));
    let score = ggml::lightning_indexer(ctx, iq, pooled, weights, b.inp.hf_pool_mask);
    // the token's own pool is always kept, so it does not take a pick
    let n_top_pool = min(n_pool, hp.indexer_top_k / kpool - (if hp.indexer_kpool_select_tail { 1 } else { 0 }));
    let top_k = ggml::top_k(ctx, score, n_top_pool as i32);
    let tail = if hp.indexer_kpool_select_tail { b.inp.hf_tail_idxs } else { ggml::NONE };
    return ggml::top_k_mask(ctx, b.inp.mask, top_k, score, b.inp.hf_pool_idxs, tail);
}

// hy_v4_flash's Engram (build_engram): each looked-up row RMS-normed and
// scaled by its head's weight and validity, the key-value projection with a
// bias, deepseek41's gate per stream, the normed value times gamma, and an
// offset per stream; nothing for a token with no valid n-gram.
fn hf_engram(b: Build&, m: model::Model&, ly: model::Layer, x: ggml::Tensor, rows: ggml::Tensor, valid: ggml::Tensor) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let hc = hp.hc_mult as i64;
    let n_embd = hp.n_embd as i64;
    let nt = ggml::ne(x, 2);
    let n_cols = hp.ple_n_heads;
    let head_dim = hp.n_embd_per_layer as i64;
    // the reference's norms leave eps unset: fp32's machine epsilon
    let eps: f32 = 1.1920929e-07;
    var r = ggml::rms_norm(ctx, rows, eps);
    r = ggml::mul(ctx, r, ly.engram_lookup_norm);
    r = ggml::mul(ctx, r, ggml::reshape_3d(ctx, valid, 1, n_cols, nt));
    r = ggml::reshape_2d(ctx, r, head_dim * n_cols, nt);
    var kv = mm(b, ly.engram_kv, r);
    kv = ggml::add(ctx, ggml::reshape_3d(ctx, kv, n_embd, hc + 1, nt), ly.engram_kv_b);
    let key = ggml::cont(ctx, ggml::view_3d(ctx, kv, n_embd, hc, nt, ggml::nb(kv, 1), ggml::nb(kv, 2), 0));
    let value = ggml::cont(ctx, ggml::view_3d(ctx, kv, n_embd, 1, nt, ggml::nb(kv, 1), ggml::nb(kv, 2), hc * ggml::nb(kv, 1)));
    let egate = if ggml::is_quantized(ggml::tensor_type(ly.engram_gate)) { ggml::cast(ctx, ly.engram_gate, ggml::TYPE_F32) } else { ly.engram_gate };
    var dot = ggml::mul(ctx, ggml::mul(ctx, ggml::rms_norm(ctx, x, eps), ggml::rms_norm(ctx, key, eps)), egate);
    dot = ggml::scale(ctx, ggml::sum_rows(ctx, dot), 1.0 / sqrt(n_embd as f32));
    // sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot)); sign(0) = +1
    let mag = ggml::sqrt(ctx, ggml::clamp(ctx, ggml::abs(ctx, dot), 1e-6, 1.0 / 0.0));
    let sign = ggml::scale_bias(ctx, ggml::step(ctx, ggml::neg(ctx, dot)), -2.0, 1.0);
    let gate = ggml::sigmoid(ctx, ggml::mul(ctx, mag, sign));
    let signal = ggml::mul(ctx, ggml::rms_norm(ctx, value, eps), ly.engram_pre_gamma);
    let scale = ggml::add(ctx, ggml::repeat_4d(ctx, gate, n_embd, hc, nt, 1), ly.engram_hc_scale);
    var delta = ggml::mul(ctx, ggml::repeat_4d(ctx, signal, n_embd, hc, nt, 1), scale);
    var any = ggml::sum_rows(ctx, ggml::reshape_2d(ctx, valid, n_cols, nt));
    any = ggml::step(ctx, any);
    delta = ggml::mul(ctx, delta, ggml::reshape_3d(ctx, any, 1, 1, nt));
    return ggml::add(ctx, x, delta);
}

// hy_v4_flash's hyper-connection before a sublayer: hy_v4's mixes, the
// streams reduced by the fused op
fn hf_hc_pre(b: Build&, m: model::Model&, x: ggml::Tensor, hc_fn: ggml::Tensor, hc_scale: ggml::Tensor, hc_base: ggml::Tensor,
             post: ggml::Tensor&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let hc = hp.hc_mult as i64;
    let n_embd = hp.n_embd as i64;
    let nt = ggml::ne(x, 2);
    let flat = ggml::reshape_2d(ctx, x, hc * n_embd, nt);
    let mixes = mm(b, hc_fn, ggml::rms_norm(ctx, flat, hp.f_norm_rms_eps));
    let ts = ggml::tensor_type(hc_scale);
    let tb = ggml::tensor_type(hc_base);
    let tm = ggml::tensor_type(mixes);
    var pre = ggml::view_2d(ctx, mixes, hc, nt, ggml::nb(mixes, 1), 0);
    pre = ggml::mul(ctx, pre, ggml::view_1d(ctx, hc_scale, 1, 0));
    pre = ggml::add(ctx, pre, ggml::view_1d(ctx, hc_base, hc, 0));
    pre = ggml::scale_bias(ctx, ggml::sigmoid(ctx, pre), 1.0, hp.hc_eps);
    var p = ggml::view_2d(ctx, mixes, hc, nt, ggml::nb(mixes, 1), ggml::row_size(tm, hc));
    p = ggml::mul(ctx, p, ggml::view_1d(ctx, hc_scale, 1, ggml::row_size(ts, 1)));
    p = ggml::add(ctx, p, ggml::view_1d(ctx, hc_base, hc, ggml::row_size(tb, hc)));
    p = ggml::scale(ctx, ggml::sigmoid(ctx, p), hp.hc_magnitude);
    post = ggml::scale_bias(ctx, p, 1.0, hp.hc_eps);
    return ggml::dsv4_hc_pre(ctx, x, pre);
}

// models/hy-v4-flash.cpp
fn build_hy_v4_flash(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_tokens = b.n_tokens;
    let hc = hp.hc_mult as i64;
    let n_embd = hp.n_embd as i64;
    let n_embd_head_k = hp.n_embd_head_k_mla as i64;
    let n_rot = hp.n_rot as i64;
    let n_nope = n_embd_head_k - n_rot;
    let kv_lora_rank = hp.n_lora_kv as i64;
    let kq_scale = 1.0 / sqrt(n_embd_head_k as f32);
    let kpool = hp.indexer_kpool as i64;
    // IMROPE rotates the last pairs with the 4th position, the reference uses t there
    var pos = b.inp.pos;
    if hp.rope_type == ggml::ROPE_TYPE_IMROPE {
        pos = ggml::concat(ctx, ggml::view_1d(ctx, b.inp.pos, 3 * n_tokens, 0), ggml::view_1d(ctx, b.inp.pos, n_tokens, 0), 0);
    }
    // the indexer's pools: every cell can start one, plus a misaligned one per sequence
    let n_pool = b.n_kv / kpool + c.n_seq_max;
    b.inp.hf_pool_idxs = ggml::new_tensor_2d(ctx, ggml::TYPE_I32, kpool, n_pool);
    b.inp.hf_pool_pos = ggml::new_tensor_1d(ctx, ggml::TYPE_I32, n_pool * n_pos_per_embd(m));
    b.inp.hf_pool_mask = ggml::new_tensor_2d(ctx, ggml::TYPE_F16, n_pool, n_tokens);
    b.inp.hf_tail_idxs = ggml::new_tensor_2d(ctx, ggml::TYPE_I32, kpool, n_tokens);
    ggml::set_input(b.inp.hf_pool_idxs);
    ggml::set_input(b.inp.hf_pool_pos);
    ggml::set_input(b.inp.hf_pool_mask);
    ggml::set_input(b.inp.hf_tail_idxs);
    // Engram's gathers before the token embeddings
    var rows: ggml::Tensor[..64] = [];
    b.inp.engram_ids.clear();
    b.inp.engram_valid.clear();
    if !b.embd_in && hp.ple_n_heads > 0 {
        for il in n_layer {
            guard hp.is_ple[il] else { continue; }
            let ids = ggml::new_tensor_1d(ctx, ggml::TYPE_I32, hp.ple_n_heads * n_tokens);
            ggml::set_input(ids);
            b.inp.engram_ids.push(ids);
            let valid = ggml::new_tensor_1d(ctx, ggml::TYPE_F32, hp.ple_n_heads * n_tokens);
            ggml::set_input(valid);
            b.inp.engram_valid.push(valid);
            var r = ggml::get_rows(ctx, m.per_layer_tok_embd, ids);
            r = ggml::reshape_3d(ctx, r, hp.n_embd_per_layer, hp.ple_n_heads, n_tokens);
            ggml::build_forward_expand(b.gf, r);
            rows.push(r);
        }
    }
    let inp = inp_embd(b, m);
    var inpL = ggml::reshape_3d(ctx, inp, n_embd, 1, n_tokens);
    inpL = ggml::repeat_4d(ctx, inpL, n_embd, hc, n_tokens, 1);
    var e = 0;
    for il in n_layer {
        let ly = m.layers[il];
        let n_head = hp.n_head[il] as i64;
        // Engram writes into the streams before the attention's pre-mix reads them
        if hp.ple_n_heads > 0 && hp.is_ple[il] && rows.len > 0 {
            inpL = hf_engram(b, m, ly, inpL, rows[e], b.inp.engram_valid[e]);
            e++;
        }
        var residual = inpL;
        var post = ggml::NONE;
        var cur = hf_hc_pre(b, m, inpL, ly.hc_attn_fn, ly.hc_attn_scale, ly.hc_attn_base, post);
        cur = build_norm_rms(b, m, cur, ly.attn_norm, il);
        // the attention (build_attention)
        let freq_base = if hp.is_swa[il] { hp.rope_freq_base_train_swa } else { b.cp.freq_base };
        let qr = build_norm_rms(b, m, mm(b, ly.wq_a, cur), ly.attn_q_a_norm, il);
        let q = mm(b, ly.wq_b, qr);
        let qt = ggml::tensor_type(q);
        var q_nope = ggml::view_3d(ctx, q, n_nope, n_head, n_tokens, ggml::row_size(qt, n_embd_head_k), ggml::row_size(qt, n_embd_head_k) * n_head, 0);
        var q_pe = ggml::view_3d(ctx, q, n_rot, n_head, n_tokens, ggml::row_size(qt, n_embd_head_k), ggml::row_size(qt, n_embd_head_k) * n_head,
                                 ggml::row_size(qt, n_nope));
        let kv_cmpr_pe = mm(b, ly.wkv_a_mqa, cur);
        let kt = ggml::tensor_type(kv_cmpr_pe);
        var kv_cmpr = ggml::view_2d(ctx, kv_cmpr_pe, kv_lora_rank, n_tokens, ggml::row_size(kt, kv_lora_rank + n_rot), 0);
        var k_pe = ggml::view_3d(ctx, kv_cmpr_pe, n_rot, 1, n_tokens, ggml::row_size(kt, kv_lora_rank + n_rot),
                                 ggml::row_size(kt, kv_lora_rank + n_rot), ggml::row_size(kt, kv_lora_rank));
        if hp.rope_type == ggml::ROPE_TYPE_IMROPE {
            // build_rope's: the layer's scale (a sliding-window layer's its own)
            let rp = rope_params(m, c, il);
            q_pe = hf_rope(b, m, q_pe, pos, n_rot, freq_base, rp.freq_scale);
            k_pe = hf_rope(b, m, k_pe, pos, n_rot, freq_base, rp.freq_scale);
        } else {
            let rp = rope_params(m, c, il);
            q_pe = rope_rp(b, m, q_pe, rp);
            k_pe = rope_rp(b, m, k_pe, rp);
        }
        kv_cmpr = build_norm_rms(b, m, kv_cmpr, ly.attn_kv_a_norm, il);
        q_nope = ggml::permute(ctx, q_nope, 0, 2, 1, 3);
        var q_nope_absorbed = mm(b, ly.wk_b, q_nope);
        q_nope_absorbed = ggml::permute(ctx, q_nope_absorbed, 0, 2, 1, 3);
        let qcur = ggml::concat(ctx, q_nope_absorbed, q_pe, 0);
        kv_cmpr = ggml::reshape_3d(ctx, kv_cmpr, kv_lora_rank, 1, n_tokens);
        let kcur = ggml::concat(ctx, kv_cmpr, k_pe, 0);
        var sel = ggml::NONE;
        var n_kv_max: i64 = -1;
        if !hp.is_swa[il] {
            sel = hf_pool_select(b, m, c, ly, cur, qr, pos, freq_base, il);
            n_kv_max = hp.indexer_top_k;
        }
        var attn = build_kqv(b, m, c, il, qcur, kcur, kv_cmpr, kq_scale, ggml::NONE, ly.attn_sinks, ly.wv_b, sel, n_kv_max);
        attn = ggml::mul(ctx, attn, ggml::sigmoid(ctx, mm(b, ly.attn_gate, cur)));
        cur = build_norm_rms(b, m, mm(b, ly.wo, attn), ly.attn_post_norm, il);
        inpL = ggml::dsv4_hc_post(ctx, cur, residual, post, ggml::NONE);
        // the FFN
        residual = inpL;
        var post_ffn = ggml::NONE;
        cur = hf_hc_pre(b, m, inpL, ly.hc_ffn_fn, ly.hc_ffn_scale, ly.hc_ffn_base, post_ffn);
        cur = build_norm_rms(b, m, cur, ly.ffn_norm, il);
        if il < hp.n_layer_dense_lead {
            cur = build_ffn_swiglu(b, ly, cur);
        } else {
            // build_latent_moe: the router scores the full-width input, the experts take the latent one
            let logits = mm(b, ly.ffn_gate_inp, cur);
            let routed_in = if ly.ffn_routed_down.p != 0 { mm(b, ly.ffn_routed_down, cur) } else { cur };
            var moe_out = build_moe_ffn(b, m, ly, routed_in, Ffn.Silu, hp.expert_weights_norm, hp.expert_weights_scale, hp.expert_gating_func,
                                        logits, ggml::NONE, -1, -1, il);
            if ly.ffn_routed_up.p != 0 { moe_out = mm(b, ly.ffn_routed_up, moe_out); }
            cur = ggml::add(ctx, moe_out, build_ffn_swiglu(b, model::Layer { ffn_up: ly.ffn_up_shexp, ffn_gate: ly.ffn_gate_shexp,
                                                                             ffn_down: ly.ffn_down_shexp, .. }, cur));
        }
        cur = build_norm_rms(b, m, cur, ly.ffn_post_norm, il);
        inpL = l_out(b, ggml::dsv4_hc_post(ctx, cur, residual, post_ffn, ggml::NONE), il);
    }
    // the outputs' rows after all streams, then the head's mix (build_hc_head, the reduce unfused)
    var flat = ggml::reshape_2d(ctx, inpL, n_embd * hc, n_tokens);
    flat = ggml::get_rows(ctx, flat, b.inp.out_ids);
    let n_outputs = ggml::ne(flat, 1);
    inpL = ggml::reshape_3d(ctx, flat, n_embd, hc, n_outputs);
    let mixes = mm(b, m.hc_head_fn, ggml::rms_norm(ctx, ggml::reshape_2d(ctx, inpL, hc * n_embd, n_outputs), hp.f_norm_rms_eps));
    var pre = ggml::mul(ctx, mixes, m.hc_head_scale);
    pre = ggml::add(ctx, pre, m.hc_head_base);
    pre = ggml::scale_bias(ctx, ggml::sigmoid(ctx, pre), 1.0, hp.hc_eps);
    var cur = ggml::NONE;
    for ih in hc {
        let xh = ggml::view_2d(ctx, inpL, n_embd, n_outputs, ggml::nb(inpL, 2), ih * ggml::nb(inpL, 1));
        let wh = ggml::view_2d(ctx, pre, 1, n_outputs, ggml::nb(pre, 1), ih * ggml::nb(pre, 0));
        let t = ggml::mul(ctx, xh, wh);
        cur = if cur.p != 0 { ggml::add(ctx, cur, t) } else { t };
    }
    cur = build_norm_rms(b, m, cur, m.output_norm, -1);
    return lm_head(b, m, cur);
}

// hy_v4_flash's pools (llama_kv_cache::set_input_kpool): kpool consecutive
// cells of each sequence of the ubatch, by position then cell, shared by
// the sequences with the same members; the pooled key's position the first
// member's; each token sees the full pools of its sequence before its own,
// and its own pool's cells up to itself (its cell again for the rest).
fn set_hf_pool_inputs(b: Build&, m: model::Model&, pos: const i64[:], seqs: const u64[:], idxs: const i64[:]) {
    assert(n_stream == 1);
    let k = base_cache(0);
    let lo = caches[k].lo;
    let row0 = caches[k].row0;
    let kpool = m.hp.indexer_kpool as i64;
    let n_kv = b.n_kv;
    let n_tokens = pos.len;
    let n_pool = ggml::ne(b.inp.hf_pool_idxs, 1);
    let n_planes = n_pos_per_embd(m);
    var all: u64 = 0;
    for bits in seqs { all |= bits; }
    let dedup = popcount(all) > 1;
    var pidx: i32[>..] = [];
    var first: i64[>..] = [];
    // per sequence of the ubatch: its cells in order, each cell's rank, each group's pool
    var order: i64[>..] = [];
    var order_lo: i64[..64] = [];
    var order_n: i64[..64] = [];
    var rank: i64[>..] = [];
    var seq_pools: i64[>..] = [];
    var seq_pools_lo: i64[..64] = [];
    for s in 64 { order_lo.push(0); order_n.push(0); seq_pools_lo.push(0); }
    for s in 64 {
        let bit: u64 = 1 << s;
        guard all & bit != 0 else { continue; }
        var cells: i64[>..] = [];
        for j in n_kv {
            if cell_pos[lo + j] >= 0 && cell_seqs[lo + j] & bit != 0 { cells.push(j); }
        }
        sort(cells) { a, bb => cell_pos[lo + a] < cell_pos[lo + bb] || (cell_pos[lo + a] == cell_pos[lo + bb] && a < bb) };
        order_lo[s] = order.len;
        order_n[s] = cells.len;
        for j in cells { order.push(j); }
        seq_pools_lo[s] = seq_pools.len;
        var g = 0;
        while (g + 1) * kpool <= cells.len {
            var pk = first.len;
            if dedup {
                // a pool with the same members already made
                for q in first.len {
                    var same = true;
                    for mm_i in kpool { if pidx[q * kpool + mm_i] != cells[g * kpool + mm_i] as i32 { same = false; break; } }
                    if same { pk = q; break; }
                }
            }
            if pk == first.len {
                for mm_i in kpool { pidx.push(cells[g * kpool + mm_i] as i32); }
                first.push(cells[g * kpool]);
            }
            seq_pools.push(pk);
            g++;
        }
    }
    if first.len > n_pool { abort(str("the ubatch has ", first.len, " pools, the graph has room for ", n_pool)); }
    while pidx.len < kpool * n_pool { pidx.push(0); }
    var ppos: i32[>..] = [];
    for i in n_pool * n_planes { ppos.push(0); }
    for q, i in first {
        let t = cell_pos[lo + q] as i32;
        ppos[i] = t;
        // a text cell's 2D position is its position (no image is ported)
        if n_planes == 4 { ppos[n_pool + i] = t; ppos[2 * n_pool + i] = t; ppos[3 * n_pool + i] = t; }
    }
    var mask: f32[>..] = [];
    var tail: i32[>..] = [];
    for i in n_tokens {
        let s = ctz(seqs[i]);
        let cell = idxs[i] - row0;
        var r = -1;
        for q in order_n[s] { if order[order_lo[s] + q] == cell { r = q; break; } }
        assert(r >= 0);
        let group = r / kpool;
        let mrow = mask.len;
        for q in n_pool { mask.push(-1.0 / 0.0); }
        for g in group { mask[mrow + seq_pools[seq_pools_lo[s] + g]] = 0.0; }
        for mm_i in kpool {
            let rm = group * kpool + mm_i;
            tail.push(if rm <= r { order[order_lo[s] + rm] as i32 } else { cell as i32 });
        }
    }
    ggml::backend_set_i32(b.inp.hf_pool_idxs, pidx);
    ggml::backend_set_i32(b.inp.hf_pool_pos, ppos);
    ggml::backend_set_f16(b.inp.hf_pool_mask, mask);
    ggml::backend_set_i32(b.inp.hf_tail_idxs, tail);
}

// hy_v4_flash's Engram inputs (engram_hash): each Engram layer's rows of its
// table from the n-grams ending at each token (a history before the start
// or out of the map padded), and their validity (the token itself in the map)
fn set_hf_engram_inputs(b: Build&, m: model::Model&, tokens: const i32[:], pos: const i64[:], seqs: const u64[:]) {
    let hp .= m.hp;
    let n_gram = hp.ple_ngram_size as i64;
    let n_head = hp.ple_heads_per_ngram as i64;
    let n_cols = hp.ple_n_heads;
    let dead: i64 = -1;
    let pad_c = model::engram_token_map[hp.engram_pad_id] as i64;
    fn cid(t: i64) -> i64 { if t < 0 || t >= model::engram_token_map.len { dead } else { model::engram_token_map[t] } }
    for e in b.inp.engram_ids.len {
        var ids: i32[>..] = [];
        var valid: f32[>..] = [];
        for i in pos.len {
            let s = ctz(seqs[i]);
            let bit: u64 = 1 << s;
            let k = base_cache(s);
            var toks: u64[..16] = [];
            let c0 = if tokens.len > 0 { cid(tokens[i]) } else { dead };
            let is_dead = c0 == dead;
            toks.push(if is_dead { pad_c as u64 } else { c0 as u64 });
            for d in 1..n_gram {
                let c = if pos[i] - d < 0 { dead } else { cid(ple_tok_le(k, bit, pos[i] - d)) };
                toks.push(if c == dead { pad_c as u64 } else { c as u64 });
            }
            var rolling: u64 = toks[0] * hp.ple_mult[e * n_gram];
            let r0 = ids.len;
            for h in n_cols { ids.push(0); valid.push(0.0); }
            for o in 1..n_gram {
                rolling = rolling ^ (toks[o] * hp.ple_mult[e * n_gram + o]);
                for h in n_head {
                    let col = (o - 1) * n_head + h;
                    ids[r0 + col] = (rolling % hp.ple_head_vocab[e * n_cols + col] + hp.ple_head_off[e * n_cols + col]) as i32;
                    valid[r0 + col] = if is_dead { 0.0 } else { 1.0 };
                }
            }
        }
        ggml::backend_set_i32(b.inp.engram_ids[e], ids);
        ggml::backend_set_f32(b.inp.engram_valid[e], valid);
    }
}

// models/gemma3.cpp
fn build_gemma3(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_embd_head = hp.n_embd_head_k as i64;
    let n_layer = hp.n_layer as i64;

    var inpL = inp_embd(b, m, sqrt(hp.n_embd as f32));

    for il in n_layer {
        let ly = m.layers[il];
        let freq_base = if hp.is_swa[il] { hp.rope_freq_base_train_swa } else { b.cp.freq_base };
        let freq_scale = if hp.is_swa[il] { hp.rope_freq_scale_train_swa } else { b.cp.freq_scale };

        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);

        // self-attention
        var q, k, v = build_qkv(b, m, ly, cur, il);
        q = build_norm_rms(b, m, q, ly.attn_q_norm, il);
        q = rope(b, m, q, freq_base, freq_scale);
        k = build_norm_rms(b, m, k, ly.attn_k_norm, il);
        k = rope(b, m, k, freq_base, freq_scale);
        // ref: https://github.com/google/gemma_pytorch/blob/014acb7ac4563a5f77c76d7ff98f31b568c16508/gemma/model.py#L315
        q = ggml::scale(ctx, q, hp.f_attention_scale);
        cur = build_attn(b, m, c, il, ly.wo, ly.bo, q, k, v, 1.0);

        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpL = ggml::get_rows(ctx, inpL, b.inp.out_ids);
        }
        cur = build_norm_rms(b, m, cur, ly.attn_post_norm, il);
        let sa_out = ggml::add(ctx, cur, inpL);

        // feed-forward: GELU-gated, gate and up in parallel
        cur = build_norm_rms(b, m, sa_out, ly.ffn_norm, il);
        let up = mm(b, ly.ffn_up, cur);
        let gate = mm(b, ly.ffn_gate, cur);
        cur = mm(b, ly.ffn_down, ggml::geglu_split(ctx, gate, up));
        cur = build_norm_rms(b, m, cur, ly.ffn_post_norm, -1);
        inpL = l_out(b, ggml::add(ctx, cur, sa_out), il);
    }

    var cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    // gemma-embedding: no head, the hidden states the output
    if hp.arch == model::Arch.GemmaEmbedding {
        b.t_embd = cur;
        return cur;
    }
    cur = lm_head(b, m, cur);
    let cap = hp.f_final_logit_softcapping;
    if cap != 0.0 {
        cur = ggml::scale(ctx, cur, 1.0 / cap);
        cur = ggml::tanh(ctx, cur);
        cur = ggml::scale(ctx, cur, cap);
    }
    return cur;
}

// models/phi2.cpp
fn build_phi2(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_embd_head = hp.n_embd_head_v as i64;

    var inpL = inp_embd(b, m);
    for il in n_layer {
        let ly = m.layers[il];
        var attn_norm_output = build_norm_ln(b, m, inpL, ly.attn_norm, ly.attn_norm_b, il);
        var q, k, v = build_qkv(b, m, ly, attn_norm_output, il);
        q = rope(b, m, q, b.cp.freq_base, b.cp.freq_scale);
        k = rope(b, m, k, b.cp.freq_base, b.cp.freq_scale);
        q = ggml::scale(ctx, q, 1.0 / sqrt(n_embd_head as f32));
        var cur = build_attn(b, m, c, il, ly.wo, ly.bo, q, k, v, 1.0);
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpL = ggml::get_rows(ctx, inpL, b.inp.out_ids);
            attn_norm_output = ggml::get_rows(ctx, attn_norm_output, b.inp.out_ids);
        }
        // the feed-forward reads the attention's input
        var ffn = add_bias(b, mm(b, ly.ffn_up, attn_norm_output), ly.ffn_up_b);
        ffn = ggml::gelu(ctx, ffn);
        ffn = add_bias(b, mm(b, ly.ffn_down, ffn), ly.ffn_down_b);
        cur = ggml::add(ctx, cur, ffn);
        inpL = l_out(b, ggml::add(ctx, cur, inpL), il);
    }
    let cur = build_norm_ln(b, m, inpL, m.output_norm, m.output_norm_b, -1);
    return ggml::add(ctx, lm_head(b, m, cur), m.output_b);
}

// models/phi3.cpp
fn build_phi3(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_embd_head = hp.n_embd_head_v as i64;

    var inpL = inp_embd(b, m);
    for il in n_layer {
        let ly = m.layers[il];
        var residual = inpL;
        let factors = rope_factors(m, c, ly);
        let attn_norm_output = add_bias(b, build_norm_rms(b, m, inpL, ly.attn_norm, il), ly.attn_norm_b);
        var q, k, v = build_qkv(b, m, ly, attn_norm_output, il);
        q = rope(b, m, q, b.cp.freq_base, b.cp.freq_scale, factors);
        k = rope(b, m, k, b.cp.freq_base, b.cp.freq_scale, factors);
        q = ggml::scale(ctx, q, 1.0 / sqrt(n_embd_head as f32));
        var cur = build_attn(b, m, c, il, ly.wo, ly.bo, q, k, v, 1.0);
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            residual = ggml::get_rows(ctx, residual, b.inp.out_ids);
        }
        cur = ggml::add(ctx, cur, residual);
        residual = cur;
        cur = add_bias(b, build_norm_rms(b, m, cur, ly.ffn_norm, il), ly.ffn_norm_b);
        cur = if ly.ffn_gate_inp.p != 0 {
            // phimoe
            build_moe_ffn(b, m, ly, cur, Ffn.Silu, true, hp.expert_weights_scale, model::Gating.Softmax)
        } else {
            // SwiGLU over the two halves of up
            mm(b, ly.ffn_down, ggml::swiglu(ctx, mm(b, ly.ffn_up, cur)))
        };
        inpL = l_out(b, ggml::add(ctx, residual, cur), il);
    }
    let cur = add_bias(b, build_norm_rms(b, m, inpL, m.output_norm, -1), m.output_norm_b);
    return add_bias(b, lm_head(b, m, cur), m.output_b);
}

// models/stablelm.cpp
fn build_stablelm(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_embd_head = hp.n_embd_head_v as i64;

    var inpL = inp_embd(b, m);
    for il in n_layer {
        let ly = m.layers[il];
        var cur = build_norm_ln(b, m, inpL, ly.attn_norm, ly.attn_norm_b, il);
        var inpSA = cur;
        var q, k, v = build_qkv(b, m, ly, cur, il);
        if ly.attn_q_norm.p != 0 { q = build_norm_ln(b, m, q, ly.attn_q_norm, ggml::NONE, il); }
        if ly.attn_k_norm.p != 0 { k = build_norm_ln(b, m, k, ly.attn_k_norm, ggml::NONE, il); }
        q = rope(b, m, q, b.cp.freq_base, b.cp.freq_scale);
        k = rope(b, m, k, b.cp.freq_base, b.cp.freq_scale);
        cur = build_attn(b, m, c, il, ly.wo, ggml::NONE, q, k, v, 1.0 / sqrt(n_embd_head as f32));
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpL = ggml::get_rows(ctx, inpL, b.inp.out_ids);
            inpSA = ggml::get_rows(ctx, inpSA, b.inp.out_ids);
        }
        let ffn_inp = ggml::add(ctx, cur, inpL);
        // without its own norm the feed-forward reads the attention's normed input
        cur = if ly.ffn_norm.p != 0 { build_norm_ln(b, m, ffn_inp, ly.ffn_norm, ly.ffn_norm_b, il) } else { inpSA };
        cur = build_ffn_swiglu(b, ly, cur);
        inpL = l_out(b, ggml::add(ctx, cur, ffn_inp), il);
    }
    let cur = build_norm_ln(b, m, inpL, m.output_norm, m.output_norm_b, -1);
    return lm_head(b, m, cur);
}

// models/smollm3.cpp, models/granite.cpp: llama's graph; smollm3 skips the
// rope of every n_no_rope_layer_step-th layer, granite scales the
// embeddings, the residual branches and the logits.
fn build_smollm3_granite(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_embd_head = hp.n_embd_head_v as i64;
    assert(n_embd_head == hp.n_embd_head_k && n_embd_head == hp.n_rot);
    let n_layer = hp.n_layer as i64;
    let granite = hp.arch == model::Arch.Granite || hp.arch == model::Arch.GraniteMoe || hp.arch == model::Arch.Minicpm;
    let kq_scale: f32 = if hp.f_attention_scale == 0.0 { 1.0 / sqrt(n_embd_head as f32) } else { hp.f_attention_scale };

    // with deepstack features the embedding scale is the token rows' only
    var inpL = inp_embd(b, m);
    let n_embd = hp.n_embd as i64;
    for il in n_layer {
        let ly = m.layers[il];
        // granite vision: the feature that targets this layer, the first's being inpL
        if il > 0 && hp.deepstack_map.len > 0 && hp.deepstack_map[il] >= 0 {
            let ds = ggml::view_2d(ctx, b.t_inp_embd, n_embd, b.n_tokens, ggml::nb(b.t_inp_embd, 1),
                                   hp.deepstack_map[il] * n_embd * 4);
            inpL = ggml::add(ctx, inpL, ds);
        }
        var inpSA = inpL;
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);
        var q, k, v = build_qkv(b, m, ly, cur, il);
        let use_rope = if granite { hp.rope_finetuned }
                       else { (il + 1) % hp.n_no_rope_layer_step != 0 };
        if use_rope {
            let factors = if granite { rope_factors(m, c, ly) } else { ggml::NONE };
            q = rope(b, m, q, b.cp.freq_base, b.cp.freq_scale, factors);
            k = rope(b, m, k, b.cp.freq_base, b.cp.freq_scale, factors);
        }
        cur = build_attn(b, m, c, il, ly.wo, ly.bo, q, k, v, kq_scale);
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpSA = ggml::get_rows(ctx, inpSA, b.inp.out_ids);
        }
        if hp.f_residual_scale != 0.0 { cur = ggml::scale(ctx, cur, hp.f_residual_scale); }
        let ffn_inp = ggml::add(ctx, cur, inpSA);
        cur = build_norm_rms(b, m, ffn_inp, ly.ffn_norm, il);
        if ly.ffn_gate_inp.p != 0 {
            // granitemoe, and its shared expert
            let moe_out = build_moe_ffn(b, m, ly, cur, Ffn.Silu, true, hp.expert_weights_scale, model::Gating.Softmax);
            cur = if hp.n_ff_shexp > 0 {
                ggml::add(ctx, moe_out, build_ffn_swiglu(b, model::Layer { ffn_up: ly.ffn_up_shexp, ffn_gate: ly.ffn_gate_shexp,
                                                                           ffn_down: ly.ffn_down_shexp, .. }, cur))
            } else { moe_out };
        } else {
            cur = build_ffn_swiglu(b, ly, cur);
        }
        if hp.f_residual_scale != 0.0 { cur = ggml::scale(ctx, cur, hp.f_residual_scale); }
        inpL = l_out(b, ggml::add(ctx, cur, ffn_inp), il);
    }
    let cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    let logits = lm_head(b, m, cur);
    return if granite { ggml::scale(ctx, logits, 1.0 / hp.f_logit_scale) } else { logits };
}

// models/gpt2.cpp, starcoder.cpp, gptneox.cpp, starcoder2.cpp, bloom.cpp
fn build_classic(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_embd_head = hp.n_embd_head_v as i64;
    let n_layer = hp.n_layer as i64;
    let has_rope = hp.rope_type >= 0;
    // jais scales by 1/head, not 1/sqrt(head)
    let head: f32 = n_embd_head;
    let kq_scale: f32 = if hp.arch == model::Arch.Jais { 1.0 / head } else { 1.0 / sqrt(head) };

    var inpL = inp_embd(b, m);
    if m.pos_embd.p != 0 { inpL = ggml::add(ctx, inpL, ggml::get_rows(ctx, m.pos_embd, b.inp.pos)); }
    if m.tok_norm.p != 0 { inpL = build_norm_ln(b, m, inpL, m.tok_norm, m.tok_norm_b, 0); }
    for il in n_layer {
        let ly = m.layers[il];
        var cur = build_norm_ln(b, m, inpL, ly.attn_norm, ly.attn_norm_b, il);
        var q, k, v = build_qkv(b, m, ly, cur, il);
        if ly.attn_q_norm.p != 0 {
            // mpt: Q and K normed whole
            let n_head = hp.n_head[il] as i64;
            let n_head_kv = hp.n_head_kv[il] as i64;
            q = ggml::reshape_2d(ctx, q, n_embd_head * n_head, b.n_tokens);
            k = ggml::reshape_2d(ctx, k, n_embd_head * n_head_kv, b.n_tokens);
            q = build_norm_ln(b, m, q, ly.attn_q_norm, ly.attn_q_norm_b, il);
            k = build_norm_ln(b, m, k, ly.attn_k_norm, ly.attn_k_norm_b, il);
            q = ggml::reshape_3d(ctx, q, n_embd_head, n_head, b.n_tokens);
            k = ggml::reshape_3d(ctx, k, n_embd_head, n_head_kv, b.n_tokens);
        }
        if has_rope {
            q = rope(b, m, q, b.cp.freq_base, b.cp.freq_scale);
            k = rope(b, m, k, b.cp.freq_base, b.cp.freq_scale);
        }
        cur = build_attn(b, m, c, il, ly.wo, ly.bo, q, k, v, kq_scale);
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpL = ggml::get_rows(ctx, inpL, b.inp.out_ids);
        }
        if hp.use_par_res {
            // the feed-forward reads the layer's input, not the attention's output
            let attn_out = cur;
            cur = build_norm_ln(b, m, inpL, ly.ffn_norm, ly.ffn_norm_b, il);
            cur = build_ffn_gelu(b, ly, cur);
            cur = ggml::add(ctx, cur, inpL);
            inpL = l_out(b, ggml::add(ctx, cur, attn_out), il);
        } else {
            let ffn_inp = ggml::add(ctx, cur, inpL);
            cur = build_norm_ln(b, m, ffn_inp, ly.ffn_norm, ly.ffn_norm_b, il);
            cur = if hp.arch == model::Arch.Jais { build_ffn_swiglu(b, ly, cur) }
                  else if hp.arch == model::Arch.Nemotron || hp.arch == model::Arch.Jais2 { build_ffn_relu_sqr(b, ly, cur) }
                  else { build_ffn_gelu(b, ly, cur) };
            inpL = l_out(b, ggml::add(ctx, cur, ffn_inp), il);
        }
    }
    let cur = build_norm_ln(b, m, inpL, m.output_norm, m.output_norm_b, -1);
    return add_bias(b, lm_head(b, m, cur), m.output_b);    // gpt2's output.bias
}

// models/bert.cpp (bert, nomic-bert): an encoder; the embeddings of the tokens, of the
// first token type and (bert) of the positions, normed; each layer's output added to its
// input and normed after the attention and after the feed-forward. No head: the output is
// the hidden states (t_embd).
fn build_bert(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_embd_head = hp.n_embd_head_v as i64;
    let n_layer = hp.n_layer as i64;
    let bert = hp.arch == model::Arch.Bert;
    // the roped ones
    let nomic = hp.arch == model::Arch.NomicBert || hp.arch == model::Arch.NomicBertMoe || hp.arch == model::Arch.JinaBertV3;
    // the positions' rows first in the graph (ggml_build_forward_order)
    var embd_pos = ggml::NONE;
    if bert {
        embd_pos = ggml::get_rows(ctx, m.pos_embd, b.inp.pos);
        ggml::build_forward_order(b.gf, embd_pos);
    }
    var inpL = inp_embd(b, m);
    // the token types: all of them 0 ("sentence A")
    if m.type_embd.p != 0 { inpL = ggml::add(ctx, inpL, ggml::view_1d(ctx, m.type_embd, hp.n_embd as i64, 0)); }
    if bert { inpL = ggml::add(ctx, embd_pos, inpL); }
    inpL = build_norm_ln(b, m, inpL, m.tok_norm, m.tok_norm_b, 0);
    let head: f32 = n_embd_head;
    for il in n_layer {
        let ly = m.layers[il];
        var q, k, v = build_qkv(b, m, ly, inpL, il);
        // jina-bert-v2: Q and K normed whole
        let n_head = hp.n_head[il] as i64;
        let n_head_kv = hp.n_head_kv[il] as i64;
        if ly.attn_q_norm.p != 0 {
            q = ggml::reshape_2d(ctx, q, n_embd_head * n_head, b.n_tokens);
            q = build_norm_ln(b, m, q, ly.attn_q_norm, ly.attn_q_norm_b, il);
            q = ggml::reshape_3d(ctx, q, n_embd_head, n_head, b.n_tokens);
        }
        if ly.attn_k_norm.p != 0 {
            k = ggml::reshape_2d(ctx, k, n_embd_head * n_head_kv, b.n_tokens);
            k = build_norm_ln(b, m, k, ly.attn_k_norm, ly.attn_k_norm_b, il);
            k = ggml::reshape_3d(ctx, k, n_embd_head, n_head_kv, b.n_tokens);
        }
        if nomic {
            q = rope(b, m, q, b.cp.freq_base, b.cp.freq_scale);
            k = rope(b, m, k, b.cp.freq_base, b.cp.freq_scale);
        }
        var cur = build_attn(b, m, c, il, ly.wo, ly.bo, q, k, v, 1.0 / sqrt(head));
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpL = ggml::get_rows(ctx, inpL, b.inp.out_ids);
        }
        cur = ggml::add(ctx, cur, inpL);
        cur = build_norm_ln(b, m, cur, ly.attn_norm, ly.attn_norm_b, il);     // attn_output_norm
        if ly.attn_norm_2.p != 0 {
            cur = ggml::add(ctx, cur, inpL);
            cur = build_norm_ln(b, m, cur, ly.attn_norm_2, ly.attn_norm_2_b, il);
        }
        let ffn_inp = cur;
        if model::bert_moe_layer(hp, il) {
            cur = build_moe_ffn(b, m, ly, cur, Ffn.Gelu, false, hp.expert_weights_scale, model::Gating.Softmax, ggml::NONE, ggml::NONE, -1, -1, il);
        } else if bert || hp.arch == model::Arch.NomicBertMoe || hp.arch == model::Arch.JinaBertV3 {
            cur = build_ffn_gelu(b, ly, cur);
        } else if !nomic {
            // jina-bert-v2: GELU, by a gate beside the up (LLM_FFN_PAR), or GEGLU when the
            // up holds the gate too
            let up = add_bias(b, mm(b, ly.ffn_up, cur), ly.ffn_up_b);
            let h = if ly.ffn_gate.p != 0 { ggml::geglu_split(ctx, mm(b, ly.ffn_gate, cur), up) }
                    else if ggml::ne(ly.ffn_up, 1) != hp.n_ff[il] as i64 { ggml::geglu(ctx, up) }
                    else { ggml::gelu(ctx, up) };
            cur = add_bias(b, mm(b, ly.ffn_down, h), ly.ffn_down_b);
        } else {
            // build_ffn(up, gate, down, LLM_FFN_SILU, LLM_FFN_PAR): no biases, up made first
            let up = mm(b, ly.ffn_up, cur);
            let gate = mm(b, ly.ffn_gate, cur);
            cur = mm(b, ly.ffn_down, ggml::swiglu_split(ctx, gate, up));
        }
        cur = ggml::add(ctx, cur, ffn_inp);
        inpL = build_norm_ln(b, m, cur, ly.ffn_norm, ly.ffn_norm_b, il);     // layer_output_norm
    }
    b.t_embd = inpL;
    return inpL;
}

// models/tiny-voca.cpp: one bidirectional stack (the phoneme encoder, and the
// frame stacks of the mmproj); each layer a LayerNorm, the roped attention
// (biased), then a LayerNorm, a depthwise convolution over each sequence's
// positions (7 taps, gathered by conv_idx, a zero row past the edges) and a
// GELU feed-forward; the output normed, its logits through the token
// embeddings, unused.
fn build_tiny_voca(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_embd = hp.n_embd as i64;
    let n_embd_head = hp.n_embd_head_v as i64;
    assert(n_embd_head == hp.n_embd_head_k);
    let n_tokens = b.n_tokens;
    // mtmd's frame stacks: embeddings alone, no token table
    var inpL = if m.tok_embd.p != 0 { inp_embd(b, m) } else { ggml::NONE };
    if m.tok_embd.p == 0 {
        b.inp.embd = ggml::new_tensor_2d(ctx, ggml::TYPE_F32, n_embd, n_tokens);
        ggml::set_input(b.inp.embd);
        inpL = b.inp.embd;
    }
    let d_conv = ggml::ne(m.layers[0].ssm_conv1d, 0);
    b.inp.conv_idx = ggml::new_tensor_1d(ctx, ggml::TYPE_I32, d_conv * n_tokens);
    ggml::set_input(b.inp.conv_idx);
    for il in hp.n_layer as i64 {
        let ly = m.layers[il];
        var cur = build_norm_ln(b, m, inpL, ly.attn_norm, ly.attn_norm_b, il);
        var q, k, v = build_qkv(b, m, ly, cur, il);
        q = rope(b, m, q, b.cp.freq_base, b.cp.freq_scale, ggml::NONE);
        k = rope(b, m, k, b.cp.freq_base, b.cp.freq_scale, ggml::NONE);
        cur = build_attn(b, m, c, il, ly.wo, ly.bo, q, k, v, 1.0 / sqrt(n_embd_head as f32));
        let ffn_inp = ggml::add(ctx, cur, inpL);
        cur = build_norm_ln(b, m, ffn_inp, ly.ffn_norm, ly.ffn_norm_b, il);
        {
            var x = ggml::zero_pad(ctx, cur, 0, 1, 0, 0);
            x = ggml::get_rows(ctx, x, b.inp.conv_idx);
            x = ggml::reshape_3d(ctx, x, n_embd, d_conv, n_tokens);
            let w = ggml::cont(ctx, ggml::transpose(ctx, ly.ssm_conv1d));
            x = ggml::mul(ctx, x, ggml::reshape_3d(ctx, w, n_embd, d_conv, 1));
            x = ggml::sum_rows(ctx, ggml::cont(ctx, ggml::permute(ctx, x, 1, 0, 2, 3)));
            cur = ggml::add(ctx, ggml::reshape_2d(ctx, x, n_embd, n_tokens), ly.ssm_conv1d_b);
        }
        cur = add_bias(b, mm(b, ly.ffn_up, cur), ly.ffn_up_b);
        cur = ggml::gelu_erf(ctx, cur);
        cur = add_bias(b, mm(b, ly.ffn_down, cur), ly.ffn_down_b);
        inpL = ggml::add(ctx, cur, ffn_inp);
    }
    var cur = build_norm_ln(b, m, inpL, m.output_norm, m.output_norm_b, -1);
    cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
    b.t_embd = cur;
    // (the frame stacks' logits are not read: none)
    return if m.output.p != 0 { mm(b, m.output, cur) } else { cur };
}

// models/kokoro.cpp: the positions' rows first (ggml_build_forward_order), the token
// embeddings cut to their width plus the positions, normed and projected to n_embd; then
// bert's layers (no rope, GELU), the one layer each time
fn build_kokoro(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_embd_head = hp.n_embd_head_v as i64;
    let n_layer = hp.n_layer as i64;
    let n_embd_tok = ggml::ne(m.pos_embd, 0);
    let embd_pos = ggml::get_rows(ctx, m.pos_embd, b.inp.pos);
    ggml::build_forward_order(b.gf, embd_pos);
    var inpL = inp_embd(b, m);
    inpL = ggml::cont(ctx, ggml::view_2d(ctx, inpL, n_embd_tok, b.n_tokens, ggml::nb(inpL, 1), 0));
    inpL = ggml::add(ctx, inpL, embd_pos);
    inpL = build_norm_ln(b, m, inpL, m.tok_norm, m.tok_norm_b, 0);
    inpL = ggml::add(ctx, mm(b, m.tok_embd_proj, inpL), m.tok_embd_proj_b);
    let head: f32 = n_embd_head;
    for il in n_layer {
        let ly = m.layers[il];
        let q, k, v = build_qkv(b, m, ly, inpL, il);
        var cur = build_attn(b, m, c, il, ly.wo, ly.bo, q, k, v, 1.0 / sqrt(head));
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpL = ggml::get_rows(ctx, inpL, b.inp.out_ids);
        }
        cur = ggml::add(ctx, cur, inpL);
        cur = build_norm_ln(b, m, cur, ly.attn_norm, ly.attn_norm_b, il);
        let ffn_inp = cur;
        cur = build_ffn_gelu(b, ly, cur);
        cur = ggml::add(ctx, cur, ffn_inp);
        inpL = build_norm_ln(b, m, cur, ly.ffn_norm, ly.ffn_norm_b, il);
    }
    // no head of its own: the token table's logits, for a sampler
    return lm_head(b, m, inpL);
}

// models/modern-bert.cpp: pre-norm layers (LayerNorms without bias, the first layer's
// attention unnormed), the rope of each layer's kind, GEGLU (erf) feed-forwards; the hidden
// states normed are the output
fn build_modern_bert(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_embd_head = hp.n_embd_head_v as i64;
    let n_layer = hp.n_layer as i64;
    let head: f32 = n_embd_head;
    var inpL = inp_embd(b, m);
    inpL = build_norm_ln(b, m, inpL, m.tok_norm, ggml::NONE, 0);
    for il in n_layer {
        let ly = m.layers[il];
        var cur = inpL;
        if ly.attn_norm.p != 0 { cur = build_norm_ln(b, m, inpL, ly.attn_norm, ggml::NONE, il); }
        var q, k, v = build_qkv(b, m, ly, cur, il);
        // get_rope_freq_base/scale: the window's for a layer of the window
        let freq_base = if hp.is_swa[il] { hp.rope_freq_base_train_swa } else { b.cp.freq_base };
        let freq_scale = if hp.is_swa[il] { hp.rope_freq_scale_train_swa } else { b.cp.freq_scale };
        q = rope(b, m, q, freq_base, freq_scale);
        k = rope(b, m, k, freq_base, freq_scale);
        cur = build_attn(b, m, c, il, ly.wo, ggml::NONE, q, k, v, 1.0 / sqrt(head));
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpL = ggml::get_rows(ctx, inpL, b.inp.out_ids);
        }
        let ffn_inp = ggml::add(ctx, cur, inpL);
        cur = build_norm_ln(b, m, ffn_inp, ly.ffn_norm, ggml::NONE, il);
        cur = mm(b, ly.ffn_down, ggml::geglu_erf(ctx, mm(b, ly.ffn_up, cur)));
        inpL = ggml::add(ctx, cur, ffn_inp);
    }
    let out = build_norm_ln(b, m, inpL, m.output_norm, ggml::NONE, -1);
    b.t_embd = out;
    return out;
}

// models/gemma-embedding2.cpp: gemma4's dense layers without causality, their per-layer inputs
// projected from the embeddings; the hidden states normed and projected (output) are the output
fn build_gemma_embedding2(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_tokens = b.n_tokens;
    let n_embd_f: f32 = hp.n_embd;
    let n_epl = hp.n_embd_per_layer as i64;
    var inpL = inp_embd(b, m, sqrt(n_embd_f));
    // build_inp_per_layer
    var inp_per_layer = mm(b, m.per_layer_model_proj, inpL);
    inp_per_layer = ggml::scale(ctx, inp_per_layer, 1.0 / sqrt(n_embd_f));
    inp_per_layer = ggml::reshape_3d(ctx, inp_per_layer, n_epl, n_layer, n_tokens);
    inp_per_layer = build_norm_rms(b, m, inp_per_layer, m.per_layer_proj_norm, -1);
    inp_per_layer = ggml::cont(ctx, ggml::permute(ctx, inp_per_layer, 0, 2, 1, 3));
    for il in n_layer {
        let ly = m.layers[il];
        let n_embd_head = model::head_k(hp, il);
        let n_head = hp.n_head[il] as i64;
        let n_head_kv = hp.n_head_kv[il] as i64;
        let freq_base = if hp.is_swa[il] { hp.rope_freq_base_train_swa } else { b.cp.freq_base };
        let freq_scale = if hp.is_swa[il] { hp.rope_freq_scale_train_swa } else { b.cp.freq_scale };
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);
        var q = mm(b, ly.wq, cur);
        var k = mm(b, ly.wk, cur);
        var v = mm(b, ly.wv, cur);
        q = ggml::reshape_3d(ctx, q, n_embd_head, n_head, n_tokens);
        k = ggml::reshape_3d(ctx, k, n_embd_head, n_head_kv, n_tokens);
        v = ggml::reshape_3d(ctx, v, n_embd_head, n_head_kv, n_tokens);
        q = build_norm_rms(b, m, q, ly.attn_q_norm, il);
        k = build_norm_rms(b, m, k, ly.attn_k_norm, il);
        v = ggml::rms_norm(ctx, v, hp.f_norm_rms_eps);
        let n_rot_l = model::rot(hp, il);
        q = rope(b, m, q, freq_base, freq_scale, ggml::NONE, n_rot_l);
        k = rope(b, m, k, freq_base, freq_scale, ggml::NONE, n_rot_l);
        cur = build_attn(b, m, c, il, ly.wo, ggml::NONE, q, k, v, hp.f_attention_scale);
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpL = ggml::get_rows(ctx, inpL, b.inp.out_ids);
        }
        cur = build_norm_rms(b, m, cur, ly.attn_post_norm, il);
        let attn_out = ggml::add(ctx, cur, inpL);
        cur = build_norm_rms(b, m, attn_out, ly.ffn_norm, il);
        let up = mm(b, ly.ffn_up, cur);
        let gate = mm(b, ly.ffn_gate, cur);
        cur = mm(b, ly.ffn_down, ggml::geglu_split(ctx, gate, up));
        cur = build_norm_rms(b, m, cur, ly.ffn_post_norm, -1);
        cur = ggml::add(ctx, cur, attn_out);
        // the per-layer input, gated by the layer's output
        let pe_in = cur;
        cur = ggml::gelu(ctx, mm(b, ly.per_layer_inp_gate, cur));
        var inp_this = ggml::view_2d(ctx, inp_per_layer, ggml::ne(inp_per_layer, 0), ggml::ne(inp_per_layer, 1),
                                     ggml::nb(inp_per_layer, 1), il * ggml::nb(inp_per_layer, 2));
        if il == n_layer - 1 { inp_this = ggml::get_rows(ctx, inp_this, b.inp.out_ids); }
        cur = ggml::mul(ctx, cur, inp_this);
        cur = mm(b, ly.per_layer_proj, cur);
        cur = build_norm_rms(b, m, cur, ly.per_layer_post_norm, il);
        cur = ggml::add(ctx, pe_in, cur);
        cur = ggml::mul(ctx, cur, ly.out_scale);
        inpL = l_out(b, cur, il);
    }
    var cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    cur = mm(b, m.output, cur);
    b.t_embd = cur;
    return cur;
}

// models/neo-bert.cpp: llama's layers without causality (RMS pre-norms, rope), a SwiGLU in
// one up tensor, the encoder's final norm; its hidden states the output
fn build_neo_bert(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_embd_head = hp.n_embd_head_v as i64;
    let n_layer = hp.n_layer as i64;
    let head: f32 = n_embd_head;
    var inpL = inp_embd(b, m);
    for il in n_layer {
        let ly = m.layers[il];
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);
        var q, k, v = build_qkv(b, m, ly, cur, il);
        q = rope(b, m, q, b.cp.freq_base, b.cp.freq_scale);
        k = rope(b, m, k, b.cp.freq_base, b.cp.freq_scale);
        cur = build_attn(b, m, c, il, ly.wo, ggml::NONE, q, k, v, 1.0 / sqrt(head));
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpL = ggml::get_rows(ctx, inpL, b.inp.out_ids);
        }
        let ffn_inp = ggml::add(ctx, cur, inpL);
        cur = build_norm_rms(b, m, ffn_inp, ly.ffn_norm, il);
        cur = mm(b, ly.ffn_down, ggml::swiglu(ctx, mm(b, ly.ffn_up, cur)));
        inpL = ggml::add(ctx, cur, ffn_inp);
    }
    let out = build_norm_rms(b, m, inpL, m.output_norm_enc, -1);
    b.t_embd = out;
    return out;
}

// A GELU feed-forward without gate, with biases (build_ffn, LLM_FFN_GELU, LLM_FFN_SEQ).
fn build_ffn_gelu(b: Build&, ly: model::Layer, cur: ggml::Tensor) -> ggml::Tensor {
    let ctx = b.ctx;
    let up = add_bias(b, mm(b, ly.ffn_up, cur), ly.ffn_up_b);
    var h = ggml::gelu(ctx, up);
    if ly.ffn_act.p != 0 { h = ggml::div(ctx, h, ly.ffn_act); }
    return add_bias(b, mm(b, ly.ffn_down, h), ly.ffn_down_b);
}

// A ReLU² feed-forward without gate, with biases (LLM_FFN_RELU_SQR, LLM_FFN_SEQ).
fn build_ffn_relu_sqr(b: Build&, ly: model::Layer, cur: ggml::Tensor) -> ggml::Tensor {
    let ctx = b.ctx;
    let up = add_bias(b, mm(b, ly.ffn_up, cur), ly.ffn_up_b);
    return add_bias(b, mm(b, ly.ffn_down, ggml::sqr(ctx, ggml::relu(ctx, up))), ly.ffn_down_b);
}

// models/bitnet.cpp
fn build_bitnet(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_embd_head = hp.n_embd_head_v as i64;
    let n_layer = hp.n_layer as i64;

    var inpL = inp_embd(b, m);
    for il in n_layer {
        let ly = m.layers[il];
        var inpSA = inpL;
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);
        var q, k, v = build_qkv(b, m, ly, cur, il);
        q = rope(b, m, q, b.cp.freq_base, b.cp.freq_scale);
        k = rope(b, m, k, b.cp.freq_base, b.cp.freq_scale);
        cur = build_kqv(b, m, c, il, q, k, v, 1.0 / sqrt(n_embd_head as f32));
        cur = build_norm_rms(b, m, cur, ly.attn_sub_norm, il);
        cur = add_bias(b, mm(b, ly.wo, cur), ly.bo);
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpSA = ggml::get_rows(ctx, inpSA, b.inp.out_ids);
        }
        let ffn_inp = ggml::add(ctx, cur, inpSA);
        cur = build_norm_rms(b, m, ffn_inp, ly.ffn_norm, il);
        let up = mm(b, ly.ffn_up, cur);
        let gate = mm(b, ly.ffn_gate, cur);
        cur = ggml::swiglu_split(ctx, gate, up);
        cur = build_norm_rms(b, m, cur, ly.ffn_sub_norm, il);
        cur = mm(b, ly.ffn_down, cur);
        inpL = l_out(b, ggml::add(ctx, cur, ffn_inp), il);
    }
    let cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    b.t_embd = cur;
    return mm(b, m.tok_embd, cur);
}

// models/chatglm.cpp
fn build_chatglm(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_embd_head = hp.n_embd_head_v as i64;
    let n_layer = hp.n_layer as i64;

    var inpL = inp_embd(b, m);
    for il in n_layer {
        let ly = m.layers[il];
        var inpSA = inpL;
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);
        var q, k, v = build_qkv(b, m, ly, cur, il);
        q = rope(b, m, q, b.cp.freq_base, b.cp.freq_scale);
        k = rope(b, m, k, b.cp.freq_base, b.cp.freq_scale);
        cur = build_attn(b, m, c, il, ly.wo, ggml::NONE, q, k, v, 1.0 / sqrt(n_embd_head as f32));
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpSA = ggml::get_rows(ctx, inpSA, b.inp.out_ids);
        }
        let ffn_inp = ggml::add(ctx, cur, inpSA);
        cur = build_norm_rms(b, m, ffn_inp, ly.ffn_norm, il);
        cur = mm(b, ly.ffn_down, ggml::swiglu(ctx, mm(b, ly.ffn_up, cur)));
        inpL = l_out(b, ggml::add(ctx, cur, ffn_inp), il);
    }
    let cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    return lm_head(b, m, cur);
}

// models/gemma.cpp
fn build_gemma(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_embd_head = hp.n_embd_head_v as i64;
    let n_layer = hp.n_layer as i64;

    var inpL = inp_embd(b, m);
    inpL = ggml::scale(ctx, inpL, sqrt(hp.n_embd as f32));
    for il in n_layer {
        let ly = m.layers[il];
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);
        var q, k, v = build_qkv(b, m, ly, cur, il);
        q = rope(b, m, q, b.cp.freq_base, b.cp.freq_scale);
        k = rope(b, m, k, b.cp.freq_base, b.cp.freq_scale);
        q = ggml::scale(ctx, q, 1.0 / sqrt(n_embd_head as f32));
        cur = build_attn(b, m, c, il, ly.wo, ggml::NONE, q, k, v, 1.0);
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpL = ggml::get_rows(ctx, inpL, b.inp.out_ids);
        }
        let sa_out = ggml::add(ctx, cur, inpL);
        cur = build_norm_rms(b, m, sa_out, ly.ffn_norm, il);
        let up = mm(b, ly.ffn_up, cur);
        let gate = mm(b, ly.ffn_gate, cur);
        cur = mm(b, ly.ffn_down, ggml::geglu_split(ctx, gate, up));
        inpL = l_out(b, ggml::add(ctx, cur, sa_out), il);
    }
    let cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    return lm_head(b, m, cur);
}

// models/olmo.cpp, models/refact.cpp: llama's layers; olmo's norms are
// LayerNorms without weights, refact has ALiBi and no rope.
fn build_olmo_refact(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_embd_head = hp.n_embd_head_v as i64;
    let n_layer = hp.n_layer as i64;
    let olmo = hp.arch == model::Arch.Olmo;
    fn norm(x: ggml::Tensor, w: ggml::Tensor, il: i64) -> ggml::Tensor { if olmo { build_norm_ln(b, m, x, ggml::NONE, ggml::NONE, il) } else { build_norm_rms(b, m, x, w, il) } }

    var inpL = inp_embd(b, m);
    for il in n_layer {
        let ly = m.layers[il];
        var inpSA = inpL;
        var cur = norm(inpL, ly.attn_norm, il);
        var q, k, v = build_qkv(b, m, ly, cur, il);
        if olmo {
            q = rope(b, m, q, b.cp.freq_base, b.cp.freq_scale);
            k = rope(b, m, k, b.cp.freq_base, b.cp.freq_scale);
        }
        cur = build_attn(b, m, c, il, ly.wo, ggml::NONE, q, k, v, 1.0 / sqrt(n_embd_head as f32));
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpSA = ggml::get_rows(ctx, inpSA, b.inp.out_ids);
        }
        let ffn_inp = ggml::add(ctx, cur, inpSA);
        cur = norm(ffn_inp, ly.ffn_norm, il);
        // refact with experts loads them but its graph does not use them:
        // build_ffn without weights is the activation alone
        cur = if ly.ffn_up.p == 0 { ggml::silu(ctx, cur) } else { build_ffn_swiglu(b, ly, cur) };
        inpL = l_out(b, ggml::add(ctx, cur, ffn_inp), il);
    }
    let cur = norm(inpL, m.output_norm, -1);
    return lm_head(b, m, cur);
}

// models/openelm.cpp
fn build_openelm(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_embd_head = hp.n_embd_head_v as i64;
    let n_layer = hp.n_layer as i64;

    var inpL = inp_embd(b, m);
    for il in n_layer {
        let ly = m.layers[il];
        var residual = inpL;
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);
        var q, k, v = build_qkv(b, m, ly, cur, il);
        q = build_norm_rms(b, m, q, ly.attn_q_norm, il);
        k = build_norm_rms(b, m, k, ly.attn_k_norm, il);
        q = rope(b, m, q, b.cp.freq_base, b.cp.freq_scale);
        k = rope(b, m, k, b.cp.freq_base, b.cp.freq_scale);
        cur = build_attn(b, m, c, il, ly.wo, ggml::NONE, q, k, v, 1.0 / sqrt(n_embd_head as f32));
        if il == n_layer - 1 {
            residual = ggml::get_rows(ctx, residual, b.inp.out_ids);
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
        }
        let ffn_inp = ggml::add(ctx, residual, cur);
        cur = build_norm_rms(b, m, ffn_inp, ly.ffn_norm, il);
        cur = build_ffn_swiglu(b, ly, cur);
        inpL = l_out(b, ggml::add(ctx, cur, ffn_inp), il);
    }
    let cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    return lm_head(b, m, cur);
}

// models/smallthinker.cpp
fn build_smallthinker(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_embd_head = hp.n_embd_head_v as i64;
    assert(n_embd_head == hp.n_embd_head_k && n_embd_head == hp.n_rot);
    let n_layer = hp.n_layer as i64;

    var inpL = inp_embd(b, m);
    for il in n_layer {
        let ly = m.layers[il];
        let freq_base = if hp.is_swa[il] { hp.rope_freq_base_train_swa } else { b.cp.freq_base };
        let freq_scale = if hp.is_swa[il] { hp.rope_freq_scale_train_swa } else { b.cp.freq_scale };
        var inpSA = inpL;
        let use_rope = hp.n_no_rope_layer_step == hp.n_layer || il % hp.n_no_rope_layer_step != 0;
        var probs = mm(b, ly.ffn_gate_inp, inpL);     // [n_expert, n_tokens]
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);
        var q, k, v = build_qkv(b, m, ly, cur, il);
        if use_rope {
            q = rope(b, m, q, freq_base, freq_scale);
            k = rope(b, m, k, freq_base, freq_scale);
        }
        cur = build_attn(b, m, c, il, ly.wo, ly.bo, q, k, v, 1.0 / sqrt(n_embd_head as f32));
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpSA = ggml::get_rows(ctx, inpSA, b.inp.out_ids);
            probs = ggml::get_rows(ctx, probs, b.inp.out_ids);
        }
        let ffn_inp = ggml::add(ctx, cur, inpSA);
        cur = build_norm_rms(b, m, ffn_inp, ly.ffn_norm, il);
        cur = build_moe_ffn(b, m, ly, cur, Ffn.Relu, true, hp.expert_weights_scale, hp.expert_gating_func, probs);
        inpL = l_out(b, ggml::add(ctx, cur, ffn_inp), il);
    }
    let cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    return lm_head(b, m, cur);
}

// models/arcee.cpp
fn build_arcee(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_embd_head = hp.n_embd_head_v as i64;
    let n_layer = hp.n_layer as i64;
    let kq_scale: f32 = if hp.f_attention_scale == 0.0 { 1.0 / sqrt(n_embd_head as f32) } else { hp.f_attention_scale };

    var inpL = inp_embd(b, m);
    for il in n_layer {
        let ly = m.layers[il];
        var inpSA = inpL;
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);
        let factors = rope_factors(m, c, ly);
        var q, k, v = build_qkv(b, m, ly, cur, il);
        q = rope(b, m, q, b.cp.freq_base, b.cp.freq_scale, factors);
        k = rope(b, m, k, b.cp.freq_base, b.cp.freq_scale, factors);
        cur = build_attn(b, m, c, il, ly.wo, ly.bo, q, k, v, kq_scale);
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpSA = ggml::get_rows(ctx, inpSA, b.inp.out_ids);
        }
        let ffn_inp = ggml::add(ctx, cur, inpSA);
        cur = build_norm_rms(b, m, ffn_inp, ly.ffn_norm, il);
        cur = ggml::sqr(ctx, ggml::relu(ctx, mm(b, ly.ffn_up, cur)));
        cur = mm(b, ly.ffn_down, cur);
        inpL = l_out(b, ggml::add(ctx, cur, ffn_inp), il);
    }
    let cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    return lm_head(b, m, cur);
}

// models/olmo2.cpp, models/exaone4.cpp: no norm before the attention and the
// feed-forward, one after each. olmo2 norms Q and K whole, exaone4 per head
// and, with sliding windows, ropes only the sliding window layers.
fn build_post_norm(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_embd_head = hp.n_embd_head_v as i64;
    assert(n_embd_head == hp.n_embd_head_k && n_embd_head == hp.n_rot);
    let n_layer = hp.n_layer as i64;
    let olmo2 = hp.arch == model::Arch.Olmo2;

    var inpL = inp_embd(b, m);
    for il in n_layer {
        let ly = m.layers[il];
        var inpSA = inpL;
        var q = ggml::NONE;
        var k = ggml::NONE;
        var v = ggml::NONE;
        if olmo2 {
            q, k, v = build_qkv_2d(b, m, ly, inpL, il);
            q = build_norm_rms(b, m, q, ly.attn_q_norm, il);
            k = build_norm_rms(b, m, k, ly.attn_k_norm, il);
            q = ggml::reshape_3d(ctx, q, n_embd_head, hp.n_head[il], b.n_tokens);
            k = ggml::reshape_3d(ctx, k, n_embd_head, hp.n_head_kv[il], b.n_tokens);
            v = ggml::reshape_3d(ctx, v, n_embd_head, hp.n_head_kv[il], b.n_tokens);
            if hp.is_swa[il] {
                // olmo2's sliding window layers: no rope scaling
                // (the context's base: olmo2's get_rope_params)
                q = ggml::rope_ext(ctx, q, b.inp.pos, ggml::NONE, hp.n_rot as i32, hp.rope_type, b.cp.n_ctx_orig as i32,
                                   b.cp.freq_base, 1.0, 0.0, 1.0, b.cp.beta_fast, b.cp.beta_slow);
                k = ggml::rope_ext(ctx, k, b.inp.pos, ggml::NONE, hp.n_rot as i32, hp.rope_type, b.cp.n_ctx_orig as i32,
                                   b.cp.freq_base, 1.0, 0.0, 1.0, b.cp.beta_fast, b.cp.beta_slow);
            } else {
                q = rope(b, m, q, b.cp.freq_base, b.cp.freq_scale);
                k = rope(b, m, k, b.cp.freq_base, b.cp.freq_scale);
            }
        } else {
            q, k, v = build_qkv(b, m, ly, inpL, il);
            q = build_norm_rms(b, m, q, ly.attn_q_norm, il);
            k = build_norm_rms(b, m, k, ly.attn_k_norm, il);
            if hp.is_swa[il] || hp.swa_type == model::Swa.None {
                let factors = rope_factors(m, c, ly);
                // the context's base and scale, the sliding-window layers' too (exaone4's get_rope_params)
                let freq_base = b.cp.freq_base;
                let freq_scale = b.cp.freq_scale;
                q = rope(b, m, q, freq_base, freq_scale, factors);
                k = rope(b, m, k, freq_base, freq_scale, factors);
            }
        }
        var cur = build_attn(b, m, c, il, ly.wo, ggml::NONE, q, k, v, 1.0 / sqrt(n_embd_head as f32));
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpSA = ggml::get_rows(ctx, inpSA, b.inp.out_ids);
        }
        cur = build_norm_rms(b, m, cur, ly.attn_post_norm, il);
        let ffn_inp = ggml::add(ctx, cur, inpSA);
        cur = build_ffn_swiglu(b, ly, ffn_inp);
        cur = build_norm_rms(b, m, cur, ly.ffn_post_norm, -1);
        inpL = l_out(b, ggml::add(ctx, cur, ffn_inp), il);
    }
    let cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    return lm_head(b, m, cur);
}

// models/hunyuan-vl.cpp: llama's graph with Q and K normed after their rope.
fn build_hunyuan_dense(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_embd_head = hp.n_embd_head_v as i64;
    assert(n_embd_head == hp.n_embd_head_k && n_embd_head == hp.n_rot);
    let n_layer = hp.n_layer as i64;

    var inpL = inp_embd(b, m);
    for il in n_layer {
        let ly = m.layers[il];
        var inpSA = inpL;
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);
        let factors = rope_factors(m, c, ly);
        var q, k, v = build_qkv(b, m, ly, cur, il);
        if hp.rope_type == ggml::ROPE_TYPE_MROPE {
            // hunyuan_vl
            q = rope_multi(b, m, q);
            k = rope_multi(b, m, k);
        } else {
            q = rope(b, m, q, b.cp.freq_base, b.cp.freq_scale, factors);
            k = rope(b, m, k, b.cp.freq_base, b.cp.freq_scale, factors);
        }
        k = build_norm_rms(b, m, k, ly.attn_k_norm, il);
        q = build_norm_rms(b, m, q, ly.attn_q_norm, il);
        cur = build_attn(b, m, c, il, ly.wo, ly.bo, q, k, v, 1.0 / sqrt(n_embd_head as f32));
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpSA = ggml::get_rows(ctx, inpSA, b.inp.out_ids);
        }
        let ffn_inp = ggml::add(ctx, cur, inpSA);
        cur = build_norm_rms(b, m, ffn_inp, ly.ffn_norm, il);
        if ly.ffn_gate_inp.p != 0 {
            // hunyuan-moe: the shared expert first, then the experts
            let cur_mlp = build_ffn_swiglu(b, model::Layer { ffn_up: ly.ffn_up_shexp, ffn_gate: ly.ffn_gate_shexp,
                                                             ffn_down: ly.ffn_down_shexp, .. }, cur);
            let cur_moe = build_moe_ffn(b, m, ly, cur, Ffn.Silu, true, hp.expert_weights_scale, model::Gating.Softmax);
            cur = ggml::add(ctx, cur_moe, cur_mlp);
        } else {
            cur = build_ffn_swiglu(b, ly, cur);
        }
        inpL = l_out(b, ggml::add(ctx, cur, ffn_inp), il);
    }
    let cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    return lm_head(b, m, cur);
}

// models/gemma2.cpp
fn build_gemma2(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;

    var inpL = inp_embd(b, m);
    inpL = ggml::scale(ctx, inpL, sqrt(hp.n_embd as f32));
    for il in n_layer {
        let ly = m.layers[il];
        let freq_base = if hp.is_swa[il] { hp.rope_freq_base_train_swa } else { b.cp.freq_base };
        let freq_scale = if hp.is_swa[il] { hp.rope_freq_scale_train_swa } else { b.cp.freq_scale };

        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);
        var q, k, v = build_qkv(b, m, ly, cur, il);
        q = rope(b, m, q, freq_base, freq_scale);
        k = rope(b, m, k, freq_base, freq_scale);
        q = ggml::scale(ctx, q, hp.f_attention_scale);
        cur = build_attn(b, m, c, il, ly.wo, ggml::NONE, q, k, v, 1.0);

        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpL = ggml::get_rows(ctx, inpL, b.inp.out_ids);
        }
        cur = build_norm_rms(b, m, cur, ly.attn_post_norm, il);
        let sa_out = ggml::add(ctx, cur, inpL);

        // feed-forward: GELU-gated, gate and up in parallel
        cur = build_norm_rms(b, m, sa_out, ly.ffn_norm, il);
        let up = mm(b, ly.ffn_up, cur);
        let gate = mm(b, ly.ffn_gate, cur);
        cur = mm(b, ly.ffn_down, ggml::geglu_split(ctx, gate, up));
        cur = build_norm_rms(b, m, cur, ly.ffn_post_norm, -1);
        inpL = l_out(b, ggml::add(ctx, cur, sa_out), il);
    }

    var cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    cur = lm_head(b, m, cur);
    // final logit soft-capping
    cur = ggml::scale(ctx, cur, 1.0 / hp.f_final_logit_softcapping);
    cur = ggml::tanh(ctx, cur);
    return ggml::scale(ctx, cur, hp.f_final_logit_softcapping);
}

// models/llama.cpp
fn build_llama(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_embd_head = hp.n_embd_head_v as i64;
    assert(n_embd_head == hp.n_embd_head_k && n_embd_head == hp.n_rot);
    let n_layer = hp.n_layer as i64;
    let kq_scale: f32 = if hp.f_attention_scale == 0.0 { 1.0 / sqrt(n_embd_head as f32) } else { hp.f_attention_scale };

    // orion and dbrx: LayerNorms (orion's with biases)
    let ln = hp.arch == model::Arch.Orion || hp.arch == model::Arch.Dbrx;
    fn norm(x: ggml::Tensor, w: ggml::Tensor, bias: ggml::Tensor, il: i64) -> ggml::Tensor {
        return if ln { build_norm_ln(b, m, x, w, bias, il) } else { build_norm_rms(b, m, x, w, il) };
    }

    var inpL = inp_embd(b, m);
    for il in n_layer {
        let ly = m.layers[il];
        var inpSA = inpL;
        var cur = norm(inpL, ly.attn_norm, ly.attn_norm_b, il);

        if il == 0 { trace(b, "attn_norm-0", cur); }
        var q, k, v = build_qkv(b, m, ly, cur, il);
        if hp.rope_type == ggml::ROPE_TYPE_MROPE {
            // paddleocr
            q = rope_multi(b, m, q);
            k = rope_multi(b, m, k);
        } else if has_rope(hp, il) {
            q = rope(b, m, q, b.cp.freq_base, b.cp.freq_scale, ly.rope_freqs);
            k = rope(b, m, k, b.cp.freq_base, b.cp.freq_scale, ly.rope_freqs);
        }
        if b.inp.attn_scale.p != 0 { q = ggml::mul(ctx, q, b.inp.attn_scale); }
        if il == 0 { trace(b, "Qcur-0", q); trace(b, "Kcur-0", k); }
        cur = build_attn(b, m, c, il, ly.wo, ly.bo, q, k, v, kq_scale);
        if il == 0 { trace(b, "attn_out-0", cur); }

        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpSA = ggml::get_rows(ctx, inpSA, b.inp.out_ids);
        }
        let ffn_inp = ggml::add(ctx, cur, inpSA);
        cur = norm(ffn_inp, ly.ffn_norm, ly.ffn_norm_b, il);
        if ly.ffn_gate_inp.p != 0 {
            // deepseek: the weights not normalized, bailingmoe's as its
            // settings say; the shared experts
            let norm_w = if hp.arch == model::Arch.Bailingmoe { hp.expert_weights_norm } else { hp.arch != model::Arch.Deepseek };
            let moe_out = build_moe_ffn(b, m, ly, cur, Ffn.Silu, norm_w, hp.expert_weights_scale, model::Gating.Softmax);
            cur = if ly.ffn_up_shexp.p != 0 {
                ggml::add(ctx, moe_out, build_ffn_swiglu(b, model::Layer { ffn_up: ly.ffn_up_shexp, ffn_gate: ly.ffn_gate_shexp,
                                                                           ffn_down: ly.ffn_down_shexp, .. }, cur))
            } else { moe_out };
        } else {
            cur = build_ffn_swiglu(b, ly, cur);
        }
        inpL = l_out(b, ggml::add(ctx, cur, ffn_inp), il);
        if il == 0 { trace(b, "l_out-0", inpL); }
        // nanbeige: the output norm between loops of its layers
        if hp.n_loops > 1 && (il + 1) % hp.n_layer_phys == 0 && il + 1 < n_layer && !hp.skip_loop_final_norm {
            inpL = build_norm_rms(b, m, inpL, m.output_norm, il);
        }
    }
    let cur = norm(inpL, m.output_norm, m.output_norm_b, -1);
    // llama-embed (graph<true>): no head, the hidden states the output
    if hp.arch == model::Arch.LlamaEmbed {
        b.t_embd = cur;
        return cur;
    }
    return lm_head(b, m, cur);
}

// models/qwen2.cpp, qwen3.cpp, qwen2vl.cpp, qwen3vl.cpp: llama's graph
// without rope factors; qwen3 norms Q and K before their rope, qwen2 may add
// an output bias, the VL models use M-RoPE and qwen3vl adds its deepstack
// inputs (zeros for text) to its first layers.
fn build_qwen(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_embd_head = hp.n_embd_head_v as i64;
    assert(n_embd_head == hp.n_embd_head_k && n_embd_head == hp.n_rot);
    let n_layer = hp.n_layer as i64;

    let multi = n_pos_per_embd(m) > 1;
    let n_embd = hp.n_embd as i64;
    var inpL = inp_embd(b, m);
    let inp_embd = inpL;     // a view of the input's rows, the deepstack features after n_embd
    for il in n_layer {
        let ly = m.layers[il];
        var inpSA = inpL;
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);

        var q, k, v = build_qkv(b, m, ly, cur, il);
        if ly.attn_q_norm.p != 0 { q = build_norm_rms(b, m, q, ly.attn_q_norm, il); }
        if hp.arch == model::Arch.Aion && hp.is_swa[il] {
            // aion's sliding-window layers (get_rope_params): their own base and scale, no YaRN
            let rp = rope_params(m, c, il);
            q = rope_rp(b, m, q, rp);
            if ly.attn_k_norm.p != 0 { k = build_norm_rms(b, m, k, ly.attn_k_norm, il); }
            k = rope_rp(b, m, k, rp);
        } else {
            q = if multi { rope_multi(b, m, q) } else { rope(b, m, q, b.cp.freq_base, b.cp.freq_scale) };
            if ly.attn_k_norm.p != 0 { k = build_norm_rms(b, m, k, ly.attn_k_norm, il); }
            k = if multi { rope_multi(b, m, k) } else { rope(b, m, k, b.cp.freq_base, b.cp.freq_scale) };
        }
        cur = build_attn(b, m, c, il, ly.wo, ly.bo, q, k, v, 1.0 / sqrt(n_embd_head as f32));

        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpSA = ggml::get_rows(ctx, inpSA, b.inp.out_ids);
        }
        let ffn_inp = ggml::add(ctx, cur, inpSA);
        cur = build_norm_rms(b, m, ffn_inp, ly.ffn_norm, il);
        if ly.ffn_gate_inp.p != 0 {
            // qwen3moe, qwen2moe, dots1: the experts (qwen2moe's weights not
            // normalized, dots1's as its settings say), and qwen2moe's
            // shared expert times a sigmoid gate, dots1's as it is
            let dots1 = hp.arch == model::Arch.Dots1 || hp.arch == model::Arch.Bailingmoe2;
            let norm_w = if dots1 { hp.expert_weights_norm } else { hp.arch != model::Arch.Qwen2moe && hp.arch != model::Arch.LladaMoe };
            var moe_out = build_moe_ffn(b, m, ly, cur, Ffn.Silu, norm_w, hp.expert_weights_scale,
                                        if dots1 { hp.expert_gating_func } else { model::Gating.Softmax });
            if dots1 {
                moe_out = ggml::add(ctx, moe_out, build_ffn_swiglu(b, model::Layer { ffn_up: ly.ffn_up_shexp, ffn_gate: ly.ffn_gate_shexp,
                                                                                     ffn_down: ly.ffn_down_shexp, .. }, cur));
            }
            if ly.ffn_gate_inp_shexp.p != 0 {
                let gate_inp = mm(b, ly.ffn_gate_inp_shexp, cur);
                let gate = ggml::div(ctx, ggml::silu(ctx, gate_inp), gate_inp);
                let shexp = build_ffn_swiglu(b, model::Layer { ffn_up: ly.ffn_up_shexp, ffn_gate: ly.ffn_gate_shexp,
                                                               ffn_down: ly.ffn_down_shexp, .. }, cur);
                moe_out = ggml::add(ctx, moe_out, ggml::mul(ctx, shexp, gate));
            }
            cur = moe_out;
        } else {
            cur = build_ffn_swiglu(b, ly, cur);
        }
        inpL = l_out(b, ggml::add(ctx, cur, ffn_inp), il);
        if il < hp.n_deepstack_layers {
            let ds = ggml::view_2d(ctx, inp_embd, n_embd, b.n_tokens, ggml::nb(inp_embd, 1), (il + 1) * n_embd * 4);
            inpL = ggml::add(ctx, inpL, ds);
        }
    }
    let cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    // qwen2vl loads output.bias but does not add it (models/qwen2vl.cpp)
    var out = add_bias(b, lm_head(b, m, cur), if hp.arch == model::Arch.Qwen2vl { ggml::NONE } else { m.output_b });
    // qwen3vl's head smaller than the vocabulary (Qwen3-TTS's codec head): the
    // logits of the ids before it -inf
    let n_pad = ggml::ne(m.tok_embd, 1) - ggml::ne(m.output, 1);
    if (hp.arch == model::Arch.Qwen3vl || hp.arch == model::Arch.Qwen3tts) && n_pad > 0 {
        var neg_inf = ggml::scale_bias(ctx, ggml::view_1d(ctx, m.output_norm, 1, 0), 0.0, NEG_INF);
        neg_inf = ggml::repeat_4d(ctx, neg_inf, n_pad, ggml::ne(out, 1), 1, 1);
        out = ggml::concat(ctx, neg_inf, out, 0);
    }
    return out;
}

// A mamba layer (build_mamba_layer, one sequence in the one state slot).
fn build_mamba_layer(b: Build&, m: model::Model&, c: Context&, ly: model::Layer, cur: ggml::Tensor, il: i64) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let d_conv = hp.ssm_d_conv as i64;
    let d_inner = hp.ssm_d_inner as i64;
    let d_state = hp.ssm_d_state as i64;
    let dt_rank = hp.ssm_dt_rank as i64;
    let n_head = d_inner;
    let head_dim: i64 = 1;
    let n_tokens = b.n_tokens;
    let n_seqs = b.n_seqs;
    let n_seq_tokens = n_tokens / n_seqs;
    let kv_head = b.rs_head;
    let conv_states_all = c.r[il];
    let ssm_states_all = c.s[il];

    var conv = build_rs(b, conv_states_all, model::n_embd_r(hp));
    conv = ggml::reshape_3d(ctx, conv, d_conv - 1, d_inner, n_seqs);
    let x3 = ggml::reshape_3d(ctx, cur, ggml::ne(cur, 0), n_seq_tokens, n_seqs);
    let xz = mm(b, ly.ssm_in, x3);       // {2*d_inner, n_seq_tokens, n_seqs}
    var x = ggml::view_3d(ctx, xz, d_inner, ggml::ne(xz, 1), ggml::ne(xz, 2), ggml::nb(xz, 1), ggml::nb(xz, 2), 0);
    let z = ggml::view_3d(ctx, xz, d_inner, ggml::ne(xz, 1), ggml::ne(xz, 2), ggml::nb(xz, 1), ggml::nb(xz, 2),
                          d_inner * ggml::element_size(xz));

    // the convolution; its last d_conv - 1 inputs back into the state
    let conv_x = ggml::concat(ctx, conv, ggml::transpose(ctx, x), 0);
    let last_conv = ggml::view_3d(ctx, conv_x, d_conv - 1, d_inner, n_seqs, ggml::nb(conv_x, 1), ggml::nb(conv_x, 2),
                                  n_seq_tokens * ggml::nb(conv_x, 0));
    ggml::build_forward_expand(b.gf, ggml::cpy(ctx, last_conv, ggml::view_1d(ctx, conv_states_all, (d_conv - 1) * d_inner * n_seqs,
                                                                             kv_head * (d_conv - 1) * d_inner * ggml::element_size(conv_states_all))));
    x = ggml::ssm_conv(ctx, conv_x, ly.ssm_conv1d);
    x = ggml::add(ctx, x, ly.ssm_conv1d_b);
    x = ggml::silu(ctx, x);

    // the state space model
    let x_db = mm(b, ly.ssm_x, x);
    var dt = ggml::view_3d(ctx, x_db, dt_rank, n_seq_tokens, n_seqs, ggml::nb(x_db, 1), ggml::nb(x_db, 2), 0);
    var bm = ggml::view_4d(ctx, x_db, d_state, 1, n_seq_tokens, n_seqs, d_state * ggml::nb(x_db, 0), ggml::nb(x_db, 1), ggml::nb(x_db, 2),
                           ggml::element_size(x_db) * dt_rank);
    var cm = ggml::view_4d(ctx, x_db, d_state, 1, n_seq_tokens, n_seqs, d_state * ggml::nb(x_db, 0), ggml::nb(x_db, 1), ggml::nb(x_db, 2),
                           ggml::element_size(x_db) * (dt_rank + d_state));
    // FalconMamba and jamba norm dt, B and C
    if hp.ssm_dt_b_c_rms || (ly.ssm_dt_norm.p != 0 && ly.ssm_b_norm.p != 0 && ly.ssm_c_norm.p != 0) {
        dt = build_norm_rms(b, m, dt, ly.ssm_dt_norm, il);
        bm = build_norm_rms(b, m, bm, ly.ssm_b_norm, il);
        cm = build_norm_rms(b, m, cm, ly.ssm_c_norm, il);
    } else {
        dt = ggml::cont(ctx, dt);
    }
    dt = mm(b, ly.ssm_dt, dt);
    dt = ggml::add(ctx, dt, ly.ssm_dt_b);
    let x_in = x;
    x = ggml::reshape_4d(ctx, x, head_dim, n_head, n_seq_tokens, n_seqs);
    let y_ssm = build_rs_scan(b, ssm_states_all, model::n_embd_s(hp), d_state, head_dim, n_head, x, dt, ly.ssm_a, bm, cm, 1);
    ggml::build_forward_expand(b.gf, y_ssm);
    // the last state back into the cache
    ggml::build_forward_expand(b.gf, ggml::cpy(ctx, ggml::view_1d(ctx, y_ssm, d_state * d_inner * n_seqs, ggml::nb(x, 3) * ggml::ne(x, 3)),
                                               ggml::view_1d(ctx, ssm_states_all, d_state * d_inner * n_seqs,
                                                             kv_head * d_state * d_inner * ggml::element_size(ssm_states_all))));
    var y = ggml::view_3d(ctx, y_ssm, d_inner, n_seq_tokens, n_seqs, ggml::nb(x, 2), ggml::nb(x, 3), 0);
    y = ggml::add(ctx, y, ggml::mul(ctx, x_in, ly.ssm_d));
    y = ggml::swiglu_split(ctx, ggml::cont(ctx, z), y);
    let out = mm(b, ly.ssm_out, y);
    return ggml::reshape_2d(ctx, out, ggml::ne(out, 0), n_tokens);
}

// A mamba2 layer (build_mamba2_layer).
fn build_mamba2_layer(b: Build&, m: model::Model&, c: Context&, ly: model::Layer, cur: ggml::Tensor, il: i64) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let d_conv = hp.ssm_d_conv as i64;
    let d_inner = hp.ssm_d_inner as i64;
    let d_state = hp.ssm_d_state as i64;
    let n_head = hp.ssm_dt_rank as i64;
    let head_dim = d_inner / n_head;
    let n_group = hp.ssm_n_group as i64;
    let n_tokens = b.n_tokens;
    let n_seqs = b.n_seqs;
    let n_seq_tokens = n_tokens / n_seqs;
    let conv_states_all = c.r[il];
    let ssm_states_all = c.s[il];
    let conv_dim = d_inner + 2 * n_group * d_state;

    var conv = build_rs(b, conv_states_all, model::n_embd_r(hp));
    conv = ggml::reshape_3d(ctx, conv, d_conv - 1, conv_dim, n_seqs);
    var zxBCdt = mm(b, ly.ssm_in, cur);
    zxBCdt = ggml::reshape_3d(ctx, zxBCdt, ggml::ne(zxBCdt, 0), n_seq_tokens, n_seqs);
    let es = ggml::element_size(zxBCdt);
    let z = ggml::view_4d(ctx, zxBCdt, head_dim, n_head, n_seq_tokens, n_seqs, head_dim * ggml::nb(zxBCdt, 0),
                          ggml::nb(zxBCdt, 1), ggml::nb(zxBCdt, 2), 0);
    var xBC = ggml::view_3d(ctx, zxBCdt, conv_dim, n_seq_tokens, n_seqs, ggml::nb(zxBCdt, 1), ggml::nb(zxBCdt, 2), d_inner * es);
    var dt = ggml::view_3d(ctx, zxBCdt, n_head, n_seq_tokens, n_seqs, ggml::nb(zxBCdt, 1), ggml::nb(zxBCdt, 2), (2 * d_inner + 2 * n_group * d_state) * es);

    // the convolution; its last d_conv - 1 inputs back into the state
    let conv_x = ggml::concat(ctx, conv, ggml::transpose(ctx, xBC), 0);
    conv_state_store(b, conv_states_all, conv_x, d_conv - 1, 0);
    xBC = ggml::ssm_conv(ctx, conv_x, ly.ssm_conv1d);
    xBC = ggml::add(ctx, xBC, ly.ssm_conv1d_b);
    xBC = ggml::silu(ctx, xBC);

    // the state space model: x, B and C are V, K and Q
    let ex = ggml::element_size(xBC);
    let x = ggml::view_4d(ctx, xBC, head_dim, n_head, n_seq_tokens, n_seqs, head_dim * ggml::nb(xBC, 0), ggml::nb(xBC, 1), ggml::nb(xBC, 2), 0);
    let bm = ggml::view_4d(ctx, xBC, d_state, n_group, n_seq_tokens, n_seqs, d_state * ggml::nb(xBC, 0), ggml::nb(xBC, 1), ggml::nb(xBC, 2), d_inner * ex);
    let cm = ggml::view_4d(ctx, xBC, d_state, n_group, n_seq_tokens, n_seqs, d_state * ggml::nb(xBC, 0), ggml::nb(xBC, 1), ggml::nb(xBC, 2),
                           (d_inner + n_group * d_state) * ex);
    dt = ggml::add(ctx, ggml::cont(ctx, dt), ly.ssm_dt_b);
    let y_ssm = build_rs_scan(b, ssm_states_all, model::n_embd_s(hp), d_state, head_dim, n_head, x, dt, ly.ssm_a, bm, cm, 1);
    ggml::build_forward_expand(b.gf, y_ssm);
    // the last state back into the cache
    let n_d = d_state * d_inner;
    let y_row = ggml::row_size(ggml::tensor_type(y_ssm), n_d);
    let row_size = ggml::row_size(ggml::tensor_type(ssm_states_all), n_d);
    ggml::build_forward_expand(b.gf, ggml::cpy(ctx,
        ggml::view_3d(ctx, y_ssm, n_d, n_seqs, 1, y_row, y_row * n_seqs, ggml::nelements(x) * ggml::element_size(x)),
        ggml::view_3d(ctx, ssm_states_all, n_d, n_seqs, 1, ggml::nb(ssm_states_all, 1), rec::size * row_size, b.rs_head * row_size)));
    var y = ggml::view_4d(ctx, y_ssm, head_dim, n_head, n_seq_tokens, n_seqs, ggml::nb(x, 1), n_head * ggml::nb(x, 1),
                          n_seq_tokens * n_head * ggml::nb(x, 1), 0);
    y = ggml::add(ctx, y, ggml::mul(ctx, x, ly.ssm_d));
    y = ggml::swiglu_split(ctx, ggml::cont(ctx, z), y);
    // grouped RMS norm
    if ly.ssm_norm.p != 0 {
        y = ggml::reshape_4d(ctx, y, d_inner / n_group, n_group, n_seq_tokens, n_seqs);
        if hp.ssm_norm_eps > 0.0 { y = ggml::mul(ctx, ggml::rms_norm(ctx, y, hp.ssm_norm_eps), ly.ssm_norm); }
        else { y = build_norm_rms(b, m, y, ly.ssm_norm, il); }
    }
    y = ggml::reshape_2d(ctx, y, d_inner, n_tokens);
    return mm(b, ly.ssm_out, y);
}

// models/falcon-h1.cpp, granite-hybrid.cpp, jamba.cpp
fn build_hybrid(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_embd_head = hp.n_embd_head_v as i64;
    let kq_scale: f32 = if hp.f_attention_scale == 0.0 { 1.0 / sqrt(n_embd_head as f32) } else { hp.f_attention_scale };
    let arch = hp.arch;

    var inpL = inp_embd(b, m);
    for il in n_layer {
        let ly = m.layers[il];
        var inpSA = inpL;
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);
        if arch == model::Arch.FalconH1 {
            // attention and mamba2, both on the normed input, added
            var q, k, v = build_qkv(b, m, ly, cur, il);
            q = rope(b, m, q, b.cp.freq_base, b.cp.freq_scale);
            k = rope(b, m, k, b.cp.freq_base, b.cp.freq_scale);
            let attn_out = build_attn(b, m, c, il, ly.wo, ggml::NONE, q, k, v, kq_scale);
            cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);
            let ssm_out = build_mamba2_layer(b, m, c, ly, cur, il);
            cur = ggml::add(ctx, attn_out, ssm_out);
            inpSA = ggml::add(ctx, cur, inpSA);
            if il == n_layer - 1 {
                cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
                inpSA = ggml::get_rows(ctx, inpSA, b.inp.out_ids);
            }
            cur = build_norm_rms(b, m, inpSA, ly.ffn_norm, il);
            cur = build_ffn_swiglu(b, ly, cur);
            inpL = l_out(b, ggml::add(ctx, cur, inpSA), il);
            continue;
        }
        if hp.is_recr[il] {
            cur = if arch == model::Arch.Jamba { build_mamba_layer(b, m, c, ly, cur, il) } else { build_mamba2_layer(b, m, c, ly, cur, il) };
        } else {
            var q, k, v = build_qkv(b, m, ly, cur, il);
            if arch == model::Arch.GraniteHybrid && hp.rope_finetuned {
                let factors = rope_factors(m, c, ly);
                q = rope(b, m, q, b.cp.freq_base, b.cp.freq_scale, factors);
                k = rope(b, m, k, b.cp.freq_base, b.cp.freq_scale, factors);
            }
            cur = build_attn(b, m, c, il, ly.wo, ly.bo, q, k, v, kq_scale);
        }
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpSA = ggml::get_rows(ctx, inpSA, b.inp.out_ids);
        }
        if hp.f_residual_scale != 0.0 { cur = ggml::scale(ctx, cur, hp.f_residual_scale); }
        // the residual sums in each file's operand order (jamba.cpp's
        // inpL + cur, ffn_inp + cur; granite-hybrid.cpp's the other): the
        // graph's order, and with it its buffers, follow it
        let ffn_inp = if arch == model::Arch.Jamba { ggml::add(ctx, inpSA, cur) } else { ggml::add(ctx, cur, inpSA) };
        cur = build_norm_rms(b, m, ffn_inp, ly.ffn_norm, il);
        if ly.ffn_gate_inp.p != 0 {
            let jamba = arch == model::Arch.Jamba;
            let moe_out = build_moe_ffn(b, m, ly, cur, Ffn.Silu, !jamba, hp.expert_weights_scale, model::Gating.Softmax);
            cur = if !jamba && hp.n_ff_shexp > 0 {
                ggml::add(ctx, moe_out, build_ffn_swiglu(b, model::Layer { ffn_up: ly.ffn_up_shexp, ffn_gate: ly.ffn_gate_shexp,
                                                                           ffn_down: ly.ffn_down_shexp, .. }, cur))
            } else { moe_out };
        } else {
            cur = build_ffn_swiglu(b, ly, cur);
        }
        if hp.f_residual_scale != 0.0 { cur = ggml::scale(ctx, cur, hp.f_residual_scale); }
        inpL = l_out(b, if arch == model::Arch.Jamba { ggml::add(ctx, ffn_inp, cur) } else { ggml::add(ctx, cur, ffn_inp) }, il);
    }
    var cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    cur = lm_head(b, m, cur);
    if hp.f_logit_scale != 0.0 { cur = ggml::scale(ctx, cur, 1.0 / hp.f_logit_scale); }
    return cur;
}

// models/minicpm3.cpp
fn build_minicpm3(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_tokens = b.n_tokens;
    let n_embd_base: f32 = 256.0;
    let scale_embd: f32 = 12.0;
    let scale_depth: f32 = 1.4;
    let head_k = hp.n_embd_head_k as i64;
    let head_v = hp.n_embd_head_v as i64;
    let kq_scale = 1.0 / sqrt(head_k as f32);
    let n_rope = hp.n_rot as i64;
    let n_nope = head_k - n_rope;
    let kv_lora_rank = hp.n_lora_kv as i64;
    let n_layer_f: f32 = n_layer;
    let scale_res = scale_depth / sqrt(n_layer_f);

    var inpL = inp_embd(b, m);
    inpL = ggml::scale(ctx, inpL, scale_embd);
    for il in n_layer {
        let ly = m.layers[il];
        let n_head = hp.n_head[il] as i64;
        var inpSA = inpL;
        let factors = rope_factors(m, c, ly);
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);

        var q = mm(b, ly.wq_a, cur);
        q = build_norm_rms(b, m, q, ly.attn_q_a_norm, il);
        q = mm(b, ly.wq_b, q);
        q = ggml::reshape_3d(ctx, q, head_k, n_head, n_tokens);

        let kv_pe = mm(b, ly.wkv_a_mqa, cur);
        var kv_compressed = ggml::view_2d(ctx, kv_pe, kv_lora_rank, n_tokens, ggml::nb(kv_pe, 1), 0);
        var k_pe = ggml::view_3d(ctx, kv_pe, n_rope, 1, n_tokens, ggml::nb(kv_pe, 1), ggml::nb(kv_pe, 1),
                                 ggml::row_size(ggml::tensor_type(kv_pe), kv_lora_rank));
        kv_compressed = build_norm_rms(b, m, kv_compressed, ly.attn_kv_a_norm, il);
        let kv = mm(b, ly.wkv_b, kv_compressed);
        let ty = ggml::tensor_type(kv);
        let k_nope = ggml::view_3d(ctx, kv, n_nope, n_head, n_tokens, ggml::row_size(ty, n_nope + head_v),
                                   ggml::row_size(ty, n_head * (n_nope + head_v)), 0);
        var v_states = ggml::view_3d(ctx, kv, head_v, n_head, n_tokens, ggml::row_size(ty, n_nope + head_v),
                                     ggml::row_size(ty, (n_nope + head_v) * n_head), ggml::row_size(ty, n_nope));
        v_states = ggml::cont(ctx, v_states);

        // rope the last n_rot dimensions of q, and k_pe
        q = rope(b, m, q, b.cp.freq_base, b.cp.freq_scale, factors);
        q = ggml::rope_set_offset(q, n_nope as i32);
        k_pe = rope(b, m, k_pe, b.cp.freq_base, b.cp.freq_scale, factors);
        let k_states = ggml::concat(ctx, k_nope, ggml::repeat_4d(ctx, k_pe, n_rope, n_head, n_tokens, 1), 0);
        cur = build_attn(b, m, c, il, ly.wo, ggml::NONE, q, k_states, v_states, kq_scale);
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpSA = ggml::get_rows(ctx, inpSA, b.inp.out_ids);
        }
        cur = ggml::scale(ctx, cur, scale_res);
        let ffn_inp = ggml::add(ctx, cur, inpSA);
        cur = build_norm_rms(b, m, ffn_inp, ly.ffn_norm, il);
        cur = build_ffn_swiglu(b, ly, cur);
        cur = ggml::scale(ctx, cur, scale_res);
        inpL = l_out(b, ggml::add(ctx, cur, ffn_inp), il);
    }
    var cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    b.t_embd = cur;
    // the head's scale, after the embeddings' hidden state
    let n_embd_f: f32 = hp.n_embd;
    cur = ggml::scale(ctx, cur, n_embd_base / n_embd_f);
    return mm(b, m.output, cur);
}

// models/plm.cpp: MiniCPM3's attention with the query in one product, a
// ReLU² feed-forward, the token embeddings as the output.
fn build_plm(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_tokens = b.n_tokens;
    let head_k = hp.n_embd_head_k as i64;
    let head_v = hp.n_embd_head_v as i64;
    let kq_scale = 1.0 / sqrt(head_k as f32);
    let n_rope = hp.n_rot as i64;
    let n_nope = head_k - n_rope;
    let kv_lora_rank = hp.n_lora_kv as i64;

    var inpL = inp_embd(b, m);
    for il in n_layer {
        let ly = m.layers[il];
        let n_head = hp.n_head[il] as i64;
        var inpSA = inpL;
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);

        var q = mm(b, ly.wq, cur);
        q = ggml::reshape_3d(ctx, q, head_k, n_head, n_tokens);

        let kv_pe = mm(b, ly.wkv_a_mqa, cur);
        var kv_compressed = ggml::view_2d(ctx, kv_pe, kv_lora_rank, n_tokens, ggml::nb(kv_pe, 1), 0);
        var k_pe = ggml::view_3d(ctx, kv_pe, n_rope, 1, n_tokens, ggml::nb(kv_pe, 1), ggml::nb(kv_pe, 1),
                                 ggml::row_size(ggml::tensor_type(kv_pe), kv_lora_rank));
        kv_compressed = build_norm_rms(b, m, kv_compressed, ly.attn_kv_a_norm, il);
        let kv = mm(b, ly.wkv_b, kv_compressed);
        let ty = ggml::tensor_type(kv);
        let k_nope = ggml::view_3d(ctx, kv, n_nope, n_head, n_tokens, ggml::row_size(ty, n_nope + head_v),
                                   ggml::row_size(ty, n_head * (n_nope + head_v)), 0);
        var v_states = ggml::view_3d(ctx, kv, head_v, n_head, n_tokens, ggml::row_size(ty, n_nope + head_v),
                                     ggml::row_size(ty, (n_nope + head_v) * n_head), ggml::row_size(ty, n_nope));
        // V by head, as the KV cache's cpy_v takes it: plm.cpp views it as
        // {n_embd_head_v * n_head, n_tokens}, which cpy_v reads as n_tokens heads
        // of one token: with flash attention ggml_set_rows aborts (docs/verification.md)
        v_states = ggml::cont(ctx, v_states);

        // rope the last n_rot dimensions of q, and k_pe
        q = rope(b, m, q, b.cp.freq_base, b.cp.freq_scale, ggml::NONE);
        q = ggml::rope_set_offset(q, n_nope as i32);
        k_pe = rope(b, m, k_pe, b.cp.freq_base, b.cp.freq_scale, ggml::NONE);
        let k_states = ggml::concat(ctx, k_nope, ggml::repeat_4d(ctx, k_pe, n_rope, n_head, n_tokens, 1), 0);
        cur = build_attn(b, m, c, il, ly.wo, ggml::NONE, q, k_states, v_states, kq_scale);
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpSA = ggml::get_rows(ctx, inpSA, b.inp.out_ids);
        }
        let ffn_inp = ggml::add(ctx, cur, inpSA);
        cur = build_norm_rms(b, m, ffn_inp, ly.ffn_norm, il);
        cur = build_ffn_relu_sqr(b, ly, cur);
        inpL = l_out(b, ggml::add(ctx, cur, ffn_inp), il);
    }
    let cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    b.t_embd = cur;
    return mm(b, m.output, cur);
}

// rwkv6's attention (build_rwkv6_time_mix).
fn build_rwkv6_time_mix(b: Build&, m: model::Model&, c: Context&, ly: model::Layer, cur_in: ggml::Tensor, x_prev: ggml::Tensor, il: i64) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_tokens = b.n_tokens;
    let n_seqs = b.n_seqs;
    let n_seq_tokens = n_tokens / n_seqs;
    let n_embd = hp.n_embd as i64;
    let head_size = hp.wkv_head_size as i64;
    let n_head = n_embd / head_size;
    let n_head_kv = hp.n_head_kv[il] as i64;
    let is_qrwkv = ly.time_mix_first.p == 0;
    let f32s: i64 = 4;

    var sx = ggml::sub(ctx, x_prev, cur_in);
    sx = ggml::reshape_2d(ctx, sx, n_embd, n_tokens);
    var cur = ggml::reshape_2d(ctx, cur_in, n_embd, n_tokens);
    var xxx = ggml::add(ctx, ggml::mul(ctx, sx, ly.time_mix_lerp_x), cur);
    xxx = ggml::reshape_4d(ctx, ggml::tanh(ctx, mm(b, ly.time_mix_w1, xxx)), ggml::ne(ly.time_mix_w1, 1) / 5, 1, 5, n_tokens);
    xxx = ggml::cont(ctx, ggml::permute(ctx, xxx, 0, 1, 3, 2));
    xxx = mm(b, ggml::reshape_4d(ctx, ly.time_mix_w2, ggml::ne(ly.time_mix_w2, 0), ggml::ne(ly.time_mix_w2, 1), 1, 5), xxx);
    fn part(t: ggml::Tensor, i: i64) -> ggml::Tensor { ggml::view_2d(ctx, t, n_embd, n_tokens, ggml::nb(t, 1), n_embd * n_tokens * i * f32s) }
    var xw = ggml::NONE;
    var xk = ggml::NONE;
    var xv = ggml::NONE;
    var xr = ggml::NONE;
    var xg = ggml::NONE;
    if ly.time_mix_lerp_fused.p != 0 {
        sx = ggml::reshape_3d(ctx, sx, n_embd, 1, n_tokens);
        cur = ggml::reshape_3d(ctx, cur, n_embd, 1, n_tokens);
        xxx = ggml::add(ctx, ggml::mul(ctx, ggml::add(ctx, xxx, ly.time_mix_lerp_fused), sx), cur);
        xw = part(xxx, 0); xk = part(xxx, 1); xv = part(xxx, 2); xr = part(xxx, 3); xg = part(xxx, 4);
    } else {
        fn lerp(x: ggml::Tensor, l: ggml::Tensor) -> ggml::Tensor { ggml::add(ctx, ggml::mul(ctx, ggml::add(ctx, x, l), sx), cur) }
        xw = lerp(part(xxx, 0), ly.time_mix_lerp_w);
        xk = lerp(part(xxx, 1), ly.time_mix_lerp_k);
        xv = lerp(part(xxx, 2), ly.time_mix_lerp_v);
        xr = lerp(part(xxx, 3), ly.time_mix_lerp_r);
        xg = lerp(part(xxx, 4), ly.time_mix_lerp_g);
    }
    var r = add_bias(b, mm(b, ly.time_mix_receptance, xr), ly.time_mix_receptance_b);
    var k = add_bias(b, mm(b, ly.time_mix_key, xk), ly.time_mix_key_b);
    var v = add_bias(b, mm(b, ly.time_mix_value, xv), ly.time_mix_value_b);
    var g = mm(b, ly.time_mix_gate, xg);
    g = if is_qrwkv { ggml::sigmoid(ctx, g) } else { ggml::silu(ctx, g) };
    if n_head_kv != 0 && n_head_kv != n_head {
        assert(n_head % n_head_kv == 0);
        k = ggml::reshape_4d(ctx, k, head_size, 1, n_head_kv, n_tokens);
        v = ggml::reshape_4d(ctx, v, head_size, 1, n_head_kv, n_tokens);
        let tmp = ggml::new_tensor_4d(ctx, ggml::TYPE_F32, head_size, n_head / n_head_kv, n_head_kv, n_tokens);
        k = ggml::repeat(ctx, k, tmp);
        v = ggml::repeat(ctx, v, tmp);
    }
    k = ggml::reshape_3d(ctx, k, head_size, n_head, n_tokens);
    v = ggml::reshape_3d(ctx, v, head_size, n_head, n_tokens);
    r = ggml::reshape_3d(ctx, r, head_size, n_head, n_tokens);
    var w = mm(b, ly.time_mix_decay_w2, ggml::tanh(ctx, mm(b, ly.time_mix_decay_w1, xw)));
    w = ggml::add(ctx, w, ly.time_mix_decay);
    w = ggml::exp(ctx, ggml::neg(ctx, ggml::exp(ctx, w)));
    w = ggml::reshape_3d(ctx, w, head_size, n_head, n_tokens);
    if is_qrwkv { k = ggml::sub(ctx, k, ggml::mul(ctx, k, w)); }

    let states = c.s[il];
    let wkv_state = build_rs(b, states, model::n_embd_s(hp));
    let hs: f64 = head_size;
    let neg_half: f64 = -0.5;
    let wkv_output = if is_qrwkv { ggml::gated_linear_attn(ctx, k, v, r, w, wkv_state, pow(hs, neg_half) as f32) }
                     else { ggml::rwkv_wkv6(ctx, k, v, r, ly.time_mix_first, w, wkv_state) };
    cur = ggml::view_1d(ctx, wkv_output, n_embd * n_tokens, 0);
    let new_state = ggml::view_1d(ctx, wkv_output, n_embd * head_size * n_seqs, n_embd * n_tokens * f32s);
    ggml::build_forward_expand(b.gf, ggml::cpy(ctx, new_state, ggml::view_1d(ctx, states, model::n_embd_s(hp) * n_seqs,
                                                                             model::n_embd_s(hp) * b.rs_head * ggml::element_size(states))));
    if !is_qrwkv {
        cur = ggml::reshape_3d(ctx, cur, n_embd / n_head, n_head, n_tokens);
        cur = ggml::norm(ctx, cur, 64e-5);
        cur = ggml::reshape_2d(ctx, cur, n_embd, n_tokens);
        cur = ggml::add(ctx, ggml::mul(ctx, cur, ly.time_mix_ln), ly.time_mix_ln_b);
    } else {
        cur = ggml::reshape_2d(ctx, cur, n_embd, n_tokens);
    }
    cur = ggml::mul(ctx, cur, g);
    cur = mm(b, ly.time_mix_output, cur);
    return ggml::reshape_3d(ctx, cur, n_embd, n_seq_tokens, n_seqs);
}

// rwkv7's attention (build_rwkv7_time_mix); v_first: the
// first layer's values, which the later layers mix in.
fn build_rwkv7_time_mix(b: Build&, m: model::Model&, c: Context&, ly: model::Layer, cur_in: ggml::Tensor, x_prev: ggml::Tensor,
                        v_first: ggml::Tensor&, il: i64) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_tokens = b.n_tokens;
    let n_seqs = b.n_seqs;
    let n_seq_tokens = n_tokens / n_seqs;
    let n_embd = hp.n_embd as i64;
    let head_size = hp.wkv_head_size as i64;
    let head_count = n_embd / head_size;
    let f32s: i64 = 4;
    let has_gating = ly.time_mix_g1.p != 0 && ly.time_mix_g2.p != 0;

    var sx = ggml::sub(ctx, x_prev, cur_in);
    let dummy = ggml::new_tensor_4d(ctx, ggml::TYPE_F32, n_embd, n_seq_tokens, n_seqs, if has_gating { 6 } else { 5 });
    sx = ggml::repeat(ctx, sx, dummy);
    let xxx = ggml::add(ctx, ggml::mul(ctx, sx, ly.time_mix_lerp_fused), cur_in);
    fn part(i: i64) -> ggml::Tensor { ggml::view_2d(ctx, xxx, n_embd, n_tokens, ggml::nb(xxx, 1), n_embd * n_tokens * i * f32s) }
    let xr = part(0);
    let xw = part(1);
    let xk = part(2);
    let xv = part(3);
    let xa = part(4);
    let xg = if has_gating { part(5) } else { ggml::NONE };

    var r = mm(b, ly.time_mix_receptance, xr);
    var w = ggml::add(ctx, mm(b, ly.time_mix_w2, ggml::tanh(ctx, mm(b, ly.time_mix_w1, xw))), ly.time_mix_w0);
    w = ggml::exp(ctx, ggml::scale(ctx, ggml::sigmoid(ctx, w), -0.606531));
    var k = mm(b, ly.time_mix_key, xk);
    var v = mm(b, ly.time_mix_value, xv);
    if v_first.p == 0 {
        v_first = v;
    } else {
        let mix = ggml::sigmoid(ctx, ggml::add(ctx, mm(b, ly.time_mix_v2, mm(b, ly.time_mix_v1, xv)), ly.time_mix_v0));
        v = ggml::add(ctx, v, ggml::mul(ctx, ggml::sub(ctx, v_first, v), mix));
    }
    let g = if has_gating { mm(b, ly.time_mix_g2, ggml::sigmoid(ctx, mm(b, ly.time_mix_g1, xg))) } else { ggml::NONE };
    var a = ggml::sigmoid(ctx, ggml::add(ctx, mm(b, ly.time_mix_a2, mm(b, ly.time_mix_a1, xa)), ly.time_mix_a0));
    var kk = ggml::reshape_3d(ctx, ggml::mul(ctx, k, ly.time_mix_k_k), head_size, head_count, n_tokens);
    kk = ggml::l2_norm(ctx, kk, 1e-12);
    let ka = ggml::mul(ctx, k, ly.time_mix_k_a);
    k = ggml::add(ctx, k, ggml::sub(ctx, ggml::mul(ctx, a, ka), ka));
    r = ggml::reshape_3d(ctx, r, head_size, head_count, n_tokens);
    w = ggml::reshape_3d(ctx, w, head_size, head_count, n_tokens);
    k = ggml::reshape_3d(ctx, k, head_size, head_count, n_tokens);
    v = ggml::reshape_3d(ctx, v, head_size, head_count, n_tokens);
    a = ggml::reshape_3d(ctx, a, head_size, head_count, n_tokens);

    let states = c.s[il];
    let wkv_state = build_rs(b, states, model::n_embd_s(hp));
    let wkv_output = ggml::rwkv_wkv7(ctx, r, w, k, v, ggml::neg(ctx, kk), ggml::mul(ctx, kk, a), wkv_state);
    var cur = ggml::view_1d(ctx, wkv_output, n_embd * n_tokens, 0);
    let new_state = ggml::view_1d(ctx, wkv_output, n_embd * head_size * n_seqs, n_embd * n_tokens * f32s);
    ggml::build_forward_expand(b.gf, ggml::cpy(ctx, new_state, ggml::view_1d(ctx, states, model::n_embd_s(hp) * n_seqs,
                                                                             model::n_embd_s(hp) * b.rs_head * ggml::element_size(states))));
    if ly.time_mix_ln.p != 0 && ly.time_mix_ln_b.p != 0 {
        cur = ggml::reshape_3d(ctx, cur, n_embd / head_count, head_count, n_tokens);
        cur = ggml::norm(ctx, cur, 64e-5);
        cur = ggml::reshape_2d(ctx, cur, n_embd, n_tokens);
        cur = ggml::add(ctx, ggml::mul(ctx, cur, ly.time_mix_ln), ly.time_mix_ln_b);
    } else {
        cur = ggml::reshape_2d(ctx, cur, n_embd, n_tokens);
    }
    let rk = ggml::sum_rows(ctx, ggml::mul(ctx, ggml::mul(ctx, k, r), ggml::reshape_2d(ctx, ly.time_mix_r_k, head_size, head_count)));
    cur = ggml::add(ctx, cur, ggml::reshape_2d(ctx, ggml::mul(ctx, v, rk), n_embd, n_tokens));
    if has_gating { cur = ggml::mul(ctx, cur, g); }
    cur = mm(b, ly.time_mix_output, cur);
    return ggml::reshape_3d(ctx, cur, n_embd, n_seq_tokens, n_seqs);
}

// models/rwkv6.cpp, models/rwkv7.cpp: each layer keeps its last two normed
// inputs (the token shift) and its attention's state.
fn build_rwkv(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_embd = hp.n_embd as i64;
    let n_tokens = b.n_tokens;
    let n_seqs = b.n_seqs;
    let n_seq_tokens = n_tokens / n_seqs;
    let rwkv7 = hp.arch == model::Arch.Rwkv7;
    var v_first = ggml::NONE;

    var inpL = inp_embd(b, m);
    inpL = build_norm_ln(b, m, inpL, m.tok_norm, m.tok_norm_b, 0);
    for il in n_layer {
        let ly = m.layers[il];
        inpL = ggml::reshape_3d(ctx, inpL, n_embd, n_seq_tokens, n_seqs);
        // build_rwkv_token_shift_load
        var token_shift = build_rs(b, c.r[il], model::n_embd_r(hp));
        token_shift = ggml::reshape_3d(ctx, token_shift, n_embd, hp.token_shift_count, n_seqs);
        let att_shift = ggml::view_3d(ctx, token_shift, n_embd, 1, n_seqs, ggml::nb(token_shift, 1), ggml::nb(token_shift, 2), 0);
        let ffn_shift = ggml::view_3d(ctx, token_shift, n_embd, 1, n_seqs, ggml::nb(token_shift, 1), ggml::nb(token_shift, 2),
                                      n_embd * ggml::element_size(token_shift));
        let att_norm = build_norm_ln(b, m, inpL, ly.attn_norm, ly.attn_norm_b, il);
        var x_prev = ggml::concat(ctx, att_shift,
                                  ggml::view_3d(ctx, att_norm, n_embd, n_seq_tokens - 1, n_seqs, ggml::nb(att_norm, 1), ggml::nb(att_norm, 2), 0), 1);
        var cur = if rwkv7 { build_rwkv7_time_mix(b, m, c, ly, att_norm, x_prev, v_first, il) }
                  else { build_rwkv6_time_mix(b, m, c, ly, att_norm, x_prev, il) };
        var ffn_inp = ggml::add(ctx, cur, inpL);
        var ffn_norm = build_norm_ln(b, m, ffn_inp, ly.attn_norm_2, ly.attn_norm_2_b, il);
        x_prev = ggml::concat(ctx, ffn_shift,
                              ggml::view_3d(ctx, ffn_norm, n_embd, n_seq_tokens - 1, n_seqs, ggml::nb(ffn_norm, 1), ggml::nb(ffn_norm, 2), 0), 1);
        token_shift = ggml::concat(ctx,
            ggml::view_3d(ctx, att_norm, n_embd, 1, n_seqs, ggml::nb(att_norm, 1), ggml::nb(att_norm, 2), (n_seq_tokens - 1) * n_embd * ggml::element_size(att_norm)),
            ggml::view_3d(ctx, ffn_norm, n_embd, 1, n_seqs, ggml::nb(ffn_norm, 1), ggml::nb(ffn_norm, 2), (n_seq_tokens - 1) * n_embd * ggml::element_size(ffn_norm)),
            1);
        // the shift state can be a view of the cache, read it before the store overwrites it
        ggml::build_forward_expand(b.gf, x_prev);
        // build_rwkv_token_shift_store
        ggml::build_forward_expand(b.gf, ggml::cpy(ctx, ggml::view_1d(ctx, token_shift, n_embd * n_seqs * hp.token_shift_count, 0),
                                                   ggml::view_1d(ctx, c.r[il], model::n_embd_r(hp) * n_seqs,
                                                                 model::n_embd_r(hp) * b.rs_head * ggml::element_size(c.r[il]))));
        ffn_inp = ggml::reshape_2d(ctx, ffn_inp, n_embd, n_tokens);
        ffn_norm = ggml::reshape_2d(ctx, ffn_norm, n_embd, n_tokens);
        x_prev = ggml::reshape_2d(ctx, x_prev, n_embd, n_tokens);
        cur = ggml::reshape_2d(ctx, cur, n_embd, n_tokens);
        if il == n_layer - 1 {
            ffn_inp = ggml::get_rows(ctx, ffn_inp, b.inp.out_ids);
            ffn_norm = ggml::get_rows(ctx, ffn_norm, b.inp.out_ids);
            x_prev = ggml::get_rows(ctx, x_prev, b.inp.out_ids);
            if !rwkv7 { cur = ggml::get_rows(ctx, cur, b.inp.out_ids); }
        }
        // the channel mix
        let sx = ggml::sub(ctx, x_prev, ffn_norm);
        let xk = ggml::add(ctx, ggml::mul(ctx, sx, ly.channel_mix_lerp_k), ffn_norm);
        let kx = ggml::sqr(ctx, ggml::relu(ctx, mm(b, ly.channel_mix_key, xk)));
        if rwkv7 {
            cur = mm(b, ly.channel_mix_value, kx);
        } else {
            let xr = ggml::add(ctx, ggml::mul(ctx, sx, ly.channel_mix_lerp_r), ffn_norm);
            let rr = ggml::sigmoid(ctx, mm(b, ly.channel_mix_receptance, xr));
            cur = ggml::mul(ctx, rr, mm(b, ly.channel_mix_value, kx));
        }
        cur = ggml::add(ctx, cur, ffn_inp);
        if !rwkv7 && hp.rescale_every_n_layers != 0 && (il + 1) % hp.rescale_every_n_layers == 0 {
            cur = ggml::scale(ctx, cur, 0.5);
        }
        inpL = l_out(b, cur, il);
    }
    let cur = build_norm_ln(b, m, inpL, m.output_norm, m.output_norm_b, -1);
    return lm_head(b, m, cur);
}

// models/arwkv7.cpp: rwkv7's time mix on the RMS-normed input, its shift (one row) kept
// in the state; qwen's SwiGLU feed-forward
fn build_arwkv7(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_embd = hp.n_embd as i64;
    let n_tokens = b.n_tokens;
    let n_seqs = b.n_seqs;
    let n_seq_tokens = n_tokens / n_seqs;
    var v_first = ggml::NONE;
    var inpL = inp_embd(b, m);
    for il in n_layer {
        let ly = m.layers[il];
        inpL = ggml::reshape_3d(ctx, inpL, n_embd, n_seq_tokens, n_seqs);
        // build_rwkv_token_shift_load
        var token_shift = build_rs(b, c.r[il], model::n_embd_r(hp));
        token_shift = ggml::reshape_3d(ctx, token_shift, n_embd, hp.token_shift_count, n_seqs);
        let att_norm = build_norm_rms(b, m, inpL, ly.attn_norm, il);
        let x_prev = ggml::concat(ctx, token_shift,
                                  ggml::view_3d(ctx, att_norm, n_embd, n_seq_tokens - 1, n_seqs, ggml::nb(att_norm, 1), ggml::nb(att_norm, 2), 0), 1);
        var cur = build_rwkv7_time_mix(b, m, c, ly, att_norm, x_prev, v_first, il);
        // build_rwkv_token_shift_store
        token_shift = ggml::view_3d(ctx, att_norm, n_embd, 1, n_seqs, ggml::nb(att_norm, 1), ggml::nb(att_norm, 2),
                                    (n_seq_tokens - 1) * n_embd * ggml::element_size(att_norm));
        ggml::build_forward_expand(b.gf, ggml::cpy(ctx, ggml::view_1d(ctx, token_shift, n_embd * n_seqs * hp.token_shift_count, 0),
                                                   ggml::view_1d(ctx, c.r[il], model::n_embd_r(hp) * n_seqs,
                                                                 model::n_embd_r(hp) * b.rs_head * ggml::element_size(c.r[il]))));
        var ffn_inp = ggml::add(ctx, cur, inpL);
        cur = ggml::reshape_2d(ctx, cur, n_embd, n_tokens);
        ffn_inp = ggml::reshape_2d(ctx, ffn_inp, n_embd, n_tokens);
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            ffn_inp = ggml::get_rows(ctx, ffn_inp, b.inp.out_ids);
        }
        cur = build_norm_rms(b, m, ffn_inp, ly.ffn_norm, il);
        let up = mm(b, ly.ffn_up, cur);
        let gate = mm(b, ly.ffn_gate, cur);
        cur = mm(b, ly.ffn_down, ggml::swiglu_split(ctx, gate, up));
        cur = ggml::add(ctx, cur, ffn_inp);
        inpL = l_out(b, cur, il);
    }
    let cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    return lm_head(b, m, cur);
}

// plamo2's mamba layer (build_plamo2_mamba_layer, one sequence).
fn build_plamo2_mamba_layer(b: Build&, m: model::Model&, c: Context&, ly: model::Layer, cur: ggml::Tensor, il: i64) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let d_conv = hp.ssm_d_conv as i64;
    let d_inner = hp.ssm_d_inner as i64;
    let d_state = hp.ssm_d_state as i64;
    let n_heads = hp.ssm_dt_rank as i64;
    let head_dim = d_inner / n_heads;
    let n_tokens = b.n_tokens;
    let n_seqs = b.n_seqs;
    let n_seq_tokens = n_tokens / n_seqs;
    let kv_head = b.rs_head;
    guard hp.ssm_n_group == 0 else { abort("plamo2: ssm.group_count must be 0"); }
    let conv_states_all = c.r[il];
    let ssm_states_all = c.s[il];

    var conv = build_rs(b, conv_states_all, model::n_embd_r(hp));
    conv = ggml::reshape_3d(ctx, conv, d_conv - 1, d_inner, n_seqs);
    let x3 = ggml::reshape_3d(ctx, cur, ggml::ne(cur, 0), n_seq_tokens, n_seqs);
    var zx = mm(b, ly.ssm_in, x3);
    zx = ggml::permute(ctx, zx, 0, 2, 1, 3);
    zx = ggml::cont_4d(ctx, zx, head_dim * 2, n_heads, n_seq_tokens, n_seqs);
    var x = ggml::view_4d(ctx, zx, head_dim, n_heads, n_seq_tokens, n_seqs, ggml::nb(zx, 1), ggml::nb(zx, 2), ggml::nb(zx, 3),
                          head_dim * ggml::element_size(zx));
    x = ggml::cont_3d(ctx, x, head_dim * n_heads, n_seq_tokens, n_seqs);
    let z = ggml::view_4d(ctx, zx, head_dim, n_heads, n_seq_tokens, n_seqs, ggml::nb(zx, 1), ggml::nb(zx, 2), ggml::nb(zx, 3), 0);

    // the convolution; its last d_conv - 1 inputs back into the state
    let conv_x = ggml::concat(ctx, conv, ggml::transpose(ctx, x), 0);
    let last_conv = ggml::view_3d(ctx, conv_x, d_conv - 1, d_inner, n_seqs, ggml::nb(conv_x, 1), ggml::nb(conv_x, 2),
                                  n_seq_tokens * ggml::nb(conv_x, 0));
    ggml::build_forward_expand(b.gf, ggml::cpy(ctx, last_conv, ggml::view_1d(ctx, conv_states_all, (d_conv - 1) * d_inner * n_seqs,
                                                                             kv_head * (d_conv - 1) * d_inner * ggml::element_size(conv_states_all))));
    x = ggml::ssm_conv(ctx, conv_x, ly.ssm_conv1d);
    x = ggml::silu(ctx, x);

    let x_bcdt = mm(b, ly.ssm_x, x);
    let dt_dim = max(64, hp.n_embd as i64 / 16);
    let es = ggml::element_size(x_bcdt);
    var bm = ggml::view_3d(ctx, x_bcdt, d_state, n_seq_tokens, n_seqs, ggml::nb(x_bcdt, 1), ggml::nb(x_bcdt, 2), 0);
    var cm = ggml::view_3d(ctx, x_bcdt, d_state, n_seq_tokens, n_seqs, ggml::nb(x_bcdt, 1), ggml::nb(x_bcdt, 2), es * d_state);
    var dt = ggml::view_3d(ctx, x_bcdt, dt_dim, n_seq_tokens, n_seqs, ggml::nb(x_bcdt, 1), ggml::nb(x_bcdt, 2), es * 2 * d_state);
    bm = build_norm_rms(b, m, bm, ly.ssm_b_norm, il);
    cm = build_norm_rms(b, m, cm, ly.ssm_c_norm, il);
    dt = build_norm_rms(b, m, dt, ly.ssm_dt_norm, il);
    dt = mm(b, ly.ssm_dt, dt);
    dt = ggml::add(ctx, dt, ly.ssm_dt_b);
    let a = ggml::reshape_2d(ctx, ly.ssm_a, 1, n_heads);
    let ex = ggml::element_size(x);
    x = ggml::view_4d(ctx, x, head_dim, n_heads, n_seq_tokens, n_seqs, head_dim * ex, head_dim * n_heads * ex, head_dim * n_heads * n_seq_tokens * ex, 0);
    bm = ggml::view_4d(ctx, bm, d_state, 1, n_seq_tokens, n_seqs, d_state * ggml::nb(bm, 0), ggml::nb(bm, 1), ggml::nb(bm, 2), 0);
    cm = ggml::view_4d(ctx, cm, d_state, 1, n_seq_tokens, n_seqs, d_state * ggml::nb(cm, 0), ggml::nb(cm, 1), ggml::nb(cm, 2), 0);
    let y_ssm = build_rs_scan(b, ssm_states_all, model::n_embd_s(hp), d_state, head_dim, n_heads, x, dt, a, bm, cm, 1);
    ggml::build_forward_expand(b.gf, y_ssm);
    let n_s = n_heads * head_dim * d_state;
    // at kv_head * n_seqs states, as llama.cpp's plamo2 writes them
    ggml::build_forward_expand(b.gf, ggml::cpy(ctx,
        ggml::view_1d(ctx, y_ssm, n_s * n_seqs, n_heads * head_dim * n_seq_tokens * n_seqs * ggml::element_size(y_ssm)),
        ggml::view_1d(ctx, ssm_states_all, n_s * n_seqs, kv_head * n_seqs * n_s * ggml::element_size(ssm_states_all))));
    var y = ggml::view_4d(ctx, y_ssm, head_dim, n_heads, n_seq_tokens, n_seqs, head_dim * ex, head_dim * n_heads * ex, head_dim * n_heads * n_seq_tokens * ex, 0);
    let d = ggml::reshape_2d(ctx, ly.ssm_d, 1, n_heads);
    y = ggml::add(ctx, y, ggml::mul(ctx, x, d));
    y = ggml::swiglu_split(ctx, ggml::cont(ctx, z), y);
    y = ggml::view_3d(ctx, y, head_dim * n_heads, n_seq_tokens, n_seqs, ggml::nb(y, 2), ggml::nb(y, 3), 0);
    let out = mm(b, ly.ssm_out, y);
    return ggml::reshape_2d(ctx, out, ggml::ne(out, 0), n_tokens);
}

// models/plamo2.cpp
fn build_plamo2(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_embd_head_v = hp.n_embd_head_v as i64;

    var inpL = inp_embd(b, m);
    for il in n_layer {
        let ly = m.layers[il];
        var residual = inpL;
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);
        if hp.is_recr[il] {
            cur = build_plamo2_mamba_layer(b, m, c, ly, cur, il);
        } else {
            var q, k, v = build_qkv(b, m, ly, cur, il);
            q = build_norm_rms(b, m, q, ly.attn_q_norm, il);
            q = rope(b, m, q, b.cp.freq_base, b.cp.freq_scale);
            k = build_norm_rms(b, m, k, ly.attn_k_norm, il);
            k = rope(b, m, k, b.cp.freq_base, b.cp.freq_scale);
            cur = build_attn(b, m, c, il, ly.wo, ggml::NONE, q, k, v, 1.0 / sqrt(n_embd_head_v as f32));
        }
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            residual = ggml::get_rows(ctx, residual, b.inp.out_ids);
        }
        cur = build_norm_rms(b, m, cur, ly.attn_post_norm, il);
        cur = ggml::add(ctx, cur, residual);
        residual = cur;
        cur = build_norm_rms(b, m, cur, ly.ffn_norm, il);
        cur = mm(b, ly.ffn_down, ggml::swiglu(ctx, mm(b, ly.ffn_up, cur)));
        cur = build_norm_rms(b, m, cur, ly.ffn_post_norm, il);
        inpL = ggml::add(ctx, cur, residual);    // no l_out: llama.cpp's plamo2 names none
    }
    let cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    return lm_head(b, m, cur);
}

// models/nemotron-h.cpp (without experts), nemotron-h-moe.cpp's trunk
fn build_nemotron_h(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_embd_head = hp.n_embd_head_v as i64;
    let kq_scale: f32 = if hp.f_attention_scale == 0.0 { 1.0 / sqrt(n_embd_head as f32) } else { hp.f_attention_scale };

    var inpL = inp_embd(b, m);
    ggml::build_forward_expand(b.gf, inpL);
    for il in n_layer {
        let ly = m.layers[il];
        var inpSA = inpL;
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);
        if hp.is_recr[il] {
            cur = build_mamba2_layer(b, m, c, ly, cur, il);
        } else if hp.n_ff[il] == 0 {
            let q, k, v = build_qkv(b, m, ly, cur, il);
            cur = build_attn(b, m, c, il, ly.wo, ly.bo, q, k, v, kq_scale);
        } else {
            // llama.cpp names the feed-forward's output l_out, in these layers alone (build_ffn_layer)
            cur = l_out(b, build_ffn_relu_sqr(b, ly, cur), il);
        }
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpSA = ggml::get_rows(ctx, inpSA, b.inp.out_ids);
        }
        inpL = ggml::add(ctx, cur, inpSA);
    }
    let cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    return lm_head(b, m, cur);
}

// models/plamo3.cpp
fn build_plamo3(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let attn_scale = 1.0 / sqrt(hp.n_embd_head_k as f32);

    var inpL = inp_embd(b, m);
    for il in n_layer {
        let ly = m.layers[il];
        var residual = inpL;
        let swa = hp.swa_type != model::Swa.None && hp.is_swa[il];
        let freq_base = if swa { hp.rope_freq_base_train_swa } else { b.cp.freq_base };
        let freq_scale = if swa { hp.rope_freq_scale_train_swa } else { b.cp.freq_scale };
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);
        var q, k, v = build_qkv(b, m, ly, cur, il);
        q = build_norm_rms(b, m, q, ly.attn_q_norm, il);
        k = build_norm_rms(b, m, k, ly.attn_k_norm, il);
        q = rope(b, m, q, freq_base, freq_scale);
        k = rope(b, m, k, freq_base, freq_scale);
        cur = build_attn(b, m, c, il, ly.wo, ggml::NONE, q, k, v, attn_scale);
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            residual = ggml::get_rows(ctx, residual, b.inp.out_ids);
        }
        cur = build_norm_rms(b, m, cur, ly.attn_post_norm, il);
        cur = ggml::add(ctx, cur, residual);
        residual = cur;
        cur = build_norm_rms(b, m, cur, ly.ffn_norm, il);
        cur = mm(b, ly.ffn_down, ggml::swiglu(ctx, mm(b, ly.ffn_up, cur)));
        cur = build_norm_rms(b, m, cur, ly.ffn_post_norm, il);
        inpL = l_out(b, ggml::add(ctx, cur, residual), il);
    }
    let cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    return lm_head(b, m, cur);
}

// models/cohere2.cpp: attention and feed-forward side by side, both on the
// normed input
fn build_cohere2(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_embd_head = hp.n_embd_head_v as i64;
    assert(n_embd_head == hp.n_embd_head_k);

    var inpL = inp_embd(b, m);
    for il in n_layer {
        let ly = m.layers[il];
        var cur = build_norm_ln(b, m, inpL, ly.attn_norm, ggml::NONE, il);
        var ffn_inp = cur;
        var q, k, v = build_qkv(b, m, ly, cur, il);
        // command-r: Q and K normed per head (its larger models), every layer roped
        if ly.attn_q_norm.p != 0 { q = build_norm_ln(b, m, q, ly.attn_q_norm, ggml::NONE, il); }
        if ly.attn_k_norm.p != 0 { k = build_norm_ln(b, m, k, ly.attn_k_norm, ggml::NONE, il); }
        if hp.is_swa[il] || hp.arch == model::Arch.CommandR {
            let factors = rope_factors(m, c, ly);
            q = rope(b, m, q, b.cp.freq_base, b.cp.freq_scale, factors);
            k = rope(b, m, k, b.cp.freq_base, b.cp.freq_scale, factors);
        }
        cur = build_attn(b, m, c, il, ly.wo, ly.bo, q, k, v, 1.0 / sqrt(n_embd_head as f32));
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpL = ggml::get_rows(ctx, inpL, b.inp.out_ids);
            ffn_inp = ggml::get_rows(ctx, ffn_inp, b.inp.out_ids);
        }
        let attn_out = cur;
        cur = build_ffn_swiglu(b, ly, ffn_inp);
        cur = ggml::add(ctx, cur, inpL);
        inpL = l_out(b, ggml::add(ctx, cur, attn_out), il);
    }
    var cur = build_norm_ln(b, m, inpL, m.output_norm, ggml::NONE, -1);
    cur = lm_head(b, m, cur);
    if hp.f_logit_scale != 0.0 { cur = ggml::scale(ctx, cur, hp.f_logit_scale); }
    return cur;
}

// models/cohere2moe.cpp: cohere2's parallel layers (LayerNorm, or RMS when
// the file gives its epsilon), the feed-forward dense or the experts
// averaged with the shared experts, logits scaled.
fn build_cohere2moe(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_embd_head = hp.n_embd_head_v as i64;
    assert(n_embd_head == hp.n_embd_head_k && n_embd_head == hp.n_rot);
    let ln = hp.f_norm_rms_eps == 0.0;
    fn norm(x: ggml::Tensor, w: ggml::Tensor, il: i64) -> ggml::Tensor {
        return if ln { build_norm_ln(b, m, x, w, ggml::NONE, il) } else { build_norm_rms(b, m, x, w, il) };
    }

    var inpL = inp_embd(b, m);
    for il in n_layer {
        let ly = m.layers[il];
        var cur = norm(inpL, ly.attn_norm, il);
        var ffn_inp = cur;
        var q, k, v = build_qkv(b, m, ly, cur, il);
        if has_rope(hp, il) {
            q = rope(b, m, q, b.cp.freq_base, b.cp.freq_scale);
            k = rope(b, m, k, b.cp.freq_base, b.cp.freq_scale);
        }
        cur = build_attn(b, m, c, il, ly.wo, ly.bo, q, k, v, 1.0 / sqrt(n_embd_head as f32));
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpL = ggml::get_rows(ctx, inpL, b.inp.out_ids);
            ffn_inp = ggml::get_rows(ctx, ffn_inp, b.inp.out_ids);
        }
        let attn_out = cur;
        if ly.ffn_gate_inp.p == 0 {
            cur = build_ffn_swiglu(b, ly, ffn_inp);
        } else {
            cur = build_moe_ffn(b, m, ly, ffn_inp, Ffn.Silu, hp.expert_weights_norm, hp.expert_weights_scale, hp.expert_gating_func,
                                ggml::NONE, ggml::NONE, -1, -1, il);
            if ly.ffn_up_shexp.p != 0 {
                let shexp = build_ffn_swiglu(b, model::Layer { ffn_up: ly.ffn_up_shexp, ffn_gate: ly.ffn_gate_shexp,
                                                               ffn_down: ly.ffn_down_shexp, .. }, ffn_inp);
                cur = ggml::scale(ctx, ggml::add(ctx, cur, shexp), 0.5);
            }
        }
        cur = ggml::add(ctx, cur, inpL);
        inpL = l_out(b, ggml::add(ctx, cur, attn_out), il);
    }
    var cur = norm(inpL, m.output_norm, -1);
    cur = lm_head(b, m, cur);
    if hp.f_logit_scale != 0.0 { cur = ggml::scale(ctx, cur, hp.f_logit_scale); }
    return cur;
}

// models/pangu-embed.cpp
fn build_pangu_embed(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_embd_head = hp.n_embd_head_v as i64;
    assert(n_embd_head == hp.n_embd_head_k && n_embd_head == hp.n_rot);

    var inpL = inp_embd(b, m);
    for il in n_layer {
        let ly = m.layers[il];
        var inpSA = inpL;
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);
        var q, k, v = build_qkv(b, m, ly, cur, il);
        q = rope(b, m, q, b.cp.freq_base, b.cp.freq_scale);
        k = rope(b, m, k, b.cp.freq_base, b.cp.freq_scale);
        cur = build_attn(b, m, c, il, ly.wo, ly.bo, q, k, v, 1.0 / sqrt(n_embd_head as f32));
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpSA = ggml::get_rows(ctx, inpSA, b.inp.out_ids);
        }
        let ffn_inp = ggml::add(ctx, cur, inpSA);
        cur = build_norm_rms(b, m, ffn_inp, ly.ffn_norm, il);
        cur = build_ffn_swiglu(b, ly, cur);
        inpL = l_out(b, ggml::add(ctx, cur, ffn_inp), il);
    }
    let cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    return lm_head(b, m, cur);
}

// models/limite.cpp
fn build_limite(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_embd = hp.n_embd as i64;
    let n_embd_head = hp.n_embd_head_k as i64;
    let n_taps = hp.n_mudd_taps as i64;
    let n_tokens = b.n_tokens;
    assert(n_embd_head == hp.n_embd_head_v);

    var inpL = inp_embd(b, m);
    // value embeddings, looked up by token
    let n_head_kv0 = hp.n_head_kv[0] as i64;
    let inp_ve = ggml::reshape_3d(ctx, ggml::get_rows(ctx, m.value_embd, b.inp.tokens), n_embd_head, n_head_kv0, n_tokens);
    inpL = build_norm_rms(b, m, inpL, ggml::NONE, -1);

    // hist[il]: the input of layer il, read by the dense connections
    var hist: ggml::Tensor[>..] = [];
    for il in n_layer {
        let ly = m.layers[il];
        let n_head = hp.n_head[il] as i64;
        let n_head_kv = hp.n_head_kv[il] as i64;
        hist.push(inpL);
        var resid = inpL;
        var cur = inpL;
        if ly.mudd_up.p != 0 {
            if n_taps == 4 { abort("limite with four taps (dsv4_hc_pre): not ported yet"); }
            var w = build_norm_rms(b, m, inpL, ggml::NONE, -1);
            w = ggml::gelu_erf(ctx, mm(b, ly.mudd_down, w));
            w = ggml::add(ctx, mm(b, ly.mudd_up, w), ly.mudd_up_b);
            var stack = ggml::NONE;
            for j in n_taps {
                let tap = hp.mudd_tap_idx[il * n_taps + j] as i64;
                assert(tap >= 0 && tap <= il);
                let h = ggml::reshape_3d(ctx, hist[tap], n_embd, 1, n_tokens);
                stack = if stack.p != 0 { ggml::concat(ctx, stack, h, 1) } else { h };
            }
            fn mix(offset: i64) -> ggml::Tensor {
                let wj = ggml::view_3d(ctx, w, 1, n_taps, n_tokens, ggml::nb(w, 0), ggml::nb(w, 1), offset);
                let mt = ggml::cont(ctx, ggml::permute(ctx, ggml::mul(ctx, stack, wj), 1, 0, 2, 3));
                return ggml::reshape_2d(ctx, ggml::sum_rows(ctx, mt), n_embd, n_tokens);
            }
            cur = mix(0);
            resid = mix(n_taps * ggml::nb(w, 0));
        }
        let attn_in = build_norm_rms(b, m, cur, ggml::NONE, -1);
        var q, k, v = build_qkv(b, m, ly, attn_in, il);
        if ly.attn_ve_gate.p != 0 {
            var gate = ggml::sigmoid(ctx, mm(b, ly.attn_ve_gate, attn_in));
            gate = ggml::reshape_3d(ctx, gate, 1, n_head_kv, n_tokens);
            v = ggml::add(ctx, v, ggml::mul(ctx, inp_ve, gate));
        }
        q = ggml::rms_norm(ctx, q, hp.f_norm_rms_eps);
        k = ggml::rms_norm(ctx, k, hp.f_norm_rms_eps);
        // the full attention layers have no positions
        if hp.is_swa[il] {
            q = rope(b, m, q, b.cp.freq_base, b.cp.freq_scale);
            k = rope(b, m, k, b.cp.freq_base, b.cp.freq_scale);
        }
        cur = build_kqv(b, m, c, il, q, k, v, hp.f_attention_scale);
        if ly.attn_xsa_alpha.p != 0 {
            // each head's output loses its projection on the token's own value
            let n_group = n_head / n_head_kv;
            let y = ggml::reshape_4d(ctx, cur, n_embd_head, n_group, n_head_kv, n_tokens);
            var vn = ggml::l2_norm(ctx, v, hp.f_xsa_eps);
            vn = ggml::reshape_4d(ctx, vn, n_embd_head, 1, n_head_kv, n_tokens);
            vn = ggml::repeat(ctx, vn, y);
            var proj = ggml::sum_rows(ctx, ggml::mul(ctx, y, vn));
            proj = ggml::mul(ctx, proj, ggml::reshape_4d(ctx, ly.attn_xsa_alpha, 1, n_group, n_head_kv, 1));
            cur = ggml::sub(ctx, y, ggml::mul(ctx, vn, proj));
        }
        cur = ggml::reshape_3d(ctx, cur, n_embd_head, n_head, n_tokens);
        if ly.attn_gate.p != 0 {
            let gate = ggml::sigmoid(ctx, mm(b, ly.attn_gate, attn_in));
            cur = ggml::mul(ctx, cur, ggml::reshape_3d(ctx, gate, 1, n_head, n_tokens));
        }
        cur = ggml::reshape_2d(ctx, cur, n_embd_head * n_head, n_tokens);
        cur = mm(b, ly.wo, cur);
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            resid = ggml::get_rows(ctx, resid, b.inp.out_ids);
        }
        cur = ggml::add(ctx, ggml::mul(ctx, resid, ly.attn_resid_scale), cur);
        let ffn_inp = cur;
        cur = build_norm_rms(b, m, cur, ggml::NONE, -1);
        cur = build_ffn_swiglu(b, ly, cur);
        inpL = l_out(b, ggml::add(ctx, ggml::mul(ctx, ffn_inp, ly.ffn_resid_scale), cur), il);
    }
    var cur = build_norm_rms(b, m, inpL, ggml::NONE, -1);
    cur = lm_head(b, m, cur);
    // scale * sigmoid((x + shift) / temperature)
    let cap = hp.final_logit_sigmoid_capping;
    if cap[0] != 0.0 && cap[2] != 0.0 {
        cur = ggml::scale_bias(ctx, cur, 1.0 / cap[2], cap[1] / cap[2]);
        cur = ggml::sigmoid(ctx, cur);
        cur = ggml::scale(ctx, cur, cap[0]);
    }
    return cur;
}

// models/hrm-text.cpp
fn build_hrm_text(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let lps = hp.n_hrm_layers_per_stack as i64;
    let n_l = hp.n_hrm_l_cycles as i64;
    let kq_scale = 1.0 / sqrt(hp.n_embd_head_k as f32);

    // one pass of a stack: lps pre-norm layers, then a norm without weight
    fn stack(x: ggml::Tensor, slot_base: i64) -> ggml::Tensor {
        var cur = x;
        for il in lps {
            let s = slot_base + il;
            let ly = m.layers[s];
            var inpSA = cur;
            cur = build_norm_rms(b, m, cur, ggml::NONE, -1);
            var gate = mm(b, ly.attn_gate, cur);
            var q, k, v = build_qkv(b, m, ly, cur, s);
            q = rope(b, m, q, b.cp.freq_base, b.cp.freq_scale);
            k = rope(b, m, k, b.cp.freq_base, b.cp.freq_scale);
            cur = build_kqv(b, m, c, s, q, k, v, kq_scale);
            gate = ggml::sigmoid(ctx, gate);
            cur = ggml::mul(ctx, cur, gate);
            cur = mm(b, ly.wo, cur);
            cur = ggml::add(ctx, cur, inpSA);
            inpSA = cur;
            cur = build_norm_rms(b, m, cur, ggml::NONE, -1);
            cur = build_ffn_swiglu(b, ly, cur);
            cur = l_out(b, ggml::add(ctx, cur, inpSA), s);
        }
        return build_norm_rms(b, m, cur, ggml::NONE, -1);
    }

    var zH = inp_embd(b, m);
    // the low state starts as [n_embd], broadcast over the tokens
    var zL = m.hrm_z_l_init;
    for h in hp.n_hrm_h_cycles as i64 {
        for l in n_l { zL = stack(ggml::add(ctx, zH, zL), (h * (n_l + 1) + l) * lps); }
        zH = stack(ggml::add(ctx, zH, zL), (h * (n_l + 1) + n_l) * lps);
    }
    let cur = ggml::get_rows(ctx, zH, b.inp.out_ids);
    return lm_head(b, m, cur);
}

// models/spark2-5.cpp
fn build_spark2_5(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_embd_head = hp.n_embd_head_v as i64;
    assert(n_embd_head == hp.n_embd_head_k && hp.swa_type == model::Swa.Standard);
    let kq_scale = 1.0 / sqrt(n_embd_head as f32);

    var inpL = inp_embd(b, m);
    for il in n_layer {
        let ly = m.layers[il];
        var inpSA = inpL;
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);
        let n_head = hp.n_head[il] as i64;
        let swa = hp.is_swa[il];
        let freq_base = if swa { hp.rope_freq_base_train_swa } else { b.cp.freq_base };
        let freq_scale = if swa { hp.rope_freq_scale_train_swa } else { b.cp.freq_scale };
        var attn_inp = cur;
        var q, k, v = build_qkv(b, m, ly, cur, il);
        q = rope(b, m, q, freq_base, freq_scale, ggml::NONE, model::rot(hp, il));
        k = rope(b, m, k, freq_base, freq_scale, ggml::NONE, model::rot(hp, il));
        cur = build_kqv(b, m, c, il, q, k, v, kq_scale);
        // the last layer's output rows before the gate and wo (3bf411934)
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            attn_inp = ggml::get_rows(ctx, attn_inp, b.inp.out_ids);
            inpSA = ggml::get_rows(ctx, inpSA, b.inp.out_ids);
        }
        var gate = ggml::sigmoid(ctx, mm(b, ly.attn_gate, attn_inp));
        let n_tokens = ggml::ne(cur, 1);
        cur = ggml::reshape_3d(ctx, cur, n_embd_head, n_head, n_tokens);
        gate = ggml::reshape_3d(ctx, gate, 1, n_head, n_tokens);
        cur = ggml::mul(ctx, cur, gate);
        cur = ggml::reshape_2d(ctx, cur, n_embd_head * n_head, n_tokens);
        cur = mm(b, ly.wo, cur);
        let ffn_inp = ggml::add(ctx, cur, inpSA);
        cur = build_norm_rms(b, m, ffn_inp, ly.ffn_norm, il);
        let up = mm(b, ly.ffn_up, cur);
        let gate_ffn = mm(b, ly.ffn_gate, cur);
        cur = mm(b, ly.ffn_down, ggml::geglu_erf_split(ctx, gate_ffn, up));
        inpL = l_out(b, ggml::add(ctx, cur, ffn_inp), il);
    }
    let cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    return lm_head(b, m, cur);
}

// models/k2-horizon.cpp
fn build_k2_horizon(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_embd_head = hp.n_embd_head_v as i64;
    assert(n_embd_head == hp.n_embd_head_k);
    let n_tokens = b.n_tokens;
    let kq_scale = 1.0 / sqrt(n_embd_head as f32);

    // RMS norm over n_groups equal slices of a row, then one full-width weight
    fn group_rms_norm(x: ggml::Tensor, w: ggml::Tensor) -> ggml::Tensor {
        let n_groups = hp.n_norm_groups as i64;
        let n = ggml::ne(x, 0);
        let nt = ggml::ne(x, 1);
        assert(n_groups > 0 && n % n_groups == 0);
        var cur = ggml::reshape_3d(ctx, x, n / n_groups, n_groups, nt);
        cur = ggml::rms_norm(ctx, cur, hp.f_norm_rms_eps);
        cur = ggml::reshape_2d(ctx, cur, n, nt);
        return if w.p != 0 { ggml::mul(ctx, cur, w) } else { cur };
    }

    var inpL = inp_embd(b, m);
    for il in n_layer {
        let ly = m.layers[il];
        let n_head = hp.n_head[il] as i64;
        let n_head_kv = hp.n_head_kv[il] as i64;
        let is_moe_layer = hp.n_expert > 0 && il >= hp.n_layer_dense_lead;
        let is_mova_layer = is_moe_layer && hp.n_value_expert > 0;
        var inpSA = inpL;
        var cur = group_rms_norm(inpL, ly.attn_norm);
        var attn_inp = cur;      // for the output gate
        var q = mm(b, ly.wq, cur);
        var k = mm(b, ly.wk, cur);
        var v = if is_mova_layer { k2_horizon_routed_value(b, m, ly, cur) } else { mm(b, ly.wv, cur) };
        q = ggml::reshape_3d(ctx, q, n_embd_head, n_head, n_tokens);
        k = ggml::reshape_3d(ctx, k, n_embd_head, n_head_kv, n_tokens);
        v = ggml::reshape_3d(ctx, v, n_embd_head, n_head_kv, n_tokens);
        // a per-head RMS norm, a weight for every head
        if ly.attn_q_norm.p != 0 { q = build_norm_rms(b, m, q, ly.attn_q_norm, il); }
        if ly.attn_k_norm.p != 0 { k = build_norm_rms(b, m, k, ly.attn_k_norm, il); }
        q = rope(b, m, q, b.cp.freq_base, b.cp.freq_scale);
        k = rope(b, m, k, b.cp.freq_base, b.cp.freq_scale);
        if ly.attn_gate.p != 0 {
            // the output gate, before the output projection: softplus with
            // beta = ln(2), log2(1 + 2^x)
            cur = build_kqv(b, m, c, il, q, k, v, kq_scale);
            // the last layer's output rows before the gate and wo (3bf411934)
            if il == n_layer - 1 {
                cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
                inpSA = ggml::get_rows(ctx, inpSA, b.inp.out_ids);
                attn_inp = ggml::get_rows(ctx, attn_inp, b.inp.out_ids);
            }
            var gate = mm(b, ly.attn_gate, attn_inp);
            gate = ggml::scale(ctx, gate, 0.6931471805599453);
            gate = ggml::softplus(ctx, gate);
            gate = ggml::scale(ctx, gate, 1.4426950408889634);
            cur = ggml::mul(ctx, cur, gate);
            cur = mm(b, ly.wo, cur);
        } else {
            cur = build_attn(b, m, c, il, ly.wo, ggml::NONE, q, k, v, kq_scale);
            if il == n_layer - 1 {
                cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
                inpSA = ggml::get_rows(ctx, inpSA, b.inp.out_ids);
            }
        }
        let ffn_inp = ggml::add(ctx, cur, inpSA);
        cur = group_rms_norm(ffn_inp, ly.ffn_norm);
        if is_moe_layer {
            let moe_out = build_moe_ffn(b, m, ly, cur, Ffn.Silu, hp.expert_weights_norm, hp.expert_weights_scale, hp.expert_gating_func);
            cur = if ly.ffn_gate_shexp.p != 0 {
                ggml::add(ctx, moe_out, build_ffn_swiglu(b, model::Layer { ffn_up: ly.ffn_up_shexp, ffn_gate: ly.ffn_gate_shexp,
                                                                           ffn_down: ly.ffn_down_shexp, .. }, cur))
            } else { moe_out };
        } else {
            cur = build_ffn_swiglu(b, ly, cur);
        }
        inpL = l_out(b, ggml::add(ctx, cur, ffn_inp), il);
    }
    let cur = group_rms_norm(inpL, m.output_norm);
    return lm_head(b, m, cur);
}

// k2-horizon's MoVA: each token's value from n_value_expert_used value
// experts, V = sum_k w_k * silu(W_k x) (build_routed_value).
fn k2_horizon_routed_value(b: Build&, m: model::Model&, ly: model::Layer, cur: ggml::Tensor) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_embd = ggml::ne(cur, 0);
    let n_tokens = ggml::ne(cur, 1);
    let n_embd_gqa = ggml::ne(ly.attn_v_exps, 1);
    let n_values = hp.n_value_expert as i64;
    let n_used = hp.n_value_expert_used as i64;
    let logits = mm(b, ly.attn_v_gate, cur);
    var probs = match hp.expert_gating_func {
        Softmax => ggml::soft_max(ctx, logits),
        Sigmoid => ggml::sigmoid(ctx, logits),
        _ => { abort("unsupported K2 Horizon value-router gating function"); },
    };
    // the bias only chooses the experts, not their weights
    let selection_probs = if ly.attn_v_gate_b.p != 0 { ggml::add(ctx, probs, ly.attn_v_gate_b) } else { probs };
    let selected = ggml::argsort_top_k(ctx, selection_probs, n_used as i32);
    probs = ggml::reshape_3d(ctx, probs, 1, n_values, n_tokens);
    var weights = ggml::get_rows(ctx, probs, selected);
    if hp.expert_weights_norm {
        weights = ggml::reshape_2d(ctx, weights, n_used, n_tokens);
        var sum = ggml::sum_rows(ctx, weights);
        sum = ggml::clamp(ctx, sum, 6.103515625e-5, 1.0 / 0.0);
        weights = ggml::div(ctx, weights, sum);
        weights = ggml::reshape_3d(ctx, weights, 1, n_used, n_tokens);
    }
    if hp.expert_weights_scale != 0.0 && hp.expert_weights_scale != 1.0 { weights = ggml::scale(ctx, weights, hp.expert_weights_scale); }
    var values = mm_id(b, ly.attn_v_exps, ggml::reshape_3d(ctx, cur, n_embd, 1, n_tokens), selected);
    values = ggml::silu(ctx, values);
    values = ggml::mul(ctx, values, weights);
    // the chosen experts added up: their views first, then the adds
    var views: ggml::Tensor[>..] = [];
    for i in n_used {
        views.push(ggml::view_3d(ctx, values, n_embd_gqa, 1, n_tokens, ggml::nb(values, 1), ggml::nb(values, 2), i * ggml::nb(values, 1)));
        ggml::build_forward_expand(b.gf, views[i]);
    }
    var out = views[0];
    for i in 1..n_used {
        out = ggml::add(ctx, out, views[i]);
        ggml::build_forward_expand(b.gf, out);
    }
    if n_used == 1 { out = ggml::cont(ctx, out); }
    return out;
}

// models/talkie.cpp: RMS norms without weights, the embeddings (normed)
// added to every layer's output times a learned scale, logits scaled.
fn build_talkie(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_embd_head = hp.n_embd_head_k as i64;
    assert(n_embd_head == hp.n_embd_head_v && n_embd_head == hp.n_rot);

    var inpL = inp_embd(b, m);
    inpL = build_norm_rms(b, m, inpL, ggml::NONE, -1);
    let embd_skip = inpL;
    for il in n_layer {
        let ly = m.layers[il];
        var inpSA = inpL;
        var inp_skip = embd_skip;
        var cur = build_norm_rms(b, m, inpL, ggml::NONE, il);
        var q, k, v = build_qkv(b, m, ly, cur, il);
        q = rope(b, m, q, b.cp.freq_base, b.cp.freq_scale);
        k = rope(b, m, k, b.cp.freq_base, b.cp.freq_scale);
        q = build_norm_rms(b, m, q, ly.attn_q_norm, il);
        k = build_norm_rms(b, m, k, ggml::NONE, il);
        cur = build_attn(b, m, c, il, ly.wo, ggml::NONE, q, k, v, 1.0 / sqrt(n_embd_head as f32));
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpSA = ggml::get_rows(ctx, inpSA, b.inp.out_ids);
            inp_skip = ggml::get_rows(ctx, inp_skip, b.inp.out_ids);
        }
        let ffn_inp = ggml::add(ctx, cur, inpSA);
        cur = build_norm_rms(b, m, ffn_inp, ggml::NONE, il);
        cur = build_ffn_swiglu(b, ly, cur);
        cur = ggml::add(ctx, cur, ffn_inp);
        cur = ggml::add(ctx, cur, ggml::mul(ctx, inp_skip, ly.out_scale));
        inpL = l_out(b, cur, il);
    }
    let cur = build_norm_rms(b, m, inpL, ggml::NONE, -1);
    return ggml::scale(ctx, lm_head(b, m, cur), hp.f_logit_scale);
}

// models/ernie4-5-moe.cpp: experts in every n_moe_layer_step-th layer
// after the leading dense ones, and a shared expert.
fn build_ernie4_5_moe(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_embd_head = hp.n_embd_head_v as i64;
    assert(n_embd_head == hp.n_embd_head_k && n_embd_head == hp.n_rot);
    assert(hp.n_moe_layer_step > 0);

    var inpL = inp_embd(b, m);
    for il in n_layer {
        let ly = m.layers[il];
        var inpSA = inpL;
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);
        var q, k, v = build_qkv(b, m, ly, cur, il);
        q = rope(b, m, q, b.cp.freq_base, b.cp.freq_scale);
        k = rope(b, m, k, b.cp.freq_base, b.cp.freq_scale);
        cur = build_attn(b, m, c, il, ly.wo, ggml::NONE, q, k, v, 1.0 / sqrt(n_embd_head as f32));
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpSA = ggml::get_rows(ctx, inpSA, b.inp.out_ids);
        }
        let ffn_inp = ggml::add(ctx, cur, inpSA);
        cur = build_norm_rms(b, m, ffn_inp, ly.ffn_norm, il);
        let is_moe_layer = il >= hp.n_layer_dense_lead && (il + 1) % hp.n_moe_layer_step == 0;
        if !is_moe_layer {
            // a layer loaded with experts but not one of these: build_ffn
            // without weights, the activation alone
            cur = if ly.ffn_up.p == 0 { ggml::silu(ctx, cur) } else { build_ffn_swiglu(b, ly, cur) };
        } else {
            let moe_out = build_moe_ffn(b, m, ly, cur, Ffn.Silu, true, hp.expert_weights_scale, model::Gating.Softmax);
            cur = if hp.n_ff_shexp > 0 {
                ggml::add(ctx, moe_out, build_ffn_swiglu(b, model::Layer { ffn_up: ly.ffn_up_shexp, ffn_gate: ly.ffn_gate_shexp,
                                                                           ffn_down: ly.ffn_down_shexp, .. }, cur))
            } else { moe_out };
        }
        inpL = l_out(b, ggml::add(ctx, cur, ffn_inp), il);
    }
    let cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    return lm_head(b, m, cur);
}

// models/deepseek2.cpp: multi-head latent attention, Q's no-rope part
// absorbed into the latent (wk_b) and the values out of it after the
// attention (wv_b); experts with shared experts. Its projections but the
// output's are plain products (no weight scale).
fn build_deepseek2(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_tokens = b.n_tokens;
    let is_ocr = hp.arch == model::Arch.Deepseek2Ocr;
    // n_embd_head_k_mla(): the head's size without MLA
    let n_embd_head_k = if is_ocr { hp.n_embd_head_k as i64 } else { hp.n_embd_head_k_mla as i64 };
    let n_embd_head_qk_rope = hp.n_rot as i64;
    let n_embd_head_qk_nope = n_embd_head_k - n_embd_head_qk_rope;
    let kv_lora_rank = hp.n_lora_kv as i64;
    assert(b.cp.ext_factor >= 0.0);
    let freq_scale = b.cp.freq_scale;
    let attn_factor_org = b.cp.attn_factor * (1.0 + 0.1 * log(1.0 / freq_scale));
    let mscale = attn_factor_org * (1.0 + 0.1 * hp.rope_yarn_log_mul * log(1.0 / freq_scale));
    let kq_scale = 1.0 * mscale * mscale / sqrt(n_embd_head_k as f32);

    var inpL = inp_embd(b, m);
    var prev_top_k = ggml::NONE;
    for il in n_layer {
        let ly = m.layers[il];
        let n_head = hp.n_head[il] as i64;
        var inpSA = inpL;
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);
        if is_ocr {
            // deepseek2-ocr: plain attention, Q and K roped over the whole head
            let n_embed_head = hp.n_embd / n_head;
            assert(n_embed_head == n_embd_head_k && n_embed_head == hp.n_embd_head_v as i64);
            let qcur, kcur, vcur = build_qkv(b, m, ly, cur, il, n_embed_head);
            assert(abs(b.cp.freq_base - 10000.0) < 1e-4);
            let rp = rope_params(m, c, il);
            let q_pe = rope_rp(b, m, qcur, rp);
            let k_pe = rope_rp(b, m, kcur, rp);
            cur = build_attn(b, m, c, il, ly.wo, ggml::NONE, q_pe, k_pe, vcur, kq_scale);
        } else {
            // MLA: the keys and values compressed, K's rope part shared by the heads
            var q = ggml::NONE;
            var top_k_mask = ggml::NONE;
            var n_kv_max: i64 = -1;
            if ly.wq.p == 0 {
                let qr = build_norm_rms(b, m, mm(b, ly.wq_a, cur), ly.attn_q_a_norm, il);
                if hp.indexer_top_k > 0 {
                    // deepseek32, glm-dsa: the keys the lightning indexer picks, the others
                    // masked; glm-dsa's layers without an indexer reuse the last one's
                    if hp.indexer_full[il] {
                        let iq = ggml::reshape_3d(ctx, mm(b, ly.indexer_attn_q_b, qr), hp.indexer_head_size, hp.indexer_n_head, n_tokens);
                        prev_top_k = build_dsa_top_k(b, m, c, ly, cur, iq, il);
                    }
                    assert(prev_top_k.p != 0);
                    top_k_mask = build_top_k_mask(b, b.inp.mask, prev_top_k);
                    n_kv_max = ggml::ne(prev_top_k, 0);
                }
                q = mm(b, ly.wq_b, qr);
            } else {
                q = mm(b, ly.wq, cur);
            }
            q = ggml::reshape_3d(ctx, q, n_embd_head_k, n_head, n_tokens);
            let kv_cmpr_pe = mm(b, ly.wkv_a_mqa, cur);
            let ty = ggml::tensor_type(kv_cmpr_pe);
            var kv_cmpr = ggml::view_2d(ctx, kv_cmpr_pe, kv_lora_rank, n_tokens, ggml::row_size(ty, kv_lora_rank + n_embd_head_qk_rope), 0);
            var k_pe = ggml::view_3d(ctx, kv_cmpr_pe, n_embd_head_qk_rope, 1, n_tokens,
                                     ggml::row_size(ty, kv_lora_rank + n_embd_head_qk_rope),
                                     ggml::row_size(ty, kv_lora_rank + n_embd_head_qk_rope), ggml::row_size(ty, kv_lora_rank));
            k_pe = rope(b, m, k_pe, b.cp.freq_base, b.cp.freq_scale);
            kv_cmpr = build_norm_rms(b, m, kv_cmpr, ly.attn_kv_a_norm, il);
            var q_nope = ggml::view_3d(ctx, q, n_embd_head_qk_nope, n_head, n_tokens, ggml::nb(q, 1), ggml::nb(q, 2), 0);
            var q_pe = ggml::view_3d(ctx, q, n_embd_head_qk_rope, n_head, n_tokens, ggml::nb(q, 1), ggml::nb(q, 2),
                                     ggml::row_size(ggml::tensor_type(q), n_embd_head_qk_nope));
            q_pe = rope(b, m, q_pe, b.cp.freq_base, b.cp.freq_scale);
            q_nope = ggml::permute(ctx, q_nope, 0, 2, 1, 3);
            var q_nope_absorbed = mm(b, ly.wk_b, q_nope);
            q_nope_absorbed = ggml::permute(ctx, q_nope_absorbed, 0, 2, 1, 3);
            var qcur = ggml::concat(ctx, q_nope_absorbed, q_pe, 0);
            kv_cmpr = ggml::reshape_3d(ctx, kv_cmpr, kv_lora_rank, 1, n_tokens);
            let kcur = ggml::concat(ctx, kv_cmpr, k_pe, 0);
            let vcur = kv_cmpr;
            if b.inp.attn_scale.p != 0 { qcur = ggml::mul(ctx, qcur, b.inp.attn_scale); }
            cur = build_attn(b, m, c, il, ly.wo, ggml::NONE, qcur, kcur, vcur, kq_scale, ggml::NONE, ly.wv_b, top_k_mask, n_kv_max);
        }
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpSA = ggml::get_rows(ctx, inpSA, b.inp.out_ids);
        }
        let ffn_inp = ggml::add(ctx, cur, inpSA);
        cur = build_norm_rms(b, m, ffn_inp, ly.ffn_norm, il);
        if il < hp.n_layer_dense_lead {
            cur = build_ffn_swiglu(b, ly, cur);
        } else {
            let moe_out = build_moe_ffn(b, m, ly, cur, Ffn.Silu, hp.expert_weights_norm, hp.expert_weights_scale, hp.expert_gating_func,
                                        ggml::NONE, ggml::NONE, -1, -1, il);
            cur = ggml::add(ctx, moe_out, build_ffn_swiglu(b, model::Layer { ffn_up: ly.ffn_up_shexp, ffn_gate: ly.ffn_gate_shexp,
                                                                             ffn_down: ly.ffn_down_shexp, .. }, cur));
        }
        inpL = l_out(b, ggml::add(ctx, cur, ffn_inp), il);
    }
    let cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    return lm_head(b, m, cur);
}

// The indexer's rope (get_rope_params_indexer): NEOX (glm-dsa's NORM), the
// trained base and scale, no factors; mistral-large4's the layer's.
fn rope_indexer(b: Build&, m: model::Model&, c: Context&, x: ggml::Tensor, il: i64) -> ggml::Tensor {
    let hp .= m.hp;
    if hp.arch == model::Arch.MistralLarge4 {
        var rp = rope_params(m, c, il);
        rp.n_offs = 0;
        return rope_rp(b, m, x, rp);
    }
    if hp.arch == model::Arch.HyV4 {
        // the model's rope type on the last n_rot dimensions of the indexer's heads
        let res = ggml::rope_ext(b.ctx, x, b.inp.pos, ggml::NONE, hp.n_rot as i32, hp.rope_type,
                                 b.cp.n_ctx_orig as i32, b.cp.freq_base, b.cp.freq_scale, b.cp.ext_factor,
                                 b.cp.attn_factor, b.cp.beta_fast, b.cp.beta_slow);
        let n_offs = hp.indexer_head_size - hp.n_rot;
        return if n_offs > 0 { ggml::rope_set_offset(res, n_offs as i32) } else { res };
    }
    let typ: i32 = if hp.arch == model::Arch.GlmDsa { ggml::ROPE_TYPE_NORMAL } else { ggml::ROPE_TYPE_NEOX };
    return ggml::rope_ext(b.ctx, x, b.inp.pos, ggml::NONE, hp.n_rot as i32, typ,
                          b.cp.n_ctx_orig as i32, b.cp.freq_base, b.cp.freq_scale, b.cp.ext_factor,
                          b.cp.attn_factor, b.cp.beta_fast, b.cp.beta_slow);
}

// DSA's lightning indexer: each token's score of the cells, from its own
// queries (iq_in, [head, n_head, n_tokens], the caller's) and weights per
// head against the cells' one key, the top k of them; roped unless the
// layer does not rope (mistral-large4's).
fn build_dsa_top_k(b: Build&, m: model::Model&, c: Context&, ly: model::Layer, cur: ggml::Tensor, iq_in: ggml::Tensor, il: i64) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_tokens = b.n_tokens;
    let n_embd_indexer = hp.indexer_head_size as i64;
    let n_indexer_head = hp.indexer_n_head as i64;
    // kimi-k31's indexer has no rope
    let use_rope = hp.arch != model::Arch.KimiK31 && (hp.arch != model::Arch.MistralLarge4 || hp.rope_pattern[il]);
    var iq = iq_in;
    var ik = mm(b, ly.indexer_attn_k, cur);
    ik = build_norm_ln(b, m, ik, ly.indexer_k_norm, ly.indexer_k_norm_b, il);
    ik = ggml::reshape_3d(ctx, ik, n_embd_indexer, 1, n_tokens);
    if use_rope {
        iq = rope_indexer(b, m, c, iq, il);
        ik = rope_indexer(b, m, c, ik, il);
    }
    if c.lid_rot.p != 0 {
        iq = ggml::mul_mat(ctx, c.lid_rot, iq);
        ik = ggml::mul_mat(ctx, c.lid_rot, ik);
    }
    // the keys into the indexer's cache (cpy_k), at the cells of the batch
    let cache = c.k_lid[il];
    let k_rows = ggml::view_2d(ctx, ik, n_embd_indexer, n_tokens, ggml::nb(ik, 2), 0);
    let k_dst = if n_stream > 1 { ggml::reshape_2d(ctx, cache, ggml::ne(cache, 0), ggml::ne(cache, 1)) } else { cache };
    ggml::build_forward_expand(b.gf, ggml::set_rows(ctx, k_dst, k_rows, b.inp.kv_idxs));
    var iw = mm(b, ly.indexer_proj, cur);
    // the cells of the ubatch's streams (get_k)
    let tk = ggml::tensor_type(cache);
    let n_cells = c.n_ctx_seq;
    let kv = ggml::view_4d(ctx, cache, n_embd_indexer, 1, b.n_kv, b.n_stream,
                           ggml::row_size(tk, n_embd_indexer), ggml::row_size(tk, n_embd_indexer),
                           ggml::row_size(tk, n_embd_indexer * n_cells), ggml::row_size(tk, n_embd_indexer * n_cells) * b.s0);
    let ns = ggml::ne(kv, 3);
    iq = ggml::view_4d(ctx, iq, ggml::ne(iq, 0), ggml::ne(iq, 1), ggml::ne(iq, 2) / ns, ns, ggml::nb(iq, 1), ggml::nb(iq, 2), ggml::nb(iq, 3) / ns, 0);
    iw = ggml::view_4d(ctx, iw, ggml::ne(iw, 0), ggml::ne(iw, 1) / ns, ggml::ne(iw, 2), ns, ggml::nb(iw, 1), ggml::nb(iw, 2) / ns, ggml::nb(iw, 3) / ns, 0);
    let scale_w: f32 = 1.0 / sqrt((n_embd_indexer * n_indexer_head) as f32);
    iw = ggml::scale(ctx, iw, scale_w);
    // the lightning indexer reads an F16 mask: without flash attention one of its own
    var lid_mask = b.inp.mask;
    if ggml::tensor_type(lid_mask) != ggml::TYPE_F16 {
        if b.inp.mask_lid.p == 0 {
            b.inp.mask_lid = ggml::new_tensor_4d(ctx, ggml::TYPE_F16, ggml::ne(lid_mask, 0), ggml::ne(lid_mask, 1), ggml::ne(lid_mask, 2), ggml::ne(lid_mask, 3));
            ggml::set_input(b.inp.mask_lid);
        }
        lid_mask = b.inp.mask_lid;
    }
    let score = ggml::lightning_indexer(ctx, iq, kv, iw, lid_mask);
    let n_top_k = min(ggml::ne(score, 0), hp.indexer_top_k);
    return ggml::cont(ctx, ggml::top_k(ctx, score, n_top_k as i32));
}

// DeepSeek V4's manifold-constrained hyper-connection before a sublayer
// (xing4_0's build_hc_pre, with the fused ops llama.cpp resolves on the CPU
// and Vulkan): the mixes from the streams' RMS norm; pre weighs the streams
// into the sublayer's input, post the output into each stream, comb (by
// Sinkhorn iterations) the streams into each other.
// pre_eps: the pre weights plus hc_eps (glm5-next's)
fn dsv4_hc_pre(b: Build&, m: model::Model&, x: ggml::Tensor, hc_fn: ggml::Tensor, hc_scale: ggml::Tensor, hc_base: ggml::Tensor,
               post: ggml::Tensor&, comb: ggml::Tensor&, pre_eps: bool = false) -> ggml::Tensor {
    var pre = ggml::NONE;
    dsv4_hc_mixes(b, m, x, hc_fn, hc_scale, hc_base, pre, post, comb, pre_eps);
    return ggml::dsv4_hc_pre(b.ctx, x, pre);
}

// the mixes of dsv4_hc_pre (build_hc_mixes): pre, post and comb
fn dsv4_hc_mixes(b: Build&, m: model::Model&, x: ggml::Tensor, hc_fn: ggml::Tensor, hc_scale: ggml::Tensor, hc_base: ggml::Tensor,
                 pre_out: ggml::Tensor&, post: ggml::Tensor&, comb: ggml::Tensor&, pre_eps: bool) {
    let hp .= m.hp;
    let ctx = b.ctx;
    let hc = hp.hc_mult as i64;
    let n_embd = hp.n_embd as i64;
    let nt = ggml::ne(x, 2);
    let flat = ggml::reshape_2d(ctx, x, hc * n_embd, nt);
    let flat_norm = ggml::rms_norm(ctx, flat, hp.f_norm_rms_eps);
    let mixes = mm(b, hc_fn, flat_norm);
    let ts = ggml::tensor_type(hc_scale);
    let tb = ggml::tensor_type(hc_base);
    let tm = ggml::tensor_type(mixes);
    let scale_pre = ggml::view_1d(ctx, hc_scale, 1, 0);
    let scale_post = ggml::view_1d(ctx, hc_scale, 1, ggml::row_size(ts, 1));
    let base_pre = ggml::view_1d(ctx, hc_base, hc, 0);
    let base_post = ggml::view_1d(ctx, hc_base, hc, ggml::row_size(tb, hc));
    var pre = ggml::view_2d(ctx, mixes, hc, nt, ggml::nb(mixes, 1), 0);
    pre = ggml::add(ctx, ggml::mul(ctx, pre, scale_pre), base_pre);
    pre = ggml::sigmoid(ctx, pre);
    if pre_eps { pre = ggml::scale_bias(ctx, pre, 1.0, hp.hc_eps); }
    var p = ggml::view_2d(ctx, mixes, hc, nt, ggml::nb(mixes, 1), ggml::row_size(tm, hc));
    p = ggml::add(ctx, ggml::mul(ctx, p, scale_post), base_post);
    p = ggml::sigmoid(ctx, p);
    post = ggml::scale(ctx, p, 2.0);
    comb = ggml::dsv4_hc_comb(ctx, mixes, hc_scale, hc_base, hp.hc_eps, hp.hc_sinkhorn_iters as i32);
    pre_out = pre;
}

// after the sublayer (build_hc_post, fused): the streams mixed by comb plus
// the output weighed by post
fn dsv4_hc_post(b: Build&, x: ggml::Tensor, residual: ggml::Tensor, post: ggml::Tensor, comb: ggml::Tensor) -> ggml::Tensor {
    let comb_t = ggml::cont(b.ctx, ggml::permute(b.ctx, comb, 1, 0, 2, 3));
    return ggml::dsv4_hc_post(b.ctx, x, residual, post, comb_t);
}

// models/xing4-0.cpp: deepseek2's MLA attention and experts inside DeepSeek
// V4's manifold-constrained hyper-connections; the output the streams' mean.
fn build_xing4_0(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_tokens = b.n_tokens;
    let hc = hp.hc_mult as i64;
    let n_embd = hp.n_embd as i64;
    let n_embd_head_k = hp.n_embd_head_k_mla as i64;
    let n_embd_head_qk_rope = hp.n_rot as i64;
    let n_embd_head_qk_nope = n_embd_head_k - n_embd_head_qk_rope;
    let kv_lora_rank = hp.n_lora_kv as i64;
    assert(b.cp.ext_factor >= 0.0);
    let freq_scale = b.cp.freq_scale;
    let attn_factor_org = b.cp.attn_factor * (1.0 + 0.1 * log(1.0 / freq_scale));
    let mscale = attn_factor_org * (1.0 + 0.1 * hp.rope_yarn_log_mul * log(1.0 / freq_scale));
    let kq_scale = 1.0 * mscale * mscale / sqrt(n_embd_head_k as f32);

    let inp = inp_embd(b, m);
    var inpL = ggml::reshape_3d(ctx, inp, n_embd, 1, n_tokens);
    inpL = ggml::repeat_4d(ctx, inpL, n_embd, hc, n_tokens, 1);
    for il in n_layer {
        let ly = m.layers[il];
        let n_head = hp.n_head[il] as i64;
        var residual = inpL;
        var post = ggml::NONE;
        var comb = ggml::NONE;
        var cur = dsv4_hc_pre(b, m, inpL, ly.hc_attn_fn, ly.hc_attn_scale, ly.hc_attn_base, post, comb);
        cur = build_norm_rms(b, m, cur, ly.attn_norm, il);
        var q = mm(b, ly.wq_a, cur);
        q = build_norm_rms(b, m, q, ly.attn_q_a_norm, il);
        q = mm(b, ly.wq_b, q);
        let qt = ggml::tensor_type(q);
        var q_nope = ggml::view_3d(ctx, q, n_embd_head_qk_nope, n_head, n_tokens, ggml::row_size(qt, n_embd_head_k),
                                   ggml::row_size(qt, n_embd_head_k) * n_head, 0);
        var q_pe = ggml::view_3d(ctx, q, n_embd_head_qk_rope, n_head, n_tokens, ggml::row_size(qt, n_embd_head_k),
                                 ggml::row_size(qt, n_embd_head_k) * n_head, ggml::row_size(qt, n_embd_head_qk_nope));
        let kv_cmpr_pe = mm(b, ly.wkv_a_mqa, cur);
        let kt = ggml::tensor_type(kv_cmpr_pe);
        var kv_cmpr = ggml::view_2d(ctx, kv_cmpr_pe, kv_lora_rank, n_tokens, ggml::row_size(kt, kv_lora_rank + n_embd_head_qk_rope), 0);
        var k_pe = ggml::view_3d(ctx, kv_cmpr_pe, n_embd_head_qk_rope, 1, n_tokens,
                                 ggml::row_size(kt, kv_lora_rank + n_embd_head_qk_rope),
                                 ggml::row_size(kt, kv_lora_rank + n_embd_head_qk_rope), ggml::row_size(kt, kv_lora_rank));
        q_pe = rope(b, m, q_pe, b.cp.freq_base, b.cp.freq_scale);
        k_pe = rope(b, m, k_pe, b.cp.freq_base, b.cp.freq_scale);
        kv_cmpr = build_norm_rms(b, m, kv_cmpr, ly.attn_kv_a_norm, il);
        q_nope = ggml::permute(ctx, q_nope, 0, 2, 1, 3);
        var q_nope_absorbed = mm(b, ly.wk_b, q_nope);
        q_nope_absorbed = ggml::permute(ctx, q_nope_absorbed, 0, 2, 1, 3);
        let qcur = ggml::concat(ctx, q_nope_absorbed, q_pe, 0);
        kv_cmpr = ggml::reshape_3d(ctx, kv_cmpr, kv_lora_rank, 1, n_tokens);
        let kcur = ggml::concat(ctx, kv_cmpr, k_pe, 0);
        cur = build_attn(b, m, c, il, ly.wo, ggml::NONE, qcur, kcur, kv_cmpr, kq_scale, ggml::NONE, ly.wv_b);
        if il == n_layer - 1 {
            // the outputs' rows of everything the hyper-connection carries
            let ids = b.inp.out_ids;
            let n_outputs = ggml::ne(ids, 0);
            cur = ggml::get_rows(ctx, cur, ids);
            residual = ggml::reshape_3d(ctx, ggml::get_rows(ctx, ggml::reshape_2d(ctx, residual, n_embd * hc, n_tokens), ids), n_embd, hc, n_outputs);
            post = ggml::get_rows(ctx, post, ids);
            comb = ggml::reshape_3d(ctx, ggml::get_rows(ctx, ggml::reshape_2d(ctx, comb, hc * hc, n_tokens), ids), hc, hc, n_outputs);
        }
        inpL = dsv4_hc_post(b, cur, residual, post, comb);
        residual = inpL;
        cur = dsv4_hc_pre(b, m, inpL, ly.hc_ffn_fn, ly.hc_ffn_scale, ly.hc_ffn_base, post, comb);
        ggml::build_forward_expand(b.gf, residual);
        ggml::build_forward_expand(b.gf, post);
        ggml::build_forward_expand(b.gf, comb);
        cur = build_norm_rms(b, m, cur, ly.ffn_norm, il);
        if il < hp.n_layer_dense_lead {
            cur = build_ffn_swiglu(b, ly, cur);
        } else {
            let moe_out = build_moe_ffn(b, m, ly, cur, Ffn.Silu, hp.expert_weights_norm, hp.expert_weights_scale, hp.expert_gating_func,
                                        ggml::NONE, ggml::NONE, -1, -1, il);
            cur = ggml::add(ctx, moe_out, build_ffn_swiglu(b, model::Layer { ffn_up: ly.ffn_up_shexp, ffn_gate: ly.ffn_gate_shexp,
                                                                             ffn_down: ly.ffn_down_shexp, .. }, cur));
        }
        inpL = l_out(b, dsv4_hc_post(b, cur, residual, post, comb), il);
    }
    // the streams' mean (xing4_0_hc_mean)
    let x = inpL;
    var acc = ggml::view_2d(ctx, x, ggml::ne(x, 0), ggml::ne(x, 2), ggml::nb(x, 2), 0);
    for s in 1..hc { acc = ggml::add(ctx, acc, ggml::view_2d(ctx, x, ggml::ne(x, 0), ggml::ne(x, 2), ggml::nb(x, 2), s * ggml::nb(x, 1))); }
    var cur = ggml::scale(ctx, acc, 1.0 / hc);
    cur = build_norm_rms(b, m, cur, m.output_norm, -1);
    return lm_head(b, m, cur);
}

// hy_v4's sum of the streams of x, [n_embd, hc, nt], weighed by w, [hc, nt].
fn hy_v4_hc_reduce(ctx: ggml::Ctx, x: ggml::Tensor, w: ggml::Tensor, hc: i64, n_embd: i64, nt: i64, out_type: i32) -> ggml::Tensor {
    let x_f32 = ggml::cast(ctx, x, ggml::TYPE_F32);
    var result = ggml::NONE;
    for ih in hc {
        let xh = ggml::view_2d(ctx, x_f32, n_embd, nt, ggml::nb(x_f32, 2), ih * ggml::nb(x_f32, 1));
        let wh = ggml::view_2d(ctx, w, 1, nt, ggml::nb(w, 1), ih * ggml::nb(w, 0));
        let cur = ggml::mul(ctx, xh, wh);
        result = if result.p != 0 { ggml::add(ctx, result, cur) } else { cur };
    }
    return ggml::cast(ctx, result, out_type);
}

// hy_v4's hyper-connection before a sublayer (build_hc_pre): the streams'
// mixes from their RMS norm, the input their weighted sum; post the weights
// of the sublayer's output into each stream.
fn hy_v4_hc_pre(b: Build&, m: model::Model&, x: ggml::Tensor, hc_fn: ggml::Tensor, hc_scale: ggml::Tensor, hc_base: ggml::Tensor,
                post: ggml::Tensor&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let hc = hp.hc_mult as i64;
    let n_embd = hp.n_embd as i64;
    let nt = ggml::ne(x, 2);
    let flat = ggml::reshape_2d(ctx, x, hc * n_embd, nt);
    let flat_norm = ggml::rms_norm(ctx, flat, hp.f_norm_rms_eps);
    let mixes = mm(b, hc_fn, flat_norm);                       // [2 hc, nt]
    let ts = ggml::tensor_type(hc_scale);
    let tb = ggml::tensor_type(hc_base);
    let tm = ggml::tensor_type(mixes);
    let scale_pre = ggml::view_1d(ctx, hc_scale, 1, 0);
    let scale_post = ggml::view_1d(ctx, hc_scale, 1, ggml::row_size(ts, 1));
    let base_pre = ggml::view_1d(ctx, hc_base, hc, 0);
    let base_post = ggml::view_1d(ctx, hc_base, hc, ggml::row_size(tb, hc));
    var pre = ggml::view_2d(ctx, mixes, hc, nt, ggml::nb(mixes, 1), 0);
    pre = ggml::mul(ctx, pre, scale_pre);
    pre = ggml::add(ctx, pre, base_pre);
    pre = ggml::sigmoid(ctx, pre);
    pre = ggml::scale_bias(ctx, pre, 1.0, hp.hc_eps);
    var p = ggml::view_2d(ctx, mixes, hc, nt, ggml::nb(mixes, 1), ggml::row_size(tm, hc));
    p = ggml::mul(ctx, p, scale_post);
    p = ggml::add(ctx, p, base_post);
    p = ggml::sigmoid(ctx, p);
    p = ggml::scale(ctx, p, hp.hc_magnitude);
    post = ggml::scale_bias(ctx, p, 1.0, hp.hc_eps);
    return hy_v4_hc_reduce(ctx, x, pre, hc, n_embd, nt, ggml::tensor_type(x));
}

// hy_v4's hyper-connection after a sublayer (build_hc_post): each stream its
// residual plus the output times its weight.
fn hy_v4_hc_post(b: Build&, m: model::Model&, x: ggml::Tensor, residual: ggml::Tensor, post: ggml::Tensor) -> ggml::Tensor {
    let ctx = b.ctx;
    let hc = m.hp.hc_mult as i64;
    let n_embd = m.hp.n_embd as i64;
    let nt = ggml::ne(x, 1);
    let x_f32 = ggml::cast(ctx, x, ggml::TYPE_F32);
    let post_f32 = ggml::cast(ctx, post, ggml::TYPE_F32);
    let res_f32 = ggml::cast(ctx, residual, ggml::TYPE_F32);
    var out = ggml::NONE;
    for i in hc {
        let res_i = ggml::view_2d(ctx, res_f32, n_embd, nt, ggml::nb(res_f32, 2), i * ggml::nb(res_f32, 1));
        let post_i = ggml::view_2d(ctx, post_f32, 1, nt, ggml::nb(post_f32, 1), i * ggml::nb(post_f32, 0));
        var cur = ggml::add(ctx, res_i, ggml::mul(ctx, x_f32, post_i));
        cur = ggml::reshape_3d(ctx, cur, n_embd, 1, nt);
        out = if out.p != 0 { ggml::concat(ctx, out, cur, 1) } else { cur };
    }
    return ggml::cast(ctx, out, ggml::tensor_type(residual));
}

// models/hy-v4.cpp: hyper-connections (hc streams) around MLA attention with
// a sink per head and a sigmoid output gate, DSA's indexer in some layers
// (no rotation of its keys, its rope on their last dimensions), the FFN or
// experts with clamped SwiGLUs; the streams mixed into the output.
fn build_hy_v4(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_tokens = b.n_tokens;
    let hc = hp.hc_mult as i64;
    let n_embd = hp.n_embd as i64;
    let n_embd_head_k = hp.n_embd_head_k_mla as i64;
    let n_embd_head_qk_rope = hp.n_rot as i64;
    let n_embd_head_qk_nope = n_embd_head_k - n_embd_head_qk_rope;
    let kv_lora_rank = hp.n_lora_kv as i64;
    let kq_scale = 1.0 / sqrt(n_embd_head_k as f32);
    let is_dsa = hp.indexer_top_k > 0;

    let inp = inp_embd(b, m);
    var inpL = ggml::reshape_3d(ctx, inp, n_embd, 1, n_tokens);
    inpL = ggml::repeat_4d(ctx, inpL, n_embd, hc, n_tokens, 1);
    var last_top_k = ggml::NONE;
    for il in n_layer {
        let ly = m.layers[il];
        let n_head = hp.n_head[il] as i64;
        var residual = inpL;
        var post = ggml::NONE;
        var cur = hy_v4_hc_pre(b, m, inpL, ly.hc_attn_fn, ly.hc_attn_scale, ly.hc_attn_base, post);
        cur = build_norm_rms(b, m, cur, ly.attn_norm, il);
        // the attention
        let qr = build_norm_rms(b, m, mm(b, ly.wq_a, cur), ly.attn_q_a_norm, il);
        var top_k_mask = ggml::NONE;
        var n_kv_max: i64 = -1;
        if is_dsa {
            if hp.indexer_full[il] {
                let iq = ggml::reshape_3d(ctx, mm(b, ly.indexer_attn_q_b, qr), hp.indexer_head_size, hp.indexer_n_head, n_tokens);
                last_top_k = build_dsa_top_k(b, m, c, ly, cur, iq, il);
            }
            assert(last_top_k.p != 0);
            top_k_mask = build_top_k_mask(b, b.inp.mask, last_top_k);
            n_kv_max = ggml::ne(last_top_k, 0);
        }
        let q = mm(b, ly.wq_b, qr);
        let qt = ggml::tensor_type(q);
        var q_nope = ggml::view_3d(ctx, q, n_embd_head_qk_nope, n_head, n_tokens, ggml::row_size(qt, n_embd_head_k),
                                   ggml::row_size(qt, n_embd_head_k) * n_head, 0);
        var q_pe = ggml::view_3d(ctx, q, n_embd_head_qk_rope, n_head, n_tokens, ggml::row_size(qt, n_embd_head_k),
                                 ggml::row_size(qt, n_embd_head_k) * n_head, ggml::row_size(qt, n_embd_head_qk_nope));
        let kv_cmpr_pe = mm(b, ly.wkv_a_mqa, cur);
        let kt = ggml::tensor_type(kv_cmpr_pe);
        var kv_cmpr = ggml::view_2d(ctx, kv_cmpr_pe, kv_lora_rank, n_tokens, ggml::row_size(kt, kv_lora_rank + n_embd_head_qk_rope), 0);
        var k_pe = ggml::view_3d(ctx, kv_cmpr_pe, n_embd_head_qk_rope, 1, n_tokens,
                                 ggml::row_size(kt, kv_lora_rank + n_embd_head_qk_rope),
                                 ggml::row_size(kt, kv_lora_rank + n_embd_head_qk_rope), ggml::row_size(kt, kv_lora_rank));
        q_pe = rope(b, m, q_pe, b.cp.freq_base, b.cp.freq_scale);
        k_pe = rope(b, m, k_pe, b.cp.freq_base, b.cp.freq_scale);
        kv_cmpr = build_norm_rms(b, m, kv_cmpr, ly.attn_kv_a_norm, il);
        q_nope = ggml::permute(ctx, q_nope, 0, 2, 1, 3);
        var q_nope_absorbed = mm(b, ly.wk_b, q_nope);
        q_nope_absorbed = ggml::permute(ctx, q_nope_absorbed, 0, 2, 1, 3);
        let qcur = ggml::concat(ctx, q_nope_absorbed, q_pe, 0);
        kv_cmpr = ggml::reshape_3d(ctx, kv_cmpr, kv_lora_rank, 1, n_tokens);
        let kcur = ggml::concat(ctx, kv_cmpr, k_pe, 0);
        var attn = build_kqv(b, m, c, il, qcur, kcur, kv_cmpr, kq_scale, ggml::NONE, ly.attn_sinks, ly.wv_b, top_k_mask, n_kv_max);
        let gate = ggml::sigmoid(ctx, mm(b, ly.attn_gate, cur));
        attn = ggml::mul(ctx, attn, gate);
        cur = mm(b, ly.wo, attn);
        inpL = hy_v4_hc_post(b, m, cur, residual, post);
        // the FFN
        residual = inpL;
        var post_ffn = ggml::NONE;
        cur = hy_v4_hc_pre(b, m, inpL, ly.hc_ffn_fn, ly.hc_ffn_scale, ly.hc_ffn_base, post_ffn);
        cur = build_norm_rms(b, m, cur, ly.ffn_norm, il);
        if il < hp.n_layer_dense_lead {
            cur = build_ffn_swiglu(b, ly, cur);
        } else {
            let moe_out = build_moe_ffn(b, m, ly, cur, Ffn.Silu, hp.expert_weights_norm, hp.expert_weights_scale, hp.expert_gating_func,
                                        ggml::NONE, ggml::NONE, -1, -1, il);
            cur = ggml::add(ctx, moe_out, build_ffn_swiglu(b, model::Layer { ffn_up: ly.ffn_up_shexp, ffn_gate: ly.ffn_gate_shexp,
                                                                             ffn_down: ly.ffn_down_shexp, .. }, cur));
        }
        inpL = cvec_apply(b, hy_v4_hc_post(b, m, cur, residual, post_ffn), il);
    }
    // the outputs' rows, then the streams mixed (build_hc_head)
    var flat = ggml::reshape_2d(ctx, inpL, n_embd * hc, n_tokens);
    flat = ggml::get_rows(ctx, flat, b.inp.out_ids);
    let n_outputs = ggml::ne(flat, 1);
    inpL = ggml::reshape_3d(ctx, flat, n_embd, hc, n_outputs);
    let flat2 = ggml::reshape_2d(ctx, inpL, hc * n_embd, n_outputs);
    let flat_norm = ggml::rms_norm(ctx, flat2, hp.f_norm_rms_eps);
    let mixes = mm(b, m.hc_head_fn, flat_norm);                // [hc, nt]
    var pre = ggml::mul(ctx, mixes, m.hc_head_scale);
    pre = ggml::add(ctx, pre, m.hc_head_base);
    pre = ggml::sigmoid(ctx, pre);
    pre = ggml::scale_bias(ctx, pre, 1.0, hp.hc_eps);
    var cur = hy_v4_hc_reduce(ctx, inpL, pre, hc, n_embd, n_outputs, ggml::tensor_type(inpL));
    cur = build_norm_rms(b, m, cur, m.output_norm, -1);
    return lm_head(b, m, cur);
}

// models/dots3note.cpp: MLA attention, the sliding-window layers with sizes
// of their own and their window, the full ones keeping the indexer's top k;
// K's roped part RMS-normed, a sigmoid gate per head before the output
// projection; experts with a selection bias and a shared expert.
fn build_dots3note(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_tokens = b.n_tokens;
    let n_embd_head_qk_rope = hp.n_rot as i64;

    var inpL = inp_embd(b, m);
    for il in n_layer {
        let ly = m.layers[il];
        var inpSA = inpL;
        let swa = hp.is_swa[il];
        let n_head = hp.n_head[il] as i64;
        let kv_lora_rank: i64 = if swa { hp.n_lora_kv_swa } else { hp.n_lora_kv };
        let n_embd_head_k_mla: i64 = if swa { hp.n_embd_head_k_mla_swa } else { hp.n_embd_head_k_mla };
        let n_embd_head_v_mla: i64 = if swa { hp.n_embd_head_v_mla_swa } else { hp.n_embd_head_v_mla };
        let n_embd_head_qk_nope = n_embd_head_k_mla - n_embd_head_qk_rope;
        let kq_scale = 1.0 / sqrt(n_embd_head_k_mla as f32);
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);
        let attn_inp = cur;
        let qr = build_norm_rms(b, m, mm(b, ly.wq_a, cur), ly.attn_q_a_norm, il);
        var top_k_mask = ggml::NONE;
        var n_kv_max: i64 = -1;
        if !swa {
            let iq = ggml::reshape_3d(ctx, mm(b, ly.indexer_attn_q_b, qr), hp.indexer_head_size, hp.indexer_n_head, n_tokens);
            let top_k = build_dsa_top_k(b, m, c, ly, cur, iq, il);
            top_k_mask = build_top_k_mask(b, b.inp.mask, top_k);
            n_kv_max = ggml::ne(top_k, 0);
        }
        let q = mm(b, ly.wq_b, qr);
        let qt = ggml::tensor_type(q);
        var q_nope = ggml::view_3d(ctx, q, n_embd_head_qk_nope, n_head, n_tokens, ggml::row_size(qt, n_embd_head_k_mla),
                                   ggml::row_size(qt, n_embd_head_k_mla) * n_head, 0);
        var q_pe = ggml::view_3d(ctx, q, n_embd_head_qk_rope, n_head, n_tokens, ggml::row_size(qt, n_embd_head_k_mla),
                                 ggml::row_size(qt, n_embd_head_k_mla) * n_head, ggml::row_size(qt, n_embd_head_qk_nope));
        let kv_cmpr_pe = mm(b, ly.wkv_a_mqa, cur);
        let kt = ggml::tensor_type(kv_cmpr_pe);
        var kv_cmpr = ggml::view_2d(ctx, kv_cmpr_pe, kv_lora_rank, n_tokens, ggml::row_size(kt, kv_lora_rank + n_embd_head_qk_rope), 0);
        var k_pe = ggml::view_3d(ctx, kv_cmpr_pe, n_embd_head_qk_rope, 1, n_tokens,
                                 ggml::row_size(kt, kv_lora_rank + n_embd_head_qk_rope),
                                 ggml::row_size(kt, kv_lora_rank + n_embd_head_qk_rope), ggml::row_size(kt, kv_lora_rank));
        k_pe = build_norm_rms(b, m, k_pe, ly.attn_k_norm, il);
        let rp = rope_params(m, c, il);
        q_pe = rope_rp(b, m, q_pe, rp);
        k_pe = rope_rp(b, m, k_pe, rp);
        kv_cmpr = build_norm_rms(b, m, kv_cmpr, ly.attn_kv_a_norm, il);
        q_nope = ggml::permute(ctx, q_nope, 0, 2, 1, 3);
        var q_nope_absorbed = mm(b, ly.wk_b, q_nope);
        q_nope_absorbed = ggml::permute(ctx, q_nope_absorbed, 0, 2, 1, 3);
        let qcur = ggml::concat(ctx, q_nope_absorbed, q_pe, 0);
        kv_cmpr = ggml::reshape_3d(ctx, kv_cmpr, kv_lora_rank, 1, n_tokens);
        let kcur = ggml::concat(ctx, kv_cmpr, k_pe, 0);
        cur = build_kqv(b, m, c, il, qcur, kcur, kv_cmpr, kq_scale, ggml::NONE, ggml::NONE, ly.wv_b, top_k_mask, n_kv_max);
        let gate = ggml::sigmoid(ctx, mm(b, ly.attn_gate, attn_inp));
        var attn_3d = ggml::reshape_3d(ctx, cur, n_embd_head_v_mla, n_head, n_tokens);
        attn_3d = ggml::mul(ctx, attn_3d, ggml::reshape_3d(ctx, gate, 1, n_head, n_tokens));
        cur = mm(b, ly.wo, ggml::reshape_2d(ctx, attn_3d, n_embd_head_v_mla * n_head, n_tokens));
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpSA = ggml::get_rows(ctx, inpSA, b.inp.out_ids);
        }
        let ffn_inp = ggml::add(ctx, cur, inpSA);
        cur = build_norm_rms(b, m, ffn_inp, ly.ffn_norm, il);
        if il < hp.n_layer_dense_lead {
            cur = build_ffn_swiglu(b, ly, cur);
        } else {
            let moe_out = build_moe_ffn(b, m, ly, cur, Ffn.Silu, hp.expert_weights_norm, hp.expert_weights_scale, hp.expert_gating_func,
                                        ggml::NONE, ggml::NONE, -1, -1, il);
            cur = ggml::add(ctx, moe_out, build_ffn_swiglu(b, model::Layer { ffn_up: ly.ffn_up_shexp, ffn_gate: ly.ffn_gate_shexp,
                                                                             ffn_down: ly.ffn_down_shexp, .. }, cur));
        }
        inpL = l_out(b, ggml::add(ctx, cur, ffn_inp), il);
    }
    let cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    return lm_head(b, m, cur);
}

// models/mistral-large4.cpp: MLA attention (Q without low rank, rope on a
// pattern of layers, zeros where a layer does not rope, some layers reading
// another's cache), the queries and the indexer's scaled by scalable
// softmaxes of the position; DSA's indexer in some layers, the others
// reusing the last top k; the final logits softcapped.
fn build_mistral_large4(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_tokens = b.n_tokens;
    let n_embd_head_k = hp.n_embd_head_k_mla as i64;
    let kv_lora_rank = hp.n_lora_kv as i64;
    let n_rot = hp.n_rot as i64;
    let kq_scale = 1.0 / sqrt(n_embd_head_k as f32);
    let ssmax_pos = ggml::scale_bias(ctx, b.inp.attn_scale, 1.0, -1.0);

    var inpL = inp_embd(b, m);
    var prev_top_k = ggml::NONE;
    for il in n_layer {
        let ly = m.layers[il];
        let n_head = hp.n_head[il] as i64;
        let use_rope = hp.rope_pattern[il];
        let n_rot_l = if use_rope { n_rot } else { 0 };
        let n_embd_head_qk_nope = n_embd_head_k - n_rot_l;
        var inpSA = inpL;
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);
        if hp.indexer_full[il] {
            var iq = build_norm_ln(b, m, cur, ly.indexer_q_norm, ly.indexer_q_norm_b, il);
            iq = mm(b, ly.indexer_attn_q_b, iq);
            iq = ggml::reshape_3d(ctx, iq, hp.indexer_head_size, hp.indexer_n_head, n_tokens);
            iq = ggml::mul(ctx, iq, ml4_ssmax(b, ssmax_pos, ly.indexer_ssmax_s, ly.indexer_ssmax_b, hp.indexer_n_head));
            prev_top_k = build_dsa_top_k(b, m, c, ly, cur, iq, il);
        }
        assert(prev_top_k.p != 0);
        let q = mm(b, ly.wq, cur);
        let qt = ggml::tensor_type(q);
        var q_nope = ggml::view_3d(ctx, q, n_embd_head_qk_nope, n_head, n_tokens, ggml::row_size(qt, n_embd_head_k),
                                   ggml::row_size(qt, n_embd_head_k) * n_head, 0);
        q_nope = ggml::permute(ctx, q_nope, 0, 2, 1, 3);
        var q_nope_absorbed = mm(b, ly.wk_b, q_nope);
        q_nope_absorbed = ggml::permute(ctx, q_nope_absorbed, 0, 2, 1, 3);
        let rp = rope_params(m, c, il);
        var qcur = ggml::NONE;
        if use_rope {
            var q_pe = ggml::view_3d(ctx, q, n_rot, n_head, n_tokens, ggml::row_size(qt, n_embd_head_k),
                                     ggml::row_size(qt, n_embd_head_k) * n_head, ggml::row_size(qt, n_embd_head_qk_nope));
            q_pe = rope_rp(b, m, q_pe, rp);
            qcur = ggml::concat(ctx, q_nope_absorbed, q_pe, 0);
        } else {
            qcur = ml4_pad_rope(b, q_nope_absorbed, n_rot);
        }
        qcur = ggml::mul(ctx, qcur, ml4_ssmax(b, ssmax_pos, ly.attn_ssmax_s, ly.attn_ssmax_b, n_head));
        var kcur = ggml::NONE;
        var vcur = ggml::NONE;
        if hp.kv_source[il] == il {
            let kv_cmpr_pe = mm(b, ly.wkv_a_mqa, cur);
            let kt = ggml::tensor_type(kv_cmpr_pe);
            var kv_cmpr = ggml::view_2d(ctx, kv_cmpr_pe, kv_lora_rank, n_tokens, ggml::row_size(kt, kv_lora_rank + n_rot_l), 0);
            kv_cmpr = build_norm_rms(b, m, kv_cmpr, ly.attn_kv_a_norm, il);
            kv_cmpr = ggml::reshape_3d(ctx, kv_cmpr, kv_lora_rank, 1, n_tokens);
            if use_rope {
                var k_pe = ggml::view_3d(ctx, kv_cmpr_pe, n_rot, 1, n_tokens, ggml::row_size(kt, kv_lora_rank + n_rot),
                                         ggml::row_size(kt, kv_lora_rank + n_rot), ggml::row_size(kt, kv_lora_rank));
                k_pe = rope_rp(b, m, k_pe, rp);
                kcur = ggml::concat(ctx, kv_cmpr, k_pe, 0);
            } else {
                kcur = ml4_pad_rope(b, kv_cmpr, n_rot);
            }
            vcur = kv_cmpr;
        }
        let top_k_mask = build_top_k_mask(b, b.inp.mask, prev_top_k);
        cur = build_attn(b, m, c, il, ly.wo, ggml::NONE, qcur, kcur, vcur, kq_scale, ggml::NONE, ly.wv_b, top_k_mask, ggml::ne(prev_top_k, 0));
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpSA = ggml::get_rows(ctx, inpSA, b.inp.out_ids);
        }
        let ffn_inp = ggml::add(ctx, cur, inpSA);
        cur = build_norm_rms(b, m, ffn_inp, ly.ffn_norm, il);
        if il < hp.n_layer_dense_lead {
            cur = build_ffn_swiglu(b, ly, cur);
        } else {
            let moe_out = build_moe_ffn(b, m, ly, cur, Ffn.Silu, hp.expert_weights_norm, hp.expert_weights_scale, hp.expert_gating_func,
                                        ggml::NONE, ggml::NONE, -1, -1, il);
            cur = ggml::add(ctx, moe_out, build_ffn_swiglu(b, model::Layer { ffn_up: ly.ffn_up_shexp, ffn_gate: ly.ffn_gate_shexp,
                                                                             ffn_down: ly.ffn_down_shexp, .. }, cur));
        }
        inpL = l_out(b, ggml::add(ctx, cur, ffn_inp), il);
    }
    var cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    cur = lm_head(b, m, cur);
    if hp.f_final_logit_softcapping != 0.0 {
        cur = ggml::scale(ctx, cur, 1.0 / hp.f_final_logit_softcapping);
        cur = ggml::tanh(ctx, cur);
        cur = ggml::scale(ctx, cur, hp.f_final_logit_softcapping);
    }
    return cur;
}

// mistral-large4's scalable softmax: each head's scale times log(pos + 1), plus its bias.
fn ml4_ssmax(b: Build&, ssmax_pos: ggml::Tensor, s: ggml::Tensor, bias: ggml::Tensor, n_head: i64) -> ggml::Tensor {
    let ctx = b.ctx;
    let pos = ggml::repeat_4d(ctx, ssmax_pos, 1, n_head, b.n_tokens, 1);
    let res = ggml::mul(ctx, pos, ggml::reshape_3d(ctx, s, 1, n_head, 1));
    return ggml::add(ctx, res, ggml::reshape_3d(ctx, bias, 1, n_head, 1));
}

// zeros in place of the roped dimensions of a layer that does not rope
fn ml4_pad_rope(b: Build&, x: ggml::Tensor, n_rot: i64) -> ggml::Tensor {
    var zeros = ggml::new_tensor_3d(b.ctx, ggml::tensor_type(x), n_rot, ggml::ne(x, 1), ggml::ne(x, 2));
    zeros = ggml::fill(b.ctx, zeros, 0.0);
    return ggml::concat(b.ctx, x, zeros, 0);
}

// The mask with only the top k cells kept (build_fused_top_k_mask).
fn build_top_k_mask(b: Build&, kq_mask: ggml::Tensor, top_k_in: ggml::Tensor) -> ggml::Tensor {
    let top_k = ggml::reshape_4d(b.ctx, top_k_in, ggml::ne(top_k_in, 0), ggml::ne(kq_mask, 1), ggml::ne(kq_mask, 2), ggml::ne(kq_mask, 3));
    return ggml::top_k_mask(b.ctx, kq_mask, top_k, ggml::NONE, ggml::NONE, ggml::NONE);
}

// models/llama4.cpp: chunked attention layers with rope (and, but the
// 128-expert model, Q/K normed) and full ones without, their queries scaled
// by the position's temperature; dense layers or experts with a shared one.
fn build_llama4(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_embd_head = hp.n_embd_head_v as i64;
    assert(n_embd_head == hp.n_embd_head_k && n_embd_head == hp.n_rot);
    let kq_scale: f32 = if hp.f_attention_scale == 0.0 { 1.0 / sqrt(n_embd_head as f32) } else { hp.f_attention_scale };

    var inpL = inp_embd(b, m);
    for il in n_layer {
        let ly = m.layers[il];
        var inpSA = inpL;
        let use_rope = has_rope(hp, il);
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);
        var q, k, v = build_qkv(b, m, ly, cur, il);
        if use_rope {
            let swa = hp.is_swa[il];
            let base = if swa { hp.rope_freq_base_train_swa } else { b.cp.freq_base };
            let scale = if swa { hp.rope_freq_scale_train_swa } else { b.cp.freq_scale };
            q = rope(b, m, q, base, scale, ly.rope_freqs);
            k = rope(b, m, k, base, scale, ly.rope_freqs);
        } else {
            guard b.inp.attn_scale.p != 0 else { abort("llama4: a layer without rope needs the attention temperature"); }
            q = ggml::mul(ctx, q, b.inp.attn_scale);
        }
        if use_rope && hp.use_kq_norm {
            q = ggml::rms_norm(ctx, q, hp.f_norm_rms_eps);
            k = ggml::rms_norm(ctx, k, hp.f_norm_rms_eps);
        }
        cur = build_attn(b, m, c, il, ly.wo, ly.bo, q, k, v, kq_scale);
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpSA = ggml::get_rows(ctx, inpSA, b.inp.out_ids);
        }
        let ffn_inp = ggml::add(ctx, cur, inpSA);
        if ly.ffn_gate_inp.p == 0 {
            cur = build_norm_rms(b, m, ffn_inp, ly.ffn_norm, il);
            cur = build_ffn_swiglu(b, ly, cur);
        } else {
            let normed = build_norm_rms(b, m, ffn_inp, ly.ffn_norm, il);
            let moe_out = build_moe_ffn(b, m, ly, normed, Ffn.Silu, false, hp.expert_weights_scale, model::Gating.Sigmoid,
                                        ggml::NONE, ggml::NONE, -1, -1, il);
            let shexp = build_ffn_swiglu(b, model::Layer { ffn_up: ly.ffn_up_shexp, ffn_gate: ly.ffn_gate_shexp,
                                                           ffn_down: ly.ffn_down_shexp, .. }, normed);
            cur = ggml::add(ctx, moe_out, shexp);
        }
        inpL = l_out(b, ggml::add(ctx, cur, ffn_inp), il);
    }
    let cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    return lm_head(b, m, cur);
}

// models/beam.cpp: the residual sums scaled by the depth (beam_residual_add)
fn beam_residual_add(b: Build&, h: ggml::Tensor, r: ggml::Tensor, i: i64) -> ggml::Tensor {
    let fi: f64 = i;
    let h_scale = (1.0 / sqrt(fi)) as f32;
    let r_scale = sqrt((fi - 1.0) / fi) as f32;
    return ggml::add(b.ctx, ggml::scale(b.ctx, h, h_scale), ggml::scale(b.ctx, r, r_scale));
}

// models/beam.cpp: sliding windows roped, the full layers' queries scaled by
// the position's temperature; a sigmoid gate with a bias per head; norms
// after both halves; residuals scaled by depth; dense or expert layers.
fn build_beam(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_embd_head = hp.n_embd_head_v as i64;
    let n_tokens = b.n_tokens;

    var inpL = inp_embd(b, m);
    for il in n_layer {
        let ly = m.layers[il];
        let n_head = hp.n_head[il];
        var inpSA = inpL;
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);
        let attn_inp = cur;
        var q, k, v = build_qkv(b, m, ly, cur, il);
        q = build_norm_rms(b, m, q, ly.attn_q_norm, il);
        k = build_norm_rms(b, m, k, ly.attn_k_norm, il);
        if hp.is_swa[il] {
            q = rope(b, m, q, hp.rope_freq_base_train_swa, hp.rope_freq_scale_train_swa);
            k = rope(b, m, k, hp.rope_freq_base_train_swa, hp.rope_freq_scale_train_swa);
        } else {
            q = ggml::mul(ctx, q, b.inp.attn_scale);
        }
        cur = build_kqv(b, m, c, il, q, k, v, 1.0 / sqrt(n_embd_head as f32));
        var gate = mm(b, ly.attn_gate, attn_inp);
        gate = ggml::reshape_3d(ctx, gate, n_embd_head, n_head, n_tokens);
        gate = ggml::add(ctx, gate, ggml::reshape_3d(ctx, ly.attn_gate_b, 1, n_head, 1));
        gate = ggml::sigmoid(ctx, gate);
        gate = ggml::reshape_2d(ctx, gate, n_embd_head * n_head, n_tokens);
        cur = ggml::mul(ctx, cur, gate);
        cur = mm(b, ly.wo, cur);
        cur = build_norm_rms(b, m, cur, ly.attn_post_norm, il);
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpSA = ggml::get_rows(ctx, inpSA, b.inp.out_ids);
        }
        let i_attn = 2 * (il + 1);
        let ffn_inp = beam_residual_add(b, cur, inpSA, i_attn);
        cur = build_norm_rms(b, m, ffn_inp, ly.ffn_norm, il);
        if il < hp.n_layer_dense_lead {
            cur = build_ffn_swiglu(b, ly, cur);
        } else {
            cur = build_moe_ffn(b, m, ly, cur, Ffn.Silu, hp.expert_weights_norm, hp.expert_weights_scale, hp.expert_gating_func,
                                ggml::NONE, ggml::NONE, -1, -1, il);
        }
        cur = build_norm_rms(b, m, cur, ly.ffn_post_norm, il);
        inpL = l_out(b, beam_residual_add(b, cur, ffn_inp, i_attn + 1), il);
    }
    var cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    cur = lm_head(b, m, cur);
    if hp.f_final_logit_softcapping != 0.0 {
        cur = ggml::scale(ctx, cur, 1.0 / hp.f_final_logit_softcapping);
        cur = ggml::tanh(ctx, cur);
        cur = ggml::scale(ctx, cur, hp.f_final_logit_softcapping);
    }
    return cur;
}

// models/muse-spark.cpp: the embeddings normed, muse-glimmer's gated
// attention with its output normed per head, weighted residuals, experts in
// a latent space, logits scaled and softcapped.
fn build_muse_spark(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_embd_head = hp.n_embd_head_v as i64;
    let n_tokens = b.n_tokens;

    var inpL = inp_embd(b, m);
    inpL = build_norm_rms(b, m, inpL, ggml::NONE, -1);
    for il in n_layer {
        let ly = m.layers[il];
        var inpSA = inpL;
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);
        var attn_inp = cur;
        var q, k, v = build_qkv(b, m, ly, cur, il);
        q = build_norm_rms(b, m, q, ly.attn_q_norm, il);
        k = build_norm_rms(b, m, k, ly.attn_k_norm, il);
        if has_rope(hp, il) {
            q = rope(b, m, q, hp.rope_freq_base_train_swa, hp.rope_freq_scale_train_swa);
            k = rope(b, m, k, hp.rope_freq_base_train_swa, hp.rope_freq_scale_train_swa);
        }
        cur = build_kqv(b, m, c, il, q, k, v, 1.0 / sqrt(n_embd_head as f32));
        // the last layer's output rows before the gate and wo (3bf411934)
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            attn_inp = ggml::get_rows(ctx, attn_inp, b.inp.out_ids);
            inpSA = ggml::get_rows(ctx, inpSA, b.inp.out_ids);
        }
        let n_tok_out = ggml::ne(cur, 1);
        cur = ggml::reshape_3d(ctx, cur, n_embd_head, hp.n_head[il], n_tok_out);
        cur = ggml::rms_norm(ctx, cur, hp.f_norm_rms_eps);
        cur = ggml::reshape_2d(ctx, cur, n_embd_head * hp.n_head[il], n_tok_out);
        var gate = mm(b, ly.attn_gate, attn_inp);
        gate = ggml::sigmoid(ctx, gate);
        cur = ggml::mul(ctx, cur, gate);
        cur = mm(b, ly.wo, cur);
        cur = ggml::rms_norm(ctx, cur, hp.f_post_norm_eps);
        let ffn_inp = ggml::add(ctx, ggml::mul(ctx, inpSA, ly.attn_resid_alpha), ggml::mul(ctx, cur, ly.attn_resid_beta));
        cur = build_norm_rms(b, m, ffn_inp, ly.ffn_norm, il);
        var moe_inp = mm(b, ly.ffn_latent_down, cur);
        moe_inp = build_norm_rms(b, m, moe_inp, ly.ffn_pre_exp_norm, il);
        let router_logits = mm(b, ly.ffn_gate_inp, cur);
        let moe_out = build_moe_ffn(b, m, ly, moe_inp, Ffn.Silu, hp.expert_weights_norm, hp.expert_weights_scale, hp.expert_gating_func,
                                    router_logits, ggml::NONE, -1, -1, il, ly.ffn_post_exp_norm, hp.f_post_norm_eps);
        cur = mm(b, ly.ffn_latent_up, moe_out);
        cur = ggml::mul(ctx, cur, ly.ffn_post_norm);
        cur = ggml::rms_norm(ctx, cur, hp.f_post_norm_eps);
        cur = ggml::add(ctx, ggml::mul(ctx, ffn_inp, ly.ffn_resid_alpha), ggml::mul(ctx, cur, ly.ffn_resid_beta));
        inpL = l_out(b, cur, il);
    }
    var cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    cur = ggml::scale(ctx, lm_head(b, m, cur), hp.f_logit_scale);
    if hp.f_final_logit_softcapping != 0.0 {
        cur = ggml::scale(ctx, cur, 1.0 / hp.f_final_logit_softcapping);
        cur = ggml::tanh(ctx, cur);
        cur = ggml::scale(ctx, cur, hp.f_final_logit_softcapping);
    }
    return cur;
}

// models/muse-glimmer.cpp: the embeddings normed, sliding windows (roped)
// and full layers, a sigmoid gate before the output projection, norms after
// the attention and the feed-forward, logits scaled and softcapped.
fn build_muse_glimmer(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_embd_head = hp.n_embd_head_v as i64;
    let post_norm_eps: f32 = 1e-8;

    var inpL = inp_embd(b, m);
    inpL = build_norm_rms(b, m, inpL, ggml::NONE, -1);
    for il in n_layer {
        let ly = m.layers[il];
        var inpSA = inpL;
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);
        var attn_inp = cur;
        var q, k, v = build_qkv(b, m, ly, cur, il);
        q = build_norm_rms(b, m, q, ly.attn_q_norm, il);
        k = build_norm_rms(b, m, k, ly.attn_k_norm, il);
        if has_rope(hp, il) {
            q = rope(b, m, q, hp.rope_freq_base_train_swa, hp.rope_freq_scale_train_swa);
            k = rope(b, m, k, hp.rope_freq_base_train_swa, hp.rope_freq_scale_train_swa);
        }
        cur = build_kqv(b, m, c, il, q, k, v, 1.0 / sqrt(n_embd_head as f32));
        // the last layer's output rows before the gate and wo (3bf411934)
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            attn_inp = ggml::get_rows(ctx, attn_inp, b.inp.out_ids);
            inpSA = ggml::get_rows(ctx, inpSA, b.inp.out_ids);
        }
        var gate = mm(b, ly.attn_gate, attn_inp);
        gate = ggml::sigmoid(ctx, gate);
        cur = ggml::mul(ctx, cur, gate);
        cur = mm(b, ly.wo, cur);
        cur = ggml::rms_norm(ctx, cur, post_norm_eps);
        cur = ggml::mul(ctx, cur, ly.attn_post_norm);
        let ffn_inp = ggml::add(ctx, cur, inpSA);
        cur = build_norm_rms(b, m, ffn_inp, ly.ffn_norm, il);
        cur = build_ffn_swiglu(b, ly, cur);
        cur = ggml::rms_norm(ctx, cur, post_norm_eps);
        cur = ggml::mul(ctx, cur, ly.ffn_post_norm);
        inpL = l_out(b, ggml::add(ctx, cur, ffn_inp), il);
    }
    var cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    cur = ggml::scale(ctx, lm_head(b, m, cur), hp.f_logit_scale);
    if hp.f_final_logit_softcapping != 0.0 {
        cur = ggml::scale(ctx, cur, 1.0 / hp.f_final_logit_softcapping);
        cur = ggml::tanh(ctx, cur);
        cur = ggml::scale(ctx, cur, hp.f_final_logit_softcapping);
    }
    return cur;
}

// models/flint.cpp: sliding windows, the layers its pattern says roped
// (with the global base), a sink per head, experts and a shared expert
// after the leading dense layers.
fn build_flint(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_embd_head = hp.n_embd_head_v as i64;

    var inpL = inp_embd(b, m);
    for il in n_layer {
        let ly = m.layers[il];
        var inpSA = inpL;
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);
        var q, k, v = build_qkv(b, m, ly, cur, il);
        q = build_norm_rms(b, m, q, ly.attn_q_norm, il);
        k = build_norm_rms(b, m, k, ly.attn_k_norm, il);
        if has_rope(hp, il) {
            let factors = rope_factors(m, c, ly);
            q = rope(b, m, q, b.cp.freq_base, b.cp.freq_scale, factors);
            k = rope(b, m, k, b.cp.freq_base, b.cp.freq_scale, factors);
        }
        cur = build_attn(b, m, c, il, ly.wo, ly.bo, q, k, v, 1.0 / sqrt(n_embd_head as f32), ly.attn_sinks);
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpSA = ggml::get_rows(ctx, inpSA, b.inp.out_ids);
        }
        let ffn_inp = ggml::add(ctx, cur, inpSA);
        cur = build_norm_rms(b, m, ffn_inp, ly.ffn_norm, il);
        if ly.ffn_gate_inp.p == 0 {
            cur = build_ffn_swiglu(b, ly, cur);
        } else {
            let moe_out = build_moe_ffn(b, m, ly, cur, Ffn.Silu, hp.expert_weights_norm, hp.expert_weights_scale, hp.expert_gating_func);
            cur = ggml::add(ctx, moe_out, build_ffn_swiglu(b, model::Layer { ffn_up: ly.ffn_up_shexp, ffn_gate: ly.ffn_gate_shexp,
                                                                             ffn_down: ly.ffn_down_shexp, .. }, cur));
        }
        inpL = l_out(b, ggml::add(ctx, cur, ffn_inp), il);
    }
    let cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    return lm_head(b, m, cur);
}

// Kimi delta attention (KDA): Q, K or V (qkv 0, 1, 2) projected without bias
// or scale (unless already, proj_w NONE) and convolved over the layer's last
// d_conv - 1 inputs, which its slice of the recurrent state keeps
// (bailingmoe3's build_causal_conv1d, kimi-linear's causal_conv1d).
fn kda_causal_conv1d(b: Build&, conv_states_all: ggml::Tensor, conv_state_all: ggml::Tensor, qkv: i64, x: ggml::Tensor,
                     proj_w: ggml::Tensor, conv_w: ggml::Tensor, d_conv: i64, head_dim: i64, n_head: i64) -> ggml::Tensor {
    let ctx = b.ctx;
    let n_tokens = b.n_tokens;
    let n_seqs = b.n_seqs;
    let n_seq_tokens = n_tokens / n_seqs;
    let d_inner = head_dim * n_head;
    let conv_state_size = (d_conv - 1) * d_inner;
    let total_state_size = 3 * conv_state_size;
    var x_proj = if proj_w.p != 0 { mm(b, proj_w, x) } else { x };
    x_proj = ggml::reshape_3d(ctx, x_proj, d_inner, n_seq_tokens, n_seqs);
    let es = ggml::element_size(conv_state_all);
    let conv_state = ggml::view_3d(ctx, conv_state_all, d_conv - 1, d_inner, n_seqs, (d_conv - 1) * es, total_state_size * es,
                                   qkv * conv_state_size * es);
    let conv_x = ggml::concat(ctx, conv_state, ggml::transpose(ctx, x_proj), 0);
    // build_conv_state_store: the last d_conv - 1 columns into the states' slices
    conv_state_store(b, conv_states_all, conv_x, d_conv - 1, ggml::row_size(ggml::tensor_type(conv_states_all), qkv * conv_state_size));
    let conv_weight = ggml::reshape_2d(ctx, conv_w, d_conv, d_inner);
    var out = ggml::ssm_conv(ctx, conv_x, conv_weight);
    out = ggml::silu(ctx, ggml::reshape_2d(ctx, out, d_inner, n_tokens));
    return ggml::reshape_4d(ctx, out, head_dim, n_head, n_seq_tokens, n_seqs);
}

// The layer's state read, the gated delta net over q, k, v, its new state
// into the cache (build_recurrent_attn); the output, contiguous.
fn kda_recurrent(b: Build&, m: model::Model&, c: Context&, il: i64, q: ggml::Tensor, k: ggml::Tensor, v: ggml::Tensor,
                 gate: ggml::Tensor, beta: ggml::Tensor) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_tokens = b.n_tokens;
    let n_head = hp.n_head[0] as i64;
    let head_dim = hp.n_embd_head_kda as i64;
    let n_seqs = b.n_seqs;
    let n_seq_tokens = n_tokens / n_seqs;
    let states_all = c.s[il];
    var state = build_rs(b, states_all, model::n_embd_s(hp));
    state = ggml::reshape_4d(ctx, state, head_dim, head_dim, n_head, n_seqs);
    let result = ggml::gated_delta_net(ctx, q, k, v, gate, beta, state, 1);
    let rt = ggml::tensor_type(result);
    let output = ggml::view_4d(ctx, result, head_dim, n_head, n_seq_tokens, n_seqs,
                               ggml::row_size(rt, head_dim), ggml::row_size(rt, head_dim * n_head),
                               ggml::row_size(rt, head_dim * n_head * n_seq_tokens), 0);
    let new_state = ggml::view_4d(ctx, result, head_dim, head_dim, n_head, n_seqs,
                                  ggml::row_size(rt, head_dim), ggml::row_size(rt, head_dim * head_dim),
                                  ggml::row_size(rt, head_dim * head_dim * n_head),
                                  ggml::row_size(rt, head_dim * n_head * n_tokens));
    ggml::build_forward_expand(b.gf, ggml::cpy(ctx, new_state,
                                               ggml::view_2d(ctx, states_all, model::n_embd_s(hp), n_seqs, ggml::nb(states_all, 1),
                                                             b.rs_head * ggml::nb(states_all, 1))));
    return output;
}

// A kimi delta attention layer: Q, K, V convolved, a gate per element
// (bailingmoe3's bounded below, kimi-linear's a softplus of two
// projections), the gated delta net, its output normed and gated.
fn build_kda(b: Build&, m: model::Model&, c: Context&, ly: model::Layer, cur: ggml::Tensor, il: i64) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_tokens = b.n_tokens;
    let n_head = hp.n_head[0] as i64;
    let head_dim = hp.n_embd_head_kda as i64;
    let d_inner = n_head * head_dim;
    let d_conv = hp.ssm_d_conv as i64;
    let conv_states_all = c.r[il];
    let conv_state_all = build_rs(b, conv_states_all, ggml::ne(conv_states_all, 0));
    var q_in = cur;
    var k_in = cur;
    var v_in = cur;
    var q_w = ly.wq;
    var k_w = ly.wk;
    var v_w = ly.wv;
    if ly.wqkv.p != 0 {
        // kimi-linear: Q, K and V from one product
        let qkv = mm(b, ly.wqkv, cur);
        let es = ggml::element_size(qkv);
        q_in = ggml::cont(ctx, ggml::view_2d(ctx, qkv, d_inner, n_tokens, ggml::nb(qkv, 1), 0));
        k_in = ggml::cont(ctx, ggml::view_2d(ctx, qkv, d_inner, n_tokens, ggml::nb(qkv, 1), d_inner * es));
        v_in = ggml::cont(ctx, ggml::view_2d(ctx, qkv, d_inner, n_tokens, ggml::nb(qkv, 1), 2 * d_inner * es));
        q_w = ggml::NONE;
        k_w = ggml::NONE;
        v_w = ggml::NONE;
    }
    let q0 = kda_causal_conv1d(b, conv_states_all, conv_state_all, 0, q_in, q_w, ly.ssm_q_conv, d_conv, head_dim, n_head);
    let k0 = kda_causal_conv1d(b, conv_states_all, conv_state_all, 1, k_in, k_w, ly.ssm_k_conv, d_conv, head_dim, n_head);
    let v = kda_causal_conv1d(b, conv_states_all, conv_state_all, 2, v_in, v_w, ly.ssm_v_conv, d_conv, head_dim, n_head);
    var gate = ggml::NONE;
    let a = ggml::reshape_3d(ctx, ly.ssm_a, 1, n_head, 1);
    if ly.ssm_f_b.p != 0 && (hp.arch == model::Arch.KimiK3 || hp.arch == model::Arch.KimiK31 || hp.arch == model::Arch.Glm5Next) &&
       hp.kda_gate_lower_bound > -1.0 / 0.0 {
        // kimi-k3 with a bound: sigmoid(-(f_b(f_a(x)) + dt_b) * A) times the bound
        gate = mm(b, ly.ssm_f_b, mm(b, ly.ssm_f_a, cur));
        gate = ggml::add(ctx, gate, ly.ssm_dt);
        gate = ggml::reshape_3d(ctx, gate, head_dim, n_head, n_tokens);
        gate = ggml::mul(ctx, gate, a);
        gate = ggml::sigmoid(ctx, ggml::scale(ctx, gate, -1.0));
        gate = ggml::scale(ctx, gate, hp.kda_gate_lower_bound);
    } else if ly.ssm_f_b.p != 0 {
        // kimi-linear: softplus(f_b(f_a(x)) + dt_b) * A
        gate = mm(b, ly.ssm_f_b, mm(b, ly.ssm_f_a, cur));
        gate = ggml::softplus(ctx, ggml::add(ctx, gate, ly.ssm_dt));
        gate = ggml::reshape_3d(ctx, gate, head_dim, n_head, n_tokens);
        gate = ggml::mul(ctx, gate, a);
    } else {
        // bailingmoe3: sigmoid((f_a(x) + dt_b) * A) times the lower bound
        gate = mm(b, ly.ssm_f_a, cur);
        gate = ggml::add(ctx, gate, ly.ssm_dt);
        gate = ggml::reshape_3d(ctx, gate, head_dim, n_head, n_tokens);
        gate = ggml::scale(ctx, ggml::sigmoid(ctx, ggml::mul(ctx, gate, a)), hp.kda_gate_lower_bound);
    }
    gate = ggml::reshape_4d(ctx, gate, head_dim, n_head, n_tokens / b.n_seqs, b.n_seqs);
    var beta = mm(b, ly.ssm_beta, cur);
    beta = ggml::sigmoid(ctx, ggml::reshape_4d(ctx, beta, 1, n_head, n_tokens / b.n_seqs, b.n_seqs));
    // build_gdn_l2_norm
    let n_k: f32 = head_dim;
    let eps: f32 = if hp.arch == model::Arch.Glm5Next { 1e-6 } else { hp.f_norm_rms_eps };
    let q = ggml::scale(ctx, ggml::rms_norm(ctx, q0, eps / n_k), 1.0 / sqrt(n_k));
    let k = ggml::scale(ctx, ggml::rms_norm(ctx, k0, eps / n_k), 1.0 / sqrt(n_k));
    // bailingmoe3 reshapes the delta net's output and the gated one where
    // the others copy them (cont): the same values, fewer compute buffers
    let bm3 = hp.arch == model::Arch.Bailingmoe3;
    var out = kda_recurrent(b, m, c, il, q, k, v, gate, beta);
    if !bm3 { out = ggml::cont(ctx, out); }
    var out_gate = mm(b, ly.ssm_g_a, cur);
    if ly.ssm_g_b.p != 0 { out_gate = mm(b, ly.ssm_g_b, out_gate); }    // kimi-linear
    out_gate = ggml::reshape_3d(ctx, out_gate, head_dim, n_head, n_tokens);
    out = ggml::reshape_3d(ctx, out, head_dim, n_head, n_tokens);
    out = build_norm_rms(b, m, out, ly.ssm_norm, il);
    out = ggml::mul(ctx, out, ggml::sigmoid(ctx, out_gate));
    return mm(b, ly.wo, if bm3 { ggml::reshape_2d(ctx, out, d_inner, n_tokens) } else { ggml::cont_2d(ctx, out, d_inner, n_tokens) });
}

// bailingmoe3's MLA attention layer (deepseek2's, without YaRN's mscale), a
// sigmoid gate per head on its output; its products without scales.
fn build_bm3_mla(b: Build&, m: model::Model&, c: Context&, ly: model::Layer, cur: ggml::Tensor, il: i64) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_tokens = b.n_tokens;
    let n_head = hp.n_head[il] as i64;
    let qk_head_dim = hp.n_embd_head_k_mla as i64;
    let v_head_dim = hp.n_embd_head_v_mla as i64;
    let qk_rope_head_dim = hp.n_rot as i64;
    let qk_nope_head_dim = qk_head_dim - qk_rope_head_dim;
    let kv_lora_rank = hp.n_lora_kv as i64;
    var q_all = ggml::NONE;
    if ly.wq_a.p != 0 {
        q_all = mm(b, ly.wq_a, cur);
        q_all = build_norm_rms(b, m, q_all, ly.attn_q_a_norm, il);
        q_all = mm(b, ly.wq_b, q_all);
    } else {
        q_all = mm(b, ly.wq, cur);
    }
    let qt = ggml::tensor_type(q_all);
    var q_nope = ggml::view_3d(ctx, q_all, qk_nope_head_dim, n_head, n_tokens, ggml::row_size(qt, qk_head_dim),
                               ggml::row_size(qt, qk_head_dim) * n_head, 0);
    var q_pe = ggml::view_3d(ctx, q_all, qk_rope_head_dim, n_head, n_tokens, ggml::row_size(qt, qk_head_dim),
                             ggml::row_size(qt, qk_head_dim) * n_head, ggml::row_size(qt, qk_nope_head_dim));
    let kv_all = mm(b, ly.wkv_a_mqa, cur);
    let kt = ggml::tensor_type(kv_all);
    var kv = ggml::view_2d(ctx, kv_all, kv_lora_rank, n_tokens, ggml::row_size(kt, kv_lora_rank + qk_rope_head_dim), 0);
    var k_pe = ggml::view_3d(ctx, kv_all, qk_rope_head_dim, 1, n_tokens, ggml::row_size(kt, kv_lora_rank + qk_rope_head_dim),
                             ggml::row_size(kt, kv_lora_rank + qk_rope_head_dim), ggml::row_size(kt, kv_lora_rank));
    if hp.rope_type == ggml::ROPE_TYPE_MROPE {
        q_pe = rope_multi(b, m, q_pe);
        k_pe = rope_multi(b, m, k_pe);
    } else {
        q_pe = rope(b, m, q_pe, b.cp.freq_base, b.cp.freq_scale);
        k_pe = rope(b, m, k_pe, b.cp.freq_base, b.cp.freq_scale);
    }
    kv = build_norm_rms(b, m, kv, ly.attn_kv_a_norm, il);
    q_nope = ggml::permute(ctx, q_nope, 0, 2, 1, 3);
    q_nope = mm(b, ly.wk_b, q_nope);
    q_nope = ggml::permute(ctx, q_nope, 0, 2, 1, 3);
    let q = ggml::concat(ctx, q_nope, q_pe, 0);
    kv = ggml::reshape_3d(ctx, kv, kv_lora_rank, 1, n_tokens);
    let k = ggml::concat(ctx, kv, k_pe, 0);
    var o = build_kqv(b, m, c, il, q, k, kv, 1.0 / sqrt(qk_head_dim as f32), ggml::NONE, ggml::NONE, ly.wv_b);
    var attn_gate = mm(b, ly.attn_gate, cur);
    attn_gate = ggml::sigmoid(ctx, ggml::reshape_3d(ctx, attn_gate, 1, n_head, n_tokens));
    o = ggml::reshape_3d(ctx, o, v_head_dim, n_head, n_tokens);
    o = ggml::mul(ctx, o, attn_gate);
    return mm(b, ly.wo, ggml::reshape_2d(ctx, o, v_head_dim * n_head, n_tokens));
}

// metis16's mean of the streams of x, [n_s, n_embd, nt] -> [n_embd, nt]
fn mt_stream_mean(ctx: ggml::Ctx, x: ggml::Tensor) -> ggml::Tensor {
    let mean = ggml::mean(ctx, ggml::reshape_2d(ctx, x, ggml::ne(x, 0), ggml::ne(x, 1) * ggml::ne(x, 2)));
    return ggml::reshape_2d(ctx, mean, ggml::ne(x, 1), ggml::ne(x, 2));
}

// the streams mixed by pass p's matrix (mixed), and the sublayer's input their read, RMS-normed
fn mt_hc_read(b: Build&, m: model::Model&, x: ggml::Tensor, mix: ggml::Tensor, read: ggml::Tensor, norm: ggml::Tensor, p: i64,
              mixed: ggml::Tensor&, il: i64) -> ggml::Tensor {
    let ctx = b.ctx;
    let n_s = ggml::ne(x, 0);
    let x2 = ggml::reshape_2d(ctx, x, n_s, ggml::ne(x, 1) * ggml::ne(x, 2));
    let mx = ggml::view_2d(ctx, mix, n_s, n_s, ggml::nb(mix, 1), p * ggml::nb(mix, 2));
    mixed = mm(b, mx, x2);
    let r = ggml::reshape_2d(ctx, ggml::view_1d(ctx, read, n_s, p * ggml::nb(read, 1)), n_s, 1);
    let src = ggml::reshape_2d(ctx, mm(b, r, x2), ggml::ne(x, 1), ggml::ne(x, 2));
    return build_norm_rms(b, m, src, norm, il);
}

// the sublayer's output written into the mixed streams with pass p's weights
fn mt_hc_write(b: Build&, mixed: ggml::Tensor, write: ggml::Tensor, update: ggml::Tensor, p: i64) -> ggml::Tensor {
    let ctx = b.ctx;
    let n_s = ggml::ne(mixed, 0);
    let w = ggml::reshape_2d(ctx, ggml::view_1d(ctx, write, n_s, p * ggml::nb(write, 1)), 1, n_s);
    let u = ggml::reshape_2d(ctx, update, 1, ggml::ne(update, 0) * ggml::ne(update, 1));
    let o = ggml::add(ctx, mixed, mm(b, w, u));
    return ggml::reshape_3d(ctx, o, n_s, ggml::ne(update, 0), ggml::ne(update, 1));
}


// mem_read: the streams' queries attend over the memory's entries; its
// projection gated into each stream; the projection's stream mean returned
fn mt_mem_read(b: Build&, m: model::Model&, x: ggml::Tensor&) -> ggml::Tensor {
    let ctx = b.ctx;
    let n_s = ggml::ne(x, 0);
    let n_m = m.hp.metis_n_mem as i64;
    let n_embd = m.hp.n_embd as i64;
    let n_tokens = b.n_tokens;
    let x_e = ggml::cont(ctx, ggml::permute(ctx, x, 1, 0, 2, 3));
    var q = mm(b, m.depth_mem_query, ggml::reshape_2d(ctx, x_e, n_embd, n_s * n_tokens));
    q = ggml::reshape_3d(ctx, ggml::add(ctx, q, m.depth_mem_query_b), n_m, n_s, n_tokens);
    var kq = ggml::mul_mat(ctx, b.mt_bank_k, q);
    let n_m_f: f32 = n_m;
    kq = ggml::soft_max_ext(ctx, kq, ggml::NONE, 1.0 / sqrt(n_m_f), 0.0);
    let ret = ggml::mul_mat(ctx, b.mt_bank_vt, kq);
    var proj = mm(b, m.depth_mem_out, ggml::reshape_2d(ctx, ret, n_m, n_s * n_tokens));
    proj = ggml::reshape_3d(ctx, ggml::add(ctx, proj, m.depth_mem_out_b), n_embd, n_s, n_tokens);
    var gate = ggml::sum_rows(ctx, ggml::mul(ctx, x_e, m.depth_mem_stream_gate));
    gate = ggml::sigmoid(ctx, ggml::add(ctx, gate, ggml::reshape_2d(ctx, m.depth_mem_stream_gate_b, 1, n_s)));
    let proj_s = ggml::cont(ctx, ggml::permute(ctx, proj, 1, 0, 2, 3));
    x = ggml::add(ctx, x, ggml::mul(ctx, proj_s, ggml::reshape_3d(ctx, gate, n_s, 1, n_tokens)));
    return mt_stream_mean(ctx, proj_s);
}

// mem_write: an entry from the streams' mean and the routing's meta data
fn mt_mem_write(b: Build&, m: model::Model&, x: ggml::Tensor, summary: ggml::Tensor, entropy: ggml::Tensor, confidence: ggml::Tensor,
                cont_in: ggml::Tensor, entry: i64) {
    let ctx = b.ctx;
    let n_m = m.hp.metis_n_mem as i64;
    let n_tokens = b.n_tokens;
    let cont = if cont_in.p != 0 { cont_in } else { ggml::scale(ctx, confidence, 0.0) };
    let meta = ggml::concat(ctx, ggml::concat(ctx, summary, entropy, 0), ggml::concat(ctx, confidence, cont, 0), 0);
    var e = ggml::add(ctx, mm(b, m.depth_mem_state_write, mt_stream_mean(ctx, x)), mm(b, m.depth_mem_meta_write, meta));
    e = ggml::add(ctx, e, ggml::view_1d(ctx, m.depth_mem_entry_bias, n_m, entry * ggml::nb(m.depth_mem_entry_bias, 1)));
    var k = ggml::add(ctx, mm(b, m.depth_mem_key, e), m.depth_mem_key_b);
    var v = ggml::add(ctx, mm(b, m.depth_mem_value, e), m.depth_mem_value_b);
    k = ggml::reshape_3d(ctx, k, n_m, 1, n_tokens);
    v = ggml::reshape_3d(ctx, v, 1, n_m, n_tokens);
    b.mt_bank_k = if b.mt_bank_k.p != 0 { ggml::concat(ctx, b.mt_bank_k, k, 1) } else { k };
    b.mt_bank_vt = if b.mt_bank_vt.p != 0 { ggml::concat(ctx, b.mt_bank_vt, v, 0) } else { v };
}

fn mt_route_features(b: Build&, m: model::Model&, state: ggml::Tensor, summary: ggml::Tensor, diff: ggml::Tensor, history: ggml::Tensor) -> ggml::Tensor {
    let ctx = b.ctx;
    var f = mm(b, m.depth_mem_route_state, state);
    if summary.p != 0 { f = ggml::add(ctx, f, mm(b, m.depth_mem_route_retr, summary)); }
    if diff.p != 0 { f = ggml::add(ctx, f, mm(b, m.depth_mem_route_diff, diff)); }
    if history.p != 0 { f = ggml::add(ctx, f, mm(b, m.depth_mem_route_hist, history)); }
    return ggml::tanh(ctx, ggml::add(ctx, f, m.depth_mem_route_b));
}

// models/metis16.cpp: hc_mult streams over passes of the physical layers
// (attention without rope and a per-pass LoRA, or mamba2), latent experts
// routed with the depth memory's features; a depth memory written by the
// attention layers and every pass's end, a continuation head.
fn build_metis16(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_tokens = b.n_tokens;
    let n_embd = hp.n_embd as i64;
    let n_s = hp.hc_mult as i64;
    let n_p = hp.metis_n_pass as i64;
    let n_phys = hp.n_layer / n_p;
    let n_r = hp.metis_n_route as i64;
    let n_hd = hp.n_embd_head_k as i64;
    let n_exp = hp.n_expert as i64;
    let n_used = hp.n_expert_used as i64;

    let inpL = inp_embd(b, m);
    var x = ggml::repeat_4d(ctx, ggml::reshape_3d(ctx, inpL, 1, n_embd, n_tokens), n_s, n_embd, n_tokens, 1);
    x = ggml::add(ctx, x, m.stream_embd);
    var prev_state = mt_stream_mean(ctx, x);
    var history = ggml::NONE;
    var cont = ggml::NONE;
    var n_entry: i64 = 0;
    for p in n_p {
        var summ = ggml::NONE;
        var ent = ggml::NONE;
        var conf = ggml::NONE;
        for il_p in n_phys {
            let il = p * n_phys + il_p;
            let ly = m.layers[il];
            let is_attn = !hp.is_recr[il];
            let writes = is_attn || il_p == n_phys - 1;
            let retrieved = if b.mt_bank_k.p != 0 { mt_mem_read(b, m, x) } else { ggml::NONE };
            let feats = mt_route_features(b, m, mt_stream_mean(ctx, x), retrieved, ggml::NONE, history);
            var mixed = ggml::NONE;
            var cur = mt_hc_read(b, m, x, ly.hc_attn_mix, ly.hc_attn_read, ly.attn_norm, p, mixed, il);
            if is_attn {
                var qkv = mm(b, ly.wqkv, cur);
                let lora = mm(b, ly.attn_pass_lora_up, mm(b, ly.attn_pass_lora_down, cur));
                qkv = ggml::add(ctx, qkv, ggml::mul(ctx, lora, ggml::view_1d(ctx, ly.attn_pass_gate, 1, p * ggml::nb(ly.attn_pass_gate, 0))));
                let n_head = hp.n_head[il] as i64;
                let n_head_kv = hp.n_head_kv[il] as i64;
                let es = ggml::element_size(qkv);
                let q = ggml::cont(ctx, ggml::view_3d(ctx, qkv, n_hd, n_head, n_tokens, n_hd * es, ggml::nb(qkv, 1), 0));
                let k = ggml::cont(ctx, ggml::view_3d(ctx, qkv, n_hd, n_head_kv, n_tokens, n_hd * es, ggml::nb(qkv, 1), n_hd * n_head * es));
                let v = ggml::cont(ctx, ggml::view_3d(ctx, qkv, n_hd, n_head_kv, n_tokens, n_hd * es, ggml::nb(qkv, 1), n_hd * (n_head + n_head_kv) * es));
                cur = build_attn(b, m, c, il, ly.wo, ggml::NONE, q, k, v, 1.0 / sqrt(n_hd as f32));
            } else {
                cur = build_mamba2_layer(b, m, c, ly, cur, il);
            }
            x = mt_hc_write(b, mixed, ly.hc_attn_write, cur, p);
            cur = mt_hc_read(b, m, x, ly.hc_ffn_mix, ly.hc_ffn_read, ly.ffn_norm, p, mixed, il);
            // latent experts routed with the memory's features, a shared expert
            let latent = mm(b, ly.ffn_latent_down, cur);
            var logits = mm(b, ly.ffn_gate_inp, ggml::concat(ctx, latent, feats, 0));
            logits = ggml::add(ctx, logits, ly.ffn_gate_inp_b);
            let selected = ggml::argsort_top_k(ctx, ggml::add(ctx, logits, ly.ffn_exp_probs_b), n_used as i32);
            let moe_out = build_moe_ffn(b, m, model::Layer { ffn_gate_up_exps: ly.ffn_gate_up_exps, ffn_down_exps: ly.ffn_down_exps, .. },
                                        latent, Ffn.Silu, false, 0.0, model::Gating.SoftmaxWeight, logits, selected, n_exp, n_used, il_p);
            let shexp = build_ffn_swiglu(b, model::Layer { ffn_up: ly.ffn_up_shexp, ffn_gate: ly.ffn_gate_shexp, ffn_down: ly.ffn_down_shexp, .. }, latent);
            cur = mm(b, ly.ffn_latent_up, ggml::add(ctx, moe_out, shexp));
            let logits3 = ggml::reshape_3d(ctx, logits, 1, n_exp, n_tokens);
            let weights = ggml::soft_max(ctx, ggml::reshape_2d(ctx, ggml::get_rows(ctx, logits3, selected), n_used, n_tokens));
            var rows = ggml::get_rows(ctx, ly.ffn_exp_embd, ggml::reshape_1d(ctx, ggml::cont(ctx, selected), n_used * n_tokens));
            rows = ggml::cont(ctx, ggml::permute(ctx, ggml::reshape_3d(ctx, rows, n_r, n_used, n_tokens), 1, 0, 2, 3));
            summ = ggml::reshape_2d(ctx, ggml::mul_mat(ctx, rows, ggml::reshape_3d(ctx, weights, n_used, 1, n_tokens)), n_r, n_tokens);
            if writes {
                let probs = ggml::soft_max(ctx, logits);
                ent = ggml::sum_rows(ctx, ggml::mul(ctx, probs, ggml::log(ctx, ggml::clamp(ctx, probs, 1.0e-9, 1.0))));
                ent = ggml::scale(ctx, ent, -1.0);
                conf = ggml::get_rows(ctx, ggml::reshape_3d(ctx, probs, 1, n_exp, n_tokens), ggml::reshape_2d(ctx, ggml::argmax(ctx, probs), 1, n_tokens));
                conf = ggml::reshape_2d(ctx, conf, 1, n_tokens);
            }
            x = mt_hc_write(b, mixed, ly.hc_ffn_write, cur, p);
            history = if history.p != 0 { ggml::add(ctx, ggml::scale(ctx, history, 0.5), ggml::scale(ctx, summ, 0.5)) } else { ggml::scale(ctx, summ, 0.5) };
            if is_attn {
                mt_mem_write(b, m, x, summ, ent, conf, cont, n_entry);
                n_entry++;
            }
        }
        // the pass's end: the continuation head's reading, an entry of the memory
        let retrieved = mt_mem_read(b, m, x);
        let state = mt_stream_mean(ctx, x);
        let diff = ggml::sub(ctx, state, prev_state);
        let feats = mt_route_features(b, m, state, retrieved, diff, history);
        var h = mm(b, m.cont_hidden_state, state);
        h = ggml::add(ctx, h, mm(b, m.cont_hidden_retr, retrieved));
        h = ggml::add(ctx, h, mm(b, m.cont_hidden_diff, diff));
        h = ggml::add(ctx, h, mm(b, m.cont_hidden_route, feats));
        h = ggml::silu(ctx, ggml::add(ctx, h, m.cont_hidden_b));
        var logit = ggml::add(ctx, mm(b, m.cont_output, h), m.cont_output_b);
        let scale = ggml::clamp(ctx, ggml::sqrt(ctx, ggml::mean(ctx, ggml::sqr(ctx, state))), 1.0e-6, 1.0 / 0.0);
        let innov = ggml::sqrt(ctx, ggml::mean(ctx, ggml::sqr(ctx, diff)));
        logit = ggml::add(ctx, logit, ggml::scale_bias(ctx, ggml::tanh(ctx, ggml::div(ctx, innov, scale)), 1.0, -0.5));
        cont = ggml::sigmoid(ctx, ggml::clamp(ctx, logit, -hp.metis_cont_limit, hp.metis_cont_limit));
        mt_mem_write(b, m, x, summ, ent, conf, cont, n_entry);
        n_entry++;
        prev_state = state;
    }
    var cur = mt_stream_mean(ctx, x);
    cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
    cur = build_norm_rms(b, m, cur, m.output_norm, -1);
    return lm_head(b, m, cur);
}

// llm_graph_input_msa::set_input: the MSA inputs by position, of the base
// cache's cells (llama_kv_cache_msa_context's set_input_pos_slot,
// set_input_cell_pos and set_input_pos_mask), and the local blocks' bias
fn set_msa_inputs(b: Build&, m: model::Model&, pos: const i64[:], seqs: const u64[:], n_ub_streams: i64, n_tps: i64) {
    let blk = m.hp.indexer_block_size as i64;
    let n_ps = b.msa_n_ps;
    let n_tokens = pos.len;
    // each position's cell, per stream
    var slot: i32[>..] = [];
    for s in n_ub_streams {
        let bit: u64 = 1 << ctz(seqs[s * n_tps]);
        let k = base_cache(ctz(bit));
        let lo = caches[k].lo;
        let a = slot.len;
        for p in n_ps { slot.push(0); }
        for j in caches[k].size {
            let p0 = cell_pos[lo + j];
            guard p0 >= 0 && cell_seqs[lo + j] & bit != 0 && p0 < n_ps else { continue; }
            slot[a + p0] = j as i32;
        }
    }
    let t_slot_i = b.inp.msa_pos_slot_i;
    if t_slot_i.p != 0 && ggml::allocated(t_slot_i) { ggml::backend_set_i32(t_slot_i, slot); }
    let t_slot_f = b.inp.msa_pos_slot_f;
    if t_slot_f.p != 0 && ggml::allocated(t_slot_f) {
        var f: f32[>..] = [];
        for x in slot { f.push(x); }
        ggml::backend_set_f32(t_slot_f, f);
    }
    // each cell's position block, per stream (0 for those empty or of another sequence: masked)
    let t_cell = b.inp.msa_cell_blk;
    if t_cell.p != 0 && ggml::allocated(t_cell) {
        let n_kv = ggml::ne(t_cell, 0);
        var data: i32[>..] = [];
        for s in n_ub_streams {
            let bit: u64 = 1 << ctz(seqs[s * n_tps]);
            let k = base_cache(ctz(bit));
            let lo = caches[k].lo;
            for j in n_kv {
                let p0 = cell_pos[lo + j];
                data.push(if p0 < 0 || cell_seqs[lo + j] & bit == 0 { 0 } else { (p0 / blk) as i32 });
            }
        }
        ggml::backend_set_i32(t_cell, data);
    }
    // each token's visible positions: 0, the others -inf
    let t_mask = b.inp.msa_pos_mask;
    if t_mask.p != 0 && ggml::allocated(t_mask) {
        var mask: f32[>..] = [];
        for i in n_tokens {
            let bit: u64 = 1 << ctz(seqs[i]);
            let k = base_cache(ctz(bit));
            let lo = caches[k].lo;
            let a = mask.len;
            for p in n_ps { mask.push(-1.0 / 0.0); }
            for j in caches[k].size {
                let p0 = cell_pos[lo + j];
                guard p0 >= 0 && cell_seqs[lo + j] & bit != 0 && p0 < n_ps && p0 <= pos[i] else { continue; }
                mask[a + p0] = 0.0;
            }
        }
        ggml::backend_set_f32(t_mask, mask);
    }
    // the bias that ranks a token's local blocks first
    let t_bias = b.inp.msa_bias;
    if t_bias.p != 0 && ggml::allocated(t_bias) {
        let nblk = ggml::ne(t_bias, 0);
        var data: f32[>..] = [];
        for i in n_tokens {
            let a = data.len;
            for q in nblk { data.push(0.0); }
            let l_blk = pos[i] / blk;
            for l in m.hp.indexer_local_blocks as i64 {
                guard l_blk - l >= 0 else { break; }
                if l_blk - l < nblk { data[a + l_blk - l] = 1.0e30; }
            }
        }
        ggml::backend_set_f32(t_bias, data);
    }
}

// minimax-m3's build_attn_msa_fa: one flash attention for all the GQA groups
// (and in a decode all the streams) on its sequence dimension; q [D, HQ, T],
// k and v [D, n_keys, 1, C], the mask [n_keys, R, 1, C] in F16
fn msa_fa(b: Build&, m: model::Model&, q_cur: ggml::Tensor, k: ggml::Tensor, v: ggml::Tensor, mask: ggml::Tensor,
          gp: i64, kq_scale: f32) -> ggml::Tensor {
    let ctx = b.ctx;
    let d = ggml::ne(q_cur, 0);
    let hq = ggml::ne(q_cur, 1);
    let t = ggml::ne(q_cur, 2);
    let ch = ggml::ne(k, 3);
    let r = hq * t / (gp * ch);
    assert(gp * ch * r == hq * t);
    var q = ggml::reshape_4d(ctx, q_cur, d, gp, ch, r);
    q = ggml::permute(ctx, q, 0, 2, 3, 1);
    var o = ggml::flash_attn_ext(ctx, q, k, v, mask, kq_scale, m.hp.f_max_alibi_bias, 0.0);
    ggml::prec_set_acc(o, ggml::PREC_F32);
    o = ggml::permute(ctx, o, 0, 1, 3, 2);
    if !ggml::is_contiguous(o) { o = ggml::cont(ctx, o); }
    return ggml::reshape_2d(ctx, o, d * hq, t);
}

// MiniMax Sparse Attention: the indexer's keys into their cache, its scores
// of the positions' blocks, the top k (and the local ones, by a bias); in a
// batch a mask of the chosen blocks' cells, in a decode the chosen cells
// gathered. x is the attention's normed input; the heads' outputs returned.
fn build_msa_attn(b: Build&, m: model::Model&, c: Context&, ly: model::Layer, il: i64, x: ggml::Tensor,
                  q_in: ggml::Tensor, k_in: ggml::Tensor, v_in: ggml::Tensor, mf: ggml::Tensor) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_tokens = b.n_tokens;
    let n_idx = hp.indexer_head_size as i64;
    let hd = hp.indexer_n_head as i64;
    let blk = hp.indexer_block_size as i64;
    let n_head = hp.n_head[il] as i64;
    let kqm = b.inp.mask;
    let n_kv = ggml::ne(kqm, 0);
    let n_tps = ggml::ne(kqm, 1);
    let ns = ggml::ne(kqm, 3);
    let n_ps = b.msa_n_ps;
    let nblk = n_ps / blk;

    // the index branch: projections, norms, the rope, the keys into their cache
    var iq = mm(b, ly.indexer_attn_q_b, x);
    var ik = mm(b, ly.indexer_attn_k, x);
    iq = ggml::reshape_3d(ctx, iq, n_idx, hd, n_tokens);
    ik = ggml::reshape_3d(ctx, ik, n_idx, 1, n_tokens);
    iq = build_norm_rms(b, m, iq, ly.indexer_q_norm, il);
    ik = build_norm_rms(b, m, ik, ly.indexer_k_norm, il);
    iq = rope(b, m, iq, b.cp.freq_base, b.cp.freq_scale);
    ik = rope(b, m, ik, b.cp.freq_base, b.cp.freq_scale);
    let cache_i = c.k_lid[il];
    let ik_rows = ggml::view_2d(ctx, ik, n_idx, n_tokens, ggml::nb(ik, 2), 0);
    let i_dst = if n_stream > 1 { ggml::reshape_2d(ctx, cache_i, ggml::ne(cache_i, 0), ggml::ne(cache_i, 1)) } else { cache_i };
    ggml::build_forward_expand(b.gf, ggml::set_rows(ctx, i_dst, ik_rows, b.inp.kv_idxs));
    let n_cells = c.n_ctx_seq;
    let ti = ggml::tensor_type(cache_i);
    let ik_kv = ggml::view_4d(ctx, cache_i, n_idx, 1, n_kv, b.n_stream,
                              ggml::row_size(ti, n_idx), ggml::row_size(ti, n_idx),
                              ggml::row_size(ti, n_idx * n_cells), ggml::row_size(ti, n_idx * n_cells) * b.s0);

    // a quantized cache's rotations, as build_attn's (the output's by the caller)
    var q = q_in;
    var k_cur = k_in;
    var v_cur = v_in;
    if c.rot_k[il].p != 0 {
        q = mul_mat_hadamard(ctx, q, c.rot_k[il]);
        k_cur = mul_mat_hadamard(ctx, k_cur, c.rot_k[il]);
    }
    if c.rot_v[il].p != 0 { v_cur = mul_mat_hadamard(ctx, v_cur, c.rot_v[il]); }
    // the main branch: K and V into the cache, its views
    ggml::build_forward_expand(b.gf, q);
    ggml::build_forward_expand(b.gf, k_cur);
    ggml::build_forward_expand(b.gf, v_cur);
    let n_embd_k = model::n_embd_k_gqa(hp, il);
    let n_embd_v = model::n_embd_v_gqa(hp, il);
    let k_rows = ggml::view_2d(ctx, k_cur, n_embd_k, n_tokens, ggml::nb(k_cur, 2), 0);
    let k_dst = if n_stream > 1 { ggml::reshape_2d(ctx, c.k[il], ggml::ne(c.k[il], 0), ggml::ne(c.k[il], 1)) } else { c.k[il] };
    ggml::build_forward_expand(b.gf, ggml::set_rows(ctx, k_dst, k_rows, b.inp.kv_idxs));
    guard !c.v_trans else { abort("GGML_ASSERT(!(v->nb[1] > v->nb[2]) && \"MSA assumes v_trans=false (FA on)\") failed"); }
    let v_rows = ggml::view_2d(ctx, v_cur, n_embd_v, n_tokens, ggml::nb(v_cur, 2), 0);
    let v_dst = if n_stream > 1 { ggml::reshape_2d(ctx, c.v[il], ggml::ne(c.v[il], 0), ggml::ne(c.v[il], 1)) } else { c.v[il] };
    ggml::build_forward_expand(b.gf, ggml::set_rows(ctx, v_dst, v_rows, b.inp.v_idxs));
    let hkv = hp.n_head_kv[il] as i64;
    let dh = model::head_k(hp, il);
    let tk = ggml::tensor_type(c.k[il]);
    let tv = ggml::tensor_type(c.v[il]);
    let k = ggml::view_4d(ctx, c.k[il], dh, hkv, n_kv, b.n_stream,
                          ggml::row_size(tk, dh), ggml::row_size(tk, n_embd_k),
                          ggml::row_size(tk, n_embd_k * n_cells), ggml::row_size(tk, n_embd_k * n_cells) * b.s0);
    let v = ggml::view_4d(ctx, c.v[il], dh, hkv, n_kv, b.n_stream,
                          ggml::row_size(tv, dh), ggml::row_size(tv, n_embd_v),
                          ggml::row_size(tv, n_embd_v * n_cells), ggml::row_size(tv, n_embd_v * n_cells) * b.s0);
    if hkv != hd { abort("MSA: one indexer head per GQA group"); }
    let gp = n_head / hkv;
    let n_top = min(hp.indexer_top_k as i64, nblk);
    let kq_scale: f32 = 1.0 / sqrt(dh as f32);

    if n_tps == 1 {
        // a decode: the top k over the streams, the chosen cells gathered, one flash attention
        let ik3 = ggml::view_3d(ctx, ik_kv, n_idx, n_kv, ns, ggml::nb(ik_kv, 2), ggml::nb(ik_kv, 3), 0);
        let ikp = ggml::get_rows(ctx, ik3, b.inp.msa_pos_slot_i);
        let iq4 = ggml::reshape_4d(ctx, iq, n_idx, hd, 1, ns);
        var sc = ggml::mul_mat(ctx, ggml::reshape_4d(ctx, ikp, n_idx, n_ps, 1, ns), iq4);
        ggml::prec_set_acc(sc, ggml::PREC_F32);
        sc = ggml::add(ctx, sc, ggml::reshape_4d(ctx, b.inp.msa_pos_mask, n_ps, 1, 1, ns));
        let bs = ggml::pool_2d(ctx, sc, ggml::OP_POOL_MAX, blk as i32, 1, blk as i32, 1, 0.0, 0.0);
        let bsf = ggml::add(ctx, bs, ggml::reshape_4d(ctx, b.inp.msa_bias, nblk, 1, 1, ns));
        let idx = ggml::top_k(ctx, bsf, n_top as i32);
        // positions tj = blk*idx + t, their cells cs, the cells' rows tr = cs*HKV + h
        let fblk: f32 = blk;
        var a = ggml::scale(ctx, ggml::cast(ctx, idx, ggml::TYPE_F32), fblk);
        a = ggml::reshape_4d(ctx, a, 1, n_top, hd, ns);
        let tj = ggml::add(ctx, ggml::repeat_4d(ctx, a, blk, n_top, hd, ns),
                           ggml::reshape_3d(ctx, ggml::arange(ctx, 0.0, fblk, 1.0), blk, 1, 1));
        let tokj = ggml::cast(ctx, ggml::reshape_2d(ctx, tj, blk * n_top * hd, ns), ggml::TYPE_I32);
        var cs = ggml::get_rows(ctx, ggml::reshape_3d(ctx, b.inp.msa_pos_slot_f, 1, n_ps, ns), tokj);
        cs = ggml::reshape_4d(ctx, cs, blk, n_top, hd, ns);
        let fhkv: f32 = hkv;
        let tr = ggml::add(ctx, ggml::scale(ctx, cs, fhkv), ggml::reshape_3d(ctx, ggml::arange(ctx, 0.0, fhkv, 1.0), 1, 1, hd));
        let tokr = ggml::cast(ctx, ggml::reshape_2d(ctx, tr, blk * n_top * hd, ns), ggml::TYPE_I32);
        let k3 = ggml::view_3d(ctx, k, dh, hkv * n_kv, ns, ggml::nb(k, 1), ggml::nb(k, 3), 0);
        let v3 = ggml::view_3d(ctx, v, dh, hkv * n_kv, ns, ggml::nb(v, 1), ggml::nb(v, 3), 0);
        let mp = ggml::reshape_3d(ctx, b.inp.msa_pos_mask, 1, n_ps, ns);
        let kg = ggml::get_rows(ctx, k3, tokr);
        let vg = ggml::get_rows(ctx, v3, tokr);
        let mg = ggml::get_rows(ctx, mp, tokj);
        // (group, stream) on the flash attention's channels
        var kfa = ggml::reshape_4d(ctx, kg, dh, blk * n_top, 1, hd * ns);
        var vfa = ggml::reshape_4d(ctx, vg, dh, blk * n_top, 1, hd * ns);
        if ggml::tensor_type(kfa) != tk { kfa = ggml::cast(ctx, kfa, tk); }
        if ggml::tensor_type(vfa) != tv { vfa = ggml::cast(ctx, vfa, tv); }
        let mfa = ggml::cast(ctx, ggml::reshape_4d(ctx, mg, blk * n_top, 1, 1, hd * ns), ggml::TYPE_F16);
        return msa_fa(b, m, q, kfa, vfa, mfa, gp, kq_scale);
    }
    // a batch: each stream's mask of its chosen blocks' cells
    var outs: ggml::Tensor[>..] = [];
    for st in ns {
        let iq_s = ggml::view_3d(ctx, iq, n_idx, hd, n_tps, ggml::nb(iq, 1), ggml::nb(iq, 2), st * n_tps * ggml::nb(iq, 2));
        let ik_s = ggml::view_2d(ctx, ik_kv, n_idx, n_kv, ggml::nb(ik_kv, 2), st * ggml::nb(ik_kv, 3));
        let psl = b.inp.msa_pos_slot_i;
        let psl_s = ggml::view_1d(ctx, psl, n_ps, st * ggml::nb(psl, 1));
        let pm = b.inp.msa_pos_mask;
        let pm_s = ggml::view_3d(ctx, pm, n_ps, 1, n_tps, ggml::nb(pm, 1), ggml::nb(pm, 1), st * n_tps * ggml::nb(pm, 1));
        let cbk = b.inp.msa_cell_blk;
        let cb_s = ggml::view_1d(ctx, cbk, n_kv, st * ggml::nb(cbk, 1));
        let mf_s = ggml::view_3d(ctx, mf, n_kv, n_tps, 1, ggml::nb(mf, 1), ggml::nb(mf, 3), st * ggml::nb(mf, 3));
        let bias = b.inp.msa_bias;
        let bias_s = ggml::view_3d(ctx, bias, nblk, 1, n_tps, ggml::nb(bias, 1), ggml::nb(bias, 1), st * n_tps * ggml::nb(bias, 1));
        let q_s = ggml::view_3d(ctx, q, dh, n_head, n_tps, ggml::nb(q, 1), ggml::nb(q, 2), st * n_tps * ggml::nb(q, 2));
        let k_s = ggml::view_4d(ctx, k, dh, hkv, n_kv, 1, ggml::nb(k, 1), ggml::nb(k, 2), ggml::nb(k, 3), st * ggml::nb(k, 3));
        let v_s = ggml::view_4d(ctx, v, dh, hkv, n_kv, 1, ggml::nb(v, 1), ggml::nb(v, 2), ggml::nb(v, 3), st * ggml::nb(v, 3));
        // the blocks' scores (unscaled: only their order counts), the indexer's keys by position
        let ikp = ggml::get_rows(ctx, ik_s, psl_s);
        var sc = ggml::mul_mat(ctx, ikp, ggml::reshape_2d(ctx, iq_s, n_idx, hd * n_tps));
        ggml::prec_set_acc(sc, ggml::PREC_F32);
        sc = ggml::reshape_3d(ctx, sc, n_ps, hd, n_tps);
        sc = ggml::add(ctx, sc, pm_s);
        let bs = ggml::pool_2d(ctx, sc, ggml::OP_POOL_MAX, blk as i32, 1, blk as i32, 1, 0.0, 0.0);
        let bsf = ggml::add(ctx, bs, bias_s);
        let idx = ggml::top_k(ctx, bsf, n_top as i32);
        // the blocks' mask: -inf, 0 at the chosen ones
        var ninf = ggml::cast(ctx, ggml::scale_bias(ctx, bias_s, 0.0, -1.0e30), ggml::TYPE_F16);
        ninf = ggml::repeat_4d(ctx, ninf, nblk, hd, n_tps, 1);
        let zero = ggml::scale(ctx, ggml::cast(ctx, idx, ggml::TYPE_F32), 0.0);
        var bm = ggml::set_rows(ctx, ggml::reshape_3d(ctx, ninf, 1, nblk, hd * n_tps),
                                ggml::reshape_3d(ctx, zero, 1, n_top, hd * n_tps),
                                ggml::reshape_2d(ctx, idx, n_top, hd * n_tps));
        bm = ggml::reshape_3d(ctx, bm, nblk, hd, n_tps);
        bm = ggml::cont(ctx, ggml::permute(ctx, bm, 0, 2, 1, 3));
        // from blocks to cells, by the cells' blocks, with the causal mask
        let bm2 = ggml::cont(ctx, ggml::transpose(ctx, ggml::reshape_2d(ctx, bm, nblk, n_tps * hd)));
        let bmc = ggml::get_rows(ctx, bm2, cb_s);
        var bmx = ggml::cont(ctx, ggml::transpose(ctx, bmc));
        bmx = ggml::reshape_3d(ctx, bmx, n_kv, n_tps, hd);
        var mask4 = ggml::add(ctx, bmx, mf_s);
        mask4 = ggml::cast(ctx, ggml::reshape_4d(ctx, mask4, n_kv, n_tps, 1, hd), ggml::TYPE_F16);
        // the cache's views with the groups on dimension 3
        let kfa = ggml::permute(ctx, k_s, 0, 3, 1, 2);
        let vfa = ggml::permute(ctx, v_s, 0, 3, 1, 2);
        outs.push(msa_fa(b, m, q_s, kfa, vfa, mask4, gp, kq_scale));
    }
    var cur = outs[0];
    for st in 1..ns { cur = ggml::concat(ctx, cur, outs[st], 1); }
    return cur;
}

// models/minimax-m3.cpp: minimax-m2's attention with per-head Q and K
// norms and a partial rope, leading dense layers then routed experts and a
// shared one (swigluoai); MiniMax Sparse Attention in the layers with an
// indexer, unless a unified cache holds several sequences (then dense).
fn build_minimax_m3(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_embd_head = hp.n_embd_head_v as i64;
    assert(n_embd_head == hp.n_embd_head_k);
    let n_tokens = b.n_tokens;

    var inpL = inp_embd(b, m);
    // MSA reads V untransposed, as flash attention keeps it, and its blocks need a stream per sequence: else dense attention
    let msa_on = c.flash_attn && (c.n_seq_max == 1 || !c.unified);
    var mf = ggml::NONE;
    if msa_on {
        let kqm = b.inp.mask;
        let n_kv = ggml::ne(kqm, 0);
        let ns = ggml::ne(kqm, 3);
        let n_ps = b.msa_n_ps;
        let nblk = n_ps / hp.indexer_block_size;
        b.inp.msa_bias = ggml::new_tensor_2d(ctx, ggml::TYPE_F32, nblk, n_tokens);
        ggml::set_input(b.inp.msa_bias);
        b.inp.msa_pos_mask = ggml::new_tensor_2d(ctx, ggml::TYPE_F32, n_ps, n_tokens);
        ggml::set_input(b.inp.msa_pos_mask);
        b.inp.msa_pos_slot_i = ggml::new_tensor_2d(ctx, ggml::TYPE_I32, n_ps, ns);
        ggml::set_input(b.inp.msa_pos_slot_i);
        if ggml::ne(kqm, 1) == 1 {
            b.inp.msa_pos_slot_f = ggml::new_tensor_2d(ctx, ggml::TYPE_F32, n_ps, ns);
            ggml::set_input(b.inp.msa_pos_slot_f);
        } else {
            b.inp.msa_cell_blk = ggml::new_tensor_2d(ctx, ggml::TYPE_I32, n_kv, ns);
            ggml::set_input(b.inp.msa_cell_blk);
            mf = ggml::cast(ctx, kqm, ggml::TYPE_F32);
        }
    }
    for il in n_layer {
        let ly = m.layers[il];
        var inpSA = inpL;
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);
        var q, k, v = build_qkv(b, m, ly, cur, il);
        q = build_norm_rms(b, m, q, ly.attn_q_norm, il);
        k = build_norm_rms(b, m, k, ly.attn_k_norm, il);
        q = rope(b, m, q, b.cp.freq_base, b.cp.freq_scale);
        k = rope(b, m, k, b.cp.freq_base, b.cp.freq_scale);
        if msa_on && hp.indexer_full[il] {
            var att = build_msa_attn(b, m, c, ly, il, cur, q, k, v, mf);
            if c.rot_v[il].p != 0 { att = mul_mat_hadamard(ctx, att, c.rot_v[il]); }
            cur = mm(b, ly.wo, att);
        } else {
            cur = build_attn(b, m, c, il, ly.wo, ggml::NONE, q, k, v, 1.0 / sqrt(n_embd_head as f32));
        }
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpSA = ggml::get_rows(ctx, inpSA, b.inp.out_ids);
        }
        let ffn_inp = ggml::add(ctx, cur, inpSA);
        cur = build_norm_rms(b, m, ffn_inp, ly.ffn_norm, il);
        if il < hp.n_layer_dense_lead {
            cur = build_ffn_swiglu(b, ly, cur, 0.0, true);
        } else {
            let moe_out = build_moe_ffn(b, m, ly, cur, Ffn.SwigluOai, hp.expert_weights_norm, hp.expert_weights_scale,
                                        hp.expert_gating_func, ggml::NONE, ggml::NONE, -1, -1, il);
            let shexp = build_ffn_swiglu(b, model::Layer { ffn_up: ly.ffn_up_shexp, ffn_gate: ly.ffn_gate_shexp, ffn_down: ly.ffn_down_shexp, .. },
                                         cur, 0.0, true);
            cur = ggml::add(ctx, moe_out, shexp);
        }
        inpL = l_out(b, ggml::add(ctx, cur, ffn_inp), il);
    }
    let cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    return lm_head(b, m, cur);
}

// llama_kv_cache_msa_context::get_n_pos, padded to whole blocks: every
// position in the cache, at least 256 (the graph then stays the same over
// the ubatches), 0 for the other models
fn msa_positions(c: Context&, m: model::Model&) -> i64 {
    guard m.hp.arch == model::Arch.MinimaxM3 else { return 0; }
    var pos_max: i64 = -1;
    // none yet while the context is made (the probes' graphs): an empty cache
    for s in if caches.len > 0 { n_stream } else { 0 } {
        let k = base_cache(s);
        for j in caches[k].size { pos_max = max(pos_max, cell_pos[caches[k].lo + j]); }
    }
    let n_pos = max(256, pad_to(pos_max + 1, 256));
    return pad_to(n_pos, m.hp.indexer_block_size);
}

// llama_memory_hybrid_idx's k-pool (glm5-next): each sequence's cells sorted
// by position, the pools of kpool consecutive positions from its first one,
// which of them the ubatch pools again, and the indexer's inputs from them.
// The layout is grouped again from the cells at each ubatch: llama.cpp keeps
// it and extends it, which gives the same pools.
let KP_CLEAN: i64 = 1 << 62;
var kp_stale: i64[>..] = [];         // per sequence: the first position an edit made stale, KP_CLEAN none
var kp_pos: i64[>..] = [];           // the sequences' cells, (position, cell) sorted, one run per sequence
var kp_cell: i64[>..] = [];
var kp_seq_lo: i64[..64] = [];       // a sequence's run in kp_pos/kp_cell, its first position, its stream's first row
var kp_seq_n: i64[..64] = [];
var kp_seq_min: i64[..64] = [];
var kp_seq_row0: i64[..64] = [];
var kp_pools: i64[>..] = [];         // each pool's first member, an index into its sequence's run
var kp_pool_lo: i64[..64] = [];
var kp_pool_n: i64[..64] = [];
var kp_is_new: bool[>..] = [];       // per pool of the layout: pooled again by this ubatch
var kp_n_new: i64 = 0;

fn kp_pad(n_pool: i64) -> i64 { max(64, pad_to(n_pool + 1, 64)) }

// marks an edit of sequence s from p0 on (mem_idx_stale_set), s < 0 all
fn kp_mark_stale(s: i64, p0: i64) {
    while kp_stale.len < 64 { kp_stale.push(KP_CLEAN); }
    if s < 0 {
        for i in kp_stale.len { kp_stale[i] = min(kp_stale[i], p0); }
        return;
    }
    kp_stale[s] = min(kp_stale[s], p0);
}

// mem_idx_stale_pos: an edit at or below the sequence's first position regroups it all
fn kp_stale_pos(s: i64, p0: i64) -> i64 {
    let k = base_cache(s);
    let p_min = cache_pos_min(k, s);
    return if p0 <= p_min { 0 } else { p0 };
}

// kpool_layout_update, from scratch
fn kp_layout(c: Context&, m: model::Model&) {
    let kpool = m.hp.indexer_kpool as i64;
    kp_pos.clear();
    kp_cell.clear();
    kp_pools.clear();
    kp_seq_lo.clear();
    kp_seq_n.clear();
    kp_seq_min.clear();
    kp_seq_row0.clear();
    kp_pool_lo.clear();
    kp_pool_n.clear();
    for s in 64 {
        kp_seq_lo.push(kp_pos.len);
        kp_pool_lo.push(kp_pools.len);
        kp_seq_row0.push(0);
        var n = 0;
        if s < c.n_seq_max {
            let k = base_cache(s);
            let lo = caches[k].lo;
            let bit: u64 = 1 << s;
            kp_seq_row0[s] = caches[k].row0;
            var order: i64[>..] = [];
            for j in caches[k].size { if cell_pos[lo + j] >= 0 && cell_seqs[lo + j] & bit != 0 { order.push(j); } }
            sort(order) { a, b => cell_pos[lo + a] < cell_pos[lo + b] || (cell_pos[lo + a] == cell_pos[lo + b] && a < b) };
            for j in order { kp_pos.push(cell_pos[lo + j]); kp_cell.push(j); }
            n = order.len;
        }
        kp_seq_n.push(n);
        let a = kp_seq_lo[s];
        let p_min = if n > 0 { kp_pos[a] } else { 0 };
        kp_seq_min.push(p_min);
        // pools start at the first position, kpool consecutive ones each; by order, kpool consecutive cells
        var j = 0;
        if m.hp.indexer_kpool_by_order {
            while j + kpool <= n { kp_pools.push(j); j += kpool; }
        }
        while !m.hp.indexer_kpool_by_order && j + kpool <= n {
            let p0 = kp_pos[a + j];
            if (p0 - p_min) % kpool != 0 { j++; continue; }
            var ok = true;
            for q in 1..kpool { if kp_pos[a + j + q] != p0 + q { ok = false; break; } }
            if ok { kp_pools.push(j); j += kpool; } else { j++; }
        }
        kp_pool_n.push(kp_pools.len - kp_pool_lo[s]);
    }
}

// kpool_build_state: which pools this ubatch pools again (those an edit made
// stale, those its tokens fall in), once per pooled row; the graph's sizes:
// the pools of the ubatch's sequences, padded, and the new pools, padded
// the rank of the cell of sequence s at position p in its run, -1 none (kpool_rank)
fn kp_rank(s: i64, p: i64, cell: i64) -> i64 {
    let a = kp_seq_lo[s];
    for j in kp_seq_n[s] { if kp_pos[a + j] == p && kp_cell[a + j] == cell { return j; } }
    return -1;
}

var kp_tok_cell: i64[>..] = [];      // each token of the ubatch: its cell in its stream

fn kp_prepare(c: Context&, m: model::Model&, pos: const i64[:], seqs: const u64[:], idxs: const i64[:]) -> i64, i64 {
    // hy_v4_flash's pools are made for each ubatch (set_hf_pool_inputs)
    guard m.hp.indexer_kpool > 0 && m.hp.arch != model::Arch.HyV4Flash else { return 0, 0; }
    let kpool = m.hp.indexer_kpool as i64;
    while kp_stale.len < 64 { kp_stale.push(KP_CLEAN); }
    kp_layout(c, m);
    kp_tok_cell.clear();
    for i in pos.len { kp_tok_cell.push(idxs[i] - kp_seq_row0[ctz(seqs[i])]); }
    let n_pool_real = kp_pools.len;
    kp_is_new.clear();
    for i in n_pool_real { kp_is_new.push(false); }
    kp_n_new = 0;
    var marked: bool[>..] = [];
    for i in n_stream * c.n_ctx_seq { marked.push(false); }
    fn mark(s: i64, k: i64) {
        let a = kp_seq_lo[s];
        let rep = kp_seq_row0[s] + kp_cell[a + kp_pools[kp_pool_lo[s] + k] + kpool - 1];
        if !marked[rep] {
            marked[rep] = true;
            kp_is_new[kp_pool_lo[s] + k] = true;
            kp_n_new++;
        }
    }
    for s in 64 {
        let stale = kp_stale[s];
        guard stale != KP_CLEAN else { continue; }
        let a = kp_seq_lo[s];
        for k in kp_pool_n[s] {
            if kp_pos[a + kp_pools[kp_pool_lo[s] + k] + kpool - 1] >= stale { mark(s, k); }
        }
        kp_stale[s] = KP_CLEAN;
    }
    var in_ub: u64 = 0;
    for bits in seqs { in_ub |= bits; }
    var n_pool_ub = 0;
    var n_seqs_unq = 0;
    for s in 64 {
        if in_ub & (1 << s) != 0 { n_pool_ub += kp_pool_n[s]; n_seqs_unq++; }
    }
    for i in pos.len {
        let p = pos[i];
        for s in 64 {
            guard seqs[i] & (1 << s) != 0 else { continue; }
            let a = kp_seq_lo[s];
            if m.hp.indexer_kpool_by_order {
                let r = kp_rank(s, p, kp_tok_cell[i]);
                assert(r >= 0);
                if r / kpool < kp_pool_n[s] { mark(s, r / kpool); }
                continue;
            }
            // the last pool starting at or before p, if p is in it
            var hit = -1;
            for k in kp_pool_n[s] {
                if kp_pos[a + kp_pools[kp_pool_lo[s] + k]] <= p { hit = k; } else { break; }
            }
            guard hit >= 0 else { continue; }
            if p <= kp_pos[a + kp_pools[kp_pool_lo[s] + hit] + kpool - 1] { mark(s, hit); }
        }
    }
    let n_pool_max = c.n_ctx_seq / kpool * c.n_seq_max;
    let bound = pos.len / kpool + n_seqs_unq;
    let n_new_g = max(max(kp_n_new, 1), min(min(bound, kp_pad(n_pool_real) - 1), n_pool_max));
    return kp_pad(n_pool_ub), n_new_g;
}

// set_input_kpool (positions, not order): each pool's pooled row and member
// cells, each token's visible pools and incomplete tail, the pools to pool
// again and the rows they go to
fn set_kpool_inputs(b: Build&, c: Context&, m: model::Model&, pos: const i64[:], seqs: const u64[:]) {
    let kpool = m.hp.indexer_kpool as i64;
    let n_kv = b.n_kv;
    let n_tokens = pos.len;
    let n_pool = b.kp_n_pool;
    let n_new_g = b.kp_n_new;
    var in_ub: u64 = 0;
    for bits in seqs { in_ub |= bits; }
    let sentinel = n_kv as i32;
    // a cell of this ubatch, for the padded pools' pooled row
    var dummy_cell: i64 = 0;
    {
        let s = ctz(seqs[0]);
        let a = kp_seq_lo[s];
        var found = false;
        for j in kp_seq_n[s] { if kp_pos[a + j] == pos[0] { dummy_cell = kp_seq_row0[s] + kp_cell[a + j]; found = true; break; } }
        assert(found);
    }
    var pcell: i32[>..] = [];
    var pidx: i32[>..] = [];
    var nidx: i32[>..] = [];
    var nrep: i64[>..] = [];
    var npos: i32[>..] = [];
    var pool_end: i64[>..] = [];
    var seq_pool_start: i64[..64] = [];
    let n_cells = n_stream * c.n_ctx_seq;
    var is_rep: bool[>..] = [];
    if n_new_g > kp_n_new { for i in n_cells { is_rep.push(false); } }
    var ip_all = 0;
    for s in 64 {
        seq_pool_start.push(pool_end.len);
        let a = kp_seq_lo[s];
        for pi in kp_pool_n[s] {
            let j = kp_pools[kp_pool_lo[s] + pi];
            let rep = kp_seq_row0[s] + kp_cell[a + j + kpool - 1];
            if is_rep.len > 0 { is_rep[rep] = true; }
            if kp_is_new[ip_all] {
                for q in kpool { nidx.push((kp_seq_row0[s] + kp_cell[a + j + q]) as i32); }
                nrep.push(rep);
                npos.push(kp_pos[a + j] as i32);     // its first member's position, x and y as the cells keep them
            }
            ip_all++;
            guard in_ub & (1 << s) != 0 else { continue; }
            assert(pool_end.len + 1 < n_pool);
            pcell.push(rep as i32);
            for q in kpool { pidx.push(kp_cell[a + j + q] as i32); }
            pool_end.push(kp_pos[a + j + kpool - 1]);
        }
    }
    // the padded new entries: cells no pool reads its pooled row from, one each
    var pad_cell: i64 = 0;
    for i in kp_n_new..n_new_g {
        while pad_cell < n_cells && is_rep[pad_cell] { pad_cell++; }
        assert(pad_cell < n_cells);
        for q in kpool { nidx.push(pad_cell as i32); }
        nrep.push(pad_cell);
        npos.push(0);
        pad_cell++;
    }
    for ip in pool_end.len..n_pool {
        pcell.push(dummy_cell as i32);
        for q in kpool { pidx.push(sentinel); }
    }
    // a pool is visible when it is of the token's sequence and ends at or before it
    var mask: f32[>..] = [];
    for i in n_tokens {
        let s = ctz(seqs[i]);
        let p = pos[i];
        let r = mask.len;
        for q in n_pool { mask.push(-1.0 / 0.0); }
        let p0 = seq_pool_start[s];
        let n_s = if in_ub & (1 << s) != 0 { kp_pool_n[s] } else { 0 };
        var nv = 0;
        if m.hp.indexer_kpool_by_order {
            nv = min(n_s, (kp_rank(s, p, kp_tok_cell[i]) + 1) / kpool);
        } else {
            for q in n_s { if pool_end[p0 + q] <= p { nv++; } else { break; } }
        }
        for q in nv { mask[r + p0 + q] = 0.0; }
    }
    // the incomplete tail's cells, the sentinel where there is none
    var tidx: i32[>..] = [];
    for i in n_tokens {
        let s = ctz(seqs[i]);
        let p = pos[i];
        let a = kp_seq_lo[s];
        let rank = if m.hp.indexer_kpool_by_order { kp_rank(s, p, kp_tok_cell[i]) } else { -1 };
        let n_tail = if m.hp.indexer_kpool_by_order { (rank + 1) % kpool } else { (p - kp_seq_min[s] + 1) % kpool };
        for q in kpool - 1 {
            var cell = sentinel;
            if q < n_tail && m.hp.indexer_kpool_by_order {
                cell = kp_cell[a + rank - q] as i32;
            } else if q < n_tail {
                let pt = p - q;
                for j in kp_seq_n[s] { if kp_pos[a + j] == pt { cell = kp_cell[a + j] as i32; break; } }
            }
            tidx.push(cell);
        }
    }
    ggml::backend_set_i32(b.inp.kp_pool_cells, pcell);
    ggml::backend_set_i32(b.inp.kp_pool_idxs, pidx);
    ggml::backend_set_f16(b.inp.kp_pool_mask, mask);
    ggml::backend_set_i32(b.inp.kp_tail_idxs, tidx);
    ggml::backend_set_i32(b.inp.kp_new_pool_idxs, nidx);
    ggml::backend_set_i64(b.inp.kp_new_pool_rep, nrep);
    if b.inp.kp_new_pool_pos.p != 0 {
        // [first, y, x, first], section after section
        var pos4: i32[>..] = [];
        for d in 4 { for x in npos { pos4.push(x); } }
        ggml::backend_set_i32(b.inp.kp_new_pool_pos, pos4);
    }
}

// glm5-next's build_kpool_select: the indexer's per-token key and gate into
// its cache, the pools this ubatch completes pooled (a softmax over the
// gate plus a position embedding) into their last member's row, the top
// pools by the lightning indexer, and the mask keeping their cells and the
// incomplete tail ([n_kv, n_tokens], the fused top-k mask)
fn build_kpool_select(b: Build&, m: model::Model&, c: Context&, ly: model::Layer, cur: ggml::Tensor, qr: ggml::Tensor, il: i64) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_tokens = b.n_tokens;
    let n_ih = hp.indexer_n_head as i64;
    let n_idx = hp.indexer_head_size as i64;
    let kpool = hp.indexer_kpool as i64;
    let n_pool = b.kp_n_pool;
    let n_new = b.kp_n_new;
    var iq = mm(b, ly.indexer_attn_q_b, qr);
    iq = ggml::reshape_3d(ctx, iq, n_idx, n_ih, n_tokens);
    var ik = mm(b, ly.indexer_attn_k, cur);
    ik = build_norm_ln(b, m, ik, ly.indexer_k_norm, ly.indexer_k_norm_b, il);
    let ig = mm(b, ly.indexer_kpool_gate, cur);
    // the cache's rows: key | gate | pooled
    let pzero = ggml::fill(ctx, ggml::new_tensor_2d(ctx, ggml::TYPE_F32, n_idx, n_tokens), 0.0);
    var packed = ggml::concat(ctx, ggml::concat(ctx, ik, ig, 0), pzero, 0);
    packed = ggml::reshape_3d(ctx, packed, 3 * n_idx, 1, n_tokens);
    let cache = c.k_lid[il];
    let rows_in = ggml::view_2d(ctx, packed, 3 * n_idx, n_tokens, ggml::nb(packed, 2), 0);
    let dst = if n_stream > 1 { ggml::reshape_2d(ctx, cache, ggml::ne(cache, 0), ggml::ne(cache, 1)) } else { cache };
    ggml::build_forward_expand(b.gf, ggml::set_rows(ctx, dst, rows_in, b.inp.kv_idxs));
    // kpool_access: the key | gate part of every cell's row, and its pooled part
    let n_cells = ggml::ne(cache, 1);
    let tc = ggml::tensor_type(cache);
    let key_gate = ggml::view_2d(ctx, cache, 2 * n_idx, n_cells, ggml::nb(cache, 1), 0);
    let pooled_all = ggml::view_2d(ctx, cache, n_idx, n_cells, ggml::nb(cache, 1), ggml::row_size(tc, 2 * n_idx));
    // the pools this ubatch completes (a dummy when none)
    var rows = ggml::get_rows(ctx, key_gate, b.inp.kp_new_pool_idxs);
    rows = ggml::reshape_3d(ctx, rows, 2 * n_idx, kpool, n_new);
    var pk = ggml::view_3d(ctx, rows, n_idx, kpool, n_new, ggml::nb(rows, 1), ggml::nb(rows, 2), 0);
    let pg = ggml::view_3d(ctx, rows, n_idx, kpool, n_new, ggml::nb(rows, 1), ggml::nb(rows, 2), ggml::row_size(ggml::tensor_type(rows), n_idx));
    var logits = ggml::add(ctx, pg, ly.indexer_kpool_ape);
    logits = ggml::cont(ctx, ggml::permute(ctx, logits, 1, 0, 2, 3));
    var probs = ggml::soft_max(ctx, ggml::reshape_2d(ctx, logits, kpool, n_idx * n_new));
    probs = ggml::reshape_3d(ctx, probs, kpool, n_idx, n_new);
    pk = ggml::cont(ctx, ggml::permute(ctx, pk, 1, 0, 2, 3));
    var pooled_new = ggml::sum_rows(ctx, ggml::mul(ctx, probs, pk));
    pooled_new = ggml::reshape_2d(ctx, pooled_new, n_idx, n_new);
    ggml::build_forward_expand(b.gf, ggml::set_rows(ctx, pooled_all, pooled_new, b.inp.kp_new_pool_rep));
    var pooled = ggml::get_rows(ctx, pooled_all, b.inp.kp_pool_cells);
    pooled = ggml::reshape_3d(ctx, pooled, n_idx, 1, n_pool);
    // the pools' scores, the top ones
    var weights = mm(b, ly.indexer_proj, cur);
    let n_w: f32 = n_idx * n_ih;
    weights = ggml::scale(ctx, weights, 1.0 / sqrt(n_w));
    let score = ggml::lightning_indexer(ctx, iq, pooled, weights, b.inp.kp_pool_mask);
    let n_top_pool = min(n_pool, hp.indexer_top_k / kpool);
    let top_k = ggml::top_k(ctx, score, n_top_pool as i32);
    let tail = if hp.indexer_kpool_select_tail { b.inp.kp_tail_idxs } else { ggml::NONE };
    let keep = ggml::fill(ctx, ggml::new_tensor_1d(ctx, ggml::TYPE_F16, b.n_kv), 0.0);
    return ggml::top_k_mask(ctx, keep, top_k, score, b.inp.kp_pool_idxs, tail);
}

// models/glm5-next.cpp: kimi delta attention layers (an output gate from
// two products) and nope MLA ones attending to the cells a k-pool DSA
// indexer keeps, inside mHC streams; dense layers then DeepSeek's experts;
// the output the streams' mean.
fn build_glm5_next(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_tokens = b.n_tokens;
    let n_embd = hp.n_embd as i64;
    let hc = hp.hc_mult as i64;
    let kpool = hp.indexer_kpool as i64;
    let n_embd_head_k_mla = hp.n_embd_head_k_mla as i64;
    let kv_lora_rank = hp.n_lora_kv as i64;
    let n_nope = n_embd_head_k_mla - hp.n_rot;
    assert(hp.n_rot == 0);
    let kq_scale: f32 = 1.0 / sqrt(n_embd_head_k_mla as f32);

    // the k-pool indexer's inputs
    let n_pool = b.kp_n_pool;
    b.inp.kp_pool_cells = ggml::new_tensor_1d(ctx, ggml::TYPE_I32, n_pool);
    b.inp.kp_pool_idxs = ggml::new_tensor_2d(ctx, ggml::TYPE_I32, kpool, n_pool);
    b.inp.kp_pool_mask = ggml::new_tensor_2d(ctx, ggml::TYPE_F16, n_pool, n_tokens);
    b.inp.kp_tail_idxs = ggml::new_tensor_2d(ctx, ggml::TYPE_I32, kpool - 1, n_tokens);
    ggml::set_input(b.inp.kp_pool_cells);
    ggml::set_input(b.inp.kp_pool_idxs);
    ggml::set_input(b.inp.kp_pool_mask);
    ggml::set_input(b.inp.kp_tail_idxs);
    ggml::build_forward_expand(b.gf, b.inp.kp_pool_cells);
    ggml::build_forward_expand(b.gf, b.inp.kp_pool_idxs);
    ggml::build_forward_expand(b.gf, b.inp.kp_pool_mask);
    ggml::build_forward_expand(b.gf, b.inp.kp_tail_idxs);
    let n_top_pool = min(n_pool, hp.indexer_top_k / kpool);
    let n_sel = kpool * n_top_pool + (if hp.indexer_kpool_select_tail { kpool - 1 } else { 0 });
    b.inp.kp_new_pool_idxs = ggml::new_tensor_1d(ctx, ggml::TYPE_I32, kpool * b.kp_n_new);
    ggml::set_input(b.inp.kp_new_pool_idxs);
    b.inp.kp_new_pool_rep = ggml::new_tensor_1d(ctx, ggml::TYPE_I64, b.kp_n_new);
    ggml::set_input(b.inp.kp_new_pool_rep);

    let inp = inp_embd(b, m);
    var inpL = ggml::reshape_3d(ctx, inp, n_embd, 1, n_tokens);
    inpL = ggml::repeat_4d(ctx, inpL, n_embd, hc, n_tokens, 1);
    var prev_sel = ggml::NONE;
    for il in n_layer {
        let ly = m.layers[il];
        var residual = inpL;
        var post = ggml::NONE;
        var comb = ggml::NONE;
        var cur = dsv4_hc_pre(b, m, inpL, ly.hc_attn_fn, ly.hc_attn_scale, ly.hc_attn_base, post, comb, true);
        cur = build_norm_rms(b, m, cur, ly.attn_norm, il);
        ggml::build_forward_expand(b.gf, cur);
        if hp.is_recr[il] {
            cur = build_kda(b, m, c, ly, cur, il);
        } else {
            let n_head = hp.n_head[il] as i64;
            let qr = build_norm_rms(b, m, mm(b, ly.wq_a, cur), ly.attn_q_a_norm, il);
            let q = ggml::reshape_3d(ctx, mm(b, ly.wq_b, qr), n_nope, n_head, n_tokens);
            var kv_cmpr = build_norm_rms(b, m, mm(b, ly.wkv_a_mqa, cur), ly.attn_kv_a_norm, il);
            kv_cmpr = ggml::reshape_3d(ctx, kv_cmpr, kv_lora_rank, 1, n_tokens);
            var q_absorbed = mm(b, ly.wk_b, ggml::permute(ctx, q, 0, 2, 1, 3));
            q_absorbed = ggml::permute(ctx, q_absorbed, 0, 2, 1, 3);
            var sel = prev_sel;
            if hp.indexer_full[il] {
                sel = build_kpool_select(b, m, c, ly, cur, qr, il);
                // the selection in place of the mask, split into the streams of the cache's view
                sel = ggml::reshape_4d(ctx, sel, ggml::ne(sel, 0), ggml::ne(sel, 1) / b.n_stream, 1, b.n_stream);
            }
            assert(sel.p != 0);
            prev_sel = sel;
            let o = build_kqv(b, m, c, il, q_absorbed, kv_cmpr, kv_cmpr, kq_scale, ggml::NONE, ggml::NONE, ly.wv_b, sel, n_sel);
            cur = mm(b, ly.wo, o);
        }
        inpL = ggml::dsv4_hc_post(ctx, cur, residual, post, comb);
        residual = inpL;
        cur = dsv4_hc_pre(b, m, inpL, ly.hc_ffn_fn, ly.hc_ffn_scale, ly.hc_ffn_base, post, comb, true);
        cur = build_norm_rms(b, m, cur, ly.ffn_norm, il);
        if il < hp.n_layer_dense_lead {
            cur = build_ffn_swiglu(b, ly, cur, hp.swiglu_clamp_shexp[il]);
        } else {
            let moe_out = build_moe_ffn(b, m, ly, cur, Ffn.Silu, hp.expert_weights_norm, hp.expert_weights_scale,
                                        hp.expert_gating_func, ggml::NONE, ggml::NONE, -1, -1, il);
            let shexp = build_ffn_swiglu(b, model::Layer { ffn_up: ly.ffn_up_shexp, ffn_gate: ly.ffn_gate_shexp, ffn_down: ly.ffn_down_shexp, .. },
                                         cur, hp.swiglu_clamp_shexp[il]);
            cur = ggml::add(ctx, moe_out, shexp);
        }
        inpL = l_out(b, ggml::dsv4_hc_post(ctx, cur, residual, post, comb), il);
    }
    // the output tokens, then the streams' mean
    var flat = ggml::reshape_2d(ctx, inpL, n_embd * hc, n_tokens);
    flat = ggml::get_rows(ctx, flat, b.inp.out_ids);
    inpL = ggml::reshape_3d(ctx, flat, n_embd, hc, ggml::ne(flat, 1));
    var acc = ggml::view_2d(ctx, inpL, n_embd, ggml::ne(inpL, 2), ggml::nb(inpL, 2), 0);
    for s in 1..hc { acc = ggml::add(ctx, acc, ggml::view_2d(ctx, inpL, n_embd, ggml::ne(inpL, 2), ggml::nb(inpL, 2), s * ggml::nb(inpL, 1))); }
    let hc_f: f32 = hc;
    var cur = ggml::scale(ctx, acc, 1.0 / hc_f);
    cur = build_norm_rms(b, m, cur, m.output_norm, -1);
    return lm_head(b, m, cur);
}

// The token of each cell (llama_kv_cell_ext's tok), for the PLE n-gram
// hash: those of the base caches, in cell_pos's order.
var cell_tok: i32[>..] = [];
// Each cell's 2D position under M-RoPE (llama_kv_cell_ext's x and y): an
// image token's column and row, a token's own position; 0 without M-RoPE.
var cell_x: i64[>..] = [];
var cell_y: i64[>..] = [];

// the token PLE hashes for an embedding: the image token, or EOS (ple_embd_token)
fn ple_embd_token(m: model::Model&) -> i32 {
    return (if m.hp.ple_image_token_id != 0 { m.hp.ple_image_token_id } else { m.hp.ple_eos_token_id }) as i32;
}

// the token of sequence bit's cell nearest at or before position p in cache k, -1 none (seq_pos_tok_le)
fn ple_tok_le(k: i64, bit: u64, p: i64) -> i64 {
    let lo = caches[k].lo;
    var best = -1;
    var best_pos = -1;
    for j in caches[k].size {
        let q = cell_pos[lo + j];
        guard q >= 0 && q <= p && cell_seqs[lo + j] & bit != 0 else { continue; }
        if q >= best_pos { best_pos = q; best = j; }
    }
    return if best >= 0 { cell_tok[lo + best] } else { -1 };
}

// llm_graph_input_qwen4exp_ple::set_input: each token's rows of the PLE
// table, by the hash of its n-grams (llama_kv_cache::get_prev_tokens gives
// the tokens before it, an EOS cutting the window)
fn set_ple_inputs(b: Build&, m: model::Model&, tokens: const i32[:], pos: const i64[:], seqs: const u64[:]) {
    let hp .= m.hp;
    let n_gram = hp.ple_ngram_size as i64;
    let n_heads = hp.ple_n_heads;
    let per_gram = hp.ple_heads_per_ngram as i64;
    let eos = hp.ple_eos_token_id as i64;
    let n_prev = n_gram - 1;
    // the preceding tokens would be ambiguous
    for bits in seqs {
        guard popcount(bits) == 1 else { abort("PLE n-gram embeddings do not support tokens shared by multiple sequences"); }
    }
    var idx: i32[>..] = [];
    for i in pos.len {
        let s = ctz(seqs[i]);
        let bit: u64 = 1 << s;
        let k = base_cache(s);
        var ctx: i64[..16] = [];
        ctx.push(if tokens.len > 0 { tokens[i] } else { ple_embd_token(m) });
        var cut = false;
        for d in 1..n_gram {
            let p = pos[i] - d;
            let t = if cut || p < 0 { -1 } else { ple_tok_le(k, bit, p) };
            cut = cut || t < 0 || t == eos;
            ctx.push(if cut { eos } else { t });
        }
        let r0 = idx.len;
        for h in n_heads { idx.push(0); }
        for n in 2..n_gram + 1 {
            var mixed: u64 = (ctx[0] as u64) * hp.ple_mult[0];
            for j in 1..n { mixed = mixed ^ ((ctx[j] as u64) * hp.ple_mult[j]); }
            let base = (n - 2) * per_gram;
            for g in per_gram {
                let h = base + g;
                idx[r0 + h] = (mixed % hp.ple_head_vocab[h] + hp.ple_head_off[h]) as i32;
            }
        }
    }
    ggml::backend_set_i32(b.inp.ple_rows, idx);
}

// qwen4exp's build_hc_mix: the streams' grouped RMS norm, a low-rank gate
// per element, the gated streams' mean (fused unless il < 0), and the
// scatter weights' logits (inject) for build_hc_combine
fn q4_hc_mix(b: Build&, m: model::Model&, x: ggml::Tensor, w_norm: ggml::Tensor, w_down: ggml::Tensor, w_up: ggml::Tensor,
             w_inject: ggml::Tensor, inject: ggml::Tensor&, il: i64) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let hc = hp.hc_mult as i64;
    let n_embd = hp.n_embd as i64;
    let nt = ggml::ne(x, 2);
    let hc_f: f32 = hc;
    var xn = ggml::mul(ctx, ggml::rms_norm(ctx, x, hp.f_norm_rms_eps), w_norm);
    xn = ggml::reshape_2d(ctx, xn, hc * n_embd, nt);
    var lo = ggml::scale(ctx, mm(b, w_down, xn), 1.0 / hc_f);
    lo = ggml::silu(ctx, lo);
    let gate = mm(b, w_up, lo);
    var mixed = ggml::NONE;
    if il >= 0 {
        mixed = ggml::dsv4_hc_pre_gated(ctx, ggml::reshape_3d(ctx, xn, n_embd, hc, nt), ggml::reshape_3d(ctx, gate, n_embd, hc, nt), 1.0 / hc_f);
    } else {
        var gated = ggml::mul(ctx, xn, ggml::sigmoid(ctx, gate));
        gated = ggml::reshape_3d(ctx, gated, n_embd, hc, nt);
        let tg = ggml::tensor_type(gated);
        mixed = ggml::cont(ctx, ggml::view_2d(ctx, gated, n_embd, nt, ggml::row_size(tg, n_embd) * hc, 0));
        for s in 1..hc {
            mixed = ggml::add(ctx, mixed, ggml::view_2d(ctx, gated, n_embd, nt, ggml::row_size(tg, n_embd) * hc, ggml::row_size(tg, n_embd) * s));
        }
        mixed = ggml::scale(ctx, mixed, 1.0 / hc_f);
    }
    inject = if w_inject.p != 0 { ggml::scale(ctx, mm(b, w_inject, xn), 1.0 / hc_f) } else { ggml::NONE };
    return mixed;
}

// qwen4exp's build_hc_combine: each stream plus the block's output by its
// weight, 2 sigmoid(inject) (fused, the identity comb)
fn q4_hc_combine(b: Build&, residual: ggml::Tensor, block_out: ggml::Tensor, inject: ggml::Tensor) -> ggml::Tensor {
    let w = ggml::scale(b.ctx, ggml::sigmoid(b.ctx, inject), 2.0);
    return ggml::dsv4_hc_post(b.ctx, block_out, residual, w, ggml::NONE);
}

// qwen4exp's build_qsa_sel: the indexer's raw keys into its cache, the
// blocks this ubatch completes pooled (their mean, normed, rotated to the
// first member), the top blocks by the lightning indexer (every head
// weighed 1/sqrt(head_dim)) and the mask keeping their cells and the tail
extern fn qsa_top_k_rows(ctx: ggml::Ctx, top_k: ggml::Tensor, score: ggml::Tensor, blocks: ggml::Tensor, extra: ggml::Tensor,
                         n_kv: i64, n_res: i64, n_group: i64, ty: i64) -> ggml::Tensor = "lg_qsa_top_k_rows";

// The cells QSA keeps: the mask over the cells, or with lists (b.kp_n_group > 0)
// the mask of each token over its group's list, and the lists (else NONE).
fn build_qsa_sel(b: Build&, m: model::Model&, c: Context&, ly: model::Layer, cur: ggml::Tensor, il: i64, n_sel: i64) -> ggml::Tensor, ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_tokens = b.n_tokens;
    let idx_dim = hp.indexer_head_size as i64;
    let n_idx_h = hp.indexer_n_head as i64;
    let kpool = hp.indexer_kpool as i64;
    let n_pool = b.kp_n_pool;
    let n_new = b.kp_n_new;
    let k_raw = mm(b, ly.indexer_attn_k, cur);
    let pzero = ggml::fill(ctx, ggml::new_tensor_2d(ctx, ggml::TYPE_F32, idx_dim, n_tokens), 0.0);
    let packed = ggml::reshape_3d(ctx, ggml::concat(ctx, k_raw, pzero, 0), 2 * idx_dim, 1, n_tokens);
    let cache = c.k_lid[il];
    let rows_in = ggml::view_2d(ctx, packed, 2 * idx_dim, n_tokens, ggml::nb(packed, 2), 0);
    let dst = if n_stream > 1 { ggml::reshape_2d(ctx, cache, ggml::ne(cache, 0), ggml::ne(cache, 1)) } else { cache };
    ggml::build_forward_expand(b.gf, ggml::set_rows(ctx, dst, rows_in, b.inp.kv_idxs));
    let n_cells = ggml::ne(cache, 1);
    let tc = ggml::tensor_type(cache);
    let key = ggml::view_2d(ctx, cache, idx_dim, n_cells, ggml::nb(cache, 1), 0);
    let pooled_all = ggml::view_2d(ctx, cache, idx_dim, n_cells, ggml::nb(cache, 1), ggml::row_size(tc, idx_dim));
    var rows = ggml::get_rows(ctx, key, b.inp.kp_new_pool_idxs);
    rows = ggml::reshape_3d(ctx, rows, idx_dim, kpool, n_new);
    var pooled_new = ggml::NONE;
    for i in kpool {
        let slice = ggml::view_2d(ctx, rows, idx_dim, n_new, ggml::nb(rows, 2), i * ggml::nb(rows, 1));
        pooled_new = if pooled_new.p != 0 { ggml::add(ctx, pooled_new, slice) } else { ggml::cont(ctx, slice) };
    }
    let kpool_f: f32 = kpool;
    pooled_new = ggml::scale(ctx, pooled_new, 1.0 / kpool_f);
    pooled_new = build_norm_rms(b, m, pooled_new, ly.indexer_k_norm, il);
    pooled_new = ggml::reshape_3d(ctx, pooled_new, idx_dim, 1, n_new);
    pooled_new = ggml::rope_multi(ctx, pooled_new, b.inp.kp_new_pool_pos, ggml::NONE, hp.n_rot as i32, hp.rope_sections, hp.rope_type,
                                  b.cp.n_ctx_orig as i32, b.cp.freq_base, b.cp.freq_scale, b.cp.ext_factor,
                                  b.cp.attn_factor, b.cp.beta_fast, b.cp.beta_slow);
    pooled_new = ggml::reshape_2d(ctx, pooled_new, idx_dim, n_new);
    ggml::build_forward_expand(b.gf, ggml::set_rows(ctx, pooled_all, pooled_new, b.inp.kp_new_pool_rep));
    var pooled = ggml::get_rows(ctx, pooled_all, b.inp.kp_pool_cells);
    pooled = ggml::reshape_3d(ctx, pooled, idx_dim, 1, n_pool);
    var q = mm(b, ly.indexer_attn_q_b, cur);
    q = ggml::reshape_3d(ctx, q, idx_dim, n_idx_h, n_tokens);
    q = build_norm_rms(b, m, q, ly.indexer_q_norm, il);
    q = rope_multi(b, m, q);
    let idx_f: f32 = idx_dim;
    let weights = ggml::fill(ctx, ggml::new_tensor_2d(ctx, ggml::TYPE_F32, n_idx_h, n_tokens), 1.0 / sqrt(idx_f));
    let score = ggml::lightning_indexer(ctx, q, pooled, weights, b.inp.kp_pool_mask);
    let n_top_pool = min(n_pool, hp.indexer_top_k / kpool);
    let top_k = ggml::top_k(ctx, score, n_top_pool as i32);
    if b.kp_n_group > 0 {
        // the lists in whole flash attention tiles: n_group times one token's selection (n_sel_rows)
        let n_group = b.kp_n_group;
        let n_res = n_group * pad_to(n_sel, 256);
        let sel_rows = qsa_top_k_rows(ctx, top_k, score, b.inp.kp_pool_idxs, b.inp.kp_tail_idxs, b.n_kv, n_res, n_group, ggml::TYPE_I32);
        let sel = qsa_top_k_rows(ctx, top_k, score, b.inp.kp_pool_idxs, b.inp.kp_tail_idxs, b.n_kv, n_res, n_group, ggml::TYPE_F16);
        return sel, sel_rows;
    }
    let keep = ggml::fill(ctx, ggml::new_tensor_1d(ctx, ggml::TYPE_F16, b.n_kv), 0.0);
    return ggml::top_k_mask(ctx, keep, top_k, score, b.inp.kp_pool_idxs, b.inp.kp_tail_idxs), ggml::NONE;
}

// qwen4exp's build_ple: the n-gram embedding's value gated per stream by
// the signed square root of a normed key's dot product with the streams,
// plus a causal depthwise convolution (dilated by the n-gram size) of the
// gated value over its history in the layer's PLE row of the recurrent cache
fn build_ple(b: Build&, m: model::Model&, c: Context&, ly: model::Layer, emb: ggml::Tensor, hidden: ggml::Tensor, il: i64) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let hc = hp.hc_mult as i64;
    let n_embd = hp.n_embd as i64;
    let hc_dim = hc * n_embd;
    let n_tokens = b.n_tokens;
    let eps = hp.f_norm_rms_eps;
    var key = mm(b, ly.ple_key, emb);
    let value = mm(b, ly.ple_value, emb);
    key = ggml::mul(ctx, ggml::rms_norm(ctx, ggml::reshape_3d(ctx, key, n_embd, hc, n_tokens), eps), ly.ple_norm_key);
    let query = ggml::mul(ctx, ggml::rms_norm(ctx, ggml::reshape_3d(ctx, hidden, n_embd, hc, n_tokens), eps), ly.ple_norm_query);
    var s = ggml::sum_rows(ctx, ggml::mul(ctx, key, query));
    let n_embd_f: f32 = n_embd;
    s = ggml::scale(ctx, s, 1.0 / sqrt(n_embd_f));
    let mag = ggml::sqrt(ctx, ggml::clamp(ctx, ggml::abs(ctx, s), 1e-6, 1.0 / 0.0));
    let gate = ggml::sigmoid(ctx, ggml::mul(ctx, ggml::sgn(ctx, s), mag));
    var v3 = ggml::reshape_3d(ctx, value, n_embd, 1, n_tokens);
    v3 = ggml::repeat_4d(ctx, v3, n_embd, hc, n_tokens, 1);
    let gated = ggml::mul(ctx, v3, gate);
    var normalized = ggml::mul(ctx, ggml::rms_norm(ctx, ggml::reshape_3d(ctx, ggml::reshape_2d(ctx, gated, hc_dim, n_tokens), n_embd, hc, n_tokens), eps),
                               ly.ple_norm_conv);
    normalized = ggml::reshape_2d(ctx, normalized, hc_dim, n_tokens);
    let kern = hp.ple_conv_kernel as i64;
    let dil = hp.ple_ngram_size as i64;
    let hist = (kern - 1) * dil;
    // build_conv_state_at: the history, this ubatch's columns after it, the last hist back
    // the history is per sequence, so the input carries the sequence axis too
    let n_seqs = b.n_seqs;
    let n_seq_tokens = n_tokens / n_seqs;
    let states_all = c.p[il];
    var state = build_rs(b, states_all, hist * hc_dim);
    state = ggml::reshape_3d(ctx, state, hist, hc_dim, n_seqs);
    let padded = ggml::concat(ctx, state, ggml::transpose(ctx, ggml::reshape_3d(ctx, normalized, hc_dim, n_seq_tokens, n_seqs)), 0);
    conv_state_store(b, states_all, padded, hist, 0);
    var conv_out = ggml::NONE;
    if c.fused_conv_2d_dw {
        // the direct depthwise conv: each channel an image of one row
        let img = ggml::reshape_4d(ctx, padded, ggml::ne(padded, 0), 1, hc_dim, n_seqs);
        let knl = ggml::reshape_4d(ctx, ly.ple_conv1d, kern, 1, 1, hc_dim);
        let y = ggml::conv_2d_dw_direct(ctx, knl, img, 1, 1, 0, 0, dil as i32, 1);
        dw_nodes.push(y);
        dw_layers.push(il);
        // [n_seq_tokens, hc_dim, n_seqs] -> [hc_dim, n_seq_tokens, n_seqs]
        conv_out = ggml::cont(ctx, ggml::transpose(ctx, ggml::reshape_3d(ctx, y, n_seq_tokens, hc_dim, n_seqs)));
    } else {
        // a device without the dilated depthwise conv: im2col and a product
        let padded2 = ggml::reshape_3d(ctx, padded, ggml::ne(padded, 0), 1, hc_dim * n_seqs);
        let kshape = ggml::new_tensor_2d(ctx, ggml::TYPE_F32, kern, 1);
        let im = ggml::im2col(ctx, kshape, padded2, 1, 0, 0, 0, dil as i32, 0, false, ggml::TYPE_F32);
        let x = ggml::reshape_4d(ctx, im, kern, n_seq_tokens, hc_dim, n_seqs);
        var y = ggml::mul_mat(ctx, ly.ple_conv1d, x);
        y = ggml::cont(ctx, ggml::permute(ctx, y, 2, 1, 0, 3));
        conv_out = ggml::reshape_3d(ctx, y, hc_dim, n_seq_tokens, n_seqs);
    }
    conv_out = ggml::silu(ctx, conv_out);
    conv_out = ggml::reshape_3d(ctx, conv_out, n_embd, hc, n_tokens);
    return ggml::add(ctx, hidden, ggml::add(ctx, gated, conv_out));
}

// models/qwen4exp.cpp: hc parallel residual streams mixed by low-rank
// gates in place of the norms, PLE n-gram embeddings into a linear layer,
// gated delta nets (a sigmoid output gate) and qwen35's gated attention
// over the cells QSA keeps; experts and a gated shared one; the final
// mixer as the output norm.
fn build_qwen4exp(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_tokens = b.n_tokens;
    let n_embd = hp.n_embd as i64;
    let hc = hp.hc_mult as i64;
    let kpool = hp.indexer_kpool as i64;

    var ple_emb = ggml::NONE;
    if hp.ple_n_heads > 0 {
        b.inp.ple_rows = ggml::new_tensor_1d(ctx, ggml::TYPE_I32, hp.ple_n_heads * n_tokens);
        ggml::set_input(b.inp.ple_rows);
        ple_emb = ggml::get_rows(ctx, m.per_layer_tok_embd, b.inp.ple_rows);
        if m.per_layer_tok_embd_s.p != 0 { ple_emb = ggml::scale(ctx, ple_emb, m.per_layer_tok_embd_scale); }
        ple_emb = ggml::reshape_2d(ctx, ple_emb, hp.n_embd_per_layer * hp.ple_n_heads, n_tokens);
        ggml::build_forward_expand(b.gf, ple_emb);
    }
    let inpL = inp_embd(b, m);
    ggml::build_forward_expand(b.gf, inpL);
    // the k-pool's inputs, shared by the QSA layers
    var n_sel: i64 = -1;
    if kpool > 0 {
        let n_pool = b.kp_n_pool;
        b.inp.kp_pool_cells = ggml::new_tensor_1d(ctx, ggml::TYPE_I32, n_pool);
        b.inp.kp_pool_idxs = ggml::new_tensor_2d(ctx, ggml::TYPE_I32, kpool, n_pool);
        b.inp.kp_pool_mask = ggml::new_tensor_2d(ctx, ggml::TYPE_F16, n_pool, n_tokens);
        b.inp.kp_tail_idxs = ggml::new_tensor_2d(ctx, ggml::TYPE_I32, kpool - 1, n_tokens);
        ggml::set_input(b.inp.kp_pool_cells);
        ggml::set_input(b.inp.kp_pool_idxs);
        ggml::set_input(b.inp.kp_pool_mask);
        ggml::set_input(b.inp.kp_tail_idxs);
        ggml::build_forward_expand(b.gf, b.inp.kp_pool_cells);
        ggml::build_forward_expand(b.gf, b.inp.kp_pool_idxs);
        ggml::build_forward_expand(b.gf, b.inp.kp_pool_mask);
        ggml::build_forward_expand(b.gf, b.inp.kp_tail_idxs);
        n_sel = kpool * min(n_pool, hp.indexer_top_k / kpool) + kpool - 1;
        b.inp.kp_new_pool_idxs = ggml::new_tensor_1d(ctx, ggml::TYPE_I32, kpool * b.kp_n_new);
        ggml::set_input(b.inp.kp_new_pool_idxs);
        b.inp.kp_new_pool_rep = ggml::new_tensor_1d(ctx, ggml::TYPE_I64, b.kp_n_new);
        ggml::set_input(b.inp.kp_new_pool_rep);
        b.inp.kp_new_pool_pos = ggml::new_tensor_1d(ctx, ggml::TYPE_I32, 4 * b.kp_n_new);
        ggml::set_input(b.inp.kp_new_pool_pos);
    }
    var res_hc = ggml::repeat_4d(ctx, ggml::reshape_3d(ctx, inpL, n_embd, 1, n_tokens), n_embd, hc, n_tokens, 1);
    ggml::build_forward_expand(b.gf, res_hc);
    for il in n_layer {
        let ly = m.layers[il];
        if hp.is_ple[il] { res_hc = build_ple(b, m, c, ly, ple_emb, res_hc, il); }
        var inject = ggml::NONE;
        var cur = q4_hc_mix(b, m, res_hc, ly.hc_attn_norm, ly.hc_attn_down, ly.hc_attn_up, ly.hc_attn_inject, inject, il);
        ggml::build_forward_expand(b.gf, cur);
        if hp.is_recr[il] {
            cur = build_gated_delta_net(b, m, c, ly, cur, il);
        } else {
            let qsa = kpool > 0 && hp.compress_ratios[il] > 0;
            var sel = ggml::NONE;
            var sel_rows = ggml::NONE;
            if qsa { sel, sel_rows = build_qsa_sel(b, m, c, ly, cur, il, n_sel); }
            var sel4 = ggml::NONE;
            if sel_rows.p != 0 {
                // one slice per group of tokens over the group's list of cells
                let n_groups = ggml::ne(sel_rows, 1);
                sel4 = ggml::reshape_4d(ctx, sel, ggml::ne(sel, 0), ggml::ne(sel, 1) / n_groups, 1, n_groups);
            } else if sel.p != 0 {
                sel4 = ggml::reshape_4d(ctx, sel, ggml::ne(sel, 0), ggml::ne(sel, 1) / b.n_stream, 1, b.n_stream);
            }
            cur = build_qwen35_attn(b, m, c, ly, cur, il, sel4, if qsa { n_sel } else { -1 }, sel_rows);
        }
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inject = ggml::get_rows(ctx, inject, b.inp.out_ids);
            var flat = ggml::reshape_2d(ctx, res_hc, n_embd * hc, ggml::ne(res_hc, 2));
            flat = ggml::get_rows(ctx, flat, b.inp.out_ids);
            res_hc = ggml::reshape_3d(ctx, flat, n_embd, hc, ggml::ne(flat, 1));
        }
        res_hc = q4_hc_combine(b, res_hc, cur, inject);
        cur = q4_hc_mix(b, m, res_hc, ly.hc_ffn_norm, ly.hc_ffn_down, ly.hc_ffn_up, ly.hc_ffn_inject, inject, il);
        let moe_out = build_moe_ffn(b, m, ly, cur, Ffn.Silu, true, hp.expert_weights_scale, model::Gating.Softmax,
                                    ggml::NONE, ggml::NONE, -1, -1, il);
        if ly.ffn_up_shexp.p != 0 {
            var shexp = build_ffn_swiglu(b, model::Layer { ffn_up: ly.ffn_up_shexp, ffn_gate: ly.ffn_gate_shexp,
                                                           ffn_down: ly.ffn_down_shexp, .. }, cur);
            shexp = ggml::mul(ctx, shexp, ggml::sigmoid(ctx, mm(b, ly.ffn_gate_inp_shexp, cur)));
            cur = ggml::add(ctx, moe_out, shexp);
        } else {
            cur = moe_out;
        }
        res_hc = cvec_apply(b, q4_hc_combine(b, res_hc, cur, inject), il);
    }
    var none = ggml::NONE;
    let cur = q4_hc_mix(b, m, res_hc, m.hc_head_norm, m.hc_head_down, m.hc_head_up, ggml::NONE, none, -1);
    return lm_head(b, m, cur);
}

// llama_kv_cache_dsv4's compressed caches: a plan per ubatch for each of
// CSA (ratio 4, overlapping windows), HCA (ratio 128) and the indexer's
// (ratio 4, overlapping): the tokens' window positions, the blocks they
// complete (their cache rows, first positions and the state rows they
// read), the state rows each token's compressor values persist into, and
// how many blocks each token sees (dsv4_build_comp_plan, no rollback)
// A plan's lists are runs of the ds_* lists below, which the plans of a
// ubatch fill one after the other: where each run starts, and its length,
// in the order of the lists. (Not a struct of lists: a worker thread can
// copy only flat globals.)
struct DsPlan { n_kv: i64 = 0, at: i64[7] = [0; 7], len: i64[7] = [0; 7] }
var ds_csa = DsPlan { .. };
var ds_hca = DsPlan { .. };
var ds_lid = DsPlan { .. };
var ds_state_pos: i32[>..] = [];
var ds_n_visible: i32[>..] = [];
var ds_write_idxs: i64[>..] = [];
var ds_write_pos: i32[>..] = [];
var ds_read_idxs: i32[>..] = [];
var ds_persist_src: i32[>..] = [];
var ds_persist_dst: i32[>..] = [];

fn ds_state_pos_of(p: DsPlan) -> const i32[:] { ds_state_pos[p.at[0]..p.at[0] + p.len[0]] }
fn ds_n_visible_of(p: DsPlan) -> const i32[:] { ds_n_visible[p.at[1]..p.at[1] + p.len[1]] }
fn ds_write_idxs_of(p: DsPlan) -> const i64[:] { ds_write_idxs[p.at[2]..p.at[2] + p.len[2]] }
fn ds_write_pos_of(p: DsPlan) -> const i32[:] { ds_write_pos[p.at[3]..p.at[3] + p.len[3]] }
fn ds_read_idxs_of(p: DsPlan) -> const i32[:] { ds_read_idxs[p.at[4]..p.at[4] + p.len[4]] }
fn ds_persist_src_of(p: DsPlan) -> const i32[:] { ds_persist_src[p.at[5]..p.at[5] + p.len[5]] }
fn ds_persist_dst_of(p: DsPlan) -> const i32[:] { ds_persist_dst[p.at[6]..p.at[6] + p.len[6]] }

fn ds_clear() {
    ds_state_pos.clear();
    ds_n_visible.clear();
    ds_write_idxs.clear();
    ds_write_pos.clear();
    ds_read_idxs.clear();
    ds_persist_src.clear();
    ds_persist_dst.clear();
}

// A plan's lists, made by its builder, after those of the plans before it.
fn ds_keep(p: DsPlan&, state_pos: const i32[:], n_visible: const i32[:], write_idxs: const i64[:], write_pos: const i32[:],
           read_idxs: const i32[:], persist_src: const i32[:], persist_dst: const i32[:]) {
    p.at = [ds_state_pos.len, ds_n_visible.len, ds_write_idxs.len, ds_write_pos.len, ds_read_idxs.len,
            ds_persist_src.len, ds_persist_dst.len];
    p.len = [state_pos.len, n_visible.len, write_idxs.len, write_pos.len, read_idxs.len, persist_src.len, persist_dst.len];
    ds_state_pos.append(state_pos);
    ds_n_visible.append(n_visible);
    ds_write_idxs.append(write_idxs);
    ds_write_pos.append(write_pos);
    ds_read_idxs.append(read_idxs);
    ds_persist_src.append(persist_src);
    ds_persist_dst.append(persist_dst);
}

fn ds_plan(p: DsPlan&, ratio: i64, overlap: bool, pad_blocks: bool, state_size: i64, kv_size: i64, n_stream_c: i64,
           pos: const i64[:], seqs: const u64[:], n_tps: i64) {
    var state_pos: i32[>..] = [];
    var n_visible: i32[>..] = [];
    var write_idxs: i64[>..] = [];
    var write_pos: i32[>..] = [];
    var read_idxs: i32[>..] = [];
    var persist_src: i32[>..] = [];
    var persist_dst: i32[>..] = [];
    p.n_kv = 0;
    let n_tokens = pos.len;
    let state_rows = state_size * n_stream_c;
    for i in n_tokens { n_visible.push(0); }
    // a state row's source: the state's, this ubatch's row, or (before the first position) the zero row after them
    fn source_idx(seq: i64, q: i64) -> i32 {
        guard q >= 0 else { return (state_rows + n_tokens) as i32; }
        var found = -1;
        for i in n_tokens { if ctz(seqs[i]) == seq && pos[i] == q { found = i; } }
        if found >= 0 { return (state_rows + found) as i32; }
        let off = if n_stream_c > 1 { seq * state_size } else { 0 };
        return (off + q % state_size) as i32;
    }
    var pr_dst: i64[>..] = [];
    var pr_src: i64[>..] = [];
    var pr_pos: i64[>..] = [];
    var prev_reads: i32[>..] = [];
    var cur_reads: i32[>..] = [];
    var writes: i64[..64] = [];
    for s in 64 { writes.push(0); }
    for i in n_tokens {
        let q = pos[i];
        guard q >= 0 else { continue; }
        state_pos.push((q % ratio) as i32);
        let nv = (q + 1) / ratio;
        n_visible[i] = nv as i32;
        p.n_kv = max(p.n_kv, nv);
        let seq = ctz(seqs[i]);
        let off = if n_stream_c > 1 { seq * state_size } else { 0 };
        let state_idx = off + q % state_size;
        var k = -1;
        for j in pr_dst.len { if pr_dst[j] == state_idx { k = j; } }
        if k < 0 { pr_dst.push(state_idx); pr_src.push(i); pr_pos.push(q); }
        else if q > pr_pos[k] { pr_src[k] = i; pr_pos[k] = q; }
        guard (q + 1) % ratio == 0 else { continue; }
        let source_start = q + 1 - ratio;
        let cache_off = if n_stream_c > 1 { seq * kv_size } else { 0 };
        write_idxs.push(cache_off + q / ratio);
        write_pos.push(source_start as i32);
        writes[seq]++;
        if overlap {
            for j in ratio { prev_reads.push(source_idx(seq, source_start - ratio + j)); }
            for j in ratio { cur_reads.push(source_idx(seq, source_start + j)); }
        } else {
            for j in ratio { read_idxs.push(source_idx(seq, source_start + j)); }
        }
    }
    // a dummy block at the last cache row, masked: its source the token's own row
    fn dummy(seq: i64, i: i64) {
        let cache_off = if n_stream_c > 1 { seq * kv_size } else { 0 };
        let src = source_idx(seq, pos[i]);
        write_idxs.push(cache_off + kv_size - 1);
        write_pos.push(0);
        if overlap {
            for j in ratio { prev_reads.push(src); }
            for j in ratio { cur_reads.push(src); }
        } else {
            for j in ratio { read_idxs.push(src); }
        }
    }
    if pad_blocks && state_pos.len > 0 {
        // each sequence padded to the reserve plan's block count
        let n_blocks = (max(1, n_tps) + ratio - 1) / ratio;
        var in_ub: u64 = 0;
        for bits in seqs { in_ub |= bits; }
        for s in 64 {
            guard in_ub & (1 << s) != 0 else { continue; }
            guard writes[s] < n_blocks else { continue; }
            if writes[s] + 1 != n_blocks { abort("DSV4 CSA sequence positions are not contiguous"); }
            var i = 0;
            while i < n_tokens && (pos[i] < 0 || ctz(seqs[i]) != s) { i++; }
            dummy(s, i);
        }
    }
    if !pad_blocks && state_pos.len > 0 && write_idxs.len == 0 {
        // the compressor's ops kept in the graph when no block completes
        var i = 0;
        while i < n_tokens && pos[i] < 0 { i++; }
        let seq = ctz(seqs[i]);
        let cache_off = if n_stream_c > 1 { seq * kv_size } else { 0 };
        let src = source_idx(seq, pos[i]);
        write_idxs.push(cache_off + kv_size - 1);
        write_pos.push(0);
        for j in ratio { read_idxs.push(src); }
    }
    if overlap {
        for x in prev_reads { read_idxs.push(x); }
        for x in cur_reads { read_idxs.push(x); }
    }
    p.n_kv = max(pad_to(p.n_kv, 256), 256);
    var order: i64[>..] = [];
    for j in pr_dst.len { order.push(j); }
    sort(order) { a, b => pr_dst[a] < pr_dst[b] };
    for j in order { persist_src.push(pr_src[j] as i32); persist_dst.push(pr_dst[j] as i32); }
    ds_keep(p, state_pos, n_visible, write_idxs, write_pos, read_idxs, persist_src, persist_dst);
}

// dsv4_build_reserve_comp_plan: a plan of the largest sizes a ubatch of
// n_tokens tokens of n_seqs sequences can have, for a graph only allocated:
// every cell under the mask, a block per ratio tokens and one per sequence
fn ds_reserve_plan(p: DsPlan&, ratio: i64, overlap: bool, state_size: i64, kv_size: i64, n_stream_c: i64, n_tokens: i64, n_seqs: i64) {
    let n_blocks = n_tokens / ratio + max(1, n_seqs);
    let n_persist = min(n_tokens, state_size * n_stream_c);
    var state_pos: i32[>..] = [];
    var n_visible: i32[>..] = [];
    var write_idxs: i64[>..] = [];
    var write_pos: i32[>..] = [];
    var read_idxs: i32[>..] = [];
    var persist_src: i32[>..] = [];
    var persist_dst: i32[>..] = [];
    p.n_kv = kv_size;
    n_visible.resize(n_tokens, 0);
    state_pos.resize(n_tokens, 0);
    persist_src.resize(n_persist, 0);
    persist_dst.resize(n_persist, 0);
    read_idxs.resize((if overlap { 2 } else { 1 }) * ratio * n_blocks, 0);
    write_idxs.resize(n_blocks, 0);
    write_pos.resize(n_blocks, 0);
    ds_keep(p, state_pos, n_visible, write_idxs, write_pos, read_idxs, persist_src, persist_dst);
}

// the reserve plans of a graph of n_tokens tokens (llama_kv_cache_dsv4_context's reserve_plans)
fn ds_reserve_plans(c: Context&, m: model::Model&, n_tokens: i64) {
    let ns = c.n_seq_max;
    ds_clear();
    if m.hp.arch == model::Arch.Deepseek41 {
        ds_reserve_plan(ds_csa, 2, false, 2, c.ds_csa_cells, ns, n_tokens, ns);
        ds_reserve_plan(ds_hca, 1, false, 1, c.ds_hca_cells, ns, n_tokens, ns);
        return;
    }
    guard m.hp.arch == model::Arch.Deepseek4 else { return; }
    ds_reserve_plan(ds_csa, 4, true, 8, c.ds_csa_cells, ns, n_tokens, ns);
    ds_reserve_plan(ds_hca, 128, false, 128, c.ds_hca_cells, ns, n_tokens, ns);
    ds_reserve_plan(ds_lid, 4, true, 8, c.ds_csa_cells, ns, n_tokens, ns);
}

// the three plans of a ubatch (llama_kv_cache_dsv4_context's)
fn ds_plans(c: Context&, m: model::Model&, pos: const i64[:], seqs: const u64[:], n_tps: i64) {
    let ns = c.n_seq_max;
    ds_clear();
    if m.hp.arch == model::Arch.Deepseek41 {
        // V4.1: CSA ratio 2, HCA ratio 1, no overlap, no indexer compressor
        ds_plan(ds_csa, 2, false, true, 2, c.ds_csa_cells, ns, pos, seqs, n_tps);
        ds_plan(ds_hca, 1, false, false, 1, c.ds_hca_cells, ns, pos, seqs, n_tps);
        return;
    }
    guard m.hp.arch == model::Arch.Deepseek4 else { return; }
    ds_plan(ds_csa, 4, true, true, 8, c.ds_csa_cells, ns, pos, seqs, n_tps);
    ds_plan(ds_hca, 128, false, false, 128, c.ds_hca_cells, ns, pos, seqs, n_tps);
    ds_plan(ds_lid, 4, true, true, 8, c.ds_csa_cells, ns, pos, seqs, n_tps);
}

// dsv4_set_comp_inputs: a plan's inputs, kind 0 csa, 1 hca, 2 lid
fn ds_set_inputs(b: Build&, p: DsPlan&, kind: i64) {
    let base = kind * 8;
    fn set32(slot: i64, v: const i32[:]) {
        let t = b.inp.ds[base + slot];
        if t.p != 0 && ggml::allocated(t) { ggml::backend_set_i32(t, v); }
    }
    set32(0, ds_state_pos_of(p));
    set32(1, ds_persist_src_of(p));
    set32(2, ds_persist_dst_of(p));
    set32(3, ds_read_idxs_of(p));
    let tw = b.inp.ds[base + 4];
    if tw.p != 0 && ggml::allocated(tw) { ggml::backend_set_i64(tw, ds_write_idxs_of(p)); }
    set32(5, ds_write_pos_of(p));
    let tm = b.inp.ds[base + 6];
    if tm.p != 0 && ggml::allocated(tm) {
        var mask: f32[>..] = [];
        for nv in ds_n_visible_of(p) {
            for j in ggml::ne(tm, 0) { mask.push(if j < nv { 0.0 } else { -1.0 / 0.0 }); }
        }
        if ggml::tensor_type(tm) == ggml::TYPE_F16 { ggml::backend_set_f16(tm, mask); } else { ggml::backend_set_f32(tm, mask); }
    }
}

// dsv4_build_comp_inputs: a plan's input tensors, none for an empty list
fn ds_build_inputs(b: Build&, p: DsPlan&, kind: i64, fa: bool) {
    let ctx = b.ctx;
    let base = kind * 8;
    fn input(slot: i64, typ: i32, n: i64) {
        guard n > 0 else { return; }
        let t = ggml::new_tensor_1d(ctx, typ, n);
        ggml::set_input(t);
        b.inp.ds[base + slot] = t;
    }
    input(0, ggml::TYPE_I32, p.len[0]);
    input(1, ggml::TYPE_I32, p.len[5]);
    input(2, ggml::TYPE_I32, p.len[6]);
    input(3, ggml::TYPE_I32, p.len[4]);
    input(4, ggml::TYPE_I64, p.len[2]);
    input(5, ggml::TYPE_I32, p.len[3]);
    // no mask while no compressed row is visible: the layer attends to its window alone
    guard p.n_kv > 0 else { return; }
    let ns = b.n_stream;
    let t = ggml::new_tensor_4d(ctx, if kind == 2 || fa { ggml::TYPE_F16 } else { ggml::TYPE_F32 }, p.n_kv, b.n_tokens / ns, 1, ns);
    ggml::set_input(t);
    b.inp.ds[base + 6] = t;
}

// deepseek4's rope: the compressed layers' with the compression's base and
// YaRN, the others' plain; on the last n_rot dims (an offset past the
// rest); back: its inverse (ggml_rope_ext_back)
fn ds_rope(b: Build&, m: model::Model&, x: ggml::Tensor, pos: ggml::Tensor, compress: bool, back: bool) -> ggml::Tensor {
    let hp .= m.hp;
    let n_rot = hp.n_rot as i64;
    let nope = ggml::ne(x, 0) - n_rot;
    let base = if compress { hp.dsv4_compress_rope_base } else { b.cp.freq_base };
    let fscale = if compress { b.cp.freq_scale } else { 1.0 };
    let ext = if compress { b.cp.ext_factor } else { 0.0 };
    let attn: f32 = if ext == 0.0 { 1.0 } else { 1.0 / (1.0 + 0.1 * log(1.0 / fscale)) };
    let bf = if compress { b.cp.beta_fast } else { 0.0 };
    let bs = if compress { b.cp.beta_slow } else { 0.0 };
    let n_orig = if compress { b.cp.n_ctx_orig as i32 } else { 0 };
    let r = if back { ggml::rope_ext_back(b.ctx, x, pos, ggml::NONE, n_rot as i32, hp.rope_type, n_orig, base, fscale, ext, attn, bf, bs) }
            else { ggml::rope_ext(b.ctx, x, pos, ggml::NONE, n_rot as i32, hp.rope_type, n_orig, base, fscale, ext, attn, bf, bs) };
    return ggml::rope_set_offset(r, nope as i32);
}

// build_attn_mha's flash attention with sinks: q [D, H, T], k (and v) [D, 1, n, ns]
fn ds_fa(b: Build&, m: model::Model&, c: Context&, q: ggml::Tensor, k: ggml::Tensor, mask: ggml::Tensor, sinks: ggml::Tensor,
         n_kv_max: i64, kq_scale: f32) -> ggml::Tensor {
    let ctx = b.ctx;
    let ns = ggml::ne(k, 3);
    let n_tps = ggml::ne(q, 2) / ns;
    let qs = ggml::view_4d(ctx, q, ggml::ne(q, 0), ggml::ne(q, 1), n_tps, ns, ggml::nb(q, 1), ggml::nb(q, 2), ggml::nb(q, 2) * n_tps, 0);
    let qp = ggml::permute(ctx, qs, 0, 2, 1, 3);
    let kp = ggml::permute(ctx, k, 0, 2, 1, 3);
    if !c.flash_attn {
        // the keys are the values too; no flash attention, no bound on the visible keys
        let out = build_attn_mha_no_fa(b, m, qp, kp, kp, ggml::NONE, mask, kq_scale, sinks, ggml::NONE, false, ggml::NONE, ns);
        ggml::build_forward_expand(b.gf, out);
        return out;
    }
    var cur = ggml::flash_attn_ext(ctx, qp, kp, kp, mask, kq_scale, m.hp.f_max_alibi_bias, 0.0);
    ggml::flash_attn_ext_add_sinks(cur, sinks);
    ggml::prec_set_acc(cur, ggml::PREC_F32);
    if n_kv_max > 0 { ggml::flash_attn_ext_set_n_kv_max(cur, n_kv_max as i32); }
    cur = ggml::reshape_2d(ctx, cur, ggml::ne(cur, 0) * ggml::ne(cur, 1), ggml::ne(cur, 2) * ggml::ne(cur, 3));
    ggml::build_forward_expand(b.gf, cur);
    return cur;
}

// a compressed cache's view, its first n cells of the ubatch's streams (get_k)
fn ds_cache_view(b: Build&, cache: ggml::Tensor, n: i64, n_cells: i64) -> ggml::Tensor {
    let d = ggml::ne(cache, 0);
    let t = ggml::tensor_type(cache);
    return ggml::view_4d(b.ctx, cache, d, 1, n, b.n_stream, ggml::row_size(t, d), ggml::row_size(t, d),
                         ggml::row_size(t, d * n_cells), ggml::row_size(t, d * n_cells) * b.s0);
}

// build_overlap_compressed_kv_from_state / build_hca_compressed_kv_from_state:
// each completed block's softmax-weighted sum of its window's values (and,
// overlapping, the previous window's), normed, rotated to its first position
fn ds_compress(b: Build&, m: model::Model&, kv_state_in: ggml::Tensor, score_state_in: ggml::Tensor, read_idxs: ggml::Tensor,
               comp_pos: ggml::Tensor, norm: ggml::Tensor, ratio: i64, n_embd_head: i64, overlap: bool, il: i64) -> ggml::Tensor {
    let ctx = b.ctx;
    let n_blocks = ggml::ne(comp_pos, 0);
    var values = ggml::NONE;
    var scores = ggml::NONE;
    if overlap {
        // a zero row and a -inf one after the sources, for the first block's previous window
        fn append_row(t: ggml::Tensor, neg_inf: bool) -> ggml::Tensor {
            var row = ggml::view_1d(ctx, t, ggml::ne(t, 0), 0);
            row = ggml::fill(ctx, row, if neg_inf { -1.0 / 0.0 } else { 0.0 });
            row = ggml::reshape_2d(ctx, row, ggml::ne(t, 0), 1);
            return ggml::concat(ctx, t, row, 1);
        }
        let kv_state = append_row(kv_state_in, false);
        let score_state = append_row(score_state_in, true);
        let n_read = ratio * n_blocks;
        let kv_rows = ggml::get_rows(ctx, kv_state, read_idxs);
        let score_rows = ggml::get_rows(ctx, score_state, read_idxs);
        var kv_prev = ggml::cont(ctx, ggml::view_2d(ctx, kv_rows, n_embd_head, n_read, ggml::nb(kv_rows, 1), 0));
        kv_prev = ggml::reshape_3d(ctx, kv_prev, n_embd_head, ratio, n_blocks);
        var score_prev = ggml::cont(ctx, ggml::view_2d(ctx, score_rows, n_embd_head, n_read, ggml::nb(score_rows, 1), 0));
        score_prev = ggml::reshape_3d(ctx, score_prev, n_embd_head, ratio, n_blocks);
        var kv_cur = ggml::cont(ctx, ggml::view_2d(ctx, kv_rows, n_embd_head, n_read, ggml::nb(kv_rows, 1),
                                                   n_read * ggml::nb(kv_rows, 1) + ggml::row_size(ggml::tensor_type(kv_rows), n_embd_head)));
        kv_cur = ggml::reshape_3d(ctx, kv_cur, n_embd_head, ratio, n_blocks);
        var score_cur = ggml::cont(ctx, ggml::view_2d(ctx, score_rows, n_embd_head, n_read, ggml::nb(score_rows, 1),
                                                      n_read * ggml::nb(score_rows, 1) + ggml::row_size(ggml::tensor_type(score_rows), n_embd_head)));
        score_cur = ggml::reshape_3d(ctx, score_cur, n_embd_head, ratio, n_blocks);
        values = ggml::concat(ctx, kv_prev, kv_cur, 1);
        scores = ggml::concat(ctx, score_prev, score_cur, 1);
    } else {
        values = ggml::reshape_3d(ctx, ggml::get_rows(ctx, kv_state_in, read_idxs), n_embd_head, ratio, n_blocks);
        scores = ggml::reshape_3d(ctx, ggml::get_rows(ctx, score_state_in, read_idxs), n_embd_head, ratio, n_blocks);
    }
    values = ggml::cont(ctx, ggml::permute(ctx, values, 1, 0, 2, 3));
    scores = ggml::cont(ctx, ggml::permute(ctx, scores, 1, 0, 2, 3));
    let weights = ggml::soft_max(ctx, scores);
    var comp = ggml::sum_rows(ctx, ggml::mul(ctx, values, weights));
    comp = ggml::cont(ctx, ggml::permute(ctx, comp, 1, 0, 2, 3));
    comp = build_norm_rms(b, m, comp, norm, il);
    return ds_rope(b, m, comp, comp_pos, true, false);
}

// a compressor's values and scores of this ubatch's tokens (the scores plus
// the position-in-window embedding), its blocks compressed into its cache,
// the values persisted into its state; kind 0 csa, 1 hca, 2 lid
fn ds_compressor(b: Build&, m: model::Model&, c: Context&, cur: ggml::Tensor, wkv: ggml::Tensor, wgate: ggml::Tensor,
                 ape: ggml::Tensor, norm: ggml::Tensor, state_kv: ggml::Tensor, state_sc: ggml::Tensor, cache: ggml::Tensor,
                 kind: i64, ratio: i64, n_embd_head: i64, overlap: bool, rot: ggml::Tensor, il: i64) {
    let ctx = b.ctx;
    let base = kind * 8;
    let kv_new = mm(b, wkv, cur);
    var score_new = mm(b, wgate, cur);
    score_new = ggml::add(ctx, score_new, ggml::get_rows(ctx, ape, b.inp.ds[base + 0]));
    if b.inp.ds[base + 4].p != 0 {
        let source_kv = ggml::concat(ctx, state_kv, kv_new, 1);
        let source_sc = ggml::concat(ctx, state_sc, score_new, 1);
        var comp = ds_compress(b, m, source_kv, source_sc, b.inp.ds[base + 3], b.inp.ds[base + 5], norm, ratio, n_embd_head, overlap, il);
        if rot.p != 0 { comp = mul_mat_hadamard(ctx, comp, rot); }
        let rows = ggml::view_2d(ctx, comp, n_embd_head, ggml::ne(comp, 2), ggml::nb(comp, 2), 0);
        ggml::build_forward_expand(b.gf, ggml::set_rows(ctx, cache, rows, b.inp.ds[base + 4]));
    }
    let kv_p = ggml::set_rows(ctx, state_kv, ggml::get_rows(ctx, kv_new, b.inp.ds[base + 1]), b.inp.ds[base + 2]);
    let sc_p = ggml::set_rows(ctx, state_sc, ggml::get_rows(ctx, score_new, b.inp.ds[base + 1]), b.inp.ds[base + 2]);
    ggml::build_forward_expand(b.gf, kv_p);
    ggml::build_forward_expand(b.gf, sc_p);
}

// deepseek4's attention: MQA over the window's raw keys (shared values),
// plus in a CSA layer the compressed keys DSA's indexer keeps and in a HCA
// layer all the compressed ones; sinks; the output rotated back, a
// grouped low-rank output projection
fn ds_attention(b: Build&, m: model::Model&, c: Context&, ly: model::Layer, cur: ggml::Tensor, il: i64) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let nt = ggml::ne(cur, 1);
    let n_head = hp.n_head[il] as i64;
    let d = hp.n_embd_head_k as i64;
    let n_groups = hp.dsv4_o_group_count as i64;
    let o_lora = hp.dsv4_o_lora_rank as i64;
    let o_group_dim = n_head / n_groups * d;
    let ratio = hp.compress_ratios[il] as i64;
    let compress = ratio != 0;
    let kq_scale: f32 = 1.0 / sqrt(d as f32);
    var qr = build_norm_rms(b, m, mm(b, ly.wq_a, cur), ly.attn_q_a_norm, il);
    var q = ggml::reshape_3d(ctx, mm(b, ly.wq_b, qr), d, n_head, nt);
    q = ggml::rms_norm(ctx, q, hp.f_norm_rms_eps);
    q = ds_rope(b, m, q, b.inp.pos, compress, false);
    var kv = build_norm_rms(b, m, mm(b, ly.wkv, cur), ly.attn_kv_a_norm, il);
    kv = ggml::reshape_3d(ctx, kv, d, 1, nt);
    kv = ds_rope(b, m, kv, b.inp.pos, compress, false);
    if ratio == 4 {
        ds_compressor(b, m, c, cur, ly.attn_comp_wkv, ly.attn_comp_wgate, ly.attn_comp_ape, ly.attn_comp_norm,
                      c.ds_skv[il], c.ds_ssc[il], c.ds_ck[il], 0, 4, d, true, c.ds_crot[il], il);
        ds_compressor(b, m, c, cur, ly.indexer_comp_wkv, ly.indexer_comp_wgate, ly.indexer_comp_ape, ly.indexer_comp_norm,
                      c.ds_lkv[il], c.ds_lsc[il], c.ds_lk[il], 2, 4, hp.indexer_head_size, true, c.lid_rot, il);
    } else if ratio == 128 {
        ds_compressor(b, m, c, cur, ly.attn_comp_wkv, ly.attn_comp_wgate, ly.attn_comp_ape, ly.attn_comp_norm,
                      c.ds_skv[il], c.ds_ssc[il], c.ds_ck[il], 1, 128, d, false, c.ds_crot[il], il);
    }
    // the compressed rows once some are visible (their masks), else the window alone
    let use_csa = ratio == 4 && b.inp.ds[0 * 8 + 6].p != 0 && b.inp.ds[2 * 8 + 6].p != 0;
    let use_hca = ratio == 128 && b.inp.ds[1 * 8 + 6].p != 0;
    var top_k = ggml::NONE;
    if use_csa {
        // build_lid_top_k: the indexer's queries (rotated) against its compressed keys
        let n_idx = hp.indexer_head_size as i64;
        let n_ih = hp.indexer_n_head as i64;
        var iq = ggml::reshape_3d(ctx, mm(b, ly.indexer_attn_q_b, qr), n_idx, n_ih, nt);
        iq = ds_rope(b, m, iq, b.inp.pos, true, false);
        iq = mul_mat_hadamard(ctx, iq, c.lid_rot);
        var iw = mm(b, ly.indexer_proj, cur);
        let n_w: f32 = n_idx * n_ih;
        iw = ggml::scale(ctx, iw, 1.0 / sqrt(n_w));
        let lid_mask = b.inp.ds[2 * 8 + 6];
        let ik = ds_cache_view(b, c.ds_lk[il], ggml::ne(lid_mask, 0), c.ds_csa_cells);
        let ns = ggml::ne(ik, 3);
        iq = ggml::view_4d(ctx, iq, ggml::ne(iq, 0), ggml::ne(iq, 1), ggml::ne(iq, 2) / ns, ns, ggml::nb(iq, 1), ggml::nb(iq, 2), ggml::nb(iq, 3) / ns, 0);
        iw = ggml::view_4d(ctx, iw, ggml::ne(iw, 0), ggml::ne(iw, 1) / ns, ggml::ne(iw, 2), ns, ggml::nb(iw, 1), ggml::nb(iw, 2) / ns, ggml::nb(iw, 3) / ns, 0);
        let score = ggml::lightning_indexer(ctx, iq, ik, iw, lid_mask);
        let n_top = min(ggml::ne(score, 0), hp.indexer_top_k);
        top_k = ggml::cont(ctx, ggml::top_k(ctx, score, n_top as i32));
    }
    // a quantized cache: Q and the keys rotated by the window's rotation, the output back
    let krot = c.rot_k[il];
    if krot.p != 0 {
        q = mul_mat_hadamard(ctx, q, krot);
        kv = mul_mat_hadamard(ctx, kv, krot);
    }
    // the raw window's keys: this ubatch's into the cache
    ggml::build_forward_expand(b.gf, q);
    ggml::build_forward_expand(b.gf, kv);
    let k_rows = ggml::view_2d(ctx, kv, d, nt, ggml::nb(kv, 2), 0);
    let k_dst = if n_stream > 1 { ggml::reshape_2d(ctx, c.k[il], ggml::ne(c.k[il], 0), ggml::ne(c.k[il], 1)) } else { c.k[il] };
    ggml::build_forward_expand(b.gf, ggml::set_rows(ctx, k_dst, k_rows, b.inp.kv_idxs_swa));
    let tk = ggml::tensor_type(c.k[il]);
    let raw_k = ggml::view_4d(ctx, c.k[il], d, 1, b.n_kv_swa, b.n_stream, ggml::row_size(tk, d), ggml::row_size(tk, d),
                              ggml::row_size(tk, d * c.n_swa_cells), ggml::row_size(tk, d * c.n_swa_cells) * b.s0);
    let raw_mask = b.inp.mask_swa;
    var out = ggml::NONE;
    if use_csa {
        let csa_mask_in = b.inp.ds[0 * 8 + 6];
        let csa_k = ds_cache_view(b, c.ds_ck[il], ggml::ne(csa_mask_in, 0), c.ds_csa_cells);
        let k_all = ggml::concat(ctx, raw_k, csa_k, 2);
        let csa_mask = build_top_k_mask(b, csa_mask_in, top_k);
        let kq_mask = ggml::concat(ctx, raw_mask, csa_mask, 0);
        let n_kv_max = min(ggml::ne(raw_mask, 0), hp.n_swa) + ggml::ne(top_k, 0);
        out = ds_fa(b, m, c, q, k_all, kq_mask, ly.attn_sinks, n_kv_max, kq_scale);
    } else if use_hca {
        let hca_mask = b.inp.ds[1 * 8 + 6];
        let hca_k = ds_cache_view(b, c.ds_ck[il], ggml::ne(hca_mask, 0), c.ds_hca_cells);
        let k_all = ggml::concat(ctx, raw_k, hca_k, 2);
        out = ds_fa(b, m, c, q, k_all, ggml::concat(ctx, raw_mask, hca_mask, 0), ly.attn_sinks, 0, kq_scale);
    } else {
        out = ds_fa(b, m, c, q, raw_k, raw_mask, ly.attn_sinks, 0, kq_scale);
    }
    if krot.p != 0 { out = mul_mat_hadamard(ctx, out, krot); }
    out = ggml::reshape_3d(ctx, out, d, n_head, nt);
    out = ds_rope(b, m, out, b.inp.pos, compress, true);
    out = ggml::reshape_3d(ctx, out, o_group_dim, n_groups, nt);
    out = ggml::permute(ctx, out, 0, 2, 1, 3);
    var oa = mm(b, ly.wo_a, out);
    oa = ggml::permute(ctx, oa, 0, 2, 1, 3);
    oa = ggml::cont_2d(ctx, oa, o_lora * n_groups, nt);
    return mm(b, ly.wo_b, oa);
}

// models/deepseek4.cpp: mHC streams around MQA attention over a window plus
// compressed keys (CSA picked by DSA's indexer, or HCA all), routed experts
// (sqrt-softplus scores) and a shared one; the streams mixed into the head.
fn build_deepseek4(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_tokens = b.n_tokens;
    let n_embd = hp.n_embd as i64;
    let hc = hp.hc_mult as i64;
    let inp = inp_embd(b, m);
    ds_build_inputs(b, ds_csa, 0, c.flash_attn);
    ds_build_inputs(b, ds_hca, 1, c.flash_attn);
    ds_build_inputs(b, ds_lid, 2, c.flash_attn);
    ggml::build_forward_expand(b.gf, b.inp.mask_swa);
    var inpL = ggml::reshape_3d(ctx, inp, n_embd, 1, n_tokens);
    inpL = ggml::repeat_4d(ctx, inpL, n_embd, hc, n_tokens, 1);
    for il in n_layer {
        let ly = m.layers[il];
        var residual = inpL;
        var post = ggml::NONE;
        var comb = ggml::NONE;
        var cur = dsv4_hc_pre(b, m, inpL, ly.hc_attn_fn, ly.hc_attn_scale, ly.hc_attn_base, post, comb, true);
        cur = build_norm_rms(b, m, cur, ly.attn_norm, il);
        cur = ds_attention(b, m, c, ly, cur, il);
        inpL = ggml::dsv4_hc_post(ctx, cur, residual, post, comb);
        residual = inpL;
        cur = dsv4_hc_pre(b, m, inpL, ly.hc_ffn_fn, ly.hc_ffn_scale, ly.hc_ffn_base, post, comb, true);
        ggml::build_forward_expand(b.gf, residual);
        ggml::build_forward_expand(b.gf, post);
        ggml::build_forward_expand(b.gf, comb);
        cur = build_norm_rms(b, m, cur, ly.ffn_norm, il);
        let moe_out = build_moe_ffn(b, m, ly, cur, Ffn.Silu, hp.expert_weights_norm, hp.expert_weights_scale,
                                    hp.expert_gating_func, ggml::NONE, ggml::NONE, -1, -1, il);
        let shexp = build_ffn_swiglu(b, model::Layer { ffn_up: ly.ffn_up_shexp, ffn_gate: ly.ffn_gate_shexp, ffn_down: ly.ffn_down_shexp, .. },
                                     cur, hp.swiglu_clamp_shexp[il], false, true);
        cur = ggml::add(ctx, moe_out, shexp);
        inpL = l_out(b, ggml::dsv4_hc_post(ctx, cur, residual, post, comb), il);
    }
    var flat = ggml::reshape_2d(ctx, inpL, n_embd * hc, n_tokens);
    flat = ggml::get_rows(ctx, flat, b.inp.out_ids);
    inpL = ggml::reshape_3d(ctx, flat, n_embd, hc, ggml::ne(flat, 1));
    // build_hc_head: the streams' weights from their norm, their weighted sum (unfused)
    let flat_norm = ggml::rms_norm(ctx, ggml::reshape_2d(ctx, inpL, hc * n_embd, ggml::ne(inpL, 2)), hp.f_norm_rms_eps);
    let mixes = mm(b, m.hc_head_fn, flat_norm);
    var pre = ggml::add(ctx, ggml::mul(ctx, mixes, m.hc_head_scale), m.hc_head_base);
    pre = ggml::sigmoid(ctx, pre);
    pre = ggml::scale_bias(ctx, pre, 1.0, hp.hc_eps);
    let nt = ggml::ne(inpL, 2);
    var cur = ggml::NONE;
    for ih in hc {
        let xh = ggml::view_2d(ctx, inpL, n_embd, nt, ggml::nb(inpL, 2), ih * ggml::nb(inpL, 1));
        let wh = ggml::view_2d(ctx, pre, 1, nt, ggml::nb(pre, 1), ih * ggml::nb(pre, 0));
        let term = ggml::mul(ctx, xh, wh);
        cur = if cur.p != 0 { ggml::add(ctx, cur, term) } else { term };
    }
    cur = build_norm_rms(b, m, cur, m.output_norm, -1);
    return lm_head(b, m, cur);
}

// deepseek41's Engram (engram.py NgramHashState): each Engram layer's rows
// of the shared table, from its own hash of the token's n-grams (token ids
// mapped, a dead token or the sequence's start padding the longer ones)
fn set_engram_inputs(b: Build&, m: model::Model&, tokens: const i32[:], pos: const i64[:], seqs: const u64[:]) {
    let hp .= m.hp;
    let n_gram = hp.ple_ngram_size as i64;
    let n_head = hp.ple_heads_per_ngram as i64;
    let n_cols = hp.ple_n_heads;
    let dead: i64 = -1;
    let pad_c = model::engram_token_map[hp.engram_pad_id] as i64;
    fn cid(t: i64) -> i64 { if t < 0 || t >= model::engram_token_map.len { dead } else { model::engram_token_map[t] } }
    for e in b.inp.engram_ids.len {
        var out: i32[>..] = [];
        for i in pos.len {
            let s = ctz(seqs[i]);
            let bit: u64 = 1 << s;
            let k = base_cache(s);
            var toks: u64[..16] = [];
            var c = if tokens.len > 0 { cid(tokens[i]) } else { dead };
            var blocked = c == dead;
            toks.push(if blocked { pad_c as u64 } else { c as u64 });
            for d in 1..n_gram {
                c = if pos[i] - d < 0 { dead } else { cid(ple_tok_le(k, bit, pos[i] - d)) };
                blocked = blocked || c == dead;
                toks.push(if blocked { pad_c as u64 } else { c as u64 });
            }
            var rolling: u64 = toks[0] * hp.ple_mult[e * n_gram];
            let r0 = out.len;
            for h in n_cols { out.push(0); }
            for o in 1..n_gram {
                rolling = rolling ^ (toks[o] * hp.ple_mult[e * n_gram + o]);
                for h in n_head {
                    let col = (o - 1) * n_head + h;
                    out[r0 + col] = (rolling % hp.ple_head_vocab[e * n_cols + col] + hp.ple_head_off[e * n_cols + col]) as i32;
                }
            }
        }
        ggml::backend_set_i32(b.inp.engram_ids[e], out);
    }
    // the candidate source's pin: its newest compressed row's block always kept
    let pin = b.inp.cand_pin;
    if pin.p != 0 && ggml::allocated(pin) {
        let n_blk = ggml::ne(pin, 0);
        let bs = hp.dsv41_cand_block_size as i64;
        let csa = hp.compress_ratios[hp.dsv41_cand_src] == 2;
        var data: f32[>..] = [];
        for i in pos.len {
            let r = data.len;
            for q in n_blk { data.push(0.0); }
            let nv: i64 = if csa { ds_n_visible_of(ds_csa)[i] } else { ds_n_visible_of(ds_hca)[i] };
            if nv > 0 { data[r + (nv - 1) / bs] = 1.0e30; }
        }
        ggml::backend_set_f32(pin, data);
    }
}

// build_engram: the rows' key gated per stream (signed square root of a
// normed dot product) adds their value to every stream
fn ds41_engram(b: Build&, m: model::Model&, ly: model::Layer, x: ggml::Tensor, rows: ggml::Tensor) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let hc = hp.hc_mult as i64;
    let n_embd = hp.n_embd as i64;
    let nt = ggml::ne(x, 2);
    let eps = hp.f_norm_rms_eps;
    let kv = mm(b, ly.engram_kv, rows);
    let tk = ggml::tensor_type(kv);
    let key = ggml::cont(ctx, ggml::view_3d(ctx, kv, n_embd, hc, nt, ggml::row_size(tk, n_embd), ggml::nb(kv, 1), 0));
    let value = ggml::cont(ctx, ggml::view_3d(ctx, kv, n_embd, 1, nt, ggml::row_size(tk, n_embd), ggml::nb(kv, 1), ggml::row_size(tk, hc * n_embd)));
    var dot = ggml::mul(ctx, ggml::mul(ctx, ggml::rms_norm(ctx, x, eps), ggml::rms_norm(ctx, key, eps)), ly.engram_gate);
    let n_embd_f: f32 = n_embd;
    dot = ggml::scale(ctx, ggml::sum_rows(ctx, dot), 1.0 / sqrt(n_embd_f));
    let mag = ggml::sqrt(ctx, ggml::clamp(ctx, ggml::abs(ctx, dot), 1e-6, 1.0 / 0.0));
    let sign = ggml::scale_bias(ctx, ggml::step(ctx, ggml::neg(ctx, dot)), -2.0, 1.0);
    let gate = ggml::sigmoid(ctx, ggml::mul(ctx, mag, sign));
    return ggml::add(ctx, x, ggml::mul(ctx, ggml::repeat_4d(ctx, value, n_embd, hc, nt, 1), gate));
}

// a graph's top-k results and gathers shared between layers (topk_of, cand_sel, gather_*_of)
var ds41_topk: ggml::Tensor[..512] = [];
var ds41_sel: ggml::Tensor[..512] = [];
var ds41_mask: ggml::Tensor[..512] = [];
var ds41_kkey: i64[..64] = [];             // the gathered keys, by (kv source, top-k source)
var ds41_kval: ggml::Tensor[..64] = [];
var ds41_cand_sel = ggml::NONE;

// the chunks' results side by side (dimension 1), joined pairwise
fn ds41_join(ctx: ggml::Ctx, parts: const ggml::Tensor[:]) -> ggml::Tensor {
    var v: ggml::Tensor[>..] = [];
    for t in parts { v.push(t); }
    while v.len > 1 {
        var w: ggml::Tensor[>..] = [];
        var i = 0;
        while i < v.len {
            w.push(if i + 1 < v.len { ggml::concat(ctx, v[i], v[i + 1], 1) } else { v[i] });
            i += 2;
        }
        v = copy(w);
    }
    return v[0];
}

// deepseek41's build_attention41: its compressor (the kv source layers), the
// index keys from the compressed latent, the top k of the index source layers
// (the candidate source picks blocks, the later sources score inside them),
// attention over the window and the picked compressed rows (gathered for a
// few queries, else masked)
fn ds41_attention(b: Build&, m: model::Model&, c: Context&, ly: model::Layer, cur: ggml::Tensor, il: i64) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let nt = ggml::ne(cur, 1);
    let n_head = hp.n_head[il] as i64;
    let d = hp.n_embd_head_k as i64;
    let n_rot = hp.n_rot as i64;
    let n_idx = hp.indexer_head_size as i64;
    let n_ih = hp.indexer_n_head as i64;
    let n_groups = hp.dsv4_o_group_count as i64;
    let o_lora = hp.dsv4_o_lora_rank as i64;
    let ratio = hp.compress_ratios[il] as i64;
    let compress = ratio != 0;
    let kq_scale: f32 = 1.0 / sqrt(d as f32);
    let qr = build_norm_rms(b, m, mm(b, ly.wq_a, cur), ly.attn_q_a_norm, il);
    var q = ggml::reshape_3d(ctx, mm(b, ly.wq_b, qr), d, n_head, nt);
    q = ds_rope(b, m, q, b.inp.pos, compress, false);
    var kv = build_norm_rms(b, m, mm(b, ly.wkv, cur), ly.attn_kv_a_norm, il);
    kv = ds_rope(b, m, ggml::reshape_3d(ctx, kv, d, 1, nt), b.inp.pos, compress, false);
    let kind = if ratio == 2 { 0 } else { 1 };
    let base = kind * 8;
    let rd = if compress { hp.dsv41_kv_src[il] as i64 } else { il };
    if compress && hp.dsv41_kv_src[il] == il && b.inp.ds[base + 0].p != 0 {
        let state_kv = mm(b, ly.attn_comp_wkv, cur);
        let state_sc = if ratio > 1 { mm(b, ly.attn_comp_wgate, cur) } else { ggml::fill(ctx, state_kv, 0.0) };
        if b.inp.ds[base + 4].p != 0 {
            let n_blocks = ggml::ne(b.inp.ds[base + 5], 0);
            let src_kv = ggml::concat(ctx, c.ds_skv[il], state_kv, 1);
            let src_sc = ggml::concat(ctx, c.ds_ssc[il], state_sc, 1);
            var v = ggml::get_rows(ctx, src_kv, b.inp.ds[base + 3]);
            var s = ggml::get_rows(ctx, src_sc, b.inp.ds[base + 3]);
            v = ggml::cont(ctx, ggml::permute(ctx, ggml::reshape_3d(ctx, v, d, ratio, n_blocks), 1, 0, 2, 3));
            s = ggml::cont(ctx, ggml::permute(ctx, ggml::reshape_3d(ctx, s, d, ratio, n_blocks), 1, 0, 2, 3));
            var comp = ggml::sum_rows(ctx, ggml::mul(ctx, v, ggml::soft_max(ctx, s)));
            comp = ggml::cont(ctx, ggml::permute(ctx, comp, 1, 0, 2, 3));
            comp = build_norm_rms(b, m, comp, ly.attn_comp_norm, il);
            // the index key from the latent before its rope, both at the block's first position
            var ik = build_norm_rms(b, m, mm(b, ly.indexer_attn_k, comp), ly.indexer_k_norm, il);
            ik = ds_rope(b, m, ik, b.inp.ds[base + 5], true, false);
            comp = ds_rope(b, m, comp, b.inp.ds[base + 5], true, false);
            let row = ggml::concat(ctx, comp, ik, 0);
            let rows2 = ggml::view_2d(ctx, row, d + n_idx, ggml::ne(row, 2), ggml::nb(row, 2), 0);
            ggml::build_forward_expand(b.gf, ggml::set_rows(ctx, c.ds_ck[il], rows2, b.inp.ds[base + 4]));
        }
        ggml::build_forward_expand(b.gf, ggml::set_rows(ctx, c.ds_skv[il], ggml::get_rows(ctx, state_kv, b.inp.ds[base + 1]), b.inp.ds[base + 2]));
        ggml::build_forward_expand(b.gf, ggml::set_rows(ctx, c.ds_ssc[il], ggml::get_rows(ctx, state_sc, b.inp.ds[base + 1]), b.inp.ds[base + 2]));
    }
    var out = ggml::NONE;
    let mask_c = b.inp.ds[base + 6];
    let tkr = ggml::tensor_type(c.k[il]);
    // a quantized cache stores the window rotated (build_raw_attention); the compressed rows are not
    let krot = c.rot_k[il];
    if krot.p != 0 {
        q = mul_mat_hadamard(ctx, q, krot);
        kv = mul_mat_hadamard(ctx, kv, krot);
    }
    if !compress || mask_c.p == 0 {
        ggml::build_forward_expand(b.gf, q);
        ggml::build_forward_expand(b.gf, kv);
        ds_store_raw(b, c, kv, il);
        out = ds_fa(b, m, c, q, ds_raw_view(b, c, il), b.inp.mask_swa, ly.attn_sinks, 0, kq_scale);
    } else {
        let n_comp = ggml::ne(mask_c, 0);
        let cells = if ratio == 2 { c.ds_csa_cells } else { c.ds_hca_cells };
        let store = c.ds_ck[rd];
        let tc = ggml::tensor_type(store);
        let row_w = ggml::ne(store, 0);
        let comp_all = ggml::view_4d(ctx, store, row_w, 1, n_comp, b.n_stream, ggml::row_size(tc, row_w), ggml::row_size(tc, row_w),
                                     ggml::row_size(tc, row_w * cells), ggml::row_size(tc, row_w * cells) * b.s0);
        let ns = ggml::ne(comp_all, 3);
        let topk_src = hp.dsv41_topk_src[il] as i64;
        var top_k = ds41_topk[topk_src];
        if topk_src == il {
            // the fused indexer reads the strided keys in place (flash attention's F16 mask), the unfused path contiguous ones
            let fused = ggml::tensor_type(mask_c) == ggml::TYPE_F16;
            var ik = ggml::view_4d(ctx, comp_all, n_idx, 1, n_comp, ns, ggml::nb(comp_all, 1), ggml::nb(comp_all, 2), ggml::nb(comp_all, 3),
                                   ggml::row_size(tc, d));
            if !fused { ik = if ggml::is_quantized(ggml::tensor_type(ik)) { ggml::cast(ctx, ik, ggml::TYPE_F32) } else { ggml::cont(ctx, ik) }; }
            var iq = ggml::reshape_3d(ctx, mm(b, ly.indexer_attn_q_b, qr), n_idx, n_ih, nt);
            iq = ds_rope(b, m, iq, b.inp.pos, true, false);
            iq = ggml::view_4d(ctx, iq, ggml::ne(iq, 0), ggml::ne(iq, 1), nt / ns, ns, ggml::nb(iq, 1), ggml::nb(iq, 2), ggml::nb(iq, 2) * (nt / ns), 0);
            let n_w: f32 = n_idx * n_ih;
            var iw = ggml::scale(ctx, mm(b, ly.indexer_proj, cur), 1.0 / sqrt(n_w));
            iw = ggml::view_4d(ctx, iw, ggml::ne(iw, 0), nt / ns, 1, ns, ggml::nb(iw, 1), ggml::nb(iw, 1) * (nt / ns), ggml::nb(iw, 1) * (nt / ns), 0);
            let n_tok = nt / ns;
            // the queries in chunks, their [n_ih, tokens, n_comp] scores near 2^26 elements (at most 64 chunks); fused, one chunk
            let chunk = if fused { n_tok } else { max(max((n_tok + 63) / 64, (1 << 26) / (n_ih * n_comp * ns)), 1) };
            let cand_src = hp.dsv41_cand_src as i64;
            let bs = hp.dsv41_cand_block_size as i64;
            let pick_blk = cand_src == il && b.inp.cand_pin.p != 0;
            let use_blk = cand_src >= 0 && cand_src < il && ds41_cand_sel.p != 0;
            let n_blk = if pick_blk || use_blk { (n_comp + bs - 1) / bs } else { 0 };
            let ik_p = if fused { ggml::NONE } else { ggml::permute(ctx, ik, 0, 2, 1, 3) };
            var parts_top_k: ggml::Tensor[>..] = [];
            var parts_sel: ggml::Tensor[>..] = [];
            var t0 = 0;
            while t0 < n_tok {
                let nc = min(chunk, n_tok - t0);
                let off = t0;
                fn rows(t: ggml::Tensor) -> ggml::Tensor {
                    return ggml::view_4d(ctx, t, ggml::ne(t, 0), nc, 1, ns, ggml::nb(t, 1), ggml::nb(t, 2), ggml::nb(t, 3), off * ggml::nb(t, 1));
                }
                var score = ggml::NONE;
                if fused {
                    score = ggml::lightning_indexer(ctx, iq, ik, iw, mask_c);
                } else {
                    let iqc = ggml::view_4d(ctx, iq, ggml::ne(iq, 0), ggml::ne(iq, 1), nc, ns, ggml::nb(iq, 1), ggml::nb(iq, 2), ggml::nb(iq, 3),
                                            off * ggml::nb(iq, 2));
                    var kq = ggml::mul_mat(ctx, ik_p, ggml::permute(ctx, iqc, 0, 2, 1, 3));
                    kq = ggml::cont(ctx, ggml::permute(ctx, kq, 2, 1, 0, 3));
                    score = ggml::sum_rows(ctx, ggml::mul(ctx, ggml::relu(ctx, kq), rows(iw)));
                    let mask = rows(mask_c);
                    score = ggml::add(ctx, ggml::cont(ctx, ggml::permute(ctx, score, 2, 1, 0, 3)),
                                      if ggml::tensor_type(mask) == ggml::TYPE_F32 { mask } else { ggml::cast(ctx, mask, ggml::TYPE_F32) });
                }
                if pick_blk {
                    // best position per block, the newest block pinned, the top blocks kept
                    var s2 = ggml::reshape_2d(ctx, score, n_comp, nc * ns);
                    if n_blk * bs != n_comp {
                        s2 = ggml::concat(ctx, s2, ggml::fill(ctx, ggml::new_tensor_2d(ctx, ggml::TYPE_F32, n_blk * bs - n_comp, nc * ns), -1.0 / 0.0), 0);
                    }
                    var bmax = ggml::pool_1d(ctx, s2, ggml::OP_POOL_MAX, bs as i32, bs as i32, 0);
                    bmax = ggml::add(ctx, ggml::reshape_4d(ctx, bmax, n_blk, nc, 1, ns), rows(b.inp.cand_pin));
                    parts_sel.push(ggml::top_k(ctx, bmax, min(hp.dsv41_cand_topk_blocks as i64, n_blk) as i32));
                } else if use_blk {
                    // own scores inside the source's candidate blocks: 0 there, -inf elsewhere
                    let bsel = ggml::cont(ctx, rows(ds41_cand_sel));
                    let k_b = ggml::ne(bsel, 0);
                    let zeros = ggml::fill(ctx, ggml::new_tensor_4d(ctx, ggml::TYPE_F32, 1, k_b, nc * ns, 1), 0.0);
                    if n_blk * bs == n_comp && ggml::is_contiguous(score) {
                        // the per-block mask added by broadcast, from a computed node (a leaf stays allocated for the whole graph)
                        var bm = ggml::cont(ctx, ggml::view_3d(ctx, score, 1, n_blk, nc * ns, bs * ggml::element_size(score), ggml::nb(score, 1), 0));
                        bm = ggml::fill(ctx, bm, -1.0 / 0.0);
                        bm = ggml::set_rows(ctx, bm, zeros, ggml::reshape_3d(ctx, bsel, k_b, nc * ns, 1));
                        bm = ggml::reshape_4d(ctx, bm, 1, n_blk, nc, ns);
                        score = ggml::add(ctx, ggml::reshape_4d(ctx, score, bs, n_blk, nc, ns), bm);
                        score = ggml::reshape_4d(ctx, score, n_comp, nc, 1, ns);
                    } else {
                        var bm = ggml::fill(ctx, ggml::new_tensor_4d(ctx, ggml::TYPE_F32, 1, n_blk, nc * ns, 1), -1.0 / 0.0);
                        bm = ggml::set_rows(ctx, bm, zeros, ggml::reshape_3d(ctx, bsel, k_b, nc * ns, 1));
                        bm = ggml::reshape_2d(ctx, ggml::repeat_4d(ctx, bm, bs, n_blk, nc * ns, 1), bs * n_blk, nc * ns);
                        bm = ggml::reshape_4d(ctx, ggml::cont(ctx, ggml::view_2d(ctx, bm, n_comp, nc * ns, ggml::nb(bm, 1), 0)), n_comp, nc, 1, ns);
                        score = ggml::add(ctx, score, bm);
                    }
                }
                parts_top_k.push(ggml::top_k(ctx, score, min(n_comp, hp.indexer_top_k) as i32));
                t0 += nc;
            }
            if pick_blk {
                ds41_cand_sel = ds41_join(ctx, parts_sel);
                // computed here: else this layer's scores stay allocated until the first consumer layer
                ggml::build_forward_expand(b.gf, ds41_cand_sel);
            }
            top_k = ggml::cont(ctx, ds41_join(ctx, parts_top_k));
            ds41_topk[il] = top_k;
        }
        assert(top_k.p != 0);
        ggml::build_forward_expand(b.gf, q);
        ggml::build_forward_expand(b.gf, kv);
        ds_store_raw(b, c, kv, il);
        var raw_k = ds_raw_view(b, c, il);
        let raw_mask = b.inp.mask_swa;
        let k_sel = ggml::ne(top_k, 0);
        let n_raw = ggml::ne(raw_k, 2);
        // few queries per stream, with flash attention (its F16 masks): [window | the query's top-k rows], one stream per query
        let gather = c.flash_attn && ((ns == 1 && nt <= 32) || nt == ns);
        if gather {
            // the picked rows sorted (the attention sums them in that order), the keys gathered once per source pair
            if ds41_sel[topk_src].p == 0 {
                let ids = ggml::reshape_2d(ctx, top_k, k_sel, nt);
                let ord = ggml::argsort(ctx, ggml::cast(ctx, ids, ggml::TYPE_F32), ggml::SORT_ORDER_ASC);
                ds41_sel[topk_src] = ggml::reshape_2d(ctx, ggml::get_rows(ctx, ggml::reshape_3d(ctx, ids, 1, k_sel, nt), ord), k_sel, nt);
            }
            let sel = ds41_sel[topk_src];
            let key = rd * 4096 + topk_src;
            var slot = -1;
            for j in ds41_kkey.len { if ds41_kkey[j] == key { slot = j; } }
            if slot < 0 {
                var comp_k = ggml::NONE;
                if ns == 1 {
                    let src_rows = ggml::view_3d(ctx, comp_all, d, n_comp, 1, ggml::nb(comp_all, 2), ggml::nb(comp_all, 3), 0);
                    comp_k = ggml::get_rows(ctx, src_rows, ggml::reshape_1d(ctx, sel, k_sel * nt));
                } else {
                    let src_rows = ggml::view_3d(ctx, comp_all, d, n_comp, ns, ggml::nb(comp_all, 2), ggml::nb(comp_all, 3), 0);
                    comp_k = ggml::get_rows(ctx, src_rows, sel);
                }
                comp_k = ggml::reshape_4d(ctx, comp_k, d, 1, k_sel, nt);
                if krot.p != 0 { comp_k = mul_mat_hadamard(ctx, comp_k, krot); }
                if ggml::tensor_type(comp_k) != tkr { comp_k = ggml::cast(ctx, comp_k, tkr); }
                slot = ds41_kkey.len;
                ds41_kkey.push(key);
                ds41_kval.push(comp_k);
            }
            if ns == 1 && nt > 1 {
                if ggml::is_quantized(ggml::tensor_type(raw_k)) {
                    // no REPEAT kernel for quantized types: byte-exact copies by doubling concats
                    var rep = ggml::NONE;
                    var pw = raw_k;
                    var n = nt;
                    while n > 0 {
                        if (n & 1) != 0 { rep = if rep.p != 0 { ggml::concat(ctx, rep, pw, 3) } else { pw }; }
                        if n > 1 { pw = ggml::concat(ctx, pw, pw, 3); }
                        n >>= 1;
                    }
                    raw_k = rep;
                } else {
                    raw_k = ggml::repeat_4d(ctx, raw_k, d, 1, n_raw, nt);
                }
            }
            let k_all = ggml::concat(ctx, raw_k, ds41_kval[slot], 2);
            if ds41_mask[topk_src].p == 0 {
                var sel_mask = ggml::get_rows(ctx, ggml::reshape_3d(ctx, mask_c, 1, n_comp, nt), sel);
                sel_mask = ggml::cast(ctx, ggml::reshape_4d(ctx, sel_mask, k_sel, 1, 1, nt), ggml::TYPE_F16);
                ds41_mask[topk_src] = ggml::concat(ctx, ggml::reshape_4d(ctx, raw_mask, ggml::ne(raw_mask, 0), 1, 1, nt), sel_mask, 0);
            }
            out = ds_fa(b, m, c, q, k_all, ds41_mask[topk_src], ly.attn_sinks, 0, kq_scale);
        } else {
            var comp_k = ggml::view_4d(ctx, comp_all, d, 1, n_comp, ns, ggml::nb(comp_all, 1), ggml::nb(comp_all, 2), ggml::nb(comp_all, 3), 0);
            if krot.p != 0 {
                // rotated in F32, then cast to the cache's type
                comp_k = if ggml::tensor_type(comp_k) != ggml::TYPE_F32 { ggml::cast(ctx, comp_k, ggml::TYPE_F32) } else { ggml::cont(ctx, comp_k) };
                comp_k = mul_mat_hadamard(ctx, comp_k, krot);
                if ggml::tensor_type(comp_k) != tkr { comp_k = ggml::cast(ctx, comp_k, tkr); }
            } else if ggml::is_quantized(ggml::tensor_type(comp_k)) {
                // a quantized cache without rotation (LLAMA_ATTN_ROT_DISABLE): through F32 too
                comp_k = ggml::cast(ctx, ggml::cast(ctx, comp_k, ggml::TYPE_F32), tkr);
            } else {
                comp_k = if ggml::tensor_type(comp_k) != tkr { ggml::cast(ctx, comp_k, tkr) } else { ggml::cont(ctx, comp_k) };
            }
            let k_all = ggml::concat(ctx, raw_k, comp_k, 2);
            let kq_mask = ggml::concat(ctx, raw_mask, build_top_k_mask(b, mask_c, top_k), 0);
            let n_kv_max = min(ggml::ne(raw_mask, 0), hp.n_swa) + k_sel;
            out = ds_fa(b, m, c, q, k_all, kq_mask, ly.attn_sinks, n_kv_max, kq_scale);
        }
    }
    if krot.p != 0 { out = mul_mat_hadamard(ctx, out, krot); }
    out = ggml::reshape_3d(ctx, out, d, n_head, nt);
    out = ds_rope(b, m, out, b.inp.pos, compress, true);
    out = ggml::permute(ctx, ggml::reshape_3d(ctx, out, n_head / n_groups * d, n_groups, nt), 0, 2, 1, 3);
    var oa = mm(b, ly.wo_a, out);
    oa = ggml::cont_2d(ctx, ggml::permute(ctx, oa, 0, 2, 1, 3), o_lora * n_groups, nt);
    return mm(b, ly.wo_b, oa);
}

// the raw window cache: this ubatch's keys in (cpy_k), its view (get_k)
fn ds_store_raw(b: Build&, c: Context&, kv: ggml::Tensor, il: i64) {
    let ctx = b.ctx;
    let d = ggml::ne(kv, 0);
    let k_rows = ggml::view_2d(ctx, kv, d, ggml::ne(kv, 2), ggml::nb(kv, 2), 0);
    let k_dst = if n_stream > 1 { ggml::reshape_2d(ctx, c.k[il], ggml::ne(c.k[il], 0), ggml::ne(c.k[il], 1)) } else { c.k[il] };
    ggml::build_forward_expand(b.gf, ggml::set_rows(ctx, k_dst, k_rows, b.inp.kv_idxs_swa));
}

fn ds_raw_view(b: Build&, c: Context&, il: i64) -> ggml::Tensor {
    let d = ggml::ne(c.k[il], 0);
    let tk = ggml::tensor_type(c.k[il]);
    return ggml::view_4d(b.ctx, c.k[il], d, 1, b.n_kv_swa, b.n_stream, ggml::row_size(tk, d), ggml::row_size(tk, d),
                         ggml::row_size(tk, d * c.n_swa_cells), ggml::row_size(tk, d * c.n_swa_cells) * b.s0);
}

// models/deepseek41.cpp: V4's attention with V4.1's cache (compressed rows
// shared by later layers, top-k by index source layers, candidate blocks),
// Engram n-gram embeddings into some layers, single-pass mHC (a sublayer's
// streams collapsed by the previous one's pre mix), experts routed in F32;
// no head mix, the last pre mix collapses the streams.
fn build_deepseek41(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_tokens = b.n_tokens;
    let n_embd = hp.n_embd as i64;
    let hc = hp.hc_mult as i64;
    ds41_topk.clear();
    ds41_sel.clear();
    ds41_mask.clear();
    for il in n_layer { ds41_topk.push(ggml::NONE); ds41_sel.push(ggml::NONE); ds41_mask.push(ggml::NONE); }
    ds41_kkey.clear();
    ds41_kval.clear();
    ds41_cand_sel = ggml::NONE;
    let inp = inp_embd(b, m);
    ds_build_inputs(b, ds_csa, 0, c.flash_attn);
    ds_build_inputs(b, ds_hca, 1, c.flash_attn);
    ggml::build_forward_expand(b.gf, b.inp.mask_swa);
    var rows: ggml::Tensor[..64] = [];
    b.inp.engram_ids.clear();
    if !b.embd_in && hp.ple_n_heads > 0 {
        for il in n_layer {
            guard hp.is_ple[il] else { continue; }
            let ids = ggml::new_tensor_1d(ctx, ggml::TYPE_I32, hp.ple_n_heads * n_tokens);
            ggml::set_input(ids);
            b.inp.engram_ids.push(ids);
            var r = ggml::get_rows(ctx, m.per_layer_tok_embd, ids);
            r = ggml::reshape_2d(ctx, r, hp.n_embd_per_layer * hp.ple_n_heads, n_tokens);
            ggml::build_forward_expand(b.gf, r);
            rows.push(r);
        }
    }
    let mask_cand = if hp.dsv41_cand_src >= 0 { b.inp.ds[(if hp.compress_ratios[hp.dsv41_cand_src] == 2 { 0 } else { 1 }) * 8 + 6] } else { ggml::NONE };
    if mask_cand.p != 0 {
        let mask_c = mask_cand;
        let bs = hp.dsv41_cand_block_size as i64;
        b.inp.cand_pin = ggml::new_tensor_4d(ctx, ggml::TYPE_F32, (ggml::ne(mask_c, 0) + bs - 1) / bs, ggml::ne(mask_c, 1), 1, ggml::ne(mask_c, 3));
        ggml::set_input(b.inp.cand_pin);
    }
    var inpL = ggml::repeat_4d(ctx, ggml::reshape_3d(ctx, inp, n_embd, 1, n_tokens), n_embd, hc, n_tokens, 1);
    var pre_prev = ggml::NONE;
    var e = 0;
    for il in n_layer {
        let ly = m.layers[il];
        if hp.is_ple[il] && rows.len > 0 {
            inpL = ds41_engram(b, m, ly, inpL, rows[e]);
            e++;
        }
        var residual = inpL;
        var a_pre = ggml::NONE;
        var a_post = ggml::NONE;
        var a_comb = ggml::NONE;
        dsv4_hc_mixes(b, m, inpL, ly.hc_attn_fn, ly.hc_attn_scale, ly.hc_attn_base, a_pre, a_post, a_comb, true);
        var cur = if pre_prev.p != 0 { ggml::dsv4_hc_pre(ctx, inpL, pre_prev) }
                  else { ggml::cont(ctx, ggml::view_2d(ctx, inpL, n_embd, n_tokens, ggml::nb(inpL, 2), 0)) };
        cur = build_norm_rms(b, m, cur, ly.attn_norm, il);
        cur = ds41_attention(b, m, c, ly, cur, il);
        inpL = ggml::dsv4_hc_post(ctx, cur, residual, a_post, a_comb);
        residual = inpL;
        var f_pre = ggml::NONE;
        var f_post = ggml::NONE;
        var f_comb = ggml::NONE;
        dsv4_hc_mixes(b, m, inpL, ly.hc_ffn_fn, ly.hc_ffn_scale, ly.hc_ffn_base, f_pre, f_post, f_comb, true);
        pre_prev = f_pre;
        cur = ggml::dsv4_hc_pre(ctx, inpL, a_pre);
        ggml::build_forward_expand(b.gf, residual);
        ggml::build_forward_expand(b.gf, f_post);
        ggml::build_forward_expand(b.gf, f_comb);
        cur = build_norm_rms(b, m, cur, ly.ffn_norm, il);
        let logits = mm(b, ly.ffn_gate_inp, cur);
        let moe_out = build_moe_ffn(b, m, ly, cur, Ffn.Silu, hp.expert_weights_norm && hp.n_expert_used > 1, hp.expert_weights_scale,
                                    hp.expert_gating_func, logits, ggml::NONE, -1, -1, il);
        let shexp = build_ffn_swiglu(b, model::Layer { ffn_up: ly.ffn_up_shexp, ffn_gate: ly.ffn_gate_shexp, ffn_down: ly.ffn_down_shexp, .. },
                                     cur, hp.swiglu_clamp_shexp[il], false, true);
        cur = ggml::add(ctx, moe_out, shexp);
        inpL = l_out(b, ggml::dsv4_hc_post(ctx, cur, residual, f_post, f_comb), il);
    }
    // no head mix: the last pre mix collapses the output tokens' streams (unfused)
    inpL = ggml::reshape_3d(ctx, ggml::get_rows(ctx, ggml::reshape_2d(ctx, inpL, n_embd * hc, n_tokens), b.inp.out_ids), n_embd, hc,
                            ggml::ne(b.inp.out_ids, 0));
    pre_prev = ggml::get_rows(ctx, pre_prev, b.inp.out_ids);
    let nt = ggml::ne(inpL, 2);
    var cur = ggml::NONE;
    for ih in hc {
        let xh = ggml::view_2d(ctx, inpL, n_embd, nt, ggml::nb(inpL, 2), ih * ggml::nb(inpL, 1));
        let wh = ggml::view_2d(ctx, pre_prev, 1, nt, ggml::nb(pre_prev, 1), ih * ggml::nb(pre_prev, 0));
        let term = ggml::mul(ctx, xh, wh);
        cur = if cur.p != 0 { ggml::add(ctx, cur, term) } else { term };
    }
    cur = build_norm_rms(b, m, cur, m.output_norm, -1);
    return lm_head(b, m, cur);
}

// llama_kv_cache::set_input_relative_pos: each token's distance to each of
// its stream's cells, the extent where the cell is empty, ahead or further.
fn set_rel_pos(t: ggml::Tensor, n_kv: i64, extent: i64, pos: const i64[:], n_streams: i64, n_tps: i64, s0: i64, swa: bool) {
    guard t.p != 0 && ggml::allocated(t) else { return; }
    var data: i32[>..] = [];
    for sl in n_streams {
        let k = if swa { swa_cache(s0 + sl) } else { base_cache(s0 + sl) };
        let lo = caches[k].lo;
        for i in n_tps {
            let p = pos[sl * n_tps + i];
            for j in n_kv {
                let cp = cell_pos[lo + j];
                let distance = if cp < 0 { -1 } else { p - cp };
                data.push(if distance >= 0 && distance < extent { distance as i32 } else { extent as i32 });
            }
        }
    }
    ggml::backend_set_i32(t, data);
}

// the j-th query's mix of ink_mix's result, [n_embd, n_tokens]
fn ink_pick(b: Build&, mixed: ggml::Tensor, j: i64, n_embd: i64) -> ggml::Tensor {
    let ctx = b.ctx;
    let v = ggml::view_3d(ctx, mixed, 1, n_embd, b.n_tokens, ggml::nb(mixed, 1), ggml::nb(mixed, 2), j * ggml::nb(mixed, 0));
    return ggml::reshape_2d(ctx, ggml::cont(ctx, v), n_embd, b.n_tokens);
}

// inkling2's Q and K (and relative queries) clip: an l2 norm of the threshold's size
fn ink_clip(ctx: ggml::Ctx, cur_in: ggml::Tensor, scale: ggml::Tensor, threshold: f32) -> ggml::Tensor {
    let cur = if scale.p != 0 { ggml::mul(ctx, cur_in, scale) } else { cur_in };
    return ggml::scale(ctx, ggml::l2_norm(ctx, cur, threshold), threshold);
}

// The stacks mix_stack made in this graph: each list's tensors (their
// pointers, in ink_stack_keys from ink_stack_at[k], ink_stack_n[k] of them)
// and its stack.
var ink_stack_keys: i64[>..] = [];
var ink_stack_at: i64[>..] = [];
var ink_stack_n: i64[>..] = [];
var ink_stack_val: ggml::Tensor[>..] = [];

// The RMS-normed states of list, last first: [norm(l_n-1), ..., norm(l_0)];
// kept per graph, so each block is normed and copied once (mix_stack).
recursive fn ink_mix_stack(b: Build&, m: model::Model&, list: const ggml::Tensor[:]) -> ggml::Tensor {
    for k in ink_stack_at.len {
        guard ink_stack_n[k] == list.len else { continue; }
        var same = true;
        for i in list.len { if ink_stack_keys[ink_stack_at[k] + i] != list[i].p { same = false; } }
        if same { return ink_stack_val[k]; }
    }
    let ctx = b.ctx;
    let n_embd = m.hp.n_embd as i64;
    var res = ggml::rms_norm(ctx, ggml::reshape_3d(ctx, list[list.len - 1], n_embd, 1, b.n_tokens), 1e-6);
    if list.len > 1 {
        let rest = ink_mix_stack(b, m, list[..list.len - 1]);
        res = ggml::concat(ctx, res, rest, 1);
    }
    ink_stack_at.push(ink_stack_keys.len);
    ink_stack_n.push(list.len);
    for t in list { ink_stack_keys.push(t.p); }
    ink_stack_val.push(res);
    return res;
}

// inkling2's residual mix: the queries' softmax attention over the RMS-normed
// inputs of the blocks so far and cur, [n_queries, n_embd, n_tokens].
fn ink_mix(b: Build&, m: model::Model&, blocks: const ggml::Tensor[:], cur: ggml::Tensor, query: ggml::Tensor) -> ggml::Tensor {
    let ctx = b.ctx;
    let n_embd = m.hp.n_embd as i64;
    let n_tokens = b.n_tokens;
    // [norm(b_n-1), ..., norm(b_0), norm(cur)]
    var states = ink_mix_stack(b, m, [cur]);
    if blocks.len > 0 {
        let stack = ink_mix_stack(b, m, blocks);
        states = ggml::concat(ctx, stack, states, 1);
    }
    // one token needs no copy of the queries
    let queries = if n_tokens == 1 { query } else { ggml::repeat(ctx, query, ggml::new_tensor_3d(ctx, ggml::TYPE_F32, n_embd, ggml::ne(query, 1), n_tokens)) };
    var scores = ggml::mul_mat(ctx, states, queries);
    let n_embd_f: f32 = n_embd;
    scores = ggml::soft_max_ext(ctx, scores, ggml::NONE, 1.0 / sqrt(n_embd_f), 0.0);
    return ggml::mul_mat(ctx, scores, ggml::cont(ctx, ggml::transpose(ctx, states)));
}

// inkling2's causal convolution of cur, [channels, n_tokens], over the
// layer's last l_cache - 1 inputs (its slice of the state at offset
// channels), with a dynamic part per head (its taps from dynamic); the
// result a residual scaled down. The taps' input goes into the graph
// first and the result right after the state store, so the conv ops are
// consecutive (and a backend can fuse them).
fn ink_convolve(b: Build&, m: model::Model&, cur: ggml::Tensor, weight: ggml::Tensor, dynamic_in: ggml::Tensor, state: ggml::Tensor,
                history: ggml::Tensor, offset: i64) -> ggml::Tensor {
    let ctx = b.ctx;
    let n_tokens = b.n_tokens;
    let n_seqs = b.n_seqs;
    let n_seq_tokens = n_tokens / n_seqs;
    let n_conv = m.hp.n_shortconv_l_cache as i64;
    let n_channels = ggml::ne(cur, 0);
    if dynamic_in.p != 0 { ggml::build_forward_expand(b.gf, dynamic_in); }
    let past = ggml::view_3d(ctx, history, n_conv - 1, n_channels, n_seqs, ggml::nb(history, 1), ggml::nb(history, 2), offset * ggml::nb(history, 1));
    var x = ggml::transpose(ctx, ggml::reshape_3d(ctx, cur, n_channels, n_seq_tokens, n_seqs));
    x = ggml::concat(ctx, past, x, 0);
    // the last l_cache - 1 columns into the state's slice
    conv_state_store(b, state, x, n_conv - 1, offset * (n_conv - 1) * ggml::element_size(state));
    var out = ggml::ssm_conv(ctx, x, weight);
    out = ggml::reshape_2d(ctx, out, n_channels, n_tokens);
    if dynamic_in.p != 0 {
        let n_heads = ggml::ne(dynamic_in, 0) / n_conv;
        let dynamic = ggml::reshape_3d(ctx, dynamic_in, n_conv, n_heads, n_tokens);
        for lag in n_conv {
            let tap = ggml::view_3d(ctx, dynamic, 1, n_heads, n_tokens, ggml::nb(dynamic, 1), ggml::nb(dynamic, 2), lag * ggml::nb(dynamic, 0));
            var window = ggml::view_3d(ctx, x, n_seq_tokens, n_channels, n_seqs, ggml::nb(x, 1), ggml::nb(x, 2), (n_conv - 1 - lag) * ggml::nb(x, 0));
            window = ggml::cont(ctx, ggml::transpose(ctx, window));
            window = ggml::reshape_3d(ctx, window, n_channels / n_heads, n_heads, n_tokens);
            let term = ggml::reshape_2d(ctx, ggml::mul(ctx, window, tap), n_channels, n_tokens);
            out = ggml::add(ctx, out, term);
        }
    }
    let k: f32 = (if dynamic_in.p != 0 { 2 } else { 1 }) * n_conv + 1;
    out = ggml::scale(ctx, ggml::add(ctx, cur, out), 1.0 / sqrt(k));
    ggml::build_forward_expand(b.gf, out);
    return out;
}

// models/inkling2.cpp: attention whose scores carry a learned bias per
// relative distance and head (sinks from the input subtracted, the softmax
// with a zero sink), given to the attention by index; Q and K l2-clipped,
// K and V convolved over the previous tokens (a dynamic part per head in
// the full layers), the full layers' Q scaled by the position's log; each
// sublayer's input a softmax mix of the blocks' inputs; routed experts with
// SiTU, convolved outputs; the logits softcapped, the padded vocabulary cut.
fn build_inkling2(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    b.no_cvec = true;           // no build_cvec in its layers
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_tokens = b.n_tokens;
    let n_embd = hp.n_embd as i64;
    ink_stack_keys.clear();
    ink_stack_at.clear();
    ink_stack_n.clear();
    ink_stack_val.clear();

    // the relative positions' inputs
    b.inp.rel_pos = ggml::new_tensor_2d(ctx, ggml::TYPE_I32, b.n_kv, n_tokens);
    ggml::set_input(b.inp.rel_pos);
    b.inp.rel_pos_swa = ggml::new_tensor_2d(ctx, ggml::TYPE_I32, b.n_kv_swa, n_tokens);
    ggml::set_input(b.inp.rel_pos_swa);
    var cur = inp_embd(b, m);
    if !b.embd_in { cur = build_norm_rms(b, m, cur, m.tok_norm, -1); }     // the token rows only
    // log-scaled positions: 1 + alpha*log(max(1, (pos + 1)/floor)), times q and r of the full layers
    var tau = ggml::scale_bias(ctx, ggml::cast(ctx, b.inp.pos, ggml::TYPE_F32), 1.0, 1.0);
    let floor_f: f32 = hp.n_log_scale_floor;
    tau = ggml::log(ctx, ggml::clamp(ctx, ggml::scale(ctx, tau, 1.0 / floor_f), 1.0, 1.0 / 0.0));
    tau = ggml::reshape_3d(ctx, ggml::scale_bias(ctx, tau, hp.f_log_scale_alpha, 1.0), 1, 1, n_tokens);
    ggml::build_forward_expand(b.gf, tau);

    // one zero sink tensor per head count for the whole graph
    var zero_heads: i64[>..] = [];
    var zero_sinks: ggml::Tensor[>..] = [];
    var blocks: ggml::Tensor[>..] = [];
    for il in n_layer {
        let ly = m.layers[il];
        let swa = hp.is_swa[il];
        let n_head = hp.n_head[il] as i64;
        let n_head_kv = hp.n_head_kv[il] as i64;
        let n_embd_head = model::head_k(hp, il);
        let n_embd_k_gqa = n_embd_head * n_head_kv;
        let state = c.r[il];
        var history = build_rs(b, state, model::n_embd_r(hp));
        history = ggml::reshape_3d(ctx, history, hp.n_shortconv_l_cache as i64 - 1, hp.n_sconv_channels, b.n_seqs);
        let inpSA = cur;
        var in0 = cur;
        var in1 = cur;
        var in2 = cur;
        if ly.attn_res_query.p != 0 {
            let mixed = ink_mix(b, m, blocks, cur, ly.attn_res_query);
            in0 = ink_pick(b, mixed, 0, n_embd);
            in1 = ink_pick(b, mixed, if swa { 0 } else { 1 }, n_embd);
            in2 = ink_pick(b, mixed, if swa { 0 } else { 2 }, n_embd);
        }
        if swa {
            in0 = build_norm_rms(b, m, in0, ly.attn_norm, il);
            in1 = in0;
            in2 = in0;
        } else {
            in0 = build_norm_rms(b, m, in0, ly.attn_q_inp_norm, il);
            in1 = build_norm_rms(b, m, in1, ly.attn_k_inp_norm, il);
            in2 = build_norm_rms(b, m, in2, ly.attn_v_inp_norm, il);
        }
        var q = mm(b, ly.wq, in0);
        var k = ink_convolve(b, m, mm(b, ly.wk, in1), ly.attn_k_conv, if swa { ggml::NONE } else { mm(b, ly.attn_k_conv_proj, in1) }, state, history, 0);
        var v = ink_convolve(b, m, mm(b, ly.wv, in2), ly.attn_v_conv, if swa { ggml::NONE } else { mm(b, ly.attn_v_conv_proj, in2) }, state, history, n_embd_k_gqa);
        var r = mm(b, ly.attn_rel, in0);
        q = ink_clip(ctx, ggml::reshape_3d(ctx, q, n_embd_head, n_head, n_tokens), ly.attn_q_clip, hp.f_qk_clip);
        k = ink_clip(ctx, ggml::reshape_3d(ctx, k, n_embd_head, n_head_kv, n_tokens), ggml::NONE, hp.f_qk_clip);
        v = ggml::rms_norm(ctx, ggml::reshape_3d(ctx, v, n_embd_head, n_head_kv, n_tokens), hp.f_norm_rms_eps);
        r = ink_clip(ctx, ggml::reshape_3d(ctx, r, hp.n_relative, n_head, n_tokens), ly.attn_rel_clip, hp.f_relative_clip);
        if !swa {
            q = ggml::mul(ctx, q, tau);
            r = ggml::mul(ctx, r, tau);
        }
        let sinks_in = ggml::reshape_3d(ctx, mm(b, ly.attn_sink_proj, in0), 1, n_head, n_tokens);
        // r and the sinks first, so the PAD, MUL_MAT and SUB below are consecutive (a backend can fuse them)
        ggml::build_forward_expand(b.gf, r);
        ggml::build_forward_expand(b.gf, sinks_in);
        var bias = ggml::mul_mat(ctx, ggml::pad_ext(ctx, ly.attn_rel_bias, 0, 1, 0, 0), r);
        // the sink logit t is per query: exp(s - t)/(1 + sum(exp(s - t))) = exp(s)/(exp(t) + sum(exp(s))), with a zero sink
        bias = ggml::sub(ctx, bias, sinks_in);
        // before the KV stores, so the attention stays with its KV cache under partial offload
        ggml::build_forward_expand(b.gf, bias);
        var sinks = ggml::NONE;
        for h, zi in zero_heads { if h == n_head { sinks = zero_sinks[zi]; } }
        if sinks.p == 0 {
            sinks = ggml::fill(ctx, ggml::new_tensor_1d(ctx, ggml::TYPE_F32, n_head), 0.0);
            zero_heads.push(n_head);
            zero_sinks.push(sinks);
        }
        let rel_pos = if swa { b.inp.rel_pos_swa } else { b.inp.rel_pos };
        cur = build_kqv(b, m, c, il, q, k, v, 1.0 / sqrt(n_embd_head as f32), ggml::NONE, sinks, ggml::NONE, ggml::NONE, -1, bias, rel_pos);
        cur = ggml::mul(ctx, cur, ggml::sigmoid(ctx, mm(b, ly.attn_gate, in0)));
        cur = ink_convolve(b, m, mm(b, ly.wo, cur), ly.attn_post_conv, ggml::NONE, state, history, 2 * n_embd_k_gqa);
        if il % hp.attn_res_block_size == 0 {
            blocks.push(inpSA);
        } else {
            cur = ggml::add(ctx, inpSA, cur);
            ggml::build_forward_expand(b.gf, cur);     // right after the conv, so a backend can fuse the add into it
        }
        let ffn_inp = cur;
        cur = ggml::reshape_2d(ctx, ink_mix(b, m, blocks, cur, ly.ffn_res_query), n_embd, n_tokens);
        cur = build_norm_rms(b, m, cur, ly.ffn_norm, il);
        cur = build_moe_ffn(b, m, ly, cur, Ffn.Situ, true, hp.expert_weights_scale, model::Gating.Sigmoid,
                            ggml::NONE, ggml::NONE, -1, -1, il);
        cur = ink_convolve(b, m, cur, ly.ffn_post_conv, ggml::NONE, state, history, 2 * n_embd_k_gqa + n_embd);
        cur = ggml::add(ctx, ffn_inp, cur);
        ggml::build_forward_expand(b.gf, cur);
        cur = l_out(b, cur, il);
    }
    cur = ggml::reshape_2d(ctx, ink_mix(b, m, blocks, cur, m.output_res_query), n_embd, n_tokens);
    cur = build_norm_rms(b, m, cur, m.output_norm, -1);
    cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
    cur = lm_head(b, m, cur);
    if hp.f_final_logit_softcapping != 0.0 {
        let cap = hp.f_final_logit_softcapping;
        cur = ggml::scale(ctx, ggml::tanh(ctx, ggml::scale(ctx, cur, 1.0 / cap)), cap);
    }
    return ggml::cont(ctx, ggml::view_2d(ctx, cur, hp.n_vocab_unpadded, ggml::ne(cur, 1), ggml::nb(cur, 1), 0));
}

// llm_graph_input_la::set_input (one sequence): the ALiBi-like slope of each
// head, and the decays as exponents, from the positions relative to the
// ubatch's first.
fn set_la_inputs(b: Build&, m: model::Model&, pos: const i64[:], seqs: const u64[:]) {
    let n_head = m.hp.n_head[0] as i64;
    let n_tokens = pos.len;
    let n_seqs = b.n_seqs;
    let nst = n_tokens / n_seqs;
    // each token's sequence by its index among the ubatch's (seq_idx, the ids in order), its lowest position
    let all = seqs_all(seqs);
    fn seq_idx(t: i64) -> i64 { popcount(all & (((1 as u64) << ctz(seqs[t])) - 1)) }
    var p0: i64[..64] = [];
    for _ in popcount(all) { p0.push(rec::POS_MAX); }
    for t in n_tokens { p0[seq_idx(t)] = min(p0[seq_idx(t)], pos[t]); }
    var slopes: f32[>..] = [];
    let nh: f32 = n_head;
    let two: f32 = 2.0;
    let start = pow(two, -pow(two, -(log2(nh) - 3.0)));
    let ratio = start;
    for h in n_head {
        let hf: f32 = h;
        slopes.push(start * pow(ratio, hf));
    }
    if ggml::allocated(b.inp.la_slopes) { ggml::backend_set_f32(b.inp.la_slopes, slopes); }
    // written at each token's sequence index, as llama.cpp's llm_graph_input_la
    var q_decay: f32[>..] = [];
    var k_decay: f32[>..] = [];
    q_decay.resize(n_tokens * n_head, 0.0);
    k_decay.resize(n_tokens * n_head, 0.0);
    for sq in n_seqs {
        for i in nst {
            let t = sq * nst + i;
            let pos_rel = pos[t] - p0[seq_idx(t)];
            for h in n_head {
                let at = seq_idx(t) * n_head * nst + i * n_head + h;
                q_decay[at] = -slopes[h] * (pos_rel + 1);
                k_decay[at] = -slopes[h] * (nst - pos_rel - 1);
            }
        }
    }
    if ggml::allocated(b.inp.la_q_decay) { ggml::backend_set_f32(b.inp.la_q_decay, q_decay); }
    if ggml::allocated(b.inp.la_k_decay) { ggml::backend_set_f32(b.inp.la_k_decay, k_decay); }
    var diag: f32[>..] = [];
    diag.resize(n_seqs * n_head * nst * nst, 0.0);
    for sq in n_seqs {
        for h in n_head {
            for j in nst {
                let tj = sq * nst + j;
                let rel_j = pos[tj] - p0[seq_idx(tj)];
                for i in nst {
                    let ti = sq * nst + i;
                    let index = rel_j - (pos[ti] - p0[seq_idx(tj)]);
                    diag[seq_idx(tj) * n_head * nst * nst + h * nst * nst + j * nst + i] = if index >= 0 { -slopes[h] * index } else { NEG_INF };
                }
            }
        }
    }
    if ggml::allocated(b.inp.la_diag_decay) { ggml::backend_set_f32(b.inp.la_diag_decay, diag); }
}

// minimax-01's lightning attention layer: Q, K and V from one
// product through SiLU; the state's contribution decayed, the batch's own
// causal part with decays per pair of tokens, the new state the old one
// decayed plus the batch's keys and values; then a norm and a sigmoid gate.
fn build_lightning_attn(b: Build&, m: model::Model&, c: Context&, ly: model::Layer, cur_in: ggml::Tensor, il: i64) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_tokens = b.n_tokens;
    let n_seqs = b.n_seqs;
    let nst = n_tokens / n_seqs;
    let n_head = hp.n_head[0] as i64;
    let n_embd_head = hp.n_embd_head_v as i64;
    let n_layer = hp.n_layer as i64;
    let conv_states_all = c.r[il];
    let conv_state_all = build_rs(b, conv_states_all, model::n_embd_r(hp));
    ggml::build_forward_expand(b.gf, conv_state_all);
    let slope_scale = (1.0 - 1.0 * il / (n_layer - 1) + 1e-5) as f32;
    let slope_rate = ggml::scale(ctx, b.inp.la_slopes, slope_scale);
    let cur = ggml::reshape_4d(ctx, cur_in, ggml::ne(cur_in, 0), nst, 1, n_seqs);
    var qkv_all = mm(b, ly.wqkv, cur);
    qkv_all = ggml::silu(ctx, qkv_all);
    qkv_all = ggml::reshape_4d(ctx, qkv_all, n_embd_head * 3, n_head, nst, n_seqs);
    let es = ggml::element_size(qkv_all);
    let q = ggml::view_4d(ctx, qkv_all, n_embd_head, n_head, nst, n_seqs, ggml::nb(qkv_all, 1), ggml::nb(qkv_all, 2), ggml::nb(qkv_all, 3), 0);
    let k = ggml::view_4d(ctx, qkv_all, n_embd_head, n_head, nst, n_seqs, ggml::nb(qkv_all, 1), ggml::nb(qkv_all, 2), ggml::nb(qkv_all, 3), es * n_embd_head);
    let v = ggml::view_4d(ctx, qkv_all, n_embd_head, n_head, nst, n_seqs, ggml::nb(qkv_all, 1), ggml::nb(qkv_all, 2), ggml::nb(qkv_all, 3), 2 * es * n_embd_head);
    let la_states_all = c.s[il];
    let state = build_rs(b, la_states_all, model::n_embd_s(hp));
    let kv_old = ggml::reshape_4d(ctx, state, n_embd_head, n_embd_head, n_head, n_seqs);
    let q_decay = ggml::exp(ctx, ggml::scale(ctx, b.inp.la_q_decay, slope_scale));
    let k_decay = ggml::exp(ctx, ggml::scale(ctx, b.inp.la_k_decay, slope_scale));
    let diag_decay = ggml::exp(ctx, ggml::scale(ctx, b.inp.la_diag_decay, slope_scale));
    let q_s = ggml::mul(ctx, q, q_decay);
    let q_s_trans = ggml::permute(ctx, q_s, 0, 2, 1, 3);
    let qkv_none_diag = ggml::mul_mat(ctx, kv_old, q_s_trans);
    let q_trans = ggml::permute(ctx, q, 0, 2, 1, 3);
    let k_trans = ggml::permute(ctx, k, 0, 2, 1, 3);
    var qk = ggml::mul_mat(ctx, k_trans, q_trans);
    qk = ggml::mul(ctx, qk, diag_decay);
    let v_trans = ggml::cont(ctx, ggml::permute(ctx, v, 1, 2, 0, 3));
    let qkv_diag = ggml::mul_mat(ctx, v_trans, qk);
    var qkv = ggml::add(ctx, qkv_none_diag, qkv_diag);
    ggml::build_forward_expand(b.gf, qkv);
    let slopes_neg = ggml::scale(ctx, slope_rate, -1.0 * nst);
    let block_decay = ggml::exp(ctx, slopes_neg);
    let block_decay_3d = ggml::reshape_3d(ctx, block_decay, 1, 1, n_head);
    let kv_old_s = ggml::mul(ctx, kv_old, block_decay_3d);
    let k_after_decay = ggml::mul(ctx, k, k_decay);
    let k_after_decay_trans = ggml::cont(ctx, ggml::permute(ctx, k_after_decay, 1, 2, 0, 3));
    let kv_cur = ggml::mul_mat(ctx, k_after_decay_trans, v_trans);
    let kv_new = ggml::add(ctx, kv_old_s, kv_cur);
    ggml::build_forward_expand(b.gf, ggml::cpy(ctx, kv_new, ggml::view_1d(ctx, la_states_all, model::n_embd_s(hp) * n_seqs,
                                                                         b.rs_head * model::n_embd_s(hp) * ggml::element_size(la_states_all))));
    qkv = ggml::cont(ctx, ggml::permute(ctx, qkv, 0, 2, 1, 3));
    qkv = ggml::reshape_4d(ctx, qkv, ggml::ne(qkv, 0) * ggml::ne(qkv, 1), ggml::ne(qkv, 2), 1, ggml::ne(qkv, 3));
    let qkv_norm = build_norm_rms(b, m, qkv, ly.attn_norm_2, il);
    let g = ggml::sigmoid(ctx, mm(b, ly.attn_gate, cur));
    var out = mm(b, ly.wo, ggml::mul(ctx, g, qkv_norm));
    return ggml::reshape_2d(ctx, out, ggml::ne(out, 0), n_tokens);
}

// models/minimax-01.cpp: attention and lightning attention layers, the
// residuals the scaled normed inputs; experts alone.
fn build_minimax_01(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_tokens = b.n_tokens;
    let n_head = hp.n_head[0] as i64;
    let n_embd_head = hp.n_embd_head_v as i64;

    var inpL = inp_embd(b, m);
    b.inp.la_slopes = ggml::new_tensor_1d(ctx, ggml::TYPE_F32, n_head);
    ggml::set_input(b.inp.la_slopes);
    let n_seqs = b.n_seqs;
    let nst = n_tokens / n_seqs;
    b.inp.la_q_decay = ggml::new_tensor_4d(ctx, ggml::TYPE_F32, 1, n_head, nst, n_seqs);
    ggml::set_input(b.inp.la_q_decay);
    b.inp.la_k_decay = ggml::new_tensor_4d(ctx, ggml::TYPE_F32, 1, n_head, nst, n_seqs);
    ggml::set_input(b.inp.la_k_decay);
    b.inp.la_diag_decay = ggml::new_tensor_4d(ctx, ggml::TYPE_F32, nst, nst, n_head, n_seqs);
    ggml::set_input(b.inp.la_diag_decay);
    for il in n_layer {
        let ly = m.layers[il];
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);
        var residual = cur;
        if !hp.is_recr[il] {
            var q, k, v = build_qkv(b, m, ly, cur, il);
            q = rope(b, m, q, b.cp.freq_base, b.cp.freq_scale);
            k = rope(b, m, k, b.cp.freq_base, b.cp.freq_scale);
            cur = build_attn(b, m, c, il, ly.wo, ggml::NONE, q, k, v, 1.0 / sqrt(n_embd_head as f32));
        } else {
            cur = build_lightning_attn(b, m, c, ly, cur, il);
        }
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            residual = ggml::get_rows(ctx, residual, b.inp.out_ids);
        }
        residual = ggml::scale(ctx, residual, hp.f_residual_scale);
        let ffn_inp = ggml::add(ctx, cur, residual);
        cur = build_norm_rms(b, m, ffn_inp, ly.ffn_norm, il);
        residual = cur;
        cur = build_moe_ffn(b, m, ly, cur, Ffn.Silu, true, hp.expert_weights_scale, model::Gating.Softmax,
                            ggml::NONE, ggml::NONE, -1, -1, il);
        residual = ggml::scale(ctx, residual, hp.f_residual_scale);
        inpL = l_out(b, ggml::add(ctx, cur, residual), il);
    }
    let cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    return lm_head(b, m, cur);
}

// kimi-k3's SiTU: beta tanh(gate / beta) sigmoid(gate) times, with a linear
// beta, lb tanh(up / lb).
fn kimi_k3_situ(ctx: ggml::Ctx, gate: ggml::Tensor, up_in: ggml::Tensor, beta: f32, linear_beta: f32) -> ggml::Tensor {
    var a = ggml::scale(ctx, ggml::tanh(ctx, ggml::scale(ctx, gate, 1.0 / beta)), beta);
    a = ggml::mul(ctx, a, ggml::sigmoid(ctx, gate));
    var up = up_in;
    if linear_beta > 0.0 { up = ggml::scale(ctx, ggml::tanh(ctx, ggml::scale(ctx, up, 1.0 / linear_beta)), linear_beta); }
    return ggml::mul(ctx, a, up);
}

// kimi-k3's residual mix (res_mix): the banked layer inputs and cur, weighed
// by a softmax of the score against each's RMS norm.
fn kimi_k3_res_mix(b: Build&, m: model::Model&, stack: ggml::Tensor, cur: ggml::Tensor, score_w: ggml::Tensor) -> ggml::Tensor {
    guard stack.p != 0 else { return cur; }
    let ctx = b.ctx;
    let n_tokens = b.n_tokens;
    let n_ckpt = ggml::ne(stack, 1);
    let eps = m.hp.f_norm_rms_eps;
    var sc_src = ggml::mul(ctx, ggml::rms_norm(ctx, stack, eps), score_w);
    sc_src = ggml::sum_rows(ctx, sc_src);
    sc_src = ggml::reshape_2d(ctx, sc_src, n_ckpt, n_tokens);
    var sc_cur = ggml::mul(ctx, ggml::rms_norm(ctx, cur, eps), score_w);
    sc_cur = ggml::sum_rows(ctx, sc_cur);
    let scores = ggml::concat(ctx, sc_src, sc_cur, 0);
    let probs = ggml::soft_max(ctx, scores);
    let p_src = ggml::cont(ctx, ggml::view_2d(ctx, probs, n_ckpt, n_tokens, ggml::nb(probs, 1), 0));
    let p_cur = ggml::cont(ctx, ggml::view_2d(ctx, probs, 1, n_tokens, ggml::nb(probs, 1), ggml::nb(probs, 0) * n_ckpt));
    let out = ggml::dsv4_hc_pre(ctx, stack, p_src);
    return ggml::add(ctx, out, ggml::mul(ctx, cur, p_cur));
}

// models/kimi-k3.cpp: kimi delta attention and MLA attention without rope
// (an optional sigmoid gate on its output), SiTU feed-forwards, routed
// experts in a latent space and a shared expert; every block of
// attn_res.block_size layers banks its input, and each sublayer's input is
// mixed over the banked ones.
fn build_kimi_k3(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_tokens = b.n_tokens;
    let n_embd = hp.n_embd as i64;
    let n_embd_head_k_mla = hp.n_embd_head_k_mla as i64;
    let kv_lora_rank = hp.n_lora_kv as i64;
    let n_embd_head_qk_rope = hp.n_rot as i64;
    let n_embd_head_qk_nope = n_embd_head_k_mla - n_embd_head_qk_rope;
    let res_bs = hp.attn_res_block_size as i64;
    let use_attn_res = res_bs > 0;

    var inpL = inp_embd(b, m);
    var stack = ggml::NONE;
    var prev_sel = ggml::NONE;      // kimi-k31: the last indexer's mask
    for il in n_layer {
        let ly = m.layers[il];
        var prefix_sum = inpL;
        var cur = if use_attn_res { kimi_k3_res_mix(b, m, stack, prefix_sum, ly.attn_res_score) } else { prefix_sum };
        var banked = false;
        if use_attn_res && il % res_bs == 0 {
            // the raw layer input, not cur
            let ckpt = ggml::reshape_3d(ctx, prefix_sum, n_embd, 1, n_tokens);
            stack = if stack.p != 0 { ggml::concat(ctx, stack, ckpt, 1) } else { ckpt };
            banked = true;
        }
        cur = build_norm_rms(b, m, cur, ly.attn_norm, il);
        ggml::build_forward_expand(b.gf, cur);
        if hp.is_recr[il] {
            cur = build_kda(b, m, c, ly, cur, il);
        } else {
            let n_head = hp.n_head[il] as i64;
            let inp_gate = cur;
            var q = ggml::NONE;
            if ly.wq_a.p != 0 {
                let qr = build_norm_rms(b, m, mm(b, ly.wq_a, cur), ly.attn_q_a_norm, il);
                q = mm(b, ly.wq_b, qr);
                if hp.indexer_top_k > 0 && hp.indexer_full[il] && ly.indexer_attn_q_b.p != 0 {
                    // kimi-k31: the cells DSA's indexer keeps, the mask reused by the layers without one
                    let iq = ggml::reshape_3d(ctx, mm(b, ly.indexer_attn_q_b, qr), hp.indexer_head_size, hp.indexer_n_head, n_tokens);
                    prev_sel = build_top_k_mask(b, b.inp.mask, build_dsa_top_k(b, m, c, ly, cur, iq, il));
                }
            } else {
                q = mm(b, ly.wq, cur);
            }
            let kv_cmpr_pe = mm(b, ly.wkv_a_mqa, cur);
            let kt = ggml::tensor_type(kv_cmpr_pe);
            var kv_cmpr = ggml::view_2d(ctx, kv_cmpr_pe, kv_lora_rank, n_tokens, ggml::row_size(kt, kv_lora_rank + n_embd_head_qk_rope), 0);
            let k_pe = ggml::view_3d(ctx, kv_cmpr_pe, n_embd_head_qk_rope, 1, n_tokens,
                                     ggml::row_size(kt, kv_lora_rank + n_embd_head_qk_rope),
                                     ggml::row_size(kt, kv_lora_rank + n_embd_head_qk_rope), ggml::row_size(kt, kv_lora_rank));
            kv_cmpr = build_norm_rms(b, m, kv_cmpr, ly.attn_kv_a_norm, il);
            let qt = ggml::tensor_type(q);
            var q_nope = ggml::view_3d(ctx, q, n_embd_head_qk_nope, n_head, n_tokens, ggml::row_size(qt, n_embd_head_k_mla),
                                       ggml::row_size(qt, n_embd_head_k_mla) * n_head, 0);
            let q_pe = ggml::view_3d(ctx, q, n_embd_head_qk_rope, n_head, n_tokens, ggml::row_size(qt, n_embd_head_k_mla),
                                     ggml::row_size(qt, n_embd_head_k_mla) * n_head, ggml::row_size(qt, n_embd_head_qk_nope));
            q_nope = ggml::permute(ctx, q_nope, 0, 2, 1, 3);
            var q_nope_absorbed = mm(b, ly.wk_b, q_nope);
            q_nope_absorbed = ggml::permute(ctx, q_nope_absorbed, 0, 2, 1, 3);
            let qcur = ggml::concat(ctx, q_nope_absorbed, q_pe, 0);
            let kv3 = ggml::reshape_3d(ctx, kv_cmpr, kv_lora_rank, 1, n_tokens);
            let kcur = ggml::concat(ctx, kv3, k_pe, 0);
            var sel = ggml::NONE;
            var n_sel: i64 = -1;
            if hp.indexer_top_k > 0 {
                assert(prev_sel.p != 0);
                sel = prev_sel;
                n_sel = min(b.n_kv, hp.indexer_top_k);
            }
            var o = build_kqv(b, m, c, il, qcur, kcur, kv3, 1.0 / sqrt(n_embd_head_k_mla as f32), ggml::NONE, ggml::NONE, ly.wv_b, sel, n_sel);
            if ly.attn_gate.p != 0 { o = ggml::mul(ctx, o, ggml::sigmoid(ctx, mm(b, ly.attn_gate, inp_gate))); }
            cur = mm(b, ly.wo, o);
        }
        prefix_sum = if banked { cur } else { ggml::add(ctx, prefix_sum, cur) };
        cur = if use_attn_res { kimi_k3_res_mix(b, m, stack, prefix_sum, ly.ffn_res_score) } else { prefix_sum };
        cur = build_norm_rms(b, m, cur, ly.ffn_norm, il);
        if il < hp.n_layer_dense_lead {
            let g = mm(b, ly.ffn_gate, cur);
            let u = mm(b, ly.ffn_up, cur);
            cur = mm(b, ly.ffn_down, kimi_k3_situ(ctx, g, u, hp.situ_beta, hp.situ_linear_beta));
        } else {
            // build_latent_moe
            let identity = cur;
            let routed_in = if ly.ffn_routed_down.p != 0 { mm(b, ly.ffn_routed_down, cur) } else { cur };
            let logits = mm(b, ly.ffn_gate_inp, identity);
            var moe_out = build_moe_ffn(b, m, ly, routed_in, Ffn.Situ, hp.expert_weights_norm, hp.expert_weights_scale, hp.expert_gating_func,
                                        logits, ggml::NONE, -1, -1, il);
            if ly.ffn_routed_norm.p != 0 { moe_out = build_norm_rms(b, m, moe_out, ly.ffn_routed_norm, il); }
            if ly.ffn_routed_up.p != 0 { moe_out = mm(b, ly.ffn_routed_up, moe_out); }
            if ly.ffn_gate_shexp.p != 0 {
                let g = mm(b, ly.ffn_gate_shexp, identity);
                let u = mm(b, ly.ffn_up_shexp, identity);
                let sh = mm(b, ly.ffn_down_shexp, kimi_k3_situ(ctx, g, u, hp.situ_beta, hp.situ_linear_beta));
                moe_out = ggml::add(ctx, moe_out, sh);
            }
            cur = moe_out;
        }
        prefix_sum = ggml::add(ctx, prefix_sum, cur);
        inpL = l_out(b, prefix_sum, il);
    }
    var cur = inpL;
    if use_attn_res { cur = kimi_k3_res_mix(b, m, stack, cur, m.output_res_score); }
    cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
    cur = build_norm_rms(b, m, cur, m.output_norm, -1);
    return lm_head(b, m, cur);
}

// models/kimi-linear.cpp: MLA attention without rope, kimi delta attention;
// a dense FFN or experts and a shared expert.
fn build_kimi_linear(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_tokens = b.n_tokens;
    let n_embd_head_k_mla = hp.n_embd_head_k_mla as i64;
    let kv_lora_rank = hp.n_lora_kv as i64;
    let n_embd_head_qk_rope = hp.n_rot as i64;
    let n_embd_head_qk_nope = n_embd_head_k_mla - n_embd_head_qk_rope;

    var inpL = inp_embd(b, m);
    for il in n_layer {
        let ly = m.layers[il];
        var inpSA = inpL;
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);
        ggml::build_forward_expand(b.gf, cur);
        if hp.is_recr[il] {
            cur = build_kda(b, m, c, ly, cur, il);
        } else {
            let n_head = hp.n_head[il] as i64;
            if ly.wq.p == 0 { abort("kimi-linear with a low-rank Q: not ported yet"); }
            let q = mm(b, ly.wq, cur);
            let kv_cmpr_pe = mm(b, ly.wkv_a_mqa, cur);
            let kt = ggml::tensor_type(kv_cmpr_pe);
            var kv_cmpr = ggml::view_2d(ctx, kv_cmpr_pe, kv_lora_rank, n_tokens, ggml::row_size(kt, kv_lora_rank + n_embd_head_qk_rope), 0);
            let k_pe = ggml::view_3d(ctx, kv_cmpr_pe, n_embd_head_qk_rope, 1, n_tokens,
                                     ggml::row_size(kt, kv_lora_rank + n_embd_head_qk_rope),
                                     ggml::row_size(kt, kv_lora_rank + n_embd_head_qk_rope), ggml::row_size(kt, kv_lora_rank));
            kv_cmpr = build_norm_rms(b, m, kv_cmpr, ly.attn_kv_a_norm, il);
            let qt = ggml::tensor_type(q);
            var q_nope = ggml::view_3d(ctx, q, n_embd_head_qk_nope, n_head, n_tokens, ggml::row_size(qt, n_embd_head_k_mla),
                                       ggml::row_size(qt, n_embd_head_k_mla) * n_head, 0);
            let q_pe = ggml::view_3d(ctx, q, n_embd_head_qk_rope, n_head, n_tokens, ggml::row_size(qt, n_embd_head_k_mla),
                                     ggml::row_size(qt, n_embd_head_k_mla) * n_head, ggml::row_size(qt, n_embd_head_qk_nope));
            q_nope = ggml::permute(ctx, q_nope, 0, 2, 1, 3);
            var q_nope_absorbed = mm(b, ly.wk_b, q_nope);
            q_nope_absorbed = ggml::permute(ctx, q_nope_absorbed, 0, 2, 1, 3);
            let qcur = ggml::concat(ctx, q_nope_absorbed, q_pe, 0);
            kv_cmpr = ggml::reshape_3d(ctx, kv_cmpr, kv_lora_rank, 1, n_tokens);
            let kcur = ggml::concat(ctx, kv_cmpr, k_pe, 0);
            cur = build_attn(b, m, c, il, ly.wo, ggml::NONE, qcur, kcur, kv_cmpr, 1.0 / sqrt(n_embd_head_k_mla as f32), ggml::NONE, ly.wv_b);
        }
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpSA = ggml::get_rows(ctx, inpSA, b.inp.out_ids);
        }
        let ffn_inp = ggml::add(ctx, cur, inpSA);
        cur = build_norm_rms(b, m, ffn_inp, ly.ffn_norm, il);
        if il < hp.n_layer_dense_lead {
            cur = build_ffn_swiglu(b, ly, cur);
        } else {
            let moe_out = build_moe_ffn(b, m, ly, cur, Ffn.Silu, true, hp.expert_weights_scale, hp.expert_gating_func,
                                        ggml::NONE, ggml::NONE, -1, -1, il);
            let shexp = build_ffn_swiglu(b, model::Layer { ffn_up: ly.ffn_up_shexp, ffn_gate: ly.ffn_gate_shexp,
                                                           ffn_down: ly.ffn_down_shexp, .. }, cur);
            cur = ggml::add(ctx, moe_out, shexp);
        }
        inpL = l_out(b, ggml::add(ctx, cur, ffn_inp), il);
    }
    let cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    return lm_head(b, m, cur);
}

// models/bailingmoe3.cpp
fn build_bailingmoe3(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;

    var inpL = inp_embd(b, m);
    for il in n_layer {
        let ly = m.layers[il];
        var inpSA = inpL;
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);
        cur = if hp.is_recr[il] { build_kda(b, m, c, ly, cur, il) } else { build_bm3_mla(b, m, c, ly, cur, il) };
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpSA = ggml::get_rows(ctx, inpSA, b.inp.out_ids);
        }
        let ffn_inp = ggml::add(ctx, cur, inpSA);
        cur = build_norm_rms(b, m, ffn_inp, ly.ffn_norm, il);
        let limit = hp.swiglu_clamp_shexp[il];
        if il < hp.n_layer_dense_lead {
            cur = build_ffn_swiglu(b, ly, cur, limit);
        } else {
            let moe = build_moe_ffn(b, m, ly, cur, Ffn.Silu, hp.expert_weights_norm, hp.expert_weights_scale, hp.expert_gating_func,
                                    ggml::NONE, ggml::NONE, -1, -1, il);
            let shared = build_ffn_swiglu(b, model::Layer { ffn_up: ly.ffn_up_shexp, ffn_gate: ly.ffn_gate_shexp,
                                                            ffn_down: ly.ffn_down_shexp, .. }, cur, limit);
            cur = ggml::add(ctx, moe, shared);
        }
        inpL = l_out(b, ggml::add(ctx, cur, ffn_inp), il);
    }
    let cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    return lm_head(b, m, cur);
}

// zonos3's residual (attn_res_route): every earlier output in bank, weighed
// by a softmax of the query against each's RMS norm.
fn zonos3_res_route(b: Build&, m: model::Model&, bank: ggml::Tensor, query: ggml::Tensor) -> ggml::Tensor {
    let ctx = b.ctx;
    let n_src = ggml::ne(bank, 1);
    var scores = ggml::rms_norm(ctx, bank, m.hp.f_norm_rms_eps);
    scores = ggml::mul(ctx, scores, query);
    scores = ggml::sum_rows(ctx, scores);                                  // [1, n_src, n_tokens]
    scores = ggml::reshape_2d(ctx, scores, n_src, b.n_tokens);
    let probs = ggml::soft_max(ctx, scores);
    return ggml::dsv4_hc_pre(ctx, bank, probs);
}

fn zonos3_res_push(b: Build&, bank: ggml::Tensor, cur: ggml::Tensor) -> ggml::Tensor {
    let src = ggml::reshape_3d(b.ctx, cur, ggml::ne(cur, 0), 1, b.n_tokens);
    return if bank.p != 0 { ggml::concat(b.ctx, bank, src, 1) } else { src };
}

// zonos3's attention layer: Q normed with a weight per head and K without,
// a sigmoid gate per head on the output before its projection.
fn build_zonos3_attn(b: Build&, m: model::Model&, c: Context&, ly: model::Layer, cur: ggml::Tensor, il: i64) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_embd_head = hp.n_embd_head_v as i64;
    let n_head = hp.n_head[il] as i64;
    let n_tokens = b.n_tokens;
    var q, k, v = build_qkv(b, m, ly, cur, il);
    var gate = mm(b, ly.attn_gate, cur);
    gate = ggml::sigmoid(ctx, ggml::reshape_3d(ctx, gate, 1, n_head, n_tokens));
    q = ggml::mul(ctx, ggml::rms_norm(ctx, q, 1e-6), ly.attn_q_norm);
    k = ggml::rms_norm(ctx, k, 1e-6);
    q = rope(b, m, q, b.cp.freq_base, b.cp.freq_scale);
    k = rope(b, m, k, b.cp.freq_base, b.cp.freq_scale);
    var o = build_kqv(b, m, c, il, q, k, v, 1.0 / sqrt(n_embd_head as f32));
    o = ggml::reshape_3d(ctx, o, n_embd_head, n_head, n_tokens);
    o = ggml::mul(ctx, o, gate);
    o = ggml::reshape_2d(ctx, o, n_embd_head * n_head, n_tokens);
    return mm(b, ly.wo, o);
}

// models/zonos3.cpp: the embeddings RMS-normed; gated delta nets and gated
// attention layers, a dense FFN or experts in a latent space; each sublayer's
// input routed over every earlier output.
fn build_zonos3(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;

    var inpL = inp_embd(b, m);
    inpL = ggml::rms_norm(ctx, inpL, hp.f_norm_rms_eps);
    var bank = zonos3_res_push(b, ggml::NONE, inpL);
    for il in n_layer {
        let ly = m.layers[il];
        var cur = zonos3_res_route(b, m, bank, ly.attn_res_score);
        cur = build_norm_rms(b, m, cur, ly.attn_norm, il);
        cur = if hp.is_recr[il] { build_gated_delta_net(b, m, c, ly, cur, il) } else { build_zonos3_attn(b, m, c, ly, cur, il) };
        bank = zonos3_res_push(b, bank, cur);
        cur = zonos3_res_route(b, m, bank, ly.ffn_res_score);
        cur = build_norm_rms(b, m, cur, ly.ffn_norm, il);
        if ly.ffn_gate_inp.p == 0 {
            cur = build_ffn_swiglu(b, ly, cur);
        } else {
            let logits = mm(b, ly.ffn_gate_inp, ggml::rms_norm(ctx, cur, hp.f_norm_rms_eps));
            let latent = mm(b, ly.ffn_latent_down, cur);
            cur = build_moe_ffn(b, m, ly, latent, Ffn.Silu, hp.expert_weights_norm, hp.expert_weights_scale, hp.expert_gating_func,
                                logits, ggml::NONE, -1, -1, il);
            cur = mm(b, ly.ffn_latent_up, cur);
        }
        cur = l_out(b, cur, il);
        bank = zonos3_res_push(b, bank, cur);
    }
    var cur = zonos3_res_route(b, m, bank, m.output_res_score);
    cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
    cur = build_norm_rms(b, m, cur, m.output_norm, -1);
    return lm_head(b, m, cur);
}

// zaya1's residual: hs * s_hs + res * s_res + b
fn zaya1_residual_scale(ctx: ggml::Ctx, hs: ggml::Tensor, res: ggml::Tensor, s_hs: ggml::Tensor, s_res: ggml::Tensor,
                        bias: ggml::Tensor) -> ggml::Tensor {
    return ggml::add(ctx, ggml::mul(ctx, hs, s_hs), ggml::add(ctx, ggml::mul(ctx, res, s_res), bias));
}

// zaya1: each group of heads (Q's, K's) convolved over its own and the
// previous token's, a 2-tap convolution as two products.
fn zaya1_conv_grouped(ctx: ggml::Ctx, x_in: ggml::Tensor, w: ggml::Tensor, bias: ggml::Tensor) -> ggml::Tensor {
    let n_embd_head = ggml::ne(w, 0);
    let n_group = ggml::ne(w, 2);
    let n_t = ggml::ne(x_in, 1) - 1;
    let n_seqs = ggml::ne(x_in, 2);
    assert(ggml::ne(w, 3) == 2);
    var x = ggml::reshape_4d(ctx, x_in, n_embd_head, n_group, n_t + 1, n_seqs);
    x = ggml::permute(ctx, x, 0, 2, 1, 3);
    let x_prev = ggml::view_4d(ctx, x, n_embd_head, n_t, n_group, n_seqs, ggml::nb(x, 1), ggml::nb(x, 2), ggml::nb(x, 3), 0);
    let x_cur = ggml::view_4d(ctx, x, n_embd_head, n_t, n_group, n_seqs, ggml::nb(x, 1), ggml::nb(x, 2), ggml::nb(x, 3), ggml::nb(x, 1));
    let w_prev = ggml::view_3d(ctx, w, n_embd_head, n_embd_head, n_group, ggml::nb(w, 1), ggml::nb(w, 2), 0);
    let w_cur = ggml::view_3d(ctx, w, n_embd_head, n_embd_head, n_group, ggml::nb(w, 1), ggml::nb(w, 2), ggml::nb(w, 3));
    var y = ggml::add(ctx, ggml::mul_mat(ctx, w_prev, x_prev), ggml::mul_mat(ctx, w_cur, x_cur));
    y = ggml::add(ctx, ggml::permute(ctx, y, 0, 2, 1, 3), ggml::reshape_2d(ctx, bias, n_embd_head, n_group));
    return ggml::reshape_3d(ctx, y, n_embd_head * n_group, n_t, n_seqs);
}

// zaya1's CCA attention (build_cca_block, one sequence): Q and K convolved
// with the previous tokens' (a depthwise then a grouped convolution, their
// history in the recurrent state), plus their means; V half the token's,
// half the previous token's (kept in the other state).
fn build_zaya1_cca(b: Build&, m: model::Model&, c: Context&, ly: model::Layer, cur: ggml::Tensor, il: i64) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_tokens = b.n_tokens;
    let n_seq_tokens = n_tokens / b.n_seqs;
    let n_seqs = b.n_seqs;
    let n_embd_head = hp.n_embd_head_k as i64;
    let n_head = hp.n_head[il] as i64;
    let n_head_kv = hp.n_head_kv[il] as i64;
    let n_q = n_embd_head * n_head;
    let n_qk = hp.n_cca_qk as i64;
    let n_v_half = model::n_embd_v_gqa(hp, il) / 2;
    let n_hist = 2 * (hp.ssm_d_conv as i64 - 1);

    let q_proj, k_proj, v_raw = build_qkv_2d(b, m, ly, cur, il);
    let qk_raw = ggml::concat(ctx, q_proj, k_proj, 0);
    let es = ggml::element_size(qk_raw);
    let n_rep = n_head / n_head_kv;
    let q_raw = ggml::view_4d(ctx, qk_raw, n_embd_head, n_rep, n_head_kv, n_tokens,
                              n_embd_head * es, n_embd_head * n_rep * es, ggml::nb(qk_raw, 1), 0);
    let k_raw = ggml::view_4d(ctx, qk_raw, n_embd_head, 1, n_head_kv, n_tokens,
                              n_embd_head * es, n_embd_head * es, ggml::nb(qk_raw, 1), n_q * es);
    var q_res = ggml::scale(ctx, ggml::add(ctx, q_raw, k_raw), 0.5);    // [n_embd_head, n_rep, n_head_kv, n_tokens]
    var k_res = ggml::NONE;
    for r in n_rep {
        let q_r = ggml::view_4d(ctx, q_res, n_embd_head, 1, n_head_kv, n_tokens,
                                ggml::nb(q_res, 1), ggml::nb(q_res, 2), ggml::nb(q_res, 3), r * ggml::nb(q_res, 1));
        k_res = if k_res.p != 0 { ggml::add(ctx, k_res, q_r) } else { q_r };
    }
    k_res = ggml::scale(ctx, k_res, 1.0 / n_rep);
    q_res = ggml::reshape_3d(ctx, q_res, n_embd_head, n_head, n_tokens);
    k_res = ggml::reshape_3d(ctx, k_res, n_embd_head, n_head_kv, n_tokens);

    let conv_state = c.r[il];
    var conv_rs = build_rs(b, conv_state, model::n_embd_r(hp));
    conv_rs = ggml::reshape_3d(ctx, conv_rs, n_hist, n_qk, n_seqs);
    var qk = ggml::view_3d(ctx, qk_raw, n_qk, n_seq_tokens, n_seqs, ggml::nb(qk_raw, 1), n_seq_tokens * ggml::nb(qk_raw, 1), 0);
    qk = ggml::concat(ctx, conv_rs, ggml::transpose(ctx, qk), 0);       // [n_hist + n_seq_tokens, n_qk, n_seqs]

    let v_state = c.s[il];
    let v_rs = build_rs(b, v_state, model::n_embd_s(hp));
    let v_del_ext = ggml::concat(ctx, ggml::reshape_3d(ctx, v_rs, n_v_half, 1, n_seqs),
                                 ggml::view_3d(ctx, v_raw, n_v_half, n_seq_tokens, n_seqs, ggml::nb(v_raw, 1),
                                               n_seq_tokens * ggml::nb(v_raw, 1), n_v_half * es), 1);    // [n_v_half, n_seq_tokens + 1, n_seqs]
    // the last n_hist columns and the last delayed value become the states
    ggml::build_forward_expand(b.gf, ggml::cpy(ctx,
        ggml::view_3d(ctx, qk, n_hist, n_qk, n_seqs, ggml::nb(qk, 1), ggml::nb(qk, 2), n_seq_tokens * ggml::element_size(qk)),
        ggml::view_2d(ctx, conv_state, n_hist * n_qk, n_seqs, ggml::nb(conv_state, 1),
                      b.rs_head * ggml::row_size(ggml::tensor_type(conv_state), n_hist * n_qk))));
    ggml::build_forward_expand(b.gf, ggml::cpy(ctx,
        ggml::view_2d(ctx, v_del_ext, n_v_half, n_seqs, ggml::nb(v_del_ext, 2), n_seq_tokens * ggml::nb(v_del_ext, 1)),
        ggml::view_2d(ctx, v_state, n_v_half, n_seqs, ggml::nb(v_state, 1),
                      b.rs_head * ggml::row_size(ggml::tensor_type(v_state), n_v_half))));

    var qk_conv = ggml::ssm_conv(ctx, qk, ly.ssm_conv1d);              // [n_qk, n_seq_tokens + 1, n_seqs]
    qk_conv = ggml::add(ctx, qk_conv, ly.ssm_conv1d_b);
    qk_conv = zaya1_conv_grouped(ctx, qk_conv, ly.cca_conv_grp, ly.cca_conv_grp_b);
    qk_conv = ggml::reshape_2d(ctx, qk_conv, n_qk, n_tokens);
    let esc = ggml::element_size(qk_conv);
    var q = ggml::view_3d(ctx, qk_conv, n_embd_head, n_head, n_tokens, n_embd_head * esc, ggml::nb(qk_conv, 1), 0);
    var k = ggml::view_3d(ctx, qk_conv, n_embd_head, n_head_kv, n_tokens, n_embd_head * esc, ggml::nb(qk_conv, 1), n_q * esc);
    q = ggml::add(ctx, q, q_res);
    k = ggml::add(ctx, k, k_res);
    let head_scale = sqrt(n_embd_head as f32);
    q = ggml::scale(ctx, ggml::l2_norm(ctx, q, 1e-6), head_scale);
    k = ggml::scale(ctx, ggml::l2_norm(ctx, k, 1e-6), head_scale);
    k = ggml::mul(ctx, k, ggml::reshape_2d(ctx, ly.cca_temp, 1, n_head_kv));
    q = rope(b, m, q, b.cp.freq_base, b.cp.freq_scale);
    k = rope(b, m, k, b.cp.freq_base, b.cp.freq_scale);

    let v_prev = ggml::view_3d(ctx, v_del_ext, n_v_half, n_seq_tokens, n_seqs, ggml::nb(v_del_ext, 1), ggml::nb(v_del_ext, 2), 0);
    let v_cur = ggml::view_3d(ctx, v_raw, n_v_half, n_seq_tokens, n_seqs, ggml::nb(v_raw, 1), n_seq_tokens * ggml::nb(v_raw, 1), 0);
    var v = ggml::concat(ctx, v_cur, v_prev, 0);
    v = ggml::reshape_3d(ctx, v, n_embd_head, n_head_kv, n_tokens);
    return build_attn(b, m, c, il, ly.wo, ggml::NONE, q, k, v, 1.0 / sqrt(n_embd_head as f32));
}

// zaya1's router (build_router_moe): an MLP over the layer's input plus the
// previous layer's router state, choosing one expert or none (the "skip"
// logit beating the best expert's).
fn build_zaya1_moe(b: Build&, m: model::Model&, ly: model::Layer, cur: ggml::Tensor, router_state: ggml::Tensor&, il: i64) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_expert = hp.n_expert as i64;
    var r = ggml::add(ctx, mm(b, ly.ffn_gate_inp, cur), ly.ffn_gate_inp_b);
    if router_state.p != 0 { r = ggml::add(ctx, r, ggml::mul(ctx, router_state, ly.router_eda)); }
    router_state = r;
    r = build_norm_rms(b, m, r, ly.router_norm, il);
    r = ggml::gelu_erf(ctx, ggml::add(ctx, mm(b, ly.router_fc1, r), ly.router_fc1_b));
    r = ggml::gelu_erf(ctx, ggml::add(ctx, mm(b, ly.router_fc2, r), ly.router_fc2_b));
    let logits = mm(b, ly.router_out, r);                                   // [n_expert + 1, n_tokens]
    let probs = ggml::soft_max(ctx, logits);
    let n_rows = ggml::ne(cur, 1);
    let scores = ggml::add(ctx, probs, ly.ffn_exp_probs_b);
    let real = ggml::cont(ctx, ggml::view_2d(ctx, scores, n_expert, n_rows, ggml::nb(scores, 1), 0));
    let skip = ggml::view_2d(ctx, scores, 1, n_rows, ggml::nb(scores, 1), n_expert * ggml::element_size(scores));
    let expert = ggml::argsort_top_k(ctx, real, 1);                         // [1, n_rows]
    let best = ggml::reshape_2d(ctx, ggml::get_rows(ctx, ggml::reshape_3d(ctx, real, 1, n_expert, n_rows), expert), 1, n_rows);
    let keep = ggml::scale_bias(ctx, ggml::step(ctx, ggml::sub(ctx, skip, best)), -1.0, 1.0);
    let moe = build_moe_ffn(b, m, model::Layer { ffn_gate_up_exps: ly.ffn_gate_up_exps, ffn_down_exps: ly.ffn_down_exps, .. },
                            cur, Ffn.Silu, false, 0.0, model::Gating.Softmax, logits, expert, n_expert + 1, -1, il);
    return ggml::mul(ctx, moe, keep);
}

// models/zaya1.cpp: the embeddings scaled, CCA attention, residuals with
// scales and biases, a routed expert per token (or none).
fn build_zaya1(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;

    var cur = inp_embd(b, m);
    cur = ggml::mul(ctx, ggml::add(ctx, cur, m.res_scale_in_b), m.res_scale_in);
    var router_state = ggml::NONE;
    for il in n_layer {
        let ly = m.layers[il];
        var residual = cur;
        cur = build_norm_rms(b, m, cur, ly.attn_norm, il);
        cur = build_zaya1_cca(b, m, c, ly, cur, il);
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            residual = ggml::get_rows(ctx, residual, b.inp.out_ids);
            if router_state.p != 0 { router_state = ggml::get_rows(ctx, router_state, b.inp.out_ids); }
        }
        residual = zaya1_residual_scale(ctx, cur, residual, ly.attn_res_hs, ly.attn_resid_scale, ly.attn_resid_scale_b);
        cur = build_norm_rms(b, m, residual, ly.ffn_norm, il);
        cur = build_zaya1_moe(b, m, ly, cur, router_state, il);
        cur = zaya1_residual_scale(ctx, cur, residual, ly.ffn_res_hs, ly.ffn_resid_scale, ly.ffn_resid_scale_b);
        cur = l_out(b, cur, il);
    }
    cur = build_norm_rms(b, m, cur, m.output_norm, -1);
    return lm_head(b, m, cur);
}

// models/mimo2.cpp: Q, K and V without their biases (the graph has none),
// heads of the layer's count, a sink per head, the attention's
// output scaled; a dense FFN or experts with a selection bias.
fn build_mimo2(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_tokens = b.n_tokens;

    var inpL = inp_embd(b, m);
    for il in n_layer {
        let ly = m.layers[il];
        let n_head = hp.n_head[il] as i64;
        let n_head_kv = hp.n_head_kv[il] as i64;
        // the model's head sizes, as llama.cpp's graph (not the layer's)
        let head_k = hp.n_embd_head_k as i64;
        let head_v = hp.n_embd_head_v as i64;
        var inpSA = inpL;
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);
        var q = ggml::NONE;
        var k = ggml::NONE;
        var v = ggml::NONE;
        if ly.wqkv.p != 0 {
            let qkv = mm(b, ly.wqkv, cur);
            let ty = ggml::tensor_type(qkv);
            let row_k = ggml::row_size(ty, head_k);
            let row_v = ggml::row_size(ty, head_v);
            let row_full = ggml::nb(qkv, 1);
            let k_off = row_k * n_head;
            let v_off = k_off + row_k * n_head_kv;
            q = ggml::view_3d(ctx, qkv, head_k, n_head, n_tokens, row_k, row_full, 0);
            k = ggml::view_3d(ctx, qkv, head_k, n_head_kv, n_tokens, row_k, row_full, k_off);
            v = ggml::view_3d(ctx, qkv, head_v, n_head_kv, n_tokens, row_v, row_full, v_off);
        } else {
            q = ggml::reshape_3d(ctx, mm(b, ly.wq, cur), head_k, n_head, n_tokens);
            k = ggml::reshape_3d(ctx, mm(b, ly.wk, cur), head_k, n_head_kv, n_tokens);
            v = ggml::reshape_3d(ctx, mm(b, ly.wv, cur), head_v, n_head_kv, n_tokens);
        }
        let rp = rope_params(m, c, il);
        q = rope_rp(b, m, q, rp);
        k = rope_rp(b, m, k, rp);
        cur = build_attn(b, m, c, il, ly.wo, ggml::NONE, q, k, v, 1.0 / sqrt(head_k as f32), ly.attn_sinks);
        if hp.f_attn_value_scale != 0.0 { cur = ggml::scale(ctx, cur, hp.f_attn_value_scale); }
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpSA = ggml::get_rows(ctx, inpSA, b.inp.out_ids);
        }
        let ffn_inp = ggml::add(ctx, cur, inpSA);
        cur = build_norm_rms(b, m, ffn_inp, ly.ffn_norm, il);
        if ly.ffn_gate_inp.p == 0 {
            cur = build_ffn_swiglu(b, ly, cur);
        } else {
            cur = build_moe_ffn(b, m, ly, cur, Ffn.Silu, true, hp.expert_weights_scale, model::Gating.Sigmoid);
        }
        inpL = l_out(b, ggml::add(ctx, cur, ffn_inp), il);
    }
    let cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    return lm_head(b, m, cur);
}

// models/mellum.cpp: qwen3's attention, the sliding-window layers roped
// without YaRN; experts alone.
fn build_mellum(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_embd_head = hp.n_embd_head_v as i64;

    var inpL = inp_embd(b, m);
    for il in n_layer {
        let ly = m.layers[il];
        var inpSA = inpL;
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);
        var q, k, v = build_qkv(b, m, ly, cur, il);
        q = build_norm_rms(b, m, q, ly.attn_q_norm, il);
        k = build_norm_rms(b, m, k, ly.attn_k_norm, il);
        let rp = rope_params(m, c, il);
        q = rope_rp(b, m, q, rp);
        k = rope_rp(b, m, k, rp);
        cur = build_attn(b, m, c, il, ly.wo, ly.bo, q, k, v, 1.0 / sqrt(n_embd_head as f32));
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpSA = ggml::get_rows(ctx, inpSA, b.inp.out_ids);
        }
        let ffn_inp = ggml::add(ctx, cur, inpSA);
        cur = build_norm_rms(b, m, ffn_inp, ly.ffn_norm, il);
        cur = build_moe_ffn(b, m, ly, cur, Ffn.Silu, hp.expert_weights_norm, hp.expert_weights_scale, hp.expert_gating_func);
        inpL = l_out(b, ggml::add(ctx, cur, ffn_inp), il);
    }
    let cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    return lm_head(b, m, cur);
}

// models/laguna.cpp: qwen3's attention, a softplus gate (per head or per
// element) on its output before the projection; experts with a selection
// bias and a shared expert after the leading dense layers.
fn build_laguna(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_embd_head = hp.n_embd_head_v as i64;

    var inpL = inp_embd(b, m);
    for il in n_layer {
        let ly = m.layers[il];
        let n_head = hp.n_head[il] as i64;
        var inpSA = inpL;
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);
        var q, k, v = build_qkv(b, m, ly, cur, il);
        var gate = mm(b, ly.attn_gate, cur);
        q = build_norm_rms(b, m, q, ly.attn_q_norm, il);
        k = build_norm_rms(b, m, k, ly.attn_k_norm, il);
        let rp = rope_params(m, c, il);
        q = rope_rp(b, m, q, rp);
        k = rope_rp(b, m, k, rp);
        cur = build_kqv(b, m, c, il, q, k, v, 1.0 / sqrt(n_embd_head as f32));
        gate = ggml::softplus(ctx, gate);
        let n_tokens = ggml::ne(cur, 1);
        if ggml::ne(ly.attn_gate, 1) == n_head {
            cur = ggml::reshape_3d(ctx, cur, n_embd_head, n_head, n_tokens);
            gate = ggml::reshape_3d(ctx, gate, 1, n_head, n_tokens);
            cur = ggml::mul(ctx, cur, gate);
            cur = ggml::reshape_2d(ctx, cur, n_embd_head * n_head, n_tokens);
        } else {
            cur = ggml::mul(ctx, cur, gate);
        }
        // the last layer's output rows before wo (4c0ad42e6)
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpSA = ggml::get_rows(ctx, inpSA, b.inp.out_ids);
        }
        cur = mm(b, ly.wo, cur);
        let ffn_inp = ggml::add(ctx, cur, inpSA);
        cur = build_norm_rms(b, m, ffn_inp, ly.ffn_norm, il);
        if il >= hp.n_layer_dense_lead {
            let moe_out = build_moe_ffn(b, m, ly, cur, Ffn.Silu, hp.expert_weights_norm, hp.expert_weights_scale, hp.expert_gating_func);
            cur = ggml::add(ctx, moe_out, build_ffn_swiglu(b, model::Layer { ffn_up: ly.ffn_up_shexp, ffn_gate: ly.ffn_gate_shexp,
                                                                             ffn_down: ly.ffn_down_shexp, .. }, cur));
        } else {
            cur = build_ffn_swiglu(b, ly, cur);
        }
        inpL = l_out(b, ggml::add(ctx, cur, ffn_inp), il);
    }
    let cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    return lm_head(b, m, cur);
}

// models/pockettts.cpp: LayerNorms with biases, rope, a GELU FFN without
// gate; the logits through the embeddings' table.
fn build_pockettts(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_embd_head = hp.n_embd_head_v as i64;

    var inpL = inp_embd(b, m);
    for il in n_layer {
        let ly = m.layers[il];
        var cur = build_norm_ln(b, m, inpL, ly.attn_norm, ly.attn_norm_b, il);
        var q, k, v = build_qkv(b, m, ly, cur, il);
        q = rope(b, m, q, b.cp.freq_base, b.cp.freq_scale);
        k = rope(b, m, k, b.cp.freq_base, b.cp.freq_scale);
        cur = build_attn(b, m, c, il, ly.wo, ggml::NONE, q, k, v, 1.0 / sqrt(n_embd_head as f32));
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpL = ggml::get_rows(ctx, inpL, b.inp.out_ids);
        }
        let ffn_inp = ggml::add(ctx, cur, inpL);
        cur = build_norm_ln(b, m, ffn_inp, ly.ffn_norm, ly.ffn_norm_b, il);
        cur = build_ffn_gelu(b, ly, cur);
        inpL = l_out(b, ggml::add(ctx, cur, ffn_inp), il);
    }
    let cur = build_norm_ln(b, m, inpL, m.output_norm, m.output_norm_b, -1);
    return lm_head(b, m, cur);
}

// models/moshi.cpp: llama's layers, without the FFN's scales; the logits of
// the input-only tokens past the head's are -inf.
fn build_moshi(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_embd_head = hp.n_embd_head_v as i64;

    var inpL = inp_embd(b, m);
    for il in n_layer {
        let ly = m.layers[il];
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);
        var q, k, v = build_qkv(b, m, ly, cur, il);
        q = rope(b, m, q, b.cp.freq_base, b.cp.freq_scale);
        k = rope(b, m, k, b.cp.freq_base, b.cp.freq_scale);
        cur = build_attn(b, m, c, il, ly.wo, ggml::NONE, q, k, v, 1.0 / sqrt(n_embd_head as f32));
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpL = ggml::get_rows(ctx, inpL, b.inp.out_ids);
        }
        let ffn_inp = ggml::add(ctx, cur, inpL);
        cur = build_norm_rms(b, m, ffn_inp, ly.ffn_norm, il);
        cur = build_ffn_swiglu(b, ly, cur);
        inpL = l_out(b, ggml::add(ctx, cur, ffn_inp), il);
    }
    var cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    cur = lm_head(b, m, cur);
    let n_pad = ggml::ne(m.tok_embd, 1) - ggml::ne(m.output, 1);
    if n_pad > 0 {
        var neg_inf = ggml::scale_bias(ctx, ggml::view_1d(ctx, m.output_norm, 1, 0), 0.0, NEG_INF);
        neg_inf = ggml::repeat_4d(ctx, neg_inf, n_pad, ggml::ne(cur, 1), 1, 1);
        cur = ggml::concat(ctx, cur, neg_inf, 0);
    }
    return cur;
}

// models/maion-coder.cpp: qwen3's attention, roped on the sliding-window
// layers alone, norms after the attention and the FFN; the experts work in a
// latent space, routed on the full one.
fn build_maion_coder(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_embd_head = hp.n_embd_head_k as i64;

    var inpL = inp_embd(b, m);
    for il in n_layer {
        let ly = m.layers[il];
        var inpSA = inpL;
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);
        var q, k, v = build_qkv(b, m, ly, cur, il);
        q = build_norm_rms(b, m, q, ly.attn_q_norm, il);
        k = build_norm_rms(b, m, k, ly.attn_k_norm, il);
        if has_rope(hp, il) {
            // the rope's layers are the sliding-window ones, with their own base and scale
            let swa = hp.is_swa[il];
            let base = if swa { hp.rope_freq_base_train_swa } else { b.cp.freq_base };
            let scale = if swa { hp.rope_freq_scale_train_swa } else { b.cp.freq_scale };
            q = rope(b, m, q, base, scale);
            k = rope(b, m, k, base, scale);
        }
        cur = build_attn(b, m, c, il, ly.wo, ggml::NONE, q, k, v, 1.0 / sqrt(n_embd_head as f32));
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpSA = ggml::get_rows(ctx, inpSA, b.inp.out_ids);
        }
        cur = build_norm_rms(b, m, cur, ly.attn_post_norm, il);
        let ffn_inp = ggml::add(ctx, cur, inpSA);
        cur = build_norm_rms(b, m, ffn_inp, ly.ffn_norm, il);
        if ly.ffn_gate_inp.p == 0 {
            cur = build_ffn_swiglu(b, ly, cur);
        } else {
            let router_logits = mm(b, ly.ffn_gate_inp, cur);
            let inp_latent = mm(b, ly.ffn_latent_down, cur);
            cur = build_moe_ffn(b, m, ly, inp_latent, Ffn.Silu, true, 0.0, model::Gating.Softmax, router_logits,
                                ggml::NONE, -1, -1, il);
            cur = mm(b, ly.ffn_latent_up, cur);
        }
        cur = build_norm_rms(b, m, cur, ly.ffn_post_norm, il);
        inpL = l_out(b, ggml::add(ctx, cur, ffn_inp), il);
    }
    let cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    return lm_head(b, m, cur);
}

// models/domyn-edge.cpp: sliding windows with heads of their own size, rope
// on the layers of a pattern, Q normed without a weight, norms after the
// attention and the FFN.
fn build_domyn_edge(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;

    var inpL = inp_embd(b, m);
    for il in n_layer {
        let ly = m.layers[il];
        let n_embd_head = model::head_k(hp, il);
        var residual = inpL;
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);
        var q, k, v = build_qkv(b, m, ly, cur, il, n_embd_head);
        q = build_norm_rms(b, m, q, ggml::NONE, il);
        k = build_norm_rms(b, m, k, ly.attn_k_norm, il);
        if has_rope(hp, il) {
            q = rope(b, m, q, b.cp.freq_base, b.cp.freq_scale, ggml::NONE, model::rot(hp, il));
            k = rope(b, m, k, b.cp.freq_base, b.cp.freq_scale, ggml::NONE, model::rot(hp, il));
        }
        cur = build_attn(b, m, c, il, ly.wo, ggml::NONE, q, k, v, 1.0 / sqrt(n_embd_head as f32));
        cur = build_norm_rms(b, m, cur, ly.attn_post_norm, il);
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            residual = ggml::get_rows(ctx, residual, b.inp.out_ids);
        }
        let ffn_inp = ggml::add(ctx, cur, residual);
        cur = build_norm_rms(b, m, ffn_inp, ly.ffn_norm, il);
        cur = build_ffn_swiglu(b, ly, cur);
        cur = build_norm_rms(b, m, cur, ly.ffn_post_norm, il);
        inpL = l_out(b, ggml::add(ctx, cur, ffn_inp), il);
    }
    let cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    return lm_head(b, m, cur);
}

// models/openai-moe.cpp: sliding windows and full layers, a sink per head,
// experts with biases and OpenAI's SwiGLU, weighted by a softmax of the
// chosen ones.
fn build_gpt_oss(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_rot = hp.n_rot as i64;

    var inpL = inp_embd(b, m);
    for il in n_layer {
        let ly = m.layers[il];
        var inpSA = inpL;
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);
        var q, k, v = build_qkv(b, m, ly, cur, il);
        let swa = hp.is_swa[il];
        q = rope(b, m, q, if swa { hp.rope_freq_base_train_swa } else { b.cp.freq_base },
                 if swa { hp.rope_freq_scale_train_swa } else { b.cp.freq_scale });
        k = rope(b, m, k, if swa { hp.rope_freq_base_train_swa } else { b.cp.freq_base },
                 if swa { hp.rope_freq_scale_train_swa } else { b.cp.freq_scale });
        cur = build_attn(b, m, c, il, ly.wo, ly.bo, q, k, v, 1.0 / sqrt(n_rot as f32), ly.attn_sinks);
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpSA = ggml::get_rows(ctx, inpSA, b.inp.out_ids);
        }
        let ffn_inp = ggml::add(ctx, cur, inpSA);
        cur = build_norm_rms(b, m, ffn_inp, ly.attn_post_norm, il);
        cur = build_moe_ffn(b, m, ly, cur, Ffn.SwigluOai, false, hp.expert_weights_scale, model::Gating.SoftmaxWeight,
                            ggml::NONE, ggml::NONE, -1, -1, il);
        inpL = l_out(b, ggml::add(ctx, cur, ffn_inp), il);
    }
    let cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    return lm_head(b, m, cur);
}

// models/granite-swa.cpp: granite's graph with sliding windows, a sink per
// head, rope on the layers of its pattern (with the global base), experts
// and a shared expert (SwiGLU over the halves of its up).
fn build_granite_swa(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_embd = hp.n_embd as i64;
    let n_embd_head = hp.n_embd_head_v as i64;
    let kq_scale: f32 = if hp.f_attention_scale == 0.0 { 1.0 / sqrt(n_embd_head as f32) } else { hp.f_attention_scale };

    var inpL = inp_embd(b, m);
    for il in n_layer {
        let ly = m.layers[il];
        if il > 0 && hp.deepstack_map[il] >= 0 {
            let ds = ggml::view_2d(ctx, b.t_inp_embd, n_embd, b.n_tokens, ggml::nb(b.t_inp_embd, 1), hp.deepstack_map[il] * n_embd * 4);
            inpL = ggml::add(ctx, inpL, ds);
        }
        var inpSA = inpL;
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);
        var q, k, v = build_qkv(b, m, ly, cur, il);
        if has_rope(hp, il) {
            let factors = rope_factors(m, c, ly);
            q = rope(b, m, q, b.cp.freq_base, b.cp.freq_scale, factors);
            k = rope(b, m, k, b.cp.freq_base, b.cp.freq_scale, factors);
        }
        cur = build_attn(b, m, c, il, ly.wo, ly.bo, q, k, v, kq_scale, ly.attn_sinks);
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpSA = ggml::get_rows(ctx, inpSA, b.inp.out_ids);
        }
        if hp.f_residual_scale != 0.0 { cur = ggml::scale(ctx, cur, hp.f_residual_scale); }
        let ffn_inp = ggml::add(ctx, cur, inpSA);
        cur = build_norm_rms(b, m, ffn_inp, ly.ffn_norm, il);
        if ly.ffn_gate_inp.p == 0 {
            cur = build_ffn_swiglu(b, ly, cur);
        } else {
            let moe_out = build_moe_ffn(b, m, ly, cur, Ffn.Silu, true, hp.expert_weights_scale, model::Gating.Softmax,
                                        ggml::NONE, ggml::NONE, -1, -1, il);
            if hp.n_ff_shexp > 0 {
                let shexp = mm(b, ly.ffn_down_shexp, ggml::swiglu(ctx, mm(b, ly.ffn_up_shexp, cur)));
                cur = ggml::add(ctx, moe_out, shexp);
            } else {
                cur = moe_out;
            }
        }
        if hp.f_residual_scale != 0.0 { cur = ggml::scale(ctx, cur, hp.f_residual_scale); }
        inpL = l_out(b, ggml::add(ctx, cur, ffn_inp), il);
    }
    let cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    return ggml::scale(ctx, lm_head(b, m, cur), 1.0 / hp.f_logit_scale);
}

// models/ricursive.cpp: the embeddings scaled; sliding windows (roped) and
// full layers; the values from the norm mixed with the embeddings, a sigmoid
// gate before the output projection; norms after both halves; a clamped
// SwiGLU.
fn build_ricursive(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_embd_head = hp.n_embd_head_v as i64;
    let n_tokens = b.n_tokens;

    var inpL = inp_embd(b, m);
    let inp_vres = inpL;
    for il in n_layer {
        let ly = m.layers[il];
        var inpSA = inpL;
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);
        var attn_in = cur;
        var q = mm(b, ly.wq, attn_in);
        var k = mm(b, ly.wk, attn_in);
        var v_in = attn_in;
        if ly.attn_vres_lambda.p != 0 {
            let mix = ggml::sigmoid(ctx, ly.attn_vres_lambda);
            v_in = ggml::add(ctx, inp_vres, ggml::mul(ctx, ggml::sub(ctx, attn_in, inp_vres), mix));
        }
        var v = mm(b, ly.wv, v_in);
        q = ggml::reshape_3d(ctx, q, n_embd_head, hp.n_head[il], n_tokens);
        k = ggml::reshape_3d(ctx, k, n_embd_head, hp.n_head_kv[il], n_tokens);
        v = ggml::reshape_3d(ctx, v, n_embd_head, hp.n_head_kv[il], n_tokens);
        q = build_norm_rms(b, m, q, ly.attn_q_norm, il);
        k = build_norm_rms(b, m, k, ly.attn_k_norm, il);
        if has_rope(hp, il) {
            q = rope(b, m, q, hp.rope_freq_base_train_swa, hp.rope_freq_scale_train_swa);
            k = rope(b, m, k, hp.rope_freq_base_train_swa, hp.rope_freq_scale_train_swa);
        }
        cur = build_kqv(b, m, c, il, q, k, v, 1.0 / sqrt(n_embd_head as f32));
        // the last layer's output rows before the gate and wo (3bf411934)
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpSA = ggml::get_rows(ctx, inpSA, b.inp.out_ids);
            if ly.attn_gate.p != 0 { attn_in = ggml::get_rows(ctx, attn_in, b.inp.out_ids); }
        }
        if ly.attn_gate.p != 0 { cur = ggml::mul(ctx, cur, ggml::sigmoid(ctx, mm(b, ly.attn_gate, attn_in))); }
        cur = mm(b, ly.wo, cur);
        cur = build_norm_rms(b, m, cur, ly.attn_post_norm, il);
        let ffn_inp = ggml::add(ctx, cur, inpSA);
        cur = build_norm_rms(b, m, ffn_inp, ly.ffn_norm, il);
        let gate = mm(b, ly.ffn_gate, cur);
        let up = mm(b, ly.ffn_up, cur);
        cur = if hp.swiglu_clamp[il] > 0.0 { ggml::swiglu_clamp(ctx, gate, up, hp.swiglu_clamp[il]) } else { ggml::swiglu_split(ctx, gate, up) };
        cur = mm(b, ly.ffn_down, cur);
        cur = build_norm_rms(b, m, cur, ly.ffn_post_norm, il);
        inpL = l_out(b, ggml::add(ctx, cur, ffn_inp), il);
    }
    let cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    return lm_head(b, m, cur);
}

// models/maple.cpp: sliding windows (roped) and full layers, Q/K norms,
// experts with a clamped SwiGLU.
fn build_maple(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_embd_head = hp.n_embd_head_k as i64;

    var inpL = inp_embd(b, m);
    for il in n_layer {
        let ly = m.layers[il];
        var inpSA = inpL;
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);
        var q, k, v = build_qkv(b, m, ly, cur, il);
        q = build_norm_rms(b, m, q, ly.attn_q_norm, il);
        k = build_norm_rms(b, m, k, ly.attn_k_norm, il);
        if has_rope(hp, il) {
            q = rope(b, m, q, hp.rope_freq_base_train_swa, hp.rope_freq_scale_train_swa);
            k = rope(b, m, k, hp.rope_freq_base_train_swa, hp.rope_freq_scale_train_swa);
        }
        cur = build_attn(b, m, c, il, ly.wo, ggml::NONE, q, k, v, 1.0 / sqrt(n_embd_head as f32));
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpSA = ggml::get_rows(ctx, inpSA, b.inp.out_ids);
        }
        let ffn_inp = ggml::add(ctx, cur, inpSA);
        cur = build_norm_rms(b, m, ffn_inp, ly.ffn_norm, il);
        cur = build_moe_ffn(b, m, ly, cur, Ffn.Silu, true, 1.0, model::Gating.Softmax, ggml::NONE, ggml::NONE, -1, -1, il);
        inpL = l_out(b, ggml::add(ctx, cur, ffn_inp), il);
    }
    let cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    return lm_head(b, m, cur);
}

// models/grovemoe.cpp: qwen3's attention; the experts, then the chunk
// experts on their output, scaled and added.
fn build_grovemoe(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_embd_head = hp.n_embd_head_v as i64;
    let n_chunk_expert = hp.n_expert as i64 / hp.n_group_experts;
    let n_used = hp.n_expert_used as i64;

    var inpL = inp_embd(b, m);
    for il in n_layer {
        let ly = m.layers[il];
        var inpSA = inpL;
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);
        var q, k, v = build_qkv(b, m, ly, cur, il);
        q = build_norm_rms(b, m, q, ly.attn_q_norm, il);
        q = rope(b, m, q, b.cp.freq_base, b.cp.freq_scale);
        k = build_norm_rms(b, m, k, ly.attn_k_norm, il);
        k = rope(b, m, k, b.cp.freq_base, b.cp.freq_scale);
        cur = build_attn(b, m, c, il, ly.wo, ly.bo, q, k, v, 1.0 / sqrt(n_embd_head as f32));
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpSA = ggml::get_rows(ctx, inpSA, b.inp.out_ids);
        }
        let ffn_inp = ggml::add(ctx, cur, inpSA);
        cur = build_norm_rms(b, m, ffn_inp, ly.ffn_norm, il);
        let probs = mm(b, ly.ffn_gate_inp, cur);       // [n_expert, n_tokens]
        // the adjugate experts take the same input as the experts, not their output
        let moe_inp = cur;
        cur = build_moe_ffn(b, m, ly, moe_inp, Ffn.Silu, true, hp.expert_weights_scale, model::Gating.Softmax, probs);
        let chunks = model::Layer { ffn_up_exps: ly.ffn_up_chexps, ffn_gate_exps: ly.ffn_gate_chexps,
                                    ffn_down_exps: ly.ffn_down_chexps, .. };
        let moe_out = build_moe_ffn(b, m, chunks, moe_inp, Ffn.Silu, true, hp.expert_weights_scale, model::Gating.Softmax, probs,
                                    ggml::NONE, n_chunk_expert, n_used);
        cur = ggml::add(ctx, cur, ggml::scale(ctx, moe_out, hp.expert_group_scale));
        inpL = l_out(b, ggml::add(ctx, cur, ffn_inp), il);
    }
    let cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    return lm_head(b, m, cur);
}

// models/bienenelfe1.cpp: sliding windows (with rope) and full layers
// (without), norms after the attention and the feed-forward, the experts
// chosen by the biased router's logits, a shared expert.
fn build_bienenelfe1(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_embd_head = hp.n_embd_head_v as i64;

    var inpL = inp_embd(b, m);
    for il in n_layer {
        let ly = m.layers[il];
        var residual = inpL;
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);
        var q, k, v = build_qkv(b, m, ly, cur, il);
        q = build_norm_rms(b, m, q, ly.attn_q_norm, il);
        k = build_norm_rms(b, m, k, ly.attn_k_norm, il);
        if has_rope(hp, il) {
            q = rope(b, m, q, hp.rope_freq_base_train_swa, hp.rope_freq_scale_train_swa);
            k = rope(b, m, k, hp.rope_freq_base_train_swa, hp.rope_freq_scale_train_swa);
        }
        cur = build_attn(b, m, c, il, ly.wo, ggml::NONE, q, k, v, 1.0 / sqrt(n_embd_head as f32));
        cur = build_norm_rms(b, m, cur, ly.attn_post_norm, il);
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            residual = ggml::get_rows(ctx, residual, b.inp.out_ids);
        }
        let ffn_inp = ggml::add(ctx, cur, residual);
        cur = build_norm_rms(b, m, ffn_inp, ly.ffn_norm, il);
        let logits = mm(b, ly.ffn_gate_inp, cur);
        let selection = ggml::add(ctx, logits, ly.ffn_exp_probs_b);
        let selected = ggml::argsort_top_k(ctx, selection, hp.n_expert_used as i32);
        let moe_out = build_moe_ffn(b, m, ly, cur, Ffn.Silu, hp.expert_weights_norm,
                                    1.0, hp.expert_gating_func, logits, selected);
        let shared = build_ffn_swiglu(b, model::Layer { ffn_up: ly.ffn_up_shexp, ffn_gate: ly.ffn_gate_shexp,
                                                        ffn_down: ly.ffn_down_shexp, .. }, cur);
        cur = ggml::add(ctx, moe_out, shared);
        cur = build_norm_rms(b, m, cur, ly.ffn_post_norm, il);
        inpL = l_out(b, ggml::add(ctx, cur, ffn_inp), il);
    }
    let cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    return lm_head(b, m, cur);
}

// models/cogvlm.cpp: the text's weights or, for embeddings, the visual
// expert's; a plain rope (no YaRN, no factors); every token's logits, as
// its graph does not pick the outputs.
fn build_cogvlm(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_embd = hp.n_embd as i64;
    let n_embd_head = hp.n_embd_head_v as i64;
    let n_tokens = b.n_tokens;
    let is_text = !b.embd_in;
    fn rope_plain(x: ggml::Tensor) -> ggml::Tensor {
        return ggml::rope_ext(ctx, x, b.inp.pos, ggml::NONE, hp.n_rot as i32, hp.rope_type, 0, 10000.0, 1.0, 0.0, 1.0, 0.0, 0.0);
    }

    var inpL = inp_embd(b, m);
    for il in n_layer {
        let ly = m.layers[il];
        let wqkv = if is_text { ly.wqkv } else { ly.visexp_attn_wqkv };
        let wo = if is_text { ly.wo } else { ly.visexp_attn_wo };
        let inpSA = inpL;
        var cur = build_norm_rms(b, m, inpSA, ly.attn_norm, il);
        let qkv = mm(b, wqkv, cur);
        let es = ggml::element_size(qkv);
        var q = ggml::view_3d(ctx, qkv, n_embd_head, hp.n_head[il], n_tokens, n_embd_head * 4, ggml::nb(qkv, 1), 0);
        var k = ggml::view_3d(ctx, qkv, n_embd_head, hp.n_head_kv[il], n_tokens, n_embd_head * 4, ggml::nb(qkv, 1), n_embd * es);
        let v = ggml::view_3d(ctx, qkv, n_embd_head, hp.n_head_kv[il], n_tokens, n_embd_head * 4, ggml::nb(qkv, 1), 2 * n_embd * es);
        q = rope_plain(q);
        k = rope_plain(k);
        cur = build_attn(b, m, c, il, wo, ggml::NONE, q, k, v, 1.0 / sqrt(n_embd_head as f32));
        let ffn_inp = ggml::add(ctx, cur, inpSA);
        cur = build_norm_rms(b, m, ffn_inp, ly.ffn_norm, il);
        let ffn = if is_text { ly } else { model::Layer { ffn_up: ly.visexp_ffn_up, ffn_gate: ly.visexp_ffn_gate,
                                                          ffn_down: ly.visexp_ffn_down, .. } };
        cur = build_ffn_swiglu(b, ffn, cur);
        inpL = l_out(b, ggml::add(ctx, cur, ffn_inp), il);
    }
    let cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    return lm_head(b, m, cur);
}

// models/arctic.cpp: the dense feed-forward on the attention's output, the
// experts on the layer's input, normed apart, both added.
fn build_arctic(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_embd_head = hp.n_embd_head_v as i64;

    var inpL = inp_embd(b, m);
    for il in n_layer {
        let ly = m.layers[il];
        var inpSA = inpL;
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);
        var q, k, v = build_qkv(b, m, ly, cur, il);
        q = rope(b, m, q, b.cp.freq_base, b.cp.freq_scale);
        k = rope(b, m, k, b.cp.freq_base, b.cp.freq_scale);
        cur = build_attn(b, m, c, il, ly.wo, ggml::NONE, q, k, v, 1.0 / sqrt(n_embd_head as f32));
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpSA = ggml::get_rows(ctx, inpSA, b.inp.out_ids);
        }
        let ffn_inp = ggml::add(ctx, cur, inpSA);
        cur = build_norm_rms(b, m, ffn_inp, ly.ffn_norm, il);
        cur = build_ffn_swiglu(b, ly, cur);
        let ffn_out = ggml::add(ctx, cur, ffn_inp);
        cur = build_norm_rms(b, m, inpSA, ly.ffn_norm_exps, il);
        cur = build_moe_ffn(b, m, ly, cur, Ffn.Silu, true, hp.expert_weights_scale, model::Gating.Softmax);
        inpL = l_out(b, ggml::add(ctx, cur, ffn_out), il);
    }
    let cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    return lm_head(b, m, cur);
}

// models/grok.cpp: embeddings and logits scaled, norms after the attention
// and the feed-forward, GELU experts averaged with an optional dense
// feed-forward, a final softcap.
fn build_grok(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;

    var inpL = inp_embd(b, m);
    for il in n_layer {
        let ly = m.layers[il];
        var inpSA = inpL;
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);
        var q, k, v = build_qkv(b, m, ly, cur, il);
        q = rope(b, m, q, b.cp.freq_base, b.cp.freq_scale);
        k = rope(b, m, k, b.cp.freq_base, b.cp.freq_scale);
        cur = build_attn(b, m, c, il, ly.wo, ly.bo, q, k, v, 1.0);
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpSA = ggml::get_rows(ctx, inpSA, b.inp.out_ids);
        }
        cur = build_norm_rms(b, m, cur, ly.attn_post_norm, il);
        let ffn_inp = ggml::add(ctx, cur, inpSA);
        cur = build_norm_rms(b, m, ffn_inp, ly.ffn_norm, il);
        let moe_out = build_moe_ffn(b, m, ly, cur, Ffn.Gelu, true, hp.expert_weights_scale, model::Gating.Softmax);
        if ly.ffn_up.p != 0 {
            // GELU with a parallel gate (build_ffn, LLM_FFN_GELU, LLM_FFN_PAR)
            let up = mm(b, ly.ffn_up, cur);
            let ffn_out = mm(b, ly.ffn_down, ggml::geglu_split(ctx, mm(b, ly.ffn_gate, cur), up));
            cur = ggml::scale(ctx, ggml::add(ctx, ffn_out, moe_out), (sqrt(2.0) / 2.0) as f32);
        } else {
            cur = moe_out;
        }
        cur = build_norm_rms(b, m, cur, ly.ffn_post_norm, il);
        inpL = l_out(b, ggml::add(ctx, cur, ffn_inp), il);
    }
    var cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    cur = ggml::scale(ctx, lm_head(b, m, cur), hp.f_logit_scale);
    if hp.f_final_logit_softcapping != 0.0 {
        cur = ggml::scale(ctx, cur, 1.0 / hp.f_final_logit_softcapping);
        cur = ggml::tanh(ctx, cur);
        cur = ggml::scale(ctx, cur, hp.f_final_logit_softcapping);
    }
    return cur;
}

// models/falcon.cpp: the feed-forward reads the attention's norm, not its
// output; both added to the layer's input.
fn build_falcon(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_embd_head = hp.n_embd_head_v as i64;

    var inpL = inp_embd(b, m);
    for il in n_layer {
        let ly = m.layers[il];
        var attn_norm = build_norm_ln(b, m, inpL, ly.attn_norm, ly.attn_norm_b, il);
        var cur = if ly.attn_norm_2.p != 0 { build_norm_ln(b, m, inpL, ly.attn_norm_2, ly.attn_norm_2_b, il) } else { attn_norm };
        var q, k, v = build_qkv(b, m, ly, cur, il);
        q = rope(b, m, q, b.cp.freq_base, b.cp.freq_scale);
        k = rope(b, m, k, b.cp.freq_base, b.cp.freq_scale);
        cur = build_attn(b, m, c, il, ly.wo, ggml::NONE, q, k, v, 1.0 / sqrt(n_embd_head as f32));
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpL = ggml::get_rows(ctx, inpL, b.inp.out_ids);
            attn_norm = ggml::get_rows(ctx, attn_norm, b.inp.out_ids);
        }
        let ffn_inp = cur;
        cur = build_ffn_gelu(b, ly, attn_norm);
        cur = ggml::add(ctx, cur, ffn_inp);
        inpL = l_out(b, ggml::add(ctx, cur, inpL), il);
    }
    let cur = build_norm_ln(b, m, inpL, m.output_norm, m.output_norm_b, -1);
    return lm_head(b, m, cur);
}

// models/plamo.cpp: attention and feed-forward side by side, on the same
// normed input.
fn build_plamo(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_embd_head = hp.n_embd_head_v as i64;
    assert(n_embd_head == hp.n_embd_head_k && n_embd_head == hp.n_rot);

    var inpL = inp_embd(b, m);
    for il in n_layer {
        let ly = m.layers[il];
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);
        var sa_inp = cur;
        var q, k, v = build_qkv(b, m, ly, cur, il);
        q = rope(b, m, q, b.cp.freq_base, b.cp.freq_scale);
        k = rope(b, m, k, b.cp.freq_base, b.cp.freq_scale);
        cur = build_attn(b, m, c, il, ly.wo, ggml::NONE, q, k, v, 1.0 / sqrt(n_embd_head as f32));
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            sa_inp = ggml::get_rows(ctx, sa_inp, b.inp.out_ids);
            inpL = ggml::get_rows(ctx, inpL, b.inp.out_ids);
        }
        let sa_out = cur;
        cur = build_ffn_swiglu(b, ly, sa_inp);
        cur = ggml::add(ctx, cur, sa_out);
        inpL = l_out(b, ggml::add(ctx, cur, inpL), il);
    }
    let cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    return lm_head(b, m, cur);
}

// models/olmoe.cpp: Q and K normed over all their heads at once, before
// the rope; experts with unnormalized weights.
fn build_olmoe(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_embd_head = hp.n_embd_head_v as i64;
    assert(n_embd_head == hp.n_embd_head_k && n_embd_head == hp.n_rot);
    let n_tokens = b.n_tokens;

    var inpL = inp_embd(b, m);
    for il in n_layer {
        let ly = m.layers[il];
        var inpSA = inpL;
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);
        var q, k, v = build_qkv_2d(b, m, ly, cur, il);
        q = build_norm_rms(b, m, q, ly.attn_q_norm, il);
        k = build_norm_rms(b, m, k, ly.attn_k_norm, il);
        q = ggml::reshape_3d(ctx, q, n_embd_head, hp.n_head[il], n_tokens);
        k = ggml::reshape_3d(ctx, k, n_embd_head, hp.n_head_kv[il], n_tokens);
        v = ggml::reshape_3d(ctx, v, n_embd_head, hp.n_head_kv[il], n_tokens);
        q = rope(b, m, q, b.cp.freq_base, b.cp.freq_scale);
        k = rope(b, m, k, b.cp.freq_base, b.cp.freq_scale);
        cur = build_attn(b, m, c, il, ly.wo, ggml::NONE, q, k, v, 1.0 / sqrt(n_embd_head as f32));
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpSA = ggml::get_rows(ctx, inpSA, b.inp.out_ids);
        }
        let ffn_inp = ggml::add(ctx, cur, inpSA);
        cur = build_norm_rms(b, m, ffn_inp, ly.ffn_norm, il);
        // minimax-m2: the weights normalized, its own gating
        let mm2 = hp.arch == model::Arch.MinimaxM2;
        cur = build_moe_ffn(b, m, ly, cur, Ffn.Silu, mm2, hp.expert_weights_scale,
                            if mm2 { hp.expert_gating_func } else { model::Gating.Softmax }, ggml::NONE, ggml::NONE, -1, -1, il);
        inpL = l_out(b, ggml::add(ctx, cur, ffn_inp), il);
    }
    let cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    return lm_head(b, m, cur);
}

// models/glm4-moe.cpp: optional Q/K norms before the rope (M-RoPE with
// rope sections), a norm after the attention, experts and shared experts.
fn build_glm4moe(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_embd_head = hp.n_embd_head_v as i64;
    assert(n_embd_head == hp.n_embd_head_k);
    let use_mrope = hp.rope_type == ggml::ROPE_TYPE_MROPE;
    if b.embd_in && !use_mrope { abort("This GGUF does not support multimodal. Please reconvert it."); }

    var inpL = inp_embd(b, m);
    for il in n_layer {
        let ly = m.layers[il];
        var inpSA = inpL;
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);
        var q, k, v = build_qkv(b, m, ly, cur, il);
        if ly.attn_q_norm.p != 0 { q = build_norm_rms(b, m, q, ly.attn_q_norm, il); }
        if ly.attn_k_norm.p != 0 { k = build_norm_rms(b, m, k, ly.attn_k_norm, il); }
        if use_mrope {
            q = rope_multi(b, m, q);
            k = rope_multi(b, m, k);
        } else {
            q = rope(b, m, q, b.cp.freq_base, b.cp.freq_scale);
            k = rope(b, m, k, b.cp.freq_base, b.cp.freq_scale);
        }
        cur = build_attn(b, m, c, il, ly.wo, ggml::NONE, q, k, v, 1.0 / sqrt(n_embd_head as f32));
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpSA = ggml::get_rows(ctx, inpSA, b.inp.out_ids);
        }
        let ffn_inp = ggml::add(ctx, cur, inpSA);
        cur = build_norm_rms(b, m, ffn_inp, ly.attn_post_norm, il);
        if il < hp.n_layer_dense_lead {
            cur = build_ffn_swiglu(b, ly, cur);
        } else {
            let routed_out = build_moe_ffn(b, m, ly, cur, Ffn.Silu, hp.expert_weights_norm, hp.expert_weights_scale,
                                           hp.expert_gating_func, ggml::NONE, ggml::NONE, -1, -1, il);
            // without shared experts build_ffn has no weights: the activation alone
            let shared_out = if ly.ffn_up_shexp.p == 0 { ggml::silu(ctx, cur) } else {
                build_ffn_swiglu(b, model::Layer { ffn_up: ly.ffn_up_shexp, ffn_gate: ly.ffn_gate_shexp, ffn_down: ly.ffn_down_shexp, .. }, cur)
            };
            cur = ggml::add(ctx, routed_out, shared_out);
        }
        inpL = l_out(b, ggml::add(ctx, cur, ffn_inp), il);
    }
    let cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    return lm_head(b, m, cur);
}

// models/glm4.cpp
fn build_glm4(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_embd_head = hp.n_embd_head_v as i64;
    assert(n_embd_head == hp.n_embd_head_k);
    let use_mrope = hp.rope_type == ggml::ROPE_TYPE_MROPE;

    var inpL = inp_embd(b, m);
    for il in n_layer {
        let ly = m.layers[il];
        var inpSA = inpL;
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);
        var q, k, v = build_qkv(b, m, ly, cur, il);
        if use_mrope {
            q = rope_multi(b, m, q);
            k = rope_multi(b, m, k);
        } else {
            q = rope(b, m, q, b.cp.freq_base, b.cp.freq_scale);
            k = rope(b, m, k, b.cp.freq_base, b.cp.freq_scale);
        }
        cur = build_attn(b, m, c, il, ly.wo, ggml::NONE, q, k, v, 1.0 / sqrt(n_embd_head as f32));
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpSA = ggml::get_rows(ctx, inpSA, b.inp.out_ids);
        }
        cur = build_norm_rms(b, m, cur, ly.attn_post_norm, il);
        let ffn_inp = ggml::add(ctx, cur, inpSA);
        cur = build_norm_rms(b, m, ffn_inp, ly.ffn_norm, il);
        cur = mm(b, ly.ffn_down, ggml::swiglu(ctx, mm(b, ly.ffn_up, cur)));
        cur = build_norm_rms(b, m, cur, ly.ffn_post_norm, il);
        inpL = l_out(b, ggml::add(ctx, cur, ffn_inp), il);
    }
    let cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    return lm_head(b, m, cur);
}

// models/afmoe.cpp
fn build_afmoe(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_embd_head = hp.n_embd_head_v as i64;
    let kq_scale = 1.0 / sqrt(n_embd_head as f32);

    var inpL = inp_embd(b, m);
    inpL = ggml::scale(ctx, inpL, sqrt(hp.n_embd as f32));
    for il in n_layer {
        let ly = m.layers[il];
        let freq_base = if hp.is_swa[il] { hp.rope_freq_base_train_swa } else { b.cp.freq_base };
        let freq_scale = if hp.is_swa[il] { hp.rope_freq_scale_train_swa } else { b.cp.freq_scale };
        var inpSA = inpL;
        let use_rope = hp.n_no_rope_layer_step > 0 && (il + 1) % hp.n_no_rope_layer_step != 0;
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);
        var q, k, v = build_qkv(b, m, ly, cur, il);
        var gate = mm(b, ly.attn_gate, cur);
        q = build_norm_rms(b, m, q, ly.attn_q_norm, il);
        k = build_norm_rms(b, m, k, ly.attn_k_norm, il);
        if use_rope {
            q = rope(b, m, q, freq_base, freq_scale);
            k = rope(b, m, k, freq_base, freq_scale);
        }
        cur = build_kqv(b, m, c, il, q, k, v, kq_scale);
        cur = ggml::mul(ctx, cur, ggml::sigmoid(ctx, gate));
        // the last layer's output rows before wo (4c0ad42e6)
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpSA = ggml::get_rows(ctx, inpSA, b.inp.out_ids);
        }
        cur = mm(b, ly.wo, cur);
        cur = build_norm_rms(b, m, cur, ly.attn_post_norm, il);
        let ffn_inp = ggml::add(ctx, cur, inpSA);
        cur = build_norm_rms(b, m, ffn_inp, ly.ffn_norm, il);
        if il >= hp.n_layer_dense_lead {
            let moe_out = build_moe_ffn(b, m, ly, cur, Ffn.Silu, hp.expert_weights_norm, hp.expert_weights_scale, hp.expert_gating_func);
            cur = if hp.n_expert_shared > 0 {
                ggml::add(ctx, moe_out, build_ffn_swiglu(b, model::Layer { ffn_up: ly.ffn_up_shexp, ffn_gate: ly.ffn_gate_shexp,
                                                                           ffn_down: ly.ffn_down_shexp, .. }, cur))
            } else { moe_out };
        } else {
            cur = build_ffn_swiglu(b, ly, cur);
        }
        cur = build_norm_rms(b, m, cur, ly.ffn_post_norm, il);
        inpL = l_out(b, ggml::add(ctx, cur, ffn_inp), il);
    }
    let cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    return lm_head(b, m, cur);
}

// x's slice idx along its 3rd dimension (gemma3n_view_2d_slice).
fn slice_2d(b: Build&, x: ggml::Tensor, idx: i64) -> ggml::Tensor {
    assert(idx < ggml::ne(x, 2));
    return ggml::view_2d(b.ctx, x, ggml::ne(x, 0), ggml::ne(x, 1), ggml::row_size(ggml::tensor_type(x), ggml::ne(x, 0)),
                         idx * ggml::ne(x, 0) * ggml::ne(x, 1) * ggml::element_size(x));
}

fn calc_magnitude(b: Build&, x: ggml::Tensor) -> ggml::Tensor { ggml::sqrt(b.ctx, ggml::sum_rows(b.ctx, ggml::sqr(b.ctx, x))) }

// gemma3n's AltUp router: [n_embd, n_tokens] -> [n_altup, n_tokens]
fn altup_router_modalities(b: Build&, m: model::Model&, ly: model::Layer, x: ggml::Tensor, il: i64) -> ggml::Tensor {
    let n_embd_f: f32 = m.hp.n_embd;
    var r = build_norm_rms(b, m, x, ly.altup_router_norm, il);
    r = ggml::scale(b.ctx, r, 1.0 / n_embd_f);
    return ggml::tanh(b.ctx, mm(b, ly.altup_router, r));
}

// models/gemma3n.cpp
fn build_gemma3n(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_tokens = b.n_tokens;
    let n_embd = hp.n_embd as i64;
    let n_embd_head = hp.n_embd_head_k as i64;
    let n_altup = hp.n_altup;
    let n_embd_altup = hp.n_embd_altup;
    let act = hp.i_altup_act;
    let n_layer_sparsity: i64 = 10;
    let f_sparsity_std_mul: f32 = 1.6448533535003662;
    let n_embd_f: f32 = n_embd;
    let sqrt2: f32 = 2.0;

    var inpL = inp_embd(b, m, sqrt(n_embd_f));

    // the per-layer inputs: [n_embd_altup, n_tokens, n_layer] (build_inp_per_layer, project_per_layer_inputs)
    var inp_per_layer = ggml::get_rows(ctx, m.per_layer_tok_embd, b.inp.tokens);
    inp_per_layer = ggml::reshape_3d(ctx, inp_per_layer, n_embd_altup, n_layer, n_tokens);
    let n_embd_altup_f: f32 = n_embd_altup;
    inp_per_layer = ggml::scale(ctx, inp_per_layer, sqrt(n_embd_altup_f));
    ggml::build_forward_expand(b.gf, inp_per_layer);
    {
        var proj = mm(b, m.per_layer_model_proj, inpL);
        proj = ggml::scale(ctx, proj, 1.0 / sqrt(n_embd_f));
        proj = ggml::reshape_3d(ctx, proj, n_embd_altup, n_layer, n_tokens);
        proj = build_norm_rms(b, m, proj, m.per_layer_proj_norm, -1);
        inp_per_layer = ggml::add(ctx, proj, inp_per_layer);
        inp_per_layer = ggml::scale(ctx, inp_per_layer, 1.0 / sqrt(sqrt2));
        inp_per_layer = ggml::cont(ctx, ggml::permute(ctx, inp_per_layer, 0, 2, 1, 3));
    }

    // the other AltUp inputs, projected from the first
    {
        let target_magnitude = calc_magnitude(b, inpL);
        let inp_repeated = ggml::repeat_4d(ctx, inpL, n_embd, n_tokens, n_altup - 1, 1);
        var altup_added = mm(b, m.altup_proj, inp_repeated);
        let new_magnitude = calc_magnitude(b, altup_added);
        altup_added = ggml::div(ctx, ggml::mul(ctx, altup_added, target_magnitude), new_magnitude);
        inpL = ggml::concat(ctx, inpL, altup_added, 2);     // [n_embd, n_tokens, n_altup]
    }

    for il in n_layer {
        let ly = m.layers[il];
        let freq_base = if hp.is_swa[il] { hp.rope_freq_base_train_swa } else { b.cp.freq_base };
        let freq_scale = if hp.is_swa[il] { hp.rope_freq_scale_train_swa } else { b.cp.freq_scale };

        // altup_predict
        var predictions = ggml::NONE;
        {
            let activated = slice_2d(b, inpL, act);
            let modalities = altup_router_modalities(b, m, ly, activated, il);
            var all_coefs = mm(b, ly.altup_predict_coef, modalities);
            all_coefs = ggml::reshape_3d(ctx, all_coefs, n_altup, n_altup, n_tokens);
            let cur_permuted = ggml::cont(ctx, ggml::permute(ctx, inpL, 1, 2, 0, 3));
            predictions = ggml::mul_mat(ctx, cur_permuted, all_coefs);
            predictions = ggml::cont(ctx, ggml::permute(ctx, predictions, 0, 2, 1, 3));
            predictions = ggml::add(ctx, predictions, inpL);
        }
        let active_prediction = slice_2d(b, predictions, act);
        var cur = build_norm_rms(b, m, active_prediction, ly.attn_norm, il);

        // laurel
        var laurel_out = mm(b, ly.laurel_l, cur);
        laurel_out = mm(b, ly.laurel_r, laurel_out);
        laurel_out = build_norm_rms(b, m, laurel_out, ly.laurel_post_norm, il);
        laurel_out = ggml::add(ctx, laurel_out, cur);

        // self-attention
        if model::has_kv(hp, il) {
            var q, k, v = build_qkv(b, m, ly, cur, il);
            q = build_norm_rms(b, m, q, ly.attn_q_norm, il);
            k = build_norm_rms(b, m, k, ly.attn_k_norm, il);
            v = ggml::rms_norm(ctx, v, hp.f_norm_rms_eps);
            q = rope(b, m, q, freq_base, freq_scale);
            k = rope(b, m, k, freq_base, freq_scale);
            cur = build_attn(b, m, c, il, ly.wo, ggml::NONE, q, k, v, hp.f_attention_scale);
        } else {
            // the keys and values of an earlier layer
            var q = ggml::NONE;
            if ly.wqkv.p != 0 {
                let qkv = mm(b, ly.wqkv, cur);
                q = ggml::cont(ctx, ggml::view_2d(ctx, qkv, n_embd_head * hp.n_head[il], n_tokens, ggml::nb(qkv, 1), 0));
            } else {
                q = mm(b, ly.wq, cur);
            }
            q = ggml::reshape_3d(ctx, q, n_embd_head, hp.n_head[il], n_tokens);
            q = build_norm_rms(b, m, q, ly.attn_q_norm, il);
            q = rope(b, m, q, freq_base, freq_scale);
            cur = build_attn(b, m, c, il, ly.wo, ggml::NONE, q, ggml::NONE, ggml::NONE, hp.f_attention_scale);
        }
        cur = build_norm_rms(b, m, cur, ly.attn_post_norm, il);
        cur = ggml::add(ctx, cur, active_prediction);
        let attn_laurel = ggml::scale(ctx, ggml::add(ctx, cur, laurel_out), 1.0 / sqrt(sqrt2));
        cur = build_norm_rms(b, m, attn_laurel, ly.ffn_norm, il);

        // feed-forward, with activation sparsity in the first layers
        {
            let up_proj = mm(b, ly.ffn_up, cur);
            var gate_proj = mm(b, ly.ffn_gate, cur);
            if il < n_layer_sparsity {
                // gaussian_topk
                let mean = ggml::mean(ctx, gate_proj);
                let n1: f32 = ggml::ne(gate_proj, 0) - 1;
                let std = ggml::sqrt(ctx, ggml::scale(ctx, ggml::sum_rows(ctx, ggml::sqr(ctx, ggml::sub(ctx, gate_proj, mean))), 1.0 / n1));
                let cutoff = ggml::add(ctx, mean, ggml::scale(ctx, std, f_sparsity_std_mul));
                gate_proj = ggml::relu(ctx, ggml::sub(ctx, gate_proj, cutoff));
            }
            gate_proj = ggml::gelu(ctx, gate_proj);
            cur = ggml::mul(ctx, up_proj, gate_proj);
            cur = mm(b, ly.ffn_down, cur);
        }
        cur = build_norm_rms(b, m, cur, ly.ffn_post_norm, -1);
        let attn_ffw_laurel_gated = ggml::add(ctx, cur, attn_laurel);

        // altup_correct
        var corrected = ggml::NONE;
        {
            let modalities = altup_router_modalities(b, m, ly, attn_ffw_laurel_gated, il);
            let innovation0 = ggml::sub(ctx, attn_ffw_laurel_gated, active_prediction);
            var all_coefs = mm(b, ly.altup_correct_coef, modalities);
            all_coefs = ggml::scale_bias(ctx, all_coefs, 1.0, 1.0);
            all_coefs = ggml::transpose(ctx, all_coefs);
            all_coefs = ggml::cont_3d(ctx, all_coefs, 1, n_tokens, n_altup);
            let innovation = ggml::repeat_4d(ctx, innovation0, n_embd, n_tokens, n_altup, 1);
            corrected = ggml::mul(ctx, innovation, all_coefs);
            corrected = ggml::add(ctx, corrected, predictions);
        }
        var first_prediction = slice_2d(b, corrected, act);
        first_prediction = ggml::mul(ctx, first_prediction, ly.altup_correct_scale);
        first_prediction = mm(b, ly.per_layer_inp_gate, first_prediction);
        first_prediction = ggml::gelu(ctx, first_prediction);
        first_prediction = ggml::mul(ctx, first_prediction, slice_2d(b, inp_per_layer, il));
        first_prediction = mm(b, ly.per_layer_proj, first_prediction);
        first_prediction = build_norm_rms(b, m, first_prediction, ly.per_layer_post_norm, il);
        // corrected[1:] += first_prediction
        {
            let slice_first = slice_2d(b, corrected, 0);
            let ty = ggml::tensor_type(corrected);
            let slice_rest = ggml::view_3d(ctx, corrected, n_embd, n_tokens, n_altup - 1, ggml::row_size(ty, n_embd),
                                           ggml::row_size(ty, n_embd * n_tokens), n_embd * n_tokens * ggml::element_size(corrected));
            corrected = ggml::concat(ctx, slice_first, ggml::add(ctx, slice_rest, first_prediction), 2);
        }
        inpL = l_out(b, corrected, il);
    }

    // the AltUp inputs merged back into one
    var cur = inpL;
    {
        let target_magnitude = calc_magnitude(b, slice_2d(b, cur, act));
        let ty = ggml::tensor_type(cur);
        let alt_slice = ggml::view_3d(ctx, cur, n_embd, n_tokens, n_altup - 1, ggml::row_size(ty, n_embd),
                                      ggml::row_size(ty, n_embd * n_tokens), n_embd * n_tokens * ggml::element_size(cur));
        var altup_unembd = mm(b, m.altup_unembd_proj, alt_slice);
        let new_magnitude = calc_magnitude(b, altup_unembd);
        altup_unembd = ggml::div(ctx, ggml::mul(ctx, altup_unembd, target_magnitude), new_magnitude);
        cur = slice_2d(b, cur, 0);
        for i in n_altup - 1 { cur = ggml::add(ctx, cur, slice_2d(b, altup_unembd, i)); }
        let n_altup_f: f32 = n_altup;
        cur = ggml::scale(ctx, cur, 1.0 / n_altup_f);
    }
    cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
    cur = build_norm_rms(b, m, cur, m.output_norm, -1);
    cur = lm_head(b, m, cur);
    // final logit soft-capping
    cur = ggml::scale(ctx, cur, 1.0 / hp.f_final_logit_softcapping);
    cur = ggml::tanh(ctx, cur);
    return ggml::scale(ctx, cur, hp.f_final_logit_softcapping);
}

// models/gemma4.cpp (without experts)
// gemma4: whether the graph prunes the rows before the layers that share a cache.
fn prune_shared(hp: model::HParams&) -> bool {
    return hp.arch == model::Arch.Gemma4 && hp.n_layer_kv_from_start > 0 && hp.n_layer_kv_from_start < hp.n_layer;
}
var kept_slice_outputs = 0;     // the shape's n_slice_outputs, for build_gemma4

// The rows the pruned layers compute (take: per slice its outputs, padded with
// the last of them) and the rows of those kept (keep): set_input of the prune input.
fn prune_rows(outputs: const i32[:], n_slices: i64, n_slice_tokens: i64, n_slice_outputs: i64,
              take: i32[>..]&, keep: i32[>..]&) {
    take.clear();
    keep.clear();
    for sl in n_slices {
        let first = take.len;
        for o in outputs {
            guard o >= sl * n_slice_tokens && o < (sl + 1) * n_slice_tokens else { continue; }
            keep.push((sl * n_slice_outputs + take.len - first) as! i32);
            take.push(o);
        }
        let dummy = if take.len > first { take[take.len - 1] } else { (sl * n_slice_tokens) as! i32 };
        while take.len - first < n_slice_outputs { take.push(dummy); }
    }
}

// The rows of mask (rows of n_cols) at take: the mask of the pruned rows.
fn take_mask_rows(mask: const f32[:], n_cols: i64, take: const i32[:], out: f32[>..]&) {
    out.clear();
    for t in take { out.append(mask[t * n_cols..(t + 1) * n_cols]); }
}

fn build_gemma4(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_tokens = b.n_tokens;
    let n_embd_f: f32 = hp.n_embd;
    let n_epl = hp.n_embd_per_layer as i64;
    let two: f32 = 2.0;

    // the per-layer inputs first, as llama.cpp
    var inp_per_layer = ggml::NONE;
    if m.per_layer_tok_embd.p != 0 {
        var ids = b.inp.tokens;
        if b.embd_in {
            b.inp.ple_token0 = ggml::new_tensor_1d(ctx, ggml::TYPE_I32, 1);
            ggml::set_input(b.inp.ple_token0);
            ids = b.inp.ple_token0;
        }
        inp_per_layer = ggml::get_rows(ctx, m.per_layer_tok_embd, ids);
        ggml::build_forward_expand(b.gf, inp_per_layer);
    }
    var inpL = inp_embd(b, m, sqrt(n_embd_f));
    if inp_per_layer.p != 0 {
        let n_epl_f: f32 = n_epl;
        // per_layer_input_scale (1/sqrt(2)) folded into the scale of the embeddings
        inp_per_layer = ggml::scale(ctx, inp_per_layer, sqrt(n_epl_f) / sqrt(two));
        inp_per_layer = ggml::reshape_3d(ctx, inp_per_layer, n_epl, n_layer, ggml::ne(inp_per_layer, 1));
        // project_per_layer_inputs: per_layer_input_scale folded into the norm's weight,
        // per_layer_projection_scale (1/sqrt(n_embd)) into its eps
        let proj_norm_w = ggml::scale(ctx, m.per_layer_proj_norm, 1.0 / sqrt(two));
        ggml::build_forward_expand(b.gf, proj_norm_w);
        var proj = mm(b, m.per_layer_model_proj, inpL);
        proj = ggml::reshape_3d(ctx, proj, n_epl, n_layer, n_tokens);
        let proj_scale: f32 = 1.0 / sqrt(n_embd_f);
        proj = ggml::rms_norm(ctx, proj, hp.f_norm_rms_eps / (proj_scale * proj_scale));
        proj = ggml::mul(ctx, proj, proj_norm_w);
        inp_per_layer = ggml::add(ctx, proj, inp_per_layer);
        // [n_embd_per_layer, n_tokens, n_layer], a view
        inp_per_layer = ggml::permute(ctx, inp_per_layer, 0, 2, 1, 3);
    }

    // the layers that share another's cache write none: from the first of them on,
    // only the rows of the outputs are computed (one row per output of the fullest slice)
    let prune = prune_shared(hp);
    let full_mask = b.inp.mask;
    let full_mask_swa = b.inp.mask_swa;
    let full_pos = b.inp.pos;
    var n_rows = n_tokens;

    for il in n_layer {
        if prune && il == hp.n_layer_kv_from_start {
            let n_slices = ggml::ne(full_mask, 3);
            n_rows = n_slices * kept_slice_outputs;
            b.inp.prune_ids = ggml::new_tensor_1d(ctx, ggml::TYPE_I32, n_rows);
            b.inp.prune_keep = ggml::new_tensor_1d(ctx, ggml::TYPE_I32, ggml::ne(b.inp.out_ids, 0));
            b.inp.out_mask = ggml::new_tensor_4d(ctx, ggml::tensor_type(full_mask), ggml::ne(full_mask, 0), kept_slice_outputs, 1, n_slices);
            b.inp.out_mask_swa = ggml::new_tensor_4d(ctx, ggml::tensor_type(full_mask_swa), ggml::ne(full_mask_swa, 0), kept_slice_outputs, 1, n_slices);
            ggml::set_input(b.inp.out_mask);
            ggml::set_input(b.inp.out_mask_swa);
            ggml::set_input(b.inp.prune_ids);
            ggml::set_input(b.inp.prune_keep);
            inpL = ggml::get_rows(ctx, inpL, b.inp.prune_ids);
            b.inp.pos = ggml::reshape_1d(ctx, ggml::get_rows(ctx, ggml::reshape_2d(ctx, full_pos, 1, n_tokens), b.inp.prune_ids), n_rows);
            b.inp.mask = b.inp.out_mask;
            b.inp.mask_swa = b.inp.out_mask_swa;
        }
        let ly = m.layers[il];
        let n_embd_head = model::head_k(hp, il);
        assert(n_embd_head == model::head_v(hp, il));
        let n_head = hp.n_head[il] as i64;
        let n_head_kv = hp.n_head_kv[il] as i64;
        let freq_base = if hp.is_swa[il] { hp.rope_freq_base_train_swa } else { b.cp.freq_base };
        let freq_scale = if hp.is_swa[il] { hp.rope_freq_scale_train_swa } else { b.cp.freq_scale };
        let n_rot_l = model::rot(hp, il);
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);
        let factors = if hp.is_swa[il] { ggml::NONE } else { ly.rope_freqs };

        // Q, for the layers with and without keys and values of their own
        var qkv_fused = ggml::NONE;
        var q = ggml::NONE;
        if ly.wqkv.p != 0 {
            qkv_fused = mm(b, ly.wqkv, cur);
            q = ggml::cont(ctx, ggml::view_2d(ctx, qkv_fused, n_embd_head * n_head, n_rows, ggml::nb(qkv_fused, 1), 0));
        } else {
            q = mm(b, ly.wq, cur);
        }
        q = ggml::reshape_3d(ctx, q, n_embd_head, n_head, n_rows);
        q = build_norm_rms(b, m, q, ly.attn_q_norm, il);
        q = rope(b, m, q, freq_base, freq_scale, factors, n_rot_l);

        if model::has_kv(hp, il) {
            var k = ggml::NONE;
            var v = ggml::NONE;
            if qkv_fused.p != 0 {
                let q_dim = n_embd_head * n_head;
                let k_dim = n_embd_head * n_head_kv;
                let es = ggml::element_size(qkv_fused);
                k = ggml::cont(ctx, ggml::view_2d(ctx, qkv_fused, k_dim, n_tokens, ggml::nb(qkv_fused, 1), q_dim * es));
                v = ggml::cont(ctx, ggml::view_2d(ctx, qkv_fused, k_dim, n_tokens, ggml::nb(qkv_fused, 1), (q_dim + k_dim) * es));
            } else {
                k = mm(b, ly.wk, cur);
                v = if ly.wv.p != 0 { mm(b, ly.wv, cur) } else { k };   // no v_proj: v is k
            }
            k = ggml::reshape_3d(ctx, k, n_embd_head, n_head_kv, n_tokens);
            v = ggml::reshape_3d(ctx, v, n_embd_head, n_head_kv, n_tokens);
            k = build_norm_rms(b, m, k, ly.attn_k_norm, il);
            v = ggml::rms_norm(ctx, v, hp.f_norm_rms_eps);
            k = rope(b, m, k, freq_base, freq_scale, factors, n_rot_l);
            cur = build_attn(b, m, c, il, ly.wo, ggml::NONE, q, k, v, hp.f_attention_scale);
        } else {
            cur = build_attn(b, m, c, il, ly.wo, ggml::NONE, q, ggml::NONE, ggml::NONE, hp.f_attention_scale);
        }
        if !prune && il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpL = ggml::get_rows(ctx, inpL, b.inp.out_ids);
        }
        cur = build_norm_rms(b, m, cur, ly.attn_post_norm, il);
        let attn_out = ggml::add(ctx, cur, inpL);
        if ly.ffn_gate_inp.p != 0 {
            // the shared expert
            var cur_mlp = build_norm_rms(b, m, attn_out, ly.ffn_norm, il);
            let up = mm(b, ly.ffn_up, cur_mlp);
            let gate = mm(b, ly.ffn_gate, cur_mlp);
            cur_mlp = mm(b, ly.ffn_down, ggml::geglu_split(ctx, gate, up));
            cur_mlp = build_norm_rms(b, m, cur_mlp, ly.ffn_post_norm_1, il);
            // the experts, whose router reads attn_out normed without a weight, scaled
            var cur_moe = build_norm_rms(b, m, attn_out, ly.ffn_pre_norm_2, il);
            var tmp = ggml::rms_norm(ctx, attn_out, m.hp.f_norm_rms_eps);
            tmp = ggml::scale(ctx, tmp, 1.0 / sqrt(m.hp.n_embd as f32));
            tmp = ggml::mul(ctx, tmp, ly.ffn_gate_inp_s);
            let logits = mm(b, ly.ffn_gate_inp, tmp);       // [n_expert, n_rows]
            cur_moe = build_moe_ffn(b, m, ly, cur_moe, Ffn.Gelu, true, 1.0, model::Gating.Softmax, logits);
            cur_moe = build_norm_rms(b, m, cur_moe, ly.ffn_post_norm_2, il);
            cur = ggml::add(ctx, cur_mlp, cur_moe);
        } else {
            cur = build_norm_rms(b, m, attn_out, ly.ffn_norm, il);
            let up = mm(b, ly.ffn_up, cur);
            let gate = mm(b, ly.ffn_gate, cur);
            cur = mm(b, ly.ffn_down, ggml::geglu_split(ctx, gate, up));
        }
        cur = build_norm_rms(b, m, cur, ly.ffn_post_norm, -1);
        cur = ggml::add(ctx, cur, attn_out);
        // the per-layer input
        if inp_per_layer.p != 0 {
            let pe_in = cur;
            cur = mm(b, ly.per_layer_inp_gate, cur);
            cur = ggml::gelu(ctx, cur);
            var inp_this_layer = ggml::view_2d(ctx, inp_per_layer, ggml::ne(inp_per_layer, 0), ggml::ne(inp_per_layer, 1),
                                               ggml::nb(inp_per_layer, 1), il * ggml::nb(inp_per_layer, 2));
            if prune && !model::has_kv(hp, il) { inp_this_layer = ggml::get_rows(ctx, inp_this_layer, b.inp.prune_ids); }
            else if il == n_layer - 1 { inp_this_layer = ggml::get_rows(ctx, inp_this_layer, b.inp.out_ids); }
            cur = ggml::mul(ctx, cur, inp_this_layer);
            cur = mm(b, ly.per_layer_proj, cur);
            cur = build_norm_rms(b, m, cur, ly.per_layer_post_norm, il);
            cur = ggml::add(ctx, pe_in, cur);
        }
        if ly.out_scale.p != 0 { cur = ggml::mul(ctx, cur, ly.out_scale); }
        inpL = l_out(b, cur, il);
    }
    if prune {
        inpL = ggml::get_rows(ctx, inpL, b.inp.prune_keep);
        // the ubatch's inputs are filled in the full tensors
        b.inp.mask = full_mask;
        b.inp.mask_swa = full_mask_swa;
        b.inp.pos = full_pos;
    }
    var cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    cur = lm_head(b, m, cur);
    if hp.f_final_logit_softcapping != 0.0 {
        cur = ggml::scale(ctx, cur, 1.0 / hp.f_final_logit_softcapping);
        cur = ggml::tanh(ctx, cur);
        cur = ggml::scale(ctx, cur, hp.f_final_logit_softcapping);
    }
    return cur;
}

// models/mamba.cpp (mamba and mamba2)
fn build_mamba(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;

    var inpL = inp_embd(b, m);
    for il in n_layer {
        let ly = m.layers[il];
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);
        cur = if hp.arch == model::Arch.Mamba2 { build_mamba2_layer(b, m, c, ly, cur, il) } else { build_mamba_layer(b, m, c, ly, cur, il) };
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            inpL = ggml::get_rows(ctx, inpL, b.inp.out_ids);
        }
        inpL = l_out(b, ggml::add(ctx, cur, inpL), il);
    }
    let cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    return lm_head(b, m, cur);
}

// models/qwen35.cpp: a gated delta net layer (build_layer_attn_linear,
// one sequence, with the fused gated delta net llama.cpp picks on the CPU).
fn build_gated_delta_net(b: Build&, m: model::Model&, c: Context&, ly: model::Layer, cur: ggml::Tensor, il: i64) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let d_inner = hp.ssm_d_inner as i64;
    let head_k_dim = hp.ssm_d_state as i64;
    let num_k_heads = hp.ssm_n_group as i64;
    let num_v_heads = hp.ssm_dt_rank as i64;
    let head_v_dim = d_inner / num_v_heads;
    let n_tokens = b.n_tokens;
    let n_seqs = b.n_seqs;
    let n_seq_tokens = n_tokens / n_seqs;

    var qkv_mixed = mm(b, ly.wqkv, cur);
    qkv_mixed = ggml::reshape_3d(ctx, qkv_mixed, ggml::ne(qkv_mixed, 0), n_seq_tokens, n_seqs);
    let z = mm(b, ly.attn_gate, cur);

    var beta = ggml::NONE;
    var gate = ggml::NONE;
    if ly.ssm_beta_alpha.p != 0 {
        // qwen3next: beta and alpha from one product, per group of key heads
        let mixed_ba = mm(b, ly.ssm_beta_alpha, cur);
        let ba_new_dim = 2 * num_v_heads / num_k_heads;
        let ba = ggml::reshape_4d(ctx, mixed_ba, ba_new_dim, num_k_heads, n_seq_tokens, n_seqs);
        let split = num_v_heads / num_k_heads;
        let bv = ggml::view_4d(ctx, ba, split, num_k_heads, n_seq_tokens, n_seqs, ggml::nb(ba, 1), ggml::nb(ba, 2), ggml::nb(ba, 3), 0);
        let av = ggml::view_4d(ctx, ba, split, num_k_heads, n_seq_tokens, n_seqs, ggml::nb(ba, 1), ggml::nb(ba, 2), ggml::nb(ba, 3),
                               split * ggml::element_size(ba));
        beta = ggml::sigmoid(ctx, bv);
        let alpha = ggml::cont_3d(ctx, av, num_v_heads, n_seq_tokens, n_seqs);
        let alpha_softplus = ggml::softplus(ctx, ggml::add(ctx, alpha, ly.ssm_dt));
        gate = ggml::mul(ctx, alpha_softplus, ly.ssm_a);    // -A_log.exp() * softplus
        beta = ggml::reshape_4d(ctx, beta, 1, num_v_heads, n_seq_tokens, n_seqs);
        gate = ggml::reshape_4d(ctx, gate, 1, num_v_heads, n_seq_tokens, n_seqs);
    } else {
        beta = mm(b, ly.ssm_beta, cur);
        beta = ggml::reshape_4d(ctx, beta, 1, num_v_heads, n_seq_tokens, n_seqs);
        beta = ggml::sigmoid(ctx, beta);

        var alpha = mm(b, ly.ssm_alpha, cur);
        alpha = ggml::reshape_3d(ctx, alpha, num_v_heads, n_seq_tokens, n_seqs);
        let alpha_softplus = ggml::softplus(ctx, ggml::add(ctx, alpha, ly.ssm_dt));
        gate = ggml::mul(ctx, alpha_softplus, ly.ssm_a);    // -A_log.exp() * softplus
        gate = ggml::reshape_4d(ctx, gate, 1, num_v_heads, n_seq_tokens, n_seqs);
    }

    // the convolution over the layer's last d_conv - 1 inputs and this
    // batch's; the last d_conv - 1 become the new state (build_conv_state)
    let conv_states_all = c.r[il];
    let ssm_states_all = c.s[il];
    let conv_kernel_size = ggml::ne(ly.ssm_conv1d, 0);
    let conv_channels = d_inner + 2 * num_k_heads * head_k_dim;
    var conv_states = build_rs(b, conv_states_all, model::n_embd_r(hp));
    conv_states = ggml::reshape_3d(ctx, conv_states, conv_kernel_size - 1, conv_channels, n_seqs);
    let conv_input = ggml::concat(ctx, conv_states, ggml::transpose(ctx, qkv_mixed), 0);
    conv_state_store(b, conv_states_all, conv_input, conv_kernel_size - 1, 0);

    var state = build_rs(b, ssm_states_all, model::n_embd_s(hp));
    state = ggml::reshape_4d(ctx, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);

    let conv_out = ggml::silu(ctx, ggml::ssm_conv(ctx, conv_input, ly.ssm_conv1d));
    let ty = ggml::tensor_type(conv_out);
    let qkv_dim = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;
    let nb1_qkv = ggml::row_size(ty, qkv_dim);
    var q_conv = ggml::view_4d(ctx, conv_out, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
                               ggml::row_size(ty, head_k_dim), nb1_qkv, nb1_qkv * n_seq_tokens, 0);
    var k_conv = ggml::view_4d(ctx, conv_out, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
                               ggml::row_size(ty, head_k_dim), nb1_qkv, nb1_qkv * n_seq_tokens,
                               head_k_dim * num_k_heads * ggml::element_size(conv_out));
    let v_conv = ggml::view_4d(ctx, conv_out, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
                               ggml::row_size(ty, head_v_dim), nb1_qkv, nb1_qkv * n_seq_tokens,
                               ggml::row_size(ty, 2 * head_k_dim * num_k_heads));
    // build_gdn_l2_norm
    let eps: f32 = if hp.arch == model::Arch.Zonos3 || hp.arch == model::Arch.CloverMoe { 1e-6 } else { hp.f_norm_rms_eps };
    let n_k: f32 = head_k_dim;
    q_conv = ggml::scale(ctx, ggml::rms_norm(ctx, q_conv, eps / n_k), 1.0 / sqrt(n_k));
    k_conv = ggml::scale(ctx, ggml::rms_norm(ctx, k_conv, eps / n_k), 1.0 / sqrt(n_k));
    if hp.arch == model::Arch.Qwen3next && num_k_heads != num_v_heads {
        // qwen3next: the key heads repeated to the value heads'
        assert(num_v_heads % num_k_heads == 0);
        let repeat_factor = num_v_heads / num_k_heads;
        let qr = ggml::reshape_4d(ctx, q_conv, head_k_dim, 1, num_k_heads, n_tokens);
        let kr = ggml::reshape_4d(ctx, k_conv, head_k_dim, 1, num_k_heads, n_tokens);
        q_conv = ggml::reshape_4d(ctx, ggml::repeat_4d(ctx, qr, head_k_dim, repeat_factor, num_k_heads, n_tokens),
                                  head_k_dim, num_k_heads * repeat_factor, n_seq_tokens, n_seqs);
        k_conv = ggml::reshape_4d(ctx, ggml::repeat_4d(ctx, kr, head_k_dim, repeat_factor, num_k_heads, n_tokens),
                                  head_k_dim, num_k_heads * repeat_factor, n_seq_tokens, n_seqs);
    }

    // build_delta_net_fused, and the new state into the cache
    let result = ggml::gated_delta_net(ctx, q_conv, k_conv, v_conv, gate, beta, state, 1);
    let rt = ggml::tensor_type(result);
    let output = ggml::view_4d(ctx, result, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
                               ggml::row_size(rt, head_v_dim), ggml::row_size(rt, head_v_dim * num_v_heads),
                               ggml::row_size(rt, head_v_dim * num_v_heads * n_seq_tokens), 0);
    let new_state = ggml::view_4d(ctx, result, head_v_dim, head_v_dim, num_v_heads, n_seqs,
                                  ggml::row_size(rt, head_v_dim), ggml::row_size(rt, head_v_dim * head_v_dim),
                                  ggml::row_size(rt, head_v_dim * head_v_dim * num_v_heads),
                                  ggml::row_size(rt, head_v_dim * num_v_heads * n_tokens));
    ggml::build_forward_expand(b.gf, ggml::cpy(ctx, new_state,
                                               ggml::view_2d(ctx, ssm_states_all, model::n_embd_s(hp), n_seqs, ggml::nb(ssm_states_all, 1),
                                                             b.rs_head * ggml::nb(ssm_states_all, 1))));

    // the gated norm: norm(output) * silu(z)
    let z_4d = ggml::reshape_4d(ctx, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs);
    let z_act = if hp.arch == model::Arch.Qwen4exp { ggml::sigmoid(ctx, z_4d) } else { ggml::silu(ctx, z_4d) };
    let normed = ggml::mul(ctx, build_norm_rms(b, m, output, ly.ssm_norm, il), z_act);
    let final_output = ggml::reshape_2d(ctx, normed, head_v_dim * num_v_heads, n_tokens);
    return mm(b, ly.ssm_out, final_output);
}

// models/qwen35.cpp: an attention layer whose query carries a sigmoid gate
// per value, with IMROPE (build_layer_attn).
// sel: qwen4exp's QSA mask in place of the cells' (n_sel: its cells per token)
fn build_qwen35_attn(b: Build&, m: model::Model&, c: Context&, ly: model::Layer, cur: ggml::Tensor, il: i64,
                     sel: ggml::Tensor = ggml::NONE, n_sel: i64 = -1, sel_rows: ggml::Tensor = ggml::NONE,
                     out_ids: ggml::Tensor = ggml::NONE) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_embd_head = hp.n_embd_head_v as i64;
    assert(n_embd_head == hp.n_embd_head_k);
    let n_head = hp.n_head[il] as i64;
    let n_head_kv = hp.n_head_kv[il] as i64;
    let n_tokens = b.n_tokens;

    let q_full, k0, v0 = build_qkv_2d(b, m, ly, cur, il, 2);
    var k = k0;
    var v = v0;
    let es = ggml::element_size(q_full);
    var q = ggml::view_3d(ctx, q_full, n_embd_head, n_head, n_tokens, es * n_embd_head * 2, es * n_embd_head * 2 * n_head, 0);
    q = build_norm_rms(b, m, q, ly.attn_q_norm, il);
    k = ggml::reshape_3d(ctx, k, n_embd_head, n_head_kv, n_tokens);
    k = build_norm_rms(b, m, k, ly.attn_k_norm, il);
    let gate = ggml::view_3d(ctx, q_full, n_embd_head, n_head, n_tokens, es * n_embd_head * 2, es * n_embd_head * 2 * n_head,
                             es * n_embd_head);
    v = ggml::reshape_3d(ctx, v, n_embd_head, n_head_kv, n_tokens);

    q = rope_multi(b, m, q);
    k = rope_multi(b, m, k);
    let kq_scale: f32 = if hp.f_attention_scale == 0.0 { 1.0 / sqrt(n_embd_head as f32) } else { hp.f_attention_scale };
    var attn = ggml::NONE;
    if sel_rows.p != 0 {
        // the queries padded to whole groups, the padding rows see no cells and are dropped
        let n_group = ggml::ne(sel, 1);
        q = ggml::zero_pad(ctx, q, 0, 0, (n_group * ggml::ne(sel_rows, 1) - n_tokens) as i32, 0);
        attn = build_kqv(b, m, c, il, q, k, v, kq_scale, ggml::NONE, ggml::NONE, ggml::NONE, sel, 0, ggml::NONE, ggml::NONE, sel_rows);
        attn = ggml::view_2d(ctx, attn, ggml::ne(attn, 0), n_tokens, ggml::nb(attn, 1), 0);
    } else {
        attn = build_kqv(b, m, c, il, q, k, v, kq_scale, ggml::NONE, ggml::NONE, ggml::NONE, sel, n_sel);
    }
    // the sigmoid reads the strided gate view in place: the output gated per head
    attn = ggml::reshape_3d(ctx, attn, n_embd_head, n_head, n_tokens);
    attn = ggml::mul(ctx, attn, ggml::sigmoid(ctx, gate));
    attn = ggml::reshape_2d(ctx, attn, n_embd_head * n_head, n_tokens);
    // the last layer's output rows before wo (4b6414fa9)
    if out_ids.p != 0 { attn = ggml::get_rows(ctx, attn, out_ids); }
    return mm(b, ly.wo, attn);
}

// models/qwen3next.cpp: qwen35's gated attention with a plain rope, the gate
// made contiguous after the attention (build_layer_attn).
fn build_qwen3next_attn(b: Build&, m: model::Model&, c: Context&, ly: model::Layer, cur: ggml::Tensor, il: i64) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_embd_head = hp.n_embd_head_v as i64;
    assert(n_embd_head == hp.n_embd_head_k);
    let n_head = hp.n_head[il] as i64;
    let n_head_kv = hp.n_head_kv[il] as i64;
    let n_tokens = b.n_tokens;

    let q0, k0, v0 = build_qkv_2d(b, m, ly, cur, il, 2);
    let q_full = ggml::reshape_4d(ctx, q0, n_embd_head * 2, n_head, n_tokens, 1);
    var q = ggml::view_4d(ctx, q_full, n_embd_head, n_head, n_tokens, 1, ggml::nb(q_full, 1), ggml::nb(q_full, 2), ggml::nb(q_full, 3), 0);
    var gate = ggml::view_4d(ctx, q_full, n_embd_head, n_head, n_tokens, 1, ggml::nb(q_full, 1), ggml::nb(q_full, 2), ggml::nb(q_full, 3),
                             n_embd_head * ggml::element_size(q_full));
    var k = ggml::reshape_3d(ctx, k0, n_embd_head, n_head_kv, n_tokens);
    let v = ggml::reshape_3d(ctx, v0, n_embd_head, n_head_kv, n_tokens);
    q = build_norm_rms(b, m, q, ly.attn_q_norm, il);
    k = build_norm_rms(b, m, k, ly.attn_k_norm, il);
    q = rope(b, m, q, b.cp.freq_base, b.cp.freq_scale);
    k = rope(b, m, k, b.cp.freq_base, b.cp.freq_scale);
    let kq_scale: f32 = if hp.f_attention_scale == 0.0 { 1.0 / sqrt(n_embd_head as f32) } else { hp.f_attention_scale };
    var attn = build_kqv(b, m, c, il, q, k, v, kq_scale);
    gate = ggml::cont_2d(ctx, gate, n_embd_head * n_head, n_tokens);
    gate = ggml::sigmoid(ctx, gate);
    attn = ggml::mul(ctx, attn, gate);
    return mm(b, ly.wo, attn);
}

fn rope_multi(b: Build&, m: model::Model&, x: ggml::Tensor) -> ggml::Tensor {
    let hp .= m.hp;
    return ggml::rope_multi(b.ctx, x, b.inp.pos, ggml::NONE, hp.n_rot as i32, hp.rope_sections, hp.rope_type,
                            b.cp.n_ctx_orig as i32, b.cp.freq_base, b.cp.freq_scale, b.cp.ext_factor,
                            b.cp.attn_factor, b.cp.beta_fast, b.cp.beta_slow);
}

// models/qwen35.cpp
fn build_qwen35(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;

    var inpL = inp_embd(b, m);
    for il in n_layer {
        let ly = m.layers[il];
        var inpSA = inpL;
        var cur = build_norm_rms(b, m, inpL, ly.attn_norm, il);
        ggml::build_forward_expand(b.gf, cur);
        // qwen35 and qwen35moe's full attention crops to the outputs inside, before wo
        let crop_in = if il == n_layer - 1 && !hp.is_recr[il] && (hp.arch == model::Arch.Qwen35 || hp.arch == model::Arch.Qwen35moe) {
            b.inp.out_ids } else { ggml::NONE };
        cur = if hp.is_recr[il] { build_gated_delta_net(b, m, c, ly, cur, il) }
              else if hp.arch == model::Arch.Qwen3next || hp.arch == model::Arch.CloverMoe { build_qwen3next_attn(b, m, c, ly, cur, il) }
              else { build_qwen35_attn(b, m, c, ly, cur, il, ggml::NONE, -1, ggml::NONE, crop_in) };
        if il == n_layer - 1 {
            if crop_in.p == 0 { cur = ggml::get_rows(ctx, cur, b.inp.out_ids); }
            inpSA = ggml::get_rows(ctx, inpSA, b.inp.out_ids);
        }
        cur = ggml::add(ctx, cur, inpSA);
        let ffn_residual = cur;
        let qwen35moe = hp.arch == model::Arch.Qwen35moe || hp.arch == model::Arch.Qwen3next || hp.arch == model::Arch.CloverMoe;
        cur = build_norm_rms(b, m, cur, ly.attn_post_norm, il);
        if qwen35moe {
            // the experts, and the shared expert times its sigmoid gate
            let moe_out = build_moe_ffn(b, m, ly, cur, Ffn.Silu, true, hp.expert_weights_scale, model::Gating.Softmax,
                                        ggml::NONE, ggml::NONE, -1, -1, il);
            if ly.ffn_up_shexp.p != 0 {
                var shexp = build_ffn_swiglu(b, model::Layer { ffn_up: ly.ffn_up_shexp, ffn_gate: ly.ffn_gate_shexp,
                                                               ffn_down: ly.ffn_down_shexp, .. }, cur);
                let shared_gate = ggml::sigmoid(ctx, mm(b, ly.ffn_gate_inp_shexp, cur));
                shexp = ggml::mul(ctx, shexp, shared_gate);
                cur = ggml::add(ctx, moe_out, shexp);
            } else {
                cur = moe_out;      // clover_moe without a shared expert
            }
        } else {
            cur = build_ffn_swiglu(b, ly, cur);
        }
        inpL = l_out(b, ggml::add(ctx, cur, ffn_residual), il);
    }
    let cur = build_norm_rms(b, m, inpL, m.output_norm, -1);
    let out = lm_head(b, m, cur);
    if m.cls_out.p != 0 {
        // qwen35's embedding projection: the embeddings are its output
        var embd = mm(b, m.cls_out, cur);
        if m.cls_out_b.p != 0 { embd = ggml::add(b.ctx, embd, m.cls_out_b); }
        b.t_embd = embd;
        ggml::build_forward_expand(b.gf, embd);
    }
    return out;
}

// A short convolution over the layer's last l_cache - 1 inputs, which its
// recurrent state keeps (build_lfm_shortconv), n_seqs sequences of n_seq_tokens.
fn build_shortconv(b: Build&, m: model::Model&, c: Context&, ly: model::Layer, cur: ggml::Tensor, il: i64) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let d_conv = hp.n_shortconv_l_cache as i64 - 1;
    let n_embd = hp.n_embd as i64;

    let n_seqs = b.n_seqs;
    let n_seq_tokens = b.n_tokens / n_seqs;
    var bcx = mm(b, ly.shortconv_in_proj, cur);
    bcx = ggml::reshape_3d(ctx, bcx, ggml::ne(bcx, 0), n_seq_tokens, n_seqs);
    let chunk = ggml::ne(bcx, 0) / 3;
    let es = ggml::element_size(bcx);
    let nb1 = ggml::nb(bcx, 1);
    let nb2 = ggml::nb(bcx, 2);
    let bb = ggml::view_3d(ctx, bcx, chunk, n_seq_tokens, n_seqs, nb1, nb2, 0);
    let cc = ggml::view_3d(ctx, bcx, chunk, n_seq_tokens, n_seqs, nb1, nb2, chunk * es);
    let xx = ggml::view_3d(ctx, bcx, chunk, n_seq_tokens, n_seqs, nb1, nb2, 2 * chunk * es);
    var bx = ggml::transpose(ctx, ggml::mul(ctx, bb, xx));

    // the states' rows (build_rs), and the inputs they keep in front of this batch's
    let state = c.r[il];
    let conv = ggml::reshape_3d(ctx, build_rs(b, state, model::n_embd_r(hp)), d_conv, n_embd, n_seqs);
    bx = ggml::concat(ctx, conv, bx, 0);

    // the last d_conv inputs become the new states
    conv_state_store(b, state, bx, d_conv, 0);

    let conv_out = ggml::ssm_conv(ctx, bx, ly.shortconv_conv);
    var y = ggml::mul(ctx, cc, conv_out);
    y = ggml::reshape_2d(ctx, y, ggml::ne(y, 0), n_seq_tokens * n_seqs);
    return mm(b, ly.shortconv_out_proj, y);
}

// models/lfm2.cpp
fn build_lfm2(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_embd_head = hp.n_embd_head_v as i64;

    var cur = inp_embd(b, m);
    ggml::build_forward_expand(b.gf, cur);
    for il in n_layer {
        let ly = m.layers[il];
        var prev = cur;
        cur = build_norm_rms(b, m, cur, ly.attn_norm, il);
        if hp.is_recr[il] {
            cur = build_shortconv(b, m, c, ly, cur, il);
        } else {
            var q, k, v = build_qkv(b, m, ly, cur, il);
            q = build_norm_rms(b, m, q, ly.attn_q_norm, il);
            k = build_norm_rms(b, m, k, ly.attn_k_norm, il);
            q = rope(b, m, q, b.cp.freq_base, b.cp.freq_scale);
            k = rope(b, m, k, b.cp.freq_base, b.cp.freq_scale);
            cur = build_attn(b, m, c, il, ly.wo, ggml::NONE, q, k, v, 1.0 / sqrt(n_embd_head as f32));
        }
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            prev = ggml::get_rows(ctx, prev, b.inp.out_ids);
        }
        cur = ggml::add(ctx, prev, cur);
        let ffn_norm_out = build_norm_rms(b, m, cur, ly.ffn_norm, il);
        // lfm2moe: experts after the leading dense layers (build_lfm_moe_ffn)
        let ffn_out = if ly.ffn_gate_inp.p != 0 {
            build_moe_ffn(b, m, ly, ffn_norm_out, Ffn.Silu, true, hp.expert_weights_scale, hp.expert_gating_func)
        } else { build_ffn_swiglu(b, ly, ffn_norm_out) };
        cur = l_out(b, ggml::add(ctx, cur, ffn_out), il);
    }
    cur = build_norm_rms(b, m, cur, m.output_norm, -1);
    return lm_head(b, m, cur);
}

// models/lfm3.cpp
fn build_lfm3(b: Build&, m: model::Model&, c: Context&) -> ggml::Tensor {
    let hp .= m.hp;
    let ctx = b.ctx;
    let n_layer = hp.n_layer as i64;
    let n_embd_head = hp.n_embd_head_k as i64;

    var cur = inp_embd(b, m);
    ggml::build_forward_expand(b.gf, cur);
    for il in n_layer {
        let ly = m.layers[il];
        var prev = cur;
        cur = build_norm_rms(b, m, cur, ly.attn_norm, il);
        if hp.is_recr[il] {
            cur = build_shortconv(b, m, c, ly, cur, il);
        } else {
            let n_head = hp.n_head[il] as i64;
            let swa = hp.is_swa[il];
            let freq_base = if swa { hp.rope_freq_base_train_swa } else { b.cp.freq_base };
            let freq_scale = if swa { hp.rope_freq_scale_train_swa } else { b.cp.freq_scale };
            let factors = if swa { ggml::NONE } else { ly.rope_freqs };
            var q, k, v = build_qkv(b, m, ly, cur, il);
            q = build_norm_rms(b, m, q, ly.attn_q_norm, il);
            k = build_norm_rms(b, m, k, ly.attn_k_norm, il);
            q = rope(b, m, q, freq_base, freq_scale, factors);
            k = rope(b, m, k, freq_base, freq_scale, factors);
            var attn = build_kqv(b, m, c, il, q, k, v, 1.0 / sqrt(n_embd_head as f32));
            // each head's output times the sigmoid of its gate
            let gate = ggml::sigmoid(ctx, mm(b, ly.attn_gate, cur));
            let attn_3d = ggml::mul(ctx, ggml::reshape_3d(ctx, attn, n_embd_head, n_head, b.n_tokens),
                                    ggml::reshape_3d(ctx, gate, 1, n_head, b.n_tokens));
            attn = ggml::reshape_2d(ctx, attn_3d, n_embd_head * n_head, b.n_tokens);
            cur = mm(b, ly.wo, attn);
        }
        if ly.attn_post_norm.p != 0 { cur = build_norm_rms(b, m, cur, ly.attn_post_norm, il); }
        if il == n_layer - 1 {
            cur = ggml::get_rows(ctx, cur, b.inp.out_ids);
            prev = ggml::get_rows(ctx, prev, b.inp.out_ids);
        }
        // models/lfm3.cpp's operand order (lfm2.cpp's is the other): the
        // graph's order, and with it its buffers, follow it
        cur = ggml::add(ctx, cur, prev);
        let ffn_norm_out = build_norm_rms(b, m, cur, ly.ffn_norm, il);
        var ffn_out = build_ffn_swiglu(b, ly, ffn_norm_out);
        if ly.ffn_post_norm.p != 0 { ffn_out = build_norm_rms(b, m, ffn_out, ly.ffn_post_norm, il); }
        cur = l_out(b, ggml::add(ctx, ffn_out, cur), il);
    }
    cur = build_norm_rms(b, m, cur, m.output_norm, -1);
    b.t_embd = cur;
    return lm_head(b, m, cur);
}

// The model's head over the hidden state after its last norm, which the
// embeddings read (res->t_embd).
fn lm_head(b: Build&, m: model::Model&, cur: ggml::Tensor) -> ggml::Tensor {
    b.t_embd = cur;
    return mm(b, m.output, cur);
}

let NEG_INF: f32 = -1.0 / 0.0;

// One past the last cell in use of cache k, counted from its first (used_max_p1).
fn used_max_p1(k: i64) -> i64 {
    let lo = caches[k].lo;
    var i = caches[k].size;
    while i > 0 && cell_pos[lo + i - 1] < 0 { i--; }
    return i;
}

// The smallest and the last position of sequence s in cache k, -1 if it has none.
fn cache_pos_min(k: i64, s: i64) -> i64 {
    let bit: u64 = 1 << s;
    let lo = caches[k].lo;
    var p = -1;
    for i in lo..lo + caches[k].size {
        let q = cell_pos[i];
        if cell_seqs[i] & bit != 0 && (p < 0 || q < p) { p = q; }
    }
    return p;
}

fn cache_pos_max(k: i64, s: i64) -> i64 {
    let bit: u64 = 1 << s;
    let lo = caches[k].lo;
    var p = -1;
    for i in lo..lo + caches[k].size { if cell_seqs[i] & bit != 0 && cell_pos[i] > p { p = cell_pos[i]; } }
    return p;
}

// The smallest position of sequence s, -1 if it has none (llama_memory_seq_pos_min):
// that of the sliding-window layers' cache, which the base one holds too.
fn seq_pos_min(s: i64) -> i64 { if kv_on { cache_pos_min(swa_cache(s), s) } else { rec::pos_min(s) } }

// The last position of sequence s in the cache, or -1 (llama_memory_seq_pos_max);
// without attention, its recurrent state's.
fn seq_pos_max(s: i64) -> i64 { if kv_on { cache_pos_max(swa_cache(s), s) } else { rec::pos_max(s) } }

// The recurrent state's position for sequence s, -1 without one.
fn rs_seq_pos(c: Context&, s: i64) -> i64 { if rec_on && s >= 0 && s < rec::size { rec::pos_max(s) } else { -1 } }

// llama_memory_seq_pos_min and _max of the whole memory: a hybrid's are the
// later of the two minimums and the earlier of the two maximums; a
// recurrent memory has its state's position alone.
fn memory_seq_pos_min(c: Context&, m: model::Model&, s: i64) -> i64 {
    guard any_recurrent(m) else { return seq_pos_min(s); }
    let r = rs_seq_pos(c, s);
    return if has_attn_cache(c, m) { max(seq_pos_min(s), r) } else { r };
}
fn memory_seq_pos_max(c: Context&, m: model::Model&, s: i64) -> i64 {
    guard any_recurrent(m) else { return seq_pos_max(s); }
    let r = rs_seq_pos(c, s);
    return if has_attn_cache(c, m) { min(seq_pos_max(s), r) } else { r };
}

// mask[t][col] for token t, at pos[t] of the first of its sequences, and the
// cell of cache k of column col (rows[slice][col] with rows, else col itself):
// Whether cache k's window hides position p0 from a token at p1
// (llama_hparams::is_masked_swa).
fn swa_masked(k: i64, p0: i64, p1: i64) -> bool {
    let swa = caches[k].swa as i64;
    guard swa > 0 else { return false; }
    return if caches[k].chunked { p0 < (p1 / swa) * swa } else { p1 - p0 >= swa };
}

// 0, or -inf when the cell is empty, of another sequence, in the token's
// future, or (swa) out of its window. With ALiBi the kept cells hold minus
// their distance to the token (set_input_attn_mask). Appended to mask.
// Under M-RoPE (qx, qy: each token's column and row) a cell at the token's
// own position is in its future when it comes after it in the image.
fn fill_mask(mask: f32[>..]&, k: i64, n_cols: i64, pos: const i64[:], seqs: const u64[:], rows: const i32[:],
             n_slices: i64, alibi: bool = false, causal: bool = true, qx: const i64[:] = [], qy: const i64[:] = []) {
    let lo = caches[k].lo;
    let swa = caches[k].swa;
    let n_tps = pos.len / n_slices;
    for t in pos.len {
        let p1 = pos[t];
        let bit: u64 = 1 << ctz(seqs[t]);
        let base = (t / n_tps) * n_cols;
        for col in n_cols {
            let j: i64 = if rows.len > 0 { rows[base + col] } else { col };
            var keep = j >= 0 && cell_pos[lo + j] >= 0 && cell_seqs[lo + j] & bit != 0;
            if keep {
                let p0 = cell_pos[lo + j];
                keep = (!causal || p0 <= p1) && !swa_masked(k, p0, p1);
                if keep && causal && qx.len > 0 && p0 == p1 {
                    let y = cell_y[lo + j];
                    keep = !(y > qy[t] || (y == qy[t] && cell_x[lo + j] > qx[t]));
                }
            }
            mask.push(if !keep { NEG_INF } else if alibi { -abs(p1 - cell_pos[lo + j]) as f32 } else { 0.0 });
        }
    }
}

fn n_pos_per_embd(m: model::Model&) -> i64 { if m.hp.rope_type == ggml::ROPE_TYPE_MROPE || m.hp.rope_type == ggml::ROPE_TYPE_IMROPE { 4 } else { 1 } }

fn any_recurrent(m: model::Model&) -> bool {
    for r in m.hp.is_recr { if r { return true; } }
    return false;
}

// Forgets everything: llama_memory_clear(mem, true).
fn clear(c: Context&) {
    if rec_on { rec::clear(); }
    if c.kv_buf.p != 0 { ggml::backend_buffer_clear(c.kv_buf, 0); }
    if c.kv_buf_cpu.p != 0 { ggml::backend_buffer_clear(c.kv_buf_cpu, 0); }
    set_lid_rot(c);     // llama.cpp keeps it in a buffer of its own, not cleared
    kp_mark_stale(-1, 0);
    c.n_past = 0;
    for i in cell_pos.len { cell_pos[i] = -1; cell_seqs[i] = 0; cell_shift[i] = 0; }
    has_shift = false;
    for k in caches.len { caches[k].head = 0; caches[k].n_used = 0; }
}

// Forgets the positions p0..p1 (p1 < 0: all from p0) of sequence s in cache
// k (llama_kv_cache::seq_rm). A cell no sequence holds any more is free, and
// the search for free cells starts at the first such cell if it is before the head.
fn cache_rm(k: i64, s: i64, p0: i64, p1: i64) {
    let bit: u64 = 1 << s;
    let lo = caches[k].lo;
    let from = max(p0, 0);
    var new_head = -1;
    for i in caches[k].size {
        let q = cell_pos[lo + i];
        guard q >= from && (p1 < 0 || q < p1) && cell_seqs[lo + i] & bit != 0 else { continue; }
        cell_seqs[lo + i] &= ~bit;
        if cell_seqs[lo + i] == 0 {
            cell_pos[lo + i] = -1;
            cell_shift[lo + i] = 0;
            caches[k].n_used--;
            if new_head < 0 { new_head = i; }
        }
    }
    if new_head >= 0 && new_head < caches[k].head { caches[k].head = new_head; }
}

// Forgets the positions p0..p1 (p1 < 0: all from p0) of sequence s: llama_memory_seq_rm.
fn seq_rm(c: Context&, s: i64, p0: i64, p1: i64) {
    if rec_on { rec::seq_rm(s, p0, p1); }
    kp_mark_stale(s, kp_stale_pos(s, p0));
    for k in caches.len { cache_rm(k, s, p0, p1); }
    if s == 0 { c.n_past = seq_pos_max(0) + 1; }
}

// Puts the positions p0..p1 (p1 < 0: all from p0) of sequence src in
// sequence dst too, in the same cells: llama_memory_seq_cp. Between two
// streams, all of src's: dst's stream becomes a copy of src's cells of it,
// keys and values with them.
fn seq_cp(c: Context&, src: i64, dst: i64, p0: i64, p1: i64) {
    if rec_on { rec::seq_cp(src, dst); }
    let from: u64 = 1 << src;
    let to: u64 = 1 << dst;
    kp_mark_stale(dst, 0);
    if stream_of(src) != stream_of(dst) {
        guard (p0 <= 0 || p0 + 1 >= c.n_ctx_seq) && (p1 <= 0 || p1 + 1 >= c.n_ctx_seq) else {
            abort("seq_cp() is only supported for full KV buffers");
        }
        for k0 in caches.len {
            guard caches[k0].strm == stream_of(src) else { continue; }
            let k1 = k0 - caches[k0].strm + stream_of(dst);
            let lo0 = caches[k0].lo;
            let lo1 = caches[k1].lo;
            caches[k1].n_used = 0;
            for i in caches[k0].size {
                let has = cell_seqs[lo0 + i] & from != 0;
                cell_pos[lo1 + i] = if has { cell_pos[lo0 + i] } else { -1 };
                cell_seqs[lo1 + i] = if has { to } else { 0 };
                cell_shift[lo1 + i] = if has { cell_shift[lo0 + i] } else { 0 };
                cell_tok[lo1 + i] = if has { cell_tok[lo0 + i] } else { -1 };
                cell_x[lo1 + i] = if has { cell_x[lo0 + i] } else { 0 };
                cell_y[lo1 + i] = if has { cell_y[lo0 + i] } else { 0 };
                if has { caches[k1].n_used++; }
            }
            caches[k1].head = caches[k0].head;
        }
        // the keys and values of the stream (update's stream copy)
        var data: u8[>..] = [];
        for kv in 2 {
            for il in c.k.len {
                let t = if kv == 0 { c.k[il] } else { c.v[il] };
                guard t.p != 0 else { continue; }
                let n_rows = ggml::ne(t, 1) / n_stream;
                let row = ggml::row_size(ggml::tensor_type(t), ggml::ne(t, 0));
                data.resize(n_rows * row, 0);
                ggml::backend_get_bytes(t, data, stream_of(src) * n_rows * row);
                ggml::backend_set_bytes(t, data, stream_of(dst) * n_rows * row);
            }
        }
    } else {
        let lo = max(p0, 0);
        for q, i in cell_pos {
            if q >= lo && (p1 < 0 || q < p1) && cell_seqs[i] & from != 0 { cell_seqs[i] |= to; }
        }
    }
    if dst == 0 { c.n_past = seq_pos_max(0) + 1; }
}

// Whether the positions of the cache can move (llama_memory_can_shift):
// not with M-RoPE, nor with a sliding-window layers' cache smaller than the base one.
fn can_shift(c: Context&, m: model::Model&) -> bool {
    return n_pos_per_embd(m) == 1 && (c.n_swa_cells == 0 || c.n_swa_cells == c.n_ctx_seq);
}

// Moves the positions p0..p1 (p1 < 0: all from p0) of sequence s by d
// (llama_memory_seq_add): a cell moved below position 0 is freed, the keys
// of the others are rotated by the next decode. The search for free cells
// starts at the first cell freed, else at the start.
fn seq_add(c: Context&, s: i64, p0: i64, p1: i64, d: i64) {
    guard d != 0 else { return; }
    if rec_on { rec::seq_add(s, p0, p1, d); }
    kp_mark_stale(s, kp_stale_pos(s, if d < 0 { p0 + d } else { p0 }));
    let bit: u64 = 1 << s;
    let from = max(p0, 0);
    let to = if p1 < 0 { 1 << 62 } else { p1 };
    guard from != to else { return; }
    for k in caches.len {
        guard caches[k].strm == stream_of(s) else { continue; }
        let lo = caches[k].lo;
        var new_head = -1;
        for i in caches[k].size {
            let q = cell_pos[lo + i];
            guard q >= from && q < to && cell_seqs[lo + i] & bit != 0 else { continue; }
            cell_pos[lo + i] = q + d;
            cell_shift[lo + i] += d;
            has_shift = true;
            if cell_pos[lo + i] < 0 {
                cell_pos[lo + i] = -1;
                cell_seqs[lo + i] = 0;
                cell_shift[lo + i] = 0;
                caches[k].n_used--;
                if new_head < 0 { new_head = i; }
            }
        }
        caches[k].head = max(new_head, 0);
    }
    if s == 0 { c.n_past = seq_pos_max(0) + 1; }
}

// Divides the positions p0..p1 (p1 < 0: all from p0) of sequence s by d
// (llama_memory_seq_div). The keys are rotated by the old position less the
// new one, as llama_kv_cells::pos_div records it.
fn seq_div(c: Context&, s: i64, p0: i64, p1: i64, d: i64) {
    guard d != 1 else { return; }
    if rec_on { rec::seq_div(s, p0, p1, d); }
    kp_mark_stale(s, 0);
    let bit: u64 = 1 << s;
    let from = max(p0, 0);
    let to = if p1 < 0 { 1 << 62 } else { p1 };
    guard from != to else { return; }
    for i in cell_pos.len {
        let q = cell_pos[i];
        guard q >= from && q < to && cell_seqs[i] & bit != 0 else { continue; }
        cell_pos[i] = q / d;
        cell_shift[i] += q - cell_pos[i];
        has_shift = true;
    }
    if s == 0 { c.n_past = seq_pos_max(0) + 1; }
}

// Whether a layer ropes its keys (llama_hparams::has_rope, the rope_pattern
// of each architecture).
fn has_rope(hp: model::HParams&, il: i64) -> bool {
    return match hp.arch {
        Smollm3 => (il + 1) % hp.n_no_rope_layer_step != 0,
        Afmoe => hp.n_no_rope_layer_step > 0 && (il + 1) % hp.n_no_rope_layer_step != 0,
        Smallthinker => hp.n_no_rope_layer_step == hp.n_layer || il % hp.n_no_rope_layer_step != 0,
        Exaone4 => hp.swa_type == model::Swa.None || hp.is_swa[il],
        Granite, GraniteHybrid => hp.rope_finetuned,
        Baichuan => hp.n_layer == 32,      // only the 7B
        Cohere2, Bienenelfe1, Maple, MuseGlimmer, MuseSpark, Ergo => hp.is_swa[il],
        Llama4, Flint, ExaoneMoe, DomynEdge, MaionCoder, MistralLarge4, Ricursive, GraniteSwa, Cohere2moe => hp.rope_pattern[il],
        _ => true,
    };
}

// A layer's rope, as a K-shift rotates its keys (llama_model::get_rope_params
// and the architectures' own): the dimensions from n_offs, by the base and
// scale of its kind of layer; with k_norm, a norm's weight to take off first.
struct RopeParams { n_rot: i64, n_offs: i64, n_ctx_orig: i64, freq_base: f32, freq_scale: f32, ext_factor: f32,
                    attn_factor: f32, beta_fast: f32, beta_slow: f32, factors: ggml::Tensor, k_norm: ggml::Tensor,
                    rope_type: i32 }

fn rope_params(m: model::Model&, c: Context&, il: i64) -> RopeParams {
    let hp .= m.hp;
    let ly = m.layers[il];
    let swa = hp.is_swa[il];
    var rp = RopeParams {
        n_rot: model::rot(hp, il),
        n_offs: if hp.n_lora_kv > 0 { model::head_k(hp, il) - model::rot(hp, il) } else { 0 },
        freq_base: if swa { hp.rope_freq_base_train_swa } else { c.cp.freq_base },
        n_ctx_orig: c.cp.n_ctx_orig,
        freq_scale: if swa { hp.rope_freq_scale_train_swa } else { c.cp.freq_scale },
        ext_factor: c.cp.ext_factor,
        attn_factor: c.cp.attn_factor,
        beta_fast: c.cp.beta_fast,
        beta_slow: c.cp.beta_slow,
        factors: rope_factors(m, c, ly),
        k_norm: ggml::NONE,
        rope_type: hp.rope_type,
    };
    let a = hp.arch;
    if a == model::Arch.Cohere2 || a == model::Arch.Exaone4 || a == model::Arch.Lfm2 || a == model::Arch.Limite || a == model::Arch.Flint || a == model::Arch.ExaoneMoe || a == model::Arch.GraniteSwa ||
       a == model::Arch.Cohere2moe || a == model::Arch.DomynEdge {
        // the sliding-window layers with the global base and scale
        rp.freq_base = c.cp.freq_base;
        rp.freq_scale = c.cp.freq_scale;
    } else if a == model::Arch.Olmo2 {
        rp.freq_base = c.cp.freq_base;
        if swa { rp.freq_scale = 1.0; rp.ext_factor = 0.0; rp.attn_factor = 1.0; }   // without YaRN
    } else if a == model::Arch.Dots3note {
        rp.freq_scale = c.cp.freq_scale;     // every layer's, the sliding-window ones' too
    } else if a == model::Arch.Mellum && swa {
        // the sliding-window layers without YaRN
        rp.ext_factor = 0.0;
        rp.attn_factor = 1.0;
        rp.beta_fast = 32.0;
        rp.beta_slow = 1.0;
    } else if (a == model::Arch.Laguna || a == model::Arch.Aion) && swa {
        // the sliding-window layers: a plain rope, no YaRN
        rp.n_ctx_orig = hp.n_ctx_train;
        rp.ext_factor = 0.0;
        rp.attn_factor = 1.0;
        rp.beta_fast = 0.0;
        rp.beta_slow = 0.0;
    } else if a == model::Arch.FalconH1 || a == model::Arch.PanguEmbed {
        rp.factors = ggml::NONE;
    } else if a == model::Arch.Cogvlm {
        // a plain rope: no YaRN, no factors
        rp.n_ctx_orig = 0;
        rp.freq_base = 10000.0;
        rp.freq_scale = 1.0;
        rp.ext_factor = 0.0;
        rp.attn_factor = 1.0;
        rp.beta_fast = 0.0;
        rp.beta_slow = 0.0;
        rp.factors = ggml::NONE;
    } else if a == model::Arch.HunyuanDense || a == model::Arch.HunyuanMoe || a == model::Arch.Maincoder {
        rp.k_norm = ly.attn_k_norm;
    } else if a == model::Arch.Deepseek2Ocr {
        // NEOX over the whole head, without YaRN or factors
        rp.n_rot = model::head_k(hp, il);
        rp.n_offs = 0;
        rp.rope_type = ggml::ROPE_TYPE_NEOX;
        rp.n_ctx_orig = 0;
        rp.freq_scale = 1.0;
        rp.ext_factor = 0.0;
        rp.attn_factor = 1.0;
        rp.beta_fast = 0.0;
        rp.beta_slow = 0.0;
        rp.factors = ggml::NONE;
    }
    return rp;
}

// x roped with its layer's parameters (build_rope, get_rope_params).
fn rope_rp(b: Build&, m: model::Model&, x: ggml::Tensor, rp: RopeParams) -> ggml::Tensor {
    return ggml::rope_ext(b.ctx, x, b.inp.pos, rp.factors, rp.n_rot as i32, rp.rope_type, rp.n_ctx_orig as i32,
                          rp.freq_base, rp.freq_scale, rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);
}

// The rotation of a layer's keys k, [n_embd_k_gqa, n_cells], by each cell's
// shift (build_rope_shift): in place on the rotated dimensions, or through
// f32 when a norm's weight has to come off first and go back on after.
fn rope_shift(ctx: ggml::Ctx, m: model::Model&, c: Context&, k: ggml::Tensor, shift: ggml::Tensor, il: i64) -> ggml::Tensor {
    let hp .= m.hp;
    let rp = rope_params(m, c, il);
    let n_head_kv = hp.n_head_kv[il] as i64;
    let n_embd_head_k = model::head_k(hp, il);
    let n_embd_k_gqa = model::n_embd_k_gqa(hp, il);
    let n_cells = ggml::ne(k, 1);
    if rp.k_norm.p == 0 {
        let typ = ggml::tensor_type(k);
        let k_rope = ggml::view_3d(ctx, k, rp.n_rot, n_head_kv, n_cells, ggml::row_size(typ, n_embd_head_k),
                                   ggml::row_size(typ, n_embd_k_gqa), ggml::row_size(typ, rp.n_offs));
        return ggml::rope_ext_inplace(ctx, k_rope, shift, rp.factors, rp.n_rot as i32, rp.rope_type, rp.n_ctx_orig as i32,
                                      rp.freq_base, rp.freq_scale, rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);
    }
    var tmp = ggml::reshape_3d(ctx, ggml::cast(ctx, k, ggml::TYPE_F32), n_embd_head_k, n_head_kv, n_cells);
    tmp = ggml::div(ctx, tmp, rp.k_norm);
    tmp = ggml::rope_ext(ctx, tmp, shift, rp.factors, rp.n_rot as i32, rp.rope_type, rp.n_ctx_orig as i32,
                         rp.freq_base, rp.freq_scale, rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);
    if rp.n_offs > 0 { tmp = ggml::rope_set_offset(tmp, rp.n_offs as i32); }
    tmp = ggml::mul(ctx, tmp, rp.k_norm);
    return ggml::cpy(ctx, tmp, k);
}

// The keys of the cells whose positions moved rotated by how far they moved
// (llama_kv_cache::update with do_shift, build_graph_shift), each layer's
// that ropes them, before the next ubatch.
fn apply_shift(c: Context&, m: model::Model&) {
    guard has_shift else { return; }
    guard can_shift(c, m) else { abort("decode: this model's cache cannot shift its positions (K-shift)"); }
    if m.hp.rope_type != ggml::ROPE_TYPE_NONE {
        drop_graph();
        let gctx = ggml::init_graph(max_nodes() * ggml::tensor_overhead() + ggml::graph_overhead_custom(max_nodes(), false));
        let gf = ggml::new_graph_custom(gctx, max_nodes(), false);
        // one input for the base caches' cells, one for the sliding-window layers', all their streams'
        var shifts: ggml::Tensor[..2] = [];
        shifts.push(ggml::new_tensor_1d(gctx, ggml::TYPE_I32, c.n_ctx));
        if c.n_swa_cells > 0 { shifts.push(ggml::new_tensor_1d(gctx, ggml::TYPE_I32, n_stream * c.n_swa_cells)); }
        for t in shifts { ggml::set_input(t); }
        var any = false;
        for il in m.hp.n_layer as i64 {
            guard c.k[il].p != 0 && has_rope(m.hp, il) else { continue; }
            let k = if c.n_swa_cells > 0 && m.hp.is_swa[il] { 1 } else { 0 };
            ggml::build_forward_expand(gf, rope_shift(gctx, m, c, c.k[il], shifts[k], il));
            any = true;
        }
        if any {
            if c.sched.p != 0 { ggml::sched_reset(c.sched); }
            guard alloc_graph(c, gf) else { abort("decode: failed to allocate the K-shift graph"); }
            var lo = 0;
            for t in shifts {
                let n = ggml::ne(t, 0);
                if ggml::allocated(t) {
                    var data: i32[>..] = [];
                    for i in lo..lo + n { data.push(cell_shift[i] as i32); }
                    ggml::backend_set_i32(t, data);
                }
                lo += n;
            }
            guard compute_graph(c, m, gf, false) else { abort("decode: K-shift compute failed"); }
        }
        ggml::free(gctx);
    }
    for i in cell_shift.len { cell_shift[i] = 0; }
    has_shift = false;
}

// Keeps the first n positions of sequence s, forgets the rest:
// llama_memory_seq_rm(mem, s, n, -1). A recurrent state cannot go back, so
// it is cleared unless n keeps all of it; the positions kept: n or 0.
fn keep_first(c: Context&, m: model::Model&, s: i64, n: i64) -> i64 {
    // the last position in any cache: a checkpoint restored may end the sliding-window one earlier
    var have = rs_seq_pos(c, s) + 1;
    for k in caches.len { have = max(have, cache_pos_max(k, s) + 1); }
    if n >= have { return have; }
    if any_recurrent(m) {
        // a recurrent state is kept whole when it ends before n, else forgotten
        // whole: from 0, or a cut inside it, which it cannot take back; with
        // one sequence the whole memory, else that sequence's cells and state
        let r = rs_seq_pos(c, s);
        if n <= 0 || (r >= 0 && n <= r) {
            if rec::size == 1 { clear(c); return 0; }
            seq_rm(c, s, -1, -1);
            return 0;
        }
    }
    seq_rm(c, s, n, -1);
    return n;
}

// The runs of consecutive cells of idxs: (first, count) pairs.
fn cell_runs(idxs: const i64[:], runs: i64[>..]&) {
    var a = 0;
    while a < idxs.len {
        var e = a + 1;
        while e < idxs.len && idxs[e] == idxs[e - 1] + 1 { e++; }
        runs.push(idxs[a]);
        runs.push(e - a);
        a = e;
    }
}

// The element of a transposed V tensor t holding value j of cell idx of cache k.
fn v_trans_at(t: ggml::Tensor, k: i64, j: i64, idx: i64) -> i64 {
    caches[k].row0 * ggml::ne(t, 0) + j * caches[k].size + idx
}

// Whether a batch of tokens of these sequences fits in the cells no sequence
// holds, of each one's stream. Those of the base caches: the sliding-window
// layers' own free the cells out of the window.
fn fits(c: Context&, m: model::Model&, pos: const i64[:], seqs: const u64[:]) -> bool {
    // a recurrent model without attention: a cell of its own for each sequence
    guard kv_on else { return true; }
    // a base cache with a window (moshi): the cells it hides count too
    if caches[base_cache(0)].swa > 0 { return fits_placed(c, m, pos, seqs); }
    var need: i64[..64] = [];
    for _ in n_stream { need.push(0); }
    for bits in seqs { need[stream_of(ctz(bits))]++; }
    for st in n_stream {
        if caches[base_cache(st)].size - caches[base_cache(st)].n_used < need[st] { return false; }
    }
    return true;
}

// fits for a cache whose free cells depend on the positions (llama_kv_cache::prepare):
// the batch's ubatches, as decode_seqs makes them, each placed in its cells
// (find_slot, apply_ubatch), then the cells as they were.
fn fits_placed(c: Context&, m: model::Model&, pos: const i64[:], seqs: const u64[:]) -> bool {
    var ubs: i64[>..] = [];
    var ub_len: i64[>..] = [];
    if n_stream > 1 || rec_on {
        let sequential = n_stream > 1 || !(has_attn_cache(c, m) && c.unified);
        // coupled sequences: decode_seqs stops
        if sequential { for bits in seqs { guard popcount(bits) == 1 else { return true; } } }
        split_equal_plan(seqs, c.n_ubatch, sequential, ubs, ub_len);
    } else {
        for i in seqs.len { ubs.push(i); }
        var start = 0;
        while start < seqs.len {
            ub_len.push(min(c.n_ubatch, seqs.len - start));
            start += c.n_ubatch;
        }
    }
    let saved_pos = copy(cell_pos);
    let saved_seqs = copy(cell_seqs);
    let saved_shift = copy(cell_shift);
    let saved_caches = copy(caches);
    var ok = true;
    var at = 0;
    var ub_pos: i64[>..] = [];
    var ub_seqs: u64[>..] = [];
    var cells: i64[>..] = [];
    for len in ub_len {
        ub_pos.clear();
        ub_seqs.clear();
        for i in ubs[at..at + len] { ub_pos.push(pos[i]); ub_seqs.push(seqs[i]); }
        at += len;
        // the streams of the ubatch, a slice of n_tps tokens each (decode_ubatch)
        let n_ub_streams = if n_stream > 1 { popcount(seqs_all(ub_seqs)) } else { 1 };
        let n_tps = len / n_ub_streams;
        for sl in n_ub_streams {
            let a = sl * n_tps;
            let st = stream_of(ctz(ub_seqs[a]));
            for kind in 2 {
                guard kind == 0 || c.n_swa_cells > 0 else { continue; }
                let k = if kind == 0 { base_cache(st) } else { swa_cache(st) };
                if !find_slot_try(k, n_tps, cells) { ok = false; break; }
                apply_slot(k, cells, ub_pos[a..a + n_tps], ub_seqs[a..a + n_tps]);
            }
            guard ok else { break; }
        }
        guard ok else { break; }
    }
    for v, i in saved_pos { cell_pos[i] = v; }
    for v, i in saved_seqs { cell_seqs[i] = v; }
    for v, i in saved_shift { cell_shift[i] = v; }
    for v, i in saved_caches { caches[i] = v; }
    return ok;
}

// The cells of cache k for n tokens (find_slot, not contiguous), counted from
// its first: free cells from the head on, or from the start when enough
// cells before the head are free. With a window, a cell the next token of
// each of its sequences cannot see is free too (one shared by several after
// a seq_cp in a unified cache, once out of the window for all of them).
fn find_slot(k: i64, n: i64, idxs: i64[>..]&) {
    guard find_slot_try(k, n, idxs) else { abort("decode: the context is full"); }
}

// find_slot, false when the cells are not there
fn find_slot_try(k: i64, n: i64, idxs: i64[>..]&) -> bool {
    let lo = caches[k].lo;
    let size = caches[k].size;
    let swa = caches[k].swa;
    guard n <= size else { return false; }
    // the next position of each sequence in the cache
    var next: i64[..64] = [];
    if swa > 0 { for s in 64 { next.push(cache_pos_max(k, s) + 1); } }
    idxs.clear();
    var head_cur = if caches[k].head > caches[k].n_used + 2 * n { 0 } else { caches[k].head };
    var n_tested = 0;
    loop {
        if head_cur + 1 > size {
            n_tested += size - head_cur;
            head_cur = 0;
            continue;
        }
        let idx = head_cur;
        head_cur++;
        n_tested++;
        var can_use = cell_pos[lo + idx] < 0;
        if !can_use && swa > 0 {
            can_use = true;
            var bits = cell_seqs[lo + idx];
            while bits != 0 {
                if !swa_masked(k, cell_pos[lo + idx], next[ctz(bits)]) { can_use = false; break; }
                bits &= bits - 1;
            }
        }
        if can_use { idxs.push(idx); }
        if idxs.len == n { break; }
        guard n_tested < size else { return false; }
    }
    return true;
}

// Places the tokens of a ubatch in the cells idxs of cache k (apply_ubatch).
// A cell overwritten held a position out of its sequences' window: the
// positions up to it of each of them go too, so that each sequence keeps
// the positions from its smallest to its last.
fn apply_slot(k: i64, idxs: const i64[:], pos: const i64[:], seqs: const u64[:]) {
    let lo = caches[k].lo;
    var max_rm: i64[..64] = [];
    for s in 64 { max_rm.push(-1); }
    for idx, i in idxs {
        if cell_pos[lo + idx] >= 0 {
            var bits = cell_seqs[lo + idx];
            while bits != 0 {
                let s = ctz(bits);
                max_rm[s] = max(max_rm[s], cell_pos[lo + idx]);
                bits &= bits - 1;
            }
            caches[k].n_used--;
        }
        cell_pos[lo + idx] = pos[i];
        cell_seqs[lo + idx] = seqs[i];
        cell_shift[lo + idx] = 0;
        caches[k].n_used++;
    }
    for s in 64 {
        guard max_rm[s] >= 0 else { continue; }
        let p_min = cache_pos_min(k, s);
        if p_min <= max_rm[s] { cache_rm(k, s, p_min, max_rm[s] + 1); }
    }
    caches[k].head = idxs[idxs.len - 1] + 1;
}

// The slices of a ubatch (get_n_kv_slices): one per sequence when the
// tokens are runs of equal length with one sequence each, else one.
fn n_slices_of(seqs: const u64[:]) -> i64 {
    var all: u64 = 0;
    for s in seqs { all |= s; }
    let n_unq = popcount(all);
    if n_unq == 1 { return 1; }
    if seqs.len % n_unq == 0 {
        let n_tps = seqs.len / n_unq;
        var runs = true;
        for s, i in seqs {
            if popcount(s) != 1 || s != seqs[i - i % n_tps] { runs = false; break; }
        }
        if runs { return n_unq; }
    }
    return 1;
}

// The cells of cache k each slice attends to (get_kv_rows_slices,
// get_n_kv_rows, get_seq_cells): those of the slice's sequences, in position
// order for a single sequence and in cell order for several, and (swa) at a
// position from the slice's first one's window on; padded with -1 to the
// longest list, padded to 256.
fn kv_rows(k: i64, pos: const i64[:], seqs: const u64[:], n_slices: i64, rows: i32[>..]&) -> i64 {
    let lo = caches[k].lo;
    let size = caches[k].size;
    let swa = caches[k].swa;
    let n_tps = pos.len / n_slices;
    let used = used_max_p1(k);
    var masks: u64[>..] = [];
    var p_mins: i64[>..] = [];
    for s in n_slices {
        var bits: u64 = 0;
        if n_slices == 1 { for x in seqs { bits |= x; } } else { bits = seqs[s * n_tps]; }
        masks.push(bits);
        var p_min = -1;
        if swa > 0 {
            var p = pos[s * n_tps];
            for i in 1..n_tps { p = min(p, pos[s * n_tps + i]); }
            p_min = if caches[k].chunked { (p / swa) * swa } else { p - swa + 1 };
        }
        p_mins.push(p_min);
    }
    // the longest list: a cell of several of the slice's sequences counted once for each
    var n_max = 0;
    for s in n_slices {
        var n = 0;
        for i in size {
            let q = cell_pos[lo + i];
            if q >= 0 && q >= p_mins[s] { n += popcount(cell_seqs[lo + i] & masks[s]); }
        }
        n_max = max(n_max, min(n, used));
    }
    let n_rows = min(pad_to(n_max, 256), size);
    rows.clear();
    for s in n_slices {
        let start = rows.len;
        if popcount(masks[s]) == 1 {
            seq_cells_by_pos(lo, used, masks[s], p_mins[s], rows);
        } else {
            for i in used {
                let q = cell_pos[lo + i];
                if q >= 0 && cell_seqs[lo + i] & masks[s] != 0 && q >= p_mins[s] { rows.push(i as i32); }
            }
        }
        guard rows.len - start <= n_rows else { abort("decode: kv rows overflow"); }
        while rows.len - start < n_rows { rows.push(-1); }
    }
    return n_rows;
}

// The cells of one sequence (mask) at a position from p_min on, in position
// order, appended to rows: reusing a freed cell must not change the order of
// the attention sum. Positions without gaps or repeats from the first, all of
// them kept, go each to its place; else sorted by position, then cell.
fn seq_cells_by_pos(lo: i64, used: i64, mask: u64, p_min: i64, rows: i32[>..]&) {
    var cells: i64[>..] = [];
    var p_lo = 0;
    var p_hi = 0;
    for i in used {
        let q = cell_pos[lo + i];
        guard q >= 0 && cell_seqs[lo + i] & mask != 0 else { continue; }
        if cells.len == 0 || q < p_lo { p_lo = q; }
        if cells.len == 0 || q > p_hi { p_hi = q; }
        cells.push(i);
    }
    guard cells.len > 0 else { return; }
    let start = rows.len;
    var dense = p_lo >= p_min && p_hi - p_lo + 1 == cells.len;
    if dense {
        rows.resize(start + cells.len, -1);
        for i in cells {
            let j = start + cell_pos[lo + i] - p_lo;
            if rows[j] >= 0 { dense = false; }
            rows[j] = i as i32;
        }
    }
    // gaps and repeated positions can cancel out in the range check above
    if !dense {
        rows.resize(start, 0);
        sort(cells) { a, b => cell_pos[lo + a] < cell_pos[lo + b] || (cell_pos[lo + a] == cell_pos[lo + b] && a < b) };
        for i in cells { if cell_pos[lo + i] >= p_min { rows.push(i as i32); } }
    }
}

// Runs tokens, at positions n_past.., through the model as sequence 0, in
// ubatches of at most c.n_ubatch tokens (llama_decode's split_simple);
// writes the logits of the last one to logits. With `outputs` (indices into
// tokens, in order), the logits of those tokens instead, one row of n_vocab
// after another.
fn decode(c: Context&, m: model::Model&, tokens: const i32[:], logits: f32[>..]&, outputs: const i32[:] = []) {
    var pos: i64[>..] = [];
    var seqs: u64[>..] = [];
    for t in tokens.len { pos.push(c.n_past + t); seqs.push(1); }
    decode_seqs(c, m, tokens, pos, seqs, logits, outputs, c.n_ubatch);
}

// Runs a batch of tokens of several sequences through the model
// (llama_decode): token i at position pos[i], in the sequences whose bits
// seqs[i] holds, in ubatches of at most n_ubatch tokens. Writes the logits
// of the tokens `outputs` names (indices into tokens, in order), one row of
// n_vocab after another; with no outputs, those of the last token.
// With no outputs asked for, the batch's last token's (llama_batch_allocr's
// without logits); none when last_output is false (a batch whose logits are
// all unset, as mtmd's helper and llama-server leave the ones they do not read).
fn decode_seqs(c: Context&, m: model::Model&, tokens: const i32[:], pos: const i64[:], seqs: const u64[:],
               logits: f32[>..]&, outputs: const i32[:] = [], n_ubatch: i64 = 512, last_output: bool = true) {
    guard tokens.len > 0 else { abort("decode: no tokens"); }
    embd_seq_has = 0;
    decode_failed = model::no_memory(m) && !encoder_fits(c, tokens.len);
    guard !decode_failed else { return; }
    if m.hp.arch == model::Arch.T5 {
        for s in seqs { guard s == 1 else { abort("decode: this model's cache holds one sequence"); } }
    }
    if n_stream > 1 {
        decode_split_equal(c, m, tokens, pos, seqs, logits, outputs, n_ubatch, true, last_output);
        return;
    }
    if c.embeddings {
        decode_all_outputs(c, m, tokens, pos, seqs, logits, outputs, n_ubatch);
        return;
    }
    // the recurrent memory's ubatches (init_batch): split_equal, sequential but
    // for a hybrid's unified cache
    if rec_on {
        decode_split_equal(c, m, tokens, pos, seqs, logits, outputs, n_ubatch, !(has_attn_cache(c, m) && c.unified), last_output);
        return;
    }
    logits.clear();
    var row: f32[>..] = [];
    var outs: i32[>..] = [];
    var start = 0;
    var k0 = 0;
    while start < tokens.len {
        let end = min(start + n_ubatch, tokens.len);
        outs.clear();
        while k0 < outputs.len && outputs[k0] < end { outs.push(outputs[k0] - start as i32); k0++; }
        // with none asked for, the batch's last token's (llama_batch_allocr); a
        // ubatch with no output computes none, as llama_decode's
        if outputs.len == 0 && end == tokens.len && last_output { outs.push((end - start - 1) as i32); }
        let wanted = outs.len > 0;
        decode_ubatch(c, m, tokens[start..end], pos[start..end], seqs[start..end], outs, row);
        if wanted { logits.append(row); }
        start = end;
    }
    c.n_past = seq_pos_max(0) + 1;
}

// decode_seqs with c.embeddings: every token is output (llama_batch_allocr
// overrides the batch's marks, with its warning), its hidden state kept in
// embd_out (the last ubatch's); logits gets the rows asked for, as
// decode_seqs gives them.
fn decode_all_outputs(c: Context&, m: model::Model&, tokens: const i32[:], pos: const i64[:], seqs: const u64[:],
                      logits: f32[>..]&, outputs: const i32[:], n_ubatch: i64) {
    // llama.cpp fails an assertion on a batch of several ubatches pooled by their mean
    if pools(c) && c.pooling == Pooling.Mean && tokens.len > n_ubatch { abort("embeddings with mean pooling: the batch must fit in one ubatch"); }
    let n_marked = if outputs.len > 0 { outputs.len } else { 1 };
    if n_marked < tokens.len {
        write_stderr("init: embeddings required but some input tokens were not marked as outputs -> overriding\n");
    }
    logits.clear();
    var row: f32[>..] = [];
    var outs: i32[>..] = [];
    var embd_all: f32[>..] = [];     // without pooling, every ubatch's hidden states (llama_context's embd)
    var start = 0;
    var k0 = 0;
    while start < tokens.len {
        var end = min(start + n_ubatch, tokens.len);
        if rec_on { end = split_seq_end(seqs, start, end); }
        outs.clear();
        for j in end - start { outs.push(j as i32); }
        decode_ubatch(c, m, tokens[start..end], pos[start..end], seqs[start..end], outs, row);
        if !pools(c) && (end < tokens.len || start > 0) { embd_all.append(embd_out); }
        let n_vocab = row.len / outs.len;
        // the rows asked for, or the batch's last token's
        while k0 < outputs.len && outputs[k0] < end {
            let j = outputs[k0] - start;
            logits.append(row[j * n_vocab..(j + 1) * n_vocab]);
            k0++;
        }
        if outputs.len == 0 && end == tokens.len { logits.append(row[(end - start - 1) * n_vocab..]); }
        start = end;
    }
    if embd_all.len > 0 {
        embd_out.clear();
        embd_out.append(embd_all);
    }
    c.n_past = seq_pos_max(0) + 1;
}

// The end of the recurrent memory's ubatch from start (split_seq): the
// tokens whose sequences are within the last one's, at most up to end. The
// batch's tokens of each sequence one after another: a later token that
// split_seq would gather into the ubatch is not ported.
fn split_seq_end(seqs: const u64[:], start: i64, end: i64) -> i64 {
    var cur = seqs[start];
    var e = start + 1;
    while e < end && (seqs[e] & cur) == seqs[e] {
        cur = seqs[e];
        e++;
    }
    if e < end {
        for k in seqs.len - e {
            guard (seqs[e + k] & cur) != seqs[e + k] else { abort("decode: embeddings of interleaved sequences in a recurrent model: not ported yet"); }
        }
    }
    return e;
}

// decode_seqs in ubatches of the same number of tokens of each of their
// sequence sets (split_equal): the sets of the first tokens not used that
// do not overlap (sequential: one sequence each, with consecutive ids), the
// tokens of each in the batch's order, one set's after another's.
fn decode_split_equal(c: Context&, m: model::Model&, tokens: const i32[:], pos: const i64[:], seqs: const u64[:],
                      logits: f32[>..]&, outputs: const i32[:], n_ubatch: i64, sequential: bool, last_output: bool = true) {
    let n = tokens.len;
    if sequential {
        for bits in seqs {
            guard popcount(bits) == 1 else {
                abort("split_equal: sequential split is not supported when there are coupled sequences in the input batch (you may need to use the -kvu flag)");
            }
        }
    }
    // the row of logits of each token asked for, in outputs' order
    var out_of: i64[>..] = [];
    out_of.resize(n, -1);
    for o, k in outputs { out_of[o] = k; }
    if outputs.len == 0 && last_output { out_of[n - 1] = 0; }
    let n_out = if outputs.len == 0 && last_output { 1 } else { outputs.len };
    var rows: f32[>..] = [];
    var ubs: i64[>..] = [];
    var ub_len: i64[>..] = [];
    split_equal_plan(seqs, n_ubatch, sequential, ubs, ub_len);
    var ub_tokens: i32[>..] = [];
    var ub_pos: i64[>..] = [];
    var ub_seqs: u64[>..] = [];
    var outs: i32[>..] = [];
    var whose: i64[>..] = [];
    var row: f32[>..] = [];
    var at = 0;
    for len in ub_len {
        ub_tokens.clear();
        ub_pos.clear();
        ub_seqs.clear();
        outs.clear();
        whose.clear();
        for i in ubs[at..at + len] {
            if out_of[i] >= 0 { outs.push(ub_tokens.len as i32); whose.push(out_of[i]); }
            ub_tokens.push(tokens[i]);
            ub_pos.push(pos[i]);
            ub_seqs.push(seqs[i]);
        }
        at += len;
        // a ubatch whose logits are not asked for: those of its last token, dropped
        let wanted = outs.len > 0;   // a ubatch with no output computes none
        decode_ubatch(c, m, ub_tokens, ub_pos, ub_seqs, outs, row);
        guard wanted else { continue; }
        let n_vocab = row.len / outs.len;
        if rows.len == 0 { rows.resize(n_out * n_vocab, 0.0); }
        for k, j in whose {
            for x in n_vocab { rows[k * n_vocab + x] = row[j * n_vocab + x]; }
        }
    }
    logits.clear();
    logits.append(rows);
    c.n_past = seq_pos_max(0) + 1;
}

// split_equal's ubatches: the batch's tokens of each, one ubatch after
// another in ubs, each ubatch's count in ub_len.
fn split_equal_plan(seqs: const u64[:], n_ubatch: i64, sequential: bool, ubs: i64[>..]&, ub_len: i64[>..]&) {
    let n = seqs.len;
    var used: bool[>..] = [];
    used.resize(n, false);
    var n_used = 0;
    while n_used < n {
        // the sequence sets: that of the first token not used, then the next ones
        var set: u64[..64] = [];
        var taken: u64 = 0;
        for i in n {
            guard !used[i] && (seqs[i] & taken) == 0 else { continue; }
            guard !sequential || set.len == 0 || ctz(seqs[i]) == ctz(set[set.len - 1]) + 1 else { continue; }
            set.push(seqs[i]);
            taken |= seqs[i];
        }
        // the tokens of each not used yet, in order
        var cur: i64[..64] = [];
        for _ in set.len { cur.push(0); }
        var per: i64[>..] = [];     // the tokens of the ubatch, sequence after sequence: set.len lists
        var n_tps = 0;
        loop {
            // one more token of each, while each has one
            var next: i64[..64] = [];
            for sl, j in set {
                var i = cur[j];
                while i < n && (used[i] || seqs[i] != sl) { i++; }
                guard i < n else { break; }
                next.push(i);
            }
            guard next.len == set.len else { break; }
            for i, j in next { used[i] = true; cur[j] = i + 1; per.push(i); }
            n_used += set.len;
            n_tps++;
            if (n_tps + 1) * set.len > n_ubatch { break; }
        }
        for j in set.len {
            for t in n_tps { ubs.push(per[t * set.len + j]); }
        }
        ub_len.push(n_tps * set.len);
    }
}

// Runs embeddings in place of tokens (llama_decode of a batch of
// embeddings, as mtmd's image chunks): pos.len of them, n_embd each, at
// positions pos, in sequence s, in ubatches of at most n_ubatch. Not causal:
// they see each other, all of them (mtmd_decode_use_non_causal), and must fit
// in one ubatch. Writes the last one's logits to logits. planes: an
// image's M-RoPE positions (decode_ubatch's), 4 * pos.len of them.
// With c.embeddings every row is output; else the last token's, or none when
// last_output is false (mtmd's helper sets no logits for a media chunk).
fn decode_embd(c: Context&, m: model::Model&, embd: const f32[:], pos: const i64[:], s: i64, logits: f32[>..]&,
               n_ubatch: i64 = 512, causal: bool = true, planes: const i64[:] = [], last_output: bool = true) {
    let n = pos.len;
    let n_embd = model::n_embd_inp(m.hp);
    guard n > 0 && embd.len == n * n_embd else { abort("decode: embeddings and positions do not match"); }
    guard causal || n <= n_ubatch else { abort("decode: non-causal embeddings must fit in one ubatch"); }
    var seqs: u64[>..] = [];
    for _ in n { seqs.push(1 << s); }
    // with c.embeddings every row is output, the batch's last one marked
    if c.embeddings && n > 1 {
        write_stderr("init: embeddings required but some input tokens were not marked as outputs -> overriding\n");
    }
    var row: f32[>..] = [];
    var outs: i32[>..] = [];
    var start = 0;
    while start < n {
        let end = min(start + n_ubatch, n);
        outs.clear();
        if c.embeddings { for j in end - start { outs.push(j as i32); } } else if last_output && end == n { outs.push((end - start - 1) as i32); }
        var ub_planes: i64[>..] = [];
        if planes.len > 0 {
            for j in 4 { ub_planes.append(planes[j * n + start..j * n + end]); }
        }
        decode_ubatch(c, m, [], pos[start..end], seqs[start..end], outs, row,
                      embd[start * n_embd..end * n_embd], causal, ub_planes);
        if end == n && outs.len > 0 {
            let n_vocab = row.len / outs.len;
            logits.clear();
            logits.append(row[(outs.len - 1) * n_vocab..]);
        }
        start = end;
    }
    c.n_past = seq_pos_max(0) + 1;
}

// Runs tokens and embeddings in one batch (llama_decode of a llama_batch_ext
// holding both): row i is tokens[i], or embd's i-th row of n_embd when
// is_embd[i] (embd has a row for every token, the token rows' unread), at
// positions pos, in sequence s, in one ubatch. A ubatch of both kinds is
// mixed (inp_embd's third way in), one of a kind goes the usual way. With
// c.embeddings every row is output: marked says the caller marked them,
// else llama.cpp's warning that it overrides the marks. Writes the last
// row's logits to logits.
fn decode_mixed(c: Context&, m: model::Model&, tokens: const i32[:], embd: const f32[:], is_embd: const bool[:], pos: const i64[:],
                s: i64, logits: f32[>..]&, causal: bool = true, marked: bool = false) {
    let n = pos.len;
    let n_embd = model::n_embd_inp(m.hp);
    guard n > 0 && n <= c.n_ubatch && tokens.len == n && is_embd.len == n && embd.len == n * n_embd else {
        abort("decode: a batch of tokens and embeddings must fit in one ubatch, a token and a row for each");
    }
    var seqs: u64[>..] = [];
    for _ in n { seqs.push(1 << s); }
    if c.embeddings && !marked {
        write_stderr("init: embeddings required but some input tokens were not marked as outputs -> overriding\n");
    }
    var outs: i32[>..] = [];
    if c.embeddings { for j in n { outs.push(j as i32); } } else { outs.push((n - 1) as i32); }
    var n_rows = 0;
    for e in is_embd { if e { n_rows++; } }
    var row: f32[>..] = [];
    if n_rows == n {
        decode_ubatch(c, m, [], pos, seqs, outs, row, embd, causal);
    } else if n_rows == 0 {
        decode_ubatch(c, m, tokens, pos, seqs, outs, row, [], causal);
    } else {
        decode_ubatch(c, m, tokens, pos, seqs, outs, row, embd, causal, [], is_embd);
    }
    let n_vocab = row.len / outs.len;
    logits.clear();
    logits.append(row[(outs.len - 1) * n_vocab..]);
    c.n_past = seq_pos_max(0) + 1;
}

// What the graph of a ubatch depends on.
struct Shape { n_tokens: i64, n_outputs: i64, n_kv: i64, n_kv_swa: i64, n_slices: i64, n_rows: i64, n_rows_swa: i64, n_enc: i64,
               n_stream: i64, s0: i64,  // the ubatch's streams, a slice each, and the first
               n_slice_outputs: i64,    // gemma4 prunes: the most outputs of a slice
               embd: bool,              // embeddings in place of tokens
               n_mix: i64 = -1,         // a mixed ubatch: its token rows (llm_graph_n_tok_rows); -1 not mixed
               pooled: bool = false,    // a row per sequence (pools)
               n_rank: i64 = 0,         // rank pooling: the ubatch's sequences, a row each
               rs_z: i64 = -1,          // the recurrent state slot set to zero, -1 none (build_rs)
               rs_n: i64 = 1,           // the recurrent cells touched, from rs_head; the sequences; in place
               rs_head: i64 = 0,
               n_seqs: i64 = 1,
               rs_in_place: bool = false,
               msa_n_ps: i64 = 0,       // minimax-m3: the positions its sparse attention spans
               kp_n_pool: i64 = 0,      // glm5-next: its k-pool indexer's pools, padded, and new ones
               kp_n_new: i64 = 0,
               kp_n_group: i64 = 0,     // qwen4exp: tokens per list of QSA's cells, 0 for the mask (sel_group)
               // deepseek4: its plans' sizes that shape the graph (llm_graph_input_dsv4::can_reuse):
               // the persisted rows, the written blocks and the cells the mask spans, of csa, hca and lid
               ds_csa_np: i64 = 0, ds_csa_nw: i64 = 0, ds_csa_nkv: i64 = 0,
               ds_hca_np: i64 = 0, ds_hca_nw: i64 = 0, ds_hca_nkv: i64 = 0,
               ds_lid_np: i64 = 0, ds_lid_nw: i64 = 0, ds_lid_nkv: i64 = 0,
               no_cache: bool = false } // a model without memory (decode_no_cache)

// The graph of the last ubatch (llama.cpp's gf_res_prev), kept: a ubatch of
// the same shape runs it again (llm_graph_result::can_reuse), and so is
// spared building it and allocating its tensors, each token while one is
// generated. Its nodes are in init_graph's memory: it is dropped before
// another graph is built there.
struct Kept { b: Build, out: ggml::Tensor, shape: Shape, live: bool }
var kept = Kept { .. };

// Allocates graph g: through the scheduler, over the GPU's and the CPU's
// buffers, when the model is offloaded; else in the CPU's.
fn alloc_graph(c: Context&, g: ggml::Graph) -> bool {
    if c.sched.p != 0 { return ggml::sched_alloc_graph(c.sched, g); }
    return ggml::gallocr_alloc_graph(c.galloc, g);
}

// Runs graph g (allocated by alloc_graph), the CPU's part on c.n_threads, or for a batch
// (more than one token) on c.n_threads_batch.
fn compute_graph(c: Context&, m: model::Model&, g: ggml::Graph, batched: bool) -> bool {
    use_threads(c, m, batched);
    if c.sched.p != 0 { return ggml::sched_graph_compute(c.sched, g) == 0; }
    return ggml::backend_graph_compute(m.backend, g) == 0;
}

// The CPU backend's threads for a graph: the batch's pool and count for more than one token
// (graph_compute's batched)
fn use_threads(c: Context&, m: model::Model&, batched: bool) {
    let batch = batched && c.n_threads_batch > 0;
    llama::set_threadpool(m.backend, if batch && m.threadpool_batch != 0 { m.threadpool_batch } else { m.threadpool });
    ggml::backend_cpu_set_n_threads(m.backend, if batch { c.n_threads_batch } else { c.n_threads });
}

// The scheduler forgets the last graph's backends before one is built,
// which may set some (process_ubatch, graph_get_cb).
fn on_sched(b: Build&, c: Context&, m: model::Model&) {
    guard c.sched.p != 0 else { return; }
    ggml::sched_reset(c.sched);
    guard m.gpu >= 0 else { return; }   // the CPU's scheduler: every node on the CPU
    b.sched = c.sched;
    b.norm_on_dev = b.n_tokens < 32 || m.n_gpu_layers > m.hp.n_layer;
}

fn drop_graph() {
    if kept.b.ctx.p != 0 { ggml::free(kept.b.ctx); }
    kept = Kept { .. };
}

// What the scheduler would allocate on each of its backends (the GPU's, the
// CPU's) for the last graph measured.
var measured_sizes: i64[2];

// Builds the graph of a ubatch of this shape and allocates its tensors: kept.
// With measure, allocates nothing and gives the buffer it would take.
fn build_graph(c: Context&, m: model::Model&, sh: Shape, tracing: bool, measure: bool = false, split_only: bool = false,
               reserve: bool = false) -> i64 {
    drop_graph();
    // a graph only allocated (probe, measure, reserve): deepseek4's plans of their largest sizes
    if measure || split_only || reserve { ds_reserve_plans(c, m, sh.n_tokens); }
    let n_tokens = sh.n_tokens;
    let n_outputs = sh.n_outputs;
    let gctx = ggml::init_graph(max_nodes() * ggml::tensor_overhead() + ggml::graph_overhead_custom(max_nodes(), false));
    guard c.cp.freq_base != 0.0 else { abort("build: the context's rope settings are not resolved (context::init)"); }
    var b = Build {
        ctx: gctx,
        cp: c.cp,
        gf: ggml::new_graph_custom(gctx, max_nodes(), false),
        n_tokens: n_tokens,
        n_kv: sh.n_kv,
        n_kv_swa: sh.n_kv_swa,
        n_stream: sh.n_stream,
        s0: sh.s0,
        msa_n_ps: sh.msa_n_ps,
        kp_n_pool: sh.kp_n_pool,
        kp_n_new: sh.kp_n_new,
        kp_n_group: sh.kp_n_group,
        inp: Inputs {
            tokens: ggml::new_tensor_1d(gctx, ggml::TYPE_I32, n_tokens),
            embd: ggml::NONE,
            pos: ggml::new_tensor_1d(gctx, ggml::TYPE_I32, n_tokens * n_pos_per_embd(m)),
            out_ids: ggml::new_tensor_1d(gctx, ggml::TYPE_I32, n_outputs),
            kv_idxs: ggml::new_tensor_1d(gctx, ggml::TYPE_I64, n_tokens),
            kv_idxs_swa: ggml::NONE,
            mask: ggml::NONE,
            mask_swa: ggml::NONE,
            s_copy: ggml::new_tensor_1d(gctx, ggml::TYPE_I32, sh.rs_n),
            attn_scale: ggml::NONE,
            pos_bucket: ggml::NONE,
            cross_embd: ggml::NONE,
            cross_mask: ggml::NONE,
            rows: ggml::NONE,
            rows_swa: ggml::NONE,
            prune_ids: ggml::NONE,
            prune_keep: ggml::NONE,
            out_mask: ggml::NONE,
            out_mask_swa: ggml::NONE,
        },
        rs_z: sh.rs_z,
        rs_n: sh.rs_n,
        rs_head: sh.rs_head,
        n_seqs: sh.n_seqs,
        rs_in_place: sh.rs_in_place,
        tracing: tracing,
        traced: [],
    };
    b.no_cache = sh.no_cache;
    on_sched(b, c, m);
    fa_nodes.clear();
    fa_layers.clear();
    fa_rows.clear();
    dw_nodes.clear();
    dw_layers.clear();
    let has_swa = m.hp.swa_type != model::Swa.None;
    // the attention's masks: F16 for flash attention, else F32 (build_attn_inp_kv)
    let mask_type: i32 = if c.flash_attn { ggml::TYPE_F16 } else { ggml::TYPE_F32 };
    if sh.n_rows > 0 {      // unified
        b.inp.rows = ggml::new_tensor_2d(gctx, ggml::TYPE_I32, sh.n_rows, sh.n_slices);
        b.inp.mask = ggml::new_tensor_4d(gctx, mask_type, sh.n_rows, n_tokens / sh.n_slices, 1, sh.n_slices);
        ggml::set_input(b.inp.rows);
        if has_swa {
            b.inp.rows_swa = ggml::new_tensor_2d(gctx, ggml::TYPE_I32, sh.n_rows_swa, sh.n_slices);
            b.inp.mask_swa = ggml::new_tensor_4d(gctx, mask_type, sh.n_rows_swa, n_tokens / sh.n_slices, 1, sh.n_slices);
            ggml::set_input(b.inp.rows_swa);
        } else {
            b.inp.rows_swa = b.inp.rows;
            b.inp.mask_swa = b.inp.mask;
        }
    } else {
        let n_tps = n_tokens / sh.n_stream;
        b.inp.mask = ggml::new_tensor_4d(gctx, mask_type, b.n_kv, n_tps, 1, sh.n_stream);
        b.inp.mask_swa = if has_swa { ggml::new_tensor_4d(gctx, mask_type, b.n_kv_swa, n_tps, 1, sh.n_stream) } else { b.inp.mask };
    }
    if c.n_swa_cells > 0 {
        b.inp.kv_idxs_swa = ggml::new_tensor_1d(gctx, ggml::TYPE_I64, n_tokens);
        ggml::set_input(b.inp.kv_idxs_swa);
    }
    // the values' cells, an input of their own as llama.cpp's (one per element with v_trans)
    let n_v_idxs = n_tokens * (if c.v_trans { n_embd_v_gqa_max(m.hp) } else { 1 });
    b.inp.v_idxs = ggml::new_tensor_1d(gctx, ggml::TYPE_I64, n_v_idxs);
    ggml::set_input(b.inp.v_idxs);
    if c.n_swa_cells > 0 {
        b.inp.v_idxs_swa = ggml::new_tensor_1d(gctx, ggml::TYPE_I64, n_v_idxs);
        ggml::set_input(b.inp.v_idxs_swa);
    }
    if sh.embd {
        guard m.per_layer_tok_embd.p == 0 || m.hp.arch == model::Arch.Gemma4 else { abort("decode: embeddings input of a model with per-layer embeddings is not ported yet"); }
        b.embd_in = true;
    }
    if sh.n_mix >= 0 {
        guard m.per_layer_tok_embd.p == 0 else { abort("decode: a mixed ubatch into a model with per-layer embeddings is not ported yet"); }
        b.n_mix = sh.n_mix;
    }
    ggml::set_input(b.inp.tokens);
    ggml::set_input(b.inp.pos);
    ggml::set_input(b.inp.out_ids);
    ggml::set_input(b.inp.kv_idxs);
    ggml::set_input(b.inp.mask);
    if has_swa { ggml::set_input(b.inp.mask_swa); }
    ggml::set_input(b.inp.s_copy);
    b.inp.s_copy_main = ggml::view_1d(gctx, b.inp.s_copy, b.n_seqs, 0);
    b.inp.s_copy_tail = ggml::view_1d(gctx, b.inp.s_copy, b.rs_n - 1, ggml::nb(b.inp.s_copy, 0));
    // get_rs_in_place: the gather and the move have no rows when the states are in their cells
    b.inp.s_copy_rows = ggml::view_1d(gctx, b.inp.s_copy, if b.rs_in_place { 0 } else { b.rs_n }, 0);
    if model::has_encoder(m) {
        // before an encode (a graph measured, reserved or probed) the
        // encoder's output as long as the training context, as llama.cpp's
        // build_inp_cross_embd takes it
        guard c.n_enc > 0 || measure || split_only || reserve else { abort("llama_encode must be called first"); }
        let n_enc = if c.n_enc > 0 { c.n_enc } else { m.hp.n_ctx_train as i64 };
        if m.hp.arch == model::Arch.T5 {
            b.inp.pos_bucket = ggml::new_tensor_2d(gctx, ggml::TYPE_I32, b.n_kv, n_tokens);
            ggml::set_input(b.inp.pos_bucket);
        }
        b.inp.cross_embd = ggml::new_tensor_2d(gctx, ggml::TYPE_F32, m.hp.n_embd, n_enc);
        b.inp.cross_mask = ggml::new_tensor_2d(gctx, mask_type, n_enc, n_tokens);
        ggml::set_input(b.inp.cross_embd);
        ggml::set_input(b.inp.cross_mask);
    }
    // t5encoder: the relative positions of the batch's tokens (build_inp_pos_bucket_enc)
    if m.hp.arch == model::Arch.T5encoder {
        b.inp.pos_bucket = ggml::new_tensor_2d(gctx, ggml::TYPE_I32, n_tokens, n_tokens);
        ggml::set_input(b.inp.pos_bucket);
    }
    // llama4 builds it only with a layer that does not rope: without, the scale is 1
    var nope = m.hp.arch != model::Arch.Llama4;
    for il in m.hp.n_layer as i64 { if !nope && !has_rope(m.hp, il) { nope = true; } }
    if m.hp.f_attn_temp_scale != 0.0 && nope {
        b.inp.attn_scale = ggml::new_tensor_3d(gctx, ggml::TYPE_F32, 1, 1, n_tokens);
        ggml::set_input(b.inp.attn_scale);
    }

    let out = match m.hp.arch {
        Gemma3 => build_gemma3(b, m, c),
        Llama, LlamaEmbed => build_llama(b, m, c),
        Lfm2, Lfm2moe => build_lfm2(b, m, c),
        Ernie4_5Moe => build_ernie4_5_moe(b, m, c),
        Lfm3 => build_lfm3(b, m, c),
        Qwen2, Qwen3, Aion => build_qwen(b, m, c),
        Apertus => build_apertus(b, m, c),
        Ergo => build_ergo(b, m, c),
        Minicpm5Moe => build_minicpm5_moe(b, m, c),
        Raon1 => build_raon1(b, m, c),
        HyV4Flash => build_hy_v4_flash(b, m, c),
        Qwen35, Qwen35moe, Qwen3next, CloverMoe => build_qwen35(b, m, c),
        Gemma2 => build_gemma2(b, m, c),
        Phi2 => build_phi2(b, m, c),
        Phi3, Phimoe => build_phi3(b, m, c),
        Xverse, Orion, Baichuan, SeedOss, Paddleocr, Dbrx, Deepseek, Bailingmoe, Deci => build_llama(b, m, c),
        Grok => build_grok(b, m, c),
        Arctic => build_arctic(b, m, c),
        Cogvlm => build_cogvlm(b, m, c),
        Bienenelfe1 => build_bienenelfe1(b, m, c),
        Grovemoe => build_grovemoe(b, m, c),
        Maple => build_maple(b, m, c),
        Ricursive => build_ricursive(b, m, c),
        GraniteSwa => build_granite_swa(b, m, c),
        GptOss => build_gpt_oss(b, m, c),
        Flint, ExaoneMoe, HyV3 => build_flint(b, m, c),
        DomynEdge => build_domyn_edge(b, m, c),
        MaionCoder => build_maion_coder(b, m, c),
        Moshi => build_moshi(b, m, c),
        Pockettts => build_pockettts(b, m, c),
        Laguna => build_laguna(b, m, c),
        Mellum => build_mellum(b, m, c),
        Mimo2 => build_mimo2(b, m, c),
        Zaya1 => build_zaya1(b, m, c),
        Zonos3 => build_zonos3(b, m, c),
        Bailingmoe3 => build_bailingmoe3(b, m, c),
        KimiLinear => build_kimi_linear(b, m, c),
        KimiK3, KimiK31 => build_kimi_k3(b, m, c),
        Minimax01 => build_minimax_01(b, m, c),
        MuseGlimmer => build_muse_glimmer(b, m, c),
        MuseSpark => build_muse_spark(b, m, c),
        Beam => build_beam(b, m, c),
        Llama4 => build_llama4(b, m, c),
        Deepseek2, Deepseek2Ocr, Mistral4, Deepseek32, GlmDsa => build_deepseek2(b, m, c),
        MistralLarge4 => build_mistral_large4(b, m, c),
        Dots3note => build_dots3note(b, m, c),
        HyV4 => build_hy_v4(b, m, c),
        Xing4_0 => build_xing4_0(b, m, c),
        Inkling2 => build_inkling2(b, m, c),
        Metis16 => build_metis16(b, m, c),
        MinimaxM3 => build_minimax_m3(b, m, c),
        Glm5Next => build_glm5_next(b, m, c),
        Qwen4exp => build_qwen4exp(b, m, c),
        Deepseek4 => build_deepseek4(b, m, c),
        Deepseek41 => build_deepseek41(b, m, c),
        Plamo => build_plamo(b, m, c),
        CommandR => build_cohere2(b, m, c),
        Talkie => build_talkie(b, m, c),
        Codeshell, Jais2 => build_classic(b, m, c),
        Falcon => build_falcon(b, m, c),
        Stablelm => build_stablelm(b, m, c),
        Smollm3, Granite, GraniteMoe, Minicpm => build_smollm3_granite(b, m, c),
        Smallthinker => build_smallthinker(b, m, c),
        Gemma => build_gemma(b, m, c),
        Olmo, Refact => build_olmo_refact(b, m, c),
        Qwen => build_qwen(b, m, c),
        Mpt, Jais, Nemotron => build_classic(b, m, c),
        Maincoder => build_hunyuan_dense(b, m, c),
        Nanbeige => build_llama(b, m, c),
        Bitnet => build_bitnet(b, m, c),
        Chatglm => build_chatglm(b, m, c),
        Mamba, Mamba2 => build_mamba(b, m, c),
        FalconH1, GraniteHybrid, Jamba => build_hybrid(b, m, c),
        Plamo2 => build_plamo2(b, m, c),
        Rwkv6, Rwkv7 => build_rwkv(b, m, c),
        Arwkv7 => build_arwkv7(b, m, c),
        Minicpm3 => build_minicpm3(b, m, c),
        Plm => build_plm(b, m, c),
        Qwen2vl, Qwen3vl, Qwen3vlmoe, Qwen3tts, Dots1, Bailingmoe2 => build_qwen(b, m, c),
        NemotronH, NemotronHMoe => build_nemotron_h(b, m, c),
        Afmoe => build_afmoe(b, m, c),
        Gemma3n => build_gemma3n(b, m, c),
        Gemma4 => build_gemma4(b, m, c),
        T5 => build_t5_dec(b, m, c),
        T5encoder => {
            let out = build_t5_enc(b, m);
            b.t_embd = out;
            out
        },
        CohereAsrV2 => build_cohere_asr_v2(b, m, c),
        Kokoro => build_kokoro(b, m, c),
        TinyVoca => build_tiny_voca(b, m, c),
        Plamo3 => build_plamo3(b, m, c),
        Cohere2 => build_cohere2(b, m, c),
        Cohere2moe => build_cohere2moe(b, m, c),
        PanguEmbed => build_pangu_embed(b, m, c),
        Limite => build_limite(b, m, c),
        HrmText => build_hrm_text(b, m, c),
        Spark2_5 => build_spark2_5(b, m, c),
        K2Horizon => build_k2_horizon(b, m, c),
        Glm4 => build_glm4(b, m, c),
        Glm4moe => build_glm4moe(b, m, c),
        Qwen3moe, Qwen2moe => build_qwen(b, m, c),
        Dream, LladaMoe, Rnd1 => build_qwen(b, m, c),
        Llada => build_llama(b, m, c),
        Olmoe, MinimaxM2 => build_olmoe(b, m, c),
        Internlm2, Exaone, Ernie4_5, Mistral3 => build_llama(b, m, c),
        Arcee => build_arcee(b, m, c),
        Olmo2, Exaone4 => build_post_norm(b, m, c),
        HunyuanDense, HunyuanVl, HunyuanMoe => build_hunyuan_dense(b, m, c),
        Gpt2, Starcoder, Gptneox, Starcoder2, Bloom => build_classic(b, m, c),
        Bert, NomicBert, JinaBertV2, NomicBertMoe, JinaBertV3 => build_bert(b, m, c),
        ModernBert => build_modern_bert(b, m, c),
        GemmaEmbedding => build_gemma3(b, m, c),
        GemmaEmbedding2 => build_gemma_embedding2(b, m, c),
        NeoBert => build_neo_bert(b, m, c),
        Openelm => build_openelm(b, m, c),
        _ => { abort("decode: unknown architecture"); },
    };
    if c.embeddings {
        guard b.t_embd.p != 0 else { abort("embeddings: not ported for this architecture"); }
    }
    if pools(c) {
        // build_pooling: a row per sequence, the mean of its tokens' or one of
        // them; the head is left out of the graph (build_logits)
        if c.pooling == Pooling.Mean {
            b.inp.pool_mean = ggml::new_tensor_2d(b.ctx, ggml::TYPE_F32, sh.n_tokens, c.n_pool);
            ggml::set_input(b.inp.pool_mean);
            b.t_pooled = ggml::mul_mat(b.ctx, ggml::cont(b.ctx, ggml::transpose(b.ctx, b.t_embd)), b.inp.pool_mean);
        } else if c.pooling == Pooling.Rank {
            // a row per sequence of the ubatch, its last token's (a causal reranker), through
            // the classifier's head; qwen3's scores are a softmax
            var cur = ggml::NONE;
            if m.hp.cls_pool_mean {
                // modern-bert's: the mean first, then the head (pooling_type_cls mean)
                b.inp.pool_mean = ggml::new_tensor_2d(b.ctx, ggml::TYPE_F32, sh.n_tokens, sh.n_rank);
                ggml::set_input(b.inp.pool_mean);
                cur = ggml::mul_mat(b.ctx, ggml::cont(b.ctx, ggml::transpose(b.ctx, b.t_embd)), b.inp.pool_mean);
            } else {
                b.inp.pool_cls = ggml::new_tensor_1d(b.ctx, ggml::TYPE_I32, sh.n_rank);
                ggml::set_input(b.inp.pool_cls);
                cur = ggml::get_rows(b.ctx, b.t_embd, b.inp.pool_cls);
            }
            if m.cls.p != 0 {
                cur = mm(b, m.cls, cur);
                if m.cls_b.p != 0 { cur = ggml::add(b.ctx, cur, m.cls_b); }
                cur = match m.hp.cls_act { 1 => ggml::gelu_erf(b.ctx, cur), 2 => ggml::silu(b.ctx, cur), _ => ggml::tanh(b.ctx, cur) };
                if m.cls_norm.p != 0 { cur = build_norm_ln(b, m, cur, m.cls_norm, ggml::NONE, -1); }
            }
            if m.cls_out.p != 0 {
                cur = mm(b, m.cls_out, cur);
                if m.cls_out_b.p != 0 { cur = ggml::add(b.ctx, cur, m.cls_out_b); }
            }
            if m.hp.arch == model::Arch.Qwen3 || m.hp.arch == model::Arch.Qwen3vl { cur = ggml::soft_max(b.ctx, cur); }
            b.t_pooled = cur;
        } else {
            b.inp.pool_cls = ggml::new_tensor_1d(b.ctx, ggml::TYPE_I32, c.n_pool);
            ggml::set_input(b.inp.pool_cls);
            b.t_pooled = ggml::get_rows(b.ctx, b.t_embd, b.inp.pool_cls);
        }
        b.t_pooled = dense_out(b, m, b.t_pooled);
        ggml::set_output(b.t_pooled);
        ggml::build_forward_expand(b.gf, b.t_pooled);
    } else if c.embeddings && m.dense_2_out.p != 0 {
        // build_dense_out without pooling: the tokens' rows projected are the embeddings, no logits
        b.t_embd = dense_out(b, m, b.t_embd);
        ggml::set_output(b.t_embd);
        ggml::build_forward_expand(b.gf, b.t_embd);
    } else {
        ggml::set_output(out);
        if c.embeddings { ggml::set_output(b.t_embd); }
        ggml::build_forward_expand(b.gf, out);
    }
    if split_only {
        // each node's backend assigned, nothing allocated (graph_reserve's split_only)
        ggml::sched_split_graph(c.sched, b.gf);
        kept = Kept { b: b, out: out, shape: sh, live: false };
        return 0;
    }
    if measure {
        if c.sched.p != 0 {
            llama::sched_reserve_size(c.sched, b.gf, measured_sizes);
            kept = Kept { b: b, out: out, shape: sh, live: false };
            return measured_sizes[0] + measured_sizes[1];
        }
        let size = llama::gallocr_measure(c.galloc, b.gf);
        kept = Kept { b: b, out: out, shape: sh, live: false };
        return size;
    }
    if reserve {
        // the buffers allocated for this graph, its tensors not (graph_reserve)
        let ok = if c.sched.p != 0 { ggml::sched_reserve(c.sched, b.gf) } else { ggml::gallocr_reserve(c.galloc, b.gf) };
        guard ok else { abort("failed to allocate compute buffers"); }
        kept = Kept { b: b, out: out, shape: sh, live: false };
        return 0;
    }
    guard alloc_graph(c, b.gf) else { abort("decode: failed to allocate the graph"); }
    kept = Kept { b: b, out: out, shape: sh, live: !tracing };   // a traced graph's sums are of its one run
    return 0;
}

// build_dense_out: the sentence-transformers' dense projections, after the pooling
fn dense_out(b: Build&, m: model::Model&, cur_in: ggml::Tensor) -> ggml::Tensor {
    var cur = cur_in;
    if m.dense_2_out.p != 0 { cur = mm(b, m.dense_2_out, cur); }
    if m.dense_3_out.p != 0 { cur = mm(b, m.dense_3_out, cur); }
    return cur;
}

// A mask's values into its tensor, F16 or F32.
fn set_mask(t: ggml::Tensor, vals: const f32[:]) {
    if ggml::tensor_type(t) == ggml::TYPE_F16 { ggml::backend_set_f16(t, vals); } else { ggml::backend_set_f32(t, vals); }
}

// One ubatch: its tokens placed in free cells, then run.
// planes: an image's M-RoPE positions, 4 per token, section after section
// (t, its row, its column, 0); without, a token at p is at [p, p, p, 0].
fn decode_ubatch(c: Context&, m: model::Model&, tokens: const i32[:], pos: const i64[:], seqs: const u64[:],
                 outputs: const i32[:], logits: f32[>..]&, embd: const f32[:] = [], causal_in: bool = true,
                 planes: const i64[:] = [], mixed: const bool[:] = []) {
    // cparams.causal_attn: the model's, unless the context's attention type says otherwise
    let causal = causal_in && (if c.attention_type < 0 { m.hp.causal_attn } else { c.attention_type == 0 });
    if model::no_memory(m) {
        guard (embd.len == 0 || m.hp.arch == model::Arch.TinyVoca) && mixed.len == 0 else { abort("decode: embeddings into a model without memory: not ported yet"); }
        decode_ubatch_no_cache(c, m, tokens, pos, seqs, outputs, logits, causal && m.hp.arch == model::Arch.TinyVoca, embd);
        return;
    }
    let n_tokens = pos.len;
    let n_outputs = outputs.len;
    apply_shift(c, m);
    // each token's column and row (llama_ubatch's planes 2 and 1) under M-RoPE
    let is_2d = n_pos_per_embd(m) > 1;
    var qx: i64[>..] = [];
    var qy: i64[>..] = [];
    if is_2d {
        if planes.len > 0 {
            qx.append(planes[2 * n_tokens..3 * n_tokens]);
            qy.append(planes[n_tokens..2 * n_tokens]);
        } else {
            qx.append(pos);
            qy.append(pos);
        }
    }

    // with streams: a slice of n_tps tokens for each of the ubatch's, from s0 on
    var n_ub_streams = 1;
    var s0 = 0;
    if n_stream > 1 {
        var all: u64 = 0;
        for bits in seqs { all |= bits; }
        n_ub_streams = popcount(all);
        s0 = ctz(all);
    }
    let n_tps = n_tokens / n_ub_streams;
    // the cells, in each cache of each stream (find_slot, apply_ubatch); their rows in the tensors
    var idxs: i64[>..] = [];
    var idxs_swa: i64[>..] = [];
    var cells: i64[>..] = [];
    // a recurrent model without attention has no cells but its states'
    for sl in if kv_on { n_ub_streams } else { 0 } {
        let a = sl * n_tps;
        let st = stream_of(ctz(seqs[a]));
        for kind in 2 {
            guard kind == 0 || c.n_swa_cells > 0 else { continue; }
            let k = if kind == 0 { base_cache(st) } else { swa_cache(st) };
            find_slot(k, n_tps, cells);
            apply_slot(k, cells, pos[a..a + n_tps], seqs[a..a + n_tps]);
            // each cell's token (ext.tok), the PLE token standing in for an embedding
            // (LLAMA_TOKEN_NULL without PLE)
            for idx, i in cells {
                cell_tok[caches[k].lo + idx] = if tokens.len > 0 && !(mixed.len > 0 && mixed[a + i]) { tokens[a + i] } else if m.hp.ple_n_heads > 0 { ple_embd_token(m) } else { -1 };
                cell_x[caches[k].lo + idx] = if is_2d { qx[a + i] } else { 0 };
                cell_y[caches[k].lo + idx] = if is_2d { qy[a + i] } else { 0 };
            }
            for i in cells {
                if kind == 0 { idxs.push(caches[k].row0 + i); } else { idxs_swa.push(caches[k].row0 + i); }
            }
        }
    }
    // llama-embed, t5encoder: their create_memory makes a KV cache, the cells taken as any
    // model's, that their graph does not read (llm_graph_input_attn_no_cache)
    if model::cache_unread(m) {
        guard embd.len == 0 && !is_2d else { abort("decode: embeddings or M-RoPE input into this model: not ported yet"); }
        decode_ubatch_no_cache(c, m, tokens, pos, seqs, outputs, logits, causal);
        return;
    }
    let kp_n_pool, kp_n_new = kp_prepare(c, m, pos, seqs, idxs);
    ds_plans(c, m, pos, seqs, n_tps);
    if (m.hp.arch == model::Arch.Deepseek4 || m.hp.arch == model::Arch.Deepseek41) && c.unified && c.n_seq_max > 1 {
        abort("deepseek4 with several sequences in one cache: not ported yet");
    }
    // llama.cpp's get_n_kv: the cells in use, padded to 256, of the fullest stream
    var n_kv = 0;
    var n_kv_swa = 0;
    for sl in n_ub_streams {
        let st = stream_of(s0 + sl);
        n_kv = max(n_kv, min(c.n_ctx_seq, max(256, pad_to(used_max_p1(base_cache(st)), 256))));
        let ks = swa_cache(st);
        n_kv_swa = max(n_kv_swa, min(caches[ks].size, max(256, pad_to(used_max_p1(ks), 256))));
    }

    var tracing = false;
    {
        var flag: u8[>..] = [];
        tracing = env("LLAMA_GOOSE_TRACE", flag) && flag == "1";
    }
    let has_swa = m.hp.swa_type != model::Swa.None;
    // unified: each slice of tokens attends to the rows of its sequences' cells
    let use_rows = kv_on && c.unified && c.fused_kv_rows && reads_rows(m);
    let n_slices = if use_rows { n_slices_of(seqs) } else { n_ub_streams };
    var rows: i32[>..] = [];
    var rows_swa: i32[>..] = [];
    // the recurrent memory's cells for the ubatch's sequence sets, n_seq_tokens tokens each (find_slot)
    var rs_z = -1;
    var rs_n = 1;
    var rs_head = 0;
    var n_seqs = 1;
    var rs_in_place = false;
    if rec_on {
        var set_bits: u64[..64] = [];
        var set_first: i64[..64] = [];
        var last_pos: i64[..64] = [];
        var i = 0;
        while i < n_tokens {
            set_bits.push(seqs[i]);
            set_first.push(ctz(seqs[i]));
            var e = i;
            // embeddings: one set, the first token's (split_seq)
            while e < n_tokens && (seqs[e] == seqs[i] || c.embeddings) { e++; }
            last_pos.push(pos[e - 1]);
            i = e;
        }
        n_seqs = set_bits.len;
        if !rec::find_slot(set_bits, set_first, last_pos, n_tokens / n_seqs, n_pos_per_embd(m)) { abort("decode: failed to find a memory slot"); }
        rs_z = rec::rs_z;
        rs_n = rec::n;
        rs_head = rec::head;
        rs_in_place = rec::in_place(n_seqs);
    }
    // a mixed ubatch: its token rows
    var n_mix = -1;
    if mixed.len > 0 {
        n_mix = 0;
        for is_embd in mixed { if !is_embd { n_mix++; } }
    }
    var sh = Shape {
        n_tokens: n_tokens,
        n_outputs: n_outputs,
        n_kv: n_kv,
        n_kv_swa: n_kv_swa,
        n_slices: n_slices,
        n_rows: 0,
        n_rows_swa: 0,
        n_enc: c.n_enc,
        n_stream: n_ub_streams,
        s0: s0,
        n_slice_outputs: 0,
        embd: embd.len > 0 && mixed.len == 0,
        n_mix: n_mix,
        pooled: pools(c),
        n_rank: if pools(c) && c.pooling == Pooling.Rank { popcount(seqs_all(seqs)) } else { 0 },
        rs_z: rs_z,
        rs_n: rs_n,
        rs_head: rs_head,
        n_seqs: n_seqs,
        rs_in_place: rs_in_place,
        msa_n_ps: msa_positions(c, m),
        kp_n_pool: kp_n_pool,
        kp_n_new: kp_n_new,
        kp_n_group: kp_sel_group(c, m, n_tokens, popcount(seqs_all(seqs))),
        ds_csa_np: ds_csa.len[5], ds_csa_nw: ds_csa.len[2], ds_csa_nkv: ds_csa.n_kv,
        ds_hca_np: ds_hca.len[5], ds_hca_nw: ds_hca.len[2], ds_hca_nkv: ds_hca.n_kv,
        ds_lid_np: ds_lid.len[5], ds_lid_nw: ds_lid.len[2], ds_lid_nkv: ds_lid.n_kv,
    };
    if prune_shared(m.hp) {
        let n_slice_tokens = n_tokens / n_slices;
        for sl in n_slices {
            var k = 0;
            for o in outputs { if o >= sl * n_slice_tokens && o < (sl + 1) * n_slice_tokens { k++; } }
            sh.n_slice_outputs = max(sh.n_slice_outputs, k);
        }
    }
    if use_rows {
        sh.n_rows = kv_rows(base_cache(0), pos, seqs, n_slices, rows);
        if has_swa { sh.n_rows_swa = kv_rows(swa_cache(0), pos, seqs, n_slices, rows_swa); }
    }
    kept_slice_outputs = sh.n_slice_outputs;
    if !kept.live || kept.shape != sh { build_graph(c, m, sh, tracing); }
    var b = kept.b;
    let out = kept.out;

    var pos32: i32[>..] = [];
    // M-RoPE: a token's position p is [p, p, p, 0], section after section
    if planes.len > 0 {
        for p in planes { pos32.push(p as i32); }
    } else {
        for j in n_pos_per_embd(m) {
            for t in n_tokens { pos32.push(if j < 3 { pos[t] as i32 } else { 0 }); }
        }
    }
    if sh.n_mix >= 0 {
        // llm_graph_input_embd::set_input of a mixed ubatch: the token rows' ids and places, every row given
        var ids: i32[>..] = [];
        var places: i64[>..] = [];
        for is_embd, i in mixed {
            if !is_embd {
                ids.push(tokens[i]);
                places.push(i);
            }
        }
        if ggml::allocated(b.inp.tokens) { ggml::backend_set_i32(b.inp.tokens, tokens); }
        ggml::backend_set_i32(b.inp.mixed_tokens, ids);
        ggml::backend_set_i64(b.inp.mixed_slots, places);
        ggml::backend_set_f32(b.inp.mixed_embd, embd);
    } else if sh.embd {
        ggml::backend_set_f32(b.inp.embd, embd);
        if b.inp.ple_token0.p != 0 {
            let padding: i32[..1] = [0];
            if m.lazy_ple { llama::prefetch_rows(m.per_layer_tok_embd, padding[..]); }
            ggml::backend_set_i32(b.inp.ple_token0, padding[..]);
        }
    } else {
        // the rows of a lazy per-layer embedding these tokens read, read ahead
        if m.lazy_ple { llama::prefetch_rows(m.per_layer_tok_embd, tokens); }
        ggml::backend_set_i32(b.inp.tokens, tokens);
    }
    if b.inp.scale_rows.p != 0 {
        // the token rows scaled, the embeddings given not
        var scales: f32[>..] = [];
        scales.resize(n_tokens, if sh.embd { 1.0 } else { b.tok_scale });
        for is_embd, i in mixed { if is_embd { scales[i] = 1.0; } }
        ggml::backend_set_f32(b.inp.scale_rows, scales);
    }
    if ggml::allocated(b.inp.pos) { ggml::backend_set_i32(b.inp.pos, pos32); }   // bloom reads no positions
    if ggml::allocated(b.inp.out_ids) { ggml::backend_set_i32(b.inp.out_ids, outputs); }   // gemma4 prunes without it
    if sh.pooled { set_pooling(c, b, pos, seqs, sh.n_rank, true, m.hp.cls_pool_mean); }
    if ggml::allocated(b.inp.kv_idxs) { ggml::backend_set_i64(b.inp.kv_idxs, idxs); }   // no attention: no cache cells
    if b.inp.kv_idxs_swa.p != 0 && ggml::allocated(b.inp.kv_idxs_swa) { ggml::backend_set_i64(b.inp.kv_idxs_swa, idxs_swa); }
    if b.inp.v_idxs.p != 0 && ggml::allocated(b.inp.v_idxs) {
        if c.v_trans {
            var vi: i64[>..] = [];
            v_trans_idxs(idxs, c.n_ctx_seq, n_embd_v_gqa_max(m.hp), vi);
            ggml::backend_set_i64(b.inp.v_idxs, vi);
        } else {
            ggml::backend_set_i64(b.inp.v_idxs, idxs);
        }
    }
    if b.inp.v_idxs_swa.p != 0 && ggml::allocated(b.inp.v_idxs_swa) {
        if c.v_trans {
            var vi: i64[>..] = [];
            v_trans_idxs(idxs_swa, c.n_swa_cells, n_embd_v_gqa_max(m.hp), vi);
            ggml::backend_set_i64(b.inp.v_idxs_swa, vi);
        } else {
            ggml::backend_set_i64(b.inp.v_idxs_swa, idxs_swa);
        }
    }
    if any_recurrent(m) {
        // s_copy(i): the cell each state is read from
        var sc: i32[>..] = [];
        for i in b.rs_n { sc.push(rec::s_copy(i) as! i32); }
        ggml::backend_set_i32(b.inp.s_copy, sc);
    }
    if b.inp.pos_bucket.p != 0 {
        // a cell's position, or -1 where it is empty, seen from each token
        var buckets: i32[>..] = [];
        for t in n_tokens {
            for j in b.n_kv {
                buckets.push(relative_position_bucket(cell_pos[j], pos[t], m.hp.n_rel_attn_bkts, false));
            }
        }
        ggml::backend_set_i32(b.inp.pos_bucket, buckets);
    }
    if b.inp.cross_embd.p != 0 {
        ggml::backend_set_f32(b.inp.cross_embd, c.embd_enc);
        // llm_graph_input_attn_cross: a token sees the encoder's tokens of its sequences
        var cmask: f32[>..] = [];
        for t in n_tokens {
            let f: f32 = if (seqs[t] & c.enc_seqs) != 0 { 0.0 } else { NEG_INF };
            for j in c.n_enc { cmask.push(f); }
        }
        set_mask(b.inp.cross_mask, cmask);
    }
    if b.inp.attn_scale.p != 0 {
        // llm_graph_input_attn_temp: log(floor((pos + offset) / floor_scale) + 1) * scale + 1,
        // or (beam) (1 + (pos + offset) / length) ^ scale
        var scales: f32[>..] = [];
        for t in n_tokens {
            if m.hp.attn_temp_pow {
                let p: f64 = pos[t];
                let len: f64 = m.hp.n_attn_temp_floor_scale;
                let off: f64 = m.hp.f_attn_temp_offset;
                let sc: f64 = m.hp.f_attn_temp_scale;
                scales.push(exp(sc * log1p((p + off) / len)) as f32);
            } else {
                let p: f32 = pos[t];
                let fl: f32 = floor((p + m.hp.f_attn_temp_offset) / m.hp.n_attn_temp_floor_scale);
                scales.push((log(fl as f64 + 1.0) * m.hp.f_attn_temp_scale + 1.0) as f32);
            }
        }
        ggml::backend_set_f32(b.inp.attn_scale, scales);
    }
    if b.inp.la_slopes.p != 0 { set_la_inputs(b, m, pos, seqs); }
    var mask: f32[>..] = [];
    let alibi = m.hp.f_max_alibi_bias > 0.0;
    let pruned = b.inp.prune_ids.p != 0;
    var take: i32[>..] = [];
    var keep: i32[>..] = [];
    if pruned {
        prune_rows(outputs, n_slices, n_tokens / n_slices, sh.n_slice_outputs, take, keep);
        if take.len > 0 { ggml::backend_set_i32(b.inp.prune_ids, take); }
        if keep.len > 0 { ggml::backend_set_i32(b.inp.prune_keep, keep); }
    }
    var cut: f32[>..] = [];
    // a model without attention layers (mamba, rwkv) has no rows in its graph, one with
    // sliding-window layers only (a tiny lfm2) those of the window's cache alone
    if use_rows && (ggml::allocated(b.inp.rows) || (has_swa && ggml::allocated(b.inp.rows_swa))) {
        if ggml::allocated(b.inp.rows) {
            ggml::backend_set_i32(b.inp.rows, rows);
            mask.clear();
            fill_mask(mask, base_cache(0), ggml::ne(b.inp.rows, 0), pos, seqs, rows, n_slices, alibi, causal, qx, qy);
            if ggml::allocated(b.inp.mask) { set_mask(b.inp.mask, mask); }
            if pruned && take.len > 0 && ggml::allocated(b.inp.out_mask) {
                take_mask_rows(mask, ggml::ne(b.inp.rows, 0), take, cut);
                set_mask(b.inp.out_mask, cut);
            }
        }
        if has_swa && ggml::allocated(b.inp.rows_swa) {
            ggml::backend_set_i32(b.inp.rows_swa, rows_swa);
            mask.clear();
            fill_mask(mask, swa_cache(0), ggml::ne(b.inp.rows_swa, 0), pos, seqs, rows_swa, n_slices, false, causal, qx, qy);
            set_mask(b.inp.mask_swa, mask);
            if pruned && take.len > 0 && ggml::allocated(b.inp.out_mask_swa) {
                take_mask_rows(mask, ggml::ne(b.inp.rows_swa, 0), take, cut);
                set_mask(b.inp.out_mask_swa, cut);
            }
        }
    } else {
        mask.clear();
        for sl in n_ub_streams {
            let a = sl * n_tps;
            fill_mask(mask, base_cache(s0 + sl), b.n_kv, pos[a..a + n_tps], seqs[a..a + n_tps], [], 1, alibi, causal,
                      if is_2d { qx[a..a + n_tps] } else { qx[..] }, if is_2d { qy[a..a + n_tps] } else { qy[..] });
        }
        if ggml::allocated(b.inp.mask) { set_mask(b.inp.mask, mask); }
        if b.inp.mask_lid.p != 0 && ggml::allocated(b.inp.mask_lid) { set_mask(b.inp.mask_lid, mask); }
        if pruned && take.len > 0 && ggml::allocated(b.inp.out_mask) {
            take_mask_rows(mask, b.n_kv, take, cut);
            set_mask(b.inp.out_mask, cut);
        }
        if b.inp.msa_pos_mask.p != 0 { set_msa_inputs(b, m, pos, seqs, n_ub_streams, n_tps); }
        if b.inp.kp_pool_cells.p != 0 { set_kpool_inputs(b, c, m, pos, seqs); }
        if b.inp.hf_pool_idxs.p != 0 { set_hf_pool_inputs(b, m, pos, seqs, idxs); }
        if m.hp.arch == model::Arch.HyV4Flash && b.inp.engram_ids.len > 0 { set_hf_engram_inputs(b, m, tokens, pos, seqs); }
        if b.inp.ple_rows.p != 0 { set_ple_inputs(b, m, tokens, pos, seqs); }
        if m.hp.arch == model::Arch.Deepseek4 || m.hp.arch == model::Arch.Deepseek41 {
            ds_set_inputs(b, ds_csa, 0);
            ds_set_inputs(b, ds_hca, 1);
            if m.hp.arch == model::Arch.Deepseek4 { ds_set_inputs(b, ds_lid, 2); }
            else { set_engram_inputs(b, m, tokens, pos, seqs); }
        }
        if b.inp.rel_pos.p != 0 {
            set_rel_pos(b.inp.rel_pos, b.n_kv, m.hp.n_relative_extent, pos, n_ub_streams, n_tps, s0, false);
            set_rel_pos(b.inp.rel_pos_swa, b.n_kv_swa, m.hp.n_swa, pos, n_ub_streams, n_tps, s0, true);
        }
        if has_swa {
            mask.clear();
            for sl in n_ub_streams {
                let a = sl * n_tps;
                fill_mask(mask, swa_cache(s0 + sl), b.n_kv_swa, pos[a..a + n_tps], seqs[a..a + n_tps], [], 1, false, causal,
                          if is_2d { qx[a..a + n_tps] } else { qx[..] }, if is_2d { qy[a..a + n_tps] } else { qy[..] });
            }
            set_mask(b.inp.mask_swa, mask);
            if pruned && take.len > 0 && ggml::allocated(b.inp.out_mask_swa) {
                take_mask_rows(mask, b.n_kv_swa, take, cut);
                set_mask(b.inp.out_mask_swa, cut);
            }
        }
    }

    // with the GPU, as llama_context::decode: the graph run and its outputs
    // read into the pinned buffer without waiting, then one wait for both
    if c.sched.p != 0 && m.host_buft.p != 0 && !b.tracing {
        use_threads(c, m, n_tokens > 1);
        guard ggml::sched_graph_compute_async(c.sched, b.gf) == 0 else { abort("decode: graph compute failed"); }
        if sh.pooled {
            ggml::sched_synchronize(c.sched);
            logits.clear();
            read_pooled(b, seqs, if c.pooling == Pooling.Rank { m.hp.n_cls_out } else { 0 });
            return;
        }
        let n_logits = n_logits_read(c, out, n_outputs);
        let n_embd = if c.embeddings { ggml::nelements(b.t_embd) } else { 0 };
        let host = out_reserve(m, n_logits + n_embd);
        ggml::backend_tensor_get_async(ggml::sched_get_tensor_backend(c.sched, out), out, host, 0, n_logits * 4);
        if c.embeddings {
            ggml::backend_tensor_get_async(ggml::sched_get_tensor_backend(c.sched, b.t_embd), b.t_embd, host + (n_logits * 4) as u64, 0, n_embd * 4);
        }
        ggml::sched_synchronize(c.sched);
        // overwritten whole: resized (and zeroed) only when the size changes
        if logits.len != n_logits { logits.clear(); logits.resize(n_logits, 0.0); }
        ggml::read_f32_at(out_host, logits, 0);
        if c.embeddings {
            if embd_out.len != n_embd { embd_out.clear(); embd_out.resize(n_embd, 0.0); }
            ggml::read_f32_at(out_host, embd_out, n_logits);
        }
        return;
    }
    guard compute_graph(c, m, b.gf, n_tokens > 1) else { abort("decode: graph compute failed"); }

    print_traced(b);
    logits.clear();
    if sh.pooled {
        read_pooled(b, seqs, if c.pooling == Pooling.Rank { m.hp.n_cls_out } else { 0 });
        return;
    }
    logits.resize(n_logits_read(c, out, n_outputs), 0.0);
    ggml::backend_get_f32(out, logits, 0);
    if c.embeddings {
        embd_out.clear();
        embd_out.resize(ggml::nelements(b.t_embd), 0.0);
        ggml::backend_get_f32(b.t_embd, embd_out, 0);
    }
}

// llama_decode of a model without memory (the diffusion models, for which
// llama.cpp's create_memory makes none): the tokens at positions 0.. in one
// ubatch, each seeing every other one, and the logits of each.
fn decode_no_cache(c: Context&, m: model::Model&, tokens: const i32[:], logits: f32[>..]&) {
    var pos: i64[>..] = [];
    var seqs: u64[>..] = [];
    var outputs: i32[>..] = [];
    for t in tokens.len {
        pos.push(t);
        seqs.push(1);
        outputs.push(t as! i32);
    }
    decode_ubatch_no_cache(c, m, tokens, pos, seqs, outputs, logits);
}

// A ubatch of a model without memory (llm_graph_input_attn_no_cache): each
// token sees those of its sequence in the ubatch, and nothing else; the
// future too, unless the attention is causal (cparams.causal_attn: llama-embed's
// may be; the models without memory have none).
fn decode_ubatch_no_cache(c: Context&, m: model::Model&, tokens: const i32[:], pos: const i64[:], seqs: const u64[:],
                          outputs: const i32[:], logits: f32[>..]&, causal: bool = false, embd: const f32[:] = []) {
    let n_tokens = pos.len;
    let sym = m.hp.swa_type == model::Swa.Symmetric;
    guard m.hp.swa_type == model::Swa.None || sym else { abort("decode: a sliding window without memory is not ported yet"); }
    let n_kv = pad_to(n_tokens, 256);
    let sh = Shape { n_tokens: n_tokens, n_outputs: outputs.len, n_kv: n_kv, n_kv_swa: n_kv, n_slices: 1, n_rows: 0,
                     n_rows_swa: 0, n_enc: 0, n_stream: 1, s0: 0, n_slice_outputs: 0, embd: embd.len > 0, pooled: pools(c),
                     n_rank: if pools(c) && c.pooling == Pooling.Rank { popcount(seqs_all(seqs)) } else { 0 }, no_cache: true };
    if !kept.live || kept.shape != sh { build_graph(c, m, sh, false); }
    let b = kept.b;
    let out = kept.out;
    var pos32: i32[>..] = [];
    for p in pos { pos32.push(p as! i32); }
    if sh.embd { ggml::backend_set_f32(b.inp.embd, embd); } else { ggml::backend_set_i32(b.inp.tokens, tokens); }
    // tiny-voca: each tap's row, the token of the same sequence at pos + k - half, or the
    // zero row n_tokens past the edges (llm_graph_input_tiny_voca_conv)
    if b.inp.conv_idx.p != 0 {
        let d_conv = ggml::ne(b.inp.conv_idx, 0) / n_tokens;
        let half = (d_conv - 1) / 2;
        var rows: i32[>..] = [];
        for i in n_tokens {
            for k in d_conv {
                var row = n_tokens;
                for j in n_tokens {
                    if ctz(seqs[j]) == ctz(seqs[i]) && pos[j] == pos[i] + k - half { row = j; }
                }
                rows.push(row as! i32);
            }
        }
        ggml::backend_set_i32(b.inp.conv_idx, rows);
    }
    // the token rows scaled (gemma's by the square root of n_embd)
    if b.inp.scale_rows.p != 0 {
        var scales: f32[>..] = [];
        scales.resize(n_tokens, b.tok_scale);
        ggml::backend_set_f32(b.inp.scale_rows, scales);
    }
    if ggml::allocated(b.inp.pos) { ggml::backend_set_i32(b.inp.pos, pos32); }
    if ggml::allocated(b.inp.out_ids) { ggml::backend_set_i32(b.inp.out_ids, outputs); }
    // a token sees the batch's tokens of its first sequence (seq_id[i][0]), none of the padding;
    // with ALiBi, each at minus its distance
    let alibi = m.hp.f_max_alibi_bias > 0.0;
    var mask: f32[>..] = [];
    for i1 in n_tokens {
        let s1 = ctz(seqs[i1]);
        for i0 in n_kv {
            let seen = i0 < n_tokens && ctz(seqs[i0]) == s1 && (!causal || pos[i0] <= pos[i1]);
            mask.push(if !seen { NEG_INF } else if alibi { -abs(pos[i0] - pos[i1]) as f32 } else { 0.0 });
        }
    }
    set_mask(b.inp.mask, mask);
    // t5encoder: token j's bucket of token i, by their positions (llm_graph_input_pos_bucket)
    if b.inp.pos_bucket.p != 0 {
        var buckets: i32[>..] = [];
        for j in n_tokens { for i in n_tokens { buckets.push(relative_position_bucket(pos[i], pos[j], m.hp.n_rel_attn_bkts, true)); } }
        ggml::backend_set_i32(b.inp.pos_bucket, buckets);
    }
    if sym {
        // the window's layers: a token sees those within n_swa/2 of it (LLAMA_SWA_TYPE_SYMMETRIC)
        let half = (m.hp.n_swa / 2) as i64;
        for i1 in n_tokens {
            for i0 in n_tokens {
                let d = pos[i1] - pos[i0];
                if d < -half || d > half { mask[i1 * n_kv + i0] = NEG_INF; }
            }
        }
        set_mask(b.inp.mask_swa, mask);
    }
    if sh.pooled { set_pooling(c, b, pos, seqs, sh.n_rank, false, m.hp.cls_pool_mean); }
    guard compute_graph(c, m, b.gf, tokens.len > 1) else { abort("decode: graph compute failed"); }
    logits.clear();
    if sh.pooled {
        read_pooled(b, seqs, if c.pooling == Pooling.Rank { m.hp.n_cls_out } else { 0 });
        return;
    }
    // (no logits when dense projections give the embeddings)
    if ggml::allocated(out) {
        logits.resize(n_logits_read(c, out, outputs.len), 0.0);
        ggml::backend_get_f32(out, logits, 0);
    }
    if c.embeddings {
        embd_out.clear();
        embd_out.resize(ggml::nelements(b.t_embd), 0.0);
        ggml::backend_get_f32(b.t_embd, embd_out, 0);
    }
}

// The pooling's inputs (llm_graph_input_mean, llm_graph_input_cls) for a
// ubatch: a sequence's row is its place among the ubatch's sequences, in
// order (seq_idx). Mean weighs each of its tokens by one over their number;
// cls takes its first position's row, last its last's.
fn set_pooling(c: Context&, b: Build&, pos: const i64[:], seqs: const u64[:], n_rank: i64, causal: bool = true,
               rank_mean: bool = false) {
    let n_tokens = seqs.len;
    var all: u64 = 0;
    for bits in seqs { all |= bits; }
    fn seq_idx(s: i64) -> i64 { popcount(all & ((1 << s as! u64) - 1)) }
    // (rank pooling over the mean: a column for each of the ubatch's sequences)
    if c.pooling == Pooling.Mean || (c.pooling == Pooling.Rank && rank_mean) {
        let n_cols = if c.pooling == Pooling.Rank { n_rank } else { c.n_pool };
        var sums: i64[>..] = [];
        sums.resize(n_cols, 0);
        for bits in seqs { for s in 64 { if (bits >> s as! u64) & 1 != 0 { sums[seq_idx(s)]++; } } }
        var data: f32[>..] = [];
        data.resize(n_tokens * n_cols, 0.0);
        for bits, i in seqs {
            for s in 64 {
                guard (bits >> s as! u64) & 1 != 0 else { continue; }
                let k = seq_idx(s);
                data[k * n_tokens + i] = 1.0 / sums[k];
            }
        }
        ggml::backend_set_f32(b.inp.pool_mean, data);
        return;
    }
    // rank pooling reads, into a row for each of the ubatch's sequences, a causal reranker's
    // last token too, an encoder's first (cparams.causal_attn, false in encode)
    let last = c.pooling == Pooling.Last || (c.pooling == Pooling.Rank && causal);
    let n_rows = if c.pooling == Pooling.Rank { n_rank } else { c.n_pool };
    var target_pos: i64[>..] = [];
    var target_row: i64[>..] = [];
    target_pos.resize(n_rows, -1);
    target_row.resize(n_rows, -1);
    for bits, i in seqs {
        for s in 64 {
            guard (bits >> s as! u64) & 1 != 0 else { continue; }
            let k = seq_idx(s);
            if target_pos[k] == -1 || (last && pos[i] >= target_pos[k]) || (!last && pos[i] < target_pos[k]) {
                target_pos[k] = pos[i];
                target_row[k] = i;
            }
        }
    }
    var data: i32[>..] = [];
    data.resize(n_rows, 0);
    for r, k in target_row { if r >= 0 { data[k] = r as i32; } }
    ggml::backend_set_i32(b.inp.pool_cls, data);
}

// Each sequence's row of the pooled output, in embd_seq.
// Rank pooling's: n_cls_out floats each, from n_cls_out times its place on (the flat
// tensor, as llama_context::encode reads it, a row of its own only with a classifier's head).
fn read_pooled(b: Build&, seqs: const u64[:], n_rank_cols: i64 = 0) {
    let n = if n_rank_cols > 0 { n_rank_cols } else { ggml::ne(b.t_pooled, 0) };
    var rows: f32[>..] = [];
    rows.resize(ggml::nelements(b.t_pooled), 0.0);
    ggml::backend_get_f32(b.t_pooled, rows, 0);
    var all: u64 = 0;
    for bits in seqs { all |= bits; }
    if embd_seq_n != n { embd_seq.clear(); embd_seq_n = n; }
    if embd_seq.len < 64 * n { embd_seq.resize(64 * n, 0.0); }
    var k = 0;
    for s in 64 {
        guard (all >> s as! u64) & 1 != 0 else { continue; }
        for j in n { embd_seq[s * n + j] = rows[k * n + j]; }
        embd_seq_has |= 1 << s as! u64;
        k++;
    }
}

// The logits llama_context::decode reads: the first n_outputs rows, also of
// a graph that computes every token's (cogvlm's has no output rows).
fn n_logits_read(c: Context&, out: ggml::Tensor, n_outputs: i64) -> i64 {
    let all = ggml::nelements(out);
    guard !c.embeddings && n_outputs > 0 && ggml::ne(out, 2) == 1 && ggml::ne(out, 3) == 1 else { return all; }
    return min(all, n_outputs * ggml::ne(out, 0));
}

// llama.cpp's buf_output (output_reserve): a buffer of the GPU's host
// memory, pinned, "for faster transfer to system memory", that a decode's
// outputs are read into; grown as they need. Its address.
var out_ctx = ggml::Ctx { p: 0 };
var out_host = ggml::Tensor { p: 0 };
var out_buf = ggml::Buffer { p: 0 };

fn out_reserve(m: model::Model&, n: i64) -> u64 {
    if out_host.p == 0 || ggml::ne(out_host, 0) < n {
        if out_buf.p != 0 { ggml::backend_buffer_free(out_buf); }
        if out_ctx.p != 0 { ggml::free(out_ctx); }
        out_ctx = ggml::init(ggml::tensor_overhead(), true);
        out_host = ggml::new_tensor_1d(out_ctx, ggml::TYPE_F32, n);
        out_buf = ggml::backend_alloc_ctx_tensors_from_buft(out_ctx, m.host_buft);
    }
    return llama::tensor_data(out_host);
}

// The context's state (llama_state_*): the memory of a sequence or of all
// of them, as llama_context's state_write_data and the memories'
// state_write lay it out, byte for byte: the attention caches
// (llama_kv_cache, the base one then the sliding-window layers' with a
// window), then the recurrent state. Not the logits: llama.cpp keeps none.
let SESSION_MAGIC = 0x6767736e;      // 'ggsn'
let SESSION_VERSION = 11;
let STATE_SEQ_MAGIC = 0x67677371;    // 'ggsq'
let STATE_SEQ_VERSION = 4;

// Whether the model's memory is one these write: not the indexer, compressed
// or k-pool caches (llama_kv_cache_dsa, _dsv4, _msa, llama_memory_hybrid_idx).
fn state_supported(m: model::Model&) -> bool {
    let a = m.hp.arch;
    return m.hp.indexer_top_k == 0 && m.hp.indexer_head_size == 0 && a != model::Arch.Deepseek4 &&
           a != model::Arch.Deepseek41 && a != model::Arch.MinimaxM3;
}

// The cells of a cache keep their 2D position and token (has_cell_ext).
fn has_cell_ext(m: model::Model&) -> bool { n_pos_per_embd(m) > 1 || m.hp.ple_n_heads > 0 }

fn put_le(out: u8[>..]&, v: i64, n: i64) {
    for i in n { out.push(((v >> (8 * i)) & 0xff) as u8); }
}

// n bytes of tensor t from byte off (write_tensor).
fn put_tensor(out: u8[>..]&, t: ggml::Tensor, off: i64, n: i64) {
    let at = out.len;
    out.resize(at + n, 0);
    ggml::backend_get_bytes(t, out[at..at + n], off);
}

fn get_le(data: const u8[:], at: i64&, n: i64, v: i64&) -> bool {
    guard at + n <= data.len else { return false; }
    var x: i64 = 0;
    for i in n { x |= (data[at + i] as i64) << (8 * i); }
    // a 4-byte value is signed
    if n == 4 && x >= 0x80000000 { x -= 0x100000000; }
    v = x;
    at += n;
    return true;
}

// The attention layers of the cache of this kind: 0 the base one (every
// layer with a cache, or with a window the others), 1 the window's.
fn kv_layers(c: Context&, m: model::Model&, kind: i64, out: i64[>..]&) {
    out.clear();
    for il in m.hp.n_layer as i64 {
        guard c.k[il].p != 0 else { continue; }
        if c.n_swa_cells > 0 && m.hp.is_swa[il] != (kind == 1) { continue; }
        out.push(il);
    }
}

// llama_kv_cache::state_write: each stream's cells of sequence s (all with
// s < 0; with s, not those its window hides), their positions and
// sequences, then each layer's keys and values of them.
fn kv_state_write(c: Context&, m: model::Model&, kind: i64, s: i64, partial: bool, out: u8[>..]&) {
    // the base cache has no window: a partial state is the window's alone
    guard !partial || kind == 1 else { return; }
    var layers: i64[>..] = [];
    kv_layers(c, m, kind, layers);
    let ext = has_cell_ext(m);
    put_le(out, n_stream, 4);
    for st in n_stream {
        let k = if kind == 0 { st } else { n_stream + st };
        let lo = caches[k].lo;
        let bit: u64 = if s >= 0 { 1 << s } else { 0 };
        let p_max = if s >= 0 { cache_pos_max(k, s) } else { -1 };
        var idxs: i64[>..] = [];
        for i in caches[k].size {
            let q = cell_pos[lo + i];
            guard q >= 0 else { continue; }
            if s >= 0 && (cell_seqs[lo + i] & bit == 0 || swa_masked(k, q, p_max)) { continue; }
            idxs.push(i);
        }
        put_le(out, idxs.len, 4);
        guard idxs.len > 0 else { continue; }
        for i in idxs {
            put_le(out, cell_pos[lo + i], 4);
            var n_ids = 0;
            for q in c.n_seq_max {
                let qb: u64 = 1 << q;
                if (s < 0 || q == s) && cell_seqs[lo + i] & qb != 0 { n_ids++; }
            }
            put_le(out, n_ids, 4);
            if ext {
                put_le(out, cell_x[lo + i], 4);
                put_le(out, cell_y[lo + i], 4);
                put_le(out, cell_tok[lo + i], 4);
            }
            for q in c.n_seq_max {
                let qb: u64 = 1 << q;
                if (s < 0 || q == s) && cell_seqs[lo + i] & qb != 0 { put_le(out, q, 4); }
            }
        }
        var runs: i64[>..] = [];
        cell_runs(idxs, runs);
        put_le(out, if c.v_trans { 1 } else { 0 }, 4);
        put_le(out, layers.len, 4);
        put_le(out, c.n_rot_k[kind], 4);    // the rotations of a quantized cache
        put_le(out, c.n_rot_v[kind], 4);
        for kv in 2 {
            for il in layers {
                let t = if kv == 0 { c.k[il] } else { c.v[il] };
                guard t.p != 0 else { continue; }
                let typ = ggml::tensor_type(t);
                put_le(out, typ, 4);
                if kv == 1 && c.v_trans {
                    let es = ggml::type_size(typ);
                    let n_embd = model::n_embd_v_gqa(m.hp, il);
                    put_le(out, es, 4);
                    put_le(out, n_embd, 4);
                    for j in n_embd {
                        for r in runs.len / 2 { put_tensor(out, t, v_trans_at(t, k, j, runs[2 * r]) * es, runs[2 * r + 1] * es); }
                    }
                    continue;
                }
                let n_embd = if kv == 0 { model::n_embd_k_gqa(m.hp, il) } else { model::n_embd_v_gqa(m.hp, il) };
                let row = ggml::row_size(typ, n_embd);
                put_le(out, row, 8);
                for r in runs.len / 2 { put_tensor(out, t, (caches[k].row0 + runs[2 * r]) * row, runs[2 * r + 1] * row); }
            }
        }
    }
}

// llama_memory_recurrent::state_write: the cells of s (with s < 0, every
// cell in use) and their positions and sequences, then each layer's states
// of those cells.
fn rs_state_write(c: Context&, m: model::Model&, s: i64, out: u8[>..]&) {
    var held: i64[>..] = [];     // the cells written, and the rows their states are in
    var rows: i64[>..] = [];
    for cell, i in rec::cells {
        guard (s < 0 && !rec::is_empty(cell)) || (s >= 0 && rec::has_seq(cell, s)) else { continue; }
        held.push(i);
        rows.push(if cell.src >= 0 { cell.src } else { i });
    }
    put_le(out, held.len, 4);
    for i in held {
        let cell = rec::cells[i];
        put_le(out, cell.pos, 4);
        put_le(out, if s < 0 { popcount(cell.seqs) } else { 0 }, 4);
        if s < 0 {
            var b = cell.seqs;
            while b != 0 { put_le(out, ctz(b), 4); b &= b - 1; }
        }
    }
    put_le(out, 0, 4);   // s_trans
    put_le(out, m.hp.n_layer, 4);
    for il in m.hp.n_layer as i64 {
        let r = c.r[il];
        guard r.p != 0 else { continue; }
        let row = ggml::row_size(ggml::tensor_type(r), ggml::ne(r, 0));
        put_le(out, ggml::tensor_type(r), 4);
        put_le(out, row, 8);
        for k in rows { put_tensor(out, r, k * row, row); }
        let p = c.p[il];
        if p.p != 0 {
            let prow = ggml::row_size(ggml::tensor_type(p), ggml::ne(p, 0));
            put_le(out, prow, 8);
            for k in rows { put_tensor(out, p, k * prow, prow); }
        }
    }
    // every recurrent layer has its s, empty when n_embd_s is 0 (lfm2's
    // convolutions): its type and row size still written
    for il in m.hp.n_layer as i64 {
        guard c.r[il].p != 0 else { continue; }
        let t = c.s[il];
        let row = ggml::row_size(ggml::TYPE_F32, model::n_embd_s(m.hp));
        put_le(out, ggml::TYPE_F32, 4);
        put_le(out, row, 8);
        if t.p != 0 { for k in rows { put_tensor(out, t, k * row, row); } }
    }
}

fn has_attn_cache(c: Context&, m: model::Model&) -> bool {
    for il in m.hp.n_layer as i64 { if c.k[il].p != 0 { return true; } }
    return false;
}

// The memory's state_write: the attention caches, then the recurrent state.
fn memory_state_write(c: Context&, m: model::Model&, s: i64, partial: bool, out: u8[>..]&) {
    if has_attn_cache(c, m) {
        kv_state_write(c, m, 0, s, partial, out);
        if c.n_swa_cells > 0 { kv_state_write(c, m, 1, s, partial, out); }
    }
    if any_recurrent(m) { rs_state_write(c, m, s, out); }
}

// llama_kv_cache::state_read: each stream's cells read back. Sequence s's
// are placed as a ubatch's would be, after its old ones are forgotten;
// with s < 0 (the memory cleared first) each stream's from its first cell.
fn kv_state_read(c: Context&, m: model::Model&, kind: i64, s: i64, partial: bool, data: const u8[:], at: i64&) -> bool {
    guard !partial || kind == 1 else { return true; }
    var layers: i64[>..] = [];
    kv_layers(c, m, kind, layers);
    let ext = has_cell_ext(m);
    var v: i64 = 0;
    guard get_le(data, at, 4, v) && v == n_stream else { return false; }
    for st in n_stream {
        var n_cells: i64 = 0;
        guard get_le(data, at, 4, n_cells) else { return false; }
        guard n_cells > 0 else { continue; }
        let strm = if s >= 0 { stream_of(s) } else { st };
        let k = if kind == 0 { strm } else { n_stream + strm };
        let lo = caches[k].lo;
        guard n_cells <= caches[k].size else {
            write_stderr("state_read_meta: not enough cells in kv cache\n");
            return false;
        }
        var pos: i64[>..] = [];
        var seqs: u64[>..] = [];
        var toks: i64[>..] = [];
        var xs: i64[>..] = [];
        var ys: i64[>..] = [];
        for _ in n_cells {
            var p: i64 = 0;
            var n_ids: i64 = 0;
            guard get_le(data, at, 4, p) && get_le(data, at, 4, n_ids) else { return false; }
            if s >= 0 && n_ids != 1 {
                write_stderr("state_read_meta: invalid seq_id-agnostic kv cell\n");
                return false;
            }
            var tok: i64 = -1;
            var x: i64 = 0;
            var y: i64 = 0;
            if ext {
                guard get_le(data, at, 4, x) && get_le(data, at, 4, y) && get_le(data, at, 4, tok) else { return false; }
            }
            xs.push(x);
            ys.push(y);
            var bits: u64 = 0;
            for _ in n_ids {
                var q: i64 = 0;
                guard get_le(data, at, 4, q) else { return false; }
                if s < 0 {
                    guard q >= 0 && q < c.n_seq_max else {
                        write_stderr(str("state_read_meta: invalid seq_id, ", q, " is out of range [0, ", c.n_seq_max, ")\n"));
                        return false;
                    }
                    bits |= 1 << q;
                }
            }
            pos.push(p);
            seqs.push(if s >= 0 { 1 << s } else { bits });
            toks.push(tok);
        }
        var idxs: i64[>..] = [];
        if s >= 0 {
            cache_rm(k, s, -1, -1);
            find_slot(k, n_cells, idxs);
            apply_slot(k, idxs, pos, seqs);
        } else {
            for i in n_cells {
                idxs.push(i);
                cell_pos[lo + i] = pos[i];
                cell_seqs[lo + i] = seqs[i];
                caches[k].n_used++;
            }
            caches[k].head = 0;
        }
        for idx, i in idxs {
            cell_tok[lo + idx] = toks[i] as i32;
            cell_x[lo + idx] = xs[i];
            cell_y[lo + idx] = ys[i];
        }
        var runs: i64[>..] = [];
        cell_runs(idxs, runs);
        var v_trans: i64 = 0;
        var n_layer: i64 = 0;
        var n_rot_k: i64 = 0;
        var n_rot_v: i64 = 0;
        guard get_le(data, at, 4, v_trans) && get_le(data, at, 4, n_layer) && get_le(data, at, 4, n_rot_k) &&
              get_le(data, at, 4, n_rot_v) else { return false; }
        guard n_layer == layers.len else {
            write_stderr(str("state_read_data: mismatched layer count (", n_layer, " instead of ", layers.len, ")\n"));
            return false;
        }
        guard (v_trans != 0) == c.v_trans else {
            write_stderr("state_read_data: incompatible V transposition\n");
            return false;
        }
        guard n_rot_k == c.n_rot_k[kind] else {
            write_stderr(str("state_read_data: incompatible key rotation (", n_rot_k, " instead of ", c.n_rot_k[kind], ")\n"));
            return false;
        }
        guard n_rot_v == c.n_rot_v[kind] else {
            write_stderr(str("state_read_data: incompatible value rotation (", n_rot_v, " instead of ", c.n_rot_v[kind], ")\n"));
            return false;
        }
        for kv in 2 {
            for il in layers {
                let t = if kv == 0 { c.k[il] } else { c.v[il] };
                guard t.p != 0 else { continue; }
                let typ = ggml::tensor_type(t);
                guard get_le(data, at, 4, v) && v == typ else {
                    write_stderr(str("state_read_data: mismatched ", if kv == 0 { "key" } else { "value" }, " type (", typ, " != ", v, ", layer ", il, ")\n"));
                    return false;
                }
                if kv == 1 && c.v_trans {
                    let es = ggml::type_size(typ);
                    let n_embd = model::n_embd_v_gqa(m.hp, il);
                    var es_ref: i64 = 0;
                    var n_embd_ref: i64 = 0;
                    guard get_le(data, at, 4, es_ref) && es_ref == es && get_le(data, at, 4, n_embd_ref) && n_embd_ref == n_embd else {
                        write_stderr(str("state_read_data: mismatched value sizes (layer ", il, ")\n"));
                        return false;
                    }
                    for j in n_embd {
                        for r in runs.len / 2 {
                            let n = runs[2 * r + 1] * es;
                            guard at + n <= data.len else { return false; }
                            ggml::backend_set_bytes(t, data[at..at + n], v_trans_at(t, k, j, runs[2 * r]) * es);
                            at += n;
                        }
                    }
                    continue;
                }
                let n_embd = if kv == 0 { model::n_embd_k_gqa(m.hp, il) } else { model::n_embd_v_gqa(m.hp, il) };
                let row = ggml::row_size(typ, n_embd);
                var row_ref: i64 = 0;
                guard get_le(data, at, 8, row_ref) && row_ref == row else {
                    write_stderr(str("state_read_data: mismatched ", if kv == 0 { "key" } else { "value" }, " row size (", row_ref, " != ", row, ", layer ", il, ")\n"));
                    return false;
                }
                for r in runs.len / 2 {
                    let n = runs[2 * r + 1] * row;
                    guard at + n <= data.len else { return false; }
                    ggml::backend_set_bytes(t, data[at..at + n], (caches[k].row0 + runs[2 * r]) * row);
                    at += n;
                }
            }
        }
    }
    return true;
}

// llama_memory_recurrent::state_read: the cells (for s, its cell found as
// a ubatch's of its positions would be; for all, from cell 0 with their
// sequences), then each layer's states into them.
fn rs_state_read(c: Context&, m: model::Model&, s: i64, data: const u8[:], at: i64&) -> bool {
    var n_cells: i64 = 0;
    guard get_le(data, at, 4, n_cells) else { return false; }
    guard n_cells <= rec::size else {
        write_stderr("state_read_meta: not enough cells in kv cache\n");
        return false;
    }
    if s >= 0 {
        rec::seq_rm(s, -1, -1);
        if n_cells > 0 {
            var last: i64 = -1;
            for _ in n_cells {
                var p: i64 = 0;
                var n_ids: i64 = 0;
                guard get_le(data, at, 4, p) && get_le(data, at, 4, n_ids) else { return false; }
                if n_ids != 0 {
                    write_stderr("state_read_meta: invalid seq_id-agnostic kv cell\n");
                    return false;
                }
                last = p;
            }
            guard rec::find_slot([(1 as u64) << s], [s], [last], n_cells, n_pos_per_embd(m)) else {
                write_stderr("state_read_meta: failed to find available cells in kv cache\n");
                return false;
            }
        }
    } else {
        rec::clear();
        for i in n_cells {
            var p: i64 = 0;
            var n_ids: i64 = 0;
            guard get_le(data, at, 4, p) && get_le(data, at, 4, n_ids) else { return false; }
            rec::cells[i].pos = p;
            for _ in n_ids {
                var q: i64 = 0;
                guard get_le(data, at, 4, q) else { return false; }
                if q < 0 || q >= rec::n_seq_max {
                    write_stderr(str("state_read_meta: invalid seq_id, ", q, " is out of range [0, ", rec::n_seq_max, ")\n"));
                    return false;
                }
                rec::cells[i].seqs |= (1 as u64) << q;
                if rec::cells[q].tail != -1 {
                    write_stderr(str("state_read_meta: duplicate tail for seq_id ", q, " in cell ", i, " and ", rec::cells[q].tail, "\n"));
                    return false;
                }
                rec::cells[q].tail = i;
            }
        }
        rec::head = 0;
        rec::used = n_cells;
    }
    for i in n_cells { rec::cells[rec::head + i].src = rec::head + i; }
    let head = rec::head;
    var v: i64 = 0;
    var n_layer: i64 = 0;
    guard get_le(data, at, 4, v) && v == 0 && get_le(data, at, 4, n_layer) && n_layer == m.hp.n_layer else {
        write_stderr("state_read_data: mismatched layer count\n");
        return false;
    }
    for pass in 2 {
        for il in m.hp.n_layer as i64 {
            // every recurrent layer has an s, empty when n_embd_s is 0
            guard c.r[il].p != 0 else { continue; }
            let t = if pass == 0 { c.r[il] } else { c.s[il] };
            let typ: i32 = ggml::TYPE_F32;
            let row = if pass == 0 { ggml::row_size(typ, ggml::ne(t, 0)) } else { ggml::row_size(typ, model::n_embd_s(m.hp)) };
            var row_ref: i64 = 0;
            guard get_le(data, at, 4, v) && v == typ && get_le(data, at, 8, row_ref) && row_ref == row else {
                write_stderr(str("state_read_data: mismatched ", if pass == 0 { "r" } else { "s" }, " type or row size (layer ", il, ")\n"));
                return false;
            }
            if n_cells > 0 && t.p != 0 {
                let n = n_cells * row;
                guard at + n <= data.len else { return false; }
                ggml::backend_set_bytes(t, data[at..at + n], head * row);
                at += n;
            }
            let q = c.p[il];
            if pass == 0 && q.p != 0 {
                let prow = ggml::row_size(ggml::tensor_type(q), ggml::ne(q, 0));
                guard get_le(data, at, 8, row_ref) && row_ref == prow else { return false; }
                if n_cells > 0 {
                    let n = n_cells * prow;
                    guard at + n <= data.len else { return false; }
                    ggml::backend_set_bytes(q, data[at..at + n], head * prow);
                    at += n;
                }
            }
        }
    }
    return true;
}

// The memory's state_read; a failure leaves sequence s (or the memory) empty.
fn memory_state_read(c: Context&, m: model::Model&, s: i64, partial: bool, data: const u8[:], at: i64&) -> bool {
    if s < 0 { clear(c); }
    var ok = true;
    if has_attn_cache(c, m) {
        ok = kv_state_read(c, m, 0, s, partial, data, at);
        if ok && c.n_swa_cells > 0 { ok = kv_state_read(c, m, 1, s, partial, data, at); }
    }
    if ok && any_recurrent(m) { ok = rs_state_read(c, m, s, data, at); }
    if !ok {
        if s < 0 { clear(c); } else { seq_rm(c, s, -1, -1); }
        return false;
    }
    if s <= 0 { c.n_past = if has_attn_cache(c, m) { seq_pos_max(0) + 1 } else { rs_seq_pos(c, 0) + 1 }; }
    return true;
}

// llama_state_save_file: the tokens, then the model's arch and the memory.
fn state_save_file(c: Context&, m: model::Model&, path: const u8[:], tokens: const i32[:]) -> bool {
    var out: u8[>..] = [];
    put_le(out, SESSION_MAGIC, 4);
    put_le(out, SESSION_VERSION, 4);
    put_le(out, tokens.len, 4);
    for t in tokens { put_le(out, t, 4); }
    state_get_data(c, m, out);
    return write_file(path, out);
}

// llama_state_load_file: the tokens into tokens (at most n_capacity), and
// the memory.
fn state_load_file(c: Context&, m: model::Model&, path: const u8[:], tokens: i32[>..]&, n_capacity: i64) -> bool {
    var data: u8[>..] = [];
    guard read_file(path, data) else { abort(str("failed to open ", path, ": No such file or directory")); }
    return state_load(c, m, data, tokens, n_capacity);
}

// llama_state_load_file of the file's bytes, data.
fn state_load(c: Context&, m: model::Model&, data: const u8[:], tokens: i32[>..]&, n_capacity: i64) -> bool {
    var at: i64 = 0;
    var magic: i64 = 0;
    var version: i64 = 0;
    guard get_le(data, at, 4, magic) && get_le(data, at, 4, version) &&
          (magic & 0xffffffff) == SESSION_MAGIC && version == SESSION_VERSION else {
        write_stderr(str("llama_state_load_file: unknown (magic, version) for session file: ", hex8(magic), ", ", hex8(version), "\n"));
        return false;
    }
    var n: i64 = 0;
    guard get_le(data, at, 4, n) else { return false; }
    guard n <= n_capacity else {
        write_stderr(str("llama_state_load_file: token count in session file exceeded capacity! ", n, " > ", n_capacity, "\n"));
        return false;
    }
    tokens.clear();
    for _ in n {
        var t: i64 = 0;
        guard get_le(data, at, 4, t) else { return false; }
        tokens.push(t as i32);
    }
    let n_state = data.len - at;
    let start = at;
    var arch_len: i64 = 0;
    guard get_le(data, at, 4, arch_len) && at + arch_len <= data.len else { return false; }
    let arch = data[at..at + arch_len];
    at += arch_len;
    guard arch == model::arch_name_of(m.hp.arch) else {
        // state_read_data throws; llama_state_load_file catches it
        write_stderr(str("llama_state_load_file: error loading session file: wrong model arch: '", arch, "' instead of '", model::arch_name_of(m.hp.arch), "'\n"));
        return false;
    }
    guard memory_state_read(c, m, -1, false, data, at) else {
        write_stderr("llama_state_load_file: error loading session file: failed to restore kv cache\n");
        return false;
    }
    guard at - start == n_state else {
        write_stderr(str("llama_state_load_file: did not read all of the session file data! size ", n_state, ", got ", at - start, "\n"));
        return false;
    }
    return true;
}

// llama_state_seq_save_file: sequence s's tokens and memory; the bytes written.
fn state_seq_save_file(c: Context&, m: model::Model&, s: i64, path: const u8[:], tokens: const i32[:]) -> i64 {
    var out: u8[>..] = [];
    state_seq_file(c, m, s, tokens, out);
    guard write_file(path, out) else { return 0; }
    return out.len;
}

// What llama_state_seq_save_file writes, appended to out.
fn state_seq_file(c: Context&, m: model::Model&, s: i64, tokens: const i32[:], out: u8[>..]&) {
    put_le(out, STATE_SEQ_MAGIC, 4);
    put_le(out, STATE_SEQ_VERSION, 4);
    put_le(out, tokens.len, 4);
    for t in tokens { put_le(out, t, 4); }
    memory_state_write(c, m, s, false, out);
}

// llama_state_seq_load_file: the tokens into tokens (at most n_capacity)
// and sequence s's memory; the bytes read, 0 on a failure.
fn state_seq_load_file(c: Context&, m: model::Model&, s: i64, path: const u8[:], tokens: i32[>..]&, n_capacity: i64) -> i64 {
    var data: u8[>..] = [];
    guard read_file(path, data) else { return 0; }
    return state_seq_load(c, m, s, data, tokens, n_capacity);
}

// llama_state_seq_load_file of the file's bytes, data.
fn state_seq_load(c: Context&, m: model::Model&, s: i64, data: const u8[:], tokens: i32[>..]&, n_capacity: i64) -> i64 {
    var at: i64 = 0;
    var magic: i64 = 0;
    var version: i64 = 0;
    guard get_le(data, at, 4, magic) && get_le(data, at, 4, version) &&
          (magic & 0xffffffff) == STATE_SEQ_MAGIC && version == STATE_SEQ_VERSION else {
        write_stderr(str("llama_state_seq_load_file: unknown (magic, version) for sequence state file: ", hex8(magic), ", ", hex8(version), "\n"));
        return 0;
    }
    var n: i64 = 0;
    guard get_le(data, at, 4, n) else { return 0; }
    guard n <= n_capacity else {
        write_stderr(str("llama_state_seq_load_file: token count in sequence state file exceeded capacity! ", n, " > ", n_capacity, "\n"));
        return 0;
    }
    tokens.clear();
    for _ in n {
        var t: i64 = 0;
        guard get_le(data, at, 4, t) else { return 0; }
        tokens.push(t as i32);
    }
    guard memory_state_read(c, m, s, false, data, at) else {
        write_stderr("llama_state_seq_load_file: failed to restore sequence state\n");
        return 0;
    }
    return at;
}

// %08x
fn hex8(v: i64) -> u8[>..] {
    let digits = "0123456789abcdef";
    var out: u8[>..] = [];
    for i in 8 { out.push(digits[(v >> (4 * (7 - i))) & 0xf]); }
    return out;
}

// llama_state_get_data: the model's arch and the memory, appended to out.
fn state_get_data(c: Context&, m: model::Model&, out: u8[>..]&) {
    let arch = model::arch_name_of(m.hp.arch);
    put_le(out, arch.len, 4);
    out.append(arch);
    memory_state_write(c, m, -1, false, out);
}

// What begins a sequence's state in memory (not in a file), before its id.
let STATE_IO_MAGIC = 0xaf143cd8;

// llama_state_seq_get_data: sequence s's memory, after the magic and s,
// appended to out; partial: the sliding-window layers' alone (the flag
// LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY).
fn state_seq_get_data(c: Context&, m: model::Model&, s: i64, out: u8[>..]&, partial: bool = false) {
    put_le(out, STATE_IO_MAGIC, 4);
    put_le(out, s, 4);
    memory_state_write(c, m, s, partial, out);
}

// llm_arch's values, the order of its names (llama-arch.h and
// llama-arch.cpp): llama_state_seq_compat_id hashes an arch's value.
let LLM_ARCH_ORDER = str(
    "clip llama llama4 deci falcon baichuan grok gpt2 gptj gptneox mpt starcoder refact bert ",
    "modern-bert nomic-bert nomic-bert-moe neo-bert jina-bert-v2 jina-bert-v3 eurobert bloom stablelm ",
    "qwen qwen2 qwen2moe qwen2vl sensenova_u1 qwen3 aion qwen3moe flint qwen3next qwen3vl qwen3vlmoe ",
    "qwen35 qwen35moe clef clef-omni clef2 vllm-decision2 clover_moe qwen4exp phi2 phi3 phimoe plamo ",
    "plamo2 plamo3 codeshell orion internlm2 minicpm minicpm3 gemma gemma2 gemma3 gemma3n gemma4 ",
    "gemma4-assistant gemma-embedding gemma-embedding2 starcoder2 mamba mamba2 maple jamba falcon-h1 ",
    "xverse command-r cohere2 cohere2moe dbrx olmo olmo2 olmoe muse-glimmer muse-spark openelm arctic ",
    "deepseek deepseek2 deepseek2-ocr deepseek32 deepseek4 deepseek41 xing4_0 chatglm glm4 glm4moe ",
    "glm-dsa bitnet t5 t5encoder cohere_asr_v2 jais jais2 nemotron nemotron_h nemotron_h_moe metis16 ",
    "exaone exaone4 exaone-moe rwkv6 rwkv6qwen2 rwkv7 arwkv7 granite granitemoe granitehybrid ",
    "graniteswitch granite_swa chameleon wavtokenizer-dec plm bailingmoe bailingmoe2 bailingmoe3 ",
    "dots1 dots3note arcee afmoe minicpm5_moe laguna ernie4_5 ernie4_5-moe hunyuan-moe hunyuan-dense ",
    "hunyuan_vl hy_v3 hy_v4 hy_v4_flash smollm3 gpt-oss lfm2 lfm2moe lfm3 zaya1 dream smallthinker ",
    "llada llada-moe seed_oss grovemoe apertus minimax-m2 cogvlm rnd1 pangu-embedded mistral3 ",
    "mistral4 mistral-large4 nemochonk paddleocr mimo2 step35 spark2_5 llama-embed maincoder ",
    "maion-coder kimi-linear kimi-k3 kimi-k31 raon1 glm5-next talkie mellum eagle3 minimax-m3 dflash ",
    "nanbeige qwen3tts pockettts moshi zonos3 kokoro tiny-voca minimax-01 hrm_text k2-horizon beam ",
    "ergo bienenelfe1 kolibri1 bienenelfe1 limite ricursive inkling2 inkling2_loop domynedge ",
    "(unknown) ");

fn llm_arch_value(m: model::Model&) -> i64 {
    let name = model::arch_name_of(m.hp.arch);
    var k = 0;
    var start = 0;
    for ch0, i in LLM_ARCH_ORDER {
        guard ch0 == ' ' else { continue; }
        if LLM_ARCH_ORDER[start..i] == name { return k; }
        k++;
        start = i + 1;
    }
    abort(str("llm_arch_value: no llm_arch named ", name));
}

// The memory's state_write to an io that writes the layout alone
// (llama_io_write_i::layout_only): each cache's sizes and types, no cells.
fn memory_layout_write(c: Context&, m: model::Model&, out: u8[>..]&) {
    if has_attn_cache(c, m) {
        for kind in if c.n_swa_cells > 0 { 2 } else { 1 } {
            var layers: i64[>..] = [];
            kv_layers(c, m, kind, layers);
            put_le(out, n_stream, 4);
            let iswa_base = c.n_swa_cells > 0 && kind == 0;
            put_le(out, if iswa_base { 0 } else { m.hp.n_swa as i64 }, 4);
            let swa_type = match m.hp.swa_type { None => 0, Standard => 1, Chunked => 2, Symmetric => 3 };   // enum llama_swa_type
            put_le(out, if iswa_base { 0 } else { swa_type }, 4);
            put_le(out, if c.v_trans { 1 } else { 0 }, 4);
            put_le(out, layers.len, 4);
            put_le(out, c.n_rot_k[kind], 4);    // n_rot_k, n_rot_v
            put_le(out, c.n_rot_v[kind], 4);
            for kv in 2 {
                for il in layers {
                    let t = if kv == 0 { c.k[il] } else { c.v[il] };
                    guard t.p != 0 else { continue; }
                    let typ = ggml::tensor_type(t);
                    put_le(out, typ, 4);
                    if kv == 1 && c.v_trans {
                        put_le(out, ggml::type_size(typ), 4);
                        put_le(out, model::n_embd_v_gqa(m.hp, il), 4);
                        continue;
                    }
                    let n_embd = if kv == 0 { model::n_embd_k_gqa(m.hp, il) } else { model::n_embd_v_gqa(m.hp, il) };
                    put_le(out, ggml::row_size(typ, n_embd), 8);
                }
            }
        }
    }
    if any_recurrent(m) {
        out.push(0);         // rs_replay: no rollback without a draft
        put_le(out, 0, 4);   // s_trans
        put_le(out, m.hp.n_layer, 4);
        for il in m.hp.n_layer as i64 {
            let r = c.r[il];
            guard r.p != 0 else { continue; }
            put_le(out, ggml::tensor_type(r), 4);
            put_le(out, ggml::row_size(ggml::tensor_type(r), ggml::ne(r, 0)), 8);
            let p = c.p[il];
            if p.p != 0 { put_le(out, ggml::row_size(ggml::tensor_type(p), ggml::ne(p, 0)), 8); }
        }
        for il in m.hp.n_layer as i64 {
            guard c.r[il].p != 0 else { continue; }
            put_le(out, ggml::TYPE_F32, 4);
            put_le(out, ggml::row_size(ggml::TYPE_F32, model::n_embd_s(m.hp)), 8);
        }
    }
}

fn put_f32(out: u8[>..]&, v: f32) {
    let a: f32[..1] = [v];
    out.append(bytes_of(a));
}

// llama_state_seq_compat_id: the FNV-1a hash of what makes a sequence's
// state usable by this context, not its tokens: the arch, the RoPE of each
// layer with one, and the memory's layout.
fn state_seq_compat_id(c: Context&, m: model::Model&) -> u64 {
    let hp .= m.hp;
    var b: u8[>..] = [];
    put_le(b, STATE_SEQ_VERSION, 4);
    put_le(b, llm_arch_value(m), 4);
    put_le(b, 0, 4);         // ctx_type: LLAMA_CONTEXT_TYPE_DEFAULT
    put_le(b, 0, 4);         // n_rs_seq
    b.push(1);               // causal_attn
    put_f32(b, c.cp.freq_base);
    put_f32(b, c.cp.freq_scale);
    for il in hp.n_layer as i64 {
        guard has_rope(hp, il) else { continue; }
        let rp = rope_params(m, c, il);
        put_le(b, il, 4);
        put_le(b, rp.n_rot, 4);
        put_le(b, rp.n_offs, 4);
        put_le(b, hp.rope_type, 4);
        put_le(b, rp.n_ctx_orig, 4);
        put_f32(b, rp.freq_base);
        put_f32(b, rp.freq_scale);
        put_f32(b, rp.ext_factor);
        put_f32(b, rp.attn_factor);
        put_f32(b, rp.beta_fast);
        put_f32(b, rp.beta_slow);
        let name: u8[>..] = if rp.factors.p != 0 { ffi::cstr(ggml::get_name(rp.factors)) } else { "" };
        put_le(b, name.len, 4);
        b.append(name);
    }
    memory_layout_write(c, m, b);
    var h: u64 = 14695981039346656037;
    for x in b {
        h ^= x;
        h *= 1099511628211;
    }
    return h;
}

// llama_state_seq_set_data: sequence s's memory from data; the bytes read, 0 on a failure.
fn state_seq_set_data(c: Context&, m: model::Model&, s: i64, data: const u8[:], partial: bool = false) -> i64 {
    var at: i64 = 0;
    var magic: i64 = 0;
    var s_read: i64 = 0;
    guard get_le(data, at, 4, magic) && (magic & 0xffffffff) == STATE_IO_MAGIC && get_le(data, at, 4, s_read) else {
        write_stderr("llama_state_seq_set_data: error loading state: wrong sequence state magic\n");
        return 0;
    }
    guard memory_state_read(c, m, s, partial, data, at) else {
        write_stderr("llama_state_seq_set_data: failed to restore sequence state\n");
        return 0;
    }
    return at;
}
