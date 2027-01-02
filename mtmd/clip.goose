// A vision encoder (an mmproj file): its hyperparameters and weights, the
// graph of a vision transformer and its projector, and the encoding of an
// image into embeddings the text model reads. So far SigLIP with the
// projectors of gemma3, idefics3 (SmolVLM) and lfm2 (LFM2-VL), InternVL's, LightOnOCR's (Pixtral's ViT),
// dots.ocr's, HunyuanOCR's, gemma4's, LLaVA's MLP projector (granite-vision), MiniCPM-V's resampler
// (2.5, 2.6), Qwen2-VL's, Qwen2.5-VL's and Qwen3-VL's encoders and LFM3-VL's;
// an audio encoder: whisper's with Qwen2-Audio's projector (Qwen2.5-Omni),
// and the others below.
// port-of: tools/mtmd/mtmd-model.cpp tools/mtmd/mtmd-model.h tools/mtmd/mtmd-graph.cpp tools/mtmd/models/siglip.cpp (gemma3, idefics3, lfm2, janus_pro)
// port-of: tools/mtmd/models/qwen2vl.cpp tools/mtmd/models/qwen3vl.cpp tools/mtmd/models/internvl.cpp
// port-of: tools/mtmd/models/pixtral.cpp (LightOnOCR's: no [IMG_BREAK]) tools/mtmd/models/dotsocr.cpp (dots_ocr)
// port-of: tools/mtmd/models/paddleocr.cpp tools/mtmd/models/glm4v.cpp (GLM-OCR's: no learned positions)
// port-of: tools/mtmd/models/magevl.cpp tools/mtmd/models/youtuvl.cpp tools/mtmd/models/deepseekocr.cpp
// port-of: tools/mtmd/models/qwen3tts-spkenc.cpp
// port-of: tools/mtmd/models/hunyuanvl.cpp tools/mtmd/models/gemma4v.cpp tools/mtmd/models/gemma4a.cpp (without a stream)
// port-of: tools/mtmd/models/llava.cpp (the MLP, LDP, LDPv2 and glm-edge projectors) tools/mtmd/models/minicpmv.cpp (the resampler and 4.6's merger)
// port-of: tools/mtmd/mtmd-subcontext.cpp tools/mtmd/mtmd-impl.h tools/mtmd/models/whisper-enc.cpp (qwen2a, ultravox, voxtral, glma, higgs_audio)
// port-of: tools/mtmd/models/qwen3a.cpp (without a stream) tools/mtmd/models/conformer.cpp (lfm2a) tools/mtmd/models/cohere-asr-v2.cpp
// port-of: tools/mtmd/models/lfm3vl.cpp (still images) tools/mtmd/models/lfm3a.cpp (without a stream)
// port-of: tools/mtmd/models/models.h (the builders of the models above)
import std;
import math;
import ffi;
import binary;
import ggml from "../ggml";
import ggml.gguf;
import llama from "../llama";
import llama.backend;
import .image;
namespace mtmd;

// enum projector_type, the ones ported
enum Projector { Unknown, Gemma3, Gemma4v, Idefics3, Internvl, Lfm2, Lightonocr, DotsOcr, Paddleocr, Glm4v, Magevl, Youtuvl, DeepseekOcr, HunyuanVl, Mlp, Ldp, Ldpv2, GlmEdge, JanusPro, Minicpmv, Minicpmv46, Qwen2vl, Qwen25vl, Qwen3vl,
                 Lfm3vl, Qwen2a, Gemma4a, Qwen3a, Ultravox, Voxtral, Glma, HiggsAudio, Lfm2a, CohereAsrV2, Lfm3a, Qwen3ttsSpkenc }

enum Ffn { Gelu, Silu, GeluQuick, GeluErf }

struct ClipLayer {
    q_w: ggml::Tensor, q_b: ggml::Tensor,
    k_w: ggml::Tensor, k_b: ggml::Tensor,
    v_w: ggml::Tensor, v_b: ggml::Tensor,
    o_w: ggml::Tensor, o_b: ggml::Tensor,
    ln_1_w: ggml::Tensor, ln_1_b: ggml::Tensor,
    ln_2_w: ggml::Tensor, ln_2_b: ggml::Tensor,
    ff_up_w: ggml::Tensor, ff_up_b: ggml::Tensor,
    ff_gate_w: ggml::Tensor, ff_gate_b: ggml::Tensor,
    ff_down_w: ggml::Tensor, ff_down_b: ggml::Tensor,
    qkv_w: ggml::Tensor, qkv_b: ggml::Tensor,           // qwen3vl: q, k and v in one
    ds_norm_w: ggml::Tensor, ds_norm_b: ggml::Tensor,   // qwen3vl's deepstack, in some layers
    ds_fc1_w: ggml::Tensor, ds_fc1_b: ggml::Tensor,
    ds_fc2_w: ggml::Tensor, ds_fc2_b: ggml::Tensor,
    ls_1_w: ggml::Tensor, ls_2_w: ggml::Tensor,         // internvl: the attention's and the FFN's output scaled
    q_norm_w: ggml::Tensor, k_norm_w: ggml::Tensor,     // gemma4v: Q and K normed (per head), and the
    attn_post_norm_w: ggml::Tensor, ff_post_norm_w: ggml::Tensor,   // attention's and FFN's outputs
    full_attn: bool = false,                            // youtuvl: a layer of wa_layer_indexes, over the whole image
}

// Gemma4ClippableLinear: a product's input and output clamped, the bounds
// from the file (each weight's .input_min, ... scalars), unbounded if absent.
struct Clamp { w: i64, inp_min: f32, inp_max: f32, out_min: f32, out_max: f32 }
var clamps: Clamp[>..] = [];

// A block of gemma4a's conformer: a half-step FFN, the attention with its
// relative positions, the convolution module, another half-step FFN and a
// norm (mtmd_layer's conformer tensors), apart from ClipLayer. The audio
// encoder's, beside aclip, whose last field grows.
struct ConformerLayer {
    ff_norm_w: ggml::Tensor, ff_up_w: ggml::Tensor, ff_down_w: ggml::Tensor, ff_post_norm_w: ggml::Tensor,
    attn_pre_norm_w: ggml::Tensor, ln_1_w: ggml::Tensor,
    q_w: ggml::Tensor, k_w: ggml::Tensor, v_w: ggml::Tensor, o_w: ggml::Tensor, o_b: ggml::Tensor,
    per_dim_scale_w: ggml::Tensor, per_dim_k_scale_w: ggml::Tensor, attn_k_rel_w: ggml::Tensor,
    attn_post_norm_w: ggml::Tensor,
    norm_conv_w: ggml::Tensor, conv_pw1_w: ggml::Tensor, conv_dw_w: ggml::Tensor, conv_dw_b: ggml::Tensor,
    conv_norm_w: ggml::Tensor, conv_pw2_w: ggml::Tensor,
    ff_norm_1_w: ggml::Tensor, ff_up_1_w: ggml::Tensor, ff_down_1_w: ggml::Tensor, ff_post_norm_1_w: ggml::Tensor,
    ln_2_w: ggml::Tensor,
}
var conformer: ConformerLayer[>..] = [];

// LFM2-Audio's conformer (NeMo's FastConformer): its subsampling's
// convolutions (0, 2, 3, 5 and 6 of pre_encode.conv) and output, and its
// blocks, apart from Clip and ClipLayer
struct Lfm2aFront {
    conv0_w: ggml::Tensor, conv0_b: ggml::Tensor, conv2_w: ggml::Tensor, conv2_b: ggml::Tensor,
    conv3_w: ggml::Tensor, conv3_b: ggml::Tensor, conv5_w: ggml::Tensor, conv5_b: ggml::Tensor,
    conv6_w: ggml::Tensor, conv6_b: ggml::Tensor, out_w: ggml::Tensor, out_b: ggml::Tensor,
}
struct Lfm2aLayer {
    ff_norm_w: ggml::Tensor, ff_norm_b: ggml::Tensor, ff_up_w: ggml::Tensor, ff_up_b: ggml::Tensor,
    ff_down_w: ggml::Tensor, ff_down_b: ggml::Tensor,
    ln_1_w: ggml::Tensor, ln_1_b: ggml::Tensor,
    q_w: ggml::Tensor, q_b: ggml::Tensor, k_w: ggml::Tensor, k_b: ggml::Tensor,
    v_w: ggml::Tensor, v_b: ggml::Tensor, o_w: ggml::Tensor, o_b: ggml::Tensor,
    pos_bias_u: ggml::Tensor, pos_bias_v: ggml::Tensor, linear_pos_w: ggml::Tensor,
    norm_conv_w: ggml::Tensor, norm_conv_b: ggml::Tensor,
    conv_pw1_w: ggml::Tensor, conv_pw1_b: ggml::Tensor, conv_dw_w: ggml::Tensor, conv_dw_b: ggml::Tensor,
    conv_norm_w: ggml::Tensor, conv_norm_b: ggml::Tensor, conv_pw2_w: ggml::Tensor, conv_pw2_b: ggml::Tensor,
    ff_norm_1_w: ggml::Tensor, ff_norm_1_b: ggml::Tensor, ff_up_1_w: ggml::Tensor, ff_up_1_b: ggml::Tensor,
    ff_down_1_w: ggml::Tensor, ff_down_1_b: ggml::Tensor,
    ln_2_w: ggml::Tensor, ln_2_b: ggml::Tensor,
}
var lfm2a_front = Lfm2aFront { .. };
var lfm2a_layers: Lfm2aLayer[>..] = [];

// Cohere Transcribe 2's encoder: the same subsampling's tensors as
// LFM2-Audio's (cohere_front), and its blocks: the attention's in a
// ClipLayer, the half-step FFNs (gated, with biases), the norms and the
// convolution module apart
struct CohereLayer {
    attn: ClipLayer,
    ff_norm_w: ggml::Tensor, ff_up_w: ggml::Tensor, ff_up_b: ggml::Tensor, ff_gate_w: ggml::Tensor, ff_gate_b: ggml::Tensor,
    ff_down_w: ggml::Tensor, ff_down_b: ggml::Tensor,
    norm_conv_w: ggml::Tensor,
    conv_pw1_w: ggml::Tensor, conv_pw1_b: ggml::Tensor, conv_dw_w: ggml::Tensor, conv_dw_b: ggml::Tensor,
    conv_norm_w: ggml::Tensor, conv_norm_b: ggml::Tensor, conv_pw2_w: ggml::Tensor, conv_pw2_b: ggml::Tensor,
    ff_norm_1_w: ggml::Tensor, ff_up_1_w: ggml::Tensor, ff_up_1_b: ggml::Tensor, ff_gate_1_w: ggml::Tensor, ff_gate_1_b: ggml::Tensor,
    ff_down_1_w: ggml::Tensor, ff_down_1_b: ggml::Tensor,
}
var cohere_front = Lfm2aFront { .. };
var cohere_layers: CohereLayer[>..] = [];
var cohere_conv_kernel = 0;

// LFM3-Omni's encoders, apart from Clip and ClipLayer: the short
// convolutions of their conv blocks (in_proj, the depthwise kernel, out_proj;
// the vision's kernel 2D, absent in some blocks), lfm3vl's embedding norm
// and pixel cap, and lfm3a's downsampler (lfm2a's tensors), attention window
// and blocks, each a conv block or an attention one.
struct Lfm3Conv { in_proj_w: ggml::Tensor, kernel_w: ggml::Tensor, out_proj_w: ggml::Tensor }
var lfm3vl_conv: Lfm3Conv[>..] = [];
var lfm3vl_embd_norm_w = ggml::NONE;
var lfm3vl_n_head_kv = 0;
var lfm3vl_input_max_pixels = 0;
var lfm3a_front = Lfm2aFront { .. };
var lfm3a_window = 0;
var lfm3a_n_head_kv = 0;
struct Lfm3aBlock { attn: ClipLayer, conv: Lfm3Conv }
var lfm3a_blocks: Lfm3aBlock[>..] = [];

// The loaded mmproj's image_grid_pinpoints (width, height pairs: the sizes
// llava-uhd slices an image to) and feature_layer (the layers whose outputs
// granite-vision stacks), apart from Clip, whose last field grows.
var pinpoints: i64[>..] = [];
var feature_layers: i64[>..] = [];

struct Clip {
    meta: gguf::Ctx,
    ctx: ggml::Ctx,
    buf: ggml::Buffer,
    backend: ggml::Backend,
    galloc: ggml::Gallocr,
    gpu_backend: ggml::Backend,   // with use_gpu and a GPU: the encoder runs there,
    sched: ggml::Sched,           // scheduled with the CPU, instead of galloc
    n_threads: i32,
    proj: Projector,
    n_embd: i64,
    n_head: i64,
    n_ff: i64,
    n_layer: i64,
    projection_dim: i64,
    eps: f32,
    ffn_op: Ffn,
    image_size: i64,
    patch_size: i64,
    n_merge: i64,
    image_longest_edge: i64,
    resize_algo: Resize,
    image_mean: f32[..3],
    image_std: f32[..3],
    patch_embd: ggml::Tensor,
    patch_bias: ggml::Tensor,
    pos_embd: ggml::Tensor,
    pre_ln_w: ggml::Tensor, pre_ln_b: ggml::Tensor,
    post_ln_w: ggml::Tensor, post_ln_b: ggml::Tensor,
    mm_fc_w: ggml::Tensor,                  // idefics3, qwen2a (its bias too)
    mm_fc_b: ggml::Tensor,
    mm_input_proj_w: ggml::Tensor,          // gemma3
    mm_soft_emb_norm_w: ggml::Tensor,
    patch_embd_1: ggml::Tensor,             // qwen-vl: the second frame's patch kernel
    mm_0_w: ggml::Tensor, mm_0_b: ggml::Tensor,   // qwen-vl's merger
    mm_1_w: ggml::Tensor, mm_1_b: ggml::Tensor,
    n_deepstack: i64,                       // qwen3vl: the layers with a deepstack
    image_min_pixels: i64,                  // qwen-vl: the bounds of a resized image
    image_max_pixels: i64,
    n_wa_pattern: i64,                      // qwen2.5-vl: every n_wa_pattern-th layer attends to the whole
                                            // image, the others within windows
    class_embd: ggml::Tensor,               // internvl: the CLS token before the patches
    mm_3_w: ggml::Tensor, mm_3_b: ggml::Tensor,   // internvl's projector: norm (mm_0), up (mm_1), down (mm_3)
    min_tiles: i64,                         // internvl, lfm2: the bounds of the tiles an image is sliced to
    max_tiles: i64,
    resize_torch: bool,                     // lfm2: resized with torchvision's weights
    tile_size: i64,                         // lfm2: a tile's side, and how far past image_max_pixels
    max_pixels_tolerance: f32,              // an image may go before it is tiled
    mm_input_norm_w: ggml::Tensor, mm_input_norm_b: ggml::Tensor,   // lfm2's projector: norm, mm_1, GELU, mm_2 (glma's too)
    mm_2_w: ggml::Tensor, mm_2_b: ggml::Tensor,
    mm_peg_w: ggml::Tensor, mm_peg_b: ggml::Tensor,   // ldpv2: its positional depthwise convolution
    mm_adapter_conv_w: ggml::Tensor, mm_adapter_conv_b: ggml::Tensor,   // glm-edge: its 2x2 convolution, then
                                            // mm_0, mm_input_norm, GELU, mm_2 (gate) and mm_1, mm_3
    mm_patch_merger_w: ggml::Tensor,        // lightonocr: the merger after the norm mm_input_norm_w
    mm_patch_merger_b: ggml::Tensor,        // glm4v: its 2x2 merger, mm_fc_w, the norm mm_post_norm,
    mm_post_norm_b: ggml::Tensor,           // GELU and the FFN mm_ffn
    mm_ffn: ClipLayer,
    norm_embd_w: ggml::Tensor, norm_embd_b: ggml::Tensor,   // glm4v: the patches' norm, if any
    rope_freqs: ggml::Tensor,               // magevl: its RoPE's frequencies, the even and the odd outputs'
    sam_n_layer: i64, sam_n_head: i64, sam_n_embd: i64,   // deepseekocr's SAM: its size, its tensors
    sam_pos_embd: ggml::Tensor, sam_patch_w: ggml::Tensor, sam_patch_b: ggml::Tensor,   // (sam_layers) and
    neck_0_w: ggml::Tensor, neck_1_w: ggml::Tensor, neck_1_b: ggml::Tensor,         // the neck's
    neck_2_w: ggml::Tensor, neck_3_w: ggml::Tensor, neck_3_b: ggml::Tensor,
    net_2: ggml::Tensor, net_3: ggml::Tensor, view_sep: ggml::Tensor,
    attn_window: i64,                       // youtuvl: its windows' side in pixels, and whether some layers
    wa_layers: bool,                        // attend to the whole image (the others within windows)
    mm_model_proj: ggml::Tensor, mm_model_proj_b: ggml::Tensor,   // hunyuanvl's perceiver: its norms,
    mm_pre_norm_w: ggml::Tensor, mm_post_norm_w: ggml::Tensor,    // the image's begin, end and row ends
    mm_img_begin: ggml::Tensor, mm_img_end: ggml::Tensor, image_newline: ggml::Tensor,   // (glma's audio begin and end)
    std_bias: ggml::Tensor, std_scale: ggml::Tensor,  // gemma4v: the pooled embeddings standardized
    minicpmv_version: i64,                  // minicpmv: 2 (2.5) or 3 to 6 (2.6's tokens), its resampler's
    minicpmv_query_num: i64,                // queries, and how many slices at most
    max_slice_nums: i64,
    rs_query: ggml::Tensor, rs_kv: ggml::Tensor,   // the resampler: queries, the ViT's output projected,
    rs_q_w: ggml::Tensor, rs_q_b: ggml::Tensor,    // an attention and three norms
    rs_k_w: ggml::Tensor, rs_k_b: ggml::Tensor,
    rs_v_w: ggml::Tensor, rs_v_b: ggml::Tensor,
    rs_o_w: ggml::Tensor, rs_o_b: ggml::Tensor,
    rs_ln_q_w: ggml::Tensor, rs_ln_q_b: ggml::Tensor,
    rs_ln_kv_w: ggml::Tensor, rs_ln_kv_b: ggml::Tensor,
    rs_ln_post_w: ggml::Tensor, rs_ln_post_b: ggml::Tensor,
    flash_attn: bool = true,                // mtmd's flash_attn_type: off from -fa off, else on
                                            // (auto finds it supported on the CPU and Vulkan)
    audio: bool = false,                    // an audio encoder (the mmproj's a. tensors), whose weights,
    shared: bool = false,                   // file and GPU backend are its vision clip's
    conv1d_1_w: ggml::Tensor, conv1d_1_b: ggml::Tensor,   // whisper's two convolutions
    conv1d_2_w: ggml::Tensor, conv1d_2_b: ggml::Tensor,
    downsample_conv_w: ggml::Tensor, downsample_conv_b: ggml::Tensor,   // higgs_audio's depthwise convolution
    proj_stack_factor: i64 = 0,             // ultravox, voxtral: the encoder's frames stacked by that many
    mm_norm_pre_w: ggml::Tensor, mm_norm_mid_w: ggml::Tensor,   // ultravox's projector: its two RMS norms
    n_mel_bins: i64 = 0,                    // its log-mel spectrogram: the mel bins, the samples' rate,
    audio_sample_rate: i64 = 0,             // the FFT's size, the window and the hop between frames
    audio_n_fft: i64 = 0,
    audio_window_len: i64 = 0,
    audio_hop_len: i64 = 0,
    mel_magnitude: bool = false,            // the spectrogram's magnitude, not its power, floored at
    mel_floor: f32 = 0.0,                   // mel_floor before its log, natural or log10
    mel_natural_log: bool = false,
    mel_floor_add: bool = false,            // the floor added before the log, not a clamp (lfm2a)
    sscp_conv_0_w: ggml::Tensor, sscp_conv_0_b: ggml::Tensor, sscp_norm_0_w: ggml::Tensor,   // gemma4a's
    sscp_conv_1_w: ggml::Tensor, sscp_conv_1_b: ggml::Tensor, sscp_norm_1_w: ggml::Tensor,   // subsampling,
    sscp_inp_proj_w: ggml::Tensor, sscp_inp_proj_b: ggml::Tensor,   // its projection and the encoder's
    audio_out_proj_w: ggml::Tensor, audio_out_proj_b: ggml::Tensor,
    conv2d_1_w: ggml::Tensor, conv2d_1_b: ggml::Tensor,   // qwen3a's three convolutions and the
    conv2d_2_w: ggml::Tensor, conv2d_2_b: ggml::Tensor,   // projection of their features
    conv2d_3_w: ggml::Tensor, conv2d_3_b: ggml::Tensor,
    conv_out_w: ggml::Tensor,
    layers: ClipLayer[>..],
}

// projector_type_from_string; qwen2.5o: the vision side of Qwen2.5-Omni (the legacy name)
fn projector_of(name: const u8[:]) -> Projector {
    if name == "gemma3" { return Projector.Gemma3; }
    if name == "gemma4v" { return Projector.Gemma4v; }
    if name == "mlp" { return Projector.Mlp; }
    if name == "ldp" { return Projector.Ldp; }
    if name == "ldpv2" { return Projector.Ldpv2; }
    if name == "adapter" { return Projector.GlmEdge; }
    if name == "janus_pro" { return Projector.JanusPro; }
    if name == "resampler" { return Projector.Minicpmv; }
    if name == "minicpmv4_6" { return Projector.Minicpmv46; }
    if name == "idefics3" { return Projector.Idefics3; }
    if name == "internvl" { return Projector.Internvl; }
    if name == "lfm2" { return Projector.Lfm2; }
    if name == "lightonocr" { return Projector.Lightonocr; }
    if name == "dots_ocr" { return Projector.DotsOcr; }
    if name == "paddleocr" { return Projector.Paddleocr; }
    if name == "glm4v" { return Projector.Glm4v; }
    if name == "magevl" { return Projector.Magevl; }
    if name == "youtuvl" { return Projector.Youtuvl; }
    if name == "deepseekocr" { return Projector.DeepseekOcr; }
    if name == "hunyuanvl" { return Projector.HunyuanVl; }
    if name == "qwen2vl_merger" { return Projector.Qwen2vl; }
    if name == "qwen2.5vl_merger" || name == "qwen2.5o" { return Projector.Qwen25vl; }
    if name == "qwen3vl_merger" { return Projector.Qwen3vl; }
    if name == "qwen2a" { return Projector.Qwen2a; }
    if name == "gemma4a" { return Projector.Gemma4a; }
    if name == "qwen3a" { return Projector.Qwen3a; }
    if name == "ultravox" { return Projector.Ultravox; }
    if name == "voxtral" { return Projector.Voxtral; }
    if name == "glma" { return Projector.Glma; }
    if name == "higgs_audio" { return Projector.HiggsAudio; }
    if name == "lfm2a" { return Projector.Lfm2a; }
    if name == "cohere_asr_v2" { return Projector.CohereAsrV2; }
    if name == "lfm3vl" { return Projector.Lfm3vl; }
    if name == "lfm3a" { return Projector.Lfm3a; }
    if name == "qwen3tts_spkenc" { return Projector.Qwen3ttsSpkenc; }
    return Projector.Unknown;
}

// An array of integers (get_arr_int), empty if the key is absent.
fn key_arr_int(c: Clip&, key: const u8[:], out: i64[>..]&) {
    out.clear();
    let id = gguf::find_key(c.meta, key);
    guard id >= 0 else { return; }
    let t = gguf::get_arr_type(c.meta, id);
    guard t == gguf::INT32 || t == gguf::UINT32 else { abort(str("mmproj: ", key, " is not an array of 32-bit integers")); }
    let n = gguf::get_arr_n(c.meta, id);
    let b = ffi::bytes(gguf::get_arr_data(c.meta, id), n * 4);
    for i in n {
        if t == gguf::INT32 { let v, _ = binary::read_i32le(b, i * 4); out.push(v); }
        else { let v, _ = binary::read_u32le(b, i * 4); out.push(v); }
    }
}

fn key_u32(c: Clip&, key: const u8[:], required: bool = true) -> i64 {
    let id = gguf::find_key(c.meta, key);
    if id < 0 {
        if required { abort(str("mmproj: key not found: ", key)); }
        return 0;
    }
    return gguf::get_val_u32(c.meta, id);
}

fn key_f32(c: Clip&, key: const u8[:]) -> f32 {
    let id = gguf::find_key(c.meta, key);
    guard id >= 0 else { abort(str("mmproj: key not found: ", key)); }
    return gguf::get_val_f32(c.meta, id);
}

fn key_bool(c: Clip&, key: const u8[:]) -> bool {
    let id = gguf::find_key(c.meta, key);
    return id >= 0 && gguf::get_val_bool(c.meta, id);
}

fn key_f32x3(c: Clip&, key: const u8[:], out: f32[..3]&) {
    let id = gguf::find_key(c.meta, key);
    guard id >= 0 && gguf::get_arr_n(c.meta, id) >= 3 else { abort(str("mmproj: ", key, " must have at least 3 elements")); }
    var v: f32[>..] = [];
    v.resize(3, 0.0);
    gguf::get_arr_f32(c.meta, id, v[..]);
    out.clear();
    for x in v { out.push(x); }
}

fn get_tensor(c: Clip&, name: const u8[:], required: bool = false) -> ggml::Tensor {
    let t = ggml::get_tensor(c.ctx, name);
    if t.p == 0 && required { abort(str("mmproj: missing tensor '", name, "'")); }
    // measuring: the weights an encoder takes, each once (mtmd_model's mem_weights)
    // (the host tables llama.cpp reads with get_vector are not weights)
    if clip_track && t.p != 0 && !contains(clip_tracked, t.p) && name != "a.mel_filters" && name != "a.window" && name != "a.spk.head.sil_emb" {
        clip_tracked.push(t.p);
        clip_tracked_bytes += ggml::nbytes(t);
    }
    return t;
}

var clip_track = false;
var clip_tracked: i64[>..] = [];
var clip_tracked_bytes: i64 = 0;

fn layer_tensor(c: Clip&, il: i64, name: const u8[:], suffix: const u8[:], required: bool = false) -> ggml::Tensor {
    return get_tensor(c, str(if c.audio { "a" } else { "v" }, ".blk.", il, ".", name, ".", suffix), required);
}

// Loads an mmproj file's vision encoder (mtmd_model_load). With use_gpu
// (--mmproj-offload), on the first GPU or, with none, integrated GPU, as
// mtmd_select_device picks it (mtmd_backends).
fn load_clip(c: Clip&, path: const u8[:], n_threads: i32, use_gpu: bool) {
    load_clip_reporting(c, path, n_threads, use_gpu, gguf::no_progress);
}

// As load_clip, with Progress(the share of the weights read) as they are
// read (mtmd_context_params' progress_callback).
fn load_clip_reporting<Progress: fn(f32)>(c: Clip&, path: const u8[:], n_threads: i32, use_gpu: bool) {
    c.ctx = ggml::Ctx { p: 0 };
    c.meta = gguf::init_with_tensors(path, true, c.ctx);
    guard c.meta.p != 0 else { abort(str("failed to load the mmproj ", path)); }
    c.n_threads = n_threads;
    if !key_bool(c, "clip.has_vision_encoder") {
        // the weights of an audio encoder alone, which load_audio takes
        c.proj = Projector.Unknown;
        load_weights(c, path, use_gpu, Progress);
        return;
    }
    var proj_name: u8[>..] = [];
    var id = gguf::find_key(c.meta, "clip.projector_type");
    if id < 0 { id = gguf::find_key(c.meta, "clip.vision.projector_type"); }
    if id >= 0 { gguf::get_val_str(c.meta, id, proj_name); }
    c.proj = projector_of(proj_name);
    guard c.proj != Projector.Unknown else { abort(str("mmproj: projector type '", proj_name, "' is not ported yet")); }

    c.n_embd = key_u32(c, "clip.vision.embedding_length");
    c.n_head = key_u32(c, "clip.vision.attention.head_count");
    c.n_ff = key_u32(c, "clip.vision.feed_forward_length");
    c.n_layer = key_u32(c, "clip.vision.block_count");
    c.projection_dim = key_u32(c, "clip.vision.projection_dim");
    c.eps = key_f32(c, "clip.vision.attention.layer_norm_epsilon");
    c.image_size = key_u32(c, "clip.vision.image_size");
    c.patch_size = key_u32(c, "clip.vision.patch_size");
    c.ffn_op = if key_bool(c, "clip.use_gelu") { Ffn.Gelu } else if key_bool(c, "clip.use_silu") { Ffn.Silu } else { Ffn.GeluQuick };
    key_f32x3(c, "clip.vision.image_mean", c.image_mean);
    key_f32x3(c, "clip.vision.image_std", c.image_std);
    let merge = key_u32(c, "clip.vision.projector.scale_factor", false);
    key_arr_int(c, "clip.vision.image_grid_pinpoints", pinpoints);
    guard pinpoints.len % 2 == 0 else { abort(str("load_hparams: image_grid_pinpoints must have an even number of elements, got ", pinpoints.len)); }
    key_arr_int(c, "clip.vision.feature_layer", feature_layers);
    match c.proj {
        Gemma3 => {
            c.n_merge = if merge > 0 { merge } else { 4 };
            c.resize_algo = Resize.Bilinear;
        },
        Qwen2vl, Qwen25vl, Qwen3vl => load_hparams_qwen_vl(c),
        Internvl => {
            // llava-uhd's slicing over the tiles' sizes (older files have no bounds)
            c.n_merge = merge;
            c.resize_algo = Resize.Bicubic;
            var min_tiles = key_u32(c, "clip.vision.preproc_min_tiles", false);
            var max_tiles = key_u32(c, "clip.vision.preproc_max_tiles", false);
            if gguf::find_key(c.meta, "clip.vision.preproc_min_tiles") < 0 { min_tiles = 1; }
            if gguf::find_key(c.meta, "clip.vision.preproc_max_tiles") < 0 { max_tiles = 12; }
            guard min_tiles <= max_tiles else { abort("load_hparams: preproc_min_tiles > preproc_max_tiles"); }
            c.min_tiles = min_tiles;
            c.max_tiles = max_tiles;
        },
        Lfm2 => load_hparams_lfm2(c, merge),
        Lfm3vl => load_hparams_lfm3vl(c),
        Minicpmv46 => {
            // MiniCPM-V 4.6's merger: the ViT merger's 2x2 and the final 2x2 (4), or
            // the final alone (2); llava-uhd's slicing without padding; the ViT
            // merger after the layer of wa_layer_indexes' first
            c.n_merge = if gguf::find_key(c.meta, "clip.vision.projector.scale_factor") >= 0 { merge } else { 4 };
            guard c.n_merge == 2 || c.n_merge == 4 else { abort("minicpmv4_6: the merge must be 2 or 4"); }
            c.resize_algo = Resize.Bicubic;
            var wa: i64[>..] = [];
            key_arr_int(c, "clip.vision.wa_layer_indexes", wa);
            mcv46_insert = 0;
            if wa.len > 0 {
                guard wa[0] >= 0 && wa[0] < c.n_layer else { abort(str("load_hparams: layer index ", wa[0], " is out of range (n_layer: ", c.n_layer, ")")); }
                mcv46_insert = wa[0];
            }
        },
        Minicpmv => {
            // llava-uhd's own slicing (no pinpoints): the overview resized bicubic, the
            // refined image padded on black; the queries by version unless the file says
            c.n_merge = 1;
            c.resize_algo = Resize.Bicubic;
            c.max_slice_nums = key_u32(c, "clip.vision.max_slice_nums", false);
            let vid = gguf::find_key(c.meta, "clip.minicpmv_version");
            c.minicpmv_version = if vid >= 0 { gguf::get_val_i32(c.meta, vid) as i64 } else { 0 };
            if c.minicpmv_version == 0 { c.minicpmv_version = 2; }
            guard c.minicpmv_version >= 2 && c.minicpmv_version <= 6 else { abort(str("unsupported minicpmv version: ", c.minicpmv_version)); }
            c.minicpmv_query_num = key_u32(c, "clip.minicpmv_query_num", false);
            if c.minicpmv_query_num <= 0 { c.minicpmv_query_num = if c.minicpmv_version == 2 { 96 } else { 64 }; }
        },
        Mlp => {
            // llava-uhd over the pinpoints, if any: the overview resized bicubic, the
            // refined image padded on black
            c.n_merge = 1;
            c.resize_algo = Resize.Bicubic;
        },
        Ldp, Ldpv2 => {
            // MobileVLM, V2: no pinpoints, the image resized bicubic and padded with llava's gray
            c.n_merge = 1;
            c.resize_algo = Resize.Bicubic;
        },
        GlmEdge => {
            // glm-edge-v: the image resized bicubic and padded on black
            c.n_merge = 1;
            c.resize_algo = Resize.Bicubic;
        },
        JanusPro => {
            // Janus-Pro: the image resized bicubic and padded with gray (127)
            c.n_merge = 1;
            c.resize_algo = Resize.Bicubic;
        },
        Gemma4v => {
            // resized bicubic, not padded, to smart_resize's size (std::round), 70 to
            // 1120 tokens, at most 280 (the HF processor's max_soft_tokens)
            c.n_merge = 3;
            if gguf::find_key(c.meta, "clip.vision.projector.scale_factor") >= 0 { c.n_merge = merge; }
            c.resize_algo = Resize.Bicubic;
            c.ffn_op = Ffn.Gelu;
            let area = c.patch_size * c.patch_size * c.n_merge * c.n_merge;
            c.image_min_pixels = 70 * area;
            c.image_max_pixels = 1120 * area;
            if c.image_max_pixels > 280 * area { c.image_max_pixels = 280 * area; }
            c.image_min_pixels = min(c.image_min_pixels, c.image_max_pixels);
        },
        HunyuanVl => {
            // resized lanczos, not padded, to smart_resize's size (std::round), 256 to
            // 16384 tokens unless the file says, at most 46 x 46 x 4 patches
            c.n_merge = 2;
            if gguf::find_key(c.meta, "clip.vision.spatial_merge_size") >= 0 { c.n_merge = key_u32(c, "clip.vision.spatial_merge_size"); }
            c.resize_algo = Resize.Lanczos;
            c.ffn_op = Ffn.Gelu;
            let area = c.patch_size * c.patch_size * c.n_merge * c.n_merge;
            c.image_min_pixels = 256 * area;
            c.image_max_pixels = 16384 * area;
            if gguf::find_key(c.meta, "clip.vision.image_min_pixels") >= 0 { c.image_min_pixels = key_u32(c, "clip.vision.image_min_pixels"); }
            if gguf::find_key(c.meta, "clip.vision.image_max_pixels") >= 0 { c.image_max_pixels = key_u32(c, "clip.vision.image_max_pixels"); }
            let n_max = 46 * 46 * 4 / (c.n_merge * c.n_merge);
            if c.image_max_pixels <= 0 || c.image_max_pixels > n_max * area { c.image_max_pixels = n_max * area; }
            c.image_min_pixels = min(c.image_min_pixels, c.image_max_pixels);
        },
        DotsOcr => {
            // resized bicubic, not padded, to smart_resize's size with Python's
            // rounding, within the file's bounds and at most 46 x 46 tokens
            // (set_default_max_tokens)
            c.n_merge = key_u32(c, "clip.vision.projector.scale_factor");
            c.resize_algo = Resize.Bicubic;
            c.image_min_pixels = key_u32(c, "clip.vision.image_min_pixels");
            c.image_max_pixels = key_u32(c, "clip.vision.image_max_pixels");
            let area = c.patch_size * c.patch_size * c.n_merge * c.n_merge;
            if c.image_max_pixels <= 0 || c.image_max_pixels > 46 * 46 * area { c.image_max_pixels = 46 * 46 * area; }
            c.image_min_pixels = min(c.image_min_pixels, c.image_max_pixels);
        },
        Paddleocr => {
            // resized bicubic into smart_resize's size (std::round), padded
            // (PAD_CEIL), within the file's bounds and at most 46 x 46 x 4
            // patches (set_default_max_patches)
            c.n_merge = 2;
            c.resize_algo = Resize.Bicubic;
            c.image_min_pixels = key_u32(c, "clip.vision.image_min_pixels");
            c.image_max_pixels = key_u32(c, "clip.vision.image_max_pixels");
            let area = c.patch_size * c.patch_size * c.n_merge * c.n_merge;
            let n_max = 46 * 46 * 4 / (c.n_merge * c.n_merge);
            if c.image_max_pixels <= 0 || c.image_max_pixels > n_max * area { c.image_max_pixels = n_max * area; }
            c.image_min_pixels = min(c.image_min_pixels, c.image_max_pixels);
        },
        DeepseekOcr => {
            // 16-pixel patches of a 1024-pixel overview padded gray (PAD_NEAREST),
            // rows of 2 to 9 tiles of 640 unless the file says; SAM's size and
            // windows from the file, the ViT's norms at 1e-5
            c.patch_size = 16;
            c.image_size = 1024;
            c.resize_algo = Resize.Bicubic;
            c.ffn_op = Ffn.GeluQuick;
            c.sam_n_layer = key_u32(c, "clip.vision.sam.block_count");
            c.sam_n_head = key_u32(c, "clip.vision.sam.head_count");
            c.sam_n_embd = key_u32(c, "clip.vision.sam.embedding_length");
            c.attn_window = key_u32(c, "clip.vision.window_size");
            c.min_tiles = 2;
            c.max_tiles = 9;
            c.tile_size = 640;
            c.eps = 1e-5;
            if gguf::find_key(c.meta, "clip.vision.preproc_min_tiles") >= 0 { c.min_tiles = key_u32(c, "clip.vision.preproc_min_tiles"); }
            if gguf::find_key(c.meta, "clip.vision.preproc_max_tiles") >= 0 { c.max_tiles = key_u32(c, "clip.vision.preproc_max_tiles"); }
            guard c.min_tiles >= 0 && c.min_tiles <= c.max_tiles && c.max_tiles <= 256 else {
                abort(str("load_hparams: invalid preproc tiles (min=", c.min_tiles, " max=", c.max_tiles, "), expected 0 <= min <= max <= 256"));
            }
        },
        Youtuvl => {
            // resized bilinear, not padded, scaled down by 0.02 until it fits
            // (aligned up), 1 to 2116 tokens (set_limit_image_tokens,
            // set_default_max_patches); windows of the file's size
            c.n_merge = 2;
            if gguf::find_key(c.meta, "clip.vision.spatial_merge_size") >= 0 { c.n_merge = key_u32(c, "clip.vision.spatial_merge_size"); }
            c.resize_algo = Resize.Bilinear;
            c.attn_window = key_u32(c, "clip.vision.window_size");
            let area = c.patch_size * c.patch_size * c.n_merge * c.n_merge;
            c.image_min_pixels = area;
            c.image_max_pixels = 46 * 46 * 4 / (c.n_merge * c.n_merge) * area;
        },
        Magevl => {
            // resized bicubic, not padded, to smart_resize's size with Python's
            // rounding, within the file's bounds and at most 46 x 46 tokens
            // (set_default_max_tokens)
            c.n_merge = key_u32(c, "clip.vision.spatial_merge_size");
            c.resize_algo = Resize.Bicubic;
            c.ffn_op = Ffn.GeluErf;
            c.image_min_pixels = key_u32(c, "clip.vision.image_min_pixels");
            c.image_max_pixels = key_u32(c, "clip.vision.image_max_pixels");
            let area = c.patch_size * c.patch_size * c.n_merge * c.n_merge;
            if c.image_max_pixels <= 0 || c.image_max_pixels > 46 * 46 * area { c.image_max_pixels = 46 * 46 * area; }
            c.image_min_pixels = min(c.image_min_pixels, c.image_max_pixels);
        },
        Glm4v => {
            // resized bicubic into smart_resize's size (std::round), padded
            // (PAD_CEIL), 8 to 4096 tokens, at most 46 x 46 (set_limit_image_tokens,
            // set_default_max_tokens)
            c.n_merge = 2;
            if gguf::find_key(c.meta, "clip.vision.spatial_merge_size") >= 0 { c.n_merge = key_u32(c, "clip.vision.spatial_merge_size"); }
            c.resize_algo = Resize.Bicubic;
            let area = c.patch_size * c.patch_size * c.n_merge * c.n_merge;
            c.image_min_pixels = 8 * area;
            c.image_max_pixels = 46 * 46 * area;
        },
        Lightonocr => {
            // resized bicubic, padded, to its longest edge (image_size unless the file says)
            // and to at most 46 x 46 x 4 patches (set_default_max_patches)
            c.n_merge = 1;
            let sm = key_u32(c, "clip.vision.spatial_merge_size", false);
            if gguf::find_key(c.meta, "clip.vision.spatial_merge_size") >= 0 { c.n_merge = sm; }
            c.resize_algo = Resize.Bicubic;
            c.image_longest_edge = c.image_size;
            if gguf::find_key(c.meta, "clip.vision.preproc_image_size") >= 0 { c.image_longest_edge = key_u32(c, "clip.vision.preproc_image_size"); }
            let m = max(1, c.n_merge);
            c.image_max_pixels = (46 * 46 * 4 / (m * m)) * c.patch_size * c.patch_size * m * m;
            c.image_min_pixels = 0;
        },
        _ => {
            c.n_merge = merge;
            c.resize_algo = Resize.Lanczos;
            c.image_longest_edge = key_u32(c, "clip.vision.preproc_image_size", false);
        },
    }

    c.pre_ln_w = get_tensor(c, "v.pre_ln.weight");
    c.pre_ln_b = get_tensor(c, "v.pre_ln.bias");
    c.post_ln_w = get_tensor(c, "v.post_ln.weight");
    c.post_ln_b = get_tensor(c, "v.post_ln.bias");
    c.patch_bias = get_tensor(c, "v.patch_embd.bias");
    c.patch_embd = get_tensor(c, "v.patch_embd.weight", true);
    c.patch_embd_1 = get_tensor(c, "v.patch_embd.weight.1");
    c.pos_embd = get_tensor(c, "v.position_embd.weight");
    c.class_embd = get_tensor(c, "v.class_embd");
    c.norm_embd_w = get_tensor(c, "v.norm_embd.weight");
    c.norm_embd_b = get_tensor(c, "v.norm_embd.bias");
    c.layers.clear();
    for il in c.n_layer {
        var ly = ClipLayer {
            q_w: layer_tensor(c, il, "attn_q", "weight"), q_b: layer_tensor(c, il, "attn_q", "bias"),
            k_w: layer_tensor(c, il, "attn_k", "weight"), k_b: layer_tensor(c, il, "attn_k", "bias"),
            v_w: layer_tensor(c, il, "attn_v", "weight"), v_b: layer_tensor(c, il, "attn_v", "bias"),
            o_w: layer_tensor(c, il, "attn_out", "weight", c.proj != Projector.Lfm3vl), o_b: layer_tensor(c, il, "attn_out", "bias"),
            ln_1_w: layer_tensor(c, il, "ln1", "weight"), ln_1_b: layer_tensor(c, il, "ln1", "bias"),
            ln_2_w: layer_tensor(c, il, "ln2", "weight"), ln_2_b: layer_tensor(c, il, "ln2", "bias"),
            ff_up_w: layer_tensor(c, il, "ffn_up", "weight", true), ff_up_b: layer_tensor(c, il, "ffn_up", "bias"),
            ff_gate_w: layer_tensor(c, il, "ffn_gate", "weight"), ff_gate_b: layer_tensor(c, il, "ffn_gate", "bias"),
            ff_down_w: layer_tensor(c, il, "ffn_down", "weight", true), ff_down_b: layer_tensor(c, il, "ffn_down", "bias"),
            qkv_w: layer_tensor(c, il, "attn_qkv", "weight"), qkv_b: layer_tensor(c, il, "attn_qkv", "bias"),
            ds_norm_w: get_tensor(c, str("v.deepstack.", il, ".norm.weight")), ds_norm_b: get_tensor(c, str("v.deepstack.", il, ".norm.bias")),
            ds_fc1_w: get_tensor(c, str("v.deepstack.", il, ".fc1.weight")), ds_fc1_b: get_tensor(c, str("v.deepstack.", il, ".fc1.bias")),
            ds_fc2_w: get_tensor(c, str("v.deepstack.", il, ".fc2.weight")), ds_fc2_b: get_tensor(c, str("v.deepstack.", il, ".fc2.bias")),
            ls_1_w: layer_tensor(c, il, "ls1", "weight"), ls_2_w: layer_tensor(c, il, "ls2", "weight"),
            q_norm_w: layer_tensor(c, il, "attn_q_norm", "weight"), k_norm_w: layer_tensor(c, il, "attn_k_norm", "weight"),
            attn_post_norm_w: layer_tensor(c, il, "attn_post_norm", "weight"), ff_post_norm_w: layer_tensor(c, il, "ffn_post_norm", "weight"),
        };
        let fused = (c.proj == Projector.Qwen3vl || c.proj == Projector.DotsOcr || c.proj == Projector.Glm4v || c.proj == Projector.Magevl || c.proj == Projector.DeepseekOcr) && ly.qkv_w.p != 0;
        // lfm3vl's conv blocks have no attention
        let conv = c.proj == Projector.Lfm3vl && layer_tensor(c, il, "conv2d_in_proj", "weight").p != 0;
        guard conv || fused || (ly.q_w.p != 0 && ly.k_w.p != 0 && ly.v_w.p != 0) else { abort("mmproj: a fused QKV is not ported yet"); }
        if ly.ds_fc1_w.p != 0 { c.n_deepstack++; }
        // old conversions named up and down the other way round (is_ffn_swapped's projectors)
        let legacy = match c.proj { Mlp, Ldp, Ldpv2, GlmEdge, Minicpmv46, Qwen2vl, Qwen25vl, Gemma3, Idefics3, Minicpmv => true, _ => false };
        if legacy && ggml::ne(ly.ff_down_w, 0) == c.n_embd {
            let t = ly.ff_up_w;
            ly.ff_up_w = ly.ff_down_w;
            ly.ff_down_w = t;
            let b = ly.ff_up_b;
            ly.ff_up_b = ly.ff_down_b;
            ly.ff_down_b = b;
        }
        c.layers.push(ly);
    }
    match c.proj {
        Idefics3 => { c.mm_fc_w = get_tensor(c, "mm.model.fc.weight", true); },
        Gemma3 => {
            c.mm_input_proj_w = get_tensor(c, "mm.input_projection.weight", true);
            c.mm_soft_emb_norm_w = get_tensor(c, "mm.soft_emb_norm.weight", true);
        },
        Minicpmv => {
            c.rs_query = get_tensor(c, "resampler.query", true);
            c.mm_model_proj = get_tensor(c, "resampler.proj.weight", true);
            c.rs_kv = get_tensor(c, "resampler.kv.weight", true);
            c.rs_q_w = get_tensor(c, "resampler.attn.q.weight", true);
            c.rs_k_w = get_tensor(c, "resampler.attn.k.weight", true);
            c.rs_v_w = get_tensor(c, "resampler.attn.v.weight", true);
            c.rs_q_b = get_tensor(c, "resampler.attn.q.bias", true);
            c.rs_k_b = get_tensor(c, "resampler.attn.k.bias", true);
            c.rs_v_b = get_tensor(c, "resampler.attn.v.bias", true);
            c.rs_o_w = get_tensor(c, "resampler.attn.out.weight", true);
            c.rs_o_b = get_tensor(c, "resampler.attn.out.bias", true);
            c.rs_ln_q_w = get_tensor(c, "resampler.ln_q.weight", true);
            c.rs_ln_q_b = get_tensor(c, "resampler.ln_q.bias", true);
            c.rs_ln_kv_w = get_tensor(c, "resampler.ln_kv.weight", true);
            c.rs_ln_kv_b = get_tensor(c, "resampler.ln_kv.bias", true);
            c.rs_ln_post_w = get_tensor(c, "resampler.ln_post.weight", true);
            c.rs_ln_post_b = get_tensor(c, "resampler.ln_post.bias", true);
        },
        Mlp => {
            c.mm_0_w = get_tensor(c, "mm.0.weight", true);
            c.mm_0_b = get_tensor(c, "mm.0.bias", true);
            c.mm_2_w = get_tensor(c, "mm.2.weight", true);
            c.mm_2_b = get_tensor(c, "mm.2.bias", true);
        },
        Minicpmv46 => {
            let merger = c.n_merge == 4;
            fn t(name: const u8[:], required: bool = true) -> ggml::Tensor { get_tensor(c, str("v.vit_merger.", name), merger && required) }
            mcv46_attn = ClipLayer { .. };
            mcv46_attn.ln_1_w = t("ln1.weight");
            mcv46_attn.ln_1_b = t("ln1.bias");
            mcv46_attn.q_w = t("attn_q.weight");
            mcv46_attn.q_b = t("attn_q.bias", false);
            mcv46_attn.k_w = t("attn_k.weight");
            mcv46_attn.k_b = t("attn_k.bias", false);
            mcv46_attn.v_w = t("attn_v.weight");
            mcv46_attn.v_b = t("attn_v.bias", false);
            mcv46_attn.o_w = t("attn_out.weight");
            mcv46_attn.o_b = t("attn_out.bias", false);
            mcv46_ds = ClipLayer { .. };
            mcv46_ds.ln_1_w = t("ds_ln.weight");
            mcv46_ds.ln_1_b = t("ds_ln.bias");
            mcv46_ds.ff_up_w = t("ds_ffn_up.weight");
            mcv46_ds.ff_up_b = t("ds_ffn_up.bias", false);
            mcv46_ds.ff_down_w = t("ds_ffn_down.weight");
            mcv46_ds.ff_down_b = t("ds_ffn_down.bias", false);
            c.mm_input_norm_w = get_tensor(c, "mm.input_norm.weight", true);
            c.mm_input_norm_b = get_tensor(c, "mm.input_norm.bias");
            c.mm_1_w = get_tensor(c, "mm.up.weight", true);
            c.mm_1_b = get_tensor(c, "mm.up.bias");
            c.mm_2_w = get_tensor(c, "mm.down.weight", true);
            c.mm_2_b = get_tensor(c, "mm.down.bias");
        },
        JanusPro => {
            c.mm_0_w = get_tensor(c, "mm.0.weight", true);
            c.mm_0_b = get_tensor(c, "mm.0.bias", true);
            c.mm_1_w = get_tensor(c, "mm.1.weight", true);
            c.mm_1_b = get_tensor(c, "mm.1.bias", true);
        },
        GlmEdge => {
            c.mm_adapter_conv_w = get_tensor(c, "adapter.conv.weight", true);
            c.mm_adapter_conv_b = get_tensor(c, "adapter.conv.bias", true);
            c.mm_0_w = get_tensor(c, "adapter.linear.linear.weight", true);
            c.mm_input_norm_w = get_tensor(c, "adapter.linear.norm1.weight", true);
            c.mm_input_norm_b = get_tensor(c, "adapter.linear.norm1.bias", true);
            c.mm_1_w = get_tensor(c, "adapter.linear.dense_h_to_4h.weight", true);
            c.mm_2_w = get_tensor(c, "adapter.linear.gate.weight", true);
            c.mm_3_w = get_tensor(c, "adapter.linear.dense_4h_to_h.weight", true);
            c.mm_img_begin = get_tensor(c, "adapter.boi", true);
            c.mm_img_end = get_tensor(c, "adapter.eoi", true);
        },
        Ldp => {
            c.mm_1_w = get_tensor(c, "mm.model.mlp.1.weight", true);
            c.mm_1_b = get_tensor(c, "mm.model.mlp.1.bias", true);
            c.mm_3_w = get_tensor(c, "mm.model.mlp.3.weight", true);
            c.mm_3_b = get_tensor(c, "mm.model.mlp.3.bias", true);
            ldp_blocks.clear();
            for k in 2 {
                fn t(name: const u8[:]) -> ggml::Tensor { get_tensor(c, str("mm.model.mb_block.", k + 1, ".block.", name), true) }
                ldp_blocks.push(LdpBlock { dw_w: t("0.0.weight"), ln0_w: t("0.1.weight"), ln0_b: t("0.1.bias"),
                                           fc1_w: t("1.fc1.weight"), fc1_b: t("1.fc1.bias"), fc2_w: t("1.fc2.weight"),
                                           fc2_b: t("1.fc2.bias"), pw_w: t("2.0.weight"), ln2_w: t("2.1.weight"), ln2_b: t("2.1.bias") });
            }
        },
        Ldpv2 => {
            c.mm_0_w = get_tensor(c, "mm.model.mlp.0.weight", true);
            c.mm_0_b = get_tensor(c, "mm.model.mlp.0.bias", true);
            c.mm_2_w = get_tensor(c, "mm.model.mlp.2.weight", true);
            c.mm_2_b = get_tensor(c, "mm.model.mlp.2.bias", true);
            c.mm_peg_w = get_tensor(c, "mm.model.peg.0.weight", true);
            c.mm_peg_b = get_tensor(c, "mm.model.peg.0.bias", true);
        },
        Gemma4v => {
            c.mm_input_proj_w = get_tensor(c, "mm.input_projection.weight", true);
            c.std_bias = get_tensor(c, "v.std_bias");
            c.std_scale = get_tensor(c, "v.std_scale");
        },
        HunyuanVl => {
            c.mm_0_w = get_tensor(c, "mm.0.weight", true);
            c.mm_0_b = get_tensor(c, "mm.0.bias", true);
            c.mm_1_w = get_tensor(c, "mm.2.weight", true);
            c.mm_1_b = get_tensor(c, "mm.2.bias", true);
            c.mm_model_proj = get_tensor(c, "mm.model.fc.weight", true);
            c.mm_model_proj_b = get_tensor(c, "mm.model.fc.bias", true);
            c.mm_pre_norm_w = get_tensor(c, "mm.pre_norm.weight", true);
            c.mm_post_norm_w = get_tensor(c, "mm.post_norm.weight", true);
            c.mm_img_begin = get_tensor(c, "mm.image_begin", true);
            c.mm_img_end = get_tensor(c, "mm.image_end", true);
            c.image_newline = get_tensor(c, "v.image_newline", true);
            // the learned positions are resampled on the host
            guard c.pos_embd.p != 0 && ggml::tensor_type(c.pos_embd) == ggml::TYPE_F32 && ggml::ne(c.pos_embd, 0) == c.n_embd else {
                abort("load_tensors: HunyuanVL requires a 2D F32 v.position_embd.weight");
            }
        },
        DotsOcr => {
            c.mm_0_w = get_tensor(c, "mm.0.weight", true);
            c.mm_0_b = get_tensor(c, "mm.0.bias", true);
            c.mm_2_w = get_tensor(c, "mm.2.weight", true);
            c.mm_2_b = get_tensor(c, "mm.2.bias", true);
            c.mm_input_norm_w = get_tensor(c, "mm.input_norm.weight", true);
            c.mm_input_norm_b = get_tensor(c, "mm.input_norm.bias", true);
            // post_trunk_norm: after all the ViT's blocks, before the merger
            c.post_ln_w = get_tensor(c, "mm.post_norm.weight", true);
        },
        Paddleocr => {
            c.mm_input_norm_w = get_tensor(c, "mm.input_norm.weight", true);
            c.mm_input_norm_b = get_tensor(c, "mm.input_norm.bias", true);
            c.mm_1_w = get_tensor(c, "mm.1.weight", true);
            c.mm_1_b = get_tensor(c, "mm.1.bias", true);
            c.mm_2_w = get_tensor(c, "mm.2.weight", true);
            c.mm_2_b = get_tensor(c, "mm.2.bias", true);
        },
        DeepseekOcr => {
            c.sam_pos_embd = get_tensor(c, "v.sam.pos_embd.weight", true);
            c.sam_patch_w = get_tensor(c, "v.sam.patch_embd.weight", true);
            c.sam_patch_b = get_tensor(c, "v.sam.patch_embd.bias", true);
            sam_layers.clear();
            for il in c.sam_n_layer {
                fn t(n: const u8[:]) -> ggml::Tensor { get_tensor(c, str("v.sam.blk.", il, ".", n), true) }
                sam_layers.push(SamLayer { qkv_w: t("attn.qkv.weight"), qkv_b: t("attn.qkv.bias"), o_w: t("attn.out.weight"), o_b: t("attn.out.bias"),
                                           ln_1_w: t("pre_ln.weight"), ln_1_b: t("pre_ln.bias"), ln_2_w: t("post_ln.weight"), ln_2_b: t("post_ln.bias"),
                                           pos_h: t("attn.pos_h.weight"), pos_w: t("attn.pos_w.weight"),
                                           up_w: t("mlp.lin1.weight"), up_b: t("mlp.lin1.bias"), down_w: t("mlp.lin2.weight"), down_b: t("mlp.lin2.bias") });
            }
            c.neck_0_w = get_tensor(c, "v.sam.neck.0.weight", true);
            c.neck_1_b = get_tensor(c, "v.sam.neck.1.bias", true);
            c.neck_1_w = get_tensor(c, "v.sam.neck.1.weight", true);
            c.neck_2_w = get_tensor(c, "v.sam.neck.2.weight", true);
            c.neck_3_b = get_tensor(c, "v.sam.neck.3.bias", true);
            c.neck_3_w = get_tensor(c, "v.sam.neck.3.weight", true);
            c.net_2 = get_tensor(c, "v.sam.net_2.weight", true);
            c.net_3 = get_tensor(c, "v.sam.net_3.weight", true);
            c.image_newline = get_tensor(c, "v.image_newline");
            c.view_sep = get_tensor(c, "v.view_seperator", true);
            c.mm_fc_w = get_tensor(c, "mm.model.fc.weight", true);
            c.mm_fc_b = get_tensor(c, "mm.model.fc.bias", true);
        },
        Youtuvl => {
            c.mm_input_norm_w = get_tensor(c, "mm.input_norm.weight", true);
            c.mm_0_w = get_tensor(c, "mm.0.weight", true);
            c.mm_0_b = get_tensor(c, "mm.0.bias", true);
            c.mm_1_w = get_tensor(c, "mm.2.weight", true);
            c.mm_1_b = get_tensor(c, "mm.2.bias", true);
            var wa: i64[>..] = [];
            key_arr_int(c, "clip.vision.wa_layer_indexes", wa);
            guard gguf::find_key(c.meta, "clip.vision.wa_layer_indexes") >= 0 else { abort("load_hparams: youtuvl requires clip.vision.wa_layer_indexes"); }
            for il in wa {
                guard il >= 0 && il < c.n_layer else { abort(str("load_hparams: layer index ", il, " is out of range (n_layer: ", c.n_layer, ")")); }
                c.layers[il].full_attn = true;
            }
            c.wa_layers = wa.len > 0;
        },
        Magevl => {
            // d_head factors: the first half drives the even outputs, the second the odd ones
            c.rope_freqs = get_tensor(c, "v.rope_freqs.weight", true);
            let d_head = if c.n_head > 0 { c.n_embd / c.n_head } else { 0 };
            guard d_head > 0 && d_head * c.n_head == c.n_embd && d_head % 32 == 0 && ggml::tensor_type(c.rope_freqs) == ggml::TYPE_F32 &&
                  ggml::nelements(c.rope_freqs) == d_head else { abort("load_tensors: hparams do not match the tensor shapes"); }
            c.mm_0_w = get_tensor(c, "mm.0.weight", true);
            c.mm_0_b = get_tensor(c, "mm.0.bias", true);
            c.mm_1_w = get_tensor(c, "mm.2.weight", true);
            c.mm_1_b = get_tensor(c, "mm.2.bias", true);
        },
        Glm4v => {
            c.mm_fc_w = get_tensor(c, "mm.model.fc.weight", true);
            c.mm_ffn = ClipLayer { ff_up_w: get_tensor(c, "mm.up.weight", true), ff_up_b: get_tensor(c, "mm.up.bias"),
                                   ff_gate_w: get_tensor(c, "mm.gate.weight", true), ff_gate_b: get_tensor(c, "mm.gate.bias"),
                                   ff_down_w: get_tensor(c, "mm.down.weight", true), ff_down_b: get_tensor(c, "mm.down.bias"), .. };
            c.mm_post_norm_w = get_tensor(c, "mm.post_norm.weight", true);
            c.mm_post_norm_b = get_tensor(c, "mm.post_norm.bias");
            c.mm_patch_merger_w = get_tensor(c, "mm.patch_merger.weight", true);
            c.mm_patch_merger_b = get_tensor(c, "mm.patch_merger.bias", true);
            // GLM-4.1V's learned positions, resized bicubic, are not ported yet
            guard c.pos_embd.p == 0 else { abort("glm4v: learned position embeddings (GLM-4.1V) are not ported yet"); }
        },
        Lightonocr => {
            c.mm_1_w = get_tensor(c, "mm.1.weight", true);
            c.mm_1_b = get_tensor(c, "mm.1.bias");
            c.mm_2_w = get_tensor(c, "mm.2.weight", true);
            c.mm_2_b = get_tensor(c, "mm.2.bias");
            c.mm_input_norm_w = get_tensor(c, "mm.input_norm.weight");
            c.mm_patch_merger_w = get_tensor(c, "mm.patch_merger.weight");
        },
        Lfm3vl => load_tensors_lfm3vl(c),
        Lfm2 => {
            c.mm_input_norm_w = get_tensor(c, "mm.input_norm.weight");
            c.mm_input_norm_b = get_tensor(c, "mm.input_norm.bias");
            c.mm_1_w = get_tensor(c, "mm.1.weight", true);
            c.mm_1_b = get_tensor(c, "mm.1.bias", true);
            c.mm_2_w = get_tensor(c, "mm.2.weight", true);
            c.mm_2_b = get_tensor(c, "mm.2.bias", true);
        },
        Internvl => {
            c.mm_0_w = get_tensor(c, "mm.model.mlp.0.weight", true);
            c.mm_0_b = get_tensor(c, "mm.model.mlp.0.bias", true);
            c.mm_1_w = get_tensor(c, "mm.model.mlp.1.weight", true);
            c.mm_1_b = get_tensor(c, "mm.model.mlp.1.bias", true);
            c.mm_3_w = get_tensor(c, "mm.model.mlp.3.weight", true);
            c.mm_3_b = get_tensor(c, "mm.model.mlp.3.bias", true);
        },
        _ => {
            c.mm_0_w = get_tensor(c, "mm.0.weight", true);
            c.mm_0_b = get_tensor(c, "mm.0.bias", true);
            c.mm_1_w = get_tensor(c, "mm.2.weight", true);
            c.mm_1_b = get_tensor(c, "mm.2.bias", true);
        },
    }

    load_weights(c, path, use_gpu, Progress);
    clamps.clear();
    if c.proj == Projector.Gemma4v {
        for ly in c.layers {
            for w in [ly.q_w, ly.k_w, ly.v_w, ly.o_w, ly.ff_up_w, ly.ff_gate_w, ly.ff_down_w] { add_clamp(c, w); }
        }
        add_clamp(c, c.mm_input_proj_w);
    }
}

// The backends, the buffers and the file's weights, all of them (an audio
// encoder's too, for load_audio).
fn load_weights<Progress: fn(f32)>(c: Clip&, path: const u8[:], use_gpu: bool) {
    c.backend = ggml::backend_cpu_init();
    let dev = if use_gpu { gpu_device() } else { -1 };
    if dev >= 0 {
        // the weights in the GPU's buffer type; the graphs scheduled over the GPU
        // and the CPU, each with its default buffer type
        let d = ggml::dev_get(dev);
        c.gpu_backend = ggml::dev_init(d, 0);
        c.buf = ggml::backend_alloc_ctx_tensors_from_buft(c.ctx, ggml::dev_buffer_type(d));
        c.sched = llama::sched_new(c.gpu_backend, c.backend, ggml::dev_buffer_type(d),
                                   ggml::backend_get_default_buffer_type(c.backend), CLIP_MAX_NODES);
    } else {
        c.buf = ggml::backend_alloc_ctx_tensors(c.ctx, c.backend);
        c.galloc = ggml::gallocr_new(c.backend);
    }
    // the weights' buffer, as mtmd marks it: the scheduler runs an op where its weight is
    ggml::backend_buffer_set_usage(c.buf, 1);
    // measuring (mtmd's no_alloc): the weights allocated, not read
    if clip_track { return; }
    guard gguf::load_tensor_data_reporting(c.meta, c.ctx, path, Progress) else { abort(str("failed to read the tensors of ", path)); }
}

// The audio encoder of the mmproj v holds, if any (mtmd's ctx_a): its
// hyperparameters and tensors, whose weights v loaded; whisper's frontend.
// false when the file has none.
fn load_audio(a: Clip&, v: Clip&) -> bool {
    guard key_bool(v, "clip.has_audio_encoder") else { return false; }
    a.meta = v.meta;
    a.ctx = v.ctx;
    a.buf = v.buf;
    a.shared = true;
    a.audio = true;
    a.n_threads = v.n_threads;
    a.flash_attn = v.flash_attn;
    var proj_name: u8[>..] = [];
    var id = gguf::find_key(a.meta, "clip.audio.projector_type");
    if id < 0 { id = gguf::find_key(a.meta, "clip.projector_type"); }
    if id >= 0 { gguf::get_val_str(a.meta, id, proj_name); }
    // qwen2.5o: Qwen2.5-Omni's audio side (the legacy name)
    a.proj = if proj_name == "qwen2.5o" { Projector.Qwen2a } else { projector_of(proj_name) };
    let ported = match a.proj { Qwen2a, Gemma4a, Qwen3a, Ultravox, Voxtral, Glma, HiggsAudio, Lfm2a, CohereAsrV2, Lfm3a, Qwen3ttsSpkenc => true, _ => false };
    guard ported else {
        abort(str("mmproj: audio projector type '", proj_name, "' is not ported yet"));
    }
    a.n_embd = key_u32(a, "clip.audio.embedding_length");
    a.n_head = key_u32(a, "clip.audio.attention.head_count");
    a.n_ff = key_u32(a, "clip.audio.feed_forward_length");
    a.n_layer = key_u32(a, "clip.audio.block_count");
    a.projection_dim = key_u32(a, "clip.audio.projection_dim");
    a.eps = key_f32(a, "clip.audio.attention.layer_norm_epsilon");
    a.n_mel_bins = key_u32(a, "clip.audio.num_mel_bins");
    a.image_size = 0;
    a.patch_size = 1;
    match a.proj {
        Gemma4a => load_gemma4a(a),
        Qwen3a => load_qwen3a(a),
        Lfm2a => load_lfm2a(a),
        CohereAsrV2 => load_cohere_asr_v2(a),
        Lfm3a => load_lfm3a(a),
        Qwen3ttsSpkenc => load_qwen3tts_spkenc(a),
        _ => load_whisper(a),
    }
    // the graphs where v's run: its GPU with the CPU, or the CPU
    a.backend = ggml::backend_cpu_init();
    if v.sched.p != 0 {
        let d = ggml::dev_get(gpu_device());
        a.gpu_backend = v.gpu_backend;
        a.sched = llama::sched_new(a.gpu_backend, a.backend, ggml::dev_buffer_type(d),
                                   ggml::backend_get_default_buffer_type(a.backend), CLIP_MAX_NODES);
    } else {
        a.galloc = ggml::gallocr_new(a.backend);
    }
    return true;
}

// Whisper's encoder (Qwen2.5-Omni's audio side): its frontend, its
// convolutions and transformer.
fn load_whisper(a: Clip&) {
    load_whisper_like(a);
    a.conv1d_1_w = get_tensor(a, "a.conv1d.1.weight", true);
    a.conv1d_1_b = get_tensor(a, "a.conv1d.1.bias", true);
    a.conv1d_2_w = get_tensor(a, "a.conv1d.2.weight", true);
    a.conv1d_2_b = get_tensor(a, "a.conv1d.2.bias", true);
    match a.proj {
        Ultravox => {
            a.mm_1_w = get_tensor(a, "mm.a.mlp.1.weight", true);
            a.mm_2_w = get_tensor(a, "mm.a.mlp.2.weight", true);
            a.mm_norm_pre_w = get_tensor(a, "mm.a.norm_pre.weight", true);
            a.mm_norm_mid_w = get_tensor(a, "mm.a.norm_mid.weight", true);
        },
        Voxtral => {
            a.mm_1_w = get_tensor(a, "mm.a.mlp.1.weight", true);
            a.mm_2_w = get_tensor(a, "mm.a.mlp.2.weight", true);
        },
        HiggsAudio => {
            a.downsample_conv_w = get_tensor(a, "a.downsample.conv.weight", true);
            a.downsample_conv_b = get_tensor(a, "a.downsample.conv.bias", true);
            a.mm_1_w = get_tensor(a, "mm.a.mlp.1.weight", true);
            a.mm_1_b = get_tensor(a, "mm.a.mlp.1.bias", true);
            a.mm_2_w = get_tensor(a, "mm.a.mlp.2.weight", true);
            a.mm_2_b = get_tensor(a, "mm.a.mlp.2.bias", true);
        },
        Glma => {
            a.mm_1_w = get_tensor(a, "mm.a.mlp.1.weight", true);
            a.mm_1_b = get_tensor(a, "mm.a.mlp.1.bias", true);
            a.mm_2_w = get_tensor(a, "mm.a.mlp.2.weight", true);
            a.mm_2_b = get_tensor(a, "mm.a.mlp.2.bias", true);
            a.mm_input_norm_w = get_tensor(a, "mm.a.norm_pre.weight", true);
            a.mm_input_norm_b = get_tensor(a, "mm.a.norm_pre.bias", true);
            a.mm_img_begin = get_tensor(a, "v.boi", true);
            a.mm_img_end = get_tensor(a, "v.eoi", true);
        },
        _ => {
            a.mm_fc_w = get_tensor(a, "mm.a.fc.weight", true);
            a.mm_fc_b = get_tensor(a, "mm.a.fc.bias", true);
        },
    }
    if a.proj == Projector.Ultravox || a.proj == Projector.Voxtral || a.proj == Projector.Glma {
        a.proj_stack_factor = key_u32(a, "clip.audio.projector.stack_factor");
    }
    for ly in a.layers { guard ly.k_b.p == 0 else { abort("mmproj: whisper's attention has no K bias"); } }
}

// Qwen3-ASR's encoder: whisper's frontend and transformer after three
// strided 2D convolutions; a two-layer MLP for its projector.
fn load_qwen3a(a: Clip&) {
    load_whisper_like(a);
    a.conv2d_1_w = get_tensor(a, "a.conv2d.1.weight", true);
    a.conv2d_1_b = get_tensor(a, "a.conv2d.1.bias", true);
    a.conv2d_2_w = get_tensor(a, "a.conv2d.2.weight", true);
    a.conv2d_2_b = get_tensor(a, "a.conv2d.2.bias", true);
    a.conv2d_3_w = get_tensor(a, "a.conv2d.3.weight", true);
    a.conv2d_3_b = get_tensor(a, "a.conv2d.3.bias", true);
    a.conv_out_w = get_tensor(a, "a.conv_out.weight", true);
    a.mm_1_w = get_tensor(a, "mm.a.mlp.1.weight", true);
    a.mm_1_b = get_tensor(a, "mm.a.mlp.1.bias", true);
    a.mm_2_w = get_tensor(a, "mm.a.mlp.2.weight", true);
    a.mm_2_b = get_tensor(a, "mm.a.mlp.2.bias", true);
}

// What whisper's and Qwen3-ASR's encoders share: whisper's frontend, GELU
// (erf), the learned positions, the transformer's layers and final norm.
fn load_whisper_like(a: Clip&) {
    a.ffn_op = Ffn.GeluErf;
    a.mel_floor = 5.960464477539063e-08;
    a.audio_sample_rate = 16000;
    a.audio_n_fft = 400;
    a.audio_window_len = 400;
    a.audio_hop_len = 160;
    a.post_ln_w = get_tensor(a, "a.post_ln.weight");
    a.post_ln_b = get_tensor(a, "a.post_ln.bias");
    a.pos_embd = get_tensor(a, "a.position_embd.weight", true);
    a.layers.clear();
    for il in a.n_layer {
        let ly = ClipLayer {
            q_w: layer_tensor(a, il, "attn_q", "weight", true), q_b: layer_tensor(a, il, "attn_q", "bias", true),
            k_w: layer_tensor(a, il, "attn_k", "weight", true), k_b: layer_tensor(a, il, "attn_k", "bias"),
            v_w: layer_tensor(a, il, "attn_v", "weight", true), v_b: layer_tensor(a, il, "attn_v", "bias", true),
            o_w: layer_tensor(a, il, "attn_out", "weight", true), o_b: layer_tensor(a, il, "attn_out", "bias"),
            ln_1_w: layer_tensor(a, il, "ln1", "weight", true), ln_1_b: layer_tensor(a, il, "ln1", "bias", true),
            ln_2_w: layer_tensor(a, il, "ln2", "weight", true), ln_2_b: layer_tensor(a, il, "ln2", "bias", true),
            ff_up_w: layer_tensor(a, il, "ffn_up", "weight", true), ff_up_b: layer_tensor(a, il, "ffn_up", "bias"),
            ff_gate_w: layer_tensor(a, il, "ffn_gate", "weight"), ff_gate_b: layer_tensor(a, il, "ffn_gate", "bias"),
            ff_down_w: layer_tensor(a, il, "ffn_down", "weight", true), ff_down_b: layer_tensor(a, il, "ffn_down", "bias"),
            qkv_w: ggml::NONE, qkv_b: ggml::NONE,
            ds_norm_w: ggml::NONE, ds_norm_b: ggml::NONE, ds_fc1_w: ggml::NONE, ds_fc1_b: ggml::NONE,
            ds_fc2_w: ggml::NONE, ds_fc2_b: ggml::NONE, ls_1_w: ggml::NONE, ls_2_w: ggml::NONE,
            q_norm_w: ggml::NONE, k_norm_w: ggml::NONE, attn_post_norm_w: ggml::NONE, ff_post_norm_w: ggml::NONE,
        };
        a.layers.push(ly);
    }
}

// LFM2-Audio's conformer: NeMo's frontend (a 25 ms symmetric Hann window in
// a 512 FFT, preemphasis, the natural log of the mel power plus its floor,
// each mel normalized), the subsampling, the blocks and the adapter (a norm,
// two products with GELU between them).
fn load_lfm2a(a: Clip&) {
    a.audio_sample_rate = 16000;
    a.audio_n_fft = 512;
    a.audio_window_len = 400;
    a.audio_hop_len = 160;
    a.mel_natural_log = true;
    a.mel_floor_add = true;
    a.mel_floor = 5.960464477539063e-08;
    fn t(name: const u8[:]) -> ggml::Tensor { get_tensor(a, name, true) }
    lfm2a_front = Lfm2aFront {
        conv0_w: t("a.conv1d.0.weight"), conv0_b: t("a.conv1d.0.bias"), conv2_w: t("a.conv1d.2.weight"), conv2_b: t("a.conv1d.2.bias"),
        conv3_w: t("a.conv1d.3.weight"), conv3_b: t("a.conv1d.3.bias"), conv5_w: t("a.conv1d.5.weight"), conv5_b: t("a.conv1d.5.bias"),
        conv6_w: t("a.conv1d.6.weight"), conv6_b: t("a.conv1d.6.bias"), out_w: t("a.pre_encode.out.weight"), out_b: t("a.pre_encode.out.bias"),
    };
    a.pos_embd = t("a.position_embd.weight");
    a.mm_0_w = t("mm.a.mlp.0.weight");
    a.mm_0_b = t("mm.a.mlp.0.bias");
    a.mm_1_w = t("mm.a.mlp.1.weight");
    a.mm_1_b = t("mm.a.mlp.1.bias");
    a.mm_3_w = t("mm.a.mlp.3.weight");
    a.mm_3_b = t("mm.a.mlp.3.bias");
    lfm2a_layers.clear();
    for il in a.n_layer {
        fn l(name: const u8[:], suffix: const u8[:]) -> ggml::Tensor { layer_tensor(a, il, name, suffix, true) }
        fn lb(name: const u8[:]) -> ggml::Tensor { get_tensor(a, str("a.blk.", il, ".", name), true) }
        lfm2a_layers.push(Lfm2aLayer {
            ff_norm_w: l("ffn_norm", "weight"), ff_norm_b: l("ffn_norm", "bias"),
            ff_up_w: l("ffn_up", "weight"), ff_up_b: l("ffn_up", "bias"),
            ff_down_w: l("ffn_down", "weight"), ff_down_b: l("ffn_down", "bias"),
            ln_1_w: l("ln1", "weight"), ln_1_b: l("ln1", "bias"),
            q_w: l("attn_q", "weight"), q_b: l("attn_q", "bias"), k_w: l("attn_k", "weight"), k_b: l("attn_k", "bias"),
            v_w: l("attn_v", "weight"), v_b: l("attn_v", "bias"), o_w: l("attn_out", "weight"), o_b: l("attn_out", "bias"),
            pos_bias_u: lb("pos_bias_u"), pos_bias_v: lb("pos_bias_v"), linear_pos_w: l("linear_pos", "weight"),
            norm_conv_w: l("norm_conv", "weight"), norm_conv_b: l("norm_conv", "bias"),
            conv_pw1_w: l("conv_pw1", "weight"), conv_pw1_b: l("conv_pw1", "bias"),
            conv_dw_w: l("conv_dw", "weight"), conv_dw_b: l("conv_dw", "bias"),
            conv_norm_w: l("conv_norm", "weight"), conv_norm_b: l("conv_norm", "bias"),
            conv_pw2_w: l("conv_pw2", "weight"), conv_pw2_b: l("conv_pw2", "bias"),
            ff_norm_1_w: l("ffn_norm_1", "weight"), ff_norm_1_b: l("ffn_norm_1", "bias"),
            ff_up_1_w: l("ffn_up_1", "weight"), ff_up_1_b: l("ffn_up_1", "bias"),
            ff_down_1_w: l("ffn_down_1", "weight"), ff_down_1_b: l("ffn_down_1", "bias"),
            ln_2_w: l("ln2", "weight"), ln_2_b: l("ln2", "bias"),
        });
    }
}

// LFM3-Audio's encoder: whisper's frontend (a 400 FFT, log10 over 1e-12,
// no padding), the downsampler (lfm2a's convolutions, with SiLU), the blocks,
// each a short convolution or an attention (GQA, q and k normed, RoPE) over a
// sliding window, the final norm and the projector (a LayerNorm, two
// products with GELU between them).
// Qwen3-TTS's speaker encoder (ECAPA-TDNN): a TDNN, three SE-Res2Net blocks
// (a.blk.1..3), their outputs joined through a TDNN, attentive statistics
// pooling, the projection; its mel: 24 kHz, a 1024-point FFT, a hop of 256,
// the magnitude, the natural log over a floor of 1e-5.
struct SpkLayer {
    pw1_w: ggml::Tensor, pw1_b: ggml::Tensor, pw2_w: ggml::Tensor, pw2_b: ggml::Tensor,
    se1_w: ggml::Tensor, se1_b: ggml::Tensor, se2_w: ggml::Tensor, se2_b: ggml::Tensor,
    res2_w: ggml::Tensor[..8], res2_b: ggml::Tensor[..8],
}
var spk_layers: SpkLayer[>..] = [];
var spk_conv0_w = ggml::NONE;
var spk_conv0_b = ggml::NONE;
var spk_out_w = ggml::NONE;
var spk_out_b = ggml::NONE;
var spk_tdnn_w = ggml::NONE;
var spk_tdnn_b = ggml::NONE;
var spk_attn_w = ggml::NONE;
var spk_attn_b = ggml::NONE;
let SPK_RES2NET_SCALE = 8;
let SPK_DILATIONS: i64[3] = [2, 3, 4];

fn load_qwen3tts_spkenc(a: Clip&) {
    a.audio_sample_rate = 24000;
    a.audio_n_fft = 1024;
    a.audio_window_len = 1024;
    a.audio_hop_len = 256;
    a.mel_magnitude = true;
    a.mel_natural_log = true;
    a.mel_floor = 1e-5;
    spk_conv0_w = get_tensor(a, "a.conv1d.0.weight", true);
    spk_conv0_b = get_tensor(a, "a.conv1d.0.bias", true);
    spk_layers.clear();
    for il in a.n_layer {
        let bid = il + 1;
        fn t(name: const u8[:]) -> ggml::Tensor { get_tensor(a, str("a.blk.", bid, ".", name), true) }
        var ly = SpkLayer { pw1_w: t("conv_pw1.weight"), pw1_b: t("conv_pw1.bias"), pw2_w: t("conv_pw2.weight"), pw2_b: t("conv_pw2.bias"),
                            se1_w: t("se_conv1.weight"), se1_b: t("se_conv1.bias"), se2_w: t("se_conv2.weight"), se2_b: t("se_conv2.bias"),
                            res2_w: [], res2_b: [] };
        for i in SPK_RES2NET_SCALE - 1 {
            ly.res2_w.push(t(str("res2.", i, ".weight")));
            ly.res2_b.push(t(str("res2.", i, ".bias")));
        }
        spk_layers.push(ly);
    }
    spk_out_w = get_tensor(a, "a.conv_out.weight", true);
    spk_out_b = get_tensor(a, "a.conv_out.bias", true);
    spk_tdnn_w = get_tensor(a, "a.asp_tdnn.weight", true);
    spk_tdnn_b = get_tensor(a, "a.asp_tdnn.bias", true);
    spk_attn_w = get_tensor(a, "a.asp_attn.weight", true);
    spk_attn_b = get_tensor(a, "a.asp_attn.bias", true);
    a.mm_fc_w = get_tensor(a, "mm.a.fc.weight", true);
    a.mm_fc_b = get_tensor(a, "mm.a.fc.bias", true);
}

// A convolution of kernel K, reflect-padded to keep the length, dilated
// (conv1d_same): x [C, T] into [OC, T], the product accumulated in BF16.
fn spk_conv(ctx: ggml::Ctx, x: ggml::Tensor, w: ggml::Tensor, b: ggml::Tensor, dilation: i64) -> ggml::Tensor {
    let k = ggml::ne(w, 0);
    let ic = ggml::ne(w, 1);
    let oc = ggml::ne(w, 2);
    let npad = ((k - 1) * dilation) / 2;
    var x_t = ggml::cont(ctx, ggml::transpose(ctx, x));
    if npad > 0 { x_t = ggml::pad_reflect_1d(ctx, x_t, npad as i32, npad as i32); }
    let x4d = ggml::reshape_4d(ctx, x_t, ggml::ne(x_t, 0), ic, 1, 1);
    // im2col reads the kernel's shape alone
    let dummy = ggml::new_tensor_4d(ctx, ggml::TYPE_F32, k, ic, 1, 1);
    var col = ggml::im2col(ctx, dummy, x4d, 1, 1, 0, 0, dilation as i32, 1, false, ggml::TYPE_F32);
    let t_out = ggml::ne(col, 1);
    col = ggml::reshape_2d(ctx, col, k * ic, t_out);
    var y = ggml::mul_mat(ctx, ggml::reshape_2d(ctx, w, k * ic, oc), col);
    ggml::prec_set_acc(y, ggml::PREC_BF16);
    return ggml::add(ctx, y, ggml::reshape_2d(ctx, b, oc, 1));
}

// x [C, T]'s mean over T, [C, 1].
fn spk_mean_t(ctx: ggml::Ctx, x: ggml::Tensor) -> ggml::Tensor {
    return ggml::cont(ctx, ggml::transpose(ctx, ggml::mean(ctx, ggml::cont(ctx, ggml::transpose(ctx, x)))));
}

// An SE-Res2Net block (se_res2net_block): a TDNN, the Res2Net of dilated
// branches over 8 chunks of the channels, a TDNN, the squeeze-and-excitation
// gate, the residual.
fn spk_block(ctx: ggml::Ctx, x: ggml::Tensor, ly: SpkLayer, dilation: i64) -> ggml::Tensor {
    var h = ggml::relu(ctx, spk_conv(ctx, x, ly.pw1_w, ly.pw1_b, 1));
    let cn = ggml::ne(h, 0);
    let tn = ggml::ne(h, 1);
    let cs = cn / SPK_RES2NET_SCALE;
    var acc = ggml::NONE;
    var prev = ggml::NONE;
    for i in SPK_RES2NET_SCALE {
        let c = ggml::cont(ctx, ggml::view_2d(ctx, h, cs, tn, ggml::nb(h, 1), i * cs * ggml::nb(h, 0)));
        var y = c;
        if i > 0 {
            let inp = if i >= 2 { ggml::add(ctx, c, prev) } else { c };
            y = ggml::relu(ctx, spk_conv(ctx, inp, ly.res2_w[i - 1], ly.res2_b[i - 1], dilation));
            prev = y;
        }
        acc = if i == 0 { y } else { ggml::concat(ctx, acc, y, 0) };
    }
    h = ggml::relu(ctx, spk_conv(ctx, acc, ly.pw2_w, ly.pw2_b, 1));
    // the gate
    var g = ggml::relu(ctx, spk_conv(ctx, spk_mean_t(ctx, h), ly.se1_w, ly.se1_b, 1));
    g = ggml::sigmoid(ctx, spk_conv(ctx, g, ly.se2_w, ly.se2_b, 1));
    return ggml::add(ctx, ggml::mul(ctx, h, g), x);
}

// Attentive statistics pooling (attentive_stats_pool): x [C, T] into its
// attention-weighted mean and standard deviation, [2C, 1].
fn spk_asp(ctx: ggml::Ctx, x: ggml::Tensor) -> ggml::Tensor {
    let tn = ggml::ne(x, 1);
    let mean = spk_mean_t(ctx, x);
    let mean_rep = ggml::repeat(ctx, mean, x);
    var var0 = spk_mean_t(ctx, ggml::sqr(ctx, ggml::sub(ctx, x, mean_rep)));
    var0 = ggml::scale_bias(ctx, var0, 1.0, 1e-12);
    let std_rep = ggml::repeat(ctx, ggml::sqrt(ctx, var0), x);
    let cat = ggml::concat(ctx, ggml::concat(ctx, x, mean_rep, 0), std_rep, 0);
    var a = ggml::tanh(ctx, ggml::relu(ctx, spk_conv(ctx, cat, spk_tdnn_w, spk_tdnn_b, 1)));
    a = spk_conv(ctx, a, spk_attn_w, spk_attn_b, 1);
    let w = ggml::cont(ctx, ggml::transpose(ctx, ggml::soft_max(ctx, ggml::cont(ctx, ggml::transpose(ctx, a)))));
    // sums over T: the means times T
    var w_mean = ggml::mean(ctx, ggml::cont(ctx, ggml::transpose(ctx, ggml::mul(ctx, w, x))));
    w_mean = ggml::cont(ctx, ggml::transpose(ctx, ggml::scale(ctx, w_mean, tn as f32)));
    let dev = ggml::sub(ctx, x, ggml::repeat(ctx, w_mean, x));
    var w_var = ggml::mean(ctx, ggml::cont(ctx, ggml::transpose(ctx, ggml::mul(ctx, w, ggml::sqr(ctx, dev)))));
    w_var = ggml::cont(ctx, ggml::transpose(ctx, ggml::scale(ctx, w_var, tn as f32)));
    w_var = ggml::scale_bias(ctx, w_var, 1.0, 1e-12);
    return ggml::concat(ctx, w_mean, ggml::sqrt(ctx, w_var), 0);
}

// The graph of Qwen3-TTS's speaker encoder (mtmd_graph_qwen3tts_spkenc::build):
// the mel [T, n_mel] into one speaker embedding.
fn build_qwen3tts_spkenc(g: G&, c: Clip&) -> ggml::Tensor, ggml::Tensor {
    let ctx = g.ctx;
    let inp_raw = ggml::new_tensor_2d(ctx, ggml::TYPE_F32, g.nx, g.ny);
    ggml::set_name(inp_raw, "inp_raw");
    ggml::set_input(inp_raw);
    let mel = ggml::cont(ctx, ggml::transpose(ctx, inp_raw));
    var cur = ggml::relu(ctx, spk_conv(ctx, mel, spk_conv0_w, spk_conv0_b, 1));
    guard spk_layers.len == 3 else { abort("qwen3tts_spkenc: three SE-Res2Net blocks expected"); }
    var outs: ggml::Tensor[..3] = [];
    for ly, il in spk_layers {
        cur = spk_block(ctx, cur, ly, SPK_DILATIONS[il]);
        outs.push(cur);
    }
    let cat = ggml::concat(ctx, ggml::concat(ctx, outs[0], outs[1], 0), outs[2], 0);
    let mfa = ggml::relu(ctx, spk_conv(ctx, cat, spk_out_w, spk_out_b, 1));
    var emb = spk_conv(ctx, spk_asp(ctx, mfa), c.mm_fc_w, c.mm_fc_b, 1);
    emb = ggml::cont(ctx, ggml::reshape_1d(ctx, emb, ggml::ne(emb, 0)));
    ggml::build_forward_expand(g.gf, emb);
    return inp_raw, emb;
}

fn load_lfm3a(a: Clip&) {
    lfm3a_window = key_u32(a, "clip.audio.window_size");
    guard lfm3a_window > 0 else { abort(str("load_hparams: invalid audio attention window ", lfm3a_window)); }
    lfm3a_n_head_kv = a.n_head;
    if gguf::find_key(a.meta, "clip.audio.attention.head_count_kv") >= 0 { lfm3a_n_head_kv = key_u32(a, "clip.audio.attention.head_count_kv"); }
    a.audio_sample_rate = 16000;
    a.audio_n_fft = 400;
    a.audio_window_len = 400;
    a.audio_hop_len = 160;
    a.mel_floor = 1e-12;
    a.ffn_op = Ffn.Silu;
    fn t(name: const u8[:]) -> ggml::Tensor { get_tensor(a, name, true) }
    lfm3a_front = Lfm2aFront {
        conv0_w: t("a.conv1d.0.weight"), conv0_b: t("a.conv1d.0.bias"), conv2_w: t("a.conv1d.2.weight"), conv2_b: t("a.conv1d.2.bias"),
        conv3_w: t("a.conv1d.3.weight"), conv3_b: t("a.conv1d.3.bias"), conv5_w: t("a.conv1d.5.weight"), conv5_b: t("a.conv1d.5.bias"),
        conv6_w: t("a.conv1d.6.weight"), conv6_b: t("a.conv1d.6.bias"), out_w: t("a.pre_encode.out.weight"), out_b: t("a.pre_encode.out.bias"),
    };
    a.post_ln_w = t("a.post_ln.weight");
    a.mm_0_w = t("mm.a.mlp.0.weight");
    a.mm_0_b = t("mm.a.mlp.0.bias");
    a.mm_1_w = t("mm.a.mlp.1.weight");
    a.mm_1_b = t("mm.a.mlp.1.bias");
    a.mm_3_w = t("mm.a.mlp.3.weight");
    a.mm_3_b = t("mm.a.mlp.3.bias");
    lfm3a_blocks.clear();
    for il in a.n_layer {
        fn l(name: const u8[:]) -> ggml::Tensor { layer_tensor(a, il, name, "weight") }
        let b = Lfm3aBlock {
            attn: ClipLayer { q_w: l("attn_q"), k_w: l("attn_k"), v_w: l("attn_v"), o_w: l("attn_out"), ln_1_w: l("ln1"), ln_2_w: l("ln2"),
                              ff_up_w: l("ffn_up"), ff_gate_w: l("ffn_gate"), ff_down_w: l("ffn_down"),
                              q_norm_w: l("attn_q_norm"), k_norm_w: l("attn_k_norm"), .. },
            conv: Lfm3Conv { in_proj_w: l("conv_pw1"), kernel_w: l("conv_dw"), out_proj_w: l("conv_pw2") },
        };
        let is_conv = b.conv.in_proj_w.p != 0 && b.conv.kernel_w.p != 0 && b.conv.out_proj_w.p != 0;
        let y = b.attn;
        let is_attn = y.q_w.p != 0 && y.k_w.p != 0 && y.v_w.p != 0 && y.o_w.p != 0 && y.q_norm_w.p != 0 && y.k_norm_w.p != 0;
        guard is_conv != is_attn else { abort(str("load_tensors: lfm3a layer ", il, " is neither a complete conv nor a complete attention block")); }
        lfm3a_blocks.push(b);
    }
}

// Cohere Transcribe 2's encoder: NeMo's frontend with the file's window and
// mel filters (mtmd_audio_preprocessor_parakeet), the subsampling (stride 8),
// a conformer with rope and q, k norms, the final norm and the bridge to
// the decoder's width.
fn load_cohere_asr_v2(a: Clip&) {
    guard key_u32(a, "clip.audio.subsampling_factor") == 8 else { abort("mmproj: unsupported subsampling factor"); }
    cohere_conv_kernel = key_u32(a, "clip.audio.conv_kernel_size");
    guard cohere_conv_kernel > 0 && cohere_conv_kernel % 2 == 1 else { abort("mmproj: conv kernel size must be odd"); }
    a.audio_sample_rate = 16000;
    a.audio_n_fft = 512;
    a.audio_window_len = 400;
    a.audio_hop_len = 160;
    a.mel_natural_log = true;
    a.mel_floor_add = true;
    a.mel_floor = 5.960464477539063e-08;
    fn t(name: const u8[:]) -> ggml::Tensor { get_tensor(a, name, true) }
    cohere_front = Lfm2aFront {
        conv0_w: t("a.conv1d.0.weight"), conv0_b: t("a.conv1d.0.bias"), conv2_w: t("a.conv1d.2.weight"), conv2_b: t("a.conv1d.2.bias"),
        conv3_w: t("a.conv1d.3.weight"), conv3_b: t("a.conv1d.3.bias"), conv5_w: t("a.conv1d.5.weight"), conv5_b: t("a.conv1d.5.bias"),
        conv6_w: t("a.conv1d.6.weight"), conv6_b: t("a.conv1d.6.bias"), out_w: t("a.pre_encode.out.weight"), out_b: t("a.pre_encode.out.bias"),
    };
    a.post_ln_w = t("a.post_ln.weight");
    a.mm_fc_w = t("mm.a.fc.weight");
    // the file's mel filters [n_mel, n_fft / 2 + 1] and window
    let f = t("a.mel_filters");
    cohere_mel_filters.clear();
    cohere_mel_filters.resize(ggml::nelements(f), 0.0);
    ggml::backend_get_f32(f, cohere_mel_filters, 0);
    guard cohere_mel_filters.len == a.n_mel_bins * (a.audio_n_fft / 2 + 1) else { abort("mmproj: the mel filters' size"); }
    let w = t("a.window");
    cohere_window.clear();
    cohere_window.resize(ggml::nelements(w), 0.0);
    ggml::backend_get_f32(w, cohere_window, 0);
    guard cohere_window.len == a.audio_window_len else { abort("mmproj: the window's size"); }
    cohere_layers.clear();
    for il in a.n_layer {
        fn l(name: const u8[:], suffix: const u8[:]) -> ggml::Tensor { layer_tensor(a, il, name, suffix, true) }
        cohere_layers.push(CohereLayer {
            attn: ClipLayer { q_w: l("attn_q", "weight"), k_w: l("attn_k", "weight"), v_w: l("attn_v", "weight"),
                              o_w: l("attn_out", "weight"), o_b: l("attn_out", "bias"), ln_1_w: l("ln1", "weight"),
                              q_norm_w: l("attn_q_norm", "weight"), k_norm_w: l("attn_k_norm", "weight"), .. },
            ff_norm_w: l("ffn_norm", "weight"), ff_up_w: l("ffn_up", "weight"), ff_up_b: l("ffn_up", "bias"),
            ff_gate_w: l("ffn_gate", "weight"), ff_gate_b: l("ffn_gate", "bias"),
            ff_down_w: l("ffn_down", "weight"), ff_down_b: l("ffn_down", "bias"),
            norm_conv_w: l("norm_conv", "weight"),
            conv_pw1_w: l("conv_pw1", "weight"), conv_pw1_b: l("conv_pw1", "bias"),
            conv_dw_w: l("conv_dw", "weight"), conv_dw_b: l("conv_dw", "bias"),
            conv_norm_w: l("conv_norm", "weight"), conv_norm_b: l("conv_norm", "bias"),
            conv_pw2_w: l("conv_pw2", "weight"), conv_pw2_b: l("conv_pw2", "bias"),
            ff_norm_1_w: l("ffn_norm_1", "weight"), ff_up_1_w: l("ffn_up_1", "weight"), ff_up_1_b: l("ffn_up_1", "bias"),
            ff_gate_1_w: l("ffn_gate_1", "weight"), ff_gate_1_b: l("ffn_gate_1", "bias"),
            ff_down_1_w: l("ffn_down_1", "weight"), ff_down_1_b: l("ffn_down_1", "bias"),
        });
    }
}

// Gemma 4's audio conformer: its frontend (feature_extraction_gemma4.py: 20
// ms frames, a 10 ms hop, the magnitude's natural log), the subsampling, the
// blocks and the embedder; every product's weight clamped (the clamp_info_map
// of each .weight).
fn load_gemma4a(a: Clip&) {
    a.audio_sample_rate = 16000;
    a.audio_n_fft = 512;
    a.audio_window_len = 320;
    a.audio_hop_len = 160;
    a.mel_magnitude = true;
    a.mel_floor = 0.001;
    a.mel_natural_log = true;
    a.ffn_op = Ffn.Silu;
    // the files' rms_norm_eps is wrong, all of them use 1e-6
    a.eps = 1e-6;
    a.sscp_conv_0_w = get_tensor(a, "a.conv1d.0.weight", true);
    a.sscp_conv_0_b = get_tensor(a, "a.conv1d.0.bias");
    a.sscp_norm_0_w = get_tensor(a, "a.conv1d.0.norm.weight");
    a.sscp_conv_1_w = get_tensor(a, "a.conv1d.1.weight", true);
    a.sscp_conv_1_b = get_tensor(a, "a.conv1d.1.bias");
    a.sscp_norm_1_w = get_tensor(a, "a.conv1d.1.norm.weight");
    a.sscp_inp_proj_w = get_tensor(a, "a.input_projection.weight", true);
    a.sscp_inp_proj_b = get_tensor(a, "a.input_projection.bias");
    a.audio_out_proj_w = get_tensor(a, "a.pre_encode.out.weight");
    a.audio_out_proj_b = get_tensor(a, "a.pre_encode.out.bias");
    a.mm_soft_emb_norm_w = get_tensor(a, "mm.a.soft_emb_norm.weight");
    a.mm_input_proj_w = get_tensor(a, "mm.a.input_projection.weight");
    a.layers.clear();
    conformer.clear();
    for il in a.n_layer {
        // conv_norm and norm_conv are swapped in the files (tensor_mapping.py)
        let ly = ConformerLayer {
            ff_norm_w: layer_tensor(a, il, "ffn_norm", "weight", true), ff_up_w: layer_tensor(a, il, "ffn_up", "weight", true),
            ff_down_w: layer_tensor(a, il, "ffn_down", "weight", true), ff_post_norm_w: layer_tensor(a, il, "ffn_post_norm", "weight"),
            attn_pre_norm_w: layer_tensor(a, il, "attn_pre_norm", "weight"), ln_1_w: layer_tensor(a, il, "ln1", "weight"),
            q_w: layer_tensor(a, il, "attn_q", "weight"), k_w: layer_tensor(a, il, "attn_k", "weight"),
            v_w: layer_tensor(a, il, "attn_v", "weight"), o_w: layer_tensor(a, il, "attn_out", "weight"),
            o_b: layer_tensor(a, il, "attn_out", "bias"),
            per_dim_scale_w: layer_tensor(a, il, "per_dim_scale", "weight"), per_dim_k_scale_w: layer_tensor(a, il, "per_dim_k_scale", "weight"),
            attn_k_rel_w: layer_tensor(a, il, "attn_k_rel", "weight"), attn_post_norm_w: layer_tensor(a, il, "attn_post_norm", "weight"),
            norm_conv_w: layer_tensor(a, il, "conv_norm", "weight"), conv_pw1_w: layer_tensor(a, il, "conv_pw1", "weight", true),
            conv_dw_w: layer_tensor(a, il, "conv_dw", "weight", true), conv_dw_b: layer_tensor(a, il, "conv_dw", "bias"),
            conv_norm_w: layer_tensor(a, il, "norm_conv", "weight"), conv_pw2_w: layer_tensor(a, il, "conv_pw2", "weight", true),
            ff_norm_1_w: layer_tensor(a, il, "ffn_norm_1", "weight", true), ff_up_1_w: layer_tensor(a, il, "ffn_up_1", "weight", true),
            ff_down_1_w: layer_tensor(a, il, "ffn_down_1", "weight", true), ff_post_norm_1_w: layer_tensor(a, il, "ffn_post_norm_1", "weight"),
            ln_2_w: layer_tensor(a, il, "ln2", "weight"),
        };
        for w in [ly.q_w, ly.k_w, ly.v_w, ly.o_w, ly.ff_up_w, ly.ff_down_w, ly.ff_up_1_w, ly.ff_down_1_w, ly.conv_pw1_w, ly.conv_pw2_w] {
            add_clamp(a, w);
        }
        conformer.push(ly);
    }
    for w in [a.sscp_inp_proj_w, a.audio_out_proj_w, a.mm_input_proj_w] { add_clamp(a, w); }
}

// Qwen-VL's hyperparameters: a 2x2 merge, bicubic resizing to the
// smart_resize size, and the bounds of its pixels: 8 to 4096 tokens, the
// file's own if it has them, at most 46 x 46 tokens (set_limit_image_tokens,
// set_default_max_tokens).
fn load_hparams_qwen_vl(c: Clip&) {
    c.n_merge = 2;
    c.resize_algo = Resize.Bicubic;
    let merge = key_u32(c, "clip.vision.spatial_merge_size", false);
    guard merge == 0 || merge == 2 else { abort(str("load_hparams: spatial_merge_size (", merge, ") must be 2")); }
    let area = c.patch_size * c.patch_size * 4;
    c.image_min_pixels = 8 * area;
    c.image_max_pixels = 4096 * area;
    let lo = key_u32(c, "clip.vision.image_min_pixels", false);
    if lo > 0 { c.image_min_pixels = lo; }
    let hi = key_u32(c, "clip.vision.image_max_pixels", false);
    if hi > 0 { c.image_max_pixels = hi; }
    if c.image_max_pixels > 46 * 46 * area { c.image_max_pixels = 46 * 46 * area; }
    c.image_min_pixels = min(c.image_min_pixels, c.image_max_pixels);
    // only 2.5 requires it
    c.n_wa_pattern = key_u32(c, "clip.vision.n_wa_pattern", c.proj == Projector.Qwen25vl);
}

// LFM2-VL's hyperparameters: the resizing (torchvision's bilinear for older
// files), the tiles (2 to 10 of 512 unless the file says) and the bounds of
// the pixels, 64 to 256 tokens (set_limit_image_tokens).
fn load_hparams_lfm2(c: Clip&, merge: i64) {
    var algo: u8[>..] = [];
    let id = gguf::find_key(c.meta, "clip.vision.image_resize_algo");
    if id >= 0 { gguf::get_val_str(c.meta, id, algo); } else { algo.append("bilinear"); }
    if algo == "bilinear" { c.resize_algo = Resize.Bilinear; c.resize_torch = true; }
    else if algo == "bicubic" { c.resize_algo = Resize.Bicubic; c.resize_torch = true; }
    else if algo == "lanczos" { c.resize_algo = Resize.Lanczos; }
    else { abort(str("load_hparams: unsupported image resize algo: ", algo)); }
    c.n_merge = merge;
    c.min_tiles = 2;
    c.max_tiles = 10;
    c.tile_size = 512;
    c.max_pixels_tolerance = 2.0;
    if gguf::find_key(c.meta, "clip.vision.preproc_min_tiles") >= 0 { c.min_tiles = key_u32(c, "clip.vision.preproc_min_tiles"); }
    if gguf::find_key(c.meta, "clip.vision.preproc_max_tiles") >= 0 { c.max_tiles = key_u32(c, "clip.vision.preproc_max_tiles"); }
    if gguf::find_key(c.meta, "clip.vision.preproc_tile_size") >= 0 { c.tile_size = key_u32(c, "clip.vision.preproc_tile_size"); }
    if gguf::find_key(c.meta, "clip.vision.preproc_max_pixels_tolerance") >= 0 { c.max_pixels_tolerance = key_f32(c, "clip.vision.preproc_max_pixels_tolerance"); }
    guard c.min_tiles >= 1 && c.min_tiles <= c.max_tiles else { abort("load_hparams: lfm2's tile bounds"); }
    let area = c.patch_size * c.patch_size * c.n_merge * c.n_merge;
    c.image_min_pixels = 64 * area;
    c.image_max_pixels = 256 * area;
}

// LFM3-VL's hyperparameters: torchvision's resizing, stretched to
// smart_resize's size (no padding), a 2x2 merge, the bounds of the pixels
// from the file (at most 4096 tokens, set_limit_image_tokens; then the cap
// of 46 x 46 tokens, set_default_max_tokens) and the pixel cap of an input
// image (image_input_max_pixels), if any.
fn load_hparams_lfm3vl(c: Clip&) {
    var algo: u8[>..] = [];
    let id = gguf::find_key(c.meta, "clip.vision.image_resize_algo");
    if id >= 0 { gguf::get_val_str(c.meta, id, algo); }
    if algo == "bilinear" { c.resize_algo = Resize.Bilinear; }
    else if algo == "bicubic" { c.resize_algo = Resize.Bicubic; }
    else { abort(str("load_hparams: unsupported image resize algo: ", algo)); }
    c.resize_torch = true;
    c.n_merge = key_u32(c, "clip.vision.spatial_merge_size");
    guard c.n_merge == 2 else { abort(str("load_hparams: unsupported spatial_merge_size ", c.n_merge, " for lfm3vl, only 2 is supported")); }
    lfm3vl_n_head_kv = key_u32(c, "clip.vision.attention.head_count_kv");
    let min_pixels = key_u32(c, "clip.vision.image_min_pixels");
    let max_pixels = key_u32(c, "clip.vision.image_max_pixels");
    guard min_pixels > 0 && max_pixels >= min_pixels else { abort(str("load_hparams: invalid image min/max pixels ", min_pixels, "/", max_pixels)); }
    lfm3vl_input_max_pixels = key_u32(c, "clip.vision.image_input_max_pixels", false);
    let area = c.patch_size * c.patch_size * c.n_merge * c.n_merge;
    c.image_min_pixels = min_pixels / area * area;
    c.image_max_pixels = min(4096, max_pixels / area) * area;
    if c.image_max_pixels > 46 * 46 * area { c.image_max_pixels = 46 * 46 * area; }
    c.image_min_pixels = min(c.image_min_pixels, c.image_max_pixels);
}

// LFM3-VL's tensors beside the blocks': the patchifier's norm, each conv
// block's convolutions, the projector (a LayerNorm, mm.0, GELU, mm.2). Each
// block is a conv block or an attention one.
fn load_tensors_lfm3vl(c: Clip&) {
    lfm3vl_embd_norm_w = get_tensor(c, "v.embedding_norm.weight", true);
    c.mm_input_norm_w = get_tensor(c, "mm.input_norm.weight", true);
    c.mm_input_norm_b = get_tensor(c, "mm.input_norm.bias", true);
    c.mm_0_w = get_tensor(c, "mm.0.weight", true);
    c.mm_0_b = get_tensor(c, "mm.0.bias", true);
    c.mm_1_w = get_tensor(c, "mm.2.weight", true);
    c.mm_1_b = get_tensor(c, "mm.2.bias", true);
    lfm3vl_conv.clear();
    for ly, il in c.layers {
        let cv = Lfm3Conv { in_proj_w: layer_tensor(c, il, "conv2d_in_proj", "weight"), kernel_w: layer_tensor(c, il, "conv2d_spatial", "weight"),
                            out_proj_w: layer_tensor(c, il, "conv2d_out_proj", "weight") };
        let is_conv = cv.in_proj_w.p != 0;
        let is_attn = ly.q_w.p != 0 && ly.k_w.p != 0 && ly.v_w.p != 0 && ly.o_w.p != 0;
        guard is_conv != is_attn else { abort(str("load_tensors: lfm3vl layer ", il, " is neither a complete conv nor a complete attention block")); }
        lfm3vl_conv.push(cv);
    }
}

// Qwen2.5-VL's attention windows: 112 pixels a side (attn_window_size, which
// its mmproj does not set), in merged tokens.
let QWEN25VL_WINDOW = 112;

// Whether the ViT attends within windows (Qwen2.5-VL's n_wa_pattern,
// Youtu-VL's wa_layer_indexes), and their side in pixels.
fn use_windows(c: Clip&) -> bool { if c.proj == Projector.Youtuvl { c.wa_layers } else { c.n_wa_pattern > 0 } }
fn window_px(c: Clip&) -> i64 { if c.attn_window > 0 { c.attn_window } else { QWEN25VL_WINDOW } }

// mtmd_select_device: the first GPU, else the first integrated one; -1 for none.
// mtmd_free: the weights, the graphs' allocator or scheduler, the backends
// and the metadata, so that another mmproj can be loaded (into a new Clip).
fn free_clip(c: Clip&) {
    if c.sched.p != 0 { ggml::sched_free(c.sched); }
    if c.galloc.p != 0 { ggml::gallocr_free(c.galloc); }
    if c.shared {
        // its vision clip's weights, file and GPU backend
        if c.backend.p != 0 { ggml::backend_free(c.backend); }
        c = Clip { .. };
        return;
    }
    if c.buf.p != 0 { ggml::backend_buffer_free(c.buf); }
    if c.gpu_backend.p != 0 { ggml::backend_free(c.gpu_backend); }
    if c.backend.p != 0 { ggml::backend_free(c.backend); }
    ggml::free(c.ctx);
    gguf::free(c.meta);
    c = Clip { .. };
}

fn gpu_device() -> i64 {
    var igpu = -1;
    for i in ggml::dev_count() {
        let t = ggml::dev_type(ggml::dev_get(i));
        if t == ggml::DEV_TYPE_GPU { return i; }
        if t == ggml::DEV_TYPE_IGPU && igpu < 0 { igpu = i; }
    }
    return igpu;
}

// The embeddings an image of nx by ny pixels becomes (n_mmproj_embd, n_output_tokens).
fn n_mmproj_embd(c: Clip&) -> i64 {
    return match c.proj {
        Idefics3 => ggml::ne(c.mm_fc_w, 1),
        Gemma3 => ggml::ne(c.mm_input_proj_w, 0),
        Gemma4v => ggml::ne(c.mm_input_proj_w, 1),
        Internvl => ggml::ne(c.mm_3_w, 1),
        Lfm2, Lightonocr, DotsOcr, Paddleocr, Mlp => ggml::ne(c.mm_2_w, 1),
        HunyuanVl, Minicpmv => ggml::ne(c.mm_model_proj, 1),
        Ldp => ggml::ne(ldp_blocks[1].ln2_b, 0),
        Ldpv2 => ggml::ne(c.mm_peg_b, 0),
        GlmEdge => ggml::ne(c.mm_3_w, 1),
        JanusPro => ggml::ne(c.mm_1_b, 0),
        Minicpmv46 => ggml::ne(c.mm_2_w, 1),
        Glm4v => ggml::ne(c.mm_ffn.ff_down_w, 1),
        DeepseekOcr => ggml::ne(c.mm_fc_w, 1),
        Qwen2a, CohereAsrV2 => ggml::ne(c.mm_fc_w, 1),
        Gemma4a => ggml::ne(c.mm_input_proj_w, 1),
        Qwen3a, Ultravox, Voxtral, Glma, HiggsAudio => ggml::ne(c.mm_2_w, 1),
        Lfm2a => ggml::ne(c.pos_embd, 0),
        Lfm3a => ggml::ne(c.mm_3_w, 1),
        Qwen3ttsSpkenc => ggml::ne(c.mm_fc_w, 2),
        _ => ggml::ne(c.mm_1_b, 0) * (1 + c.n_deepstack),   // the deepstack features beside
    };
}

fn n_output_tokens(c: Clip&, nx: i64, ny: i64, viewsep: bool = false) -> i64 {
    if is_qwen_vl(c) { return n_output_tokens_x(c, nx) * n_output_tokens_y(c, ny); }
    if c.proj == Projector.DeepseekOcr {
        // SAM's two stride-2 convolutions: a 16th of the patches; the overview a
        // newline a row and the view separator, a row of tiles a newline a row
        let n = (nx / c.patch_size) * (ny / c.patch_size) / 16;
        if viewsep {
            let h = sqrt(n as f32) as i64;
            return h * (h + 1) + 1;
        }
        guard ny >= nx && ny % nx == 0 else { return n; }
        let tile_patches = nx / (c.patch_size * 4);
        return (tile_patches * (ny / nx) + 1) * tile_patches;
    }
    if c.proj == Projector.Minicpmv { return c.minicpmv_query_num; }
    if c.proj == Projector.HunyuanVl {
        // [BOI] each row's tokens and its newline [EOI]
        let ow = nx / c.patch_size / c.n_merge;
        let oh = ny / c.patch_size / c.n_merge;
        return (ow + 1) * oh + 2;
    }
    let n = (nx / c.patch_size) * (ny / c.patch_size);
    // ldpv2: the 2x2 average pool; ldp: its second block's stride 2
    if c.proj == Projector.Ldp || c.proj == Projector.Ldpv2 { return n / 4; }
    // glm-edge: the stride-2 convolution, its begin and end
    if c.proj == Projector.GlmEdge { return n / 4 + 2; }
    return n / (c.n_merge * c.n_merge);
}

// An image's tokens across and down: its M-RoPE positions (n_output_tokens_x, _y).
fn n_output_tokens_x(c: Clip&, nx: i64) -> i64 { nx / (c.patch_size * 2) }
fn n_output_tokens_y(c: Clip&, ny: i64) -> i64 { ny / (c.patch_size * 2) }

fn is_qwen_vl(c: Clip&) -> bool {
    return match c.proj { Qwen2vl, Qwen25vl, Qwen3vl => true, _ => false };
}

// Whether the text model reads the media's tokens at M-RoPE's positions
// (mtmd_decode_use_mrope): its RoPE is M-RoPE's or the interleaved one
// (mtmd_context's pos_type), set by set_text_rope.
var text_mrope = false;

fn set_text_rope(rope_type: i32) { text_mrope = rope_type == ggml::ROPE_TYPE_MROPE || rope_type == ggml::ROPE_TYPE_IMROPE; }

fn use_mrope() -> bool { text_mrope }

//
// the graph (mtmd_graph)
//

struct G { ctx: ggml::Ctx, gf: ggml::Graph, nx: i64, ny: i64 }

let CLIP_MAX_NODES = 8192;

fn build_norm(g: G&, c: Clip&, cur_in: ggml::Tensor, w: ggml::Tensor, b: ggml::Tensor, rms: bool) -> ggml::Tensor {
    var cur = if rms { ggml::rms_norm(g.ctx, cur_in, c.eps) } else { ggml::norm(g.ctx, cur_in, c.eps) };
    if w.p != 0 { cur = ggml::mul(g.ctx, cur, w); }
    if b.p != 0 { cur = ggml::add(g.ctx, cur, b); }
    return cur;
}

fn build_ffn(g: G&, c: Clip&, cur_in: ggml::Tensor, ly: ClipLayer) -> ggml::Tensor {
    let ctx = g.ctx;
    var tmp = mm(c, ctx, ly.ff_up_w, cur_in);
    if ly.ff_up_b.p != 0 { tmp = ggml::add(ctx, tmp, ly.ff_up_b); }
    var cur = tmp;
    if ly.ff_gate_w.p != 0 {
        cur = mm(c, ctx, ly.ff_gate_w, cur_in);
        if ly.ff_gate_b.p != 0 { cur = ggml::add(ctx, cur, ly.ff_gate_b); }
        cur = match c.ffn_op {
            Silu => ggml::swiglu_split(ctx, cur, tmp),
            Gelu => ggml::geglu_split(ctx, cur, tmp),
            GeluErf => ggml::geglu_erf_split(ctx, cur, tmp),
            GeluQuick => ggml::geglu_quick_split(ctx, cur, tmp),
        };
    } else {
        cur = match c.ffn_op {
            Silu => ggml::silu(ctx, cur),
            Gelu => ggml::gelu(ctx, cur),
            GeluErf => ggml::gelu_erf(ctx, cur),
            GeluQuick => ggml::gelu_quick(ctx, cur),
        };
    }
    cur = mm(c, ctx, ly.ff_down_w, cur);
    if ly.ff_down_b.p != 0 { cur = ggml::add(ctx, cur, ly.ff_down_b); }
    return cur;
}

// A product with a weight (build_mm): pixtral's graph asks for BF16 accumulation.
// gemma4v's and gemma4a's clamp its input and output.
fn mm(c: Clip&, ctx: ggml::Ctx, w: ggml::Tensor, x: ggml::Tensor) -> ggml::Tensor {
    if c.proj == Projector.Gemma4v || c.proj == Projector.Gemma4a {
        for k in clamps {
            guard k.w == w.p else { continue; }
            return ggml::clamp(ctx, ggml::mul_mat(ctx, w, ggml::clamp(ctx, x, k.inp_min, k.inp_max)), k.out_min, k.out_max);
        }
    }
    let cur = ggml::mul_mat(ctx, w, x);
    if c.proj == Projector.Lightonocr { ggml::prec_set_acc(cur, ggml::PREC_BF16); }
    return cur;
}

// The clamp of weight w (get_scalar of its .input_max, .input_min, .output_max, .output_min).
fn add_clamp(c: Clip&, w: ggml::Tensor) {
    guard w.p != 0 else { return; }
    var name: u8[>..] = [];
    ggml::tensor_name(w, name);
    let base = name[..name.len - str(".weight").len];
    clamps.push(Clamp { w: w.p, inp_min: clamp_scalar(c, base, ".input_min", -3.4028234663852886e38),
                        inp_max: clamp_scalar(c, base, ".input_max", 3.4028234663852886e38),
                        out_min: clamp_scalar(c, base, ".output_min", -3.4028234663852886e38),
                        out_max: clamp_scalar(c, base, ".output_max", 3.4028234663852886e38) });
}

fn clamp_scalar(c: Clip&, base: const u8[:], suffix: const u8[:], default: f32) -> f32 {
    let t = get_tensor(c, str(base, suffix));
    guard t.p != 0 else { return default; }
    guard ggml::tensor_type(t) == ggml::TYPE_F32 && ggml::nelements(t) == 1 else { abort(str("load_tensors: expected scalar tensor '", base, suffix, "'")); }
    var v: f32[..1] = [0.0];
    ggml::backend_get_f32(t, v[..], 0);
    return v[0];
}

fn to_f16(ctx: ggml::Ctx, t: ggml::Tensor) -> ggml::Tensor {
    return if ggml::tensor_type(t) == ggml::TYPE_F16 { t } else { ggml::cast(ctx, t, ggml::TYPE_F16) };
}

// Attention over all the positions (build_attn), with flash attention or,
// off, KQ, its softmax and KQV; q, k, v: [d_head, n_head, n_pos, 1]; kq_mask,
// if any, F16 with flash attention (build_inp_attn_mask).
fn build_attn(g: G&, c: Clip&, ly: ClipLayer, q_cur: ggml::Tensor, k_cur: ggml::Tensor, v_cur: ggml::Tensor, kq_scale: f32,
              kq_mask: ggml::Tensor = ggml::NONE) -> ggml::Tensor {
    let ctx = g.ctx;
    ggml::build_forward_order(g.gf, q_cur);
    ggml::build_forward_order(g.gf, k_cur);
    ggml::build_forward_order(g.gf, v_cur);
    let q = ggml::permute(ctx, q_cur, 0, 2, 1, 3);
    var cur = ggml::NONE;
    if c.flash_attn {
        // cast before the permutation, none when already F16
        let k = ggml::permute(ctx, to_f16(ctx, k_cur), 0, 2, 1, 3);
        let v = ggml::permute(ctx, to_f16(ctx, v_cur), 0, 2, 1, 3);
        cur = ggml::flash_attn_ext(ctx, q, k, v, kq_mask, kq_scale, 0.0, 0.0);
        ggml::prec_set_acc(cur, ggml::PREC_F32);
        cur = ggml::reshape_2d(ctx, cur, ggml::ne(cur, 0) * ggml::ne(cur, 1), ggml::ne(cur, 2) * ggml::ne(cur, 3));
    } else {
        let k = ggml::permute(ctx, k_cur, 0, 2, 1, 3);
        let v = ggml::cont(ctx, ggml::permute(ctx, v_cur, 1, 2, 0, 3));
        let kq = ggml::soft_max_ext(ctx, ggml::mul_mat(ctx, k, q), kq_mask, kq_scale, 0.0);
        cur = ggml::permute(ctx, ggml::mul_mat(ctx, v, kq), 0, 2, 1, 3);
        cur = ggml::cont_2d(ctx, cur, ggml::ne(cur, 0) * ggml::ne(cur, 1), ggml::ne(cur, 2) * ggml::ne(cur, 3));
    }
    cur = mm(c, ctx, ly.o_w, cur);
    if ly.o_b.p != 0 { cur = ggml::add(ctx, cur, ly.o_b); }
    return cur;
}

// The vision transformer (build_vit): inp [n_embd, n_pos], the learned
// positions pos_embd, if any, added; the output [n_embd, n_pos]. rms: RMS
// norms; pos_h, pos_w: pixtral's 2D RoPE of each patch's row and column.
fn build_vit(g: G&, c: Clip&, inp_in: ggml::Tensor, n_pos: i64, pos_embd: ggml::Tensor, rms: bool = false,
             pos_h: ggml::Tensor = ggml::NONE, pos_w: ggml::Tensor = ggml::NONE,
             mrope_positions: ggml::Tensor = ggml::NONE, n_batch: i64 = 1) -> ggml::Tensor {
    let ctx = g.ctx;
    let d_head = c.n_embd / c.n_head;
    let g4 = c.proj == Projector.Gemma4v;
    let kq_scale: f32 = if g4 { 1.0 } else { 1.0 / sqrt(d_head as f32) };
    var inp = inp_in;
    if pos_embd.p != 0 { inp = ggml::add(ctx, inp, pos_embd); }
    // n_batch images of n_pos each, flattened
    let nb = n_batch;
    inp = ggml::reshape_2d(ctx, inp, c.n_embd, n_pos * nb);
    var inpL = inp;
    if c.pre_ln_w.p != 0 { inpL = build_norm(g, c, inpL, c.pre_ln_w, c.pre_ln_b, rms); }
    for ly in c.layers {
        var cur = build_norm(g, c, inpL, ly.ln_1_w, ly.ln_1_b, rms);
        var q = ggml::NONE;
        var k = ggml::NONE;
        var v = ggml::NONE;
        if ly.qkv_w.p != 0 {
            // fused: q, k and v as views [d_head, n_head, n_pos, 1] of one product
            cur = mm(c, ctx, ly.qkv_w, cur);
            if ly.qkv_b.p != 0 { cur = ggml::add(ctx, cur, ly.qkv_b); }
            let t = ggml::tensor_type(cur);
            let nb1 = ggml::nb(cur, 1);
            q = ggml::view_4d(ctx, cur, d_head, c.n_head, n_pos, nb, ggml::row_size(t, d_head), nb1, nb1 * n_pos, 0);
            k = ggml::view_4d(ctx, cur, d_head, c.n_head, n_pos, nb, ggml::row_size(t, d_head), nb1, nb1 * n_pos, ggml::row_size(t, c.n_head * d_head));
            v = ggml::view_4d(ctx, cur, d_head, c.n_head, n_pos, nb, ggml::row_size(t, d_head), nb1, nb1 * n_pos, ggml::row_size(t, 2 * c.n_head * d_head));
            if ly.q_norm_w.p != 0 { q = build_norm(g, c, q, ly.q_norm_w, ggml::NONE, rms); }
            if ly.k_norm_w.p != 0 { k = build_norm(g, c, k, ly.k_norm_w, ggml::NONE, rms); }
        } else {
            q = mm(c, ctx, ly.q_w, cur);
            if ly.q_b.p != 0 { q = ggml::add(ctx, q, ly.q_b); }
            k = mm(c, ctx, ly.k_w, cur);
            if ly.k_b.p != 0 { k = ggml::add(ctx, k, ly.k_b); }
            v = mm(c, ctx, ly.v_w, cur);
            if ly.v_b.p != 0 { v = ggml::add(ctx, v, ly.v_b); }
            // the norms after the reshape when they are a head wide
            let per_head = ly.q_norm_w.p != 0 && ggml::ne(ly.q_norm_w, 0) == d_head;
            if !per_head {
                if ly.q_norm_w.p != 0 { q = build_norm(g, c, q, ly.q_norm_w, ggml::NONE, rms); }
                if ly.k_norm_w.p != 0 { k = build_norm(g, c, k, ly.k_norm_w, ggml::NONE, rms); }
            }
            q = ggml::reshape_4d(ctx, q, d_head, c.n_head, n_pos, nb);
            k = ggml::reshape_4d(ctx, k, d_head, c.n_head, n_pos, nb);
            v = ggml::reshape_4d(ctx, v, d_head, c.n_head, n_pos, nb);
            if per_head {
                q = build_norm(g, c, q, ly.q_norm_w, ggml::NONE, rms);
                if ly.k_norm_w.p != 0 { k = build_norm(g, c, k, ly.k_norm_w, ggml::NONE, rms); }
            }
        }
        if pos_h.p != 0 && g4 {
            // gemma4v: NEOX's ordering, the column in the first half, the row in the second
            q = build_rope_2d_neox(ctx, q, pos_w, pos_h, 100.0);
            k = build_rope_2d_neox(ctx, k, pos_w, pos_h, 100.0);
        } else if pos_h.p != 0 {
            q = build_rope_2d(ctx, q, pos_h, pos_w, 10000.0);
            k = build_rope_2d(ctx, k, pos_h, pos_w, 10000.0);
        }
        if g4 { v = ggml::rms_norm(ctx, v, c.eps); }
        if mrope_positions.p != 0 && c.proj == Projector.Magevl {
            q = magevl_rope(ctx, c, q, mrope_positions);
            k = magevl_rope(ctx, c, k, mrope_positions);
        } else if mrope_positions.p != 0 {
            // dots.ocr: M-RoPE of vision over each patch's row and column
            let sections: i32[..4] = [d_head as i32 / 4, d_head as i32 / 4, d_head as i32 / 4, d_head as i32 / 4];
            q = ggml::rope_multi(ctx, q, mrope_positions, ggml::NONE, d_head as i32 / 2, sections[..], ggml::ROPE_TYPE_VISION,
                                 32768, 10000.0, 1.0, 0.0, 1.0, 32.0, 1.0);
            k = ggml::rope_multi(ctx, k, mrope_positions, ggml::NONE, d_head as i32 / 2, sections[..], ggml::ROPE_TYPE_VISION,
                                 32768, 10000.0, 1.0, 0.0, 1.0, 32.0, 1.0);
        }
        cur = build_attn(g, c, ly, q, k, v, kq_scale);
        if ly.ls_1_w.p != 0 { cur = ggml::mul(ctx, cur, ly.ls_1_w); }
        if ly.attn_post_norm_w.p != 0 { cur = build_norm(g, c, cur, ly.attn_post_norm_w, ggml::NONE, rms); }
        cur = ggml::add(ctx, cur, inpL);
        inpL = cur;
        cur = build_norm(g, c, cur, ly.ln_2_w, ly.ln_2_b, rms);
        cur = build_ffn(g, c, cur, ly);
        if ly.ff_post_norm_w.p != 0 { cur = build_norm(g, c, cur, ly.ff_post_norm_w, ggml::NONE, rms); }
        if ly.ls_2_w.p != 0 { cur = ggml::mul(ctx, cur, ly.ls_2_w); }
        cur = ggml::add(ctx, inpL, cur);
        inpL = cur;
    }
    if c.proj == Projector.Qwen2a || c.proj == Projector.HiggsAudio {
        // nn.AvgPool1d(2, stride=2) over the frames
        var cur = ggml::cont(ctx, ggml::transpose(ctx, inpL));
        cur = ggml::pool_1d(ctx, cur, ggml::OP_POOL_AVG, 2, 2, 0);
        inpL = ggml::cont(ctx, ggml::transpose(ctx, cur));
    }
    if c.post_ln_w.p != 0 { inpL = build_norm(g, c, inpL, c.post_ln_w, c.post_ln_b, rms); }
    // the batch back (a view, left out for one image as before)
    if nb > 1 { inpL = ggml::reshape_3d(ctx, inpL, c.n_embd, ggml::ne(inpL, 1) / nb, nb); }
    return inpL;
}

// gemma4v's 2D RoPE: build_rope_2d's halves in NEOX's ordering, the same frequencies.
fn build_rope_2d_neox(ctx: ggml::Ctx, cur_in: ggml::Tensor, pos_a: ggml::Tensor, pos_b: ggml::Tensor, freq_base: f32) -> ggml::Tensor {
    let n_dim = ggml::ne(cur_in, 0);
    var cur = ggml::rope_ext(ctx, cur_in, pos_a, ggml::NONE, (n_dim / 2) as i32, ggml::ROPE_TYPE_NEOX, 0, freq_base, 1.0, 0.0, 1.0, 0.0, 0.0);
    cur = ggml::rope_ext(ctx, cur, pos_b, ggml::NONE, (n_dim / 2) as i32, ggml::ROPE_TYPE_NEOX, 0, freq_base, 1.0, 0.0, 1.0, 0.0, 0.0);
    return ggml::rope_set_offset(cur, (n_dim / 2) as i32);
}

// The 2D RoPE without an op of its own (build_rope_2d, frequencies
// interleaved): the first half of each head rotated by pos_a, the second by
// pos_b with the odd frequencies.
fn build_rope_2d(ctx: ggml::Ctx, cur_in: ggml::Tensor, pos_a: ggml::Tensor, pos_b: ggml::Tensor, freq_base: f32) -> ggml::Tensor {
    let n_dim = ggml::ne(cur_in, 0);
    let freq_scale_odd: f32 = pow(freq_base, -2.0 / n_dim as f32);
    var cur = ggml::rope_ext(ctx, cur_in, pos_a, ggml::NONE, (n_dim / 2) as i32, 0, 0, freq_base, 1.0, 0.0, 1.0, 0.0, 0.0);
    cur = ggml::rope_ext(ctx, cur, pos_b, ggml::NONE, (n_dim / 2) as i32, 0, 0, freq_base, freq_scale_odd, 0.0, 1.0, 0.0, 0.0);
    return ggml::rope_set_offset(cur, (n_dim / 2) as i32);
}

fn align_to(x: i64, n: i64) -> i64 { (x + n - 1) / n * n }

// The learned positions, a square grid, resized to the image's patches,
// bilinear with antialiasing (resize_position_embeddings).
fn resize_pos_embd(g: G&, c: Clip&) -> ggml::Tensor {
    let ctx = g.ctx;
    let height = g.ny / c.patch_size;
    let width = g.nx / c.patch_size;
    let n_side = sqrt(ggml::ne(c.pos_embd, 1) as f64) as i64;
    guard height != n_side || width != n_side else { return c.pos_embd; }
    var pe = ggml::reshape_3d(ctx, c.pos_embd, c.n_embd, n_side, n_side);
    pe = ggml::permute(ctx, pe, 2, 0, 1, 3);
    pe = ggml::interpolate(ctx, pe, width, height, c.n_embd, 1, ggml::SCALE_MODE_BILINEAR | ggml::SCALE_FLAG_ANTIALIAS);
    pe = ggml::permute(ctx, pe, 1, 2, 0, 3);
    return ggml::cont_2d(ctx, pe, c.n_embd, width * height);
}

// The pixel shuffle (build_patch_merge_permute): each scale x scale block of
// patches into one, its embeddings side by side.
fn build_patch_merge_permute(g: G&, c: Clip&, cur_in: ggml::Tensor, scale: i64) -> ggml::Tensor {
    let ctx = g.ctx;
    let n_embd = ggml::ne(cur_in, 0);
    var width = g.nx / c.patch_size;
    var height = g.ny / c.patch_size;
    let pad_w = align_to(width, scale) - width;
    let pad_h = align_to(height, scale) - height;
    var cur = ggml::reshape_3d(ctx, cur_in, n_embd, width, height);
    if pad_w != 0 || pad_h != 0 {
        cur = ggml::zero_pad(ctx, cur, 0, pad_w as i32, pad_h as i32, 0);
        width += pad_w;
        height += pad_h;
    }
    cur = ggml::reshape_3d(ctx, cur, n_embd * scale, width / scale, height);
    cur = ggml::permute(ctx, cur, 0, 2, 1, 3);
    cur = ggml::cont_3d(ctx, cur, n_embd * scale * scale, height / scale, width / scale);
    cur = ggml::permute(ctx, cur, 0, 2, 1, 3);
    cur = ggml::cont_2d(ctx, cur, ggml::ne(cur, 0), ggml::ne(cur, 1) * ggml::ne(cur, 2));
    return cur;
}

// The graph of SigLIP and its projector (mtmd_graph_siglip::build), for an
// image of nx by ny; inp_raw is its input, [nx, ny, 3, 1].
fn build_siglip(g: G&, c: Clip&) -> ggml::Tensor, ggml::Tensor {
    let ctx = g.ctx;
    let n_px = g.nx / c.patch_size;
    let n_py = g.ny / c.patch_size;
    let n_patches = n_px * n_py;
    let inp_raw = ggml::new_tensor_4d(ctx, ggml::TYPE_F32, g.nx, g.ny, 3, 1);
    ggml::set_name(inp_raw, "inp_raw");
    ggml::set_input(inp_raw);
    var inp = ggml::conv_2d(ctx, c.patch_embd, inp_raw, c.patch_size as i32, c.patch_size as i32, 0, 0, 1, 1);
    inp = ggml::reshape_3d(ctx, inp, n_patches, c.n_embd, 1);
    inp = ggml::cont(ctx, ggml::transpose(ctx, inp));
    if c.patch_bias.p != 0 { inp = ggml::add(ctx, inp, c.patch_bias); }
    if c.proj == Projector.Internvl {
        // mtmd_graph_internvl::build: the CLS token first, dropped after the
        // ViT; the pixel shuffle; the projector's norm (eps 1e-5) and MLP
        let cls = ggml::repeat_4d(ctx, c.class_embd, ggml::ne(c.class_embd, 0), 1, 1, 1);
        inp = ggml::concat(ctx, cls, inp, 1);
        var cur = build_vit(g, c, inp, n_patches + 1, c.pos_embd);
        cur = ggml::view_3d(ctx, cur, c.n_embd, n_patches, 1, ggml::nb(cur, 1), ggml::nb(cur, 1) * (n_patches + 1), ggml::nb(cur, 1));
        cur = ggml::cont(ctx, cur);
        let sf = c.n_merge;
        guard sf > 0 else { abort("internvl: scale_factor must be > 0"); }
        cur = ggml::reshape_4d(ctx, cur, c.n_embd * sf, n_py / sf, n_px, 1);
        cur = ggml::permute(ctx, cur, 0, 2, 1, 3);
        cur = ggml::cont_4d(ctx, cur, c.n_embd * sf * sf, n_py / sf, n_px / sf, 1);
        cur = ggml::permute(ctx, cur, 0, 2, 1, 3);
        cur = ggml::cont_3d(ctx, cur, c.n_embd * sf * sf, ggml::ne(cur, 1) * ggml::ne(cur, 2), ggml::ne(cur, 3));
        cur = ggml::norm(ctx, cur, 1e-5);
        cur = ggml::add(ctx, ggml::mul(ctx, cur, c.mm_0_w), c.mm_0_b);
        cur = build_mlp(g, cur, c.mm_1_w, c.mm_1_b, c.mm_3_w, c.mm_3_b);
        ggml::build_forward_expand(g.gf, cur);
        return inp_raw, cur;
    }
    var cur = build_vit(g, c, inp, n_patches, if c.proj == Projector.Lfm2 { resize_pos_embd(g, c) } else { c.pos_embd });
    if c.proj == Projector.Lfm2 {
        // the pixel unshuffle, the optional norm (nn.LayerNorm's eps), the MLP
        cur = build_patch_merge_permute(g, c, cur, c.n_merge);
        if c.mm_input_norm_w.p != 0 { cur = ggml::mul(ctx, ggml::norm(ctx, cur, 1e-5), c.mm_input_norm_w); }
        if c.mm_input_norm_b.p != 0 { cur = ggml::add(ctx, cur, c.mm_input_norm_b); }
        cur = build_mlp(g, cur, c.mm_1_w, c.mm_1_b, c.mm_2_w, c.mm_2_b);
        ggml::build_forward_expand(g.gf, cur);
        return inp_raw, cur;
    }
    if c.proj == Projector.JanusPro {
        // Janus-Pro's aligner: up, the file's activation, down (build_ffn without a gate)
        var ly = ClipLayer { .. };
        ly.ff_up_w = c.mm_0_w;
        ly.ff_up_b = c.mm_0_b;
        ly.ff_down_w = c.mm_1_w;
        ly.ff_down_b = c.mm_1_b;
        cur = build_ffn(g, c, cur, ly);
        ggml::build_forward_expand(g.gf, cur);
        return inp_raw, cur;
    }
    if c.proj == Projector.Gemma3 {
        guard n_px == n_py else { abort("gemma3: the image must be square"); }
        let k = c.n_merge as i32;
        cur = ggml::transpose(ctx, cur);
        cur = ggml::cont_4d(ctx, cur, n_px, n_px, c.n_embd, 1);
        cur = ggml::pool_2d(ctx, cur, ggml::OP_POOL_AVG, k, k, k, k, 0.0, 0.0);
        cur = ggml::reshape_3d(ctx, cur, ggml::ne(cur, 0) * ggml::ne(cur, 0), c.n_embd, 1);
        cur = ggml::cont(ctx, ggml::transpose(ctx, cur));
        cur = ggml::rms_norm(ctx, cur, c.eps);
        cur = ggml::mul(ctx, cur, c.mm_soft_emb_norm_w);
        cur = ggml::mul_mat(ctx, ggml::cont(ctx, ggml::transpose(ctx, c.mm_input_proj_w)), cur);
    } else {
        cur = build_patch_merge_permute(g, c, cur, c.n_merge);
        cur = ggml::mul_mat(ctx, c.mm_fc_w, cur);
    }
    ggml::build_forward_expand(g.gf, cur);
    return inp_raw, cur;
}

// The 2x2 blocks of patches next to each other (the spatial merge of
// qwen-vl's input and of its learned positions): [n_embd, n_px, n_py] into
// [n_embd, n_px * n_py], block after block, each one's four patches in a row.
fn merge_blocks(g: G&, c: Clip&, x: ggml::Tensor, n_px: i64, n_py: i64) -> ggml::Tensor {
    let ctx = g.ctx;
    var cur = ggml::cont_4d(ctx, x, c.n_embd * 2, n_px / 2, n_py, 1);
    cur = ggml::reshape_4d(ctx, cur, c.n_embd * 2, n_px / 2, 2, n_py / 2);
    cur = ggml::permute(ctx, cur, 0, 2, 1, 3);
    return ggml::cont_3d(ctx, cur, c.n_embd, n_px * n_py, 1);
}

// The projector's MLP (build_ffn without a gate): up, GELU (erf: GELU_ERF), down.
fn build_mlp(g: G&, cur_in: ggml::Tensor, up_w: ggml::Tensor, up_b: ggml::Tensor, down_w: ggml::Tensor, down_b: ggml::Tensor,
             erf: bool = false) -> ggml::Tensor {
    let ctx = g.ctx;
    var cur = ggml::mul_mat(ctx, up_w, cur_in);
    if up_b.p != 0 { cur = ggml::add(ctx, cur, up_b); }
    cur = if erf { ggml::gelu_erf(ctx, cur) } else { ggml::gelu(ctx, cur) };
    cur = ggml::mul_mat(ctx, down_w, cur);
    if down_b.p != 0 { cur = ggml::add(ctx, cur, down_b); }
    return cur;
}

// The graph of Qwen2-VL's and Qwen3-VL's encoders (mtmd_graph_qwen2vl::build,
// mtmd_graph_qwen3vl::build): the patches of a still image through both
// frames' kernels, merged 2x2, M-RoPE over each patch's row and column
// (positions: 4 per patch), and the merger's MLP over each 2x2 block;
// qwen3vl adds its learned positions, resized, and the deepstack features of
// some layers beside the merger's output; qwen2.5vl takes the 2x2 blocks
// window after window (inv_window_idx), attends within them in the layers
// but every n_wa_pattern-th, and puts the merger's output back in order
// (window_idx). Returns inp_raw, positions, the embeddings and, with
// windows, the mask, inv_window_idx and window_idx.
struct GraphInputs { inp_raw: ggml::Tensor, positions: ggml::Tensor, emb: ggml::Tensor,
                     window_mask: ggml::Tensor, inv_window_idx: ggml::Tensor, window_idx: ggml::Tensor,
                     pos_h: ggml::Tensor = ggml::NONE, pos_w: ggml::Tensor = ggml::NONE,
                     pos_embd: ggml::Tensor = ggml::NONE, patches: ggml::Tensor = ggml::NONE,
                     omega: ggml::Tensor = ggml::NONE,
                     rel_local: ggml::Tensor = ggml::NONE, rel_global: ggml::Tensor = ggml::NONE }

fn build_qwen_vl(g: G&, c: Clip&) -> GraphInputs {
    let ctx = g.ctx;
    let ps = c.patch_size as i32;
    let n_px = g.nx / c.patch_size;
    let n_py = g.ny / c.patch_size;
    let n_pos = n_px * n_py;
    let d_head = c.n_embd / c.n_head;
    let kq_scale: f32 = 1.0 / sqrt(d_head as f32);
    let qwen3 = c.proj == Projector.Qwen3vl;
    guard g.nx % (c.patch_size * 2) == 0 && g.ny % (c.patch_size * 2) == 0 else { abort("qwen-vl: the image must be a multiple of two patches"); }
    let inp_raw = ggml::new_tensor_4d(ctx, ggml::TYPE_F32, g.nx, g.ny, 3, 1);
    ggml::set_name(inp_raw, "inp_raw");
    ggml::set_input(inp_raw);
    // build_inp_temporal_merge: a still image is both frames
    var inp = ggml::add(ctx, ggml::conv_2d(ctx, c.patch_embd, inp_raw, ps, ps, 0, 0, 1, 1),
                        ggml::conv_2d(ctx, c.patch_embd_1, inp_raw, ps, ps, 0, 0, 1, 1));
    inp = merge_blocks(g, c, ggml::permute(ctx, inp, 1, 2, 0, 3), n_px, n_py);
    if qwen3 {
        inp = ggml::add(ctx, inp, c.patch_bias);
        // resize_position_embeddings, bilinear with the corners aligned
        var pe = c.pos_embd;
        let n_side = sqrt(ggml::ne(pe, 1) as f64) as i64;
        if n_px != n_side || n_py != n_side {
            pe = ggml::reshape_3d(ctx, pe, c.n_embd, n_side, n_side);
            pe = ggml::permute(ctx, pe, 2, 0, 1, 3);
            pe = ggml::interpolate(ctx, pe, n_px, n_py, c.n_embd, 1, ggml::SCALE_MODE_BILINEAR | ggml::SCALE_FLAG_ALIGN_CORNERS);
            pe = ggml::permute(ctx, pe, 1, 2, 0, 3);
            pe = ggml::cont_2d(ctx, pe, c.n_embd, n_px * n_py);
        }
        inp = ggml::add(ctx, inp, merge_blocks(g, c, pe, n_px, n_py));
    }
    let positions = ggml::new_tensor_1d(ctx, ggml::TYPE_I32, n_pos * 4);
    ggml::set_name(positions, "positions");
    ggml::set_input(positions);
    let rms = c.proj == Projector.Qwen25vl;
    let sections: i32[..4] = [d_head as i32 / 4, d_head as i32 / 4, d_head as i32 / 4, d_head as i32 / 4];
    var inpL = inp;
    if c.pre_ln_w.p != 0 { inpL = build_norm(g, c, inpL, c.pre_ln_w, c.pre_ln_b, rms); }
    let use_window_attn = c.n_wa_pattern > 0;
    var window_mask = ggml::NONE;
    var inv_window_idx = ggml::NONE;
    if use_window_attn {
        inv_window_idx = ggml::new_tensor_1d(ctx, ggml::TYPE_I32, n_pos / 4);
        ggml::set_name(inv_window_idx, "inv_window_idx");
        ggml::set_input(inv_window_idx);
        window_mask = ggml::new_tensor_2d(ctx, if c.flash_attn { ggml::TYPE_F16 } else { ggml::TYPE_F32 }, n_pos, n_pos);
        ggml::set_name(window_mask, "inp_attn_mask");
        ggml::set_input(window_mask);
        inpL = ggml::reshape_2d(ctx, inpL, c.n_embd * 4, n_pos / 4);
        inpL = ggml::get_rows(ctx, inpL, inv_window_idx);
        inpL = ggml::reshape_3d(ctx, inpL, c.n_embd, n_pos, 1);
    }
    var deepstack = ggml::NONE;
    for ly, il in c.layers {
        let full_attn = !use_window_attn || (il + 1) % c.n_wa_pattern == 0;
        var cur = build_norm(g, c, inpL, ly.ln_1_w, ly.ln_1_b, rms);
        var q = ggml::NONE;
        var k = ggml::NONE;
        var v = ggml::NONE;
        if qwen3 {
            cur = ggml::add(ctx, ggml::mul_mat(ctx, ly.qkv_w, cur), ly.qkv_b);
            let row = ggml::row_size(ggml::tensor_type(cur), d_head);
            q = ggml::view_3d(ctx, cur, d_head, c.n_head, n_pos, row, ggml::nb(cur, 1), 0);
            k = ggml::view_3d(ctx, cur, d_head, c.n_head, n_pos, row, ggml::nb(cur, 1), ggml::row_size(ggml::tensor_type(cur), c.n_embd));
            v = ggml::view_3d(ctx, cur, d_head, c.n_head, n_pos, row, ggml::nb(cur, 1), ggml::row_size(ggml::tensor_type(cur), 2 * c.n_embd));
        } else {
            q = ggml::reshape_3d(ctx, ggml::add(ctx, ggml::mul_mat(ctx, ly.q_w, cur), ly.q_b), d_head, c.n_head, n_pos);
            k = ggml::reshape_3d(ctx, ggml::add(ctx, ggml::mul_mat(ctx, ly.k_w, cur), ly.k_b), d_head, c.n_head, n_pos);
            v = ggml::reshape_3d(ctx, ggml::add(ctx, ggml::mul_mat(ctx, ly.v_w, cur), ly.v_b), d_head, c.n_head, n_pos);
        }
        q = ggml::rope_multi(ctx, q, positions, ggml::NONE, d_head as i32 / 2, sections[..], ggml::ROPE_TYPE_VISION,
                             32768, 10000.0, 1.0, 0.0, 1.0, 32.0, 1.0);
        k = ggml::rope_multi(ctx, k, positions, ggml::NONE, d_head as i32 / 2, sections[..], ggml::ROPE_TYPE_VISION,
                             32768, 10000.0, 1.0, 0.0, 1.0, 32.0, 1.0);
        cur = build_attn(g, c, ly, q, k, v, kq_scale, if full_attn { ggml::NONE } else { window_mask });
        cur = ggml::add(ctx, cur, inpL);
        inpL = cur;
        cur = build_norm(g, c, cur, ly.ln_2_w, ly.ln_2_b, rms);
        cur = build_ffn(g, c, cur, ly);
        cur = ggml::add(ctx, inpL, cur);
        if ly.ds_fc1_w.p != 0 {
            var feat = ggml::reshape_3d(ctx, cur, c.n_embd * 4, n_pos / 4, 1);
            feat = build_norm(g, c, feat, ly.ds_norm_w, ly.ds_norm_b, false);
            feat = build_mlp(g, feat, ly.ds_fc1_w, ly.ds_fc1_b, ly.ds_fc2_w, ly.ds_fc2_b);
            deepstack = if deepstack.p == 0 { feat } else { ggml::concat(ctx, deepstack, feat, 0) };
        }
        inpL = cur;
    }
    if c.post_ln_w.p != 0 { inpL = build_norm(g, c, inpL, c.post_ln_w, c.post_ln_b, rms); }
    var emb = ggml::reshape_3d(ctx, inpL, c.n_embd * 4, n_pos / 4, 1);
    emb = build_mlp(g, emb, c.mm_0_w, c.mm_0_b, c.mm_1_w, c.mm_1_b);
    if deepstack.p != 0 { emb = ggml::concat(ctx, emb, deepstack, 0); }
    var window_idx = ggml::NONE;
    if use_window_attn {
        window_idx = ggml::new_tensor_1d(ctx, ggml::TYPE_I32, n_pos / 4);
        ggml::set_name(window_idx, "window_idx");
        ggml::set_input(window_idx);
        emb = ggml::reshape_2d(ctx, emb, c.projection_dim, n_pos / 4);
        emb = ggml::get_rows(ctx, emb, window_idx);
        emb = ggml::reshape_3d(ctx, emb, c.projection_dim, n_pos / 4, 1);
    }
    ggml::build_forward_expand(g.gf, emb);
    return GraphInputs { inp_raw: inp_raw, positions: positions, emb: emb,
                          window_mask: window_mask, inv_window_idx: inv_window_idx, window_idx: window_idx };
}

// mtmd_graph_lfm3vl: the patches through one kernel, or both frames'
// kernels for a still image, in raster order, RMS-normed; each block a conv
// block (in_proj into three, the first times the third through a 3x3
// depthwise convolution over the patches, if any, times the second,
// out_proj) or an attention one (GQA, q and k normed, the 2D RoPE of
// qwen3vl's positions); the projector's LayerNorm, the 2x2 blocks merged and
// its MLP. positions: 4 per patch, [row, column, row, column].
fn build_lfm3vl(g: G&, c: Clip&) -> GraphInputs {
    let ctx = g.ctx;
    let ps = c.patch_size as i32;
    let n_px = g.nx / c.patch_size;
    let n_py = g.ny / c.patch_size;
    let n_pos = n_px * n_py;
    let n_embd = c.n_embd;
    let d_head = n_embd / c.n_head;
    let kq_scale: f32 = 1.0 / sqrt(d_head as f32);
    let inp_raw = ggml::new_tensor_4d(ctx, ggml::TYPE_F32, g.nx, g.ny, 3, 1);
    ggml::set_name(inp_raw, "inp_raw");
    ggml::set_input(inp_raw);
    var inp = ggml::NONE;
    if c.patch_embd_1.p == 0 {
        inp = ggml::conv_2d(ctx, c.patch_embd, inp_raw, ps, ps, 0, 0, 1, 1);
    } else {
        // build_inp_temporal_merge: a still image is both frames
        guard g.nx % (c.patch_size * 2) == 0 && g.ny % (c.patch_size * 2) == 0 else { abort("lfm3vl: the image must be a multiple of two patches"); }
        inp = ggml::add(ctx, ggml::conv_2d(ctx, c.patch_embd, inp_raw, ps, ps, 0, 0, 1, 1),
                        ggml::conv_2d(ctx, c.patch_embd_1, inp_raw, ps, ps, 0, 0, 1, 1));
    }
    inp = ggml::reshape_2d(ctx, inp, n_pos, n_embd);
    inp = ggml::cont(ctx, ggml::transpose(ctx, inp));
    inp = build_norm(g, c, inp, lfm3vl_embd_norm_w, ggml::NONE, true);
    var inpL = inp;
    let positions = ggml::new_tensor_1d(ctx, ggml::TYPE_I32, n_pos * 4);
    ggml::set_name(positions, "positions");
    ggml::set_input(positions);
    let sections: i32[..4] = [d_head as i32 / 4, d_head as i32 / 4, 0, 0];
    let n_head_kv = lfm3vl_n_head_kv;
    for ly, il in c.layers {
        let cv = lfm3vl_conv[il];
        var cur = build_norm(g, c, inpL, ly.ln_1_w, ly.ln_1_b, true);
        if cv.in_proj_w.p != 0 {
            let proj = mm(c, ctx, cv.in_proj_w, cur);
            let t = ggml::tensor_type(proj);
            let first = ggml::view_2d(ctx, proj, n_embd, n_pos, ggml::nb(proj, 1), 0);
            let middle = ggml::view_2d(ctx, proj, n_embd, n_pos, ggml::nb(proj, 1), ggml::row_size(t, n_embd));
            let third = ggml::view_2d(ctx, proj, n_embd, n_pos, ggml::nb(proj, 1), ggml::row_size(t, 2 * n_embd));
            let gated = ggml::mul(ctx, first, third);
            var conv_out = gated;
            if cv.kernel_w.p != 0 {
                let gated_2d = ggml::cont(ctx, ggml::permute(ctx, ggml::reshape_4d(ctx, gated, n_embd, n_px, n_py, 1), 2, 0, 1, 3));
                conv_out = ggml::conv_2d_dw_direct(ctx, cv.kernel_w, gated_2d, 1, 1, 1, 1, 1, 1);
                conv_out = ggml::cont(ctx, ggml::permute(ctx, conv_out, 1, 2, 0, 3));
                conv_out = ggml::reshape_2d(ctx, conv_out, n_embd, n_pos);
            }
            cur = ggml::mul(ctx, middle, conv_out);
            cur = mm(c, ctx, cv.out_proj_w, cur);
        } else {
            var q = ggml::reshape_3d(ctx, mm(c, ctx, ly.q_w, cur), d_head, c.n_head, n_pos);
            var k = ggml::reshape_3d(ctx, mm(c, ctx, ly.k_w, cur), d_head, n_head_kv, n_pos);
            let v = ggml::reshape_3d(ctx, mm(c, ctx, ly.v_w, cur), d_head, n_head_kv, n_pos);
            if ly.q_norm_w.p != 0 { q = build_norm(g, c, q, ly.q_norm_w, ggml::NONE, true); }
            if ly.k_norm_w.p != 0 { k = build_norm(g, c, k, ly.k_norm_w, ggml::NONE, true); }
            q = ggml::rope_multi(ctx, q, positions, ggml::NONE, d_head as i32 / 2, sections[..], ggml::ROPE_TYPE_VISION,
                                 32768, 1000000.0, 1.0, 0.0, 1.0, 32.0, 1.0);
            k = ggml::rope_multi(ctx, k, positions, ggml::NONE, d_head as i32 / 2, sections[..], ggml::ROPE_TYPE_VISION,
                                 32768, 1000000.0, 1.0, 0.0, 1.0, 32.0, 1.0);
            cur = build_attn(g, c, ly, q, k, v, kq_scale);
        }
        cur = ggml::add(ctx, cur, inpL);
        inpL = cur;
        cur = build_norm(g, c, cur, ly.ln_2_w, ly.ln_2_b, true);
        cur = build_ffn(g, c, cur, ly);
        cur = ggml::add(ctx, inpL, cur);
        inpL = cur;
    }
    // the projector's LayerNorm, with its own eps
    var emb = ggml::add(ctx, ggml::mul(ctx, ggml::norm(ctx, inpL, 1e-6), c.mm_input_norm_w), c.mm_input_norm_b);
    emb = merge_blocks(g, c, emb, n_px, n_py);
    emb = ggml::reshape_3d(ctx, emb, n_embd * 4, n_pos / 4, 1);
    emb = build_mlp(g, emb, c.mm_0_w, c.mm_0_b, c.mm_1_w, c.mm_1_b, true);
    ggml::build_forward_expand(g.gf, emb);
    return GraphInputs { inp_raw: inp_raw, positions: positions, emb: emb,
                          window_mask: ggml::NONE, inv_window_idx: ggml::NONE, window_idx: ggml::NONE };
}

// Qwen2.5-VL's windows (mtmd_subcontext's inputs): the merged tokens grouped
// window after window, idx[token] its place and inv_idx[place] the token,
// and the mask that keeps each patch to its window's; without windows, idx
// the tokens in order.
fn qwen25vl_windows(c: Clip&, nx: i64, ny: i64, idx: i32[>..]&, inv_idx: i32[>..]&, mask: f32[>..]&) {
    let pw = nx / c.patch_size / 2;
    let ph = ny / c.patch_size / 2;
    let n_patches = pw * ph * 4;
    idx.clear();
    idx.resize(pw * ph, 0);
    inv_idx.clear();
    inv_idx.resize(pw * ph, 0);
    mask.clear();
    guard use_windows(c) else {
        for i in pw * ph { idx[i] = i as i32; }
        return;
    }
    let grid = window_px(c) / c.patch_size / 2;
    mask.resize(n_patches * n_patches, -3.4028234663852886e38);
    var dst = 0;
    var row = 0;
    var y = 0;
    while y < ph {
        var x = 0;
        while x < pw {
            let win_h = min(grid, ph - y);
            let win_w = min(grid, pw - x);
            let dst_0 = dst;
            for dy in win_h {
                for dx in win_w {
                    let src = (y + dy) * pw + (x + dx);
                    idx[src] = dst as i32;
                    inv_idx[dst] = src as i32;
                    dst++;
                }
            }
            for _ in win_h * win_w * 4 {
                for j in dst_0 * 4..dst * 4 { mask[row * n_patches + j] = 0.0; }
                row++;
            }
            x += grid;
        }
        y += grid;
    }
}

// Each patch's M-RoPE position, [row, column, row, column], section after
// section, the patches block after block, the blocks in the order of idx
// (mtmd_subcontext's "positions").
fn qwen_vl_positions(c: Clip&, nx: i64, ny: i64, idx: const i32[:], out: i32[>..]&) {
    let pw = nx / c.patch_size / 2;
    let ph = ny / c.patch_size / 2;
    let n = pw * ph * 4;
    out.clear();
    out.resize(4 * n, 0);
    var i = 0;
    for ty in ph {
        for tx in pw {
            for dy in 2 {
                for dx in 2 {
                    let y = (ty * 2 + dy) as i32;
                    let x = (tx * 2 + dx) as i32;
                    let r = idx[i / 4] * 4 + (i % 4) as i32;
                    out[r] = y;
                    out[n + r] = x;
                    out[2 * n + r] = y;
                    out[3 * n + r] = x;
                    i++;
                }
            }
        }
    }
}

// The embeddings of one image (mtmd_subcontext::encode): its pixels
// normalized, [n_mmproj_embd, n_output_tokens] into out.
// Its graph has memory of its own: init_graph's is the text model's, whose
// graph a context keeps between decodes.
// The measure mode of the graphs (mtmd_get_memory_usage's warmup): a graph
// reserved on the scheduler, not computed; the largest buffers each backend
// needed.
var clip_measure = false;
var clip_measure_gpu: i64 = 0;
var clip_measure_cpu: i64 = 0;

fn clip_reserve(c: Clip&, gf: ggml::Graph) {
    if c.sched.p == 0 {
        guard ggml::gallocr_reserve(c.galloc, gf) else { abort("mtmd: failed to reserve the graph"); }
        clip_measure_cpu = max(clip_measure_cpu, ggml::gallocr_get_buffer_size(c.galloc, 0));
        return;
    }
    ggml::sched_reset(c.sched);
    guard ggml::sched_reserve(c.sched, gf) else { abort("mtmd: failed to reserve the graph"); }
    clip_measure_gpu = max(clip_measure_gpu, ggml::sched_get_buffer_size(c.sched, c.gpu_backend));
    clip_measure_cpu = max(clip_measure_cpu, ggml::sched_get_buffer_size(c.sched, c.backend));
}

// get_dummy_batch's image side (hparams.warmup_image_size): the largest image
// the preprocessor makes, as each projector sets it (set_limit_image_tokens,
// set_default_max_tokens, set_warmup_uhd), else the encoder's image size.
fn warmup_image_size(c: Clip&) -> i64 {
    let m = max(1, c.n_merge);
    let area = c.patch_size * c.patch_size * m * m;
    fn by_tokens(n_max_tokens: i64) -> i64 { ceil(sqrt(n_max_tokens as f64)) as i64 * c.patch_size * m }
    // llava-uhd: a slice of slice_size^2 before its edges are rounded to align
    fn uhd(align: i64) -> i64 {
        let side = sqrt((c.image_size * c.image_size / 3 * 4 + align * align) as f64);
        return ceil(side / align as f64) as i64 * align;
    }
    return match c.proj {
        Gemma3, JanusPro, Idefics3, Internvl, Mlp, Ldp, Ldpv2, GlmEdge => c.image_size,
        Lfm2 => sqrt(c.image_max_pixels as f64) as i64,
        Minicpmv => uhd(c.patch_size * m),
        Minicpmv46 => uhd(c.patch_size * 4),
        DeepseekOcr => 1024,
        _ => by_tokens(c.image_max_pixels / area),
    };
}

// The mmproj's worst-case memory that --fit keeps free on the device it fits
// (mtmd_get_memory_usage's share of it): its weights and the compute buffer
// of its warmup graphs, on the GPU; without a GPU, the compute alone, on the
// host (the one target then); 0 for an mmproj kept on the host beside a GPU.
fn mmproj_fit_usage(path: const u8[:], n_threads: i32, flash_attn: bool, use_gpu: bool) -> i64 {
    let gpu = gpu_device() >= 0;
    guard !gpu || use_gpu else { return 0; }
    var v = Clip { .. };
    v.flash_attn = flash_attn;
    clip_track = true;
    clip_tracked.clear();
    clip_tracked_bytes = 0;
    load_clip(v, path, n_threads, gpu);
    clip_measure_gpu = 0;
    clip_measure_cpu = 0;
    if v.proj != Projector.Unknown {
        let side = warmup_image_size(v);
        var img = ImageF32 { nx: side, ny: side, buf: [] };
        img.buf.resize(3 * side * side, 0.0);
        var out: f32[>..] = [];
        clip_measure = true;
        encode_image(v, img, out);
        if v.proj == Projector.DeepseekOcr {
            // warmup_steps: the widest row of tiles too
            var row = ImageF32 { nx: v.tile_size, ny: v.tile_size * v.max_tiles, buf: [] };
            row.buf.resize(3 * row.nx * row.ny, 0.0);
            encode_image(v, row, out);
        }
        clip_measure = false;
    }
    // the audio encoder's warmup (get_dummy_batch: warmup_audio_size frames of its mels)
    var a = Clip { .. };
    if load_audio(a, v) {
        // mem_weights is per model: the audio one takes the vision's fixed-name tensors of
        // load_tensors' common part too (v.class_embd, v.patch_embd.*, v.norm_embd.*)
        let fixed = ["v.class_embd", "v.patch_embd.bias", "v.patch_embd.weight", "v.patch_embd.weight.1", "v.norm_embd.weight", "v.norm_embd.bias"];
        for name in fixed {
            let t = ggml::get_tensor(v.ctx, name);
            if t.p != 0 { clip_tracked_bytes += ggml::nbytes(t); }
        }
        let frames = warmup_audio_frames(a);
        var mel: f32[>..] = [];
        mel.resize(frames * a.n_mel_bins, 0.0);
        var out: f32[>..] = [];
        clip_measure = true;
        encode_audio_once(a, mel, frames, out);
        clip_measure = false;
        free_clip(a);
    }
    clip_track = false;
    free_clip(v);
    // on the host only the compute: the weights' buffer type names no device of the list
    return if gpu { clip_tracked_bytes + clip_measure_gpu } else { clip_measure_cpu };
}

// hparams.warmup_audio_size of each audio encoder: 3000 frames unless it sets its own
fn warmup_audio_frames(a: Clip&) -> i64 {
    return match a.proj {
        HiggsAudio => 400,
        Lfm2a => LFM2A_CHUNK_SECONDS * 16000 / 160 + 1,
        CohereAsrV2 => COHERE_CHUNK_SECONDS * 16000 / 160,
        Lfm3a => LFM3A_MAX_FRAMES,
        _ => 3000,
    };
}

fn encode_image(c: Clip&, img: ImageF32&, out: f32[>..]&) {
    let gctx = ggml::init(CLIP_MAX_NODES * ggml::tensor_overhead() + ggml::graph_overhead_custom(CLIP_MAX_NODES, false), true);
    var g = G { ctx: gctx, gf: ggml::new_graph_custom(gctx, CLIP_MAX_NODES, false), nx: img.nx, ny: img.ny };
    var q = GraphInputs { inp_raw: ggml::NONE, positions: ggml::NONE, emb: ggml::NONE,
                           window_mask: ggml::NONE, inv_window_idx: ggml::NONE, window_idx: ggml::NONE };
    if is_qwen_vl(c) {
        q = build_qwen_vl(g, c);
    } else if c.proj == Projector.Lightonocr {
        q = build_pixtral(g, c);
    } else if c.proj == Projector.DotsOcr {
        q = build_dots_ocr(g, c);
    } else if c.proj == Projector.Paddleocr {
        q = build_paddleocr(g, c);
    } else if c.proj == Projector.Glm4v {
        q = build_glm4v(g, c);
    } else if c.proj == Projector.Magevl {
        q = build_magevl(g, c);
    } else if c.proj == Projector.Youtuvl {
        q = build_youtuvl(g, c);
    } else if c.proj == Projector.DeepseekOcr {
        q = build_deepseekocr(g, c, img.viewsep);
    } else if c.proj == Projector.HunyuanVl {
        q = build_hunyuanvl(g, c);
    } else if c.proj == Projector.Gemma4v {
        q = build_gemma4v(g, c);
    } else if c.proj == Projector.Mlp || c.proj == Projector.Ldp || c.proj == Projector.Ldpv2 || c.proj == Projector.GlmEdge {
        q = build_llava(g, c);
    } else if c.proj == Projector.Minicpmv {
        q = build_minicpmv(g, c);
    } else if c.proj == Projector.Minicpmv46 {
        q = build_minicpmv46(g, c);
    } else if c.proj == Projector.Lfm3vl {
        q = build_lfm3vl(g, c);
    } else {
        q.inp_raw, q.emb = build_siglip(g, c);
    }
    let inp_raw = q.inp_raw;
    let emb = q.emb;
    if clip_measure {
        clip_reserve(c, g.gf);
        ggml::free(gctx);
        return;
    }
    if c.sched.p != 0 {
        ggml::sched_reset(c.sched);
        guard ggml::sched_alloc_graph(c.sched, g.gf) else { abort("mtmd: failed to allocate the graph"); }
    } else {
        guard ggml::gallocr_alloc_graph(c.galloc, g.gf) else { abort("mtmd: failed to allocate the graph"); }
    }
    // the pixels by channel: R, then G, then B
    let n = img.nx * img.ny;
    var planes: f32[>..] = [];
    planes.resize(3 * n, 0.0);
    for i in n {
        planes[i] = img.buf[3 * i];
        planes[n + i] = img.buf[3 * i + 1];
        planes[2 * n + i] = img.buf[3 * i + 2];
    }
    ggml::backend_set_f32(inp_raw, planes);
    if q.rel_local.p != 0 {
        // SAM's relative positions: q - k + size - 1, in its windows and over a tile
        let window = c.attn_window;
        let pos = img.nx / c.patch_size;
        var local: i32[>..] = [];
        for qi in window { for ki in window { local.push((qi - ki + window - 1) as i32); } }
        var global: i32[>..] = [];
        for qi in pos { for ki in pos { global.push((qi - ki + pos - 1) as i32); } }
        ggml::backend_set_i32(q.rel_local, local);
        ggml::backend_set_i32(q.rel_global, global);
    }
    if c.proj == Projector.GlmEdge {
        // the positions 0.. (no CLS token, no patches picked)
        var ids: i32[>..] = [];
        for i in (img.nx / c.patch_size) * (img.ny / c.patch_size) { ids.push(i as i32); }
        ggml::backend_set_i32(q.positions, ids);
    }
    if q.patches.p != 0 {
        // the positions 0.., and the rows of the patches, past the CLS token if any
        let n_patches = (img.nx / c.patch_size) * (img.ny / c.patch_size);
        let off = if c.class_embd.p != 0 { 1 } else { 0 };
        var ids: i32[>..] = [];
        for i in n_patches + off { ids.push(i as i32); }
        ggml::backend_set_i32(q.positions, ids);
        ids.clear();
        for i in n_patches { ids.push((i + off) as i32); }
        ggml::backend_set_i32(q.patches, ids);
    }
    if q.pos_embd.p != 0 {
        var pe: f32[>..] = [];
        hunyuanvl_pos_embd(c, img.nx / c.patch_size, img.ny / c.patch_size, pe);
        ggml::backend_set_f32(q.pos_embd, pe);
    }
    if q.pos_h.p != 0 {
        // each patch's row and column
        let per_row = img.nx / c.patch_size;
        let n_pos = per_row * (img.ny / c.patch_size);
        var ph: i32[>..] = [];
        var pw: i32[>..] = [];
        for i in n_pos {
            ph.push((i / per_row) as i32);
            pw.push((i % per_row) as i32);
        }
        ggml::backend_set_i32(q.pos_h, ph);
        ggml::backend_set_i32(q.pos_w, pw);
    }
    if q.positions.p != 0 && (c.proj == Projector.Mlp || c.proj == Projector.Ldp || c.proj == Projector.Ldpv2 || c.proj == Projector.GlmEdge) {
        // set with the patches above
    } else if q.positions.p != 0 && c.proj == Projector.Minicpmv {
        minicpmv_inputs(c, img.nx / c.patch_size, img.ny / c.patch_size, q);
    } else if q.positions.p != 0 && c.proj == Projector.Minicpmv46 {
        minicpmv46_inputs(c, img.nx / c.patch_size, img.ny / c.patch_size, q);
    } else if q.positions.p != 0 && c.proj == Projector.Magevl {
        // [0, row, column, 0], the patches in 2x2 blocks
        let m = c.n_merge;
        let pw = img.nx / c.patch_size / m;
        let ph = img.ny / c.patch_size / m;
        let n_pos = pw * ph * m * m;
        var ids: i32[>..] = [];
        ids.resize(4 * n_pos, 0);
        var i = 0;
        for ty in ph {
            for tx in pw {
                for dy in m {
                    for dx in m {
                        ids[n_pos + i] = (ty * m + dy) as i32;
                        ids[2 * n_pos + i] = (tx * m + dx) as i32;
                        i++;
                    }
                }
            }
        }
        ggml::backend_set_i32(q.positions, ids);
    } else if q.positions.p != 0 && (c.proj == Projector.DotsOcr || c.proj == Projector.Paddleocr || c.proj == Projector.Lfm3vl) {
        // [row, column, row, column], the patches in raster order
        let pw = img.nx / c.patch_size;
        let ph = img.ny / c.patch_size;
        let n_pos = pw * ph;
        var ids: i32[>..] = [];
        ids.resize(4 * n_pos, 0);
        for i in n_pos {
            ids[i] = (i / pw) as i32;
            ids[n_pos + i] = (i % pw) as i32;
            ids[2 * n_pos + i] = (i / pw) as i32;
            ids[3 * n_pos + i] = (i % pw) as i32;
        }
        ggml::backend_set_i32(q.positions, ids);
    } else if q.positions.p != 0 {
        var idx: i32[>..] = [];
        var inv_idx: i32[>..] = [];
        var mask: f32[>..] = [];
        qwen25vl_windows(c, img.nx, img.ny, idx, inv_idx, mask);
        if q.window_mask.p != 0 {
            ggml::backend_set_i32(q.window_idx, idx);
            ggml::backend_set_i32(q.inv_window_idx, inv_idx);
            if c.flash_attn { ggml::backend_set_f16(q.window_mask, mask); } else { ggml::backend_set_f32(q.window_mask, mask); }
        }
        var ids: i32[>..] = [];
        qwen_vl_positions(c, img.nx, img.ny, idx, ids);
        ggml::backend_set_i32(q.positions, ids);
    }
    ggml::backend_cpu_set_n_threads(c.backend, c.n_threads);
    let status = if c.sched.p != 0 { ggml::sched_graph_compute(c.sched, g.gf) } else { ggml::backend_graph_compute(c.backend, g.gf) };
    guard status == 0 else { abort("mtmd: graph compute failed"); }
    out.clear();
    out.resize(ggml::nelements(emb), 0.0);
    ggml::backend_get_f32(emb, out, 0);
    ggml::free(gctx);
}

//
// audio: whisper's log-mel spectrogram and encoder
//

let LOG_MEL_N_FRAMES = 2048;

// mtmd_audio_log_mel: n_frames frames of the padded samples, a hop apart,
// through the window and the DFT (sin_vals, cos_vals: a turn in frame_size
// steps) to their power spectrum (or its magnitude), the mel filters, floored,
// and log10 (or the natural log); out [n_mel,
// n_frames], mel after mel. A graph of LOG_MEL_N_FRAMES frames at a time,
// on the audio encoder's backends (mtmd_log_mel_build).
fn log_mel(c: Clip&, samples: const f32[:], window: const f32[:], n_frames: i64, sin_vals: const f32[:], cos_vals: const f32[:],
           filters: const f32[:], out: f32[:]) {
    let n_fft_bins = c.audio_n_fft / 2 + 1;
    let frame_size = (n_fft_bins - 1) * 2;
    let n_mel = c.n_mel_bins;
    let hop = c.audio_hop_len;
    // the DFT matrix with the window folded in, the first n_fft_bins rows the real part
    var dft: f32[>..] = [];
    dft.resize(2 * n_fft_bins * frame_size, 0.0);
    for k in n_fft_bins {
        for j in frame_size {
            let q = (j * k) % frame_size;
            dft[k * frame_size + j] = window[j] * cos_vals[q];
            dft[(k + n_fft_bins) * frame_size + j] = window[j] * sin_vals[q];
        }
    }
    let gctx = ggml::init(ggml::tensor_overhead() * 32 + ggml::graph_overhead(), true);
    let gf = ggml::new_graph(gctx);
    let inp_samples = ggml::new_tensor_1d(gctx, ggml::TYPE_F32, (LOG_MEL_N_FRAMES - 1) * hop + frame_size);
    let inp_dft = ggml::new_tensor_2d(gctx, ggml::TYPE_F32, frame_size, 2 * n_fft_bins);
    let inp_filters = ggml::new_tensor_2d(gctx, ggml::TYPE_F32, n_fft_bins, n_mel);
    ggml::set_input(inp_samples);
    ggml::set_input(inp_dft);
    ggml::set_input(inp_filters);
    var cur = ggml::cont(gctx, ggml::view_2d(gctx, inp_samples, frame_size, LOG_MEL_N_FRAMES, hop * 4, 0));
    cur = ggml::mul_mat(gctx, inp_dft, cur);
    ggml::prec_set_src(cur, ggml::PREC_F32, 1);
    cur = ggml::sqr(gctx, cur);
    cur = ggml::add(gctx, ggml::view_2d(gctx, cur, n_fft_bins, LOG_MEL_N_FRAMES, ggml::nb(cur, 1), 0),
                    ggml::view_2d(gctx, cur, n_fft_bins, LOG_MEL_N_FRAMES, ggml::nb(cur, 1), n_fft_bins * 4));
    if c.mel_magnitude { cur = ggml::sqrt(gctx, cur); }
    cur = ggml::mul_mat(gctx, cur, inp_filters);
    ggml::prec_set_src(cur, ggml::PREC_F32, 1);
    cur = if c.mel_floor_add { ggml::scale_bias(gctx, cur, 1.0, c.mel_floor) } else { ggml::clamp(gctx, cur, c.mel_floor, 3.4028234663852886e38) };
    cur = ggml::log(gctx, cur);
    if !c.mel_natural_log {
        let ln10: f32 = log(10.0 as f32);
        cur = ggml::scale(gctx, cur, 1.0 / ln10);
    }
    ggml::set_output(cur);
    ggml::build_forward_expand(gf, cur);
    if c.sched.p != 0 {
        ggml::sched_reset(c.sched);
        guard ggml::sched_alloc_graph(c.sched, gf) else { abort("mtmd_audio_log_mel: failed to allocate compute graph"); }
    } else {
        guard ggml::gallocr_alloc_graph(c.galloc, gf) else { abort("mtmd_audio_log_mel: failed to allocate compute graph"); }
    }
    ggml::backend_cpu_set_n_threads(c.backend, c.n_threads);
    // the last chunk zero-padded, only its first n_cur frames read back
    var chunk: f32[>..] = [];
    chunk.resize(ggml::nelements(inp_samples), 0.0);
    var row: f32[>..] = [];
    var off = 0;
    while off < n_frames {
        let n_cur = min(LOG_MEL_N_FRAMES, n_frames - off);
        let n_samples = (n_cur - 1) * hop + frame_size;
        for i in chunk.len { chunk[i] = 0.0; }
        for i in n_samples { chunk[i] = samples[off * hop + i]; }
        ggml::backend_set_f32(inp_samples, chunk);
        ggml::backend_set_f32(inp_dft, dft);
        ggml::backend_set_f32(inp_filters, filters);
        let status = if c.sched.p != 0 { ggml::sched_graph_compute(c.sched, gf) } else { ggml::backend_graph_compute(c.backend, gf) };
        guard status == 0 else { abort("mtmd_audio_log_mel: graph compute failed"); }
        row.resize(n_cur, 0.0);
        for j in n_mel {
            ggml::backend_get_f32(cur, row, j * (ggml::nb(cur, 1) / 4));
            for i in n_cur { out[j * n_frames + off + i] = row[i]; }
        }
        off += LOG_MEL_N_FRAMES;
    }
    ggml::free(gctx);
}

// The tokens a mel of n_frames frames encodes into: halved by the second
// convolution, then by the average pool; gemma4a's by its two strided
// convolutions (n_output_tokens).
fn n_audio_tokens(c: Clip&, n_frames: i64) -> i64 {
    if c.proj == Projector.Gemma4a { return gemma4a_n_pos(n_frames); }
    if c.proj == Projector.Qwen3a { return qwen3a_tokens_for_frames(n_frames); }
    if c.proj == Projector.Lfm2a || c.proj == Projector.Lfm3a { return (((n_frames + 1) / 2 + 1) / 2 + 1) / 2; }
    // pooled into one speaker embedding
    if c.proj == Projector.Qwen3ttsSpkenc { return 1; }
    if c.proj == Projector.CohereAsrV2 { return (n_frames + 7) / 8; }
    // glma: the frames halved, then stacked (rounded down), with its begin and end
    if c.proj == Projector.Glma { return n_frames / 2 / c.proj_stack_factor + 2; }
    // higgs_audio: the stride-2 convolution, the average pool, the stride-2 depthwise convolution
    if c.proj == Projector.HiggsAudio { return ((n_frames + 1) / 2 / 2 + 1) / 2; }
    var n = (n_frames + 1) / 2;
    if c.proj == Projector.Ultravox || c.proj == Projector.Voxtral {
        // the frames stacked: their number rounded up to the stack's (MTMD_ALIGN)
        let k = c.proj_stack_factor;
        n = (n + k - 1) / k * k / k;
    }
    if c.proj == Projector.Qwen2a { n /= 2; }
    return n;
}

// mtmd_graph_whisper_enc: the mel [n_frames, n_mel] through two
// convolutions with GELU, the transformer over its learned positions, the
// average pool (in build_vit) and Qwen2-Audio's projector.
fn build_whisper(g: G&, c: Clip&) -> ggml::Tensor, ggml::Tensor {
    let ctx = g.ctx;
    let n_frames = g.nx;
    let n_pos = (n_frames + 1) / 2;
    guard ggml::ne(c.pos_embd, 1) >= n_pos else { abort("whisper: more frames than positions"); }
    let inp_raw = ggml::new_tensor_4d(ctx, ggml::TYPE_F32, n_frames, g.ny, 1, 1);
    ggml::set_input(inp_raw);
    var cur = ggml::conv_1d_ph(ctx, c.conv1d_1_w, inp_raw, 1, 1);
    cur = ggml::add(ctx, cur, c.conv1d_1_b);
    cur = ggml::gelu_erf(ctx, cur);
    cur = ggml::conv_1d_ph(ctx, c.conv1d_2_w, cur, 2, 1);
    cur = ggml::add(ctx, cur, c.conv1d_2_b);
    cur = ggml::gelu_erf(ctx, cur);
    let inp = ggml::cont(ctx, ggml::transpose(ctx, cur));
    let pos = ggml::view_2d(ctx, c.pos_embd, ggml::ne(c.pos_embd, 0), n_pos, ggml::nb(c.pos_embd, 1), 0);
    cur = build_vit(g, c, inp, n_pos, pos);
    if c.proj == Projector.Ultravox || c.proj == Projector.Voxtral { cur = build_stack(ctx, cur, c.proj_stack_factor, c.n_embd); }
    match c.proj {
        Ultravox => {
            // UltravoxProjector: an RMS norm, the up product, SwiGLU (the second half through SiLU), an RMS norm, the down product
            cur = ggml::rms_norm(ctx, cur, 1e-6);
            cur = ggml::mul(ctx, cur, c.mm_norm_pre_w);
            cur = mm(c, ctx, c.mm_1_w, cur);
            cur = ggml::swiglu_swapped(ctx, cur);
            cur = ggml::rms_norm(ctx, cur, 1e-6);
            cur = ggml::mul(ctx, cur, c.mm_norm_mid_w);
            cur = mm(c, ctx, c.mm_2_w, cur);
        },
        Voxtral => {
            cur = mm(c, ctx, c.mm_1_w, cur);
            cur = ggml::gelu_erf(ctx, cur);
            cur = mm(c, ctx, c.mm_2_w, cur);
        },
        HiggsAudio => {
            // a depthwise convolution (k 3, stride 2, padding 1) over the frames, then linear, ReLU, linear
            cur = ggml::cont(ctx, ggml::transpose(ctx, cur));
            cur = ggml::conv_1d_dw(ctx, c.downsample_conv_w, cur, 2, 1, 1);
            cur = ggml::cont(ctx, ggml::transpose(ctx, cur));
            cur = ggml::add(ctx, cur, c.downsample_conv_b);
            cur = ggml::add(ctx, mm(c, ctx, c.mm_1_w, cur), c.mm_1_b);
            cur = ggml::relu(ctx, cur);
            cur = ggml::add(ctx, mm(c, ctx, c.mm_2_w, cur), c.mm_2_b);
        },
        Glma => {
            // GLM-ASR: a LayerNorm, the frames stacked, an MLP (GELU, erf), the audio's begin and end around it
            cur = ggml::norm(ctx, cur, c.eps);
            cur = ggml::mul(ctx, cur, c.mm_input_norm_w);
            cur = ggml::add(ctx, cur, c.mm_input_norm_b);
            cur = build_stack(ctx, cur, c.proj_stack_factor, c.n_embd);
            cur = ggml::add(ctx, mm(c, ctx, c.mm_1_w, cur), c.mm_1_b);
            cur = ggml::gelu_erf(ctx, cur);
            cur = ggml::add(ctx, mm(c, ctx, c.mm_2_w, cur), c.mm_2_b);
            cur = ggml::concat(ctx, c.mm_img_begin, cur, 1);
            cur = ggml::concat(ctx, cur, c.mm_img_end, 1);
        },
        _ => {
            cur = mm(c, ctx, c.mm_fc_w, cur);
            cur = ggml::add(ctx, cur, c.mm_fc_b);
        },
    }
    ggml::build_forward_expand(g.gf, cur);
    return inp_raw, cur;
}

// build_stack (StackAudioFrames): the frames' features padded with zeros to
// whole groups of stack_factor frames, each group one row. A difference on
// purpose (ADR 0035): llama.cpp rounds with GGML_PAD, a bit mask right only
// for a power of two, so Ultravox's stride (1280 * 8) loses frames and
// llama.cpp aborts on every input; here the length rounds up truly.
fn build_stack(ctx: ggml::Ctx, cur_in: ggml::Tensor, stack_factor: i64, n_embd: i64) -> ggml::Tensor {
    guard stack_factor > 1 else { return cur_in; }
    var cur = cur_in;
    let total = ggml::nelements(cur);
    let stride = n_embd * stack_factor;
    let padded = (total + stride - 1) / stride * stride;
    let n_pad = padded - total;
    if n_pad > 0 {
        cur = ggml::view_1d(ctx, cur, total, 0);
        cur = ggml::zero_pad(ctx, cur, n_pad as i32, 0, 0, 0);
    }
    // its input is the encoder's F32 output
    return ggml::view_2d(ctx, cur, stride, padded / stride, ggml::row_size(ggml::TYPE_F32, stride), 0);
}

// Qwen3-ASR's mel is cut into chunks of 100 frames, each 13 tokens after
// the three stride-2 convolutions.
let QWEN3A_CHUNK = 100;
let QWEN3A_TOKENS_PER_CHUNK = 13;

// The tokens n_frames frames encode into (qwen3a_tokens_for_frames): 13 per
// whole chunk, the tail halved three times, rounded up.
fn qwen3a_tokens_for_frames(n_frames: i64) -> i64 {
    let n_tail = n_frames % QWEN3A_CHUNK;
    let n_tail_tokens = if n_tail == 0 { 0 } else { (((n_tail + 1) / 2 + 1) / 2 + 1) / 2 };
    return n_frames / QWEN3A_CHUNK * QWEN3A_TOKENS_PER_CHUNK + n_tail_tokens;
}

// mtmd_graph_qwen3a: the mel [n_frames, n_mel] zero-padded to whole chunks
// of 100 frames, each chunk through three stride-2 convolutions with GELU
// (erf), their features projected; the first 13 learned positions added to
// each chunk's tokens; the padding's tokens dropped; the transformer and
// the MLP projector.
fn build_qwen3a(g: G&, c: Clip&) -> ggml::Tensor, ggml::Tensor {
    let ctx = g.ctx;
    let n_pre_pad = g.nx;
    let n_mel = g.ny;
    let inp_raw = ggml::new_tensor_4d(ctx, ggml::TYPE_F32, n_pre_pad, n_mel, 1, 1);
    ggml::set_input(inp_raw);
    // the conv stem (build_conv_stem)
    let n_chunks = (n_pre_pad + QWEN3A_CHUNK - 1) / QWEN3A_CHUNK;
    var inp = inp_raw;
    if n_pre_pad % QWEN3A_CHUNK > 0 { inp = ggml::zero_pad(ctx, inp, (n_chunks * QWEN3A_CHUNK - n_pre_pad) as i32, 0, 0, 0); }
    let n_frames = ggml::ne(inp, 0);
    let f = 4;   // sizeof(float)
    inp = ggml::view_4d(ctx, inp, QWEN3A_CHUNK, n_mel, 1, n_chunks, n_frames * f, QWEN3A_CHUNK * f, QWEN3A_CHUNK * f, 0);
    inp = ggml::cont(ctx, inp);
    fn conv_block(ctx: ggml::Ctx, x: ggml::Tensor, w: ggml::Tensor, b: ggml::Tensor) -> ggml::Tensor {
        let y = ggml::conv_2d(ctx, w, x, 2, 2, 1, 1, 1, 1);
        return ggml::gelu_erf(ctx, ggml::add(ctx, y, ggml::reshape_4d(ctx, b, 1, 1, ggml::ne(y, 2), 1)));
    }
    inp = conv_block(ctx, inp, c.conv2d_1_w, c.conv2d_1_b);
    inp = conv_block(ctx, inp, c.conv2d_2_w, c.conv2d_2_b);
    inp = conv_block(ctx, inp, c.conv2d_3_w, c.conv2d_3_b);
    // [OW, OH, OC, n_chunks] -> [OH, OC, OW, n_chunks] -> [OH*OC, OW*n_chunks]
    inp = ggml::cont(ctx, ggml::permute(ctx, inp, 2, 0, 1, 3));
    inp = ggml::reshape_2d(ctx, inp, ggml::ne(inp, 0) * ggml::ne(inp, 1), ggml::ne(inp, 2) * ggml::ne(inp, 3));
    inp = mm(c, ctx, c.conv_out_w, inp);
    // each chunk's positions start again at 0
    let n_pos = ggml::ne(inp, 1);
    let pe = c.pos_embd;
    let pos_tmp = ggml::view_2d(ctx, pe, ggml::ne(pe, 0), QWEN3A_TOKENS_PER_CHUNK, ggml::nb(pe, 1), 0);
    let tgt = ggml::new_tensor_2d(ctx, ggml::TYPE_F32, ggml::ne(pe, 0), n_pos);
    inp = ggml::add(ctx, inp, ggml::repeat(ctx, pos_tmp, tgt));
    let n_out = qwen3a_tokens_for_frames(n_pre_pad);
    inp = ggml::view_2d(ctx, inp, ggml::ne(inp, 0), n_out, ggml::nb(inp, 1), 0);
    var cur = build_vit(g, c, inp, n_out, ggml::NONE);
    // the projector (build_ffn, GELU with erf)
    cur = ggml::add(ctx, mm(c, ctx, c.mm_1_w, cur), c.mm_1_b);
    cur = ggml::gelu_erf(ctx, cur);
    cur = ggml::add(ctx, mm(c, ctx, c.mm_2_w, cur), c.mm_2_b);
    ggml::build_forward_expand(g.gf, cur);
    return inp_raw, cur;
}

// An audio chunk's mel, n_frames by n_mel, into the embeddings the text model
// reads (n_mmproj_embd per token). lfm3a's: in pieces of LFM3A_MAX_FRAMES
// frames, its state carried from one to the next (encode_audio_pieces), from
// a zero one, a clip from its start.
fn encode_audio(c: Clip&, mel: const f32[:], n_frames: i64, out: f32[>..]&) {
    guard c.proj == Projector.Lfm3a else {
        encode_audio_once(c, mel, n_frames, out);
        return;
    }
    lfm3a_state.clear();
    out.clear();
    var piece: f32[>..] = [];
    var embd: f32[>..] = [];
    var off = 0;
    while off < n_frames {
        let n_cur = min(LFM3A_MAX_FRAMES, n_frames - off);
        piece.clear();
        for r in c.n_mel_bins { piece.append(mel[r * n_frames + off..r * n_frames + off + n_cur]); }
        encode_audio_once(c, piece, n_cur, embd);
        out.append(embd);
        off += LFM3A_MAX_FRAMES;
    }
}

fn encode_audio_once(c: Clip&, mel: const f32[:], n_frames: i64, out: f32[>..]&) {
    let gctx = ggml::init(CLIP_MAX_NODES * ggml::tensor_overhead() + ggml::graph_overhead_custom(CLIP_MAX_NODES, false), true);
    var g = G { ctx: gctx, gf: ggml::new_graph_custom(gctx, CLIP_MAX_NODES, false), nx: n_frames, ny: c.n_mel_bins };
    var q = Gemma4aInputs { inp_raw: ggml::NONE, emb: ggml::NONE, kq_mask: ggml::NONE, pos_emb: ggml::NONE };
    match c.proj {
        Gemma4a => { q = build_gemma4a(g, c); },
        Qwen3a => {
            let inp_raw, emb = build_qwen3a(g, c);
            q.inp_raw = inp_raw;
            q.emb = emb;
        },
        Lfm2a => { q = build_lfm2a(g, c); },
        CohereAsrV2 => { q = build_cohere_asr_v2(g, c); },
        Lfm3a => { q = build_lfm3a(g, c); },
        Qwen3ttsSpkenc => {
            let inp_raw, emb = build_qwen3tts_spkenc(g, c);
            q.inp_raw = inp_raw;
            q.emb = emb;
        },
        _ => {
            let inp_raw, emb = build_whisper(g, c);
            q.inp_raw = inp_raw;
            q.emb = emb;
        },
    }
    let emb = q.emb;
    if clip_measure {
        clip_reserve(c, g.gf);
        ggml::free(gctx);
        return;
    }
    if c.sched.p != 0 {
        ggml::sched_reset(c.sched);
        guard ggml::sched_alloc_graph(c.sched, g.gf) else { abort("mtmd: failed to allocate the graph"); }
    } else {
        guard ggml::gallocr_alloc_graph(c.galloc, g.gf) else { abort("mtmd: failed to allocate the graph"); }
    }
    ggml::backend_set_f32(q.inp_raw, mel);
    if c.proj == Projector.Gemma4a { gemma4a_inputs(c, n_frames, q); }
    if c.proj == Projector.Lfm2a { lfm2a_inputs(n_audio_tokens(c, n_frames), q); }
    if c.proj == Projector.Lfm3a { lfm3a_inputs(c, n_audio_tokens(c, n_frames), q); }
    if c.proj == Projector.CohereAsrV2 {
        // the positions 0.. of the rope
        var pos: i32[>..] = [];
        for i in ggml::ne(q.pos_emb, 0) { pos.push(i as i32); }
        ggml::backend_set_i32(q.pos_emb, pos);
    }
    ggml::backend_cpu_set_n_threads(c.backend, c.n_threads);
    let status = if c.sched.p != 0 { ggml::sched_graph_compute(c.sched, g.gf) } else { ggml::backend_graph_compute(c.backend, g.gf) };
    guard status == 0 else { abort("mtmd: graph compute failed"); }
    // the subcontext's sanity check: the graph gave as many tokens as the chunk counts
    let n_out = ggml::ne(emb, 1);
    let expected = n_audio_tokens(c, n_frames);
    if n_out != expected {
        write_stderr(str("encode: expected output ", expected, " tokens, got ", n_out, "\n"));
        abort("Invalid number of output tokens");
    }
    out.clear();
    out.resize(ggml::nelements(emb), 0.0);
    ggml::backend_get_f32(emb, out, 0);
    if c.proj == Projector.Lfm3a {
        // the state for the next piece, slot by slot
        lfm3a_state.clear();
        for t in lfm3a_state_out {
            let at = lfm3a_state.len;
            lfm3a_state.resize(at + ggml::nelements(t), 0.0);
            ggml::backend_get_f32(t, lfm3a_state[at..], 0);
        }
    }
    ggml::free(gctx);
}

// mtmd_graph_conformer (LFM2-Audio): the mel [n_frames, n_mel] transposed
// into an image, NeMo's subsampling (a convolution, two depthwise and
// pointwise ones, ReLUs, each stride 2), its channels and mels flattened
// and projected; each block a half-step FFN, the attention with Transformer-XL's
// relative positions (pos_bias_u, pos_bias_v, the scores shifted), the
// convolution module (GLU, a depthwise convolution of 9 through ssm_conv for
// its F32 precision, the norm, SiLU) and another half-step FFN, each block
// normed; the adapter. pos_emb: the relative positions' sinusoids, an input.
fn build_lfm2a(g: G&, c: Clip&) -> Gemma4aInputs {
    let ctx = g.ctx;
    let n_frames = g.nx;
    let n_pos_embd = (((((n_frames + 1) / 2) + 1) / 2 + 1) / 2) * 2 - 1;
    let pos_emb = ggml::new_tensor_2d(ctx, ggml::TYPE_F32, 512, n_pos_embd);
    ggml::set_name(pos_emb, "pos_emb");
    ggml::set_input(pos_emb);
    ggml::build_forward_expand(g.gf, pos_emb);
    let inp = ggml::new_tensor_4d(ctx, ggml::TYPE_F32, n_frames, g.ny, 1, 1);
    ggml::set_input(inp);
    let f = lfm2a_front;
    var cur = ggml::cont(ctx, ggml::transpose(ctx, inp));
    cur = ggml::add(ctx, ggml::conv_2d(ctx, f.conv0_w, cur, 2, 2, 1, 1, 1, 1), f.conv0_b);
    cur = ggml::relu(ctx, cur);
    cur = ggml::add(ctx, ggml::conv_2d_dw_direct(ctx, f.conv2_w, cur, 2, 2, 1, 1, 1, 1), f.conv2_b);
    cur = ggml::add(ctx, ggml::conv_2d_direct(ctx, f.conv3_w, cur, 1, 1, 0, 0, 1, 1), f.conv3_b);
    cur = ggml::relu(ctx, cur);
    cur = ggml::add(ctx, ggml::conv_2d_dw_direct(ctx, f.conv5_w, cur, 2, 2, 1, 1, 1, 1), f.conv5_b);
    cur = ggml::add(ctx, ggml::conv_2d_direct(ctx, f.conv6_w, cur, 1, 1, 0, 0, 1, 1), f.conv6_b);
    cur = ggml::relu(ctx, cur);
    cur = ggml::cont(ctx, ggml::permute(ctx, cur, 0, 2, 1, 3));
    cur = ggml::reshape_2d(ctx, cur, ggml::ne(cur, 0) * ggml::ne(cur, 1), ggml::ne(cur, 2));
    cur = ggml::add(ctx, mm(c, ctx, f.out_w, cur), f.out_b);
    let n_head = c.n_head;
    let d_head = c.n_embd / n_head;
    fn norm(x: ggml::Tensor, w: ggml::Tensor, b: ggml::Tensor) -> ggml::Tensor {
        ggml::add(ctx, ggml::mul(ctx, ggml::norm(ctx, x, 1e-5), w), b)
    }
    fn ffn(x: ggml::Tensor, up_w: ggml::Tensor, up_b: ggml::Tensor, down_w: ggml::Tensor, down_b: ggml::Tensor, erf: bool) -> ggml::Tensor {
        var y = ggml::add(ctx, mm(c, ctx, up_w, x), up_b);
        y = if erf { ggml::gelu_erf(ctx, y) } else { ggml::silu(ctx, y) };
        return ggml::add(ctx, mm(c, ctx, down_w, y), down_b);
    }
    for ly in lfm2a_layers {
        var residual = cur;
        // feed_forward1, half a step
        cur = norm(cur, ly.ff_norm_w, ly.ff_norm_b);
        cur = ffn(cur, ly.ff_up_w, ly.ff_up_b, ly.ff_down_w, ly.ff_down_b, false);
        residual = ggml::add(ctx, residual, ggml::scale(ctx, cur, 0.5));
        // self-attention with relative positions
        cur = norm(residual, ly.ln_1_w, ly.ln_1_b);
        var q = ggml::add(ctx, mm(c, ctx, ly.q_w, cur), ly.q_b);
        q = ggml::reshape_3d(ctx, q, d_head, n_head, ggml::ne(q, 1));
        let q_u = ggml::permute(ctx, ggml::add(ctx, q, ly.pos_bias_u), 0, 2, 1, 3);
        let q_v = ggml::permute(ctx, ggml::add(ctx, q, ly.pos_bias_v), 0, 2, 1, 3);
        var k = ggml::add(ctx, mm(c, ctx, ly.k_w, cur), ly.k_b);
        k = ggml::reshape_3d(ctx, k, d_head, n_head, ggml::ne(k, 1));
        k = ggml::cont(ctx, ggml::permute(ctx, k, 0, 2, 1, 3));
        var v = ggml::add(ctx, mm(c, ctx, ly.v_w, cur), ly.v_b);
        v = ggml::reshape_3d(ctx, v, d_head, n_head, ggml::ne(v, 1));
        v = ggml::cont(ctx, ggml::permute(ctx, v, 1, 2, 0, 3));
        var ac = ggml::mul_mat(ctx, q_u, k);
        ac = ggml::cont(ctx, ggml::permute(ctx, ac, 1, 0, 2, 3));
        var p = mm(c, ctx, ly.linear_pos_w, pos_emb);
        p = ggml::reshape_3d(ctx, p, d_head, n_head, ggml::ne(p, 1));
        p = ggml::permute(ctx, p, 0, 2, 1, 3);
        var bd = ggml::mul_mat(ctx, q_v, p);
        bd = ggml::cont(ctx, ggml::permute(ctx, bd, 1, 0, 2, 3));
        // the relative shift
        let pos_len = ggml::ne(bd, 0);
        let q_len = ggml::ne(bd, 1);
        let h = ggml::ne(bd, 2);
        bd = ggml::pad_lr(ctx, bd, 1, 0, 0, 0, 0, 0, 0, 0);
        bd = ggml::reshape_3d(ctx, bd, q_len, pos_len + 1, h);
        bd = ggml::view_3d(ctx, bd, q_len, pos_len, h, ggml::nb(bd, 1), ggml::nb(bd, 2), ggml::nb(bd, 0) * q_len);
        bd = ggml::cont_3d(ctx, bd, pos_len, q_len, h);
        bd = ggml::view_3d(ctx, bd, ggml::ne(ac, 0), ggml::ne(bd, 1), ggml::ne(bd, 2), ggml::nb(bd, 1), ggml::nb(bd, 2), 0);
        var scores = ggml::add(ctx, ac, bd);
        scores = ggml::scale(ctx, scores, 1.0 / sqrt(d_head as f32));
        let attn = ggml::soft_max(ctx, scores);
        var x = ggml::mul_mat(ctx, attn, v);
        x = ggml::permute(ctx, x, 2, 0, 1, 3);
        x = ggml::cont_2d(ctx, x, ggml::ne(x, 0) * ggml::ne(x, 1), ggml::ne(x, 2));
        cur = ggml::add(ctx, mm(c, ctx, ly.o_w, x), ly.o_b);
        residual = ggml::add(ctx, residual, cur);
        cur = norm(residual, ly.norm_conv_w, ly.norm_conv_b);
        // the convolution module
        var y = ggml::add(ctx, mm(c, ctx, ly.conv_pw1_w, cur), ly.conv_pw1_b);
        let d = ggml::ne(y, 0) / 2;
        let gate = ggml::sigmoid(ctx, ggml::cont(ctx, ggml::view_2d(ctx, y, d, ggml::ne(y, 1), ggml::nb(y, 1), d * ggml::nb(y, 0))));
        y = ggml::mul(ctx, ggml::view_2d(ctx, y, d, ggml::ne(y, 1), ggml::nb(y, 1), 0), gate);
        y = ggml::cont(ctx, ggml::transpose(ctx, y));
        y = ggml::zero_pad(ctx, y, 4, 0, 0, 0);
        y = ggml::roll(ctx, y, 4, 0, 0, 0);
        y = ggml::zero_pad(ctx, y, 4, 0, 0, 0);
        y = ggml::ssm_conv(ctx, y, ly.conv_dw_w);
        y = ggml::add(ctx, y, ly.conv_dw_b);
        y = ggml::add(ctx, ggml::mul(ctx, y, ly.conv_norm_w), ly.conv_norm_b);
        y = ggml::silu(ctx, y);
        cur = ggml::add(ctx, mm(c, ctx, ly.conv_pw2_w, y), ly.conv_pw2_b);
        residual = ggml::add(ctx, residual, cur);
        // feed_forward2, half a step
        cur = norm(residual, ly.ff_norm_1_w, ly.ff_norm_1_b);
        cur = ffn(cur, ly.ff_up_1_w, ly.ff_up_1_b, ly.ff_down_1_w, ly.ff_down_1_b, false);
        residual = ggml::add(ctx, residual, ggml::scale(ctx, cur, 0.5));
        cur = norm(residual, ly.ln_2_w, ly.ln_2_b);
    }
    // the audio adapter
    cur = norm(cur, c.mm_0_w, c.mm_0_b);
    cur = ffn(cur, c.mm_1_w, c.mm_1_b, c.mm_3_w, c.mm_3_b, true);
    ggml::build_forward_expand(g.gf, cur);
    return Gemma4aInputs { inp_raw: inp, emb: cur, kq_mask: ggml::NONE, pos_emb: pos_emb };
}

// mtmd_graph_cohere_asr_v2: the mel [n_frames, n_mel] as an image through
// the subsampling (a convolution, then two depthwise and pointwise ones,
// stride 2, SiLU), flattened and projected; each block a half-step gated
// FFN, the attention (q and k normed before NEOX rope), the convolution
// module (GLU, the depthwise convolution through ssm_conv, the folded batch
// norm, SiLU) and another half-step FFN; the final norm and the bridge to
// the decoder. pos_emb holds the rope's positions (I32), an input.
fn build_cohere_asr_v2(g: G&, c: Clip&) -> Gemma4aInputs {
    let ctx = g.ctx;
    let eps = c.eps;
    let n_head = c.n_head;
    let d_head = c.n_embd / n_head;
    let dw_pad = (cohere_conv_kernel - 1) / 2;
    let inp = ggml::new_tensor_4d(ctx, ggml::TYPE_F32, g.nx, g.ny, 1, 1);
    ggml::set_input(inp);
    let f = cohere_front;
    var cur = ggml::cont(ctx, ggml::transpose(ctx, inp));
    cur = ggml::conv_2d(ctx, f.conv0_w, cur, 2, 2, 1, 1, 1, 1);
    cur = ggml::silu(ctx, ggml::add(ctx, cur, f.conv0_b));
    cur = ggml::conv_2d_dw_direct(ctx, f.conv2_w, cur, 2, 2, 1, 1, 1, 1);
    cur = ggml::add(ctx, cur, f.conv2_b);
    cur = ggml::conv_2d(ctx, f.conv3_w, cur, 1, 1, 0, 0, 1, 1);
    cur = ggml::silu(ctx, ggml::add(ctx, cur, f.conv3_b));
    cur = ggml::conv_2d_dw_direct(ctx, f.conv5_w, cur, 2, 2, 1, 1, 1, 1);
    cur = ggml::add(ctx, cur, f.conv5_b);
    cur = ggml::conv_2d(ctx, f.conv6_w, cur, 1, 1, 0, 0, 1, 1);
    cur = ggml::silu(ctx, ggml::add(ctx, cur, f.conv6_b));
    cur = ggml::cont(ctx, ggml::permute(ctx, cur, 0, 2, 1, 3));
    cur = ggml::reshape_2d(ctx, cur, ggml::ne(cur, 0) * ggml::ne(cur, 1), ggml::ne(cur, 2));
    cur = ggml::add(ctx, mm(c, ctx, f.out_w, cur), f.out_b);
    let n_pos = ggml::ne(cur, 1);
    let pos = ggml::new_tensor_1d(ctx, ggml::TYPE_I32, n_pos);
    ggml::set_name(pos, "positions");
    ggml::set_input(pos);
    fn rms(x: ggml::Tensor, w: ggml::Tensor) -> ggml::Tensor { ggml::mul(ctx, ggml::rms_norm(ctx, x, eps), w) }
    fn ffn(x: ggml::Tensor, up_w: ggml::Tensor, up_b: ggml::Tensor, gate_w: ggml::Tensor, gate_b: ggml::Tensor,
           down_w: ggml::Tensor, down_b: ggml::Tensor) -> ggml::Tensor {
        let up = ggml::add(ctx, mm(c, ctx, up_w, x), up_b);
        let gate = ggml::add(ctx, mm(c, ctx, gate_w, x), gate_b);
        return ggml::add(ctx, mm(c, ctx, down_w, ggml::swiglu_split(ctx, gate, up)), down_b);
    }
    for ly in cohere_layers {
        var x = rms(cur, ly.ff_norm_w);
        x = ffn(x, ly.ff_up_w, ly.ff_up_b, ly.ff_gate_w, ly.ff_gate_b, ly.ff_down_w, ly.ff_down_b);
        cur = ggml::add(ctx, cur, ggml::scale(ctx, x, 0.5));
        x = rms(cur, ly.attn.ln_1_w);
        var q = ggml::reshape_3d(ctx, mm(c, ctx, ly.attn.q_w, x), d_head, n_head, n_pos);
        var k = ggml::reshape_3d(ctx, mm(c, ctx, ly.attn.k_w, x), d_head, n_head, n_pos);
        let v = ggml::reshape_3d(ctx, mm(c, ctx, ly.attn.v_w, x), d_head, n_head, n_pos);
        q = rms(q, ly.attn.q_norm_w);
        k = rms(k, ly.attn.k_norm_w);
        q = ggml::rope_ext(ctx, q, pos, ggml::NONE, d_head as i32, ggml::ROPE_TYPE_NEOX, 0, 10000.0, 1.0, 0.0, 1.0, 0.0, 0.0);
        k = ggml::rope_ext(ctx, k, pos, ggml::NONE, d_head as i32, ggml::ROPE_TYPE_NEOX, 0, 10000.0, 1.0, 0.0, 1.0, 0.0, 0.0);
        x = build_attn(g, c, ly.attn, q, k, v, 1.0 / sqrt(d_head as f32));
        cur = ggml::add(ctx, cur, x);
        // the convolution module
        x = rms(cur, ly.norm_conv_w);
        x = ggml::add(ctx, mm(c, ctx, ly.conv_pw1_w, x), ly.conv_pw1_b);
        let d = ggml::ne(x, 0) / 2;
        let val = ggml::view_2d(ctx, x, d, ggml::ne(x, 1), ggml::nb(x, 1), 0);
        let gate = ggml::view_2d(ctx, x, d, ggml::ne(x, 1), ggml::nb(x, 1), d * ggml::nb(x, 0));
        x = ggml::mul(ctx, val, ggml::sigmoid(ctx, gate));
        x = ggml::cont(ctx, ggml::transpose(ctx, x));
        x = ggml::pad_lr(ctx, x, dw_pad as i32, dw_pad as i32, 0, 0, 0, 0, 0, 0);
        x = ggml::ssm_conv(ctx, x, ly.conv_dw_w);
        x = ggml::add(ctx, x, ly.conv_dw_b);
        x = ggml::add(ctx, ggml::mul(ctx, x, ly.conv_norm_w), ly.conv_norm_b);
        x = ggml::silu(ctx, x);
        x = ggml::add(ctx, mm(c, ctx, ly.conv_pw2_w, x), ly.conv_pw2_b);
        cur = ggml::add(ctx, cur, x);
        x = rms(cur, ly.ff_norm_1_w);
        x = ffn(x, ly.ff_up_1_w, ly.ff_up_1_b, ly.ff_gate_1_w, ly.ff_gate_1_b, ly.ff_down_1_w, ly.ff_down_1_b);
        cur = ggml::add(ctx, cur, ggml::scale(ctx, x, 0.5));
    }
    cur = rms(cur, c.post_ln_w);
    cur = mm(c, ctx, c.mm_fc_w, cur);
    ggml::build_forward_expand(g.gf, cur);
    return Gemma4aInputs { inp_raw: inp, emb: cur, kq_mask: ggml::NONE, pos_emb: pos };
}

// The relative positions' sinusoids for n_out tokens (the subcontext's
// pos_emb): from n_out - 1 down to -(n_out - 1), sine and cosine pairs over
// 512 dimensions.
fn lfm2a_inputs(n_out: i64, q: Gemma4aInputs) {
    let d_model = 512;
    let seq_len = n_out * 2 - 1;
    var pe: f32[>..] = [];
    pe.resize(d_model * seq_len, 0.0);
    var inv_freq: f64[>..] = [];
    for i in d_model / 2 { inv_freq.push(exp(-(log(10000.0 as f64) / (d_model as f32) as f64) * ((2.0 as f32 * i as f32) as f64))); }
    for pos in seq_len {
        for i in inv_freq.len {
            let ang = ((n_out - pos - 1) as f64 * inv_freq[i]) as f32;
            pe[pos * d_model + 2 * i] = sin(ang);
            pe[pos * d_model + 2 * i + 1] = cos(ang);
        }
    }
    ggml::backend_set_f32(q.pos_emb, pe);
}

// mtmd_graph_gemma4a's attention: blocks of 12 queries, each seeing 12
// positions back (attention_chunk_size, attention_context_left - 1).
// mtmd_graph_lfm3a::max_frames: the frames of one piece of a longer clip
let LFM3A_MAX_FRAMES = 3000;

// lfm3a's state (list_lfm3a_state_slots: the next position, each strided
// convolution's left column, each short convolution's taps, each attention's
// keys and values of the window): the graph's state_in_ and state_out_
// tensors, slot by slot, and the values between pieces, empty for a zero
// state.
var lfm3a_state_in: ggml::Tensor[>..] = [];
var lfm3a_state_out: ggml::Tensor[>..] = [];
var lfm3a_state: f32[>..] = [];

// mtmd_graph_lfm3a: the mel [n_frames, n_mel] through the downsampler (three
// stride-2 convolutions, their left column from the state, the right edge
// zero-padded, two of them depthwise and pointwise, with SiLU), its
// channels and mels flattened and projected; each block a short
// convolution (in_proj into b, c and x, b * x through the causal depthwise
// kernel after the state's taps, times c, out_proj) or an attention over
// the window (the state's keys and values before this piece's), then the
// gated FFN; the final norm and the projector. The state's outputs are
// computed too, before the embeddings, which stay the last node.
fn build_lfm3a(g: G&, c: Clip&) -> Gemma4aInputs {
    let ctx = g.ctx;
    let n_mel = g.ny;
    let n_embd = c.n_embd;
    let n_head = c.n_head;
    let n_head_kv = lfm3a_n_head_kv;
    let d_head = n_embd / n_head;
    let kq_scale: f32 = 1.0 / sqrt(d_head as f32);
    let prefix = lfm3a_window - 1;
    let f = lfm3a_front;
    let n_ch = ggml::ne(f.conv0_w, 3);
    lfm3a_state_in.clear();
    lfm3a_state_out.clear();
    fn slot(name: const u8[:], ne0: i64, ne1: i64) {
        let t = ggml::new_tensor_2d(ctx, ggml::TYPE_F32, ne0, ne1);
        ggml::set_name(t, str("state_in_", name));
        ggml::set_input(t);
        lfm3a_state_in.push(t);
        lfm3a_state_out.push(ggml::NONE);
    }
    slot("pos", 1, 1);
    slot("ds0", 1, n_mel);
    slot("ds1", 1, (n_mel / 2) * n_ch);
    slot("ds2", 1, (n_mel / 4) * n_ch);
    // each block's first slot
    var first_slot: i64[>..] = [];
    for b, il in lfm3a_blocks {
        first_slot.push(lfm3a_state_in.len);
        if b.conv.kernel_w.p != 0 {
            slot(str("conv_", il), ggml::ne(b.conv.kernel_w, 0) - 1, n_embd);
        } else {
            slot(str("k_", il), ggml::ne(b.attn.k_w, 1), prefix);
            slot(str("v_", il), ggml::ne(b.attn.v_w, 1), prefix);
        }
    }
    // the state's outputs in the order the graph makes them
    var out_order: i64[>..] = [];
    fn state_out_of(i: i64, t: ggml::Tensor) {
        lfm3a_state_out[i] = t;
        out_order.push(i);
    }
    fn conv_down(x_in: ggml::Tensor, i: i64, w: ggml::Tensor, b: ggml::Tensor, depthwise: bool) -> ggml::Tensor {
        let left = ggml::reshape_4d(ctx, lfm3a_state_in[i], 1, ggml::ne(x_in, 1), ggml::ne(x_in, 2), 1);
        var x = ggml::concat(ctx, left, x_in, 0);
        let last = ggml::view_4d(ctx, x, 1, ggml::ne(x, 1), ggml::ne(x, 2), 1, ggml::nb(x, 1), ggml::nb(x, 2), ggml::nb(x, 3),
                                 (ggml::ne(x, 0) - 1) * ggml::nb(x, 0));
        state_out_of(i, ggml::reshape_2d(ctx, ggml::cont(ctx, last), 1, ggml::ne(x, 1) * ggml::ne(x, 2)));
        x = ggml::pad_lr(ctx, x, 0, 1, 0, 0, 0, 0, 0, 0);
        x = if depthwise { ggml::conv_2d_dw_direct(ctx, w, x, 2, 2, 0, 1, 1, 1) } else { ggml::conv_2d(ctx, w, x, 2, 2, 0, 1, 1, 1) };
        return ggml::add(ctx, x, b);
    }
    let inp_raw = ggml::new_tensor_4d(ctx, ggml::TYPE_F32, g.nx, n_mel, 1, 1);
    ggml::set_name(inp_raw, "inp_raw");
    ggml::set_input(inp_raw);
    var cur = conv_down(inp_raw, 1, f.conv0_w, f.conv0_b, false);
    cur = ggml::silu(ctx, cur);
    cur = conv_down(cur, 2, f.conv2_w, f.conv2_b, true);
    cur = ggml::add(ctx, ggml::conv_2d_direct(ctx, f.conv3_w, cur, 1, 1, 0, 0, 1, 1), f.conv3_b);
    cur = ggml::silu(ctx, cur);
    cur = conv_down(cur, 3, f.conv5_w, f.conv5_b, true);
    cur = ggml::add(ctx, ggml::conv_2d_direct(ctx, f.conv6_w, cur, 1, 1, 0, 0, 1, 1), f.conv6_b);
    cur = ggml::silu(ctx, cur);
    // [n_pos, n_mel/8, n_ch] -> [n_ch * n_mel/8, n_pos]
    let n_pos = ggml::ne(cur, 0);
    cur = ggml::reshape_2d(ctx, cur, n_pos, ggml::ne(cur, 1) * ggml::ne(cur, 2));
    cur = ggml::cont(ctx, ggml::transpose(ctx, cur));
    cur = ggml::add(ctx, mm(c, ctx, f.out_w, cur), f.out_b);
    let positions = ggml::new_tensor_1d(ctx, ggml::TYPE_I32, n_pos);
    ggml::set_name(positions, "positions");
    ggml::set_input(positions);
    state_out_of(0, ggml::scale_bias(ctx, lfm3a_state_in[0], 1.0, n_pos as f32));
    // the causal mask with a sliding window, of all the attentions
    let kq_mask = ggml::new_tensor_2d(ctx, if c.flash_attn { ggml::TYPE_F16 } else { ggml::TYPE_F32 }, prefix + n_pos, n_pos);
    ggml::set_name(kq_mask, "inp_attn_mask");
    ggml::set_input(kq_mask);
    var inpL = cur;
    for b, il in lfm3a_blocks {
        let ly = b.attn;
        let i = first_slot[il];
        cur = build_norm(g, c, inpL, ly.ln_1_w, ggml::NONE, true);
        if b.conv.kernel_w.p != 0 {
            let bcx = mm(c, ctx, b.conv.in_proj_w, cur);
            let t = ggml::tensor_type(bcx);
            let bb = ggml::view_2d(ctx, bcx, n_embd, n_pos, ggml::nb(bcx, 1), 0);
            let cc = ggml::view_2d(ctx, bcx, n_embd, n_pos, ggml::nb(bcx, 1), ggml::row_size(t, n_embd));
            let xx = ggml::view_2d(ctx, bcx, n_embd, n_pos, ggml::nb(bcx, 1), ggml::row_size(t, 2 * n_embd));
            var bx = ggml::cont(ctx, ggml::transpose(ctx, ggml::mul(ctx, bb, xx)));
            let d_conv = ggml::ne(b.conv.kernel_w, 0) - 1;
            bx = ggml::concat(ctx, lfm3a_state_in[i], bx, 0);
            state_out_of(i, ggml::cont(ctx, ggml::view_2d(ctx, bx, d_conv, n_embd, ggml::nb(bx, 1), n_pos * ggml::nb(bx, 0))));
            bx = ggml::reshape_3d(ctx, bx, ggml::ne(bx, 0), n_embd, 1);
            cur = ggml::ssm_conv(ctx, bx, b.conv.kernel_w);
            cur = ggml::reshape_2d(ctx, cur, n_embd, n_pos);
            cur = ggml::mul(ctx, cc, cur);
            cur = mm(c, ctx, b.conv.out_proj_w, cur);
        } else {
            var q = ggml::reshape_3d(ctx, mm(c, ctx, ly.q_w, cur), d_head, n_head, n_pos);
            var k = ggml::reshape_3d(ctx, mm(c, ctx, ly.k_w, cur), d_head, n_head_kv, n_pos);
            let v = ggml::reshape_3d(ctx, mm(c, ctx, ly.v_w, cur), d_head, n_head_kv, n_pos);
            q = build_norm(g, c, q, ly.q_norm_w, ggml::NONE, true);
            k = build_norm(g, c, k, ly.k_norm_w, ggml::NONE, true);
            q = ggml::rope_ext(ctx, q, positions, ggml::NONE, d_head as i32, ggml::ROPE_TYPE_NEOX, 0, 1000000.0, 1.0, 0.0, 1.0, 0.0, 0.0);
            k = ggml::rope_ext(ctx, k, positions, ggml::NONE, d_head as i32, ggml::ROPE_TYPE_NEOX, 0, 1000000.0, 1.0, 0.0, 1.0, 0.0, 0.0);
            // the cached window in front, this piece's tail kept for the next
            let n_embd_kv = d_head * n_head_kv;
            let kk = ggml::concat(ctx, lfm3a_state_in[i], ggml::reshape_2d(ctx, k, n_embd_kv, n_pos), 1);
            let vv = ggml::concat(ctx, lfm3a_state_in[i + 1], ggml::reshape_2d(ctx, v, n_embd_kv, n_pos), 1);
            state_out_of(i, ggml::cont(ctx, ggml::view_2d(ctx, kk, n_embd_kv, prefix, ggml::nb(kk, 1), n_pos * ggml::nb(kk, 1))));
            state_out_of(i + 1, ggml::cont(ctx, ggml::view_2d(ctx, vv, n_embd_kv, prefix, ggml::nb(vv, 1), n_pos * ggml::nb(vv, 1))));
            cur = build_attn(g, c, ly, q, ggml::reshape_3d(ctx, kk, d_head, n_head_kv, prefix + n_pos),
                             ggml::reshape_3d(ctx, vv, d_head, n_head_kv, prefix + n_pos), kq_scale, kq_mask);
        }
        cur = ggml::add(ctx, cur, inpL);
        inpL = cur;
        cur = build_norm(g, c, cur, ly.ln_2_w, ggml::NONE, true);
        cur = build_ffn(g, c, cur, ly);
        cur = ggml::add(ctx, inpL, cur);
        inpL = cur;
    }
    cur = build_norm(g, c, inpL, c.post_ln_w, ggml::NONE, true);
    // the projector: LayerNorm, Linear, GELU, Linear
    cur = ggml::add(ctx, ggml::mul(ctx, ggml::norm(ctx, cur, 1e-5), c.mm_0_w), c.mm_0_b);
    cur = build_mlp(g, cur, c.mm_1_w, c.mm_1_b, c.mm_3_w, c.mm_3_b, true);
    for i in out_order {
        let t = lfm3a_state_out[i];
        ggml::set_output(t);
        ggml::build_forward_expand(g.gf, t);
    }
    ggml::build_forward_expand(g.gf, cur);
    return Gemma4aInputs { inp_raw: inp_raw, emb: cur, kq_mask: kq_mask, pos_emb: positions };
}

// lfm3a's inputs: the state (zero, or the last piece's), the positions from
// its base on, and the causal mask of the window over [the cached window |
// this piece]: key j holds position base - prefix + j.
fn lfm3a_inputs(c: Clip&, n_pos: i64, q: Gemma4aInputs) {
    var base = 0;
    var vals: f32[>..] = [];
    var at = 0;
    for t in lfm3a_state_in {
        let n = ggml::nelements(t);
        vals.clear();
        if lfm3a_state.len == 0 { vals.resize(n, 0.0); } else { vals.append(lfm3a_state[at..at + n]); }
        if at == 0 { base = vals[0] as i64; }
        ggml::backend_set_f32(t, vals);
        at += n;
    }
    var pos: i32[>..] = [];
    for i in n_pos { pos.push((base + i) as i32); }
    ggml::backend_set_i32(q.pos_emb, pos);
    let window = lfm3a_window;
    let prefix = window - 1;
    let n_kv = prefix + n_pos;
    var mask: f32[>..] = [];
    mask.resize(n_kv * n_pos, NEG_INF);
    for qi in n_pos {
        for j in max(0, qi + prefix - window + 1)..qi + prefix + 1 {
            if base - prefix + j >= 0 { mask[qi * n_kv + j] = 0.0; }
        }
    }
    if c.flash_attn { ggml::backend_set_f16(q.kq_mask, mask); } else { ggml::backend_set_f32(q.kq_mask, mask); }
}

let NEG_INF: f32 = -1.0 / 0.0;

let GEMMA4A_CHUNK = 12;
let GEMMA4A_MAX_PAST = 12;

// The positions gemma4a's two stride-2 convolutions leave of n_frames.
fn gemma4a_n_pos(n_frames: i64) -> i64 {
    var n = n_frames;
    for _ in 2 { n = (n - 1) / 2 + 1; }
    return n;
}

struct Gemma4aInputs { inp_raw: ggml::Tensor, emb: ggml::Tensor, kq_mask: ggml::Tensor, pos_emb: ggml::Tensor }

// gemma4a's graph's state inputs (state_in_*, list_gemma4a_state_slots),
// zero without a stream: a cold start
var gemma4a_state_in: ggml::Tensor[>..] = [];

var gemma4a_state_out: ggml::Tensor[>..] = [];

fn state_out(t: ggml::Tensor, name: const u8[:]) {
    ggml::set_name(t, str("state_out_", name));
    gemma4a_state_out.push(t);
}

fn gemma4a_state(g: G&, name: const u8[:], ne0: i64, ne1: i64) -> ggml::Tensor {
    let t = ggml::new_tensor_2d(g.ctx, ggml::TYPE_F32, ne0, ne1);
    ggml::set_name(t, str("state_in_", name));
    ggml::set_input(t);
    gemma4a_state_in.push(t);
    return t;
}

// mtmd_graph_gemma4a: the mel [n_frames, n_mel] through the subsampling (two
// stride-2 convolutions, their left context from the state), the conformer
// blocks (half-step FFN, local attention over blocks with relative
// positions, a causal depthwise convolution, half-step FFN), the output
// projection and the embedder. The state's outputs are computed too, before
// the embeddings, which stay the last node.
fn build_gemma4a(g: G&, c: Clip&) -> Gemma4aInputs {
    let ctx = g.ctx;
    let res_weight: f32 = 0.5;
    let eps: f32 = 1e-6;
    let n_head = c.n_head;
    let d_head = c.n_embd / n_head;
    let n_mel = c.n_mel_bins;
    let n_ch = ggml::ne(c.sscp_conv_0_w, 3);
    gemma4a_state_in.clear();
    let st_pos = gemma4a_state(g, "pos", 1, 1);
    let st_sscp_0 = gemma4a_state(g, "sscp_0", n_mel, 1);
    let st_sscp_1 = gemma4a_state(g, "sscp_1", (n_mel - 1) / 2 + 1, n_ch);
    var st_k: ggml::Tensor[>..] = [];
    var st_v: ggml::Tensor[>..] = [];
    var st_conv: ggml::Tensor[>..] = [];
    for il in conformer.len {
        let ly = conformer[il];
        let has_attn = ly.q_w.p != 0 && ly.k_w.p != 0 && ly.v_w.p != 0 && ly.o_w.p != 0;
        let has_conv = ly.norm_conv_w.p != 0 && ly.conv_pw1_w.p != 0 && ly.conv_dw_w.p != 0 && ly.conv_pw2_w.p != 0;
        st_k.push(if has_attn { gemma4a_state(g, str("k_", il), ggml::ne(ly.k_w, 1), GEMMA4A_MAX_PAST) } else { ggml::NONE });
        st_v.push(if has_attn { gemma4a_state(g, str("v_", il), ggml::ne(ly.v_w, 1), GEMMA4A_MAX_PAST) } else { ggml::NONE });
        st_conv.push(if has_conv { gemma4a_state(g, str("conv_", il), ggml::ne(ly.conv_dw_w, 0) - 1, ggml::ne(ly.conv_dw_w, 1)) } else { ggml::NONE });
    }
    gemma4a_state_out.clear();

    let inp_raw = ggml::new_tensor_4d(ctx, ggml::TYPE_F32, g.nx, g.ny, 1, 1);
    ggml::set_name(inp_raw, "inp_raw");
    ggml::set_input(inp_raw);
    var cur = ggml::cont(ctx, ggml::transpose(ctx, inp_raw));

    // the subsampling (padding 1, as PyTorch's); in time the left pad is the state
    for i in 2 {
        let st = if i == 0 { st_sscp_0 } else { st_sscp_1 };
        let conv_w = if i == 0 { c.sscp_conv_0_w } else { c.sscp_conv_1_w };
        let conv_b = if i == 0 { c.sscp_conv_0_b } else { c.sscp_conv_1_b };
        let norm_w = if i == 0 { c.sscp_norm_0_w } else { c.sscp_norm_1_w };
        let left = ggml::reshape_3d(ctx, st, ggml::ne(cur, 0), 1, ggml::ne(cur, 2));
        cur = ggml::concat(ctx, left, cur, 1);
        let last = ggml::view_3d(ctx, cur, ggml::ne(cur, 0), 1, ggml::ne(cur, 2), ggml::nb(cur, 1), ggml::nb(cur, 2),
                                 (ggml::ne(cur, 1) - 1) * ggml::nb(cur, 1));
        state_out(ggml::reshape_2d(ctx, ggml::cont(ctx, last), ggml::ne(cur, 0), ggml::ne(cur, 2)), str("sscp_", i));
        cur = ggml::pad_lr(ctx, cur, 0, 0, 0, 1, 0, 0, 0, 0);
        cur = ggml::conv_2d(ctx, conv_w, cur, 2, 2, 1, 0, 1, 1);
        if conv_b.p != 0 { cur = ggml::add(ctx, cur, conv_b); }
        // nn.LayerNorm over the channels
        if norm_w.p != 0 {
            cur = ggml::cont(ctx, ggml::permute(ctx, cur, 1, 2, 0, 3));
            cur = ggml::norm(ctx, cur, eps);
            cur = ggml::mul(ctx, cur, norm_w);
            cur = ggml::cont(ctx, ggml::permute(ctx, cur, 2, 0, 1, 3));
        }
        cur = ggml::relu(ctx, cur);
    }
    // [freq, time, ch] -> [ch * freq, time]
    cur = ggml::cont(ctx, ggml::permute(ctx, cur, 1, 2, 0, 3));
    cur = ggml::reshape_2d(ctx, cur, ggml::ne(cur, 0) * ggml::ne(cur, 1), ggml::ne(cur, 2));
    cur = mm(c, ctx, c.sscp_inp_proj_w, cur);
    if c.sscp_inp_proj_b.p != 0 { cur = ggml::add(ctx, cur, c.sscp_inp_proj_b); }

    let n_pos = ggml::ne(cur, 1);
    state_out(ggml::scale_bias(ctx, st_pos, 1.0, n_pos), "pos");

    let C = GEMMA4A_CHUNK;
    let P = GEMMA4A_MAX_PAST;
    let S = C + P;
    let R = P + 1;
    let B = (n_pos + C - 1) / C;
    let pad_seq = B * C - n_pos;
    let pos_emb = ggml::new_tensor_2d(ctx, ggml::TYPE_F32, n_head * d_head, R);
    ggml::set_name(pos_emb, "pos_emb");
    ggml::set_input(pos_emb);
    let kq_mask = ggml::new_tensor_3d(ctx, ggml::TYPE_F32, S, C, B);
    ggml::set_name(kq_mask, "kq_mask");
    ggml::set_input(kq_mask);

    for il in conformer.len {
        let ly = conformer[il];
        var residual = cur;

        if ly.ff_norm_w.p != 0 && ly.ff_up_w.p != 0 && ly.ff_down_w.p != 0 {
            cur = build_norm(g, c, cur, ly.ff_norm_w, ggml::NONE, true);
            cur = build_ffn(g, c, cur, ClipLayer { ff_up_w: ly.ff_up_w, ff_down_w: ly.ff_down_w, .. });
            if ly.ff_post_norm_w.p != 0 { cur = build_norm(g, c, cur, ly.ff_post_norm_w, ggml::NONE, true); }
            residual = ggml::add(ctx, residual, ggml::scale(ctx, cur, res_weight));
        }

        if st_k[il].p != 0 {
            let q_scale: f32 = (1.0 / sqrt(d_head as f32)) / log(2.0 as f32);
            let k_scale: f32 = log(1.0 + exp(1.0 as f32)) / log(2.0 as f32);
            let softcap: f32 = 50.0;
            let attn_norm_w = if ly.attn_pre_norm_w.p != 0 { ly.attn_pre_norm_w } else { ly.ln_1_w };
            cur = if attn_norm_w.p != 0 { build_norm(g, c, residual, attn_norm_w, ggml::NONE, true) } else { residual };
            var q = mm(c, ctx, ly.q_w, cur);
            var k = mm(c, ctx, ly.k_w, cur);
            var v = mm(c, ctx, ly.v_w, cur);
            q = ggml::reshape_3d(ctx, q, d_head, n_head, n_pos);
            k = ggml::reshape_3d(ctx, k, d_head, n_head, n_pos);
            v = ggml::reshape_3d(ctx, v, d_head, n_head, n_pos);
            q = ggml::scale(ctx, q, q_scale);
            if ly.per_dim_scale_w.p != 0 { q = ggml::mul(ctx, q, ggml::reshape_3d(ctx, ly.per_dim_scale_w, d_head, 1, 1)); }
            k = ggml::scale(ctx, k, k_scale);
            if ly.per_dim_k_scale_w.p != 0 { k = ggml::mul(ctx, k, ggml::reshape_3d(ctx, ly.per_dim_k_scale_w, d_head, 1, 1)); }

            // the queries in blocks: [D, H, N] padded to B * C -> [D, C, B, H]
            q = ggml::zero_pad(ctx, q, 0, 0, pad_seq as i32, 0);
            q = ggml::reshape_4d(ctx, q, d_head, n_head, C, B);
            q = ggml::cont(ctx, ggml::permute(ctx, q, 0, 3, 1, 2));

            // each block's keys and values: the P cached positions in front, padded
            // to S * B, viewed with a stride of C positions between the blocks
            fn extract_blocks(t_in: ggml::Tensor, st: ggml::Tensor, name: const u8[:]) -> ggml::Tensor {
                var t = ggml::concat(ctx, ggml::reshape_3d(ctx, st, d_head, n_head, P), t_in, 2);
                let tail = ggml::view_3d(ctx, t, d_head, n_head, P, ggml::nb(t, 1), ggml::nb(t, 2), n_pos * ggml::nb(t, 2));
                state_out(ggml::reshape_2d(ctx, ggml::cont(ctx, tail), d_head * n_head, P), name);
                t = ggml::pad_lr(ctx, t, 0, 0, 0, 0, 0, (S * B - P - n_pos) as i32, 0, 0);
                t = ggml::view_4d(ctx, t, d_head, n_head, S, B, ggml::nb(t, 1), ggml::nb(t, 2), C * ggml::nb(t, 2), 0);
                return ggml::cont(ctx, t);
            }
            var kblk = extract_blocks(k, st_k[il], str("k_", il));
            kblk = ggml::cont(ctx, ggml::permute(ctx, kblk, 0, 3, 1, 2));   // [D, S, B, H]
            var vblk = extract_blocks(v, st_v[il], str("v_", il));
            vblk = ggml::cont(ctx, ggml::permute(ctx, vblk, 1, 3, 0, 2));   // [S, D, B, H]

            var scores = ggml::mul_mat(ctx, kblk, q);   // [S, C, B, H]
            if ly.attn_k_rel_w.p != 0 {
                // the relative positions [n_embd, R] projected -> [D, R, H]
                var p = ggml::mul_mat(ctx, ly.attn_k_rel_w, pos_emb);
                p = ggml::reshape_3d(ctx, p, d_head, n_head, R);
                p = ggml::cont(ctx, ggml::permute(ctx, p, 0, 2, 1, 3));
                let q_flat = ggml::reshape_3d(ctx, q, d_head, C * B, n_head);
                var bd = ggml::mul_mat(ctx, p, q_flat);   // [R, C * B, H]
                bd = ggml::reshape_4d(ctx, bd, R, C, B, n_head);
                // the blocked relative shift (Transformer-XL's appendix B)
                bd = ggml::zero_pad(ctx, bd, (S + 1 - R) as i32, 0, 0, 0);
                bd = ggml::reshape_3d(ctx, bd, (S + 1) * C, B, n_head);
                bd = ggml::view_3d(ctx, bd, C * S, B, n_head, ggml::nb(bd, 1), ggml::nb(bd, 2), 0);
                bd = ggml::cont(ctx, bd);
                bd = ggml::reshape_4d(ctx, bd, S, C, B, n_head);
                scores = ggml::add(ctx, scores, bd);
            }
            scores = ggml::scale(ctx, scores, 1.0 / softcap);
            scores = ggml::tanh(ctx, scores);
            scores = ggml::scale(ctx, scores, softcap);
            scores = ggml::add(ctx, scores, kq_mask);
            let attn = ggml::soft_max(ctx, scores);
            var x = ggml::mul_mat(ctx, vblk, attn);   // [D, C, B, H]
            x = ggml::cont(ctx, ggml::permute(ctx, x, 0, 2, 3, 1));
            x = ggml::cont_2d(ctx, x, d_head * n_head, C * B);
            if pad_seq > 0 {
                x = ggml::view_2d(ctx, x, d_head * n_head, n_pos, ggml::nb(x, 1), 0);
                x = ggml::cont(ctx, x);
            }
            x = mm(c, ctx, ly.o_w, x);
            if ly.o_b.p != 0 { x = ggml::add(ctx, x, ly.o_b); }
            if ly.attn_post_norm_w.p != 0 { x = build_norm(g, c, x, ly.attn_post_norm_w, ggml::NONE, true); }
            residual = ggml::add(ctx, residual, x);
        }

        if st_conv[il].p != 0 {
            cur = build_norm(g, c, residual, ly.norm_conv_w, ggml::NONE, true);
            var x = mm(c, ctx, ly.conv_pw1_w, cur);
            // GLU
            let d = ggml::ne(x, 0) / 2;
            let gate = ggml::sigmoid(ctx, ggml::cont(ctx, ggml::view_2d(ctx, x, d, ggml::ne(x, 1), ggml::nb(x, 1), d * ggml::nb(x, 0))));
            x = ggml::mul(ctx, ggml::view_2d(ctx, x, d, ggml::ne(x, 1), ggml::nb(x, 1), 0), gate);
            x = ggml::cont(ctx, ggml::transpose(ctx, x));
            // the causal depthwise convolution, its left context from the state
            let d_conv = ggml::ne(ly.conv_dw_w, 0) - 1;
            x = ggml::concat(ctx, st_conv[il], x, 0);
            state_out(ggml::cont(ctx, ggml::view_2d(ctx, x, d_conv, ggml::ne(x, 1), ggml::nb(x, 1), n_pos * ggml::nb(x, 0))), str("conv_", il));
            x = ggml::ssm_conv(ctx, x, ly.conv_dw_w);
            if ly.conv_dw_b.p != 0 { x = ggml::add(ctx, x, ly.conv_dw_b); }
            if ly.conv_norm_w.p != 0 {
                x = ggml::rms_norm(ctx, x, eps);
                x = ggml::mul(ctx, x, ly.conv_norm_w);
            }
            x = ggml::silu(ctx, x);
            x = mm(c, ctx, ly.conv_pw2_w, x);
            residual = ggml::add(ctx, residual, x);
        }

        if ly.ff_norm_1_w.p != 0 && ly.ff_up_1_w.p != 0 && ly.ff_down_1_w.p != 0 {
            cur = build_norm(g, c, residual, ly.ff_norm_1_w, ggml::NONE, true);
            cur = build_ffn(g, c, cur, ClipLayer { ff_up_w: ly.ff_up_1_w, ff_down_w: ly.ff_down_1_w, .. });
            if ly.ff_post_norm_1_w.p != 0 { cur = build_norm(g, c, cur, ly.ff_post_norm_1_w, ggml::NONE, true); }
            residual = ggml::add(ctx, residual, ggml::scale(ctx, cur, res_weight));
        }

        cur = if ly.ln_2_w.p != 0 { build_norm(g, c, residual, ly.ln_2_w, ggml::NONE, true) } else { residual };
    }

    if c.audio_out_proj_w.p != 0 {
        cur = mm(c, ctx, c.audio_out_proj_w, cur);
        if c.audio_out_proj_b.p != 0 { cur = ggml::add(ctx, cur, c.audio_out_proj_b); }
    }
    // the embedder
    cur = ggml::rms_norm(ctx, cur, eps);
    if c.mm_soft_emb_norm_w.p != 0 { cur = ggml::mul(ctx, cur, c.mm_soft_emb_norm_w); }
    if c.mm_input_proj_w.p != 0 { cur = mm(c, ctx, c.mm_input_proj_w, cur); }

    for t in gemma4a_state_out {
        ggml::set_output(t);
        ggml::build_forward_expand(g.gf, t);
    }
    ggml::build_forward_expand(g.gf, cur);
    return Gemma4aInputs { inp_raw: inp_raw, emb: cur, kq_mask: kq_mask, pos_emb: pos_emb };
}

// gemma4a's inputs without a stream (no cached positions): the blocks'
// causal mask [S, C, B] and the sinusoidal relative positions 12 .. 0.
fn gemma4a_inputs(c: Clip&, n_frames: i64, q: Gemma4aInputs) {
    let n_pos = gemma4a_n_pos(n_frames);
    let C = GEMMA4A_CHUNK;
    let P = GEMMA4A_MAX_PAST;
    let S = C + P;
    let B = (n_pos + C - 1) / C;
    var mask: f32[>..] = [];
    mask.resize(S * C * B, -1e9);
    for b in B {
        for qi in C {
            let gq = b * C + qi;
            for k in S {
                let gk = b * C - P + k;
                if gq < n_pos && gk >= 0 && gk < n_pos && gk <= gq && gq - gk < P { mask[k + qi * S + b * S * C] = 0.0; }
            }
        }
    }
    ggml::backend_set_f32(q.kq_mask, mask);
    let n_embd = c.n_embd;
    let n_ts = n_embd / 2;
    let inc: f32 = log(10000.0 as f32) / max(n_ts - 1, 1);
    var pe: f32[>..] = [];
    pe.resize(n_embd * (P + 1), 0.0);
    for p in P + 1 {
        let position: f32 = P - p;
        for i in n_ts {
            let inv_ts: f32 = exp(-(i as f32) * inc);
            let scaled = position * inv_ts;
            pe[p * n_embd + i] = sin(scaled);
            pe[p * n_embd + i + n_ts] = cos(scaled);
        }
    }
    ggml::backend_set_f32(q.pos_emb, pe);
    var zeros: f32[>..] = [];
    for t in gemma4a_state_in {
        zeros.clear();
        zeros.resize(ggml::nelements(t), 0.0);
        ggml::backend_set_f32(t, zeros);
    }
}

//
// preprocessing (mtmd_image_preprocessor_*)
//

// An image ready for the encoder: the overview, if the model takes one, and
// the slices, all of one size, grid_x by grid_y, row after row.
root struct Preproc {
    has_overview: bool,
    overview: ImageF32,
    n_slices: i64,
    slice_nx: i64,
    slice_ny: i64,
    slices: f32[>..],
    grid_x: i64,
    grid_y: i64,
}

fn add_slice(c: Clip&, img: ImageU8&, out: Preproc&) {
    var f = ImageF32 { nx: 0, ny: 0, buf: [] };
    to_f32(img, true, c.image_mean[..], c.image_std[..], f);
    if out.n_slices == 0 {
        out.slice_nx = f.nx;
        out.slice_ny = f.ny;
    }
    guard f.nx == out.slice_nx && f.ny == out.slice_ny else { abort("mtmd: slices of different sizes"); }
    out.slices.append(f.buf);
    out.n_slices++;
}

fn round_by(x: f32, f: i64) -> i64 { (round(x / f) as i64) * f }

// std::nearbyint: to the nearest integer, a half to the even one.
fn round_half_even(x: f32) -> f32 {
    let r = floor(x);
    let d = x - r;
    return if d > 0.5 { r + 1.0 } else if d < 0.5 { r } else if (r as i64) % 2 == 0 { r } else { r + 1.0 };
}

// img_tool::calc_size_preserved_ratio (transformers' smart_resize, rounding
// half to even): each edge to a multiple of align, scaled into the bounds
// of the pixels keeping its ratio, in float as llama.cpp computes it; then
// the long edge cut to fit max_pixels (limit_long_edge).
fn size_preserved_ratio(width: i64, height: i64, align: i64, min_pixels: i64, max_pixels: i64, half_even: bool = true) -> i64, i64 {
    let fa: f32 = align;
    // even: Python's round; else std::round, half away from zero
    var w = max(align, ((if half_even { round_half_even(width / fa) } else { round(width / fa) }) as i64) * align);
    var h = max(align, ((if half_even { round_half_even(height / fa) } else { round(height / fa) }) as i64) * align);
    if max_pixels > 0 && h * w > max_pixels {
        let beta: f32 = sqrt(height as f32 * width / max_pixels);
        h = max(align, (floor(height / beta / fa) as i64) * align);
        w = max(align, (floor(width / beta / fa) as i64) * align);
    } else if min_pixels > 0 && h * w < min_pixels {
        let beta: f32 = sqrt(min_pixels / (height as f32 * width));
        h = (ceil(height * beta / fa) as i64) * align;
        w = (ceil(width * beta / fa) as i64) * align;
    }
    if max_pixels > 0 && w * h > max_pixels {
        if w > h { w = max(align, max_pixels / h / align * align); }
        else { h = max(align, max_pixels / w / align * align); }
    }
    return w, h;
}

// mtmd_image_preprocessor_qwen3vl::smart_resize (transformers' Qwen2-VL
// smart_resize for an image): each edge rounded to a multiple of factor,
// half to even, then scaled into the bounds of the pixels keeping its ratio,
// in double.
fn qwen3vl_smart_resize(width: i64, height: i64, factor: i64, min_pixels: i64, max_pixels: i64) -> i64, i64 {
    let h: f64 = height;
    let w: f64 = width;
    let ff: f64 = factor;
    var h_bar = (nearbyint(h / ff) as i64) * factor;
    var w_bar = (nearbyint(w / ff) as i64) * factor;
    if h_bar * w_bar > max_pixels {
        let beta = sqrt(h * w / max_pixels);
        h_bar = (floor(h / beta / ff) as i64) * factor;
        w_bar = (floor(w / beta / ff) as i64) * factor;
    } else if h_bar * w_bar < min_pixels {
        let beta = sqrt(min_pixels / (h * w));
        h_bar = (ceil(h * beta / ff) as i64) * factor;
        w_bar = (ceil(w * beta / ff) as i64) * factor;
    }
    return max(factor, w_bar), max(factor, h_bar);
}

// mtmd_image_preprocessor_lfm3vl: an image past image_input_max_pixels first
// scaled down to it (bicubic, as Pillow), then stretched to
// qwen3vl_smart_resize's size with torchvision's weights.
fn preprocess_lfm3vl(c: Clip&, img: ImageU8&, out: Preproc&) {
    fn fit(src: ImageU8&) {
        let w, h = qwen3vl_smart_resize(src.nx, src.ny, c.patch_size * c.n_merge, c.image_min_pixels, c.image_max_pixels);
        var r = ImageU8 { nx: 0, ny: 0, buf: [] };
        resize_image(src, w, h, c.resize_algo, r, c.resize_torch);
        add_slice(c, r, out);
    }
    let n_pixels = img.nx * img.ny;
    if lfm3vl_input_max_pixels > 0 && n_pixels > lfm3vl_input_max_pixels {
        let scale = sqrt(lfm3vl_input_max_pixels as f64 / n_pixels);
        var capped = ImageU8 { nx: 0, ny: 0, buf: [] };
        resize_image(img, max(1, (img.nx * scale) as i64), max(1, (img.ny * scale) as i64), Resize.Bicubic, capped);
        fit(capped);
    } else {
        fit(img);
    }
}

// The overview and the slices of an image (preprocess).
fn preprocess(c: Clip&, img: ImageU8&, out: Preproc&) {
    out.has_overview = false;
    out.n_slices = 0;
    out.slices.clear();
    out.grid_x = 0;
    out.grid_y = 0;
    let sz = c.image_size;
    if c.proj == Projector.DeepseekOcr {
        preprocess_deepseekocr(c, img, out);
        return;
    }
    if c.proj == Projector.Gemma3 || c.proj == Projector.GlmEdge {
        // mtmd_image_preprocessor_fixed_size
        var r = ImageU8 { nx: 0, ny: 0, buf: [] };
        resize_image_padded(img, sz, sz, c.resize_algo, r);
        add_slice(c, r, out);
        return;
    }
    if c.proj == Projector.Ldp || c.proj == Projector.Ldpv2 || c.proj == Projector.JanusPro {
        // mtmd_image_preprocessor_fixed_size, padded with the image_pad_color: llava's, Janus-Pro's gray
        guard pinpoints.len == 0 else { abort("the pinpoints' slicing is ported for the MLP projector only"); }
        let janus = c.proj == Projector.JanusPro;
        var r = ImageU8 { nx: 0, ny: 0, buf: [] };
        resize_image_padded(img, sz, sz, c.resize_algo, r, if janus { 127 } else { 122 }, if janus { 127 } else { 116 },
                            if janus { 127 } else { 104 });
        add_slice(c, r, out);
        return;
    }
    if is_qwen_vl(c) || c.proj == Projector.DotsOcr || c.proj == Projector.Magevl || c.proj == Projector.HunyuanVl || c.proj == Projector.Gemma4v {
        // mtmd_image_preprocessor_dyn_size: resized, not padded, to the smart_resize size
        let w, h = size_preserved_ratio(img.nx, img.ny, c.patch_size * c.n_merge, c.image_min_pixels, c.image_max_pixels,
                                        c.proj != Projector.HunyuanVl && c.proj != Projector.Gemma4v);
        var r = ImageU8 { nx: 0, ny: 0, buf: [] };
        resize_image(img, w, h, c.resize_algo, r);
        add_slice(c, r, out);
        return;
    }
    if c.proj == Projector.Paddleocr || c.proj == Projector.Glm4v {
        // mtmd_image_preprocessor_dyn_size: padded (PAD_CEIL) to the smart_resize size (std::round)
        let w, h = size_preserved_ratio(img.nx, img.ny, c.patch_size * c.n_merge, c.image_min_pixels, c.image_max_pixels, false);
        var r = ImageU8 { nx: 0, ny: 0, buf: [] };
        resize_image_padded(img, w, h, c.resize_algo, r);
        add_slice(c, r, out);
        return;
    }
    if c.proj == Projector.Lfm3vl {
        preprocess_lfm3vl(c, img, out);
        return;
    }
    if c.proj == Projector.Youtuvl {
        // mtmd_image_preprocessor_youtuvl: scaled down by 0.02 until its patches fit, each edge aligned up
        let ps = c.patch_size;
        let align = ps * c.n_merge;
        let max_patches = if c.image_max_pixels > 0 { c.image_max_pixels / (ps * ps) } else { 256 };
        var scale: f32 = 1.0;
        var w = img.nx;
        var h = img.ny;
        while scale > 0.0 {
            h = youtuvl_scaled(scale, img.ny, align);
            w = youtuvl_scaled(scale, img.nx, align);
            guard (h / ps) * (w / ps) > max_patches else { break; }
            scale -= 0.02;
        }
        var r = ImageU8 { nx: 0, ny: 0, buf: [] };
        resize_image(img, w, h, c.resize_algo, r);
        add_slice(c, r, out);
        return;
    }
    if c.proj == Projector.Internvl {
        preprocess_internvl(c, img, out);
        return;
    }
    if c.proj == Projector.Lfm2 {
        preprocess_lfm2(c, img, out);
        return;
    }
    if c.proj == Projector.Mlp {
        preprocess_llava_uhd(c, img, out);
        return;
    }
    if c.proj == Projector.Minicpmv || c.proj == Projector.Minicpmv46 {
        preprocess_uhd_dynamic(c, img, out);
        return;
    }
    if c.proj == Projector.Lightonocr {
        // mtmd_image_preprocessor_longest_edge
        let w, h = longest_edge_size(c, img.nx, img.ny);
        var r = ImageU8 { nx: 0, ny: 0, buf: [] };
        resize_image_padded(img, w, h, c.resize_algo, r);
        add_slice(c, r, out);
        return;
    }
    // mtmd_image_preprocessor_idefics3
    var refined = ImageU8 { nx: 0, ny: 0, buf: [] };
    var overview = ImageU8 { nx: 0, ny: 0, buf: [] };
    if c.image_longest_edge > 0 {
        let le = c.image_longest_edge;
        let aspect: f64 = img.nx as f64 / img.ny;
        var w = 0;
        var h = 0;
        if img.nx >= img.ny {
            w = le;
            h = (le / aspect) as i64;
            h += h % 2;
        } else {
            h = le;
            w = (le * aspect) as i64;
            w += w % 2;
        }
        let gx = (w + sz - 1) / sz;
        let gy = (h + sz - 1) / sz;
        var resized = ImageU8 { nx: 0, ny: 0, buf: [] };
        resize_image(img, w, h, c.resize_algo, resized);
        resize_image(resized, gx * sz, gy * sz, c.resize_algo, refined);
        resize_image(refined, sz, sz, c.resize_algo, overview);
        out.grid_x = gx;
        out.grid_y = gy;
    } else {
        // calc_size_preserved_ratio aligned to the tile; the llava-uhd slicing, bicubic
        let w = max(sz, round_by(img.nx, sz));
        let h = max(sz, round_by(img.ny, sz));
        resize_image(img, sz, sz, Resize.Bicubic, overview);
        resize_image_padded(img, w, h, Resize.Bicubic, refined);
        out.grid_x = (w + sz - 1) / sz;
        out.grid_y = (h + sz - 1) / sz;
    }
    out.has_overview = true;
    to_f32(overview, true, c.image_mean[..], c.image_std[..], out.overview);
    for y in out.grid_y {
        for x in out.grid_x {
            var s = ImageU8 { nx: 0, ny: 0, buf: [] };
            crop_image(refined, x * sz, y * sz, min(sz, refined.nx - x * sz), min(sz, refined.ny - y * sz), s);
            add_slice(c, s, out);
        }
    }
}

// llava-uhd's select_best_resolution over set_internvl_dhr_res_candidates'
// sizes (a by b tiles, a and b from min_tiles to max_tiles, a * b within
// them, in that order): the candidate that keeps most of the image's pixels,
// resized into it keeping its ratio, then wastes least.
fn select_best_resolution(c: Clip&, nx: i64, ny: i64) -> i64, i64 {
    var cands: i64[>..] = [];
    for a in c.min_tiles..c.max_tiles + 1 {
        let b_lo = max((c.min_tiles + a - 1) / a, c.min_tiles);
        let b_hi = min(c.max_tiles / a, c.max_tiles);
        for b in b_lo..b_hi + 1 {
            cands.push(a * c.image_size);
            cands.push(b * c.image_size);
        }
    }
    return best_resolution(cands, nx, ny);
}

// select_best_resolution over candidates, width and height pairs.
fn best_resolution(cands: const i64[:], nx: i64, ny: i64) -> i64, i64 {
    var best_w = 0;
    var best_h = 0;
    var min_wasted = (1 << 31) - 1;
    var max_effective = 0;
    var i = 0;
    while i < cands.len {
        let cw = cands[i];
        let ch = cands[i + 1];
        let scale = min(cw as f32 / nx, ch as f32 / ny);
        let tw = (nx * scale) as i64;
        let th = (ny * scale) as i64;
        let effective = min(tw * th, nx * ny);
        let wasted = cw * ch - effective;
        if effective > max_effective || (effective == max_effective && wasted < min_wasted) {
            max_effective = effective;
            min_wasted = wasted;
            best_w = cw;
            best_h = ch;
        }
        i += 2;
    }
    return best_w, best_h;
}

// mtmd_image_preprocessor_internvl: an image larger than a tile resized
// into the best candidate (padded, keeping its ratio) and cut into tiles,
// row after row; the overview, the whole image resized to a tile, last.
fn preprocess_internvl(c: Clip&, img: ImageU8&, out: Preproc&) {
    guard c.min_tiles >= 1 else { abort("internvl: no resolution candidates"); }
    let sz = c.image_size;
    if img.nx > sz || img.ny > sz {
        let w, h = select_best_resolution(c, img.nx, img.ny);
        var refined = ImageU8 { nx: 0, ny: 0, buf: [] };
        resize_image_padded(img, w, h, c.resize_algo, refined);
        out.grid_x = w / sz;
        out.grid_y = h / sz;
        var y = 0;
        while y < h {
            var x = 0;
            while x < w {
                var s = ImageU8 { nx: 0, ny: 0, buf: [] };
                crop_image(refined, x, y, min(sz, w - x), min(sz, h - y), s);
                add_slice(c, s, out);
                x += sz;
            }
            y += sz;
        }
    }
    var overview = ImageU8 { nx: 0, ny: 0, buf: [] };
    resize_image(img, sz, sz, c.resize_algo, overview);
    out.has_overview = true;
    to_f32(overview, true, c.image_mean[..], c.image_std[..], out.overview);
}

// std::nearbyint of a double: to the nearest integer, a half to the even one.
fn nearbyint(x: f64) -> f64 {
    let r = floor(x);
    let d = x - r;
    return if d > 0.5 { r + 1.0 } else if d < 0.5 { r } else if (r as i64) % 2 == 0 { r } else { r + 1.0 };
}

// img_tool::limit_long_edge: the long edge cut so that the image fits max_pixels.
fn limit_long_edge(w: i64, h: i64, align: i64, max_pixels: i64) -> i64, i64 {
    guard w * h > max_pixels else { return w, h; }
    if w > h { return max(align, max_pixels / h / align * align), h; }
    return w, max(align, max_pixels / w / align * align);
}

// Lfm2VlImageProcessor.smart_resize: each edge to a multiple of the merged
// patch, in doubles with Python's rounding, scaled into the pixels' bounds.
fn lfm2_smart_resize(c: Clip&, nx: i64, ny: i64) -> i64, i64 {
    let align = c.patch_size * c.n_merge;
    let height: f64 = ny;
    let width: f64 = nx;
    var h = max(align, (nearbyint(height / align) as i64) * align);
    var w = max(align, (nearbyint(width / align) as i64) * align);
    if (h * w) as f64 > c.image_max_pixels as f64 {
        let beta = sqrt(height * width / c.image_max_pixels);
        h = max(align, (floor(height / beta / align) as i64) * align);
        w = max(align, (floor(width / beta / align) as i64) * align);
    } else if (h * w) as f64 < c.image_min_pixels as f64 {
        let beta = sqrt(c.image_min_pixels / (height * width));
        h = (ceil(height * beta / align) as i64) * align;
        w = (ceil(width * beta / align) as i64) * align;
    }
    return limit_long_edge(w, h, align, c.image_max_pixels);
}

// should_tile: the image, rounded to merged patches, larger than the bound
// of the pixels by more than the tolerance.
fn lfm2_should_tile(c: Clip&, nx: i64, ny: i64) -> bool {
    let align = c.patch_size * c.n_merge;
    let h = max(c.patch_size, (nearbyint(ny as f32 as f64 / align) as i64) * align);
    let w = max(c.patch_size, (nearbyint(nx as f32 as f64 / align) as i64) * align);
    return c.max_tiles > 1 && h as f64 * w as f64 > c.image_max_pixels as f64 * c.max_pixels_tolerance;
}

// get_grid_layout: of the grids of min_tiles to max_tiles tiles, by number
// of tiles (get_target_ratios), the one whose ratio is closest to the
// image's; on a tie, the later one if the image covers half of it
// (find_closest_aspect_ratio). The grids of one number of tiles keep their
// order (a stable sort: std::sort's order among them matters only on such a tie).
fn lfm2_grid(c: Clip&, nx: i64, ny: i64) -> i64, i64 {
    var ratios: i64[>..] = [];   // width, height pairs
    for n in c.min_tiles..c.max_tiles + 1 {
        for w in 1..n + 1 {
            for h in 1..n + 1 {
                guard w * h >= c.min_tiles && w * h <= c.max_tiles else { continue; }
                var found = false;
                var i = 0;
                while i < ratios.len {
                    if ratios[i] == w && ratios[i + 1] == h { found = true; }
                    i += 2;
                }
                if !found { ratios.push(w); ratios.push(h); }
            }
        }
    }
    // insertion sort by area, stable
    var i = 2;
    while i < ratios.len {
        let w = ratios[i];
        let h = ratios[i + 1];
        var j = i;
        while j >= 2 && ratios[j - 2] * ratios[j - 1] > w * h {
            ratios[j] = ratios[j - 2];
            ratios[j + 1] = ratios[j - 1];
            j -= 2;
        }
        ratios[j] = w;
        ratios[j + 1] = h;
        i += 2;
    }
    let aspect: f64 = nx as f64 / ny;
    let area: f64 = nx as f64 * ny;
    var best_diff = 1.7976931348623157e308;
    var best_w = 1;
    var best_h = 1;
    var k = 0;
    while k < ratios.len {
        let rw = ratios[k];
        let rh = ratios[k + 1];
        let diff = abs(aspect - rw as f64 / rh);
        if diff < best_diff {
            best_diff = diff;
            best_w = rw;
            best_h = rh;
        } else if diff == best_diff {
            let target_area = (c.tile_size * c.tile_size * rw * rh) as f64;
            if area > 0.5 * target_area { best_w = rw; best_h = rh; }
        }
        k += 2;
    }
    return best_w, best_h;
}

// mtmd_image_preprocessor_lfm2: an image within the bound of the pixels
// (with the tolerance) resized to smart_resize's size, alone; a larger one
// stretched to its grid of tiles and cut, row after row, with the whole
// image at smart_resize's size as the thumbnail.
fn preprocess_lfm2(c: Clip&, img: ImageU8&, out: Preproc&) {
    let ow, oh = lfm2_smart_resize(c, img.nx, img.ny);
    var overview = ImageU8 { nx: 0, ny: 0, buf: [] };
    resize_image(img, ow, oh, c.resize_algo, overview, c.resize_torch);
    if !lfm2_should_tile(c, img.nx, img.ny) {
        add_slice(c, overview, out);
        return;
    }
    let gw, gh = lfm2_grid(c, img.nx, img.ny);
    let ts = c.tile_size;
    var refined = ImageU8 { nx: 0, ny: 0, buf: [] };
    resize_image(img, ts * gw, ts * gh, c.resize_algo, refined, c.resize_torch);
    for row in gh {
        for col in gw {
            var s = ImageU8 { nx: 0, ny: 0, buf: [] };
            crop_image(refined, col * ts, row * ts, ts, ts, s);
            add_slice(c, s, out);
        }
    }
    out.grid_x = gw;
    out.grid_y = gh;
    out.has_overview = true;
    to_f32(overview, true, c.image_mean[..], c.image_std[..], out.overview);
}

// The graph of Pixtral's ViT as LightOnOCR has it (mtmd_graph_pixtral::build):
// RMS norms, 2D RoPE over each patch's row and column, the merger (the RMS
// norm, the 2x2 patches side by side through im2col, a product) and the
// LlavaMultiModalProjector's MLP; no [IMG_BREAK] row ends.
fn build_pixtral(g: G&, c: Clip&) -> GraphInputs {
    let ctx = g.ctx;
    let n_px = g.nx / c.patch_size;
    let n_py = g.ny / c.patch_size;
    let n_patches = n_px * n_py;
    let pos_h = ggml::new_tensor_1d(ctx, ggml::TYPE_I32, n_patches);
    ggml::set_name(pos_h, "pos_h");
    ggml::set_input(pos_h);
    let pos_w = ggml::new_tensor_1d(ctx, ggml::TYPE_I32, n_patches);
    ggml::set_name(pos_w, "pos_w");
    ggml::set_input(pos_w);
    let inp_raw = ggml::new_tensor_4d(ctx, ggml::TYPE_F32, g.nx, g.ny, 3, 1);
    ggml::set_name(inp_raw, "inp_raw");
    ggml::set_input(inp_raw);
    var inp = ggml::conv_2d(ctx, c.patch_embd, inp_raw, c.patch_size as i32, c.patch_size as i32, 0, 0, 1, 1);
    inp = ggml::reshape_3d(ctx, inp, n_patches, c.n_embd, 1);
    inp = ggml::cont(ctx, ggml::transpose(ctx, inp));
    if c.patch_bias.p != 0 { inp = ggml::add(ctx, inp, c.patch_bias); }
    var cur = build_vit(g, c, inp, n_patches, ggml::NONE, true, pos_h, pos_w);
    if c.mm_patch_merger_w.p != 0 {
        let m = c.n_merge;
        guard m > 0 else { abort("pixtral: n_merge must be > 0"); }
        cur = ggml::mul(ctx, ggml::rms_norm(ctx, cur, c.eps), c.mm_input_norm_w);
        cur = ggml::reshape_3d(ctx, cur, c.n_embd, n_px, n_py);
        cur = ggml::cont(ctx, ggml::permute(ctx, cur, 2, 0, 1, 3));
        // torch's unfold is an im2col; a view of the right shape stands for the kernel
        let kernel = ggml::view_3d(ctx, cur, m, m, ggml::ne(cur, 2), 0, 0, 0);
        cur = ggml::im2col(ctx, kernel, cur, m as i32, m as i32, 0, 0, 1, 1, true, ggml::TYPE_F32);
        cur = ggml::reshape_2d(ctx, cur, ggml::ne(cur, 0), ggml::ne(cur, 1) * ggml::ne(cur, 2));
        cur = mm(c, ctx, c.mm_patch_merger_w, cur);
    }
    cur = mm(c, ctx, c.mm_1_w, cur);
    if c.mm_1_b.p != 0 { cur = ggml::add(ctx, cur, c.mm_1_b); }
    cur = ggml::gelu(ctx, cur);
    cur = mm(c, ctx, c.mm_2_w, cur);
    if c.mm_2_b.p != 0 { cur = ggml::add(ctx, cur, c.mm_2_b); }
    ggml::build_forward_expand(g.gf, cur);
    return GraphInputs { inp_raw: inp_raw, positions: ggml::NONE, emb: cur, window_mask: ggml::NONE,
                         inv_window_idx: ggml::NONE, window_idx: ggml::NONE, pos_h: pos_h, pos_w: pos_w };
}

// mtmd_image_preprocessor_longest_edge's size (calc_size_preserved_ratio with
// a longest edge, in floats): scaled so that its longest edge is at most
// image_longest_edge, each edge up to a multiple of the merged patch, then
// within the bound of the pixels.
fn longest_edge_size(c: Clip&, nx: i64, ny: i64) -> i64, i64 {
    let align = c.patch_size * max(1, c.n_merge);
    let fa: f32 = align;
    let edge = min(c.image_longest_edge, max(nx, ny));
    let scale = min(edge as f32 / nx, edge as f32 / ny);
    var w = (ceil(nx * scale / fa) as i64) * align;
    var h = (ceil(ny * scale / fa) as i64) * align;
    if c.image_max_pixels > 0 && h * w > c.image_max_pixels {
        let beta: f32 = sqrt(ny as f32 * nx / c.image_max_pixels);
        h = max(align, (floor(ny / beta / fa) as i64) * align);
        w = max(align, (floor(nx / beta / fa) as i64) * align);
    }
    guard c.image_max_pixels > 0 else { return w, h; }
    return limit_long_edge(w, h, align, c.image_max_pixels);
}

// The graph of dots.ocr's encoder (mtmd_graph_dotsocr::build): the ViT with
// RMS norms, M-RoPE of vision and the post-trunk norm, then the merger: a
// norm (eps 1e-6), the 2x2 patches side by side, an MLP with the exact GELU.
fn build_dots_ocr(g: G&, c: Clip&) -> GraphInputs {
    let ctx = g.ctx;
    let n_patches = (g.nx / c.patch_size) * (g.ny / c.patch_size);
    let positions = ggml::new_tensor_1d(ctx, ggml::TYPE_I32, n_patches * 4);
    ggml::set_name(positions, "positions");
    ggml::set_input(positions);
    let inp_raw = ggml::new_tensor_4d(ctx, ggml::TYPE_F32, g.nx, g.ny, 3, 1);
    ggml::set_name(inp_raw, "inp_raw");
    ggml::set_input(inp_raw);
    var inp = ggml::conv_2d(ctx, c.patch_embd, inp_raw, c.patch_size as i32, c.patch_size as i32, 0, 0, 1, 1);
    inp = ggml::reshape_3d(ctx, inp, n_patches, c.n_embd, 1);
    inp = ggml::cont(ctx, ggml::transpose(ctx, inp));
    if c.patch_bias.p != 0 { inp = ggml::add(ctx, inp, c.patch_bias); }
    var cur = build_vit(g, c, inp, n_patches, ggml::NONE, true, ggml::NONE, ggml::NONE, positions);
    cur = ggml::add(ctx, ggml::mul(ctx, ggml::norm(ctx, cur, 1e-6), c.mm_input_norm_w), c.mm_input_norm_b);
    cur = build_patch_merge_permute(g, c, cur, c.n_merge);
    cur = ggml::add(ctx, ggml::mul_mat(ctx, c.mm_0_w, cur), c.mm_0_b);
    cur = ggml::gelu_erf(ctx, cur);
    cur = ggml::add(ctx, ggml::mul_mat(ctx, c.mm_2_w, cur), c.mm_2_b);
    ggml::build_forward_expand(g.gf, cur);
    return GraphInputs { inp_raw: inp_raw, positions: positions, emb: cur, window_mask: ggml::NONE,
                         inv_window_idx: ggml::NONE, window_idx: ggml::NONE };
}

// The graph of PaddleOCR-VL's encoder (mtmd_graph_paddleocr::build): the ViT
// with its learned positions resized and M-RoPE of vision, then the mlp_AR
// projector: a norm (eps 1e-5), the 2x2 patches side by side, an MLP.
fn build_paddleocr(g: G&, c: Clip&) -> GraphInputs {
    let ctx = g.ctx;
    guard g.nx % (c.patch_size * c.n_merge) == 0 && g.ny % (c.patch_size * c.n_merge) == 0 else {
        abort("paddleocr: the image is not a multiple of the merged patch");
    }
    let n_patches = (g.nx / c.patch_size) * (g.ny / c.patch_size);
    let positions = ggml::new_tensor_1d(ctx, ggml::TYPE_I32, n_patches * 4);
    ggml::set_name(positions, "positions");
    ggml::set_input(positions);
    let pos_embd = resize_pos_embd(g, c);
    let inp_raw = ggml::new_tensor_4d(ctx, ggml::TYPE_F32, g.nx, g.ny, 3, 1);
    ggml::set_name(inp_raw, "inp_raw");
    ggml::set_input(inp_raw);
    var inp = ggml::conv_2d(ctx, c.patch_embd, inp_raw, c.patch_size as i32, c.patch_size as i32, 0, 0, 1, 1);
    inp = ggml::reshape_3d(ctx, inp, n_patches, c.n_embd, 1);
    inp = ggml::cont(ctx, ggml::transpose(ctx, inp));
    if c.patch_bias.p != 0 { inp = ggml::add(ctx, inp, c.patch_bias); }
    var cur = build_vit(g, c, inp, n_patches, pos_embd, false, ggml::NONE, ggml::NONE, positions);
    cur = ggml::add(ctx, ggml::mul(ctx, ggml::norm(ctx, cur, 1e-5), c.mm_input_norm_w), c.mm_input_norm_b);
    cur = build_patch_merge_permute(g, c, cur, c.n_merge);
    cur = ggml::add(ctx, mm(c, ctx, c.mm_1_w, cur), c.mm_1_b);
    cur = ggml::gelu(ctx, cur);
    cur = ggml::add(ctx, mm(c, ctx, c.mm_2_w, cur), c.mm_2_b);
    ggml::build_forward_expand(g.gf, cur);
    return GraphInputs { inp_raw: inp_raw, positions: positions, emb: cur, window_mask: ggml::NONE,
                         inv_window_idx: ggml::NONE, window_idx: ggml::NONE };
}

// mtmd_image_preprocessor_deepseekocr: the overview, fit and padded gray to
// image_size (PAD_NEAREST); past a tile's size, the image resized to the
// grid of tiles nearest its aspect and each row of tiles one image, the
// tiles one under the other (fuse_row).
fn preprocess_deepseekocr(c: Clip&, img: ImageU8&, out: Preproc&) {
    let base = c.image_size;
    let tile = c.tile_size;
    var padded = ImageU8 { nx: 0, ny: 0, buf: [] };
    resize_image_padded(img, base, base, Resize.Bicubic, padded, 127, 127, 127, true);
    out.has_overview = true;
    to_f32(padded, true, c.image_mean[..], c.image_std[..], out.overview);
    out.overview.viewsep = true;
    var grid_w = 0;
    var grid_h = 0;
    if img.nx > tile || img.ny > tile {
        // get_target_ratios: each w x h within the tiles' bounds once, by w * h
        var rw: i64[>..] = [];
        var rh: i64[>..] = [];
        for n in c.min_tiles..c.max_tiles + 1 {
            for w in 1..n + 1 {
                for h in 1..n + 1 {
                    guard w * h >= c.min_tiles && w * h <= c.max_tiles else { continue; }
                    var found = false;
                    for i in rw.len { if rw[i] == w && rh[i] == h { found = true; } }
                    if !found {
                        rw.push(w);
                        rh.push(h);
                    }
                }
            }
        }
        // a stable sort by the tiles' number (std::sort's order among equals only
        // matters for an aspect exactly between two grids)
        var order: i64[>..] = [];
        for i in rw.len { order.push(i); }
        for i in 1..order.len {
            var j = i;
            while j > 0 && rw[order[j - 1]] * rh[order[j - 1]] > rw[order[j]] * rh[order[j]] {
                let t = order[j - 1];
                order[j - 1] = order[j];
                order[j] = t;
                j--;
            }
        }
        // find_closest_aspect_ratio
        let aspect: f32 = img.nx as f32 / img.ny;
        let area: f32 = (img.nx * img.ny) as f32;
        var best_diff: f32 = 3.4028234663852886e38;
        var bw = 1;
        var bh = 1;
        for i in order {
            let target: f32 = rw[i] as f32 / rh[i];
            let diff = abs(aspect - target);
            if diff < best_diff {
                best_diff = diff;
                bw = rw[i];
                bh = rh[i];
            } else if diff == best_diff {
                let target_area: f32 = (tile * tile * rw[i] * rh[i]) as f32;
                if area > 0.5 * target_area {
                    bw = rw[i];
                    bh = rh[i];
                }
            }
        }
        grid_w = bw;
        grid_h = bh;
        var refined = ImageU8 { nx: 0, ny: 0, buf: [] };
        resize_image(img, tile * grid_w, tile * grid_h, Resize.Bicubic, refined);
        for row in grid_h {
            var row_img = ImageU8 { nx: tile, ny: tile * grid_w, buf: [] };
            row_img.buf.resize(tile * tile * grid_w * 3, 0);
            for col in grid_w {
                for py in tile {
                    for px in tile {
                        let d = ((col * tile + py) * tile + px) * 3;
                        let src = ((row * tile + py) * refined.nx + col * tile + px) * 3;
                        for ch in 3 { row_img.buf[d + ch] = refined.buf[src + ch]; }
                    }
                }
            }
            add_slice(c, row_img, out);
        }
        grid_w = 1;     // each fused row is one image
    }
    out.grid_x = grid_w;
    out.grid_y = grid_h;
}

// An edge scaled, aligned up, at least one aligned block (get_scaled_image_size).
fn youtuvl_scaled(scale: f32, size: i64, align: i64) -> i64 {
    let scaled_size: f32 = size * scale;
    return max(align, (ceil(scaled_size / align) as i64) * align);
}

// DeepSeek-OCR's SAM blocks: attention over windows (global in some layers)
// with relative positions, an MLP.
struct SamLayer {
    qkv_w: ggml::Tensor, qkv_b: ggml::Tensor, o_w: ggml::Tensor, o_b: ggml::Tensor,
    ln_1_w: ggml::Tensor, ln_1_b: ggml::Tensor, ln_2_w: ggml::Tensor, ln_2_b: ggml::Tensor,
    pos_h: ggml::Tensor, pos_w: ggml::Tensor,
    up_w: ggml::Tensor, up_b: ggml::Tensor, down_w: ggml::Tensor, down_b: ggml::Tensor,
}
var sam_layers: SamLayer[>..] = [];
// the relative positions' indices of a graph, shared by its SAM calls
var sam_rel_local = ggml::NONE;
var sam_rel_global = ggml::NONE;

// SAM's layers that attend to the whole image (global_attn_indices).
fn sam_global_attn(il: i64) -> bool { match il { 2, 5, 8, 11 => true, _ => false } }

// A LayerNorm at eps, with its weight and bias.
fn layer_norm(ctx: ggml::Ctx, x: ggml::Tensor, w: ggml::Tensor, b: ggml::Tensor, eps: f32) -> ggml::Tensor {
    return ggml::add(ctx, ggml::mul(ctx, ggml::norm(ctx, x, eps), w), b);
}

// x [c, w, h, b] in windows of window x window, zero-padded (window_partition).
fn sam_window_partition(ctx: ggml::Ctx, x: ggml::Tensor, window: i64) -> ggml::Tensor {
    let c0 = ggml::ne(x, 0);
    let w = ggml::ne(x, 1);
    let h = ggml::ne(x, 2);
    let b = ggml::ne(x, 3);
    let px = (window - w % window) % window;
    let py = (window - h % window) % window;
    let npw = (w + px) / window;
    let nph = (h + py) / window;
    var cur = x;
    if px > 0 || py > 0 { cur = ggml::zero_pad(ctx, cur, 0, px as i32, py as i32, 0); }
    cur = ggml::reshape_4d(ctx, cur, c0 * window, npw, window, nph * b);
    cur = ggml::cont(ctx, ggml::permute(ctx, cur, 0, 2, 1, 3));
    return ggml::reshape_4d(ctx, cur, c0, window, window, npw * nph * b);
}

// The windows back into a w by h image, the padding cut (window_unpartition).
fn sam_window_unpartition(ctx: ggml::Ctx, x: ggml::Tensor, w: i64, h: i64, window: i64) -> ggml::Tensor {
    let c0 = ggml::ne(x, 0);
    let px = (window - w % window) % window;
    let py = (window - h % window) % window;
    let npw = (w + px) / window;
    let nph = (h + py) / window;
    let b = ggml::ne(x, 3) / (npw * nph);
    var cur = ggml::reshape_4d(ctx, x, c0 * window, window, npw, nph * b);
    cur = ggml::cont(ctx, ggml::permute(ctx, cur, 0, 2, 1, 3));
    cur = ggml::reshape_4d(ctx, cur, c0, w + px, h + py, b);
    cur = ggml::view_4d(ctx, cur, ggml::ne(cur, 0), w, h, ggml::ne(cur, 3), ggml::nb(cur, 1), ggml::nb(cur, 2), ggml::nb(cur, 3), 0);
    return ggml::cont(ctx, cur);
}

// The relative positions of q_size queries and k_size keys (get_rel_pos),
// the table resized bilinear when its length is not 2 * max - 1: [C, k, q].
fn sam_rel_pos(ctx: ggml::Ctx, rel_pos: ggml::Tensor, indices: ggml::Tensor, q_size: i64, k_size: i64) -> ggml::Tensor {
    let cn = ggml::ne(rel_pos, 0);
    let len = ggml::ne(rel_pos, 1);
    guard ggml::ne(indices, 0) == k_size && ggml::ne(indices, 1) == q_size else { abort("sam: the indices do not match"); }
    let max_rel_dist = 2 * max(q_size, k_size) - 1;
    var cur = rel_pos;
    if max_rel_dist != len {
        let ne0 = ggml::ne(cur, 0);
        let ne1 = ggml::ne(cur, 1);
        let ne2 = ggml::ne(cur, 2);
        let ne3 = ggml::ne(cur, 3);
        cur = ggml::reshape_3d(ctx, ggml::cont(ctx, ggml::permute(ctx, cur, 1, 0, 2, 3)), ne1, 1, ne0 * ne2 * ne3);
        cur = ggml::reshape_4d(ctx, ggml::interpolate(ctx, cur, max_rel_dist, 1, ne0 * ne2 * ne3, 1, ggml::SCALE_MODE_BILINEAR),
                               max_rel_dist, ne0, ne2, ne3);
        cur = ggml::cont(ctx, ggml::permute(ctx, cur, 1, 0, 2, 3));
    }
    let qk = q_size * k_size;
    return ggml::reshape_3d(ctx, ggml::get_rows(ctx, cur, ggml::reshape_1d(ctx, indices, qk)), cn, k_size, q_size);
}

// A convolution through im2col kept in F32 for an F32 kernel (conv_2d_f32):
// ggml_conv_2d's F16 im2col degrades the OCR.
fn conv_2d_f32(ctx: ggml::Ctx, a: ggml::Tensor, b: ggml::Tensor, s0: i32, s1: i32, p0: i32, p1: i32, d0: i32, d1: i32) -> ggml::Tensor {
    let typ: i32 = if ggml::tensor_type(a) == ggml::TYPE_F16 { ggml::TYPE_F16 } else { ggml::TYPE_F32 };
    let im2col = ggml::im2col(ctx, a, b, s0, s1, p0, p1, d0, d1, true, typ);
    var r = ggml::mul_mat(ctx, ggml::reshape_2d(ctx, im2col, ggml::ne(im2col, 0), ggml::ne(im2col, 3) * ggml::ne(im2col, 2) * ggml::ne(im2col, 1)),
                          ggml::reshape_2d(ctx, a, ggml::ne(a, 0) * ggml::ne(a, 1) * ggml::ne(a, 2), ggml::ne(a, 3)));
    r = ggml::reshape_4d(ctx, r, ggml::ne(im2col, 1), ggml::ne(im2col, 2), ggml::ne(im2col, 3), ggml::ne(a, 3));
    return ggml::cont(ctx, ggml::permute(ctx, r, 0, 1, 3, 2));
}

// SAM (mtmd_graph_deepseekocr::build_sam): the patches with their learned
// positions (resized bicubic), the blocks, the neck and two stride-2
// convolutions; inp_raw [w, h, 3, tiles].
fn build_sam(g: G&, c: Clip&, inp_raw: ggml::Tensor) -> ggml::Tensor {
    let ctx = g.ctx;
    let n_embd = c.sam_n_embd;
    let n_heads = c.sam_n_head;
    let d_heads = n_embd / n_heads;
    let window = c.attn_window;
    let sam_eps: f32 = 1e-6;
    let pw = c.sam_patch_w;
    var inpL = conv_2d_f32(ctx, pw, inp_raw, ggml::ne(pw, 0) as i32, ggml::ne(pw, 1) as i32, 0, 0, 1, 1);
    inpL = ggml::add(ctx, inpL, ggml::reshape_3d(ctx, c.sam_patch_b, 1, 1, n_embd));
    inpL = ggml::cont(ctx, ggml::permute(ctx, inpL, 1, 2, 0, 3));
    if sam_rel_local.p == 0 {
        sam_rel_local = ggml::new_tensor_2d(ctx, ggml::TYPE_I32, window, window);
        sam_rel_global = ggml::new_tensor_2d(ctx, ggml::TYPE_I32, ggml::ne(inpL, 1), ggml::ne(inpL, 2));
        ggml::set_name(sam_rel_local, "rel_pos_indices_local");
        ggml::set_name(sam_rel_global, "rel_pos_indices_global");
        ggml::set_input(sam_rel_local);
        ggml::set_input(sam_rel_global);
    }
    let tgt_size = ggml::ne(inpL, 1);
    var cur = ggml::NONE;
    if ggml::ne(c.sam_pos_embd, 1) != tgt_size {
        let old_pos = ggml::cont(ctx, ggml::permute(ctx, c.sam_pos_embd, 2, 0, 1, 3));
        var new_pos = ggml::interpolate(ctx, old_pos, tgt_size, tgt_size, n_embd, 1, ggml::SCALE_MODE_BICUBIC);
        new_pos = ggml::cont(ctx, ggml::permute(ctx, new_pos, 1, 2, 0, 3));
        cur = ggml::add(ctx, inpL, new_pos);
    } else {
        cur = ggml::add(ctx, inpL, c.sam_pos_embd);
    }
    for ly, il in sam_layers {
        let shortcut = cur;
        cur = layer_norm(ctx, cur, ly.ln_1_w, ly.ln_1_b, sam_eps);
        let w0 = ggml::ne(cur, 1);
        let h0 = ggml::ne(cur, 2);
        let global = sam_global_attn(il);
        var indices = sam_rel_global;
        if !global {
            cur = sam_window_partition(ctx, cur, window);
            indices = sam_rel_local;
        }
        let w = ggml::ne(cur, 1);
        let h = ggml::ne(cur, 2);
        let b = ggml::ne(cur, 3);
        cur = ggml::add(ctx, ggml::mul_mat(ctx, ly.qkv_w, cur), ly.qkv_b);
        cur = ggml::reshape_4d(ctx, cur, n_embd, 3, w * h, b);
        var q = ggml::view_3d(ctx, cur, n_embd, w * h, b, ggml::nb(cur, 2), ggml::nb(cur, 3), 0);
        q = ggml::reshape_4d(ctx, ggml::cont(ctx, q), d_heads, n_heads, w * h, b);
        var k = ggml::view_3d(ctx, cur, n_embd, w * h, b, ggml::nb(cur, 2), ggml::nb(cur, 3), ggml::nb(cur, 1));
        k = ggml::reshape_4d(ctx, ggml::cont(ctx, k), d_heads, n_heads, w * h, b);
        var v = ggml::view_3d(ctx, cur, n_embd, w * h, b, ggml::nb(cur, 2), ggml::nb(cur, 3), 2 * ggml::nb(cur, 1));
        v = ggml::reshape_4d(ctx, ggml::cont(ctx, v), d_heads, n_heads, w * h, b);
        var rw = sam_rel_pos(ctx, ly.pos_w, indices, w, w);
        var rh = sam_rel_pos(ctx, ly.pos_h, indices, h, h);
        var qr = ggml::permute(ctx, q, 0, 2, 1, 3);
        qr = ggml::reshape_4d(ctx, ggml::cont(ctx, qr), d_heads, w, h, b * n_heads);
        rw = ggml::mul_mat(ctx, rw, ggml::cont(ctx, ggml::permute(ctx, qr, 0, 2, 1, 3)));
        rw = ggml::cont(ctx, ggml::permute(ctx, rw, 0, 2, 1, 3));
        rw = ggml::reshape_4d(ctx, rw, w, 1, w * h, n_heads * b);
        rw = ggml::repeat_4d(ctx, rw, w, h, w * h, n_heads * b);
        rh = ggml::mul_mat(ctx, rh, qr);
        rh = ggml::reshape_4d(ctx, rh, 1, h, w * h, n_heads * b);
        var mask = ggml::add(ctx, rw, rh);
        mask = ggml::reshape_4d(ctx, mask, w * h, w * h, n_heads, b);
        if c.flash_attn { mask = ggml::cast(ctx, mask, ggml::TYPE_F16); }
        let scale: f32 = 1.0 / sqrt(d_heads as f32);
        cur = build_attn(g, c, ClipLayer { o_w: ly.o_w, o_b: ly.o_b, .. }, q, k, v, scale, mask);
        cur = ggml::reshape_4d(ctx, ggml::cont(ctx, cur), n_embd, w, h, b);
        if !global { cur = sam_window_unpartition(ctx, cur, w0, h0, window); }
        cur = ggml::add(ctx, cur, shortcut);
        let inp_ff = cur;
        cur = layer_norm(ctx, inp_ff, ly.ln_2_w, ly.ln_2_b, sam_eps);
        cur = build_mlp(g, cur, ly.up_w, ly.up_b, ly.down_w, ly.down_b);
        cur = ggml::add(ctx, cur, inp_ff);
    }
    cur = ggml::cont(ctx, ggml::permute(ctx, cur, 2, 0, 1, 3));
    cur = conv_2d_f32(ctx, c.neck_0_w, cur, 1, 1, 0, 0, 1, 1);
    cur = ggml::cont(ctx, ggml::permute(ctx, cur, 1, 2, 0, 3));
    cur = layer_norm(ctx, cur, c.neck_1_w, c.neck_1_b, sam_eps);
    cur = ggml::cont(ctx, ggml::permute(ctx, cur, 2, 0, 1, 3));
    cur = conv_2d_f32(ctx, c.neck_2_w, cur, 1, 1, 1, 1, 1, 1);
    cur = ggml::cont(ctx, ggml::permute(ctx, cur, 1, 2, 0, 3));
    cur = layer_norm(ctx, cur, c.neck_3_w, c.neck_3_b, sam_eps);
    cur = ggml::cont(ctx, ggml::permute(ctx, cur, 2, 0, 1, 3));
    cur = conv_2d_f32(ctx, c.net_2, cur, 2, 2, 1, 1, 1, 1);
    cur = conv_2d_f32(ctx, c.net_3, cur, 2, 2, 1, 1, 1, 1);
    ggml::build_forward_expand(g.gf, cur);
    return cur;
}

// The graph of DeepSeek-OCR's encoder (mtmd_graph_deepseekocr::build), one
// image at a time: the overview (viewsep), or a row of square tiles side by
// side down its height, through SAM (a few tiles at a time) and the CLIP
// ViT over SAM's features, both side by side into the projector; the
// overview with a newline a row and the view separator, a row of tiles
// with the tiles' rows interleaved and a newline each.
fn build_deepseekocr(g: G&, c: Clip&, overview: bool) -> GraphInputs {
    let ctx = g.ctx;
    sam_rel_local = ggml::NONE;
    sam_rel_global = ggml::NONE;
    let inp_raw0 = ggml::new_tensor_4d(ctx, ggml::TYPE_F32, g.nx, g.ny, 3, 1);
    ggml::set_name(inp_raw0, "inp_raw");
    ggml::set_input(inp_raw0);
    var inp_raw = inp_raw0;
    let n_rows_batch = 1;
    var n_tiles_per_row = 0;
    if !overview {
        guard g.ny >= g.nx && g.ny % g.nx == 0 else { abort("deepseekocr: a row must be square tiles one under the other"); }
        n_tiles_per_row = g.ny / g.nx;
        inp_raw = ggml::reshape_4d(ctx, inp_raw, g.nx * g.nx, n_tiles_per_row, 3, n_rows_batch);
        inp_raw = ggml::cont(ctx, ggml::permute(ctx, inp_raw, 0, 2, 1, 3));
        inp_raw = ggml::reshape_4d(ctx, inp_raw, g.nx, g.nx, 3, n_tiles_per_row * n_rows_batch);
    }
    var n_batch = n_rows_batch;
    var sam_out = ggml::NONE;
    if overview {
        sam_out = build_sam(g, c, inp_raw);
    } else {
        n_batch = n_tiles_per_row * n_rows_batch;
        // SAM's global attention mask grows as the side to the 4th: a few tiles at a time
        let ratio: f64 = c.image_size as f64 / g.nx;
        let n_tiles_max = max(1, pow(ratio, 4.0) as i64);
        var i = 0;
        while i < n_batch {
            let tiles = ggml::view_4d(ctx, inp_raw, ggml::ne(inp_raw, 0), ggml::ne(inp_raw, 1), ggml::ne(inp_raw, 2), min(n_tiles_max, n_batch - i),
                                      ggml::nb(inp_raw, 1), ggml::nb(inp_raw, 2), ggml::nb(inp_raw, 3), i * ggml::nb(inp_raw, 3));
            let cur = build_sam(g, c, tiles);
            sam_out = if sam_out.p != 0 { ggml::concat(ctx, sam_out, cur, 3) } else { cur };
            i += n_tiles_max;
        }
    }
    let clip_n_patches = ggml::ne(sam_out, 0) * ggml::ne(sam_out, 1);
    // the CLIP ViT over SAM's output: [n_embd, clip_n_patches, n_batch]
    var inp = ggml::reshape_3d(ctx, sam_out, clip_n_patches, ggml::ne(sam_out, 2), ggml::ne(sam_out, 3));
    inp = ggml::cont(ctx, ggml::permute(ctx, inp, 1, 0, 2, 3));
    var new_pos_embd = c.pos_embd;
    var n_pos = ggml::ne(new_pos_embd, 1);      // the CLS one too
    let tgt_size = sqrt(ggml::ne(inp, 1) as f64) as i64;
    let src_size = sqrt((n_pos - 1) as f64) as i64;
    if tgt_size != src_size {
        // a tile's positions as the reference's get_abs_pos: the CLS one (row 0) first,
        // the patches' grid (rows 1..) resized bicubic over its sides. llama.cpp takes
        // rows 0..255, resizes them over the table's axes as they lie and the CLS one
        // from a byte offset, last (ADR 0037); ggml's bicubic has no antialiasing
        let row = ggml::row_size(ggml::tensor_type(new_pos_embd), c.n_embd);
        let cls_tok = ggml::view_2d(ctx, new_pos_embd, c.n_embd, 1, row, 0);
        var grid = ggml::view_2d(ctx, new_pos_embd, c.n_embd, src_size * src_size, row, row);
        grid = ggml::reshape_3d(ctx, grid, c.n_embd, src_size, src_size);
        grid = ggml::cont(ctx, ggml::permute(ctx, grid, 2, 0, 1, 3));
        grid = ggml::interpolate(ctx, grid, tgt_size, tgt_size, c.n_embd, 1, ggml::SCALE_MODE_BICUBIC);
        grid = ggml::cont(ctx, ggml::permute(ctx, grid, 1, 2, 0, 3));
        grid = ggml::reshape_2d(ctx, grid, c.n_embd, tgt_size * tgt_size);
        new_pos_embd = ggml::concat(ctx, cls_tok, grid, 1);
        n_pos = tgt_size * tgt_size + 1;
    }
    let cls_embd = ggml::repeat_4d(ctx, c.class_embd, c.n_embd, 1, n_batch, 1);
    inp = ggml::concat(ctx, cls_embd, inp, 1);
    let positions = ggml::cast(ctx, ggml::arange(ctx, 0.0, n_pos as f32, 1.0), ggml::TYPE_I32);
    let learned_pos_embd = ggml::get_rows(ctx, new_pos_embd, positions);
    var clip_out = build_vit(g, c, inp, n_pos, learned_pos_embd, false, ggml::NONE, ggml::NONE, ggml::NONE, n_batch);
    ggml::build_forward_expand(g.gf, clip_out);
    sam_out = ggml::cont(ctx, ggml::permute(ctx, sam_out, 1, 2, 0, 3));
    sam_out = ggml::reshape_3d(ctx, sam_out, ggml::ne(sam_out, 0), clip_n_patches, n_batch);
    // the patches without the CLS token
    clip_out = ggml::view_3d(ctx, clip_out, c.n_embd, clip_n_patches, n_batch, ggml::nb(clip_out, 1), ggml::nb(clip_out, 2), ggml::nb(clip_out, 1));
    var cur = ggml::concat(ctx, clip_out, sam_out, 0);
    cur = ggml::add(ctx, ggml::mul_mat(ctx, c.mm_fc_w, cur), c.mm_fc_b);
    if overview {
        let h = sqrt(ggml::ne(cur, 1) as f32) as i64;
        let w = h;
        let n_dim = ggml::ne(cur, 0);
        let imgnl = ggml::repeat_4d(ctx, c.image_newline, n_dim, 1, h, n_batch);
        cur = ggml::reshape_4d(ctx, cur, n_dim, w, h, n_batch);
        cur = ggml::reshape_3d(ctx, ggml::concat(ctx, cur, imgnl, 1), n_dim, (w + 1) * h, n_batch);
        let vs = ggml::repeat_4d(ctx, c.view_sep, n_dim, 1, n_batch, 1);
        cur = ggml::concat(ctx, cur, vs, 1);
    } else {
        let grid_x = sqrt(clip_n_patches as f32) as i64;
        let grid_y = grid_x;
        let n_dim = ggml::ne(cur, 0);
        cur = ggml::reshape_4d(ctx, cur, n_dim * grid_x, grid_y, n_tiles_per_row, n_rows_batch);
        cur = ggml::cont(ctx, ggml::permute(ctx, cur, 0, 2, 1, 3));
        cur = ggml::reshape_4d(ctx, cur, n_dim, grid_x * n_tiles_per_row, grid_y, n_rows_batch);
        let imgnl = ggml::repeat_4d(ctx, c.image_newline, n_dim, 1, grid_y, n_rows_batch);
        cur = ggml::concat(ctx, cur, imgnl, 1);
        cur = ggml::reshape_3d(ctx, cur, n_dim, (grid_x * n_tiles_per_row + 1) * grid_y, n_rows_batch);
    }
    ggml::build_forward_expand(g.gf, cur);
    return GraphInputs { inp_raw: inp_raw0, positions: ggml::NONE, emb: cur, window_mask: ggml::NONE,
                         inv_window_idx: ggml::NONE, window_idx: ggml::NONE, rel_local: sam_rel_local, rel_global: sam_rel_global };
}

// The graph of Youtu-VL's encoder (mtmd_graph_youtuvl::build): the patches
// cut by reshapes, 2x2 blocks of them in order, through a product; the ViT
// with M-RoPE of vision, within windows but in the layers of
// wa_layer_indexes, the windows' order undone after; then the merger: an RMS
// norm, each block's four patches side by side through a GELU MLP.
fn build_youtuvl(g: G&, c: Clip&) -> GraphInputs {
    let ctx = g.ctx;
    guard c.class_embd.p == 0 else { abort("youtuvl: no class embedding expected"); }
    let ps = c.patch_size;
    let m = 2;
    let wp = g.nx / ps;
    let hp = g.ny / ps;
    let wm = wp / m;
    let hm = hp / m;
    let n_pos = wp * hp;
    let d_head = c.n_embd / c.n_head;
    let kq_scale: f32 = 1.0 / sqrt(d_head as f32);
    let sections: i32[..4] = [d_head as i32 / 4, d_head as i32 / 4, d_head as i32 / 4, d_head as i32 / 4];
    let inp_raw = ggml::new_tensor_4d(ctx, ggml::TYPE_F32, g.nx, g.ny, 3, 1);
    ggml::set_name(inp_raw, "inp_raw");
    ggml::set_input(inp_raw);
    // conv3d as a product: (patch, m, Wm, patch, m, Hm, C) to (C, patch, patch, m, m, Wm, Hm)
    var inp = ggml::reshape_4d(ctx, inp_raw, wm * m * ps, m * ps, hm, 3);
    inp = ggml::cont_4d(ctx, ggml::permute(ctx, inp, 1, 2, 3, 0), m * ps * 3, wm, m * ps, hm);
    inp = ggml::cont_4d(ctx, ggml::permute(ctx, inp, 0, 2, 1, 3), m * ps * 3, ps, m, hm * wm);
    inp = ggml::cont_4d(ctx, ggml::permute(ctx, inp, 1, 0, 2, 3), ps, 3, ps, hm * wm * m * m);
    inp = ggml::cont_3d(ctx, ggml::permute(ctx, inp, 2, 0, 1, 3), 3 * ps * ps, hm * wm * m * m, 1);
    inp = mm(c, ctx, c.patch_embd, inp);
    if c.patch_bias.p != 0 { inp = ggml::add(ctx, inp, c.patch_bias); }
    inp = ggml::reshape_2d(ctx, inp, c.n_embd, n_pos);
    var inpL = inp;
    let positions = ggml::new_tensor_1d(ctx, ggml::TYPE_I32, n_pos * 4);
    ggml::set_name(positions, "positions");
    ggml::set_input(positions);
    if c.pre_ln_w.p != 0 { inpL = build_norm(g, c, inpL, c.pre_ln_w, c.pre_ln_b, false); }
    let windows = use_windows(c);
    var window_mask = ggml::NONE;
    var inv_window_idx = ggml::NONE;
    if windows {
        inv_window_idx = ggml::new_tensor_1d(ctx, ggml::TYPE_I32, n_pos / 4);
        ggml::set_name(inv_window_idx, "inv_window_idx");
        ggml::set_input(inv_window_idx);
        window_mask = ggml::new_tensor_2d(ctx, if c.flash_attn { ggml::TYPE_F16 } else { ggml::TYPE_F32 }, n_pos, n_pos);
        ggml::set_name(window_mask, "inp_attn_mask");
        ggml::set_input(window_mask);
        inpL = ggml::reshape_2d(ctx, inpL, c.n_embd * 4, n_pos / 4);
        inpL = ggml::get_rows(ctx, inpL, inv_window_idx);
        inpL = ggml::reshape_3d(ctx, inpL, c.n_embd, n_pos, 1);
    }
    for ly in c.layers {
        let full_attn = !windows || ly.full_attn;
        var cur = build_norm(g, c, inpL, ly.ln_1_w, ly.ln_1_b, false);
        var q = ggml::reshape_3d(ctx, ggml::add(ctx, mm(c, ctx, ly.q_w, cur), ly.q_b), d_head, c.n_head, n_pos);
        var k = ggml::reshape_3d(ctx, ggml::add(ctx, mm(c, ctx, ly.k_w, cur), ly.k_b), d_head, c.n_head, n_pos);
        let v = ggml::reshape_3d(ctx, ggml::add(ctx, mm(c, ctx, ly.v_w, cur), ly.v_b), d_head, c.n_head, n_pos);
        q = ggml::rope_multi(ctx, q, positions, ggml::NONE, d_head as i32 / 2, sections[..], ggml::ROPE_TYPE_VISION,
                             32768, 10000.0, 1.0, 0.0, 1.0, 32.0, 1.0);
        k = ggml::rope_multi(ctx, k, positions, ggml::NONE, d_head as i32 / 2, sections[..], ggml::ROPE_TYPE_VISION,
                             32768, 10000.0, 1.0, 0.0, 1.0, 32.0, 1.0);
        cur = build_attn(g, c, ly, q, k, v, kq_scale, if full_attn { ggml::NONE } else { window_mask });
        cur = ggml::add(ctx, cur, inpL);
        inpL = cur;
        cur = build_norm(g, c, cur, ly.ln_2_w, ly.ln_2_b, false);
        cur = build_ffn(g, c, cur, ly);
        inpL = ggml::add(ctx, inpL, cur);
    }
    var emb = inpL;
    var window_idx = ggml::NONE;
    if windows {
        window_idx = ggml::new_tensor_1d(ctx, ggml::TYPE_I32, n_pos / 4);
        ggml::set_name(window_idx, "window_idx");
        ggml::set_input(window_idx);
        emb = ggml::reshape_2d(ctx, emb, c.n_embd * 4, n_pos / 4);
        emb = ggml::get_rows(ctx, emb, window_idx);
        emb = ggml::reshape_3d(ctx, emb, c.n_embd, n_pos, 1);
    }
    if c.post_ln_w.p != 0 { emb = build_norm(g, c, emb, c.post_ln_w, c.post_ln_b, false); }
    emb = ggml::mul(ctx, ggml::rms_norm(ctx, emb, 1e-6), c.mm_input_norm_w);
    emb = ggml::reshape_3d(ctx, emb, c.n_embd * 4, n_pos / 4, 1);
    emb = build_mlp(g, emb, c.mm_0_w, c.mm_0_b, c.mm_1_w, c.mm_1_b);
    ggml::build_forward_expand(g.gf, emb);
    return GraphInputs { inp_raw: inp_raw, positions: positions, emb: emb, window_mask: window_mask,
                         inv_window_idx: inv_window_idx, window_idx: window_idx };
}

// Mage-VL's RoPE: each pair of a head takes two angles, M-RoPE over [t, h,
// w] with the frequencies rope_freqs' halves give; the even outputs from the
// first, the odd from the second.
fn magevl_rope(ctx: ggml::Ctx, c: Clip&, cur: ggml::Tensor, positions: ggml::Tensor) -> ggml::Tensor {
    let d_head = ggml::ne(cur, 0);
    let n_pair = d_head / 2;
    let unit = (n_pair / 16) as i32;
    let sections: i32[..4] = [4 * unit, 6 * unit, 6 * unit, 0];
    let freqs_a = ggml::view_1d(ctx, c.rope_freqs, n_pair, 0);
    let freqs_b = ggml::view_1d(ctx, c.rope_freqs, n_pair, ggml::row_size(ggml::tensor_type(c.rope_freqs), n_pair));
    let rope_a = ggml::rope_multi(ctx, cur, positions, freqs_a, d_head as i32, sections[..], ggml::ROPE_TYPE_MROPE,
                                  32768, 1.0, 1.0, 0.0, 1.0, 32.0, 1.0);
    let rope_b = ggml::rope_multi(ctx, cur, positions, freqs_b, d_head as i32, sections[..], ggml::ROPE_TYPE_MROPE,
                                  32768, 1.0, 1.0, 0.0, 1.0, 32.0, 1.0);
    let even = ggml::view_3d(ctx, rope_a, n_pair, ggml::ne(cur, 1), ggml::ne(cur, 2), ggml::nb(rope_a, 1), ggml::nb(rope_a, 2), 0);
    let odd = ggml::view_3d(ctx, rope_b, n_pair, ggml::ne(cur, 1), ggml::ne(cur, 2), ggml::nb(rope_b, 1), ggml::nb(rope_b, 2),
                            ggml::row_size(ggml::tensor_type(rope_b), n_pair));
    return ggml::concat(ctx, even, odd, 0);
}

// The graph of Mage-VL's encoder (mtmd_graph_magevl::build): the patches
// through im2col in F32 (conv_2d would round them to F16), in 2x2 blocks,
// the ViT with its RoPE, then each block's four side by side through a GELU
// MLP.
fn build_magevl(g: G&, c: Clip&) -> GraphInputs {
    let ctx = g.ctx;
    guard c.n_merge == 2 else { abort("magevl: the merge must be 2"); }
    let ps = c.patch_size as i32;
    let n_px = g.nx / c.patch_size;
    let n_py = g.ny / c.patch_size;
    let n_pos = n_px * n_py;
    let positions = ggml::new_tensor_1d(ctx, ggml::TYPE_I32, n_pos * 4);
    ggml::set_name(positions, "positions");
    ggml::set_input(positions);
    let inp_raw = ggml::new_tensor_4d(ctx, ggml::TYPE_F32, g.nx, g.ny, 3, 1);
    ggml::set_name(inp_raw, "inp_raw");
    ggml::set_input(inp_raw);
    let patches = ggml::im2col(ctx, c.patch_embd, inp_raw, ps, ps, 0, 0, 1, 1, true, ggml::TYPE_F32);
    let n_patch_dim = ggml::ne(patches, 0);
    var inp = ggml::mul_mat(ctx, ggml::reshape_2d(ctx, c.patch_embd, n_patch_dim, c.n_embd), ggml::reshape_2d(ctx, patches, n_patch_dim, n_pos));
    inp = ggml::reshape_4d(ctx, inp, c.n_embd * 2, n_px / 2, 2, n_py / 2);
    inp = ggml::permute(ctx, inp, 0, 2, 1, 3);
    inp = ggml::cont_3d(ctx, inp, c.n_embd, n_pos, 1);
    var cur = build_vit(g, c, inp, n_pos, ggml::NONE, false, ggml::NONE, ggml::NONE, positions);
    cur = ggml::reshape_3d(ctx, cur, c.n_embd * 4, n_pos / 4, 1);
    cur = build_ffn(g, c, cur, ClipLayer { ff_up_w: c.mm_0_w, ff_up_b: c.mm_0_b, ff_down_w: c.mm_1_w, ff_down_b: c.mm_1_b, .. });
    ggml::build_forward_expand(g.gf, cur);
    return GraphInputs { inp_raw: inp_raw, positions: positions, emb: cur, window_mask: ggml::NONE,
                         inv_window_idx: ggml::NONE, window_idx: ggml::NONE };
}

// The graph of GLM4V's encoder (mtmd_graph_glm4v::build): both frames'
// patches in 2x2 blocks, a norm if any, the ViT with RMS norms and M-RoPE of
// vision, then the projector: a 2x2 convolution, a product, a norm (eps
// 1e-5), GELU and a gated FFN.
fn build_glm4v(g: G&, c: Clip&) -> GraphInputs {
    let ctx = g.ctx;
    let ps = c.patch_size as i32;
    let n_px = g.nx / c.patch_size;
    let n_py = g.ny / c.patch_size;
    let n_pos = n_px * n_py;
    guard c.patch_bias.p != 0 && c.class_embd.p == 0 else { abort("glm4v: a patch bias and no class embedding expected"); }
    let inp_raw = ggml::new_tensor_4d(ctx, ggml::TYPE_F32, g.nx, g.ny, 3, 1);
    ggml::set_name(inp_raw, "inp_raw");
    ggml::set_input(inp_raw);
    var inp = ggml::conv_2d(ctx, c.patch_embd, inp_raw, ps, ps, 0, 0, 1, 1);
    let positions = ggml::new_tensor_1d(ctx, ggml::TYPE_I32, n_pos * 4);
    ggml::set_name(positions, "positions");
    ggml::set_input(positions);
    guard g.nx % (c.patch_size * 2) == 0 && g.ny % (c.patch_size * 2) == 0 else { abort("glm4v: the image must be a multiple of two patches"); }
    inp = ggml::add(ctx, inp, ggml::conv_2d(ctx, c.patch_embd_1, inp_raw, ps, ps, 0, 0, 1, 1));
    inp = merge_blocks(g, c, ggml::permute(ctx, inp, 1, 2, 0, 3), n_px, n_py);
    inp = ggml::add(ctx, inp, c.patch_bias);
    if c.norm_embd_w.p != 0 { inp = build_norm(g, c, inp, c.norm_embd_w, c.norm_embd_b, true); }
    var cur = build_vit(g, c, inp, n_pos, ggml::NONE, true, ggml::NONE, ggml::NONE, positions);
    // the patch merger: each 2x2 block through a convolution of its size
    let m = c.n_merge;
    let n_out = n_pos / m / m;
    cur = ggml::reshape_4d(ctx, cur, c.n_embd, m, m, n_out);
    cur = ggml::cont(ctx, ggml::permute(ctx, cur, 2, 0, 1, 3));
    cur = ggml::conv_2d(ctx, c.mm_patch_merger_w, cur, m as i32, m as i32, 0, 0, 1, 1);
    cur = ggml::reshape_2d(ctx, cur, ggml::ne(cur, 2), n_out);
    cur = ggml::add(ctx, cur, c.mm_patch_merger_b);
    cur = mm(c, ctx, c.mm_fc_w, cur);
    cur = ggml::mul(ctx, ggml::norm(ctx, cur, 1e-5), c.mm_post_norm_w);
    if c.mm_post_norm_b.p != 0 { cur = ggml::add(ctx, cur, c.mm_post_norm_b); }
    cur = ggml::gelu_erf(ctx, cur);
    cur = build_ffn(g, c, cur, c.mm_ffn);
    ggml::build_forward_expand(g.gf, cur);
    return GraphInputs { inp_raw: inp_raw, positions: positions, emb: cur, window_mask: ggml::NONE,
                         inv_window_idx: ggml::NONE, window_idx: ggml::NONE };
}

// The graph of HunyuanVL's encoder (mtmd_graph_hunyuanvl::build): the ViT
// with its positions resampled on the host, then the perceiver: an RMS norm,
// a 2x2 convolution, GELU, a 1x1 one, a newline after each row, a product
// to the text model's width, the image's begin and end around it, an RMS norm.
fn build_hunyuanvl(g: G&, c: Clip&) -> GraphInputs {
    let ctx = g.ctx;
    let m = c.n_merge;
    let pw = g.nx / c.patch_size;
    let ph = g.ny / c.patch_size;
    let pos_embd = ggml::new_tensor_2d(ctx, ggml::TYPE_F32, c.n_embd, ph * pw);
    ggml::set_name(pos_embd, "hunyuanvl_pos_embd");
    ggml::set_input(pos_embd);
    let inp_raw = ggml::new_tensor_4d(ctx, ggml::TYPE_F32, g.nx, g.ny, 3, 1);
    ggml::set_name(inp_raw, "inp_raw");
    ggml::set_input(inp_raw);
    var inp = ggml::conv_2d(ctx, c.patch_embd, inp_raw, c.patch_size as i32, c.patch_size as i32, 0, 0, 1, 1);
    inp = ggml::reshape_3d(ctx, inp, pw * ph, c.n_embd, 1);
    inp = ggml::cont(ctx, ggml::transpose(ctx, inp));
    if c.patch_bias.p != 0 { inp = ggml::add(ctx, inp, c.patch_bias); }
    var cur = build_vit(g, c, inp, pw * ph, pos_embd);
    cur = ggml::mul(ctx, ggml::rms_norm(ctx, cur, c.eps), c.mm_pre_norm_w);
    cur = ggml::reshape_3d(ctx, cur, c.n_embd, pw, ph);
    cur = ggml::cont(ctx, ggml::permute(ctx, cur, 2, 0, 1, 3));
    cur = ggml::conv_2d(ctx, c.mm_0_w, cur, m as i32, m as i32, 0, 0, 1, 1);
    cur = ggml::add(ctx, cur, ggml::reshape_3d(ctx, c.mm_0_b, 1, 1, ggml::ne(c.mm_0_b, 0)));
    cur = ggml::gelu(ctx, cur);
    cur = ggml::conv_2d(ctx, c.mm_1_w, cur, 1, 1, 0, 0, 1, 1);
    cur = ggml::add(ctx, cur, ggml::reshape_3d(ctx, c.mm_1_b, 1, 1, ggml::ne(c.mm_1_b, 0)));
    let ow = pw / m;
    let oh = ph / m;
    let idim = ggml::ne(cur, 2);
    var nl = ggml::reshape_4d(ctx, c.image_newline, 1, 1, idim, 1);
    nl = ggml::repeat_4d(ctx, nl, 1, oh, idim, 1);
    cur = ggml::concat(ctx, cur, nl, 0);
    cur = ggml::permute(ctx, cur, 1, 2, 0, 3);
    cur = ggml::cont_2d(ctx, cur, idim, (ow + 1) * oh);
    cur = ggml::add(ctx, ggml::mul_mat(ctx, c.mm_model_proj, cur), c.mm_model_proj_b);
    cur = ggml::concat(ctx, ggml::reshape_2d(ctx, c.mm_img_begin, ggml::ne(c.mm_img_begin, 0), 1), cur, 1);
    cur = ggml::concat(ctx, cur, ggml::reshape_2d(ctx, c.mm_img_end, ggml::ne(c.mm_img_end, 0), 1), 1);
    cur = ggml::mul(ctx, ggml::rms_norm(ctx, cur, c.eps), c.mm_post_norm_w);
    ggml::build_forward_expand(g.gf, cur);
    return GraphInputs { inp_raw: inp_raw, positions: ggml::NONE, emb: cur, window_mask: ggml::NONE,
                         inv_window_idx: ggml::NONE, window_idx: ggml::NONE, pos_embd: pos_embd };
}

// HunyuanVL's learned positions (a square grid) resampled on the host to
// out_w by out_h patches, bilinear with the scale (target + 0.1) / grid and
// ggml's pixel centers, [n_embd, out_h * out_w] into out.
fn hunyuanvl_pos_embd(c: Clip&, out_w: i64, out_h: i64, out: f32[>..]&) {
    let n_embd = ggml::ne(c.pos_embd, 0);
    let n_pos = ggml::ne(c.pos_embd, 1);
    let n_grid = round(sqrt(n_pos as f64)) as i64;
    guard n_grid * n_grid == n_pos else { abort("hunyuanvl: the learned positions are not a square grid"); }
    var src: f32[>..] = [];
    src.resize(n_embd * n_pos, 0.0);
    ggml::backend_get_f32(c.pos_embd, src, 0);
    out.clear();
    out.resize(n_embd * out_h * out_w, 0.0);
    let sx: f32 = (out_w as f32 + 0.1) / n_grid as f32;
    let sy: f32 = (out_h as f32 + 0.1) / n_grid as f32;
    for y in out_h {
        let fy: f32 = (y as f32 + 0.5) / sy - 0.5;
        let y0 = clamp(floor(fy) as i64, 0, n_grid - 1);
        let y1 = clamp(floor(fy) as i64 + 1, 0, n_grid - 1);
        let wy1: f32 = clamp(fy - y0 as f32, 0.0, 1.0);
        let wy0: f32 = 1.0 - wy1;
        for x in out_w {
            let fx: f32 = (x as f32 + 0.5) / sx - 0.5;
            let x0 = clamp(floor(fx) as i64, 0, n_grid - 1);
            let x1 = clamp(floor(fx) as i64 + 1, 0, n_grid - 1);
            let wx1: f32 = clamp(fx - x0 as f32, 0.0, 1.0);
            let wx0: f32 = 1.0 - wx1;
            let w00 = wy0 * wx0;
            let w01 = wy0 * wx1;
            let w10 = wy1 * wx0;
            let w11 = wy1 * wx1;
            let s00 = (y0 * n_grid + x0) * n_embd;
            let s01 = (y0 * n_grid + x1) * n_embd;
            let s10 = (y1 * n_grid + x0) * n_embd;
            let s11 = (y1 * n_grid + x1) * n_embd;
            let d = (y * out_w + x) * n_embd;
            for ch in n_embd {
                out[d + ch] = w00 * src[s00 + ch] + w01 * src[s01 + ch] + w10 * src[s10 + ch] + w11 * src[s11 + ch];
            }
        }
    }
}

// The graph of gemma4's vision encoder (mtmd_graph_gemma4v::build): the
// pixels to [-1, 1], the patches with the learned positions of their column
// and row (two tables), the ViT with RMS norms, per-head Q and K norms, V
// normed, NEOX 2D RoPE and post norms, then the pooler (3x3 averages scaled
// by sqrt(n_embd)), the standardization and the RMS-normed projection.
fn build_gemma4v(g: G&, c: Clip&) -> GraphInputs {
    let ctx = g.ctx;
    let n_px = g.nx / c.patch_size;
    let n_py = g.ny / c.patch_size;
    let n_patches = n_px * n_py;
    let inp_raw_in = ggml::new_tensor_4d(ctx, ggml::TYPE_F32, g.nx, g.ny, 3, 1);
    ggml::set_name(inp_raw_in, "inp_raw");
    ggml::set_input(inp_raw_in);
    let inp_raw = ggml::scale_bias(ctx, inp_raw_in, 2.0, -1.0);
    var inp = ggml::conv_2d(ctx, c.patch_embd, inp_raw, c.patch_size as i32, c.patch_size as i32, 0, 0, 1, 1);
    inp = ggml::reshape_3d(ctx, inp, n_patches, c.n_embd, 1);
    inp = ggml::cont(ctx, ggml::transpose(ctx, inp));
    // pos_w: each patch's column (pos_x), pos_h: its row (pos_y)
    let pos_x = ggml::new_tensor_1d(ctx, ggml::TYPE_I32, n_patches);
    ggml::set_name(pos_x, "pos_x");
    ggml::set_input(pos_x);
    let pos_y = ggml::new_tensor_1d(ctx, ggml::TYPE_I32, n_patches);
    ggml::set_name(pos_y, "pos_y");
    ggml::set_input(pos_y);
    let pos_size = ggml::ne(c.pos_embd, 1);
    let nb1 = ggml::row_size(ggml::tensor_type(c.pos_embd), c.n_embd);
    let tbl_x = ggml::view_2d(ctx, c.pos_embd, c.n_embd, pos_size, nb1, 0);
    let tbl_y = ggml::view_2d(ctx, c.pos_embd, c.n_embd, pos_size, nb1, pos_size * nb1);
    inp = ggml::add(ctx, inp, ggml::get_rows(ctx, tbl_x, pos_x));
    inp = ggml::add(ctx, inp, ggml::get_rows(ctx, tbl_y, pos_y));
    var cur = build_vit(g, c, inp, n_patches, ggml::NONE, true, pos_y, pos_x);
    let k = c.n_merge;
    guard k > 0 else { abort("gemma4v: the pooling kernel must be > 0"); }
    cur = ggml::cont_4d(ctx, ggml::transpose(ctx, cur), n_px, n_py, c.n_embd, 1);
    cur = ggml::pool_2d(ctx, cur, ggml::OP_POOL_AVG, k as i32, k as i32, k as i32, k as i32, 0.0, 0.0);
    cur = ggml::reshape_3d(ctx, cur, (n_px / k) * (n_py / k), c.n_embd, 1);
    cur = ggml::cont(ctx, ggml::transpose(ctx, cur));
    cur = ggml::scale(ctx, cur, sqrt(c.n_embd as f32));
    if c.std_bias.p != 0 && c.std_scale.p != 0 {
        cur = ggml::mul(ctx, ggml::sub(ctx, cur, c.std_bias), c.std_scale);
    }
    cur = ggml::rms_norm(ctx, cur, c.eps);
    cur = mm(c, ctx, c.mm_input_proj_w, cur);
    ggml::build_forward_expand(g.gf, cur);
    return GraphInputs { inp_raw: inp_raw_in, positions: ggml::NONE, emb: cur, window_mask: ggml::NONE,
                         inv_window_idx: ggml::NONE, window_idx: ggml::NONE, pos_h: pos_y, pos_w: pos_x };
}

// The graph of LLaVA's encoder with the MLP projector (mtmd_graph_llava::build):
// the patches with the CLS token after them, learned positions, the layers up
// to the deepest feature layer (the second to last by default), the outputs
// of the feature layers side by side (granite-vision), the patches' rows and
// the MLP (GELU).
fn build_llava(g: G&, c: Clip&) -> GraphInputs {
    let ctx = g.ctx;
    let n_px = g.nx / c.patch_size;
    let n_py = g.ny / c.patch_size;
    guard n_px == n_py else { abort("llava: only square images supported"); }
    let n_patches = n_px * n_py;
    let n_pos = n_patches + (if c.class_embd.p != 0 { 1 } else { 0 });
    // the second to last layer by default, glm-edge's last
    var max_feature_layer = if c.proj == Projector.GlmEdge { c.n_layer } else { c.n_layer - 1 };
    if feature_layers.len > 0 {
        var deepest = -1;
        for f in feature_layers { deepest = max(deepest, f); }
        max_feature_layer = deepest;
    }
    let inp_raw = ggml::new_tensor_4d(ctx, ggml::TYPE_F32, g.nx, g.ny, 3, 1);
    ggml::set_name(inp_raw, "inp_raw");
    ggml::set_input(inp_raw);
    var inp = ggml::conv_2d(ctx, c.patch_embd, inp_raw, c.patch_size as i32, c.patch_size as i32, 0, 0, 1, 1);
    inp = ggml::reshape_3d(ctx, inp, n_patches, c.n_embd, 1);
    inp = ggml::cont(ctx, ggml::transpose(ctx, inp));
    if c.patch_bias.p != 0 { inp = ggml::add(ctx, inp, c.patch_bias); }
    if c.class_embd.p != 0 { inp = ggml::concat(ctx, inp, c.class_embd, 1); }
    let positions = ggml::new_tensor_1d(ctx, ggml::TYPE_I32, n_pos);
    ggml::set_name(positions, "positions");
    ggml::set_input(positions);
    inp = ggml::add(ctx, inp, ggml::get_rows(ctx, c.pos_embd, positions));
    var inpL = inp;
    if c.pre_ln_w.p != 0 { inpL = build_norm(g, c, inpL, c.pre_ln_w, c.pre_ln_b, false); }
    let d_head = c.n_embd / c.n_head;
    let kq_scale: f32 = 1.0 / sqrt(d_head as f32);
    var stack = ggml::NONE;
    for il in max_feature_layer {
        let ly = c.layers[il];
        if contains(feature_layers, il) { stack = if stack.p == 0 { inpL } else { ggml::concat(ctx, stack, inpL, 0) }; }
        var cur = build_norm(g, c, inpL, ly.ln_1_w, ly.ln_1_b, false);
        var q = mm(c, ctx, ly.q_w, cur);
        if ly.q_b.p != 0 { q = ggml::add(ctx, q, ly.q_b); }
        var k = mm(c, ctx, ly.k_w, cur);
        if ly.k_b.p != 0 { k = ggml::add(ctx, k, ly.k_b); }
        var v = mm(c, ctx, ly.v_w, cur);
        if ly.v_b.p != 0 { v = ggml::add(ctx, v, ly.v_b); }
        q = ggml::reshape_3d(ctx, q, d_head, c.n_head, n_pos);
        k = ggml::reshape_3d(ctx, k, d_head, c.n_head, n_pos);
        v = ggml::reshape_3d(ctx, v, d_head, c.n_head, n_pos);
        cur = build_attn(g, c, ly, q, k, v, kq_scale);
        cur = ggml::add(ctx, cur, inpL);
        inpL = cur;
        cur = build_norm(g, c, cur, ly.ln_2_w, ly.ln_2_b, false);
        cur = build_ffn(g, c, cur, ly);
        cur = ggml::add(ctx, inpL, cur);
        inpL = cur;
    }
    if c.post_ln_w.p != 0 { inpL = build_norm(g, c, inpL, c.post_ln_w, c.post_ln_b, false); }
    if contains(feature_layers, max_feature_layer) { stack = if stack.p == 0 { inpL } else { ggml::concat(ctx, stack, inpL, 0) }; }
    var emb = if stack.p != 0 { stack } else { inpL };
    if c.proj == Projector.GlmEdge {
        // glm-edge's adapter (no llava projector): the patches as a grid through a
        // 2x2 stride-2 convolution, then linear, LayerNorm, GELU, the gated MLP
        // (SwiGLU), and the image's begin and end around it
        let gridsz = sqrt(ggml::ne(emb, 1) as f64) as i64;
        emb = ggml::permute(ctx, emb, 1, 0, 2, 3);
        emb = ggml::cont_3d(ctx, emb, gridsz, gridsz, ggml::ne(emb, 1));
        emb = ggml::conv_2d(ctx, c.mm_adapter_conv_w, emb, 2, 2, 0, 0, 1, 1);
        emb = ggml::reshape_3d(ctx, emb, ggml::ne(emb, 0) * ggml::ne(emb, 1), ggml::ne(emb, 2), 1);
        emb = ggml::cont(ctx, ggml::permute(ctx, emb, 1, 0, 2, 3));
        emb = ggml::add(ctx, emb, c.mm_adapter_conv_b);
        emb = mm(c, ctx, c.mm_0_w, emb);
        emb = ggml::norm(ctx, emb, c.eps);
        emb = ggml::add(ctx, ggml::mul(ctx, emb, c.mm_input_norm_w), c.mm_input_norm_b);
        emb = ggml::gelu(ctx, emb);
        let x = mm(c, ctx, c.mm_1_w, emb);
        emb = mm(c, ctx, c.mm_2_w, emb);
        emb = ggml::swiglu_split(ctx, emb, x);
        emb = mm(c, ctx, c.mm_3_w, emb);
        emb = ggml::concat(ctx, c.mm_img_begin, emb, 1);
        emb = ggml::concat(ctx, emb, c.mm_img_end, 1);
        ggml::build_forward_expand(g.gf, emb);
        return GraphInputs { inp_raw: inp_raw, positions: positions, emb: emb, window_mask: ggml::NONE,
                             inv_window_idx: ggml::NONE, window_idx: ggml::NONE };
    }
    emb = ggml::reshape_2d(ctx, emb, ggml::ne(emb, 0), ggml::ne(emb, 1));
    let patches = ggml::new_tensor_1d(ctx, ggml::TYPE_I32, n_patches);
    ggml::set_name(patches, "patches");
    ggml::set_input(patches);
    emb = ggml::get_rows(ctx, emb, patches);
    if c.proj == Projector.Ldp {
        // MobileVLM's LDP: the GELU MLP, then as a grid two MobileNetV3 blocks
        // (the first with a residual, the second of stride 2)
        emb = ggml::add(ctx, mm(c, ctx, c.mm_1_w, emb), c.mm_1_b);
        emb = ggml::gelu(ctx, emb);
        emb = ggml::add(ctx, mm(c, ctx, c.mm_3_w, emb), c.mm_3_b);
        var grid = ggml::permute(ctx, emb, 1, 0, 2, 3);
        grid = ggml::cont_4d(ctx, grid, n_px, n_py, ggml::ne(grid, 1), ggml::ne(grid, 2));
        var cur = ldp_block(g, c, ldp_blocks[0], grid, 1);
        cur = ggml::cont(ctx, ggml::permute(ctx, cur, 2, 0, 1, 3));
        cur = ggml::add(ctx, grid, cur);
        cur = ldp_block(g, c, ldp_blocks[1], cur, 2);
        emb = ggml::reshape_3d(ctx, cur, ggml::ne(cur, 0), ggml::ne(cur, 1) * ggml::ne(cur, 2), ggml::ne(cur, 3));
        ggml::build_forward_expand(g.gf, emb);
        return GraphInputs { inp_raw: inp_raw, positions: positions, emb: emb, window_mask: ggml::NONE,
                             inv_window_idx: ggml::NONE, window_idx: ggml::NONE, patches: patches };
    }
    emb = ggml::add(ctx, mm(c, ctx, c.mm_0_w, emb), c.mm_0_b);
    emb = ggml::gelu(ctx, emb);
    emb = ggml::add(ctx, mm(c, ctx, c.mm_2_w, emb), c.mm_2_b);
    if c.proj == Projector.Ldpv2 {
        // MobileVLM V2's LDPv2: the patches as a grid, a 2x2 average pool, then a
        // depthwise 3x3 convolution (PEG) with its bias added to the pooled grid
        var grid = ggml::permute(ctx, emb, 1, 0, 2, 3);
        grid = ggml::cont_4d(ctx, grid, n_px, n_py, ggml::ne(grid, 1), ggml::ne(grid, 2));
        grid = ggml::pool_2d(ctx, grid, ggml::OP_POOL_AVG, 2, 2, 2, 2, 0.0, 0.0);
        var peg = ggml::conv_2d_dw(ctx, c.mm_peg_w, grid, 1, 1, 1, 1, 1, 1);
        peg = ggml::cont(ctx, ggml::permute(ctx, peg, 1, 2, 0, 3));
        peg = ggml::add(ctx, peg, c.mm_peg_b);
        grid = ggml::cont(ctx, ggml::permute(ctx, grid, 1, 2, 0, 3));
        peg = ggml::add(ctx, peg, grid);
        emb = ggml::reshape_3d(ctx, peg, ggml::ne(peg, 0), ggml::ne(peg, 1) * ggml::ne(peg, 2), ggml::ne(peg, 3));
    }
    ggml::build_forward_expand(g.gf, emb);
    return GraphInputs { inp_raw: inp_raw, positions: positions, emb: emb, window_mask: ggml::NONE,
                         inv_window_idx: ggml::NONE, window_idx: ggml::NONE, patches: patches };
}

// MobileVLM's LDP: a block's weights (mm.model.mb_block.N.block.*)
struct LdpBlock {
    dw_w: ggml::Tensor, ln0_w: ggml::Tensor, ln0_b: ggml::Tensor,   // the depthwise 3x3 convolution and its norm
    fc1_w: ggml::Tensor, fc1_b: ggml::Tensor, fc2_w: ggml::Tensor, fc2_b: ggml::Tensor,   // squeeze and excite
    pw_w: ggml::Tensor, ln2_w: ggml::Tensor, ln2_b: ggml::Tensor,   // the pointwise convolution and its norm
}
var ldp_blocks: LdpBlock[>..] = [];

// An LDP block over the grid x [w, h, n_embd]: the depthwise convolution of
// the stride, LayerNorm, hardswish, squeeze and excite (the global average,
// fc1, ReLU, fc2, hardsigmoid, times the hardswish), the pointwise
// convolution and LayerNorm; [n_embd, w', h'] out.
fn ldp_block(g: G&, c: Clip&, b: LdpBlock, x: ggml::Tensor, stride: i32) -> ggml::Tensor {
    let ctx = g.ctx;
    var cur = ggml::conv_2d_dw(ctx, b.dw_w, x, stride, stride, 1, 1, 1, 1);
    cur = ggml::cont(ctx, ggml::permute(ctx, cur, 1, 2, 0, 3));
    cur = ggml::norm(ctx, cur, c.eps);
    cur = ggml::add(ctx, ggml::mul(ctx, cur, b.ln0_w), b.ln0_b);
    cur = ggml::cont(ctx, ggml::permute(ctx, cur, 2, 0, 1, 3));
    let hw = ggml::hardswish(ctx, cur);
    var se = ggml::pool_2d(ctx, hw, ggml::OP_POOL_AVG, ggml::ne(hw, 0) as i32, ggml::ne(hw, 1) as i32,
                           ggml::ne(hw, 0) as i32, ggml::ne(hw, 1) as i32, 0.0, 0.0);
    se = ggml::reshape_2d(ctx, se, ggml::ne(se, 0) * ggml::ne(se, 1) * ggml::ne(se, 2), ggml::ne(se, 3));
    se = ggml::add(ctx, mm(c, ctx, b.fc1_w, se), b.fc1_b);
    se = ggml::relu(ctx, se);
    se = ggml::add(ctx, mm(c, ctx, b.fc2_w, se), b.fc2_b);
    se = ggml::hardsigmoid(ctx, se);
    se = ggml::reshape_4d(ctx, se, 1, 1, ggml::ne(se, 0), ggml::ne(se, 1));
    cur = ggml::mul(ctx, hw, se);
    let w = ggml::ne(cur, 0);
    let h = ggml::ne(cur, 1);
    cur = ggml::reshape_3d(ctx, cur, w * h, ggml::ne(cur, 2), ggml::ne(cur, 3));
    cur = ggml::cont(ctx, ggml::permute(ctx, cur, 1, 0, 2, 3));
    cur = mm(c, ctx, b.pw_w, cur);
    cur = ggml::reshape_4d(ctx, cur, ggml::ne(cur, 0), w, h, ggml::ne(cur, 3));
    cur = ggml::norm(ctx, cur, c.eps);
    return ggml::add(ctx, ggml::mul(ctx, cur, b.ln2_w), b.ln2_b);
}

fn contains(xs: const i64[:], x: i64) -> bool {
    for v in xs { if v == x { return true; } }
    return false;
}

// mtmd_image_preprocessor_llava_uhd with pinpoints: the overview resized to
// a tile; an image larger than a tile also resized into the best pinpoint,
// padded on black keeping its ratio, and cut into tiles, row after row.
fn preprocess_llava_uhd(c: Clip&, img: ImageU8&, out: Preproc&) {
    guard pinpoints.len > 0 else { abort("llava: only the pinpoints' slicing is ported (llava-1.6, granite-vision)"); }
    let sz = c.image_size;
    var overview = ImageU8 { nx: 0, ny: 0, buf: [] };
    resize_image(img, sz, sz, c.resize_algo, overview);
    out.has_overview = true;
    to_f32(overview, true, c.image_mean[..], c.image_std[..], out.overview);
    guard img.nx > sz || img.ny > sz else { return; }
    let w, h = best_resolution(pinpoints, img.nx, img.ny);
    var refined = ImageU8 { nx: 0, ny: 0, buf: [] };
    resize_image_padded(img, w, h, c.resize_algo, refined);
    var y = 0;
    while y < h {
        var x = 0;
        while x < w {
            var s = ImageU8 { nx: 0, ny: 0, buf: [] };
            crop_image(refined, x, y, min(sz, w - x), min(sz, h - y), s);
            add_slice(c, s, out);
            x += sz;
        }
        y += sz;
    }
    out.grid_x = w / sz;
    out.grid_y = h / sz;
}

// The graph of MiniCPM-V's encoder (mtmd_graph_minicpmv::build): the ViT with
// learned positions by bucket, then the resampler: its queries attend over
// the ViT's output projected and normed, the keys with 2D sincos positions
// (pos_h, pos_w, omega: inputs), a norm and the projection.
// MiniCPM-V 4.6: the ViT merger after the layer mcv46_insert (its window
// attention, and its 2x2 downsample's norm and MLP), and the graph's inputs
// past GraphInputs' (the windows' order, their mask, the 2x2 gathers)
var mcv46_insert = 0;
var mcv46_attn = ClipLayer { .. };
var mcv46_ds = ClipLayer { .. };
struct Mcv46Inputs { window_idx: ggml::Tensor, inv_window_idx: ggml::Tensor, mask: ggml::Tensor,
                     vds: ggml::Tensor[..4], mds: ggml::Tensor[..4] }
var mcv46_in = Mcv46Inputs { .. };

fn i32_input(ctx: ggml::Ctx, name: const u8[:], n: i64) -> ggml::Tensor {
    let t = ggml::new_tensor_1d(ctx, ggml::TYPE_I32, n);
    ggml::set_name(t, name);
    ggml::set_input(t);
    return t;
}

// The ViT's layers il0 to il1 over n_pos tokens (build_vit_layers).
fn minicpmv46_layers(g: G&, c: Clip&, x: ggml::Tensor, il0: i64, il1: i64, n_pos: i64) -> ggml::Tensor {
    let ctx = g.ctx;
    let d_head = c.n_embd / c.n_head;
    let kq_scale: f32 = 1.0 / sqrt(d_head as f32);
    var input = x;
    for il in il0..il1 {
        let ly = c.layers[il];
        var cur = build_norm(g, c, input, ly.ln_1_w, ly.ln_1_b, false);
        var q = mm(c, ctx, ly.q_w, cur);
        if ly.q_b.p != 0 { q = ggml::add(ctx, q, ly.q_b); }
        var k = mm(c, ctx, ly.k_w, cur);
        if ly.k_b.p != 0 { k = ggml::add(ctx, k, ly.k_b); }
        var v = mm(c, ctx, ly.v_w, cur);
        if ly.v_b.p != 0 { v = ggml::add(ctx, v, ly.v_b); }
        q = ggml::reshape_3d(ctx, q, d_head, c.n_head, n_pos);
        k = ggml::reshape_3d(ctx, k, d_head, c.n_head, n_pos);
        v = ggml::reshape_3d(ctx, v, d_head, c.n_head, n_pos);
        cur = build_attn(g, c, ly, q, k, v, kq_scale);
        if ly.ls_1_w.p != 0 { cur = ggml::mul(ctx, cur, ly.ls_1_w); }
        cur = ggml::add(ctx, cur, input);
        input = cur;
        cur = build_norm(g, c, cur, ly.ln_2_w, ly.ln_2_b, false);
        cur = build_ffn(g, c, cur, ly);
        if ly.ls_2_w.p != 0 { cur = ggml::mul(ctx, cur, ly.ls_2_w); }
        input = ggml::add(ctx, input, cur);
    }
    return input;
}

// The four rows of each 2x2 block side by side.
fn concat_2x2(ctx: ggml::Ctx, p: const ggml::Tensor[:]) -> ggml::Tensor {
    var cat = p[0];
    for i in 1..4 { cat = ggml::concat(ctx, cat, p[i], 0); }
    return cat;
}

// The graph of MiniCPM-V 4.6's encoder (mtmd_graph_minicpmv4_6::build): the
// ViT with its learned positions by bucket; with a merge of 4, after the
// layer mcv46_insert the ViT merger (an attention within each 2x2 window,
// the windows' tokens next to each other, then each 2x2 block's four rows
// normed through a GELU MLP plus their mean), the rest of the layers over
// a quarter of the tokens; the post-norm; the final merger (each 2x2
// block's rows normed through a GELU (erf) MLP).
fn build_minicpmv46(g: G&, c: Clip&) -> GraphInputs {
    let ctx = g.ctx;
    let merger = c.n_merge == 4;
    let pw = g.nx / c.patch_size;
    let ph = g.ny / c.patch_size;
    let n_pos = pw * ph;
    let n_ds = (ph / 2) * (pw / 2);
    let n_out = if merger { (ph / 4) * (pw / 4) } else { n_ds };
    let positions = i32_input(ctx, "positions", n_pos);
    let learned = ggml::get_rows(ctx, c.pos_embd, positions);
    mcv46_in = Mcv46Inputs { .. };
    if merger {
        mcv46_in.window_idx = i32_input(ctx, "vit_merger_window_idx", n_pos);
        mcv46_in.inv_window_idx = i32_input(ctx, "vit_merger_inv_window_idx", n_pos);
        mcv46_in.mask = ggml::new_tensor_2d(ctx, if c.flash_attn { ggml::TYPE_F16 } else { ggml::TYPE_F32 }, n_pos, n_pos);
        ggml::set_name(mcv46_in.mask, "inp_attn_mask");
        ggml::set_input(mcv46_in.mask);
        for i in 4 { mcv46_in.vds.push(i32_input(ctx, str("vit_merger_ds_idx_", i), n_ds)); }
    }
    for i in 4 { mcv46_in.mds.push(i32_input(ctx, str("merger_ds_idx_", i), n_out)); }
    let inp_raw = ggml::new_tensor_4d(ctx, ggml::TYPE_F32, g.nx, g.ny, 3, 1);
    ggml::set_name(inp_raw, "inp_raw");
    ggml::set_input(inp_raw);
    var inp = ggml::conv_2d(ctx, c.patch_embd, inp_raw, c.patch_size as i32, c.patch_size as i32, 0, 0, 1, 1);
    inp = ggml::reshape_3d(ctx, inp, n_pos, c.n_embd, 1);
    inp = ggml::cont(ctx, ggml::transpose(ctx, inp));
    if c.patch_bias.p != 0 { inp = ggml::add(ctx, inp, c.patch_bias); }
    inp = ggml::add(ctx, inp, learned);
    var inpL = inp;
    if c.pre_ln_w.p != 0 { inpL = build_norm(g, c, inpL, c.pre_ln_w, c.pre_ln_b, false); }
    if merger {
        inpL = minicpmv46_layers(g, c, inpL, 0, mcv46_insert + 1, n_pos);
        // the ViT merger's window attention, in window order
        let residual = inpL;
        var cur = build_norm(g, c, inpL, mcv46_attn.ln_1_w, mcv46_attn.ln_1_b, false);
        cur = ggml::get_rows(ctx, cur, mcv46_in.window_idx);
        let d_head = c.n_embd / c.n_head;
        var q = mm(c, ctx, mcv46_attn.q_w, cur);
        if mcv46_attn.q_b.p != 0 { q = ggml::add(ctx, q, mcv46_attn.q_b); }
        var k = mm(c, ctx, mcv46_attn.k_w, cur);
        if mcv46_attn.k_b.p != 0 { k = ggml::add(ctx, k, mcv46_attn.k_b); }
        var v = mm(c, ctx, mcv46_attn.v_w, cur);
        if mcv46_attn.v_b.p != 0 { v = ggml::add(ctx, v, mcv46_attn.v_b); }
        q = ggml::reshape_3d(ctx, q, d_head, c.n_head, n_pos);
        k = ggml::reshape_3d(ctx, k, d_head, c.n_head, n_pos);
        v = ggml::reshape_3d(ctx, v, d_head, c.n_head, n_pos);
        cur = build_attn(g, c, mcv46_attn, q, k, v, 1.0 / sqrt(d_head as f32), mcv46_in.mask);
        cur = ggml::get_rows(ctx, cur, mcv46_in.inv_window_idx);
        inpL = ggml::add(ctx, cur, residual);
        // its 2x2 downsample: the mean of each block plus the MLP (GELU, tanh) of its rows side by side
        var p: ggml::Tensor[..4] = [];
        for i in 4 { p.push(ggml::get_rows(ctx, inpL, mcv46_in.vds[i])); }
        var mean = ggml::add(ctx, p[0], p[1]);
        mean = ggml::add(ctx, mean, p[2]);
        mean = ggml::add(ctx, mean, p[3]);
        mean = ggml::scale(ctx, mean, 0.25);
        cur = build_norm(g, c, concat_2x2(ctx, p[..]), mcv46_ds.ln_1_w, mcv46_ds.ln_1_b, false);
        cur = build_mlp(g, cur, mcv46_ds.ff_up_w, mcv46_ds.ff_up_b, mcv46_ds.ff_down_w, mcv46_ds.ff_down_b);
        inpL = ggml::add(ctx, cur, mean);
        inpL = minicpmv46_layers(g, c, inpL, mcv46_insert + 1, c.n_layer, n_ds);
    } else {
        inpL = minicpmv46_layers(g, c, inpL, 0, c.n_layer, n_pos);
    }
    if c.post_ln_w.p != 0 { inpL = build_norm(g, c, inpL, c.post_ln_w, c.post_ln_b, false); }
    // the final merger (MiniCPMV4_6DownsampleMLP): each block's rows normed, the MLP (GELU, erf)
    var pm: ggml::Tensor[..4] = [];
    for i in 4 { pm.push(ggml::get_rows(ctx, inpL, mcv46_in.mds[i])); }
    var emb = build_norm(g, c, concat_2x2(ctx, pm[..]), c.mm_input_norm_w, c.mm_input_norm_b, false);
    emb = build_mlp(g, emb, c.mm_1_w, c.mm_1_b, c.mm_2_w, c.mm_2_b, true);
    ggml::build_forward_expand(g.gf, emb);
    return GraphInputs { inp_raw: inp_raw, positions: positions, emb: emb, window_mask: ggml::NONE,
                         inv_window_idx: ggml::NONE, window_idx: ggml::NONE };
}

// minicpmv4_6's inputs: the learned positions by bucket (70 a side), the
// windows' order and its inverse, the block-diagonal mask (each window of
// 4 attends to itself), the 2x2 gathers of the ViT merger and of the final one.
fn minicpmv46_inputs(c: Clip&, pw: i64, ph: i64, q: GraphInputs&) {
    var positions: i32[>..] = [];
    for i in ph {
        for j in pw {
            let bh = floor(70.0 * i as f64 / ph as f64) as i64;
            let bw = floor(70.0 * j as f64 / pw as f64) as i64;
            positions.push((bh * 70 + bw) as i32);
        }
    }
    ggml::backend_set_i32(q.positions, positions);
    let half_h = ph / 2;
    let half_w = pw / 2;
    fn ds_idx(off_r: i64, off_c: i64, ds_h: i64, ds_w: i64, stride_w: i64, t: ggml::Tensor) {
        var idx: i32[>..] = [];
        for i in ds_h {
            for j in ds_w { idx.push(((2 * i + off_r) * stride_w + 2 * j + off_c) as i32); }
        }
        ggml::backend_set_i32(t, idx);
    }
    let merger = c.n_merge == 4;
    let n_pos = pw * ph;
    if merger {
        var win: i32[>..] = [];
        for wi in half_h {
            for wj in half_w {
                win.push(((2 * wi) * pw + 2 * wj) as i32);
                win.push(((2 * wi) * pw + 2 * wj + 1) as i32);
                win.push(((2 * wi + 1) * pw + 2 * wj) as i32);
                win.push(((2 * wi + 1) * pw + 2 * wj + 1) as i32);
            }
        }
        var inv: i32[>..] = [];
        inv.resize(n_pos, 0);
        for w, i in win { inv[w] = i as i32; }
        ggml::backend_set_i32(mcv46_in.window_idx, win);
        ggml::backend_set_i32(mcv46_in.inv_window_idx, inv);
        // std::numeric_limits<float>::lowest() off the 4x4 blocks of the diagonal
        var mask: f32[>..] = [];
        mask.resize(n_pos * n_pos, -3.4028234663852886e38);
        for wi in n_pos / 4 {
            for i in 4 {
                for j in 4 { mask[(wi * 4 + i) * n_pos + wi * 4 + j] = 0.0; }
            }
        }
        if c.flash_attn { ggml::backend_set_f16(mcv46_in.mask, mask); } else { ggml::backend_set_f32(mcv46_in.mask, mask); }
        ds_idx(0, 0, half_h, half_w, pw, mcv46_in.vds[0]);
        ds_idx(0, 1, half_h, half_w, pw, mcv46_in.vds[1]);
        ds_idx(1, 0, half_h, half_w, pw, mcv46_in.vds[2]);
        ds_idx(1, 1, half_h, half_w, pw, mcv46_in.vds[3]);
    }
    let mh = if merger { half_h } else { ph };
    let mw = if merger { half_w } else { pw };
    ds_idx(0, 0, mh / 2, mw / 2, mw, mcv46_in.mds[0]);
    ds_idx(0, 1, mh / 2, mw / 2, mw, mcv46_in.mds[1]);
    ds_idx(1, 0, mh / 2, mw / 2, mw, mcv46_in.mds[2]);
    ds_idx(1, 1, mh / 2, mw / 2, mw, mcv46_in.mds[3]);
}

fn build_minicpmv(g: G&, c: Clip&) -> GraphInputs {
    let ctx = g.ctx;
    let n_pos = (g.nx / c.patch_size) * (g.ny / c.patch_size);
    let n_embd_proj = n_mmproj_embd(c);
    let omega = ggml::new_tensor_1d(ctx, ggml::TYPE_F32, n_embd_proj / 4);
    ggml::set_name(omega, "omega");
    ggml::set_input(omega);
    let pos_h = ggml::new_tensor_2d(ctx, ggml::TYPE_F32, 1, n_pos);
    ggml::set_name(pos_h, "pos_h");
    ggml::set_input(pos_h);
    let pos_w = ggml::new_tensor_2d(ctx, ggml::TYPE_F32, 1, n_pos);
    ggml::set_name(pos_w, "pos_w");
    ggml::set_input(pos_w);
    let positions = ggml::new_tensor_1d(ctx, ggml::TYPE_I32, n_pos);
    ggml::set_name(positions, "positions");
    ggml::set_input(positions);
    let learned = ggml::get_rows(ctx, c.pos_embd, positions);
    let inp_raw = ggml::new_tensor_4d(ctx, ggml::TYPE_F32, g.nx, g.ny, 3, 1);
    ggml::set_name(inp_raw, "inp_raw");
    ggml::set_input(inp_raw);
    var inp = ggml::conv_2d(ctx, c.patch_embd, inp_raw, c.patch_size as i32, c.patch_size as i32, 0, 0, 1, 1);
    inp = ggml::reshape_3d(ctx, inp, n_pos, c.n_embd, 1);
    inp = ggml::cont(ctx, ggml::transpose(ctx, inp));
    if c.patch_bias.p != 0 { inp = ggml::add(ctx, inp, c.patch_bias); }
    let emb = build_vit(g, c, inp, n_pos, learned);
    var q = c.rs_query;
    var v = mm(c, ctx, c.rs_kv, emb);
    q = build_norm(g, c, q, c.rs_ln_q_w, c.rs_ln_q_b, false);
    v = build_norm(g, c, v, c.rs_ln_kv_w, c.rs_ln_kv_b, false);
    // sincos: omega times each position, sin then cos, x then y
    let omega_b = ggml::repeat_4d(ctx, omega, ggml::ne(omega, 0), n_pos, 1, 1);
    let theta_x = ggml::mul(ctx, omega_b, pos_w);
    let theta_y = ggml::mul(ctx, omega_b, pos_h);
    let pe_x = ggml::concat(ctx, ggml::sin(ctx, theta_x), ggml::cos(ctx, theta_x), 0);
    let pe_y = ggml::concat(ctx, ggml::sin(ctx, theta_y), ggml::cos(ctx, theta_y), 0);
    let k = ggml::add(ctx, v, ggml::concat(ctx, pe_x, pe_y, 0));
    let d_head = 128;
    let n_head = n_embd_proj / d_head;
    var qq = ggml::add(ctx, mm(c, ctx, c.rs_q_w, q), c.rs_q_b);
    var kk = ggml::add(ctx, mm(c, ctx, c.rs_k_w, k), c.rs_k_b);
    var vv = ggml::add(ctx, mm(c, ctx, c.rs_v_w, v), c.rs_v_b);
    qq = ggml::reshape_3d(ctx, qq, d_head, n_head, c.minicpmv_query_num);
    kk = ggml::reshape_3d(ctx, kk, d_head, n_head, n_pos);
    vv = ggml::reshape_3d(ctx, vv, d_head, n_head, n_pos);
    let rs = ClipLayer { o_w: c.rs_o_w, o_b: c.rs_o_b, .. };
    var cur = build_attn(g, c, rs, qq, kk, vv, 1.0 / sqrt(d_head as f32));
    cur = build_norm(g, c, cur, c.rs_ln_post_w, c.rs_ln_post_b, false);
    cur = mm(c, ctx, c.mm_model_proj, cur);
    ggml::build_forward_expand(g.gf, cur);
    return GraphInputs { inp_raw: inp_raw, positions: positions, emb: cur, window_mask: ggml::NONE,
                         inv_window_idx: ggml::NONE, window_idx: ggml::NONE, pos_h: pos_h, pos_w: pos_w, omega: omega };
}

// MiniCPM-V's inputs (mtmd_subcontext's): the ViT's positions by bucket of
// 70 a side, each patch's row and column as floats, and omega.
fn minicpmv_inputs(c: Clip&, pw: i64, ph: i64, q: GraphInputs&) {
    var positions: i32[>..] = [];
    for i in ph {
        for j in pw {
            let bh = floor(70.0 * i as f64 / ph as f64) as i64;
            let bw = floor(70.0 * j as f64 / pw as f64) as i64;
            positions.push((bh * 70 + bw) as i32);
        }
    }
    ggml::backend_set_i32(q.positions, positions);
    var ph_data: f32[>..] = [];
    var pw_data: f32[>..] = [];
    for i in pw * ph {
        ph_data.push((i / pw) as f32);
        pw_data.push((i % pw) as f32);
    }
    ggml::backend_set_f32(q.pos_h, ph_data);
    ggml::backend_set_f32(q.pos_w, pw_data);
    let n4 = n_mmproj_embd(c) / 4;
    var omega: f32[>..] = [];
    let base: f32 = 10000.0;
    for i in n4 { omega.push(1.0 / pow(base, i as f32 / n4 as f32)); }
    ggml::backend_set_f32(q.omega, omega);
}

// llava-uhd's ensure_divide: length rounded (std::round, or half to even:
// MiniCPM-V 4.6's align_round, Python's round) to a multiple of patch, at least one.
fn ensure_divide(length: i64, patch: i64, half_even: bool = false) -> i64 {
    let v = length as f64 / patch as f64;
    var r = round(v) as i64;
    if half_even {
        let fl = floor(v);
        let diff = v - fl;
        let lo = fl as i64;
        r = if diff > 0.5 { lo + 1 } else if diff < 0.5 { lo } else if lo % 2 == 0 { lo } else { lo + 1 };
    }
    return max(r * patch, patch);
}

// get_best_resize: the image scaled to about scale_resolution squared (when
// larger, or always with allow_upscale), each edge to a multiple of patch,
// the long edge cut to llava-uhd's bound of the pixels.
fn get_best_resize(w_in: i64, h_in: i64, scale_resolution: i64, patch: i64, allow_upscale: bool, half_even: bool = false) -> i64, i64 {
    var w = w_in;
    var h = h_in;
    if w * h > scale_resolution * scale_resolution || allow_upscale {
        let r: f32 = w as f32 / h as f32;
        h = (scale_resolution as f32 / sqrt(r)) as i64;
        w = (h as f32 * r) as i64;
    }
    let max_pixels = scale_resolution * scale_resolution / 3 * 4 + patch * patch;
    return limit_long_edge(ensure_divide(w, patch, half_even), ensure_divide(h, patch, half_even), patch, max_pixels);
}

// get_best_grid: of the grids of multiple - 1 to multiple + 1 slices (but
// one, at most max_slice_nums), the one whose ratio's log is closest to the image's.
fn get_best_grid(max_slice_nums: i64, multiple: i64, log_ratio: f32) -> i64, i64 {
    var best_w = 1;
    var best_h = 1;
    var min_error: f32 = 1.0 / 0.0;
    for n in [multiple - 1, multiple, multiple + 1] {
        guard n != 1 && n <= max_slice_nums else { continue; }
        for m in 1..n + 1 {
            guard n % m == 0 else { continue; }
            let error: f32 = abs(log_ratio as f64 - log(m as f64 / (n / m) as f64)) as f32;
            if error < min_error {
                best_w = m;
                best_h = n / m;
                min_error = error;
            }
        }
    }
    return best_w, best_h;
}

// llava-uhd's slicing without pinpoints (MiniCPM-V): a small image's
// overview a tile resized; a larger one's at get_best_resize's size, and the
// image refined to the best grid (get_refine_size), padded on black, and
// cut into its slices, row after row.
fn preprocess_uhd_dynamic(c: Clip&, img: ImageU8&, out: Preproc&) {
    let sz = c.image_size;
    // MiniCPM-V 4.6 (mtmd_image_preprocessor_minicpmv): aligned to 4 patches
    // (the ViT merger's slot), half to even, no padding, and an image of at
    // most a tile's area only its overview
    let v46 = c.proj == Projector.Minicpmv46;
    let patch = if v46 { c.patch_size * 4 } else { c.patch_size };
    var overview = ImageU8 { nx: 0, ny: 0, buf: [] };
    out.has_overview = true;
    if v46 && (img.nx * img.ny) as f32 / (sz * sz) as f32 <= 1.0 {
        let ow, oh = get_best_resize(img.nx, img.ny, sz, patch, true, true);
        resize_image(img, ow, oh, c.resize_algo, overview);
        to_f32(overview, true, c.image_mean[..], c.image_std[..], out.overview);
        return;
    }
    guard img.nx > sz || img.ny > sz else {
        resize_image(img, sz, sz, c.resize_algo, overview);
        to_f32(overview, true, c.image_mean[..], c.image_std[..], out.overview);
        return;
    }
    let ow, oh = get_best_resize(img.nx, img.ny, sz, patch, false, v46);
    resize_image(img, ow, oh, c.resize_algo, overview);
    to_f32(overview, true, c.image_mean[..], c.image_std[..], out.overview);
    let max_slices = if c.max_slice_nums > 0 { c.max_slice_nums } else { 9 };
    let log_ratio: f32 = log(img.nx as f32 / img.ny as f32 as f64) as f32;
    let ratio: f32 = (img.nx * img.ny) as f32 / (sz * sz) as f32;
    let multiple = min(ceil(ratio) as i64, max_slices);
    let gw, gh = get_best_grid(max_slices, multiple, log_ratio);
    // get_refine_size: each slice to get_best_resize's size, upscaled if need be
    let sw, sh = get_best_resize(ensure_divide(img.nx, gw, v46) / gw, ensure_divide(img.ny, gh, v46) / gh, sz, patch, true, v46);
    let rw = sw * gw;
    let rh = sh * gh;
    var refined = ImageU8 { nx: 0, ny: 0, buf: [] };
    if v46 { resize_image(img, rw, rh, c.resize_algo, refined); } else { resize_image_padded(img, rw, rh, c.resize_algo, refined); }
    let cell_w = rw / gw;
    let cell_h = rh / gh;
    var y = 0;
    var ic = 0;
    while y < rh && ic < gh {
        var x = 0;
        var jc = 0;
        while x < rw && jc < gw {
            var s = ImageU8 { nx: 0, ny: 0, buf: [] };
            crop_image(refined, x, y, cell_w, cell_h, s);
            add_slice(c, s, out);
            x += cell_w;
            jc++;
        }
        y += cell_h;
        ic++;
    }
    out.grid_x = gw;
    out.grid_y = gh;
}
