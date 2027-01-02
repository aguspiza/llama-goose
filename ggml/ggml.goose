// Goose bindings for ggml. ggml objects cross as one-pointer structs, so a
// tensor cannot be passed where a context is expected.
namespace ggml;

struct Ctx { p: i64 }
struct Tensor { p: i64 }
struct Graph { p: i64 }
struct Backend { p: i64 }
struct Buffer { p: i64 }
struct Gallocr { p: i64 }
struct Dev { p: i64 }       // ggml_backend_dev_t
struct Buft { p: i64 }      // ggml_backend_buffer_type_t
struct Sched { p: i64 }     // ggml_backend_sched_t

let NONE = Tensor { p: 0 };

// enum ggml_type
let TYPE_F32 = 0;
let TYPE_F16 = 1;
let TYPE_Q8_0 = 8;
let TYPE_I32 = 26;
let TYPE_I64 = 27;
let TYPE_NVFP4 = 40;

// enum ggml_prec
let PREC_F32 = 10;
let PREC_BF16 = 15;

let ROPE_TYPE_NONE = -1;      // llama_rope_type's, for models without rope
let ROPE_TYPE_NORMAL = 0;
let ROPE_TYPE_NEOX = 2;
let ROPE_TYPE_MROPE = 8;
let ROPE_TYPE_IMROPE = 40;
let ROPE_TYPE_VISION = 24;
let SCALE_MODE_BILINEAR = 1;     // ggml_scale_mode
let SCALE_MODE_BICUBIC = 2;
let SCALE_FLAG_ALIGN_CORNERS = 256;
let SCALE_FLAG_ANTIALIAS = 512;

let DEFAULT_GRAPH_SIZE = 2048;

extern fn free(ctx: Ctx) = "ggml_free";
extern fn time_us() -> i64 = "ggml_time_us";
extern fn tensor_overhead() -> i64 = "ggml_tensor_overhead";
extern fn graph_overhead() -> i64 = "ggml_graph_overhead";
extern fn graph_overhead_custom(size: i64, grads: bool) -> i64 = "ggml_graph_overhead_custom";

// tensors
extern fn new_tensor_1d(ctx: Ctx, typ: i32, ne0: i64) -> Tensor = "ggml_new_tensor_1d";
extern fn new_tensor_2d(ctx: Ctx, typ: i32, ne0: i64, ne1: i64) -> Tensor = "ggml_new_tensor_2d";
extern fn new_tensor_3d(ctx: Ctx, typ: i32, ne0: i64, ne1: i64, ne2: i64) -> Tensor = "ggml_new_tensor_3d";
extern fn dup_tensor(ctx: Ctx, a: Tensor) -> Tensor = "ggml_dup_tensor";
extern fn new_tensor_4d(ctx: Ctx, typ: i32, ne0: i64, ne1: i64, ne2: i64, ne3: i64) -> Tensor = "ggml_new_tensor_4d";
extern fn nbytes(t: Tensor) -> i64 = "ggml_nbytes";
extern fn nelements(t: Tensor) -> i64 = "ggml_nelements";
extern fn row_size(typ: i32, ne: i64) -> i64 = "ggml_row_size";
extern fn nrows(t: Tensor) -> i64 = "ggml_nrows";
extern fn n_dims(t: Tensor) -> i32 = "ggml_n_dims";
extern fn get_name(t: Tensor) -> u64 = "ggml_get_name";        // a C string
// a type's traits: its name (a C string), elements and bytes per block
let TYPE_COUNT: i32 = 144;
extern fn type_name(typ: i32) -> u64 = "ggml_type_name";
extern fn blck_size(typ: i32) -> i64 = "ggml_blck_size";
extern fn type_size(typ: i32) -> i64 = "ggml_type_size";
extern fn is_quantized(typ: i32) -> bool = "ggml_is_quantized";
extern fn needs_scale(typ: i32) -> bool = "ggml_needs_scale";
extern fn set_input(t: Tensor) = "ggml_set_input";
extern fn set_output(t: Tensor) = "ggml_set_output";

// operations
extern fn get_rows(ctx: Ctx, a: Tensor, rows: Tensor) -> Tensor = "ggml_get_rows";
extern fn fill_inplace(ctx: Ctx, a: Tensor, c: f32) -> Tensor = "ggml_fill_inplace";
extern fn fill(ctx: Ctx, a: Tensor, c: f32) -> Tensor = "ggml_fill";
extern fn set_rows(ctx: Ctx, dst: Tensor, src: Tensor, rows: Tensor) -> Tensor = "ggml_set_rows";
extern fn scale(ctx: Ctx, a: Tensor, s: f32) -> Tensor = "ggml_scale";
extern fn add(ctx: Ctx, a: Tensor, b: Tensor) -> Tensor = "ggml_add";
extern fn add_inplace(ctx: Ctx, a: Tensor, b: Tensor) -> Tensor = "ggml_add_inplace";
extern fn arange(ctx: Ctx, start: f32, stop: f32, step: f32) -> Tensor = "ggml_arange";
extern fn mul(ctx: Ctx, a: Tensor, b: Tensor) -> Tensor = "ggml_mul";
extern fn is_contiguous(t: Tensor) -> bool = "ggml_is_contiguous";
extern fn sub(ctx: Ctx, a: Tensor, b: Tensor) -> Tensor = "ggml_sub";
extern fn exp(ctx: Ctx, a: Tensor) -> Tensor = "ggml_exp";
extern fn abs(ctx: Ctx, a: Tensor) -> Tensor = "ggml_abs";
extern fn sgn(ctx: Ctx, a: Tensor) -> Tensor = "ggml_sgn";
extern fn log(ctx: Ctx, a: Tensor) -> Tensor = "ggml_log";
extern fn ceil(ctx: Ctx, a: Tensor) -> Tensor = "ggml_ceil";
extern fn pool_1d(ctx: Ctx, a: Tensor, op: i32, k0: i32, s0: i32, p0: i32) -> Tensor = "ggml_pool_1d";
extern fn conv_1d(ctx: Ctx, a: Tensor, b: Tensor, s0: i32, p0: i32, d0: i32) -> Tensor = "ggml_conv_1d";
extern fn conv_transpose_1d(ctx: Ctx, a: Tensor, b: Tensor, s0: i32, p0: i32, d0: i32) -> Tensor = "ggml_conv_transpose_1d";
extern fn pad_reflect_1d(ctx: Ctx, a: Tensor, p0: i32, p1: i32) -> Tensor = "ggml_pad_reflect_1d";
extern fn leaky_relu(ctx: Ctx, a: Tensor, negative_slope: f32, inplace: bool) -> Tensor = "ggml_leaky_relu";
// conv_1d with a padding of half the kernel
extern fn conv_1d_ph(ctx: Ctx, a: Tensor, b: Tensor, s: i32, d: i32) -> Tensor = "ggml_conv_1d_ph";
extern fn conv_1d_dw(ctx: Ctx, a: Tensor, b: Tensor, s0: i32, p0: i32, d0: i32) -> Tensor = "ggml_conv_1d_dw";
extern fn conv_2d_dw(ctx: Ctx, a: Tensor, b: Tensor, s0: i32, s1: i32, p0: i32, p1: i32, d0: i32, d1: i32) -> Tensor = "ggml_conv_2d_dw";
extern fn sqrt(ctx: Ctx, a: Tensor) -> Tensor = "ggml_sqrt";
extern fn mean(ctx: Ctx, a: Tensor) -> Tensor = "ggml_mean";
extern fn argmax(ctx: Ctx, a: Tensor) -> Tensor = "ggml_argmax";
extern fn scale_bias(ctx: Ctx, a: Tensor, s: f32, b: f32) -> Tensor = "ggml_scale_bias";
extern fn neg(ctx: Ctx, a: Tensor) -> Tensor = "ggml_neg";
extern fn argsort(ctx: Ctx, a: Tensor, order: i32) -> Tensor = "ggml_argsort";
let SORT_ORDER_ASC: i32 = 0;
let SORT_ORDER_DESC: i32 = 1;
extern fn repeat(ctx: Ctx, a: Tensor, b: Tensor) -> Tensor = "ggml_repeat";
extern fn repeat_4d(ctx: Ctx, a: Tensor, ne0: i64, ne1: i64, ne2: i64, ne3: i64) -> Tensor = "ggml_repeat_4d";
extern fn l2_norm(ctx: Ctx, a: Tensor, eps: f32) -> Tensor = "ggml_l2_norm";
extern fn mul_mat(ctx: Ctx, a: Tensor, b: Tensor) -> Tensor = "ggml_mul_mat";
extern fn mul_mat_ext(ctx: Ctx, a: Tensor, b: Tensor, scale_a: Tensor, scale_b: Tensor) -> Tensor = "ggml_mul_mat_ext";
extern fn rms_norm(ctx: Ctx, a: Tensor, eps: f32) -> Tensor = "ggml_rms_norm";
extern fn norm(ctx: Ctx, a: Tensor, eps: f32) -> Tensor = "ggml_norm";
extern fn tanh(ctx: Ctx, a: Tensor) -> Tensor = "ggml_tanh";
extern fn elu(ctx: Ctx, a: Tensor) -> Tensor = "ggml_elu";
extern fn sigmoid(ctx: Ctx, a: Tensor) -> Tensor = "ggml_sigmoid";
extern fn relu(ctx: Ctx, a: Tensor) -> Tensor = "ggml_relu";
extern fn hardswish(ctx: Ctx, a: Tensor) -> Tensor = "ggml_hardswish";
extern fn hardsigmoid(ctx: Ctx, a: Tensor) -> Tensor = "ggml_hardsigmoid";
extern fn sqr(ctx: Ctx, a: Tensor) -> Tensor = "ggml_sqr";
extern fn silu(ctx: Ctx, a: Tensor) -> Tensor = "ggml_silu";
extern fn softplus(ctx: Ctx, a: Tensor) -> Tensor = "ggml_softplus";
extern fn step(ctx: Ctx, a: Tensor) -> Tensor = "ggml_step";
extern fn dsv4_hc_pre(ctx: Ctx, x: Tensor, weights: Tensor) -> Tensor = "ggml_dsv4_hc_pre";
extern fn dsv4_hc_comb(ctx: Ctx, mixes: Tensor, scale: Tensor, base: Tensor, eps: f32, n_iter: i32) -> Tensor = "ggml_dsv4_hc_comb";
extern fn dsv4_hc_post(ctx: Ctx, x: Tensor, residual: Tensor, post: Tensor, comb: Tensor) -> Tensor = "ggml_dsv4_hc_post";
extern fn dsv4_hc_pre_gated(ctx: Ctx, x: Tensor, gate: Tensor, scale: f32) -> Tensor = "ggml_dsv4_hc_pre_gated";
extern fn gelu(ctx: Ctx, a: Tensor) -> Tensor = "ggml_gelu";
extern fn gelu_erf(ctx: Ctx, a: Tensor) -> Tensor = "ggml_gelu_erf";
extern fn sin(ctx: Ctx, a: Tensor) -> Tensor = "ggml_sin";
extern fn cos(ctx: Ctx, a: Tensor) -> Tensor = "ggml_cos";
extern fn geglu_split(ctx: Ctx, a: Tensor, b: Tensor) -> Tensor = "ggml_geglu_split";
extern fn geglu(ctx: Ctx, a: Tensor) -> Tensor = "ggml_geglu";
extern fn geglu_erf(ctx: Ctx, a: Tensor) -> Tensor = "ggml_geglu_erf";
extern fn gelu_quick(ctx: Ctx, a: Tensor) -> Tensor = "ggml_gelu_quick";
extern fn geglu_quick_split(ctx: Ctx, a: Tensor, b: Tensor) -> Tensor = "ggml_geglu_quick_split";
extern fn geglu_erf_split(ctx: Ctx, a: Tensor, b: Tensor) -> Tensor = "ggml_geglu_erf_split";
extern fn diag(ctx: Ctx, a: Tensor) -> Tensor = "ggml_diag";
extern fn xielu(ctx: Ctx, a: Tensor, alpha_n: f32, alpha_p: f32, beta: f32, eps: f32) -> Tensor = "ggml_xielu";
extern fn swiglu(ctx: Ctx, a: Tensor) -> Tensor = "ggml_swiglu";
extern fn swiglu_swapped(ctx: Ctx, a: Tensor) -> Tensor = "ggml_swiglu_swapped";
extern fn swiglu_split(ctx: Ctx, a: Tensor, b: Tensor) -> Tensor = "ggml_swiglu_split";
extern fn swiglu_clamp(ctx: Ctx, a: Tensor, b: Tensor, limit: f32) -> Tensor = "ggml_swiglu_clamp";
extern fn swiglu_oai(ctx: Ctx, a: Tensor, b: Tensor, alpha: f32, limit: f32) -> Tensor = "ggml_swiglu_oai";
// a + the row of b that ids picks for each [expert, token]
extern fn add_id(ctx: Ctx, a: Tensor, b: Tensor, ids: Tensor) -> Tensor = "ggml_add_id";
extern fn soft_max(ctx: Ctx, a: Tensor) -> Tensor = "ggml_soft_max";
extern fn soft_max_ext(ctx: Ctx, a: Tensor, mask: Tensor, scale: f32, max_bias: f32) -> Tensor = "ggml_soft_max_ext";
extern fn reshape_1d(ctx: Ctx, a: Tensor, ne0: i64) -> Tensor = "ggml_reshape_1d";
extern fn argsort_top_k(ctx: Ctx, a: Tensor, k: i32) -> Tensor = "ggml_argsort_top_k";
extern fn top_k(ctx: Ctx, a: Tensor, k: i32) -> Tensor = "ggml_top_k";
extern fn top_k_mask(ctx: Ctx, mask: Tensor, top_k: Tensor, score: Tensor, blocks: Tensor, extra: Tensor) -> Tensor = "ggml_top_k_mask";
extern fn lightning_indexer(ctx: Ctx, q: Tensor, k: Tensor, weights: Tensor, mask: Tensor) -> Tensor = "ggml_lightning_indexer";
extern fn sum_rows(ctx: Ctx, a: Tensor) -> Tensor = "ggml_sum_rows";
extern fn sum(ctx: Ctx, a: Tensor) -> Tensor = "ggml_sum";
extern fn cumsum(ctx: Ctx, a: Tensor) -> Tensor = "ggml_cumsum";
extern fn tri(ctx: Ctx, a: Tensor, typ: i32) -> Tensor = "ggml_tri";
let TRI_TYPE_LOWER_DIAG = 2;    // ggml_tri_type
// columns [K * oc, T_in] scattered back, summed, to [T_out, oc]
extern fn col2im_1d(ctx: Ctx, a: Tensor, s0: i32, oc: i32, p0: i32) -> Tensor = "ggml_col2im_1d";
extern fn clamp(ctx: Ctx, a: Tensor, min: f32, max: f32) -> Tensor = "ggml_clamp";
extern fn div(ctx: Ctx, a: Tensor, b: Tensor) -> Tensor = "ggml_div";
extern fn div_inplace(ctx: Ctx, a: Tensor, b: Tensor) -> Tensor = "ggml_div_inplace";
extern fn sqrt_inplace(ctx: Ctx, a: Tensor) -> Tensor = "ggml_sqrt_inplace";
extern fn sqr_inplace(ctx: Ctx, a: Tensor) -> Tensor = "ggml_sqr_inplace";
extern fn mul_mat_id(ctx: Ctx, as_: Tensor, b: Tensor, ids: Tensor) -> Tensor = "ggml_mul_mat_id";
extern fn mul_mat_id_ext(ctx: Ctx, as_: Tensor, b: Tensor, ids: Tensor, scale_as: Tensor, scale_b: Tensor) -> Tensor = "ggml_mul_mat_id_ext";
extern fn is_scalar(t: Tensor) -> bool = "ggml_is_scalar";
extern fn is_vector(t: Tensor) -> bool = "ggml_is_vector";
extern fn reglu_split(ctx: Ctx, a: Tensor, b: Tensor) -> Tensor = "ggml_reglu_split";
extern fn cont(ctx: Ctx, a: Tensor) -> Tensor = "ggml_cont";
extern fn dup(ctx: Ctx, a: Tensor) -> Tensor = "ggml_dup";
extern fn cast(ctx: Ctx, a: Tensor, typ: i32) -> Tensor = "ggml_cast";
extern fn reshape_2d(ctx: Ctx, a: Tensor, ne0: i64, ne1: i64) -> Tensor = "ggml_reshape_2d";
extern fn reshape_3d(ctx: Ctx, a: Tensor, ne0: i64, ne1: i64, ne2: i64) -> Tensor = "ggml_reshape_3d";
extern fn reshape_4d(ctx: Ctx, a: Tensor, ne0: i64, ne1: i64, ne2: i64, ne3: i64) -> Tensor = "ggml_reshape_4d";
extern fn cont_2d(ctx: Ctx, a: Tensor, ne0: i64, ne1: i64) -> Tensor = "ggml_cont_2d";
extern fn cont_3d(ctx: Ctx, a: Tensor, ne0: i64, ne1: i64, ne2: i64) -> Tensor = "ggml_cont_3d";
extern fn cont_4d(ctx: Ctx, a: Tensor, ne0: i64, ne1: i64, ne2: i64, ne3: i64) -> Tensor = "ggml_cont_4d";
extern fn view_2d(ctx: Ctx, a: Tensor, ne0: i64, ne1: i64, nb1: i64, offset: i64) -> Tensor = "ggml_view_2d";
extern fn view_4d(ctx: Ctx, a: Tensor, ne0: i64, ne1: i64, ne2: i64, ne3: i64,
                  nb1: i64, nb2: i64, nb3: i64, offset: i64) -> Tensor = "ggml_view_4d";
extern fn view_3d(ctx: Ctx, a: Tensor, ne0: i64, ne1: i64, ne2: i64, nb1: i64, nb2: i64, offset: i64) -> Tensor = "ggml_view_3d";
extern fn transpose(ctx: Ctx, a: Tensor) -> Tensor = "ggml_transpose";
// a: the kernel [k0, k1, channels in, channels out], b: the data [w, h, channels in, n]
extern fn conv_2d(ctx: Ctx, a: Tensor, b: Tensor, s0: i32, s1: i32, p0: i32, p1: i32, d0: i32, d1: i32) -> Tensor = "ggml_conv_2d";
let OP_POOL_MAX: i32 = 0;
let OP_POOL_AVG: i32 = 1;
extern fn pool_2d(ctx: Ctx, a: Tensor, op: i32, k0: i32, k1: i32, s0: i32, s1: i32, p0: f32, p1: f32) -> Tensor = "ggml_pool_2d";
extern fn zero_pad(ctx: Ctx, a: Tensor, p0: i32, p1: i32, p2: i32, p3: i32) -> Tensor = "ggml_pad";
extern fn pad_ext(ctx: Ctx, a: Tensor, p0: i32, p1: i32, p2: i32, p3: i32) -> Tensor = "ggml_pad";
// zeros before (lp) and after (rp) each dimension
extern fn pad_lr(ctx: Ctx, a: Tensor, lp0: i32, rp0: i32, lp1: i32, rp1: i32, lp2: i32, rp2: i32, lp3: i32, rp3: i32) -> Tensor = "ggml_pad_ext";
extern fn interpolate(ctx: Ctx, a: Tensor, ne0: i64, ne1: i64, ne2: i64, ne3: i64, mode: u32) -> Tensor = "ggml_interpolate";
extern fn concat(ctx: Ctx, a: Tensor, b: Tensor, dim: i32) -> Tensor = "ggml_concat";
extern fn conv_2d_dw_direct(ctx: Ctx, a: Tensor, b: Tensor, s0: i32, s1: i32, p0: i32, p1: i32, d0: i32, d1: i32) -> Tensor = "ggml_conv_2d_dw_direct";
extern fn conv_2d_direct(ctx: Ctx, a: Tensor, b: Tensor, s0: i32, s1: i32, p0: i32, p1: i32, d0: i32, d1: i32) -> Tensor = "ggml_conv_2d_direct";
extern fn roll(ctx: Ctx, a: Tensor, shift0: i32, shift1: i32, shift2: i32, shift3: i32) -> Tensor = "ggml_roll";
extern fn cpy(ctx: Ctx, a: Tensor, b: Tensor) -> Tensor = "ggml_cpy";
extern fn ssm_conv(ctx: Ctx, sx: Tensor, c: Tensor) -> Tensor = "ggml_ssm_conv";
extern fn im2col(ctx: Ctx, a: Tensor, b: Tensor, s0: i32, s1: i32, p0: i32, p1: i32, d0: i32, d1: i32,
                 is_2d: bool, dst_type: i32) -> Tensor = "ggml_im2col";
// the output: y [d_inner, n_seq_tokens, n_seqs], then K states
extern fn ssm_scan(ctx: Ctx, s: Tensor, x: Tensor, dt: Tensor, a: Tensor, b: Tensor, c: Tensor,
                   ids: Tensor, n_states: i64) -> Tensor = "ggml_ssm_scan";
extern fn view_1d(ctx: Ctx, a: Tensor, ne0: i64, offset: i64) -> Tensor = "ggml_view_1d";
extern fn element_size(t: Tensor) -> i64 = "ggml_element_size";
extern fn permute(ctx: Ctx, a: Tensor, ax0: i32, ax1: i32, ax2: i32, ax3: i32) -> Tensor = "ggml_permute";
extern fn rope_ext_back(ctx: Ctx, a: Tensor, pos: Tensor, freqs: Tensor, n_dims: i32, mode: i32,
                        n_ctx_orig: i32, freq_base: f32, freq_scale: f32, ext_factor: f32,
                        attn_factor: f32, beta_fast: f32, beta_slow: f32) -> Tensor = "ggml_rope_ext_back";
extern fn rope_ext(ctx: Ctx, a: Tensor, pos: Tensor, freqs: Tensor, n_dims: i32, mode: i32,
                   n_ctx_orig: i32, freq_base: f32, freq_scale: f32, ext_factor: f32,
                   attn_factor: f32, beta_fast: f32, beta_slow: f32) -> Tensor = "ggml_rope_ext";
extern fn rope_ext_inplace(ctx: Ctx, a: Tensor, pos: Tensor, freqs: Tensor, n_dims: i32, mode: i32,
                           n_ctx_orig: i32, freq_base: f32, freq_scale: f32, ext_factor: f32,
                           attn_factor: f32, beta_fast: f32, beta_slow: f32) -> Tensor = "ggml_rope_ext_inplace";
// rope only dimensions n_offs.. of a rope node
extern fn rope_set_offset(a: Tensor, n_offs: i32) -> Tensor = "ggml_rope_set_offset";
extern fn flash_attn_ext(ctx: Ctx, q: Tensor, k: Tensor, v: Tensor, mask: Tensor,
                         scale: f32, max_bias: f32, logit_softcap: f32) -> Tensor = "ggml_flash_attn_ext";
// a learned sink per head, in the softmax's denominator
extern fn flash_attn_ext_add_sinks(a: Tensor, sinks: Tensor) = "ggml_flash_attn_ext_add_sinks";
extern fn flash_attn_ext_set_n_kv_max(a: Tensor, n_kv_max: i32) = "ggml_flash_attn_ext_set_n_kv_max";
extern fn flash_attn_ext_set_bias(a: Tensor, bias: Tensor, bias_idxs: Tensor) = "ggml_flash_attn_ext_set_bias";
extern fn soft_max_add_sinks(a: Tensor, sinks: Tensor) = "ggml_soft_max_add_sinks";
// flash_attn_ext where each slice of q attends to its own list of k and v rows (kv_rows: [n_kv, n_slices], -1 for padding)
extern fn flash_attn_ext_rows(ctx: Ctx, q: Tensor, k: Tensor, v: Tensor, mask: Tensor, kv_rows: Tensor,
                              scale: f32, max_bias: f32, logit_softcap: f32) -> Tensor = "ggml_flash_attn_ext_rows";
// the output: the heads' values [S_v, H_v, n_tokens, n_seqs], then K states
extern fn gated_delta_net(ctx: Ctx, q: Tensor, k: Tensor, v: Tensor, g: Tensor, beta: Tensor,
                          state: Tensor, n_states: i64) -> Tensor = "ggml_gated_delta_net";
// RWKV's attentions: the output, then the new state
extern fn rwkv_wkv6(ctx: Ctx, k: Tensor, v: Tensor, r: Tensor, tf: Tensor, td: Tensor, state: Tensor) -> Tensor = "ggml_rwkv_wkv6";
extern fn rwkv_wkv7(ctx: Ctx, r: Tensor, w: Tensor, k: Tensor, v: Tensor, a: Tensor, b: Tensor, state: Tensor) -> Tensor = "ggml_rwkv_wkv7";
extern fn gated_linear_attn(ctx: Ctx, k: Tensor, v: Tensor, q: Tensor, g: Tensor, state: Tensor,
                            scale: f32) -> Tensor = "ggml_gated_linear_attn";
extern fn prec_set_acc(a: Tensor, prec: i32) -> bool = "ggml_prec_set_acc";
extern fn prec_set_src(a: Tensor, prec: i32, idx: i32) -> bool = "ggml_prec_set_src";
// the hint of a matrix multiplication (GGML_HINT_SRC0_IS_HADAMARD: a Walsh-Hadamard rotation as src0)
extern fn mul_mat_set_hint(a: Tensor, hint: i32) = "ggml_mul_mat_set_hint";
let HINT_SRC0_IS_HADAMARD: i32 = 1;

// graphs
extern fn new_graph_custom(ctx: Ctx, size: i64, grads: bool) -> Graph = "ggml_new_graph_custom";
extern fn new_graph(ctx: Ctx) -> Graph = "ggml_new_graph";
extern fn graph_node(g: Graph, i: i32) -> Tensor = "ggml_graph_node";
extern fn build_forward_expand(g: Graph, t: Tensor) = "ggml_build_forward_expand";
// adds t to the graph in its order, without marking it to compute
extern fn build_forward_order(g: Graph, t: Tensor) = "ggml_build_forward_order";
extern fn graph_n_nodes(g: Graph) -> i32 = "ggml_graph_n_nodes";

// a device of the registry: its type (ggml_backend_dev_type), its name and
// description (C strings, ffi::cstr) and its memory, free and total
let DEV_TYPE_CPU: i32 = 0;
let DEV_TYPE_GPU: i32 = 1;
let DEV_TYPE_IGPU: i32 = 2;
extern fn dev_type(d: Dev) -> i32 = "ggml_backend_dev_type";
extern fn dev_name(d: Dev) -> u64 = "ggml_backend_dev_name";
extern fn dev_description(d: Dev) -> u64 = "ggml_backend_dev_description";
extern fn dev_memory(d: Dev, free: i64&, total: i64&) = "ggml_backend_dev_memory";
extern fn dev_init(d: Dev, params: u64) -> Backend = "ggml_backend_dev_init";
extern fn backend_get_default_buffer_type(b: Backend) -> Buft = "ggml_backend_get_default_buffer_type";
extern fn dev_buffer_type(d: Dev) -> Buft = "ggml_backend_dev_buffer_type";
extern fn dev_host_buffer_type(d: Dev) -> Buft = "ggml_backend_dev_host_buffer_type";
extern fn buft_name(b: Buft) -> u64 = "ggml_backend_buft_name";     // a C string
extern fn buft_is_host(b: Buft) -> bool = "ggml_backend_buft_is_host";
extern fn buft_get_alignment(b: Buft) -> i64 = "ggml_backend_buft_get_alignment";
extern fn buft_get_alloc_size(b: Buft, t: Tensor) -> i64 = "ggml_backend_buft_get_alloc_size";
extern fn buft_alloc_buffer(b: Buft, size: i64) -> Buffer = "ggml_backend_buft_alloc_buffer";
extern fn dev_by_type(typ: i32) -> Dev = "ggml_backend_dev_by_type";
extern fn dev_supports_op(d: Dev, op: Tensor) -> bool = "ggml_backend_dev_supports_op";
// a buffer of host memory at ptr (ggml_backend_cpu_buffer_from_ptr), its usage, base and name
extern fn cpu_buffer_from_ptr(ptr: u64, size: i64) -> Buffer = "ggml_backend_cpu_buffer_from_ptr";
extern fn backend_buffer_set_usage(buf: Buffer, usage: i32) = "ggml_backend_buffer_set_usage";
extern fn backend_buffer_get_base(buf: Buffer) -> u64 = "ggml_backend_buffer_get_base";
extern fn backend_buffer_name(buf: Buffer) -> u64 = "ggml_backend_buffer_name";
// t placed at addr in buf; and size bytes of host memory at data copied into t
extern fn backend_tensor_alloc(buf: Buffer, t: Tensor, addr: u64) -> i32 = "ggml_backend_tensor_alloc";
extern fn backend_tensor_set_ptr(t: Tensor, data: u64, offset: i64, size: i64) = "ggml_backend_tensor_set";
extern fn backend_tensor_get_async(b: Backend, t: Tensor, data: u64, offset: i64, size: i64) = "ggml_backend_tensor_get_async";
// the tensors of a context, in order (p == 0 after the last)
extern fn get_first_tensor(ctx: Ctx) -> Tensor = "ggml_get_first_tensor";
extern fn get_next_tensor(ctx: Ctx, t: Tensor) -> Tensor = "ggml_get_next_tensor";
extern fn backend_alloc_ctx_tensors_from_buft(ctx: Ctx, buft: Buft) -> Buffer = "ggml_backend_alloc_ctx_tensors_from_buft";

// a scheduler of graphs over several backends (ggml_backend_sched_*)
extern fn sched_reset(s: Sched) = "ggml_backend_sched_reset";
extern fn sched_alloc_graph(s: Sched, g: Graph) -> bool = "ggml_backend_sched_alloc_graph";
extern fn sched_reserve(s: Sched, g: Graph) -> bool = "ggml_backend_sched_reserve";
extern fn sched_graph_compute(s: Sched, g: Graph) -> i32 = "ggml_backend_sched_graph_compute";
extern fn sched_graph_compute_async(s: Sched, g: Graph) -> i32 = "ggml_backend_sched_graph_compute_async";
extern fn sched_synchronize(s: Sched) = "ggml_backend_sched_synchronize";
extern fn sched_free(s: Sched) = "ggml_backend_sched_free";
extern fn sched_get_buffer_size(s: Sched, b: Backend) -> i64 = "ggml_backend_sched_get_buffer_size";
extern fn sched_set_tensor_backend(s: Sched, t: Tensor, b: Backend) = "ggml_backend_sched_set_tensor_backend";
extern fn sched_get_tensor_backend(s: Sched, t: Tensor) -> Backend = "ggml_backend_sched_get_tensor_backend";
extern fn sched_split_graph(s: Sched, g: Graph) = "ggml_backend_sched_split_graph";
extern fn backend_supports_op(b: Backend, t: Tensor) -> bool = "ggml_backend_supports_op";

extern fn backend_free(b: Backend) = "ggml_backend_free";
extern fn backend_alloc_ctx_tensors(ctx: Ctx, b: Backend) -> Buffer = "ggml_backend_alloc_ctx_tensors";
extern fn backend_buffer_clear(buf: Buffer, value: u8) = "ggml_backend_buffer_clear";
extern fn backend_buffer_free(buf: Buffer) = "ggml_backend_buffer_free";
extern fn backend_tensor_copy(src: Tensor, dst: Tensor) = "ggml_backend_tensor_copy";
extern fn backend_buffer_get_size(buf: Buffer) -> i64 = "ggml_backend_buffer_get_size";
extern fn backend_buffer_is_host(buf: Buffer) -> bool = "ggml_backend_buffer_is_host";
extern fn backend_buffer_get_type(buf: Buffer) -> Buft = "ggml_backend_buffer_get_type";
extern fn backend_graph_compute(b: Backend, g: Graph) -> i32 = "ggml_backend_graph_compute";
extern fn gallocr_free(g: Gallocr) = "ggml_gallocr_free";
extern fn gallocr_alloc_graph(g: Gallocr, graph: Graph) -> bool = "ggml_gallocr_alloc_graph";
extern fn gallocr_reserve(g: Gallocr, graph: Graph) -> bool = "ggml_gallocr_reserve";
extern fn gallocr_get_buffer_size(g: Gallocr, buffer_id: i32) -> i64 = "ggml_gallocr_get_buffer_size";


