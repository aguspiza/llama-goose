// The bindings whose C is shim.c (see ggml_shim.build), in namespace ggml
// with the rest; the gguf ones are in gguf_shim.goose.
import ggml from "../../ggml";
import .gguf_shim;
namespace ggml;

// contexts
extern fn abort_at(file: const u8[:], line: i64, msg: const u8[:]) = "lg_abort";
extern fn init(mem_size: i64, no_alloc: bool) -> Ctx = "lg_init";
// For a graph's nodes: in memory kept from one graph to the next, so one such context at a time in a thread.
extern fn init_graph(mem_size: i64) -> Ctx = "lg_init_graph";
extern fn get_tensor(ctx: Ctx, name: const u8[:]) -> Tensor = "lg_get_tensor";
extern fn tensor_name(t: Tensor, out: u8[>..]&) = "lg_tensor_name";
extern fn set_name(t: Tensor, name: const u8[:]) = "lg_set_name";
// bytes copied into the data of a tensor whose context holds it
extern fn tensor_set_data(t: Tensor, src: const u8[:]) = "lg_tensor_set_data";
extern fn ne(t: Tensor, i: i32) -> i64 = "lg_tensor_ne";
extern fn nb(t: Tensor, i: i32) -> i64 = "lg_tensor_nb";
extern fn src(t: Tensor, i: i32) -> Tensor = "lg_tensor_src";
extern fn view_src(t: Tensor) -> Tensor = "lg_tensor_view_src";
// the type's to_float: dst.len values from the blocks in src
extern fn to_float(typ: i32, src: const u8[:], dst: f32[:]) = "lg_to_float";
// 1 for a matrix product (MUL_MAT), 2 for one of experts (MUL_MAT_ID), else 0
extern fn mul_mat_kind(t: Tensor) -> i32 = "lg_tensor_mul_mat";
extern fn tensor_type(t: Tensor) -> i32 = "lg_tensor_type";
extern fn allocated(t: Tensor) -> bool = "lg_tensor_allocated";
extern fn gallocr_new(b: Backend) -> Gallocr = "lg_gallocr_new";
// ggml_build_forward_select: the branches all in the graph, only the idx-th computed
extern fn build_forward_select(g: Graph, ts: const Tensor[:], idx: i32) -> Tensor = "lg_build_forward_select";
// ggml_rope_multi; sections: four numbers
extern fn rope_multi(ctx: Ctx, a: Tensor, pos: Tensor, freqs: Tensor, n_dims: i32, sections: const i32[:],
                     mode: i32, n_ctx_orig: i32, freq_base: f32, freq_scale: f32, ext_factor: f32,
                     attn_factor: f32, beta_fast: f32, beta_slow: f32) -> Tensor = "lg_rope_multi";

// tensor data
extern fn write_f32(t: Tensor, src: const f32[:]) = "lg_tensor_write_f32";
extern fn read_f32(t: Tensor, dst: f32[:]) = "lg_tensor_read_f32";
extern fn read_f32_at(t: Tensor, dst: f32[:], at: i64) = "lg_tensor_read_f32_at";
extern fn backend_set_i32(t: Tensor, src: const i32[:]) = "lg_backend_tensor_set_i32";
extern fn backend_set_i64(t: Tensor, src: const i64[:]) = "lg_backend_tensor_set_i64";
extern fn backend_set_f32(t: Tensor, src: const f32[:]) = "lg_backend_tensor_set_f32";
extern fn backend_set_f16(t: Tensor, src: const f32[:]) = "lg_backend_tensor_set_f16";
// dst.len floats from element `offset` on.
extern fn backend_get_f32(t: Tensor, dst: f32[:], offset: i64) = "lg_backend_tensor_get_f32";
// dst.len (src.len) bytes from byte `offset` on.
extern fn backend_get_i32(t: Tensor, dst: i32[:], offset: i64) = "lg_backend_tensor_get_i32";
extern fn backend_get_bytes(t: Tensor, dst: u8[:], offset: i64) = "lg_backend_tensor_get_bytes";
extern fn backend_set_bytes(t: Tensor, src: const u8[:], offset: i64) = "lg_backend_tensor_set_bytes";
