// The gguf bindings whose C is shim.c.
import ggml from "../../ggml";
import ggml.gguf;
namespace gguf;

// Opens a GGUF file's metadata; p == 0 if it cannot be read.
extern fn init_from_file(path: const u8[:]) -> Ctx = "lg_gguf_init_meta";
// The same, and also makes its tensors in a new ggml context, written to ctx
// (no_alloc: without their data).
extern fn init_with_tensors(path: const u8[:], no_alloc: bool, ctx: ggml::Ctx&) -> Ctx = "lg_gguf_init";
extern fn find_key(ctx: Ctx, key: const u8[:]) -> i64 = "lg_gguf_find_key";   // -1 if absent
// writing a GGUF file
extern fn init_empty() -> Ctx = "gguf_init_empty";
extern fn set_val_str(ctx: Ctx, key: const u8[:], val: const u8[:]) = "lg_gguf_set_val_str";
extern fn add_tensor(ctx: Ctx, t: ggml::Tensor) = "gguf_add_tensor";
extern fn write_to_file(ctx: Ctx, path: const u8[:], only_meta: bool) -> bool = "lg_gguf_write_to_file";
// the strings of strs, each ended by a NUL, as an array
extern fn set_arr_str(ctx: Ctx, key: const u8[:], strs: const u8[:]) = "lg_gguf_set_arr_str";
extern fn set_val_u16(ctx: Ctx, key: const u8[:], val: u16) = "lg_gguf_set_val_u16";
extern fn set_val_i32(ctx: Ctx, key: const u8[:], val: i32) = "lg_gguf_set_val_i32";
extern fn set_val_u32(ctx: Ctx, key: const u8[:], val: u32) = "lg_gguf_set_val_u32";
extern fn set_val_f32(ctx: Ctx, key: const u8[:], val: f32) = "lg_gguf_set_val_f32";
extern fn set_val_bool(ctx: Ctx, key: const u8[:], val: bool) = "lg_gguf_set_val_bool";
extern fn remove_key(ctx: Ctx, key: const u8[:]) = "lg_gguf_remove_key";
// the type a tensor added to ctx is written with (its size follows)
extern fn set_tensor_type(ctx: Ctx, name: const u8[:], typ: i32) = "lg_gguf_set_tensor_type";
// every key and value of src set in ctx too
extern fn set_kv(ctx: Ctx, src: Ctx) = "gguf_set_kv";
extern fn get_meta_size(ctx: Ctx) -> i64 = "gguf_get_meta_size";
// the metadata as written to a file, into dst (get_meta_size bytes)
extern fn get_meta_data(ctx: Ctx, dst: u8[:]) = "lg_gguf_get_meta_data";
extern fn get_key(ctx: Ctx, id: i64, out: u8[>..]&) = "lg_gguf_get_key";
extern fn get_val_str(ctx: Ctx, id: i64, out: u8[>..]&) = "lg_gguf_get_val_str";
extern fn get_arr_str(ctx: Ctx, id: i64, i: i64, out: u8[>..]&) = "lg_gguf_get_arr_str";
// The first dst.len elements of an array value.
extern fn get_arr_i32(ctx: Ctx, id: i64, dst: i32[:]) = "lg_gguf_get_arr_i32";
extern fn get_arr_f32(ctx: Ctx, id: i64, dst: f32[:]) = "lg_gguf_get_arr_f32";
extern fn get_arr_u8(ctx: Ctx, id: i64, dst: u8[:]) = "lg_gguf_get_arr_u8";
extern fn get_arr_u64(ctx: Ctx, id: i64, dst: u64[:]) = "lg_gguf_get_arr_u64";
extern fn find_tensor(ctx: Ctx, name: const u8[:]) -> i64 = "lg_gguf_find_tensor";
extern fn get_tensor_name(ctx: Ctx, id: i64, out: u8[>..]&) = "lg_gguf_get_tensor_name";
// Reads every tensor of ctx (made by init_with_tensors and allocated in a
// backend buffer) from the file; false if it cannot be read.
extern fn load_tensor_data(meta: Ctx, ctx: ggml::Ctx, path: const u8[:]) -> bool = "lg_load_tensor_data";
