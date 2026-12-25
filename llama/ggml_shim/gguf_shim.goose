// The gguf bindings whose C is shim.c.
import ggml from "../../ggml";
import ggml.gguf;
import .ggml_shim;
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
// A file opened to read tensors from (FILE *, 0 if it cannot be); t's data
// read from it at offset, into its memory when that is the host's, else
// through a copy.
extern fn file_open(path: const u8[:]) -> u64 = "lg_weights_open";
extern fn file_read_tensor(f: u64, t: ggml::Tensor, offset: i64) -> bool = "lg_weights_read_tensor";
extern fn file_close(f: u64) = "lg_weights_close";

// Reads every tensor of ctx (made by init_with_tensors and allocated in a
// backend buffer) that the file has, from the file's data offset plus the
// tensor's own; false if it cannot be read.
fn load_tensor_data(meta: Ctx, ctx: ggml::Ctx, path: const u8[:]) -> bool {
    return load_tensor_data_reporting(meta, ctx, path, no_progress);
}
fn no_progress(v: f32) {}

// As load_tensor_data, with Progress(0) first and Progress(the share read)
// after each tensor (clip_model_loader's progress_callback).
fn load_tensor_data_reporting<Progress: fn(f32)>(meta: Ctx, ctx: ggml::Ctx, path: const u8[:]) -> bool {
    Progress(0.0);
    let f = file_open(path);
    guard f != 0 else { return false; }
    let data_offset = get_data_offset(meta);
    var total: i64 = 0;
    var t = ggml::get_first_tensor(ctx);
    while t.p != 0 {
        total += ggml::nbytes(t);
        t = ggml::get_next_tensor(ctx, t);
    }
    var done: i64 = 0;
    var ok = true;
    var name: u8[>..] = [];
    t = ggml::get_first_tensor(ctx);
    while t.p != 0 && ok {
        name.clear();
        ggml::tensor_name(t, name);
        let id = find_tensor(meta, name);
        if id >= 0 { ok = file_read_tensor(f, t, data_offset + get_tensor_offset(meta, id)); }
        done += ggml::nbytes(t);
        if total > 0 { Progress((done as f32) / (total as f32)); }
        t = ggml::get_next_tensor(ctx, t);
    }
    file_close(f);
    return ok;
}
