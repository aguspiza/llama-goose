// ggml's CPU backend (see ggml_cpu.build) and its registry of devices, in
// namespace ggml with the rest.
import ggml_shim from "../../llama/ggml_shim";
import ggml from "..";
import ggml.gguf;
namespace ggml;

extern fn graph_compute_with_ctx(ctx: Ctx, g: Graph, n_threads: i32) -> i32 = "ggml_graph_compute_with_ctx";
// backends and buffers
extern fn backend_cpu_init() -> Backend = "ggml_backend_cpu_init";
extern fn backend_cpu_set_n_threads(b: Backend, n: i32) = "ggml_backend_cpu_set_n_threads";

// ggml's registry of devices (ggml-backend-reg.cpp): how many, and the i-th
extern fn dev_count() -> i64 = "ggml_backend_dev_count";
extern fn dev_get(i: i64) -> Dev = "ggml_backend_dev_get";
// and of the backends that register them (a ggml_backend_reg_t as an i64):
// their names (C strings, ffi::cstr) and their devices
extern fn reg_count() -> i64 = "ggml_backend_reg_count";
extern fn reg_get(i: i64) -> i64 = "ggml_backend_reg_get";
extern fn reg_name(reg: i64) -> u64 = "ggml_backend_reg_name";
extern fn reg_dev_count(reg: i64) -> i64 = "ggml_backend_reg_dev_count";
