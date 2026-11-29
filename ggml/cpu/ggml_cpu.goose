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
