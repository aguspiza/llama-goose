// ggml's RPC backend, built by ggml_rpc.build: its registry entry
// (ggml_backend_rpc_reg), which is not in the port's registry of backends.
namespace ggml_rpc;

extern fn reg() -> i64 = "ggml_backend_rpc_reg";
