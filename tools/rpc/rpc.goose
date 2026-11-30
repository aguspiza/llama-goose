// The C calls of tools/rpc_server (rpc.c), and ggml's RPC backend they reach.
import ggml_rpc from "../../ggml/rpc";
namespace rpc;

// ggml_backend_load_all
extern fn load_all() = "rpc_load_all";
// ggml_backend_dev_by_name, 0 for none
extern fn dev_by_name(name: const u8[:]) -> i64 = "rpc_dev_by_name";
// the backend reg's ggml_backend_rpc_start_server (false if it has none), with no cache for an
// empty cache_dir: it serves until the program ends
extern fn start_server(reg: i64, endpoint: const u8[:], cache_dir: const u8[:], n_threads: i64, devs: const i64[:]) -> bool = "rpc_start_server";
// std::filesystem's preferred separator
extern fn dir_sep() -> i64 = "rpc_dir_sep";
