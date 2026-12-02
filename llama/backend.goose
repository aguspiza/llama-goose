import ggml from "../ggml";
import ggml.gguf;
namespace llama;

// The bindings of the package's C (shim.c and load.c, see llama.build): the
// weights placed and read as llama.cpp's loader does, the CPU's threads,
// what --fit measures, and the scheduler and what it asks the devices.

// Places the tensors of ctx as llama.cpp does and reads them from path, the
// GGUF of meta: the ones in matmul (read by mul_mat) and matmul_id (experts
// read by mul_mat_id, n_ids per token) in the CPU's extra buffer types
// (CPU_REPACK) where they fit, when repack; the rest in plain CPU memory,
// with mode 1 or 3 (mmap, mmap+mlock) the file mapped in memory. mode is
// llama_load_mode's number (0 none, 2 mlock, 4 dio). warn_overrides: some
// tensors match a -ot override to the CPU (a warning with mmap). tied: the
// token embeddings when they are the output too (p == 0 if not); output
// gets the output, a copy of them where mul_mat takes another buffer type
// than their get_rows (llama.cpp's TENSOR_DUPLICATED). lazy: a tensor read
// from the mapping as it is used, whatever the mode (p == 0 for none).
// unused: tensors of ctx no one reads, neither placed nor read (with a
// warning). bufs gets the buffers allocated, ending with p == 0, and sizes
// the size of each; host_bytes the host buffer types' share, as --fit counts
// it. no_alloc: the tensors placed in buffers of no memory, nothing read
// (llama.cpp's no_alloc, to measure).
extern fn load_weights(meta: gguf::Ctx, ctx: ggml::Ctx, path: const u8[:], matmul: const ggml::Tensor[:], matmul_id: const ggml::Tensor[:],
                       n_ids: i64, mode: i32, repack: bool, warn_overrides: bool, tied: ggml::Tensor, lazy: ggml::Tensor,
                       unused: const ggml::Tensor[:], gpu_index: i64, gpu: const ggml::Tensor[:], output_gpu: bool,
                       no_alloc: bool, bufs: ggml::Buffer[:], sizes: i64[:], host_bytes: i64&, output: ggml::Tensor&) -> bool = "lg_load_weights";
// The weights load_weights placed: bufs, the buffers over the mapping, the
// memory locked and the mapping, given back.
extern fn free_weights(bufs: ggml::Buffer[:]) = "lg_free_weights";
// llama_prefetch_rows: the pages of these rows of t read ahead (a lazy tensor's).
extern fn prefetch_rows(t: ggml::Tensor, rows: const i32[:]) = "lg_prefetch_rows";
extern fn default_threads() -> i32 = "lg_default_threads";
// The backend's threads kept between graphs, not started at each one.
extern fn use_threadpool(b: ggml::Backend, n_threads: i32) = "lg_use_threadpool";
extern fn set_quiet(q: i32) = "lg_set_quiet";

// For --fit: the host memory's total; the bytes ctx's tensors would take,
// given a buffer of no memory (to free) so that graphs that read them can
// be measured; and the buffer a graph would need.
extern fn host_memory_total() -> i64 = "lg_host_memory_total";
extern fn dummy_alloc(ctx: ggml::Ctx, buft: ggml::Buft, size: i64&) -> ggml::Buffer = "lg_dummy_alloc";
extern fn gallocr_measure(g: ggml::Gallocr, graph: ggml::Graph) -> i64 = "lg_gallocr_measure";
// and the scheduler's, on each of its backends
extern fn sched_reserve_size(s: ggml::Sched, graph: ggml::Graph, sizes: i64[:]) = "lg_sched_reserve_size";

// whether the i-th device can load weights from a mapping (caps.mmap_support)
extern fn dev_mmap_support(i: i64) -> bool = "lg_dev_mmap_support";
// a scheduler over a GPU's backend and the CPU's, with their compute buffer types
extern fn sched_new(gpu: ggml::Backend, cpu: ggml::Backend, gpu_buft: ggml::Buft, cpu_buft: ggml::Buft, graph_size: i64) -> ggml::Sched = "lg_sched_new";
// a scheduler over the CPU's backend alone (for an eval callback)
extern fn sched_new_cpu(cpu: ggml::Backend, graph_size: i64) -> ggml::Sched = "lg_sched_new_cpu";
// whether a backend runs flash attention over a shared K/V's rows (ggml_flash_attn_ext_rows)
extern fn supports_fa_rows(b: ggml::Backend, hs_k: i64, hs_v: i64) -> bool = "lg_supports_fa_rows";
