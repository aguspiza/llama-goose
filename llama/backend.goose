import ggml from "../ggml";
import ggml.gguf;
import .weights;
namespace llama;

// The bindings of the package's C (shim.c and load.c, see llama.build): the
// weights placed and read as llama.cpp's loader does, the CPU's threads,
// what --fit measures, and the scheduler and what it asks the devices.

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
