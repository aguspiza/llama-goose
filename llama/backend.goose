import ggml from "../ggml";
import ggml.gguf;
import .weights;
namespace llama;

// The bindings of the package's C (shim.c and load.c, see llama.build): the
// weights placed and read as llama.cpp's loader does, the CPU's threads,
// what --fit measures, and the scheduler and what it asks the devices.

extern fn default_threads() -> i32 = "lg_default_threads";
// The backend's threads kept between graphs, not started at each one: a new
// pool, the backend's last one (old, 0 for none) freed.
extern fn use_threadpool(b: ggml::Backend, n_threads: i32, old: u64) -> u64 = "lg_use_threadpool";
extern fn batch_threadpool(n_threads: i32, old: u64) -> u64 = "lg_batch_threadpool";
extern fn set_threadpool(b: ggml::Backend, pool: u64) = "lg_set_threadpool";
extern fn set_quiet(q: i32) = "lg_set_quiet";
extern fn stderr_unbuffered() = "lg_stderr_unbuffered";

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
