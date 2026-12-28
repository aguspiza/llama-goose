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
// Its threads placed, prioritised and polling as cpu says (common_cpu_params).
extern fn use_threadpool(b: ggml::Backend, n_threads: i32, mask: const u8[:], strict: i32, prio: i32, poll: u32, paused: i32,
                         old: u64) -> u64 = "lg_use_threadpool";
extern fn batch_threadpool(n_threads: i32, mask: const u8[:], strict: i32, prio: i32, poll: u32, old: u64) -> u64 = "lg_batch_threadpool";
extern fn numa_init(strategy: i32) = "lg_numa_init";

// common_cpu_params but its n_threads: the CPUs the threads may run on (-C, -Cr: a flag
// per CPU, none set when not given, ggml's default affinity), strict placement, priority
// (ggml_sched_priority) and polling level
struct CpuParams { strict: bool = false, prio: i32 = 0, poll: u32 = 50, mask: u8[512] = [0; 512] }

// ggml_threadpool_params_match, given the threads of each
fn same_pool(a: CpuParams, n_a: i32, b: CpuParams, n_b: i32) -> bool {
    n_a == n_b && a.prio == b.prio && a.poll == b.poll && a.strict == b.strict && a.mask[..] == b.mask[..]
}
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
extern fn sched_new(gpu: ggml::Backend, cpu: ggml::Backend, gpu_buft: ggml::Buft, cpu_buft: ggml::Buft, graph_size: i64,
                    op_offload: bool = true) -> ggml::Sched = "lg_sched_new";
// a scheduler over the CPU's backend alone (for an eval callback)
extern fn sched_new_cpu(cpu: ggml::Backend, graph_size: i64) -> ggml::Sched = "lg_sched_new_cpu";
