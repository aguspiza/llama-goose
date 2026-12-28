// The C behind llama/backend.goose: the weights placed and read as
// llama.cpp's loader does, the CPU backend's threads, what --fit measures,
// and the scheduler and devices of llama_context. ggml's own C is unchanged.
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "gguf.h"
#include "load.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define lg_fseek _fseeki64
#else
#define lg_fseek fseeko
#endif

//
// weights in the buffer types llama.cpp picks
//

// Quiet: no log messages from ggml, errors only (what llama_log_set does
// with a callback that drops the rest). Else ggml's
// messages but its debug ones, as common_log shows them at its default
// verbosity (common_init's llama_log_set): a continued message at the
// level of the one it continues.
static enum ggml_log_level lg_log_last = GGML_LOG_LEVEL_INFO;

static void lg_log_info(enum ggml_log_level level, const char * text, void * user_data) {
    (void) user_data;
    if (level == GGML_LOG_LEVEL_CONT) {
        level = lg_log_last;
    }
    lg_log_last = level;
    // ggml's debug messages: those of GGML_SCHED_DEBUG, asked for by name
    static int sched_debug = -1;
    if (sched_debug < 0) {
        sched_debug = getenv("GGML_SCHED_DEBUG") != NULL;
    }
    if (level != GGML_LOG_LEVEL_DEBUG || sched_debug) {
        fputs(text, stderr);
    }
}

static void lg_log_errors(enum ggml_log_level level, const char * text, void * user_data) {
    (void) user_data;
    if (level >= GGML_LOG_LEVEL_ERROR) {
        fputs(text, stderr);
    }
}

void lg_set_quiet(int q) {
    ggml_log_set(q ? lg_log_errors : lg_log_info, NULL);
}

// stderr written as it comes, as common_log flushes each message: the C
// runtime buffers it when it is a pipe (a router's child), which held the
// log back until the program ended.
void lg_stderr_unbuffered(void) {
    setvbuf(stderr, NULL, _IONBF, 0);
}

typedef struct { struct ggml_tensor ** data; int64_t len; } lg_tensors;
typedef struct { ggml_backend_buffer_type_t * data; int64_t len; } lg_bufts;
typedef struct { void * data; int64_t len; } lg_bytes;

// The wrappers of weights.goose, which places and reads the weights as
// llama.cpp's loader does: one call each.

typedef ggml_backend_buffer_type_t * (*lg_get_extra_bufts_t)(ggml_backend_dev_t);

// The CPU's extra buffer types (CPU_REPACK), at most out.len of them; their count.
int64_t lg_cpu_extra_bufts(lg_bufts out) {
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    lg_get_extra_bufts_t get_extra = (lg_get_extra_bufts_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");
    int64_t n = 0;
    for (ggml_backend_buffer_type_t * e = get_extra ? get_extra(dev) : NULL; e && *e && n < out.len; e++) {
        out.data[n++] = *e;
    }
    return n;
}

void lg_tensor_set_buffer(struct ggml_tensor * t, ggml_backend_buffer_t buf) { t->buffer = buf; }

ggml_backend_buffer_t lg_buft_alloc_buffer_n(ggml_backend_buffer_type_t buft, lg_tensors ts) {
    return ggml_backend_buft_alloc_buffer_n(buft, ts.data, (int) ts.len);
}

static char * lg_path(lg_bytes p) {
    char * s = (char *) malloc((size_t) p.len + 1);
    memcpy(s, p.data, (size_t) p.len);
    s[p.len] = 0;
    return s;
}

void * lg_w_map_file(lg_bytes path, int64_t * size, bool prefetch, int64_t lazy_first, int64_t lazy_last) {
    char * p = lg_path(path);
    size_t n = 0;
    void * addr = lg_map_file(p, &n, prefetch, (size_t) lazy_first, (size_t) lazy_last);
    free(p);
    *size = (int64_t) n;
    return addr;
}

lg_mlock * lg_mlock_new(void * addr) {
    lg_mlock * m = (lg_mlock *) calloc(1, sizeof *m);
    m->addr = addr;
    return m;
}

void lg_mlock_free(lg_mlock * m) {
    lg_mlock_release(m);
    free(m);
}

lg_dio * lg_w_dio_open(lg_bytes path, int64_t * alignment) {
    char * p = lg_path(path);
    size_t a = 1;
    lg_dio * d = lg_dio_open(p, &a);
    free(p);
    *alignment = (int64_t) a;
    return d;
}

// t's data read with direct I/O: the aligned blocks around it, into an aligned copy.
bool lg_dio_read_tensor(lg_dio * d, struct ggml_tensor * t, int64_t offset, int64_t alignment) {
    const size_t align = (size_t) alignment;
    const size_t nt = ggml_nbytes(t);
    const size_t start = (size_t) offset & ~(align - 1);
    const size_t pad = (size_t) offset - start;
    const size_t len = (pad + nt + align - 1) & ~(align - 1);
    uint8_t * tmp = (uint8_t *) malloc(len + align);
    uint8_t * dst = (uint8_t *) GGML_PAD((uintptr_t) tmp, align);
    const bool ok = lg_dio_read(d, dst, start, len);
    if (ok) {
        ggml_backend_tensor_set(t, dst + pad, 0, nt);
    }
    free(tmp);
    return ok;
}

typedef struct { int64_t * data; int64_t len; } lg_i64s;

typedef struct { const void ** data; int64_t len; } lg_ptrs;
typedef struct { const size_t * data; int64_t len; } lg_sizes;

// llama_prefetch of addr.len ranges.
void lg_w_prefetch(lg_ptrs addr, lg_sizes size) { lg_prefetch(addr.data, size.data, (size_t) addr.len); }

void * lg_tensor_data(const struct ggml_tensor * t) { return t->data; }
ggml_backend_buffer_t lg_tensor_buffer(const struct ggml_tensor * t) { return t->buffer; }

// common_cpu_get_num_math's answer on MinGW and on systems it has no special
// case for: half the logical CPUs above 4.
#ifdef _WIN32
#include <windows.h>
#else
#include <unistd.h>
#endif
int lg_default_threads(void) {
#ifdef _WIN32
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    int n = (int) si.dwNumberOfProcessors;
#else
    int n = (int) sysconf(_SC_NPROCESSORS_ONLN);
#endif
    return n > 0 ? (n <= 4 ? n : n / 2) : 4;
}

// A pool of threads the backend keeps from one graph to the next, as
// llama.cpp's programs attach to their context: without one, ggml starts
// its threads and joins them at each graph, each token. A context made after
// another of the same backend replaces its pool, old, freed once the backend
// no longer has it: setting the new one pauses the old. Gives the new pool.
// Its threads as ggml_threadpool_params_from_cpu_params gives them: the CPUs
// of mask (GGML_MAX_N_THREADS flags, all zero for the default affinity), strict
// placement, priority and polling; paused, the batch's pool taking the work.
static struct ggml_threadpool * lg_new_threadpool(int n_threads, lg_bytes mask, int strict, int prio, uint32_t poll, int paused) {
    struct ggml_threadpool_params params = ggml_threadpool_params_default(n_threads);
    GGML_ASSERT(mask.len == GGML_MAX_N_THREADS);
    memcpy(params.cpumask, mask.data, GGML_MAX_N_THREADS);
    params.prio = (enum ggml_sched_priority) prio;
    params.poll = poll;
    params.strict_cpu = strict != 0;
    params.paused = paused != 0;
    return ggml_threadpool_new(&params);
}

struct ggml_threadpool * lg_use_threadpool(ggml_backend_t backend, int n_threads, lg_bytes mask, int strict, int prio, uint32_t poll,
                                           int paused, struct ggml_threadpool * old) {
    struct ggml_threadpool * pool = lg_new_threadpool(n_threads, mask, strict, prio, poll, paused);
    ggml_backend_cpu_set_threadpool(backend, pool);
    if (old) { ggml_threadpool_free(old); }
    return pool;
}

// The batch's own threadpool (common_init's threadpool_batch) when n_threads > 0, else none;
// the old one freed.
struct ggml_threadpool * lg_batch_threadpool(int n_threads, lg_bytes mask, int strict, int prio, uint32_t poll, struct ggml_threadpool * old) {
    struct ggml_threadpool * pool = n_threads > 0 ? lg_new_threadpool(n_threads, mask, strict, prio, poll, 0) : NULL;
    if (old) { ggml_threadpool_free(old); }
    return pool;
}

// llama_numa_init, for a strategy other than disabled
void lg_numa_init(int strategy) {
    ggml_numa_init((enum ggml_numa_strategy) strategy);
}

void lg_set_threadpool(ggml_backend_t backend, struct ggml_threadpool * pool) {
    ggml_backend_cpu_set_threadpool(backend, pool);
}

//
// the memory a model and a context would take, for --fit (common/fit)
//

// The host memory, as the CPU device reports it to llama.cpp's --fit: its total.
int64_t lg_host_memory_total(void) {
    size_t free = 0, total = 0;
    ggml_backend_dev_memory(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), &free, &total);
    return (int64_t) total;
}

// The bytes ctx's tensors would take in a buffer of type buft, and a
// buffer of no memory given to each of them, so that a graph that reads them
// can be measured (llama.cpp's no_alloc dummy buffers). Gives the buffer, to free.
ggml_backend_buffer_t lg_dummy_alloc(struct ggml_context * ctx, ggml_backend_buffer_type_t buft, int64_t * size) {
    *size = (int64_t) ggml_backend_alloc_ctx_tensors_from_buft_size(ctx, buft);
    ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft, 0);
    for (struct ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        t->buffer = buf;
    }
    return buf;
}

// The size of the buffer galloc would allocate for graph, allocating nothing.
int64_t lg_gallocr_measure(ggml_gallocr_t galloc, struct ggml_cgraph * graph) {
    size_t size = 0;
    ggml_gallocr_reserve_n_size(galloc, graph, NULL, NULL, &size);
    return (int64_t) size;
}

// The size of the buffer the scheduler would allocate on each of its
// backends for graph (sizes, in their order), allocating nothing.
void lg_sched_reserve_size(ggml_backend_sched_t sched, struct ggml_cgraph * graph, lg_i64s sizes) {
    size_t s[8] = {0};
    ggml_backend_sched_reserve_size(sched, graph, s);
    for (int64_t i = 0; i < sizes.len && i < 8; i++) {
        sizes.data[i] = (int64_t) s[i];
    }
}

// LLAMA_GOOSE_TRACE_NODES: the scheduler's eval callback prints each node's
// op, shape and sum, the sum taken as common_debug_cb_eval takes it (a float
// over the elements in order), to set against llama-eval-callback's log
// (scripts/compare-node-sums.py). Asking for every node makes the scheduler
// run them one at a time, as llama-eval-callback's does, with no fusion.
static bool lg_trace_node(struct ggml_tensor * t, bool ask, void * user_data) {
    (void) user_data;
    if (ask) return true;
    size_t n = ggml_nbytes(t);
    uint8_t * data = (uint8_t *) malloc(n ? n : 1);
    if (!data) return true;
    ggml_backend_tensor_get(t, data, 0, n);
    bool known = true;
    float sum = 0;
    for (int64_t i3 = 0; i3 < t->ne[3] && known; i3++)
    for (int64_t i2 = 0; i2 < t->ne[2] && known; i2++)
    for (int64_t i1 = 0; i1 < t->ne[1] && known; i1++)
    for (int64_t i0 = 0; i0 < t->ne[0]; i0++) {
        size_t i = i3*t->nb[3] + i2*t->nb[2] + i1*t->nb[1] + i0*t->nb[0];
        float v;
        switch (t->type) {
            case GGML_TYPE_F32:  v = *(const float *) &data[i]; break;
            case GGML_TYPE_F16:  v = ggml_fp16_to_fp32(*(const ggml_fp16_t *) &data[i]); break;
            case GGML_TYPE_BF16: v = ggml_bf16_to_fp32(*(const ggml_bf16_t *) &data[i]); break;
            case GGML_TYPE_I64:  v = (float) *(const int64_t *) &data[i]; break;
            case GGML_TYPE_I32:  v = (float) *(const int32_t *) &data[i]; break;
            case GGML_TYPE_I16:  v = (float) *(const int16_t *) &data[i]; break;
            case GGML_TYPE_I8:   v = (float) *(const int8_t *) &data[i]; break;
            default: known = false; v = 0; break;   // quantized: llama.cpp prints no sum either
        }
        if (!known) break;
        sum += v;
    }
    if (known) {
        fprintf(stderr, "TRACE %s %lld,%lld,%lld,%lld sum = %f\n", ggml_op_desc(t), (long long) t->ne[0],
                (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3], sum);
    }
    free(data);
    return true;
}

// A scheduler over a GPU's backend and the CPU's (ggml_backend_sched_new),
// with their buffer types for the compute buffers: the GPU's, and its host
// one for the CPU's part, as llama.cpp's context makes it; ops on host tensors
// are offloaded to the GPU unless op_offload is false (--no-op-offload), with
// no pipeline parallelism.
ggml_backend_sched_t lg_sched_new(ggml_backend_t gpu, ggml_backend_t cpu, ggml_backend_buffer_type_t gpu_buft,
                                  ggml_backend_buffer_type_t cpu_buft, int64_t graph_size, bool op_offload) {
    ggml_backend_t backends[2] = { gpu, cpu };
    ggml_backend_buffer_type_t bufts[2] = { gpu_buft, cpu_buft };
    ggml_backend_sched_t s = ggml_backend_sched_new(backends, bufts, 2, (size_t) graph_size, false, op_offload);
    const char * trace = getenv("LLAMA_GOOSE_TRACE_NODES");
    if (trace && *trace && strcmp(trace, "0") != 0) ggml_backend_sched_set_eval_callback(s, lg_trace_node, NULL);
    return s;
}

// A scheduler over the CPU's backend alone, as llama_context makes it
// without a GPU: for a program that sets an eval callback (llama-imatrix's),
// which the graph allocator the port uses there does not call.
ggml_backend_sched_t lg_sched_new_cpu(ggml_backend_t cpu, int64_t graph_size) {
    ggml_backend_t backends[1] = { cpu };
    ggml_backend_buffer_type_t bufts[1] = { ggml_backend_get_default_buffer_type(cpu) };
    ggml_backend_sched_t s = ggml_backend_sched_new(backends, bufts, 1, (size_t) graph_size, false, true);
    const char * trace = getenv("LLAMA_GOOSE_TRACE_NODES");
    if (trace && *trace && strcmp(trace, "0") != 0) ggml_backend_sched_set_eval_callback(s, lg_trace_node, NULL);
    return s;
}

// Whether the i-th device of the registry can load weights from a mapping.
bool lg_dev_mmap_support(int64_t i) {
    struct ggml_backend_dev_props props;
    ggml_backend_dev_get_props(ggml_backend_dev_get((size_t) i), &props);
    return props.caps.mmap_support;
}


// qwen4exp's qsa_top_k_rows (models/qwen4exp.cpp): the cells ggml_top_k_mask
// keeps, as one list per group of n_group rows for ggml_flash_attn_ext_rows
// (type I32: [n_res, ceil(ne1/n_group), ne2, ne3], dead picks and padding -1),
// or the mask of each row over its group's list (F16, F32), through ggml-cpu's
// internal op "ggml_internal_top_k_rows".
struct ggml_tensor * lg_qsa_top_k_rows(struct ggml_context * ctx, struct ggml_tensor * top_k, struct ggml_tensor * score,
                                       struct ggml_tensor * blocks, struct ggml_tensor * extra, int64_t n_kv, int64_t n_res,
                                       int64_t n_group, int64_t type) {
    const int64_t n_grp1 = (top_k->ne[1] + n_group - 1) / n_group;
    const int64_t ne1 = type == GGML_TYPE_I32 ? n_grp1 : n_grp1 * n_group;
    struct ggml_tensor * args[] = { top_k, score, blocks, extra };
    struct ggml_tensor * res = ggml_custom_4d(ctx, (enum ggml_type) type, n_res, ne1, top_k->ne[2], top_k->ne[3], args, 4,
                                              NULL, GGML_N_TASKS_MAX, (void *) "ggml_internal_top_k_rows");
    const int32_t params[2] = { (int32_t) n_kv, (int32_t) n_group };
    memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], params, sizeof(params));
    return res;
}
