// The numbers of llama-quantize: a tensor read from the input in slabs of
// rows, converted to f32, quantized over threads and written out, as
// llama_model_quantize_impl's main loop does with llama_tensor_dequantize_impl
// and llama_tensor_quantize_impl. In C because its threads share the
// buffers, which Goose's threads cannot.
// port-of: src/llama-quant.cpp (llama_tensor_dequantize_impl, llama_tensor_quantize_impl, the main loop's slabs)
#include "ggml.h"
#include "ggml-cpu.h"
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <pthread.h>
#include <unistd.h>
#endif

typedef struct { const float * data; int64_t len; } lg_q_f32s;

// threads and a lock, the least of them
#ifdef _WIN32
typedef HANDLE lg_q_thread;
typedef CRITICAL_SECTION lg_q_mutex;
static void lg_q_mutex_init(lg_q_mutex * m) { InitializeCriticalSection(m); }
static void lg_q_mutex_lock(lg_q_mutex * m) { EnterCriticalSection(m); }
static void lg_q_mutex_unlock(lg_q_mutex * m) { LeaveCriticalSection(m); }
static void lg_q_mutex_free(lg_q_mutex * m) { DeleteCriticalSection(m); }
typedef struct { void (*fn)(void *); void * arg; } lg_q_start;
static DWORD WINAPI lg_q_thread_main(LPVOID p) {
    lg_q_start * s = (lg_q_start *) p;
    s->fn(s->arg);
    return 0;
}
static lg_q_thread lg_q_spawn(lg_q_start * s) { return CreateThread(NULL, 0, lg_q_thread_main, s, 0, NULL); }
static void lg_q_join(lg_q_thread t) { WaitForSingleObject(t, INFINITE); CloseHandle(t); }
#else
typedef pthread_t lg_q_thread;
typedef pthread_mutex_t lg_q_mutex;
static void lg_q_mutex_init(lg_q_mutex * m) { pthread_mutex_init(m, NULL); }
static void lg_q_mutex_lock(lg_q_mutex * m) { pthread_mutex_lock(m); }
static void lg_q_mutex_unlock(lg_q_mutex * m) { pthread_mutex_unlock(m); }
static void lg_q_mutex_free(lg_q_mutex * m) { pthread_mutex_destroy(m); }
typedef struct { void (*fn)(void *); void * arg; } lg_q_start;
static void * lg_q_thread_main(void * p) {
    lg_q_start * s = (lg_q_start *) p;
    s->fn(s->arg);
    return NULL;
}
static lg_q_thread lg_q_spawn(lg_q_start * s) { pthread_t t; pthread_create(&t, NULL, lg_q_thread_main, s); return t; }
static void lg_q_join(lg_q_thread t) { pthread_join(t, NULL); }
#endif

// llama_tensor_dequantize_impl: n elements of type at in to f32 at out; the
// blocks split evenly over nthread threads, the last taking the spare ones
typedef struct { enum ggml_type type; const uint8_t * in; float * out; int64_t n; } lg_q_deq;

static void lg_q_deq_run(void * p) {
    const lg_q_deq * d = (const lg_q_deq *) p;
    if (d->type == GGML_TYPE_F16) { ggml_fp16_to_fp32_row((const ggml_fp16_t *) d->in, d->out, d->n); }
    else if (d->type == GGML_TYPE_BF16) { ggml_bf16_to_fp32_row((const ggml_bf16_t *) d->in, d->out, d->n); }
    else { ggml_get_type_traits(d->type)->to_float(d->in, d->out, d->n); }
}

static void lg_q_dequantize(enum ggml_type type, const void * data, float * out, int64_t n, int nthread) {
    if (nthread < 2) {
        lg_q_deq d = { type, (const uint8_t *) data, out, n };
        lg_q_deq_run(&d);
        return;
    }
    const size_t block_size = (type == GGML_TYPE_F16 || type == GGML_TYPE_BF16) ? 1 : (size_t) ggml_blck_size(type);
    const size_t block_size_bytes = ggml_type_size(type);
    const size_t nblocks = (size_t) n / block_size;
    const size_t blocks_per_thread = nblocks / (size_t) nthread;
    const size_t spare_blocks = nblocks - blocks_per_thread * (size_t) nthread;
    lg_q_deq * parts = (lg_q_deq *) malloc((size_t) nthread * sizeof *parts);
    lg_q_start * starts = (lg_q_start *) malloc((size_t) nthread * sizeof *starts);
    lg_q_thread * threads = (lg_q_thread *) malloc((size_t) nthread * sizeof *threads);
    size_t in_offs = 0, out_offs = 0;
    for (int t = 0; t < nthread; t++) {
        const size_t thr_blocks = blocks_per_thread + (t == nthread - 1 ? spare_blocks : 0);
        parts[t] = (lg_q_deq) { type, (const uint8_t *) data + in_offs, out + out_offs, (int64_t) (thr_blocks * block_size) };
        starts[t] = (lg_q_start) { lg_q_deq_run, &parts[t] };
        threads[t] = lg_q_spawn(&starts[t]);
        in_offs += thr_blocks * block_size_bytes;
        out_offs += thr_blocks * block_size;
    }
    for (int t = 0; t < nthread; t++) { lg_q_join(threads[t]); }
    free(parts);
    free(starts);
    free(threads);
}

// llama_tensor_quantize_impl: rows [first_row, first_row + nrows) of f32,
// counted across all the experts' matrices, quantized to type into out;
// chunks taken under a lock, never across an expert (each has its own
// imatrix slice). The bytes written, or -1 when a chunk fails validation.
typedef struct {
    lg_q_mutex mutex;
    int64_t counter;
    size_t new_size;
    bool valid;
    enum ggml_type type;
    const float * f32;
    uint8_t * out;
    int64_t chunk_size, first_row, nrows, nrows_per_expert, n_per_row;
    size_t row_size;
    const float * imatrix;
} lg_q_job;

static const float * lg_q_imatrix_for_row(const lg_q_job * j, int64_t row_global) {
    return j->imatrix ? j->imatrix + (row_global / j->nrows_per_expert) * j->n_per_row : NULL;
}

static void lg_q_quantize_run(void * p) {
    lg_q_job * j = (lg_q_job *) p;
    const int64_t nrows_per_chunk = j->chunk_size / j->n_per_row;
    size_t local_size = 0;
    while (true) {
        lg_q_mutex_lock(&j->mutex);
        if (j->counter >= j->nrows) {
            if (local_size > 0) { j->new_size += local_size; }
            lg_q_mutex_unlock(&j->mutex);
            break;
        }
        const int64_t row = j->counter;
        const int64_t row_global = j->first_row + row;
        int64_t this_nrow = j->nrows - row < nrows_per_chunk ? j->nrows - row : nrows_per_chunk;
        const int64_t to_expert_end = j->nrows_per_expert - row_global % j->nrows_per_expert;
        if (to_expert_end < this_nrow) { this_nrow = to_expert_end; }
        j->counter += this_nrow;
        lg_q_mutex_unlock(&j->mutex);

        void * this_data = j->out + row * j->row_size;
        const size_t this_size = ggml_quantize_chunk(j->type, j->f32 + row * j->n_per_row, this_data, 0, this_nrow,
                                                     j->n_per_row, lg_q_imatrix_for_row(j, row_global));
        local_size += this_size;
        if (!ggml_validate_row_data(j->type, this_data, this_size)) {
            lg_q_mutex_lock(&j->mutex);
            j->valid = false;
            lg_q_mutex_unlock(&j->mutex);
            break;
        }
    }
}

static int64_t lg_q_quantize(lg_q_job * j, int nthread) {
    if (nthread < 2) {
        size_t new_size = 0;
        for (int64_t row = 0; row < j->nrows;) {
            const int64_t row_global = j->first_row + row;
            int64_t this_nrow = j->nrows - row;
            const int64_t to_expert_end = j->nrows_per_expert - row_global % j->nrows_per_expert;
            if (to_expert_end < this_nrow) { this_nrow = to_expert_end; }
            void * this_data = j->out + row * j->row_size;
            const size_t this_size = ggml_quantize_chunk(j->type, j->f32 + row * j->n_per_row, this_data, 0, this_nrow,
                                                         j->n_per_row, lg_q_imatrix_for_row(j, row_global));
            if (!ggml_validate_row_data(j->type, this_data, this_size)) { return -1; }
            new_size += this_size;
            row += this_nrow;
        }
        return (int64_t) new_size;
    }
    lg_q_mutex_init(&j->mutex);
    lg_q_start * starts = (lg_q_start *) malloc((size_t) nthread * sizeof *starts);
    lg_q_thread * threads = (lg_q_thread *) malloc((size_t) nthread * sizeof *threads);
    for (int t = 0; t < nthread - 1; t++) {
        starts[t] = (lg_q_start) { lg_q_quantize_run, j };
        threads[t] = lg_q_spawn(&starts[t]);
    }
    lg_q_quantize_run(j);
    for (int t = 0; t < nthread - 1; t++) { lg_q_join(threads[t]); }
    free(starts);
    free(threads);
    lg_q_mutex_free(&j->mutex);
    return j->valid ? (int64_t) j->new_size : -1;
}

// A tensor of src_type and shape ne, at offset in the file fin, quantized
// to type and written to fout, in slabs that keep the buffers below
// max_buf_size; imatrix (len 0 for none) has a row of ne[0] values for each
// expert. The bytes written, -1 when a slab fails validation, -2 when the
// input cannot be read, -3 when the output cannot be written.
int64_t lg_quantize_tensor(uint64_t fin, int64_t offset, int32_t src_type, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
                           int32_t type, uint64_t fout, lg_q_f32s imatrix, int32_t nthread, int64_t max_buf_size) {
    FILE * in = (FILE *) (uintptr_t) fin;
    FILE * out = (FILE *) (uintptr_t) fout;
    const enum ggml_type src = (enum ggml_type) src_type;
    const enum ggml_type dst = (enum ggml_type) type;
    const int64_t n_per_row = ne0;
    const int64_t nrows_per_expert = ne1;
    const int64_t nrows_total = ne1 * ne2 * ne3;
    const size_t row_size_src = ggml_row_size(src, n_per_row);
    const size_t row_size_dst = ggml_row_size(dst, n_per_row);
    const size_t bytes_per_row = row_size_src + row_size_dst + (src == GGML_TYPE_F32 ? 0 : (size_t) n_per_row * sizeof(float));
    int64_t nrows_slab = (int64_t) ((size_t) max_buf_size / bytes_per_row);
    if (nrows_slab > nrows_total) { nrows_slab = nrows_total; }
    if (nrows_slab < 1) { nrows_slab = 1; }
    const int64_t min_chunk_size = 32 * 512;
    const int64_t chunk_size = n_per_row >= min_chunk_size ? n_per_row : n_per_row * ((min_chunk_size + n_per_row - 1) / n_per_row);

    uint8_t * read_buf = (uint8_t *) malloc((size_t) nrows_slab * row_size_src);
    float * f32_buf = src == GGML_TYPE_F32 ? NULL : (float *) malloc((size_t) (nrows_slab * n_per_row) * sizeof(float));
    uint8_t * work = (uint8_t *) malloc((size_t) nrows_slab * row_size_dst);
    int64_t new_size = 0;
    for (int64_t ir = 0; ir < nrows_total && new_size >= 0; ir += nrows_slab) {
        const int64_t nrows_cur = nrows_slab < nrows_total - ir ? nrows_slab : nrows_total - ir;
        const int64_t nelements_cur = nrows_cur * n_per_row;
        const size_t n_read = (size_t) nrows_cur * row_size_src;
#ifdef _WIN32
        const bool sought = _fseeki64(in, offset + ir * (int64_t) row_size_src, SEEK_SET) == 0;
#else
        const bool sought = fseeko(in, (off_t) (offset + ir * (int64_t) row_size_src), SEEK_SET) == 0;
#endif
        if (!sought || fread(read_buf, 1, n_read, in) != n_read) { new_size = -2; break; }
        const float * f32 = (const float *) read_buf;
        if (src != GGML_TYPE_F32) {
            lg_q_dequantize(src, read_buf, f32_buf, nelements_cur, nthread);
            f32 = f32_buf;
        }
        const int64_t nchunk = (nelements_cur + chunk_size - 1) / chunk_size;
        int nthread_use = 1;
        if (nthread > 1) { nthread_use = (int) (nchunk < nthread ? nchunk : nthread); if (nthread_use < 1) { nthread_use = 1; } }
        lg_q_job j = { .counter = 0, .new_size = 0, .valid = true, .type = dst, .f32 = f32, .out = work,
                       .chunk_size = chunk_size, .first_row = ir, .nrows = nrows_cur, .nrows_per_expert = nrows_per_expert,
                       .n_per_row = n_per_row, .row_size = row_size_dst, .imatrix = imatrix.len > 0 ? imatrix.data : NULL };
        const int64_t size_cur = lg_q_quantize(&j, nthread_use);
        if (size_cur < 0) { new_size = -1; break; }
        if (fwrite(work, 1, (size_t) size_cur, out) != (size_t) size_cur) { new_size = -3; break; }
        new_size += size_cur;
    }
    free(read_buf);
    free(f32_buf);
    free(work);
    return new_size;
}

// std::thread::hardware_concurrency: the logical processors
int64_t lg_hardware_concurrency(void) {
#ifdef _WIN32
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    return (int64_t) si.dwNumberOfProcessors;
#else
    return (int64_t) sysconf(_SC_NPROCESSORS_ONLN);
#endif
}

// snprintf(out, "%*.*f", width, prec, v): the length
typedef struct { char * data; int64_t len; } lg_q_buf;
int64_t lg_q_fmt_f(lg_q_buf out, int64_t width, int64_t prec, double v) {
    return snprintf(out.data, (size_t) out.len, "%*.*f", (int) width, (int) prec, v);
}
