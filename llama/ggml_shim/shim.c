// The few ggml calls Goose cannot make directly: structs passed by value,
// and fields read or written through a tensor pointer.
#include "ggml.h"
#include "ggml-cpu.h"
#include <string.h>
#include <stdlib.h>
#include <stdio.h>

typedef struct { void * data; int64_t len; } lg_bytes;
typedef struct { float * data; int64_t len; } lg_f32s;

// ggml_abort with a message made in Goose (llama.cpp's GGML_ABORT outside
// ggml): the message and a backtrace on stderr, then abort().
void lg_abort(lg_bytes file, int64_t line, lg_bytes msg) {
    char f[256];
    char m[1024];
    snprintf(f, sizeof f, "%.*s", (int) file.len, (const char *) file.data);
    snprintf(m, sizeof m, "%.*s", (int) msg.len, (const char *) msg.data);
    ggml_abort(f, (int) line, "%s", m);
}

struct ggml_context * lg_init(int64_t mem_size, bool no_alloc) {
    struct ggml_init_params p = { (size_t) mem_size, NULL, no_alloc };
    return ggml_init(p);
}

// A context for a graph's nodes in memory kept from one graph to the next
// (llama.cpp's buf_compute_meta): one such context at a time in each thread,
// as each Goose worker has its own globals (the draft model's, ADR 0020).
struct ggml_context * lg_init_graph(int64_t mem_size) {
    static _Thread_local void * mem;
    static _Thread_local int64_t size;
    if (mem_size > size) { free(mem); mem = malloc((size_t) mem_size); size = mem_size; }
    struct ggml_init_params p = { (size_t) mem_size, mem, true };
    return ggml_init(p);
}

// Copies between a Goose array and a tensor's own data (CPU memory only).
void lg_tensor_write(struct ggml_tensor * t, lg_bytes src) {
    memcpy(t->data, src.data, (size_t) src.len);
}

void lg_tensor_read(const struct ggml_tensor * t, lg_bytes dst) {
    memcpy(dst.data, t->data, (size_t) dst.len);
}

void lg_tensor_write_f32(struct ggml_tensor * t, lg_f32s src) {
    memcpy(t->data, src.data, (size_t) src.len * sizeof(float));
}

void lg_tensor_read_f32(const struct ggml_tensor * t, lg_f32s dst) {
    memcpy(dst.data, t->data, (size_t) dst.len * sizeof(float));
}

// dst.len floats of t's data from float at.
void lg_tensor_read_f32_at(const struct ggml_tensor * t, lg_f32s dst, int64_t at) {
    memcpy(dst.data, (const float *) t->data + at, (size_t) dst.len * sizeof(float));
}

int64_t lg_tensor_ne(const struct ggml_tensor * t, int32_t i) { return t->ne[i]; }
struct ggml_tensor * lg_tensor_view_src(const struct ggml_tensor * t) { return t->view_src; }
int32_t lg_tensor_type(const struct ggml_tensor * t) { return (int32_t) t->type; }
// Whether the graph allocator gave the tensor memory: false for an input no node reads.
bool lg_tensor_allocated(const struct ggml_tensor * t) { return t->buffer != NULL; }

//
// gguf: names cross as Goose slices (not NUL-terminated), strings come back
// appended to a Goose builder.
//
#include "gguf.h"
#include "goose.h"

// A NUL-terminated copy of a Goose string, valid until the next call of its thread.
static const char * lg_cstr(lg_bytes s) {
    static _Thread_local char * buf = NULL;
    static _Thread_local int64_t cap = 0;
    if (s.len + 1 > cap) {
        cap = s.len + 1;
        buf = (char *) realloc(buf, (size_t) cap);
    }
    memcpy(buf, s.data, (size_t) s.len);
    buf[s.len] = 0;
    return buf;
}

static void lg_append_cstr(gs_rref out, const char * s) {
    gs_bld_append(out, s, (int64_t) strlen(s));
}

struct gguf_context * lg_gguf_init(lg_bytes path, bool no_alloc, struct ggml_context ** ctx) {
    struct gguf_init_params p = { no_alloc, ctx };
    return gguf_init_from_file(lg_cstr(path), p);
}

struct gguf_context * lg_gguf_init_meta(lg_bytes path) {
    struct gguf_init_params p = { true, NULL };
    return gguf_init_from_file(lg_cstr(path), p);
}

// gguf_set_val_str with both strings NUL-terminated (two copies: lg_cstr has
// one buffer).
void lg_gguf_set_val_str(struct gguf_context * ctx, lg_bytes key, lg_bytes val) {
    char * k = (char *) malloc((size_t) key.len + 1);
    char * v = (char *) malloc((size_t) val.len + 1);
    memcpy(k, key.data, (size_t) key.len); k[key.len] = 0;
    memcpy(v, val.data, (size_t) val.len); v[val.len] = 0;
    gguf_set_val_str(ctx, k, v);
    free(k);
    free(v);
}

bool lg_gguf_write_to_file(const struct gguf_context * ctx, lg_bytes path, bool only_meta) {
    return gguf_write_to_file(ctx, lg_cstr(path), only_meta);
}

void lg_gguf_set_val_u16(struct gguf_context * ctx, lg_bytes key, uint16_t val) {
    gguf_set_val_u16(ctx, lg_cstr(key), val);
}

void lg_gguf_set_val_i32(struct gguf_context * ctx, lg_bytes key, int32_t val) {
    gguf_set_val_i32(ctx, lg_cstr(key), val);
}

void lg_gguf_set_val_u32(struct gguf_context * ctx, lg_bytes key, uint32_t val) {
    gguf_set_val_u32(ctx, lg_cstr(key), val);
}

void lg_gguf_set_val_f32(struct gguf_context * ctx, lg_bytes key, float val) {
    gguf_set_val_f32(ctx, lg_cstr(key), val);
}

void lg_gguf_set_val_bool(struct gguf_context * ctx, lg_bytes key, bool val) {
    gguf_set_val_bool(ctx, lg_cstr(key), val);
}

void lg_gguf_remove_key(struct gguf_context * ctx, lg_bytes key) {
    gguf_remove_key(ctx, lg_cstr(key));
}

void lg_gguf_set_tensor_type(struct gguf_context * ctx, lg_bytes name, int32_t type) {
    gguf_set_tensor_type(ctx, lg_cstr(name), (enum ggml_type) type);
}

// The metadata as gguf_write_to_file writes it, into dst (gguf_get_meta_size bytes).
void lg_gguf_get_meta_data(const struct gguf_context * ctx, lg_bytes dst) {
    gguf_get_meta_data(ctx, dst.data);
}

// The bytes of src copied into the data of t, a tensor of a context that
// holds its data (no_alloc false), from its first byte.
void lg_tensor_set_data(struct ggml_tensor * t, lg_bytes src) {
    memcpy(t->data, src.data, (size_t) src.len);
}

int64_t lg_gguf_find_key(const struct gguf_context * ctx, lg_bytes key) {
    return gguf_find_key(ctx, lg_cstr(key));
}

int64_t lg_gguf_find_tensor(const struct gguf_context * ctx, lg_bytes name) {
    return gguf_find_tensor(ctx, lg_cstr(name));
}

void lg_gguf_get_key(const struct gguf_context * ctx, int64_t id, gs_rref out) {
    lg_append_cstr(out, gguf_get_key(ctx, id));
}

void lg_gguf_get_val_str(const struct gguf_context * ctx, int64_t id, gs_rref out) {
    lg_append_cstr(out, gguf_get_val_str(ctx, id));
}

void lg_gguf_get_arr_str(const struct gguf_context * ctx, int64_t id, int64_t i, gs_rref out) {
    lg_append_cstr(out, gguf_get_arr_str(ctx, id, (size_t) i));
}

void lg_gguf_get_tensor_name(const struct gguf_context * ctx, int64_t id, gs_rref out) {
    lg_append_cstr(out, gguf_get_tensor_name(ctx, id));
}

// Copies the first dst.len elements of an array value.
typedef struct { int32_t * data; int64_t len; } lg_i32s;
void lg_gguf_get_arr_i32(const struct gguf_context * ctx, int64_t id, lg_i32s dst) {
    memcpy(dst.data, gguf_get_arr_data(ctx, id), (size_t) dst.len * sizeof(int32_t));
}
void lg_gguf_get_arr_f32(const struct gguf_context * ctx, int64_t id, lg_f32s dst) {
    memcpy(dst.data, gguf_get_arr_data(ctx, id), (size_t) dst.len * sizeof(float));
}
void lg_gguf_get_arr_u8(const struct gguf_context * ctx, int64_t id, lg_bytes dst) {
    memcpy(dst.data, gguf_get_arr_data(ctx, id), (size_t) dst.len);
}
typedef struct { uint64_t * data; int64_t len; } lg_u64s;
void lg_gguf_get_arr_u64(const struct gguf_context * ctx, int64_t id, lg_u64s dst) {
    memcpy(dst.data, gguf_get_arr_data(ctx, id), (size_t) dst.len * sizeof(uint64_t));
}

//
// backends, buffers, and tensor data
//
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include <stdio.h>

#ifdef _WIN32
#define lg_fseek _fseeki64
#else
#define lg_fseek fseeko
#endif

struct ggml_tensor * lg_get_tensor(struct ggml_context * ctx, lg_bytes name) {
    return ggml_get_tensor(ctx, lg_cstr(name));
}

void lg_tensor_name(const struct ggml_tensor * t, gs_rref out) { lg_append_cstr(out, t->name); }
void lg_set_name(struct ggml_tensor * t, lg_bytes name) { ggml_set_name(t, lg_cstr(name)); }
int64_t lg_tensor_nb(const struct ggml_tensor * t, int32_t i) { return (int64_t) t->nb[i]; }
// The type's to_float (ggml_get_type_traits): dst.len values from the blocks in src.
void lg_to_float(int32_t type, lg_bytes src, lg_f32s dst) {
    ggml_get_type_traits((enum ggml_type) type)->to_float(src.data, dst.data, dst.len);
}
struct ggml_tensor * lg_tensor_src(const struct ggml_tensor * t, int32_t i) { return t->src[i]; }
// 1 for a matrix product (GGML_OP_MUL_MAT), 2 for one of experts (MUL_MAT_ID), else 0.
int32_t lg_tensor_mul_mat(const struct ggml_tensor * t) {
    return t->op == GGML_OP_MUL_MAT ? 1 : t->op == GGML_OP_MUL_MAT_ID ? 2 : 0;
}

// gguf_set_arr_str of the strings in strs, each ended by a NUL.
void lg_gguf_set_arr_str(struct gguf_context * ctx, lg_bytes key, lg_bytes strs) {
    const char * s = (const char *) strs.data;
    size_t n = 0;
    for (int64_t i = 0; i < strs.len; i++) n += s[i] == 0;
    const char ** list = (const char **) malloc((n ? n : 1) * sizeof(char *));
    size_t k = 0;
    for (int64_t i = 0; i < strs.len; i++) {
        if (i == 0 || s[i - 1] == 0) list[k++] = s + i;
    }
    char * kz = (char *) malloc((size_t) key.len + 1);
    memcpy(kz, key.data, (size_t) key.len); kz[key.len] = 0;
    gguf_set_arr_str(ctx, kz, list, n);
    free(kz);
    free(list);
}

// A file opened to read tensors from, and a tensor's data read from it.
FILE * lg_weights_open(lg_bytes path) {
    return fopen(lg_cstr(path), "rb");
}

// t's data from the file at offset: into its memory when it is the host's,
// else through a copy.
bool lg_weights_read_tensor(FILE * f, struct ggml_tensor * t, int64_t offset) {
    const size_t nt = ggml_nbytes(t);
    if (lg_fseek(f, (long long) offset, SEEK_SET) != 0) {
        return false;
    }
    if (ggml_backend_buffer_is_host(t->buffer)) {
        return fread(t->data, 1, nt, f) == nt;
    }
    void * tmp = malloc(nt);
    const bool ok = fread(tmp, 1, nt, f) == nt;
    if (ok) {
        ggml_backend_tensor_set(t, tmp, 0, nt);
    }
    free(tmp);
    return ok;
}

void lg_weights_close(FILE * f) { fclose(f); }

// ggml_rope_multi with its four sections from a Goose array.
struct ggml_tensor * lg_rope_multi(struct ggml_context * ctx, struct ggml_tensor * a, struct ggml_tensor * pos,
                                   struct ggml_tensor * freqs, int n_dims, lg_i32s sections, int mode,
                                   int n_ctx_orig, float freq_base, float freq_scale, float ext_factor,
                                   float attn_factor, float beta_fast, float beta_slow) {
    int s[GGML_MROPE_SECTIONS] = {0};
    for (int64_t i = 0; i < sections.len && i < GGML_MROPE_SECTIONS; i++) { s[i] = sections.data[i]; }
    return ggml_rope_multi(ctx, a, pos, freqs, n_dims, s, mode, n_ctx_orig, freq_base, freq_scale,
                           ext_factor, attn_factor, beta_fast, beta_slow);
}

void lg_backend_tensor_set_i32(struct ggml_tensor * t, lg_i32s src) {
    ggml_backend_tensor_set(t, src.data, 0, (size_t) src.len * sizeof(int32_t));
}

typedef struct { int64_t * data; int64_t len; } lg_i64s;
void lg_backend_tensor_set_i64(struct ggml_tensor * t, lg_i64s src) {
    ggml_backend_tensor_set(t, src.data, 0, (size_t) src.len * sizeof(int64_t));
}

void lg_backend_tensor_set_f32(struct ggml_tensor * t, lg_f32s src) {
    ggml_backend_tensor_set(t, src.data, 0, (size_t) src.len * sizeof(float));
}

// f32 values into an f16 tensor.
void lg_backend_tensor_set_f16(struct ggml_tensor * t, lg_f32s src) {
    ggml_fp16_t * tmp = (ggml_fp16_t *) malloc((size_t) src.len * sizeof(ggml_fp16_t));
    ggml_fp32_to_fp16_row(src.data, tmp, src.len);
    ggml_backend_tensor_set(t, tmp, 0, (size_t) src.len * sizeof(ggml_fp16_t));
    free(tmp);
}

void lg_backend_tensor_get_f32(const struct ggml_tensor * t, lg_f32s dst, int64_t offset) {
    ggml_backend_tensor_get(t, dst.data, (size_t) offset * sizeof(float), (size_t) dst.len * sizeof(float));
}

void lg_backend_tensor_get_i32(const struct ggml_tensor * t, lg_i32s dst, int64_t offset) {
    ggml_backend_tensor_get(t, dst.data, (size_t) offset * sizeof(int32_t), (size_t) dst.len * sizeof(int32_t));
}

void lg_backend_tensor_get_bytes(const struct ggml_tensor * t, lg_bytes dst, int64_t offset) {
    ggml_backend_tensor_get(t, dst.data, (size_t) offset, (size_t) dst.len);
}

void lg_backend_tensor_set_bytes(struct ggml_tensor * t, lg_bytes src, int64_t offset) {
    ggml_backend_tensor_set(t, src.data, (size_t) offset, (size_t) src.len);
}

ggml_gallocr_t lg_gallocr_new(ggml_backend_t backend) {
    return ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
}

// ggml_build_forward_select over a slice of tensors.
typedef struct { struct ggml_tensor ** data; int64_t len; } lg_tensor_list;
struct ggml_tensor * lg_build_forward_select(struct ggml_cgraph * g, lg_tensor_list ts, int32_t idx) {
    return ggml_build_forward_select(g, ts.data, (int) ts.len, idx);
}
