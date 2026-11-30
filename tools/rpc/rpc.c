// The ggml calls tools/rpc_server makes with C strings and an array of
// devices, which Goose cannot pass as they are.
#include "ggml-backend.h"
#include "ggml-rpc.h"
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct { const char * data; int64_t len; } rpc_bytes;
typedef struct { const int64_t * data; int64_t len; } rpc_devs;

static char * rpc_cstr(rpc_bytes s) {
    char * c = (char *) malloc((size_t) s.len + 1);
    memcpy(c, s.data, (size_t) s.len);
    c[s.len] = 0;
    return c;
}

void rpc_load_all(void) { ggml_backend_load_all(); }

// std::filesystem's preferred separator
int64_t rpc_dir_sep(void) {
#ifdef _WIN32
    return '\\';
#else
    return '/';
#endif
}

int64_t rpc_dev_by_name(rpc_bytes name) {
    char * n = rpc_cstr(name);
    ggml_backend_dev_t dev = ggml_backend_dev_by_name(n);
    free(n);
    return (int64_t) (intptr_t) dev;
}

// The RPC backend's ggml_backend_rpc_start_server, as reg gives it
// (ggml_backend_reg_get_proc_address): false if it does not. With no cache
// for an empty cache_dir; it serves until the program ends.
bool rpc_start_server(int64_t reg, rpc_bytes endpoint, rpc_bytes cache_dir, int64_t n_threads, rpc_devs devs) {
    typedef void (*start_fn)(const char *, const char *, size_t, size_t, ggml_backend_dev_t *);
    start_fn start = (start_fn) ggml_backend_reg_get_proc_address((ggml_backend_reg_t) (intptr_t) reg, "ggml_backend_rpc_start_server");
    if (!start) return false;
    char * e = rpc_cstr(endpoint);
    char * c = cache_dir.len > 0 ? rpc_cstr(cache_dir) : NULL;
    ggml_backend_dev_t * d = (ggml_backend_dev_t *) malloc((size_t) (devs.len ? devs.len : 1) * sizeof(ggml_backend_dev_t));
    for (int64_t i = 0; i < devs.len; i++) d[i] = (ggml_backend_dev_t) (intptr_t) devs.data[i];
    start(e, c, (size_t) n_threads, (size_t) devs.len, d);
    free(d);
    free(c);
    free(e);
    return true;
}
