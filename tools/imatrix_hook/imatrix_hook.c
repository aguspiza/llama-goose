// The scheduler calls a C function for each node it runs: this one hands the
// node to the Goose collector of llama-imatrix (imatrix_collect, an export
// fn of tools/imatrix.goose), on the thread that runs the graph.
#include "ggml-backend.h"
#include <stdint.h>
#include <stdbool.h>

extern bool imatrix_collect(int64_t t, bool ask);

static bool imatrix_hook_eval(struct ggml_tensor * t, bool ask, void * user_data) {
    (void) user_data;
    return imatrix_collect((int64_t) (intptr_t) t, ask);
}

void imatrix_hook_set(ggml_backend_sched_t sched) {
    ggml_backend_sched_set_eval_callback(sched, imatrix_hook_eval, NULL);
}
