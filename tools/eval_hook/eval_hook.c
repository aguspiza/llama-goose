// The scheduler calls a C function for each node it runs: this one hands the
// node to the program's Goose callback (its export fn eval_hook_node:
// llama-imatrix's collector, llama-cvector-generator's), on the thread that
// runs the graph.
#include "ggml-backend.h"
#include <stdint.h>
#include <stdbool.h>

extern bool eval_hook_node(int64_t t, bool ask);

static bool eval_hook_eval(struct ggml_tensor * t, bool ask, void * user_data) {
    (void) user_data;
    return eval_hook_node((int64_t) (intptr_t) t, ask);
}

void eval_hook_set(ggml_backend_sched_t sched) {
    ggml_backend_sched_set_eval_callback(sched, eval_hook_eval, NULL);
}
