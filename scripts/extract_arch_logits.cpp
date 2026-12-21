// Writes the logits llama.cpp gives for the tiny models test-llama-archs
// makes (random weights, no tokenizer), for tests/arch_logits.goose to compare
// the port's with: a prompt of 80 fixed tokens, all of them output, then 4
// tokens one at a time. Each call's logits as an FNV-1a hash of their bytes,
// and the first value. Then the context's state (llama_state_get_data) and
// sequence 0's (llama_state_seq_get_data), as a hash and a size, and the
// logits of one more token after the memory is cleared and sequence 0's
// state set back. Last, with the memory cleared, the prompt again with only
// its last token output (the rows a model computes for the outputs alone)
// and one token after it; and the first token alone, the memory cleared
// (no compressed rows visible yet). Built against a llama.cpp build by
// scripts/gen-arch-logits.sh.
//   extract_arch_logits <out.txt> <model.gguf>...
#include "llama.h"
#include "common.h"
#include "ggml-backend.h"

#include <cstdlib>

#include <cstdio>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

static uint64_t fnv1a_bytes(const void * v, size_t n) {
    uint64_t h = 1469598103934665603ULL;
    const unsigned char * p = (const unsigned char *) v;
    for (size_t i = 0; i < n; i++) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t fnv1a(const float * v, size_t n) {
    return fnv1a_bytes(v, n * sizeof(float));
}

// EXTRACT_TRACE=1: each node's op, shape and sum on stderr, as the port's
// LLAMA_GOOSE_TRACE_NODES prints them (llama/shim.c), to find the first
// node that differs.
static bool trace_node(struct ggml_tensor * t, bool ask, void *) {
    if (ask) return true;
    std::vector<uint8_t> data(ggml_nbytes(t) ? ggml_nbytes(t) : 1);
    ggml_backend_tensor_get(t, data.data(), 0, ggml_nbytes(t));
    float sum = 0;
    for (int64_t i3 = 0; i3 < t->ne[3]; i3++)
    for (int64_t i2 = 0; i2 < t->ne[2]; i2++)
    for (int64_t i1 = 0; i1 < t->ne[1]; i1++)
    for (int64_t i0 = 0; i0 < t->ne[0]; i0++) {
        size_t i = i3*t->nb[3] + i2*t->nb[2] + i1*t->nb[1] + i0*t->nb[0];
        float v;
        switch (t->type) {
            case GGML_TYPE_F32: v = *(const float *) &data[i]; break;
            case GGML_TYPE_F16: v = ggml_fp16_to_fp32(*(const ggml_fp16_t *) &data[i]); break;
            case GGML_TYPE_I32: v = (float) *(const int32_t *) &data[i]; break;
            default: return true;
        }
        sum += v;
    }
    fprintf(stderr, "TRACE %s %lld,%lld,%lld,%lld sum = %f\n", ggml_op_desc(t), (long long) t->ne[0],
            (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3], sum);
    return true;
}

static std::string base_name(const std::string & path) {
    size_t s = path.find_last_of("/\\");
    return s == std::string::npos ? path : path.substr(s + 1);
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s out.txt model.gguf...\n", argv[0]);
        return 1;
    }
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    llama_backend_init();
    FILE * out = fopen(argv[1], "w");
    for (int a = 2; a < argc; a++) {
        const std::string name = base_name(argv[a]);
        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        llama_model * model = llama_model_load_from_file(argv[a], mp);
        if (!model) {
            fprintf(out, "%s error load\n", name.c_str());
            continue;
        }
        if (llama_model_has_encoder(model)) {
            fprintf(out, "%s error encoder\n", name.c_str());
            llama_model_free(model);
            continue;
        }
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = 0;
        cp.n_threads = 4;
        cp.n_threads_batch = 4;
        cp.n_ubatch = 64;
        if (getenv("EXTRACT_TRACE")) {
            cp.cb_eval = trace_node;
        }
        llama_context * ctx = llama_init_from_model(model, cp);
        if (!ctx) {
            fprintf(out, "%s error context\n", name.c_str());
            llama_model_free(model);
            continue;
        }
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
        const int n_prompt = 80;
        const int n_steps = 4;
        std::vector<llama_token> tokens;
        for (int i = 0; i < n_prompt + n_steps + 1; i++) {
            tokens.push_back((llama_token) ((i * 31 + 7) % n_vocab));
        }
        common_batch batch(ctx);
        for (int i = 0; i < n_prompt; i++) {
            batch.add(tokens[i], i, 0, true);
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            fprintf(out, "%s error decode\n", name.c_str());
        } else {
            std::vector<float> all;
            for (int i = 0; i < n_prompt; i++) {
                const float * l = llama_get_logits_ith(ctx, i);
                all.insert(all.end(), l, l + n_vocab);
            }
            fprintf(out, "%s prompt %016llx %a\n", name.c_str(), (unsigned long long) fnv1a(all.data(), all.size()), all[0]);
            for (int s = 0; s < n_steps; s++) {
                batch.clear();
                batch.add(tokens[n_prompt + s], n_prompt + s, 0, true);
                if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                    fprintf(out, "%s error step%d\n", name.c_str(), s);
                    break;
                }
                const float * l = llama_get_logits_ith(ctx, 0);
                fprintf(out, "%s step%d %016llx %a\n", name.c_str(), s, (unsigned long long) fnv1a(l, n_vocab), l[0]);
            }
            std::vector<uint8_t> state(llama_state_get_size(ctx));
            state.resize(llama_state_get_data(ctx, state.data(), state.size()));
            fprintf(out, "%s state %016llx %zu\n", name.c_str(), (unsigned long long) fnv1a_bytes(state.data(), state.size()), state.size());
            std::vector<uint8_t> seq(llama_state_seq_get_size(ctx, 0));
            seq.resize(llama_state_seq_get_data(ctx, seq.data(), seq.size(), 0));
            fprintf(out, "%s seqstate %016llx %zu\n", name.c_str(), (unsigned long long) fnv1a_bytes(seq.data(), seq.size()), seq.size());
            llama_memory_clear(llama_get_memory(ctx), true);
            if (llama_state_seq_set_data(ctx, seq.data(), seq.size(), 0) != seq.size()) {
                fprintf(out, "%s error restore\n", name.c_str());
            } else {
                batch.clear();
                batch.add(tokens[n_prompt + n_steps], n_prompt + n_steps, 0, true);
                if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                    fprintf(out, "%s error restored\n", name.c_str());
                } else {
                    const float * l = llama_get_logits_ith(ctx, 0);
                    fprintf(out, "%s restored %016llx %a\n", name.c_str(), (unsigned long long) fnv1a(l, n_vocab), l[0]);
                }
            }
        }
        llama_memory_clear(llama_get_memory(ctx), true);
        batch.clear();
        for (int i = 0; i < n_prompt; i++) {
            batch.add(tokens[i], i, 0, i == n_prompt - 1);
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            fprintf(out, "%s error last\n", name.c_str());
        } else {
            const float * l = llama_get_logits_ith(ctx, -1);
            fprintf(out, "%s last %016llx %a\n", name.c_str(), (unsigned long long) fnv1a(l, n_vocab), l[0]);
            batch.clear();
            batch.add(tokens[n_prompt], n_prompt, 0, true);
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                fprintf(out, "%s error laststep\n", name.c_str());
            } else {
                l = llama_get_logits_ith(ctx, 0);
                fprintf(out, "%s laststep %016llx %a\n", name.c_str(), (unsigned long long) fnv1a(l, n_vocab), l[0]);
            }
        }
        llama_memory_clear(llama_get_memory(ctx), true);
        batch.clear();
        batch.add(tokens[0], 0, 0, true);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            fprintf(out, "%s error first\n", name.c_str());
        } else {
            const float * l = llama_get_logits_ith(ctx, 0);
            fprintf(out, "%s first %016llx %a\n", name.c_str(), (unsigned long long) fnv1a(l, n_vocab), l[0]);
        }
        fflush(out);
        llama_free(ctx);
        llama_model_free(model);
    }
    fclose(out);
    llama_backend_free();
    return 0;
}
