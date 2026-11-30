// Writes the logits llama.cpp gives for the tiny models test-llama-archs
// makes (random weights, no tokenizer), for tests/arch_logits.goose to compare
// the port's with: a prompt of 80 fixed tokens, all of them output, then 4
// tokens one at a time. Each call's logits as an FNV-1a hash of their bytes,
// and the first value. Built against a llama.cpp build by
// scripts/gen-arch-logits.sh.
//   extract_arch_logits <out.txt> <model.gguf>...
#include "llama.h"
#include "common.h"

#include <cstdio>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

static uint64_t fnv1a(const float * v, size_t n) {
    uint64_t h = 1469598103934665603ULL;
    const unsigned char * p = (const unsigned char *) v;
    for (size_t i = 0; i < n * sizeof(float); i++) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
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
        for (int i = 0; i < n_prompt + n_steps; i++) {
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
        }
        fflush(out);
        llama_free(ctx);
        llama_model_free(model);
    }
    fclose(out);
    llama_backend_free();
    return 0;
}
