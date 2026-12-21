// Writes tests/data/ngram_cases.txt: what llama.cpp's n-gram drafters
// (common/speculative.cpp, common/ngram-*.cpp) make of made-up token
// histories, for tests/speculative.goose. Built by scripts/gen-ngram-cases.sh.
// A line per call, for one of two sequences:
//   C types mod_match mod_max mod_min simple_n simple_m k_n k_m k_hits k4v_n k4v_m k4v_hits dynamic static
//                            a new drafter; the lookup caches: the case whose file it loads, -1 none
//   H seq tokens...          the sequence's history from now on, and begin
//   P seq tokens...          more of it
//   D seq n_max last = ...   draft after the history and the token last: the draft
//   A seq n                  n tokens of the last draft accepted
//   F bytes hash             the end: the size and FNV-1a of the dynamic lookup cache's file
#include "common.h"
#include "speculative.h"

#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

static uint32_t rng_state = 1;
static uint32_t rnd(uint32_t n) {
    rng_state = rng_state * 1664525u + 1013904223u;
    return (rng_state >> 8) % n;
}

// random tokens, and copies of earlier stretches
static void extend(llama_tokens & t, size_t len, int n_vocab) {
    while (t.size() < len) {
        if (t.size() > 40 && rnd(3) != 0) {
            const size_t n  = 15 + rnd(60);
            const size_t at = rnd((uint32_t) (t.size() - 15));
            for (size_t i = 0; i < n; ++i) {
                t.push_back(t[at + i]);
            }
        } else {
            const size_t n = 1 + rnd(12);
            for (size_t i = 0; i < n; ++i) {
                t.push_back((llama_token) rnd(n_vocab));
            }
        }
    }
    t.resize(len);
}

static void put(FILE * f, const llama_tokens & t, size_t from, size_t to) {
    for (size_t i = from; i < to; ++i) {
        fprintf(f, " %d", t[i]);
    }
}

int main(int argc, char ** argv) {
    GGML_ASSERT(argc == 3);
    const std::string dir = argv[2];

    struct { const char * types; int v[11]; int dyn, sta; int n_vocab; } cases[] = {
        { "ngram-simple",  { 24, 64, 48,   4,  16,  12, 48, 1,  12, 48, 1 }, -1, -1, 50 },
        { "ngram-simple",  { 24, 64, 48,  12,  48,  12, 48, 1,  12, 48, 1 }, -1, -1, 50 },
        { "ngram-map-k",   { 24, 64, 48,  12,  48,   4, 16, 1,  12, 48, 1 }, -1, -1, 50 },
        { "ngram-map-k",   { 24, 64, 48,  12,  48,  12, 48, 1,  12, 48, 1 }, -1, -1, 50 },
        { "ngram-map-k4v", { 24, 64, 48,  12,  48,  12, 48, 1,   3,  8, 1 }, -1, -1, 50 },
        { "ngram-map-k4v", { 24, 64, 48,  12,  48,  12, 48, 1,   5, 12, 2 }, -1, -1, 50 },
        { "ngram-map-k4v", { 24, 64, 48,  12,  48,  12, 48, 1,   2,  4, 2 }, -1, -1, 12 },
        { "ngram-mod",     {  6, 16,  4,  12,  48,  12, 48, 1,  12, 48, 1 }, -1, -1, 50 },
        { "ngram-mod",     { 16, 64,  0,  12,  48,  12, 48, 1,  12, 48, 1 }, -1, -1, 50 },
        { "ngram-cache",   { 24, 64, 48,  12,  48,  12, 48, 1,  12, 48, 1 }, -1, -1, 50 },
        { "ngram-cache",   { 24, 64, 48,  12,  48,  12, 48, 1,  12, 48, 1 }, 9,  -1, 50 },
        { "ngram-cache",   { 24, 64, 48,  12,  48,  12, 48, 1,  12, 48, 1 }, 10,  9, 300 },
        { "ngram-cache,ngram-mod,ngram-map-k4v,ngram-map-k,ngram-simple",
                           { 6,  16,  4,  10,  12,   8, 16, 1,   6, 12, 1 }, -1, -1, 50 },
    };

    FILE * f = fopen(argv[1], "wb");
    GGML_ASSERT(f);

    int n_case = 0;
    for (const auto & c : cases) {
        common_params_speculative params;
        params.types = common_speculative_types_from_names(string_split<std::string>(c.types, ','));
        params.ngram_mod.n_match       = c.v[0];
        params.ngram_mod.n_max         = c.v[1];
        params.ngram_mod.n_min         = c.v[2];
        params.ngram_simple.size_n     = c.v[3];
        params.ngram_simple.size_m     = c.v[4];
        params.ngram_map_k.size_n      = c.v[5];
        params.ngram_map_k.size_m      = c.v[6];
        params.ngram_map_k.min_hits    = c.v[7];
        params.ngram_map_k4v.size_n    = c.v[8];
        params.ngram_map_k4v.size_m    = c.v[9];
        params.ngram_map_k4v.min_hits  = c.v[10];

        fprintf(f, "C %s", c.types);
        for (int v : c.v) {
            fprintf(f, " %d", v);
        }
        fprintf(f, " %d %d\n", c.dyn, c.sta);

        // the dynamic cache is loaded from a case's file and saved to this one's
        const bool cache = std::string(c.types) == "ngram-cache";
        const auto name = [&](int k) { return dir + "/" + std::to_string(k); };
        if (cache) {
            params.ngram_cache.lookup_cache_dynamic = name(n_case);
            if (c.dyn >= 0) {
                std::ifstream in(name(c.dyn), std::ios::binary);
                std::ofstream(name(n_case), std::ios::binary) << in.rdbuf();
            }
            if (c.sta >= 0) {
                params.ngram_cache.lookup_cache_static = name(c.sta);
            }
        }

        rng_state = 1000 + n_case;
        common_speculative * spec = common_speculative_init(params, 2);

        llama_tokens truth[2];  // what the sequence will be
        size_t       len[2] = { 0, 0 };
        for (int turn = 0; turn < 6; ++turn) {
            for (int s = 0; s < 2; ++s) {
                // the next turn goes on from the history, or from a part of it
                truth[s].resize(turn % 3 == 2 ? len[s] / 3 : len[s]);
                extend(truth[s], truth[s].size() + 1000, c.n_vocab);
                len[s] = (turn % 3 == 2 ? len[s] / 3 : len[s]) + 20 + rnd(200);
                fprintf(f, "H %d", s);
                put(f, truth[s], 0, len[s]);
                fprintf(f, "\n");
                common_speculative_begin(spec, s, llama_tokens(truth[s].begin(), truth[s].begin() + len[s]));
            }
            for (int step = 0; step < 30; ++step) {
                for (int s = 0; s < 2; ++s) {
                    const llama_tokens prompt(truth[s].begin(), truth[s].begin() + len[s]);
                    const llama_token last  = truth[s][len[s]];
                    const int         n_max = rnd(4) == 0 ? 1 + rnd(10) : 1000;
                    llama_tokens draft;
                    auto & dp = common_speculative_get_draft_params(spec, s);
                    dp.drafting = true;
                    dp.n_max    = n_max;
                    dp.pos0     = (llama_pos) len[s];
                    dp.id_last  = last;
                    dp.prompt   = &prompt;
                    dp.result   = &draft;
                    dp.result_q = nullptr;
                    common_speculative_draft(spec);
                    fprintf(f, "D %d %d %d =", s, n_max, last);
                    put(f, draft, 0, draft.size());
                    fprintf(f, "\n");
                    size_t n = 0;
                    if (!draft.empty()) {
                        while (n < draft.size() && draft[n] == truth[s][len[s] + 1 + n]) {
                            ++n;
                        }
                        common_speculative_accept(spec, s, (uint16_t) n);
                        fprintf(f, "A %d %zu\n", s, n);
                    }
                    fprintf(f, "P %d", s);
                    put(f, truth[s], len[s], len[s] + 1 + n);
                    fprintf(f, "\n");
                    len[s] += 1 + n;
                    extend(truth[s], len[s] + 1000, c.n_vocab);
                }
            }
        }
        common_speculative_free(spec);

        if (cache) {
            std::ifstream in(name(n_case), std::ios::binary);
            const std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            uint64_t h = 14695981039346656037ull;
            for (unsigned char b : bytes) {
                h = (h ^ b) * 1099511628211ull;
            }
            fprintf(f, "F %zu %llu\n", bytes.size(), (unsigned long long) h);
        }
        n_case++;
    }
    fclose(f);
    return 0;
}
