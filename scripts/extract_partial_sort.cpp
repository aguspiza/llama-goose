// Writes the order libstdc++'s std::partial_sort gives the top k candidates,
// as llama.cpp's top-k sorts them (llama_token_data_array_partial_sort_inplace,
// k <= 128), for tests/sampler.goose to compare top_k_desc with: n candidates
// whose logits, drawn from std::mt19937 seeded with 7 as the test draws them,
// take few values, so that many are equal. A line per case: n, k, then the
// ids of the k kept, in order. With an argument, the cases beyond 128, where
// llama.cpp sorts by buckets (llama_token_data_array_partial_sort, copied
// below from src/llama-sampler.cpp), from std::mt19937 seeded with 8: a line
// per case, the logits' kind (0: 50 values over 0..49, most in the top
// bucket; 1: 50 values over -10..9.6, over many buckets), n, k, the ids.
//   g++ -O2 -o extract_partial_sort scripts/extract_partial_sort.cpp
//   extract_partial_sort > tests/data/partial_sort.txt
//   extract_partial_sort buckets > tests/data/partial_sort_buckets.txt
#include <algorithm>
#include <cstdio>
#include <random>
#include <vector>

struct cand {
    int   id;
    float logit;
    float p;
};

// src/llama-sampler.cpp's, as it is there
static void llama_token_data_array_partial_sort(const std::vector<cand> & cur, int npartial, std::vector<cand> & res) {
    static const auto comp = [](const cand & a, const cand & b) {
        return a.logit > b.logit;
    };

    constexpr int   nbuckets     = 128;
    constexpr float bucket_low   = -10.0f;
    constexpr float bucket_high  =  10.0f;
    constexpr float bucket_scale = nbuckets/(bucket_high - bucket_low);
    constexpr float bucket_inter = -bucket_low * bucket_scale;

    std::vector<int> bucket_idx;
    std::vector<int> histo(nbuckets, 0);

    std::vector<cand*> bucket_ptrs;

    bucket_idx.reserve(cur.size());

    for (int i = 0; i < (int)cur.size(); ++i) {
        const float val = cur[i].logit;
        int ib = int(bucket_scale * val + bucket_inter); //nbuckets * (val - bucket_low) / (bucket_high - bucket_low);
        ib = std::max(0, std::min(nbuckets - 1, ib));
        bucket_idx.push_back(ib);
        ++histo[ib];
    }
    int nhave = 0;
    int ib = nbuckets - 1;
    for ( ; ib >= 0; --ib) {
        nhave += histo[ib];
        if (nhave >= npartial) {
            break;
        }
    }
    res.resize(nhave);
    auto * ptr = res.data();
    bucket_ptrs.reserve(nbuckets - ib);
    for (int j = nbuckets - 1; j >= ib; --j) {
        bucket_ptrs.push_back(ptr);
        ptr += histo[j];
    }
    for (int i = 0; i < (int)cur.size(); ++i) {
        int j = bucket_idx[i];
        if (j >= ib) {
            *bucket_ptrs[nbuckets - 1 - j]++ = cur[i];
        }
    }

    ptr = res.data();
    int ndone = 0;
    for (int j = nbuckets - 1; j > ib; --j) {
        std::sort(ptr, ptr + histo[j], comp);
        ptr += histo[j];
        ndone += histo[j];
    }
    std::partial_sort(ptr, ptr + npartial - ndone, ptr + histo[ib], comp);
}

int main(int argc, char ** argv) {
    if (argc > 1) {
        std::mt19937 rng(8);
        for (int kind : { 0, 1 }) {
            for (int n : { 300, 5000 }) {
                for (int k : { 129, 200, 300, 5000 }) {
                    if (k > n) {
                        continue;
                    }
                    std::vector<cand> c, res;
                    for (int i = 0; i < n; i++) {
                        const unsigned v = rng() % 50;
                        c.push_back({ i, kind == 0 ? (float) v : (float) v * 0.4f - 10.0f, 0.0f });
                    }
                    llama_token_data_array_partial_sort(c, k, res);
                    printf("%d %d %d", kind, n, k);
                    for (int i = 0; i < k; i++) {
                        printf(" %d", res[i].id);
                    }
                    printf("\n");
                }
            }
        }
        return 0;
    }
    std::mt19937 rng(7);
    for (int n : { 1, 5, 40, 300, 5000 }) {
        for (int k : { 1, 3, 40, 128 }) {
            if (k > n) {
                continue;
            }
            std::vector<cand> c;
            for (int i = 0; i < n; i++) {
                c.push_back({ i, (float) (rng() % 50), 0.0f });
            }
            std::partial_sort(c.begin(), c.begin() + k, c.end(),
                              [](const cand & a, const cand & b) { return a.logit > b.logit; });
            printf("%d %d", n, k);
            for (int i = 0; i < k; i++) {
                printf(" %d", c[i].id);
            }
            printf("\n");
        }
    }
    return 0;
}
