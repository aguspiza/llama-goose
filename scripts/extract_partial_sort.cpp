// Writes the order libstdc++'s std::partial_sort gives the top k candidates,
// as llama.cpp's top-k sorts them (llama_token_data_array_partial_sort_inplace,
// k <= 128), for tests/sampler.goose to compare top_k_desc with: n candidates
// whose logits, drawn from std::mt19937 seeded with 7 as the test draws them,
// take few values, so that many are equal. A line per case: n, k, then the
// ids of the k kept, in order.
//   g++ -O2 -o extract_partial_sort scripts/extract_partial_sort.cpp
//   extract_partial_sort > tests/data/partial_sort.txt
#include <algorithm>
#include <cstdio>
#include <random>
#include <vector>

struct cand {
    int   id;
    float logit;
    float p;
};

int main() {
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
