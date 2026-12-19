// Writes llama.cpp's pre-tokenizer splits of every text of
// tests/data/pre-tokenizer/texts.txt with every BPE pre-tokenizer type, for
// tests/unicode.goose --dump to be compared with: a line per type and text,
// "<type> <text>:" and the length of each piece in codepoints. Built against
// the libllama.a of a CMake build of llama.cpp at UPSTREAM:
//   g++ -O2 -std=c++17 -I<llama.cpp>/src -I<llama.cpp>/include -I<llama.cpp>/ggml/include \
//       scripts/dump_pre_splits.cpp <build>/src/libllama.a <build>/ggml/src/ggml.a \
//       <build>/ggml/src/ggml-cpu.a <build>/ggml/src/ggml-base.a -o dump_pre_splits
//   dump_pre_splits tests/data/pre-tokenizer/texts.txt > splits-llama.cpp.txt
#include "unicode.h"
#include "llama-vocab-regex.h"
#include "llama-vocab.h"

#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

// "\\", "\uXXXX" and "\UXXXXXXXX" escapes, as test-unicode reads them
static std::string unescape(const std::string & s) {
    std::string out;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '\\' && i + 1 < s.size()) {
            const char c = s[i + 1];
            if (c == '\\') {
                out += '\\';
                i += 1;
                continue;
            }
            const size_t n = c == 'u' ? 4 : c == 'U' ? 8 : 0;
            if (n > 0 && i + 1 + n < s.size()) {
                out += unicode_cpt_to_utf8((uint32_t) std::stoul(s.substr(i + 2, n), nullptr, 16));
                i += 1 + n;
                continue;
            }
        }
        out += s[i];
    }
    return out;
}

int main(int argc, char ** argv) {
    std::ifstream f(argv[1], std::ios::binary);
    std::vector<std::string> texts;
    for (std::string line; std::getline(f, line); ) {
        texts.push_back(unescape(line));
    }
    for (int type = 0; type <= LLAMA_VOCAB_PRE_TYPE_BILGE; ++type) {
        const auto pre = llama_vocab_get_bpe_pre((llama_vocab_pre_type) type);
        for (size_t i = 0; i < texts.size(); ++i) {
            printf("%d %zu:", type, i);
            for (const auto & piece : llama_vocab_regex_split(texts[i], pre.regexes, false)) {
                printf(" %zu", unicode_cpts_from_utf8(piece).size());
            }
            printf("\n");
        }
    }
    return 0;
}
