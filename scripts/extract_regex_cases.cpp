// Writes tests/data/regex_cases.txt: where llama.cpp's lazy grammar trigger
// patterns (llama_grammar_trigger_pattern::find, src/llama-grammar.cpp) start
// the grammar in made-up outputs, for tests/trigger_regex.goose. Built by
// scripts/gen-regex-cases.sh. A line per case: the pattern and the input in
// hex, then the start (-1 none).
#include "llama-grammar.h"

#include <cstdio>
#include <regex>
#include <string>
#include <vector>

static std::string hex(const std::string & s) {
    static const char * d = "0123456789abcdef";
    std::string o;
    for (unsigned char c : s) { o += d[c >> 4]; o += d[c & 15]; }
    return o.empty() ? "-" : o;
}

int main(int argc, char ** argv) {
    if (argc < 2) { return 1; }
    // the chat formats' patterns, the autoparser's kind, anchored ones (PATTERN_FULL), and others
    const std::vector<std::string> patterns = {
        ">>>(?!all)",
        "^\\s+to$",
        "^<\\|channel\\|>\\s*(?:commentary|analysis)\\s+to=functions$",
        "<\\|start\\|>\\s*assistant(\\s+to)",
        "<\\|start\\|>\\s*assistant(<\\|channel\\|>\\s*(?:commentary|analysis)\\s+to)",
        "<\\|start\\|>assistant( to=(?!self<\\|message\\|>)(?!commentary<\\|message\\|>)(?!user<\\|message\\|>)[^<]*?<\\|message\\|>)",
        "<\\|start\\|>assistant(\\s+to)",
        "\\{\\s*\"name\"\\s*:",
        "(\\{\\s*\"name\"\\s*:)",
        "<tool_call>",
        "\\[TOOL_CALLS\\]",
        "^[\\s\\S]*?(<tool_call>)[\\s\\S]*$",
        "^(?:a|ab)(c|bcd)(d*)$",
        "^$",
        "a*?b",
        "(a|ab)(c|bcd)",
        "x{2,3}y",
        "[^<]*?<",
        "(?=foo)fo",
        "\\d+\\.\\d*",
        "(\\w+)@",
        "(a?)(b)",
        ".+?x",
        "((a)|b)+c",
        "(?:x|(y))z",
        "[a-c\\d]+",
        "\\s*(<function=)",
        "(\\n)?<tool",
    };
    const std::vector<std::string> inputs = {
        "", "hello", ">>>all", ">>>get_weather", "  to", " to", "x to",
        "<|channel|>commentary to=functions", "<|channel|>analysis  to=functions ",
        "<|start|>assistant to=functions.get<|message|>", "<|start|>assistant to=self<|message|>",
        "<|start|>assistant  to", "<|start|>assistant<|channel|>analysis to",
        "Sure {\"name\": \"f\"}", "{ \"name\" :", "text <tool_call>{\"a\":1}", "[TOOL_CALLS]x",
        "abcd", "abcbcd", "abcbcdd", "xxxy", "xy", "aaab", "foo", "12.5", "3.", "me@x", "b", "ab",
        "\n x", "line1\nline2 <tool_call>", "aabac", "yz", "xz", "ccc9", " \t<function=f>", "a\n<tool",
    };
    FILE * f = std::fopen(argv[1], "wb");
    for (const auto & p : patterns) {
        llama_grammar_trigger_pattern t;
        t.pattern = p;
        t.regex = std::regex(p);
        for (const auto & in : inputs) {
            const size_t start = t.find(in);
            std::fprintf(f, "%s %s %lld\n", hex(p).c_str(), hex(in).c_str(), start == std::string::npos ? -1LL : (long long) start);
        }
    }
    std::fclose(f);
    return 0;
}
