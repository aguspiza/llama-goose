// What the port needs to know of the platform's C, apart from ggml.
#include <stdint.h>
#include <wchar.h>

// The bits of a wchar_t: 16 on Windows, 32 elsewhere. llama.cpp's
// unicode_regex_split copies the codepoints into a std::wstring for
// std::wregex, which keeps only that many.
int64_t lg_wchar_bits(void) { return (int64_t) sizeof(wchar_t) * 8; }
