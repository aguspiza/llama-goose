// What the port needs to know of the platform's C, apart from ggml.
#include <stdint.h>
#include <wchar.h>

// The bits of a wchar_t: 16 on Windows, 32 elsewhere. llama.cpp's
// unicode_regex_split copies the codepoints into a std::wstring for
// std::wregex, which keeps only that many.
int64_t lg_wchar_bits(void) { return (int64_t) sizeof(wchar_t) * 8; }

// Files read and written in pieces, for files too big to hold at once (the
// standard library reads and writes whole files). A FILE * crosses as a u64;
// paths are UTF-8, as ggml_fopen takes them.
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(_WIN32)
#include <windows.h>
#endif

typedef struct { void * data; int64_t len; } lg_bytes;

uint64_t lg_file_open(lg_bytes path, lg_bytes mode) {
    char m[8] = {0};
    memcpy(m, mode.data, mode.len < 7 ? (size_t) mode.len : 7);
#if defined(_WIN32)
    int n = MultiByteToWideChar(CP_UTF8, 0, (const char *) path.data, (int) path.len, NULL, 0);
    wchar_t * w = (wchar_t *) malloc(((size_t) n + 1) * sizeof(wchar_t));
    MultiByteToWideChar(CP_UTF8, 0, (const char *) path.data, (int) path.len, w, n);
    w[n] = 0;
    wchar_t wm[8] = {0};
    for (int i = 0; m[i]; i++) wm[i] = (wchar_t) m[i];
    FILE * f = _wfopen(w, wm);
    free(w);
#else
    char * p = (char *) malloc((size_t) path.len + 1);
    memcpy(p, path.data, (size_t) path.len);
    p[path.len] = 0;
    FILE * f = fopen(p, m);
    free(p);
#endif
    return (uint64_t) (uintptr_t) f;
}

void lg_file_close(uint64_t f) { fclose((FILE *) (uintptr_t) f); }

bool lg_file_seek(uint64_t f, int64_t offset) {
#if defined(_WIN32)
    return _fseeki64((FILE *) (uintptr_t) f, offset, SEEK_SET) == 0;
#else
    return fseeko((FILE *) (uintptr_t) f, (off_t) offset, SEEK_SET) == 0;
#endif
}

bool lg_file_write(uint64_t f, lg_bytes src) {
    return fwrite(src.data, 1, (size_t) src.len, (FILE *) (uintptr_t) f) == (size_t) src.len;
}

// len bytes of in from offset written to out (only read, if out is 0), in
// pieces of up to 64 MiB: 0 if done, 1 if a read failed, 2 if a write did.
// dst.len bytes of f from offset into dst: false if they cannot be read.
bool lg_file_read(uint64_t f, int64_t offset, lg_bytes dst) {
    if (!lg_file_seek(f, offset)) return false;
    return fread(dst.data, 1, (size_t) dst.len, (FILE *) (uintptr_t) f) == (size_t) dst.len;
}

int64_t lg_file_copy(uint64_t in, int64_t offset, int64_t len, uint64_t out) {
    if (!lg_file_seek(in, offset)) return 1;
    const int64_t piece = 64 << 20;
    char * buf = (char *) malloc((size_t) (len < piece ? len : piece) + 1);
    if (buf == NULL) return 1;
    int64_t r = 0;
    while (r == 0 && len > 0) {
        size_t n = (size_t) (len < piece ? len : piece);
        if (fread(buf, 1, n, (FILE *) (uintptr_t) in) != n) r = 1;
        else if (out != 0 && fwrite(buf, 1, n, (FILE *) (uintptr_t) out) != n) r = 2;
        len -= (int64_t) n;
    }
    free(buf);
    return r;
}
