// What the port needs to know of the platform's C, apart from ggml.
// port-of: common/file-lock.cpp
#include <stdint.h>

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

// What std::filesystem tells of a file, as libstdc++ does on each system,
// and the lock of common_file_lock (common/file-lock.cpp), for the
// server's prompt cache on disk.
#include <sys/stat.h>
#include <time.h>
#if defined(_WIN32)
#include <io.h>
#include <fcntl.h>
#include <sys/utime.h>
#else
#include <errno.h>
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

// libstdc++'s file_clock counts nanoseconds from 2174-01-01, 6437664000 s
// after the Unix epoch.
#define LG_FILE_EPOCH_DIFF 6437664000LL

#if defined(_WIN32)
static wchar_t * lg_wide(lg_bytes path) {
    int n = MultiByteToWideChar(CP_UTF8, 0, (const char *) path.data, (int) path.len, NULL, 0);
    wchar_t * w = (wchar_t *) malloc(((size_t) n + 1) * sizeof(wchar_t));
    MultiByteToWideChar(CP_UTF8, 0, (const char *) path.data, (int) path.len, w, n);
    w[n] = 0;
    return w;
}
typedef struct __stat64 lg_stat_t;
static int lg_stat(lg_bytes path, lg_stat_t * st) {
    wchar_t * w = lg_wide(path);
    int r = _wstat64(w, st);
    free(w);
    return r;
}
#else
static char * lg_cstr(lg_bytes path) {
    char * p = (char *) malloc((size_t) path.len + 1);
    memcpy(p, path.data, (size_t) path.len);
    p[path.len] = 0;
    return p;
}
typedef struct stat lg_stat_t;
static int lg_stat(lg_bytes path, lg_stat_t * st) {
    char * p = lg_cstr(path);
    int r = stat(p, st);
    free(p);
    return r;
}
#endif

// The size of a regular file, -1 if path is not one (fs::file_size).
int64_t lg_file_size(lg_bytes path) {
    lg_stat_t st;
    if (lg_stat(path, &st) != 0 || (st.st_mode & S_IFMT) != S_IFREG) return -1;
    return (int64_t) st.st_size;
}

// When a file or directory was last written, on file_clock
// (fs::last_write_time): whole seconds on Windows, where libstdc++ reads
// st_mtime; INT64_MIN when it cannot be read (file_time_type::min()).
int64_t lg_file_mtime(lg_bytes path) {
    lg_stat_t st;
    if (lg_stat(path, &st) != 0) return INT64_MIN;
#if defined(_WIN32)
    int64_t ns = 0;
    int64_t s = (int64_t) st.st_mtime;
#else
    int64_t ns = (int64_t) st.st_mtim.tv_nsec;
    int64_t s = (int64_t) st.st_mtim.tv_sec;
#endif
    return (s - LG_FILE_EPOCH_DIFF) * 1000000000LL + ns;
}

// Sets it (fs::last_write_time(path, t)): Windows keeps whole seconds.
bool lg_file_set_mtime(lg_bytes path, int64_t t) {
    int64_t d = t + LG_FILE_EPOCH_DIFF * 1000000000LL;
    int64_t s = d / 1000000000LL;
    int64_t ns = d % 1000000000LL;
#if defined(_WIN32)
    (void) ns;
    lg_stat_t st;
    struct __utimbuf64 times;
    times.modtime = (__time64_t) s;
    times.actime = lg_stat(path, &st) == 0 ? st.st_atime : times.modtime;
    wchar_t * w = lg_wide(path);
    int r = _wutime64(w, &times);
    free(w);
    return r == 0;
#else
    struct timespec ts[2];
    ts[0].tv_sec = 0;
    ts[0].tv_nsec = UTIME_OMIT;
    ts[1].tv_sec = (time_t) s;
    ts[1].tv_nsec = (long) ns;
    char * p = lg_cstr(path);
    int r = utimensat(AT_FDCWD, p, ts, 0);
    free(p);
    return r == 0;
#endif
}

// file_clock::now()
int64_t lg_file_clock_now(void) {
#if defined(_WIN32)
    // 100 ns units since 1601, 11644473600 s before the Unix epoch
    FILETIME ft;
    GetSystemTimePreciseAsFileTime(&ft);
    int64_t t = (int64_t) (((uint64_t) ft.dwHighDateTime << 32) | ft.dwLowDateTime);
    return (t - 116444736000000000LL) * 100 - LG_FILE_EPOCH_DIFF * 1000000000LL;
#else
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return ((int64_t) ts.tv_sec - LG_FILE_EPOCH_DIFF) * 1000000000LL + (int64_t) ts.tv_nsec;
#endif
}

// common_file_lock::acquire: the lock file opened, then its first byte
// locked, waiting 100 ms between tries while another process holds it. The
// file's descriptor, or -1 if it cannot be opened, -2 if it cannot be locked.
int64_t lg_lock_acquire(lg_bytes path) {
#if defined(_WIN32)
    wchar_t * w = lg_wide(path);
    int fd = _wopen(w, _O_RDWR | _O_CREAT | _O_BINARY | _O_NOINHERIT, _S_IREAD | _S_IWRITE);
    free(w);
    if (fd < 0) return -1;
    for (;;) {
        OVERLAPPED ov = {0};
        if (LockFileEx((HANDLE) _get_osfhandle(fd), LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0, 1, 0, &ov)) return fd;
        if (GetLastError() != ERROR_LOCK_VIOLATION) { _close(fd); return -2; }
        Sleep(100);
    }
#else
    char * p = lg_cstr(path);
    int flags = O_RDWR | O_CREAT | O_CLOEXEC;
#ifdef O_NOFOLLOW
    flags |= O_NOFOLLOW;
#endif
    int fd = open(p, flags, 0664);
    free(p);
    if (fd < 0) return -1;
    (void) fchmod(fd, 0664);
    for (;;) {
        if (flock(fd, LOCK_EX | LOCK_NB) == 0) return fd;
        if (errno != EWOULDBLOCK && errno != EAGAIN && errno != EACCES) { close(fd); return -2; }
        struct timespec ts = { 0, 100000000L };
        nanosleep(&ts, NULL);
    }
#endif
}

void lg_lock_release(int64_t fd) {
#if defined(_WIN32)
    OVERLAPPED ov = {0};
    UnlockFileEx((HANDLE) _get_osfhandle((int) fd), 0, 1, 0, &ov);
    _close((int) fd);
#else
    flock((int) fd, LOCK_UN);
    close((int) fd);
#endif
}
