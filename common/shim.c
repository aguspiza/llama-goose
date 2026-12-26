// The C behind common/: the libc formatting, parsing and time functions
// llama.cpp's Jinja engine calls, so that numbers and dates come out the
// same, and whether a stream is a terminal (for the console's colors).
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _WIN32
#include <io.h>
#define lg_isatty _isatty
#else
#include <unistd.h>
#define lg_isatty isatty
#endif

typedef struct { char * data; int64_t len; } lg_buf;            // a u8[:]
typedef struct { const char * data; int64_t len; } lg_text;     // a const u8[:]

// Whether file descriptor fd (1 stdout, 2 stderr) is a terminal.
int64_t common_is_tty(int64_t fd) {
    return lg_isatty((int) fd) ? 1 : 0;
}

#ifdef _WIN32
#include <windows.h>
#include <shellapi.h>
#endif

// The program's arguments in UTF-8, each ended by a NUL, into out: how many
// bytes that takes (when more than out.len, nothing is written). llama.cpp's
// programs get them so from their manifest's UTF-8 code page; elsewhere
// argv is UTF-8 already, and this gives -1.
int64_t common_args_utf8(lg_buf out) {
#ifdef _WIN32
    int n = 0;
    LPWSTR * w = CommandLineToArgvW(GetCommandLineW(), &n);
    if (!w) return -1;
    int64_t len = 0;
    for (int i = 0; i < n; i++) {
        len += WideCharToMultiByte(CP_UTF8, 0, w[i], -1, NULL, 0, NULL, NULL);
    }
    if (len <= out.len) {
        int64_t at = 0;
        for (int i = 0; i < n; i++) {
            at += WideCharToMultiByte(CP_UTF8, 0, w[i], -1, out.data + at, (int) (out.len - at), NULL, NULL);
        }
    }
    LocalFree(w);
    return len;
#else
    (void) out;
    return -1;
#endif
}

// tokenize's write_utf8_cstr_to_stdout on Windows: s written to the console
// as UTF-16 when stdout is one: 1. 0 when it is not (or not on Windows): the
// caller writes s as it is, as printf does. 2 when s is not UTF-8 (nothing
// written), 3 when the conversion failed otherwise.
int64_t common_write_console_utf8(lg_text s) {
#ifdef _WIN32
    HANDLE h = GetStdHandle(STD_OUTPUT_HANDLE);
    DWORD mode = 0;
    if (h == INVALID_HANDLE_VALUE || !GetConsoleMode(h, &mode)) return 0;
    if (s.len == 0) return 1;
    int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data, (int) s.len, NULL, 0);
    if (n == 0) return GetLastError() == ERROR_NO_UNICODE_TRANSLATION ? 2 : 3;
    WCHAR * w = (WCHAR *) calloc((size_t) n + 1, sizeof(*w));
    if (!w) return 3;
    MultiByteToWideChar(CP_UTF8, 0, s.data, (int) s.len, w, n);
    WriteConsoleW(h, w, (DWORD) n, NULL, NULL);
    free(w);
    return 1;
#else
    (void) s;
    return 0;
#endif
}

// s with a terminating NUL, in buf (cut at its size).
static const char * lg_cstr(lg_text s, char * buf, size_t size) {
    size_t n = (size_t) s.len < size - 1 ? (size_t) s.len : size - 1;
    memcpy(buf, s.data, n);
    buf[n] = 0;
    return buf;
}

// snprintf(out, "%*.*f", width, prec, v), a printf %W.Pf: the length.
int64_t common_fmt_f(lg_buf out, int64_t width, int64_t prec, double v) {
    return snprintf(out.data, (size_t) out.len, "%*.*f", (int) width, (int) prec, v);
}

// snprintf(out, "%.*e", prec, v): the length.
int64_t jinja_fmt_exp(lg_buf out, int64_t prec, double v) {
    return snprintf(out.data, (size_t) out.len, "%.*e", (int) prec, v);
}

// strtod of s, and how many bytes it read: -1 when out of range (ERANGE),
// where std::stod throws.
double jinja_strtod(lg_text s, int64_t * used) {
    char buf[512];
    const char * c = lg_cstr(s, buf, sizeof buf);
    char * end = NULL;
    errno = 0;
    double v = strtod(c, &end);
    *used = errno == ERANGE ? -1 : end - c;
    return v;
}

// strtol(s, base) as std::stoi reads it: the value, and false when nothing
// was read or it does not fit an int.
int64_t jinja_stoi(lg_text s, int64_t base, int64_t * ok) {
    char buf[512];
    const char * c = lg_cstr(s, buf, sizeof buf);
    char * end = NULL;
    long long v = strtoll(c, &end, (int) base);
    *ok = end != c && v >= -2147483648LL && v <= 2147483647LL;
    return v;
}

// std::stoll(s, &pos, base): the value, and in used how many bytes it read,
// or -1 where stoll throws (nothing read, or out of range).
int64_t jinja_stoll(lg_text s, int64_t base, int64_t * used) {
    char buf[512];
    const char * c = lg_cstr(s, buf, sizeof buf);
    char * end = NULL;
    errno = 0;
    long long v = strtoll(c, &end, (int) base);
    *used = (end == c || errno == ERANGE) ? -1 : end - c;
    return v;
}

int64_t jinja_time(void) {
    return (int64_t) time(NULL);
}

// strftime(out, fmt, localtime(t)): the length, 0 when it does not fit.
int64_t jinja_strftime(lg_buf out, lg_text fmt, int64_t t) {
    char f[512];
    time_t tt = (time_t) t;
    return (int64_t) strftime(out.data, (size_t) out.len, lg_cstr(fmt, f, sizeof f), localtime(&tt));
}

// strftime(out, fmt, gmtime(t)): the length, 0 when it does not fit or the C
// library does not know a conversion (msvcrt's has no %F).
int64_t common_strftime_utc(lg_buf out, lg_text fmt, int64_t t) {
    char f[512];
    time_t tt = (time_t) t;
    if (out.len > 0) out.data[0] = 0;
    return (int64_t) strftime(out.data, (size_t) out.len, lg_cstr(fmt, f, sizeof f), gmtime(&tt));
}

// snprintf(out, "%g", v), as an ostream writes a double: the length.
int64_t common_fmt_g(lg_buf out, double v) {
    return snprintf(out.data, (size_t) out.len, "%g", v);
}

// Up to out.len bytes of path from offset into out: the number read, -1 when it cannot be opened.
int64_t common_file_read_at(lg_text path, int64_t offset, lg_buf out) {
    char buf[4096];
    FILE * f = fopen(lg_cstr(path, buf, sizeof buf), "rb");
    if (!f) return -1;
#ifdef _WIN32
    int ok = _fseeki64(f, offset, SEEK_SET) == 0;
#else
    int ok = fseeko(f, (off_t) offset, SEEK_SET) == 0;
#endif
    int64_t n = ok ? (int64_t) fread(out.data, 1, (size_t) out.len, f) : 0;
    fclose(f);
    return n;
}

// std::atol (a long: 32 bits on Windows) and std::atof of s.
int64_t arg_atol(lg_text s) { char buf[512]; return (int64_t) atol(lg_cstr(s, buf, sizeof buf)); }
double arg_atof(lg_text s) { char buf[512]; return atof(lg_cstr(s, buf, sizeof buf)); }

// strtof(s) as std::stof reads it: the value, and in used how much was read,
// -1 when it is out of range (errno ERANGE).
float arg_stof(lg_text s, int64_t * used) {
    char buf[512];
    const char * c = lg_cstr(s, buf, sizeof buf);
    char * end = NULL;
    errno = 0;
    float v = strtof(c, &end);
    *used = errno == ERANGE ? -1 : end - c;
    return v;
}

// strtoul(s, 10) as std::stoul reads it (unsigned long: 32 bits on Windows).
uint64_t arg_stoul(lg_text s, int64_t * used) {
    char buf[512];
    const char * c = lg_cstr(s, buf, sizeof buf);
    char * end = NULL;
    errno = 0;
    unsigned long v = strtoul(c, &end, 10);
    *used = errno == ERANGE ? -1 : end - c;
    return (uint64_t) v;
}

// std::thread::hardware_concurrency()
#ifdef _WIN32
#include <windows.h>
int64_t arg_hardware_concurrency(void) {
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    return (int64_t) si.dwNumberOfProcessors;
}
int64_t arg_dir_sep(void) { return '\\'; }
#else
#include <unistd.h>
int64_t arg_hardware_concurrency(void) { return (int64_t) sysconf(_SC_NPROCESSORS_ONLN); }
int64_t arg_dir_sep(void) { return '/'; }
#endif

// std::stoull's strtoull: the characters used, -1 when out of range.
uint64_t arg_stoull(lg_text s, int64_t * used) {
    char buf[512];
    const char * c = lg_cstr(s, buf, sizeof buf);
    char * end = NULL;
    errno = 0;
    unsigned long long v = strtoull(c, &end, 10);
    *used = errno == ERANGE ? -1 : end - c;
    return (uint64_t) v;
}

// set_process_priority (prio: a ggml_sched_priority, not normal): 0, or the
// error, its text into msg on POSIX (the warning it writes is the caller's)
#ifdef _WIN32
int64_t arg_set_process_priority(int prio, lg_text msg) {
    DWORD p = NORMAL_PRIORITY_CLASS;
    switch (prio) {
        case -1: p = BELOW_NORMAL_PRIORITY_CLASS; break;
        case 0:  p = NORMAL_PRIORITY_CLASS;       break;
        case 1:  p = ABOVE_NORMAL_PRIORITY_CLASS; break;
        case 2:  p = HIGH_PRIORITY_CLASS;         break;
        case 3:  p = REALTIME_PRIORITY_CLASS;     break;
    }
    (void) msg;
    return SetPriorityClass(GetCurrentProcess(), p) ? 0 : (int64_t) GetLastError();
}
#else
#include <sys/resource.h>
int64_t arg_set_process_priority(int prio, lg_text msg) {
    int p = 0;
    switch (prio) {
        case -1: p = 5;   break;
        case 0:  p = 0;   break;
        case 1:  p = -5;  break;
        case 2:  p = -10; break;
        case 3:  p = -20; break;
    }
    if (setpriority(PRIO_PROCESS, 0, p) == 0) { return 0; }
    snprintf((char *) msg.data, (size_t) msg.len, "%s", strerror(errno));
    return errno;
}
#endif

// std::filesystem's preferred separator: what joining a directory and a name puts between them.
int64_t lg_path_sep(void) {
#ifdef _WIN32
    return '\\';
#else
    return '/';
#endif
}
