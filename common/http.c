// The C behind common/download: HTTP(S) requests through libcurl, which is
// loaded when the first request is made (so the programs run without it
// when they download nothing), the size of a file, and a symbolic link.
// libcurl's API is declared here, with its stable option numbers, so that
// building needs no curl headers.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
#include <io.h>
#define http_isatty _isatty
#else
#include <dlfcn.h>
#include <time.h>
#include <unistd.h>
#include <sys/stat.h>
#define http_isatty isatty
#endif

typedef struct { char * data; int64_t len; } http_buf;            // a u8[:]
typedef struct { const char * data; int64_t len; } http_text;     // a const u8[:]

// libcurl's API, as curl/curl.h declares it
struct curl_slist;
typedef int (*curl_global_init_fn)(long);
typedef void * (*curl_easy_init_fn)(void);
typedef int (*curl_easy_setopt_fn)(void *, int, ...);
typedef int (*curl_easy_perform_fn)(void *);
typedef int (*curl_easy_getinfo_fn)(void *, int, ...);
typedef void (*curl_easy_cleanup_fn)(void *);
typedef const char * (*curl_easy_strerror_fn)(int);
typedef struct curl_slist * (*curl_slist_append_fn)(struct curl_slist *, const char *);
typedef void (*curl_slist_free_all_fn)(struct curl_slist *);

enum {
    CURLOPT_WRITEDATA         = 10001,
    CURLOPT_URL               = 10002,
    CURLOPT_ERRORBUFFER       = 10010,
    CURLOPT_WRITEFUNCTION     = 20011,
    CURLOPT_HTTPHEADER        = 10023,
    CURLOPT_HEADERDATA        = 10029,
    CURLOPT_NOPROGRESS        = 43,
    CURLOPT_NOBODY            = 44,
    CURLOPT_FOLLOWLOCATION    = 52,
    CURLOPT_LOW_SPEED_LIMIT   = 19,
    CURLOPT_LOW_SPEED_TIME    = 20,
    CURLOPT_RESOLVE           = 10203,
    CURLOPT_XFERINFODATA      = 10057,
    CURLOPT_HEADERFUNCTION    = 20079,
    CURLOPT_RESUME_FROM_LARGE = 30116,
    CURLOPT_SSL_OPTIONS       = 216,
    CURLOPT_XFERINFOFUNCTION  = 20219,
    CURLINFO_RESPONSE_CODE    = 0x200000 + 2,
    CURLSSLOPT_NATIVE_CA      = 1 << 4,
    CURL_GLOBAL_DEFAULT       = 3,
    CURL_ERROR_SIZE           = 256,
};

static struct {
    int tried, ok;
    curl_easy_init_fn easy_init;
    curl_easy_setopt_fn easy_setopt;
    curl_easy_perform_fn easy_perform;
    curl_easy_getinfo_fn easy_getinfo;
    curl_easy_cleanup_fn easy_cleanup;
    curl_easy_strerror_fn easy_strerror;
    curl_slist_append_fn slist_append;
    curl_slist_free_all_fn slist_free_all;
} curl;

#ifdef _WIN32
static const char * const curl_names[] = { "libcurl-4.dll", "libcurl.dll", "libcurl-x64.dll" };
static void * lib_open(const char * name) { return (void *) LoadLibraryA(name); }
static void * lib_sym(void * lib, const char * name) { return (void *) GetProcAddress((HMODULE) lib, name); }
#else
#ifdef __APPLE__
static const char * const curl_names[] = { "libcurl.4.dylib", "libcurl.dylib" };
#else
static const char * const curl_names[] = { "libcurl.so.4", "libcurl.so", "libcurl-gnutls.so.4" };
#endif
static void * lib_open(const char * name) { return dlopen(name, RTLD_NOW); }
static void * lib_sym(void * lib, const char * name) { return dlsym(lib, name); }
#endif

static int curl_load(void) {
    if (curl.tried) return curl.ok;
    curl.tried = 1;
    void * lib = NULL;
    for (size_t i = 0; i < sizeof curl_names / sizeof curl_names[0] && !lib; i++) {
        lib = lib_open(curl_names[i]);
    }
    if (!lib) return 0;
    curl_global_init_fn global_init = (curl_global_init_fn) lib_sym(lib, "curl_global_init");
    curl.easy_init = (curl_easy_init_fn) lib_sym(lib, "curl_easy_init");
    curl.easy_setopt = (curl_easy_setopt_fn) lib_sym(lib, "curl_easy_setopt");
    curl.easy_perform = (curl_easy_perform_fn) lib_sym(lib, "curl_easy_perform");
    curl.easy_getinfo = (curl_easy_getinfo_fn) lib_sym(lib, "curl_easy_getinfo");
    curl.easy_cleanup = (curl_easy_cleanup_fn) lib_sym(lib, "curl_easy_cleanup");
    curl.easy_strerror = (curl_easy_strerror_fn) lib_sym(lib, "curl_easy_strerror");
    curl.slist_append = (curl_slist_append_fn) lib_sym(lib, "curl_slist_append");
    curl.slist_free_all = (curl_slist_free_all_fn) lib_sym(lib, "curl_slist_free_all");
    if (!global_init || !curl.easy_init || !curl.easy_setopt || !curl.easy_perform || !curl.easy_getinfo ||
        !curl.easy_cleanup || !curl.easy_strerror || !curl.slist_append || !curl.slist_free_all) {
        return 0;
    }
    if (global_init(CURL_GLOBAL_DEFAULT) != 0) return 0;
    curl.ok = 1;
    return 1;
}

// The last response: its body (when not written to a file), its headers
// (those of the last response after the redirects) and the error.
static struct { char * data; size_t len, cap; } body, headers;
static char error_text[CURL_ERROR_SIZE + 64];

static int grow_append(char ** data, size_t * len, size_t * cap, const char * p, size_t n) {
    if (*len + n + 1 > *cap) {
        size_t c = *cap ? *cap : 4096;
        while (c < *len + n + 1) c *= 2;
        char * d = (char *) realloc(*data, c);
        if (!d) return 0;
        *data = d;
        *cap = c;
    }
    memcpy(*data + *len, p, n);
    *len += n;
    (*data)[*len] = 0;
    return 1;
}

static char * cstr(http_text s) {
    char * c = (char *) malloc((size_t) s.len + 1);
    if (c) {
        memcpy(c, s.data, (size_t) s.len);
        c[s.len] = 0;
    }
    return c;
}

// What a router's download child tells the router of its downloads
// (server_download_progress): each file's start and end, and its progress,
// throttled to one update every 100 ms per file (the first always passes);
// the lines of server_notify_download_progress, written to the router's
// pipe. And the router's stop, which cancels the download (is_cancelled).
// port-of: tools/server/server.cpp (server_download_progress, server_notify_download_progress)
static FILE * report_out;
static char report_prefix[64];
static volatile int report_cancel;
#define REPORT_URLS 64
static struct { char * url; int64_t last; } report_times[REPORT_URLS];
static int report_n;

static int64_t now_ms(void) {
#ifdef _WIN32
    LARGE_INTEGER f, c;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (int64_t) (c.QuadPart * 1000 / f.QuadPart);
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t) ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
#endif
}

// Reports go to file (a FILE *), each line after prefix.
void common_http_report_to(uint64_t file, http_text prefix) {
    report_out = (FILE *) (uintptr_t) file;
    size_t n = (size_t) prefix.len < sizeof report_prefix - 1 ? (size_t) prefix.len : sizeof report_prefix - 1;
    memcpy(report_prefix, prefix.data, n);
    report_prefix[n] = 0;
}
void common_http_cancel(void) { report_cancel = 1; }
int64_t common_http_cancelled(void) { return report_cancel; }

static void report_line(const char * url, int64_t downloaded, int64_t total) {
    fprintf(report_out, "%s{\"payload\":{\"downloaded\":%lld,\"total\":%lld,\"url\":\"", report_prefix,
            (long long) downloaded, (long long) total);
    for (const unsigned char * c = (const unsigned char *) url; *c; c++) {
        if (*c == '"' || *c == '\\') fprintf(report_out, "\\%c", *c);
        else if (*c < 0x20) fprintf(report_out, "\\u%04x", *c);
        else fputc(*c, report_out);
    }
    fputs("\"},\"state\":\"downloading\"}\n", report_out);
    fflush(report_out);
}

// on_start and on_done (throttled 0), on_update (1): nothing when not reporting
static void report(const char * url, int64_t downloaded, int64_t total, int throttled) {
    if (!report_out) return;
    if (throttled) {
        int64_t now = now_ms();
        int k = 0;
        while (k < report_n && strcmp(report_times[k].url, url) != 0) k++;
        if (k < report_n && now - report_times[k].last < 100) return;
        if (k == report_n && report_n < REPORT_URLS) {
            report_times[k].url = strdup(url);
            report_n++;
        }
        if (k < report_n) report_times[k].last = now;
    }
    report_line(url, downloaded, total);
}

void common_http_report(http_text url, int64_t downloaded, int64_t total, int64_t throttled) {
    char * u = cstr(url);
    if (u) report(u, downloaded, total, (int) throttled);
    free(u);
}

// The progress bar llama.cpp's downloads draw on a terminal.
// port-of: common/download.cpp (ProgressBar::on_start, on_update)
typedef struct {
    FILE * file;        // the file the body goes to, or NULL for memory
    int64_t offset;     // the bytes already there, when resuming
    int64_t step;       // the bytes since the bar was last drawn
    int bar;            // whether to draw it
    int drawn;          // whether its line was started
    int status;         // the status of the response being received
    const char * url;   // what is reported to the router (report_out)
    int64_t rstep;      // the bytes when it was last told of them
    char name[256];     // the file's name, cut at 39 characters
    size_t name_len;    // its length in characters
    int64_t max_size;   // the most bytes of a body kept in memory, 0 for no limit
} transfer;

static void bar_name(transfer * t, const char * url) {
    const char * s = strrchr(url, '/');
    s = s ? s + 1 : url;
    size_t n = strcspn(s, "?");
    if (n > sizeof t->name - 8) n = sizeof t->name - 8;
    t->name_len = 0;
    size_t i = 0;
    for (; i < n; i++) {
        if (((unsigned char) s[i] & 0xC0) != 0x80) {
            if (t->name_len++ == 39) {
                break;
            }
        }
    }
    memcpy(t->name, s, i);
    t->name[i] = 0;
    if (i < n) strcat(t->name, "\xE2\x80\xA6");     // …
}

static void bar_draw(transfer * t, int64_t downloaded, int64_t total) {
    if (!t->drawn) {
        fputs("\n", stdout);
        t->drawn = 1;
    }
    size_t bar = (55 - t->name_len) * 2;
    size_t pct = (size_t) ((100 * downloaded) / total);
    size_t pos = (size_t) ((bar * downloaded) / total);
    printf("\rDownloading %s ", t->name);
    for (size_t i = 0; i < bar; i += 2) {
        fputs(i + 1 < pos ? "\xE2\x94\x80" : (i < pos ? "\xE2\x95\xB4" : " "), stdout);    // ─ ╴
    }
    printf("%4zu%%\033[K\r", pct);
    fflush(stdout);
}

static int on_progress(void * p, int64_t dltotal, int64_t dlnow, int64_t ultotal, int64_t ulnow) {
    (void) ultotal; (void) ulnow;
    transfer * t = (transfer *) p;
    if (t->bar && dltotal > 0) {
        int64_t total = t->offset + dltotal, now = t->offset + dlnow;
        if (t->step == 0 || now - t->step >= total / 1000 || now == total) {
            bar_draw(t, now, total);
            t->step = now;
        }
    }
    // common_pull_file: the callback told every thousandth of the file (each
    // piece when its size is not known), the download stopped when cancelled
    if (report_out && t->file && dlnow > 0) {
        int64_t total = dltotal > 0 ? t->offset + dltotal : 0, now = t->offset + dlnow;
        if (now != t->rstep && (now - t->rstep >= total / 1000 || now == total)) {
            report(t->url, now, total, 1);
            t->rstep = now;
            if (report_cancel && (total == 0 || now != total)) return 1;
        }
    }
    return 0;
}

static size_t on_body(char * p, size_t size, size_t n, void * user) {
    transfer * t = (transfer *) user;
    size_t len = size * n;
    if (t->file) {
        // an error page is not part of the file
        return t->status == 200 || t->status == 206 ? fwrite(p, 1, len, t->file) : len;
    }
    // a body over max_size stops the transfer, as httplib's content receiver returning false
    if (t->max_size > 0 && (int64_t) (body.len + len) > t->max_size) return 0;
    return grow_append(&body.data, &body.len, &body.cap, p, len) ? len : 0;
}

static size_t on_header(char * p, size_t size, size_t n, void * user) {
    transfer * t = (transfer *) user;
    size_t len = size * n;
    if (len >= 5 && memcmp(p, "HTTP/", 5) == 0) {     // a new response, after a redirect
        headers.len = 0;
        const char * sp = memchr(p, ' ', len);
        t->status = sp ? atoi(sp + 1) : 0;
    }
    return grow_append(&headers.data, &headers.len, &headers.cap, p, len) ? len : 0;
}

// One request: GET, or HEAD when head is 1, to url with the extra request
// headers in header_lines ("Name: value" lines, each ended by '\n').
// The body goes to the file at path (appended to, from byte resume_from
// when that is above 0), or to memory when path is empty; a progress bar
// is drawn on a terminal when bar is 1. Gives the HTTP status, -1 when no
// response came (see common_http_error), or -2 when libcurl is missing.
static int64_t request(http_text url, http_text header_lines, int64_t head, http_text path,
                       int64_t resume_from, int64_t bar, http_text resolve, int64_t max_size, int64_t timeout);

int64_t common_http_request(http_text url, http_text header_lines, int64_t head, http_text path,
                            int64_t resume_from, int64_t bar) {
    http_text none = { "", 0 };
    return request(url, header_lines, head, path, resume_from, bar, none, 0, 0);
}

// common_remote_get_content's one hop: a GET of url into memory that
// connects to the address resolve gives ("host:port:address", the
// address checked before) and follows no redirect, the body kept to
// max_size bytes (more fails the request), and no data for timeout
// seconds failing it, as httplib's read timeout. The status, as
// common_http_request's.
int64_t common_http_get_pinned(http_text url, http_text header_lines, http_text resolve, int64_t max_size,
                               int64_t timeout) {
    http_text none = { "", 0 };
    return request(url, header_lines, 0, none, 0, 0, resolve, max_size, timeout);
}

static int64_t request(http_text url, http_text header_lines, int64_t head, http_text path,
                       int64_t resume_from, int64_t bar, http_text resolve, int64_t max_size, int64_t timeout) {
    error_text[0] = 0;
    body.len = 0;
    headers.len = 0;
    if (!curl_load()) {
        snprintf(error_text, sizeof error_text, "libcurl was not found (%s)", curl_names[0]);
        return -2;
    }
    transfer t;
    memset(&t, 0, sizeof t);
    char * u = cstr(url);
    char * fpath = path.len > 0 ? cstr(path) : NULL;
    if (fpath) {
        t.file = fopen(fpath, "ab");
        if (!t.file) {
            snprintf(error_text, sizeof error_text, "cannot open %s for writing", fpath);
            free(u);
            free(fpath);
            return -1;
        }
    }
    t.offset = resume_from > 0 ? resume_from : 0;
    t.rstep = t.offset;
    t.url = u;
    t.max_size = max_size;
    t.bar = bar && http_isatty(1);
    bar_name(&t, u);

    struct curl_slist * list = NULL;
    char * lines = cstr(header_lines);
    for (char * s = lines; s && *s;) {
        char * e = strchr(s, '\n');
        if (e) *e = 0;
        if (*s) list = curl.slist_append(list, s);
        s = e ? e + 1 : s + strlen(s);
    }

    void * h = curl.easy_init();
    char errbuf[CURL_ERROR_SIZE] = "";
    curl.easy_setopt(h, CURLOPT_URL, u);
    struct curl_slist * pin = NULL;
    char * r = NULL;
    if (resolve.len > 0) {
        r = cstr(resolve);
        pin = curl.slist_append(NULL, r);
        curl.easy_setopt(h, CURLOPT_RESOLVE, pin);
    } else {
        curl.easy_setopt(h, CURLOPT_FOLLOWLOCATION, 1L);
    }
    if (timeout > 0) {
        curl.easy_setopt(h, CURLOPT_LOW_SPEED_LIMIT, 1L);
        curl.easy_setopt(h, CURLOPT_LOW_SPEED_TIME, (long) timeout);
    }
    curl.easy_setopt(h, CURLOPT_HTTPHEADER, list);
    curl.easy_setopt(h, CURLOPT_ERRORBUFFER, errbuf);
    curl.easy_setopt(h, CURLOPT_HEADERFUNCTION, on_header);
    curl.easy_setopt(h, CURLOPT_HEADERDATA, &t);
    curl.easy_setopt(h, CURLOPT_WRITEFUNCTION, on_body);
    curl.easy_setopt(h, CURLOPT_WRITEDATA, &t);
#ifdef _WIN32
    // the system's certificate store, whichever TLS backend libcurl has
    curl.easy_setopt(h, CURLOPT_SSL_OPTIONS, (long) CURLSSLOPT_NATIVE_CA);
#endif
    if (head) curl.easy_setopt(h, CURLOPT_NOBODY, 1L);
    if (t.offset > 0) curl.easy_setopt(h, CURLOPT_RESUME_FROM_LARGE, (int64_t) t.offset);
    if (t.bar || (report_out && t.file)) {
        curl.easy_setopt(h, CURLOPT_NOPROGRESS, 0L);
        curl.easy_setopt(h, CURLOPT_XFERINFOFUNCTION, on_progress);
        curl.easy_setopt(h, CURLOPT_XFERINFODATA, &t);
    }
    int rc = curl.easy_perform(h);
    long status = -1;
    if (rc == 0) {
        curl.easy_getinfo(h, CURLINFO_RESPONSE_CODE, &status);
    } else {
        snprintf(error_text, sizeof error_text, "%s", errbuf[0] ? errbuf : curl.easy_strerror(rc));
    }
    curl.easy_cleanup(h);
    curl.slist_free_all(list);
    if (pin) curl.slist_free_all(pin);
    free(r);
    if (t.file && fclose(t.file) != 0 && rc == 0) {
        snprintf(error_text, sizeof error_text, "error writing to %s", fpath);
        status = -1;
    }
    free(lines);
    free(u);
    free(fpath);
    return status;
}

// The last response's body, into out: its length (nothing is written when
// out is too small).
int64_t common_http_body(http_buf out) {
    if ((int64_t) body.len <= out.len && body.len > 0) memcpy(out.data, body.data, body.len);
    return (int64_t) body.len;
}

// The last response's headers ("Name: value" lines), into out: their
// length (nothing is written when out is too small).
int64_t common_http_headers(http_buf out) {
    if ((int64_t) headers.len <= out.len && headers.len > 0) memcpy(out.data, headers.data, headers.len);
    return (int64_t) headers.len;
}

// What went wrong in the last request, into out (cut at its size): the length.
int64_t common_http_error(http_buf out) {
    size_t n = strlen(error_text);
    if ((int64_t) n > out.len) n = (size_t) out.len;
    memcpy(out.data, error_text, n);
    return (int64_t) n;
}

// The size of the file at path, or -1 when there is none.
int64_t common_file_size(http_text path) {
    char * p = cstr(path);
    int64_t size = -1;
    FILE * f = p ? fopen(p, "rb") : NULL;
    if (f) {
#ifdef _WIN32
        if (_fseeki64(f, 0, SEEK_END) == 0) size = _ftelli64(f);
#else
        if (fseeko(f, 0, SEEK_END) == 0) size = (int64_t) ftello(f);
#endif
        fclose(f);
    }
    free(p);
    return size;
}

// The file a symbolic link at path leads to, its full path, into out (the
// length; 0 when path is not a link), so that two links to one blob compare equal.
int64_t common_link_target(http_text path, http_buf out) {
    char * p = cstr(path);
    int64_t n = 0;
    if (p) {
#ifdef _WIN32
        DWORD attr = GetFileAttributesA(p);
        if (attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_REPARSE_POINT)) {
            HANDLE h = CreateFileA(p, 0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL, OPEN_EXISTING,
                                   FILE_FLAG_BACKUP_SEMANTICS, NULL);
            if (h != INVALID_HANDLE_VALUE) {
                char buf[4096];
                DWORD len = GetFinalPathNameByHandleA(h, buf, sizeof buf, 0);
                CloseHandle(h);
                if (len > 0 && len < sizeof buf) {
                    const char * s = strncmp(buf, "\\\\?\\", 4) == 0 ? buf + 4 : buf;
                    n = (int64_t) strlen(s);
                    if (n > out.len) n = out.len;
                    memcpy(out.data, s, (size_t) n);
                }
            }
        }
#else
        struct stat st;
        if (lstat(p, &st) == 0 && S_ISLNK(st.st_mode)) {
            char * r = realpath(p, NULL);
            if (r) {
                n = (int64_t) strlen(r);
                if (n > out.len) n = out.len;
                memcpy(out.data, r, (size_t) n);
                free(r);
            }
        }
#endif
    }
    free(p);
    return n;
}

// A symbolic link at link to target (relative to the link's directory):
// 1 when it was made.
int64_t common_symlink(http_text target, http_text link) {
    char * t = cstr(target);
    char * l = cstr(link);
    int ok = 0;
    if (t && l) {
#ifdef _WIN32
        for (char * c = t; *c; c++) if (*c == '/') *c = '\\';
        ok = CreateSymbolicLinkA(l, t, 0x2 /* SYMBOLIC_LINK_FLAG_ALLOW_UNPRIVILEGED_CREATE */) != 0;
#else
        ok = symlink(t, l) == 0;
#endif
    }
    free(t);
    free(l);
    return ok;
}
