// A child process for llama-cli's server, and Ctrl+C. The child runs in a
// process group of its own, so that the console's Ctrl+C goes to the CLI
// alone, and (on Windows) in a job that ends it when the CLI ends.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>

typedef struct { char * data; int64_t len; } lg_buf;            // a u8[:]
typedef struct { const char * data; int64_t len; } lg_text;     // a const u8[:]

static volatile int64_t lg_interrupts = 0;

#ifdef _WIN32
#include <windows.h>
#include <io.h>

static BOOL WINAPI lg_ctrl(DWORD type) {
    if (type != CTRL_C_EVENT && type != CTRL_BREAK_EVENT) return FALSE;
    if (lg_interrupts > 0) {
        // a second Ctrl+C: out at once, the colors reset
        fputs("\033[0m\n", stdout);
        fflush(stdout);
        ExitProcess(130);
    }
    lg_interrupts++;
    return TRUE;
}

void proc_catch_interrupts(void) { SetConsoleCtrlHandler(lg_ctrl, TRUE); }

static HANDLE lg_job = NULL;

// Starts cmdline (UTF-8, one string) with its output discarded: a handle,
// or 0.
int64_t proc_spawn(lg_text cmdline) {
    int n = MultiByteToWideChar(CP_UTF8, 0, cmdline.data, (int) cmdline.len, NULL, 0);
    wchar_t * w = (wchar_t *) calloc((size_t) n + 1, sizeof(wchar_t));
    if (!w) return 0;
    MultiByteToWideChar(CP_UTF8, 0, cmdline.data, (int) cmdline.len, w, n);
    SECURITY_ATTRIBUTES sa = { sizeof sa, NULL, TRUE };
    HANDLE nul = CreateFileW(L"NUL", GENERIC_WRITE, FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0, NULL);
    STARTUPINFOW si;
    memset(&si, 0, sizeof si);
    si.cb = sizeof si;
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
    si.hStdOutput = nul;
    si.hStdError = nul;
    PROCESS_INFORMATION pi;
    BOOL ok = CreateProcessW(NULL, w, NULL, NULL, TRUE, CREATE_NEW_PROCESS_GROUP | CREATE_SUSPENDED, NULL, NULL, &si, &pi);
    free(w);
    if (nul != INVALID_HANDLE_VALUE) CloseHandle(nul);
    if (!ok) return 0;
    if (!lg_job) {
        lg_job = CreateJobObjectW(NULL, NULL);
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION info;
        memset(&info, 0, sizeof info);
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        SetInformationJobObject(lg_job, JobObjectExtendedLimitInformation, &info, sizeof info);
    }
    AssignProcessToJobObject(lg_job, pi.hProcess);
    ResumeThread(pi.hThread);
    CloseHandle(pi.hThread);
    return (int64_t) (intptr_t) pi.hProcess;
}

int64_t proc_alive(int64_t h) {
    DWORD code = 0;
    return GetExitCodeProcess((HANDLE) (intptr_t) h, &code) && code == STILL_ACTIVE ? 1 : 0;
}

void proc_kill(int64_t h) {
    TerminateProcess((HANDLE) (intptr_t) h, 1);
    WaitForSingleObject((HANDLE) (intptr_t) h, 5000);
    CloseHandle((HANDLE) (intptr_t) h);
}

// This program's path, in UTF-8: its length (0 on failure).
int64_t proc_exe_path(lg_buf out) {
    wchar_t w[4096];
    DWORD n = GetModuleFileNameW(NULL, w, 4096);
    if (n == 0 || n >= 4096) return 0;
    return WideCharToMultiByte(CP_UTF8, 0, w, (int) n, out.data, (int) out.len, NULL, NULL);
}

#else
#include <fcntl.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

static void lg_sigint(int sig) {
    (void) sig;
    if (lg_interrupts > 0) {
        const char reset[] = "\033[0m\n";
        (void) !write(1, reset, sizeof reset - 1);
        _exit(130);
    }
    lg_interrupts++;
}

void proc_catch_interrupts(void) {
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = lg_sigint;
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
}

// Starts cmdline through /bin/sh, its output discarded: the pid, or 0.
int64_t proc_spawn(lg_text cmdline) {
    char * c = (char *) malloc((size_t) cmdline.len + 1);
    if (!c) return 0;
    memcpy(c, cmdline.data, (size_t) cmdline.len);
    c[cmdline.len] = 0;
    pid_t pid = fork();
    if (pid == 0) {
        setpgid(0, 0);
        int nul = open("/dev/null", O_WRONLY);
        if (nul >= 0) { dup2(nul, 1); dup2(nul, 2); }
        execl("/bin/sh", "sh", "-c", c, (char *) NULL);
        _exit(127);
    }
    free(c);
    return pid > 0 ? (int64_t) pid : 0;
}

int64_t proc_alive(int64_t h) {
    int status;
    return waitpid((pid_t) h, &status, WNOHANG) == 0 ? 1 : 0;
}

void proc_kill(int64_t h) {
    kill((pid_t) h, SIGTERM);
    waitpid((pid_t) h, NULL, 0);
}

int64_t proc_exe_path(lg_buf out) {
    ssize_t n = readlink("/proc/self/exe", out.data, (size_t) out.len);
    return n > 0 ? (int64_t) n : 0;
}
#endif

// How many Ctrl+C came since the last take, and none from then on.
int64_t proc_take_interrupts(void) {
    int64_t n = lg_interrupts;
    lg_interrupts = 0;
    return n;
}

int64_t proc_interrupts(void) { return lg_interrupts; }

// A child server, as common_subproc and server_subproc run it: its argv
// and, when given, its environment (each NUL-ended), its stdin written, its
// stdout and stderr read without waiting.
#include "subprocess.h"

#define LG_MAX_CHILDREN 64
typedef struct {
    struct subprocess_s p;
    int used;
    int closed[2];
#ifdef _WIN32
    HANDLE out[2];
#else
    int out[2];
#endif
} lg_child;
static lg_child lg_children[LG_MAX_CHILDREN];

static char ** lg_split(lg_text t) {
    int64_t n = 0;
    for (int64_t i = 0; i < t.len; i++) if (t.data[i] == 0) n++;
    char ** v = (char **) calloc((size_t) n + 1, sizeof(char *));
    char * copy = (char *) malloc((size_t) t.len + 1);
    if (!v || !copy) return NULL;
    memcpy(copy, t.data, (size_t) t.len);
    copy[t.len] = 0;
    int64_t k = 0;
    char * s = copy;
    for (int64_t i = 0; i < t.len; i++) {
        if (copy[i] == 0) { v[k++] = s; s = copy + i + 1; }
    }
    v[k] = NULL;
    return v;
}

static void lg_free_split(char ** v) {
    if (!v) return;
    if (v[0]) free(v[0]);
    free(v);
}

// The child's number, or -1.
int64_t proc_child_spawn(lg_text args, lg_text env, lg_text cwd) {
    int64_t k = 0;
    while (k < LG_MAX_CHILDREN && lg_children[k].used) k++;
    if (k == LG_MAX_CHILDREN) return -1;
    char ** argv = lg_split(args);
    char ** envp = env.len > 0 ? lg_split(env) : NULL;
    char * dir = NULL;
    if (cwd.len > 0) {
        dir = (char *) malloc((size_t) cwd.len + 1);
        memcpy(dir, cwd.data, (size_t) cwd.len);
        dir[cwd.len] = 0;
    }
    lg_child * c = &lg_children[k];
    memset(c, 0, sizeof *c);
    int r;
    if (!envp && !dir) r = subprocess_create((const char * const *) argv, subprocess_option_no_window, &c->p);
    else r = subprocess_create_ex((const char * const *) argv, subprocess_option_no_window, (const char * const *) envp, dir, &c->p);
    lg_free_split(argv);
    lg_free_split(envp);
    free(dir);
    if (r != 0) return -1;
    FILE * f[2] = { subprocess_stdout(&c->p), subprocess_stderr(&c->p) };
    for (int i = 0; i < 2; i++) {
#ifdef _WIN32
        c->out[i] = (HANDLE) _get_osfhandle(_fileno(f[i]));
#else
        c->out[i] = fileno(f[i]);
        fcntl(c->out[i], F_SETFL, fcntl(c->out[i], F_GETFL, 0) | O_NONBLOCK);
#endif
    }
    c->used = 1;
    return k;
}

// From stdout (0) or stderr (1): the bytes read, 0 none now, -1 closed.
int64_t proc_child_read(int64_t k, int64_t stream, lg_buf buf) {
    lg_child * c = &lg_children[k];
    if (!c->used || c->closed[stream]) return -1;
#ifdef _WIN32
    DWORD avail = 0;
    if (!PeekNamedPipe(c->out[stream], NULL, 0, NULL, &avail, NULL)) { c->closed[stream] = 1; return -1; }
    if (avail == 0) return 0;
    DWORD want = avail < (DWORD) buf.len ? avail : (DWORD) buf.len;
    DWORD got = 0;
    if (!ReadFile(c->out[stream], buf.data, want, &got, NULL) || got == 0) { c->closed[stream] = 1; return -1; }
    return (int64_t) got;
#else
    for (;;) {
        ssize_t r = read(c->out[stream], buf.data, (size_t) buf.len);
        if (r > 0) return (int64_t) r;
        if (r == 0) { c->closed[stream] = 1; return -1; }
        if (errno == EINTR) continue;
        if (errno == EAGAIN || errno == EWOULDBLOCK) return 0;
        c->closed[stream] = 1;
        return -1;
    }
#endif
}

// A line to the child's stdin: false if it is not there.
int64_t proc_child_write(int64_t k, lg_text s) {
    lg_child * c = &lg_children[k];
    FILE * f = c->used ? c->p.stdin_file : NULL;
    if (!f) return 0;
    if (fwrite(s.data, 1, (size_t) s.len, f) != (size_t) s.len) return 0;
    return fflush(f) == 0 ? 1 : 0;
}

void proc_child_close_stdin(int64_t k) {
    lg_child * c = &lg_children[k];
    if (c->used && c->p.stdin_file) { fclose(c->p.stdin_file); c->p.stdin_file = NULL; }
}

int64_t proc_child_alive(int64_t k) { return lg_children[k].used && subprocess_alive(&lg_children[k].p) ? 1 : 0; }

void proc_child_terminate(int64_t k) { if (lg_children[k].used) subprocess_terminate(&lg_children[k].p); }

// Waits for it to end: its exit code; the number free again.
int64_t proc_child_join(int64_t k) {
    lg_child * c = &lg_children[k];
    if (!c->used) return -1;
    int code = -1;
    subprocess_join(&c->p, &code);
    subprocess_destroy(&c->p);
    c->used = 0;
    return code;
}

// This process's environment, each NAME=VALUE NUL-ended (get_environment).
int64_t proc_environment(lg_buf out) {
    int64_t n = 0;
#ifdef _WIN32
    LPWCH block = GetEnvironmentStringsW();
    if (!block) return 0;
    for (LPWCH e = block; *e; e += wcslen(e) + 1) {
        int m = WideCharToMultiByte(CP_UTF8, 0, e, -1, NULL, 0, NULL, NULL);
        if (out.data && n + m <= out.len) WideCharToMultiByte(CP_UTF8, 0, e, -1, out.data + n, m, NULL, NULL);
        n += m;
    }
    FreeEnvironmentStringsW(block);
#else
    extern char ** environ;
    for (char ** e = environ; e && *e; e++) {
        int64_t m = (int64_t) strlen(*e) + 1;
        if (out.data && n + m <= out.len) memcpy(out.data + n, *e, (size_t) m);
        n += m;
    }
#endif
    return n;
}

// server_reserve_stdout: stdout kept for the commands to the router, and
// everything else written to stdout sent to stderr; 0 if it can't.
static FILE * lg_cmd_out = NULL;
int64_t proc_reserve_stdout(void) {
    fflush(stdout);
#ifdef _WIN32
    int fd = _dup(_fileno(stdout));
    if (fd < 0) return 0;
    SetHandleInformation((HANDLE) _get_osfhandle(fd), HANDLE_FLAG_INHERIT, 0);
    _dup2(_fileno(stderr), _fileno(stdout));
    SetStdHandle(STD_OUTPUT_HANDLE, GetStdHandle(STD_ERROR_HANDLE));
    lg_cmd_out = _fdopen(fd, "w");
#else
    int fd = fcntl(fileno(stdout), F_DUPFD_CLOEXEC, 0);
    if (fd < 0) return 0;
    dup2(fileno(stderr), fileno(stdout));
    lg_cmd_out = fdopen(fd, "w");
#endif
    return lg_cmd_out ? 1 : 0;
}

// A line to the router (notify_to_router).
// The router's pipe, as a FILE *, for the C that writes to it itself (the downloads' progress).
uint64_t proc_cmd_file(void) { return (uint64_t) (uintptr_t) lg_cmd_out; }

void proc_cmd_write(lg_text s) {
    if (!lg_cmd_out) return;
    fwrite(s.data, 1, (size_t) s.len, lg_cmd_out);
    fflush(lg_cmd_out);
}

// Flags a thread sets when it is done, for the thread that started it to
// see without waiting (the router's proxies).
#define LG_MAX_FLAGS 4096
static volatile int64_t lg_flag_state[LG_MAX_FLAGS];  // 0 free, 1 at work, 2 done
int64_t proc_flag_new(void) {
    for (int64_t k = 0; k < LG_MAX_FLAGS; k++) {
        if (lg_flag_state[k] == 0) { lg_flag_state[k] = 1; return k; }
    }
    return -1;
}
void proc_flag_done(int64_t k) { if (k >= 0 && k < LG_MAX_FLAGS) lg_flag_state[k] = 2; }
int64_t proc_flag_is_done(int64_t k) { return k >= 0 && k < LG_MAX_FLAGS && lg_flag_state[k] == 2 ? 1 : 0; }
void proc_flag_free(int64_t k) { if (k >= 0 && k < LG_MAX_FLAGS) lg_flag_state[k] = 0; }
