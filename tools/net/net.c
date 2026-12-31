// TCP sockets for the server and its clients: listen, accept, connect,
// receive, send and close, on Winsock or POSIX. A socket is an int64_t,
// -1 when there is none.
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
typedef SOCKET lg_sock;
#define LG_BAD INVALID_SOCKET
#define lg_closesocket closesocket
#else
#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>
typedef int lg_sock;
#define LG_BAD (-1)
#define lg_closesocket close
#endif

typedef struct { char * data; int64_t len; } lg_buf;            // a u8[:]
typedef struct { const char * data; int64_t len; } lg_text;     // a const u8[:]

static int lg_started = 0;

static void lg_start(void) {
    if (lg_started) return;
    lg_started = 1;
#ifdef _WIN32
    WSADATA wsa;
    WSAStartup(MAKEWORD(2, 2), &wsa);
#else
    // a client that goes away mid-write must not kill the server
    signal(SIGPIPE, SIG_IGN);
#endif
}

static void lg_cstr(lg_text s, char * buf, size_t size) {
    size_t n = (size_t) s.len < size - 1 ? (size_t) s.len : size - 1;
    memcpy(buf, s.data, n);
    buf[n] = 0;
}

// A socket listening on host:port, or -1.
int64_t lg_net_listen(lg_text host, int64_t port) {
    lg_start();
    char h[256], p[16];
    lg_cstr(host, h, sizeof h);
    snprintf(p, sizeof p, "%d", (int) port);
    struct addrinfo hints, * res = NULL;
    memset(&hints, 0, sizeof hints);
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;
    if (getaddrinfo(h, p, &hints, &res) != 0) return -1;
    lg_sock s = LG_BAD;
    for (struct addrinfo * a = res; a; a = a->ai_next) {
        s = socket(a->ai_family, a->ai_socktype, a->ai_protocol);
        if (s == LG_BAD) continue;
#ifdef _WIN32
        // another server on the same port must make this one fail
        BOOL excl = TRUE;
        setsockopt(s, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, (const char *) &excl, sizeof excl);
#else
        int yes = 1;
        setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof yes);
#endif
        if (bind(s, a->ai_addr, (int) a->ai_addrlen) == 0 && listen(s, 64) == 0) break;
        lg_closesocket(s);
        s = LG_BAD;
    }
    freeaddrinfo(res);
    return s == LG_BAD ? -1 : (int64_t) s;
}

// The port a listening socket got (for port 0), or -1.
int64_t lg_net_port(int64_t fd) {
    struct sockaddr_storage a;
    socklen_t len = sizeof a;
    if (getsockname((lg_sock) fd, (struct sockaddr *) &a, &len) != 0) return -1;
    if (a.ss_family == AF_INET) return ntohs(((struct sockaddr_in *) &a)->sin_port);
    if (a.ss_family == AF_INET6) return ntohs(((struct sockaddr_in6 *) &a)->sin6_port);
    return -1;
}

static void lg_nodelay(lg_sock s) {
    int yes = 1;
    setsockopt(s, IPPROTO_TCP, TCP_NODELAY, (const char *) &yes, sizeof yes);
}

// The next connection on a listening socket, or -1.
int64_t lg_net_accept(int64_t fd) {
    lg_sock s = accept((lg_sock) fd, NULL, NULL);
    if (s == LG_BAD) return -1;
    lg_nodelay(s);
    return (int64_t) s;
}

// A connection to host:port, or -1.
int64_t lg_net_connect(lg_text host, int64_t port) {
    lg_start();
    char h[256], p[16];
    lg_cstr(host, h, sizeof h);
    snprintf(p, sizeof p, "%d", (int) port);
    struct addrinfo hints, * res = NULL;
    memset(&hints, 0, sizeof hints);
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    if (getaddrinfo(h, p, &hints, &res) != 0) return -1;
    lg_sock s = LG_BAD;
    for (struct addrinfo * a = res; a; a = a->ai_next) {
        s = socket(a->ai_family, a->ai_socktype, a->ai_protocol);
        if (s == LG_BAD) continue;
        if (connect(s, a->ai_addr, (int) a->ai_addrlen) == 0) break;
        lg_closesocket(s);
        s = LG_BAD;
    }
    freeaddrinfo(res);
    if (s == LG_BAD) return -1;
    lg_nodelay(s);
    return (int64_t) s;
}

// Up to buf.len bytes into buf: how many, 0 at the end, -1 on an error.
int64_t lg_net_recv(int64_t fd, lg_buf buf) {
    int n = recv((lg_sock) fd, buf.data, (int) (buf.len > 1 << 30 ? 1 << 30 : buf.len), 0);
    return n < 0 ? -1 : n;
}

// All of data: 0, or -1 when the connection is gone.
int64_t lg_net_send(int64_t fd, lg_text data) {
    int64_t at = 0;
    while (at < data.len) {
        int64_t left = data.len - at;
#ifdef MSG_NOSIGNAL
        int n = send((lg_sock) fd, data.data + at, (int) (left > 1 << 30 ? 1 << 30 : left), MSG_NOSIGNAL);
#else
        int n = send((lg_sock) fd, data.data + at, (int) (left > 1 << 30 ? 1 << 30 : left), 0);
#endif
        if (n <= 0) return -1;
        at += n;
    }
    return 0;
}

// Whether the peer has closed the connection (or sent more), without
// waiting: 1 when the socket is readable, 0 when not.
int64_t lg_net_readable(int64_t fd) {
    fd_set set;
    FD_ZERO(&set);
    FD_SET((lg_sock) fd, &set);
    struct timeval tv = { 0, 0 };
    return select((int) fd + 1, &set, NULL, NULL, &tv) > 0 ? 1 : 0;
}

typedef struct { const int64_t * data; int64_t len; } lg_fds;    // a const i64[:]

// Waits up to timeout_ms for one of fds to be readable (a listening socket:
// to have a connection): its index, or -1.
int64_t lg_net_wait(lg_fds fds, int64_t timeout_ms) {
    fd_set set;
    FD_ZERO(&set);
    int64_t top = 0;
    for (int64_t i = 0; i < fds.len && i < FD_SETSIZE; i++) {
        FD_SET((lg_sock) fds.data[i], &set);
        if (fds.data[i] > top) top = fds.data[i];
    }
    struct timeval tv = { (long) (timeout_ms / 1000), (long) (timeout_ms % 1000) * 1000 };
    if (select((int) top + 1, &set, NULL, NULL, &tv) <= 0) return -1;
    for (int64_t i = 0; i < fds.len && i < FD_SETSIZE; i++) {
        if (FD_ISSET((lg_sock) fds.data[i], &set)) return i;
    }
    return -1;
}

void lg_net_close(int64_t fd) {
    if (fd < 0) return;
#ifdef _WIN32
    shutdown((lg_sock) fd, SD_SEND);
#else
    shutdown((lg_sock) fd, SHUT_WR);
#endif
    lg_closesocket((lg_sock) fd);
}

// Whether the server is ready (its model loaded): set by the thread that
// loads it, read by the threads that answer /health.
static volatile int64_t lg_ready = 0;

void lg_net_set_ready(void) { __atomic_store_n(&lg_ready, 1, __ATOMIC_RELEASE); }

int64_t lg_net_ready(void) { return __atomic_load_n(&lg_ready, __ATOMIC_ACQUIRE); }

// The addresses host resolves to, as httplib's hosted_at gives them
// (numeric, one a line), into out: their length, 0 when it resolves to
// none (nothing is written when out is too small).
int64_t lg_net_resolve(lg_text host, lg_buf out) {
    lg_start();
    char h[256];
    lg_cstr(host, h, sizeof h);
    struct addrinfo hints, * res = NULL;
    memset(&hints, 0, sizeof hints);
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    if (getaddrinfo(h, NULL, &hints, &res) != 0) return 0;
    char text[4096];
    size_t n = 0;
    for (struct addrinfo * a = res; a; a = a->ai_next) {
        char ip[NI_MAXHOST];
        if (getnameinfo(a->ai_addr, (socklen_t) a->ai_addrlen, ip, sizeof ip, NULL, 0, NI_NUMERICHOST) != 0) continue;
        size_t len = strlen(ip);
        if (n + len + 1 > sizeof text) break;
        memcpy(text + n, ip, len);
        text[n + len] = '\n';
        n += len + 1;
    }
    freeaddrinfo(res);
    if ((int64_t) n <= out.len) memcpy(out.data, text, n);
    return (int64_t) n;
}

// server-common.cpp's ipv4_is_public
static int lg_ipv4_is_public(const unsigned char * b) {
    return !(b[0] == 0 || b[0] == 10 || b[0] == 127 || b[0] >= 224 // this network, private, loopback, multicast, reserved
        || (b[0] == 100 && (b[1] & 0xc0) == 64)                    // 100.64.0.0/10 CGNAT
        || (b[0] == 169 && b[1] == 254)                            // link-local, cloud metadata
        || (b[0] == 172 && (b[1] & 0xf0) == 16)                    // 172.16.0.0/12
        || (b[0] == 192 && b[1] == 168)                            // 192.168.0.0/16
        || (b[0] == 192 && b[1] == 0 && b[2] == 0)                 // 192.0.0.0/24
        || (b[0] == 198 && (b[1] & 0xfe) == 18));                  // 198.18.0.0/15
}

// Whether addr (numeric) is a public address: server_addr_is_public.
int64_t lg_net_addr_is_public(lg_text addr) {
    char a[NI_MAXHOST];
    lg_cstr(addr, a, sizeof a);
    unsigned char b[16];
    if (inet_pton(AF_INET, a, b) == 1) {
        return lg_ipv4_is_public(b);
    }
    if (inet_pton(AF_INET6, a, b) != 1) {
        return 0; // e.g. scoped address "fe80::1%eth0"
    }
    static const unsigned char v4_mapped[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff};
    static const unsigned char nat64[12]     = {0, 0x64, 0xff, 0x9b, 0, 0, 0, 0, 0, 0, 0, 0};
    static const unsigned char zero[12]      = {0};
    if (memcmp(b, v4_mapped, 12) == 0 || memcmp(b, nat64, 12) == 0) {
        return lg_ipv4_is_public(b + 12);
    }
    return memcmp(b, zero, 12) != 0                 // ::/96: unspecified, loopback, IPv4-compatible
        && (b[0] & 0xfe) != 0xfc                    // fc00::/7 unique local
        && !(b[0] == 0xfe && (b[1] & 0x80) == 0x80) // fe80::/10 link-local, fec0::/10 site-local
        && b[0] != 0xff;                            // multicast
}
