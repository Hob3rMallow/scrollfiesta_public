#include "orch_http.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
#else
/* POSIX sockets under Winsock's names (the toolchain port, 2026-10-13) */
#include <arpa/inet.h>
#include <cerrno>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
typedef int SOCKET;
#define INVALID_SOCKET (-1)
#define SD_SEND SHUT_WR
static int closesocket(SOCKET s) { return close(s); }
#endif

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>

namespace orch {

static const size_t kMaxHeader = 64 * 1024;
static const size_t kMaxBody = 64u * 1024 * 1024;

#ifdef _WIN32
static const int kSendFlags = 0;
#else
static const int kSendFlags = MSG_NOSIGNAL;     /* a peer gone mid-reply is an error here, never a SIGPIPE */
#endif

int http_init()
{
#ifdef _WIN32
    static std::atomic<int> done{0};
    if (done.load()) return 0;
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) return -1;
    done = 1;
#endif
    return 0;
}

/* recv, retried when a signal interrupts it */
static int recv_some(SOCKET s, char *buf, size_t n)
{
    for (;;) {
        int k = (int)recv(s, buf, (int)n, 0);
#ifndef _WIN32
        if (k < 0 && errno == EINTR) continue;
#endif
        return k;
    }
}

static SOCKET new_socket()
{
#ifdef _WIN32
    return socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
#else
    return socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, IPPROTO_TCP);   /* never inherited by a job */
#endif
}

static void set_timeouts(SOCKET s, int timeout_ms)
{
#ifdef _WIN32
    DWORD tmo = (DWORD)timeout_ms;
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, (const char *)&tmo, sizeof tmo);
    setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, (const char *)&tmo, sizeof tmo);
#else
    struct timeval tv;
    tv.tv_sec = timeout_ms / 1000;
    tv.tv_usec = (timeout_ms % 1000) * 1000;
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
#endif
}

std::string url_decode(const std::string &s)
{
    std::string out;
    for (size_t i = 0; i < s.size(); i++) {
        char c = s[i];
        if (c == '+') out += ' ';
        else if (c == '%' && i + 2 < s.size() && isxdigit((unsigned char)s[i + 1]) && isxdigit((unsigned char)s[i + 2])) {
            out += (char)std::strtol(s.substr(i + 1, 2).c_str(), nullptr, 16);
            i += 2;
        } else out += c;
    }
    return out;
}

std::string url_encode(const std::string &s)
{
    std::string out;
    for (unsigned char c : s) {
        if (isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') out += (char)c;
        else { char buf[4]; std::snprintf(buf, sizeof buf, "%%%02X", c); out += buf; }
    }
    return out;
}

static const char *reason(int status)
{
    switch (status) {
    case 200: return "OK";
    case 201: return "Created";
    case 400: return "Bad Request";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 409: return "Conflict";
    case 413: return "Payload Too Large";
    case 500: return "Internal Server Error";
    case 503: return "Service Unavailable";
    default: return "Status";
    }
}

static bool send_all(SOCKET s, const char *p, size_t n)
{
    while (n) {
        int k = (int)send(s, p, (int)(n > (1u << 30) ? (1u << 30) : n), kSendFlags);
#ifndef _WIN32
        if (k < 0 && errno == EINTR) continue;
#endif
        if (k <= 0) return false;
        p += k; n -= (size_t)k;
    }
    return true;
}

static void respond(SOCKET s, const HttpResponse &r)
{
    char head[512];
    int n = std::snprintf(head, sizeof head,
                          "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\nConnection: close\r\n"
                          "Access-Control-Allow-Origin: *\r\nCache-Control: no-store\r\n",
                          r.status, reason(r.status), r.content_type.c_str(), r.body.size());
    if (n <= 0 || (size_t)n >= sizeof head) return;
    std::string all(head, (size_t)n);
    all += r.headers;
    all += "\r\n";
    if (send_all(s, all.data(), all.size())) send_all(s, r.body.data(), r.body.size());
}

static void serve_one(SOCKET s, HttpHandler handler)
{
    std::string buf;
    char chunk[16384];
    size_t header_end = std::string::npos;
    while (header_end == std::string::npos) {
        int k = recv_some(s, chunk, sizeof chunk);
        if (k <= 0) { closesocket(s); return; }
        buf.append(chunk, (size_t)k);
        header_end = buf.find("\r\n\r\n");
        if (header_end == std::string::npos && buf.size() > kMaxHeader) {
            HttpResponse r; r.status = 413; r.body = "{\"error\":\"header too large\"}";
            respond(s, r); closesocket(s); return;
        }
    }
    HttpRequest req;
    std::string head = buf.substr(0, header_end);
    size_t line_end = head.find("\r\n");
    std::string line = head.substr(0, line_end);
    size_t sp1 = line.find(' '), sp2 = line.find(' ', sp1 == std::string::npos ? 0 : sp1 + 1);
    if (sp1 == std::string::npos || sp2 == std::string::npos) {
        HttpResponse r; r.status = 400; r.body = "{\"error\":\"bad request line\"}";
        respond(s, r); closesocket(s); return;
    }
    req.method = line.substr(0, sp1);
    std::string target = line.substr(sp1 + 1, sp2 - sp1 - 1);
    size_t q = target.find('?');
    req.path = url_decode(target.substr(0, q));
    if (q != std::string::npos) {
        req.query = target.substr(q + 1);
        size_t pos = 0;
        while (pos <= req.query.size()) {
            size_t amp = req.query.find('&', pos);
            std::string kv = req.query.substr(pos, amp == std::string::npos ? std::string::npos : amp - pos);
            size_t eq = kv.find('=');
            if (!kv.empty()) req.params[url_decode(kv.substr(0, eq))] = eq == std::string::npos ? "" : url_decode(kv.substr(eq + 1));
            if (amp == std::string::npos) break;
            pos = amp + 1;
        }
    }
    size_t content_length = 0;
    size_t pos = line_end == std::string::npos ? head.size() : line_end + 2;
    while (pos < head.size()) {
        size_t e = head.find("\r\n", pos);
        std::string h = head.substr(pos, e == std::string::npos ? std::string::npos : e - pos);
        size_t colon = h.find(':');
        if (colon != std::string::npos) {
            std::string name = h.substr(0, colon);
            for (auto &c : name) c = (char)tolower((unsigned char)c);
            if (name == "content-length") content_length = (size_t)std::strtoull(h.substr(colon + 1).c_str(), nullptr, 10);
        }
        if (e == std::string::npos) break;
        pos = e + 2;
    }
    if (content_length > kMaxBody) {
        HttpResponse r; r.status = 413; r.body = "{\"error\":\"body too large\"}";
        respond(s, r); closesocket(s); return;
    }
    req.body = buf.substr(header_end + 4);
    while (req.body.size() < content_length) {
        int k = recv_some(s, chunk, sizeof chunk);
        if (k <= 0) break;
        req.body.append(chunk, (size_t)k);
    }
    if (req.body.size() > content_length) req.body.resize(content_length);
    HttpResponse r;
    try {
        r = handler(req);
    } catch (...) {
        r.status = 500; r.body = "{\"error\":\"handler exception\"}";
    }
    respond(s, r);
    shutdown(s, SD_SEND);
    closesocket(s);
}

int HttpServer::listen(uint16_t port)
{
    if (http_init()) return -1;
    SOCKET s = new_socket();
    if (s == INVALID_SOCKET) return -1;
#ifdef _WIN32
    BOOL exclusive = TRUE;
    setsockopt(s, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, (const char *)&exclusive, sizeof exclusive);
#else
    /* the previous instance's closed connections (TIME_WAIT) do not hold the port; a live listener still does */
    int reuse = 1;
    setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof reuse);
#endif
    sockaddr_in addr;
    std::memset(&addr, 0, sizeof addr);
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (bind(s, (sockaddr *)&addr, sizeof addr) != 0 || ::listen(s, SOMAXCONN) != 0) { closesocket(s); return -1; }
    sock_ = (uintptr_t)s;
    running_ = true;
    return 0;
}

void HttpServer::serve(HttpHandler handler)
{
    if (!running_) return;
    SOCKET s = (SOCKET)sock_;
    std::thread([s, handler]() {
        for (;;) {
#ifdef _WIN32
            SOCKET c = accept(s, nullptr, nullptr);
#else
            SOCKET c = accept4(s, nullptr, nullptr, SOCK_CLOEXEC);
            if (c == INVALID_SOCKET && (errno == EINTR || errno == ECONNABORTED)) continue;
            if (c == INVALID_SOCKET && (errno == EMFILE || errno == ENFILE)) {     /* out of descriptors: wait, never stop */
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                continue;
            }
#endif
            if (c == INVALID_SOCKET) break;
            std::thread(serve_one, c, handler).detach();
        }
    }).detach();
}

int HttpServer::start(uint16_t port, HttpHandler handler)
{
    if (listen(port)) return -1;
    serve(handler);
    return 0;
}

void HttpServer::stop()
{
    if (!running_) return;
    running_ = false;
#ifndef _WIN32
    shutdown((SOCKET)sock_, SHUT_RDWR);       /* wakes the thread blocked in accept(): on Linux a close alone does not */
#endif
    closesocket((SOCKET)sock_);
    sock_ = ~(uintptr_t)0;
}

int http_call(const std::string &method, uint16_t port, const std::string &path, const std::string &body,
              std::string &response, int timeout_ms)
{
    response.clear();
    if (http_init()) return -1;
    SOCKET s = new_socket();
    if (s == INVALID_SOCKET) return -1;
    set_timeouts(s, timeout_ms);
    sockaddr_in addr;
    std::memset(&addr, 0, sizeof addr);
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (connect(s, (sockaddr *)&addr, sizeof addr) != 0) { closesocket(s); return -1; }
    std::string req = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n";
    if (!body.empty() || method == "POST") req += "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
    req += "\r\n";
    req += body;
    if (!send_all(s, req.data(), req.size())) { closesocket(s); return -1; }
    std::string buf;
    char chunk[16384];
    for (;;) {
        int k = recv_some(s, chunk, sizeof chunk);
        if (k <= 0) break;
        buf.append(chunk, (size_t)k);
    }
    closesocket(s);
    /* sent, but no whole reply: a timeout or a reset -- the server may still act on it (2026-10-07: an adopt "had no
     * service" yet registered, and its retry made a duplicate claim) */
    size_t sp = buf.find(' '), he = buf.find("\r\n\r\n");
    if (sp == std::string::npos || he == std::string::npos) return -2;
    int status = std::atoi(buf.c_str() + sp + 1);
    response = buf.substr(he + 4);
    return status;
}

int http_selftest()
{
    int fails = 0;
    fails += url_decode("a%20b+c%2Fd") != "a b c/d";
    fails += url_encode("a b/c") != "a%20b%2Fc";
    HttpServer server;
    uint16_t port = 0;
    for (uint16_t p = 47810; p < 47830 && !port; p++) {
        if (server.start(p, [](const HttpRequest &r) {
                HttpResponse out;
                out.body = "{\"method\":\"" + r.method + "\",\"path\":\"" + r.path + "\",\"x\":\"" + r.param("x") + "\",\"len\":" +
                           std::to_string(r.body.size()) + "}";
                return out;
            }) == 0) port = p;
    }
    if (!port) { std::fprintf(stderr, "  orch_http selftest: FAIL (no port)\n"); return fails + 1; }
    std::string resp;
    int st = http_call("GET", port, "/api/echo?x=a%20b", "", resp, 5000);
    fails += st != 200 || resp != "{\"method\":\"GET\",\"path\":\"/api/echo\",\"x\":\"a b\",\"len\":0}";
    std::string big(200000, 'z');
    st = http_call("POST", port, "/api/post", big, resp, 5000);
    fails += st != 200 || resp != "{\"method\":\"POST\",\"path\":\"/api/post\",\"x\":\"\",\"len\":200000}";
    server.stop();
    fails += http_call("GET", port, "/api/echo", "", resp, 1000) != -1;    /* no service */
    /* a server that takes the request and answers too late: -2, not "no service" */
    HttpServer slow;
    uint16_t slow_port = 0;
    for (uint16_t p = 47830; p < 47850 && !slow_port; p++)
        if (slow.start(p, [](const HttpRequest &) { std::this_thread::sleep_for(std::chrono::milliseconds(1500)); return HttpResponse(); }) == 0) slow_port = p;
    if (!slow_port) fails++;
    else fails += http_call("GET", slow_port, "/api/slow", "", resp, 300) != -2;
    slow.stop();
    std::fprintf(stderr, "  orch_http selftest: %s\n", fails ? "FAIL" : "ok");
    return fails;
}

}  // namespace orch
