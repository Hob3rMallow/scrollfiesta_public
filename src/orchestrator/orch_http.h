#ifndef ORCH_HTTP_H
#define ORCH_HTTP_H

/* orch_http -- a minimal HTTP/1.1 server and client on 127.0.0.1 (Winsock; POSIX sockets elsewhere).
 *
 * The orchestrator's API is local-only and low-rate (agents, the annotator, a
 * CLI): one thread per connection, Connection: close, bodies sized by
 * Content-Length. Long polls simply hold their connection's thread. */

#include <cstdint>
#include <functional>
#include <map>
#include <string>

namespace orch {

struct HttpRequest {
    std::string method, path, query, body;
    std::map<std::string, std::string> params;   /* decoded query parameters */
    std::string param(const std::string &k, const std::string &def = "") const
    {
        auto it = params.find(k);
        return it == params.end() ? def : it->second;
    }
};

struct HttpResponse {
    int status = 200;
    std::string content_type = "application/json";
    std::string body;
    std::string headers;                         /* extra header lines, each ending in "\r\n" */
};

using HttpHandler = std::function<HttpResponse(const HttpRequest &)>;

/* WSAStartup once; 0 on success */
int http_init();

class HttpServer {
public:
    /* binds 127.0.0.1:port (exclusively: the port is the machine-wide guard against a second service) without
     * accepting yet; 0 on success */
    int listen(uint16_t port);
    /* accepts in a background thread, one thread per connection */
    void serve(HttpHandler handler);
    int start(uint16_t port, HttpHandler handler);   /* listen + serve */
    void stop();
    ~HttpServer() { stop(); }
private:
    uintptr_t sock_ = ~(uintptr_t)0;
    bool running_ = false;
};

/* One request to 127.0.0.1:port. Returns the HTTP status; -1 when nothing reached the server (no service: the
 * connection was refused or the request could not be sent); -2 when the request was sent and no whole reply came
 * back in time -- the server may have acted on it, so only a request that is safe to repeat (a submit with a
 * submit_key) should be retried. */
int http_call(const std::string &method, uint16_t port, const std::string &path, const std::string &body,
              std::string &response, int timeout_ms);

std::string url_decode(const std::string &s);
std::string url_encode(const std::string &s);

int http_selftest();

}  // namespace orch

#endif
