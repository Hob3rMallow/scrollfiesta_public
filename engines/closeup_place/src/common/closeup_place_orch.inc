/* The native controllers' orchestrator and workspace waits (closeup_place.c; 2026-10-31, the user: "get closeup_splice.py
 * out of python"): closeup_splice's HTTP calls to the orchestrator (ORCH_URL, else http://127.0.0.1:<ORCH_PORT or 8790>)
 * -- busy_annotator_jobs, wait_quiet, WaitClaim (a waiting job's memory claim lowered to WAIT_CLAIM_GB and restored),
 * post (a job submitted) -- and wait_settled (label files quiet) and archive_preview (the accepted preview's pack kept
 * reopenable under closeups/<id>/preview_pack), as the Python does them.  HTTP/1.0 over a socket (localhost): the body
 * runs to the connection's close, never chunked. */

#include <ctype.h>
#include <limits.h>
#include <stdarg.h>
#include <time.h>

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#pragma comment(lib, "ws2_32.lib")
#else
#include <netdb.h>
#include <sys/socket.h>
#endif

#define CP_WAIT_CLAIM_GB 1.0

/* ORCH: host, port */
static void cp_orch_addr(char *host, size_t cap, int *port)
{
    const char *url = getenv("ORCH_URL"), *p = getenv("ORCH_PORT");
    snprintf(host, cap, "127.0.0.1");
    *port = p && *p ? atoi(p) : 8790;
    if (url && *url) {
        const char *h = strstr(url, "://");
        h = h ? h + 3 : url;
        size_t n = strcspn(h, ":/");
        if (n && n < cap) { memcpy(host, h, n); host[n] = 0; }
        if (h[n] == ':') *port = atoi(h + n + 1);
        else *port = 80;
    }
}

/* one HTTP/1.0 exchange: 0 and the status, its reason phrase (reason may be NULL) and body (NUL-terminated, in the
 * arena), -1 when unreachable */
static int cp_http_full(Cp *cp, const char *method, const char *path, const char *body, int timeout_s, int *status,
                        char **reason, char **resp)
{
    char host[256], port_s[16];
    int port = 0;
    cp_orch_addr(host, sizeof host, &port);
    snprintf(port_s, sizeof port_s, "%d", port);
#ifdef _WIN32
    static int wsa = 0;
    if (!wsa) { WSADATA d; if (WSAStartup(MAKEWORD(2, 2), &d)) return -1; wsa = 1; }
    typedef SOCKET cp_sock;
#define CP_BADSOCK INVALID_SOCKET
#define CP_CLOSESOCK closesocket
#else
    typedef int cp_sock;
#define CP_BADSOCK (-1)
#define CP_CLOSESOCK close
#endif
    struct addrinfo hints, *ai = NULL;
    memset(&hints, 0, sizeof hints);
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    if (getaddrinfo(host, port_s, &hints, &ai) || !ai) return -1;
    cp_sock s = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
    if (s == CP_BADSOCK) { freeaddrinfo(ai); return -1; }
#ifdef _WIN32
    DWORD tv = (DWORD)(timeout_s * 1000);
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, (const char *)&tv, sizeof tv);
    setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, (const char *)&tv, sizeof tv);
#else
    struct timeval tv = {timeout_s, 0};
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
#endif
    int ok = connect(s, ai->ai_addr, (int)ai->ai_addrlen) == 0;
    freeaddrinfo(ai);
    if (!ok) { CP_CLOSESOCK(s); return -1; }
    size_t bl = body ? strlen(body) : 0;
    CpBuf req = {0};
    cb_printf(&req, "%s %s HTTP/1.0\r\nHost: %s:%d\r\nConnection: close\r\n", method, path, host, port);
    if (body) cb_printf(&req, "Content-Type: application/json\r\nContent-Length: %zu\r\n", bl);
    cb_puts(&req, "\r\n");
    if (body) cb_put(&req, body, bl);
    size_t sent = 0;
    while (!req.bad && sent < req.n) {
        int k = (int)send(s, req.p + sent, (int)(req.n - sent), 0);
        if (k <= 0) break;
        sent += (size_t)k;
    }
    free(req.p);
    CpBuf in = {0};
    char buf[16384];
    for (;;) {
        int k = (int)recv(s, buf, sizeof buf, 0);
        if (k <= 0) break;
        cb_put(&in, buf, (size_t)k);
    }
    CP_CLOSESOCK(s);
#undef CP_BADSOCK
#undef CP_CLOSESOCK
    if (in.bad || !in.p) { free(in.p); return -1; }
    cb_put(&in, "", 1);
    int st = 0;
    if (sscanf(in.p, "HTTP/%*d.%*d %d", &st) != 1) { free(in.p); return -1; }
    if (reason) {                                                /* 'HTTP/1.x <code> <reason>\r\n' */
        const char *sp = strchr(in.p, ' '), *sp2 = sp ? strchr(sp + 1, ' ') : NULL, *eol = strpbrk(in.p, "\r\n");
        *reason = cp_strdup(cp->arena, "");
        if (sp2 && eol && sp2 < eol) *reason = cp_ff_fmt(cp->arena, "%.*s", (int)(eol - sp2 - 1), sp2 + 1);
    }
    char *b = strstr(in.p, "\r\n\r\n");
    *status = st;
    *resp = cp_strdup(cp->arena, b ? b + 4 : "");
    free(in.p);
    return 0;
}

static int cp_http(Cp *cp, const char *method, const char *path, const char *body, int timeout_s, int *status, char **resp)
{
    return cp_http_full(cp, method, path, body, timeout_s, status, NULL, resp);
}

static Pv *cp_http_json(Cp *cp, const char *method, const char *path, const char *body, int timeout_s)
{
    int st = 0;
    char *resp = NULL;
    if (cp_http(cp, method, path, body, timeout_s, &st, &resp) || st < 200 || st >= 300) return NULL;
    const char *err = NULL;
    return cp_lb_json(cp, resp, &err);
}

/* busy_annotator_jobs(scroll): the running readerv2_annotate / retrain jobs (of this scroll, or naming none) */
static int cp_busy_annotator_jobs(Cp *cp, const char *scroll, Pv **out)
{
    Arena_T a = cp->arena;
    Pv *ids = pv_list(a);
    *out = ids;
    Pv *jobs = cp_http_json(cp, "GET", "/api/jobs", NULL, 60);
    if (!jobs || jobs->kind != PV_LIST) return CP_OK;          /* an orchestrator that does not answer: nothing busy */
    for (size_t i = 0; i < jobs->n; i++) {
        const Pv *j = jobs->items[i], *tags = pv_get(j, "tags"), *st = pv_get(j, "state"), *id = pv_get(j, "id");
        int closeup = 0, retrain_tag = 0, parallel_maps = 0;
        for (size_t k = 0; tags && tags->kind == PV_LIST && k < tags->n; k++)
            if (tags->items[k]->kind == PV_STR) {
                closeup |= !strcmp(tags->items[k]->s, "closeup");
                retrain_tag |= !strcmp(tags->items[k]->s, "retrain");
                parallel_maps |= !strcmp(tags->items[k]->s, "parallel-ink-maps");
            }
        if (!st || st->kind != PV_STR || strcmp(st->s, "running") || closeup || !id) continue;
        CpBuf argv = {0};
        Pv *full = cp_http_json(cp, "GET", cp_ff_fmt(a, "/api/jobs/%lld", (long long)pv_num(id)), NULL, 30);
        const Pv *av = full ? pv_get(full, "argv") : NULL;
        for (size_t k = 0; av && av->kind == PV_LIST && k < av->n; k++) {
            if (k) cb_put(&argv, " ", 1);
            if (av->items[k]->kind == PV_STR) cb_puts(&argv, av->items[k]->s);
        }
        const char *as = argv.p ? argv.p : "", *name = cp_bf_str(j, "name");
        /* These workers share our workspace/region locks and reject changed map inputs.
         * Waiting for their coordinator while holding its target writer deadlocks acceptance. */
        if (parallel_maps && strstr(as, "ink_round_parallel.py")) { free(argv.p); continue; }
        if (!name) name = "";
        char *lname = cp_strdup(a, name);
        for (char *c = lname; *c; c++) *c = (char)tolower((unsigned char)*c);
        int hit = strstr(as, "readerv2_annotate") || strstr(name, "readerv2_annotate") || retrain_tag || strstr(as, "retrain") || strstr(lname, "retrain");
        if (hit && scroll && *scroll) {                       /* named scrolls (pherc\d{4}, any case) other than ours */
            CpBuf all = {0};
            for (size_t k = 0; tags && tags->kind == PV_LIST && k < tags->n; k++) {
                if (k) cb_put(&all, " ", 1);
                if (tags->items[k]->kind == PV_STR) cb_puts(&all, tags->items[k]->s);
            }
            cb_printf(&all, " %s %s", name, as);
            char *text = cp_strdup(a, all.p ? all.p : "");
            free(all.p);
            for (char *c = text; *c; c++) *c = (char)tolower((unsigned char)*c);
            char *lscroll = cp_strdup(a, scroll);
            for (char *c = lscroll; *c; c++) *c = (char)tolower((unsigned char)*c);
            int named = 0;
            for (char *m = strstr(text, "pherc"); m && !named; m = strstr(m + 1, "pherc"))
                named = isdigit((unsigned char)m[5]) && isdigit((unsigned char)m[6]) && isdigit((unsigned char)m[7]) && isdigit((unsigned char)m[8]);
            if (named && !strstr(text, lscroll)) hit = 0;          /* names a scroll, never this one: another's run */
        }
        free(argv.p);
        if (hit) pv_append(a, ids, (Pv *)id);
    }
    return CP_OK;
}

/* closeup_splice.log: '[HH:MM:SS] msg' (local time) on stdout, flushed */
static void cp_pylog(const char *fmt, ...)
{
    time_t now = time(NULL);
    struct tm tm;
#ifdef _WIN32
    localtime_s(&tm, &now);
#else
    localtime_r(&now, &tm);
#endif
    char stamp[16];
    strftime(stamp, sizeof stamp, "%H:%M:%S", &tm);
    va_list ap;
    va_start(ap, fmt);
    printf("[%s] ", stamp);
    vprintf(fmt, ap);
    printf("\n");
    va_end(ap);
    fflush(stdout);
}

/* Python's int(s) of a str: surrounding whitespace, a sign, decimal digits with single underscores between them */
static int cp_py_int(const char *s, long long *out)
{
    while (*s && isspace((unsigned char)*s)) s++;
    int neg = 0;
    if (*s == '+' || *s == '-') neg = *s++ == '-';
    if (!isdigit((unsigned char)*s)) return -1;
    long long v = 0;
    for (; *s; s++) {
        if (isdigit((unsigned char)*s)) {
            if (v > (LLONG_MAX - 9) / 10) return -1;              /* beyond any job id: refused, as no request is made */
            v = v * 10 + (*s - '0');
        } else if (*s == '_' && isdigit((unsigned char)s[1]) && isdigit((unsigned char)s[-1])) {
            continue;
        } else break;
    }
    while (*s && isspace((unsigned char)*s)) s++;
    if (*s) return -1;
    *out = neg ? -v : v;
    return 0;
}

/* repr(ValueError(f"invalid literal for int() with base 10: {s!r}")) */
static char *cp_int_error(Arena_T a, const char *s)
{
    CpBuf m = {0}, r = {0};
    cb_puts(&m, "invalid literal for int() with base 10: ");
    pv_quote(&m, s, 0);
    cb_put(&m, "", 1);
    cb_puts(&r, "ValueError(");
    pv_quote(&r, m.p ? m.p : "", 0);
    cb_puts(&r, ")");
    cb_put(&r, "", 1);
    char *t = cp_strdup(a, r.p && !r.bad ? r.p : "ValueError()");
    free(m.p);
    free(r.p);
    return t;
}

/* orch_set_claim: POST /api/jobs/<id>/claim {"mem_gb", "reason", "by"} as json.dumps writes it; 0 on a 2xx answer */
static int cp_orch_set_claim(Cp *cp, long long id, double gb, const char *reason, char **why_not)
{
    Arena_T a = cp->arena;
    Pv *body = pv_dict(a);
    pv_set(a, body, "mem_gb", pv_float(a, gb));
    pv_set(a, body, "reason", pv_str(a, reason));
    pv_set(a, body, "by", pv_str(a, "closeup_splice"));
    int st = 0;
    char *resp = NULL;
    if (cp_http(cp, "POST", cp_ff_fmt(a, "/api/jobs/%lld/claim", id), cp_lb_dumps(a, body), 30, &st, &resp)) {
        *why_not = "the orchestrator did not answer";
        return -1;
    }
    if (st < 200 || st >= 300) {
        *why_not = cp_ff_fmt(a, "HTTP Error %d", st);
        return -1;
    }
    return 0;
}

/* WaitClaim(why): a waiting orchestrator job (ORCH_JOB_ID, read when the wait begins) claims WAIT_CLAIM_GB, its own
 * claim back when the wait ends; best effort, as closeup_splice.WaitClaim (have: Python's gb is not None). The struct
 * CpWaitClaim is defined in closeup_place_records.inc (2026-11-25: its lock waits use it too). */

static CpWaitClaim cp_wait_claim(const char *why)
{
    CpWaitClaim w = {why, getenv("ORCH_JOB_ID"), 0.0, 0};
    return w;
}

static void cp_wait_lower(Cp *cp, CpWaitClaim *w)
{
    Arena_T a = cp->arena;
    if (w->have || !w->jid || !*w->jid) return;
    w->have = 1;
    w->gb = 0.0;
    long long id = 0;
    if (cp_py_int(w->jid, &id)) {
        cp_pylog("orchestrator job %s: claim not lowered (%s)", w->jid, cp_int_error(a, w->jid));
        return;
    }
    /* orch_claim_gb: float(((j.get('job', j)).get('resources') or {}).get('mem_gb') or 0) */
    Pv *j = cp_http_json(cp, "GET", cp_ff_fmt(a, "/api/jobs/%lld", id), NULL, 30);
    const Pv *inner = j ? pv_get(j, "job") : NULL;
    if (!inner) inner = j;
    if (!inner || inner->kind != PV_DICT) {
        cp_pylog("orchestrator job %s: claim not lowered (%s)", w->jid, j ? "AttributeError: not a job record" : "the orchestrator did not answer");
        return;
    }
    const Pv *res = pv_get(inner, "resources"), *mg = NULL;
    if (cp_lb_truthy(res)) {
        if (res->kind != PV_DICT) { cp_pylog("orchestrator job %s: claim not lowered (AttributeError: resources)", w->jid); return; }
        mg = pv_get(res, "mem_gb");
    }
    double gb = 0.0;
    if (cp_lb_truthy(mg)) {
        if (mg->kind == PV_STR) {
            char *end = NULL;
            gb = strtod(mg->s, &end);
            while (end && *end && isspace((unsigned char)*end)) end++;
            if (!end || end == mg->s || *end) { cp_pylog("orchestrator job %s: claim not lowered (ValueError: mem_gb)", w->jid); return; }
        } else if (mg->kind == PV_LIST || mg->kind == PV_DICT) {
            cp_pylog("orchestrator job %s: claim not lowered (TypeError: mem_gb)", w->jid);
            return;
        } else gb = pv_num(mg);
    }
    if (gb > CP_WAIT_CLAIM_GB) {
        char *why_not = NULL;
        if (cp_orch_set_claim(cp, id, CP_WAIT_CLAIM_GB, cp_ff_fmt(a, "only waiting: %s", w->why), &why_not)) {
            cp_pylog("orchestrator job %s: claim not lowered (%s)", w->jid, why_not);
            return;
        }
        w->gb = gb;
        cp_pylog("orchestrator job %s: claim %g -> %g GB while %s", w->jid, gb, CP_WAIT_CLAIM_GB, w->why);
    }
}

static void cp_wait_restore(Cp *cp, CpWaitClaim *w)
{
    if (w->have && w->gb != 0) {
        long long id = 0;
        char *why_not = NULL;
        if (cp_py_int(w->jid, &id)) why_not = cp_int_error(cp->arena, w->jid);
        if (why_not || cp_orch_set_claim(cp, id, w->gb, cp_ff_fmt(cp->arena, "done waiting: %s", w->why), &why_not))
            cp_pylog("orchestrator job %s: claim not restored (%s)", w->jid, why_not);
        else
            cp_pylog("orchestrator job %s: claim back to %g GB", w->jid, w->gb);
    }
    w->gb = 0.0;
    w->have = 0;
}

/* --closeup-records op wait_claim: {why, steps: ["lower" | "restore", ...]} on one WaitClaim */
static int cp_wait_claim_op(Cp *cp, const Pv *job)
{
    const char *why = cp_bf_str(job, "why");
    CpWaitClaim w = cp_wait_claim(why ? why : "");
    const Pv *steps = pv_get(job, "steps");
    for (size_t i = 0; steps && steps->kind == PV_LIST && i < steps->n; i++) {
        const char *s = steps->items[i]->kind == PV_STR ? steps->items[i]->s : "";
        if (!strcmp(s, "lower")) cp_wait_lower(cp, &w);
        else if (!strcmp(s, "restore")) cp_wait_restore(cp, &w);
        else return cp_fail(cp, "wait_claim: unknown step %s", s);
    }
    return CP_OK;
}

/* wait_settled(paths): none of the files changed for quiet_s (at most limit_s): 1, else 0 */
static int cp_wait_settled(const char *const *paths, size_t n, double quiet_s, double limit_s)
{
    long long *last = calloc(n ? 2 * n : 2, sizeof *last), *now = calloc(n ? 2 * n : 2, sizeof *now);
    int have = 0, settled = 0;
    double t0 = ves_clock_sec(), stamp = t0;
    while (last && now && ves_clock_sec() - t0 < limit_s) {
        for (size_t i = 0; i < n; i++) if (cp_stamp(paths[i], &now[2 * i + 1], &now[2 * i])) { now[2 * i] = -1; now[2 * i + 1] = -1; }
        if (!have || memcmp(now, last, 2 * n * sizeof *now)) { memcpy(last, now, 2 * n * sizeof *now); have = 1; stamp = ves_clock_sec(); }
        else if (ves_clock_sec() - stamp >= quiet_s) { settled = 1; break; }
        ves_sleep_ms(1000);
    }
    free(last);
    free(now);
    return settled;
}

/* Path(p).resolve(): through junctions and links to the final path; a tail that does not exist yet appended to its
 * resolved parent (resolve(strict=False)) */
static char *cp_resolve(Arena_T a, const char *p_in)
{
    char *p = cp_pnorm(a, p_in);
#ifdef _WIN32
    HANDLE h = CreateFileA(p, 0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL, OPEN_EXISTING,
                           FILE_FLAG_BACKUP_SEMANTICS, NULL);
    if (h != INVALID_HANDLE_VALUE) {
        char buf[2600];
        DWORD n = GetFinalPathNameByHandleA(h, buf, sizeof buf, FILE_NAME_NORMALIZED);
        CloseHandle(h);
        if (n && n < sizeof buf) {
            const char *s = buf;
            if (!strncmp(s, "\\\\?\\UNC\\", 8)) return cp_ff_fmt(a, "\\\\%s", s + 8);
            if (!strncmp(s, "\\\\?\\", 4)) s += 4;
            return cp_strdup(a, s);
        }
    }
    char *slash = strrchr(p, '\\');
    if (!slash || slash == p || (slash - p == 2 && p[1] == ':')) return p;
    *slash = 0;
    char *parent = cp_resolve(a, p);
    *slash = '\\';
    return cp_ff_fmt(a, "%s\\%s", parent, slash + 1);
#else
    char buf[4096];
    if (realpath(p, buf)) return cp_strdup(a, buf);
    char *slash = strrchr(p, '/');
    if (!slash || slash == p) return p;
    *slash = 0;
    char *parent = cp_resolve(a, p);
    *slash = '/';
    return cp_ff_fmt(a, "%s/%s", parent, slash + 1);
#endif
}

/* Path.relative_to as a check: is p (resolved) inside base (resolved)? */
static int cp_under(const char *p, const char *base)
{
    size_t n = strlen(base);
#ifdef _WIN32
    return !_strnicmp(p, base, n) && (p[n] == '\\' || p[n] == 0);
#else
    return !strncmp(p, base, n) && (p[n] == '/' || p[n] == 0);
#endif
}

/* closeup_splice.move_tree: a rename on one volume, else a copy beside dest renamed into place, the source removed */
static int cp_move_tree(Cp *cp, const char *source, const char *dest)
{
    Arena_T a = cp->arena;
#ifdef _WIN32
    if (MoveFileExA(source, dest, 0)) return CP_OK;
    if (GetLastError() != ERROR_NOT_SAME_DEVICE) return cp_fail(cp, "OSError: [WinError %lu] moving %s to %s", (unsigned long)GetLastError(), source, dest);
#else
    if (!rename(source, dest)) return CP_OK;
    if (errno != EXDEV) return cp_fail(cp, "OSError: moving %s to %s", source, dest);
#endif
    char u[33];
    cp_uuid_hex(u);
    u[8] = 0;
    char *tmp = cp_ff_fmt(a, "%s.moving_%s", dest, u);
    CpFiles files = {0}, rels = {0};
    int link = 0;
    cp_walk(a, source, "", &files, &rels, &link, NULL);
    if (link) return cp_fail(cp, "OSError: %s holds a link: not copied across volumes", source);
    if (cp_mkdir_p(tmp)) return cp_fail(cp, "OSError: cannot make %s", tmp);
    for (size_t i = 0; i < files.n; i++) {
        char *q = cp_pj(a, tmp, rels.v[i]), *qd = cp_strdup(a, q), *s = strrchr(qd, CP_SEP);
        if (s) { *s = 0; cp_mkdir_p(qd); }
        if (cp_lb_copy2(files.v[i], q)) { cp_rmtree(a, tmp); return cp_fail(cp, "OSError: copying %s", files.v[i]); }
    }
#ifdef _WIN32
    if (!MoveFileExA(tmp, dest, 0)) { cp_rmtree(a, tmp); return cp_fail(cp, "OSError: renaming %s", tmp); }
#else
    if (rename(tmp, dest)) { cp_rmtree(a, tmp); return cp_fail(cp, "OSError: renaming %s", tmp); }
#endif
    if (cp_rmtree(a, source)) fprintf(stderr, "%s: moved to %s by copying across volumes; the original could not be removed yet\n", source, dest);
    return CP_OK;
}

/* archive_preview(cid, s): the preview's pack moved under closeups/<cid>/preview_pack, re-pointed and published */
static int cp_archive_preview(Cp *cp, const char *ws_in, const char *cid, const char *preview, const char *line)
{
    Arena_T a = cp->arena;
    if (!preview || !*preview) return CP_OK;
    const char *ws = cp_resolve(a, ws_in);
    int miss = 0;
    Pv *spec = cp_rec_read(cp, cp_pj(a, ws, "workspace.json"), &miss);
    if (!spec || miss) return spec ? cp_fail(cp, "FileNotFoundError: workspace.json") : CP_ERROR;
    const Pv *served = NULL, *regions = pv_get(spec, "regions");
    for (size_t i = 0; regions && regions->kind == PV_LIST && i < regions->n && !served; i++) {
        const Pv *rn = pv_get(regions->items[i], "name");
        if (rn && rn->kind == PV_STR && !strcmp(rn->s, preview)) served = regions->items[i];
    }
    char *source = cp_resolve(a, cp_pj(a, cp_pj(a, ws, "regions"), preview));
    char *dest = cp_resolve(a, cp_pj(a, cp_pj(a, cp_pj(a, ws, "closeups"), cid), "preview_pack"));
    if (!cp_under(source, cp_resolve(a, cp_pj(a, ws, "regions"))) || !cp_under(dest, cp_resolve(a, cp_pj(a, ws, "closeups"))))
        return cp_fail(cp, "ValueError: %s is not in the subpath of the workspace's regions / closeups", source);
    if (cp_is_dir(source)) {
        if (cp_is_dir(dest) || cp_is_file(dest)) return cp_fail(cp, "ValueError: The saved preview already exists; refusing to replace a previous result.");
        cp_mkdir_p(cp_pj(a, cp_pj(a, ws, "closeups"), cid));
        int rc = cp_move_tree(cp, source, dest);
        if (rc) return rc;
    }
    char *rj = cp_pj(a, dest, "region.json");
    if (!cp_is_file(rj)) return CP_OK;
    Pv *reg = cp_rec_read(cp, rj, &miss);
    if (!reg) return CP_ERROR;
    if (!cp_lb_truthy(pv_get(reg, "view")) && served && cp_lb_truthy(pv_get(served, "view"))) pv_set(a, reg, "view", (Pv *)pv_get(served, "view"));
    Pv *pp = pv_dict(a);
    pv_set(a, pp, "kind", pv_str(a, "history"));
    pv_set(a, pp, "source", pv_str(a, line));
    pv_set(a, pp, "readonly", pv_bool(a, 1));
    pv_set(a, reg, "dir", pv_str(a, dest));
    pv_set(a, reg, "pipeline_preview", pp);
    int rc = cp_write_json_atomic(cp, rj, reg, 1, 1);
    return rc ? rc : cp_publish_region(cp, ws, reg);
}
