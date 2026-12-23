/* The record layer of the native close-up controllers (closeup_place.c; 2026-10-31, the user: "get closeup_splice.py
 * out of python"): what closeup_splice's controllers write besides pixels, the same bytes and the same locks as the
 * Python they replace, so a native controller and the Python tools (the annotator's helpers, the explorer, the other
 * commands) can work on one workspace together.
 *   workspace_lock.locked   a process byte lock: LockFileEx on byte 0 of the lock file (a '0' written into an empty
 *                           one), shared or exclusive, polled every 50 ms until the timeout; the very calls Python
 *                           makes, so the two exclude each other
 *   write_json_atomic       json.dumps(indent=1, ensure_ascii=False) + '\n' in text mode through '<name>.<uuid>.tmp',
 *                           replaced while a reader denies delete sharing: 50 ms polls for 5 s as before, then waited
 *                           out with status lines up to CP_REPLACE_WAIT_S (2026-11-29), then its history hook
 *   annotator_history       a request's state / request / accept / review / progress file republishes its entry in
 *                           its lines' history/<fnv1a64(line)>.json (records/<id>.lock, then every line's lock in
 *                           sorted order; entries newest id first)
 *   set_state               closeup_splice.set_state: state.json under its lock, a cancelled draft never resurrected,
 *                           updated_utc stamped
 * sheet_strip --closeup-records <job.json>: these operations one at a time (the parity harness and the controllers'
 * tests drive it). */

#include "sha256.h"
#ifdef _WIN32
#include <restartmanager.h>                              /* who holds a file a replace waits for (status text only) */
#pragma comment(lib, "rstrtmgr.lib")
#endif
#ifndef _WIN32
#include <fcntl.h>
#include <signal.h>
#include <sys/file.h>
#include <time.h>
#include <unistd.h>
#endif

/* ------------------------------------------------------------------------------------------- the byte lock */

typedef struct CpLock {
#ifdef _WIN32
    HANDLE h;
#else
    int fd;
#endif
    int held;
} CpLock;

enum { CP_LOCK_BUSY = 4 };

/* while a lock is held elsewhere (workspace_lock.locked's on_wait): called between the tries */
typedef void (*CpOnWait)(void *ctx);

/* timeout < 0: wait forever; 0: one try */
static int cp_lock_wait(Cp *cp, const char *path, double timeout, int shared, CpLock *lk, CpOnWait on_wait, void *ctx)
{
    memset(lk, 0, sizeof *lk);
    char dir[2400];
    snprintf(dir, sizeof dir, "%s", path);
    char *slash = strrchr(dir, '/'), *bslash = strrchr(dir, '\\');
    if (bslash && (!slash || bslash > slash)) slash = bslash;   /* never a relational compare with NULL (C99 6.5.8) */
    if (slash) { *slash = 0; if (cp_mkdir_p(dir)) return cp_fail(cp, "cannot make %s", dir); }
    double deadline = timeout < 0 ? -1 : ves_clock_sec() + timeout;
#ifdef _WIN32
    HANDLE h = CreateFileA(path, GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL,
                           OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    if (h == INVALID_HANDLE_VALUE) return cp_fail(cp, "cannot open the lock %s", path);
    LARGE_INTEGER size;
    if (GetFileSizeEx(h, &size) && size.QuadPart == 0) {   /* 'a+b' and a '0' when empty, as Python opens it */
        DWORD wrote = 0;
        SetFilePointer(h, 0, NULL, FILE_END);
        WriteFile(h, "0", 1, &wrote, NULL);
        FlushFileBuffers(h);
    }
    for (;;) {
        OVERLAPPED ov;
        memset(&ov, 0, sizeof ov);
        if (LockFileEx(h, LOCKFILE_FAIL_IMMEDIATELY | (shared ? 0 : LOCKFILE_EXCLUSIVE_LOCK), 0, 1, 0, &ov)) break;
        DWORD e = GetLastError();
        if (e != ERROR_LOCK_VIOLATION) { CloseHandle(h); return cp_fail(cp, "OSError: [WinError %lu] locking %s", (unsigned long)e, path); }
        if (deadline >= 0 && ves_clock_sec() >= deadline) { CloseHandle(h); cp_fail(cp, "LockBusy: Another command holds %s", path); return CP_LOCK_BUSY; }
        if (on_wait) on_wait(ctx);
        Sleep(50);
    }
    lk->h = h;
#else
    int fd = open(path, O_RDWR | O_CREAT | O_APPEND, 0666);
    if (fd < 0) return cp_fail(cp, "cannot open the lock %s", path);
    struct stat st;
    if (!fstat(fd, &st) && st.st_size == 0 && write(fd, "0", 1) != 1) { close(fd); return cp_fail(cp, "cannot write %s", path); }
    for (;;) {
        if (!flock(fd, (shared ? LOCK_SH : LOCK_EX) | LOCK_NB)) break;
        if (errno != EWOULDBLOCK && errno != EAGAIN && errno != EACCES) { close(fd); return cp_fail(cp, "OSError: locking %s", path); }
        if (deadline >= 0 && ves_clock_sec() >= deadline) { close(fd); cp_fail(cp, "LockBusy: Another command holds %s", path); return CP_LOCK_BUSY; }
        if (on_wait) on_wait(ctx);
        usleep(50000);
    }
    lk->fd = fd;
#endif
    lk->held = 1;
    return CP_OK;
}

static int cp_lock(Cp *cp, const char *path, double timeout, int shared, CpLock *lk)
{
    return cp_lock_wait(cp, path, timeout, shared, lk, NULL, NULL);
}

static void cp_unlock(CpLock *lk)
{
    if (!lk->held) return;
#ifdef _WIN32
    OVERLAPPED ov;
    memset(&ov, 0, sizeof ov);
    UnlockFileEx(lk->h, 0, 1, 0, &ov);
    CloseHandle(lk->h);
#else
    flock(lk->fd, LOCK_UN);
    close(lk->fd);
#endif
    lk->held = 0;
}

/* ------------------------------------------------------------------------------------------- JSON files */

/* H.read / annotator_history.read: utf-8-sig JSON; *missing when there is no such file (default {} there) */
static Pv *cp_rec_read(Cp *cp, const char *path, int *missing)
{
    *missing = 0;
    if (!cp_is_file(path)) { *missing = 1; return pv_dict(cp->arena); }
    for (int attempt = 0;; attempt++) {
        FILE *fp = fopen(path, "rb");
        if (fp) { fclose(fp); break; }
        if (attempt >= 60) break;                               /* the rename instant of another writer (H.read) */
#ifdef _WIN32
        Sleep(50);
#else
        usleep(50000);
#endif
    }
    return cp_read_json(cp, path);
}

/* a uuid4-shaped hex name for a temporary file: unique per process, call and clock tick (splitmix64), as uuid4's
 * randomness only keeps two writers' temporaries apart */
static void cp_uuid_hex(char out[33])
{
    static const char hex[] = "0123456789abcdef";
    static uint64_t counter = 0;
    uint64_t seed = (uint64_t)(ves_clock_sec() * 1e9) ^ ((uint64_t)++counter << 48);
#ifdef _WIN32
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    seed ^= (uint64_t)t.QuadPart * 0x9E3779B97F4A7C15ULL ^ ((uint64_t)GetCurrentProcessId() << 32) ^ GetCurrentThreadId();
#else
    seed ^= (uint64_t)getpid() << 32;
#endif
    uint8_t b[16];
    for (int i = 0; i < 2; i++) {
        uint64_t z = (seed += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z ^= z >> 31;
        for (int k = 0; k < 8; k++) b[8 * i + k] = (uint8_t)(z >> (8 * k));
    }
    b[6] = (uint8_t)((b[6] & 0x0F) | 0x40);
    b[8] = (uint8_t)((b[8] & 0x3F) | 0x80);
    for (int i = 0; i < 16; i++) { out[2 * i] = hex[b[i] >> 4]; out[2 * i + 1] = hex[b[i] & 15]; }
    out[32] = 0;
}

static int cp_is_dir(const char *p)
{
#ifdef _WIN32
    DWORD a = GetFileAttributesA(p);
    return a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_DIRECTORY);
#else
    struct stat st;
    return !stat(p, &st) && S_ISDIR(st.st_mode);
#endif
}

/* json.dumps(..., allow_nan=False) refuses a non-finite float */
static int cp_rec_finite(const Pv *v)
{
    if (!v) return 1;
    if (v->kind == PV_FLOAT) return isfinite(v->f);
    if (v->kind == PV_LIST || v->kind == PV_DICT) for (size_t i = 0; i < v->n; i++) if (!cp_rec_finite(v->items[i])) return 0;
    return 1;
}

static int cp_history_changed(Cp *cp, const char *path);
static const char *cp_base(const char *p);              /* below */
static void cp_report(const char *text);                 /* below: the orchestrator's status line */

/* (2026-11-29) a replace that a reader refuses is waited out, not failed after 5 s.  At 23:38 EST 11-29 ~54 accept and
 * discard updates read the ~3 MB annotator config (readerv2_annotate.json) outside config.lock while one of them replaced
 * it under the lock.  Windows refuses the rename while any reader has the file open without delete sharing (Python's
 * open, the C runtime's fopen); the reads overlapped for over 5 s, and the user's discard of cu20261128T184308Z_889cba
 * failed with "PermissionError: [WinError 5] replacing ..." after it had waited its turn (its retry went through).  The
 * first CP_REPLACE_QUICK_S keep the old 50 ms polls; after that it polls every 500 ms, says what it waits for on the
 * status line every CP_REPLACE_NOTE_S (the file, and its holders when Windows' Restart Manager can name them), and gives
 * up after CP_REPLACE_WAIT_S: a reader that holds a record that long is stuck, and the failure names it (the decision
 * stays for a retry).  Only the batch engine waits this long; the Python launcher keeps its 5 s. */
#define CP_REPLACE_WAIT_S 600.0
#define CP_REPLACE_QUICK_S 5.0
#define CP_REPLACE_NOTE_S 30.0
#ifdef _WIN32                                            /* a POSIX rename replaces under open readers: nothing to wait */
static double cp_replace_wait_s = CP_REPLACE_WAIT_S;    /* the selftest shortens these two */
static double cp_replace_quick_s = CP_REPLACE_QUICK_S;
static volatile long cp_replace_notes;                   /* status lines said (the selftest's reader waits for one) */

/* the processes that have `path` open, as Windows' Restart Manager lists them: "Python (pid 1234), annotator (pid 99)",
 * "3 processes" when more than it can list, "" when it cannot say (another user's process, the API refused) */
static void cp_file_holders(const char *path, char *out, size_t cap)
{
    if (!cap) return;
    out[0] = 0;
    DWORD session = 0;
    WCHAR key[CCH_RM_SESSION_KEY + 1];
    memset(key, 0, sizeof key);
    if (RmStartSession(&session, 0, key) != ERROR_SUCCESS) return;
    WCHAR wpath[2600];
    if (MultiByteToWideChar(CP_ACP, 0, path, -1, wpath, (int)(sizeof wpath / sizeof wpath[0]))) {
        LPCWSTR files[1];
        files[0] = wpath;
        if (RmRegisterResources(session, 1, files, 0, NULL, 0, NULL) == ERROR_SUCCESS) {
            RM_PROCESS_INFO info[4];
            UINT need = 0, have = (UINT)(sizeof info / sizeof info[0]);
            DWORD reasons = 0;
            DWORD rc = RmGetList(session, &need, &have, info, &reasons);
            if (rc == ERROR_SUCCESS) {
                size_t used = 0;
                for (UINT i = 0; i < have && used + 1 < cap; i++) {
                    char name[CCH_RM_MAX_APP_NAME + 1];
                    if (!WideCharToMultiByte(CP_UTF8, 0, info[i].strAppName, -1, name, (int)sizeof name, NULL, NULL))
                        snprintf(name, sizeof name, "?");
                    int k = snprintf(out + used, cap - used, "%s%s (pid %lu)", i ? ", " : "", name,
                                     (unsigned long)info[i].Process.dwProcessId);
                    if (k < 0) break;
                    used += (size_t)k;
                }
            } else if (rc == ERROR_MORE_DATA) {
                snprintf(out, cap, "%u processes", need);
            }
        }
    }
    RmEndSession(session);
}
#endif

/* os.replace(tmp, path) for write_json_atomic, waiting out readers that deny delete sharing (see CP_REPLACE_WAIT_S) */
static int cp_replace_waiting(Cp *cp, const char *tmp, const char *path)
{
#ifdef _WIN32
    const double t0 = ves_clock_sec();
    double next_note = t0 + cp_replace_quick_s;
    int noted = 0;
    for (;;) {
        if (MoveFileExA(tmp, path, MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) break;
        DWORD e = GetLastError();
        const double waited = ves_clock_sec() - t0;
        const int sharing = e == ERROR_ACCESS_DENIED || e == ERROR_SHARING_VIOLATION;
        if (!sharing || waited >= cp_replace_wait_s) {
            char who[400] = "";
            if (sharing) cp_file_holders(path, who, sizeof who);
            remove(tmp);
            if (!sharing) return cp_fail(cp, "PermissionError: [WinError %lu] replacing %s", (unsigned long)e, path);
            return cp_fail(cp, "PermissionError: [WinError %lu] replacing %s (still open after %.0f s%s%s)",
                           (unsigned long)e, path, waited, who[0] ? ", held by " : "", who);
        }
        if (ves_clock_sec() >= next_note) {
            char who[400], note[800];
            cp_file_holders(path, who, sizeof who);
            snprintf(note, sizeof note, "Waiting for %s to close %s (%.0f s)", who[0] ? who : "a reader", cp_base(path),
                     waited);
            cp_report(note);
            InterlockedIncrement(&cp_replace_notes);
            noted = 1;
            next_note = ves_clock_sec() + CP_REPLACE_NOTE_S;
        }
        Sleep(waited < cp_replace_quick_s ? 50 : 500);
    }
    if (noted) {                                         /* the status line moves on from the wait */
        char note[400];
        snprintf(note, sizeof note, "Replaced %s after %.0f s", cp_base(path), ves_clock_sec() - t0);
        cp_report(note);
    }
    return CP_OK;
#else
    if (!rename(tmp, path)) return CP_OK;
    remove(tmp);
    return cp_fail(cp, "OSError: replacing %s", path);
#endif
}

/* write_json_atomic(path, value, allow_nan) */
static int cp_write_json_atomic(Cp *cp, const char *path, const Pv *v, int allow_nan, int hook)
{
    if (!allow_nan && !cp_rec_finite(v)) return cp_fail(cp, "ValueError: Out of range float values are not JSON compliant");
    char dir[2400];
    snprintf(dir, sizeof dir, "%s", path);
    char *slash = strrchr(dir, '/'), *bslash = strrchr(dir, '\\');
    if (bslash && (!slash || bslash > slash)) slash = bslash;   /* never a relational compare with NULL (C99 6.5.8) */
    if (slash) { *slash = 0; if (cp_mkdir_p(dir)) return cp_fail(cp, "OSError: cannot make %s", dir); }
    if (cp_keep_prev(cp, path, 5)) return CP_ERROR;
    char u[33], tmp[2600];
    cp_uuid_hex(u);
    snprintf(tmp, sizeof tmp, "%s.%s.tmp", path, u);
    const char *body = pv_file_text(cp->arena, v);
    FILE *fp = fopen(tmp, "wb");
    /* (2026-11-25) one buffer for the whole text: the default 4 KB stream buffer wrote the ~3 MB annotator config (under
     * closeups/config.lock) in ~750 WriteFile calls, each one throttled by the cache manager while the D: array is busy;
     * an accept sat ~20 min in this write holding the lock. The bytes are unchanged (cp_lb_put_text's CRLF). */
    if (fp) {
        size_t len = strlen(body), want = len + len / 16 + 4096;
        if (want > BUFSIZ) setvbuf(fp, NULL, _IOFBF, want);
    }
    int bad = !fp || cp_lb_put_text(fp, body);
    if (!bad) bad = ves_flush_fp(fp) != 0;                /* 2026-11-06 power cut: on the disk before the rename */
    if (fp && fclose(fp)) bad = 1;
    if (bad) { remove(tmp); return cp_fail(cp, "OSError: cannot write %s", tmp); }
    int replaced = cp_replace_waiting(cp, tmp, path);   /* cp_fail's code, as the loop it replaces returned it */
    if (replaced) return replaced;
    return hook ? cp_history_changed(cp, path) : CP_OK;
}

/* ------------------------------------------------------------------------------------------- annotator_history */

static const char *const CP_HIST_STATE_KEYS[] = {
    "id", "state", "line", "preview", "error", "failed_step", "operation", "accept_finalize", "orientation_pending",
    "draft_preview", "comparison", "comparison_error", "cancel_errors", "previous_regions", "jobs", "rect",
    "drop_pieces", "lines", "improve"};

static void cp_hist_key(const char *line, char out[17])
{
    uint64_t v = 14695981039346656037ULL;
    for (const unsigned char *p = (const unsigned char *)line; *p; p++) v = (v ^ *p) * 1099511628211ULL;
    snprintf(out, 17, "%016llx", (unsigned long long)v);
}

/* safe(): a non-finite float as None, through dicts and lists */
static Pv *cp_hist_safe(Arena_T a, const Pv *v)
{
    if (!v) return NULL;
    if (v->kind == PV_FLOAT && !isfinite(v->f)) return pv_none(a);
    if (v->kind == PV_DICT) {
        Pv *o = pv_dict(a);
        for (size_t i = 0; i < v->n; i++) pv_set(a, o, v->keys[i], cp_hist_safe(a, v->items[i]));
        return o;
    }
    if (v->kind == PV_LIST) {
        Pv *o = pv_list(a);
        for (size_t i = 0; i < v->n; i++) pv_append(a, o, cp_hist_safe(a, v->items[i]));
        return o;
    }
    return (Pv *)v;
}

static const char *cp_base(const char *p)
{
    const char *s = strrchr(p, '/'), *b = strrchr(p, '\\');
    if (b > s) s = b;
    return s ? s + 1 : p;
}

/* summarize(directory): None (NULL) when the state names no id or line */
static Pv *cp_hist_summarize(Cp *cp, const char *dir, int exploration)
{
    Arena_T a = cp->arena;
    int miss = 0;
    Pv *st = cp_rec_read(cp, cp_ff_fmt(a, "%s/state.json", dir), &miss);
    if (!st) return NULL;
    if (!cp_lb_truthy(pv_get(st, "id")) || !cp_lb_truthy(pv_get(st, "line"))) return NULL;
    if (exploration) {
        Pv *r = pv_dict(a);
        for (size_t i = 0; i < st->n; i++) pv_set(a, r, st->keys[i], st->items[i]);
        long long wk = 0;
        const Pv *w = pv_get(st, "working");
        if (w && cp_lb_int(w, &wk)) return NULL;
        pv_set(a, r, "progress", cp_rec_read(cp, cp_ff_fmt(a, "%s/r%04lld/progress.json", dir, wk), &miss));
        return cp_hist_safe(a, r);
    }
    Pv *r = pv_dict(a);
    for (size_t k = 0; k < sizeof CP_HIST_STATE_KEYS / sizeof *CP_HIST_STATE_KEYS; k++) {
        const Pv *v = pv_get(st, CP_HIST_STATE_KEYS[k]);
        if (v) pv_set(a, r, CP_HIST_STATE_KEYS[k], (Pv *)v);
    }
    Pv *req = cp_rec_read(cp, cp_ff_fmt(a, "%s/request.json", dir), &miss);
    if (!req) return NULL;
    const Pv *src = pv_get(req, "source_region"), *page = pv_get(req, "page_box");
    if (!src || src->kind != PV_DICT) src = NULL;
    Pv *zero = pv_int(a, 0);
    const Pv *sw = src ? pv_get(src, "width") : NULL, *sh = src ? pv_get(src, "height") : NULL;
    if (!sw) sw = page && page->kind == PV_LIST && page->n > 2 ? page->items[2] : zero;
    if (!sh) sh = page && page->kind == PV_LIST && page->n > 3 ? page->items[3] : zero;
    pv_set(a, r, "source_width", (Pv *)sw);
    pv_set(a, r, "source_height", (Pv *)sh);
    const Pv *op = pv_get(req, "operation");
    if (!op) op = pv_get(st, "operation");
    pv_set(a, r, "operation", op ? (Pv *)op : pv_str(a, "closeup"));
    pv_set(a, r, "reevaluation", pv_bool(a, cp_lb_truthy(pv_get(req, "reevaluation"))));
    const Pv *gm = pv_get(req, "grow_mm");
    pv_set(a, r, "grow_mm", gm ? (Pv *)gm : zero);
    Pv *acc = cp_rec_read(cp, cp_ff_fmt(a, "%s/accept.json", dir), &miss);
    Pv *rev = cp_rec_read(cp, cp_ff_fmt(a, "%s/review.json", dir), &miss);
    Pv *prog = cp_rec_read(cp, cp_ff_fmt(a, "%s/progress.json", dir), &miss);
    if (!acc || !rev || !prog) return NULL;
    const Pv *aid = pv_get(acc, "id"), *sid = pv_get(st, "id");
    pv_set(a, r, "accepted", pv_bool(a, aid && sid && pv_equal(aid, sid) && aid->kind == sid->kind));
    pv_set(a, r, "hidden", pv_bool(a, cp_lb_truthy(pv_get(rev, "hidden"))));
    pv_set(a, r, "progress", prog);
    const Pv *patch = pv_get(st, "patch"), *fit = pv_get(st, "fit");
    pv_set(a, r, "whole", pv_bool(a, patch && patch->kind == PV_DICT && cp_lb_truthy(pv_get(patch, "whole_region"))));
    const Pv *share = fit && fit->kind == PV_DICT ? pv_get(fit, "share") : NULL;
    pv_set(a, r, "share", share ? (Pv *)share : pv_int(a, -1));
    return cp_hist_safe(a, r);
}

static int cp_str_cmp(const void *x, const void *y) { return strcmp(*(const char *const *)x, *(const char *const *)y); }

/* (2026-11-07, vesuvius-c-7e with vesuvius-c-39) refresh's history locks wait while held, as annotator_history.refresh's do since
 * main 8ab223cb (HISTORY_LOCK_WAIT_S None): with 112 close-ups refreshing the same lines' catalogues on a busy D:, the 30 s waits
 * failed steps with LockBusy on history/<key>.lock.  They are OS byte locks (released by the OS when their holder exits), both
 * refreshes take them in one order (the request's record, then its lines sorted) and no holder waits on anything else, so the
 * wait cannot deadlock or outlive a dead holder.  Reported as the Python side reports it: silent for the first 2 s (brief
 * contention among the many publishers), then once every 30 s. */
typedef struct CpHistWait {
    const char *what;
    double t0, last;
} CpHistWait;

static void cp_hist_wait_report(void *ctx)
{
    CpHistWait *w = (CpHistWait *)ctx;
    const double now = ves_clock_sec();
    if (w->t0 < 0) w->t0 = now;
    if (now - w->t0 < 2.0) return;
    if (w->last < 0 || now - w->last >= 30.0) {
        w->last = now;
        printf("[orch] status Waiting for %s (%.0f s; another command is writing it)\n", w->what, now - w->t0);
        fflush(stdout);
    }
}

/* refresh(directory): the request's entry published into each of its lines' catalogues */
static int cp_history_refresh(Cp *cp, const char *dir)
{
    Arena_T a = cp->arena;
    char d[2400];
    snprintf(d, sizeof d, "%s", dir);
    for (char *c = d; *c; c++) if (*c == '\\') *c = '/';
    size_t n = strlen(d);
    while (n && d[n - 1] == '/') d[--n] = 0;
    char *name = strrchr(d, '/');
    if (!name) return CP_OK;
    *name++ = 0;
    char *kindp = strrchr(d, '/');
    const char *kind = kindp ? kindp + 1 : d;
    if (strcmp(kind, "closeups") && strcmp(kind, "explorations")) return CP_OK;
    if (kindp) *kindp = 0;
    const char *wsd = d, *full = cp_ff_fmt(a, "%s/%s/%s", d, kind, name);
    char *records = cp_ff_fmt(a, "%s/history/records", wsd);
    CpLock rl;
    CpHistWait rw = {cp_ff_fmt(a, "the history record of %s", name), -1.0, -1.0};
    int rc = cp_lock_wait(cp, cp_ff_fmt(a, "%s/%s.lock", records, name), -1, 0, &rl, cp_hist_wait_report, &rw);
    if (rc) return rc;
    int miss = 0;
    char *rec_p = cp_ff_fmt(a, "%s/%s.json", records, name);
    Pv *previous = cp_rec_read(cp, rec_p, &miss);
    if (!previous) { cp_unlock(&rl); return CP_ERROR; }
    Pv *result = cp_hist_summarize(cp, full, !strcmp(kind, "explorations"));
    if (cp->error[0]) { cp_unlock(&rl); return CP_ERROR; }
    const Pv *prev_lines = pv_get(previous, "lines");
    size_t nl = 0, cap = 8;
    const char **lines = ARENA_ALLOC(a, cap * sizeof *lines);
    if (!result) {
        if (cp_is_dir(full) || !prev_lines || prev_lines->kind != PV_LIST || !prev_lines->n) { cp_unlock(&rl); return CP_OK; }
        result = pv_dict(a);
        pv_set(a, result, "id", pv_str(a, name));
        pv_set(a, result, "line", prev_lines->items[0]);
    } else {                                                 /* sorted({line, *lines}) */
        const Pv *l = pv_get(result, "line"), *ls = pv_get(result, "lines");
        const Pv *all[1] = {l};
        for (size_t k = 0; k < 1 + (ls && ls->kind == PV_LIST ? ls->n : 0); k++) {
            const Pv *x = k == 0 ? all[0] : ls->items[k - 1];
            if (!x || x->kind != PV_STR) { cp_unlock(&rl); return cp_fail(cp, "TypeError: a history line that is not a string"); }
            int dup = 0;
            for (size_t j = 0; j < nl && !dup; j++) dup = !strcmp(lines[j], x->s);
            if (dup) continue;
            if (nl == cap) { const char **g = ARENA_ALLOC(a, 2 * cap * sizeof *g); memcpy(g, lines, nl * sizeof *g); lines = g; cap *= 2; }
            lines[nl++] = x->s;
        }
        qsort(lines, nl, sizeof *lines, cp_str_cmp);
    }
    /* every line of now and before, sorted, each one's lock */
    size_t nall = nl, acap = nl + (prev_lines && prev_lines->kind == PV_LIST ? prev_lines->n : 0) + 1;
    const char **every = ARENA_ALLOC(a, acap * sizeof *every);
    memcpy(every, lines, nl * sizeof *every);
    for (size_t k = 0; prev_lines && prev_lines->kind == PV_LIST && k < prev_lines->n; k++) {
        const Pv *x = prev_lines->items[k];
        if (!x || x->kind != PV_STR) continue;
        int dup = 0;
        for (size_t j = 0; j < nall && !dup; j++) dup = !strcmp(every[j], x->s);
        if (!dup) every[nall++] = x->s;
    }
    qsort(every, nall, sizeof *every, cp_str_cmp);
    CpLock *locks = ARENA_CALLOC(a, nall ? nall : 1, sizeof *locks);
    char key[17];
    for (size_t k = 0; k < nall && !rc; k++) {
        cp_hist_key(every[k], key);
        CpHistWait lw = {cp_ff_fmt(a, "the history catalogue of %s", every[k]), -1.0, -1.0};
        rc = cp_lock_wait(cp, cp_ff_fmt(a, "%s/history/%s.lock", wsd, key), -1, 0, &locks[k], cp_hist_wait_report, &lw);
    }
    for (size_t k = 0; k < nall && !rc; k++) {
        cp_hist_key(every[k], key);
        char *path = cp_ff_fmt(a, "%s/history/%s.json", wsd, key);
        Pv *doc = cp_rec_read(cp, path, &miss);
        if (!doc) { rc = CP_ERROR; break; }
        if (miss) {
            doc = pv_dict(a);
            pv_set(a, doc, "schema", pv_str(a, "annotator-line-history-v1"));
            pv_set(a, doc, "line", pv_str(a, every[k]));
            pv_set(a, doc, "closeups", pv_list(a));
            pv_set(a, doc, "explorations", pv_list(a));
        }
        const Pv *sch = pv_get(doc, "schema"), *dl = pv_get(doc, "line"), *items0 = pv_get(doc, kind);
        if (!sch || sch->kind != PV_STR || strcmp(sch->s, "annotator-line-history-v1") || !dl || dl->kind != PV_STR ||
            strcmp(dl->s, every[k])) { rc = cp_fail(cp, "ValueError: Invalid history catalogue: %s", path); break; }
        if (!items0 || items0->kind != PV_LIST) { rc = cp_fail(cp, "KeyError: '%s'", kind); break; }
        const Pv *rid = pv_get(result, "id");
        Pv *items = pv_list(a);
        for (size_t i = 0; i < items0->n; i++) {
            const Pv *x = items0->items[i], *xid = x && x->kind == PV_DICT ? pv_get(x, "id") : NULL;
            if (!xid) { rc = cp_fail(cp, "KeyError: 'id'"); break; }
            if (!(rid && pv_equal(xid, rid) && xid->kind == rid->kind)) pv_append(a, items, (Pv *)x);
        }
        if (rc) break;
        int in_lines = 0;
        for (size_t j = 0; j < nl && !in_lines; j++) in_lines = !strcmp(lines[j], every[k]);
        if (in_lines) pv_append(a, items, result);
        /* sorted(items, key=id, reverse=True): stable, ids are strings */
        for (size_t i = 1; i < items->n; i++)
            for (size_t j = i; j > 0; j--) {
                const Pv *p0 = pv_get(items->items[j - 1], "id"), *p1 = pv_get(items->items[j], "id");
                if (!p0 || !p1 || p0->kind != PV_STR || p1->kind != PV_STR) { rc = cp_fail(cp, "TypeError: a history id that is not a string"); break; }
                if (strcmp(p0->s, p1->s) >= 0) break;
                Pv *t = items->items[j]; items->items[j] = items->items[j - 1]; items->items[j - 1] = t;
            }
        if (rc) break;
        pv_set(a, doc, kind, items);
        rc = cp_write_json_atomic(cp, path, doc, 0, 0);
    }
    if (!rc) {
        Pv *rec = pv_dict(a), *ls = pv_list(a);
        for (size_t j = 0; j < nl; j++) pv_append(a, ls, pv_str(a, lines[j]));
        pv_set(a, rec, "lines", ls);
        rc = cp_write_json_atomic(cp, rec_p, rec, 0, 0);
    }
    for (size_t k = nall; k > 0; k--) cp_unlock(&locks[k - 1]);
    cp_unlock(&rl);
    return rc;
}

/* changed(path): only a request's metadata files republish it */
static int cp_history_changed(Cp *cp, const char *path)
{
    const char *base = cp_base(path);
    static const char *const names[] = {"state.json", "request.json", "accept.json", "review.json", "progress.json"};
    int hit = 0;
    for (int i = 0; i < 5 && !hit; i++) hit = !strcmp(base, names[i]);
    if (!hit) return CP_OK;
    /* directory = path.parent; its name, its parent's name, its grandparent's name */
    char d[2400], pdir[2400], gdir[2400];
    snprintf(d, sizeof d, "%s", path);
    for (char *c = d; *c; c++) if (*c == '\\') *c = '/';
    char *s = strrchr(d, '/');
    if (!s) return CP_OK;
    *s = 0;
    snprintf(pdir, sizeof pdir, "%s", d);
    char *ps = strrchr(pdir, '/');
    if (ps) *ps = 0; else pdir[0] = 0;
    snprintf(gdir, sizeof gdir, "%s", pdir);
    char *gs = strrchr(gdir, '/');
    if (gs) *gs = 0; else gdir[0] = 0;
    const char *dname = cp_base(d), *pname = ps ? cp_base(pdir) : "", *gname = gs ? cp_base(gdir) : "";
    if (!strcmp(pname, "explorations") && !strncmp(dname, "ex", 2)) return cp_history_refresh(cp, d);
    if (!strcmp(pname, "closeups") && !strncmp(dname, "cu", 2)) return cp_history_refresh(cp, d);
    if (!strcmp(base, "progress.json") && !strcmp(gname, "explorations") && ps) return cp_history_refresh(cp, pdir);
    return CP_OK;
}

/* ------------------------------------------------------------------------------------------- holders */

/* proc_created(pid): a running process's creation time (FILETIME ticks on Windows), -1 when no such process runs */
static long long cp_proc_created(unsigned long pid)
{
#ifdef _WIN32
    HANDLE h = OpenProcess(0x1000, FALSE, (DWORD)pid);           /* PROCESS_QUERY_LIMITED_INFORMATION */
    if (!h) return -1;
    DWORD code = 0;
    FILETIME t[4];
    long long out = -1;
    if (GetExitCodeProcess(h, &code) && code == 259 && GetProcessTimes(h, &t[0], &t[1], &t[2], &t[3]))
        out = (long long)(((unsigned long long)t[0].dwHighDateTime << 32) | t[0].dwLowDateTime);
    CloseHandle(h);
    return out;
#else
    if (kill((pid_t)pid, 0)) return -1;
    char p[64];
    snprintf(p, sizeof p, "/proc/%lu/stat", pid);
    FILE *fp = fopen(p, "r");
    if (!fp) return 0;
    char buf[4096];
    size_t n = fread(buf, 1, sizeof buf - 1, fp);
    fclose(fp);
    buf[n] = 0;
    char *r = strrchr(buf, ')');
    long long v = 0;
    for (int f = 0; r && f < 20; f++) { r = strchr(r + 1, ' '); if (!r) break; if (f == 19) v = strtoll(r + 1, NULL, 10); }
    return v;
#endif
}

/* datetime.fromisoformat(s).timestamp() for 'YYYY-MM-DDTHH:MM:SS[.f][+HH:MM]' (UTC when naive is taken as local in
 * Python; the holder records always carry +00:00); -1 when it does not parse */
static double cp_iso_epoch(const char *s)
{
    int Y, M, D, h, m, sec, n = 0;
    if (sscanf(s, "%4d-%2d-%2dT%2d:%2d:%2d%n", &Y, &M, &D, &h, &m, &sec, &n) != 6) return -1;
    const char *p = s + n;
    double frac = 0;
    if (*p == '.') { char *e = NULL; frac = strtod(p, &e); p = e; }
    int oh = 0, om = 0, sign = 1;
    if (*p == '+' || *p == '-') { sign = *p == '-' ? -1 : 1; if (sscanf(p + 1, "%2d:%2d", &oh, &om) != 2) return -1; }
    else if (*p == 'Z') {}
    else if (*p) return -1;
    long long days = 0;                                          /* days from the civil date (Howard Hinnant) */
    int y = M <= 2 ? Y - 1 : Y;
    long long era = (y >= 0 ? y : y - 399) / 400;
    unsigned yoe = (unsigned)(y - era * 400), doy = (unsigned)((153 * (M + (M > 2 ? -3 : 9)) + 2) / 5 + D - 1);
    unsigned doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    days = era * 146097 + (long long)doe - 719468;
    return (double)(days * 86400 + h * 3600 + m * 60 + sec) + frac - sign * (oh * 3600 + om * 60);
}

static double cp_boot_epoch(void)
{
#ifdef _WIN32
    FILETIME ft;
    GetSystemTimeAsFileTime(&ft);
    double now = (double)((((unsigned long long)ft.dwHighDateTime << 32) | ft.dwLowDateTime) / 10ULL) / 1e6 - 11644473600.0;
    return now - (double)GetTickCount64() / 1000.0;
#else
    FILE *fp = fopen("/proc/uptime", "r");
    double up = 0;
    if (!fp || fscanf(fp, "%lf", &up) != 1) up = 0;
    if (fp) fclose(fp);
    return up ? (double)time(NULL) - up : 0.0;
#endif
}

/* holder_alive(text): '<pid> <utc> [<creation time>]' held while that very process runs */
static int cp_holder_alive(const char *text)
{
    char a[64] = "", b[96] = "", c[64] = "";
    int n = sscanf(text, "%63s %95s %63s", a, b, c);
    char *e = NULL;
    long long pid = n >= 1 ? strtoll(a, &e, 10) : 0;
    if (n < 1 || !e || *e) return 0;
    if (n >= 3 && strcmp(c, "0")) {
        char *e2 = NULL;
        long long made = strtoll(c, &e2, 10);
        if (!e2 || *e2) return 0;
        return cp_proc_created((unsigned long)pid) == made;
    }
    double made = n >= 2 ? cp_iso_epoch(b) : -1;
    if (made < 0) return 0;
    return made > cp_boot_epoch() && cp_proc_created((unsigned long)pid) >= 0;
}

/* ------------------------------------------------------------------------------------------- orchestrator */

/* pipeline_progress.report(text=...): the orchestrator's status line */
static void cp_report(const char *text)
{
    const char *env = getenv("PIPELINE_PROGRESS");
    if (env && !strcmp(env, "0")) return;
    printf("[orch] status ");
    for (const char *p = text; *p; p++) putchar(*p == '\n' || *p == '\r' ? ' ' : *p);
    putchar('\n');
    fflush(stdout);
}

/* ------------------------------------------------------------------------------------------- the PID-file lock */

/* closeup_splice.Lock: an exclusive file '<pid> <utc> <creation time>' (O_CREAT | O_EXCL), a gone holder's taken over
 * (renamed aside, removed when still its text, else handed back), polled every 2 s; the whole-workspace lock
 * (closeups/workspace.lock) also takes writers.gate exclusively (global_writer_gate) */
/* seconds since a file was last written (a large number when it cannot be read) */
static double cp_file_age_s(const char *path)
{
#ifdef _WIN32
    WIN32_FILE_ATTRIBUTE_DATA fa;
    FILETIME now;
    if (!GetFileAttributesExA(path, GetFileExInfoStandard, &fa)) return 1e18;
    GetSystemTimeAsFileTime(&now);
    unsigned long long t = ((unsigned long long)fa.ftLastWriteTime.dwHighDateTime << 32) | fa.ftLastWriteTime.dwLowDateTime;
    unsigned long long n = ((unsigned long long)now.dwHighDateTime << 32) | now.dwLowDateTime;
    return n > t ? (double)(n - t) / 1e7 : 0.0;
#else
    struct stat st;
    return stat(path, &st) ? 1e18 : (double)time(NULL) - (double)st.st_mtime;
#endif
}

typedef struct CpPidLock {
    char path[2400];
    CpLock gate;
    int held;
} CpPidLock;

/* closeup_place_orch.inc (included after this file): a waiting orchestrator job claims CP_WAIT_CLAIM_GB while it waits
 * and its own claim back when the wait ends (closeup_splice.WaitClaim). Declared here (2026-11-25) so the lock waits of
 * this file and closeup_place_artifacts.inc use it too: ~40 accept updates waiting at closeups/config.lock kept 24 GB
 * claims each (peak 2.4 GB), the orchestrator saw -1 GB available, and nothing else was admitted. */
typedef struct CpWaitClaim { const char *why, *jid; double gb; int have; } CpWaitClaim;
static CpWaitClaim cp_wait_claim(const char *why);
static void cp_wait_lower(Cp *cp, CpWaitClaim *w);
static void cp_wait_restore(Cp *cp, CpWaitClaim *w);

/* (2026-11-25) a PID lock's wait, said as closeup_splice.Lock says it: "Waiting for its turn at config.lock, held by pid N
 * since HH:MM:SS UTC (n s[ of at most W s])". The whole-workspace lock keeps "Waiting for another workspace writer
 * (n s)". The annotator reads both as "Waiting for the sheet lock" (ann_app.cpp closeup_stage_phase). Until now a
 * config.lock wait said "Waiting for another workspace writer" too, which hid which lock the queue was on. */
static void cp_pidlock_note(char *out, size_t cap, const char *path, const char *held, double wait_s, int secs)
{
    const char *base = cp_base(path);
    if (!strcmp(base, "workspace.lock")) {
        snprintf(out, cap, "Waiting for another workspace writer (%d s)", secs);
        return;
    }
    char pid[64] = "", when[96] = "", holder[200], limit[64] = "";
    if (sscanf(held, "%63s %95s", pid, when) == 2 && strlen(when) >= 19)
        snprintf(holder, sizeof holder, "pid %s since %.8s UTC", pid, when + 11);
    else
        snprintf(holder, sizeof holder, "another writer");
    if (wait_s >= 0) snprintf(limit, sizeof limit, " of at most %g s", wait_s);
    snprintf(out, cap, "Waiting for its turn at %s, held by %s (%d s%s)", base, holder, secs, limit);
}

static int cp_pid_text(char *out, size_t cap, const char *now)
{
#ifdef _WIN32
    unsigned long pid = GetCurrentProcessId();
#else
    unsigned long pid = (unsigned long)getpid();
#endif
    long long made = cp_proc_created(pid);
    return snprintf(out, cap, "%lu %s %lld", pid, now, made > 0 ? made : 0);
}

static int cp_pidlock_enter(Cp *cp, const char *path, double wait_s, const char *now, CpPidLock *pl)
{
    memset(pl, 0, sizeof *pl);
    snprintf(pl->path, sizeof pl->path, "%s", path);
    char dir[2400];
    snprintf(dir, sizeof dir, "%s", path);
    char *s = strrchr(dir, '/'), *bs = strrchr(dir, '\\');
    if (bs > s) s = bs;
    if (s) { *s = 0; if (cp_mkdir_p(dir)) return cp_fail(cp, "cannot make %s", dir); }
    double t0 = ves_clock_sec(), next_note = t0;
    /* (2026-11-25) while it waits, the job claims CP_WAIT_CLAIM_GB (closeup_splice.Lock: WaitClaim 'it waits for <name>') */
    CpWaitClaim wc = cp_wait_claim(cp_ff_fmt(cp->arena, "it waits for %s", cp_base(path)));
    int waited = 0;
    for (;;) {
        char text[200];
        cp_pid_text(text, sizeof text, now);
#ifdef _WIN32
        HANDLE h = CreateFileA(path, GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_DELETE, NULL, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, NULL);
        if (h != INVALID_HANDLE_VALUE) {
            DWORD w = 0;
            WriteFile(h, text, (DWORD)strlen(text), &w, NULL);
            CloseHandle(h);
            break;
        }
        DWORD e = GetLastError();
        if (e != ERROR_FILE_EXISTS && e != ERROR_ALREADY_EXISTS && e != ERROR_ACCESS_DENIED && e != ERROR_SHARING_VIOLATION) {
            cp_wait_restore(cp, &wc);
            return cp_fail(cp, "OSError: [WinError %lu] %s", (unsigned long)e, path);
        }
#else
        int fd = open(path, O_CREAT | O_EXCL | O_WRONLY, 0666);
        if (fd >= 0) { ssize_t w = write(fd, text, strlen(text)); (void)w; close(fd); break; }
        if (errno != EEXIST) { cp_wait_restore(cp, &wc); return cp_fail(cp, "OSError: %s", path); }
#endif
        FILE *fp = fopen(path, "rb");
        if (!fp) { ves_sleep_ms(200); continue; }               /* released or being replaced: look again */
        char held[400] = "";
        size_t n = fread(held, 1, sizeof held - 1, fp);
        fclose(fp);
        held[n] = 0;
        int young = cp_file_age_s(path) < 30;
        int blank = 1;
        for (char *c = held; *c; c++) if (!isspace((unsigned char)*c)) blank = 0;
        if ((!blank || !young) && !cp_holder_alive(held)) {     /* a gone holder: taken over */
            char u[33], grave[2600];
            cp_uuid_hex(u);
            u[6] = 0;
#ifdef _WIN32
            snprintf(grave, sizeof grave, "%s.gone.%lu.%s", path, (unsigned long)GetCurrentProcessId(), u);
#else
            snprintf(grave, sizeof grave, "%s.gone.%lu.%s", path, (unsigned long)getpid(), u);
#endif
            if (!rename(path, grave)) {
                FILE *g = fopen(grave, "rb");
                char again[400] = "";
                size_t m = g ? fread(again, 1, sizeof again - 1, g) : 0;
                if (g) fclose(g);
                again[m] = 0;
                if (!strcmp(again, held)) remove(grave);
                else if (rename(grave, path)) fprintf(stderr, "%s: a live lock moved aside by mistake could not go back: %s\n", path, grave);
            }
            ves_sleep_ms(200);
            continue;
        }
        if (wait_s >= 0 && ves_clock_sec() - t0 >= wait_s) {
            cp_wait_restore(cp, &wc);
            return cp_fail(cp, "SystemExit: %s: still locked after %g s", path, wait_s);
        }
        if (!waited) { waited = 1; cp_wait_lower(cp, &wc); }
        if (ves_clock_sec() >= next_note) {
            char note[400];
            cp_pidlock_note(note, sizeof note, path, held, wait_s, (int)(ves_clock_sec() - t0));
            cp_report(note);
            next_note = ves_clock_sec() + 30;
        }
        ves_sleep_ms(2000);
    }
    cp_wait_restore(cp, &wc);
    if (waited) {                                               /* the annotator stops showing it as waiting */
        char note[200];
        snprintf(note, sizeof note, "Got its turn at %s after %d s", cp_base(path), (int)(ves_clock_sec() - t0));
        cp_report(note);
    }
    /* global_writer_gate: the whole-workspace lock excludes every region writer */
    const char *base = cp_base(path);
    char parent[2400];
    snprintf(parent, sizeof parent, "%s", path);
    char *ps = strrchr(parent, '/'), *pbs = strrchr(parent, '\\');
    if (pbs > ps) ps = pbs;
    if (ps) *ps = 0;
    if (!strcmp(base, "workspace.lock") && ps && !strcmp(cp_base(parent), "closeups")) {
        int rc = cp_lock(cp, cp_ff_fmt(cp->arena, "%s/writers.gate", parent), wait_s, 0, &pl->gate);
        if (rc) { remove(path); return rc == CP_LOCK_BUSY ? cp_fail(cp, "SystemExit: %s", cp->error) : rc; }
    }
    pl->held = 1;
    return CP_OK;
}

static void cp_pidlock_exit(CpPidLock *pl)
{
    if (!pl->held) return;
    remove(pl->path);
    cp_unlock(&pl->gate);
    pl->held = 0;
}

/* ------------------------------------------------------------------------------------------- writer scopes */

/* closeup_writers.scope: with the granular-writes receipt, writers.gate shared, then each region / close-up key's
 * lock (sha256 of 'region:<name>' / 'closeup:<id>', casefolded, sorted), then the receipt's legacy writers on those
 * keys waited out; without it the whole-workspace PID lock */
typedef struct CpScope {
    CpLock gate, *keys;
    size_t nkeys;
    CpPidLock legacy;
    int granular, held;
} CpScope;

/* on_wait: while a lock or a legacy writer holds the targets (closeup_writers.scope's waiting: the claim, the report);
 * done: once the targets are held (its claim.restore) */
static int cp_scope_enter_cb(Cp *cp, const char *ws, const char *const *regions, size_t nr, const char *const *closeups, size_t nc,
                             double wait_s, const char *now, CpScope *sc, CpOnWait on_wait, CpOnWait done, void *ctx)
{
    Arena_T a = cp->arena;
    memset(sc, 0, sizeof *sc);
    char *receipt = cp_ff_fmt(a, "%s/closeups/granular-writes-v1.json", ws);
    if (!cp_is_file(receipt)) {
        int rc = cp_pidlock_enter(cp, cp_ff_fmt(a, "%s/closeups/workspace.lock", ws), wait_s, now, &sc->legacy);
        if (!rc) sc->held = 1;
        return rc;
    }
    sc->granular = 1;
    size_t n = 0;
    char **names = ARENA_ALLOC(a, (nr + nc + 1) * sizeof *names);
    for (size_t k = 0; k < nr + nc; k++) {
        const char *v = k < nr ? regions[k] : closeups[k - nr];
        if (!v || !*v) continue;
        char *s = cp_ff_fmt(a, "%s:%s", k < nr ? "region" : "closeup", v);
        for (char *c = s; *c; c++) *c = (char)tolower((unsigned char)*c);      /* casefold (ASCII names) */
        int dup = 0;
        for (size_t j = 0; j < n && !dup; j++) dup = !strcmp(names[j], s);
        if (!dup) names[n++] = s;
    }
    if (!n) return cp_fail(cp, "ValueError: A region writer must name its regions or close-up");
    qsort(names, n, sizeof *names, cp_str_cmp);
    double t0 = ves_clock_sec();
#define CP_REMAINING() (wait_s < 0 ? -1.0 : (wait_s - (ves_clock_sec() - t0) > 0 ? wait_s - (ves_clock_sec() - t0) : 0.0))
    int rc = cp_lock_wait(cp, cp_ff_fmt(a, "%s/closeups/writers.gate", ws), CP_REMAINING(), 1, &sc->gate, on_wait, ctx);
    sc->keys = ARENA_CALLOC(a, n, sizeof *sc->keys);
    for (size_t k = 0; k < n && !rc; k++) {
        VesSha256 sh;
        char hex[65];
        VesSha256_init(&sh);
        VesSha256_update(&sh, names[k], strlen(names[k]));
        VesSha256_hex(&sh, hex);
        rc = cp_lock_wait(cp, cp_ff_fmt(a, "%s/closeups/region_writers/%s.lock", ws, hex), CP_REMAINING(), 0, &sc->keys[k], on_wait, ctx);
        if (!rc) sc->nkeys = k + 1;
    }
    if (!rc) {                                                   /* legacy writers still on these keys */
        int miss = 0;
        Pv *r = cp_rec_read(cp, receipt, &miss);
        const Pv *lw = r ? pv_get(r, "legacy_writers") : NULL;
        for (size_t i = 0; lw && lw->kind == PV_LIST && i < lw->n && !rc; i++) {
            const Pv *w = lw->items[i], *ks = w ? pv_get(w, "keys") : NULL, *hd = w ? pv_get(w, "holder") : NULL;
            int meets = 0;
            for (size_t j = 0; ks && ks->kind == PV_LIST && j < ks->n && !meets; j++)
                for (size_t k = 0; k < n && !meets; k++) meets = ks->items[j]->kind == PV_STR && !strcmp(ks->items[j]->s, names[k]);
            while (meets && hd && hd->kind == PV_STR && cp_holder_alive(hd->s)) {
                if (wait_s >= 0 && CP_REMAINING() <= 0) { rc = cp_fail(cp, "SystemExit: Legacy writer still owns the targets"); break; }
                if (on_wait) on_wait(ctx);
                ves_sleep_ms(100);
            }
        }
    }
#undef CP_REMAINING
    if (rc) {
        for (size_t k = sc->nkeys; k > 0; k--) cp_unlock(&sc->keys[k - 1]);
        cp_unlock(&sc->gate);
        if (done) done(ctx);
        return rc == CP_LOCK_BUSY ? cp_fail(cp, "SystemExit: %s", cp->error) : rc;
    }
    if (done) done(ctx);
    char note[600] = "Writing ";
    for (size_t k = 0; k < n; k++) { if (k) strncat(note, ", ", sizeof note - strlen(note) - 1); strncat(note, names[k], sizeof note - strlen(note) - 1); }
    cp_report(note);
    sc->held = 1;
    return CP_OK;
}

static int cp_scope_enter(Cp *cp, const char *ws, const char *const *regions, size_t nr, const char *const *closeups, size_t nc,
                          double wait_s, const char *now, CpScope *sc)
{
    return cp_scope_enter_cb(cp, ws, regions, nr, closeups, nc, wait_s, now, sc, NULL, NULL, NULL);
}

static void cp_scope_exit(CpScope *sc)
{
    if (!sc->held) return;
    if (!sc->granular) cp_pidlock_exit(&sc->legacy);
    for (size_t k = sc->nkeys; k > 0; k--) cp_unlock(&sc->keys[k - 1]);
    cp_unlock(&sc->gate);
    sc->held = 0;
}

/* ------------------------------------------------------------------------------------------- set_state */

static const char *cp_rec_now(Cp *cp, const Pv *job)
{
    const char *now = cp_bf_str(job, "now");
    if (now) return now;
    /* datetime.now(timezone.utc).isoformat(): microseconds, none when exactly 0 */
#ifdef _WIN32
    FILETIME ft;
    GetSystemTimePreciseAsFileTime(&ft);
    unsigned long long t = ((unsigned long long)ft.dwHighDateTime << 32) | ft.dwLowDateTime;
    long long us_total = (long long)(t / 10ULL) - 11644473600000000LL;
#else
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    long long us_total = (long long)ts.tv_sec * 1000000LL + ts.tv_nsec / 1000;
#endif
    time_t sec = (time_t)(us_total / 1000000LL);
    long us = (long)(us_total % 1000000LL);
    struct tm g;
#ifdef _WIN32
    gmtime_s(&g, &sec);
#else
    gmtime_r(&sec, &g);
#endif
    char buf[64];
    if (us) snprintf(buf, sizeof buf, "%04d-%02d-%02dT%02d:%02d:%02d.%06ld+00:00", g.tm_year + 1900, g.tm_mon + 1, g.tm_mday, g.tm_hour, g.tm_min, g.tm_sec, us);
    else snprintf(buf, sizeof buf, "%04d-%02d-%02dT%02d:%02d:%02d+00:00", g.tm_year + 1900, g.tm_mon + 1, g.tm_mday, g.tm_hour, g.tm_min, g.tm_sec);
    return cp_strdup(cp->arena, buf);
}

/* A close-up's state.lock waits while another command holds it (2026-11-06, vesuvius-c-7e; the user: close-ups must not
 * depend on disk contention or storage speed): it used to fail after 30 s, and with every state write flushed a saturated
 * disk made a request's posting and its first step's set_state outlast that.  The lock is an OS byte lock, released by the
 * OS when its holder exits, so the wait cannot outlive a dead holder.  closeup_splice.set_state waits the same way and says
 * so on its status line; this is that line's twin. */
typedef struct CpStateWait {
    const char *dir;
    double t0, last;
} CpStateWait;

static void cp_state_wait_report(void *ctx)
{
    CpStateWait *w = (CpStateWait *)ctx;
    const double now = ves_clock_sec();
    const char *cid = w->dir, *s1 = strrchr(w->dir, '/'), *s2 = strrchr(w->dir, '\\');
    if (s2 && (!s1 || s2 > s1)) s1 = s2;
    if (s1) cid = s1 + 1;
    if (w->t0 < 0) w->t0 = now;
    if (w->last < 0 || now - w->last >= 30.0) {
        w->last = now;
        printf("[orch] status Waiting for close-up %s state (%.0f s; another command is writing it)\n", cid, now - w->t0);
        fflush(stdout);
    }
}

/* set_state(dir, **kw): the state as written */
static int cp_set_state(Cp *cp, const char *dir, const Pv *kw, const char *now, Pv **out)
{
    Arena_T a = cp->arena;
    char *p = cp_ff_fmt(a, "%s/state.json", dir), *lockp = cp_ff_fmt(a, "%s/state.lock", dir);
    CpLock lk;
    CpStateWait wait = {dir, -1.0, -1.0};
    int rc = cp_lock_wait(cp, lockp, -1, 0, &lk, cp_state_wait_report, &wait);
    if (rc) return rc;
    int miss = 0;
    Pv *s = cp_rec_read(cp, p, &miss);
    if (!s || s->kind != PV_DICT) { cp_unlock(&lk); return s ? cp_fail(cp, "AttributeError: the state is not an object") : CP_ERROR; }
    Pv *k = pv_dict(a);
    for (size_t i = 0; kw && i < kw->n; i++) pv_set(a, k, kw->keys[i], kw->items[i]);
    const Pv *cr = pv_get(k, "cancel_requested");
    if (cp_lb_truthy(pv_get(s, "cancel_requested")) && (!cr || cp_lb_truthy(cr))) {
        const Pv *st = pv_get(k, "state");
        int keep = !st || st->kind == PV_NONE ||
                   (st->kind == PV_STR && (!strcmp(st->s, "cancelled") || !strcmp(st->s, "discarding") || !strcmp(st->s, "discarded")));
        if (!keep) {                                        /* a worker after Cancel never resurrects the draft */
            Pv *k2 = pv_dict(a);
            for (size_t i = 0; i < k->n; i++)
                if (strcmp(k->keys[i], "state") && strcmp(k->keys[i], "error") && strcmp(k->keys[i], "failed_step")) pv_set(a, k2, k->keys[i], k->items[i]);
            k = k2;
        }
    }
    for (size_t i = 0; i < k->n; i++) pv_set(a, s, k->keys[i], k->items[i]);
    pv_set(a, s, "updated_utc", pv_str(a, now));
    rc = cp_write_json_atomic(cp, p, s, 1, 1);
    cp_unlock(&lk);
    if (!rc && out) *out = s;
    return rc;
}

/* ------------------------------------------------------------------------------------------- edit_config */

/* edit_config(cid, fn) with the accept's two edits: under closeups/config.lock (the PID lock) the annotator config read
 * fresh, copied to <out>/config_backups/readerv2_annotate_<stamp>.json (shutil.copy2), edited, written back.
 *   put_patch       the sheet's patches without this close-up and those it replaces, then the patch (accept_locked: put)
 *   remove_preview  closeup_previews without this close-up's (accept_locked: remove_preview) */

/* (2026-11-22, Claude) the config lock waits for its turn, as closeup_splice.edit_config has since 2026-11-20 (Lock
 * wait_s=None; the user: "close-ups should not fail waiting on the lock", then "if it takes awhile, it takes awhile").
 * The 900 s wait it replaces failed three PHerc0358 slab a discards on 11-22 behind a burst of accepted-close-up
 * updates. Negative = no limit (cp_pidlock_enter). */
#define CP_CONFIG_LOCK_WAIT_S (-1.0)
/* (2026-11-25) publish_region's wait at explorations/workspace.lock (closeup_place_artifacts.inc): no limit either */
#define CP_PUBLISH_LOCK_WAIT_S (-1.0)

static int cp_edit_config(Cp *cp, const Pv *job, const char *what)
{
    Arena_T a = cp->arena;
    const char *config = cp_bf_str(job, "config"), *ws = cp_bf_str(job, "ws"), *cid = cp_bf_str(job, "cid");
    const char *out = cp_bf_str(job, "out"), *stamp = cp_bf_str(job, "stamp"), *now = cp_rec_now(cp, job);
    if (!config || !ws || !cid || !out || !stamp) return cp_fail(cp, "edit_config needs config, ws, cid, out and stamp");
    CpPidLock pl;
    int rc = cp_pidlock_enter(cp, cp_ff_fmt(a, "%s/closeups/config.lock", ws), CP_CONFIG_LOCK_WAIT_S, now, &pl);
    if (rc) return rc;
    int miss = 0;
    Pv *cfg = cp_rec_read(cp, config, &miss);
    if (!cfg || miss) { cp_pidlock_exit(&pl); return cfg ? cp_fail(cp, "FileNotFoundError: %s", config) : CP_ERROR; }
    char *back = cp_ff_fmt(a, "%s/config_backups", out);
    char *backup = cp_ff_fmt(a, "%s/readerv2_annotate_%s.json", back, stamp);
    if (cp_mkdir_p(back) || cp_lb_copy2(config, backup)) {
        unsigned long error = cp_lb_oserror();
        cp_pidlock_exit(&pl);
        return cp_fail(cp, "OSError: cannot back up %s to %s (OS error %lu)", config, backup, error);
    }
    if (!strcmp(what, "put_patch")) {
        const char *sheet = cp_bf_str(job, "sheet");
        const Pv *patch = pv_get(job, "patch"), *sheets = pv_get(cfg, "sheets");
        Pv *se = NULL;
        for (size_t i = 0; sheets && sheets->kind == PV_LIST && i < sheets->n && !se; i++) {
            const Pv *s = sheets->items[i], *sn = s && s->kind == PV_DICT ? pv_get(s, "sheet") : NULL;
            if (!sn) { rc = cp_fail(cp, "KeyError: 'sheet'"); break; }
            if (sheet && sn->kind == PV_STR && !strcmp(sn->s, sheet)) se = (Pv *)s;
        }
        if (!rc && !se) rc = cp_fail(cp, "StopIteration: no sheet %s", sheet ? sheet : "?");
        if (!rc && (!patch || patch->kind != PV_DICT)) rc = cp_fail(cp, "put_patch needs the patch");
        if (!rc) {
            const Pv *old = pv_get(se, "patches"), *rep = pv_get(patch, "replaces_closeups");
            Pv *np = pv_list(a);
            for (size_t i = 0; old && old->kind == PV_LIST && i < old->n; i++) {
                const Pv *p = old->items[i], *pid = p && p->kind == PV_DICT ? pv_get(p, "id") : NULL;
                if (!pid) { rc = cp_fail(cp, "KeyError: 'id'"); break; }
                int gone = pid->kind == PV_STR && !strcmp(pid->s, cid);
                for (size_t k = 0; !gone && rep && rep->kind == PV_LIST && k < rep->n; k++) gone = pv_equal(pid, rep->items[k]) && pid->kind == rep->items[k]->kind;
                if (!gone) pv_append(a, np, (Pv *)p);
            }
            pv_append(a, np, (Pv *)patch);
            if (!rc) pv_set(a, se, "patches", np);
        }
    } else if (!strcmp(what, "remove_preview")) {
        const Pv *old = pv_get(cfg, "closeup_previews");
        Pv *np = pv_list(a);
        for (size_t i = 0; old && old->kind == PV_LIST && i < old->n && !rc; i++) {
            const Pv *p = old->items[i], *pvw = p && p->kind == PV_DICT ? pv_get(p, "preview") : NULL;
            const Pv *pid = pvw && pvw->kind == PV_DICT ? pv_get(pvw, "id") : NULL;
            if (!pid) { rc = cp_fail(cp, "KeyError: %s", pvw ? "'id'" : "'preview'"); break; }
            if (!(pid->kind == PV_STR && !strcmp(pid->s, cid))) pv_append(a, np, (Pv *)p);
        }
        if (!rc) pv_set(a, cfg, "closeup_previews", np);
    } else if (!strcmp(what, "put_preview")) {                 /* restore_accept_preview: the spec served again */
        const Pv *spec = pv_get(job, "spec"), *sn = spec ? pv_get(spec, "name") : NULL, *old = pv_get(cfg, "closeup_previews");
        Pv *np = pv_list(a);
        if (!sn) rc = cp_fail(cp, "KeyError: 'name'");
        for (size_t i = 0; !rc && old && old->kind == PV_LIST && i < old->n; i++) {
            const Pv *n = pv_get(old->items[i], "name");
            if (!n) { rc = cp_fail(cp, "KeyError: 'name'"); break; }
            if (!(pv_equal(n, sn) && n->kind == sn->kind)) pv_append(a, np, old->items[i]);
        }
        if (!rc) { pv_append(a, np, (Pv *)spec); pv_set(a, cfg, "closeup_previews", np); }
    } else rc = cp_fail(cp, "unknown config edit '%s'", what);
    if (!rc) rc = cp_write_json_atomic(cp, config, cfg, 1, 1);
    cp_pidlock_exit(&pl);
    return rc;
}

/* ------------------------------------------------------------------------------------------- the command */

/* closeup_place_artifacts.inc (included after this file) */
static int cp_snapshot_region(Cp *cp, const char *ws_in, const Pv *region, const char *reason, int baseline, const char *now,
                              double reserve_bytes, Pv **out);
static int cp_publish_region(Cp *cp, const char *ws, Pv *region);

/* closeup_place_layout.inc */
static int cp_region_fragments(Cp *cp, const char *ledger_path, const Pv *spec, Pv **out);
static Pv *cp_removed_rects(Arena_T a, const Pv *info, const Pv *patch, const Pv *drop);
static int cp_affected_lines(Cp *cp, const char *ws, const Pv *req, Pv **out);

/* closeup_place_orch.inc */
static int cp_busy_annotator_jobs(Cp *cp, const char *scroll, Pv **out);
static int cp_wait_settled(const char *const *paths, size_t n, double quiet_s, double limit_s);
static int cp_archive_preview(Cp *cp, const char *ws_in, const char *cid, const char *preview, const char *line);
static int cp_wait_claim_op(Cp *cp, const Pv *job);
/* closeup_place_accept.inc */
static int cp_resolve_role(Cp *cp, const char *root, const char *role, Pv **out);

int CloseupPlace_records(const char *job_path)
{
    Cp cp;
    memset(&cp, 0, sizeof cp);
    cp.arena = Arena_new();
    cp.log = pv_list(cp.arena);
    Pv *job = cp_read_json(&cp, job_path);
    const char *schema = job ? cp_bf_str(job, "schema") : NULL, *op = job ? cp_bf_str(job, "op") : NULL;
    int rc = CP_OK;
    Pv *res = pv_dict(cp.arena);
    if (!job) rc = CP_ERROR;
    else if (!schema || strcmp(schema, "closeup-records-job-v1") || !op) rc = cp_fail(&cp, "%s is not a closeup-records-job-v1", job_path);
    else if (!strcmp(op, "set_state")) {
        const char *dir = cp_bf_str(job, "dir");
        Pv *s = NULL;
        rc = !dir ? cp_fail(&cp, "set_state needs dir") : cp_set_state(&cp, dir, pv_get(job, "kw"), cp_rec_now(&cp, job), &s);
    } else if (!strcmp(op, "write_json")) {
        const char *path = cp_bf_str(job, "path");
        const Pv *an = pv_get(job, "allow_nan");
        rc = !path ? cp_fail(&cp, "write_json needs path") : cp_write_json_atomic(&cp, path, pv_get(job, "value"), !an || cp_lb_truthy(an), 1);
    } else if (!strcmp(op, "roundtrip")) {                    /* H.read then write_json_atomic's text, into `out` */
        const char *path = cp_bf_str(job, "path"), *outp = cp_bf_str(job, "out");
        int miss = 0;
        Pv *v = path && outp ? cp_rec_read(&cp, path, &miss) : NULL;
        rc = !path || !outp ? cp_fail(&cp, "roundtrip needs path and out") : !v ? CP_ERROR : cp_write_json_atomic(&cp, outp, v, 1, 0);
    } else if (!strcmp(op, "snapshot")) {
        const Pv *region = pv_get(job, "region");
        const char *wsd = cp_bf_str(job, "ws"), *reason = cp_bf_str(job, "reason");
        const Pv *rb = pv_get(job, "reserve_bytes");
        Pv *receipt = NULL;
        rc = !wsd || !region || region->kind != PV_DICT || !reason ? cp_fail(&cp, "snapshot needs ws, region and reason")
           : cp_snapshot_region(&cp, wsd, region, reason, cp_lb_truthy(pv_get(job, "baseline")), cp_rec_now(&cp, job),
                                rb ? pv_num(rb) : 32.0 * 1073741824.0, &receipt);
        if (!rc && receipt) pv_set(cp.arena, res, "receipt", receipt);
    } else if (!strcmp(op, "publish")) {
        const char *wsd = cp_bf_str(job, "ws");
        Pv *region = (Pv *)pv_get(job, "region");
        rc = !wsd || !region || region->kind != PV_DICT ? cp_fail(&cp, "publish needs ws and region") : cp_publish_region(&cp, wsd, region);
    } else if (!strcmp(op, "region_fragments")) {
        const char *ledger = cp_bf_str(job, "ledger");
        const Pv *spec = pv_get(job, "spec");
        Pv *frs = NULL;
        rc = !spec ? cp_fail(&cp, "region_fragments needs spec") : cp_region_fragments(&cp, ledger ? ledger : "", spec, &frs);
        if (!rc) pv_set(cp.arena, res, "fragments", frs);
    } else if (!strcmp(op, "removed_rects")) {
        pv_set(cp.arena, res, "rects", cp_removed_rects(cp.arena, pv_get(job, "info"), pv_get(job, "patch"), pv_get(job, "drop")));
    } else if (!strcmp(op, "affected_lines")) {
        const char *wsd = cp_bf_str(job, "ws");
        Pv *lines = NULL;
        rc = !wsd ? cp_fail(&cp, "affected_lines needs ws") : cp_affected_lines(&cp, wsd, pv_get(job, "req"), &lines);
        if (!rc) pv_set(cp.arena, res, "lines", lines);
    } else if (!strcmp(op, "busy")) {
        Pv *ids = NULL;
        rc = cp_busy_annotator_jobs(&cp, cp_bf_str(job, "scroll"), &ids);
        if (!rc) pv_set(cp.arena, res, "busy", ids);
    } else if (!strcmp(op, "wait_settled")) {
        const Pv *ps = pv_get(job, "paths");
        size_t n = ps && ps->kind == PV_LIST ? ps->n : 0;
        const char **v = ARENA_ALLOC(cp.arena, (n + 1) * sizeof *v);
        for (size_t i = 0; i < n; i++) v[i] = ps->items[i]->kind == PV_STR ? ps->items[i]->s : "";
        const Pv *q = pv_get(job, "quiet_s"), *l = pv_get(job, "limit_s");
        pv_set(cp.arena, res, "settled", pv_bool(cp.arena, cp_wait_settled(v, n, q ? pv_num(q) : 5.0, l ? pv_num(l) : 120.0)));
    } else if (!strcmp(op, "resolve")) {
        const char *rt = cp_bf_str(job, "root"), *role = cp_bf_str(job, "role");
        Pv *eng = NULL;
        rc = !rt || !role ? cp_fail(&cp, "resolve needs root and role") : cp_resolve_role(&cp, rt, role, &eng);
        if (!rc) pv_set(cp.arena, res, "engine", eng);
    } else if (!strcmp(op, "wait_claim")) {
        rc = cp_wait_claim_op(&cp, job);
    } else if (!strcmp(op, "archive_preview")) {
        const char *wsd = cp_bf_str(job, "ws"), *cid = cp_bf_str(job, "cid");
        rc = !wsd || !cid ? cp_fail(&cp, "archive_preview needs ws and cid")
           : cp_archive_preview(&cp, wsd, cid, cp_bf_str(job, "preview"), cp_bf_str(job, "line"));
    } else if (!strcmp(op, "put_patch") || !strcmp(op, "remove_preview")) {
        rc = cp_edit_config(&cp, job, op);
    } else if (!strcmp(op, "holder_alive")) {
        const char *text = cp_bf_str(job, "text");
        pv_set(cp.arena, res, "alive", pv_bool(cp.arena, text && cp_holder_alive(text)));
    } else if (!strcmp(op, "pidlock") || !strcmp(op, "scope")) {  /* hold one for `seconds` (the interop tests) */
        double wait_s = pv_get(job, "wait_s") && pv_get(job, "wait_s")->kind != PV_NONE ? pv_num(pv_get(job, "wait_s")) : -1;
        double hold = pv_num(pv_get(job, "seconds"));
        const char *now = cp_rec_now(&cp, job);
        CpPidLock pl;
        CpScope sc;
        if (!strcmp(op, "pidlock")) {
            const char *path = cp_bf_str(job, "path");
            rc = !path ? cp_fail(&cp, "pidlock needs path") : cp_pidlock_enter(&cp, path, wait_s, now, &pl);
        } else {
            const char *wsd = cp_bf_str(job, "ws");
            const Pv *rg = pv_get(job, "regions"), *cl = pv_get(job, "closeups");
            size_t nr = rg && rg->kind == PV_LIST ? rg->n : 0, nc = cl && cl->kind == PV_LIST ? cl->n : 0;
            const char **r = ARENA_ALLOC(cp.arena, (nr + 1) * sizeof *r), **c = ARENA_ALLOC(cp.arena, (nc + 1) * sizeof *c);
            for (size_t i = 0; i < nr; i++) r[i] = rg->items[i]->kind == PV_STR ? rg->items[i]->s : NULL;
            for (size_t i = 0; i < nc; i++) c[i] = cl->items[i]->kind == PV_STR ? cl->items[i]->s : NULL;
            rc = !wsd ? cp_fail(&cp, "scope needs ws") : cp_scope_enter(&cp, wsd, r, nr, c, nc, wait_s, now, &sc);
        }
        if (rc == CP_OK) {
            printf("{\"schema\": \"closeup-records-v1\", \"status\": \"held\"}\n");
            fflush(stdout);
            ves_sleep_ms((int)(hold * 1000));
            if (!strcmp(op, "pidlock")) cp_pidlock_exit(&pl);
            else cp_scope_exit(&sc);
        }
    } else if (!strcmp(op, "history_refresh")) {
        const char *dir = cp_bf_str(job, "dir");
        rc = !dir ? cp_fail(&cp, "history_refresh needs dir") : cp_history_refresh(&cp, dir);
    } else if (!strcmp(op, "lock")) {                          /* hold a lock for `seconds` (the interop tests) */
        const char *path = cp_bf_str(job, "path");
        double timeout = pv_get(job, "timeout") ? pv_num(pv_get(job, "timeout")) : 0, hold = pv_num(pv_get(job, "seconds"));
        CpLock lk;
        rc = !path ? cp_fail(&cp, "lock needs path") : cp_lock(&cp, path, timeout, cp_lb_truthy(pv_get(job, "shared")), &lk);
        if (rc == CP_OK) {
            printf("{\"schema\": \"closeup-records-v1\", \"status\": \"held\"}\n");
            fflush(stdout);
#ifdef _WIN32
            Sleep((DWORD)(hold * 1000));
#else
            usleep((useconds_t)(hold * 1e6));
#endif
            cp_unlock(&lk);
        }
        pv_set(cp.arena, res, "busy", pv_bool(cp.arena, rc == CP_LOCK_BUSY));
        if (rc == CP_LOCK_BUSY) { rc = CP_OK; cp.error[0] = 0; }
    } else rc = cp_fail(&cp, "unknown records operation '%s'", op);
    CpBuf out = {0};
    cb_puts(&out, "{\"schema\": \"closeup-records-v1\", ");
    if (rc) { cb_puts(&out, "\"status\": \"error\", \"error\": "); pv_quote(&out, cp.error[0] ? cp.error : "unknown failure", 1); }
    else {
        cb_puts(&out, "\"status\": \"done\"");
        for (size_t i = 0; i < res->n; i++) { cb_puts(&out, ", "); pv_quote(&out, res->keys[i], 1); cb_puts(&out, ": "); pv_emit(&out, res->items[i], 1); }
    }
    cb_puts(&out, "}\n");
    if (!out.bad && out.p) fputs(out.p, stdout);
    fflush(stdout);
    if (rc) fprintf(stderr, "closeup records: %s\n", cp.error[0] ? cp.error : "unknown failure");
    free(out.p);
    Arena_dispose(&cp.arena);
    return rc || out.bad ? 1 : 0;
}

/* ------------------------------------------------------------------------------------------- the selftest */

/* the unbounded wait's test: cp_hist_wait_report's quiet start, and the holder let go from the waiter's own poll */
typedef struct CpHistTest {
    CpHistWait w;
    CpLock *holder;
    double t0;
    int calls;
} CpHistTest;

static void cp_hist_test_wait(void *ctx)
{
    CpHistTest *t = (CpHistTest *)ctx;
    t->calls++;
    cp_hist_wait_report(&t->w);
    if (ves_clock_sec() - t->t0 >= 0.3) cp_unlock(t->holder);
}

#ifdef _WIN32
/* the publication's test (2026-11-25): a second handle holds explorations/workspace.lock and lets go after 1.5 s */
static DWORD WINAPI cp_publish_lock_test_release(LPVOID arg)
{
    Sleep(1500);
    cp_unlock((CpLock *)arg);
    return 0;
}

/* the config lock's test (2026-11-22): its live holder lets go after 2.5 s, from a second thread (the PID lock has no
 * poll hook); the file may be open in the waiter's read for a moment, so the remove retries */
static DWORD WINAPI cp_config_lock_test_release(LPVOID arg)
{
    const char *path = (const char *)arg;
    Sleep(2500);
    for (int i = 0; i < 200 && remove(path) != 0; i++) Sleep(25);
    return 0;
}

/* the replace wait's test (2026-11-29): a reader that holds the record without delete sharing lets go 0.3 s after the
 * writer says it waits (its first status line; at most 30 s on), so a slow flush of the temporary on a busy disk cannot
 * put the replace after the release */
typedef struct CpReplaceTestReader { HANDLE h; long notes0; } CpReplaceTestReader;
static DWORD WINAPI cp_replace_test_release(LPVOID arg)
{
    CpReplaceTestReader *r = (CpReplaceTestReader *)arg;
    for (int i = 0; i < 600 && InterlockedCompareExchange(&cp_replace_notes, 0, 0) == r->notes0; i++) Sleep(50);
    Sleep(300);
    CloseHandle(r->h);
    return 0;
}
#endif

static int cp_records_selftest(const char *dir)
{
    int fails = 0;
    Cp cp;
    memset(&cp, 0, sizeof cp);
    cp.arena = Arena_new();
    Arena_T a = cp.arena;
    char *ws = cp_ff_fmt(a, "%s/records_ws", dir);
    char *cu = cp_ff_fmt(a, "%s/closeups/cu20261031T000000Z_abcdef", ws);
    if (cp_mkdir_p(cu)) return 1;
    fails += cpbf_put(cp_ff_fmt(a, "%s/request.json", cu), "{\"line\": \"L\", \"page_box\": [1, 2, 30, 40]}");
    fails += cpbf_put(cp_ff_fmt(a, "%s/state.json", cu), "{\"id\": \"cu20261031T000000Z_abcdef\", \"line\": \"L\", \"state\": \"staged\"}");
    /* set_state: the state updated and stamped, the line's history published */
    Pv *kw = pv_dict(a), *s = NULL;
    pv_set(a, kw, "state", pv_str(a, "accepting"));
    pv_set(a, kw, "error", pv_none(a));
    if (cp_set_state(&cp, cu, kw, "2026-10-31T12:00:00+00:00", &s) || !s ||
        strcmp(cp_bf_str(s, "state"), "accepting") || strcmp(cp_bf_str(s, "updated_utc"), "2026-10-31T12:00:00+00:00")) {
        fprintf(stderr, "[selftest] records set_state: %s\n", cp.error);
        fails++;
    }
    char key[17];
    cp_hist_key("L", key);
    int miss = 0;
    Pv *doc = cp_rec_read(&cp, cp_ff_fmt(a, "%s/history/%s.json", ws, key), &miss);
    const Pv *cus = doc ? pv_get(doc, "closeups") : NULL;
    if (miss || !cus || cus->n != 1 || strcmp(cp_bf_str(cus->items[0], "state"), "accepting") ||
        pv_num(pv_get(cus->items[0], "source_width")) != 30 || pv_num(pv_get(cus->items[0], "share")) != -1) {
        fprintf(stderr, "[selftest] records: the line's history is not the request's summary\n");
        fails++;
    }
    /* a cancelled draft is never resurrected: state / error / failed_step dropped, the rest kept */
    pv_set(a, kw, "cancel_requested", pv_bool(a, 1));
    pv_set(a, kw, "state", pv_str(a, "cancelled"));
    fails += cp_set_state(&cp, cu, kw, "2026-10-31T12:00:01+00:00", &s) != 0;
    Pv *kw2 = pv_dict(a);
    pv_set(a, kw2, "state", pv_str(a, "staged"));
    pv_set(a, kw2, "note", pv_str(a, "late"));
    if (cp_set_state(&cp, cu, kw2, "2026-10-31T12:00:02+00:00", &s) || strcmp(cp_bf_str(s, "state"), "cancelled") || !pv_get(s, "note")) {
        fprintf(stderr, "[selftest] records: a late worker resurrected a cancelled draft\n");
        fails++;
    }
    /* the byte lock: an exclusive holder excludes another one at once, a shared one admits another shared */
    CpLock l1, l2;
    char *lp = cp_ff_fmt(a, "%s/x.lock", ws);
    if (cp_lock(&cp, lp, 0, 0, &l1)) fails++;
    else {
        if (cp_lock(&cp, lp, 0, 0, &l2) != CP_LOCK_BUSY) { fprintf(stderr, "[selftest] records: a second exclusive lock was granted\n"); fails++; cp_unlock(&l2); }
        cp_unlock(&l1);
    }
    /* the unbounded wait: a held lock waited out (here its holder lets go after ~0.3 s), silent for its first 2 s */
    cp.error[0] = 0;
    if (cp_lock(&cp, lp, 0, 0, &l1)) fails++;
    else {
        CpHistTest t = {{"the selftest lock", -1.0, -1.0}, &l1, ves_clock_sec(), 0};
        int rc = cp_lock_wait(&cp, lp, -1, 0, &l2, cp_hist_test_wait, &t);
        const double took = ves_clock_sec() - t.t0;
        if (rc || took < 0.25 || t.calls < 3 || t.w.last >= 0) {
            fprintf(stderr, "[selftest] records: the unbounded wait (rc %d, %.2f s, %d polls, reported %d): %s\n", rc, took, t.calls,
                    t.w.last >= 0, cp.error);
            fails++;
        }
        if (!rc) cp_unlock(&l2);
        cp_unlock(&l1);
    }
    cp.error[0] = 0;
    if (cp_lock(&cp, lp, 0, 1, &l1)) fails++;
    else {
        if (cp_lock(&cp, lp, 0, 1, &l2)) { fprintf(stderr, "[selftest] records: two shared locks did not coexist\n"); fails++; }
        else cp_unlock(&l2);
        cp_unlock(&l1);
    }
    /* (2026-11-22) closeups/config.lock (edit_config: an accept's put_patch, a discard's remove_preview) waits out a LIVE
     * holder however long it holds; a bounded wait on the same holder gives up, so the holder really is live */
    const double config_wait = CP_CONFIG_LOCK_WAIT_S;
    if (!(config_wait < 0)) {
        fprintf(stderr, "[selftest] records: the config lock's wait is bounded (%g s)\n", config_wait);
        fails++;
    }
#ifdef _WIN32
    {
        char *cl = cp_ff_fmt(a, "%s/closeups/config.lock", ws);
        char held[200] = "";
        cp_pid_text(held, sizeof held, "2026-11-22T12:00:00+00:00");
        CpPidLock pl;
        memset(&pl, 0, sizeof pl);
        if (cpbf_put(cl, held)) fails++;
        else {
            cp.error[0] = 0;
            int rc = cp_pidlock_enter(&cp, cl, 0.5, "2026-11-22T12:00:01+00:00", &pl);
            if (rc == CP_OK || !strstr(cp.error, "still locked after")) {
                fprintf(stderr, "[selftest] records: a bounded wait on a live config lock holder did not give up (rc %d): %s\n",
                        rc, cp.error);
                fails++;
                if (rc == CP_OK) cp_pidlock_exit(&pl);
            }
            HANDLE th = CreateThread(NULL, 0, cp_config_lock_test_release, cl, 0, NULL);
            if (!th) {
                fprintf(stderr, "[selftest] records: cannot start the config lock's releaser\n");
                fails++;
                remove(cl);
            } else {
                cp.error[0] = 0;
                const double t0 = ves_clock_sec();
                rc = cp_pidlock_enter(&cp, cl, CP_CONFIG_LOCK_WAIT_S, "2026-11-22T12:00:02+00:00", &pl);
                const double took = ves_clock_sec() - t0;
                WaitForSingleObject(th, INFINITE);
                CloseHandle(th);
                if (rc != CP_OK || took < 2.0) {
                    fprintf(stderr, "[selftest] records: the config lock did not wait out its live holder (rc %d, %.2f s): %s\n",
                            rc, took, cp.error);
                    fails++;
                }
                if (rc == CP_OK) cp_pidlock_exit(&pl);
            }
        }
    }
#else
    fprintf(stderr, "[selftest] records: the config lock's live-holder wait needs Win32 threads; checked the constant only\n");
#endif
    /* (2026-11-25) a PID lock's wait reads as closeup_splice.Lock's (config.lock named, with its holder), the whole-workspace
     * lock's as before; both are "Waiting for the sheet lock" in the annotator */
    {
        static const struct { const char *path, *held; double wait_s; int secs; const char *want; } notes[] = {
            {"W/closeups/config.lock", "1234 2026-11-25T18:30:02.123456+00:00 134401018457493406", -1, 30,
             "Waiting for its turn at config.lock, held by pid 1234 since 18:30:02 UTC (30 s)"},
            {"W\\closeups\\config.lock", "1234 2026-11-25T18:30:02+00:00 0", 900, 60,
             "Waiting for its turn at config.lock, held by pid 1234 since 18:30:02 UTC (60 s of at most 900 s)"},
            {"W/closeups/config.lock", "", -1, 0, "Waiting for its turn at config.lock, held by another writer (0 s)"},
            {"W/closeups/workspace.lock", "1234 2026-11-25T18:30:02+00:00 0", -1, 90, "Waiting for another workspace writer (90 s)"},
        };
        for (size_t i = 0; i < sizeof notes / sizeof notes[0]; i++) {
            char got[400];
            cp_pidlock_note(got, sizeof got, notes[i].path, notes[i].held, notes[i].wait_s, notes[i].secs);
            if (strcmp(got, notes[i].want)) {
                fprintf(stderr, "[selftest] records: a lock wait reads \"%s\", not \"%s\"\n", got, notes[i].want);
                fails++;
            }
        }
    }
    /* (2026-11-25) publish_region waits out a live holder of explorations/workspace.lock (its 30 s limit failed a close-up's
     * stage after the append), then lists the region; a bounded wait on the same holder gives up, so it really was held */
    const double publish_wait = CP_PUBLISH_LOCK_WAIT_S;
    if (!(publish_wait < 0)) {
        fprintf(stderr, "[selftest] records: the publication's wait is bounded (%g s)\n", publish_wait);
        fails++;
    }
#ifdef _WIN32
    {
        char *pws = cp_ff_fmt(a, "%s/publish_ws", dir);
        char *wl = cp_ff_fmt(a, "%s/explorations/workspace.lock", pws);
        CpLock holder, probe;
        if (cp_mkdir_p(cp_ff_fmt(a, "%s/explorations", pws)) ||
            cpbf_put(cp_ff_fmt(a, "%s/workspace.json", pws), "{\"regions\": [{\"name\": \"A\", \"dir\": \"regions/A\"}]}")) {
            fprintf(stderr, "[selftest] records: cannot make the publication's workspace\n");
            fails++;
        } else if (cp_lock(&cp, wl, 0, 0, &holder)) {
            fprintf(stderr, "[selftest] records: cannot hold the publication's lock: %s\n", cp.error);
            fails++;
        } else {
            cp.error[0] = 0;
            if (cp_lock(&cp, wl, 0.3, 0, &probe) != CP_LOCK_BUSY) {
                fprintf(stderr, "[selftest] records: a bounded wait on the held publication lock did not give up\n");
                fails++;
                cp_unlock(&probe);
            }
            HANDLE th = CreateThread(NULL, 0, cp_publish_lock_test_release, &holder, 0, NULL);
            if (!th) {
                fprintf(stderr, "[selftest] records: cannot start the publication lock's releaser\n");
                fails++;
                cp_unlock(&holder);
            } else {
                Pv *region = pv_dict(a);
                pv_set(a, region, "name", pv_str(a, "B"));
                pv_set(a, region, "dir", pv_str(a, "regions/B"));
                cp.error[0] = 0;
                const double t0 = ves_clock_sec();
                int rc = cp_publish_region(&cp, pws, region);
                const double took = ves_clock_sec() - t0;
                WaitForSingleObject(th, INFINITE);
                CloseHandle(th);
                int miss2 = 0;
                Pv *spec = cp_rec_read(&cp, cp_ff_fmt(a, "%s/workspace.json", pws), &miss2);
                const Pv *regs = spec ? pv_get(spec, "regions") : NULL;
                if (rc != CP_OK || took < 1.0 || miss2 || !regs || regs->n != 2 || strcmp(cp_bf_str(regs->items[1], "name"), "B")) {
                    fprintf(stderr, "[selftest] records: publish_region did not wait out its live holder and list the region "
                            "(rc %d, %.2f s): %s\n", rc, took, cp.error);
                    fails++;
                }
            }
        }
    }
    /* (2026-11-29) write_json_atomic waits out a reader that holds the record without delete sharing, past the quick
     * window (shortened here to 0.2 s, so the slow poll and its status line run), and gives up on a reader that never
     * lets go with the file and its holder (this process) named, the old content kept and no temporary left */
    {
        const double quick0 = cp_replace_quick_s, wait0 = cp_replace_wait_s;
        char *rdir = cp_ff_fmt(a, "%s/replace_wait", dir), *rp = cp_ff_fmt(a, "%s/replace_wait/value.json", dir);
        HANDLE reader = INVALID_HANDLE_VALUE;
        if (cp_mkdir_p(rdir) || cpbf_put(rp, "{\"v\": 0}\n") ||
            (reader = CreateFileA(rp, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL, OPEN_EXISTING,
                                  FILE_ATTRIBUTE_NORMAL, NULL)) == INVALID_HANDLE_VALUE) {
            fprintf(stderr, "[selftest] records: cannot set up the replace wait's reader\n");
            fails++;
        } else {
            cp_replace_quick_s = 0.2;
            Pv *v1 = pv_dict(a);
            pv_set(a, v1, "v", pv_int(a, 1));
            CpReplaceTestReader held = {reader, InterlockedCompareExchange(&cp_replace_notes, 0, 0)};
            HANDLE th = CreateThread(NULL, 0, cp_replace_test_release, &held, 0, NULL);
            if (!th) {
                CloseHandle(reader);
                fprintf(stderr, "[selftest] records: cannot start the replace wait's releaser\n");
                fails++;
            } else {
                cp.error[0] = 0;
                const double t0 = ves_clock_sec();
                int rc = cp_write_json_atomic(&cp, rp, v1, 1, 0);
                const double took = ves_clock_sec() - t0;
                WaitForSingleObject(th, INFINITE);
                CloseHandle(th);
                const long notes = InterlockedCompareExchange(&cp_replace_notes, 0, 0) - held.notes0;
                int miss_r = 0;
                Pv *got = cp_rec_read(&cp, rp, &miss_r);
                const Pv *gv = got ? pv_get(got, "v") : NULL;
                if (rc != CP_OK || took < 0.4 || notes < 1 || miss_r || !gv || gv->i != 1) {
                    fprintf(stderr, "[selftest] records: a held record was not waited out and replaced (rc %d, %.2f s, "
                            "%ld notes): %s\n", rc, took, notes, cp.error);
                    fails++;
                }
            }
            cp_replace_wait_s = 0.6;                     /* a reader that never lets go: the bounded wait gives up */
            HANDLE stuck = CreateFileA(rp, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL, OPEN_EXISTING,
                                       FILE_ATTRIBUTE_NORMAL, NULL);
            Pv *v2 = pv_dict(a);
            pv_set(a, v2, "v", pv_int(a, 2));
            cp.error[0] = 0;
            int rc2 = stuck == INVALID_HANDLE_VALUE ? CP_OK : cp_write_json_atomic(&cp, rp, v2, 1, 0);
            char err[sizeof cp.error];
            snprintf(err, sizeof err, "%s", cp.error);
            if (stuck != INVALID_HANDLE_VALUE) CloseHandle(stuck);
            char pid[48];
            snprintf(pid, sizeof pid, "(pid %lu)", (unsigned long)GetCurrentProcessId());
            int miss3 = 0;
            Pv *kept = cp_rec_read(&cp, rp, &miss3);
            const Pv *kv = kept ? pv_get(kept, "v") : NULL;
            WIN32_FIND_DATAA fd;
            HANDLE ff = FindFirstFileA(cp_ff_fmt(a, "%s/*.tmp", rdir), &fd);
            const int temp_left = ff != INVALID_HANDLE_VALUE;
            if (temp_left) FindClose(ff);
            if (stuck == INVALID_HANDLE_VALUE || rc2 == CP_OK || strncmp(err, "PermissionError: [WinError ", 27) ||
                !strstr(err, "replacing ") || !strstr(err, "still open after") || !strstr(err, pid) || miss3 || !kv ||
                kv->i != 1 || temp_left) {
                fprintf(stderr, "[selftest] records: a stuck reader did not fail the replace with the file and its holder "
                        "named, the old record kept (rc %d, temporary left %d): %s\n", rc2, temp_left, err);
                fails++;
            }
        }
        cp_replace_quick_s = quick0;
        cp_replace_wait_s = wait0;
    }
#endif
    Arena_dispose(&cp.arena);
    fprintf(stderr, "[selftest] closeup records: set_state, history, cancel rule, byte locks, unbounded wait, config lock wait, "
            "lock wait notes, publication wait, replace wait: %s (%d failures)\n", fails ? "FAIL" : "PASS", fails);
    return fails;
}
