/* The annotator's immutable history in C (closeup_place.c; 2026-10-31, the user: "get closeup_splice.py out of python"):
 * annotator_artifacts.snapshot_region (a strip's original baseline reused, or a version copied into
 * region_history/<sha256(name)[:20]>/<identity>/ and published as a read-only region), publish_region,
 * retire_strip_comparison, and history_cleanup.prune_home_locked (interrupted copies reaped, never through a reparse
 * point), with the same files, receipts and locks as the Python, which the accept controller uses before it changes a
 * line.  Paths in records are Python's str(Path) on this machine (backslashes on Windows). */

/* ------------------------------------------------------------------------------------------- paths */

#ifndef _WIN32
#include <sys/statvfs.h>
#endif

#ifdef _WIN32
#define CP_SEP '\\'
#else
#define CP_SEP '/'
#endif

/* str(Path(p)): the platform's separator, repeated separators and '.' parts dropped, no trailing separator */
static char *cp_pnorm(Arena_T a, const char *p)
{
    size_t n = strlen(p);
    char *o = ARENA_ALLOC(a, n + 2), *w = o;
    const char *s = p;
#ifdef _WIN32
    if (n >= 2 && p[1] == ':') { *w++ = p[0]; *w++ = ':'; s += 2; }
#endif
    int rooted = *s == '/' || *s == '\\';
    if (rooted) *w++ = CP_SEP;
    while (*s) {
        while (*s == '/' || *s == '\\') s++;
        size_t k = strcspn(s, "/\\");
        if (!k) break;
        if (!(k == 1 && s[0] == '.')) {
            if (w > o && w[-1] != CP_SEP && !(w - o == 2 && o[1] == ':' && !rooted)) *w++ = CP_SEP;
            memcpy(w, s, k);
            w += k;
        }
        s += k;
    }
    if (w == o) *w++ = '.';
    *w = 0;
    return o;
}

static int cp_pabs(const char *y)
{
#ifdef _WIN32
    return (y[0] && y[1] == ':') || y[0] == '/' || y[0] == '\\';
#else
    return y[0] == '/';
#endif
}

/* str(Path(x) / y): y itself when it is absolute (Path's joining), else x and y with one separator */
static char *cp_pj(Arena_T a, const char *x, const char *y)
{
    if (cp_pabs(y)) return cp_pnorm(a, y);
    return cp_pnorm(a, cp_ff_fmt(a, "%s/%s", x, y));
}

/* stat(): size and st_mtime_ns; -1 when it is not a regular file */
static int cp_stamp(const char *path, long long *size, long long *mtime_ns)
{
#ifdef _WIN32
    WIN32_FILE_ATTRIBUTE_DATA fa = {0};
    wchar_t *wide = cp_lb_winpath(path);
    int ok = wide && GetFileAttributesExW(wide, GetFileExInfoStandard, &fa);
    free(wide);
    if (!ok || (fa.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) return -1;
    *size = (long long)(((unsigned long long)fa.nFileSizeHigh << 32) | fa.nFileSizeLow);
    unsigned long long t = ((unsigned long long)fa.ftLastWriteTime.dwHighDateTime << 32) | fa.ftLastWriteTime.dwLowDateTime;
    *mtime_ns = ((long long)t - 116444736000000000LL) * 100;
    return 0;
#else
    struct stat st;
    if (stat(path, &st) || !S_ISREG(st.st_mode)) return -1;
    *size = (long long)st.st_size;
    *mtime_ns = (long long)st.st_mtim.tv_sec * 1000000000LL + st.st_mtim.tv_nsec;
    return 0;
#endif
}

/* a reparse point (a symlink or a junction): the tree under it is never walked or deleted */
static int cp_is_link(const char *path)
{
#ifdef _WIN32
    DWORD a = GetFileAttributesA(path);
    return a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_REPARSE_POINT);
#else
    struct stat st;
    return !lstat(path, &st) && S_ISLNK(st.st_mode);
#endif
}

typedef struct CpFiles { char **v; size_t n, cap; } CpFiles;

static void cp_files_add(Arena_T a, CpFiles *f, char *s)
{
    if (f->n == f->cap) {
        size_t cap = f->cap ? 2 * f->cap : 64;
        char **w = ARENA_ALLOC(a, cap * sizeof *w);
        if (f->n) memcpy(w, f->v, f->n * sizeof *w);
        f->v = w;
        f->cap = cap;
    }
    f->v[f->n++] = s;
}

/* every regular file under dir (rglob('*'), files only); *link set when a reparse point lies in the tree; rel parts
 * kept relative (rel_out) */
static int cp_walk(Arena_T a, const char *dir, const char *rel, CpFiles *out, CpFiles *rels, int *link, long long *bytes)
{
#ifdef _WIN32
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA(cp_ff_fmt(a, "%s\\*", dir), &fd);
    if (h == INVALID_HANDLE_VALUE) return 0;
    do {
        if (!strcmp(fd.cFileName, ".") || !strcmp(fd.cFileName, "..")) continue;
        char *p = cp_pj(a, dir, fd.cFileName), *r = *rel ? cp_pj(a, rel, fd.cFileName) : cp_strdup(a, fd.cFileName);
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) { *link = 1; continue; }
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) { cp_walk(a, p, r, out, rels, link, bytes); continue; }
        cp_files_add(a, out, p);
        if (rels) cp_files_add(a, rels, r);
        if (bytes) *bytes += (long long)(((unsigned long long)fd.nFileSizeHigh << 32) | fd.nFileSizeLow);
    } while (FindNextFileA(h, &fd));
    FindClose(h);
#else
    DIR *d = opendir(dir);
    struct dirent *e;
    while (d && (e = readdir(d)) != NULL) {
        if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) continue;
        char *p = cp_pj(a, dir, e->d_name), *r = *rel ? cp_pj(a, rel, e->d_name) : cp_strdup(a, e->d_name);
        struct stat st;
        if (lstat(p, &st)) continue;
        if (S_ISLNK(st.st_mode)) { *link = 1; continue; }
        if (S_ISDIR(st.st_mode)) { cp_walk(a, p, r, out, rels, link, bytes); continue; }
        cp_files_add(a, out, p);
        if (rels) cp_files_add(a, rels, r);
        if (bytes) *bytes += (long long)st.st_size;
    }
    if (d) closedir(d);
#endif
    return 0;
}

/* shutil.rmtree of a tree already proven free of reparse points */
static int cp_rmtree(Arena_T a, const char *dir)
{
    CpFiles files = {0};
    int link = 0;
    cp_walk(a, dir, "", &files, NULL, &link, NULL);
    if (link) return -1;
    for (size_t i = 0; i < files.n; i++) {
#ifdef _WIN32
        wchar_t *wide = cp_lb_winpath(files.v[i]);
        if (wide) DeleteFileW(wide);
        free(wide);
#else
        remove(files.v[i]);
#endif
    }
    /* directories, deepest first: walk again collecting them */
    for (int pass = 0; pass < 64; pass++) {
#ifdef _WIN32
        if (RemoveDirectoryA(dir)) return 0;
        WIN32_FIND_DATAA fd;
        HANDLE h = FindFirstFileA(cp_ff_fmt(a, "%s\\*", dir), &fd);
        if (h == INVALID_HANDLE_VALUE) return -1;
        do {
            if (!strcmp(fd.cFileName, ".") || !strcmp(fd.cFileName, "..")) continue;
            if ((fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) && !(fd.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT))
                cp_rmtree(a, cp_pj(a, dir, fd.cFileName));
        } while (FindNextFileA(h, &fd));
        FindClose(h);
#else
        if (!rmdir(dir)) return 0;
        DIR *d = opendir(dir);
        struct dirent *e;
        while (d && (e = readdir(d)) != NULL) {
            if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) continue;
            char *p = cp_pj(a, dir, e->d_name);
            struct stat st;
            if (!lstat(p, &st) && S_ISDIR(st.st_mode)) cp_rmtree(a, p);
        }
        if (d) closedir(d);
#endif
    }
    return -1;
}

/* Path ordering on Windows: part by part, case-folded (sorted(home.glob(...)), sorted(labels.glob(...))) */
static int cp_path_cmp(const void *x, const void *y)
{
    const char *p = *(const char *const *)x, *q = *(const char *const *)y;
    for (;;) {
        size_t a = strcspn(p, "/\\"), b = strcspn(q, "/\\");
        size_t n = a < b ? a : b;
        for (size_t i = 0; i < n; i++) {
#ifdef _WIN32
            int c = tolower((unsigned char)p[i]) - tolower((unsigned char)q[i]);
#else
            int c = (unsigned char)p[i] - (unsigned char)q[i];
#endif
            if (c) return c;
        }
        if (a != b) return a < b ? -1 : 1;
        p += a;
        q += b;
        if (!*p || !*q) return *p ? 1 : *q ? -1 : 0;
        p++;
        q++;
    }
}

/* ------------------------------------------------------------------------------------------- records */

/* json_safe(value): every non-finite float None */
static Pv *cp_json_safe(Arena_T a, const Pv *v) { return cp_hist_safe(a, v); }

/* annotator_artifacts.write: write_json_atomic(json_safe(value), allow_nan=False) */
static int cp_art_write(Cp *cp, const char *path, const Pv *v)
{
    return cp_write_json_atomic(cp, path, cp_json_safe(cp->arena, v), 0, 1);
}

/* (2026-11-25) publish_region waits for its turn at explorations/workspace.lock, without a limit, as
 * annotator_artifacts.publish_region does since 11-25 (its 30 s default failed close-up cu20261124T041203Z_bd4ffb's
 * stage after its sheet-volume append; the user, 11-20: "close-ups should not fail waiting on the lock"). The lock's
 * holders only merge workspace.json and take no other lock while they hold it, so the wait cannot close a cycle. While
 * it waits the job claims CP_WAIT_CLAIM_GB and says so on its status line every 30 s. CP_PUBLISH_LOCK_WAIT_S is in
 * closeup_place_records.inc, beside CP_CONFIG_LOCK_WAIT_S (its selftest reads it). */
typedef struct CpPubWait { Cp *cp; double t0, next; int waited; CpWaitClaim claim; } CpPubWait;

static void cp_publish_on_wait(void *ctx)
{
    CpPubWait *w = (CpPubWait *)ctx;
    double now = ves_clock_sec();
    if (!w->waited) {
        w->waited = 1;
        w->t0 = w->next = now;
        cp_wait_lower(w->cp, &w->claim);
    }
    if (now >= w->next) {
        char note[200];
        snprintf(note, sizeof note, "Waiting for its turn at workspace.lock (%d s)", (int)(now - w->t0));
        cp_report(note);
        w->next = now + 30;
    }
}

/* publish_region(workspace, region): the region (re)listed last in workspace.json, under explorations/workspace.lock */
static int cp_publish_region(Cp *cp, const char *ws, Pv *region)
{
    Arena_T a = cp->arena;
    CpLock lk;
    CpPubWait pw;
    memset(&pw, 0, sizeof pw);
    pw.cp = cp;
    pw.claim = cp_wait_claim("it waits for workspace.lock");
    int rc = cp_lock_wait(cp, cp_pj(a, cp_pj(a, ws, "explorations"), "workspace.lock"), CP_PUBLISH_LOCK_WAIT_S, 0, &lk,
                          cp_publish_on_wait, &pw);
    cp_wait_restore(cp, &pw.claim);
    if (pw.waited) {
        char note[200];
        snprintf(note, sizeof note, "Got its turn at workspace.lock after %d s", (int)(ves_clock_sec() - pw.t0));
        cp_report(note);
    }
    if (rc) return rc;
    int miss = 0;
    char *wsj = cp_pj(a, ws, "workspace.json");
    Pv *spec = cp_rec_read(cp, wsj, &miss);
    const Pv *regions = spec ? pv_get(spec, "regions") : NULL, *name = pv_get(region, "name");
    if (!spec || miss || !regions || regions->kind != PV_LIST || !name || name->kind != PV_STR) {
        cp_unlock(&lk);
        return spec ? cp_fail(cp, "KeyError: 'regions'") : CP_ERROR;
    }
    const Pv *old = NULL;
    for (size_t i = 0; i < regions->n && !old; i++) {
        const Pv *r = regions->items[i], *rn = r && r->kind == PV_DICT ? pv_get(r, "name") : NULL;
        if (rn && rn->kind == PV_STR && !strcmp(rn->s, name->s)) old = r;
    }
    if (old) {
        const Pv *od = pv_get(old, "dir"), *nd = pv_get(region, "dir");
        if (od && nd && od->kind == PV_STR && nd->kind == PV_STR) {
            char ra[2400], rb[2400];
#ifdef _WIN32
            GetFullPathNameA(cp_pj(a, ws, od->s), sizeof ra, ra, NULL);
            GetFullPathNameA(cp_pj(a, ws, nd->s), sizeof rb, rb, NULL);
            int differ = _stricmp(ra, rb);
#else
            snprintf(ra, sizeof ra, "%s", cp_pj(a, ws, od->s));
            snprintf(rb, sizeof rb, "%s", cp_pj(a, ws, nd->s));
            int differ = strcmp(ra, rb);
#endif
            if (differ) { cp_unlock(&lk); return cp_fail(cp, "ValueError: A preview name already belongs to a different artifact."); }
        }
        const Pv *ov = pv_get(old, "view"), *nv = pv_get(region, "view");
        int same = 1;
        static const char *const wh[2] = {"width", "height"};
        for (int k = 0; k < 2; k++) {
            const Pv *x = pv_get(region, wh[k]), *y = pv_get(old, wh[k]);
            same &= (!x && !y) || (x && y && pv_equal(x, y));
        }
        if (!cp_lb_truthy(nv) && cp_lb_truthy(ov) && same) {
            Pv *r2 = pv_dict(a);
            for (size_t i = 0; i < region->n; i++) pv_set(a, r2, region->keys[i], region->items[i]);
            pv_set(a, r2, "view", (Pv *)ov);
            region = r2;
        }
    }
    Pv *nr = pv_list(a);
    for (size_t i = 0; i < regions->n; i++) {
        const Pv *r = regions->items[i], *rn = r && r->kind == PV_DICT ? pv_get(r, "name") : NULL;
        if (!(rn && rn->kind == PV_STR && !strcmp(rn->s, name->s))) pv_append(a, nr, (Pv *)r);
    }
    pv_append(a, nr, region);
    pv_set(a, spec, "regions", nr);
    rc = cp_art_write(cp, wsj, spec);
    cp_unlock(&lk);
    return rc;
}

/* retire_strip_comparison(review, baseline) */
static Pv *cp_retire_strip_comparison(Arena_T a, const Pv *review, const Pv *baseline)
{
    Pv *o = pv_dict(a);
    for (size_t i = 0; i < review->n; i++) pv_set(a, o, review->keys[i], review->items[i]);
    const Pv *os = pv_get(review, "original_schema");
    if (!os) os = pv_get(review, "schema");
    pv_set(a, o, "schema", pv_str(a, "annotator-comparison-retired-v1"));
    pv_set(a, o, "original_schema", os ? (Pv *)os : pv_none(a));
    const Pv *reg = pv_get(baseline, "region");
    pv_set(a, o, "baseline", reg ? pv_get(reg, "name") : pv_none(a));
    pv_set(a, o, "reason", pv_str(a, "Comparison needs rebuilding against the original strip without close-ups."));
    return o;
}

/* ------------------------------------------------------------------------------------------- the baseline */

static int cp_has_stack(Cp *cp, const char *dir)
{
    int miss = 0;
    if (cp_is_file(cp_pj(cp->arena, dir, "stack.npy"))) return 1;
    Pv *r = cp_rec_read(cp, cp_pj(cp->arena, dir, "region.json"), &miss);
    cp->error[0] = 0;
    const Pv *st = r && !miss ? pv_get(r, "stack") : NULL;
    return st && st->kind == PV_STR && !strcmp(st->s, "window");
}

static int cp_path_eq(Arena_T a, const char *x, const char *y)
{
    char ra[2400], rb[2400];
#ifdef _WIN32
    if (!GetFullPathNameA(x, sizeof ra, ra, NULL) || !GetFullPathNameA(y, sizeof rb, rb, NULL)) return 0;
    size_t n = strlen(ra), m = strlen(rb);
    while (n > 3 && (ra[n - 1] == '\\')) ra[--n] = 0;
    while (m > 3 && (rb[m - 1] == '\\')) rb[--m] = 0;
    (void)a;
    return !_stricmp(ra, rb);
#else
    if (!realpath(x, ra) || !realpath(y, rb)) return 0;
    (void)a;
    return !strcmp(ra, rb);
#endif
}

/* _strip_baseline(workspace, home, name): a complete strip without close-ups among home's receipts, or NULL */
static Pv *cp_strip_baseline(Cp *cp, const char *ws, const char *home, const char *name)
{
    Arena_T a = cp->arena;
    CpFiles cand = {0};
    char *orig = cp_pj(a, home, "original.json");
    if (cp_is_file(orig)) cp_files_add(a, &cand, orig);
    CpFiles subs = {0};
#ifdef _WIN32
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA(cp_ff_fmt(a, "%s\\*", home), &fd);
    if (h != INVALID_HANDLE_VALUE) {
        do {
            if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) || !strcmp(fd.cFileName, ".") || !strcmp(fd.cFileName, "..")) continue;
            char *s = cp_pj(a, cp_pj(a, home, fd.cFileName), "snapshot.json");
            if (cp_is_file(s)) cp_files_add(a, &subs, s);
        } while (FindNextFileA(h, &fd));
        FindClose(h);
    }
#else
    DIR *d = opendir(home);
    struct dirent *e;
    while (d && (e = readdir(d)) != NULL) {
        if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) continue;
        char *s = cp_pj(a, cp_pj(a, home, e->d_name), "snapshot.json");
        if (cp_is_file(s)) cp_files_add(a, &subs, s);
    }
    if (d) closedir(d);
#endif
    qsort(subs.v, subs.n, sizeof *subs.v, cp_path_cmp);
    for (size_t i = 0; i < subs.n; i++) cp_files_add(a, &cand, subs.v[i]);
    for (size_t i = 0; i < cand.n; i++) {
        int miss = 0;
        Pv *receipt = cp_rec_read(cp, cand.v[i], &miss);
        if (!receipt) return NULL;
        const Pv *src = pv_get(receipt, "source"), *reg = pv_get(receipt, "region");
        if (!src || src->kind != PV_STR || strcmp(src->s, name)) continue;
        const Pv *dir = reg && reg->kind == PV_DICT ? pv_get(reg, "dir") : NULL;
        if (!dir || dir->kind != PV_STR) { cp_fail(cp, "KeyError: 'dir'"); return NULL; }
        char *dest = cp_pj(a, ws, dir->s);
        char *dp = cp_ff_fmt(a, "%s/..", dest), *dpp = cp_ff_fmt(a, "%s/../..", dest);
        if (!cp_path_eq(a, dpp, home) || !cp_is_file(cp_pj(a, dp, "snapshot.json"))) continue;
        if (!cp_is_file(cp_pj(a, dest, "region.json")) || !cp_is_file(cp_pj(a, dest, "valid.png")) || !cp_has_stack(cp, dest)) continue;
        Pv *info = cp_rec_read(cp, cp_pj(a, dest, "region.json"), &miss);
        if (!info) return NULL;
        int closeups = cp_lb_truthy(pv_get(info, "closeups")) || cp_lb_truthy(pv_get(info, "preview"));
        const Pv *frs = pv_get(info, "fragments");
        for (size_t k = 0; frs && frs->kind == PV_LIST && k < frs->n && !closeups; k++)
            closeups = frs->items[k]->kind == PV_DICT && cp_lb_truthy(pv_get(frs->items[k], "closeup"));
        if (closeups) continue;
        return receipt;
    }
    return NULL;
}

/* ------------------------------------------------------------------------------------------- pruning */

/* prune_home_locked(workspace, home): every interrupted copy (<20 hex>.building_<8 hex>) without a receipt, outside the
 * catalogue and free of reparse points removed (the caller holds home's history.lock) */
static int cp_prune_home(Cp *cp, const char *ws, const char *home)
{
    Arena_T a = cp->arena;
    int miss = 0;
    Pv *spec = cp_rec_read(cp, cp_pj(a, ws, "workspace.json"), &miss);
    if (!spec || miss) return spec ? cp_fail(cp, "FileNotFoundError: workspace.json") : CP_ERROR;
    const char *hn = cp_base(home);
    int home_ok = strlen(hn) == 20;
    for (int j = 0; home_ok && j < 20; j++) home_ok = isxdigit((unsigned char)hn[j]) && !isupper((unsigned char)hn[j]);
    if (!home_ok || cp_is_link(cp_pj(a, ws, "region_history")) || cp_is_link(home))
        return cp_fail(cp, "ValueError: unsafe history home: %s", home);
    CpBuf refs = {0};                                          /* every catalogue string, '/' and casefolded */
    {
        Pv *stack[4096];
        size_t sp = 0;
        stack[sp++] = spec;
        while (sp) {
            const Pv *v = stack[--sp];
            if (!v) continue;
            if (v->kind == PV_STR) {
                char *s = cp_strdup(a, v->s);
                for (char *c = s; *c; c++) *c = *c == '\\' ? '/' : (char)tolower((unsigned char)*c);
                cb_puts(&refs, s);
                cb_put(&refs, "\n", 1);
            } else if ((v->kind == PV_LIST || v->kind == PV_DICT) && sp + v->n < 4096)
                for (size_t i = 0; i < v->n; i++) stack[sp++] = v->items[i];
        }
    }
    CpFiles kids = {0};
#ifdef _WIN32
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA(cp_ff_fmt(a, "%s\\*", home), &fd);
    if (h != INVALID_HANDLE_VALUE) {
        do { if (strcmp(fd.cFileName, ".") && strcmp(fd.cFileName, "..")) cp_files_add(a, &kids, cp_strdup(a, fd.cFileName)); } while (FindNextFileA(h, &fd));
        FindClose(h);
    }
#else
    DIR *d = opendir(home);
    struct dirent *e;
    while (d && (e = readdir(d)) != NULL) if (strcmp(e->d_name, ".") && strcmp(e->d_name, "..")) cp_files_add(a, &kids, cp_strdup(a, e->d_name));
    if (d) closedir(d);
#endif
    for (size_t i = 0; i < kids.n; i++) {
        const char *k = kids.v[i];
        int ok = strlen(k) == 38 && !strncmp(k + 20, ".building_", 10);
        for (int j = 0; ok && j < 38; j++) if (j < 20 || j >= 30) ok = isxdigit((unsigned char)k[j]) && !isupper((unsigned char)k[j]);
        if (!ok) continue;
        char *p = cp_pj(a, home, k);
        if (cp_is_link(p) || !cp_is_dir(p) || cp_is_file(cp_pj(a, p, "snapshot.json"))) continue;
        char *n1 = cp_strdup(a, p), *n2 = cp_ff_fmt(a, "region_history/%s/%s", cp_base(home), k);
        for (char *c = n1; *c; c++) *c = *c == '\\' ? '/' : (char)tolower((unsigned char)*c);
        for (char *c = n2; *c; c++) *c = (char)tolower((unsigned char)*c);
        if ((refs.p && (strstr(refs.p, n1) || strstr(refs.p, n2)))) continue;   /* referenced by the catalogue */
        CpFiles f = {0};
        int link = 0;
        long long bytes = 0;
        cp_walk(a, p, "", &f, NULL, &link, &bytes);
        if (link) continue;                                    /* a reparse point: retained */
        if (cp_is_file(cp_pj(a, p, "snapshot.json"))) continue;
        if (!cp_rmtree(a, p)) {
            char note[200];
            snprintf(note, sizeof note, "Removed interrupted history copy: %.2f GiB", (double)bytes / (1024.0 * 1024 * 1024));
            cp_report(note);
        }
    }
    free(refs.p);
    return CP_OK;
}

/* ------------------------------------------------------------------------------------------- the snapshot */

/* region_label_files(workspace, name): this region's label files, not a longer (preview / history) name's */
static int cp_region_labels(Cp *cp, const char *ws, const char *name, CpFiles *out)
{
    Arena_T a = cp->arena;
    int miss = 0;
    Pv *spec = cp_rec_read(cp, cp_pj(a, ws, "workspace.json"), &miss);
    if (!spec || miss) return spec ? cp_fail(cp, "FileNotFoundError: workspace.json") : CP_ERROR;
    const Pv *regions = pv_get(spec, "regions");
    CpFiles kids = {0};
    size_t nl = strlen(name);
    for (size_t i = 0; regions && regions->kind == PV_LIST && i < regions->n; i++) {
        const Pv *rn = regions->items[i]->kind == PV_DICT ? pv_get(regions->items[i], "name") : NULL;
        if (rn && rn->kind == PV_STR && strcmp(rn->s, name) && !strncmp(rn->s, name, nl) && rn->s[nl] == '_')
            cp_files_add(a, &kids, cp_ff_fmt(a, "%s_", rn->s));
    }
    char *lab = cp_pj(a, ws, "labels");
    CpFiles found = {0};
#ifdef _WIN32
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA(cp_ff_fmt(a, "%s\\%s_*", lab, name), &fd);
    if (h != INVALID_HANDLE_VALUE) {
        do {
            if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) continue;
            if (_strnicmp(fd.cFileName, name, nl) || fd.cFileName[nl] != '_') continue;   /* glob(name + '_*') */
            cp_files_add(a, &found, cp_strdup(a, fd.cFileName));
        } while (FindNextFileA(h, &fd));
        FindClose(h);
    }
#else
    DIR *d = opendir(lab);
    struct dirent *e;
    while (d && (e = readdir(d)) != NULL)
        if (!strncmp(e->d_name, name, nl) && e->d_name[nl] == '_' && cp_is_file(cp_pj(a, lab, e->d_name)))
            cp_files_add(a, &found, cp_strdup(a, e->d_name));
    if (d) closedir(d);
#endif
    qsort(found.v, found.n, sizeof *found.v, cp_path_cmp);
    for (size_t i = 0; i < found.n; i++) {
        const char *f = found.v[i];
        if (!strncmp(f + nl, "_history_", 9)) continue;
        int child = 0;
        for (size_t k = 0; k < kids.n && !child; k++) child = !strncmp(f, kids.v[k], strlen(kids.v[k]));
        if (child || strstr(f, ".part") || (strlen(f) >= 4 && !strcmp(f + strlen(f) - 4, ".tmp"))) continue;
        cp_files_add(a, out, cp_pj(a, lab, f));
    }
    return CP_OK;
}

static int cp_name_strcmp(const void *x, const void *y) { return strcmp(*(const char *const *)x, *(const char *const *)y); }

static int cp_in_superseded(const char *rel)
{
    for (const char *p = rel; *p;) {
        size_t k = strcspn(p, "/\\");
        if (k == 15 && !strncmp(p, "superseded_base", 15)) return 1;
        p += k;
        if (*p) p++;
    }
    return 0;
}

/* snapshot_region(workspace, region, reason, baseline): the receipt (snapshot.json's object) */
static int cp_snapshot_region(Cp *cp, const char *ws_in, const Pv *region, const char *reason, int baseline, const char *now,
                              double reserve_bytes, Pv **out)
{
    Arena_T a = cp->arena;
    const char *ws = cp_pnorm(a, ws_in);
    const char *name = cp_bf_str(region, "name"), *dir = cp_bf_str(region, "dir");
    if (!name || !dir) return cp_fail(cp, "KeyError: 'name' / 'dir'");
    char *source = cp_pj(a, ws, dir);
    VesSha256 sh;
    char key[65];
    VesSha256_init(&sh);
    VesSha256_update(&sh, name, strlen(name));
    VesSha256_hex(&sh, key);
    key[20] = 0;
    char *home = cp_pj(a, cp_pj(a, ws, "region_history"), key), *orig = cp_pj(a, home, "original.json");
    int miss = 0, rc = CP_OK;
    if (baseline) {
        CpLock hl0;
        if ((rc = cp_lock(cp, cp_pj(a, home, "history.lock"), 30, 0, &hl0))) return rc;
        Pv *saved = cp_strip_baseline(cp, ws, home, name);
        if (!saved && cp->error[0]) { cp_unlock(&hl0); return CP_ERROR; }
        if (saved) {
            Pv *o = cp_is_file(orig) ? cp_rec_read(cp, orig, &miss) : NULL;
            if (!o || !pv_equal(o, saved)) rc = cp_art_write(cp, orig, saved);
            cp_unlock(&hl0);
            if (rc) return rc;
            cp_report(cp_ff_fmt(a, "Reusing original strip without close-ups: %s", name));
            *out = saved;
            return CP_OK;
        }
        cp_unlock(&hl0);
    }
    cp_report(cp_ff_fmt(a, "Waiting for history-copy slot: %s", name));
    CpLock cl, hl;
    if ((rc = cp_lock(cp, cp_pj(a, cp_pj(a, ws, "region_history"), "copy.lock"), -1, 0, &cl))) return rc;
    if ((rc = cp_lock(cp, cp_pj(a, home, "history.lock"), 30, 0, &hl))) { cp_unlock(&cl); return rc; }
#define CP_SNAP_DONE(code) do { int code_ = (code); cp_unlock(&hl); cp_unlock(&cl); return code_; } while (0)
    if (baseline) {
        Pv *saved = cp_strip_baseline(cp, ws, home, name);
        if (!saved && cp->error[0]) CP_SNAP_DONE(CP_ERROR);
        if (saved) { rc = cp_art_write(cp, orig, saved); if (!rc) *out = saved; CP_SNAP_DONE(rc); }
        Pv *info = cp_rec_read(cp, cp_pj(a, source, "region.json"), &miss);
        if (!info || miss) CP_SNAP_DONE(info ? cp_fail(cp, "FileNotFoundError: %s", cp_pj(a, source, "region.json")) : CP_ERROR);
        int closeups = cp_lb_truthy(pv_get(info, "closeups"));
        const Pv *frs = pv_get(info, "fragments");
        for (size_t k = 0; frs && frs->kind == PV_LIST && k < frs->n && !closeups; k++)
            closeups = frs->items[k]->kind == PV_DICT && cp_lb_truthy(pv_get(frs->items[k], "closeup"));
        if (closeups) CP_SNAP_DONE(cp_fail(cp, "RuntimeError: %s: no preserved strip without close-ups; restore its original "
                                               "baseline before accepting another close-up.", name));
    }
    if (cp_is_dir(home) && (rc = cp_prune_home(cp, ws, home))) CP_SNAP_DONE(rc);
    /* the files: source's (no .partial; a baseline without superseded_base) and the region's labels */
    CpFiles files = {0}, rels = {0}, labels = {0}, keep = {0}, keep_rel = {0};
    int link = 0;
    cp_walk(a, source, "", &files, &rels, &link, NULL);
    for (size_t i = 0; i < files.n; i++) {
        if (strstr(cp_base(files.v[i]), ".partial")) continue;
        if (baseline && cp_in_superseded(rels.v[i])) continue;
        cp_files_add(a, &keep, files.v[i]);
        cp_files_add(a, &keep_rel, rels.v[i]);
    }
    if ((rc = cp_region_labels(cp, ws, name, &labels))) CP_SNAP_DONE(rc);
    /* the identity: sha256(json.dumps({str(p): [size, mtime_ns]}, sort_keys=True))[:20] */
    size_t nall = keep.n + labels.n, na = 0;
    char **all = ARENA_ALLOC(a, (nall ? nall : 1) * sizeof *all);
    long long *sz = ARENA_ALLOC(a, (nall ? nall : 1) * sizeof *sz), *mt = ARENA_ALLOC(a, (nall ? nall : 1) * sizeof *mt);
    double total = 0;
    for (size_t i = 0; i < nall; i++) {
        char *p = i < keep.n ? keep.v[i] : labels.v[i - keep.n];
        if (cp_stamp(p, &sz[na], &mt[na])) continue;
        all[na] = p;
        total += (double)sz[na];
        na++;
    }
    char **sorted = ARENA_ALLOC(a, (na ? na : 1) * sizeof *sorted);
    memcpy(sorted, all, na * sizeof *sorted);
    qsort(sorted, na, sizeof *sorted, cp_name_strcmp);
    Pv *sig = pv_dict(a);
    for (size_t i = 0; i < na; i++) {
        size_t j = 0;
        while (all[j] != sorted[i]) j++;
        long long st[2] = {sz[j], mt[j]};
        pv_set(a, sig, sorted[i], pv_ints(a, st, 2));
    }
    char *text = cp_lb_dumps(a, sig), ident[65];
    VesSha256_init(&sh);
    VesSha256_update(&sh, text, strlen(text));
    VesSha256_hex(&sh, ident);
    ident[20] = 0;
    char *dest = cp_pj(a, home, ident);
    if (cp_is_file(cp_pj(a, dest, "snapshot.json"))) {
        Pv *r = cp_rec_read(cp, cp_pj(a, dest, "snapshot.json"), &miss);
        if (r) *out = r;
        CP_SNAP_DONE(r ? CP_OK : CP_ERROR);
    }
    char u[33];
    cp_uuid_hex(u);
    u[8] = 0;
    char *temp = cp_pj(a, home, cp_ff_fmt(a, "%s.building_%s", ident, u));
#ifdef _WIN32
    ULARGE_INTEGER freeb;
    double avail = GetDiskFreeSpaceExA(ws, &freeb, NULL, NULL) ? (double)freeb.QuadPart : 0;
#else
    struct statvfs vf;
    double avail = !statvfs(ws, &vf) ? (double)vf.f_bavail * (double)vf.f_frsize : 0;
#endif
    if (avail < total + reserve_bytes)
        CP_SNAP_DONE(cp_fail(cp, "RuntimeError: History needs %.2f GiB plus %.0f GiB free space reserve; only %.2f GiB free. "
                                 "Source remains unchanged; free space and retry.", total / 1073741824.0,
                             reserve_bytes / 1073741824.0, avail / 1073741824.0));
    cp_report(cp_ff_fmt(a, "Preserving history of %s: %.2f GiB", name, total / 1073741824.0));
    double started = ves_clock_sec();
    int bad = cp_mkdir_p(cp_pj(a, temp, "region")) != 0;
    const char *copy_source = source, *copy_dest = cp_pj(a, temp, "region");
    double done_bytes = 0;
    for (size_t i = 0; i < keep.n && !bad; i++) {
        char *q = cp_pj(a, cp_pj(a, temp, "region"), keep_rel.v[i]), *qd = cp_strdup(a, q);
        char *s = strrchr(qd, CP_SEP);
        long long fs = 0, fm = 0;
        cp_stamp(keep.v[i], &fs, &fm);
        if (fs >= 128LL * 1024 * 1024)                           /* snapshot_region's progress line, per large file */
            cp_report(cp_ff_fmt(a, "Preserving %s: %s (%.2f/%.2f GiB copied)", name, cp_base(keep.v[i]),
                                done_bytes / 1073741824.0, total / 1073741824.0));
        if (s) { *s = 0; bad = cp_mkdir_p(qd) != 0; }
        copy_source = keep.v[i];
        copy_dest = q;
        if (!bad) bad = cp_lb_copy2(copy_source, copy_dest) != 0;
        done_bytes += (double)fs;
    }
    for (size_t i = 0; i < labels.n && !bad; i++)
        if (cp_is_file(labels.v[i])) {
            copy_source = labels.v[i];
            copy_dest = cp_pj(a, cp_pj(a, temp, "labels"), cp_base(labels.v[i]));
            bad = cp_mkdir_p(cp_pj(a, temp, "labels")) || cp_lb_copy2(copy_source, copy_dest);
        }
    if (bad) {
        unsigned long error = cp_lb_oserror();
        cp_rmtree(a, temp);
        CP_SNAP_DONE(cp_fail(cp, "OSError: copying %s to %s (OS error %lu)", copy_source, copy_dest, error));
    }
    for (size_t i = 0; i < na; i++) {                            /* nothing changed while copying */
        long long s2 = 0, m2 = 0;
        if (cp_stamp(all[i], &s2, &m2) || s2 != sz[i] || m2 != mt[i]) {
            cp_rmtree(a, temp);
            CP_SNAP_DONE(cp_fail(cp, "RuntimeError: %s changed while preserving its history; no replacement was made. Retry "
                                     "after saving labels.", name));
        }
    }
    Pv *copied = cp_rec_read(cp, cp_pj(a, cp_pj(a, temp, "region"), "region.json"), &miss);
    if (!copied || miss) { cp_rmtree(a, temp); CP_SNAP_DONE(copied ? cp_fail(cp, "FileNotFoundError: region.json") : CP_ERROR); }
    Pv *archived = pv_dict(a);                                    /* json_safe(dict(region, **read(region.json))) */
    for (size_t i = 0; i < region->n; i++) pv_set(a, archived, region->keys[i], region->items[i]);
    for (size_t i = 0; i < copied->n; i++) pv_set(a, archived, copied->keys[i], copied->items[i]);
    archived = cp_json_safe(a, archived);
    if (!cp_lb_truthy(pv_get(archived, "view"))) {
        Pv *spec = cp_rec_read(cp, cp_pj(a, ws, "workspace.json"), &miss);
        const Pv *regs = spec ? pv_get(spec, "regions") : NULL;
        for (size_t i = 0; regs && regs->kind == PV_LIST && i < regs->n; i++) {
            const Pv *r = regs->items[i], *rn = r->kind == PV_DICT ? pv_get(r, "name") : NULL;
            if (rn && rn->kind == PV_STR && !strcmp(rn->s, name)) {
                const Pv *v = pv_get(r, "view");
                if (cp_lb_truthy(v)) pv_set(a, archived, "view", (Pv *)v);
                break;
            }
        }
    }
    Pv *pp = pv_dict(a);
    pv_set(a, pp, "kind", pv_str(a, "history"));
    pv_set(a, pp, "source", pv_str(a, name));
    pv_set(a, pp, "readonly", pv_bool(a, 1));
    char idn[11];
    memcpy(idn, ident, 10);
    idn[10] = 0;
    pv_set(a, archived, "name", pv_str(a, cp_ff_fmt(a, "%s_history_%s", name, idn)));
    pv_set(a, archived, "dir", pv_str(a, cp_pj(a, dest, "region")));
    pv_set(a, archived, "pipeline_preview", pp);
    pv_set(a, archived, "note", pv_str(a, cp_ff_fmt(a, "Saved version of %s; %s; excluded from training", name, reason)));
    Pv *receipt = pv_dict(a);
    pv_set(a, receipt, "schema", pv_str(a, "annotator-region-history-v1"));
    pv_set(a, receipt, "source", pv_str(a, name));
    pv_set(a, receipt, "region", archived);
    pv_set(a, receipt, "labels", pv_str(a, cp_pj(a, dest, "labels")));
    pv_set(a, receipt, "reason", pv_str(a, reason));
    pv_set(a, receipt, "identity", pv_str(a, ident));
    pv_set(a, receipt, "created_utc", pv_str(a, now));
    if ((rc = cp_art_write(cp, cp_pj(a, cp_pj(a, temp, "region"), "region.json"), archived)) ||
        (rc = cp_art_write(cp, cp_pj(a, temp, "snapshot.json"), receipt))) { cp_rmtree(a, temp); CP_SNAP_DONE(rc); }
    if (cp_replace(temp, dest)) { cp_rmtree(a, temp); CP_SNAP_DONE(cp_fail(cp, "OSError: replacing %s", dest)); }
    cp_report(cp_ff_fmt(a, "History preserved for %s: %.2f GiB in %.0fs", name, total / 1073741824.0, ves_clock_sec() - started));
    if (!cp_is_file(orig) && (rc = cp_art_write(cp, orig, receipt))) CP_SNAP_DONE(rc);
    /* the saved labels reopen in their own namespace */
    CpFiles saved_labels = {0}, srel = {0};
    int l2 = 0;
    char *dlab = cp_pj(a, dest, "labels");
    if (cp_is_dir(dlab)) cp_walk(a, dlab, "", &saved_labels, &srel, &l2, NULL);
    qsort(saved_labels.v, saved_labels.n, sizeof *saved_labels.v, cp_path_cmp);
    size_t nl = strlen(name);
    for (size_t i = 0; i < saved_labels.n; i++) {
        const char *b = cp_base(saved_labels.v[i]);
        if (strncmp(b, name, nl) || b[nl] != '_') continue;
        char *q = cp_pj(a, cp_pj(a, ws, "labels"), cp_ff_fmt(a, "%s_history_%s%s", name, idn, b + nl));
        if (!cp_is_file(q)) cp_lb_copy2(saved_labels.v[i], q);
    }
    rc = cp_publish_region(cp, ws, archived);
    if (!rc) *out = receipt;
    CP_SNAP_DONE(rc);
#undef CP_SNAP_DONE
}
