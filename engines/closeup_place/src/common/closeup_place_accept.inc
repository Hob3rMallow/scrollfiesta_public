/* The accept in C (sheet_strip --closeup-accept <job.json>; closeup_place.c; 2026-10-31, the user: "get closeup_splice.py
 * out of python"): closeup_splice.accept_locked step for step, through the native steps already proven identical to
 * Python -- the destination placed again when a neighbour took it (the window planner, role closeup_window, as a child
 * process), the waits, the history snapshots, the label erase and merge, the config edits, the blit, the workspace's rows
 * (readerv2_annotate workspace --only, as today), the archived preview and the state records, with closeup_splice's log
 * lines.
 *
 * "unsupported" -- decided before any write but the window plan's diagnostic files; closeup_splice then accepts in
 * Python: assembly imports and replacements, depth restorations, a line whose blit would not run in C (it grows, the
 * patch lies below its pack, a pack the blit does not take, any failure while preparing it: Python rebuilds such a line),
 * a label log the label steps do not take. A line that turns out unblittable after the first write fails the accept
 * (the state stays staged with the error; a retry is unsupported and goes to Python). Errors are accept_locked's, in its
 * order, as "<ExceptionName>: <str(e)>".
 *
 * job:    {"schema": "closeup-accept-job-v1", cid, ws, root, out, config, py, annotate, window_tool | window_tool_error,
 *          labels_done, s (cmd_accept's state: the decided patch and preview), result (the result file), now (tests)}
 * result: {"schema": "closeup-accept-v1", "status": "accepted" | "unsupported" | "error", "why" | "error", "seconds"} */

#ifndef _WIN32
#include <dirent.h>
#include <fcntl.h>
#include <strings.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

typedef struct CpAc {
    Cp *cp;
    const Pv *job;
    const char *cid, *ws, *root, *out, *config, *py, *annotate, *tool, *tool_error;
    char *cdir, *outc;                 /* <ws>/closeups/<cid>, <out>/<cid> */
    Pv *s, *req;
    const char *why;                   /* why the accept is unsupported */
    Pv *jobs;                          /* op chain: the posted jobs {step: id} */
} CpAc;

/* dict(d) / list(l): a shallow copy (keys kept in order) */
static Pv *cp_ac_copy(Arena_T a, const Pv *d)
{
    if (!d) return pv_none(a);
    Pv *c = pv_make(a, d->kind);
    if (d->kind == PV_DICT) { for (size_t i = 0; i < d->n; i++) pv_set(a, c, d->keys[i], d->items[i]); c->intkeys = d->intkeys; }
    else if (d->kind == PV_LIST) for (size_t i = 0; i < d->n; i++) pv_append(a, c, d->items[i]);
    else *c = *d;
    return c;
}

/* {k: v, ...} from (const char *, Pv *) pairs ending in NULL */
static Pv *cp_kw(Arena_T a, const char *k, ...)
{
    Pv *d = pv_dict(a);
    va_list ap;
    va_start(ap, k);
    for (const char *key = k; key; key = va_arg(ap, const char *)) pv_set(a, d, key, va_arg(ap, Pv *));
    va_end(ap);
    return d;
}

static const char *cp_ac_now(CpAc *ac) { return cp_rec_now(ac->cp, ac->job); }
static char *cp_ac_repr(CpAc *ac, const Pv *v) { return pv_text(ac->cp->arena, v, 0); }
static long long cp_ac_i(const Pv *v) { return v && v->kind == PV_FLOAT ? (long long)v->f : v ? v->i : 0; }

static int cp_ac_state(CpAc *ac, Pv *kw) { return cp_set_state(ac->cp, ac->cdir, kw, cp_ac_now(ac), NULL); }

/* time.strftime(fmt) in local time */
static char *cp_ac_strftime(Arena_T a, const char *fmt)
{
    time_t now = time(NULL);
    struct tm tm;
#ifdef _WIN32
    localtime_s(&tm, &now);
#else
    localtime_r(&now, &tm);
#endif
    char b[64];
    strftime(b, sizeof b, fmt, &tm);
    return cp_strdup(a, b);
}

/* str(v) of a scalar for a message (None, a number, a string) */
static char *cp_ac_str(CpAc *ac, const Pv *v)
{
    return v && v->kind == PV_STR ? (char *)v->s : cp_ac_repr(ac, v);
}

/* x in a list of strings */
static int cp_ac_in(const Pv *list, const char *x)
{
    for (size_t i = 0; x && list && list->kind == PV_LIST && i < list->n; i++)
        if (list->items[i]->kind == PV_STR && !strcmp(list->items[i]->s, x)) return 1;
    return 0;
}

/* a [x0, y0, x1, y1]-like list of at least n numbers */
static int cp_ac_rect_ok(const Pv *r, size_t n) { return r && r->kind == PV_LIST && r->n >= n; }

/* case-insensitive on Windows (glob, Path ordering), as is elsewhere */
static int cp_ac_ncase(const char *x, const char *y, size_t n)
{
#ifdef _WIN32
    return _strnicmp(x, y, n);
#else
    return strncmp(x, y, n);
#endif
}

/* the file names directly in dir (os.listdir, files only) */
static void cp_ac_names(Arena_T a, const char *dir, Pv *out)
{
#ifdef _WIN32
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA(cp_ff_fmt(a, "%s\\*", dir), &fd);
    if (h == INVALID_HANDLE_VALUE) return;
    do {
        if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) pv_append(a, out, pv_str(a, fd.cFileName));
    } while (FindNextFileA(h, &fd));
    FindClose(h);
#else
    DIR *d = opendir(dir);
    if (!d) return;
    for (struct dirent *e; (e = readdir(d));) {
        char *p = cp_ff_fmt(a, "%s/%s", dir, e->d_name);
        if (cp_is_file(p)) pv_append(a, out, pv_str(a, e->d_name));
    }
    closedir(d);
#endif
}

static Pv *cp_ac_read(CpAc *ac, const char *path)
{
    int miss = 0;
    Pv *v = cp_rec_read(ac->cp, path, &miss);
    if (v && miss) { cp_fail(ac->cp, "FileNotFoundError: [Errno 2] No such file or directory: '%s'", path); return NULL; }
    return v;
}

/* --------------------------------------------------------------------------------- children (subprocess.run) */

/* subprocess.list2cmdline */
static void cp_ac_cmdline(CpBuf *b, const char *const *argv)
{
    for (size_t i = 0; argv[i]; i++) {
        const char *s = argv[i];
        if (i) cb_put(b, " ", 1);
        int need = !*s || strchr(s, ' ') || strchr(s, '\t');
        if (need) cb_put(b, "\"", 1);
        size_t bs = 0;
        for (const char *p = s; *p; p++) {
            if (*p == '\\') { bs++; continue; }
            if (*p == '"') {
                for (size_t k = 0; k < 2 * bs + 1; k++) cb_put(b, "\\", 1);
                cb_put(b, "\"", 1);
                bs = 0;
                continue;
            }
            for (size_t k = 0; k < bs; k++) cb_put(b, "\\", 1);
            bs = 0;
            cb_put(b, p, 1);
        }
        for (size_t k = 0; k < (need ? 2 * bs : bs); k++) cb_put(b, "\\", 1);
        if (need) cb_put(b, "\"", 1);
    }
}

/* argv run in this process's directory, its stdout to out_path and its stderr to err_path (the same path: both into
 * one file; NULL: discarded), appended when append; 0 and its exit code, -1 when it could not start */
static int cp_ac_run(const char *const *argv, const char *out_path, const char *err_path, int append, long long *code)
{
    *code = -1;
#ifdef _WIN32
    CpBuf cl = {0};
    cp_ac_cmdline(&cl, argv);
    cb_put(&cl, "", 1);
    if (cl.bad) { free(cl.p); return -1; }
    SECURITY_ATTRIBUTES sa = {sizeof sa, NULL, TRUE};
    HANDLE hin = CreateFileA("NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0, NULL);
    HANDLE hout = CreateFileA(out_path ? out_path : "NUL", append ? FILE_APPEND_DATA : GENERIC_WRITE,
                              FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, append ? OPEN_ALWAYS : CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    int same = out_path && err_path && !strcmp(out_path, err_path);
    HANDLE herr = same ? hout : CreateFileA(err_path ? err_path : "NUL", append ? FILE_APPEND_DATA : GENERIC_WRITE,
                                            FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, append ? OPEN_ALWAYS : CREATE_ALWAYS,
                                            FILE_ATTRIBUTE_NORMAL, NULL);
    int rc = -1;
    if (hin != INVALID_HANDLE_VALUE && hout != INVALID_HANDLE_VALUE && herr != INVALID_HANDLE_VALUE) {
        STARTUPINFOA si;
        PROCESS_INFORMATION pi;
        memset(&si, 0, sizeof si);
        memset(&pi, 0, sizeof pi);
        si.cb = sizeof si;
        si.dwFlags = STARTF_USESTDHANDLES;
        si.hStdInput = hin;
        si.hStdOutput = hout;
        si.hStdError = herr;
        if (CreateProcessA(NULL, cl.p, NULL, NULL, TRUE, 0, NULL, NULL, &si, &pi)) {
            WaitForSingleObject(pi.hProcess, INFINITE);
            DWORD x = 1;
            GetExitCodeProcess(pi.hProcess, &x);
            *code = (long long)x;
            CloseHandle(pi.hProcess);
            CloseHandle(pi.hThread);
            rc = 0;
        }
    }
    if (hin != INVALID_HANDLE_VALUE) CloseHandle(hin);
    if (hout != INVALID_HANDLE_VALUE) CloseHandle(hout);
    if (!same && herr != INVALID_HANDLE_VALUE) CloseHandle(herr);
    free(cl.p);
    return rc;
#else
    fflush(stdout);
    fflush(stderr);
    pid_t pid = fork();
    if (pid < 0) return -1;
    if (pid == 0) {
        int fl = O_WRONLY | O_CREAT | (append ? O_APPEND : O_TRUNC);
        int fo = open(out_path ? out_path : "/dev/null", fl, 0644);
        int fe = out_path && err_path && !strcmp(out_path, err_path) ? fo : open(err_path ? err_path : "/dev/null", fl, 0644);
        int fi = open("/dev/null", O_RDONLY);
        if (fo < 0 || fe < 0 || fi < 0) _exit(127);
        dup2(fi, 0);
        dup2(fo, 1);
        dup2(fe, 2);
        execvp(argv[0], (char *const *)argv);
        _exit(127);
    }
    int st = 0;
    if (waitpid(pid, &st, 0) < 0) return -1;
    *code = WIFEXITED(st) ? WEXITSTATUS(st) : -1;
    return 0;
#endif
}

/* a child's text output as Python's text mode reads it (universal newlines) */
static char *cp_ac_text(Arena_T a, const char *path)
{
    FILE *fp = fopen(path, "rb");
    if (!fp) return cp_strdup(a, "");
    CpBuf b = {0};
    char buf[16384];
    size_t k;
    while ((k = fread(buf, 1, sizeof buf, fp)) > 0) cb_put(&b, buf, k);
    fclose(fp);
    cb_put(&b, "", 1);
    char *t = cp_strdup(a, b.p && !b.bad ? b.p : "");
    free(b.p);
    char *w = t;
    for (char *r = t; *r; r++) {
        if (*r == '\r') { *w++ = '\n'; if (r[1] == '\n') r++; }
        else *w++ = *r;
    }
    *w = 0;
    return t;
}

/* str.strip() */
static char *cp_ac_strip(char *s)
{
    while (*s && isspace((unsigned char)*s)) s++;
    size_t n = strlen(s);
    while (n && isspace((unsigned char)s[n - 1])) s[--n] = 0;
    return s;
}

/* Path(p).write_text(text, encoding='utf-8'): text mode, '\n' -> CRLF on Windows */
static int cp_ac_write_text(const char *path, const char *text)
{
    FILE *fp = fopen(path, "w");
    if (!fp) return -1;
    int ok = fputs(text, fp) >= 0 && ves_flush_fp(fp) == 0;
    return fclose(fp) || !ok ? -1 : 0;
}

/* rel(p): the resolved path under ROOT as posix, else p's own posix form */
static char *cp_ac_rel(CpAc *ac, const char *p)
{
    Arena_T a = ac->cp->arena;
    char *rp = cp_resolve(a, p), *root = cp_resolve(a, ac->root), *out;
    if (cp_under(rp, root) && strlen(rp) > strlen(root)) out = cp_strdup(a, rp + strlen(root) + 1);
    else out = cp_pnorm(a, p);
    for (char *c = out; *c; c++) if (*c == '\\') *c = '/';
    return out;
}

/* ---------------------------------------------------------------------- readerv2_annotate's sheet config */

static Pv *cp_ac_sheet(const Pv *cfg, const char *sheet)
{
    const Pv *ss = pv_get(cfg, "sheets");
    for (size_t i = 0; sheet && ss && ss->kind == PV_LIST && i < ss->n; i++) {
        const Pv *n = pv_get(ss->items[i], "sheet");
        if (n && n->kind == PV_STR && !strcmp(n->s, sheet)) return ss->items[i];
    }
    return NULL;
}

/* sheet_cfg(cfg, spec) */
static const Pv *cp_ac_sheet_cfg(Arena_T a, const Pv *cfg, const Pv *spec)
{
    static const char *const keys[] = {"ink_outs", "publish_label", "model_tag", "published_model", "ct_view", "line_stacks", "inputs"};
    Pv *over = pv_dict(a);
    for (size_t k = 0; k < sizeof keys / sizeof *keys; k++) {
        const Pv *v = pv_get(spec, keys[k]);
        if (cp_lb_truthy(v)) pv_set(a, over, keys[k], (Pv *)v);
    }
    const Pv *lsb = pv_get(cfg, "line_stacks_by_scroll"), *sc = pv_get(spec, "scroll");
    if (!pv_get(over, "line_stacks") && cp_lb_truthy(lsb) && sc && sc->kind == PV_STR && cp_lb_truthy(pv_get(lsb, sc->s)))
        pv_set(a, over, "line_stacks", pv_get(lsb, sc->s));
    if (!over->n) return cfg;
    Pv *cs = cp_ac_copy(a, cfg);
    for (size_t i = 0; i < over->n; i++) pv_set(a, cs, over->keys[i], over->items[i]);
    return cs;
}

static const char *cp_ac_pub_label(const Pv *cs)
{
    const Pv *p = pv_get(cs, "publish_label");
    return p && p->kind == PV_STR ? p->s : "readerv2";
}

/* sheet_input(cfg, spec, kind): str() of the path */
static int cp_ac_sheet_input(CpAc *ac, const Pv *cfg, const Pv *spec_in, const char *kind, char **out)
{
    Cp *cp = ac->cp;
    Arena_T a = cp->arena;
    const Pv *box = pv_get(spec_in, "box"), *sh = pv_get(spec_in, "sheet"), *ss = pv_get(cfg, "sheets"), *entry = NULL;
    for (size_t i = 0; ss && ss->kind == PV_LIST && i < ss->n && !entry; i++) {
        const Pv *s = ss->items[i], *sb = pv_get(s, "box"), *sn = pv_get(s, "sheet");
        int same_box = (!sb && !box) || (sb && box && pv_equal(sb, box));
        int same_sheet = !cp_lb_truthy(sh) || (sn && pv_equal(sn, sh));
        if (same_box && same_sheet) entry = s;
    }
    Pv *spec = entry ? cp_ac_copy(a, entry) : pv_dict(a);
    for (size_t i = 0; spec_in && spec_in->kind == PV_DICT && i < spec_in->n; i++) pv_set(a, spec, spec_in->keys[i], spec_in->items[i]);
    Pv *refs = pv_dict(a);
    const Pv *srcs[3] = {entry ? pv_get(entry, "inputs") : NULL, pv_get(cfg, "inputs"), pv_get(spec, "inputs")};
    for (int k = 0; k < 3; k++)
        if (cp_lb_truthy(srcs[k]) && srcs[k]->kind == PV_DICT)
            for (size_t i = 0; i < srcs[k]->n; i++) pv_set(a, refs, srcs[k]->keys[i], srcs[k]->items[i]);
    const Pv *r = pv_get(refs, kind);
    if (r) {
        if (r->kind != PV_STR || !*r->s) return cp_fail(cp, "ValueError: %s: sheet input must be a nonempty file path", kind);
        *out = cp_pj(a, ac->root, r->s);
        return CP_OK;
    }
    if (refs->n) {
        if (!strcmp(kind, "tifxyz") || !strcmp(kind, "tifxyz_ledger")) { *out = NULL; return CP_OK; }
        return cp_fail(cp, "ValueError: %s: missing explicit sheet input %s", cp_ac_str(ac, pv_get(spec, "box")), kind);
    }
    if (!strcmp(kind, "strip_ledger")) {
        const Pv *cs = cp_ac_sheet_cfg(a, cfg, spec), *io = pv_get(cs, "ink_outs"), *sn = pv_get(spec, "sheet");
        if (!io || io->kind != PV_STR) return cp_fail(cp, "KeyError: 'ink_outs'");
        if (!sn || sn->kind != PV_STR) return cp_fail(cp, "KeyError: 'sheet'");
        *out = cp_pj(a, cp_pj(a, cp_pj(a, ac->root, io->s), "strips"), cp_ff_fmt(a, "%s_%s_bestquality_ink_strip.json", sn->s, cp_ac_pub_label(cs)));
        return CP_OK;
    }
    const Pv *exp = pv_get(cfg, "experiment"), *bx = pv_get(spec, "box");
    if (!exp || exp->kind != PV_STR) return cp_fail(cp, "KeyError: 'experiment'");
    if (!bx || bx->kind != PV_STR) return cp_fail(cp, "KeyError: 'box'");
    char *tag = cp_strdup(a, bx->s);
    for (char *c = tag; *c; c++) *c = (char)tolower((unsigned char)*c);
    char *base = cp_pj(a, cp_pj(a, cp_pj(a, ac->root, exp->s), "boxes"), bx->s);
    const char *suffix = !strcmp(kind, "volume") ? cp_ff_fmt(a, "%s_layers.zarr/0", tag)
                       : !strcmp(kind, "mask") ? cp_ff_fmt(a, "%s_layers_mask.tif", tag)
                       : !strcmp(kind, "report") ? cp_ff_fmt(a, "%s_layers_report.json", tag)
                       : !strcmp(kind, "tifxyz") ? cp_ff_fmt(a, "%s_tifxyz", tag)
                       : !strcmp(kind, "tifxyz_ledger") ? cp_ff_fmt(a, "%s_tifxyz_ledger.json", tag) : NULL;
    if (!suffix) return cp_fail(cp, "KeyError: '%s'", kind);
    *out = cp_pj(a, base, suffix);
    return CP_OK;
}

/* patched_height / patched_width (width: 1) */
static long long cp_ac_patched(const Pv *patches, const Pv *i, const Pv *box, int width)
{
    long long b0 = cp_ac_i(box->items[width ? 0 : 1]), m = cp_ac_i(box->items[width ? 2 : 3]);
    for (size_t k = 0; patches && patches->kind == PV_LIST && k < patches->n; k++) {
        const Pv *p = patches->items[k], *li = pv_get(p, "line_index"), *pr = pv_get(p, "page_rect");
        if (!li || !i || !pv_equal(li, i) || !pr || pr->kind != PV_LIST || pr->n != 4) continue;
        long long v = cp_ac_i(pr->items[width ? 2 : 3]) - b0;
        if (v > m) m = v;
    }
    return m;
}

/* ------------------------------------------------------------------------------- the destination (settle) */

/* destination_collisions(current, patch, page_rect) */
static Pv *cp_ac_collisions(CpAc *ac, const Pv *current, const Pv *patch, const long long *rect)
{
    Arena_T a = ac->cp->arena;
    Pv *out = pv_list(a);
    const Pv *pb = pv_get(current, "page_box"), *pr = pv_get(patch, "page_rect"), *frs = pv_get(current, "fragments");
    if (!cp_ac_rect_ok(pb, 2) || (!rect && !cp_ac_rect_ok(pr, 4))) return out;
    long long px = cp_ac_i(pb->items[0]), py = cp_ac_i(pb->items[1]);
    long long x0 = rect ? rect[0] : cp_ac_i(pr->items[0]), y0 = rect ? rect[1] : cp_ac_i(pr->items[1]);
    long long x1 = rect ? rect[2] : cp_ac_i(pr->items[2]), y1 = rect ? rect[3] : cp_ac_i(pr->items[3]);
    const Pv *drop = pv_get(patch, "drop_pieces"), *rep = pv_get(patch, "replaces_closeups"), *pid = pv_get(patch, "id");
    for (size_t i = 0; frs && frs->kind == PV_LIST && i < frs->n; i++) {
        const Pv *f = frs->items[i], *cu = pv_get(f, "closeup"), *piece = pv_get(f, "piece"), *crop = pv_get(f, "crop");
        int is_cu = cp_lb_truthy(cu);
        int replaced = 0;
        for (size_t k = 0; cu && rep && rep->kind == PV_LIST && k < rep->n; k++) replaced |= pv_equal(cu, rep->items[k]);
        if (replaced || (is_cu && pid && pv_equal(cu, pid))) continue;
        int dropped = 0;
        for (size_t k = 0; !is_cu && piece && drop && drop->kind == PV_LIST && k < drop->n; k++) dropped |= pv_equal(piece, drop->items[k]);
        if (dropped || !cp_ac_rect_ok(crop, 4)) continue;
        long long a0 = cp_ac_i(crop->items[0]), b0 = cp_ac_i(crop->items[1]), c0 = cp_ac_i(crop->items[2]), d0 = cp_ac_i(crop->items[3]);
        if (x0 < px + c0 && px + a0 < x1 && y0 < py + d0 && py + b0 < y1) pv_append(a, out, (Pv *)f);
    }
    return out;
}

/* replacement_closeups(req) */
static int cp_ac_replacements(CpAc *ac, const Pv *req, Pv **out)
{
    Cp *cp = ac->cp;
    Arena_T a = cp->arena;
    Pv *rep = pv_list(a);
    const Pv *srcs = pv_get(req, "assembly_replacement_sources");
    for (size_t i = 0; srcs && srcs->kind == PV_LIST && i < srcs->n; i++) {
        const Pv *rc = pv_get(srcs->items[i], "restored_closeup");
        if (cp_lb_truthy(rc) && rc->kind == PV_STR && !cp_ac_in(rep, rc->s)) pv_append(a, rep, (Pv *)rc);
    }
    for (size_t i = 1; i < rep->n; i++)                         /* sorted(set) */
        for (size_t j = i; j > 0 && strcmp(rep->items[j - 1]->s, rep->items[j]->s) > 0; j--) { Pv *t = rep->items[j]; rep->items[j] = rep->items[j - 1]; rep->items[j - 1] = t; }
    Pv *seen = pv_list(a);
    const Pv *id = pv_get(req, "id"), *parent = pv_get(req, "regenerated_from");
    if (id && id->kind == PV_STR) pv_append(a, seen, (Pv *)id);
    while (cp_lb_truthy(parent) && parent->kind == PV_STR) {
        if (cp_ac_in(seen, parent->s)) return cp_fail(cp, "ValueError: Cyclic close-up regeneration history");
        pv_append(a, seen, (Pv *)parent);
        Pv *source = cp_ac_read(ac, cp_ff_fmt(a, "%s/closeups/%s/request.json", ac->ws, parent->s));
        if (!source) return CP_ERROR;
        const Pv *sl = pv_get(source, "line"), *ss = pv_get(source, "sheet"), *rl = pv_get(req, "line"), *rs = pv_get(req, "sheet");
        int same_line = (!sl && !rl) || (sl && rl && pv_equal(sl, rl)), same_sheet = (!ss && !rs) || (ss && rs && pv_equal(ss, rs));
        if (!same_line || !same_sheet) return cp_fail(cp, "ValueError: A replacement close-up must belong to the same line and sheet");
        if (!cp_ac_in(rep, parent->s)) pv_append(a, rep, (Pv *)parent);
        parent = pv_get(source, "regenerated_from");
    }
    *out = rep;
    return CP_OK;
}

/* plan_window(data, folder, stem): the planner's plan (with its tool) and its input's path */
static int cp_ac_plan_window(CpAc *ac, Pv *data, const char *folder, const char *stem, Pv **plan, char **source)
{
    Cp *cp = ac->cp;
    Arena_T a = cp->arena;
    if (cp_mkdir_p(folder)) return cp_fail(cp, "OSError: cannot make %s", folder);
    *source = cp_pj(a, folder, cp_ff_fmt(a, "%s.json", stem));
    int rc = cp_write_json_atomic(cp, *source, data, 1, 1);
    if (rc) return rc;
    if (!ac->tool) return cp_fail(cp, "%s", ac->tool_error ? ac->tool_error : "RuntimeError: no closeup_window engine");
    char *outp = cp_ff_fmt(a, "%s.stdout.%d", *source, ves_getpid()), *errp = cp_ff_fmt(a, "%s.stderr.%d", *source, ves_getpid());
    const char *argv[] = {ac->tool, "--closeup-window", *source, NULL};
    long long code = -1;
    if (cp_ac_run(argv, outp, errp, 0, &code)) { remove(outp); remove(errp); return cp_fail(cp, "FileNotFoundError: [WinError 2] cannot start %s", ac->tool); }
    char *out = cp_ac_text(a, outp), *err = cp_ac_text(a, errp);
    remove(outp);
    remove(errp);
    char *logp = cp_pj(a, folder, cp_ff_fmt(a, "%s.log", stem));
    if (cp_ac_write_text(logp, err)) return cp_fail(cp, "OSError: cannot write %s", logp);
    if (code) return cp_fail(cp, "ValueError: Close-up window planning failed: %s (input %s)", cp_ac_strip(err), *source);
    const char *jerr = NULL;
    Pv *p = cp_lb_json(cp, out, &jerr);
    if (!p || p->kind != PV_DICT) return cp_fail(cp, "JSONDecodeError: %s", jerr ? jerr : "the plan is not an object");
    pv_set(a, p, "tool", pv_str(a, ac->tool));
    rc = cp_write_json_atomic(cp, cp_pj(a, folder, cp_ff_fmt(a, "%s.plan.json", stem)), p, 1, 1);
    if (rc) return rc;
    *plan = p;
    return CP_OK;
}

/* settle_destination(cid, W, req, patch): the patch to apply, and the move record (None: in place) */
static int cp_ac_settle(CpAc *ac, Pv *patch, Pv **patch_out, Pv **move_out)
{
    Cp *cp = ac->cp;
    Arena_T a = cp->arena;
    *patch_out = patch;
    *move_out = pv_none(a);
    if (!cp_lb_truthy(pv_get(patch, "replace_page_rect"))) return CP_OK;
    const Pv *line = pv_get(ac->req, "line");
    Pv *current = cp_ac_read(ac, cp_ff_fmt(a, "%s/regions/%s/region.json", ac->ws, line->s));
    if (!current) return CP_ERROR;
    Pv *hit = cp_ac_collisions(ac, current, patch, NULL);
    if (!hit->n) return CP_OK;
    const Pv *fit = pv_get(patch, "fit"), *wp = fit ? pv_get(fit, "window_plan") : NULL, *inp = wp ? pv_get(wp, "input") : NULL;
    char *source = cp_lb_truthy(inp) && inp->kind == PV_STR ? cp_pj(a, ac->root, inp->s) : NULL;
    if (!source || !cp_exists(source))
        return cp_fail(cp, "ValueError: The expanded close-up destination now overlaps a staying fragment and its window plan is not "
                           "saved, so it cannot be placed again; regenerate the close-up.");
    const Pv *pb = pv_get(current, "page_box"), *frs = pv_get(current, "fragments"), *drop = pv_get(ac->req, "drop_pieces");
    if (!cp_ac_rect_ok(pb, 2)) return cp_fail(cp, "KeyError: 'page_box'");
    long long cx = cp_ac_i(pb->items[0]), cy = cp_ac_i(pb->items[1]);
    Pv *replaced = NULL;
    int rc = cp_ac_replacements(ac, ac->req, &replaced);
    if (rc) return rc;
    Pv *obstacles = pv_list(a);
    const Pv *pid = pv_get(patch, "id");
    for (size_t i = 0; frs && frs->kind == PV_LIST && i < frs->n; i++) {
        const Pv *f = frs->items[i], *cu = pv_get(f, "closeup"), *piece = pv_get(f, "piece"), *crop = pv_get(f, "crop");
        int is_rep = cu && cu->kind == PV_STR && cp_ac_in(replaced, cu->s);
        int is_own = cu && pid && pv_equal(cu, pid);
        int dropped = 0;
        for (size_t k = 0; piece && drop && drop->kind == PV_LIST && k < drop->n; k++) dropped |= pv_equal(piece, drop->items[k]);
        if (is_rep || is_own || !(cp_lb_truthy(cu) || !dropped) || !cp_ac_rect_ok(crop, 4)) continue;
        long long r[4] = {cx + cp_ac_i(crop->items[0]), cy + cp_ac_i(crop->items[1]), cx + cp_ac_i(crop->items[2]), cy + cp_ac_i(crop->items[3])};
        pv_append(a, obstacles, pv_ints(a, r, 4));
    }
    Pv *data = cp_ac_read(ac, source);
    if (!data) return CP_ERROR;
    if (data->kind != PV_DICT) return cp_fail(cp, "TypeError: the saved window plan input is not an object");
    data = cp_ac_copy(a, data);
    pv_set(a, data, "obstacles", obstacles);
    char u[33];
    cp_uuid_hex(u);
    u[12] = 0;
    Pv *plan = NULL;
    char *inp_path = NULL;
    rc = cp_ac_plan_window(ac, data, cp_pj(a, ac->outc, "window_plans"), cp_ff_fmt(a, "accept_%s", u), &plan, &inp_path);
    if (rc) return rc;
    const Pv *pw = pv_get(plan, "window"), *was = wp ? pv_get(wp, "window") : NULL;
    if (!was) was = pv_get(patch, "window_canvas");
    int same = pw && was && pw->kind == PV_LIST && was->kind == PV_LIST && pw->n == was->n;
    for (size_t k = 0; same && k < pw->n; k++) same = cp_ac_i(pw->items[k]) == cp_ac_i(was->items[k]);
    if (!same)
        return cp_fail(cp, "ValueError: Placing the close-up again changed its window (%s for %s); regenerate the close-up.",
                       cp_ac_repr(ac, pw), cp_ac_repr(ac, wp ? pv_get(wp, "window") : NULL));
    const Pv *npr = pv_get(plan, "page_rect");
    if (!npr || npr->kind != PV_LIST || npr->n != 4) return cp_fail(cp, "KeyError: 'page_rect'");
    long long nr[4];
    for (int k = 0; k < 4; k++) nr[k] = cp_ac_i(npr->items[k]);
    Pv *newl = pv_ints(a, nr, 4);
    if (cp_ac_collisions(ac, current, patch, nr)->n)
        return cp_fail(cp, "ValueError: The close-up planned again at %s still overlaps a staying fragment (input %s).",
                       cp_ac_repr(ac, newl), inp_path);
    const Pv *opr = pv_get(patch, "page_rect");
    long long ob[4];
    for (int k = 0; k < 4; k++) ob[k] = cp_ac_i(opr->items[k]);
    Pv *because = pv_list(a);
    for (size_t i = 0; i < hit->n; i++) {
        Pv *pair = pv_list(a);
        pv_append(a, pair, pv_int(a, cp_ac_i(pv_get(hit->items[i], "piece"))));
        const Pv *cu = pv_get(hit->items[i], "closeup");
        pv_append(a, pair, cu ? (Pv *)cu : pv_none(a));
        pv_append(a, because, pair);
    }
    char *relp = cp_ac_rel(ac, inp_path);
    Pv *move = cp_kw(a, "utc", pv_str(a, cp_ac_now(ac)), "page_rect_before", pv_ints(a, ob, 4), "page_rect", newl,
                     "because", because, "plan_input", pv_str(a, relp),
                     "rule", pv_str(a, "settle_destination: planned again against the live line (first applied, first placed)"), NULL);
    Pv *wp2 = cp_ac_copy(a, plan);
    pv_set(a, wp2, "input", pv_str(a, relp));
    Pv *fit2 = cp_ac_copy(a, fit);
    pv_set(a, fit2, "window_plan", wp2);
    Pv *moved = cp_ac_copy(a, patch);
    pv_set(a, moved, "page_rect", newl);
    pv_set(a, moved, "destination_moved", move);
    pv_set(a, moved, "fit", fit2);
    cp_pylog("%s: its destination %s is covered by %s applied since planning; planned again at %s", ac->cid,
             cp_ac_repr(ac, pv_get(move, "page_rect_before")), cp_ac_repr(ac, because), cp_ac_repr(ac, newl));
    *patch_out = moved;
    *move_out = move;
    return CP_OK;
}

/* ------------------------------------------------------------------------------------------- the waits */

/* wait_quiet(cid, what, scroll) */
static int cp_ac_wait_quiet(CpAc *ac, const char *what, const char *scroll)
{
    Cp *cp = ac->cp;
    Arena_T a = cp->arena;
    double said = -1e300;
    CpWaitClaim w = cp_wait_claim(cp_ff_fmt(a, "%s waits for running annotator jobs", what));
    int rc = CP_OK;
    for (;;) {
        Pv *busy = NULL;
        cp_busy_annotator_jobs(cp, scroll, &busy);
        if (!busy || !busy->n) break;
        cp_wait_lower(cp, &w);
        if (ves_clock_sec() - said > 300) {
            char *b = cp_ac_repr(ac, busy);
            cp_pylog("%s: %s waits for running annotator jobs %s", ac->cid, what, b);
            rc = cp_ac_state(ac, cp_kw(a, "waiting", pv_str(a, cp_ff_fmt(a, "%s: annotator jobs %s running", what, b)), NULL));
            if (rc) break;
            said = ves_clock_sec();
        }
        ves_sleep_ms(30000);
    }
    cp_wait_restore(cp, &w);
    return rc;
}

/* ------------------------------------------------------------------------------------------- the blit */

/* a close-up's map of a fine-tune run (ft_window_spec(cid, run, src, patch)), or None */
static int cp_ac_ft_spec(CpAc *ac, const char *cid, const char *run, const Pv *src, const Pv *patch, Pv **out)
{
    Cp *cp = ac->cp;
    Arena_T a = cp->arena;
    *out = pv_none(a);
    const char *area = cid;                                      /* best_area: the improve round that won, else its own */
    int miss = 0;
    Pv *st = cp_rec_read(cp, cp_ff_fmt(a, "%s/closeups/%s/state.json", ac->ws, cid), &miss);
    cp->error[0] = 0;
    const Pv *imp = st ? pv_get(st, "improve") : NULL, *best = cp_lb_truthy(imp) ? pv_get(imp, "best") : NULL;
    const Pv *ar = cp_lb_truthy(best) ? pv_get(best, "area") : NULL;
    if (cp_lb_truthy(ar) && ar->kind == PV_STR) area = ar->s;
    char *od = cp_pj(a, ac->out, area);
    Pv *sc = cp_ac_read(ac, cp_pj(a, od, cp_ff_fmt(a, "%s_submission.json", area)));
    if (!sc) return CP_ERROR;
    Pv *sm = cp_ac_read(ac, cp_pj(a, od, cp_ff_fmt(a, "%s_closeup_summary.json", area)));
    if (!sm) return CP_ERROR;
    const Pv *fd = pv_get(sm, "final_dir"), *so = pv_get(sc, "out"), *nm = pv_get(sc, "name"), *models = pv_get(sc, "models");
    if (!fd || fd->kind != PV_STR) return cp_fail(cp, "KeyError: 'final_dir'");
    int final = 0;
    for (size_t i = 0; models && models->kind == PV_LIST && i < models->n && !final; i++) {
        const Pv *r = pv_get(models->items[i], "role");
        final = r && r->kind == PV_STR && !strcmp(r->s, "final");
    }
    if (!final) return cp_fail(cp, "StopIteration: ");
    if (!so || so->kind != PV_STR || !nm || nm->kind != PV_STR) return cp_fail(cp, "KeyError: 'out'");
    char *fdn = cp_pnorm(a, fd->s), *base = strrchr(fdn, CP_SEP);
    base = base ? base + 1 : fdn;
    char *p = cp_pj(a, cp_pj(a, cp_pj(a, cp_pj(a, cp_pj(a, ac->root, so->s), "submission"), base), "ink"),
                    cp_ff_fmt(a, "%s_ft-%s.tif", nm->s, run));
    if (!cp_is_file(p)) return CP_OK;
    const Pv *wc = pv_get(patch, "window_canvas"), *ps = pv_get(patch, "source");
    if (!cp_ac_rect_ok(wc, 2)) return cp_fail(cp, "KeyError: 'window_canvas'");
    if (!cp_ac_rect_ok(ps, 2) || !cp_ac_rect_ok(src, 4)) return cp_fail(cp, "KeyError: 'source'");
    long long x0 = cp_ac_i(wc->items[0]), y0 = cp_ac_i(wc->items[1]);
    long long u0 = cp_ac_i(src->items[0]) - cp_ac_i(ps->items[0]), v0 = cp_ac_i(src->items[1]) - cp_ac_i(ps->items[1]);
    long long r[4] = {x0 + u0, y0 + v0, x0 + u0 + cp_ac_i(src->items[2]) - cp_ac_i(src->items[0]),
                      y0 + v0 + cp_ac_i(src->items[3]) - cp_ac_i(src->items[1])};
    int rot = 0, flip = 0;
    if (cp_turn_pv(pv_get(patch, "turn"), &rot, &flip)) return cp_fail(cp, "ValueError: unknown turn");
    /* patch_turn: as_turn(p.get('flip') or bool(p.get('rot180'))) */
    const Pv *pfl = pv_get(patch, "flip");
    Pv *ct = pv_none(a);
    if (cp_lb_truthy(pfl)) {
        if (pfl->kind == PV_BOOL) ct = pv_str(a, "rot180");
        else if (pfl->kind == PV_STR && (!strcmp(pfl->s, "rot180") || !strcmp(pfl->s, "flip_lr") || !strcmp(pfl->s, "flip_ud"))) ct = (Pv *)pfl;
        else return cp_fail(cp, "ValueError: unknown close-up canvas turn %s", cp_ac_repr(ac, pfl));
    } else if (cp_lb_truthy(pv_get(patch, "rot180"))) ct = pv_str(a, "rot180");
    *out = cp_kw(a, "map", pv_str(a, p), "run", pv_str(a, run), "rect", pv_ints(a, r, 4), "canvas_turn", ct,
                 "turn", cp_kw(a, "rot", pv_int(a, rot), "flip", pv_bool(a, flip), NULL), NULL);
    return CP_OK;
}

/* blit_native's preparation of a line's blit: the job (NULL: the line holds neither the patch nor a removed piece),
 * else an error -- each a reason Python rebuilds the line */
static int cp_ac_blit_job(CpAc *ac, const char *line, const Pv *patch, const Pv *drop, const Pv *se, const Pv *cfg, Pv **job_out)
{
    Cp *cp = ac->cp;
    Arena_T a = cp->arena;
    *job_out = NULL;
    char *d = cp_pj(a, cp_pj(a, ac->ws, "regions"), line);
    Pv *info = cp_ac_read(ac, cp_pj(a, d, "region.json"));
    if (!info) return CP_ERROR;
    const Pv *li = pv_get(info, "line"), *pb = pv_get(info, "page_box");
    long long H = cp_ac_i(pv_get(info, "height")), Wd = cp_ac_i(pv_get(info, "width"));
    if (li && li->kind != PV_NONE && cp_lb_truthy(pb)) {
        long long h_new = cp_ac_patched(pv_get(se, "patches"), li, pb, 0), w_new = cp_ac_patched(pv_get(se, "patches"), li, pb, 1);
        if (h_new > H || w_new > Wd) return cp_fail(cp, "ValueError: the line grows to %lld x %lld for the close-up: rebuilt instead", w_new, h_new);
    }
    if (!cp_ac_rect_ok(pb, 4)) return cp_fail(cp, "KeyError: 'page_box'");
    long long box[4];
    for (int k = 0; k < 4; k++) box[k] = cp_ac_i(pb->items[k]);
    Pv *one = pv_list(a);
    pv_append(a, one, (Pv *)patch);
    Pv *frs = NULL;
    int rc = cp_apply_patches(cp, pv_get(info, "fragments"), one, box, li, &frs);
    if (rc) return rc;
    Pv *gone = cp_removed_rects(a, info, patch, drop);
    const Pv *pid = pv_get(patch, "id");
    Pv *pf = NULL;
    for (size_t i = 0; frs && i < frs->n && !pf; i++) {
        const Pv *cu = pv_get(frs->items[i], "closeup");
        if (cu && pid && pv_equal(cu, pid)) pf = frs->items[i];
    }
    if (!pf && (!gone || !gone->n)) return CP_OK;
    if (pf && !cp_ac_rect_ok(pv_get(pf, "crop"), 4)) return cp_fail(cp, "KeyError: 'crop'");
    if (pf && cp_ac_i(pv_get(pf, "crop")->items[3]) > H)
        return cp_fail(cp, "ValueError: the patch reaches row %lld of a %lld-row pack: the line grows", cp_ac_i(pv_get(pf, "crop")->items[3]), H);
    const Pv *cs = cp_ac_sheet_cfg(a, cfg, se), *io = pv_get(cs, "ink_outs"), *ctv = pv_get(cs, "ct_view");
    if (!io || io->kind != PV_STR) return cp_fail(cp, "KeyError: 'ink_outs'");
    char *outs = cp_pj(a, ac->root, io->s);
    int miss = 0;
    Pv *st = cp_rec_read(cp, cp_ff_fmt(a, "%s/state.json", ac->cdir), &miss);
    if (!st) return CP_ERROR;
    const Pv *ftrun = pv_get(st, "ft_run");
    Pv *ft = pv_none(a);
    if (pf && cp_lb_truthy(ftrun) && ftrun->kind == PV_STR && (rc = cp_ac_ft_spec(ac, ac->cid, ftrun->s, pv_get(pf, "source"), patch, &ft))) return rc;
    char *vol = NULL, *mask = NULL;
    if ((rc = cp_ac_sheet_input(ac, cfg, se, "volume", &vol)) || (rc = cp_ac_sheet_input(ac, cfg, se, "mask", &mask))) return rc;
    const Pv *sheet = pv_get(info, "sheet"), *stk = pv_get(info, "stack"), *rep = pv_get(patch, "replaces_closeups");
    if (!sheet || sheet->kind != PV_STR) return cp_fail(cp, "KeyError: 'sheet'");
    Pv *rects = pv_list(a);
    for (size_t i = 0; gone && i < gone->n; i++) pv_append(a, rects, gone->items[i]);
    if (pf) pv_append(a, rects, (Pv *)pv_get(pf, "crop"));
    *job_out = cp_kw(a, "schema", pv_str(a, "closeup-blit-job-v1"), "pack", pv_str(a, d), "cid", pv_str(a, ac->cid),
                     "fragments", frs, "gone", gone ? gone : pv_list(a), "rects", rects, "pf", pf ? pf : pv_none(a),
                     "window", pv_bool(a, stk && stk->kind == PV_STR && !strcmp(stk->s, "window")),
                     "ct_view", ctv ? (Pv *)ctv : pv_str(a, "bake"), "volume", pv_str(a, vol), "mask_raster", pv_str(a, mask),
                     "base_map", pv_str(a, cp_pj(a, outs, cp_ff_fmt(a, "%s_%s_bestquality_ink.tif", sheet->s, cp_ac_pub_label(cs)))),
                     "ct_page", pv_str(a, cp_pj(a, cp_pj(a, outs, "ct"), cp_ff_fmt(a, "%s_ct.tif", sheet->s))),
                     "root", pv_str(a, ac->root), "now", pv_str(a, cp_ac_now(ac)), "replaces", rep ? (Pv *)rep : pv_list(a),
                     "ft", ft, "stamp", pv_str(a, cp_ac_strftime(a, "%Y%m%dT%H%M%S")), NULL);
    return CP_OK;
}

/* the blit of one line: its result (None when the line holds neither), or why it did not run (*why) */
static int cp_ac_blit(CpAc *ac, const char *line, const Pv *patch, const Pv *drop, const Pv *se, const Pv *cfg, int check_only,
                      Pv **result, const char **why)
{
    Cp *cp = ac->cp;
    Arena_T a = cp->arena;
    *result = pv_none(a);
    *why = NULL;
    Pv *j = NULL;
    int rc = cp_ac_blit_job(ac, line, patch, drop, se, cfg, &j);
    if (rc) return rc;
    if (!j) return CP_OK;
    CpBlitJob bj;
    if ((rc = cp_blit_job_pv(cp, j, "the native accept's blit", &bj))) return rc;
    bj.check_only = check_only;
    Pv *res = NULL;
    if ((rc = cp_blit(cp, &bj, &res, why))) return rc;
    if (!*why && res) *result = res;
    return CP_OK;
}

/* ------------------------------------------------------------------------------------------- the labels */

static const char *const CP_AC_SFX[4] = {"_edits.jsonl", "_ink.png", "_notink.png", "_unsure.png"};

/* the erase's rects of a line (accept_locked) */
static Pv *cp_ac_erase_rects(CpAc *ac, const Pv *reg, const Pv *patch, const Pv *drop, const char *line)
{
    Arena_T a = ac->cp->arena;
    Pv *rects = cp_ac_copy(a, cp_removed_rects(a, reg, patch, drop));
    const Pv *rl = pv_get(ac->req, "line");
    if (rl && rl->kind == PV_STR && !strcmp(rl->s, line)) {
        const Pv *pb = pv_get(reg, "page_box"), *pr = pv_get(patch, "page_rect");
        if (!cp_ac_rect_ok(pb, 2) || !cp_ac_rect_ok(pr, 4)) return rects;
        long long px = cp_ac_i(pb->items[0]), py = cp_ac_i(pb->items[1]), H = cp_ac_i(pv_get(reg, "height"));
        long long y1 = cp_ac_i(pr->items[3]) - py;
        long long r[4] = {cp_ac_i(pr->items[0]) - px, cp_ac_i(pr->items[1]) - py, cp_ac_i(pr->items[2]) - px, y1 < H ? y1 : H};
        pv_append(a, rects, pv_ints(a, r, 4));
    }
    return rects;
}

static Pv *cp_ac_erase_job(CpAc *ac, const char *line, Pv *rects, int check_only)
{
    Arena_T a = ac->cp->arena;
    char *lab = cp_pj(a, ac->ws, "labels");
    return cp_kw(a, "op", pv_str(a, "erase"), "lab", pv_str(a, lab), "line", pv_str(a, line), "cid", pv_str(a, ac->cid),
                 "now", pv_str(a, cp_ac_now(ac)), "region", pv_str(a, cp_pj(a, cp_pj(a, cp_pj(a, ac->ws, "regions"), line), "region.json")),
                 "rects", rects, "check_only", pv_bool(a, check_only), NULL);
}

/* merge_preview_labels' job (NULL: nothing to carry), after its checks */
static int cp_ac_merge_job(CpAc *ac, long long h, long long w, int check_only, Pv **job)
{
    Cp *cp = ac->cp;
    Arena_T a = cp->arena;
    *job = NULL;
    const Pv *pv = pv_get(ac->s, "preview");
    if (!cp_lb_truthy(pv) || pv->kind != PV_STR) return CP_OK;
    char *lab = cp_pj(a, ac->ws, "labels");
    char *src = cp_pj(a, lab, cp_ff_fmt(a, "%s_edits.jsonl", pv->s)), *bad_src = cp_pj(a, lab, cp_ff_fmt(a, "%s_bad_edits.jsonl", pv->s));
    /* unsaved stroke recovery files: glob('<pv>_edits_unsaved_*.jsonl'), glob('<pv>_bad_edits_unsaved_*.jsonl') */
    const char *pats[2] = {"%s_edits_unsaved_", "%s_bad_edits_unsaved_"};
    Pv *names = pv_list(a);
    cp_ac_names(a, lab, names);
    for (int k = 0; k < 2; k++) {
        char *pre = cp_ff_fmt(a, pats[k], pv->s);
        size_t lp = strlen(pre);
        for (size_t i = 0; i < names->n; i++) {
            const char *n = names->items[i]->s;
            size_t ln = strlen(n);
            if (ln >= lp + 6 && !cp_ac_ncase(n, pre, lp) && !cp_ac_ncase(n + ln - 6, ".jsonl", 6))
                return cp_fail(cp, "RuntimeError: The preview has unsaved stroke recovery files; keep it open for recovery before publication");
        }
    }
    if (!cp_is_file(src) && !cp_is_file(bad_src)) return CP_OK;
    char *meta = cp_pj(a, cp_pj(a, cp_pj(a, ac->ws, "regions"), pv->s), "region.json");
    if (!cp_is_file(meta)) meta = cp_pj(a, cp_pj(a, ac->cdir, "preview_pack"), "region.json");
    Pv *pinfo = cp_ac_read(ac, meta);
    if (!pinfo) return CP_ERROR;
    const Pv *pvw = pv_get(pinfo, "preview"), *origin = cp_lb_truthy(pvw) ? pv_get(pvw, "page_origin") : NULL;
    Pv *lreg = cp_ac_read(ac, cp_pj(a, cp_pj(a, cp_pj(a, ac->ws, "regions"), pv_get(ac->req, "line")->s), "region.json"));
    if (!lreg) return CP_ERROR;
    const Pv *lbox = pv_get(lreg, "page_box");
    if (!lbox) return cp_fail(cp, "KeyError: 'page_box'");
    if (!cp_lb_truthy(origin)) return CP_OK;
    /* preview_move */
    Pv *rect = pv_none(a);
    long long mv[2] = {0, 0};
    const Pv *m = pv_get(ac->s, "destination_moved");
    if (cp_lb_truthy(m)) {
        const Pv *frs = pv_get(pinfo, "fragments"), *f = NULL;
        for (size_t i = 0; frs && frs->kind == PV_LIST && i < frs->n && !f; i++) {
            const Pv *cu = pv_get(frs->items[i], "closeup");
            if (cu && cu->kind == PV_STR && !strcmp(cu->s, ac->cid)) f = frs->items[i];
        }
        if (!f) return cp_fail(cp, "ValueError: The close-up was placed again, but its preview holds no fragment of it to move strokes with");
        const Pv *c = pv_get(f, "crop"), *pr = pv_get(m, "page_rect"), *pb = pv_get(m, "page_rect_before");
        long long r[4];
        for (int k = 0; k < 4; k++) r[k] = cp_ac_i(c->items[k]);
        rect = pv_ints(a, r, 4);
        mv[0] = cp_ac_i(pr->items[0]) - cp_ac_i(pb->items[0]);
        mv[1] = cp_ac_i(pr->items[1]) - cp_ac_i(pb->items[1]);
    }
    long long shape[2] = {h, w};
    *job = cp_kw(a, "op", pv_str(a, "merge"), "lab", pv_str(a, lab), "line", (Pv *)pv_get(ac->req, "line"), "pv", (Pv *)pv,
                 "cid", pv_str(a, ac->cid), "dx", pv_int(a, cp_ac_i(origin->items[0]) - cp_ac_i(lbox->items[0])),
                 "dy", pv_int(a, cp_ac_i(origin->items[1]) - cp_ac_i(lbox->items[1])), "rect", rect, "move", pv_ints(a, mv, 2),
                 "shape", pv_ints(a, shape, 2), "check_only", pv_bool(a, check_only), NULL);
    return CP_OK;
}

/* keep_preview_labels: the preview's label files copied to labels/closeups/<cid>/preview; their names */
static int cp_ac_keep_preview_labels(CpAc *ac, Pv **names)
{
    Cp *cp = ac->cp;
    Arena_T a = cp->arena;
    *names = pv_list(a);
    const Pv *pv = pv_get(ac->s, "preview");
    if (!cp_lb_truthy(pv) || pv->kind != PV_STR) return CP_OK;
    char *lab = cp_pj(a, ac->ws, "labels"), *dest = cp_pj(a, cp_pj(a, cp_pj(a, lab, "closeups"), ac->cid), "preview");
    const char *sfx[5] = {"_edits.jsonl", "_bad_edits.jsonl", "_ink.png", "_notink.png", "_unsure.png"};
    int made = 0;
    for (int k = 0; k < 5; k++) {
        char *n = cp_ff_fmt(a, "%s%s", pv->s, sfx[k]), *p = cp_pj(a, lab, n);
        if (!cp_is_file(p)) continue;
        if (!made && cp_mkdir_p(dest)) return cp_fail(cp, "OSError: cannot make %s", dest);
        made = 1;
        if (cp_lb_copy2(p, cp_pj(a, dest, n))) return cp_fail(cp, "OSError: cannot copy %s", p);
        pv_append(a, *names, pv_str(a, n));
    }
    return CP_OK;
}

/* ------------------------------------------------------------------------------------------ the rebuild path */

/* repr(e) of "<Name>: <str(e)>" (one-argument exceptions) */
static char *cp_ac_exc_repr(CpAc *ac, const char *text)
{
    Arena_T a = ac->cp->arena;
    const char *colon = strstr(text, ": ");
    char *name = colon ? cp_ff_fmt(a, "%.*s", (int)(colon - text), text) : cp_strdup(a, "RuntimeError");
    char *msg = cp_strdup(a, colon ? colon + 2 : text);
    size_t n = strlen(msg);
    if (!strcmp(name, "KeyError") && n > 1 && (msg[0] == '\'' || msg[0] == '"') && msg[n - 1] == msg[0]) { msg[n - 1] = 0; msg++; }
    CpBuf b = {0};
    cb_printf(&b, "%s(", name);
    pv_quote(&b, msg, 0);
    cb_puts(&b, ")");
    cb_put(&b, "", 1);
    char *r = cp_strdup(a, b.p && !b.bad ? b.p : "");
    free(b.p);
    return r;
}

/* re.match(r'[A-Za-z_][\w.]*(Error|Exception|Interrupt|Exit)\b', line) */
static int cp_ac_exc_line(const char *s)
{
    if (!(isalpha((unsigned char)s[0]) || s[0] == '_')) return 0;
    size_t n = 1;
    while (s[n] && (isalnum((unsigned char)s[n]) || s[n] == '_' || s[n] == '.')) n++;
    static const char *const words[4] = {"Error", "Exception", "Interrupt", "Exit"};
    for (int k = 0; k < 4; k++) {
        size_t w = strlen(words[k]);
        for (size_t p = 1; p + w <= n; p++)
            if (!strncmp(s + p, words[k], w) && (p + w == n || s[p + w] == '.')) return 1;
    }
    return 0;
}

static long long cp_ac_fsize(const char *path)
{
#ifdef _WIN32
    WIN32_FILE_ATTRIBUTE_DATA d;
    if (!GetFileAttributesExA(path, GetFileExInfoStandard, &d)) return -1;
    return ((long long)d.nFileSizeHigh << 32) | d.nFileSizeLow;
#else
    struct stat st;
    return stat(path, &st) ? -1 : (long long)st.st_size;
#endif
}

/* run_watched(argv, log_path): the child's output appended to log_path; its exit code. A child that printed a Python
 * traceback and wrote nothing since for stall_s is killed (this process only) and counts as exit 1. */
static int cp_ac_run_watched(CpAc *ac, const char *const *argv, const char *log_path, double stall_s, long long *code)
{
    Arena_T a = ac->cp->arena;
    *code = 1;
    char *dir = cp_strdup(a, log_path), *sep = strrchr(dir, CP_SEP);
    if (sep) { *sep = 0; cp_mkdir_p(dir); }
    long long start = cp_ac_fsize(log_path);
    if (start < 0) start = 0;
#ifdef _WIN32
    CpBuf cl = {0};
    cp_ac_cmdline(&cl, argv);
    cb_put(&cl, "", 1);
    SECURITY_ATTRIBUTES sa = {sizeof sa, NULL, TRUE};
    HANDLE hout = CreateFileA(log_path, FILE_APPEND_DATA, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    HANDLE hin = CreateFileA("NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0, NULL);
    if (hout == INVALID_HANDLE_VALUE || hin == INVALID_HANDLE_VALUE || cl.bad) {
        if (hout != INVALID_HANDLE_VALUE) CloseHandle(hout);
        if (hin != INVALID_HANDLE_VALUE) CloseHandle(hin);
        free(cl.p);
        return cp_fail(ac->cp, "OSError: cannot open %s", log_path);
    }
    STARTUPINFOA si;
    PROCESS_INFORMATION pi;
    memset(&si, 0, sizeof si);
    memset(&pi, 0, sizeof pi);
    si.cb = sizeof si;
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = hin;
    si.hStdOutput = hout;
    si.hStdError = hout;
    BOOL ok = CreateProcessA(NULL, cl.p, NULL, NULL, TRUE, 0, NULL, NULL, &si, &pi);
    CloseHandle(hout);
    CloseHandle(hin);
    free(cl.p);
    if (!ok) return cp_fail(ac->cp, "FileNotFoundError: [WinError 2] The system cannot find the file specified");
    long long size = -1;
    double since = ves_clock_sec();
    for (;;) {
        if (WaitForSingleObject(pi.hProcess, 5000) == WAIT_OBJECT_0) {
            DWORD x = 1;
            GetExitCodeProcess(pi.hProcess, &x);
            *code = (long long)x;
            break;
        }
        long long now_size = cp_ac_fsize(log_path);
        if (now_size < 0) continue;
        if (now_size != size) { size = now_size; since = ves_clock_sec(); continue; }
        if (ves_clock_sec() - since < stall_s) continue;
        FILE *fp = fopen(log_path, "rb");
        if (!fp) continue;
        long long from = size - 16384 > start ? size - 16384 : start;
        CpBuf tb = {0};
        char buf[4096];
        size_t k;
        if (!cp_seek64(fp, from)) while ((k = fread(buf, 1, sizeof buf, fp)) > 0) cb_put(&tb, buf, k);
        fclose(fp);
        cb_put(&tb, "", 1);
        char *tail = cp_strdup(a, tb.p && !tb.bad ? tb.p : "");
        free(tb.p);
        char *cut = NULL;
        for (char *q = strstr(tail, "Traceback (most recent call last)"); q; q = strstr(q + 1, "Traceback (most recent call last)")) cut = q;
        if (!cut) continue;
        char *end_line = NULL, *nl = strchr(cut, '\n');
        for (char *ln = nl ? nl + 1 : NULL; ln && *ln;) {
            char *e = strpbrk(ln, "\r\n");
            char save = e ? *e : 0;
            if (e) *e = 0;
            if (cp_ac_exc_line(ln)) end_line = cp_strdup(a, ln);
            if (!e) break;
            *e = save;
            ln = e + (e[0] == '\r' && e[1] == '\n' ? 2 : 1);
        }
        if (!end_line) continue;
        cp_pylog("%s %s %s: crashed (%.200s) and wrote nothing for %.0f s: killed (pid %lu)", argv[2], argv[3], argv[4], end_line,
                 stall_s, (unsigned long)pi.dwProcessId);
        TerminateProcess(pi.hProcess, 1);
        WaitForSingleObject(pi.hProcess, 30000);
        *code = 1;
        break;
    }
    CloseHandle(pi.hProcess);
    CloseHandle(pi.hThread);
    return CP_OK;
#else
    (void)stall_s;
    return cp_ac_run(argv, log_path, log_path, 1, code) ? cp_fail(ac->cp, "FileNotFoundError: cannot start %s", argv[0]) : CP_OK;
#endif
}

#define CP_AC_LEGACY_SHA "654ec5acec2b6c4788d9cb326e2f0b8c2c730584949a934ef775db7f6ab5d3a6"
#define CP_AC_BASE_FIT_RULE "closeup_splice.py fit_base_map: the base map before the accept at every staying fragment, departed " \
    "fragments cleared, each arrived close-up fragment from its checked preview (the same checkpoint on the same fragment)"

/* base_spec(region_scroll(before), cfg)['sha256'] */
static int cp_ac_base_sha(CpAc *ac, const Pv *cfg, const Pv *before, const char **sha)
{
    Cp *cp = ac->cp;
    const Pv *sc = pv_get(before, "scroll"), *bx = pv_get(before, "box");
    char *scroll = NULL;
    if (cp_lb_truthy(sc) || cp_lb_truthy(bx)) {
        if (cp_lb_truthy(sc) && sc->kind == PV_STR) scroll = (char *)sc->s;
        else if (bx && bx->kind == PV_STR) { scroll = cp_strdup(cp->arena, bx->s); char *u = strchr(scroll, '_'); if (u) *u = 0; }
        else return cp_fail(cp, "KeyError: 'box'");
    }
    const Pv *model = pv_get(cfg, "model");
    if (!model || model->kind != PV_DICT) return cp_fail(cp, "KeyError: 'model'");
    Pv *spec = cp_ac_copy(cp->arena, model);
    const Pv *mbs = pv_get(cfg, "model_by_scroll"), *over = scroll && cp_lb_truthy(mbs) ? pv_get(mbs, scroll) : NULL;
    if (cp_lb_truthy(over) && over->kind == PV_DICT) for (size_t i = 0; i < over->n; i++) pv_set(cp->arena, spec, over->keys[i], over->items[i]);
    const Pv *s = pv_get(spec, "sha256");
    if (!s) return cp_fail(cp, "KeyError: 'sha256'");
    if (s->kind != PV_STR) return cp_fail(cp, "TypeError: the base checkpoint's sha256 is not a string");
    *sha = s->s;
    return CP_OK;
}

/* carry_base(W, line, before, cfg, se) through the C carry (fit_base_map): how ('exact', 'interim' or NULL), note */
static void cp_ac_carry(CpAc *ac, const char *line, const Pv *before, const Pv *cfg, const Pv *se, const char **how, const char **note)
{
    Cp *cp = ac->cp;
    Arena_T a = cp->arena;
    *how = NULL;
    const char *sha = NULL;
    Pv *res = NULL;
    int rc = cp_ac_base_sha(ac, cfg, before, &sha);
    if (!rc) {
        const Pv *cs = cp_ac_sheet_cfg(a, cfg, se), *io = pv_get(cs, "ink_outs"), *sh = pv_get(before, "sheet");
        if (!io || io->kind != PV_STR) rc = cp_fail(cp, "KeyError: 'ink_outs'");
        else if (!sh || sh->kind != PV_STR) rc = cp_fail(cp, "KeyError: 'sheet'");
        else {
            char *d = cp_pj(a, cp_pj(a, ac->ws, "regions"), line);
            Pv *rev = pv_list(a);
            if (!strcmp(sha, CP_AC_LEGACY_SHA)) { pv_append(a, rev, pv_str(a, "rv2_reverse_local")); pv_append(a, rev, pv_str(a, "rv2_reverse")); }
            else pv_append(a, rev, pv_str(a, cp_ff_fmt(a, "base_reverse_%.12s", sha)));
            Pv *job = cp_kw(a, "schema", pv_str(a, "closeup-basefit-job-v1"), "ws", pv_str(a, ac->ws), "line", pv_str(a, line),
                            "src", pv_str(a, d), "src_text", pv_str(a, d), "before", (Pv *)before, "sha", pv_str(a, sha),
                            "root", pv_str(a, ac->root),
                            "ink_raster", pv_str(a, cp_pj(a, cp_pj(a, ac->root, io->s), cp_ff_fmt(a, "%s_%s_bestquality_ink.tif", sh->s, cp_ac_pub_label(cs)))),
                            "map_tag", pv_str(a, "readerv2bq"), "reverse_ids", rev, "rule", pv_str(a, CP_AC_BASE_FIT_RULE),
                            "now", pv_str(a, cp_ac_now(ac)), "stamp", pv_str(a, cp_ac_strftime(a, "%Y%m%dT%H%M%S")), NULL);
            rc = cp_basefit(cp, job, &res);
        }
    }
    if (rc) {                                                    /* never fail an accept over its map: retired as before */
        *note = cp_ff_fmt(a, "not carried (%s)", cp_ac_exc_repr(ac, cp->error));
        cp->error[0] = 0;
        return;
    }
    const char *st = cp_bf_str(res, "status");
    *how = st && !strcmp(st, "carried") ? cp_bf_str(res, "how") : NULL;
    *note = cp_bf_str(res, "note") ? cp_bf_str(res, "note") : "";
}

/* retire_stale_base(W, line): the line's base map of the old size moved to superseded_base/ (readerv2_annotate.retire_base) */
static int cp_ac_retire_stale_base(CpAc *ac, const char *line)
{
    Cp *cp = ac->cp;
    Arena_T a = cp->arena;
    char *d = cp_pj(a, cp_pj(a, ac->ws, "regions"), line), *rp = cp_pj(a, d, "region.json");
    Pv *info = cp_ac_read(ac, rp);
    if (!info) return CP_ERROR;
    const Pv *checks = pv_get(info, "checks"), *bs = checks ? pv_get(checks, "base_sha256") : NULL, *nm = pv_get(info, "name");
    const char *made = cp_lb_truthy(bs) && bs->kind == PV_STR ? bs->s
                     : checks && pv_get(checks, "base_vs_published_bq_pearson") && pv_get(checks, "base_vs_published_bq_pearson")->kind != PV_NONE ? CP_AC_LEGACY_SHA : NULL;
    if (made && !*made) return CP_OK;                            /* made == '' (the sha asked for): nothing to retire */
    if (!nm || nm->kind != PV_STR) return cp_fail(cp, "KeyError: 'name'");
    Pv *files = pv_list(a);
    char *bp = cp_pj(a, d, "base_prob.npy");
    if (cp_is_file(bp)) pv_append(a, files, pv_str(a, bp));
    char *ftd = cp_pj(a, d, "ft_maps");
    Pv *names = pv_list(a);
    cp_ac_names(a, ftd, names);
    char *pre = cp_ff_fmt(a, "%s_k", nm->s);
    size_t lp = strlen(pre);
    Pv *hit = pv_list(a);
    for (size_t i = 0; i < names->n; i++) {                       /* glob(f"{name}_k*_base_*.tif") */
        const char *n = names->items[i]->s;
        size_t ln = strlen(n);
        if (ln < lp + 4 || cp_ac_ncase(n, pre, lp) || cp_ac_ncase(n + ln - 4, ".tif", 4)) continue;
        int base = 0;
        for (size_t q = lp; q + 6 <= ln - 4 && !base; q++) base = !cp_ac_ncase(n + q, "_base_", 6);
        if (base) pv_append(a, hit, names->items[i]);
    }
    for (size_t i = 1; i < hit->n; i++)
        for (size_t j = i; j > 0 && cp_name_cmp(hit->items[j - 1]->s, hit->items[j]->s) > 0; j--) { Pv *t = hit->items[j]; hit->items[j] = hit->items[j - 1]; hit->items[j - 1] = t; }
    for (size_t i = 0; i < hit->n; i++) pv_append(a, files, pv_str(a, cp_pj(a, ftd, hit->items[i]->s)));
    Pv *moved = pv_list(a);
    if (files->n) {
        char *dest = cp_pj(a, cp_pj(a, d, "superseded_base"), made ? cp_ff_fmt(a, "%.12s", made) : "unknown");
        if (cp_mkdir_p(dest)) return cp_fail(cp, "OSError: cannot make %s", dest);
        for (size_t i = 0; i < files->n; i++) {
            const char *src = files->items[i]->s, *base = cp_base_name(src);
            if (cp_replace(src, cp_pj(a, dest, base))) return cp_fail(cp, "OSError: cannot move %s", src);
            pv_append(a, moved, pv_str(a, base));
        }
    }
    if (checks && checks->kind == PV_DICT) {
        Pv *c2 = pv_dict(a);
        for (size_t i = 0; i < checks->n; i++)
            if (strcmp(checks->keys[i], "base_sha256") && strcmp(checks->keys[i], "base_vs_published_bq_pearson") && strcmp(checks->keys[i], "forward_share_ge_05"))
                pv_set(a, c2, checks->keys[i], checks->items[i]);
        pv_set(a, info, "checks", c2);
    }
    if (moved->n) {
        int rc = cp_write_json_atomic(cp, rp, info, 1, 1);
        if (rc) return rc;
        CpBuf j = {0};
        for (size_t i = 0; i < moved->n; i++) { if (i) cb_puts(&j, ", "); cb_puts(&j, moved->items[i]->s); }
        cb_put(&j, "", 1);
        cp_pylog("%s: its base map of the old size retired (%s); the basemap job makes it anew", line, j.p ? j.p : "");
        free(j.p);
    }
    return CP_OK;
}

/* patch_fill_specs(W, info) (+ this close-up's window): the fills as the C fit takes them, [{run, items: [spec + crop]}] */
static int cp_ac_fills(CpAc *ac, const Pv *info, const Pv *pf, const Pv *patch, Pv **out)
{
    Cp *cp = ac->cp;
    Arena_T a = cp->arena;
    Pv *runs = pv_dict(a);                                       /* run -> items, in setdefault's order */
    const Pv *frs = pv_get(info, "fragments");
    for (size_t i = 0; frs && frs->kind == PV_LIST && i < frs->n; i++) {
        const Pv *f = frs->items[i], *cu = pv_get(f, "closeup");
        if (!cp_lb_truthy(cu) || cu->kind != PV_STR) continue;
        char *sp = cp_ff_fmt(a, "%s/closeups/%s/state.json", ac->ws, cu->s);
        if (!cp_is_file(sp)) continue;
        Pv *s = cp_ac_read(ac, sp);
        if (!s) return CP_ERROR;
        const Pv *run = pv_get(s, "ft_run"), *st = pv_get(s, "state"), *sp2 = pv_get(s, "patch");
        if (!(cp_lb_truthy(run) && run->kind == PV_STR && st && st->kind == PV_STR && !strcmp(st->s, "accepted") && cp_lb_truthy(sp2))) continue;
        Pv *spec = NULL;
        int rc = cp_ac_ft_spec(ac, cu->s, run->s, pv_get(f, "source"), sp2, &spec);
        if (rc) return rc;
        if (spec->kind == PV_NONE) continue;
        Pv *item = cp_ac_copy(a, spec);
        pv_set(a, item, "crop", (Pv *)pv_get(f, "crop"));
        Pv *l = pv_get(runs, run->s);
        if (!l) { l = pv_list(a); pv_set(a, runs, run->s, l); }
        pv_append(a, l, item);
    }
    int miss = 0;
    Pv *st = cp_rec_read(cp, cp_ff_fmt(a, "%s/state.json", ac->cdir), &miss);
    if (!st) return CP_ERROR;
    const Pv *ftrun = pv_get(st, "ft_run");
    if (pf && cp_lb_truthy(ftrun) && ftrun->kind == PV_STR) {
        Pv *spec = NULL;
        int rc = cp_ac_ft_spec(ac, ac->cid, ftrun->s, pv_get(pf, "source"), patch, &spec);
        if (rc) return rc;
        if (spec->kind != PV_NONE) {
            Pv *item = cp_ac_copy(a, spec);
            pv_set(a, item, "crop", (Pv *)pv_get(pf, "crop"));
            Pv *l = pv_get(runs, ftrun->s);
            if (!l) { l = pv_list(a); pv_set(a, runs, ftrun->s, l); }
            pv_append(a, l, item);
        }
    }
    *out = pv_list(a);
    for (size_t i = 0; i < runs->n; i++) pv_append(a, *out, cp_kw(a, "run", pv_str(a, runs->keys[i]), "items", runs->items[i], NULL));
    return CP_OK;
}

/* fit_rebuilt_ft_maps through the C fit: what changed, per file */
static int cp_ac_fit_rebuilt(CpAc *ac, const char *line, const Pv *info, const Pv *pf, const Pv *patch, const Pv *gone, Pv **changed)
{
    Cp *cp = ac->cp;
    Arena_T a = cp->arena;
    Pv *rects = pv_list(a);
    for (size_t i = 0; gone && i < gone->n; i++) pv_append(a, rects, gone->items[i]);
    if (pf) pv_append(a, rects, (Pv *)pv_get(pf, "crop"));
    Pv *fills = NULL;
    int rc = cp_ac_fills(ac, info, pf, patch, &fills);
    if (rc) return rc;
    Pv *job = cp_kw(a, "schema", pv_str(a, "closeup-ftfit-job-v1"), "pack", pv_str(a, cp_pj(a, cp_pj(a, ac->ws, "regions"), line)),
                    "clear_rects", rects, "fills", fills, NULL);
    Pv *res = NULL;
    if ((rc = cp_ftfit(cp, job, &res))) return rc;
    const char *st = cp_bf_str(res, "status");
    if (!st || strcmp(st, "fitted"))
        return cp_fail(cp, "RuntimeError: %s's ft_maps changed to a form the native accept does not take (%s); retry the accept",
                       line, cp_bf_str(res, "why") ? cp_bf_str(res, "why") : "?");
    *changed = (Pv *)pv_get(res, "changed");
    return CP_OK;
}

/* submit_basemap(cid, lines): the base maps' job posted to the orchestrator; its id */
static int cp_ac_submit_basemap(CpAc *ac, const Pv *lines, long long *id)
{
    Cp *cp = ac->cp;
    Arena_T a = cp->arena;
    const char *me = cp_bf_str(ac->job, "me");
    if (!me) return cp_fail(cp, "RuntimeError: the accept job names no closeup_splice.py (me)");
    CpBuf jl = {0};
    for (size_t i = 0; i < lines->n; i++) { if (i) cb_puts(&jl, ", "); cb_puts(&jl, lines->items[i]->s); }
    cb_put(&jl, "", 1);
    Pv *argv = pv_list(a);
    pv_append(a, argv, pv_str(a, ac->py));
    pv_append(a, argv, pv_str(a, "-u"));
    pv_append(a, argv, pv_str(a, me));
    pv_append(a, argv, pv_str(a, "basemap"));
    pv_append(a, argv, pv_str(a, ac->cid));
    Pv *tags = pv_list(a);
    pv_append(a, tags, pv_str(a, ac->cid));
    pv_append(a, tags, pv_str(a, "basemap"));
    Pv *spec = cp_kw(a, "name", pv_str(a, cp_ff_fmt(a, "[close-up %s] basemap: %s", ac->cid, jl.p ? jl.p : "")),
                     "owner", pv_str(a, "annotator"), "argv", argv, "cwd", pv_str(a, ac->root), "mem_cap", pv_bool(a, 0),
                     "priority", pv_int(a, 9), "after", pv_list(a), "tags", tags, "env", pv_dict(a),
                     "resources", cp_kw(a, "mem_gb", pv_int(a, 32), "threads", pv_int(a, 1), "gpu", pv_str(a, "any"), "slots", pv_list(a), NULL),
                     "submit_key", pv_str(a, cp_ff_fmt(a, "annotator:closeup:%s:basemap", ac->cid)), NULL);
    free(jl.p);
    int st = 0;
    char *resp = NULL;
    if (cp_http(cp, "POST", "/api/jobs", cp_lb_dumps(a, spec), 60, &st, &resp))
        return cp_fail(cp, "URLError: <urlopen error [WinError 10061] No connection could be made because the target machine actively refused it>");
    if (st < 200 || st >= 300) return cp_fail(cp, "HTTPError: HTTP Error %d", st);
    const char *err = NULL;
    Pv *r = cp_lb_json(cp, resp, &err);
    const Pv *jid = r ? pv_get(r, "id") : NULL;
    if (!jid) return cp_fail(cp, "KeyError: 'id'");
    *id = cp_ac_i(jid);
    return CP_OK;
}

/* --------------------------------------------------------------------------------------- the accept itself */

/* a step's unsupported answer, or its failure, ends the preflight: Python takes the accept */
static int cp_ac_unsupported(CpAc *ac, const char *what, const char *why)
{
    Cp *cp = ac->cp;
    ac->why = cp_ff_fmt(cp->arena, "%s: %s", what, why ? why : cp->error[0] ? cp->error : "unsupported");
    cp->error[0] = 0;
    return CP_REFUSED;
}

static int cp_accept_locked(CpAc *ac)
{
    Cp *cp = ac->cp;
    Arena_T a = cp->arena;
    int rc = CP_OK;
    ac->req = cp_ac_read(ac, cp_pj(a, ac->cdir, "request.json"));
    if (!ac->req) return CP_ERROR;
    Pv *cfg = cp_ac_read(ac, ac->config);
    if (!cfg) return CP_ERROR;
    const Pv *rsheet = pv_get(ac->req, "sheet"), *rline = pv_get(ac->req, "line");
    if (!rsheet || rsheet->kind != PV_STR) return cp_fail(cp, "KeyError: 'sheet'");
    if (!rline || rline->kind != PV_STR) return cp_fail(cp, "KeyError: 'line'");
    if (!cp_ac_sheet(cfg, rsheet->s))
        return cp_fail(cp, "ValueError: %s: this sheet is no longer active; the saved acceptance and preview are retained. Restore "
                           "or migrate the sheet before applying this close-up.", rsheet->s);
    Pv *patch = (Pv *)pv_get(ac->s, "patch");
    if (!patch || patch->kind != PV_DICT) return cp_fail(cp, "KeyError: 'patch'");
    const Pv *ars = pv_get(ac->req, "assembly_replacement_sources"), *op = pv_get(ac->req, "operation");
    if (cp_lb_truthy(pv_get(ac->req, "assembly_import"))) return cp_ac_unsupported(ac, "the request", "an assembly import");
    if (ars && ars->kind != PV_NONE) return cp_ac_unsupported(ac, "the request", "an assembly replacement");
    if (op && op->kind == PV_STR && !strcmp(op->s, "depth-restore")) return cp_ac_unsupported(ac, "the request", "a depth restoration");
    Pv *lines = NULL;
    if ((rc = cp_affected_lines(cp, ac->ws, ac->req, &lines))) return rc;
    Pv *move = NULL;
    if ((rc = cp_ac_settle(ac, patch, &patch, &move))) return rc;
    const Pv *drop = pv_get(ac->req, "drop_pieces");
    const Pv *done = pv_get(ac->job, "labels_done");
    Pv *ours = pv_list(a);
    for (size_t i = 0; i < lines->n; i++) if (!cp_ac_in(done, lines->items[i]->s)) pv_append(a, ours, lines->items[i]);
    char *lab = cp_pj(a, ac->ws, "labels");

    /* ---- the preflight: every step this accept will take done in C, else Python accepts (nothing written yet) */
    {
        Pv *se0 = cp_ac_sheet(cfg, rsheet->s), *se = cp_ac_copy(a, se0), *np = pv_list(a);
        const Pv *old = pv_get(se0, "patches"), *rep = pv_get(patch, "replaces_closeups");
        for (size_t i = 0; old && old->kind == PV_LIST && i < old->n; i++) {
            const Pv *pid = pv_get(old->items[i], "id");
            int gone = pid && pid->kind == PV_STR && (!strcmp(pid->s, ac->cid) || cp_ac_in(rep, pid->s));
            if (!gone) pv_append(a, np, old->items[i]);
        }
        pv_append(a, np, patch);
        pv_set(a, se, "patches", np);
        Pv *cfg2 = cp_ac_copy(a, cfg), *sheets = pv_list(a);
        const Pv *ss = pv_get(cfg, "sheets");
        for (size_t i = 0; ss && i < ss->n; i++) pv_append(a, sheets, ss->items[i] == se0 ? se : ss->items[i]);
        pv_set(a, cfg2, "sheets", sheets);
        Pv *reg0 = cp_ac_read(ac, cp_pj(a, cp_pj(a, cp_pj(a, ac->ws, "regions"), rline->s), "region.json"));
        if (!reg0) return cp_ac_unsupported(ac, "the line", NULL);
        const Pv *li = pv_get(ac->req, "line_index"), *pb0 = pv_get(reg0, "page_box");
        if (!cp_ac_rect_ok(pb0, 4)) return cp_ac_unsupported(ac, rline->s, "no page box");
        long long h_new = cp_ac_patched(np, li, pb0, 0), w_new = cp_ac_patched(np, li, pb0, 1);
        if (h_new > cp_ac_i(pv_get(reg0, "height")) || w_new > cp_ac_i(pv_get(reg0, "width"))) {
            Pv *res = NULL;                                      /* pad_labels' masks: 8-bit gray, else Python pads */
            Pv *pj = cp_kw(a, "lab", pv_str(a, lab), "line", (Pv *)rline, "h_new", pv_int(a, h_new), "w_new", pv_int(a, w_new),
                           "check_only", pv_bool(a, 1), NULL);
            if (cp_lb_pad(cp, pj, &res)) return cp_ac_unsupported(ac, cp_ff_fmt(a, "%s's label pad", rline->s), NULL);
            const char *stt = cp_bf_str(res, "status");
            if (stt && !strcmp(stt, "unsupported")) return cp_ac_unsupported(ac, cp_ff_fmt(a, "%s's label pad", rline->s), cp_bf_str(res, "why"));
        }
        for (size_t i = 0; i < lines->n; i++) {
            const char *line = lines->items[i]->s, *why = NULL;
            Pv *res = NULL;
            int brc = cp_ac_blit(ac, line, patch, drop, se, cfg2, 1, &res, &why);
            if (!brc && why) return cp_ac_unsupported(ac, cp_ff_fmt(a, "%s's blit", line), why);
            if (!brc) continue;
            cp->error[0] = 0;                                    /* a line Python rebuilds: its fills' maps must be 8-bit */
            Pv *info = cp_ac_read(ac, cp_pj(a, cp_pj(a, cp_pj(a, ac->ws, "regions"), line), "region.json")), *frs = NULL;
            if (!info) return cp_ac_unsupported(ac, line, NULL);
            const Pv *pb = pv_get(info, "page_box");
            if (!cp_ac_rect_ok(pb, 4)) return cp_ac_unsupported(ac, line, "no page box");
            long long box[4];
            for (int k = 0; k < 4; k++) box[k] = cp_ac_i(pb->items[k]);
            Pv *one = pv_list(a);
            pv_append(a, one, patch);
            if (cp_apply_patches(cp, pv_get(info, "fragments"), one, box, pv_get(info, "line"), &frs)) return cp_ac_unsupported(ac, line, NULL);
            Pv *pinfo = cp_ac_copy(a, info), *pf = NULL, *fills = NULL;
            pv_set(a, pinfo, "fragments", frs);
            for (size_t k = 0; k < frs->n && !pf; k++) {
                const Pv *cu = pv_get(frs->items[k], "closeup"), *pid = pv_get(patch, "id");
                if (cu && pid && pv_equal(cu, pid)) pf = frs->items[k];
            }
            if (cp_ac_fills(ac, pinfo, pf, patch, &fills)) { cp->error[0] = 0; continue; }   /* raised where Python raises it */
            for (size_t r = 0; r < fills->n; r++) {
                const Pv *items = pv_get(fills->items[r], "items");
                for (size_t k = 0; k < items->n; k++)
                    if (cp_tif_is_u8(cp_bf_str(items->items[k], "map")) != 1)
                        return cp_ac_unsupported(ac, cp_ff_fmt(a, "%s's ft_maps fit", line), "a close-up's map is not an 8-bit one-page map");
            }
        }
        int miss = 0;
        Pv *st = cp_rec_read(cp, cp_ff_fmt(a, "%s/state.json", ac->cdir), &miss);
        if (!st) return cp_ac_unsupported(ac, "the state", NULL);
        const Pv *erased = pv_get(st, "accept_erased");
        for (size_t i = 0; i < ours->n; i++) {
            const char *line = ours->items[i]->s;
            if (cp_lb_truthy(erased) && pv_get(erased, line)) continue;
            Pv *reg = cp_ac_read(ac, cp_pj(a, cp_pj(a, cp_pj(a, ac->ws, "regions"), line), "region.json")), *res = NULL;
            if (!reg) return cp_ac_unsupported(ac, line, NULL);
            if (cp_lb_erase(cp, cp_ac_erase_job(ac, line, cp_ac_erase_rects(ac, reg, patch, drop, line), 1), &res))
                return cp_ac_unsupported(ac, cp_ff_fmt(a, "%s's label erase", line), NULL);
            const char *stt = cp_bf_str(res, "status");
            if (stt && !strcmp(stt, "unsupported")) return cp_ac_unsupported(ac, cp_ff_fmt(a, "%s's label erase", line), cp_bf_str(res, "why"));
        }
        Pv *mj = NULL, *res = NULL;
        if (cp_ac_merge_job(ac, h_new, w_new, 1, &mj)) cp->error[0] = 0;        /* raised where Python raises it */
        else if (mj) {
            if (cp_lb_merge(cp, mj, &res)) return cp_ac_unsupported(ac, "the preview's label merge", NULL);
            const char *stt = cp_bf_str(res, "status");
            if (stt && !strcmp(stt, "unsupported")) return cp_ac_unsupported(ac, "the preview's label merge", cp_bf_str(res, "why"));
        }
    }

    /* ---- accept_locked, from its first write */
    pv_set(a, ac->s, "destination_moved", move);
    if ((rc = cp_ac_state(ac, cp_kw(a, "destination_moved", move, NULL)))) return rc;
    const Pv *scroll = pv_get(ac->req, "scroll");
    if ((rc = cp_ac_wait_quiet(ac, "the accept", scroll && scroll->kind == PV_STR ? scroll->s : NULL))) return rc;
    size_t ns = 4 * ours->n;
    const char **settle = ARENA_ALLOC(a, (ns + 1) * sizeof *settle);
    for (size_t i = 0; i < ours->n; i++)
        for (int k = 0; k < 4; k++) settle[4 * i + (size_t)k] = cp_pj(a, lab, cp_ff_fmt(a, "%s%s", ours->items[i]->s, CP_AC_SFX[k]));
    if (!cp_wait_settled(settle, ns, 5.0, 120.0))
        return cp_fail(cp, "SystemExit: the label files of %s kept changing for 2 min: is a line still open and painted on?", cp_ac_repr(ac, ours));
    /* the strips as they were: one baseline each (history snapshots) */
    char *saved_path = cp_pj(a, ac->cdir, "before_regions.json");
    Pv *saved = pv_dict(a);
    for (size_t i = 0; i < lines->n; i++) {
        const char *line = lines->items[i]->s;
        char *dir = cp_pj(a, cp_pj(a, ac->ws, "regions"), line);
        Pv *info = cp_ac_read(ac, cp_pj(a, dir, "region.json")), *receipt = NULL;
        if (!info) return CP_ERROR;
        Pv *region = cp_ac_copy(a, info);
        pv_set(a, region, "name", pv_str(a, line));
        pv_set(a, region, "dir", pv_str(a, dir));
        if ((rc = cp_snapshot_region(cp, ac->ws, region, "Original strip without close-ups", 1, cp_ac_now(ac), 32.0 * 1073741824.0, &receipt))) return rc;
        pv_set(a, saved, line, receipt);
        if ((rc = cp_write_json_atomic(cp, saved_path, saved, 1, 1))) return rc;
    }
    if ((rc = cp_write_json_atomic(cp, saved_path, saved, 1, 1))) return rc;
    Pv *prev = pv_dict(a);
    for (size_t i = 0; i < saved->n; i++) pv_set(a, prev, saved->keys[i], (Pv *)pv_get(pv_get(saved->items[i], "region"), "name"));
    if ((rc = cp_ac_state(ac, cp_kw(a, "previous_regions", prev, NULL)))) return rc;
    char *comparison = cp_pj(a, ac->cdir, "comparison.json");
    if (cp_is_file(comparison)) {
        Pv *review = cp_ac_read(ac, comparison);
        if (!review) return CP_ERROR;
        const Pv *before = pv_get(review, "before");
        if (before && before->kind == PV_STR && pv_get(saved, before->s)) {
            review = cp_retire_strip_comparison(a, review, pv_get(saved, before->s));
            if ((rc = cp_write_json_atomic(cp, comparison, review, 1, 1))) return rc;
            if ((rc = cp_ac_state(ac, cp_kw(a, "comparison", pv_none(a), "comparison_token", pv_none(a),
                                            "comparison_error", (Pv *)pv_get(review, "reason"), NULL)))) return rc;
        }
    }
    /* the strips' strokes on the replaced papyrus erased */
    int miss = 0;
    Pv *st = cp_rec_read(cp, cp_ff_fmt(a, "%s/state.json", ac->cdir), &miss);
    if (!st) return CP_ERROR;
    const Pv *ae = pv_get(st, "accept_erased");
    Pv *erased = cp_lb_truthy(ae) ? cp_ac_copy(a, ae) : pv_dict(a);
    for (size_t i = 0; i < ours->n; i++) {
        const char *line = ours->items[i]->s;
        if (pv_get(erased, line)) continue;
        Pv *reg = cp_ac_read(ac, cp_pj(a, cp_pj(a, cp_pj(a, ac->ws, "regions"), line), "region.json")), *res = NULL;
        if (!reg) return CP_ERROR;
        Pv *rects = cp_ac_erase_rects(ac, reg, patch, drop, line);
        if ((rc = cp_lb_erase(cp, cp_ac_erase_job(ac, line, rects, 0), &res))) return rc;
        const char *stt = cp_bf_str(res, "status");
        if (stt && !strcmp(stt, "unsupported"))
            return cp_fail(cp, "RuntimeError: %s's labels changed to a form the native accept does not take (%s); retry the accept",
                           line, cp_bf_str(res, "why"));
        pv_set(a, erased, line, pv_int(a, cp_ac_i(pv_get(res, "erased_px"))));
        if ((rc = cp_ac_state(ac, cp_kw(a, "accept_erased", erased, NULL)))) return rc;
    }
    /* the patch into the sheet's config entry (the preview stays served and writable) */
    cfg = cp_ac_read(ac, ac->config);
    if (!cfg) return CP_ERROR;
    const Pv *cps = pv_get(cfg, "closeup_previews"), *pvn = pv_get(ac->s, "preview");
    for (size_t i = 0; cps && cps->kind == PV_LIST && i < cps->n; i++) {
        const Pv *n = pv_get(cps->items[i], "name");
        if (n && pvn && pv_equal(n, pvn) && cp_lb_truthy(cps->items[i])) {
            if ((rc = cp_ac_state(ac, cp_kw(a, "accept_preview_spec", cps->items[i], NULL)))) return rc;
            break;
        }
    }
    Pv *ej = cp_kw(a, "config", pv_str(a, ac->config), "ws", pv_str(a, ac->ws), "cid", pv_str(a, ac->cid), "out", pv_str(a, ac->outc),
                   "stamp", pv_str(a, cp_ac_strftime(a, "%Y%m%d_%H%M%S")), "sheet", (Pv *)rsheet, "patch", patch, NULL);
    if (pv_get(ac->job, "now")) pv_set(a, ej, "now", (Pv *)pv_get(ac->job, "now"));
    if ((rc = cp_edit_config(cp, ej, "put_patch"))) return rc;
    cfg = cp_ac_read(ac, ac->config);
    if (!cfg) return CP_ERROR;
    Pv *se = cp_ac_sheet(cfg, rsheet->s);
    if (!se) return cp_fail(cp, "StopIteration: ");
    Pv *reg0 = cp_ac_read(ac, cp_pj(a, cp_pj(a, cp_pj(a, ac->ws, "regions"), rline->s), "region.json"));
    if (!reg0) return CP_ERROR;
    const Pv *li = pv_get(ac->req, "line_index"), *pb0 = pv_get(reg0, "page_box");
    if (!cp_ac_rect_ok(pb0, 4)) return cp_fail(cp, "KeyError: 'page_box'");
    long long h_new = cp_ac_patched(pv_get(se, "patches"), li, pb0, 0), w_new = cp_ac_patched(pv_get(se, "patches"), li, pb0, 1);
    if (h_new > cp_ac_i(pv_get(reg0, "height")) || w_new > cp_ac_i(pv_get(reg0, "width"))) {
        Pv *res = NULL;
        Pv *pj = cp_kw(a, "lab", pv_str(a, lab), "line", (Pv *)rline, "h_new", pv_int(a, h_new), "w_new", pv_int(a, w_new), NULL);
        if ((rc = cp_lb_pad(cp, pj, &res))) return rc;
        const char *stt = cp_bf_str(res, "status");
        if (stt && !strcmp(stt, "unsupported"))
            return cp_fail(cp, "RuntimeError: %s's masks changed to a form the native accept does not take (%s); retry the accept",
                           rline->s, cp_bf_str(res, "why"));
        cp_pylog("%s: %s grows to %lld x %lld; its masks padded", ac->cid, rline->s, w_new, h_new);
    }
    Pv *pre = pv_dict(a);
    for (size_t i = 0; i < lines->n; i++) {
        Pv *info = cp_ac_read(ac, cp_pj(a, cp_pj(a, cp_pj(a, ac->ws, "regions"), lines->items[i]->s), "region.json"));
        if (!info) return CP_ERROR;
        pv_set(a, pre, lines->items[i]->s, info);
    }
    /* the blits; a line the blit refuses is rebuilt from the sheet */
    Pv *blits = pv_dict(a), *rebuilt = pv_list(a);
    for (size_t i = 0; i < lines->n; i++) {
        const char *line = lines->items[i]->s, *why = NULL;
        double t = ves_clock_sec();
        Pv *res = NULL;
        if ((rc = cp_ac_blit(ac, line, patch, drop, se, cfg, 0, &res, &why))) {
            cp_pylog("%s: %s not blitted (%s); rebuilding it", ac->cid, line, cp_ac_exc_repr(ac, cp->error));
            cp->error[0] = 0;
            rc = CP_OK;
            pv_append(a, rebuilt, lines->items[i]);
            continue;
        }
        if (why) return cp_fail(cp, "RuntimeError: %s could not be blitted in C after the accept began (%s); retry the accept", line, why);
        pv_set(a, blits, line, res);
        cp_pylog("%s: %s blitted (%.0fs): %s", ac->cid, line, ves_clock_sec() - t, cp_ac_repr(ac, res));
    }
    Pv *redraw = pv_list(a), *base_fit = pv_dict(a);
    if (rebuilt->n) {
        /* readerv2_annotate build --no-maps --no-migrate-labels --only <lines> (rebuild_argv), watched */
        size_t n = rebuilt->n;
        const char **argv = ARENA_ALLOC(a, (n + 8) * sizeof *argv);
        argv[0] = ac->py; argv[1] = "-u"; argv[2] = ac->annotate; argv[3] = "build"; argv[4] = "--no-maps";
        argv[5] = "--no-migrate-labels"; argv[6] = "--only";
        for (size_t i = 0; i < n; i++) argv[7 + i] = rebuilt->items[i]->s;
        argv[7 + n] = NULL;
        long long code = 1;
        char *logp = cp_pj(a, ac->outc, "annotator_build.log");
        if ((rc = cp_ac_run_watched(ac, argv, logp, 120.0, &code))) return rc;
        if (code) return cp_fail(cp, "SystemExit: strip rebuild exit %lld (see %s/annotator_build.log)", code, ac->outc);
        for (size_t i = 0; i < n; i++) {
            const char *line = rebuilt->items[i]->s, *how = NULL, *note = NULL;
            cp_ac_carry(ac, line, pv_get(pre, line), cfg, se, &how, &note);
            if (!how && (rc = cp_ac_retire_stale_base(ac, line))) return rc;
            if (!how || strcmp(how, "exact")) pv_append(a, redraw, rebuilt->items[i]);
            pv_set(a, base_fit, line, pv_str(a, how ? how : "retired"));
            cp_pylog("%s: %s base map %s: %s", ac->cid, line, how ? how : "retired (the basemap job draws it)", note);
        }
        for (size_t i = 0; i < n; i++) {                            /* the rebuild writes the catalogue, not ft_maps */
            const char *line = rebuilt->items[i]->s;
            Pv *info = cp_ac_read(ac, cp_pj(a, cp_pj(a, cp_pj(a, ac->ws, "regions"), line), "region.json")), *changed = NULL;
            if (!info) return CP_ERROR;
            const Pv *frs = pv_get(info, "fragments"), *pid = pv_get(patch, "id"), *pf = NULL;
            for (size_t k = 0; frs && frs->kind == PV_LIST && k < frs->n && !pf; k++) {
                const Pv *cu = pv_get(frs->items[k], "closeup");
                if (cu && pid && pv_equal(cu, pid)) pf = frs->items[k];
            }
            Pv *gone = cp_removed_rects(a, pv_get(pre, line), patch, drop);
            if ((rc = cp_ac_fit_rebuilt(ac, line, info, pf, patch, gone, &changed))) return rc;
            cp_pylog("%s: %s ft_maps: %s", ac->cid, line, cp_ac_repr(ac, changed));
        }
    }
    /* the short final handoff: the preview's strokes, then the preview leaves the config */
    char fin[33];
    cp_uuid_hex(fin);
    if ((rc = cp_ac_state(ac, cp_kw(a, "accept_finalize", pv_str(a, fin), NULL)))) return rc;
    cp_report("Strip ready; saving the accepted preview annotations");
    CpLock lk;
    if ((rc = cp_lock(cp, cp_pj(a, ac->cdir, "preview.labels.lock"), 7200, 0, &lk))) return rc;
    long long carried = 0;
    Pv *mj = NULL, *mres = NULL;
    if ((rc = cp_ac_merge_job(ac, h_new, w_new, 0, &mj))) goto unlock;
    if (mj) {
        if ((rc = cp_lb_merge(cp, mj, &mres))) goto unlock;
        const char *stt = cp_bf_str(mres, "status");
        if (stt && !strcmp(stt, "unsupported")) {
            rc = cp_fail(cp, "RuntimeError: the preview's labels changed to a form the native accept does not take (%s); retry the accept",
                         cp_bf_str(mres, "why"));
            goto unlock;
        }
        long long sk = cp_ac_i(pv_get(mres, "skipped"));
        carried = cp_ac_i(pv_get(mres, "carried"));
        if (sk) cp_pylog("%s: %lld preview strokes drawn in a turned frame were not carried (kept with the preview files)", ac->cid, sk);
        cp_pylog("%s: %lld strokes painted on the preview carried into %s", ac->cid, carried, rline->s);
    }
    pv_set(a, ej, "stamp", pv_str(a, cp_ac_strftime(a, "%Y%m%d_%H%M%S")));
    if ((rc = cp_edit_config(cp, ej, "remove_preview"))) goto unlock;
    {
        size_t n = lines->n;
        const char **argv = ARENA_ALLOC(a, (n + 6) * sizeof *argv);
        argv[0] = ac->py; argv[1] = "-u"; argv[2] = ac->annotate; argv[3] = "workspace"; argv[4] = "--only";
        for (size_t i = 0; i < n; i++) argv[5 + i] = lines->items[i]->s;
        argv[5 + n] = NULL;
        long long code = -1;
        char *logp = cp_pj(a, ac->outc, "annotator_build.log");
        if (cp_ac_run(argv, logp, logp, 1, &code)) { rc = cp_fail(cp, "FileNotFoundError: [WinError 2] cannot start %s", ac->py); goto unlock; }
        if (code) {
            Pv *cmd = pv_list(a);
            for (size_t i = 0; argv[i]; i++) pv_append(a, cmd, pv_str(a, argv[i]));
            rc = cp_fail(cp, "CalledProcessError: Command '%s' returned non-zero exit status %lld.", cp_ac_repr(ac, cmd), code);
            goto unlock;
        }
    }
    Pv *kept = NULL;
    if ((rc = cp_ac_keep_preview_labels(ac, &kept))) goto unlock;
    {
        const Pv *pv = pv_get(ac->s, "preview"), *sl = pv_get(ac->s, "line");
        if ((rc = cp_archive_preview(cp, ac->ws, ac->cid, pv && pv->kind == PV_STR ? pv->s : NULL, sl && sl->kind == PV_STR ? sl->s : NULL))) goto unlock;
    }
    {
        Pv *ld = pv_list(a);
        for (size_t i = 0; done && done->kind == PV_LIST && i < done->n; i++) pv_append(a, ld, done->items[i]);
        for (size_t i = 1; i < ld->n; i++)
            for (size_t j = i; j > 0 && strcmp(ld->items[j - 1]->s, ld->items[j]->s) > 0; j--) { Pv *t = ld->items[j]; ld->items[j] = ld->items[j - 1]; ld->items[j - 1] = t; }
        Pv *bl = pv_list(a);
        for (size_t i = 0; i < blits->n; i++) pv_append(a, bl, pv_str(a, blits->keys[i]));
        for (size_t i = 1; i < bl->n; i++)
            for (size_t j = i; j > 0 && strcmp(bl->items[j - 1]->s, bl->items[j]->s) > 0; j--) { Pv *t = bl->items[j]; bl->items[j] = bl->items[j - 1]; bl->items[j - 1] = t; }
        rc = cp_ac_state(ac, cp_kw(a, "state", pv_str(a, "accepted"), "lines", lines, "erased_px", erased, "labels_done", ld,
                                   "blitted", bl, "rebuilt", rebuilt, "base_fit", base_fit, "basemap_lines", redraw,
                                   "preview_strokes_carried", pv_int(a, carried), "preview_label_files", kept,
                                   "applied_utc", pv_str(a, cp_ac_now(ac)), "accept_finalize", pv_none(a), "error", pv_none(a), NULL));
        if (!rc)
            cp_pylog("%s: ACCEPTED -- %s (blitted %s, rebuilt %s, base maps %s); labelled px erased %s", ac->cid,
                     cp_ac_repr(ac, lines), cp_ac_repr(ac, bl), cp_ac_repr(ac, rebuilt), cp_ac_repr(ac, base_fit), cp_ac_repr(ac, erased));
    }
unlock:
    cp_unlock(&lk);
    if (rc || !redraw->n) return rc;
    /* the base maps of the lines not carried exactly: one job on any free card; the accept stands either way */
    long long id = 0;
    if (cp_ac_submit_basemap(ac, redraw, &id)) {
        char *e = cp_ac_exc_repr(ac, cp->error);
        cp->error[0] = 0;
        if (strlen(e) > 500) e[500] = 0;
        rc = cp_ac_state(ac, cp_kw(a, "basemap_error", pv_str(a, e), NULL));
        cp_pylog("%s: base maps of %s NOT queued (%s); run: closeup_splice.py basemap %s", ac->cid, cp_ac_repr(ac, redraw), e, ac->cid);
        return rc;
    }
    return cp_ac_state(ac, cp_kw(a, "basemap_job", pv_int(a, id), NULL));
}

/* ------------------------------------------------------------------------------------- engine_audit.resolve */

/* Hasher.sha: the file's sha256 (hex), NULL when it does not exist */
static char *cp_file_sha256(Arena_T a, const char *path)
{
    if (!cp_is_file(path)) return NULL;
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    VesSha256 h;
    VesSha256_init(&h);
    unsigned char *buf = malloc(1 << 20);
    size_t k;
    while (buf && (k = fread(buf, 1, 1 << 20, fp)) > 0) VesSha256_update(&h, buf, k);
    free(buf);
    fclose(fp);
    char hex[65];
    VesSha256_hex(&h, hex);
    return cp_strdup(a, hex);
}

static char *cp_slashes(Arena_T a, const char *p)
{
    char *s = cp_strdup(a, p);
    for (char *c = s; *c; c++) if (*c == '\\') *c = '/';
    return s;
}

/* sorted(d) of a dict's keys, as Python's list repr */
static char *cp_sorted_keys(Arena_T a, const Pv *d)
{
    Pv *l = pv_list(a);
    for (size_t i = 0; d && d->kind == PV_DICT && i < d->n; i++) pv_append(a, l, pv_str(a, d->keys[i]));
    for (size_t i = 1; i < l->n; i++)
        for (size_t j = i; j > 0 && strcmp(l->items[j - 1]->s, l->items[j]->s) > 0; j--) { Pv *t = l->items[j]; l->items[j] = l->items[j - 1]; l->items[j - 1] = t; }
    return pv_text(a, l, 0);
}

static char *cp_repr_str(Arena_T a, const char *s)
{
    return pv_text(a, pv_str(a, s), 0);
}

/* engine_audit.resolve(role): the run spec's pin (VESUVIUS_RUN_SPEC), else this machine's own engine
 * (configs/engines.local.json), else the registry's record (configs/engines.json), its sha256 checked:
 * {path (absolute, '/'), rel, sha256, engine[, run_spec | local]} -- the texts and types of resolve's errors */
static int cp_resolve_role(Cp *cp, const char *root, const char *role, Pv **out)
{
    Arena_T a = cp->arena;
    const char *sp = getenv("VESUVIUS_RUN_SPEC");
    int miss = 0;
    if (sp && *sp) {
        Pv *spec = cp_rec_read(cp, sp, &miss);
        if (!spec) return CP_ERROR;
        if (miss) return cp_fail(cp, "FileNotFoundError: [Errno 2] No such file or directory: %s", cp_repr_str(a, sp));
        const Pv *mv = pv_get(spec, "moved_to");
        if (mv && mv->kind == PV_STR) {
            sp = mv->s;
            spec = cp_rec_read(cp, sp, &miss);
            if (!spec) return CP_ERROR;
            if (miss) return cp_fail(cp, "FileNotFoundError: [Errno 2] No such file or directory: %s", cp_repr_str(a, sp));
        }
        const Pv *pins = pv_get(spec, "engines");
        if (!pins || pins->kind != PV_DICT || !pins->n)
            return cp_fail(cp, "RuntimeError: engine_audit.resolve: the run spec %s pins no engines (VESUVIUS_RUN_SPEC)", sp);
        const Pv *e = pv_get(pins, role);
        if (!e)
            return cp_fail(cp, "RuntimeError: engine_audit.resolve: the run spec %s pins no %s engine -- a run takes its engines "
                               "only from its spec (it pins %s)", sp, cp_repr_str(a, role), cp_sorted_keys(a, pins));
        const char *rel = cp_bf_str(e, "path"), *sha = cp_bf_str(e, "sha256");
        if (!rel) return cp_fail(cp, "KeyError: 'path'");
        if (!sha) return cp_fail(cp, "KeyError: 'sha256'");
        char *p = cp_pj(a, root, rel), *h = cp_file_sha256(a, p);
        if (!h) return cp_fail(cp, "RuntimeError: engine_audit.resolve: the run spec %s pins %s = %s, which does not exist", sp, role, rel);
        if (strcmp(h, sha))
            return cp_fail(cp, "RuntimeError: engine_audit.resolve: the run spec %s pins %s = %s at %.12s, the file is %.12s", sp, role, rel, sha, h);
        const Pv *en = pv_get(e, "engine");
        *out = cp_kw(a, "path", pv_str(a, cp_slashes(a, p)), "rel", pv_str(a, rel), "sha256", pv_str(a, sha),
                     "engine", en ? (Pv *)en : pv_none(a), "run_spec", pv_str(a, sp), NULL);
        return CP_OK;
    }
    char *lp = cp_pj(a, cp_pj(a, root, "configs"), "engines.local.json");
    if (cp_is_file(lp)) {
        Pv *loc = cp_rec_read(cp, lp, &miss);
        if (!loc) return CP_ERROR;
        const Pv *roles = pv_get(loc, "roles"), *e = cp_lb_truthy(roles) ? pv_get(roles, role) : NULL;
        if (e) {
            const char *rel = cp_bf_str(e, "path"), *sha = cp_bf_str(e, "sha256");
            if (!rel) return cp_fail(cp, "KeyError: 'path'");
            if (!sha) return cp_fail(cp, "KeyError: 'sha256'");
            char *p = cp_pj(a, root, rel), *h = cp_file_sha256(a, p);
            if (!h) return cp_fail(cp, "RuntimeError: engine_audit.resolve: this machine's %s engine %s (configs/engines.local.json) does not exist", role, rel);
            if (strcmp(h, sha))
                return cp_fail(cp, "RuntimeError: engine_audit.resolve: this machine's %s engine %s is %.12s, configs/engines.local.json "
                                   "says %.12s: run register-local again", role, rel, h, sha);
            const Pv *en = pv_get(e, "engine");
            *out = cp_kw(a, "path", pv_str(a, cp_slashes(a, p)), "rel", pv_str(a, rel), "sha256", pv_str(a, sha),
                         "engine", en ? (Pv *)en : pv_none(a), "local", pv_bool(a, 1), NULL);
            return CP_OK;
        }
    }
    char *rp = cp_pj(a, cp_pj(a, root, "configs"), "engines.json");
    Pv *reg = cp_rec_read(cp, rp, &miss);
    if (!reg) return CP_ERROR;
    if (miss) return cp_fail(cp, "FileNotFoundError: [Errno 2] No such file or directory: %s", cp_repr_str(a, rp));
    const Pv *roles = pv_get(reg, "roles"), *r = roles ? pv_get(roles, role) : NULL;
    if (!r) {
        char *msg = cp_ff_fmt(a, "engine_audit.resolve: no role %s in %s (roles: %s)", cp_repr_str(a, role), rp, cp_sorted_keys(a, roles));
        return cp_fail(cp, "KeyError: %s", cp_repr_str(a, msg));     /* str(KeyError(msg)) is repr(msg) */
    }
    const Pv *e = pv_get(r, "record");
    const char *rel = e ? cp_bf_str(e, "path") : NULL, *sha = e ? cp_bf_str(e, "sha256") : NULL;
    if (!rel) return cp_fail(cp, "KeyError: 'path'");
    if (!sha) return cp_fail(cp, "KeyError: 'sha256'");
    char *p = cp_pj(a, root, rel), *h = cp_file_sha256(a, p);
    if (!h) return cp_fail(cp, "RuntimeError: engine_audit.resolve: the %s record %s does not exist", role, rel);
    if (strcmp(h, sha)) return cp_fail(cp, "RuntimeError: engine_audit.resolve: the %s record %s is %.12s, the registry says %.12s", role, rel, h, sha);
    const Pv *en = pv_get(e, "engine");
    *out = cp_kw(a, "path", pv_str(a, cp_slashes(a, p)), "rel", pv_str(a, rel), "sha256", pv_str(a, sha),
                 "engine", en ? (Pv *)en : pv_none(a), NULL);
    return CP_OK;
}

/* ------------------------------------------------------------------------------------- cmd_accept, around it */

/* closeup_writers.scope's waiting(): the claim lowered, 'Waiting for writer of ...' every 30 s; claim.restore() when held */
typedef struct CpAcWait {
    Cp *cp;
    CpWaitClaim claim;
    double began, next_note;
    const char *names;
} CpAcWait;

static void cp_ac_waiting(void *ctx)
{
    CpAcWait *w = ctx;
    cp_wait_lower(w->cp, &w->claim);
    if (ves_clock_sec() >= w->next_note) {
        cp_report(cp_ff_fmt(w->cp->arena, "Waiting for writer of %s (%lld s)", w->names, (long long)(ves_clock_sec() - w->began)));
        w->next_note = ves_clock_sec() + 30;
    }
}

static void cp_ac_waited(void *ctx)
{
    CpAcWait *w = ctx;
    cp_wait_restore(w->cp, &w->claim);
}

/* closeup_accept.commit(directory): the decision's receipt, made once under decision.lock */
static int cp_ac_commit(CpAc *ac, Pv **receipt)
{
    Cp *cp = ac->cp;
    Arena_T a = cp->arena;
    CpLock lk;
    int rc = cp_lock(cp, cp_pj(a, ac->cdir, "decision.lock"), -1, 0, &lk);
    if (rc) return rc;
    char *ap = cp_pj(a, ac->cdir, "accept.json");
    if (cp_is_file(ap)) {
        Pv *r = cp_ac_read(ac, ap);
        if (r && cp_lb_truthy(r)) { cp_unlock(&lk); *receipt = r; return CP_OK; }
        if (!r) { cp_unlock(&lk); return CP_ERROR; }
    }
    Pv *st = cp_ac_read(ac, cp_pj(a, ac->cdir, "state.json"));
    if (!st) { cp_unlock(&lk); return CP_ERROR; }
    const Pv *state = pv_get(st, "state"), *pv = pv_get(st, "preview");
    if (!(state && state->kind == PV_STR && !strcmp(state->s, "staged")) || !cp_lb_truthy(pv_get(st, "patch")) || !cp_lb_truthy(pv)) {
        cp_unlock(&lk);
        return cp_fail(cp, "ValueError: %s is not a checked preview ready for acceptance", ac->cid);
    }
    if (pv->kind != PV_STR || !cp_is_file(cp_pj(a, cp_pj(a, cp_pj(a, ac->ws, "regions"), pv->s), "region.json"))) {
        cp_unlock(&lk);
        return cp_fail(cp, "ValueError: The checked preview is unavailable");
    }
    char u[33];
    cp_uuid_hex(u);
    Pv *r = cp_kw(a, "schema", pv_str(a, "closeup-accept-v1"), "id", pv_str(a, ac->cid), "token", pv_str(a, u),
                  "accepted_utc", pv_str(a, cp_ac_now(ac)), "staged", st, NULL);
    rc = cp_write_json_atomic(cp, ap, r, 1, 1);
    cp_unlock(&lk);
    if (!rc) *receipt = r;
    return rc;
}

/* closeup_writers.accept_scope: every strip losing a piece and the close-up's previews locked; the lines rechecked under
 * the locks, which widen until they hold every line the accept affects */
static int cp_ac_accept_scope(CpAc *ac, CpScope *sc, CpAcWait *w)
{
    Cp *cp = ac->cp;
    Arena_T a = cp->arena;
    Pv *regions = NULL;
    int rc = cp_affected_lines(cp, ac->ws, ac->req, &regions);
    if (rc) return rc;
    regions = cp_ac_copy(a, regions);
    for (;;) {
        Pv *names = cp_ac_copy(a, regions);
        Pv *st = cp_ac_read(ac, cp_pj(a, ac->cdir, "state.json"));
        if (!st) return CP_ERROR;
        static const char *const pk[2] = {"preview", "draft_preview"};
        for (int k = 0; k < 2; k++) {
            const Pv *v = pv_get(st, pk[k]);
            if (cp_lb_truthy(v) && v->kind == PV_STR && !cp_ac_in(names, v->s)) pv_append(a, names, (Pv *)v);
        }
        const char **rv = ARENA_ALLOC(a, (names->n + 1) * sizeof *rv);
        for (size_t i = 0; i < names->n; i++) rv[i] = names->items[i]->s;
        const char *cl[1] = {ac->cid};
        CpBuf nb = {0};                                          /* the keys as closeup_writers.keys names them */
        Pv *keys = pv_list(a);
        for (size_t i = 0; i < names->n + 1; i++) {
            char *s = i < names->n ? cp_ff_fmt(a, "region:%s", names->items[i]->s) : cp_ff_fmt(a, "closeup:%s", ac->cid);
            for (char *c = s; *c; c++) *c = (char)tolower((unsigned char)*c);
            if (!cp_ac_in(keys, s)) pv_append(a, keys, pv_str(a, s));
        }
        for (size_t i = 1; i < keys->n; i++)
            for (size_t j = i; j > 0 && strcmp(keys->items[j - 1]->s, keys->items[j]->s) > 0; j--) { Pv *t = keys->items[j]; keys->items[j] = keys->items[j - 1]; keys->items[j - 1] = t; }
        for (size_t i = 0; i < keys->n; i++) { if (i) cb_puts(&nb, ", "); cb_puts(&nb, keys->items[i]->s); }
        cb_put(&nb, "", 1);
        w->names = cp_strdup(a, nb.p ? nb.p : "");
        free(nb.p);
        w->began = ves_clock_sec();
        w->next_note = 0;
        if ((rc = cp_scope_enter_cb(cp, ac->ws, rv, names->n, cl, 1, -1, cp_ac_now(ac), sc, cp_ac_waiting, cp_ac_waited, w))) return rc;
        Pv *current = NULL;
        if ((rc = cp_affected_lines(cp, ac->ws, ac->req, &current))) { cp_scope_exit(sc); return rc; }
        int inside = 1;
        for (size_t i = 0; i < current->n; i++) inside &= cp_ac_in(regions, current->items[i]->s);
        if (inside) return CP_OK;
        cp_scope_exit(sc);
        for (size_t i = 0; i < current->n; i++) if (!cp_ac_in(regions, current->items[i]->s)) pv_append(a, regions, current->items[i]);
    }
}

/* restore_accept_preview: a failed publication keeps the decided preview served for more annotation and a retry */
static int cp_ac_restore_preview(CpAc *ac)
{
    Cp *cp = ac->cp;
    Arena_T a = cp->arena;
    Pv *req = cp_ac_read(ac, cp_pj(a, ac->cdir, "request.json")), *cfg = cp_ac_read(ac, ac->config);
    if (!req || !cfg) return CP_ERROR;
    const Pv *sheet = pv_get(req, "sheet");
    if (!sheet || sheet->kind != PV_STR) return cp_fail(cp, "KeyError: 'sheet'");
    if (!cp_ac_sheet(cfg, sheet->s)) return CP_OK;               /* a retired sheet retired its previews too */
    Pv *st = cp_ac_read(ac, cp_pj(a, ac->cdir, "state.json"));
    if (!st) return CP_ERROR;
    const Pv *spec = pv_get(st, "accept_preview_spec"), *pv = pv_get(ac->s, "preview");
    char *path = cp_pj(a, cp_pj(a, cp_pj(a, ac->ws, "regions"), pv && pv->kind == PV_STR ? pv->s : ""), "region.json");
    if (!cp_lb_truthy(spec) || !cp_is_file(path)) return CP_OK;
    Pv *ej = cp_kw(a, "config", pv_str(a, ac->config), "ws", pv_str(a, ac->ws), "cid", pv_str(a, ac->cid), "out", pv_str(a, ac->outc),
                   "stamp", pv_str(a, cp_ac_strftime(a, "%Y%m%d_%H%M%S")), "spec", (Pv *)spec, NULL);
    int rc = cp_edit_config(cp, ej, "put_preview");
    if (rc) return rc;
    Pv *reg = cp_ac_read(ac, path);
    if (!reg) return CP_ERROR;
    reg = cp_ac_copy(a, reg);
    char *dir = cp_strdup(a, path), *sep = strrchr(dir, CP_SEP);
    if (sep) *sep = 0;
    pv_set(a, reg, "dir", pv_str(a, dir));
    return cp_publish_region(cp, ac->ws, reg);
}

/* cmd_accept(cid, labels_done): the decision's receipt, wait_quiet, the writers' scope, the accepting state, then
 * accept_locked; a failure keeps the decision staged with its error and the preview served */
static int cp_cmd_accept(CpAc *ac)
{
    Cp *cp = ac->cp;
    Arena_T a = cp->arena;
    Pv *st = cp_ac_read(ac, cp_pj(a, ac->cdir, "state.json"));
    if (!st) return CP_ERROR;
    const Pv *state = pv_get(st, "state");
    if (state && state->kind == PV_STR && !strcmp(state->s, "accepted")) return CP_OK;
    Pv *decision = NULL;
    int rc = cp_ac_commit(ac, &decision);
    if (rc) return rc;
    ac->req = cp_ac_read(ac, cp_pj(a, ac->cdir, "request.json"));
    if (!ac->req) return CP_ERROR;
    const Pv *scroll = pv_get(ac->req, "scroll");
    if ((rc = cp_ac_wait_quiet(ac, "the accept", scroll && scroll->kind == PV_STR ? scroll->s : NULL))) return rc;
    CpScope sc;
    CpAcWait w;
    memset(&w, 0, sizeof w);
    w.cp = cp;
    w.claim = cp_wait_claim("it waits for region writers");
    if ((rc = cp_ac_accept_scope(ac, &sc, &w))) return rc;
    st = cp_ac_read(ac, cp_pj(a, ac->cdir, "state.json"));
    if (!st) { cp_scope_exit(&sc); return CP_ERROR; }
    state = pv_get(st, "state");
    if (state && state->kind == PV_STR && !strcmp(state->s, "accepted")) { cp_scope_exit(&sc); return CP_OK; }
    if (!(state && state->kind == PV_STR && (!strcmp(state->s, "staged") || !strcmp(state->s, "accepting")))) {
        rc = cp_fail(cp, "SystemExit: %s is %s: cannot finish its saved acceptance", ac->cid, state && state->kind == PV_STR ? state->s : "None");
        cp_scope_exit(&sc);
        return rc;
    }
    Pv *s = cp_ac_copy(a, st);                                   /* the exact checked result that was accepted */
    const Pv *staged = pv_get(decision, "staged");
    pv_set(a, s, "patch", (Pv *)pv_get(staged, "patch"));
    pv_set(a, s, "preview", (Pv *)pv_get(staged, "preview"));
    const Pv *au = pv_get(decision, "accepted_utc");
    rc = cp_ac_state(ac, cp_kw(a, "state", pv_str(a, "accepting"), "accepting_utc", pv_str(a, cp_ac_now(ac)),
                               "accepted_utc", au ? (Pv *)au : pv_none(a), "accept_finalize", pv_none(a), "error", pv_none(a), NULL));
    if (rc) { cp_scope_exit(&sc); return rc; }
    ac->s = s;
    rc = cp_accept_locked(ac);
    if (rc && rc != CP_REFUSED) {
        char *err = cp_strdup(a, cp->error), *colon = strstr(err, ": ");
        cp->error[0] = 0;
        Pv *now = cp_ac_read(ac, cp_pj(a, ac->cdir, "state.json"));
        const Pv *ns = now ? pv_get(now, "state") : NULL;
        int r2 = CP_OK;
        if (!(ns && ns->kind == PV_STR && !strcmp(ns->s, "accepted"))) {
            char *e = cp_ff_fmt(a, "accepted; strip update failed: %s", colon ? colon + 2 : err);
            if (strlen(e) > 500) e[500] = 0;
            r2 = cp_ac_state(ac, cp_kw(a, "state", pv_str(a, "staged"), "accept_finalize", pv_none(a), "error", pv_str(a, e), NULL));
            if (!r2) r2 = cp_ac_restore_preview(ac);
        }
        if (!r2) snprintf(cp->error, sizeof cp->error, "%s", err);   /* the accept's own failure is the one raised */
    }
    cp_scope_exit(&sc);
    return rc;
}

/* ------------------------------------------------------------------------------------------ discard, cancel */

static int cp_ac_in_strs(const Pv *tags, const char *const *names, size_t n)
{
    for (size_t k = 0; k < n; k++) if (cp_ac_in(tags, names[k])) return 1;
    return 0;
}

/* closeup_live_jobs(cid): the orchestrator's jobs, and the close-up's own known jobs not among them (those it tags) */
static int cp_ac_live_jobs(CpAc *ac, Pv **out)
{
    Cp *cp = ac->cp;
    Arena_T a = cp->arena;
    int st = 0;
    char *resp = NULL, *reason = NULL;
    if (cp_http_full(cp, "GET", "/api/jobs?limit=2000", NULL, 30, &st, &reason, &resp))
        return cp_fail(cp, "URLError: <urlopen error [WinError 10061] No connection could be made because the target machine actively refused it>");
    if (st < 200 || st >= 300) return cp_fail(cp, "HTTPError: HTTP Error %d: %s", st, reason);
    const char *err = NULL;
    Pv *jobs = cp_lb_json(cp, resp, &err);
    if (!jobs) return cp_fail(cp, "JSONDecodeError: %s", err ? err : "?");
    if (jobs->kind == PV_DICT) { const Pv *j = pv_get(jobs, "jobs"); jobs = j ? (Pv *)j : pv_list(a); }
    jobs = cp_ac_copy(a, jobs);
    Pv *s = cp_ac_read(ac, cp_pj(a, ac->cdir, "state.json"));
    if (!s) return CP_ERROR;
    long long known[64];
    size_t nk = 0;
    const Pv *sj = pv_get(s, "jobs");
    for (size_t i = 0; sj && sj->kind == PV_DICT && i < sj->n && nk < 64; i++)
        if (sj->items[i]->kind == PV_INT && sj->items[i]->i > 0) known[nk++] = sj->items[i]->i;
    static const char *const keys[5] = {"preview_maps_job", "preview_maps_wait_job", "basemap_job", "basemap_wait_job", "improve_job"};
    for (int k = 0; k < 5 && nk < 64; k++) {
        const Pv *v = pv_get(s, keys[k]);
        if (v && v->kind == PV_INT && v->i > 0) known[nk++] = v->i;
    }
    for (size_t i = 1; i < nk; i++)                              /* sorted, unique */
        for (size_t j = i; j > 0 && known[j - 1] > known[j]; j--) { long long t = known[j]; known[j] = known[j - 1]; known[j - 1] = t; }
    for (size_t i = 0; i < nk; i++) {
        if (i && known[i] == known[i - 1]) continue;
        int have = 0;
        for (size_t j = 0; j < jobs->n && !have; j++) {
            const Pv *id = pv_get(jobs->items[j], "id");
            have = id && id->kind == PV_INT && id->i == known[i];
        }
        if (have) continue;
        if (cp_http_full(cp, "GET", cp_ff_fmt(a, "/api/jobs/%lld", known[i]), NULL, 30, &st, &reason, &resp))
            return cp_fail(cp, "URLError: <urlopen error [WinError 10061] No connection could be made because the target machine actively refused it>");
        if (st == 404) continue;
        if (st < 200 || st >= 300) return cp_fail(cp, "HTTPError: HTTP Error %d: %s", st, reason);
        Pv *job = cp_lb_json(cp, resp, &err);
        if (!job) return cp_fail(cp, "JSONDecodeError: %s", err ? err : "?");
        const Pv *inner = pv_get(job, "job");
        if (inner) job = (Pv *)inner;
        const Pv *id = pv_get(job, "id");
        if (id && id->kind == PV_INT && id->i == known[i] && cp_ac_in(pv_get(job, "tags"), ac->cid)) pv_append(a, jobs, job);
    }
    *out = jobs;
    return CP_OK;
}

/* cancel_closeup_jobs(cid, jobs): the draft's workers and queue stopped; never a decision's own job; a running
 * publication left to release its locks */
static int cp_ac_cancel_jobs(CpAc *ac, const Pv *jobs, Pv **stopped_out)
{
    Cp *cp = ac->cp;
    Arena_T a = cp->arena;
    static const char *const decided[6] = {"accept", "discard", "cancel", "retry", "regenerate", "improve-stop"};
    static const char *const publishing[3] = {"stage", "preview", "preview_maps"};
    static const char *const live[3] = {"running", "queued", "held"};
    Pv *errors = pv_list(a), *deferred = pv_list(a), *stopped = pv_list(a);
    for (size_t i = 0; jobs && i < jobs->n; i++) {
        const Pv *j = jobs->items[i], *tags = pv_get(j, "tags"), *st = pv_get(j, "state"), *id = pv_get(j, "id");
        Pv *empty = pv_list(a);
        if (!tags || tags->kind != PV_LIST) tags = empty;
        int is_live = st && st->kind == PV_STR && (!strcmp(st->s, live[0]) || !strcmp(st->s, live[1]) || !strcmp(st->s, live[2]));
        if (!cp_ac_in(tags, ac->cid) || !is_live) continue;
        if (cp_ac_in_strs(tags, decided, 6)) continue;
        if (!strcmp(st->s, "running") && cp_ac_in_strs(tags, publishing, 3)) { pv_append(a, deferred, (Pv *)id); continue; }
        int code = 0;
        char *resp = NULL, *reason = NULL;
        long long jid = cp_ac_i(id);
        if (cp_http_full(cp, "POST", cp_ff_fmt(a, "/api/jobs/%lld/cancel", jid), "{}", 30, &code, &reason, &resp))
            pv_append(a, errors, pv_str(a, cp_ff_fmt(a, "%lld: <urlopen error [WinError 10061] No connection could be made because the target machine actively refused it>", jid)));
        else if (code < 200 || code >= 300)
            pv_append(a, errors, pv_str(a, cp_ff_fmt(a, "%lld: HTTP Error %d: %s", jid, code, reason)));
        else pv_append(a, stopped, (Pv *)id);
    }
    int rc = cp_ac_state(ac, cp_kw(a, "cancel_errors", errors, "cancelled_jobs", stopped, "finishing_publications", deferred, NULL));
    if (rc) return rc;
    if (errors->n) {
        CpBuf b = {0};
        for (size_t i = 0; i < errors->n; i++) { if (i) cb_puts(&b, "; "); cb_puts(&b, errors->items[i]->s); }
        cb_put(&b, "", 1);
        rc = cp_fail(cp, "RuntimeError: Some close-up workers could not be stopped: %s", b.p ? b.p : "");
        free(b.p);
        return rc;
    }
    if (stopped_out) *stopped_out = stopped;
    return CP_OK;
}

/* cmd_discard(cid) */
static int cp_cmd_discard(CpAc *ac)
{
    Cp *cp = ac->cp;
    Arena_T a = cp->arena;
    if (cp_is_file(cp_pj(a, ac->cdir, "accept.json"))) return cp_fail(cp, "SystemExit: %s: the decision is taken", ac->cid);
    Pv *st0 = cp_ac_read(ac, cp_pj(a, ac->cdir, "state.json"));
    if (!st0) return CP_ERROR;
    Pv *names = pv_list(a);                                      /* writers.preview_regions */
    static const char *const pk[2] = {"preview", "draft_preview"};
    for (int k = 0; k < 2; k++) {
        const Pv *v = pv_get(st0, pk[k]);
        if (cp_lb_truthy(v) && v->kind == PV_STR) pv_append(a, names, (Pv *)v);
    }
    const char **rv = ARENA_ALLOC(a, (names->n + 1) * sizeof *rv);
    for (size_t i = 0; i < names->n; i++) rv[i] = names->items[i]->s;
    const char *cl[1] = {ac->cid};
    CpAcWait w;
    memset(&w, 0, sizeof w);
    w.cp = cp;
    w.claim = cp_wait_claim("it waits for region writers");
    {
        Pv *keys = pv_list(a);
        CpBuf nb = {0};
        for (size_t i = 0; i < names->n + 1; i++) {
            char *s = i < names->n ? cp_ff_fmt(a, "region:%s", names->items[i]->s) : cp_ff_fmt(a, "closeup:%s", ac->cid);
            for (char *c = s; *c; c++) *c = (char)tolower((unsigned char)*c);
            if (!cp_ac_in(keys, s)) pv_append(a, keys, pv_str(a, s));
        }
        for (size_t i = 1; i < keys->n; i++)
            for (size_t j = i; j > 0 && strcmp(keys->items[j - 1]->s, keys->items[j]->s) > 0; j--) { Pv *t = keys->items[j]; keys->items[j] = keys->items[j - 1]; keys->items[j - 1] = t; }
        for (size_t i = 0; i < keys->n; i++) { if (i) cb_puts(&nb, ", "); cb_puts(&nb, keys->items[i]->s); }
        cb_put(&nb, "", 1);
        w.names = cp_strdup(a, nb.p ? nb.p : "");
        free(nb.p);
    }
    w.began = ves_clock_sec();
    CpScope sc;
    int rc = cp_scope_enter_cb(cp, ac->ws, rv, names->n, cl, 1, -1, cp_ac_now(ac), &sc, cp_ac_waiting, cp_ac_waited, &w);
    if (rc) return rc;
    CpLock lk;
    if ((rc = cp_lock(cp, cp_pj(a, ac->cdir, "decision.lock"), -1, 0, &lk))) { cp_scope_exit(&sc); return rc; }
    Pv *s = cp_ac_read(ac, cp_pj(a, ac->cdir, "state.json"));
    if (!s) { cp_unlock(&lk); cp_scope_exit(&sc); return CP_ERROR; }
    const Pv *state = pv_get(s, "state");
    const char *sv = state && state->kind == PV_STR ? state->s : "";
    if (cp_is_file(cp_pj(a, ac->cdir, "accept.json")) || !strcmp(sv, "accepting") || !strcmp(sv, "accepted")) {
        cp_unlock(&lk);
        cp_scope_exit(&sc);
        return cp_fail(cp, "SystemExit: %s: the decision is taken", ac->cid);
    }
    if (!strcmp(sv, "discarded")) { cp_unlock(&lk); cp_scope_exit(&sc); return CP_OK; }
    if (strcmp(sv, "discarding"))
        rc = cp_ac_state(ac, cp_kw(a, "state", pv_str(a, "discarding"), "discarding_utc", pv_str(a, cp_ac_now(ac)),
                                   "cancel_requested", pv_bool(a, 1), NULL));
    cp_unlock(&lk);
    Pv *jobs = NULL;
    if (!rc) rc = cp_ac_live_jobs(ac, &jobs);
    if (!rc) rc = cp_ac_cancel_jobs(ac, jobs, NULL);
    /* discard_locked(cid, s): the preview out of the config, the workspace's rows, the preview archived, its strokes kept */
    ac->s = s;
    if (!rc) {
        Pv *ej = cp_kw(a, "config", pv_str(a, ac->config), "ws", pv_str(a, ac->ws), "cid", pv_str(a, ac->cid), "out", pv_str(a, ac->outc),
                       "stamp", pv_str(a, cp_ac_strftime(a, "%Y%m%d_%H%M%S")), NULL);
        rc = cp_edit_config(cp, ej, "remove_preview");
    }
    if (!rc) {
        const char *argv[] = {ac->py, "-u", ac->annotate, "workspace", "--only", NULL};
        long long code = -1;
        char *logp = cp_pj(a, ac->outc, "annotator_build.log");
        if (cp_ac_run(argv, logp, logp, 1, &code)) rc = cp_fail(cp, "FileNotFoundError: [WinError 2] cannot start %s", ac->py);
        else if (code) {
            Pv *cmd = pv_list(a);
            for (size_t i = 0; argv[i]; i++) pv_append(a, cmd, pv_str(a, argv[i]));
            rc = cp_fail(cp, "CalledProcessError: Command '%s' returned non-zero exit status %lld.", cp_ac_repr(ac, cmd), code);
        }
    }
    if (!rc) {
        const Pv *pv = pv_get(s, "preview"), *sl = pv_get(s, "line");
        rc = cp_archive_preview(cp, ac->ws, ac->cid, pv && pv->kind == PV_STR ? pv->s : NULL, sl && sl->kind == PV_STR ? sl->s : NULL);
    }
    Pv *kept = NULL;
    if (!rc) rc = cp_ac_keep_preview_labels(ac, &kept);
    if (!rc) rc = cp_ac_state(ac, cp_kw(a, "state", pv_str(a, "discarded"), "discarded_utc", pv_str(a, cp_ac_now(ac)),
                                        "preview_label_files", kept, NULL));
    if (!rc) cp_pylog("%s: discarded", ac->cid);
    cp_scope_exit(&sc);
    return rc;
}

/* cmd_cancel(cid) */
static int cp_cmd_cancel(CpAc *ac)
{
    Cp *cp = ac->cp;
    Arena_T a = cp->arena;
    CpLock lk;
    int rc = cp_lock(cp, cp_pj(a, ac->cdir, "retry.lock"), -1, 0, &lk);
    if (rc) return rc;
    Pv *s = cp_ac_read(ac, cp_pj(a, ac->cdir, "state.json")), *jobs = NULL, *stopped = NULL;
    if (!s) { cp_unlock(&lk); return CP_ERROR; }
    const Pv *state = pv_get(s, "state");
    const char *sv = state && state->kind == PV_STR ? state->s : "";
    if (cp_is_file(cp_pj(a, ac->cdir, "accept.json")) || !strcmp(sv, "accepting") || !strcmp(sv, "accepted") || !strcmp(sv, "discarding")) {
        cp_unlock(&lk);
        return cp_fail(cp, "ValueError: This close-up already has a committed decision.");
    }
    if ((rc = cp_ac_live_jobs(ac, &jobs))) { cp_unlock(&lk); return rc; }
    static const char *const decided[2] = {"accept", "discard"};
    for (size_t i = 0; i < jobs->n; i++) {
        const Pv *j = jobs->items[i], *tags = pv_get(j, "tags"), *st = pv_get(j, "state");
        int is_live = st && st->kind == PV_STR && (!strcmp(st->s, "queued") || !strcmp(st->s, "held") || !strcmp(st->s, "running"));
        if (tags && cp_ac_in(tags, ac->cid) && cp_ac_in_strs(tags, decided, 2) && is_live) {
            cp_unlock(&lk);
            return cp_fail(cp, "ValueError: This close-up already has a committed decision queued.");
        }
    }
    const char *status = !strcmp(sv, "discarded") ? "discarded" : "cancelled";
    Pv *up = cp_kw(a, "state", pv_str(a, status), "cancel_requested", pv_bool(a, 1), "cancelled_utc", pv_str(a, cp_ac_now(ac)), NULL);
    const Pv *imp = pv_get(s, "improve");
    if (cp_lb_truthy(imp) && imp->kind == PV_DICT) {
        Pv *i2 = cp_ac_copy(a, imp);
        pv_set(a, i2, "stop", pv_bool(a, 1));
        pv_set(a, i2, "running", pv_bool(a, 0));
        pv_set(a, up, "improve", i2);
    }
    rc = cp_ac_state(ac, up);
    if (!rc) rc = cp_ac_cancel_jobs(ac, jobs, &stopped);
    if (!rc) cp_pylog("%s: %s; stopped jobs %s; completed results retained", ac->cid, status, cp_ac_repr(ac, stopped));
    cp_unlock(&lk);
    return rc;
}

static int cp_cmd_chain(CpAc *ac);                    /* closeup_place_chain.inc: submit_chain */
static int cp_cmd_retry(CpAc *ac);                    /* closeup_place_chain.inc: cmd_retry */

int CloseupPlace_accept(const char *job_path)
{
    Cp cp;
    memset(&cp, 0, sizeof cp);
    cp.arena = Arena_new();
    cp.log = pv_list(cp.arena);
    Arena_T a = cp.arena;
    double t0 = ves_clock_sec();
    CpAc ac;
    memset(&ac, 0, sizeof ac);
    ac.cp = &cp;
    int rc = CP_OK;
    const char *result_path = NULL;
    Pv *job = cp_read_json(&cp, job_path);
    if (!job) rc = CP_ERROR;
    else {
        ac.job = job;
        const Pv *schema = pv_get(job, "schema"), *s = pv_get(job, "s");
        result_path = cp_bf_str(job, "result");
        ac.cid = cp_bf_str(job, "cid");
        ac.ws = cp_bf_str(job, "ws");
        ac.root = cp_bf_str(job, "root");
        ac.out = cp_bf_str(job, "out");
        ac.config = cp_bf_str(job, "config");
        ac.py = cp_bf_str(job, "py");
        ac.annotate = cp_bf_str(job, "annotate");
        ac.tool = cp_bf_str(job, "window_tool");
        ac.tool_error = cp_bf_str(job, "window_tool_error");
        const char *op = cp_bf_str(job, "op");
        int whole = !op || !strcmp(op, "accept") || !strcmp(op, "discard") || !strcmp(op, "cancel") || !strcmp(op, "chain") ||
                    !strcmp(op, "retry");
        if (!schema || schema->kind != PV_STR || strcmp(schema->s, "closeup-accept-job-v1"))
            rc = cp_fail(&cp, "%s is not a closeup-accept-job-v1", job_path);
        else if (!ac.cid || !ac.ws || !ac.root || !ac.out || !ac.config || !ac.py || !ac.annotate || (!whole && (!s || s->kind != PV_DICT)))
            rc = cp_fail(&cp, "%s: the accept job needs cid, ws, root, out, config, py, annotate (and s for accept_locked)", job_path);
        else if (op && strcmp(op, "accept") && strcmp(op, "accept_locked") && strcmp(op, "discard") && strcmp(op, "cancel") &&
                 strcmp(op, "chain") && strcmp(op, "retry"))
            rc = cp_fail(&cp, "%s: unknown command op %s", job_path, op);
        else {
            ac.ws = cp_pnorm(a, ac.ws);
            ac.cdir = cp_pj(a, cp_pj(a, ac.ws, "closeups"), ac.cid);
            ac.outc = cp_pj(a, ac.out, ac.cid);
            if (op && !strcmp(op, "discard")) rc = cp_cmd_discard(&ac);
            else if (op && !strcmp(op, "cancel")) rc = cp_cmd_cancel(&ac);
            else if (op && !strcmp(op, "chain")) rc = cp_cmd_chain(&ac);
            else if (op && !strcmp(op, "retry")) rc = cp_cmd_retry(&ac);
            else if (whole) rc = cp_cmd_accept(&ac);
            else {
                ac.s = cp_ac_copy(a, s);
                rc = cp_accept_locked(&ac);
            }
        }
    }
    CpBuf out = {0};
    const char *status = rc == CP_REFUSED ? "unsupported" : rc ? "error" : "accepted";
    cb_printf(&out, "{\"schema\": \"closeup-accept-v1\", \"status\": \"%s\", ", status);
    if (rc == CP_REFUSED) { cb_puts(&out, "\"why\": "); pv_quote(&out, ac.why ? ac.why : "unsupported", 1); cb_puts(&out, ", "); }
    else if (rc) { cb_puts(&out, "\"error\": "); pv_quote(&out, cp.error[0] ? cp.error : "RuntimeError: unknown failure", 1); cb_puts(&out, ", "); }
    else if (ac.jobs) { cb_puts(&out, "\"jobs\": "); pv_emit(&out, ac.jobs, 1); cb_puts(&out, ", "); }
    cb_printf(&out, "\"seconds\": %.3f}\n", ves_clock_sec() - t0);
    int bad = out.bad || !out.p;
    if (!bad && result_path) {
        FILE *fp = fopen(result_path, "wb");
        bad = !fp || fputs(out.p, fp) < 0;
        if (fp && fclose(fp)) bad = 1;
    }
    if (rc && rc != CP_REFUSED) fprintf(stderr, "closeup accept: %s\n", cp.error[0] ? cp.error : "unknown failure");
    free(out.p);
    Arena_dispose(&cp.arena);
    return (rc && rc != CP_REFUSED) || bad ? 1 : 0;
}
