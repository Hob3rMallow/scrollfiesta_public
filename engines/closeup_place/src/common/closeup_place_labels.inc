/* The accept's label work (closeup_place.c; 2026-10-31): closeup_splice.erase_labels, pad_labels and
 * merge_preview_labels in C (the user: "get closeup_splice.py out of python").  A line's labels are its stroke log
 * (<line>_edits.jsonl: exact pixel runs, x1 inclusive, crop frame) and the masks replayed from it (<line>_ink.png,
 * _notink.png, _unsure.png; label_port.replay, masks_png), plus the bad-pixel log and mask (<line>_bad_edits.jsonl,
 * _bad.png; readerv2_annotate.replay_bad).  Python keeps the checks before any write (the preview's unsaved recovery
 * files, its origin, the destination move) and hands over one operation:
 *   erase  the accept's erase record (the replaced papyrus) appended after a copy of the files before, the masks
 *          replayed: {"erased_px"}
 *   pad    the masks padded on the bottom / right for a grown line: {}
 *   merge  the preview's strokes shifted onto the line, those not already in its log appended, the masks replayed;
 *          its bad strokes alike: {"carried", "skipped"}
 * Exact-run records only: a log holding brush strokes (radius > 0, the old explorer's) or strokes drawn in a turned
 * frame, text that Python would split or decode otherwise, or a mask that is not an 8-bit gray PNG is "unsupported"
 * before anything is written (Python does that operation).  The files are written in Python's order, so an error
 * (its text and type) leaves the same files.
 *   {"schema": "closeup-labels-v1", "status": "done" | "unsupported" | "error", ...}
 * sheet_strip --closeup-labels <job.json> */

static const char *const CP_LB_CLASSES[3] = {"ink", "notink", "unsure"};   /* label_port.CLASSES: 1, 2, 3 */

/* read_text(encoding='utf-8'): the text with universal newlines (\r\n and \r as \n), or *why when Python would read
 * it otherwise here (a byte-order mark, a separator str.splitlines also splits at) or fail (invalid UTF-8) */
typedef struct CpLbText {
    char *s;                             /* NUL-terminated, '\n' line ends */
    size_t n;
    int exists;
} CpLbText;

enum { CP_LB_OK = 0, CP_LB_UNSUPPORTED = 3 };

static int cp_lb_utf8_ok(const unsigned char *s, size_t n, size_t *bad_at)
{
    for (size_t i = 0; i < n;) {
        unsigned c = s[i];
        size_t k = c < 0x80 ? 0 : (c & 0xE0) == 0xC0 ? 1 : (c & 0xF0) == 0xE0 ? 2 : (c & 0xF8) == 0xF0 ? 3 : 9;
        if (k == 9 || i + k >= n) { *bad_at = i; return 0; }
        unsigned long cp = k == 0 ? c : k == 1 ? (c & 0x1F) : k == 2 ? (c & 0x0F) : (c & 0x07);
        for (size_t j = 1; j <= k; j++) {
            if (i + j >= n || (s[i + j] & 0xC0) != 0x80) { *bad_at = i; return 0; }
            cp = (cp << 6) | (s[i + j] & 0x3F);
        }
        if ((k == 1 && cp < 0x80) || (k == 2 && cp < 0x800) || (k == 3 && (cp < 0x10000 || cp > 0x10FFFF)) ||
            (cp >= 0xD800 && cp <= 0xDFFF)) { *bad_at = i; return 0; }
        i += k + 1;
    }
    return 1;
}

static int cp_lb_read(Cp *cp, const char *path, CpLbText *t, const char **why)
{
    memset(t, 0, sizeof *t);
    *why = NULL;
    FILE *fp = fopen(path, "rb");
    if (!fp) { t->s = cp_strdup(cp->arena, ""); return CP_OK; }
    t->exists = 1;
    CpBuf b = {0};
    char chunk[65536];
    size_t n;
    while ((n = fread(chunk, 1, sizeof chunk, fp)) > 0) cb_put(&b, chunk, n);
    fclose(fp);
    if (b.bad) { free(b.p); return cp_fail(cp, "MemoryError: reading %s", path); }
    const unsigned char *s = (const unsigned char *)(b.p ? b.p : "");
    size_t len = b.n, bad = 0;
    if (!cp_lb_utf8_ok(s, len, &bad)) {
        free(b.p);
        return cp_fail(cp, "UnicodeDecodeError: 'utf-8' codec can't decode byte 0x%02x in position %zu: invalid "
                           "start byte", s[bad], bad);
    }
    if (len >= 3 && s[0] == 0xEF && s[1] == 0xBB && s[2] == 0xBF) *why = "a byte-order mark";
    char *o = ARENA_ALLOC(cp->arena, len + 1);
    size_t m = 0;
    for (size_t i = 0; i < len && !*why; i++) {
        unsigned char c = s[i];
        if (c == '\r') { o[m++] = '\n'; if (i + 1 < len && s[i + 1] == '\n') i++; continue; }
        if (c == 0x0B || c == 0x0C || (c >= 0x1C && c <= 0x1E)) *why = "a line separator str.splitlines splits at";
        if (c == 0xC2 && i + 1 < len && s[i + 1] == 0x85) *why = "a line separator str.splitlines splits at";
        if (c == 0xE2 && i + 2 < len && s[i + 1] == 0x80 && (s[i + 2] == 0xA8 || s[i + 2] == 0xA9))
            *why = "a line separator str.splitlines splits at";
        o[m++] = (char)c;
    }
    o[m] = 0;
    free(b.p);
    t->s = o;
    t->n = m;
    return CP_OK;
}

/* a log read ahead of its use: its text, or the error Python raises where it reads it */
typedef struct CpLbFile {
    CpLbText t;
    int rc;
    char *err;
    const char *why;
} CpLbFile;

static void cp_lb_load(Cp *cp, const char *path, CpLbFile *f)
{
    memset(f, 0, sizeof *f);
    f->rc = cp_lb_read(cp, path, &f->t, &f->why);
    f->err = f->rc ? cp_strdup(cp->arena, cp->error) : NULL;
    cp->error[0] = 0;
}

/* text.splitlines() of a universal-newline text: the lines in place (the text is cut) */
static size_t cp_lb_split(Arena_T a, char *s, size_t n, char ***out)
{
    size_t cnt = 0;
    for (size_t i = 0; i < n; i++) cnt += s[i] == '\n';
    char **v = ARENA_ALLOC(a, (cnt + 2) * sizeof *v);
    size_t k = 0;
    char *p = s;
    while (*p) {
        char *e = strchr(p, '\n');
        v[k++] = p;
        if (!e) break;
        *e = 0;
        p = e + 1;
    }
    *out = v;
    return k;
}

static int cp_lb_blank(const char *s)                 /* not x.strip() */
{
    for (; *s; s++) if (!(*s == ' ' || *s == '\t' || *s == '\n' || *s == '\r' || *s == '\v' || *s == '\f')) return 0;
    return 1;
}

/* json.loads(line): NULL and *err (JSONDecodeError's text) when it does not parse */
static Pv *cp_lb_json(Cp *cp, const char *line, const char **err)
{
    CpJp p = {line, NULL, cp->arena};
    jp_ws(&p);
    Pv *v = *p.s ? jp_value(&p, 0) : NULL;
    if (v && !p.err) { jp_ws(&p); if (*p.s) p.err = "Extra data"; }
    *err = !v ? (p.err ? p.err : "Expecting value") : p.err;
    return *err ? NULL : v;
}

/* json.dumps(v): ", " / ": ", non-ASCII escaped */
static char *cp_lb_dumps(Arena_T a, const Pv *v)
{
    CpBuf b = {0}, o = {0};
    pv_emit(&b, v, 1);
    const unsigned char *s = (const unsigned char *)(b.p ? b.p : "");
    while (*s) {
        if (*s < 0x80) { cb_put(&o, (const char *)s++, 1); continue; }
        unsigned long c = 0;
        int n = *s >= 0xF0 ? 3 : *s >= 0xE0 ? 2 : 1;
        c = *s++ & (n == 3 ? 0x07u : n == 2 ? 0x0Fu : 0x1Fu);
        for (int k = 0; k < n && *s; k++) c = (c << 6) | (*s++ & 0x3Fu);
        if (c >= 0x10000) { c -= 0x10000; cb_printf(&o, "\\u%04lx\\u%04lx", 0xD800 + (c >> 10), 0xDC00 + (c & 0x3FF)); }
        else cb_printf(&o, "\\u%04lx", c);
    }
    char *t = cp_strdup(a, o.p && !o.bad ? o.p : "");
    free(b.p);
    free(o.p);
    return t;
}

/* json.dumps(v, sort_keys=True, separators=(',', ':')): merge_preview_labels' identity of a stroke record */
static void cp_lb_canon(CpBuf *b, const Pv *v)
{
    if (v && v->kind == PV_DICT) {
        size_t *ord = malloc((v->n ? v->n : 1) * sizeof *ord);
        if (!ord) { b->bad = 1; return; }
        for (size_t i = 0; i < v->n; i++) ord[i] = i;
        for (size_t i = 1; i < v->n; i++)
            for (size_t j = i; j > 0 && strcmp(v->keys[ord[j - 1]], v->keys[ord[j]]) > 0; j--) { size_t t = ord[j]; ord[j] = ord[j - 1]; ord[j - 1] = t; }
        cb_put(b, "{", 1);
        for (size_t i = 0; i < v->n; i++) {
            if (i) cb_put(b, ",", 1);
            pv_quote(b, v->keys[ord[i]], 1);
            cb_put(b, ":", 1);
            cp_lb_canon(b, v->items[ord[i]]);
        }
        cb_put(b, "}", 1);
        free(ord);
        return;
    }
    if (v && v->kind == PV_LIST) {
        cb_put(b, "[", 1);
        for (size_t i = 0; i < v->n; i++) { if (i) cb_put(b, ",", 1); cp_lb_canon(b, v->items[i]); }
        cb_put(b, "]", 1);
        return;
    }
    pv_emit(b, v, 1);
}

static char *cp_lb_key(Arena_T a, const Pv *v)
{
    CpBuf b = {0};
    cp_lb_canon(&b, v);
    char *t = cp_strdup(a, b.p && !b.bad ? b.p : "");
    free(b.p);
    return t;
}

static int cp_lb_truthy(const Pv *v)
{
    if (!v) return 0;
    switch (v->kind) {
    case PV_NONE: return 0;
    case PV_BOOL: case PV_INT: return v->i != 0;
    case PV_FLOAT: return v->f != 0;
    case PV_STR: return v->s[0] != 0;
    default: return v->n != 0;
    }
}

/* int(x) of a number (truncated toward zero), -1 for anything else */
static int cp_lb_int(const Pv *v, long long *out)
{
    if (!v) return -1;
    if (v->kind == PV_INT || v->kind == PV_BOOL) { *out = v->i; return 0; }
    if (v->kind == PV_FLOAT && isfinite(v->f) && fabs(v->f) < 9.0e18) { *out = (long long)v->f; return 0; }
    return -1;
}

/* the record's pts as np.asarray(pts, np.int64).reshape(-1, 2): [x0, y0, x1, y1, ...]; -1 unsupported (a shape numpy
 * builds differently or refuses with its own text) */
static int cp_lb_points(Arena_T a, const Pv *pts, long long **xy, size_t *n)
{
    *n = 0;
    *xy = NULL;
    if (!pts || pts->kind != PV_LIST) return -1;
    size_t cnt = 0;
    int nested = pts->n && pts->items[0] && pts->items[0]->kind == PV_LIST;
    for (size_t i = 0; i < pts->n; i++) {
        const Pv *q = pts->items[i];
        if (nested != (q && q->kind == PV_LIST)) return -1;
        if (nested && q->n != 2) return -1;
        cnt += nested ? 2 : 1;
    }
    if (cnt % 2) return -1;
    long long *o = ARENA_ALLOC(a, (cnt ? cnt : 1) * sizeof *o);
    size_t k = 0;
    for (size_t i = 0; i < pts->n; i++) {
        const Pv *q = pts->items[i];
        for (size_t j = 0; j < (nested ? 2u : 1u); j++)
            if (cp_lb_int(nested ? q->items[j] : q, &o[k++])) return -1;
    }
    *xy = o;
    *n = cnt / 2;
    return 0;
}

/* a record the native replay takes: exact runs (radius <= 0), no turns */
static int cp_lb_exact(const Pv *e)
{
    const Pv *r = pv_get(e, "radius");
    if (r && r->kind != PV_INT && r->kind != PV_FLOAT && r->kind != PV_BOOL) return 0;
    if (r && pv_num(r) > 0) return 0;
    return !cp_lb_truthy(pv_get(e, "turns"));
}

/* runs_mask / run_slices: paint the record's runs with code (0 erases); Python's errors for a malformed list */
static int cp_lb_paint(Cp *cp, const Pv *e, uint8_t *img, long long H, long long W, uint8_t code)
{
    const Pv *pts = pv_get(e, "pts");
    if (!pts) return cp_fail(cp, "KeyError: 'pts'");
    long long *xy = NULL;
    size_t np_ = 0;
    if (cp_lb_points(cp->arena, pts, &xy, &np_)) return cp_fail(cp, "ValueError: a stroke's points are not [x, y] pairs");
    if (np_ % 2) return cp_fail(cp, "ValueError: pixel runs need point pairs, got %zu points", np_);
    for (size_t r = 0; r < np_ / 2; r++) {
        long long x0 = xy[4 * r], y0 = xy[4 * r + 1], x1 = xy[4 * r + 2], y1 = xy[4 * r + 3];
        if (y0 != y1 || x1 < x0) return cp_fail(cp, "ValueError: a pixel run must stay on one row and run left to right");
    }
    for (size_t r = 0; r < np_ / 2; r++) {
        long long x0 = xy[4 * r], y = xy[4 * r + 1], x1 = xy[4 * r + 2];
        if (y < 0 || y >= H) continue;
        long long a0 = x0 < 0 ? 0 : x0, a1 = x1 + 1 < W ? x1 + 1 : W;
        if (a1 > a0) memset(img + (size_t)y * (size_t)W + (size_t)a0, code, (size_t)(a1 - a0));
    }
    return CP_OK;
}

/* F.painted_depth(e.get('view', {})) as the fast path evaluates it for a painted record: Python's error when it
 * would raise (view null; a depth k that int() refuses) */
static int cp_lb_depth_ok(Cp *cp, const Pv *e)
{
    const Pv *view = pv_get(e, "view");
    if (!view) return CP_OK;
    if (view->kind == PV_NONE) return cp_fail(cp, "AttributeError: 'NoneType' object has no attribute 'get'");
    if (view->kind != PV_DICT) return cp_fail(cp, "AttributeError: a stroke's view has no attribute 'get'");
    const Pv *f = pv_get(view, "f"), *k = pv_get(view, "k");
    if (f && f->kind == PV_STR && !strcmp(f->s, "sheet")) return CP_OK;
    if (!f) return CP_OK;                                       /* view.get('f', 'sheet') == 'sheet' */
    long long d = 0;
    if (!k || !cp_lb_int(k, &d)) return CP_OK;
    if (k->kind == PV_STR) {
        char *end = NULL;
        strtoll(k->s, &end, 10);
        if (end && end != k->s && !*end) return CP_OK;
        return cp_fail(cp, "ValueError: invalid literal for int() with base 10: '%s'", k->s);
    }
    return cp_fail(cp, "TypeError: int() argument must be a string, a bytes-like object or a real number");
}

/* label_port.replay's classes (0 none, 1 ink, 2 not ink, 3 unsure) of a log: every line "if s" decoded first, then
 * painted in order; the records must be exact (checked by the caller before it wrote anything) */
static int cp_lb_replay(Cp *cp, const char *log_path, long long H, long long W, uint8_t **out)
{
    CpLbText t;
    const char *why = NULL;
    if (cp_lb_read(cp, log_path, &t, &why)) return CP_ERROR;
    if (why) return cp_fail(cp, "the log changed: %s", why);
    char **lines = NULL;
    size_t nl = cp_lb_split(cp->arena, t.s, t.n, &lines), ne = 0;
    Pv **recs = ARENA_ALLOC(cp->arena, (nl ? nl : 1) * sizeof *recs);
    for (size_t i = 0; i < nl; i++) {
        if (!lines[i][0]) continue;
        const char *err = NULL;
        Pv *e = cp_lb_json(cp, lines[i], &err);
        if (!e) return cp_fail(cp, "JSONDecodeError: %s", err);
        recs[ne++] = e;
    }
    uint8_t *cls = calloc((size_t)(H > 0 ? H : 1) * (size_t)(W > 0 ? W : 1), 1);
    if (!cls) return cp_fail(cp, "MemoryError: a %lld x %lld label raster", H, W);
    for (size_t i = 0; i < ne; i++) {
        const Pv *e = recs[i];
        if (e->kind != PV_DICT) { free(cls); return cp_fail(cp, "TypeError: a stroke record is not an object"); }
        if (!pv_get(e, "radius")) { free(cls); return cp_fail(cp, "KeyError: 'radius'"); }
        if (!cp_lb_exact(e)) { free(cls); return cp_fail(cp, "the log changed: a brush or turned stroke"); }
        uint8_t code = 0;
        if (!cp_lb_truthy(pv_get(e, "erase"))) {
            const Pv *c = pv_get(e, "cls");
            if (!c) { free(cls); return cp_fail(cp, "KeyError: 'cls'"); }
            for (int k = 0; k < 3; k++) if (c->kind == PV_STR && !strcmp(c->s, CP_LB_CLASSES[k])) code = (uint8_t)(k + 1);
            if (!code) {
                free(cls);
                if (c->kind == PV_STR) return cp_fail(cp, "KeyError: '%s'", c->s);
                return cp_fail(cp, "KeyError: a class that is not a name");
            }
            if (cp_lb_depth_ok(cp, e)) { free(cls); return CP_ERROR; }
        }
        if (cp_lb_paint(cp, e, cls, H, W, code)) { free(cls); return CP_ERROR; }
    }
    *out = cls;
    return CP_OK;
}

static void cp_uuid_hex(char out[33]);                  /* closeup_place_records.inc */

/* Readers may open a served line while acceptance replays its labels. Publish only a complete PNG; a failed
 * encode or a reader denying delete sharing must leave the previous mask intact. */
static int cp_lb_write_png(Cp *cp, const char *path, const uint8_t *mask, size_t w, size_t h, int mask01)
{
    char id[33], tmp[2600];
    cp_uuid_hex(id);
    int n = snprintf(tmp, sizeof tmp, "%s.%s.tmp", path, id);
    if (n < 0 || (size_t)n >= sizeof tmp) return cp_fail(cp, "OSError: mask path is too long: %s", path);
    if (AnnPack_write_png(tmp, mask, w, h, mask01, NULL) || cp_replace(tmp, path)) {
        remove(tmp);
        return cp_fail(cp, "OSError: cannot publish %s; previous mask retained", path);
    }
    return CP_OK;
}

/* masks_png(lab, line, cls): <line>_ink / _notink / _unsure.png, 255 where the class is */
static int cp_lb_masks(Cp *cp, const char *lab, const char *line, const uint8_t *cls, long long H, long long W)
{
    uint8_t *m = malloc((size_t)(H > 0 ? H : 1) * (size_t)(W > 0 ? W : 1));
    if (!m) return cp_fail(cp, "MemoryError: a %lld x %lld mask", H, W);
    char p[2400];
    for (int k = 0; k < 3; k++) {
        for (size_t i = 0; i < (size_t)H * (size_t)W; i++) m[i] = cls[i] == (uint8_t)(k + 1);
        snprintf(p, sizeof p, "%s/%s_%s.png", lab, line, CP_LB_CLASSES[k]);
        if (cp_lb_write_png(cp, p, m, (size_t)W, (size_t)H, 1)) { free(m); return CP_ERROR; }
    }
    free(m);
    return CP_OK;
}

/* text-mode output: '\n' as the platform's line end (Python's write_text / open(..., 'a') on Windows: CRLF) */
static int cp_lb_put_text(FILE *fp, const char *s)
{
    for (; *s; s++) {
#ifdef _WIN32
        if (*s == '\n' && fputc('\r', fp) == EOF) return -1;
#endif
        if (fputc(*s, fp) == EOF) return -1;
    }
    return 0;
}

/* the bottom-right padded mask of pad_labels: 8-bit gray PNGs only ("unsupported" for any other) */
static int cp_lb_png_kind(const char *path)
{
    unsigned char h[33];
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    size_t n = fread(h, 1, sizeof h, fp);
    fclose(fp);
    if (n < 33 || memcmp(h, "\x89PNG\r\n\x1a\n", 8) || memcmp(h + 12, "IHDR", 4)) return -1;
    return h[24] == 8 && h[25] == 0 && h[28] == 0 ? 8 : 0;    /* bit depth 8, gray, not interlaced */
}

static int cp_lb_read_png(Cp *cp, const char *path, uint8_t **img, long long *H, long long *W)
{
    PngRows pr = NULL;
    int w = 0, h = 0;
    if (PngRows_open(cp->arena, path, &pr, &w, &h)) return cp_fail(cp, "OSError: cannot read %s", path);
    uint8_t *a = malloc((size_t)(h > 0 ? h : 1) * (size_t)(w > 0 ? w : 1));
    for (int r = 0; a && r < h; r++)
        if (PngRows_next(pr, a + (size_t)r * (size_t)w)) { PngRows_close(pr); free(a); return cp_fail(cp, "OSError: %s is truncated", path); }
    PngRows_close(pr);
    if (!a) return cp_fail(cp, "MemoryError: reading %s", path);
    *img = a;
    *H = h;
    *W = w;
    return CP_OK;
}

static int cp_lb_unsupported(Cp *cp, Pv **res, const char *fmt, ...) CP_PRINTF(3, 4);
static int cp_lb_unsupported(Cp *cp, Pv **res, const char *fmt, ...)
{
    char why[1400];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(why, sizeof why, fmt, ap);
    va_end(ap);
    *res = pv_dict(cp->arena);
    pv_set(cp->arena, *res, "status", pv_str(cp->arena, "unsupported"));
    pv_set(cp->arena, *res, "why", pv_str(cp->arena, why));
    return CP_OK;
}

/* the exact-run check of a whole log before anything is written: 1 every record parses and is exact (or a line that
 * does not parse, which the replay then refuses as Python does), 0 a brush or turned record */
static int cp_lb_log_exact(Cp *cp, const CpLbText *t)
{
    char *copy = cp_strdup(cp->arena, t->s);
    char **lines = NULL;
    size_t nl = cp_lb_split(cp->arena, copy, strlen(copy), &lines);
    for (size_t i = 0; i < nl; i++) {
        const char *err = NULL;
        Pv *e = lines[i][0] ? cp_lb_json(cp, lines[i], &err) : NULL;
        if (e && e->kind == PV_DICT && !cp_lb_exact(e)) return 0;
    }
    return 1;
}

/* ------------------------------------------------------------------------------------------ erase */

#ifdef _WIN32
#include <wchar.h>

/* A snapshot's .building directory can push an otherwise ordinary FT evidence filename past MAX_PATH.
 * Extended absolute UTF-16 paths work independently of the caller's longPathAware manifest/registry setting. */
static wchar_t *cp_lb_winpath(const char *path)
{
    int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, NULL, 0);
    if (!n) return NULL;
    wchar_t *wide = malloc((size_t)n * sizeof *wide);
    if (!wide) { SetLastError(ERROR_NOT_ENOUGH_MEMORY); return NULL; }
    if (!MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, wide, n)) {
        DWORD error = GetLastError();
        free(wide);
        SetLastError(error);
        return NULL;
    }
    for (wchar_t *p = wide; *p; p++) if (*p == L'/') *p = L'\\';
    if (!wcsncmp(wide, L"\\\\?\\", 4)) return wide;
    DWORD size = GetFullPathNameW(wide, 0, NULL, NULL);
    wchar_t *full = size ? malloc(((size_t)size + 8) * sizeof *full) : NULL;
    DWORD error = size ? ERROR_NOT_ENOUGH_MEMORY : GetLastError();
    if (!full) { free(wide); SetLastError(error); return NULL; }
    DWORD used = GetFullPathNameW(wide, size, full + 8, NULL);
    error = GetLastError();
    free(wide);
    if (!used || used >= size) { free(full); SetLastError(error); return NULL; }
    if (full[8] == L'\\' && full[9] == L'\\') {
        memmove(full + 8, full + 10, ((size_t)used - 1) * sizeof *full);
        memcpy(full, L"\\\\?\\UNC\\", 8 * sizeof *full);
    } else {
        memmove(full + 4, full + 8, ((size_t)used + 1) * sizeof *full);
        memcpy(full, L"\\\\?\\", 4 * sizeof *full);
    }
    return full;
}
#endif

static unsigned long cp_lb_oserror(void)
{
#ifdef _WIN32
    return GetLastError();
#else
    return (unsigned long)errno;
#endif
}

static int cp_lb_copy2(const char *src, const char *dst)
{
#ifdef _WIN32
    wchar_t *s = cp_lb_winpath(src), *d = s ? cp_lb_winpath(dst) : NULL;
    int ok = s && d && CopyFileW(s, d, FALSE);             /* the data and its times, as shutil.copy2 */
    if (ok) {                                              /* 2026-11-06 power cut: the copy on the disk */
        HANDLE h = CreateFileW(d, GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL,
                               OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
        DWORD attr = GetFileAttributesW(d);
        ok = (h != INVALID_HANDLE_VALUE && FlushFileBuffers(h))
             || (attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_READONLY));   /* a read-only copy */
        if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
    }
    DWORD error = GetLastError();
    free(s);
    free(d);
    SetLastError(error);
    return ok ? 0 : -1;
#else
    return cp_copy_file(src, dst);
#endif
}

static int cp_lb_erase(Cp *cp, const Pv *job, Pv **res)
{
    Arena_T a = cp->arena;
    const char *lab = cp_bf_str(job, "lab"), *line = cp_bf_str(job, "line"), *cid = cp_bf_str(job, "cid");
    const char *now = cp_bf_str(job, "now"), *region = cp_bf_str(job, "region");
    long long *rects = NULL;
    size_t nr = 0;
    if (!lab || !line || !cid || !now || !region || cp_rects_pv(a, pv_get(job, "rects"), &rects, &nr))
        return cp_fail(cp, "the erase job needs lab, line, cid, now, region and rects");
    char *log_p = cp_ff_fmt(a, "%s/%s_edits.jsonl", lab, line);
    *res = pv_dict(a);
    pv_set(a, *res, "status", pv_str(a, "done"));
    if (!cp_is_file(log_p) || !nr) { pv_set(a, *res, "erased_px", pv_int(a, 0)); return CP_OK; }
    Pv *reg = cp_read_json(cp, region);
    long long H = 0, W = 0;
    if (!reg || cp_ff_int(pv_get(reg, "height"), &H) || cp_ff_int(pv_get(reg, "width"), &W)) return reg ? cp_fail(cp, "KeyError: 'height'") : CP_ERROR;
    CpLbText t;
    const char *why = NULL;
    if (cp_lb_read(cp, log_p, &t, &why)) return CP_ERROR;
    if (why) return cp_lb_unsupported(cp, res, "%s holds %s", log_p, why);
    if (!cp_lb_log_exact(cp, &t)) return cp_lb_unsupported(cp, res, "%s holds brush or turned strokes", log_p);
    if (cp_lb_truthy(pv_get(job, "check_only"))) return CP_OK;   /* the native accept's preflight: nothing written */
    uint8_t *before = NULL, *after = NULL;
    if (cp_lb_replay(cp, log_p, H, W, &before)) return CP_ERROR;
    /* lab/closeups/<cid>/before: the log and the masks as they were (old files kept) */
    char *back = cp_ff_fmt(a, "%s/closeups/%s/before", lab, cid);
    if (cp_mkdir_p(back)) { free(before); return cp_fail(cp, "OSError: cannot make %s", back); }
    const char *files[4] = {"_edits.jsonl", "_ink.png", "_notink.png", "_unsure.png"};
    for (int k = 0; k < 4; k++) {
        char *src = cp_ff_fmt(a, "%s/%s%s", lab, line, files[k]);
        if (cp_is_file(src) && cp_lb_copy2(src, cp_ff_fmt(a, "%s/%s%s", back, line, files[k]))) {
            free(before);
            return cp_fail(cp, "OSError: cannot copy %s", src);
        }
    }
    /* erase_record: one exact-run erase over the rects, radius 0 */
    Pv *rec = pv_dict(a), *pts = pv_list(a), *view = pv_dict(a);
    for (size_t k = 0; k < nr; k++)
        for (long long yy = rects[4 * k + 1]; yy < rects[4 * k + 3]; yy++) {
            long long p0[2] = {rects[4 * k], yy}, p1[2] = {rects[4 * k + 2] - 1, yy};
            pv_append(a, pts, pv_ints(a, p0, 2));
            pv_append(a, pts, pv_ints(a, p1, 2));
        }
    pv_set(a, view, "region", pv_str(a, line));
    pv_set(a, view, "tool", pv_str(a, "scripts/first_letters/closeup_splice.py"));
    pv_set(a, view, "closeup", pv_str(a, cid));
    pv_set(a, rec, "t", pv_str(a, now));
    pv_set(a, rec, "cls", pv_str(a, "ink"));
    pv_set(a, rec, "erase", pv_bool(a, 1));
    pv_set(a, rec, "radius", pv_int(a, 0));
    pv_set(a, rec, "pts", pts);
    pv_set(a, rec, "view", view);
    FILE *fp = fopen(log_p, "ab");
    if (!fp || cp_lb_put_text(fp, cp_lb_dumps(a, rec)) || cp_lb_put_text(fp, "\n") || ves_flush_fp(fp) || fclose(fp)) {
        free(before);
        return cp_fail(cp, "OSError: cannot append to %s", log_p);
    }
    if (cp_lb_replay(cp, log_p, H, W, &after)) { free(before); return CP_ERROR; }
    int rc = cp_lb_masks(cp, lab, line, after, H, W);
    long long erased = 0;
    for (size_t i = 0; i < (size_t)H * (size_t)W; i++) erased += before[i] && !after[i];
    free(before);
    free(after);
    if (rc) return rc;
    pv_set(a, *res, "erased_px", pv_int(a, erased));
    return CP_OK;
}

/* ------------------------------------------------------------------------------------------ pad */

static int cp_lb_pad(Cp *cp, const Pv *job, Pv **res)
{
    Arena_T a = cp->arena;
    const char *lab = cp_bf_str(job, "lab"), *line = cp_bf_str(job, "line");
    long long h_new = 0, w_new = 0;
    const Pv *wv = pv_get(job, "w_new");
    if (!lab || !line || cp_ff_int(pv_get(job, "h_new"), &h_new) || (wv && wv->kind != PV_NONE && cp_ff_int(wv, &w_new)))
        return cp_fail(cp, "the pad job needs lab, line and h_new");
    static const char *const kinds[4] = {"ink", "notink", "unsure", "bad"};
    for (int k = 0; k < 4; k++) {                              /* every mask an 8-bit gray PNG, or nothing written */
        char *p = cp_ff_fmt(a, "%s/%s_%s.png", lab, line, kinds[k]);
        if (cp_is_file(p) && cp_lb_png_kind(p) != 8) return cp_lb_unsupported(cp, res, "%s is not an 8-bit gray PNG", p);
    }
    if (cp_lb_truthy(pv_get(job, "check_only"))) {              /* the native accept's preflight: nothing written */
        *res = pv_dict(a);
        pv_set(a, *res, "status", pv_str(a, "done"));
        return CP_OK;
    }
    for (int k = 0; k < 4; k++) {
        char *p = cp_ff_fmt(a, "%s/%s_%s.png", lab, line, kinds[k]);
        if (!cp_is_file(p)) continue;
        uint8_t *img = NULL;
        long long h = 0, w = 0;
        if (cp_lb_read_png(cp, p, &img, &h, &w)) return CP_ERROR;
        long long width = w > (w_new ? w_new : w) ? w : (w_new ? w_new : w), height = h > h_new ? h : h_new;
        if (height == h && width == w) { free(img); continue; }
        uint8_t *b = calloc((size_t)(height > 0 ? height : 1) * (size_t)(width > 0 ? width : 1), 1);
        if (!b) { free(img); return cp_fail(cp, "MemoryError: padding %s", p); }
        for (long long r = 0; r < h; r++) memcpy(b + (size_t)r * (size_t)width, img + (size_t)r * (size_t)w, (size_t)w);
        free(img);
        char *tmp = cp_ff_fmt(a, "%s.partial", p);
        int bad = AnnPack_write_png(tmp, b, (size_t)width, (size_t)height, 0, NULL) || cp_replace(tmp, p);
        free(b);
        if (bad) return cp_fail(cp, "OSError: cannot write %s", p);
    }
    *res = pv_dict(a);
    pv_set(a, *res, "status", pv_str(a, "done"));
    return CP_OK;
}

/* ------------------------------------------------------------------------------------------ merge */

typedef struct CpLbShift {
    const char *line, *pv, *cid;
    long long dx, dy, rect[4], move[2];
    int has_rect;
} CpLbShift;

/* stroke_side: 'i'n when the record's footprint (its points +- radius) lies inside rect, 'o'ut when it misses it,
 * 'b'oth when it crosses its edge */
static int cp_lb_side(Cp *cp, const Pv *e, const long long rect[4], char *side)
{
    long long *xy = NULL;
    size_t n = 0;
    if (cp_lb_points(cp->arena, pv_get(e, "pts"), &xy, &n)) return cp_fail(cp, "ValueError: a stroke's points are not [x, y] pairs");
    if (!n) { *side = 'o'; return CP_OK; }
    long long r = 0;
    const Pv *rv = pv_get(e, "radius");
    if (cp_lb_truthy(rv) && cp_lb_int(rv, &r)) return cp_fail(cp, "ValueError: a stroke's radius is not a number");
    long long ax = LLONG_MAX, ay = LLONG_MAX, bx = LLONG_MIN, by = LLONG_MIN;
    for (size_t i = 0; i < n; i++) {
        long long x = xy[2 * i], y = xy[2 * i + 1];
        if (x < ax) ax = x;
        if (y < ay) ay = y;
        if (x > bx) bx = x;
        if (y > by) by = y;
    }
    ax -= r; ay -= r; bx += r; by += r;
    if (ax >= rect[0] && bx < rect[2] && ay >= rect[1] && by < rect[3]) *side = 'i';
    else if (bx < rect[0] || ax >= rect[2] || by < rect[1] || ay >= rect[3]) *side = 'o';
    else *side = 'b';
    return CP_OK;
}

/* shift_records' record: dict(e, pts=shifted, view=dict(e.get('view') or {}, region, from_preview, closeup)) */
static int cp_lb_shift_one(Cp *cp, const Pv *e, long long dx, long long dy, const CpLbShift *s, Pv **out)
{
    Arena_T a = cp->arena;
    const Pv *pts = pv_get(e, "pts");
    if (!pts) return cp_fail(cp, "KeyError: 'pts'");
    if (pts->kind != PV_LIST) return cp_fail(cp, "TypeError: a stroke's pts are not a list");
    Pv *np = pv_list(a);
    for (size_t i = 0; i < pts->n; i++) {
        const Pv *q = pts->items[i];
        long long x = 0, y = 0;
        if (!q || q->kind != PV_LIST || q->n != 2 || cp_lb_int(q->items[0], &x) || cp_lb_int(q->items[1], &y))
            return CP_LB_UNSUPPORTED;                             /* Python unpacks / int()s it its own way */
        long long p[2] = {x + dx, y + dy};
        pv_append(a, np, pv_ints(a, p, 2));
    }
    Pv *o = pv_dict(a);
    for (size_t i = 0; i < e->n; i++) pv_set(a, o, e->keys[i], e->items[i]);
    pv_set(a, o, "pts", np);
    const Pv *v0 = pv_get(e, "view");
    Pv *view = pv_dict(a);
    if (cp_lb_truthy(v0)) {
        if (v0->kind != PV_DICT) return CP_LB_UNSUPPORTED;
        for (size_t i = 0; i < v0->n; i++) pv_set(a, view, v0->keys[i], v0->items[i]);
    }
    pv_set(a, view, "region", pv_str(a, s->line));
    pv_set(a, view, "from_preview", pv_str(a, s->pv));
    pv_set(a, view, "closeup", pv_str(a, s->cid));
    pv_set(a, o, "view", view);
    *out = o;
    return CP_OK;
}

/* shift_preview_records over a log's records: out (shifted), *skipped (turned ones left out) */
static int cp_lb_shift(Cp *cp, Pv **recs, size_t n, const CpLbShift *s, Pv ***out, size_t *nout, size_t *skipped)
{
    Arena_T a = cp->arena;
    char *side = ARENA_ALLOC(a, n ? n : 1);
    int moved = s->has_rect && (s->move[0] || s->move[1]);
    for (size_t i = 0; i < n; i++) {
        side[i] = 'o';
        if (moved && !cp_lb_truthy(pv_get(recs[i], "turns")) && cp_lb_side(cp, recs[i], s->rect, &side[i])) return CP_ERROR;
    }
    for (size_t i = 0; moved && i < n; i++)
        if (side[i] == 'b')
            return cp_fail(cp, "ValueError: A stroke on the preview crosses the edge of the close-up, which was placed again "
                               "at a new place on the line; it cannot follow the close-up. Erase or split that stroke on "
                               "the preview, then retry the strip update.");
    Pv **o = ARENA_ALLOC(a, (n ? n : 1) * sizeof *o);
    size_t k = 0;
    *skipped = 0;
    for (size_t i = 0; i < n; i++) {
        if (cp_lb_truthy(pv_get(recs[i], "turns"))) { (*skipped)++; continue; }
        long long mx = moved && side[i] == 'i' ? s->move[0] : 0, my = moved && side[i] == 'i' ? s->move[1] : 0;
        int rc = cp_lb_shift_one(cp, recs[i], s->dx + mx, s->dy + my, s, &o[k]);
        if (rc) return rc;
        k++;
    }
    *out = o;
    *nout = k;
    return CP_OK;
}

/* the records of a log text, lines "if x.strip()" (json.loads raising for one that does not parse) */
static int cp_lb_records(Cp *cp, const CpLbText *t, Pv ***out, size_t *n)
{
    char *copy = cp_strdup(cp->arena, t->s);
    char **lines = NULL;
    size_t nl = cp_lb_split(cp->arena, copy, strlen(copy), &lines), k = 0;
    Pv **v = ARENA_ALLOC(cp->arena, (nl ? nl : 1) * sizeof *v);
    for (size_t i = 0; i < nl; i++) {
        if (cp_lb_blank(lines[i])) continue;
        const char *err = NULL;
        Pv *e = cp_lb_json(cp, lines[i], &err);
        if (!e) return cp_fail(cp, "JSONDecodeError: %s", err);
        v[k++] = e;
    }
    *out = v;
    *n = k;
    return CP_OK;
}

/* the dedupe and the append of merge_preview_labels: old.rstrip('\r\n') + ('\n' if old.strip() else '') + every
 * record not already in the log (json.dumps + '\n'), through <target>.accept.partial renamed into place */
static int cp_lb_append(Cp *cp, const char *target, const CpLbText *old, Pv **recs, size_t n)
{
    Arena_T a = cp->arena;
    Pv **have = NULL;
    size_t nh = 0;
    if (cp_lb_records(cp, old, &have, &nh)) return CP_ERROR;
    char **keys = ARENA_ALLOC(a, (nh ? nh : 1) * sizeof *keys);
    for (size_t i = 0; i < nh; i++) keys[i] = cp_lb_key(a, have[i]);
    size_t added = 0;
    CpBuf body = {0};
    for (size_t i = 0; i < n; i++) {
        char *k = cp_lb_key(a, recs[i]);
        int seen = 0;
        for (size_t j = 0; j < nh && !seen; j++) seen = !strcmp(k, keys[j]);
        if (seen) continue;
        cb_puts(&body, cp_lb_dumps(a, recs[i]));
        cb_puts(&body, "\n");
        added++;
    }
    if (!added) { free(body.p); return CP_OK; }
    size_t end = strlen(old->s);
    while (end && (old->s[end - 1] == '\n' || old->s[end - 1] == '\r')) end--;
    char *tmp = cp_ff_fmt(a, "%s.accept.partial", target);
    FILE *fp = fopen(tmp, "wb");
    int bad = !fp || body.bad;
    if (!bad) {
        char *head = ARENA_ALLOC(a, end + 1);
        memcpy(head, old->s, end);
        head[end] = 0;
        bad = cp_lb_put_text(fp, head) || (!cp_lb_blank(old->s) && cp_lb_put_text(fp, "\n")) || cp_lb_put_text(fp, body.p);
    }
    if (fp && fclose(fp)) bad = 1;
    free(body.p);
    if (bad || cp_replace(tmp, target)) return cp_fail(cp, "OSError: cannot write %s", target);
    return CP_OK;
}

/* replay_bad: the bad log in order (cls "bad"; an erase clears), a line that does not parse left out */
static int cp_lb_replay_bad(Cp *cp, const char *log_p, long long H, long long W, uint8_t **out)
{
    CpLbText t;
    const char *why = NULL;
    if (cp_lb_read(cp, log_p, &t, &why)) return CP_ERROR;
    if (why) return cp_fail(cp, "the bad log changed: %s", why);
    uint8_t *bad = calloc((size_t)(H > 0 ? H : 1) * (size_t)(W > 0 ? W : 1), 1);
    if (!bad) return cp_fail(cp, "MemoryError: a %lld x %lld bad mask", H, W);
    char **lines = NULL;
    size_t nl = t.exists ? cp_lb_split(cp->arena, t.s, t.n, &lines) : 0;
    for (size_t i = 0; i < nl; i++) {
        if (cp_lb_blank(lines[i])) continue;
        const char *err = NULL;
        Pv *e = cp_lb_json(cp, lines[i], &err);
        if (!e) continue;
        if (e->kind != PV_DICT) { free(bad); return cp_fail(cp, "TypeError: a stroke record is not an object"); }
        if (!cp_lb_exact(e)) { free(bad); return cp_fail(cp, "the bad log changed: a brush or turned stroke"); }
        if (cp_lb_paint(cp, e, bad, H, W, cp_lb_truthy(pv_get(e, "erase")) ? 0 : 1)) { free(bad); return CP_ERROR; }
    }
    *out = bad;
    return CP_OK;
}

static int cp_lb_merge(Cp *cp, const Pv *job, Pv **res)
{
    Arena_T a = cp->arena;
    CpLbShift s;
    memset(&s, 0, sizeof s);
    const char *lab = cp_bf_str(job, "lab");
    s.line = cp_bf_str(job, "line");
    s.pv = cp_bf_str(job, "pv");
    s.cid = cp_bf_str(job, "cid");
    long long H = 0, W = 0;
    const Pv *shape = pv_get(job, "shape"), *rect = pv_get(job, "rect"), *move = pv_get(job, "move");
    if (!lab || !s.line || !s.pv || !s.cid || cp_ff_int(pv_get(job, "dx"), &s.dx) || cp_ff_int(pv_get(job, "dy"), &s.dy) ||
        !shape || shape->kind != PV_LIST || shape->n != 2 || cp_ff_int(shape->items[0], &H) || cp_ff_int(shape->items[1], &W))
        return cp_fail(cp, "the merge job needs lab, line, pv, cid, dx, dy and shape");
    if (rect && rect->kind != PV_NONE) {
        if (cp_ff_rect(rect, s.rect)) return cp_fail(cp, "the merge job's rect is not [x0, y0, x1, y1]");
        s.has_rect = 1;
    }
    if (move && move->kind == PV_LIST && move->n == 2 && !cp_ff_int(move->items[0], &s.move[0])) cp_ff_int(move->items[1], &s.move[1]);
    char *src = cp_ff_fmt(a, "%s/%s_edits.jsonl", lab, s.pv), *bad_src = cp_ff_fmt(a, "%s/%s_bad_edits.jsonl", lab, s.pv);
    char *target = cp_ff_fmt(a, "%s/%s_edits.jsonl", lab, s.line), *bad_target = cp_ff_fmt(a, "%s/%s_bad_edits.jsonl", lab, s.line);
    /* every file read and the exact-run checks done before the first write (else Python does the merge); a file that
     * Python cannot read fails where Python reads it */
    CpLbFile fs, ft, fbs, fbt;
    cp_lb_load(cp, src, &fs);
    cp_lb_load(cp, target, &ft);
    cp_lb_load(cp, bad_src, &fbs);
    cp_lb_load(cp, bad_target, &fbt);
    const CpLbFile *all[4] = {&fs, &ft, &fbs, &fbt};
    for (int k = 0; k < 4; k++)
        if (!all[k]->rc && all[k]->why) return cp_lb_unsupported(cp, res, "a label log holds %s", all[k]->why);
    if ((!ft.rc && !cp_lb_log_exact(cp, &ft.t)) || (!fbt.rc && !cp_lb_log_exact(cp, &fbt.t)))
        return cp_lb_unsupported(cp, res, "the line's logs hold brush or turned strokes");
    Pv **edits = NULL, **bad_edits = NULL;
    size_t ne = 0, nb = 0;
    if (fs.rc) return cp_fail(cp, "%s", fs.err);                 /* the wrapper read and parsed it first, as Python */
    if (fs.t.exists && cp_lb_records(cp, &fs.t, &edits, &ne)) return CP_ERROR;
    for (size_t i = 0; i < ne; i++)
        if (!cp_lb_truthy(pv_get(edits[i], "turns")) && !cp_lb_exact(edits[i]))
            return cp_lb_unsupported(cp, res, "the preview's log holds brush strokes");
    if (!fbs.rc && fbs.t.exists && !cp_lb_records(cp, &fbs.t, &bad_edits, &nb))
        for (size_t i = 0; i < nb; i++)
            if (!cp_lb_exact(bad_edits[i])) return cp_lb_unsupported(cp, res, "the preview's bad log holds brush or turned strokes");
    cp->error[0] = 0;
    /* the strokes */
    Pv **out = NULL;
    size_t nout = 0, skipped = 0;
    int rc = cp_lb_shift(cp, edits, ne, &s, &out, &nout, &skipped);
    if (rc == CP_LB_UNSUPPORTED) return cp_lb_unsupported(cp, res, "a preview stroke's points are not plain [x, y] numbers");
    if (rc) return rc;
    if (cp_lb_truthy(pv_get(job, "check_only"))) {              /* the native accept's preflight: nothing written */
        *res = pv_dict(a);
        pv_set(a, *res, "status", pv_str(a, "done"));
        return CP_OK;
    }
    if (ft.rc) return cp_fail(cp, "%s", ft.err);
    if (cp_lb_append(cp, target, &ft.t, out, nout)) return CP_ERROR;
    uint8_t *cls = NULL;
    if (cp_lb_replay(cp, target, H, W, &cls)) return CP_ERROR;
    rc = cp_lb_masks(cp, lab, s.line, cls, H, W);
    free(cls);
    if (rc) return rc;
    /* the bad strokes */
    if (fbs.rc || fbs.t.exists) {
        if (fbs.rc) return cp_fail(cp, "%s", fbs.err);
        if (cp_lb_records(cp, &fbs.t, &bad_edits, &nb)) return CP_ERROR;
        Pv **bout = NULL;
        size_t nbo = 0, bskip = 0;
        rc = cp_lb_shift(cp, bad_edits, nb, &s, &bout, &nbo, &bskip);
        if (rc == CP_LB_UNSUPPORTED) return cp_fail(cp, "ValueError: a bad stroke's points are not plain [x, y] numbers");
        if (rc) return rc;
        if (fbt.rc) return cp_fail(cp, "%s", fbt.err);
        if (cp_lb_append(cp, bad_target, &fbt.t, bout, nbo)) return CP_ERROR;
        uint8_t *bad = NULL;
        if (cp_lb_replay_bad(cp, bad_target, H, W, &bad)) return CP_ERROR;
        for (size_t i = 0; i < (size_t)H * (size_t)W; i++) bad[i] = bad[i] ? 1 : 0;
        char *bp = cp_ff_fmt(a, "%s/%s_bad.png", lab, s.line);
        rc = cp_lb_write_png(cp, bp, bad, (size_t)W, (size_t)H, 1);
        free(bad);
        if (rc) return rc;
    }
    *res = pv_dict(a);
    pv_set(a, *res, "status", pv_str(a, "done"));
    pv_set(a, *res, "carried", pv_int(a, (long long)nout));
    pv_set(a, *res, "skipped", pv_int(a, (long long)skipped));
    return CP_OK;
}

int CloseupPlace_labels(const char *job_path)
{
    Cp cp;
    memset(&cp, 0, sizeof cp);
    cp.arena = Arena_new();
    cp.log = pv_list(cp.arena);
    double t0 = ves_clock_sec();
    Pv *job = cp_read_json(&cp, job_path), *res = NULL;
    const char *schema = job ? cp_bf_str(job, "schema") : NULL, *op = job ? cp_bf_str(job, "op") : NULL;
    int rc = !job ? CP_ERROR
           : !schema || strcmp(schema, "closeup-labels-job-v1") || !op ? cp_fail(&cp, "%s is not a closeup-labels-job-v1", job_path)
           : !strcmp(op, "erase") ? cp_lb_erase(&cp, job, &res)
           : !strcmp(op, "pad") ? cp_lb_pad(&cp, job, &res)
           : !strcmp(op, "merge") ? cp_lb_merge(&cp, job, &res)
           : cp_fail(&cp, "unknown label operation '%s'", op);
    CpBuf out = {0};
    cb_puts(&out, "{\"schema\": \"closeup-labels-v1\", ");
    if (rc) { cb_puts(&out, "\"status\": \"error\", \"error\": "); pv_quote(&out, cp.error[0] ? cp.error : "unknown failure", 1); }
    else
        for (size_t i = 0; i < res->n; i++) {
            if (i) cb_puts(&out, ", ");
            pv_quote(&out, res->keys[i], 1);
            cb_puts(&out, ": ");
            pv_emit(&out, res->items[i], 1);
        }
    cb_printf(&out, ", \"seconds\": %.3f}\n", ves_clock_sec() - t0);
    if (!out.bad && out.p) fputs(out.p, stdout);
    fflush(stdout);
    if (rc) fprintf(stderr, "closeup labels: %s\n", cp.error[0] ? cp.error : "unknown failure");
    free(out.p);
    Arena_dispose(&cp.arena);
    return rc || out.bad ? 1 : 0;
}

/* ------------------------------------------------------------------------------------------- the selftest */

#ifdef _WIN32
typedef struct CpLbReadDuringWrite {
    HANDLE file;
    unsigned char before[4096];
    DWORD size;
    int unchanged;
} CpLbReadDuringWrite;

static DWORD WINAPI cp_lb_read_during_write(void *arg)
{
    CpLbReadDuringWrite *r = arg;
    unsigned char after[4096];
    DWORD got = 0;
    LARGE_INTEGER zero;
    zero.QuadPart = 0;
    Sleep(100);
    r->unchanged = SetFilePointerEx(r->file, zero, NULL, FILE_BEGIN) &&
        ReadFile(r->file, after, sizeof after, &got, NULL) && got == r->size && !memcmp(after, r->before, got);
    CloseHandle(r->file);
    return 0;
}

/* Permit in-place writes, but temporarily deny replacement, exactly as a live Windows reader may do. */
static HANDLE cp_lb_start_reader(const char *path, CpLbReadDuringWrite *r)
{
    memset(r, 0, sizeof *r);
    r->file = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL, OPEN_EXISTING, 0, NULL);
    if (r->file == INVALID_HANDLE_VALUE) return NULL;
    if (!ReadFile(r->file, r->before, sizeof r->before, &r->size, NULL) || r->size == sizeof r->before) {
        CloseHandle(r->file);
        return NULL;
    }
    HANDLE thread = CreateThread(NULL, 0, cp_lb_read_during_write, r, 0, NULL);
    if (!thread) CloseHandle(r->file);
    return thread;
}
#endif

/* line L, 4 x 6: an ink stroke on row 1 [1..4], a not-ink one on row 2 [0..2], an unsure one on row 3 [5]; the erase
 * of [2, 0, 4, 3] clears row 1's [2, 3] and row 2's [2] (3 labelled px); then a merge of a preview's two strokes
 * (one at its row 0 [0..1] -> the line's row 1 [3..4] with the shift (3, 1), one already there) and a bad stroke */
static int cp_labels_selftest(const char *dir)
{
    int fails = 0;
    char lab[1100], p[1300];
    snprintf(lab, sizeof lab, "%s/labels_t", dir);
    if (cp_mkdir_p(lab)) return 1;
    snprintf(p, sizeof p, "%s/region.json", lab);
    fails += cpbf_put(p, "{\"height\": 4, \"width\": 6}");
    snprintf(p, sizeof p, "%s/L_edits.jsonl", lab);
    fails += cpbf_put(p, "{\"t\": \"a\", \"cls\": \"ink\", \"radius\": 0, \"pts\": [[1, 1], [4, 1]]}\n"
                         "{\"t\": \"b\", \"cls\": \"notink\", \"radius\": 0, \"pts\": [[0, 2], [2, 2]]}\n"
                         "{\"t\": \"c\", \"cls\": \"unsure\", \"radius\": 0.0, \"pts\": [[5, 3], [5, 3]]}\n");
    Cp cp;
    memset(&cp, 0, sizeof cp);
    cp.arena = Arena_new();
    Arena_T a = cp.arena;
    char job[3000];
    snprintf(job, sizeof job, "{\"schema\": \"closeup-labels-job-v1\", \"op\": \"erase\", \"lab\": \"%s\", \"line\": \"L\", "
             "\"cid\": \"cuX\", \"now\": \"2026-10-31T12:00:00+00:00\", \"region\": \"%s/region.json\", \"rects\": [[2, 0, 4, 3]]}", lab, lab);
    for (char *c = job; *c; c++) if (*c == '\\') *c = '/';
    CpJp jp = {job, NULL, a};
    Pv *jv = jp_value(&jp, 0), *res = NULL;
    if (!jv || cp_lb_erase(&cp, jv, &res) || pv_num(pv_get(res, "erased_px")) != 3) {
        fprintf(stderr, "[selftest] labels erase: %s (erased %g)\n", cp.error, res ? pv_num(pv_get(res, "erased_px")) : -1.0);
        fails++;
    }
    uint8_t *cls = NULL;
    snprintf(p, sizeof p, "%s/L_edits.jsonl", lab);
    if (cp_lb_replay(&cp, p, 4, 6, &cls)) fails++;
    else {
        static const uint8_t want[24] = {0, 0, 0, 0, 0, 0,  0, 1, 0, 0, 1, 0,  2, 2, 0, 0, 0, 0,  0, 0, 0, 0, 0, 3};
        if (memcmp(cls, want, 24)) { fprintf(stderr, "[selftest] labels: the erase replayed wrong\n"); fails++; }
        free(cls);
    }
    snprintf(p, sizeof p, "%s/closeups/cuX/before/L_edits.jsonl", lab);
    if (!cp_is_file(p)) { fprintf(stderr, "[selftest] labels: no copy of the log before the erase\n"); fails++; }
    /* the merge: preview P at the line's (3, 1) */
    snprintf(p, sizeof p, "%s/P_edits.jsonl", lab);
    fails += cpbf_put(p, "{\"t\": \"p1\", \"cls\": \"ink\", \"radius\": 0, \"pts\": [[0, 0], [1, 0]], \"view\": {\"f\": \"raw\", \"k\": 2}}\n"
                         "{\"t\": \"p2\", \"cls\": \"notink\", \"radius\": 0, \"pts\": [[0, 2], [0, 2]], \"turns\": [[0, 0, 1, 1, 1]]}\n");
    snprintf(p, sizeof p, "%s/P_bad_edits.jsonl", lab);
    fails += cpbf_put(p, "{\"t\": \"b1\", \"cls\": \"bad\", \"radius\": 0, \"pts\": [[1, 1], [2, 1]]}\n");
    snprintf(job, sizeof job, "{\"schema\": \"closeup-labels-job-v1\", \"op\": \"merge\", \"lab\": \"%s\", \"line\": \"L\", \"pv\": \"P\", "
             "\"cid\": \"cuX\", \"dx\": 3, \"dy\": 1, \"rect\": null, \"move\": [0, 0], \"shape\": [4, 6]}", lab);
    for (char *c = job; *c; c++) if (*c == '\\') *c = '/';
    CpJp jq = {job, NULL, a};
    jv = jp_value(&jq, 0);
    res = NULL;
    cp.error[0] = 0;
    if (!jv || cp_lb_merge(&cp, jv, &res) || pv_num(pv_get(res, "carried")) != 1 || pv_num(pv_get(res, "skipped")) != 1) {
        fprintf(stderr, "[selftest] labels merge: %s\n", cp.error);
        fails++;
    }
    snprintf(p, sizeof p, "%s/L_edits.jsonl", lab);
    if (cp_lb_replay(&cp, p, 4, 6, &cls)) fails++;
    else {
        if (cls[1 * 6 + 3] != 1 || cls[1 * 6 + 4] != 1 || cls[1 * 6 + 2] != 0) { fprintf(stderr, "[selftest] labels: the merged stroke is not at row 1 [3..4]\n"); fails++; }
        free(cls);
    }
    CpLbText t;
    const char *why = NULL;
    if (cp_lb_read(&cp, p, &t, &why) || !strstr(t.s, "{\"t\": \"p1\", \"cls\": \"ink\", \"radius\": 0, \"pts\": [[3, 1], [4, 1]], "
                                                 "\"view\": {\"f\": \"raw\", \"k\": 2, \"region\": \"L\", \"from_preview\": \"P\", \"closeup\": \"cuX\"}}")) {
        fprintf(stderr, "[selftest] labels: the merged record is not json.dumps' text\n");
        fails++;
    }
    /* a second merge adds nothing (the record is in the log) */
    res = NULL;
    if (cp_lb_merge(&cp, jv, &res)) fails++;
    if (cp_lb_read(&cp, p, &t, &why) || strstr(strstr(t.s, "\"p1\"") + 1, "\"p1\"")) { fprintf(stderr, "[selftest] labels: a merge twice duplicated the stroke\n"); fails++; }
    snprintf(p, sizeof p, "%s/L_bad.png", lab);
    uint8_t *bad = NULL;
    long long bh = 0, bw = 0;
    if (cp_lb_read_png(&cp, p, &bad, &bh, &bw) || bh != 4 || bw != 6 || bad[2 * 6 + 4] != 255 || bad[2 * 6 + 5] != 255 || bad[2 * 6 + 3] != 0) {
        fprintf(stderr, "[selftest] labels: the bad stroke is not at row 2 [4..5]\n");
        fails++;
    }
    free(bad);
    /* pad: 4 x 6 -> 5 x 7 */
    snprintf(job, sizeof job, "{\"schema\": \"closeup-labels-job-v1\", \"op\": \"pad\", \"lab\": \"%s\", \"line\": \"L\", \"h_new\": 5, \"w_new\": 7}", lab);
    for (char *c = job; *c; c++) if (*c == '\\') *c = '/';
    CpJp jr = {job, NULL, a};
    jv = jp_value(&jr, 0);
    res = NULL;
    if (!jv || cp_lb_pad(&cp, jv, &res)) fails++;
    snprintf(p, sizeof p, "%s/L_ink.png", lab);
    uint8_t *ink = NULL;
    if (cp_lb_read_png(&cp, p, &ink, &bh, &bw) || bh != 5 || bw != 7 || ink[1 * 7 + 1] != 255 || ink[4 * 7 + 6] != 0) {
        fprintf(stderr, "[selftest] labels: the padded ink mask is wrong\n");
        fails++;
    }
    free(ink);
#ifdef _WIN32
    {
        CpLbReadDuringWrite reader;
        HANDLE thread = cp_lb_start_reader(p, &reader);
        uint8_t next[35] = {0};
        next[0] = next[1 * 7 + 1] = 255;
        int rc = thread ? cp_lb_write_png(&cp, p, next, 7, 5, 0) : CP_ERROR;
        if (thread) { WaitForSingleObject(thread, INFINITE); CloseHandle(thread); }
        if (rc || !reader.unchanged) {
            fprintf(stderr, "[selftest] labels: a reader saw an in-progress PNG, or publication did not retry\n");
            fails++;
        }
        uint8_t *published = NULL;
        if (cp_lb_read_png(&cp, p, &published, &bh, &bw) || bh != 5 || bw != 7 || !published[0]) fails++;
        free(published);
        char text_path[1400];
        snprintf(text_path, sizeof text_path, "%s/atomic_report.json", lab);
        if (cp_write_text(&cp, text_path, "{\"generation\":1}\n")) fails++;
        thread = cp_lb_start_reader(text_path, &reader);
        rc = thread ? cp_write_text(&cp, text_path, "{\"generation\":2}\n") : CP_ERROR;
        if (thread) { WaitForSingleObject(thread, INFINITE); CloseHandle(thread); }
        if (rc || !reader.unchanged) {
            fprintf(stderr, "[selftest] labels: JSON publication failed while a transient reader was open\n");
            fails++;
        }
        Pv *updated = cp_read_json(&cp, text_path);
        if (!updated || pv_num(pv_get(updated, "generation")) != 2) fails++;
        remove(text_path);
        fprintf(stderr, "[selftest] labels: complete PNG generations and transient-reader JSON publication checked\n");
    }
    /* A history evidence file can exceed MAX_PATH only while its snapshot is being built. Test both directions. */
    char leaf[225];
    memset(leaf, 'e', 220);
    memcpy(leaf + 220, ".npz", 5);
    char *long_copy = cp_ff_fmt(a, "%s/%s", lab, leaf), *roundtrip = cp_ff_fmt(a, "%s/copy_roundtrip.png", lab);
    wchar_t *wide_copy = cp_lb_winpath(long_copy);
    if (!wide_copy || wcslen(wide_copy) <= MAX_PATH || cp_lb_copy2(p, long_copy) || cp_lb_copy2(long_copy, roundtrip)) {
        fprintf(stderr, "[selftest] labels: long-path copy failed (OS error %lu)\n", cp_lb_oserror());
        fails++;
    } else {
        uint8_t *copied = NULL;
        if (cp_lb_read_png(&cp, roundtrip, &copied, &bh, &bw) || bh != 5 || bw != 7 || copied[1 * 7 + 1] != 255) {
            fprintf(stderr, "[selftest] labels: long-path copy changed the pixels\n");
            fails++;
        }
        free(copied);
        if (!DeleteFileW(wide_copy)) fails++;
        remove(roundtrip);
    }
    free(wide_copy);
#endif
    Arena_dispose(&cp.arena);
    fprintf(stderr, "[selftest] closeup labels: erase, merge (shift, dedupe, turned left out, bad), pad: %s (%d failures)\n",
            fails ? "FAIL" : "PASS", fails);
    return fails;
}
