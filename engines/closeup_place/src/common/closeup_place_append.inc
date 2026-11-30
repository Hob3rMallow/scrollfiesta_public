/* The close-up stage's append (closeup_place.c; 2026-10-28, phase 4 of the stage port): closeup_splice.append_block --
 * the placed window pasted past the sheet's columns: its layer stack as whole-depth chunk files of the sheet volume, its
 * mask / CT / ink-map blocks and their sidecars on the sheet's rasters, the window's tifxyz block and ledger and the
 * report's new block. The caller (closeup_splice.append_native) holds the sheet's closeups.lock across the call.
 * sheet_strip --closeup-append <job.json>:
 *   {"schema": "closeup-append-v1", "status": "appended" | "reused", "a0", "p", "log"}
 *   {"schema": "closeup-append-v1", "status": "refused", "refusal", "log"}      (append_block's SystemExit checks)
 *   {"schema": "closeup-append-v1", "status": "error", "error", "log"}
 * Chunk files and JSON are Python's byte for byte (JSON re-read and re-written as json.load / json.dumps(indent=1) do);
 * TIFFs pixel for pixel (tifffile's container differs). */
#include "blosc_lite.h"
#include "tiff_io.h"

/* --------------------------------------------------------------------- JSON read as Python reads it (json.load) */

typedef struct CpJp { const char *s; const char *err; Arena_T a; } CpJp;

static void jp_ws(CpJp *p) { while (*p->s == ' ' || *p->s == '\t' || *p->s == '\n' || *p->s == '\r') p->s++; }

static int jp_hex4(const char *s, unsigned long *v)
{
    *v = 0;
    for (int i = 0; i < 4; i++) {
        int c = s[i], d = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
        if (d < 0) return -1;
        *v = *v * 16 + (unsigned long)d;
    }
    return 0;
}

static void jp_utf8(CpBuf *b, unsigned long c)
{
    char u[4];
    size_t n = 0;
    if (c < 0x80) u[n++] = (char)c;
    else if (c < 0x800) { u[n++] = (char)(0xC0 | (c >> 6)); u[n++] = (char)(0x80 | (c & 0x3F)); }
    else if (c < 0x10000) { u[n++] = (char)(0xE0 | (c >> 12)); u[n++] = (char)(0x80 | ((c >> 6) & 0x3F)); u[n++] = (char)(0x80 | (c & 0x3F)); }
    else {
        u[n++] = (char)(0xF0 | (c >> 18)); u[n++] = (char)(0x80 | ((c >> 12) & 0x3F));
        u[n++] = (char)(0x80 | ((c >> 6) & 0x3F)); u[n++] = (char)(0x80 | (c & 0x3F));
    }
    cb_put(b, u, n);
}

static char *jp_string(CpJp *p)
{
    CpBuf b = {0};
    p->s++;                                               /* the opening quote */
    while (*p->s && *p->s != '"') {
        if ((unsigned char)*p->s < 0x20) { p->err = "control character in a JSON string"; break; }
        if (*p->s != '\\') { cb_put(&b, p->s++, 1); continue; }
        char e = p->s[1];
        p->s += 2;
        if (e == '"' || e == '\\' || e == '/') cb_put(&b, &e, 1);
        else if (e == 'b') cb_put(&b, "\b", 1);
        else if (e == 'f') cb_put(&b, "\f", 1);
        else if (e == 'n') cb_put(&b, "\n", 1);
        else if (e == 'r') cb_put(&b, "\r", 1);
        else if (e == 't') cb_put(&b, "\t", 1);
        else if (e == 'u') {
            unsigned long c = 0, lo = 0;
            if (jp_hex4(p->s, &c)) { p->err = "bad \\u escape"; break; }
            p->s += 4;
            if (c >= 0xD800 && c < 0xDC00 && p->s[0] == '\\' && p->s[1] == 'u' && !jp_hex4(p->s + 2, &lo) && lo >= 0xDC00 && lo < 0xE000) {
                c = 0x10000 + ((c - 0xD800) << 10) + (lo - 0xDC00);
                p->s += 6;
            } else if (c >= 0xD800 && c < 0xE000) { p->err = "a lone surrogate in a JSON string"; break; }
            jp_utf8(&b, c);
        } else { p->err = "bad escape in a JSON string"; break; }
    }
    if (!p->err && *p->s != '"') p->err = "unterminated JSON string";
    if (!p->err) p->s++;
    char *out = cp_strdup(p->a, b.p && !b.bad ? b.p : "");
    if (b.bad) p->err = "out of memory";
    free(b.p);
    return out;
}

/* a number as Python reads it: digits alone an int, a fraction or exponent a float */
static Pv *jp_number(CpJp *p)
{
    const char *st = p->s;
    int isf = 0;
    if (*p->s == '-') p->s++;
    if (!isdigit((unsigned char)*p->s)) { p->err = "bad JSON number"; return NULL; }
    if (*p->s == '0') p->s++;
    else while (isdigit((unsigned char)*p->s)) p->s++;
    if (*p->s == '.') {
        isf = 1;
        p->s++;
        if (!isdigit((unsigned char)*p->s)) { p->err = "bad JSON number"; return NULL; }
        while (isdigit((unsigned char)*p->s)) p->s++;
    }
    if (*p->s == 'e' || *p->s == 'E') {
        isf = 1;
        p->s++;
        if (*p->s == '+' || *p->s == '-') p->s++;
        if (!isdigit((unsigned char)*p->s)) { p->err = "bad JSON number"; return NULL; }
        while (isdigit((unsigned char)*p->s)) p->s++;
    }
    char lex[64];
    size_t n = (size_t)(p->s - st);
    if (n >= sizeof lex) { p->err = "JSON number too long"; return NULL; }
    memcpy(lex, st, n);
    lex[n] = 0;
    if (isf) return pv_float(p->a, strtod(lex, NULL));
    errno = 0;
    long long v = strtoll(lex, NULL, 10);
    if (errno) { p->err = "JSON integer beyond 64 bits"; return NULL; }
    return pv_int(p->a, v);
}

static Pv *jp_value(CpJp *p, int depth)
{
    jp_ws(p);
    if (depth > 200) { p->err = "JSON nested too deep"; return NULL; }
    char c = *p->s;
    if (c == '{' || c == '[') {
        int dict = c == '{';
        Pv *v = dict ? pv_dict(p->a) : pv_list(p->a);
        p->s++;
        jp_ws(p);
        if (*p->s == (dict ? '}' : ']')) { p->s++; return v; }
        for (;;) {
            char *key = NULL;
            if (dict) {
                jp_ws(p);
                if (*p->s != '"') { p->err = "JSON object key is not a string"; return NULL; }
                key = jp_string(p);
                jp_ws(p);
                if (p->err || *p->s != ':') { if (!p->err) p->err = "missing ':' in a JSON object"; return NULL; }
                p->s++;
            }
            Pv *item = jp_value(p, depth + 1);
            if (!item) return NULL;
            if (dict) pv_set(p->a, v, key, item);
            else pv_append(p->a, v, item);
            jp_ws(p);
            if (*p->s == ',') { p->s++; continue; }
            if (*p->s == (dict ? '}' : ']')) { p->s++; return v; }
            p->err = "missing ',' in JSON";
            return NULL;
        }
    }
    if (c == '"') { char *s = jp_string(p); return p->err ? NULL : pv_str(p->a, s); }
    if (!strncmp(p->s, "true", 4)) { p->s += 4; return pv_bool(p->a, 1); }
    if (!strncmp(p->s, "false", 5)) { p->s += 5; return pv_bool(p->a, 0); }
    if (!strncmp(p->s, "null", 4)) { p->s += 4; return pv_none(p->a); }
    if (!strncmp(p->s, "NaN", 3)) { p->s += 3; return pv_float(p->a, NAN); }
    if (!strncmp(p->s, "Infinity", 8)) { p->s += 8; return pv_float(p->a, INFINITY); }
    if (!strncmp(p->s, "-Infinity", 9)) { p->s += 9; return pv_float(p->a, -INFINITY); }
    return jp_number(p);
}

/* a SystemExit of append_block: the stage stops (no retry), the text as Python raised it */
static int cp_refuse(Cp *cp, const char *text)
{
    cp->refusal = cp_strdup(cp->arena, text ? text : "the append was refused");
    return CP_REFUSED;
}

/* H.read: a JSON file as Python holds it (a UTF-8 byte-order mark tolerated) */
static Pv *cp_read_json(Cp *cp, const char *path)
{
    FILE *fp = fopen(path, "rb");
    if (!fp) { cp_fail(cp, "cannot read %s", path); return NULL; }
    CpBuf b = {0};
    char chunk[65536];
    size_t n;
    while ((n = fread(chunk, 1, sizeof chunk, fp)) > 0) cb_put(&b, chunk, n);
    fclose(fp);
    if (b.bad) { free(b.p); cp_fail(cp, "out of memory reading %s", path); return NULL; }
    CpJp p = {b.p ? b.p : "", NULL, cp->arena};
    if (!strncmp(p.s, "\xEF\xBB\xBF", 3)) p.s += 3;
    Pv *v = jp_value(&p, 0);
    if (v && !p.err) { jp_ws(&p); if (*p.s) p.err = "extra data after the JSON value"; }
    if (!v || p.err) { cp_fail(cp, "%s: %s", path, p.err ? p.err : "bad JSON"); v = NULL; }
    free(b.p);
    return v;
}

/* ------------------------------------------------------------------------------------------- last good generations */

/* workspace_lock.keeps_prev (2026-11-06): the annotator's files that cannot be rebuilt keep their last good generation
 * <name>.prev -- the annotator config, workspace.json, a close-up's state.json / request.json and a sheet's layers report */
static int cp_keeps_prev(const char *path)
{
    static const char *const names[] = {"readerv2_annotate.json", "workspace.json", "state.json", "request.json"};
    static const char suffix[] = "_layers_report.json";
    const char *b = path;
    for (const char *s = path; *s; s++)
        if (*s == '/' || *s == '\\') b = s + 1;
    for (size_t i = 0; i < sizeof names / sizeof names[0]; i++)
        if (!strcmp(b, names[i])) return 1;
    size_t n = strlen(b), k = sizeof suffix - 1;
    return n >= k && !strcmp(b + n - k, suffix);
}

/* workspace_lock.write_bytes_durable's keep_prev: before `path` is replaced, its current bytes are published as
 * <path>.prev (a temporary file beside it, flushed to the disk, renamed over it; a sharing refusal retried for retry_s),
 * but only when they are a complete JSON document -- not empty, not all zero bytes (the 2026-11-06 power cut's damage),
 * parsed whole -- so a damaged file never replaces a good last generation. An unreadable or missing file keeps nothing. */
static int cp_keep_prev(Cp *cp, const char *path, double retry_s)
{
    if (!cp_keeps_prev(path)) return CP_OK;
    FILE *fp = fopen(path, "rb");
    if (!fp) return CP_OK;
    CpBuf b = {0};
    char chunk[65536];
    size_t n;
    while ((n = fread(chunk, 1, sizeof chunk, fp)) > 0) cb_put(&b, chunk, n);
    int rd = ferror(fp);
    fclose(fp);
    if (b.bad) { free(b.p); return cp_fail(cp, "out of memory reading %s", path); }
    int keep = !rd && b.n > 0 && strlen(b.p) == b.n;         /* not empty; no zero byte (json.loads refuses one) */
    if (keep) {
        CpJp p = {b.p, NULL, cp->arena};
        if (!strncmp(p.s, "\xEF\xBB\xBF", 3)) p.s += 3;
        Pv *v = jp_value(&p, 0);
        if (v && !p.err) { jp_ws(&p); if (*p.s) p.err = "extra data"; }
        keep = v && !p.err;
    }
    int rc = CP_OK;
    if (keep) {
        static unsigned serial = 0;
        char prev[2600], tmp[2700];
        snprintf(prev, sizeof prev, "%s.prev", path);
        snprintf(tmp, sizeof tmp, "%s.%d_%u.tmp", prev, ves_getpid(), serial++);
        FILE *out = fopen(tmp, "wb");
        /* a last good generation is a backup: not flushed on its own (the file it backs is, before its rename); it is still
         * renamed in write-through, and annotator_fsck only trusts a complete JSON (vesuvius-c-39's (b), 2026-11-06) */
        int bad = !out || fwrite(b.p, 1, b.n, out) != b.n;
        if (out && fclose(out)) bad = 1;
        double deadline = ves_clock_sec() + retry_s;
        while (!bad) {
#ifdef _WIN32
            if (MoveFileExA(tmp, prev, MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) break;
            DWORD e = GetLastError();
            if ((e != ERROR_ACCESS_DENIED && e != ERROR_SHARING_VIOLATION) || ves_clock_sec() >= deadline) bad = 1;
            else Sleep(50);
#else
            if (!rename(tmp, prev)) break;
            bad = 1;
#endif
        }
        if (bad) { remove(tmp); rc = cp_fail(cp, "OSError: cannot keep the last good %s", prev); }
    }
    free(b.p);
    return rc;
}

static int cp_mkdir_p(const char *path);                /* below */

/* a good file is kept as .prev; a zero-filled one never replaces it; other names keep nothing */
static int cp_keep_prev_selftest(const char *dir)
{
    int fails = 0;
    Cp cp;
    memset(&cp, 0, sizeof cp);
    cp.arena = Arena_new();
    char ws[1100], wsj[1200], prev[1300], other[1200];
    snprintf(ws, sizeof ws, "%s/keep_prev", dir);
    snprintf(wsj, sizeof wsj, "%s/workspace.json", ws);
    snprintf(prev, sizeof prev, "%s.prev", wsj);
    snprintf(other, sizeof other, "%s/region.json", ws);
    static const char good[] = "{\"regions\": [\r\n  1\r\n ]}\r\n";
    static const char zeros[16] = {0};
    FILE *fp = NULL;
    if (cp_mkdir_p(ws)) fails++;
    if (!fails && (fp = fopen(wsj, "wb")) != NULL) { fwrite(good, 1, sizeof good - 1, fp); fclose(fp); } else fails++;
    if (!fails && cp_keep_prev(&cp, wsj, 1)) fails++;
    char got[64] = {0};
    if (!fails && (fp = fopen(prev, "rb")) != NULL) { size_t k = fread(got, 1, sizeof got - 1, fp); fclose(fp); got[k] = 0; }
    if (strcmp(got, good)) { fprintf(stderr, "keep_prev selftest FAIL: the good generation was not kept\n"); fails++; }
    if ((fp = fopen(wsj, "wb")) != NULL) { fwrite(zeros, 1, sizeof zeros, fp); fclose(fp); }
    if (cp_keep_prev(&cp, wsj, 1)) fails++;
    memset(got, 0, sizeof got);
    if ((fp = fopen(prev, "rb")) != NULL) { size_t k = fread(got, 1, sizeof got - 1, fp); fclose(fp); got[k] = 0; }
    if (strcmp(got, good)) { fprintf(stderr, "keep_prev selftest FAIL: a zero-filled file replaced the good one\n"); fails++; }
    if ((fp = fopen(other, "wb")) != NULL) { fputs("{}", fp); fclose(fp); }
    char oprev[1300];
    snprintf(oprev, sizeof oprev, "%s.prev", other);
    FILE *probe = NULL;
    if (cp_keep_prev(&cp, other, 1) || (probe = fopen(oprev, "rb")) != NULL) {
        fprintf(stderr, "keep_prev selftest FAIL: region.json\n");
        fails++;
    }
    if (probe) fclose(probe);
    fprintf(stderr, "[selftest] closeup place keep_prev (last good generations): %s\n", fails ? "FAIL" : "ok");
    Arena_dispose(&cp.arena);
    return fails;
}

/* write_json: Python's text (indent 1, a final newline, CRLF on Windows), replacing the file */
static int cp_write_json(Cp *cp, const char *path, const Pv *v) { return cp_write_text(cp, path, pv_file_text(cp->arena, v)); }

static int pv_equal(const Pv *a, const Pv *b)
{
    if (!a || !b) return a == b;
    if ((a->kind == PV_INT || a->kind == PV_FLOAT || a->kind == PV_BOOL) && (b->kind == PV_INT || b->kind == PV_FLOAT || b->kind == PV_BOOL))
        return pv_num(a) == pv_num(b);
    if (a->kind != b->kind) return 0;
    switch (a->kind) {
    case PV_NONE: return 1;
    case PV_STR: return !strcmp(a->s, b->s);
    case PV_LIST:
        if (a->n != b->n) return 0;
        for (size_t i = 0; i < a->n; i++) if (!pv_equal(a->items[i], b->items[i])) return 0;
        return 1;
    case PV_DICT:
        if (a->n != b->n) return 0;
        for (size_t i = 0; i < a->n; i++) if (!pv_equal(a->items[i], pv_get(b, a->keys[i]))) return 0;
        return 1;
    default: return 0;
    }
}

/* ------------------------------------------------------------------------------------ the close-up's rasters */

/* a one-sample 8- or 16-bit unsigned TIFF image, whole (stripped or tiled, any codec libtiff reads) */
static int cp_tif_image(Cp *cp, const char *path, int *bytes, long long *H, long long *W, uint8_t **out)
{
    TIFF *tif = TIFFOpen(path, "r");
    if (!tif) return cp_fail(cp, "cannot open %s", path);
    uint32_t w = 0, h = 0, tw = 0, th = 0, rps = 0;
    uint16_t bps = 8, spp = 1, fmt = SAMPLEFORMAT_UINT;
    TIFFGetField(tif, TIFFTAG_IMAGEWIDTH, &w);
    TIFFGetField(tif, TIFFTAG_IMAGELENGTH, &h);
    TIFFGetFieldDefaulted(tif, TIFFTAG_BITSPERSAMPLE, &bps);
    TIFFGetFieldDefaulted(tif, TIFFTAG_SAMPLESPERPIXEL, &spp);
    TIFFGetFieldDefaulted(tif, TIFFTAG_SAMPLEFORMAT, &fmt);
    if (spp != 1 || fmt != SAMPLEFORMAT_UINT || (bps != 8 && bps != 16) || !w || !h) {
        TIFFClose(tif);
        return cp_fail(cp, "%s: not a one-sample 8/16-bit image", path);
    }
    size_t bpp = bps / 8u, unit = TIFFIsTiled(tif) ? (size_t)TIFFTileSize(tif) : (size_t)TIFFStripSize(tif);
    uint8_t *img = malloc((size_t)w * h * bpp), *buf = malloc(unit ? unit : 1);
    int rc = CP_OK;
    if (!img || !buf) rc = cp_fail(cp, "out of memory reading %s", path);
    if (!rc && TIFFIsTiled(tif)) {
        TIFFGetField(tif, TIFFTAG_TILEWIDTH, &tw);
        TIFFGetField(tif, TIFFTAG_TILELENGTH, &th);
        for (uint32_t y = 0; y < h && !rc; y += th)
            for (uint32_t x = 0; x < w && !rc; x += tw) {
                if (TIFFReadEncodedTile(tif, TIFFComputeTile(tif, x, y, 0, 0), buf, (tmsize_t)unit) < 0) { rc = cp_fail(cp, "cannot decode %s", path); break; }
                for (uint32_t r = 0; r < th && y + r < h; r++) {
                    uint32_t n = x + tw <= w ? tw : w - x;
                    memcpy(img + ((size_t)(y + r) * w + x) * bpp, buf + (size_t)r * tw * bpp, (size_t)n * bpp);
                }
            }
    } else if (!rc) {
        TIFFGetFieldDefaulted(tif, TIFFTAG_ROWSPERSTRIP, &rps);
        if (rps > h) rps = h;
        for (uint32_t s = 0, y = 0; y < h && !rc; s++, y += rps) {
            uint32_t n = y + rps <= h ? rps : h - y;
            if (TIFFReadEncodedStrip(tif, s, img + (size_t)y * w * bpp, (tmsize_t)((size_t)n * w * bpp)) < 0) rc = cp_fail(cp, "cannot decode %s", path);
        }
    }
    TIFFClose(tif);
    free(buf);
    if (rc) { free(img); return rc; }
    *bytes = (int)bpp;
    *H = h;
    *W = w;
    *out = img;
    return CP_OK;
}

/* canvas_window on an image already in memory (bpp-byte pixels, H x W): the window [x0, y0, x1, y1) of the canvas under
 * the turn (each turned px (r, c) = the cell (H - 2 - r) / (W - 2 - c) on its own axis), fill 0 off it */
static uint8_t *cp_turned_window(const uint8_t *img, size_t bpp, long long H, long long W, const long long win[4], const char *rot)
{
    int rows = rot && (!strcmp(rot, "rot180") || !strcmp(rot, "flip_ud")), cols = rot && (!strcmp(rot, "rot180") || !strcmp(rot, "flip_lr"));
    long long w = win[2] - win[0], h = win[3] - win[1];
    uint8_t *out = calloc((size_t)(w > 0 ? w : 1) * (size_t)(h > 0 ? h : 1), bpp);
    if (!out) return NULL;
    for (long long r = 0; r < h; r++) {
        long long sr = rows ? H - 2 - (win[1] + r) : win[1] + r;
        if (sr < 0 || sr >= H) continue;
        for (long long c = 0; c < w; c++) {
            long long sc = cols ? W - 2 - (win[0] + c) : win[0] + c;
            if (sc >= 0 && sc < W) memcpy(out + ((size_t)r * (size_t)w + (size_t)c) * bpp, img + ((size_t)sr * (size_t)W + (size_t)sc) * bpp, bpp);
        }
    }
    return out;
}

/* canvas_window(zarr.open(<render>/<name>_layers.zarr/0)[:], win, rot): the render's layer stack over the window
 * (D x h x w), read chunk by chunk (zarr v2: raw or Blosc chunks, fill 0) */
static int cp_render_window(Cp *cp, const char *zdir, const long long win[4], const char *rot, uint8_t **out, long long *Dout)
{
    char p[1300];
    snprintf(p, sizeof p, "%s/.zarray", zdir);
    Pv *z = cp_read_json(cp, p);
    if (!z) return CP_ERROR;
    const Pv *shape = pv_get(z, "shape"), *chunks = pv_get(z, "chunks"), *dt = pv_get(z, "dtype"), *comp = pv_get(z, "compressor");
    const Pv *sep = pv_get(z, "dimension_separator"), *order = pv_get(z, "order"), *filters = pv_get(z, "filters"), *fill = pv_get(z, "fill_value");
    int blosc = comp && comp->kind == PV_DICT && pv_get(comp, "id") && pv_get(comp, "id")->kind == PV_STR && !strcmp(pv_get(comp, "id")->s, "blosc");
    if (!shape || shape->kind != PV_LIST || shape->n != 3 || !chunks || chunks->kind != PV_LIST || chunks->n != 3 || !dt ||
        dt->kind != PV_STR || strcmp(dt->s, "|u1") || (comp && comp->kind != PV_NONE && !blosc) || (order && order->kind == PV_STR && strcmp(order->s, "C")) ||
        (filters && filters->kind != PV_NONE) || (fill && fill->kind != PV_NONE && pv_num(fill) != 0))
        return cp_fail(cp, "%s: not a C-order uint8 zarr v2 array, raw or Blosc, fill 0", zdir);
    long long S[3], C[3];
    for (int k = 0; k < 3; k++) { S[k] = shape->items[k]->i; C[k] = chunks->items[k]->i; if (C[k] <= 0 || S[k] < 0) return cp_fail(cp, "%s: bad chunks", zdir); }
    char sp = sep && sep->kind == PV_STR && sep->s[0] ? sep->s[0] : '.';
    long long D = S[0], H = S[1], W = S[2], w = win[2] - win[0], h = win[3] - win[1];
    int rows = rot && (!strcmp(rot, "rot180") || !strcmp(rot, "flip_ud")), cols = rot && (!strcmp(rot, "rot180") || !strcmp(rot, "flip_lr"));
    /* the window on the unturned canvas */
    long long sx0 = cols ? W - 1 - win[2] : win[0], sx1 = cols ? W - 1 - win[0] : win[2];
    long long sy0 = rows ? H - 1 - win[3] : win[1], sy1 = rows ? H - 1 - win[1] : win[3];
    size_t plane = (size_t)(w > 0 ? w : 1) * (size_t)(h > 0 ? h : 1);
    uint8_t *st = calloc((size_t)(D > 0 ? D : 1) * plane, 1);
    size_t cbytes = (size_t)(C[0] * C[1] * C[2]);
    uint8_t *chunk = malloc(cbytes), *raw = NULL;
    size_t rawcap = 0;
    if (!st || !chunk) { free(st); free(chunk); return cp_fail(cp, "out of memory"); }
    long long ax0 = sx0 > 0 ? sx0 : 0, ax1 = sx1 < W ? sx1 : W, ay0 = sy0 > 0 ? sy0 : 0, ay1 = sy1 < H ? sy1 : H;
    int rc = CP_OK;
    for (long long cz = 0; cz * C[0] < D && !rc; cz++)
        for (long long cy = ay0 / C[1]; cy * C[1] < ay1 && !rc; cy++)
            for (long long cx = ax0 / C[2]; cx * C[2] < ax1 && !rc; cx++) {
                snprintf(p, sizeof p, "%s/%lld%c%lld%c%lld", zdir, cz, sp, cy, sp, cx);
                FILE *fp = fopen(p, "rb");
                if (!fp) {
                    if (cp_exists(p)) { rc = cp_fail(cp, "cannot open the render chunk %s", p); break; }
                    continue;                                                     /* missing: the fill value */
                }
                fseek(fp, 0, SEEK_END);
                long fl = ftell(fp);
                fseek(fp, 0, SEEK_SET);
                if (fl < 0) { fclose(fp); rc = cp_fail(cp, "cannot read %s", p); break; }
                if ((size_t)fl > rawcap) {
                    free(raw);
                    rawcap = (size_t)fl;
                    raw = malloc(rawcap ? rawcap : 1);
                    if (!raw) { fclose(fp); rc = cp_fail(cp, "out of memory"); break; }
                }
                size_t got = fread(raw, 1, (size_t)fl, fp);
                fclose(fp);
                const char *why = NULL;
                size_t declared = 0;
                if (got != (size_t)fl) { rc = cp_fail(cp, "short read of %s", p); break; }
                if (blosc) {
                    if (BloscLite_nbytes(raw, got, &declared) || declared != cbytes || BloscLite_decode(raw, got, chunk, cbytes, &why)) {
                        rc = cp_fail(cp, "%s: %s", p, why ? why : "not a whole Blosc chunk");
                        break;
                    }
                } else {
                    if (got != cbytes) { rc = cp_fail(cp, "%s: a raw chunk of %zu bytes, not %zu", p, got, cbytes); break; }
                    memcpy(chunk, raw, cbytes);
                }
                for (long long d = cz * C[0]; d < D && d < (cz + 1) * C[0]; d++)
                    for (long long y = cy * C[1] > ay0 ? cy * C[1] : ay0; y < (cy + 1) * C[1] && y < ay1; y++) {
                        long long r = rows ? sy1 - 1 - y : y - sy0;                 /* the window row this source row lands on */
                        const uint8_t *src = chunk + (size_t)(((d - cz * C[0]) * C[1] + (y - cy * C[1])) * C[2]);
                        uint8_t *dst = st + (size_t)d * plane + (size_t)r * (size_t)w;
                        for (long long x = cx * C[2] > ax0 ? cx * C[2] : ax0; x < (cx + 1) * C[2] && x < ax1; x++) {
                            long long c = cols ? sx1 - 1 - x : x - sx0;
                            dst[c] = src[x - cx * C[2]];
                        }
                    }
            }
    free(raw);
    free(chunk);
    if (rc) { free(st); return rc; }
    *out = st;
    *Dout = D;
    return CP_OK;
}

/* ------------------------------------------------------------------------------------------------- the job */

typedef struct CpAppendJob {
    const char *cid, *box, *sheet, *grid, *rot, *render_zarr, *ct_composite, *ink_map, *tag, *volume, *report;
    const char *mask_raster, *ct_page, *base_map, *block_dir, *block_rel, *render_rel, *area, *created, *ct_exe;
    long long win[4], ct_lo, ct_hi;
    int reverse, has_ct_window;
    long long *trim;
    size_t ntrim;
} CpAppendJob;

static int cp_append_job(Cp *cp, const char *path, CpAppendJob *job)
{
    const char *err = NULL;
    const JsonValue *j = Json_parse_file(cp->arena, path, &err);
    memset(job, 0, sizeof *job);
    if (!j) return cp_fail(cp, "cannot read the append job %s%s%s", path, err ? ": " : "", err ? err : "");
    const char *schema = cp_string(j, "schema");
    if (!schema || strcmp(schema, "closeup-append-job-v1")) return cp_fail(cp, "%s is not a closeup-append-job-v1", path);
    const char **fields[] = {&job->cid, &job->box, &job->sheet, &job->grid, &job->render_zarr, &job->ct_composite, &job->ink_map,
                             &job->tag, &job->volume, &job->report, &job->mask_raster, &job->ct_page, &job->base_map,
                             &job->block_dir, &job->block_rel, &job->render_rel, &job->area, &job->created};
    const char *names[] = {"cid", "box", "sheet", "grid", "render_zarr", "ct_composite", "ink_map", "tag", "volume", "report",
                           "mask_raster", "ct_page", "base_map", "block_dir", "block_rel", "render_rel", "area", "created_utc"};
    for (size_t k = 0; k < sizeof names / sizeof *names; k++)
        if (!(*fields[k] = cp_string(j, names[k]))) return cp_fail(cp, "%s lacks %s", path, names[k]);
    job->rot = cp_string(j, "rot");
    job->reverse = cp_truthy(Json_object_get(j, "reverse"));
    if (cp_lls(Json_object_get(j, "window"), job->win, 4)) return cp_fail(cp, "%s lacks the window", path);
    const JsonValue *cw = Json_object_get(j, "ct_window"), *trim = Json_object_get(j, "trim");
    if (cw && Json_type(cw) == JSON_OBJECT) {
        job->has_ct_window = 1;
        job->ct_exe = cp_string(cw, "exe");
        if (!job->ct_exe || cp_ll(Json_object_get(cw, "lo"), &job->ct_lo) || cp_ll(Json_object_get(cw, "hi"), &job->ct_hi))
            return cp_fail(cp, "%s: ct_window needs lo, hi and exe", path);
    }
    job->ntrim = trim ? Json_array_len(trim) : 0;
    job->trim = ARENA_ALLOC(cp->arena, (job->ntrim ? job->ntrim : 1) * 2 * sizeof *job->trim);
    for (size_t i = 0; i < job->ntrim; i++)
        if (cp_lls(Json_array_get(trim, i), job->trim + 2 * i, 2)) return cp_fail(cp, "trim must hold [row, col] cells");
    return CP_OK;
}

/* str(Path(dir) / name): the platform's separator, as Python prints the path */
static const char *cp_join(Cp *cp, const char *dir, const char *name)
{
    char buf[2400];
#ifdef _WIN32
    snprintf(buf, sizeof buf, "%s\\%s", dir, name);
#else
    snprintf(buf, sizeof buf, "%s/%s", dir, name);
#endif
    return cp_strdup(cp->arena, buf);
}

static int cp_mkdir_p(const char *path)
{
    char buf[2400];
    snprintf(buf, sizeof buf, "%s", path);
    for (char *q = buf + 1; *q; q++) {
        if (*q != '/' && *q != '\\') continue;
        if (q[-1] == ':') continue;
        char c = *q;
        *q = 0;
        if (!cp_exists(buf)) (void)ves_mkdir(buf);
        *q = c;
    }
    if (!cp_exists(buf)) (void)ves_mkdir(buf);
    return cp_exists(buf) ? 0 : -1;
}

/* os.replace with replace_retry's patience (a Windows reader may hold the target briefly) */
static int cp_replace(const char *src, const char *dst)
{
    int flushed = 0;              /* 2026-11-06 power cut: the data on the disk before the rename, or a zero-filled file */
    for (int k = 0; k < 10; k++) {
        if (!flushed) flushed = ves_flush_file(src) == 0;
#ifdef _WIN32
        if (flushed && MoveFileExA(src, dst, MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) return 0;
#else
        if (flushed && rename(src, dst) == 0) return 0;
#endif
        ves_sleep_ms(1000 + 1000 * k);
    }
    return -1;
}

static int cp_copy_file(const char *src, const char *dst)
{
    FILE *a = fopen(src, "rb"), *b = a ? fopen(dst, "wb") : NULL;
    int ok = a && b;
    char buf[1 << 16];
    size_t n;
    while (ok && (n = fread(buf, 1, sizeof buf, a)) > 0) ok = fwrite(buf, 1, n, b) == n;
    if (ok) ok = ves_flush_fp(b) == 0;                    /* 2026-11-06: a copy is on the disk when it returns */
    if (a) fclose(a);
    if (b && fclose(b)) ok = 0;
    return ok ? 0 : -1;
}

/* add_sidecar: <raster>.closeups.json lists this close-up's block (its earlier entry dropped) at the end */
static int cp_add_sidecar(Cp *cp, const char *raster, const char *cid, long long col0, const char *block_rel)
{
    Arena_T a = cp->arena;
    char side[2400];
    snprintf(side, sizeof side, "%s.closeups.json", raster);
    Pv *sd = NULL;
    if (cp_exists(side)) {
        if (!(sd = cp_read_json(cp, side))) return CP_ERROR;
    } else {
        sd = pv_dict(a);
        pv_set(a, sd, "schema", pv_str(a, "closeup-appended-columns-v1"));
        pv_set(a, sd, "blocks", pv_list(a));
    }
    const Pv *old = pv_get(sd, "blocks");
    if (!old || old->kind != PV_LIST) return cp_fail(cp, "%s: no blocks list", side);
    Pv *blocks = pv_list(a);
    for (size_t i = 0; i < old->n; i++) {
        const Pv *id = pv_get(old->items[i], "id");
        if (!(id && id->kind == PV_STR && !strcmp(id->s, cid))) pv_append(a, blocks, old->items[i]);
    }
    Pv *b = pv_dict(a);
    pv_set(a, b, "id", pv_str(a, cid));
    pv_set(a, b, "col0", pv_int(a, col0));
    pv_set(a, b, "path", pv_str(a, block_rel));
    pv_append(a, blocks, b);
    pv_set(a, sd, "blocks", blocks);
    return cp_write_json(cp, side, sd);
}

/* write_chunks: the window stack st (D, h, w) as whole-depth CHUNK px chunk files from column P (a chunk boundary) and
 * row 0, zero past the window; each written to <key>.partial and moved in place */
static int cp_write_chunks(Cp *cp, const char *zdir, const Pv *za, const uint8_t *st, long long D, long long h, long long w,
                           long long P, long long *count)
{
    const Pv *comp = pv_get(za, "compressor"), *chunks = pv_get(za, "chunks"), *sep = pv_get(za, "dimension_separator");
    int ok = (!comp || comp->kind == PV_NONE) && chunks && chunks->kind == PV_LIST && chunks->n == 3 &&
             pv_num(chunks->items[0]) == (double)D && pv_num(chunks->items[1]) == 128 && pv_num(chunks->items[2]) == 128;
    if (!ok) {
        char msg[1400];
        snprintf(msg, sizeof msg, "%s: not an uncompressed whole-depth 128 px chunked volume", zdir);
        return cp_refuse(cp, msg);
    }
    if (P % 128) return cp_fail(cp, "a window starts on a chunk boundary");
    char sp = sep && sep->kind == PV_STR && sep->s[0] ? sep->s[0] : '.';
    size_t cb = (size_t)D * 128 * 128;
    uint8_t *ch = malloc(cb);
    if (!ch) return cp_fail(cp, "out of memory");
    long long n = 0;
    int rc = CP_OK;
    for (long long j = 0; j < (h + 127) / 128 && !rc; j++)
        for (long long i = P / 128; i < (P + w + 127) / 128 && !rc; i++) {
            memset(ch, 0, cb);
            long long c0 = i * 128 - P, r0 = j * 128, c1 = c0 + 128 < w ? c0 + 128 : w, r1 = r0 + 128 < h ? r0 + 128 : h;
            for (long long d = 0; d < D; d++)
                for (long long r = r0; r < r1; r++)
                    memcpy(ch + (size_t)((d * 128 + (r - r0)) * 128), st + ((size_t)d * (size_t)h + (size_t)r) * (size_t)w + (size_t)c0,
                           (size_t)(c1 - c0));
            char key[1400], tmp[1500];
            snprintf(key, sizeof key, "%s/0%c%lld%c%lld", zdir, sp, j, sp, i);
            snprintf(tmp, sizeof tmp, "%s.partial", key);
            FILE *fp = fopen(tmp, "wb");
            if (!fp || fwrite(ch, 1, cb, fp) != cb) { if (fp) fclose(fp); rc = cp_fail(cp, "cannot write %s", tmp); break; }
            if (fclose(fp) || cp_replace(tmp, key)) { rc = cp_fail(cp, "cannot place %s", key); break; }
            n++;
        }
    free(ch);
    *count = n;
    return rc;
}

/* put_ct: the window's CT block as the sheet's CT page shows CT -- raw, or through the sheet's contrast window by its
 * own sheet_layers (--canvas-to-sheet on an identity ledger, --stretch-values lo hi); [lo, hi] or None */
static int cp_put_ct(Cp *cp, const CpAppendJob *job, long long P, const uint8_t *ct, const uint8_t *mask, long long h, long long w,
                     Pv **cw_out, const char **ct_file)
{
    Arena_T a = cp->arena;
    char name[400];
    snprintf(name, sizeof name, "%s_%lld_ct.tif", job->cid, P);
    const char *out = cp_join(cp, job->block_dir, name);
    snprintf(name, sizeof name, "%s_%lld_ct_raw.tif", job->cid, P);
    const char *raw = cp_join(cp, job->block_dir, name);
    snprintf(name, sizeof name, "%s_%lld_ct_mask.tif", job->cid, P);
    const char *msk = cp_join(cp, job->block_dir, name);
    *ct_file = out;
    *cw_out = pv_none(a);
    if (TiffIO_save(raw, ct, 1, (int)h, (int)w)) return cp_fail(cp, "cannot write %s", raw);
    if (!job->has_ct_window) return cp_copy_file(raw, out) ? cp_fail(cp, "cannot copy %s", raw) : CP_OK;
    if (TiffIO_save(msk, mask, 1, (int)h, (int)w)) return cp_fail(cp, "cannot write %s", msk);
    /* window_ct */
    snprintf(name, sizeof name, "%s_%lld_ct_identity_ledger.json", job->cid, P);
    const char *led = cp_join(cp, job->block_dir, name);
    Pv *L = pv_dict(a), *ng = pv_dict(a), *sg = pv_dict(a);
    long long hw[2] = {h, w};
    pv_set(a, ng, "shape_hw", pv_ints(a, hw, 2));
    pv_set(a, sg, "shape_hw", pv_ints(a, hw, 2));
    pv_set(a, L, "schema", pv_str(a, "closeup-ct-window-identity-v1"));
    pv_set(a, L, "node_grid", ng);
    pv_set(a, L, "sheet_grid", sg);
    pv_set(a, L, "pieces", pv_list(a));
    pv_set(a, L, "canvas_ct_mask", pv_str(a, msk));
    if (cp_write_json(cp, led, L)) return CP_ERROR;
    snprintf(name, sizeof name, "%s_%lld_ct.tif.partial.tif", job->cid, P);
    const char *part = cp_join(cp, job->block_dir, name);
    char lo[32], hi[32], logp[2400];
    snprintf(lo, sizeof lo, "%lld", job->ct_lo);
    snprintf(hi, sizeof hi, "%lld", job->ct_hi);
    snprintf(logp, sizeof logp, "%s.%d.log", part, ves_getpid());
    const char *argv[] = {job->ct_exe, "--canvas-to-sheet", led, raw, part, "--stretch-values", lo, hi, NULL};
    int run = ves_run_subprocess_logged(job->ct_exe, argv, 0, logp);
    if (run || !cp_exists(part)) {
        char tail[401] = "";
        FILE *fp = fopen(logp, "rb");
        if (fp) {
            fseek(fp, 0, SEEK_END);
            long n = ftell(fp);
            fseek(fp, n > 400 ? n - 400 : 0, SEEK_SET);
            size_t got = fread(tail, 1, 400, fp);
            tail[got] = 0;
            fclose(fp);
        }
        remove(logp);
        char msg[600];
        snprintf(msg, sizeof msg, "sheet_layers --canvas-to-sheet --stretch-values exit %d: %s", run ? 1 : 0, tail);
        return cp_refuse(cp, msg);
    }
    remove(logp);
    if (cp_replace(part, out)) return cp_fail(cp, "cannot place %s", out);
    snprintf(name, sizeof name, "%s_%lld_ct_window.json", job->cid, P);
    Pv *rec = pv_dict(a);
    pv_set(a, rec, "lo", pv_int(a, job->ct_lo));
    pv_set(a, rec, "hi", pv_int(a, job->ct_hi));
    pv_set(a, rec, "sheet_layers", pv_str(a, job->ct_exe));
    pv_set(a, rec, "raw", pv_str(a, raw));
    pv_set(a, rec, "mask", pv_str(a, msk));
    pv_set(a, rec, "created_utc", pv_str(a, job->created));
    if (cp_write_json(cp, cp_join(cp, job->block_dir, name), rec)) return CP_ERROR;
    Pv *cw = pv_list(a);
    pv_append(a, cw, pv_int(a, job->ct_lo));
    pv_append(a, cw, pv_int(a, job->ct_hi));
    *cw_out = cw;
    return CP_OK;
}

/* closeup_splice.append_block, inside the caller's closeups.lock */
static int cp_append(Cp *cp, const CpAppendJob *job, CpCanvas *cv, long long *a0_out, long long *p_out, int *reused)
{
    Arena_T a = cp->arena;
    const long long *win = job->win;
    long long w = win[2] - win[0], h = win[3] - win[1], x0 = win[0], y0 = win[1];
    double t0 = ves_clock_sec();
    *reused = 0;
    /* the window's stack, mask, CT and map (before the lock in Python) */
    uint8_t *st = NULL, *ct = NULL, *mp = NULL, *ctimg = NULL, *mpimg = NULL, *mask = NULL;
    long long D = 0, ch_ = 0, cw_ = 0, mh = 0, mw = 0;
    int ctb = 0, mpb = 0, rc = CP_OK;
    if (cp_render_window(cp, job->render_zarr, win, job->rot, &st, &D)) return CP_ERROR;
    size_t plane = (size_t)(w > 0 ? w : 1) * (size_t)(h > 0 ? h : 1);
    if (job->reverse)
        for (long long d = 0; d < D / 2; d++)
            for (size_t i = 0; i < plane; i++) {
                uint8_t t = st[(size_t)d * plane + i];
                st[(size_t)d * plane + i] = st[(size_t)(D - 1 - d) * plane + i];
                st[(size_t)(D - 1 - d) * plane + i] = t;
            }
    mask = calloc(plane, 1);
    if (!mask) { free(st); return cp_fail(cp, "out of memory"); }
    for (long long r = 0; r < h; r++)
        for (long long c = 0; c < w; c++) {
            long long R = y0 + r, Cc = x0 + c;
            if (R < 0 || Cc < 0 || R >= cv->H - 1 || Cc >= cv->W - 1 || !cp_cell_ok(cv, R, Cc)) continue;
            int any = 0;
            for (long long d = 0; d < D && !any; d++) any = st[(size_t)d * plane + (size_t)(r * w + c)] != 0;
            mask[(size_t)(r * w + c)] = any ? 255 : 0;
        }
    if (cp_tif_image(cp, job->ct_composite, &ctb, &ch_, &cw_, &ctimg) || cp_tif_image(cp, job->ink_map, &mpb, &mh, &mw, &mpimg)) { rc = CP_ERROR; goto done; }
    if (ctb != 1 || mpb != 1) { rc = cp_fail(cp, "the close-up's CT composite and ink map must be 8-bit"); goto done; }
    ct = cp_turned_window(ctimg, 1, ch_, cw_, win, job->rot);
    mp = cp_turned_window(mpimg, 1, mh, mw, win, job->rot);
    free(ctimg); ctimg = NULL;
    free(mpimg); mpimg = NULL;
    if (!ct || !mp) { rc = cp_fail(cp, "out of memory"); goto done; }
    for (size_t i = 0; i < plane; i++) if (!mask[i]) mp[i] = 0;
    if (cp_mkdir_p(job->block_dir)) { rc = cp_fail(cp, "cannot create %s", job->block_dir); goto done; }
    fprintf(stderr, "[closeup append] window stack %lld x %lld x %lld, mask, CT and map read, %.1f s\n", D, h, w, ves_clock_sec() - t0);
    /* inside the lock */
    {
        char p[2400], num[64];
        snprintf(p, sizeof p, "%s/.zarray", job->volume);
        Pv *za = cp_read_json(cp, p), *rep = za ? cp_read_json(cp, job->report) : NULL;
        if (!za || !rep) { rc = CP_ERROR; goto done; }
        Pv *blocks = pv_get(rep, "blocks"), *shape = pv_get(za, "shape");
        if (!blocks || blocks->kind != PV_LIST || !blocks->n || !shape || shape->kind != PV_LIST || shape->n != 3) {
            rc = cp_fail(cp, "%s or %s lacks its blocks or shape", job->report, p);
            goto done;
        }
        const Pv *done_b = NULL;
        for (size_t i = 0; i < blocks->n; i++) {
            const Pv *b = blocks->items[i], *cl = pv_get(b, "closeup"), *wc = pv_get(b, "window_canvas"), *ar = pv_get(b, "area");
            int same = cl && cl->kind == PV_STR && !strcmp(cl->s, job->cid) && wc && wc->kind == PV_LIST && wc->n == 4;
            for (int k = 0; same && k < 4; k++) same = pv_num(wc->items[k]) == (double)win[k];
            same = same && (ar ? ar->kind == PV_STR && !strcmp(ar->s, job->area) : !strcmp(job->cid, job->area));
            if (same) done_b = b;
        }
        if (done_b) {
            CpBuf b = {0};
            cb_printf(&b, "%s: its window is already appended to %s (block [", job->cid, job->box);
            pv_emit(&b, pv_get(done_b, "col0"), 0);
            cb_puts(&b, ", ");
            pv_emit(&b, pv_get(done_b, "col1"), 0);
            cb_puts(&b, ")); reused");
            if (b.p && !b.bad) cp_log(cp, b.p);
            free(b.p);
            *a0_out = (long long)pv_num(pv_get(done_b, "col0"));
            *p_out = (long long)pv_num(pv_get(done_b, "col1")) - w;
            *reused = 1;
            goto done;
        }
        long long A0 = shape->items[2]->i;
        const Pv *lastc = pv_get(blocks->items[blocks->n - 1], "col1");
        if ((long long)pv_num(lastc) != A0) {
            CpBuf b = {0};
            cb_printf(&b, "%s: its volume (%lld columns) and report (", job->box, A0);
            pv_emit(&b, lastc, 0);
            cb_puts(&b, ") disagree");
            rc = cp_refuse(cp, b.p && !b.bad ? b.p : "the volume and report disagree");
            free(b.p);
            goto done;
        }
        if (D != shape->items[0]->i) {
            CpBuf b = {0};
            cb_printf(&b, "%s: a (%lld, %lld, %lld) window does not fit the volume ", job->box, D, h, w);
            pv_emit(&b, shape, 0);
            rc = cp_refuse(cp, b.p && !b.bad ? b.p : "the window does not fit the volume");
            free(b.p);
            goto done;
        }
        if (h > shape->items[1]->i) {
            char line[512];
            snprintf(line, sizeof line, "%s: the sheet volume grows from %lld to %lld rows for this window", job->cid, shape->items[1]->i, h);
            cp_log(cp, line);
            shape->items[1] = pv_int(a, h);
        }
        long long P = (A0 + 127) / 128 * 128;
        char name[400];
        const char *mask_file, *map_file, *ct_file = NULL;
        snprintf(name, sizeof name, "%s_%lld_mask.tif", job->cid, P);
        mask_file = cp_join(cp, job->block_dir, name);
        snprintf(name, sizeof name, "%s_%lld_%s.tif", job->cid, P, job->tag);
        map_file = cp_join(cp, job->block_dir, name);
        if (TiffIO_save_deflate(mask_file, mask, 1, (int)h, (int)w) || TiffIO_save_deflate(map_file, mp, 1, (int)h, (int)w)) {
            rc = cp_fail(cp, "cannot write the window's mask or map block");
            goto done;
        }
        Pv *ct_window = NULL;
        if ((rc = cp_put_ct(cp, job, P, ct, mask, h, w, &ct_window, &ct_file)) != CP_OK) goto done;
        long long nch = 0;
        if ((rc = cp_write_chunks(cp, job->volume, za, st, D, h, w, P, &nch)) != CP_OK) goto done;
        const char *rasters[3] = {job->mask_raster, job->ct_page, job->base_map}, *files[3] = {mask_file, ct_file, map_file};
        for (int k = 0; k < 3; k++) {
            const char *base = files[k] + strlen(job->block_dir) + 1;
            snprintf(p, sizeof p, "%s/%s", job->block_rel, base);
            if (cp_add_sidecar(cp, rasters[k], job->cid, P, p)) { rc = CP_ERROR; goto done; }
        }
        /* the tifxyz block: node grid = the window's cells + 1, -1 = no surface; columns [A0, P) empty */
        long long off = P - A0, GH = h + 1, GW = off + w + 1;
        snprintf(name, sizeof name, "%s_%lld_tifxyz", job->cid, P);
        const char *seg = cp_join(cp, job->block_dir, name);
        if (cp_mkdir_p(seg)) { rc = cp_fail(cp, "cannot create %s", seg); goto done; }
        float *g = malloc((size_t)GH * (size_t)GW * sizeof *g);
        uint8_t *nm = calloc((size_t)GH * (size_t)GW, 1);
        if (!g || !nm) { free(g); free(nm); rc = cp_fail(cp, "out of memory"); goto done; }
        for (int ai = 0; ai < 3 && !rc; ai++) {
            for (size_t i = 0; i < (size_t)GH * (size_t)GW; i++) g[i] = -1.0f;
            for (long long r = 0; r < GH; r++)
                for (long long c = 0; c < w + 1; c++) {
                    long long R = y0 + r, Cc = x0 + c;
                    if (R < 0 || Cc < 0 || R >= cv->H || Cc >= cv->W) continue;
                    size_t at = (size_t)R * (size_t)cv->W + (size_t)Cc;
                    g[(size_t)r * (size_t)GW + (size_t)(off + c)] = cv->ok[at] ? cv->X[3 * at + (size_t)ai] : -1.0f;
                    if (!ai) nm[(size_t)r * (size_t)GW + (size_t)(off + c)] = cv->ok[at] ? 255 : 0;
                }
            snprintf(name, sizeof name, "%c.tif", "xyz"[ai]);
            if (TiffIO_save_float2d(cp_join(cp, seg, name), g, (int)GW, (int)GH)) rc = cp_fail(cp, "cannot write %s in %s", name, seg);
        }
        if (!rc && TiffIO_save(cp_join(cp, seg, "mask.tif"), nm, 1, (int)GH, (int)GW)) rc = cp_fail(cp, "cannot write mask.tif in %s", seg);
        free(g);
        free(nm);
        if (rc) goto done;
        Pv *meta = pv_dict(a), *scl = pv_list(a);
        snprintf(name, sizeof name, "%s_tifxyz", job->cid);
        pv_set(a, meta, "type", pv_str(a, "seg"));
        pv_set(a, meta, "uuid", pv_str(a, name));
        pv_set(a, meta, "format", pv_str(a, "tifxyz"));
        pv_append(a, scl, pv_float(a, 1.0));
        pv_append(a, scl, pv_float(a, 1.0));
        pv_set(a, meta, "scale", scl);
        pv_set(a, meta, "source", pv_str(a, "closeup_splice.py (a window of the close-up tifxyz)"));
        if (cp_write_json(cp, cp_join(cp, seg, "meta.json"), meta)) { rc = CP_ERROR; goto done; }
        long long npx = 0;
        for (size_t i = 0; i < plane; i++) npx += mask[i] > 0;
        int flip = job->rot && (!strcmp(job->rot, "flip_lr") || !strcmp(job->rot, "flip_ud"));
        Pv *L = pv_dict(a), *wd = pv_dict(a), *ng = pv_dict(a), *pf = pv_list(a), *pcs = pv_list(a);
        snprintf(name, sizeof name, "%s_%lld_tifxyz_ledger.json", job->cid, P);
        const char *led = cp_join(cp, job->block_dir, name);
        long long full[2] = {shape->items[1]->i, P + w}, org[2] = {A0, 0}, ghw[2] = {GH, GW};
        long long piece[7] = {off + 1, off + w, 1, h, npx, 0, 0};
        pv_set(a, L, "schema", pv_str(a, "sheet-tifxyz-ledger-v1"));
        pv_set(a, L, "segment", pv_str(a, seg));
        snprintf(num, sizeof num, "%s_tifxyz", job->cid);
        pv_set(a, L, "uuid", pv_str(a, num));
        pv_set(a, L, "closeup", pv_str(a, job->cid));
        pv_set(a, wd, "col0", pv_int(a, A0));
        pv_set(a, wd, "col1", pv_int(a, P + w));
        pv_set(a, wd, "full_sheet_shape_hw", pv_ints(a, full, 2));
        pv_set(a, wd, "rule", pv_str(a, "sheet column c of this export = column col0 + c of the full sheet grid"));
        pv_set(a, L, "window", wd);
        pv_set(a, ng, "origin_uv", pv_ints(a, org, 2));
        pv_set(a, ng, "shape_hw", pv_ints(a, ghw, 2));
        snprintf(p, sizeof p, "node (r, c) = close-up node (%lld + r, %lld + c - %lld)", y0, x0, off);
        pv_set(a, ng, "node_rule", pv_str(a, p));
        pv_set(a, L, "node_grid", ng);
        const char *fields[7] = {"col0", "col1", "row0", "row1", "px_team", "px_mirror", "reflected"};
        for (int k = 0; k < 7; k++) pv_append(a, pf, pv_str(a, fields[k]));
        pv_set(a, L, "piece_fields", pf);
        pv_append(a, pcs, pv_ints(a, piece, 7));
        pv_set(a, L, "pieces", pcs);
        pv_set(a, L, "window_canvas", pv_ints(a, win, 4));
        pv_set(a, L, "render", pv_str(a, job->render_rel));
        pv_set(a, L, "layers_reversed", pv_bool(a, (job->reverse != 0) != flip));
        pv_set(a, L, "rot180", pv_bool(a, job->rot && !strcmp(job->rot, "rot180")));
        pv_set(a, L, "flip", flip ? pv_str(a, job->rot) : pv_none(a));
        pv_set(a, L, "render_layers_reversed", pv_bool(a, job->reverse != 0));
        pv_set(a, L, "ct_window", ct_window);
        if (cp_write_json(cp, led, L)) { rc = CP_ERROR; goto done; }
        Pv *nb = pv_dict(a);
        snprintf(num, sizeof num, "cu:%s", job->cid);
        pv_set(a, nb, "k", pv_str(a, num));
        pv_set(a, nb, "col0", pv_int(a, A0));
        pv_set(a, nb, "col1", pv_int(a, P + w));
        pv_set(a, nb, "ledger", pv_str(a, led));
        pv_set(a, nb, "closeup", pv_str(a, job->cid));
        pv_set(a, nb, "window_canvas", pv_ints(a, win, 4));
        pv_set(a, nb, "area", pv_str(a, job->area));
        pv_append(a, blocks, nb);
        Pv *grid = pv_get(rep, "grid");
        if (grid && grid->kind == PV_DICT) pv_set(a, grid, "shape_hw", pv_ints(a, full, 2));
        shape->items[2] = pv_int(a, P + w);
        snprintf(p, sizeof p, "%s/.zarray", job->volume);
        if (cp_write_json(cp, p, za) || cp_write_json(cp, job->report, rep)) { rc = CP_ERROR; goto done; }
        CpBuf b = {0};
        cb_printf(&b, "%s: window ", job->cid);
        pv_emit(&b, pv_ints(a, win, 4), 0);
        cb_printf(&b, " appended to %s at columns [%lld, %lld) (%lld chunk files; block [%lld, %lld))", job->box, P, P + w, nch, A0, P + w);
        if (b.p && !b.bad) cp_log(cp, b.p);
        free(b.p);
        *a0_out = A0;
        *p_out = P;
        fprintf(stderr, "[closeup append] %lld chunk files, blocks and the report written, %.1f s\n", nch, ves_clock_sec() - t0);
    }
done:
    free(st); free(ct); free(mp); free(ctimg); free(mpimg); free(mask);
    return rc;
}

int CloseupPlace_append(const char *job_path)
{
    Cp cp;
    memset(&cp, 0, sizeof cp);
    cp.arena = Arena_new();
    cp.log = pv_list(cp.arena);
    CpAppendJob job;
    CpCanvas cv;
    memset(&cv, 0, sizeof cv);
    long long a0 = 0, p = 0;
    int reused = 0;
    double t0 = ves_clock_sec();
    int rc = cp_append_job(&cp, job_path, &job);
    if (!rc) rc = cp_canvas_load(&cp, job.grid, &cv);
    if (!rc) {
        if (job.rot) cp_canvas_turn(&cv, job.rot);
        cp_apply_trim(&cv, job.trim, job.ntrim);
        rc = cp_append(&cp, &job, &cv, &a0, &p, &reused);
    }
    CpBuf out = {0};
    const char *status = rc == CP_OK ? (reused ? "reused" : "appended") : rc == CP_REFUSED ? "refused" : "error";
    cb_printf(&out, "{\"schema\": \"closeup-append-v1\", \"status\": \"%s\", ", status);
    if (rc == CP_OK) cb_printf(&out, "\"a0\": %lld, \"p\": %lld, ", a0, p);
    else if (rc == CP_REFUSED) { cb_puts(&out, "\"refusal\": "); pv_quote(&out, cp.refusal, 1); cb_puts(&out, ", "); }
    else { cb_puts(&out, "\"error\": "); pv_quote(&out, cp.error[0] ? cp.error : "unknown failure", 1); cb_puts(&out, ", "); }
    cb_puts(&out, "\"log\": ");
    pv_emit(&out, cp.log, 1);
    cb_printf(&out, ", \"seconds\": %.3f}\n", ves_clock_sec() - t0);
    if (!out.bad && out.p) fputs(out.p, stdout);
    fflush(stdout);
    if (rc) fprintf(stderr, "closeup append: %s\n", rc == CP_REFUSED ? cp.refusal : cp.error[0] ? cp.error : "unknown failure");
    free(out.p);
    Arena_dispose(&cp.arena);
    return rc == CP_ERROR || out.bad ? 1 : 0;
}
