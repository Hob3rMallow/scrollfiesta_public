/* The close-up accept's blit (closeup_place.c; 2026-10-28): closeup_splice.blit_line -- a strip's pack as a rebuild
 * with the patch would leave it, written in place: the cleared rects (the dropped pieces', the patch's) and the patch's
 * window in stack.npy (blit_stack), valid.png, sheet_ct.tif, the maps and ft_maps and base_prob.npy, and region.json
 * with the new fragments. Python computes the fragments (readerv2_annotate.apply_patches) and the cleared rects
 * (removed_rects) and keeps blit_line's line-growth refusals. The pack writers are annotator_pack's (the native pack
 * builder), so a pack the builder wrote and one the accept rewrote are written alike.
 * sheet_strip --closeup-blit <job.json>:
 *   {"schema": "closeup-blit-v1", "status": "blitted", "result": {"patch_rect", "gone", "maps", "surface_px"}}
 *   {"schema": "closeup-blit-v1", "status": "unsupported", "why"}   (checked before any write: the caller blits in Python)
 *   {"schema": "closeup-blit-v1", "status": "error", "error"} */
#include "annotator_pack.h"

/* ------------------------------------------------------------------------------------------- small helpers */

/* the .tif files of a directory, sorted (Path.glob('*.tif'); case-insensitive on Windows as pathlib is) */
/* sorted() of Path objects: on Windows they compare lowercased (pathlib's case-folded parts), elsewhere as is */
static int cp_name_cmp(const char *x, const char *y)
{
#ifdef _WIN32
    for (;; x++, y++) {
        int cx = tolower((unsigned char)*x), cy = tolower((unsigned char)*y);
        if (cx != cy || !cx) return cx - cy;
    }
#else
    return strcmp(x, y);
#endif
}

static int cp_list_tifs(Arena_T a, const char *dir, char ***out, size_t *n)
{
    size_t cap = 16, k = 0;
    char **v = ARENA_ALLOC(a, cap * sizeof *v);
#ifdef _WIN32
    char pat[2400];
    WIN32_FIND_DATAA fd;
    snprintf(pat, sizeof pat, "%s\\*.tif", dir);
    HANDLE h = FindFirstFileA(pat, &fd);
    if (h != INVALID_HANDLE_VALUE) {
        do {
            size_t l = strlen(fd.cFileName);
            /* glob('*.tif') on Windows: the suffix case-insensitive, and never a '.tiff' that FindFirstFile's 8.3
             * short names let "*.tif" match */
            if ((fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) || l < 4 || _stricmp(fd.cFileName + l - 4, ".tif")) continue;
            if (k == cap) { char **w = ARENA_ALLOC(a, 2 * cap * sizeof *w); memcpy(w, v, k * sizeof *v); v = w; cap *= 2; }
            v[k++] = cp_strdup(a, fd.cFileName);
        } while (FindNextFileA(h, &fd));
        FindClose(h);
    }
#else
    DIR *d = opendir(dir);
    struct dirent *e;
    while (d && (e = readdir(d)) != NULL) {
        size_t l = strlen(e->d_name);
        if (l < 4 || strcmp(e->d_name + l - 4, ".tif")) continue;
        if (k == cap) { char **w = ARENA_ALLOC(a, 2 * cap * sizeof *w); memcpy(w, v, k * sizeof *v); v = w; cap *= 2; }
        v[k++] = cp_strdup(a, e->d_name);
    }
    if (d) closedir(d);
#endif
    for (size_t i = 1; i < k; i++)                                  /* insertion sort: a handful of maps */
        for (size_t j = i; j > 0 && cp_name_cmp(v[j - 1], v[j]) > 0; j--) { char *t = v[j]; v[j] = v[j - 1]; v[j - 1] = t; }
    *out = v;
    *n = k;
    return 0;
}

static int cp_seek64(FILE *fp, long long off)
{
#ifdef _WIN32
    return _fseeki64(fp, off, SEEK_SET);
#else
    return fseeko(fp, (off_t)off, SEEK_SET);
#endif
}

/* the one-sample 8-bit TIFF a pack holds (maps, sheet_ct): 1 when it is, 0 when not, -1 when it cannot be read */
static int cp_tif_is_u8(const char *path)
{
    TIFF *t = TIFFOpen(path, "r");
    if (!t) return -1;
    uint16_t bps = 8, spp = 1, fmt = SAMPLEFORMAT_UINT;
    TIFFGetFieldDefaulted(t, TIFFTAG_BITSPERSAMPLE, &bps);
    TIFFGetFieldDefaulted(t, TIFFTAG_SAMPLESPERPIXEL, &spp);
    TIFFGetFieldDefaulted(t, TIFFTAG_SAMPLEFORMAT, &fmt);
    int dirs = TIFFReadDirectory(t);
    TIFFClose(t);
    return bps == 8 && spp == 1 && fmt == SAMPLEFORMAT_UINT && !dirs;
}

/* the dimensions of an 8-bit one-page map, without reading it */
static int cp_tif_dims(const char *path, long long *h, long long *w)
{
    if (cp_tif_is_u8(path) != 1) return -1;
    TIFF *t = TIFFOpen(path, "r");
    if (!t) return -1;
    uint32_t tw = 0, th = 0;
    TIFFGetField(t, TIFFTAG_IMAGEWIDTH, &tw);
    TIFFGetField(t, TIFFTAG_IMAGELENGTH, &th);
    TIFFClose(t);
    *h = th;
    *w = tw;
    return 0;
}

/* Path.is_file() */
static int cp_is_file(const char *p)
{
#ifdef _WIN32
    DWORD at = GetFileAttributesA(p);
    return at != INVALID_FILE_ATTRIBUTES && !(at & FILE_ATTRIBUTE_DIRECTORY);
#else
    struct stat st;
    return stat(p, &st) == 0 && S_ISREG(st.st_mode);
#endif
}

/* closeup_splice.is_reverse_id: the catalogue id of a layer-reversed control, any checkpoint's */
static int cp_is_reverse_id(const char *id)
{
    return id && (!strcmp(id, "rv2_reverse_local") || !strcmp(id, "rv2_reverse") || !strncmp(id, "base_reverse_", 13));
}

static const char *cp_base_name(const char *p)
{
    const char *s = strrchr(p, '/'), *b = strrchr(p, '\\');
    if (b && (!s || b > s)) s = b;
    return s ? s + 1 : p;
}

/* a[..., y0:y1, x0:x1] = 0 for each rect, numpy's slicing (negative bounds count from the end, then clipped) */
static long long cp_py_index(long long i, long long n)
{
    if (i < 0) i += n;
    return i < 0 ? 0 : i > n ? n : i;
}

static void cp_clear_rects(uint8_t *img, long long H, long long W, const long long *rects, size_t nr)
{
    for (size_t k = 0; k < nr; k++) {
        long long x0 = cp_py_index(rects[4 * k], W), y0 = cp_py_index(rects[4 * k + 1], H);
        long long x1 = cp_py_index(rects[4 * k + 2], W), y1 = cp_py_index(rects[4 * k + 3], H);
        for (long long r = y0; r < y1; r++) if (x1 > x0) memset(img + (size_t)r * (size_t)W + (size_t)x0, 0, (size_t)(x1 - x0));
    }
}

/* FT.apply: a source block (rows, cols) as the crop sees it -- mirrored left-right when flip, then turned rot degrees
 * clockwise; out is (cols, rows) for 90 and 270 */
static void cp_ft_apply(const uint8_t *in, long long h, long long w, int rot, int flip, uint8_t *out)
{
    long long oh = rot == 90 || rot == 270 ? w : h, ow = rot == 90 || rot == 270 ? h : w;
    for (long long y = 0; y < oh; y++)
        for (long long x = 0; x < ow; x++) {
            long long u, v;                                 /* fragment_turn.crop_to_source_local */
            if (rot == 0) { u = x; v = y; }
            else if (rot == 90) { u = y; v = h - 1 - x; }
            else if (rot == 180) { u = w - 1 - x; v = h - 1 - y; }
            else { u = w - 1 - y; v = x; }
            if (flip) u = w - 1 - u;
            out[(size_t)y * (size_t)ow + (size_t)x] = in[(size_t)v * (size_t)w + (size_t)u];
        }
}

/* row y of cp_ft_apply(in) -- the turned block one row at a time, so a whole-line patch's layers are never held
 * twice (2026-10-31: the A/B 27421 ran out of memory on a 42,898 x 6,782 patch holding the window and its turn) */
static void cp_ft_row(const uint8_t *in, long long h, long long w, int rot, int flip, long long y, uint8_t *out)
{
    long long ow = rot == 90 || rot == 270 ? h : w;
    if (rot == 0 && !flip) { memcpy(out, in + (size_t)y * (size_t)w, (size_t)w); return; }
    for (long long x = 0; x < ow; x++) {
        long long u, v;
        if (rot == 0) { u = x; v = y; }
        else if (rot == 90) { u = y; v = h - 1 - x; }
        else if (rot == 180) { u = w - 1 - x; v = h - 1 - y; }
        else { u = w - 1 - y; v = x; }
        if (flip) u = w - 1 - u;
        out[x] = in[(size_t)v * (size_t)w + (size_t)u];
    }
}

/* block_window: window_of(the close-up's appended block of a sheet raster, [s0 - col0, t0, s1 - col0, t1]), fill 0 */
static int cp_block_window(Cp *cp, const char *root, const char *raster, const char *cid, const long long src[4], uint8_t **out)
{
    char side[2400], blk[2400];
    snprintf(side, sizeof side, "%s.closeups.json", raster);
    Pv *sd = cp_read_json(cp, side);
    const Pv *blocks = sd ? pv_get(sd, "blocks") : NULL, *b = NULL;
    for (size_t i = 0; blocks && blocks->kind == PV_LIST && i < blocks->n && !b; i++) {
        const Pv *id = pv_get(blocks->items[i], "id");
        if (id && id->kind == PV_STR && !strcmp(id->s, cid)) b = blocks->items[i];
    }
    const Pv *path = b ? pv_get(b, "path") : NULL;
    if (!b || !path || path->kind != PV_STR) return cp_fail(cp, "%s: no block of %s", side, cid);
    long long col0 = (long long)pv_num(pv_get(b, "col0"));
    if (path->s[0] && (path->s[1] == ':' || path->s[0] == '/' || path->s[0] == '\\')) snprintf(blk, sizeof blk, "%s", path->s);
    else snprintf(blk, sizeof blk, "%s/%s", root, path->s);
    int bytes = 0;
    long long H = 0, W = 0;
    uint8_t *img = NULL;
    if (cp_tif_image(cp, blk, &bytes, &H, &W, &img)) return CP_ERROR;
    if (bytes != 1) { free(img); return cp_fail(cp, "%s: not an 8-bit block", blk); }
    long long win[4] = {src[0] - col0, src[1], src[2] - col0, src[3]};
    *out = cp_turned_window(img, 1, H, W, win, NULL);
    free(img);
    return *out ? CP_OK : cp_fail(cp, "out of memory");
}

/* numpy's float32 -> float16 (round half to even; overflow to inf; NaN kept) */
static uint16_t cp_half(float f)
{
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u, e = (x >> 23) & 0xFFu, m = x & 0x7FFFFFu;
    if (e == 0xFF) return (uint16_t)(sign | 0x7C00u | (m ? 0x0200u | (m >> 13) : 0));
    int ex = (int)e - 127 + 15;
    if (ex >= 31) return (uint16_t)(sign | 0x7C00u);
    if (ex <= 0) {                                          /* subnormal or zero */
        if (ex < -10) return (uint16_t)sign;
        m |= 0x800000u;
        int shift = 14 - ex;
        uint32_t hm = m >> shift, rem = m & ((1u << shift) - 1u), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (hm & 1u))) hm++;
        return (uint16_t)(sign | hm);
    }
    uint32_t hm = m >> 13, rem = m & 0x1FFFu;
    uint32_t h = sign | ((uint32_t)ex << 10) | hm;
    if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u))) h++;   /* a carry into the exponent is the right result */
    return (uint16_t)h;
}

static float cp_from_half(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu, x;
    if (e == 0) {
        if (!m) x = sign;
        else {                                              /* subnormal: normalize */
            int k = -1;
            while (!(m & 0x400u)) { m <<= 1; k--; }
            m &= 0x3FFu;
            x = sign | ((uint32_t)(127 - 15 + 1 + k) << 23) | (m << 13);
        }
    } else if (e == 31) x = sign | 0x7F800000u | (m << 13);
    else x = sign | ((e - 15 + 127) << 23) | (m << 13);
    float f;
    memcpy(&f, &x, 4);
    return f;
}

/* an .npy file's header: its data offset, descr, C order and shape */
typedef struct CpNpy { long long off, shape[3]; int ndim; char descr[8]; } CpNpy;

static int cp_npy_open(const char *path, CpNpy *n)
{
    memset(n, 0, sizeof *n);
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    unsigned char hd[12];
    int rc = -1;
    if (fread(hd, 1, 10, fp) == 10 && !memcmp(hd, "\x93NUMPY", 6) && (hd[6] == 1 || hd[6] == 2)) {
        size_t hl = hd[6] == 1 ? (size_t)(hd[8] | (hd[9] << 8)) : 0, pre = 10;
        if (hd[6] == 2 && fread(hd + 10, 1, 2, fp) == 2) { hl = (size_t)hd[8] | ((size_t)hd[9] << 8) | ((size_t)hd[10] << 16) | ((size_t)hd[11] << 24); pre = 12; }
        char *h = hl && hl < (1u << 20) ? malloc(hl + 1) : NULL;
        if (h && fread(h, 1, hl, fp) == hl) {
            h[hl] = 0;
            const char *d = strstr(h, "'descr': '"), *f = strstr(h, "'fortran_order': False"), *s = strstr(h, "'shape': (");
            if (d && f && s && sscanf(d + 10, "%7[^']", n->descr) == 1) {
                s += 10;
                n->ndim = 0;
                while (*s && *s != ')' && n->ndim < 3) {
                    char *e = NULL;
                    long long v = strtoll(s, &e, 10);
                    if (e == s) break;
                    n->shape[n->ndim++] = v;
                    s = e;
                    while (*s == ',' || *s == ' ') s++;
                }
                n->off = (long long)(pre + hl);
                rc = *s == ')' ? 0 : -1;
            }
        }
        free(h);
    }
    fclose(fp);
    return rc;
}

/* closeup_place_records.inc, closeup_place_ftfit.inc (included after this file) */
static void cp_report(const char *text);
static char *cp_ff_fmt(Arena_T a, const char *fmt, ...) CP_PRINTF(2, 3);

/* ------------------------------------------------------------------------------------------------- the job */

typedef struct CpBlitJob {
    const char *pack, *cid, *ct_view, *volume, *mask_raster, *base_map, *ct_page, *root, *now, *stamp;
    const char *ft_map, *ft_canvas_turn, *ft_run;
    int window, has_pf, pf_rot, pf_flip, ft_rot, ft_flip;
    int check_only;          /* the native accept's preflight: every check before the first write, nothing written */
    long long pf_crop[4], pf_src[4], ft_rect[4];
    long long *rects, *gone;
    size_t nrects, ngone;
    Pv *frs, *replaces, *gone_pv;
} CpBlitJob;

static int cp_turn_pv(const Pv *t, int *rot, int *flip)
{
    *rot = 0;
    *flip = 0;
    if (!t || t->kind == PV_NONE || (t->kind == PV_BOOL && !t->i)) return 0;
    if (t->kind == PV_STR) {
        if (!strcmp(t->s, "none")) return 0;
        if (!strcmp(t->s, "rot180")) { *rot = 180; return 0; }
        if (!strcmp(t->s, "flip_lr")) { *flip = 1; return 0; }
        if (!strcmp(t->s, "flip_ud")) { *rot = 180; *flip = 1; return 0; }
        return -1;
    }
    if (t->kind != PV_DICT) return -1;
    long long r = (long long)pv_num(pv_get(t, "rot"));
    if (!pv_get(t, "rot")) r = 0;
    r %= 360;
    if (r < 0) r += 360;
    if (r % 90) return -1;
    *rot = (int)r;
    const Pv *f = pv_get(t, "flip");
    *flip = f && ((f->kind == PV_BOOL && f->i) || (f->kind == PV_INT && f->i));
    return 0;
}

static int cp_rects_pv(Arena_T a, const Pv *l, long long **out, size_t *n)
{
    *n = l && l->kind == PV_LIST ? l->n : 0;
    *out = ARENA_ALLOC(a, (*n ? *n : 1) * 4 * sizeof **out);
    for (size_t i = 0; i < *n; i++) {
        const Pv *r = l->items[i];
        if (!r || r->kind != PV_LIST || r->n != 4) return -1;
        for (int k = 0; k < 4; k++) (*out)[4 * i + (size_t)k] = (long long)pv_num(r->items[k]);
    }
    return 0;
}

/* a closeup-blit-job-v1 (from blit_native's file, or the native accept's own: path names it in messages) */
static int cp_blit_job_pv(Cp *cp, const Pv *j, const char *path, CpBlitJob *job)
{
    memset(job, 0, sizeof *job);
    const Pv *schema = pv_get(j, "schema");
    if (!schema || schema->kind != PV_STR || strcmp(schema->s, "closeup-blit-job-v1")) return cp_fail(cp, "%s is not a closeup-blit-job-v1", path);
    const char **fields[] = {&job->pack, &job->cid, &job->ct_view, &job->volume, &job->mask_raster, &job->base_map, &job->ct_page,
                             &job->root, &job->now};
    const char *names[] = {"pack", "cid", "ct_view", "volume", "mask_raster", "base_map", "ct_page", "root", "now"};
    for (size_t k = 0; k < sizeof names / sizeof *names; k++) {
        const Pv *v = pv_get(j, names[k]);
        if (!v || v->kind != PV_STR) return cp_fail(cp, "%s lacks %s", path, names[k]);
        *fields[k] = v->s;
    }
    const Pv *win = pv_get(j, "window"), *pf = pv_get(j, "pf"), *ft = pv_get(j, "ft"), *stamp = pv_get(j, "stamp");
    job->stamp = stamp && stamp->kind == PV_STR ? stamp->s : "unstamped";
    job->window = win && win->kind == PV_BOOL && win->i;
    job->frs = pv_get(j, "fragments");
    job->replaces = pv_get(j, "replaces");
    job->gone_pv = pv_get(j, "gone");
    if (!job->frs || job->frs->kind != PV_LIST || cp_rects_pv(cp->arena, pv_get(j, "rects"), &job->rects, &job->nrects) ||
        cp_rects_pv(cp->arena, job->gone_pv, &job->gone, &job->ngone))
        return cp_fail(cp, "%s: fragments, rects and gone must be lists of rects", path);
    if (pf && pf->kind == PV_DICT) {
        const Pv *crop = pv_get(pf, "crop"), *src = pv_get(pf, "source");
        if (!crop || crop->kind != PV_LIST || crop->n != 4 || !src || src->kind != PV_LIST || src->n != 4 ||
            cp_turn_pv(pv_get(pf, "turn"), &job->pf_rot, &job->pf_flip))
            return cp_fail(cp, "%s: the patch fragment needs crop, source and a known turn", path);
        for (int k = 0; k < 4; k++) { job->pf_crop[k] = (long long)pv_num(crop->items[k]); job->pf_src[k] = (long long)pv_num(src->items[k]); }
        job->has_pf = 1;
    }
    if (ft && ft->kind == PV_DICT) {
        const Pv *m = pv_get(ft, "map"), *r = pv_get(ft, "rect"), *ct = pv_get(ft, "canvas_turn"), *run = pv_get(ft, "run");
        if (!m || m->kind != PV_STR || !r || r->kind != PV_LIST || r->n != 4 || !run || run->kind != PV_STR ||
            cp_turn_pv(pv_get(ft, "turn"), &job->ft_rot, &job->ft_flip))
            return cp_fail(cp, "%s: ft needs map, rect, run and a known turn", path);
        job->ft_map = m->s;
        job->ft_run = run->s;
        job->ft_canvas_turn = ct && ct->kind == PV_STR ? ct->s : NULL;
        for (int k = 0; k < 4; k++) job->ft_rect[k] = (long long)pv_num(r->items[k]);
    }
    return CP_OK;
}

static int cp_blit_job(Cp *cp, const char *path, CpBlitJob *job)
{
    memset(job, 0, sizeof *job);
    Pv *j = cp_read_json(cp, path);
    if (!j) return CP_ERROR;
    return cp_blit_job_pv(cp, j, path, job);
}

/* H.write's text: json.dumps(indent=1) with non-ASCII escaped (ensure_ascii), no final newline */
static char *cp_ascii_json(Arena_T a, const Pv *v)
{
    CpBuf b = {0}, o = {0};
    pv_emit_indent(&b, v, 0);
    const unsigned char *s = (const unsigned char *)(b.p ? b.p : "");
    while (*s) {
        if (*s < 0x80) { cb_put(&o, (const char *)s++, 1); continue; }
        unsigned long c = 0;
        int n = *s >= 0xF0 ? 3 : *s >= 0xE0 ? 2 : 1;
        c = *s++ & (n == 3 ? 0x07u : n == 2 ? 0x0Fu : 0x1Fu);
        for (int k = 0; k < n && *s; k++) c = (c << 6) | (*s++ & 0x3Fu);
        if (c >= 0x10000) {
            c -= 0x10000;
            cb_printf(&o, "\\u%04lx\\u%04lx", 0xD800 + (c >> 10), 0xDC00 + (c & 0x3FF));
        } else cb_printf(&o, "\\u%04lx", c);
    }
    char *t = cp_strdup(a, o.p && !o.bad ? o.p : "");
    free(b.p);
    free(o.p);
    return t;
}

/* H.write: that text in text mode (CRLF on Windows), through a temporary file renamed into place */
static int cp_write_h(Cp *cp, const char *path, const Pv *v)
{
    if (cp_keep_prev(cp, path, 15)) return CP_ERROR;
    char tmp[2500];
    snprintf(tmp, sizeof tmp, "%s.%d.tmp", path, ves_getpid());
    FILE *fp = fopen(tmp, "w");
    if (!fp) return cp_fail(cp, "cannot write %s", tmp);
    int ok = fputs(cp_ascii_json(cp->arena, v), fp) >= 0 && ves_flush_fp(fp) == 0;
    if (fclose(fp)) ok = 0;
    if (!ok || cp_replace(tmp, path)) { remove(tmp); return cp_fail(cp, "cannot write %s", path); }
    return CP_OK;
}

/* ------------------------------------------------------------------------------------------------- the blit */

static int cp_blit(Cp *cp, const CpBlitJob *job, Pv **result, const char **unsupported)
{
    Arena_T a = cp->arena;
    char p[2400], tmp[2500];
    *unsupported = NULL;
    snprintf(p, sizeof p, "%s/region.json", job->pack);
    Pv *info = cp_read_json(cp, p);
    if (!info) return CP_ERROR;
    long long h = (long long)pv_num(pv_get(info, "height")), w = (long long)pv_num(pv_get(info, "width"));
    long long c0 = job->pf_crop[0], r0 = job->pf_crop[1], c1 = job->pf_crop[2], r1 = job->pf_crop[3];
    long long ph = r1 - r0, pw = c1 - c0, sh = job->pf_src[3] - job->pf_src[1], sw = job->pf_src[2] - job->pf_src[0];
    int need_stack = job->has_pf && (!job->window || !strcmp(job->ct_view, "stack"));
    /* everything the blit rewrites, checked before any write */
    char **ftnames = NULL;
    size_t nft = 0;
    snprintf(p, sizeof p, "%s/ft_maps", job->pack);
    cp_list_tifs(a, p, &ftnames, &nft);
    snprintf(p, sizeof p, "%s/maps/catalog.json", job->pack);
    Pv *cat = cp_exists(p) ? cp_read_json(cp, p) : pv_list(a);
    if (!cat) return CP_ERROR;
    if (cat->kind != PV_LIST) { *unsupported = "maps/catalog.json is not a list"; return CP_OK; }
    size_t nj = 0, ncat = 0;
    const char **jpath = ARENA_ALLOC(a, (cat->n + nft + 1) * sizeof *jpath), **jname = ARENA_ALLOC(a, (cat->n + nft + 1) * sizeof *jname);
    const char **jid = ARENA_CALLOC(a, cat->n + nft + 1, sizeof *jid);
    int *jbase = ARENA_ALLOC(a, (cat->n + nft + 1) * sizeof *jbase), *jstale = ARENA_CALLOC(a, cat->n + nft + 1, sizeof *jstale);
    Pv **jentry = ARENA_CALLOC(a, cat->n + nft + 1, sizeof *jentry);
    for (size_t i = 0; i < cat->n; i++) {
        const Pv *f = pv_get(cat->items[i], "file"), *id = pv_get(cat->items[i], "id");
        if (!f || f->kind != PV_STR) continue;
        snprintf(p, sizeof p, "%s/maps/%s", job->pack, f->s);
        if (!cp_exists(p)) continue;
        jpath[nj] = cp_strdup(a, p);
        jname[nj] = f->s;                                        /* fill_of matches the catalogue's file name */
        jid[nj] = id && id->kind == PV_STR ? id->s : NULL;
        jentry[nj] = cat->items[i];
        jbase[nj++] = id && id->kind == PV_STR && !strcmp(id->s, "rv2_bq");
    }
    ncat = nj;
    for (size_t i = 0; i < nft; i++) {
        snprintf(p, sizeof p, "%s/ft_maps/%s", job->pack, ftnames[i]);
        jpath[nj] = cp_strdup(a, p);
        jname[nj] = ftnames[i];
        jbase[nj++] = 0;
    }
    snprintf(p, sizeof p, "%s/sheet_ct.tif", job->pack);
    if (cp_tif_is_u8(p) != 1) { *unsupported = "sheet_ct.tif is not one 8-bit page"; return CP_OK; }
    for (size_t i = 0; i < nj; i++) if (cp_tif_is_u8(jpath[i]) != 1) { *unsupported = "a map is not one 8-bit page"; return CP_OK; }
    CpNpy bp, stk;
    snprintf(p, sizeof p, "%s/base_prob.npy", job->pack);
    int has_prob = cp_exists(p);
    if (has_prob && (cp_npy_open(p, &bp) || bp.ndim != 2 || (strcmp(bp.descr, "<f2") && strcmp(bp.descr, "<f4")))) {
        *unsupported = "base_prob.npy is not a 2-D float16 / float32 array";
        return CP_OK;
    }
    snprintf(p, sizeof p, "%s/stack.npy", job->pack);
    if (!job->window && (cp_npy_open(p, &stk) || stk.ndim != 3 || strcmp(stk.descr, "|u1"))) {
        *unsupported = "stack.npy is not a C-order 3-D uint8 stack";
        return CP_OK;
    }
    /* stale_maps (2026-10-31): a map of another size than the pack, checked before any write -- a reversed control
     * is retired below (the 10-28 A/B 27421: one left at an older line size made both blits fail after writing part
     * of the pack), any other map refuses the blit */
    size_t nstale = 0;
    for (size_t i = 0; i < nj; i++) {
        long long mh = 0, mw = 0;
        if (cp_tif_dims(jpath[i], &mh, &mw)) { *unsupported = "a map is not one 8-bit page"; return CP_OK; }
        if (mh == h && mw == w) continue;
        if (i < ncat && cp_is_reverse_id(jid[i])) { jstale[i] = 1; nstale++; continue; }
        return cp_fail(cp, "%s is %lld x %lld, the pack %lld x %lld: a map of another size cannot be blitted; rebuild the line",
                       cp_base_name(jname[i]), mw, mh, w, h);
    }
    if (has_prob && (bp.shape[0] != h || bp.shape[1] != w))
        return cp_fail(cp, "base_prob.npy is (%lld, %lld), the pack %lld x %lld: a map of another size cannot be blitted; "
                           "rebuild the line", bp.shape[0], bp.shape[1], w, h);
    if (job->check_only) {                                    /* the accept's preflight: the volume's form, then stop */
        CpVol vol;
        if (need_stack && cp_vol_open(cp, job->volume, &vol)) { cp->error[0] = 0; *unsupported = "the sheet volume is not uncompressed whole-depth uint8 zarr v2"; }
        return CP_OK;
    }
    /* the patch's windows: the sheet's layers, mask, base map and CT at its source, through its turn */
    uint8_t *st_w = NULL, *m_w = NULL, *bq_w = NULL, *ct_w = NULL, *ft_w = NULL, *raw = NULL;
    long long D = 0;
    int rc = CP_OK;
    if (job->has_pf) {
        if (need_stack) {
            CpVol vol;
            if (cp_vol_open(cp, job->volume, &vol)) { cp->error[0] = 0; *unsupported = "the sheet volume is not uncompressed whole-depth uint8 zarr v2"; return CP_OK; }
            D = vol.D;
            raw = calloc((size_t)D * (size_t)sh * (size_t)sw, 1);
            uint8_t *chunk = malloc((size_t)(vol.D * vol.ch * vol.cw));
            if (!raw || !chunk) { free(raw); free(chunk); return cp_fail(cp, "out of memory"); }
            for (long long cy = job->pf_src[1] / vol.ch; cy * vol.ch < job->pf_src[3] && !rc; cy++)
                for (long long cx = job->pf_src[0] / vol.cw; cx * vol.cw < job->pf_src[2] && !rc; cx++) {
                    if (cp_vol_chunk(cp, &vol, cy, cx, chunk)) { rc = CP_ERROR; break; }
                    for (long long d = 0; d < D; d++)
                        for (long long y = cy * vol.ch > job->pf_src[1] ? cy * vol.ch : job->pf_src[1]; y < (cy + 1) * vol.ch && y < job->pf_src[3]; y++)
                            for (long long x = cx * vol.cw > job->pf_src[0] ? cx * vol.cw : job->pf_src[0]; x < (cx + 1) * vol.cw && x < job->pf_src[2]; x++)
                                raw[((size_t)d * (size_t)sh + (size_t)(y - job->pf_src[1])) * (size_t)sw + (size_t)(x - job->pf_src[0])] =
                                    chunk[(size_t)((d * vol.ch + (y - cy * vol.ch)) * vol.cw + (x - cx * vol.cw))];
                }
            free(chunk);
            if (rc) goto done;
        }
        uint8_t *m_src = NULL, *bq_src = NULL, *ct_src = NULL;
        if (cp_block_window(cp, job->root, job->mask_raster, job->cid, job->pf_src, &m_src) ||
            cp_block_window(cp, job->root, job->base_map, job->cid, job->pf_src, &bq_src)) { free(m_src); rc = CP_ERROR; goto done; }
        for (size_t i = 0; i < (size_t)(sh * sw); i++) m_src[i] = m_src[i] > 0;
        if (!strcmp(job->ct_view, "stack")) {                  /* write_ct_view: the max of +-4 layers, valid only */
            long long k = D / 2, lo = cp_py_index(k - 4, D), hi = cp_py_index(k + 5, D);
            ct_src = calloc((size_t)(sh * sw), 1);
            if (!ct_src) { free(m_src); free(bq_src); rc = cp_fail(cp, "out of memory"); goto done; }
            for (long long d = lo; d < hi; d++)
                for (size_t i = 0; i < (size_t)(sh * sw); i++) if (raw[(size_t)d * (size_t)(sh * sw) + i] > ct_src[i]) ct_src[i] = raw[(size_t)d * (size_t)(sh * sw) + i];
            for (size_t i = 0; i < (size_t)(sh * sw); i++) if (!m_src[i]) ct_src[i] = 0;
        } else if (cp_block_window(cp, job->root, job->ct_page, job->cid, job->pf_src, &ct_src)) {
            free(m_src); free(bq_src); rc = CP_ERROR; goto done;
        }
        long long th = job->pf_rot == 90 || job->pf_rot == 270 ? sw : sh, tw = job->pf_rot == 90 || job->pf_rot == 270 ? sh : sw;
        if (th != ph || tw != pw) { free(m_src); free(bq_src); free(ct_src); rc = cp_fail(cp, "the patch's source does not turn onto its crop"); goto done; }
        m_w = malloc((size_t)(ph * pw)); bq_w = malloc((size_t)(ph * pw)); ct_w = malloc((size_t)(ph * pw));
        if (!m_w || !bq_w || !ct_w) { free(m_src); free(bq_src); free(ct_src); rc = cp_fail(cp, "out of memory"); goto done; }
        cp_ft_apply(m_src, sh, sw, job->pf_rot, job->pf_flip, m_w);
        cp_ft_apply(bq_src, sh, sw, job->pf_rot, job->pf_flip, bq_w);
        cp_ft_apply(ct_src, sh, sw, job->pf_rot, job->pf_flip, ct_w);
        free(m_src); free(bq_src); free(ct_src);         /* the stack's layers are turned row by row as written */
        if (job->ft_map) {                                       /* ft_window: the close-up's fine-tune map */
            int fb = 0;
            long long fh = 0, fw = 0;
            uint8_t *fimg = NULL;
            if (cp_tif_image(cp, job->ft_map, &fb, &fh, &fw, &fimg)) { rc = CP_ERROR; goto done; }
            if (fb != 1) { free(fimg); rc = cp_fail(cp, "%s: not an 8-bit map", job->ft_map); goto done; }
            uint8_t *fwin = cp_turned_window(fimg, 1, fh, fw, job->ft_rect, job->ft_canvas_turn);
            free(fimg);
            long long wh = job->ft_rect[3] - job->ft_rect[1], ww = job->ft_rect[2] - job->ft_rect[0];
            long long oh = job->ft_rot == 90 || job->ft_rot == 270 ? ww : wh, ow = job->ft_rot == 90 || job->ft_rot == 270 ? wh : ww;
            ft_w = fwin ? malloc((size_t)(oh * ow)) : NULL;
            if (!ft_w || oh != ph || ow != pw) { free(fwin); rc = ft_w ? cp_fail(cp, "the fine-tune window does not fit the crop") : cp_fail(cp, "out of memory"); goto done; }
            cp_ft_apply(fwin, wh, ww, job->ft_rot, job->ft_flip, ft_w);
            free(fwin);
        }
    }
    /* retire_stale_controls: the stale reversed controls into superseded_base/blit_<time>/, out of the catalogue */
    Pv *retired = pv_list(a);
    if (nstale) {
        char aside[2600], dst[2900];
        snprintf(aside, sizeof aside, "%s/superseded_base/blit_%s", job->pack, job->stamp);
        if (cp_mkdir_p(aside)) { rc = cp_fail(cp, "cannot make %s", aside); goto done; }
        for (size_t i = 0; i < nj; i++) {
            if (!jstale[i]) continue;
            snprintf(dst, sizeof dst, "%s/%s", aside, cp_base_name(jpath[i]));
            if (cp_replace(jpath[i], dst)) { rc = cp_fail(cp, "cannot move %s aside", jpath[i]); goto done; }
            pv_append(a, retired, pv_str(a, jid[i]));
        }
        Pv *keep = pv_list(a);
        for (size_t i = 0; i < cat->n; i++) {
            int gone = 0;
            for (size_t k = 0; k < nj && !gone; k++) gone = jstale[k] && pv_equal(cat->items[i], jentry[k]);
            if (!gone) pv_append(a, keep, cat->items[i]);
        }
        snprintf(p, sizeof p, "%s/maps/catalog.json", job->pack);
        if (cp_write_h(cp, p, keep)) { rc = CP_ERROR; goto done; }
        size_t k = 0;                                            /* the maps the blit rewrites, without them */
        for (size_t i = 0; i < nj; i++)
            if (!jstale[i]) { jpath[k] = jpath[i]; jname[k] = jname[i]; jbase[k] = jbase[i]; jid[k] = jid[i]; jstale[k] = 0; k++; }
        nj = k;
    }
    /* blit_stack: one sequential read and write per layer over the rows the rects and the patch touch */
    if (!job->window) {
        long long sd = stk.shape[0], shh = stk.shape[1], swd = stk.shape[2];
        int patch_stack = raw != NULL && job->has_pf;
        if (patch_stack && sd != D) { rc = cp_fail(cp, "stack.npy: the patch is (%lld, %lld, %lld), its rect (%lld, %lld, %lld)", D, ph, pw, sd, ph, pw); goto done; }
        long long ymin = LLONG_MAX, ymax = LLONG_MIN;
        for (size_t k = 0; k < job->nrects; k++) { if (job->rects[4 * k + 1] < ymin) ymin = job->rects[4 * k + 1]; if (job->rects[4 * k + 3] > ymax) ymax = job->rects[4 * k + 3]; }
        if (job->has_pf) { if (r0 < ymin) ymin = r0; if (r1 > ymax) ymax = r1; }
        if (ymin == LLONG_MAX) ymin = ymax = 0;
        ymin = ymin > 0 ? ymin : 0;
        ymax = ymax < shh ? ymax : shh;
        if (ymax > ymin) {
            snprintf(p, sizeof p, "%s/stack.npy", job->pack);
            FILE *fp = fopen(p, "r+b");
            size_t n = (size_t)(ymax - ymin) * (size_t)swd;
            uint8_t *buf = malloc(n);
            if (!fp || !buf) { if (fp) fclose(fp); free(buf); rc = cp_fail(cp, "cannot update %s", p); goto done; }
            /* one read and one write per layer, as blit_stack's readinto: unbuffered (2026-10-31: through stdio's small
             * buffer a 4.1 GiB stack took 1,950 s against Python's 775 s while other jobs read the D: array; quiet, the
             * two were alike) */
            setvbuf(fp, NULL, _IONBF, 0);
            /* blit_stack's progress lines: before the first layer, then the first, every 20 s and the last */
            const char *pack_name = cp_base_name(job->pack);
            double gib = 1073741824.0, next_note = 0.0;
            cp_report(cp_ff_fmt(a, "%s: updating CT stack (%.2f GiB)", pack_name, (double)sd * (double)n / gib));
            for (long long k = 0; k < sd && !rc; k++) {
                long long off = stk.off + (k * shh + ymin) * swd;
                if (cp_seek64(fp, off) || fread(buf, 1, n, fp) != n) { rc = cp_fail(cp, "%s: short read at layer %lld", p, k); break; }
                for (size_t q = 0; q < job->nrects; q++) {
                    long long x0 = cp_py_index(job->rects[4 * q], swd), x1 = cp_py_index(job->rects[4 * q + 2], swd);
                    long long y0 = job->rects[4 * q + 1] > ymin ? job->rects[4 * q + 1] : ymin, y1 = job->rects[4 * q + 3] < ymax ? job->rects[4 * q + 3] : ymax;
                    for (long long r = y0; r < y1; r++) if (x1 > x0) memset(buf + (size_t)(r - ymin) * (size_t)swd + (size_t)x0, 0, (size_t)(x1 - x0));
                }
                for (long long r = r0; patch_stack && r < r1; r++)
                    cp_ft_row(raw + (size_t)k * (size_t)(sh * sw), sh, sw, job->pf_rot, job->pf_flip, r - r0,
                              buf + (size_t)(r - ymin) * (size_t)swd + (size_t)c0);
                if (cp_seek64(fp, off) || fwrite(buf, 1, n, fp) != n) { rc = cp_fail(cp, "%s: cannot write layer %lld", p, k); break; }
                if (ves_clock_sec() >= next_note || k + 1 == sd) {
                    cp_report(cp_ff_fmt(a, "%s: CT stack %lld/%lld layers written (%.2f/%.2f GiB)", pack_name, k + 1, sd,
                                        (double)(k + 1) * (double)n / gib, (double)sd * (double)n / gib));
                    next_note = ves_clock_sec() + 20;
                }
            }
            free(buf);
            if (fclose(fp) && !rc) rc = cp_fail(cp, "cannot close %s", p);
            if (rc) goto done;
        }
    }
    /* valid.png */
    uint8_t *valid = NULL;
    long long vh = 0, vw = 0;
    {
        snprintf(p, sizeof p, "%s/valid.png", job->pack);
        PngRows pr = NULL;
        int pw_ = 0, ph_ = 0;
        if (PngRows_open(a, p, &pr, &pw_, &ph_)) { rc = cp_fail(cp, "cannot read %s", p); goto done; }
        vh = ph_;
        vw = pw_;
        valid = malloc((size_t)(vh * vw));
        for (long long r = 0; valid && r < vh; r++) {
            if (PngRows_next(pr, valid + (size_t)(r * vw))) { rc = cp_fail(cp, "%s: truncated", p); break; }
            for (long long c = 0; c < vw; c++) valid[(size_t)(r * vw + c)] = valid[(size_t)(r * vw + c)] > 0;
        }
        PngRows_close(pr);
        if (!valid) rc = cp_fail(cp, "out of memory");
        if (rc) { free(valid); goto done; }
        cp_clear_rects(valid, vh, vw, job->rects, job->nrects);
        for (long long r = r0; job->has_pf && r < r1; r++) memcpy(valid + (size_t)(r * vw + c0), m_w + (size_t)((r - r0) * pw), (size_t)pw);
        snprintf(tmp, sizeof tmp, "%s/valid.png.partial", job->pack);
        if (AnnPack_write_png(tmp, valid, (size_t)vw, (size_t)vh, 1, NULL) || cp_replace(tmp, p)) { free(valid); rc = cp_fail(cp, "cannot write %s", p); goto done; }
    }
    long long surface = 0;
    for (size_t i = 0; i < (size_t)(vh * vw); i++) surface += valid[i];
    /* sheet_ct.tif, the maps and ft_maps: cleared, filled, 0 off the papyrus (write_tif) */
    for (size_t q = 0; q <= nj && !rc; q++) {
        const char *path = q < nj ? jpath[q] : NULL;
        const uint8_t *fill = NULL;
        if (!path) { snprintf(p, sizeof p, "%s/sheet_ct.tif", job->pack); path = p; fill = job->has_pf ? ct_w : NULL; }
        else if (job->has_pf) {
            const char *base = jname[q];
            char ftkey[300];
            snprintf(ftkey, sizeof ftkey, "_k+00_ftall-%s_", job->ft_run ? job->ft_run : "");
            if (jbase[q] || strstr(base, "_k+00_base_")) fill = bq_w;
            else if (ft_w && strstr(base, ftkey)) fill = ft_w;
        }
        int bytes = 0;
        long long ah = 0, aw = 0;
        uint8_t *img = NULL;
        if (cp_tif_image(cp, path, &bytes, &ah, &aw, &img)) { rc = CP_ERROR; break; }
        cp_clear_rects(img, ah, aw, job->rects, job->nrects);
        for (long long r = r0; fill && r < r1; r++)
            if (r < ah && c1 <= aw) memcpy(img + (size_t)(r * aw + c0), fill + (size_t)((r - r0) * pw), (size_t)pw);
        if (q < nj) {                                             /* as write_maps and base_maps: 0 off the papyrus */
            if (ah != vh || aw != vw) { free(img); rc = cp_fail(cp, "%s: %lld x %lld, the pack %lld x %lld", path, ah, aw, vh, vw); break; }
            for (size_t i = 0; i < (size_t)(ah * aw); i++) if (!valid[i]) img[i] = 0;
        }
        char desc[96];
        snprintf(desc, sizeof desc, "{\"shape\": [%lld, %lld]}", ah, aw);
        snprintf(tmp, sizeof tmp, "%s.partial", path);
        int bad = AnnPack_write_tiff(tmp, img, (size_t)aw, (size_t)ah, 0, 0, 8, desc) || cp_replace(tmp, path);
        free(img);
        if (bad) rc = cp_fail(cp, "cannot write %s", path);
    }
    if (rc) { free(valid); goto done; }
    /* base_prob.npy */
    if (has_prob) {
        snprintf(p, sizeof p, "%s/base_prob.npy", job->pack);
        size_t n = (size_t)(bp.shape[0] * bp.shape[1]), es = !strcmp(bp.descr, "<f2") ? 2 : 4;
        float *prob = malloc(n * sizeof *prob);
        uint8_t *rawp = malloc(n * es);
        FILE *fp = fopen(p, "rb");
        int ok = prob && rawp && fp && !cp_seek64(fp, bp.off) && fread(rawp, es, n, fp) == n;
        if (fp) fclose(fp);
        if (!ok) { free(prob); free(rawp); free(valid); rc = cp_fail(cp, "cannot read %s", p); goto done; }
        for (size_t i = 0; i < n; i++) {
            if (es == 2) { uint16_t hv; memcpy(&hv, rawp + 2 * i, 2); prob[i] = cp_from_half(hv); }
            else memcpy(&prob[i], rawp + 4 * i, 4);
        }
        long long PH = bp.shape[0], PW = bp.shape[1];
        for (size_t k = 0; k < job->nrects; k++) {
            long long x0 = cp_py_index(job->rects[4 * k], PW), y0 = cp_py_index(job->rects[4 * k + 1], PH);
            long long x1 = cp_py_index(job->rects[4 * k + 2], PW), y1 = cp_py_index(job->rects[4 * k + 3], PH);
            for (long long r = y0; r < y1; r++) for (long long c = x0; c < x1; c++) prob[r * PW + c] = 0.0f;
        }
        for (long long r = r0; job->has_pf && r < r1 && r < PH; r++)
            for (long long c = c0; c < c1 && c < PW; c++) prob[r * PW + c] = (float)bq_w[(size_t)((r - r0) * pw + (c - c0))] / 255.0f;
        if (PH != vh || PW != vw) { free(prob); free(rawp); free(valid); rc = cp_fail(cp, "base_prob.npy does not match the pack"); goto done; }
        uint16_t *half = (uint16_t *)rawp;
        if (es != 2) { free(rawp); half = malloc(n * 2); rawp = (uint8_t *)half; }
        for (size_t i = 0; half && i < n; i++) half[i] = cp_half(valid[i] ? prob[i] : 0.0f);
        size_t shp[2] = {(size_t)PH, (size_t)PW};
        snprintf(tmp, sizeof tmp, "%s/base_prob.part.npy", job->pack);
        int bad = !half || AnnPack_write_npy(tmp, half, n * 2, "<f2", shp, 2) || cp_replace(tmp, p);
        free(prob);
        free(rawp);
        if (bad) { free(valid); rc = cp_fail(cp, "cannot write %s", p); goto done; }
    }
    free(valid);
    /* region.json */
    {
        Arena_T A_ = a;
        Pv *closeups = pv_list(A_);
        const Pv *old = pv_get(info, "closeups");
        const char **names = ARENA_ALLOC(A_, ((old && old->kind == PV_LIST ? old->n : 0) + 1) * sizeof *names);
        size_t nn = 0;
        for (size_t i = 0; old && old->kind == PV_LIST && i < old->n; i++) {
            const Pv *s = old->items[i];
            int gone = !s || s->kind != PV_STR;
            for (size_t r = 0; !gone && job->replaces && job->replaces->kind == PV_LIST && r < job->replaces->n; r++)
                gone = job->replaces->items[r]->kind == PV_STR && !strcmp(job->replaces->items[r]->s, s->s);
            for (size_t r = 0; !gone && r < nn; r++) gone = !strcmp(names[r], s->s);
            if (!gone) names[nn++] = s->s;
        }
        int have = 0;
        for (size_t r = 0; r < nn; r++) have |= !strcmp(names[r], job->cid);
        if (!have) names[nn++] = job->cid;
        for (size_t i = 1; i < nn; i++)
            for (size_t j2 = i; j2 > 0 && strcmp(names[j2 - 1], names[j2]) > 0; j2--) { const char *t = names[j2]; names[j2] = names[j2 - 1]; names[j2 - 1] = t; }
        for (size_t i = 0; i < nn; i++) pv_append(A_, closeups, pv_str(A_, names[i]));
        Pv *blit = pv_dict(A_);
        pv_set(A_, blit, "closeup", pv_str(A_, job->cid));
        pv_set(A_, blit, "utc", pv_str(A_, job->now));
        pv_set(A_, blit, "maps", pv_int(A_, (long long)nj));
        pv_set(A_, blit, "rule", pv_str(A_, "closeup_splice.py blit_line: the pack a rebuild with the patch would write"));
        pv_set(A_, info, "fragments", job->frs);
        pv_set(A_, info, "surface_px", pv_int(A_, surface));
        pv_set(A_, info, "built_utc", pv_str(A_, job->now));
        pv_set(A_, info, "closeups", closeups);
        pv_set(A_, info, "blit", blit);
        Pv *checks = pv_get(info, "checks");
        if (!checks || checks->kind != PV_DICT) { checks = pv_dict(A_); pv_set(A_, info, "checks", checks); }
        pv_set(A_, checks, "strip_page", pv_str(A_, "not compared: close-ups are packed into this strip (closeup_splice.py)"));
        snprintf(p, sizeof p, "%s/region.json", job->pack);
        if (cp_write_text(cp, p, cp_ascii_json(A_, info))) { rc = CP_ERROR; goto done; }
        Pv *res = pv_dict(A_);
        if (job->has_pf) pv_set(A_, res, "patch_rect", pv_ints(A_, job->pf_crop, 4));
        else pv_set(A_, res, "patch_rect", pv_none(A_));
        pv_set(A_, res, "gone", job->gone_pv ? job->gone_pv : pv_list(A_));
        pv_set(A_, res, "maps", pv_int(A_, (long long)nj));
        pv_set(A_, res, "surface_px", pv_int(A_, surface));
        if (retired->n) pv_set(A_, res, "retired", retired);
        *result = res;
    }
done:
    free(st_w); free(m_w); free(bq_w); free(ct_w); free(ft_w); free(raw);
    return rc;
}

int CloseupPlace_blit(const char *job_path)
{
    Cp cp;
    memset(&cp, 0, sizeof cp);
    cp.arena = Arena_new();
    cp.log = pv_list(cp.arena);
    CpBlitJob job;
    Pv *result = NULL;
    const char *unsupported = NULL;
    double t0 = ves_clock_sec();
    int rc = cp_blit_job(&cp, job_path, &job);
    if (!rc) rc = cp_blit(&cp, &job, &result, &unsupported);
    CpBuf out = {0};
    const char *status = rc ? "error" : unsupported ? "unsupported" : "blitted";
    cb_printf(&out, "{\"schema\": \"closeup-blit-v1\", \"status\": \"%s\", ", status);
    if (rc) { cb_puts(&out, "\"error\": "); pv_quote(&out, cp.error[0] ? cp.error : "unknown failure", 1); }
    else if (unsupported) { cb_puts(&out, "\"why\": "); pv_quote(&out, unsupported, 1); }
    else { cb_puts(&out, "\"result\": "); pv_emit(&out, result, 1); }
    cb_printf(&out, ", \"seconds\": %.3f}\n", ves_clock_sec() - t0);
    if (!out.bad && out.p) fputs(out.p, stdout);
    fflush(stdout);
    if (rc) fprintf(stderr, "closeup blit: %s\n", cp.error[0] ? cp.error : "unknown failure");
    free(out.p);
    Arena_dispose(&cp.arena);
    return rc || out.bad ? 1 : 0;
}
