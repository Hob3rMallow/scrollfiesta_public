/* The accept's ft_maps fit of a rebuilt line (closeup_place.c; 2026-10-31): closeup_splice.fit_ft_maps in C (the user:
 * "get closeup_splice.py out of python").  An accept that rebuilds a line rewrites its fine-tune and audit maps (every
 * ft_maps/<name>.tif but the base map's, in Python's sorted order) at the line's size: the rows and columns the line
 * gained are zero, the clear rects (papyrus that left) zeroed, each run's fills written into that run's maps (the
 * close-up's map of the run over the fragment's source: ft_window's canvas window under the canvas turn, then the
 * patch's turn), and 0 off the line's papyrus wherever a map changed.  Python builds the fills (patch_fill_specs,
 * ft_window_spec) and reads one line:
 *   {"schema": "closeup-ftfit-v1", "status": "fitted", "changed": {file: [what changed]}}
 *   {"schema": "closeup-ftfit-v1", "status": "unsupported", "why"}   (nothing written: Python fits the line)
 *   {"schema": "closeup-ftfit-v1", "status": "error", "error"}       (exit 1: what raised in Python)
 * The maps are written one by one in that order, as Python does, so a failure leaves the same files.
 * sheet_strip --closeup-ftfit <job.json> */

typedef struct CpFfItem {
    long long crop[4], rect[4];
    const char *map, *canvas_turn;
    int rot, flip;
    uint8_t *win;                        /* the window as the crop sees it (wh x ww) */
    long long wh, ww;
} CpFfItem;

typedef struct CpFfRun {
    const char *run, *key;               /* key: "_k+00_ftall-<run>_", in the names of that run's maps */
    CpFfItem *items;
    size_t n;
} CpFfRun;

static int cp_ff_rect(const Pv *l, long long r[4])
{
    if (!l || l->kind != PV_LIST || l->n != 4) return -1;
    for (int k = 0; k < 4; k++) {
        const Pv *v = l->items[k];
        if (!v || (v->kind != PV_INT && v->kind != PV_FLOAT)) return -1;
        r[k] = (long long)pv_num(v);
    }
    return 0;
}

/* int(info['height']) of a number or a numeric string */
static int cp_ff_int(const Pv *v, long long *out)
{
    if (v && (v->kind == PV_INT || v->kind == PV_FLOAT)) { *out = (long long)pv_num(v); return 0; }
    if (v && v->kind == PV_STR) {
        char *end = NULL;
        long long x = strtoll(v->s, &end, 10);
        if (end && end != v->s && *end == 0) { *out = x; return 0; }
    }
    return -1;
}

static int cp_ff_unsupported(Cp *cp, Pv **res, const char *fmt, ...) CP_PRINTF(3, 4);
static int cp_ff_unsupported(Cp *cp, Pv **res, const char *fmt, ...)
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

/* ft_window(...): canvas_window(map, rect, canvas turn), then FT.apply(..., turn) */
static int cp_ff_window(Cp *cp, CpFfItem *it)
{
    int fb = 0;
    long long fh = 0, fw = 0;
    uint8_t *fimg = NULL;
    long long rw = it->rect[2] - it->rect[0], rh = it->rect[3] - it->rect[1];
    if (rw < 0 || rh < 0) return cp_fail(cp, "negative dimensions are not allowed");
    if (cp_tif_image(cp, it->map, &fb, &fh, &fw, &fimg)) return CP_ERROR;
    if (fb != 1) { free(fimg); return cp_fail(cp, "%s: not an 8-bit map", it->map); }
    uint8_t *win = cp_turned_window(fimg, 1, fh, fw, it->rect, it->canvas_turn);
    free(fimg);
    int swap = it->rot == 90 || it->rot == 270;
    it->wh = swap ? rw : rh;
    it->ww = swap ? rh : rw;
    it->win = win ? malloc((size_t)(rw > 0 ? rw : 1) * (size_t)(rh > 0 ? rh : 1)) : NULL;
    if (!it->win) { free(win); return cp_fail(cp, "out of memory"); }
    cp_ft_apply(win, rh, rw, it->rot, it->flip, it->win);
    free(win);
    return CP_OK;
}

/* a[y0:y1, x0:x1] = win, numpy's slices and broadcasting (an axis of 1 repeats) */
static int cp_ff_put(Cp *cp, uint8_t *img, long long H, long long W, const CpFfItem *it)
{
    long long x0 = cp_py_index(it->crop[0], W), y0 = cp_py_index(it->crop[1], H);
    long long x1 = cp_py_index(it->crop[2], W), y1 = cp_py_index(it->crop[3], H);
    long long sh = y1 > y0 ? y1 - y0 : 0, sw = x1 > x0 ? x1 - x0 : 0;
    if (!((it->wh == sh || it->wh == 1) && (it->ww == sw || it->ww == 1)))
        return cp_fail(cp, "could not broadcast input array from shape (%lld,%lld) into shape (%lld,%lld)",
                       it->wh, it->ww, sh, sw);
    for (long long r = 0; r < sh; r++) {
        const uint8_t *src = it->win + (size_t)(it->wh == 1 ? 0 : r) * (size_t)it->ww;
        uint8_t *dst = img + (size_t)(y0 + r) * (size_t)W + (size_t)x0;
        if (it->ww == sw) memcpy(dst, src, (size_t)sw);
        else memset(dst, src[0], (size_t)sw);
    }
    return CP_OK;
}

static char *cp_ff_fmt(Arena_T a, const char *fmt, ...) CP_PRINTF(2, 3);
/* the formatted text, whatever its length, in the arena (2026-10-31: until then cut at 599 bytes -- a long message or
 * report, such as resolve's list of roles, came out shorter than Python's) */
static char *cp_ff_fmt(Arena_T a, const char *fmt, ...)
{
    va_list ap, aq;
    va_start(ap, fmt);
    va_copy(aq, ap);
    int n = vsnprintf(NULL, 0, fmt, aq);
    va_end(aq);
    size_t len = n > 0 ? (size_t)n : 0;
    char *buf = ARENA_ALLOC(a, len + 1);
    vsnprintf(buf, len + 1, fmt, ap);
    va_end(ap);
    return buf;
}

static int cp_ftfit(Cp *cp, const Pv *job, Pv **res)
{
    Arena_T a = cp->arena;
    const char *pack = cp_bf_str(job, "pack");
    if (!pack) return cp_fail(cp, "the job names no pack");
    long long *rects = NULL;
    size_t nr = 0;
    if (cp_rects_pv(a, pv_get(job, "clear_rects"), &rects, &nr)) return cp_fail(cp, "clear_rects: not [x0, y0, x1, y1] rects");
    const Pv *fl = pv_get(job, "fills");
    if (fl && fl->kind != PV_LIST) return cp_fail(cp, "fills: not a list");
    size_t nruns = fl ? fl->n : 0;
    CpFfRun *runs = ARENA_CALLOC(a, nruns ? nruns : 1, sizeof *runs);
    for (size_t i = 0; i < nruns; i++) {
        const Pv *r = fl->items[i], *its = r && r->kind == PV_DICT ? pv_get(r, "items") : NULL;
        const char *run = r && r->kind == PV_DICT ? cp_bf_str(r, "run") : NULL;
        if (!run || !its || its->kind != PV_LIST) return cp_fail(cp, "fills[%zu]: not {run, items}", i);
        runs[i].run = run;
        runs[i].key = cp_ff_fmt(a, "_k+00_ftall-%s_", run);
        runs[i].n = its->n;
        runs[i].items = ARENA_CALLOC(a, its->n ? its->n : 1, sizeof *runs[i].items);
        for (size_t j = 0; j < its->n; j++) {
            const Pv *it = its->items[j];
            CpFfItem *o = &runs[i].items[j];
            const Pv *ct = it && it->kind == PV_DICT ? pv_get(it, "canvas_turn") : NULL;
            o->map = it && it->kind == PV_DICT ? cp_bf_str(it, "map") : NULL;
            o->canvas_turn = ct && ct->kind == PV_STR ? ct->s : NULL;
            if (!o->map || cp_ff_rect(pv_get(it, "crop"), o->crop) || cp_ff_rect(pv_get(it, "rect"), o->rect) ||
                cp_turn_pv(pv_get(it, "turn"), &o->rot, &o->flip) || (ct && ct->kind != PV_STR && ct->kind != PV_NONE))
                return cp_fail(cp, "fills[%zu].items[%zu]: not {crop, map, rect, canvas_turn, turn}", i, j);
            if (o->canvas_turn && strcmp(o->canvas_turn, "rot180") && strcmp(o->canvas_turn, "flip_lr") &&
                strcmp(o->canvas_turn, "flip_ud"))
                return cp_fail(cp, "unknown close-up canvas turn '%s'", o->canvas_turn);
        }
    }
    char *rj = cp_bf_join(a, pack, "region.json");
    Pv *info = cp_read_json(cp, rj);
    if (!info) return CP_ERROR;
    long long h = 0, w = 0;
    if (cp_ff_int(pv_get(info, "height"), &h) || cp_ff_int(pv_get(info, "width"), &w) || h < 0 || w < 0)
        return cp_fail(cp, "%s: no height and width", rj);
    char *fd = cp_bf_join(a, pack, "ft_maps");
    char **names = NULL;
    size_t nn = 0;
    if (cp_list_tifs(a, fd, &names, &nn)) return cp_fail(cp, "cannot list %s", fd);
    /* every map and every fill's source an 8-bit one-page map, or nothing is written (Python takes the rest) */
    for (size_t i = 0; i < nn; i++)
        if (!strstr(names[i], "_k+00_base_") && cp_tif_is_u8(cp_bf_join(a, fd, names[i])) != 1)
            return cp_ff_unsupported(cp, res, "%s is not an 8-bit one-page map", names[i]);
    for (size_t i = 0; i < nruns; i++)
        for (size_t j = 0; j < runs[i].n; j++)
            if (cp_tif_is_u8(runs[i].items[j].map) != 1)
                return cp_ff_unsupported(cp, res, "%s is not an 8-bit one-page map", runs[i].items[j].map);
    /* the windows first, every one, as the caller's ft_window calls do before fit_ft_maps writes anything */
    int rc = CP_OK;
    for (size_t i = 0; i < nruns && rc == CP_OK; i++)
        for (size_t j = 0; j < runs[i].n && rc == CP_OK; j++) rc = cp_ff_window(cp, &runs[i].items[j]);
    uint8_t *valid = NULL;
    Pv *changed = pv_dict(a);
    for (size_t i = 0; i < nn && rc == CP_OK; i++) {
        if (strstr(names[i], "_k+00_base_")) continue;
        char *p = cp_bf_join(a, fd, names[i]);
        int bytes = 0;
        long long ah = 0, aw = 0;
        uint8_t *img = NULL;
        if (cp_tif_image(cp, p, &bytes, &ah, &aw, &img)) { rc = CP_ERROR; break; }
        Pv *what = pv_list(a);
        if (ah != h || aw != w) {                               /* rows a grown line added are zero */
            uint8_t *b = calloc((size_t)(h > 0 ? h : 1) * (size_t)(w > 0 ? w : 1), 1);
            if (!b) { free(img); rc = cp_fail(cp, "out of memory"); break; }
            long long hh = ah < h ? ah : h, ww = aw < w ? aw : w;
            for (long long r = 0; r < hh; r++) memcpy(b + (size_t)r * (size_t)w, img + (size_t)r * (size_t)aw, (size_t)ww);
            free(img);
            img = b;
            pv_append(a, what, pv_str(a, cp_ff_fmt(a, "%lldx%lld -> %lldx%lld", ah, aw, h, w)));
        }
        cp_clear_rects(img, h, w, rects, nr);
        if (nr) pv_append(a, what, pv_str(a, cp_ff_fmt(a, "cleared %zu rects", nr)));
        for (size_t k = 0; k < nruns && rc == CP_OK; k++) {
            if (!strstr(names[i], runs[k].key)) continue;
            for (size_t j = 0; j < runs[k].n && rc == CP_OK; j++) rc = cp_ff_put(cp, img, h, w, &runs[k].items[j]);
            pv_append(a, what, pv_str(a, cp_ff_fmt(a, "%s filled in %zu patch(es)", runs[k].run, runs[k].n)));
        }
        if (rc == CP_OK && what->n) {
            if (!valid) {                                       /* valid.png > 0, read when a map first changes */
                char *vp = cp_bf_join(a, pack, "valid.png");
                if (!cp_is_file(vp)) { free(img); rc = cp_fail(cp, "[Errno 2] No such file or directory: '%s'", vp); break; }
                PngRows pr = NULL;
                int pw = 0, ph = 0;
                if (PngRows_open(a, vp, &pr, &pw, &ph)) {
                    free(img);
                    return cp_ff_unsupported(cp, res, "%s: not a gray or 1-bit PNG", vp);   /* before any write */
                }
                if (ph != h || pw != w) {
                    PngRows_close(pr);
                    free(img);
                    rc = ph != h ? cp_fail(cp, "boolean index did not match indexed array along axis 0; size of axis is "
                                               "%lld but size of corresponding boolean axis is %d", h, ph)
                                 : cp_fail(cp, "boolean index did not match indexed array along axis 1; size of axis is "
                                               "%lld but size of corresponding boolean axis is %d", w, pw);
                    break;
                }
                valid = malloc((size_t)(h > 0 ? h : 1) * (size_t)(w > 0 ? w : 1));
                for (long long r = 0; valid && r < h; r++)
                    if (PngRows_next(pr, valid + (size_t)r * (size_t)w)) { rc = cp_fail(cp, "%s: truncated", vp); break; }
                PngRows_close(pr);
                if (!valid && rc == CP_OK) rc = cp_fail(cp, "out of memory");
                if (rc) { free(img); break; }
            }
            for (size_t q = 0; q < (size_t)h * (size_t)w; q++) if (!valid[q]) img[q] = 0;
            rc = cp_bf_write_tif(cp, p, img, h, w);
            if (rc == CP_OK) pv_set(a, changed, names[i], what);
        }
        free(img);
    }
    for (size_t i = 0; i < nruns; i++)
        for (size_t j = 0; j < runs[i].n; j++) free(runs[i].items[j].win);
    free(valid);
    if (rc) return rc;
    *res = pv_dict(a);
    pv_set(a, *res, "status", pv_str(a, "fitted"));
    pv_set(a, *res, "changed", changed);
    return CP_OK;
}

/* preview_ft_map (op "preview", capability closeup-pvft): the checked preview's map of the newest fine-tune inked on
 * the close-up -- the line's own map of that run around the box (window_of: 0 outside, none without that map), the
 * close-up's window written over its crop, 0 off the preview's papyrus -- into ft_maps/<out> */
static int cp_pvft(Cp *cp, const Pv *job, Pv **res)
{
    Arena_T a = cp->arena;
    const char *pack = cp_bf_str(job, "pack"), *out = cp_bf_str(job, "out");
    const Pv *lm = pv_get(job, "line_map"), *off = pv_get(job, "offset"), *fl = pv_get(job, "fill");
    if (!pack || !out) return cp_fail(cp, "the preview job needs pack and out");
    char *rj = cp_bf_join(a, pack, "region.json");
    Pv *info = cp_read_json(cp, rj);
    if (!info) return CP_ERROR;
    long long h = 0, w = 0, ox = 0, oy = 0;
    if (cp_ff_int(pv_get(info, "height"), &h) || cp_ff_int(pv_get(info, "width"), &w) || h < 0 || w < 0)
        return cp_fail(cp, "%s: no height and width", rj);
    const char *line_map = lm && lm->kind == PV_STR ? lm->s : NULL;
    if (line_map && (!off || off->kind != PV_LIST || off->n != 2 || cp_ff_int(off->items[0], &ox) || cp_ff_int(off->items[1], &oy)))
        return cp_fail(cp, "the preview job's line map needs its offset");
    CpFfItem it;
    memset(&it, 0, sizeof it);
    int has_fill = fl && fl->kind == PV_DICT;
    if (has_fill) {
        const Pv *ct = pv_get(fl, "canvas_turn");
        it.map = cp_bf_str(fl, "map");
        it.canvas_turn = ct && ct->kind == PV_STR ? ct->s : NULL;
        if (!it.map || cp_ff_rect(pv_get(fl, "crop"), it.crop) || cp_ff_rect(pv_get(fl, "rect"), it.rect) ||
            cp_turn_pv(pv_get(fl, "turn"), &it.rot, &it.flip))
            return cp_fail(cp, "the preview job's fill is not {crop, map, rect, canvas_turn, turn}");
    }
    if ((line_map && cp_tif_is_u8(line_map) != 1) || (has_fill && cp_tif_is_u8(it.map) != 1))
        return cp_ff_unsupported(cp, res, "a map of the preview's run is not an 8-bit one-page map");
    uint8_t *img = calloc((size_t)(h > 0 ? h : 1) * (size_t)(w > 0 ? w : 1), 1);
    if (!img) return cp_fail(cp, "out of memory");
    int rc = CP_OK;
    if (line_map) {                                             /* window_of(line map, [ox, oy, ox + w, oy + h]) */
        int bytes = 0;
        long long mh = 0, mw = 0;
        uint8_t *m = NULL;
        if (cp_tif_image(cp, line_map, &bytes, &mh, &mw, &m)) { free(img); return CP_ERROR; }
        for (long long r = 0; r < h; r++) {
            long long sr = oy + r;
            if (sr < 0 || sr >= mh) continue;
            long long c0 = ox < 0 ? -ox : 0, c1 = mw - ox < w ? mw - ox : w;
            if (c1 > c0) memcpy(img + (size_t)r * (size_t)w + (size_t)c0, m + (size_t)sr * (size_t)mw + (size_t)(ox + c0), (size_t)(c1 - c0));
        }
        free(m);
    }
    if (has_fill) {
        rc = cp_ff_window(cp, &it);
        if (rc == CP_OK) rc = cp_ff_put(cp, img, h, w, &it);
        free(it.win);
        if (rc) { free(img); return rc; }
    }
    {                                                           /* out[~(valid.png > 0)] = 0 */
        char *vp = cp_bf_join(a, pack, "valid.png");
        if (!cp_is_file(vp)) { free(img); return cp_fail(cp, "[Errno 2] No such file or directory: '%s'", vp); }
        PngRows pr = NULL;
        int pw = 0, ph = 0;
        if (PngRows_open(a, vp, &pr, &pw, &ph)) { free(img); return cp_ff_unsupported(cp, res, "%s: not a gray or 1-bit PNG", vp); }
        if (ph != h || pw != w) {
            PngRows_close(pr);
            free(img);
            return ph != h ? cp_fail(cp, "boolean index did not match indexed array along axis 0; size of axis is %lld but "
                                         "size of corresponding boolean axis is %d", h, ph)
                           : cp_fail(cp, "boolean index did not match indexed array along axis 1; size of axis is %lld but "
                                         "size of corresponding boolean axis is %d", w, pw);
        }
        uint8_t *row = malloc((size_t)(w > 0 ? w : 1));
        for (long long r = 0; row && r < h && rc == CP_OK; r++) {
            if (PngRows_next(pr, row)) { rc = cp_fail(cp, "%s: truncated", vp); break; }
            for (long long c = 0; c < w; c++) if (!row[c]) img[(size_t)r * (size_t)w + (size_t)c] = 0;
        }
        PngRows_close(pr);
        if (!row && rc == CP_OK) rc = cp_fail(cp, "out of memory");
        free(row);
        if (rc) { free(img); return rc; }
    }
    char *fd = cp_bf_join(a, pack, "ft_maps");
    if (cp_mkdir_p(fd)) { free(img); return cp_fail(cp, "cannot make %s", fd); }
    rc = cp_bf_write_tif(cp, cp_bf_join(a, fd, out), img, h, w);
    free(img);
    if (rc) return rc;
    *res = pv_dict(a);
    pv_set(a, *res, "status", pv_str(a, "written"));
    return CP_OK;
}

int CloseupPlace_ftfit(const char *job_path)
{
    Cp cp;
    memset(&cp, 0, sizeof cp);
    cp.arena = Arena_new();
    cp.log = pv_list(cp.arena);
    double t0 = ves_clock_sec();
    Pv *job = cp_read_json(&cp, job_path), *res = NULL;
    const char *schema = job ? cp_bf_str(job, "schema") : NULL, *op = job ? cp_bf_str(job, "op") : NULL;
    int rc = !job ? CP_ERROR
           : !schema || strcmp(schema, "closeup-ftfit-job-v1") ? cp_fail(&cp, "%s is not a closeup-ftfit-job-v1", job_path)
           : !op || !strcmp(op, "fit") ? cp_ftfit(&cp, job, &res)
           : !strcmp(op, "preview") ? cp_pvft(&cp, job, &res)
           : cp_fail(&cp, "unknown ft_maps operation '%s'", op);
    CpBuf out = {0};
    cb_puts(&out, "{\"schema\": \"closeup-ftfit-v1\", ");
    if (rc) { cb_puts(&out, "\"status\": \"error\", \"error\": "); pv_quote(&out, cp.error[0] ? cp.error : "unknown failure", 1); }
    else {
        cb_puts(&out, "\"status\": ");
        pv_quote(&out, cp_bf_str(res, "status"), 1);
        if (pv_get(res, "why")) { cb_puts(&out, ", \"why\": "); pv_quote(&out, cp_bf_str(res, "why"), 1); }
        if (pv_get(res, "changed")) { cb_puts(&out, ", \"changed\": "); pv_emit(&out, pv_get(res, "changed"), 1); }
    }
    cb_printf(&out, ", \"seconds\": %.3f}\n", ves_clock_sec() - t0);
    if (!out.bad && out.p) fputs(out.p, stdout);
    fflush(stdout);
    if (rc) fprintf(stderr, "closeup ftfit: %s\n", cp.error[0] ? cp.error : "unknown failure");
    free(out.p);
    Arena_dispose(&cp.arena);
    return rc || out.bad ? 1 : 0;
}

/* ------------------------------------------------------------------------------------------- the selftest */

static int cpff_tif(const char *path, long long h, long long w, int fill)
{
    uint8_t *img = malloc((size_t)(h * w));
    if (!img) return 1;
    for (long long i = 0; i < h * w; i++) img[i] = (uint8_t)(fill >= 0 ? fill : (i / w) * 10 + i % w);
    char desc[96];
    snprintf(desc, sizeof desc, "{\"shape\": [%lld, %lld]}", h, w);
    int bad = AnnPack_write_tiff(path, img, (size_t)w, (size_t)h, 0, 0, 8, desc);
    free(img);
    return bad;
}

static int cpff_read(Cp *cp, const char *path, uint8_t *img, long long h, long long w)
{
    int bytes = 0;
    long long th = 0, tw = 0;
    uint8_t *got = NULL;
    if (cp_tif_image(cp, path, &bytes, &th, &tw, &got)) return 1;
    int bad = bytes != 1 || th != h || tw != w;
    if (!bad) memcpy(img, got, (size_t)(h * w));
    free(got);
    return bad;
}

static int cpff_tif16(const char *path, long long h, long long w)
{
    TIFF *t = TIFFOpen(path, "w");
    if (!t) return 1;
    TIFFSetField(t, TIFFTAG_IMAGEWIDTH, (uint32_t)w);
    TIFFSetField(t, TIFFTAG_IMAGELENGTH, (uint32_t)h);
    TIFFSetField(t, TIFFTAG_BITSPERSAMPLE, 16);
    TIFFSetField(t, TIFFTAG_SAMPLESPERPIXEL, 1);
    TIFFSetField(t, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK);
    TIFFSetField(t, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
    TIFFSetField(t, TIFFTAG_ROWSPERSTRIP, (uint32_t)h);
    uint16_t row[64] = {0};
    int bad = w > 64;
    for (long long r = 0; !bad && r < h; r++) bad = TIFFWriteScanline(t, row, (uint32_t)r, 0) < 0;
    TIFFClose(t);
    return bad;
}

/* a line L of 6 x 8 whose papyrus stops before column 7: its run map r1 at 4 x 8 (grown), an audit map, the base map
 * (not a fine-tune's: kept); clear [0, 0, 2, 2]; r1's fill on crop [2, 1, 5, 4] from a 5 x 6 close-up map
 * (px = 10 r + c), canvas rect [1, 1, 4, 4] turned rot180, the patch turned 90 degrees */
static int cp_ftfit_selftest(const char *dir)
{
    int fails = 0;
    char ws[1100], p[1300], job[1300];
    snprintf(ws, sizeof ws, "%s/ftfit", dir);
    snprintf(p, sizeof p, "%s/regions/L/ft_maps", ws);
    if (cp_mkdir_p(p) || (snprintf(p, sizeof p, "%s/cu", ws), cp_mkdir_p(p))) { fprintf(stderr, "[selftest] ftfit: cannot make %s\n", p); return 1; }
    snprintf(p, sizeof p, "%s/regions/L/region.json", ws);
    fails += cpbf_put(p, "{\"height\": 6, \"width\": 8}");
    uint8_t v[48];
    for (int i = 0; i < 48; i++) v[i] = (uint8_t)(i % 8 != 7);
    snprintf(p, sizeof p, "%s/regions/L/valid.png", ws);
    fails += AnnPack_write_png(p, v, 8, 6, 1, NULL) != 0;
    snprintf(p, sizeof p, "%s/regions/L/ft_maps/L_k+00_ftall-r1_m.tif", ws);
    fails += cpff_tif(p, 4, 8, 9);
    snprintf(p, sizeof p, "%s/regions/L/ft_maps/L_k+00_audit_x.tif", ws);
    fails += cpff_tif(p, 6, 8, 7);
    snprintf(p, sizeof p, "%s/regions/L/ft_maps/L_k+00_base_m.tif", ws);
    fails += cpff_tif(p, 6, 8, 5);
    snprintf(p, sizeof p, "%s/cu/c_ft-r1.tif", ws);
    fails += cpff_tif(p, 5, 6, -1);
    snprintf(job, sizeof job, "%s/job.json", ws);
    {
        char text[2600];
        snprintf(text, sizeof text, "{\"schema\": \"closeup-ftfit-job-v1\", \"pack\": \"%s/regions/L\", \"clear_rects\": "
                 "[[0, 0, 2, 2]], \"fills\": [{\"run\": \"r1\", \"items\": [{\"crop\": [2, 1, 5, 4], \"map\": \"%s/cu/c_ft-r1.tif\", "
                 "\"rect\": [1, 1, 4, 4], \"canvas_turn\": \"rot180\", \"turn\": {\"rot\": 90, \"flip\": false}}]}]}", ws, ws);
        for (char *c = text; *c; c++) if (*c == '\\') *c = '/';
        fails += cpbf_put(job, text);
    }
    Cp cp;
    memset(&cp, 0, sizeof cp);
    cp.arena = Arena_new();
    Pv *jv = cp_read_json(&cp, job), *res = NULL;
    int rc = jv ? cp_ftfit(&cp, jv, &res) : CP_ERROR;
    if (rc || !res || strcmp(cp_bf_str(res, "status"), "fitted")) { fprintf(stderr, "[selftest] ftfit: %s\n", cp.error); fails++; }
    else {
        const Pv *ch = pv_get(res, "changed");
        const char *want = "{\"L_k+00_audit_x.tif\": [\"cleared 1 rects\"], \"L_k+00_ftall-r1_m.tif\": [\"4x8 -> 6x8\", "
                           "\"cleared 1 rects\", \"r1 filled in 1 patch(es)\"]}";
        CpBuf b = {0};
        pv_emit(&b, ch, 1);
        if (!b.p || strcmp(b.p, want)) { fprintf(stderr, "[selftest] ftfit changed %s\n", b.p ? b.p : "?"); fails++; }
        free(b.p);
        uint8_t m[48];
        static const uint8_t fill[3][3] = {{3, 13, 23}, {2, 12, 22}, {1, 11, 21}};    /* FT.apply(window, 90) */
        snprintf(p, sizeof p, "%s/regions/L/ft_maps/L_k+00_ftall-r1_m.tif", ws);
        if (cpff_read(&cp, p, m, 6, 8)) { fprintf(stderr, "[selftest] ftfit: cannot read %s\n", p); fails++; }
        else
            for (int r = 0; r < 6; r++)
                for (int c = 0; c < 8; c++) {
                    int e = c == 7 || r >= 4 || (r < 2 && c < 2) ? 0 : (r >= 1 && r < 4 && c >= 2 && c < 5) ? fill[r - 1][c - 2] : 9;
                    if (m[r * 8 + c] != e) { fprintf(stderr, "[selftest] ftfit r1 (%d, %d) = %d, not %d\n", r, c, m[r * 8 + c], e); fails++; }
                }
        snprintf(p, sizeof p, "%s/regions/L/ft_maps/L_k+00_audit_x.tif", ws);
        if (cpff_read(&cp, p, m, 6, 8)) fails++;
        else
            for (int i = 0; i < 48; i++)
                if (m[i] != (i % 8 == 7 || (i / 8 < 2 && i % 8 < 2) ? 0 : 7)) { fprintf(stderr, "[selftest] ftfit audit px %d = %d\n", i, m[i]); fails++; break; }
        snprintf(p, sizeof p, "%s/regions/L/ft_maps/L_k+00_base_m.tif", ws);
        if (cpff_read(&cp, p, m, 6, 8)) fails++;
        else
            for (int i = 0; i < 48; i++) if (m[i] != 5) { fprintf(stderr, "[selftest] ftfit: the base map changed\n"); fails++; break; }
    }
    /* a fill that does not fit its crop: numpy's broadcast error (the audit map before it is unchanged, so unwritten) */
    {
        char text[2600];
        snprintf(text, sizeof text, "{\"schema\": \"closeup-ftfit-job-v1\", \"pack\": \"%s/regions/L\", \"clear_rects\": [], "
                 "\"fills\": [{\"run\": \"r1\", \"items\": [{\"crop\": [2, 1, 6, 4], \"map\": \"%s/cu/c_ft-r1.tif\", "
                 "\"rect\": [1, 1, 4, 4], \"canvas_turn\": null, \"turn\": {\"rot\": 0, \"flip\": false}}]}]}", ws, ws);
        for (char *c = text; *c; c++) if (*c == '\\') *c = '/';
        fails += cpbf_put(job, text);
        cp.error[0] = 0;
        jv = cp_read_json(&cp, job);
        res = NULL;
        rc = jv ? cp_ftfit(&cp, jv, &res) : CP_OK;
        if (rc != CP_ERROR || strcmp(cp.error, "could not broadcast input array from shape (3,3) into shape (3,4)")) {
            fprintf(stderr, "[selftest] ftfit misfit: rc %d, %s\n", rc, cp.error);
            fails++;
        }
    }
    /* a 16-bit map: unsupported, nothing written */
    {
        snprintf(p, sizeof p, "%s/regions/L/ft_maps/L_k+00_wide.tif", ws);
        fails += cpff_tif16(p, 6, 8);
        cp.error[0] = 0;
        jv = cp_read_json(&cp, job);
        res = NULL;
        rc = jv ? cp_ftfit(&cp, jv, &res) : CP_ERROR;
        if (rc || !res || strcmp(cp_bf_str(res, "status"), "unsupported")) { fprintf(stderr, "[selftest] ftfit: a 16-bit map was not unsupported\n"); fails++; }
    }
    /* preview_ft_map: preview P (4 x 6, its papyrus from column 1) at (2, 1) on a 6 x 10 line map (px = 10 r + c) */
    {
        snprintf(p, sizeof p, "%s/regions/P", ws);
        fails += cp_mkdir_p(p) != 0;
        snprintf(p, sizeof p, "%s/regions/P/region.json", ws);
        fails += cpbf_put(p, "{\"height\": 4, \"width\": 6}");
        uint8_t pvv[24];
        for (int i = 0; i < 24; i++) pvv[i] = (uint8_t)(i % 6 != 0);
        snprintf(p, sizeof p, "%s/regions/P/valid.png", ws);
        fails += AnnPack_write_png(p, pvv, 6, 4, 1, NULL) != 0;
        snprintf(p, sizeof p, "%s/line_map.tif", ws);
        fails += cpff_tif(p, 6, 10, -1);
        char text[2600];
        snprintf(text, sizeof text, "{\"schema\": \"closeup-ftfit-job-v1\", \"op\": \"preview\", \"pack\": \"%s/regions/P\", "
                 "\"out\": \"P_k+00_ftall-r1_m.tif\", \"line_map\": \"%s/line_map.tif\", \"offset\": [2, 1], \"fill\": null}", ws, ws);
        for (char *c = text; *c; c++) if (*c == '\\') *c = '/';
        fails += cpbf_put(job, text);
        cp.error[0] = 0;
        jv = cp_read_json(&cp, job);
        res = NULL;
        rc = jv ? cp_pvft(&cp, jv, &res) : CP_ERROR;
        uint8_t m[24];
        snprintf(p, sizeof p, "%s/regions/P/ft_maps/P_k+00_ftall-r1_m.tif", ws);
        if (rc || cpff_read(&cp, p, m, 4, 6) || m[0] != 0 || m[1] != 13 || m[23] != 47) {    /* (r, c) <- 10 (r + 1) + c + 2 */
            fprintf(stderr, "[selftest] ftfit preview: rc %d %s (px %d %d %d)\n", rc, cp.error, m[0], m[1], m[23]);
            fails++;
        }
    }
    Arena_dispose(&cp.arena);
    fprintf(stderr, "[selftest] closeup ftfit: resize, clear, turned fill, misfit, unsupported, preview map: %s (%d failures)\n",
            fails ? "FAIL" : "PASS", fails);
    return fails;
}
