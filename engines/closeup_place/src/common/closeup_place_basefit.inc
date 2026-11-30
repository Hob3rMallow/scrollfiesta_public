/* The accept's carried base map (closeup_place.c; 2026-10-31): closeup_splice.fit_base_map in C (the user: "get
 * closeup_splice.py out of python"; why the map is carried at all: "you don't see any ink on the line if any closeups
 * have been applied to it").  A line rebuilt for a growing close-up keeps its base map: the map before the accept at
 * every staying fragment (piece, close-up, crop, source and turn unchanged), every departed and arrived fragment's
 * crop cleared, each arrived close-up filled from its checked preview's map (the same checkpoint on the same fragment)
 * or, when that preview has none, from the close-up's ink-step window (an interim map), and 0 off the papyrus;
 * base_prob.npy likewise when every arrival came from a preview, else moved aside so the basemap job infers the line;
 * the layer-reversed control carried or retired; region.json's checks as fit_base_map leaves them.  Python decides
 * the checkpoint, the ink raster, the reverse ids and the clock, and reads one line:
 *   {"schema": "closeup-basefit-v1", "status": "carried", "how": "exact" | "interim", "note"}
 *   {"schema": "closeup-basefit-v1", "status": "refused", "note"}      (nothing written: the caller retires the map)
 *   {"schema": "closeup-basefit-v1", "status": "error", "error"}       (exit 1: what raised in Python)
 * sheet_strip --closeup-basefit <job.json> */

/* --------------------------------------------------------------------------------------------- fragments */

typedef struct CpBfFrag {
    long long piece, crop[4], src[4];
    const char *closeup;                 /* f.get('closeup') when a string, else NULL */
    int rot, flip;
} CpBfFrag;

enum { CP_BF_PREVIEW, CP_BF_INK, CP_BF_EMPTY };

typedef struct CpBfFill {
    const CpBfFrag *f;
    int kind;
    char *pv_dir, *pv_map;               /* CP_BF_PREVIEW: the preview pack and its base map */
    long long pv_crop[4];                /* its fragment's crop in that pack */
    uint8_t *win;                        /* CP_BF_INK: the ink-step window as the crop sees it */
    long long wh, ww;
} CpBfFill;

static int cp_bf_frag(const Pv *f, CpBfFrag *o)
{
    memset(o, 0, sizeof *o);
    const Pv *pc = pv_get(f, "piece"), *cr = pv_get(f, "crop"), *sr = pv_get(f, "source"), *cu = pv_get(f, "closeup");
    if (!pc || !cr || cr->kind != PV_LIST || cr->n != 4 || !sr || sr->kind != PV_LIST || sr->n != 4) return -1;
    o->piece = (long long)pv_num(pc);
    for (size_t k = 0; k < 4; k++) {
        o->crop[k] = (long long)pv_num(cr->items[k]);
        o->src[k] = (long long)pv_num(sr->items[k]);
    }
    o->closeup = cu && cu->kind == PV_STR ? cu->s : NULL;
    return cp_turn_pv(pv_get(f, "turn"), &o->rot, &o->flip);
}

/* placement_key(a) == placement_key(b): piece, close-up, crop, source and turn */
static int cp_bf_same_place(const CpBfFrag *a, const CpBfFrag *b)
{
    if (a->piece != b->piece || a->rot != b->rot || a->flip != b->flip) return 0;
    if ((a->closeup == NULL) != (b->closeup == NULL) || (a->closeup && strcmp(a->closeup, b->closeup))) return 0;
    for (size_t k = 0; k < 4; k++) if (a->crop[k] != b->crop[k] || a->src[k] != b->src[k]) return 0;
    return 1;
}

static int cp_bf_in(const CpBfFrag *f, const CpBfFrag *set, size_t n)
{
    for (size_t i = 0; i < n; i++) if (cp_bf_same_place(f, &set[i])) return 1;
    return 0;
}

static int cp_bf_frags(const Pv *list, Arena_T a, CpBfFrag **out, size_t *n)
{
    *n = list && list->kind == PV_LIST ? list->n : 0;
    *out = ARENA_ALLOC(a, (*n ? *n : 1) * sizeof **out);
    for (size_t i = 0; i < *n; i++) if (cp_bf_frag(list->items[i], &(*out)[i])) return -1;
    return 0;
}

/* rects_meet: two crops share pixels */
static int cp_bf_meet(const long long *a, const long long *b)
{
    return a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3];
}

/* numpy's a[y0:y1, x0:x1] of an H x W image: the clipped bounds */
static void cp_bf_slice(const long long r[4], long long H, long long W, long long s[4])
{
    s[0] = cp_py_index(r[0], W);
    s[1] = cp_py_index(r[1], H);
    s[2] = cp_py_index(r[2], W);
    s[3] = cp_py_index(r[3], H);
    if (s[2] < s[0]) s[2] = s[0];
    if (s[3] < s[1]) s[3] = s[1];
}

/* --------------------------------------------------------------------------------------------- small files */

static char *cp_bf_join(Arena_T a, const char *dir, const char *name)
{
    size_t n = strlen(dir) + strlen(name) + 2;
    char *p = ARENA_ALLOC(a, n);
    snprintf(p, n, "%s/%s", dir, name);
    return p;
}

/* the *_k+00_base_*.tif maps of a directory, sorted (sorted(dir.glob('*_k+00_base_*.tif'))) */
static size_t cp_bf_base_tifs(Arena_T a, const char *dir, char ***out)
{
    char **names = NULL;
    size_t n = 0, k = 0;
    cp_list_tifs(a, dir, &names, &n);
    for (size_t i = 0; i < n; i++) if (strstr(names[i], "_k+00_base_")) names[k++] = names[i];
    *out = names;
    return k;
}

/* d.pop(key, None) */
static void cp_bf_pop(Pv *d, const char *key)
{
    for (size_t i = 0; d && d->kind == PV_DICT && i < d->n; i++)
        if (!strcmp(d->keys[i], key)) {
            for (size_t j = i + 1; j < d->n; j++) { d->keys[j - 1] = d->keys[j]; d->items[j - 1] = d->items[j]; }
            d->n--;
            return;
        }
}

static const char *cp_bf_str(const Pv *d, const char *key)
{
    const Pv *v = pv_get(d, key);
    return v && v->kind == PV_STR ? v->s : NULL;
}

/* write_tif: an 8-bit map as tifffile writes it (zlib strips, {"shape": [h, w]}), through a .partial file */
static int cp_bf_write_tif(Cp *cp, const char *path, const uint8_t *img, long long h, long long w)
{
    char tmp[2500], desc[96];
    snprintf(tmp, sizeof tmp, "%s.partial", path);
    snprintf(desc, sizeof desc, "{\"shape\": [%lld, %lld]}", h, w);
    if (AnnPack_write_tiff(tmp, img, (size_t)w, (size_t)h, 0, 0, 8, desc) || cp_replace(tmp, path))
        return cp_fail(cp, "cannot write %s", path);
    return CP_OK;
}

/* --------------------------------------------------------------------------------------------- the carry */

typedef struct CpBf {
    Cp *cp;
    const char *ws, *line, *d, *src, *sha, *root;
    long long h, w, h0, w0;
    CpBfFrag *departed, *arrived;
    size_t nd, na;
    CpBfFill *fills;
    const uint8_t *valid;                /* h x w, 0 / 1 */
} CpBf;

/* carried(prev): the map before the accept at its old size, the changed crops cleared, each fill written, 0 off the
 * papyrus.  fill_of gives a fill's (rows x cols) uint8 block or NULL for none; out is h x w. */
typedef int (*CpBfFillOf)(CpBf *bf, const CpBfFill *fl, const void *ctx, uint8_t **blk, long long *bh, long long *bw);

static int cp_bf_carried_u8(CpBf *bf, const uint8_t *prev, CpBfFillOf fill_of, const void *ctx, uint8_t **out)
{
    long long h = bf->h, w = bf->w;
    uint8_t *a = calloc((size_t)h * (size_t)w, 1);
    if (!a) return cp_fail(bf->cp, "out of memory");
    for (long long r = 0; r < bf->h0; r++) memcpy(a + (size_t)r * (size_t)w, prev + (size_t)r * (size_t)bf->w0, (size_t)bf->w0);
    for (size_t i = 0; i < bf->nd + bf->na; i++) {
        const CpBfFrag *f = i < bf->nd ? &bf->departed[i] : &bf->arrived[i - bf->nd];
        long long s[4];
        cp_bf_slice(f->crop, h, w, s);
        for (long long r = s[1]; r < s[3]; r++) memset(a + (size_t)r * (size_t)w + (size_t)s[0], 0, (size_t)(s[2] - s[0]));
    }
    for (size_t i = 0; i < bf->na; i++) {
        const CpBfFill *fl = &bf->fills[i];
        uint8_t *blk = NULL;
        long long bh = 0, bw = 0, s[4];
        if (fill_of(bf, fl, ctx, &blk, &bh, &bw)) { free(a); return CP_ERROR; }
        if (!blk) continue;
        cp_bf_slice(fl->f->crop, h, w, s);
        if (bh != s[3] - s[1] || bw != s[2] - s[0]) {
            free(blk);
            free(a);
            return cp_fail(bf->cp, "could not broadcast input array from shape (%lld,%lld) into shape (%lld,%lld)", bh, bw,
                           s[3] - s[1], s[2] - s[0]);
        }
        for (long long r = 0; r < bh; r++) memcpy(a + (size_t)(s[1] + r) * (size_t)w + (size_t)s[0], blk + (size_t)r * (size_t)bw, (size_t)bw);
        free(blk);
    }
    for (size_t i = 0; i < (size_t)h * (size_t)w; i++) if (!bf->valid[i]) a[i] = 0;
    *out = a;
    return CP_OK;
}

/* crop_of(a tif, crop): tifffile.imread(path)[r0:r1, c0:c1] */
static int cp_bf_tif_crop(Cp *cp, const char *path, const long long crop[4], uint8_t **blk, long long *bh, long long *bw)
{
    int bytes = 0;
    long long H = 0, W = 0, s[4];
    uint8_t *img = NULL;
    if (cp_tif_image(cp, path, &bytes, &H, &W, &img)) return CP_ERROR;
    if (bytes != 1) { free(img); return cp_fail(cp, "%s: not an 8-bit map", path); }
    cp_bf_slice(crop, H, W, s);
    *bh = s[3] - s[1];
    *bw = s[2] - s[0];
    *blk = malloc((size_t)(*bh > 0 ? *bh : 1) * (size_t)(*bw > 0 ? *bw : 1));
    if (!*blk) { free(img); return cp_fail(cp, "out of memory"); }
    for (long long r = 0; r < *bh; r++) memcpy(*blk + (size_t)r * (size_t)*bw, img + (size_t)(s[1] + r) * (size_t)W + (size_t)s[0], (size_t)*bw);
    free(img);
    return CP_OK;
}

/* the base map's fills: a preview's map, the ink-step window, or nothing */
static int cp_bf_base_fill(CpBf *bf, const CpBfFill *fl, const void *ctx, uint8_t **blk, long long *bh, long long *bw)
{
    (void)ctx;
    *blk = NULL;
    if (fl->kind == CP_BF_PREVIEW) return cp_bf_tif_crop(bf->cp, fl->pv_map, fl->pv_crop, blk, bh, bw);
    if (fl->kind != CP_BF_INK) return CP_OK;
    *blk = malloc((size_t)fl->wh * (size_t)fl->ww);
    if (!*blk) return cp_fail(bf->cp, "out of memory");
    memcpy(*blk, fl->win, (size_t)fl->wh * (size_t)fl->ww);
    *bh = fl->wh;
    *bw = fl->ww;
    return CP_OK;
}

/* the reversed control's fills: a preview's own control of the same id, else nothing */
static int cp_bf_rev_fill(CpBf *bf, const CpBfFill *fl, const void *ctx, uint8_t **blk, long long *bh, long long *bw)
{
    const char *rid = ctx;
    *blk = NULL;
    if (fl->kind != CP_BF_PREVIEW) return CP_OK;
    char *cat_p = cp_bf_join(bf->cp->arena, fl->pv_dir, "maps/catalog.json");
    Pv *pc = cp_exists(cat_p) ? cp_read_json(bf->cp, cat_p) : pv_list(bf->cp->arena);
    if (!pc) return CP_ERROR;
    for (size_t i = 0; pc->kind == PV_LIST && i < pc->n; i++) {
        const char *id = cp_bf_str(pc->items[i], "id"), *file = cp_bf_str(pc->items[i], "file");
        if (!id || strcmp(id, rid) || !file || !*file) continue;
        char *p = cp_bf_join(bf->cp->arena, fl->pv_dir, "maps");
        p = cp_bf_join(bf->cp->arena, p, file);
        if (!cp_is_file(p)) continue;
        return cp_bf_tif_crop(bf->cp, p, fl->pv_crop, blk, bh, bw);
    }
    return CP_OK;
}

/* the carried base_prob.npy, band by band (prob dtype kept; a preview's own dtype converted as astype does), and the
 * forward share (p >= 0.5 over the papyrus) it writes into checks */
static int cp_bf_prob(CpBf *bf, const char *src_npy, const char *out_npy, double *share)
{
    Cp *cp = bf->cp;
    CpNpy in, *pn = NULL;
    if (cp_npy_open(src_npy, &in) || in.ndim != 2 || (strcmp(in.descr, "<f2") && strcmp(in.descr, "<f4")))
        return cp_fail(cp, "%s is not a 2-D float16 / float32 array", src_npy);
    size_t es = !strcmp(in.descr, "<f2") ? 2 : 4, W = (size_t)bf->w;
    long long h = bf->h, B = 4096;
    FILE **pf = calloc(bf->na ? bf->na : 1, sizeof *pf);
    pn = calloc(bf->na ? bf->na : 1, sizeof *pn);
    uint8_t *band = malloc((size_t)B * W * es), *row = malloc(((size_t)bf->w + 1) * 4);
    FILE *fi = fopen(src_npy, "rb"), *fo = NULL;
    char tmp[2500], hdr[512];
    int rc = CP_OK;
    long long count = 0, n = 0;
    if (!pf || !pn || !band || !row || !fi) { rc = cp_fail(cp, "cannot read %s", src_npy); goto out; }
    for (size_t i = 0; i < bf->na; i++) {
        if (bf->fills[i].kind != CP_BF_PREVIEW) continue;
        char *p = cp_bf_join(cp->arena, bf->fills[i].pv_dir, "base_prob.npy");
        if (cp_npy_open(p, &pn[i]) || pn[i].ndim != 2 || (strcmp(pn[i].descr, "<f2") && strcmp(pn[i].descr, "<f4"))) {
            rc = cp_fail(cp, "%s is not a 2-D float16 / float32 array", p);
            goto out;
        }
        if (!(pf[i] = fopen(p, "rb"))) { rc = cp_fail(cp, "cannot read %s", p); goto out; }
    }
    size_t shp[2] = {(size_t)h, W}, hl = AnnPack_npy_header(hdr, sizeof hdr, in.descr, shp, 2);
    snprintf(tmp, sizeof tmp, "%s", out_npy);
    if (!hl || !(fo = fopen(tmp, "wb")) || fwrite(hdr, 1, hl, fo) != hl) { rc = cp_fail(cp, "cannot write %s", tmp); goto out; }
    for (long long y = 0; y < h && !rc; y += B) {
        long long nb = h - y < B ? h - y : B;
        memset(band, 0, (size_t)nb * W * es);
        for (long long r = y; r < y + nb && r < bf->h0; r++)          /* a[:h0, :w0] = prev */
            if (cp_seek64(fi, in.off + r * bf->w0 * (long long)es) ||
                fread(band + (size_t)(r - y) * W * es, es, (size_t)bf->w0, fi) != (size_t)bf->w0) { rc = cp_fail(cp, "%s: short read", src_npy); break; }
        for (size_t i = 0; i < bf->nd + bf->na && !rc; i++) {           /* the changed crops cleared */
            const CpBfFrag *f = i < bf->nd ? &bf->departed[i] : &bf->arrived[i - bf->nd];
            long long s[4];
            cp_bf_slice(f->crop, h, bf->w, s);
            for (long long r = s[1] > y ? s[1] : y; r < s[3] && r < y + nb; r++)
                memset(band + ((size_t)(r - y) * W + (size_t)s[0]) * es, 0, (size_t)(s[2] - s[0]) * es);
        }
        for (size_t i = 0; i < bf->na && !rc; i++) {                     /* each arrival from its preview */
            const CpBfFill *fl = &bf->fills[i];
            if (fl->kind != CP_BF_PREVIEW) continue;
            long long s[4], q[4];
            cp_bf_slice(fl->f->crop, h, bf->w, s);
            cp_bf_slice(fl->pv_crop, pn[i].shape[0], pn[i].shape[1], q);
            if (q[3] - q[1] != s[3] - s[1] || q[2] - q[0] != s[2] - s[0]) {
                rc = cp_fail(cp, "could not broadcast input array from shape (%lld,%lld) into shape (%lld,%lld)", q[3] - q[1],
                             q[2] - q[0], s[3] - s[1], s[2] - s[0]);
                break;
            }
            size_t pes = !strcmp(pn[i].descr, "<f2") ? 2 : 4, cols = (size_t)(s[2] - s[0]);
            for (long long r = s[1] > y ? s[1] : y; r < s[3] && r < y + nb; r++) {
                long long pr = q[1] + (r - s[1]);
                if (cp_seek64(pf[i], pn[i].off + (pr * pn[i].shape[1] + q[0]) * (long long)pes) || fread(row, pes, cols, pf[i]) != cols) {
                    rc = cp_fail(cp, "%s: short read", fl->pv_dir);
                    break;
                }
                uint8_t *dst = band + ((size_t)(r - y) * W + (size_t)s[0]) * es;
                if (pes == es) memcpy(dst, row, cols * es);
                else if (es == 4)                                         /* float16 -> float32: exact */
                    for (size_t c = 0; c < cols; c++) { uint16_t hv; memcpy(&hv, row + 2 * c, 2); float f = cp_from_half(hv); memcpy(dst + 4 * c, &f, 4); }
                else                                                      /* float32 -> float16: round half to even */
                    for (size_t c = 0; c < cols; c++) { float f; memcpy(&f, row + 4 * c, 4); uint16_t hv = cp_half(f); memcpy(dst + 2 * c, &hv, 2); }
            }
        }
        if (rc) break;
        for (long long r = 0; r < nb; r++) {                             /* zero_off_surface, and the forward share */
            const uint8_t *v = bf->valid + (size_t)(y + r) * W;
            uint8_t *p = band + (size_t)r * W * es;
            for (size_t c = 0; c < W; c++) {
                if (!v[c]) { memset(p + c * es, 0, es); continue; }
                n++;
                float f;
                if (es == 2) { uint16_t hv; memcpy(&hv, p + 2 * c, 2); f = cp_from_half(hv); }
                else memcpy(&f, p + 4 * c, 4);
                count += f >= 0.5f;
            }
        }
        if (fwrite(band, es, (size_t)nb * W, fo) != (size_t)nb * W) rc = cp_fail(cp, "cannot write %s", tmp);
    }
out:
    if (fo && fclose(fo) && !rc) rc = cp_fail(cp, "cannot write %s", tmp);
    if (fi) fclose(fi);
    for (size_t i = 0; pf && i < bf->na; i++) if (pf[i]) fclose(pf[i]);
    free(pf);
    free(pn);
    free(band);
    free(row);
    if (rc) { remove(tmp); return rc; }
    *share = n ? (double)count / (double)n : 0.0;
    return CP_OK;
}

/* the preview pack of a close-up: its served region until the accept archives it, then closeups/<id>/preview_pack */
static char *cp_bf_preview_dir(Cp *cp, const char *ws, const char *cid)
{
    Arena_T a = cp->arena;
    char *sp = cp_bf_join(a, cp_bf_join(a, cp_bf_join(a, ws, "closeups"), cid), "state.json");
    if (cp_exists(sp)) {
        Pv *st = cp_read_json(cp, sp);
        if (!st) return NULL;
        const char *name = cp_bf_str(st, "preview");
        if (name && *name) {
            char *d = cp_bf_join(a, cp_bf_join(a, ws, "regions"), name);
            if (cp_exists(cp_bf_join(a, d, "region.json"))) return d;
        }
    }
    char *d = cp_bf_join(a, cp_bf_join(a, cp_bf_join(a, ws, "closeups"), cid), "preview_pack");
    return cp_exists(cp_bf_join(a, d, "region.json")) ? d : (char *)"";
}

static void cp_bf_shape_text(char *out, size_t cap, const long long *shape, int ndim)
{
    if (ndim == 1) { snprintf(out, cap, "(%lld,)", shape[0]); return; }
    size_t k = (size_t)snprintf(out, cap, "(");
    for (int i = 0; i < ndim && k < cap; i++) k += (size_t)snprintf(out + k, cap - k, i ? ", %lld" : "%lld", shape[i]);
    if (k < cap) snprintf(out + k, cap - k, ")");
}

static int cp_bf_refuse(Cp *cp, Pv **res, const char *fmt, ...) CP_PRINTF(3, 4);
static int cp_bf_refuse(Cp *cp, Pv **res, const char *fmt, ...)
{
    char note[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(note, sizeof note, fmt, ap);
    va_end(ap);
    *res = pv_dict(cp->arena);
    pv_set(cp->arena, *res, "status", pv_str(cp->arena, "refused"));
    pv_set(cp->arena, *res, "note", pv_str(cp->arena, note));
    return CP_OK;
}

static int cp_basefit(Cp *cp, const Pv *job, Pv **res)
{
    Arena_T a = cp->arena;
    CpBf bf;
    memset(&bf, 0, sizeof bf);
    bf.cp = cp;
    const char *src_text = cp_bf_str(job, "src_text"), *ink = cp_bf_str(job, "ink_raster"), *map_tag = cp_bf_str(job, "map_tag");
    const char *rule = cp_bf_str(job, "rule"), *now = cp_bf_str(job, "now"), *stamp = cp_bf_str(job, "stamp");
    const Pv *before = pv_get(job, "before"), *rev_ids = pv_get(job, "reverse_ids");
    bf.ws = cp_bf_str(job, "ws");
    bf.line = cp_bf_str(job, "line");
    bf.src = cp_bf_str(job, "src");
    bf.sha = cp_bf_str(job, "sha");
    bf.root = cp_bf_str(job, "root");
    if (!bf.ws || !bf.line || !bf.src || !bf.sha || !bf.root || !src_text || !map_tag || !rule || !now || !stamp ||
        !before || before->kind != PV_DICT || !rev_ids || rev_ids->kind != PV_LIST)
        return cp_fail(cp, "the job lacks ws, line, src, sha, root, src_text, map_tag, rule, now, stamp, before or reverse_ids");
    bf.d = cp_bf_join(a, cp_bf_join(a, bf.ws, "regions"), bf.line);
    Pv *info = cp_read_json(cp, cp_bf_join(a, bf.d, "region.json"));
    if (!info) return CP_ERROR;
    bf.h = (long long)pv_num(pv_get(info, "height"));
    bf.w = (long long)pv_num(pv_get(info, "width"));
    bf.h0 = (long long)pv_num(pv_get(before, "height"));
    bf.w0 = (long long)pv_num(pv_get(before, "width"));
    char **tifs = NULL;
    size_t ntif = cp_bf_base_tifs(a, cp_bf_join(a, bf.src, "ft_maps"), &tifs);
    const Pv *bchecks = pv_get(before, "checks");
    const char *bsha = bchecks && bchecks->kind == PV_DICT ? cp_bf_str(bchecks, "base_sha256") : NULL;
    if (strcmp(bsha ? bsha : "", bf.sha)) return cp_bf_refuse(cp, res, "the map before the accept is not the current base checkpoint's");
    char *src_npy = cp_bf_join(a, bf.src, "base_prob.npy");
    const Pv *prior_fit = bchecks ? pv_get(bchecks, "base_fit") : NULL;
    const Pv *prior_exact = prior_fit ? pv_get(prior_fit, "exact") : NULL;
    int interim = prior_exact && prior_exact->kind == PV_BOOL && !prior_exact->i;
    int has_prob = cp_exists(src_npy);
    /* An interim display deliberately has no probability file. It remains usable on the next accept,
     * but can never certify an exact carry or suppress the pending full inference. */
    if (ntif != 1 || (!has_prob && !interim)) return cp_bf_refuse(cp, res, "no single base map with its base_prob.npy in %s", src_text);
    if (bf.h < bf.h0 || bf.w < bf.w0)
        return cp_bf_refuse(cp, res, "the line shrank (%lld x %lld -> %lld x %lld)", bf.w0, bf.h0, bf.w, bf.h);
    CpNpy np0;
    memset(&np0, 0, sizeof np0);
    if (has_prob && cp_npy_open(src_npy, &np0)) return cp_fail(cp, "cannot read %s", src_npy);
    char *old_tif = cp_bf_join(a, cp_bf_join(a, bf.src, "ft_maps"), tifs[0]);
    long long th = 0, tw = 0;
    if (cp_tif_dims(old_tif, &th, &tw)) return cp_fail(cp, "%s is not one 8-bit map", old_tif);
    if (th != bf.h0 || tw != bf.w0 || (has_prob && (np0.ndim != 2 || np0.shape[0] != bf.h0 || np0.shape[1] != bf.w0))) {
        char ps[96] = "None";
        if (has_prob) cp_bf_shape_text(ps, sizeof ps, np0.shape, np0.ndim);
        return cp_bf_refuse(cp, res, "its map is (%lld, %lld) and base_prob %s, not the %lld x %lld line it was made for", th, tw,
                            ps, bf.h0, bf.w0);
    }
    CpBfFrag *old_f = NULL, *new_f = NULL;
    size_t no = 0, nn = 0;
    if (cp_bf_frags(pv_get(before, "fragments"), a, &old_f, &no) || cp_bf_frags(pv_get(info, "fragments"), a, &new_f, &nn))
        return cp_fail(cp, "a fragment lacks piece, crop, source or a known turn");
    bf.departed = ARENA_ALLOC(a, (no ? no : 1) * sizeof *bf.departed);
    bf.arrived = ARENA_ALLOC(a, (nn ? nn : 1) * sizeof *bf.arrived);
    CpBfFrag *staying = ARENA_ALLOC(a, (nn ? nn : 1) * sizeof *staying);
    size_t ns = 0;
    for (size_t i = 0; i < no; i++) if (!cp_bf_in(&old_f[i], new_f, nn)) bf.departed[bf.nd++] = old_f[i];
    for (size_t i = 0; i < nn; i++) {
        if (!cp_bf_in(&new_f[i], old_f, no)) bf.arrived[bf.na++] = new_f[i];
        else staying[ns++] = new_f[i];
    }
    for (size_t i = 0; i < bf.na; i++)
        if (!bf.arrived[i].closeup || !*bf.arrived[i].closeup) return cp_bf_refuse(cp, res, "the rebuild placed a piece anew");
    for (size_t i = 0; i < bf.nd + bf.na; i++) {
        const CpBfFrag *c = i < bf.nd ? &bf.departed[i] : &bf.arrived[i - bf.nd];
        for (size_t k = 0; k < ns; k++)
            if (cp_bf_meet(c->crop, staying[k].crop)) return cp_bf_refuse(cp, res, "a changed fragment shares crop pixels with a staying one");
    }
    /* each arrival's fill */
    bf.fills = ARENA_CALLOC(a, bf.na ? bf.na : 1, sizeof *bf.fills);
    /* A later full inference can leave the historical base_fit note in place; its probability
     * array is authoritative once present again. */
    int exact = has_prob, rc = CP_OK;
    for (size_t i = 0; i < bf.na; i++) {
        CpBfFill *fl = &bf.fills[i];
        const CpBfFrag *f = &bf.arrived[i];
        fl->f = f;
        char *pv = cp_bf_preview_dir(cp, bf.ws, f->closeup);
        if (!pv) { rc = CP_ERROR; break; }
        Pv *pr = *pv ? cp_read_json(cp, cp_bf_join(a, pv, "region.json")) : pv_dict(a);
        if (!pr) { rc = CP_ERROR; break; }
        const Pv *pfl = pv_get(pr, "fragments");
        CpBfFrag pfs;
        memset(&pfs, 0, sizeof pfs);
        size_t npf = 0;
        for (size_t k = 0; pfl && pfl->kind == PV_LIST && k < pfl->n; k++) {
            const char *cu = cp_bf_str(pfl->items[k], "closeup");
            if (!cu || strcmp(cu, f->closeup)) continue;
            if (npf++ == 0 && cp_bf_frag(pfl->items[k], &pfs)) { rc = cp_fail(cp, "%s: a fragment lacks piece, crop, source or a known turn", pv); break; }
        }
        if (rc) break;
        char **pt = NULL;
        size_t npt = *pv ? cp_bf_base_tifs(a, cp_bf_join(a, pv, "ft_maps"), &pt) : 0;
        int same = npf == 1 && !memcmp(pfs.src, f->src, sizeof f->src) && pfs.rot == f->rot && pfs.flip == f->flip &&
                   pfs.crop[2] - pfs.crop[0] == f->crop[2] - f->crop[0] && pfs.crop[3] - pfs.crop[1] == f->crop[3] - f->crop[1];
        const Pv *pch = pv_get(pr, "checks");
        const char *psha = pch && pch->kind == PV_DICT ? cp_bf_str(pch, "base_sha256") : NULL;
        if (same && npt == 1 && cp_exists(cp_bf_join(a, pv, "base_prob.npy")) && psha && !strcmp(psha, bf.sha)) {
            fl->kind = CP_BF_PREVIEW;
            fl->pv_dir = pv;
            fl->pv_map = cp_bf_join(a, cp_bf_join(a, pv, "ft_maps"), pt[0]);
            memcpy(fl->pv_crop, pfs.crop, sizeof fl->pv_crop);
            continue;
        }
        exact = 0;
        fl->kind = CP_BF_EMPTY;
        if (ink) {                                         /* FT.apply(block_window(ink raster, cid, source), turn) */
            uint8_t *w0 = NULL;
            char keep[sizeof cp->error];
            memcpy(keep, cp->error, sizeof keep);
            if (!cp_block_window(cp, bf.root, ink, f->closeup, f->src, &w0)) {
                long long sh = f->src[3] - f->src[1], sw = f->src[2] - f->src[0];
                fl->wh = f->rot == 90 || f->rot == 270 ? sw : sh;
                fl->ww = f->rot == 90 || f->rot == 270 ? sh : sw;
                fl->win = malloc((size_t)(fl->wh * fl->ww > 0 ? fl->wh * fl->ww : 1));
                if (!fl->win) { free(w0); rc = cp_fail(cp, "out of memory"); break; }
                cp_ft_apply(w0, sh, sw, f->rot, f->flip, fl->win);
                free(w0);
                fl->kind = CP_BF_INK;
            }
            memcpy(cp->error, keep, sizeof keep);          /* a missing window is no failure: the fill is empty */
        }
    }
    uint8_t *valid = NULL, *old = NULL, *carried = NULL;
    if (rc) goto done;
    {                                                      /* valid.png > 0 */
        PngRows pr = NULL;
        int pw = 0, ph = 0;
        char *vp = cp_bf_join(a, bf.d, "valid.png");
        if (PngRows_open(a, vp, &pr, &pw, &ph)) { rc = cp_fail(cp, "cannot read %s", vp); goto done; }
        if (ph != bf.h || pw != bf.w) { PngRows_close(pr); rc = cp_fail(cp, "%s is %d x %d, the line %lld x %lld", vp, pw, ph, bf.w, bf.h); goto done; }
        valid = malloc((size_t)bf.h * (size_t)bf.w);
        for (long long r = 0; valid && r < bf.h; r++)
            if (PngRows_next(pr, valid + (size_t)r * (size_t)bf.w)) { rc = cp_fail(cp, "%s: truncated", vp); break; }
        PngRows_close(pr);
        if (!valid) rc = cp_fail(cp, "out of memory");
        if (rc) goto done;
        for (size_t i = 0; i < (size_t)bf.h * (size_t)bf.w; i++) valid[i] = valid[i] > 0;
        bf.valid = valid;
    }
    char nm[96];
    snprintf(nm, sizeof nm, "carried_%s", stamp);
    char *aside = cp_bf_join(a, cp_bf_join(a, bf.d, "superseded_base"), nm);
    {                                                      /* the base map */
        int bytes = 0;
        long long H = 0, W = 0;
        if (cp_tif_image(cp, old_tif, &bytes, &H, &W, &old)) { rc = CP_ERROR; goto done; }
        if (cp_bf_carried_u8(&bf, old, cp_bf_base_fill, NULL, &carried)) { rc = CP_ERROR; goto done; }
        free(old);
        old = NULL;
        const char *name = cp_bf_str(info, "name");
        char fn[600];
        snprintf(fn, sizeof fn, "%s_k+00_base_%s.tif", name ? name : bf.line, map_tag);
        if (cp_bf_write_tif(cp, cp_bf_join(a, cp_bf_join(a, bf.d, "ft_maps"), fn), carried, bf.h, bf.w)) { rc = CP_ERROR; goto done; }
        free(carried);
        carried = NULL;
    }
    double share = 0.0;
    char *dprob = cp_bf_join(a, bf.d, "base_prob.npy");
    if (exact) {
        char *part = cp_bf_join(a, bf.d, "base_prob.part.npy");
        if (cp_bf_prob(&bf, src_npy, part, &share)) { rc = CP_ERROR; goto done; }
        if (cp_replace(part, dprob)) { rc = cp_fail(cp, "cannot replace %s", dprob); goto done; }
    } else if (cp_exists(dprob)) {                         /* base_maps keeps a base_prob.npy of this checkpoint */
        if (cp_mkdir_p(aside) || cp_replace(dprob, cp_bf_join(a, aside, "base_prob.npy"))) { rc = cp_fail(cp, "cannot move %s aside", dprob); goto done; }
    }
    /* the layer-reversed control: carried with the changed crops cleared and an arrival from its preview's own
     * control; one of another size (made for another state of the line) leaves the catalogue */
    Pv *rev_notes = pv_list(a);
    {
        char *cat_p = cp_bf_join(a, bf.d, "maps/catalog.json");
        Pv *cat = cp_exists(cat_p) ? cp_read_json(cp, cat_p) : pv_list(a);
        if (!cat) { rc = CP_ERROR; goto done; }
        if (cat->kind != PV_LIST) { rc = cp_fail(cp, "%s is not a list", cat_p); goto done; }
        Pv *keep = pv_list(a);
        for (size_t i = 0; i < cat->n; i++) {
            Pv *e = cat->items[i];
            const char *id = cp_bf_str(e, "id"), *file = cp_bf_str(e, "file");
            int is_rev = 0;
            for (size_t k = 0; id && k < rev_ids->n; k++) is_rev |= rev_ids->items[k]->kind == PV_STR && !strcmp(rev_ids->items[k]->s, id);
            char *p = cp_bf_join(a, cp_bf_join(a, bf.d, "maps"), file ? file : "");
            if (!is_rev || !file || !*file || !cp_is_file(p)) { pv_append(a, keep, e); continue; }
            int bytes = 0;
            long long H = 0, W = 0;
            uint8_t *r = NULL;
            if (cp_tif_image(cp, p, &bytes, &H, &W, &r)) { rc = CP_ERROR; goto done; }
            if (bytes != 1) { free(r); rc = cp_fail(cp, "%s: not an 8-bit map", p); goto done; }
            char note[400];
            if (H != bf.h0 || W != bf.w0) {
                free(r);
                const char *base = strrchr(file, '/');
                base = base ? base + 1 : file;
                if (cp_mkdir_p(aside) || cp_replace(p, cp_bf_join(a, aside, base))) { rc = cp_fail(cp, "cannot move %s aside", p); goto done; }
                snprintf(note, sizeof note, "%s %lld x %lld retired", id, W, H);
                pv_append(a, rev_notes, pv_str(a, note));
                continue;
            }
            int bad = cp_bf_carried_u8(&bf, r, cp_bf_rev_fill, id, &carried);
            free(r);
            if (bad || cp_bf_write_tif(cp, p, carried, bf.h, bf.w)) { rc = CP_ERROR; goto done; }
            free(carried);
            carried = NULL;
            pv_append(a, keep, e);
            snprintf(note, sizeof note, "%s carried", id);
            pv_append(a, rev_notes, pv_str(a, note));
        }
        if (keep->n != cat->n && cp_write_h(cp, cat_p, keep)) { rc = CP_ERROR; goto done; }
    }
    {                                                      /* region.json: what was carried */
        Pv *ch = pv_get(info, "checks");
        if (!ch) { ch = pv_dict(a); pv_set(a, info, "checks", ch); }
        if (ch->kind != PV_DICT) { rc = cp_fail(cp, "region.json's checks is not a dict"); goto done; }
        pv_set(a, ch, "base_sha256", pv_str(a, bf.sha));
        const char *copy[] = {"base_source", "base_vs_published_bq_pearson"};
        for (size_t k = 0; k < 2; k++) {
            Pv *v = bchecks && bchecks->kind == PV_DICT ? pv_get(bchecks, copy[k]) : NULL;
            if (v) pv_set(a, ch, copy[k], v);
        }
        cp_bf_pop(ch, "forward_share_ge_05");
        cp_bf_pop(ch, "reverse_share_ge_05");
        cp_bf_pop(ch, "reverse_control");
        if (exact) pv_set(a, ch, "forward_share_ge_05", pv_float(a, share));
        Pv *fit = pv_dict(a), *dep = pv_list(a), *arr = pv_list(a);
        char t[96];
        for (size_t i = 0; i < bf.nd; i++) {
            Pv *x = pv_list(a);
            pv_append(a, x, pv_int(a, bf.departed[i].piece));
            pv_append(a, x, bf.departed[i].closeup ? pv_str(a, bf.departed[i].closeup) : pv_none(a));
            pv_append(a, dep, x);
        }
        static const char *kinds[] = {"preview", "ink window", "empty"};
        for (size_t i = 0; i < bf.na; i++) {
            Pv *x = pv_list(a);
            pv_append(a, x, pv_str(a, bf.arrived[i].closeup));
            pv_append(a, x, pv_str(a, kinds[bf.fills[i].kind]));
            pv_append(a, arr, x);
        }
        pv_set(a, fit, "rule", pv_str(a, rule));
        pv_set(a, fit, "utc", pv_str(a, now));
        pv_set(a, fit, "exact", pv_bool(a, exact));
        snprintf(t, sizeof t, "%lld x %lld", bf.w0, bf.h0);
        pv_set(a, fit, "before", pv_str(a, t));
        snprintf(t, sizeof t, "%lld x %lld", bf.w, bf.h);
        pv_set(a, fit, "after", pv_str(a, t));
        pv_set(a, fit, "departed", dep);
        pv_set(a, fit, "arrived", arr);
        pv_set(a, fit, "reverse", rev_notes);
        pv_set(a, ch, "base_fit", fit);
        if (cp_write_h(cp, cp_bf_join(a, bf.d, "region.json"), info)) { rc = CP_ERROR; goto done; }
        CpBuf note = {0};
        cb_printf(&note, "%zu departed, %zu arrived (", bf.nd, bf.na);
        for (size_t i = 0; i < bf.na; i++) cb_printf(&note, "%s%s: %s", i ? ", " : "", bf.arrived[i].closeup, kinds[bf.fills[i].kind]);
        cb_printf(&note, "%s)", bf.na ? "" : "none");
        for (size_t i = 0; i < rev_notes->n; i++) cb_printf(&note, "%s%s", i ? ", " : "; reverse control: ", rev_notes->items[i]->s);
        *res = pv_dict(a);
        pv_set(a, *res, "status", pv_str(a, "carried"));
        pv_set(a, *res, "how", pv_str(a, exact ? "exact" : "interim"));
        pv_set(a, *res, "note", pv_str(a, note.p && !note.bad ? note.p : ""));
        free(note.p);
    }
done:
    for (size_t i = 0; bf.fills && i < bf.na; i++) free(bf.fills[i].win);
    free(valid);
    free(old);
    free(carried);
    return rc;
}

int CloseupPlace_basefit(const char *job_path)
{
    Cp cp;
    memset(&cp, 0, sizeof cp);
    cp.arena = Arena_new();
    cp.log = pv_list(cp.arena);
    double t0 = ves_clock_sec();
    Pv *job = cp_read_json(&cp, job_path), *res = NULL;
    const char *schema = job ? cp_bf_str(job, "schema") : NULL;
    int rc = !job ? CP_ERROR : !schema || strcmp(schema, "closeup-basefit-job-v1") ? cp_fail(&cp, "%s is not a closeup-basefit-job-v1", job_path)
                                                                                   : cp_basefit(&cp, job, &res);
    CpBuf out = {0};
    cb_puts(&out, "{\"schema\": \"closeup-basefit-v1\", ");
    if (rc) { cb_puts(&out, "\"status\": \"error\", \"error\": "); pv_quote(&out, cp.error[0] ? cp.error : "unknown failure", 1); }
    else {
        cb_puts(&out, "\"status\": ");
        pv_quote(&out, cp_bf_str(res, "status"), 1);
        if (pv_get(res, "how")) { cb_puts(&out, ", \"how\": "); pv_quote(&out, cp_bf_str(res, "how"), 1); }
        cb_puts(&out, ", \"note\": ");
        pv_quote(&out, cp_bf_str(res, "note"), 1);
    }
    cb_printf(&out, ", \"seconds\": %.3f}\n", ves_clock_sec() - t0);
    if (!out.bad && out.p) fputs(out.p, stdout);
    fflush(stdout);
    if (rc) fprintf(stderr, "closeup basefit: %s\n", cp.error[0] ? cp.error : "unknown failure");
    free(out.p);
    Arena_dispose(&cp.arena);
    return rc || out.bad ? 1 : 0;
}

/* ------------------------------------------------------------------------------------------- the selftest */

static int cpbf_put(const char *path, const char *text)
{
    FILE *fp = fopen(path, "wb");
    if (!fp) return 1;
    int bad = fputs(text, fp) < 0;
    return fclose(fp) != 0 || bad;
}

/* a line L grown from 8 x 4 to 10 x 6: piece 1 stays at [0, 0, 4, 4], piece 2 at [5, 0, 8, 4] departs and close-up
 * cuA arrives at [5, 0, 9, 4] (its checked preview P holds it at [1, 1, 5, 5]); two papyrus pixels are off */
static int cpbf_scene(const char *ws, const char *sha, int preview_prob)
{
    char p[1400], rev[64];
    const char *dirs[] = {"", "/regions", "/regions/L", "/regions/L/ft_maps", "/regions/L/maps", "/regions/P", "/regions/P/ft_maps",
                          "/regions/P/maps", "/closeups", "/closeups/cuA"};
    for (size_t k = 0; k < sizeof dirs / sizeof *dirs; k++) {
        snprintf(p, sizeof p, "%s%s", ws, dirs[k]);
        if (cp_mkdir_p(p)) return 1;
    }
    uint8_t old[32], rv[32], pm[36], prv[36], valid[60];
    uint16_t op[32], pp[36];
    for (int i = 0; i < 32; i++) { old[i] = (uint8_t)(10 + i); rv[i] = (uint8_t)(200 + i % 50); op[i] = cp_half((float)i / 32.0f); }
    for (int i = 0; i < 36; i++) { pm[i] = (uint8_t)(100 + i); prv[i] = 50; pp[i] = cp_half(0.75f); }
    memset(valid, 1, sizeof valid);
    valid[0] = 0;
    valid[59] = 0;
    size_t s48[2] = {4, 8}, s66[2] = {6, 6};
    int bad = 0;
    snprintf(p, sizeof p, "%s/regions/L/ft_maps/L_k+00_base_readerv2bq.tif", ws);
    bad |= AnnPack_write_tiff(p, old, 8, 4, 0, 0, 8, "{\"shape\": [4, 8]}");
    snprintf(p, sizeof p, "%s/regions/L/base_prob.npy", ws);
    bad |= AnnPack_write_npy(p, op, sizeof op, "<f2", s48, 2);
    snprintf(p, sizeof p, "%s/regions/L/valid.png", ws);
    bad |= AnnPack_write_png(p, valid, 10, 6, 1, NULL);
    snprintf(p, sizeof p, "%s/regions/L/maps/rev.tif", ws);
    bad |= AnnPack_write_tiff(p, rv, 8, 4, 0, 0, 8, "{\"shape\": [4, 8]}");
    snprintf(rev, sizeof rev, "base_reverse_%.12s", sha);
    char cat[400];
    snprintf(cat, sizeof cat, "[{\"id\": \"%s\", \"file\": \"rev.tif\"}, {\"id\": \"rv2_bq\", \"file\": \"bq.tif\"}]", rev);
    snprintf(p, sizeof p, "%s/regions/L/maps/catalog.json", ws);
    bad |= cpbf_put(p, cat);
    snprintf(p, sizeof p, "%s/regions/L/region.json", ws);
    bad |= cpbf_put(p, "{\"name\": \"L\", \"height\": 6, \"width\": 10, \"fragments\": [{\"piece\": 1, \"crop\": [0, 0, 4, 4], "
                       "\"source\": [0, 0, 4, 4]}, {\"piece\": 7, \"closeup\": \"cuA\", \"crop\": [5, 0, 9, 4], \"source\": [100, 0, "
                       "104, 4]}], \"checks\": {\"base_sha256\": \"stale\", \"reverse_control\": \"x\", \"forward_share_ge_05\": 0.5}}");
    snprintf(p, sizeof p, "%s/regions/P/ft_maps/P_k+00_base_readerv2bq.tif", ws);
    bad |= AnnPack_write_tiff(p, pm, 6, 6, 0, 0, 8, "{\"shape\": [6, 6]}");
    if (preview_prob) {
        snprintf(p, sizeof p, "%s/regions/P/base_prob.npy", ws);
        bad |= AnnPack_write_npy(p, pp, sizeof pp, "<f2", s66, 2);
    }
    snprintf(p, sizeof p, "%s/regions/P/maps/prev.tif", ws);
    bad |= AnnPack_write_tiff(p, prv, 6, 6, 0, 0, 8, "{\"shape\": [6, 6]}");
    snprintf(cat, sizeof cat, "[{\"id\": \"%s\", \"file\": \"prev.tif\"}]", rev);
    snprintf(p, sizeof p, "%s/regions/P/maps/catalog.json", ws);
    bad |= cpbf_put(p, cat);
    char reg[600];
    snprintf(reg, sizeof reg, "{\"name\": \"P\", \"height\": 6, \"width\": 6, \"fragments\": [{\"piece\": 9, \"closeup\": \"cuA\", \"crop\": "
                              "[1, 1, 5, 5], \"source\": [100, 0, 104, 4]}], \"checks\": {\"base_sha256\": \"%s\"}}", sha);
    snprintf(p, sizeof p, "%s/regions/P/region.json", ws);
    bad |= cpbf_put(p, reg);
    snprintf(p, sizeof p, "%s/closeups/cuA/state.json", ws);
    bad |= cpbf_put(p, "{\"preview\": \"P\"}");
    return bad;
}

static int cpbf_run(Arena_T a, const char *dir, const char *ws, const char *sha, const char *before_sha, Pv **res)
{
    char job[3000], p[1400];
    snprintf(job, sizeof job,
             "{\"schema\": \"closeup-basefit-job-v1\", \"ws\": \"%s\", \"line\": \"L\", \"src\": \"%s/regions/L\", \"src_text\": \"L\", "
             "\"sha\": \"%s\", \"root\": \"%s\", \"ink_raster\": null, \"map_tag\": \"readerv2bq\", \"reverse_ids\": [\"base_reverse_%.12s\"], "
             "\"rule\": \"R\", \"now\": \"T\", \"stamp\": \"S\", \"before\": {\"name\": \"L\", \"height\": 4, \"width\": 8, \"fragments\": "
             "[{\"piece\": 1, \"crop\": [0, 0, 4, 4], \"source\": [0, 0, 4, 4]}, {\"piece\": 2, \"crop\": [5, 0, 8, 4], \"source\": [20, 0, 23, "
             "4]}], \"checks\": {\"base_sha256\": \"%s\", \"base_source\": \"bs\"}}}",
             ws, ws, sha, dir, sha, before_sha);
    snprintf(p, sizeof p, "%s/job.json", dir);
    if (cpbf_put(p, job)) return 1;
    Cp cp;
    memset(&cp, 0, sizeof cp);
    cp.arena = a;
    cp.log = pv_list(a);
    Pv *j = cp_read_json(&cp, p);
    if (!j || cp_basefit(&cp, j, res)) { fprintf(stderr, "[selftest] closeup basefit: %s\n", cp.error); return 1; }
    return 0;
}

static int cp_basefit_selftest(const char *dir)
{
    Arena_T a = Arena_new();
    const char *sha = "0123456789abcdef0123456789abcdef";
    char ws[1200], p[1400];
    int fails = 0;
    Pv *res = NULL;
    Cp cp;
    memset(&cp, 0, sizeof cp);
    cp.arena = a;
    /* exact: every arrival from its preview */
    snprintf(ws, sizeof ws, "%s/basefit_exact", dir);
    if (cpbf_scene(ws, sha, 1) || cpbf_run(a, dir, ws, sha, sha, &res)) { Arena_dispose(&a); return 1; }
    const char *how = cp_bf_str(res, "how"), *note = cp_bf_str(res, "note");
    fails += !how || strcmp(how, "exact");
    fails += !note || strcmp(note, "1 departed, 1 arrived (cuA: preview); reverse control: base_reverse_0123456789ab carried");
    int bytes = 0;
    long long H = 0, W = 0;
    uint8_t *img = NULL;
    snprintf(p, sizeof p, "%s/regions/L/ft_maps/L_k+00_base_readerv2bq.tif", ws);
    if (cp_tif_image(&cp, p, &bytes, &H, &W, &img) || H != 6 || W != 10) fails++;
    else {
        fails += img[0] != 0;                              /* off the papyrus */
        fails += img[1 * 10 + 1] != 10 + 9;                /* staying */
        fails += img[2 * 10 + 4] != 10 + 20;               /* outside every fragment: kept */
        fails += img[0 * 10 + 6] != 100 + 6 + 2;           /* cuA from P's crop [1, 1, 5, 5] */
        fails += img[3 * 10 + 8] != 100 + 4 * 6 + 4;
        fails += img[2 * 10 + 5] != 100 + 3 * 6 + 1;
        fails += img[4 * 10 + 6] != 0 || img[5 * 10 + 3] != 0;   /* the rows the line grew */
    }
    free(img);
    img = NULL;
    snprintf(p, sizeof p, "%s/regions/L/maps/rev.tif", ws);
    if (cp_tif_image(&cp, p, &bytes, &H, &W, &img) || H != 6 || W != 10) fails++;
    else fails += img[0 * 10 + 6] != 50 || img[1 * 10 + 1] != 200 + 9 || img[1 * 10 + 7] != 50 || img[5 * 10 + 1] != 0;
    free(img);
    CpNpy np1;
    snprintf(p, sizeof p, "%s/regions/L/base_prob.npy", ws);
    if (cp_npy_open(p, &np1) || np1.ndim != 2 || np1.shape[0] != 6 || np1.shape[1] != 10 || strcmp(np1.descr, "<f2")) fails++;
    else {
        uint16_t pr[60];
        FILE *fp = fopen(p, "rb");
        if (!fp || cp_seek64(fp, np1.off) || fread(pr, 2, 60, fp) != 60) fails++;
        else {
            fails += pr[0] != 0 || pr[1 * 10 + 1] != cp_half(9.0f / 32.0f) || pr[0 * 10 + 6] != cp_half(0.75f) || pr[5 * 10 + 5] != 0;
            fails += pr[2 * 10 + 6] != cp_half(0.75f) || pr[2 * 10 + 4] != cp_half(20.0f / 32.0f);
        }
        if (fp) fclose(fp);
    }
    snprintf(p, sizeof p, "%s/regions/L/region.json", ws);
    Pv *info = cp_read_json(&cp, p);
    const Pv *ch = info ? pv_get(info, "checks") : NULL, *fit = ch ? pv_get(ch, "base_fit") : NULL;
    const Pv *share = ch ? pv_get(ch, "forward_share_ge_05") : NULL;
    fails += !ch || !cp_bf_str(ch, "base_sha256") || strcmp(cp_bf_str(ch, "base_sha256"), sha) || pv_get(ch, "reverse_control") != NULL;
    fails += !share || share->kind != PV_FLOAT || share->f != 26.0 / 58.0;     /* 16 of cuA + 10 staying >= 0.5 of 58 */
    fails += !ch || !cp_bf_str(ch, "base_source") || strcmp(cp_bf_str(ch, "base_source"), "bs");
    fails += !ch || ch->n != 4 || strcmp(ch->keys[0], "base_sha256") || strcmp(ch->keys[3], "base_fit");
    fails += !fit || !pv_get(fit, "exact") || !pv_get(fit, "exact")->i || strcmp(pv_text(a, pv_get(fit, "departed"), 1), "[[2, null]]") ||
             strcmp(pv_text(a, pv_get(fit, "arrived"), 1), "[[\"cuA\", \"preview\"]]");
    /* interim: the preview has no base_prob.npy -> the map carried, base_prob.npy moved aside for the basemap job */
    snprintf(ws, sizeof ws, "%s/basefit_interim", dir);
    if (cpbf_scene(ws, sha, 0) || cpbf_run(a, dir, ws, sha, sha, &res)) { Arena_dispose(&a); return fails + 1; }
    how = cp_bf_str(res, "how");
    note = cp_bf_str(res, "note");
    fails += !how || strcmp(how, "interim");
    fails += !note || strcmp(note, "1 departed, 1 arrived (cuA: empty); reverse control: base_reverse_0123456789ab carried");
    snprintf(p, sizeof p, "%s/regions/L/base_prob.npy", ws);
    fails += cp_exists(p);
    snprintf(p, sizeof p, "%s/regions/L/superseded_base/carried_S/base_prob.npy", ws);
    fails += !cp_exists(p);
    snprintf(p, sizeof p, "%s/regions/L/ft_maps/L_k+00_base_readerv2bq.tif", ws);
    img = NULL;
    if (cp_tif_image(&cp, p, &bytes, &H, &W, &img) || H != 6 || W != 10) fails++;
    else fails += img[0 * 10 + 6] != 0 || img[1 * 10 + 1] != 10 + 9;   /* cuA without a fill: cleared */
    free(img);
    snprintf(p, sizeof p, "%s/regions/L/region.json", ws);
    info = cp_read_json(&cp, p);
    ch = info ? pv_get(info, "checks") : NULL;
    fails += !ch || pv_get(ch, "forward_share_ge_05") != NULL || !pv_get(ch, "base_fit") || pv_get(pv_get(ch, "base_fit"), "exact")->i;
    /* A second accept while re-inking is queued must carry the interim map again. No arrivals here:
     * every displayed pixel stays, and the missing probability file must not become an exact map. */
    snprintf(p, sizeof p, "%s/job.json", dir);
    Pv *again = cp_read_json(&cp, p);
    if (!again || !info) fails++;
    else {
        pv_set(a, again, "before", info);
        if (cp_basefit(&cp, again, &res)) fails++;
        else {
            how = cp_bf_str(res, "how");
            fails += !how || strcmp(how, "interim");
        }
        snprintf(p, sizeof p, "%s/regions/L/base_prob.npy", ws);
        fails += cp_exists(p);
        snprintf(p, sizeof p, "%s/regions/L/ft_maps/L_k+00_base_readerv2bq.tif", ws);
        img = NULL;
        if (cp_tif_image(&cp, p, &bytes, &H, &W, &img) || H != 6 || W != 10) fails++;
        else fails += img[0] != 0 || img[1 * 10 + 1] != 19 || img[0 * 10 + 6] != 0;
        free(img);
    }
    /* refused: the map before the accept is another checkpoint's; nothing written */
    snprintf(ws, sizeof ws, "%s/basefit_refused", dir);
    if (cpbf_scene(ws, sha, 1) || cpbf_run(a, dir, ws, sha, "other", &res)) { Arena_dispose(&a); return fails + 1; }
    fails += strcmp(cp_bf_str(res, "status"), "refused") || strcmp(cp_bf_str(res, "note"), "the map before the accept is not the current base checkpoint's");
    snprintf(p, sizeof p, "%s/regions/L/region.json", ws);
    info = cp_read_json(&cp, p);
    fails += !info || strcmp(cp_bf_str(pv_get(info, "checks"), "base_sha256"), "stale");
    fprintf(stderr, "[selftest] closeup basefit: exact, interim and refused carries: %s (%d failures)\n", fails ? "FAIL" : "PASS", fails);
    Arena_dispose(&a);
    return fails;
}
