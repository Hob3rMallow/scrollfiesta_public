/* The close-up stage's signal audit (closeup_place.c; 2026-10-28, phase 3 of the stage port): does the close-up carry
 * the strip's signal at the strip's scale -- closeup_splice.signal_audit with closeup_signal_geometry, step for step.
 * numpy's evaluation is kept where it decides values: pairwise sums for means and deviations, einsum's lane order,
 * np.percentile's lerp, np.interp, np.arange's fill, OpenBLAS's ddot (np_dot) and NaN-propagating maxima. Only
 * np.corrcoef's covariance (OpenBLAS dsyrk) sums in another order: those values agree to the record's rounding.
 * sheet_strip --closeup-audit <job.json>:
 *   {"schema": "closeup-audit-v1", "status": "audited" | "error", "audit", "log"}
 * The record (with its problems) is written where the job says (signal_audit.json). */

/* ------------------------------------------------------------------------------------------- numpy statistics */

/* The published tolerance is inclusive. fabs(value - 1) rounds 0.97's
 * difference above 0.03 and falsely rejects a value exactly on the bound. */
static int cp_audit_ratio_outside(double value, double tolerance)
{
    return value < 1.0 - tolerance || value > 1.0 + tolerance;
}

static double np_mean(const double *a, size_t n) { return np_sum(a, n) / (double)n; }

/* np.var (numpy's _var: the pairwise mean of the squared deviations from the pairwise mean) */
static double np_var(const double *a, size_t n)
{
    if (!n) return NAN;
    double m = np_mean(a, n);
    double *d = malloc(n * sizeof *d);
    if (!d) return NAN;
    for (size_t i = 0; i < n; i++) { double x = a[i] - m; d[i] = x * x; }
    double v = np_sum(d, n) / (double)n;
    free(d);
    return v;
}

static double np_std(const double *a, size_t n) { return sqrt(np_var(a, n)); }

/* np.maximum(x, 0.0): NaN stays NaN */
static double np_max0(double x) { return isnan(x) ? x : x < 0.0 ? 0.0 : x; }

/* np.percentile of sorted values ('linear': numpy's _lerp at q / 100 * (n - 1)) */
static double np_percentile_sorted(const double *s, size_t n, double q)
{
    double vi = (q / 100.0) * (double)(n - 1), lo = floor(vi), g = vi - lo;
    size_t i = (size_t)lo;
    if (i + 1 >= n) return s[n - 1];
    double a = s[i], b = s[i + 1], d = b - a;
    return g >= 0.5 ? b - d * (1.0 - g) : a + d * g;
}

/* closeup_splice.pcts: the finite values' percentiles, rounded to 4; None when there are none */
static Pv *cp_pcts(Arena_T a, const double *x, size_t n, const double *qs, size_t nq)
{
    double *s = malloc((n ? n : 1) * sizeof *s);
    size_t m = 0;
    if (!s) return pv_none(a);
    for (size_t i = 0; i < n; i++) if (isfinite(x[i])) s[m++] = x[i];
    if (!m) { free(s); return pv_none(a); }
    qsort(s, m, sizeof *s, cp_cmp_double);
    Pv *l = pv_list(a);
    for (size_t k = 0; k < nq; k++) pv_append(a, l, pv_float(a, py_round(np_percentile_sorted(s, m, qs[k]), 4)));
    free(s);
    return l;
}

static const double CP_Q4[4] = {5, 50, 95, 99}, CP_Q3[3] = {5, 50, 95};

/* np.interp(x, arange(n), fp) */
static double np_interp_k(double x, const double *fp, size_t n)
{
    if (isnan(x)) return x;
    if (x < 0.0) return fp[0];
    if (x > (double)(n - 1)) return fp[n - 1];
    size_t j = (size_t)floor(x);
    if (j >= n - 1) return fp[n - 1];
    if ((double)j == x) return fp[j];
    double slope = (fp[j + 1] - fp[j]) / ((double)(j + 1) - (double)j);
    double r = slope * (x - (double)j) + fp[j];
    if (isnan(r)) {
        r = slope * (x - (double)(j + 1)) + fp[j + 1];
        if (isnan(r) && fp[j] == fp[j + 1]) r = fp[j];
    }
    return r;
}

/* np.arange(start, stop, step) as numpy fills it: v0 = start, v1 = start + step, then start + i ((start + step) - start) */
static size_t np_arange(double start, double stop, double step, double *out, size_t cap)
{
    double len = ceil((stop - start) / step);
    size_t n = len > 0 ? (size_t)len : 0;
    if (n > cap) n = cap;
    if (n > 0) out[0] = start;
    if (n > 1) out[1] = start + step;
    double delta = (start + step) - start;
    for (size_t i = 2; i < n; i++) out[i] = start + (double)i * delta;
    return n;
}

/* closeup_splice.depth_scale: the close-up's mean layer profile mb against the strip's ma (s 0.70..1.40,
 * t -3..3; a least-squares intensity map per (s, t)). Refine scale and offset together: the coarse 0.1-layer
 * offset grid can bias scale across the unchanged 3% audit bound. Final resolution: 1e-6 scale, 1e-5 layers. */
static Pv *cp_depth_scale(Arena_T a, const double *ma, const double *mb, size_t n)
{
    Pv *d = pv_dict(a);
    if (np_std(ma, n) == 0 || np_std(mb, n) == 0) { pv_set(a, d, "scale", pv_none(a)); return d; }
    double c = ((double)n - 1) / 2.0, sv[128], tv[128], ss = 0.01, ts = 0.1;
    size_t ns = np_arange(0.70, 1.4001, 0.01, sv, 128), nt = np_arange(-3.0, 3.0001, 0.1, tv, 128);
    double *f = malloc(n * sizeof *f), *y = malloc(n * sizeof *y), *fd = malloc(n * sizeof *fd), *yd = malloc(n * sizeof *yd),
           *rs = malloc(n * sizeof *rs);
    double be = INFINITY, bs = NAN, bt = NAN, bg = NAN;
    int found = 0;
    for (int level = 0; f && y && fd && yd && rs && level < 5; level++) {
        if (level) {
            if (!found) break;
            ss *= 0.1;
            ts *= 0.1;
            ns = np_arange(fmax(0.70, bs - 20 * ss), fmin(1.40, bs + 20 * ss) + ss * 0.25, ss, sv, 128);
            nt = np_arange(fmax(-3.0, bt - 20 * ts), fmin(3.0, bt + 20 * ts) + ts * 0.25, ts, tv, 128);
        }
        for (size_t i = 0; i < ns; i++)
          for (size_t j = 0; j < nt; j++) {
            size_t m = 0;
            for (size_t k = 0; k < n; k++) {
                double x = (c + ((double)k - c) * sv[i]) + tv[j];
                if (!(x >= 0 && x <= (double)(n - 1))) continue;
                f[m] = np_interp_k(x, ma, n);
                y[m] = mb[k];
                m++;
            }
            if (m < (n + 1) / 2) continue;
            double mf = np_mean(f, m), my = np_mean(y, m);
            for (size_t k = 0; k < m; k++) { fd[k] = f[k] - mf; yd[k] = y[k] - my; }
            double vf = np_dot(fd, fd, m), g = vf > 0 ? np_dot(fd, yd, m) / vf : 0.0;
            if (g <= 0) continue;
            for (size_t k = 0; k < m; k++) { double r = yd[k] - g * fd[k]; rs[k] = r * r; }
            double e = np_mean(rs, m);
            if (e < be - 1e-12) { be = e; bs = sv[i]; bt = tv[j]; bg = g; found = 1; }
          }
    }
    free(f); free(y); free(fd); free(yd); free(rs);
    if (!found) { pv_set(a, d, "scale", pv_none(a)); return d; }
    pv_set(a, d, "scale", pv_float(a, py_round(bs, 6)));
    pv_set(a, d, "offset_layers", pv_float(a, py_round(bt, 5)));
    pv_set(a, d, "gain", pv_float(a, py_round(bg, 4)));
    pv_set(a, d, "rms", pv_float(a, py_round(pow(be / np_var(mb, n), 0.5), 4)));
    Pv *sp = pv_list(a), *cpf = pv_list(a);
    for (size_t k = 0; k < n; k++) { pv_append(a, sp, pv_float(a, py_round(ma[k], 2))); pv_append(a, cpf, pv_float(a, py_round(mb[k], 2))); }
    pv_set(a, d, "strip_profile", sp);
    pv_set(a, d, "closeup_profile", cpf);
    return d;
}

/* closeup_splice.spread_match: b (the close-up) against a (the strip) at the same papyrus */
static Pv *cp_spread_match(Arena_T a, const double *x, const double *y, size_t n)
{
    Pv *d = pv_dict(a);
    pv_set(a, d, "n", pv_int(a, (long long)n));
    if (n < 2) return d;
    double sa = np_std(x, n), sb = np_std(y, n);
    if (sa == 0) return d;
    double *s = malloc(n * sizeof *s), qa[3], qb[3], q3[3] = {25, 50, 75};
    if (!s) return d;
    memcpy(s, x, n * sizeof *s);
    qsort(s, n, sizeof *s, cp_cmp_double);
    for (int k = 0; k < 3; k++) qa[k] = np_percentile_sorted(s, n, q3[k]);
    memcpy(s, y, n * sizeof *s);
    qsort(s, n, sizeof *s, cp_cmp_double);
    for (int k = 0; k < 3; k++) qb[k] = np_percentile_sorted(s, n, q3[k]);
    free(s);
    double iqr = qa[2] - qa[0];
    iqr = 1e-9 > iqr ? 1e-9 : iqr;                                     /* Python's max(iqr, 1e-9) */
    pv_set(a, d, "contrast_std", pv_float(a, py_round(sb / sa, 4)));
    pv_set(a, d, "contrast_iqr", pv_float(a, py_round((qb[2] - qb[0]) / iqr, 4)));
    pv_set(a, d, "offset_median", pv_float(a, py_round(qb[1] - qa[1], 2)));
    pv_set(a, d, "corr", pv_float(a, py_round(np_corrcoef(x, y, n), 4)));
    pv_set(a, d, "strip_p5_50_95", cp_pcts(a, x, n, CP_Q3, 3));
    pv_set(a, d, "closeup_p5_50_95", cp_pcts(a, y, n, CP_Q3, 3));
    return d;
}

/* ------------------------------------------------------------------------------------- stretches and distortion */

/* closeup_splice.cell_frames: a tifxyz cell's centre and mean edge vectors (Ju along columns, Jv along rows) */
static void cp_edge_frame(const CpCanvas *cv, long long r, long long c, double C[3], double Ju[3], double Jv[3])
{
    size_t W = (size_t)cv->W, i00 = (size_t)r * W + (size_t)c;
    const float *x00 = cv->X + 3 * i00, *x01 = cv->X + 3 * (i00 + 1), *x10 = cv->X + 3 * (i00 + W), *x11 = cv->X + 3 * (i00 + W + 1);
    for (int k = 0; k < 3; k++) {
        double a = x00[k], b = x01[k], d = x10[k], e = x11[k];
        C[k] = 0.25 * (((a + b) + d) + e);
        Ju[k] = 0.5 * ((b - a) + (e - d));
        Jv[k] = 0.5 * ((d - a) + (e - b));
    }
}

/* closeup_splice.stretches: the principal stretches s1 >= s2 of the Jacobian [Ju Jv] */
static void cp_stretch(const double Ju[3], const double Jv[3], double *s1, double *s2)
{
    double a = cp_ein3(Ju, Ju), b = cp_ein3(Ju, Jv), c = cp_ein3(Jv, Jv);
    double t = 0.5 * (a + c), dd = (a - c) * (a - c), d = sqrt(np_max0(0.25 * dd + b * b));
    *s1 = sqrt(t + d);
    *s2 = sqrt(np_max0(t - d));
}

typedef struct CpTile { uint64_t key; long long n, bad; int used; } CpTile;

/* closeup_signal_geometry.Distortion: cells against the 10% local scale bound, globally and per 256 px tile */
typedef struct CpDist {
    int paired;
    long long n, bad, invalid;
    CpTile *tiles;
    size_t cap, ntiles;
} CpDist;

static int cp_dist_tile(CpDist *g, uint64_t key, long long bad)
{
    if (2 * (g->ntiles + 1) > g->cap) {
        size_t nc = g->cap ? 2 * g->cap : 1024;
        CpTile *t = calloc(nc, sizeof *t);
        if (!t) return -1;
        for (size_t i = 0; i < g->cap; i++) if (g->tiles[i].used) {
            size_t h = (size_t)(g->tiles[i].key * 0x9E3779B97F4A7C15ull) & (nc - 1);
            while (t[h].used) h = (h + 1) & (nc - 1);
            t[h] = g->tiles[i];
        }
        free(g->tiles);
        g->tiles = t;
        g->cap = nc;
    }
    size_t h = (size_t)(key * 0x9E3779B97F4A7C15ull) & (g->cap - 1);
    while (g->tiles[h].used && g->tiles[h].key != key) h = (h + 1) & (g->cap - 1);
    if (!g->tiles[h].used) { g->tiles[h].used = 1; g->tiles[h].key = key; g->ntiles++; }
    g->tiles[h].n++;
    g->tiles[h].bad += bad;
    return 0;
}

static int cp_dist_add(CpDist *g, double s1, double s2, long long row, long long col, double ra, double rb)
{
    int valid = isfinite(s1) && isfinite(s2) && s2 > 0;
    int bad = s1 > CLOSEUP_GEOM_LIMIT || s2 < 1 / CLOSEUP_GEOM_LIMIT;
    if (g->paired) {
        valid = valid && isfinite(ra) && isfinite(rb) && rb > 0;
        bad = (s1 > CLOSEUP_GEOM_LIMIT && s1 > ra * (1 + CLOSEUP_GEOM_RELATIVE_TOL)) ||
              (s2 < 1 / CLOSEUP_GEOM_LIMIT && s2 < rb / (1 + CLOSEUP_GEOM_RELATIVE_TOL));
    }
    if (!valid) { g->invalid++; return 0; }
    g->n++;
    g->bad += bad;
    uint64_t key = ((uint64_t)(row / CLOSEUP_GEOM_TILE_PX) << 32) | (uint64_t)(col / CLOSEUP_GEOM_TILE_PX);
    return cp_dist_tile(g, key, bad);
}

typedef struct CpFailTile { long long row, col, n, bad; double share; uint64_t key; } CpFailTile;

static int cp_cmp_failkey(const void *x, const void *y)
{
    const CpFailTile *a = x, *b = y;
    return (a->key > b->key) - (a->key < b->key);
}

static int cp_cmp_failshare(const void *x, const void *y)    /* -share, then the tile order (a stable sort's) */
{
    const CpFailTile *a = x, *b = y;
    if (a->share != b->share) return (a->share < b->share) - (a->share > b->share);
    return (a->key > b->key) - (a->key < b->key);
}

static Pv *cp_dist_report(Arena_T a, const CpDist *g)
{
    CpFailTile *f = malloc((g->ntiles ? g->ntiles : 1) * sizeof *f);
    size_t nf = 0;
    for (size_t i = 0; f && i < g->cap; i++) {
        const CpTile *t = &g->tiles[i];
        if (!t->used || t->n < CLOSEUP_GEOM_MIN_SAMPLES || !((double)t->bad / (double)t->n > CLOSEUP_GEOM_MAX_BAD_SHARE)) continue;
        f[nf].key = t->key;
        f[nf].row = (long long)(t->key >> 32) * CLOSEUP_GEOM_TILE_PX;
        f[nf].col = (long long)(t->key & 0xffffffffu) * CLOSEUP_GEOM_TILE_PX;
        f[nf].n = t->n;
        f[nf].bad = t->bad;
        f[nf].share = (double)t->bad / (double)t->n;
        nf++;
    }
    if (f) qsort(f, nf, sizeof *f, cp_cmp_failkey);
    if (f) qsort(f, nf, sizeof *f, cp_cmp_failshare);
    Pv *d = pv_dict(a), *worst = pv_list(a);
    for (size_t i = 0; i < nf && i < 20; i++) {
        Pv *t = pv_dict(a);
        pv_set(a, t, "row", pv_int(a, f[i].row));
        pv_set(a, t, "col", pv_int(a, f[i].col));
        pv_set(a, t, "samples", pv_int(a, f[i].n));
        pv_set(a, t, "bad", pv_int(a, f[i].bad));
        pv_set(a, t, "share", pv_float(a, f[i].share));
        pv_append(a, worst, t);
    }
    int measured = g->n >= CLOSEUP_GEOM_MIN_SAMPLES;
    pv_set(a, d, "samples", pv_int(a, g->n));
    pv_set(a, d, "bad", pv_int(a, g->bad));
    pv_set(a, d, "invalid", pv_int(a, g->invalid));
    pv_set(a, d, "bad_share", g->n ? pv_float(a, (double)g->bad / (double)g->n) : pv_none(a));
    pv_set(a, d, "measured", pv_bool(a, measured));
    pv_set(a, d, "failed", pv_bool(a, g->invalid || nf || (measured && (double)g->bad / (double)g->n > CLOSEUP_GEOM_MAX_BAD_SHARE)));
    pv_set(a, d, "failing_tiles", pv_int(a, (long long)nf));
    pv_set(a, d, "worst_tiles", worst);
    pv_set(a, d, "paired", pv_bool(a, g->paired));
    pv_set(a, d, "limit", pv_float(a, CLOSEUP_GEOM_LIMIT));
    pv_set(a, d, "relative_tolerance", pv_float(a, CLOSEUP_GEOM_RELATIVE_TOL));
    pv_set(a, d, "max_bad_share", pv_float(a, CLOSEUP_GEOM_MAX_BAD_SHARE));
    pv_set(a, d, "tile_px", pv_int(a, CLOSEUP_GEOM_TILE_PX));
    pv_set(a, d, "min_samples", pv_int(a, CLOSEUP_GEOM_MIN_SAMPLES));
    free(f);
    return d;
}

/* closeup_signal_geometry.gate (no repair here: a repair keeps the Python audit) */
static void cp_dist_gate(Arena_T a, const Pv *absolute, const Pv *paired, Pv *problems)
{
    const char *labels[2] = {"close-up local distortion", "paired source geometry regression"};
    const Pv *reps[2] = {absolute, paired};
    char pct[16];
    py_percent(CLOSEUP_GEOM_MAX_BAD_SHARE, 0, pct, sizeof pct);
    for (int k = 0; k < 2; k++) {
        const Pv *r = reps[k];
        CpBuf b = {0};
        if (!pv_get(r, "measured")->i)
            cb_printf(&b, "%s: unmeasured (only %lld usable samples; %d required)", labels[k], pv_get(r, "samples")->i,
                      CLOSEUP_GEOM_MIN_SAMPLES);
        else if (pv_get(r, "failed")->i)
            cb_printf(&b, "%s: %lld/%lld cells exceed the local 10%% scale bound; %lld tiles fail, %lld invalid cells "
                          "(at most %s bad globally or per %dpx tile)", labels[k], pv_get(r, "bad")->i, pv_get(r, "samples")->i,
                      pv_get(r, "failing_tiles")->i, pv_get(r, "invalid")->i, pct, CLOSEUP_GEOM_TILE_PX);
        if (b.p && !b.bad) pv_append(a, problems, pv_str(a, b.p));
        free(b.p);
    }
}

/* ---------------------------------------------------------------------------------- the sheet volume (zarr) */

/* Path(p).exists() */
static int cp_exists(const char *p)
{
#ifdef _WIN32
    return GetFileAttributesA(p) != INVALID_FILE_ATTRIBUTES;
#else
    struct stat st;
    return stat(p, &st) == 0;
#endif
}

/* str(z.dtype) of a zarr v2 dtype */
static const char *cp_np_dtype(const char *z)
{
    static const char *const map[][2] = {{"|u1", "uint8"}, {"|i1", "int8"}, {"|b1", "bool"}, {"<u2", "uint16"},
                                         {"<i2", "int16"}, {"<u4", "uint32"}, {"<i4", "int32"}, {"<u8", "uint64"},
                                         {"<i8", "int64"}, {"<f2", "float16"}, {"<f4", "float32"}, {"<f8", "float64"}};
    for (size_t i = 0; i < sizeof map / sizeof *map; i++) if (!strcmp(z, map[i][0])) return map[i][1];
    return z;
}

/* a zarr array's layer count and dtype (v2 .zarray or v3 zarr.json; any codec: only the metadata is read) */
static int cp_zarr_meta(Cp *cp, const char *dir, long long *depth, char *dtype, size_t cap)
{
    char p[1200];
    snprintf(p, sizeof p, "%s/.zarray", dir);
    int v2 = cp_exists(p);
    if (!v2) snprintf(p, sizeof p, "%s/zarr.json", dir);
    const JsonValue *z = Json_parse_file(cp->arena, p, NULL);
    const char *dt = z ? Json_as_string(Json_object_get(z, v2 ? "dtype" : "data_type")) : NULL;
    if (!dt || cp_ll(Json_array_get(Json_object_get(z, "shape"), 0), depth)) return cp_fail(cp, "%s: no zarr array metadata", dir);
    snprintf(dtype, cap, "%s", v2 ? cp_np_dtype(dt) : dt);
    return CP_OK;
}

typedef struct CpVol { long long D, H, W, ch, cw; char dir[1100], sep; } CpVol;

/* the sheet volume as append_block writes it (write_chunks): zarr v2, uncompressed whole-depth uint8 chunks, fill 0 */
static int cp_vol_open(Cp *cp, const char *dir, CpVol *v)
{
    memset(v, 0, sizeof *v);
    snprintf(v->dir, sizeof v->dir, "%s", dir);
    char p[1200];
    snprintf(p, sizeof p, "%s/.zarray", dir);
    const JsonValue *z = Json_parse_file(cp->arena, p, NULL);
    long long sh[3], chk[3];
    const char *dt = z ? Json_as_string(Json_object_get(z, "dtype")) : NULL;
    const char *sep = z ? Json_as_string(Json_object_get(z, "dimension_separator")) : NULL;
    const char *order = z ? Json_as_string(Json_object_get(z, "order")) : NULL;
    const JsonValue *comp = z ? Json_object_get(z, "compressor") : NULL, *filt = z ? Json_object_get(z, "filters") : NULL;
    const JsonValue *fill = z ? Json_object_get(z, "fill_value") : NULL;
    if (!z || cp_lls(Json_object_get(z, "shape"), sh, 3) || cp_lls(Json_object_get(z, "chunks"), chk, 3) || !dt ||
        strcmp(dt, "|u1") || (comp && Json_type(comp) != JSON_NULL) || (filt && Json_type(filt) != JSON_NULL) ||
        (order && strcmp(order, "C")) || chk[0] != sh[0] || chk[1] <= 0 || chk[2] <= 0 ||
        (fill && Json_type(fill) != JSON_NULL && Json_as_double(fill, -1) != 0))
        return cp_fail(cp, "%s: not an uncompressed whole-depth uint8 zarr v2 volume with fill 0", dir);
    v->D = sh[0]; v->H = sh[1]; v->W = sh[2]; v->ch = chk[1]; v->cw = chk[2];
    v->sep = sep && *sep ? sep[0] : '.';
    return CP_OK;
}

/* one chunk (depth x ch x cw) into buf; a missing chunk is the fill value 0 */
static int cp_vol_chunk(Cp *cp, const CpVol *v, long long j, long long i, uint8_t *buf)
{
    size_t bytes = (size_t)(v->D * v->ch * v->cw);
    char p[1300];
    snprintf(p, sizeof p, "%s/0%c%lld%c%lld", v->dir, v->sep, j, v->sep, i);
    FILE *fp = fopen(p, "rb");
    if (!fp) {
        if (cp_exists(p)) return cp_fail(cp, "cannot open the chunk %s", p);
        memset(buf, 0, bytes);
        return CP_OK;
    }
    size_t got = fread(buf, 1, bytes, fp);
    fclose(fp);
    return got == bytes ? CP_OK : cp_fail(cp, "short chunk %s", p);
}

typedef struct CpPt { long long key; size_t i; } CpPt;

static int cp_cmp_pt(const void *x, const void *y)
{
    const CpPt *a = x, *b = y;
    return a->key != b->key ? (a->key > b->key) - (a->key < b->key) : (a->i > b->i) - (a->i < b->i);
}

/* closeup_splice.chunk_points: the volume's depth column at each (row, col), chunk by chunk; out is D x n */
static int cp_vol_points(Cp *cp, const CpVol *v, size_t n, const long long *rows, const long long *cols, double *out)
{
    if (!n) return CP_OK;
    CpPt *pt = malloc(n * sizeof *pt);
    uint8_t *buf = malloc((size_t)(v->D * v->ch * v->cw));
    if (!pt || !buf) { free(pt); free(buf); return cp_fail(cp, "out of memory"); }
    for (size_t i = 0; i < n; i++) {
        if (rows[i] < 0 || cols[i] < 0 || rows[i] >= v->H || cols[i] >= v->W) {
            free(pt); free(buf);
            return cp_fail(cp, "a volume point (%lld, %lld) lies outside %lld x %lld", rows[i], cols[i], v->H, v->W);
        }
        pt[i].key = (rows[i] / v->ch) * (1LL << 32) + cols[i] / v->cw;
        pt[i].i = i;
    }
    qsort(pt, n, sizeof *pt, cp_cmp_pt);
    int rc = CP_OK;
    for (size_t a = 0; a < n && !rc;) {
        size_t b = a;
        while (b < n && pt[b].key == pt[a].key) b++;
        long long j = pt[a].key >> 32, i = pt[a].key & 0xFFFFFFFFLL;
        rc = cp_vol_chunk(cp, v, j, i, buf);
        for (size_t k = a; k < b && !rc; k++) {
            size_t q = pt[k].i;
            long long r = rows[q] - j * v->ch, c = cols[q] - i * v->cw;
            for (long long d = 0; d < v->D; d++) out[(size_t)d * n + q] = (double)buf[(size_t)((d * v->ch + r) * v->cw + c)];
        }
        a = b;
    }
    free(pt);
    free(buf);
    return rc;
}

/* ----------------------------------------------------------------------------------- 2-D rasters (CT, maps) */

/* a raster's values at points (tile or strip by tile or strip; 8/16-bit unsigned or 32-bit float, one sample) */
static int cp_tif_points(Cp *cp, const char *path, size_t n, const long long *rows, const long long *cols, double *out)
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
    int tiled = TIFFIsTiled(tif), rc = CP_OK;
    if (spp != 1 || !((bps == 8 || bps == 16) && fmt == SAMPLEFORMAT_UINT) && !(bps == 32 && fmt == SAMPLEFORMAT_IEEEFP)) {
        TIFFClose(tif);
        return cp_fail(cp, "%s: not a one-sample 8/16-bit or float raster", path);
    }
    if (tiled) { TIFFGetField(tif, TIFFTAG_TILEWIDTH, &tw); TIFFGetField(tif, TIFFTAG_TILELENGTH, &th); }
    else { TIFFGetFieldDefaulted(tif, TIFFTAG_ROWSPERSTRIP, &rps); if (rps > h) rps = h; tw = w; th = rps; }
    size_t unit = tiled ? (size_t)TIFFTileSize(tif) : (size_t)TIFFStripSize(tif);
    unsigned char *buf = malloc(unit ? unit : 1);
    CpPt *pt = malloc((n ? n : 1) * sizeof *pt);
    if (!buf || !pt || !tw || !th) { free(buf); free(pt); TIFFClose(tif); return cp_fail(cp, "cannot read %s", path); }
    for (size_t i = 0; i < n; i++) {
        if (rows[i] < 0 || cols[i] < 0 || rows[i] >= (long long)h || cols[i] >= (long long)w) {
            free(buf); free(pt); TIFFClose(tif);
            return cp_fail(cp, "%s sampled outside its image", path);
        }
        pt[i].key = tiled ? (rows[i] / th) * (1LL << 32) + cols[i] / tw : rows[i] / th;
        pt[i].i = i;
    }
    qsort(pt, n, sizeof *pt, cp_cmp_pt);
    size_t bpp = bps / 8;
    for (size_t a = 0; a < n && !rc;) {
        size_t b = a;
        while (b < n && pt[b].key == pt[a].key) b++;
        long long ty = tiled ? pt[a].key >> 32 : pt[a].key, tx = tiled ? pt[a].key & 0xFFFFFFFFLL : 0;
        tmsize_t got = tiled ? TIFFReadEncodedTile(tif, TIFFComputeTile(tif, (uint32_t)(tx * tw), (uint32_t)(ty * th), 0, 0), buf, (tmsize_t)unit)
                             : TIFFReadEncodedStrip(tif, (uint32_t)ty, buf, (tmsize_t)unit);
        if (got < 0) { rc = cp_fail(cp, "cannot decode %s", path); break; }
        for (size_t k = a; k < b; k++) {
            size_t q = pt[k].i, r = (size_t)(rows[q] - ty * th), c = (size_t)(cols[q] - tx * tw), at = (r * tw + c) * bpp;
            if (bps == 8) out[q] = buf[at];
            else if (bps == 16) { uint16_t s; memcpy(&s, buf + at, 2); out[q] = s; }
            else { float s; memcpy(&s, buf + at, 4); out[q] = (double)s; }
        }
        a = b;
    }
    free(buf);
    free(pt);
    TIFFClose(tif);
    return rc;
}

/* signal_audit's pasted(): the raster the annotator shows (CT page, published map) at the strip's pixels against the
 * close-up's appended block at the pasted pixels; a note when the sheet has none */
static int cp_pasted(Cp *cp, const char *root, const char *raster, const char *cid, long long su0, size_t n, const long long *v,
                     const long long *u, const long long *cr, const long long *cc, Pv **out)
{
    Arena_T a = cp->arena;
    const char *base = raster;
    for (const char *q = raster; *q; q++) if (*q == '/' || *q == '\\') base = q + 1;
    *out = pv_dict(a);
    if (!cp_exists(raster)) {
        char note[1200];
        snprintf(note, sizeof note, "%s does not exist on this sheet: not compared", base);
        pv_set(a, *out, "n", pv_int(a, 0));
        pv_set(a, *out, "note", pv_str(a, note));
        return CP_OK;
    }
    char side[1200], blk[1600];
    snprintf(side, sizeof side, "%s.closeups.json", raster);
    const char *path = NULL;
    long long col0 = LLONG_MIN;
    const JsonValue *sd = cp_exists(side) ? Json_parse_file(a, side, NULL) : NULL;
    const JsonValue *blocks = sd ? Json_object_get(sd, "blocks") : NULL;
    for (size_t i = 0; blocks && i < Json_array_len(blocks) && !path; i++) {
        const JsonValue *b = Json_array_get(blocks, i);
        const char *id = Json_as_string(Json_object_get(b, "id"));
        if (id && !strcmp(id, cid)) { path = Json_as_string(Json_object_get(b, "path")); cp_ll(Json_object_get(b, "col0"), &col0); }
    }
    if (!path || col0 != su0) {
        char note[1300];
        snprintf(note, sizeof note, "no appended block of %s at column %lld in %s", cid, su0, base);
        pv_set(a, *out, "n", pv_int(a, 0));
        pv_set(a, *out, "note", pv_str(a, note));
        return CP_OK;
    }
    if (path[0] && (path[1] == ':' || path[0] == '/' || path[0] == '\\')) snprintf(blk, sizeof blk, "%s", path);
    else snprintf(blk, sizeof blk, "%s/%s", root, path);
    double *sa = malloc((n ? n : 1) * sizeof *sa), *sb = malloc((n ? n : 1) * sizeof *sb);
    if (!sa || !sb) { free(sa); free(sb); return cp_fail(cp, "out of memory"); }
    int rc = cp_tif_points(cp, raster, n, v, u, sa);
    if (!rc) rc = cp_tif_points(cp, blk, n, cr, cc, sb);
    if (!rc) *out = cp_spread_match(a, sa, sb, n);
    free(sa);
    free(sb);
    return rc;
}

/* ----------------------------------------------------------------------- the strip's depth-restored cells */

/* 2026-11-04 (cu20261104T035116Z_9542be; the user: "Redo and debug."): the take-in converter (sheet_layers
 * --canvas-to-sheet-zarr, canvas_sheet_depth_masks; a block's "depth_normalization") REVERSES the layers of every
 * supported cell outside its export's inward sheet mask -- a minority-handed normal, papyrus turned over past the
 * radial direction -- so the strip serves that stack against its surface's own normal. A close-up renders every cell
 * along its surface's normal, the order the strip's render had before the reversal (on that close-up 5,590 of 121,540
 * pairs matched only reversed: depth scale 0.96 as served, 0.99 in render order). flags[q] for the strip cell
 * (v[q], u[q]): 1 restored, 0 served as rendered, -1 unknown (the block's export mask is missing: compared as served).
 * Appended close-up windows ('cu:' blocks) are rendered as they are. Python: closeup_splice.strip_depth_restored. */
typedef struct CpRestBlock { long long c0, c1; int norm; const char *ledger; size_t i; } CpRestBlock;

static int cp_cmp_rest_block(const void *x, const void *y)
{
    const CpRestBlock *a = x, *b = y;
    return a->c0 != b->c0 ? (a->c0 > b->c0) - (a->c0 < b->c0) : (a->i > b->i) - (a->i < b->i);
}

static int cp_strip_restored(Cp *cp, const char *report, size_t n, const long long *v, const long long *u, signed char *flags)
{
    if (!n) return CP_OK;
    memset(flags, 0, n);
    Arena_T a = cp->arena;
    Arena_Mark mark = Arena_save(a);
    const char *err = NULL;
    const JsonValue *rep = Json_parse_file(a, report, &err);
    if (!rep) {
        int rc = cp_fail(cp, "cannot read the layers report %s%s%s", report, err ? ": " : "", err ? err : "");
        Arena_restore(a, mark);
        return rc;
    }
    const char *ledger = cp_string(rep, "ledger");
    const JsonValue *blocks = Json_object_get(rep, "blocks");
    size_t nb = 0, cap = ledger ? 1 : blocks && Json_type(blocks) == JSON_ARRAY ? Json_array_len(blocks) : 0;
    CpRestBlock *B = ARENA_ALLOC(a, (cap ? cap : 1) * sizeof *B);
    if (ledger) {
        B[0].c0 = 0;
        B[0].c1 = LLONG_MAX;
        B[0].norm = cp_truthy(Json_object_get(rep, "depth_normalization"));
        B[0].ledger = ledger;
        B[0].i = 0;
        nb = 1;
    } else {
        for (size_t i = 0; i < cap; i++) {
            const JsonValue *b = Json_array_get(blocks, i), *kv = Json_object_get(b, "k");
            long long c0 = 0, c1 = 0;
            const char *lp = cp_string(b, "ledger");
            if (kv && Json_type(kv) == JSON_STRING && !strncmp(Json_as_string(kv), "cu:", 3)) continue;
            if (cp_ll(Json_object_get(b, "col0"), &c0) || cp_ll(Json_object_get(b, "col1"), &c1) || !lp) {
                int rc = cp_fail(cp, "%s: a block lacks col0 / col1 / ledger", report);
                Arena_restore(a, mark);
                return rc;
            }
            B[nb].c0 = c0;
            B[nb].c1 = c1;
            B[nb].norm = cp_truthy(Json_object_get(b, "depth_normalization"));
            B[nb].ledger = lp;
            B[nb].i = i;
            nb++;
        }
        qsort(B, nb, sizeof *B, cp_cmp_rest_block);           /* sorted by col0, stable (Python's sorted) */
    }
    /* each pair's block: the last with c0 <= u (np.searchsorted(starts, u, 'right') - 1), when u < its c1 and its
     * conversion normalized the depth; grouped by block */
    CpPt *pt = malloc(n * sizeof *pt);
    if (!pt) { Arena_restore(a, mark); return cp_fail(cp, "out of memory"); }
    size_t np_ = 0;
    for (size_t q = 0; q < n; q++) {
        size_t lo = 0, hi = nb;
        while (lo < hi) {
            size_t mid = lo + (hi - lo) / 2;
            if (B[mid].c0 <= u[q]) lo = mid + 1; else hi = mid;
        }
        if (!lo || u[q] >= B[lo - 1].c1 || !B[lo - 1].norm) continue;
        pt[np_].key = (long long)(lo - 1);
        pt[np_].i = q;
        np_++;
    }
    qsort(pt, np_, sizeof *pt, cp_cmp_pt);
    int rc = CP_OK;
    for (size_t s = 0; s < np_ && !rc;) {
        size_t e = s;
        while (e < np_ && pt[e].key == pt[s].key) e++;
        const CpRestBlock *b = &B[pt[s].key];
        const JsonValue *L = NULL;
        if (cp_exists(b->ledger) && !(L = Json_parse_file(a, b->ledger, &err))) {
            rc = cp_fail(cp, "cannot read the block ledger %s", b->ledger);
            break;
        }
        const char *mpath = L ? cp_string(L, "sheet_mask") : NULL;
        if (!mpath || !cp_exists(mpath)) {                    /* unknown: compared as served */
            for (size_t k = s; k < e; k++) flags[pt[k].i] = -1;
            s = e;
            continue;
        }
        long long hw[2] = {0, 0};
        if (cp_lls(Json_object_get(Json_object_get(L, "sheet_grid"), "shape_hw"), hw, 2)) {
            rc = cp_fail(cp, "%s: no sheet_grid shape_hw", b->ledger);
            break;
        }
        size_t m = 0, len = e - s;
        long long *rr = malloc(len * sizeof *rr), *cc = malloc(len * sizeof *cc);
        size_t *qq = malloc(len * sizeof *qq);
        double *val = malloc(len * sizeof *val);
        if (!rr || !cc || !qq || !val) rc = cp_fail(cp, "out of memory");
        for (size_t k = s; k < e && !rc; k++) {
            size_t q = pt[k].i;
            long long r = v[q], c = u[q] - b->c0;
            if (r < 0 || r >= hw[0] || c < 0 || c >= hw[1]) continue;      /* no cell of the block: served as is */
            rr[m] = r;
            cc[m] = c;
            qq[m] = q;
            m++;
        }
        if (!rc && m) rc = cp_tif_points(cp, mpath, m, rr, cc, val);
        for (size_t k = 0; k < m && !rc; k++) flags[qq[k]] = (signed char)(val[k] == 0 ? 1 : 0);
        free(rr);
        free(cc);
        free(qq);
        free(val);
        s = e;
    }
    free(pt);
    Arena_restore(a, mark);
    return rc;
}

/* --------------------------------------------------------------------------------------------- the audit job */

typedef struct CpAuditJob {
    CpJob base;                          /* cid, grid, rect, drop_pieces, region (fragments), layers_report */
    const char *rot, *volume, *report, *closeup_zarr, *render_json, *ct_page, *base_map, *root, *out, *created, *line;
    long long win[4], page[4], source[4], dx;
    int has_dx, physical;
    long long *trim;                     /* (row, col) pairs the duplication check trimmed */
    size_t ntrim;
} CpAuditJob;

static int cp_audit_job(Cp *cp, const char *path, CpAuditJob *job)
{
    const char *err = NULL;
    const JsonValue *j = Json_parse_file(cp->arena, path, &err);
    memset(job, 0, sizeof *job);
    if (!j) return cp_fail(cp, "cannot read the audit job %s%s%s", path, err ? ": " : "", err ? err : "");
    const char *schema = cp_string(j, "schema");
    if (!schema || strcmp(schema, "closeup-audit-job-v1")) return cp_fail(cp, "%s is not a closeup-audit-job-v1", path);
    CpJob *b = &job->base;
    b->cid = cp_string(j, "cid");
    b->grid = cp_string(j, "grid");
    b->layers_report = cp_string(j, "layers_report");
    job->rot = cp_string(j, "rot");
    job->volume = cp_string(j, "volume");
    job->report = cp_string(j, "report");
    job->root = cp_string(j, "root");
    job->closeup_zarr = cp_string(j, "closeup_zarr");
    job->render_json = cp_string(j, "render_json");
    job->ct_page = cp_string(j, "ct_page");
    job->base_map = cp_string(j, "base_map");
    job->out = cp_string(j, "signal_audit");
    job->created = cp_string(j, "created_utc");
    job->line = cp_string(j, "line");
    const JsonValue *patch = Json_object_get(j, "patch"), *fit = Json_object_get(patch, "fit"), *drop = Json_object_get(j, "drop_pieces"),
                    *trim = Json_object_get(j, "trim");
    if (!b->cid || !b->grid || !b->layers_report || !job->volume || !job->report || !job->root || !job->closeup_zarr ||
        !job->render_json || !job->ct_page || !job->base_map || !job->created || !job->line || cp_lls(Json_object_get(j, "rect"), b->rect, 4) ||
        cp_lls(Json_object_get(patch, "window_canvas"), job->win, 4) || cp_lls(Json_object_get(patch, "page_rect"), job->page, 4) ||
        cp_lls(Json_object_get(patch, "source"), job->source, 4) || !drop || Json_type(drop) != JSON_ARRAY)
        return cp_fail(cp, "%s lacks cid, grid, layers_report, volume, report, root, closeup_zarr, render_json, ct_page, "
                           "base_map, created_utc, line, rect, the patch's window_canvas / page_rect / source or drop_pieces", path);
    job->has_dx = fit && Json_object_get(fit, "dx") && !cp_ll(Json_object_get(fit, "dx"), &job->dx);
    const char *cov = fit ? cp_string(fit, "coverage") : NULL;
    job->physical = cp_truthy(Json_object_get(patch, "whole_region")) || (cov && !strcmp(cov, "physical"));
    b->ndrop = Json_array_len(drop);
    b->drop = ARENA_ALLOC(cp->arena, (b->ndrop ? b->ndrop : 1) * sizeof *b->drop);
    for (size_t i = 0; i < b->ndrop; i++) if (cp_ll(Json_array_get(drop, i), &b->drop[i])) return cp_fail(cp, "drop_pieces must be integers");
    job->ntrim = trim ? Json_array_len(trim) : 0;
    job->trim = ARENA_ALLOC(cp->arena, (job->ntrim ? job->ntrim : 1) * 2 * sizeof *job->trim);
    for (size_t i = 0; i < job->ntrim; i++)
        if (cp_lls(Json_array_get(trim, i), job->trim + 2 * i, 2)) return cp_fail(cp, "trim must hold [row, col] cells");
    return cp_region(cp, Json_object_get(j, "region"), &b->reg);
}

/* closeup_splice.apply_trim: every node of each trimmed DUP_STEP x DUP_STEP block of cells */
static void cp_apply_trim(CpCanvas *cv, const long long *trim, size_t n)
{
    for (size_t k = 0; k < n; k++)
        for (long long r = trim[2 * k]; r <= trim[2 * k] + CLOSEUP_PLACE_DUP_STEP && r < cv->H; r++)
            for (long long c = trim[2 * k + 1]; c <= trim[2 * k + 1] + CLOSEUP_PLACE_DUP_STEP && c < cv->W; c++)
                if (r >= 0 && c >= 0) cv->ok[(size_t)r * (size_t)cv->W + (size_t)c] = 0;
}

typedef struct CpHits { size_t n, cap; size_t *ih; long long *jr, *jc; } CpHits;

static int cp_hits_add(CpHits *h, size_t i, long long r, long long c)
{
    if (h->n == h->cap) {
        size_t nc = h->cap ? 2 * h->cap : 4096;
        size_t *a = realloc(h->ih, nc * sizeof *a);
        if (!a) return -1;
        h->ih = a;
        long long *b = realloc(h->jr, nc * sizeof *b);
        if (!b) return -1;
        h->jr = b;
        long long *c2 = realloc(h->jc, nc * sizeof *c2);
        if (!c2) return -1;
        h->jc = c2;
        h->cap = nc;
    }
    h->ih[h->n] = i;
    h->jr[h->n] = r;
    h->jc[h->n] = c;
    h->n++;
    return 0;
}

typedef struct CpVals { size_t n, cap; double *v; } CpVals;

static int cp_vals_add(CpVals *s, double x)
{
    if (s->n == s->cap) {
        size_t nc = s->cap ? 2 * s->cap : 4096;
        double *a = realloc(s->v, nc * sizeof *a);
        if (!a) return -1;
        s->v = a;
        s->cap = nc;
    }
    s->v[s->n++] = x;
    return 0;
}

static const char *cp_tail(const char *p)
{
    const char *b = p;
    for (const char *q = p; *q; q++) if (*q == '/' || *q == '\\') b = q + 1;
    return b;
}

/* len(a[:stop]) of an axis of length len (numpy slicing) */
static long long np_head_len(long long len, long long stop)
{
    return stop >= 0 ? (stop < len ? stop : len) : (len + stop > 0 ? len + stop : 0);
}

/* np.where(has, u, -1) */
static long long cp_u_on(const uint8_t *has, const long long *u, size_t i) { return has[i] ? u[i] : -1; }

/* the audit's growing buffers, freed in one place whatever the outcome */
typedef struct CpAuditHeap {
    CpVals s1s, s2s, s1c, s2c, nh_rows, nh_cols, svmax, svmin;
    CpHits hits;
    CpDist local, paired;
} CpAuditHeap;

/* signal_audit's body (cp_audit owns its buffers) */
static int cp_audit_body(Cp *cp, const CpAuditJob *job, CpCanvas *cv, CpSheet *sh, CpAuditHeap *hp, Pv **au_out)
{
    CpVals *s1s = &hp->s1s, *s2s = &hp->s2s, *s1c = &hp->s1c, *s2c = &hp->s2c;
    CpVals *nh_rows = &hp->nh_rows, *nh_cols = &hp->nh_cols, *svmax = &hp->svmax, *svmin = &hp->svmin;
    CpHits *hits = &hp->hits;
    CpDist *local = &hp->local, *paired = &hp->paired;
    int oom = 0;
    Arena_T a = cp->arena;
    const CpJob *rq = &job->base;
    double t0 = ves_clock_sec();
    Pv *problems = pv_list(a);
    const long long *win = job->win;
    long long ww = win[2] - win[0], wh = win[3] - win[1];
    /* 1:1 paste and the layers */
    Pv *sizes = pv_dict(a);
    long long sz[3][2] = {{ww, wh}, {job->source[2] - job->source[0], job->source[3] - job->source[1]},
                          {job->page[2] - job->page[0], job->page[3] - job->page[1]}};
    pv_set(a, sizes, "window", pv_ints(a, sz[0], 2));
    pv_set(a, sizes, "source", pv_ints(a, sz[1], 2));
    pv_set(a, sizes, "page_rect", pv_ints(a, sz[2], 2));
    if (memcmp(sz[0], sz[1], sizeof sz[0]) || memcmp(sz[0], sz[2], sizeof sz[0])) {
        CpBuf b = {0};
        cb_puts(&b, "the paste is not 1:1 (window, source, page rect sizes ");
        pv_emit(&b, sizes, 0);
        cb_puts(&b, ")");
        if (b.p) pv_append(a, problems, pv_str(a, b.p));
        free(b.p);
    }
    CpVol vol;
    if (cp_vol_open(cp, job->volume, &vol)) return CP_ERROR;
    const JsonValue *rep = Json_parse_file(a, job->report, NULL), *rj = Json_parse_file(a, job->render_json, NULL);
    if (!rep || !rj) return cp_fail(cp, "cannot read %s or %s", job->report, job->render_json);
    long long zc_depth = 0;
    char zc_dtype[32];
    if (cp_zarr_meta(cp, job->closeup_zarr, &zc_depth, zc_dtype, sizeof zc_dtype)) return CP_ERROR;
    const JsonValue *rset = Json_object_get(rj, "settings");
    Pv *lay = pv_dict(a), *ls = pv_list(a), *lc = pv_list(a);
    long long depth = vol.D;
    if (Json_object_get(rep, "depth")) cp_ll(Json_object_get(rep, "depth"), &depth);
    pv_append(a, ls, pv_int(a, depth));
    pv_append(a, ls, pv_float(a, Json_object_get(rep, "step_vox") ? Json_as_double(Json_object_get(rep, "step_vox"), 1.0) : 1.0));
    pv_append(a, ls, pv_str(a, "uint8"));
    pv_append(a, lc, pv_int(a, zc_depth));
    pv_append(a, lc, pv_float(a, rset && Json_object_get(rset, "slice_step") ? Json_as_double(Json_object_get(rset, "slice_step"), 1.0) : 1.0));
    pv_append(a, lc, pv_str(a, zc_dtype));
    pv_set(a, lay, "strip", ls);
    pv_set(a, lay, "closeup", lc);
    if (ls->items[0]->i != lc->items[0]->i || ls->items[1]->f != lc->items[1]->f || strcmp(ls->items[2]->s, lc->items[2]->s)) {
        CpBuf b = {0};
        cb_puts(&b, "the layers differ (count, spacing vox, dtype): ");
        pv_emit(&b, lay, 0);
        if (b.p) pv_append(a, problems, pv_str(a, b.p));
        free(b.p);
    }
    /* the box's papyrus on the strip before the patch: its sheet cells, their frames and stretches */
    long long rx0 = rq->rect[0], ry0 = rq->rect[1], rx1 = rq->rect[2], ry1 = rq->rect[3], st = CLOSEUP_AUDIT_PX;
    size_t ny = 0, nx = 0;
    for (long long y = ry0 + st / 2; y < ry1; y += st) ny++;
    for (long long x = rx0 + st / 2; x < rx1; x += st) nx++;
    {   /* the local scale indexes hx[:ny - G, :nx - G] and vy[:ny - G, :nx - G] with one numpy mask: their shapes must
         * agree (a box 3 samples, 17..24 px, across raises there in Python) */
        long long G = CLOSEUP_AUDIT_GAP, sy = (long long)ny, sx = (long long)nx;
        long long mh0 = np_head_len(sy, sy - G), mh1 = np_head_len(sx > G ? sx - G : 0, sx - G);
        long long mv0 = np_head_len(sy > G ? sy - G : 0, sy - G), mv1 = np_head_len(sx, sx - G);
        if (mh0 != mv0 || mh1 != mv1)
            return cp_fail(cp, "operands could not be broadcast together with shapes (%lld,%lld) (%lld,%lld)", mh0, mh1, mv0, mv1);
    }
    size_t ns = ny * nx;
    long long *gx = ARENA_ALLOC(a, (ns ? ns : 1) * sizeof *gx), *gy = ARENA_ALLOC(a, (ns ? ns : 1) * sizeof *gy);
    long long *u = ARENA_ALLOC(a, (ns ? ns : 1) * sizeof *u), *v = ARENA_ALLOC(a, (ns ? ns : 1) * sizeof *v);
    long long *pcs = ARENA_ALLOC(a, (ns ? ns : 1) * sizeof *pcs), *cn = ARENA_ALLOC(a, (ns ? ns : 1) * sizeof *cn);
    long long *cn1 = ARENA_ALLOC(a, (ns ? ns : 1) * sizeof *cn1), *v1 = ARENA_ALLOC(a, (ns ? ns : 1) * sizeof *v1);
    size_t k = 0;
    for (long long y = ry0 + st / 2; y < ry1; y += st)
        for (long long x = rx0 + st / 2; x < rx1; x += st) { gx[k] = x; gy[k] = y; k++; }
    if (cp_sheet_load(cp, rq->layers_report, sh)) return CP_ERROR;
    for (size_t i = 0; i < ns; i++) {
        cp_crop_to_sheet(&rq->reg, gx[i], gy[i], &u[i], &v[i], &pcs[i]);
        cn[i] = cp_node_col(sh, u[i] > 0 ? u[i] : 0);
        cn1[i] = cn[i] + 1;
        v1[i] = v[i] + 1;
    }
    double *P = ARENA_ALLOC(a, (ns ? ns : 1) * 3 * sizeof *P), *N = ARENA_ALLOC(a, (ns ? ns : 1) * 3 * sizeof *N);
    double *Pr = ARENA_ALLOC(a, (ns ? ns : 1) * 3 * sizeof *Pr), *Pd = ARENA_ALLOC(a, (ns ? ns : 1) * 3 * sizeof *Pd);
    double *junk = ARENA_ALLOC(a, (ns ? ns : 1) * 3 * sizeof *junk);
    if (cp_sheet_cells(cp, sh, ns, v, cn, P, N) || cp_sheet_cells(cp, sh, ns, v, cn1, Pr, junk) ||
        cp_sheet_cells(cp, sh, ns, v1, cn, Pd, junk)) return CP_ERROR;
    uint8_t *has = ARENA_ALLOC(a, ns ? ns : 1);
    double *s1src = ARENA_ALLOC(a, (ns ? ns : 1) * sizeof *s1src), *s2src = ARENA_ALLOC(a, (ns ? ns : 1) * sizeof *s2src);
    size_t nhas = 0;
    for (size_t i = 0; i < ns; i++) {
        has[i] = u[i] >= 0 && cp_finite3(P + 3 * i) && cp_finite3(N + 3 * i);
        double ju[3], jv[3];
        for (int q = 0; q < 3; q++) { ju[q] = Pr[3 * i + q] - P[3 * i + q]; jv[q] = Pd[3 * i + q] - P[3 * i + q]; }
        cp_stretch(ju, jv, &s1src[i], &s2src[i]);
        if (has[i]) { nhas++; oom |= cp_vals_add(s1s, s1src[i]); oom |= cp_vals_add(s2s, s2src[i]); }
    }
    if (oom) return cp_fail(cp, "out of memory");
    fprintf(stderr, "[closeup audit] %zu box samples, %zu on the sheet, %.1f s\n", ns, nhas, ves_clock_sec() - t0);
    /* the close-up's cells over the window: their stretches, and the samples' cells */
    size_t *ih_all = ARENA_ALLOC(a, (nhas ? nhas : 1) * sizeof *ih_all), nall = 0;
    for (size_t i = 0; i < ns; i++) if (has[i]) ih_all[nall++] = i;
    int rc = CP_OK;
    if (job->physical) {
        Arena_T sc = Arena_new();
        uint8_t *valid = cp_cell_mask(sc, cv);
        for (long long r = 0; r < cv->H; r++)
            for (long long c = 0; c < cv->W; c++)
                if (r < (win[1] > 0 ? win[1] : 0) || r >= (win[3] > 0 ? win[3] : 0) || c < (win[0] > 0 ? win[0] : 0) || c >= (win[2] > 0 ? win[2] : 0))
                    valid[(size_t)r * (size_t)cv->W + (size_t)c] = 0;
        CpIndex ix;
        double *Q = ARENA_ALLOC(sc, (nall ? nall : 1) * 3 * sizeof *Q), *QN = ARENA_ALLOC(sc, (nall ? nall : 1) * 3 * sizeof *QN);
        for (size_t i = 0; i < nall; i++) { memcpy(Q + 3 * i, P + 3 * ih_all[i], 3 * sizeof *Q); memcpy(QN + 3 * i, N + 3 * ih_all[i], 3 * sizeof *QN); }
        long long *tr = ARENA_ALLOC(sc, (nall ? nall : 1) * sizeof *tr), *tc = ARENA_ALLOC(sc, (nall ? nall : 1) * sizeof *tc);
        double *sf = ARENA_ALLOC(sc, (nall ? nall : 1) * sizeof *sf), *sg = ARENA_ALLOC(sc, (nall ? nall : 1) * sizeof *sg);
        if (cp_index_build(cp, sc, &ix, cv, valid)) { Arena_dispose(&sc); return CP_ERROR; }
        cp_index_match(&ix, nall, Q, QN, tr, tc, sf, sg);
        for (size_t i = 0; i < nall && !rc; i++)
            if (tr[i] >= 0 && tr[i] >= win[1] && tr[i] < win[3] && tc[i] >= win[0] && tc[i] < win[2])
                rc = cp_hits_add(hits, ih_all[i], tr[i], tc[i]) ? cp_fail(cp, "out of memory") : CP_OK;
        Arena_dispose(&sc);
        for (long long r = 0; r < cv->H - 1 && !rc; r += CLOSEUP_PLACE_SAMPLE_PX)
            for (long long c = 0; c < cv->W - 1; c += CLOSEUP_PLACE_SAMPLE_PX) {
                if (!cp_cell_ok(cv, r, c)) continue;
                double Pc[3], Nc[3], C[3], Ju[3], Jv[3], s1, s2;
                cp_grid_frame(cv, r, c, Pc, Nc);
                if (!cp_finite3(Pc) || !cp_finite3(Nc) || r < win[1] || r >= win[3] || c < win[0] || c >= win[2]) continue;
                cp_edge_frame(cv, r, c, C, Ju, Jv);
                cp_stretch(Ju, Jv, &s1, &s2);
                if (cp_vals_add(s1c, s1) || cp_vals_add(s2c, s2) || cp_dist_add(local, s1, s2, r, c, 0, 0)) { rc = cp_fail(cp, "out of memory"); break; }
            }
    } else {
        long long b0 = win[1] - 16 > 0 ? win[1] - 16 : 0, b1 = win[3] + 16 < cv->H - 1 ? win[3] + 16 : cv->H - 1;
        long long dx = job->has_dx ? job->dx : win[0] - rx0;
        for (long long t0x = win[0]; t0x < win[2] && !rc; t0x += CLOSEUP_AUDIT_TILE) {
            long long t1x = t0x + CLOSEUP_AUDIT_TILE < win[2] ? t0x + CLOSEUP_AUDIT_TILE : win[2];
            long long a0 = t0x - CLOSEUP_PLACE_CARRY_PX > 0 ? t0x - CLOSEUP_PLACE_CARRY_PX : 0;
            long long a1 = t1x + CLOSEUP_PLACE_CARRY_PX < cv->W - 1 ? t1x + CLOSEUP_PLACE_CARRY_PX : cv->W - 1;
            Arena_T sc = Arena_new();
            size_t m = 0;
            for (long long r = b0; r < b1; r++) for (long long c = a0; c < a1; c++) m += (size_t)cp_cell_ok(cv, r, c);
            long long *rr = ARENA_ALLOC(sc, (m ? m : 1) * sizeof *rr), *cc = ARENA_ALLOC(sc, (m ? m : 1) * sizeof *cc);
            double *Pc = ARENA_ALLOC(sc, (m ? m : 1) * 3 * sizeof *Pc);
            size_t nc = 0;
            for (long long r = b0; r < b1; r++)
                for (long long c = a0; c < a1; c++) {
                    if (!cp_cell_ok(cv, r, c)) continue;
                    double nn[3];
                    cp_grid_frame(cv, r, c, Pc + 3 * nc, nn);
                    if (!cp_finite3(Pc + 3 * nc) || !cp_finite3(nn)) continue;
                    rr[nc] = r;
                    cc[nc] = c;
                    if (r >= win[1] && r < win[3] && c >= t0x && c < t1x) {
                        double C[3], Ju[3], Jv[3], s1, s2;
                        cp_edge_frame(cv, r, c, C, Ju, Jv);
                        cp_stretch(Ju, Jv, &s1, &s2);
                        if (cp_vals_add(s1c, s1) || cp_vals_add(s2c, s2) || cp_dist_add(local, s1, s2, r, c, 0, 0)) { rc = cp_fail(cp, "out of memory"); break; }
                    }
                    nc++;
                }
            if (!rc && nc) {
                CpHash hash;
                if (cp_hash_build(cp, sc, &hash, Pc, nc, CLOSEUP_PLACE_MATCH_VOX)) rc = CP_ERROR;
                for (size_t q = 0; q < nall && !rc; q++) {
                    size_t i = ih_all[q];
                    if (gx[i] + dx < t0x || gx[i] + dx >= t1x) continue;
                    size_t jj[1];
                    double d2[1];
                    if (!cp_hash_knearest(&hash, P + 3 * i, CLOSEUP_PLACE_MATCH_VOX * CLOSEUP_PLACE_MATCH_VOX, 1, jj, d2)) continue;
                    long long sr = rr[jj[0]], scc = cc[jj[0]];
                    if (sr >= win[1] && sr < win[3] && scc >= win[0] && scc < win[2] && cp_hits_add(hits, i, sr, scc)) rc = cp_fail(cp, "out of memory");
                }
            }
            Arena_dispose(&sc);
        }
    }
    if (rc) return rc;
    fprintf(stderr, "[closeup audit] %zu window cells, %zu samples matched, %.1f s\n", s1c->n, hits->n, ves_clock_sec() - t0);
    /* what the paste carries of each piece in the box */
    size_t nh = hits->n;
    uint8_t *hitm = ARENA_CALLOC(a, ns ? ns : 1, 1);
    for (size_t q = 0; q < nh; q++) hitm[hits->ih[q]] = 1;
    long long *hl = ARENA_ALLOC(a, (nhas ? nhas : 1) * sizeof *hl);
    uint8_t *hh = ARENA_ALLOC(a, nhas ? nhas : 1);
    for (size_t q = 0; q < nall; q++) { hl[q] = pcs[ih_all[q]]; hh[q] = hitm[ih_all[q]]; }
    Pv *fake = pv_dict(a);
    pv_set(a, fake, "pieces", cp_carried(cp, hl, hh, nall));
    cp_drop_defaults(cp, rq, fake);
    Pv *lost, *hidden;
    cp_uncarried(cp, rq, fake, &lost, &hidden);
    if (lost->n) {
        long long *keys = ARENA_ALLOC(a, lost->n * sizeof *keys);
        for (size_t i = 0; i < lost->n; i++) keys[i] = atoll(lost->keys[i]);
        qsort(keys, lost->n, sizeof *keys, cp_cmp_ll);
        CpBuf b = {0};
        char num[48];
        py_repr(CLOSEUP_PLACE_CARRY_MIN, num);
        cb_puts(&b, "pieces ");
        pv_emit(&b, pv_ints(a, keys, lost->n), 0);
        cb_puts(&b, " leave the strip but the close-up holds only ");
        pv_emit(&b, lost, 0);
        cb_printf(&b, " of their box papyrus (at least %s)", num);
        if (b.p) pv_append(a, problems, pv_str(a, b.p));
        free(b.p);
    }
    /* sub-pixel positions of the matched samples on the canvas */
    double *fx = ARENA_ALLOC(a, (nh ? nh : 1) * sizeof *fx), *fy = ARENA_ALLOC(a, (nh ? nh : 1) * sizeof *fy);
    double *du = ARENA_ALLOC(a, (nh ? nh : 1) * sizeof *du), *dv = ARENA_ALLOC(a, (nh ? nh : 1) * sizeof *dv);
    double *off = ARENA_ALLOC(a, (nh ? nh : 1) * sizeof *off);
    for (size_t q = 0; q < nh; q++) {
        double C[3], Ju[3], Jv[3], D[3];
        cp_edge_frame(cv, hits->jr[q], hits->jc[q], C, Ju, Jv);
        const double *Q = P + 3 * hits->ih[q];
        for (int w = 0; w < 3; w++) D[w] = Q[w] - C[w];
        double aa = cp_ein3(Ju, Ju), bb = cp_ein3(Ju, Jv), cc2 = cp_ein3(Jv, Jv), pp = cp_ein3(Ju, D), qq = cp_ein3(Jv, D);
        double det = aa * cc2 - bb * bb;
        det = fabs(det) > 1e-9 ? det : NAN;
        du[q] = (cc2 * pp - bb * qq) / det;
        dv[q] = (aa * qq - bb * pp) / det;
        double r0 = (D[0] - du[q] * Ju[0]) - dv[q] * Jv[0], r1 = (D[1] - du[q] * Ju[1]) - dv[q] * Jv[1], r2 = (D[2] - du[q] * Ju[2]) - dv[q] * Jv[2];
        off[q] = sqrt((r0 * r0 + r1 * r1) + r2 * r2);
        fx[q] = (double)hits->jc[q] + du[q];
        fy[q] = (double)hits->jr[q] + dv[q];
    }
    /* the local scale: close-up px per strip px between samples AUDIT_GAP apart on one fragment */
    double *pos = ARENA_ALLOC(a, (ns ? ns : 1) * 2 * sizeof *pos);
    for (size_t i = 0; i < 2 * ns; i++) pos[i] = NAN;
    for (size_t q = 0; q < nh; q++) { pos[2 * hits->ih[q]] = fx[q]; pos[2 * hits->ih[q] + 1] = fy[q]; }
    long long G = CLOSEUP_AUDIT_GAP, L = CLOSEUP_AUDIT_GAP * CLOSEUP_AUDIT_PX;
    long long pairs_h = 0, pairs_v = 0;
    for (size_t r = 0; r < ny; r++)
        for (size_t c = 0; c + (size_t)G < nx; c++) {
            size_t i0 = r * nx + c, i1 = i0 + (size_t)G;
            double hx0 = (pos[2 * i1] - pos[2 * i0]) / (double)L, hx1 = (pos[2 * i1 + 1] - pos[2 * i0 + 1]) / (double)L;
            long long u0 = cp_u_on(has, u, i0), u1 = cp_u_on(has, u, i1);
            int okh = isfinite(hx0) && isfinite(hx1) && u0 >= 0 && u1 - u0 == L && v[i1] == v[i0];
            if (okh) { pairs_h++; oom |= cp_vals_add(nh_rows, sqrt(hx0 * hx0 + hx1 * hx1)); }
        }
    for (size_t r = 0; r + (size_t)G < ny; r++)
        for (size_t c = 0; c < nx; c++) {
            size_t i0 = r * nx + c, i1 = i0 + (size_t)G * nx;
            double vy0 = (pos[2 * i1] - pos[2 * i0]) / (double)L, vy1 = (pos[2 * i1 + 1] - pos[2 * i0 + 1]) / (double)L;
            long long u0 = cp_u_on(has, u, i0), u1 = cp_u_on(has, u, i1);
            int okv = isfinite(vy0) && isfinite(vy1) && u0 >= 0 && v[i1] - v[i0] == L && u1 == u0;
            if (okv) { pairs_v++; oom |= cp_vals_add(nh_cols, sqrt(vy0 * vy0 + vy1 * vy1)); }
        }
    for (size_t r = 0; r + (size_t)G < ny; r++)
        for (size_t c = 0; c + (size_t)G < nx; c++) {
            size_t i0 = r * nx + c, ih1 = i0 + (size_t)G, iv1 = i0 + (size_t)G * nx;
            double h0 = (pos[2 * ih1] - pos[2 * i0]) / (double)L, h1 = (pos[2 * ih1 + 1] - pos[2 * i0 + 1]) / (double)L;
            double w0 = (pos[2 * iv1] - pos[2 * i0]) / (double)L, w1 = (pos[2 * iv1 + 1] - pos[2 * i0 + 1]) / (double)L;
            long long u0 = cp_u_on(has, u, i0), uh = cp_u_on(has, u, ih1), uv = cp_u_on(has, u, iv1);
            int okh = isfinite(h0) && isfinite(h1) && u0 >= 0 && uh - u0 == L && v[ih1] == v[i0];
            int okv = isfinite(w0) && isfinite(w1) && u0 >= 0 && v[iv1] - v[i0] == L && uv == u0;
            if (!(okh && okv)) continue;
            double a2 = h0 * h0 + h1 * h1, c2 = w0 * w0 + w1 * w1, b2 = h0 * w0 + h1 * w1;
            double t2 = 0.5 * (a2 + c2), d2 = sqrt(np_max0(0.25 * ((a2 - c2) * (a2 - c2)) + b2 * b2));
            oom |= cp_vals_add(svmax, sqrt(t2 + d2));
            oom |= cp_vals_add(svmin, sqrt(np_max0(t2 - d2)));
        }
    Pv *scale = pv_dict(a);
    pv_set(a, scale, "along_rows", cp_pcts(a, nh_rows->v, nh_rows->n, CP_Q4, 4));
    pv_set(a, scale, "along_cols", cp_pcts(a, nh_cols->v, nh_cols->n, CP_Q4, 4));
    pv_set(a, scale, "sv_max", cp_pcts(a, svmax->v, svmax->n, CP_Q4, 4));
    pv_set(a, scale, "sv_min", cp_pcts(a, svmin->v, svmin->n, CP_Q4, 4));
    long long pr[2] = {pairs_h, pairs_v};
    pv_set(a, scale, "pairs", pv_ints(a, pr, 2));
    if (oom) return cp_fail(cp, "out of memory");
    /* the pairs within AUDIT_VOX: the paired geometry and the stacks at the same papyrus */
    size_t ng = 0;
    long long *gi = ARENA_ALLOC(a, (nh ? nh : 1) * sizeof *gi), *cr = ARENA_ALLOC(a, (nh ? nh : 1) * sizeof *cr),
              *ccol = ARENA_ALLOC(a, (nh ? nh : 1) * sizeof *ccol);
    for (size_t q = 0; q < nh; q++) {
        int g = off[q] <= CLOSEUP_AUDIT_VOX && fabs(du[q]) <= 0.75 && fabs(dv[q]) <= 0.75;
        size_t i = hits->ih[q];
        if (g && isfinite(s1src[i]) && isfinite(s2src[i]) && s2src[i] > 0) {
            double C[3], Ju[3], Jv[3], p1, p2;
            cp_edge_frame(cv, hits->jr[q], hits->jc[q], C, Ju, Jv);
            cp_stretch(Ju, Jv, &p1, &p2);
            if (cp_dist_add(paired, p1, p2, gy[i], gx[i], s1src[i], s2src[i])) return cp_fail(cp, "out of memory");
        }
        if (!g) continue;
        long long rr = (long long)rint(fy[q]) - win[1], c = (long long)rint(fx[q]) - win[0];
        if (rr < 0 || rr >= wh || c < 0 || c >= ww) continue;
        gi[ng] = (long long)i;
        cr[ng] = rr;
        ccol[ng] = c;
        ng++;
    }
    long long D = vol.D;
    double *sa = ARENA_ALLOC(a, (size_t)D * (ng ? ng : 1) * sizeof *sa), *sb = ARENA_ALLOC(a, (size_t)D * (ng ? ng : 1) * sizeof *sb);
    long long *gv = ARENA_ALLOC(a, (ng ? ng : 1) * sizeof *gv), *gu = ARENA_ALLOC(a, (ng ? ng : 1) * sizeof *gu),
              *pc = ARENA_ALLOC(a, (ng ? ng : 1) * sizeof *pc);
    for (size_t q = 0; q < ng; q++) { gv[q] = v[gi[q]]; gu[q] = u[gi[q]]; pc[q] = job->source[0] + ccol[q]; }
    if (cp_vol_points(cp, &vol, ng, gv, gu, sa) || cp_vol_points(cp, &vol, ng, cr, pc, sb)) return CP_ERROR;
    long long un_s = 0, un_c = 0;
    size_t nk = 0;
    for (size_t q = 0; q < ng; q++) {
        int za = 1, zb = 1;
        for (long long d = 0; d < D; d++) { za &= sa[(size_t)d * ng + q] == 0; zb &= sb[(size_t)d * ng + q] == 0; }
        un_s += za;
        un_c += zb;
        if (za || zb) continue;
        gi[nk] = gi[q]; cr[nk] = cr[q]; ccol[nk] = ccol[q]; gv[nk] = gv[q]; gu[nk] = gu[q];
        for (long long d = 0; d < D; d++) { sa[(size_t)d * ng + nk] = sa[(size_t)d * ng + q]; sb[(size_t)d * ng + nk] = sb[(size_t)d * ng + q]; }
        nk++;
    }
    /* compact the kept columns (D x nk, layer-major as numpy's sa[:, keep]) */
    for (long long d = 0; d < D; d++) {
        memmove(sa + (size_t)d * nk, sa + (size_t)d * ng, nk * sizeof *sa);
        memmove(sb + (size_t)d * nk, sb + (size_t)d * ng, nk * sizeof *sb);
    }
    /* the strip's depth-restored cells compared in their render order, the close-up's (cp_strip_restored) */
    signed char *rflag = ARENA_ALLOC(a, nk ? nk : 1);
    if (cp_strip_restored(cp, job->report, nk, gv, gu, rflag)) return CP_ERROR;
    long long n_restored = 0, n_unknown = 0;
    for (size_t q = 0; q < nk; q++) {
        n_unknown += rflag[q] < 0;
        if (rflag[q] != 1) continue;
        n_restored++;
        for (long long d = 0; d < D / 2; d++) {
            double t = sa[(size_t)d * nk + q];
            sa[(size_t)d * nk + q] = sa[(size_t)(D - 1 - d) * nk + q];
            sa[(size_t)(D - 1 - d) * nk + q] = t;
        }
    }
    Pv *unrendered = pv_dict(a);
    pv_set(a, unrendered, "strip", pv_int(a, un_s));
    pv_set(a, unrendered, "closeup", pv_int(a, un_c));
    /* the CT page and the published map the annotator shows */
    Pv *ct, *mp;
    if (cp_pasted(cp, job->root, job->ct_page, rq->cid, job->source[0], nk, gv, gu, cr, ccol, &ct) ||
        cp_pasted(cp, job->root, job->base_map, rq->cid, job->source[0], nk, gv, gu, cr, ccol, &mp)) return CP_ERROR;
    /* the layers: spread, depth, correlations by lag and by layer, contrast by layer */
    Pv *lag = pv_dict(a);
    lag->intkeys = 1;
    for (long long kk = -3; kk <= 3; kk++) {
        long long x0 = kk < 0 ? -kk : 0, x1 = D - kk < D ? D - kk : D;
        char key[8];
        snprintf(key, sizeof key, "%lld", kk);
        if (nk > 1) {
            size_t m = x1 > x0 ? (size_t)(x1 - x0) * nk : 0;
            pv_set(a, lag, key, pv_float(a, py_round(np_corrcoef(sa + (size_t)x0 * nk, sb + (size_t)(x0 + kk) * nk, m), 4)));
        } else {
            pv_set(a, lag, key, pv_none(a));
        }
    }
    Pv *layers = cp_spread_match(a, sa, sb, (size_t)D * nk);
    if (nk) {
        double *ma = ARENA_ALLOC(a, (size_t)D * sizeof *ma), *mb = ARENA_ALLOC(a, (size_t)D * sizeof *mb);
        for (long long d = 0; d < D; d++) { ma[d] = np_mean(sa + (size_t)d * nk, nk); mb[d] = np_mean(sb + (size_t)d * nk, nk); }
        pv_set(a, layers, "depth", cp_depth_scale(a, ma, mb, (size_t)D));
    } else {
        pv_set(a, layers, "depth", pv_none(a));
    }
    pv_set(a, layers, "corr_by_lag", lag);
    Pv *cbl = pv_list(a), *ctl = pv_list(a);
    for (long long d = 0; d < D; d++) {
        const double *xa = sa + (size_t)d * nk, *xb = sb + (size_t)d * nk;
        pv_append(a, cbl, nk > 1 ? pv_float(a, py_round(np_corrcoef(xa, xb, nk), 3)) : pv_none(a));
        double sda = nk > 1 ? np_std(xa, nk) : 0;
        pv_append(a, ctl, nk > 1 && sda > 0 ? pv_float(a, py_round(np_std(xb, nk) / sda, 3)) : pv_none(a));
    }
    pv_set(a, layers, "corr_by_layer", cbl);
    pv_set(a, layers, "contrast_by_layer", ctl);
    Pv *restored = pv_dict(a);
    pv_set(a, restored, "pairs", pv_int(a, n_restored));
    pv_set(a, restored, "unknown", pv_int(a, n_unknown));
    pv_set(a, layers, "strip_depth_restored", restored);
    /* the record */
    Pv *au = pv_dict(a);
    pv_set(a, au, "id", pv_str(a, rq->cid));
    pv_set(a, au, "created_utc", pv_str(a, job->created));
    pv_set(a, au, "line", pv_str(a, job->line));
    pv_set(a, au, "rect", pv_ints(a, rq->rect, 4));
    pv_set(a, au, "window", pv_ints(a, win, 4));
    pv_set(a, au, "sizes", sizes);
    pv_set(a, au, "layers_meta", lay);
    pv_set(a, au, "samples", pv_int(a, (long long)nhas));
    pv_set(a, au, "matched", pv_int(a, (long long)nh));
    pv_set(a, au, "pairs", pv_int(a, (long long)nk));
    pv_set(a, au, "unrendered_pairs", unrendered);
    pv_set(a, au, "pieces", pv_get(fake, "pieces"));
    pv_set(a, au, "uncarried_staying_samples", hidden);
    pv_set(a, au, "normal_offset_vox", cp_pcts(a, off, nh, CP_Q4, 4));
    pv_set(a, au, "scale", scale);
    double *area = malloc((s1c->n ? s1c->n : 1) * sizeof *area), *area_s = malloc((s1s->n ? s1s->n : 1) * sizeof *area_s);
    if (!area || !area_s) { free(area); free(area_s); return cp_fail(cp, "out of memory"); }
    long long sq_c = 0, sq_s = 0;
    for (size_t i = 0; i < s1c->n; i++) { area[i] = s1c->v[i] * s2c->v[i]; sq_c += s1c->v[i] > CLOSEUP_AUDIT_SQUEEZE; }
    for (size_t i = 0; i < s1s->n; i++) { area_s[i] = s1s->v[i] * s2s->v[i]; sq_s += s1s->v[i] > CLOSEUP_AUDIT_SQUEEZE; }
    Pv *flat = pv_dict(a), *fc = pv_dict(a), *fs = pv_dict(a);
    pv_set(a, fc, "s1", cp_pcts(a, s1c->v, s1c->n, CP_Q4, 4));
    pv_set(a, fc, "s2", cp_pcts(a, s2c->v, s2c->n, CP_Q4, 4));
    pv_set(a, fc, "area", cp_pcts(a, area, s1c->n, CP_Q4, 4));
    pv_set(a, fc, "squeezed", s1c->n ? pv_float(a, py_round((double)sq_c / (double)s1c->n, 4)) : pv_none(a));
    pv_set(a, fs, "s1", cp_pcts(a, s1s->v, s1s->n, CP_Q4, 4));
    pv_set(a, fs, "s2", cp_pcts(a, s2s->v, s2s->n, CP_Q4, 4));
    pv_set(a, fs, "area", cp_pcts(a, area_s, s1s->n, CP_Q4, 4));
    pv_set(a, fs, "squeezed", s1s->n ? pv_float(a, py_round((double)sq_s / (double)s1s->n, 4)) : pv_none(a));
    free(area); free(area_s);
    pv_set(a, flat, "closeup", fc);
    pv_set(a, flat, "strip", fs);
    pv_set(a, au, "flatten", flat);
    pv_set(a, au, "layers", layers);
    pv_set(a, au, "ct", ct);
    pv_set(a, au, "base_map", mp);
    Pv *lg = pv_dict(a), *rl = cp_dist_report(a, local), *rp = cp_dist_report(a, paired);
    pv_set(a, lg, "closeup", rl);
    pv_set(a, lg, "paired", rp);
    pv_set(a, au, "local_geometry", lg);
    Pv *gates = pv_dict(a);
    pv_set(a, gates, "scale_tol", pv_float(a, CLOSEUP_AUDIT_SCALE_TOL));
    pv_set(a, gates, "contrast_tol", pv_float(a, CLOSEUP_AUDIT_CONTRAST_TOL));
    pv_set(a, gates, "min_pairs", pv_int(a, CLOSEUP_AUDIT_MIN_PAIRS));
    pv_set(a, gates, "carry_min", pv_float(a, CLOSEUP_PLACE_CARRY_MIN));
    pv_set(a, au, "gates", gates);
    /* the gates */
    cp_dist_gate(a, rl, rp, problems);
    char num[48], tol[48], ctol[48];
    py_repr(CLOSEUP_AUDIT_SCALE_TOL, tol);
    py_repr(CLOSEUP_AUDIT_CONTRAST_TOL, ctol);
    if (nk < (size_t)CLOSEUP_AUDIT_MIN_PAIRS) {
        CpBuf b = {0};
        cb_printf(&b, "the layers: insufficient compared pairs (%zu; %d required)", nk, CLOSEUP_AUDIT_MIN_PAIRS);
        if (b.p) pv_append(a, problems, pv_str(a, b.p));
        free(b.p);
    } else {
        const char *what[4] = {"letters along the rows", "letters along the columns", "the close-up px (largest stretch)",
                               "the close-up px (smallest stretch)"};
        const Pv *qs[4] = {pv_get(scale, "along_rows"), pv_get(scale, "along_cols"), pv_get(fc, "s1"), pv_get(fc, "s2")};
        for (int w = 0; w < 4; w++) {
            if (!qs[w] || qs[w]->kind != PV_LIST || !qs[w]->n || !cp_audit_ratio_outside(pv_num(qs[w]->items[1]), CLOSEUP_AUDIT_SCALE_TOL)) continue;
            CpBuf b = {0};
            py_repr(pv_num(qs[w]->items[1]), num);
            cb_printf(&b, "%s: median scale %s (vox or strip px per px; 1 +- %s)", what[w], num, tol);
            if (b.p) pv_append(a, problems, pv_str(a, b.p));
            free(b.p);
        }
        const Pv *dep = pv_get(layers, "depth"), *ds = dep && dep->kind == PV_DICT ? pv_get(dep, "scale") : NULL;
        if (ds && ds->kind == PV_FLOAT && cp_audit_ratio_outside(ds->f, CLOSEUP_AUDIT_SCALE_TOL)) {
            CpBuf b = {0};
            py_repr(ds->f, num);
            cb_printf(&b, "the layers: depth scale %s against the strip (1 +- %s)", num, tol);
            if (b.p) pv_append(a, problems, pv_str(a, b.p));
            free(b.p);
        }
        const char *whats[2] = {"the layers", "the CT page"};
        const Pv *ms[2] = {layers, ct};
        for (int w = 0; w < 2; w++) {
            const Pv *cst = pv_get(ms[w], "contrast_std");
            if (!cst || cst->kind != PV_FLOAT || !cp_audit_ratio_outside(cst->f, CLOSEUP_AUDIT_CONTRAST_TOL)) continue;
            CpBuf b = {0};
            py_repr(cst->f, num);
            cb_printf(&b, "%s: contrast %s of the strip's at the same papyrus (1 +- %s)", whats[w], num, ctol);
            if (b.p) pv_append(a, problems, pv_str(a, b.p));
            free(b.p);
        }
    }
    pv_set(a, au, "problems", problems);
    if (job->out && cp_write_text(cp, job->out, pv_file_text(a, au))) return CP_ERROR;
    /* the log line */
    CpBuf b = {0};
    char pairs[40];
    py_thousands((long long)nk, pairs, sizeof pairs);
    const Pv *ar = pv_get(scale, "along_rows"), *ac = pv_get(scale, "along_cols"), *s1 = pv_get(fc, "s1");
    cb_printf(&b, "%s: signal audit -- %s pairs; scale rows/cols p50 ", rq->cid, pairs);
    pv_emit(&b, ar && ar->kind == PV_LIST ? ar->items[1] : NULL, 0);
    cb_puts(&b, "/");
    pv_emit(&b, ac && ac->kind == PV_LIST ? ac->items[1] : NULL, 0);
    cb_puts(&b, "; close-up s1 p50/p95 ");
    Pv *mid = pv_list(a);
    pv_append(a, mid, s1 && s1->kind == PV_LIST ? s1->items[1] : pv_none(a));
    pv_append(a, mid, s1 && s1->kind == PV_LIST ? s1->items[2] : pv_none(a));
    pv_emit(&b, mid, 0);
    cb_puts(&b, ", squeezed ");
    pv_emit(&b, pv_get(fc, "squeezed"), 0);
    cb_puts(&b, " (strip ");
    pv_emit(&b, pv_get(fs, "squeezed"), 0);
    cb_puts(&b, "); layers contrast ");
    pv_emit(&b, pv_get(layers, "contrast_std"), 0);
    cb_puts(&b, ", depth ");
    const Pv *dep = pv_get(layers, "depth");
    pv_emit(&b, dep && dep->kind == PV_DICT ? pv_get(dep, "scale") : NULL, 0);
    cb_puts(&b, "; CT contrast ");
    pv_emit(&b, pv_get(ct, "contrast_std"), 0);
    if (problems->n) { cb_puts(&b, "; PROBLEMS: "); pv_emit(&b, problems, 0); }
    else cb_puts(&b, "; clean");
    if (b.p && !b.bad) cp_log(cp, b.p);
    free(b.p);
    fprintf(stderr, "[closeup audit] %zu pairs compared, %zu problems, %.1f s (%s)\n", nk, problems->n, ves_clock_sec() - t0, cp_tail(job->out ? job->out : ""));
    *au_out = au;
    return CP_OK;
}

/* closeup_splice.signal_audit (the stage's: not a repair, not assembly replacement sources) */
static int cp_audit(Cp *cp, const CpAuditJob *job, CpCanvas *cv, CpSheet *sh, Pv **au_out)
{
    CpAuditHeap hp;
    memset(&hp, 0, sizeof hp);
    hp.paired.paired = 1;
    int rc = cp_audit_body(cp, job, cv, sh, &hp, au_out);
    CpVals *vals[8] = {&hp.s1s, &hp.s2s, &hp.s1c, &hp.s2c, &hp.nh_rows, &hp.nh_cols, &hp.svmax, &hp.svmin};
    for (int i = 0; i < 8; i++) free(vals[i]->v);
    free(hp.hits.ih);
    free(hp.hits.jr);
    free(hp.hits.jc);
    free(hp.local.tiles);
    free(hp.paired.tiles);
    return rc;
}

int CloseupPlace_audit(const char *job_path)
{
    Cp cp;
    memset(&cp, 0, sizeof cp);
    cp.arena = Arena_new();
    cp.log = pv_list(cp.arena);
    CpAuditJob job;
    CpSheet sheet;
    CpCanvas cv;
    memset(&sheet, 0, sizeof sheet);
    memset(&cv, 0, sizeof cv);
    Pv *au = NULL;
    double t0 = ves_clock_sec();
    int rc = cp_audit_job(&cp, job_path, &job);
    if (!rc) rc = cp_canvas_load(&cp, job.base.grid, &cv);
    if (!rc) {
        if (job.rot) cp_canvas_turn(&cv, job.rot);
        cp_apply_trim(&cv, job.trim, job.ntrim);
        rc = cp_audit(&cp, &job, &cv, &sheet, &au);
    }
    cp_sheet_close(&sheet);
    CpBuf out = {0};
    cb_printf(&out, "{\"schema\": \"closeup-audit-v1\", \"status\": \"%s\", ", rc == CP_OK ? "audited" : "error");
    if (rc == CP_OK) { cb_puts(&out, "\"audit\": "); pv_emit(&out, au, 1); }
    else { cb_puts(&out, "\"error\": "); pv_quote(&out, cp.error[0] ? cp.error : "unknown failure", 1); }
    cb_puts(&out, ", \"log\": ");
    pv_emit(&out, cp.log, 1);
    cb_printf(&out, ", \"seconds\": %.3f}\n", ves_clock_sec() - t0);
    if (!out.bad && out.p) fputs(out.p, stdout);
    fflush(stdout);
    if (rc) fprintf(stderr, "closeup audit: %s\n", cp.error[0] ? cp.error : "unknown failure");
    free(out.p);
    Arena_dispose(&cp.arena);
    return rc || out.bad ? 1 : 0;
}
