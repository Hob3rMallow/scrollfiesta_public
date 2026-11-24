/* The close-up stage's duplication check (closeup_place.c; 2026-10-28, phase 2 of the stage port): what the pasted
 * window would show besides the box's own papyrus, and whether any of it is papyrus the annotator already shows in
 * another line -- closeup_splice.duplication_check, cell_kinds, regions_displayed, sheet_displayed_spans,
 * duplication_summary and cmd_stage's gate, value for value.  sheet_strip --closeup-duplication <job.json>:
 *   {"schema": "closeup-duplication-v1", "status": "checked" | "refused" | "error", "duplication", "trim", "log",
 *    "refusal"}
 * The duplication record is written where the job says (duplication.json) before the gate, as the Python did. */

#define CP_TUPLE_KEY "__tuple__"         /* a list whose repr is a tuple: ('line', piece) */

/* a pair Python holds as a tuple (JSON: an array) */
static Pv *pv_pair(Arena_T a, const char *s, long long i)
{
    Pv *t = pv_list(a);
    t->intkeys = 2;                      /* marks a tuple for repr */
    pv_append(a, t, pv_str(a, s));
    pv_append(a, t, pv_int(a, i));
    return t;
}

/* format(x, '.Nf%') */
static void py_percent(double x, int nd, char *out, size_t cap)
{
    snprintf(out, cap, "%.*f%%", nd, py_round(x * 100.0, nd));
}

/* format(n, ',') */
static void py_thousands(long long n, char *out, size_t cap)
{
    char d[32];
    snprintf(d, sizeof d, "%lld", n < 0 ? -n : n);
    size_t len = strlen(d), k = 0;
    if (n < 0 && k + 1 < cap) out[k++] = '-';
    for (size_t i = 0; i < len && k + 2 < cap; i++) {
        if (i && (len - i) % 3 == 0) out[k++] = ',';
        out[k++] = d[i];
    }
    out[k] = '\0';
}

/* the nearest point at any distance (cKDTree.query without a bound): shells of cells outwards until no unvisited
 * cell can hold a point as close; ties go to the lower index. A query far from every point falls back to all. */
static size_t cp_hash_nearest_any(const CpHash *h, const double q[3])
{
    if (!h->ncell || !cp_finite3(q)) return CP_NOIDX;
    long long ix = (long long)floor((q[0] - h->lo[0]) / h->cell), iy = (long long)floor((q[1] - h->lo[1]) / h->cell),
              iz = (long long)floor((q[2] - h->lo[2]) / h->cell);
    size_t best = CP_NOIDX;
    double bd = INFINITY;
    for (long long k = 0; k <= 64; k++) {
        for (long long a = ix - k; a <= ix + k; a++)
            for (long long b = iy - k; b <= iy + k; b++)
                for (long long c = iz - k; c <= iz + k; c++) {
                    long long m = llabs(a - ix) > llabs(b - iy) ? llabs(a - ix) : llabs(b - iy);
                    if (llabs(c - iz) > m) m = llabs(c - iz);
                    if (m != k || a < 0 || b < 0 || c < 0 || a >= (1 << 21) || b >= (1 << 21) || c >= (1 << 21)) continue;
                    size_t cell = cp_hash_cell(h, cp_hash_key(a, b, c));
                    if (cell == CP_NOIDX) continue;
                    for (size_t s = h->start[cell]; s < h->start[cell + 1]; s++) {
                        size_t i = h->order[s];
                        double d = cp_sqdist(h->P + 3 * i, q);
                        if (d < bd || (d == bd && i < best)) { bd = d; best = i; }
                    }
                }
        double reach = (double)k * h->cell;
        if (best != CP_NOIDX && bd < reach * reach) return best;
    }
    for (size_t i = 0; i < h->n; i++) {                                  /* far from everything: every point */
        if (!cp_finite3(h->P + 3 * i)) continue;
        double d = cp_sqdist(h->P + 3 * i, q);
        if (d < bd || (d == bd && i < best)) { bd = d; best = i; }
    }
    return best;
}

typedef struct CpDupJob {
    CpJob base;                          /* cid, grid, rect, drop_pieces, region, region_valid, layers_report */
    const char *rot, *surface, *surface_chart, *layout, *sheet, *out;
    const char **index;                  /* sheet_index.json candidates, the first that exists */
    size_t nindex;
    const char **regions;                /* every <workspace>/regions/<line>/region.json, sorted */
    size_t nregions;
    long long win[4];
    int override;
} CpDupJob;

static int cp_dup_job(Cp *cp, const char *path, CpDupJob *job)
{
    const char *err = NULL;
    const JsonValue *j = Json_parse_file(cp->arena, path, &err);
    memset(job, 0, sizeof *job);
    if (!j) return cp_fail(cp, "cannot read the duplication job %s%s%s", path, err ? ": " : "", err ? err : "");
    const char *schema = cp_string(j, "schema");
    if (!schema || strcmp(schema, "closeup-duplication-job-v1"))
        return cp_fail(cp, "%s is not a closeup-duplication-job-v1", path);
    CpJob *b = &job->base;
    b->cid = cp_string(j, "cid");
    b->grid = cp_string(j, "grid");
    b->region_valid = cp_string(j, "region_valid");
    b->layers_report = cp_string(j, "layers_report");
    job->rot = cp_string(j, "rot");
    job->surface = cp_string(j, "surface");
    job->surface_chart = cp_string(j, "surface_chart");
    job->layout = cp_string(j, "layout");
    job->sheet = cp_string(j, "sheet");
    job->out = cp_string(j, "duplication");
    job->override = cp_truthy(Json_object_get(j, "override"));
    const JsonValue *drop = Json_object_get(j, "drop_pieces"), *idx = Json_object_get(j, "sheet_index"),
                    *regs = Json_object_get(j, "region_files");
    if (!b->cid || !b->grid || !b->region_valid || !b->layers_report || !job->surface || !job->surface_chart ||
        !job->layout || !job->sheet || cp_lls(Json_object_get(j, "rect"), b->rect, 4) ||
        cp_lls(Json_object_get(j, "window"), job->win, 4) || !drop || Json_type(drop) != JSON_ARRAY ||
        !idx || Json_type(idx) != JSON_ARRAY || !regs || Json_type(regs) != JSON_ARRAY)
        return cp_fail(cp, "%s lacks cid, grid, region_valid, layers_report, surface(_chart), layout, sheet, rect, window, "
                           "drop_pieces, sheet_index or region_files", path);
    if (job->rot && strcmp(job->rot, "rot180") && strcmp(job->rot, "flip_lr") && strcmp(job->rot, "flip_ud"))
        return cp_fail(cp, "unknown close-up canvas turn %s", job->rot);
    b->ndrop = Json_array_len(drop);
    b->drop = ARENA_ALLOC(cp->arena, (b->ndrop ? b->ndrop : 1) * sizeof *b->drop);
    for (size_t i = 0; i < b->ndrop; i++)
        if (cp_ll(Json_array_get(drop, i), &b->drop[i])) return cp_fail(cp, "drop_pieces must be integers");
    job->nindex = Json_array_len(idx);
    job->index = ARENA_ALLOC(cp->arena, (job->nindex ? job->nindex : 1) * sizeof *job->index);
    for (size_t i = 0; i < job->nindex; i++) job->index[i] = Json_as_string(Json_array_get(idx, i));
    job->nregions = Json_array_len(regs);
    job->regions = ARENA_ALLOC(cp->arena, (job->nregions ? job->nregions : 1) * sizeof *job->regions);
    for (size_t i = 0; i < job->nregions; i++) {
        job->regions[i] = Json_as_string(Json_array_get(regs, i));
        if (!job->regions[i]) return cp_fail(cp, "region_files must be paths");
    }
    return cp_region(cp, Json_object_get(j, "region"), &b->reg);
}

static int cp_file_exists(const char *p)
{
    FILE *fp = fopen(p, "rb");
    if (!fp) return 0;
    fclose(fp);
    return 1;
}

/* closeup_cell_sources: each cell's chart (the nearest vertex of the close-up's final surface; its verts are
 * (z, y, x)) and that chart's assembly region (-1: a chart the close-up grew, not in the sheet index) */
static int cp_cell_regions(Cp *cp, Arena_T sc, const CpDupJob *job, size_t n, const double *Pc, long long *region)
{
    FILE *fp = fopen(job->surface, "rb");
    unsigned char hd[64];
    if (!fp || fread(hd, 1, 64, fp) != 64 || memcmp(hd, "VESMESH1", 8)) {
        if (fp) fclose(fp);
        return cp_fail(cp, "cannot read the close-up surface %s", job->surface);
    }
    uint64_t nv, vo;
    memcpy(&nv, hd + 24, 8);
    memcpy(&vo, hd + 40, 8);
    if (!nv || nv > (uint64_t)1 << 32 || fseek(fp, 0, SEEK_SET)) { fclose(fp); return cp_fail(cp, "%s: no vertices", job->surface); }
    float *v = malloc((size_t)nv * 3 * sizeof *v);
    int bad = !v;
#ifdef _WIN32
    bad = bad || _fseeki64(fp, (long long)vo, SEEK_SET);
#else
    bad = bad || fseeko(fp, (off_t)vo, SEEK_SET);
#endif
    bad = bad || fread(v, sizeof *v, (size_t)nv * 3, fp) != (size_t)nv * 3;
    fclose(fp);
    if (bad) { free(v); return cp_fail(cp, "cannot read the vertices of %s", job->surface); }
    double *P = ARENA_ALLOC(sc, (size_t)nv * 3 * sizeof *P);
    for (size_t i = 0; i < (size_t)nv; i++) {
        P[3 * i] = (double)v[3 * i + 2];
        P[3 * i + 1] = (double)v[3 * i + 1];
        P[3 * i + 2] = (double)v[3 * i];
    }
    free(v);
    int32_t *chart = malloc((size_t)nv * sizeof *chart);
    fp = fopen(job->surface_chart, "rb");
    bad = !chart || !fp || fread(chart, sizeof *chart, (size_t)nv, fp) != (size_t)nv;
    if (fp) fclose(fp);
    if (bad) { free(chart); return cp_fail(cp, "cannot read %s for its %llu vertices", job->surface_chart, (unsigned long long)nv); }
    CpHash h;
    if (cp_hash_build(cp, sc, &h, P, (size_t)nv, CLOSEUP_PLACE_MATCH_VOX)) { free(chart); return CP_ERROR; }
    const char *ipath = NULL;
    for (size_t i = 0; i < job->nindex && !ipath; i++) if (job->index[i] && cp_file_exists(job->index[i])) ipath = job->index[i];
    if (!ipath) { free(chart); return cp_fail(cp, "no sheet index for the close-up (%s)", job->nindex ? job->index[job->nindex - 1] : "none"); }
    Arena_Mark mark = Arena_save(cp->arena);
    const char *err = NULL;
    const JsonValue *idx = Json_parse_file(cp->arena, ipath, &err);
    const JsonValue *charts = idx ? Json_object_get(idx, "charts") : NULL;
    if (!charts || Json_type(charts) != JSON_ARRAY) { free(chart); return cp_fail(cp, "cannot read the sheet index %s", ipath); }
    size_t nc = Json_array_len(charts);
    CpOrder *ids = malloc((nc ? nc : 1) * sizeof *ids);
    long long *regs = malloc((nc ? nc : 1) * sizeof *regs);
    if (!ids || !regs) { free(chart); free(ids); free(regs); return cp_fail(cp, "out of memory"); }
    for (size_t i = 0; i < nc; i++) {
        const JsonValue *c = Json_array_get(charts, i);
        if (cp_ll(Json_object_get(c, "id"), &ids[i].key) || cp_ll(Json_object_get(c, "region"), &regs[i])) {
            free(chart); free(ids); free(regs);
            return cp_fail(cp, "the sheet index %s has a chart without id / region", ipath);
        }
        ids[i].i = i;
    }
    Arena_restore(cp->arena, mark);
    qsort(ids, nc, sizeof *ids, cp_cmp_order);
    for (size_t k = 0; k < n; k++) {
        size_t iv = cp_hash_nearest_any(&h, Pc + 3 * k);
        region[k] = -1;
        if (iv == CP_NOIDX || !nc) continue;
        long long c = chart[iv];
        size_t lo = 0, hi = nc;
        while (lo < hi) {
            size_t mid = (lo + hi) / 2;
            if (ids[mid].key < c) lo = mid + 1; else hi = mid;
        }
        if (lo >= nc) lo = nc - 1;
        if (ids[lo].key == c) region[k] = regs[ids[lo].i];
    }
    free(chart); free(ids); free(regs);
    return CP_OK;
}

typedef struct CpSpan { long long u0, u1, piece; const char *line; } CpSpan;

static int cp_cmp_span(const void *x, const void *y)
{
    const CpSpan *a = x, *b = y;
    if (a->u0 != b->u0) return (a->u0 > b->u0) - (a->u0 < b->u0);
    if (a->u1 != b->u1) return (a->u1 > b->u1) - (a->u1 < b->u1);
    int s = strcmp(a->line, b->line);
    if (s) return s;
    return (a->piece > b->piece) - (a->piece < b->piece);
}

/* sheet_displayed_spans: the sheet columns the annotator shows, from every line region's own fragments */
static CpSpan *cp_displayed_spans(Cp *cp, const CpDupJob *job, size_t *n)
{
    size_t cap = 0;
    CpSpan *sp = NULL;
    *n = 0;
    for (size_t i = 0; i < job->nregions; i++) {
        const char *p = job->regions[i], *s1 = NULL, *s0 = NULL;
        for (const char *q = p; *q; q++) if (*q == '/' || *q == '\\') { s0 = s1; s1 = q; }
        const char *dir = s0 ? s0 + 1 : p;                              /* <regions>/<dir>/region.json: the folder */
        if (!strncmp(dir, "cu", 2)) continue;
        Arena_Mark mark = Arena_save(cp->arena);
        const JsonValue *r = Json_parse_file(cp->arena, p, NULL);
        const char *sheet = r ? Json_as_string(Json_object_get(r, "sheet")) : NULL, *name = r ? Json_as_string(Json_object_get(r, "name")) : NULL;
        const JsonValue *line = r ? Json_object_get(r, "line") : NULL, *frs = r ? Json_object_get(r, "fragments") : NULL;
        if (!r || !sheet || strcmp(sheet, job->sheet) || !line || Json_type(line) == JSON_NULL || cp_truthy(Json_object_get(r, "closeup")) || !name) {
            Arena_restore(cp->arena, mark);
            continue;
        }
        size_t nf = Json_array_len(frs), add = 0;
        CpSpan *got = malloc((nf ? nf : 1) * sizeof *got);
        if (!got) { Arena_restore(cp->arena, mark); free(sp); cp_fail(cp, "out of memory"); return NULL; }
        for (size_t k = 0; k < nf; k++) {
            const JsonValue *f = Json_array_get(frs, k), *pc = Json_object_get(f, "piece");
            long long s[4];
            if (cp_truthy(Json_object_get(f, "closeup"))) continue;
            if (cp_lls(Json_object_get(f, "source"), s, 4)) continue;
            got[add].u0 = s[0];
            got[add].u1 = s[2];
            got[add].piece = -1;
            if (pc) cp_ll(pc, &got[add].piece);
            add++;
        }
        size_t nl = strlen(name);
        char *keep = malloc(nl + 1);
        if (!keep) { free(got); Arena_restore(cp->arena, mark); free(sp); cp_fail(cp, "out of memory"); return NULL; }
        memcpy(keep, name, nl + 1);
        Arena_restore(cp->arena, mark);
        const char *nm = cp_strdup(cp->arena, keep);
        free(keep);
        if (*n + add > cap) {
            size_t c2 = cap ? cap * 2 : 1024;
            while (c2 < *n + add) c2 *= 2;
            CpSpan *g = realloc(sp, c2 * sizeof *g);
            if (!g) { free(got); free(sp); cp_fail(cp, "out of memory"); return NULL; }
            sp = g;
            cap = c2;
        }
        for (size_t k = 0; k < add; k++) { sp[*n] = got[k]; sp[*n].line = nm; (*n)++; }
        free(got);
    }
    if (*n) qsort(sp, *n, sizeof *sp, cp_cmp_span);
    return sp;
}

static int cp_cmp_pair(const void *x, const void *y)
{
    const Pv *a = *(Pv *const *)x, *b = *(Pv *const *)y;
    int s = strcmp(a->items[0]->s, b->items[0]->s);
    return s ? s : (a->items[1]->i > b->items[1]->i) - (a->items[1]->i < b->items[1]->i);
}

/* regions_displayed: of the adopted regions, those shown in a line -- one of their charts' origin (region_pack.csv
 * du) inside a displayed span -> {region: sorted [(line, piece)]} (a dict Python keys with ints) */
static int cp_regions_displayed(Cp *cp, const CpDupJob *job, const long long *want, size_t nw, const CpSpan *sp, size_t ns, Pv **out)
{
    Arena_T a = cp->arena;
    *out = pv_dict(a);
    (*out)->intkeys = 1;
    if (!ns || !nw) return CP_OK;
    char path[2100];
    snprintf(path, sizeof path, "%s/region_pack.csv", job->layout);
    FILE *fp = fopen(path, "rb");
    if (!fp) return cp_fail(cp, "cannot read %s", path);
    char *line = malloc(1 << 16);
    if (!line) { fclose(fp); return cp_fail(cp, "out of memory"); }
    int col_r = -1, col_du = -1, rc = CP_OK;
    if (fgets(line, 1 << 16, fp)) {
        int k = 0;
        for (char *s = line; s; k++) {
            char *e = strpbrk(s, ",\r\n");
            size_t len = e ? (size_t)(e - s) : strlen(s);
            if (len == 16 && !strncmp(s, "protected_region", 16)) col_r = k;
            if (len == 2 && !strncmp(s, "du", 2)) col_du = k;
            s = e && *e == ',' ? e + 1 : NULL;
        }
    }
    if (col_r < 0 || col_du < 0) { free(line); fclose(fp); return cp_fail(cp, "%s has no protected_region / du columns", path); }
    while (fgets(line, 1 << 16, fp)) {
        long long R = LLONG_MIN;
        double du = NAN;
        int k = 0;
        for (char *s = line; s; k++) {
            if (k == col_r) R = strtoll(s, NULL, 10);
            if (k == col_du) du = strtod(s, NULL);
            char *e = strchr(s, ',');
            s = e ? e + 1 : NULL;
        }
        size_t lo = 0, hi = nw;
        while (lo < hi) { size_t mid = (lo + hi) / 2; if (want[mid] < R) lo = mid + 1; else hi = mid; }
        if (lo >= nw || want[lo] != R || !isfinite(du)) continue;
        lo = 0;
        hi = ns;
        while (lo < hi) { size_t mid = (lo + hi) / 2; if ((double)sp[mid].u0 <= du) lo = mid + 1; else hi = mid; }
        if (!lo || !(du < (double)sp[lo - 1].u1)) continue;
        char key[32];
        snprintf(key, sizeof key, "%lld", R);
        Pv *set = pv_get(*out, key);
        if (!set) { set = pv_list(a); pv_set(a, *out, key, set); }
        int dup = 0;
        for (size_t i = 0; i < set->n && !dup; i++)
            dup = !strcmp(set->items[i]->items[0]->s, sp[lo - 1].line) && set->items[i]->items[1]->i == sp[lo - 1].piece;
        if (!dup) pv_append(a, set, pv_pair(a, sp[lo - 1].line, sp[lo - 1].piece));
    }
    if (ferror(fp)) rc = cp_fail(cp, "cannot read %s", path);
    free(line);
    fclose(fp);
    for (size_t i = 0; i < (*out)->n; i++) qsort((*out)->items[i]->items, (*out)->items[i]->n, sizeof(Pv *), cp_cmp_pair);
    /* Python builds the dict in region_pack.csv row order; regions_displayed's caller only reads it by key */
    return rc;
}

static int cp_cmp_llp(const void *x, const void *y)
{
    long long a = *(const long long *)x, b = *(const long long *)y;
    return (a > b) - (a < b);
}

/* duplication_check + cmd_stage's record, log line and gate */
static int cp_duplication(Cp *cp, const CpDupJob *job, CpCanvas *cv, CpSheet *sh, Pv **dup_out, Pv *trim)
{
    Arena_T a = cp->arena, sc = Arena_new();
    double t0 = ves_clock_sec();
    if (job->rot) cp_canvas_turn(cv, job->rot);
    long long step = CLOSEUP_PLACE_DUP_STEP;
    size_t m = 0;
    for (long long r = 0; r < cv->H - 1; r += step)
        for (long long c = 0; c < cv->W - 1; c += step) m += (size_t)cp_cell_ok(cv, r, c);
    long long *rr = ARENA_ALLOC(sc, (m ? m : 1) * sizeof *rr), *cc = ARENA_ALLOC(sc, (m ? m : 1) * sizeof *cc);
    double *Pc = ARENA_ALLOC(sc, (m ? m : 1) * 3 * sizeof *Pc);
    size_t n = 0;
    for (long long r = 0; r < cv->H - 1; r += step)
        for (long long c = 0; c < cv->W - 1; c += step) {
            if (!cp_cell_ok(cv, r, c)) continue;
            double nn[3];
            cp_grid_frame(cv, r, c, Pc + 3 * n, nn);
            if (!cp_finite3(Pc + 3 * n) || !cp_finite3(nn)) continue;
            if (c < job->win[0] || c >= job->win[2] || r < job->win[1] || r >= job->win[3]) continue;
            rr[n] = r;
            cc[n] = c;
            n++;
        }
    Pv *dup = pv_dict(a);
    pv_set(a, dup, "window_cells", pv_int(a, (long long)n));
    pv_set(a, dup, "step_px", pv_int(a, step));
    pv_set(a, dup, "limit", pv_float(a, CLOSEUP_PLACE_DUP_MAX));
    pv_set(a, dup, "own_regions", pv_list(a));
    pv_set(a, dup, "kinds", pv_dict(a));
    pv_set(a, dup, "kinds_new", pv_dict(a));
    Pv *adopted = pv_dict(a);
    adopted->intkeys = 1;
    pv_set(a, dup, "adopted_regions", adopted);
    pv_set(a, dup, "displayed_share", pv_float(a, 0.0));
    pv_set(a, dup, "grown_share", pv_float(a, 0.0));
    pv_set(a, dup, "new_share", pv_float(a, 0.0));
    pv_set(a, dup, "trimmed_cells", pv_int(a, 0));
    *dup_out = dup;
    if (!n) { Arena_dispose(&sc); return CP_OK; }
    /* new: no papyrus of the box (its own samples, every DUP_STEP px) within MATCH_VOX */
    CpSamples S;
    if (cp_box_samples(cp, &job->base, sh, &S, step)) { Arena_dispose(&sc); return CP_ERROR; }
    uint8_t *isnew = ARENA_ALLOC(sc, n);
    memset(isnew, 1, n);
    if (S.n) {
        CpHash own;
        if (cp_hash_build(cp, sc, &own, S.P, S.n, CLOSEUP_PLACE_MATCH_VOX)) { Arena_dispose(&sc); return CP_ERROR; }
        for (size_t i = 0; i < n; i++) {
            size_t j[1];
            double d[1];
            isnew[i] = !cp_hash_knearest(&own, Pc + 3 * i, CLOSEUP_PLACE_MATCH_VOX * CLOSEUP_PLACE_MATCH_VOX, 1, j, d);
        }
    }
    long long *region = ARENA_ALLOC(sc, n * sizeof *region);
    if (cp_cell_regions(cp, sc, job, n, Pc, region)) { Arena_dispose(&sc); return CP_ERROR; }
    /* cell_kinds: own = regions holding at least OWN_MIN of the cells matched to the box's papyrus */
    long long *matched = ARENA_ALLOC(sc, n * sizeof *matched), *own = ARENA_ALLOC(sc, n * sizeof *own);
    size_t nm = 0, no = 0;
    for (size_t i = 0; i < n; i++) if (!isnew[i]) matched[nm++] = region[i];
    qsort(matched, nm, sizeof *matched, cp_cmp_llp);
    for (size_t i = 0; i < nm;) {
        size_t e = i;
        while (e < nm && matched[e] == matched[i]) e++;
        if (matched[i] >= 0 && (double)(e - i) / (double)nm >= CLOSEUP_PLACE_DUP_OWN_MIN) own[no++] = matched[i];
        i = e;
    }
    uint8_t *kind = ARENA_ALLOC(sc, n);                                 /* 0 adopted, 1 grown, 2 own */
    for (size_t i = 0; i < n; i++) {
        int is_own = 0;
        for (size_t k = 0; k < no && !is_own; k++) is_own = region[i] == own[k];
        kind[i] = (uint8_t)(is_own ? 2 : region[i] < 0 ? 1 : 0);
    }
    Pv *ownl = pv_ints(a, own, no);
    pv_set(a, dup, "own_regions", ownl);
    /* the adopted regions shown in a line */
    long long *ad = ARENA_ALLOC(sc, n * sizeof *ad);
    size_t na = 0;
    for (size_t i = 0; i < n; i++) if (kind[i] == 0) ad[na++] = region[i];
    qsort(ad, na, sizeof *ad, cp_cmp_llp);
    long long *uniq = ARENA_ALLOC(sc, (na ? na : 1) * sizeof *uniq), *cnt = ARENA_ALLOC(sc, (na ? na : 1) * sizeof *cnt);
    size_t nu = 0;
    for (size_t i = 0; i < na;) {
        size_t e = i;
        while (e < na && ad[e] == ad[i]) e++;
        uniq[nu] = ad[i];
        cnt[nu] = (long long)(e - i);
        nu++;
        i = e;
    }
    size_t ns = 0;
    CpSpan *spans = nu ? cp_displayed_spans(cp, job, &ns) : NULL;
    if (cp->error[0]) { free(spans); Arena_dispose(&sc); return CP_ERROR; }
    Pv *shown = NULL;
    int rc = cp_regions_displayed(cp, job, uniq, nu, spans, ns, &shown);
    free(spans);
    if (rc) { Arena_dispose(&sc); return CP_ERROR; }
    /* duplication_summary */
    const char *names[3] = {"adopted", "grown", "own"};
    for (int pass = 0; pass < 2; pass++) {
        Pv *k = pv_dict(a);
        for (int t = 0; t < 3; t++) {
            long long c = 0;
            for (size_t i = 0; i < n; i++) c += kind[i] == t && (pass == 0 || isnew[i]);
            if (c) pv_set(a, k, names[t], pv_int(a, c));
        }
        pv_set(a, dup, pass ? "kinds_new" : "kinds", k);
    }
    for (size_t i = 0; i < nu; i++) {
        char key[32];
        snprintf(key, sizeof key, "%lld", uniq[i]);
        Pv *e = pv_dict(a), *disp = pv_get(shown, key);
        pv_set(a, e, "cells", pv_int(a, cnt[i]));
        Pv *l = pv_list(a);
        for (size_t q = 0; disp && q < disp->n; q++) pv_append(a, l, disp->items[q]);
        pv_set(a, e, "displayed", l);
        pv_set(a, adopted, key, e);
    }
    size_t ntrim = 0, ngrown = 0, nnew = 0;
    for (size_t i = 0; i < n; i++) {
        char key[32];
        snprintf(key, sizeof key, "%lld", region[i]);
        int t = kind[i] == 0 && pv_get(shown, key) != NULL;
        ntrim += (size_t)t;
        ngrown += kind[i] == 1;
        nnew += isnew[i] != 0;
        if (t) {
            long long cell[2] = {rr[i], cc[i]};
            pv_append(a, trim, pv_ints(a, cell, 2));
        }
    }
    pv_set(a, dup, "trimmed_cells", pv_int(a, (long long)ntrim));
    pv_set(a, dup, "displayed_share", pv_float(a, py_round((double)ntrim / (double)n, 4)));
    pv_set(a, dup, "grown_share", pv_float(a, py_round((double)ngrown / (double)n, 4)));
    pv_set(a, dup, "new_share", pv_float(a, py_round((double)nnew / (double)n, 4)));
    fprintf(stderr, "[closeup place] duplication: %zu window cells, %zu new, %zu adopted regions, %zu cells trimmed, %.1f s\n",
            n, nnew, nu, ntrim, ves_clock_sec() - t0);
    Arena_dispose(&sc);
    return CP_OK;
}

/* the record, the log line and the gate (cmd_stage) */
static int cp_dup_gate(Cp *cp, const CpDupJob *job, Pv *dup)
{
    Arena_T a = cp->arena;
    if (job->out && cp_write_text(cp, job->out, pv_file_text(a, dup))) return CP_ERROR;
    Pv *adopted = pv_get(dup, "adopted_regions");
    long long *keys = ARENA_ALLOC(a, (adopted->n ? adopted->n : 1) * sizeof *keys), *sk = ARENA_ALLOC(a, (adopted->n ? adopted->n : 1) * sizeof *sk);
    size_t ns = 0;
    for (size_t i = 0; i < adopted->n; i++) {
        keys[i] = atoll(adopted->keys[i]);
        if (pv_get(adopted->items[i], "displayed")->n) sk[ns++] = keys[i];
    }
    qsort(keys, adopted->n, sizeof *keys, cp_cmp_llp);
    qsort(sk, ns, sizeof *sk, cp_cmp_llp);
    char cells[40], newp[40], disp[40], grown[40], lim[40];
    py_thousands(pv_get(dup, "window_cells")->i, cells, sizeof cells);
    py_percent(pv_num(pv_get(dup, "new_share")), 1, newp, sizeof newp);
    py_percent(pv_num(pv_get(dup, "displayed_share")), 1, disp, sizeof disp);
    py_percent(pv_num(pv_get(dup, "grown_share")), 1, grown, sizeof grown);
    py_percent(CLOSEUP_PLACE_DUP_MAX, 0, lim, sizeof lim);
    CpBuf b = {0};
    cb_printf(&b, "%s: the window's %s cells: ", job->base.cid, cells);
    pv_emit(&b, pv_get(dup, "kinds"), 0);
    cb_printf(&b, " (new material %s); adopted regions ", newp);
    pv_emit(&b, pv_ints(a, keys, adopted->n), 0);
    cb_puts(&b, ", of them displayed in a line ");
    pv_emit(&b, pv_ints(a, sk, ns), 0);
    cb_printf(&b, " = %s of the window (trimmed; refused above %s); grown %s", disp, lim, grown);
    if (!b.bad && b.p) cp_log(cp, b.p);
    free(b.p);
    if (pv_num(pv_get(dup, "displayed_share")) > CLOSEUP_PLACE_DUP_MAX && !job->override) {
        Pv *where = pv_dict(a);
        where->intkeys = 1;
        for (size_t i = 0; i < ns; i++) {
            char key[32];
            snprintf(key, sizeof key, "%lld", sk[i]);
            Pv *d = pv_get(pv_get(adopted, key), "displayed"), *first = pv_list(a);
            for (size_t q = 0; q < d->n && q < 3; q++) pv_append(a, first, d->items[q]);
            pv_set(a, where, key, first);
        }
        CpBuf r = {0};
        cb_printf(&r, "duplication: %s of the window is papyrus the annotator already shows in another line (regions ", disp);
        pv_emit(&r, where, 0);
        cb_printf(&r, "; limit %s): the close-up sits on another line's papyrus; nothing staged (to stage it anyway: "
                      "closeup_splice.py override_audit %s)", lim, job->base.cid);
        cp->refusal = cp_strdup(a, r.p && !r.bad ? r.p : "duplication: the close-up sits on another line's papyrus");
        free(r.p);
        return CP_REFUSED;
    }
    return CP_OK;
}

int CloseupPlace_duplication(const char *job_path)
{
    Cp cp;
    memset(&cp, 0, sizeof cp);
    cp.arena = Arena_new();
    cp.log = pv_list(cp.arena);
    CpDupJob job;
    CpSheet sheet;
    CpCanvas cv;
    memset(&sheet, 0, sizeof sheet);
    memset(&cv, 0, sizeof cv);
    Pv *dup = NULL, *trim = pv_list(cp.arena);
    double t0 = ves_clock_sec();
    int rc = cp_dup_job(&cp, job_path, &job);
    if (!rc) rc = cp_canvas_load(&cp, job.base.grid, &cv);
    if (!rc) rc = cp_duplication(&cp, &job, &cv, &sheet, &dup, trim);
    if (!rc) rc = cp_dup_gate(&cp, &job, dup);
    cp_sheet_close(&sheet);
    CpBuf out = {0};
    cb_puts(&out, "{\"schema\": \"closeup-duplication-v1\", ");
    cb_printf(&out, "\"status\": \"%s\", ", rc == CP_OK ? "checked" : rc == CP_REFUSED ? "refused" : "error");
    if (rc == CP_ERROR) {
        cb_puts(&out, "\"error\": ");
        pv_quote(&out, cp.error[0] ? cp.error : "unknown failure", 1);
    } else {
        cb_puts(&out, "\"duplication\": ");
        pv_emit(&out, dup, 1);
        cb_puts(&out, ", \"trim\": ");
        pv_emit(&out, trim, 1);
        if (rc == CP_REFUSED) {
            cb_puts(&out, ", \"refusal\": ");
            pv_quote(&out, cp.refusal ? cp.refusal : "", 1);
        }
    }
    cb_puts(&out, ", \"log\": ");
    pv_emit(&out, cp.log, 1);
    cb_printf(&out, ", \"seconds\": %.3f}\n", ves_clock_sec() - t0);
    if (!out.bad && out.p) fputs(out.p, stdout);
    fflush(stdout);
    if (rc == CP_ERROR) fprintf(stderr, "closeup duplication: %s\n", cp.error[0] ? cp.error : "unknown failure");
    free(out.p);
    Arena_dispose(&cp.arena);
    return rc == CP_ERROR || out.bad ? 1 : 0;
}
