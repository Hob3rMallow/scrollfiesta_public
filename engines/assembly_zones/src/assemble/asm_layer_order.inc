


























static int ala_order_mode = ASM_LAYER_ORDER;   /* set once, where the case starts */

enum { ALA_ODDS = 11 }; static double ala_odds_table[ALA_ODDS]; static int ala_odds_on = 0;   /* VESUVIUS_LAYER_PRICE, read where the case starts */

#define ASM_LAYER_STEP_VOX 9.0      /* how far the borders of one seam may lie apart, for the own step */
#define ASM_LAYER_STEP_UNKNOWN 0.3  /* vox: the step of a join with fewer than three facing border vertices */

typedef struct AlaStepPoint { float p[3], n[3]; } AlaStepPoint;                       /* a border vertex and its unit normal */
typedef struct AlaStepWork { AlaStepPoint *point; size_t cap; } AlaStepWork;          /* grows, one a thread */
static struct { int32_t *ends; float *step; size_t n; } ala_steps;                    /* measured once a relation (ala_steps_measure) */

static int ala_step_order(const void *x, const void *y)
{ float a = ((const AlaStepPoint *)x)->p[0], b = ((const AlaStepPoint *)y)->p[0]; return a < b ? -1 : a > b; }

/* the box of a chart's border vertices; 0 when it has none (or no geometry) */
static int ala_step_box(const AsmChart *c, float lo[3], float hi[3])
{
    int any = 0; if (!c->xyz || !c->nrm || !c->boundary) return 0;
    for (size_t v = 0; v < c->nv; v++) if (c->boundary[v]) for (int k = 0; k < 3; k++) {
        float x = c->xyz[3*v+(size_t)k]; if (!any || x < lo[k]) lo[k] = x; if (!any || x > hi[k]) hi[k] = x; any |= k == 2;
    }
    return any;
}

/* the border vertices of c in reach of the box lo..hi, by z */
static size_t ala_step_points(const AsmChart *c, const float lo[3], const float hi[3], AlaStepPoint *out)
{
    size_t n = 0;
    for (size_t v = 0; v < c->nv; v++) {
        const float *x = c->xyz+3*v; int in = c->boundary[v] != 0;
        for (int k = 0; k < 3 && in; k++) in = x[k] >= lo[k]-(float)ASM_LAYER_STEP_VOX && x[k] <= hi[k]+(float)ASM_LAYER_STEP_VOX;
        if (in) { memcpy(out[n].p, x, sizeof out[n].p); memcpy(out[n].n, c->nrm+3*v, sizeof out[n].n); n++; }
    }
    qsort(out, n, sizeof *out, ala_step_order); return n;
}

/* sum over x of |(nearest y - x) . mean normal|; y's normals count times sign; adds the number of pairs */
static double ala_step_sum(const AlaStepPoint *x, size_t nx, const AlaStepPoint *y, size_t ny, double sign, size_t *pairs)
{
    double sum = 0; size_t from = 0;
    for (size_t i = 0; i < nx; i++) {
        while (from < ny && (double)y[from].p[0] < (double)x[i].p[0]-ASM_LAYER_STEP_VOX) from++;
        double best = ASM_LAYER_STEP_VOX*ASM_LAYER_STEP_VOX, len = 0, along = 0; size_t at = ny;
        for (size_t j = from; j < ny && (double)y[j].p[0] <= (double)x[i].p[0]+ASM_LAYER_STEP_VOX; j++) {
            double d = 0; for (int k = 0; k < 3; k++) { double e = (double)y[j].p[k]-(double)x[i].p[k]; d += e*e; }
            if (d < best) { best = d; at = j; }
        }
        if (at == ny) continue;
        for (int k = 0; k < 3; k++) { double n = (double)x[i].n[k]+sign*(double)y[at].n[k]; len += n*n; along += n*((double)y[at].p[k]-(double)x[i].p[k]); }
        if (len > 1e-20) sum += fabs(along)/sqrt(len);
        (*pairs)++;
    }
    return sum;
}

/* the own step of two charts, vox; NAN when fewer than three border vertices face each other (or no memory) */
static double ala_step_between(const AsmChart *a, const AsmChart *b, int parity, AlaStepWork *w, size_t *pairs)
{
    float lo[2][3], hi[2][3]; *pairs = 0; memset(lo, 0, sizeof lo); memset(hi, 0, sizeof hi);
    if (!ala_step_box(a, lo[0], hi[0]) || !ala_step_box(b, lo[1], hi[1])) return NAN;
    if (w->cap < a->nv+b->nv) {
        size_t cap = 2*(a->nv+b->nv); AlaStepPoint *p = realloc(w->point, cap*sizeof *p); if (!p) return NAN;
        w->point = p; w->cap = cap;
    }
    size_t na = ala_step_points(a, lo[1], hi[1], w->point), nb = ala_step_points(b, lo[0], hi[0], w->point+na); double sign = parity ? -1 : 1;
    double sum = ala_step_sum(w->point, na, w->point+na, nb, sign, pairs); sum += ala_step_sum(w->point+na, nb, w->point, na, sign, pairs);
    return *pairs >= 3 ? sum/(double)*pairs : NAN;
}

static double ala_step_relation(const AsmRun *run, const AsmRelation *r, AlaStepWork *w, size_t *pairs)
{
    *pairs = 0; if (r->a < 0 || r->b < 0 || (size_t)r->a >= run->n_charts || (size_t)r->b >= run->n_charts || r->a == r->b) return NAN;
    return ala_step_between(run->charts+r->a, run->charts+r->b, (r->flags & ASM_REL_PARITY) != 0, w, pairs);
}

static void ala_steps_drop(void) { free(ala_steps.ends); free(ala_steps.step); memset(&ala_steps, 0, sizeof ala_steps); }

/* the own step of every relation the run has now, kept for ala_step; with dir also <dir>/layer_own_step.csv.  0, or -1 */
static int ala_steps_measure(const AsmRun *run, int workers, const char *dir)
{
    int n = (int)run->n_rels, i = 0, bad = 0; ala_steps_drop(); if (n <= 0) return 0;
    size_t *pairs = calloc((size_t)n, sizeof *pairs); ala_steps.ends = malloc(2*(size_t)n*sizeof *ala_steps.ends); ala_steps.step = malloc((size_t)n*sizeof *ala_steps.step);
    if (!pairs || !ala_steps.ends || !ala_steps.step) { free(pairs); ala_steps_drop(); return -1; }
#pragma omp parallel num_threads(workers)
    {
        AlaStepWork w = {NULL, 0};
#pragma omp for schedule(dynamic,256)
        for (i = 0; i < n; i++) {
            const AsmRelation *r = run->rels+i; ala_steps.ends[2*(size_t)i] = r->a; ala_steps.ends[2*(size_t)i+1] = r->b;
            ala_steps.step[i] = (float)ala_step_relation(run, r, &w, pairs+i);
        }
        free(w.point);
    }
    ala_steps.n = (size_t)n;
    if (dir) {
        char path[2048]; snprintf(path, sizeof path, "%s/layer_own_step.csv", dir); FILE *fp = fopen(path, "wb");
        if (!fp) bad = 1;
        else {
            bad |= fputs("relation,chart_a,chart_b,own_step,pairs\n", fp) < 0;
            for (i = 0; i < n; i++) if (isfinite(ala_steps.step[i])) bad |= fprintf(fp, "%d,%d,%d,%.4f,%zu\n", i, (int)run->rels[i].a, (int)run->rels[i].b, (double)ala_steps.step[i], pairs[i]) < 0;
            bad |= fclose(fp) != 0;
        }
    }
    free(pairs); return bad ? -1 : 0;
}

/* a join's own step: the measured one, or measured now for a join that came later (a trimmed child's) */
static double ala_step(const AsmRun *run, const AsmRelation *r)
{
    size_t i = (size_t)(r-run->rels), pairs = 0; double s = NAN;
    if (i < ala_steps.n && ala_steps.ends[2*i] == r->a && ala_steps.ends[2*i+1] == r->b) s = (double)ala_steps.step[i];
    else { AlaStepWork w = {NULL, 0}; s = ala_step_relation(run, r, &w, &pairs); free(w.point); }
    return isfinite(s) ? s : ASM_LAYER_STEP_UNKNOWN;
}






static struct { int32_t *ends; float *odds; size_t n, rows, known, against; } ala_given;

static void ala_given_drop(void) { free(ala_given.ends); free(ala_given.odds); memset(&ala_given, 0, sizeof ala_given); }

static double ala_given_at(const AsmRun *run, const AsmRelation *r)   /* NAN: not in the table */
{
    size_t i = (size_t)(r-run->rels);
    return i < ala_given.n && ala_given.ends[2*i] == r->a && ala_given.ends[2*i+1] == r->b ? (double)ala_given.odds[i] : NAN;
}

/* the text of column `at` in line (0-based); *len without the comma, the line end and a quote on either side; NULL when there is none */
static const char *ala_given_field(const char *line, int at, size_t *len)
{
    for (; at > 0; at--) { line = strchr(line, ','); if (!line) return NULL; line++; }
    *len = strcspn(line, ",\r\n"); if (*len > 1 && line[0] == '"' && line[*len-1] == '"') { line++; *len -= 2; }
    return line;
}

/* 0; -1: no such file, a column missing, a broken row, or no row that fits this run (nothing is kept then) */
static int ala_given_read(const char *path, const AsmRun *run)
{
    static const char *const name[4] = {"relation", "a", "b", "odds"}; char line[4096]; int col[4] = {-1, -1, -1, -1}, bad = 0; size_t n = run->n_rels, len = 0;
    ala_given_drop(); FILE *fp = fopen(path, "rb"); if (!fp) return -1;
    if (!fgets(line, sizeof line, fp)) bad = 1;
    for (int c = 0; !bad && c < 200; c++) {
        const char *f = ala_given_field(line, c, &len); if (!f) break;
        for (int k = 0; k < 4; k++) if (len == strlen(name[k]) && !memcmp(f, name[k], len)) col[k] = c;
    }
    for (int k = 0; k < 4; k++) bad |= col[k] < 0;
    if (!bad) { ala_given.ends = malloc(2*(n+1)*sizeof *ala_given.ends); ala_given.odds = malloc((n+1)*sizeof *ala_given.odds); bad = !ala_given.ends || !ala_given.odds; }
    if (!bad) { ala_given.n = n; for (size_t i = 0; i < n; i++) { ala_given.ends[2*i] = run->rels[i].a; ala_given.ends[2*i+1] = run->rels[i].b; ala_given.odds[i] = NAN; } }
    while (!bad && fgets(line, sizeof line, fp)) {
        double v[4] = {0, 0, 0, 0}; if (line[strspn(line, " \r\n")] == 0) continue;
        for (int k = 0; k < 4 && !bad; k++) {
            const char *f = ala_given_field(line, col[k], &len); char *end = NULL; if (!f || !len) { bad = 1; break; }
            v[k] = strtod(f, &end); bad = end != f+len || !isfinite(v[k]) || (k < 3 && (v[k] < 0 || v[k] > INT32_MAX || v[k] != floor(v[k])));
        }
        if (bad) break;
        ala_given.rows++; size_t i = (size_t)v[0]; if (i >= n) continue;
        int32_t a = (int32_t)v[1], b = (int32_t)v[2], ra = run->rels[i].a, rb = run->rels[i].b;
        if (!((a == ra && b == rb) || (a == rb && b == ra)) || isfinite(ala_given.odds[i])) continue;
        ala_given.odds[i] = (float)v[3]; ala_given.known++; ala_given.against += v[3] < 0;
    }
    bad |= ferror(fp) != 0; fclose(fp); if (bad || !ala_given.known) { ala_given_drop(); return -1; }
    return 0;
}

/* the numbers of VESUVIUS_LAYER_PRICE: ten, or eleven with the own step's (else 0); 0 and nothing written for anything else */
static int ala_odds_read(const char *env, double table[ALA_ODDS])
{
    double t[ALA_ODDS] = {0}; if (!env || !*env) return 0;
    for (int k = 0; k < ALA_ODDS; k++) {
        char *end = NULL; t[k] = strtod(env, &end); if (end == env || !isfinite(t[k])) return 0;
        if (!*end && k >= ALA_ODDS-2) break;                                 /* the eleventh may be missing */
        if (*end != ',' || k == ALA_ODDS-1) return 0;
        env = end+1;
    }
    memcpy(table, t, sizeof t); return 1;
}

/* The price the box set itself (asm_layer_self.inc): the logarithm of the odds that a join is WRONG is the sum of c[k] times its measures.  median: what stands
 * for a join's climb (levels, far) and own step where they were not measured. */
enum { ALA_SELF_TERMS = 20 };
static struct { int on; double c[ALA_SELF_TERMS], median[3]; } ala_self_price;
static struct { float *two; size_t n; } ala_climbs;                                   /* levels and far of every relation, kept when the climb was measured */


static void ala_self_row(const AsmRun *run, const AsmRelation *r, int cls, double levels, double far_, double step, const double median[3], double v[ALA_SELF_TERMS])
{
    double small = fmax(fmin(run->charts[r->a].area3d, run->charts[r->b].area3d), 1), len = isfinite(r->seam_len) ? fmax(r->seam_len, 1) : 1, hits = (double)r->corr_count;
    double l = isfinite(levels) ? fmin(levels, 9) : median[0], f = isfinite(far_) ? fmin(fabs(far_), 9) : median[1], s = isfinite(step) ? fmin(step, 5) : median[2];
    v[0] = 1; for (int k = 1; k < 5; k++) v[k] = cls == k;
    v[5] = log(len); v[6] = log(fmax(hits, 1)); v[7] = fmin(hits/len, 3); v[8] = isfinite(r->rms) ? fmin(fabs(r->rms), 6) : 6;
    v[9] = isfinite(r->mean_gap) ? fmin(fabs(r->mean_gap), 6) : 3; v[10] = isfinite(r->normal_gap) ? fmin(fabs(r->normal_gap), 4) : 3;
    v[11] = log(small); v[12] = fmin(len/sqrt(small), 4); v[13] = l; v[14] = fmax(l-4, 0); v[15] = f; v[16] = fmax(f-4, 0);
    v[17] = fmin(s, .3); v[18] = s; v[19] = fmax(s-2, 0);
}

static double ala_self_odds(const AsmRun *run, const AsmRelation *r, int cls, double levels, double far_, double step)
{
    double v[ALA_SELF_TERMS], z = 0; if (cls == 0) return 9.2;                            /* a chart's own cut: no doubt about it */
    ala_self_row(run, r, cls, levels, far_, step, ala_self_price.median, v); for (int k = 0; k < ALA_SELF_TERMS; k++) z += ala_self_price.c[k]*v[k];
    return -z;
}

/* the logarithm of the odds that a join of this class is right */
static double ala_odds(const AsmRun *run, const AsmRelation *r, int cls)
{
    double given = ala_given_at(run, r); if (!isfinite(given) && ala_self_price.on) given = ala_self_odds(run, r, cls, NAN, NAN, ala_step(run, r));
    if (isfinite(given)) return fmin(fmax(given, .05), 9.2);
    const double *t = ala_odds_table; int k = cls < 1 || cls > 5 ? 1 : cls == 5 && AsmContactSplit_pair(run, r) ? 6 : cls;
    double len = isfinite(r->seam_len) && r->seam_len > 5 ? r->seam_len : 5, gap = isfinite(r->mean_gap) ? fmin(fabs(r->mean_gap), 5) : 5;
    double across = isfinite(r->normal_gap) ? fmin(fabs(r->normal_gap), 3) : 3, rms = isfinite(r->rms) && r->rms >= 0 ? fmin(r->rms, 1e3) : 1e3;
    double z = t[k-1]+t[6]*log(len/100)+t[7]*(gap-.5)+t[8]*across+t[9]*(log(rms+.05)+.7)+(cls == 0 ? t[0] : 0);
    if (t[10] != 0) z += t[10]*log(ala_step(run, r)+.1);
    return z > .05 ? z : .05;
}

static double ala_evidence(const AsmRelation *r, int cls, int mode)
{
    static const double trust[6] = {1, 1, .5, .3, .3, .3};
    double len = isfinite(r->seam_len) && r->seam_len > 0 ? r->seam_len : 0;
    return mode == 2 || cls < 0 || cls > 5 ? len : trust[cls]*len;
}

static int ala_evidence_order(const void *x, const void *y)
{
    const AlaCand *a = x, *b = y;
    if ((a->cls == 0) != (b->cls == 0)) return a->cls == 0 ? -1 : 1;
    if (a->score != b->score) return a->score > b->score ? -1 : 1;
    return a->rel < b->rel ? -1 : a->rel > b->rel;
}

/* cand[0..n) in the order the grouping meets them (the score is read by the sort only) */
static void ala_sort_candidates(const AsmRun *run, AlaCand *cand, size_t n)
{
    if (ala_order_mode > 0) for (size_t k = 0; k < n; k++)
        cand[k].score = ala_order_mode == 3 ? ala_odds(run, run->rels+cand[k].rel, cand[k].cls) : ala_evidence(run->rels+cand[k].rel, cand[k].cls, ala_order_mode);
    qsort(cand, n, sizeof *cand, ala_order_mode > 0 ? ala_evidence_order : ala_cand_order);
}
