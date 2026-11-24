#include "asm_wrap_index.h"
#include "asm_axis.h"
#include "../common/arena.h"
#include "../common/l1sync.h"
#include "../common/pipeline_constants.h"
#include "../common/union_find.h"
#include "../common/ves_platform.h"
#include "../common/ves_png.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ====================================================================================================================
 * The post-assembly wrap index: the certified pieces as atomic sites, one integer gauge each, relations from relate's
 * layer hits (normal probes) and candidate seams, an exact L1 synchronisation, and a ledger of everything that does
 * not fit.  See the header and docs/wrap-index-l1-sync-mincost-flow-2026-10-13.md.  CSV ledgers only, never an ASR.
 * ================================================================================================================== */

#define AWI_TAU 6.283185307179586476925286766559
#define AWI_LINE 8192

static double awi_t0 = 0;
static void awi_log(const char *fmt, ...);
#include <stdarg.h>
static void awi_log(const char *fmt, ...)
{
    va_list ap; va_start(ap, fmt);
    fprintf(stderr, "[wrap %7.1fs] ", ves_clock_sec() - awi_t0);
    vfprintf(stderr, fmt, ap); fputc('\n', stderr); va_end(ap);
}

/* ---- CSV ------------------------------------------------------------------------------------------------------------ */

static int awi_split(char *line, char **f, int max)
{
    int n = 0; char *p = line;
    while (n < max) {
        f[n++] = p;
        char *q = strchr(p, ',');
        if (!q) break;
        *q = 0; p = q + 1;
    }
    char *e = f[n - 1] + strlen(f[n - 1]);
    while (e > f[n - 1] && (e[-1] == '\n' || e[-1] == '\r')) *--e = 0;
    return n;
}

static int awi_col(char **f, int nf, const char *name)
{
    for (int i = 0; i < nf; i++) if (!strcmp(f[i], name)) return i;
    return -1;
}

static double awi_wraph(double x) { return x - floor(x + 0.5); }

/* growable double / int arrays (arena-free: malloc, freed at the end of the case) */
typedef struct AwiVec { void *p; size_t n, cap, sz; } AwiVec;
static void *awi_push(AwiVec *v, size_t sz)
{
    if (v->n == v->cap) { v->cap = v->cap ? v->cap * 2 : 1024; v->sz = sz; v->p = realloc(v->p, v->cap * sz); if (!v->p) { fprintf(stderr, "[wrap] out of memory\n"); exit(3); } }
    return (char *)v->p + (v->n++) * sz;
}

/* ---- the context ---------------------------------------------------------------------------------------------------- */

typedef struct AwiPair { int32_t a, b; float seam_len, rms; int8_t kept, outcome, parity; } AwiPair;

/* a path as a JSON string body: Windows backslashes become '/', quotes and control characters are dropped */
static void awi_json_path(const char *s, char *buf, size_t n)
{
    size_t k = 0;
    for (; s && *s && k + 1 < n; s++) {
        const unsigned char ch = (unsigned char)*s;
        if (ch == '\\') buf[k++] = '/';
        else if (ch == '"' || ch < 0x20) continue;
        else buf[k++] = (char)ch;
    }
    buf[k] = 0;
}
typedef struct AwiLayer { int32_t a, b, count; float d; int8_t side, order, nsign; } AwiLayer;
typedef struct AwiVote { uint64_t key; float w; int32_t bpart; int8_t kind, kpart; } AwiVote;   /* kind 0 tangential, 1 radial */
typedef struct AwiRel { int32_t a, b, target, alt, nobs, res; float weight, agree, alt_share; int8_t kind, eligible; } AwiRel;

typedef struct Awi {
    Arena_T arena;
    /* charts */
    int32_t nc; double *z, *y, *x, *area, *r, *theta, *phi; int32_t *cube, *piece, *site, *lift_comp, *ocomp; uint8_t *valid; int8_t *orient;
    double *local_d;                   /* per chart: the median distance of its own first crossings (the local layer spacing) */
    int32_t dup_mid;                   /* second crossings whose first crossing duplicates the target: counted as one wrap */
    double sat_strict;                 /* weighted satisfaction counting only the primary target */
    /* nodes / pieces */
    int64_t nnodes; int64_t *node_parent; double *node_area; uint8_t *node_kind;
    int32_t npieces; int64_t *piece_root; double *piece_area; uint8_t *piece_kind, *piece_kept; int32_t *root_piece /* by node id */;
    /* relate ledgers */
    AwiPair *pairs; size_t npairs; AwiLayer *layers; size_t nlayers; double layer_d_global;
    /* merges: sorted root-pair keys */
    uint64_t *attempted; size_t nattempted; uint64_t *negated; size_t nnegated;
    /* sites */
    int32_t nsites; int32_t *site_piece; int32_t lift_conflicts; int32_t *piece_lift_conflicts;
    /* orientation stats */
    int32_t orient_components, orient_edges, orient_bad, orient_flipped;
    /* relations and solve */
    AwiRel *rels; size_t nrels; int32_t *label; int sense; double sat_all, sat_radial, sat_tang; L1SyncStats lstats;
    int32_t *island; int32_t nislands, main_island; double *site_w, *site_ok;
    double *W; int32_t *wrap;          /* per chart: lifted winding, wrap = floor */
    /* counters for the receipt */
    int32_t radial_votes, tang_votes, negated_votes, dup_hits, nodir, k_hist[4], hole_votes, alt_switches, alt_rounds;
    size_t ndup_pairs; uint64_t *dup_keys; int32_t *dup_counts;
} Awi;

/* ---- readers --------------------------------------------------------------------------------------------------------- */

static int awi_read_poses(Awi *w, const char *inv)
{
    char path[2048]; snprintf(path, sizeof path, "%s/stage3_poses.csv", inv);
    FILE *fp = fopen(path, "rb"); if (!fp) { awi_log("cannot open %s", path); return -1; }
    static char line[AWI_LINE]; char *f[64];
    if (!fgets(line, sizeof line, fp)) { fclose(fp); return -1; }
    int nf = awi_split(line, f, 64);
    int cs = awi_col(f, nf, "stage"), cc = awi_col(f, nf, "chart"), cz = awi_col(f, nf, "cz"), cy = awi_col(f, nf, "cy"), cx = awi_col(f, nf, "cx"),
        ca = awi_col(f, nf, "area"), ccube = awi_col(f, nf, "cube");
    if (cc < 0 || cz < 0 || cy < 0 || cx < 0 || ca < 0) { awi_log("%s: missing columns", path); fclose(fp); return -1; }
    AwiVec rows = {0};
    typedef struct { int32_t chart, cube; double z, y, x, area; } Row;
    int32_t maxc = -1;
    while (fgets(line, sizeof line, fp)) {
        nf = awi_split(line, f, 64);
        if (cs >= 0 && cs < nf && strcmp(f[cs], "pose")) continue;
        if (cc >= nf) continue;
        Row *r = awi_push(&rows, sizeof *r);
        r->chart = (int32_t)strtol(f[cc], NULL, 10); r->z = strtod(f[cz], NULL); r->y = strtod(f[cy], NULL); r->x = strtod(f[cx], NULL);
        r->area = strtod(f[ca], NULL); r->cube = ccube >= 0 && ccube < nf ? (int32_t)strtol(f[ccube], NULL, 10) : -1;
        if (r->chart > maxc) maxc = r->chart;
    }
    fclose(fp);
    w->nc = maxc + 1;
    const int32_t nc = w->nc;
    w->z = ARENA_CALLOC(w->arena, nc + 1, sizeof *w->z); w->y = ARENA_CALLOC(w->arena, nc + 1, sizeof *w->y); w->x = ARENA_CALLOC(w->arena, nc + 1, sizeof *w->x);
    w->area = ARENA_CALLOC(w->arena, nc + 1, sizeof *w->area); w->cube = ARENA_CALLOC(w->arena, nc + 1, sizeof *w->cube);
    w->valid = ARENA_CALLOC(w->arena, nc + 1, 1);
    for (int32_t c = 0; c < nc; c++) { w->z[c] = w->y[c] = w->x[c] = NAN; w->cube[c] = -1; }
    const Row *rr = rows.p;
    for (size_t i = 0; i < rows.n; i++) { const Row *r = rr + i; w->z[r->chart] = r->z; w->y[r->chart] = r->y; w->x[r->chart] = r->x; w->area[r->chart] = r->area; w->cube[r->chart] = r->cube; }
    awi_log("poses: %zu charts (max id %d)", rows.n, maxc);
    free(rows.p);
    return 0;
}

static int awi_read_nodes(Awi *w, const char *run)
{
    char path[2048]; snprintf(path, sizeof path, "%s/hierarchy_nodes.csv", run);
    FILE *fp = fopen(path, "rb"); if (!fp) { awi_log("cannot open %s", path); return -1; }
    static char line[AWI_LINE]; char *f[64];
    if (!fgets(line, sizeof line, fp)) { fclose(fp); return -1; }
    int nf = awi_split(line, f, 64);
    int cn = awi_col(f, nf, "node"), ck = awi_col(f, nf, "kind"), cp = awi_col(f, nf, "parent"), ch = awi_col(f, nf, "head"),
        cc = awi_col(f, nf, "charts"), ca = awi_col(f, nf, "source_area");
    if (cn < 0 || ck < 0 || cp < 0 || ch < 0 || cc < 0 || ca < 0) { awi_log("%s: missing columns", path); fclose(fp); return -1; }
    typedef struct { int64_t node, parent, head; double area; int32_t charts; uint8_t kind; } Row;
    AwiVec rows = {0}; int64_t maxn = -1;
    while (fgets(line, sizeof line, fp)) {
        nf = awi_split(line, f, 64); if (ca >= nf) continue;
        Row *r = awi_push(&rows, sizeof *r);
        r->node = strtoll(f[cn], NULL, 10);
        unsigned long long p = strtoull(f[cp], NULL, 10); r->parent = p == 18446744073709551615ULL ? -1 : (int64_t)p;
        r->head = strtoll(f[ch], NULL, 10); r->charts = (int32_t)strtol(f[cc], NULL, 10); r->area = strtod(f[ca], NULL);
        r->kind = !strcmp(f[ck], "leaf") ? 0 : !strcmp(f[ck], "parent") ? 1 : !strcmp(f[ck], "remnant") ? 2 : !strcmp(f[ck], "ejected") ? 3 : 4;
        if (r->node > maxn) maxn = r->node;
    }
    fclose(fp);
    w->nnodes = maxn + 1;
    w->node_parent = ARENA_CALLOC(w->arena, (size_t)w->nnodes + 1, sizeof *w->node_parent);
    w->node_area = ARENA_CALLOC(w->arena, (size_t)w->nnodes + 1, sizeof *w->node_area);
    w->node_kind = ARENA_CALLOC(w->arena, (size_t)w->nnodes + 1, 1);
    for (int64_t n = 0; n < w->nnodes; n++) { w->node_parent[n] = -2; w->node_kind[n] = 4; }
    int64_t *chart_node = ARENA_CALLOC(w->arena, (size_t)w->nc + 1, sizeof *chart_node);
    for (int32_t c = 0; c < w->nc; c++) chart_node[c] = -1;
    const Row *rr = rows.p;
    for (size_t i = 0; i < rows.n; i++) {
        const Row *r = rr + i;
        w->node_parent[r->node] = r->parent; w->node_area[r->node] = r->area; w->node_kind[r->node] = r->kind;
        if ((r->kind == 0 || r->kind == 3) && r->charts == 1 && r->head >= 0 && r->head < w->nc) chart_node[r->head] = r->node;   /* node order ascending: the last writer wins */
    }
    /* roots -> pieces (ascending node id) */
    w->root_piece = ARENA_CALLOC(w->arena, (size_t)w->nnodes + 1, sizeof *w->root_piece);
    for (int64_t n = 0; n < w->nnodes; n++) w->root_piece[n] = -1;
    int32_t np = 0;
    for (int64_t n = 0; n < w->nnodes; n++) if (w->node_parent[n] == -1) np++;
    w->npieces = np;
    w->piece_root = ARENA_CALLOC(w->arena, (size_t)np + 1, sizeof *w->piece_root); w->piece_area = ARENA_CALLOC(w->arena, (size_t)np + 1, sizeof *w->piece_area);
    w->piece_kind = ARENA_CALLOC(w->arena, (size_t)np + 1, 1); w->piece_kept = ARENA_CALLOC(w->arena, (size_t)np + 1, 1);
    np = 0;
    for (int64_t n = 0; n < w->nnodes; n++) if (w->node_parent[n] == -1) {
        w->root_piece[n] = np; w->piece_root[np] = n; w->piece_area[np] = w->node_area[n]; w->piece_kind[np] = w->node_kind[n];
        w->piece_kept[np] = w->node_area[n] >= ASM_WRAP_KEPT_AREA && w->node_kind[n] <= 2;
        np++;
    }
    /* chart -> piece through the root walk (memoised: two walks, no stack) */
    int64_t *memo = ARENA_CALLOC(w->arena, (size_t)w->nnodes + 1, sizeof *memo);
    for (int64_t n = 0; n < w->nnodes; n++) memo[n] = -1;
    w->piece = ARENA_CALLOC(w->arena, (size_t)w->nc + 1, sizeof *w->piece);
    int32_t charted = 0;
    for (int32_t c = 0; c < w->nc; c++) {
        w->piece[c] = -1;
        int64_t n = chart_node[c]; if (n < 0) continue;
        int64_t cur = n;
        while (memo[cur] < 0 && w->node_parent[cur] >= 0) cur = w->node_parent[cur];
        const int64_t root = memo[cur] >= 0 ? memo[cur] : cur;
        for (cur = n; memo[cur] < 0; cur = w->node_parent[cur]) { memo[cur] = root; if (w->node_parent[cur] < 0) break; }
        if (w->root_piece[root] >= 0) { w->piece[c] = w->root_piece[root]; charted++; }
    }
    int32_t kept = 0; for (int32_t p = 0; p < w->npieces; p++) kept += w->piece_kept[p];
    awi_log("nodes: %zu rows, %d charts in %d pieces (%d kept >= %.0f)", rows.n, charted, w->npieces, kept, ASM_WRAP_KEPT_AREA);
    free(rows.p);
    return 0;
}

static int awi_read_pairs(Awi *w, const char *inv)
{
    char path[2048]; snprintf(path, sizeof path, "%s/stage2_pairs.csv", inv);
    FILE *fp = fopen(path, "rb"); if (!fp) { awi_log("cannot open %s", path); return -1; }
    static char line[AWI_LINE]; char *f[64];
    if (!fgets(line, sizeof line, fp)) { fclose(fp); return -1; }
    int nf = awi_split(line, f, 64);
    int ca = awi_col(f, nf, "chart_a"), cb = awi_col(f, nf, "chart_b"), ck = awi_col(f, nf, "kept"), co = awi_col(f, nf, "outcome"),
        cl = awi_col(f, nf, "seam_len"), cr = awi_col(f, nf, "rms"), cp = awi_col(f, nf, "parity");
    if (ca < 0 || cb < 0 || ck < 0 || co < 0 || cl < 0) { awi_log("%s: missing columns", path); fclose(fp); return -1; }
    AwiVec v = {0};
    while (fgets(line, sizeof line, fp)) {
        nf = awi_split(line, f, 64); if (cl >= nf) continue;
        AwiPair *p = awi_push(&v, sizeof *p);
        p->a = (int32_t)strtol(f[ca], NULL, 10); p->b = (int32_t)strtol(f[cb], NULL, 10); p->kept = (int8_t)strtol(f[ck], NULL, 10);
        p->outcome = (int8_t)strtol(f[co], NULL, 10); p->seam_len = (float)strtod(f[cl], NULL);
        p->rms = cr >= 0 && cr < nf ? (float)strtod(f[cr], NULL) : 0; p->parity = cp >= 0 && cp < nf ? (int8_t)strtol(f[cp], NULL, 10) : 0;
    }
    fclose(fp);
    w->pairs = ARENA_ALLOC(w->arena, (v.n + 1) * sizeof *w->pairs); memcpy(w->pairs, v.p, v.n * sizeof *w->pairs); w->npairs = v.n; free(v.p);
    awi_log("relate pairs: %zu", w->npairs);
    return 0;
}

static int awi_read_layers(Awi *w, const char *inv)
{
    char path[2048]; snprintf(path, sizeof path, "%s/stage2_layer_hits.csv", inv);
    FILE *fp = fopen(path, "rb"); if (!fp) { awi_log("cannot open %s", path); return -1; }
    static char line[AWI_LINE]; char *f[64];
    if (!fgets(line, sizeof line, fp)) { fclose(fp); return -1; }
    int nf = awi_split(line, f, 64);
    int cl = awi_col(f, nf, "layer_pair"), ca = awi_col(f, nf, "chart_a"), cb = awi_col(f, nf, "chart_b"), cd = awi_col(f, nf, "d_median"),
        cn = awi_col(f, nf, "count"), cs = awi_col(f, nf, "side"), co = awi_col(f, nf, "pair_order"), cg = awi_col(f, nf, "pair_nsign");
    if (cg < 0) cg = awi_col(f, nf, "nsign");
    if (cl < 0 || ca < 0 || cb < 0 || cd < 0 || cn < 0 || cs < 0) { awi_log("%s: missing columns", path); fclose(fp); return -1; }
    AwiVec v = {0}; long long last = -1; size_t rows = 0;
    while (fgets(line, sizeof line, fp)) {
        rows++;
        nf = awi_split(line, f, 64); if (cs >= nf) continue;
        long long lp = strtoll(f[cl], NULL, 10);
        if (lp == last) continue;          /* one record per layer pair: the hits of a pair are contiguous */
        last = lp;
        AwiLayer *l = awi_push(&v, sizeof *l);
        l->a = (int32_t)strtol(f[ca], NULL, 10); l->b = (int32_t)strtol(f[cb], NULL, 10); l->d = (float)strtod(f[cd], NULL);
        l->count = (int32_t)strtol(f[cn], NULL, 10); l->side = (int8_t)strtol(f[cs], NULL, 10);
        l->order = co >= 0 && co < nf && f[co][0] ? (int8_t)strtol(f[co], NULL, 10) : 0;
        l->nsign = cg >= 0 && cg < nf && f[cg][0] ? (int8_t)strtol(f[cg], NULL, 10) : 0;
    }
    fclose(fp);
    w->layers = ARENA_ALLOC(w->arena, (v.n + 1) * sizeof *w->layers); memcpy(w->layers, v.p, v.n * sizeof *w->layers); w->nlayers = v.n; free(v.p);
    awi_log("layer pairs: %zu (from %zu hit rows)", w->nlayers, rows);
    return 0;
}

static int awi_read_relate_json(Awi *w, const char *inv)
{
    char path[2048]; snprintf(path, sizeof path, "%s/stage2_relate.json", inv);
    FILE *fp = fopen(path, "rb"); w->layer_d_global = 0;
    if (!fp) { awi_log("no %s: spacing falls back to %.1f", path, (double)ASM_WRAP_SPACING_FALLBACK); return 0; }
    static char buf[65536]; size_t n = fread(buf, 1, sizeof buf - 1, fp); buf[n] = 0; fclose(fp);
    const char *k = strstr(buf, "\"layer_d_global\"");
    if (k) { k = strchr(k, ':'); if (k) w->layer_d_global = strtod(k + 1, NULL); }
    return 0;
}

static int awi_cmp_u64(const void *a, const void *b) { uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b; return x < y ? -1 : x > y; }
static int awi_has_key(const uint64_t *keys, size_t n, uint64_t k) { return n && bsearch(&k, keys, n, sizeof k, awi_cmp_u64) != NULL; }
static uint64_t awi_key(int64_t a, int64_t b) { if (a > b) { int64_t t = a; a = b; b = t; } return ((uint64_t)a << 32) | (uint64_t)b; }

static int64_t awi_node_root(const Awi *w, int64_t n)
{
    while (n >= 0 && n < w->nnodes && w->node_parent[n] >= 0) n = w->node_parent[n];
    return n;
}

static int awi_read_merges(Awi *w, const char *run)
{
    char path[2048]; snprintf(path, sizeof path, "%s/hierarchy_merges.csv", run);
    FILE *fp = fopen(path, "rb"); if (!fp) { awi_log("cannot open %s", path); return -1; }
    static char line[AWI_LINE]; char *f[80];
    if (!fgets(line, sizeof line, fp)) { fclose(fp); return -1; }
    int nf = awi_split(line, f, 80);
    int cl = awi_col(f, nf, "left"), cr = awi_col(f, nf, "right"), cs = awi_col(f, nf, "reason");
    if (cl < 0 || cr < 0 || cs < 0) { awi_log("%s: missing columns", path); fclose(fp); return -1; }
    typedef struct { uint64_t key; size_t seq; uint8_t neg; } Row;
    AwiVec v = {0}; size_t seq = 0;
    while (fgets(line, sizeof line, fp)) {
        nf = awi_split(line, f, 80); if (cs >= nf) continue;
        int64_t a = awi_node_root(w, strtoll(f[cl], NULL, 10)), b = awi_node_root(w, strtoll(f[cr], NULL, 10));
        if (a == b || a < 0 || b < 0) continue;
        Row *r = awi_push(&v, sizeof *r); r->key = awi_key(a, b); r->seq = seq++;
        r->neg = !strcmp(f[cs], "refused_layer_loss") || !strcmp(f[cs], "refused_stacked_layers") || !strcmp(f[cs], "refused_winding_cycle");
    }
    fclose(fp);
    /* last attempt per root pair: sort by key then seq (shell sort; the struct carries its own tie-break) */
    Row *rows = v.p;
    for (size_t gap = v.n / 2; gap > 0; gap /= 2)
        for (size_t i = gap; i < v.n; i++) {
            Row t = rows[i]; size_t j = i;
            while (j >= gap && (rows[j - gap].key > t.key || (rows[j - gap].key == t.key && rows[j - gap].seq > t.seq))) { rows[j] = rows[j - gap]; j -= gap; }
            rows[j] = t;
        }
    w->attempted = ARENA_ALLOC(w->arena, (v.n + 1) * sizeof *w->attempted); w->negated = ARENA_ALLOC(w->arena, (v.n + 1) * sizeof *w->negated);
    w->nattempted = w->nnegated = 0;
    for (size_t i = 0; i < v.n; i++) {
        if (i + 1 < v.n && rows[i + 1].key == rows[i].key) continue;      /* keep the last of a run */
        w->attempted[w->nattempted++] = rows[i].key;
        if (rows[i].neg) w->negated[w->nnegated++] = rows[i].key;
    }
    awi_log("merges: %zu attempts between %zu root pairs, %zu refused by the certificate at the last attempt", v.n, w->nattempted, w->nnegated);
    free(v.p);
    return 0;
}

/* ---- geometry, orientation, lift ------------------------------------------------------------------------------------- */

static void awi_geometry(Awi *w, const AsmAxis *axis)
{
    const int32_t nc = w->nc;
    w->r = ARENA_CALLOC(w->arena, nc + 1, sizeof *w->r); w->theta = ARENA_CALLOC(w->arena, nc + 1, sizeof *w->theta);
    int32_t valid = 0;
    for (int32_t c = 0; c < nc; c++) {
        w->r[c] = NAN; w->theta[c] = NAN; w->valid[c] = 0;
        if (!(w->z[c] == w->z[c])) continue;
        double p[3] = {w->z[c], w->y[c], w->x[c]}, fr[3];
        AsmAxis_frame(axis, p, fr);
        w->r[c] = hypot(fr[1], fr[2]); w->theta[c] = atan2(fr[2], fr[1]);
        w->valid[c] = w->r[c] >= ASM_WRAP_CORE_RADIUS && w->r[c] == w->r[c];
        valid += w->valid[c];
    }
    awi_log("geometry: %d charts with an azimuth (radius >= %.0f)", valid, ASM_WRAP_CORE_RADIUS);
}

typedef struct AwiEdge { int32_t a, b; float w; int8_t flip; int32_t idx; } AwiEdge;
static int awi_cmp_edge(const void *x, const void *y)
{
    const AwiEdge *p = x, *q = y;
    if (p->w != q->w) return p->w > q->w ? -1 : 1;
    return p->idx < q->idx ? -1 : p->idx > q->idx;
}

/* CSR adjacency from an edge list (both directions) */
typedef struct AwiCsr { int32_t *first, *list; int32_t *edge; } AwiCsr;
static AwiCsr awi_csr(Arena_T arena, int32_t n, const AwiEdge *e, size_t ne)
{
    AwiCsr c; c.first = ARENA_CALLOC(arena, (size_t)n + 2, sizeof *c.first); c.list = ARENA_ALLOC(arena, (2 * ne + 1) * sizeof *c.list); c.edge = ARENA_ALLOC(arena, (2 * ne + 1) * sizeof *c.edge);
    for (size_t i = 0; i < ne; i++) { c.first[e[i].a + 1]++; c.first[e[i].b + 1]++; }
    for (int32_t v = 0; v < n; v++) c.first[v + 1] += c.first[v];
    int32_t *cur = ARENA_ALLOC(arena, ((size_t)n + 1) * sizeof *cur); memcpy(cur, c.first, ((size_t)n + 1) * sizeof *cur);
    for (size_t i = 0; i < ne; i++) { c.list[cur[e[i].a]] = e[i].b; c.edge[cur[e[i].a]++] = (int32_t)i; c.list[cur[e[i].b]] = e[i].a; c.edge[cur[e[i].b]++] = (int32_t)i; }
    return c;
}

static void awi_orient(Awi *w)
{
    const int32_t nc = w->nc;
    AwiVec ev = {0};
    for (size_t i = 0; i < w->npairs; i++) {
        const AwiPair *p = w->pairs + i;
        if (p->a < 0 || p->a >= nc || p->b < 0 || p->b >= nc || !w->valid[p->a] || !w->valid[p->b]) continue;
        AwiEdge *e = awi_push(&ev, sizeof *e); e->a = p->a; e->b = p->b; e->w = (float)(2.0 * log1p(fmax(p->seam_len, 1.0))); e->flip = p->parity ? 1 : 0; e->idx = (int32_t)ev.n;
    }
    for (size_t i = 0; i < w->nlayers; i++) {
        const AwiLayer *l = w->layers + i;
        if (l->a < 0 || l->a >= nc || l->b < 0 || l->b >= nc || !w->valid[l->a] || !w->valid[l->b] || l->nsign == 0) continue;
        AwiEdge *e = awi_push(&ev, sizeof *e); e->a = l->a; e->b = l->b; e->w = (float)log1p((double)l->count); e->flip = l->nsign < 0 ? 1 : 0; e->idx = (int32_t)ev.n;
    }
    AwiEdge *edges = ev.p; size_t ne = ev.n;
    qsort(edges, ne, sizeof *edges, awi_cmp_edge);
    UnionFind uf = UF_new(w->arena, nc > 0 ? nc : 1);
    AwiVec tv = {0};
    for (size_t i = 0; i < ne; i++) {
        if (uf_find(&uf, edges[i].a) != uf_find(&uf, edges[i].b)) { uf_union(&uf, edges[i].a, edges[i].b); AwiEdge *t = awi_push(&tv, sizeof *t); *t = edges[i]; }
    }
    AwiCsr tree = awi_csr(w->arena, nc, tv.p, tv.n);
    w->orient = ARENA_CALLOC(w->arena, nc + 1, 1); w->ocomp = ARENA_CALLOC(w->arena, nc + 1, sizeof *w->ocomp);
    for (int32_t c = 0; c < nc; c++) w->ocomp[c] = -1;
    int32_t *queue = ARENA_ALLOC(w->arena, ((size_t)nc + 1) * sizeof *queue); int32_t ncomp = 0;
    const AwiEdge *te = tv.p;
    for (int32_t s = 0; s < nc; s++) {
        if (!w->valid[s] || w->ocomp[s] >= 0) continue;
        int32_t head = 0, tail = 0; queue[tail++] = s; w->ocomp[s] = ncomp; w->orient[s] = 1;
        while (head < tail) {
            int32_t a = queue[head++];
            for (int32_t k = tree.first[a]; k < tree.first[a + 1]; k++) {
                int32_t b = tree.list[k]; if (w->ocomp[b] >= 0) continue;
                w->ocomp[b] = ncomp; w->orient[b] = (int8_t)(te[tree.edge[k]].flip ? -w->orient[a] : w->orient[a]); queue[tail++] = b;
            }
        }
        ncomp++;
    }
    int32_t bad = 0;
    for (size_t i = 0; i < ne; i++) if (((w->orient[edges[i].a] != w->orient[edges[i].b]) ? 1 : 0) != edges[i].flip) bad++;
    /* global sign per component: along +side*n_a the radius should grow when n_a points outward */
    double *vote = ARENA_CALLOC(w->arena, (size_t)ncomp + 1, sizeof *vote);
    for (size_t i = 0; i < w->nlayers; i++) {
        const AwiLayer *l = w->layers + i;
        if (l->a < 0 || l->a >= nc || l->b < 0 || l->b >= nc || !w->valid[l->a] || !w->valid[l->b] || w->ocomp[l->a] < 0) continue;
        double dr = w->r[l->b] - w->r[l->a];
        if (fabs(dr) > 0.3 * l->d) vote[w->ocomp[l->a]] += (double)l->count * (dr > 0 ? 1 : -1) * l->side * w->orient[l->a];
    }
    int32_t flipped = 0;
    for (int32_t k = 0; k < ncomp; k++) if (vote[k] < 0) flipped++;
    for (int32_t c = 0; c < nc; c++) if (w->ocomp[c] >= 0 && vote[w->ocomp[c]] < 0) w->orient[c] = (int8_t)-w->orient[c];
    w->orient_components = ncomp; w->orient_edges = (int32_t)ne; w->orient_bad = bad; w->orient_flipped = flipped;
    awi_log("orientation: %d components, %zu parity edges, disagreeing %d (%.2f%%), components flipped by the radius vote %d",
            ncomp, ne, bad, ne ? 100.0 * bad / (double)ne : 0.0, flipped);
    free(ev.p); free(tv.p);
}

typedef struct AwiCell { int64_t key; int32_t chart; } AwiCell;
static int awi_cmp_cell(const void *x, const void *y)
{
    const AwiCell *p = x, *q = y;
    if (p->key != q->key) return p->key < q->key ? -1 : 1;
    return p->chart < q->chart ? -1 : p->chart > q->chart;
}
static int64_t awi_cell_key(double z, double y, double x, double cell) { return (((int64_t)floor(z / cell) & 0x1fffff) << 42) | (((int64_t)floor(y / cell) & 0x1fffff) << 21) | ((int64_t)floor(x / cell) & 0x1fffff); }

/* pairs of charts within `radius` (grid hash); emits (a, b) with a < b through the callback */
typedef void (*AwiPairFn)(Awi *w, int32_t a, int32_t b, double d, void *ctx);
static void awi_for_near(Awi *w, const uint8_t *take, double radius, AwiPairFn fn, void *ctx)
{
    const int32_t nc = w->nc; AwiVec cv = {0};
    for (int32_t c = 0; c < nc; c++) if (take[c]) { AwiCell *e = awi_push(&cv, sizeof *e); e->key = awi_cell_key(w->z[c], w->y[c], w->x[c], radius); e->chart = c; }
    AwiCell *cells = cv.p; size_t n = cv.n;
    qsort(cells, n, sizeof *cells, awi_cmp_cell);
    const double r2 = radius * radius;
    for (size_t i = 0; i < n; i++) {
        const int32_t a = cells[i].chart;
        const int64_t gz = (int64_t)floor(w->z[a] / radius), gy = (int64_t)floor(w->y[a] / radius), gx = (int64_t)floor(w->x[a] / radius);
        for (int dz = -1; dz <= 1; dz++) for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) {
            const int64_t key = (((gz + dz) & 0x1fffff) << 42) | (((gy + dy) & 0x1fffff) << 21) | ((gx + dx) & 0x1fffff);
            AwiCell probe = {key, -1};
            /* lower bound */
            size_t lo = 0, hi = n;
            while (lo < hi) { size_t mid = (lo + hi) / 2; if (awi_cmp_cell(cells + mid, &probe) < 0) lo = mid + 1; else hi = mid; }
            for (size_t j = lo; j < n && cells[j].key == key; j++) {
                const int32_t b = cells[j].chart; if (b <= a) continue;
                const double dd = (w->z[a] - w->z[b]) * (w->z[a] - w->z[b]) + (w->y[a] - w->y[b]) * (w->y[a] - w->y[b]) + (w->x[a] - w->x[b]) * (w->x[a] - w->x[b]);
                if (dd <= r2) fn(w, a, b, sqrt(dd), ctx);
            }
        }
    }
    free(cv.p);
}

static void awi_prox_edge(Awi *w, int32_t a, int32_t b, double d, void *ctx)
{
    (void)d;
    if (w->piece[a] != w->piece[b]) return;
    AwiVec *v = ctx; AwiEdge *e = awi_push(v, sizeof *e); e->a = a; e->b = b; e->w = 1; e->flip = 1 /* pri 1 = proximity */; e->idx = (int32_t)v->n;
}

/* chart sites: every chart its own gauge, the azimuth wrapped (the seams carry the branch cut); a piece's own seams
 * become finite relations, so a piece that changes wrap along its seams can be broken by the stacking evidence and
 * the broken seams name the place.  The audit mode of the stage. */
static void awi_chart_sites(Awi *w)
{
    const int32_t nc = w->nc;
    w->phi = ARENA_CALLOC(w->arena, nc + 1, sizeof *w->phi); w->lift_comp = ARENA_CALLOC(w->arena, nc + 1, sizeof *w->lift_comp);
    w->site = ARENA_CALLOC(w->arena, nc + 1, sizeof *w->site);
    int32_t ns = 0;
    for (int32_t c = 0; c < nc; c++) {
        w->phi[c] = NAN; w->lift_comp[c] = -1; w->site[c] = -1;
        if (w->valid[c] && w->piece[c] >= 0) { w->site[c] = ns; w->lift_comp[c] = ns; w->phi[c] = w->theta[c] / AWI_TAU; ns++; }
    }
    w->nsites = ns; w->site_piece = ARENA_CALLOC(w->arena, (size_t)ns + 1, sizeof *w->site_piece);
    for (int32_t c = 0; c < nc; c++) if (w->site[c] >= 0) w->site_piece[w->site[c]] = w->piece[c];
    w->piece_lift_conflicts = ARENA_CALLOC(w->arena, (size_t)w->npieces + 1, sizeof *w->piece_lift_conflicts); w->lift_conflicts = 0;
    awi_log("chart sites: %d (one gauge per chart; the pieces' own seams are relations at x%.0f weight)", ns, (double)ASM_WRAP_WITHIN_BOOST);
}

static void awi_lift(Awi *w)
{
    const int32_t nc = w->nc;
    AwiVec ev = {0};
    for (size_t i = 0; i < w->npairs; i++) {
        const AwiPair *p = w->pairs + i;
        if (p->a < 0 || p->a >= nc || p->b < 0 || p->b >= nc || !w->valid[p->a] || !w->valid[p->b] || w->piece[p->a] < 0 || w->piece[p->a] != w->piece[p->b]) continue;
        AwiEdge *e = awi_push(&ev, sizeof *e); e->a = p->a; e->b = p->b; e->w = 1; e->flip = 0 /* pri 0 = seam */; e->idx = (int32_t)ev.n;
    }
    size_t nseam = ev.n;
    uint8_t *take = ARENA_CALLOC(w->arena, nc + 1, 1);
    for (int32_t c = 0; c < nc; c++) take[c] = w->valid[c] && w->piece[c] >= 0;
    awi_for_near(w, take, ASM_WRAP_PROXIMITY_VOX, awi_prox_edge, &ev);
    AwiEdge *edges = ev.p; size_t ne = ev.n;
    AwiCsr adj = awi_csr(w->arena, nc, edges, ne);
    w->phi = ARENA_CALLOC(w->arena, nc + 1, sizeof *w->phi); w->lift_comp = ARENA_CALLOC(w->arena, nc + 1, sizeof *w->lift_comp);
    for (int32_t c = 0; c < nc; c++) { w->phi[c] = NAN; w->lift_comp[c] = -1; }
    int32_t *queue = ARENA_ALLOC(w->arena, ((size_t)nc + 1) * sizeof *queue); int32_t ncomp = 0;
    for (int32_t s = 0; s < nc; s++) {
        if (!take[s] || w->lift_comp[s] >= 0) continue;
        int32_t tail = 0; queue[tail++] = s; w->lift_comp[s] = ncomp; w->phi[s] = w->theta[s] / AWI_TAU;
        for (int pass = 0; pass < 2; pass++) {
            int32_t head = 0;                            /* pass 1 (proximity) restarts from everything pass 0 (seams) reached */
            while (head < tail) {
                int32_t a = queue[head++];
                for (int32_t k = adj.first[a]; k < adj.first[a + 1]; k++) {
                    if (edges[adj.edge[k]].flip > pass) continue;
                    int32_t b = adj.list[k]; if (w->lift_comp[b] >= 0) continue;
                    w->lift_comp[b] = ncomp; w->phi[b] = w->phi[a] + awi_wraph((w->theta[b] - w->theta[a]) / AWI_TAU); queue[tail++] = b;
                }
            }
        }
        ncomp++;
    }
    /* audit every within-piece edge; conflicts per piece */
    w->piece_lift_conflicts = ARENA_CALLOC(w->arena, (size_t)w->npieces + 1, sizeof *w->piece_lift_conflicts); int32_t conflicts = 0;
    for (size_t i = 0; i < ne; i++) {
        const AwiEdge *e = edges + i;
        if (w->lift_comp[e->a] < 0 || w->lift_comp[e->a] != w->lift_comp[e->b]) continue;
        double d = w->phi[e->b] - w->phi[e->a] - awi_wraph((w->theta[e->b] - w->theta[e->a]) / AWI_TAU);
        if (fabs(d) > 0.5) { conflicts++; w->piece_lift_conflicts[w->piece[e->a]]++; }
    }
    w->lift_conflicts = conflicts;
    /* sites = lift components (each lies inside one piece) */
    w->site = ARENA_CALLOC(w->arena, nc + 1, sizeof *w->site); w->nsites = ncomp;
    w->site_piece = ARENA_CALLOC(w->arena, (size_t)ncomp + 1, sizeof *w->site_piece);
    for (int32_t c = 0; c < nc; c++) { w->site[c] = w->lift_comp[c]; if (w->lift_comp[c] >= 0) w->site_piece[w->lift_comp[c]] = w->piece[c]; }
    int32_t split = 0; { int32_t *cnt = ARENA_CALLOC(w->arena, (size_t)w->npieces + 1, sizeof *cnt); for (int32_t s = 0; s < ncomp; s++) cnt[w->site_piece[s]]++; for (int32_t p = 0; p < w->npieces; p++) split += cnt[p] > 1; }
    int32_t confl_pieces = 0; for (int32_t p = 0; p < w->npieces; p++) confl_pieces += w->piece_lift_conflicts[p] > 0;
    awi_log("lift: %zu seam + %zu proximity edges; %d sites (pieces in several lift components %d); %d cycle conflicts in %d pieces",
            nseam, ne - nseam, ncomp, split, conflicts, confl_pieces);
    free(ev.p);
}

/* Per-chart local layer spacing: the median distance of the chart's first-crossing (order 1) layer pairs beyond the
 * duplicate band, from both ends of each pair; a chart with fewer than two such pairs takes the global median.
 * Measured 2026-10-13 on PHerc1218 6^3: relate's global median is 10.0 vox while the charts' own medians run 10-20
 * (p50 14.5), so a hedge measured against the global called 57% of ordinary first crossings "maybe two wraps" and
 * 16.5% of them "two wraps" outright, manufacturing contradictions; against the local spacing those are 5.9% and
 * 0.03%. */
static void awi_local_spacing(Awi *w, double global)
{
    const int32_t nc = w->nc;
    w->local_d = ARENA_ALLOC(w->arena, ((size_t)nc + 1) * sizeof *w->local_d);
    int32_t *cnt = ARENA_CALLOC(w->arena, (size_t)nc + 1, sizeof *cnt);
    for (size_t i = 0; i < w->nlayers; i++) {
        const AwiLayer *l = w->layers + i;
        if (l->a < 0 || l->a >= nc || l->b < 0 || l->b >= nc || l->order != 1 || l->d < ASM_WRAP_DUP_SPACING * global) continue;
        cnt[l->a]++; cnt[l->b]++;
    }
    int32_t *first = ARENA_CALLOC(w->arena, (size_t)nc + 2, sizeof *first);
    for (int32_t c = 0; c < nc; c++) first[c + 1] = first[c] + cnt[c];
    float *vals = ARENA_ALLOC(w->arena, ((size_t)first[nc] + 1) * sizeof *vals);
    int32_t *fill = ARENA_CALLOC(w->arena, (size_t)nc + 1, sizeof *fill);
    for (size_t i = 0; i < w->nlayers; i++) {
        const AwiLayer *l = w->layers + i;
        if (l->a < 0 || l->a >= nc || l->b < 0 || l->b >= nc || l->order != 1 || l->d < ASM_WRAP_DUP_SPACING * global) continue;
        vals[first[l->a] + fill[l->a]++] = l->d; vals[first[l->b] + fill[l->b]++] = l->d;
    }
    int32_t local = 0; double sum = 0;
    for (int32_t c = 0; c < nc; c++) {
        const int32_t n = cnt[c];
        if (n < 2) { w->local_d[c] = global; continue; }
        float *v = vals + first[c];
        for (int32_t i = 1; i < n; i++) { const float t = v[i]; int32_t j = i; while (j > 0 && v[j - 1] > t) { v[j] = v[j - 1]; j--; } v[j] = t; }
        w->local_d[c] = (n & 1) ? v[n / 2] : 0.5 * ((double)v[n / 2 - 1] + (double)v[n / 2]);
        local++; sum += w->local_d[c];
    }
    awi_log("local spacing: %d charts with their own first-crossing median (mean %.1f vox); the rest at the global %.1f", local, local ? sum / local : 0.0, global);
}

/* ---- votes and relations ---------------------------------------------------------------------------------------------- */

static int awi_cmp_vote(const void *x, const void *y)
{
    const AwiVote *p = x, *q = y;
    if (p->key != q->key) return p->key < q->key ? -1 : 1;
    if (p->kind != q->kind) return p->kind < q->kind ? -1 : 1;
    return 0;
}

static void awi_votes(Awi *w, double spacing, AwiVec *votes)
{
    const int32_t nc = w->nc;
    typedef struct { uint64_t key; int32_t count; } Dup;
    AwiVec dups = {0};
    memset(w->k_hist, 0, sizeof w->k_hist);
    /* chart-level duplicate pairs, and each chart's first crossings per probe side: a second crossing whose first
     * crossing is a duplicate of its target is one wrap away, not two (14.6% of PHerc1218's order-2 hits, 2026-10-13) */
    AwiVec dk = {0}, fk = {0};
    for (size_t i = 0; i < w->nlayers; i++) {
        const AwiLayer *l = w->layers + i;
        if (l->a < 0 || l->a >= nc || l->b < 0 || l->b >= nc) continue;
        const double local = fmax(w->local_d ? fmax(w->local_d[l->a], w->local_d[l->b]) : spacing, 0.5 * spacing);
        if (l->d < ASM_WRAP_DUP_SPACING * local) { uint64_t *key = awi_push(&dk, sizeof *key); *key = awi_key(l->a, l->b); }
        else if (l->order == 1) { uint64_t *key = awi_push(&fk, sizeof *key); *key = ((((uint64_t)l->a << 1) | (l->side > 0 ? 1u : 0u)) << 32) | (uint64_t)(uint32_t)l->b; }
    }
    qsort(dk.p, dk.n, sizeof(uint64_t), awi_cmp_u64); qsort(fk.p, fk.n, sizeof(uint64_t), awi_cmp_u64);
    const uint64_t *dkeys = dk.p, *fkeys = fk.p;
    for (size_t i = 0; i < w->nlayers; i++) {
        const AwiLayer *l = w->layers + i;
        if (l->a < 0 || l->a >= nc || l->b < 0 || l->b >= nc) continue;
        int32_t sa = w->site[l->a], sb = w->site[l->b];
        if (sa < 0 || sb < 0 || sa == sb) continue;
        /* the hedge for an unmeshed wrap is measured against the charts' OWN first-crossing distance (awi_local_spacing),
         * never against the global median */
        const double local = fmax(w->local_d ? fmax(w->local_d[l->a], w->local_d[l->b]) : spacing, 0.5 * spacing);
        const double ratio = l->d / local;
        int k; double p_up = 0;
        if (ratio < ASM_WRAP_DUP_SPACING) { k = 0; w->dup_hits += l->count; Dup *d = awi_push(&dups, sizeof *d); d->key = awi_key(sa, sb); d->count = l->count; }
        else {
            k = l->order >= 1 ? l->order : (ratio < 1.6 ? 1 : 2);
            if (k == 2 && fk.n) {
                const uint64_t prefix = (((uint64_t)l->a << 1) | (l->side > 0 ? 1u : 0u)) << 32;
                size_t lo = 0, hi = fk.n;
                while (lo < hi) { const size_t mid = (lo + hi) / 2; if (fkeys[mid] < prefix) lo = mid + 1; else hi = mid; }
                for (size_t q = lo; q < fk.n && (fkeys[q] >> 32) == (prefix >> 32); q++) {
                    const int32_t m = (int32_t)(fkeys[q] & 0xffffffffu);
                    if (m != l->b && awi_has_key(dkeys, dk.n, awi_key(m, l->b))) { k = 1; w->dup_mid++; break; }
                }
            }
            /* beyond k spacings the probe may have crossed an unmeshed wrap: a fractional vote for k + 1 */
            p_up = (ratio - k - ASM_WRAP_HOLE_RAMP_START) / ASM_WRAP_HOLE_RAMP_WIDTH;
            p_up = p_up < 0 ? 0 : p_up > 1 ? 1 : p_up;
        }
        int dir = 0;
        if (k > 0) {
            if (w->orient[l->a] == 0) { w->nodir++; continue; }
            dir = l->side * w->orient[l->a];
        }
        const double base_d = w->phi[l->b] - w->phi[l->a];
        const double base = floor(base_d + 0.5);
        if (fabs(base_d - base) > ASM_WRAP_PHASE_RESIDUAL) continue;
        const int sign = sa < sb ? 1 : -1;
        const float wt = (float)log1p((double)l->count);
        if (p_up < 1) {
            AwiVote *v = awi_push(votes, sizeof *v);
            v->key = awi_key(sa, sb); v->kind = 1; v->kpart = (int8_t)(sign * k * dir); v->bpart = (int32_t)(-sign * base); v->w = (float)(wt * (1 - p_up));
        }
        if (p_up > 0) {
            AwiVote *v = awi_push(votes, sizeof *v);
            v->key = awi_key(sa, sb); v->kind = 1; v->kpart = (int8_t)(sign * (k + 1) * dir); v->bpart = (int32_t)(-sign * base); v->w = (float)(wt * p_up);
            w->hole_votes++;
        }
        if (k < 4) w->k_hist[k]++;
        w->radial_votes++;
    }
    /* duplicate site pairs with their summed hit counts (delamination candidates); the key sort is enough since the
     * sum is order-independent */
    if (dups.n) {
        Dup *dk = dups.p;
        for (size_t gap = dups.n / 2; gap > 0; gap /= 2)
            for (size_t i = gap; i < dups.n; i++) { Dup t = dk[i]; size_t j = i; while (j >= gap && dk[j - gap].key > t.key) { dk[j] = dk[j - gap]; j -= gap; } dk[j] = t; }
        w->dup_keys = ARENA_ALLOC(w->arena, (dups.n + 1) * sizeof *w->dup_keys); w->dup_counts = ARENA_ALLOC(w->arena, (dups.n + 1) * sizeof *w->dup_counts); w->ndup_pairs = 0;
        for (size_t i = 0; i < dups.n; i++) {
            if (w->ndup_pairs && w->dup_keys[w->ndup_pairs - 1] == dk[i].key) { w->dup_counts[w->ndup_pairs - 1] += dk[i].count; continue; }
            w->dup_keys[w->ndup_pairs] = dk[i].key; w->dup_counts[w->ndup_pairs] = dk[i].count; w->ndup_pairs++;
        }
    }
    free(dups.p); free(dk.p); free(fk.p);
    static const double kept_w[4] = {0.5, 4.0, 2.0, 1.0};
    for (size_t i = 0; i < w->npairs; i++) {
        const AwiPair *p = w->pairs + i;
        if (p->a < 0 || p->a >= nc || p->b < 0 || p->b >= nc || p->outcome == 1) continue;     /* tangency gate = contact */
        int32_t sa = w->site[p->a], sb = w->site[p->b];
        if (sa < 0 || sb < 0 || sa == sb) continue;
        const double t = w->phi[p->a] - w->phi[p->b], base = floor(t + 0.5);
        if (fabs(t - base) > ASM_WRAP_PHASE_RESIDUAL) continue;
        const int32_t pa = w->site_piece[sa], pb = w->site_piece[sb];
        if (pa != pb && awi_has_key(w->negated, w->nnegated, awi_key(w->piece_root[pa], w->piece_root[pb]))) { w->negated_votes++; continue; }
        const int sign = sa < sb ? 1 : -1;
        AwiVote *v = awi_push(votes, sizeof *v);
        v->key = awi_key(sa, sb); v->kind = 0; v->kpart = 0; v->bpart = (int32_t)(sign * base);
        v->w = (float)(kept_w[p->kept >= 0 && p->kept < 4 ? p->kept : 0] * log1p(fmax(p->seam_len, 1.0)) * (pa == pb ? ASM_WRAP_WITHIN_BOOST : 1.0));
        w->tang_votes++;
    }
    qsort(votes->p, votes->n, sizeof(AwiVote), awi_cmp_vote);
    awi_log("votes: %d radial (k 0/1/2/3: %d/%d/%d/%d; %d also voting k+1 for an unmeshed wrap; %d second crossings over a duplicate counted as one wrap; "
            "%d without orientation; %d duplicate hits in %zu site pairs), %d tangential (%d negated by the certificate)",
            w->radial_votes, w->k_hist[0], w->k_hist[1], w->k_hist[2], w->k_hist[3], w->hole_votes, w->dup_mid, w->nodir, w->dup_hits, w->ndup_pairs, w->tang_votes, w->negated_votes);
}

/* one relation per (site pair, kind): the mode of the votes' targets under `sense` */
static void awi_relations(Awi *w, const AwiVote *votes, size_t nv, int sense)
{
    AwiVec rv = {0};
    size_t i = 0;
    while (i < nv) {
        size_t j = i; while (j < nv && votes[j].key == votes[i].key && votes[j].kind == votes[i].kind) j++;
        /* targets in this run: at most a few distinct values; tally them */
        int32_t tv[16]; double tw[16]; int nt = 0; double total = 0;
        for (size_t k = i; k < j; k++) {
            const int32_t target = sense * (int32_t)votes[k].kpart + votes[k].bpart; int f = -1;
            for (int q = 0; q < nt; q++) if (tv[q] == target) { f = q; break; }
            if (f < 0) { if (nt < 16) { tv[nt] = target; tw[nt] = 0; f = nt++; } else continue; }
            tw[f] += votes[k].w; total += votes[k].w;
        }
        int best = 0, second = -1;
        for (int q = 1; q < nt; q++) if (tw[q] > tw[best] || (tw[q] == tw[best] && tv[q] < tv[best])) best = q;
        for (int q = 0; q < nt; q++) if (q != best && (second < 0 || tw[q] > tw[second] || (tw[q] == tw[second] && tv[q] < tv[second]))) second = q;
        AwiRel *r = awi_push(&rv, sizeof *r);
        r->a = (int32_t)(votes[i].key >> 32); r->b = (int32_t)(votes[i].key & 0xffffffffu); r->kind = votes[i].kind; r->target = tv[best];
        r->agree = (float)(total > 0 ? tw[best] / total : 0); r->weight = (float)(total * r->agree); r->nobs = (int32_t)(j - i);
        r->alt = second >= 0 ? tv[second] : 0; r->alt_share = (float)(second >= 0 && total > 0 ? tw[second] / total : 0);
        r->eligible = r->agree >= ASM_WRAP_AGREE_MIN; r->res = 0;
        i = j;
    }
    w->rels = ARENA_ALLOC(w->arena, (rv.n + 1) * sizeof *w->rels); memcpy(w->rels, rv.p, rv.n * sizeof *w->rels); w->nrels = rv.n; free(rv.p);
}

static int awi_satisfied(const AwiRel *r, int32_t d)
{
    if (d == r->target) return 1;
    return r->alt_share >= ASM_WRAP_ALT_SHARE && d == r->alt && r->nobs > 1;
}

/* exact solve over the eligible relations; returns the weighted satisfaction and fills labels + residuals.
 * Relations with a credible alternative target are re-pointed at whichever target the current solution is nearer
 * to and the exact solve is repeated (ASM_WRAP_ALT_ROUNDS): a monotone alternation for the non-convex part. */
static double awi_solve(Awi *w, int32_t *label, L1SyncStats *st, double *sat_r, double *sat_t)
{
    size_t m = 0;
    for (size_t i = 0; i < w->nrels; i++) m += w->rels[i].eligible;
    int32_t *A = malloc((m + 1) * sizeof *A), *B = malloc((m + 1) * sizeof *B), *T = malloc((m + 1) * sizeof *T); double *W = malloc((m + 1) * sizeof *W);
    int32_t *cur = ARENA_ALLOC(w->arena, (w->nrels + 1) * sizeof *cur);     /* the target each relation currently points at */
    for (size_t i = 0; i < w->nrels; i++) cur[i] = w->rels[i].target;
    int rc = 0; int32_t switches = 0, rounds = 0;
    for (int round = 0; round <= ASM_WRAP_ALT_ROUNDS; round++) {
        size_t k = 0;
        for (size_t i = 0; i < w->nrels; i++) if (w->rels[i].eligible) { A[k] = w->rels[i].a; B[k] = w->rels[i].b; T[k] = cur[i]; W[k] = w->rels[i].weight; k++; }
        for (int32_t s = 0; s < w->nsites; s++) label[s] = 0;
        rc = L1Sync_solve(w->nsites, (int32_t)m, A, B, T, W, ASM_WRAP_WEIGHT_SCALE, label, NULL, st);
        if (rc) break;
        rounds = round;
        if (round == ASM_WRAP_ALT_ROUNDS) break;
        int32_t changed = 0;
        for (size_t i = 0; i < w->nrels; i++) {
            const AwiRel *r = w->rels + i;
            if (!r->eligible || r->alt_share < ASM_WRAP_ALT_SHARE || r->nobs < 2) continue;
            const int32_t d = label[r->b] - label[r->a];
            const int32_t other = cur[i] == r->target ? r->alt : r->target;
            if (abs(d - other) < abs(d - cur[i])) { cur[i] = other; changed++; }
        }
        switches += changed;
        if (!changed) break;
    }
    w->alt_switches = switches; w->alt_rounds = rounds;
    free(A); free(B); free(T); free(W);
    if (rc) { awi_log("l1sync failed rc %d", rc); return -1; }
    double tot = 0, ok = 0, totr = 0, okr = 0, tott = 0, okt = 0, ok_strict = 0;
    for (size_t i = 0; i < w->nrels; i++) {
        AwiRel *r = w->rels + i; if (!r->eligible) continue;
        const int32_t d = label[r->b] - label[r->a]; r->res = awi_satisfied(r, d) ? 0 : d - r->target;
        tot += r->weight; ok += r->res == 0 ? r->weight : 0; ok_strict += d == r->target ? r->weight : 0;
        if (r->kind) { totr += r->weight; okr += r->res == 0 ? r->weight : 0; } else { tott += r->weight; okt += r->res == 0 ? r->weight : 0; }
    }
    *sat_r = totr > 0 ? okr / totr : -1; *sat_t = tott > 0 ? okt / tott : -1;
    w->sat_strict = tot > 0 ? ok_strict / tot : 0;
    return tot > 0 ? ok / tot : 0;
}

/* ---- the case --------------------------------------------------------------------------------------------------------- */

static uint32_t awi_hash(uint32_t v) { v ^= v >> 16; v *= 0x7feb352dU; v ^= v >> 15; v *= 0x846ca68bU; v ^= v >> 16; return v; }

static void awi_preview(const Awi *w, const char *path)
{
    const int Wd = 1400, Ht = 700; uint8_t *img = malloc((size_t)Wd * Ht * 3); if (!img) return; memset(img, 255, (size_t)Wd * Ht * 3);
    double wlo = DBL_MAX, whi = -DBL_MAX, zlo = DBL_MAX, zhi = -DBL_MAX;
    for (int32_t c = 0; c < w->nc; c++) if (w->W[c] == w->W[c] && w->piece[c] >= 0 && w->piece_kept[w->piece[c]]) { wlo = fmin(wlo, w->W[c]); whi = fmax(whi, w->W[c]); zlo = fmin(zlo, w->z[c]); zhi = fmax(zhi, w->z[c]); }
    if (!(whi > wlo) || !(zhi > zlo)) { free(img); return; }
    for (int gw = (int)ceil(wlo); gw <= (int)floor(whi); gw++) { int px = (int)((gw - wlo) / (whi - wlo) * (Wd - 40)) + 20; for (int yy = 0; yy < Ht; yy++) { uint8_t *p = img + ((size_t)yy * Wd + px) * 3; p[0] = p[1] = p[2] = 220; } }
    for (int32_t c = 0; c < w->nc; c++) {
        if (!(w->W[c] == w->W[c]) || w->piece[c] < 0 || !w->piece_kept[w->piece[c]]) continue;
        const int px = (int)((w->W[c] - wlo) / (whi - wlo) * (Wd - 40)) + 20, py = Ht - 20 - (int)((w->z[c] - zlo) / (zhi - zlo) * (Ht - 40));
        const uint32_t h = awi_hash((uint32_t)w->piece[c] + 1); const uint8_t col[3] = {(uint8_t)(40 + (h & 127)), (uint8_t)(40 + ((h >> 8) & 127)), (uint8_t)(40 + ((h >> 16) & 127))};
        for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) {
            const int xx = px + dx, yy = py + dy; if (xx < 0 || yy < 0 || xx >= Wd || yy >= Ht) continue;
            uint8_t *p = img + ((size_t)yy * Wd + xx) * 3; p[0] = col[0]; p[1] = col[1]; p[2] = col[2];
        }
    }
    VesPng_write_rgb(path, img, Wd, Ht);
    free(img);
}

typedef struct AwiNbCtx { AwiVec *pairs; } AwiNbCtx;
typedef struct AwiNb { uint64_t key; int32_t dw; } AwiNb;
static void awi_nb_fn(Awi *w, int32_t a, int32_t b, double d, void *ctx)
{
    (void)d;
    if (w->piece[a] == w->piece[b] || !(w->W[a] == w->W[a]) || !(w->W[b] == w->W[b])) return;
    AwiVec *v = ((AwiNbCtx *)ctx)->pairs; AwiNb *n = awi_push(v, sizeof *n);
    const int32_t pa = w->piece[a], pb = w->piece[b];
    n->key = awi_key(pa, pb); n->dw = pa < pb ? w->wrap[b] - w->wrap[a] : w->wrap[a] - w->wrap[b];
}
static int awi_cmp_nb(const void *x, const void *y) { const AwiNb *p = x, *q = y; if (p->key != q->key) return p->key < q->key ? -1 : 1; return p->dw < q->dw ? -1 : p->dw > q->dw; }

int AsmWrapIndex_case(const char *run, const char *inv, const char *axis_path, const char *out)
{
    return AsmWrapIndex_case_mode(run, inv, axis_path, out, 0);
}

int AsmWrapIndex_case_mode(const char *run, const char *inv, const char *axis_path, const char *out, int chart_sites)
{
    awi_t0 = ves_clock_sec();
    Arena_T arena = Arena_new(); Awi W0 = {0}; Awi *w = &W0; w->arena = arena;
    ves_mkdir(out);
    AsmAxis *axis = AsmAxis_load(arena, axis_path);
    if (!axis) { awi_log("cannot load axis %s", axis_path); Arena_dispose(&arena); return -1; }
    if (awi_read_poses(w, inv) || awi_read_nodes(w, run) || awi_read_pairs(w, inv) || awi_read_layers(w, inv) || awi_read_relate_json(w, inv) || awi_read_merges(w, run)) { Arena_dispose(&arena); return -1; }
    awi_geometry(w, axis);
    awi_orient(w);
    const double spacing = w->layer_d_global > 0 ? w->layer_d_global : ASM_WRAP_SPACING_FALLBACK;
    awi_log("spacing: %.2f vox (relate layer_d_global %.2f)", spacing, w->layer_d_global);
    awi_local_spacing(w, spacing);
    /* the spiral sense is decided at piece level (cheap); both senses are tried and the better satisfied one kept
     * (ties: +1).  The audit mode then re-sites every chart and solves once with that sense: a chart-level solve of
     * a 21^3 box is minutes, so it is not repeated for the other sense. */
    awi_lift(w);
    AwiVec votes = {0};
    awi_votes(w, spacing, &votes);
    int32_t *lab[2] = {ARENA_ALLOC(arena, ((size_t)w->nsites + 1) * sizeof(int32_t)), ARENA_ALLOC(arena, ((size_t)w->nsites + 1) * sizeof(int32_t))};
    double sat[2], satr[2], satt[2]; L1SyncStats st[2]; AwiRel *rels[2]; size_t nrels[2];
    for (int si = 0; si < 2; si++) {
        const int sense = si == 0 ? 1 : -1;
        awi_relations(w, votes.p, votes.n, sense); rels[si] = w->rels; nrels[si] = w->nrels;
        sat[si] = awi_solve(w, lab[si], &st[si], &satr[si], &satt[si]);
        size_t elig = 0; for (size_t i = 0; i < w->nrels; i++) elig += w->rels[i].eligible;
        awi_log("sense %+d: %zu relations (%zu eligible), components %d, objective %.1f, satisfied (weighted) all %.3f (strict %.3f) radial %.3f tangential %.3f, "
                "%d alternative-target switches in %d rounds, %.3f s per solve",
                sense, w->nrels, elig, st[si].components, (double)st[si].objective / ASM_WRAP_WEIGHT_SCALE, sat[si], w->sat_strict, satr[si], satt[si], w->alt_switches, w->alt_rounds, st[si].seconds);
    }
    const int pick = sat[1] > sat[0] ? 1 : 0;
    w->sense = pick ? -1 : 1; w->rels = rels[pick]; w->nrels = nrels[pick]; w->label = lab[pick]; w->sat_all = sat[pick]; w->sat_radial = satr[pick]; w->sat_tang = satt[pick]; w->lstats = st[pick];
    free(votes.p); votes.p = NULL; votes.n = votes.cap = 0;
    if (chart_sites) {
        awi_chart_sites(w);
        w->radial_votes = w->tang_votes = w->negated_votes = w->dup_hits = w->nodir = w->hole_votes = w->dup_mid = 0; w->ndup_pairs = 0;
        awi_votes(w, spacing, &votes);
        int32_t *lab1 = ARENA_ALLOC(arena, ((size_t)w->nsites + 1) * sizeof(int32_t)); double s1, sr1, st1; L1SyncStats ls1;
        awi_relations(w, votes.p, votes.n, w->sense);
        s1 = awi_solve(w, lab1, &ls1, &sr1, &st1);
        size_t elig = 0; for (size_t i = 0; i < w->nrels; i++) elig += w->rels[i].eligible;
        awi_log("chart sites, sense %+d: %zu relations (%zu eligible), components %d, objective %.1f, satisfied (weighted) all %.3f radial %.3f tangential %.3f, "
                "%d alternative-target switches in %d rounds, %.3f s per solve",
                w->sense, w->nrels, elig, ls1.components, (double)ls1.objective / ASM_WRAP_WEIGHT_SCALE, s1, sr1, st1, w->alt_switches, w->alt_rounds, ls1.seconds);
        w->label = lab1; w->sat_all = s1; w->sat_radial = sr1; w->sat_tang = st1; w->lstats = ls1;
        free(votes.p);
    }
    /* islands of the eligible relation graph; the main island holds the most pieced chart area */
    UnionFind uf = UF_new(arena, w->nsites > 0 ? w->nsites : 1);
    for (size_t i = 0; i < w->nrels; i++) if (w->rels[i].eligible) uf_union(&uf, w->rels[i].a, w->rels[i].b);
    w->island = ARENA_CALLOC(arena, (size_t)w->nsites + 1, sizeof *w->island); int32_t *isl_of_root = ARENA_CALLOC(arena, (size_t)w->nsites + 1, sizeof *isl_of_root);
    for (int32_t s = 0; s < w->nsites; s++) isl_of_root[s] = -1;
    w->nislands = 0;
    for (int32_t s = 0; s < w->nsites; s++) { int32_t r = uf_find(&uf, s); if (isl_of_root[r] < 0) isl_of_root[r] = w->nislands++; w->island[s] = isl_of_root[r]; }
    double *isl_area = ARENA_CALLOC(arena, (size_t)w->nislands + 1, sizeof *isl_area);
    for (int32_t c = 0; c < w->nc; c++) if (w->site[c] >= 0) isl_area[w->island[w->site[c]]] += w->area[c];
    w->main_island = 0; for (int32_t k = 1; k < w->nislands; k++) if (isl_area[k] > isl_area[w->main_island]) w->main_island = k;
    /* per-site satisfaction, winding per chart */
    w->site_w = ARENA_CALLOC(arena, (size_t)w->nsites + 1, sizeof *w->site_w); w->site_ok = ARENA_CALLOC(arena, (size_t)w->nsites + 1, sizeof *w->site_ok);
    for (size_t i = 0; i < w->nrels; i++) { const AwiRel *r = w->rels + i; if (!r->eligible) continue; w->site_w[r->a] += r->weight; w->site_w[r->b] += r->weight; if (!r->res) { w->site_ok[r->a] += r->weight; w->site_ok[r->b] += r->weight; } }
    w->W = ARENA_CALLOC(arena, (size_t)w->nc + 1, sizeof *w->W); w->wrap = ARENA_CALLOC(arena, (size_t)w->nc + 1, sizeof *w->wrap);
    double wmin = DBL_MAX;
    for (int32_t c = 0; c < w->nc; c++) { w->W[c] = NAN; if (w->site[c] >= 0) { w->W[c] = w->phi[c] + w->label[w->site[c]]; if (w->island[w->site[c]] == w->main_island && w->W[c] < wmin) wmin = w->W[c]; } }
    const double gauge = wmin < DBL_MAX ? floor(wmin) : 0;
    for (int32_t c = 0; c < w->nc; c++) if (w->W[c] == w->W[c]) { if (w->island[w->site[c]] == w->main_island) w->W[c] -= gauge; w->wrap[c] = (int32_t)floor(w->W[c]); }
    /* per-piece status */
    double *pconf = ARENA_CALLOC(arena, (size_t)w->npieces + 1, sizeof *pconf); uint8_t *psup = ARENA_CALLOC(arena, (size_t)w->npieces + 1, 1); int32_t *pisl = ARENA_CALLOC(arena, (size_t)w->npieces + 1, sizeof *pisl);
    for (int32_t p = 0; p < w->npieces; p++) pisl[p] = -1;
    for (int32_t s = 0; s < w->nsites; s++) {
        const int32_t p = w->site_piece[s];
        if (w->site_w[s] > 0) { const double cf = w->site_ok[s] / w->site_w[s]; if (cf > pconf[p]) pconf[p] = cf; psup[p] = 1; }
        if (w->island[s] == w->main_island) pisl[p] = w->main_island; else if (pisl[p] < 0) pisl[p] = w->island[s];
    }
    double kept_area = 0, kept_conf = 0, kept_unsup = 0, area_main = 0, area_pieced = 0;
    for (int32_t p = 0; p < w->npieces; p++) if (w->piece_kept[p]) { kept_area += w->piece_area[p]; if (psup[p] && pconf[p] >= ASM_WRAP_CONFIDENT && pisl[p] == w->main_island) kept_conf += w->piece_area[p]; if (!psup[p]) kept_unsup += w->piece_area[p]; }
    for (int32_t c = 0; c < w->nc; c++) if (w->site[c] >= 0) { area_pieced += w->area[c]; if (w->island[w->site[c]] == w->main_island) area_main += w->area[c]; }
    /* kept-kept satisfaction (the number that matters for the deliverable) */
    double kk_w = 0, kk_ok = 0, kkr_w = 0, kkr_ok = 0; int32_t kk_n = 0, kk_bad = 0;
    for (size_t i = 0; i < w->nrels; i++) {
        const AwiRel *r = w->rels + i; if (!r->eligible) continue;
        const int32_t pa = w->site_piece[r->a], pb = w->site_piece[r->b];
        if (pa == pb || !w->piece_kept[pa] || !w->piece_kept[pb]) continue;
        kk_n++; kk_w += r->weight; if (!r->res) kk_ok += r->weight; else kk_bad++;
        if (r->kind) { kkr_w += r->weight; if (!r->res) kkr_ok += r->weight; }
    }
    awi_log("chosen sense %+d: islands %d (main holds %.1f%% of pieced chart area); kept area with a confident index %.1f%%, unsupported %.1f%%",
            w->sense, w->nislands, 100.0 * area_main / fmax(area_pieced, 1), 100.0 * kept_conf / fmax(kept_area, 1), 100.0 * kept_unsup / fmax(kept_area, 1));
    /* within-piece seams (chart sites): a contradicted one is a seam whose two sides the stacking evidence puts on
     * different wraps.  Measured 2026-10-13 on p1218_6b against relate's kept class: for a kept seam (kept = 1, a
     * join obligation) the piece changes wrap there (4 of 46; CT-confirmed at piece 2207); a placement-only (kept 2
     * or 3) or rejected (kept 0) seam is a cross-wrap contact the assembler never joins (42 of 46).  Classify the
     * cuts by that class before calling a piece wrong.  The release list for the assembler (wrap_cuts.csv): each
     * such seam with the stacking evidence on either side, so a resume can sever it, split the root, and return the
     * parts to the candidate pool. */
    int32_t wp_n = 0, wp_bad = 0, wp_pieces = 0; double wp_area = 0, wp_kept_area = 0;
    if (chart_sites) {
        uint8_t *flag = ARENA_CALLOC(arena, (size_t)w->npieces + 1, 1);
        double *stack_w = ARENA_CALLOC(arena, (size_t)w->nsites + 1, sizeof *stack_w); int32_t *stack_n = ARENA_CALLOC(arena, (size_t)w->nsites + 1, sizeof *stack_n);
        int32_t *site_chart = ARENA_ALLOC(arena, ((size_t)w->nsites + 1) * sizeof *site_chart);
        for (int32_t c = 0; c < w->nc; c++) if (w->site[c] >= 0) site_chart[w->site[c]] = c;
        for (size_t i = 0; i < w->nrels; i++) { const AwiRel *r = w->rels + i; if (!r->eligible || !r->kind || r->res) continue; stack_w[r->a] += r->weight; stack_w[r->b] += r->weight; stack_n[r->a] += r->nobs; stack_n[r->b] += r->nobs; }
        char cpath[2048]; snprintf(cpath, sizeof cpath, "%s/wrap_cuts.csv", out); FILE *fc = fopen(cpath, "wb");
        if (fc) fputs("piece,root,area,kept,chart_a,chart_b,seam_weight,winding_step,stack_hits_a,stack_hits_b,stack_weight_a,stack_weight_b,z,y,x\n", fc);
        for (size_t i = 0; i < w->nrels; i++) {
            const AwiRel *r = w->rels + i; if (!r->eligible || r->kind) continue;
            const int32_t pa = w->site_piece[r->a], pb = w->site_piece[r->b]; if (pa != pb) continue;
            wp_n++;
            if (!r->res) continue;
            wp_bad++;
            if (!flag[pa]) { flag[pa] = 1; wp_pieces++; wp_area += w->piece_area[pa]; if (w->piece_kept[pa]) wp_kept_area += w->piece_area[pa]; }
            if (fc) {
                const int32_t ca = site_chart[r->a], cb = site_chart[r->b];
                fprintf(fc, "%d,%lld,%.0f,%d,%d,%d,%.2f,%d,%d,%d,%.1f,%.1f,%.0f,%.0f,%.0f\n", pa, (long long)w->piece_root[pa], w->piece_area[pa], w->piece_kept[pa], ca, cb, r->weight,
                        w->label[r->b] - w->label[r->a], stack_n[r->a], stack_n[r->b], stack_w[r->a], stack_w[r->b],
                        0.5 * (w->z[ca] + w->z[cb]), 0.5 * (w->y[ca] + w->y[cb]), 0.5 * (w->x[ca] + w->x[cb]));
            }
        }
        if (fc) fclose(fc);
        awi_log("WITHIN-PIECE seams: %d, contradicted %d in %d pieces (%.2fM vox^2; %.1f%% of the kept area; a piece changes wrap only where the seam is relate kept=1, see wrap_cuts.csv against stage2_pairs) -> %s",
                wp_n, wp_bad, wp_pieces, wp_area / 1e6, 100.0 * wp_kept_area / fmax(kept_area, 1), cpath);
    }
    /* the prior for the assembler: every chart's solved winding and its site's satisfaction */
    { char ppath[2048]; snprintf(ppath, sizeof ppath, "%s/wrap_prior.csv", out); FILE *fpp = fopen(ppath, "wb");
      if (fpp) { fputs("chart,piece,winding,wrap,confidence\n", fpp);
                 for (int32_t c = 0; c < w->nc; c++) if (w->site[c] >= 0 && w->W[c] == w->W[c]) {
                     const int32_t s = w->site[c]; const double cf = w->site_w[s] > 0 ? w->site_ok[s] / w->site_w[s] : 0;
                     fprintf(fpp, "%d,%d,%.4f,%d,%.3f\n", c, w->piece[c], w->W[c], w->wrap[c], cf); }
                 fclose(fpp); } }
    awi_log("KEPT-KEPT relations: %d, unsatisfied %d, weighted satisfaction all %.3f radial %.3f (all relations: lenient %.3f, strict %.3f)",
            kk_n, kk_bad, kk_w > 0 ? kk_ok / kk_w : 0, kkr_w > 0 ? kkr_ok / kkr_w : 0, w->sat_all, w->sat_strict);
    /* wraps with area and sector coverage on the main island */
    int32_t wrap_lo = INT32_MAX, wrap_hi = INT32_MIN; double rmin = DBL_MAX, rmax = -DBL_MAX;
    for (int32_t c = 0; c < w->nc; c++) if (w->W[c] == w->W[c] && w->island[w->site[c]] == w->main_island) { if (w->wrap[c] < wrap_lo) wrap_lo = w->wrap[c]; if (w->wrap[c] > wrap_hi) wrap_hi = w->wrap[c]; rmin = fmin(rmin, w->r[c]); rmax = fmax(rmax, w->r[c]); }
    int32_t nwraps = 0; double cover_sum = 0;
    if (wrap_hi >= wrap_lo) {
        const int32_t span = wrap_hi - wrap_lo + 1; uint64_t *sect = ARENA_CALLOC(arena, (size_t)span + 1, sizeof *sect); double *warea = ARENA_CALLOC(arena, (size_t)span + 1, sizeof *warea);
        for (int32_t c = 0; c < w->nc; c++) if (w->W[c] == w->W[c] && w->island[w->site[c]] == w->main_island) { const int32_t k = w->wrap[c] - wrap_lo; warea[k] += w->area[c]; const int s = (int)((w->W[c] - floor(w->W[c])) * ASM_WRAP_SECTORS); sect[k] |= (uint64_t)1 << (s < 0 ? 0 : s >= ASM_WRAP_SECTORS ? ASM_WRAP_SECTORS - 1 : s); }
        for (int32_t k = 0; k < span; k++) if (warea[k] > 0) { nwraps++; int bits = 0; for (int s = 0; s < ASM_WRAP_SECTORS; s++) bits += (sect[k] >> s) & 1; cover_sum += (double)bits / ASM_WRAP_SECTORS; }
    }
    awi_log("wraps on the main island: %d with area; radius %.0f..%.0f -> floor ~%.0f wraps at spacing %.1f; mean azimuth coverage per wrap %.2f",
            nwraps, rmin, rmax, spacing > 0 ? (rmax - rmin) / spacing : 0, spacing, nwraps ? cover_sum / nwraps : 0);
    /* never-offered kept-piece neighbour pairs by wrap relation */
    uint8_t *take = ARENA_CALLOC(arena, (size_t)w->nc + 1, 1);
    for (int32_t c = 0; c < w->nc; c++) take[c] = w->valid[c] && w->piece[c] >= 0 && w->piece_kept[w->piece[c]] && w->W[c] == w->W[c];
    AwiVec nbv = {0}; AwiNbCtx nbc = {&nbv};
    awi_for_near(w, take, ASM_WRAP_NEIGHBOUR_VOX, awi_nb_fn, &nbc);
    qsort(nbv.p, nbv.n, sizeof(AwiNb), awi_cmp_nb);
    /* related root pairs (any relate pair between the two pieces) */
    AwiVec relk = {0};
    for (size_t i = 0; i < w->npairs; i++) { const AwiPair *p = w->pairs + i; if (p->a < 0 || p->a >= w->nc || p->b < 0 || p->b >= w->nc) continue; const int32_t pa = w->piece[p->a], pb = w->piece[p->b]; if (pa < 0 || pb < 0 || pa == pb) continue; uint64_t *k = awi_push(&relk, sizeof *k); *k = awi_key(w->piece_root[pa], w->piece_root[pb]); }
    qsort(relk.p, relk.n, sizeof(uint64_t), awi_cmp_u64);
    int32_t nb[3][3] = {{0}};    /* [offered: attempted/related/never][class: same/adjacent/far] */
    { const AwiNb *nbs = nbv.p; size_t i = 0;
      while (i < nbv.n) {
          size_t j = i; while (j < nbv.n && nbs[j].key == nbs[i].key) j++;
          /* the mode of dw over the run (sorted by dw) */
          int32_t best = nbs[i].dw, bestn = 0; size_t k = i;
          while (k < j) { size_t l = k; while (l < j && nbs[l].dw == nbs[k].dw) l++; if ((int32_t)(l - k) > bestn) { bestn = (int32_t)(l - k); best = nbs[k].dw; } k = l; }
          const int32_t pa = (int32_t)(nbs[i].key >> 32), pb = (int32_t)(nbs[i].key & 0xffffffffu);
          const uint64_t rk = awi_key(w->piece_root[pa], w->piece_root[pb]);
          const int off = awi_has_key(w->attempted, w->nattempted, rk) ? 0 : awi_has_key(relk.p, relk.n, rk) ? 1 : 2;
          const int cls = best == 0 ? 0 : (best == 1 || best == -1) ? 1 : 2;
          nb[off][cls]++; i = j;
      } }
    awi_log("kept-piece neighbour pairs (offer status x wrap relation): attempted same/adjacent/far %d/%d/%d, related %d/%d/%d, never offered %d/%d/%d",
            nb[0][0], nb[0][1], nb[0][2], nb[1][0], nb[1][1], nb[1][2], nb[2][0], nb[2][1], nb[2][2]);
    free(nbv.p); free(relk.p);

    /* ---- ledgers ---- */
    char path[2048];
    snprintf(path, sizeof path, "%s/wrap_index.csv", out);
    FILE *fp = fopen(path, "wb");
    if (fp) {
        fputs("piece,root,area,kept,kind,island,main_island,supported,confidence,wrap_lo,wrap_hi,status\n", fp);
        double *wlo = ARENA_ALLOC(arena, ((size_t)w->npieces + 1) * sizeof *wlo), *whi = ARENA_ALLOC(arena, ((size_t)w->npieces + 1) * sizeof *whi);
        for (int32_t p = 0; p < w->npieces; p++) { wlo[p] = DBL_MAX; whi[p] = -DBL_MAX; }
        for (int32_t c = 0; c < w->nc; c++) if (w->W[c] == w->W[c]) { const int32_t p = w->piece[c]; wlo[p] = fmin(wlo[p], w->W[c]); whi[p] = fmax(whi[p], w->W[c]); }
        static const char *kinds[] = {"leaf", "parent", "remnant", "ejected", "other"};
        for (int32_t p = 0; p < w->npieces; p++) {
            /* self_stacked: the piece's own charts stack on each other at an integer turn apart: a piece spanning more
             * than one turn (legitimate) or a fusion the certificate missed; reported, never cut here */
            const char *status = w->piece_lift_conflicts[p] ? "self_stacked" : !psup[p] ? "unsupported" : pisl[p] != w->main_island ? "island" : pconf[p] >= ASM_WRAP_CONFIDENT ? "confident" : "contested";
            fprintf(fp, "%d,%lld,%.1f,%d,%s,%d,%d,%d,%.3f,", p, (long long)w->piece_root[p], w->piece_area[p], w->piece_kept[p], kinds[w->piece_kind[p]], pisl[p], pisl[p] == w->main_island, psup[p], pconf[p]);
            if (wlo[p] < DBL_MAX) fprintf(fp, "%.3f,%.3f,%s\n", wlo[p], whi[p], status); else fprintf(fp, ",,%s\n", status);
        }
        fclose(fp);
    }
    snprintf(path, sizeof path, "%s/wrap_relations.csv", out); fp = fopen(path, "wb");
    int32_t defects_seam = 0, defects_stack = 0;
    if (fp) {
        fputs("site_a,site_b,piece_a,piece_b,kind,target,alt,alt_share,agree,weight,nobs,eligible,solved,residual\n", fp);
        for (size_t i = 0; i < w->nrels; i++) {
            const AwiRel *r = w->rels + i;
            fprintf(fp, "%d,%d,%d,%d,%s,%d,%d,%.2f,%.2f,%.2f,%d,%d,%d,%d\n", r->a, r->b, w->site_piece[r->a], w->site_piece[r->b], r->kind ? "radial" : "tangential", r->target, r->alt, r->alt_share, r->agree, r->weight, r->nobs, r->eligible,
                    w->label[r->b] - w->label[r->a], r->res);
            if (r->eligible && r->res) { if (r->kind) defects_stack++; else defects_seam++; }
        }
        fclose(fp);
    }
    snprintf(path, sizeof path, "%s/wrap_defects.csv", out); fp = fopen(path, "wb");
    int32_t defects_delam = 0, defects_fusion = 0;
    if (fp) {
        fputs("kind,site_a,site_b,piece_a,piece_b,root_a,root_b,area_a,area_b,target,solved,weight,nobs\n", fp);
        for (size_t i = 0; i < w->nrels; i++) {
            const AwiRel *r = w->rels + i; if (!r->eligible || !r->res) continue;
            const int32_t pa = w->site_piece[r->a], pb = w->site_piece[r->b];
            fprintf(fp, "%s,%d,%d,%d,%d,%lld,%lld,%.0f,%.0f,%d,%d,%.2f,%d\n", r->kind ? "bad_stack" : "bad_seam", r->a, r->b, pa, pb, (long long)w->piece_root[pa], (long long)w->piece_root[pb],
                    w->piece_area[pa], w->piece_area[pb], r->target, w->label[r->b] - w->label[r->a], r->weight, r->nobs);
        }
        for (size_t i = 0; i < w->ndup_pairs; i++) {
            if (w->dup_counts[i] < ASM_WRAP_DELAMINATION_HITS) continue;
            const int32_t sa = (int32_t)(w->dup_keys[i] >> 32), sb = (int32_t)(w->dup_keys[i] & 0xffffffffu), pa = w->site_piece[sa], pb = w->site_piece[sb];
            fprintf(fp, "delamination,%d,%d,%d,%d,%lld,%lld,%.0f,%.0f,0,%d,%d,%d\n", sa, sb, pa, pb, (long long)w->piece_root[pa], (long long)w->piece_root[pb], w->piece_area[pa], w->piece_area[pb],
                    w->label[sb] - w->label[sa], w->dup_counts[i], w->dup_counts[i]);
            defects_delam++;
        }
        for (int32_t p = 0; p < w->npieces; p++) if (w->piece_lift_conflicts[p]) {
            fprintf(fp, "self_stacked,-1,-1,%d,%d,%lld,%lld,%.0f,%.0f,0,0,%d,%d\n", p, p, (long long)w->piece_root[p], (long long)w->piece_root[p], w->piece_area[p], w->piece_area[p], w->piece_lift_conflicts[p], w->piece_lift_conflicts[p]);
            defects_fusion++;
        }
        fclose(fp);
    }
    snprintf(path, sizeof path, "%s/wrap_charts.csv", out); fp = fopen(path, "wb");
    if (fp) {
        fputs("chart,piece,site,z,y,x,radius,phi_lift,winding,wrap,orient\n", fp);
        for (int32_t c = 0; c < w->nc; c++) if (w->site[c] >= 0)
            fprintf(fp, "%d,%d,%d,%.1f,%.1f,%.1f,%.1f,%.4f,%.4f,%d,%d\n", c, w->piece[c], w->site[c], w->z[c], w->y[c], w->x[c], w->r[c], w->phi[c], w->W[c], w->wrap[c], w->orient[c]);
        fclose(fp);
    }
    snprintf(path, sizeof path, "%s/wrap_index.json", out); fp = fopen(path, "wb");
    if (fp) {
        char jrun[2048], jinv[2048], jaxis[2048];
        awi_json_path(run, jrun, sizeof jrun); awi_json_path(inv, jinv, sizeof jinv); awi_json_path(axis_path, jaxis, sizeof jaxis);
        fprintf(fp, "{\n \"schema\": \"wrap-index-v1\",\n \"run\": \"%s\",\n \"inventory\": \"%s\",\n \"axis\": \"%s\",\n", jrun, jinv, jaxis);
        fprintf(fp, " \"charts\": %d,\n \"pieces\": %d,\n \"sites\": %d,\n \"spacing\": %.3f,\n \"layer_d_global\": %.3f,\n", w->nc, w->npieces, w->nsites, spacing, w->layer_d_global);
        fprintf(fp, " \"orientation\": {\"components\": %d, \"edges\": %d, \"disagreeing\": %d, \"flipped\": %d},\n", w->orient_components, w->orient_edges, w->orient_bad, w->orient_flipped);
        fprintf(fp, " \"lift_conflicts\": %d,\n \"votes\": {\"radial\": %d, \"k_hist\": [%d, %d, %d, %d], \"without_orientation\": %d, \"duplicate_hits\": %d, \"tangential\": %d, \"negated\": %d},\n",
                w->lift_conflicts, w->radial_votes, w->k_hist[0], w->k_hist[1], w->k_hist[2], w->k_hist[3], w->nodir, w->dup_hits, w->tang_votes, w->negated_votes);
        fprintf(fp, " \"sense\": %d,\n \"relations\": %zu,\n \"l1sync\": {\"relations\": %d, \"components\": %d, \"objective\": %.3f, \"violated\": %d, \"saturated\": %d, \"seconds\": %.3f},\n",
                w->sense, w->nrels, w->lstats.relations, w->lstats.components, (double)w->lstats.objective / ASM_WRAP_WEIGHT_SCALE, w->lstats.violated, w->lstats.saturated, w->lstats.seconds);
        fprintf(fp, " \"satisfied_weighted\": %.4f,\n \"satisfied_radial\": %.4f,\n \"satisfied_tangential\": %.4f,\n", w->sat_all, w->sat_radial, w->sat_tang);
        fprintf(fp, " \"kept_kept\": {\"relations\": %d, \"unsatisfied\": %d, \"satisfied_weighted\": %.4f, \"radial_satisfied_weighted\": %.4f},\n", kk_n, kk_bad, kk_w > 0 ? kk_ok / kk_w : 0, kkr_w > 0 ? kkr_ok / kkr_w : 0);
        fprintf(fp, " \"islands\": %d,\n \"main_island_area_share\": %.4f,\n \"kept_area\": %.1f,\n \"kept_area_confident_share\": %.4f,\n \"kept_area_unsupported_share\": %.4f,\n",
                w->nislands, area_main / fmax(area_pieced, 1), kept_area, kept_conf / fmax(kept_area, 1), kept_unsup / fmax(kept_area, 1));
        fprintf(fp, " \"wraps_with_area\": %d,\n \"floor_wraps\": %.1f,\n \"radius_min\": %.1f,\n \"radius_max\": %.1f,\n \"mean_wrap_coverage\": %.3f,\n", nwraps, spacing > 0 ? (rmax - rmin) / spacing : 0, rmin, rmax, nwraps ? cover_sum / nwraps : 0);
        fprintf(fp, " \"defects\": {\"bad_seam\": %d, \"bad_stack\": %d, \"delamination\": %d, \"self_stacked\": %d},\n", defects_seam, defects_stack, defects_delam, defects_fusion);
        fprintf(fp, " \"chart_sites\": %d,\n \"within_piece\": {\"seams\": %d, \"violated\": %d, \"pieces\": %d, \"area\": %.1f, \"kept_area_share\": %.4f},\n",
                chart_sites, wp_n, wp_bad, wp_pieces, wp_area, wp_kept_area / fmax(kept_area, 1));
        fprintf(fp, " \"neighbour_pairs\": {\"attempted\": [%d, %d, %d], \"related\": [%d, %d, %d], \"never_offered\": [%d, %d, %d], \"classes\": [\"same_wrap\", \"adjacent_wrap\", \"far\"]},\n",
                nb[0][0], nb[0][1], nb[0][2], nb[1][0], nb[1][1], nb[1][2], nb[2][0], nb[2][1], nb[2][2]);
        fprintf(fp, " \"seconds\": %.3f\n}\n", ves_clock_sec() - awi_t0);
        fclose(fp);
    }
    snprintf(path, sizeof path, "%s/wrap_rows.png", out); awi_preview(w, path);
    awi_log("defects: bad_seam %d, bad_stack %d, delamination %d, self_stacked %d; wrote %s/{wrap_index,wrap_relations,wrap_defects,wrap_charts}.csv wrap_index.json wrap_rows.png (%.1f s)",
            defects_seam, defects_stack, defects_delam, defects_fusion, out, ves_clock_sec() - awi_t0);
    Arena_dispose(&arena);
    return 0;
}

/* ---- the relation-file case and the selftest --------------------------------------------------------------------------- */

int AsmWrapIndex_l1sync_file(const char *in_csv, const char *out_csv)
{
    FILE *fp = fopen(in_csv, "rb");
    if (!fp) { fprintf(stderr, "[wrap] cannot open %s\n", in_csv); return -1; }
    static char line[AWI_LINE]; char *f[64];
    if (!fgets(line, sizeof line, fp)) { fclose(fp); return -1; }
    int nf = awi_split(line, f, 64);
    const int ca = awi_col(f, nf, "site_a"), cb = awi_col(f, nf, "site_b"), ct = awi_col(f, nf, "target"), cw = awi_col(f, nf, "weight");
    if (ca < 0 || cb < 0 || ct < 0 || cw < 0) { fprintf(stderr, "[wrap] %s: needs columns site_a,site_b,target,weight\n", in_csv); fclose(fp); return -1; }
    AwiVec va = {0}, vb = {0}, vt = {0}, vw = {0}; int32_t n = 0;
    while (fgets(line, sizeof line, fp)) {
        nf = awi_split(line, f, 64); if (cw >= nf) continue;
        int32_t *a = awi_push(&va, sizeof *a), *b = awi_push(&vb, sizeof *b), *t = awi_push(&vt, sizeof *t); double *wv = awi_push(&vw, sizeof *wv);
        *a = (int32_t)strtol(f[ca], NULL, 10); *b = (int32_t)strtol(f[cb], NULL, 10); *t = (int32_t)strtol(f[ct], NULL, 10); *wv = strtod(f[cw], NULL);
        if (*a + 1 > n) n = *a + 1; if (*b + 1 > n) n = *b + 1;
    }
    fclose(fp);
    int32_t *x = calloc((size_t)n + 1, sizeof *x); L1SyncStats st; int rc = -1;
    if (x) {
        rc = L1Sync_solve(n, (int32_t)va.n, va.p, vb.p, vt.p, vw.p, ASM_WRAP_WEIGHT_SCALE, x, NULL, &st);
        fprintf(stderr, "[wrap] l1sync %s: %d sites, %zu relations (%d used, %d components): objective %.3f, violated %d, saturated %d, %.3f s, rc %d\n",
                in_csv, n, va.n, st.relations, st.components, (double)st.objective / ASM_WRAP_WEIGHT_SCALE, st.violated, st.saturated, st.seconds, rc);
        if (!rc && out_csv) { FILE *fo = fopen(out_csv, "wb"); if (fo) { fputs("site,label\n", fo); for (int32_t v = 0; v < n; v++) fprintf(fo, "%d,%d\n", v, x[v]); fclose(fo); } else rc = -1; }
    }
    free(va.p); free(vb.p); free(vt.p); free(vw.p); free(x);
    return rc;
}

/* synthetic fixtures live in the test include */
#include "asm_wrap_index_test.inc"
