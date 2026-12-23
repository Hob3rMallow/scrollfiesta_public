/* sheet_fuse_join.c -- placement for sheet_fuse: regions of one sheet joined by their 3-D contact (sheet_fuse_join.h). */
#include "sheet_fuse_join.h"
#include "../common/pipeline_constants.h"
#include "../common/ves_platform.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

const char *const SheetFuseJoin_verdict_name[SHEET_FUSE_JOIN_VERDICTS] = {
    "joined", "few", "short", "rms", "mirror", "faces", "certified", "stacked", "loop_ok", "loop_bad"
};

void SheetFuseSkin_free(SheetFuseSkin *s)
{
    if (s == NULL) return;
    free(s->pos); free(s->nrm); free(s->tu); free(s->tv); free(s->uv); free(s->kpos); free(s->kuv);
    memset(s, 0, sizeof *s);
}

void SheetFuseMotion_identity(SheetFuseMotion *m) { m->c = 1.0; m->s = 0.0; m->tx = 0.0; m->ty = 0.0; }

void SheetFuseMotion_apply(const SheetFuseMotion *m, double u, double v, double *ou, double *ov)
{
    *ou = m->c * u - m->s * v + m->tx;
    *ov = m->s * u + m->c * v + m->ty;
}

/* out = a after b (p -> a(b(p))) */
static void sfj_compose(const SheetFuseMotion *a, const SheetFuseMotion *b, SheetFuseMotion *out)
{
    SheetFuseMotion r;
    r.c = a->c * b->c - a->s * b->s;
    r.s = a->s * b->c + a->c * b->s;
    r.tx = a->c * b->tx - a->s * b->ty + a->tx;
    r.ty = a->s * b->tx + a->c * b->ty + a->ty;
    *out = r;
}

static void sfj_inverse(const SheetFuseMotion *a, SheetFuseMotion *out)
{
    SheetFuseMotion r;
    r.c = a->c; r.s = -a->s;
    r.tx = -(a->c * a->tx + a->s * a->ty);
    r.ty = -(-a->s * a->tx + a->c * a->ty);
    *out = r;
}

/* ------------------------------------------------------------------------------------------------- the certificate */

static int sfj_u64_cmp(const void *x, const void *y)
{
    const uint64_t a = *(const uint64_t *)x, b = *(const uint64_t *)y;
    return (a > b) - (a < b);
}

int SheetFuseCert_load(const char *csv, int min_hits, SheetFuseCert *c)
{
    FILE *fp = NULL;
    char line[4096];
    int col_a = -1, col_b = -1, col_hits = -1, col_dist = -1, rc = -1;
    size_t n_near = 0;   /* hits within the material-contact bound, not counted ("near" is a Windows macro) */
    uint64_t *k = NULL;
    size_t n = 0, cap = 0, i = 0, out = 0;
    memset(c, 0, sizeof *c);
    if (csv == NULL || csv[0] == 0) return 0;
    fp = fopen(csv, "rb");
    if (fp == NULL) { fprintf(stderr, "ERROR: cannot open the certificate %s\n", csv); return -1; }
    if (fgets(line, sizeof line, fp) == NULL) goto done;
    {
        char *tok = strtok(line, ",\r\n");
        int col = 0;
        for (; tok != NULL; tok = strtok(NULL, ",\r\n"), col++) {
            if (!strcmp(tok, "chart_a")) col_a = col;
            if (!strcmp(tok, "chart_b")) col_b = col;
            if (!strcmp(tok, "hits")) col_hits = col;
            if (!strcmp(tok, "distance")) col_dist = col;
        }
    }
    if (col_a < 0 || col_b < 0) { fprintf(stderr, "ERROR: %s has no chart_a / chart_b\n", csv); goto done; }
    while (fgets(line, sizeof line, fp) != NULL) {
        long long a = -1, b = -1, hits = 1;   /* 64-bit: a Windows long is 32 (UINT32_MAX would read -1) */
        double dist = INFINITY;
        char *p = line;
        int col = 0;
        for (col = 0; *p; col++) {
            char *e = p;
            while (*e && *e != ',' && *e != '\r' && *e != '\n') e++;
            if (col == col_a) a = strtoll(p, NULL, 10);
            if (col == col_b) b = strtoll(p, NULL, 10);
            if (col == col_hits) hits = strtoll(p, NULL, 10);
            if (col == col_dist) dist = strtod(p, NULL);
            if (*e != ',') break;
            p = e + 1;
        }
        if (a < 0 || b < 0 || a == b || a > (long long)UINT32_MAX || b > (long long)UINT32_MAX) continue;
        if (col_hits >= 0 && hits < min_hits) continue;
        if (col_hits < 0 && col_dist >= 0 && !(dist > (double)SHEET_FUSE_JOIN_CERT_MIN_VOX)) { n_near++; continue; }
        if (n + 1 > cap) {
            size_t nc = cap ? 2 * cap : 1 << 16;
            uint64_t *t = (uint64_t *)realloc(k, nc * sizeof *t);
            if (t == NULL) goto done;
            k = t; cap = nc;
        }
        k[n++] = a < b ? ((uint64_t)a << 32) | (uint64_t)b : ((uint64_t)b << 32) | (uint64_t)a;
    }
    if (n > 1) qsort(k, n, sizeof *k, sfj_u64_cmp);
    if (col_hits >= 0) {   /* compact form: one row a pair */
        for (i = 0; i < n; i++) if (i == 0 || k[i] != k[i - 1]) k[out++] = k[i];
    } else {               /* one row a hit: a pair with at least min_hits rows */
        for (i = 0; i < n;) {
            size_t e = i;
            while (e < n && k[e] == k[i]) e++;
            if ((long long)(e - i) >= (long long)min_hits) k[out++] = k[i];
            i = e;
        }
    }
    c->key = k; c->n = out; k = NULL;
    if (col_hits < 0 && col_dist >= 0)
        fprintf(stderr, "[sheet_fuse_join] certificate %s: %zu pairs of another layer; %zu hits within %.0f vox (the same papyrus) "
                        "not counted\n", csv, out, n_near, (double)SHEET_FUSE_JOIN_CERT_MIN_VOX);
    else if (col_hits >= 0)
        fprintf(stderr, "[sheet_fuse_join] WARNING: certificate %s has no hit distances: pairs of the same papyrus meshed twice "
                        "(probe distance within %.0f vox) count as other layers -- give stage2_layer_hits.csv\n", csv,
                (double)SHEET_FUSE_JOIN_CERT_MIN_VOX);
    rc = 0;
done:
    free(k);
    fclose(fp);
    return rc;
}

void SheetFuseCert_free(SheetFuseCert *c)
{
    if (c == NULL) return;
    free(c->key);
    memset(c, 0, sizeof *c);
}

/* ------------------------------------------------------------------------------------------------------ contacts */

typedef struct SfjNode { int64_t key; int32_t reg; uint32_t node; } SfjNode;
typedef struct SfjContact { int32_t x, y; double sx, sy, dx, dy; int8_t sign; } SfjContact;   /* y's frame -> x's */

static int sfj_node_cmp(const void *p, const void *q)
{
    const SfjNode *a = (const SfjNode *)p, *b = (const SfjNode *)q;
    if (a->key != b->key) return a->key < b->key ? -1 : 1;
    if (a->reg != b->reg) return a->reg < b->reg ? -1 : 1;
    return (a->node > b->node) - (a->node < b->node);
}

static int sfj_contact_cmp(const void *p, const void *q)
{
    const SfjContact *a = (const SfjContact *)p, *b = (const SfjContact *)q;
    if (a->x != b->x) return a->x < b->x ? -1 : 1;
    if (a->y != b->y) return a->y < b->y ? -1 : 1;
    if (a->sx != b->sx) return a->sx < b->sx ? -1 : 1;
    if (a->sy != b->sy) return a->sy < b->sy ? -1 : 1;
    if (a->dx != b->dx) return a->dx < b->dx ? -1 : 1;
    return (a->dy > b->dy) - (a->dy < b->dy);
}

static int64_t sfj_key(const float p[3])
{
    const double c = SHEET_FUSE_JOIN_CELL_VOX;
    const int64_t o = (int64_t)1 << 20;
    return (((int64_t)floor(p[0] / c) + o) << 42) | (((int64_t)floor(p[1] / c) + o) << 21) | ((int64_t)floor(p[2] / c) + o);
}

static size_t sfj_lower(const SfjNode *a, size_t n, int64_t key)
{
    size_t lo = 0, hi = n;
    while (lo < hi) { size_t mid = lo + (hi - lo) / 2; if (a[mid].key < key) lo = mid + 1; else hi = mid; }
    return lo;
}

/* the 2-D rigid fit of src onto dst (proper rotation; mirror: src u -> -u first) over keep (nullable): rms */
static double sfj_procrustes(const double *src, const double *dst, const uint8_t *keep, size_t n, int mirror,
                             SheetFuseMotion *m)
{
    double ma[2] = { 0.0, 0.0 }, mb[2] = { 0.0, 0.0 }, sxx = 0.0, sxy = 0.0, th = 0.0, e = 0.0, f = mirror ? -1.0 : 1.0;
    size_t k = 0, cnt = 0;
    for (k = 0; k < n; k++) {
        if (keep != NULL && !keep[k]) continue;
        ma[0] += f * src[2 * k]; ma[1] += src[2 * k + 1]; mb[0] += dst[2 * k]; mb[1] += dst[2 * k + 1];
        cnt++;
    }
    if (cnt == 0) return 1e300;
    ma[0] /= (double)cnt; ma[1] /= (double)cnt; mb[0] /= (double)cnt; mb[1] /= (double)cnt;
    for (k = 0; k < n; k++) {
        double ax = 0.0, ay = 0.0, bx = 0.0, by = 0.0;
        if (keep != NULL && !keep[k]) continue;
        ax = f * src[2 * k] - ma[0]; ay = src[2 * k + 1] - ma[1]; bx = dst[2 * k] - mb[0]; by = dst[2 * k + 1] - mb[1];
        sxx += ax * bx + ay * by;
        sxy += ax * by - ay * bx;
    }
    th = atan2(sxy, sxx);
    m->c = cos(th); m->s = sin(th);
    m->tx = mb[0] - (m->c * ma[0] - m->s * ma[1]);
    m->ty = mb[1] - (m->s * ma[0] + m->c * ma[1]);
    for (k = 0; k < n; k++) {
        double px = 0.0, py = 0.0;
        if (keep != NULL && !keep[k]) continue;
        px = m->c * f * src[2 * k] - m->s * src[2 * k + 1] + m->tx - dst[2 * k];
        py = m->s * f * src[2 * k] + m->c * src[2 * k + 1] + m->ty - dst[2 * k + 1];
        e += px * px + py * py;
    }
    return sqrt(e / (double)cnt);
}

static int sfj_dcmp(const void *x, const void *y)
{
    const double a = *(const double *)x, b = *(const double *)y;
    return (a > b) - (a < b);
}

/* one pair's placement from its contacts (src = y's frame, dst = x's frame) */
static void sfj_place(const double *src, const double *dst, const int8_t *sign, size_t n, SheetFuseEdge *e,
                      double *scratch, uint8_t *keep)
{
    double mean[2] = { 0.0, 0.0 }, cxx = 0.0, cyy = 0.0, cxy = 0.0, lmax = 0.0, cut = 0.0;
    size_t k = 0, kept = 0;
    SheetFuseMotion mm;
    e->contacts = n;
    e->opposite = 0;
    for (k = 0; k < n; k++) e->opposite += sign[k] < 0;
    if (n < (size_t)SHEET_FUSE_JOIN_MIN_CORR) { e->verdict = SHEET_FUSE_JOIN_FEW; return; }
    for (k = 0; k < n; k++) { mean[0] += src[2 * k]; mean[1] += src[2 * k + 1]; }
    mean[0] /= (double)n; mean[1] /= (double)n;
    e->cu = mean[0]; e->cv = mean[1];
    for (k = 0; k < n; k++) {
        const double a = src[2 * k] - mean[0], b = src[2 * k + 1] - mean[1];
        cxx += a * a; cyy += b * b; cxy += a * b;
    }
    cxx /= (double)n; cyy /= (double)n; cxy /= (double)n;
    lmax = 0.5 * (cxx + cyy + sqrt((cxx - cyy) * (cxx - cyy) + 4.0 * cxy * cxy));
    e->extent = sqrt(12.0 * lmax);
    if (e->extent < SHEET_FUSE_JOIN_EXTENT_PX) { e->verdict = SHEET_FUSE_JOIN_SHORT; return; }
    if (2 * e->opposite > n) { e->verdict = SHEET_FUSE_JOIN_FACES; return; }
    /* proper fit, the worst SHEET_FUSE_JOIN_TRIM dropped, refitted */
    (void)sfj_procrustes(src, dst, NULL, n, 0, &e->m);
    for (k = 0; k < n; k++) {
        double u = 0.0, v = 0.0;
        SheetFuseMotion_apply(&e->m, src[2 * k], src[2 * k + 1], &u, &v);
        scratch[k] = (u - dst[2 * k]) * (u - dst[2 * k]) + (v - dst[2 * k + 1]) * (v - dst[2 * k + 1]);
    }
    memcpy(scratch + n, scratch, n * sizeof *scratch);
    qsort(scratch + n, n, sizeof *scratch, sfj_dcmp);
    cut = scratch[n + (size_t)floor((1.0 - SHEET_FUSE_JOIN_TRIM) * (double)(n - 1))];
    for (k = 0; k < n; k++) { keep[k] = (uint8_t)(scratch[k] <= cut); kept += keep[k]; }
    e->kept = kept;
    e->rms = sfj_procrustes(src, dst, keep, n, 0, &e->m);
    e->rms_mirror = sfj_procrustes(src, dst, keep, n, 1, &mm);
    if (e->rms_mirror < e->rms) { e->verdict = SHEET_FUSE_JOIN_MIRROR; return; }
    if (e->rms > SHEET_FUSE_JOIN_RMS_PX) { e->verdict = SHEET_FUSE_JOIN_RMS; return; }
    e->verdict = SHEET_FUSE_JOIN_JOINED;
}

static int sfj_edge_cmp(const void *p, const void *q)
{
    const SheetFuseEdge *a = (const SheetFuseEdge *)p, *b = (const SheetFuseEdge *)q;
    const int ja = a->verdict == SHEET_FUSE_JOIN_JOINED, jb = b->verdict == SHEET_FUSE_JOIN_JOINED;
    if (ja != jb) return ja ? -1 : 1;
    if (a->kept != b->kept) return a->kept > b->kept ? -1 : 1;
    if (a->a != b->a) return a->a < b->a ? -1 : 1;
    return (a->b > b->b) - (a->b < b->b);
}

int SheetFuseJoin_edges(const SheetFuseSkin *skins, const int32_t *ids, size_t nreg, SheetFuseEdge **edges,
                        size_t *nedges, SheetFuseJoinStats *st)
{
    SfjNode *nodes = NULL;
    SfjContact *con = NULL;
    size_t nn = 0, k = 0, ncon = 0, cap = 0, ne = 0;
    SheetFuseEdge *E = NULL;
    double t0 = ves_clock_sec();
    const double R = SHEET_FUSE_JOIN_CONTACT_VOX, cosn = cos(SHEET_FUSE_JOIN_NORMAL_DEG * 3.14159265358979323846 / 180.0);
    int rc = -1, failed = 0;
    long lr = 0;
    *edges = NULL; *nedges = 0;
    memset(st, 0, sizeof *st);
    for (k = 0; k < nreg; k++) nn += skins[k].n;
    st->nodes = nn;
    nodes = (SfjNode *)malloc((nn ? nn : 1) * sizeof *nodes);
    if (nodes == NULL) goto done;
    nn = 0;
    for (k = 0; k < nreg; k++) {
        size_t i = 0;
        for (i = 0; i < skins[k].n; i++) {
            nodes[nn].key = sfj_key(&skins[k].pos[3 * i]); nodes[nn].reg = (int32_t)k; nodes[nn].node = (uint32_t)i;
            nn++;
        }
    }
    qsort(nodes, nn, sizeof *nodes, sfj_node_cmp);
    /* contacts: each node of each region onto every other region near it (the nearest node of that region) */
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (lr = 0; lr < (long)nreg; lr++) {
        const SheetFuseSkin *B = &skins[lr];
        SfjContact *loc = NULL;
        size_t nloc = 0, lcap = 0, i = 0;
        if (failed) continue;
        for (i = 0; i < B->n; i++) {
            const float *pb = &B->pos[3 * i], *nb = &B->nrm[3 * i];
            int32_t best_reg[8];
            uint32_t best_node[8];
            double best_d2[8];
            int nbest = 0, q = 0, d = 0;
            int64_t c0[3], c1[3], cz = 0, cy = 0;
            for (d = 0; d < 3; d++) {
                c0[d] = (int64_t)floor(((double)pb[d] - R) / SHEET_FUSE_JOIN_CELL_VOX);
                c1[d] = (int64_t)floor(((double)pb[d] + R) / SHEET_FUSE_JOIN_CELL_VOX);
            }
            for (cz = c0[0]; cz <= c1[0]; cz++)
                for (cy = c0[1]; cy <= c1[1]; cy++) {
                    const int64_t o = (int64_t)1 << 20;
                    const int64_t klo = ((cz + o) << 42) | ((cy + o) << 21) | (c0[2] + o);
                    const int64_t khi = ((cz + o) << 42) | ((cy + o) << 21) | (c1[2] + o);
                    size_t a = sfj_lower(nodes, nn, klo);
                    for (; a < nn && nodes[a].key <= khi; a++) {
                        const SfjNode *x = &nodes[a];
                        const float *pa = NULL;
                        double dd = 0.0;
                        int slot = -1;
                        if (x->reg == (int32_t)lr) continue;
                        pa = &skins[x->reg].pos[3 * (size_t)x->node];
                        for (d = 0; d < 3; d++) { const double e = (double)pa[d] - pb[d]; dd += e * e; }
                        if (dd > R * R) continue;
                        for (q = 0; q < nbest; q++) if (best_reg[q] == x->reg) { slot = q; break; }
                        if (slot < 0) {
                            if (nbest == 8) continue;
                            slot = nbest++;
                            best_reg[slot] = x->reg; best_d2[slot] = INFINITY; best_node[slot] = 0;
                        }
                        if (dd < best_d2[slot] || (dd == best_d2[slot] && x->node < best_node[slot])) {
                            best_d2[slot] = dd; best_node[slot] = x->node;
                        }
                    }
                }
            for (q = 0; q < nbest; q++) {
                const SheetFuseSkin *A = &skins[best_reg[q]];
                const size_t na = best_node[q];
                const float *pa = &A->pos[3 * na], *nra = &A->nrm[3 * na], *tu = &A->tu[3 * na], *tv = &A->tv[3 * na];
                double r[3], off = 0.0, dot = 0.0, aa = 0.0, bb = 0.0, cc = 0.0, ee = 0.0, ff = 0.0, det = 0.0, du = 0.0, dv = 0.0;
                for (d = 0; d < 3; d++) { r[d] = (double)pb[d] - pa[d]; off += r[d] * nra[d]; dot += (double)nb[d] * nra[d]; }
                if (fabs(dot) < cosn || fabs(off) > SHEET_FUSE_JOIN_PLANE_VOX) continue;
                for (d = 0; d < 3; d++) r[d] -= off * nra[d];
                for (d = 0; d < 3; d++) {
                    aa += (double)tu[d] * tu[d]; bb += (double)tu[d] * tv[d]; cc += (double)tv[d] * tv[d];
                    ee += (double)tu[d] * r[d]; ff += (double)tv[d] * r[d];
                }
                det = aa * cc - bb * bb;
                if (!(det > 1e-12)) continue;
                du = (cc * ee - bb * ff) / det; dv = (aa * ff - bb * ee) / det;
                if (nloc == lcap) {
                    size_t nc = lcap ? 2 * lcap : 1024;
                    SfjContact *t = (SfjContact *)realloc(loc, nc * sizeof *t);
                    if (t == NULL) { failed = 1; break; }
                    loc = t; lcap = nc;
                }
                {   /* one unordered pair (x < y) and its direction: y's frame -> x's frame */
                    SfjContact *c = &loc[nloc++];
                    const int32_t ra = ids[best_reg[q]], rb = ids[lr];
                    const double su = B->uv[2 * i], sv = B->uv[2 * i + 1];
                    const double fu = A->uv[2 * na] + du, fv = A->uv[2 * na + 1] + dv;
                    c->sign = (int8_t)(dot > 0 ? 1 : -1);
                    if (ra < rb) { c->x = ra; c->y = rb; c->sx = su; c->sy = sv; c->dx = fu; c->dy = fv; }
                    else         { c->x = rb; c->y = ra; c->sx = fu; c->sy = fv; c->dx = su; c->dy = sv; }
                }
            }
            if (failed) break;
        }
#ifdef _OPENMP
#pragma omp critical(sheet_fuse_join_contacts)
#endif
        {
            if (!failed && nloc > 0) {
                if (ncon + nloc > cap) {
                    size_t nc = cap ? cap : 1 << 16;
                    SfjContact *t = NULL;
                    while (nc < ncon + nloc) nc *= 2;
                    t = (SfjContact *)realloc(con, nc * sizeof *t);
                    if (t == NULL) failed = 1; else { con = t; cap = nc; }
                }
                if (!failed) { memcpy(con + ncon, loc, nloc * sizeof *loc); ncon += nloc; }
            }
        }
        free(loc);
    }
    if (failed) goto done;
    st->contacts = ncon;
    if (ncon > 1) qsort(con, ncon, sizeof *con, sfj_contact_cmp);   /* by pair, then by points: an order of its own */
    for (k = 0; k < ncon;) { size_t e = k; while (e < ncon && con[e].x == con[k].x && con[e].y == con[k].y) e++; ne++; k = e; }
    E = (SheetFuseEdge *)calloc(ne ? ne : 1, sizeof *E);
    if (E == NULL) goto done;
    {
        size_t at = 0, maxn = 0;
        for (k = 0; k < ncon;) {
            size_t e = k;
            while (e < ncon && con[e].x == con[k].x && con[e].y == con[k].y) e++;
            if (e - k > maxn) maxn = e - k;
            E[at].a = con[k].x; E[at].b = con[k].y; E[at].contacts = e - k;
            at++; k = e;
        }
        {
            double *src = (double *)malloc((maxn ? maxn : 1) * 2 * sizeof *src);
            double *dst = (double *)malloc((maxn ? maxn : 1) * 2 * sizeof *dst);
            double *scr = (double *)malloc((maxn ? maxn : 1) * 2 * sizeof *scr);
            int8_t *sg = (int8_t *)malloc(maxn ? maxn : 1);
            uint8_t *keep = (uint8_t *)malloc(maxn ? maxn : 1);
            if (src == NULL || dst == NULL || scr == NULL || sg == NULL || keep == NULL) {
                free(src); free(dst); free(scr); free(sg); free(keep); goto done;
            }
            at = 0;
            for (k = 0; k < ncon;) {
                size_t e = k, i = 0;
                while (e < ncon && con[e].x == con[k].x && con[e].y == con[k].y) e++;
                for (i = k; i < e; i++) {   /* src: y's frame (b), dst: x's frame (a) */
                    src[2 * (i - k)] = con[i].sx; src[2 * (i - k) + 1] = con[i].sy;
                    dst[2 * (i - k)] = con[i].dx; dst[2 * (i - k) + 1] = con[i].dy;
                    sg[i - k] = con[i].sign;
                }
                sfj_place(src, dst, sg, e - k, &E[at], scr, keep);
                st->verdict[E[at].verdict]++;
                at++; k = e;
            }
            free(src); free(dst); free(scr); free(sg); free(keep);
        }
    }
    qsort(E, ne, sizeof *E, sfj_edge_cmp);
    st->pairs = ne;
    *edges = E; E = NULL; *nedges = ne;
    rc = 0;
done:
    free(nodes); free(con); free(E);
    st->seconds = ves_clock_sec() - t0;
    return rc;
}

/* ------------------------------------------------------------------------------------------------------- merging */

/* the root of k; every node on the way left pointing at the root, its motion composed into the root's frame (motion[x]
 * maps x's frame into par[x]'s; a root's is the identity).  -1 on no memory for a very deep path. */
static int32_t sfj_find(int32_t *par, SheetFuseMotion *mo, int32_t k)
{
    int32_t r = k, x = k, buf[128], *path = buf, *heap = NULL;
    size_t np = 0, cap = 128, i = 0;
    while (par[r] != r) r = par[r];
    while (par[x] != x && par[x] != r) {     /* x's parent is not the root: x is compressed */
        if (np == cap) {
            int32_t *t = (int32_t *)realloc(heap, 2 * cap * sizeof *t);
            if (t == NULL) { free(heap); return -1; }
            if (heap == NULL) memcpy(t, buf, np * sizeof *t);
            heap = t; path = heap; cap *= 2;
        }
        path[np++] = x;
        x = par[x];
    }
    for (i = np; i-- > 0;) {                 /* from the top: the parent already maps into the root's frame */
        const int32_t y = path[i];
        sfj_compose(&mo[par[y]], &mo[y], &mo[y]);
        par[y] = r;
    }
    free(heap);
    return r;
}

typedef struct SfjCertIndex { size_t *first; uint32_t *other; size_t n; } SfjCertIndex;   /* chart -> certified partners */

/* ---- the groups' frame occupancy (the stacking gate) ----------------------------------------------------------- */
typedef struct SfjOccSlot { int64_t ci, cj; int32_t root, used; float p[3]; } SfjOccSlot;
typedef struct SfjOcc { SfjOccSlot *slot; size_t cap, used; } SfjOcc;

static uint64_t sfj_occ_hash(int32_t root, int64_t ci, int64_t cj)
{
    uint64_t x = (uint64_t)(uint32_t)root * 0x9e3779b97f4a7c15ULL ^ (uint64_t)ci * 0xc2b2ae3d27d4eb4fULL ^ (uint64_t)cj * 0x165667b19e3779f9ULL;
    x ^= x >> 31; x *= 0xbf58476d1ce4e5b9ULL; x ^= x >> 29;
    return x;
}

static SfjOccSlot *sfj_occ_find(const SfjOcc *o, int32_t root, int64_t ci, int64_t cj)
{
    size_t h = (size_t)(sfj_occ_hash(root, ci, cj) & (o->cap - 1));
    for (;;) {
        SfjOccSlot *s = &o->slot[h];
        if (!s->used) return NULL;
        if (s->root == root && s->ci == ci && s->cj == cj) return s;
        h = (h + 1) & (o->cap - 1);
    }
}

static int sfj_occ_put(SfjOcc *o, int32_t root, int64_t ci, int64_t cj, const float *p)
{
    size_t h = 0;
    if (2 * (o->used + 1) > o->cap) {   /* load 1/2: twice the table */
        SfjOcc n;
        size_t k = 0;
        n.cap = o->cap ? 2 * o->cap : 1 << 16; n.used = 0;
        n.slot = (SfjOccSlot *)calloc(n.cap, sizeof *n.slot);
        if (n.slot == NULL) return -1;
        for (k = 0; k < o->cap; k++) {
            const SfjOccSlot *s = &o->slot[k];
            size_t g = 0;
            if (!s->used) continue;
            g = (size_t)(sfj_occ_hash(s->root, s->ci, s->cj) & (n.cap - 1));
            while (n.slot[g].used) g = (g + 1) & (n.cap - 1);
            n.slot[g] = *s; n.used++;
        }
        free(o->slot); *o = n;
    }
    h = (size_t)(sfj_occ_hash(root, ci, cj) & (o->cap - 1));
    for (;;) {
        SfjOccSlot *s = &o->slot[h];
        if (!s->used) {
            s->used = 1; s->root = root; s->ci = ci; s->cj = cj; s->p[0] = p[0]; s->p[1] = p[1]; s->p[2] = p[2];
            o->used++;
            return 0;
        }
        if (s->root == root && s->ci == ci && s->cj == cj) return 0;   /* the cell's first node stays */
        h = (h + 1) & (o->cap - 1);
    }
}

static int64_t sfj_cell(double x) { return (int64_t)floor(x / SHEET_FUSE_JOIN_OCC_PX); }

/* The close-up adoption's conflict gate for a joining group (closeup_adopt.h agree_frac): of its nodes that land on papyrus
 * the other group already holds, at least SHEET_FUSE_JOIN_AGREE_FRAC lie on it (the same papyrus shown twice), and at
 * most SHEET_FUSE_JOIN_STACK_FRAC of all its nodes do not (a fold laid over it somewhere else); fewer than
 * SHEET_FUSE_JOIN_STACK_MIN disagreeing nodes never refuse.  1 = stacked (refused). */
static int sfj_stacked(size_t landed, size_t stacked, size_t nodes)
{
    if (stacked <= (size_t)SHEET_FUSE_JOIN_STACK_MIN) return 0;
    return (double)(landed - stacked) < SHEET_FUSE_JOIN_AGREE_FRAC * (double)landed ||
           (double)stacked > SHEET_FUSE_JOIN_STACK_FRAC * (double)nodes;
}

static int sfj_cert_index(const SheetFuseCert *c, size_t nchart, SfjCertIndex *ix)
{
    size_t k = 0;
    memset(ix, 0, sizeof *ix);
    ix->first = (size_t *)calloc(nchart + 1, sizeof *ix->first);
    ix->other = (uint32_t *)malloc((2 * c->n ? 2 * c->n : 1) * sizeof *ix->other);
    if (ix->first == NULL || ix->other == NULL) return -1;
    ix->n = nchart;
    for (k = 0; k < c->n; k++) {
        const uint64_t a = c->key[k] >> 32, b = c->key[k] & 0xffffffffu;
        if (a < nchart) ix->first[a + 1]++;
        if (b < nchart) ix->first[b + 1]++;
    }
    for (k = 1; k <= nchart; k++) ix->first[k] += ix->first[k - 1];
    {
        size_t *at = (size_t *)malloc((nchart + 1) * sizeof *at);
        if (at == NULL) return -1;
        memcpy(at, ix->first, (nchart + 1) * sizeof *at);
        for (k = 0; k < c->n; k++) {
            const uint64_t a = c->key[k] >> 32, b = c->key[k] & 0xffffffffu;
            if (a < nchart && b < nchart) { ix->other[at[a]++] = (uint32_t)b; ix->other[at[b]++] = (uint32_t)a; }
        }
        free(at);
    }
    return 0;
}

int SheetFuseJoin_merge(const int32_t *ids, size_t nreg, const double *area, const SheetFuseSkin *skins,
                        SheetFuseEdge *edges, size_t nedges,
                        const SheetFuseCert *cert, const int32_t *chart_region, size_t nchart,
                        const int32_t *region_index, size_t nregion_ids, int32_t *group, SheetFuseMotion *motion,
                        SheetFuseJoinStats *st)
{
    int32_t *par = NULL, *next = NULL, *last = NULL, *rcfirst = NULL, *rcharts = NULL;
    double *garea = NULL;
    size_t *gsize = NULL, k = 0, e = 0;
    SfjCertIndex ix;
    SfjOcc occ;
    int rc = -1, have_cert = cert != NULL && cert->n > 0 && chart_region != NULL;
    (void)ids;   /* regions are addressed by index here; ids name them in the edges */
    memset(&ix, 0, sizeof ix);
    memset(&occ, 0, sizeof occ);
    par = (int32_t *)malloc((nreg ? nreg : 1) * sizeof *par);
    next = (int32_t *)malloc((nreg ? nreg : 1) * sizeof *next);
    last = (int32_t *)malloc((nreg ? nreg : 1) * sizeof *last);
    garea = (double *)malloc((nreg ? nreg : 1) * sizeof *garea);
    gsize = (size_t *)malloc((nreg ? nreg : 1) * sizeof *gsize);
    if (par == NULL || next == NULL || last == NULL || garea == NULL || gsize == NULL) goto done;
    for (k = 0; k < nreg; k++) {
        par[k] = (int32_t)k; next[k] = -1; last[k] = (int32_t)k; garea[k] = area[k]; gsize[k] = 1;
        SheetFuseMotion_identity(&motion[k]);
    }
    for (k = 0; k < nreg; k++) {   /* every region's skin at its own frame places (each its own root) */
        size_t i = 0;
        for (i = 0; i < skins[k].n; i++)
            if (sfj_occ_put(&occ, (int32_t)k, sfj_cell(skins[k].uv[2 * i]), sfj_cell(skins[k].uv[2 * i + 1]), &skins[k].pos[3 * i]) != 0)
                goto done;
        for (i = 0; i < skins[k].kn; i++)   /* (v12d) its kept layers occupy too, after its papyrus */
            if (sfj_occ_put(&occ, (int32_t)k, sfj_cell(skins[k].kuv[2 * i]), sfj_cell(skins[k].kuv[2 * i + 1]), &skins[k].kpos[3 * i]) != 0)
                goto done;
    }
    if (have_cert) {   /* region index -> its charts, and chart -> certified partners */
        rcfirst = (int32_t *)calloc(nreg + 1, sizeof *rcfirst);
        rcharts = (int32_t *)malloc((nchart ? nchart : 1) * sizeof *rcharts);
        if (rcfirst == NULL || rcharts == NULL || sfj_cert_index(cert, nchart, &ix) != 0) goto done;
        for (k = 0; k < nchart; k++) {
            const int32_t r = chart_region[k];
            if (r < 0 || (size_t)r >= nregion_ids || region_index[r] < 0) continue;
            rcfirst[region_index[r] + 1]++;
        }
        for (k = 1; k <= nreg; k++) rcfirst[k] += rcfirst[k - 1];
        {
            int32_t *at = (int32_t *)malloc((nreg + 1) * sizeof *at);
            if (at == NULL) goto done;
            memcpy(at, rcfirst, (nreg + 1) * sizeof *at);
            for (k = 0; k < nchart; k++) {
                const int32_t r = chart_region[k];
                if (r < 0 || (size_t)r >= nregion_ids || region_index[r] < 0) continue;
                rcharts[at[region_index[r]]++] = (int32_t)k;
            }
            free(at);
        }
    }
    for (e = 0; e < nedges; e++) {
        SheetFuseEdge *E = &edges[e];
        int32_t ka = 0, kb = 0, ra = 0, rb = 0;
        if (E->verdict != SHEET_FUSE_JOIN_JOINED) continue;
        if (E->a < 0 || (size_t)E->a >= nregion_ids || E->b < 0 || (size_t)E->b >= nregion_ids) continue;
        ka = region_index[E->a]; kb = region_index[E->b];
        if (ka < 0 || kb < 0) continue;
        ra = sfj_find(par, motion, ka); rb = sfj_find(par, motion, kb);
        if (ra < 0 || rb < 0) goto done;
        if (ra == rb) {   /* a loop: do the two routes into the root agree over the contacts' span (b's frame)? */
            SheetFuseMotion via;
            double worst = 0.0, h = 0.5 * E->extent;
            const double pts[5][2] = { { 0.0, 0.0 }, { -h, 0.0 }, { h, 0.0 }, { 0.0, -h }, { 0.0, h } };
            int q = 0;
            sfj_compose(&motion[ka], &E->m, &via);   /* b -> a -> root */
            for (q = 0; q < 5; q++) {
                double u1 = 0.0, v1 = 0.0, u2 = 0.0, v2 = 0.0;
                const double bu = E->cu + pts[q][0], bv = E->cv + pts[q][1];
                SheetFuseMotion_apply(&via, bu, bv, &u1, &v1);
                SheetFuseMotion_apply(&motion[kb], bu, bv, &u2, &v2);
                if (hypot(u1 - u2, v1 - v2) > worst) worst = hypot(u1 - u2, v1 - v2);
            }
            E->loop_px = worst;
            E->verdict = worst <= SHEET_FUSE_JOIN_LOOP_PX ? SHEET_FUSE_JOIN_LOOP_OK : SHEET_FUSE_JOIN_LOOP_BAD;
            continue;
        }
        if (have_cert) {   /* the certificate: no chart of one group on another layer than a chart of the other */
            const int32_t small = gsize[ra] <= gsize[rb] ? ra : rb, other = small == ra ? rb : ra;
            int32_t m = small, bad = 0;
            while (m >= 0 && !bad) {
                int32_t q = 0;
                for (q = rcfirst[m]; q < rcfirst[m + 1] && !bad; q++) {
                    const int32_t ch = rcharts[q];
                    size_t t = 0;
                    for (t = ix.first[ch]; t < ix.first[ch + 1]; t++) {
                        const int32_t r2 = chart_region[ix.other[t]];
                        int32_t k2 = 0;
                        if (r2 < 0 || (size_t)r2 >= nregion_ids || (k2 = region_index[r2]) < 0) continue;
                        if (sfj_find(par, motion, k2) == other) { bad = 1; break; }   /* -1 (no memory): never other */
                    }
                }
                m = next[m];
            }
            if (bad) { E->verdict = SHEET_FUSE_JOIN_CERTIFIED; continue; }
        }
        {   /* the smaller group into the larger: its root's frame into the other root's */
            SheetFuseMotion x, t1, ia, ib, it;
            int32_t child = 0, root = 0, m = 0;
            size_t nodes = 0, landed = 0, stacked = 0;
            if (garea[ra] >= garea[rb]) {        /* rb's frame -> b -> a -> ra: motion[ka] o E->m o motion[kb]^-1 */
                sfj_inverse(&motion[kb], &ib);
                sfj_compose(&E->m, &ib, &t1);
                sfj_compose(&motion[ka], &t1, &x);
                child = rb; root = ra;
            } else {                             /* ra's frame -> a -> b -> rb: motion[kb] o E->m^-1 o motion[ka]^-1 */
                sfj_inverse(&motion[ka], &ia);
                sfj_inverse(&E->m, &it);
                sfj_compose(&it, &ia, &t1);
                sfj_compose(&motion[kb], &t1, &x);
                child = ra; root = rb;
            }
            /* the stacking gate: the child group's nodes at their places in the root's frame */
            for (m = child; m >= 0; m = next[m]) {
                SheetFuseMotion to;
                size_t i = 0;
                if (sfj_find(par, motion, m) < 0) goto done;   /* motion[m]: m's frame -> the child's root frame */
                sfj_compose(&x, &motion[m], &to);
                for (i = 0; i < skins[m].n; i++) {
                    double u = 0.0, v = 0.0, d2 = 0.0;
                    const SfjOccSlot *s = NULL;
                    int d = 0;
                    SheetFuseMotion_apply(&to, skins[m].uv[2 * i], skins[m].uv[2 * i + 1], &u, &v);
                    nodes++;
                    s = sfj_occ_find(&occ, root, sfj_cell(u), sfj_cell(v));
                    if (s == NULL) continue;
                    landed++;
                    for (d = 0; d < 3; d++) { const double de = (double)s->p[d] - skins[m].pos[3 * i + (size_t)d]; d2 += de * de; }
                    stacked += d2 > SHEET_FUSE_JOIN_AGREE_VOX * SHEET_FUSE_JOIN_AGREE_VOX;
                }
                for (i = 0; i < skins[m].kn; i++) {   /* (v12d) its kept layers land like its papyrus (they render there too) */
                    double u = 0.0, v = 0.0, d2 = 0.0;
                    const SfjOccSlot *s = NULL;
                    int d = 0;
                    SheetFuseMotion_apply(&to, skins[m].kuv[2 * i], skins[m].kuv[2 * i + 1], &u, &v);
                    nodes++;
                    s = sfj_occ_find(&occ, root, sfj_cell(u), sfj_cell(v));
                    if (s == NULL) continue;
                    landed++;
                    for (d = 0; d < 3; d++) { const double de = (double)s->p[d] - skins[m].kpos[3 * i + (size_t)d]; d2 += de * de; }
                    stacked += d2 > SHEET_FUSE_JOIN_AGREE_VOX * SHEET_FUSE_JOIN_AGREE_VOX;
                }
            }
            E->landed = landed; E->stacked = stacked;
            if (sfj_stacked(landed, stacked, nodes)) {
                E->verdict = SHEET_FUSE_JOIN_STACKED;
                continue;
            }
            for (m = child; m >= 0; m = next[m]) {   /* accepted: the child's nodes join the root's occupancy */
                SheetFuseMotion to;
                size_t i = 0;
                sfj_compose(&x, &motion[m], &to);
                for (i = 0; i < skins[m].n; i++) {
                    double u = 0.0, v = 0.0;
                    SheetFuseMotion_apply(&to, skins[m].uv[2 * i], skins[m].uv[2 * i + 1], &u, &v);
                    if (sfj_occ_put(&occ, root, sfj_cell(u), sfj_cell(v), &skins[m].pos[3 * i]) != 0) goto done;
                }
                for (i = 0; i < skins[m].kn; i++) {   /* (v12d) */
                    double u = 0.0, v = 0.0;
                    SheetFuseMotion_apply(&to, skins[m].kuv[2 * i], skins[m].kuv[2 * i + 1], &u, &v);
                    if (sfj_occ_put(&occ, root, sfj_cell(u), sfj_cell(v), &skins[m].kpos[3 * i]) != 0) goto done;
                }
            }
            par[child] = root; motion[child] = x;
            next[last[root]] = child; last[root] = last[child];
            garea[root] += garea[child]; gsize[root] += gsize[child];
        }
    }
    for (k = 0; k < nreg; k++) {
        group[k] = sfj_find(par, motion, (int32_t)k);
        if (group[k] < 0) goto done;
    }
    st->groups = 0; st->grouped_regions = 0; st->largest_group = 0;
    for (k = 0; k < nreg; k++) {
        if (group[k] != (int32_t)k || gsize[k] < 2) continue;
        st->groups++; st->grouped_regions += gsize[k];
        if (gsize[k] > st->largest_group) st->largest_group = gsize[k];
    }
    for (k = 0; k < SHEET_FUSE_JOIN_VERDICTS; k++) st->verdict[k] = 0;
    for (e = 0; e < nedges; e++) st->verdict[edges[e].verdict]++;
    rc = 0;
done:
    free(par); free(next); free(last); free(garea); free(gsize); free(rcfirst); free(rcharts);
    free(ix.first); free(ix.other); free(occ.slot);
    return rc;
}

/* ---------------------------------------------------------------------------------------------------- selftest */

/* a skin sampled every 2 px over [u0, u1] x [v0, v1] of a cylinder (radius R, offset n), its frame = (u, v) moved by m */
static int sfj_test_skin(SheetFuseSkin *s, double R, double n, double u0, double u1, double v0, double v1,
                         const SheetFuseMotion *m, int mirror)
{
    size_t cap = 0, k = 0;
    double u = 0.0, v = 0.0;
    memset(s, 0, sizeof *s);
    for (v = v0; v <= v1; v += 2.0) for (u = u0; u <= u1; u += 2.0) cap++;
    s->pos = (float *)malloc(cap * 3 * sizeof *s->pos); s->nrm = (float *)malloc(cap * 3 * sizeof *s->nrm);
    s->tu = (float *)malloc(cap * 3 * sizeof *s->tu); s->tv = (float *)malloc(cap * 3 * sizeof *s->tv);
    s->uv = (double *)malloc(cap * 2 * sizeof *s->uv);
    if (s->pos == NULL || s->nrm == NULL || s->tu == NULL || s->tv == NULL || s->uv == NULL) return -1;
    for (v = v0; v <= v1; v += 2.0) for (u = u0; u <= u1; u += 2.0) {
        const double a = u / R, f = mirror ? -1.0 : 1.0;
        double fu = f * u, fv = v;
        s->pos[3 * k] = (float)v; s->pos[3 * k + 1] = (float)((R + n) * sin(a)); s->pos[3 * k + 2] = (float)((R + n) * cos(a));
        /* the frame's tangents: d/du of the point = (0, cos a, -sin a) (x (R+n)/R), mirrored frames reverse u */
        s->tu[3 * k] = 0.0f; s->tu[3 * k + 1] = (float)(f * cos(a) * (R + n) / R); s->tu[3 * k + 2] = (float)(-f * sin(a) * (R + n) / R);
        s->tv[3 * k] = 1.0f; s->tv[3 * k + 1] = 0.0f; s->tv[3 * k + 2] = 0.0f;
        {   /* nrm = normalize(tu x tv) */
            const double x = (double)s->tu[3 * k + 1] * s->tv[3 * k + 2] - (double)s->tu[3 * k + 2] * s->tv[3 * k + 1];
            const double y = (double)s->tu[3 * k + 2] * s->tv[3 * k] - (double)s->tu[3 * k] * s->tv[3 * k + 2];
            const double z = (double)s->tu[3 * k] * s->tv[3 * k + 1] - (double)s->tu[3 * k + 1] * s->tv[3 * k];
            const double l = sqrt(x * x + y * y + z * z);
            s->nrm[3 * k] = (float)(x / l); s->nrm[3 * k + 1] = (float)(y / l); s->nrm[3 * k + 2] = (float)(z / l);
        }
        SheetFuseMotion_apply(m, fu, fv, &s->uv[2 * k], &s->uv[2 * k + 1]);
        k++;
    }
    s->n = k;
    return 0;
}

/* the certificate readers on files in the selftest scratch: the compact form (one row a pair, min_hits applies to its
 * hits column) and the one-row-a-hit form (a pair's rows counted) */
static int sfj_cert_selftest(void)
{
    char dir[1024], path[1200];
    FILE *fp = NULL;
    SheetFuseCert c;
    int fails = 0;
    memset(&c, 0, sizeof c);
    if (ves_selftest_dir(dir, sizeof dir, "sheet_fuse_join_cert") != 0) return 1;
    snprintf(path, sizeof path, "%s/compact.csv", dir);
    fp = fopen(path, "wb");
    if (fp == NULL) return 1;
    fprintf(fp, "chart_a,chart_b,hits\n12,894,7\n894,13,8\n5,6,2\n4000000000,7,9\n");
    fclose(fp);
    if (SheetFuseCert_load(path, 3, &c) != 0 || c.n != 3) { fprintf(stderr, "  FAIL: compact certificate: %zu pairs (3)\n", c.n); fails++; }
    else if (c.key[0] != (((uint64_t)7 << 32) | 4000000000u) || c.key[1] != (((uint64_t)12 << 32) | 894u) ||
             c.key[2] != (((uint64_t)13 << 32) | 894u)) { fprintf(stderr, "  FAIL: compact certificate keys\n"); fails++; }
    SheetFuseCert_free(&c);
    snprintf(path, sizeof path, "%s/hits.csv", dir);
    fp = fopen(path, "wb");
    if (fp == NULL) return 1;
    fprintf(fp, "layer_pair,hit,chart_a,vertex_a,chart_b,face_b\n0,0,12,1,894,5\n0,1,12,2,894,6\n0,2,894,3,12,7\n1,0,5,1,6,2\n");
    fclose(fp);
    if (SheetFuseCert_load(path, 3, &c) != 0 || c.n != 1 || c.key[0] != (((uint64_t)12 << 32) | 894u)) {
        fprintf(stderr, "  FAIL: hits certificate: %zu pairs (1)\n", c.n); fails++;
    }
    SheetFuseCert_free(&c);
    /* (2026-12-01) with distances: 12/894 met 25 vox away three times (another layer); 7/8 met 3 vox away five times (the
     * same papyrus meshed twice: never certified); 9/10 twice far and twice near (two far hits: under min_hits) */
    snprintf(path, sizeof path, "%s/hits_dist.csv", dir);
    fp = fopen(path, "wb");
    if (fp == NULL) return 1;
    fprintf(fp, "layer_pair,hit,chart_a,vertex_a,chart_b,face_b,l0,l1,distance\n"
                "0,0,12,1,894,5,0.2,0.2,25\n0,1,12,2,894,6,0.2,0.2,25\n0,2,894,3,12,7,0.2,0.2,24\n"
                "1,0,7,1,8,2,0.2,0.2,3\n1,1,7,2,8,3,0.2,0.2,3\n1,2,7,3,8,4,0.2,0.2,4\n1,3,8,5,7,6,0.2,0.2,3\n1,4,8,6,7,7,0.2,0.2,3\n"
                "2,0,9,1,10,2,0.2,0.2,30\n2,1,9,2,10,3,0.2,0.2,30\n2,2,9,3,10,4,0.2,0.2,2\n2,3,10,5,9,6,0.2,0.2,2\n");
    fclose(fp);
    if (SheetFuseCert_load(path, 3, &c) != 0 || c.n != 1 || c.key[0] != (((uint64_t)12 << 32) | 894u)) {
        fprintf(stderr, "  FAIL: hits certificate with distances: %zu pairs (1: 12/894)\n", c.n); fails++;
    }
    SheetFuseCert_free(&c);
    fprintf(stderr, "  certificate readers: %s\n", fails ? "FAIL" : "ok");
    if (!fails) ves_selftest_clean(dir);
    return fails;
}

int SheetFuseJoin_selftest(void)
{
    const double R = 300.0;
    SheetFuseSkin sk[5];
    SheetFuseMotion ma, mb, mc, md, me;
    int32_t ids[5] = { 0, 1, 2, 3, 4 }, group[5];
    SheetFuseMotion motion[5];
    double area[5] = { 5.0, 4.0, 1.0, 1.0, 1.0 };
    SheetFuseEdge *E = NULL;
    size_t ne = 0, k = 0;
    SheetFuseJoinStats st;
    int fails = sfj_cert_selftest();
    /* the stacking gate on the measured cases (col27 mid window, PHerc0358 slab B outer crop, 2026-11-30) */
    if (sfj_stacked(854, 33, 3000) || !sfj_stacked(3343, 3320, 4000) || !sfj_stacked(130, 130, 900) ||
        !sfj_stacked(10000, 500, 20000) || sfj_stacked(10000, 300, 20000) || sfj_stacked(40, 16, 100)) {
        fprintf(stderr, "  FAIL: the stacking gate's decisions\n"); fails++;
    }
    memset(sk, 0, sizeof sk);
    SheetFuseMotion_identity(&ma);
    /* B: the same sheet from u 100 (a 2 vox crack past A's edge at 98) on, laid out turned 30 degrees and moved */
    mb.c = cos(0.5235987755982988); mb.s = sin(0.5235987755982988); mb.tx = 5000.0; mb.ty = -300.0;
    /* C: the next layer out (14 vox), over A's area, laid elsewhere: never a contact */
    mc.c = 1.0; mc.s = 0.0; mc.tx = 9000.0; mc.ty = 0.0;
    /* D: A's right half again but laid MIRROR-imaged: the reflected fit wins */
    md.c = 1.0; md.s = 0.0; md.tx = 13000.0; md.ty = 0.0;
    /* E: a piece continuing B, certified against A (by the caller's certificate) */
    me.c = 1.0; me.s = 0.0; me.tx = 17000.0; me.ty = 0.0;
    if (sfj_test_skin(&sk[0], R, 0.0, 0.0, 98.0, 0.0, 120.0, &ma, 0) ||
        sfj_test_skin(&sk[1], R, 0.0, 100.0, 220.0, 0.0, 120.0, &mb, 0) ||
        sfj_test_skin(&sk[2], R, 14.0, 0.0, 98.0, 0.0, 120.0, &mc, 0) ||
        sfj_test_skin(&sk[3], R, 0.0, 60.0, 98.0, 0.0, 120.0, &md, 1) ||
        sfj_test_skin(&sk[4], R, 0.0, 222.0, 300.0, 0.0, 120.0, &me, 0)) { fails++; goto out; }
    if (SheetFuseJoin_edges(sk, ids, 5, &E, &ne, &st) != 0) { fails++; goto out; }
    for (k = 0; k < ne; k++)
        fprintf(stderr, "  pair %d-%d: %zu contacts (%zu kept, %zu opposite), extent %.1f, rms %.3f (mirror %.3f): %s\n",
                E[k].a, E[k].b, E[k].contacts, E[k].kept, E[k].opposite, E[k].extent, E[k].rms, E[k].rms_mirror,
                SheetFuseJoin_verdict_name[E[k].verdict]);
    {
        int seen_ab = 0, seen_ac = 0, seen_ad = 0;
        for (k = 0; k < ne; k++) {
            if (E[k].a == 0 && E[k].b == 1) {
                double u = 0.0, v = 0.0, eu = 0.0, ev = 0.0;
                seen_ab = 1;
                if (E[k].verdict != SHEET_FUSE_JOIN_JOINED) { fprintf(stderr, "  FAIL: A-B not joined\n"); fails++; }
                /* B's frame point of sheet (150, 60) must land at A's frame (150, 60) */
                SheetFuseMotion_apply(&mb, 150.0, 60.0, &u, &v);
                SheetFuseMotion_apply(&E[k].m, u, v, &eu, &ev);
                if (hypot(eu - 150.0, ev - 60.0) > 1.0) { fprintf(stderr, "  FAIL: A-B placed %.2f px off\n", hypot(eu - 150.0, ev - 60.0)); fails++; }
            }
            if (E[k].a == 0 && E[k].b == 2) seen_ac = 1;
            if (E[k].a == 0 && E[k].b == 3) {   /* a mirror-imaged frame: its normals flip (faces) or its fit reflects */
                seen_ad = 1;
                if (E[k].verdict != SHEET_FUSE_JOIN_MIRROR && E[k].verdict != SHEET_FUSE_JOIN_FACES) {
                    fprintf(stderr, "  FAIL: A-D (mirror-imaged) %s\n", SheetFuseJoin_verdict_name[E[k].verdict]);
                    fails++;
                }
            }
        }
        if (!seen_ab) { fprintf(stderr, "  FAIL: no A-B contact\n"); fails++; }
        if (seen_ac) { fprintf(stderr, "  FAIL: a layer 14 vox out touched A\n"); fails++; }
        if (!seen_ad) { fprintf(stderr, "  FAIL: no A-D contact\n"); fails++; }
    }
    {   /* merge: E is certified against A (charts 0 = A, 1 = B, 2 = C, 3 = D, 4 = E; chart = region) */
        SheetFuseCert cert;
        uint64_t key = ((uint64_t)0 << 32) | 4u;
        int32_t chart_region[5] = { 0, 1, 2, 3, 4 }, region_index[5] = { 0, 1, 2, 3, 4 };
        cert.key = &key; cert.n = 1;
        if (SheetFuseJoin_merge(ids, 5, area, sk, E, ne, &cert, chart_region, 5, region_index, 5, group, motion, &st) != 0) {
            fails++; goto out;
        }
        fprintf(stderr, "  groups: %d %d %d %d %d; %zu groups, largest %zu\n", group[0], group[1], group[2], group[3],
                group[4], st.groups, st.largest_group);
        if (group[1] != group[0]) { fprintf(stderr, "  FAIL: B not in A's group\n"); fails++; }
        if (group[4] == group[0]) { fprintf(stderr, "  FAIL: E joined A's group despite the certificate\n"); fails++; }
        if (group[2] == group[0] || group[3] == group[0]) { fprintf(stderr, "  FAIL: C or D joined A\n"); fails++; }
        {   /* B's frame into A's (the root): sheet (150, 60) */
            double u = 0.0, v = 0.0, eu = 0.0, ev = 0.0;
            SheetFuseMotion_apply(&mb, 150.0, 60.0, &u, &v);
            SheetFuseMotion_apply(&motion[1], u, v, &eu, &ev);
            if (hypot(eu - 150.0, ev - 60.0) > 1.0) { fprintf(stderr, "  FAIL: B's group motion %.2f px off\n", hypot(eu - 150.0, ev - 60.0)); fails++; }
        }
        {   /* (v12d) B again, now carrying a KEPT layer 10 vox out over A's area (in B's frame): joined, it would lay that layer
             * over A's papyrus -- the gate refuses B as stacked */
            SheetFuseSkin T;
            memset(&T, 0, sizeof T);
            if (sfj_test_skin(&T, R, 10.0, 20.0, 80.0, 20.0, 100.0, &mb, 0) != 0) { SheetFuseSkin_free(&T); fails++; goto out; }
            sk[1].kn = T.n; sk[1].kpos = T.pos; sk[1].kuv = T.uv; T.pos = NULL; T.uv = NULL;
            SheetFuseSkin_free(&T);
            for (k = 0; k < ne; k++)   /* the pairs' verdicts as the contacts left them */
                if (E[k].verdict == SHEET_FUSE_JOIN_CERTIFIED || E[k].verdict == SHEET_FUSE_JOIN_STACKED ||
                    E[k].verdict == SHEET_FUSE_JOIN_LOOP_OK || E[k].verdict == SHEET_FUSE_JOIN_LOOP_BAD)
                    E[k].verdict = SHEET_FUSE_JOIN_JOINED;
            if (SheetFuseJoin_merge(ids, 5, area, sk, E, ne, &cert, chart_region, 5, region_index, 5, group, motion, &st) != 0) {
                fails++; goto out;
            }
            fprintf(stderr, "  kept layer over A: B %s\n", group[1] == group[0] ? "JOINED" : "refused (stacked)");
            if (group[1] == group[0]) { fprintf(stderr, "  FAIL: B joined with a kept layer laid over A's papyrus\n"); fails++; }
        }
    }
out:
    free(E);
    for (k = 0; k < 5; k++) SheetFuseSkin_free(&sk[k]);
    fprintf(stderr, "sheet_fuse_join selftest: %s (%d failures)\n", fails ? "FAIL" : "ok", fails);
    return fails;
}
