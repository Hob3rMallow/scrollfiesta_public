/* closeup_join.c -- see closeup_join.h.  The native port of output/closeup_all_10cube_20261106/join_b10.py (JOIN_MODE=3d);
 * its one difference: the groups' stacked-layer share samples every k-th union point instead of a seeded random draw. */
#include "closeup_join.h"

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../common/arena.h"
#include "../common/json_read.h"
#include "../common/kdtree.h"
#include "../common/maxflow.h"
#include "../common/mesh_bin.h"
#include "../common/tiff_io.h"
#include "../common/ves_platform.h"

#define CJ_CACHE 48                 /* close-ups loaded at once (each its data points, normals, frame and tree) */
#define CJ_BLOCK 8.0                /* the candidate prefilter's block (vox) */
#define CJ_STACK_SAMPLES 20000      /* the groups' stacked-layer test */
#define CJ_GRID_MIN_MATCH 50        /* grid nodes matched in 3-D (1 vox) to place a member on its group's canvas */

typedef struct CjRule {
    size_t min_pairs, min_overlap;
    double layer_vox, tang_vox, reach_vox, agree;
} CjRule;

typedef struct CjCloseup {
    const char *cid, *final, *segment, *seed_chart, *seed_attr;
    const char *attr;               /* NULL: <final>_surface_attr.u8; else its attributes (a consensus's cleaned copy) */
    const JsonValue *adopt;         /* the adoption audit CSVs (array of paths; may be NULL) */
    size_t npts;                    /* its data points (known after its first load) */
} CjCloseup;

typedef struct CjData {
    int idx;                        /* -1: an empty slot */
    size_t n;
    float *V, *N;                   /* [n*3] its data points (the vmesh's order) and unit vertex normals */
    double *UV;                     /* [n*2] its own frame */
    Arena_T arena;
    KDTree_T kd;
    unsigned long stamp;
} CjData;

typedef struct CjCache {
    CjData slot[CJ_CACHE];
    unsigned long clock;
    CjCloseup *cu;
} CjCache;

typedef struct CjSet {              /* sorted unique ids */
    int32_t *id;
    size_t n;
} CjSet;

typedef struct CjEdge {
    int a, b;                       /* job indices */
    size_t shared, overlap;
    double rms, layer;
    int verdict;                    /* 0 join, 1 another layer, 2 overlap */
    int merge;                      /* 0 not tried, 1 merged, 2 refused (a cross pair on another layer), 3 refused (certificate) */
} CjEdge;

static int cj_cmp_u64(const void *x, const void *y)
{
    const uint64_t a = *(const uint64_t *)x, b = *(const uint64_t *)y;
    return (a > b) - (a < b);
}

static int cj_cmp_i32(const void *x, const void *y)
{
    const int32_t a = *(const int32_t *)x, b = *(const int32_t *)y;
    return (a > b) - (a < b);
}

static uint64_t cj_pair(uint32_t a, uint32_t b)
{
    return a < b ? ((uint64_t)a << 32) | b : ((uint64_t)b << 32) | a;
}

static int cj_read_file(const char *path, uint8_t **buf, size_t *n)
{
    FILE *f = fopen(path, "rb");
    long sz = 0;
    *buf = NULL;
    *n = 0;
    if (f == NULL) return -1;
    if (fseek(f, 0, SEEK_END) != 0 || (sz = ftell(f)) < 0 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return -1; }
    *buf = (uint8_t *)malloc(sz > 0 ? (size_t)sz : 1);
    if (*buf == NULL) { fclose(f); return -1; }
    if (sz > 0 && fread(*buf, 1, (size_t)sz, f) != (size_t)sz) { free(*buf); *buf = NULL; fclose(f); return -1; }
    fclose(f);
    *n = (size_t)sz;
    return 0;
}

static void cj_json_str(FILE *f, const char *s)
{
    fputc('"', f);
    for (; s != NULL && *s; s++) {
        if (*s == '"' || *s == '\\') fputc('\\', f);
        fputc(*s, f);
    }
    fputc('"', f);
}

/* ------------------------------------------------------------------------------------------------- a close-up's data */
static void cj_free_data(CjData *d)
{
    free(d->V); free(d->N); free(d->UV);
    if (d->arena != NULL) Arena_dispose(&d->arena);
    memset(d, 0, sizeof *d);
    d->idx = -1;
}

/* Its data points (attr 1 or 3), their area-weighted vertex normals (over all its faces) and frame, and their tree. */
static int cj_load(const CjCloseup *c, CjData *d)
{
    char path[2200];
    MeshBinData m;
    uint8_t *attr = NULL;
    size_t na = 0, i = 0, n = 0, f = 0, k = 0;
    double *acc = NULL;
    int rc = -1;
    memset(&m, 0, sizeof m);
    snprintf(path, sizeof path, "%s_surface.vmesh", c->final);
    if (MeshBin_read_precise_malloc(path, &m) != 0) { fprintf(stderr, "ERROR: closeup_join: %s unreadable\n", path); return -1; }
    if (c->attr != NULL) snprintf(path, sizeof path, "%s", c->attr);
    else snprintf(path, sizeof path, "%s_surface_attr.u8", c->final);
    if (cj_read_file(path, &attr, &na) != 0 || na != m.nv || (m.uv64 == NULL && m.uv == NULL)) {
        fprintf(stderr, "ERROR: closeup_join: %s (attributes or frame)\n", c->final);
        goto done;
    }
    acc = (double *)calloc(m.nv * 3 + 1, sizeof *acc);
    if (acc == NULL) goto done;
    for (f = 0; f < m.nf; f++) {
        const int32_t *t = &m.faces[f * 3];
        double e1[3], e2[3];
        int q = 0;
        if (t[0] < 0 || t[1] < 0 || t[2] < 0 || (size_t)t[0] >= m.nv || (size_t)t[1] >= m.nv || (size_t)t[2] >= m.nv) goto done;
        /* a face on a vertex a consensus took away (attribute 0; close-ups as grown have none) is not the surface: it would
         * tip the normals beside the cut */
        if (attr[t[0]] == 0 || attr[t[1]] == 0 || attr[t[2]] == 0) continue;
        for (q = 0; q < 3; q++) {
            e1[q] = (double)m.verts[(size_t)t[1] * 3 + (size_t)q] - m.verts[(size_t)t[0] * 3 + (size_t)q];
            e2[q] = (double)m.verts[(size_t)t[2] * 3 + (size_t)q] - m.verts[(size_t)t[0] * 3 + (size_t)q];
        }
        for (q = 0; q < 3; q++) {
            const double fn[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
            int v = 0;
            for (v = 0; v < 3; v++) acc[(size_t)t[v] * 3 + (size_t)q] += fn[q];
        }
    }
    for (i = 0; i < m.nv; i++) n += attr[i] == 1 || attr[i] == 3;
    d->V = (float *)malloc((n + 1) * 3 * sizeof *d->V);
    d->N = (float *)malloc((n + 1) * 3 * sizeof *d->N);
    d->UV = (double *)malloc((n + 1) * 2 * sizeof *d->UV);
    if (d->V == NULL || d->N == NULL || d->UV == NULL) goto done;
    for (i = 0, k = 0; i < m.nv; i++) {
        double len = 0.0;
        int q = 0;
        if (!(attr[i] == 1 || attr[i] == 3)) continue;
        for (q = 0; q < 3; q++) { d->V[k * 3 + (size_t)q] = m.verts[i * 3 + (size_t)q]; len += acc[i * 3 + (size_t)q] * acc[i * 3 + (size_t)q]; }
        len = sqrt(len);
        for (q = 0; q < 3; q++) d->N[k * 3 + (size_t)q] = (float)(len > 1e-12 ? acc[i * 3 + (size_t)q] / len : 0.0);
        d->UV[k * 2] = MeshBin_uv(&m, i * 2);
        d->UV[k * 2 + 1] = MeshBin_uv(&m, i * 2 + 1);
        k++;
    }
    d->n = n;
    d->arena = Arena_new();
    if (d->arena == NULL) goto done;
    d->kd = n ? KDTree_new(d->arena, d->V, n) : NULL;
    if (n && d->kd == NULL) goto done;
    rc = 0;
done:
    free(acc);
    free(attr);
    MeshBin_dispose(&m);
    return rc;
}

/* The close-up idx, loaded or from the cache (never evicting `pin`). */
static CjData *cj_get(CjCache *c, int idx, int pin)
{
    int k = 0, victim = -1;
    unsigned long oldest = ULONG_MAX;
    for (k = 0; k < CJ_CACHE; k++)
        if (c->slot[k].idx == idx) { c->slot[k].stamp = ++c->clock; return &c->slot[k]; }
    for (k = 0; k < CJ_CACHE; k++) {
        if (c->slot[k].idx < 0) { victim = k; break; }
        if (c->slot[k].idx != pin && c->slot[k].stamp < oldest) { oldest = c->slot[k].stamp; victim = k; }
    }
    if (victim < 0) return NULL;
    cj_free_data(&c->slot[victim]);
    if (cj_load(&c->cu[idx], &c->slot[victim]) != 0) { cj_free_data(&c->slot[victim]); return NULL; }
    c->slot[victim].idx = idx;
    c->slot[victim].stamp = ++c->clock;
    c->cu[idx].npts = c->slot[victim].n;
    return &c->slot[victim];
}

/* ------------------------------------------------------------------------------------------------ the pair tests */
/* B's data points within 1 vox of A's: the count; match[i] = A's index (else -1). */
static size_t cj_shared(const CjData *A, const CjData *B, int32_t *match)
{
    long i = 0;
    size_t cnt = 0;
    if (A->kd == NULL) { for (i = 0; i < (long)B->n; i++) match[i] = -1; return 0; }
#pragma omp parallel for reduction(+:cnt) schedule(static)
    for (i = 0; i < (long)B->n; i++) {
        float d2 = 0.0f;
        const size_t j = KDTree_nearest_bounded(A->kd, &B->V[(size_t)i * 3], 1.0f, &d2);
        if (j != (size_t)-1) { match[i] = (int32_t)j; cnt++; } else match[i] = -1;
    }
    return cnt;
}

/* The least-squares rigid motion (rotation, optionally after the reflection v -> -v, then translation) taking a[i] onto
 * b[i] (2-D, n points each): its RMS; M (3x3, row-major) the motion. */
static double cj_rigid(const double *a, const double *b, size_t n, double *M)
{
    double best = INFINITY;
    int refl = 0;
    for (refl = 0; refl < 2 && n > 0; refl++) {
        const double s = refl ? -1.0 : 1.0;
        double ca[2] = {0.0, 0.0}, cb[2] = {0.0, 0.0}, sdot = 0.0, scross = 0.0, r2 = 0.0, th = 0.0, co = 0.0, si = 0.0;
        size_t i = 0;
        for (i = 0; i < n; i++) { ca[0] += a[i * 2]; ca[1] += s * a[i * 2 + 1]; cb[0] += b[i * 2]; cb[1] += b[i * 2 + 1]; }
        ca[0] /= (double)n; ca[1] /= (double)n; cb[0] /= (double)n; cb[1] /= (double)n;
        for (i = 0; i < n; i++) {
            const double ax = a[i * 2] - ca[0], ay = s * a[i * 2 + 1] - ca[1], bx = b[i * 2] - cb[0], by = b[i * 2 + 1] - cb[1];
            sdot += ax * bx + ay * by;
            scross += ax * by - ay * bx;
        }
        th = atan2(scross, sdot);
        co = cos(th);
        si = sin(th);
        for (i = 0; i < n; i++) {
            const double ax = a[i * 2] - ca[0], ay = s * a[i * 2 + 1] - ca[1];
            const double dx = co * ax - si * ay + cb[0] - b[i * 2], dy = si * ax + co * ay + cb[1] - b[i * 2 + 1];
            r2 += dx * dx + dy * dy;
        }
        r2 = sqrt(r2 / (double)n);
        if (r2 < best) {
            best = r2;
            M[0] = co; M[1] = -si * s; M[2] = cb[0] - (co * ca[0] - si * ca[1]);
            M[3] = si; M[4] = co * s;  M[5] = cb[1] - (si * ca[0] + co * ca[1]);
            M[6] = 0.0; M[7] = 0.0; M[8] = 1.0;
        }
    }
    return best;
}

/* B's data points against A's surface in 3-D (A's nearest data point within reach + tang): covered, and on A's layer. */
static void cj_layer3d(const CjData *A, const CjData *B, const CjRule *r, size_t *cov, size_t *same)
{
    const float bound = (float)((r->reach_vox + r->tang_vox) * (r->reach_vox + r->tang_vox));
    long i = 0;
    size_t c = 0, s = 0;
    *cov = *same = 0;
    if (A->kd == NULL) return;
#pragma omp parallel for reduction(+:c, s) schedule(static)
    for (i = 0; i < (long)B->n; i++) {
        const float *p = &B->V[(size_t)i * 3];
        float d2 = 0.0f;
        const size_t j = KDTree_nearest_bounded(A->kd, p, bound, &d2);
        if (j != (size_t)-1) {
            const float *q = &A->V[j * 3], *nv = &A->N[j * 3];
            const double D[3] = {(double)p[0] - q[0], (double)p[1] - q[1], (double)p[2] - q[2]};
            const double across = fabs(D[0] * nv[0] + D[1] * nv[1] + D[2] * nv[2]);
            const double dd = D[0] * D[0] + D[1] * D[1] + D[2] * D[2];
            const double along = sqrt(dd - across * across > 0.0 ? dd - across * across : 0.0);
            if (along <= r->tang_vox && across <= r->reach_vox) {
                c++;
                if (across <= r->layer_vox) s++;
            }
        }
    }
    *cov = c;
    *same = s;
}

/* ------------------------------------------------------------------------------------------------- charts, certificate */
static int cj_set_from(int32_t *ids, size_t n, CjSet *out)
{
    size_t k = 0, w = 0;
    if (n) qsort(ids, n, sizeof *ids, cj_cmp_i32);
    for (k = 0; k < n; k++) if (w == 0 || ids[k] != ids[w - 1]) ids[w++] = ids[k];
    out->id = ids;
    out->n = w;
    return 0;
}

static int cj_set_has(const CjSet *s, int32_t v)
{
    return s->n > 0 && bsearch(&v, s->id, s->n, sizeof *s->id, cj_cmp_i32) != NULL;
}

/* The CSV column index of name in a header line (-1: none). */
static int cj_csv_col(const char *header, const char *name)
{
    const char *p = header;
    const size_t ln = strlen(name);
    int col = 0;
    while (p != NULL) {
        const char *q = strchr(p, ',');
        const size_t len = q != NULL ? (size_t)(q - p) : strcspn(p, "\r\n");
        if (len == ln && strncmp(p, name, ln) == 0) return col;
        col++;
        p = q != NULL ? q + 1 : NULL;
    }
    return -1;
}

/* Field col of a CSV line, as a number (NaN when empty or missing). */
static double cj_csv_num(const char *line, int col)
{
    const char *p = line;
    int k = 0;
    for (k = 0; k < col && p != NULL; k++) { p = strchr(p, ','); if (p != NULL) p++; }
    if (p == NULL || *p == ',' || *p == '\r' || *p == '\n' || *p == 0) return NAN;
    return strtod(p, NULL);
}

/* The review charts a close-up holds whole: its seed's (seed_chart where seed_attr is 1 or 3) and the charts its passes
 * placed (adoption audits: reason 5), less those it took only in part (split_kept_faces > 0). */
static int cj_member_charts(const CjCloseup *c, CjSet *out)
{
    uint8_t *cb = NULL, *ab = NULL;
    size_t nc = 0, na = 0, k = 0, n = 0, cap = 1024, ns = 0, scap = 256;
    int32_t *ids = (int32_t *)malloc(cap * sizeof *ids), *split = (int32_t *)malloc(scap * sizeof *split);
    char *line = (char *)malloc(1 << 16);
    CjSet sp;
    int rc = -1;
    memset(out, 0, sizeof *out);
    memset(&sp, 0, sizeof sp);
    if (ids == NULL || split == NULL || line == NULL) goto done;
    if (c->seed_chart != NULL && c->seed_attr != NULL && cj_read_file(c->seed_chart, &cb, &nc) == 0 &&
        cj_read_file(c->seed_attr, &ab, &na) == 0 && nc == na * 4) {
        const int32_t *ch = (const int32_t *)(const void *)cb;
        for (k = 0; k < na; k++) {
            if (!(ab[k] == 1 || ab[k] == 3) || ch[k] < 0) continue;
            if (n == cap) { int32_t *ni = (int32_t *)realloc(ids, (cap *= 2) * sizeof *ids); if (ni == NULL) goto done; ids = ni; }
            ids[n++] = ch[k];
        }
    }
    for (k = 0; c->adopt != NULL && k < Json_array_len(c->adopt); k++) {
        const char *path = Json_as_string(Json_array_get(c->adopt, k));
        FILE *f = path != NULL ? fopen(path, "rb") : NULL;
        int cs = -1, cr = -1, ck = -1;
        if (f == NULL) continue;
        if (fgets(line, 1 << 16, f) != NULL) {
            cs = cj_csv_col(line, "source_chart");
            cr = cj_csv_col(line, "reason");
            ck = cj_csv_col(line, "split_kept_faces");
        }
        while (cs >= 0 && cr >= 0 && fgets(line, 1 << 16, f) != NULL) {
            const double reason = cj_csv_num(line, cr), src = cj_csv_num(line, cs), kept = ck >= 0 ? cj_csv_num(line, ck) : NAN;
            if (!(reason == 5.0) || !(src >= 0.0) || src > (double)INT32_MAX) continue;
            if (n == cap) { int32_t *ni = (int32_t *)realloc(ids, (cap *= 2) * sizeof *ids); if (ni == NULL) { fclose(f); goto done; } ids = ni; }
            ids[n++] = (int32_t)src;
            if (kept > 0.0) {
                if (ns == scap) { int32_t *ni = (int32_t *)realloc(split, (scap *= 2) * sizeof *split); if (ni == NULL) { fclose(f); goto done; } split = ni; }
                split[ns++] = (int32_t)src;
            }
        }
        fclose(f);
    }
    cj_set_from(split, ns, &sp);
    split = NULL;
    {
        size_t w = 0;
        for (k = 0; k < n; k++) if (!cj_set_has(&sp, ids[k])) ids[w++] = ids[k];
        cj_set_from(ids, w, out);
        ids = NULL;
    }
    rc = 0;
done:
    free(ids); free(split); free(sp.id); free(line); free(cb); free(ab);
    return rc;
}

/* The review sheet's charts (its stage6_repaired.vmesh + chart labels), for the charts a close-up holds by geometry: what
 * a consensus left of it, not what its passes once adopted (the same test as the close-up engine's certificate gate). */
typedef struct CjBase {
    float *V;                       /* [nv*3] (z, y, x) */
    size_t nch;
    size_t *ofs;                    /* chart k's vertices: vidx[ofs[k] .. ofs[k+1]) */
    uint32_t *vidx;
    int32_t *id;                    /* [nch] its chart id */
    float *box;                     /* [nch*6] lo, hi */
} CjBase;

static void cj_base_free(CjBase *b)
{
    free(b->V); free(b->ofs); free(b->vidx); free(b->id); free(b->box);
    memset(b, 0, sizeof *b);
}

static int cj_base_load(const char *vmesh, const char *chart_path, CjBase *b)
{
    MeshBinData m;
    uint8_t *cb = NULL;
    size_t nc = 0, i = 0, k = 0, nu = 0;
    int32_t *ids = NULL;
    size_t *cnt = NULL;
    int rc = -1;
    memset(b, 0, sizeof *b);
    memset(&m, 0, sizeof m);
    if (MeshBin_read_precise_malloc(vmesh, &m) != 0 || cj_read_file(chart_path, &cb, &nc) != 0 || nc != m.nv * 4) {
        fprintf(stderr, "ERROR: closeup_join: the review sheet %s / %s\n", vmesh, chart_path);
        goto done;
    }
    {
        const int32_t *ch = (const int32_t *)(const void *)cb;
        ids = (int32_t *)malloc((m.nv + 1) * sizeof *ids);
        if (ids == NULL) goto done;
        for (i = 0; i < m.nv; i++) ids[i] = ch[i];
        if (m.nv) qsort(ids, m.nv, sizeof *ids, cj_cmp_i32);
        for (i = 0; i < m.nv; i++) if (ids[i] >= 0 && (nu == 0 || ids[i] != ids[nu - 1])) ids[nu++] = ids[i];
        b->nch = nu;
        b->id = ids;
        ids = NULL;
        b->ofs = (size_t *)calloc(nu + 1, sizeof *b->ofs);
        cnt = (size_t *)calloc(nu + 1, sizeof *cnt);
        b->vidx = (uint32_t *)malloc((m.nv + 1) * sizeof *b->vidx);
        b->box = (float *)malloc((nu + 1) * 6 * sizeof *b->box);
        if (b->ofs == NULL || cnt == NULL || b->vidx == NULL || b->box == NULL || m.nv > UINT32_MAX) goto done;
        for (i = 0; i < m.nv; i++) {
            const int32_t *f = ch[i] >= 0 ? (const int32_t *)bsearch(&ch[i], b->id, nu, sizeof *b->id, cj_cmp_i32) : NULL;
            if (f != NULL) b->ofs[(size_t)(f - b->id) + 1]++;
        }
        for (k = 0; k < nu; k++) b->ofs[k + 1] += b->ofs[k];
        for (k = 0; k < nu; k++) {
            int q = 0;
            for (q = 0; q < 3; q++) { b->box[k * 6 + (size_t)q] = 1e30f; b->box[k * 6 + 3 + (size_t)q] = -1e30f; }
        }
        for (i = 0; i < m.nv; i++) {
            const int32_t *f = ch[i] >= 0 ? (const int32_t *)bsearch(&ch[i], b->id, nu, sizeof *b->id, cj_cmp_i32) : NULL;
            size_t kk = 0;
            int q = 0;
            if (f == NULL) continue;
            kk = (size_t)(f - b->id);
            b->vidx[b->ofs[kk] + cnt[kk]++] = (uint32_t)i;
            for (q = 0; q < 3; q++) {
                const float x = m.verts[i * 3 + (size_t)q];
                if (x < b->box[kk * 6 + (size_t)q]) b->box[kk * 6 + (size_t)q] = x;
                if (x > b->box[kk * 6 + 3 + (size_t)q]) b->box[kk * 6 + 3 + (size_t)q] = x;
            }
        }
    }
    b->V = m.verts;
    m.verts = NULL;
    rc = 0;
done:
    if (rc) cj_base_free(b);
    MeshBin_dispose(&m);
    free(cb); free(ids); free(cnt);
    return rc;
}

/* The charts close-up d holds: those whose sampled vertices (up to 64, evenly) lie at least half within 1.5 vox of its
 * data points. */
static int cj_member_charts_geo(const CjBase *b, const CjData *d, CjSet *out)
{
    float lo[3] = {1e30f, 1e30f, 1e30f}, hi[3] = {-1e30f, -1e30f, -1e30f};
    uint8_t *held = NULL;
    int32_t *ids = NULL;
    size_t i = 0, n = 0;
    long k = 0;
    memset(out, 0, sizeof *out);
    if (d->kd == NULL || b->nch == 0) return 0;
    for (i = 0; i < d->n; i++) {
        int q = 0;
        for (q = 0; q < 3; q++) {
            if (d->V[i * 3 + (size_t)q] < lo[q]) lo[q] = d->V[i * 3 + (size_t)q];
            if (d->V[i * 3 + (size_t)q] > hi[q]) hi[q] = d->V[i * 3 + (size_t)q];
        }
    }
    held = (uint8_t *)calloc(b->nch + 1, 1);
    ids = (int32_t *)malloc((b->nch + 1) * sizeof *ids);
    if (held == NULL || ids == NULL) { free(held); free(ids); return -1; }
#pragma omp parallel for schedule(dynamic, 64)
    for (k = 0; k < (long)b->nch; k++) {
        const float *bx = &b->box[(size_t)k * 6];
        const size_t v0 = b->ofs[k], v1 = b->ofs[k + 1], step = v1 - v0 > 64 ? (v1 - v0) / 64 : 1;
        size_t v = 0, s = 0, hit = 0;
        if (bx[3] < lo[0] - 2.0f || bx[0] > hi[0] + 2.0f || bx[4] < lo[1] - 2.0f || bx[1] > hi[1] + 2.0f ||
            bx[5] < lo[2] - 2.0f || bx[2] > hi[2] + 2.0f) continue;
        for (v = v0; v < v1; v += step) {
            float d2 = 0.0f;
            s++;
            if (KDTree_nearest_bounded(d->kd, &b->V[(size_t)b->vidx[v] * 3], 2.25f, &d2) != (size_t)-1) hit++;
        }
        held[k] = (uint8_t)(s > 0 && 2 * hit >= s);
    }
    for (i = 0; i < b->nch; i++) if (held[i]) ids[n++] = b->id[i];
    free(held);
    return cj_set_from(ids, n, out);
}

typedef struct CjCertRow {          /* one certificate row: its pair and the hits it stands for */
    uint64_t key;
    double hits;
} CjCertRow;

static int cj_cmp_cert_row(const void *x, const void *y)
{
    const uint64_t a = ((const CjCertRow *)x)->key, b = ((const CjCertRow *)y)->key;
    return (a > b) - (a < b);
}

/* The inventory's certificate: the pairs with >= min_hits hits, sorted unique (lo << 32 | hi).  Either form:
 * stage2_layer_hits.csv (chart_a, chart_b, one row per hit) or its compact form (CloseupJoin_certificate_pairs: one row
 * per pair, its hits in a "hits" column), read with the same min_hits.  beyond >= 0 counts only the hits MORE than
 * `beyond` vox apart (the "distance" column; *has_dist = 0 when the file has none -- the compact form: then every hit
 * counts). */
static int cj_load_cert_beyond(const char *path, int min_hits, double beyond, uint64_t **keys_out, size_t *nout, int *has_dist)
{
    FILE *fp = fopen(path, "rb");
    char *line = NULL;
    size_t n = 0, cap = 0, k = 0, w = 0;
    uint64_t *keys = NULL;
    CjCertRow *rows = NULL;
    int ca = -1, cb = -1, cd = -1, ch = -1, rc = -1;
    *keys_out = NULL;
    *nout = 0;
    if (has_dist != NULL) *has_dist = 0;
    if (fp == NULL) return -1;
    line = (char *)malloc(1 << 16);
    if (line == NULL || fgets(line, 1 << 16, fp) == NULL) goto done;
    ca = cj_csv_col(line, "chart_a");
    cb = cj_csv_col(line, "chart_b");
    ch = cj_csv_col(line, "hits");
    cd = beyond >= 0.0 ? cj_csv_col(line, "distance") : -1;
    if (ca < 0 || cb < 0) goto done;
    if (has_dist != NULL) *has_dist = cd >= 0;
    while (fgets(line, 1 << 16, fp) != NULL) {
        const double a = cj_csv_num(line, ca), b = cj_csv_num(line, cb), h = ch >= 0 ? cj_csv_num(line, ch) : 1.0;
        if (!(a >= 0.0) || !(b >= 0.0) || a == b || a > (double)INT32_MAX || b > (double)INT32_MAX || !(h >= 1.0)) continue;
        if (cd >= 0 && !(cj_csv_num(line, cd) > beyond)) continue;
        if (n == cap) {
            CjCertRow *nr = (CjCertRow *)realloc(rows, (cap = cap ? cap * 2 : (size_t)1 << 16) * sizeof *rows);
            if (nr == NULL) goto done;
            rows = nr;
        }
        rows[n].key = cj_pair((uint32_t)a, (uint32_t)b);
        rows[n++].hits = h;
    }
    if (n) qsort(rows, n, sizeof *rows, cj_cmp_cert_row);
    keys = (uint64_t *)malloc((n ? n : 1) * sizeof *keys);
    if (keys == NULL) goto done;
    while (k < n) {                                   /* runs of one pair: its hits (rows, or their "hits") */
        size_t run = 1;
        double hits = rows[k].hits;
        while (k + run < n && rows[k + run].key == rows[k].key) hits += rows[k + run++].hits;
        if (hits >= (double)min_hits) keys[w++] = rows[k].key;
        k += run;
    }
    *keys_out = keys;
    *nout = w;
    keys = NULL;
    rc = 0;
done:
    free(keys);
    free(rows);
    free(line);
    fclose(fp);
    return rc;
}

static int cj_load_cert(const char *path, int min_hits, uint64_t **keys_out, size_t *nout)
{
    return cj_load_cert_beyond(path, min_hits, -1.0, keys_out, nout, NULL);
}

int CloseupJoin_certificate_pairs(const char *hits_csv, int min_hits, const char *out_csv)
{
    FILE *fp = fopen(hits_csv, "rb"), *fo = NULL;
    char *line = NULL;
    size_t n = 0, cap = 0, k = 0, w = 0;
    uint64_t *keys = NULL;
    int ca = -1, cb = -1, rc = -1;
    if (fp == NULL || min_hits < 1) { if (fp) fclose(fp); return -1; }
    line = (char *)malloc(1 << 16);
    if (line == NULL || fgets(line, 1 << 16, fp) == NULL) goto done;
    ca = cj_csv_col(line, "chart_a");
    cb = cj_csv_col(line, "chart_b");
    if (ca < 0 || cb < 0) goto done;
    while (fgets(line, 1 << 16, fp) != NULL) {
        const double a = cj_csv_num(line, ca), b = cj_csv_num(line, cb);
        if (!(a >= 0.0) || !(b >= 0.0) || a == b || a > (double)INT32_MAX || b > (double)INT32_MAX) continue;
        if (n == cap) {
            uint64_t *nk = (uint64_t *)realloc(keys, (cap = cap ? cap * 2 : (size_t)1 << 20) * sizeof *keys);
            if (nk == NULL) goto done;
            keys = nk;
        }
        keys[n++] = cj_pair((uint32_t)a, (uint32_t)b);
    }
    if (n) qsort(keys, n, sizeof *keys, cj_cmp_u64);
    fo = fopen(out_csv, "w");
    if (fo == NULL) goto done;
    fprintf(fo, "chart_a,chart_b,hits\n");
    while (k < n) {
        size_t run = 1;
        while (k + run < n && keys[k + run] == keys[k]) run++;
        if ((long)run >= (long)min_hits) {
            fprintf(fo, "%u,%u,%zu\n", (unsigned)(keys[k] >> 32), (unsigned)(keys[k] & 0xffffffffu), run);
            w++;
        }
        k += run;
    }
    rc = fclose(fo) == 0 ? 0 : -1;
    fo = NULL;
    fprintf(stderr, "[closeup_join] certificate: %zu pairs with >= %d hits (of %zu hits) -> %s\n", w, min_hits, n, out_csv);
done:
    if (fo != NULL) fclose(fo);
    free(keys);
    free(line);
    fclose(fp);
    return rc;
}

static int cj_has_key(const uint64_t *keys, size_t n, uint64_t key)
{
    return n > 0 && bsearch(&key, keys, n, sizeof *keys, cj_cmp_u64) != NULL;
}

/* -------------------------------------------------------------------------------------------- a group's union, grids */
static int cj_cmp_key_idx(const void *x, const void *y)
{
    const uint64_t *a = (const uint64_t *)x, *b = (const uint64_t *)y;
    if (a[0] != b[0]) return (a[0] > b[0]) - (a[0] < b[0]);
    return (a[1] > b[1]) - (a[1] < b[1]);
}

static uint64_t cj_round_key(const float *p)
{
    const int64_t z = (int64_t)floor((double)p[0] + 0.5) + ((int64_t)1 << 20);
    const int64_t y = (int64_t)floor((double)p[1] + 0.5) + ((int64_t)1 << 20);
    const int64_t x = (int64_t)floor((double)p[2] + 0.5) + ((int64_t)1 << 20);
    return ((uint64_t)z << 42) | ((uint64_t)y << 21) | (uint64_t)x;
}

/* A group's cells (its members' data points, one per rounded voxel) and its stacked share: of every k-th cell, those with
 * another cell within 1.5 vox of a point 4..20 vox (step 2) along its normal either way. */
static int cj_union(CjCache *cache, const int *mem, size_t nm, size_t *cells, double *stacked)
{
    size_t tot = 0, k = 0, i = 0, nu = 0, step = 1;
    uint64_t *ki = NULL;
    float *U = NULL, *UN = NULL;
    Arena_T arena = NULL;
    KDTree_T kd = NULL;
    long s = 0;
    size_t hit = 0, ns = 0;
    int rc = -1;
    for (k = 0; k < nm; k++) { const CjData *d = cj_get(cache, mem[k], -1); if (d == NULL) return -1; tot += d->n; }
    ki = (uint64_t *)malloc((tot + 1) * 2 * sizeof *ki);
    U = (float *)malloc((tot + 1) * 3 * sizeof *U);
    UN = (float *)malloc((tot + 1) * 3 * sizeof *UN);
    if (ki == NULL || U == NULL || UN == NULL) goto done;
    for (k = 0, tot = 0; k < nm; k++) {
        const CjData *d = cj_get(cache, mem[k], -1);
        if (d == NULL) goto done;
        for (i = 0; i < d->n; i++, tot++) {
            ki[tot * 2] = cj_round_key(&d->V[i * 3]);
            ki[tot * 2 + 1] = tot;
            memcpy(&U[tot * 3], &d->V[i * 3], 3 * sizeof *U);
            memcpy(&UN[tot * 3], &d->N[i * 3], 3 * sizeof *UN);
        }
    }
    qsort(ki, tot, 2 * sizeof *ki, cj_cmp_key_idx);
    for (i = 0; i < tot; i++) {                        /* one cell per key: its first point in member order */
        if (i > 0 && ki[i * 2] == ki[(i - 1) * 2]) continue;
        ki[nu * 2 + 1] = ki[i * 2 + 1];
        nu++;
    }
    {
        float *P = (float *)malloc((nu + 1) * 3 * sizeof *P), *PN = (float *)malloc((nu + 1) * 3 * sizeof *PN);
        if (P == NULL || PN == NULL) { free(P); free(PN); goto done; }
        for (i = 0; i < nu; i++) {
            memcpy(&P[i * 3], &U[ki[i * 2 + 1] * 3], 3 * sizeof *P);
            memcpy(&PN[i * 3], &UN[ki[i * 2 + 1] * 3], 3 * sizeof *PN);
        }
        free(U); free(UN);
        U = P; UN = PN;
    }
    *cells = nu;
    arena = Arena_new();
    if (arena == NULL) goto done;
    kd = nu ? KDTree_new(arena, U, nu) : NULL;
    step = nu > CJ_STACK_SAMPLES ? nu / CJ_STACK_SAMPLES : 1;
    ns = nu ? (nu + step - 1) / step : 0;
#pragma omp parallel for reduction(+:hit) schedule(static)
    for (s = 0; s < (long)ns; s++) {
        const size_t q = (size_t)s * step;
        int sg = 0, found = 0;
        double o = 0.0;
        for (sg = -1; sg <= 1 && !found; sg += 2)
            for (o = 4.0; o <= 20.0 + 1e-9 && !found; o += 2.0) {
                float c[3], d2 = 0.0f;
                int t = 0;
                for (t = 0; t < 3; t++) c[t] = (float)((double)U[q * 3 + (size_t)t] + sg * o * UN[q * 3 + (size_t)t]);
                if (kd != NULL && KDTree_nearest_bounded(kd, c, 2.25f, &d2) != (size_t)-1) found = 1;
            }
        hit += (size_t)found;
    }
    *stacked = ns ? (double)hit / (double)ns : 0.0;
    rc = 0;
done:
    if (arena != NULL) Arena_dispose(&arena);
    free(ki); free(U); free(UN);
    return rc;
}

/* The share of group A's data points (every k-th, <= CJ_STACK_SAMPLES) with group B's surface 4..20 vox (step 2) along
 * their normal (a B point within 1.5 vox), both ways, the larger: the stacking a merge of the two would add. */
static int cj_cross_one(CjCache *cache, const int *ma, size_t na, const int *mb, size_t nb, double *share)
{
    size_t tot = 0, k = 0, i = 0, w = 0, step = 1, ns = 0, hit = 0;
    float *P = NULL;
    Arena_T arena = NULL;
    KDTree_T kd = NULL;
    long s = 0;
    int rc = -1;
    *share = 0.0;
    for (k = 0; k < nb; k++) { const CjData *d = cj_get(cache, mb[k], -1); if (d == NULL) return -1; tot += d->n; }
    P = (float *)malloc((tot + 1) * 3 * sizeof *P);
    if (P == NULL) return -1;
    for (k = 0, w = 0; k < nb; k++) {
        const CjData *d = cj_get(cache, mb[k], -1);
        if (d == NULL) goto done;
        memcpy(&P[w * 3], d->V, d->n * 3 * sizeof *P);
        w += d->n;
    }
    arena = Arena_new();
    if (arena == NULL || (kd = w ? KDTree_new(arena, P, w) : NULL) == NULL) { rc = w ? -1 : 0; goto done; }
    for (k = 0, tot = 0; k < na; k++) { const CjData *d = cj_get(cache, ma[k], -1); if (d == NULL) goto done; tot += d->n; }
    step = tot > CJ_STACK_SAMPLES ? tot / CJ_STACK_SAMPLES : 1;
    for (k = 0, i = 0; k < na; k++) {                  /* every step-th point of A, member by member */
        const CjData *d = cj_get(cache, ma[k], -1);
        long n0 = 0, cnt = 0;
        size_t local = 0;
        if (d == NULL) goto done;
        n0 = (long)((step - i % step) % step);           /* the first index of this member on the global stride */
        cnt = n0 < (long)d->n ? (long)((d->n - (size_t)n0 + step - 1) / step) : 0;
#pragma omp parallel for reduction(+:local) schedule(static)
        for (s = 0; s < cnt; s++) {
            const size_t q = (size_t)n0 + (size_t)s * step;
            int sg = 0, found = 0;
            double o = 0.0;
            for (sg = -1; sg <= 1 && !found; sg += 2)
                for (o = 4.0; o <= 20.0 + 1e-9 && !found; o += 2.0) {
                    float c[3], d2 = 0.0f;
                    int t = 0;
                    for (t = 0; t < 3; t++) c[t] = (float)((double)d->V[q * 3 + (size_t)t] + sg * o * d->N[q * 3 + (size_t)t]);
                    if (KDTree_nearest_bounded(kd, c, 2.25f, &d2) != (size_t)-1) found = 1;
                }
            local += (size_t)found;
        }
        hit += local;
        ns += (size_t)cnt;
        i += d->n;
    }
    *share = ns ? (double)hit / (double)ns : 0.0;
    rc = 0;
done:
    if (arena != NULL) Arena_dispose(&arena);
    free(P);
    return rc;
}

static int cj_cross_stack(CjCache *cache, const int *ma, size_t na, const int *mb, size_t nb, double *share)
{
    double ab = 0.0, ba = 0.0;
    if (cj_cross_one(cache, ma, na, mb, nb, &ab) != 0 || cj_cross_one(cache, mb, nb, ma, na, &ba) != 0) return -1;
    *share = ab > ba ? ab : ba;
    return 0;
}

typedef struct CjGrid {
    int h, w;
    float *P;                       /* [h*w*3] (x, y, z) */
    uint8_t *ok;
} CjGrid;

static void cj_grid_free(CjGrid *g) { free(g->P); free(g->ok); memset(g, 0, sizeof *g); }

static int cj_grid_load(const char *dir, CjGrid *g)
{
    Arena_T a = Arena_new();
    float *x = NULL, *y = NULL, *z = NULL;
    uint8_t *mask = NULL;
    int w = 0, h = 0, w2 = 0, h2 = 0, D = 0, rc = -1;
    char path[2200];
    size_t i = 0, n = 0;
    memset(g, 0, sizeof *g);
    if (a == NULL) return -1;
    snprintf(path, sizeof path, "%s/x.tif", dir);
    if (TiffIO_load_float2d(a, path, &x, &w, &h) != 0) goto done;
    snprintf(path, sizeof path, "%s/y.tif", dir);
    if (TiffIO_load_float2d(a, path, &y, &w2, &h2) != 0 || w2 != w || h2 != h) goto done;
    snprintf(path, sizeof path, "%s/z.tif", dir);
    if (TiffIO_load_float2d(a, path, &z, &w2, &h2) != 0 || w2 != w || h2 != h) goto done;
    snprintf(path, sizeof path, "%s/mask.tif", dir);
    if (TiffIO_load(a, path, &mask, &D, &h2, &w2) != 0 || D != 1 || w2 != w || h2 != h) goto done;
    n = (size_t)w * (size_t)h;
    g->P = (float *)malloc((n + 1) * 3 * sizeof *g->P);
    g->ok = (uint8_t *)malloc(n + 1);
    if (g->P == NULL || g->ok == NULL) goto done;
    for (i = 0; i < n; i++) {
        g->P[i * 3] = x[i]; g->P[i * 3 + 1] = y[i]; g->P[i * 3 + 2] = z[i];
        g->ok[i] = (uint8_t)(mask[i] && x[i] > -0.5f && y[i] > -0.5f && z[i] > -0.5f);
    }
    g->h = h;
    g->w = w;
    rc = 0;
done:
    if (rc) cj_grid_free(g);
    Arena_dispose(&a);
    return rc;
}

/* The rigid motion of grid `nw`'s (row, col) onto grid `kn`'s, from their nodes within 1 vox in 3-D (>= CJ_GRID_MIN_MATCH).
 * 1 = fitted (M), 0 = too few matches, -1 = error. */
static int cj_grid_fit(const CjGrid *kn, const CjGrid *nw, double *M)
{
    size_t nk = 0, i = 0, nm = 0, j = 0;
    float *pts = NULL;
    size_t *map = NULL;
    double *a = NULL, *b = NULL;
    int32_t *hit = NULL;
    Arena_T arena = NULL;
    KDTree_T kd = NULL;
    long q = 0;
    int rc = -1;
    const size_t nkn = (size_t)kn->h * (size_t)kn->w, nnw = (size_t)nw->h * (size_t)nw->w;
    for (i = 0; i < nkn; i++) nk += kn->ok[i];
    if (nk == 0) return 0;
    pts = (float *)malloc(nk * 3 * sizeof *pts);
    map = (size_t *)malloc(nk * sizeof *map);
    hit = (int32_t *)malloc((nnw + 1) * sizeof *hit);
    if (pts == NULL || map == NULL || hit == NULL) goto done;
    for (i = 0, nk = 0; i < nkn; i++) if (kn->ok[i]) { memcpy(&pts[nk * 3], &kn->P[i * 3], 3 * sizeof *pts); map[nk++] = i; }
    arena = Arena_new();
    if (arena == NULL || (kd = KDTree_new(arena, pts, nk)) == NULL) goto done;
#pragma omp parallel for schedule(static)
    for (q = 0; q < (long)nnw; q++) {
        float d2 = 0.0f;
        size_t t = (size_t)-1;
        if (nw->ok[q]) t = KDTree_nearest_bounded(kd, &nw->P[(size_t)q * 3], 1.0f, &d2);
        hit[q] = t == (size_t)-1 ? -1 : (int32_t)t;
    }
    for (i = 0; i < nnw; i++) nm += hit[i] >= 0;
    if (nm < CJ_GRID_MIN_MATCH) { rc = 0; goto done; }
    a = (double *)malloc(nm * 2 * sizeof *a);
    b = (double *)malloc(nm * 2 * sizeof *b);
    if (a == NULL || b == NULL) goto done;
    for (i = 0, j = 0; i < nnw; i++) {
        size_t kk = 0;
        if (hit[i] < 0) continue;
        kk = map[hit[i]];
        a[j * 2] = (double)(i / (size_t)nw->w); a[j * 2 + 1] = (double)(i % (size_t)nw->w);
        b[j * 2] = (double)(kk / (size_t)kn->w); b[j * 2 + 1] = (double)(kk % (size_t)kn->w);
        j++;
    }
    (void)cj_rigid(a, b, nm, M);
    rc = 1;
done:
    if (arena != NULL) Arena_dispose(&arena);
    free(pts); free(map); free(hit); free(a); free(b);
    return rc;
}

static void cj_mul3(const double *A, const double *B, double *C)
{
    int r = 0, c = 0, k = 0;
    for (r = 0; r < 3; r++)
        for (c = 0; c < 3; c++) {
            double s = 0.0;
            for (k = 0; k < 3; k++) s += A[r * 3 + k] * B[k * 3 + c];
            C[r * 3 + c] = s;
        }
}

/* stitch/stitch_g<k>.json: the members placed on one canvas along the group's joins (by shared points), as
 * join_b10.py's write_stitch_job. */
static int cj_stitch_job(const char *out, int gk, const CjCloseup *cu, const int *mem, size_t nm, const CjEdge *edges,
                         const size_t *gedges, size_t nge)
{
    CjGrid *G = (CjGrid *)calloc(nm, sizeof *G);
    double *T = (double *)calloc(nm * 9, sizeof *T);
    uint8_t *have = (uint8_t *)calloc(nm, 1);
    double lo[2] = {INFINITY, INFINITY}, hi[2] = {-INFINITY, -INFINITY}, shift[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    char path[2300];
    size_t k = 0, e = 0;
    int changed = 1, rc = -1;
    FILE *f = NULL;
    if (G == NULL || T == NULL || have == NULL) goto done;
    for (k = 0; k < nm; k++)
        if (cj_grid_load(cu[mem[k]].segment, &G[k]) != 0) { fprintf(stderr, "ERROR: closeup_join: %s grid\n", cu[mem[k]].segment); goto done; }
    T[0] = T[4] = T[8] = 1.0;
    have[0] = 1;
    while (changed) {
        changed = 0;
        for (e = 0; e < nge; e++) {
            const CjEdge *ed = &edges[gedges[e]];
            size_t ia = nm, ib = nm, kn = 0, nw = 0;
            double M[9], TT[9];
            int fit = 0;
            for (k = 0; k < nm; k++) { if (mem[k] == ed->a) ia = k; if (mem[k] == ed->b) ib = k; }
            if (ia == nm || ib == nm || have[ia] == have[ib]) continue;
            kn = have[ia] ? ia : ib;
            nw = have[ia] ? ib : ia;
            fit = cj_grid_fit(&G[kn], &G[nw], M);
            if (fit < 0) goto done;
            if (fit == 0) continue;
            cj_mul3(&T[kn * 9], M, TT);
            memcpy(&T[nw * 9], TT, sizeof TT);
            have[nw] = 1;
            changed = 1;
        }
    }
    for (k = 0; k < nm; k++) {
        int c = 0;
        if (!have[k]) continue;
        for (c = 0; c < 4; c++) {
            const double r = (c & 1) ? (double)G[k].h : 0.0, w = (c & 2) ? (double)G[k].w : 0.0;
            const double cr = T[k * 9] * r + T[k * 9 + 1] * w + T[k * 9 + 2], cc = T[k * 9 + 3] * r + T[k * 9 + 4] * w + T[k * 9 + 5];
            lo[0] = fmin(lo[0], cr); lo[1] = fmin(lo[1], cc); hi[0] = fmax(hi[0], cr); hi[1] = fmax(hi[1], cc);
        }
    }
    lo[0] = floor(lo[0]) - 2.0; lo[1] = floor(lo[1]) - 2.0; hi[0] = ceil(hi[0]) + 2.0; hi[1] = ceil(hi[1]) + 2.0;
    shift[2] = -lo[0];
    shift[5] = -lo[1];
    snprintf(path, sizeof path, "%s/stitch", out);
    (void)ves_mkdir(path);
    snprintf(path, sizeof path, "%s/stitch/stitch_g%d.json", out, gk);
    f = fopen(path, "w");
    if (f == NULL) goto done;
    fprintf(f, "{\n \"schema\": \"closeup-stitch-v1\",\n \"canvas\": [%d, %d],\n \"seam_scale\": 10,\n \"max_labels\": 32,\n"
               " \"keep_raw\": true,\n \"members\": [", (int)(hi[0] - lo[0] + 1.0), (int)(hi[1] - lo[1] + 1.0));
    for (k = 0, e = 0; k < nm; k++) {
        double C[9];
        int r = 0;
        if (!have[k]) continue;
        cj_mul3(shift, &T[k * 9], C);
        fprintf(f, "%s\n  {\"cid\": ", e++ ? "," : "");
        cj_json_str(f, cu[mem[k]].cid);
        fprintf(f, ", \"tifxyz\": ");
        cj_json_str(f, cu[mem[k]].segment);
        fprintf(f, ", \"grid_to_canvas\": [");
        for (r = 0; r < 3; r++)
            fprintf(f, "%s[%.17g, %.17g, %.17g]", r ? ", " : "", C[r * 3], C[r * 3 + 1], C[r * 3 + 2]);
        fprintf(f, "]}");
    }
    fprintf(f, "\n ],\n \"out\": ");
    snprintf(path, sizeof path, "%s/stitch/g%d", out, gk);
    cj_json_str(f, path);
    fprintf(f, "\n}\n");
    rc = fclose(f) == 0 ? 0 : -1;
done:
    for (k = 0; G != NULL && k < nm; k++) cj_grid_free(&G[k]);
    free(G); free(T); free(have);
    return rc;
}

/* --------------------------------------------------------------------------------------------------------- the run */
static const CjCloseup *g_sort_cu;
static int cj_cmp_cid(const void *x, const void *y)
{
    return strcmp(g_sort_cu[*(const int *)x].cid, g_sort_cu[*(const int *)y].cid);
}

typedef struct CjGroup {
    int *mem;
    size_t n, cap;
    CjSet ch;
    size_t pts;
    int first;                      /* its earliest close-up (sorted-id position): the tie order */
    int alive;
} CjGroup;

static const CjGroup *g_sort_groups;
static int cj_cmp_group(const void *x, const void *y)
{
    const CjGroup *a = &g_sort_groups[*(const int *)x], *b = &g_sort_groups[*(const int *)y];
    if (a->pts != b->pts) return a->pts > b->pts ? -1 : 1;
    return (a->first > b->first) - (a->first < b->first);
}

static const CjCloseup *g_sort_mem;
static int cj_cmp_mem(const void *x, const void *y)
{
    const size_t a = g_sort_mem[*(const int *)x].npts, b = g_sort_mem[*(const int *)y].npts;
    return (a < b) - (a > b);
}

static int cj_set_union(CjSet *a, const CjSet *b)
{
    int32_t *ids = (int32_t *)malloc((a->n + b->n + 1) * sizeof *ids);
    if (ids == NULL) return -1;
    memcpy(ids, a->id, a->n * sizeof *ids);
    memcpy(ids + a->n, b->id, b->n * sizeof *ids);
    free(a->id);
    return cj_set_from(ids, a->n + b->n, a);
}

int CloseupJoin_run(const char *job_path, CloseupJoinStats *st)
{
    Arena_T a = Arena_new();
    const JsonValue *j = NULL, *jc = NULL, *jr = NULL;
    const char *err = NULL, *out = NULL, *cert_path = NULL;
    CjCloseup *cu = NULL;
    CjCache *cache = NULL;
    CjRule R;
    CjEdge *edges = NULL;
    CjGroup *grp = NULL;
    int *ord = NULL, *pos = NULL, *owner = NULL, *gorder = NULL, min_hits = 3;
    uint8_t *cand = NULL;
    uint64_t *bad = NULL, *cert = NULL;
    size_t nc = 0, k = 0, ne = 0, ecap = 0, nbad = 0, ncert = 0, refused_cross = 0, refused_cert = 0, ng = 0, refused_stack = 0;
    double stack_max = -1.0;        /* "stack_gate" >= 0: the merges' test is the union's stacking, not the chart certificate */
    char path[2300];
    FILE *f = NULL;
    int rc = -1;
    CloseupJoinStats s;
    memset(&s, 0, sizeof s);
    if (a == NULL) return -1;
    j = Json_parse_file(a, job_path, &err);
    if (j == NULL) { fprintf(stderr, "ERROR: closeup_join: %s: %s\n", job_path, err ? err : "unreadable"); goto done; }
    jc = Json_object_get(j, "closeups");
    out = Json_as_string(Json_object_get(j, "out"));
    cert_path = Json_as_string(Json_object_get(j, "certificate"));
    min_hits = (int)Json_member_long(j, "min_hits", 3);
    jr = Json_object_get(j, "rule");
    R.min_pairs = (size_t)Json_member_long(jr, "min_pairs", 200);
    R.min_overlap = (size_t)Json_member_long(jr, "min_overlap", 500);
    R.layer_vox = Json_member_double(jr, "layer_vox", 3.0);
    R.tang_vox = Json_member_double(jr, "tang_vox", 2.0);
    R.reach_vox = Json_member_double(jr, "reach_vox", 25.0);
    R.agree = Json_member_double(jr, "agree", 0.97);
    stack_max = Json_member_double(j, "stack_gate", -1.0);
    nc = Json_array_len(jc);
    if (jc == NULL || nc == 0 || out == NULL || nc > 65535 || min_hits < 1 || !(R.agree > 0.0 && R.agree <= 1.0)) {
        fprintf(stderr, "ERROR: closeup_join: the job needs closeups, out (and a sane rule)\n");
        goto done;
    }
    (void)ves_mkdir(out);
    cu = (CjCloseup *)calloc(nc, sizeof *cu);
    cache = (CjCache *)calloc(1, sizeof *cache);
    ord = (int *)malloc(nc * sizeof *ord);
    pos = (int *)malloc(nc * sizeof *pos);
    owner = (int *)malloc(nc * sizeof *owner);
    cand = (uint8_t *)calloc((nc * nc + 7) / 8 + 1, 1);
    grp = (CjGroup *)calloc(nc, sizeof *grp);
    gorder = (int *)malloc(nc * sizeof *gorder);
    if (cu == NULL || cache == NULL || ord == NULL || pos == NULL || owner == NULL || cand == NULL || grp == NULL || gorder == NULL)
        goto done;
    for (k = 0; k < CJ_CACHE; k++) cache->slot[k].idx = -1;
    cache->cu = cu;
    for (k = 0; k < nc; k++) {
        const JsonValue *e = Json_array_get(jc, k);
        cu[k].cid = Json_as_string(Json_object_get(e, "cid"));
        cu[k].final = Json_as_string(Json_object_get(e, "final"));
        cu[k].segment = Json_as_string(Json_object_get(e, "segment"));
        cu[k].seed_chart = Json_as_string(Json_object_get(e, "seed_chart"));
        cu[k].seed_attr = Json_as_string(Json_object_get(e, "seed_attr"));
        cu[k].attr = Json_as_string(Json_object_get(e, "attr"));
        cu[k].adopt = Json_object_get(e, "adopt_csvs");
        if (cu[k].cid == NULL || cu[k].final == NULL || cu[k].segment == NULL) {
            fprintf(stderr, "ERROR: closeup_join: close-up %zu needs cid, final, segment\n", k);
            goto done;
        }
        ord[k] = (int)k;
    }
    g_sort_cu = cu;
    qsort(ord, nc, sizeof *ord, cj_cmp_cid);           /* join_b10.py's order: the close-ups sorted by id */
    for (k = 0; k < nc; k++) pos[ord[k]] = (int)k;
    s.closeups = nc;
    /* the candidates: close-ups sharing an occupied 8-vox block */
    {
        uint64_t *bl = NULL;                             /* (block key, sorted position) */
        size_t nb = 0, bcap = 0;
        for (k = 0; k < nc; k++) {
            const CjData *d = cj_get(cache, ord[k], -1);
            uint64_t *keys = NULL;
            size_t i = 0, nk = 0, u = 0;
            if (d == NULL) goto done;
            keys = (uint64_t *)malloc((d->n * 2 + 1) * sizeof *keys);
            if (keys == NULL) goto done;
            for (i = 0; i < d->n; i++) {
                int sg = 0;
                for (sg = -1; sg <= 1; sg += 2) {
                    const double z = d->V[i * 3] + sg, y = d->V[i * 3 + 1] + sg, x = d->V[i * 3 + 2] + sg;
                    const int64_t bz = (int64_t)floor(z / CJ_BLOCK) + ((int64_t)1 << 20);
                    const int64_t by = (int64_t)floor(y / CJ_BLOCK) + ((int64_t)1 << 20);
                    const int64_t bx = (int64_t)floor(x / CJ_BLOCK) + ((int64_t)1 << 20);
                    keys[nk++] = ((uint64_t)bz << 42) | ((uint64_t)by << 21) | (uint64_t)bx;
                }
            }
            if (nk) qsort(keys, nk, sizeof *keys, cj_cmp_u64);
            for (i = 0; i < nk; i++) {
                if (i > 0 && keys[i] == keys[i - 1]) continue;
                if (nb + 1 >= bcap) {
                    uint64_t *nbl = (uint64_t *)realloc(bl, (bcap = bcap ? bcap * 2 : (size_t)1 << 20) * 2 * sizeof *bl);
                    if (nbl == NULL) { free(keys); free(bl); goto done; }
                    bl = nbl;
                }
                bl[nb * 2] = keys[i];
                bl[nb * 2 + 1] = k;
                nb++;
                u++;
            }
            free(keys);
        }
        if (nb) qsort(bl, nb, 2 * sizeof *bl, cj_cmp_key_idx);
        for (k = 0; k < nb;) {
            size_t run = 1, x = 0, y = 0;
            while (k + run < nb && bl[(k + run) * 2] == bl[k * 2]) run++;
            for (x = 0; x < run; x++)
                for (y = x + 1; y < run; y++) {
                    const size_t p = (size_t)bl[(k + x) * 2 + 1], q = (size_t)bl[(k + y) * 2 + 1];
                    const size_t lo2 = p < q ? p : q, hi2 = p < q ? q : p, bit = lo2 * nc + hi2;
                    cand[bit / 8] |= (uint8_t)(1u << (bit % 8));
                }
            k += run;
        }
        free(bl);
    }
    /* the pair tests */
    fprintf(stderr, "[closeup_join] %zu close-ups; testing the candidate pairs\n", nc);
    for (k = 0; k < nc; k++) {
        size_t l = 0;
        for (l = k + 1; l < nc; l++) {
            const size_t bit = k * nc + l;
            const CjData *A = NULL, *B = NULL;
            int32_t *match = NULL;
            size_t sh = 0, i = 0, w = 0, cab = 0, sab = 0, cba = 0, sba = 0;
            double *ua = NULL, *ub = NULL, M[9];
            CjEdge e;
            if (!(cand[bit / 8] & (1u << (bit % 8)))) continue;
            s.candidates++;
            A = cj_get(cache, ord[k], -1);
            B = A != NULL ? cj_get(cache, ord[l], ord[k]) : NULL;
            if (A == NULL || B == NULL) goto done;
            match = (int32_t *)malloc((B->n + 1) * sizeof *match);
            if (match == NULL) goto done;
            sh = cj_shared(A, B, match);
            if (sh < R.min_pairs) { free(match); continue; }
            ua = (double *)malloc(sh * 2 * sizeof *ua);
            ub = (double *)malloc(sh * 2 * sizeof *ub);
            if (ua == NULL || ub == NULL) { free(match); free(ua); free(ub); goto done; }
            for (i = 0, w = 0; i < B->n; i++) {
                if (match[i] < 0) continue;
                ua[w * 2] = B->UV[i * 2]; ua[w * 2 + 1] = B->UV[i * 2 + 1];
                ub[w * 2] = A->UV[(size_t)match[i] * 2]; ub[w * 2 + 1] = A->UV[(size_t)match[i] * 2 + 1];
                w++;
            }
            memset(&e, 0, sizeof e);
            e.rms = cj_rigid(ua, ub, w, M);
            free(match); free(ua); free(ub);
            cj_layer3d(A, B, &R, &cab, &sab);
            cj_layer3d(B, A, &R, &cba, &sba);
            e.a = ord[k];
            e.b = ord[l];
            e.shared = sh;
            e.overlap = cab < cba ? cab : cba;
            e.layer = fmin((double)sab / (double)(cab ? cab : 1), (double)sba / (double)(cba ? cba : 1));
            e.verdict = e.overlap >= R.min_overlap && e.layer >= R.agree ? 0 : e.overlap < R.min_overlap ? 2 : 1;
            if (ne == ecap) {
                CjEdge *nd = (CjEdge *)realloc(edges, (ecap = ecap ? ecap * 2 : 1024) * sizeof *edges);
                if (nd == NULL) goto done;
                edges = nd;
            }
            edges[ne++] = e;
            if (ne % 200 == 0) fprintf(stderr, "  %zu pairs share papyrus\n", ne);
        }
    }
    s.sharing = ne;
    /* the groups: greedy by shared points; never across a pair on another layer, nor across the certificate */
    for (k = 0; k < ne; k++)
        if (edges[k].verdict == 1) {
            if (nbad % 1024 == 0) { uint64_t *nb2 = (uint64_t *)realloc(bad, (nbad + 1024) * sizeof *bad); if (nb2 == NULL) goto done; bad = nb2; }
            bad[nbad++] = cj_pair((uint32_t)edges[k].a, (uint32_t)edges[k].b);
        }
    if (nbad) qsort(bad, nbad, sizeof *bad, cj_cmp_u64);
    if (cert_path != NULL && cj_load_cert(cert_path, min_hits, &cert, &ncert) != 0) {
        fprintf(stderr, "ERROR: closeup_join: the certificate %s\n", cert_path);
        goto done;
    }
    for (k = 0; k < nc; k++) {
        grp[k].mem = (int *)malloc(4 * sizeof(int));
        if (grp[k].mem == NULL) goto done;
        grp[k].mem[0] = (int)k;
        grp[k].n = 1;
        grp[k].cap = 4;
        grp[k].alive = 1;
        grp[k].first = pos[k];
        owner[k] = (int)k;
    }
    {
        size_t *jidx = (size_t *)malloc((ne + 1) * sizeof *jidx), nj = 0, x = 0;
        uint8_t *charted = (uint8_t *)calloc(nc, 1);
        if (jidx == NULL || charted == NULL) { free(jidx); free(charted); goto done; }
        for (k = 0; k < ne; k++) if (edges[k].verdict == 0) jidx[nj++] = k;
        for (x = 1; x < nj; x++) {                       /* by shared points, high first (stable) */
            const size_t v = jidx[x];
            size_t y = x;
            while (y > 0 && edges[jidx[y - 1]].shared < edges[v].shared) { jidx[y] = jidx[y - 1]; y--; }
            jidx[y] = v;
        }
        s.joins = nj;
        {   /* the joined close-ups' charts: by geometry over the review sheet ("charts"), else their records */
            const JsonValue *jch = Json_object_get(j, "charts");
            const char *bv = Json_as_string(Json_object_get(jch, "vmesh")), *bc = Json_as_string(Json_object_get(jch, "chart"));
            CjBase base;
            int geo = jch != NULL;
            memset(&base, 0, sizeof base);
            if (geo && (bv == NULL || bc == NULL || cj_base_load(bv, bc, &base) != 0)) { free(jidx); free(charted); goto done; }
            for (x = 0; x < nj; x++) {
                int c2[2] = {edges[jidx[x]].a, edges[jidx[x]].b}, q = 0;
                for (q = 0; q < 2; q++)
                    if (!charted[c2[q]]) {
                        const CjData *dd = geo ? cj_get(cache, c2[q], -1) : NULL;
                        if ((geo && (dd == NULL || cj_member_charts_geo(&base, dd, &grp[c2[q]].ch) != 0)) ||
                            (!geo && cj_member_charts(&cu[c2[q]], &grp[c2[q]].ch) != 0)) {
                            cj_base_free(&base); free(jidx); free(charted); goto done;
                        }
                        charted[c2[q]] = 1;
                    }
            }
            if (geo) fprintf(stderr, "[closeup_join] member charts by geometry over %zu review charts\n", base.nch);
            cj_base_free(&base);
        }
        free(charted);
        for (x = 0; x < nj; x++) {
            CjEdge *e = &edges[jidx[x]];
            int ga = owner[e->a], gb = owner[e->b], clash = 0;
            size_t p = 0, q = 0;
            if (ga == gb) continue;
            for (p = 0; p < grp[ga].n && !clash; p++)
                for (q = 0; q < grp[gb].n && !clash; q++)
                    clash = cj_has_key(bad, nbad, cj_pair((uint32_t)grp[ga].mem[p], (uint32_t)grp[gb].mem[q]));
            if (clash) { e->merge = 2; refused_cross++; continue; }
            if (stack_max >= 0.0) {                      /* the direct test ("stack_gate"): would the union stack two layers? */
                double cs = 0.0;
                if (cj_cross_stack(cache, grp[ga].mem, grp[ga].n, grp[gb].mem, grp[gb].n, &cs) != 0) { free(jidx); goto done; }
                if (cs > stack_max) { e->merge = 4; refused_stack++; continue; }
            } else if (ncert) {                          /* a certified pair, one chart only in each group */
                const CjSet *sm = grp[ga].ch.n <= grp[gb].ch.n ? &grp[ga].ch : &grp[gb].ch;
                const CjSet *lg = sm == &grp[ga].ch ? &grp[gb].ch : &grp[ga].ch;
                for (p = 0; p < sm->n && !clash; p++) {
                    if (cj_set_has(lg, sm->id[p])) continue;
                    for (q = 0; q < lg->n && !clash; q++)
                        if (!cj_set_has(sm, lg->id[q]))
                            clash = cj_has_key(cert, ncert, cj_pair((uint32_t)sm->id[p], (uint32_t)lg->id[q]));
                }
                if (clash) { e->merge = 3; refused_cert++; continue; }
            }
            if (grp[ga].n < grp[gb].n) { const int t = ga; ga = gb; gb = t; }
            if (grp[ga].n + grp[gb].n > grp[ga].cap) {
                int *nm2 = (int *)realloc(grp[ga].mem, (grp[ga].n + grp[gb].n) * 2 * sizeof(int));
                if (nm2 == NULL) { free(jidx); goto done; }
                grp[ga].mem = nm2;
                grp[ga].cap = (grp[ga].n + grp[gb].n) * 2;
            }
            for (p = 0; p < grp[gb].n; p++) { grp[ga].mem[grp[ga].n++] = grp[gb].mem[p]; owner[grp[gb].mem[p]] = ga; }
            if (cj_set_union(&grp[ga].ch, &grp[gb].ch) != 0) { free(jidx); goto done; }
            if (grp[gb].first < grp[ga].first) grp[ga].first = grp[gb].first;
            grp[gb].alive = 0;
            grp[gb].n = 0;
            e->merge = 1;
        }
        free(jidx);
    }
    s.refused_layer = refused_cross;
    s.refused_certified = refused_cert;
    /* the groups, largest first; their members, largest first */
    for (k = 0; k < nc; k++) {
        size_t p = 0;
        if (!grp[k].alive) continue;
        for (p = 0; p < grp[k].n; p++) {
            if (cu[grp[k].mem[p]].npts == 0 && cj_get(cache, grp[k].mem[p], -1) == NULL) goto done;
            grp[k].pts += cu[grp[k].mem[p]].npts;
        }
        g_sort_mem = cu;
        qsort(grp[k].mem, grp[k].n, sizeof(int), cj_cmp_mem);
        gorder[ng++] = (int)k;
    }
    g_sort_groups = grp;
    qsort(gorder, ng, sizeof *gorder, cj_cmp_group);
    snprintf(path, sizeof path, "%s/join_b10.json", out);
    f = fopen(path, "w");
    if (f == NULL) goto done;
    fprintf(f, "{\n \"engine\": \"closeup_join (native)\",\n \"rule\": {\"mode\": \"3d\", \"tang_vox\": %.6g, \"reach_vox\": %.6g, "
               "\"min_pairs\": %zu, \"layer_vox\": %.6g, \"agree\": %.6g, \"min_overlap\": %zu, \"min_hits\": %d},\n \"edges\": [",
            R.tang_vox, R.reach_vox, R.min_pairs, R.layer_vox, R.agree, R.min_overlap, min_hits);
    for (k = 0; k < ne; k++) {
        static const char *const verdict[3] = {"join", "no: another layer", "no: overlap"};
        static const char *const merge[5] = {NULL, "merged", "refused: a cross pair overlaps on another layer",
                                             "refused: certified layer pair across the groups",
                                             "refused: the union would stack two layers"};
        fprintf(f, "%s\n  {\"a\": ", k ? "," : "");
        cj_json_str(f, cu[edges[k].a].cid);
        fprintf(f, ", \"b\": ");
        cj_json_str(f, cu[edges[k].b].cid);
        fprintf(f, ", \"shared\": %zu, \"rms\": %.3f, \"overlap\": %zu, \"layer\": %.4f, \"verdict\": \"%s\"", edges[k].shared,
                edges[k].rms, edges[k].overlap, edges[k].layer, verdict[edges[k].verdict]);
        if (edges[k].merge) fprintf(f, ", \"group_merge\": \"%s\"", merge[edges[k].merge]);
        fprintf(f, "}");
    }
    fprintf(f, "\n ],\n \"groups\": [");
    for (k = 0; k < ng; k++) {
        const CjGroup *g = &grp[gorder[k]];
        size_t p = 0, cells = g->pts;
        double stacked = 0.0;
        if (g->n > 1) {
            size_t *gedges = (size_t *)malloc((ne + 1) * sizeof *gedges), nge = 0, e = 0;
            if (gedges == NULL) goto done;
            for (e = 0; e < ne; e++) {
                int ina = 0, inb = 0;
                if (edges[e].verdict != 0) continue;
                for (p = 0; p < g->n; p++) { ina |= g->mem[p] == edges[e].a; inb |= g->mem[p] == edges[e].b; }
                if (ina && inb) gedges[nge++] = e;
            }
            for (e = 1; e < nge; e++) {                  /* the tree's order: shared points, high first */
                const size_t v = gedges[e];
                size_t y = e;
                while (y > 0 && edges[gedges[y - 1]].shared < edges[v].shared) { gedges[y] = gedges[y - 1]; y--; }
                gedges[y] = v;
            }
            if (cj_union(cache, g->mem, g->n, &cells, &stacked) != 0 ||
                cj_stitch_job(out, (int)k, cu, g->mem, g->n, edges, gedges, nge) != 0) { free(gedges); goto done; }
            free(gedges);
            s.groups_multi++;
        }
        fprintf(f, "%s\n  {\"group\": %zu, \"closeups\": %zu, \"cells\": %zu, \"members\": [", k ? "," : "", k, g->n, cells);
        for (p = 0; p < g->n; p++) { fprintf(f, "%s", p ? ", " : ""); cj_json_str(f, cu[g->mem[p]].cid); }
        fprintf(f, "]");
        if (g->n > 1) {
            fprintf(f, ", \"stacked\": %.6f, \"stitch_job\": ", stacked);
            snprintf(path, sizeof path, "%s/stitch/stitch_g%zu.json", out, k);
            cj_json_str(f, path);
        }
        fprintf(f, "}");
    }
    fprintf(f, "\n ],\n \"refused_merges\": %zu,\n \"refused_certified\": %zu,\n \"refused_stacked\": %zu,\n \"stack_gate\": %.6g\n}\n",
            refused_cross, refused_cert, refused_stack, stack_max);
    if (fclose(f) != 0) { f = NULL; goto done; }
    f = NULL;
    fprintf(stderr, "[closeup_join] %zu candidate pairs, %zu share papyrus, %zu joins; merges refused: %zu (a cross pair on "
                    "another layer), %zu (certificate), %zu (the union would stack); %zu groups, %zu of >= 2 close-ups\n",
            s.candidates, s.sharing, s.joins, refused_cross, refused_cert, refused_stack, ng, s.groups_multi);
    rc = 0;
done:
    if (f != NULL) fclose(f);
    for (k = 0; cache != NULL && k < CJ_CACHE; k++) if (cache->slot[k].idx >= 0 || cache->slot[k].V != NULL) cj_free_data(&cache->slot[k]);
    for (k = 0; grp != NULL && k < nc; k++) { free(grp[k].mem); free(grp[k].ch.id); }
    free(cu); free(cache); free(edges); free(grp); free(ord); free(pos); free(owner); free(gorder); free(cand); free(bad); free(cert);
    if (st != NULL) *st = s;
    Arena_dispose(&a);
    return rc;
}

/* ------------------------------------------------------------------------------------------------------------ consensus */
/* Voter v on m's data points (the 3-D test): nsame / nother + 1 where v covers a point on / off its own layer. */
static void cj_votes(const CjData *m, const CjData *v, const CjRule *r, uint8_t *nsame, uint8_t *nother)
{
    const float bound = (float)((r->reach_vox + r->tang_vox) * (r->reach_vox + r->tang_vox));
    long i = 0;
    if (v->kd == NULL) return;
#pragma omp parallel for schedule(static)
    for (i = 0; i < (long)m->n; i++) {
        const float *p = &m->V[(size_t)i * 3];
        float d2 = 0.0f;
        const size_t j = KDTree_nearest_bounded(v->kd, p, bound, &d2);
        if (j != (size_t)-1) {
            const float *q = &v->V[j * 3], *nv = &v->N[j * 3];
            const double D[3] = {(double)p[0] - q[0], (double)p[1] - q[1], (double)p[2] - q[2]};
            const double across = fabs(D[0] * nv[0] + D[1] * nv[1] + D[2] * nv[2]);
            const double dd = D[0] * D[0] + D[1] * D[1] + D[2] * D[2];
            const double along = sqrt(dd - across * across > 0.0 ? dd - across * across : 0.0);
            if (along <= r->tang_vox && across <= r->reach_vox) {
                if (across <= r->layer_vox) { if (nsame[i] < 255) nsame[i]++; }
                else if (nother[i] < 255) nother[i]++;
            }
        }
    }
}

/* The union of the members' kept data points (one cell per rounded voxel: the first member's), its cells and the share
 * of every k-th cell with ANOTHER member's cell within 1.5 vox of a point 4..20 vox (step 2) along its normal. */
static int cj_union_across(CjData *const *D, uint8_t *const *keep, size_t nm, size_t *cells, double *across)
{
    size_t tot = 0, k = 0, i = 0, nu = 0, step = 1, ns = 0, hit = 0;
    uint64_t *ki = NULL;
    float *U = NULL, *UN = NULL;
    int32_t *own = NULL;
    Arena_T arena = NULL;
    KDTree_T kd = NULL;
    long s = 0;
    int rc = -1;
    for (k = 0; k < nm; k++) for (i = 0; i < D[k]->n; i++) tot += keep == NULL || keep[k][i];
    ki = (uint64_t *)malloc((tot + 1) * 2 * sizeof *ki);
    U = (float *)malloc((tot + 1) * 3 * sizeof *U);
    UN = (float *)malloc((tot + 1) * 3 * sizeof *UN);
    own = (int32_t *)malloc((tot + 1) * sizeof *own);
    if (ki == NULL || U == NULL || UN == NULL || own == NULL) goto done;
    for (k = 0, tot = 0; k < nm; k++)
        for (i = 0; i < D[k]->n; i++) {
            if (keep != NULL && !keep[k][i]) continue;
            ki[tot * 2] = cj_round_key(&D[k]->V[i * 3]);
            ki[tot * 2 + 1] = tot;
            memcpy(&U[tot * 3], &D[k]->V[i * 3], 3 * sizeof *U);
            memcpy(&UN[tot * 3], &D[k]->N[i * 3], 3 * sizeof *UN);
            own[tot] = (int32_t)k;
            tot++;
        }
    if (tot) qsort(ki, tot, 2 * sizeof *ki, cj_cmp_key_idx);
    for (i = 0; i < tot; i++) {
        if (i > 0 && ki[i * 2] == ki[(i - 1) * 2]) continue;
        ki[nu * 2 + 1] = ki[i * 2 + 1];
        nu++;
    }
    {
        float *P = (float *)malloc((nu + 1) * 3 * sizeof *P), *PN = (float *)malloc((nu + 1) * 3 * sizeof *PN);
        int32_t *PO = (int32_t *)malloc((nu + 1) * sizeof *PO);
        if (P == NULL || PN == NULL || PO == NULL) { free(P); free(PN); free(PO); goto done; }
        for (i = 0; i < nu; i++) {
            const size_t src = (size_t)ki[i * 2 + 1];
            memcpy(&P[i * 3], &U[src * 3], 3 * sizeof *P);
            memcpy(&PN[i * 3], &UN[src * 3], 3 * sizeof *PN);
            PO[i] = own[src];
        }
        free(U); free(UN); free(own);
        U = P; UN = PN; own = PO;
    }
    *cells = nu;
    arena = Arena_new();
    if (arena == NULL) goto done;
    kd = nu ? KDTree_new(arena, U, nu) : NULL;
    step = nu > CJ_STACK_SAMPLES ? nu / CJ_STACK_SAMPLES : 1;
    ns = nu ? (nu + step - 1) / step : 0;
#pragma omp parallel for reduction(+:hit) schedule(static)
    for (s = 0; s < (long)ns; s++) {
        const size_t q = (size_t)s * step;
        int sg = 0, found = 0;
        double o = 0.0;
        for (sg = -1; sg <= 1 && !found; sg += 2)
            for (o = 4.0; o <= 20.0 + 1e-9 && !found; o += 2.0) {
                float c[3], d2 = 0.0f;
                size_t j = 0;
                int t = 0;
                for (t = 0; t < 3; t++) c[t] = (float)((double)U[q * 3 + (size_t)t] + sg * o * UN[q * 3 + (size_t)t]);
                j = kd != NULL ? KDTree_nearest_bounded(kd, c, 2.25f, &d2) : (size_t)-1;
                if (j != (size_t)-1 && own[j] != own[q]) found = 1;
            }
        hit += (size_t)found;
    }
    *across = ns ? (double)hit / (double)ns : 0.0;
    rc = 0;
done:
    if (arena != NULL) Arena_dispose(&arena);
    free(ki); free(U); free(UN); free(own);
    return rc;
}

static int cj_write_bytes(const char *path, const void *buf, size_t n)
{
    FILE *f = fopen(path, "wb");
    int bad = 0;
    if (f == NULL) return -1;
    bad = n && fwrite(buf, 1, n, f) != n;
    return fclose(f) != 0 || bad ? -1 : 0;
}

/* A member's cleaned files: its attributes with the dropped data points (keep 0) no longer data, and its tifxyz with the
 * pixels whose nearest data point (within 6 vox) was dropped masked. */
static int cj_clean_files(const CjCloseup *c, const CjData *d, const uint8_t *keep, const char *attr_out, const char *seg_out)
{
    char path[2300];
    uint8_t *attr = NULL, *meta = NULL, *mk = NULL;
    size_t na = 0, nmeta = 0, i = 0, k = 0, npx = 0;
    float *plane = NULL;
    CjGrid g;
    int rc = -1, q = 0;
    long p = 0;
    memset(&g, 0, sizeof g);
    if (c->attr != NULL) snprintf(path, sizeof path, "%s", c->attr);
    else snprintf(path, sizeof path, "%s_surface_attr.u8", c->final);
    if (cj_read_file(path, &attr, &na) != 0) goto done;
    for (i = 0, k = 0; i < na; i++) {
        if (!(attr[i] == 1 || attr[i] == 3)) continue;
        if (k < d->n && !keep[k]) attr[i] = 0;
        k++;
    }
    if (k != d->n || cj_write_bytes(attr_out, attr, na) != 0) goto done;
    if (cj_grid_load(c->segment, &g) != 0) goto done;
    npx = (size_t)g.h * (size_t)g.w;
    if (d->kd != NULL) {
#pragma omp parallel for schedule(static)
        for (p = 0; p < (long)npx; p++) {
            float zyx[3], d2 = 0.0f;
            size_t j = 0;
            if (!g.ok[p]) continue;
            zyx[0] = g.P[(size_t)p * 3 + 2]; zyx[1] = g.P[(size_t)p * 3 + 1]; zyx[2] = g.P[(size_t)p * 3];   /* tifxyz is (x, y, z) */
            j = KDTree_nearest_bounded(d->kd, zyx, 36.0f, &d2);
            if (j != (size_t)-1 && !keep[j]) g.ok[p] = 0;
        }
    }
    (void)ves_mkdir(seg_out);
    plane = (float *)malloc((npx + 1) * sizeof *plane);
    mk = (uint8_t *)malloc(npx + 1);
    if (plane == NULL || mk == NULL) goto done;
    for (q = 0; q < 3; q++) {
        static const char names[3] = {'x', 'y', 'z'};
        for (i = 0; i < npx; i++) plane[i] = g.ok[i] ? g.P[i * 3 + (size_t)q] : -1.0f;
        snprintf(path, sizeof path, "%s/%c.tif", seg_out, names[q]);
        if (TiffIO_save_float2d(path, plane, g.w, g.h) != 0) goto done;
    }
    for (i = 0; i < npx; i++) mk[i] = (uint8_t)(g.ok[i] ? 255 : 0);
    snprintf(path, sizeof path, "%s/mask.tif", seg_out);
    if (TiffIO_save(path, mk, 1, g.h, g.w) != 0) goto done;
    snprintf(path, sizeof path, "%s/meta.json", c->segment);
    if (cj_read_file(path, &meta, &nmeta) == 0) {
        snprintf(path, sizeof path, "%s/meta.json", seg_out);
        if (cj_write_bytes(path, meta, nmeta) != 0) goto done;
    }
    rc = 0;
done:
    cj_grid_free(&g);
    free(attr); free(meta); free(mk); free(plane);
    return rc;
}

static int cj_find_cid(const CjCloseup *cu, size_t nc, const char *cid)
{
    size_t k = 0;
    for (k = 0; cid != NULL && k < nc; k++) if (strcmp(cu[k].cid, cid) == 0) return (int)k;
    return -1;
}

static int32_t cj_uf_find(int32_t *par, int32_t x)
{
    while (par[x] != x) { par[x] = par[par[x]]; x = par[x]; }
    return x;
}

/* ---- fused junctions (2026-11-06, vesuvius-c-0f; the user's PHerc0358 dc close-ups): two close-ups grown through one fused
 * junction pick its wraps chart by chart.  After the votes they can agree point by point and still hold, between them,
 * chart pairs the inventory saw stacked: one member a cube's chart on one wrap, the other the chart a wrap away (each
 * nearest point lies on the voter's layer, so the votes keep both).  Measured on eaa8db + de777e: 139 such pairs after the
 * votes, between 90 and 93 charts only one of them holds; a minimum-weight vertex cover gives up 87 charts, 0.34% of the
 * union, and none is left. */
typedef struct CjAdj {              /* the certificate as an adjacency over chart ids 0..nid-1 (both directions) */
    size_t *row;
    int32_t *col;
    size_t nid;
} CjAdj;

static void cj_adj_free(CjAdj *g)
{
    free(g->row); free(g->col);
    memset(g, 0, sizeof *g);
}

/* keys: cj_load_cert's sorted unique pairs (lo << 32 | hi).  Two passes: degree count -> prefix sum -> fill. */
static int cj_adj_build(const uint64_t *keys, size_t n, CjAdj *g)
{
    size_t nid = 0, e = 0, *fill = NULL;
    memset(g, 0, sizeof *g);
    for (e = 0; e < n; e++) {
        const size_t hi = (size_t)(keys[e] & 0xffffffffu);
        if (hi + 1 > nid) nid = hi + 1;
    }
    g->row = (size_t *)calloc(nid + 1, sizeof *g->row);
    fill = (size_t *)calloc(nid + 1, sizeof *fill);
    g->col = (int32_t *)malloc((n ? 2 * n : 1) * sizeof *g->col);
    if (g->row == NULL || fill == NULL || g->col == NULL) { free(fill); cj_adj_free(g); return -1; }
    for (e = 0; e < n; e++) {
        g->row[(size_t)(keys[e] >> 32) + 1]++;
        g->row[(size_t)(keys[e] & 0xffffffffu) + 1]++;
    }
    for (e = 0; e < nid; e++) g->row[e + 1] += g->row[e];
    for (e = 0; e < n; e++) {
        const size_t lo = (size_t)(keys[e] >> 32), hi = (size_t)(keys[e] & 0xffffffffu);
        g->col[g->row[lo] + fill[lo]++] = (int32_t)hi;
        g->col[g->row[hi] + fill[hi]++] = (int32_t)lo;
    }
    free(fill);
    g->nid = nid;
    return 0;
}

/* The review charts (indices into b) member d holds over its KEPT points: cj_member_charts_geo's test (its sampled
 * vertices at least half within 1.5 vox) against a tree of the kept points.  held[k] = 1. */
static int cj_held_kept(const CjBase *b, const CjData *d, const uint8_t *keep, uint8_t *held)
{
    float lo[3] = {1e30f, 1e30f, 1e30f}, hi[3] = {-1e30f, -1e30f, -1e30f};
    float *P = NULL;
    size_t i = 0, n = 0;
    long k = 0;
    Arena_T arena = NULL;
    KDTree_T kd = NULL;
    memset(held, 0, b->nch + 1);
    P = (float *)malloc((d->n + 1) * 3 * sizeof *P);
    if (P == NULL) return -1;
    for (i = 0; i < d->n; i++) {
        int q = 0;
        if (!keep[i]) continue;
        for (q = 0; q < 3; q++) {
            const float x = d->V[i * 3 + (size_t)q];
            P[n * 3 + (size_t)q] = x;
            if (x < lo[q]) lo[q] = x;
            if (x > hi[q]) hi[q] = x;
        }
        n++;
    }
    if (n == 0) { free(P); return 0; }
    arena = Arena_new();
    kd = arena != NULL ? KDTree_new(arena, P, n) : NULL;
    if (kd == NULL) {
        if (arena != NULL) Arena_dispose(&arena);
        free(P);
        return -1;
    }
#pragma omp parallel for schedule(dynamic, 64)
    for (k = 0; k < (long)b->nch; k++) {
        const float *bx = &b->box[(size_t)k * 6];
        const size_t v0 = b->ofs[k], v1 = b->ofs[k + 1], step = v1 - v0 > 64 ? (v1 - v0) / 64 : 1;
        size_t v = 0, s = 0, hit = 0;
        if (bx[3] < lo[0] - 2.0f || bx[0] > hi[0] + 2.0f || bx[4] < lo[1] - 2.0f || bx[1] > hi[1] + 2.0f ||
            bx[5] < lo[2] - 2.0f || bx[2] > hi[2] + 2.0f) continue;
        for (v = v0; v < v1; v += step) {
            float d2 = 0.0f;
            s++;
            if (KDTree_nearest_bounded(kd, &b->V[(size_t)b->vidx[v] * 3], 2.25f, &d2) != (size_t)-1) hit++;
        }
        held[k] = (uint8_t)(s > 0 && 2 * hit >= s);
    }
    Arena_dispose(&arena);
    free(P);
    return 0;
}

/* ---- a close-up's chart labels -> review chart ids (2026-11-06).  A completion pass gives the charts it adopts the
 * labels source_chart + that pass's adopt/first_chart_id (its report), the seed keeps the review ids, so a final surface's
 * labels are in one namespace per pass.  A label below every pass's offset is the seed's; otherwise the pass with the
 * largest offset at or below it adopted source_chart = label - offset (or one less: an F0 chart came first) -- when that
 * pass's audits (reason 5) hold it; else unknown (-1).  The passes come from the close-up's adoption audits (adopt_csvs):
 * <pass>_adopt_pool<p>_round<r>.csv beside <pass>_surface_report.json. */
typedef struct CjPassIds {
    long offset;
    int32_t *ids;                   /* sorted unique source charts the pass adopted */
    size_t n;
} CjPassIds;

static int cj_cmp_pass(const void *x, const void *y)
{
    const long a = ((const CjPassIds *)x)->offset, b = ((const CjPassIds *)y)->offset;
    return (a > b) - (a < b);
}

static int cj_decode_labels(const CjCloseup *c, int32_t *lab, size_t n)
{
    CjPassIds *ps = NULL;
    size_t np = 0, q = 0, i = 0;
    int rc = -1;
    const size_t na = c->adopt != NULL ? Json_array_len(c->adopt) : 0;
    ps = (CjPassIds *)calloc(na + 1, sizeof *ps);
    if (ps == NULL) return -1;
    for (q = 0; q < na; q++) {                        /* one pass per report; its audits' adopted source charts */
        const char *csv = Json_as_string(Json_array_get(c->adopt, q));
        const char *cut = csv != NULL ? strstr(csv, "_adopt_pool") : NULL;
        char rep[2300], line[65536];
        Arena_T a = NULL;
        const JsonValue *rj = NULL, *ad = NULL;
        const char *err = NULL;
        long off = -1;
        size_t k = 0;
        FILE *fp = NULL;
        int cs = -1, cr = -1;
        if (cut == NULL || (size_t)(cut - csv) + 24 >= sizeof rep) continue;
        snprintf(rep, sizeof rep, "%.*s_surface_report.json", (int)(cut - csv), csv);
        a = Arena_new();
        rj = a != NULL ? Json_parse_file(a, rep, &err) : NULL;
        ad = rj != NULL ? Json_object_get(rj, "adopt") : NULL;
        if (ad != NULL) off = Json_member_long(ad, "first_chart_id", -1);
        if (a != NULL) Arena_dispose(&a);
        if (off < 0) continue;
        for (k = 0; k < np && ps[k].offset != off; k++) {}
        if (k == np) { ps[np].offset = off; np++; }
        fp = fopen(csv, "rb");
        if (fp == NULL || fgets(line, sizeof line, fp) == NULL) { if (fp) fclose(fp); continue; }
        cs = cj_csv_col(line, "source_chart");
        cr = cj_csv_col(line, "reason");
        while (cs >= 0 && cr >= 0 && fgets(line, sizeof line, fp) != NULL) {
            const double reason = cj_csv_num(line, cr), src = cj_csv_num(line, cs);
            int32_t *ni = NULL;
            if (!(reason == 5.0) || !(src >= 0.0) || src > (double)INT32_MAX) continue;
            ni = (int32_t *)realloc(ps[k].ids, (ps[k].n + 1) * sizeof *ni);
            if (ni == NULL) { fclose(fp); goto done; }
            ps[k].ids = ni;
            ps[k].ids[ps[k].n++] = (int32_t)src;
        }
        fclose(fp);
    }
    for (q = 0; q < np; q++) {
        size_t u = 0, k = 0;
        if (ps[q].n) qsort(ps[q].ids, ps[q].n, sizeof *ps[q].ids, cj_cmp_i32);
        for (k = 0; k < ps[q].n; k++) if (u == 0 || ps[q].ids[k] != ps[q].ids[u - 1]) ps[q].ids[u++] = ps[q].ids[k];
        ps[q].n = u;
    }
    if (np) qsort(ps, np, sizeof *ps, cj_cmp_pass);
    for (i = 0; i < n; i++) {
        size_t lo = 0, hi = np;
        if (lab[i] < 0 || np == 0 || (long)lab[i] < ps[0].offset) continue;     /* none, or the seed's own id */
        while (hi - lo > 1) { const size_t mid = (lo + hi) / 2; if (ps[mid].offset <= (long)lab[i]) lo = mid; else hi = mid; }
        {
            const int32_t s = (int32_t)((long)lab[i] - ps[lo].offset), s1 = s - 1;
            if (ps[lo].n && bsearch(&s, ps[lo].ids, ps[lo].n, sizeof s, cj_cmp_i32) != NULL) lab[i] = s;
            else if (s1 >= 0 && ps[lo].n && bsearch(&s1, ps[lo].ids, ps[lo].n, sizeof s1, cj_cmp_i32) != NULL) lab[i] = s1;
            else lab[i] = -1;
        }
    }
    rc = 0;
done:
    for (q = 0; q < na; q++) free(ps[q].ids);
    free(ps);
    return rc;
}

/* The review chart of each of close-up c's data points, by its own labels (decoded; -1 unknown): *lab[*n] in cj_load's
 * order (attributes 1 or 3, the vmesh's order).  The labels file is <final>_surface_chart.i32.  0 = done; -1 = no labels
 * file or an error. */
static int cj_point_labels(const CjCloseup *c, int32_t **lab, size_t *n)
{
    char path[2300];
    uint8_t *lb = NULL, *attr = NULL;
    size_t nl = 0, na = 0, i = 0, m = 0;
    int32_t *out = NULL;
    int rc = -1;
    *lab = NULL;
    *n = 0;
    snprintf(path, sizeof path, "%s_surface_chart.i32", c->final);
    if (cj_read_file(path, &lb, &nl) != 0) return -1;
    if (c->attr != NULL) snprintf(path, sizeof path, "%s", c->attr);
    else snprintf(path, sizeof path, "%s_surface_attr.u8", c->final);
    if (cj_read_file(path, &attr, &na) != 0 || nl != na * 4) goto done;
    out = (int32_t *)malloc((na + 1) * sizeof *out);
    if (out == NULL) goto done;
    for (i = 0; i < na; i++) {
        int32_t v = 0;
        if (!(attr[i] == 1 || attr[i] == 3)) continue;
        memcpy(&v, lb + i * 4, sizeof v);
        out[m++] = v;
    }
    if (cj_decode_labels(c, out, m) != 0) goto done;
    *lab = out;
    *n = m;
    out = NULL;
    rc = 0;
done:
    free(lb); free(attr); free(out);
    return rc;
}

/* The review charts close-up d holds over its kept points, by its own labels (decoded): sorted unique into *ids.  0 = done;
 * -1 = no labels file (*n = 0) or an error. */
static int cj_held_ids(const CjCloseup *c, const CjData *d, const uint8_t *keep, int32_t **ids, size_t *n)
{
    int32_t *lab = NULL;
    size_t nl = 0, i = 0, m = 0, u = 0;
    *ids = NULL;
    *n = 0;
    if (cj_point_labels(c, &lab, &nl) != 0) return -1;
    if (nl != d->n) { free(lab); return -1; }
    for (i = 0; i < nl; i++) if (keep == NULL || keep[i]) lab[m++] = lab[i];
    if (m) qsort(lab, m, sizeof *lab, cj_cmp_i32);
    for (i = 0; i < m; i++) if (lab[i] >= 0 && (u == 0 || lab[i] != lab[u - 1])) lab[u++] = lab[i];
    *ids = lab;
    *n = u;
    return 0;
}

/* ---- a close-up's own certified pairs (2026-11-06, vesuvius-c-0f).  A close-up grown from a piece of a box's assembly can
 * hold, by its own labels, both charts of a pair the certificate places a layer apart: its seed crossed onto the next wrap
 * (measured on the 10^3 box: 115 of 481 seeds, 195 pairs; the strict joins carried 60 of them, 46 crossings by the fold
 * test).  Dropping the lighter chart alone leaves the far wrap's part when it is more than that chart (the smaller side of
 * the cut was the lighter chart for half the 195 pairs, but 35x it at p90, up to 47% of a seed).  Only pairs a LAYER apart
 * count: >= min_hits hits more than the job's layer_vox (3) apart -- a pair seen only within it is one surface twice (75 of the
 * seeds' 195 pairs: all hits at 3 vox; the slices show one band), and closeup_join's own votes call it one layer.  The cover
 * between members keeps the whole certificate: it only decides which member keeps a chart.  So each pair is cut where
 * the sheet is narrowest between the two: an s-t minimum cut of its charts' adjacency (capacity = the data-face edges two
 * charts share, over the kept points), and the side with fewer kept points leaves.  Pairs go lightest chart first; a chart
 * gone is gone for the later pairs.  Two charts in separate pieces of the close-up are a cut of zero: the smaller piece
 * leaves.  Points with no known chart stay. */
typedef struct CjSelfStats {
    size_t pairs, charts, points;
} CjSelfStats;

/* The charts of points (lab, over the kept points) that share a data-face edge, as CSR over the sorted unique ids id[nid]:
 * *row[nid + 1], *col / *cap (the edges shared).  Faces from <final>_surface.vmesh with all three corners kept data. */
static int cj_chart_adjacency(const CjCloseup *c, const int32_t *lab, const uint8_t *keep, size_t n, const int32_t *id,
                              size_t nid, size_t **row_out, int32_t **col_out, int64_t **cap_out)
{
    char path[2300];
    MeshBinData m;
    uint8_t *attr = NULL;
    size_t na = 0, i = 0, k = 0, f = 0, nk = 0, kcap = 0, *dix = NULL, *row = NULL, *fill = NULL;
    uint64_t *keys = NULL;
    int32_t *col = NULL;
    int64_t *cap = NULL;
    int rc = -1;
    *row_out = NULL;
    *col_out = NULL;
    *cap_out = NULL;
    memset(&m, 0, sizeof m);
    snprintf(path, sizeof path, "%s_surface.vmesh", c->final);
    if (MeshBin_read_precise_malloc(path, &m) != 0) return -1;
    if (c->attr != NULL) snprintf(path, sizeof path, "%s", c->attr);
    else snprintf(path, sizeof path, "%s_surface_attr.u8", c->final);
    if (cj_read_file(path, &attr, &na) != 0 || na != m.nv) goto done;
    dix = (size_t *)malloc((m.nv + 1) * sizeof *dix);
    if (dix == NULL) goto done;
    for (i = 0, k = 0; i < m.nv; i++) dix[i] = (attr[i] == 1 || attr[i] == 3) ? k++ : (size_t)-1;
    if (k != n) goto done;
    for (f = 0; f < m.nf; f++) {
        const int32_t *t = &m.faces[f * 3];
        size_t dk[3];
        int q = 0, ok = 1;
        for (q = 0; q < 3 && ok; q++) {
            ok = t[q] >= 0 && (size_t)t[q] < m.nv && dix[t[q]] != (size_t)-1 && keep[dix[t[q]]] && lab[dix[t[q]]] >= 0;
            if (ok) dk[q] = dix[t[q]];
        }
        if (!ok) continue;
        for (q = 0; q < 3; q++) {
            const int32_t la = lab[dk[q]], lb = lab[dk[(q + 1) % 3]];
            const int32_t *pa = NULL, *pb = NULL;
            if (la == lb) continue;
            pa = (const int32_t *)bsearch(&la, id, nid, sizeof *id, cj_cmp_i32);
            pb = (const int32_t *)bsearch(&lb, id, nid, sizeof *id, cj_cmp_i32);
            if (pa == NULL || pb == NULL) continue;
            if (nk == kcap) {
                uint64_t *nkey = (uint64_t *)realloc(keys, (kcap = kcap ? kcap * 2 : 1024) * sizeof *keys);
                if (nkey == NULL) goto done;
                keys = nkey;
            }
            keys[nk++] = cj_pair((uint32_t)(pa - id), (uint32_t)(pb - id));
        }
    }
    if (nk) qsort(keys, nk, sizeof *keys, cj_cmp_u64);
    row = (size_t *)calloc(nid + 1, sizeof *row);
    fill = (size_t *)calloc(nid + 1, sizeof *fill);
    col = (int32_t *)malloc((2 * nk + 1) * sizeof *col);
    cap = (int64_t *)malloc((2 * nk + 1) * sizeof *cap);
    if (row == NULL || fill == NULL || col == NULL || cap == NULL) goto done;
    for (i = 0; i < nk; i++) {                       /* degree count over the unique pairs */
        if (i > 0 && keys[i] == keys[i - 1]) continue;
        row[(size_t)(keys[i] >> 32) + 1]++;
        row[(size_t)(keys[i] & 0xffffffffu) + 1]++;
    }
    for (i = 0; i < nid; i++) row[i + 1] += row[i];
    for (i = 0; i < nk; i = k) {                     /* fill: each unique pair, both directions, its count */
        const size_t a = (size_t)(keys[i] >> 32), b = (size_t)(keys[i] & 0xffffffffu);
        for (k = i; k < nk && keys[k] == keys[i]; k++) {}
        col[row[a] + fill[a]] = (int32_t)b; cap[row[a] + fill[a]++] = (int64_t)(k - i);
        col[row[b] + fill[b]] = (int32_t)a; cap[row[b] + fill[b]++] = (int64_t)(k - i);
    }
    *row_out = row; *col_out = col; *cap_out = cap;
    row = NULL; col = NULL; cap = NULL;
    rc = 0;
done:
    free(attr); free(dix); free(keys); free(row); free(fill); free(col); free(cap);
    MeshBin_dispose(&m);
    return rc;
}

/* Close-up c (its decoded labels lab[n], kept points keep[n]) gives up the smaller side of each own certified pair; keep is
 * updated.  0 = done (nothing found is done). */
static int cj_self_cut(const CjAdj *g, const CjCloseup *c, const int32_t *lab, size_t n, uint8_t *keep, CjSelfStats *st)
{
    int32_t *id = NULL, *col = NULL;
    size_t *w = NULL, *E = NULL, *row = NULL, *stack = NULL;
    int64_t *cap = NULL;
    uint8_t *alive = NULL, *comp = NULL;
    size_t nid = 0, i = 0, k = 0, ne = 0, ecap = 0, e = 0;
    int rc = -1;
    memset(st, 0, sizeof *st);
    id = (int32_t *)malloc((n + 1) * sizeof *id);
    if (id == NULL) return -1;
    for (i = 0; i < n; i++) if (keep[i] && lab[i] >= 0) id[nid++] = lab[i];
    if (nid) qsort(id, nid, sizeof *id, cj_cmp_i32);
    for (i = 0, k = 0; i < nid; i++) if (k == 0 || id[i] != id[k - 1]) id[k++] = id[i];
    nid = k;
    w = (size_t *)calloc(nid + 1, sizeof *w);
    if (w == NULL) goto done;
    for (i = 0; i < n; i++)
        if (keep[i] && lab[i] >= 0) w[(size_t)((const int32_t *)bsearch(&lab[i], id, nid, sizeof *id, cj_cmp_i32) - id)]++;
    for (i = 0; i < nid; i++) {                      /* the own certified pairs (u < v by id) */
        const int32_t x = id[i];
        size_t p = 0;
        if (x < 0 || (size_t)x >= g->nid) continue;
        for (p = g->row[x]; p < g->row[(size_t)x + 1]; p++) {
            const int32_t y = g->col[p];
            const int32_t *f = y > x ? (const int32_t *)bsearch(&y, id, nid, sizeof *id, cj_cmp_i32) : NULL;
            if (f == NULL) continue;
            if (ne == ecap) {
                size_t *nE = (size_t *)realloc(E, (ecap = ecap ? ecap * 2 : 64) * 2 * sizeof *E);
                if (nE == NULL) goto done;
                E = nE;
            }
            E[ne * 2] = i;
            E[ne * 2 + 1] = (size_t)(f - id);
            ne++;
        }
    }
    st->pairs = ne;
    if (ne == 0) { rc = 0; goto done; }
    for (e = 1; e < ne; e++) {                       /* lightest chart first (insertion sort: a handful of pairs) */
        const size_t a = E[e * 2], b = E[e * 2 + 1], key = w[a] < w[b] ? w[a] : w[b];
        size_t q = e;
        while (q > 0) {
            const size_t pa = E[(q - 1) * 2], pb = E[(q - 1) * 2 + 1], pk = w[pa] < w[pb] ? w[pa] : w[pb];
            if (pk <= key) break;
            E[q * 2] = pa; E[q * 2 + 1] = pb;
            q--;
        }
        E[q * 2] = a; E[q * 2 + 1] = b;
    }
    if (nid > (size_t)INT32_MAX || cj_chart_adjacency(c, lab, keep, n, id, nid, &row, &col, &cap) != 0) goto done;
    alive = (uint8_t *)malloc(nid + 1);
    comp = (uint8_t *)malloc(nid + 1);
    stack = (size_t *)malloc((nid + 1) * sizeof *stack);
    if (alive == NULL || comp == NULL || stack == NULL) goto done;
    memset(alive, 1, nid + 1);
    for (e = 0; e < ne; e++) {
        const size_t u = E[e * 2], v = E[e * 2 + 1];
        size_t top = 0, ws = 0, wt = 0, ns = 0, nt = 0, x = 0;
        int drop_t = 0;
        Arena_T fa = NULL;
        Maxflow_T mf = NULL;
        if (!alive[u] || !alive[v]) continue;
        memset(comp, 0, nid + 1);                     /* the pieces holding u and v */
        comp[u] = comp[v] = 1;
        stack[top++] = u;
        stack[top++] = v;
        while (top > 0) {
            const size_t y = stack[--top];
            size_t p = 0;
            for (p = row[y]; p < row[y + 1]; p++) {
                const size_t z = (size_t)col[p];
                if (alive[z] && !comp[z]) { comp[z] = 1; stack[top++] = z; }
            }
        }
        fa = Arena_new();
        mf = fa != NULL ? Maxflow_new(fa, (int32_t)nid, row[nid] + 1) : NULL;
        if (mf == NULL) { if (fa != NULL) Arena_dispose(&fa); goto done; }
        for (x = 0; x < nid; x++) {
            size_t p = 0;
            if (!comp[x]) continue;
            for (p = row[x]; p < row[x + 1]; p++)
                if ((size_t)col[p] > x && comp[(size_t)col[p]]) Maxflow_add_edge(mf, (int32_t)x, col[p], cap[p], cap[p]);
        }
        Maxflow_add_terminal(mf, (int32_t)u, INT64_MAX / 4, 0);
        Maxflow_add_terminal(mf, (int32_t)v, 0, INT64_MAX / 4);
        (void)Maxflow_solve(mf);
        for (x = 0; x < nid; x++) {
            if (!comp[x]) continue;
            if (Maxflow_in_source_side(mf, (int32_t)x)) { ws += w[x]; ns++; } else { wt += w[x]; nt++; }
        }
        /* the smaller side leaves; a tie: the side of the lighter chart of the pair (v's when they weigh the same) */
        drop_t = wt < ws || (wt == ws && w[v] <= w[u]);
        for (x = 0; x < nid; x++)
            if (comp[x] && (Maxflow_in_source_side(mf, (int32_t)x) ? !drop_t : drop_t)) alive[x] = 0;
        st->charts += drop_t ? nt : ns;
        Arena_dispose(&fa);
    }
    for (i = 0; i < n; i++)
        if (keep[i] && lab[i] >= 0 && !alive[(size_t)((const int32_t *)bsearch(&lab[i], id, nid, sizeof *id, cj_cmp_i32) - id)]) {
            keep[i] = 0;
            st->points++;
        }
    rc = 0;
done:
    free(id); free(w); free(E); free(row); free(col); free(cap); free(alive); free(comp); free(stack);
    return rc;
}

static int cj_cmp_size(const void *x, const void *y)
{
    const size_t a = *(const size_t *)x, b = *(const size_t *)y;
    return (a > b) - (a < b);
}

/* Member m gives up review chart k: its kept points within 1.5 vox of the chart's review vertices.  The points dropped. */
static size_t cj_drop_chart(const CjBase *b, const CjData *d, uint8_t *keep, size_t k)
{
    int32_t near_idx[256];
    size_t v = 0, n = 0, q = 0;
    if (d->kd == NULL) return 0;
    for (v = b->ofs[k]; v < b->ofs[k + 1]; v++) {
        const size_t got = KDTree_ball_query(d->kd, &b->V[(size_t)b->vidx[v] * 3], 2.25f, near_idx, 256);
        for (q = 0; q < got; q++)
            if (near_idx[q] >= 0 && (size_t)near_idx[q] < d->n && keep[near_idx[q]]) { keep[near_idx[q]] = 0; n++; }
    }
    return n;
}

/* The junctions of one cluster: per pair of members, the charts only one of them holds (by geometry, over the kept points)
 * that the certificate places a layer from a chart only the other holds; a minimum-weight vertex cover of those conflicts
 * (weight = the chart's vertices in the review sheet: its size) leaves its member.  The cover is a min cut, exact for the
 * pair (bipartite): source -> each first-member chart (its weight), each second-member chart -> sink (its weight), the
 * conflicts between them uncuttable; first-member charts off the source side and second-member charts on it are the cover.
 * Pairs go in order (a chart given up is gone for the later pairs).  *conflicts = the pairs found; ncharts[m] / npoints[m]
 * = what member m gave up.  0 = done. */
static int cj_junctions(const CjBase *b, const CjAdj *g, CjData *const *D, uint8_t *const *keep, size_t nm, size_t *conflicts,
                        size_t *ncharts, size_t *npoints)
{
    uint8_t **held = NULL;
    size_t m1 = 0, m2 = 0, m = 0, *E = NULL, ecap = 0, *L = NULL, *Rt = NULL;
    int rc = -1;
    *conflicts = 0;
    held = (uint8_t **)calloc(nm, sizeof *held);
    if (held == NULL) return -1;
    for (m = 0; m < nm; m++) {
        ncharts[m] = npoints[m] = 0;
        held[m] = (uint8_t *)malloc(b->nch + 1);
        if (held[m] == NULL || cj_held_kept(b, D[m], keep[m], held[m]) != 0) goto done;
    }
    for (m1 = 0; m1 < nm; m1++)
        for (m2 = m1 + 1; m2 < nm; m2++) {
            size_t ne = 0, nl = 0, nr = 0, k = 0, x = 0;
            int64_t inf = 1;
            Arena_T fa = NULL;
            Maxflow_T mf = NULL;
            for (k = 0; k < b->nch; k++) {                /* the conflicts (k1, k2) */
                const int32_t id1 = b->id[k];
                size_t p = 0;
                if (!held[m1][k] || held[m2][k] || id1 < 0 || (size_t)id1 >= g->nid) continue;
                for (p = g->row[id1]; p < g->row[(size_t)id1 + 1]; p++) {
                    const int32_t y = g->col[p];
                    const int32_t *f = (const int32_t *)bsearch(&y, b->id, b->nch, sizeof *b->id, cj_cmp_i32);
                    const size_t k2 = f != NULL ? (size_t)(f - b->id) : 0;
                    if (f == NULL || !held[m2][k2] || held[m1][k2]) continue;
                    if (ne == ecap) {
                        size_t *nE = (size_t *)realloc(E, (ecap = ecap ? ecap * 2 : 256) * 2 * sizeof *E);
                        if (nE == NULL) goto done;
                        E = nE;
                    }
                    E[ne * 2] = k;
                    E[ne * 2 + 1] = k2;
                    ne++;
                }
            }
            if (ne == 0) continue;
            *conflicts += ne;
            L = (size_t *)malloc(ne * sizeof *L);
            Rt = (size_t *)malloc(ne * sizeof *Rt);
            if (L == NULL || Rt == NULL) goto done;
            for (x = 0; x < ne; x++) { L[x] = E[x * 2]; Rt[x] = E[x * 2 + 1]; }
            qsort(L, ne, sizeof *L, cj_cmp_size);
            qsort(Rt, ne, sizeof *Rt, cj_cmp_size);
            for (x = 0; x < ne; x++) if (x == 0 || L[x] != L[nl - 1]) L[nl++] = L[x];
            for (x = 0; x < ne; x++) if (x == 0 || Rt[x] != Rt[nr - 1]) Rt[nr++] = Rt[x];
            for (x = 0; x < nl; x++) inf += (int64_t)(b->ofs[L[x] + 1] - b->ofs[L[x]]);
            for (x = 0; x < nr; x++) inf += (int64_t)(b->ofs[Rt[x] + 1] - b->ofs[Rt[x]]);
            if (nl + nr > (size_t)INT32_MAX) goto done;
            fa = Arena_new();
            mf = fa != NULL ? Maxflow_new(fa, (int32_t)(nl + nr), ne) : NULL;
            if (mf == NULL) { if (fa != NULL) Arena_dispose(&fa); goto done; }
            for (x = 0; x < nl; x++) Maxflow_add_terminal(mf, (int32_t)x, (int64_t)(b->ofs[L[x] + 1] - b->ofs[L[x]]), 0);
            for (x = 0; x < nr; x++) Maxflow_add_terminal(mf, (int32_t)(nl + x), 0, (int64_t)(b->ofs[Rt[x] + 1] - b->ofs[Rt[x]]));
            for (x = 0; x < ne; x++) {
                const size_t *pl = (const size_t *)bsearch(&E[x * 2], L, nl, sizeof *L, cj_cmp_size);
                const size_t *pr = (const size_t *)bsearch(&E[x * 2 + 1], Rt, nr, sizeof *Rt, cj_cmp_size);
                Maxflow_add_edge(mf, (int32_t)(pl - L), (int32_t)(nl + (size_t)(pr - Rt)), inf, 0);
            }
            (void)Maxflow_solve(mf);
            for (x = 0; x < nl; x++)
                if (!Maxflow_in_source_side(mf, (int32_t)x)) {
                    held[m1][L[x]] = 0;
                    ncharts[m1]++;
                    npoints[m1] += cj_drop_chart(b, D[m1], keep[m1], L[x]);
                }
            for (x = 0; x < nr; x++)
                if (Maxflow_in_source_side(mf, (int32_t)(nl + x))) {
                    held[m2][Rt[x]] = 0;
                    ncharts[m2]++;
                    npoints[m2] += cj_drop_chart(b, D[m2], keep[m2], Rt[x]);
                }
            Arena_dispose(&fa);
            free(L); free(Rt);
            L = Rt = NULL;
        }
    rc = 0;
done:
    for (m = 0; held != NULL && m < nm; m++) free(held[m]);
    free(held); free(E); free(L); free(Rt);
    return rc;
}

/* ---- a join's remainders (2026-11-06, vesuvius-c-7e; the 10^3 box): a join grows its base over its partners' charts, and
 * growth stops where the next chart is refused or kept out by the certificate.  Measured on the box (strict3): the joined
 * sheets held 85.5% of their partners' papyrus as the consensus kept it; the rest (median 43 vox past a joined sheet's edge;
 * a third of it certified a layer from the sheet) was in no sheet of the box, because a joined group's members are replaced
 * by its joined sheet.  A member's REMAINDER keeps it: its data points the joined sheet does not hold stay data, the rest
 * become 0 (attribute 0 = taken away, as the consensus's cleaned attributes; a refit pass leaves them out). */
static int cj_surface_samples(const char *stem, float **out, size_t *n_out)
{
    char path[2300];
    MeshBinData m;
    uint8_t *attr = NULL;
    size_t na = 0, i = 0, f = 0, n = 0;
    float *P = NULL;
    int rc = -1;
    *out = NULL;
    *n_out = 0;
    memset(&m, 0, sizeof m);
    snprintf(path, sizeof path, "%s_surface.vmesh", stem);
    if (MeshBin_read_precise_malloc(path, &m) != 0) return -1;
    snprintf(path, sizeof path, "%s_surface_attr.u8", stem);
    if (cj_read_file(path, &attr, &na) != 0 || na != m.nv) goto done;
    P = (float *)malloc((m.nv + m.nf + 1) * 3 * sizeof *P);
    if (P == NULL) goto done;
    for (i = 0; i < m.nv; i++)                         /* the data vertices */
        if (attr[i] == 1 || attr[i] == 3) {
            memcpy(&P[n * 3], &m.verts[i * 3], 3 * sizeof *P);
            n++;
        }
    for (f = 0; f < m.nf; f++) {                       /* and the data faces' centroids (close-up vertices lie ~2 vox apart) */
        const int32_t *t = &m.faces[f * 3];
        int q = 0, ok = 1;
        for (q = 0; q < 3 && ok; q++) ok = t[q] >= 0 && (size_t)t[q] < m.nv && (attr[t[q]] == 1 || attr[t[q]] == 3);
        if (!ok) continue;
        for (q = 0; q < 3; q++)
            P[n * 3 + (size_t)q] = (m.verts[(size_t)t[0] * 3 + (size_t)q] + m.verts[(size_t)t[1] * 3 + (size_t)q] +
                                    m.verts[(size_t)t[2] * 3 + (size_t)q]) / 3.0f;
        n++;
    }
    *out = P;
    *n_out = n;
    P = NULL;
    rc = 0;
done:
    free(P); free(attr);
    MeshBin_dispose(&m);
    return rc;
}

int CloseupJoin_remainder(const char *joined_stem, const char *member_final, const char *member_attr, const char *out_attr,
                          double vox, size_t *kept, size_t *taken)
{
    char path[2300];
    MeshBinData m;
    uint8_t *attr = NULL;
    float *S = NULL;
    size_t ns = 0, na = 0, i = 0;
    Arena_T a = NULL;
    KDTree_T kd = NULL;
    const float r2 = (float)(vox * vox);
    int rc = -1;
    *kept = *taken = 0;
    memset(&m, 0, sizeof m);
    if (!(vox > 0.0) || cj_surface_samples(joined_stem, &S, &ns) != 0) {
        fprintf(stderr, "ERROR: closeup_join remainder: the joined surface %s\n", joined_stem);
        return -1;
    }
    snprintf(path, sizeof path, "%s_surface.vmesh", member_final);
    if (MeshBin_read_precise_malloc(path, &m) != 0) goto done;
    if (member_attr != NULL && member_attr[0] != '\0' && strcmp(member_attr, "-") != 0) snprintf(path, sizeof path, "%s", member_attr);
    else snprintf(path, sizeof path, "%s_surface_attr.u8", member_final);
    if (cj_read_file(path, &attr, &na) != 0 || na != m.nv) goto done;
    if (ns > 0) {
        a = Arena_new();
        kd = a != NULL ? KDTree_new(a, S, ns) : NULL;
        if (kd == NULL) goto done;
    }
    for (i = 0; i < m.nv; i++) {
        float d2 = 0.0f;
        if (!(attr[i] == 1 || attr[i] == 3)) continue;
        if (kd != NULL && KDTree_nearest_bounded(kd, &m.verts[i * 3], r2, &d2) != (size_t)-1) {
            attr[i] = 0;
            (*taken)++;
        } else {
            (*kept)++;
        }
    }
    if (cj_write_bytes(out_attr, attr, na) != 0) goto done;
    rc = 0;
done:
    if (a != NULL) Arena_dispose(&a);
    free(S); free(attr);
    MeshBin_dispose(&m);
    return rc;
}

int CloseupJoin_consensus(const char *job_path, const char *join_json, const char *out_dir, double cons_min,
                          CloseupConsensusStats *st)
{
    Arena_T a = Arena_new();
    const JsonValue *j = NULL, *jc = NULL, *jr = NULL, *jj = NULL, *je = NULL;
    const char *err = NULL;
    CjCloseup *cu = NULL;
    CjRule R;
    int32_t *par = NULL;
    char **clean_attr = NULL, **clean_seg = NULL, path[2300];
    size_t nc = 0, k = 0, e = 0, first = 1, nsingle = 0, *single_n = NULL;
    int *single_k = NULL;
    CjSelfStats *single_st = NULL;
    FILE *fj = NULL, *fo = NULL;
    int rc = -1, junctions = 0;
    CloseupConsensusStats s;
    CjBase base;
    CjAdj adj, adj_layer;           /* the certificate; its pairs a layer apart (the own-pair cut) */
    memset(&s, 0, sizeof s);
    memset(&base, 0, sizeof base);
    memset(&adj, 0, sizeof adj);
    memset(&adj_layer, 0, sizeof adj_layer);
    if (a == NULL) return -1;
    j = Json_parse_file(a, job_path, &err);
    jj = Json_parse_file(a, join_json, &err);
    if (j == NULL || jj == NULL || out_dir == NULL || !(cons_min > 0.0 && cons_min <= 1.0)) {
        fprintf(stderr, "ERROR: closeup_join consensus: the job %s and the join %s (%s)\n", job_path, join_json, err ? err : "?");
        goto done;
    }
    jc = Json_object_get(j, "closeups");
    jr = Json_object_get(j, "rule");
    je = Json_object_get(jj, "edges");
    R.min_pairs = (size_t)Json_member_long(jr, "min_pairs", 200);
    R.min_overlap = (size_t)Json_member_long(jr, "min_overlap", 500);
    R.layer_vox = Json_member_double(jr, "layer_vox", 3.0);
    R.tang_vox = Json_member_double(jr, "tang_vox", 2.0);
    R.reach_vox = Json_member_double(jr, "reach_vox", 25.0);
    R.agree = Json_member_double(jr, "agree", 0.97);
    nc = Json_array_len(jc);
    if (nc == 0 || nc > 65535) goto done;
    cu = (CjCloseup *)calloc(nc, sizeof *cu);
    par = (int32_t *)malloc(nc * sizeof *par);
    clean_attr = (char **)calloc(nc, sizeof *clean_attr);
    clean_seg = (char **)calloc(nc, sizeof *clean_seg);
    single_k = (int *)calloc(nc, sizeof *single_k);
    single_n = (size_t *)calloc(nc, sizeof *single_n);
    single_st = (CjSelfStats *)calloc(nc, sizeof *single_st);
    if (cu == NULL || par == NULL || clean_attr == NULL || clean_seg == NULL || single_k == NULL || single_n == NULL || single_st == NULL)
        goto done;
    for (k = 0; k < nc; k++) {
        const JsonValue *c = Json_array_get(jc, k);
        cu[k].cid = Json_as_string(Json_object_get(c, "cid"));
        cu[k].final = Json_as_string(Json_object_get(c, "final"));
        cu[k].segment = Json_as_string(Json_object_get(c, "segment"));
        cu[k].seed_chart = Json_as_string(Json_object_get(c, "seed_chart"));
        cu[k].seed_attr = Json_as_string(Json_object_get(c, "seed_attr"));
        cu[k].attr = Json_as_string(Json_object_get(c, "attr"));
        cu[k].adopt = Json_object_get(c, "adopt_csvs");
        if (cu[k].cid == NULL || cu[k].final == NULL || cu[k].segment == NULL) goto done;
        par[k] = (int32_t)k;
    }
    {   /* the junctions need the review sheet ("charts") and the certificate; without either the votes alone decide */
        const JsonValue *jch = Json_object_get(j, "charts");
        const char *bv = Json_as_string(Json_object_get(jch, "vmesh")), *bc = Json_as_string(Json_object_get(jch, "chart"));
        const char *cp = Json_as_string(Json_object_get(j, "certificate"));
        if (jch != NULL && cp != NULL) {
            uint64_t *keys = NULL, *lkeys = NULL;
            size_t nk = 0, nl = 0;
            int has_dist = 0;
            const int mh = (int)Json_member_long(j, "min_hits", 3);
            if (bv == NULL || bc == NULL || cj_base_load(bv, bc, &base) != 0 || cj_load_cert(cp, mh, &keys, &nk) != 0 ||
                cj_adj_build(keys, nk, &adj) != 0 || cj_load_cert_beyond(cp, mh, R.layer_vox, &lkeys, &nl, &has_dist) != 0 ||
                cj_adj_build(lkeys, nl, &adj_layer) != 0) {
                free(keys); free(lkeys);
                fprintf(stderr, "ERROR: closeup_join consensus: the review sheet or the certificate\n");
                goto done;
            }
            free(keys); free(lkeys);
            junctions = 1;
            fprintf(stderr, "[closeup_join] consensus: junctions resolved against %zu review charts and %zu certified pairs; own pairs "
                            "cut on the %zu a layer apart (%s)\n", base.nch, nk, nl,
                    has_dist ? "hits more than layer_vox apart" : "no distance column: every hit counts");
        }
    }
    for (e = 0; e < Json_array_len(je); e++) {          /* the clusters: pairs on one layer over >= cons_min */
        const JsonValue *ed = Json_array_get(je, e);
        const int ia = cj_find_cid(cu, nc, Json_as_string(Json_object_get(ed, "a")));
        const int ib = cj_find_cid(cu, nc, Json_as_string(Json_object_get(ed, "b")));
        if (ia < 0 || ib < 0 || (size_t)Json_member_long(ed, "overlap", 0) < R.min_overlap ||
            !(Json_member_double(ed, "layer", 0.0) >= cons_min)) continue;
        par[cj_uf_find(par, ia)] = cj_uf_find(par, ib);
    }
    snprintf(path, sizeof path, "%s/clean", out_dir);
    (void)ves_mkdir(out_dir);
    (void)ves_mkdir(path);
    snprintf(path, sizeof path, "%s/consensus.json", out_dir);
    fo = fopen(path, "w");
    if (fo == NULL) goto done;
    fprintf(fo, "{\n \"rule\": {\"cons_min\": %.4f, \"drop\": \"a voter places it on another layer and none on its own\", "
                "\"layer_vox\": %.4g, \"tang_vox\": %.4g, \"reach_vox\": %.4g},\n \"clusters\": [", cons_min, R.layer_vox,
            R.tang_vox, R.reach_vox);
    for (k = 0; k < nc; k++) {
        int *mem = NULL;
        size_t nm = 0, m = 0, v = 0, cells0 = 0, cells1 = 0, nconf = 0, *jch = NULL, *jpt = NULL;
        double across0 = 0.0, across1 = 0.0;
        CjData **D = NULL;
        uint8_t **keep = NULL;
        CjSelfStats *sst = NULL;
        if (cj_uf_find(par, (int32_t)k) != (int32_t)k) continue;
        for (m = 0; m < nc; m++) nm += cj_uf_find(par, (int32_t)m) == (int32_t)k;
        if (nm < 2) {               /* a close-up in no cluster: only its own certified pairs */
            int32_t *lab = NULL;
            size_t nl = 0;
            uint8_t *kp = NULL;
            CjSelfStats ss;
            int bad = 0;
            memset(&ss, 0, sizeof ss);
            if (!junctions || cj_point_labels(&cu[k], &lab, &nl) != 0) continue;
            kp = (uint8_t *)malloc(nl + 1);
            if (kp != NULL) memset(kp, 1, nl + 1);
            bad = kp == NULL || cj_self_cut(&adj_layer, &cu[k], lab, nl, kp, &ss) != 0;
            if (!bad && ss.pairs) {
                single_k[nsingle] = (int)k;
                single_n[nsingle] = nl;
                single_st[nsingle++] = ss;
                s.singles++;
                s.self_pairs += ss.pairs;
                s.self_charts += ss.charts;
                s.self_points += ss.points;
            }
            if (!bad && ss.points) {        /* its cleaned attributes, segment and held ids, as a cluster member's */
                CjData d1;
                char ap[2300], sp[2300];
                int32_t *hid = NULL;
                size_t nh = 0;
                memset(&d1, 0, sizeof d1);
                d1.idx = -1;
                snprintf(ap, sizeof ap, "%s/clean/%s_surface_attr.u8", out_dir, cu[k].cid);
                snprintf(sp, sizeof sp, "%s/clean/%s", out_dir, cu[k].cid);
                bad = cj_load(&cu[k], &d1) != 0 || d1.n != nl || cj_clean_files(&cu[k], &d1, kp, ap, sp) != 0 ||
                      cj_held_ids(&cu[k], &d1, kp, &hid, &nh) != 0;
                if (!bad) {
                    snprintf(path, sizeof path, "%s/clean/%s_held_ids.i32", out_dir, cu[k].cid);
                    bad = cj_write_bytes(path, hid, nh * sizeof *hid) != 0;
                }
                if (!bad) {
                    clean_attr[k] = (char *)malloc(strlen(ap) + 1);
                    clean_seg[k] = (char *)malloc(strlen(sp) + 1);
                    bad = clean_attr[k] == NULL || clean_seg[k] == NULL;
                    if (!bad) { strcpy(clean_attr[k], ap); strcpy(clean_seg[k], sp); s.singles_cleaned++; }
                }
                free(hid);
                cj_free_data(&d1);
            }
            free(lab); free(kp);
            if (bad) { fprintf(stderr, "ERROR: closeup_join consensus: %s's own certified pairs\n", cu[k].cid); goto done; }
            continue;
        }
        mem = (int *)malloc(nm * sizeof *mem);
        D = (CjData **)calloc(nm, sizeof *D);
        keep = (uint8_t **)calloc(nm, sizeof *keep);
        jch = (size_t *)calloc(nm, sizeof *jch);
        jpt = (size_t *)calloc(nm, sizeof *jpt);
        sst = (CjSelfStats *)calloc(nm, sizeof *sst);
        if (mem == NULL || D == NULL || keep == NULL || jch == NULL || jpt == NULL || sst == NULL) {
            free(mem); free(D); free(keep); free(jch); free(jpt); free(sst);
            goto done;
        }
        for (m = 0, nm = 0; m < nc; m++) if (cj_uf_find(par, (int32_t)m) == (int32_t)k) mem[nm++] = (int)m;
        for (m = 0; m < nm; m++) {
            D[m] = (CjData *)calloc(1, sizeof **D);
            if (D[m] == NULL || cj_load(&cu[mem[m]], D[m]) != 0) { nm = m + 1; goto cluster_fail; }
            keep[m] = (uint8_t *)malloc(D[m]->n + 1);
            if (keep[m] == NULL) { nm = m + 1; goto cluster_fail; }
        }
        s.clusters++;
        s.members += nm;
        if (cj_union_across(D, NULL, nm, &cells0, &across0) != 0) goto cluster_fail;
        for (m = 0; m < nm; m++) {                      /* the votes */
            uint8_t *ns = (uint8_t *)calloc(D[m]->n + 1, 1), *no = (uint8_t *)calloc(D[m]->n + 1, 1);
            size_t i = 0;
            if (ns == NULL || no == NULL) { free(ns); free(no); goto cluster_fail; }
            for (v = 0; v < nm; v++) if (v != m) cj_votes(D[m], D[v], &R, ns, no);
            for (i = 0; i < D[m]->n; i++) keep[m][i] = (uint8_t)!(no[i] >= 1 && no[i] > ns[i]);
            free(ns); free(no);
        }
        for (m = 0; junctions && m < nm; m++) {      /* each member's own certified pairs, before the pairs across members */
            int32_t *lab = NULL;
            size_t nl = 0;
            if (cj_point_labels(&cu[mem[m]], &lab, &nl) != 0) continue;
            if (nl != D[m]->n || cj_self_cut(&adj_layer, &cu[mem[m]], lab, nl, keep[m], &sst[m]) != 0) { free(lab); goto cluster_fail; }
            free(lab);
            s.self_pairs += sst[m].pairs;
            s.self_charts += sst[m].charts;
            s.self_points += sst[m].points;
        }
        if (junctions && cj_junctions(&base, &adj, D, keep, nm, &nconf, jch, jpt) != 0) goto cluster_fail;
        if (junctions) {   /* each member's charts as cleaned (by geometry over its kept points): a join's adopt_only list */
            uint8_t *hk = (uint8_t *)malloc(base.nch + 1);
            int32_t *ids = (int32_t *)malloc((base.nch + 1) * sizeof *ids);
            if (hk == NULL || ids == NULL) { free(hk); free(ids); goto cluster_fail; }
            for (m = 0; m < nm; m++) {
                char cp[2300];
                size_t q = 0, n = 0;
                if (cj_held_kept(&base, D[m], keep[m], hk) != 0) { free(hk); free(ids); goto cluster_fail; }
                for (q = 0; q < base.nch; q++) if (hk[q]) ids[n++] = base.id[q];
                snprintf(cp, sizeof cp, "%s/clean/%s_charts.i32", out_dir, cu[mem[m]].cid);
                if (cj_write_bytes(cp, ids, n * sizeof *ids) != 0) { free(hk); free(ids); goto cluster_fail; }
            }
            free(hk);
            free(ids);
        }
        for (m = 0; m < nm; m++) {   /* each member's charts by its own labels over its kept points: a join's held_ids */
            int32_t *hid = NULL;
            size_t nh = 0;
            char hp[2300];
            if (cj_held_ids(&cu[mem[m]], D[m], keep[m], &hid, &nh) != 0) {
                fprintf(stderr, "[closeup_join] consensus: %s has no readable chart labels; no held_ids\n", cu[mem[m]].cid);
                continue;
            }
            snprintf(hp, sizeof hp, "%s/clean/%s_held_ids.i32", out_dir, cu[mem[m]].cid);
            if (cj_write_bytes(hp, hid, nh * sizeof *hid) != 0) { free(hid); goto cluster_fail; }
            free(hid);
        }
        if (cj_union_across(D, keep, nm, &cells1, &across1) != 0) goto cluster_fail;
        fprintf(fo, "%s\n  {\"members\": [", first ? "" : ",");
        first = 0;
        s.junction_conflicts += nconf;
        for (m = 0; m < nm; m++) {
            size_t i = 0, dropped = 0;
            for (i = 0; i < D[m]->n; i++) dropped += !keep[m][i];
            s.points += D[m]->n;
            s.dropped += dropped;
            s.junction_charts += jch[m];
            s.junction_points += jpt[m];
            fprintf(fo, "%s{\"cid\": ", m ? ", " : "");
            cj_json_str(fo, cu[mem[m]].cid);
            fprintf(fo, ", \"points\": %zu, \"dropped\": %zu, \"junction_charts\": %zu, \"junction_points\": %zu, \"self_pairs\": %zu, "
                        "\"self_charts\": %zu, \"self_points\": %zu}", D[m]->n, dropped, jch[m], jpt[m], sst[m].pairs, sst[m].charts,
                    sst[m].points);
            if (dropped) {
                char ap[2300], sp[2300];
                snprintf(ap, sizeof ap, "%s/clean/%s_surface_attr.u8", out_dir, cu[mem[m]].cid);
                snprintf(sp, sizeof sp, "%s/clean/%s", out_dir, cu[mem[m]].cid);
                if (cj_clean_files(&cu[mem[m]], D[m], keep[m], ap, sp) != 0) {
                    fprintf(stderr, "ERROR: closeup_join consensus: cleaning %s\n", cu[mem[m]].cid);
                    goto cluster_fail;
                }
                clean_attr[mem[m]] = (char *)malloc(strlen(ap) + 1);
                clean_seg[mem[m]] = (char *)malloc(strlen(sp) + 1);
                if (clean_attr[mem[m]] == NULL || clean_seg[mem[m]] == NULL) goto cluster_fail;
                strcpy(clean_attr[mem[m]], ap);
                strcpy(clean_seg[mem[m]], sp);
            }
        }
        fprintf(fo, "],\n   \"junction_conflicts\": %zu,\n   \"union_before\": {\"cells\": %zu, \"stacked_across_members\": %.5f}, "
                    "\"union_after\": {\"cells\": %zu, \"stacked_across_members\": %.5f}}", nconf, cells0, across0, cells1, across1);
        fprintf(stderr, "[closeup_join] consensus cluster of %zu: union %zu cells, %.1f%% stacked across members -> %zu cells, %.2f%%; "
                        "%zu certified pairs across members resolved\n", nm, cells0, 100.0 * across0, cells1, 100.0 * across1, nconf);
        for (m = 0; m < nm; m++) { if (D[m] != NULL) { cj_free_data(D[m]); free(D[m]); } free(keep[m]); }
        free(D); free(keep); free(mem); free(jch); free(jpt); free(sst);
        continue;
cluster_fail:
        for (m = 0; m < nm; m++) { if (D[m] != NULL) { cj_free_data(D[m]); free(D[m]); } free(keep[m]); }
        free(D); free(keep); free(mem); free(jch); free(jpt); free(sst);
        goto done;
    }
    fprintf(fo, "\n ],\n \"singles\": [");      /* close-ups in no cluster that held a certified pair of their own */
    for (e = 0; e < nsingle; e++) {
        fprintf(fo, "%s\n  {\"cid\": ", e ? "," : "");
        cj_json_str(fo, cu[single_k[e]].cid);
        fprintf(fo, ", \"points\": %zu, \"self_pairs\": %zu, \"self_charts\": %zu, \"self_points\": %zu}", single_n[e],
                single_st[e].pairs, single_st[e].charts, single_st[e].points);
    }
    fprintf(fo, "%s],\n \"clusters_n\": %zu, \"members\": %zu, \"points\": %zu, \"dropped\": %zu, \"junctions\": %s, "
                "\"junction_conflicts\": %zu, \"junction_charts\": %zu, \"junction_points\": %zu, \"self_pairs\": %zu, \"self_charts\": "
                "%zu, \"self_points\": %zu, \"singles_n\": %zu, \"singles_cleaned\": %zu\n}\n", nsingle ? "\n " : "", s.clusters,
            s.members, s.points, s.dropped, junctions ? "true" : "false", s.junction_conflicts, s.junction_charts, s.junction_points,
            s.self_pairs, s.self_charts, s.self_points, s.singles, s.singles_cleaned);
    if (fclose(fo) != 0) { fo = NULL; goto done; }
    fo = NULL;
    snprintf(path, sizeof path, "%s/join_job.json", out_dir);    /* the strict join over the cleaned close-ups */
    fj = fopen(path, "w");
    if (fj == NULL) goto done;
    fprintf(fj, "{\n \"schema\": \"closeup-join-v1\",\n \"out\": ");
    cj_json_str(fj, out_dir);
    if (Json_as_string(Json_object_get(j, "certificate")) != NULL) {
        fprintf(fj, ",\n \"certificate\": ");
        cj_json_str(fj, Json_as_string(Json_object_get(j, "certificate")));
    }
    fprintf(fj, ",\n \"min_hits\": %ld,\n \"rule\": {\"min_pairs\": %zu, \"layer_vox\": %.17g, \"tang_vox\": %.17g, \"reach_vox\": "
                "%.17g, \"agree\": %.17g, \"min_overlap\": %zu},\n \"consensus\": ", Json_member_long(j, "min_hits", 3), R.min_pairs,
            R.layer_vox, R.tang_vox, R.reach_vox, R.agree, R.min_overlap);
    snprintf(path, sizeof path, "%s/consensus.json", out_dir);
    cj_json_str(fj, path);
    {   /* the review sheet goes on: the strict join tests the cleaned close-ups' charts by geometry */
        const JsonValue *jch = Json_object_get(j, "charts");
        const char *bv = Json_as_string(Json_object_get(jch, "vmesh")), *bc = Json_as_string(Json_object_get(jch, "chart"));
        if (bv != NULL && bc != NULL) {
            fprintf(fj, ",\n \"charts\": {\"vmesh\": ");
            cj_json_str(fj, bv);
            fprintf(fj, ", \"chart\": ");
            cj_json_str(fj, bc);
            fprintf(fj, "}");
        }
    }
    fprintf(fj, ",\n \"closeups\": [");
    for (k = 0; k < nc; k++) {
        size_t q = 0;
        fprintf(fj, "%s\n  {\"cid\": ", k ? "," : "");
        cj_json_str(fj, cu[k].cid);
        fprintf(fj, ", \"final\": ");
        cj_json_str(fj, cu[k].final);
        fprintf(fj, ", \"segment\": ");
        cj_json_str(fj, clean_seg[k] != NULL ? clean_seg[k] : cu[k].segment);
        if (clean_attr[k] != NULL || cu[k].attr != NULL) { fprintf(fj, ", \"attr\": "); cj_json_str(fj, clean_attr[k] != NULL ? clean_attr[k] : cu[k].attr); }
        if (cu[k].seed_chart != NULL) { fprintf(fj, ", \"seed_chart\": "); cj_json_str(fj, cu[k].seed_chart); }
        if (cu[k].seed_attr != NULL) { fprintf(fj, ", \"seed_attr\": "); cj_json_str(fj, cu[k].seed_attr); }
        fprintf(fj, ", \"adopt_csvs\": [");
        for (q = 0; cu[k].adopt != NULL && q < Json_array_len(cu[k].adopt); q++) {
            fprintf(fj, "%s", q ? ", " : "");
            cj_json_str(fj, Json_as_string(Json_array_get(cu[k].adopt, q)));
        }
        fprintf(fj, "]}");
    }
    fprintf(fj, "\n ]\n}\n");
    if (fclose(fj) != 0) { fj = NULL; goto done; }
    fj = NULL;
    fprintf(stderr, "[closeup_join] consensus: %zu clusters (%zu close-ups): %zu of %zu points dropped; own certified pairs: %zu "
                    "(%zu charts, %zu points given up; %zu close-ups in no cluster held some, %zu cleaned)\n", s.clusters, s.members,
            s.dropped, s.points, s.self_pairs, s.self_charts, s.self_points, s.singles, s.singles_cleaned);
    rc = 0;
done:
    if (fo != NULL) fclose(fo);
    if (fj != NULL) fclose(fj);
    for (k = 0; clean_attr != NULL && k < nc; k++) free(clean_attr[k]);
    for (k = 0; clean_seg != NULL && k < nc; k++) free(clean_seg[k]);
    free(clean_attr); free(clean_seg); free(cu); free(par); free(single_k); free(single_n); free(single_st);
    cj_base_free(&base);
    cj_adj_free(&adj);
    cj_adj_free(&adj_layer);
    if (st != NULL) *st = s;
    Arena_dispose(&a);
    return rc;
}

/* ------------------------------------------------------------------------------------------------------------ selftest */
/* A synthetic close-up: the plane z = z(x) over x0 <= x < x1, 0 <= y < 40 (1 vox apart), its frame (x - u0, y), chart cid;
 * the vmesh (z, y, x) + attributes, the seed's chart labels, and its tifxyz (rows y, columns x - u0). */
static int cj_write_closeup(const char *dir, const char *name, int x0, int x1, double (*zf)(int), int u0, int32_t chart)
{
    const int W = x1 - x0, H = 40;
    const size_t nv = (size_t)W * H, nf = (size_t)(W - 1) * (H - 1) * 2;
    float *v = (float *)malloc(nv * 3 * sizeof *v), *gx = (float *)malloc(nv * sizeof *gx), *gy = (float *)malloc(nv * sizeof *gy);
    float *gz = (float *)malloc(nv * sizeof *gz);
    double *uv = (double *)malloc(nv * 2 * sizeof *uv);
    int32_t *fc = (int32_t *)malloc(nf * 3 * sizeof *fc), *ch = (int32_t *)malloc(nv * sizeof *ch);
    uint8_t *attr = (uint8_t *)malloc(nv), *mk = (uint8_t *)malloc(nv);
    char path[900], seg[800];
    int r = 0, c = 0, bad = 0;
    size_t f = 0;
    FILE *fp = NULL;
    if (v == NULL || gx == NULL || gy == NULL || gz == NULL || uv == NULL || fc == NULL || ch == NULL || attr == NULL || mk == NULL) bad = 1;
    for (r = 0; !bad && r < H; r++)
        for (c = 0; c < W; c++) {
            const size_t i = (size_t)r * (size_t)W + (size_t)c;
            const int x = x0 + c;
            v[i * 3] = (float)zf(x); v[i * 3 + 1] = (float)r; v[i * 3 + 2] = (float)x;
            uv[i * 2] = (double)(x - u0); uv[i * 2 + 1] = (double)r;
            attr[i] = 1; ch[i] = chart; mk[i] = 255;
            gx[i] = (float)x; gy[i] = (float)r; gz[i] = (float)zf(x);
        }
    for (r = 0; !bad && r + 1 < H; r++)
        for (c = 0; c + 1 < W; c++) {
            const int32_t p00 = r * W + c, p01 = p00 + 1, p10 = p00 + W, p11 = p10 + 1;
            fc[f * 3] = p00; fc[f * 3 + 1] = p10; fc[f * 3 + 2] = p01; f++;
            fc[f * 3] = p01; fc[f * 3 + 1] = p10; fc[f * 3 + 2] = p11; f++;
        }
    snprintf(path, sizeof path, "%s/%s_surface.vmesh", dir, name);
    bad |= bad ? 1 : MeshBin_write_uv64(path, v, nv, fc, nf, uv) != 0;
    snprintf(path, sizeof path, "%s/%s_surface_attr.u8", dir, name);
    if (!bad && (fp = fopen(path, "wb")) != NULL) { bad |= fwrite(attr, 1, nv, fp) != nv; fclose(fp); } else bad = 1;
    snprintf(path, sizeof path, "%s/%s_seed_chart.i32", dir, name);
    if (!bad && (fp = fopen(path, "wb")) != NULL) { bad |= fwrite(ch, sizeof *ch, nv, fp) != nv; fclose(fp); } else bad = 1;
    snprintf(seg, sizeof seg, "%s/%s_seg", dir, name);
    (void)ves_mkdir(seg);
    snprintf(path, sizeof path, "%s/x.tif", seg); bad |= bad ? 1 : TiffIO_save_float2d(path, gx, W, H) != 0;
    snprintf(path, sizeof path, "%s/y.tif", seg); bad |= bad ? 1 : TiffIO_save_float2d(path, gy, W, H) != 0;
    snprintf(path, sizeof path, "%s/z.tif", seg); bad |= bad ? 1 : TiffIO_save_float2d(path, gz, W, H) != 0;
    snprintf(path, sizeof path, "%s/mask.tif", seg); bad |= bad ? 1 : TiffIO_save(path, mk, 1, H, W) != 0;
    free(v); free(gx); free(gy); free(gz); free(uv); free(fc); free(ch); free(attr); free(mk);
    return bad ? -1 : 0;
}

static double cj_z_flat(int x) { (void)x; return 100.0; }
static double cj_z_part(int x) { return x < 48 ? 100.0 : x < 53 ? 100.0 + 2.0 * (x - 47) : 110.0; }   /* fused, then a wrap away */
static double cj_z_stray(int x) { return x >= 30 && x <= 37 ? 110.0 : 100.0; }                      /* a wrap away over 8 columns */

static int cj_write_job_n(const char *path, const char *dir, const char *out, const char *cert, const char *const *names, int n)
{
    FILE *f = fopen(path, "w");
    int k = 0;
    if (f == NULL) return -1;
    fprintf(f, "{\"out\": \"%s/%s\", %s%s%s \"closeups\": [", dir, out, cert ? "\"certificate\": \"" : "", cert ? cert : "", cert ? "\"," : "");
    for (k = 0; k < n; k++)
        fprintf(f, "%s{\"cid\": \"%s\", \"final\": \"%s/%s\", \"segment\": \"%s/%s_seg\", \"seed_chart\": \"%s/%s_seed_chart.i32\", "
                   "\"seed_attr\": \"%s/%s_surface_attr.u8\", \"adopt_csvs\": []}", k ? ", " : "", names[k], dir, names[k], dir,
                names[k], dir, names[k], dir, names[k]);
    fprintf(f, "]}\n");
    return fclose(f);
}

static int cj_write_job_hits(const char *path, const char *dir, const char *cert, int min_hits)
{
    static const char *const names[3] = {"A", "B", "C"};
    FILE *f = fopen(path, "w");
    int k = 0;
    if (f == NULL) return -1;
    fprintf(f, "{\"out\": \"%s/out\", \"min_hits\": %d, %s%s%s \"closeups\": [", dir, min_hits, cert ? "\"certificate\": \"" : "",
            cert ? cert : "", cert ? "\"," : "");
    for (k = 0; k < 3; k++)
        fprintf(f, "%s{\"cid\": \"%s\", \"final\": \"%s/%s\", \"segment\": \"%s/%s_seg\", \"seed_chart\": \"%s/%s_seed_chart.i32\", "
                   "\"seed_attr\": \"%s/%s_surface_attr.u8\", \"adopt_csvs\": []}", k ? ", " : "", names[k], dir, names[k], dir,
                names[k], dir, names[k], dir, names[k]);
    fprintf(f, "]}\n");
    return fclose(f);
}

static int cj_write_job(const char *path, const char *dir, const char *cert)
{
    return cj_write_job_hits(path, dir, cert, 3);
}

/* A job over close-ups <names> with the certificate and the review sheet ("charts"). */
static int cj_write_job_charts(const char *path, const char *dir, const char *out, const char *cert, const char *vmesh,
                               const char *chart, const char *const *names, int n)
{
    FILE *f = fopen(path, "w");
    int k = 0;
    if (f == NULL) return -1;
    fprintf(f, "{\"out\": \"%s/%s\", \"min_hits\": 3, \"certificate\": \"%s\", \"charts\": {\"vmesh\": \"%s\", \"chart\": \"%s\"}, "
               "\"closeups\": [", dir, out, cert, vmesh, chart);
    for (k = 0; k < n; k++)
        fprintf(f, "%s{\"cid\": \"%s\", \"final\": \"%s/%s\", \"segment\": \"%s/%s_seg\", \"seed_chart\": \"%s/%s_seed_chart.i32\", "
                   "\"seed_attr\": \"%s/%s_surface_attr.u8\", \"adopt_csvs\": []}", k ? ", " : "", names[k], dir, names[k], dir,
                names[k], dir, names[k], dir, names[k]);
    fprintf(f, "]}\n");
    return fclose(f);
}

/* The labels' decoding: pass A (first_chart_id 100) adopted 7 and 9 (11 only screened), pass B (300) adopted 2.  Labels
 * 5 (the seed's), 107, 109, 110 (an F0 chart first: 9), 150 (nothing adopted: unknown), 302, 303 (F0: 2), -1. */
static int cj_selftest_decode(const char *dir)
{
    static const int32_t in[8] = {5, 107, 109, 110, 150, 302, 303, -1}, want[8] = {5, 7, 9, 9, -1, 2, 2, -1};
    char da[800], db[800], p[900], csv_a[900], csv_b[900], aj[900];
    int32_t lab[8];
    Arena_T a = NULL;
    const JsonValue *arr = NULL;
    const char *err = NULL;
    CjCloseup c;
    FILE *f = NULL;
    int fails = 0, k = 0;
    memset(&c, 0, sizeof c);
    snprintf(da, sizeof da, "%s/dA", dir);
    snprintf(db, sizeof db, "%s/dB", dir);
    (void)ves_mkdir(da);
    (void)ves_mkdir(db);
    snprintf(p, sizeof p, "%s/x_grow1_surface_report.json", da);
    if ((f = fopen(p, "w")) == NULL) return 1;
    fprintf(f, "{\"adopt\": {\"charts\": 2, \"first_chart_id\": 100}}\n");
    fclose(f);
    snprintf(csv_a, sizeof csv_a, "%s/x_grow1_adopt_pool0_round0.csv", da);
    if ((f = fopen(csv_a, "w")) == NULL) return 1;
    fprintf(f, "pool_chart,source_chart,reason\n0,7,5\n1,9,5\n2,11,4\n");
    fclose(f);
    snprintf(p, sizeof p, "%s/x_grow2_surface_report.json", db);
    if ((f = fopen(p, "w")) == NULL) return 1;
    fprintf(f, "{\"adopt\": {\"charts\": 1, \"first_chart_id\": 300}}\n");
    fclose(f);
    snprintf(csv_b, sizeof csv_b, "%s/x_grow2_adopt_pool0_round0.csv", db);
    if ((f = fopen(csv_b, "w")) == NULL) return 1;
    fprintf(f, "pool_chart,source_chart,reason\n0,2,5\n");
    fclose(f);
    snprintf(aj, sizeof aj, "%s/adopt_list.json", dir);
    if ((f = fopen(aj, "w")) == NULL) return 1;
    fprintf(f, "[\"%s\", \"%s\"]\n", csv_a, csv_b);
    fclose(f);
    a = Arena_new();
    arr = a != NULL ? Json_parse_file(a, aj, &err) : NULL;
    c.cid = "X";
    c.adopt = arr;
    memcpy(lab, in, sizeof lab);
    if (arr == NULL || cj_decode_labels(&c, lab, 8) != 0) {
        fprintf(stderr, "[selftest] closeup_join FAIL: label decoding ran (%s)\n", err ? err : "?");
        fails++;
    } else {
        for (k = 0; k < 8; k++)
            if (lab[k] != want[k]) {
                fprintf(stderr, "[selftest] closeup_join FAIL: label %d decoded %d (want %d)\n", in[k], lab[k], want[k]);
                fails++;
            }
    }
    if (a != NULL) Arena_dispose(&a);
    return fails;
}

/* The fused-junction case: J1 (x 0..59) and J2 (x 40..99) are one plane and agree point by point, but the review sheet's
 * chart 31 (x 0..29: only J1 holds it) and chart 32 (x 80..99: only J2) are certified a layer apart -- the strict join
 * refuses the merge.  The consensus resolves the junction: the lighter of the two (32, 800 review vertices against 1200)
 * leaves J2 with its points within 1.5 vox (x 79..99: 840), and the strict join over the cleaned pair makes one sheet. */
static int cj_selftest_junctions(const char *dir)
{
    static const char *const names[2] = {"J1", "J2"};
    const size_t nv = 90 * 40;
    float *bv = (float *)malloc(nv * 3 * sizeof *bv);
    double *buv = (double *)calloc(nv * 2, sizeof *buv);
    int32_t *bch = (int32_t *)malloc(nv * sizeof *bch), fz[3] = {0, 1, 40};
    char bvm[800], bcp[800], cert[800], job[800], join_json[900], cdir[800], cjob[900];
    CloseupJoinStats st;
    CloseupConsensusStats cs;
    size_t i = 0;
    int r = 0, x = 0, fails = 0;
    FILE *f = NULL;
    memset(&st, 0, sizeof st);
    memset(&cs, 0, sizeof cs);
    if (bv == NULL || buv == NULL || bch == NULL) { free(bv); free(buv); free(bch); return 1; }
    for (r = 0; r < 40; r++)
        for (x = 0; x < 100; x++) {
            if (x >= 70 && x < 80) continue;              /* the review sheet: 31 | 33 | (a gap) | 32 */
            bv[i * 3] = 100.0f; bv[i * 3 + 1] = (float)r; bv[i * 3 + 2] = (float)x;
            bch[i] = x < 30 ? 31 : x < 70 ? 33 : 32;
            i++;
        }
    snprintf(bvm, sizeof bvm, "%s/jbase.vmesh", dir);
    snprintf(bcp, sizeof bcp, "%s/jbase_chart.i32", dir);
    snprintf(cert, sizeof cert, "%s/jhits.csv", dir);
    snprintf(job, sizeof job, "%s/job_j.json", dir);
    snprintf(join_json, sizeof join_json, "%s/out_j/join_b10.json", dir);
    snprintf(cdir, sizeof cdir, "%s/cons_j", dir);
    snprintf(cjob, sizeof cjob, "%s/cons_j/join_job.json", dir);
    if (i != nv || cj_write_closeup(dir, "J1", 0, 60, cj_z_flat, 0, 41) != 0 || cj_write_closeup(dir, "J2", 40, 100, cj_z_flat, 40, 42) != 0 ||
        MeshBin_write_uv64(bvm, bv, nv, fz, 1, buv) != 0 || cj_write_bytes(bcp, bch, nv * sizeof *bch) != 0 || (f = fopen(cert, "w")) == NULL) {
        fprintf(stderr, "[selftest] closeup_join FAIL: junction fixtures\n");
        free(bv); free(buv); free(bch);
        return 1;
    }
    fprintf(f, "chart_a,chart_b\n31,32\n32,31\n31,32\n");
    fclose(f);
    free(bv); free(buv); free(bch);
    {   /* the close-ups' own chart labels (J1: 41, J2: 42 on every vertex), for the consensus's held_ids */
        int32_t *lj = (int32_t *)malloc(2400 * sizeof *lj);
        char lp[900];
        int q = 0, bad = lj == NULL;
        for (q = 0; q < 2 && !bad; q++) {
            int v = 0;
            for (v = 0; v < 2400; v++) lj[v] = q == 0 ? 41 : 42;
            snprintf(lp, sizeof lp, "%s/%s_surface_chart.i32", dir, names[q]);
            bad = cj_write_bytes(lp, lj, 2400 * sizeof *lj) != 0;
        }
        free(lj);
        if (bad) { fprintf(stderr, "[selftest] closeup_join FAIL: junction label fixtures\n"); return 1; }
    }
    if (cj_write_job_charts(job, dir, "out_j", cert, bvm, bcp, names, 2) != 0 || CloseupJoin_run(job, &st) != 0 || st.joins != 1 ||
        st.refused_certified != 1 || st.groups_multi != 0) {
        fprintf(stderr, "[selftest] closeup_join FAIL: junction case before the consensus: %zu joins, %zu refused by the certificate, "
                        "%zu groups of >= 2 (want 1, 1, 0)\n", st.joins, st.refused_certified, st.groups_multi);
        fails++;
    }
    if (CloseupJoin_consensus(job, join_json, cdir, 0.8, &cs) != 0 || cs.clusters != 1 || cs.junction_conflicts != 1 ||
        cs.junction_charts != 1 || cs.junction_points != 840 || cs.dropped != 840) {
        fprintf(stderr, "[selftest] closeup_join FAIL: junctions: %zu clusters, %zu conflicts, %zu charts and %zu points given up, %zu "
                        "dropped (want 1, 1, 1, 840, 840)\n", cs.clusters, cs.junction_conflicts, cs.junction_charts, cs.junction_points,
                cs.dropped);
        fails++;
    }
    if (CloseupJoin_run(cjob, &st) != 0 || st.groups_multi != 1 || st.refused_certified != 0) {
        fprintf(stderr, "[selftest] closeup_join FAIL: junctions resolved but %zu groups of >= 2, %zu refused by the certificate "
                        "(want 1, 0)\n", st.groups_multi, st.refused_certified);
        fails++;
    }
    {   /* the members' charts as cleaned: J1 holds 31 and 33, J2 only 33 (32 went with the cover) */
        static const int32_t want1[2] = {31, 33}, want2[1] = {33};
        uint8_t *b1 = NULL, *b2 = NULL;
        size_t n1 = 0, n2 = 0;
        char c1[900], c2[900];
        snprintf(c1, sizeof c1, "%s/cons_j/clean/J1_charts.i32", dir);
        snprintf(c2, sizeof c2, "%s/cons_j/clean/J2_charts.i32", dir);
        if (cj_read_file(c1, &b1, &n1) != 0 || cj_read_file(c2, &b2, &n2) != 0 || n1 != sizeof want1 || n2 != sizeof want2 ||
            memcmp(b1, want1, sizeof want1) != 0 || memcmp(b2, want2, sizeof want2) != 0) {
            fprintf(stderr, "[selftest] closeup_join FAIL: the cleaned members' chart lists (%zu, %zu bytes)\n", n1, n2);
            fails++;
        }
        free(b1); free(b2);
    }
    {   /* the members' held ids by their own labels: J1 {41}, J2 {42} (J2's kept points still all carry 42) */
        static const int32_t w1[1] = {41}, w2[1] = {42};
        uint8_t *b1 = NULL, *b2 = NULL;
        size_t n1 = 0, n2 = 0;
        char c1[900], c2[900];
        snprintf(c1, sizeof c1, "%s/cons_j/clean/J1_held_ids.i32", dir);
        snprintf(c2, sizeof c2, "%s/cons_j/clean/J2_held_ids.i32", dir);
        if (cj_read_file(c1, &b1, &n1) != 0 || cj_read_file(c2, &b2, &n2) != 0 || n1 != sizeof w1 || n2 != sizeof w2 ||
            memcmp(b1, w1, sizeof w1) != 0 || memcmp(b2, w2, sizeof w2) != 0) {
            fprintf(stderr, "[selftest] closeup_join FAIL: the members' held ids (%zu, %zu bytes)\n", n1, n2);
            fails++;
        }
        free(b1); free(b2);
    }
    return fails;
}

static double cj_z_far(int x) { (void)x; return 300.0; }

/* Own certified pairs.  K1 (x 0..59) and K2 (x 30..89) are one plane and one cluster; K1's labels are 61 (x < 40: 1600
 * points) and 62 (x >= 40: 800), certified a layer apart (6 vox) -- the cut between them leaves 62's 800 points.  K2 holds 63
 * (x < 70) and 64 (x >= 70), certified only at 3 vox (= layer_vox: one surface twice): both stay.  S (x 0..59, 200 vox away:
 * in no cluster) holds 71 (x < 35: 1400), 72 (35..44: 400) and 74 (x >= 45: 600) in a row, 71-72 certified 9 vox apart: the
 * narrowest cut is between 71 and 72, and the far side is 72 AND 74 (1000 points, two charts), not the lighter chart alone.
 * The review sheet lies far from all (no pair across members).  */
static int cj_selftest_self(const char *dir)
{
    static const char *const names[3] = {"K1", "K2", "S"};
    static const int x0[3] = {0, 30, 0};
    float bv[9] = {900.0f, 0.0f, 0.0f, 900.0f, 0.0f, 1.0f, 900.0f, 1.0f, 0.0f};
    double buv[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    int32_t bch[3] = {61, 62, 71}, fz[3] = {0, 1, 2}, *lj = NULL;
    char bvm[800], bcp[800], cert[800], job[800], join_json[900], cdir[800], p[900];
    CloseupJoinStats st;
    CloseupConsensusStats cs;
    int q = 0, fails = 0, bad = 0;
    FILE *f = NULL;
    memset(&st, 0, sizeof st);
    memset(&cs, 0, sizeof cs);
    snprintf(bvm, sizeof bvm, "%s/sbase.vmesh", dir);
    snprintf(bcp, sizeof bcp, "%s/sbase_chart.i32", dir);
    snprintf(cert, sizeof cert, "%s/shits.csv", dir);
    snprintf(job, sizeof job, "%s/job_s.json", dir);
    snprintf(join_json, sizeof join_json, "%s/out_s/join_b10.json", dir);
    snprintf(cdir, sizeof cdir, "%s/cons_s", dir);
    lj = (int32_t *)malloc(2400 * sizeof *lj);
    bad = lj == NULL || cj_write_closeup(dir, "K1", 0, 60, cj_z_flat, 0, 61) != 0 || cj_write_closeup(dir, "K2", 30, 90, cj_z_flat, 30, 63) != 0 ||
          cj_write_closeup(dir, "S", 0, 60, cj_z_far, 0, 71) != 0 || MeshBin_write_uv64(bvm, bv, 3, fz, 1, buv) != 0 ||
          cj_write_bytes(bcp, bch, sizeof bch) != 0 || (f = fopen(cert, "w")) == NULL;
    if (f != NULL) {
        fprintf(f, "chart_a,chart_b,distance\n61,62,6\n62,61,6\n61,62,6\n71,72,9\n72,71,9\n71,72,9\n63,64,3\n64,63,3\n63,64,3\n");
        fclose(f);
    }
    for (q = 0; q < 3 && !bad; q++) {               /* the labels, row-major over (y, x - x0) as cj_write_closeup lays them */
        int v = 0;
        for (v = 0; v < 2400; v++) {
            const int x = x0[q] + v % 60;
            lj[v] = q == 0 ? (x < 40 ? 61 : 62) : q == 1 ? (x < 70 ? 63 : 64) : (x < 35 ? 71 : x < 45 ? 72 : 74);
        }
        snprintf(p, sizeof p, "%s/%s_surface_chart.i32", dir, names[q]);
        bad = cj_write_bytes(p, lj, 2400 * sizeof *lj) != 0;
    }
    free(lj);
    if (bad || cj_write_job_charts(job, dir, "out_s", cert, bvm, bcp, names, 3) != 0) {
        fprintf(stderr, "[selftest] closeup_join FAIL: own-pair fixtures\n");
        return 1;
    }
    if (CloseupJoin_run(job, &st) != 0 || st.groups_multi != 1) {
        fprintf(stderr, "[selftest] closeup_join FAIL: own pairs: K1 + K2 not one group (%zu groups of >= 2)\n", st.groups_multi);
        fails++;
    }
    if (CloseupJoin_consensus(job, join_json, cdir, 0.8, &cs) != 0 || cs.clusters != 1 || cs.members != 2 || cs.self_pairs != 2 ||
        cs.self_charts != 3 || cs.self_points != 1800 || cs.singles != 1 || cs.singles_cleaned != 1 || cs.dropped != 800) {
        fprintf(stderr, "[selftest] closeup_join FAIL: own pairs: %zu clusters of %zu, %zu pairs, %zu charts and %zu points given up, %zu "
                        "singles (%zu cleaned), %zu dropped in the cluster (want 1 of 2, 2, 3, 1800, 1 (1), 800)\n", cs.clusters, cs.members,
                cs.self_pairs, cs.self_charts, cs.self_points, cs.singles, cs.singles_cleaned, cs.dropped);
        fails++;
    }
    for (q = 0; q < 3; q++) {   /* the cleaned attributes (K2: none) and the held ids (K2: both, its pair within layer_vox) */
        static const size_t want_zero[3] = {800, 0, 1000};
        static const int32_t want_id[3][2] = {{61, -1}, {63, 64}, {71, -1}};
        const size_t want_n = q == 1 ? 2 : 1;
        uint8_t *b = NULL;
        size_t n = 0, z = 0, i = 0;
        snprintf(p, sizeof p, "%s/clean/%s_surface_attr.u8", cdir, names[q]);
        if (cj_read_file(p, &b, &n) == 0) for (i = 0; i < n; i++) z += b[i] == 0;
        else if (want_zero[q] == 0) n = 2400;
        if (n != 2400 || z != want_zero[q]) {
            fprintf(stderr, "[selftest] closeup_join FAIL: own pairs: %s's cleaned attributes: %zu of %zu taken away (want %zu)\n",
                    names[q], z, n, want_zero[q]);
            fails++;
        }
        free(b);
        b = NULL;
        snprintf(p, sizeof p, "%s/clean/%s_held_ids.i32", cdir, names[q]);
        if (cj_read_file(p, &b, &n) != 0 || n != want_n * sizeof(int32_t) || memcmp(b, want_id[q], n) != 0) {
            fprintf(stderr, "[selftest] closeup_join FAIL: own pairs: %s's held ids (%zu bytes; want %zu ids from %d)\n", names[q], n, want_n,
                    (int)want_id[q][0]);
            fails++;
        }
        free(b);
    }
    {   /* the strict join's job takes S's cleaned attributes */
        uint8_t *b = NULL;
        size_t n = 0;
        uint8_t *z = NULL;
        snprintf(p, sizeof p, "%s/join_job.json", cdir);
        if (cj_read_file(p, &b, &n) == 0 && (z = (uint8_t *)realloc(b, n + 1)) != NULL) { b = z; b[n] = 0; }
        if (z == NULL || n == 0 || strstr((const char *)b, "clean/S_surface_attr.u8") == NULL) {
            fprintf(stderr, "[selftest] closeup_join FAIL: own pairs: the strict join's job lacks S's cleaned attributes\n");
            fails++;
        }
        free(b);
    }
    return fails;
}

/* A join's remainder: the joined surface R_J covers x 0..39 of the plane, the member R_M x 0..59.  The member keeps the
 * columns farther than 1.5 vox from the joined surface (x >= 41: 760 points) and gives up the rest (1640); with no joined
 * data at all it keeps everything. */
static int cj_selftest_remainder(const char *dir)
{
    char j[800], mb[800], out[900];
    uint8_t *b = NULL;
    size_t kept = 0, taken = 0, n = 0, i = 0, zeros = 0, ok_cols = 1;
    int fails = 0;
    snprintf(j, sizeof j, "%s/R_J", dir);
    snprintf(mb, sizeof mb, "%s/R_M", dir);
    snprintf(out, sizeof out, "%s/R_M_remainder_attr.u8", dir);
    if (cj_write_closeup(dir, "R_J", 0, 40, cj_z_flat, 0, 81) != 0 || cj_write_closeup(dir, "R_M", 0, 60, cj_z_flat, 0, 82) != 0) {
        fprintf(stderr, "[selftest] closeup_join FAIL: remainder fixtures\n");
        return 1;
    }
    if (CloseupJoin_remainder(j, mb, NULL, out, 1.5, &kept, &taken) != 0 || kept != 760 || taken != 1640) {
        fprintf(stderr, "[selftest] closeup_join FAIL: remainder kept %zu, taken %zu (want 760, 1640)\n", kept, taken);
        fails++;
    }
    if (cj_read_file(out, &b, &n) != 0 || n != 2400) {
        fprintf(stderr, "[selftest] closeup_join FAIL: remainder attributes (%zu bytes)\n", n);
        fails++;
    } else {
        for (i = 0; i < n; i++) {                       /* row-major (y, x): x = i % 60 */
            zeros += b[i] == 0;
            if ((i % 60 >= 41) != (b[i] == 1)) ok_cols = 0;
        }
        if (zeros != 1640 || !ok_cols) {
            fprintf(stderr, "[selftest] closeup_join FAIL: remainder attributes (%zu taken away, columns %s)\n", zeros,
                    ok_cols ? "right" : "wrong");
            fails++;
        }
    }
    free(b);
    b = NULL;
    {   /* a joined surface with no data: the member keeps all of it */
        char ja[900];
        uint8_t z[2400];
        memset(z, 2, sizeof z);
        snprintf(ja, sizeof ja, "%s/R_J_surface_attr.u8", dir);
        if (cj_write_bytes(ja, z, 1600) != 0 || CloseupJoin_remainder(j, mb, NULL, out, 1.5, &kept, &taken) != 0 || kept != 2400 ||
            taken != 0) {
            fprintf(stderr, "[selftest] closeup_join FAIL: remainder of a joined surface without data (kept %zu, taken %zu)\n", kept,
                    taken);
            fails++;
        }
    }
    return fails;
}

/* A (x 0..59) and B (x 40..99) are one plane, joined (their 20-column overlap agrees); C (x 30..89) is fused with them up
 * to x 47 and then a wrap (10 vox) away: it shares papyrus with both and disagrees -- never joined, and it keeps them
 * from chaining nothing (it is alone).  The stitch job places B 40 columns right of A.  With the certificate holding A's
 * chart and B's a layer apart, the A-B merge is refused. */
int CloseupJoin_selftest(void)
{
    char dir[512], job[700], cert[700], path[900];
    CloseupJoinStats st;
    int fails = 0;
    Arena_T a = NULL;
    const JsonValue *j = NULL, *g = NULL;
    const char *err = NULL;
    FILE *f = NULL;
    if (ves_selftest_dir(dir, sizeof dir, "closeup_join") != 0) return 1;
    if (cj_write_closeup(dir, "A", 0, 60, cj_z_flat, 0, 1) != 0 || cj_write_closeup(dir, "B", 40, 100, cj_z_flat, 40, 2) != 0 ||
        cj_write_closeup(dir, "C", 30, 90, cj_z_part, 30, 3) != 0) {
        fprintf(stderr, "[selftest] closeup_join FAIL: fixtures\n");
        return 1;
    }
    snprintf(job, sizeof job, "%s/job.json", dir);
    if (cj_write_job(job, dir, NULL) != 0 || CloseupJoin_run(job, &st) != 0) { fprintf(stderr, "[selftest] closeup_join FAIL: run\n"); return 1; }
    if (st.joins != 1 || st.groups_multi != 1 || st.sharing != 3) {
        fprintf(stderr, "[selftest] closeup_join FAIL: %zu pairs share papyrus, %zu joins, %zu groups of >= 2 (want 3, 1, 1)\n",
                st.sharing, st.joins, st.groups_multi);
        fails++;
    }
    a = Arena_new();
    snprintf(path, sizeof path, "%s/out/stitch/stitch_g0.json", dir);
    j = a != NULL ? Json_parse_file(a, path, &err) : NULL;
    g = j != NULL ? Json_object_get(j, "members") : NULL;
    if (g == NULL || Json_array_len(g) != 2) {
        fprintf(stderr, "[selftest] closeup_join FAIL: stitch job\n");
        fails++;
    } else {
        const JsonValue *m0 = Json_object_get(Json_array_get(g, 0), "grid_to_canvas");
        const JsonValue *m1 = Json_object_get(Json_array_get(g, 1), "grid_to_canvas");
        const char *c0 = Json_as_string(Json_object_get(Json_array_get(g, 0), "cid"));
        const double t0 = Json_as_double(Json_array_get(Json_array_get(m0, 1), 2), NAN);
        const double t1 = Json_as_double(Json_array_get(Json_array_get(m1, 1), 2), NAN);
        const double r00 = Json_as_double(Json_array_get(Json_array_get(m1, 0), 0), NAN);
        /* members by size: A and B have one size; whichever is first, the other sits 40 columns from it */
        const double dt = (c0 != NULL && strcmp(c0, "A") == 0) ? t1 - t0 : t0 - t1;
        if (!(fabs(dt - 40.0) < 0.01) || !(fabs(r00 - 1.0) < 1e-6)) {
            fprintf(stderr, "[selftest] closeup_join FAIL: B sits %.4f columns from A (want 40), rotation %.6f\n", dt, r00);
            fails++;
        }
    }
    Arena_dispose(&a);
    /* the certificate: A's chart 1 and B's chart 2 seen a layer apart (3 hits) */
    snprintf(cert, sizeof cert, "%s/hits.csv", dir);
    f = fopen(cert, "w");
    if (f == NULL) return 1;
    fprintf(f, "chart_a,chart_b,distance\n1,2,9\n2,1,9\n1,2,8\n");
    fclose(f);
    snprintf(job, sizeof job, "%s/job_cert.json", dir);
    if (cj_write_job(job, dir, cert) != 0 || CloseupJoin_run(job, &st) != 0 || st.refused_certified != 1 || st.groups_multi != 0) {
        fprintf(stderr, "[selftest] closeup_join FAIL: certificate (refused %zu, groups of >= 2 %zu)\n", st.refused_certified,
                st.groups_multi);
        fails++;
    }
    /* the compact certificate (--certificate-pairs): of 1-2 (3 hits), 4-5 (2), a self pair and a negative id, only 1-2 is
     * written, once; read at min_hits 1 it refuses the A-B merge as the full certificate does at 3 */
    {
        char hits[760], compact[760], row[256];
        FILE *fh = NULL;
        int rows = 0, one_two = 0;
        snprintf(hits, sizeof hits, "%s/hits_mixed.csv", dir);
        snprintf(compact, sizeof compact, "%s/hits_compact.csv", dir);
        fh = fopen(hits, "w");
        if (fh == NULL) return 1;
        fprintf(fh, "chart_a,chart_b,distance\n1,2,9\n2,1,9\n5,4,9\n1,2,8\n4,5,9\n7,7,9\n7,7,9\n7,7,9\n-1,3,9\n-1,3,9\n-1,3,9\n");
        fclose(fh);
        if (CloseupJoin_certificate_pairs(hits, 3, compact) != 0 || (fh = fopen(compact, "r")) == NULL) {
            fprintf(stderr, "[selftest] closeup_join FAIL: compact certificate not written\n");
            fails++;
        } else {
            if (fgets(row, sizeof row, fh) == NULL || strncmp(row, "chart_a,chart_b,hits", 20) != 0) rows = -100;
            while (fgets(row, sizeof row, fh) != NULL) {
                rows++;
                if (strncmp(row, "1,2,3", 5) == 0) one_two++;
            }
            fclose(fh);
            if (rows != 1 || one_two != 1) {
                fprintf(stderr, "[selftest] closeup_join FAIL: compact certificate holds %d rows, 1-2 %d times (want 1, 1)\n", rows,
                        one_two);
                fails++;
            }
            snprintf(job, sizeof job, "%s/job_compact.json", dir);
            if (cj_write_job_hits(job, dir, compact, 1) != 0 || CloseupJoin_run(job, &st) != 0 || st.refused_certified != 1 ||
                st.groups_multi != 0) {
                fprintf(stderr, "[selftest] closeup_join FAIL: compact certificate at min_hits 1 (refused %zu, groups of >= 2 %zu)\n",
                        st.refused_certified, st.groups_multi);
                fails++;
            }
            {   /* its "hits" column counts: read at min_hits 3 it is the full certificate's pairs at 3 (1-2), at 4 none */
                uint64_t *kf = NULL, *kc = NULL, *k4 = NULL;
                size_t nf = 0, nc = 0, n4 = 0;
                if (cj_load_cert(hits, 3, &kf, &nf) != 0 || cj_load_cert(compact, 3, &kc, &nc) != 0 ||
                    cj_load_cert(compact, 4, &k4, &n4) != 0 || nf != 1 || nc != 1 || kf[0] != kc[0] || kc[0] != cj_pair(1, 2) ||
                    n4 != 0) {
                    fprintf(stderr, "[selftest] closeup_join FAIL: the compact certificate's hits (%zu, %zu pairs at 3; %zu at 4; want "
                                    "1, 1, 0)\n", nf, nc, n4);
                    fails++;
                }
                free(kf); free(kc); free(k4);
            }
        }
    }
    /* the stack gate: the same certificate, but the merges decided by the union's stacking -- A and B are one plane (no
     * stacking): merged; C still refused (a cross pair on another layer) */
    {
        FILE *fs = NULL;
        Arena_T b = NULL;
        const JsonValue *jo = NULL;
        snprintf(path, sizeof path, "%s/job_stack.json", dir);
        fs = fopen(path, "w");
        if (fs == NULL) return 1;
        fprintf(fs, "{\"out\": \"%s/out_stack\", \"stack_gate\": 0.005, \"certificate\": \"%s\", \"closeups\": [", dir, cert);
        fprintf(fs, "{\"cid\": \"A\", \"final\": \"%s/A\", \"segment\": \"%s/A_seg\", \"seed_chart\": \"%s/A_seed_chart.i32\", "
                    "\"seed_attr\": \"%s/A_surface_attr.u8\"}, ", dir, dir, dir, dir);
        fprintf(fs, "{\"cid\": \"B\", \"final\": \"%s/B\", \"segment\": \"%s/B_seg\", \"seed_chart\": \"%s/B_seed_chart.i32\", "
                    "\"seed_attr\": \"%s/B_surface_attr.u8\"}, ", dir, dir, dir, dir);
        fprintf(fs, "{\"cid\": \"C\", \"final\": \"%s/C\", \"segment\": \"%s/C_seg\", \"seed_chart\": \"%s/C_seed_chart.i32\", "
                    "\"seed_attr\": \"%s/C_surface_attr.u8\"}]}\n", dir, dir, dir, dir);
        fclose(fs);
        if (CloseupJoin_run(path, &st) != 0 || st.groups_multi != 1 || st.refused_certified != 0) {
            fprintf(stderr, "[selftest] closeup_join FAIL: stack gate (%zu groups of >= 2, %zu certificate refusals; want 1, 0)\n",
                    st.groups_multi, st.refused_certified);
            fails++;
        }
        b = Arena_new();
        snprintf(path, sizeof path, "%s/out_stack/join_b10.json", dir);
        jo = b != NULL ? Json_parse_file(b, path, &err) : NULL;
        if (jo == NULL || Json_member_long(jo, "refused_stacked", -1) != 0) {
            fprintf(stderr, "[selftest] closeup_join FAIL: stack gate report\n");
            fails++;
        }
        Arena_dispose(&b);
    }
    /* consensus: E1 (x 0..59), E2 (x 20..79) one plane; E3 (x 10..69) on it but a wrap away over x 30..37 -- it agrees with
     * each on ~84% of their overlap, so the strict join refuses it.  Both others place its stray strip on another layer:
     * those 320 points go (and nothing of E1, E2), the cleaned union is not stacked, and the strict join over the cleaned
     * close-ups makes one sheet of the three. */
    {
        static const char *const en[3] = {"E1", "E2", "E3"};
        char cj[700], cdir[700], join_json[800];
        CloseupConsensusStats cs;
        if (cj_write_closeup(dir, "E1", 0, 60, cj_z_flat, 0, 11) != 0 || cj_write_closeup(dir, "E2", 20, 80, cj_z_flat, 20, 12) != 0 ||
            cj_write_closeup(dir, "E3", 10, 70, cj_z_stray, 10, 13) != 0) {
            fprintf(stderr, "[selftest] closeup_join FAIL: consensus fixtures\n");
            return 1;
        }
        snprintf(job, sizeof job, "%s/job_e.json", dir);
        snprintf(join_json, sizeof join_json, "%s/out_e/join_b10.json", dir);
        snprintf(cdir, sizeof cdir, "%s/cons", dir);
        snprintf(cj, sizeof cj, "%s/cons/join_job.json", dir);
        if (cj_write_job_n(job, dir, "out_e", NULL, en, 3) != 0 || CloseupJoin_run(job, &st) != 0 || st.groups_multi != 1 || st.joins != 1) {
            fprintf(stderr, "[selftest] closeup_join FAIL: before the consensus %zu joins, %zu groups of >= 2 (want 1, 1: E1 + E2)\n",
                    st.joins, st.groups_multi);
            fails++;
        }
        if (CloseupJoin_consensus(job, join_json, cdir, 0.8, &cs) != 0 || cs.clusters != 1 || cs.members != 3 ||
            cs.dropped < 300 || cs.dropped > 340) {
            fprintf(stderr, "[selftest] closeup_join FAIL: consensus %zu clusters, %zu members, %zu of %zu points dropped (want 1, 3, ~320)\n",
                    cs.clusters, cs.members, cs.dropped, cs.points);
            fails++;
        }
        {   /* the charts a close-up holds by geometry: a review sheet of E1 (chart 11) and E3 (13; its stray strip 14) --
             * E3 as grown holds 13 and 14, cleaned 13 and not 14 */
            const size_t nv = 60 * 40 * 2;
            float *bvv = (float *)malloc(nv * 3 * sizeof *bvv);
            double *buv = (double *)calloc(nv * 2, sizeof *buv);
            int32_t *bch = (int32_t *)malloc(nv * sizeof *bch), fz[3] = {0, 2, 120};   /* one face: the mesh format wants faces */
            char bvm[800], bcp[800], cattr[800];
            CjBase base;
            CjCloseup e3;
            CjData d3;
            CjSet s3;
            size_t i = 0;
            int r = 0, c = 0, ok = 1;
            memset(&base, 0, sizeof base); memset(&e3, 0, sizeof e3); memset(&d3, 0, sizeof d3); memset(&s3, 0, sizeof s3);
            if (bvv == NULL || buv == NULL || bch == NULL) ok = 0;
            for (r = 0; ok && r < 40; r++)
                for (c = 0; c < 60; c++) {
                    const int x3 = 10 + c;
                    bvv[i * 3] = 100.0f; bvv[i * 3 + 1] = (float)r; bvv[i * 3 + 2] = (float)c; bch[i] = 11; i++;
                    bvv[i * 3] = (float)cj_z_stray(x3); bvv[i * 3 + 1] = (float)r; bvv[i * 3 + 2] = (float)x3;
                    bch[i] = x3 >= 30 && x3 <= 37 ? 14 : 13; i++;
                }
            snprintf(bvm, sizeof bvm, "%s/base.vmesh", dir);
            snprintf(bcp, sizeof bcp, "%s/base_chart.i32", dir);
            snprintf(cattr, sizeof cattr, "%s/cons/clean/E3_surface_attr.u8", dir);
            if (!ok || MeshBin_write_uv64(bvm, bvv, nv, fz, 1, buv) != 0 || cj_write_bytes(bcp, bch, nv * sizeof *bch) != 0 ||
                cj_base_load(bvm, bcp, &base) != 0) {
                fprintf(stderr, "[selftest] closeup_join FAIL: the review sheet fixture\n");
                fails++;
            } else {
                char fin[800], seg[800];
                snprintf(fin, sizeof fin, "%s/E3", dir);
                snprintf(seg, sizeof seg, "%s/E3_seg", dir);
                e3.cid = "E3"; e3.final = fin; e3.segment = seg;
                for (r = 0; r < 2; r++) {                     /* 0: as grown, 1: cleaned */
                    e3.attr = r ? cattr : NULL;
                    if (cj_load(&e3, &d3) != 0 || cj_member_charts_geo(&base, &d3, &s3) != 0) { fails++; break; }
                    if (!cj_set_has(&s3, 13) || cj_set_has(&s3, 14) != !r) {
                        fprintf(stderr, "[selftest] closeup_join FAIL: E3 %s holds 13: %d, 14: %d (want 1, %d)\n", r ? "cleaned" : "as grown",
                                cj_set_has(&s3, 13), cj_set_has(&s3, 14), !r);
                        fails++;
                    }
                    free(s3.id); memset(&s3, 0, sizeof s3);
                    cj_free_data(&d3);
                }
            }
            cj_base_free(&base);
            free(bvv); free(buv); free(bch);
        }
        if (CloseupJoin_run(cj, &st) != 0 || st.groups_multi != 1 || st.joins != 3) {
            fprintf(stderr, "[selftest] closeup_join FAIL: after the consensus %zu joins, %zu groups of >= 2 (want 3, 1)\n",
                    st.joins, st.groups_multi);
            fails++;
        } else {
            Arena_T b = Arena_new();
            const JsonValue *jj = NULL;
            snprintf(path, sizeof path, "%s/cons/join_b10.json", dir);
            jj = b != NULL ? Json_parse_file(b, path, &err) : NULL;
            if (jj == NULL || Json_member_long(Json_array_get(Json_object_get(jj, "groups"), 0), "closeups", 0) != 3) {
                fprintf(stderr, "[selftest] closeup_join FAIL: the cleaned close-ups are not one group of 3\n");
                fails++;
            }
            Arena_dispose(&b);
        }
    }
    fails += cj_selftest_junctions(dir);
    fails += cj_selftest_self(dir);
    fails += cj_selftest_remainder(dir);
    fails += cj_selftest_decode(dir);
    if (fails == 0) ves_selftest_clean(dir);
    fprintf(stderr, "[selftest] closeup_join: %s\n", fails ? "FAIL" : "ok");
    return fails ? 1 : 0;
}
