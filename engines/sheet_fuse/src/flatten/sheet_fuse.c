/* sheet_fuse.c -- every region of an assembled sheet made ONE solid surface, the close-up's way (see sheet_fuse.h). */
#include "sheet_fuse.h"
#include "closeup_surface.h"
#include "slim_refine.h"
#include "tifxyz_bridge.h"
#include "uv_untangle.h"
#include "sparse_solve.h"
#include "../common/arena.h"
#include "../common/pipeline_constants.h"
#include "../common/ves_platform.h"
#include "../common/ves_png.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#define SF_KEY_OFF ((int64_t)1 << 20)   /* cell indices in [-2^20, 2^20): 21 bits each */

/* ------------------------------------------------------------------------------------------------- the guard */

typedef struct SfGuardPt { int64_t key; int32_t region; float p[3]; } SfGuardPt;
struct SheetFuseGuard { SfGuardPt *pt; size_t n; double cell; const int32_t *group; size_t ngroup; };

static int64_t sf_cell(double x, double cell) { return (int64_t)floor(x / cell); }

static int64_t sf_key(int64_t cz, int64_t cy, int64_t cx)
{
    return ((cz + SF_KEY_OFF) << 42) | ((cy + SF_KEY_OFF) << 21) | (cx + SF_KEY_OFF);
}

static uint64_t sf_mix(uint64_t x)
{
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33;
    return x;
}

static int sf_guard_cmp(const void *x, const void *y)
{
    const SfGuardPt *a = (const SfGuardPt *)x, *b = (const SfGuardPt *)y;
    if (a->key != b->key) return a->key < b->key ? -1 : 1;
    return (a->region > b->region) - (a->region < b->region);
}

int SheetFuseGuard_build(const float *pts, const int32_t *region, size_t n, double cell_vox, SheetFuseGuard **out)
{
    SheetFuseGuard *g = NULL;
    uint64_t *slot = NULL;
    size_t cap = 1024, mask = 0, k = 0, used = 0, pcap = 0;
    *out = NULL;
    if (!(cell_vox > 0.0)) return -1;
    g = (SheetFuseGuard *)calloc(1, sizeof *g);
    if (g == NULL) return -1;
    g->cell = cell_vox;
    while (cap < n / 2 + 1024) cap *= 2;
    mask = cap - 1;
    slot = (uint64_t *)calloc(cap, sizeof *slot);
    pcap = cap / 2;
    g->pt = (SfGuardPt *)malloc(pcap * sizeof *g->pt);
    if (slot == NULL || g->pt == NULL) goto fail;
    for (k = 0; k < n; k++) {
        const float *p = pts + 3 * k;
        int64_t key = 0;
        uint64_t h = 0;
        if (!isfinite(p[0]) || !isfinite(p[1]) || !isfinite(p[2]) || region[k] < 0) continue;
        key = sf_key(sf_cell(p[0], cell_vox), sf_cell(p[1], cell_vox), sf_cell(p[2], cell_vox));
        h = sf_mix((uint64_t)key ^ ((uint64_t)(uint32_t)region[k] * 0x9e3779b97f4a7c15ULL)) & mask;
        for (;;) {
            if (slot[h] == 0) break;
            if (g->pt[slot[h] - 1].key == key && g->pt[slot[h] - 1].region == region[k]) break;
            h = (h + 1) & mask;
        }
        if (slot[h] != 0) continue;                       /* (cell, region) already kept */
        if (used == pcap) {                               /* load 1/2: grow the table and the points */
            size_t ncap = cap * 2, q = 0;
            uint64_t *ns = (uint64_t *)calloc(ncap, sizeof *ns);
            SfGuardPt *np = (SfGuardPt *)realloc(g->pt, (ncap / 2) * sizeof *np);
            if (ns == NULL || np == NULL) { free(ns); if (np) g->pt = np; goto fail; }
            g->pt = np;
            for (q = 0; q < used; q++) {
                uint64_t hh = sf_mix((uint64_t)g->pt[q].key ^ ((uint64_t)(uint32_t)g->pt[q].region * 0x9e3779b97f4a7c15ULL))
                              & (ncap - 1);
                while (ns[hh] != 0) hh = (hh + 1) & (ncap - 1);
                ns[hh] = q + 1;
            }
            free(slot); slot = ns; cap = ncap; mask = cap - 1; pcap = cap / 2;
            h = sf_mix((uint64_t)key ^ ((uint64_t)(uint32_t)region[k] * 0x9e3779b97f4a7c15ULL)) & mask;
            while (slot[h] != 0) h = (h + 1) & mask;
        }
        g->pt[used].key = key; g->pt[used].region = region[k];
        g->pt[used].p[0] = p[0]; g->pt[used].p[1] = p[1]; g->pt[used].p[2] = p[2];
        slot[h] = used + 1;
        used++;
    }
    free(slot); slot = NULL;
    g->n = used;
    if (used > 1) qsort(g->pt, used, sizeof *g->pt, sf_guard_cmp);
    *out = g;
    return 0;
fail:
    free(slot);
    if (g != NULL) { free(g->pt); free(g); }
    return -1;
}

void SheetFuseGuard_set_groups(SheetFuseGuard *g, const int32_t *group_of, size_t n)
{
    if (g == NULL) return;
    g->group = group_of; g->ngroup = group_of != NULL ? n : 0;
}

void SheetFuseGuard_free(SheetFuseGuard **g)
{
    if (g == NULL || *g == NULL) return;
    free((*g)->pt); free(*g); *g = NULL;
}

static size_t sf_lower(const SfGuardPt *pt, size_t n, int64_t key)
{
    size_t lo = 0, hi = n;
    while (lo < hi) { size_t mid = lo + (hi - lo) / 2; if (pt[mid].key < key) lo = mid + 1; else hi = mid; }
    return lo;
}

int SheetFuseGuard_near(const SheetFuseGuard *g, const float p[3], int32_t self, double r, const float *nrm,
                        double *offset)
{
    int64_t c0[3], c1[3], cz = 0, cy = 0;
    double best = INFINITY, best_off = INFINITY;
    int found = 0, d = 0;
    if (g == NULL || g->n == 0 || !(r > 0.0)) return 0;
    for (d = 0; d < 3; d++) { c0[d] = sf_cell((double)p[d] - r, g->cell); c1[d] = sf_cell((double)p[d] + r, g->cell); }
    for (cz = c0[0]; cz <= c1[0]; cz++)
        for (cy = c0[1]; cy <= c1[1]; cy++) {
            const int64_t klo = sf_key(cz, cy, c0[2]), khi = sf_key(cz, cy, c1[2]);
            size_t a = sf_lower(g->pt, g->n, klo);
            for (; a < g->n && g->pt[a].key <= khi; a++) {
                const SfGuardPt *q = &g->pt[a];
                double dd = 0.0, e[3];
                if (q->region == self) continue;
                if (g->group != NULL && self >= 0 && (size_t)self < g->ngroup && q->region >= 0 &&
                    (size_t)q->region < g->ngroup && g->group[q->region] == g->group[self]) continue;   /* one group */
                for (d = 0; d < 3; d++) { e[d] = (double)q->p[d] - p[d]; dd += e[d] * e[d]; }
                if (dd > r * r || dd >= best) continue;
                best = dd; found = 1;
                best_off = nrm != NULL ? fabs(e[0] * nrm[0] + e[1] * nrm[1] + e[2] * nrm[2]) : sqrt(dd);
            }
        }
    if (found && offset != NULL) *offset = best_off;
    return found;
}

/* ------------------------------------------------------------------------------------------ raster metrics */

static int sf_angle_bad(const float *a, const float *b, const float *c)
{
    double e1[3], e2[3], l1 = 0.0, l2 = 0.0, dot = 0.0, cosang = 0.0;
    int d = 0;
    for (d = 0; d < 3; d++) {
        e1[d] = (double)b[d] - a[d]; e2[d] = (double)c[d] - a[d];
        l1 += e1[d] * e1[d]; l2 += e2[d] * e2[d]; dot += e1[d] * e2[d];
    }
    l1 = sqrt(l1); l2 = sqrt(l2);
    if (l1 > SHEET_FUSE_RULE_LONG || l1 < SHEET_FUSE_RULE_SHORT || l2 > SHEET_FUSE_RULE_LONG || l2 < SHEET_FUSE_RULE_SHORT)
        return 1;
    cosang = dot / (l1 * l2);
    return fabs(cosang) > SHEET_FUSE_RULE_COS;   /* the corner under 69.5 or over 110.5 degrees */
}

/* one pass of a (2r+1) window along rows (dy 0) or columns: out = any (dilate) or all (erode; outside = empty) of in */
static void sf_window(const uint8_t *in, uint8_t *out, size_t W, size_t H, long r, int rows, int erode, uint32_t *ps)
{
    const size_t n = rows ? W : H, lines = rows ? H : W, step = rows ? 1 : W, stride = rows ? W : 1;
    size_t l = 0, x = 0;
    for (l = 0; l < lines; l++) {
        const size_t base = l * stride;
        ps[0] = 0;
        for (x = 0; x < n; x++) ps[x + 1] = ps[x] + (in[base + x * step] != 0);
        for (x = 0; x < n; x++) {
            const long lo = (long)x - r, hi = (long)x + r;
            const size_t a = lo < 0 ? 0 : (size_t)lo, b = hi >= (long)n ? n - 1 : (size_t)hi;
            const uint32_t s = ps[b + 1] - ps[a];
            out[base + x * step] = erode ? (uint8_t)(lo >= 0 && hi < (long)n && s == (uint32_t)(2 * r + 1)) : (uint8_t)(s > 0);
        }
    }
}

/* the closing of a mask by a (2r+1)^2 square: every gap up to 2r px wide closes.  0, -1 on no memory */
static int sf_close(const uint8_t *in, uint8_t *out, size_t W, size_t H, long r)
{
    uint8_t *tmp = (uint8_t *)malloc(W * H ? W * H : 1);
    uint32_t *ps = (uint32_t *)malloc(((W > H ? W : H) + 1) * sizeof *ps);
    if (tmp == NULL || ps == NULL) { free(tmp); free(ps); return -1; }
    sf_window(in, tmp, W, H, r, 1, 0, ps);
    sf_window(tmp, out, W, H, r, 0, 0, ps);
    sf_window(out, tmp, W, H, r, 1, 1, ps);
    sf_window(tmp, out, W, H, r, 0, 1, ps);
    free(tmp); free(ps);
    return 0;
}

int SheetFuse_raster(const float *verts, const double *uv_in, const int32_t *faces, size_t nf, const uint8_t *vattr,
                     SheetFuseRaster *m)
{
    double *uv = NULL;   /* uv_in moved to a local integer origin (CloseupObs keeps float32 pixel centres) */
    CloseupObs o;
    CloseupObsGate gate;
    int32_t *fattr = NULL, *queue = NULL;
    uint8_t *cnt = NULL, *stk = NULL, *pa = NULL, *ext = NULL, *cl = NULL;
    float *P = NULL;
    double umin = INFINITY, vmin = INFINITY, umax = -INFINITY, vmax = -INFINITY;
    long x0 = 0, y0 = 0;
    size_t W = 0, H = 0, np = 0, k = 0, f = 0;
    int rc = -1;
    memset(m, 0, sizeof *m);
    memset(&o, 0, sizeof o);
    if (nf == 0) return 0;
    {
        size_t nvx = 0;
        double ou = INFINITY, ov = INFINITY;
        for (f = 0; f < 3 * nf; f++) if ((size_t)faces[f] + 1 > nvx) nvx = (size_t)faces[f] + 1;
        for (f = 0; f < nvx; f++) {
            if (isfinite(uv_in[2 * f]) && uv_in[2 * f] < ou) ou = uv_in[2 * f];
            if (isfinite(uv_in[2 * f + 1]) && uv_in[2 * f + 1] < ov) ov = uv_in[2 * f + 1];
        }
        if (!isfinite(ou) || !isfinite(ov)) return 0;
        ou = floor(ou); ov = floor(ov);
        uv = (double *)malloc((nvx ? nvx : 1) * 2 * sizeof *uv);
        if (uv == NULL) return -1;
        for (f = 0; f < nvx; f++) { uv[2 * f] = uv_in[2 * f] - ou; uv[2 * f + 1] = uv_in[2 * f + 1] - ov; }
    }
    for (f = 0; f < nf; f++) {
        int q = 0;
        for (q = 0; q < 3; q++) {
            const double u = uv[2 * (size_t)faces[3 * f + (size_t)q]], v = uv[2 * (size_t)faces[3 * f + (size_t)q] + 1];
            if (!isfinite(u) || !isfinite(v)) continue;
            if (u < umin) umin = u; if (u > umax) umax = u;
            if (v < vmin) vmin = v; if (v > vmax) vmax = v;
        }
    }
    if (!(umax >= umin) || !(vmax >= vmin)) { free(uv); return 0; }
    x0 = (long)floor(umin) - (SHEET_FUSE_CRACK_PX + 2); y0 = (long)floor(vmin) - (SHEET_FUSE_CRACK_PX + 2);
    W = (size_t)((long)ceil(umax) - x0 + SHEET_FUSE_CRACK_PX + 3); H = (size_t)((long)ceil(vmax) - y0 + SHEET_FUSE_CRACK_PX + 3);
    np = W * H;
    gate.stretch_ratio = 1e30; gate.stretch_floor = 1e30; gate.max_edge3d = 1e30; gate.min_scale = 0.0; gate.max_scale = 0.0;
    fattr = (int32_t *)malloc(nf * sizeof *fattr);
    if (fattr == NULL) goto done;
    for (f = 0; f < nf; f++) {      /* a face's attribute: its first vertex's (the data cells' test only) */
        fattr[f] = vattr != NULL ? (int32_t)vattr[(size_t)faces[3 * f]] : SHEET_FUSE_ATTR_SOURCE;
    }
    if (CloseupObs_add_faces(&o, verts, uv, faces, nf, NULL, fattr, &gate, NULL, NULL) != 0) goto done;
    cnt = (uint8_t *)calloc(np, 1);
    stk = (uint8_t *)calloc(np, 1);
    pa = (uint8_t *)calloc(np, 1);
    P = (float *)malloc(np * 3 * sizeof *P);
    if (cnt == NULL || stk == NULL || pa == NULL || P == NULL) goto done;
    for (k = 0; k < o.n; k++) {
        const long x = (long)floor(o.uv[2 * k]) - x0, y = (long)floor(o.uv[2 * k + 1]) - y0;
        size_t at = 0;
        if (x < 0 || y < 0 || (size_t)x >= W || (size_t)y >= H) continue;
        at = (size_t)y * W + (size_t)x;
        if (cnt[at] == 0) {
            memcpy(&P[3 * at], &o.p[3 * k], 3 * sizeof *P);
            pa[at] = (uint8_t)o.chart[k];
        } else {
            double dd = 0.0;
            int d = 0;
            for (d = 0; d < 3; d++) { double e = (double)o.p[3 * k + (size_t)d] - P[3 * at + (size_t)d]; dd += e * e; }
            if (dd > SHEET_FUSE_KEPT_VOX * SHEET_FUSE_KEPT_VOX) stk[at] = 1;
        }
        if (cnt[at] < 255) cnt[at]++;
    }
    for (k = 0; k < np; k++) { m->covered += cnt[k] > 0; m->stacked += stk[k]; }
    /* holes: after the closing by SHEET_FUSE_CRACK_PX (cracks and trim gaps up to twice that wide count as covered,
     * their pixels as crack_px), the empty pixels the border cannot reach through empty pixels (4-connected) */
    ext = (uint8_t *)calloc(np, 1);
    cl = (uint8_t *)malloc(np);
    queue = (int32_t *)malloc(np * sizeof *queue);
    if (ext == NULL || cl == NULL || queue == NULL || np > (size_t)INT32_MAX) goto done;
    for (k = 0; k < np; k++) ext[k] = cnt[k] != 0;          /* ext: the coverage mask, for the closing */
    if (sf_close(ext, cl, W, H, SHEET_FUSE_CRACK_PX) != 0) goto done;
    memset(ext, 0, np);
    {
        size_t head = 0, tail = 0, x = 0, y = 0;
        for (y = 0; y < H; y++) for (x = 0; x < W; x++) {
            if (x != 0 && y != 0 && x + 1 != W && y + 1 != H) continue;
            k = y * W + x;
            if (cl[k] || ext[k]) continue;
            ext[k] = 1; queue[tail++] = (int32_t)k;
        }
        while (head < tail) {
            const size_t at = (size_t)queue[head++], ax = at % W, ay = at / W;
            const long nb[4][2] = { { -1, 0 }, { 1, 0 }, { 0, -1 }, { 0, 1 } };
            int q = 0;
            for (q = 0; q < 4; q++) {
                const long nx = (long)ax + nb[q][0], ny = (long)ay + nb[q][1];
                size_t b = 0;
                if (nx < 0 || ny < 0 || (size_t)nx >= W || (size_t)ny >= H) continue;
                b = (size_t)ny * W + (size_t)nx;
                if (cl[b] || ext[b]) continue;
                ext[b] = 1; queue[tail++] = (int32_t)b;
            }
        }
        for (k = 0; k < np; k++) {              /* each enclosed component once: ext 2 = seen */
            size_t size = 0;
            if (cl[k] || ext[k]) continue;
            head = tail = 0;
            ext[k] = 2; queue[tail++] = (int32_t)k;
            while (head < tail) {
                const size_t at = (size_t)queue[head++], ax = at % W, ay = at / W;
                const long nb[4][2] = { { -1, 0 }, { 1, 0 }, { 0, -1 }, { 0, 1 } };
                int q = 0;
                size++;
                for (q = 0; q < 4; q++) {
                    const long nx = (long)ax + nb[q][0], ny = (long)ay + nb[q][1];
                    size_t b = 0;
                    if (nx < 0 || ny < 0 || (size_t)nx >= W || (size_t)ny >= H) continue;
                    b = (size_t)ny * W + (size_t)nx;
                    if (cl[b] || ext[b]) continue;
                    ext[b] = 2; queue[tail++] = (int32_t)b;
                }
            }
            m->holes++; m->hole_px += size;
            if (size < SHEET_FUSE_MOTH_PX) { m->moths++; m->moth_px += size; }
        }
        {   /* cracks: the closing's gaps, except the notches within SHEET_FUSE_CRACK_PX of the outside */
            uint8_t *outside = (uint8_t *)malloc(np), *near_out = (uint8_t *)malloc(np);
            uint32_t *ps = (uint32_t *)malloc(((W > H ? W : H) + 1) * sizeof *ps);
            uint8_t *tmp = (uint8_t *)malloc(np);
            if (outside == NULL || near_out == NULL || ps == NULL || tmp == NULL) {
                free(outside); free(near_out); free(ps); free(tmp); goto done;
            }
            for (k = 0; k < np; k++) outside[k] = ext[k] == 1;
            sf_window(outside, tmp, W, H, SHEET_FUSE_CRACK_PX, 1, 0, ps);
            sf_window(tmp, near_out, W, H, SHEET_FUSE_CRACK_PX, 0, 0, ps);
            for (k = 0; k < np; k++) m->crack_px += cl[k] && !cnt[k] && !near_out[k];
            free(outside); free(near_out); free(ps); free(tmp);
        }
    }
    {   /* the annotator's rule per cell (x, y): edges to (x+1, y) and (x, y+1) and their corner */
        size_t x = 0, y = 0;
        for (y = 0; y + 1 < H; y++) for (x = 0; x + 1 < W; x++) {
            const size_t a = y * W + x, b = a + 1, c = a + W;
            int bad = 0;
            if (!cnt[a] || !cnt[b] || !cnt[c]) continue;
            bad = sf_angle_bad(&P[3 * a], &P[3 * b], &P[3 * c]);
            m->cells++; m->distorted += (size_t)bad;
            if (pa[a] == SHEET_FUSE_ATTR_SOURCE || pa[a] == SHEET_FUSE_ATTR_GROWTH) {
                m->data_cells++; m->data_distorted += (size_t)bad;
            }
        }
    }
    rc = 0;
done:
    CloseupObs_free(&o);
    free(fattr); free(queue); free(cnt); free(stk); free(pa); free(P); free(ext); free(cl); free(uv);
    if (rc != 0) memset(m, 0, sizeof *m);
    return rc;
}

/* ------------------------------------------------------------------------------------------------ one region */

void SheetFuseOut_free(SheetFuseOut *o)
{
    if (o == NULL) return;
    free(o->verts); free(o->uv); free(o->faces); free(o->chart); free(o->attr);
    memset(o, 0, sizeof *o);
}

long SheetFuseOut_label_charts(SheetFuseOut *o)
{
    size_t *start = NULL, *adj = NULL, *queue = NULL, v = 0, f = 0, head = 0, tail = 0;
    long left = 0;
    if (o == NULL || o->nv == 0 || o->chart == NULL) return 0;
    for (v = 0; v < o->nv; v++) if (o->chart[v] < 0) break;
    if (v == o->nv) return 0;   /* nothing to label */
    start = (size_t *)calloc(o->nv + 1, sizeof *start);
    adj = (size_t *)malloc((o->nf ? o->nf : 1) * 6 * sizeof *adj);
    queue = (size_t *)malloc(o->nv * sizeof *queue);
    if (start == NULL || adj == NULL || queue == NULL) { free(start); free(adj); free(queue); return -1; }
    for (f = 0; f < 3 * o->nf; f++) start[(size_t)o->faces[f] + 1] += 2;   /* each corner: its two face neighbours */
    for (v = 0; v < o->nv; v++) start[v + 1] += start[v];
    {
        size_t *fill = (size_t *)malloc(o->nv * sizeof *fill);
        if (fill == NULL) { free(start); free(adj); free(queue); return -1; }
        memcpy(fill, start, o->nv * sizeof *fill);
        for (f = 0; f < o->nf; f++) {
            int c = 0;
            for (c = 0; c < 3; c++) {
                const size_t a = (size_t)o->faces[3 * f + (size_t)c];
                adj[fill[a]++] = (size_t)o->faces[3 * f + (size_t)((c + 1) % 3)];
                adj[fill[a]++] = (size_t)o->faces[3 * f + (size_t)((c + 2) % 3)];
            }
        }
        free(fill);
    }
    for (v = 0; v < o->nv; v++) if (o->chart[v] >= 0) queue[tail++] = v;   /* the labelled ones seed, in vertex order */
    for (head = 0; head < tail; head++) {
        const size_t a = queue[head];
        size_t q = 0;
        for (q = start[a]; q < start[a + 1]; q++) {
            const size_t b = adj[q];
            if (o->chart[b] >= 0) continue;
            o->chart[b] = o->chart[a];
            queue[tail++] = b;
        }
    }
    if (tail > 0 && tail < o->nv) {   /* a component with no labelled vertex at all: the region's first source chart */
        const int32_t first = o->chart[queue[0]];
        for (v = 0; v < o->nv; v++) if (o->chart[v] < 0) o->chart[v] = first;
    }
    for (v = 0; v < o->nv; v++) left += o->chart[v] < 0;
    free(start); free(adj); free(queue);
    return left;
}

static double sf_tri_area(const float *a, const float *b, const float *c)
{
    double e[3], f[3], x[3];
    int d = 0;
    for (d = 0; d < 3; d++) { e[d] = (double)b[d] - a[d]; f[d] = (double)c[d] - a[d]; }
    x[0] = e[1] * f[2] - e[2] * f[1]; x[1] = e[2] * f[0] - e[0] * f[2]; x[2] = e[0] * f[1] - e[1] * f[0];
    return 0.5 * sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
}

static int sf_node_valid(const CloseupGrid *g, const double *uvn, size_t k)
{
    return g->state[k] != CLOSEUP_NODE_NONE && isfinite(uvn[2 * k]) && isfinite(uvn[2 * k + 1]);
}

/* uv carried into the flattened layout: the displacement (uvn - frame) of the cell's corners, bilinear when all
 * four are valid, else the nearest valid node's within SHEET_FUSE_CARRY_NODES rings; none: unchanged */
static void sf_carry(const CloseupGrid *g, const double *uvn, double u, double v, double *ou, double *ov)
{
    const double fi = (u - g->u0) / g->h, fj = (v - g->v0) / g->h;
    const long i0 = (long)floor(fi), j0 = (long)floor(fj);
    long r = 0;
    *ou = u; *ov = v;
    if (i0 >= 0 && j0 >= 0 && (size_t)i0 + 1 < g->ni && (size_t)j0 + 1 < g->nj) {
        const size_t k00 = (size_t)j0 * g->ni + (size_t)i0, k10 = k00 + 1, k01 = k00 + g->ni, k11 = k01 + 1;
        if (sf_node_valid(g, uvn, k00) && sf_node_valid(g, uvn, k10) && sf_node_valid(g, uvn, k01) &&
            sf_node_valid(g, uvn, k11)) {
            const double a = fi - (double)i0, b = fj - (double)j0;
            const double w[4] = { (1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b };
            const size_t kk[4] = { k00, k10, k01, k11 };
            double du = 0.0, dv = 0.0;
            int q = 0;
            for (q = 0; q < 4; q++) {
                const size_t n = kk[q];
                du += w[q] * (uvn[2 * n] - (g->u0 + g->h * (double)(n % g->ni)));
                dv += w[q] * (uvn[2 * n + 1] - (g->v0 + g->h * (double)(n / g->ni)));
            }
            *ou = u + du; *ov = v + dv;
            return;
        }
    }
    {
        const long ic = (long)floor(fi + 0.5), jc = (long)floor(fj + 0.5);
        for (r = 0; r <= SHEET_FUSE_CARRY_NODES; r++) {
            long best = -1;
            double bd = INFINITY;
            long i = 0, j = 0;
            for (j = jc - r; j <= jc + r; j++) for (i = ic - r; i <= ic + r; i++) {
                double dd = 0.0;
                size_t n = 0;
                if (labs(i - ic) != r && labs(j - jc) != r) continue;   /* the ring only */
                if (i < 0 || j < 0 || (size_t)i >= g->ni || (size_t)j >= g->nj) continue;
                n = (size_t)j * g->ni + (size_t)i;
                if (!sf_node_valid(g, uvn, n)) continue;
                dd = ((double)i - fi) * ((double)i - fi) + ((double)j - fj) * ((double)j - fj);
                if (dd < bd) { bd = dd; best = (long)n; }
            }
            if (best >= 0) {
                const size_t n = (size_t)best;
                *ou = u + (uvn[2 * n] - (g->u0 + g->h * (double)(n % g->ni)));
                *ov = v + (uvn[2 * n + 1] - (g->v0 + g->h * (double)(n / g->ni)));
                return;
            }
        }
    }
}

/* does the fused surface show the face whose centroid is (u, v) / p?  The bilinear surface of the cell's four
 * valid corners, else the first-order surface of the nearest valid node, within SHEET_FUSE_KEPT_VOX of p */
static int sf_shown(const CloseupGrid *g, const double *uvn, double u, double v, const double p[3])
{
    double s[3], dd = 0.0;
    const long ic = (long)floor((u - g->u0) / g->h + 0.5), jc = (long)floor((v - g->v0) / g->h + 0.5);
    int d = 0, ok = 0;
    const long i0 = (long)floor((u - g->u0) / g->h), j0 = (long)floor((v - g->v0) / g->h);
    if (i0 >= 0 && j0 >= 0 && (size_t)i0 + 1 < g->ni && (size_t)j0 + 1 < g->nj) {
        const size_t k00 = (size_t)j0 * g->ni + (size_t)i0;
        if (sf_node_valid(g, uvn, k00) && sf_node_valid(g, uvn, k00 + 1) && sf_node_valid(g, uvn, k00 + g->ni) &&
            sf_node_valid(g, uvn, k00 + g->ni + 1) && CloseupGrid_eval(g, u, v, s, NULL) == 0)
            ok = 1;
    }
    if (!ok) {
        size_t n = 0;
        if (ic < 0 || jc < 0 || (size_t)ic >= g->ni || (size_t)jc >= g->nj) return 0;
        n = (size_t)jc * g->ni + (size_t)ic;
        if (!sf_node_valid(g, uvn, n) || CloseupGrid_taylor(g, (size_t)ic, (size_t)jc, u, v, s) != 0) return 0;
    }
    for (d = 0; d < 3; d++) { const double e = s[d] - p[d]; dd += e * e; }
    return dd <= SHEET_FUSE_KEPT_VOX * SHEET_FUSE_KEPT_VOX;
}

static uint8_t sf_kind_attr(int kind)
{
    return kind == SHEET_FUSE_GROWTH ? SHEET_FUSE_ATTR_GROWTH
         : kind == SHEET_FUSE_FILL ? SHEET_FUSE_ATTR_GJFILL : SHEET_FUSE_ATTR_SOURCE;
}

/* (v6) the patches the audit refused, polished: one full-resolution SLIM over every refused patch and SHEET_FUSE_POLISH_RINGS
 * rings of the mesh around it, the outermost ring and every vertex on a face outside pinned at its coarse SLIM place.  A
 * hole narrower than CLOSEUP_FLAT_PX keeps the frame's squeeze under the coarse solve (its fine nodes are carried
 * bilinearly), so its fill reads stretched; at full resolution the fill takes its own metric.  muv (and uvn at the nodes)
 * updated in place.  Returns the vertices moved, -1 on no memory or a refused solve (nothing moved). */
/* (v10e) a face SLIM would refuse as a degenerate rest face (slim_refine: an edge or a height <= 1e-12): an edge or the
 * height over the longest edge under 1e-6 vox (float positions).  The polish leaves such a face out and holds its
 * vertices; one of them in a polish refused the whole solve (col27: every one of the 16 largest regions with bridges). */
static int sf_face_degenerate(const float *verts, const int32_t *t)
{
    const float *a = &verts[3 * (size_t)t[0]], *b = &verts[3 * (size_t)t[1]], *c = &verts[3 * (size_t)t[2]];
    const double e0[3] = { (double)b[0] - a[0], (double)b[1] - a[1], (double)b[2] - a[2] };
    const double e1[3] = { (double)c[0] - a[0], (double)c[1] - a[1], (double)c[2] - a[2] };
    const double e2[3] = { (double)c[0] - b[0], (double)c[1] - b[1], (double)c[2] - b[2] };
    const double cr[3] = { e0[1] * e1[2] - e0[2] * e1[1], e0[2] * e1[0] - e0[0] * e1[2], e0[0] * e1[1] - e0[1] * e1[0] };
    const double l0 = sqrt(e0[0] * e0[0] + e0[1] * e0[1] + e0[2] * e0[2]);
    const double l1 = sqrt(e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]);
    const double l2 = sqrt(e2[0] * e2[0] + e2[1] * e2[1] + e2[2] * e2[2]);
    const double lmax = l0 > l1 ? (l0 > l2 ? l0 : l2) : (l1 > l2 ? l1 : l2);
    const double lmin = l0 < l1 ? (l0 < l2 ? l0 : l2) : (l1 < l2 ? l1 : l2);
    const double area2 = sqrt(cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]);
    if (!isfinite(area2) || !(lmin > 1e-6)) return 1;
    return !(area2 / lmax > 1e-6);
}

static long sf_polish(const float *verts, size_t nv, const int32_t *faces, size_t nf, double *muv, double *uvn,
                      const int32_t *node_of, const int32_t *fpatch, const uint8_t *pass)
{
    uint8_t *dist = (uint8_t *)malloc(nv ? nv : 1), *fixed = NULL;
    size_t *vfirst = (size_t *)calloc(nv + 1, sizeof *vfirst), *vfaces = NULL, *queue = NULL;
    int32_t *lmap = NULL, *lfaces = NULL;
    float *lverts = NULL;
    double *luv = NULL, *lout = NULL;
    size_t f = 0, v = 0, head = 0, tail = 0, nl = 0, nlf = 0, nfree = 0;
    long moved = -1;
    Arena_T arena = NULL;
    SlimRefineOpts o;
    SlimRefineStats ss;
    if (dist == NULL || vfirst == NULL) goto out;
    for (f = 0; f < nf; f++) { int q = 0; for (q = 0; q < 3; q++) vfirst[(size_t)faces[3 * f + (size_t)q] + 1]++; }
    for (v = 1; v <= nv; v++) vfirst[v] += vfirst[v - 1];
    vfaces = (size_t *)malloc((vfirst[nv] ? vfirst[nv] : 1) * sizeof *vfaces);
    queue = (size_t *)malloc((nv ? nv : 1) * sizeof *queue);
    if (vfaces == NULL || queue == NULL) goto out;
    {
        size_t *at = (size_t *)malloc((nv + 1) * sizeof *at);
        if (at == NULL) goto out;
        memcpy(at, vfirst, (nv + 1) * sizeof *at);
        for (f = 0; f < nf; f++) { int q = 0; for (q = 0; q < 3; q++) vfaces[at[(size_t)faces[3 * f + (size_t)q]]++] = f; }
        free(at);
    }
    memset(dist, 255, nv);
    for (f = 0; f < nf; f++) {   /* the seeds: every vertex of a refused patch's face */
        int q = 0;
        if (fpatch[f] < 0 || pass[fpatch[f]]) continue;
        for (q = 0; q < 3; q++) {
            const size_t w = (size_t)faces[3 * f + (size_t)q];
            if (dist[w] == 255) { dist[w] = 0; queue[tail++] = w; }
        }
    }
    if (tail == 0) { moved = 0; goto out; }
    while (head < tail) {        /* rings over the faces */
        const size_t x = queue[head++];
        size_t t = 0;
        if (dist[x] >= SHEET_FUSE_POLISH_RINGS) continue;
        for (t = vfirst[x]; t < vfirst[x + 1]; t++) {
            int q = 0;
            for (q = 0; q < 3; q++) {
                const size_t y = (size_t)faces[3 * vfaces[t] + (size_t)q];
                if (dist[y] != 255) continue;
                dist[y] = (uint8_t)(dist[x] + 1); queue[tail++] = y;
            }
        }
    }
    lmap = (int32_t *)malloc(nv * sizeof *lmap);
    if (lmap == NULL) goto out;
    for (v = 0; v < nv; v++) lmap[v] = -1;
    for (f = 0; f < nf; f++) {   /* the local mesh: faces inside the rings */
        int q = 0, in = 1;
        for (q = 0; q < 3; q++) in &= dist[(size_t)faces[3 * f + (size_t)q]] <= SHEET_FUSE_POLISH_RINGS;
        if (in && sf_face_degenerate(verts, &faces[3 * f])) in = 0;   /* (v10e) SLIM refuses a degenerate rest face */
        if (!in) continue;
        nlf++;
        for (q = 0; q < 3; q++) { const size_t w = (size_t)faces[3 * f + (size_t)q]; if (lmap[w] < 0) lmap[w] = (int32_t)nl++; }
    }
    lverts = (float *)malloc((nl ? nl : 1) * 3 * sizeof *lverts);
    luv = (double *)malloc((nl ? nl : 1) * 2 * sizeof *luv);
    lout = (double *)malloc((nl ? nl : 1) * 2 * sizeof *lout);
    fixed = (uint8_t *)calloc(nl ? nl : 1, 1);
    lfaces = (int32_t *)malloc((nlf ? nlf : 1) * 3 * sizeof *lfaces);
    if (lverts == NULL || luv == NULL || lout == NULL || fixed == NULL || lfaces == NULL) goto out;
    nlf = 0;
    for (f = 0; f < nf; f++) {
        int q = 0, in = 1;
        for (q = 0; q < 3; q++) in &= dist[(size_t)faces[3 * f + (size_t)q]] <= SHEET_FUSE_POLISH_RINGS;
        if (in && sf_face_degenerate(verts, &faces[3 * f])) in = 0;   /* (v10e) SLIM refuses a degenerate rest face */
        if (in) {
            for (q = 0; q < 3; q++) lfaces[3 * nlf + (size_t)q] = lmap[(size_t)faces[3 * f + (size_t)q]];
            nlf++;
        } else {                 /* a face outside: its local vertices stay where they are */
            for (q = 0; q < 3; q++) { const int32_t l = lmap[(size_t)faces[3 * f + (size_t)q]]; if (l >= 0) fixed[l] = 1; }
        }
    }
    for (v = 0; v < nv; v++) {
        const int32_t l = lmap[v];
        if (l < 0) continue;
        memcpy(&lverts[3 * (size_t)l], &verts[3 * v], 3 * sizeof *lverts);
        luv[2 * (size_t)l] = muv[2 * v]; luv[2 * (size_t)l + 1] = muv[2 * v + 1];
        if (dist[v] >= SHEET_FUSE_POLISH_RINGS) fixed[l] = 1;
    }
    for (v = 0; v < nl; v++) nfree += !fixed[v];
    if (nfree == 0) { moved = 0; goto out; }
    arena = Arena_new();
    if (arena == NULL) goto out;
    SlimRefine_defaults(&o);
    o.iterations = SHEET_FUSE_POLISH_ITERS;
    o.fixed_vertices = fixed;
    o.strip_pack = 0;
    o.threads = 0;   /* the runtime default: every thread for a large region, one inside the small regions' parallel loop */
    memset(&ss, 0, sizeof ss);
    if (SlimRefine_run_double(arena, lverts, nl, lfaces, nlf, luv, &o, lout, &ss) != 0) goto out;
    moved = 0;
    for (v = 0; v < nv; v++) {
        const int32_t l = lmap[v];
        if (l < 0 || fixed[l] || !isfinite(lout[2 * (size_t)l]) || !isfinite(lout[2 * (size_t)l + 1])) continue;
        muv[2 * v] = lout[2 * (size_t)l]; muv[2 * v + 1] = lout[2 * (size_t)l + 1];
        uvn[2 * (size_t)node_of[v]] = muv[2 * v]; uvn[2 * (size_t)node_of[v] + 1] = muv[2 * v + 1];
        moved++;
    }
out:
    if (arena != NULL) Arena_dispose(&arena);
    free(dist); free(fixed); free(vfirst); free(vfaces); free(queue); free(lmap); free(lfaces); free(lverts); free(luv); free(lout);
    return moved;
}

/* (v11) the whole fused surface at full resolution: one SLIM over every face of the region's mesh, started from the
 * coarse layout (whose fine nodes are carried bilinearly, squeezing and shearing where the sheet bends inside a coarse
 * cell).  Faces degenerate in 3-D, or turned or collapsed in the layout, stay out and hold their vertices (SLIM refuses
 * a degenerate rest face and mixed orientation); afterwards every connected piece is put back by the best rotation and
 * translation onto its own earlier layout, so the region keeps its place in the sheet.  muv (and uvn at the nodes)
 * updated in place.  Returns the vertices moved, -1 on no memory or a refused solve (nothing moved). */
static long sf_polish_all(const float *verts, size_t nv, const int32_t *faces, size_t nf, double *muv, double *uvn,
                          const int32_t *node_of)
{
    uint8_t *fixed = NULL, *use = NULL;
    int32_t *lmap = NULL, *lfaces = NULL, *par = NULL;
    float *lverts = NULL;
    double *luv = NULL, *lout = NULL, sgn = 0.0;
    size_t f = 0, v = 0, nl = 0, nlf = 0, nfixed = 0;
    long moved = -1;
    Arena_T arena = NULL;
    SlimRefineOpts o;
    SlimRefineStats ss;
    double *csgn = NULL;   /* (v11b) the orientation of each connected piece: SLIM normalises per piece, then refuses
                            * any face turned against its own piece (silently, as a flip) */
    int32_t *vpar = NULL;
    if (nf == 0 || nv == 0 || nv > (size_t)INT32_MAX) return 0;
    use = (uint8_t *)malloc(nf);
    lmap = (int32_t *)malloc(nv * sizeof *lmap);
    vpar = (int32_t *)malloc(nv * sizeof *vpar);
    csgn = (double *)calloc(nv, sizeof *csgn);
    if (use == NULL || lmap == NULL || vpar == NULL || csgn == NULL) { free(vpar); free(csgn); goto out; }
    for (v = 0; v < nv; v++) vpar[v] = (int32_t)v;
    for (f = 0; f < nf; f++) {   /* the pieces (vertices joined by faces) */
        int q = 0;
        for (q = 1; q < 3; q++) {
            int32_t x = faces[3 * f], y = faces[3 * f + (size_t)q];
            while (vpar[x] != x) { vpar[x] = vpar[vpar[x]]; x = vpar[x]; }
            while (vpar[y] != y) { vpar[y] = vpar[vpar[y]]; y = vpar[y]; }
            if (x != y) vpar[x] = y;
        }
    }
    for (v = 0; v < nv; v++) { int32_t x = (int32_t)v; while (vpar[x] != x) x = vpar[x]; vpar[v] = x; }
    for (f = 0; f < nf; f++) {   /* each piece's own orientation */
        const int32_t *t = &faces[3 * f];
        const double *a = &muv[2 * (size_t)t[0]], *b = &muv[2 * (size_t)t[1]], *c = &muv[2 * (size_t)t[2]];
        const double ar = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
        if (isfinite(ar)) csgn[vpar[t[0]]] += ar;
    }
    for (v = 0; v < nv; v++) lmap[v] = -1;
    for (f = 0; f < nf; f++) {
        const int32_t *t = &faces[3 * f];
        const double *a = &muv[2 * (size_t)t[0]], *b = &muv[2 * (size_t)t[1]], *c = &muv[2 * (size_t)t[2]];
        const double ar = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
        const double e0 = (b[0] - a[0]) * (b[0] - a[0]) + (b[1] - a[1]) * (b[1] - a[1]);
        const double e1 = (c[0] - b[0]) * (c[0] - b[0]) + (c[1] - b[1]) * (c[1] - b[1]);
        const double e2 = (a[0] - c[0]) * (a[0] - c[0]) + (a[1] - c[1]) * (a[1] - c[1]);
        const double emax = e0 > e1 ? (e0 > e2 ? e0 : e2) : (e1 > e2 ? e1 : e2);
        const double ars = csgn[vpar[t[0]]] >= 0.0 ? ar : -ar;
        int q = 0;
        /* turned against its piece or collapsed in the layout (a sliver: SLIM normalises before its own 1e-12 test)
         * stays out */
        use[f] = !sf_face_degenerate(verts, t) && isfinite(ar) && ars > 1e-4 && ars > 1e-6 * emax;
        /* only the vertices of faces in the solve (a vertex of left-out faces alone would be a piece without faces,
         * which SLIM refuses silently: sr_measure_component, begin == end) */
        if (use[f]) for (q = 0; q < 3; q++) if (lmap[(size_t)t[q]] < 0) lmap[(size_t)t[q]] = (int32_t)nl++;
        nlf += use[f];
    }
    free(vpar); vpar = NULL; free(csgn); csgn = NULL;
    (void)sgn;
    fixed = (uint8_t *)calloc(nl ? nl : 1, 1);
    lverts = (float *)malloc((nl ? nl : 1) * 3 * sizeof *lverts);
    luv = (double *)malloc((nl ? nl : 1) * 2 * sizeof *luv);
    lout = (double *)malloc((nl ? nl : 1) * 2 * sizeof *lout);
    lfaces = (int32_t *)malloc((nlf ? nlf : 1) * 3 * sizeof *lfaces);
    par = (int32_t *)malloc((nl ? nl : 1) * sizeof *par);
    if (fixed == NULL || lverts == NULL || luv == NULL || lout == NULL || lfaces == NULL || par == NULL) goto out;
    nlf = 0;
    for (f = 0; f < nf; f++) {
        int q = 0;
        if (use[f]) {
            for (q = 0; q < 3; q++) lfaces[3 * nlf + (size_t)q] = lmap[(size_t)faces[3 * f + (size_t)q]];
            nlf++;
        } else {                 /* a face left out holds its vertices that are in the solve */
            for (q = 0; q < 3; q++) {
                const int32_t l = lmap[(size_t)faces[3 * f + (size_t)q]];
                if (l >= 0) fixed[l] = 1;
            }
        }
    }
    for (v = 0; v < nv; v++) {
        const int32_t l = lmap[v];
        if (l < 0) continue;
        memcpy(&lverts[3 * (size_t)l], &verts[3 * v], 3 * sizeof *lverts);
        luv[2 * (size_t)l] = muv[2 * v]; luv[2 * (size_t)l + 1] = muv[2 * v + 1];
    }
    for (v = 0; v < nl; v++) nfixed += fixed[v];
    if (nlf == 0) { moved = 0; goto out; }
    arena = Arena_new();
    if (arena == NULL) goto out;
    SlimRefine_defaults(&o);
    o.iterations = SHEET_FUSE_FULL_POLISH_ITERS;
    o.fixed_vertices = nfixed ? fixed : NULL;
    o.strip_pack = 0;
    o.threads = 0;
    /* (v11c) the fused layout is not globally injective where two parts of a region overlap (its stacked pixels), and SLIM's
     * boundary guard refuses any such input ("input boundary has N non-adjacent intersections": every one of col27's 16
     * largest regions); every face stays flip-free (SLIM's own barrier), and the stacked pixels are measured after */
    o.guard_boundary = 0;
    memset(&ss, 0, sizeof ss);
    if (SlimRefine_run_double(arena, lverts, nl, lfaces, nlf, luv, &o, lout, &ss) != 0) {
        fprintf(stderr, "  [full polish] SLIM refused: %zu of %zu faces in, %zu vertices held, %zu components\n", nlf, nf,
                nfixed, ss.components);
        goto out;
    }
    fprintf(stderr, "  [full polish] %zu of %zu faces in, %zu of %zu vertices held, %zu components, %zu iterations, "
            "energy %.6g -> %.6g\n", nlf, nf, nfixed, nl, ss.components, ss.iterations_run, ss.energy_before, ss.energy_after);
    {   /* each connected piece back onto its earlier layout: the best rotation and translation (2-D Procrustes) */
        double *acc = NULL;
        for (v = 0; v < nl; v++) par[v] = (int32_t)v;
        for (f = 0; f < nlf; f++) {
            int q = 0;
            for (q = 1; q < 3; q++) {
                int32_t x = lfaces[3 * f], y = lfaces[3 * f + (size_t)q];
                while (par[x] != x) { par[x] = par[par[x]]; x = par[x]; }
                while (par[y] != y) { par[y] = par[par[y]]; y = par[y]; }
                if (x != y) par[x] = y;
            }
        }
        for (v = 0; v < nl; v++) { int32_t x = (int32_t)v; while (par[x] != x) x = par[x]; par[v] = x; }
        acc = (double *)calloc(nl * 9, sizeof *acc);   /* per root: n, sums of old and new, and the cross terms */
        if (acc == NULL) goto out;
        for (v = 0; v < nl; v++) {
            double *s = &acc[9 * (size_t)par[v]];
            if (!isfinite(lout[2 * v]) || !isfinite(lout[2 * v + 1])) continue;
            s[0] += 1.0; s[1] += luv[2 * v]; s[2] += luv[2 * v + 1]; s[3] += lout[2 * v]; s[4] += lout[2 * v + 1];
        }
        for (v = 0; v < nl; v++) {
            double *s = &acc[9 * (size_t)par[v]];
            double mx = 0.0, my = 0.0, nx = 0.0, ny = 0.0;
            if (!(s[0] > 0.0) || !isfinite(lout[2 * v]) || !isfinite(lout[2 * v + 1])) continue;
            mx = s[1] / s[0]; my = s[2] / s[0]; nx = s[3] / s[0]; ny = s[4] / s[0];
            s[5] += (lout[2 * v] - nx) * (luv[2 * v] - mx) + (lout[2 * v + 1] - ny) * (luv[2 * v + 1] - my);   /* cos part */
            s[6] += (lout[2 * v] - nx) * (luv[2 * v + 1] - my) - (lout[2 * v + 1] - ny) * (luv[2 * v] - mx);   /* sin part */
        }
        moved = 0;
        for (v = 0; v < nv; v++) {
            const int32_t l = lmap[v];
            const double *s = NULL;
            double th = 0.0, cs = 1.0, sn = 0.0, x = 0.0, y = 0.0;
            if (l < 0 || fixed[l] || !isfinite(lout[2 * (size_t)l]) || !isfinite(lout[2 * (size_t)l + 1])) continue;
            s = &acc[9 * (size_t)par[l]];
            if (!(s[0] > 0.0)) continue;
            if (!nfixed) {   /* nothing held: the piece goes back where its layout was */
                th = atan2(s[6], s[5]); cs = cos(th); sn = sin(th);
                x = lout[2 * (size_t)l] - s[3] / s[0]; y = lout[2 * (size_t)l + 1] - s[4] / s[0];
                muv[2 * v] = s[1] / s[0] + cs * x - sn * y;        /* R(th) (new - its mean) + the old mean */
                muv[2 * v + 1] = s[2] / s[0] + sn * x + cs * y;
            } else {
                muv[2 * v] = lout[2 * (size_t)l]; muv[2 * v + 1] = lout[2 * (size_t)l + 1];
            }
            uvn[2 * (size_t)node_of[v]] = muv[2 * v]; uvn[2 * (size_t)node_of[v] + 1] = muv[2 * v + 1];
            moved++;
        }
        free(acc);
    }
out:
    if (arena != NULL) Arena_dispose(&arena);
    free(use); free(lmap); free(fixed); free(lverts); free(luv); free(lout); free(lfaces); free(par);
    return moved;
}

/* (v10) The crack bridge of record on the fused grid (TifXYZ_bridge; the user, 2026-11-02: "for the remaining cracks we
 * should adopt whatever standard growpatch used to patch cracks and be done with it"): every hole the surface still
 * encloses, and every gap inside the closing by SHEET_FUSE_MOUTH_PX (one GrowPatch step), is spanned by the surface's
 * harmonic continuation -- geometry only -- unless the record refuses it: contested nodes (contested[k] != 0: another
 * surface claims the place) are never bridged and feed nothing, a bridge never joins two of the fit's components (its
 * pieces), never a physical discontinuity, never shores that overlap (user 11-19: "Leave them open").  Bridged nodes
 * become FILL with bridged[k] = 1, the component of the shore they continue, and tangents and a normal from their
 * neighbours (oriented like the shore, in breadth-first order from it).  walled (v12): the outside of the footprint
 * closed by SHEET_FUSE_MOUTH_PX is no-flux, so a bay whose mouth the closing shuts is bridged with its mouth; bays
 * (nullable) counts the bay nodes of the grid as given (either pass); wall (nullable, a walled pass): that outside, as
 * measured here.  0, -1 on no memory or an index overflow. */
static int sf_bridge_pass(CloseupGrid *g, const uint8_t *contested, uint8_t *bridged, TifXYZBridgeStats *bs, size_t *bays,
                          int walled, uint8_t *wall)
{
    const size_t nn = g->ni * g->nj;
    float *xg = NULL, *yg = NULL, *zg = NULL;
    uint8_t *state = NULL;
    int32_t *queue = NULL;
    Arena_T arena = NULL;
    size_t k = 0, head = 0, tail = 0;
    int rc = -1;
    memset(bs, 0, sizeof *bs);
    if (g->ni > (size_t)INT_MAX || g->nj > (size_t)INT_MAX || nn > (size_t)INT32_MAX) return -1;
    xg = (float *)malloc((nn ? nn : 1) * sizeof *xg);
    yg = (float *)malloc((nn ? nn : 1) * sizeof *yg);
    zg = (float *)malloc((nn ? nn : 1) * sizeof *zg);
    state = (uint8_t *)malloc(nn ? nn : 1);
    queue = (int32_t *)malloc((nn ? nn : 1) * sizeof *queue);
    arena = Arena_new();
    if (xg == NULL || yg == NULL || zg == NULL || state == NULL || queue == NULL || arena == NULL) goto done;
    for (k = 0; k < nn; k++) {
        const int valid = g->state[k] != CLOSEUP_NODE_NONE && isfinite(g->pos[3 * k]);
        bridged[k] = 0;
        xg[k] = valid ? g->pos[3 * k] : -1.0f;
        yg[k] = valid ? g->pos[3 * k + 1] : -1.0f;
        zg[k] = valid ? g->pos[3 * k + 2] : -1.0f;
        state[k] = valid ? TIFXYZ_CELL_SHEET : (contested != NULL && contested[k]) ? TIFXYZ_CELL_CONTESTED : TIFXYZ_CELL_EMPTY;
    }
    if (walled || bays != NULL) {   /* (v12) the record's holes are the staging's: the outside of the footprint closed by
         * SHEET_FUSE_MOUTH_PX (reached from the grid's border) takes no flux and is never a candidate, so a bay whose
         * mouth the closing shuts is bridged with its mouth (region 121180: the record bridged 26 mouths alone, closing
         * off 41,575 nodes of bays behind them that the thin plate's orientation gate had refused) */
        uint8_t *valid = (uint8_t *)malloc(nn ? nn : 1), *closed = (uint8_t *)malloc(nn ? nn : 1);
        uint8_t *outside = (uint8_t *)calloc(nn ? nn : 1, 1);
        const long rmouth = (long)floor(SHEET_FUSE_MOUTH_PX / g->h + 0.5);
        size_t x = 0, y = 0;
        int bad = valid == NULL || closed == NULL || outside == NULL;
        if (!bad) {
            for (k = 0; k < nn; k++) valid[k] = state[k] == TIFXYZ_CELL_SHEET;
            bad = sf_close(valid, closed, g->ni, g->nj, rmouth) != 0;
        }
        for (y = 0; y < g->nj && !bad; y++) for (x = 0; x < g->ni; x++) {
            if (x != 0 && y != 0 && x + 1 != g->ni && y + 1 != g->nj) continue;
            k = y * g->ni + x;
            if (closed[k] || outside[k]) continue;
            outside[k] = 1; queue[tail++] = (int32_t)k;
        }
        while (!bad && head < tail) {
            const size_t at = (size_t)queue[head++], ax = at % g->ni, ay = at / g->ni;
            const long nb4[4][2] = { { -1, 0 }, { 1, 0 }, { 0, -1 }, { 0, 1 } };
            int q4 = 0;
            for (q4 = 0; q4 < 4; q4++) {
                const long nx = (long)ax + nb4[q4][0], ny = (long)ay + nb4[q4][1];
                size_t b = 0;
                if (nx < 0 || ny < 0 || (size_t)nx >= g->ni || (size_t)ny >= g->nj) continue;
                b = (size_t)ny * g->ni + (size_t)nx;
                if (closed[b] || outside[b]) continue;
                outside[b] = 1; queue[tail++] = (int32_t)b;
            }
        }
        if (!bad) {   /* the bays: empty, not outside, but reached from the border through empty nodes */
            uint8_t *open_e = valid;   /* reused: empty nodes the border reaches through empty nodes */
            memset(open_e, 0, nn);
            head = tail = 0;
            for (y = 0; y < g->nj; y++) for (x = 0; x < g->ni; x++) {
                if (x != 0 && y != 0 && x + 1 != g->ni && y + 1 != g->nj) continue;
                k = y * g->ni + x;
                if (state[k] != TIFXYZ_CELL_EMPTY || open_e[k]) continue;
                open_e[k] = 1; queue[tail++] = (int32_t)k;
            }
            while (head < tail) {
                const size_t at = (size_t)queue[head++], ax = at % g->ni, ay = at / g->ni;
                const long nb4[4][2] = { { -1, 0 }, { 1, 0 }, { 0, -1 }, { 0, 1 } };
                int q4 = 0;
                for (q4 = 0; q4 < 4; q4++) {
                    const long nx = (long)ax + nb4[q4][0], ny = (long)ay + nb4[q4][1];
                    size_t b = 0;
                    if (nx < 0 || ny < 0 || (size_t)nx >= g->ni || (size_t)ny >= g->nj) continue;
                    b = (size_t)ny * g->ni + (size_t)nx;
                    if (state[b] != TIFXYZ_CELL_EMPTY || open_e[b]) continue;
                    open_e[b] = 1; queue[tail++] = (int32_t)b;
                }
            }
            for (k = 0; k < nn; k++) {
                if (state[k] != TIFXYZ_CELL_EMPTY) continue;
                if (outside[k]) { if (walled) state[k] = TIFXYZ_CELL_CONTESTED; }
                else if (open_e[k] && bays != NULL) (*bays)++;
            }
            if (wall != NULL) memcpy(wall, outside, nn);
        }
        head = tail = 0;
        free(valid); free(closed); free(outside);
        if (bad) goto done;
    }
    if (TifXYZ_bridge_ex(arena, xg, yg, zg, state, g->component, (int)g->ni, (int)g->nj, SHEET_FUSE_MOUTH_PX / g->h, g->h,
                         SHEET_FUSE_BRIDGE_OVERLAPS ? (unsigned)TIFXYZ_BRIDGE_FILL_OVERLAPS : 0u, bs) != 0) goto done;
    for (k = 0; k < nn; k++) {
        if (state[k] != TIFXYZ_CELL_BRIDGED || g->state[k] != CLOSEUP_NODE_NONE) continue;
        g->pos[3 * k] = xg[k]; g->pos[3 * k + 1] = yg[k]; g->pos[3 * k + 2] = zg[k];
        g->state[k] = CLOSEUP_NODE_FILL;
        g->chart[k] = -1; g->component[k] = -1;
        bridged[k] = 1;
    }
    /* each bridged node the component of the shore it continues, breadth-first from the shore */
    for (k = 0; k < nn; k++) {
        const size_t x = k % g->ni, y = k / g->ni;
        const long nb[4][2] = { { -1, 0 }, { 1, 0 }, { 0, -1 }, { 0, 1 } };
        int q = 0;
        if (!bridged[k]) continue;
        for (q = 0; q < 4; q++) {
            const long nx = (long)x + nb[q][0], ny = (long)y + nb[q][1];
            size_t b = 0;
            if (nx < 0 || ny < 0 || (size_t)nx >= g->ni || (size_t)ny >= g->nj) continue;
            b = (size_t)ny * g->ni + (size_t)nx;
            if (bridged[b] || g->state[b] == CLOSEUP_NODE_NONE || g->component[b] < 0) continue;
            g->component[k] = g->component[b];
            queue[tail++] = (int32_t)k;
            break;
        }
    }
    while (head < tail) {
        const size_t at = (size_t)queue[head++], x = at % g->ni, y = at / g->ni;
        const long nb[4][2] = { { -1, 0 }, { 1, 0 }, { 0, -1 }, { 0, 1 } };
        int q = 0;
        for (q = 0; q < 4; q++) {
            const long nx = (long)x + nb[q][0], ny = (long)y + nb[q][1];
            size_t b = 0;
            if (nx < 0 || ny < 0 || (size_t)nx >= g->ni || (size_t)ny >= g->nj) continue;
            b = (size_t)ny * g->ni + (size_t)nx;
            if (!bridged[b] || g->component[b] >= 0) continue;
            g->component[b] = g->component[at];
            queue[tail++] = (int32_t)b;
        }
    }
    /* tangents (central differences, one-sided at a shore) and the normal, in the same order: oriented like the
     * neighbour it was reached from (a valid shore node first) */
    for (head = 0; head < tail; head++) {
        const size_t at = (size_t)queue[head], x = at % g->ni, y = at / g->ni;
        double tu[3] = { 0, 0, 0 }, tv[3] = { 0, 0, 0 }, n[3], len = 0.0, ref[3] = { 0, 0, 0 };
        int d = 0, have_ref = 0;
        for (d = 0; d < 2; d++) {   /* d 0: along u (x), 1: along v (y) */
            const size_t step = d == 0 ? 1 : g->ni;
            const int lo_ok = d == 0 ? x > 0 : y > 0, hi_ok = d == 0 ? x + 1 < g->ni : y + 1 < g->nj;
            const size_t lo = lo_ok ? at - step : at, hi = hi_ok ? at + step : at;
            const int lv = lo != at && g->state[lo] != CLOSEUP_NODE_NONE, hv = hi != at && g->state[hi] != CLOSEUP_NODE_NONE;
            const size_t a = lv ? lo : at, b = hv ? hi : at;
            double *t = d == 0 ? tu : tv;
            int c = 0;
            if (a == b) continue;
            for (c = 0; c < 3; c++) t[c] = ((double)g->pos[3 * b + c] - (double)g->pos[3 * a + c]) / (g->h * (double)((lv && hv) ? 2 : 1));
        }
        n[0] = tu[1] * tv[2] - tu[2] * tv[1];
        n[1] = tu[2] * tv[0] - tu[0] * tv[2];
        n[2] = tu[0] * tv[1] - tu[1] * tv[0];
        len = sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        {   /* the reference: a neighbour already oriented (a shore node, or a bridged node met earlier) */
            const long nb[4][2] = { { -1, 0 }, { 1, 0 }, { 0, -1 }, { 0, 1 } };
            int q = 0;
            for (q = 0; q < 4 && !have_ref; q++) {
                const long nx = (long)x + nb[q][0], ny = (long)y + nb[q][1];
                size_t b = 0;
                if (nx < 0 || ny < 0 || (size_t)nx >= g->ni || (size_t)ny >= g->nj) continue;
                b = (size_t)ny * g->ni + (size_t)nx;
                if (g->state[b] == CLOSEUP_NODE_NONE || (bridged[b] && bridged[b] != 2) || !isfinite(g->nrm[3 * b])) continue;
                ref[0] = g->nrm[3 * b]; ref[1] = g->nrm[3 * b + 1]; ref[2] = g->nrm[3 * b + 2];
                have_ref = 1;
            }
        }
        for (d = 0; d < 3; d++) {
            g->tu[3 * at + (size_t)d] = (float)tu[d];
            g->tv[3 * at + (size_t)d] = (float)tv[d];
        }
        if (len > 0.0) {
            const double sgn = (have_ref && n[0] * ref[0] + n[1] * ref[1] + n[2] * ref[2] < 0.0) ? -1.0 : 1.0;
            for (d = 0; d < 3; d++) g->nrm[3 * at + (size_t)d] = (float)(sgn * n[d] / len);
        } else if (have_ref) {
            for (d = 0; d < 3; d++) g->nrm[3 * at + (size_t)d] = (float)ref[d];
        } else {
            g->nrm[3 * at] = g->nrm[3 * at + 1] = g->nrm[3 * at + 2] = NAN;
        }
        bridged[at] = 2;   /* oriented: a reference for the nodes after it */
    }
    for (k = 0; k < nn; k++) {
        if (!bridged[k]) continue;
        if (g->component[k] < 0) {   /* no shore with a component: not a continuation of this surface after all */
            g->state[k] = CLOSEUP_NODE_NONE;
            g->pos[3 * k] = g->pos[3 * k + 1] = g->pos[3 * k + 2] = NAN;
            bridged[k] = 0;
            continue;
        }
        bridged[k] = 1;
    }
    rc = 0;
done:
    free(xg); free(yg); free(zg); free(state); free(queue);
    Arena_dispose(&arena);
    return rc;
}

/* (v12i/j) The record in two passes: walled (v12) first, then as published (every enclosed hole and every notch inside
 * the closing: the v11c record) on what the first left, its bridges now shores.  One walled pass alone made everything
 * inside the closed footprint one candidate component, so a crack the record must leave open (a slit, a discontinuity)
 * took the notches and holes it touches down with it: col27 mid window, v11c -> v12, 25 regions gained moths (+41), the
 * record's components 59,762 -> 3,081; region 113325 lost a bridged ring and the hole inside it opened onto a crack.
 * SHEET_FUSE_BRIDGE_TWO_PASS 1 (v12j): the second pass adds nothing in the first's outside (the walled pass's own rule
 * for the sheet's outer edge stays); 2 (v12i): everything it bridges.  bays counts the grid as given; the cells and
 * components bridged and the refusals, both passes' (a stretch refused in both counts twice). */
static int sf_bridge_all(CloseupGrid *g, const uint8_t *contested, uint8_t *bridged, TifXYZBridgeStats *bs, size_t *bays)
{
    const size_t nn = g->ni * g->nj;
    const int two_pass = SHEET_FUSE_BRIDGE_TWO_PASS;   /* a variable: no constant condition */
    TifXYZBridgeStats b2;
    uint8_t *second = NULL, *wall = NULL;
    size_t k = 0;
    if (!two_pass) return sf_bridge_pass(g, contested, bridged, bs, bays, 1, NULL);
    second = (uint8_t *)malloc(nn ? nn : 1);
    wall = (uint8_t *)calloc(nn ? nn : 1, 1);
    if (second == NULL || wall == NULL) { free(second); free(wall); return -1; }
    /* (v12i) walled first -- a bay and its mouth bridged together, as v12 does -- then as published on what that left.
     * bench16 against v12: hole px -23%, stacked -29%, moths 72 -> 74, but data cells distorted 0.030% -> 0.045%: the
     * notches it adds along the sheet's outer edge shear the papyrus beside them in the full-resolution SLIM (region
     * 47074: 660 cells beside one notch; 915 of the 1,318 nodes it adds there lie in the walled pass's outside) -- v12j
     * leaves those out.  (v12g/h, the other order: the first pass bridged each mouth alone against an open bay and the
     * second filled the bay from it; bench16 0.030% -> 0.161%.) */
    if (sf_bridge_pass(g, contested, bridged, bs, bays, 1, wall) != 0) { free(second); free(wall); return -1; }
    if (sf_bridge_pass(g, contested, second, &b2, NULL, 0, NULL) != 0) { free(second); free(wall); return -1; }
    for (k = 0; k < nn; k++) {
        if (!second[k]) continue;
        if (two_pass == 1 && wall[k]) {   /* (v12j) in the walled pass's outside: not this record's to add */
            g->state[k] = CLOSEUP_NODE_NONE;
            g->pos[3 * k] = g->pos[3 * k + 1] = g->pos[3 * k + 2] = NAN;
            g->component[k] = -1; g->chart[k] = -1;
            if (b2.cells_bridged > 0) b2.cells_bridged--;
            continue;
        }
        bridged[k] = 1;
    }
    free(second); free(wall);
    bs->cells_bridged += b2.cells_bridged; bs->enclosed_cells += b2.enclosed_cells; bs->notch_cells += b2.notch_cells;
    bs->components += b2.components; bs->components_unsolved += b2.components_unsolved;
    bs->components_mixed += b2.components_mixed; bs->components_discontinuous += b2.components_discontinuous;
    bs->cells_discontinuous += b2.cells_discontinuous; bs->components_overlapping += b2.components_overlapping;
    bs->cells_overlapping += b2.cells_overlapping; bs->lines_overlapping += b2.lines_overlapping;
    return 0;
}

/* (v10b) the bridges' layout: the same record (TifXYZ_bridge) on the flattened layout -- the bridged nodes its only
 * candidates (every other empty node no-flux), the flattened shore its Dirichlet values -- so each bridge is the harmonic
 * continuation of the layout around it and the measured surface keeps its own flattening exactly (v10's whole-region
 * re-flattening doubled the measured papyrus' distortion: col27 region 121180, 0.25% -> 0.77%).  The layout is taken at a
 * local origin in float (the v7 precision trap).  A bridged node the layout pass does not solve leaves the surface (NONE).
 * Returns the nodes removed, -1 on no memory or an index overflow. */
/* (v12e) The layout is interpolated as the DISPLACEMENT of the flattened layout from the frame (uvn minus the node's frame
 * place), not as the position: with values on every side the two are the same (the frame is harmonic), but at a no-flux
 * edge -- a walled bay's mouth, a contested node -- the position's harmonic squeezes the grid there, while the frame plus
 * a harmonic displacement keeps the grid's regular cells, smoothly shifted.  No slits: this pass lays out what the 3-D
 * pass bridged (its folds are the 3-D pass's), and a turned face is still dropped after it (v10d). */
/* (v13) the bridged nodes the layout record refused (todo[k]: the shores' layouts overlap, a stretch past the record's
 * continuity bound, two pieces): a plain harmonic layout instead of none -- the 4-neighbour Laplacian over each
 * 4-connected group of them, Dirichlet at every neighbour that has a layout (the measured surface, the record's own
 * bridges), no flux elsewhere -- so their faces can be untangled (sf_untangle_bridges) rather than dropped.  A group with
 * no laid neighbour stays without a layout (todo[k] left 1 for the caller to drop).  Returns the nodes laid, -1 on no
 * memory. */
static long sf_lay_refused(const CloseupGrid *g, double *uvn, uint8_t *todo)
{
    const size_t nn = g->ni * g->nj;
    int32_t *idx = (int32_t *)malloc((nn ? nn : 1) * sizeof *idx);
    size_t *cells = (size_t *)malloc((nn ? nn : 1) * sizeof *cells);
    int *rows = NULL, *cols = NULL;
    double *vals = NULL, *B = NULL, *X = NULL;
    size_t k = 0, cap = 0;
    long laid = 0;
    if (idx == NULL || cells == NULL) { free(idx); free(cells); return -1; }
    for (k = 0; k < nn; k++) idx[k] = -1;
    for (k = 0; k < nn; k++) {
        size_t n = 0, head = 0, c = 0, dir = 0;
        int nt = 0, rc = -1;
        if (!todo[k] || idx[k] != -1) continue;
        cells[n++] = k; idx[k] = 0;
        while (head < n) {   /* the 4-connected group */
            const size_t q = cells[head++], i = q % g->ni, j = q / g->ni;
            const size_t nb[4] = {i > 0 ? q - 1 : SIZE_MAX, i + 1 < g->ni ? q + 1 : SIZE_MAX,
                                  j > 0 ? q - g->ni : SIZE_MAX, j + 1 < g->nj ? q + g->ni : SIZE_MAX};
            for (dir = 0; dir < 4; dir++)
                if (nb[dir] != SIZE_MAX && todo[nb[dir]] && idx[nb[dir]] == -1) { idx[nb[dir]] = (int32_t)n; cells[n++] = nb[dir]; }
        }
        if (n > (size_t)INT32_MAX / 6) { for (c = 0; c < n; c++) idx[cells[c]] = -2; continue; }
        if (5 * n > cap) {
            cap = 5 * n;
            free(rows); free(cols); free(vals);
            rows = (int *)malloc(cap * sizeof *rows); cols = (int *)malloc(cap * sizeof *cols);
            vals = (double *)malloc(cap * sizeof *vals);
        }
        free(B); free(X);
        B = (double *)calloc(2 * n, sizeof *B); X = (double *)calloc(2 * n, sizeof *X);
        if (rows == NULL || cols == NULL || vals == NULL || B == NULL || X == NULL) { laid = -1; break; }
        {
            size_t dirichlet = 0;
            for (c = 0; c < n; c++) {
                const size_t q = cells[c], i = q % g->ni, j = q / g->ni;
                const size_t nb[4] = {i > 0 ? q - 1 : SIZE_MAX, i + 1 < g->ni ? q + 1 : SIZE_MAX,
                                      j > 0 ? q - g->ni : SIZE_MAX, j + 1 < g->nj ? q + g->ni : SIZE_MAX};
                double diag = 0.0;
                for (dir = 0; dir < 4; dir++) {
                    const size_t w = nb[dir];
                    if (w == SIZE_MAX) continue;
                    if (todo[w]) {
                        diag += 1.0;
                        if ((size_t)idx[w] < c) { rows[nt] = (int)c; cols[nt] = idx[w]; vals[nt] = -1.0; nt++; }
                    } else if (g->state[w] != CLOSEUP_NODE_NONE && isfinite(uvn[2 * w]) && isfinite(uvn[2 * w + 1])) {
                        diag += 1.0;
                        B[c] += uvn[2 * w];
                        B[n + c] += uvn[2 * w + 1];
                        dirichlet++;
                    }
                }
                rows[nt] = (int)c; cols[nt] = (int)c; vals[nt] = diag > 0.0 ? diag : 1.0; nt++;
            }
            if (dirichlet > 0) {
                SparseFactor_T fac = NULL;
                if (Sparse_factor_spd((int)n, nt, rows, cols, vals, &fac) == 0 && Sparse_factor_solve_multi(fac, B, X, 2) == 0) {
                    rc = 0;
                    for (c = 0; c < 2 * n && rc == 0; c++) if (!isfinite(X[c])) rc = -1;
                }
                Sparse_factor_free(&fac);
            }
        }
        for (c = 0; c < n; c++) {
            const size_t q = cells[c];
            idx[q] = -2;   /* done */
            if (rc != 0) continue;
            uvn[2 * q] = X[c];
            uvn[2 * q + 1] = X[n + c];
            todo[q] = 0;
            laid++;
        }
    }
    free(idx); free(cells); free(rows); free(cols); free(vals); free(B); free(X);
    return laid;
}

static long sf_bridge_uv(CloseupGrid *g, double *uvn, uint8_t *bridged, size_t *laid_plain)
{
    const size_t nn = g->ni * g->nj;
    float *xg = NULL, *yg = NULL, *zg = NULL;
    uint8_t *state = NULL;
    Arena_T arena = NULL;
    TifXYZBridgeStats bs;
    double ou = INFINITY, ov = INFINITY;
    size_t k = 0;
    long removed = -1;
    const int displacement = SHEET_FUSE_BRIDGE_UV_DISPLACEMENT;   /* a variable: no constant condition */
    const int untangle = SHEET_FUSE_UNTANGLE;
    if (laid_plain) *laid_plain = 0;
    if (g->ni > (size_t)INT_MAX || g->nj > (size_t)INT_MAX || nn > (size_t)INT32_MAX) return -1;
    xg = (float *)malloc((nn ? nn : 1) * sizeof *xg);
    yg = (float *)malloc((nn ? nn : 1) * sizeof *yg);
    zg = (float *)malloc((nn ? nn : 1) * sizeof *zg);
    state = (uint8_t *)malloc(nn ? nn : 1);
    arena = Arena_new();
    if (xg == NULL || yg == NULL || zg == NULL || state == NULL || arena == NULL) goto done;
    if (displacement) { ou = 0.0; ov = 0.0; }
    else {   /* positions at a local origin in float (the v7 precision trap) */
        for (k = 0; k < nn; k++) {
            if (g->state[k] == CLOSEUP_NODE_NONE || bridged[k] || !isfinite(uvn[2 * k]) || !isfinite(uvn[2 * k + 1])) continue;
            if (uvn[2 * k] < ou) ou = uvn[2 * k];
            if (uvn[2 * k + 1] < ov) ov = uvn[2 * k + 1];
        }
        if (!isfinite(ou) || !isfinite(ov)) { ou = 0.0; ov = 0.0; }
        ou = floor(ou) - 1.0; ov = floor(ov) - 1.0;
    }
    for (k = 0; k < nn; k++) {   /* the position, or (v12e, off) the displacement from the frame place */
        const int sheet = g->state[k] != CLOSEUP_NODE_NONE && !bridged[k] && isfinite(uvn[2 * k]) && isfinite(uvn[2 * k + 1]);
        const double fu = displacement ? g->u0 + g->h * (double)(k % g->ni) : ou;
        const double fv = displacement ? g->v0 + g->h * (double)(k / g->ni) : ov;
        xg[k] = sheet ? (float)(uvn[2 * k] - fu) : -1.0f;
        yg[k] = sheet ? (float)(uvn[2 * k + 1] - fv) : -1.0f;
        zg[k] = sheet ? 0.0f : -1.0f;
        state[k] = sheet ? TIFXYZ_CELL_SHEET : bridged[k] ? TIFXYZ_CELL_EMPTY : TIFXYZ_CELL_CONTESTED;
    }
    if (TifXYZ_bridge_ex(arena, xg, yg, zg, state, g->component, (int)g->ni, (int)g->nj, 0.0, g->h,
                         displacement ? (unsigned)TIFXYZ_BRIDGE_FILL_OVERLAPS : 0u, &bs) != 0) goto done;
    removed = 0;
    for (k = 0; k < nn; k++) {
        if (!bridged[k]) continue;
        if (state[k] == TIFXYZ_CELL_BRIDGED) {
            uvn[2 * k] = (double)xg[k] + (displacement ? g->u0 + g->h * (double)(k % g->ni) : ou);
            uvn[2 * k + 1] = (double)yg[k] + (displacement ? g->v0 + g->h * (double)(k / g->ni) : ov);
            continue;
        }
        uvn[2 * k] = uvn[2 * k + 1] = NAN;
    }
    if (untangle >= 2) {   /* (v13, mode 2) the refused ones laid plainly (state reused as the to-do mask), to be untangled */
        long laid = 0;
        for (k = 0; k < nn; k++) state[k] = (uint8_t)(bridged[k] && !(isfinite(uvn[2 * k]) && isfinite(uvn[2 * k + 1])));
        laid = sf_lay_refused(g, uvn, state);
        if (laid < 0) { removed = -1; goto done; }
        if (laid_plain) *laid_plain = (size_t)laid;
    }
    for (k = 0; k < nn; k++) {
        if (!bridged[k] || (isfinite(uvn[2 * k]) && isfinite(uvn[2 * k + 1]))) continue;
        g->state[k] = CLOSEUP_NODE_NONE;
        g->pos[3 * k] = g->pos[3 * k + 1] = g->pos[3 * k + 2] = NAN;
        g->component[k] = -1; g->chart[k] = -1;
        uvn[2 * k] = uvn[2 * k + 1] = NAN;
        bridged[k] = 0;
        removed++;
    }
done:
    free(xg); free(yg); free(zg); free(state);
    Arena_dispose(&arena);
    return removed;
}

/* (v13) the bridges' layout made fold-free instead of dropped (the user's "4. yes", 2026-12-01).  On the region's mesh
 * (CloseupSurface_mesh: verts the 3-D points, uv the layout, node_of the grid node), every face turned against the
 * layout's own orientation sgn that touches a bridged node seeds a cluster: the bridged vertices reachable from its
 * bridged vertices through bridged vertices (the bridge has no measured layout of its own).  Each cluster is untangled
 * (UvUntangle_solve, the 3-D triangles as the reference shapes) with its vertices free and everything else pinned; if a
 * face stays turned there (the rim alone admits no fold-free layout) again with SHEET_FUSE_UNTANGLE_RING_A, then _RING_B,
 * mesh rings of the measured layout around it freed too.  The moved layouts go into muv and uvn; the caller drops what
 * is still turned (v10d).  Counts: seed (bridged vertices on turned faces before), clusters, solved (clusters left
 * fold-free), ringed (clusters that needed a ring), measured (measured vertices moved).  0, -1 on no memory. */
static int sf_untangle_bridges(const float *mverts, double *muv, size_t mnv, const int32_t *mfaces, size_t mnf,
                               const int32_t *node_of, const uint8_t *bridged, double sgn, double *uvn, size_t *seed_n,
                               size_t *clusters_n, size_t *solved_n, size_t *ringed_n, size_t *measured_n)
{
    const int rings[3] = {0, SHEET_FUSE_UNTANGLE_RING_A, SHEET_FUSE_UNTANGLE_RING_B};
    int32_t *of = (int32_t *)malloc((mnf ? mnf : 1) * 3 * sizeof *of);
    size_t *vstart = (size_t *)calloc(mnv + 1, sizeof *vstart);
    int32_t *vface = (int32_t *)malloc((mnf ? mnf : 1) * 3 * sizeof *vface);
    int32_t *dist = (int32_t *)malloc((mnv ? mnv : 1) * sizeof *dist);
    uint8_t *fixed = (uint8_t *)malloc(mnv ? mnv : 1), *seed = (uint8_t *)calloc(mnv ? mnv : 1, 1);
    uint8_t *moved = (uint8_t *)calloc(mnv ? mnv : 1, 1), *fmark = (uint8_t *)calloc(mnf ? mnf : 1, 1);
    size_t *list = (size_t *)malloc((mnv ? mnv : 1) * sizeof *list), *ring = (size_t *)malloc((mnv ? mnv : 1) * sizeof *ring);
    int32_t *sub = (int32_t *)malloc((mnf ? mnf : 1) * 3 * sizeof *sub);
    size_t *subf = (size_t *)malloc((mnf ? mnf : 1) * sizeof *subf);
    Arena_T arena = Arena_new();
    size_t f = 0, v = 0;
    int rc = -1;
    *seed_n = *clusters_n = *solved_n = *ringed_n = *measured_n = 0;
    if (!of || !vstart || !vface || !dist || !fixed || !seed || !moved || !fmark || !list || !ring || !sub || !subf || !arena)
        goto out;
#define SF_BRIDGED_V(w) (bridged[(size_t)node_of[(size_t)(w)]] != 0)
    for (f = 0; f < mnf; f++) {   /* the faces the right side up; the seeds */
        const int32_t *t = &mfaces[3 * f];
        const double *a = &muv[2 * (size_t)t[0]], *b = &muv[2 * (size_t)t[1]], *c = &muv[2 * (size_t)t[2]];
        const double ar = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
        of[3 * f] = t[0];
        of[3 * f + 1] = sgn > 0.0 ? t[1] : t[2];
        of[3 * f + 2] = sgn > 0.0 ? t[2] : t[1];
        if (ar * sgn > 0.0) continue;
        for (v = 0; v < 3; v++) if (SF_BRIDGED_V(t[v])) seed[t[v]] = 1;
    }
    for (v = 0; v < mnv; v++) { *seed_n += seed[v]; fixed[v] = 1; dist[v] = -1; }
    if (*seed_n == 0) { rc = 0; goto out; }
    for (f = 0; f < 3 * mnf; f++) vstart[(size_t)of[f] + 1]++;   /* vertex -> faces */
    for (v = 0; v < mnv; v++) vstart[v + 1] += vstart[v];
    {
        size_t *fill = (size_t *)malloc((mnv ? mnv : 1) * sizeof *fill);
        if (fill == NULL) goto out;
        memcpy(fill, vstart, mnv * sizeof *fill);
        for (f = 0; f < mnf; f++) for (v = 0; v < 3; v++) vface[fill[(size_t)of[3 * f + v]]++] = (int32_t)f;
        free(fill);
    }
    for (v = 0; v < mnv; v++) {
        size_t n = 0, head = 0, nr = 0, nsub = 0, q = 0;
        int attempt = 0, ok = 0;
        if (!seed[v] || dist[v] >= 0) continue;
        list[n++] = v; dist[v] = 0;   /* the cluster: bridged vertices reachable through bridged vertices */
        while (head < n) {
            const size_t w = list[head++];
            for (q = vstart[w]; q < vstart[w + 1]; q++) {
                const int32_t *t = &of[3 * (size_t)vface[q]];
                int e = 0;
                for (e = 0; e < 3; e++) {
                    const size_t x = (size_t)t[e];
                    if (dist[x] >= 0 || !SF_BRIDGED_V(x)) continue;
                    dist[x] = 0;
                    list[n++] = x;
                }
            }
        }
        (*clusters_n)++;
        memcpy(ring, list, n * sizeof *ring);   /* ring[0, n): the cluster (depth 0); grown layer by layer after it */
        nr = n;
        {
            size_t layer_start = 0;
            int have = 0;
            for (attempt = 0; attempt < 3 && !ok; attempt++) {
                UvUntangleStats us;
                size_t s = 0;
                int r = 0;
                if (attempt > 0 && rings[attempt] <= rings[attempt - 1]) continue;
                while (have < rings[attempt]) {   /* one more layer of the measured layout around it */
                    const size_t s1 = nr;
                    for (s = layer_start; s < s1; s++)
                        for (q = vstart[ring[s]]; q < vstart[ring[s] + 1]; q++) {
                            const int32_t *t = &of[3 * (size_t)vface[q]];
                            int e = 0;
                            for (e = 0; e < 3; e++) {
                                const size_t x = (size_t)t[e];
                                if (dist[x] >= 0) continue;
                                dist[x] = have + 1;
                                ring[nr++] = x;
                            }
                        }
                    layer_start = s1;
                    have++;
                    if (nr == s1) break;   /* nothing left to add */
                }
                for (s = 0; s < nr; s++) fixed[ring[s]] = 0;
            nsub = 0;   /* the faces with a free vertex */
            for (s = 0; s < nr; s++)
                for (q = vstart[ring[s]]; q < vstart[ring[s] + 1]; q++) {
                    const size_t g3 = (size_t)vface[q];
                    if (fmark[g3]) continue;
                    fmark[g3] = 1;
                    subf[nsub] = g3;
                    memcpy(&sub[3 * nsub], &of[3 * g3], 3 * sizeof *sub);
                    nsub++;
                }
                r = UvUntangle_solve(arena, mverts, muv, mnv, sub, nsub, fixed, NULL, &us);
                for (s = 0; s < nsub; s++) fmark[subf[s]] = 0;
                for (s = 0; s < nr; s++) { fixed[ring[s]] = 1; moved[ring[s]] = 1; }
                if (r < 0) goto out;
                if (attempt > 0) (*ringed_n)++;
                ok = r == 0;
            }
        }
        *solved_n += (size_t)ok;
        for (q = n; q < nr; q++) dist[ring[q]] = -1;   /* the rings are free again for the next cluster */
    }
    for (v = 0; v < mnv; v++) {   /* the moved layouts into the grid's */
        const size_t node = (size_t)node_of[v];
        if (!moved[v]) continue;
        uvn[2 * node] = muv[2 * v];
        uvn[2 * node + 1] = muv[2 * v + 1];
        *measured_n += !bridged[node];
    }
#undef SF_BRIDGED_V
    rc = 0;
out:
    free(of); free(vstart); free(vface); free(dist); free(fixed); free(seed); free(moved); free(fmark); free(list);
    free(ring); free(sub); free(subf);
    if (arena != NULL) Arena_dispose(&arena);
    return rc;
}

/* (v13b) a bridge never lies over the region's other surface in its LAYOUT: fold-free is not an embedding (8 col27
 * regions, v12 -> v13: stacked px 9,203 -> 34,610 -- a hole whose rim the layout already lays over another part of the
 * region fills on top of it, which v10d's drops used to hide).  The raster metric's own test: the faces without a
 * bridged vertex sampled at the pixel centres (CloseupObs), the first 3-D point per pixel kept; every pixel sample of a
 * face WITH a bridged vertex landing on a kept point more than SHEET_FUSE_KEPT_VOX away in 3-D (the metric's stacked
 * pixel) marks the face in bad_face.  Returns the faces marked, -1 on no memory. */
static long sf_bridges_stacked(const float *mverts, const double *muv, size_t mnv, const int32_t *mfaces, size_t mnf,
                               const int32_t *node_of, const uint8_t *bridged, uint8_t *bad_face)
{
    double *uv = (double *)malloc((mnv ? mnv : 1) * 2 * sizeof *uv);
    uint8_t *use = (uint8_t *)calloc(mnf ? mnf : 1, 1), *isb = (uint8_t *)calloc(mnf ? mnf : 1, 1), *has = NULL;
    int32_t *fid = (int32_t *)malloc((mnf ? mnf : 1) * sizeof *fid);
    float *P = NULL;
    CloseupObs o;
    CloseupObsGate gate;
    double ou = INFINITY, ov = INFINITY, um = -INFINITY, vm = -INFINITY;
    size_t v = 0, f = 0, k = 0, W = 0, H = 0;
    long marked = -1;
    memset(&o, 0, sizeof o);
    gate.stretch_ratio = 1e30; gate.stretch_floor = 1e30; gate.max_edge3d = 1e30; gate.min_scale = 0.0; gate.max_scale = 0.0;
    if (uv == NULL || use == NULL || isb == NULL || fid == NULL || mnf > (size_t)INT32_MAX) goto out;
    for (v = 0; v < mnv; v++) {   /* a local integer origin (the v7 float32 trap) */
        if (!isfinite(muv[2 * v]) || !isfinite(muv[2 * v + 1])) continue;
        ou = fmin(ou, muv[2 * v]); ov = fmin(ov, muv[2 * v + 1]);
        um = fmax(um, muv[2 * v]); vm = fmax(vm, muv[2 * v + 1]);
    }
    marked = 0;
    if (!isfinite(ou) || !isfinite(ov)) goto out;
    ou = floor(ou) - 1.0; ov = floor(ov) - 1.0;
    W = (size_t)(um - ou) + 3; H = (size_t)(vm - ov) + 3;
    if (W > (size_t)1 << 16 || H > (size_t)1 << 16 || W * H > (size_t)1 << 30) goto out;   /* not a region's layout */
    for (v = 0; v < mnv; v++) { uv[2 * v] = muv[2 * v] - ou; uv[2 * v + 1] = muv[2 * v + 1] - ov; }
    for (f = 0; f < mnf; f++) {
        int q = 0;
        fid[f] = (int32_t)f;
        for (q = 0; q < 3; q++) if (bridged[(size_t)node_of[(size_t)mfaces[3 * f + (size_t)q]]]) isb[f] = 1;
        use[f] = (uint8_t)!isb[f];
    }
    has = (uint8_t *)calloc(W * H, 1);
    P = (float *)malloc(W * H * 3 * sizeof *P);
    if (has == NULL || P == NULL) { marked = -1; goto out; }
    if (CloseupObs_add_faces(&o, mverts, uv, mfaces, mnf, use, fid, &gate, NULL, NULL) != 0) { marked = -1; goto out; }
    for (k = 0; k < o.n; k++) {   /* the region's other surface, first sample per pixel */
        const long x = (long)floor(o.uv[2 * k]), y = (long)floor(o.uv[2 * k + 1]);
        size_t at = 0;
        if (x < 0 || y < 0 || (size_t)x >= W || (size_t)y >= H) continue;
        at = (size_t)y * W + (size_t)x;
        if (has[at]) continue;
        has[at] = 1;
        memcpy(&P[3 * at], &o.p[3 * k], 3 * sizeof *P);
    }
    CloseupObs_free(&o);
    memset(&o, 0, sizeof o);
    for (f = 0; f < mnf; f++) use[f] = isb[f];
    if (CloseupObs_add_faces(&o, mverts, uv, mfaces, mnf, use, fid, &gate, NULL, NULL) != 0) { marked = -1; goto out; }
    for (k = 0; k < o.n; k++) {   /* the bridges' samples that land on it elsewhere in 3-D */
        const long x = (long)floor(o.uv[2 * k]), y = (long)floor(o.uv[2 * k + 1]);
        size_t at = 0;
        double dd = 0.0;
        int d = 0;
        if (x < 0 || y < 0 || (size_t)x >= W || (size_t)y >= H) continue;
        at = (size_t)y * W + (size_t)x;
        if (!has[at] || o.chart[k] < 0 || bad_face[o.chart[k]]) continue;
        for (d = 0; d < 3; d++) { const double e = (double)o.p[3 * k + (size_t)d] - P[3 * at + (size_t)d]; dd += e * e; }
        if (dd > SHEET_FUSE_KEPT_VOX * SHEET_FUSE_KEPT_VOX) { bad_face[o.chart[k]] = 1; marked++; }
    }
out:
    CloseupObs_free(&o);
    free(uv); free(use); free(isb); free(fid); free(has); free(P);
    return marked;
}

/* (v10f) a bridge never lies over another layer: an input face under a bridged node (its local-uv triangle covers the
 * node) whose 3-D point there lies more than SHEET_FUSE_KEPT_VOX from the bridge is papyrus the region keeps as it was
 * (sf_shown) -- two surfaces under one pixel, a contested place -- so the node leaves the bridge.  The input faces the
 * observation gate dropped never reach g.dist, so the contested rule before the bridge cannot see them (v10e2 stacked
 * 17,337 px on col27's 16 largest regions, v8 6,335).  Returns the nodes removed, -1 on no memory. */
static long sf_unbridge_over_layers(const SheetFuseRegion *r, const double *luv, CloseupGrid *g, uint8_t *bridged)
{
    const size_t nn = g->ni * g->nj;
    const double kk = (double)SHEET_FUSE_KEPT_VOX * (double)SHEET_FUSE_KEPT_VOX;
    uint8_t *over = (uint8_t *)calloc(nn ? nn : 1, 1);
    size_t f = 0, k = 0;
    long gone = 0;
    if (over == NULL) return -1;
    for (f = 0; f < r->nf; f++) {
        const int32_t *t = &r->faces[3 * f];
        const double *a = &luv[2 * (size_t)t[0]], *b = &luv[2 * (size_t)t[1]], *c = &luv[2 * (size_t)t[2]];
        const double det = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
        const double umin = fmin(a[0], fmin(b[0], c[0])), umax = fmax(a[0], fmax(b[0], c[0]));
        const double vmin = fmin(a[1], fmin(b[1], c[1])), vmax = fmax(a[1], fmax(b[1], c[1]));
        long i0 = 0, i1 = 0, j0 = 0, j1 = 0, i = 0, j = 0;
        if (!(fabs(det) > 1e-12) || !isfinite(det)) continue;
        i0 = (long)ceil((umin - g->u0) / g->h); i1 = (long)floor((umax - g->u0) / g->h);
        j0 = (long)ceil((vmin - g->v0) / g->h); j1 = (long)floor((vmax - g->v0) / g->h);
        if (i0 < 0) i0 = 0;
        if (j0 < 0) j0 = 0;
        if (i1 >= (long)g->ni) i1 = (long)g->ni - 1;
        if (j1 >= (long)g->nj) j1 = (long)g->nj - 1;
        for (j = j0; j <= j1; j++) for (i = i0; i <= i1; i++) {
            const size_t n = (size_t)j * g->ni + (size_t)i;
            const double u = g->u0 + g->h * (double)i, v = g->v0 + g->h * (double)j;
            double l1 = 0.0, l2 = 0.0, l0 = 0.0, d2 = 0.0;
            int q = 0;
            if (!bridged[n] || over[n]) continue;
            l1 = ((u - a[0]) * (c[1] - a[1]) - (v - a[1]) * (c[0] - a[0])) / det;
            l2 = ((b[0] - a[0]) * (v - a[1]) - (b[1] - a[1]) * (u - a[0])) / det;
            l0 = 1.0 - l1 - l2;
            if (l0 < -1e-9 || l1 < -1e-9 || l2 < -1e-9) continue;
            for (q = 0; q < 3; q++) {
                const double p = l0 * r->verts[3 * (size_t)t[0] + (size_t)q] + l1 * r->verts[3 * (size_t)t[1] + (size_t)q] +
                                 l2 * r->verts[3 * (size_t)t[2] + (size_t)q];
                d2 += (p - (double)g->pos[3 * n + (size_t)q]) * (p - (double)g->pos[3 * n + (size_t)q]);
            }
            if (d2 > kk) over[n] = 1;
        }
    }
    for (k = 0; k < nn; k++) {
        if (!over[k] || !bridged[k]) continue;
        g->state[k] = CLOSEUP_NODE_NONE;
        g->pos[3 * k] = g->pos[3 * k + 1] = g->pos[3 * k + 2] = NAN;
        g->component[k] = -1; g->chart[k] = -1;
        bridged[k] = 0;
        gone++;
    }
    free(over);
    return gone;
}

int SheetFuse_region(const SheetFuseRegion *r, const SheetFuseGuard *guard, int metrics, SheetFuseOut *out,
                     SheetFuseStats *st, SheetFuseSkin *skin)
{
    const int untangle_on = SHEET_FUSE_UNTANGLE;   /* a variable: no constant condition */
    const int stack_guard = SHEET_FUSE_UNTANGLE_STACK_GUARD;
    CloseupObs obs;
    CloseupObsGate gate;
    CloseupGrid g;
    CloseupFitOpts fit;
    CloseupFitStats fs;
    CloseupFlatStats flat;
    int32_t *code = NULL, *mfaces = NULL, *node_of = NULL, *vmap = NULL, *patch = NULL;
    double *luv = NULL, ou = 0.0, ov = 0.0;   /* (v7) the region's uv at a local integer origin (ou, ov) */
    uint8_t *dbg = NULL;   /* SHEET_FUSE_DEBUG_DIR: the grid's node states as a picture (sf_debug_states) */
    const char *dbg_dir = getenv("SHEET_FUSE_DEBUG_DIR");
    uint8_t *vattr_in = NULL, *keep = NULL;
    uint8_t *contested = NULL, *bridged = NULL;   /* (v10) nodes another surface claims; nodes the crack bridge spans */
    uint8_t *why = NULL;   /* (v12 diagnosis) per node: why it stayed empty (1 contested, 2 over a layer, 3 layout, 4 record) */
    int kept_gate = 0;     /* (v12d) SHEET_FUSE_JOIN_KEPT_GATE, held in a variable */
    float *mverts = NULL, *mnrm = NULL;
    double *uvn = NULL, *muv = NULL;
    size_t mnv = 0, mnf = 0, f = 0, k = 0, nn = 0, nkept_v = 0, nkept_f = 0;
    double t0 = ves_clock_sec();
    int rc = -1, surface = 0;
    memset(st, 0, sizeof *st);
    memset(out, 0, sizeof *out);
    memset(&obs, 0, sizeof obs);
    memset(&g, 0, sizeof g);
    memset(&fs, 0, sizeof fs);
    memset(&flat, 0, sizeof flat);
    CloseupFitOpts_default(&fit);
    st->faces_in = r->nf;
    st->flattened = -1;
    luv = (double *)malloc((r->nv ? r->nv : 1) * 2 * sizeof *luv);
    if (luv == NULL) goto done;
    {
        double umin = INFINITY, vmin = INFINITY;
        for (k = 0; k < r->nv; k++) {
            if (isfinite(r->uv[2 * k]) && r->uv[2 * k] < umin) umin = r->uv[2 * k];
            if (isfinite(r->uv[2 * k + 1]) && r->uv[2 * k + 1] < vmin) vmin = r->uv[2 * k + 1];
        }
        if (isfinite(umin)) ou = floor(umin) - 64.0;
        if (isfinite(vmin)) ov = floor(vmin) - 64.0;
        for (k = 0; k < r->nv; k++) { luv[2 * k] = r->uv[2 * k] - ou; luv[2 * k + 1] = r->uv[2 * k + 1] - ov; }
    }
    for (f = 0; f < r->nf; f++)
        st->area_in += sf_tri_area(&r->verts[3 * (size_t)r->faces[3 * f]], &r->verts[3 * (size_t)r->faces[3 * f + 1]],
                                   &r->verts[3 * (size_t)r->faces[3 * f + 2]]);
    if (metrics) {   /* the patchwork as it was */
        vattr_in = (uint8_t *)malloc(r->nv ? r->nv : 1);
        if (vattr_in == NULL) goto done;
        memset(vattr_in, SHEET_FUSE_ATTR_GJFILL, r->nv);
        for (f = 0; f < r->nf; f++) {                     /* source beats growth beats fill at a shared vertex */
            const uint8_t a = sf_kind_attr(r->face_kind[f]);
            int q = 0;
            for (q = 0; q < 3; q++) {
                uint8_t *t = &vattr_in[(size_t)r->faces[3 * f + (size_t)q]];
                if (a < *t) *t = a;
            }
        }
        if (SheetFuse_raster(r->verts, luv, r->faces, r->nf, vattr_in, &st->before) != 0) goto done;
    }

    /* observations: every face, its chart and kind in one code (chart * 4 + kind) */
    code = (int32_t *)malloc((r->nf ? r->nf : 1) * sizeof *code);
    if (code == NULL) goto done;
    for (f = 0; f < r->nf; f++) {
        const int32_t c = r->face_chart[f];
        code[f] = (c >= 0 && c < (INT32_MAX >> 2)) ? (int32_t)((c << 2) | (r->face_kind[f] & 3)) : (r->face_kind[f] & 3);
    }
    CloseupObsGate_default(&gate);
    if (CloseupObs_add_faces(&obs, r->verts, luv, r->faces, r->nf, NULL, code, &gate, NULL, &st->faces_gated) != 0)
        goto done;
    st->obs = obs.n;
    if (obs.n >= (size_t)CLOSEUP_FIT_MIN_OBS) {
        double umin = INFINITY, vmin = INFINITY, umax = -INFINITY, vmax = -INFINITY, mg = CLOSEUP_FILL_PX + 4.0;
        for (k = 0; k < obs.n; k++) {
            if (obs.uv[2 * k] < umin) umin = obs.uv[2 * k];
            if (obs.uv[2 * k] > umax) umax = obs.uv[2 * k];
            if (obs.uv[2 * k + 1] < vmin) vmin = obs.uv[2 * k + 1];
            if (obs.uv[2 * k + 1] > vmax) vmax = obs.uv[2 * k + 1];
        }
        if (((umax - umin + 2 * mg) / CLOSEUP_GRID_PX + 2) * ((vmax - vmin + 2 * mg) / CLOSEUP_GRID_PX + 2) <=
                (double)SHEET_FUSE_MAX_NODES &&
            CloseupGrid_alloc(&g, umin - mg, umax + mg, vmin - mg, vmax + mg, CLOSEUP_GRID_PX) == 0) {
            CloseupFitOpts_default(&fit);
            fit.bridge_all = 1;
            fit.bridge_px = fit.fill_px;
            surface = CloseupSurface_fit(&g, &obs, &fit, &fs) == 0;
        }
    }
    if (surface) {
        CloseupApronStats ap;
        CloseupProposalStats ps;
        CloseupDedupStats dd;
        size_t ndata = 0;
        long lk = 0;
        nn = g.ni * g.nj;
        st->nodes = nn;
        st->blobs = fs.blobs; st->bridges = fs.bridges; st->torn = fs.torn_stretch + fs.torn_float;
        st->resid_p50 = fs.resid_p50; st->resid_p90 = fs.resid_p90; st->obs_downweighted = fs.obs_downweighted;
        memset(&ap, 0, sizeof ap); memset(&ps, 0, sizeof ps); memset(&dd, 0, sizeof dd);
        if (dbg_dir != NULL && r->nf >= (size_t)(getenv("SHEET_FUSE_DEBUG_MIN_FACES") ? atol(getenv("SHEET_FUSE_DEBUG_MIN_FACES")) : 200000)) {
            dbg = (uint8_t *)calloc(nn, 1);
            if (dbg != NULL) for (k = 0; k < nn; k++) dbg[k] = g.state[k] == CLOSEUP_NODE_DATA ? 1 : g.state[k] == CLOSEUP_NODE_FILL ? 2 : 0;
        }
        why = (uint8_t *)calloc(nn ? nn : 1, 1);   /* (v12 diagnosis) why an empty node stayed empty */
        if (why == NULL) goto done;
        if (CloseupSurface_trim_apron(&g, SHEET_FUSE_APRON_PX, &ap) != 0) goto done;
        st->apron_dropped = ap.dropped;
        if (dbg != NULL) for (k = 0; k < nn; k++) if (dbg[k] == 2 && g.state[k] == CLOSEUP_NODE_NONE) dbg[k] = 5;
        /* every hole the region encloses: the close-up's Cartesian thin plate, STAGED (CloseupSurface_propose_fixed):
         * its metric is judged in the flattening below, not in the frame -- the frame is the patchwork's own layout,
         * which squeezed or stretched the gap (the 2026-11-30 col27 window: 6,740 of 8,074 refusals were 'stretch' of
         * median 3 nodes in the frame) */
        {   /* (v8) GrowPatch's standard (user 11-02): every gap narrower than two GrowPatch steps is bridged too -- the
             * footprint closed by SHEET_FUSE_MOUTH_PX; outside it (reached from the grid's border) is wall, so a bay
             * whose mouth the closing shuts is an enclosed hole, filled with its mouth */
            uint8_t *valid = (uint8_t *)malloc(nn), *closed = (uint8_t *)malloc(nn), *wall = (uint8_t *)calloc(nn, 1);
            int32_t *queue = (int32_t *)malloc(nn * sizeof *queue);
            const long rmouth = (long)floor(SHEET_FUSE_MOUTH_PX / g.h + 0.5);
            int bad = valid == NULL || closed == NULL || wall == NULL || queue == NULL || nn > (size_t)INT32_MAX;
            if (!bad) {
                size_t head = 0, tail = 0, x = 0, y = 0;
                for (k = 0; k < nn; k++) valid[k] = g.state[k] != CLOSEUP_NODE_NONE;
                bad = sf_close(valid, closed, g.ni, g.nj, rmouth) != 0;
                for (y = 0; y < g.nj && !bad; y++) for (x = 0; x < g.ni; x++) {   /* the outside: !closed from the border */
                    if (x != 0 && y != 0 && x + 1 != g.ni && y + 1 != g.nj) continue;
                    k = y * g.ni + x;
                    if (closed[k] || wall[k]) continue;
                    wall[k] = 1; queue[tail++] = (int32_t)k;
                }
                while (!bad && head < tail) {
                    const size_t at = (size_t)queue[head++], ax = at % g.ni, ay = at / g.ni;
                    const long nb[4][2] = { { -1, 0 }, { 1, 0 }, { 0, -1 }, { 0, 1 } };
                    int q = 0;
                    for (q = 0; q < 4; q++) {
                        const long nx = (long)ax + nb[q][0], ny = (long)ay + nb[q][1];
                        size_t b = 0;
                        if (nx < 0 || ny < 0 || (size_t)nx >= g.ni || (size_t)ny >= g.nj) continue;
                        b = (size_t)ny * g.ni + (size_t)nx;
                        if (closed[b] || wall[b]) continue;
                        wall[b] = 1; queue[tail++] = (int32_t)b;
                    }
                }
            }
            if (!bad) for (k = 0; k < nn; k++) if (!wall[k] && g.state[k] == CLOSEUP_NODE_NONE) why[k] = 7;   /* a hole the staging sees */
            if (!bad && CloseupSurface_propose_fixed_walled(&g, SHEET_FUSE_HOLE_REACH_PX, wall, 1, &patch, &ps) != 0) bad = 1;
            if (!bad) for (k = 0; k < nn; k++) if (patch[k] >= 0) why[k] = 0;   /* staged */
            free(valid); free(closed); free(wall); free(queue);
            if (bad) goto done;
        }
        st->holes_found = ps.holes; st->holes_staged = ps.proposed; st->holes_refused = ps.refused; st->hole_nodes = ps.nodes;
        st->holes_relaxed = ps.relaxed;
        if (dbg != NULL) for (k = 0; k < nn; k++) if (patch[k] >= 0) dbg[k] = 3;
        contested = (uint8_t *)calloc(nn ? nn : 1, 1);
        if (contested == NULL) goto done;
        for (k = 0; k < nn; k++) contested[k] = g.state[k] == CLOSEUP_NODE_FILL;
        if (CloseupSurface_dedup_fill(&g, CLOSEUP_DEDUP_VOX, CLOSEUP_DEDUP_FRAME_PX, CLOSEUP_DEDUP_COS, &dd) != 0) goto done;
        st->dedup_dropped = dd.dropped_fill;
        for (k = 0; k < nn; k++) contested[k] = contested[k] && g.state[k] == CLOSEUP_NODE_NONE;   /* (v10) the dedup's
                                                                                * drops: the surface is there already */
        if (guard != NULL) {   /* FILL over another region's papyrus: that papyrus is shown there */
            size_t gd = 0, gp = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1024) reduction(+ : gd, gp)
#endif
            for (lk = 0; lk < (long)nn; lk++) {
                double offn = 0.0;
                const size_t kk = (size_t)lk;
                if (g.state[kk] != CLOSEUP_NODE_FILL) continue;
                if (!SheetFuseGuard_near(guard, &g.pos[3 * kk], r->id, SHEET_FUSE_GUARD_VOX, &g.nrm[3 * kk], &offn)) continue;
                contested[kk] = 1;   /* (v10) another region's papyrus is here */
                g.state[kk] = CLOSEUP_NODE_NONE;
                g.pos[3 * kk] = g.pos[3 * kk + 1] = g.pos[3 * kk + 2] = NAN;
                g.chart[kk] = -1; g.component[kk] = -1;
                patch[kk] = -1;
                gd++;
                if (offn <= SHEET_FUSE_GUARD_PLANE_VOX) gp++;
            }
            st->guard_dropped = gd; st->guard_on_plane = gp;
        }
        for (k = 0; k < nn; k++) {
            ndata += g.state[k] == CLOSEUP_NODE_DATA;
            if (g.state[k] == CLOSEUP_NODE_NONE) patch[k] = -1;          /* the dedup's drops */
        }
        uvn = (double *)malloc(nn * 2 * sizeof *uvn);
        if (uvn == NULL) goto done;
        if (ndata > 0 && CloseupSurface_flatten_slim(&g, CLOSEUP_FLAT_PX, SHEET_FUSE_SLIM_ITERS, uvn, &flat) == 0) {
            st->flattened = 1;
            st->flat_logs_p50 = flat.logs_p50_after; st->flat_logs_p99 = flat.logs_p99_after;
        } else {   /* the SLIM rule: a refused solve keeps the prior layout (the region's own frame), reported */
            st->flattened = 0;
            for (k = 0; k < nn; k++) {
                uvn[2 * k] = g.state[k] != CLOSEUP_NODE_NONE ? g.u0 + g.h * (double)(k % g.ni) : NAN;
                uvn[2 * k + 1] = g.state[k] != CLOSEUP_NODE_NONE ? g.v0 + g.h * (double)(k / g.ni) : NAN;
            }
        }
        for (k = 0; k < nn; k++) {          /* a node no flattening reached is no surface (its faces are kept) */
            if (g.state[k] == CLOSEUP_NODE_NONE || (isfinite(uvn[2 * k]) && isfinite(uvn[2 * k + 1]))) continue;
            g.state[k] = CLOSEUP_NODE_NONE;
            g.pos[3 * k] = g.pos[3 * k + 1] = g.pos[3 * k + 2] = NAN;
            g.component[k] = -1; g.chart[k] = -1;
            patch[k] = -1;
        }
        if (CloseupSurface_mesh(&g, uvn, &mverts, &muv, &mnrm, &mfaces, &node_of, &mnv, &mnf) != 0) goto done;
        if (ps.proposed > 0 && mnf > 0) {   /* the staged patches' metric in the flattening: a failing patch goes whole */
            int32_t *fpatch = (int32_t *)malloc(mnf * sizeof *fpatch);
            double *fuv = (double *)malloc(mnv * 2 * sizeof *fuv);
            uint8_t *pass = (uint8_t *)malloc(ps.proposed);
            CloseupProposalMetricStats ms;
            size_t gone = 0;
            memset(&ms, 0, sizeof ms);
            int arc = -1;
            if (fpatch != NULL && fuv != NULL && pass != NULL) {
                for (k = 0; k < mnv; k++) {
                    const size_t n = (size_t)node_of[k];
                    fuv[2 * k] = g.u0 + g.h * (double)(n % g.ni); fuv[2 * k + 1] = g.v0 + g.h * (double)(n / g.ni);
                }
                for (f = 0; f < mnf; f++) {
                    int q = 0;
                    fpatch[f] = -1;
                    for (q = 0; q < 3; q++) {
                        const int32_t pp = patch[(size_t)node_of[(size_t)mfaces[3 * f + (size_t)q]]];
                        if (pp > fpatch[f]) fpatch[f] = pp;
                    }
                }
                arc = CloseupSurface_audit_proposal_metric(mverts, mnv, muv, fuv, mfaces, mnf, fpatch, ps.proposed, pass, &ms);
                if (arc == 0 && ms.refused_patches > 0) {   /* (v6) refused patches polished at full resolution, audited again */
                    const size_t before = ms.refused_patches;
                    const long mv = sf_polish(mverts, mnv, mfaces, mnf, muv, uvn, node_of, fpatch, pass);
                    if (mv < 0) fprintf(stderr, "[sheet_fuse] region %d: the full-resolution polish of %zu refused fills failed\n",
                                        r->id, before);
                    if (mv > 0)
                        arc = CloseupSurface_audit_proposal_metric(mverts, mnv, muv, fuv, mfaces, mnf, fpatch, ps.proposed, pass, &ms);
                    st->holes_polished = before - (ms.refused_patches < before ? ms.refused_patches : before);
                    st->polish_moved = mv > 0 ? (size_t)mv : 0;
                }
            }
            if (arc == 0) {
                st->holes_filled = ms.passed_patches; st->holes_metric_refused = ms.refused_patches;
                for (k = 0; k < nn; k++) {
                    if (patch[k] < 0 || pass[patch[k]]) continue;
                    if (dbg != NULL) dbg[k] = 4;
                    why[k] = 6;   /* (v12 diagnosis) a staged thin plate the metric audit refused */
                    g.state[k] = CLOSEUP_NODE_NONE;
                    g.pos[3 * k] = g.pos[3 * k + 1] = g.pos[3 * k + 2] = NAN;
                    g.component[k] = -1; g.chart[k] = -1;
                    gone++;
                }
            }
            free(fpatch); free(fuv); free(pass);
            if (arc != 0) goto done;
            if (gone > 0) {                   /* the mesh again without the refused patches */
                free(mverts); free(muv); free(mnrm); free(mfaces); free(node_of);
                mverts = NULL; muv = NULL; mnrm = NULL; mfaces = NULL; node_of = NULL;
                if (CloseupSurface_mesh(&g, uvn, &mverts, &muv, &mnrm, &mfaces, &node_of, &mnv, &mnf) != 0) goto done;
            }
        }
        {   /* (v10) the crack bridge of record over what is still open (sf_bridge_all); (v10b) its layout the harmonic
             * continuation of the flattening around it (sf_bridge_uv) -- the measured surface keeps its own -- then the
             * bridged faces polished at full resolution (v6's local SLIM, the rings around them pinned) */
            TifXYZBridgeStats bs;
            size_t nb = 0;
            bridged = (uint8_t *)calloc(nn ? nn : 1, 1);
            if (bridged == NULL) goto done;
            /* contested: where the surface is shown already (the dedup's drops) or another region's papyrus lies (the
             * guard's).  (v10c) NOT every empty node near an observation: v10b marked those and left a ring of moths along
             * every bridged hole's rim (the rim's own data is within reach of the nodes just inside it) -- folds are the
             * record's own overlap and continuity guards' to leave open.  (v10e) But an empty node with an observation AT
             * it (closer than 0.75 of a node spacing) is papyrus the input shows there and the surface does not: another
             * layer, which the region keeps as it was -- a bridge over it would stack two surfaces under one pixel (v10c
             * on col27's 16 largest regions: stacked px 6,335 -> 17,400). */
            for (k = 0; k < nn; k++)
                if (g.state[k] == CLOSEUP_NODE_NONE && g.dist[k] < (float)(0.75 * g.h)) contested[k] = 1;
            for (k = 0; k < nn; k++) st->contested_nodes += contested[k] && g.state[k] == CLOSEUP_NODE_NONE;
            for (k = 0; k < nn; k++) if (contested[k] && g.state[k] == CLOSEUP_NODE_NONE && why[k] == 0) why[k] = 1;
            if (sf_bridge_all(&g, contested, bridged, &bs, &st->bridge_bays) != 0) goto done;
            for (k = 0; k < nn; k++) if (bridged[k]) why[k] = 5;   /* bridged (for now) */
            {
                const long over = sf_unbridge_over_layers(r, luv, &g, bridged);
                if (over < 0) goto done;
                st->bridge_over_layers = (size_t)over;
                for (k = 0; k < nn; k++) if (why[k] == 5 && !bridged[k]) why[k] = 2;
            }
            for (k = 0; k < nn; k++) nb += bridged[k];
            st->bridge_components = bs.components; st->bridge_unsolved = bs.components_unsolved;
            st->bridge_mixed = bs.components_mixed; st->bridge_discontinuous = bs.components_discontinuous;
            st->bridge_overlapping = bs.components_overlapping;
            if (nb > 0) {
                if (st->flattened == 1) {
                    const long gone_uv = sf_bridge_uv(&g, uvn, bridged, &st->bridge_uv_laid);
                    if (gone_uv < 0) goto done;
                    st->bridge_unflattened = (size_t)gone_uv;
                } else {   /* the frame kept (a refused first solve): the bridges at their frame places */
                    for (k = 0; k < nn; k++) {
                        if (!bridged[k]) continue;
                        uvn[2 * k] = g.u0 + g.h * (double)(k % g.ni); uvn[2 * k + 1] = g.v0 + g.h * (double)(k / g.ni);
                    }
                }
                free(mverts); free(muv); free(mnrm); free(mfaces); free(node_of);
                mverts = NULL; muv = NULL; mnrm = NULL; mfaces = NULL; node_of = NULL;
                if (CloseupSurface_mesh(&g, uvn, &mverts, &muv, &mnrm, &mfaces, &node_of, &mnv, &mnf) != 0) goto done;
                if (mnf > 0) {   /* (v10d) a harmonic layout can fold over in a strongly concave hole (col27 region 121180:
                                  * 844 of 90,485 bridge faces flipped, none else; SLIM cannot start from a flip): the bridged
                                  * nodes of a face turned against the layout leave, the rest is meshed again */
                    double sgn = 0.0;
                    size_t dropped = 0;
                    uint8_t *stk_face = NULL;   /* (v13b) bridge faces over the region's other surface in the layout */
                    for (f = 0; f < mnf; f++) {   /* the layout's own orientation: the sum over the faces of no bridge */
                        const int32_t *t = &mfaces[3 * f];
                        const double *a = &muv[2 * (size_t)t[0]], *b = &muv[2 * (size_t)t[1]], *c = &muv[2 * (size_t)t[2]];
                        if (bridged[(size_t)node_of[(size_t)t[0]]] || bridged[(size_t)node_of[(size_t)t[1]]] ||
                            bridged[(size_t)node_of[(size_t)t[2]]]) continue;
                        sgn += (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
                    }
                    if (untangle_on && st->flattened == 1 && sgn != 0.0 &&   /* (v13) untangled first; dropped only if not */
                        sf_untangle_bridges(mverts, muv, mnv, mfaces, mnf, node_of, bridged, sgn, uvn, &st->bridge_turned_nodes,
                                            &st->untangle_clusters, &st->untangle_solved, &st->untangle_ringed,
                                            &st->untangle_measured) != 0) goto done;
                    if (untangle_on && stack_guard && st->flattened == 1 && sgn != 0.0) {
                        long sk = 0;
                        stk_face = (uint8_t *)calloc(mnf, 1);
                        if (stk_face == NULL) goto done;
                        sk = sf_bridges_stacked(mverts, muv, mnv, mfaces, mnf, node_of, bridged, stk_face);
                        if (sk < 0) { free(stk_face); goto done; }
                    }
                    for (f = 0; f < mnf && sgn != 0.0; f++) {
                        const int32_t *t = &mfaces[3 * f];
                        const double *a = &muv[2 * (size_t)t[0]], *b = &muv[2 * (size_t)t[1]], *c = &muv[2 * (size_t)t[2]];
                        const double ar = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
                        const int over = stk_face != NULL && stk_face[f];
                        int q = 0;
                        if (ar * sgn > 0.0 && !over) continue;
                        for (q = 0; q < 3; q++) {
                            const size_t n = (size_t)node_of[(size_t)t[q]];
                            if (!bridged[n]) continue;
                            g.state[n] = CLOSEUP_NODE_NONE;
                            g.pos[3 * n] = g.pos[3 * n + 1] = g.pos[3 * n + 2] = NAN;
                            g.component[n] = -1; g.chart[n] = -1;
                            uvn[2 * n] = uvn[2 * n + 1] = NAN;
                            bridged[n] = 0;
                            dropped++;
                            if (ar * sgn > 0.0) st->untangle_stacked++;   /* fold-free, but over the region's other surface */
                        }
                    }
                    free(stk_face);
                    stk_face = NULL;
                    st->bridge_unflattened += dropped;
                    if (dropped > 0) {
                        free(mverts); free(muv); free(mnrm); free(mfaces); free(node_of);
                        mverts = NULL; muv = NULL; mnrm = NULL; mfaces = NULL; node_of = NULL;
                        if (CloseupSurface_mesh(&g, uvn, &mverts, &muv, &mnrm, &mfaces, &node_of, &mnv, &mnf) != 0) goto done;
                    }
                }
                for (k = 0; k < nn; k++) if (why[k] == 5 && !bridged[k]) why[k] = 3;   /* the layout pass dropped it */
                if (st->flattened == 1 && mnf > 0) {
                    int32_t *fp = (int32_t *)malloc(mnf * sizeof *fp);
                    uint8_t pass0 = 0;
                    long mv = 0;
                    if (fp == NULL) goto done;
                    for (f = 0; f < mnf; f++) {
                        int q = 0;
                        fp[f] = -1;
                        for (q = 0; q < 3; q++) if (bridged[(size_t)node_of[(size_t)mfaces[3 * f + (size_t)q]]]) fp[f] = 0;
                    }
                    mv = sf_polish(mverts, mnv, mfaces, mnf, muv, uvn, node_of, fp, &pass0);
                    if (mv < 0)
                        fprintf(stderr, "[sheet_fuse] region %d: the full-resolution polish of the bridges was refused (their "
                                        "harmonic layout kept)\n", r->id);
                    free(fp);
                }
            }
            for (k = 0; k < nn; k++) st->bridge_nodes += bridged[k] != 0;
            {   /* (v12 diagnosis) the empty nodes the region still encloses (no path of empty nodes to the border), by why */
                int32_t *bq = (int32_t *)malloc((nn ? nn : 1) * sizeof *bq);
                uint8_t *reach = (uint8_t *)calloc(nn ? nn : 1, 1);
                size_t head = 0, tail = 0, x = 0, y = 0;
                if (bq == NULL || reach == NULL) { free(bq); free(reach); goto done; }
                for (y = 0; y < g.nj; y++) for (x = 0; x < g.ni; x++) {
                    if (x != 0 && y != 0 && x + 1 != g.ni && y + 1 != g.nj) continue;
                    k = y * g.ni + x;
                    if (g.state[k] != CLOSEUP_NODE_NONE || reach[k]) continue;
                    reach[k] = 1; bq[tail++] = (int32_t)k;
                }
                while (head < tail) {
                    const size_t at = (size_t)bq[head++], ax = at % g.ni, ay = at / g.ni;
                    const long nb4[4][2] = { { -1, 0 }, { 1, 0 }, { 0, -1 }, { 0, 1 } };
                    int c4 = 0;
                    for (c4 = 0; c4 < 4; c4++) {
                        const long nx = (long)ax + nb4[c4][0], ny = (long)ay + nb4[c4][1];
                        size_t b = 0;
                        if (nx < 0 || ny < 0 || (size_t)nx >= g.ni || (size_t)ny >= g.nj) continue;
                        b = (size_t)ny * g.ni + (size_t)nx;
                        if (g.state[b] != CLOSEUP_NODE_NONE || reach[b]) continue;
                        reach[b] = 1; bq[tail++] = (int32_t)b;
                    }
                }
                for (k = 0; k < nn; k++) {
                    if (g.state[k] != CLOSEUP_NODE_NONE || reach[k]) continue;
                    if (why[k] == 1) st->open_contested++;
                    else if (why[k] == 2) st->open_over_layer++;
                    else if (why[k] == 3) st->open_layout++;
                    else if (why[k] == 6) st->open_audit++;
                    else if (why[k] == 7) st->open_staging++;
                    else { st->open_record++; why[k] = 4; }
                    if (dbg != NULL) dbg[k] = (uint8_t)(6 + why[k]);
                }
                free(bq); free(reach);
            }
            if (dbg != NULL) for (k = 0; k < nn; k++) if (bridged[k]) dbg[k] = 6;
        }
        if (SHEET_FUSE_FULL_POLISH_ITERS > 0 && st->flattened == 1 && mnf > 0) {   /* (v11) the whole surface at full
                                                                                    * resolution (sf_polish_all) */
            const long mv = sf_polish_all(mverts, mnv, mfaces, mnf, muv, uvn, node_of);
            st->full_polish = mv > 0 ? 1 : mv == 0 ? 0 : -1;
            if (mv < 0) fprintf(stderr, "[sheet_fuse] region %d: the full-resolution SLIM was refused (coarse layout kept)\n",
                                r->id);
        }
        for (k = 0; k < nn; k++) {
            st->data_nodes += g.state[k] == CLOSEUP_NODE_DATA;
            st->fill_nodes += g.state[k] == CLOSEUP_NODE_FILL;
        }
        if (skin != NULL) {   /* the valid nodes at their places in the OUTPUT layout (v12c: the flattened uvn the placement
                               * then moves; the frame place where no flattening reached the node): the placement's contacts.
                               * Before v12c the frame places (the grow-join's own layout, distorted against the flattened
                               * one): the col27 window's rigid fits refused 334 touching pairs, the four largest the same
                               * papyrus band in CT */
            size_t ns = 0, w = 0;
            for (k = 0; k < nn; k++) ns += g.state[k] == CLOSEUP_NODE_DATA;   /* observed papyrus only: a fill never
                                                                                 * makes a contact */
            skin->pos = (float *)malloc((ns ? ns : 1) * 3 * sizeof *skin->pos);
            skin->nrm = (float *)malloc((ns ? ns : 1) * 3 * sizeof *skin->nrm);
            skin->tu = (float *)malloc((ns ? ns : 1) * 3 * sizeof *skin->tu);
            skin->tv = (float *)malloc((ns ? ns : 1) * 3 * sizeof *skin->tv);
            skin->uv = (double *)malloc((ns ? ns : 1) * 2 * sizeof *skin->uv);
            if (skin->pos == NULL || skin->nrm == NULL || skin->tu == NULL || skin->tv == NULL || skin->uv == NULL) {
                SheetFuseSkin_free(skin); goto done;
            }
            for (k = 0; k < nn; k++) {
                const size_t i = k % g.ni, j = k / g.ni;
                double J[4] = { 1.0, 0.0, 0.0, 1.0 };   /* d(output u, v) / d(frame u, v) at the node (v12c) */
                int out_ok = 0;
                if (g.state[k] != CLOSEUP_NODE_DATA) continue;
                memcpy(&skin->pos[3 * w], &g.pos[3 * k], 3 * sizeof *skin->pos);
                memcpy(&skin->nrm[3 * w], &g.nrm[3 * k], 3 * sizeof *skin->nrm);
                out_ok = uvn != NULL && isfinite(uvn[2 * k]) && isfinite(uvn[2 * k + 1]);
                if (out_ok) {   /* the layout's Jacobian from the neighbours (central where both, else one-sided) */
                    int dir = 0;
                    for (dir = 0; dir < 2; dir++) {
                        const size_t step = dir == 0 ? 1 : g.ni;
                        const int lo = dir == 0 ? i > 0 : j > 0, hi = dir == 0 ? i + 1 < g.ni : j + 1 < g.nj;
                        const int vlo = lo && g.state[k - step] != CLOSEUP_NODE_NONE && isfinite(uvn[2 * (k - step)]) &&
                                        isfinite(uvn[2 * (k - step) + 1]);
                        const int vhi = hi && g.state[k + step] != CLOSEUP_NODE_NONE && isfinite(uvn[2 * (k + step)]) &&
                                        isfinite(uvn[2 * (k + step) + 1]);
                        const size_t a = vlo ? k - step : k, b = vhi ? k + step : k;
                        const double span = g.h * (double)((vlo ? 1 : 0) + (vhi ? 1 : 0));
                        if (span <= 0.0) continue;
                        J[dir] = (uvn[2 * b] - uvn[2 * a]) / span;            /* dU / d(frame dir) */
                        J[2 + dir] = (uvn[2 * b + 1] - uvn[2 * a + 1]) / span; /* dV / d(frame dir) */
                    }
                }
                {   /* the tangents per OUTPUT px: [tu tv] J^-1 (the contacts' sub-node offsets land in the output layout) */
                    const double det = J[0] * J[3] - J[1] * J[2];
                    const int output_skins = SHEET_FUSE_JOIN_OUTPUT_SKINS;   /* a variable: no constant condition */
                    int d = 0;
                    if (output_skins && out_ok && det > 1e-6) {
                        const double i00 = J[3] / det, i01 = -J[1] / det, i10 = -J[2] / det, i11 = J[0] / det;
                        for (d = 0; d < 3; d++) {
                            const double tu = g.tu[3 * k + (size_t)d], tv = g.tv[3 * k + (size_t)d];
                            skin->tu[3 * w + (size_t)d] = (float)(tu * i00 + tv * i10);
                            skin->tv[3 * w + (size_t)d] = (float)(tu * i01 + tv * i11);
                        }
                        skin->uv[2 * w] = uvn[2 * k]; skin->uv[2 * w + 1] = uvn[2 * k + 1];
                    } else {   /* no flattened layout there: the frame place and frame tangents */
                        memcpy(&skin->tu[3 * w], &g.tu[3 * k], 3 * sizeof *skin->tu);
                        memcpy(&skin->tv[3 * w], &g.tv[3 * k], 3 * sizeof *skin->tv);
                        skin->uv[2 * w] = g.u0 + g.h * (double)i; skin->uv[2 * w + 1] = g.v0 + g.h * (double)j;
                    }
                }
                w++;
            }
            skin->n = w;
        }
    }

    /* the input faces the fused surface does not show: kept as they were */
    keep = (uint8_t *)calloc(r->nf ? r->nf : 1, 1);
    vmap = (int32_t *)malloc((r->nv ? r->nv : 1) * sizeof *vmap);
    if (keep == NULL || vmap == NULL) goto done;
    for (k = 0; k < r->nv; k++) vmap[k] = -1;
    {
        long lf = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4096)
#endif
        for (lf = 0; lf < (long)r->nf; lf++) {
            const size_t ff = (size_t)lf;
            double u = 0.0, v = 0.0, p[3] = { 0.0, 0.0, 0.0 };
            int q = 0, d = 0;
            for (q = 0; q < 3; q++) {
                const size_t w = (size_t)r->faces[3 * ff + (size_t)q];
                u += luv[2 * w] / 3.0; v += luv[2 * w + 1] / 3.0;
                for (d = 0; d < 3; d++) p[d] += (double)r->verts[3 * w + (size_t)d] / 3.0;
            }
            keep[ff] = (uint8_t)(!surface || !isfinite(u) || !isfinite(v) || !sf_shown(&g, uvn, u, v, p));
        }
    }
    for (f = 0; f < r->nf; f++) {
        int q = 0;
        if (!keep[f]) continue;
        nkept_f++;
        st->kept_area += sf_tri_area(&r->verts[3 * (size_t)r->faces[3 * f]], &r->verts[3 * (size_t)r->faces[3 * f + 1]],
                                     &r->verts[3 * (size_t)r->faces[3 * f + 2]]);
        for (q = 0; q < 3; q++) {
            const size_t w = (size_t)r->faces[3 * f + (size_t)q];
            if (vmap[w] < 0) vmap[w] = (int32_t)(mnv + nkept_v++);
        }
    }
    st->kept_faces = nkept_f;

    /* the output: the fused mesh, then the kept faces */
    out->nv = mnv + nkept_v; out->nf = mnf + nkept_f;
    out->verts = (float *)malloc((out->nv ? out->nv : 1) * 3 * sizeof *out->verts);
    out->uv = (double *)malloc((out->nv ? out->nv : 1) * 2 * sizeof *out->uv);
    out->faces = (int32_t *)malloc((out->nf ? out->nf : 1) * 3 * sizeof *out->faces);
    out->chart = (int32_t *)malloc((out->nv ? out->nv : 1) * sizeof *out->chart);
    out->attr = (uint8_t *)malloc(out->nv ? out->nv : 1);
    if (out->verts == NULL || out->uv == NULL || out->faces == NULL || out->chart == NULL || out->attr == NULL) goto done;
    if (mnv > 0) {
        memcpy(out->verts, mverts, mnv * 3 * sizeof *out->verts);
        memcpy(out->uv, muv, mnv * 2 * sizeof *out->uv);
        memcpy(out->faces, mfaces, mnf * 3 * sizeof *out->faces);
        for (k = 0; k < mnv; k++) {
            const size_t n = (size_t)node_of[k];
            if (g.state[n] == CLOSEUP_NODE_DATA && g.chart[n] >= 0) {
                out->chart[k] = g.chart[n] >> 2;
                out->attr[k] = sf_kind_attr(g.chart[n] & 3);
            } else {
                out->chart[k] = -1;
                out->attr[k] = (bridged != NULL && bridged[n]) ? SHEET_FUSE_ATTR_BRIDGE : SHEET_FUSE_ATTR_FILL;
            }
        }
    }
    for (k = 0; k < r->nv; k++) {
        size_t w = 0;
        if (vmap[k] < 0) continue;
        w = (size_t)vmap[k];
        memcpy(&out->verts[3 * w], &r->verts[3 * k], 3 * sizeof *out->verts);
        if (surface) sf_carry(&g, uvn, luv[2 * k], luv[2 * k + 1], &out->uv[2 * w], &out->uv[2 * w + 1]);
        else { out->uv[2 * w] = luv[2 * k]; out->uv[2 * w + 1] = luv[2 * k + 1]; }
        out->chart[w] = -1;
        out->attr[w] = SHEET_FUSE_ATTR_KEPT;
    }
    {
        size_t o = mnf;
        for (f = 0; f < r->nf; f++) {
            int q = 0;
            if (!keep[f]) continue;
            for (q = 0; q < 3; q++) {
                const size_t w = (size_t)r->faces[3 * f + (size_t)q];
                out->faces[3 * o + (size_t)q] = vmap[w];
                out->chart[(size_t)vmap[w]] = r->face_chart[f];
                out->attr[(size_t)vmap[w]] = (uint8_t)(SHEET_FUSE_ATTR_KEPT + (r->face_kind[f] & 3));
            }
            o++;
        }
    }
    if (dbg != NULL) {   /* black none (torn, never observed), grey data, blue fill, green a thin plate, red refused, dark apron,
                          * yellow the crack bridge (v10) */
        static const uint8_t col[14][3] = { { 0, 0, 0 }, { 150, 150, 150 }, { 70, 110, 230 }, { 60, 190, 90 }, { 230, 50, 50 },
                                            { 45, 45, 45 }, { 240, 210, 40 },
                                            /* (v12 diagnosis) enclosed and still empty: contested, over a layer, dropped by
                                             * the layout, left by the record, -, a thin plate the audit refused, a hole the
                                             * staging refused */
                                            { 230, 0, 230 }, { 140, 70, 220 }, { 255, 140, 0 }, { 170, 0, 0 }, { 0, 0, 0 },
                                            { 255, 120, 180 }, { 0, 170, 170 } };
        uint8_t *rgb = (uint8_t *)malloc(nn * 3);
        char path[2048];
        if (rgb != NULL && g.ni < (size_t)INT32_MAX && g.nj < (size_t)INT32_MAX) {
            for (k = 0; k < nn; k++) memcpy(&rgb[3 * k], col[dbg[k] < 14 ? dbg[k] : 0], 3);
            snprintf(path, sizeof path, "%s/region_%d_states.png", dbg_dir, r->id);
            if (VesPng_write_rgb(path, rgb, (int)g.ni, (int)g.nj) == 0)
                fprintf(stderr, "[sheet_fuse] region %d: node states -> %s (%zu x %zu)\n", r->id, path, g.ni, g.nj);
            {   /* (v12 diagnosis) the grid itself: ni, nj (u64), u0, v0, h (f64), pos [nn*3] f32, nrm [nn*3] f32,
                 * dist [nn] f32, state [nn] u8, picture code [nn] u8 */
                FILE *gf = NULL;
                snprintf(path, sizeof path, "%s/region_%d_grid.bin", dbg_dir, r->id);
                gf = fopen(path, "wb");
                if (gf != NULL) {
                    const uint64_t dims[2] = { (uint64_t)g.ni, (uint64_t)g.nj };
                    const double fr[3] = { g.u0, g.v0, g.h };
                    int okw = fwrite(dims, sizeof dims, 1, gf) == 1 && fwrite(fr, sizeof fr, 1, gf) == 1 &&
                              fwrite(g.pos, sizeof(float), nn * 3, gf) == nn * 3 && fwrite(g.nrm, sizeof(float), nn * 3, gf) == nn * 3 &&
                              fwrite(g.dist, sizeof(float), nn, gf) == nn && fwrite(g.state, 1, nn, gf) == nn &&
                              fwrite(dbg, 1, nn, gf) == nn;
                    if (fclose(gf) != 0) okw = 0;
                    if (okw) fprintf(stderr, "[sheet_fuse] region %d: grid -> %s\n", r->id, path);
                }
            }
        }
        free(rgb);
    }
    st->out_nv = out->nv; st->out_nf = out->nf;
    if (metrics && SheetFuse_raster(out->verts, out->uv, out->faces, out->nf, out->attr, &st->after) != 0) goto done;
    for (k = 0; k < out->nv; k++) { out->uv[2 * k] += ou; out->uv[2 * k + 1] += ov; }   /* back to the sheet's layout */
    kept_gate = SHEET_FUSE_JOIN_KEPT_GATE;
    if (kept_gate && skin != NULL && skin->n > 0) {   /* (v12d) the kept input faces' vertices: the stacking gate sees them too */
        size_t nk = 0, w = 0;
        for (k = 0; k < out->nv; k++) nk += out->attr[k] >= SHEET_FUSE_ATTR_KEPT && out->attr[k] < SHEET_FUSE_ATTR_KEPT + 3;
        if (nk > 0) {
            skin->kpos = (float *)malloc(nk * 3 * sizeof *skin->kpos);
            skin->kuv = (double *)malloc(nk * 2 * sizeof *skin->kuv);
            if (skin->kpos == NULL || skin->kuv == NULL) { SheetFuseSkin_free(skin); goto done; }
            for (k = 0; k < out->nv; k++) {
                if (!(out->attr[k] >= SHEET_FUSE_ATTR_KEPT && out->attr[k] < SHEET_FUSE_ATTR_KEPT + 3)) continue;
                memcpy(&skin->kpos[3 * w], &out->verts[3 * k], 3 * sizeof *skin->kpos);
                skin->kuv[2 * w] = out->uv[2 * k]; skin->kuv[2 * w + 1] = out->uv[2 * k + 1];   /* shifted already */
                w++;
            }
            skin->kn = w;
        }
    }
    if (skin != NULL) for (k = 0; k < skin->n; k++) { skin->uv[2 * k] += ou; skin->uv[2 * k + 1] += ov; }
    rc = 0;
done:
    if (rc != 0) SheetFuseOut_free(out);
    CloseupObs_free(&obs);
    CloseupGrid_free(&g);
    free(code); free(mfaces); free(node_of); free(vmap); free(vattr_in); free(keep); free(patch); free(luv); free(dbg);
    free(mverts); free(mnrm); free(uvn); free(muv); free(contested); free(bridged); free(why);
    st->seconds = ves_clock_sec() - t0;
    return rc;
}

/* ---------------------------------------------------------------------------------------------------- selftest */

/* a cylinder of radius R about the z axis: u arc length, v height, n = the offset along the outward normal */
static void sf_cyl(double R, double u, double v, double n, float p[3])
{
    p[0] = (float)v;
    p[1] = (float)((R + n) * sin(u / R));
    p[2] = (float)((R + n) * cos(u / R));
}

typedef struct SfTestMesh {
    size_t nv, nf, cv, cf;
    float *verts; double *uv; int32_t *faces, *chart; uint8_t *kind;
} SfTestMesh;

static void sf_test_free(SfTestMesh *m) { free(m->verts); free(m->uv); free(m->faces); free(m->chart); free(m->kind); memset(m, 0, sizeof *m); }

/* a chart: the 1-px lattice of [u0, u1] x [v0, v1] on the cylinder (radius R, offset n), laid out at (u + du, v + dv);
 * hole (nullable [4]) = a box of the lattice left out */
static int sf_test_chart(SfTestMesh *m, double R, double n, long u0, long u1, long v0, long v1, double du, double dv,
                         const long *hole, int32_t chart, uint8_t kind)
{
    const size_t W = (size_t)(u1 - u0 + 1), H = (size_t)(v1 - v0 + 1);
    const size_t base = m->nv;
    size_t i = 0, j = 0;
    if (m->nv + W * H > m->cv) {
        size_t c = (m->nv + W * H) * 2;
        float *a = (float *)realloc(m->verts, c * 3 * sizeof *a); double *b = NULL;
        if (a == NULL) return -1;
        m->verts = a;
        b = (double *)realloc(m->uv, c * 2 * sizeof *b);
        if (b == NULL) return -1;
        m->uv = b; m->cv = c;
    }
    for (j = 0; j < H; j++) for (i = 0; i < W; i++) {
        const size_t w = base + j * W + i;
        const double u = (double)(u0 + (long)i), v = (double)(v0 + (long)j);
        sf_cyl(R, u, v, n, &m->verts[3 * w]);
        m->uv[2 * w] = u + du; m->uv[2 * w + 1] = v + dv;
    }
    m->nv += W * H;
    for (j = 0; j + 1 < H; j++) for (i = 0; i + 1 < W; i++) {
        const long u = u0 + (long)i, v = v0 + (long)j;
        const int32_t a = (int32_t)(base + j * W + i), b = a + 1, c = a + (int32_t)W, d = c + 1;
        int t = 0;
        if (hole != NULL && u + 1 > hole[0] && u < hole[1] && v + 1 > hole[2] && v < hole[3]) continue;
        if (m->nf + 2 > m->cf) {
            size_t cc = (m->nf + 2) * 2;
            int32_t *x = (int32_t *)realloc(m->faces, cc * 3 * sizeof *x), *y = NULL;
            uint8_t *z = NULL;
            if (x == NULL) return -1;
            m->faces = x;
            y = (int32_t *)realloc(m->chart, cc * sizeof *y);
            if (y == NULL) return -1;
            m->chart = y;
            z = (uint8_t *)realloc(m->kind, cc);
            if (z == NULL) return -1;
            m->kind = z; m->cf = cc;
        }
        for (t = 0; t < 2; t++) {
            int32_t *F = &m->faces[3 * m->nf];
            if (t == 0) { F[0] = a; F[1] = b; F[2] = d; } else { F[0] = a; F[1] = d; F[2] = c; }
            m->chart[m->nf] = chart; m->kind[m->nf] = kind;
            m->nf++;
        }
    }
    return 0;
}

static int32_t sf_test_root(int32_t *par, int32_t a)
{
    while (par[a] != a) { par[a] = par[par[a]]; a = par[a]; }
    return a;
}

/* connected pieces of the output's faces (fused_only: the fused mesh alone, the kept faces left out) */
static size_t sf_test_components(const SheetFuseOut *o, int fused_only)
{
    int32_t *par = (int32_t *)malloc((o->nv ? o->nv : 1) * sizeof *par);
    uint8_t *seen = (uint8_t *)calloc(o->nv ? o->nv : 1, 1);
    size_t f = 0, k = 0, n = 0;
    if (par == NULL || seen == NULL) { free(par); free(seen); return 0; }
    for (k = 0; k < o->nv; k++) par[k] = (int32_t)k;
    for (f = 0; f < o->nf; f++) {
        const int32_t a = o->faces[3 * f];
        int q = 0;
        if (fused_only && o->attr[a] >= SHEET_FUSE_ATTR_KEPT && o->attr[a] < SHEET_FUSE_ATTR_BRIDGE) continue;
        for (q = 1; q < 3; q++) {
            const int32_t x = sf_test_root(par, a), y = sf_test_root(par, o->faces[3 * f + (size_t)q]);
            if (x != y) par[x] = y;
        }
    }
    for (f = 0; f < o->nf; f++) {
        int32_t a = o->faces[3 * f];
        if (fused_only && o->attr[a] >= SHEET_FUSE_ATTR_KEPT && o->attr[a] < SHEET_FUSE_ATTR_BRIDGE) continue;
        a = sf_test_root(par, a);
        if (!seen[a]) { seen[a] = 1; n++; }
    }
    free(par); free(seen);
    return n;
}

static void sf_test_region(const SfTestMesh *m, int32_t id, SheetFuseRegion *r)
{
    r->nv = m->nv; r->nf = m->nf; r->verts = m->verts; r->uv = m->uv; r->faces = m->faces;
    r->face_chart = m->chart; r->face_kind = m->kind; r->id = id;
}

/* (v12c) The placement's skin carries the OUTPUT layout: region A with its frame stretched 10% along u (a layout SLIM does
 * not keep) -- every skin node sits exactly where its output vertex lies (the placement moves that layout), and the
 * skin's extent along u is the flattened sheet's, not the stretched frame's (the test tells the two apart). */
static int sf_test_skin_layout(const SfTestMesh *A)
{
    SfTestMesh S = *A;   /* shallow: only the layout replaced */
    SheetFuseRegion rs;
    SheetFuseOut o;
    SheetFuseStats st;
    SheetFuseSkin skin;
    double *uv = (double *)malloc((A->nv ? A->nv : 1) * 2 * sizeof *uv);
    double worst = 0.0, smin = INFINITY, smax = -INFINITY, fmin = INFINITY, fmax = -INFINITY, ratio = 0.0;
    size_t k = 0, q = 0, matched = 0;
    int fails = 0;
    memset(&o, 0, sizeof o); memset(&skin, 0, sizeof skin); memset(&st, 0, sizeof st);
    if (uv == NULL) return 1;
    for (k = 0; k < A->nv; k++) {
        uv[2 * k] = 1.1 * A->uv[2 * k]; uv[2 * k + 1] = A->uv[2 * k + 1];
        if (uv[2 * k] < fmin) fmin = uv[2 * k];
        if (uv[2 * k] > fmax) fmax = uv[2 * k];
    }
    S.uv = uv;
    sf_test_region(&S, 7, &rs);
    if (SheetFuse_region(&rs, NULL, 0, &o, &st, &skin) != 0 || st.flattened != 1 || skin.n == 0) {
        fprintf(stderr, "  FAIL: the skin test's region (flattened %d, skin %zu)\n", st.flattened, skin.n); fails++; goto out;
    }
    for (q = 0; q < skin.n; q++) {   /* the output vertex at the skin node's exact position */
        if (skin.uv[2 * q] < smin) smin = skin.uv[2 * q];
        if (skin.uv[2 * q] > smax) smax = skin.uv[2 * q];
        for (k = 0; k < o.nv; k++) {
            if (o.verts[3 * k] != skin.pos[3 * q] || o.verts[3 * k + 1] != skin.pos[3 * q + 1] ||
                o.verts[3 * k + 2] != skin.pos[3 * q + 2]) continue;
            {
                const double e = hypot(o.uv[2 * k] - skin.uv[2 * q], o.uv[2 * k + 1] - skin.uv[2 * q + 1]);
                if (e > worst) worst = e;
            }
            matched++;
            break;
        }
    }
    ratio = (fmax > fmin) ? (smax - smin) / (fmax - fmin) : 0.0;
    fprintf(stderr, "  skin layout (%s): %zu of %zu skin nodes matched, worst %.3g px off their output vertices; skin/frame extent "
            "along u %.3f\n", SHEET_FUSE_JOIN_OUTPUT_SKINS ? "output" : "frame", matched, skin.n, worst, ratio);
    if (SHEET_FUSE_JOIN_OUTPUT_SKINS ? (matched < skin.n - skin.n / 100 || worst > 1e-6 || !(ratio > 0.85 && ratio < 0.95))
                                     : (matched < skin.n - skin.n / 100 || !(worst > 1.0) || !(ratio > 0.97 && ratio < 1.03))) {
        fprintf(stderr, "  FAIL: the skin is not the %s layout\n", SHEET_FUSE_JOIN_OUTPUT_SKINS ? "output" : "frame"); fails++;
    }
out:
    SheetFuseOut_free(&o);
    SheetFuseSkin_free(&skin);
    free(uv);
    return fails;
}

/* (v10) the crack bridge on a grid: a tilted plane with a 10 x 10 node hole comes back bridged on the plane, in the
 * shore's component, its normals oriented like the shore's; a contested node in the hole stays open and the rest of
 * the hole still closes. */
/* (v12) A bay the closing shuts is the record's hole: a plane with a 30 x 30-node bay whose mouth is a 2-node channel to
 * the grid's edge.  Before v12 the record bridged the channel alone (inside its closing) and left the bay it closed off;
 * now every bay node is bridged, on the plane. */
static int sf_test_bridge_bay(void)
{
    CloseupGrid g;
    uint8_t *contested = NULL, *bridged = NULL;
    TifXYZBridgeStats bs;
    size_t k = 0, bay_nodes = 0, bay_bridged = 0, off = 0, bays = 0;
    int fails = 0;
    memset(&g, 0, sizeof g);
    if (CloseupGrid_alloc(&g, 0.0, 158.0, 0.0, 158.0, 2.0) != 0) return 1;
    contested = (uint8_t *)calloc(g.ni * g.nj, 1);
    bridged = (uint8_t *)calloc(g.ni * g.nj, 1);
    if (contested == NULL || bridged == NULL) { fails++; goto out; }
    for (k = 0; k < g.ni * g.nj; k++) {   /* the plane z = 5 + 0.1 u + 0.2 v */
        const size_t i = k % g.ni, j = k / g.ni;
        const double u = g.u0 + g.h * (double)i, v = g.v0 + g.h * (double)j;
        const int bay = i >= 25 && i < 55 && j >= 25 && j < 55, mouth = i >= 39 && i < 41 && j < 25;
        bay_nodes += bay != 0;
        g.state[k] = (bay || mouth) ? CLOSEUP_NODE_NONE : CLOSEUP_NODE_DATA;
        g.pos[3 * k] = (bay || mouth) ? NAN : (float)u; g.pos[3 * k + 1] = (bay || mouth) ? NAN : (float)v;
        g.pos[3 * k + 2] = (bay || mouth) ? NAN : (float)(5.0 + 0.1 * u + 0.2 * v);
        g.nrm[3 * k + 2] = 1.0f;
        g.component[k] = (bay || mouth) ? -1 : 0; g.chart[k] = (bay || mouth) ? -1 : 0;
    }
    if (sf_bridge_all(&g, contested, bridged, &bs, &bays) != 0) { fails++; goto out; }
    for (k = 0; k < g.ni * g.nj; k++) {
        const size_t i = k % g.ni, j = k / g.ni;
        if (!(i >= 25 && i < 55 && j >= 25 && j < 55)) continue;
        if (!bridged[k]) continue;
        bay_bridged++;
        if (fabs((double)g.pos[3 * k + 2] - (5.0 + 0.1 * (double)g.pos[3 * k] + 0.2 * (double)g.pos[3 * k + 1])) > 1e-3) off++;
    }
    fprintf(stderr, "  bridge bay: %zu of %zu bay nodes bridged (%zu bay candidates), %zu off the plane\n", bay_bridged, bay_nodes,
            bays, off);
    if (bay_bridged != bay_nodes || off != 0 || bays == 0) { fprintf(stderr, "  FAIL: the bay behind a narrow mouth\n"); fails++; }
    {   /* (v12e) its layout: the frame turned 3 degrees and stretched 1% at a far origin -- the bridged nodes (the bay and the
         * mouth up to its walled, no-flux end) continue it within half a pixel and no cell turns (a position's harmonic
         * squeezes the mouth's last cell by about a node) */
        const double th = 3.0 * 3.14159265358979323846 / 180.0, sc = 1.01;
        double *uvt = (double *)malloc(g.ni * g.nj * 2 * sizeof *uvt), worst = 0.0;
        long gone = 0;
        size_t turned = 0, i = 0, j = 0;
        if (uvt == NULL) { fails++; goto out; }
        for (k = 0; k < g.ni * g.nj; k++) {
            const double u = g.u0 + g.h * (double)(k % g.ni), v = g.v0 + g.h * (double)(k / g.ni);
            const int valid = g.state[k] != CLOSEUP_NODE_NONE && !bridged[k];
            uvt[2 * k] = valid ? 2.0e5 + sc * (cos(th) * u - sin(th) * v) : NAN;
            uvt[2 * k + 1] = valid ? -1.0e5 + sc * (sin(th) * u + cos(th) * v) : NAN;
        }
        gone = sf_bridge_uv(&g, uvt, bridged, NULL);
        for (k = 0; k < g.ni * g.nj; k++) {
            const double u = g.u0 + g.h * (double)(k % g.ni), v = g.v0 + g.h * (double)(k / g.ni);
            double e = 0.0;
            if (!bridged[k]) continue;
            e = hypot(uvt[2 * k] - (2.0e5 + sc * (cos(th) * u - sin(th) * v)), uvt[2 * k + 1] - (-1.0e5 + sc * (sin(th) * u + cos(th) * v)));
            if (e > worst) worst = e;
        }
        for (j = 0; j + 1 < g.nj; j++) for (i = 0; i + 1 < g.ni; i++) {   /* every cell with a bridged corner: still positive */
            const size_t a = j * g.ni + i, b = a + 1, c = a + g.ni, d = c + 1;
            if (!(bridged[a] || bridged[b] || bridged[c] || bridged[d])) continue;
            if (!isfinite(uvt[2 * a]) || !isfinite(uvt[2 * b]) || !isfinite(uvt[2 * c]) || !isfinite(uvt[2 * d])) continue;
            if ((uvt[2 * b] - uvt[2 * a]) * (uvt[2 * d + 1] - uvt[2 * a + 1]) - (uvt[2 * b + 1] - uvt[2 * a + 1]) * (uvt[2 * d] - uvt[2 * a]) <= 0.0 ||
                (uvt[2 * d] - uvt[2 * a]) * (uvt[2 * c + 1] - uvt[2 * a + 1]) - (uvt[2 * d + 1] - uvt[2 * a + 1]) * (uvt[2 * c] - uvt[2 * a]) <= 0.0)
                turned++;
        }
        fprintf(stderr, "  bridge bay layout (%s): %ld removed, worst %.3f px off the turned layout, %zu cells turned\n",
                SHEET_FUSE_BRIDGE_UV_DISPLACEMENT ? "displacement" : "position", gone, worst, turned);
        /* position (the default): the mouth's last cell squeezed by its no-flux end (1.248 px measured), never turned;
         * displacement (off): within half a pixel */
        if (gone != 0 || turned != 0 || worst > (SHEET_FUSE_BRIDGE_UV_DISPLACEMENT ? 0.5 : 2.0)) {
            fprintf(stderr, "  FAIL: the bay's layout\n"); fails++;
        }
        free(uvt);
    }
out:
    free(contested); free(bridged);
    CloseupGrid_free(&g);
    return fails;
}

/* (v12i) The record's two passes.  A plane (80 x 80 nodes) with a 30 x 30-node hole B that opens onto the grid's edge
 * through two channels: X, 2 nodes wide, up to the top edge between banks of one sheet; D, 3 nodes wide, down to the
 * bottom edge, whose right bank lies 300 vox off the plane (another wrap: any fill across it breaks the continuity
 * guard).  One walled pass makes X, B and D one candidate component and the record refuses it whole -- X's stretch
 * inside the closing goes with it (col27 region 113325).  The second pass, as published, bridges that stretch (it
 * leaves B and D apart there) and refuses D again.  (v12j) On the sheet's left edge (12 empty columns outside it) a notch
 * 26 rows tall and 8 deep is filled by another layer (contested) but for a 4-row slot S along its top: the record's
 * closing counts the layer as sheet and offers S, the walled pass's closing does not (the notch is wider than 20 nodes
 * without it) -- S lies in the walled pass's outside, which the second pass must leave as the first did. */
static void sf_two_pass_scene(CloseupGrid *g, uint8_t *contested)
{
    size_t k = 0;
    for (k = 0; k < g->ni * g->nj; k++) {
        const size_t i = k % g->ni, j = k / g->ni;
        const double u = g->u0 + g->h * (double)i, v = g->v0 + g->h * (double)j;
        const int layer = i >= 12 && i < 20 && j >= 36 && j < 58;
        const int hole = (i >= 25 && i < 55 && j >= 30 && j < 60) || (i >= 45 && i < 47 && j >= 60) ||
                         (i >= 38 && i < 41 && j < 30) || i < 12 || layer || (i >= 12 && i < 20 && j >= 58 && j < 62);
        const double off = (i >= 41 && j < 30) ? 300.0 : 0.0;
        if (contested != NULL) contested[k] = (uint8_t)layer;
        g->state[k] = hole ? CLOSEUP_NODE_NONE : CLOSEUP_NODE_DATA;
        g->pos[3 * k] = hole ? NAN : (float)u; g->pos[3 * k + 1] = hole ? NAN : (float)v;
        g->pos[3 * k + 2] = hole ? NAN : (float)(5.0 + 0.1 * u + 0.2 * v + off);
        g->nrm[3 * k] = 0.0f; g->nrm[3 * k + 1] = 0.0f; g->nrm[3 * k + 2] = 1.0f;
        g->component[k] = hole ? -1 : 0; g->chart[k] = hole ? -1 : 0;
    }
}

static int sf_test_bridge_two_pass(void)
{
    CloseupGrid g1, g2;
    uint8_t *contested = NULL, *b1 = NULL, *b2 = NULL;
    TifXYZBridgeStats bs;
    size_t k = 0, x1 = 0, x2 = 0, xn = 0, d1 = 0, d2 = 0, off = 0, s1 = 0, s2 = 0, sn = 0;
    const int two_pass = SHEET_FUSE_BRIDGE_TWO_PASS;
    int fails = 0;
    memset(&g1, 0, sizeof g1); memset(&g2, 0, sizeof g2);
    if (CloseupGrid_alloc(&g1, 0.0, 158.0, 0.0, 158.0, 2.0) != 0) return 1;
    if (CloseupGrid_alloc(&g2, 0.0, 158.0, 0.0, 158.0, 2.0) != 0) { CloseupGrid_free(&g1); return 1; }
    contested = (uint8_t *)calloc(g1.ni * g1.nj, 1);
    b1 = (uint8_t *)calloc(g1.ni * g1.nj, 1);
    b2 = (uint8_t *)calloc(g1.ni * g1.nj, 1);
    if (contested == NULL || b1 == NULL || b2 == NULL) { fails++; goto out; }
    sf_two_pass_scene(&g1, contested);
    sf_two_pass_scene(&g2, NULL);
    if (sf_bridge_pass(&g1, contested, b1, &bs, NULL, 1, NULL) != 0) { fails++; goto out; }   /* one walled pass (v12) */
    if (sf_bridge_all(&g2, contested, b2, &bs, NULL) != 0) { fails++; goto out; }         /* the record of record */
    for (k = 0; k < g1.ni * g1.nj; k++) {
        const size_t i = k % g1.ni, j = k / g1.ni;
        const int xs = i >= 45 && i < 47 && j >= 61 && j < 69, ds = i >= 38 && i < 41 && j < 30;
        if (xs) {
            xn++; x1 += b1[k] != 0; x2 += b2[k] != 0;
            if (b2[k] && fabs((double)g2.pos[3 * k + 2] - (5.0 + 0.1 * (double)g2.pos[3 * k] + 0.2 * (double)g2.pos[3 * k + 1])) > 1e-3)
                off++;
        }
        if (ds) { d1 += b1[k] != 0; d2 += b2[k] != 0; }
        if (i >= 13 && i < 19 && j >= 59 && j < 61) { sn++; s1 += b1[k] != 0; s2 += b2[k] != 0; }
    }
    fprintf(stderr, "  bridge two passes: X's stretch %zu nodes: one walled pass bridged %zu, the record (%s) %zu (%zu off the "
            "plane); the crack D bridged %zu / %zu; the slot S beside another layer (%zu nodes) %zu / %zu\n", xn, x1,
            two_pass == 2 ? "two passes, all" : two_pass ? "two passes" : "one walled pass", x2, off, d1, d2, sn, s1, s2);
    if (x1 != 0 || d1 != 0 || d2 != 0 || off != 0 || (two_pass ? x2 != xn : x2 != 0) || s1 != 0 ||
        (two_pass == 2 ? s2 != sn : s2 != 0)) {
        fprintf(stderr, "  FAIL: the two passes\n"); fails++;
    }
out:
    free(contested); free(b1); free(b2);
    CloseupGrid_free(&g1); CloseupGrid_free(&g2);
    return fails;
}

static int sf_test_bridge(void)
{
    CloseupGrid g;
    uint8_t *contested = NULL, *bridged = NULL;
    TifXYZBridgeStats bs;
    size_t k = 0, nb = 0, bad_pos = 0, bad_nrm = 0, bad_comp = 0;
    int fails = 0, pass = 0;
    const double nz = 1.0 / sqrt(1.0 + 0.1 * 0.1 + 0.2 * 0.2);
    memset(&g, 0, sizeof g);
    if (CloseupGrid_alloc(&g, 0.0, 78.0, 0.0, 78.0, 2.0) != 0) return 1;
    contested = (uint8_t *)calloc(g.ni * g.nj, 1);
    bridged = (uint8_t *)calloc(g.ni * g.nj, 1);
    if (contested == NULL || bridged == NULL) { fails++; goto out; }
    for (pass = 0; pass < 2; pass++) {
        size_t open = 0;
        for (k = 0; k < g.ni * g.nj; k++) {   /* the plane z = 5 + 0.1 u + 0.2 v, the hole nodes 15..24 x 15..24 */
            const size_t i = k % g.ni, j = k / g.ni;
            const double u = g.u0 + g.h * (double)i, v = g.v0 + g.h * (double)j;
            const int hole = i >= 15 && i < 25 && j >= 15 && j < 25;
            g.state[k] = hole ? CLOSEUP_NODE_NONE : CLOSEUP_NODE_DATA;
            g.pos[3 * k] = hole ? NAN : (float)u; g.pos[3 * k + 1] = hole ? NAN : (float)v;
            g.pos[3 * k + 2] = hole ? NAN : (float)(5.0 + 0.1 * u + 0.2 * v);
            g.nrm[3 * k] = (float)(-0.1 * nz); g.nrm[3 * k + 1] = (float)(-0.2 * nz); g.nrm[3 * k + 2] = (float)nz;
            g.component[k] = hole ? -1 : 0; g.chart[k] = hole ? -1 : 0;
            contested[k] = pass == 1 && i == 20 && j == 20;
        }
        if (sf_bridge_all(&g, contested, bridged, &bs, NULL) != 0) { fails++; goto out; }
        nb = 0; bad_pos = 0; bad_nrm = 0; bad_comp = 0;
        for (k = 0; k < g.ni * g.nj; k++) {
            const size_t i = k % g.ni, j = k / g.ni;
            const double u = g.u0 + g.h * (double)i, v = g.v0 + g.h * (double)j;
            if (!bridged[k]) { open += g.state[k] == CLOSEUP_NODE_NONE; continue; }
            nb++;
            /* on the plane always (each coordinate solves the same Laplace problem, so a linear relation between them
             * holds exactly, no-flux cells included); at its own frame place only without a no-flux (contested) cell */
            if (fabs((double)g.pos[3 * k + 2] - (5.0 + 0.1 * (double)g.pos[3 * k] + 0.2 * (double)g.pos[3 * k + 1])) * nz > 1e-3 ||
                (pass == 0 && (fabs(g.pos[3 * k] - u) > 1e-3 || fabs(g.pos[3 * k + 1] - v) > 1e-3))) bad_pos++;
            if (!(g.nrm[3 * k + 2] > 0.9 * nz)) bad_nrm++;
            if (g.component[k] != 0 || g.state[k] != CLOSEUP_NODE_FILL) bad_comp++;
        }
        fprintf(stderr, "  bridge %s: %zu of 100 hole nodes bridged (%zu components), %zu left open; off the plane %zu, "
                "normals %zu, components %zu\n", pass ? "with a contested node" : "plain", nb, bs.components, open, bad_pos,
                bad_nrm, bad_comp);
        if (nb != (pass ? 99u : 100u) || open != (pass ? 1u : 0u) || bad_pos || bad_nrm || bad_comp) {
            fprintf(stderr, "  FAIL: the bridge over the plane's hole\n"); fails++;
        }
        if (pass == 0) {   /* (v10b) the layout pass: a linear layout around the hole continues exactly */
            double *uvt = (double *)malloc(g.ni * g.nj * 2 * sizeof *uvt);
            long gone = 0;
            size_t bad_uv = 0;
            if (uvt == NULL) { fails++; goto out; }
            for (k = 0; k < g.ni * g.nj; k++) {
                const double u = g.u0 + g.h * (double)(k % g.ni), v = g.v0 + g.h * (double)(k / g.ni);
                uvt[2 * k] = bridged[k] ? NAN : 1.0e6 + 0.9 * u + 0.1 * v;   /* far from 0: the local origin is used */
                uvt[2 * k + 1] = bridged[k] ? NAN : -3.0e5 - 0.1 * u + 1.1 * v;
            }
            gone = sf_bridge_uv(&g, uvt, bridged, NULL);
            for (k = 0; k < g.ni * g.nj; k++) {
                const double u = g.u0 + g.h * (double)(k % g.ni), v = g.v0 + g.h * (double)(k / g.ni);
                if (!bridged[k]) continue;
                if (fabs(uvt[2 * k] - (1.0e6 + 0.9 * u + 0.1 * v)) > 0.05 || fabs(uvt[2 * k + 1] - (-3.0e5 - 0.1 * u + 1.1 * v)) > 0.05)
                    bad_uv++;
            }
            fprintf(stderr, "  bridge layout: %ld removed, %zu off the linear layout\n", gone, bad_uv);
            if (gone != 0 || bad_uv != 0) { fprintf(stderr, "  FAIL: the bridges' layout\n"); fails++; }
            free(uvt);
            {   /* (v10f) input faces over the bridge: one 10 vox off the plane over six bridged nodes reopens them, one
                 * 1 vox off over three leaves them (no node on a triangle edge) */
                const double tri[2][3][2] = { { { 33.5, 33.5 }, { 39.5, 33.5 }, { 33.5, 39.5 } },
                                              { { 41.5, 41.5 }, { 45.5, 41.5 }, { 41.5, 45.5 } } };
                const double off[2] = { 10.0, 1.0 };
                float tv[18];
                double tuv[12];
                const int32_t tf[6] = { 0, 1, 2, 3, 4, 5 }, tc[2] = { 0, 0 };
                const uint8_t tk[2] = { SHEET_FUSE_SOURCE, SHEET_FUSE_SOURCE };
                SheetFuseRegion tr;
                long over = 0;
                size_t before = 0, after = 0, q = 0, c = 0;
                for (q = 0; q < 2; q++) for (c = 0; c < 3; c++) {
                    const double u = tri[q][c][0], v = tri[q][c][1];
                    tuv[2 * (3 * q + c)] = u; tuv[2 * (3 * q + c) + 1] = v;
                    tv[3 * (3 * q + c)] = (float)u; tv[3 * (3 * q + c) + 1] = (float)v;
                    tv[3 * (3 * q + c) + 2] = (float)(5.0 + 0.1 * u + 0.2 * v + off[q]);
                }
                memset(&tr, 0, sizeof tr);
                tr.nv = 6; tr.nf = 2; tr.verts = tv; tr.uv = tuv; tr.faces = tf; tr.face_chart = tc; tr.face_kind = tk;
                for (k = 0; k < g.ni * g.nj; k++) before += bridged[k];
                over = sf_unbridge_over_layers(&tr, tuv, &g, bridged);
                for (k = 0; k < g.ni * g.nj; k++) after += bridged[k];
                fprintf(stderr, "  bridge over another layer: %ld reopened (%zu -> %zu bridged)\n", over, before, after);
                if (over != 6 || before - after != 6u) { fprintf(stderr, "  FAIL: the bridge over another layer\n"); fails++; }
            }
        }
    }
out:
    CloseupGrid_free(&g);
    free(contested); free(bridged);
    return fails;
}

/* (v11) the full-resolution pass: a flat 21 x 21 vertex square (2 vox spacing) laid out with a 30% shear comes back
 * nearly isometric (every edge within 3% of its 3-D length, against up to 26% before) and centred where it was */
static int sf_test_polish_all(void)
{
    const size_t n = 21, nv = n * n, nf = 2 * (n - 1) * (n - 1);
    float *verts = (float *)malloc(nv * 3 * sizeof *verts);
    double *muv = (double *)malloc(nv * 2 * sizeof *muv), *uvn = (double *)malloc(nv * 2 * sizeof *uvn);
    int32_t *faces = (int32_t *)malloc(nf * 3 * sizeof *faces), *node_of = (int32_t *)malloc(nv * sizeof *node_of);
    double cx0 = 0.0, cy0 = 0.0, cx1 = 0.0, cy1 = 0.0, worst0 = 0.0, worst1 = 0.0;
    size_t i = 0, j = 0, f = 0, v = 0;
    long mv = 0;
    int fails = 0;
    if (verts == NULL || muv == NULL || uvn == NULL || faces == NULL || node_of == NULL) { fails++; goto out; }
    for (j = 0; j < n; j++) for (i = 0; i < n; i++) {
        v = j * n + i;
        verts[3 * v] = 7.0f; verts[3 * v + 1] = (float)(2.0 * (double)j); verts[3 * v + 2] = (float)(2.0 * (double)i);
        muv[2 * v] = 1.0e5 + 2.0 * (double)i + 0.6 * (double)j;   /* sheared */
        muv[2 * v + 1] = 2.0 * (double)j;
        uvn[2 * v] = muv[2 * v]; uvn[2 * v + 1] = muv[2 * v + 1];
        node_of[v] = (int32_t)v;
        cx0 += muv[2 * v]; cy0 += muv[2 * v + 1];
    }
    for (j = 0; j + 1 < n; j++) for (i = 0; i + 1 < n; i++) {
        const int32_t a = (int32_t)(j * n + i), b = a + 1, c = a + (int32_t)n, d = c + 1;
        faces[3 * f] = a; faces[3 * f + 1] = b; faces[3 * f + 2] = d; f++;
        faces[3 * f] = a; faces[3 * f + 1] = d; faces[3 * f + 2] = c; f++;
    }
    for (f = 0; f < nf; f++) {   /* the worst edge ratio before */
        int q = 0;
        for (q = 0; q < 3; q++) {
            const size_t a = (size_t)faces[3 * f + (size_t)q], b = (size_t)faces[3 * f + (size_t)((q + 1) % 3)];
            const double d3 = sqrt(pow(verts[3 * a + 1] - verts[3 * b + 1], 2) + pow(verts[3 * a + 2] - verts[3 * b + 2], 2));
            const double d2 = sqrt(pow(muv[2 * a] - muv[2 * b], 2) + pow(muv[2 * a + 1] - muv[2 * b + 1], 2));
            if (fabs(d2 / d3 - 1.0) > worst0) worst0 = fabs(d2 / d3 - 1.0);
        }
    }
    mv = sf_polish_all(verts, nv, faces, nf, muv, uvn, node_of);
    for (v = 0; v < nv; v++) { cx1 += muv[2 * v]; cy1 += muv[2 * v + 1]; }
    for (f = 0; f < nf; f++) {
        int q = 0;
        for (q = 0; q < 3; q++) {
            const size_t a = (size_t)faces[3 * f + (size_t)q], b = (size_t)faces[3 * f + (size_t)((q + 1) % 3)];
            const double d3 = sqrt(pow(verts[3 * a + 1] - verts[3 * b + 1], 2) + pow(verts[3 * a + 2] - verts[3 * b + 2], 2));
            const double d2 = sqrt(pow(muv[2 * a] - muv[2 * b], 2) + pow(muv[2 * a + 1] - muv[2 * b + 1], 2));
            if (fabs(d2 / d3 - 1.0) > worst1) worst1 = fabs(d2 / d3 - 1.0);
        }
    }
    fprintf(stderr, "  full polish: %ld moved; worst edge stretch %.1f%% -> %.2f%%; centre moved %.2e px\n", mv, 100.0 * worst0,
            100.0 * worst1, sqrt(pow((cx1 - cx0) / (double)nv, 2) + pow((cy1 - cy0) / (double)nv, 2)));
    if (mv <= 0 || !(worst1 < 0.03) || !(fabs((cx1 - cx0) / (double)nv) < 1e-3 && fabs((cy1 - cy0) / (double)nv) < 1e-3)) {
        fprintf(stderr, "  FAIL: the full-resolution pass\n"); fails++;
    }
out:
    free(verts); free(muv); free(uvn); free(faces); free(node_of);
    return fails;
}

/* (v13) the untangler on a region's mesh: a 12 x 12 node sheet (the plane z = 0, layout = position, 2 px spacing) whose
 * inner 4 x 4 block is bridged with its layout mirrored about the block's middle row (its faces turned, the v10d case):
 * sf_untangle_bridges leaves no face turned and keeps every bridged node, the rim untouched.  (v13b) the stack guard on
 * two faces laid on the sheet's own layout: one at the sheet's 3-D place continues it (not marked), one 10 vox above
 * lies over it (marked). */
static int sf_test_untangle_guard(void)
{
    enum { N = 12 };
    float verts[N * N * 3];
    double muv[N * N * 2], uvn[N * N * 2];
    int32_t faces[2 * (N - 1) * (N - 1) * 3], node_of[N * N];
    uint8_t bridged[N * N];
    size_t seeds = 0, cl = 0, sol = 0, rng = 0, meas = 0, turned_before = 0, turned_after = 0, f = 0, nf = 0, k = 0;
    int fails = 0, i = 0, j = 0;
    double rim_moved = 0.0;
    for (j = 0; j < N; j++)
        for (i = 0; i < N; i++) {
            const size_t v = (size_t)j * N + (size_t)i;
            const int in = i >= 4 && i <= 7 && j >= 4 && j <= 7;
            verts[3 * v] = 0.0f; verts[3 * v + 1] = (float)(2 * j); verts[3 * v + 2] = (float)(2 * i);
            muv[2 * v] = 2.0 * i;
            muv[2 * v + 1] = in ? 2.0 * (11 - j) : 2.0 * j;   /* rows 4..7 laid as 7..4: turned */
            node_of[v] = (int32_t)v;
            bridged[v] = (uint8_t)in;
        }
    for (j = 0; j + 1 < N; j++)
        for (i = 0; i + 1 < N; i++) {
            const int32_t a = j * N + i, b = a + 1, c = a + N, d = c + 1;
            faces[3 * nf] = a; faces[3 * nf + 1] = b; faces[3 * nf + 2] = d; nf++;
            faces[3 * nf] = a; faces[3 * nf + 1] = d; faces[3 * nf + 2] = c; nf++;
        }
    memcpy(uvn, muv, sizeof uvn);
    for (f = 0; f < nf; f++) {
        const double *a = &muv[2 * (size_t)faces[3 * f]], *b = &muv[2 * (size_t)faces[3 * f + 1]], *c = &muv[2 * (size_t)faces[3 * f + 2]];
        turned_before += !((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) > 0.0);
    }
    if (sf_untangle_bridges(verts, muv, N * N, faces, nf, node_of, bridged, 1.0, uvn, &seeds, &cl, &sol, &rng, &meas) != 0) fails++;
    for (f = 0; f < nf; f++) {
        const double *a = &muv[2 * (size_t)faces[3 * f]], *b = &muv[2 * (size_t)faces[3 * f + 1]], *c = &muv[2 * (size_t)faces[3 * f + 2]];
        turned_after += !((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) > 0.0);
    }
    for (k = 0; k < N * N; k++) {
        if (bridged[k]) continue;
        rim_moved = fmax(rim_moved, fabs(uvn[2 * k] - 2.0 * (double)(k % N)) + fabs(uvn[2 * k + 1] - 2.0 * (double)(k / N)));
    }
    fprintf(stderr, "  untangle a mirrored bridge block: turned %zu -> %zu faces, seeds %zu, clusters %zu (fold-free %zu, "
                    "ringed %zu), measured moved %zu, rim moved %.3g px\n", turned_before, turned_after, seeds, cl, sol, rng,
            meas, rim_moved);
    if (turned_before == 0 || turned_after != 0 || cl != 1 || sol != 1 || meas != 0 || rim_moved > 0.0) {
        fprintf(stderr, "  FAIL: the bridges' untangle\n"); fails++;
    }
    {   /* (v13b) the stack guard: the sheet a 6 x 6 node plane; bridge face 0 continues it past its edge (x 10..12),
         * bridge face 1 is laid over its middle but lies 10 vox above it in 3-D */
        enum { M = 6 };
        float gv[(M * M + 6) * 3];
        double guv[(M * M + 6) * 2];
        int32_t gf[(2 * (M - 1) * (M - 1) + 2) * 3], gnode[M * M + 6];
        uint8_t gbr[M * M + 6], bad[2 * (M - 1) * (M - 1) + 2];
        size_t gn = 0, v = 0;
        long marked = 0;
        for (j = 0; j < M; j++)
            for (i = 0; i < M; i++) {
                v = (size_t)j * M + (size_t)i;
                gv[3 * v] = 0.0f; gv[3 * v + 1] = (float)(2 * j); gv[3 * v + 2] = (float)(2 * i);
                guv[2 * v] = 2.0 * i; guv[2 * v + 1] = 2.0 * j; gnode[v] = (int32_t)v; gbr[v] = 0;
            }
        for (j = 0; j + 1 < M; j++)
            for (i = 0; i + 1 < M; i++) {
                const int32_t a = j * M + i, b = a + 1, c = a + M, d = c + 1;
                gf[3 * gn] = a; gf[3 * gn + 1] = b; gf[3 * gn + 2] = d; gn++;
                gf[3 * gn] = a; gf[3 * gn + 1] = d; gf[3 * gn + 2] = c; gn++;
            }
        {   /* six bridge vertices: face A beside the sheet at its 3-D place, face B over its middle, 10 vox up */
            const double bu[6][2] = { { 11.0, 2.0 }, { 14.0, 2.0 }, { 11.0, 6.0 }, { 3.0, 3.0 }, { 7.0, 3.0 }, { 3.0, 7.0 } };
            for (k = 0; k < 6; k++) {
                v = M * M + k;
                guv[2 * v] = bu[k][0]; guv[2 * v + 1] = bu[k][1];
                gv[3 * v] = k < 3 ? 0.0f : 10.0f; gv[3 * v + 1] = (float)bu[k][1]; gv[3 * v + 2] = (float)bu[k][0];
                gnode[v] = (int32_t)v; gbr[v] = 1;
            }
            gf[3 * gn] = M * M; gf[3 * gn + 1] = M * M + 1; gf[3 * gn + 2] = M * M + 2; gn++;
            gf[3 * gn] = M * M + 3; gf[3 * gn + 1] = M * M + 4; gf[3 * gn + 2] = M * M + 5; gn++;
        }
        memset(bad, 0, sizeof bad);
        marked = sf_bridges_stacked(gv, guv, M * M + 6, gf, gn, gnode, gbr, bad);
        fprintf(stderr, "  stack guard: %ld bridge face(s) marked (beside the sheet %d, over it 10 vox up %d)\n", marked,
                (int)bad[gn - 2], (int)bad[gn - 1]);
        if (marked != 1 || bad[gn - 2] != 0 || bad[gn - 1] != 1) { fprintf(stderr, "  FAIL: the bridges' stack guard\n"); fails++; }
    }
    return fails;
}

/* The take-in's chart labels: a strip of four triangles (vertices 0..5, charts 5 -1 -1 -1 -1 7) and a lone triangle of
 * FILL only (6..8): the strip ends up 5 5 5 7 7 7 by the nearest labelled vertex (breadth-first, lower vertex first),
 * the lone triangle takes the region's first source chart (5): none left.  A region with no label at all stays -1. */
static int sf_test_label_charts(void)
{
    SheetFuseOut o;
    int32_t faces[15] = {0, 1, 2, 1, 3, 2, 2, 3, 4, 3, 5, 4, 6, 7, 8};
    int32_t chart[9] = {5, -1, -1, -1, -1, 7, -1, -1, -1};
    int32_t none[3] = {-1, -1, -1};
    const int32_t want[9] = {5, 5, 5, 7, 7, 7, 5, 5, 5};
    long left = 0, left_none = 0;
    int k = 0, bad = 0;
    memset(&o, 0, sizeof o);
    o.nv = 9; o.nf = 5; o.faces = faces; o.chart = chart;
    left = SheetFuseOut_label_charts(&o);
    for (k = 0; k < 9; k++) bad += chart[k] != want[k];
    o.nv = 3; o.nf = 1; o.chart = none;
    {
        int32_t lone[3] = {0, 1, 2};
        o.faces = lone;
        left_none = SheetFuseOut_label_charts(&o);
    }
    fprintf(stderr, "  label charts: %ld left (0 expected), labels %d %d %d %d %d %d | %d %d %d; a region with no label: "
                    "%ld left (3 expected)\n", left, chart[0], chart[1], chart[2], chart[3], chart[4], chart[5], chart[6],
            chart[7], chart[8], left_none);
    if (left != 0 || bad != 0 || left_none != 3) { fprintf(stderr, "  FAIL: the take-in's chart labels\n"); return 1; }
    return 0;
}

int SheetFuse_selftest(void)
{
    const double R = 300.0;
    const long hole[4] = { 70, 100, 50, 80 };          /* 30 x 30 px missing in the middle */
    SfTestMesh A, C, D;
    SheetFuseRegion ra, rc_, rd;
    SheetFuseOut oa, oa2, od, of;
    SheetFuseStats sa, sa2, sd, sf;
    SheetFuseGuard *guard = NULL;
    int fails = 0;
    memset(&A, 0, sizeof A); memset(&C, 0, sizeof C); memset(&D, 0, sizeof D);
    memset(&oa, 0, sizeof oa); memset(&oa2, 0, sizeof oa2); memset(&od, 0, sizeof od); memset(&of, 0, sizeof of);
    fails += sf_test_bridge();
    fails += sf_test_bridge_bay();
    fails += sf_test_bridge_two_pass();
    fails += sf_test_polish_all();
    fails += sf_test_untangle_guard();
    fails += sf_test_label_charts();
    /* region A: four charts of one sheet in the quadrants of [0, 160] x [0, 120], 3 px trim gaps between them, one a
     * 1.2 vox step off the others, the middle 30 x 30 px missing (a hole) -- and a growth chart along its top */
    if (sf_test_chart(&A, R, 0.0, 0, 78, 0, 58, 0, 0, hole, 0, SHEET_FUSE_SOURCE) ||
        sf_test_chart(&A, R, 0.0, 82, 160, 0, 58, 0, 0, hole, 1, SHEET_FUSE_SOURCE) ||
        sf_test_chart(&A, R, 1.2, 0, 78, 62, 120, 0, 0, hole, 2, SHEET_FUSE_SOURCE) ||
        sf_test_chart(&A, R, 0.0, 82, 160, 62, 120, 0, 0, hole, 3, SHEET_FUSE_SOURCE) ||
        sf_test_chart(&A, R, 0.0, 0, 160, 123, 140, 0, 0, NULL, 0, SHEET_FUSE_GROWTH)) {
        fprintf(stderr, "sheet_fuse selftest: no memory\n"); fails++; goto out;
    }
    sf_test_region(&A, 0, &ra);
    if (SheetFuse_region(&ra, NULL, 1, &oa, &sa, NULL) != 0) { fprintf(stderr, "sheet_fuse selftest: region A failed\n"); fails++; goto out; }
    fprintf(stderr, "  A: in %zu faces (holes %zu / %zu px, moths %zu, crack px %zu); out %zu v %zu f, holes %zu / %zu px, "
            "kept %zu faces, flattened %d, blobs %zu bridges %zu, hole fills %zu/%zu, data cells distorted %zu/%zu, "
            "components %zu\n",
            sa.faces_in, sa.before.holes, sa.before.hole_px, sa.before.moths, sa.before.crack_px, sa.out_nv, sa.out_nf,
            sa.after.holes,
            sa.after.hole_px, sa.kept_faces, sa.flattened, sa.blobs, sa.bridges, sa.holes_filled, sa.holes_found,
            sa.after.data_distorted, sa.after.data_cells, sf_test_components(&oa, 1));
    if (sa.before.holes < 1) { fprintf(stderr, "  FAIL: the input should enclose the hole\n"); fails++; }
    if (sa.after.holes != 0) { fprintf(stderr, "  FAIL: the fused region still encloses %zu holes\n", sa.after.holes); fails++; }
    if (sa.kept_faces != 0) { fprintf(stderr, "  FAIL: %zu faces kept on one sheet\n", sa.kept_faces); fails++; }
    if (sa.flattened != 1) { fprintf(stderr, "  FAIL: SLIM refused\n"); fails++; }
    if (sf_test_components(&oa, 1) != 1) { fprintf(stderr, "  FAIL: the fused region is not ONE piece\n"); fails++; }
    if (sa.after.data_cells == 0 || (double)sa.after.data_distorted > 0.01 * (double)sa.after.data_cells) {
        fprintf(stderr, "  FAIL: distortion %zu of %zu data cells\n", sa.after.data_distorted, sa.after.data_cells); fails++;
    }
    fails += sf_test_skin_layout(&A);
    {   /* (v7) far from the origin: a real sheet's layout runs to u ~ 9.2 million px (PHerc0358 col27), where float32 holds
         * whole pixels only -- the same region there must fuse exactly as near the origin, its uv moved by the offset */
        const double du = 9204517.0, dv = 300000.0;
        double *farv = (double *)malloc(A.nv * 2 * sizeof *farv), worst = 0.0;
        SheetFuseRegion rf;
        size_t k = 0;
        if (farv == NULL) { fails++; goto out; }
        for (k = 0; k < A.nv; k++) { farv[2 * k] = A.uv[2 * k] + du; farv[2 * k + 1] = A.uv[2 * k + 1] + dv; }
        rf = ra; rf.uv = farv;
        if (SheetFuse_region(&rf, NULL, 1, &of, &sf, NULL) != 0) { free(farv); fprintf(stderr, "sheet_fuse selftest: far A failed\n"); fails++; goto out; }
        free(farv);
        if (of.nv == oa.nv && of.nf == oa.nf)
            for (k = 0; k < of.nv; k++) {
                const double e = fabs(of.uv[2 * k] - du - oa.uv[2 * k]) + fabs(of.uv[2 * k + 1] - dv - oa.uv[2 * k + 1]);
                if (e > worst) worst = e;
            }
        fprintf(stderr, "  A at u + %.0f: %zu v %zu f (near the origin %zu v %zu f), holes %zu, covered %zu (%zu), uv off by %.2e\n",
                du, of.nv, of.nf, oa.nv, oa.nf, sf.after.holes, sf.after.covered, sa.after.covered, worst);
        if (of.nv != oa.nv || of.nf != oa.nf || sf.after.holes != sa.after.holes || sf.after.covered != sa.after.covered ||
            sf.before.covered != sa.before.covered || worst > 1e-6) {
            fprintf(stderr, "  FAIL: the region fused differently far from the origin\n"); fails++;
        }
    }
    /* the guard: region C shows the papyrus of A's hole (the same 3-D place), laid out elsewhere -> A's fill stays out */
    if (sf_test_chart(&C, R, 0.0, 66, 104, 46, 84, 2000.0, 0.0, NULL, 10, SHEET_FUSE_SOURCE)) { fails++; goto out; }
    {
        size_t n = A.nv + C.nv, k = 0;
        float *pts = (float *)malloc(n * 3 * sizeof *pts);
        int32_t *reg = (int32_t *)malloc(n * sizeof *reg);
        if (pts == NULL || reg == NULL) { free(pts); free(reg); fails++; goto out; }
        memcpy(pts, A.verts, A.nv * 3 * sizeof *pts); memcpy(pts + 3 * A.nv, C.verts, C.nv * 3 * sizeof *pts);
        for (k = 0; k < n; k++) reg[k] = k < A.nv ? 0 : 1;
        if (SheetFuseGuard_build(pts, reg, n, SHEET_FUSE_GUARD_CELL_VOX, &guard) != 0) { free(pts); free(reg); fails++; goto out; }
        free(pts); free(reg);
    }
    sf_test_region(&C, 1, &rc_);
    (void)rc_;
    if (SheetFuse_region(&ra, guard, 1, &oa2, &sa2, NULL) != 0) { fprintf(stderr, "sheet_fuse selftest: guarded A failed\n"); fails++; goto out; }
    fprintf(stderr, "  A guarded by C: guard dropped %zu FILL nodes (%zu on the plane); holes %zu / %zu px\n",
            sa2.guard_dropped, sa2.guard_on_plane, sa2.after.holes, sa2.after.hole_px);
    if (sa2.guard_dropped == 0 || sa2.guard_on_plane == 0 || sa2.after.holes < 1) {
        fprintf(stderr, "  FAIL: the hole another region shows must stay open\n"); fails++;
    }
    /* a fold: region D = one sheet plus another layer 14 vox out laid over the same frame place -> the layer is kept */
    if (sf_test_chart(&D, R, 0.0, 0, 120, 0, 100, 0, 0, NULL, 0, SHEET_FUSE_SOURCE) ||
        sf_test_chart(&D, R, 14.0, 40, 80, 30, 60, 0, 0, NULL, 1, SHEET_FUSE_SOURCE)) { fails++; goto out; }
    sf_test_region(&D, 2, &rd);
    if (SheetFuse_region(&rd, NULL, 1, &od, &sd, NULL) != 0) { fprintf(stderr, "sheet_fuse selftest: region D failed\n"); fails++; goto out; }
    fprintf(stderr, "  D (a second layer under one frame place): kept %zu faces (%.0f vox^2 of %.0f), stacked px before %zu\n",
            sd.kept_faces, sd.kept_area, sd.area_in, sd.before.stacked);
    if (sd.kept_faces == 0 || sd.kept_area < 0.5 * 40.0 * 30.0) { fprintf(stderr, "  FAIL: the second layer was not kept\n"); fails++; }
out:
    SheetFuseGuard_free(&guard);
    SheetFuseOut_free(&oa); SheetFuseOut_free(&oa2); SheetFuseOut_free(&od); SheetFuseOut_free(&of);
    sf_test_free(&A); sf_test_free(&C); sf_test_free(&D);
    fprintf(stderr, "sheet_fuse selftest: %s (%d failures)\n", fails ? "FAIL" : "ok", fails);
    return fails;
}
