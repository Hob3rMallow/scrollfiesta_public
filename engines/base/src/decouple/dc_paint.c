/* dc_paint.c -- see dc_paint.h. */
#include "dc_paint.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "dc_clock.h"
#include "dc_hash.h"
#include "../common/pipeline_constants.h"
#include "../common/union_find.h"

#define IDX(z, y, x, H, W) ((size_t)(z) * (size_t)(H) * (size_t)(W) + (size_t)(y) * (size_t)(W) + (size_t)(x))

/* steps along +dir through the foreground from voxel (z,y,x) until background or the border */
static int march(const uint8_t *fg, int D, int H, int W, float z, float y, float x, const float dir[3], int cap)
{
    int n = 0;
    for (int s = 1; s <= cap; s++) {
        int zz = (int)lrintf(z + s * dir[0]), yy = (int)lrintf(y + s * dir[1]), xx = (int)lrintf(x + s * dir[2]);
        if (zz < 0 || zz >= D || yy < 0 || yy >= H || xx < 0 || xx >= W) break;
        if (!fg[IDX(zz, yy, xx, H, W)]) break;
        n = s;
    }
    return n;
}

typedef struct { float s; int32_t sheet; } Lane;
static int lane_cmp(const void *a, const void *b) { float x = ((const Lane *)a)->s, y = ((const Lane *)b)->s; return x < y ? -1 : (x > y); }

typedef struct { int32_t size, id; } SI;
static int si_cmp(const void *a, const void *b)
{
    const SI *x = (const SI *)a, *y = (const SI *)b;
    if (x->size != y->size) return x->size > y->size ? -1 : 1;
    return x->id < y->id ? -1 : (x->id > y->id);
}

/* a growable set of 64-bit keys (open addressing; UINT64_MAX is empty) -- a thread's own edges of the contact graph */
typedef struct { uint64_t *k; size_t cap, n; } KSet;

static uint64_t edge_key(int32_t a, int32_t b)
{
    uint32_t lo = (uint32_t)(a < b ? a : b), hi = (uint32_t)(a < b ? b : a);
    return ((uint64_t)lo << 32) | hi;
}

static size_t ks_mix(uint64_t k) { k ^= k >> 33; k *= 0xff51afd7ed558ccdULL; k ^= k >> 33; return (size_t)k; }

static int ks_add(KSet *s, uint64_t key)
{
    if (2 * (s->n + 1) > s->cap) {
        size_t nc = s->cap ? 2 * s->cap : 1024;
        uint64_t *g = (uint64_t *)malloc(nc * sizeof *g);
        if (!g) return -1;
        memset(g, 0xff, nc * sizeof *g);
        for (size_t i = 0; i < s->cap; i++) if (s->k[i] != UINT64_MAX) {
            size_t j = ks_mix(s->k[i]) & (nc - 1);
            while (g[j] != UINT64_MAX) j = (j + 1) & (nc - 1);
            g[j] = s->k[i];
        }
        free(s->k); s->k = g; s->cap = nc;
    }
    size_t j = ks_mix(key) & (s->cap - 1);
    while (s->k[j] != UINT64_MAX) { if (s->k[j] == key) return 0; j = (j + 1) & (s->cap - 1); }
    s->k[j] = key; s->n++;
    return 0;
}

static int key_cmp(const void *a, const void *b)
{
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return x < y ? -1 : (x > y);
}

/* the region voxels (lab < 0) bucketed by region, each region's in raster order: rv_off[r - 1] .. rv_off[r] is region r.
 * In parallel: each thread counts its own contiguous range, the ranges are laid out in order inside every region, then
 * each thread fills its places -- the serial lists. */
static int bucket_regions(Arena_T arena, const int32_t *lab, size_t N, int32_t n_regions, size_t *rv_off, DcVox **out)
{
    int nt = 1;
#ifdef _OPENMP
    nt = omp_get_max_threads();
#endif
    size_t stride = (size_t)n_regions + 2;
    size_t *cnt = (size_t *)calloc((size_t)nt * stride, sizeof *cnt);
    if (!cnt) return -1;
    int t = 0;                                    /* nt fixed chunks of the window, whatever the team size */
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (t = 0; t < nt; t++) {
        size_t i0 = N / (size_t)nt * (size_t)t, i1 = t == nt - 1 ? N : N / (size_t)nt * (size_t)(t + 1);
        size_t *c = cnt + (size_t)t * stride;
        for (size_t i = i0; i < i1; i++) if (lab[i] < 0) c[-lab[i]]++;
    }
    rv_off[0] = 0;
    for (int32_t r = 1; r <= n_regions; r++) {
        size_t run = rv_off[r - 1];
        for (t = 0; t < nt; t++) { size_t c = cnt[(size_t)t * stride + (size_t)r]; cnt[(size_t)t * stride + (size_t)r] = run; run += c; }
        rv_off[r] = run;
    }
    DcVox *rv = (DcVox *)ARENA_ALLOC(arena, (rv_off[n_regions] + 1) * sizeof *rv);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (t = 0; t < nt; t++) {
        size_t i0 = N / (size_t)nt * (size_t)t, i1 = t == nt - 1 ? N : N / (size_t)nt * (size_t)(t + 1);
        size_t *pos = cnt + (size_t)t * stride;
        for (size_t i = i0; i < i1; i++) if (lab[i] < 0) rv[pos[-lab[i]]++] = (DcVox)i;
    }
    free(cnt);
    *out = rv;
    return 0;
}

int DcPaint_run(Arena_T arena, const DcWin *win, const DcFields *f, DcTangle *tg, const DcStack *st, const DcMatch *mt,
                const DcSolve *sv, const DcLayers *ly, DcPaint *out, uint8_t **out_colours)
{
    assert(arena && win && f && tg && st && mt && sv && out && out_colours);
    (void)sv;                                   /* the decisions are read from the regions */
    const int D = win->D, H = win->H, W = win->W;
    size_t N = (size_t)D * (size_t)H * (size_t)W, HW = (size_t)H * (size_t)W;
    memset(out, 0, sizeof *out);
    int32_t n_segs = tg->n_segs, n_regions = tg->n_regions;
    const int use_layers = ly != NULL && ly->cluster_of_patch != NULL && st->patch_of != NULL;
    const int32_t n_units = use_layers ? ly->n_clusters : n_segs;
    size_t n_ids = (size_t)n_units + (size_t)n_regions + 1;
    out->n_units = n_units;
    double pw[5] = {0, 0, 0, 0, 0}, pc[5] = {0, 0, 0, 0, 0};       /* sheets, regions, segments, graph, colours */
    DcClock pclk; DcClock_start(&pclk);

    /* 1. sheets: union-find over the UNITS (1-based: the layers when given, else the segments), joined by the chosen
     *    matchings; a port's unit is its branch's patch cluster (layers) or its segment */
    int32_t *unit_of_port = (int32_t *)ARENA_CALLOC(arena, (size_t)(tg->n_ports ? tg->n_ports : 1), sizeof(int32_t));
    for (int32_t k = 0; k < tg->n_ports; k++) {
        if (use_layers) { int32_t pp = st->port_patch[k]; unit_of_port[k] = pp >= 0 ? ly->cluster_of_patch[pp] + 1 : 0; }
        else unit_of_port[k] = tg->segs[tg->ports[k].seg - 1].skin ? 0 : tg->ports[k].seg;
    }
    UnionFind uf = UF_new(arena, n_units + 1);
    for (int32_t r = 0; r < n_regions; r++) {
        const DcRegion *R = &tg->regions[r];
        if (R->n_cand == 0) continue;
        const DcMatching *m = &mt->cand[R->cand0 + R->chosen];
        for (int k = 0; k < m->n_pairs; k++) {
            int32_t ua = unit_of_port[R->port0 + m->pair[k][0]], ub = unit_of_port[R->port0 + m->pair[k][1]];
            if (ua && ub) uf_union(&uf, ua, ub);
            out->n_matched_pairs++;
        }
    }
    int32_t *sheet_of_unit = (int32_t *)ARENA_CALLOC(arena, (size_t)n_units + 1, sizeof(int32_t));
    for (int32_t u = 1; u <= n_units; u++) sheet_of_unit[u] = (!use_layers && tg->segs[u - 1].skin) ? 0 : uf_find(&uf, u);
    out->sheet_of_port = (int32_t *)ARENA_CALLOC(arena, (size_t)(tg->n_ports ? tg->n_ports : 1), sizeof(int32_t));
    for (int32_t k = 0; k < tg->n_ports; k++) out->sheet_of_port[k] = unit_of_port[k] ? sheet_of_unit[unit_of_port[k]] : 0;
    out->sheet_of_seg = (int32_t *)ARENA_CALLOC(arena, (size_t)n_segs + 1, sizeof(int32_t));
    if (use_layers) {
        int32_t *best = (int32_t *)ARENA_CALLOC(arena, (size_t)n_segs + 1, sizeof(int32_t));
        for (int32_t p = 0; p < st->n_patches; p++) {
            int32_t s = st->patches[p].seg;
            if (s < 1 || s > n_segs || st->patches[p].n_vox <= best[s]) continue;
            best[s] = st->patches[p].n_vox; out->sheet_of_seg[s] = sheet_of_unit[ly->cluster_of_patch[p] + 1];
        }
    } else {
        for (int32_t s = 1; s <= n_segs; s++) out->sheet_of_seg[s] = sheet_of_unit[s];
    }
    for (int32_t s = 1; s <= n_segs; s++) tg->segs[s - 1].sheet = out->sheet_of_seg[s];
    out->sheet_of_patch = (int32_t *)ARENA_CALLOC(arena, (size_t)(st->n_patches ? st->n_patches : 1), sizeof(int32_t));
    for (int32_t p = 0; p < st->n_patches; p++)
        out->sheet_of_patch[p] = use_layers ? sheet_of_unit[ly->cluster_of_patch[p] + 1] : out->sheet_of_seg[st->patches[p].seg];
    /* 1b. with layers, the segment voxels take their patch's sheet now: the patch map lives in the shared scratch,
     *     which the region walks below take over */
    long ii = 0, NN = (long)N;
    if (use_layers) {
        int32_t *lab0 = tg->lab;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (ii = 0; ii < NN; ii++) {
            if (lab0[ii] <= 0) continue;
            int32_t p = st->patch_of[ii];
            lab0[ii] = p >= 0 ? sheet_of_unit[ly->cluster_of_patch[p] + 1] : 0;
        }
    }

    DcClock_lap(&pclk, &pw[0], &pc[0]);
    /* 2. region voxels: lanes, stubs, nearest-port fallback -- written into lab as sheet ids */
    int32_t *lab = tg->lab;
    uint16_t *stamp = (uint16_t *)f->d2;        /* the EDT is no longer read: scratch */
    memset(stamp, 0, N * sizeof *stamp);
    DcVox *queue = f->scratch;          /* the shared N-voxel scratch (dc_fields): the stub and lane queues */
    size_t *rv_off = (size_t *)ARENA_CALLOC(arena, (size_t)n_regions + 2, sizeof(size_t));
    DcVox *region_voxels = NULL;
    if (bucket_regions(arena, lab, N, n_regions, rv_off, &region_voxels)) { fprintf(stderr, "dc_paint: out of memory bucketing the regions\n"); return -1; }
    out->n_region_vox = (size_t)rv_off[n_regions];
    int cap_march = (int)(2.0f * (tg->t_med > 2.0f ? tg->t_med : 2.0f)) + 2;
    uint16_t sv_stamp = 0;
    for (int32_t r = 0; r < n_regions; r++) {
        DcRegion *R = &tg->regions[r];
        size_t v0 = rv_off[r], v1 = rv_off[r + 1];
        const DcMatching *m = R->n_cand ? &mt->cand[R->cand0 + R->chosen] : NULL;
        int K = m ? m->n_pairs : 0;
        int32_t own_sheet = n_units + R->id;
        /* without pairs: how many PORTS end here (ports, not sheets: the arms of a fork are mostly one segment) */
        int n_end_sheets = 0;
        if (K == 0) {
            for (int k = 0; k < R->n_ports; k++) {
                const DcPort *p = &tg->ports[R->port0 + k];
                if (!p->valid || !out->sheet_of_port[R->port0 + k]) continue;
                n_end_sheets++;
            }
        }
        /* lanes: the chosen pairs', or (DC_ENDED_MERGED_LANES) in a thick region where two or more sheets end, the ending
         * ports' own by stacking coordinate when they lie a layer apart: each sheet keeps its layer of the band to the
         * region's end (stacked ends, never edge to edge) */
        Lane lanes[DC_MATCH_MAX_PAIRS]; int KL = 0, port_lanes = 0;
        const int ended_lanes = DC_ENDED_MERGED_LANES;      /* a variable, so the constant 0 is not a constant condition (C4127) */
        if (K > 0) {
            for (int k = 0; k < K; k++) {
                const DcPort *p = &tg->ports[R->port0 + m->pair[k][0]], *q = &tg->ports[R->port0 + m->pair[k][1]];
                lanes[KL].s = 0.5f * (p->s + q->s); lanes[KL].sheet = out->sheet_of_port[R->port0 + m->pair[k][0]]; KL++;
            }
        } else if (ended_lanes && n_end_sheets >= 2 && R->kind == DC_REGION_MERGED) {
            for (int k = 0; k < R->n_ports && KL < DC_MATCH_MAX_PAIRS; k++) {
                const DcPort *p = &tg->ports[R->port0 + k];
                int32_t sheet = p->valid ? out->sheet_of_port[R->port0 + k] : 0;
                if (!sheet) continue;
                lanes[KL].s = p->s; lanes[KL].sheet = sheet; KL++;
            }
            qsort(lanes, (size_t)KL, sizeof *lanes, lane_cmp);
            port_lanes = 1;
            for (int k = 1; k < KL; k++)     /* two sheets at the same layer: a lane split would put their ends face to face */
                if (lanes[k].sheet != lanes[k - 1].sheet && lanes[k].s - lanes[k - 1].s < (float)DC_ENDED_LANE_MIN_SEP * tg->t_med) port_lanes = 0;
            if (!port_lanes) KL = 0;
        }
        if (KL > 0) {
            if (port_lanes) out->n_port_lane_regions++; else out->n_lane_regions++;
            qsort(lanes, (size_t)KL, sizeof *lanes, lane_cmp);
            const float thick_single = 1.3f * tg->t_med;
            for (size_t v = v0; v < v1; v++) {
                size_t i = (size_t)region_voxels[v];
                int lane = 0;
                if (KL > 1) {
                    float z = (float)(i / HW), y = (float)((i % HW) / (size_t)W), x = (float)(i % (size_t)W);
                    if (f->thick[i] / 8.0f <= thick_single) {
                        /* a single band here (a tapered end, the collar on a lone sheet): the lane whose stacking
                         * coordinate is nearest */
                        float s = (z - R->c[0]) * R->n[0] + (y - R->c[1]) * R->n[1] + (x - R->c[2]) * R->n[2];
                        float best = 1e30f;
                        for (int k = 0; k < KL; k++) { float d = fabsf(s - lanes[k].s); if (d < best) { best = d; lane = k; } }
                    } else {
                        const int8_t *n8 = f->nrm + 3 * i;
                        float n[3] = { n8[0] / 127.0f, n8[1] / 127.0f, n8[2] / 127.0f };
                        if (!n8[0] && !n8[1] && !n8[2]) { n[0] = R->n[0]; n[1] = R->n[1]; n[2] = R->n[2]; }
                        if (n[0] * R->n[0] + n[1] * R->n[1] + n[2] * R->n[2] < 0.0f) { n[0] = -n[0]; n[1] = -n[1]; n[2] = -n[2]; }
                        float neg[3] = { -n[0], -n[1], -n[2] };
                        int dp = march(f->fg, D, H, W, z, y, x, n, cap_march), dm = march(f->fg, D, H, W, z, y, x, neg, cap_march);
                        float tau = (dp + dm) > 0 ? (float)(dp - dm) / (float)(dp + dm) : 0.0f;
                        lane = (int)floorf((tau + 1.0f) * 0.5f * (float)KL);
                        if (lane < 0) lane = 0;
                        if (lane >= KL) lane = KL - 1;
                    }
                }
                lab[i] = lanes[lane].sheet;
            }
        } else {
            out->n_nearest_regions++;
            for (size_t v = v0; v < v1; v++) lab[region_voxels[v]] = own_sheet;
        }
        /* the ending valid ports: a multi-source BFS from their contacts through this region's voxels -- a stub of
         * DC_END_STUB_VOX when the region has lanes, the whole region (nearest port wins) when it has none */
        /* stamps: this region's voxels carry sv_stamp (visited) or sv_stamp ^ 0x8000 (mine, unvisited), both odd and below
         * / above 0x8000; its ports' contact voxels carry sv_stamp + 1 (even): no value of another region can collide */
        sv_stamp = (uint16_t)(sv_stamp + 2);
        if (sv_stamp >= 0x7FFEu || sv_stamp == 0) { memset(stamp, 0, N * sizeof *stamp); sv_stamp = 1; }
        size_t head = 0, tail = 0;
        DcVox *mine = region_voxels + v0;      /* this region's voxels: marked with the stamp so the walk stays inside */
        for (size_t v = 0; v < v1 - v0; v++) stamp[mine[v]] = (uint16_t)(sv_stamp ^ 0x8000u);     /* "mine, unvisited" */
        /* without lanes, two or more ending sheets must not meet edge to edge (DC_ENDED_REGION_GAP) */
        const int gap = DC_ENDED_REGION_GAP && K == 0 && n_end_sheets >= 2 && !port_lanes;
        for (int k = 0; k < R->n_ports; k++) {
            const DcPort *p = &tg->ports[R->port0 + k];
            if (!p->valid) continue;
            int matched = port_lanes;           /* a port lane is the port's own continuation */
            if (m) for (int j = 0; j < m->n_pairs; j++) if (m->pair[j][0] == k || m->pair[j][1] == k) matched = 1;
            if (matched) continue;
            if (K > 0 || gap) out->n_ended_ports++;
            int32_t sheet = out->sheet_of_port[R->port0 + k];
            if (!sheet) continue;
            /* seeds: every region voxel 6-adjacent to the port's OWN contact voxels (its branch, dc_tangle shell_ports), so
             * the stub and the moat seal this arm and never another branch of the same segment */
            const uint16_t mine_unv = (uint16_t)(sv_stamp ^ 0x8000u);
            const size_t pk = (size_t)(R->port0 + k);
            for (size_t c = tg->port_contact0[pk]; c < tg->port_contact0[pk + 1]; c++) {
                size_t v = (size_t)tg->port_contact[c], vz = v / HW, vr = v % HW, vy = vr / (size_t)W, vx = vr % (size_t)W;
                size_t nb6[6]; int n6 = 0;
                if (vx > 0) nb6[n6++] = v - 1;
                if (vx + 1 < (size_t)W) nb6[n6++] = v + 1;
                if (vy > 0) nb6[n6++] = v - (size_t)W;
                if (vy + 1 < (size_t)H) nb6[n6++] = v + (size_t)W;
                if (vz > 0) nb6[n6++] = v - HW;
                if (vz + 1 < (size_t)D) nb6[n6++] = v + HW;
                for (int q = 0; q < n6; q++) {
                    size_t w = nb6[q];
                    if (stamp[w] == mine_unv) { stamp[w] = sv_stamp; lab[w] = sheet; queue[tail++] = (DcVox)w; }
                }
            }
        }
        /* the stub walk; in a region with lanes it goes on for DC_END_MOAT_VOX more levels that are ERASED: the moat between
         * the ended arm and the lanes (one sheet or not, the mesher must not join through) */
        const int bounded = K > 0 || gap;
        const int moat_from = bounded && !gap ? DC_END_STUB_VOX : -1;              /* levels >= moat_from are erased */
        const int stop_at = bounded ? (gap ? DC_END_STUB_VOX : DC_END_STUB_VOX + DC_END_MOAT_VOX - 1) : 0;   /* no level beyond stop_at is pushed */
        int depth = 0;
        size_t level_end = tail;
        while (head < tail) {
            if (head == level_end) { depth++; level_end = tail; if (bounded && depth >= stop_at) break; }
            size_t i = (size_t)queue[head++];
            int32_t sheet = lab[i];
            size_t z = i / HW, rr = i % HW, y = rr / (size_t)W, x = rr % (size_t)W;
            size_t nb[6]; int nn = 0;
            if (x > 0) nb[nn++] = i - 1;
            if (x + 1 < (size_t)W) nb[nn++] = i + 1;
            if (y > 0) nb[nn++] = i - (size_t)W;
            if (y + 1 < (size_t)H) nb[nn++] = i + (size_t)W;
            if (z > 0) nb[nn++] = i - HW;
            if (z + 1 < (size_t)D) nb[nn++] = i + HW;
            for (int q = 0; q < nn; q++) {
                size_t j = nb[q];
                if (stamp[j] != (uint16_t)(sv_stamp ^ 0x8000u)) continue;       /* only this region's unvisited voxels */
                stamp[j] = sv_stamp; lab[j] = depth + 1 >= moat_from && moat_from >= 0 ? 0 : sheet; queue[tail++] = (DcVox)j;
                if (!lab[j]) out->n_erased++;
            }
        }
        if (gap) {      /* beyond the stubs nothing continues: erased, so the ended sheets keep a gap between them */
            out->n_gap_regions++;
            for (size_t v = 0; v < v1 - v0; v++) if (stamp[mine[v]] == (uint16_t)(sv_stamp ^ 0x8000u)) { lab[mine[v]] = 0; out->n_erased++; }
        }
        for (size_t v = 0; v < v1 - v0; v++) if (stamp[mine[v]] == (uint16_t)(sv_stamp ^ 0x8000u)) stamp[mine[v]] = sv_stamp;
    }
    DcClock_lap(&pclk, &pw[1], &pc[1]);
    /* 3. segment voxels -> sheet ids */
    if (!use_layers) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (ii = 0; ii < NN; ii++) if (lab[ii] > 0 && lab[ii] <= n_segs) lab[ii] = out->sheet_of_seg[lab[ii]];
    }
    out->sheet_size = (int32_t *)ARENA_CALLOC(arena, n_ids, sizeof(int32_t));
    {
        /* the sizes: each of nt fixed chunks counts into its own row, the rows summed */
        int nt = 1, t = 0;
#ifdef _OPENMP
        nt = omp_get_max_threads();
#endif
        int32_t *part = (int32_t *)calloc((size_t)nt * n_ids, sizeof *part);
        if (!part) { for (size_t i = 0; i < N; i++) if (lab[i] > 0) out->sheet_size[lab[i]]++; }
        else {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
            for (t = 0; t < nt; t++) {
                size_t i0 = N / (size_t)nt * (size_t)t, i1 = t == nt - 1 ? N : N / (size_t)nt * (size_t)(t + 1);
                int32_t *c = part + (size_t)t * n_ids;
                for (size_t i = i0; i < i1; i++) if (lab[i] > 0) c[lab[i]]++;
            }
            for (t = 0; t < nt; t++) for (size_t s = 0; s < n_ids; s++) out->sheet_size[s] += part[(size_t)t * n_ids + s];
            free(part);
        }
    }
    for (size_t s = 1; s < n_ids; s++) if (out->sheet_size[s]) out->n_sheets++;

    DcClock_lap(&pclk, &pw[2], &pc[2]);
    /* 4. the sheet-contact graph: 26-adjacent voxels of different sheets, and sheets stacked within 3 vox */
    /* the edges as a SET (the colouring reads each sheet's neighbour colours as a set: their order is not used): the
     * 26-adjacent pairs collected per z plane in each thread's own key set, the stacked pairs, then sorted and unique */
    size_t n_edges = 0;
    int32_t *elist = NULL;
    {
        const int fwd[13][3] = {{0,0,1},{0,1,-1},{0,1,0},{0,1,1},{1,-1,-1},{1,-1,0},{1,-1,1},{1,0,-1},{1,0,0},{1,0,1},{1,1,-1},{1,1,0},{1,1,1}};
        int nt = 1, failed = 0, z = 0;
#ifdef _OPENMP
        nt = omp_get_max_threads();
#endif
        KSet *ks = (KSet *)calloc((size_t)nt, sizeof *ks);
        if (!ks) return -1;
#ifdef _OPENMP
#pragma omp parallel reduction(+:failed)
#endif
        {
            int me = 0;
#ifdef _OPENMP
            me = omp_get_thread_num();
#endif
            KSet *S = &ks[me];
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
            for (z = 0; z < D; z++) {
                for (int y = 0; y < H && !failed; y++) for (int x = 0; x < W; x++) {
                    int32_t a = lab[IDX(z, y, x, H, W)];
                    if (a <= 0) continue;
                    for (int q = 0; q < 13; q++) {
                        int zz = z + fwd[q][0], yy = y + fwd[q][1], xx = x + fwd[q][2];
                        if (zz < 0 || zz >= D || yy < 0 || yy >= H || xx < 0 || xx >= W) continue;
                        int32_t b = lab[IDX(zz, yy, xx, H, W)];
                        if (b > 0 && b != a && ks_add(S, edge_key(a, b))) { failed++; break; }
                    }
                }
            }
        }
        size_t tot = (size_t)st->n_pairs;
        for (int t = 0; t < nt; t++) tot += ks[t].n;
        uint64_t *keys = failed ? NULL : (uint64_t *)malloc((tot ? tot : 1) * sizeof *keys);
        size_t nk = 0;
        if (keys) {
            for (int t = 0; t < nt; t++) for (size_t s = 0; s < ks[t].cap; s++) if (ks[t].k[s] != UINT64_MAX) keys[nk++] = ks[t].k[s];
            for (int32_t i = 0; i < st->n_pairs; i++) {
                const DcStackPair *p = &st->pairs[i];
                if (p->d_median > 3.0f) continue;
                int32_t a = use_layers ? sheet_of_unit[ly->cluster_of_patch[p->a] + 1] : out->sheet_of_seg[st->patches[p->a].seg];
                int32_t b = use_layers ? sheet_of_unit[ly->cluster_of_patch[p->b] + 1] : out->sheet_of_seg[st->patches[p->b].seg];
                if (a && b && a != b) keys[nk++] = edge_key(a, b);
            }
            qsort(keys, nk, sizeof *keys, key_cmp);
        }
        for (int t = 0; t < nt; t++) free(ks[t].k);
        free(ks);
        if (!keys) return -1;
        elist = (int32_t *)ARENA_ALLOC(arena, (nk ? nk : 1) * 2 * sizeof(int32_t));
        for (size_t k = 0; k < nk; k++) {
            if (k && keys[k] == keys[k - 1]) continue;
            elist[2 * n_edges] = (int32_t)(keys[k] >> 32); elist[2 * n_edges + 1] = (int32_t)(keys[k] & 0xffffffffu); n_edges++;
        }
        free(keys);
    }
    /* CSR over sheets */
    int32_t *g_off = (int32_t *)ARENA_CALLOC(arena, n_ids + 1, sizeof(int32_t));
    for (size_t e = 0; e < n_edges; e++) { g_off[elist[2 * e] + 1]++; g_off[elist[2 * e + 1] + 1]++; }
    for (size_t s = 1; s <= n_ids; s++) g_off[s] += g_off[s - 1];
    int32_t *g_adj = (int32_t *)ARENA_ALLOC(arena, (2 * n_edges + 1) * sizeof(int32_t));
    {
        int32_t *fill = (int32_t *)ARENA_CALLOC(arena, n_ids + 1, sizeof(int32_t));
        for (size_t e = 0; e < n_edges; e++) { int32_t a = elist[2 * e], b = elist[2 * e + 1]; g_adj[g_off[a] + fill[a]++] = b; g_adj[g_off[b] + fill[b]++] = a; }
    }
    DcClock_lap(&pclk, &pw[3], &pc[3]);
    /* 5. greedy colouring, largest sheets first */
    int32_t *order = (int32_t *)ARENA_ALLOC(arena, n_ids * sizeof(int32_t));
    int32_t n_order = 0;
    for (size_t s = 1; s < n_ids; s++) if (out->sheet_size[s]) order[n_order++] = (int32_t)s;
    {
        SI *si = (SI *)ARENA_ALLOC(arena, (size_t)(n_order ? n_order : 1) * sizeof *si);
        for (int32_t k = 0; k < n_order; k++) { si[k].size = out->sheet_size[order[k]]; si[k].id = order[k]; }
        qsort(si, (size_t)n_order, sizeof *si, si_cmp);
        for (int32_t k = 0; k < n_order; k++) order[k] = si[k].id;
    }
    out->colour_of_sheet = (uint8_t *)ARENA_CALLOC(arena, n_ids, 1);
    uint8_t used[DC_MAX_COLOURS + 2];
    int failed = 0;
    for (int32_t k = 0; k < n_order && !failed; k++) {
        int32_t s = order[k];
        memset(used, 0, sizeof used);
        for (int32_t e = g_off[s]; e < g_off[s + 1]; e++) { uint8_t c = out->colour_of_sheet[g_adj[e]]; if (c) used[c] = 1; }
        int c = 1;
        while (c <= DC_MAX_COLOURS && used[c]) c++;
        if (c > DC_MAX_COLOURS) { failed = 1; out->n_colours = c; break; }
        out->colour_of_sheet[s] = (uint8_t)c;
        if (c > out->n_colours) out->n_colours = c;
    }
    if (failed) return -1;
    /* 6. the colour volume, in the tangle mask's N bytes (nothing reads the mask after the paint; one N-byte volume less
     * at the peak -- the 10^3 window is 3.6e9 voxels) */
    uint8_t *col = tg->tangled;
    tg->tangled = NULL;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (ii = 0; ii < NN; ii++) col[ii] = lab[ii] > 0 ? out->colour_of_sheet[lab[ii]] : 0;
    *out_colours = col;
    DcClock_lap(&pclk, &pw[4], &pc[4]);
    fprintf(stderr, "[decouple] paint steps (s / cores busy): sheets %.1f / %.1f, regions %.1f / %.1f, segments %.1f / %.1f, graph %.1f / %.1f, colours %.1f / %.1f\n",
            pw[0], DcClock_cores(pc[0], pw[0]), pw[1], DcClock_cores(pc[1], pw[1]), pw[2], DcClock_cores(pc[2], pw[2]), pw[3], DcClock_cores(pc[3], pw[3]),
            pw[4], DcClock_cores(pc[4], pw[4]));
    return 0;
}

/* ---------------------------------------------------------------- selftest */

static void box(uint8_t *v, int D, int H, int W, int z0, int z1, int y0, int y1, int x0, int x1)
{
    for (int z = z0; z <= z1; z++) for (int y = y0; y <= y1; y++) for (int x = x0; x <= x1; x++)
        if (z >= 0 && z < D && y >= 0 && y < H && x >= 0 && x < W) v[IDX(z, y, x, H, W)] = 1;
}

/* 6-connected components of the colour volume where equal colours connect */
static int32_t colour_components(Arena_T arena, const uint8_t *col, int D, int H, int W)
{
    size_t N = (size_t)D * H * W, HW = (size_t)H * W;
    int32_t *lab = (int32_t *)ARENA_CALLOC(arena, N, sizeof(int32_t));
    int32_t *q = (int32_t *)ARENA_ALLOC(arena, N * sizeof(int32_t));
    int32_t n = 0;
    for (size_t s = 0; s < N; s++) {
        if (!col[s] || lab[s]) continue;
        n++; size_t head = 0, tail = 0; q[tail++] = (int32_t)s; lab[s] = n;
        while (head < tail) {
            size_t i = (size_t)q[head++], z = i / HW, r = i % HW, y = r / (size_t)W, x = r % (size_t)W;
            size_t nb[6]; int nn = 0;
            if (x > 0) nb[nn++] = i - 1; if (x + 1 < (size_t)W) nb[nn++] = i + 1;
            if (y > 0) nb[nn++] = i - (size_t)W; if (y + 1 < (size_t)H) nb[nn++] = i + (size_t)W;
            if (z > 0) nb[nn++] = i - HW; if (z + 1 < (size_t)D) nb[nn++] = i + HW;
            for (int k = 0; k < nn; k++) { size_t j = nb[k]; if (col[j] == col[i] && !lab[j]) { lab[j] = n; q[tail++] = (int32_t)j; } }
        }
    }
    return n;
}

int DcPaint_selftest(void)
{
    int fails = 0;
    Arena_T arena = Arena_new();
    const int D = 60, H = 48, W = 160;
    size_t N = (size_t)D * H * W;
    uint8_t *v = (uint8_t *)ARENA_CALLOC(arena, N, 1);
    DcWin win; memset(&win, 0, sizeof win); win.D = D; win.H = H; win.W = W; win.core_hi[0] = D; win.core_hi[1] = H; win.core_hi[2] = W;
    win.ncube[0] = win.ncube[1] = win.ncube[2] = 1;
    /* the merge fixture of dc_tangle: two slabs merged over x 60..100 -> two sheets end to end, two colours, two components */
    box(v, D, H, W, 20, 24, 4, H - 5, 4, 59);  box(v, D, H, W, 33, 37, 4, H - 5, 4, 59);
    box(v, D, H, W, 20, 24, 4, H - 5, 101, W - 5); box(v, D, H, W, 33, 37, 4, H - 5, 101, W - 5);
    box(v, D, H, W, 20, 37, 4, H - 5, 60, 100);
    DcFields f; DcTangle tg; DcStack st; DcMatch mt; DcSolve sv; DcLayers ly; DcPaint pt; uint8_t *col = NULL;
    if (DcFields_run(arena, v, D, H, W, &f) || DcTangle_run(arena, &win, &f, &tg) || DcStack_run(arena, &win, &f, &tg, &st) ||
        DcMatch_run(arena, &tg, &mt) || DcSolve_run(arena, &tg, &st, &mt, &sv) || DcLayers_run(arena, &st, &ly) ||
        DcPaint_run(arena, &win, &f, &tg, &st, &mt, &sv, DC_LAYERS_ENABLE ? &ly : NULL, &pt, &col)) {
        fails++; fprintf(stderr, "[selftest] dc_paint: merge pipeline failed\n");
    } else {
        int32_t comps = colour_components(arena, col, D, H, W);
        /* proper colouring: no 26-adjacent voxels of different sheets share a colour */
        size_t bad = 0, HW = (size_t)H * W;
        for (size_t i = 0; i < N; i++) {
            if (!col[i]) continue;
            size_t z = i / HW, r = i % HW, y = r / (size_t)W, x = r % (size_t)W;
            for (int dz = -1; dz <= 1; dz++) for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) {
                int zz = (int)z + dz, yy = (int)y + dy, xx = (int)x + dx;
                if (zz < 0 || zz >= D || yy < 0 || yy >= H || xx < 0 || xx >= W) continue;
                size_t j = IDX(zz, yy, xx, H, W);
                if (col[j] && tg.lab[j] != tg.lab[i] && col[j] == col[i]) bad++;
            }
        }
        size_t fg = 0, painted = 0;
        for (size_t i = 0; i < N; i++) { fg += v[i] != 0; painted += col[i] != 0; }
        if (comps != 2 || pt.n_sheets != 2 || pt.n_colours != 2 || bad || painted != fg) {
            fails++; fprintf(stderr, "[selftest] dc_paint: merge: components %d, sheets %d, colours %d, improper %zu, painted %zu of %zu\n", comps, pt.n_sheets, pt.n_colours, bad, painted, fg);
        }
    }
    /* the gap fixture: two slabs from the left end in a thick dead-end block (one side, two sheets, no pair possible):
     * each keeps a stub, the rest of the block is erased, and the two sheets never touch */
    memset(v, 0, N);
    box(v, D, H, W, 20, 24, 4, H - 5, 4, 59);  box(v, D, H, W, 33, 37, 4, H - 5, 4, 59);
    box(v, D, H, W, 20, 37, 4, H - 5, 60, 100);
    if (DcFields_run(arena, v, D, H, W, &f) || DcTangle_run(arena, &win, &f, &tg) || DcStack_run(arena, &win, &f, &tg, &st) ||
        DcMatch_run(arena, &tg, &mt) || DcSolve_run(arena, &tg, &st, &mt, &sv) || DcLayers_run(arena, &st, &ly) ||
        DcPaint_run(arena, &win, &f, &tg, &st, &mt, &sv, DC_LAYERS_ENABLE ? &ly : NULL, &pt, &col)) {
        fails++; fprintf(stderr, "[selftest] dc_paint: gap pipeline failed\n");
    } else {
        int32_t comps = colour_components(arena, col, D, H, W);
        size_t fg = 0, painted = 0, touching = 0, deep = 0, HW = (size_t)H * W;
        for (size_t i = 0; i < N; i++) {
            fg += v[i] != 0; painted += col[i] != 0;
            if (!col[i]) continue;
            size_t z = i / HW, r = i % HW, y = r / (size_t)W, x = r % (size_t)W;
            if (x >= 60 + 2 * DC_END_STUB_VOX + 6) deep++;          /* painted far inside the block: the stub walked too far */
            for (int dz = -1; dz <= 1; dz++) for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) {
                int zz = (int)z + dz, yy = (int)y + dy, xx = (int)x + dx;
                if (zz < 0 || zz >= D || yy < 0 || yy >= H || xx < 0 || xx >= W) continue;
                size_t j = IDX(zz, yy, xx, H, W);
                if (col[j] && tg.lab[j] != tg.lab[i]) touching++;
            }
        }
        if (DC_ENDED_MERGED_LANES) {
            /* the block is MERGED (thick): both sheets keep their layer through it as port lanes -- every voxel painted,
             * nothing erased, and both sheets reach the block's end (stacked ends) */
            size_t HW2 = (size_t)H * W; int reach[2] = { 0, 0 }; int32_t sheets[2] = { 0, 0 };
            for (size_t i = 0; i < N; i++) {
                if (!col[i] || (i % (size_t)W) != 100) continue;
                int32_t s = tg.lab[i]; (void)HW2;
                for (int k = 0; k < 2; k++) { if (!sheets[k]) { sheets[k] = s; reach[k] = 1; break; } if (sheets[k] == s) { reach[k] = 1; break; } }
            }
            if (comps != 2 || pt.n_sheets != 2 || pt.n_port_lane_regions != 1 || pt.n_gap_regions != 0 || pt.n_erased != 0 || painted != fg || !reach[0] || !reach[1] || sheets[0] == sheets[1]) {
                fails++;
                fprintf(stderr, "[selftest] dc_paint: port lanes: components %d, sheets %d, port-lane regions %d, gap regions %d, erased %zu, painted %zu of %zu, sheets at the block end %d/%d\n",
                        comps, pt.n_sheets, pt.n_port_lane_regions, pt.n_gap_regions, pt.n_erased, painted, fg, sheets[0], sheets[1]);
            }
        } else if (DC_ENDED_REGION_GAP && (comps != 2 || pt.n_sheets != 2 || pt.n_gap_regions != 1 || pt.n_erased == 0 || painted + pt.n_erased != fg || touching || deep)) {
            fails++;
            fprintf(stderr, "[selftest] dc_paint: gap: components %d, sheets %d, gap regions %d, erased %zu, painted %zu + erased = %zu of %zu, touching %zu, deep %zu\n",
                    comps, pt.n_sheets, pt.n_gap_regions, pt.n_erased, painted, painted + pt.n_erased, fg, touching, deep);
        }
    }
    /* the one-segment fork of dc_tangle (d): slab A through, slab B joins it by a wall at x 70..80 and again far away at
     * x 4..8, so A and B are ONE segment and one sheet.  A continues through the fork, B ends: its stub must be sealed from
     * the lane by the moat -- inside x 60..90 the painted volume falls into two 6-connected pieces */
    memset(v, 0, N);
    box(v, D, H, W, 20, 24, 4, H - 5, 16, W - 5); box(v, D, H, W, 45, 49, 4, H - 5, 16, 77);
    box(v, D, H, W, 25, 44, 4, H - 5, 73, 77);                 /* the wall from A up to B: a T at A, a corner at B */
    for (int z = 19; z <= 50; z++) for (int y = 4; y < H - 4; y++) for (int x = 1; x <= 16; x++) {     /* the far join: a hairpin, no tangle */
        double r = sqrt((z - 34.5) * (z - 34.5) + (x - 16.0) * (x - 16.0));
        if (r >= 10.0 && r <= 15.0) v[IDX(z, y, x, H, W)] = 1;
    }
    if (DcFields_run(arena, v, D, H, W, &f) || DcTangle_run(arena, &win, &f, &tg) || DcStack_run(arena, &win, &f, &tg, &st) ||
        DcMatch_run(arena, &tg, &mt) || DcSolve_run(arena, &tg, &st, &mt, &sv) || DcLayers_run(arena, &st, &ly) ||
        DcPaint_run(arena, &win, &f, &tg, &st, &mt, &sv, DC_LAYERS_ENABLE ? &ly : NULL, &pt, &col)) {
        fails++; fprintf(stderr, "[selftest] dc_paint: one-segment fork pipeline failed\n");
    } else {
        const int X0 = 60, X1 = 90, WB = X1 - X0 + 1;
        uint8_t *crop = (uint8_t *)ARENA_CALLOC(arena, (size_t)D * H * WB, 1);
        for (int z = 0; z < D; z++) for (int y = 0; y < H; y++) for (int x = X0; x <= X1; x++) crop[((size_t)z * H + y) * WB + (x - X0)] = col[IDX(z, y, x, H, W)];
        int32_t pieces = colour_components(arena, crop, D, H, WB);
        if (pieces != 2 || pt.n_erased == 0 || pt.n_ended_ports < 1 || pt.n_lane_regions < 1) {
            fails++;
            fprintf(stderr, "[selftest] dc_paint: one-segment fork: pieces inside x 60..90 %d (need 2), erased %zu, ended ports %d, lane regions %d, gap regions %d, sheets %d, segs %d\n",
                    pieces, pt.n_erased, pt.n_ended_ports, pt.n_lane_regions, pt.n_gap_regions, pt.n_sheets, tg.n_segs);
            for (int32_t r = 0; r < tg.n_regions && r < 6; r++) {
                const DcRegion *R = &tg.regions[r];
                fprintf(stderr, "           region %d: %d vox kind %d ports %d sides %d cand %d chosen %d at x %.0f\n", R->id, R->n_vox, R->kind, R->n_ports, R->n_sides, R->n_cand, R->chosen, R->c[2]);
                for (int k = 0; k < R->n_ports; k++) { const DcPort *p = &tg.ports[R->port0 + k]; fprintf(stderr, "             port seg %d valid %d side %d s %.1f at x %.0f z %.0f contact %d\n", p->seg, p->valid, p->side, p->s, p->c[2], p->c[0], p->n_contact); }
            }
            /* the painted pattern along B's centre line, A's, and the wall column: stub . moat . lane */
            const int yc = H / 2;
            fprintf(stderr, "           B (z 47) x 58..90: "); for (int x = 58; x <= 90; x++) fputc(col[IDX(47, yc, x, H, W)] ? '0' + (col[IDX(47, yc, x, H, W)] % 10) : (v[IDX(47, yc, x, H, W)] ? '.' : ' '), stderr); fputc('\n', stderr);
            fprintf(stderr, "           A (z 22) x 58..90: "); for (int x = 58; x <= 90; x++) fputc(col[IDX(22, yc, x, H, W)] ? '0' + (col[IDX(22, yc, x, H, W)] % 10) : (v[IDX(22, yc, x, H, W)] ? '.' : ' '), stderr); fputc('\n', stderr);
            fprintf(stderr, "           wall (x 75) z 18..50: "); for (int z = 18; z <= 50; z++) fputc(col[IDX(z, yc, 75, H, W)] ? '0' + (col[IDX(z, yc, 75, H, W)] % 10) : (v[IDX(z, yc, 75, H, W)] ? '.' : ' '), stderr); fputc('\n', stderr);
        }
    }
    Arena_dispose(&arena);
    fprintf(stderr, "[selftest] dc_paint (merged slabs -> two sheets, proper colouring, every voxel painted; a dead-end block -> %s; a one-segment fork -> the ended arm sealed by the moat) -> %s\n",
            DC_ENDED_MERGED_LANES ? "port lanes to its end" : "stubs and a gap", fails ? "FAIL" : "ok");
    return fails;
}
