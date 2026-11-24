/*
 * sheet_cut_tool.c -- the one layer that continues a close-up surface across its holes and bays (2026-11-10; the user
 * on the PHerc0358 line-135 bay: "one *continuous* piece of parchment with aligned fibers and no holes or worms").
 *
 *   sheet_cut <job.json>
 *   sheet_cut --selftest
 *
 * job.json:
 *   "id", "out_dir"
 *   "surface"      a close-up surface stem (_surface.vmesh with UV, _surface_attr.u8): the trusted sheet.  Only faces of
 *                  three data vertices (attr 1 or 3) count; the engine's gap membranes are not measured papyrus.
 *   "band"         pred_ridge's grid dir (cubes_PRED/zNNNNN_yNNNNN_xNNNNN.tif, 128^3 uint8, plain or deflated)
 *   "ct"           the CT volume's level dir (raw 128^3 uint8 chunks <cz>/<cy>/<cx>)
 *   "box_zyx"      [z0, z1, y0, y1, x0, x1], whole cubes
 *   "reach_cubes"  (2) only the cubes within this many cubes of the surface or of "also_box_zyx" take part; 0: the box
 *   "also_box_zyx" optional: cubes of this box take part too (the bay's own box)
 *   "hide"         {"box": [u0, v0, u1, v1]}: a control.  The surface's vertices in this canvas box are withheld (no
 *                  seeds, no wall) and the cut is scored against them.
 *   "rules"        optional: "blocks" [64, 16, 4] (the levels), any other SheetCutOpts field, and "seed_near", "seed_depth", "seed_taper", "seed_clear",
 *                  "seed_close", "ct_bright_pct", "ct_dark_pct" over SHEET_CUT_* (pipeline_constants.h)
 *   "side_dump"    true: also <id>_side.bits (every cube's 128^3 bits in cube order; masked cubes all 0) for analysis
 *   "slices_z"     [z, ...]: <id>_z<z>.png, the CT with the band, the trusted sheet and the cut drawn on it
 *
 * Seeds: every trusted vertex seeds the voxels along its normal from SHEET_CUT_SEED_NEAR to a depth of
 * SHEET_CUT_SEED_TAPER x its canvas distance to the sheet's nearest edge (cracks and holes narrower than
 * 2 x SHEET_CUT_SEED_CLOSE are not edges), at most SHEET_CUT_SEED_DEPTH and at most SHEET_CUT_SEED_CLEAR x the way to
 * another part of the sheet: source on the side of the UV-handed normal, sink on the other.  A voxel seeded both ways
 * is left free.
 *
 * Writes <out_dir>/<id>/cubes_PRED/*.tif: the layer (the band voxels at the cut, and the cut's own voxels where it runs
 * through a hole of the band in papyrus; less islands that do not hang together with the trusted sheet), in pred_ridge's
 * layout, so closeup_ridgegrow grows on that one layer ("ridge": "<out_dir>/<id>"); <out_dir>/<id>_bridge/cubes_PRED:
 * the voxels through band holes alone (provenance); and <out_dir>/<id>_report.json (sheet-cut-v1).
 *
 * Exit: 0 ok, 1 IO / run error, 2 usage, 3 selftest failure.
 */
#include "../common/ves_platform.h"

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include <tiffio.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "../common/arena.h"
#include "../common/json_read.h"
#include "../common/mesh_bin.h"
#include "../common/pipeline_constants.h"
#include "../common/tiff_io.h"
#include "../common/ves_png.h"
#include "../flatten/sheet_cut.h"

#define SCT_N SHEET_CUT_CUBE
#define SCT_N2 ((size_t)SCT_N * SCT_N)
#define SCT_N3 ((size_t)SCT_N * SCT_N * SCT_N)
#define SCT_CELL 2.0                 /* the canvas raster for the edge distance (px): the close-up lattice */

static inline int sct_bit(const uint8_t *b, size_t i) { return (b[i >> 3] >> (i & 7u)) & 1; }
static inline void sct_set1(uint8_t *b, size_t i) { b[i >> 3] |= (uint8_t)(1u << (i & 7u)); }
static inline void sct_set0(uint8_t *b, size_t i) { b[i >> 3] &= (uint8_t)~(1u << (i & 7u)); }

/* a 128^3 uint8 TIFF cube as bits; *status: 0 read, 1 absent, 2 corrupt */
static uint8_t *sct_load_band(const char *path, int *status)
{
    TIFF *t = NULL;
    uint8_t *c = NULL, row[SCT_N];
    int z = 0, y = 0, x = 0, ok = 1;
    struct stat info;
    *status = 0;
    if (stat(path, &info)) { *status = errno == ENOENT ? 1 : 2; return NULL; }
    t = TIFFOpen(path, "rb");
    c = (uint8_t *)calloc(SCT_N3 / 8, 1);
    if (!t || !c) { if (t) TIFFClose(t); free(c); *status = 2; return NULL; }
    for (z = 0; z < SCT_N && ok; z++) {
        uint32_t w = 0, h = 0;
        uint16_t bits = 0, samples = 0, format = 0;
        if (z > 0 && !TIFFReadDirectory(t)) { ok = 0; break; }
        TIFFGetField(t, TIFFTAG_IMAGEWIDTH, &w); TIFFGetField(t, TIFFTAG_IMAGELENGTH, &h);
        TIFFGetFieldDefaulted(t, TIFFTAG_BITSPERSAMPLE, &bits);
        TIFFGetFieldDefaulted(t, TIFFTAG_SAMPLESPERPIXEL, &samples);
        TIFFGetFieldDefaulted(t, TIFFTAG_SAMPLEFORMAT, &format);
        if (w != SCT_N || h != SCT_N || bits != 8 || samples != 1 || format != SAMPLEFORMAT_UINT || TIFFIsTiled(t) ||
            TIFFScanlineSize(t) != SCT_N) { ok = 0; break; }
        for (y = 0; y < SCT_N; y++) {
            const size_t base = ((size_t)z * SCT_N + (size_t)y) * SCT_N;
            if (TIFFReadScanline(t, row, (uint32_t)y, 0) < 0) { ok = 0; break; }
            for (x = 0; x < SCT_N; x++) if (row[x]) sct_set1(c, base + (size_t)x);
        }
    }
    if (ok && TIFFReadDirectory(t)) ok = 0;
    TIFFClose(t);
    if (!ok) { free(c); *status = 2; return NULL; }
    return c;
}

/* a raw 128^3 uint8 chunk; *status: 0 read, 1 absent, 2 corrupt */
static uint8_t *sct_load_ct(const char *path, int *status)
{
    FILE *f = NULL;
    uint8_t *c = NULL;
    struct stat info;
    *status = 0;
    if (stat(path, &info)) { *status = errno == ENOENT ? 1 : 2; return NULL; }
    if ((size_t)info.st_size != SCT_N3) { *status = 2; return NULL; }
    f = fopen(path, "rb");
    c = (uint8_t *)malloc(SCT_N3);
    if (!f || !c || fread(c, 1, SCT_N3, f) != SCT_N3) { if (f) fclose(f); free(c); *status = 2; return NULL; }
    fclose(f);
    return c;
}

static void *sct_read(const char *path, size_t n)
{
    FILE *f = fopen(path, "rb");
    void *buf = NULL;
    if (!f) return NULL;
    buf = malloc(n ? n : 1);
    if (buf && n && fread(buf, 1, n, f) != n) { free(buf); buf = NULL; }
    fclose(f);
    return buf;
}

static void sct_jstr(FILE *f, const char *s)
{
    fputc('"', f);
    for (; *s; s++) { if (*s == '\\') fputc('/', f); else if (*s == '"') fputs("\\\"", f); else fputc(*s, f); }
    fputc('"', f);
}

/* the cube and voxel of a point; 0 inside the box */
static int sct_locate(const SheetCutVolume *v, long z, long y, long x, size_t *c, size_t *i)
{
    long cz = 0, cy = 0, cx = 0;
    if (z < v->box[0] || z >= v->box[1] || y < v->box[2] || y >= v->box[3] || x < v->box[4] || x >= v->box[5]) return -1;
    cz = (z - v->box[0]) / SCT_N; cy = (y - v->box[2]) / SCT_N; cx = (x - v->box[4]) / SCT_N;
    *c = (size_t)((cz * v->n[1] + cy) * v->n[2] + cx);
    *i = ((size_t)(z - v->box[0] - cz * SCT_N) * SCT_N + (size_t)(y - v->box[2] - cy * SCT_N)) * SCT_N + (size_t)(x - v->box[4] - cx * SCT_N);
    return 0;
}

typedef struct SctSeedRules { double pnear, depth, taper, clear, close_px; } SctSeedRules;

typedef struct SctSeedStats { size_t vertices, eligible, hidden, no_normal, source, sink, both, wall, blocked; } SctSeedStats;

/* the distance (cells, a two-pass chamfer) from every cell to the nearest cell holding 0; cells holding 0 stay 0 */
static void sct_chamfer(float *dist, size_t W, size_t H)
{
    long i = 0, j = 0;
    for (j = 0; j < (long)H; j++) for (i = 0; i < (long)W; i++) {
        float d = dist[(size_t)j * W + (size_t)i];
        if (i > 0 && dist[(size_t)j * W + (size_t)i - 1] + 1.0f < d) d = dist[(size_t)j * W + (size_t)i - 1] + 1.0f;
        if (j > 0 && dist[(size_t)(j - 1) * W + (size_t)i] + 1.0f < d) d = dist[(size_t)(j - 1) * W + (size_t)i] + 1.0f;
        if (i > 0 && j > 0 && dist[(size_t)(j - 1) * W + (size_t)i - 1] + 1.4142f < d) d = dist[(size_t)(j - 1) * W + (size_t)i - 1] + 1.4142f;
        if (i + 1 < (long)W && j > 0 && dist[(size_t)(j - 1) * W + (size_t)i + 1] + 1.4142f < d) d = dist[(size_t)(j - 1) * W + (size_t)i + 1] + 1.4142f;
        dist[(size_t)j * W + (size_t)i] = d;
    }
    for (j = (long)H - 1; j >= 0; j--) for (i = (long)W - 1; i >= 0; i--) {
        float d = dist[(size_t)j * W + (size_t)i];
        if (i + 1 < (long)W && dist[(size_t)j * W + (size_t)i + 1] + 1.0f < d) d = dist[(size_t)j * W + (size_t)i + 1] + 1.0f;
        if (j + 1 < (long)H && dist[(size_t)(j + 1) * W + (size_t)i] + 1.0f < d) d = dist[(size_t)(j + 1) * W + (size_t)i] + 1.0f;
        if (i + 1 < (long)W && j + 1 < (long)H && dist[(size_t)(j + 1) * W + (size_t)i + 1] + 1.4142f < d) d = dist[(size_t)(j + 1) * W + (size_t)i + 1] + 1.4142f;
        if (i > 0 && j + 1 < (long)H && dist[(size_t)(j + 1) * W + (size_t)i - 1] + 1.4142f < d) d = dist[(size_t)(j + 1) * W + (size_t)i - 1] + 1.4142f;
        dist[(size_t)j * W + (size_t)i] = d;
    }
}

/* The trusted sheet as seeds.  normal[] (out, [nv * 3]): the UV-handed unit normal of every vertex with a data face;
 * state[] (out, [nv]): 1 a seeding vertex, 2 hidden (scored), 0 neither.  vol->seed_source / seed_sink and *wall (the
 * sheet's own voxels, one voxel thick each way) are allocated per cube on demand.  0, -1 memory. */
static int sct_seeds(SheetCutVolume *vol, const MeshBinData *m, const uint8_t *attr, const double *hide, const SctSeedRules *r, float *normal,
                     uint8_t *state, uint8_t **wall, SctSeedStats *st)
{
    double umin = 1e300, vmin = 1e300, umax = -1e300, vmax = -1e300;
    size_t v = 0, f = 0, W = 0, H = 0, k = 0, ndata = 0;
    long M = 0;
    uint8_t *occ = NULL;
    float *dist = NULL;
    double *acc = NULL;
    int rc = -1;
    memset(st, 0, sizeof *st);
    st->vertices = m->nv;
    acc = (double *)calloc(m->nv * 3, sizeof *acc);
    if (!acc) goto out;
    for (v = 0; v < m->nv; v++) {
        const double u = MeshBin_uv(m, 2 * v), w = MeshBin_uv(m, 2 * v + 1);
        const int data = attr[v] == 1 || attr[v] == 3;
        state[v] = 0;
        if (u < umin) umin = u;
        if (u > umax) umax = u;
        if (w < vmin) vmin = w;
        if (w > vmax) vmax = w;
        if (!data) continue;
        ndata++;
        if (hide && u >= hide[0] && u < hide[2] && w >= hide[1] && w < hide[3]) { state[v] = 2; st->hidden++; } else state[v] = 1;
    }
    if (ndata == 0) { fprintf(stderr, "ERROR: the surface has no data vertex\n"); goto out; }
    M = (long)ceil(r->close_px / SCT_CELL) + 3;          /* room round the sheet for its dilation */
    W = (size_t)ceil((umax - umin) / SCT_CELL) + (size_t)(2 * M + 1); H = (size_t)ceil((vmax - vmin) / SCT_CELL) + (size_t)(2 * M + 1);
    occ = (uint8_t *)calloc(W * H, 1); dist = (float *)malloc(W * H * sizeof *dist);
    if (!occ || !dist) goto out;
    for (f = 0; f < m->nf; f++) {
        const int32_t *F = &m->faces[3 * f];
        const size_t a = (size_t)F[0], b = (size_t)F[1], c = (size_t)F[2];
        double ua = 0, va = 0, ub = 0, vb = 0, uc = 0, vc = 0, det = 0, e1[3], e2[3], n[3], sgn = 0;
        long i0 = 0, i1 = 0, j0 = 0, j1 = 0, i = 0, j = 0;
        int q = 0;
        if (F[0] < 0 || F[1] < 0 || F[2] < 0 || a >= m->nv || b >= m->nv || c >= m->nv) continue;
        ua = MeshBin_uv(m, 2 * a); va = MeshBin_uv(m, 2 * a + 1); ub = MeshBin_uv(m, 2 * b); vb = MeshBin_uv(m, 2 * b + 1);
        uc = MeshBin_uv(m, 2 * c); vc = MeshBin_uv(m, 2 * c + 1);
        det = (ub - ua) * (vc - va) - (uc - ua) * (vb - va);
        if (fabs(det) < 1e-12) continue;
        if (state[a] && state[b] && state[c]) {                                /* normals: a face of three data vertices */
            sgn = det > 0 ? 1.0 : -1.0;
            for (q = 0; q < 3; q++) { e1[q] = (double)m->verts[3 * b + (size_t)q] - m->verts[3 * a + (size_t)q]; e2[q] = (double)m->verts[3 * c + (size_t)q] - m->verts[3 * a + (size_t)q]; }
            n[0] = sgn * (e1[1] * e2[2] - e1[2] * e2[1]); n[1] = sgn * (e1[2] * e2[0] - e1[0] * e2[2]); n[2] = sgn * (e1[0] * e2[1] - e1[1] * e2[0]);
            for (q = 0; q < 3; q++) { acc[3 * a + (size_t)q] += n[q]; acc[3 * b + (size_t)q] += n[q]; acc[3 * c + (size_t)q] += n[q]; }
        }
        /* the canvas raster: the surface's footprint, its gap membranes included (a membrane is not an edge of the sheet),
         * less what is withheld */
        if (state[a] == 2 || state[b] == 2 || state[c] == 2) continue;
        if (hide && ((ua >= hide[0] && ua < hide[2] && va >= hide[1] && va < hide[3]) || (ub >= hide[0] && ub < hide[2] && vb >= hide[1] && vb < hide[3]) ||
                     (uc >= hide[0] && uc < hide[2] && vc >= hide[1] && vc < hide[3]))) continue;
        i0 = (long)ceil((fmin(ua, fmin(ub, uc)) - umin) / SCT_CELL - 1e-9) + M; i1 = (long)floor((fmax(ua, fmax(ub, uc)) - umin) / SCT_CELL + 1e-9) + M;
        j0 = (long)ceil((fmin(va, fmin(vb, vc)) - vmin) / SCT_CELL - 1e-9) + M; j1 = (long)floor((fmax(va, fmax(vb, vc)) - vmin) / SCT_CELL + 1e-9) + M;
        for (j = j0; j <= j1; j++) for (i = i0; i <= i1; i++) {
            const double pu = umin + SCT_CELL * (double)(i - M), pv = vmin + SCT_CELL * (double)(j - M);
            const double l1 = ((pu - ua) * (vc - va) - (uc - ua) * (pv - va)) / det, l2 = ((ub - ua) * (pv - va) - (pu - ua) * (vb - va)) / det;
            if (i < 0 || j < 0 || (size_t)i >= W || (size_t)j >= H) continue;
            if (l1 < -1e-6 || l2 < -1e-6 || 1.0 - l1 - l2 < -1e-6) continue;
            occ[(size_t)j * W + (size_t)i] = 1;
        }
    }
    for (v = 0; v < m->nv; v++) {      /* a vertex's own cell is sheet too (a lattice not phased on the raster) */
        if (state[v] != 1) continue;
        occ[(size_t)(floor((MeshBin_uv(m, 2 * v + 1) - vmin) / SCT_CELL + 0.5) + (double)M) * W + (size_t)(floor((MeshBin_uv(m, 2 * v) - umin) / SCT_CELL + 0.5) + (double)M)] = 1;
    }
    /* the distance to the sheet's nearest edge (cells).  Cracks and holes narrower than 2 x close are not edges: the sheet
     * is closed first (dilated by `close`, then eroded by it) */
    {
        const float rc = (float)(r->close_px / SCT_CELL);
        for (k = 0; k < W * H; k++) dist[k] = occ[k] ? 0.0f : 1e9f;          /* to the sheet */
        sct_chamfer(dist, W, H);
        for (k = 0; k < W * H; k++) dist[k] = dist[k] <= rc ? 1e9f : 0.0f;    /* to what lies outside the dilated sheet */
        sct_chamfer(dist, W, H);
        for (k = 0; k < W * H; k++) dist[k] = (occ[k] || dist[k] > rc) ? 1e9f : 0.0f;   /* to what lies off the closed sheet */
        sct_chamfer(dist, W, H);
    }
    for (v = 0; v < m->nv; v++) {      /* unit normals; the sheet's own voxels */
        const double *a = &acc[3 * v];
        const double s = sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
        long dz = 0, dy = 0, dx = 0;
        normal[3 * v] = normal[3 * v + 1] = normal[3 * v + 2] = 0.0f;
        if (!state[v]) continue;
        if (!(s > 1e-9)) { st->no_normal++; state[v] = 0; continue; }
        normal[3 * v] = (float)(a[0] / s); normal[3 * v + 1] = (float)(a[1] / s); normal[3 * v + 2] = (float)(a[2] / s);
        if (state[v] != 1) continue;
        st->eligible++;
        for (dz = -1; dz <= 1; dz++) for (dy = -1; dy <= 1; dy++) for (dx = -1; dx <= 1; dx++) {
            size_t c = 0, i = 0;
            if (sct_locate(vol, lround(m->verts[3 * v]) + dz, lround(m->verts[3 * v + 1]) + dy, lround(m->verts[3 * v + 2]) + dx, &c, &i) != 0) continue;
            if (!wall[c]) { wall[c] = (uint8_t *)calloc(SCT_N3 / 8, 1); if (!wall[c]) goto out; }
            if (!sct_bit(wall[c], i)) { sct_set1(wall[c], i); st->wall++; }
        }
    }
    for (v = 0; v < m->nv; v++) {      /* the slabs */
        const float *p = &m->verts[3 * v], *n = &normal[3 * v];
        double rho = 0.0, tmax = 0.0;
        int sd = 0;
        if (state[v] != 1) continue;
        rho = SCT_CELL * (double)dist[(size_t)(floor((MeshBin_uv(m, 2 * v + 1) - vmin) / SCT_CELL + 0.5) + (double)M) * W +
                                      (size_t)(floor((MeshBin_uv(m, 2 * v) - umin) / SCT_CELL + 0.5) + (double)M)];
        tmax = r->taper * rho;
        if (tmax > r->depth) tmax = r->depth;
        if (tmax < r->pnear + 1.0) tmax = r->pnear + 1.0;
        for (sd = -1; sd <= 1; sd += 2) {
            double t = 0.0, tend = tmax;
            for (t = 3.0; t <= tmax / r->clear + 1.0; t += 1.0) {     /* another part of the sheet ahead? */
                size_t c = 0, i = 0;
                if (sct_locate(vol, lround((double)p[0] + sd * t * n[0]), lround((double)p[1] + sd * t * n[1]), lround((double)p[2] + sd * t * n[2]), &c, &i) != 0) break;
                if (wall[c] && sct_bit(wall[c], i)) { if (r->clear * (t - 1.0) < tend) { tend = r->clear * (t - 1.0); st->blocked++; } break; }
            }
            for (t = r->pnear; t <= tend + 1e-9; t += 1.0) {
                size_t c = 0, i = 0;
                uint8_t **dst = sd > 0 ? vol->seed_source : vol->seed_sink;
                if (sct_locate(vol, lround((double)p[0] + sd * t * n[0]), lround((double)p[1] + sd * t * n[1]), lround((double)p[2] + sd * t * n[2]), &c, &i) != 0) break;
                if (vol->mask && !vol->mask[c]) continue;
                if (!dst[c]) { dst[c] = (uint8_t *)calloc(SCT_N3 / 8, 1); if (!dst[c]) goto out; }
                sct_set1(dst[c], i);
            }
        }
    }
    {   /* a voxel seeded both ways is left free; a seed inside the sheet's own voxels is dropped */
        const size_t nc = (size_t)(vol->n[0] * vol->n[1] * vol->n[2]);
        size_t c = 0, i = 0;
        for (c = 0; c < nc; c++) {
            uint8_t *a = vol->seed_source[c], *b = vol->seed_sink[c];
            for (i = 0; i < SCT_N3 / 8; i++) {
                const uint8_t w = wall[c] ? wall[c][i] : 0;
                uint8_t x = a ? a[i] : 0, y = b ? b[i] : 0;
                const uint8_t both = x & y;
                if (both) { int q = 0; for (q = 0; q < 8; q++) st->both += (both >> q) & 1u; }
                x = (uint8_t)(x & ~both & ~w); y = (uint8_t)(y & ~both & ~w);
                if (a) a[i] = x;
                if (b) b[i] = y;
                if (x) { int q = 0; for (q = 0; q < 8; q++) st->source += (x >> q) & 1u; }
                if (y) { int q = 0; for (q = 0; q < 8; q++) st->sink += (y >> q) & 1u; }
            }
        }
    }
    rc = 0;
out:
    free(acc); free(occ); free(dist);
    return rc;
}

typedef struct SctScore { size_t n, none, within15, within25, beyond25, reversed; double p50, p90, p99, max; } SctScore;

static int sct_cmp_double(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }

/* the cut's offset along the normal at the vertices of the given state (every `stride`-th): the crossing nearest the
 * vertex within +-16 vox, from the sink side below to the source side above */
static void sct_score(const SheetCutVolume *vol, uint8_t *const *side, const MeshBinData *m, const float *normal, const uint8_t *state, int which,
                      size_t stride, SctScore *sc)
{
    double *off = (double *)malloc((m->nv / stride + 1) * sizeof *off);
    size_t v = 0, n = 0;
    memset(sc, 0, sizeof *sc);
    if (!off) return;
    for (v = 0; v < m->nv; v += stride) {
        const float *p = &m->verts[3 * v], *nr = &normal[3 * v];
        double t = 0.0, best = 1e30;
        int prev = -2, rev = 0;
        if (state[v] != which) continue;
        if (SheetCut_side(vol, side, lround(p[0]), lround(p[1]), lround(p[2])) < 0) continue;
        sc->n++;
        for (t = -16.0; t <= 16.0 + 1e-9; t += 0.5) {
            const int s = SheetCut_side(vol, side, lround((double)p[0] + t * nr[0]), lround((double)p[1] + t * nr[1]), lround((double)p[2] + t * nr[2]));
            if (s >= 0 && prev >= 0 && s != prev && fabs(t - 0.25) < fabs(best)) { best = t - 0.25; rev = s == 0; }
            prev = s;
        }
        if (best > 1e29) { sc->none++; continue; }
        off[n++] = fabs(best);
        sc->reversed += (size_t)rev;
        if (fabs(best) <= 1.5) sc->within15++;
        if (fabs(best) <= 2.5) sc->within25++; else sc->beyond25++;
    }
    if (n) {
        qsort(off, n, sizeof *off, sct_cmp_double);
        sc->p50 = off[n / 2]; sc->p90 = off[(size_t)((double)n * 0.9)]; sc->p99 = off[(size_t)((double)n * 0.99)]; sc->max = off[n - 1];
    }
    free(off);
}

static void sct_score_print(FILE *f, const char *name, const SctScore *s)
{
    fprintf(f, " \"%s\": {\"vertices\": %zu, \"no_crossing\": %zu, \"within_1.5\": %zu, \"within_2.5\": %zu, \"beyond_2.5\": %zu, \"reversed\": %zu, "
               "\"abs_offset_p50\": %.2f, \"abs_offset_p90\": %.2f, \"abs_offset_p99\": %.2f, \"abs_offset_max\": %.2f}", name, s->n, s->none, s->within15,
            s->within25, s->beyond25, s->reversed, s->p50, s->p90, s->p99, s->max);
}

/* a z-slice for a look: the CT, the band (blue-green), the cut (magenta: only where it is not layer), the layer (yellow;
 * orange through band holes), the trusted sheet (green) */
static void sct_slice(const SheetCutVolume *vol, uint8_t *const *side, uint8_t *const *layer, uint8_t *const *bridge, uint8_t *const *wall, long z, const char *path)
{
    const long D = 2, H = vol->n[1] * SCT_N / D, W = vol->n[2] * SCT_N / D;
    uint8_t *img = (uint8_t *)calloc((size_t)(H * W * 3), 1);
    long y = 0, x = 0;
    if (!img) return;
    for (y = 0; y < H * D; y++) for (x = 0; x < W * D; x++) {
        size_t c = 0, i = 0;
        uint8_t *p = img + 3 * ((size_t)(y / D) * (size_t)W + (size_t)(x / D));
        int s = 0;
        if (sct_locate(vol, z, vol->box[2] + y, vol->box[4] + x, &c, &i) != 0 || (vol->mask && !vol->mask[c])) continue;
        if (y % D == 0 && x % D == 0) { const uint8_t g = vol->ct[c] ? vol->ct[c][i] : 0; p[0] = p[1] = p[2] = g; }
        if (vol->band[c] && sct_bit(vol->band[c], i) && p[1] < 200) { p[0] = (uint8_t)(p[0] * 0.7); p[1] = (uint8_t)(p[1] * 0.7 + 60); p[2] = (uint8_t)(p[2] * 0.7 + 70); }
        s = side[c] ? sct_bit(side[c], i) : -1;
        if (s >= 0) {
            const int s1 = SheetCut_side(vol, side, z, vol->box[2] + y + 1, vol->box[4] + x), s2 = SheetCut_side(vol, side, z, vol->box[2] + y, vol->box[4] + x + 1);
            if ((s1 >= 0 && s1 != s) || (s2 >= 0 && s2 != s)) { p[0] = 255; p[1] = 0; p[2] = 255; }
        }
        if (layer && layer[c] && sct_bit(layer[c], i)) { p[0] = 255; p[1] = 230; p[2] = 0; }
        if (bridge && bridge[c] && sct_bit(bridge[c], i)) { p[0] = 255; p[1] = 120; p[2] = 0; }
        if (wall && wall[c] && sct_bit(wall[c], i)) { p[0] = 0; p[1] = 255; p[2] = 0; }
    }
    (void)VesPng_write_rgb(path, img, (int)W, (int)H);
    free(img);
}

static int sct_run(const char *job_path)
{
    const double t0 = ves_clock_sec();
    Arena_T arena = Arena_new();
    const JsonValue *j = NULL, *jb = NULL, *jr = NULL, *jh = NULL, *ja = NULL, *jz = NULL;
    const char *id = NULL, *out = NULL, *surf = NULL, *bandd = NULL, *ctd = NULL, *err = NULL;
    char path[2400];
    SheetCutVolume vol;
    SheetCutOpts o;
    SheetCutStats st;
    SctSeedRules sr;
    SctSeedStats ss;
    SctScore sc_hidden, sc_seed;
    MeshBinData m;
    uint8_t *attr = NULL, *state = NULL, *mask = NULL, **wall = NULL, **side = NULL, **layer = NULL, **bridge = NULL;
    float *normal = NULL;
    double hide[4], bright_pct = SHEET_CUT_CT_BRIGHT_PCT, dark_pct = SHEET_CUT_CT_DARK_PCT;
    long abox[6] = { 0, 0, 0, 0, 0, 0 };
    size_t nc = 0, c = 0, v = 0, in_cubes = 0, band_loaded = 0, band_absent = 0, ct_loaded = 0, ct_absent = 0, nlayer = 0, dropped = 0, written = 0, nbridge = 0;
    int q = 0, rc = 1, reach = 2, have_hide = 0, have_also = 0, corrupt = 0, ct_fixed = 0;
    long ci = 0;
    memset(&vol, 0, sizeof vol); memset(&m, 0, sizeof m); memset(&st, 0, sizeof st); memset(&ss, 0, sizeof ss);
    memset(&sc_hidden, 0, sizeof sc_hidden); memset(&sc_seed, 0, sizeof sc_seed);
    j = Json_parse_file(arena, job_path, &err);
    if (!j) { fprintf(stderr, "ERROR: %s (%s)\n", job_path, err ? err : "?"); goto out; }
    id = Json_as_string(Json_object_get(j, "id")); out = Json_as_string(Json_object_get(j, "out_dir"));
    surf = Json_as_string(Json_object_get(j, "surface")); bandd = Json_as_string(Json_object_get(j, "band")); ctd = Json_as_string(Json_object_get(j, "ct"));
    jb = Json_object_get(j, "box_zyx"); jr = Json_object_get(j, "rules"); jh = Json_object_get(j, "hide"); ja = Json_object_get(j, "also_box_zyx");
    jz = Json_object_get(j, "slices_z");
    if (!id || !out || !surf || !bandd || !ctd || Json_array_len(jb) != 6) { fprintf(stderr, "ERROR: %s: id, out_dir, surface, band, ct, box_zyx[6]\n", job_path); goto out; }
    for (q = 0; q < 6; q++) vol.box[q] = (long)Json_as_double(Json_array_get(jb, (size_t)q), 0.0);
    for (q = 0; q < 3; q++) {
        vol.n[q] = (vol.box[2 * q + 1] - vol.box[2 * q]) / SCT_N;
        if (vol.n[q] <= 0 || vol.box[2 * q] % SCT_N || vol.box[2 * q + 1] % SCT_N) { fprintf(stderr, "ERROR: box_zyx must be whole cubes\n"); goto out; }
    }
    reach = (int)Json_member_double(j, "reach_cubes", 2.0);
    if (jh && Json_array_len(Json_object_get(jh, "box")) == 4) { have_hide = 1; for (q = 0; q < 4; q++) hide[q] = Json_as_double(Json_array_get(Json_object_get(jh, "box"), (size_t)q), 0.0); }
    if (Json_array_len(ja) == 6) { have_also = 1; for (q = 0; q < 6; q++) abox[q] = (long)Json_as_double(Json_array_get(ja, (size_t)q), 0.0); }
    SheetCutOpts_default(&o);
    sr.pnear = SHEET_CUT_SEED_NEAR; sr.depth = SHEET_CUT_SEED_DEPTH; sr.taper = SHEET_CUT_SEED_TAPER; sr.clear = SHEET_CUT_SEED_CLEAR; sr.close_px = SHEET_CUT_SEED_CLOSE;
    if (jr) {
        const JsonValue *jl = Json_object_get(jr, "blocks");       /* the levels' block sides, e.g. [64, 16, 4] */
        if (jl && (Json_array_len(jl) < 1 || Json_array_len(jl) > SHEET_CUT_MAX_LEVELS)) { fprintf(stderr, "ERROR: \"blocks\" takes 1..%d levels\n", SHEET_CUT_MAX_LEVELS); goto out; }
        if (jl) { o.nlevels = (int)Json_array_len(jl); for (q = 0; q < o.nlevels; q++) o.block[q] = (int)Json_as_double(Json_array_get(jl, (size_t)q), 0.0); }
        o.tiny_a = (int)Json_member_double(jr, "tiny_a", o.tiny_a); o.tiny_b = (int)Json_member_double(jr, "tiny_b", o.tiny_b);
        o.cost_band = (int)Json_member_double(jr, "cost_band", o.cost_band); o.cost_bright = (int)Json_member_double(jr, "cost_bright", o.cost_bright);
        o.cost_dark = (int)Json_member_double(jr, "cost_dark", o.cost_dark);
        o.shell_blocks = (int)Json_member_double(jr, "shell_blocks", o.shell_blocks); o.press_rounds = (int)Json_member_double(jr, "press_rounds", o.press_rounds);
        if (Json_object_get(jr, "ct_bright") && Json_object_get(jr, "ct_dark")) {
            o.ct_bright = (int)Json_member_double(jr, "ct_bright", o.ct_bright); o.ct_dark = (int)Json_member_double(jr, "ct_dark", o.ct_dark); ct_fixed = 1;
        }
        bright_pct = Json_member_double(jr, "ct_bright_pct", bright_pct); dark_pct = Json_member_double(jr, "ct_dark_pct", dark_pct);
        sr.pnear = Json_member_double(jr, "seed_near", sr.pnear); sr.depth = Json_member_double(jr, "seed_depth", sr.depth);
        sr.taper = Json_member_double(jr, "seed_taper", sr.taper); sr.clear = Json_member_double(jr, "seed_clear", sr.clear);
        sr.close_px = Json_member_double(jr, "seed_close", sr.close_px);
    }
    if (!(sr.pnear >= 1.0) || !(sr.depth >= sr.pnear) || !(sr.taper >= 0.0) || !(sr.clear > 0.0 && sr.clear <= 1.0) || !(sr.close_px >= 0.0 && sr.close_px <= 1000.0)) { fprintf(stderr, "ERROR: bad seed rules\n"); goto out; }
    nc = (size_t)(vol.n[0] * vol.n[1] * vol.n[2]);
    vol.band = (uint8_t **)calloc(nc, sizeof *vol.band); vol.ct = (uint8_t **)calloc(nc, sizeof *vol.ct);
    vol.seed_source = (uint8_t **)calloc(nc, sizeof *vol.seed_source); vol.seed_sink = (uint8_t **)calloc(nc, sizeof *vol.seed_sink);
    wall = (uint8_t **)calloc(nc, sizeof *wall); mask = (uint8_t *)calloc(nc, 1);
    if (!vol.band || !vol.ct || !vol.seed_source || !vol.seed_sink || !wall || !mask) goto out;
    ves_mkdir(out);
    /* the trusted sheet */
    snprintf(path, sizeof path, "%s_surface.vmesh", surf);
    if (MeshBin_read_precise_malloc(path, &m) != 0 || (m.uv == NULL && m.uv64 == NULL) || m.nv == 0) { fprintf(stderr, "ERROR: %s\n", path); goto out; }
    snprintf(path, sizeof path, "%s_surface_attr.u8", surf); attr = (uint8_t *)sct_read(path, m.nv);
    normal = (float *)malloc(m.nv * 3 * sizeof *normal); state = (uint8_t *)malloc(m.nv);
    if (!attr || !normal || !state) { fprintf(stderr, "ERROR: %s: attr / memory\n", surf); goto out; }
    /* the cubes that take part */
    if (reach <= 0) memset(mask, 1, nc);
    else {
        uint8_t *holds = (uint8_t *)calloc(nc, 1);
        long cz = 0, cy = 0, cx = 0, dz = 0, dy = 0, dx = 0;
        if (!holds) goto out;
        for (v = 0; v < m.nv; v++) {
            size_t i = 0;
            if (attr[v] != 1 && attr[v] != 3) continue;
            if (sct_locate(&vol, lround(m.verts[3 * v]), lround(m.verts[3 * v + 1]), lround(m.verts[3 * v + 2]), &c, &i) == 0) holds[c] = 1;
        }
        for (cz = 0; cz < vol.n[0]; cz++) for (cy = 0; cy < vol.n[1]; cy++) for (cx = 0; cx < vol.n[2]; cx++) {
            const size_t k = (size_t)((cz * vol.n[1] + cy) * vol.n[2] + cx);
            const long z0 = vol.box[0] + cz * SCT_N, y0 = vol.box[2] + cy * SCT_N, x0 = vol.box[4] + cx * SCT_N;
            if (have_also && z0 < abox[1] && z0 + SCT_N > abox[0] && y0 < abox[3] && y0 + SCT_N > abox[2] && x0 < abox[5] && x0 + SCT_N > abox[4]) mask[k] = 1;
            for (dz = -reach; dz <= reach && !mask[k]; dz++) for (dy = -reach; dy <= reach && !mask[k]; dy++) for (dx = -reach; dx <= reach; dx++) {
                const long zz = cz + dz, yy = cy + dy, xx = cx + dx;
                if (zz < 0 || yy < 0 || xx < 0 || zz >= vol.n[0] || yy >= vol.n[1] || xx >= vol.n[2]) continue;
                if (holds[(size_t)((zz * vol.n[1] + yy) * vol.n[2] + xx)]) { mask[k] = 1; break; }
            }
        }
        free(holds);
    }
    vol.mask = mask;
    for (c = 0; c < nc; c++) in_cubes += mask[c];
    fprintf(stderr, "[sheet_cut] %s: box %ld x %ld x %ld cubes, %zu take part (%.1f G voxels); surface %zu vertices\n", id, vol.n[0], vol.n[1], vol.n[2],
            in_cubes, (double)in_cubes * (double)SCT_N3 / 1e9, m.nv);
    if (sct_seeds(&vol, &m, attr, have_hide ? hide : NULL, &sr, normal, state, wall, &ss) != 0) { fprintf(stderr, "ERROR: the seeds failed (memory)\n"); goto out; }
    fprintf(stderr, "[sheet_cut] seeds: %zu of %zu vertices seed (%zu hidden, %zu without a normal); %.1f M source and %.1f M sink voxels to a depth of "
                    "%.0f vox (%zu seeded both ways and left free; %zu rays stopped short of another part of the sheet) (%.1f s)\n", ss.eligible, ss.vertices,
            ss.hidden, ss.no_normal, (double)ss.source / 1e6, (double)ss.sink / 1e6, sr.depth, ss.both, ss.blocked, ves_clock_sec() - t0);
    /* the band and the CT */
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) reduction(+ : band_loaded, band_absent, ct_loaded, ct_absent, corrupt)
#endif
    for (ci = 0; ci < (long)nc; ci++) {
        const long cz = ci / (vol.n[1] * vol.n[2]), cy = (ci / vol.n[2]) % vol.n[1], cx = ci % vol.n[2];
        char p2[2400];
        int s1 = 0, s2 = 0;
        if (!mask[ci]) continue;
        snprintf(p2, sizeof p2, "%s/cubes_PRED/z%05ld_y%05ld_x%05ld.tif", bandd, vol.box[0] + cz * SCT_N, vol.box[2] + cy * SCT_N, vol.box[4] + cx * SCT_N);
        vol.band[ci] = sct_load_band(p2, &s1);
        snprintf(p2, sizeof p2, "%s/%ld/%ld/%ld", ctd, (vol.box[0] + cz * SCT_N) / SCT_N, (vol.box[2] + cy * SCT_N) / SCT_N, (vol.box[4] + cx * SCT_N) / SCT_N);
        vol.ct[ci] = sct_load_ct(p2, &s2);
        band_loaded += s1 == 0; band_absent += s1 == 1; ct_loaded += s2 == 0; ct_absent += s2 == 1; corrupt += (s1 == 2) + (s2 == 2);
    }
    if (corrupt) { fprintf(stderr, "ERROR: %d corrupt or unreadable band / CT cubes; nothing written\n", corrupt); goto out; }
    fprintf(stderr, "[sheet_cut] band cubes %zu read, %zu absent; CT cubes %zu read, %zu absent (%.1f s)\n", band_loaded, band_absent, ct_loaded, ct_absent,
            ves_clock_sec() - t0);
    if (!ct_fixed) {     /* the ramp's ends: percentiles of the CT over the band's own voxels */
        size_t hist[256], total = 0, acc = 0;
        int b = 0, got_d = 0;
        memset(hist, 0, sizeof hist);
        for (c = 0; c < nc; c++) {
            size_t i = 0;
            if (!vol.band[c] || !vol.ct[c]) continue;
            for (i = 0; i < SCT_N3; i += 3) if (sct_bit(vol.band[c], i)) hist[vol.ct[c][i]]++;
        }
        for (b = 0; b < 256; b++) total += hist[b];
        if (total == 0) { fprintf(stderr, "ERROR: no band voxel with CT in the box\n"); goto out; }
        for (b = 0; b < 256; b++) {
            acc += hist[b];
            if (!got_d && (double)acc >= dark_pct / 100.0 * (double)total) { o.ct_dark = b; got_d = 1; }
            if ((double)acc >= bright_pct / 100.0 * (double)total) { o.ct_bright = b; break; }
        }
        if (o.ct_bright <= o.ct_dark) o.ct_bright = o.ct_dark + 1;
    }
    fprintf(stderr, "[sheet_cut] costs: a face through the band %d; off the band %d at CT %d or brighter .. %d at CT %d or darker\n", o.cost_band,
            o.cost_bright, o.ct_bright, o.cost_dark, o.ct_dark);
    q = SheetCut_run(&vol, &o, &side, &st);
    if (q != 0) { fprintf(stderr, "ERROR: the cut failed (%d)\n", q); goto out; }
    if (SheetCut_layer_band(&vol, side, &o, wall, &layer, &bridge, &nlayer, &nbridge, &dropped) != 0) { fprintf(stderr, "ERROR: the layer failed (memory)\n"); goto out; }
    fprintf(stderr, "[sheet_cut] the layer: %zu voxels, %zu of them (%.1f%%) through holes of its band where the CT shows papyrus; %zu more dropped "
                    "(islands that do not hang together with the sheet)\n", nlayer, nbridge, nlayer ? 100.0 * (double)nbridge / (double)nlayer : 0.0, dropped);
    sct_score(&vol, side, &m, normal, state, 2, 1, &sc_hidden);
    sct_score(&vol, side, &m, normal, state, 1, 7, &sc_seed);
    if (sc_hidden.n)
        fprintf(stderr, "[sheet_cut] CONTROL: %zu hidden vertices: the cut within 1.5 vox of %.2f%%, within 2.5 vox of %.2f%%, beyond %.2f%%, no crossing "
                        "%.2f%%; |offset| p50 %.2f p90 %.2f p99 %.2f max %.2f vox\n", sc_hidden.n, 100.0 * (double)sc_hidden.within15 / (double)sc_hidden.n,
                100.0 * (double)sc_hidden.within25 / (double)sc_hidden.n, 100.0 * (double)sc_hidden.beyond25 / (double)sc_hidden.n,
                100.0 * (double)sc_hidden.none / (double)sc_hidden.n, sc_hidden.p50, sc_hidden.p90, sc_hidden.p99, sc_hidden.max);
    if (sc_seed.n)
        fprintf(stderr, "[sheet_cut] the trusted sheet itself (%zu vertices sampled): the cut within 1.5 vox of %.2f%%, beyond 2.5 vox %.3f%%, no crossing %.3f%%\n",
                sc_seed.n, 100.0 * (double)sc_seed.within15 / (double)sc_seed.n, 100.0 * (double)sc_seed.beyond25 / (double)sc_seed.n,
                100.0 * (double)sc_seed.none / (double)sc_seed.n);
    /* the layer's band, in pred_ridge's layout */
    snprintf(path, sizeof path, "%s/%s", out, id); ves_mkdir(path);
    snprintf(path, sizeof path, "%s/%s/cubes_PRED", out, id); ves_mkdir(path);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) reduction(+ : written, corrupt)
#endif
    for (ci = 0; ci < (long)nc; ci++) {
        const long cz = ci / (vol.n[1] * vol.n[2]), cy = (ci / vol.n[2]) % vol.n[1], cx = ci % vol.n[2];
        char p2[2400];
        uint8_t *bytes = NULL;
        size_t i = 0;
        if (!layer[ci]) continue;
        bytes = (uint8_t *)malloc(SCT_N3);
        if (!bytes) { corrupt++; continue; }
        for (i = 0; i < SCT_N3; i++) bytes[i] = sct_bit(layer[ci], i) ? 255 : 0;
        snprintf(p2, sizeof p2, "%s/%s/cubes_PRED/z%05ld_y%05ld_x%05ld.tif", out, id, vol.box[0] + cz * SCT_N, vol.box[2] + cy * SCT_N, vol.box[4] + cx * SCT_N);
        if (TiffIO_save_deflate(p2, bytes, SCT_N, SCT_N, SCT_N) != 0) corrupt++; else written++;
        free(bytes);
    }
    if (corrupt) { fprintf(stderr, "ERROR: %d layer cubes could not be written\n", corrupt); goto out; }
    snprintf(path, sizeof path, "%s/%s_bridge", out, id); ves_mkdir(path);          /* the voxels through band holes, apart (provenance) */
    snprintf(path, sizeof path, "%s/%s_bridge/cubes_PRED", out, id); ves_mkdir(path);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) reduction(+ : corrupt)
#endif
    for (ci = 0; ci < (long)nc; ci++) {
        const long cz = ci / (vol.n[1] * vol.n[2]), cy = (ci / vol.n[2]) % vol.n[1], cx = ci % vol.n[2];
        char p2[2400];
        uint8_t *bytes = NULL;
        size_t i = 0;
        if (!bridge[ci]) continue;
        bytes = (uint8_t *)malloc(SCT_N3);
        if (!bytes) { corrupt++; continue; }
        for (i = 0; i < SCT_N3; i++) bytes[i] = sct_bit(bridge[ci], i) ? 255 : 0;
        snprintf(p2, sizeof p2, "%s/%s_bridge/cubes_PRED/z%05ld_y%05ld_x%05ld.tif", out, id, vol.box[0] + cz * SCT_N, vol.box[2] + cy * SCT_N, vol.box[4] + cx * SCT_N);
        if (TiffIO_save_deflate(p2, bytes, SCT_N, SCT_N, SCT_N) != 0) corrupt++;
        free(bytes);
    }
    if (corrupt) { fprintf(stderr, "ERROR: %d bridge cubes could not be written\n", corrupt); goto out; }
    if (Json_as_bool(Json_object_get(j, "side_dump"), 0)) {
        FILE *f = NULL;
        uint8_t *zero = (uint8_t *)calloc(SCT_N3 / 8, 1);
        snprintf(path, sizeof path, "%s/%s_side.bits", out, id);
        f = fopen(path, "wb");
        if (!f || !zero) { fprintf(stderr, "ERROR: %s\n", path); if (f) fclose(f); free(zero); goto out; }
        for (c = 0; c < nc; c++) if (fwrite(side[c] ? side[c] : zero, 1, SCT_N3 / 8, f) != SCT_N3 / 8) { fclose(f); free(zero); goto out; }
        free(zero);
        if (fclose(f) != 0) goto out;
    }
    for (v = 0; v < Json_array_len(jz); v++) {
        const long z = (long)Json_as_double(Json_array_get(jz, v), 0.0);
        if (z < vol.box[0] || z >= vol.box[1]) continue;
        snprintf(path, sizeof path, "%s/%s_z%05ld.png", out, id, z);
        sct_slice(&vol, side, layer, bridge, wall, z, path);
    }
    snprintf(path, sizeof path, "%s/%s_report.json", out, id);
    {
        FILE *f = fopen(path, "wb");
        if (!f) { fprintf(stderr, "ERROR: %s\n", path); goto out; }
        fprintf(f, "{\n \"schema\": \"sheet-cut-v1\",\n \"id\": "); sct_jstr(f, id);
        fprintf(f, ",\n \"surface\": "); sct_jstr(f, surf);
        fprintf(f, ",\n \"band\": "); sct_jstr(f, bandd);
        fprintf(f, ",\n \"ct\": "); sct_jstr(f, ctd);
        fprintf(f, ",\n \"status\": \"candidate\",\n \"box_zyx\": [%ld, %ld, %ld, %ld, %ld, %ld],\n \"cubes\": {\"box\": %zu, \"take_part\": %zu, \"reach_cubes\": %d, "
                   "\"band_read\": %zu, \"band_absent\": %zu, \"ct_read\": %zu, \"ct_absent\": %zu},\n", vol.box[0], vol.box[1], vol.box[2], vol.box[3], vol.box[4],
                vol.box[5], nc, in_cubes, reach, band_loaded, band_absent, ct_loaded, ct_absent);
        if (have_hide) fprintf(f, " \"hide\": {\"box\": [%.3f, %.3f, %.3f, %.3f]},\n", hide[0], hide[1], hide[2], hide[3]);
        fprintf(f, " \"rules\": {\"blocks\": [");
        for (q = 0; q < o.nlevels; q++) fprintf(f, "%s%d", q ? ", " : "", o.block[q]);
        fprintf(f, "], \"tiny_a\": %d, \"tiny_b\": %d, \"cost_band\": %d, \"cost_bright\": %d, \"cost_dark\": %d, "
                   "\"ct_bright\": %d, \"ct_dark\": %d, \"ct_measured\": %s, \"ct_bright_pct\": %.1f, \"ct_dark_pct\": %.1f, \"shell_blocks\": %d, "
                   "\"press_rounds\": %d, \"seed_near\": %.2f, \"seed_depth\": %.2f, \"seed_taper\": %.3f, \"seed_clear\": %.3f, \"seed_close\": %.1f},\n",
                o.tiny_a, o.tiny_b, o.cost_band, o.cost_bright, o.cost_dark, o.ct_bright, o.ct_dark, ct_fixed ? "false" : "true", bright_pct, dark_pct,
                o.shell_blocks, o.press_rounds, sr.pnear, sr.depth, sr.taper, sr.clear, sr.close_px);
        fprintf(f, " \"seeds\": {\"vertices\": %zu, \"seeding\": %zu, \"hidden\": %zu, \"no_normal\": %zu, \"source_voxels\": %zu, \"sink_voxels\": %zu, "
                   "\"both_left_free\": %zu, \"sheet_voxels\": %zu, \"rays_stopped_short\": %zu},\n", ss.vertices, ss.eligible, ss.hidden, ss.no_normal, ss.source,
                ss.sink, ss.both, ss.wall, ss.blocked);
        fprintf(f, " \"levels\": [\n");
        for (q = 0; q < st.nlevels; q++)
            fprintf(f, "  {\"block\": %d, \"rounds\": %d, \"shell_blocks\": %zu, \"press_faces\": %zu, \"cubes\": %zu, \"pieces\": %zu, \"pairs\": %zu, "
                       "\"source_pieces\": %zu, \"sink_pieces\": %zu, \"both\": %zu, \"flow\": %lld, \"phases\": %d, \"seconds\": %.1f, \"faces\": %zu, "
                       "\"faces_band\": %zu, \"cost\": %lld}%s\n", o.block[q], st.rounds[q], st.shell_blocks[q], st.press_faces[q], st.level[q].cubes,
                    st.level[q].nodes, st.level[q].edges, st.level[q].hard_source, st.level[q].hard_sink, st.level[q].hard_both, (long long)st.level[q].flow,
                    st.level[q].phases, st.level[q].seconds, st.level_faces[q], st.level_faces_band[q], (long long)st.level_cost[q], q + 1 < st.nlevels ? "," : "");
        fprintf(f, " ],\n");
        fprintf(f, " \"surface_cut\": {\"faces\": %zu, \"faces_band\": %zu, \"faces_dark_gap\": %zu, \"cost\": %lld},\n", st.faces, st.faces_band, st.faces_dark,
                (long long)st.cost);
        fprintf(f, " \"layer\": {\"voxels\": %zu, \"through_band_holes\": %zu, \"island_voxels_dropped\": %zu, \"cubes_written\": %zu, \"dir\": ", nlayer, nbridge, dropped, written);
        snprintf(path, sizeof path, "%s/%s", out, id); sct_jstr(f, path);
        fprintf(f, "},\n");
        sct_score_print(f, "control_hidden", &sc_hidden); fprintf(f, ",\n");
        sct_score_print(f, "trusted_sheet", &sc_seed);
        fprintf(f, ",\n \"seconds\": %.1f\n}\n", ves_clock_sec() - t0);
        if (fclose(f) != 0) goto out;
    }
    {
        size_t pressing = 0;
        for (q = 0; q < st.nlevels; q++) pressing += st.press_faces[q];
        fprintf(stderr, "[sheet_cut] SUMMARY %s: surface %zu faces (%.1f%% through the band, %.2f%% across dark gap); layer band %zu voxels in %zu cubes; "
                        "%zu faces left on a shell's rim (%.1f s)\n", id, st.faces, st.faces ? 100.0 * (double)st.faces_band / (double)st.faces : 0.0,
                st.faces ? 100.0 * (double)st.faces_dark / (double)st.faces : 0.0, nlayer, written, pressing, ves_clock_sec() - t0);
        rc = pressing ? 1 : 0;       /* a cut still pressing on a shell is unfinished */
        if (pressing) fprintf(stderr, "ERROR: a level's cut still lies on its shell's rim after its last round: unfinished\n");
    }
out:
    if (side) SheetCut_free(&vol, side);
    if (layer) SheetCut_free(&vol, layer);
    if (bridge) SheetCut_free(&vol, bridge);
    if (wall) { for (c = 0; c < nc; c++) free(wall[c]); free(wall); }
    if (vol.band) { for (c = 0; c < nc; c++) free(vol.band[c]); free(vol.band); }
    if (vol.ct) { for (c = 0; c < nc; c++) free(vol.ct[c]); free(vol.ct); }
    if (vol.seed_source) { for (c = 0; c < nc; c++) free(vol.seed_source[c]); free(vol.seed_source); }
    if (vol.seed_sink) { for (c = 0; c < nc; c++) free(vol.seed_sink[c]); free(vol.seed_sink); }
    if (m.verts) MeshBin_dispose(&m);
    free(attr); free(state); free(normal); free(mask);
    Arena_dispose(&arena);
    return rc;
}

/* the cubes as the tool reads and writes them: a patterned band cube written deflated reads back bit for bit, a short CT
 * chunk is refused and an absent one reads as absent */
static int sct_selftest_io(void)
{
    char dir[1024], path[1400];
    uint8_t *v = (uint8_t *)malloc(SCT_N3), *bits = NULL, *ct = NULL;
    size_t i = 0, bad = 0;
    int status = 0, fails = 0;
    FILE *f = NULL;
    if (!v || ves_selftest_dir(dir, sizeof dir, "sheet_cut") != 0) { free(v); fprintf(stderr, "[sheet_cut] selftest: cubes: no memory or scratch dir\n"); return 1; }
    for (i = 0; i < SCT_N3; i++) v[i] = (uint8_t)((i * 2654435761u >> 7) % 5 == 0 ? 255 : 0);
    snprintf(path, sizeof path, "%s/band.tif", dir);
    if (TiffIO_save_deflate(path, v, SCT_N, SCT_N, SCT_N) != 0) fails++;
    bits = sct_load_band(path, &status);
    if (!bits || status != 0) fails++;
    else for (i = 0; i < SCT_N3; i++) bad += (size_t)(sct_bit(bits, i) != (v[i] != 0));
    free(bits);
    snprintf(path, sizeof path, "%s/none.tif", dir);
    if (sct_load_band(path, &status) != NULL || status != 1) fails++;
    snprintf(path, sizeof path, "%s/ct_ok", dir);
    f = fopen(path, "wb");
    if (!f || fwrite(v, 1, SCT_N3, f) != SCT_N3) fails++;
    if (f) fclose(f);
    ct = sct_load_ct(path, &status);
    if (!ct || status != 0 || memcmp(ct, v, SCT_N3) != 0) fails++;
    free(ct);
    snprintf(path, sizeof path, "%s/ct_short", dir);
    f = fopen(path, "wb");
    if (!f || fwrite(v, 1, 1000, f) != 1000) fails++;
    if (f) fclose(f);
    if (sct_load_ct(path, &status) != NULL || status != 2) fails++;
    snprintf(path, sizeof path, "%s/ct_none", dir);
    if (sct_load_ct(path, &status) != NULL || status != 1) fails++;
    free(v);
    if (fails || bad) { fprintf(stderr, "[sheet_cut] selftest: cubes: %zu wrong bits, %d failures (scratch kept: %s)\n", bad, fails, dir); return 1; }
    ves_selftest_clean(dir);
    fprintf(stderr, "[sheet_cut] selftest: cubes ok (a deflated band cube reads back as bits; a short CT chunk is refused; absent reads absent)\n");
    return 0;
}

int main(int argc, char **argv)
{
    if (argc == 2 && strcmp(argv[1], "--selftest") == 0) {
        const int lib = SheetCut_selftest(), io = sct_selftest_io();
        return lib == 0 && io == 0 ? 0 : 3;
    }
    if (argc != 2) { fprintf(stderr, "usage: sheet_cut <job.json> | --selftest\n"); return 2; }
    return sct_run(argv[1]);
}
