/*
 * pred_fold.c -- bridge the open ends of F0 sheet bands by tangent extension (the user's rule, 2026-10-14).
 *
 *   pred_fold <f0_dir> <out_dir> [options]
 *   pred_fold --selftest
 *
 * Where a sheet folds sharply (a lens corner, a crushed wrap's crease) or is cut by a compressed mass, the F0 mask
 * ends on both sides of the fold or gap, the mesher produces two charts, and nothing relates them (PHerc0211
 * candidate 5's right corner, z 8640 y 4216 x 4204: cand5's band and the band beside it both end at the tip of the
 * lens, converging at 8-12 degrees, with papyrus between and beyond them). In an xy slice the band ends are the
 * endpoints of the mask's skeleton. Extending each end along its own tangent, the extensions of a folded pair
 * CONVERGE and cross a short way beyond both ends (the apex of the wedge); the extensions of a cut sheet FACE each
 * other on one line; the ends of two merely adjacent sheets stay PARALLEL. This tool finds the band ends of every
 * xy slice of a cube (with a halo of its neighbours), pairs ends whose extensions cross within `reach` voxels of
 * both ends (a fold), face each other within `lateral` voxels of one line (a gap), or sit side by side within
 * `adjacent` voxels (a pressed fold whose apex lies between the ends), links the pairs across slices into tracks,
 * keeps the tracks measured in at least `zmin` slices (the tangential evidence of the neighbouring slices), and
 * paints each track's connection -- end, crossing, end for a fold; end to end otherwise -- `width` voxels thick
 * into the mask over the track's z range, interpolating across slices the track skipped. Nothing is erased; lone
 * ends and parallel pairs are left alone. The mesher then meshes the bridged mask as it would any other.
 *
 * Reads  <f0_dir>/cubes_PRED/<id>.tif      (uint8 0/255 mask, 128 pages of 128x128) for the cubes of present.json
 *                                          and their 26 neighbours; a cube without a mask file is thresholded from
 *        <f0_dir>/probability/<id>.tif     (float16, as the frozen F0 inference writes it) at `threshold`;
 *        <f0_dir>/manifest.json            (copied when present).
 * Writes <out_dir>/cubes_PRED/<id>.tif, present.json, manifest.json, fold_receipt.json and fold_bridges.csv (one
 *        row per track: cube, track, kind, z range, measured slices, the two ends and the crossing of the track's
 *        middle slice, painted voxels).
 * Each cube is processed in a padded volume (`halo` voxels of its neighbours on every side) so a bridge near a cube
 * face is seen the same way from both cubes.
 *
 * The four connections, tried in this order for two ends within `gap` of each other: FOLD, the outward tangents
 * converge and cross within `reach` of both ends (end, crossing, end); REACH, one end's tangent ray passes within
 * `reach_lateral` of the other end, which lies ahead of it (end to end: the sheet runs on into the other's end);
 * ADJACENT, the ends sit side by side within `adjacent` (a pressed fold whose apex lies between them); GAP, the
 * tangents face each other along one line within `lateral`. Every connection must run clear of existing sheet (at
 * most a fifth of its length on the mask), so nothing is ever drawn through another band.
 *
 * Options: --threshold F (0.35)  --reach F (20)  --reach-lateral F (7)  --gap F (24)  --adjacent F (8)  --lateral F (3)
 *          --width F (3)  --tail N (12)  --zmin N (6)  --zgap N (12)  --halo N (32)  --threads N
 *          --ledger-only (the bridge ledger and the receipt only; no cubes written: the assembler's evidence run)
 * Exit: 0 ok, 1 IO error, 2 usage error, 3 selftest failure.
 */
#include "../common/ves_platform.h"

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <tiffio.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "../common/arena.h"
#include "../common/tiff_io.h"

#define PF_CUBE 128
#define PF_ID_LEN 20                  /* z#####_y#####_x##### */
#define PF_CACHE_SLOTS 64             /* decoded uint8 cubes kept per thread (2 MB each) */
#define PF_MAX_ENDS 4096              /* skeleton endpoints per slice */
#define PF_MAX_PATH 64                /* skeleton pixels walked for a tangent */
#define PF_LINK_VOX 4.0               /* a pair links to a track whose ends lie within this, slice to slice */
#define PF_FOLD_MAX_ANGLE 40.0        /* degrees between the outward tangents of a fold's two ends */
#define PF_GAP_MIN_ANGLE 140.0        /* degrees between the outward tangents of a cut sheet's two ends */

typedef struct PfOpts {
    double threshold, reach, reach_lateral, gap, adjacent, lateral, width;
    int tail, zmin, zgap, halo, threads, ledger_only;   /* ledger_only: write fold_bridges.csv and the receipt, no cubes */
} PfOpts;

typedef struct PfCube { char id[PF_ID_LEN + 1]; int oz, oy, ox; } PfCube;

/* one band end in one slice: position (pixel centre), outward unit tangent (padded-volume coordinates) and the
 * skeleton pixels walked behind it (two ends sharing a pixel are prongs of ONE band end, never a pair) */
typedef struct PfEnd { double y, x, uy, ux; int used, n_path; int py[PF_MAX_PATH], px[PF_MAX_PATH]; } PfEnd;

/* one measured connection in one slice: a polyline of 2 or 3 vertices (end a, [crossing,] end b) */
typedef struct PfPair { int z, kind, nv, ia, ib; double v[3][2]; double len; } PfPair;

enum { PF_KIND_FOLD = 1, PF_KIND_GAP = 2, PF_KIND_ADJACENT = 3, PF_KIND_REACH = 4 };

typedef struct PfTrack { PfPair *items; int n, cap; int z0, z1; size_t painted; } PfTrack;

/* ---- float16 (pred_dip's loader) ---------------------------------------------------------------------------- */

static float pf_half_to_float(uint16_t h)
{
    uint32_t sign = (uint32_t)(h >> 15) << 31, exp = (h >> 10) & 0x1f, man = h & 0x3ff, bits = 0;
    if (exp == 0) {
        if (man == 0) bits = sign;
        else { int e = -1; do { e++; man <<= 1; } while ((man & 0x400) == 0); bits = sign | ((uint32_t)(127 - 15 - e) << 23) | ((man & 0x3ff) << 13); }
    } else if (exp == 31) bits = sign | 0x7f800000u | (man << 13);
    else bits = sign | ((exp + 127 - 15) << 23) | (man << 13);
    float f = 0.0f; memcpy(&f, &bits, sizeof f);
    return f;
}

/* a float16 multi-page TIFF thresholded to a 0/1 mask of PF_CUBE^3; 0 ok */
static int pf_load_half_mask(const char *path, double threshold, uint8_t *mask)
{
    TIFF *tif = TIFFOpen(path, "rb");
    if (!tif) return -1;
    uint16_t *row = (uint16_t *)malloc((size_t)PF_CUBE * sizeof(uint16_t));
    if (!row) { TIFFClose(tif); return -1; }
    int page = 0, rc = 0;
    do {
        uint32_t w = 0, h = 0; uint16_t bps = 0, fmt = 0;
        TIFFGetField(tif, TIFFTAG_IMAGEWIDTH, &w); TIFFGetField(tif, TIFFTAG_IMAGELENGTH, &h);
        TIFFGetField(tif, TIFFTAG_BITSPERSAMPLE, &bps); TIFFGetFieldDefaulted(tif, TIFFTAG_SAMPLEFORMAT, &fmt);
        if (w != PF_CUBE || h != PF_CUBE || bps != 16 || fmt != SAMPLEFORMAT_IEEEFP || page >= PF_CUBE) { rc = -1; break; }
        for (uint32_t y = 0; y < h && rc == 0; y++) {
            if (TIFFReadScanline(tif, row, y, 0) < 0) { rc = -1; break; }
            uint8_t *dst = mask + ((size_t)page * PF_CUBE + y) * PF_CUBE;
            for (uint32_t x = 0; x < w; x++) dst[x] = (uint8_t)(pf_half_to_float(row[x]) >= (float)threshold ? 1 : 0);
        }
        page++;
    } while (rc == 0 && TIFFReadDirectory(tif));
    free(row); TIFFClose(tif);
    return rc == 0 && page == PF_CUBE ? 0 : -1;
}

/* ---- the grid --------------------------------------------------------------------------------------------- */

static int pf_parse_id(const char *id, int *oz, int *oy, int *ox)
{
    return strlen(id) == PF_ID_LEN && sscanf(id, "z%5d_y%5d_x%5d", oz, oy, ox) == 3 ? 0 : -1;
}

/* the quoted cube ids of present.json (a JSON list of strings), in file order */
static int pf_read_present(Arena_T arena, const char *path, PfCube **out, size_t *n_out)
{
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    fseek(f, 0, SEEK_END); long len = ftell(f); fseek(f, 0, SEEK_SET);
    if (len <= 0) { fclose(f); return -1; }
    char *text = (char *)ARENA_ALLOC(arena, (size_t)len + 1);
    if (fread(text, 1, (size_t)len, f) != (size_t)len) { fclose(f); return -1; }
    fclose(f); text[len] = 0;
    size_t cap = 64, n = 0;
    PfCube *list = (PfCube *)ARENA_ALLOC(arena, cap * sizeof(PfCube));
    for (char *p = text; (p = strchr(p, '"')) != NULL;) {
        char *q = strchr(p + 1, '"');
        if (!q) break;
        if (q - p - 1 == PF_ID_LEN) {
            PfCube cb; memcpy(cb.id, p + 1, PF_ID_LEN); cb.id[PF_ID_LEN] = 0;
            if (pf_parse_id(cb.id, &cb.oz, &cb.oy, &cb.ox) == 0) {
                if (n == cap) { PfCube *grown = (PfCube *)ARENA_ALLOC(arena, cap * 2 * sizeof(PfCube)); memcpy(grown, list, n * sizeof(PfCube)); list = grown; cap *= 2; }
                list[n++] = cb;
            }
        }
        p = q + 1;
    }
    *out = list; *n_out = n;
    return n ? 0 : -1;
}

typedef struct PfSlot { char id[PF_ID_LEN + 1]; uint8_t *vol; int ok; } PfSlot;
typedef struct PfCache { PfSlot slot[PF_CACHE_SLOTS]; size_t next, loads; const char *dir; double threshold; Arena_T arena; size_t from_mask, from_prob; } PfCache;

/* the 0/1 mask of cube `id` (NULL when neither a mask nor a probability cube exists); round-robin slots. The slots'
 * memory lives in the cache arena, which is renewed (every slot forgotten) once PF_CACHE_SLOTS loads have gone into
 * it, so the cache never holds more than two rotations of cubes (pred_dip's cache, renewed only when a cube's
 * loads happened to end a rotation exactly, grew without bound on a 9,000-cube grid: 2026-10-15). */
static const uint8_t *pf_cache_get(PfCache *c, const char *id)
{
    for (size_t i = 0; i < PF_CACHE_SLOTS; i++) if (c->slot[i].id[0] && strcmp(c->slot[i].id, id) == 0) return c->slot[i].ok ? c->slot[i].vol : NULL;
    if (c->loads >= PF_CACHE_SLOTS) {
        Arena_dispose(&c->arena); c->arena = Arena_new();
        memset(c->slot, 0, sizeof c->slot); c->next = 0; c->loads = 0;
    }
    c->loads++;
    PfSlot *s = &c->slot[c->next]; c->next = (c->next + 1) % PF_CACHE_SLOTS;
    memcpy(s->id, id, PF_ID_LEN + 1); s->vol = NULL; s->ok = 0;
    char path[2048]; snprintf(path, sizeof path, "%s/cubes_PRED/%s.tif", c->dir, id);
    uint8_t *vol = NULL; int D = 0, H = 0, W = 0;
    if (TiffIO_load(c->arena, path, &vol, &D, &H, &W) == 0 && D == PF_CUBE && H == PF_CUBE && W == PF_CUBE) {
        size_t n = (size_t)PF_CUBE * PF_CUBE * PF_CUBE;
        for (size_t i = 0; i < n; i++) vol[i] = (uint8_t)(vol[i] ? 1 : 0);
        s->vol = vol; s->ok = 1; c->from_mask++;
        return vol;
    }
    snprintf(path, sizeof path, "%s/probability/%s.tif", c->dir, id);
    uint8_t *m = (uint8_t *)ARENA_ALLOC(c->arena, (size_t)PF_CUBE * PF_CUBE * PF_CUBE);
    if (pf_load_half_mask(path, c->threshold, m) == 0) { s->vol = m; s->ok = 1; c->from_prob++; return m; }
    return NULL;
}

/* the padded volume of cube (oz, oy, ox): the cube in the middle, its neighbours' slabs around it, zeros where none;
 * `known` marks the voxels a cube was loaded for (a band ending at unknown data is cut, not ended) */
static void pf_assemble(PfCache *cache, int oz, int oy, int ox, int halo, uint8_t *padded, uint8_t *known)
{
    int N = PF_CUBE + 2 * halo;
    memset(padded, 0, (size_t)N * (size_t)N * (size_t)N);
    memset(known, 0, (size_t)N * (size_t)N * (size_t)N);
    for (int dz = -1; dz <= 1; dz++) for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) {
        char id[PF_ID_LEN + 1];
        int nz = oz + dz * PF_CUBE, ny = oy + dy * PF_CUBE, nx = ox + dx * PF_CUBE;
        if (nz < 0 || ny < 0 || nx < 0) continue;
        snprintf(id, sizeof id, "z%05d_y%05d_x%05d", nz, ny, nx);
        const uint8_t *v = pf_cache_get(cache, id);
        if (!v) continue;
        int z0 = dz < 0 ? PF_CUBE - halo : 0, z1 = dz > 0 ? halo : PF_CUBE;
        int y0 = dy < 0 ? PF_CUBE - halo : 0, y1 = dy > 0 ? halo : PF_CUBE;
        int x0 = dx < 0 ? PF_CUBE - halo : 0, x1 = dx > 0 ? halo : PF_CUBE;
        for (int z = z0; z < z1; z++) for (int y = y0; y < y1; y++) {
            int pz = z + dz * PF_CUBE + halo, py = y + dy * PF_CUBE + halo, px0 = x0 + dx * PF_CUBE + halo;
            size_t at = ((size_t)pz * (size_t)N + (size_t)py) * (size_t)N + (size_t)px0;
            memcpy(padded + at, v + ((size_t)z * PF_CUBE + (size_t)y) * PF_CUBE + (size_t)x0, (size_t)(x1 - x0));
            memset(known + at, 1, (size_t)(x1 - x0));
        }
    }
}

/* ---- one slice: skeleton, ends, tangents --------------------------------------------------------------------- */

/* Zhang-Suen thinning of a 0/1 image in place; `tmp` is a scratch image of the same size */
static void pf_thin(uint8_t *img, int H, int W, uint8_t *tmp)
{
    int changed = 1;
    while (changed) {
        changed = 0;
        for (int pass = 0; pass < 2; pass++) {
            memset(tmp, 0, (size_t)H * (size_t)W);
            for (int y = 1; y < H - 1; y++) for (int x = 1; x < W - 1; x++) {
                const uint8_t *p = img + (size_t)y * (size_t)W + (size_t)x;
                if (!*p) continue;
                int p2 = p[-W], p3 = p[-W + 1], p4 = p[1], p5 = p[W + 1], p6 = p[W], p7 = p[W - 1], p8 = p[-1], p9 = p[-W - 1];
                int b = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9;
                if (b < 2 || b > 6) continue;
                int a = (p2 == 0 && p3 == 1) + (p3 == 0 && p4 == 1) + (p4 == 0 && p5 == 1) + (p5 == 0 && p6 == 1)
                      + (p6 == 0 && p7 == 1) + (p7 == 0 && p8 == 1) + (p8 == 0 && p9 == 1) + (p9 == 0 && p2 == 1);
                if (a != 1) continue;
                if (pass == 0 ? (p2 * p4 * p6 != 0 || p4 * p6 * p8 != 0) : (p2 * p4 * p8 != 0 || p2 * p6 * p8 != 0)) continue;
                tmp[(size_t)y * (size_t)W + (size_t)x] = 1;
            }
            for (size_t i = 0; i < (size_t)H * (size_t)W; i++) if (tmp[i]) { img[i] = 0; changed = 1; }
        }
    }
}

static inline int pf_nb8(const uint8_t *sk, int W, int y, int x)
{
    const uint8_t *p = sk + (size_t)y * (size_t)W + (size_t)x;
    return p[-W - 1] + p[-W] + p[-W + 1] + p[-1] + p[1] + p[W - 1] + p[W] + p[W + 1];
}

/* the outward unit tangent at a skeleton endpoint: the principal direction of the last `tail` skeleton pixels
 * walked back from the end (through junctions along the straightest continuation), oriented from their centroid
 * toward the end; 0 when the branch is shorter than 5 pixels. The walked pixels are returned in py/px. */
static int pf_tangent(const uint8_t *sk, int W, int ey, int ex, int tail, double *uy, double *ux, int *py, int *px, int *n_out)
{
    int n = 0;
    if (tail > PF_MAX_PATH) tail = PF_MAX_PATH;
    py[n] = ey; px[n] = ex; n++;
    int cy = ey, cx = ex, sy = 0, sx = 0;          /* (sy, sx) = the last step, for the straightest continuation */
    while (n < tail) {
        int ny = -1, nx = -1; double best = -1e9;
        for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) {
            if (dy == 0 && dx == 0) continue;
            int qy = cy + dy, qx = cx + dx;
            if (!sk[(size_t)qy * (size_t)W + (size_t)qx]) continue;
            int seen = 0;
            for (int k = 0; k < n; k++) if (py[k] == qy && px[k] == qx) { seen = 1; break; }
            if (seen) continue;
            double score = (sy == 0 && sx == 0) ? 0.0 : (double)(dy * sy + dx * sx) / sqrt((double)(dy * dy + dx * dx)) / sqrt((double)(sy * sy + sx * sx));
            if (score > best) { best = score; ny = qy; nx = qx; }
        }
        if (ny < 0) break;
        sy = ny - cy; sx = nx - cx;
        py[n] = ny; px[n] = nx; n++; cy = ny; cx = nx;
    }
    *n_out = n;
    if (n < 5) return 0;
    double my = 0.0, mx = 0.0;
    for (int k = 0; k < n; k++) { my += py[k]; mx += px[k]; }
    my /= n; mx /= n;
    double syy = 0.0, sxx = 0.0, sxy = 0.0;
    for (int k = 0; k < n; k++) { double dy = py[k] - my, dx = px[k] - mx; syy += dy * dy; sxx += dx * dx; sxy += dx * dy; }
    /* principal eigenvector of [[syy, sxy], [sxy, sxx]] */
    double tr = syy + sxx, det = syy * sxx - sxy * sxy, disc = sqrt(fmax(0.0, tr * tr / 4.0 - det));
    double l1 = tr / 2.0 + disc, vy = 0.0, vx = 0.0;
    if (fabs(sxy) > 1e-9) { vy = l1 - sxx; vx = sxy; }
    else if (syy >= sxx) { vy = 1.0; vx = 0.0; }
    else { vy = 0.0; vx = 1.0; }
    double nv = sqrt(vy * vy + vx * vx);
    if (nv < 1e-9) return 0;
    vy /= nv; vx /= nv;
    if (vy * (ey - my) + vx * (ex - mx) < 0.0) { vy = -vy; vx = -vx; }
    *uy = vy; *ux = vx;
    return 1;
}

/* 1 when any voxel within `r` of (y, x) is unknown (no cube loaded there): a band ending there is cut by the data */
static int pf_near_unknown(const uint8_t *known, int H, int W, int y, int x, int r)
{
    if (!known) return 0;
    for (int yy = y - r; yy <= y + r; yy++) for (int xx = x - r; xx <= x + r; xx++) {
        if (yy < 0 || yy >= H || xx < 0 || xx >= W) return 1;
        if (!known[(size_t)yy * (size_t)W + (size_t)xx]) return 1;
    }
    return 0;
}

/* the band ends of one 0/1 slice (modified: thinned); ends within `margin` of the slice edge or of unknown data
 * (`known` may be NULL: everything known) are skipped */
static int pf_slice_ends(uint8_t *img, const uint8_t *known, int H, int W, uint8_t *tmp, int tail, int margin, PfEnd *ends, int max_ends)
{
    pf_thin(img, H, W, tmp);
    int n = 0;
    for (int y = margin; y < H - margin && n < max_ends; y++) for (int x = margin; x < W - margin && n < max_ends; x++) {
        if (!img[(size_t)y * (size_t)W + (size_t)x] || pf_nb8(img, W, y, x) != 1) continue;
        if (pf_near_unknown(known, H, W, y, x, margin)) continue;
        double uy = 0.0, ux = 0.0; int n_path = 0;
        if (!pf_tangent(img, W, y, x, tail, &uy, &ux, ends[n].py, ends[n].px, &n_path)) continue;
        ends[n].y = y + 0.5; ends[n].x = x + 0.5; ends[n].uy = uy; ends[n].ux = ux; ends[n].used = 0; ends[n].n_path = n_path; n++;
    }
    return n;
}

/* two ends whose walked skeleton pixels meet are prongs of one blunt band end */
static int pf_same_branch(const PfEnd *a, const PfEnd *b)
{
    for (int i = 0; i < a->n_path; i++) for (int j = 0; j < b->n_path; j++) if (a->py[i] == b->py[j] && a->px[i] == b->px[j]) return 1;
    return 0;
}

/* rays p + s u and q + t w (2-D): the parameters of their crossing; 0 when parallel */
static int pf_cross(const PfEnd *a, const PfEnd *b, double *s, double *t)
{
    double den = a->uy * b->ux - a->ux * b->uy;
    if (fabs(den) < 1e-9) return 0;
    double dy = b->y - a->y, dx = b->x - a->x;
    *s = (dy * b->ux - dx * b->uy) / den;
    *t = (dy * a->ux - dx * a->uy) / den;
    return 1;
}

/* a connection may not run through or onto existing sheet (the user, 2026-10-15, on the prototype's figure: "if the
 * intersection intersects another fiber, or a tangent extension crosses a fiber, we reject it"): NO sample along the
 * polyline, the crossing point included, may lie on the mask; only the first and last 2.5 vox are exempt (the
 * skeleton end sits 1-2 vox inside its own band) */
static int pf_path_clear(const uint8_t *mask, int N, const double v[3][2], int nv)
{
    double total = 0.0;
    for (int k = 0; k + 1 < nv; k++) total += sqrt((v[k + 1][0] - v[k][0]) * (v[k + 1][0] - v[k][0]) + (v[k + 1][1] - v[k][1]) * (v[k + 1][1] - v[k][1]));
    double walked = 0.0;
    for (int k = 0; k + 1 < nv; k++) {
        double dy = v[k + 1][0] - v[k][0], dx = v[k + 1][1] - v[k][1], len = sqrt(dy * dy + dx * dx);
        int steps = (int)ceil(len / 0.5); if (steps < 1) steps = 1;
        for (int i = 0; i <= steps; i++) {
            double f = (double)i / steps, at = walked + f * len;
            if (at < 2.5 || total - at < 2.5) continue;
            int yy = (int)floor(v[k][0] + f * dy), xx = (int)floor(v[k][1] + f * dx);
            if (yy < 0 || yy >= N || xx < 0 || xx >= N) continue;
            if (mask[(size_t)yy * (size_t)N + (size_t)xx]) return 0;
        }
        walked += len;
    }
    return 1;
}

/* the connection of two ends, if any: fills `pr` and returns the kind, else 0. Kinds, in the order tried:
 *   FOLD      the outward tangents converge and cross within `reach` of both ends: end -> crossing -> end
 *   REACH     one end's tangent ray passes within `reach_lateral` of the other end, which lies ahead: end -> end
 *   ADJACENT  the ends sit side by side within `adjacent` (a pressed fold's apex lies between them): end -> end
 *   GAP       the tangents face each other along one line (within `lateral`): end -> end
 * and every connection must run clear of existing sheet (pf_path_clear). */
static int pf_classify(const PfEnd *a, const PfEnd *b, const PfOpts *o, const uint8_t *mask, int N, PfPair *pr)
{
    double dy = b->y - a->y, dx = b->x - a->x, gap = sqrt(dy * dy + dx * dx);
    if (gap > o->gap || gap < 1.0) return 0;
    double cosang = a->uy * b->uy + a->ux * b->ux;
    if (cosang > 1.0) cosang = 1.0; if (cosang < -1.0) cosang = -1.0;
    double ang = acos(cosang) * 180.0 / 3.14159265358979323846;
    memset(pr, 0, sizeof *pr);
    pr->v[0][0] = a->y; pr->v[0][1] = a->x; pr->v[1][0] = b->y; pr->v[1][1] = b->x; pr->nv = 2; pr->len = gap;
    if (ang < PF_FOLD_MAX_ANGLE) {
        double my = a->uy + b->uy, mx = a->ux + b->ux, mn = sqrt(my * my + mx * mx);
        my /= mn; mx /= mn;
        double along = dy * my + dx * mx, lateral = -dy * mx + dx * my;
        double s = 0.0, t = 0.0;
        if (pf_cross(a, b, &s, &t) && s > 0.0 && t > 0.0 && s <= o->reach && t <= o->reach) {
            pr->kind = PF_KIND_FOLD; pr->nv = 3;
            pr->v[1][0] = a->y + s * a->uy; pr->v[1][1] = a->x + s * a->ux;
            pr->v[2][0] = b->y; pr->v[2][1] = b->x;
            pr->len = s + t;
        } else {
            /* b ahead on a's ray, or a ahead on b's ray */
            double ta = dy * a->uy + dx * a->ux, da = fabs(-dy * a->ux + dx * a->uy);
            double tb = -dy * b->uy - dx * b->ux, db = fabs(dy * b->ux - dx * b->uy);
            if ((ta > 0.0 && da <= o->reach_lateral) || (tb > 0.0 && db <= o->reach_lateral)) pr->kind = PF_KIND_REACH;
            else if (fabs(lateral) <= o->adjacent && fabs(along) <= o->adjacent) pr->kind = PF_KIND_ADJACENT;
            else return 0;
        }
    } else if (ang > PF_GAP_MIN_ANGLE) {
        double my = a->uy - b->uy, mx = a->ux - b->ux, mn = sqrt(my * my + mx * mx);
        my /= mn; mx /= mn;
        double along = dy * my + dx * mx, lateral = -dy * mx + dx * my;
        if (along > 0.0 && fabs(lateral) <= o->lateral) pr->kind = PF_KIND_GAP;
        else return 0;
    } else return 0;
    if (!pf_path_clear(mask, N, pr->v, pr->nv)) return 0;
    return pr->kind;
}

/* ---- tracks across slices ---------------------------------------------------------------------------------- */

static void pf_track_push(Arena_T arena, PfTrack *t, const PfPair *p)
{
    if (t->n == t->cap) {
        int cap = t->cap ? t->cap * 2 : 8;
        PfPair *grown = (PfPair *)ARENA_ALLOC(arena, (size_t)cap * sizeof(PfPair));
        if (t->n) memcpy(grown, t->items, (size_t)t->n * sizeof(PfPair));
        t->items = grown; t->cap = cap;
    }
    t->items[t->n++] = *p;
    if (t->n == 1) t->z0 = p->z;
    t->z1 = p->z;
}

static double pf_d2(const double *a, const double *b) { return (a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]); }

/* link a slice's pairs to the open tracks (same two ends within PF_LINK_VOX, either order, within zgap slices) */
static void pf_link(Arena_T arena, PfTrack **tracks, int *n_tracks, int *cap_tracks, const PfPair *pairs, int n_pairs, const PfOpts *o)
{
    for (int i = 0; i < n_pairs; i++) {
        const PfPair *p = &pairs[i];
        int best = -1; double best_d = 1e30;
        for (int k = 0; k < *n_tracks; k++) {
            PfTrack *t = &(*tracks)[k];
            const PfPair *last = &t->items[t->n - 1];
            if (last->z >= p->z || p->z - last->z > o->zgap) continue;
            double d_same = fmax(pf_d2(last->v[0], p->v[0]), pf_d2(last->v[last->nv - 1], p->v[p->nv - 1]));
            double d_swap = fmax(pf_d2(last->v[0], p->v[p->nv - 1]), pf_d2(last->v[last->nv - 1], p->v[0]));
            double d = fmin(d_same, d_swap);
            if (d <= PF_LINK_VOX * PF_LINK_VOX && d < best_d) { best_d = d; best = k; }
        }
        PfPair q = *p;
        if (best >= 0) {
            PfTrack *t = &(*tracks)[best];
            const PfPair *last = &t->items[t->n - 1];
            if (pf_d2(last->v[0], p->v[0]) > pf_d2(last->v[0], p->v[p->nv - 1])) {   /* keep the ends in the track's order */
                for (int v = 0; v < p->nv; v++) { q.v[v][0] = p->v[p->nv - 1 - v][0]; q.v[v][1] = p->v[p->nv - 1 - v][1]; }
            }
            pf_track_push(arena, t, &q);
        } else {
            if (*n_tracks == *cap_tracks) {
                int cap = *cap_tracks ? *cap_tracks * 2 : 64;
                PfTrack *grown = (PfTrack *)ARENA_CALLOC(arena, (size_t)cap, sizeof(PfTrack));
                if (*n_tracks) memcpy(grown, *tracks, (size_t)*n_tracks * sizeof(PfTrack));
                *tracks = grown; *cap_tracks = cap;
            }
            PfTrack *t = &(*tracks)[(*n_tracks)++];
            memset(t, 0, sizeof *t);
            pf_track_push(arena, t, &q);
        }
    }
}

/* ---- painting ---------------------------------------------------------------------------------------------- */

static size_t pf_stamp(uint8_t *slice, int N, double y, double x, double r)
{
    size_t painted = 0;
    int y0 = (int)floor(y - r), y1 = (int)ceil(y + r), x0 = (int)floor(x - r), x1 = (int)ceil(x + r);
    for (int yy = y0; yy <= y1; yy++) for (int xx = x0; xx <= x1; xx++) {
        if (yy < 0 || yy >= N || xx < 0 || xx >= N) continue;
        double cy = yy + 0.5 - y, cx = xx + 0.5 - x;
        if (cy * cy + cx * cx > r * r) continue;
        uint8_t *p = slice + (size_t)yy * (size_t)N + (size_t)xx;
        if (!*p) { *p = 2; painted++; }                 /* 2 = painted (counted once), later folded into 1 */
    }
    return painted;
}

static size_t pf_paint_polyline(uint8_t *slice, int N, const double v[3][2], int nv, double width)
{
    size_t painted = 0; double r = width / 2.0;
    for (int k = 0; k + 1 < nv; k++) {
        double dy = v[k + 1][0] - v[k][0], dx = v[k + 1][1] - v[k][1], len = sqrt(dy * dy + dx * dx);
        int steps = (int)ceil(len / 0.5); if (steps < 1) steps = 1;
        for (int i = 0; i <= steps; i++) { double f = (double)i / steps; painted += pf_stamp(slice, N, v[k][0] + f * dy, v[k][1] + f * dx, r); }
    }
    return painted;
}

/* the polyline of track `t` at slice z: the measured one, or the linear interpolation between the bracketing
 * measured slices (the nearest when the vertex counts differ) */
static void pf_track_at(const PfTrack *t, int z, double v[3][2], int *nv)
{
    const PfPair *prev = NULL, *next = NULL;
    for (int i = 0; i < t->n; i++) {
        if (t->items[i].z == z) { memcpy(v, t->items[i].v, sizeof(double) * 6); *nv = t->items[i].nv; return; }
        if (t->items[i].z < z) prev = &t->items[i];
        if (t->items[i].z > z && !next) next = &t->items[i];
    }
    if (prev && next && prev->nv == next->nv) {
        double f = (double)(z - prev->z) / (double)(next->z - prev->z);
        for (int k = 0; k < prev->nv; k++) { v[k][0] = prev->v[k][0] + f * (next->v[k][0] - prev->v[k][0]); v[k][1] = prev->v[k][1] + f * (next->v[k][1] - prev->v[k][1]); }
        *nv = prev->nv; return;
    }
    const PfPair *nearest = prev && (!next || z - prev->z <= next->z - z) ? prev : next;
    memcpy(v, nearest->v, sizeof(double) * 6); *nv = nearest->nv;
}

/* ---- the whole decision on one padded 0/1 volume ---------------------------------------------------------- */

typedef struct PfCounts { size_t ends, pairs, tracks, tracks_kept, painted_core, painted_all; } PfCounts;

/* ledger callback: one line per kept track */
typedef void (*PfLedgerFn)(void *ctx, int track, const PfTrack *t);

/* PF_DEBUG=y,x,r (padded-volume coordinates): print the ends within r of (y, x) and their pairs, slice by slice */
static int pf_debug_window(double *y, double *x, double *r)
{
    const char *s = getenv("PF_DEBUG");
    return s && sscanf(s, "%lf,%lf,%lf", y, x, r) == 3;
}

static PfCounts pf_bridge(uint8_t *vol, const uint8_t *known, int N, int halo, const PfOpts *o, Arena_T scratch, PfLedgerFn ledger, void *ctx)
{
    PfCounts c; memset(&c, 0, sizeof c);
    double dbg_y = 0.0, dbg_x = 0.0, dbg_r = 0.0; int dbg = pf_debug_window(&dbg_y, &dbg_x, &dbg_r);
    uint8_t *img = (uint8_t *)ARENA_ALLOC(scratch, (size_t)N * (size_t)N);
    uint8_t *tmp = (uint8_t *)ARENA_ALLOC(scratch, (size_t)N * (size_t)N);
    PfEnd *ends = (PfEnd *)ARENA_ALLOC(scratch, (size_t)PF_MAX_ENDS * sizeof(PfEnd));
    PfPair *pairs = (PfPair *)ARENA_ALLOC(scratch, (size_t)PF_MAX_ENDS * sizeof(PfPair));
    PfTrack *tracks = NULL; int n_tracks = 0, cap_tracks = 0;
    int margin = o->tail + 2;
    for (int z = 0; z < N; z++) {
        const uint8_t *slice = vol + (size_t)z * (size_t)N * (size_t)N;      /* untouched until the painting pass */
        memcpy(img, slice, (size_t)N * (size_t)N);
        int n_ends = pf_slice_ends(img, known ? known + (size_t)z * (size_t)N * (size_t)N : NULL, N, N, tmp, o->tail, margin, ends, PF_MAX_ENDS);
        c.ends += (size_t)n_ends;
        if (dbg) {
            for (int i = 0; i < n_ends; i++) {
                double dy = ends[i].y - dbg_y, dx = ends[i].x - dbg_x;
                if (dy * dy + dx * dx <= dbg_r * dbg_r)
                    fprintf(stderr, "[pf-debug] z %d end %d at (%.1f,%.1f) dir (%+.2f,%+.2f)\n", z, i, ends[i].y, ends[i].x, ends[i].uy, ends[i].ux);
            }
            for (int i = 0; i < n_ends; i++) for (int j = i + 1; j < n_ends; j++) {
                double dyi = ends[i].y - dbg_y, dxi = ends[i].x - dbg_x, dyj = ends[j].y - dbg_y, dxj = ends[j].x - dbg_x;
                if (dyi * dyi + dxi * dxi > dbg_r * dbg_r || dyj * dyj + dxj * dxj > dbg_r * dbg_r) continue;
                double s = 0.0, t = 0.0; int cr = pf_cross(&ends[i], &ends[j], &s, &t);
                double cosang = ends[i].uy * ends[j].uy + ends[i].ux * ends[j].ux; if (cosang > 1.0) cosang = 1.0; if (cosang < -1.0) cosang = -1.0;
                double ddy = ends[j].y - ends[i].y, ddx = ends[j].x - ends[i].x;
                PfPair pr; int kind = pf_classify(&ends[i], &ends[j], o, slice, N, &pr);
                fprintf(stderr, "[pf-debug] z %d pair %d-%d gap %.1f angle %.0f cross %s s %.1f t %.1f -> kind %d\n", z, i, j, sqrt(ddy * ddy + ddx * ddx),
                        acos(cosang) * 180.0 / 3.14159265358979323846, cr ? "yes" : "no", s, t, kind);
            }
        }
        /* every candidate pair, then the shortest connections first, each end used once (the index tie-break keeps
         * the order deterministic) */
        int n_pairs = 0;
        for (int i = 0; i < n_ends; i++) for (int j = i + 1; j < n_ends && n_pairs < PF_MAX_ENDS; j++) {
            PfPair pr;
            /* the cheap test first: a dense slice holds thousands of ends, and the branch test is 144 compares */
            double ddy = ends[j].y - ends[i].y, ddx = ends[j].x - ends[i].x;
            if (ddy * ddy + ddx * ddx > o->gap * o->gap) continue;
            if (pf_same_branch(&ends[i], &ends[j]) || !pf_classify(&ends[i], &ends[j], o, slice, N, &pr)) continue;
            pr.z = z; pr.ia = i; pr.ib = j; pr.len += 1e-6 * (double)(i * PF_MAX_ENDS + j);
            pairs[n_pairs++] = pr;
        }
        for (int i = 1; i < n_pairs; i++) { PfPair key = pairs[i]; int j = i - 1; while (j >= 0 && pairs[j].len > key.len) { pairs[j + 1] = pairs[j]; j--; } pairs[j + 1] = key; }
        int kept = 0;
        for (int i = 0; i < n_pairs; i++) {
            if (ends[pairs[i].ia].used || ends[pairs[i].ib].used) continue;
            ends[pairs[i].ia].used = 1; ends[pairs[i].ib].used = 1;
            pairs[kept++] = pairs[i];
            if (dbg) fprintf(stderr, "[pf-debug] z %d accepted pair %d-%d kind %d len %.1f\n", z, pairs[i].ia, pairs[i].ib, pairs[i].kind, pairs[i].len);
        }
        c.pairs += (size_t)kept;
        pf_link(scratch, &tracks, &n_tracks, &cap_tracks, pairs, kept, o);
    }
    c.tracks = (size_t)n_tracks;
    for (int k = 0; k < n_tracks; k++) {
        PfTrack *t = &tracks[k];
        if (t->n < o->zmin) continue;
        c.tracks_kept++;
        for (int z = t->z0; z <= t->z1; z++) {
            double v[3][2]; int nv = 0;
            pf_track_at(t, z, v, &nv);
            size_t p = pf_paint_polyline(vol + (size_t)z * (size_t)N * (size_t)N, N, v, nv, o->width);
            t->painted += p;
        }
        if (ledger) ledger(ctx, k, t);
    }
    /* fold the paint marks into the mask and count what landed in the core */
    for (int z = 0; z < N; z++) for (int y = 0; y < N; y++) for (int x = 0; x < N; x++) {
        uint8_t *p = vol + ((size_t)z * (size_t)N + (size_t)y) * (size_t)N + (size_t)x;
        if (*p == 2) {
            *p = 1; c.painted_all++;
            if (z >= halo && z < N - halo && y >= halo && y < N - halo && x >= halo && x < N - halo) c.painted_core++;
        }
    }
    return c;
}

/* ---- the grid run ----------------------------------------------------------------------------------------- */

/* the ledger rows of one cube, gathered in memory (written to the CSVs under one lock per cube): one summary row
 * per track (buf) and one row per measured slice (slices: the assembler's witnesses) */
typedef struct PfLedgerCtx { Arena_T arena; char *buf; size_t len, cap; char *sbuf; size_t slen, scap; const char *id; int oz, oy, ox, halo; } PfLedgerCtx;

static void pf_append(Arena_T arena, char **buf, size_t *len, size_t *cap, const char *line, size_t n)
{
    if (*len + n + 1 > *cap) {
        size_t c = *cap ? *cap * 2 : 4096;
        while (c < *len + n + 1) c *= 2;
        char *grown = (char *)ARENA_ALLOC(arena, c);
        if (*len) memcpy(grown, *buf, *len);
        *buf = grown; *cap = c;
    }
    memcpy(*buf + *len, line, n); *len += n; (*buf)[*len] = 0;
}

static const char *pf_kind_name(int k) { return k == PF_KIND_FOLD ? "fold" : k == PF_KIND_GAP ? "gap" : k == PF_KIND_ADJACENT ? "adjacent" : k == PF_KIND_REACH ? "reach" : "?"; }

static void pf_ledger_csv(void *vctx, int track, const PfTrack *t)
{
    PfLedgerCtx *c = (PfLedgerCtx *)vctx;
    const PfPair *m = &t->items[t->n / 2];
    int count[5] = { 0, 0, 0, 0, 0 };
    for (int i = 0; i < t->n; i++) if (t->items[i].kind >= 1 && t->items[i].kind <= 4) count[t->items[i].kind]++;
    int kind = 1;
    for (int k = 2; k <= 4; k++) if (count[k] > count[kind]) kind = k;
    double cy = m->nv == 3 ? m->v[1][0] : 0.5 * (m->v[0][0] + m->v[1][0]), cx = m->nv == 3 ? m->v[1][1] : 0.5 * (m->v[0][1] + m->v[1][1]);
    char line[512];
    int n = snprintf(line, sizeof line, "%s,%d,%s,%d,%d,%d,%d,%d,%d,%d,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%zu\n", c->id, track, pf_kind_name(kind),
                     c->oz + t->z0 - c->halo, c->oz + t->z1 - c->halo, t->n, count[PF_KIND_FOLD], count[PF_KIND_REACH], count[PF_KIND_ADJACENT], count[PF_KIND_GAP],
                     c->oy + m->v[0][0] - c->halo, c->ox + m->v[0][1] - c->halo, c->oy + m->v[m->nv - 1][0] - c->halo, c->ox + m->v[m->nv - 1][1] - c->halo,
                     c->oy + cy - c->halo, c->ox + cx - c->halo, t->painted);
    if (n <= 0) return;
    pf_append(c->arena, &c->buf, &c->len, &c->cap, line, (size_t)n);
    for (int i = 0; i < t->n; i++) {
        const PfPair *p = &t->items[i];
        double ay = c->oy + p->v[0][0] - c->halo, ax = c->ox + p->v[0][1] - c->halo;
        double by = c->oy + p->v[p->nv - 1][0] - c->halo, bx = c->ox + p->v[p->nv - 1][1] - c->halo;
        double xy = p->nv == 3 ? c->oy + p->v[1][0] - c->halo : 0.5 * (ay + by), xx = p->nv == 3 ? c->ox + p->v[1][1] - c->halo : 0.5 * (ax + bx);
        int m2 = snprintf(line, sizeof line, "%s,%d,%d,%s,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f\n", c->id, track, c->oz + p->z - c->halo, pf_kind_name(p->kind), ay, ax, by, bx, xy, xx);
        if (m2 > 0) pf_append(c->arena, &c->sbuf, &c->slen, &c->scap, line, (size_t)m2);
    }
}

static int pf_copy_file(const char *src, const char *dst)
{
    FILE *a = fopen(src, "rb"); if (!a) return -1;
    FILE *b = fopen(dst, "wb"); if (!b) { fclose(a); return -1; }
    char buf[1 << 16]; size_t n;
    while ((n = fread(buf, 1, sizeof buf, a)) > 0) if (fwrite(buf, 1, n, b) != n) { fclose(a); fclose(b); return -1; }
    fclose(a); fclose(b);
    return 0;
}

static int pf_run(const char *f0_dir, const char *out_dir, const PfOpts *o)
{
    Arena_T arena = Arena_new();
    char path[2048];
    PfCube *cubes = NULL; size_t n_cubes = 0;
    snprintf(path, sizeof path, "%s/cubes_PRED/present.json", f0_dir);
    if (pf_read_present(arena, path, &cubes, &n_cubes)) { fprintf(stderr, "pred_fold: cannot read %s\n", path); Arena_dispose(&arena); return 1; }
    ves_mkdir(out_dir);
    snprintf(path, sizeof path, "%s/cubes_PRED", out_dir); ves_mkdir(path);
    snprintf(path, sizeof path, "%s/cubes_PRED/present.json", out_dir);
    { char src[2048]; snprintf(src, sizeof src, "%s/cubes_PRED/present.json", f0_dir); pf_copy_file(src, path); }
    { char src[2048], dst[2048]; snprintf(src, sizeof src, "%s/manifest.json", f0_dir); snprintf(dst, sizeof dst, "%s/manifest.json", out_dir); pf_copy_file(src, dst); }
    snprintf(path, sizeof path, "%s/fold_bridges.csv", out_dir);
    FILE *csv = fopen(path, "wb");
    if (csv) fputs("cube,track,kind,z0,z1,measured,fold_slices,reach_slices,adjacent_slices,gap_slices,a_y,a_x,b_y,b_x,apex_y,apex_x,painted\n", csv);
    snprintf(path, sizeof path, "%s/fold_bridge_slices.csv", out_dir);
    FILE *scsv = fopen(path, "wb");
    if (scsv) fputs("cube,track,z,kind,a_y,a_x,b_y,b_x,apex_y,apex_x\n", scsv);
    int threads = o->threads > 0 ? o->threads : 1;
    PfCache *caches = (PfCache *)ARENA_CALLOC(arena, (size_t)threads, sizeof(PfCache));
    for (int t = 0; t < threads; t++) { caches[t].dir = f0_dir; caches[t].threshold = o->threshold; caches[t].arena = Arena_new(); }
    size_t tot_ends = 0, tot_pairs = 0, tot_tracks = 0, tot_kept = 0, tot_core = 0, failed = 0, done = 0, from_mask = 0, from_prob = 0;
    double t0 = ves_clock_sec();
    int N = PF_CUBE + 2 * o->halo;
    int ci = 0, nci = (int)n_cubes;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads) reduction(+:tot_ends,tot_pairs,tot_tracks,tot_kept,tot_core,failed,done)
#endif
    for (ci = 0; ci < nci; ci++) {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        PfCache *cache = &caches[tid];
        Arena_T scratch = Arena_new();
        uint8_t *padded = (uint8_t *)ARENA_ALLOC(scratch, (size_t)N * (size_t)N * (size_t)N);
        uint8_t *known = (uint8_t *)ARENA_ALLOC(scratch, (size_t)N * (size_t)N * (size_t)N);
        uint8_t *core = (uint8_t *)ARENA_ALLOC(scratch, (size_t)PF_CUBE * PF_CUBE * PF_CUBE);
        const PfCube *cb = &cubes[ci];
        if (!pf_cache_get(cache, cb->id)) { failed++; fprintf(stderr, "[pred_fold] %s: no mask or probability cube\n", cb->id); Arena_dispose(&scratch); continue; }
        pf_assemble(cache, cb->oz, cb->oy, cb->ox, o->halo, padded, known);
        PfLedgerCtx lc; memset(&lc, 0, sizeof lc);
        lc.arena = scratch; lc.id = cb->id; lc.oz = cb->oz; lc.oy = cb->oy; lc.ox = cb->ox; lc.halo = o->halo;
        PfCounts c = pf_bridge(padded, known, N, o->halo, o, scratch, pf_ledger_csv, &lc);
        for (int z = 0; z < PF_CUBE; z++) for (int y = 0; y < PF_CUBE; y++) {
            const uint8_t *src = padded + (((size_t)z + (size_t)o->halo) * (size_t)N + (size_t)y + (size_t)o->halo) * (size_t)N + (size_t)o->halo;
            uint8_t *dst = core + ((size_t)z * PF_CUBE + (size_t)y) * PF_CUBE;
            for (int x = 0; x < PF_CUBE; x++) dst[x] = (uint8_t)(src[x] ? 255 : 0);
        }
        char out[2048]; snprintf(out, sizeof out, "%s/cubes_PRED/%s.tif", out_dir, cb->id);
        if (!o->ledger_only && TiffIO_save(out, core, PF_CUBE, PF_CUBE, PF_CUBE)) { failed++; fprintf(stderr, "[pred_fold] %s: cannot write %s\n", cb->id, out); }
        else { tot_ends += c.ends; tot_pairs += c.pairs; tot_tracks += c.tracks; tot_kept += c.tracks_kept; tot_core += c.painted_core; done++; }
        fprintf(stderr, "[pred_fold] %s: ends %zu, pairs %zu, tracks %zu (kept %zu), painted %zu voxels in the cube\n", cb->id, c.ends, c.pairs, c.tracks, c.tracks_kept, c.painted_core);
        if (lc.len) {
#ifdef _OPENMP
#pragma omp critical
#endif
            { if (csv) fwrite(lc.buf, 1, lc.len, csv); if (scsv && lc.slen) fwrite(lc.sbuf, 1, lc.slen, scsv); }
        }
        Arena_dispose(&scratch);
    }
    if (csv) fclose(csv);
    if (scsv) fclose(scsv);
    for (int t = 0; t < threads; t++) { from_mask += caches[t].from_mask; from_prob += caches[t].from_prob; }
    double sec = ves_clock_sec() - t0;
    snprintf(path, sizeof path, "%s/fold_receipt.json", out_dir);
    FILE *r = fopen(path, "wb");
    if (r) {
        char dir_json[2048]; size_t k = 0;
        for (const char *p = f0_dir; *p && k + 2 < sizeof dir_json; p++) {
            if (*p == '"') { dir_json[k++] = '\\'; dir_json[k++] = '"'; }
            else dir_json[k++] = (char)(*p == '\\' ? '/' : *p);          /* JSON-safe: forward slashes */
        }
        dir_json[k] = 0;
        fprintf(r, "{\n \"tool\": \"pred_fold\",\n \"f0_dir\": \"%s\",\n \"threshold\": %.4f,\n \"reach\": %.2f,\n \"reach_lateral\": %.2f,\n \"gap\": %.2f,\n \"adjacent\": %.2f,\n \"lateral\": %.2f,\n \"width\": %.2f,\n"
                   " \"tail\": %d,\n \"zmin\": %d,\n \"zgap\": %d,\n \"halo\": %d,\n \"cubes\": %zu,\n \"written\": %zu,\n \"failed\": %zu,\n \"loaded_from_mask\": %zu,\n \"loaded_from_probability\": %zu,\n"
                   " \"band_ends\": %zu,\n \"pairs\": %zu,\n \"tracks\": %zu,\n \"tracks_kept\": %zu,\n \"painted_voxels\": %zu,\n \"seconds\": %.1f\n}\n",
                dir_json, o->threshold, o->reach, o->reach_lateral, o->gap, o->adjacent, o->lateral, o->width, o->tail, o->zmin, o->zgap, o->halo, n_cubes, done, failed, from_mask, from_prob,
                tot_ends, tot_pairs, tot_tracks, tot_kept, tot_core, sec);
        fclose(r);
    }
    fprintf(stderr, "[pred_fold] done: %zu cubes written (%zu failed), band ends %zu, pairs %zu, tracks %zu, kept %zu, painted %zu voxels, %.1f s\n",
            done, failed, tot_ends, tot_pairs, tot_tracks, tot_kept, tot_core, sec);
    for (int t = 0; t < threads; t++) if (caches[t].arena) Arena_dispose(&caches[t].arena);
    Arena_dispose(&arena);
    return failed ? 1 : 0;
}

/* ---- selftest ----------------------------------------------------------------------------------------------- */

static PfOpts pf_defaults(void)
{
    PfOpts o; memset(&o, 0, sizeof o);
    o.threshold = 0.35; o.reach = 20.0; o.reach_lateral = 7.0; o.gap = 24.0; o.adjacent = 8.0; o.lateral = 3.0; o.width = 3.0;
    o.tail = 12; o.zmin = 6; o.zgap = 12; o.halo = 32; o.threads = 0;
    return o;
}

/* a band of half-thickness `r` around the segment p -> q, in every slice z of [z0, z1) of an N^3 volume */
static void pf_segment(uint8_t *vol, int N, int z0, int z1, double py, double px, double qy, double qx, double r, uint8_t value)
{
    double dy = qy - py, dx = qx - px, len2 = dy * dy + dx * dx;
    for (int z = z0; z < z1; z++) for (int y = 0; y < N; y++) for (int x = 0; x < N; x++) {
        double cy = y + 0.5, cx = x + 0.5, t = len2 > 0 ? ((cy - py) * dy + (cx - px) * dx) / len2 : 0.0;
        if (t < 0.0) t = 0.0; if (t > 1.0) t = 1.0;
        double ey = py + t * dy - cy, ex = px + t * dx - cx;
        if (ey * ey + ex * ex <= r * r) vol[((size_t)z * (size_t)N + (size_t)y) * (size_t)N + (size_t)x] = value;
    }
}

/* 26-connected components of a 0/1 volume (count) */
static int pf_components(const uint8_t *vol, int N, Arena_T scratch)
{
    size_t n = (size_t)N * (size_t)N * (size_t)N;
    uint8_t *seen = (uint8_t *)ARENA_CALLOC(scratch, n, 1);
    size_t *stack = (size_t *)ARENA_ALLOC(scratch, n * sizeof(size_t));
    int comps = 0;
    for (size_t s = 0; s < n; s++) {
        if (!vol[s] || seen[s]) continue;
        comps++; size_t sp = 0; stack[sp++] = s; seen[s] = 1;
        while (sp) {
            size_t k = stack[--sp];
            int z = (int)(k / ((size_t)N * (size_t)N)), y = (int)((k / (size_t)N) % (size_t)N), x = (int)(k % (size_t)N);
            for (int dz = -1; dz <= 1; dz++) for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) {
                int zz = z + dz, yy = y + dy, xx = x + dx;
                if (zz < 0 || yy < 0 || xx < 0 || zz >= N || yy >= N || xx >= N) continue;
                size_t q = ((size_t)zz * (size_t)N + (size_t)yy) * (size_t)N + (size_t)xx;
                if (vol[q] && !seen[q]) { seen[q] = 1; stack[sp++] = q; }
            }
        }
    }
    return comps;
}

static int pf_check(int cond, const char *what, int *failures)
{
    if (!cond) { fprintf(stderr, "  FAIL: %s\n", what); (*failures)++; }
    else fprintf(stderr, "  ok:   %s\n", what);
    return cond;
}

static int pf_selftest(void)
{
    int failures = 0;
    const int N = 96, halo = 8;
    PfOpts o = pf_defaults(); o.halo = halo;
    Arena_T arena = Arena_new();
    size_t n = (size_t)N * (size_t)N * (size_t)N;
    uint8_t *vol = (uint8_t *)ARENA_ALLOC(arena, n), *truth = (uint8_t *)ARENA_ALLOC(arena, n), *copy = (uint8_t *)ARENA_ALLOC(arena, n);
    /* (1) a V-fold: two bands meeting at a crease along z (apex y 48 x 70), legs to the left at +-14 degrees (27 vox
     * apart at the far end, 7 at the cut); the apex region (x >= 56) erased -> the ends converge, the extensions cross
     * at the apex about 16 vox beyond the ends -> bridged */
    fprintf(stderr, "[pred_fold selftest] 1. V-fold with its apex erased\n");
    memset(truth, 0, n);
    pf_segment(truth, N, 0, N, 48.0 - 0.25 * 55.0, 15.0, 48.0, 70.0, 1.5, 1);
    pf_segment(truth, N, 0, N, 48.0 + 0.25 * 55.0, 15.0, 48.0, 70.0, 1.5, 1);
    memcpy(vol, truth, n);
    for (int z = 0; z < N; z++) for (int y = 0; y < N; y++) for (int x = 56; x < N; x++) vol[((size_t)z * N + y) * N + x] = 0;
    pf_check(pf_components(vol, N, arena) == 2, "the erased V is two components", &failures);
    memcpy(copy, vol, n);
    Arena_T scratch = Arena_new();
    PfCounts c = pf_bridge(vol, NULL, N, halo, &o, scratch, NULL, NULL);
    Arena_dispose(&scratch);
    fprintf(stderr, "  ends %zu pairs %zu tracks %zu kept %zu painted %zu\n", c.ends, c.pairs, c.tracks, c.tracks_kept, c.painted_all);
    pf_check(c.tracks_kept >= 1, "a track is kept", &failures);
    pf_check(pf_components(vol, N, arena) == 1, "the bridged V is one component", &failures);
    {
        size_t n_on = 0, n_off = 0, covered = 0, apex_truth = 0;
        for (int z = halo; z < N - halo; z++) for (int y = 0; y < N; y++) for (int x = 0; x < N; x++) {
            size_t k = ((size_t)z * N + y) * N + x;
            if (vol[k] && !copy[k]) {
                /* distance of a painted voxel to the true V */
                double best = 1e9;
                for (int yy = (y > 4 ? y - 4 : 0); yy <= y + 4 && yy < N; yy++) for (int xx = (x > 4 ? x - 4 : 0); xx <= x + 4 && xx < N; xx++)
                    if (truth[((size_t)z * N + yy) * N + xx]) { double d = sqrt((double)((yy - y) * (yy - y) + (xx - x) * (xx - x))); if (d < best) best = d; }
                if (best <= 2.5) n_on++; else n_off++;
            }
            if (truth[k] && x >= 56 && x < 72) { apex_truth++; if (vol[k]) covered++; }
        }
        fprintf(stderr, "  painted within 2.5 vox of the true V: %zu, farther: %zu; apex truth covered %zu of %zu\n", n_on, n_off, covered, apex_truth);
        pf_check(n_off <= n_on / 10, "painted voxels lie on the true V (<= 10% stray)", &failures);
        pf_check(covered * 10 >= apex_truth * 6, "at least 60% of the erased apex is restored", &failures);
    }
    /* determinism */
    memcpy(vol, copy, n);
    scratch = Arena_new(); PfCounts c2 = pf_bridge(vol, NULL, N, halo, &o, scratch, NULL, NULL); Arena_dispose(&scratch);
    uint8_t *second = (uint8_t *)ARENA_ALLOC(arena, n); memcpy(second, vol, n);
    memcpy(vol, copy, n);
    scratch = Arena_new(); PfCounts c3 = pf_bridge(vol, NULL, N, halo, &o, scratch, NULL, NULL); Arena_dispose(&scratch);
    pf_check(c2.painted_all == c3.painted_all && memcmp(second, vol, n) == 0, "two runs give identical output", &failures);
    /* (2) a straight gap: one band with 12 vox cut out -> the ends face each other -> bridged */
    fprintf(stderr, "[pred_fold selftest] 2. a straight gap\n");
    memset(vol, 0, n);
    pf_segment(vol, N, 0, N, 40.0, 15.0, 46.0, 80.0, 1.5, 1);
    for (int z = 0; z < N; z++) for (int y = 0; y < N; y++) for (int x = 44; x < 56; x++) vol[((size_t)z * N + y) * N + x] = 0;
    pf_check(pf_components(vol, N, arena) == 2, "the cut band is two components", &failures);
    scratch = Arena_new(); c = pf_bridge(vol, NULL, N, halo, &o, scratch, NULL, NULL); Arena_dispose(&scratch);
    fprintf(stderr, "  ends %zu pairs %zu tracks %zu kept %zu painted %zu\n", c.ends, c.pairs, c.tracks, c.tracks_kept, c.painted_all);
    pf_check(pf_components(vol, N, arena) == 1, "the gap is bridged", &failures);
    /* (3) two parallel bands 12 vox apart, both cut at x 50 -> parallel ends -> untouched */
    fprintf(stderr, "[pred_fold selftest] 3. two parallel bands ending side by side\n");
    memset(vol, 0, n);
    pf_segment(vol, N, 0, N, 40.0, 15.0, 42.0, 50.0, 1.5, 1);
    pf_segment(vol, N, 0, N, 52.0, 15.0, 54.0, 50.0, 1.5, 1);
    memcpy(copy, vol, n);
    scratch = Arena_new(); c = pf_bridge(vol, NULL, N, halo, &o, scratch, NULL, NULL); Arena_dispose(&scratch);
    fprintf(stderr, "  ends %zu pairs %zu tracks %zu kept %zu painted %zu\n", c.ends, c.pairs, c.tracks, c.tracks_kept, c.painted_all);
    pf_check(c.painted_all == 0 && memcmp(copy, vol, n) == 0, "parallel ends are left alone", &failures);
    /* (4) a lone end -> untouched */
    fprintf(stderr, "[pred_fold selftest] 4. a lone band end\n");
    memset(vol, 0, n);
    pf_segment(vol, N, 0, N, 40.0, 15.0, 44.0, 60.0, 1.5, 1);
    memcpy(copy, vol, n);
    scratch = Arena_new(); c = pf_bridge(vol, NULL, N, halo, &o, scratch, NULL, NULL); Arena_dispose(&scratch);
    pf_check(c.painted_all == 0 && memcmp(copy, vol, n) == 0, "a lone end is left alone", &failures);
    /* (5) z-coherence: the V's apex erased in only 3 slices -> fewer than zmin measured slices -> not painted */
    fprintf(stderr, "[pred_fold selftest] 5. a fold candidate in only 3 slices\n");
    memcpy(vol, truth, n);
    for (int z = 40; z < 43; z++) for (int y = 0; y < N; y++) for (int x = 56; x < N; x++) vol[((size_t)z * N + y) * N + x] = 0;
    memcpy(copy, vol, n);
    scratch = Arena_new(); c = pf_bridge(vol, NULL, N, halo, &o, scratch, NULL, NULL); Arena_dispose(&scratch);
    fprintf(stderr, "  ends %zu pairs %zu tracks %zu kept %zu painted %zu\n", c.ends, c.pairs, c.tracks, c.tracks_kept, c.painted_all);
    pf_check(c.tracks_kept == 0 && memcmp(copy, vol, n) == 0, "a 3-slice candidate is not painted (zmin 6)", &failures);
    /* (6) the V erased in 20 slices with a 4-slice hole in the evidence (the band restored there): the hole is painted
     * too (interpolated across the skipped slices) */
    fprintf(stderr, "[pred_fold selftest] 6. interpolation across skipped slices\n");
    memcpy(vol, truth, n);
    for (int z = 30; z < 50; z++) { if (z >= 38 && z < 42) continue; for (int y = 0; y < N; y++) for (int x = 56; x < N; x++) vol[((size_t)z * N + y) * N + x] = 0; }
    scratch = Arena_new(); c = pf_bridge(vol, NULL, N, halo, &o, scratch, NULL, NULL); Arena_dispose(&scratch);
    fprintf(stderr, "  ends %zu pairs %zu tracks %zu kept %zu painted %zu\n", c.ends, c.pairs, c.tracks, c.tracks_kept, c.painted_all);
    pf_check(c.tracks_kept == 1, "one track spans the hole", &failures);
    pf_check(pf_components(vol, N, arena) == 1, "the V is one component again", &failures);
    Arena_dispose(&arena);
    fprintf(stderr, "[pred_fold selftest] %d failures\n", failures);
    return failures;
}

/* ---- main ----------------------------------------------------------------------------------------------------- */

static int usage(void)
{
    fprintf(stderr, "usage: pred_fold <f0_dir> <out_dir> [--threshold F] [--reach F] [--reach-lateral F] [--gap F] [--adjacent F] [--lateral F] [--width F]\n"
                    "                 [--tail N] [--zmin N] [--zgap N] [--halo N] [--threads N] [--ledger-only]\n"
                    "       pred_fold --selftest\n");
    return 2;
}

int main(int argc, char **argv)
{
    if (argc == 2 && strcmp(argv[1], "--selftest") == 0) return pf_selftest() ? 3 : 0;
    if (argc < 3) return usage();
    PfOpts o = pf_defaults();
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "--ledger-only")) { o.ledger_only = 1; continue; }
        if (i + 1 >= argc) return usage();
        if (!strcmp(argv[i], "--threshold")) o.threshold = atof(argv[++i]);
        else if (!strcmp(argv[i], "--reach")) o.reach = atof(argv[++i]);
        else if (!strcmp(argv[i], "--reach-lateral")) o.reach_lateral = atof(argv[++i]);
        else if (!strcmp(argv[i], "--gap")) o.gap = atof(argv[++i]);
        else if (!strcmp(argv[i], "--adjacent")) o.adjacent = atof(argv[++i]);
        else if (!strcmp(argv[i], "--lateral")) o.lateral = atof(argv[++i]);
        else if (!strcmp(argv[i], "--width")) o.width = atof(argv[++i]);
        else if (!strcmp(argv[i], "--tail")) o.tail = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--zmin")) o.zmin = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--zgap")) o.zgap = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--halo")) o.halo = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--threads")) o.threads = atoi(argv[++i]);
        else return usage();
    }
    if (o.halo < 16 || o.halo > 64 || o.reach <= 0.0 || o.reach > 128.0 || o.gap <= 0.0 || o.gap > 64.0 || o.threshold <= 0.0 || o.threshold >= 1.0
        || o.width < 1.0 || o.width > 8.0 || o.tail < 5 || o.tail > PF_MAX_PATH || o.zmin < 1 || o.zgap < 0 || o.adjacent < 0.0 || o.lateral < 0.0 || o.reach_lateral < 0.0) return usage();
    return pf_run(argv[1], argv[2], &o);
}
