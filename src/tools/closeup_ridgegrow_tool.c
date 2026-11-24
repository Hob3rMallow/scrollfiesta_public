/*
 * closeup_ridgegrow_tool.c -- grow a close-up surface into a bay of its canvas along pred_ridge's sheet centres
 * (2026-11-06; the user: "I want less bay and more bay removal").
 *
 *   closeup_ridgegrow <job.json>
 *   closeup_ridgegrow --selftest
 *
 * job.json: "id", "out_dir", "surface" (a close-up surface stem: _surface.vmesh with UV, _surface_attr.u8,
 * _surface_chart.i32), "ridge" (pred_ridge's grid dir), "ridge_box_zyx" [z0, z1, y0, y1, x0, x1] (its box),
 * "bay": {"box": [u0, v0, u1, v1], "seed": [u, v]} (canvas px), optional "close_cells" (the coverage closing, cells).
 * Outward (the user, 11-06: "... and extend other directions as much as possible"): "exterior": true with "margin_px" > 0
 * instead of "bay": the raster reaches margin_px past the surface's uv box and the target is everything outside the
 * surface (CloseupRidgegrow_target_exterior, with any bay open to it); the report's "bay" then records that target.
 * "exclude": {"box", "seed"} with "exterior" keeps a bay out of that target: the cells a bay run with that box and seed would
 * take stay empty (the user's decision A, 11-06 late: the line-135 bay stays a clean empty hole).
 * "max_out_px" with "exterior": the target only reaches this far (canvas px) from the surface's coverage (a bounded candidate).
 * "include_bay": true with "exclude": the excluded bay's own cells are a target too, whole (the bay AND the bounded exterior
 * in one run; the user, 11-09: "finish the bay extension work").
 * "near": true with "max_out_px" and "margin_px" (instead of "bay" / "exterior"): the target is every empty cell within max_out_px
 * of the surface -- outside it, in its bays and in its holes (growing in turns, each followed by a re-flatten).
 * "interior": {"seal_cells": N} (instead of "bay" / "exterior" / "near"): the target is what the surface encloses -- its holes
 * and its cracks narrower than 2 N cells -- and neither the outside nor a bay (the user, 11-09: "not the bay but the hollow
 * region").  "strip_fill": true first drops the engine's gap membranes (FILL vertices: only faces of three data vertices
 * stay), so that measured papyrus can take their place; what the growth leaves empty the completion chain fills again.
 * With both, the interior is that of the close-up AS ACCEPTED: the cells its membranes covered and the holes they enclosed.
 * "interior": {..., "facing_cells": L} takes the bays in too (the user, 11-11, on the re-run's first pilot: "the bay fixer has
 * lost the bay fix", "failed to close any bays"): every cell on a straight line between two cells of the surface no more
 * than L cells apart is inside, with what those enclose -- a bay up to the straight line across its mouth where its shores
 * face each other within L, a wider one from where it narrows to that; never past the surface's convex hull.  The seal is
 * a disc, exact at any size.  With a "lay", give the cut the room: its sheet_cut job's "reach_cubes": 0 (the whole box).
 * "interior": {..., "close": true} then closes what the growth left (the user, 11-09 night: "Now get those cracks completely
 * out.  Relax or reparameterize if you need to."): every interior cell still empty takes the surface's harmonic
 * continuation (CloseupRidgegrow_close; FILL vertices of chart -1, as the engine's own membranes).  "relax_slope": S > 0
 * (with "relax_rounds", default 0: run to the measured stop) relaxes steps at the target and membrane rim; the
 * surface's own faces at the known cells it releases are dropped.  Needs "strip_fill".
 * "include_interior": true adds enclosed holes/cracks to a bay or exterior target; "interior_seal_cells" defaults to 8.
 * "closing": {"relax_slope": S, "relax_rounds": N} enables closing for any target. Positive N is a work budget.
 * Unfinished closing retains candidate outputs and returns exit 3; a numerical completion does not certify material identity.
 * "face_stretch": S > 0: faces of the surface whose canvas and 3-D areas differ by more than S x are not surface (membranes
 * over the seams of a re-flattened close-up); --cgrid takes the same bound as an optional argument, and after it an
 * optional cut file: one cut through the re-run's own papyrus (points in the scroll, one a line, in the surface's vertex
 * order) along which the lattice loses a line of nodes, so that the re-flattening can open it (crg_cgrid_cut; never
 * through the accepted close-up: such a cut is refused and nothing is written).  <out>_grid_cut.json records it.
 * "rules": {...} over the defaults: any CloseupRidgegrowOpts rule, "method": 1 = the ordered growth
 * (closeup_ridgegrow_ordered.inc).  "canvas_bgrid": true also writes the canvas raster for analysis.
 * Writes <out>/<id>_surface.vmesh (uv64: the surface + the grown patch), _surface_attr.u8 (the patch 1, data),
 * _surface_chart.i32 (the patch one new label), _surface_report.json (closeup-ridgegrow-v1) and <id>_grow.png (the
 * canvas: grey the surface, blue the bay, green grown).  The output is a completion source, as closeup_weld's.
 * The constants: CLOSEUP_RIDGEGROW_* (pipeline_constants.h).
 *
 * Exit: 0 ok, 1 IO / run error, 2 usage, 3 selftest failure.
 */
#include "../common/ves_platform.h"

#include <float.h>
#include <math.h>
#include <limits.h>
#include <errno.h>
#include <sys/stat.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <tiffio.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "../common/arena.h"
#include "../common/json_read.h"
#include "../common/mesh_bin.h"
#include "../common/pipeline_constants.h"
#include "../common/tiff_io.h"
#include "../common/union_find.h"
#include "../common/ves_png.h"
#include "../flatten/closeup_ridgegrow.h"
#include "../flatten/cut_surface.h"
#include "../flatten/sheet_lay.h"
#include "../flatten/tifxyz_sheet.h"

#define CRG_CUBE 128

#define CRG_LOCKS 64                 /* striped load locks: threads load different cubes at once (one global critical section
                                      * serialised every load behind the slowest disk read: 0.1 core busy on a contended D:) */
typedef struct CrgBand {
    const char *dir;
    long box[6], n[3];
    uint8_t **cubes;                 /* per cube of the box: NULL not loaded, &crg_absent absent, else 128^3 BITS (256 KB: the
                                      * bytes, 2 MB a cube and never evicted, would hold ~55 GB once growth reached a whole
                                      * 32^3 box's band) */
    long loaded, absent, errors;
#ifdef _OPENMP
    omp_lock_t locks[CRG_LOCKS];
#endif
} CrgBand;

static uint8_t crg_absent;
static uint8_t crg_error;

static uint8_t *crg_load(const char *path)
{
    TIFF *t = NULL;
    uint8_t *c = NULL, row[CRG_CUBE];
    int z = 0, y = 0, x = 0, ok = 1;
    struct stat info;
    if (stat(path, &info)) return errno == ENOENT ? &crg_absent : &crg_error;
    t = TIFFOpen(path, "rb");
    c = (uint8_t *)calloc((size_t)CRG_CUBE * CRG_CUBE * CRG_CUBE / 8, 1);
    if (!t || !c) { if (t) TIFFClose(t); free(c); return &crg_error; }
    for (z = 0; z < CRG_CUBE && ok; z++) {   /* rows in order: plain or deflated strips alike */
        uint32_t w = 0, h = 0;
        uint16_t bits = 0, samples = 0, format = 0;
        if (z > 0 && !TIFFReadDirectory(t)) { ok = 0; break; }
        TIFFGetField(t, TIFFTAG_IMAGEWIDTH, &w); TIFFGetField(t, TIFFTAG_IMAGELENGTH, &h);
        TIFFGetFieldDefaulted(t, TIFFTAG_BITSPERSAMPLE, &bits);
        TIFFGetFieldDefaulted(t, TIFFTAG_SAMPLESPERPIXEL, &samples);
        TIFFGetFieldDefaulted(t, TIFFTAG_SAMPLEFORMAT, &format);
        if (w != CRG_CUBE || h != CRG_CUBE || bits != 8 || samples != 1 || format != SAMPLEFORMAT_UINT ||
            TIFFIsTiled(t) || TIFFScanlineSize(t) != CRG_CUBE) { ok = 0; break; }
        for (y = 0; y < CRG_CUBE; y++) {
            const size_t base = ((size_t)z * CRG_CUBE + (size_t)y) * CRG_CUBE;
            if (TIFFReadScanline(t, row, (uint32_t)y, 0) < 0) { ok = 0; break; }
            for (x = 0; x < CRG_CUBE; x++)
                if (row[x]) c[(base + (size_t)x) >> 3] |= (uint8_t)(1u << ((base + (size_t)x) & 7u));
        }
    }
    if (ok && TIFFReadDirectory(t)) ok = 0;
    TIFFClose(t);
    if (!ok) { free(c); fprintf(stderr, "[closeup_ridgegrow] %s: not a 128^3 uint8 cube\n", path); return &crg_error; }
    return c;
}

static int crg_band(void *ctx, long z, long y, long x)
{
    CrgBand *b = (CrgBand *)ctx;
    long cz = 0, cy = 0, cx = 0, i = 0;
    uint8_t *c = NULL;
    if (z < b->box[0] || z >= b->box[1] || y < b->box[2] || y >= b->box[3] || x < b->box[4] || x >= b->box[5]) return 0;
    cz = (z - b->box[0]) / CRG_CUBE; cy = (y - b->box[2]) / CRG_CUBE; cx = (x - b->box[4]) / CRG_CUBE;
    i = (cz * b->n[1] + cy) * b->n[2] + cx;
#ifdef _OPENMP
#pragma omp flush
#endif
    c = b->cubes[i];
    if (c == NULL) {
#ifdef _OPENMP
        omp_set_lock(&b->locks[i % CRG_LOCKS]);
#pragma omp flush
#endif
        if (b->cubes[i] == NULL) {
            char path[2200];
            uint8_t *got = NULL;
            snprintf(path, sizeof path, "%s/cubes_PRED/z%05ld_y%05ld_x%05ld.tif", b->dir, b->box[0] + cz * CRG_CUBE,
                     b->box[2] + cy * CRG_CUBE, b->box[4] + cx * CRG_CUBE);
            got = crg_load(path);
#ifdef _OPENMP
#pragma omp critical(crg_counts)
#endif
            { if (got == &crg_absent) b->absent++; else if (got == &crg_error) b->errors++; else b->loaded++; }
#ifdef _OPENMP
#pragma omp flush
#endif
            b->cubes[i] = got;                       /* published after the cube is complete */
#ifdef _OPENMP
#pragma omp flush
#endif
        }
        c = b->cubes[i];
#ifdef _OPENMP
        omp_unset_lock(&b->locks[i % CRG_LOCKS]);
#endif
    }
    if (c == &crg_absent || c == &crg_error) return 0;
    {
        const size_t bit = ((size_t)(z - b->box[0] - cz * CRG_CUBE) * CRG_CUBE + (size_t)(y - b->box[2] - cy * CRG_CUBE)) * CRG_CUBE +
                           (size_t)(x - b->box[4] - cx * CRG_CUBE);
        return (c[bit >> 3] >> (bit & 7u)) & 1;
    }
}

/* the band cubes as the tool reads them: a patterned cube written plain and deflated reads back voxel for voxel through
 * crg_band (bits), an absent cube and points outside the box read 0, and the load counts add up */
static int crg_selftest_io(void)
{
    char dir[1024], sub[1200], path[1400];
    uint8_t *v = (uint8_t *)malloc((size_t)CRG_CUBE * CRG_CUBE * CRG_CUBE);
    int pass = 0, fails = 0;
    long z = 0, y = 0, x = 0, bad = 0;
    if (!v || ves_selftest_dir(dir, sizeof dir, "closeup_ridgegrow") != 0) {
        free(v); fprintf(stderr, "[closeup_ridgegrow] selftest: band cubes: no memory or scratch dir\n"); return 1;
    }
    for (z = 0; z < CRG_CUBE; z++) for (y = 0; y < CRG_CUBE; y++) for (x = 0; x < CRG_CUBE; x++)
        v[((size_t)z * CRG_CUBE + (size_t)y) * CRG_CUBE + (size_t)x] = (uint8_t)((z * 7 + y * 3 + x) % 5 == 0 ? 255 : 0);
    for (pass = 0; pass < 2; pass++) {
        CrgBand b;
        int q = 0;
        memset(&b, 0, sizeof b);
        snprintf(sub, sizeof sub, "%s/%s", dir, pass ? "deflate" : "plain"); ves_mkdir(sub);
        snprintf(path, sizeof path, "%s/cubes_PRED", sub); ves_mkdir(path);
        snprintf(path, sizeof path, "%s/cubes_PRED/z00128_y00000_x00256.tif", sub);
        if ((pass ? TiffIO_save_deflate(path, v, CRG_CUBE, CRG_CUBE, CRG_CUBE) : TiffIO_save(path, v, CRG_CUBE, CRG_CUBE, CRG_CUBE)) != 0) {
            fails++; continue;
        }
        b.dir = sub; b.box[0] = 128; b.box[1] = 384; b.box[2] = 0; b.box[3] = 128; b.box[4] = 256; b.box[5] = 384;  /* the 2nd cube absent */
        b.n[0] = 2; b.n[1] = 1; b.n[2] = 1;
        b.cubes = (uint8_t **)calloc(2, sizeof *b.cubes);
        if (!b.cubes) { fails++; continue; }
#ifdef _OPENMP
        for (q = 0; q < CRG_LOCKS; q++) omp_init_lock(&b.locks[q]);
#endif
        for (z = 0; z < CRG_CUBE; z++) for (y = 0; y < CRG_CUBE; y++) for (x = 0; x < CRG_CUBE; x++)
            bad += crg_band(&b, 128 + z, y, 256 + x) != (v[((size_t)z * CRG_CUBE + (size_t)y) * CRG_CUBE + (size_t)x] != 0);
        for (z = 0; z < 4; z++) bad += crg_band(&b, 256 + z, 5, 300) != 0;
        bad += crg_band(&b, 127, 5, 300) != 0;
        bad += crg_band(&b, 200, 5, 255) != 0;
        if (b.loaded != 1 || b.absent != 1) bad++;
#ifdef _OPENMP
        for (q = 0; q < CRG_LOCKS; q++) omp_destroy_lock(&b.locks[q]);
#endif
        if (b.cubes[0] && b.cubes[0] != &crg_absent && b.cubes[0] != &crg_error) free(b.cubes[0]);
        free(b.cubes);
    }
    /* A uint16 row is 256 bytes: reject its tags before reading into the 128-byte
     * buffer. A malformed existing cube must never become missing/background. */
    {
        TIFF *bad_tiff = NULL;
        uint16_t row16[CRG_CUBE] = {0};
        snprintf(path, sizeof path, "%s/uint16.tif", dir);
        bad_tiff = TIFFOpen(path, "wb");
        if (!bad_tiff) fails++;
        else {
            TIFFSetField(bad_tiff, TIFFTAG_IMAGEWIDTH, CRG_CUBE);
            TIFFSetField(bad_tiff, TIFFTAG_IMAGELENGTH, CRG_CUBE);
            TIFFSetField(bad_tiff, TIFFTAG_BITSPERSAMPLE, 16);
            TIFFSetField(bad_tiff, TIFFTAG_SAMPLESPERPIXEL, 1);
            TIFFSetField(bad_tiff, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
            TIFFSetField(bad_tiff, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK);
            for (y = 0; y < CRG_CUBE; y++) if (TIFFWriteScanline(bad_tiff, row16, (uint32_t)y, 0) < 0) fails++;
            TIFFClose(bad_tiff);
            if (crg_load(path) != &crg_error) fails++;
        }
        snprintf(path, sizeof path, "%s/truncated.tif", dir);
        if (TiffIO_save(path, v, CRG_CUBE, CRG_CUBE, 1) || crg_load(path) != &crg_error) fails++;
    }
    free(v);
    if (fails || bad) {
        fprintf(stderr, "[closeup_ridgegrow] selftest: band cubes: %ld wrong reads, %d write failures (scratch kept: %s)\n", bad, fails, dir);
        return 1;
    }
    ves_selftest_clean(dir);
    fprintf(stderr, "[closeup_ridgegrow] selftest: band cubes ok (plain and deflated cubes read back as bits; absent and outside read 0)\n");
    return 0;
}

static void *crg_read(const char *path, size_t n)
{
    FILE *f = fopen(path, "rb");
    void *buf = NULL;
    if (!f) return NULL;
    buf = malloc(n ? n : 1);
    if (buf && n && fread(buf, 1, n, f) != n) { free(buf); buf = NULL; }
    fclose(f);
    return buf;
}

static int crg_write(const char *path, const void *buf, size_t n)
{
    char tmp[2300];
    FILE *f = NULL;
    snprintf(tmp, sizeof tmp, "%s.tmp", path);
    f = fopen(tmp, "wb");
    if (!f) return -1;
    if (n && fwrite(buf, 1, n, f) != n) { fclose(f); remove(tmp); return -1; }
    if (fclose(f) != 0) { remove(tmp); return -1; }
    {   /* the new file takes the name; a reader that holds either file open for a moment (a scanner on the fresh .tmp) is
         * waited out for up to 10 s.  2026-11-11, PHerc0358 bc1467 round 5: --cgrid exited 1 with no message after writing
         * its lattice and its report, and the same command passed by hand */
        int attempt = 0;
        for (attempt = 0; attempt < 100; attempt++) {
            remove(path);
            if (rename(tmp, path) == 0) return 0;
            ves_sleep_ms(100);
        }
    }
    fprintf(stderr, "ERROR: %s could not take its name from %s (in use for 10 s)\n", path, tmp);
    return -1;
}

static void crg_jstr(FILE *f, const char *s)
{
    fputc('"', f);
    for (; *s; s++) { if (*s == '\\') fputc('/', f); else if (*s == '"') fputs("\\\"", f); else fputc(*s, f); }
    fputc('"', f);
}

/* --cgrid (2026-11-06 evening; the user: "after cracks, reapply SLIM or something to get distortion down again"): a close-up
 * surface (the grown union) onto the close-up engine's lattice, written as ink_closeup's grid file (CloseupGrid_save's
 * format "VESCGRD1": ni, nj, nvalid; u0, v0, h; meta; per valid node its index, state, chart, component, pos, nrm) so the
 * engine's own SLIM runs on it: ink_closeup <config> --reflatten <out>_grid.cgrid.  The lattice: spacing h, phased on the
 * surface's own lattice (the median fractional position of its vertices: a close-up surface is meshed from one).  Faces
 * whose three vertices sit on the lattice (the close-up's own) are rasterised first, then the rest (the grown patch, on
 * its half-offset cells) only into nodes still empty: the patch joins the close-up through the shared lattice.  A node
 * takes the barycentric point; the kind (DATA: attr 1 or 3; else FILL) and the chart of its heaviest corner; the normal of the surface's _nrm.f32 where the surface has one (interpolated), else the lattice's
 * own (tu x tv, central differences, signed to agree with the stored normals); components by 4-connectivity.
 * meta = { adopt_first, -1 (no F0 chart), 0 (no F0) }.  The source report is copied beside it (--reflatten reads it). */
#define CRG_GRID_MAGIC "VESCGRD1"
#define CRG_GRID_DATA 1          /* a lattice node's kind: CLOSEUP_NODE_DATA (measured papyrus) */
#define CRG_GRID_FILL 2          /* ... CLOSEUP_NODE_FILL (a membrane) */
#define CRG_CUT_ON_VOX 3.0       /* a point of --cgrid's cut lies this near a vertex of the surface, or the cut is not this surface's */
#define CRG_CGRID_AGREE_VOX 1.0     /* an outline node continued from two faces is kept when their points agree within this */

/* A lattice node inside a face: DATA or FILL?  It takes the kind of the face's corner it lies nearest (its heaviest
 * barycentric weight), as it takes that corner's chart.  The rule was "DATA only when all three corners are": every time a
 * surface went onto a lattice each membrane grew by the faces round it (measured 2026-11-10, PHerc0358 bc1467, seven
 * flattening passes: membrane 0.12 -> 0.48 M vox^2, the fill's measured area 10.36 -> 10.09 M vox^2).  Returns the corner. */
static int crg_cgrid_node_kind(double l0, double l1, double l2, const uint8_t a[3], uint8_t *kind)
{
    const int best = l0 >= l1 && l0 >= l2 ? 0 : l1 >= l2 ? 1 : 2;
    *kind = (uint8_t)(a[best] == 1 || a[best] == 3 ? 1 : 2);       /* CLOSEUP_NODE_DATA : CLOSEUP_NODE_FILL */
    return best;
}

/* The lattice keeps the surface's outline.  A node is valid when a face covers it, and the engine meshes a lattice quad
 * when its four nodes are valid; so every quad the outline crosses is lost, half a cell of surface on average, each time a
 * surface is put on a lattice (measured 2026-11-10, PHerc0358 bc1467: 0.13% of the accepted papyrus per flattening pass,
 * 0.65% after four rounds).  Here every quad whose CENTRE a face covers keeps its four nodes: a node no face covers takes
 * the linear continuation of that face (its plane, at most a cell beyond its edge), and the kind and chart of the face's
 * corner nearest it (crg_cgrid_node_kind).  A node that two or four such quads share is kept only when their faces' continuations agree
 * within CRG_CGRID_AGREE_VOX: across a step the quads stay open, as before.  So the lattice's outline lies on the
 * surface's, half a cell either side, instead of half a cell inside it.
 * state / pos / nchart: the lattice as the node raster left it; aligned as in crg_cgrid (faces on the lattice first).
 * Returns the nodes added, *refused the nodes left for a disagreement; SIZE_MAX on no memory. */
static size_t crg_cgrid_keep_outline(const float *verts, const double *uv, const int32_t *faces, size_t nf, const uint8_t *attr, const int32_t *chart,
                                     const uint8_t *aligned, double u0, double v0, double h, size_t ni, size_t nj, double max_stretch, uint8_t *state,
                                     float *pos, int32_t *nchart, size_t *refused, size_t *thrown)
{
    const size_t nn = ni * nj;
    int32_t *qface = (int32_t *)malloc((nn ? nn : 1) * sizeof *qface);
    uint8_t *add = (uint8_t *)calloc(nn ? nn : 1, 1);
    float *apos = NULL;
    int32_t *achart = NULL;
    size_t k = 0, f = 0, added = 0, cap = 0, na = 0;
    uint32_t *aidx = NULL;
    int pass = 0;
    *refused = 0; *thrown = 0;
    if (!qface || !add) { free(qface); free(add); return SIZE_MAX; }
    for (k = 0; k < nn; k++) qface[k] = -1;
    for (pass = 0; pass < 2; pass++)
        for (f = 0; f < nf; f++) {
            const int32_t *F = &faces[3 * f];
            const int on = aligned[F[0]] && aligned[F[1]] && aligned[F[2]];
            double ua = 0, va = 0, ub = 0, vb = 0, uc = 0, vc = 0, det = 0;
            long i0 = 0, i1 = 0, j0 = 0, j1 = 0, i = 0, j = 0;
            if ((pass == 0) != (on != 0)) continue;
            ua = uv[2 * (size_t)F[0]]; va = uv[2 * (size_t)F[0] + 1]; ub = uv[2 * (size_t)F[1]]; vb = uv[2 * (size_t)F[1] + 1];
            uc = uv[2 * (size_t)F[2]]; vc = uv[2 * (size_t)F[2] + 1];
            det = (ub - ua) * (vc - va) - (uc - ua) * (vb - va);
            if (fabs(det) < 1e-12) continue;
            if (max_stretch > 0.0) {
                const float *A = &verts[3 * (size_t)F[0]], *B = &verts[3 * (size_t)F[1]], *C = &verts[3 * (size_t)F[2]];
                const double e1[3] = { (double)B[0] - A[0], (double)B[1] - A[1], (double)B[2] - A[2] };
                const double e2[3] = { (double)C[0] - A[0], (double)C[1] - A[1], (double)C[2] - A[2] };
                const double cx = e1[1] * e2[2] - e1[2] * e2[1], cy = e1[2] * e2[0] - e1[0] * e2[2], cz = e1[0] * e2[1] - e1[1] * e2[0];
                const double a3 = 0.5 * sqrt(cx * cx + cy * cy + cz * cz), a2 = 0.5 * fabs(det);
                if (a2 > max_stretch * a3 || a3 > max_stretch * a2) continue;
            }
            /* quad (i, j) spans nodes i..i+1, j..j+1; its centre is at (u0 + h (i + 0.5), v0 + h (j + 0.5)) */
            i0 = (long)ceil((fmin(ua, fmin(ub, uc)) - u0) / h - 0.5 - 1e-9); i1 = (long)floor((fmax(ua, fmax(ub, uc)) - u0) / h - 0.5 + 1e-9);
            j0 = (long)ceil((fmin(va, fmin(vb, vc)) - v0) / h - 0.5 - 1e-9); j1 = (long)floor((fmax(va, fmax(vb, vc)) - v0) / h - 0.5 + 1e-9);
            for (j = j0; j <= j1; j++)
                for (i = i0; i <= i1; i++) {
                    const double pu2 = u0 + h * ((double)i + 0.5), pv2 = v0 + h * ((double)j + 0.5);
                    const double l1 = ((pu2 - ua) * (vc - va) - (uc - ua) * (pv2 - va)) / det;
                    const double l2 = ((ub - ua) * (pv2 - va) - (pu2 - ua) * (vb - va)) / det, l0 = 1.0 - l1 - l2;
                    if (i < 0 || j < 0 || (size_t)i + 1 >= ni || (size_t)j + 1 >= nj) continue;
                    if (l0 < -1e-6 || l1 < -1e-6 || l2 < -1e-6) continue;
                    if (qface[(size_t)j * ni + (size_t)i] < 0) qface[(size_t)j * ni + (size_t)i] = (int32_t)f;
                }
        }
    for (k = 0; k < nn; k++) {                 /* the nodes no face covers that a covered quad needs */
        const size_t i = k % ni, j = k / ni;
        double sum[3] = { 0, 0, 0 }, first[3] = { 0, 0, 0 };
        int32_t ch = -1;
        int n = 0, q = 0, all_data = 1, agree = 1, flung = 0;
        if (state[k]) continue;
        for (q = 0; q < 4; q++) {
            const long qi = (long)i - (q & 1), qj = (long)j - (q >> 1);
            const int32_t *F = NULL;
            double ua = 0, va = 0, ub = 0, vb = 0, uc = 0, vc = 0, det = 0, l0 = 0, l1 = 0, l2 = 0, p[3];
            const double pu2 = u0 + h * (double)i, pv2 = v0 + h * (double)j;
            int32_t fq = -1;
            int c = 0;
            if (qi < 0 || qj < 0 || (size_t)qi + 1 >= ni || (size_t)qj + 1 >= nj) continue;
            fq = qface[(size_t)qj * ni + (size_t)qi];
            if (fq < 0) continue;
            F = &faces[3 * (size_t)fq];
            ua = uv[2 * (size_t)F[0]]; va = uv[2 * (size_t)F[0] + 1]; ub = uv[2 * (size_t)F[1]]; vb = uv[2 * (size_t)F[1] + 1];
            uc = uv[2 * (size_t)F[2]]; vc = uv[2 * (size_t)F[2] + 1];
            det = (ub - ua) * (vc - va) - (uc - ua) * (vb - va);
            l1 = ((pu2 - ua) * (vc - va) - (uc - ua) * (pv2 - va)) / det; l2 = ((ub - ua) * (pv2 - va) - (pu2 - ua) * (vb - va)) / det; l0 = 1.0 - l1 - l2;
            for (c = 0; c < 3; c++)
                p[c] = l0 * verts[3 * (size_t)F[0] + (size_t)c] + l1 * verts[3 * (size_t)F[1] + (size_t)c] + l2 * verts[3 * (size_t)F[2] + (size_t)c];
            {   /* the continuation is held to the engine's gate: a face that is a sliver on the canvas throws a node one cell
                 * away by hundreds of voxels (measured 2026-11-10, PHerc0358 bc1467: 2,432 measured vertices of a flattened
                 * surface lay over 3 voxels from every measured surface, the farthest 4,200 voxels) */
                const double cu3[3] = { ua, ub, uc }, cv3[3] = { va, vb, vc };
                double near2 = 1e300, d3 = 0.0;
                int bc = 0;
                for (c = 0; c < 3; c++) {
                    const double du = pu2 - cu3[c], dv = pv2 - cv3[c];
                    if (du * du + dv * dv < near2) { near2 = du * du + dv * dv; bc = c; }
                }
                for (c = 0; c < 3; c++) { const double dd = p[c] - (double)verts[3 * (size_t)F[bc] + (size_t)c]; d3 += dd * dd; }
                if (d3 * (double)CLOSEUP_OBS_MIN_SCALE * (double)CLOSEUP_OBS_MIN_SCALE > near2 + 1e-9) { flung = 1; continue; }
            }
            if (n == 0) {
                const uint8_t a3[3] = { attr[F[0]], attr[F[1]], attr[F[2]] };
                uint8_t kind = 2;
                memcpy(first, p, sizeof first);
                ch = chart[F[crg_cgrid_node_kind(l0, l1, l2, a3, &kind)]];
                all_data = kind == 1;
            }
            else if (sqrt((p[0] - first[0]) * (p[0] - first[0]) + (p[1] - first[1]) * (p[1] - first[1]) + (p[2] - first[2]) * (p[2] - first[2])) >
                     CRG_CGRID_AGREE_VOX) agree = 0;
            for (c = 0; c < 3; c++) sum[c] += p[c];
            n++;
        }
        if (n == 0) { *thrown += (size_t)flung; continue; }
        if (!agree) { (*refused)++; continue; }
        if (na == cap) {
            const size_t cap2 = cap ? 2 * cap : 4096;
            uint32_t *t1 = (uint32_t *)realloc(aidx, cap2 * sizeof *aidx);
            float *t2 = NULL;
            int32_t *t3 = NULL;
            if (!t1) { free(qface); free(add); free(aidx); free(apos); free(achart); return SIZE_MAX; }
            aidx = t1;
            t2 = (float *)realloc(apos, cap2 * 3 * sizeof *apos);
            if (!t2) { free(qface); free(add); free(aidx); free(apos); free(achart); return SIZE_MAX; }
            apos = t2;
            t3 = (int32_t *)realloc(achart, cap2 * sizeof *achart);
            if (!t3) { free(qface); free(add); free(aidx); free(apos); free(achart); return SIZE_MAX; }
            achart = t3; cap = cap2;
        }
        aidx[na] = (uint32_t)k; achart[na] = ch; add[k] = (uint8_t)(all_data ? 1 : 2);
        apos[3 * na] = (float)(sum[0] / n); apos[3 * na + 1] = (float)(sum[1] / n); apos[3 * na + 2] = (float)(sum[2] / n);
        na++;
    }
    for (k = 0; k < na; k++) {                 /* only now: a continued node is no face's cover for another */
        const size_t K = aidx[k];
        state[K] = add[K]; nchart[K] = achart[k];
        memcpy(&pos[3 * K], &apos[3 * k], 3 * sizeof *pos);
        added++;
    }
    free(qface); free(add); free(aidx); free(apos); free(achart);
    return added;
}

static int crg_selftest_cgrid_outline(void)
{
    /* a lattice of 2 px cells at (0, 0), 14 x 10 nodes.  Sheet A: the flat rectangle u 2.9..12.6, v 2.6..9.4 at height 0 (two
     * faces).  Its outline crosses the lattice's cells: without the continuation the quads with four covered nodes span
     * u 4..12, v 4..8 (8 quads); with it every quad whose centre the sheet covers is whole (u 2..12 x v 2..10, 20 quads), and
     * the continued nodes lie on the sheet's plane.  Sheet B: A up to u 7.5 beside a second rectangle from u 8.5, 3 voxels
     * higher: the nodes at u 8 between them would be continued from both, 3 voxels apart, and are refused */
    enum { NI = 14, NJ = 10, NN = NI * NJ };
    const double uvA[8] = { 2.9, 2.6, 12.6, 2.6, 12.6, 9.4, 2.9, 9.4 };
    float vertsA[12], vertsB[24], pos[NN * 3];
    double uvB[16];
    const int32_t facesA[6] = { 0, 1, 2, 0, 2, 3 }, facesB[12] = { 0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7 };
    const uint8_t attr[8] = { 1, 1, 1, 1, 1, 1, 1, 1 }, aligned[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    const int32_t chart[8] = { 7, 7, 7, 7, 9, 9, 9, 9 };
    uint8_t state[NN];
    int32_t nchart[NN];
    size_t k = 0, added = 0, refused = 0, thrown = 0, bad = 0, quads0 = 0, quads1 = 0, refusedB = 0, addedB = 0, thrownC = 0, addedC = 0;
    int pass = 0;
    {   /* a node's kind is its nearest corner's: a membrane neither grows nor shrinks when its surface goes onto a lattice */
        const uint8_t dd[3] = { 1, 3, 1 }, df[3] = { 1, 2, 2 }, fd[3] = { 2, 1, 1 };
        uint8_t kind = 0;
        bad += crg_cgrid_node_kind(0.4, 0.3, 0.3, dd, &kind) != 0 || kind != 1;
        bad += crg_cgrid_node_kind(0.5, 0.3, 0.2, df, &kind) != 0 || kind != 1;      /* nearest the measured corner */
        bad += crg_cgrid_node_kind(0.2, 0.5, 0.3, df, &kind) != 1 || kind != 2;      /* nearest a membrane corner */
        bad += crg_cgrid_node_kind(0.6, 0.2, 0.2, fd, &kind) != 0 || kind != 2;
    }
    for (k = 0; k < 4; k++) { vertsA[3 * k] = 0.0f; vertsA[3 * k + 1] = (float)uvA[2 * k + 1]; vertsA[3 * k + 2] = (float)uvA[2 * k]; }
    for (pass = 0; pass < 2; pass++) {
        const float *verts = pass == 0 ? vertsA : vertsB;
        const double *uv = pass == 0 ? uvA : uvB;
        const int32_t *faces = pass == 0 ? facesA : facesB;
        const size_t nf = pass == 0 ? 2 : 4;
        size_t q0 = 0, q1 = 0, f = 0;
        if (pass == 1) {          /* B: A narrowed to u 2.9..7.5, and a rectangle u 8.5..12.6 three voxels higher */
            const double ub[16] = { 2.9, 2.6, 7.5, 2.6, 7.5, 9.4, 2.9, 9.4, 8.5, 2.6, 12.6, 2.6, 12.6, 9.4, 8.5, 9.4 };
            memcpy(uvB, ub, sizeof uvB);
            for (k = 0; k < 8; k++) { vertsB[3 * k] = k < 4 ? 0.0f : 3.0f; vertsB[3 * k + 1] = (float)uvB[2 * k + 1]; vertsB[3 * k + 2] = (float)uvB[2 * k]; }
        }
        memset(state, 0, sizeof state); memset(pos, 0, sizeof pos);
        for (k = 0; k < NN; k++) nchart[k] = -1;
        for (f = 0; f < nf; f++)             /* the node raster, as crg_cgrid's: a node a face covers */
            for (k = 0; k < NN; k++) {
                const int32_t *F = &faces[3 * f];
                const double pu = 2.0 * (double)(k % NI), pv = 2.0 * (double)(k / NI);
                const double ua = uv[2 * F[0]], va = uv[2 * F[0] + 1], ub2 = uv[2 * F[1]], vb = uv[2 * F[1] + 1], uc = uv[2 * F[2]], vc = uv[2 * F[2] + 1];
                const double det = (ub2 - ua) * (vc - va) - (uc - ua) * (vb - va);
                const double l1 = ((pu - ua) * (vc - va) - (uc - ua) * (pv - va)) / det, l2 = ((ub2 - ua) * (pv - va) - (pu - ua) * (vb - va)) / det;
                if (state[k] || l1 < -1e-6 || l2 < -1e-6 || 1.0 - l1 - l2 < -1e-6) continue;
                state[k] = 1; nchart[k] = chart[F[0]];
                pos[3 * k] = verts[3 * F[0]]; pos[3 * k + 1] = (float)pv; pos[3 * k + 2] = (float)pu;
            }
        for (k = 0; k < NN; k++) if (k % NI + 1 < NI && k / NI + 1 < NJ) q0 += state[k] && state[k + 1] && state[k + NI] && state[k + NI + 1];
        added = crg_cgrid_keep_outline(verts, uv, faces, nf, attr, chart, aligned, 0.0, 0.0, 2.0, NI, NJ, 0.0, state, pos, nchart, &refused, &thrown);
        if (thrown != 0) bad++;
        for (k = 0; k < NN; k++) if (k % NI + 1 < NI && k / NI + 1 < NJ) q1 += state[k] && state[k + 1] && state[k + NI] && state[k + NI + 1];
        if (pass == 0) {
            quads0 = q0; quads1 = q1;
            if (added == SIZE_MAX || refused != 0) bad++;
            for (k = 0; k < NN; k++) {       /* every node lies on the sheet's plane at its own canvas place, with its chart */
                if (!state[k]) continue;
                bad += fabs((double)pos[3 * k]) > 1e-4 || fabs((double)pos[3 * k + 1] - 2.0 * (double)(k / NI)) > 1e-4 ||
                       fabs((double)pos[3 * k + 2] - 2.0 * (double)(k % NI)) > 1e-4 || nchart[k] != 7 || state[k] != 1;
            }
            if (q0 != 8 || q1 != 20) bad++;  /* u 4..12 x v 4..8 = 4 x 2; centres in u 2.9..12.6 x v 2.6..9.4 = 5 x 4 (u 2..12, v 2..10) */
        } else {
            addedB = added; refusedB = refused;
            if (added == SIZE_MAX || refused != 5) bad++;
            for (k = 0; k < NN; k++) bad += state[k] && k % NI == 4;          /* no node at u 8 joins the two sheets */
        }
    }
    {   /* C: one face over the centre of the quad (4..6, 4..6), its canvas corners (4.2, 4.2), (5.8, 4.2), (5.0, 5.8): on the canvas
         * 1.6 px wide, in 3-D 160 voxels long.  Its plane a cell away is over a hundred voxels off: no node is continued */
        const double uvC[6] = { 4.2, 4.2, 5.8, 4.2, 5.0, 5.8 };
        const float vertsC[9] = { 0.0f, 4.2f, 4.2f,  0.0f, 4.2f, 164.2f,  0.0f, 5.8f, 84.2f };
        const int32_t facesC[3] = { 0, 1, 2 };
        memset(state, 0, sizeof state); memset(pos, 0, sizeof pos);
        for (k = 0; k < NN; k++) nchart[k] = -1;
        addedC = crg_cgrid_keep_outline(vertsC, uvC, facesC, 1, attr, chart, aligned, 0.0, 0.0, 2.0, NI, NJ, 0.0, state, pos, nchart, &refused, &thrownC);
        if (addedC != 0 || thrownC != 4) bad++;
        for (k = 0; k < NN; k++) bad += state[k] != 0;
    }
    fprintf(stderr, "[closeup_ridgegrow] selftest: the lattice keeps the outline: whole quads %zu -> %zu of a sheet 9.7 x 6.8 px (20 hold its centre); beside a "
                    "sheet 3 vox higher %zu nodes continued, %zu refused; a face 100 x longer in 3-D than on the canvas continues %zu nodes (%zu thrown "
                    "too far); %zu wrong: %s\n", quads0, quads1, addedB, refusedB, addedC, thrownC, bad, bad ? "FAILED" : "ok");
    return bad != 0;
}

/* The close-up engine's gate, in advance.  The engine takes a face of a surface as an observation only while the map's
 * singular values stay within CLOSEUP_OBS_MIN_SCALE .. CLOSEUP_OBS_MAX_SCALE (closeup_surface.c), and it derives nothing from
 * a FILL node; what the gate cuts off stays as an island, and the export bridges no hole that borders two pieces.  Here, on
 * the lattice the engine is about to flatten: a DATA node of the fill (chart `label`, the lay's) at a lattice triangle of
 * three DATA nodes that the gate would refuse becomes a FILL node, and so does a DATA node of the fill that then holds no
 * quad of four DATA nodes in one piece with an accepted DATA node (to a fixed point).  Nothing moves and nothing is removed:
 * the node is a membrane from here on.  The accepted papyrus is never touched.  Measured 2026-11-10 (PHerc0358 bc1467, the
 * flattened round f5s8): the gate refuses 30,222 of the fill's 5,488,980 faces (0.94% of its area) in 97 places, and
 * without them 431 islands of the fill stand alone.
 * With accepted (not NULL) the accepted nodes of a triangle of three accepted DATA nodes that the gate would refuse become
 * FILL nodes as well: two parts of the accepted close-up that abut on the lattice at a jump (measured 2026-11-10, PHerc0358
 * bc1467 on its own points, round q7: 2,566 such pairs at 4,051 nodes, the farthest 70 cells apart; the engine tears there,
 * and draft 4f886b had 12 pieces beside the sheet and 3 holes its export could not bridge).
 * Returns 0 (-1: no memory); *refused the nodes at refused triangles, *islands the nodes cut off. */
static int crg_cgrid_gate(uint8_t *state, const float *pos, const int32_t *nchart, size_t ni, size_t nj, double h, int32_t label, size_t *refused,
                          size_t *islands, size_t *accepted)
{
    static const int tri[2][3] = { { 0, 1, 2 }, { 3, 2, 1 } };      /* a quad's two triangles: legs of one cell along u and along v */
    const size_t nn = ni * nj;
    uint8_t *mark = (uint8_t *)calloc(nn ? nn : 1, 1), *flag = (uint8_t *)malloc(nn ? nn : 1);
    int32_t *parent = (int32_t *)malloc((nn ? nn : 1) * sizeof *parent);
    size_t i = 0, j = 0, k = 0;
    *refused = *islands = 0;
    if (accepted) *accepted = 0;
    if (!mark || !flag || !parent || nn > (size_t)INT32_MAX) { free(mark); free(flag); free(parent); return -1; }
    for (j = 0; j + 1 < nj; j++)
        for (i = 0; i + 1 < ni; i++) {
            const size_t a = j * ni + i, q[4] = { a, a + 1, a + ni, a + ni + 1 };
            int t = 0;
            for (t = 0; t < 2; t++) {
                const size_t A = q[tri[t][0]], B = q[tri[t][1]], C = q[tri[t][2]];
                double eu[3], ev[3], g11 = 0.0, g12 = 0.0, g22 = 0.0, mean = 0.0, dev = 0.0, s1 = 0.0, s2 = 0.0;
                int c = 0;
                int none_fill = 0;
                if (state[A] != 1 || state[B] != 1 || state[C] != 1) continue;
                none_fill = nchart[A] != label && nchart[B] != label && nchart[C] != label;
                if (none_fill && !accepted) continue;
                for (c = 0; c < 3; c++) {
                    eu[c] = ((double)pos[3 * B + (size_t)c] - pos[3 * A + (size_t)c]) / h; ev[c] = ((double)pos[3 * C + (size_t)c] - pos[3 * A + (size_t)c]) / h;
                    g11 += eu[c] * eu[c]; g12 += eu[c] * ev[c]; g22 += ev[c] * ev[c];
                }
                mean = 0.5 * (g11 + g22); dev = sqrt(0.25 * (g11 - g22) * (g11 - g22) + g12 * g12);
                s1 = sqrt(mean + dev); s2 = mean - dev > 0.0 ? sqrt(mean - dev) : 0.0;      /* 3-D length per canvas length */
                if (s2 > 0.0 && isfinite(s1) && 1.0 / s1 >= (double)CLOSEUP_OBS_MIN_SCALE && 1.0 / s2 <= (double)CLOSEUP_OBS_MAX_SCALE) continue;
                if (none_fill) {      /* three accepted nodes: two parts of the accepted close-up abut there */
                    if (!mark[A]) mark[A] = 3;
                    if (!mark[B]) mark[B] = 3;
                    if (!mark[C]) mark[C] = 3;
                    continue;
                }
                if (nchart[A] == label) mark[A] = 1;
                if (nchart[B] == label) mark[B] = 1;
                if (nchart[C] == label) mark[C] = 1;
            }
        }
    for (k = 0; k < nn; k++) {
        if (mark[k] == 1) { state[k] = 2; (*refused)++; }
        else if (mark[k] == 3) { state[k] = 2; (*accepted)++; mark[k] = 1; }
    }
    for (;;) {                                  /* islands of the fill, to a fixed point */
        size_t now = 0;
        memset(flag, 0, nn);
        for (k = 0; k < nn; k++) parent[k] = (int32_t)k;
        for (j = 0; j + 1 < nj; j++)
            for (i = 0; i + 1 < ni; i++) {
                const size_t a = j * ni + i, q[4] = { a, a + 1, a + ni, a + ni + 1 };
                size_t ra = a;
                int c = 0;
                if (state[q[0]] != 1 || state[q[1]] != 1 || state[q[2]] != 1 || state[q[3]] != 1) continue;
                while ((size_t)parent[ra] != ra) { parent[ra] = parent[(size_t)parent[ra]]; ra = (size_t)parent[ra]; }
                for (c = 0; c < 4; c++) {
                    size_t rb = q[c];
                    while ((size_t)parent[rb] != rb) { parent[rb] = parent[(size_t)parent[rb]]; rb = (size_t)parent[rb]; }
                    flag[q[c]] |= 1;
                    if (rb != ra) parent[rb] = (int32_t)ra;
                }
            }
        for (k = 0; k < nn; k++) {
            size_t r = k;
            if (!(flag[k] & 1) || nchart[k] == label) continue;
            while ((size_t)parent[r] != r) { parent[r] = parent[(size_t)parent[r]]; r = (size_t)parent[r]; }
            flag[r] |= 2;
        }
        for (k = 0; k < nn; k++) {
            size_t r = k;
            if (state[k] != 1 || nchart[k] != label) continue;
            while ((size_t)parent[r] != r) { parent[r] = parent[(size_t)parent[r]]; r = (size_t)parent[r]; }
            if ((flag[k] & 1) && (flag[r] & 2)) continue;
            mark[k] = 2;
        }
        for (k = 0; k < nn; k++) if (mark[k] == 2) { state[k] = 2; mark[k] = 1; now++; }
        if (!now) break;
        *islands += now;
    }
    free(mark); free(flag); free(parent);
    return 0;
}

/* The lattice holds measured papyrus only (SHEET_LAY_CGRID_MEMBRANES 0): every FILL node is left out.  Returns their
 * number. */
static size_t crg_cgrid_drop_fill(uint8_t *state, int32_t *nchart, size_t nn)
{
    size_t k = 0, dropped = 0;
    for (k = 0; k < nn; k++) if (state[k] == 2) { state[k] = 0; nchart[k] = -1; dropped++; }
    return dropped;
}

/* The lay's chart of a surface, from the report beside it ("patch_label"); -1 when the surface has none. */
static int32_t crg_report_patch_label(const char *stem)
{
    char path[2300], *text = NULL, *at = NULL;
    FILE *f = NULL;
    long n = 0, v = -1;
    snprintf(path, sizeof path, "%s_surface_report.json", stem);
    f = fopen(path, "rb");
    if (!f) return -1;
    if (fseek(f, 0, SEEK_END) != 0 || (n = ftell(f)) <= 0 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return -1; }
    text = (char *)malloc((size_t)n + 1);
    if (!text || fread(text, 1, (size_t)n, f) != (size_t)n) { fclose(f); free(text); return -1; }
    fclose(f);
    text[n] = 0;
    at = strstr(text, "\"patch_label\"");
    if (at && (at = strchr(at, ':')) != NULL) v = strtol(at + 1, NULL, 10);
    free(text);
    return v > 0 && v <= INT32_MAX ? (int32_t)v : -1;
}

/* A string of the surface's report ("<key>": "<value>"), unescaped as far as crg_jstr escapes.  1 when found. */
static int crg_report_string(const char *stem, const char *key, char *out, size_t n)
{
    char path[2300], pat[128];
    char *text = NULL;
    const char *at = NULL;
    size_t len = 0, w = 0;
    FILE *f = NULL;
    long sz = 0;
    int ok = 0;
    snprintf(path, sizeof path, "%s_surface_report.json", stem);
    snprintf(pat, sizeof pat, "\"%s\"", key);
    f = fopen(path, "rb");
    if (!f) return 0;
    if (fseek(f, 0, SEEK_END) == 0 && (sz = ftell(f)) > 0 && fseek(f, 0, SEEK_SET) == 0) {
        text = (char *)malloc((size_t)sz + 1);
        if (text) { len = fread(text, 1, (size_t)sz, f); text[len] = 0; }
    }
    fclose(f);
    if (!text) return 0;
    at = strstr(text, pat);
    if (at && (at = strchr(at + strlen(pat), ':')) != NULL && (at = strchr(at, '"')) != NULL) {
        for (at++; *at && *at != '"' && w + 1 < n; at++) {
            if (*at == '\\' && at[1]) at++;
            out[w++] = *at;
        }
        ok = *at == '"' && w > 0;
    }
    out[w] = 0;
    free(text);
    return ok;
}

static long crg_cgrid_reanchor(const char *refstem, int32_t label, int32_t fill_from, size_t nn, uint8_t *state, float *pos, int32_t *nchart, size_t *checked,
                               size_t *off);

/* An integer of the surface's report ("<key>": <n>); the fallback when the report or the key is missing. */
static long crg_report_long(const char *stem, const char *key, long fallback)
{
    char path[2300], pat[128];
    char *text = NULL;
    const char *at = NULL;
    size_t len = 0;
    FILE *f = NULL;
    long sz = 0, v = fallback;
    snprintf(path, sizeof path, "%s_surface_report.json", stem);
    snprintf(pat, sizeof pat, "\"%s\"", key);
    f = fopen(path, "rb");
    if (!f) return fallback;
    if (fseek(f, 0, SEEK_END) == 0 && (sz = ftell(f)) > 0 && fseek(f, 0, SEEK_SET) == 0) {
        text = (char *)malloc((size_t)sz + 1);
        if (text) { len = fread(text, 1, (size_t)sz, f); text[len] = 0; }
    }
    fclose(f);
    if (!text) return fallback;
    at = strstr(text, pat);
    if (at && (at = strchr(at + strlen(pat), ':')) != NULL) v = strtol(at + 1, NULL, 10);
    free(text);
    return v;
}

/* The lattice holds one piece (the lay's "islands_out"): every 4-connected component of valid nodes other than the
 * largest is left out.  The close-up engine joins no two components of a surface (mere grid adjacency never merges
 * them), so such a component stands beside the sheet as a piece of its own (measured 2026-11-10, PHerc0358 draft 63884b:
 * each of its 9 pieces beside the sheet was a component of 16 to 158 nodes of the lattice; 2,341 nodes in 722 components).
 * Returns the nodes left out (SIZE_MAX: no memory); *pieces the components left out. */
static size_t crg_cgrid_drop_islands(uint8_t *state, int32_t *nchart, size_t ni, size_t nj, size_t *pieces)
{
    const size_t nn = ni * nj;
    int32_t *lab = (int32_t *)malloc((nn ? nn : 1) * sizeof *lab), *stack = (int32_t *)malloc((nn ? nn : 1) * sizeof *stack);
    size_t k = 0, best = 0, dropped = 0, ncomp = 0;
    int32_t keep = -1;
    *pieces = 0;
    if (!lab || !stack || nn > (size_t)INT32_MAX) { free(lab); free(stack); return SIZE_MAX; }
    for (k = 0; k < nn; k++) lab[k] = -1;
    for (k = 0; k < nn; k++) {
        size_t top = 0, count = 0;
        if (!state[k] || lab[k] >= 0) continue;
        lab[k] = (int32_t)ncomp; stack[top++] = (int32_t)k;
        while (top) {
            const size_t a = (size_t)stack[--top], i = a % ni, j = a / ni;
            count++;
            if (i > 0 && state[a - 1] && lab[a - 1] < 0) { lab[a - 1] = (int32_t)ncomp; stack[top++] = (int32_t)(a - 1); }
            if (i + 1 < ni && state[a + 1] && lab[a + 1] < 0) { lab[a + 1] = (int32_t)ncomp; stack[top++] = (int32_t)(a + 1); }
            if (j > 0 && state[a - ni] && lab[a - ni] < 0) { lab[a - ni] = (int32_t)ncomp; stack[top++] = (int32_t)(a - ni); }
            if (j + 1 < nj && state[a + ni] && lab[a + ni] < 0) { lab[a + ni] = (int32_t)ncomp; stack[top++] = (int32_t)(a + ni); }
        }
        if (count > best) { best = count; keep = (int32_t)ncomp; }
        ncomp++;
    }
    for (k = 0; k < nn; k++) if (state[k] && lab[k] != keep) { state[k] = 0; nchart[k] = -1; dropped++; }
    *pieces = ncomp ? ncomp - 1 : 0;
    free(lab); free(stack);
    return dropped;
}

/* One cut through the fill, for the re-flattening to open (the user, 2026-11-11, on the PHerc0358 line-135 draft whose
 * new papyrus did not line up with the accepted writing beside it: "even if we then need to re-introduce a cut (one!) in
 * the new material").  The lattice nodes along the line through the given lattice points -- consecutive points joined by a
 * digital line, each step to one of the 8 neighbours -- and those within `half` nodes of it either way (the kerf,
 * crg_cut_kerf_half; 0: the line alone, a slit one node wide) are left out, so that no two nodes either side of the line
 * are neighbours and no quad joins them.  A node goes outright (never moved part-way).  Only the re-run's own papyrus
 * (chart >= label) and FILL nodes go.  A node of the accepted close-up ON THE LINE refuses the whole cut and nothing
 * changes: the cut runs through the new material only.  Accepted nodes beside the line, inside the kerf, stay where they
 * are and are counted (*accepted_beside): the accepted papyrus is never taken out.  Empty places are passed over (the
 * line may leave the sheet: the bay it re-opens).  pts [2 npts]: i, j.
 * Returns the nodes left out; SIZE_MAX when refused (*accepted_on_line the accepted nodes on the line) or on a point
 * outside the lattice or a negative kerf (*accepted_on_line 0). */
#define CRG_CUT_MARK 0x80u       /* crg_cut_walk's passing mark on a node's kind: an accepted node already counted */

/* mode 0: the accepted nodes within `half` of the line are marked and counted, once each; 1: the marks come off; 2: the
 * re-run's own nodes and the FILL nodes within `half` of the line go, counted, and the accepted ones stay */
static void crg_cut_walk(uint8_t *state, int32_t *nchart, size_t ni, size_t nj, const long *pts, size_t npts, long half, int32_t label, int mode,
                         size_t *n)
{
    size_t p = 0;
    for (p = 0; p < npts; p++) {
        const long i1 = pts[2 * p], j1 = pts[2 * p + 1];
        long i = p ? pts[2 * p - 2] : i1, j = p ? pts[2 * p - 1] : j1;
        const long di = labs(i1 - i), dj = labs(j1 - j), si = i < i1 ? 1 : -1, sj = j < j1 ? 1 : -1;
        long err = di - dj;
        for (;;) {                              /* Bresenham: every node of the line from the last point to this one */
            long bi = 0, bj = 0;
            for (bj = j - half; bj <= j + half; bj++)
                for (bi = i - half; bi <= i + half; bi++) {
                    size_t k = 0;
                    int accepted = 0;
                    if (bi < 0 || bj < 0 || (size_t)bi >= ni || (size_t)bj >= nj) continue;
                    k = (size_t)bj * ni + (size_t)bi;
                    if (!state[k]) continue;
                    accepted = (state[k] & 0x7Fu) == (unsigned)CRG_GRID_DATA && !(label > 0 && nchart[k] >= label);
                    if (mode == 0) {
                        if (accepted && !(state[k] & CRG_CUT_MARK)) { state[k] = (uint8_t)(state[k] | CRG_CUT_MARK); (*n)++; }
                    } else if (mode == 1) state[k] = (uint8_t)(state[k] & 0x7Fu);
                    else if (!accepted) { state[k] = 0; nchart[k] = -1; (*n)++; }
                }
            if (i == i1 && j == j1) break;
            {
                const long e2 = 2 * err;
                if (e2 > -dj) { err -= dj; i += si; }
                if (e2 < di) { err += di; j += sj; }
            }
        }
    }
}

static size_t crg_cgrid_cut(uint8_t *state, int32_t *nchart, size_t ni, size_t nj, const long *pts, size_t npts, long half, int32_t label,
                            size_t *accepted_on_line, size_t *accepted_beside)
{
    size_t gone = 0, p = 0, unused = 0;
    *accepted_on_line = 0; *accepted_beside = 0;
    if (half < 0) return SIZE_MAX;
    for (p = 0; p < npts; p++)
        if (pts[2 * p] < 0 || pts[2 * p + 1] < 0 || (size_t)pts[2 * p] >= ni || (size_t)pts[2 * p + 1] >= nj) return SIZE_MAX;
    crg_cut_walk(state, nchart, ni, nj, pts, npts, 0, label, 0, accepted_on_line);      /* is the line free of the accepted papyrus? */
    crg_cut_walk(state, nchart, ni, nj, pts, npts, 0, label, 1, &unused);
    if (*accepted_on_line) return SIZE_MAX;
    crg_cut_walk(state, nchart, ni, nj, pts, npts, half, label, 0, accepted_beside);    /* the accepted papyrus the kerf passes over */
    crg_cut_walk(state, nchart, ni, nj, pts, npts, half, label, 1, &unused);
    crg_cut_walk(state, nchart, ni, nj, pts, npts, half, label, 2, &gone);              /* the nodes go */
    return gone;
}

/* The kerf of --cgrid's cut, in lattice nodes either side of its line.  The close-up engine re-flattens on a lattice
 * kstep = CLOSEUP_FLAT_PX / h nodes coarse (cs_flatten_slim, closeup_surface.c), and an empty coarse node is continued
 * from the sheet when valid nodes lie within kstep of it (the fringe, cs_fringe_node): the two sides of a cut come apart
 * in that lattice only where a coarse node has no valid node within kstep.  The kerf therefore reaches kstep plus half of
 * kstep (rounded up) either side: the nodes within half a kstep of the line then stand alone, a band over kstep nodes
 * wide, which holds a coarse node in every coarse row or column the line crosses.  At h = 2 px: 6 either side, 13
 * nodes, 26 px.
 * MEASURED 2026-11-11 on PHerc0358 line 135 (bc1467, round 5): two cuts one node wide, 726 and 203 nodes long, were
 * re-flattened to the uncut surface's own places within 0.00 px (p99; max 0.5 px) -- the engine never saw them, and "the
 * cut stayed shut" said nothing about the papyrus. */
static long crg_cut_kerf_half(double h)
{
    long kstep = (long)floor((double)CLOSEUP_FLAT_PX / h + 0.5);
    if (kstep < 1) kstep = 1;
    return kstep + (kstep + 1) / 2;
}

static int crg_selftest_cgrid_cut(void)
{
    /* a 16 x 10 lattice: columns 0..3 the accepted close-up (chart 7), the rest the re-run's papyrus (chart 99), node
     * (12, 7) a FILL node of chart 7 (a membrane under an accepted chart), column 15 rows 0..1 empty.
     * 1: a line from (15, 4) to (5, 4): 11 nodes go; the nodes above and below it are no neighbours through it.
     * 2: a diagonal (14, 0) -> (6, 8): 9 nodes; either side of a diagonal step no node is left that touches both.
     * 3: a line that reaches the accepted papyrus, (8, 2) -> (2, 2): refused, 2 accepted nodes on it, nothing changes.
     * 4: a polyline over the empty places and the FILL node: (15, 0) -> (15, 1) -> (12, 7): the empty ones are passed
     *    over, the FILL node goes although its chart is the accepted one's.
     * 5: a point outside the lattice: refused, nothing changes.
     * 6: a lattice of the fill alone, cut from edge to edge: two pieces */
    enum { TW = 16, TH = 10, TN = TW * TH };
    uint8_t state[TN], was[TN];
    int32_t chart[TN];
    size_t k = 0, gone = 0, acc = 99, beside = 99, bad = 0;
    for (k = 0; k < TN; k++) {
        const size_t i = k % TW, j = k / TW;
        state[k] = (uint8_t)(i == 15 && j <= 1 ? 0 : CRG_GRID_DATA);
        chart[k] = !state[k] ? -1 : i <= 3 ? 7 : 99;
    }
    state[7 * TW + 12] = CRG_GRID_FILL; chart[7 * TW + 12] = 7;
    {
        const long line[4] = { 15, 4, 5, 4 };
        gone = crg_cgrid_cut(state, chart, TW, TH, line, 2, 0, 99, &acc, &beside);
        if (gone != 11 || acc != 0) bad++;
        for (k = 5; k <= 15; k++) bad += state[4 * TW + k] != 0 || chart[4 * TW + k] != -1;
        bad += state[4 * TW + 4] == 0 || state[3 * TW + 10] == 0 || state[5 * TW + 10] == 0;      /* its end's neighbour and both sides stay */
    }
    {
        const long line[4] = { 14, 0, 6, 8 };
        gone = crg_cgrid_cut(state, chart, TW, TH, line, 2, 0, 99, &acc, &beside);
        if (gone != 8 || acc != 0) bad++;                                    /* 9 nodes on it, (10, 4) went with the first line */
        for (k = 0; k <= 8; k++) bad += state[k * TW + (14 - k)] != 0;
        bad += state[0 * TW + 13] == 0 || state[1 * TW + 14] == 0;           /* the two nodes beside a step stay, and are no neighbours */
    }
    memcpy(was, state, TN);
    {
        const long line[4] = { 8, 2, 2, 2 };
        gone = crg_cgrid_cut(state, chart, TW, TH, line, 2, 0, 99, &acc, &beside);
        if (gone != SIZE_MAX || acc != 2 || memcmp(was, state, TN) != 0) bad++;
    }
    {
        const long line[6] = { 15, 0, 15, 1, 12, 7 };
        gone = crg_cgrid_cut(state, chart, TW, TH, line, 3, 0, 99, &acc, &beside);
        if (gone == SIZE_MAX || acc != 0 || state[7 * TW + 12] != 0) bad++;
    }
    memcpy(was, state, TN);
    {
        const long line[4] = { 3, 3, 16, 3 };
        gone = crg_cgrid_cut(state, chart, TW, TH, line, 2, 0, 99, &acc, &beside);
        if (gone != SIZE_MAX || acc != 0 || memcmp(was, state, TN) != 0) bad++;
    }
    {
        size_t pieces = 0;
        const long line[4] = { 8, 0, 8, 9 };
        for (k = 0; k < TN; k++) { state[k] = CRG_GRID_DATA; chart[k] = 99; }
        gone = crg_cgrid_cut(state, chart, TW, TH, line, 2, 0, 99, &acc, &beside);
        if (gone != 10 || acc != 0) bad++;
        gone = crg_cgrid_drop_islands(state, chart, TW, TH, &pieces);       /* the smaller side is the one island */
        if (pieces != 1 || gone != 7 * TH) bad++;
    }
    {   /* the kerf.  7: one node either side of (15, 4) -> (4, 4): rows 3..5 of columns 4..15 go, 36 nodes; the kerf
         *    reaches column 3, the accepted papyrus, whose 3 nodes stay and are counted.
         * 8: two nodes either side of the column (5, 0) -> (5, 9), beside the accepted papyrus all the way: columns 4..7
         *    go (40 nodes less the 12 that went with 7); column 3's 10 accepted nodes stay, counted once each although
         *    up to five squares of the kerf hold each, and no mark is left on them.
         * 9: a negative kerf: refused.  10: the kerf at the engine's coarse step: 13 nodes at 2 px a node */
        const long line[4] = { 15, 4, 4, 4 }, col[4] = { 5, 0, 5, 9 };
        for (k = 0; k < TN; k++) { state[k] = CRG_GRID_DATA; chart[k] = k % TW <= 3 ? 7 : 99; }
        gone = crg_cgrid_cut(state, chart, TW, TH, line, 2, 1, 99, &acc, &beside);
        if (gone != 36 || acc != 0 || beside != 3) bad++;
        for (k = 0; k < TN; k++) {
            const size_t i = k % TW, j = k / TW;
            bad += (state[k] == 0) != (i >= 4 && j >= 3 && j <= 5);
            bad += state[k] != 0 && state[k] != CRG_GRID_DATA;
        }
        gone = crg_cgrid_cut(state, chart, TW, TH, col, 2, 2, 99, &acc, &beside);
        if (gone != 40 - 12 || acc != 0 || beside != 10) bad++;
        for (k = 0; k < TN; k++) {
            const size_t i = k % TW, j = k / TW;
            bad += (state[k] == 0) != ((i >= 4 && i <= 7) || (i >= 4 && j >= 3 && j <= 5));
            bad += i <= 3 && (state[k] != CRG_GRID_DATA || chart[k] != 7);
        }
        memcpy(was, state, TN);
        gone = crg_cgrid_cut(state, chart, TW, TH, line, 2, -1, 99, &acc, &beside);
        if (gone != SIZE_MAX || memcmp(was, state, TN) != 0) bad++;
        if (crg_cut_kerf_half(2.0) != (long)floor(CLOSEUP_FLAT_PX / 2.0 + 0.5) + ((long)floor(CLOSEUP_FLAT_PX / 2.0 + 0.5) + 1) / 2 ||
            crg_cut_kerf_half(1e9) != 2) bad++;
    }
    fprintf(stderr, "[closeup_ridgegrow] selftest: one cut through the fill: a line of nodes and its kerf, the accepted papyrus on the line refuses "
                    "it and beside the line stays, empty places passed over, a cut from edge to edge makes two pieces; %zu wrong: %s\n", bad,
            bad ? "FAILED" : "ok");
    return bad != 0;
}

static int crg_selftest_cgrid_islands(void)
{
    /* a 12 x 8 lattice: columns 0..6 the sheet (56 nodes), column 7 empty, a block of 2 x 3 nodes at columns 8..9 rows
     * 2..4, one node at (11, 7).  The block and the node are left out (7 nodes in 2 pieces), the sheet stays.  An empty
     * lattice loses nothing; a lattice of one piece loses nothing */
    enum { TW = 12, TH = 8, TN = TW * TH };
    uint8_t state[TN];
    int32_t chart[TN];
    size_t k = 0, pieces = 99, gone = 0, bad = 0, left = 0;
    for (k = 0; k < TN; k++) {
        const size_t i = k % TW, j = k / TW;
        state[k] = (uint8_t)(i <= 6 || ((i == 8 || i == 9) && j >= 2 && j <= 4) || (i == 11 && j == 7) ? 1 : 0);
        chart[k] = state[k] ? 7 : -1;
    }
    gone = crg_cgrid_drop_islands(state, chart, TW, TH, &pieces);
    for (k = 0; k < TN; k++) {
        const size_t i = k % TW;
        bad += state[k] != (i <= 6 ? 1 : 0) || chart[k] != (i <= 6 ? 7 : -1);
        left += state[k] != 0;
    }
    if (gone != 7 || pieces != 2 || left != 56) bad++;
    gone = crg_cgrid_drop_islands(state, chart, TW, TH, &pieces);            /* one piece: nothing goes */
    if (gone != 0 || pieces != 0) bad++;
    for (k = 0; k < TN; k++) { state[k] = 0; chart[k] = -1; }
    gone = crg_cgrid_drop_islands(state, chart, TW, TH, &pieces);            /* empty: nothing goes */
    if (gone != 0 || pieces != 0) bad++;
    fprintf(stderr, "[closeup_ridgegrow] selftest: the lattice holds one piece (islands_out): 7 nodes in 2 pieces left out, the sheet's 56 kept, "
                    "%zu wrong: %s\n", bad, bad ? "FAILED" : "ok");
    return bad != 0;
}

static int crg_selftest_cgrid_gate(void)
{
    /* a 20 x 12 lattice of 2 px, flat.  Columns 0..4 accepted (chart 7), the rest the fill (chart 99); column 18 FILL
     * already, so the fill's column 19 holds no quad of DATA nodes: 12 islands.  The fill's node (11, 5) is 10 vox off the
     * sheet: it and the six other fill nodes of its triangles are refused (7).  The fill's node (5, 8), beside the accepted
     * papyrus, is 10 vox off: it and four fill nodes (5); the accepted nodes of those triangles stay DATA.  The accepted
     * node (2, 3) is 10 vox off: nothing happens */
    enum { TW = 20, TH = 12, TN = TW * TH };
    uint8_t state[TN];
    float pos[TN * 3];
    int32_t chart[TN];
    size_t k = 0, refused = 0, islands = 0, bad = 0, fill_now = 0;
    int rc = 0;
    for (k = 0; k < TN; k++) {
        const size_t i = k % TW, j = k / TW;
        state[k] = (uint8_t)(i == 18 ? 2 : 1); chart[k] = i < 5 ? 7 : 99;
        pos[3 * k] = 0.0f; pos[3 * k + 1] = (float)(2.0 * (double)j); pos[3 * k + 2] = (float)(2.0 * (double)i);
    }
    pos[3 * (5 * TW + 11)] = 10.0f; pos[3 * (8 * TW + 5)] = 10.0f; pos[3 * (3 * TW + 2)] = 10.0f;
    rc = crg_cgrid_gate(state, pos, chart, TW, TH, 2.0, 99, &refused, &islands, NULL);
    for (k = 0; k < TN; k++) {
        const size_t i = k % TW, j = k / TW;
        const int at_n = (i == 11 && j == 5) || (i == 12 && j == 5) || (i == 11 && j == 6) || (i == 10 && j == 5) || (i == 10 && j == 6) ||
                         (i == 11 && j == 4) || (i == 12 && j == 4);
        const int at_m = (i == 5 && j == 8) || (i == 6 && j == 8) || (i == 5 && j == 9) || (i == 5 && j == 7) || (i == 6 && j == 7);
        const int want = i == 18 || i == 19 || at_n || at_m ? 2 : 1;
        bad += state[k] != want;
        fill_now += state[k] == 2;
    }
    if (rc != 0 || refused != 12 || islands != 12 || fill_now != 12 + 12 + 12) bad++;
    if (crg_cgrid_drop_fill(state, chart, TN) != 36) bad++;                 /* ... and left out, every FILL node goes */
    for (k = 0; k < TN; k++) bad += state[k] == 2;
    {   /* the same lattice with the accepted nodes judged too: the accepted node (2, 3), 10 vox off, and the six accepted nodes of
         * its triangles are FILL as well */
        size_t refused2 = 0, islands2 = 0, acc2 = 0, fill2 = 0;
        for (k = 0; k < TN; k++) {
            const size_t i = k % TW, j = k / TW;
            state[k] = (uint8_t)(i == 18 ? 2 : 1); chart[k] = i < 5 ? 7 : 99;
            pos[3 * k] = 0.0f; pos[3 * k + 1] = (float)(2.0 * (double)j); pos[3 * k + 2] = (float)(2.0 * (double)i);
        }
        pos[3 * (5 * TW + 11)] = 10.0f; pos[3 * (8 * TW + 5)] = 10.0f; pos[3 * (3 * TW + 2)] = 10.0f;
        rc = crg_cgrid_gate(state, pos, chart, TW, TH, 2.0, 99, &refused2, &islands2, &acc2);
        for (k = 0; k < TN; k++) fill2 += state[k] == 2;
        if (rc != 0 || refused2 != 12 || islands2 != 12 || acc2 != 7 || fill2 != 12 + 12 + 12 + 7 || state[3 * TW + 2] != 2 || state[0] != 1) bad++;
        fprintf(stderr, "[closeup_ridgegrow] selftest: ... with the accepted nodes judged too: %zu accepted nodes at refused triangles are FILL\n", acc2);
    }
    fprintf(stderr, "[closeup_ridgegrow] selftest: the engine's gate on the lattice: %zu fill nodes at refused triangles and %zu cut off are FILL, "
                    "%zu wrong: %s\n", refused, islands, bad, bad ? "FAILED" : "ok (the accepted papyrus stays DATA)");
    return bad != 0;
}

/* The cut file of --cgrid: one point a line, three numbers, in the scroll and in the surface's own vertex order (as its
 * .vmesh stores them); '#' starts a comment.  Returns the points [3 n] (malloc), *n; NULL on an unreadable file or
 * fewer than two points. */
static double *crg_cut_read(const char *path, size_t *n)
{
    FILE *f = fopen(path, "rb");
    double *p = NULL;
    size_t cap = 0;
    char line[512];
    *n = 0;
    if (!f) return NULL;
    while (fgets(line, sizeof line, f)) {
        double a = 0.0, b = 0.0, c = 0.0;
        if (line[0] == '#' || sscanf(line, "%lf %lf %lf", &a, &b, &c) != 3) continue;
        if (*n == cap) {
            double *q = (double *)realloc(p, (cap ? 2 * cap : 256) * 3 * sizeof *p);
            if (!q) { free(p); fclose(f); *n = 0; return NULL; }
            p = q; cap = cap ? 2 * cap : 256;
        }
        p[3 * *n] = a; p[3 * *n + 1] = b; p[3 * *n + 2] = c; (*n)++;
    }
    fclose(f);
    if (*n < 2) { free(p); *n = 0; return NULL; }
    return p;
}

static int crg_cgrid(const char *stem, const char *out, double h, int32_t adopt_first, double max_stretch, const char *cut_path)
{
    char path[2300], path2[2300];
    MeshBinData m;
    uint8_t *attr = NULL, *state = NULL, *aligned = NULL;
    int32_t *chart = NULL, *nchart = NULL, *comp = NULL;
    float *snrm = NULL, *pos = NULL, *nrm = NULL;
    double *uv = NULL, *fracs = NULL, pu = 0.0, pv = 0.0, u0 = 0.0, v0 = 0.0, umin = 1e300, vmin = 1e300, umax = -1e300, vmax = -1e300;
    size_t v = 0, f = 0, k = 0, ni = 0, nj = 0, nn = 0, nvalid = 0, set0 = 0, set1 = 0, agree = 0, disagree = 0, computed = 0, skipped = 0;
    int pass = 0, rc = 1, flip = 0;
    UnionFind uf;
    Arena_T arena = NULL;
    memset(&m, 0, sizeof m);
    snprintf(path, sizeof path, "%s_surface.vmesh", stem);
    if (MeshBin_read_precise_malloc(path, &m) != 0 || (m.uv == NULL && m.uv64 == NULL) || m.nv == 0) { fprintf(stderr, "ERROR: %s\n", path); goto out; }
    snprintf(path, sizeof path, "%s_surface_attr.u8", stem); attr = (uint8_t *)crg_read(path, m.nv);
    snprintf(path, sizeof path, "%s_surface_chart.i32", stem); chart = (int32_t *)crg_read(path, m.nv * sizeof *chart);
    snprintf(path, sizeof path, "%s_surface_nrm.f32", stem); snrm = (float *)crg_read(path, m.nv * 3 * sizeof *snrm);   /* optional */
    uv = (double *)malloc(m.nv * 2 * sizeof *uv); fracs = (double *)malloc(m.nv * sizeof *fracs); aligned = (uint8_t *)malloc(m.nv);
    if (!attr || !chart || !uv || !fracs || !aligned) { fprintf(stderr, "ERROR: %s: attr / chart / memory\n", stem); goto out; }
    for (v = 0; v < m.nv; v++) {
        uv[2 * v] = MeshBin_uv(&m, 2 * v); uv[2 * v + 1] = MeshBin_uv(&m, 2 * v + 1);
        umin = fmin(umin, uv[2 * v]); umax = fmax(umax, uv[2 * v]); vmin = fmin(vmin, uv[2 * v + 1]); vmax = fmax(vmax, uv[2 * v + 1]);
    }
    for (pass = 0; pass < 2; pass++) {        /* the lattice phase: the median fractional position, u then v */
        double *ph = pass == 0 ? &pu : &pv;
        for (v = 0; v < m.nv; v++) { const double x = uv[2 * v + (size_t)pass] / h; fracs[v] = x - floor(x); }
        {   /* the median by a 1000-bin histogram (enough at 1/1000 of a cell) */
            size_t hist[1000], acc = 0, b = 0;
            memset(hist, 0, sizeof hist);
            for (v = 0; v < m.nv; v++) { b = (size_t)(fracs[v] * 1000.0); hist[b < 1000 ? b : 999]++; }
            for (b = 0; b < 1000 && acc < m.nv / 2; b++) acc += hist[b];
            *ph = ((double)b - 0.5) / 1000.0;
        }
    }
    u0 = (floor(umin / h) - 2.0 + pu) * h; v0 = (floor(vmin / h) - 2.0 + pv) * h;
    ni = (size_t)ceil((umax - u0) / h) + 3; nj = (size_t)ceil((vmax - v0) / h) + 3; nn = ni * nj;
    for (v = 0; v < m.nv; v++) {               /* on the lattice: within 0.1 cell of a node in both directions */
        const double a = (uv[2 * v] - u0) / h, b = (uv[2 * v + 1] - v0) / h;
        aligned[v] = fabs(a - floor(a + 0.5)) < 0.1 && fabs(b - floor(b + 0.5)) < 0.1;
    }
    state = (uint8_t *)calloc(nn, 1); nchart = (int32_t *)malloc(nn * sizeof *nchart); comp = (int32_t *)malloc(nn * sizeof *comp);
    pos = (float *)malloc(nn * 3 * sizeof *pos); nrm = (float *)calloc(nn * 3, sizeof *nrm);
    if (!state || !nchart || !comp || !pos || !nrm) { fprintf(stderr, "ERROR: memory for a %zu x %zu lattice\n", ni, nj); goto out; }
    for (k = 0; k < nn; k++) { nchart[k] = -1; comp[k] = -1; }
    for (pass = 0; pass < 2; pass++)
        for (f = 0; f < m.nf; f++) {
            const int32_t *F = &m.faces[3 * f];
            const int on = aligned[F[0]] && aligned[F[1]] && aligned[F[2]];
            double ua = 0, va = 0, ub = 0, vb = 0, uc = 0, vc = 0, det = 0;
            long i0 = 0, i1 = 0, j0 = 0, j1 = 0, i = 0, j = 0;
            if ((pass == 0) != (on != 0)) continue;
            ua = uv[2 * (size_t)F[0]]; va = uv[2 * (size_t)F[0] + 1]; ub = uv[2 * (size_t)F[1]]; vb = uv[2 * (size_t)F[1] + 1];
            uc = uv[2 * (size_t)F[2]]; vc = uv[2 * (size_t)F[2] + 1];
            det = (ub - ua) * (vc - va) - (uc - ua) * (vb - va);
            if (fabs(det) < 1e-12) continue;
            if (max_stretch > 0.0) {      /* a membrane over a seam is not surface (CloseupRidgegrow_raster_guarded) */
                const float *A = &m.verts[3 * (size_t)F[0]], *B = &m.verts[3 * (size_t)F[1]], *C = &m.verts[3 * (size_t)F[2]];
                const double e1[3] = { (double)B[0] - A[0], (double)B[1] - A[1], (double)B[2] - A[2] };
                const double e2[3] = { (double)C[0] - A[0], (double)C[1] - A[1], (double)C[2] - A[2] };
                const double cx = e1[1] * e2[2] - e1[2] * e2[1], cy = e1[2] * e2[0] - e1[0] * e2[2], cz = e1[0] * e2[1] - e1[1] * e2[0];
                const double a3 = 0.5 * sqrt(cx * cx + cy * cy + cz * cz), a2 = 0.5 * fabs(det);
                if (a2 > max_stretch * a3 || a3 > max_stretch * a2) { skipped++; continue; }
            }
            i0 = (long)ceil((fmin(ua, fmin(ub, uc)) - u0) / h - 1e-9); i1 = (long)floor((fmax(ua, fmax(ub, uc)) - u0) / h + 1e-9);
            j0 = (long)ceil((fmin(va, fmin(vb, vc)) - v0) / h - 1e-9); j1 = (long)floor((fmax(va, fmax(vb, vc)) - v0) / h + 1e-9);
            for (j = j0; j <= j1; j++)
                for (i = i0; i <= i1; i++) {
                    const double pu2 = u0 + h * (double)i, pv2 = v0 + h * (double)j;
                    const double l1 = ((pu2 - ua) * (vc - va) - (uc - ua) * (pv2 - va)) / det;
                    const double l2 = ((ub - ua) * (pv2 - va) - (pu2 - ua) * (vb - va)) / det, l0 = 1.0 - l1 - l2;
                    size_t K = 0;
                    int c = 0, best = 0;
                    if (i < 0 || j < 0 || (size_t)i >= ni || (size_t)j >= nj) continue;
                    if (l0 < -1e-6 || l1 < -1e-6 || l2 < -1e-6) continue;
                    K = (size_t)j * ni + (size_t)i;
                    if (state[K]) continue;
                    for (c = 0; c < 3; c++)
                        pos[3 * K + (size_t)c] = (float)(l0 * m.verts[3 * (size_t)F[0] + (size_t)c] + l1 * m.verts[3 * (size_t)F[1] + (size_t)c] +
                                                         l2 * m.verts[3 * (size_t)F[2] + (size_t)c]);
                    if (snrm) {
                        double s = 0.0;
                        for (c = 0; c < 3; c++)
                            nrm[3 * K + (size_t)c] = (float)(l0 * snrm[3 * (size_t)F[0] + (size_t)c] + l1 * snrm[3 * (size_t)F[1] + (size_t)c] +
                                                             l2 * snrm[3 * (size_t)F[2] + (size_t)c]);
                        for (c = 0; c < 3; c++) s += (double)nrm[3 * K + (size_t)c] * nrm[3 * K + (size_t)c];
                        if (s > 1e-12) { s = sqrt(s); for (c = 0; c < 3; c++) nrm[3 * K + (size_t)c] = (float)(nrm[3 * K + (size_t)c] / s); }
                    }
                    {
                        const uint8_t a3[3] = { attr[F[0]], attr[F[1]], attr[F[2]] };
                        best = crg_cgrid_node_kind(l0, l1, l2, a3, &state[K]);
                    }
                    nchart[K] = chart[F[best]];
                    if (pass == 0) set0++; else set1++;
                }
        }
    {   /* the outline keeps its place */
        size_t refused = 0, thrown = 0;
        const size_t kept = crg_cgrid_keep_outline(m.verts, uv, m.faces, m.nf, attr, chart, aligned, u0, v0, h, ni, nj, max_stretch, state, pos, nchart, &refused,
                                                   &thrown);
        if (kept == SIZE_MAX) { fprintf(stderr, "ERROR: memory for the lattice's outline\n"); goto out; }
        fprintf(stderr, "[closeup_ridgegrow] --cgrid: %zu nodes continue the surface to the quads whose centre it covers (%zu left: their sides "
                        "over %.1f vox apart; %zu left: the face's plane there lies outside the engine's gate)\n", kept, refused,
                (double)CRG_CGRID_AGREE_VOX, thrown);
    }
    {   /* the accepted papyrus keeps its own points: a fill node on the accepted close-up's surface takes its point and chart back */
        char refstem[2000];
        const int32_t rlabel = crg_report_patch_label(stem);
        if (rlabel > 0 && crg_report_string(stem, "accepted_reference_stem", refstem, sizeof refstem)) {
            size_t checked = 0, off_k = 0;
            /* the lay's "keep_fill": an earlier round's fill stays under its own chart, from this one up (crg_reanchor_nodes) */
            const long kept_from = crg_report_long(stem, "kept_fill_from_chart", 0);
            const int32_t fill_from = kept_from > 0 && kept_from < (long)rlabel ? (int32_t)kept_from : rlabel;
            const long back = crg_cgrid_reanchor(refstem, rlabel, fill_from, nn, state, pos, nchart, &checked, &off_k);
            if (back < 0) { fprintf(stderr, "ERROR: %s: the accepted reference (surface, attr, chart or memory)\n", refstem); goto out; }
            fprintf(stderr, "[closeup_ridgegrow] --cgrid: %ld of the fill's %zu nodes lie within %.1f vox of a measured face of the accepted "
                            "close-up: they take its point and its chart back (the accepted papyrus keeps its own points); %zu nodes under an "
                            "accepted chart lie on no measured face of it: FILL nodes\n", back, checked, (double)SHEET_LAY_ACCEPTED_VOX, off_k);
        }
    }
    {   /* the engine's gate, in advance: what it would refuse of the fill is a membrane (crg_cgrid_gate) */
        const int gate_on = SHEET_LAY_CGRID_GATE;
        const int32_t label = gate_on ? crg_report_patch_label(stem) : -1;
        if (label > 0) {
            size_t gated = 0, cut_off = 0, acc_gated = 0;
            const int gate_accepted = SHEET_LAY_CGRID_GATE_ACCEPTED;
            if (crg_cgrid_gate(state, pos, nchart, ni, nj, h, label, &gated, &cut_off, gate_accepted ? &acc_gated : NULL) != 0) { fprintf(stderr, "ERROR: memory for the gate\n"); goto out; }
            if (gate_accepted)
                fprintf(stderr, "[closeup_ridgegrow] --cgrid: %zu accepted nodes at triangles of three accepted nodes the engine's gate would refuse (two "
                                "parts of the accepted close-up abut there at a jump) are FILL nodes too\n", acc_gated);
            fprintf(stderr, "[closeup_ridgegrow] --cgrid: of the fill (chart %d), %zu nodes at triangles the engine's gate would refuse (scale "
                            "outside %.1f..%.1f) and %zu nodes cut off from the accepted surface are FILL nodes\n", (int)label, gated,
                    (double)CLOSEUP_OBS_MIN_SCALE, (double)CLOSEUP_OBS_MAX_SCALE, cut_off);
        }
    }
    {   /* membranes pull in the flattening like papyrus: left out, the papyrus is flattened alone */
        const int keep_membranes = SHEET_LAY_CGRID_MEMBRANES;
        if (!keep_membranes) {
            const size_t gone = crg_cgrid_drop_fill(state, nchart, nn);
            fprintf(stderr, "[closeup_ridgegrow] --cgrid: %zu FILL nodes (membranes) are left out of the lattice: the papyrus is flattened alone\n", gone);
        }
    }
    if (crg_report_long(stem, "islands_out", 0) > 0) {   /* the lay's "islands_out": the lattice holds one piece */
        size_t pieces = 0;
        const size_t gone = crg_cgrid_drop_islands(state, nchart, ni, nj, &pieces);
        if (gone == SIZE_MAX) { fprintf(stderr, "ERROR: memory for the lattice's pieces\n"); goto out; }
        fprintf(stderr, "[closeup_ridgegrow] --cgrid: islands_out: %zu nodes in %zu pieces that no node joins to the sheet are left out of the "
                        "lattice (the engine joins no two components; each would stand beside the sheet)\n", gone, pieces);
    }
    if (cut_path && cut_path[0]) {   /* one cut through the fill (crg_cgrid_cut): its points lie on this surface */
        size_t ncut = 0, p = 0, gone = 0, acc_on = 0, acc_beside = 0, off_surface = 0;
        double *cut = crg_cut_read(cut_path, &ncut), worst = 0.0;
        long *ij = NULL;
        const long kerf = crg_cut_kerf_half(h);
        const long cut_kept_from = crg_report_long(stem, "kept_fill_from_chart", 0);      /* "keep_fill": the re-run's papyrus starts at this chart */
        const int32_t cut_label = crg_report_patch_label(stem);
        const int32_t label = cut_kept_from > 0 && cut_kept_from < (long)cut_label ? (int32_t)cut_kept_from : cut_label;
        if (!cut) { fprintf(stderr, "ERROR: %s: no cut (two points or more, three numbers a line)\n", cut_path); goto out; }
        ij = (long *)malloc(ncut * 2 * sizeof *ij);
        if (!ij) { free(cut); goto out; }
        {   /* the surface's vertex nearest each point gives its place on the canvas */
            double *far2 = (double *)malloc(ncut * sizeof *far2);
            long pp = 0;
            if (!far2) { free(cut); free(ij); goto out; }
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4)
#endif
            for (pp = 0; pp < (long)ncut; pp++) {
                const double cx = cut[3 * (size_t)pp], cy = cut[3 * (size_t)pp + 1], cz = cut[3 * (size_t)pp + 2];
                double best = DBL_MAX;
                size_t at = 0, vv = 0;
                for (vv = 0; vv < m.nv; vv++) {
                    const double dx = (double)m.verts[3 * vv] - cx, dy = (double)m.verts[3 * vv + 1] - cy, dz = (double)m.verts[3 * vv + 2] - cz;
                    const double d = dx * dx + dy * dy + dz * dz;
                    if (d < best) { best = d; at = vv; }
                }
                far2[pp] = best;
                ij[2 * (size_t)pp] = (long)floor((uv[2 * at] - u0) / h + 0.5); ij[2 * (size_t)pp + 1] = (long)floor((uv[2 * at + 1] - v0) / h + 0.5);
            }
            {   /* a point with no vertex near it lies over a place this surface does not hold (a hole another surface of the
                 * same papyrus spans): it is passed over, and the line runs on between its neighbours.  At least half
                 * the points must lie on the surface, or the cut is not this surface's */
                size_t kept = 0;
                for (p = 0; p < ncut; p++) {
                    if (far2[p] > (double)CRG_CUT_ON_VOX * (double)CRG_CUT_ON_VOX) { off_surface++; continue; }
                    if (far2[p] > worst) worst = far2[p];
                    ij[2 * kept] = ij[2 * p]; ij[2 * kept + 1] = ij[2 * p + 1]; kept++;
                }
                free(far2);
                if (kept < 2 || off_surface * 2 > ncut) {     /* (a tenth was the bound at first: a cut through the PHerc0358
                                                               * line-135 draft's lower-right notch lay over holes at 42 of 138
                                                               * points -- the draft spans them, the lay's surface does not hold
                                                               * them -- and was refused) */
                    fprintf(stderr, "ERROR: %s: %zu of the cut's %zu points lie over %.1f voxels from the surface (more than half): not this "
                                    "surface's cut; nothing written\n", cut_path, off_surface, ncut, (double)CRG_CUT_ON_VOX);
                    free(cut); free(ij); goto out;
                }
                ncut = kept;
            }
        }
        free(cut);
        gone = crg_cgrid_cut(state, nchart, ni, nj, ij, ncut, kerf, label, &acc_on, &acc_beside);
        if (gone == SIZE_MAX) {
            fprintf(stderr, "ERROR: %s: the cut is refused: %zu nodes of the accepted close-up lie on its line (it runs through the new material "
                            "only), or a point lies outside the lattice; nothing written\n", cut_path, acc_on);
            free(ij); goto out;
        }
        fprintf(stderr, "[closeup_ridgegrow] --cgrid: one cut through the fill: %zu points on the surface (%zu more passed over: no vertex within %.1f "
                        "voxels) from (%ld, %ld) to (%ld, %ld), the farthest %.2f voxels from it; %zu lattice nodes within %ld of its line are left "
                        "out (a kerf %ld nodes, %.0f px wide: the re-flattening's lattice is %.0f px coarse and continues the sheet over a narrower "
                        "gap); %zu nodes of the accepted close-up inside the kerf stay\n", ncut, off_surface, (double)CRG_CUT_ON_VOX, ij[0], ij[1],
                ij[2 * ncut - 2], ij[2 * ncut - 1], sqrt(worst), gone, kerf, 2 * kerf + 1, (double)(2 * kerf + 1) * h, (double)CLOSEUP_FLAT_PX,
                acc_beside);
        {   /* the cut's record beside the lattice */
            char rec[3000];
            const int len = snprintf(rec, sizeof rec, "{\"schema\": \"closeup-ridgegrow-cut-v2\", \"points\": %zu, \"points_off_the_surface\": %zu, "
                                     "\"lattice_from\": [%ld, %ld], \"lattice_to\": [%ld, %ld], \"farthest_from_surface_vox\": %.3f, "
                                     "\"nodes_left_out\": %zu, \"cell_px\": %.3f, \"kerf_nodes\": %ld, \"accepted_nodes_in_kerf\": %zu}\n", ncut,
                                     off_surface, ij[0], ij[1], ij[2 * ncut - 2], ij[2 * ncut - 1], sqrt(worst), gone, h, 2 * kerf + 1, acc_beside);
            snprintf(path, sizeof path, "%s_grid_cut.json", out);
            if (len <= 0 || (size_t)len >= sizeof rec || crg_write(path, rec, (size_t)len) != 0) { fprintf(stderr, "ERROR: %s\n", path); free(ij); goto out; }
        }
        free(ij);
    }
    /* normals the surface did not store (no _nrm.f32, or a node with a zero interpolated normal): tu x tv on the lattice,
     * signed by the majority agreement with the stored ones */
    for (pass = 0; pass < 2; pass++) {
        if (pass == 1) flip = disagree > agree;   /* the sign convention, voted in pass 0 */
        for (k = 0; k < nn; k++) {
                const size_t i = k % ni, j = k / ni;
                double tu[3], tv[3], cn[3], s = 0.0, d = 0.0;
                int c = 0;
                const int l = i > 0 && state[k - 1], r = i + 1 < ni && state[k + 1], dn = j > 0 && state[k - ni], up = j + 1 < nj && state[k + ni];
                const int stored = (double)nrm[3 * k] * nrm[3 * k] + (double)nrm[3 * k + 1] * nrm[3 * k + 1] + (double)nrm[3 * k + 2] * nrm[3 * k + 2] > 0.5;
                if (!state[k] || (pass == 1 && stored)) continue;
                if (!(l || r) || !(dn || up)) continue;
                for (c = 0; c < 3; c++) {
                    tu[c] = (double)(r ? pos[3 * (k + 1) + (size_t)c] : pos[3 * k + (size_t)c]) - (l ? pos[3 * (k - 1) + (size_t)c] : pos[3 * k + (size_t)c]);
                    tv[c] = (double)(up ? pos[3 * (k + ni) + (size_t)c] : pos[3 * k + (size_t)c]) - (dn ? pos[3 * (k - ni) + (size_t)c] : pos[3 * k + (size_t)c]);
                }
                cn[0] = tu[1] * tv[2] - tu[2] * tv[1]; cn[1] = tu[2] * tv[0] - tu[0] * tv[2]; cn[2] = tu[0] * tv[1] - tu[1] * tv[0];
                s = sqrt(cn[0] * cn[0] + cn[1] * cn[1] + cn[2] * cn[2]);
                if (!(s > 1e-12)) continue;
                if (pass == 0) {                     /* the sign convention, where both exist */
                    if (stored) { for (c = 0; c < 3; c++) d += cn[c] * nrm[3 * k + (size_t)c]; if (d >= 0) agree++; else disagree++; }
                    continue;
                }
                for (c = 0; c < 3; c++) nrm[3 * k + (size_t)c] = (float)((flip ? -cn[c] : cn[c]) / s);
                computed++;
            }
    }
    /* components: 4-connected valid nodes */
    arena = Arena_new();
    uf = UF_new(arena, (int32_t)nn);
    for (k = 0; k < nn; k++) {
        if (!state[k]) continue;
        if (k % ni + 1 < ni && state[k + 1]) uf_union(&uf, (int32_t)k, (int32_t)(k + 1));
        if (k / ni + 1 < nj && state[k + ni]) uf_union(&uf, (int32_t)k, (int32_t)(k + ni));
    }
    {
        int32_t *label = (int32_t *)malloc(nn * sizeof *label), next = 0;
        if (!label) goto out;
        for (k = 0; k < nn; k++) label[k] = -1;
        for (k = 0; k < nn; k++) if (state[k]) {
            const int32_t r0 = uf_find(&uf, (int32_t)k);
            if (label[r0] < 0) label[r0] = next++;
            comp[k] = label[r0];
        }
        free(label);
        for (k = 0; k < nn; k++) nvalid += state[k] != 0;
        fprintf(stderr, "[closeup_ridgegrow] --cgrid: lattice %zu x %zu at (%.4f, %.4f) step %.1f; %zu nodes from the surface's own lattice "
                        "faces, %zu from the rest (the grown patch); %zu valid in %d components; normals: %zu computed (sign %s, "
                        "%zu agree / %zu disagree with the stored)\n", ni, nj, u0, v0, h, set0, set1, nvalid, (int)next, computed,
                flip ? "FLIPPED" : "kept", agree, disagree);
        if (max_stretch > 0.0)
            fprintf(stderr, "[closeup_ridgegrow] --cgrid: %zu face visits left out as membranes (canvas and 3-D areas more than %.1fx apart)\n",
                    skipped, max_stretch);
    }
    /* computed normals took the stored ones' sign convention (flip): consistent either way */
    {   /* the grid file */
        FILE *fp = NULL;
        uint64_t hdr[3];
        double fr[3];
        uint32_t ver = 1, nm = 3;
        int32_t meta[3];
        size_t w = 0;
        hdr[0] = ni; hdr[1] = nj; hdr[2] = nvalid; fr[0] = u0; fr[1] = v0; fr[2] = h;
        meta[0] = adopt_first; meta[1] = -1; meta[2] = 0;
        snprintf(path, sizeof path, "%s_grid.cgrid", out);
        fp = fopen(path, "wb");
        if (!fp) { fprintf(stderr, "ERROR: %s\n", path); goto out; }
        if (fwrite(CRG_GRID_MAGIC, 1, 8, fp) != 8 || fwrite(&ver, sizeof ver, 1, fp) != 1 || fwrite(&nm, sizeof nm, 1, fp) != 1 ||
            fwrite(hdr, sizeof *hdr, 3, fp) != 3 || fwrite(fr, sizeof *fr, 3, fp) != 3 || fwrite(meta, sizeof *meta, 3, fp) != 3) { fclose(fp); goto out; }
        for (k = 0; k < nn; k++) if (state[k]) { const uint32_t ix = (uint32_t)k; if (fwrite(&ix, sizeof ix, 1, fp) != 1) { fclose(fp); goto out; } w++; }
        for (k = 0; k < nn; k++) if (state[k] && fwrite(&state[k], 1, 1, fp) != 1) { fclose(fp); goto out; }
        for (k = 0; k < nn; k++) if (state[k] && fwrite(&nchart[k], sizeof *nchart, 1, fp) != 1) { fclose(fp); goto out; }
        for (k = 0; k < nn; k++) if (state[k] && fwrite(&comp[k], sizeof *comp, 1, fp) != 1) { fclose(fp); goto out; }
        for (k = 0; k < nn; k++) if (state[k] && fwrite(&pos[3 * k], sizeof *pos, 3, fp) != 3) { fclose(fp); goto out; }
        for (k = 0; k < nn; k++) if (state[k] && fwrite(&nrm[3 * k], sizeof *nrm, 3, fp) != 3) { fclose(fp); goto out; }
        if (fclose(fp) != 0 || w != nvalid) goto out;
    }
    {   /* the source report beside it */
        size_t n = 0;
        void *rep = NULL;
        FILE *fi = NULL;
        snprintf(path, sizeof path, "%s_surface_report.json", stem);
        snprintf(path2, sizeof path2, "%s_surface_report.json", out);
        fi = fopen(path, "rb");
        if (!fi) { fprintf(stderr, "ERROR: %s\n", path); goto out; }
        fseek(fi, 0, SEEK_END); n = (size_t)ftell(fi); fseek(fi, 0, SEEK_SET);
        rep = malloc(n ? n : 1);
        if (!rep || fread(rep, 1, n, fi) != n) { fclose(fi); free(rep); goto out; }
        fclose(fi);
        if (crg_write(path2, rep, n) != 0) { free(rep); goto out; }
        free(rep);
    }
    rc = 0;
out:
    if (m.verts) MeshBin_dispose(&m);
    free(attr); free(chart); free(snrm); free(uv); free(fracs); free(aligned); free(state); free(nchart); free(comp); free(pos); free(nrm);
    if (arena) Arena_dispose(&arena);
    return rc;
}

static void crg_rules(const JsonValue *r, CloseupRidgegrowOpts *o);

/* strip_fill: keep only the faces of three data vertices -- less those drop_face marks (NULL: none) -- and the vertices
 * they use, in their old order (the arrays are compacted in place; data[] becomes all 1).  0, -1 (memory) */
static int crg_strip_fill(float *verts, double *uv, uint8_t *attr, int32_t *chart, uint8_t *data, size_t *nv, int32_t *faces, size_t *nf,
                          const uint8_t *drop_face)
{
    int32_t *map = (int32_t *)malloc((*nv ? *nv : 1) * sizeof *map);
    size_t v = 0, f = 0, nk = 0, fk = 0;
    if (!map) return -1;
    for (v = 0; v < *nv; v++) map[v] = -1;
    for (f = 0; f < *nf; f++) {
        const int32_t a = faces[3 * f], b = faces[3 * f + 1], c = faces[3 * f + 2];
        if (a < 0 || b < 0 || c < 0 || (size_t)a >= *nv || (size_t)b >= *nv || (size_t)c >= *nv) continue;
        if (!data[a] || !data[b] || !data[c] || (drop_face && drop_face[f])) continue;
        map[a] = 0; map[b] = 0; map[c] = 0;
    }
    for (v = 0; v < *nv; v++) if (map[v] == 0) map[v] = (int32_t)nk++;
    for (f = 0; f < *nf; f++) {
        const int32_t a = faces[3 * f], b = faces[3 * f + 1], c = faces[3 * f + 2];
        if (a < 0 || b < 0 || c < 0 || (size_t)a >= *nv || (size_t)b >= *nv || (size_t)c >= *nv) continue;
        if (!data[a] || !data[b] || !data[c] || (drop_face && drop_face[f])) continue;
        faces[3 * fk] = map[a]; faces[3 * fk + 1] = map[b]; faces[3 * fk + 2] = map[c]; fk++;
    }
    for (v = 0; v < *nv; v++) {
        const size_t w = map[v] < 0 ? 0 : (size_t)map[v];
        if (map[v] < 0) continue;
        verts[3 * w] = verts[3 * v]; verts[3 * w + 1] = verts[3 * v + 1]; verts[3 * w + 2] = verts[3 * v + 2];
        uv[2 * w] = uv[2 * v]; uv[2 * w + 1] = uv[2 * v + 1];
        attr[w] = attr[v]; chart[w] = chart[v];
    }
    for (v = 0; v < nk; v++) data[v] = 1;
    free(map);
    *nv = nk; *nf = fk;
    return 0;
}

/* strip_fill on two faces sharing an edge, one of them with a FILL vertex: the data face and its three vertices stay */
static int crg_selftest_strip(void)
{
    float verts[12] = { 0, 0, 0,  0, 0, 2,  0, 2, 0,  0, 2, 2 };
    double uv[8] = { 0, 0,  2, 0,  0, 2,  2, 2 };
    uint8_t attr[4] = { 1, 2, 1, 3 }, data[4] = { 1, 0, 1, 1 };
    int32_t chart[4] = { 7, 8, 9, 10 }, faces[6] = { 0, 2, 3,  0, 1, 3 };
    size_t nv = 4, nf = 2;
    const uint8_t drop[2] = { 1, 0 };
    float verts2[12] = { 0, 0, 0,  0, 0, 2,  0, 2, 0,  0, 2, 2 };
    double uv2[8] = { 0, 0,  2, 0,  0, 2,  2, 2 };
    uint8_t attr2[4] = { 1, 1, 1, 1 }, data2[4] = { 1, 1, 1, 1 };
    int32_t chart2[4] = { 7, 8, 9, 10 }, faces2[6] = { 0, 2, 3,  0, 1, 3 };
    size_t nv2 = 4, nf2 = 2;
    const int rc = crg_strip_fill(verts, uv, attr, chart, data, &nv, faces, &nf, NULL);
    /* a marked face goes though its vertices are data: the other face keeps vertices 0, 1, 3 */
    if (crg_strip_fill(verts2, uv2, attr2, chart2, data2, &nv2, faces2, &nf2, drop) != 0 || nv2 != 3 || nf2 != 1 || faces2[0] != 0 ||
        faces2[1] != 1 || faces2[2] != 2 || chart2[1] != 8 || chart2[2] != 10) {
        fprintf(stderr, "[closeup_ridgegrow] selftest: strip_fill with a marked face: %zu vertices, %zu faces\n", nv2, nf2);
        return 1;
    }
    if (rc != 0 || nv != 3 || nf != 1 || faces[0] != 0 || faces[1] != 1 || faces[2] != 2 || chart[1] != 9 || chart[2] != 10 ||
        attr[2] != 3 || uv[2] != 0.0 || uv[3] != 2.0 || verts[5] != 0.0f || verts[4] != 2.0f || !data[0] || !data[1] || !data[2]) {
        fprintf(stderr, "[closeup_ridgegrow] selftest: strip_fill: %zu vertices, %zu faces (%d %d %d)\n", nv, nf, (int)faces[0], (int)faces[1], (int)faces[2]);
        return 1;
    }
    fprintf(stderr, "[closeup_ridgegrow] selftest: strip_fill ok (a face with a FILL vertex goes, the data face keeps its vertices in order)\n");
    return 0;
}
static int crg_bgrid_write(const char *path, const CloseupRidgegrowGrid *g);

#include "../flatten/closeup_ridgegrow_lay.inc"
#include "../flatten/closeup_ridgegrow_job.inc"

/* --cgrid: the reference's faces from its files, then crg_reanchor_nodes.  The nodes re-anchored, or -1. */
static long crg_cgrid_reanchor(const char *refstem, int32_t label, int32_t fill_from, size_t nn, uint8_t *state, float *pos, int32_t *nchart, size_t *checked,
                               size_t *off)
{
    CrgRef ref;
    size_t moved = 0;
    if (crg_ref_load(refstem, 16.0, &ref) != 0) return -1;
    if (!ref.fchart || nn > (size_t)LONG_MAX) { crg_ref_free(&ref); return -1; }
    moved = crg_reanchor_nodes(&ref, (double)SHEET_LAY_ACCEPTED_VOX, label, fill_from, nn, state, pos, nchart, checked, off);
    crg_ref_free(&ref);
    return (long)moved;
}

/* --bgrid (2026-11-09; the user: "finish the bay extension work"): the tracer on a masked control, the way Codex's
 * bay_probe ran it (docs/pherc0358-bay-research-2026-11-07.md), so a growth method is scored against hidden trusted
 * geometry before it touches the bay.  The raster file is bay_probe's BAYGRID1: 64 header bytes ("BAYGRID1", W, H as
 * uint64, u0, v0, cell as doubles, 16 zero bytes), then state[W*H] uint8 (1 = a trusted cell kept as an anchor),
 * target[W*H] uint8 (1 = a hidden cell to regrow), pos[W*H*3] float32 (z, y, x), ring[W*H] int32.
 * job.json: "in" (the raster), "out" (a stem), "ridge", "ridge_box_zyx" [z0, z1, y0, y1, x0, x1].
 * Writes <out>.bgrid (state 2 = grown, their ring), <out>_why.u8 (CloseupRidgegrowGrid.why) and <out>.json.  No crack
 * bridge: the control measures the growth itself. */
/* a job's optional "rules" object over the defaults (each key one CloseupRidgegrowOpts rule) */
static void crg_rules(const JsonValue *r, CloseupRidgegrowOpts *o)
{
    if (!r) return;
    o->tilt_deg = Json_member_double(r, "tilt_deg", o->tilt_deg);
    o->snap_normal = Json_member_double(r, "snap_normal", o->snap_normal);
    o->lateral = Json_member_double(r, "lateral", o->lateral);
    o->ambig_vox = Json_member_double(r, "ambig_vox", o->ambig_vox);
    o->fused_vox = Json_member_double(r, "fused_vox", o->fused_vox);
    o->relax_rings = (int)Json_member_double(r, "relax_rings", (double)o->relax_rings);
    o->rho = (int)Json_member_double(r, "rho", (double)o->rho);
    o->sphere = Json_member_double(r, "sphere", o->sphere);
    o->method = (int)Json_member_double(r, "method", (double)o->method);
    o->ord_scan = Json_member_double(r, "ord_scan", o->ord_scan);
    o->ord_disc = Json_member_double(r, "ord_disc", o->ord_disc);
    o->ord_occ = Json_member_double(r, "ord_occ", o->ord_occ);
    o->ord_valley = Json_member_double(r, "ord_valley", o->ord_valley);
    o->ord_snap = Json_member_double(r, "ord_snap", o->ord_snap);
    o->ord_margin = Json_member_double(r, "ord_margin", o->ord_margin);
    o->ord_margin_in = Json_member_double(r, "ord_margin_in", o->ord_margin_in);
    o->ord_wide = Json_member_double(r, "ord_wide", o->ord_wide);
    o->ord_appear = Json_member_double(r, "ord_appear", o->ord_appear);
    o->ord_appear_near = Json_member_double(r, "ord_appear_near", o->ord_appear_near);
    o->ord_band = (int)Json_member_double(r, "ord_band", (double)o->ord_band);
    o->ord_ramp = Json_member_double(r, "ord_ramp", o->ord_ramp);
    o->ord_ramp_keep = Json_member_double(r, "ord_ramp_keep", o->ord_ramp_keep);
}

#define CRG_BGRID_MAGIC "BAYGRID1"
#define CRG_BGRID_HEADER 64

static int crg_bgrid_read(const char *path, CloseupRidgegrowGrid *g)
{
    FILE *f = fopen(path, "rb");
    uint8_t hdr[CRG_BGRID_HEADER];
    uint64_t wh[2] = { 0, 0 };
    double fr[3] = { 0.0, 0.0, 0.0 };
    size_t n = 0;
    int ok = 0;
    memset(g, 0, sizeof *g);
    if (!f) return -1;
    if (fread(hdr, 1, sizeof hdr, f) != sizeof hdr || memcmp(hdr, CRG_BGRID_MAGIC, 8) != 0) { fclose(f); return -1; }
    memcpy(wh, hdr + 8, sizeof wh); memcpy(fr, hdr + 24, sizeof fr);
    if (wh[0] == 0 || wh[1] == 0 || wh[0] > 1000000u || wh[1] > 1000000u || !(fr[2] > 0.0)) { fclose(f); return -1; }
    g->W = (size_t)wh[0]; g->H = (size_t)wh[1]; g->u0 = fr[0]; g->v0 = fr[1]; g->cell = fr[2];
    n = g->W * g->H;
    g->state = (uint8_t *)malloc(n); g->target = (uint8_t *)malloc(n);
    g->pos = (float *)malloc(n * 3 * sizeof *g->pos); g->ring = (int32_t *)malloc(n * sizeof *g->ring);
    g->why = (uint8_t *)calloc(n, 1);
    ok = g->state && g->target && g->pos && g->ring && g->why && fread(g->state, 1, n, f) == n && fread(g->target, 1, n, f) == n &&
         fread(g->pos, sizeof *g->pos, n * 3, f) == n * 3 && fread(g->ring, sizeof *g->ring, n, f) == n;
    fclose(f);
    if (!ok) { CloseupRidgegrowGrid_free(g); return -1; }
    return 0;
}

static int crg_bgrid_write(const char *path, const CloseupRidgegrowGrid *g)
{
    char tmp[2300];
    FILE *f = NULL;
    uint8_t hdr[CRG_BGRID_HEADER];
    const uint64_t wh[2] = { (uint64_t)g->W, (uint64_t)g->H };
    const double fr[3] = { g->u0, g->v0, g->cell };
    const size_t n = g->W * g->H;
    int ok = 0;
    memset(hdr, 0, sizeof hdr);
    memcpy(hdr, CRG_BGRID_MAGIC, 8); memcpy(hdr + 8, wh, sizeof wh); memcpy(hdr + 24, fr, sizeof fr);
    snprintf(tmp, sizeof tmp, "%s.tmp", path);
    f = fopen(tmp, "wb");
    if (!f) return -1;
    ok = fwrite(hdr, 1, sizeof hdr, f) == sizeof hdr && fwrite(g->state, 1, n, f) == n && fwrite(g->target, 1, n, f) == n &&
         fwrite(g->pos, sizeof *g->pos, n * 3, f) == n * 3 && fwrite(g->ring, sizeof *g->ring, n, f) == n;
    if (fclose(f) != 0 || !ok) { remove(tmp); return -1; }
    remove(path);
    return rename(tmp, path) == 0 ? 0 : -1;
}

static int crg_bgrid(const char *job_path)
{
    const double t0 = ves_clock_sec();
    Arena_T arena = Arena_new();
    const JsonValue *j = NULL, *rb = NULL;
    const char *in = NULL, *out = NULL, *ridge = NULL, *err = NULL;
    char path[2300];
    CloseupRidgegrowOpts o;
    CloseupRidgegrowGrid g;
    CloseupRidgegrowStats st;
    CrgBand band;
    size_t k = 0, n = 0, anchors = 0, target = 0;
    int q = 0, rc = 1;
    memset(&g, 0, sizeof g); memset(&st, 0, sizeof st); memset(&band, 0, sizeof band);
#ifdef _OPENMP
    for (q = 0; q < CRG_LOCKS; q++) omp_init_lock(&band.locks[q]);
#endif
    j = Json_parse_file(arena, job_path, &err);
    if (!j) { fprintf(stderr, "ERROR: %s (%s)\n", job_path, err ? err : "?"); goto out; }
    in = Json_as_string(Json_object_get(j, "in")); out = Json_as_string(Json_object_get(j, "out"));
    ridge = Json_as_string(Json_object_get(j, "ridge")); rb = Json_object_get(j, "ridge_box_zyx");
    if (!in || !out || !ridge || Json_array_len(rb) != 6) { fprintf(stderr, "ERROR: %s: in, out, ridge, ridge_box_zyx[6]\n", job_path); goto out; }
    for (q = 0; q < 6; q++) band.box[q] = (long)Json_as_double(Json_array_get(rb, (size_t)q), 0.0);
    for (q = 0; q < 3; q++) {
        band.n[q] = (band.box[2 * q + 1] - band.box[2 * q]) / CRG_CUBE;
        if (band.n[q] <= 0 || band.box[2 * q] % CRG_CUBE) { fprintf(stderr, "ERROR: ridge_box_zyx must be whole cubes\n"); goto out; }
    }
    band.dir = ridge;
    band.cubes = (uint8_t **)calloc((size_t)(band.n[0] * band.n[1] * band.n[2]), sizeof *band.cubes);
    if (!band.cubes) goto out;
    if (crg_bgrid_read(in, &g) != 0) { fprintf(stderr, "ERROR: %s: not a BAYGRID1 raster\n", in); goto out; }
    n = g.W * g.H;
    for (k = 0; k < n; k++) {             /* only anchors and targets enter: any other state is dropped */
        if (g.state[k] != 1) g.state[k] = 0;
        g.ring[k] = -1;
        anchors += g.state[k] == 1; target += g.target[k] != 0;
    }
    CloseupRidgegrowOpts_default(&o);
    crg_rules(Json_object_get(j, "rules"), &o);
    if (fabs(g.cell - o.cell) > 1e-9) { fprintf(stderr, "ERROR: %s: cell %.3f, the tracer's is %.3f\n", in, g.cell, o.cell); goto out; }
    if (CloseupRidgegrow_run(&g, crg_band, &band, &o, &st) != 0) { fprintf(stderr, "ERROR: the growth failed (memory)\n"); goto out; }
    snprintf(path, sizeof path, "%s.bgrid", out);
    if (crg_bgrid_write(path, &g) != 0) { fprintf(stderr, "ERROR: %s\n", path); goto out; }
    snprintf(path, sizeof path, "%s_why.u8", out);
    if (crg_write(path, g.why, n) != 0) { fprintf(stderr, "ERROR: %s\n", path); goto out; }
    snprintf(path, sizeof path, "%s.json", out);
    {
        FILE *f = fopen(path, "wb");
        if (!f) { fprintf(stderr, "ERROR: %s\n", path); goto out; }
        fprintf(f, "{\n \"schema\": \"closeup-ridgegrow-bgrid-v1\",\n \"in\": "); crg_jstr(f, in);
        fprintf(f, ",\n \"ridge\": "); crg_jstr(f, ridge);
        fprintf(f, ",\n \"anchors\": %zu, \"target\": %zu, \"grown\": %zu, \"rings\": %zu, \"evaluated\": %zu,\n"
                   " \"no_fit\": %zu, \"short_steps\": %zu, \"long_steps\": %zu, \"no_band\": %zu, \"metric\": %zu, \"advance\": %zu,\n"
                   " \"stacked\": %zu, \"lateral\": %zu, \"tilt\": %zu, \"ambiguous\": %zu, \"fused\": %zu, \"appeared\": %zu, \"ramp\": %zu, \"relaxed\": %zu, \"relax_kept\": %zu,\n"
                   " \"band_cubes_loaded\": %ld, \"band_cubes_absent\": %ld, \"seconds\": %.3f\n}\n",
                anchors, target, st.grown, st.rings, st.evaluated, st.nofit, st.short_steps, st.long_steps, st.noband, st.metric,
                st.advance, st.stacked, st.lateral, st.tilt, st.ambiguous, st.fused, st.appeared, st.ramp, st.relaxed, st.relax_kept,
                band.loaded, band.absent, ves_clock_sec() - t0);
        if (fclose(f) != 0) goto out;
    }
    fprintf(stderr, "[closeup_ridgegrow] --bgrid: %zu anchors, %zu target cells, grown %zu in %zu rings (%.1f s)\n", anchors, target,
            st.grown, st.rings, ves_clock_sec() - t0);
    rc = 0;
out:
#ifdef _OPENMP
    for (q = 0; q < CRG_LOCKS; q++) omp_destroy_lock(&band.locks[q]);
#endif
    if (band.cubes) {
        long i = 0;
        for (i = 0; i < band.n[0] * band.n[1] * band.n[2]; i++) if (band.cubes[i] && band.cubes[i] != &crg_absent && band.cubes[i] != &crg_error) free(band.cubes[i]);
        free(band.cubes);
    }
    CloseupRidgegrowGrid_free(&g);
    Arena_dispose(&arena);
    return rc;
}

#include "../flatten/closeup_ridgegrow_tifxyz.inc"

int main(int argc, char **argv)
{
    if (argc == 4 && strcmp(argv[1], "--from-tifxyz") == 0) return crg_import_tifxyz(argv[2], argv[3]);
    if (argc == 3 && strcmp(argv[1], "--bgrid") == 0) return crg_bgrid(argv[2]);
    if (argc == 2 && strcmp(argv[1], "--selftest") == 0) {
        const int lib = CloseupRidgegrow_selftest(), io = crg_selftest_io(), strip = crg_selftest_strip(), tifxyz = crg_selftest_tifxyz();
        const int mesh = CutSurface_selftest(), lay = SheetLay_selftest(), keep = crg_selftest_lay_keep(), bays = crg_selftest_add_bay(), gate = crg_selftest_close_gate();
        const int refill = crg_selftest_is_refill() | crg_selftest_vertex_stays(), unrim = crg_selftest_close_unrim(), outline = crg_selftest_cgrid_outline();
        const int jumps = crg_selftest_release_jumps(), piece = crg_selftest_islands(), regular = crg_selftest_snap_regular(), ref = crg_selftest_ref(), uneven = crg_selftest_uneven(), fback = crg_selftest_flat_back(), kborder = crg_selftest_keep_border();
        const int cgate = crg_selftest_cgrid_gate(), cisl = crg_selftest_cgrid_islands(), cdone = crg_selftest_close_done(), ccut = crg_selftest_cgrid_cut();
        const int sheet = TifxyzSheet_selftest();      /* the seat's reader of the CT (SheetLay_seat, 2026-11-18) */
        return lib == 0 && io == 0 && strip == 0 && tifxyz == 0 && mesh == 0 && lay == 0 && keep == 0 && bays == 0 && gate == 0 && refill == 0 &&
               unrim == 0 && outline == 0 && jumps == 0 && piece == 0 && regular == 0 && cgate == 0 && ref == 0 && uneven == 0 && fback == 0 && kborder == 0 && cisl == 0 &&
               cdone == 0 && ccut == 0 && sheet == 0 ? 0 : 3;
    }
    if (argc >= 6 && argc <= 8 && strcmp(argv[1], "--cgrid") == 0)   /* <surface stem> <out stem> <h px> <adopt_first chart id> [max stretch] [cut file] */
        return crg_cgrid(argv[2], argv[3], atof(argv[4]), (int32_t)atol(argv[5]), argc >= 7 ? atof(argv[6]) : 0.0, argc == 8 ? argv[7] : NULL) == 0 ? 0 : 1;
    if (argc != 2) {
        fprintf(stderr, "usage: closeup_ridgegrow <job.json> | --selftest | --bgrid <job.json> | --cgrid <surface stem> <out stem> <h> <adopt_first> "
                        "[max stretch] [cut file]\n");
        return 2;
    }
    return crg_run(argv[1]);
}
