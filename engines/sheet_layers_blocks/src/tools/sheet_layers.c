/* sheet_layers -- the ink-model surface volume of a flattened sheet, on its bake's pixel grid.
 *
 *   sheet_layers <in.vmesh> <raw_dir|raw.zarr> <axis.csv> <out_dir> [--id NAME] [--geometry] [--apron]
 *                [--smooth] [--stepblend] [--v8in] [--window C0 C1]
 *   sheet_layers --selftest
 *
 * <in.vmesh> is a UV-carrying layout (sheet_assemble's stage6_repaired.vmesh), <raw> the RAW
 * source the review bake read (cubes_RAW TIFFs or an uncompressed uint8 Zarr v2, 128^3), and
 * <axis.csv> the z,y,x scroll-axis table that orients every chart's normals inward.  Writes
 *   <out_dir>/<id>_layers.zarr         uint8 [SHEET_LAYERS_DEPTH, H, W], layer index inward
 *   <out_dir>/<id>_layers_mask.tif     255 = painted and every layer fully supported by RAW
 *   <out_dir>/<id>_layers_report.json  grid (== the bake's sheet_rawtex_grid.json), orientation
 *   <out_dir>/<id>_handedness.json     per piece (run of painted columns): pixels showing the recto in
 *                                      the team's reading handedness vs mirror-imaged (RawtexHandedness)
 *   <out_dir>/<id>_geometry.zarr       (--geometry) float32 [6, H, W]: the depth-zero point
 *                                      (z,y,x) and unit inward normal behind every layer column,
 *                                      for carrying labels from other surfaces onto this grid
 * --apron renders a context-only apron (RawtexLayersOpts: holes and a SHEET_LAYERS_APRON_PX margin
 * beyond piece borders, on the sheet's own quadric continuation) into the layer volume; the mask
 * and the geometry volume are unchanged.
 * --smooth regularises the depth-zero surface before sampling (RawtexLayersOpts: a masked Gaussian of
 * SHEET_LAYERS_SMOOTH_SIGMA_PX over the sheet's points and normals; every pixel moves only along its
 * smoothed normal, by at most SHEET_LAYERS_SMOOTH_CAP_VOX): the mesh's few-pixel wobble tilts the
 * sampling axis and jitters depth zero.  The geometry volume records the regularised surface.
 * --stepblend bends the texture across 3-D steps between charts instead of tearing it (RawtexLayersOpts:
 * near steps, points move toward a SHEET_LAYERS_STEP_SIGMA_PX local linear fit, spread over
 * SHEET_LAYERS_STEP_SPREAD_PX).  The geometry volume records the blended surface.
 * --v8in renders the 24-layer contract of the ink-8um v8-in models (SHEET_LAYERS_V8IN_DEPTH: offsets
 * -11.5..+11.5 vox, layer index inward as ever) instead of the 21-layer reader-v2 volume.
 * --window C0 C1 renders only columns [C0, C1) of the sheet's full 1 px/UV grid (all its rows): the mesh is
 * cropped to the faces within SHEET_LAYERS_WINDOW_PAD_PX of those columns first (so only their RAW is
 * loaded), and pixel x of every output is column C0 + x of the full grid -- how a sheet wider than the
 * per-axis raster cap (a 21^3 layout at 1 px/vox) is rendered, window by window.  With --tifxyz it exports that
 * column block of the sheet as its own segment (the ledger's "window" gives its first column; a window may not
 * cut a mirror-imaged piece): a sheet whose canvas is too big to hold is exported, rendered and inferred block
 * by block, its CT shown with one --stretch-window over all blocks (--canvas-to-sheet --stretch-values), and its
 * block rasters put back on the full grid by --sheet-compose.  --sheet-paste puts listed rectangles of rasters (the
 * strip-page fragments of row maps) back on the full grid the same way.
 * --tifxyz exports the sheet ITSELF for villa's official renderer instead of rendering layers
 * (rawtex_tifxyz.h): the depth-zero points on the bake grid's corners (so vc_render_tifxyz --scale 1
 * --group-idx 0 draws bake pixel (r, c) at canvas pixel (r, c)), every mirror-imaged piece reflected to
 * the team's handedness, as
 *   <out_dir>/<id>_tifxyz/                  the VC3D segment (x/y/z/mask.tif, meta.json)
 *   <out_dir>/<id>_vcrender_mask.tif        on the renderer's canvas: 255 where it samples a clean cell along
 *                                           an inward normal and every one of the SHEET_LAYERS_DEPTH layers
 *                                           has present RAW (the inference mask)
 *   <out_dir>/<id>_vcrender_sheet_mask.tif  the same pixels on the bake grid
 *   <out_dir>/<id>_tifxyz_ledger.json       grids, the renderer contract and command, pieces, reflections
 * the masks and planes in deflate-compressed strips (2026-10-21: the canvas is ~90% filler; TiffIO_save_deflate),
 * which every strip reader decodes unchanged and which a memory map cannot read (scripts/tif_view.py);
 *   sheet_layers --canvas-to-sheet <ledger.json> <canvas.tif> <out.tif> moves anything inferred on that canvas
 *   (an ink map) onto the bake grid, un-reflecting the reflected pieces; sheet_layers --canvas-to-sheet-zarr
 *   <ledger.json> <canvas_array_dir> <out_dir> --id NAME moves the renderer's whole layer volume (rendered with
 *   --zarr-compressor none) onto the bake grid in this tool's own <id>_layers.zarr / _mask / _report format.
 * The grid is exactly obj_bake_raw's for the same mesh at 1 px per UV unit, so an ink map
 * inferred from the volume overlays sheet_rawtex.tif pixel for pixel.  Constants:
 * SHEET_LAYERS_* in pipeline_constants.h.  Threads: OMP_NUM_THREADS. */
#include <tiffio.h>                       /* --sheet-compose writes its page tile by tile */

#include "../common/arena.h"
#include "../common/block_list.h"
#include "../common/json_read.h"
#include "../common/mesh_bin.h"
#include "../common/mesh_normals.h"
#include "../common/pipeline_constants.h"
#include "../common/raw_sample.h"
#include "../common/tiff_io.h"
#include "../common/ves_platform.h"
#include "../assemble/asm_axis.h"
#include "../flatten/rawtex_layers.h"
#include "../flatten/rawtex_tifxyz.h"
#include "../common/zarr_shard.h"
#include "../common/sheet_merge.h"
#include "../common/annotator_pack.h"
#include "../flatten/sheet_depth_restore.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* JSON string literal (Windows paths carry backslashes) into buf. */
static void json_str(char *buf, size_t cap, const char *s)
{
    size_t o = 0;
    if (cap < 3) { if (cap) buf[0] = 0; return; }
    buf[o++] = '"';
    for (; *s && o + 8 < cap; s++) {
        if (*s == '"' || *s == '\\') { buf[o++] = '\\'; buf[o++] = *s; }
        else if ((unsigned char)*s < 0x20) o += (size_t)snprintf(buf + o, cap - o, "\\u%04x", (unsigned)(unsigned char)*s);
        else buf[o++] = *s;
    }
    buf[o++] = '"';
    buf[o] = 0;
}

/* Unit direction from each vertex to its axis foot (perpendicular to the axis); zero on the axis. */
static void sheet_inward(Arena_T arena, const AsmAxis *axis, const float *verts, size_t nv, float *inward)
{
    AsmAxisProjector *index = AsmAxis_projector(arena, axis);
    long i = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (i = 0; i < (long)nv; i++) {
        double p[3], foot[3], d[3], l = 0.0;
        int k = 0;
        for (k = 0; k < 3; k++) p[k] = (double)verts[(size_t)i * 3 + (size_t)k];
        if (index != NULL) AsmAxis_project_foot(index, p, foot);
        else AsmAxis_project(axis, p, NULL, NULL, NULL, foot);
        for (k = 0; k < 3; k++) { d[k] = foot[k] - p[k]; l += d[k] * d[k]; }
        l = sqrt(l);
        for (k = 0; k < 3; k++) inward[(size_t)i * 3 + (size_t)k] = l > 1e-9 ? (float)(d[k] / l) : 0.0f;
    }
}

/* (2026-11-29, the PHerc0358 column as one sheet: the user, "One sheet on the worker") Corner k of face f as a vertex number,
 * whatever the render's width.  A VESMESH2 render (past 2^31 vertices: an entire column's) is read by the wide reader into
 * faces64 (faces NULL) and only ever exported in blocks (--window / --windows); a block's own mesh is small and int32.
 * Every other mesh keeps faces, so its exports are the same bytes as before. */
static inline size_t sl_corner(const MeshBinData *m, size_t f, int k)
{
    return m->faces64 != NULL ? (size_t)m->faces64[f * 3 + (size_t)k] : (size_t)m->faces[f * 3 + (size_t)k];
}

/* The windows' shared face-number list: 4-byte entries while the render's face count fits (every VESMESH1 render, so its
 * memory is as before), 8-byte entries past that.  Exactly one array is set. */
typedef struct SlFaceList {
    uint32_t *u32;
    uint64_t *u64;
} SlFaceList;

static inline size_t sl_face_at(const SlFaceList *l, size_t i)
{
    return l->u64 != NULL ? (size_t)l->u64[i] : (size_t)l->u32[i];
}

static void sl_face_list_free(SlFaceList *l)
{
    free(l->u32); free(l->u64);
    l->u32 = NULL; l->u64 = NULL;
}

/* SELFTESTS ONLY: bucket into 8-byte face-number entries whatever the face count (windows_bucket's wide list). */
static int sl_force_wide_list = 0;

/* Keep the faces whose UV bounding box meets u in [ulo, uhi) and the vertices they use (compacted,
 * faces remapped); the replaced arrays are freed.  0 = ok, -1 = out of memory. */
/* The faces whose U span meets [ulo, uhi), their vertices compacted in first-use order, as a NEW mesh (*out; the input
 * is not changed).  2026-10-13: --windows crops every block from one loaded mesh.  The new mesh is int32 (a block);
 * -1 when it would not be. */
static int sheet_crop_u_copy(const MeshBinData *m, double ulo, double uhi, MeshBinData *out)
{
    int32_t *remap = (int32_t *)malloc((m->nv ? m->nv : 1) * sizeof *remap);
    uint8_t *keep = (uint8_t *)calloc(m->nf ? m->nf : 1, 1);
    float *nverts = NULL, *nuv = NULL;
    double *nuv64 = NULL;
    int32_t *nfaces = NULL;
    size_t f = 0, v = 0, kv = 0, kf = 0;
    if (remap == NULL || keep == NULL) { free(remap); free(keep); return -1; }
    for (v = 0; v < m->nv; v++) remap[v] = -1;
    for (f = 0; f < m->nf; f++) {
        double lo = 0.0, hi = 0.0;
        int k = 0;
        for (k = 0; k < 3; k++) {
            double u = MeshBin_uv(m, sl_corner(m, f, k) * 2);
            if (k == 0 || u < lo) lo = u;
            if (k == 0 || u > hi) hi = u;
        }
        if (hi < ulo || lo >= uhi) continue;
        keep[f] = 1; kf++;
        for (k = 0; k < 3; k++) {
            size_t w = sl_corner(m, f, k);
            if (remap[w] < 0) {
                if (kv >= (size_t)INT32_MAX) { free(remap); free(keep); return -1; }   /* not a block */
                remap[w] = (int32_t)kv++;
            }
        }
    }
    nverts = (float *)malloc((kv ? kv : 1) * 3 * sizeof *nverts);
    nfaces = (int32_t *)malloc((kf ? kf : 1) * 3 * sizeof *nfaces);
    if (m->uv64 != NULL) nuv64 = (double *)malloc((kv ? kv : 1) * 2 * sizeof *nuv64);
    else nuv = (float *)malloc((kv ? kv : 1) * 2 * sizeof *nuv);
    if (nverts == NULL || nfaces == NULL || (nuv64 == NULL && nuv == NULL)) {
        free(remap); free(keep); free(nverts); free(nfaces); free(nuv64); free(nuv);
        return -1;
    }
    for (v = 0; v < m->nv; v++) {
        size_t w = 0;
        if (remap[v] < 0) continue;
        w = (size_t)remap[v];
        memcpy(&nverts[w * 3], &m->verts[v * 3], 3 * sizeof *nverts);
        if (nuv64 != NULL) { nuv64[w * 2] = m->uv64[v * 2]; nuv64[w * 2 + 1] = m->uv64[v * 2 + 1]; }
        else { nuv[w * 2] = m->uv[v * 2]; nuv[w * 2 + 1] = m->uv[v * 2 + 1]; }
    }
    for (f = 0, kf = 0; f < m->nf; f++) {
        int k = 0;
        if (!keep[f]) continue;
        for (k = 0; k < 3; k++) nfaces[kf * 3 + (size_t)k] = remap[sl_corner(m, f, k)];
        kf++;
    }
    memset(out, 0, sizeof *out);
    out->verts = nverts; out->faces = nfaces; out->uv = nuv; out->uv64 = nuv64; out->nv = kv; out->nf = kf;
    free(remap); free(keep);
    return 0;
}

/* The same crop in place (the single --window export). */
static int sheet_crop_u(MeshBinData *m, double ulo, double uhi)
{
    MeshBinData c;
    if (sheet_crop_u_copy(m, ulo, uhi, &c) != 0) return -1;
    free(m->verts); free(m->faces); free(m->uv); free(m->uv64); free(m->faces64);
    *m = c;
    return 0;
}

/* Offset of layer k along the inward normal: layers centred on depth zero, SHEET_LAYERS_STEP_VOX apart. */
static double layer_offset(int k, int depth)
{
    return ((double)k - 0.5 * (double)(depth - 1)) * SHEET_LAYERS_STEP_VOX + SHEET_LAYERS_OFFSET_VOX;
}

/* Does the window [win_c0, win_c1) of a full_w-column sheet cut a piece whose canvas run is [col0, col1) on a
 * w-column window canvas?  A run touching a canvas edge is cut only where that edge lies inside the sheet: the
 * sheet's own first and last columns cut nothing (2026-10-06: the last block of the PHerc1203 z-tall sheet ends at
 * the sheet's edge, where a mirror-imaged piece sits, and was refused). */
static int window_cuts_run(size_t col0, size_t col1, size_t w, long win_c0, long win_c1, size_t full_w)
{
    return (win_c0 > 0 && col0 <= 1) || ((size_t)win_c1 < full_w && col1 + 1 >= w);
}

/* --tifxyz: the sheet as a VC3D segment for vc_render_tifxyz (rawtex_tifxyz.h).  Geometry only, on the
 * corner grid; mirror-imaged pieces reflected; the renderer's canvas mask (clean cell, inward normal,
 * present RAW for every layer; ct must be prewarmed); the ledger mapping the canvas back to the bake grid.
 * 0 = ok. */
/* Keep the original grid origin and pitch; only omit provably empty trailing
 * rows. Seam fills can propagate reach*passes pixels, and the canvas mask uses
 * a one-cell stencil. The full grid remains in window.full_sheet_shape_hw. */
static size_t sheet_occupied_rows(const MeshBinData *m, const RawtexPlan *full)
{
    double top = full->vmin;
    const double pad = SHEET_LAYERS_SEAM_REACH_PX * SHEET_LAYERS_SEAM_PASSES + 3.0;
    for (size_t v = 0; v < m->nv; v++) {
        const double y = m->uv64 ? m->uv64[2*v+1] : (double)m->uv[2*v+1];
        if (!isfinite(y)) return full->H;
        if (y > top) top = y;
    }
    top = ceil(top - full->vmin) + pad;
    return top < (double)full->H ? (size_t)top : full->H;
}

static int export_tifxyz(const MeshBinData *m, CubeTable *ct, const float *normals, const uint8_t *face_skip,
                         const char *out_dir, const char *id, const char *js_in, const char *js_raw,
                         const char *js_axis, int depth, const RawtexPlan *full_in, long win_c0, long win_c1,
                         int trim_rows)
{
    RawtexUv uv = { m->uv64 ? NULL : m->uv, m->uv64 };
    RawtexPlan full;
    RawtexWindow cw;
    RawtexLayersOpts opt;
    RawtexLayersStats ls;
    RawtexHandedness hand;
    RawtexTifxyzMaskStats ms;
    RawtexTifxyzPiece *pc = NULL;
    size_t W = 0, H = 0, plane = 0, i = 0, np = 0, nref = 0, team = 0, mirror = 0, minority = 0, sW = 0, sH = 0, c0 = 0;
    float *pos = NULL;
    int8_t *sign = NULL;
    uint8_t *cmask = NULL, *smask = NULL, *ctmask = NULL;
    RawtexTifxyzMaskStats cms;
    char seg[2400], cpath[2400], spath[2400], lpath[2400], tpath[2400], uuid[600], extra[8600];
    char js_seg[4800], js_c[4800], js_s[4800], js_t[4800];
    double t0 = ves_clock_sec();
    double t_init = 0.0, t_geom = 0.0, t_reflect = 0.0, t_mask = 0.0, t_masks_out = 0.0, t_xyz_out = 0.0;
    FILE *fp = NULL;
    int rc = -1;

    memset(&hand, 0, sizeof hand);
    if (full_in != NULL) {
        full = *full_in;                  /* --window: the FULL sheet's plan (the mesh passed here is cropped) */
    } else if (Rawtex_plan_field(uv, m->nv, 1.0, 1.0, (size_t)6000000000ULL, NULL, &full) != 0 || !full.ok) {
        fprintf(stderr, "ERROR: the sheet does not fit the 1 px/vox raster caps (export it in --window blocks)\n");
        return -1;
    }
    if (full_in == NULL) { win_c0 = 0; win_c1 = (long)full.W; }
    if (win_c0 < 0 || win_c1 <= win_c0 || (size_t)win_c1 > full.W) {
        fprintf(stderr, "ERROR: window [%ld, %ld) outside the sheet's %zu columns\n", win_c0, win_c1, full.W);
        return -1;
    }
    /* the corner grid: node (r, c) samples UV (umin + c0 + c, vmin + r), the bake pixels' corners of sheet columns
     * [c0, c1); the upper bounds sit just inside the last node so floating-point spans never add a column */
    c0 = (size_t)win_c0; sW = (size_t)(win_c1 - win_c0);
    sH = trim_rows ? sheet_occupied_rows(m, &full) : full.H;
    cw.umin = full.umin + (double)c0 - 0.5; cw.umax = cw.umin + (double)(sW + 1) - 1e-6;
    cw.vmin = full.vmin - 0.5; cw.vmax = cw.vmin + (double)(sH + 1) - 1e-6;
    W = sW + 1; H = sH + 1; plane = W * H;
    if (sH != full.H) fprintf(stderr, "  occupied rows: %zu of %zu (grid origin and pitch unchanged)\n", sH, full.H);
    pos = (float *)malloc(3 * plane * sizeof *pos);
    sign = (int8_t *)calloc(plane, 1);
    cmask = (uint8_t *)malloc(plane);
    ctmask = (uint8_t *)malloc(plane);
    smask = (uint8_t *)malloc(sW * sH);
    if (pos == NULL || sign == NULL || cmask == NULL || ctmask == NULL || smask == NULL) {
        fprintf(stderr, "ERROR: out of memory for a %zu x %zu node grid\n", W, H);
        goto done;
    }
    for (i = 0; i < 3 * plane; i++) pos[i] = NAN;
    memset(&opt, 0, sizeof opt);
    opt.depth = depth; opt.step = SHEET_LAYERS_STEP_VOX; opt.offset = SHEET_LAYERS_OFFSET_VOX;
    opt.tile_cols = SHEET_LAYERS_TILE_COLS; opt.chunk = SHEET_LAYERS_CHUNK;
    opt.stretch_ratio = SHEET_LAYERS_STRETCH_RATIO; opt.stretch_floor = SHEET_LAYERS_STRETCH_FLOOR;
    opt.seam_reach = SHEET_LAYERS_SEAM_REACH_PX; opt.seam_tol = SHEET_LAYERS_SEAM_TOL_VOX;
    opt.seam_passes = SHEET_LAYERS_SEAM_PASSES;
    opt.window = &cw; opt.hand = &hand;
    opt.pos_sink = pos; opt.sign_sink = sign; opt.sink_w = W; opt.sink_h = H;
    t_init = ves_clock_sec();
    if (RawtexLayers_write(NULL, NULL, NULL, m->verts, uv, m->nv, m->faces, m->nf, normals, face_skip, &opt,
                           NULL, &ls) != 0 || ls.W != W || ls.H != H) {
        fprintf(stderr, "ERROR: corner-grid geometry failed\n");
        goto done;
    }
    t_geom = ves_clock_sec();
    np = hand.npieces;
    pc = (RawtexTifxyzPiece *)calloc(np ? np : 1, sizeof *pc);
    if (pc == NULL) goto done;
    for (i = 0; i < np; i++) {
        const RawtexPieceHand *h = &hand.pieces[i];
        pc[i].col0 = h->col0; pc[i].col1 = h->col1; pc[i].row0 = h->row0; pc[i].row1 = h->row1;
        pc[i].px_team = h->px_team; pc[i].px_mirror = h->px_mirror;
        team += h->px_team; mirror += h->px_mirror;
        minority += h->px_team < h->px_mirror ? h->px_team : h->px_mirror;
    }
    nref = RawtexTifxyz_reflect(pos, sign, W, H, pc, np);
    if (sW != full.W)                     /* a window must not cut a reflected piece: its mirror spans its whole run */
        for (i = 0; i < np; i++)
            if (pc[i].reflected && window_cuts_run(pc[i].col0, pc[i].col1, W, win_c0, win_c1, full.W)) {
                fprintf(stderr, "ERROR: the window [%ld, %ld) cuts a mirror-imaged piece (canvas columns [%zu, %zu)); "
                        "put window bounds in empty columns\n", win_c0, win_c1, pc[i].col0, pc[i].col1);
                goto done;
            }
    t_reflect = ves_clock_sec();
    /* the inference mask (layers inward), and the CT mask: the same pixels whichever way their layers run -- a
     * composite over a band symmetric in depth (a CT sheet) is valid on both */
    if (RawtexTifxyz_canvas_mask(pos, sign, W, H, ct, depth, SHEET_LAYERS_STEP_VOX, 1, cmask, &ms) != 0 ||
        RawtexTifxyz_canvas_mask(pos, NULL, W, H, ct, depth, SHEET_LAYERS_STEP_VOX, 1, ctmask, &cms) != 0 ||
        RawtexTifxyz_canvas_to_sheet(cmask, W, H, pc, np, smask, sW, sH) != 0) {
        fprintf(stderr, "ERROR: canvas mask failed\n");
        goto done;
    }
    t_mask = ves_clock_sec();
    fprintf(stderr, "  tifxyz: %zu x %zu nodes (%zu painted + %zu seam-filled); %zu pieces, %zu reflected "
            "(census %zu team / %zu mirror px, %zu minority)\n", W, H, ls.painted_px, ls.filled_px, np, nref, team,
            mirror, minority);
    fprintf(stderr, "  vc_render canvas: %zu px rendered, %zu clean, %zu polluted, %zu reversed, %zu missing RAW "
            "-> %zu in the inference mask\n", ms.rendered_px, ms.clean_px, ms.polluted_px, ms.reversed_px,
            ms.unsupported_px, ms.mask_px);
    snprintf(seg, sizeof seg, "%s/%s_tifxyz", out_dir, id);
    snprintf(uuid, sizeof uuid, "%s_tifxyz", id);
    snprintf(cpath, sizeof cpath, "%s/%s_vcrender_mask.tif", out_dir, id);
    snprintf(spath, sizeof spath, "%s/%s_vcrender_sheet_mask.tif", out_dir, id);
    snprintf(lpath, sizeof lpath, "%s/%s_tifxyz_ledger.json", out_dir, id);
    snprintf(tpath, sizeof tpath, "%s/%s_vcrender_ct_mask.tif", out_dir, id);
    snprintf(extra, sizeof extra,
             "\"source\": \"scrollfiesta sheet_layers --tifxyz\",\n  \"mesh\": %s,\n  \"raw\": %s,\n"
             "  \"grid\": \"node (r, c) = the sheet point at UV (%.17g + c, %.17g + r): the corners of the review "
             "bake's pixels; mirror-imaged pieces reflected (ledger)\",\n  \"reflected_pieces\": %zu",
             js_in, js_raw, full.umin + (double)c0, full.vmin, nref);
    /* deflate strips (2026-10-21): a block canvas spans every sheet row and is ~90% filler; written plain, its masks
     * and planes were ~4.6 GB a block of the mechanical D: (TiffIO_save_deflate: same strips and values) */
    if (H > (size_t)INT32_MAX || W > (size_t)INT32_MAX ||
        ves_ensure_parent_dir(cpath) != 0 || TiffIO_save_deflate(cpath, cmask, 1, (int)H, (int)W) != 0 ||
        TiffIO_save_deflate(spath, smask, 1, (int)sH, (int)sW) != 0 ||
        TiffIO_save_deflate(tpath, ctmask, 1, (int)H, (int)W) != 0) {
        fprintf(stderr, "ERROR: cannot write the vc_render masks\n");
        goto done;
    }
    t_masks_out = ves_clock_sec();
    if (RawtexTifxyz_write_packed(seg, uuid, pos, W, H, extra) != 0) goto done;
    t_xyz_out = ves_clock_sec();
    fprintf(stderr, "  tifxyz phases: init=%.3f geometry=%.3f reflect=%.3f masks=%.3f write_masks=%.3f write_xyz=%.3f seconds\n",
            t_init - t0, t_geom - t_init, t_reflect - t_geom, t_mask - t_reflect,
            t_masks_out - t_mask, t_xyz_out - t_masks_out);
    json_str(js_seg, sizeof js_seg, seg);
    json_str(js_c, sizeof js_c, cpath);
    json_str(js_s, sizeof js_s, spath);
    json_str(js_t, sizeof js_t, tpath);
    if ((fp = fopen(lpath, "wb")) == NULL) { fprintf(stderr, "ERROR: cannot write %s\n", lpath); goto done; }
    fprintf(fp,
        "{\n  \"schema\": \"sheet-tifxyz-ledger-v1\",\n  \"mesh\": %s,\n  \"raw\": %s,\n  \"axis\": %s,\n"
        "  \"segment\": %s,\n  \"uuid\": \"%s\",\n"
        "  \"sheet_grid\": {\"origin_uv\": [%.17g, %.17g], \"shape_hw\": [%zu, %zu], "
        "\"pixel_center_rule\": \"origin + (index + 0.5)\"},\n"
        "  \"node_grid\": {\"origin_uv\": [%.17g, %.17g], \"shape_hw\": [%zu, %zu], "
        "\"node_rule\": \"node (r, c) = the sheet point at UV origin + (c, r): the sheet pixels' corners\"},\n"
        "  \"canvas\": \"vc_render_tifxyz --scale 1 --group-idx 0 renders a node_grid-sized canvas; canvas (r, c) "
        "= sheet pixel (r, c), except canvas columns [col0 - 1, col1) of a reflected piece: sheet pixel "
        "(r, col0 + col1 - 2 - c)\",\n"
        "  \"render\": {\"num_slices\": %d, \"slice_step\": %.3f, \"flip_normals\": true, \"scale\": 1, "
        "\"group_idx\": 0, \"layers\": \"slice k at the bilinear cell point + (k - %d) vox along -normalize(dP/dcol "
        "x dP/drow): inward on every team-handed (and every reflected) piece\"},\n"
        "  \"canvas_mask\": %s,\n  \"sheet_mask\": %s,\n  \"canvas_ct_mask\": %s,\n  \"ct_mask_px\": %zu,\n"
        "  \"mask_stats\": {\"rendered_px\": %zu, \"clean_px\": %zu, \"polluted_px\": %zu, \"reversed_px\": %zu, "
        "\"missing_raw_px\": %zu, \"mask_px\": %zu},\n"
        "  \"nodes\": {\"painted\": %zu, \"seam_filled\": %zu, \"multi_cover\": %zu, \"uv_stretched_faces\": %zu},\n"
        "  \"handedness\": {\"pieces\": %zu, \"reflected\": %zu, \"px_team\": %zu, \"px_mirror\": %zu, "
        "\"minority_px\": %zu},\n"
        "  \"piece_fields\": [\"col0\", \"col1\", \"row0\", \"row1\", \"px_team\", \"px_mirror\", \"reflected\"],\n"
        "  \"window\": {\"col0\": %zu, \"col1\": %zu, \"full_sheet_shape_hw\": [%zu, %zu], "
        "\"full_origin_uv\": [%.17g, %.17g], \"rule\": \"sheet column c of this export = column col0 + c of the full "
        "sheet grid\"},\n"
        "  \"pieces\": [",
        js_in, js_raw, js_axis, js_seg, uuid, full.umin + (double)c0, full.vmin, sH, sW, full.umin + (double)c0,
        full.vmin, H, W,
        depth, SHEET_LAYERS_STEP_VOX, (depth - 1) / 2, js_c, js_s, js_t, cms.mask_px, ms.rendered_px, ms.clean_px, ms.polluted_px,
        ms.reversed_px, ms.unsupported_px, ms.mask_px, ls.painted_px, ls.filled_px, ls.multi_px, ls.skip_uv_faces,
        np, nref, team, mirror, minority, c0, c0 + sW, full.H, full.W, full.umin, full.vmin);
    for (i = 0; i < np; i++)
        fprintf(fp, "%s\n    [%zu, %zu, %zu, %zu, %zu, %zu, %d]", i ? "," : "", pc[i].col0, pc[i].col1, pc[i].row0,
                pc[i].row1, pc[i].px_team, pc[i].px_mirror, pc[i].reflected);
    fprintf(fp, "\n  ],\n  \"seconds\": %.2f\n}\n", ves_clock_sec() - t0);
    if (fclose(fp) != 0) { fp = NULL; fprintf(stderr, "ERROR: cannot write %s\n", lpath); goto done; }
    fprintf(stderr, "[sheet_layers] SUMMARY tifxyz id=%s nodes=%zux%zu pieces=%zu reflected=%zu mask=%zu (%.1fs)\n",
            id, W, H, np, nref, ms.mask_px, ves_clock_sec() - t0);
    rc = 0;
done:
    RawtexHandedness_free(&hand);
    free(pc); free(pos); free(sign); free(cmask); free(ctmask); free(smask);
    return rc;
}

/* sheet_layers --canvas-to-sheet <ledger.json> <canvas.tif> <out.tif> [--stretch LO HI]: a raster inferred or
 * rendered on the vc_render canvas of a --tifxyz export (node_grid-sized) onto the bake grid, reflected pieces
 * un-reflected; --stretch first applies the review bake's contrast window (the LO..HI percentiles over the ledger's
 * canvas mask, 0 off it) -- for a CT composite. */
static int canvas_to_sheet_main(int argc, char **argv)
{
    Arena_T a = NULL;
    const JsonValue *j = NULL, *ng = NULL, *sg = NULL, *pcs = NULL;
    const char *err = NULL;
    RawtexTifxyzPiece *pc = NULL;
    uint8_t *canvas = NULL, *sheet = NULL;
    size_t cw = 0, ch = 0, nW = 0, nH = 0, sW = 0, sH = 0, n = 0, i = 0, nref = 0;
    int rc = 1, stretch = 0, lo = 0, hi = 255;
    double pct_lo = 1.0, pct_hi = 99.0;
    if (argc == 8 && strcmp(argv[5], "--stretch") == 0) {
        stretch = 1;
        pct_lo = strtod(argv[6], NULL);
        pct_hi = strtod(argv[7], NULL);
    } else if (argc == 8 && strcmp(argv[5], "--stretch-values") == 0) {
        stretch = 2;                     /* a given window (sheet_layers --stretch-window over all blocks) */
        lo = (int)strtol(argv[6], NULL, 10);
        hi = (int)strtol(argv[7], NULL, 10);
        if (lo < 0 || hi > 255 || hi <= lo) { fprintf(stderr, "bad --stretch-values\n"); return 1; }
    } else if (argc != 5) {
        fprintf(stderr, "usage: sheet_layers --canvas-to-sheet <ledger.json> <canvas.tif> <out.tif> "
                        "[--stretch PCT_LO PCT_HI | --stretch-values LO HI]\n");
        return 1;
    }
    a = Arena_new();
    j = Json_parse_file(a, argv[2], &err);
    ng = j != NULL ? Json_object_get(Json_object_get(j, "node_grid"), "shape_hw") : NULL;
    sg = j != NULL ? Json_object_get(Json_object_get(j, "sheet_grid"), "shape_hw") : NULL;
    pcs = j != NULL ? Json_object_get(j, "pieces") : NULL;
    if (j == NULL || Json_array_len(ng) != 2 || Json_array_len(sg) != 2 || Json_type(pcs) != JSON_ARRAY) {
        fprintf(stderr, "ERROR: %s is not a sheet-tifxyz ledger (%s)\n", argv[2], err ? err : "missing members");
        goto done;
    }
    nH = (size_t)Json_as_long(Json_array_get(ng, 0), 0); nW = (size_t)Json_as_long(Json_array_get(ng, 1), 0);
    sH = (size_t)Json_as_long(Json_array_get(sg, 0), 0); sW = (size_t)Json_as_long(Json_array_get(sg, 1), 0);
    n = Json_array_len(pcs);
    pc = (RawtexTifxyzPiece *)calloc(n ? n : 1, sizeof *pc);
    if (pc == NULL) goto done;
    for (i = 0; i < n; i++) {
        const JsonValue *p = Json_array_get(pcs, i);
        if (Json_array_len(p) != 7) { fprintf(stderr, "ERROR: piece %zu malformed\n", i); goto done; }
        pc[i].col0 = (size_t)Json_as_long(Json_array_get(p, 0), 0);
        pc[i].col1 = (size_t)Json_as_long(Json_array_get(p, 1), 0);
        pc[i].row0 = (size_t)Json_as_long(Json_array_get(p, 2), 0);
        pc[i].row1 = (size_t)Json_as_long(Json_array_get(p, 3), 0);
        pc[i].px_team = (size_t)Json_as_long(Json_array_get(p, 4), 0);
        pc[i].px_mirror = (size_t)Json_as_long(Json_array_get(p, 5), 0);
        pc[i].reflected = (int)Json_as_long(Json_array_get(p, 6), 0);
        nref += pc[i].reflected != 0;
    }
    if (RawtexTifxyz_load_gray(argv[3], &canvas, &cw, &ch) != 0) goto done;
    if (cw != nW || ch != nH || sW == 0 || sH == 0) {
        fprintf(stderr, "ERROR: canvas %zu x %zu is not the ledger's %zu x %zu node grid\n", cw, ch, nW, nH);
        goto done;
    }
    if (stretch) {              /* a CT composite shown as the review bake shows CT: its contrast window */
        const char *mp = Json_as_string(Json_object_get(j, Json_object_get(j, "canvas_ct_mask") != NULL ?
                                                              "canvas_ct_mask" : "canvas_mask"));
        uint8_t *cm = NULL;
        int D = 0, Hm = 0, Wm = 0;
        if (mp == NULL || TiffIO_load(a, mp, &cm, &D, &Hm, &Wm) != 0 || D != 1 || (size_t)Hm != ch ||
            (size_t)Wm != cw ||
            (stretch == 1 && RawtexTifxyz_stretch(canvas, cm, cw * ch, pct_lo, pct_hi, &lo, &hi) != 0)) {
            fprintf(stderr, "ERROR: cannot stretch %s over the ledger's canvas mask\n", argv[3]);
            goto done;
        }
        if (stretch == 2) RawtexTifxyz_apply_window(canvas, cm, cw * ch, lo, hi);
        if (stretch == 1)
            fprintf(stderr, "  contrast window [%d, %d] (%.1f-%.1f%% of the canvas mask)\n", lo, hi, pct_lo, pct_hi);
        else
            fprintf(stderr, "  contrast window [%d, %d] (given)\n", lo, hi);
    }
    sheet = (uint8_t *)malloc(sW * sH);
    if (sheet == NULL || RawtexTifxyz_canvas_to_sheet(canvas, cw, ch, pc, n, sheet, sW, sH) != 0 ||
        RawtexTifxyz_save_gray(argv[4], sheet, sW, sH) != 0) {
        fprintf(stderr, "ERROR: canvas-to-sheet failed for %s\n", argv[3]);
        goto done;
    }
    fprintf(stderr, "[sheet_layers] canvas %zu x %zu -> sheet %zu x %zu (%zu of %zu pieces un-reflected): %s\n", cw,
            ch, sW, sH, nref, n, argv[4]);
    rc = 0;
done:
    free(pc); free(canvas); free(sheet);
    Arena_dispose(&a);
    return rc;
}

/* One block of --windows: what `--tifxyz --window c0 c1` writes for it, from its crop mc of the loaded mesh -- normals,
 * inward orientation, the RAW table over the crop and the export, in main()'s order. 0 = written. */
static int export_window_one(const MeshBinData *mc, const AsmAxis *axis, const char *raw_dir, const char *out_dir,
                             const char *id, const char *js_in, const char *js_raw, const char *js_axis, int depth,
                             const RawtexPlan *full, long c0, long c1, int trim_rows)
{
    Arena_T arena = Arena_new();
    CubeTable ct;
    RawtexOrientStats os;
    float *normals = NULL, *inward = NULL;
    uint8_t *face_skip = NULL, *reached = NULL;
    size_t faces_skipped = 0, reached_missing = 0, expected = 0;
    double reach = 0.0, t0 = ves_clock_sec();
    int rc = 1;
    inward = (float *)malloc(mc->nv * 3 * sizeof *inward);
    if (inward == NULL) { fprintf(stderr, "ERROR: out of memory\n"); goto done; }
    sheet_inward(arena, axis, mc->verts, mc->nv, inward);
    if (RawtexLayers_normals(&normals, mc->verts, mc->nv, mc->faces, mc->nf, inward, SHEET_LAYERS_NORMAL_SMOOTH, &os) != 0) {
        fprintf(stderr, "ERROR: normal orientation failed\n");
        goto done;
    }
    fprintf(stderr, "  orientation: %zu components, %zu flipped (%.1f%% of vote area), %zu weak; "
            "%.2f%% of vote area agrees with its component (%.1fs)\n", os.components, os.flipped,
            100.0 * os.flipped_area, os.weak, 100.0 * os.agree_area, ves_clock_sec() - t0);
    t0 = ves_clock_sec();
    reach = 0.5 * (double)(depth - 1) * SHEET_LAYERS_STEP_VOX + fabs(SHEET_LAYERS_OFFSET_VOX) + 2.0;
    if (cubetable_init(&ct, arena, raw_dir, SHEET_LAYERS_CHUNK, mc->verts, mc->nv, reach) != 0) {
        fprintf(stderr, "ERROR: cube table init failed for %s\n", raw_dir);
        goto done;
    }
    if (cubetable_prewarm_support(&ct) < 0) goto done;
    expected = cubetable_expected_chunks(&ct);
    if (!cubetable_is_complete(&ct) && expected > 0) {
        reached = (uint8_t *)ARENA_CALLOC(arena, expected, 1);
        reached_missing = cubetable_missing_reached(&ct, mc->verts, mc->faces, mc->nf, SHEET_LAYERS_BAKE_REACH_VOX,
                                                    reached);
        if (reached_missing > 0) {
            face_skip = (uint8_t *)calloc(mc->nf, 1);
            if (face_skip == NULL) { fprintf(stderr, "ERROR: out of memory\n"); goto done; }
            faces_skipped = cubetable_faces_reaching(&ct, mc->verts, mc->faces, mc->nf, SHEET_LAYERS_BAKE_REACH_VOX,
                                                     reached, face_skip);
        }
    }
    fprintf(stderr, "  RAW support: %d chunks available, %d missing (%zu reached by a face, %zu faces unpainted), %.1fs\n",
            ct.n_loaded, ct.n_missing, reached_missing, faces_skipped, ves_clock_sec() - t0);
    rc = export_tifxyz(mc, &ct, normals, face_skip, out_dir, id, js_in, js_raw, js_axis, depth, full, c0, c1, trim_rows) == 0 ? 0 : 1;
done:
    free(normals); free(inward); free(face_skip);
    Arena_dispose(&arena);
    return rc;
}

/* A window of --windows: its columns, padded U range, id and output folder, and its faces once bucketed. */
typedef struct ExportWindow {
    long c0, c1;
    double ulo, uhi;            /* the padded U range sheet_crop_u_copy would crop: [umin + c0 - pad, umin + c1 + pad) */
    char id[600];
    char *out;
    size_t n, off;              /* its faces in the shared list: list[off .. off + n) */
    int bad;
} ExportWindow;

/* The U span of face f. */
static void face_u_span(const MeshBinData *m, size_t f, double *lo, double *hi)
{
    int k = 0;
    for (k = 0; k < 3; k++) {
        double u = MeshBin_uv(m, sl_corner(m, f, k) * 2);
        if (k == 0 || u < *lo) *lo = u;
        if (k == 0 || u > *hi) *hi = u;
    }
}

/* The first window whose padded range ends past lo (windows sorted by c0 share one pad, so uhi ascends too). */
static size_t window_first_past(const ExportWindow *w, size_t nw, double lo)
{
    size_t a = 0, b = nw;
    while (a < b) {
        size_t mid = a + (b - a) / 2;
        if (w[mid].uhi > lo) b = mid; else a = mid + 1;
    }
    return a;
}

/* 2026-10-25 (the PHerc0358 32^3: 569 windows of a 1.26 G-face mesh, each crop ~45 s = 7 h of the prep): every face
 * bucketed into the windows it meets in ONE pass over the faces (a face meets a window when its U span [lo, hi] meets
 * the window's padded range, exactly sheet_crop_u_copy's test), in face order, so each window's face list is the crop's
 * face subset in the crop's order.  Two passes (count, fill) and no per-face storage.  *list_out: the shared face list
 * (every window's run; 4-byte entries while the face count fits, else 8), freed by the caller.  0 = ok, -1 = out of
 * memory. */
static int windows_bucket(const MeshBinData *m, ExportWindow *w, size_t nw, SlFaceList *list_out)
{
    size_t f = 0, i = 0, total = 0;
    SlFaceList list = { NULL, NULL };
    size_t *fill = NULL;
    const int wide = sl_force_wide_list || m->nf > (size_t)UINT32_MAX;
    for (i = 0; i < nw; i++) w[i].n = 0;
    for (f = 0; f < m->nf; f++) {
        double lo = 0.0, hi = 0.0;
        face_u_span(m, f, &lo, &hi);
        for (i = window_first_past(w, nw, lo); i < nw && w[i].ulo <= hi; i++) w[i].n++;
    }
    for (i = 0; i < nw; i++) { w[i].off = total; total += w[i].n; }
    if (wide) list.u64 = (uint64_t *)malloc((total ? total : 1) * sizeof *list.u64);
    else list.u32 = (uint32_t *)malloc((total ? total : 1) * sizeof *list.u32);
    fill = (size_t *)calloc(nw ? nw : 1, sizeof *fill);
    if ((list.u32 == NULL && list.u64 == NULL) || fill == NULL) { sl_face_list_free(&list); free(fill); return -1; }
    for (f = 0; f < m->nf; f++) {
        double lo = 0.0, hi = 0.0;
        face_u_span(m, f, &lo, &hi);
        for (i = window_first_past(w, nw, lo); i < nw && w[i].ulo <= hi; i++) {
            size_t at = w[i].off + fill[i]++;
            if (wide) list.u64[at] = (uint64_t)f; else list.u32[at] = (uint32_t)f;
        }
    }
    free(fill);
    *list_out = list;
    return 0;
}

/* The window's mesh from its face list: the faces in list order, their vertices compacted in first-use order -- what
 * sheet_crop_u_copy builds for the same faces.  remap: nv entries, all -1 on entry and on exit (only the touched entries
 * are reset, so a window costs its own size, not the mesh's).  faces: the list, the window's run at [off, off + n).
 * The window's mesh is int32 (a block); -1 when it would not be.  0 = ok, -1 = out of memory. */
static int window_mesh(const MeshBinData *m, const SlFaceList *faces, size_t off, size_t n, int32_t *remap,
                       MeshBinData *out)
{
    float *nverts = NULL, *nuv = NULL;
    double *nuv64 = NULL;
    int32_t *nfaces = NULL;
    size_t i = 0, kv = 0;
    int k = 0;
    int too_big = 0;
    for (i = 0; i < n; i++)                               /* the vertex count: first uses */
        for (k = 0; k < 3; k++) {
            size_t v = sl_corner(m, sl_face_at(faces, off + i), k);
            if (remap[v] < 0) {
                if (kv >= (size_t)INT32_MAX) too_big = 1; else remap[v] = (int32_t)kv++;
            }
        }
    for (i = 0; i < n; i++)                               /* back to -1 before the real assignment below */
        for (k = 0; k < 3; k++) remap[sl_corner(m, sl_face_at(faces, off + i), k)] = -1;
    if (too_big || n > (size_t)INT32_MAX) return -1;      /* not a block */
    nverts = (float *)malloc((kv ? kv : 1) * 3 * sizeof *nverts);
    nfaces = (int32_t *)malloc((n ? n : 1) * 3 * sizeof *nfaces);
    if (m->uv64 != NULL) nuv64 = (double *)malloc((kv ? kv : 1) * 2 * sizeof *nuv64);
    else nuv = (float *)malloc((kv ? kv : 1) * 2 * sizeof *nuv);
    if (nverts == NULL || nfaces == NULL || (nuv64 == NULL && nuv == NULL)) {
        free(nverts); free(nfaces); free(nuv64); free(nuv);
        return -1;
    }
    kv = 0;
    for (i = 0; i < n; i++) {
        for (k = 0; k < 3; k++) {
            size_t v = sl_corner(m, sl_face_at(faces, off + i), k);
            if (remap[v] < 0) {
                size_t w = kv++;
                remap[v] = (int32_t)w;
                memcpy(&nverts[w * 3], &m->verts[v * 3], 3 * sizeof *nverts);
                if (nuv64 != NULL) { nuv64[w * 2] = m->uv64[v * 2]; nuv64[w * 2 + 1] = m->uv64[v * 2 + 1]; }
                else { nuv[w * 2] = m->uv[v * 2]; nuv[w * 2 + 1] = m->uv[v * 2 + 1]; }
            }
            nfaces[i * 3 + (size_t)k] = remap[v];
        }
    }
    for (i = 0; i < n; i++)                               /* leave remap all -1 for the next window */
        for (k = 0; k < 3; k++) remap[sl_corner(m, sl_face_at(faces, off + i), k)] = -1;
    memset(out, 0, sizeof *out);
    out->verts = nverts; out->faces = nfaces; out->uv = nuv; out->uv64 = nuv64; out->nv = kv; out->nf = n;
    return 0;
}

static int window_by_c0(const void *a, const void *b)
{
    const ExportWindow *x = (const ExportWindow *)a, *y = (const ExportWindow *)b;
    return (x->c0 > y->c0) - (x->c0 < y->c0);
}

/* --tifxyz --windows <list> (2026-10-13; the PHerc1218 tile-cut sheet's 31 single-block exports each re-read its
 * 1.15 G faces, ~72 of each block's ~99 s): every block of the list from ONE load of the mesh.  A list line is
 * "<c0> <c1> <id> <out_dir>" (out_dir is the rest of the line).  Each block gets exactly what `--tifxyz --window c0 c1
 * --id <id>` writes into <out_dir>; a block that fails is reported and the rest still run.  2026-10-25: the faces are
 * bucketed into the windows in one pass (windows_bucket) instead of a crop that scanned every face per window.
 * 0 = every block written. */
static int export_windows(const MeshBinData *m, const RawtexPlan *full, const char *vmesh, const char *raw_dir,
                          const char *axis_path, const char *list_path, int depth, int trim_rows)
{
    char line[4096], js_in[4200], js_raw[4200], js_axis[4200];
    FILE *lf = fopen(list_path, "rb");
    Arena_T axa = NULL;
    AsmAxis *axis = NULL;
    ExportWindow *w = NULL;
    SlFaceList list = { NULL, NULL };
    int32_t *remap = NULL;
    size_t nw = 0, cap = 0, i = 0, v = 0;
    int n = 0, bad = 0;
    double t0 = ves_clock_sec();
    if (lf == NULL) { fprintf(stderr, "ERROR: cannot read the window list %s\n", list_path); return 1; }
    axa = Arena_new();
    axis = AsmAxis_load(axa, axis_path);
    if (axis == NULL) { fprintf(stderr, "ERROR: cannot load axis table %s\n", axis_path); fclose(lf); Arena_dispose(&axa); return 1; }
    json_str(js_in, sizeof js_in, vmesh);
    json_str(js_raw, sizeof js_raw, raw_dir);
    json_str(js_axis, sizeof js_axis, axis_path);
    while (fgets(line, sizeof line, lf) != NULL) {        /* every window first: the bucketing wants them all */
        long c0 = 0, c1 = 0;
        int pos = 0;
        size_t L = strlen(line);
        while (L > 0 && (line[L - 1] == '\n' || line[L - 1] == '\r' || line[L - 1] == ' ')) line[--L] = '\0';
        if (L == 0 || line[0] == '#') continue;
        if (nw == cap) {
            ExportWindow *grown = (ExportWindow *)realloc(w, (cap ? cap * 2 : 64) * sizeof *w);
            if (grown == NULL) { fprintf(stderr, "ERROR: out of memory\n"); bad++; break; }
            w = grown; cap = cap ? cap * 2 : 64;
        }
        memset(&w[nw], 0, sizeof w[nw]);
        if (sscanf(line, "%ld %ld %599s %n", &c0, &c1, w[nw].id, &pos) != 3 || line[pos] == '\0') {
            fprintf(stderr, "ERROR: bad window line '%s' (want: c0 c1 id out_dir)\n", line);
            bad++;
            continue;
        }
        n++;
        if (c0 < 0 || c1 <= c0 || (size_t)c1 > full->W) {
            fprintf(stderr, "ERROR: window [%ld, %ld) outside the sheet's %zu columns\n", c0, c1, full->W);
            bad++;
            continue;
        }
        w[nw].c0 = c0; w[nw].c1 = c1;
        w[nw].ulo = full->umin + (double)c0 - SHEET_LAYERS_WINDOW_PAD_PX;
        w[nw].uhi = full->umin + (double)c1 + SHEET_LAYERS_WINDOW_PAD_PX;
        w[nw].out = (char *)malloc(strlen(line + pos) + 1);
        if (w[nw].out == NULL) { fprintf(stderr, "ERROR: out of memory\n"); bad++; break; }
        strcpy(w[nw].out, line + pos);
        nw++;
    }
    fclose(lf);
    if (nw > 0) {
        cubetable_resident(1);                            /* the RAW chunks read for one window serve every later one */
        qsort(w, nw, sizeof *w, window_by_c0);
        remap = (int32_t *)malloc((m->nv ? m->nv : 1) * sizeof *remap);
        if (remap == NULL || windows_bucket(m, w, nw, &list) != 0) {
            fprintf(stderr, "ERROR: out of memory bucketing %zu windows\n", nw);
            bad += (int)nw;
            nw = 0;
        } else {
            for (v = 0; v < m->nv; v++) remap[v] = -1;
            fprintf(stderr, "[sheet_layers] %zu windows: faces bucketed in one pass (%.1fs)\n", nw, ves_clock_sec() - t0);
        }
    }
    for (i = 0; i < nw; i++) {
        MeshBinData mc;
        double tw = ves_clock_sec();
        memset(&mc, 0, sizeof mc);
        if (w[i].n == 0 || window_mesh(m, &list, w[i].off, w[i].n, remap, &mc) != 0) {
            fprintf(stderr, "ERROR: no faces in window [%ld, %ld) (or out of memory)\n", w[i].c0, w[i].c1);
            MeshBin_dispose(&mc);
            bad++;
            continue;
        }
        fprintf(stderr, "[sheet_layers] window %s -> %s\n", w[i].id, w[i].out);
        fprintf(stderr, "  window: columns [%ld, %ld) of the full %zu x %zu grid (origin u %.17g, v %.17g); "
                "kept %zu of %zu faces, %zu of %zu verts\n", w[i].c0, w[i].c1, full->W, full->H, full->umin, full->vmin,
                mc.nf, m->nf, mc.nv, m->nv);
        if (export_window_one(&mc, axis, raw_dir, w[i].out, w[i].id, js_in, js_raw, js_axis, depth, full, w[i].c0, w[i].c1, trim_rows) != 0) {
            fprintf(stderr, "ERROR: window %s [%ld, %ld) failed\n", w[i].id, w[i].c0, w[i].c1);
            bad++;
        } else {
            fprintf(stderr, "[sheet_layers] window %s done (%.1fs)\n", w[i].id, ves_clock_sec() - tw);
        }
        MeshBin_dispose(&mc);
        if (i == 0)
            fprintf(stderr, "[sheet_layers] resident RAW store after the first window: %zu chunks, %.1f GB "
                    "(later windows take theirs from it)\n",
                    cubetable_resident_chunks(), (double)cubetable_resident_bytes() / 1073741824.0);
    }
    for (i = 0; i < nw; i++) free(w[i].out);
    free(w); sl_face_list_free(&list); free(remap);
    Arena_dispose(&axa);
    fprintf(stderr, "[sheet_layers] SUMMARY windows=%d failed=%d\n", n, bad);
    return n > 0 && bad == 0 ? 0 : 1;
}

/* The block file of --split-windows: one window's columns, the full sheet grid to the last bit (%.17g round-trips a
 * double exactly), and the name the export records as its mesh.  Written beside <id>_block.vmesh. */
static int block_json_write(const char *path, const ExportWindow *w, const RawtexPlan *full, const char *source_name,
                            const MeshBinData *m, const MeshBinData *mc)
{
    char tmp[4200], js_src[4200], js_id[1300];
    FILE *f = NULL;
    if (snprintf(tmp, sizeof tmp, "%s.%d.tmp", path, ves_getpid()) >= (int)sizeof tmp) return -1;
    json_str(js_src, sizeof js_src, source_name);
    json_str(js_id, sizeof js_id, w->id);
    f = fopen(tmp, "wb");
    if (f == NULL) return -1;
    fprintf(f, "{\"schema\": \"sheet-layers-block-v1\", \"id\": %s, \"c0\": %ld, \"c1\": %ld, \"source_name\": %s,\n"
               " \"source_nv\": %zu, \"source_nf\": %zu, \"block_nv\": %zu, \"block_nf\": %zu,\n"
               " \"plan\": {\"umin\": %.17g, \"umax\": %.17g, \"vmin\": %.17g, \"vmax\": %.17g, \"W\": %zu, \"H\": %zu,"
               " \"need_du\": %.17g, \"need_dv\": %.17g, \"max_px\": %zu, \"ok\": %d}}\n",
            js_id, w->c0, w->c1, js_src, m->nv, m->nf, mc->nv, mc->nf, full->umin, full->umax, full->vmin, full->vmax,
            full->W, full->H, full->need_du, full->need_dv, full->max_px, full->ok);
    if (fclose(f) != 0) { remove(tmp); return -1; }
    remove(path);
    if (rename(tmp, path) != 0) { remove(tmp); return -1; }
    return 0;
}

/* --split-windows RENDER LIST OUT [--source-name NAME] (2026-11-29, vesuvius-c-1f; the PHerc0358 column as ONE sheet on
 * the worker, the user's choice): the heavy half of `--tifxyz --windows`.  ONE load of the render (a VESMESH2 render read
 * wide), the full grid planned exactly as --windows plans it, every face bucketed into the listed windows
 * (windows_bucket), and each window's own mesh (window_mesh: int32, VESMESH1, the render's UV width) written as
 * OUT/<id>_block.vmesh with OUT/<id>_block.json.  `--tifxyz --block OUT/<id>_block.json` on that block mesh then
 * writes what `--tifxyz --windows` writes for the window: the same mesh, grid, columns and recorded mesh name reach
 * export_window_one.  NAME (default: the render's path) is the mesh the exports record -- the take-in's own path of
 * the render, so a split made on another host leaves the same ledgers.  A list line is "<c0> <c1> <id>"; anything
 * after the id is ignored.  "[sheet_layers] block <id> written" as each lands.  0 = every block written. */
static int split_windows_main(int argc, char **argv)
{
    const char *render = NULL, *list_path = NULL, *out_dir = NULL, *source_name = NULL;
    char vmesh[4096], line[4096], path[4200];
    MeshBinData m;
    RawtexPlan full;
    ExportWindow *w = NULL;
    SlFaceList list = { NULL, NULL };
    int32_t *remap = NULL;
    size_t nw = 0, cap = 0, v = 0;
    int bad = 0, wide = 0, i = 0;
    double t0 = ves_clock_sec();
    FILE *lf = NULL;
    MeshBinHeader hh;
    if (argc < 5) {
        fprintf(stderr, "usage: sheet_layers --split-windows <render.vmesh> <list> <out_dir> [--source-name NAME]\n");
        return 1;
    }
    render = argv[2]; list_path = argv[3]; out_dir = argv[4];
    for (i = 5; i < argc; i++) {
        if (strcmp(argv[i], "--source-name") == 0 && i + 1 < argc) source_name = argv[++i];
        else { fprintf(stderr, "unknown option %s\n", argv[i]); return 1; }
    }
    memset(&m, 0, sizeof m);
    if (MeshBin_companion_path(render, vmesh, sizeof vmesh) != 0) { fprintf(stderr, "ERROR: cannot read %s\n", render); return 1; }
    if (source_name == NULL) source_name = vmesh;
    wide = MeshBin_header(vmesh, &hh) == 0 && (hh.flags & MESH_BIN_FACES_I64) != 0;
    if ((wide ? MeshBin_read_wide_malloc(vmesh, &m) : MeshBin_read_precise_malloc(vmesh, &m)) != 0 ||
        (m.uv == NULL && m.uv64 == NULL) || m.nv == 0 || m.nf == 0) {
        fprintf(stderr, "ERROR: cannot read a UV-carrying mesh from %s\n", render);
        MeshBin_dispose(&m);
        return 1;
    }
    for (v = 0; v < m.nv * 3; v++)
        if (!isfinite(m.verts[v])) { fprintf(stderr, "ERROR: non-finite vertex coordinate\n"); MeshBin_dispose(&m); return 1; }
    fprintf(stderr, "[sheet_layers] split %s (%s): %zu verts, %zu faces -> %s\n", vmesh, wide ? "VESMESH2" : "VESMESH1",
            m.nv, m.nf, out_dir);
    if (Rawtex_plan_field((RawtexUv){ m.uv64 ? NULL : m.uv, m.uv64 }, m.nv, 1.0, 1.0, (size_t)6000000000ULL,
                          NULL, &full) != 0) {
        fprintf(stderr, "ERROR: the sheet's plan failed\n");
        MeshBin_dispose(&m);
        return 1;
    }
    lf = fopen(list_path, "rb");
    if (lf == NULL) { fprintf(stderr, "ERROR: cannot read the window list %s\n", list_path); MeshBin_dispose(&m); return 1; }
    while (fgets(line, sizeof line, lf) != NULL) {
        long c0 = 0, c1 = 0;
        size_t L = strlen(line);
        while (L > 0 && (line[L - 1] == '\n' || line[L - 1] == '\r' || line[L - 1] == ' ')) line[--L] = '\0';
        if (L == 0 || line[0] == '#') continue;
        if (nw == cap) {
            ExportWindow *grown = (ExportWindow *)realloc(w, (cap ? cap * 2 : 64) * sizeof *w);
            if (grown == NULL) { fprintf(stderr, "ERROR: out of memory\n"); bad++; break; }
            w = grown; cap = cap ? cap * 2 : 64;
        }
        memset(&w[nw], 0, sizeof w[nw]);
        if (sscanf(line, "%ld %ld %599s", &c0, &c1, w[nw].id) != 3 || c0 < 0 || c1 <= c0 || (size_t)c1 > full.W) {
            fprintf(stderr, "ERROR: bad window line '%s' (want: c0 c1 id; columns inside the sheet's %zu)\n", line, full.W);
            bad++;
            continue;
        }
        w[nw].c0 = c0; w[nw].c1 = c1;
        w[nw].ulo = full.umin + (double)c0 - SHEET_LAYERS_WINDOW_PAD_PX;
        w[nw].uhi = full.umin + (double)c1 + SHEET_LAYERS_WINDOW_PAD_PX;
        nw++;
    }
    fclose(lf);
    if (nw > 0 && bad == 0) {
        qsort(w, nw, sizeof *w, window_by_c0);
        remap = (int32_t *)malloc((m.nv ? m.nv : 1) * sizeof *remap);
        if (remap == NULL || windows_bucket(&m, w, nw, &list) != 0) {
            fprintf(stderr, "ERROR: out of memory bucketing %zu windows\n", nw);
            bad += (int)nw;
            nw = 0;
        } else {
            for (v = 0; v < m.nv; v++) remap[v] = -1;
            fprintf(stderr, "[sheet_layers] %zu windows: faces bucketed in one pass (%.1fs)\n", nw, ves_clock_sec() - t0);
        }
    } else if (bad) {
        nw = 0;                                          /* a bad list writes nothing */
    }
    for (v = 0; v < nw; v++) {
        MeshBinData mc;
        int rc = 0;
        memset(&mc, 0, sizeof mc);
        if (w[v].n == 0 || window_mesh(&m, &list, w[v].off, w[v].n, remap, &mc) != 0) {
            fprintf(stderr, "ERROR: no faces in window [%ld, %ld) (or out of memory)\n", w[v].c0, w[v].c1);
            MeshBin_dispose(&mc);
            bad++;
            continue;
        }
        if (snprintf(path, sizeof path, "%s/%s_block.vmesh", out_dir, w[v].id) >= (int)sizeof path) rc = -1;
        else rc = mc.uv64 ? MeshBin_write_uv64(path, mc.verts, mc.nv, mc.faces, mc.nf, mc.uv64)
                          : MeshBin_write(path, mc.verts, mc.nv, mc.faces, mc.nf, mc.uv);
        if (rc == 0 && snprintf(path, sizeof path, "%s/%s_block.json", out_dir, w[v].id) < (int)sizeof path)
            rc = block_json_write(path, &w[v], &full, source_name, &m, &mc);
        if (rc != 0) { fprintf(stderr, "ERROR: cannot write block %s\n", w[v].id); bad++; }
        else fprintf(stderr, "[sheet_layers] block %s written (%zu faces, %zu verts)\n", w[v].id, mc.nf, mc.nv);
        MeshBin_dispose(&mc);
    }
    free(w); sl_face_list_free(&list); free(remap);
    MeshBin_dispose(&m);
    fprintf(stderr, "[sheet_layers] SUMMARY split windows=%zu failed=%d (%.1fs)\n", nw, bad, ves_clock_sec() - t0);
    return nw > 0 && bad == 0 ? 0 : 1;
}

/* The block of --split-windows for --tifxyz --block: the full grid, the window's columns and the recorded mesh name,
 * checked against the loaded block mesh.  0 = ok. */
static int block_json_read(const char *path, const MeshBinData *m, RawtexPlan *full, long *c0, long *c1,
                           char *source_name, size_t cap)
{
    Arena_T a = Arena_new();
    const char *err = NULL;
    const JsonValue *j = Json_parse_file(a, path, &err), *p = NULL;
    const char *schema = NULL, *src = NULL;
    double v = 0.0;
    int rc = -1;
    if (j == NULL) { fprintf(stderr, "ERROR: cannot parse %s: %s\n", path, err ? err : "?"); goto done; }
    schema = Json_as_string(Json_object_get(j, "schema"));
    src = Json_as_string(Json_object_get(j, "source_name"));
    p = Json_object_get(j, "plan");
    if (schema == NULL || strcmp(schema, "sheet-layers-block-v1") != 0 || src == NULL || p == NULL ||
        strlen(src) + 1 > cap) { fprintf(stderr, "ERROR: %s is not a sheet-layers-block-v1 record\n", path); goto done; }
    memset(full, 0, sizeof *full);
    full->umin = Json_member_double(p, "umin", NAN); full->umax = Json_member_double(p, "umax", NAN);
    full->vmin = Json_member_double(p, "vmin", NAN); full->vmax = Json_member_double(p, "vmax", NAN);
    full->need_du = Json_member_double(p, "need_du", NAN); full->need_dv = Json_member_double(p, "need_dv", NAN);
    v = Json_member_double(p, "W", -1); full->W = v >= 0 ? (size_t)v : 0;
    v = Json_member_double(p, "H", -1); full->H = v >= 0 ? (size_t)v : 0;
    v = Json_member_double(p, "max_px", -1); full->max_px = v >= 0 ? (size_t)v : 0;
    full->ok = (int)Json_member_double(p, "ok", 0);
    *c0 = (long)Json_member_double(j, "c0", -1); *c1 = (long)Json_member_double(j, "c1", -1);
    if (!isfinite(full->umin) || !isfinite(full->vmin) || full->W == 0 || full->H == 0 || *c0 < 0 || *c1 <= *c0 ||
        (size_t)*c1 > full->W) { fprintf(stderr, "ERROR: %s: bad grid or columns\n", path); goto done; }
    if ((size_t)Json_member_double(j, "block_nv", -1) != m->nv || (size_t)Json_member_double(j, "block_nf", -1) != m->nf) {
        fprintf(stderr, "ERROR: %s names a block of %.0f verts / %.0f faces, the mesh has %zu / %zu\n", path,
                Json_member_double(j, "block_nv", -1), Json_member_double(j, "block_nf", -1), m->nv, m->nf);
        goto done;
    }
    memcpy(source_name, src, strlen(src) + 1);
    rc = 0;
done:
    Arena_dispose(&a);
    return rc;
}

/* windows_bucket + window_mesh against sheet_crop_u_copy: a mesh of 60 faces at U spans scattered over 0..300 (some
 * straddling a window edge, some inside a pad), three windows -> the same faces, the same vertices, the same order.
 * (2026-11-29) Three ways: int32 faces and a 4-byte list (every VESMESH1 render); the same faces as faces64 (a VESMESH2
 * render read wide); faces64 with the 8-byte list (past 2^32 faces).  Every way's blocks equal the int32 mesh's crop. */
static int windows_bucket_selftest(void)
{
    int fails = 0, mode = 0;
    MeshBinData m;
    ExportWindow w[3];
    SlFaceList list = { NULL, NULL };
    int32_t *remap = NULL, *faces32 = NULL;
    int64_t *faces64 = NULL;
    size_t f = 0, v = 0, i = 0;
    unsigned seed = 12345u;
    memset(&m, 0, sizeof m);
    memset(w, 0, sizeof w);
    m.nv = 180; m.nf = 60;
    m.verts = (float *)calloc(m.nv * 3, sizeof(float));
    m.uv64 = (double *)calloc(m.nv * 2, sizeof(double));
    m.faces = (int32_t *)calloc(m.nf * 3, sizeof(int32_t));
    remap = (int32_t *)malloc(m.nv * sizeof *remap);
    if (m.verts == NULL || m.uv64 == NULL || m.faces == NULL || remap == NULL) { fprintf(stderr, "  FAIL: alloc\n"); return 1; }
    for (f = 0; f < m.nf; f++) {
        double base = 0.0;
        seed = seed * 1103515245u + 12345u;                                      /* LCG */
        base = (double)(seed % 29000u) / 100.0;                                  /* 0..290 */
        for (v = 0; v < 3; v++) {
            size_t k = f * 3 + v;
            m.faces[k] = (int32_t)k;
            m.verts[k * 3] = (float)k; m.verts[k * 3 + 1] = (float)f; m.verts[k * 3 + 2] = 1.0f;
            seed = seed * 1103515245u + 12345u;
            m.uv64[k * 2] = base + (double)(seed % 1200u) / 100.0;                /* a span up to 12 wide */
            m.uv64[k * 2 + 1] = (double)f;
        }
    }
    m.faces[7 * 3 + 1] = 2 * 3;                                                  /* two faces sharing a vertex */
    faces32 = m.faces;
    faces64 = (int64_t *)malloc(m.nf * 3 * sizeof *faces64);
    if (faces64 == NULL) { fprintf(stderr, "  FAIL: alloc\n"); return 1; }
    for (f = 0; f < m.nf * 3; f++) faces64[f] = (int64_t)faces32[f];
    for (i = 0; i < 3; i++) { w[i].c0 = (long)i * 100; w[i].c1 = (long)(i + 1) * 100; w[i].ulo = (double)w[i].c0 - SHEET_LAYERS_WINDOW_PAD_PX; w[i].uhi = (double)w[i].c1 + SHEET_LAYERS_WINDOW_PAD_PX; }
    for (mode = 0; mode < 3 && !fails; mode++) {
        m.faces = mode == 0 ? faces32 : NULL;
        m.faces64 = mode == 0 ? NULL : faces64;
        sl_force_wide_list = mode == 2;
        if (windows_bucket(&m, w, 3, &list) != 0 || (mode == 2) != (list.u64 != NULL)) {
            fprintf(stderr, "  FAIL: windows_bucket (way %d)\n", mode); fails++;
        } else {
            for (v = 0; v < m.nv; v++) remap[v] = -1;
            for (i = 0; i < 3 && !fails; i++) {
                MeshBinData a, b, ref;
                memset(&a, 0, sizeof a); memset(&b, 0, sizeof b); memset(&ref, 0, sizeof ref);
                ref = m; ref.faces = faces32; ref.faces64 = NULL;                /* the reference: the int32 mesh's crop */
                if (sheet_crop_u_copy(&ref, w[i].ulo, w[i].uhi, &a) != 0 || (w[i].n > 0 && window_mesh(&m, &list, w[i].off, w[i].n, remap, &b) != 0)) {
                    fprintf(stderr, "  FAIL: window %zu crops (way %d)\n", i, mode); fails++;
                } else if (a.nf != b.nf || a.nv != b.nv || (a.nf && memcmp(a.faces, b.faces, a.nf * 3 * sizeof(int32_t)) != 0) ||
                           (a.nv && (memcmp(a.verts, b.verts, a.nv * 3 * sizeof(float)) != 0 || memcmp(a.uv64, b.uv64, a.nv * 2 * sizeof(double)) != 0))) {
                    fprintf(stderr, "  FAIL: window %zu (way %d): bucketed mesh (%zu faces, %zu verts) differs from the crop (%zu, %zu)\n", i, mode, b.nf, b.nv, a.nf, a.nv);
                    fails++;
                } else if (a.nf == 0) { fprintf(stderr, "  FAIL: window %zu holds no faces (a poor test)\n", i); fails++; }
                if (!fails && mode > 0) {                                        /* the wide mesh's own crop: the same block */
                    MeshBinData c;
                    memset(&c, 0, sizeof c);
                    if (sheet_crop_u_copy(&m, w[i].ulo, w[i].uhi, &c) != 0 || c.nf != a.nf || c.nv != a.nv ||
                        (a.nf && memcmp(a.faces, c.faces, a.nf * 3 * sizeof(int32_t)) != 0)) {
                        fprintf(stderr, "  FAIL: window %zu: the wide crop differs (way %d)\n", i, mode); fails++;
                    }
                    MeshBin_dispose(&c);
                }
                for (v = 0; v < m.nv && !fails; v++) if (remap[v] != -1) { fprintf(stderr, "  FAIL: remap not reset\n"); fails++; }
                MeshBin_dispose(&a); MeshBin_dispose(&b);
            }
        }
        sl_face_list_free(&list);
    }
    sl_force_wide_list = 0;
    free(remap); free(m.verts); free(m.uv64); free(faces32); free(faces64);
    fprintf(stderr, "  windows bucket selftest (int32 / VESMESH2 faces / 8-byte list): %s\n", fails ? "FAIL" : "ok");
    return fails;
}

/* sheet_layers --stretch-window PCT_LO PCT_HI <ledger.json> <canvas.tif> [<ledger.json> <canvas.tif> ...]:
 * the review bake's contrast window over ALL the given canvases (a sheet exported in --window blocks: CT
 * composites of every block), i.e. the percentile rule of --canvas-to-sheet --stretch on the summed 256-bin
 * histograms of each canvas over its ledger's CT mask.  Prints {"lo": L, "hi": H, "count": N} on stdout for
 * --canvas-to-sheet ... --stretch-values L H. */
static int stretch_window_main(int argc, char **argv)
{
    size_t hist[256], cnt = 0;
    double pct_lo = 0.0, pct_hi = 0.0;
    int k = 0, lo = 0, hi = 255, rc = 1, b = 0;
    if (argc < 6 || (argc - 4) % 2 != 0) {
        fprintf(stderr, "usage: sheet_layers --stretch-window PCT_LO PCT_HI <ledger.json> <canvas.tif> "
                        "[<ledger.json> <canvas.tif> ...]\n");
        return 1;
    }
    pct_lo = strtod(argv[2], NULL);
    pct_hi = strtod(argv[3], NULL);
    memset(hist, 0, sizeof hist);
    for (k = 4; k + 1 < argc; k += 2) {
        Arena_T a = Arena_new();
        const char *err = NULL, *mp = NULL;
        const JsonValue *j = Json_parse_file(a, argv[k], &err);
        uint8_t *canvas = NULL, *cm = NULL;
        size_t cw = 0, ch = 0;
        int D = 0, Hm = 0, Wm = 0, ok = 0;
        mp = j != NULL ? Json_as_string(Json_object_get(j, Json_object_get(j, "canvas_ct_mask") != NULL ?
                                                           "canvas_ct_mask" : "canvas_mask")) : NULL;
        ok = mp != NULL && RawtexTifxyz_load_gray(argv[k + 1], &canvas, &cw, &ch) == 0 &&
             TiffIO_load(a, mp, &cm, &D, &Hm, &Wm) == 0 && D == 1 && (size_t)Hm == ch && (size_t)Wm == cw;
        if (ok) RawtexTifxyz_histogram(canvas, cm, cw * ch, hist);
        free(canvas);
        Arena_dispose(&a);
        if (!ok) { fprintf(stderr, "ERROR: cannot read %s with %s's CT mask (%s)\n", argv[k + 1], argv[k],
                           err ? err : "size or member"); return 1; }
    }
    for (b = 0; b < 256; b++) cnt += hist[b];
    if (RawtexTifxyz_window(hist, pct_lo, pct_hi, &lo, &hi) != 0) { fprintf(stderr, "bad percentiles\n"); return 1; }
    printf("{\"lo\": %d, \"hi\": %d, \"count\": %zu, \"pct_lo\": %.3f, \"pct_hi\": %.3f, \"canvases\": %d}\n",
           lo, hi, cnt, pct_lo, pct_hi, (argc - 4) / 2);
    fprintf(stderr, "[sheet_layers] stretch window [%d, %d] over %zu masked px of %d canvases\n", lo, hi, cnt,
            (argc - 4) / 2);
    rc = 0;
    return rc;
}

/* sheet_layers --sheet-compose <out.tif> <H> <W> <col0> <block.tif> [<col0> <block.tif> ...] | @<blocks.txt>: an H x W
 * sheet-grid raster from rasters of its column blocks (each H rows; e.g. --canvas-to-sheet outputs of --window
 * exports), each placed at its first column; zero elsewhere.  Blocks may not overlap or overhang.  2026-10-25: composed
 * one 128-row band at a time straight into the tiled deflate (Big)TIFF RawtexTifxyz_save_gray writes (the same bytes):
 * the PHerc0358 32^3's 42030 x 3557209 page is 150 GB as a raster; peak memory is one band (W x 128) plus one block's
 * tile.  The blocks may be named in a file (block_list.h) -- 569 of them were a 60 k-character command line. */
typedef struct ComposeBlock {
    size_t c0, w, h;
    TIFF *tif;
    int tiled;
    uint32_t tw, th;
} ComposeBlock;

static int compose_open_block(const char *path, ComposeBlock *b)
{
    uint32_t w = 0, h = 0;
    uint16_t bps = 0, spp = 0;
    memset(b, 0, sizeof *b);
    /* "m": no memory mapping -- a band touches 569 files, and mapped reads became 4 KB page faults at 23 MB/s on the
     * 32^3 (the whole 150 GB in ~2 h); unmapped, libtiff reads each ~8 MB strip once, sequentially */
    b->tif = TIFFOpen(path, "rm");
    if (b->tif == NULL) { fprintf(stderr, "ERROR: cannot open %s\n", path); return -1; }
    TIFFGetField(b->tif, TIFFTAG_IMAGEWIDTH, &w);
    TIFFGetField(b->tif, TIFFTAG_IMAGELENGTH, &h);
    TIFFGetFieldDefaulted(b->tif, TIFFTAG_BITSPERSAMPLE, &bps);
    TIFFGetFieldDefaulted(b->tif, TIFFTAG_SAMPLESPERPIXEL, &spp);
    if (w == 0 || h == 0 || bps != 8 || spp != 1) {
        fprintf(stderr, "ERROR: %s is not an 8-bit gray TIFF\n", path);
        TIFFClose(b->tif); b->tif = NULL;
        return -1;
    }
    b->w = w; b->h = h;
    b->tiled = TIFFIsTiled(b->tif);
    if (b->tiled) {
        TIFFGetField(b->tif, TIFFTAG_TILEWIDTH, &b->tw);
        TIFFGetField(b->tif, TIFFTAG_TILELENGTH, &b->th);
        if (b->tw == 0 || b->th == 0) { fprintf(stderr, "ERROR: %s: bad tile size\n", path); TIFFClose(b->tif); b->tif = NULL; return -1; }
    }
    return 0;
}

/* rows [y0, y0 + rows) of block b into the W-wide band at column b->c0; scratch holds one of its tiles (tiled) or one
 * of its rows (stripped). */
static int compose_block_rows(ComposeBlock *b, size_t y0, size_t rows, uint8_t *band, size_t W, uint8_t *scratch)
{
    size_t r = 0;
    if (b->tiled) {
        size_t ty = (y0 / b->th) * b->th;                   /* every tile row meeting [y0, y0 + rows) */
        for (; ty < y0 + rows && ty < b->h; ty += b->th) {
            size_t tx = 0;
            for (tx = 0; tx < b->w; tx += b->tw) {
                const size_t cw = b->w - tx < b->tw ? b->w - tx : b->tw;
                size_t rr = 0;
                if (TIFFReadTile(b->tif, scratch, (uint32_t)tx, (uint32_t)ty, 0, 0) < 0) return -1;
                for (rr = 0; rr < b->th; rr++) {
                    const size_t y = ty + rr;
                    if (y < y0 || y >= y0 + rows || y >= b->h) continue;
                    memcpy(band + (y - y0) * W + b->c0 + tx, scratch + rr * b->tw, cw);
                }
            }
        }
    } else {
        for (r = 0; r < rows && y0 + r < b->h; r++) {
            if (TIFFReadScanline(b->tif, scratch, (uint32_t)(y0 + r), 0) < 0) return -1;
            memcpy(band + r * W + b->c0, scratch, b->w);
        }
    }
    return 0;
}

static int sheet_compose_main(int argc, char **argv)
{
    const uint32_t T = 128;
    const char *list = argc == 6 ? BlockList_arg(argv[5]) : NULL;
    size_t H = 0, W = 0, i = 0, y = 0, scratch_bytes = 0;
    uint8_t *band = NULL, *used = NULL, *scratch = NULL, *tile = NULL;
    char **blocks = NULL;
    ComposeBlock *cb = NULL;
    TIFF *out = NULL;
    int n = 0, k = 0, rc = 1, from_list = 0;
    if (argc < 6 || (list == NULL && (argc < 7 || (argc - 5) % 2 != 0))) {
        fprintf(stderr, "usage: sheet_layers --sheet-compose <out.tif> <H> <W> <col0> <block.tif> "
                        "[<col0> <block.tif> ...]\n"
                        "       sheet_layers --sheet-compose <out.tif> <H> <W> @<blocks.txt>   (lines: <col0> <block.tif>)\n");
        return 1;
    }
    H = (size_t)strtoull(argv[3], NULL, 10);
    W = (size_t)strtoull(argv[4], NULL, 10);
    if (list != NULL) {
        if (BlockList_read(list, &n, &blocks) != 0) return 1;
        from_list = 1;
    } else {
        n = (argc - 5) / 2;
        blocks = argv + 5;
    }
    if (H == 0 || W == 0 || W > 0xffffffffu || H > 0xffffffffu) { fprintf(stderr, "ERROR: bad sheet size %zu x %zu\n", W, H); goto done; }
    band = (uint8_t *)calloc(W * (size_t)T, 1);
    used = (uint8_t *)calloc(W, 1);
    cb = (ComposeBlock *)calloc((size_t)n, sizeof *cb);
    tile = (uint8_t *)malloc((size_t)T * T);
    if (band == NULL || used == NULL || cb == NULL || tile == NULL) { fprintf(stderr, "ERROR: out of memory for a %zu-column band\n", W); goto done; }
    for (k = 0; k < n; k++) {
        size_t sz = 0;
        if (compose_open_block(blocks[(size_t)k * 2 + 1], &cb[k]) != 0) goto done;
        cb[k].c0 = (size_t)strtoull(blocks[(size_t)k * 2], NULL, 10);   /* after the open, which clears the struct */
        if (cb[k].h > H || cb[k].c0 > W || cb[k].w > W - cb[k].c0) {
            fprintf(stderr, "ERROR: block %s (%zu x %zu at column %zu) does not fit %zu x %zu\n", blocks[(size_t)k * 2 + 1],
                    cb[k].w, cb[k].h, cb[k].c0, W, H);
            goto done;
        }
        for (i = 0; i < cb[k].w; i++)
            if (used[cb[k].c0 + i]) {
                fprintf(stderr, "ERROR: %s overlaps another block at column %zu\n", blocks[(size_t)k * 2 + 1], cb[k].c0 + i);
                goto done;
            }
        memset(used + cb[k].c0, 1, cb[k].w);
        sz = cb[k].tiled ? (size_t)TIFFTileSize(cb[k].tif) : (size_t)TIFFScanlineSize(cb[k].tif);
        if (sz > scratch_bytes) scratch_bytes = sz;
    }
    scratch = (uint8_t *)malloc(scratch_bytes ? scratch_bytes : 1);
    if (scratch == NULL) { fprintf(stderr, "ERROR: out of memory\n"); goto done; }
    if (ves_ensure_parent_dir(argv[2]) != 0) goto done;
    out = TIFFOpen(argv[2], W * H > ((size_t)1 << 31) ? "w8" : "w");
    if (out == NULL) { fprintf(stderr, "ERROR: cannot write %s\n", argv[2]); goto done; }
    TIFFSetField(out, TIFFTAG_IMAGEWIDTH, (uint32_t)W);
    TIFFSetField(out, TIFFTAG_IMAGELENGTH, (uint32_t)H);
    TIFFSetField(out, TIFFTAG_SAMPLESPERPIXEL, 1);
    TIFFSetField(out, TIFFTAG_BITSPERSAMPLE, 8);
    TIFFSetField(out, TIFFTAG_SAMPLEFORMAT, SAMPLEFORMAT_UINT);
    TIFFSetField(out, TIFFTAG_ORIENTATION, ORIENTATION_TOPLEFT);
    TIFFSetField(out, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
    TIFFSetField(out, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK);
    TIFFSetField(out, TIFFTAG_TILEWIDTH, T);
    TIFFSetField(out, TIFFTAG_TILELENGTH, T);
    TIFFSetField(out, TIFFTAG_COMPRESSION, COMPRESSION_ADOBE_DEFLATE);
    for (y = 0; y < H; y += T) {
        const size_t rows = H - y < T ? H - y : T;
        size_t x = 0;
        memset(band, 0, W * (size_t)T);
        for (k = 0; k < n; k++)
            if (compose_block_rows(&cb[k], y, rows, band, W, scratch) != 0) {
                fprintf(stderr, "ERROR: cannot read rows %zu.. of %s\n", y, blocks[(size_t)k * 2 + 1]);
                goto done;
            }
        for (x = 0; x < W; x += T) {
            const size_t cw = W - x < T ? W - x : T;
            size_t r = 0;
            memset(tile, 0, (size_t)T * T);
            for (r = 0; r < rows; r++) memcpy(tile + r * T, band + r * W + x, cw);
            if (TIFFWriteTile(out, tile, (uint32_t)x, (uint32_t)y, 0, 0) < 0) { fprintf(stderr, "ERROR: cannot write %s\n", argv[2]); goto done; }
        }
    }
    TIFFClose(out); out = NULL;
    fprintf(stderr, "[sheet_layers] composed %d blocks into %zu x %zu (%u-row bands): %s\n", n, W, H, (unsigned)T, argv[2]);
    rc = 0;
done:
    if (out != NULL) TIFFClose(out);
    for (k = 0; k < n && cb != NULL; k++) if (cb[k].tif != NULL) TIFFClose(cb[k].tif);
    free(cb); free(band); free(used); free(scratch); free(tile);
    if (from_list) free(blocks);
    return rc;
}

/* The band compose against the raster compose: three blocks (two tiled deflate, one stripped uncompressed) of a 300 x
 * 400 sheet named in a list file, any order -> the page read back equals RawtexTifxyz_compose of the same blocks and
 * its bytes equal RawtexTifxyz_save_gray's; an overlapping block and a block of another height are refused. 0 = pass. */
static int sheet_compose_selftest(void)
{
    const size_t W = 400, H = 300;
    const size_t c0s[3] = { 0, 230, 391 }, ws[3] = { 200, 150, 9 };
    int fails = 0, k = 0;
    char dir[1024], list[1200], out[1200], ref[1200], paths[3][1200];
    char hs[32], wsz[32], at[1300], *argv_c[6];
    uint8_t *want = (uint8_t *)calloc(W * H, 1), *got = NULL;
    size_t gw = 0, gh = 0;
    FILE *f = NULL;
    if (want == NULL) return 1;
    if (ves_selftest_dir(dir, sizeof dir, "sheet_layers_compose") != 0) { free(want); fprintf(stderr, "[selftest] sheet compose: no scratch dir\n"); return 1; }
    snprintf(list, sizeof list, "%s/blocks.txt", dir);
    snprintf(out, sizeof out, "%s/sheet dir/page.tif", dir);
    snprintf(ref, sizeof ref, "%s/ref.tif", dir);
    for (k = 0; k < 3; k++) {
        uint8_t *blk = (uint8_t *)malloc(ws[k] * H);
        size_t x = 0, y = 0;
        snprintf(paths[k], sizeof paths[k], "%s/block %d.tif", dir, k);
        if (blk == NULL) { fails++; break; }
        for (y = 0; y < H; y++)
            for (x = 0; x < ws[k]; x++)
                blk[y * ws[k] + x] = (uint8_t)((x * 7 + y * 3 + (size_t)k * 50) % 251);
        if (k == 2 ? TiffIO_save(paths[k], blk, 1, (int)H, (int)ws[k]) != 0 : RawtexTifxyz_save_gray(paths[k], blk, ws[k], H) != 0) fails++;
        if (RawtexTifxyz_compose(want, W, H, blk, ws[k], H, c0s[k]) != 0) fails++;
        free(blk);
    }
    f = fopen(list, "wb");
    if (f == NULL || fprintf(f, "# blocks\n%zu %s\n\n%zu %s\n%zu %s\n", c0s[1], paths[1], c0s[2], paths[2], c0s[0], paths[0]) < 0 || fclose(f) != 0) fails++;
    snprintf(hs, sizeof hs, "%zu", H); snprintf(wsz, sizeof wsz, "%zu", W); snprintf(at, sizeof at, "@%s", list);
    argv_c[0] = "sheet_layers"; argv_c[1] = "--sheet-compose"; argv_c[2] = out; argv_c[3] = hs; argv_c[4] = wsz; argv_c[5] = at;
    if (!fails && sheet_compose_main(6, argv_c) != 0) { fprintf(stderr, "  FAIL: --sheet-compose through the list\n"); fails++; }
    else if (!fails) {
        if (RawtexTifxyz_load_gray(out, &got, &gw, &gh) != 0 || gw != W || gh != H || memcmp(got, want, W * H) != 0) {
            fprintf(stderr, "  FAIL: the composed page differs from the raster compose\n"); fails++;
        }
        free(got); got = NULL;
        if (RawtexTifxyz_save_gray(ref, want, W, H) != 0) fails++;
        else {                                             /* the same bytes as the raster writer */
            FILE *a = fopen(out, "rb"), *b = fopen(ref, "rb");
            int same = a != NULL && b != NULL;
            while (same) {
                int ca = fgetc(a), cb = fgetc(b);
                if (ca != cb) same = 0;
                if (ca == EOF || cb == EOF) break;
            }
            if (a) fclose(a);
            if (b) fclose(b);
            if (!same) { fprintf(stderr, "  FAIL: the composed page's bytes differ from RawtexTifxyz_save_gray's\n"); fails++; }
        }
    }
    if (!fails) {                                          /* refused: an overlap; a block of another height */
        char hs2[32];
        f = fopen(list, "wb");
        if (f == NULL || fprintf(f, "%zu %s\n%zu %s\n", c0s[0], paths[0], c0s[0] + 100, paths[1]) < 0 || fclose(f) != 0) fails++;
        else if (sheet_compose_main(6, argv_c) == 0) { fprintf(stderr, "  FAIL: an overlap composed\n"); fails++; }
        snprintf(hs2, sizeof hs2, "%zu", H - 1);
        argv_c[3] = hs2;
        f = fopen(list, "wb");
        if (f == NULL || fprintf(f, "%zu %s\n", c0s[0], paths[0]) < 0 || fclose(f) != 0) fails++;
        else if (sheet_compose_main(6, argv_c) == 0) { fprintf(stderr, "  FAIL: a block of another height composed\n"); fails++; }
    }
    free(want);
    if (fails == 0) {                                      /* a failure keeps its scratch for inspection */
        remove(out); remove(ref); remove(list);
        for (k = 0; k < 3; k++) remove(paths[k]);
        ves_selftest_clean(dir);
    } else fprintf(stderr, "  scratch kept: %s\n", dir);
    fprintf(stderr, "[selftest] sheet compose (bands, block list) %s (%d failures)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}

/* sheet_layers --sheet-paste <out.tif> <H> <W> <list.tsv>: an H x W sheet-grid raster from rectangles of gray
 * rasters, zero elsewhere.  Each list line "<tile.tif> TAB sx TAB sy TAB w TAB h TAB dx TAB dy" copies
 * tile[sy..sy+h, sx..sx+w] to out[dy..dy+h, dx..dx+w]; a rectangle may not overhang its tile or the sheet, and no
 * two may overlap on the sheet.  Consecutive lines naming the same tile load it once.  2026-10-07: the big TIFF
 * assembled from the annotator's inked rows, every strip-page fragment of a row map put back at its sheet position
 * (user: "there's no reason to try to ink the entire big TIFF at once when we can just copy"). */
typedef struct SlRect { size_t sx, sy, w, h, dx, dy; } SlRect;

static int sl_rect_overlap(const SlRect *a, const SlRect *b)
{
    return a->dx < b->dx + b->w && b->dx < a->dx + a->w && a->dy < b->dy + b->h && b->dy < a->dy + a->h;
}

/* One rectangle; -1 when it overhangs the tile or the sheet. */
static int sl_paste_rect(uint8_t *sheet, size_t W, size_t H, const uint8_t *tile, size_t tw, size_t th,
                         const SlRect *r)
{
    size_t y = 0;
    if (r->w == 0 || r->h == 0) return 0;
    if (r->sx > tw || r->w > tw - r->sx || r->sy > th || r->h > th - r->sy || r->dx > W || r->w > W - r->dx ||
        r->dy > H || r->h > H - r->dy)
        return -1;
    for (y = 0; y < r->h; y++) memcpy(sheet + (r->dy + y) * W + r->dx, tile + (r->sy + y) * tw + r->sx, r->w);
    return 0;
}

/* One list line into path (< cap) and *r: 0, or -1 when malformed. */
static int sl_parse_paste_line(const char *line, char *path, size_t cap, SlRect *r)
{
    const char *tab = strchr(line, '\t'), *p = NULL;
    size_t v[6] = { 0, 0, 0, 0, 0, 0 };
    int k = 0;
    if (tab == NULL || tab == line || (size_t)(tab - line) >= cap) return -1;
    memcpy(path, line, (size_t)(tab - line));
    path[tab - line] = '\0';
    p = tab;
    for (k = 0; k < 6; k++) {
        char *end = NULL;
        unsigned long long x = 0;
        if (*p != '\t') return -1;
        p++;
        if (*p < '0' || *p > '9') return -1;
        x = strtoull(p, &end, 10);
        v[k] = (size_t)x;
        p = end;
    }
    while (*p == '\r' || *p == '\n') p++;
    if (*p != '\0') return -1;
    r->sx = v[0]; r->sy = v[1]; r->w = v[2]; r->h = v[3]; r->dx = v[4]; r->dy = v[5];
    return 0;
}

static int sheet_paste_main(int argc, char **argv)
{
    size_t H = 0, W = 0, n = 0, cap = 0, k = 0, tw = 0, th = 0, px = 0, lineno = 0;
    uint8_t *sheet = NULL, *tile = NULL;
    SlRect *rects = NULL;
    char line[4096], path[2048], cur[2048];
    FILE *fp = NULL;
    int rc = 1;
    if (argc != 6) {
        fprintf(stderr, "usage: sheet_layers --sheet-paste <out.tif> <H> <W> <list.tsv>  (list lines: "
                        "<tile.tif> TAB sx TAB sy TAB w TAB h TAB dx TAB dy)\n");
        return 1;
    }
    H = (size_t)strtoull(argv[3], NULL, 10);
    W = (size_t)strtoull(argv[4], NULL, 10);
    cur[0] = '\0';
    sheet = H && W && H <= SIZE_MAX / W ? (uint8_t *)calloc(H * W, 1) : NULL;
    if (sheet == NULL) { fprintf(stderr, "ERROR: out of memory for %zu x %zu\n", W, H); goto done; }
    fp = fopen(argv[5], "r");
    if (fp == NULL) { fprintf(stderr, "ERROR: cannot read %s\n", argv[5]); goto done; }
    while (fgets(line, (int)sizeof line, fp) != NULL) {
        SlRect r;
        lineno++;
        if (strchr(line, '\n') == NULL && !feof(fp)) {
            fprintf(stderr, "ERROR: %s line %zu is longer than %zu bytes\n", argv[5], lineno, sizeof line - 1);
            goto done;
        }
        if (line[0] == '\n' || line[0] == '\r' || line[0] == '#') continue;
        if (sl_parse_paste_line(line, path, sizeof path, &r) != 0) {
            fprintf(stderr, "ERROR: %s line %zu is not <tile> TAB sx TAB sy TAB w TAB h TAB dx TAB dy\n", argv[5], lineno);
            goto done;
        }
        for (k = 0; k < n; k++)
            if (sl_rect_overlap(&rects[k], &r)) {
                fprintf(stderr, "ERROR: %s line %zu overlaps an earlier rectangle on the sheet\n", argv[5], lineno);
                goto done;
            }
        if (n == cap) {
            size_t nc = cap ? 2 * cap : 256;
            SlRect *g = (SlRect *)realloc(rects, nc * sizeof *rects);
            if (g == NULL) { fprintf(stderr, "ERROR: out of memory\n"); goto done; }
            rects = g;
            cap = nc;
        }
        rects[n++] = r;
        if (strcmp(path, cur) != 0) {
            free(tile);
            tile = NULL;
            if (RawtexTifxyz_load_gray(path, &tile, &tw, &th) != 0) goto done;
            memcpy(cur, path, strlen(path) + 1);
        }
        if (sl_paste_rect(sheet, W, H, tile, tw, th, &r) != 0) {
            fprintf(stderr, "ERROR: %s line %zu: %zu x %zu from (%zu, %zu) of %s (%zu x %zu) to (%zu, %zu) overhangs "
                            "the tile or the %zu x %zu sheet\n", argv[5], lineno, r.w, r.h, r.sx, r.sy, path, tw, th,
                    r.dx, r.dy, W, H);
            goto done;
        }
        px += r.w * r.h;
    }
    if (n == 0) { fprintf(stderr, "ERROR: %s lists no rectangles\n", argv[5]); goto done; }
    if (RawtexTifxyz_save_gray(argv[2], sheet, W, H) != 0) goto done;
    fprintf(stderr, "[sheet_layers] pasted %zu rectangles (%zu px) into %zu x %zu: %s\n", n, px, W, H, argv[2]);
    rc = 0;
done:
    if (fp != NULL) fclose(fp);
    free(sheet); free(tile); free(rects);
    return rc;
}

/* Keep every clean, RAW-supported cell. A minority normal does not decide whether
 * that cell exists. Map both masks through the piece reflection; *reverse marks
 * the clean cells outside the inward mask (restored_px). 2026-11-04: they keep
 * their render order -- the depth reversal 10-19..11-04 mirrored turned-over
 * papyrus (output/closeup_depth_scale_20261104/README.md). */
static int canvas_sheet_depth_masks(Arena_T arena, const JsonValue *ledger,
                                    const RawtexTifxyzPiece *pieces, size_t npieces,
                                    uint8_t *sheet, size_t sW, size_t sH,
                                    uint8_t **reverse, size_t *restored)
{
    const char *support_path = Json_as_string(Json_object_get(ledger,"canvas_ct_mask"));
    const char *inward_path = Json_as_string(Json_object_get(ledger,"canvas_mask"));
    const JsonValue *shape = Json_object_get(Json_object_get(ledger,"node_grid"),"shape_hw");
    uint8_t *support = NULL, *inward = NULL;
    size_t W = 0, H = 0, iW = 0, iH = 0, i = 0;
    int rc = -1;
    *reverse = NULL; *restored = 0;
    if (Json_object_get(ledger,"canvas_ct_mask") == NULL) return 0; /* pre-CT-mask ledger */
    if (!support_path || !inward_path || Json_array_len(shape) != 2 ||
        !Json_as_bool(Json_object_get(Json_object_get(ledger,"render"),"flip_normals"),0) ||
        RawtexTifxyz_load_gray(support_path, &support, &W, &H) ||
        RawtexTifxyz_load_gray(inward_path, &inward, &iW, &iH) || iW != W || iH != H ||
        (size_t)Json_as_long(Json_array_get(shape,0),0) != H ||
        (size_t)Json_as_long(Json_array_get(shape,1),0) != W || sW > W || sH > H) goto done;
    for (i = 0; i < W*H; i++) if (inward[i] && !support[i]) goto done;
    *reverse = ARENA_CALLOC(arena,sW*sH,1);
    if (RawtexTifxyz_canvas_to_sheet(inward,W,H,pieces,npieces,*reverse,sW,sH) ||
        RawtexTifxyz_canvas_to_sheet(support,W,H,pieces,npieces,sheet,sW,sH)) goto done;
    for (i = 0; i < sW*sH; i++) {
        (*reverse)[i] = sheet[i] && !(*reverse)[i] ? 255 : 0;
        *restored += (*reverse)[i] != 0;
    }
    rc = 0;
done:
    free(support);
    free(inward);
    return rc;
}

/* sheet_layers --canvas-to-sheet-zarr <ledger.json> <canvas_array_dir> <out_dir> --id NAME: a vc_render_tifxyz
 * layer volume of a --tifxyz export (rendered with --zarr-compressor none; <canvas_array_dir> is its array '0')
 * onto the bake grid in this tool's own format, as the ink tools read it: <out_dir>/<id>_layers.zarr (reflected
 * pieces un-reflected, clean supported minority cells in their render order), <id>_layers_mask.tif (all support) and
 * <id>_layers_report.json (grid, depth, step 1 vox, offset 0). */
static int canvas_to_sheet_zarr_main(int argc, char **argv)
{
    Arena_T a = NULL;
    const JsonValue *j = NULL, *sg = NULL, *org = NULL, *pcs = NULL, *rnd = NULL;
    const char *err = NULL, *mpath = NULL, *id = NULL;
    RawtexTifxyzPiece *pc = NULL;
    uint8_t *mask = NULL, *reverse = NULL;
    size_t sW = 0, sH = 0, n = 0, i = 0, written = 0, absent = 0, mpx = 0, restored = 0, Hm = 0, Wm = 0;
    int depth = 0, rc = 1, k = 0;
    size_t shard_rows = 0;
    double u0 = 0.0, v0 = 0.0, step = 0.0, t0 = ves_clock_sec();
    char zpath[2400], mout[2400], rpath[2400], attrs[4096], js_l[4800], js_c[4800], js_z[4800];
    FILE *fp = NULL;
    if ((argc != 7 && argc != 9) || strcmp(argv[5], "--id") != 0) {
        fprintf(stderr, "usage: sheet_layers --canvas-to-sheet-zarr <ledger.json> <canvas_array_dir> <out_dir> --id NAME [--zarr-shard-rows 1..64]\n");
        return 1;
    }
    if (argc == 9) {
        char *end = NULL;
        long count = strtol(argv[8], &end, 10);
        if (strcmp(argv[7], "--zarr-shard-rows") || !end || *end || count < 1 || count > ZARR_SHARD_MAX_CHUNKS) {
            fprintf(stderr, "ERROR: --zarr-shard-rows needs an integer from 1 to 64\n");
            return 1;
        }
        shard_rows = (size_t)count;
    }
    id = argv[6];
    a = Arena_new();
    j = Json_parse_file(a, argv[2], &err);
    sg = Json_object_get(j, "sheet_grid");
    org = Json_object_get(sg, "origin_uv");
    pcs = Json_object_get(j, "pieces");
    rnd = Json_object_get(j, "render");
    mpath = Json_as_string(Json_object_get(j, "sheet_mask"));
    if (j == NULL || Json_array_len(Json_object_get(sg, "shape_hw")) != 2 || Json_array_len(org) != 2 ||
        Json_type(pcs) != JSON_ARRAY || mpath == NULL || rnd == NULL) {
        fprintf(stderr, "ERROR: %s is not a sheet-tifxyz ledger (%s)\n", argv[2], err ? err : "missing members");
        goto done;
    }
    sH = (size_t)Json_as_long(Json_array_get(Json_object_get(sg, "shape_hw"), 0), 0);
    sW = (size_t)Json_as_long(Json_array_get(Json_object_get(sg, "shape_hw"), 1), 0);
    u0 = Json_as_double(Json_array_get(org, 0), 0.0);
    v0 = Json_as_double(Json_array_get(org, 1), 0.0);
    depth = (int)Json_member_long(rnd, "num_slices", 0);
    step = Json_member_double(rnd, "slice_step", 0.0);
    n = Json_array_len(pcs);
    pc = (RawtexTifxyzPiece *)calloc(n ? n : 1, sizeof *pc);
    if (pc == NULL || depth < 1 || !(step > 0.0)) goto done;
    for (i = 0; i < n; i++) {
        const JsonValue *p = Json_array_get(pcs, i);
        pc[i].col0 = (size_t)Json_as_long(Json_array_get(p, 0), 0);
        pc[i].col1 = (size_t)Json_as_long(Json_array_get(p, 1), 0);
        pc[i].reflected = (int)Json_as_long(Json_array_get(p, 6), 0);
    }
    if (RawtexTifxyz_load_gray(mpath, &mask, &Wm, &Hm) != 0 || Hm != sH || Wm != sW) {
        fprintf(stderr, "ERROR: the ledger's sheet mask %s is not %zu x %zu\n", mpath, sW, sH);
        goto done;
    }
    {
        char metadata[2400];
        snprintf(metadata,sizeof metadata,"%s/.zarray",argv[3]);
        const JsonValue *volume = Json_parse_file(a,metadata,NULL);
        size_t actual_depth = (size_t)Json_as_long(Json_array_get(Json_object_get(volume,"shape"),0),0);
        if (volume == NULL) {
            ZarrShardArray array;
            if (ZarrShard_array_open(a, argv[3], &array) == 0) actual_depth = array.depth;
        }
        if (actual_depth != (size_t)depth ||
            canvas_sheet_depth_masks(a,j,pc,n,mask,sW,sH,&reverse,&restored)) {
            fprintf(stderr,"ERROR: inconsistent render depth or clean/inward canvas masks\n");
            goto done;
        }
    }
    for (i = 0; i < sW * sH; i++) mpx += mask[i] != 0;
    snprintf(zpath, sizeof zpath, "%s/%s_layers.zarr", argv[4], id);
    snprintf(mout, sizeof mout, "%s/%s_layers_mask.tif", argv[4], id);
    snprintf(rpath, sizeof rpath, "%s/%s_layers_report.json", argv[4], id);
    json_str(js_l, sizeof js_l, argv[2]);
    json_str(js_c, sizeof js_c, argv[3]);
    {
        size_t o = 0;
        o += (size_t)snprintf(attrs + o, sizeof attrs - o,
            "{\n  \"format\": \"scrollfiesta-sheet-layers-v1\",\n  \"renderer\": \"villa vc_render_tifxyz (canvas of a "
            "sheet_layers --tifxyz export), moved onto the bake grid by sheet_layers --canvas-to-sheet-zarr\",\n"
            "  \"ledger\": %s,\n  \"canvas\": %s,\n  \"axis_order\": \"depth,y,x\",\n"
            "  \"layer_direction\": \"index increases inward, toward the scroll axis (recto side)\",\n"
            "  \"depth_zero\": \"the mesh surface (F0 recto-surface midline)\",\n"
            "  \"pixel_grid\": \"obj_bake_raw sheet_rawtex grid, 1 px per UV unit, centre = origin + index + 0.5\",\n"
            "  \"outside_mask\": \"zero: clean cells with present RAW; minority normals keep their render order\",\n"
            "  \"layer_offsets_voxels\": [", js_l, js_c);
        for (k = 0; k < depth; k++)
            o += (size_t)snprintf(attrs + o, sizeof attrs - o, "%s%.3f", k ? ", " : "",
                                  ((double)k - 0.5 * (double)(depth - 1)) * step);
        snprintf(attrs + o, sizeof attrs - o, "]\n}\n");
    }
    /* restored cells in their render order: no depth permutation (the reverse mask only counts them) */
    if (RawtexTifxyz_canvas_to_sheet_zarr_storage(argv[3], pc, n, mask, NULL, sW, sH, zpath, attrs, shard_rows,
                                                 &written, &absent) != 0)
        goto done;
    if (TiffIO_save_deflate(mout, mask, 1, (int)sH, (int)sW) != 0) {
        fprintf(stderr, "ERROR: cannot write %s\n", mout); goto done;
    }
    json_str(js_z, sizeof js_z, zpath);
    if ((fp = fopen(rpath, "wb")) == NULL) { fprintf(stderr, "ERROR: cannot write %s\n", rpath); goto done; }
    fprintf(fp,
        "{\n  \"schema\": \"sheet-layers-report-v1\",\n  \"renderer\": \"vc_render_tifxyz\",\n  \"ledger\": %s,\n"
        "  \"canvas\": %s,\n"
        "  \"grid\": {\"schema\": \"vesuvius-rawtex-grid-v1\", \"coordinate_frame\": \"absolute_uv\", "
        "\"origin_uv\": [%.17g, %.17g], \"step_uv\": [1, 1], \"shape_hw\": [%zu, %zu], "
        "\"pixel_center_rule\": \"origin + (index + 0.5) * step\"},\n"
        "  \"depth\": %d,\n  \"step_vox\": %.3f,\n  \"offset_vox\": 0.000,\n"
        "  \"complete_px\": %zu,\n  \"chunks_written\": %zu,\n  \"canvas_chunks_absent\": %zu,\n"
        "  \"depth_normalization\": false,\n  \"restored_order\": \"%s\",\n  \"restored_px\": %zu,\n"
        "  \"zarr\": %s,\n  \"seconds\": %.2f\n}\n",
        js_l, js_c, u0, v0, sH, sW, depth, step, mpx, written, absent, reverse ? "render" : "inward_only", restored,
        js_z, ves_clock_sec() - t0);
    if (fclose(fp) != 0) { fprintf(stderr, "ERROR: cannot write %s\n", rpath); goto done; }
    fprintf(stderr, "[sheet_layers] canvas volume -> %s: %d x %zu x %zu, %zu chunks, %zu mask px, %zu canvas chunks "
            "absent (%.1fs)\n", zpath, depth, sH, sW, written, mpx, absent, ves_clock_sec() - t0);
    rc = 0;
done:
    free(pc);
    free(mask);
    Arena_dispose(&a);
    return rc;
}

/* --coverage-columns <in.vmesh> <out_dir> (2026-10-25, the user, after the PHerc0358 32^3's 3,557,209 x 42,030 px ribbon
 * refused the review bake at every raster step: "get rid of the bake step for ribbon overview textures ... do
 * everything, on charts and then lines, in the annotator"): the ribbon's covered COLUMNS straight from the mesh,
 * for the block planner that used to read the bake's coverage. Triangle interiors, not just their vertices, occupy
 * columns: a coarsened triangle must not create an empty cutting band. Stream vertices and faces with a bounded UV
 * cache (the 32^3 filled mesh is 907 M vertices, 40 GB), and union their horizontal intervals in O(nv + nf + W) work
 * and O(W) scratch plus fixed buffers. No two-dimensional raster or whole-mesh allocation is needed.
 * Writes <out_dir>/coverage_columns.u8, with the existing floor-to-pixel rule and SHEET_COVERAGE_COLUMN_DILATE padding,
 * and coverage_columns.json (W = floor(max u) + 1, H = floor(max v) + 1). Orphan vertex coverage is retained. 0 = ok. */
static int coverage_seek(FILE *f, uint64_t off)
{
#if defined(_MSC_VER)
    return _fseeki64(f, (long long)off, SEEK_SET);
#else
    return fseeko(f, (off_t)off, SEEK_SET);
#endif
}

/* Store the farthest exclusive interval end at each start. A prefix maximum
 * then emits the union without visiting every column of every long triangle,
 * or overflowing a difference counter when many faces cover the same column. */
static int coverage_interval(uint32_t **reach, size_t *cap, uint32_t lo, uint32_t hi)
{
    const uint64_t d = SHEET_COVERAGE_COLUMN_DILATE;
    uint64_t end = (uint64_t)hi + d + 1;
    size_t start = lo > d ? (size_t)((uint64_t)lo - d) : 0;
    if (lo > hi || end > UINT32_MAX) return -1;
    if (end > *cap) {
        size_t ncap = *cap ? *cap : 1024;
        while (end > ncap) {
            if (ncap > SIZE_MAX / 2) return -1;
            ncap *= 2;
        }
        if (ncap > SIZE_MAX / sizeof **reach) return -1;
        uint32_t *grown = realloc(*reach, ncap * sizeof *grown);
        if (!grown) return -1;
        memset(grown + *cap, 0, (ncap - *cap) * sizeof *grown);
        *reach = grown;
        *cap = ncap;
    }
    if ((*reach)[start] < end) (*reach)[start] = (uint32_t)end;
    return 0;
}

static int coverage_uv_valid(double u, double v)
{
    return u >= 0.0 && v >= 0.0 && u < 4.0e9 && v < 4.0e9;
}

/* At most 16 MiB for UV64, 8 MiB for UV32. Source-order faces normally reuse
 * nearby vertices, but arbitrary index order is supported without retaining
 * the complete UV block or depending on its operating-system mapping size. */
enum { COVERAGE_UV_BLOCK_VERTS = 4096, COVERAGE_UV_CACHE_SLOTS = 256 };
typedef struct CoverageUvCache {
    FILE *file;
    const MeshBinHeader *header;
    unsigned char *data;
    size_t stride, slots;
    uint64_t tags[COVERAGE_UV_CACHE_SLOTS];
} CoverageUvCache;

static int coverage_vertex_column(CoverageUvCache *cache, int64_t vertex, uint32_t *column)
{
    if (vertex < 0 || (uint64_t)vertex >= cache->header->nv) return -1;
    uint64_t block = (uint64_t)vertex / COVERAGE_UV_BLOCK_VERTS;
    size_t slot = (size_t)(block % cache->slots);
    unsigned char *data = cache->data + slot * COVERAGE_UV_BLOCK_VERTS * cache->stride;
    if (cache->tags[slot] != block) {
        uint64_t first = block * COVERAGE_UV_BLOCK_VERTS, n = cache->header->nv - first;
        if (n > COVERAGE_UV_BLOCK_VERTS) n = COVERAGE_UV_BLOCK_VERTS;
        if (coverage_seek(cache->file, cache->header->uv_offset + first * cache->stride) != 0 ||
            fread(data, cache->stride, (size_t)n, cache->file) != n) return -1;
        cache->tags[slot] = block;
    }
    size_t local = (size_t)vertex % COVERAGE_UV_BLOCK_VERTS;
    double u, v;
    if (cache->header->flags & MESH_BIN_UV_F64) {
        u = ((const double *)data)[2 * local]; v = ((const double *)data)[2 * local + 1];
    } else {
        u = ((const float *)data)[2 * local]; v = ((const float *)data)[2 * local + 1];
    }
    if (!coverage_uv_valid(u, v)) return -1;
    *column = (uint32_t)floor(u);
    return 0;
}

static int coverage_columns_run(const char *in_path, const char *out_dir)
{
    double t0 = ves_clock_sec();
    MeshBinHeader h;
    if (MeshBin_header(in_path, &h) != 0 || !(h.flags & MESH_BIN_HAS_UV) || h.nv == 0) {
        fprintf(stderr, "[coverage-columns] %s: not a complete VESMESH1/VESMESH2 file with UVs\n", in_path);
        return 1;
    }
    /* (2026-11-28, an entire scroll) a VESMESH2 render (past 2^31 vertices) stores 64-bit faces: read at their width */
    const size_t index_bytes = (size_t)MeshBin_index_bytes(&h);
    FILE *f = fopen(in_path, "rb");
    if (f == NULL || coverage_seek(f, h.uv_offset) != 0) {
        fprintf(stderr, "[coverage-columns] cannot read %s\n", in_path);
        if (f != NULL) fclose(f);
        return 1;
    }
    const int f64 = (h.flags & MESH_BIN_UV_F64) != 0;
    const size_t per = 1u << 20;                           /* vertices per read */
    void *buf = malloc(per * 2 * (f64 ? sizeof(double) : sizeof(float)));
    size_t cap = 0;                                        /* interval starts; grown as the ribbon turns out wider */
    uint32_t *reach = NULL;
    CoverageUvCache cache = {0};
    uint64_t left = h.nv, bad = 0;
    int64_t maxc = -1, maxr = -1;
    double bounds[4] = {0};                               /* min u/v, max u/v: the exact Rawtex frame */
    int rc = 1;
    if (buf == NULL) { fprintf(stderr, "[coverage-columns] out of memory\n"); goto done; }
    while (left > 0) {
        size_t n = left < per ? (size_t)left : per, k = 0;
        if (fread(buf, f64 ? sizeof(double) : sizeof(float), n * 2, f) != n * 2) {
            fprintf(stderr, "[coverage-columns] short read in the UV block of %s\n", in_path);
            goto done;
        }
        for (k = 0; k < n; k++) {
            double u = f64 ? ((const double *)buf)[2 * k] : (double)((const float *)buf)[2 * k];
            double v = f64 ? ((const double *)buf)[2 * k + 1] : (double)((const float *)buf)[2 * k + 1];
            if (!coverage_uv_valid(u, v)) { bad++; continue; }  /* invalid orphan: retain the existing skipped count */
            if (maxc < 0) { bounds[0] = bounds[2] = u; bounds[1] = bounds[3] = v; }
            if (u < bounds[0]) bounds[0] = u;
            if (v < bounds[1]) bounds[1] = v;
            if (u > bounds[2]) bounds[2] = u;
            if (v > bounds[3]) bounds[3] = v;
            int64_t c = (int64_t)floor(u), r = (int64_t)floor(v);
            if (coverage_interval(&reach, &cap, (uint32_t)c, (uint32_t)c) != 0) {
                fprintf(stderr, "[coverage-columns] cannot allocate interval columns\n"); goto done;
            }
            if (c > maxc) maxc = c;
            if (r > maxr) maxr = r;
        }
        left -= n;
    }
    if (maxc < 0) { fprintf(stderr, "[coverage-columns] no finite UV in %s\n", in_path); goto done; }
    if (h.nf) {
        cache.header = &h;
        cache.stride = 2 * (f64 ? sizeof(double) : sizeof(float));
        uint64_t blocks = (h.nv + COVERAGE_UV_BLOCK_VERTS - 1) / COVERAGE_UV_BLOCK_VERTS;
        cache.slots = blocks < COVERAGE_UV_CACHE_SLOTS ? (size_t)blocks : COVERAGE_UV_CACHE_SLOTS;
        cache.file = fopen(in_path, "rb");
        cache.data = malloc(cache.slots * COVERAGE_UV_BLOCK_VERTS * cache.stride);
        for (size_t slot = 0; slot < cache.slots; slot++) cache.tags[slot] = UINT64_MAX;
        if (!cache.file || !cache.data || coverage_seek(f, h.faces_offset) != 0) {
            fprintf(stderr, "[coverage-columns] cannot prepare bounded face/UV reads\n"); goto done;
        }
        const size_t per_face = per * cache.stride / (3 * index_bytes); /* reuse the sequential buffer */
        for (uint64_t at = 0; at < h.nf; ) {
            size_t n = h.nf - at < per_face ? (size_t)(h.nf - at) : per_face;
            if (fread(buf, index_bytes, 3 * n, f) != 3 * n) {
                fprintf(stderr, "[coverage-columns] short face read in %s\n", in_path); goto done;
            }
            for (size_t k = 0; k < n; k++) {
                uint32_t lo = UINT32_MAX, hi = 0;
                for (size_t j = 0; j < 3; j++) {
                    uint32_t c;
                    const int64_t vertex = index_bytes == 8 ? ((const int64_t *)buf)[3 * k + j] : ((const int32_t *)buf)[3 * k + j];
                    if (coverage_vertex_column(&cache, vertex, &c) != 0) {
                        fprintf(stderr, "[coverage-columns] face %llu: invalid index/UV or unreadable UV block in %s\n",
                                (unsigned long long)(at + k), in_path);
                        goto done;                        /* unknown material must not become an empty band */
                    }
                    if (c < lo) lo = c;
                    if (c > hi) hi = c;
                }
                if (coverage_interval(&reach, &cap, lo, hi) != 0) {
                    fprintf(stderr, "[coverage-columns] cannot allocate triangle interval\n"); goto done;
                }
            }
            at += n;
        }
    }
    {
        const int64_t W = maxc + 1, H = maxr + 1, d = SHEET_COVERAGE_COLUMN_DILATE;
        uint8_t *out = calloc((size_t)W, 1);
        int64_t c = 0, covered = 0, runs = 0, in_gap = 0;
        char path[4096];
        FILE *o = NULL;
        if (out == NULL) { fprintf(stderr, "[coverage-columns] out of memory\n"); goto done; }
        uint32_t end = 0;
        for (c = 0; c < W; c++) {
            if (reach[c] > end) end = reach[c];
            out[c] = (uint64_t)c < end;
            covered += out[c];
            if (!out[c] && !in_gap) runs++;
            in_gap = !out[c];
        }
        snprintf(path, sizeof path, "%s/coverage_columns.u8", out_dir);
        o = fopen(path, "wb");
        int wrote = o != NULL && fwrite(out, 1, (size_t)W, o) == (size_t)W;
        if (o != NULL && fclose(o) != 0) wrote = 0;
        if (!wrote) {
            fprintf(stderr, "[coverage-columns] cannot write %s\n", path);
            free(out);
            goto done;
        }
        snprintf(path, sizeof path, "%s/coverage_columns.json", out_dir);
        o = fopen(path, "wb");
        if (o == NULL) { fprintf(stderr, "[coverage-columns] cannot write %s\n", path); free(out); goto done; }
        fprintf(o, "{\"schema\": \"vesuvius-coverage-columns-v1\", \"W\": %lld, \"H\": %lld, \"du\": 1, \"dilate\": %lld,\n"
                   " \"vertices\": %llu, \"skipped_vertices\": %llu, \"faces\": %llu, \"coverage_method\": \"triangle_intervals\",\n"
                   " \"covered_columns\": %lld, \"empty_runs\": %lld,\n"
                   " \"columns_file\": \"coverage_columns.u8\", \"source\": \"sheet_layers --coverage-columns\", \"seconds\": %.1f",
                (long long)W, (long long)H, (long long)d, (unsigned long long)h.nv, (unsigned long long)bad,
                (unsigned long long)h.nf, (long long)covered,
                (long long)runs, ves_clock_sec() - t0);
        /* Use the exporter's planner itself, on the extrema already read above.
         * Coverage's floor(max)+1 is NOT its ceil(max-min) raster dimension.
         * If a vertex was skipped, we cannot certify the exporter's full frame. */
        RawtexPlan grid;
        if (bad == 0 && Rawtex_plan_field((RawtexUv){NULL, bounds}, 2, 1.0, 1.0,
                                         (size_t)6000000000ULL, NULL, &grid) == 0) {
            fprintf(o, ",\n \"sheet_grid\": {\"schema\": \"rawtex-unit-grid-v1\", \"shape_hw\": [%zu, %zu], "
                       "\"origin_uv\": [%.17g, %.17g], \"step_uv\": [1, 1]}",
                    grid.H, grid.W, grid.umin, grid.vmin);
        }
        fputs("}\n", o);
        rc = fclose(o) == 0 ? 0 : 1;
        fprintf(stderr, "[coverage-columns] %llu vertices, %llu faces: W %lld x H %lld, %lld covered columns (%.1f%%), %lld empty runs; %.1f s\n",
                (unsigned long long)h.nv, (unsigned long long)h.nf, (long long)W, (long long)H, (long long)covered, 100.0 * (double)covered / (double)W,
                (long long)runs, ves_clock_sec() - t0);
        free(out);
    }
done:
    free(buf);
    free(reach);
    free(cache.data);
    if (cache.file) fclose(cache.file);
    fclose(f);
    return rc;
}

static int coverage_grid_selftest(const char *dir, RawtexUv uv, size_t nv)
{
    char path[700];
    snprintf(path, sizeof path, "%s/coverage_columns.json", dir);
    Arena_T arena = Arena_new();
    const JsonValue *j = Json_parse_file(arena, path, NULL);
    const JsonValue *g = Json_object_get(j, "sheet_grid");
    const JsonValue *hw = Json_object_get(g, "shape_hw"), *origin = Json_object_get(g, "origin_uv");
    RawtexPlan p;
    int fail = Rawtex_plan_field(uv, nv, 1, 1, (size_t)6000000000ULL, NULL, &p) != 0;
    if (!fail) fail = Json_as_double(Json_array_get(hw, 0), -1) != (double)p.H ||
                     Json_as_double(Json_array_get(hw, 1), -1) != (double)p.W ||
                     Json_as_double(Json_array_get(origin, 0), -1) != p.umin ||
                     Json_as_double(Json_array_get(origin, 1), -1) != p.vmin;
    if (fail) fprintf(stderr, "  FAIL: coverage grid differs from Rawtex_plan_field\n");
    Arena_dispose(&arena);
    return fail;
}

/* The identical 32-by-8 rectangle with two triangles or 32 triangles must
 * cover every column, in either UV encoding. Vertex-only coverage left an
 * empty 5..27 band in the sparse version but none in the refined version. */
static int coverage_refinement_selftest(const char *dir)
{
    float xyz[34 * 3] = {0}, uv32[34 * 2];
    double uv64[34 * 2];
    int32_t faces[32 * 3];
    char path[700];
    int fails = 0;
    for (int mode = 0; mode < 6; mode++) {                /* (2026-11-28) modes 4, 5: the same, written as VESMESH2 */
        int columns = mode % 2 ? 17 : 2;
        size_t nv = 2 * (size_t)columns, nf = 2 * (size_t)(columns - 1);
        for (int col = 0; col < columns; col++) for (int row = 0; row < 2; row++) {
            int v = 2 * col + row;
            uv64[2 * v] = (double)col * 32.0 / (double)(columns - 1);
            uv64[2 * v + 1] = 8.0 * row;
            uv32[2 * v] = xyz[3 * v] = (float)uv64[2 * v];
            uv32[2 * v + 1] = xyz[3 * v + 1] = (float)uv64[2 * v + 1];
        }
        for (int col = 0; col < columns - 1; col++) {
            int a = 2 * col;
            int32_t pair[6] = {a, a + 2, a + 1, a + 1, a + 2, a + 3};
            memcpy(faces + 6 * col, pair, sizeof pair);
        }
        snprintf(path, sizeof path, "%s/rectangle_%d.vmesh", dir, mode);
        uint64_t threshold = mode >= 4 ? MeshBin_test_wide_threshold(2) : 0;
        int rc = mode < 2 || mode >= 4 ? MeshBin_write_uv64(path, xyz, nv, faces, nf, uv64) :
                                         MeshBin_write(path, xyz, nv, faces, nf, uv32);
        if (mode >= 4) {
            MeshBinHeader wide;
            MeshBin_test_wide_threshold(threshold);
            if (rc || MeshBin_header(path, &wide) || !(wide.flags & MESH_BIN_FACES_I64)) { fails++; continue; }
        }
        if (rc || coverage_columns_run(path, dir)) { fails++; continue; }
        fails += coverage_grid_selftest(dir, (RawtexUv){mode < 2 || mode >= 4 ? NULL : uv32, mode < 2 || mode >= 4 ? uv64 : NULL}, nv);
        uint8_t mask[34];
        snprintf(path, sizeof path, "%s/coverage_columns.u8", dir);
        FILE *f = fopen(path, "rb");
        size_t n = f ? fread(mask, 1, sizeof mask, f) : 0;
        if (f) fclose(f);
        if (n != 33) fails++;
        else for (size_t col = 0; col < n; col++) if (mask[col] != 1) { fails++; break; }
    }
    fprintf(stderr, "  coverage sparse/refined rectangle, UV32/UV64, VESMESH2: %s\n", fails ? "FAIL" : "ok");
    return fails;
}

/* the coverage columns of a two-piece mesh: a strip at u 0..10 and one at u 100..110, dilated 4: 0..14 and 96..114 */
static int coverage_columns_selftest(void)
{
    char dir[512], path[700];
    int fails = 0, k = 0;
    float verts[8 * 3];
    double uv[8 * 2];
    int32_t faces[4 * 3] = {0, 1, 2, 1, 2, 3, 4, 5, 6, 5, 6, 7};
    if (ves_selftest_dir(dir, sizeof dir, "sheet_layers_coverage") != 0) return 1;
    for (k = 0; k < 8; k++) {
        verts[3 * k] = (float)k; verts[3 * k + 1] = 0.0f; verts[3 * k + 2] = 0.0f;
        uv[2 * k] = (k < 4 ? 0.0 : 100.0) + (k % 4 == 1 ? 10.7 : k % 4 == 2 ? 3.2 : k % 4 == 3 ? 7.9 : 0.4);
        uv[2 * k + 1] = 2.0 * k + 0.5;                     /* max v 14.5 -> H 15 */
    }
    snprintf(path, sizeof path, "%s/two_pieces.vmesh", dir);
    if (MeshBin_write_uv64(path, verts, 8, faces, 4, uv) != 0 || coverage_columns_run(path, dir) != 0) fails++;
    else {
        fails += coverage_grid_selftest(dir, (RawtexUv){NULL, uv}, 8);
        uint8_t cov[200] = {0};
        FILE *f = NULL;
        size_t n = 0;
        snprintf(path, sizeof path, "%s/coverage_columns.u8", dir);
        f = fopen(path, "rb");
        if (f != NULL) { n = fread(cov, 1, sizeof cov, f); fclose(f); }
        if (n != 111) { fprintf(stderr, "  FAIL: coverage width %zu, want 111 (max u 110.7)\n", n); fails++; }
        for (k = 0; k < (int)n && !fails; k++) {
            int want = (k <= 14) || (k >= 96);
            if (cov[k] != want) { fprintf(stderr, "  FAIL: coverage column %d is %d, want %d\n", k, cov[k], want); fails++; }
        }
        snprintf(path, sizeof path, "%s/coverage_columns.json", dir);
        {
            Arena_T arena = Arena_new();
            const char *err = NULL;
            const JsonValue *j = Json_parse_file(arena, path, &err);
            if (j == NULL || Json_member_long(j, "W", -1) != 111 || Json_member_long(j, "H", -1) != 15 ||
                Json_member_long(j, "covered_columns", -1) != 30 || Json_member_long(j, "empty_runs", -1) != 1) {
                fprintf(stderr, "  FAIL: coverage_columns.json (%s)\n", err ? err : "members");
                fails++;
            }
            Arena_dispose(&arena);
        }
    }
    fails += coverage_refinement_selftest(dir);
    if (fails == 0) ves_selftest_clean(dir);
    fprintf(stderr, "  coverage columns selftest: %s\n", fails ? "FAIL" : "ok");
    return fails;
}

/* the resident RAW store: a 16^3 raw zarr of 8^3 chunks (one absent) under the selftest folder; a second table over it
 * takes the first one's chunks (shared pointers, the absent one too) and reads the same voxels; a third table over a
 * copy of the zarr elsewhere is NOT served by the store (it is bound to one directory) */
static int resident_store_selftest(void)
{
    int fails = 0, k = 0;
    char dir[512], zarr[640], other[640], path[900];
    uint8_t chunk[512];
    float verts[6] = { 0.0f, 0.0f, 0.0f, 15.0f, 15.0f, 15.0f };
    Arena_T a = Arena_new(), b = Arena_new(), c = Arena_new();
    CubeTable ta, tb, tc;
    FILE *f = NULL;
    if (ves_selftest_dir(dir, sizeof dir, "sheet_layers_rawstore") != 0) return 1;
    cubetable_resident_reset();
    cubetable_resident(1);
    for (k = 0; k < 2; k++) {
        const char *z = k == 0 ? zarr : other;
        int cz = 0, cy = 0, cx = 0;
        snprintf(k == 0 ? zarr : other, 640, "%s/%s.zarr", dir, k == 0 ? "raw" : "copy");
        ves_mkdir(z);
        snprintf(path, sizeof path, "%s/0", z);
        ves_mkdir(path);
        snprintf(path, sizeof path, "%s/0/.zarray", z);
        f = fopen(path, "wb");
        if (f == NULL) { fails++; break; }
        fputs("{\"shape\": [16, 16, 16], \"chunks\": [8, 8, 8], \"dtype\": \"|u1\", \"compressor\": null, \"zarr_format\": 2, \"dimension_separator\": \"/\"}", f);
        fclose(f);
        for (cz = 0; cz < 2; cz++)
            for (cy = 0; cy < 2; cy++)
                for (cx = 0; cx < 2; cx++) {
                    int v = 0;
                    if (cz == 1 && cy == 1 && cx == 1) continue;        /* the absent chunk */
                    snprintf(path, sizeof path, "%s/0/%d", z, cz); ves_mkdir(path);
                    snprintf(path, sizeof path, "%s/0/%d/%d", z, cz, cy); ves_mkdir(path);
                    snprintf(path, sizeof path, "%s/0/%d/%d/%d", z, cz, cy, cx);
                    for (v = 0; v < 512; v++) chunk[v] = (uint8_t)(cz * 100 + cy * 50 + cx * 25 + v % 25);
                    f = fopen(path, "wb");
                    if (f == NULL || fwrite(chunk, 1, 512, f) != 512) fails++;
                    if (f != NULL) fclose(f);
                }
    }
    if (!fails && (cubetable_init(&ta, a, zarr, 8, verts, 2, 0.0) != 0 || cubetable_init(&tb, b, zarr, 8, verts, 2, 0.0) != 0 ||
                   cubetable_init(&tc, c, other, 8, verts, 2, 0.0) != 0)) fails++;
    if (!fails) {
        int shared = 1, same = 1, foreign = 1;
        size_t i = 0;
        cubetable_prewarm_all(&ta);
        cubetable_prewarm_all(&tb);
        cubetable_prewarm_all(&tc);
        for (i = 0; i < (size_t)(ta.nz * ta.ny * ta.nx); i++) {
            shared = shared && ta.slot[i] == tb.slot[i];                        /* the store's pointers, absent included */
            foreign = foreign && (tc.slot[i] == (uint8_t *)(uintptr_t)1 || tc.slot[i] != ta.slot[i]);
        }
        same = cube_fetch(&ta, 3, 9, 12) == cube_fetch(&tb, 3, 9, 12) && cube_fetch(&tb, 3, 9, 12) == (0 * 100 + 1 * 50 + 1 * 25 + (int)((3 * 8 + 1) * 8 + 4) % 25) &&
               cube_fetch(&ta, 12, 12, 12) == -1 && cube_fetch(&tb, 12, 12, 12) == -1 && cube_fetch(&tc, 3, 9, 12) == cube_fetch(&ta, 3, 9, 12);
        if (!shared || !same || !foreign || ta.n_loaded != 7 || tb.n_loaded != 7 || ta.n_missing != 1 || cubetable_resident_chunks() != 8 ||
            cubetable_resident_bytes() != 7 * 512) {
            fprintf(stderr, "  FAIL: resident store (shared %d, same voxels %d, other dir bypassed %d; loaded %d/%d, missing %d, store %zu chunks %zu B)\n",
                    shared, same, foreign, ta.n_loaded, tb.n_loaded, ta.n_missing, cubetable_resident_chunks(), cubetable_resident_bytes());
            fails++;
        }
    }
    cubetable_resident_reset();
    if (!fails) {
        /* The support-only table equals actual reads at every voxel, including
         * a truncated chunk, a missing chunk, and the out-of-volume halo. */
        CubeTable actual, support, cached;
        snprintf(path, sizeof path, "%s/0/0/0/0", zarr);
        f = fopen(path, "wb");
        if (!f || fwrite(chunk, 1, 200, f) != 200) fails++;
        if (f) fclose(f);
        if (cubetable_init(&actual, a, zarr, 8, verts, 2, 0) ||
            cubetable_init(&support, b, zarr, 8, verts, 2, 0) ||
            cubetable_init(&cached, c, zarr, 8, verts, 2, 0)) fails++;
        if (!fails) {
            cubetable_prewarm_all(&actual);
            cubetable_resident(1);
            if (cubetable_prewarm_support(&support) != 6 || cubetable_prewarm_support(&cached) != 6 ||
                cubetable_resident_bytes() != 0 || cubetable_resident_chunks() != 8) fails++;
            for (int z = -1; z <= 16; z++) for (int y = -1; y <= 16; y++) for (int x = -1; x <= 16; x++) {
                int want = cube_fetch(&actual,z,y,x) >= 0;
                fails += cube_supported(&support,z,y,x) != want || cube_supported(&cached,z,y,x) != want;
            }
            fails += cube_fetch(&support,3,9,12) != -1; /* metadata cannot be read as intensities */
        }
    }
    cubetable_resident_reset();
    Arena_dispose(&a); Arena_dispose(&b); Arena_dispose(&c);
    if (fails == 0) ves_selftest_clean(dir);
    fprintf(stderr, "  resident RAW store selftest: %s\n", fails ? "FAIL" : "ok");
    return fails;
}

/* --split-windows round trip (2026-11-29): a 60-face render (the bucket test's, scattered U spans) written as VESMESH1
 * and as VESMESH2 (the wide threshold forced down), split into three windows; each <id>_block.vmesh is exactly
 * window_mesh's mesh of the int32 render, and each <id>_block.json gives back the full grid to the bit, the columns and
 * the source name -- what export_window_one receives from --tifxyz --windows.  A block json that names another block's
 * counts is refused. */
static int split_windows_selftest(void)
{
    char dir[1024], render[1200], render64[1200], lst[1200], out[1200], out64[1200], path[1400];
    int fails = 0, way = 0;
    size_t nv = 180, nf = 60, f = 0, v = 0;
    unsigned seed = 777u;
    float *xyz = (float *)calloc(nv * 3, sizeof(float));
    double *uv = (double *)calloc(nv * 2, sizeof(double));
    int32_t *faces = (int32_t *)calloc(nf * 3, sizeof(int32_t));
    if (xyz == NULL || uv == NULL || faces == NULL || ves_selftest_dir(dir, sizeof dir, "sheet_layers_split") != 0) {
        free(xyz); free(uv); free(faces);
        fprintf(stderr, "  split windows selftest: FAIL (setup)\n");
        return 1;
    }
    for (f = 0; f < nf; f++) {
        double base = 0.0;
        seed = seed * 1103515245u + 12345u;
        base = (double)(seed % 29000u) / 100.0;
        for (v = 0; v < 3; v++) {
            size_t k = f * 3 + v;
            faces[k] = (int32_t)k;
            xyz[k * 3] = (float)k; xyz[k * 3 + 1] = (float)f; xyz[k * 3 + 2] = 1.0f;
            seed = seed * 1103515245u + 12345u;
            uv[k * 2] = base + (double)(seed % 1200u) / 100.0;
            uv[k * 2 + 1] = (double)f + 0.25;
        }
    }
    faces[7 * 3 + 1] = 2 * 3;
    snprintf(render, sizeof render, "%s/render.vmesh", dir); snprintf(render64, sizeof render64, "%s/render64.vmesh", dir);
    snprintf(lst, sizeof lst, "%s/windows.txt", dir);
    snprintf(out, sizeof out, "%s/blocks", dir); snprintf(out64, sizeof out64, "%s/blocks64", dir);
    ves_mkdir(out); ves_mkdir(out64);
    {
        uint64_t th = MeshBin_test_wide_threshold(4);
        if (MeshBin_write_uv64(render64, xyz, nv, faces, nf, uv) != 0) fails++;
        MeshBin_test_wide_threshold(th);
    }
    if (MeshBin_write_uv64(render, xyz, nv, faces, nf, uv) != 0) fails++;
    {
        FILE *lf = fopen(lst, "wb");
        if (lf == NULL) fails++;
        else { fprintf(lf, "0 100 w_a ignored\n100 200 w_b\n# a comment\n200 290 w_c x y z\n"); fclose(lf); }   /* the grid is 292 wide */
    }
    for (way = 0; way < 2 && !fails; way++) {
        MeshBinData full_mesh;
        RawtexPlan plan;
        ExportWindow w[3];
        SlFaceList list = { NULL, NULL };
        int32_t *remap = NULL;
        const char *ids[3] = { "w_a", "w_b", "w_c" };
        char *argv_split[7] = { "sheet_layers", "--split-windows", way ? render64 : render, lst, way ? out64 : out,
                                "--source-name", "D:/takein/render.vmesh" };
        int i = 0;
        if (split_windows_main(7, argv_split) != 0) { fails++; break; }
        memset(&full_mesh, 0, sizeof full_mesh);
        if (MeshBin_read_precise_malloc(render, &full_mesh) != 0 ||
            Rawtex_plan_field((RawtexUv){ NULL, full_mesh.uv64 }, full_mesh.nv, 1.0, 1.0, (size_t)6000000000ULL, NULL, &plan) != 0) {
            fails++; MeshBin_dispose(&full_mesh); break;
        }
        memset(w, 0, sizeof w);
        for (i = 0; i < 3; i++) {
            w[i].c0 = 100L * i; w[i].c1 = i < 2 ? 100L * (i + 1) : 290L;
            w[i].ulo = plan.umin + (double)w[i].c0 - SHEET_LAYERS_WINDOW_PAD_PX;
            w[i].uhi = plan.umin + (double)w[i].c1 + SHEET_LAYERS_WINDOW_PAD_PX;
        }
        remap = (int32_t *)malloc(nv * sizeof *remap);
        if (remap == NULL || windows_bucket(&full_mesh, w, 3, &list) != 0) { fails++; free(remap); MeshBin_dispose(&full_mesh); break; }
        for (v = 0; v < nv; v++) remap[v] = -1;
        for (i = 0; i < 3 && !fails; i++) {
            MeshBinData want, got;
            RawtexPlan back;
            long c0 = 0, c1 = 0;
            char src[600];
            memset(&want, 0, sizeof want); memset(&got, 0, sizeof got);
            snprintf(path, sizeof path, "%s/%s_block.vmesh", way ? out64 : out, ids[i]);
            if (window_mesh(&full_mesh, &list, w[i].off, w[i].n, remap, &want) != 0 || MeshBin_read_precise_malloc(path, &got) != 0 ||
                got.nv != want.nv || got.nf != want.nf || got.uv64 == NULL ||
                memcmp(got.verts, want.verts, want.nv * 3 * sizeof(float)) != 0 ||
                memcmp(got.faces, want.faces, want.nf * 3 * sizeof(int32_t)) != 0 ||
                memcmp(got.uv64, want.uv64, want.nv * 2 * sizeof(double)) != 0) {
                fprintf(stderr, "  FAIL: block %s (way %d) is not window_mesh's mesh\n", ids[i], way); fails++;
            }
            snprintf(path, sizeof path, "%s/%s_block.json", way ? out64 : out, ids[i]);
            if (!fails && (block_json_read(path, &got, &back, &c0, &c1, src, sizeof src) != 0 ||
                           memcmp(&back.umin, &plan.umin, sizeof(double)) != 0 || memcmp(&back.umax, &plan.umax, sizeof(double)) != 0 ||
                           memcmp(&back.vmin, &plan.vmin, sizeof(double)) != 0 || memcmp(&back.vmax, &plan.vmax, sizeof(double)) != 0 ||
                           back.W != plan.W || back.H != plan.H || back.max_px != plan.max_px || back.ok != plan.ok ||
                           c0 != w[i].c0 || c1 != w[i].c1 || strcmp(src, "D:/takein/render.vmesh") != 0)) {
                fprintf(stderr, "  FAIL: block %s (way %d): its json does not give back the grid, columns and name\n", ids[i], way); fails++;
            }
            if (!fails && i == 0) {                      /* another block's counts: refused */
                MeshBinData other = got;
                other.nf = got.nf + 1;
                if (block_json_read(path, &other, &back, &c0, &c1, src, sizeof src) == 0) {
                    fprintf(stderr, "  FAIL: a block json naming other counts was accepted\n"); fails++;
                }
            }
            MeshBin_dispose(&want); MeshBin_dispose(&got);
        }
        sl_face_list_free(&list); free(remap); MeshBin_dispose(&full_mesh);
    }
    free(xyz); free(uv); free(faces);
    fprintf(stderr, "  split windows selftest (VESMESH1 / VESMESH2 render -> blocks): %s\n", fails ? "FAIL" : "ok");
    if (!fails) ves_selftest_clean(dir);
    return fails;
}

static int selftest(void)
{
    int fails = coverage_columns_selftest() + windows_bucket_selftest() + resident_store_selftest() +
                BlockList_selftest() + sheet_compose_selftest() + split_windows_selftest();
    Arena_T arena = Arena_new();
    /* straight axis along +z through (y,x) = (0,0): a vertex at (5, 10, 0) looks toward -y */
    double point[3] = { 0.0, 0.0, 0.0 }, dir[3] = { 1.0, 0.0, 0.0 };
    AsmAxis *axis = AsmAxis_line(arena, point, dir, -100.0, 100.0);
    float v[6] = { 5.0f, 10.0f, 0.0f,   7.0f, -3.0f, 4.0f };
    float in[6];
    if (axis == NULL) { fprintf(stderr, "  FAIL: axis\n"); fails++; }
    else {
        sheet_inward(arena, axis, v, 2, in);
        if (fabsf(in[0]) > 1e-6f || fabsf(in[1] + 1.0f) > 1e-6f || fabsf(in[2]) > 1e-6f) {
            fprintf(stderr, "  FAIL: inward of (5,10,0) is (%g,%g,%g), want (0,-1,0)\n", in[0], in[1], in[2]);
            fails++;
        }
        if (fabsf(in[3]) > 1e-6f || fabsf(in[4] - 0.6f) > 1e-6f || fabsf(in[5] + 0.8f) > 1e-6f) {
            fprintf(stderr, "  FAIL: inward of (7,-3,4) is (%g,%g,%g), want (0,0.6,-0.8)\n", in[3], in[4], in[5]);
            fails++;
        }
    }
    Arena_dispose(&arena);
    /* layer contracts: the default 21 layers sit at -10..+10, the v8-in 24 at -11.5..+11.5 */
    if (fabs(layer_offset(0, SHEET_LAYERS_DEPTH) + 10.0) > 1e-9 ||
        fabs(layer_offset(SHEET_LAYERS_DEPTH / 2, SHEET_LAYERS_DEPTH)) > 1e-9 ||
        fabs(layer_offset(0, SHEET_LAYERS_V8IN_DEPTH) + 11.5) > 1e-9 ||
        fabs(layer_offset(SHEET_LAYERS_V8IN_DEPTH - 1, SHEET_LAYERS_V8IN_DEPTH) - 11.5) > 1e-9 ||
        fabs(layer_offset(12, SHEET_LAYERS_V8IN_DEPTH) - 0.5) > 1e-9) {
        fprintf(stderr, "  FAIL: layer offsets (21: %g..%g, 24: %g..%g)\n", layer_offset(0, 21),
                layer_offset(20, 21), layer_offset(0, 24), layer_offset(23, 24));
        fails++;
    }
    {   /* window crop: of two triangles at u 0..1 and u 10..11, [5, 20) keeps the second, remapped */
        MeshBinData cm;
        memset(&cm, 0, sizeof cm);
        cm.nv = 6; cm.nf = 2;
        cm.verts = (float *)malloc(18 * sizeof(float));
        cm.uv64 = (double *)malloc(12 * sizeof(double));
        cm.faces = (int32_t *)malloc(6 * sizeof(int32_t));
        if (cm.verts == NULL || cm.uv64 == NULL || cm.faces == NULL) fails++;
        else {
            int k = 0;
            for (k = 0; k < 18; k++) cm.verts[k] = (float)k;
            for (k = 0; k < 6; k++) { cm.uv64[k * 2] = (k < 3 ? 0.0 : 10.0) + (k % 3 == 1); cm.uv64[k * 2 + 1] = k; }
            for (k = 0; k < 6; k++) cm.faces[k] = k;
            if (sheet_crop_u(&cm, 5.0, 20.0) != 0 || cm.nf != 1 || cm.nv != 3 || cm.faces[0] != 0 ||
                cm.faces[2] != 2 || cm.uv64[0] != 10.0 || cm.uv64[2] != 11.0 || cm.verts[0] != 9.0f) {
                fprintf(stderr, "  FAIL: window crop kept %zu faces / %zu verts\n", cm.nf, cm.nv);
                fails++;
            }
        }
        MeshBin_dispose(&cm);
    }
    /* window cuts: a 101-column sheet, windows [0, 50), [50, 101) and [20, 60) on 51/51/41-column canvases */
    if (window_cuts_run(1, 30, 51, 50, 101, 101) != 1 ||     /* touches the left edge, which is inside the sheet */
        window_cuts_run(0, 30, 51, 0, 50, 101) != 0 ||       /* touches the sheet's first column: not cut */
        window_cuts_run(30, 50, 51, 50, 101, 101) != 0 ||    /* touches the sheet's last column: not cut */
        window_cuts_run(30, 50, 51, 0, 50, 101) != 1 ||      /* touches the right edge, which is inside the sheet */
        window_cuts_run(0, 50, 51, 30, 80, 101) != 1 ||      /* spans an interior window: cut on both sides */
        window_cuts_run(5, 30, 41, 20, 60, 101) != 0) {      /* clear of both edges */
        fprintf(stderr, "  FAIL: window_cuts_run\n");
        fails++;
    }
    {   /* --sheet-paste: two rectangles of a 6 x 4 tile (value = index + 1) onto an 8 x 5 sheet; an overhang is
         * refused, overlap is seen, and list lines parse (a Windows path, CRLF) or are refused */
        uint8_t tile[24], sheet[40];
        SlRect a = { 1, 0, 2, 2, 0, 0 }, b = { 0, 2, 3, 2, 5, 3 }, bad = { 5, 0, 2, 1, 0, 4 }, ov = { 0, 0, 2, 2, 1, 1 };
        SlRect got;
        char path[64];
        size_t q = 0;
        for (q = 0; q < 24; q++) tile[q] = (uint8_t)(q + 1);
        memset(sheet, 0, sizeof sheet);
        memset(&got, 0, sizeof got);
        if (sl_paste_rect(sheet, 8, 5, tile, 6, 4, &a) != 0 || sl_paste_rect(sheet, 8, 5, tile, 6, 4, &b) != 0 ||
            sheet[0] != 2 || sheet[1] != 3 || sheet[8] != 8 || sheet[9] != 9 || sheet[2] != 0 ||
            sheet[3 * 8 + 5] != 13 || sheet[4 * 8 + 7] != 21 || sheet[3 * 8 + 4] != 0 ||
            sl_paste_rect(sheet, 8, 5, tile, 6, 4, &bad) == 0 || !sl_rect_overlap(&a, &ov) || sl_rect_overlap(&a, &b) ||
            sl_parse_paste_line("C:\\x\\t.tif\t1\t0\t2\t2\t0\t0\r\n", path, sizeof path, &got) != 0 ||
            strcmp(path, "C:\\x\\t.tif") != 0 || memcmp(&got, &a, sizeof got) != 0 ||
            sl_parse_paste_line("t.tif\t1\t0\t2\n", path, sizeof path, &got) == 0 ||
            sl_parse_paste_line("t.tif\t1\t0\t2\t2\t0\t-1\n", path, sizeof path, &got) == 0) {
            fprintf(stderr, "  FAIL: sheet paste\n");
            fails++;
        }
    }
    fprintf(stderr, "[selftest] sheet_layers inward %s (%d failures)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}

#include "sheet_layers_trim_test.inc"

int main(int argc, char **argv)
{
    const char *in_path = NULL, *raw_dir = NULL, *axis_path = NULL, *out_dir = NULL, *id = "sheet";
    char vmesh[2048], zarr[2400], mask[2400], report[2400], attrs[16384], geom[2400];
    char js_in[4200], js_raw[4200], js_axis[4200], js_zarr[4200], js_mask[4200], js_geom[4200];
    char smooth_js[512], hand_path[2400], hand_js[512], v8in_js[128], win_js[512];
    long win_c0 = 0, win_c1 = 0;
    int want_win = 0, trim_rows = 0;
    const char *windows_path = NULL;
    const char *block_path = NULL;           /* --tifxyz --block: one block of a --split-windows (2026-11-29) */
    RawtexWindow win;
    RawtexPlan full;
    size_t full_nv = 0, full_nf = 0;
    RawtexHandedness hand;
    size_t hand_team = 0, hand_mirror = 0, hand_mpieces = 0, hand_mpx = 0;
    int want_geom = 0, want_apron = 0, want_smooth = 0, want_step = 0, want_v8in = 0, want_tifxyz = 0;
    int depth = SHEET_LAYERS_DEPTH;
    MeshBinData m;
    Arena_T arena = NULL;
    AsmAxis *axis = NULL;
    CubeTable ct;
    float *normals = NULL, *inward = NULL;
    uint8_t *face_skip = NULL, *reached = NULL;
    RawtexOrientStats os;
    RawtexLayersStats ls;
    RawtexLayersOpts opt;
    size_t faces_skipped = 0, reached_missing = 0, expected = 0;
    double reach = 0.0, t0 = ves_clock_sec(), t_load = 0.0, t_orient = 0.0, t_raw = 0.0;
    int i = 0, rc = 1;
    FILE *fp = NULL;

    if (argc >= 2 && strcmp(argv[1], "--selftest") == 0) {
        int a = RawtexLayers_selftest(), b = RawtexTifxyz_selftest(), c = Json_read_selftest(), d = selftest() + sheet_trim_selftest(), t = 0;
        char tiff_dir[256];
        ves_selftest_dir(tiff_dir, sizeof tiff_dir, "sheet_layers_tiff");    /* the deflate writers (2026-10-21) */
        t = TiffIO_selftest(tiff_dir);
        if (t == 0) ves_selftest_clean(tiff_dir);
        return a == 0 && b == 0 && c == 0 && d == 0 && t == 0 && AsmAxis_selftest() == 0 &&
               SheetDepthRestore_selftest() == 0 && SheetMerge_selftest() == 0 && AnnPack_selftest() == 0 ? 0 : 1;
    }
    if (argc == 3 && strcmp(argv[1], "--restore-depth") == 0) return SheetDepthRestore_run(argv[2]) == 0 ? 0 : 1;
    if (argc == 3 && strcmp(argv[1], "--render-order-repair") == 0)
        return SheetDepthRestore_render_order_repair(argv[2]) == 0 ? 0 : 1;
    if (argc == 4 && strcmp(argv[1], "--tiff-storage-probe") == 0)
        return TiffIO_storage_probe(argv[2], argv[3]) == 0 ? 0 : 1;
    if (argc == 4 && strcmp(argv[1], "--coverage-columns") == 0) return coverage_columns_run(argv[2], argv[3]);
    if (argc >= 2 && strcmp(argv[1], "--canvas-to-sheet") == 0) return canvas_to_sheet_main(argc, argv);
    if (argc >= 2 && strcmp(argv[1], "--merge-sheet-shards") == 0) {
        char *end = NULL;
        if (argc != 5 || argv[4][0] == '-') {
            fprintf(stderr, "usage: sheet_layers --merge-sheet-shards <source_array> <target_array> <col0>\n");
            return 1;
        }
        unsigned long long col0 = strtoull(argv[4], &end, 10);
        size_t files = 0;
        if (!end || end == argv[4] || *end || col0 > SIZE_MAX ||
            ZarrShard_merge_columns(argv[2], argv[3], (size_t)col0, &files)) return 1;
        printf("{\"files_written\": %zu}\n", files);
        return 0;
    }
    if (argc >= 2 && strcmp(argv[1], "--merge-sheet-blocks") == 0) {
        if (argc != 4 || argv[3][0] != '@') {
            fprintf(stderr, "usage: sheet_layers --merge-sheet-blocks <sheet_array> @<list>  "
                            "(lines: <col0> <width> <block_array>)\n");
            return 1;
        }
        return SheetMerge_run_list(argv[2], argv[3] + 1, stdout);
    }
    if (argc >= 2 && strcmp(argv[1], "--annotator-pack") == 0) {
        if (argc != 3) {
            fprintf(stderr, "usage: sheet_layers --annotator-pack <job.json>  (src/common/annotator_pack.h)\n");
            return 1;
        }
        return AnnPack_run(argv[2], stdout);
    }
    if (argc >= 2 && strcmp(argv[1], "--canvas-to-sheet-zarr") == 0) return canvas_to_sheet_zarr_main(argc, argv);
    if (argc >= 2 && strcmp(argv[1], "--stretch-window") == 0) return stretch_window_main(argc, argv);
    if (argc >= 2 && strcmp(argv[1], "--sheet-compose") == 0) return sheet_compose_main(argc, argv);
    if (argc >= 2 && strcmp(argv[1], "--sheet-paste") == 0) return sheet_paste_main(argc, argv);
    if (argc >= 2 && strcmp(argv[1], "--split-windows") == 0) return split_windows_main(argc, argv);
    if (argc < 5) {
        fprintf(stderr, "usage: sheet_layers <in.vmesh> <raw_dir|raw.zarr> <axis.csv> <out_dir> [--id NAME] "
                        "[--geometry] [--apron] [--smooth] [--stepblend] [--v8in] [--window C0 C1] | [--tifxyz "
                        "[--window C0 C1] [--trim-empty-rows]]\n"
                        "       sheet_layers --canvas-to-sheet <ledger.json> <canvas.tif> <out.tif> "
                        "[--stretch PCT_LO PCT_HI | --stretch-values LO HI]\n"
                        "       sheet_layers --stretch-window PCT_LO PCT_HI <ledger.json> <canvas.tif> [...]\n"
                        "       sheet_layers --sheet-compose <out.tif> <H> <W> <col0> <block.tif> [...]\n"
                        "       sheet_layers --sheet-paste <out.tif> <H> <W> <list.tsv>\n"
                        "       sheet_layers --canvas-to-sheet-zarr <ledger.json> <canvas_array_dir> <out_dir> --id NAME\n"
                        "       sheet_layers --merge-sheet-blocks <sheet_array> @<list>\n"
                        "       sheet_layers --render-order-repair <job.json>\n"
                        "       sheet_layers --annotator-pack <job.json>\n"
                        "       sheet_layers --coverage-columns <in.vmesh> <out_dir>\n"
                        "       sheet_layers --split-windows <render.vmesh> <list> <out_dir> [--source-name NAME]\n"
                        "       sheet_layers <id>_block.vmesh <raw> <axis.csv> <out_dir> --id NAME --tifxyz --block <id>_block.json "
                        "[--trim-empty-rows]\n"
                        "       sheet_layers --selftest\n");
        return 1;
    }
    in_path = argv[1]; raw_dir = argv[2]; axis_path = argv[3]; out_dir = argv[4];
    for (i = 5; i < argc; i++) {
        if (strcmp(argv[i], "--id") == 0 && i + 1 < argc) id = argv[++i];
        else if (strcmp(argv[i], "--geometry") == 0) want_geom = 1;
        else if (strcmp(argv[i], "--apron") == 0) want_apron = 1;
        else if (strcmp(argv[i], "--smooth") == 0) want_smooth = 1;
        else if (strcmp(argv[i], "--stepblend") == 0) want_step = 1;
        else if (strcmp(argv[i], "--v8in") == 0) { want_v8in = 1; depth = SHEET_LAYERS_V8IN_DEPTH; }
        else if (strcmp(argv[i], "--tifxyz") == 0) want_tifxyz = 1;
        else if (strcmp(argv[i], "--trim-empty-rows") == 0) trim_rows = 1;
        else if (strcmp(argv[i], "--windows") == 0 && i + 1 < argc) windows_path = argv[++i];
        else if (strcmp(argv[i], "--block") == 0 && i + 1 < argc) block_path = argv[++i];
        else if (strcmp(argv[i], "--window") == 0 && i + 2 < argc) {
            char *e0 = NULL, *e1 = NULL;
            win_c0 = strtol(argv[i + 1], &e0, 10); win_c1 = strtol(argv[i + 2], &e1, 10); i += 2;
            if (*e0 || *e1 || win_c0 < 0 || win_c1 <= win_c0) { fprintf(stderr, "bad --window\n"); return 1; }
            want_win = 1;
        }
        else { fprintf(stderr, "unknown option %s\n", argv[i]); return 1; }
    }
    if ((trim_rows && !want_tifxyz) || (want_tifxyz && (want_geom || want_apron || want_smooth || want_step || want_v8in))) {
        fprintf(stderr, "--tifxyz exports the sheet's own geometry for the 21-layer contract: it takes no "
                        "--geometry/--apron/--smooth/--stepblend/--v8in (--window exports a column block)\n");
        return 1;
    }
    memset(&m, 0, sizeof m);
    memset(&hand, 0, sizeof hand);
    if (MeshBin_companion_path(in_path, vmesh, sizeof vmesh) != 0) {
        fprintf(stderr, "ERROR: cannot read a UV-carrying mesh from %s\n", in_path);
        return 1;
    }
    {
        /* (2026-11-29) A VESMESH2 render (64-bit faces: past 2^31 vertices, an entire column's) is read wide and exported
         * in blocks only; each block's mesh is small and int32.  Every VESMESH1 render takes the precise reader as before. */
        MeshBinHeader hh;
        int wide = MeshBin_header(vmesh, &hh) == 0 && (hh.flags & MESH_BIN_FACES_I64) != 0;
        if (wide && !(want_tifxyz && (windows_path != NULL || want_win))) {
            fprintf(stderr, "ERROR: %s is a VESMESH2 render (64-bit faces): it is exported in blocks only "
                            "(--tifxyz --window C0 C1 or --tifxyz --windows LIST)\n", vmesh);
            return 1;
        }
        if ((wide ? MeshBin_read_wide_malloc(vmesh, &m) : MeshBin_read_precise_malloc(vmesh, &m)) != 0 ||
            (m.uv == NULL && m.uv64 == NULL) || m.nv == 0 || m.nf == 0) {
            fprintf(stderr, "ERROR: cannot read a UV-carrying mesh from %s\n", in_path);
            return 1;
        }
        if (wide) fprintf(stderr, "  VESMESH2 render: 64-bit faces, exported block by block\n");
    }
    for (size_t v = 0; v < m.nv * 3; v++)
        if (!isfinite(m.verts[v])) { fprintf(stderr, "ERROR: non-finite vertex coordinate\n"); return 1; }
    fprintf(stderr, "[sheet_layers] in=%s raw=%s axis=%s out=%s id=%s\n", vmesh, raw_dir, axis_path, out_dir, id);
    fprintf(stderr, "  loaded %zu verts, %zu faces\n", m.nv, m.nf);
    if (block_path != NULL) {            /* --tifxyz --block: one block of a --split-windows (2026-11-29) */
        RawtexPlan bfull;
        long bc0 = 0, bc1 = 0;
        char src[4096], b_in[4200], b_raw[4200], b_axis[4200];
        Arena_T ba = NULL;
        AsmAxis *bax = NULL;
        if (!want_tifxyz || want_win || windows_path != NULL) {
            fprintf(stderr, "ERROR: --block exports one --split-windows block with --tifxyz (no --window/--windows)\n");
            MeshBin_dispose(&m);
            return 1;
        }
        if (block_json_read(block_path, &m, &bfull, &bc0, &bc1, src, sizeof src) != 0) { MeshBin_dispose(&m); return 1; }
        ba = Arena_new();
        bax = AsmAxis_load(ba, axis_path);
        if (bax == NULL) {
            fprintf(stderr, "ERROR: cannot load axis table %s\n", axis_path);
            Arena_dispose(&ba);
            MeshBin_dispose(&m);
            return 1;
        }
        json_str(b_in, sizeof b_in, src);
        json_str(b_raw, sizeof b_raw, raw_dir);
        json_str(b_axis, sizeof b_axis, axis_path);
        fprintf(stderr, "[sheet_layers] block %s -> %s\n", id, out_dir);
        fprintf(stderr, "  window: columns [%ld, %ld) of the full %zu x %zu grid (origin u %.17g, v %.17g); "
                "%zu faces, %zu verts (a --split-windows block of %s)\n", bc0, bc1, bfull.W, bfull.H, bfull.umin, bfull.vmin,
                m.nf, m.nv, src);
        rc = export_window_one(&m, bax, raw_dir, out_dir, id, b_in, b_raw, b_axis, depth, &bfull, bc0, bc1, trim_rows);
        if (rc == 0) fprintf(stderr, "[sheet_layers] window %s done\n", id);
        Arena_dispose(&ba);
        MeshBin_dispose(&m);
        return rc == 0 ? 0 : 1;
    }
    if (windows_path != NULL) {          /* --windows: every listed block from this one load (export_windows) */
        if (!want_tifxyz || want_win) {
            fprintf(stderr, "ERROR: --windows exports --tifxyz blocks and replaces --window\n");
            MeshBin_dispose(&m);
            return 1;
        }
        if (Rawtex_plan_field((RawtexUv){ m.uv64 ? NULL : m.uv, m.uv64 }, m.nv, 1.0, 1.0, (size_t)6000000000ULL,
                              NULL, &full) != 0) {
            fprintf(stderr, "ERROR: the sheet's plan failed\n");
            MeshBin_dispose(&m);
            return 1;
        }
        rc = export_windows(&m, &full, vmesh, raw_dir, axis_path, windows_path, depth, trim_rows);
        MeshBin_dispose(&m);
        return rc;
    }
    memset(&win, 0, sizeof win);
    memset(&full, 0, sizeof full);
    full_nv = m.nv; full_nf = m.nf;
    if (want_win) {       /* columns of the FULL grid; then only the faces near them */
        if (Rawtex_plan_field((RawtexUv){ m.uv64 ? NULL : m.uv, m.uv64 }, m.nv, 1.0, 1.0, (size_t)6000000000ULL,
                              NULL, &full) != 0 || (size_t)win_c1 > full.W) {
            fprintf(stderr, "ERROR: window [%ld, %ld) outside the sheet's %zu columns\n", win_c0, win_c1, full.W);
            MeshBin_dispose(&m);
            return 1;
        }
        win.umin = full.umin + (double)win_c0; win.umax = full.umin + (double)win_c1;
        win.vmin = full.vmin; win.vmax = full.vmin + (double)full.H;
        if (sheet_crop_u(&m, win.umin - SHEET_LAYERS_WINDOW_PAD_PX, win.umax + SHEET_LAYERS_WINDOW_PAD_PX) != 0 ||
            m.nf == 0) {
            fprintf(stderr, "ERROR: no faces in window [%ld, %ld) (or out of memory)\n", win_c0, win_c1);
            MeshBin_dispose(&m);
            return 1;
        }
        fprintf(stderr, "  window: columns [%ld, %ld) of the full %zu x %zu grid (origin u %.17g, v %.17g); "
                "kept %zu of %zu faces, %zu of %zu verts\n", win_c0, win_c1, full.W, full.H, full.umin, full.vmin,
                m.nf, full_nf, m.nv, full_nv);
    }
    arena = Arena_new();
    axis = AsmAxis_load(arena, axis_path);
    if (axis == NULL) { fprintf(stderr, "ERROR: cannot load axis table %s\n", axis_path); goto out; }
    t_load = ves_clock_sec() - t0;

    /* normals: winding normals, oriented inward per face-graph component, smoothed */
    t0 = ves_clock_sec();
    inward = (float *)malloc(m.nv * 3 * sizeof *inward);
    if (inward == NULL) { fprintf(stderr, "ERROR: out of memory\n"); goto out; }
    sheet_inward(arena, axis, m.verts, m.nv, inward);
    if (RawtexLayers_normals(&normals, m.verts, m.nv, m.faces, m.nf, inward, SHEET_LAYERS_NORMAL_SMOOTH, &os) != 0) {
        fprintf(stderr, "ERROR: normal orientation failed\n");
        goto out;
    }
    t_orient = ves_clock_sec() - t0;
    fprintf(stderr, "  orientation: %zu components, %zu flipped (%.1f%% of vote area), %zu weak; "
            "%.2f%% of vote area agrees with its component (%.1fs)\n", os.components, os.flipped,
            100.0 * os.flipped_area, os.weak, 100.0 * os.agree_area, t_orient);

    /* RAW: the table reaches every layer; faces the review bake left unpainted (a missing
     * chunk within its reach) are left unpainted here too */
    t0 = ves_clock_sec();
    reach = 0.5 * (double)(depth - 1) * SHEET_LAYERS_STEP_VOX + fabs(SHEET_LAYERS_OFFSET_VOX) + 2.0;
    /* an apron point may lie up to 1.6 x SHEET_LAYERS_APRON_PX from the mesh (the isometry gate) */
    if (want_apron) reach += 1.6 * SHEET_LAYERS_APRON_PX + 2.0;
    if (want_smooth) reach += SHEET_LAYERS_SMOOTH_CAP_VOX;     /* a regularised point moves at most the cap */
    if (want_step) reach += SHEET_LAYERS_STEP_REACH_VOX;       /* a blended point moves toward its neighbours' fit */
    if (cubetable_init(&ct, arena, raw_dir, SHEET_LAYERS_CHUNK, m.verts, m.nv, reach) != 0) {
        fprintf(stderr, "ERROR: cube table init failed for %s\n", raw_dir);
        goto out;
    }
    if (want_tifxyz) {
        if (cubetable_prewarm_support(&ct) < 0) goto out;
    } else cubetable_prewarm_all(&ct);
    expected = cubetable_expected_chunks(&ct);
    if (!cubetable_is_complete(&ct) && expected > 0) {
        reached = (uint8_t *)ARENA_CALLOC(arena, expected, 1);
        reached_missing = cubetable_missing_reached(&ct, m.verts, m.faces, m.nf, SHEET_LAYERS_BAKE_REACH_VOX, reached);
        if (reached_missing > 0) {
            face_skip = (uint8_t *)calloc(m.nf, 1);
            if (face_skip == NULL) { fprintf(stderr, "ERROR: out of memory\n"); goto out; }
            faces_skipped = cubetable_faces_reaching(&ct, m.verts, m.faces, m.nf, SHEET_LAYERS_BAKE_REACH_VOX,
                                                     reached, face_skip);
        }
    }
    t_raw = ves_clock_sec() - t0;
    fprintf(stderr, "  RAW: %d chunks loaded, %d missing (%zu reached by a face, %zu faces unpainted), %.1fs\n",
            ct.n_loaded, ct.n_missing, reached_missing, faces_skipped, t_raw);
    if (want_tifxyz) {          /* the sheet itself, for villa's vc_render_tifxyz: no layers here */
        json_str(js_in, sizeof js_in, vmesh);
        json_str(js_raw, sizeof js_raw, raw_dir);
        json_str(js_axis, sizeof js_axis, axis_path);
        rc = export_tifxyz(&m, &ct, normals, face_skip, out_dir, id, js_in, js_raw, js_axis, depth,
                           want_win ? &full : NULL, win_c0, win_c1, trim_rows) == 0 ? 0 : 1;
        goto out;
    }

    memset(&opt, 0, sizeof opt);
    opt.depth = depth; opt.step = SHEET_LAYERS_STEP_VOX; opt.offset = SHEET_LAYERS_OFFSET_VOX;
    opt.tile_cols = SHEET_LAYERS_TILE_COLS; opt.chunk = SHEET_LAYERS_CHUNK;
    opt.stretch_ratio = SHEET_LAYERS_STRETCH_RATIO; opt.stretch_floor = SHEET_LAYERS_STRETCH_FLOOR;
    opt.seam_reach = SHEET_LAYERS_SEAM_REACH_PX; opt.seam_tol = SHEET_LAYERS_SEAM_TOL_VOX;
    opt.seam_passes = SHEET_LAYERS_SEAM_PASSES;
    snprintf(zarr, sizeof zarr, "%s/%s_layers.zarr", out_dir, id);
    snprintf(mask, sizeof mask, "%s/%s_layers_mask.tif", out_dir, id);
    snprintf(report, sizeof report, "%s/%s_layers_report.json", out_dir, id);
    snprintf(geom, sizeof geom, "%s/%s_geometry.zarr", out_dir, id);
    opt.geom_dir = want_geom ? geom : NULL;
    opt.hand = &hand;
    opt.window = want_win ? &win : NULL;
    snprintf(hand_path, sizeof hand_path, "%s/%s_handedness.json", out_dir, id);
    if (want_apron) {
        opt.apron_px = SHEET_LAYERS_APRON_PX; opt.apron_fit_px = SHEET_LAYERS_APRON_FIT_PX;
        opt.apron_cell_px = SHEET_LAYERS_APRON_CELL_PX; opt.apron_step_px = SHEET_LAYERS_APRON_STEP_PX;
    }
    if (want_smooth) {
        opt.smooth_sigma_px = SHEET_LAYERS_SMOOTH_SIGMA_PX;
        opt.smooth_cap_vox = SHEET_LAYERS_SMOOTH_CAP_VOX;
    }
    if (want_step) {
        opt.step_sigma_px = SHEET_LAYERS_STEP_SIGMA_PX;
        opt.step_spread_px = SHEET_LAYERS_STEP_SPREAD_PX;
    }
    json_str(js_in, sizeof js_in, vmesh);
    json_str(js_raw, sizeof js_raw, raw_dir);
    json_str(js_axis, sizeof js_axis, axis_path);
    if (want_geom) json_str(js_geom, sizeof js_geom, geom);
    else snprintf(js_geom, sizeof js_geom, "null");
    {
        size_t o = 0;
        int k = 0;
        o += (size_t)snprintf(attrs + o, sizeof attrs - o,
            "{\n  \"format\": \"scrollfiesta-sheet-layers-v1\",\n  \"mesh\": %s,\n  \"raw\": %s,\n"
            "  \"axis\": %s,\n  \"axis_order\": \"depth,y,x\",\n"
            "  \"layer_direction\": \"index increases inward, toward the scroll axis (recto side)\",\n"
            "  \"depth_zero\": \"the mesh surface (F0 recto-surface midline)\",\n"
            "  \"pixel_grid\": \"obj_bake_raw sheet_rawtex grid, 1 px per UV unit, centre = origin + index + 0.5\",\n"
            "  \"layer_offsets_voxels\": [", js_in, js_raw, js_axis);
        for (k = 0; k < depth; k++)
            o += (size_t)snprintf(attrs + o, sizeof attrs - o, "%s%.3f", k ? ", " : "", layer_offset(k, depth));
        o += (size_t)snprintf(attrs + o, sizeof attrs - o, "]");
        if (want_v8in)        /* default volumes keep their exact attributes */
            o += (size_t)snprintf(attrs + o, sizeof attrs - o,
                ",\n  \"layer_contract\": \"ink-8um v8-in: %d layers, offsets %.1f..%.1f vox along the inward "
                "normal\"", depth, layer_offset(0, depth), layer_offset(depth - 1, depth));
        if (want_apron)       /* default volumes keep their exact attributes */
            o += (size_t)snprintf(attrs + o, sizeof attrs - o,
                ",\n  \"context_apron\": {\"px\": %d, \"fit_px\": %d, \"cell_px\": %d, \"step_px\": %d, "
                "\"meaning\": \"pixels outside the mask carry context-only layers on a quadric continuation\"}",
                SHEET_LAYERS_APRON_PX, SHEET_LAYERS_APRON_FIT_PX, SHEET_LAYERS_APRON_CELL_PX,
                SHEET_LAYERS_APRON_STEP_PX);
        if (want_smooth)
            o += (size_t)snprintf(attrs + o, sizeof attrs - o,
                ",\n  \"surface_regularisation\": {\"sigma_px\": %.2f, \"cap_vox\": %.2f, "
                "\"meaning\": \"depth zero and normals low-passed over the sheet; pixels moved along the normal only\"}",
                SHEET_LAYERS_SMOOTH_SIGMA_PX, SHEET_LAYERS_SMOOTH_CAP_VOX);
        if (want_step)
            o += (size_t)snprintf(attrs + o, sizeof attrs - o,
                ",\n  \"step_blending\": {\"sigma_px\": %.2f, \"spread_px\": %.2f, "
                "\"meaning\": \"near 3-D steps between charts, points moved toward a local linear fit of their neighbours\"}",
                SHEET_LAYERS_STEP_SIGMA_PX, SHEET_LAYERS_STEP_SPREAD_PX);
        if (want_win)
            o += (size_t)snprintf(attrs + o, sizeof attrs - o,
                ",\n  \"window\": {\"cols\": [%ld, %ld], \"full_origin_uv\": [%.17g, %.17g], \"full_shape_hw\": [%zu, %zu], "
                "\"meaning\": \"pixel x is column cols[0] + x of the sheet's full 1 px/UV grid\"}",
                win_c0, win_c1, full.umin, full.vmin, full.H, full.W);
        o += (size_t)snprintf(attrs + o, sizeof attrs - o, "\n}\n");
    }
    if (RawtexLayers_write(zarr, mask, &ct, m.verts,
                           (RawtexUv){ m.uv64 ? NULL : m.uv, m.uv64 }, m.nv, m.faces, m.nf,
                           normals, face_skip, &opt, attrs, &ls) != 0) {
        fprintf(stderr, "ERROR: layer volume not written\n");
        goto out;
    }
    fprintf(stderr, "  wrote %s: %d x %zu x %zu, %zu painted px + %zu seam-filled, %zu complete (%.2f%%), "
            "%zu multi-cover, %zu uv-stretched faces skipped, %zu chunks (%.1fs)\n", zarr, depth, ls.H,
            ls.W, ls.painted_px, ls.filled_px, ls.complete_px,
            ls.painted_px + ls.filled_px
                ? 100.0 * (double)ls.complete_px / (double)(ls.painted_px + ls.filled_px) : 0.0,
            ls.multi_px, ls.skip_uv_faces, ls.chunks_written, ls.seconds);
    if (want_apron)
        fprintf(stderr, "  context apron: %zu px rendered outside the mask, %zu rejected, %zu quadric fits\n",
                ls.apron_px, ls.apron_rejected, ls.apron_fits);
    if (want_smooth)
        fprintf(stderr, "  surface regularisation: %zu px, normal shift RMS %.3f vox, %zu capped at %.1f vox, "
                "mean normal turn %.2f deg\n", ls.smooth_px, ls.smooth_shift_rms, ls.smooth_capped_px,
                SHEET_LAYERS_SMOOTH_CAP_VOX, ls.smooth_turn_mean);
    if (want_step)
        fprintf(stderr, "  step blending: %zu px moved, RMS move %.3f vox\n", ls.step_px, ls.step_move_rms);
    {   /* handedness: which pieces show the recto mirror-imaged */
        size_t k = 0;
        for (k = 0; k < hand.npieces; k++) {
            const RawtexPieceHand *hp = &hand.pieces[k];
            hand_team += hp->px_team;
            hand_mirror += hp->px_mirror;
            if (hp->px_mirror > hp->px_team) { hand_mpieces++; hand_mpx += hp->px_team + hp->px_mirror; }
        }
        fprintf(stderr, "  handedness: %zu pieces, %zu mirror-imaged (%.1f%% of judged px) vs the team's reading "
                "canvases\n", hand.npieces, hand_mpieces,
                hand_team + hand_mirror ? 100.0 * (double)hand_mpx / (double)(hand_team + hand_mirror) : 0.0);
        if (ves_ensure_parent_dir(hand_path) != 0 || (fp = fopen(hand_path, "wb")) == NULL) {
            fprintf(stderr, "ERROR: cannot write %s\n", hand_path);
            goto out;
        }
        fprintf(fp, "{\n  \"schema\": \"sheet-handedness-v1\",\n"
                "  \"convention\": \"s = (dP/dcol x dP/drow) . n_inward, (z,y,x) component order; s > 0 = the "
                "handedness of the team's VC3D reading canvases, s < 0 = the recto mirror-imaged\",\n"
                "  \"grid_hw\": [%zu, %zu],\n  \"px_team\": %zu,\n  \"px_mirror\": %zu,\n"
                "  \"mirrored_pieces\": %zu,\n  \"piece_fields\": [\"col0\", \"col1\", \"row0\", \"row1\", "
                "\"px_team\", \"px_mirror\"],\n  \"pieces\": [", ls.H, ls.W, hand_team, hand_mirror,
                hand_mpieces);
        for (k = 0; k < hand.npieces; k++) {
            const RawtexPieceHand *hp = &hand.pieces[k];
            fprintf(fp, "%s\n    [%zu, %zu, %zu, %zu, %zu, %zu]", k ? "," : "", hp->col0, hp->col1, hp->row0,
                    hp->row1, hp->px_team, hp->px_mirror);
        }
        fprintf(fp, "\n  ]\n}\n");
        if (fclose(fp) != 0) { fp = NULL; fprintf(stderr, "ERROR: cannot write %s\n", hand_path); goto out; }
        fp = NULL;
        snprintf(hand_js, sizeof hand_js,
                 "  \"handedness\": {\"pieces\": %zu, \"mirrored_pieces\": %zu, \"px_team\": %zu, "
                 "\"px_mirror\": %zu},\n", hand.npieces, hand_mpieces, hand_team, hand_mirror);
    }
    json_str(js_zarr, sizeof js_zarr, zarr);
    json_str(js_mask, sizeof js_mask, mask);
    smooth_js[0] = 0;
    v8in_js[0] = 0;
    win_js[0] = 0;
    if (want_win)          /* default reports keep their bytes */
        snprintf(win_js, sizeof win_js,
                 "  \"window\": {\"cols\": [%ld, %ld], \"full_origin_uv\": [%.17g, %.17g], \"full_shape_hw\": "
                 "[%zu, %zu], \"faces_kept\": %zu, \"faces_full\": %zu},\n", win_c0, win_c1, full.umin, full.vmin,
                 full.H, full.W, m.nf, full_nf);
    if (want_v8in)         /* default reports keep their bytes */
        snprintf(v8in_js, sizeof v8in_js, "  \"layer_contract\": \"ink-8um-v8in-%d\",\n", depth);
    if (want_smooth)       /* default reports keep their bytes */
        snprintf(smooth_js, sizeof smooth_js,
                 "  \"smooth\": {\"sigma_px\": %.2f, \"cap_vox\": %.2f, \"px\": %zu, \"shift_rms_vox\": %.4f, "
                 "\"capped_px\": %zu, \"turn_mean_deg\": %.3f},\n", SHEET_LAYERS_SMOOTH_SIGMA_PX,
                 SHEET_LAYERS_SMOOTH_CAP_VOX, ls.smooth_px, ls.smooth_shift_rms, ls.smooth_capped_px,
                 ls.smooth_turn_mean);
    if (ves_ensure_parent_dir(report) != 0 || (fp = fopen(report, "wb")) == NULL) {
        fprintf(stderr, "ERROR: cannot write %s\n", report);
        goto out;
    }
    fprintf(fp,
        "{\n  \"schema\": \"sheet-layers-report-v1\",\n  \"mesh\": %s,\n  \"raw\": %s,\n  \"axis\": %s,\n"
        "  \"grid\": {\"schema\": \"vesuvius-rawtex-grid-v1\", \"coordinate_frame\": \"absolute_uv\", "
        "\"origin_uv\": [%.17g, %.17g], \"step_uv\": [1, 1], \"shape_hw\": [%zu, %zu], "
        "\"pixel_center_rule\": \"origin + (index + 0.5) * step\"},\n"
        "  \"depth\": %d,\n  \"step_vox\": %.3f,\n  \"offset_vox\": %.3f,\n  \"normal_smooth_iters\": %d,\n"
        "  \"orientation\": {\"components\": %zu, \"flipped\": %zu, \"weak\": %zu, \"agree_area\": %.6f, "
        "\"flipped_area\": %.6f},\n"
        "  \"raw_chunks_loaded\": %d,\n  \"raw_chunks_missing\": %d,\n  \"missing_chunks_reached\": %zu,\n"
        "  \"faces\": %zu,\n  \"faces_unpainted_missing_raw\": %zu,\n  \"faces_skipped_uv_stretch\": %zu,\n"
        "  \"seam\": {\"reach_px\": %d, \"tol_vox\": %.2f, \"passes\": %d},\n"
        "  \"painted_px\": %zu,\n  \"seam_filled_px\": %zu,\n  \"complete_px\": %zu,\n  \"multi_cover_px\": %zu,\n"
        "  \"chunks_written\": %zu,\n"
        "  \"apron\": {\"on\": %s, \"px\": %d, \"fit_px\": %d, \"rendered_px\": %zu, \"rejected_px\": %zu, "
        "\"fits\": %zu},\n%s%s%s%s"
        "  \"zarr\": %s,\n  \"mask\": %s,\n  \"geometry\": %s,\n"
        "  \"seconds\": {\"load\": %.2f, \"orient\": %.2f, \"raw\": %.2f, \"render\": %.2f}\n}\n",
        js_in, js_raw, js_axis, ls.umin, ls.vmin, ls.H, ls.W,
        depth, SHEET_LAYERS_STEP_VOX, SHEET_LAYERS_OFFSET_VOX, SHEET_LAYERS_NORMAL_SMOOTH,
        os.components, os.flipped, os.weak, os.agree_area, os.flipped_area,
        ct.n_loaded, ct.n_missing, reached_missing, m.nf, faces_skipped, ls.skip_uv_faces,
        SHEET_LAYERS_SEAM_REACH_PX, SHEET_LAYERS_SEAM_TOL_VOX, SHEET_LAYERS_SEAM_PASSES,
        ls.painted_px, ls.filled_px, ls.complete_px, ls.multi_px, ls.chunks_written,
        want_apron ? "true" : "false", want_apron ? SHEET_LAYERS_APRON_PX : 0,
        want_apron ? SHEET_LAYERS_APRON_FIT_PX : 0, ls.apron_px, ls.apron_rejected, ls.apron_fits, smooth_js, v8in_js,
        hand_js, win_js,
        js_zarr, js_mask, js_geom,
        t_load, t_orient, t_raw, ls.seconds);
    if (fclose(fp) != 0) { fprintf(stderr, "ERROR: cannot write %s\n", report); goto out; }
    fprintf(stderr, "[sheet_layers] SUMMARY id=%s grid=%zux%zu painted=%zu filled=%zu complete=%zu flipped=%zu/%zu "
            "agree=%.4f\n", id, ls.W, ls.H, ls.painted_px, ls.filled_px, ls.complete_px, os.flipped, os.components,
            os.agree_area);
    rc = 0;
out:
    free(normals); free(inward); free(face_skip);
    RawtexHandedness_free(&hand);
    MeshBin_dispose(&m);
    if (arena != NULL) Arena_dispose(&arena);
    return rc;
}
