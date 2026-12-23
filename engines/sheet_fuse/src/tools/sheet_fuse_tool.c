/* sheet_fuse -- every region of an assembled sheet made ONE solid surface, the close-up's way (src/flatten/sheet_fuse.h).
 *
 *   sheet_fuse <review_dir> <out_dir>
 *   sheet_fuse --selftest
 *
 * <review_dir> is a layer assembly's or a grow-join's review export (sheet_assemble --winding-ribbon-export-case):
 *   stage6_repaired.vmesh + _chart.i32   the source charts in the sheet layout
 *   stage6_fill.vmesh + _chart.i32       the grow-join's fill (optional)
 *   stage6_grow.vmesh + _chart.i32       the grow-join's growth (optional)
 *   region_pack.csv                      chart -> protected_region (the final region)
 * The fill and growth chart labels name the source chart whose region they belong to.
 *
 * <out_dir> receives
 *   stage6_fused.vmesh (+ _region.i32, _chart.i32, _attr.u8 per vertex): every region's fused surface, then the faces it
 *       kept as they were; regions in id order; faces of no region last (region -1, kept);
 *   fuse_regions.csv: one row a region (its counts, the raster metrics of the patchwork and of the fused surface);
 *   fuse_report.json: the totals.
 * Tuning lives in the SHEET_FUSE_* / CLOSEUP_* constants (pipeline_constants.h).  Threads: OMP_NUM_THREADS. */
#include "../flatten/sheet_fuse.h"
#include "../flatten/tifxyz_bridge.h"
#include "../flatten/closeup_surface.h"
#include "../flatten/sheet_fuse_join.h"
#include "../flatten/uv_untangle.h"
#include "../common/arena.h"
#include "../common/mesh_bin.h"
#include "../common/pipeline_constants.h"
#include "../common/ves_platform.h"

#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

typedef struct SfMesh {          /* one of the review's meshes and its chart labels */
    MeshBinData m;
    int32_t *vchart;             /* [nv] */
    int present;
} SfMesh;

static const char *const sf_stem[SHEET_FUSE_KINDS] = { "stage6_repaired", "stage6_fill", "stage6_grow" };
static const char *const sf_kind_name[SHEET_FUSE_KINDS] = { "source", "fill", "growth" };

static void *sf_read_file(const char *path, size_t expect, int *missing)
{
    FILE *fp = fopen(path, "rb");
    void *buf = NULL;
    *missing = fp == NULL;
    if (fp == NULL) return NULL;
    buf = malloc(expect ? expect : 1);
    if (buf != NULL && expect > 0 && fread(buf, 1, expect, fp) != expect) { free(buf); buf = NULL; }
    if (buf != NULL) { int c = fgetc(fp); if (c != EOF) { free(buf); buf = NULL; } }   /* exact size */
    fclose(fp);
    return buf;
}

static int sf_write_file(const char *path, const void *buf, size_t n)
{
    FILE *fp = fopen(path, "wb");
    int ok = 0;
    if (fp == NULL) return -1;
    ok = (n == 0 || fwrite(buf, 1, n, fp) == n);
    if (fclose(fp) != 0) ok = 0;
    return ok ? 0 : -1;
}

static int sf_load_mesh(const char *dir, int kind, SfMesh *s)
{
    char path[4096];
    int missing = 0;
    memset(s, 0, sizeof *s);
    snprintf(path, sizeof path, "%s/%s.vmesh", dir, sf_stem[kind]);
    if (!MeshBin_looks_complete(path)) {
        if (kind == SHEET_FUSE_SOURCE) { fprintf(stderr, "ERROR: %s missing or incomplete\n", path); return -1; }
        fprintf(stderr, "[sheet_fuse] %s: none (%s)\n", sf_kind_name[kind], path);
        return 0;
    }
    if (MeshBin_read_precise_malloc(path, &s->m) != 0 || (s->m.uv == NULL && s->m.uv64 == NULL)) {
        fprintf(stderr, "ERROR: cannot read a UV-carrying mesh %s\n", path);
        return -1;
    }
    snprintf(path, sizeof path, "%s/%s_chart.i32", dir, sf_stem[kind]);
    s->vchart = (int32_t *)sf_read_file(path, s->m.nv * sizeof *s->vchart, &missing);
    if (s->vchart == NULL) { fprintf(stderr, "ERROR: %s missing or not %zu vertices\n", path, s->m.nv); return -1; }
    s->present = 1;
    fprintf(stderr, "[sheet_fuse] %s: %zu vertices, %zu faces (%s)\n", sf_kind_name[kind], s->m.nv, s->m.nf,
            s->m.uv64 ? "f64 uv" : "f32 uv");
    return 0;
}

/* region_pack.csv: chart -> protected_region; *nchart = max chart + 1.  0 on success. */
static int sf_region_pack(const char *dir, int32_t **region_of, size_t *nchart)
{
    char path[4096], line[8192];
    FILE *fp = NULL;
    int col_chart = -1, col_region = -1, rc = -1;
    size_t cap = 1024, n = 0;
    int32_t *rof = NULL;
    snprintf(path, sizeof path, "%s/region_pack.csv", dir);
    fp = fopen(path, "rb");
    if (fp == NULL) { fprintf(stderr, "ERROR: cannot open %s\n", path); return -1; }
    if (fgets(line, sizeof line, fp) == NULL) goto done;
    {
        char *tok = strtok(line, ",\r\n");
        int c = 0;
        for (; tok != NULL; tok = strtok(NULL, ",\r\n"), c++) {
            if (!strcmp(tok, "chart")) col_chart = c;
            if (!strcmp(tok, "protected_region")) col_region = c;
        }
    }
    if (col_chart < 0 || col_region < 0) { fprintf(stderr, "ERROR: %s has no chart / protected_region\n", path); goto done; }
    rof = (int32_t *)malloc(cap * sizeof *rof);
    if (rof == NULL) goto done;
    for (n = 0; n < cap; n++) rof[n] = -1;
    n = 0;
    while (fgets(line, sizeof line, fp) != NULL) {
        long chart = -1, region = -1;
        char *p = line;
        int c = 0;
        for (c = 0; *p; c++) {
            char *e = p;
            while (*e && *e != ',' && *e != '\r' && *e != '\n') e++;
            if (c == col_chart) chart = strtol(p, NULL, 10);
            if (c == col_region) region = strtol(p, NULL, 10);
            if (*e != ',') break;
            p = e + 1;
        }
        if (chart < 0 || chart >= INT32_MAX / 4) continue;
        while ((size_t)chart >= cap) {
            size_t nc = cap * 2, k = 0;
            int32_t *t = (int32_t *)realloc(rof, nc * sizeof *t);
            if (t == NULL) goto done;
            rof = t;
            for (k = cap; k < nc; k++) rof[k] = -1;
            cap = nc;
        }
        rof[chart] = (int32_t)region;
        if ((size_t)chart + 1 > n) n = (size_t)chart + 1;
    }
    *region_of = rof; rof = NULL;
    *nchart = n;
    rc = 0;
done:
    free(rof);
    fclose(fp);
    return rc;
}

typedef struct SfFaceRef { int32_t region; uint8_t kind; uint8_t pad[3]; size_t face; } SfFaceRef;

static int sf_ref_cmp(const void *x, const void *y)
{
    const SfFaceRef *a = (const SfFaceRef *)x, *b = (const SfFaceRef *)y;
    if (a->region != b->region) return a->region < b->region ? -1 : 1;
    if (a->kind != b->kind) return a->kind < b->kind ? -1 : 1;
    return (a->face > b->face) - (a->face < b->face);
}

static int sf_u64_cmp(const void *x, const void *y)
{
    const uint64_t a = *(const uint64_t *)x, b = *(const uint64_t *)y;
    return (a > b) - (a < b);
}

static size_t sf_find_u64(const uint64_t *a, size_t n, uint64_t key)
{
    size_t lo = 0, hi = n;
    while (lo < hi) { size_t mid = lo + (hi - lo) / 2; if (a[mid] < key) lo = mid + 1; else hi = mid; }
    return lo;
}

/* one region's faces as a SheetFuseRegion (malloc'd arrays in *buf) */
typedef struct SfGather { float *verts; double *uv; int32_t *faces, *chart; uint8_t *kind; uint64_t *keys; } SfGather;

static void sf_gather_free(SfGather *b) { free(b->verts); free(b->uv); free(b->faces); free(b->chart); free(b->kind); free(b->keys); memset(b, 0, sizeof *b); }

static int sf_gather(const SfMesh *mesh, const SfFaceRef *ref, size_t nref, int32_t region, SfGather *b,
                     SheetFuseRegion *r)
{
    size_t k = 0, nk = 0, nv = 0;
    memset(b, 0, sizeof *b);
    b->keys = (uint64_t *)malloc((3 * nref ? 3 * nref : 1) * sizeof *b->keys);
    b->faces = (int32_t *)malloc((nref ? nref : 1) * 3 * sizeof *b->faces);
    b->chart = (int32_t *)malloc((nref ? nref : 1) * sizeof *b->chart);
    b->kind = (uint8_t *)malloc(nref ? nref : 1);
    if (b->keys == NULL || b->faces == NULL || b->chart == NULL || b->kind == NULL) return -1;
    for (k = 0; k < nref; k++) {
        const MeshBinData *m = &mesh[ref[k].kind].m;
        int q = 0;
        for (q = 0; q < 3; q++)
            b->keys[nk++] = ((uint64_t)ref[k].kind << 56) | (uint64_t)(uint32_t)m->faces[3 * ref[k].face + (size_t)q];
    }
    qsort(b->keys, nk, sizeof *b->keys, sf_u64_cmp);
    for (k = 0; k < nk; k++) if (k == 0 || b->keys[k] != b->keys[k - 1]) b->keys[nv++] = b->keys[k];
    b->verts = (float *)malloc((nv ? nv : 1) * 3 * sizeof *b->verts);
    b->uv = (double *)malloc((nv ? nv : 1) * 2 * sizeof *b->uv);
    if (b->verts == NULL || b->uv == NULL) return -1;
    for (k = 0; k < nv; k++) {
        const int kind = (int)(b->keys[k] >> 56);
        const size_t w = (size_t)(b->keys[k] & 0xffffffffu);
        const MeshBinData *m = &mesh[kind].m;
        memcpy(&b->verts[3 * k], &m->verts[3 * w], 3 * sizeof *b->verts);
        b->uv[2 * k] = MeshBin_uv(m, 2 * w); b->uv[2 * k + 1] = MeshBin_uv(m, 2 * w + 1);
    }
    for (k = 0; k < nref; k++) {
        const MeshBinData *m = &mesh[ref[k].kind].m;
        int q = 0;
        for (q = 0; q < 3; q++) {
            const uint64_t key = ((uint64_t)ref[k].kind << 56) | (uint64_t)(uint32_t)m->faces[3 * ref[k].face + (size_t)q];
            b->faces[3 * k + (size_t)q] = (int32_t)sf_find_u64(b->keys, nv, key);
        }
        b->chart[k] = mesh[ref[k].kind].vchart[(size_t)m->faces[3 * ref[k].face]];
        b->kind[k] = ref[k].kind;
    }
    r->nv = nv; r->nf = nref; r->verts = b->verts; r->uv = b->uv; r->faces = b->faces;
    r->face_chart = b->chart; r->face_kind = b->kind; r->id = region;
    return 0;
}

static int sf_dcmp_desc(const void *x, const void *y)
{
    const double a = *(const double *)x, b = *(const double *)y;
    return (a < b) - (a > b);
}

typedef struct SfOrder { size_t faces; int32_t region; } SfOrder;
static int sf_order_cmp(const void *x, const void *y)
{
    const SfOrder *a = (const SfOrder *)x, *b = (const SfOrder *)y;
    if (a->faces != b->faces) return a->faces > b->faces ? -1 : 1;
    return (a->region > b->region) - (a->region < b->region);
}

static void sf_raster_add(SheetFuseRaster *t, const SheetFuseRaster *s)
{
    t->covered += s->covered; t->stacked += s->stacked; t->crack_px += s->crack_px; t->holes += s->holes; t->hole_px += s->hole_px;
    t->moths += s->moths; t->moth_px += s->moth_px; t->cells += s->cells; t->distorted += s->distorted;
    t->data_cells += s->data_cells; t->data_distorted += s->data_distorted;
}

static void sf_raster_json(FILE *fp, const char *name, const SheetFuseRaster *m, int last)
{
    fprintf(fp, "  \"%s\": {\"covered_px\": %zu, \"stacked_px\": %zu, \"crack_px\": %zu, \"holes\": %zu, \"hole_px\": %zu, \"moths\": %zu, "
            "\"moth_px\": %zu, \"cells\": %zu, \"distorted\": %zu, \"distorted_share\": %.6f, \"data_cells\": %zu, "
            "\"data_distorted\": %zu, \"data_distorted_share\": %.6f}%s\n", name, m->covered, m->stacked, m->crack_px, m->holes,
            m->hole_px, m->moths, m->moth_px, m->cells, m->distorted,
            m->cells ? (double)m->distorted / (double)m->cells : 0.0, m->data_cells, m->data_distorted,
            m->data_cells ? (double)m->data_distorted / (double)m->data_cells : 0.0, last ? "" : ",");
}

typedef struct SfSlot { double h, w, umin, vmin; int32_t region; } SfSlot;
static int sf_slot_cmp(const void *x, const void *y)
{
    const SfSlot *a = (const SfSlot *)x, *b = (const SfSlot *)y;
    if (a->h != b->h) return a->h > b->h ? -1 : 1;
    return (a->region > b->region) - (a->region < b->region);
}

/* A window's regions (--box) packed onto a compact canvas for viewing: every region's input patchwork and its fused
 * surface share one translation (shelves by height, SF_PACK_ROW_PX wide, SF_PACK_GAP_PX apart).  The input is written
 * beside the fused mesh as stage6_patch.vmesh (+ _region.i32, _attr.u8: 1 source, 2 growth, 3 the grow-join's fill), so
 * both render on the same canvas.  0 on success. */
#define SF_PACK_ROW_PX 8192.0
#define SF_PACK_GAP_PX 64.0
static int sf_pack_window(const SfMesh *mesh, const SfFaceRef *ref, const size_t *rfirst, const uint8_t *sel, size_t nreg,
                          SheetFuseOut *outs, const int32_t *group, const SheetFuseMotion *motion, const char *out_dir)
{
    SfSlot *slot = (SfSlot *)malloc((nreg ? nreg : 1) * sizeof *slot);
    double *tx = (double *)calloc(nreg ? 2 * nreg : 2, sizeof *tx), *box = (double *)malloc((nreg ? nreg : 1) * 4 * sizeof *box);
    size_t ns = 0, k = 0, tnv = 0, tnf = 0, at = 0;
    double x = 0.0, y = 0.0, rowh = 0.0, rw = SF_PACK_ROW_PX;
    int rc = -1;
    char path[4096];
    Arena_T arena = NULL;
    MeshBinStream_T ws = NULL;
    int32_t *vreg = NULL;
    uint8_t *vat = NULL;
    if (slot == NULL || tx == NULL || box == NULL) goto out;
    for (k = 0; k < nreg; k++) { box[4 * k] = box[4 * k + 1] = INFINITY; box[4 * k + 2] = box[4 * k + 3] = -INFINITY; }
    for (k = 0; k < nreg; k++) {   /* each piece's box: its members' input carried into its frame, and its output */
        SfGather b;
        SheetFuseRegion r;
        const size_t g = group != NULL ? (size_t)group[k] : k;
        size_t v = 0;
        if (!sel[k]) continue;
        if (sf_gather(mesh, ref + rfirst[k + 1], rfirst[k + 2] - rfirst[k + 1], (int32_t)k, &b, &r) != 0) { sf_gather_free(&b); goto out; }
        for (v = 0; v < r.nv; v++) {
            double u = r.uv[2 * v], w = r.uv[2 * v + 1];
            if (motion != NULL) SheetFuseMotion_apply(&motion[k], r.uv[2 * v], r.uv[2 * v + 1], &u, &w);
            box[4 * g] = fmin(box[4 * g], u); box[4 * g + 2] = fmax(box[4 * g + 2], u);
            box[4 * g + 1] = fmin(box[4 * g + 1], w); box[4 * g + 3] = fmax(box[4 * g + 3], w);
        }
        tnv += r.nv; tnf += r.nf;
        sf_gather_free(&b);
    }
    for (k = 0; k < nreg; k++) {
        size_t v = 0;
        for (v = 0; v < outs[k].nv; v++) {
            box[4 * k] = fmin(box[4 * k], outs[k].uv[2 * v]); box[4 * k + 2] = fmax(box[4 * k + 2], outs[k].uv[2 * v]);
            box[4 * k + 1] = fmin(box[4 * k + 1], outs[k].uv[2 * v + 1]); box[4 * k + 3] = fmax(box[4 * k + 3], outs[k].uv[2 * v + 1]);
        }
        if (!(box[4 * k + 2] >= box[4 * k])) continue;
        slot[ns].h = box[4 * k + 3] - box[4 * k + 1]; slot[ns].w = box[4 * k + 2] - box[4 * k];
        slot[ns].umin = box[4 * k]; slot[ns].vmin = box[4 * k + 1]; slot[ns].region = (int32_t)k;
        if (slot[ns].w + SF_PACK_GAP_PX > rw) rw = slot[ns].w + SF_PACK_GAP_PX;
        ns++;
    }
    qsort(slot, ns, sizeof *slot, sf_slot_cmp);
    for (k = 0; k < ns; k++) {
        const size_t r = (size_t)slot[k].region;
        size_t v = 0;
        if (x > 0.0 && x + slot[k].w > rw) { x = 0.0; y += rowh + SF_PACK_GAP_PX; rowh = 0.0; }
        tx[2 * r] = x + SF_PACK_GAP_PX - slot[k].umin; tx[2 * r + 1] = y + SF_PACK_GAP_PX - slot[k].vmin;
        x += slot[k].w + SF_PACK_GAP_PX;
        if (slot[k].h > rowh) rowh = slot[k].h;
        for (v = 0; v < outs[r].nv; v++) { outs[r].uv[2 * v] += tx[2 * r]; outs[r].uv[2 * v + 1] += tx[2 * r + 1]; }
    }
    fprintf(stderr, "[sheet_fuse] window canvas: %zu pieces on %.0f x %.0f px\n", ns, rw + SF_PACK_GAP_PX, y + rowh + 2 * SF_PACK_GAP_PX);
    arena = Arena_new();
    snprintf(path, sizeof path, "%s/stage6_patch.vmesh", out_dir);
    if (arena == NULL || MeshBin_stream_open_uv64(arena, path, tnv, tnf, &ws) != 0) goto out;
    vreg = (int32_t *)malloc((tnv ? tnv : 1) * sizeof *vreg);
    vat = (uint8_t *)malloc(tnv ? tnv : 1);
    if (vreg == NULL || vat == NULL) goto out;
    for (k = 0; k < nreg; k++) {
        SfGather b;
        SheetFuseRegion r;
        MeshBinData chunk;
        const size_t g = group != NULL ? (size_t)group[k] : k;
        size_t v = 0, f = 0;
        if (!sel[k]) continue;
        if (sf_gather(mesh, ref + rfirst[k + 1], rfirst[k + 2] - rfirst[k + 1], (int32_t)k, &b, &r) != 0) { sf_gather_free(&b); goto out; }
        for (v = 0; v < r.nv; v++) {
            double u = b.uv[2 * v], w = b.uv[2 * v + 1];
            if (motion != NULL) SheetFuseMotion_apply(&motion[k], b.uv[2 * v], b.uv[2 * v + 1], &u, &w);
            b.uv[2 * v] = u + tx[2 * g]; b.uv[2 * v + 1] = w + tx[2 * g + 1];
            vreg[at + v] = (int32_t)g; vat[at + v] = 3;
        }
        for (f = 0; f < r.nf; f++) {
            const uint8_t a = r.face_kind[f] == SHEET_FUSE_SOURCE ? 1 : r.face_kind[f] == SHEET_FUSE_GROWTH ? 2 : 3;
            int q = 0;
            for (q = 0; q < 3; q++) { uint8_t *t = &vat[at + (size_t)r.faces[3 * f + (size_t)q]]; if (a < *t) *t = a; }
        }
        memset(&chunk, 0, sizeof chunk);
        chunk.verts = b.verts; chunk.uv64 = b.uv; chunk.faces = b.faces; chunk.nv = r.nv; chunk.nf = r.nf;
        if (r.nv > 0 && MeshBin_stream_append(ws, &chunk) != 0) { sf_gather_free(&b); goto out; }
        at += r.nv;
        sf_gather_free(&b);
    }
    if (MeshBin_stream_close(&ws, at == tnv) != 0 || at != tnv) goto out;
    snprintf(path, sizeof path, "%s/stage6_patch_region.i32", out_dir);
    if (sf_write_file(path, vreg, tnv * sizeof *vreg) != 0) goto out;
    snprintf(path, sizeof path, "%s/stage6_patch_attr.u8", out_dir);
    if (sf_write_file(path, vat, tnv) != 0) goto out;
    fprintf(stderr, "[sheet_fuse] wrote stage6_patch.vmesh (the window's input): %zu vertices, %zu faces\n", tnv, tnf);
    rc = 0;
out:
    if (ws != NULL) MeshBin_stream_close(&ws, 0);
    if (arena != NULL) Arena_dispose(&arena);
    free(slot); free(tx); free(box); free(vreg); free(vat);
    return rc;
}

/* a merged group's members' input faces as one region in the root's frame (malloc'd arrays in *b) */
static int sf_gather_group(const SfMesh *mesh, const SfFaceRef *ref, const size_t *rfirst, const int32_t *members,
                           size_t nm, const SheetFuseMotion *motion, int32_t root, SfGather *b, SheetFuseRegion *r)
{
    size_t m = 0, tnv = 0, tnf = 0, av = 0, af = 0;
    memset(b, 0, sizeof *b);
    for (m = 0; m < nm; m++) tnf += rfirst[(size_t)members[m] + 2] - rfirst[(size_t)members[m] + 1];
    b->faces = (int32_t *)malloc((tnf ? tnf : 1) * 3 * sizeof *b->faces);
    b->chart = (int32_t *)malloc((tnf ? tnf : 1) * sizeof *b->chart);
    b->kind = (uint8_t *)malloc(tnf ? tnf : 1);
    if (b->faces == NULL || b->chart == NULL || b->kind == NULL) return -1;
    for (m = 0; m < nm; m++) {
        SfGather g;
        SheetFuseRegion one;
        const size_t k = (size_t)members[m];
        size_t v = 0, f = 0;
        float *nv = NULL;
        double *nuv = NULL;
        if (sf_gather(mesh, ref + rfirst[k + 1], rfirst[k + 2] - rfirst[k + 1], (int32_t)k, &g, &one) != 0) { sf_gather_free(&g); return -1; }
        nv = (float *)realloc(b->verts, (tnv + one.nv ? tnv + one.nv : 1) * 3 * sizeof *nv);
        if (nv == NULL) { sf_gather_free(&g); return -1; }
        b->verts = nv;
        nuv = (double *)realloc(b->uv, (tnv + one.nv ? tnv + one.nv : 1) * 2 * sizeof *nuv);
        if (nuv == NULL) { sf_gather_free(&g); return -1; }
        b->uv = nuv;
        memcpy(b->verts + 3 * tnv, one.verts, one.nv * 3 * sizeof *b->verts);
        for (v = 0; v < one.nv; v++)
            SheetFuseMotion_apply(&motion[k], one.uv[2 * v], one.uv[2 * v + 1], &b->uv[2 * (tnv + v)], &b->uv[2 * (tnv + v) + 1]);
        for (f = 0; f < one.nf; f++) {
            int q = 0;
            for (q = 0; q < 3; q++) b->faces[3 * (af + f) + (size_t)q] = (int32_t)(tnv + (size_t)one.faces[3 * f + (size_t)q]);
            b->chart[af + f] = one.face_chart[f]; b->kind[af + f] = one.face_kind[f];
        }
        tnv += one.nv; af += one.nf; av += one.nv;
        sf_gather_free(&g);
    }
    r->nv = tnv; r->nf = af; r->verts = b->verts; r->uv = b->uv; r->faces = b->faces;
    r->face_chart = b->chart; r->face_kind = b->kind; r->id = root;
    (void)av;
    return 0;
}

static int sf_run(const char *dir, const char *out_dir, const double *box, int join, const char *cert_path,
                  const char *only, int use_guard, int label_charts)
{
    SfMesh mesh[SHEET_FUSE_KINDS];
    int32_t *region_of = NULL;
    size_t nchart = 0, nref = 0, k = 0, nreg = 0, kind = 0, nfree = 0;
    SfFaceRef *ref = NULL;
    size_t *rfirst = NULL, nsel = 0;
    double gbox[6];
    const double *gb = box;
    uint8_t *sel = NULL;
    SfOrder *order = NULL;
    SheetFuseOut *outs = NULL;
    SheetFuseStats *stats = NULL;
    SheetFuseGuard *guard = NULL;
    SfGather freeb;
    SheetFuseSkin *skins = NULL;
    SheetFuseRaster *before1 = NULL;   /* each region's patchwork as delivered (pass 1), for the totals */
    double *area1 = NULL;              /* ... and its 3-D area */
    int32_t *group = NULL;
    SheetFuseMotion *motion = NULL;
    SheetFuseEdge *edges = NULL;
    size_t nedges = 0;
    SheetFuseJoinStats jst;
    double t0 = ves_clock_sec(), tl = 0.0;
    int rc = 1;
    char path[4096];
    memset(mesh, 0, sizeof mesh);
    memset(&freeb, 0, sizeof freeb);
    ves_mkdir(out_dir);
    for (kind = 0; kind < SHEET_FUSE_KINDS; kind++) if (sf_load_mesh(dir, (int)kind, &mesh[kind]) != 0) goto done;
    if (sf_region_pack(dir, &region_of, &nchart) != 0) goto done;
    fprintf(stderr, "[sheet_fuse] region_pack: %zu charts (%.1f s)\n", nchart, ves_clock_sec() - t0);
    /* the regions: their count, and the selection (every region; with --box the regions whose source faces' centroid
     * lies inside) -- before any per-face array, so a window holds references to its own faces only */
    for (kind = 0; kind < SHEET_FUSE_KINDS; kind++) {
        const SfMesh *s = &mesh[kind];
        size_t f = 0;
        if (!s->present) continue;
        for (f = 0; f < s->m.nf; f++) {
            const int32_t c = s->vchart[(size_t)s->m.faces[3 * f]];
            const int32_t r = (c >= 0 && (size_t)c < nchart) ? region_of[c] : -1;
            if (r >= 0 && (size_t)r + 1 > nreg) nreg = (size_t)r + 1;
        }
    }
    sel = (uint8_t *)calloc(nreg ? nreg : 1, 1);
    if (sel == NULL) goto done;
    {
        double *sum = (double *)calloc((nreg ? nreg : 1) * 4, sizeof *sum);
        const SfMesh *s = &mesh[SHEET_FUSE_SOURCE];
        size_t f = 0;
        if (sum == NULL) goto done;
        for (f = 0; f < s->m.nf; f++) {
            const int32_t c = s->vchart[(size_t)s->m.faces[3 * f]];
            const int32_t r = (c >= 0 && (size_t)c < nchart) ? region_of[c] : -1;
            const float *q = &s->m.verts[3 * (size_t)s->m.faces[3 * f]];
            double *t = NULL;
            if (r < 0) continue;
            t = &sum[4 * (size_t)r];
            t[0] += q[0]; t[1] += q[1]; t[2] += q[2]; t[3] += 1.0;
        }
        for (k = 0; k < nreg; k++) {
            const double *t = &sum[4 * k];
            if (only != NULL) {   /* --regions id,id,...: those regions alone */
                const char *p = only;
                int hit = 0;
                while (*p && !hit) {
                    char *e = NULL;
                    const long id = strtol(p, &e, 10);
                    if (e == p) break;
                    hit = id == (long)k;
                    p = *e == ',' ? e + 1 : e;
                }
                if (!hit) continue;
            } else if (box != NULL) {
                double c[3];
                int d = 0, in = t[3] > 0;
                for (d = 0; d < 3 && in; d++) { c[d] = t[d] / t[3]; in = c[d] >= box[2 * d] && c[d] < box[2 * d + 1]; }
                if (!in) continue;
            }
            sel[k] = 1;
        }
        free(sum);
    }
    /* every selected face's region (its first vertex's chart); the faces of no region only without --box */
    for (kind = 0; kind < SHEET_FUSE_KINDS; kind++) {
        const SfMesh *s = &mesh[kind];
        size_t f = 0;
        if (!s->present) continue;
        for (f = 0; f < s->m.nf; f++) {
            const int32_t c = s->vchart[(size_t)s->m.faces[3 * f]];
            const int32_t r = (c >= 0 && (size_t)c < nchart) ? region_of[c] : -1;
            nref += r >= 0 ? sel[r] : box == NULL;
        }
    }
    ref = (SfFaceRef *)malloc((nref ? nref : 1) * sizeof *ref);
    if (ref == NULL) goto done;
    nref = 0;
    for (kind = 0; kind < SHEET_FUSE_KINDS; kind++) {
        const SfMesh *s = &mesh[kind];
        size_t f = 0;
        if (!s->present) continue;
        for (f = 0; f < s->m.nf; f++) {
            const int32_t c = s->vchart[(size_t)s->m.faces[3 * f]];
            const int32_t r = (c >= 0 && (size_t)c < nchart) ? region_of[c] : -1;
            SfFaceRef *x = NULL;
            if (r >= 0 ? !sel[r] : box != NULL) continue;
            x = &ref[nref++];
            memset(x, 0, sizeof *x);
            x->region = r; x->kind = (uint8_t)kind; x->face = f;
        }
    }
    qsort(ref, nref, sizeof *ref, sf_ref_cmp);
    rfirst = (size_t *)calloc(nreg + 2, sizeof *rfirst);   /* rfirst[r + 1]: region r's faces; region -1 first */
    if (rfirst == NULL) goto done;
    for (k = 0; k < nref; k++) rfirst[(size_t)(ref[k].region + 1) + 1]++;
    for (k = 1; k < nreg + 2; k++) rfirst[k] += rfirst[k - 1];
    nfree = rfirst[1];
    for (k = 0; k < nreg; k++) {
        if (sel[k] && rfirst[k + 2] == rfirst[k + 1]) sel[k] = 0;   /* a region with no face */
        nsel += sel[k];
    }
    fprintf(stderr, "[sheet_fuse] %zu faces in %zu of %zu regions, %zu of no region (%.1f s)\n", nref - nfree, nsel, nreg,
            nfree, ves_clock_sec() - t0);
    if (box != NULL)
        fprintf(stderr, "[sheet_fuse] window z %.0f..%.0f y %.0f..%.0f x %.0f..%.0f: %zu of %zu regions\n", box[0], box[1],
                box[2], box[3], box[4], box[5], nsel, nreg);
    /* the guard: every vertex's papyrus with its region (a window: near the window; --regions: near those regions) */
    tl = ves_clock_sec();
    if (only != NULL) {
        double lo[3] = { 1e30, 1e30, 1e30 }, hi[3] = { -1e30, -1e30, -1e30 };
        int d = 0;
        for (k = rfirst[1]; k < nref; k++) {
            const MeshBinData *m = &mesh[ref[k].kind].m;
            int q = 0;
            for (q = 0; q < 3; q++) {
                const float *p = &m->verts[3 * (size_t)m->faces[3 * ref[k].face + (size_t)q]];
                for (d = 0; d < 3; d++) { if (p[d] < lo[d]) lo[d] = p[d]; if (p[d] > hi[d]) hi[d] = p[d]; }
            }
        }
        for (d = 0; d < 3; d++) { gbox[2 * d] = lo[d]; gbox[2 * d + 1] = hi[d] + 1.0; }
        gb = gbox;
        fprintf(stderr, "[sheet_fuse] --regions: guard box z %.0f..%.0f y %.0f..%.0f x %.0f..%.0f\n", gbox[0], gbox[1],
                gbox[2], gbox[3], gbox[4], gbox[5]);
    }
    if (use_guard) {   /* --no-guard: none built (every enclosed hole is filled, the close-up's way) */
        size_t nv = 0, at = 0;
        float *pts = NULL;
        int32_t *reg = NULL;
        for (kind = 0; kind < SHEET_FUSE_KINDS; kind++) {
            const SfMesh *s = &mesh[kind];
            if (!s->present) continue;
            for (k = 0; k < s->m.nv; k++) {
                const float *p = &s->m.verts[3 * k];
                nv += gb == NULL || !(p[0] < gb[0] - 64 || p[0] >= gb[1] + 64 || p[1] < gb[2] - 64 ||
                                      p[1] >= gb[3] + 64 || p[2] < gb[4] - 64 || p[2] >= gb[5] + 64);
            }
        }
        pts = (float *)malloc((nv ? nv : 1) * 3 * sizeof *pts);
        reg = (int32_t *)malloc((nv ? nv : 1) * sizeof *reg);
        if (pts == NULL || reg == NULL) { free(pts); free(reg); goto done; }
        for (kind = 0; kind < SHEET_FUSE_KINDS; kind++) {
            const SfMesh *s = &mesh[kind];
            if (!s->present) continue;
            for (k = 0; k < s->m.nv; k++) {
                const int32_t c = s->vchart[k];
                const float *p = &s->m.verts[3 * k];
                if (gb != NULL && (p[0] < gb[0] - 64 || p[0] >= gb[1] + 64 || p[1] < gb[2] - 64 || p[1] >= gb[3] + 64 ||
                                   p[2] < gb[4] - 64 || p[2] >= gb[5] + 64)) continue;
                memcpy(pts + 3 * at, p, 3 * sizeof *pts);
                reg[at] = (c >= 0 && (size_t)c < nchart) ? region_of[c] : -1;
                at++;
            }
        }
        if (SheetFuseGuard_build(pts, reg, at, SHEET_FUSE_GUARD_CELL_VOX, &guard) != 0) { free(pts); free(reg); goto done; }
        free(pts); free(reg);
    }
    fprintf(stderr, "[sheet_fuse] guard built in %.1f s\n", ves_clock_sec() - tl);
    /* fuse: the largest regions first, each on every thread; the rest a region a thread */
    order = (SfOrder *)malloc((nreg ? nreg : 1) * sizeof *order);
    outs = (SheetFuseOut *)calloc(nreg ? nreg : 1, sizeof *outs);
    stats = (SheetFuseStats *)calloc(nreg ? nreg : 1, sizeof *stats);
    if (order == NULL || outs == NULL || stats == NULL) goto done;
    memset(&jst, 0, sizeof jst);
    if (join) {
        skins = (SheetFuseSkin *)calloc(nreg ? nreg : 1, sizeof *skins);
        if (skins == NULL) goto done;
    }
    for (k = 0; k < nreg; k++) { order[k].faces = sel[k] ? rfirst[k + 2] - rfirst[k + 1] : 0; order[k].region = (int32_t)k; }
    qsort(order, nreg, sizeof *order, sf_order_cmp);   /* unselected regions (0 faces) last: never fused */
    tl = ves_clock_sec();
    {
        size_t nbig = 0, done_n = 0;
        int failed = 0;
        long lk = 0;
        while (nbig < nsel && order[nbig].faces > SHEET_FUSE_BIG_FACES) nbig++;
        for (k = 0; k < nbig && !failed; k++) {
            const int32_t r = order[k].region;
            SfGather b;
            SheetFuseRegion reg;
            if (sf_gather(mesh, ref + rfirst[(size_t)r + 1], order[k].faces, r, &b, &reg) != 0 ||
                SheetFuse_region(&reg, use_guard ? guard : NULL, 1, &outs[r], &stats[r], skins != NULL ? &skins[r] : NULL) != 0) failed = 1;
            sf_gather_free(&b);
            done_n++;
            fprintf(stderr, "[sheet_fuse] region %d: %zu faces -> %zu (%zu kept), holes %zu -> %zu, moths %zu -> %zu, "
                    "flattened %d, %.1f s\n", r, stats[r].faces_in, stats[r].out_nf, stats[r].kept_faces,
                    stats[r].before.holes, stats[r].after.holes, stats[r].before.moths, stats[r].after.moths,
                    stats[r].flattened, stats[r].seconds);
            fprintf(stderr, "[progress] sheet_fuse regions: %zu/%zu (%.1f%%), %.0f s\n[orch] progress %zu/%zu\n", done_n, nsel,
                    100.0 * (double)done_n / (double)(nsel ? nsel : 1), ves_clock_sec() - tl, done_n, nsel);
        }
        if (failed) { fprintf(stderr, "ERROR: a large region failed (no memory)\n"); goto done; }
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
        for (lk = (long)nbig; lk < (long)nsel; lk++) {
            const int32_t r = order[lk].region;
            SfGather b;
            SheetFuseRegion reg;
            int bad = 0;
            if (failed) continue;
            bad = sf_gather(mesh, ref + rfirst[(size_t)r + 1], order[lk].faces, r, &b, &reg) != 0 ||
                  SheetFuse_region(&reg, use_guard ? guard : NULL, 1, &outs[r], &stats[r], skins != NULL ? &skins[r] : NULL) != 0;
            sf_gather_free(&b);
#ifdef _OPENMP
#pragma omp critical(sheet_fuse_progress)
#endif
            {
                if (bad) failed = 1;
                done_n++;
                if (done_n % 500 == 0 || done_n == nsel)
                    fprintf(stderr, "[progress] sheet_fuse regions: %zu/%zu (%.1f%%), %.0f s\n[orch] progress %zu/%zu\n",
                            done_n, nsel, 100.0 * (double)done_n / (double)(nsel ? nsel : 1), ves_clock_sec() - tl,
                            done_n, nsel);
            }
        }
        if (failed) { fprintf(stderr, "ERROR: a region failed (no memory)\n"); goto done; }
    }
    fprintf(stderr, "[sheet_fuse] %zu regions fused in %.1f s\n", nsel, ves_clock_sec() - tl);
    before1 = (SheetFuseRaster *)calloc(nreg ? nreg : 1, sizeof *before1);
    group = (int32_t *)malloc((nreg ? nreg : 1) * sizeof *group);
    motion = (SheetFuseMotion *)malloc((nreg ? nreg : 1) * sizeof *motion);
    if (before1 == NULL || group == NULL || motion == NULL) goto done;
    area1 = (double *)malloc((nreg ? nreg : 1) * sizeof *area1);
    if (area1 == NULL) goto done;
    for (k = 0; k < nreg; k++) {
        before1[k] = stats[k].before; area1[k] = stats[k].area_in;
        group[k] = (int32_t)k; SheetFuseMotion_identity(&motion[k]);
    }
    if (join) {   /* placement: regions of one sheet joined by their 3-D contact, then each group fused as one */
        SheetFuseCert cert;
        int32_t *ids = (int32_t *)malloc((nreg ? nreg : 1) * sizeof *ids), *rindex = (int32_t *)malloc((nreg ? nreg : 1) * sizeof *rindex);
        double *area = (double *)malloc((nreg ? nreg : 1) * sizeof *area);
        int32_t *gfirst = NULL, *glist = NULL;
        FILE *fj = NULL;
        size_t e = 0, ngroups = 0, done_g = 0;
        tl = ves_clock_sec();
        memset(&cert, 0, sizeof cert);
        if (ids == NULL || rindex == NULL || area == NULL) { free(ids); free(rindex); free(area); goto done; }
        for (k = 0; k < nreg; k++) { ids[k] = (int32_t)k; rindex[k] = (int32_t)k; area[k] = stats[k].area_in; }
        if (SheetFuseCert_load(cert_path, 3, &cert) != 0) { free(ids); free(rindex); free(area); goto done; }
        fprintf(stderr, "[sheet_fuse] placement: certificate %s: %zu pairs\n", cert_path ? cert_path : "(none)", cert.n);
        if (SheetFuseJoin_edges(skins, ids, nreg, &edges, &nedges, &jst) != 0 ||
            SheetFuseJoin_merge(ids, nreg, area, skins, edges, nedges, &cert, region_of, nchart, rindex, nreg, group, motion, &jst) != 0) {
            SheetFuseCert_free(&cert); free(ids); free(rindex); free(area); goto done;
        }
        SheetFuseCert_free(&cert); free(ids); free(rindex); free(area);
        fprintf(stderr, "[sheet_fuse] placement: %zu skin nodes, %zu contacts, %zu region pairs: joined %zu, few %zu, short %zu, "
                        "rms %zu, mirror %zu, opposite faces %zu, certified layers %zu, stacked %zu, loops closed %zu, loops open %zu; "
                        "%zu groups of %zu regions (largest %zu); %.1f s\n", jst.nodes, jst.contacts, jst.pairs,
                jst.verdict[SHEET_FUSE_JOIN_JOINED], jst.verdict[SHEET_FUSE_JOIN_FEW], jst.verdict[SHEET_FUSE_JOIN_SHORT],
                jst.verdict[SHEET_FUSE_JOIN_RMS], jst.verdict[SHEET_FUSE_JOIN_MIRROR], jst.verdict[SHEET_FUSE_JOIN_FACES],
                jst.verdict[SHEET_FUSE_JOIN_CERTIFIED], jst.verdict[SHEET_FUSE_JOIN_STACKED], jst.verdict[SHEET_FUSE_JOIN_LOOP_OK],
                jst.verdict[SHEET_FUSE_JOIN_LOOP_BAD], jst.groups, jst.grouped_regions, jst.largest_group, jst.seconds);
        snprintf(path, sizeof path, "%s/fuse_joins.csv", out_dir);
        fj = fopen(path, "wb");
        if (fj == NULL) goto done;
        fprintf(fj, "a,b,contacts,kept,opposite,extent,rms,rms_mirror,loop_px,landed,stacked,verdict,c,s,tx,ty,group_a,group_b\n");
        for (e = 0; e < nedges; e++)
            fprintf(fj, "%d,%d,%zu,%zu,%zu,%.2f,%.4f,%.4f,%.3f,%zu,%zu,%s,%.9f,%.9f,%.4f,%.4f,%d,%d\n", edges[e].a, edges[e].b,
                    edges[e].contacts, edges[e].kept, edges[e].opposite, edges[e].extent, edges[e].rms, edges[e].rms_mirror,
                    edges[e].loop_px, edges[e].landed, edges[e].stacked, SheetFuseJoin_verdict_name[edges[e].verdict],
                    edges[e].m.c, edges[e].m.s, edges[e].m.tx,
                    edges[e].m.ty, group[edges[e].a], group[edges[e].b]);
        fclose(fj);
        for (k = 0; k < nreg; k++) SheetFuseSkin_free(&skins[k]);
        /* each group of two or more: its members' input in the root's frame, fused as one (the guard: one self) */
        SheetFuseGuard_set_groups(guard, group, nreg);
        gfirst = (int32_t *)calloc(nreg + 1, sizeof *gfirst);
        glist = (int32_t *)malloc((nreg ? nreg : 1) * sizeof *glist);
        if (gfirst == NULL || glist == NULL) { free(gfirst); free(glist); goto done; }
        for (k = 0; k < nreg; k++) if (sel[k]) gfirst[group[k] + 1]++;
        for (k = 1; k <= nreg; k++) gfirst[k] += gfirst[k - 1];
        {
            int32_t *at = (int32_t *)malloc((nreg + 1) * sizeof *at);
            if (at == NULL) { free(gfirst); free(glist); goto done; }
            memcpy(at, gfirst, (nreg + 1) * sizeof *at);
            for (k = 0; k < nreg; k++) if (sel[k]) glist[at[group[k]]++] = (int32_t)k;
            free(at);
        }
        for (k = 0; k < nreg; k++) ngroups += gfirst[k + 1] - gfirst[k] >= 2;
        for (k = 0; k < nreg; k++) {   /* the largest groups first, one at a time on every thread */
            SfGather b;
            SheetFuseRegion reg;
            SheetFuseOut go;
            SheetFuseStats gs;
            const size_t nm = (size_t)(gfirst[k + 1] - gfirst[k]);
            size_t m = 0;
            if (nm < 2) continue;
            memset(&go, 0, sizeof go);
            if (sf_gather_group(mesh, ref, rfirst, glist + gfirst[k], nm, motion, (int32_t)k, &b, &reg) != 0 ||
                SheetFuse_region(&reg, use_guard ? guard : NULL, 1, &go, &gs, NULL) != 0) {
                sf_gather_free(&b); SheetFuseOut_free(&go); free(gfirst); free(glist); goto done;
            }
            sf_gather_free(&b);
            for (m = 0; m < nm; m++) {        /* the members' pass-1 results give way to the group's */
                const size_t q = (size_t)glist[gfirst[k] + (int32_t)m];
                SheetFuseOut_free(&outs[q]);
                if (q != k) memset(&stats[q], 0, sizeof stats[q]);
            }
            outs[k] = go; stats[k] = gs;
            done_g++;
            if (done_g % 100 == 0 || done_g == ngroups)
                fprintf(stderr, "[progress] sheet_fuse groups: %zu/%zu, %.0f s\n[orch] progress %zu/%zu\n", done_g, ngroups,
                        ves_clock_sec() - tl, done_g, ngroups);
        }
        free(gfirst); free(glist);
        fprintf(stderr, "[sheet_fuse] placement: %zu groups fused in %.1f s\n", ngroups, ves_clock_sec() - tl);
    }
    /* the faces of no region: carried as they were (region -1, KEPT) */
    {
        SheetFuseRegion fr;
        if (box != NULL) nfree = 0;                       /* a window writes its regions only */
        if (nfree > 0 && sf_gather(mesh, ref, nfree, -1, &freeb, &fr) != 0) goto done;
    }
    if (box != NULL && sf_pack_window(mesh, ref, rfirst, sel, nreg, outs, group, motion, out_dir) != 0) {
        fprintf(stderr, "ERROR: the window canvas / stage6_patch.vmesh failed\n");
        goto done;
    }
    if (label_charts) {   /* (the take-in's fused render) every fused vertex owned by a source chart */
        long left = 0, l = 0;
        for (k = 0; k < nreg; k++) {
            l = SheetFuseOut_label_charts(&outs[k]);
            if (l < 0) { fprintf(stderr, "ERROR: no memory labelling region %zu\n", k); goto done; }
            left += l;
        }
        fprintf(stderr, "[sheet_fuse] chart labels: %ld fused vertices left without a source chart\n", left);
    }
    /* write: regions in id order, then the faces of no region */
    tl = ves_clock_sec();
    {
        size_t tnv = 0, tnf = 0, at = 0, freenv = 0;
        Arena_T arena = Arena_new();
        MeshBinStream_T ws = NULL;
        int32_t *vreg = NULL, *vch = NULL;
        uint8_t *vat = NULL;
        for (k = 0; k < nreg; k++) { tnv += outs[k].nv; tnf += outs[k].nf; }
        if (nfree > 0) {
            /* sf_gather left the unique vertices in freeb.verts; count them by the faces' largest index */
            size_t q = 0;
            for (q = 0; q < 3 * nfree; q++) if ((size_t)freeb.faces[q] + 1 > freenv) freenv = (size_t)freeb.faces[q] + 1;
            tnv += freenv; tnf += nfree;
        }
        snprintf(path, sizeof path, "%s/stage6_fused.vmesh", out_dir);
        if (arena == NULL || MeshBin_stream_open_uv64(arena, path, tnv, tnf, &ws) != 0) {
            fprintf(stderr, "ERROR: cannot open %s\n", path);
            if (arena) Arena_dispose(&arena);
            goto done;
        }
        vreg = (int32_t *)malloc((tnv ? tnv : 1) * sizeof *vreg);
        vch = (int32_t *)malloc((tnv ? tnv : 1) * sizeof *vch);
        vat = (uint8_t *)malloc(tnv ? tnv : 1);
        if (vreg == NULL || vch == NULL || vat == NULL) { free(vreg); free(vch); free(vat); MeshBin_stream_close(&ws, 0); Arena_dispose(&arena); goto done; }
        for (k = 0; k < nreg; k++) {
            MeshBinData chunk;
            size_t q = 0;
            if (outs[k].nv == 0) continue;
            memset(&chunk, 0, sizeof chunk);
            chunk.verts = outs[k].verts; chunk.uv64 = outs[k].uv; chunk.faces = outs[k].faces;
            chunk.nv = outs[k].nv; chunk.nf = outs[k].nf;
            if (MeshBin_stream_append(ws, &chunk) != 0) { fprintf(stderr, "ERROR: writing %s\n", path); break; }
            for (q = 0; q < outs[k].nv; q++) { vreg[at + q] = (int32_t)k; vch[at + q] = outs[k].chart[q]; vat[at + q] = outs[k].attr[q]; }
            at += outs[k].nv;
        }
        if (k == nreg && freenv > 0) {
            MeshBinData chunk;
            size_t q = 0;
            memset(&chunk, 0, sizeof chunk);
            chunk.verts = freeb.verts; chunk.uv64 = freeb.uv; chunk.faces = freeb.faces; chunk.nv = freenv; chunk.nf = nfree;
            if (MeshBin_stream_append(ws, &chunk) != 0) { fprintf(stderr, "ERROR: writing %s\n", path); k = 0; }
            for (q = 0; q < freenv; q++) { vreg[at + q] = -1; vch[at + q] = -1; vat[at + q] = SHEET_FUSE_ATTR_KEPT; }
            for (q = 0; q < nfree; q++) {
                int c = 0;
                for (c = 0; c < 3; c++) {
                    vch[at + (size_t)freeb.faces[3 * q + (size_t)c]] = freeb.chart[q];
                    vat[at + (size_t)freeb.faces[3 * q + (size_t)c]] = (uint8_t)(SHEET_FUSE_ATTR_KEPT + freeb.kind[q]);
                }
            }
            at += freenv;
        }
        if (MeshBin_stream_close(&ws, k == nreg && at == tnv) != 0 || k != nreg || at != tnv) {
            fprintf(stderr, "ERROR: %s not written (%zu of %zu vertices)\n", path, at, tnv);
            free(vreg); free(vch); free(vat); Arena_dispose(&arena); goto done;
        }
        Arena_dispose(&arena);
        snprintf(path, sizeof path, "%s/stage6_fused_region.i32", out_dir);
        if (sf_write_file(path, vreg, tnv * sizeof *vreg) != 0) { free(vreg); free(vch); free(vat); goto done; }
        snprintf(path, sizeof path, "%s/stage6_fused_chart.i32", out_dir);
        if (sf_write_file(path, vch, tnv * sizeof *vch) != 0) { free(vreg); free(vch); free(vat); goto done; }
        snprintf(path, sizeof path, "%s/stage6_fused_attr.u8", out_dir);
        if (sf_write_file(path, vat, tnv) != 0) { free(vreg); free(vch); free(vat); goto done; }
        free(vreg); free(vch); free(vat);
        fprintf(stderr, "[sheet_fuse] wrote stage6_fused.vmesh: %zu vertices, %zu faces (%.1f s)\n", tnv, tnf, ves_clock_sec() - tl);
    }
    /* the reports */
    {
        FILE *fp = NULL;
        SheetFuseRaster tb, ta;
        size_t t_in = 0, t_kept = 0, t_flat = 0, t_refused = 0, t_none = 0, t_holes_f = 0, t_holes_r = 0, t_guard = 0,
               t_guard_plane = 0, t_dedup = 0, t_apron = 0, t_blobs = 0, t_bridges = 0, t_torn = 0, t_fill = 0, t_data = 0;
        size_t t_br_nodes = 0, t_br_comp = 0, t_br_unsolved = 0, t_br_mixed = 0, t_br_disc = 0, t_br_over = 0,
               t_br_unflat = 0, t_contested = 0, t_br_layers = 0;   /* (v10) the crack bridge of record */
        size_t t_ut[6] = {0, 0, 0, 0, 0, 0};   /* (v13) laid plainly, turned nodes, clusters, solved, ringed, measured moved */
        size_t t_ut_stacked = 0;               /* (v13b) dropped over the region's other surface */
        size_t t_open[6] = { 0, 0, 0, 0, 0, 0 };
        size_t t_relaxed = 0, t_bays = 0;   /* (v12) thin plates staged after the membrane relaxation; bay candidates */   /* (v12 diagnosis) enclosed empty nodes left: contested, over a layer, layout, record */
        double a_in = 0.0, a_kept = 0.0, piece_largest[2] = { 0.0, 0.0 }, piece_top10[2] = { 0.0, 0.0 }, piece_top100[2] = { 0.0, 0.0 };
        size_t piece_n[2] = { 0, 0 };
        memset(&tb, 0, sizeof tb); memset(&ta, 0, sizeof ta);
        snprintf(path, sizeof path, "%s/fuse_regions.csv", out_dir);
        fp = fopen(path, "wb");
        if (fp == NULL) goto done;
        fprintf(fp, "region,faces_in,area_in,faces_gated,obs,nodes,data_nodes,fill_nodes,blobs,bridges,torn,apron_dropped,"
                    "dedup_dropped,guard_dropped,guard_on_plane,holes_found,holes_staged,holes_refused,holes_filled,holes_metric_refused,holes_polished,hole_nodes,kept_faces,"
                    "kept_area,out_nv,out_nf,flattened,flat_logs_p50,flat_logs_p99,resid_p50,resid_p90,"
                    "before_covered,before_stacked,before_crack_px,before_holes,before_hole_px,before_moths,before_moth_px,before_cells,"
                    "before_distorted,before_data_cells,before_data_distorted,"
                    "after_covered,after_stacked,after_crack_px,after_holes,after_hole_px,after_moths,after_moth_px,after_cells,"
                    "after_distorted,after_data_cells,after_data_distorted,seconds,bridge_nodes,bridge_components,"
                    "bridge_unsolved,bridge_mixed,bridge_discontinuous,bridge_overlapping,bridge_unflattened,contested_nodes,"
                    "bridge_over_layers,bridge_uv_laid,bridge_turned_nodes,untangle_clusters,untangle_solved,untangle_ringed,"
                    "untangle_measured,untangle_stacked\n");
        for (k = 0; k < nreg; k++) {
            const SheetFuseStats *s = &stats[k];
            if (s->faces_in == 0) continue;
            fprintf(fp, "%zu,%zu,%.1f,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%.1f,%zu,%zu,%d,%.4f,%.4f,"
                        "%.3f,%.3f,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,"
                        "%.2f,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu\n",
                    k, s->faces_in, s->area_in, s->faces_gated, s->obs, s->nodes, s->data_nodes, s->fill_nodes, s->blobs,
                    s->bridges, s->torn, s->apron_dropped, s->dedup_dropped, s->guard_dropped, s->guard_on_plane,
                    s->holes_found, s->holes_staged, s->holes_refused, s->holes_filled, s->holes_metric_refused,
                    s->holes_polished, s->hole_nodes, s->kept_faces, s->kept_area,
                    s->out_nv, s->out_nf, s->flattened, s->flat_logs_p50, s->flat_logs_p99, s->resid_p50, s->resid_p90,
                    s->before.covered, s->before.stacked, s->before.crack_px, s->before.holes, s->before.hole_px, s->before.moths,
                    s->before.moth_px, s->before.cells, s->before.distorted, s->before.data_cells, s->before.data_distorted,
                    s->after.covered, s->after.stacked, s->after.crack_px, s->after.holes, s->after.hole_px, s->after.moths,
                    s->after.moth_px, s->after.cells, s->after.distorted, s->after.data_cells, s->after.data_distorted,
                    s->seconds, s->bridge_nodes, s->bridge_components, s->bridge_unsolved, s->bridge_mixed,
                    s->bridge_discontinuous, s->bridge_overlapping, s->bridge_unflattened, s->contested_nodes,
                    s->bridge_over_layers, s->bridge_uv_laid, s->bridge_turned_nodes, s->untangle_clusters,
                    s->untangle_solved, s->untangle_ringed, s->untangle_measured, s->untangle_stacked);
            t_ut[0] += s->bridge_uv_laid; t_ut[1] += s->bridge_turned_nodes; t_ut[2] += s->untangle_clusters;
            t_ut[3] += s->untangle_solved; t_ut[4] += s->untangle_ringed; t_ut[5] += s->untangle_measured;
            t_ut_stacked += s->untangle_stacked;
            sf_raster_add(&ta, &s->after);
            t_br_nodes += s->bridge_nodes; t_br_comp += s->bridge_components; t_br_unsolved += s->bridge_unsolved;
            t_br_mixed += s->bridge_mixed; t_br_disc += s->bridge_discontinuous; t_br_over += s->bridge_overlapping;
            t_br_unflat += s->bridge_unflattened; t_contested += s->contested_nodes; t_br_layers += s->bridge_over_layers;
            t_open[0] += s->open_contested; t_open[1] += s->open_over_layer; t_open[2] += s->open_layout; t_open[3] += s->open_record;
            t_open[4] += s->open_audit; t_open[5] += s->open_staging;
            t_relaxed += s->holes_relaxed; t_bays += s->bridge_bays;
            t_in += s->faces_in; t_kept += s->kept_faces; a_in += s->area_in; a_kept += s->kept_area;
            t_flat += s->flattened == 1; t_refused += s->flattened == 0; t_none += s->flattened < 0;
            t_holes_f += s->holes_filled; t_holes_r += s->holes_refused + s->holes_metric_refused; t_guard += s->guard_dropped;
            t_guard_plane += s->guard_on_plane; t_dedup += s->dedup_dropped; t_apron += s->apron_dropped;
            t_blobs += s->blobs; t_bridges += s->bridges; t_torn += s->torn; t_fill += s->fill_nodes; t_data += s->data_nodes;
        }
        fclose(fp);
        for (k = 0; k < nreg; k++) if (sel[k]) sf_raster_add(&tb, &before1[k]);
        {   /* the pieces: every selected region before; every group root (or single region) after */
            double *pa = (double *)malloc((nreg ? nreg : 1) * sizeof *pa), *pb = (double *)malloc((nreg ? nreg : 1) * sizeof *pb);
            size_t na = 0, nb = 0, q = 0;
            double ta1 = 0.0, tb1 = 0.0;
            if (pa == NULL || pb == NULL) { free(pa); free(pb); goto done; }
            for (k = 0; k < nreg; k++) {
                if (sel[k]) { pb[nb++] = area1[k]; tb1 += area1[k]; }
                if (sel[k] && stats[k].faces_in > 0) { pa[na++] = stats[k].area_in; ta1 += stats[k].area_in; }
            }
            qsort(pb, nb, sizeof *pb, sf_dcmp_desc); qsort(pa, na, sizeof *pa, sf_dcmp_desc);
            for (q = 0; q < 2; q++) {
                const double *a = q ? pa : pb, tot = q ? ta1 : tb1;
                const size_t n = q ? na : nb;
                double t10 = 0.0, t100 = 0.0;
                size_t i = 0;
                for (i = 0; i < n && i < 100; i++) { if (i < 10) t10 += a[i]; t100 += a[i]; }
                piece_n[q] = n; piece_largest[q] = n ? a[0] : 0.0;
                piece_top10[q] = tot > 0 ? t10 / tot : 0.0; piece_top100[q] = tot > 0 ? t100 / tot : 0.0;
            }
            free(pa); free(pb);
        }
        snprintf(path, sizeof path, "%s/fuse_report.json", out_dir);
        fp = fopen(path, "wb");
        if (fp == NULL) goto done;
        fprintf(fp, "{\n  \"schema\": \"sheet-fuse-v1\",\n  \"review_dir\": \"");
        { const char *c = dir; for (; *c; c++) { if (*c == '\\' || *c == '"') fputc('\\', fp); fputc(*c, fp); } }
        fprintf(fp, "\",\n  \"regions\": %zu,\n  \"faces_in\": %zu,\n  \"faces_no_region\": %zu,\n  \"area_in_vox2\": %.1f,\n"
                    "  \"kept_faces\": %zu,\n  \"kept_area_vox2\": %.1f,\n  \"flattened\": %zu,\n  \"flatten_refused\": %zu,\n"
                    "  \"no_surface\": %zu,\n  \"data_nodes\": %zu,\n  \"fill_nodes\": %zu,\n  \"blobs\": %zu,\n  \"bridges\": %zu,\n"
                    "  \"torn_nodes\": %zu,\n  \"apron_dropped\": %zu,\n  \"dedup_dropped\": %zu,\n  \"guard_dropped\": %zu,\n"
                    "  \"guard_on_plane\": %zu,\n  \"holes_filled\": %zu,\n  \"holes_refused\": %zu,\n",
                nreg, t_in, nfree, a_in, t_kept, a_kept, t_flat, t_refused, t_none, t_data, t_fill, t_blobs, t_bridges, t_torn,
                t_apron, t_dedup, t_guard, t_guard_plane, t_holes_f, t_holes_r);
        fprintf(fp, "  \"crack_bridge\": {\"rule\": \"TifXYZ_bridge (growpatch_standard_v1) on the fused grid\", "
                    "\"nodes\": %zu, \"components\": %zu, \"unsolved\": %zu, \"two_pieces\": %zu, \"discontinuous\": %zu, "
                    "\"overlapping\": %zu, \"unflattened_nodes\": %zu, \"contested_nodes\": %zu, \"over_layers_nodes\": %zu},\n",
                t_br_nodes, t_br_comp, t_br_unsolved, t_br_mixed, t_br_disc, t_br_over, t_br_unflat, t_contested, t_br_layers);
        fprintf(fp, "  \"open_enclosed_nodes\": {\"contested\": %zu, \"over_another_layer\": %zu, \"dropped_by_layout\": %zu, "
                    "\"left_by_record\": %zu, \"thin_plate_audit_refused\": %zu, \"staging_refused\": %zu},\n", t_open[0], t_open[1],
                t_open[2], t_open[3], t_open[4], t_open[5]);
        fprintf(fp, "  \"holes_relaxed\": %zu,\n  \"bridge_bay_nodes\": %zu,\n  \"bridge_overlapping_shores_filled\": %d,\n",
                t_relaxed, t_bays, (int)SHEET_FUSE_BRIDGE_OVERLAPS);
        fprintf(fp, "  \"untangle\": {\"on\": %d, \"rings\": [0, %d, %d], \"laid_plainly_nodes\": %zu, \"turned_nodes\": %zu, "
                    "\"clusters\": %zu, \"solved\": %zu, \"ringed\": %zu, \"measured_moved_nodes\": %zu, \"stack_guard\": %d, "
                    "\"stacked_dropped_nodes\": %zu},\n",
                (int)SHEET_FUSE_UNTANGLE, (int)SHEET_FUSE_UNTANGLE_RING_A, (int)SHEET_FUSE_UNTANGLE_RING_B, t_ut[0], t_ut[1],
                t_ut[2], t_ut[3], t_ut[4], t_ut[5], (int)SHEET_FUSE_UNTANGLE_STACK_GUARD, t_ut_stacked);
        sf_raster_json(fp, "before", &tb, 0);
        sf_raster_json(fp, "after", &ta, 0);
        fprintf(fp, "  \"pieces\": {\"before\": %zu, \"after\": %zu, \"largest_before_vox2\": %.0f, \"largest_after_vox2\": %.0f, "
                    "\"top10_before\": %.5f, \"top10_after\": %.5f, \"top100_before\": %.5f, \"top100_after\": %.5f},\n",
                piece_n[0], piece_n[1], piece_largest[0], piece_largest[1], piece_top10[0], piece_top10[1], piece_top100[0],
                piece_top100[1]);
        fprintf(fp, "  \"placement\": {\"on\": %s, \"pairs\": %zu, \"joined\": %zu, \"few\": %zu, \"short\": %zu, \"rms\": %zu, "
                    "\"mirror\": %zu, \"opposite_faces\": %zu, \"certified\": %zu, \"stacked\": %zu, \"loops_closed\": %zu, \"loops_open\": %zu, "
                    "\"groups\": %zu, \"grouped_regions\": %zu, \"largest_group\": %zu},\n", join ? "true" : "false", jst.pairs,
                jst.verdict[SHEET_FUSE_JOIN_JOINED], jst.verdict[SHEET_FUSE_JOIN_FEW], jst.verdict[SHEET_FUSE_JOIN_SHORT],
                jst.verdict[SHEET_FUSE_JOIN_RMS], jst.verdict[SHEET_FUSE_JOIN_MIRROR], jst.verdict[SHEET_FUSE_JOIN_FACES],
                jst.verdict[SHEET_FUSE_JOIN_CERTIFIED], jst.verdict[SHEET_FUSE_JOIN_STACKED], jst.verdict[SHEET_FUSE_JOIN_LOOP_OK],
                jst.verdict[SHEET_FUSE_JOIN_LOOP_BAD], jst.groups, jst.grouped_regions, jst.largest_group);
        fprintf(fp, "  \"grid_px\": %.1f, \"fit_px\": %.1f, \"fill_px\": %.1f, \"hole_reach_px\": %.1f, \"guard_vox\": %.1f, "
                    "\"kept_vox\": %.1f, \"moth_px\": %d,\n  \"seconds\": %.1f\n}\n", (double)CLOSEUP_GRID_PX,
                (double)CLOSEUP_FIT_PX, (double)CLOSEUP_FILL_PX, (double)SHEET_FUSE_HOLE_REACH_PX,
                (double)SHEET_FUSE_GUARD_VOX, (double)SHEET_FUSE_KEPT_VOX, (int)SHEET_FUSE_MOTH_PX, ves_clock_sec() - t0);
        fclose(fp);
        fprintf(stderr, "[sheet_fuse] SUMMARY pieces %zu -> %zu; largest %.0f -> %.0f vox^2; top-10 %.2f%% -> %.2f%%, top-100 %.2f%% -> "
                        "%.2f%%\n", piece_n[0], piece_n[1], piece_largest[0], piece_largest[1], 100.0 * piece_top10[0],
                100.0 * piece_top10[1], 100.0 * piece_top100[0], 100.0 * piece_top100[1]);
        fprintf(stderr, "[sheet_fuse] SUMMARY %zu regions, %zu faces (%.0f vox^2): flattened %zu, SLIM refused %zu, no surface %zu;"
                        " kept %zu faces (%.0f vox^2, %.2f%%)\n", nreg, t_in, a_in, t_flat, t_refused, t_none, t_kept, a_kept,
                a_in > 0 ? 100.0 * a_kept / a_in : 0.0);
        fprintf(stderr, "[sheet_fuse] SUMMARY before: %zu px covered, %zu stacked, %zu crack px; holes %zu (%zu px), moths %zu (%zu px); "
                        "data cells distorted %.3f%%\n", tb.covered, tb.stacked, tb.crack_px, tb.holes, tb.hole_px, tb.moths,
                tb.moth_px,
                tb.data_cells ? 100.0 * (double)tb.data_distorted / (double)tb.data_cells : 0.0);
        fprintf(stderr, "[sheet_fuse] SUMMARY after:  %zu px covered, %zu stacked, %zu crack px; holes %zu (%zu px), moths %zu (%zu px); "
                        "data cells distorted %.3f%%; fill %zu nodes (enclosed holes %zu filled, %zu refused), guard %zu "
                        "(%zu on the plane), bridges %zu of %zu blobs\n", ta.covered, ta.stacked, ta.crack_px, ta.holes,
                ta.hole_px, ta.moths,
                ta.moth_px, ta.data_cells ? 100.0 * (double)ta.data_distorted / (double)ta.data_cells : 0.0, t_fill,
                t_holes_f, t_holes_r, t_guard, t_guard_plane, t_bridges, t_blobs);
        fprintf(stderr, "[sheet_fuse] SUMMARY crack bridge (GrowPatch standard): %zu nodes in %zu components; refused: no shore %zu, "
                        "two pieces %zu, discontinuous %zu, overlapping shores %zu; dropped by a refused SLIM %zu nodes; contested "
                        "nodes %zu; reopened over another layer %zu nodes\n", t_br_nodes, t_br_comp, t_br_unsolved, t_br_mixed,
                t_br_disc, t_br_over, t_br_unflat, t_contested, t_br_layers);
        fprintf(stderr, "[sheet_fuse] SUMMARY untangler (v13, mode %d, stack guard %d): layout-record refusals laid plainly %zu "
                        "nodes; bridged nodes on turned faces %zu; clusters %zu, fold-free %zu, needed a ring %zu; measured layout "
                        "nodes moved %zu; bridged nodes dropped over the region's other surface %zu\n",
                (int)SHEET_FUSE_UNTANGLE, (int)SHEET_FUSE_UNTANGLE_STACK_GUARD, t_ut[0], t_ut[1], t_ut[2], t_ut[3], t_ut[4],
                t_ut[5], t_ut_stacked);
        fprintf(stderr, "[sheet_fuse] SUMMARY enclosed empty nodes left: contested %zu, over another layer %zu, dropped by the layout %zu, "
                        "left by the record (folds' overlapping shores, discontinuities, no shore) %zu, a thin plate the metric audit "
                        "refused %zu, a hole the staging refused %zu\n", t_open[0], t_open[1], t_open[2], t_open[3], t_open[4], t_open[5]);
        fprintf(stderr, "[sheet_fuse] SUMMARY insertion and relaxation (v12): thin plates staged after the membrane relaxation %zu; "
                        "bay nodes the record took %zu; overlapping shores %s\n", t_relaxed, t_bays,
                SHEET_FUSE_BRIDGE_OVERLAPS ? "BRIDGED (11-19 rule relaxed)" : "left open (11-19)");
    }
    fprintf(stderr, "[sheet_fuse] done in %.1f s\n", ves_clock_sec() - t0);
    rc = 0;
done:
    for (kind = 0; kind < SHEET_FUSE_KINDS; kind++) { if (mesh[kind].present) MeshBin_dispose(&mesh[kind].m); free(mesh[kind].vchart); }
    if (outs != NULL) for (k = 0; k < nreg; k++) SheetFuseOut_free(&outs[k]);
    free(outs); free(stats); free(order); free(rfirst); free(ref); free(region_of); free(sel);
    if (skins != NULL) for (k = 0; k < nreg; k++) SheetFuseSkin_free(&skins[k]);
    free(skins); free(before1); free(area1); free(group); free(motion); free(edges);
    sf_gather_free(&freeb);
    SheetFuseGuard_free(&guard);
    return rc;
}

/* --measure: any surface mesh with uv (a close-up's surface, a fused region) through the same raster metrics as a fusion
 * (SheetFuse_raster: holes after a 2-px closing, moths, crack px, stacked px, the annotator's distortion rule), so the
 * fused sheet can be held against the close-ups it is meant to match.  attr (nullable): per-vertex codes; those in
 * data_codes count as measured papyrus (SOURCE), the rest as fill.  Prints one JSON line.  0 on success. */
static int sf_measure(const char *mesh_path, const char *attr_path, const char *data_codes)
{
    MeshBinData m;
    double *uv = NULL;
    uint8_t *vat = NULL, *in = NULL, is_data[256];
    SheetFuseRaster ra;
    size_t v = 0;
    int rc = 1, missing = 0;
    memset(&m, 0, sizeof m); memset(&ra, 0, sizeof ra); memset(is_data, 0, sizeof is_data);
    {   /* "1,3" -> is_data[1] = is_data[3] = 1 */
        const char *c = data_codes;
        while (c != NULL && *c) {
            char *end = NULL;
            const long x = strtol(c, &end, 10);
            if (end == c) break;
            if (x >= 0 && x < 256) is_data[x] = 1;
            c = end;
            while (*c == ',' || *c == ' ') c++;
        }
    }
    if (MeshBin_read_precise_malloc(mesh_path, &m) != 0 || (m.uv == NULL && m.uv64 == NULL)) {
        fprintf(stderr, "ERROR: cannot read %s with uv\n", mesh_path);
        goto out;
    }
    uv = (double *)malloc((m.nv ? m.nv : 1) * 2 * sizeof *uv);
    vat = (uint8_t *)malloc(m.nv ? m.nv : 1);
    if (uv == NULL || vat == NULL) goto out;
    for (v = 0; v < 2 * m.nv; v++) uv[v] = MeshBin_uv(&m, v);
    if (attr_path != NULL) in = (uint8_t *)sf_read_file(attr_path, m.nv, &missing);
    for (v = 0; v < m.nv; v++)
        vat[v] = (in == NULL || is_data[in[v]]) ? SHEET_FUSE_ATTR_SOURCE : SHEET_FUSE_ATTR_FILL;
    if (SheetFuse_raster(m.verts, uv, m.faces, m.nf, vat, &ra) != 0) goto out;
    printf("{\"mesh\": \"");
    { const char *c = mesh_path; for (; *c; c++) { if (*c == '\\' || *c == '"') putchar('\\'); putchar(*c); } }
    printf("\", \"faces\": %zu, \"covered_px\": %zu, \"stacked_px\": %zu, \"crack_px\": %zu, \"holes\": %zu, \"hole_px\": %zu, "
           "\"moths\": %zu, \"moth_px\": %zu, \"cells\": %zu, \"distorted\": %zu, \"data_cells\": %zu, \"data_distorted\": %zu, "
           "\"holes_per_mpx\": %.3f, \"moths_per_mpx\": %.3f, \"crack_share\": %.6f, \"hole_share\": %.6f}\n",
           m.nf, ra.covered, ra.stacked, ra.crack_px, ra.holes, ra.hole_px, ra.moths, ra.moth_px, ra.cells, ra.distorted,
           ra.data_cells, ra.data_distorted, ra.covered ? 1e6 * (double)ra.holes / (double)ra.covered : 0.0,
           ra.covered ? 1e6 * (double)ra.moths / (double)ra.covered : 0.0,
           ra.covered ? (double)ra.crack_px / (double)ra.covered : 0.0,
           ra.covered ? (double)ra.hole_px / (double)(ra.covered + ra.hole_px) : 0.0);
    rc = 0;
out:
    MeshBin_dispose(&m);
    free(uv); free(vat); free(in);
    return rc;
}

int main(int argc, char **argv)
{
    if (argc == 2 && strcmp(argv[1], "--selftest") == 0)   /* (v12) with the modules it stages and bridges through */
        return (SheetFuse_selftest() != 0) | (SheetFuseJoin_selftest() != 0) | (CloseupSurface_selftest() != 0) |
               (TifXYZ_bridge_selftest() != 0) | (UvUntangle_selftest() != 0);
    if (argc >= 3 && strcmp(argv[1], "--measure") == 0)
        return sf_measure(argv[2], argc >= 4 ? argv[3] : NULL, argc >= 5 ? argv[4] : "1,2,3");
    if (argc >= 3 && argv[1][0] != '-') {
        double box[6];
        int i = 3, have_box = 0, join = 0, use_guard = 1, label_charts = 0;
        const char *cert = NULL, *only = NULL;
        for (i = 3; i < argc; i++) {
            if (!strcmp(argv[i], "--box") && i + 6 < argc) {
                int d = 0;
                for (d = 0; d < 6; d++) box[d] = strtod(argv[i + 1 + d], NULL);
                have_box = 1; i += 6;
            } else if (!strcmp(argv[i], "--join")) join = 1;
            else if (!strcmp(argv[i], "--no-guard")) use_guard = 0;
            else if (!strcmp(argv[i], "--label-charts")) label_charts = 1;
            else if (!strcmp(argv[i], "--certificate") && i + 1 < argc) cert = argv[++i];
            else if (!strcmp(argv[i], "--regions") && i + 1 < argc) only = argv[++i];
            else { fprintf(stderr, "unknown argument %s\n", argv[i]); return 2; }
        }
        if (only != NULL && !have_box) {   /* a list of regions is a window: its canvas, its regions only */
            int d = 0;
            for (d = 0; d < 6; d++) box[d] = d % 2 ? 1e30 : -1e30;
            have_box = 1;
        }
        return sf_run(argv[1], argv[2], have_box ? box : NULL, join, cert, only, use_guard, label_charts);
    }
    fprintf(stderr, "usage: sheet_fuse <review_dir> <out_dir> [--box z0 z1 y0 y1 x0 x1 | --regions id,id,...] "
                    "[--join [--certificate CSV]] [--no-guard] [--label-charts]\n"
                    "       sheet_fuse --selftest\n");
    return 2;
}
