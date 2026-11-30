/* spiral_cache.c -- the slice cache of the spiral umbilicus inspector (2026-10-13).
 *
 * User 2026-10-13: "Go get me a spiral umbilicus inspector. I want to move down slices of a scroll (starting with
 * pherc0211) and see, at each slice: the volume, the pred, the mesh, moving over a point on the mesh, the winding
 * mask that we use to feed TM3R".
 *
 * spiral_inspector.exe shows one axial slice at a time. The assembled sheet mesh of a 21^3 box is 21.7 GB
 * (PHerc0211 fix2: 423 M vertices, 827 M faces) and its predictions are 9,261 cube TIFFs on the D: array, so this tool
 * cuts both once into per-slice files on the NVMe array (src/common/spiral_cache_format.h):
 *   - mesh/z%05d.seg: every face crossed by the plane z = Z (a vertex at z >= Z is above it), as a segment carrying
 *     the sheet UV at both ends (u = sheet column, v = sheet row: the canvas pixel whose 21-layer stack TM3R reads),
 *     the inward normal vc_render_tifxyz renders the layers along (-normalize(dP/du x dP/dv) in x, y, z) and the face
 *     index; the mesh is read in chart runs through its .chartidx sidecar (mesh_chart_index.h), sequentially
 *   - pred_<name>.bits: one bit plane per slice of the box for each prediction (the fixer's output, F0)
 *   - slices.json: per slice the mesh length, the length whose inward normal points AWAY from the umbilicus (the axis
 *     table's point at that z), and the predicted voxels -- the inspector's z overview
 *   - meta.json: inputs (sizes, mtimes), counts, seconds; written last
 *
 *   spiral_cache --build <dataset.json>     build what is missing (mesh, then each prediction), then the summaries
 *   spiral_cache --status <dataset.json>    what the cache holds
 *   spiral_cache --selftest                 synthetic cylinder mesh + cube TIFFs through the same code
 *
 * Datasets: configs/inspector/<id>.json (scripts/inspector/spiral_dataset.py make <line prefix>).
 * Progress lines start with [spiral_cache]; the last line of a run is "[spiral_cache] DONE" or "[spiral_cache] FAIL". */

#include "common/arena.h"
#include "common/json_read.h"
#include "common/mesh_bin.h"
#include "common/mesh_chart_index.h"
#include "common/spiral_cache_format.h"
#include "common/tiff_io.h"
#include "common/ves_platform.h"

#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef _WIN32
#include <windows.h>
#endif

#define SC_PATH 1024
#define SC_MAX_PRED 4
#define SC_BATCH_VERTS 8000000u        /* vertices per read batch: ~430 MB of verts + UV + faces */
#define SC_SLICE_BUF 8192              /* records buffered per slice before a write (320 KB) */
#define SC_CUBE 128                    /* prediction cube edge */
#define SC_AXIS_NEAR 8.0               /* vox: closer to the axis than this, a normal's direction to it is not judged */

typedef struct Dataset {
    char path[SC_PATH], root[SC_PATH], id[256];
    char vmesh[SC_PATH], chart[SC_PATH], axis[SC_PATH], cache[SC_PATH];
    int npred;
    char pred_name[SC_MAX_PRED][32], pred_dir[SC_MAX_PRED][SC_PATH];
    int box[6];                        /* z0 z1 y0 y1 x0 x1 (L0 voxels, half-open) */
} Dataset;

typedef struct Axis {
    int n;
    double *z, *y, *x;
} Axis;

typedef struct SliceStats {
    uint64_t segs, badn;
    double len, rev;
    uint64_t pred_px[SC_MAX_PRED];
} SliceStats;

static void sc_log(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    fputs("[spiral_cache] ", stdout);
    vfprintf(stdout, fmt, ap);
    fputc('\n', stdout);
    fflush(stdout);
    va_end(ap);
}

/* ------------------------------------------------------------------------------------------------- small helpers */
static int sc_file_info(const char *path, uint64_t *size, int64_t *mtime)
{
#ifdef _WIN32
    struct _stat64 st;
    if (_stat64(path, &st) != 0) return -1;
#else
    struct stat st;
    if (stat(path, &st) != 0) return -1;
#endif
    if (size) *size = (uint64_t)st.st_size;
    if (mtime) *mtime = (int64_t)st.st_mtime;
    return 0;
}

static int sc_is_dir(const char *path)
{
#ifdef _WIN32
    struct _stat64 st;
    return _stat64(path, &st) == 0 && (st.st_mode & _S_IFDIR) != 0;
#else
    struct stat st;
    return stat(path, &st) == 0 && S_ISDIR(st.st_mode);
#endif
}

static int sc_mkdirs(const char *dir)
{
    char tmp[SC_PATH + 8];
    if (snprintf(tmp, sizeof tmp, "%s/x", dir) >= (int)sizeof tmp) return -1;
    if (ves_ensure_parent_dir(tmp) != 0) return -1;
    return sc_is_dir(dir) ? 0 : -1;
}

static int sc_rename(const char *from, const char *to)
{
#ifdef _WIN32
    return MoveFileExA(from, to, MOVEFILE_REPLACE_EXISTING) ? 0 : -1;
#else
    return rename(from, to);
#endif
}

static int sc_fseek(FILE *f, uint64_t off)
{
#ifdef _WIN32
    return _fseeki64(f, (long long)off, SEEK_SET);
#else
    return fseeko(f, (off_t)off, SEEK_SET);
#endif
}

static int sc_read_at(FILE *f, uint64_t off, void *dst, size_t n)
{
    return (sc_fseek(f, off) == 0 && fread(dst, 1, n, f) == n) ? 0 : -1;
}

/* the repo root: the first ancestor of `from` holding CLAUDE.md */
static int sc_find_root(const char *from, char *root, size_t cap)
{
    char dir[SC_PATH];
    if (snprintf(dir, sizeof dir, "%s", from) >= (int)sizeof dir) return -1;
    for (int depth = 0; depth < 12; depth++) {
        char *cut = NULL, probe[SC_PATH + 16];
        for (char *p = dir; *p; p++) if (*p == '/' || *p == '\\') cut = p;
        if (cut == NULL) return -1;
        *cut = '\0';
        if (snprintf(probe, sizeof probe, "%s/CLAUDE.md", dir) < (int)sizeof probe) {
            FILE *f = fopen(probe, "rb");
            if (f) { fclose(f); return snprintf(root, cap, "%s", dir) < (int)cap ? 0 : -1; }
        }
    }
    return -1;
}

/* a dataset path: absolute as written, else relative to the repo root */
static int sc_resolve(const Dataset *ds, const char *p, char *out, size_t cap)
{
    if (p == NULL || *p == '\0') return -1;
    int abs = p[0] == '/' || p[0] == '\\' || (p[0] && p[1] == ':');
    int n = abs ? snprintf(out, cap, "%s", p) : snprintf(out, cap, "%s/%s", ds->root, p);
    return n > 0 && n < (int)cap ? 0 : -1;
}

static int sc_load_dataset(const char *path, Dataset *ds)
{
    Arena_T a = Arena_new();
    const char *err = NULL;
    int rc = -1;
    memset(ds, 0, sizeof *ds);
#ifdef _WIN32
    if (_fullpath(ds->path, path, sizeof ds->path) == NULL) snprintf(ds->path, sizeof ds->path, "%s", path);
#else
    if (realpath(path, ds->path) == NULL) snprintf(ds->path, sizeof ds->path, "%s", path);
#endif
    const JsonValue *j = Json_parse_file(a, path, &err);
    if (j == NULL) { sc_log("FAIL: %s: %s", path, err ? err : "unreadable"); goto out; }
    if (sc_find_root(ds->path, ds->root, sizeof ds->root) != 0) { sc_log("FAIL: no repo root (CLAUDE.md) above %s", path); goto out; }
    const char *id = Json_as_string(Json_object_get(j, "id"));
    const JsonValue *mesh = Json_object_get(j, "mesh"), *box = Json_object_get(j, "box_l0_zyx"), *pred = Json_object_get(j, "pred");
    if (id == NULL || mesh == NULL || box == NULL || Json_array_len(box) != 6) { sc_log("FAIL: %s lacks id / mesh / box_l0_zyx", path); goto out; }
    snprintf(ds->id, sizeof ds->id, "%s", id);
    for (int i = 0; i < 6; i++) ds->box[i] = (int)Json_as_long(Json_array_get(box, (size_t)i), 0);
    if (ds->box[1] <= ds->box[0] || ds->box[3] <= ds->box[2] || ds->box[5] <= ds->box[4]) { sc_log("FAIL: empty box"); goto out; }
    if (sc_resolve(ds, Json_as_string(Json_object_get(mesh, "vmesh")), ds->vmesh, sizeof ds->vmesh) != 0 ||
        sc_resolve(ds, Json_as_string(Json_object_get(mesh, "chart")), ds->chart, sizeof ds->chart) != 0 ||
        sc_resolve(ds, Json_as_string(Json_object_get(j, "axis_csv")), ds->axis, sizeof ds->axis) != 0 ||
        sc_resolve(ds, Json_as_string(Json_object_get(j, "cache_dir")), ds->cache, sizeof ds->cache) != 0) {
        sc_log("FAIL: %s lacks mesh.vmesh / mesh.chart / axis_csv / cache_dir", path);
        goto out;
    }
    for (size_t i = 0; pred && i < Json_array_len(pred) && ds->npred < SC_MAX_PRED; i++) {
        const JsonValue *p = Json_array_get(pred, i);
        const char *nm = Json_as_string(Json_object_get(p, "name"));
        if (nm == NULL || sc_resolve(ds, Json_as_string(Json_object_get(p, "cubes")), ds->pred_dir[ds->npred], SC_PATH) != 0) continue;
        snprintf(ds->pred_name[ds->npred], 32, "%s", nm);
        ds->npred++;
    }
    rc = 0;
out:
    Arena_dispose(&a);
    return rc;
}

/* axis.csv: '#' comments, a header, then Z_l0,y_l0,x_l0 rows (one per slab, ascending z) */
static int sc_load_axis(const char *path, Axis *ax)
{
    FILE *f = fopen(path, "rb");
    char line[512];
    int cap = 0;
    memset(ax, 0, sizeof *ax);
    if (f == NULL) return -1;
    while (fgets(line, sizeof line, f)) {
        double z = 0, y = 0, x = 0;
        if (line[0] == '#' || sscanf(line, "%lf,%lf,%lf", &z, &y, &x) != 3) continue;
        if (ax->n == cap) {
            cap = cap ? 2 * cap : 64;
            ax->z = (double *)realloc(ax->z, (size_t)cap * sizeof(double));
            ax->y = (double *)realloc(ax->y, (size_t)cap * sizeof(double));
            ax->x = (double *)realloc(ax->x, (size_t)cap * sizeof(double));
            if (!ax->z || !ax->y || !ax->x) { fclose(f); return -1; }
        }
        ax->z[ax->n] = z; ax->y[ax->n] = y; ax->x[ax->n] = x;
        ax->n++;
    }
    fclose(f);
    return ax->n > 0 ? 0 : -1;
}

static void sc_free_axis(Axis *ax)
{
    free(ax->z); free(ax->y); free(ax->x);
    memset(ax, 0, sizeof *ax);
}

/* the axis point at z: linear between rows, held at the ends */
static void sc_axis_at(const Axis *ax, double z, double *y, double *x)
{
    if (ax->n == 0) { *y = *x = 0; return; }
    if (z <= ax->z[0]) { *y = ax->y[0]; *x = ax->x[0]; return; }
    for (int i = 1; i < ax->n; i++)
        if (z <= ax->z[i]) {
            double t = (ax->z[i] > ax->z[i - 1]) ? (z - ax->z[i - 1]) / (ax->z[i] - ax->z[i - 1]) : 0.0;
            *y = ax->y[i - 1] + t * (ax->y[i] - ax->y[i - 1]);
            *x = ax->x[i - 1] + t * (ax->x[i] - ax->x[i - 1]);
            return;
        }
    *y = ax->y[ax->n - 1]; *x = ax->x[ax->n - 1];
}

/* ------------------------------------------------------------------------------------------------- the mesh cut */
typedef struct SegOut {
    int32_t z;
    SpiralSeg s;
} SegOut;

typedef struct SegVec {
    SegOut *v;
    size_t n, cap;
} SegVec;

static int segvec_push(SegVec *sv, const SegOut *o)
{
    if (sv->n == sv->cap) {
        size_t nc = sv->cap ? 2 * sv->cap : 256;
        SegOut *nv = (SegOut *)realloc(sv->v, nc * sizeof *nv);
        if (nv == NULL) return -1;
        sv->v = nv; sv->cap = nc;
    }
    sv->v[sv->n++] = *o;
    return 0;
}

static int8_t sc_q127(double v)
{
    double q = floor(v * 127.0 + 0.5);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    return (int8_t)q;
}

/* slice Z's cutting plane: Z + 0.01, or Z + 0.5 on a cube face (z0 = the box's first slice; see the format header) */
static double sc_plane_offset(int Z, int zface0)
{
    const int d = Z - zface0;
    return (d >= 0 && d % SPIRAL_CUBE == 0) ? (double)SPIRAL_SEAM_OFFSET : (double)SPIRAL_PLANE_OFFSET;
}

/* One face cut by the slice planes z = Z + sc_plane_offset(Z), Z in [zlo, zhi): P[i] = (z, y, x), UV[i] = (u, v).
 * zface0: the slice of the box's first cube face. Appends to out; -1 on no memory. */
static int sc_cut_face(const float *P0, const float *P1, const float *P2, const double *T0, const double *T1,
                       const double *T2, uint32_t face, int zlo, int zhi, int zface0, SegVec *out)
{
    const float *P[3] = {P0, P1, P2};
    const double *T[3] = {T0, T1, T2};
    double zmin = P0[0], zmax = P0[0];
    for (int i = 1; i < 3; i++) { if (P[i][0] < zmin) zmin = P[i][0]; if (P[i][0] > zmax) zmax = P[i][0]; }
    if (!(zmax >= zmin) || !isfinite(zmin) || !isfinite(zmax)) return 0;
    /* every Z whose plane can fall in (zmin, zmax]: offsets lie in [0.01, 0.5] */
    int za = (int)floor(zmin - (double)SPIRAL_SEAM_OFFSET) + 1, zb = (int)floor(zmax - (double)SPIRAL_PLANE_OFFSET);
    if (za < zlo) za = zlo;
    if (zb > zhi - 1) zb = zhi - 1;
    if (za > zb) return 0;
    /* the inward normal of the render: -normalize(dP/du x dP/dv) = -sign(det) normalize(e1 x e2), in (x, y, z) */
    double e1[3] = {(double)P1[2] - P0[2], (double)P1[1] - P0[1], (double)P1[0] - P0[0]};
    double e2[3] = {(double)P2[2] - P0[2], (double)P2[1] - P0[1], (double)P2[0] - P0[0]};
    double c[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
    double det = (T1[0] - T0[0]) * (T2[1] - T0[1]) - (T2[0] - T0[0]) * (T1[1] - T0[1]);
    double cl = sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]);
    uint8_t flags = 0;
    double n[3] = {0, 0, 0};
    if (cl > 1e-12) {
        double s = (det > 0 ? -1.0 : 1.0) / cl;            /* det == 0: the geometric normal, flagged not OK */
        n[0] = c[0] * s; n[1] = c[1] * s; n[2] = c[2] * s;
        if (fabs(det) > 1e-12) flags |= SPIRAL_SEG_NORMAL_OK;
    }
    for (int Z = za; Z <= zb; Z++) {
        const double off = sc_plane_offset(Z, zface0), Zp = (double)Z + off;
        int s0 = (double)P0[0] >= Zp, s1 = (double)P1[0] >= Zp, s2 = (double)P2[0] >= Zp;
        if (s0 == s1 && s1 == s2) continue;                /* this Z's plane misses the face */
        int lone = (s0 == s1) ? 2 : (s0 == s2) ? 1 : 0;
        int o1 = (lone + 1) % 3, o2 = (lone + 2) % 3;
        SegOut so;
        memset(&so, 0, sizeof so);
        so.z = Z;
        for (int e = 0; e < 2; e++) {
            int o = e ? o2 : o1;
            double dz = (double)P[o][0] - P[lone][0];
            double t = dz != 0.0 ? (Zp - P[lone][0]) / dz : 0.5;
            if (t < 0) t = 0;
            if (t > 1) t = 1;
            float *xy = e ? so.s.b : so.s.a, *uv = e ? so.s.uvb : so.s.uva;
            xy[0] = (float)(P[lone][1] + t * ((double)P[o][1] - P[lone][1]));
            xy[1] = (float)(P[lone][2] + t * ((double)P[o][2] - P[lone][2]));
            uv[0] = (float)(T[lone][0] + t * (T[o][0] - T[lone][0]));
            uv[1] = (float)(T[lone][1] + t * (T[o][1] - T[lone][1]));
        }
        so.s.n[0] = sc_q127(n[0]); so.s.n[1] = sc_q127(n[1]); so.s.n[2] = sc_q127(n[2]);
        so.s.flags = (uint8_t)(flags | (off > (double)SPIRAL_PLANE_OFFSET ? SPIRAL_SEG_SEAM : 0u));
        so.s.face = face;
        if (segvec_push(out, &so) != 0) return -1;
    }
    return 0;
}

typedef struct SliceOut {
    FILE *f;
    SpiralSeg *buf;
    size_t n;
    int32_t chart;                     /* the chart of the last record written to this slice */
    int have_chart;
} SliceOut;

static int slice_flush(SliceOut *so)
{
    if (so->n && fwrite(so->buf, sizeof(SpiralSeg), so->n, so->f) != so->n) return -1;
    so->n = 0;
    return 0;
}

static int slice_put(SliceOut *so, const SpiralSeg *s)
{
    so->buf[so->n++] = *s;
    return so->n == SC_SLICE_BUF ? slice_flush(so) : 0;
}

static int sc_build_mesh(const Dataset *ds, const Axis *ax, SliceStats *st, const char *outdir, double *seconds)
{
    double t0 = ves_clock_sec();
    MeshChartIndex ix;
    char idx[SC_PATH];
    int rc = -1, z0 = ds->box[0], z1 = ds->box[1], nz = z1 - z0;
    SliceOut *sl = NULL;
    FILE *f = NULL;
    float *V = NULL;
    double *UV = NULL;
    float *UVf = NULL;
    int32_t *F = NULL;
    double *ay = NULL, *axx = NULL;
    memset(&ix, 0, sizeof ix);
    if (MeshChartIndex_path(ds->vmesh, idx, sizeof idx) != 0) return -1;
    if (MeshChartIndex_load(idx, ds->vmesh, &ix) != 0) {
        sc_log("mesh: no current chart index for %s: building %s (one streaming pass over the mesh)", ds->vmesh, idx);
        if (MeshChartIndex_build(ds->vmesh, ds->chart, idx) != 0 || MeshChartIndex_load(idx, ds->vmesh, &ix) != 0) {
            sc_log("FAIL: mesh: %s could not be indexed (not chart-contiguous?)", ds->vmesh);
            return -1;
        }
    }
    const MeshBinHeader *h = &ix.mesh;
    if (!(h->flags & MESH_BIN_HAS_UV)) { sc_log("FAIL: mesh: %s has no UV", ds->vmesh); goto out; }
    const int f64 = (h->flags & MESH_BIN_UV_F64) != 0;
    sc_log("mesh: %s: %llu vertices, %llu faces, UV %s, %zu chart runs; slices z %d..%d", ds->vmesh,
           (unsigned long long)h->nv, (unsigned long long)h->nf, f64 ? "f64" : "f32", ix.n, z0, z1 - 1);
    if (sc_mkdirs(outdir) != 0) { sc_log("FAIL: mesh: cannot create %s", outdir); goto out; }
#ifdef _WIN32
    if (_setmaxstdio(8192) < nz + 64) { sc_log("FAIL: mesh: cannot open %d files at once", nz); goto out; }
#endif
    sl = (SliceOut *)calloc((size_t)nz, sizeof *sl);
    ay = (double *)malloc((size_t)nz * sizeof(double));
    axx = (double *)malloc((size_t)nz * sizeof(double));
    if (!sl || !ay || !axx) goto out;
    for (int i = 0; i < nz; i++) {
        char p[SC_PATH + 32];
        SpiralSegHeader hd;
        memcpy(hd.magic, SPIRAL_SEG_MAGIC, 4);
        hd.z = z0 + i; hd.rec_bytes = (uint32_t)sizeof(SpiralSeg); hd.reserved = 0;
        snprintf(p, sizeof p, "%s/z%05d.seg", outdir, z0 + i);
        sl[i].f = fopen(p, "wb");
        sl[i].buf = (SpiralSeg *)malloc(SC_SLICE_BUF * sizeof(SpiralSeg));
        if (sl[i].f == NULL || sl[i].buf == NULL || fwrite(&hd, sizeof hd, 1, sl[i].f) != 1) {
            sc_log("FAIL: mesh: cannot open %s", p);
            goto out;
        }
        sc_axis_at(ax, (double)(z0 + i), &ay[i], &axx[i]);
    }
    f = fopen(ds->vmesh, "rb");
    if (f == NULL) { sc_log("FAIL: mesh: cannot open %s", ds->vmesh); goto out; }
    setvbuf(f, NULL, _IONBF, 0);
    uint64_t faces_done = 0, segs_done = 0, bytes_read = 0;
    size_t batches = 0;
    for (size_t r0 = 0; r0 < ix.n;) {
        size_t r1 = r0 + 1;
        while (r1 < ix.n && ix.rec[r1].v1 - ix.rec[r0].v0 <= SC_BATCH_VERTS) r1++;
        uint64_t v0 = ix.rec[r0].v0, v1 = ix.rec[r1 - 1].v1, f0 = ix.rec[r0].f0, f1 = ix.rec[r1 - 1].f1;
        size_t nvb = (size_t)(v1 - v0), nfb = (size_t)(f1 - f0);
        /* skip batches entirely outside the slices (every run carries its 3-D box) */
        int any = 0;
        for (size_t r = r0; r < r1 && !any; r++) any = ix.rec[r].f1 > ix.rec[r].f0 && ix.rec[r].hi[0] >= z0 && ix.rec[r].lo[0] < z1;
        if (any) {
            float *nV = (float *)realloc(V, nvb * 3 * sizeof(float));
            int32_t *nF = (int32_t *)realloc(F, (nfb ? nfb : 1) * 3 * sizeof(int32_t));
            double *nUV = (double *)realloc(UV, nvb * 2 * sizeof(double));
            if (nV) V = nV;
            if (nF) F = nF;
            if (nUV) UV = nUV;
            if (!nV || !nF || !nUV) { sc_log("FAIL: mesh: no memory for a batch of %zu vertices", nvb); goto out; }
            if (f64) {
                if (sc_read_at(f, h->uv_offset + v0 * 16u, UV, nvb * 16u) != 0) goto read_fail;
            } else {
                float *nUf = (float *)realloc(UVf, nvb * 2 * sizeof(float));
                if (nUf == NULL) goto out;
                UVf = nUf;
                if (sc_read_at(f, h->uv_offset + v0 * 8u, UVf, nvb * 8u) != 0) goto read_fail;
                for (size_t i = 0; i < 2 * nvb; i++) UV[i] = UVf[i];
            }
            if (sc_read_at(f, h->vertices_offset + v0 * 12u, V, nvb * 12u) != 0 ||
                (nfb && sc_read_at(f, h->faces_offset + f0 * 12u, F, nfb * 12u) != 0))
                goto read_fail;
            bytes_read += (uint64_t)nvb * (12u + (f64 ? 16u : 8u)) + (uint64_t)nfb * 12u;
            const int nrun = (int)(r1 - r0);
            SegVec *res = (SegVec *)calloc((size_t)nrun, sizeof(SegVec));
            int bad = 0;
            int k;
            if (res == NULL) goto out;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : bad)
            for (k = 0; k < nrun; k++) {
                const MeshChartRec *R = &ix.rec[r0 + (size_t)k];
                if (R->f1 == R->f0 || R->hi[0] < z0 || R->lo[0] >= z1) continue;
                for (uint64_t fi = R->f0; fi < R->f1; fi++) {
                    const int32_t *t = &F[(fi - f0) * 3];
                    int64_t a = (int64_t)t[0] - (int64_t)v0, b = (int64_t)t[1] - (int64_t)v0, c = (int64_t)t[2] - (int64_t)v0;
                    if (a < 0 || b < 0 || c < 0 || a >= (int64_t)nvb || b >= (int64_t)nvb || c >= (int64_t)nvb) { bad++; continue; }
                    if (sc_cut_face(&V[a * 3], &V[b * 3], &V[c * 3], &UV[a * 2], &UV[b * 2], &UV[c * 2], (uint32_t)fi,
                                    z0, z1, z0, &res[k]) != 0) { bad++; break; }
                }
            }
            if (bad) { sc_log("FAIL: mesh: %d faces outside their run or no memory (batch %zu)", bad, batches); free(res); goto out; }
            for (k = 0; k < nrun; k++) {
                const MeshChartRec *R = &ix.rec[r0 + (size_t)k];
                for (size_t q = 0; q < res[k].n; q++) {
                    const SegOut *o = &res[k].v[q];
                    int i = o->z - z0;
                    SliceOut *so = &sl[i];
                    if (!so->have_chart || so->chart != R->chart) {
                        SpiralSeg m;
                        memset(&m, 0, sizeof m);
                        memcpy(&m.a[0], &R->chart, sizeof(int32_t));
                        m.flags = SPIRAL_SEG_CHART;
                        m.face = (uint32_t)R->f0;
                        if (slice_put(so, &m) != 0) { free(res); goto write_fail; }
                        so->chart = R->chart; so->have_chart = 1;
                    }
                    if (slice_put(so, &o->s) != 0) { free(res); goto write_fail; }
                    double dy = (double)o->s.b[0] - o->s.a[0], dx = (double)o->s.b[1] - o->s.a[1];
                    double len = sqrt(dy * dy + dx * dx);
                    double my = 0.5 * ((double)o->s.a[0] + o->s.b[0]), mx = 0.5 * ((double)o->s.a[1] + o->s.b[1]);
                    double ty = ay[i] - my, tx = axx[i] - mx;
                    st[i].segs++;
                    st[i].len += len;
                    if (!(o->s.flags & SPIRAL_SEG_NORMAL_OK)) st[i].badn++;
                    else if (ty * ty + tx * tx > SC_AXIS_NEAR * SC_AXIS_NEAR && (double)o->s.n[1] * ty + (double)o->s.n[0] * tx < 0)
                        st[i].rev += len;
                    segs_done++;
                }
                free(res[k].v);
            }
            free(res);
        }
        faces_done += nfb;
        batches++;
        double el = ves_clock_sec() - t0;
        sc_log("mesh: batch %zu, runs %zu/%zu, faces %.1f/%.1f M, segments %.1f M, read %.2f GB, %.0f s (%.0f MB/s)", batches,
               r1, ix.n, (double)faces_done / 1e6, (double)h->nf / 1e6, (double)segs_done / 1e6, (double)bytes_read / 1e9, el,
               el > 0 ? (double)bytes_read / 1e6 / el : 0.0);
        r0 = r1;
    }
    for (int i = 0; i < nz; i++) {
        if (slice_flush(&sl[i]) != 0) goto write_fail;
        if (fclose(sl[i].f) != 0) { sl[i].f = NULL; goto write_fail; }
        sl[i].f = NULL;
    }
    *seconds = ves_clock_sec() - t0;
    sc_log("mesh: %.1f M segments over %d slices in %.0f s", (double)segs_done / 1e6, nz, *seconds);
    rc = 0;
    goto out;
read_fail:
    sc_log("FAIL: mesh: read error in %s", ds->vmesh);
    goto out;
write_fail:
    sc_log("FAIL: mesh: write error under %s (disk full?)", outdir);
out:
    if (f) fclose(f);
    for (int i = 0; sl && i < nz; i++) {
        if (sl[i].f) fclose(sl[i].f);
        free(sl[i].buf);
    }
    free(sl); free(V); free(UV); free(UVf); free(F); free(ay); free(axx);
    MeshChartIndex_free(&ix);
    return rc;
}

/* ------------------------------------------------------------------------------------------------- predictions */
/* An uncompressed 8-bit multipage TIFF (classic, little-endian, strips) of D pages h x w read whole into dst: what
 * the F0 writers produce. 0 ok, 1 not this layout (the caller falls back to libtiff), -1 unreadable. Thread-safe
 * (libtiff's loader serialises every caller on one lock). */
static uint32_t rd16(const uint8_t *p) { return (uint32_t)p[0] | ((uint32_t)p[1] << 8); }
static uint32_t rd32(const uint8_t *p) { return rd16(p) | (rd16(p + 2) << 16); }

static int sc_tiff_stack(const char *path, int D, int h, int w, uint8_t *dst)
{
    FILE *f = fopen(path, "rb");
    uint64_t size = 0;
    uint8_t *buf = NULL;
    int rc = -1, page = 0;
    if (f == NULL) return -1;
    if (sc_file_info(path, &size, NULL) != 0 || size < 8 || size > (1u << 30)) goto out;
    buf = (uint8_t *)malloc((size_t)size);
    if (buf == NULL || fread(buf, 1, (size_t)size, f) != (size_t)size) goto out;
    rc = 1;
    if (buf[0] != 'I' || buf[1] != 'I' || rd16(buf + 2) != 42) goto out;
    for (uint32_t ifd = rd32(buf + 4); ifd != 0 && page < D; page++) {
        if ((uint64_t)ifd + 2 > size) goto out;
        uint32_t n = rd16(buf + ifd), pw = 0, ph = 0, bits = 8, comp = 1, spp = 1, rps = 0, nso = 0, nsb = 0;
        uint32_t so_type = 0, so_val = 0, sb_type = 0, sb_val = 0;
        if ((uint64_t)ifd + 2 + 12ull * n + 4 > size) goto out;
        for (uint32_t e = 0; e < n; e++) {
            const uint8_t *t = buf + ifd + 2 + 12 * e;
            uint32_t tag = rd16(t), type = rd16(t + 2), cnt = rd32(t + 4);
            uint32_t val = type == 3 ? rd16(t + 8) : rd32(t + 8);
            if (tag == 256) pw = val;
            else if (tag == 257) ph = val;
            else if (tag == 258) bits = val;
            else if (tag == 259) comp = val;
            else if (tag == 277) spp = val;
            else if (tag == 278) rps = val;
            else if (tag == 273) { nso = cnt; so_type = type; so_val = rd32(t + 8); }
            else if (tag == 279) { nsb = cnt; sb_type = type; sb_val = rd32(t + 8); }
        }
        if ((int)pw != w || (int)ph != h || bits != 8 || comp != 1 || spp != 1 || nso == 0 || nso != nsb) goto out;
        if (rps == 0 || rps > ph) rps = ph;
        uint8_t *pg = dst + (size_t)page * (size_t)h * (size_t)w;
        size_t at = 0;
        for (uint32_t s = 0; s < nso; s++) {
            /* one value fits in the entry; more live at the offset the entry holds */
            uint32_t off, cnt;
            if (nso == 1) { off = so_val; cnt = sb_val; if (so_type == 3) off &= 0xFFFF; if (sb_type == 3) cnt &= 0xFFFF; }
            else {
                uint64_t po = (uint64_t)so_val + (uint64_t)s * (so_type == 3 ? 2u : 4u);
                uint64_t pb = (uint64_t)sb_val + (uint64_t)s * (sb_type == 3 ? 2u : 4u);
                if (po + 4 > size || pb + 4 > size) goto out;
                off = so_type == 3 ? rd16(buf + po) : rd32(buf + po);
                cnt = sb_type == 3 ? rd16(buf + pb) : rd32(buf + pb);
            }
            if ((uint64_t)off + cnt > size || at + cnt > (size_t)h * (size_t)w) goto out;
            memcpy(pg + at, buf + off, cnt);
            at += cnt;
        }
        if (at != (size_t)h * (size_t)w) goto out;
        ifd = rd32(buf + ifd + 2 + 12 * n);
    }
    rc = page == D ? 0 : 1;
out:
    free(buf);
    fclose(f);
    return rc;
}

static int sc_build_pred(const Dataset *ds, int pi, SliceStats *st, const char *outpath, double *seconds, int *missing_out)
{
    double t0 = ves_clock_sec();
    const int z0 = ds->box[0], nz = ds->box[1] - ds->box[0], y0 = ds->box[2], x0 = ds->box[4];
    const int H = ds->box[3] - ds->box[2], W = ds->box[5] - ds->box[4];
    const size_t row_bytes = (size_t)(W + 7) / 8, plane = (size_t)H * row_bytes;
    const int ncy = (H + SC_CUBE - 1) / SC_CUBE, ncx = (W + SC_CUBE - 1) / SC_CUBE;
    int rc = -1, missing = 0, odd = 0;
    uint8_t *band = (uint8_t *)malloc((size_t)SC_CUBE * plane);
    FILE *f = fopen(outpath, "wb");
    SpiralPredHeader hd;
    if (band == NULL || f == NULL) { sc_log("FAIL: pred %s: cannot open %s", ds->pred_name[pi], outpath); goto out; }
    if ((y0 % SC_CUBE) || (x0 % SC_CUBE) || (z0 % SC_CUBE)) { sc_log("FAIL: pred: the box is not on the 128-voxel cube grid"); goto out; }
    memset(&hd, 0, sizeof hd);
    memcpy(hd.magic, SPIRAL_PRED_MAGIC, 8);
    hd.z0 = z0; hd.nz = nz; hd.y0 = y0; hd.x0 = x0; hd.h = H; hd.w = W; hd.row_bytes = (uint32_t)row_bytes;
    if (fwrite(&hd, sizeof hd, 1, f) != 1) goto wfail;
    for (int bz = 0; bz < nz; bz += SC_CUBE) {
        const int depth = nz - bz < SC_CUBE ? nz - bz : SC_CUBE;
        uint64_t fg[SC_CUBE];
        memset(band, 0, (size_t)depth * plane);
        memset(fg, 0, sizeof fg);
        int c;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : missing, odd)
        for (c = 0; c < ncy * ncx; c++) {
            const int cy = c / ncx, cx = c % ncx;
            char p[SC_PATH + 64];
            uint8_t *vol = (uint8_t *)malloc((size_t)SC_CUBE * SC_CUBE * SC_CUBE);
            uint64_t cfg[SC_CUBE];
            if (vol == NULL) { missing++; continue; }
            snprintf(p, sizeof p, "%s/z%05d_y%05d_x%05d.tif", ds->pred_dir[pi], z0 + bz, y0 + cy * SC_CUBE, x0 + cx * SC_CUBE);
            int r = sc_tiff_stack(p, SC_CUBE, SC_CUBE, SC_CUBE, vol);
            if (r == 1) {                                   /* another layout: libtiff, under its lock */
                Arena_T a = Arena_new();
                uint8_t *v = NULL;
                int D = 0, hh = 0, ww = 0;
                odd++;
                if (TiffIO_load(a, p, &v, &D, &hh, &ww) == 0 && D == SC_CUBE && hh == SC_CUBE && ww == SC_CUBE) {
                    memcpy(vol, v, (size_t)SC_CUBE * SC_CUBE * SC_CUBE);
                    r = 0;
                }
                Arena_dispose(&a);
            }
            if (r != 0) { missing++; free(vol); continue; }
            memset(cfg, 0, sizeof cfg);
            for (int zz = 0; zz < depth; zz++)
                for (int yy = 0; yy < SC_CUBE && cy * SC_CUBE + yy < H; yy++) {
                    const uint8_t *src = vol + ((size_t)zz * SC_CUBE + (size_t)yy) * SC_CUBE;
                    uint8_t *dst = band + (size_t)zz * plane + (size_t)(cy * SC_CUBE + yy) * row_bytes + (size_t)cx * (SC_CUBE / 8);
                    for (int xb = 0; xb < SC_CUBE / 8 && cx * SC_CUBE + xb * 8 < W; xb++) {
                        uint8_t byte = 0;
                        for (int b = 0; b < 8; b++)
                            if (src[xb * 8 + b] && cx * SC_CUBE + xb * 8 + b < W) { byte |= (uint8_t)(1u << b); cfg[zz]++; }
                        dst[xb] = byte;
                    }
                }
#pragma omp critical(sc_fg)
            for (int zz = 0; zz < depth; zz++) fg[zz] += cfg[zz];
            free(vol);
        }
        if (fwrite(band, plane, (size_t)depth, f) != (size_t)depth) goto wfail;
        for (int zz = 0; zz < depth; zz++) st[bz + zz].pred_px[pi] = fg[zz];
        sc_log("pred %s: z %d..%d done (%d of %d slices), %d cubes missing so far, %.0f s", ds->pred_name[pi], z0 + bz,
               z0 + bz + depth - 1, bz + depth, nz, missing, ves_clock_sec() - t0);
    }
    if (fclose(f) != 0) { f = NULL; goto wfail; }
    f = NULL;
    if (odd) sc_log("pred %s: %d cube files read through libtiff (not the plain strip layout)", ds->pred_name[pi], odd);
    *seconds = ves_clock_sec() - t0;
    *missing_out = missing;
    rc = 0;
    goto out;
wfail:
    sc_log("FAIL: pred %s: write error on %s", ds->pred_name[pi], outpath);
out:
    if (f) fclose(f);
    free(band);
    return rc;
}

/* ------------------------------------------------------------------------------------------------- summaries */
static int sc_json_escape_path(FILE *f, const char *s)
{
    fputc('"', f);
    for (; *s; s++) {
        if (*s == '\\') fputc('/', f);
        else if (*s == '"') fputs("\\\"", f);
        else if ((unsigned char)*s >= 0x20) fputc(*s, f);
    }
    return fputc('"', f) == EOF ? -1 : 0;
}

static int sc_write_slices(const Dataset *ds, const SliceStats *st, const char *path)
{
    char tmp[SC_PATH + 16];
    snprintf(tmp, sizeof tmp, "%s.partial", path);
    FILE *f = fopen(tmp, "wb");
    if (f == NULL) return -1;
    fprintf(f, "{\"schema\": \"spiral-cache-slices-v1\", \"z0\": %d, \"columns\": [\"z\", \"segments\", \"length_vox\", "
               "\"reversed_length_vox\", \"bad_normal_segments\"", ds->box[0]);
    for (int p = 0; p < ds->npred; p++) fprintf(f, ", \"pred_%s_px\"", ds->pred_name[p]);
    fprintf(f, "],\n \"doc\": \"reversed = mesh length whose render normal (inward) points away from the axis point at that z "
               "(more than %.0f vox from it)\",\n \"rows\": [\n", SC_AXIS_NEAR);
    const int nz = ds->box[1] - ds->box[0];
    for (int i = 0; i < nz; i++) {
        fprintf(f, "  [%d, %llu, %.1f, %.1f, %llu", ds->box[0] + i, (unsigned long long)st[i].segs, st[i].len, st[i].rev,
                (unsigned long long)st[i].badn);
        for (int p = 0; p < ds->npred; p++) fprintf(f, ", %llu", (unsigned long long)st[i].pred_px[p]);
        fprintf(f, "]%s\n", i + 1 < nz ? "," : "");
    }
    fprintf(f, " ]\n}\n");
    if (fclose(f) != 0) return -1;
    return sc_rename(tmp, path);
}

/* the previous slices.json (a resumed build keeps the parts it does not redo): rows of the same shape only */
static void sc_read_slices(const Dataset *ds, SliceStats *st, const char *path, int mesh_ok, const int *pred_ok)
{
    Arena_T a = Arena_new();
    const JsonValue *j = Json_parse_file(a, path, NULL);
    const JsonValue *rows = j ? Json_object_get(j, "rows") : NULL;
    const int nz = ds->box[1] - ds->box[0];
    if (rows && (int)Json_array_len(rows) == nz)
        for (int i = 0; i < nz; i++) {
            const JsonValue *r = Json_array_get(rows, (size_t)i);
            if ((int)Json_array_len(r) != 5 + ds->npred) break;
            if (mesh_ok) {
                st[i].segs = (uint64_t)Json_as_double(Json_array_get(r, 1), 0);
                st[i].len = Json_as_double(Json_array_get(r, 2), 0);
                st[i].rev = Json_as_double(Json_array_get(r, 3), 0);
                st[i].badn = (uint64_t)Json_as_double(Json_array_get(r, 4), 0);
            }
            for (int p = 0; p < ds->npred; p++)
                if (pred_ok[p]) st[i].pred_px[p] = (uint64_t)Json_as_double(Json_array_get(r, 5 + (size_t)p), 0);
        }
    Arena_dispose(&a);
}

static int sc_write_meta(const Dataset *ds, const char *path, const SliceStats *st, double mesh_s, const double *pred_s,
                         const int *pred_missing, double total_s)
{
    char tmp[SC_PATH + 16];
    uint64_t sz = 0, segs = 0;
    int64_t mt = 0;
    double len = 0, rev = 0;
    const int nz = ds->box[1] - ds->box[0];
    for (int i = 0; i < nz; i++) { segs += st[i].segs; len += st[i].len; rev += st[i].rev; }
    snprintf(tmp, sizeof tmp, "%s.partial", path);
    FILE *f = fopen(tmp, "wb");
    if (f == NULL) return -1;
    fprintf(f, "{\n \"schema\": \"%s\",\n \"id\": \"%s\",\n \"dataset\": ", SPIRAL_CACHE_SCHEMA, ds->id);
    sc_json_escape_path(f, ds->path);
    fprintf(f, ",\n \"box_l0_zyx\": [%d, %d, %d, %d, %d, %d],\n", ds->box[0], ds->box[1], ds->box[2], ds->box[3], ds->box[4], ds->box[5]);
    fprintf(f, " \"seg_record_bytes\": %d,\n \"mesh\": {\"vmesh\": ", (int)sizeof(SpiralSeg));
    sc_json_escape_path(f, ds->vmesh);
    sc_file_info(ds->vmesh, &sz, &mt);
    fprintf(f, ", \"bytes\": %llu, \"mtime\": %lld, \"segments\": %llu, \"length_vox\": %.0f, \"reversed_length_vox\": %.0f, "
               "\"seconds\": %.0f, \"complete\": true},\n \"pred\": [", (unsigned long long)sz, (long long)mt,
            (unsigned long long)segs, len, rev, mesh_s);
    for (int p = 0; p < ds->npred; p++) {
        fprintf(f, "%s\n  {\"name\": \"%s\", \"cubes\": ", p ? "," : "", ds->pred_name[p]);
        sc_json_escape_path(f, ds->pred_dir[p]);
        fprintf(f, ", \"file\": \"pred_%s.bits\", \"missing_cubes\": %d, \"seconds\": %.0f, \"complete\": true}",
                ds->pred_name[p], pred_missing[p], pred_s[p]);
    }
    fprintf(f, "\n ],\n \"axis_csv\": ");
    sc_json_escape_path(f, ds->axis);
    fprintf(f, ",\n \"built_by\": \"src/tools/spiral_cache.c\",\n \"seconds\": %.0f\n}\n", total_s);
    if (fclose(f) != 0) return -1;
    return sc_rename(tmp, path);
}

/* ------------------------------------------------------------------------------------------------- build */
static int sc_part_done(const char *marker)
{
    FILE *f = fopen(marker, "rb");
    if (f == NULL) return 0;
    fclose(f);
    return 1;
}

/* a marker file whose first line is `text` (a part built by this version) */
static int sc_part_is(const char *marker, const char *text)
{
    char line[256] = {0};
    FILE *f = fopen(marker, "rb");
    if (f == NULL) return 0;
    if (fgets(line, sizeof line, f) == NULL) line[0] = '\0';
    fclose(f);
    line[strcspn(line, "\r\n")] = '\0';
    return strcmp(line, text) == 0;
}

/* the files of a cache folder this tool wrote (z*.seg), then the folder: never anything else */
static int sc_remove_seg_dir(const char *dir)
{
    int fails = 0;
#ifdef _WIN32
    char pat[SC_PATH + 16], p[SC_PATH + 300];
    WIN32_FIND_DATAA fd;
    snprintf(pat, sizeof pat, "%s/z*.seg", dir);
    HANDLE h = FindFirstFileA(pat, &fd);
    if (h != INVALID_HANDLE_VALUE) {
        do {
            snprintf(p, sizeof p, "%s/%s", dir, fd.cFileName);
            if (!DeleteFileA(p)) fails++;
        } while (FindNextFileA(h, &fd));
        FindClose(h);
    }
    if (!RemoveDirectoryA(dir)) fails++;
#else
    (void)dir;
    fails++;
#endif
    return fails ? -1 : 0;
}

static int sc_touch(const char *marker, const char *text)
{
    FILE *f = fopen(marker, "wb");
    if (f == NULL) return -1;
    fputs(text, f);
    return fclose(f);
}

static int sc_build(const Dataset *ds)
{
    double t0 = ves_clock_sec(), mesh_s = 0, pred_s[SC_MAX_PRED] = {0};
    int pred_missing[SC_MAX_PRED] = {0}, pred_ok[SC_MAX_PRED] = {0}, rc = -1;
    const int nz = ds->box[1] - ds->box[0];
    char p[SC_PATH + 64], q[SC_PATH + 64], marker[SC_PATH + 64];
    Axis ax;
    SliceStats *st = (SliceStats *)calloc((size_t)nz, sizeof *st);
    if (st == NULL) return -1;
    if (sc_load_axis(ds->axis, &ax) != 0) { sc_log("FAIL: no axis rows in %s", ds->axis); free(st); return -1; }
    if (sc_mkdirs(ds->cache) != 0) { sc_log("FAIL: cannot create %s", ds->cache); goto out; }
    snprintf(p, sizeof p, "%s/README.md", ds->cache);
    if (!sc_part_done(p)) {
        FILE *f = fopen(p, "wb");
        if (f) {
            fprintf(f, "# %s: spiral inspector slice cache\n\nMade by `spiral_cache.exe --build` (src/tools/spiral_cache.c) from "
                       "the dataset `%s`, for spiral_inspector.exe. Tier: **REBUILDABLE** (delete when space is needed; the "
                       "inspector shows the CT without it and says the cache is missing). Format: "
                       "src/common/spiral_cache_format.h. Nothing else reads it.\n", ds->id, ds->path);
            fclose(f);
        }
    }
    snprintf(marker, sizeof marker, "%s/mesh.done", ds->cache);
    int mesh_ok = sc_part_is(marker, SPIRAL_MESH_VERSION);
    if (!mesh_ok && sc_part_done(marker)) {
        /* cut another way (an earlier version): rebuilt, and its folder replaced once the new one is complete */
        char old_dir[SC_PATH + 64], stale[SC_PATH + 64];
        snprintf(old_dir, sizeof old_dir, "%s/mesh", ds->cache);
        snprintf(stale, sizeof stale, "%s/mesh.stale", ds->cache);
        sc_log("mesh: %s is not %s: re-cutting the mesh", marker, SPIRAL_MESH_VERSION);
        if (sc_is_dir(stale) && sc_remove_seg_dir(stale) != 0) { sc_log("FAIL: cannot clear %s", stale); goto out; }
        if (sc_is_dir(old_dir) && sc_rename(old_dir, stale) != 0) { sc_log("FAIL: cannot move %s aside", old_dir); goto out; }
        if (ves_unlink(marker) != 0) { sc_log("FAIL: cannot remove %s", marker); goto out; }
    }
    for (int i = 0; i < ds->npred; i++) {
        snprintf(q, sizeof q, "%s/pred_%s.done", ds->cache, ds->pred_name[i]);
        pred_ok[i] = sc_part_done(q);
    }
    snprintf(p, sizeof p, "%s/slices.json", ds->cache);
    sc_read_slices(ds, st, p, mesh_ok, pred_ok);
    if (!mesh_ok) {
        snprintf(p, sizeof p, "%s/mesh.partial", ds->cache);
        snprintf(q, sizeof q, "%s/mesh", ds->cache);
        if (sc_is_dir(q)) { sc_log("FAIL: %s exists without mesh.done: move it aside first (nothing is deleted here)", q); goto out; }
        for (int i = 0; i < nz; i++) { st[i].segs = st[i].badn = 0; st[i].len = st[i].rev = 0; }
        if (sc_build_mesh(ds, &ax, st, p, &mesh_s) != 0) goto out;
        if (sc_rename(p, q) != 0) { sc_log("FAIL: cannot rename %s -> %s", p, q); goto out; }
        if (sc_touch(marker, SPIRAL_MESH_VERSION "\n") != 0) goto out;
        snprintf(p, sizeof p, "%s/mesh.stale", ds->cache);
        if (sc_is_dir(p)) sc_log("mesh: removing the previous cut %s: %s", p, sc_remove_seg_dir(p) == 0 ? "done" : "FAILED (left in place)");
        snprintf(p, sizeof p, "%s/slices.json", ds->cache);
        if (sc_write_slices(ds, st, p) != 0) sc_log("slices.json could not be written (continuing)");
    } else sc_log("mesh: already built (%s)", marker);
    for (int i = 0; i < ds->npred; i++) {
        snprintf(marker, sizeof marker, "%s/pred_%s.done", ds->cache, ds->pred_name[i]);
        if (pred_ok[i]) { sc_log("pred %s: already built", ds->pred_name[i]); continue; }
        snprintf(p, sizeof p, "%s/pred_%s.bits.partial", ds->cache, ds->pred_name[i]);
        snprintf(q, sizeof q, "%s/pred_%s.bits", ds->cache, ds->pred_name[i]);
        if (sc_build_pred(ds, i, st, p, &pred_s[i], &pred_missing[i]) != 0) goto out;
        if (sc_rename(p, q) != 0 || sc_touch(marker, "complete\n") != 0) { sc_log("FAIL: cannot publish %s", q); goto out; }
        pred_ok[i] = 1;
        snprintf(p, sizeof p, "%s/slices.json", ds->cache);
        if (sc_write_slices(ds, st, p) != 0) sc_log("slices.json could not be written (continuing)");
    }
    snprintf(p, sizeof p, "%s/slices.json", ds->cache);
    if (sc_write_slices(ds, st, p) != 0) { sc_log("FAIL: cannot write %s", p); goto out; }
    snprintf(p, sizeof p, "%s/meta.json", ds->cache);
    if (sc_write_meta(ds, p, st, mesh_s, pred_s, pred_missing, ves_clock_sec() - t0) != 0) { sc_log("FAIL: cannot write %s", p); goto out; }
    rc = 0;
out:
    sc_free_axis(&ax);
    free(st);
    return rc;
}

static int sc_status(const Dataset *ds)
{
    char p[SC_PATH + 64];
    snprintf(p, sizeof p, "%s/mesh.done", ds->cache);
    printf("dataset %s (%s)\ncache %s\n  mesh: %s\n", ds->id, ds->path, ds->cache, sc_part_done(p) ? "built" : "missing");
    for (int i = 0; i < ds->npred; i++) {
        snprintf(p, sizeof p, "%s/pred_%s.done", ds->cache, ds->pred_name[i]);
        printf("  pred %s: %s\n", ds->pred_name[i], sc_part_done(p) ? "built" : "missing");
    }
    snprintf(p, sizeof p, "%s/meta.json", ds->cache);
    printf("  meta.json: %s\n", sc_part_done(p) ? "present" : "missing");
    return 0;
}

/* ------------------------------------------------------------------------------------------------- selftest */
static int st_fail(const char *what, int *fails)
{
    fprintf(stderr, "  spiral_cache selftest: FAIL %s\n", what);
    (*fails)++;
    return 0;
}

static int sc_selftest(void)
{
    int fails = 0;
    char dir[512], p[1024];
    if (ves_selftest_dir(dir, sizeof dir, "spiral_cache") != 0) return 1;
    /* 1. the cut of one face: a vertical triangle across z 10..12 */
    {
        float A[3] = {9.5f, 0, 0}, B[3] = {12.5f, 0, 10}, C[3] = {12.5f, 10, 0};
        double ta[2] = {0, 0}, tb[2] = {10, 0}, tc[2] = {0, 10};
        SegVec sv = {0};
        sc_cut_face(A, B, C, ta, tb, tc, 7u, 0, 100, 1, &sv);         /* faces at 1 + 128 k: none in 10..12 */
        if (sv.n != 3 || sv.v[0].z != 10 || sv.v[2].z != 12) st_fail("face cut: planes 10, 11, 12", &fails);
        for (size_t i = 0; i < sv.n; i++) {
            const SpiralSeg *s = &sv.v[i].s;
            double t = (sv.v[i].z + (double)SPIRAL_PLANE_OFFSET - 9.5) / 3.0;   /* the way from A to B / C */
            if (fabs(s->a[1] - 10 * t) > 1e-4 || fabs(s->b[0] - 10 * t) > 1e-4 || fabs(s->uva[0] - 10 * t) > 1e-4 ||
                fabs(s->uvb[1] - 10 * t) > 1e-4 || s->face != 7u) st_fail("face cut: crossings and UV", &fails);
        }
        free(sv.v);
        /* a vertex exactly on an integer z sits below that slice's plane (z + 0.01): z 10..12.5 cuts 10, 11, 12 */
        float A2[3] = {10.0f, 0, 0};
        SegVec s2 = {0};
        sc_cut_face(A2, B, C, ta, tb, tc, 0u, 0, 100, 1, &s2);
        if (s2.n != 3 || s2.v[0].z != 10) st_fail("face cut: a vertex on an integer z", &fails);
        free(s2.v);
    }
    /* 1b. charts stop short of a cube face (z = 20; inset into their owned boxes, as on PHerc0211 fix2): slice 19 cuts
     * the chart below at 19.01; the face slice 20 cuts the chart above at 20.5 and flags it SEAM; were 20 not a face
     * (plane 20.01) nothing would cut it */
    {
        float A[3] = {19.0f, 0, 0}, B[3] = {19.75f, 0, 10}, C[3] = {19.75f, 10, 0};
        float D2[3] = {20.25f, 0, 10}, E[3] = {20.25f, 10, 0}, G[3] = {21.0f, 10, 10};
        double t0[2] = {0, 0}, t1[2] = {10, 0}, t2[2] = {0, 10}, t3[2] = {10, 10};
        SegVec lo = {0}, hi = {0}, flat = {0};
        sc_cut_face(A, B, C, t0, t1, t2, 0u, 0, 100, 20, &lo);
        sc_cut_face(D2, E, G, t1, t2, t3, 1u, 0, 100, 20, &hi);
        sc_cut_face(D2, E, G, t1, t2, t3, 1u, 0, 100, 1, &flat);
        if (lo.n != 1 || lo.v[0].z != 19 || (lo.v[0].s.flags & SPIRAL_SEG_SEAM) || hi.n != 1 || hi.v[0].z != 20 ||
            !(hi.v[0].s.flags & SPIRAL_SEG_SEAM) || flat.n != 0)
            st_fail("cube faces: the seam slice cuts the chart above at z + 0.5", &fails);
        free(lo.v); free(hi.v); free(flat.v);
    }
    /* 2. a cylinder r = 50 around (y 100, x 100), z 10..40, UV = (arc length, z): the cut follows the circle, the UV
     * matches the arc, and with the UV running counter-clockwise the render normal -dP/du x dP/dv points at the axis */
    {
        const int na = 360, nzr = 31;
        const double R = 50.0, cy = 100.0, cx = 100.0;
        size_t nv = (size_t)na * nzr, nf = (size_t)2 * na * (nzr - 1);
        float *V = (float *)malloc(nv * 3 * sizeof(float));
        double *UV = (double *)malloc(nv * 2 * sizeof(double));
        int32_t *F = (int32_t *)malloc(nf * 3 * sizeof(int32_t)), *ch = (int32_t *)malloc(nv * sizeof(int32_t));
        size_t k = 0;
        for (int j = 0; j < nzr; j++)
            for (int i = 0; i < na; i++) {
                double th = 2.0 * 3.14159265358979323846 * i / na;
                size_t v = (size_t)j * na + (size_t)i;
                V[3 * v] = (float)(10.5 + j); V[3 * v + 1] = (float)(cy + R * sin(th)); V[3 * v + 2] = (float)(cx + R * cos(th));
                UV[2 * v] = R * th; UV[2 * v + 1] = 10.5 + j;
                ch[v] = 5;
            }
        for (int j = 0; j + 1 < nzr; j++)
            for (int i = 0; i < na; i++) {
                int32_t a = j * na + i, b = j * na + (i + 1) % na, c = (j + 1) * na + i, d = (j + 1) * na + (i + 1) % na;
                if ((i + 1) % na == 0) continue;            /* an open seam at th = 0: the UV does not wrap */
                F[3 * k] = a; F[3 * k + 1] = b; F[3 * k + 2] = d; k++;
                F[3 * k] = a; F[3 * k + 1] = d; F[3 * k + 2] = c; k++;
            }
        nf = k;
        char vm[1024], ci[1024], cache[1024], axis[1024];
        snprintf(vm, sizeof vm, "%s/cyl.vmesh", dir);
        snprintf(ci, sizeof ci, "%s/cyl_chart.i32", dir);
        snprintf(cache, sizeof cache, "%s/cache", dir);
        snprintf(axis, sizeof axis, "%s/axis.csv", dir);
        FILE *f = fopen(ci, "wb");
        if (f) { fwrite(ch, sizeof(int32_t), nv, f); fclose(f); }
        f = fopen(axis, "wb");
        if (f) { fprintf(f, "# test\nZ_l0,y_l0,x_l0\n0,100,100\n64,100,100\n"); fclose(f); }
        if (MeshBin_write_uv64(vm, V, nv, F, nf, UV) != 0) st_fail("write the cylinder", &fails);
        Dataset ds;
        memset(&ds, 0, sizeof ds);
        snprintf(ds.id, sizeof ds.id, "selftest");
        snprintf(ds.vmesh, sizeof ds.vmesh, "%s", vm);
        snprintf(ds.chart, sizeof ds.chart, "%s", ci);
        snprintf(ds.axis, sizeof ds.axis, "%s", axis);
        snprintf(ds.cache, sizeof ds.cache, "%s", cache);
        int box[6] = {0, 64, 0, 256, 0, 256};
        memcpy(ds.box, box, sizeof box);
        /* 3. predictions: two cubes of 128^3 TIFFs, a ball in the first, the second missing */
        snprintf(ds.pred_dir[0], SC_PATH, "%s/cubes", dir);
        snprintf(ds.pred_name[0], 32, "fixed");
        ds.npred = 1;
        ds.box[1] = 128;
        {
            uint8_t *vol = (uint8_t *)calloc((size_t)128 * 128 * 128, 1);
            for (int z = 0; z < 128; z++) for (int y = 0; y < 128; y++) for (int x = 0; x < 128; x++)
                if ((z - 64) * (z - 64) + (y - 50) * (y - 50) + (x - 70) * (x - 70) < 400) vol[((size_t)z * 128 + (size_t)y) * 128 + (size_t)x] = 255;
            snprintf(p, sizeof p, "%s/cubes/z00000_y00000_x00000.tif", dir);
            ves_ensure_parent_dir(p);
            if (TiffIO_save(p, vol, 128, 128, 128) != 0) st_fail("write a cube TIFF", &fails);
            uint8_t *back = (uint8_t *)malloc((size_t)128 * 128 * 128);
            if (sc_tiff_stack(p, 128, 128, 128, back) != 0 || memcmp(back, vol, (size_t)128 * 128 * 128) != 0)
                st_fail("the plain-strip TIFF reader == TiffIO_save", &fails);
            free(back);
            if (sc_build(&ds) != 0) st_fail("build", &fails);
            snprintf(p, sizeof p, "%s/pred_fixed.bits", cache);
            FILE *pf = fopen(p, "rb");
            SpiralPredHeader ph;
            int ok = pf && fread(&ph, sizeof ph, 1, pf) == 1 && memcmp(ph.magic, SPIRAL_PRED_MAGIC, 8) == 0 && ph.nz == 128 &&
                     ph.h == 256 && ph.w == 256 && ph.row_bytes == 32;
            if (ok) {
                uint8_t *planes = (uint8_t *)malloc((size_t)128 * 256 * 32);
                ok = fread(planes, (size_t)256 * 32, 128, pf) == 128;
                for (int z = 0; ok && z < 128; z++) for (int y = 0; ok && y < 256; y++) for (int x = 0; ok && x < 256; x++) {
                    int bit = (planes[(size_t)z * 256 * 32 + (size_t)y * 32 + (size_t)(x >> 3)] >> (x & 7)) & 1;
                    int want = y < 128 && x < 128 && vol[((size_t)z * 128 + (size_t)y) * 128 + (size_t)x] != 0;
                    if (bit != want) ok = 0;
                }
                free(planes);
            }
            if (pf) fclose(pf);
            if (!ok) st_fail("pred bit planes == the cube (and zeros where a cube is missing)", &fails);
            free(vol);
        }
        /* the mesh slices */
        int nseg = 0, nmark = 0, inward = 0, bad = 0;
        for (int z = 11; z <= 39; z++) {
            snprintf(p, sizeof p, "%s/mesh/z%05d.seg", cache, z);
            FILE *sf = fopen(p, "rb");
            SpiralSegHeader hd;
            SpiralSeg s;
            if (sf == NULL || fread(&hd, sizeof hd, 1, sf) != 1 || memcmp(hd.magic, SPIRAL_SEG_MAGIC, 4) != 0 || hd.z != z) {
                bad++;
                if (sf) fclose(sf);
                continue;
            }
            while (fread(&s, sizeof s, 1, sf) == 1) {
                if (s.flags & SPIRAL_SEG_CHART) {
                    int32_t c;
                    memcpy(&c, &s.a[0], sizeof c);
                    if (c != 5) bad++;
                    nmark++;
                    continue;
                }
                nseg++;
                for (int e = 0; e < 2; e++) {
                    const float *xy = e ? s.b : s.a, *uv = e ? s.uvb : s.uva;
                    double r = hypot(xy[0] - cy, xy[1] - cx), th = atan2(xy[0] - cy, xy[1] - cx);
                    if (th < 0) th += 2 * 3.14159265358979323846;
                    if (fabs(r - R) > 0.05 || fabs(uv[1] - (z + SPIRAL_PLANE_OFFSET)) > 1e-3 || fabs(uv[0] - R * th) > 0.05 * R) bad++;
                }
                double my = 0.5 * (s.a[0] + s.b[0]) - cy, mx = 0.5 * (s.a[1] + s.b[1]) - cx;
                if (s.flags & SPIRAL_SEG_NORMAL_OK && -(my * s.n[1] + mx * s.n[0]) > 0.9 * 127 * hypot(my, mx)) inward++;
            }
            fclose(sf);
        }
        if (bad) st_fail("mesh slices: headers, charts, crossings on the circle, UV = arc", &fails);
        if (nseg != 29 * (2 * (na - 1)) || nmark != 29) {
            char m[128];
            snprintf(m, sizeof m, "mesh slices: %d segments (want %d), %d markers (want 29)", nseg, 29 * 2 * (na - 1), nmark);
            st_fail(m, &fails);
        }
        if (inward != nseg) st_fail("render normals point at the axis on a counter-clockwise UV", &fails);
        /* a second build finds everything done */
        if (sc_build(&ds) != 0) st_fail("rebuild is a no-op", &fails);
        snprintf(p, sizeof p, "%s/meta.json", cache);
        if (!sc_part_done(p)) st_fail("meta.json", &fails);
        free(V); free(UV); free(F); free(ch);
    }
    /* 4. the axis table */
    {
        Axis ax = {0};
        snprintf(p, sizeof p, "%s/axis2.csv", dir);
        FILE *f = fopen(p, "wb");
        if (f) { fprintf(f, "# c\nZ_l0,y_l0,x_l0\n100,10,20\n200,30,60\n"); fclose(f); }
        double y = 0, x = 0;
        if (sc_load_axis(p, &ax) != 0 || ax.n != 2) st_fail("axis rows", &fails);
        sc_axis_at(&ax, 150, &y, &x);
        if (fabs(y - 20) > 1e-9 || fabs(x - 40) > 1e-9) st_fail("axis interpolation", &fails);
        sc_axis_at(&ax, 50, &y, &x);
        if (fabs(y - 10) > 1e-9) st_fail("axis held below its first row", &fails);
        sc_free_axis(&ax);
    }
    fprintf(stderr, "spiral_cache selftest: %d failure(s)\n", fails);
    if (fails == 0) ves_selftest_clean(dir);
    return fails;
}

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IOLBF, 1 << 16);
    if (argc == 2 && strcmp(argv[1], "--selftest") == 0) {
        int f = sc_selftest();
        printf("[spiral_cache] %s\n", f ? "FAIL" : "selftest PASS");
        return f ? 1 : 0;
    }
    if (argc == 3 && (strcmp(argv[1], "--build") == 0 || strcmp(argv[1], "--status") == 0)) {
        Dataset ds;
        if (sc_load_dataset(argv[2], &ds) != 0) { printf("[spiral_cache] FAIL\n"); return 1; }
        if (strcmp(argv[1], "--status") == 0) return sc_status(&ds);
        sc_log("build %s -> %s (box z %d-%d y %d-%d x %d-%d; %d predictions; %d threads)", ds.id, ds.cache, ds.box[0], ds.box[1],
               ds.box[2], ds.box[3], ds.box[4], ds.box[5], ds.npred,
#ifdef _OPENMP
               omp_get_max_threads()
#else
               1
#endif
        );
        int rc = sc_build(&ds);
        printf("[spiral_cache] %s\n", rc == 0 ? "DONE" : "FAIL");
        return rc == 0 ? 0 : 1;
    }
    fprintf(stderr, "usage: spiral_cache --build <dataset.json> | --status <dataset.json> | --selftest\n");
    return 2;
}
