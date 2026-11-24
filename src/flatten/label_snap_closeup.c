/* label_snap_closeup.c -- a close-up's one-voxel tifxyz through the C snapper (see label_snap_closeup.h). Mirrors
 * scripts/ink/label_snap_closeups.py's prep (read_tifxyz, valid_vertices, mask_of, recto_side), its snap stage
 * (snap_segment.py, here label_snap_seg.c) and its native stage (nearest_fill, transfer_band) by name. */

#include "label_snap_closeup.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "../common/json_read.h"
#include "../common/pipeline_constants.h"
#include "../common/tiff_io.h"
#include "../common/ves_platform.h"

#define NATIVE_ROWS 256          /* native rows read at once */

/* ------------------------------------------------------------------ small helpers */

static int vc3d_valid(float x, float y, float z)
{
    return isfinite(x) && isfinite(y) && isfinite(z) && x != -1.f && y != -1.f && z != -1.f && z > 0;
}

static int file_exists(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    fclose(f);
    return 1;
}

static int copy_file(const char *src, const char *dst)
{
    FILE *a = fopen(src, "rb");
    if (!a) return -1;
    FILE *b = fopen(dst, "wb");
    if (!b) {
        fclose(a);
        return -1;
    }
    char buf[1 << 16];
    size_t n;
    int rc = 0;
    while ((n = fread(buf, 1, sizeof buf, a)) > 0)
        if (fwrite(buf, 1, n, b) != n) {
            rc = -1;
            break;
        }
    fclose(a);
    if (fclose(b) != 0) rc = -1;
    return rc;
}

static char *read_text(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *s = n >= 0 ? (char *)malloc((size_t)n + 1) : NULL;
    if (s && fread(s, 1, (size_t)n, f) != (size_t)n) {
        free(s);
        s = NULL;
    }
    if (s) s[n] = 0;
    fclose(f);
    return s;
}

static const char *base_name(const char *path, char *buf, size_t len)
{
    const char *e = path + strlen(path);
    while (e > path && (e[-1] == '/' || e[-1] == '\\')) e--;
    const char *s = e;
    while (s > path && s[-1] != '/' && s[-1] != '\\') s--;
    size_t n = (size_t)(e - s) < len - 1 ? (size_t)(e - s) : len - 1;
    memcpy(buf, s, n);
    buf[n] = 0;
    return buf;
}

static void json_str(FILE *f, const char *s)
{
    fputc('"', f);
    for (; s && *s; s++) {
        const unsigned char ch = (unsigned char)*s;
        if (ch == '"' || ch == '\\') fprintf(f, "\\%c", ch);
        else if (ch < 0x20) fprintf(f, "\\u%04x", ch);
        else fputc(ch, f);
    }
    fputc('"', f);
}

/* a number in the shortest of %.15g / %.16g / %.17g that reads back the same */
static void json_num(FILE *f, double v)
{
    if (!isfinite(v)) {
        fputs("null", f);
        return;
    }
    char b[64];
    for (int p = 15; p <= 17; p++) {
        snprintf(b, sizeof b, "%.*g", p, v);
        if (strtod(b, NULL) == v) break;
    }
    fputs(b, f);
}

static void json_emit(FILE *f, const JsonValue *v, int depth)
{
    switch (Json_type(v)) {
    case JSON_NULL: fputs("null", f); break;
    case JSON_BOOL: fputs(Json_as_bool(v, 0) ? "true" : "false", f); break;
    case JSON_NUMBER: json_num(f, Json_as_double(v, 0)); break;
    case JSON_STRING: json_str(f, Json_as_string(v)); break;
    case JSON_ARRAY: {
        fputc('[', f);
        for (size_t i = 0; i < Json_array_len(v); i++) {
            if (i) fputs(", ", f);
            json_emit(f, Json_array_get(v, i), depth + 1);
        }
        fputc(']', f);
        break;
    }
    case JSON_OBJECT: {
        fputs("{", f);
        for (size_t i = 0; i < Json_object_len(v); i++) {
            fprintf(f, "%s\n%*s", i ? "," : "", 2 * (depth + 1), "");
            json_str(f, Json_object_key(v, i));
            fputs(": ", f);
            json_emit(f, Json_object_value_at(v, i), depth + 1);
        }
        fprintf(f, "\n%*s}", 2 * depth, "");
        break;
    }
    }
}

/* ------------------------------------------------------------------ plane readers (rows, or the whole image) */

typedef struct {
    TiffRowReader rd;
    int           rows;          /* 1: row access; 0: the whole image is in full / full8 */
    float        *full;
    uint8_t      *full8;
    int           W, H, bytes;
} Plane;

static int plane_open(Arena_T arena, const char *path, int bytes, Plane *p)
{
    memset(p, 0, sizeof *p);
    p->bytes = bytes;
    if (TiffIO_rows_open(arena, path, &p->rd) == 0 && p->rd.px_bytes == bytes) {
        p->rows = 1;
        p->W = p->rd.W;
        p->H = p->rd.H;
        return 0;
    }
    if (p->rd.f) TiffIO_rows_close(&p->rd);
    memset(&p->rd, 0, sizeof p->rd);
    if (bytes == 4) {
        if (TiffIO_load_float2d(arena, path, &p->full, &p->W, &p->H) != 0) return -1;
    } else {
        int D = 0;
        if (TiffIO_load(arena, path, &p->full8, &D, &p->H, &p->W) != 0) return -1;
    }
    return 0;
}

static int plane_row(Plane *p, int y, void *dst)
{
    if (p->rows) return p->bytes == 4 ? TiffIO_rows_read_f32(&p->rd, y, 0, p->W, (float *)dst)
                                      : TiffIO_rows_read(&p->rd, y, 0, p->W, (uint8_t *)dst);
    if (p->bytes == 4) memcpy(dst, p->full + (size_t)y * (size_t)p->W, (size_t)p->W * sizeof(float));
    else memcpy(dst, p->full8 + (size_t)y * (size_t)p->W, (size_t)p->W);
    return 0;
}

static void plane_close(Plane *p)
{
    if (p->rows) TiffIO_rows_close(&p->rd);
    p->rows = 0;
}

/* ------------------------------------------------------------------ the feature transform (scipy) */

/* _VoronoiFT along one line of length len: f0/f1 = the features' coordinates at the line's positions (f0 < 0: none),
 * d = the line's axis (0: the line runs along rows, 1: along columns), coor = the fixed coordinate of the other axis */
static void voronoi_ft(int32_t *f0, int32_t *f1, int len, int d, int coor, int32_t *g)
{
    int l = -1;
    for (int ii = 0; ii < len; ii++) {
        if (f0[ii] < 0) continue;
        const double fd = d == 0 ? f0[ii] : f1[ii];
        const double tw = d == 0 ? (double)f1[ii] - coor : (double)f0[ii] - coor;
        const double wR = 0.0 + tw * tw;
        while (l >= 1) {
            const int idx1 = g[l], idx2 = g[l - 1];
            const double f1d = d == 0 ? f0[idx1] : f1[idx1];
            const double a = f1d - (d == 0 ? f0[idx2] : f1[idx2]);
            const double b = fd - f1d;
            const double c = a + b;
            const double tu = d == 0 ? (double)f1[idx2] - coor : (double)f0[idx2] - coor;
            const double tv = d == 0 ? (double)f1[idx1] - coor : (double)f0[idx1] - coor;
            const double uR = 0.0 + tu * tu, vR = 0.0 + tv * tv;
            const double cv = c * vR, bu = b * uR, aw = a * wR, ab = a * b;
            const double abc = ab * c;
            if (cv - bu - aw - abc <= 0.0) break;
            --l;
        }
        ++l;
        g[l] = ii;
    }
    const int maxl = l;
    if (maxl < 0) return;
    /* the query (into scratch: the line is rewritten in place afterwards) */
    l = 0;
    int32_t *o0 = g + len, *o1 = g + 2 * (size_t)len;     /* output scratch: 3 len ints in g */
    for (int ii = 0; ii < len; ii++) {
        double t0 = d == 0 ? (double)f0[g[l]] - ii : (double)f0[g[l]] - coor;
        double t1 = d == 0 ? (double)f1[g[l]] - coor : (double)f1[g[l]] - ii;
        double delta1 = 0.0 + t0 * t0;
        delta1 += t1 * t1;
        while (l < maxl) {
            t0 = d == 0 ? (double)f0[g[l + 1]] - ii : (double)f0[g[l + 1]] - coor;
            t1 = d == 0 ? (double)f1[g[l + 1]] - coor : (double)f1[g[l + 1]] - ii;
            double delta2 = 0.0 + t0 * t0;
            delta2 += t1 * t1;
            if (delta1 <= delta2) break;
            delta1 = delta2;
            ++l;
        }
        o0[ii] = f0[g[l]];
        o1[ii] = f1[g[l]];
    }
    memcpy(f0, o0, (size_t)len * sizeof(int32_t));
    memcpy(f1, o1, (size_t)len * sizeof(int32_t));
}

void LabelSnapCloseup_feature_transform(Arena_T arena, const uint8_t *have, int h, int w, int32_t *fi, int32_t *fj)
{
    Arena_Mark mk = Arena_save(arena);
    const int mx = h > w ? h : w;
    int32_t *l0 = ARENA_ALLOC(arena, (size_t)mx * sizeof(int32_t)), *l1 = ARENA_ALLOC(arena, (size_t)mx * sizeof(int32_t));
    int32_t *g = ARENA_ALLOC(arena, 3 * (size_t)mx * sizeof(int32_t));
    /* axis 0: down each column, the features (row, column) of the have-pixels, -1 elsewhere */
    for (int c = 0; c < w; c++) {
        for (int r = 0; r < h; r++) {
            const size_t i = (size_t)r * (size_t)w + (size_t)c;
            l0[r] = have[i] ? r : -1;
            l1[r] = c;
        }
        voronoi_ft(l0, l1, h, 0, c, g);
        for (int r = 0; r < h; r++) {
            const size_t i = (size_t)r * (size_t)w + (size_t)c;
            fi[i] = l0[r];
            fj[i] = l1[r];
        }
    }
    /* axis 1: along each row */
    for (int r = 0; r < h; r++) {
        int32_t *a = fi + (size_t)r * (size_t)w, *b = fj + (size_t)r * (size_t)w;
        voronoi_ft(a, b, w, 1, r, g);
    }
    for (size_t i = 0; i < (size_t)h * (size_t)w; i++)
        if (fi[i] < 0) fj[i] = -1;
    Arena_restore(arena, mk);
}

/* ------------------------------------------------------------------ the recto side */

typedef struct {
    double z, y, x;
} AxisRow;

static int cmp_axis(const void *a, const void *b)
{
    const AxisRow *p = (const AxisRow *)a, *q = (const AxisRow *)b;
    if (p->z != q->z) return p->z < q->z ? -1 : 1;
    if (p->y != q->y) return p->y < q->y ? -1 : 1;
    return (p->x > q->x) - (p->x < q->x);
}

/* np.interp(x, xp, fp) */
static double interp(double x, const AxisRow *a, int n, int comp)
{
    const double f0 = comp ? a[0].x : a[0].y, fn = comp ? a[n - 1].x : a[n - 1].y;
    if (x <= a[0].z) return f0;
    if (x >= a[n - 1].z) return fn;
    int lo = 0, hi = n - 1;
    while (hi - lo > 1) {
        const int m = (lo + hi) / 2;
        if (a[m].z <= x) lo = m;
        else hi = m;
    }
    const double y0 = comp ? a[lo].x : a[lo].y, y1 = comp ? a[hi].x : a[hi].y;
    const double dz = a[hi].z - a[lo].z;
    if (dz <= 0) return y0;
    const double slope = (y1 - y0) / dz;
    return slope * (x - a[lo].z) + y0;
}

int LabelSnapCloseup_recto_sign(Arena_T arena, const float *P, const uint8_t *valid, int H, int W, const char *axis_csv,
                                int *sign, double *agree, double *radial)
{
    *sign = 0;
    *agree = *radial = 0;
    FILE *f = fopen(axis_csv, "r");
    if (!f) {
        fprintf(stderr, "label_snap: cannot read the axis %s\n", axis_csv);
        return -1;
    }
    AxisRow *ax = NULL;
    int n = 0, cap = 0;
    char line[512];
    while (fgets(line, sizeof line, f)) {
        const char *s = line;
        while (*s == ' ' || *s == '\t') s++;
        if (!*s || *s == '\n' || *s == '\r' || *s == '#' || ((*s | 32) >= 'a' && (*s | 32) <= 'z')) continue;
        AxisRow r;
        if (sscanf(s, "%lf ,%lf ,%lf", &r.z, &r.y, &r.x) != 3) continue;
        if (n == cap) {
            cap = cap ? 2 * cap : 64;
            AxisRow *t = (AxisRow *)realloc(ax, (size_t)cap * sizeof *ax);
            if (!t) {
                free(ax);
                fclose(f);
                return -1;
            }
            ax = t;
        }
        ax[n++] = r;
    }
    fclose(f);
    if (n < 1) {
        fprintf(stderr, "label_snap: no axis rows in %s\n", axis_csv);
        free(ax);
        return -1;
    }
    qsort(ax, (size_t)n, sizeof *ax, cmp_axis);
    Arena_Mark mk = Arena_save(arena);
    const size_t HW = (size_t)H * (size_t)W;
    float *N = ARENA_ALLOC(arena, HW * 3 * sizeof(float));
    uint8_t *ok = ARENA_ALLOC(arena, HW);
    LabelSnap_vertex_normals(arena, P, valid, H, W, N, ok);
    long n_ok = 0, n_strong = 0, toward_strong = 0, toward_all = 0;
    for (size_t i = 0; i < HW; i++) {
        if (!ok[i]) continue;
        const double qz = P[i * 3], qy = P[i * 3 + 1], qx = P[i * 3 + 2];
        const double ny = N[i * 3 + 1], nx = N[i * 3 + 2];
        const double cy = interp(qz, ax, n, 0), cx = interp(qz, ax, n, 1);
        const double t0 = cy - qy, t1 = cx - qx;
        const double r = sqrt(t0 * t0 + t1 * t1);
        const double dot = ny * t0 + nx * t1;
        const double rad = fabs(dot) / (r > 1e-9 ? r : 1e-9);
        n_ok++;
        toward_all += dot > 0;
        if (rad > 0.5) {
            n_strong++;
            toward_strong += dot > 0;
        }
    }
    Arena_restore(arena, mk);
    free(ax);
    if (!n_ok) return -1;
    const double frac = n_strong ? (double)toward_strong / (double)n_strong : (double)toward_all / (double)n_ok;
    *sign = frac >= 0.5 ? 1 : -1;
    *agree = frac > 1 - frac ? frac : 1 - frac;
    *radial = (double)n_strong / (double)n_ok;
    return 0;
}

/* ------------------------------------------------------------------ the run */

typedef struct {
    double fi, ti;
    int i0, i1;
} Lerp;

/* transfer_band's weights for native index k of a grid sampled every `stride` nodes into n samples */
static Lerp lerp_at(int k, int n, int stride)
{
    Lerp L;
    L.fi = (double)k / (double)stride;
    long i0 = (long)floor(L.fi);
    const long hi = n - 2 > 0 ? n - 2 : 0;
    if (i0 < 0) i0 = 0;
    if (i0 > hi) i0 = hi;
    double t = L.fi - (double)i0;
    if (t < 0) t = 0;
    if (t > 1) t = 1;
    L.i0 = (int)i0;
    L.i1 = i0 + 1 < n - 1 ? (int)i0 + 1 : n - 1;
    L.ti = t;
    return L;
}

/* the displacement (component k) at native (row, col): ((1 - ti) ((1 - tj) a + tj b) + ti ((1 - tj) c + tj d)) in
 * float64, stored float32 */
static float transfer(const float *Dfill, int w3, const Lerp *R, const Lerp *C, int k)
{
    const float a = Dfill[((size_t)R->i0 * (size_t)w3 + (size_t)C->i0) * 3 + (size_t)k];
    const float b = Dfill[((size_t)R->i0 * (size_t)w3 + (size_t)C->i1) * 3 + (size_t)k];
    const float c = Dfill[((size_t)R->i1 * (size_t)w3 + (size_t)C->i0) * 3 + (size_t)k];
    const float d = Dfill[((size_t)R->i1 * (size_t)w3 + (size_t)C->i1) * 3 + (size_t)k];
    const double ua = (1 - C->ti) * (double)a, ub = C->ti * (double)b;
    const double u = ua + ub;
    const double vc = (1 - C->ti) * (double)c, vd = C->ti * (double)d;
    const double v = vc + vd;
    const double ru = (1 - R->ti) * u, rv = R->ti * v;
    return (float)(ru + rv);
}

static int cmp_f32(const void *a, const void *b)
{
    const float x = *(const float *)a, y = *(const float *)b;
    return (x > y) - (x < y);
}

static int closeup_run_vol(const char *mesh_dir, const LabelSnapVol *vol, const char *volume_name, const char *axis_csv,
                           const char *out_dir, const char *work_dir, int threads)
{
    const double t_start = ves_clock_sec();
    char path[1300], part[1200], name[300];
    snprintf(path, sizeof path, "%s/meta.json", out_dir);
    if (file_exists(path)) {
        fprintf(stderr, "label_snap: %s already holds a surface; a snapped surface is a new folder\n", out_dir);
        return -1;
    }
    ves_mkdir(work_dir);
    snprintf(path, sizeof path, "%s/label_snap.log", work_dir);
    FILE *log = fopen(path, "w");
    if (!log) log = stdout;
    base_name(mesh_dir, name, sizeof name);
    fprintf(log, "[label_snap] close-up %s\n[label_snap] volume %s\n[label_snap] axis %s\n[label_snap] out %s\n", mesh_dir,
            volume_name, axis_csv, out_dir);
    Arena_T arena = Arena_new();
    int rc = -1;
    char *meta_text = NULL;
    Plane px, py, pz, pm;
    memset(&px, 0, sizeof px);
    memset(&py, 0, sizeof py);
    memset(&pz, 0, sizeof pz);
    memset(&pm, 0, sizeof pm);
    int have_mask = 0;
    /* prep: every LSNAP_STRIDE-th node, VC3D validity and the mask */
    const int s = LSNAP_STRIDE;
    snprintf(path, sizeof path, "%s/x.tif", mesh_dir);
    if (plane_open(arena, path, 4, &px) != 0) goto fail;
    snprintf(path, sizeof path, "%s/y.tif", mesh_dir);
    if (plane_open(arena, path, 4, &py) != 0) goto fail;
    snprintf(path, sizeof path, "%s/z.tif", mesh_dir);
    if (plane_open(arena, path, 4, &pz) != 0) goto fail;
    const int H = px.H, W = px.W;
    if (py.H != H || py.W != W || pz.H != H || pz.W != W) {
        fprintf(stderr, "label_snap: %s: x/y/z.tif differ in size\n", mesh_dir);
        goto fail;
    }
    snprintf(path, sizeof path, "%s/mask.tif", mesh_dir);
    if (file_exists(path)) {
        if (plane_open(arena, path, 1, &pm) != 0) goto fail;
        if (pm.H != H || pm.W != W) {
            fprintf(stderr, "label_snap: %s: mask %d x %d is not the grid %d x %d\n", mesh_dir, pm.H, pm.W, H, W);
            goto fail;
        }
        have_mask = 1;
    }
    snprintf(path, sizeof path, "%s/meta.json", mesh_dir);
    meta_text = read_text(path);
    const int h3 = (H + s - 1) / s, w3 = (W + s - 1) / s;
    const size_t HW3 = (size_t)h3 * (size_t)w3;
    float *P3 = ARENA_ALLOC(arena, HW3 * 3 * sizeof(float));
    uint8_t *v3 = ARENA_ALLOC(arena, HW3);
    float *rx = ARENA_ALLOC(arena, (size_t)W * sizeof(float)), *ry = ARENA_ALLOC(arena, (size_t)W * sizeof(float));
    float *rz = ARENA_ALLOC(arena, (size_t)W * sizeof(float));
    uint8_t *rm = ARENA_ALLOC(arena, (size_t)W);
    for (int i = 0; i < h3; i++) {
        if (plane_row(&px, i * s, rx) || plane_row(&py, i * s, ry) || plane_row(&pz, i * s, rz) ||
            (have_mask && plane_row(&pm, i * s, rm))) {
            fprintf(stderr, "label_snap: %s: row %d unreadable\n", mesh_dir, i * s);
            goto fail;
        }
        for (int j = 0; j < w3; j++) {
            const int c = j * s;
            const size_t q = (size_t)i * (size_t)w3 + (size_t)j;
            const int v = vc3d_valid(rx[c], ry[c], rz[c]) && (!have_mask || rm[c] >= 255);
            v3[q] = (uint8_t)v;
            P3[q * 3 + 0] = v ? rz[c] : -1.f;
            P3[q * 3 + 1] = v ? ry[c] : -1.f;
            P3[q * 3 + 2] = v ? rx[c] : -1.f;
        }
    }
    int sign = 0;
    double agree = 0, radial = 0;
    if (LabelSnapCloseup_recto_sign(arena, P3, v3, h3, w3, axis_csv, &sign, &agree, &radial) != 0) goto fail;
    long n_v3 = 0;
    for (size_t q = 0; q < HW3; q++) n_v3 += v3[q];
    fprintf(log, "[label_snap] prep: %d x %d samples (%.0f%% valid) from %d x %d; recto = %s normal (%.1f%% of radial "
                 "vertices agree, %.0f%% radial) %.1f s\n", h3, w3, 100.0 * (double)n_v3 / (double)HW3, H, W,
            sign > 0 ? "grid" : "flipped", 100.0 * agree, 100.0 * radial, ves_clock_sec() - t_start);
    if (agree < 0.9) fprintf(log, "[label_snap] warning: the recto side is ambiguous (%.1f%% agree)\n", 100.0 * agree);
    fflush(log);

    /* snap */
    LabelSnapSeg S;
    if (LabelSnapSeg_run(arena, &S, P3, v3, h3, w3, sign, vol, threads, log) != 0) goto fail;
    char prov[1500];
    snprintf(prov, sizeof prov, "{\"tool\": \"label_snap --closeup\", \"upstream_commit\": \"90de368e3541af8dbea1c0d6711f9d189986ad8f\", "
             "\"convention_offset\": %.17g, \"normal_sign\": %d, \"stride\": %d, \"factor\": 1}", S.c_off, sign, s);
    if (LabelSnapSeg_write_dense(&S, work_dir, name, NULL, prov) != 0) {
        fprintf(stderr, "label_snap: writing the dense samples under %s failed\n", work_dir);
        goto fail;
    }

    /* native: the samples' displacement (dense - input), the nearest valid sample's where the snap gave none */
    {
        float *D = ARENA_CALLOC(arena, HW3 * 3, sizeof(float));
        uint8_t *vd = ARENA_ALLOC(arena, HW3);
        long n_vd = 0, lost = 0;
        for (size_t q = 0; q < HW3; q++) {
            vd[q] = (uint8_t)(S.vd[q] && v3[q] && vc3d_valid(S.dense[q * 3 + 2], S.dense[q * 3 + 1], S.dense[q * 3]));
            n_vd += vd[q];
            lost += v3[q] && !vd[q];
            if (vd[q])
                for (int k = 0; k < 3; k++) D[q * 3 + (size_t)k] = S.dense[q * 3 + (size_t)k] - P3[q * 3 + (size_t)k];
        }
        float *Dfill = D;
        if (n_vd && n_vd < (long)HW3) {
            int32_t *fi = ARENA_ALLOC(arena, HW3 * sizeof(int32_t)), *fj = ARENA_ALLOC(arena, HW3 * sizeof(int32_t));
            LabelSnapCloseup_feature_transform(arena, vd, h3, w3, fi, fj);
            Dfill = ARENA_ALLOC(arena, HW3 * 3 * sizeof(float));
            for (size_t q = 0; q < HW3; q++) {
                const size_t src = (size_t)fi[q] * (size_t)w3 + (size_t)fj[q];
                for (int k = 0; k < 3; k++) Dfill[q * 3 + (size_t)k] = D[src * 3 + (size_t)k];
            }
        } else if (!n_vd) {
            memset(Dfill, 0, HW3 * 3 * sizeof(float));
        }
        /* the native validity, and the largest displacement on it */
        const size_t HW = (size_t)H * (size_t)W;
        uint8_t *va = (uint8_t *)malloc(HW);
        float *plane = (float *)malloc(HW * sizeof(float));
        Lerp *LC = ARENA_ALLOC(arena, (size_t)W * sizeof(Lerp));
        if (!va || !plane) {
            free(va);
            free(plane);
            fprintf(stderr, "label_snap: out of memory for the native %d x %d grid\n", H, W);
            goto fail;
        }
        for (int c = 0; c < W; c++) LC[c] = lerp_at(c, w3, s);
        long n_valid = 0;
        double dmax = 0;
        for (int r = 0; r < H; r++) {
            if (plane_row(&px, r, rx) || plane_row(&py, r, ry) || plane_row(&pz, r, rz) || (have_mask && plane_row(&pm, r, rm))) {
                free(va);
                free(plane);
                fprintf(stderr, "label_snap: %s: row %d unreadable\n", mesh_dir, r);
                goto fail;
            }
            const Lerp LR = lerp_at(r, h3, s);
            for (int c = 0; c < W; c++) {
                const size_t i = (size_t)r * (size_t)W + (size_t)c;
                va[i] = (uint8_t)(vc3d_valid(rx[c], ry[c], rz[c]) && (!have_mask || rm[c] >= 255));
                if (!va[i]) continue;
                n_valid++;
                const float d0 = transfer(Dfill, w3, &LR, &LC[c], 0), d1 = transfer(Dfill, w3, &LR, &LC[c], 1);
                const float d2 = transfer(Dfill, w3, &LR, &LC[c], 2);
                const float s0 = d0 * d0, s1 = d1 * d1, s2 = d2 * d2;
                const double nm = (double)sqrtf((s0 + s1) + s2);
                if (nm > dmax) dmax = nm;
            }
        }
        /* each plane: native + displacement where valid, -1 elsewhere, into <out>.partial */
        snprintf(part, sizeof part, "%s.partial", out_dir);
        ves_mkdir(part);
        const char *names = "zyx";
        Plane *src[3] = {&pz, &py, &px};
        int werr = 0;
        for (int k = 0; k < 3 && !werr; k++) {
            for (int r = 0; r < H && !werr; r++) {
                float *row = plane + (size_t)r * (size_t)W;
                if (plane_row(src[k], r, row)) werr = 1;
                const Lerp LR = lerp_at(r, h3, s);
                for (int c = 0; c < W; c++) {
                    const size_t i = (size_t)r * (size_t)W + (size_t)c;
                    if (!va[i]) {
                        row[c] = -1.f;
                        continue;
                    }
                    const float dn = transfer(Dfill, w3, &LR, &LC[c], k);
                    row[c] = row[c] + dn;
                }
            }
            snprintf(path, sizeof path, "%s/%c.tif", part, names[k]);
            if (!werr) werr = TiffIO_save_float2d(path, plane, W, H) != 0;
        }
        free(va);
        free(plane);
        if (werr) {
            fprintf(stderr, "label_snap: writing %s failed\n", part);
            goto fail;
        }
        snprintf(path, sizeof path, "%s/mask.tif", mesh_dir);
        char dst[1300];
        snprintf(dst, sizeof dst, "%s/mask.tif", part);
        if (have_mask && copy_file(path, dst) != 0) goto fail;
        snprintf(path, sizeof path, "%s/bridge.tif", mesh_dir);
        snprintf(dst, sizeof dst, "%s/bridge.tif", part);
        if (file_exists(path) && copy_file(path, dst) != 0) goto fail;
        /* meta.json: the close-up's, with this surface's uuid and the snap's provenance */
        char uuid[300];
        base_name(out_dir, uuid, sizeof uuid);
        snprintf(path, sizeof path, "%s/meta.json", part);
        FILE *mf = fopen(path, "w");
        if (!mf) goto fail;
        Arena_T ma = Arena_new_sized(1 << 20);
        const char *err = NULL;
        const JsonValue *m = meta_text ? Json_parse(ma, meta_text, &err) : NULL;
        fputs("{", mf);
        int first = 1;
        if (m && Json_type(m) == JSON_OBJECT)
            for (size_t i = 0; i < Json_object_len(m); i++) {
                const char *key = Json_object_key(m, i);
                if (!strcmp(key, "uuid") || !strcmp(key, "label_snap")) continue;
                fprintf(mf, "%s\n  ", first ? "" : ",");
                json_str(mf, key);
                fputs(": ", mf);
                json_emit(mf, Json_object_value_at(m, i), 1);
                first = 0;
            }
        fprintf(mf, "%s\n  \"uuid\": ", first ? "" : ",");
        json_str(mf, uuid);
        fprintf(mf, ",\n  \"label_snap\": {\"tool\": \"label_snap --closeup\", \"upstream\": "
                    "\"https://github.com/aqsnyder/scroll-label-snap@90de368e3541af8dbea1c0d6711f9d189986ad8f\", \"source\": ");
        json_str(mf, mesh_dir);
        fprintf(mf, ", \"dense\": ");
        snprintf(dst, sizeof dst, "%s/%s_snapped_dense.tifxyz", work_dir, name);
        json_str(mf, dst);
        fprintf(mf, ", \"stride\": %d, \"convention_offset\": %.17g, \"normal_sign\": %d, \"recto_agree\": %.6f, "
                    "\"rule\": \"native node + the snapper's 3-D displacement, bilinear between the %d-voxel samples; samples "
                    "without a value take the nearest valid sample's\"}\n}\n", s, S.c_off, sign, agree, s);
        Arena_dispose(&ma);
        if (fclose(mf) != 0) goto fail;
        plane_close(&px);
        plane_close(&py);
        plane_close(&pz);
        plane_close(&pm);
        if (rename(part, out_dir) != 0) {
            fprintf(stderr, "label_snap: cannot rename %s to %s\n", part, out_dir);
            goto fail;
        }
        /* native.json */
        float *sh = (float *)malloc((size_t)(n_vd ? n_vd : 1) * sizeof(float));
        double sum_abs = 0;
        long k = 0;
        for (size_t q = 0; q < HW3; q++)
            if (vd[q]) {
                sh[k++] = S.shift[q];
                sum_abs += fabs((double)S.shift[q]);
            }
        if (sh && k) qsort(sh, (size_t)k, sizeof *sh, cmp_f32);
        snprintf(path, sizeof path, "%s/native.json", work_dir);
        FILE *nf = fopen(path, "w");
        if (nf) {
            fprintf(nf, "{\n \"mesh\": ");
            json_str(nf, out_dir);
            fprintf(nf, ",\n \"source\": ");
            json_str(nf, mesh_dir);
            fprintf(nf, ",\n \"native_shape\": [%d, %d],\n \"native_valid\": %ld,\n \"samples_valid\": %ld,\n"
                        " \"samples_snapped\": %ld,\n \"samples_without_value\": %ld,\n \"displacement_max_vox\": %.6f,\n"
                        " \"recto\": {\"sign\": %d, \"normals\": \"%s\", \"agree\": %.6f, \"radial_share\": %.6f},\n"
                        " \"convention_offset\": %.17g,\n \"mean_abs_shift_vox\": %.6f,\n \"shift_vox\": {",
                    H, W, n_valid, n_v3, n_vd, lost, dmax, sign, sign > 0 ? "grid" : "flipped", agree, radial, S.c_off,
                    k ? sum_abs / (double)k : 0.0);
            const int pc[7] = {1, 5, 25, 50, 75, 95, 99};
            for (int q = 0; q < 7; q++) {
                const double vi = k ? (double)(k - 1) * pc[q] / 100.0 : 0;
                const long lo = (long)floor(vi), hi = lo + 1 < k ? lo + 1 : lo;
                const double v = k ? (double)sh[lo] + (vi - (double)lo) * ((double)sh[hi] - (double)sh[lo]) : 0;
                fprintf(nf, "%s\"p%d\": %.4f", q ? ", " : "", pc[q], v);
            }
            fprintf(nf, "},\n \"seconds\": %.1f\n}\n", ves_clock_sec() - t_start);
            fclose(nf);
        }
        free(sh);
        fprintf(log, "[label_snap] native: %ld nodes moved by the snap (%ld of %ld samples had no value and took their "
                     "nearest neighbour's), max displacement %.2f vox; %.1f min -> %s\n", n_valid, lost, n_v3, dmax,
                (ves_clock_sec() - t_start) / 60.0, out_dir);
        snprintf(path, sizeof path, "%s/label_snap.json", work_dir);
        FILE *jf = fopen(path, "w");
        if (jf) {
            fprintf(jf, "{\"tool\": \"label_snap --closeup\", \"mesh\": ");
            json_str(jf, mesh_dir);
            fprintf(jf, ", \"volume\": ");
            json_str(jf, volume_name);
            fprintf(jf, ", \"out\": ");
            json_str(jf, out_dir);
            fprintf(jf, ", \"grid\": [%d, %d], \"tiles\": %d, \"tiles_failed\": %ld, \"tiles_no_movable\": %ld, "
                        "\"convention_offset\": %.17g, \"normal_sign\": %d, \"n_dense\": %ld, \"threads\": %d, "
                        "\"seconds\": {\"offset\": %.1f, \"tiles\": %.1f, \"total\": %.1f}}\n",
                    h3, w3, S.n_wins, S.n_failed, S.n_no_movable, S.c_off, sign, S.n_dense, S.threads, S.seconds_offset,
                    S.seconds_tiles, ves_clock_sec() - t_start);
            fclose(jf);
        }
    }
    rc = 0;
fail:
    plane_close(&px);
    plane_close(&py);
    plane_close(&pz);
    plane_close(&pm);
    free(meta_text);
    Arena_dispose(&arena);
    if (log != stdout) fclose(log);
    return rc;
}

int LabelSnapCloseup_run(const char *mesh_dir, const char *volume, const char *axis_csv, const char *out_dir,
                         const char *work_dir, int threads)
{
    LabelSnapVol vol;
    if (LabelSnapSeg_open_zarr(&vol, volume, threads) != 0) return -1;
    const int rc = closeup_run_vol(mesh_dir, &vol, volume, axis_csv, out_dir, work_dir, threads);
    LabelSnapSeg_close_zarr(&vol);
    return rc;
}

/* ------------------------------------------------------------------ selftest */

typedef struct {
    const uint8_t *v;
    long dims[3];
} CuMem;

static int cu_mem_box(void *ctx, const long *zs, int nz, const long *ys, int ny, const long *xs, int nx, uint8_t *out)
{
    const CuMem *m = (const CuMem *)ctx;
    for (int a = 0; a < nz; a++)
        for (int b = 0; b < ny; b++)
            for (int c = 0; c < nx; c++)
                out[((size_t)a * (size_t)ny + (size_t)b) * (size_t)nx + (size_t)c] =
                    m->v[((size_t)zs[a] * (size_t)m->dims[1] + (size_t)ys[b]) * (size_t)m->dims[2] + (size_t)xs[c]];
    return 0;
}

static uint32_t cu_lcg(uint32_t *s)
{
    *s = *s * 1664525u + 1013904223u;
    return *s >> 8;
}

int LabelSnapCloseup_selftest(void)
{
    int fails = 0;
    Arena_T arena = Arena_new();
    /* 1. the feature transform: every pixel's feature is a have-pixel at the minimum distance (random masks) */
    {
        uint32_t seed = 3u;
        for (int trial = 0; trial < 40 && fails == 0; trial++) {
            const int h = 5 + (int)(cu_lcg(&seed) % 30), w = 5 + (int)(cu_lcg(&seed) % 30);
            uint8_t have[40 * 40];
            int32_t fi[40 * 40], fj[40 * 40];
            const unsigned dens = 1 + cu_lcg(&seed) % 6;
            int any = 0;
            for (int i = 0; i < h * w; i++) {
                have[i] = (uint8_t)(cu_lcg(&seed) % 8 < dens);
                any |= have[i];
            }
            if (!any) have[0] = 1;
            LabelSnapCloseup_feature_transform(arena, have, h, w, fi, fj);
            for (int r = 0; r < h; r++)
                for (int c = 0; c < w; c++) {
                    long best = -1;
                    for (int q = 0; q < h * w; q++)
                        if (have[q]) {
                            const long d = (long)(q / w - r) * (q / w - r) + (long)(q % w - c) * (q % w - c);
                            if (best < 0 || d < best) best = d;
                        }
                    const int i = r * w + c;
                    const long got = fi[i] < 0 ? -1 : (long)(fi[i] - r) * (fi[i] - r) + (long)(fj[i] - c) * (fj[i] - c);
                    if (fi[i] < 0 || !have[fi[i] * w + fj[i]] || got != best) {
                        if (!fails) fprintf(stderr, "label_snap_closeup: feature transform %dx%d at (%d,%d): (%d,%d) d2 %ld, best %ld\n",
                                            h, w, r, c, fi[i], fj[i], got, best);
                        fails++;
                    }
                }
        }
    }
    /* 2. the transfer weights: native 0, 1, 2, 3 of samples 0, 1 -> t 0, 1/3, 2/3, 0 at sample 1; past the end held */
    {
        const Lerp a = lerp_at(4, 3, 3), b = lerp_at(8, 3, 3);
        if (a.i0 != 1 || a.i1 != 2 || fabs(a.ti - 1.0 / 3.0) > 1e-15 || b.i0 != 1 || b.ti != 1.0) {
            fprintf(stderr, "label_snap_closeup: transfer weights\n");
            fails++;
        }
    }
    /* 3. a close-up end to end: a vertical sheet (papyrus x <= 39, gap above: the face is x 39.5), a one-voxel grid of
     *    rows along z and columns along y whose normal is +x; the axis at x 1040 (the recto faces it: +x, grid);
     *    the mesh sits at x 38 (1.5 inside the papyrus), a patch at 36: after the snap the patch is back at 38 on the
     *    native grid, the rest unmoved, the masked nodes still -1 */
    if (!fails) {
        char dir[512], mesh[700], out[700], work[700], axis[700], path[800];
        if (ves_selftest_dir(dir, sizeof dir, "label_snap_closeup") != 0) {
            Arena_dispose(&arena);
            return 1;
        }
        snprintf(mesh, sizeof mesh, "%s/cu_test_p000", dir);
        snprintf(out, sizeof out, "%s/cu_test_snapped_p000", dir);
        snprintf(work, sizeof work, "%s/work", dir);
        snprintf(axis, sizeof axis, "%s/axis.csv", dir);
        ves_mkdir(mesh);
        const int H = 300, W = 290;
        const long vd[3] = {H + 60, W + 60, 80};
        uint8_t *vox = (uint8_t *)malloc((size_t)vd[0] * (size_t)vd[1] * (size_t)vd[2]);
        float *X = (float *)malloc((size_t)H * W * sizeof(float)), *Y = (float *)malloc((size_t)H * W * sizeof(float));
        float *Z = (float *)malloc((size_t)H * W * sizeof(float));
        uint8_t *M = (uint8_t *)malloc((size_t)H * W);
        if (!vox || !X || !Y || !Z || !M) return 1;
        uint32_t seed = 21u;
        for (size_t zy = 0; zy < (size_t)vd[0] * (size_t)vd[1]; zy++)
            for (long x = 0; x < vd[2]; x++)
                vox[zy * (size_t)vd[2] + (size_t)x] = (uint8_t)(x < 40 ? 150 + cu_lcg(&seed) % 7 : 50 + cu_lcg(&seed) % 7);
        for (int r = 0; r < H; r++)
            for (int c = 0; c < W; c++) {
                const size_t i = (size_t)r * W + c;
                const int patch = r >= 120 && r < 210 && c >= 110 && c < 200;
                Z[i] = 30.0f + (float)r;
                Y[i] = 30.0f + (float)c;
                X[i] = patch ? 36.0f : 38.0f;
                M[i] = (uint8_t)(r < 3 && c < 3 ? 0 : 255);
            }
        FILE *af = fopen(axis, "w");
        if (af) {
            fprintf(af, "# test axis\nZ_l0,y_l0,x_l0\n0,175,1040\n1000,175,1040\n");
            fclose(af);
        }
        snprintf(path, sizeof path, "%s/x.tif", mesh);
        int werr = TiffIO_save_float2d(path, X, W, H);
        snprintf(path, sizeof path, "%s/y.tif", mesh);
        werr |= TiffIO_save_float2d(path, Y, W, H);
        snprintf(path, sizeof path, "%s/z.tif", mesh);
        werr |= TiffIO_save_float2d(path, Z, W, H);
        snprintf(path, sizeof path, "%s/mask.tif", mesh);
        werr |= TiffIO_save(path, M, 1, H, W);
        snprintf(path, sizeof path, "%s/meta.json", mesh);
        FILE *mf = fopen(path, "w");
        if (mf) {
            fprintf(mf, "{\"type\": \"seg\", \"uuid\": \"cu_test_p000\", \"format\": \"tifxyz\", \"scale\": [1.0, 1.0], "
                        "\"bridge\": {\"cells\": 0, \"rule\": \"x\"}}\n");
            fclose(mf);
        }
        CuMem mem = {vox, {vd[0], vd[1], vd[2]}};
        void *ctx[2] = {&mem, &mem};
        LabelSnapVol vol = {{vd[0], vd[1], vd[2]}, cu_mem_box, ctx, 2};
        if (werr || closeup_run_vol(mesh, &vol, "(memory)", axis, out, work, 2) != 0) {
            fprintf(stderr, "label_snap_closeup: the synthetic close-up failed\n");
            fails++;
        } else {
            float *P = NULL;
            uint8_t *v = NULL;
            int h = 0, w = 0;
            char *meta = NULL;
            if (LabelSnapSeg_read_tifxyz(arena, out, &P, &v, &h, &w, &meta) != 0 || h != H || w != W || !meta ||
                !strstr(meta, "\"uuid\": \"cu_test_snapped_p000\"") || !strstr(meta, "\"bridge\"")) {
                fprintf(stderr, "label_snap_closeup: the snapped close-up does not read back\n");
                fails++;
            } else {
                double dev = 0, moved_out = 0;
                long bad_mask = 0;
                for (int r = 0; r < H; r++)
                    for (int c = 0; c < W; c++) {
                        const size_t i = (size_t)r * W + c;
                        if (r < 3 && c < 3) {
                            bad_mask += v[i] != 0;
                            continue;
                        }
                        if (!v[i]) {
                            bad_mask++;
                            continue;
                        }
                        const int inner = r >= 140 && r < 190 && c >= 130 && c < 180;
                        const int outer = r < 90 || r >= 240 || c < 80 || c >= 230;
                        if (inner && fabs((double)P[i * 3 + 2] - 38.0) > dev) dev = fabs((double)P[i * 3 + 2] - 38.0);
                        if (outer && fabs((double)P[i * 3 + 2] - 38.0) > moved_out) moved_out = fabs((double)P[i * 3 + 2] - 38.0);
                        /* away from the patch's rim (tilted normals there) the move is along x only */
                        if ((inner || outer) &&
                            (fabs((double)P[i * 3] - (30.0 + r)) > 0.01 || fabs((double)P[i * 3 + 1] - (30.0 + c)) > 0.01))
                            bad_mask++;
                    }
                if (dev > 0.26 || moved_out > 0.26 || bad_mask) {
                    fprintf(stderr, "label_snap_closeup: synthetic close-up: patch |x - 38| %.3f, rest %.3f, %ld nodes wrong\n",
                            dev, moved_out, bad_mask);
                    fails++;
                }
            }
            free(meta);
            /* a second run into the same folder is refused (non-destructive) */
            if (closeup_run_vol(mesh, &vol, "(memory)", axis, out, work, 2) == 0) {
                fprintf(stderr, "label_snap_closeup: an existing snapped surface was overwritten\n");
                fails++;
            }
        }
        free(vox);
        free(X);
        free(Y);
        free(Z);
        free(M);
        if (!fails) ves_selftest_clean(dir);
    }
    Arena_dispose(&arena);
    fprintf(stderr, "  label_snap_closeup selftest: %s\n", fails ? "FAILED" : "ok");
    return fails;
}
