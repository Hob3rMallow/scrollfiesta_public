#include "region_priors.h"
#include "arena.h"
#include "json_read.h"
#include "pipeline_constants.h"
#include "ves_platform.h"

#include <tiffio.h>

#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#ifdef _OPENMP
#include <omp.h>
#endif

/* ================================================================ numpy's arithmetic */

/* numpy's pairwise summation (add.reduce over a contiguous float64 array: 8 accumulators per block of <= 128,
 * halves above it). */
static double rp_pairwise(const double *a, size_t n)
{
    if (n < 8) {
        double res = 0.;
        for (size_t i = 0; i < n; i++) res += a[i];
        return res;
    }
    if (n <= 128) {
        double r[8], res = 0.;
        size_t i = 8;
        for (int k = 0; k < 8; k++) r[k] = a[k];
        for (; i < n - (n % 8); i += 8)
            for (int k = 0; k < 8; k++) r[k] += a[i + (size_t)k];
        res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i];
        return res;
    }
    {
        size_t n2 = n / 2;
        n2 -= n2 % 8;
        return rp_pairwise(a, n2) + rp_pairwise(a + n2, n - n2);
    }
}

/* numpy's float32 cos / sin: simd_sincos_f32 (Cody-Waite in three parts, the polynomials of [-pi/4, pi/4] with
 * fused multiply-adds; the CRT past the reduction's range). */
static float rp_np_trig(float x, int cos_op)
{
    const float max_cody = cos_op ? 71476.0625f : 117435.992f;
    volatile float q = 0.0f;
    float r = 0.0f, r2 = 0.0f, co = 0.0f, si = 0.0f, res = 0.0f;
    int iq = 0;
    if (x != x) return x;
    if (!(fabsf(x) <= max_cody)) return cos_op ? cosf(x) : sinf(x);
    q = x * 0x1.45f306p-1f;
    q = q + 0x1.800000p+23f;                               /* round to nearest (|q| <= 2^22) */
    q = q - 0x1.800000p+23f;
    r = fmaf(q, -0x1.921fb0p+00f, x);
    r = fmaf(q, -0x1.5110b4p-22f, r);
    r = fmaf(q, -0x1.846988p-48f, r);
    r2 = r * r;
    co = fmaf(0x1.98e616p-16f, r2, -0x1.6c06dcp-10f);
    co = fmaf(co, r2, 0x1.55553cp-05f);
    co = fmaf(co, r2, -0x1.000000p-01f);
    co = fmaf(co, r2, 0x1.000000p+00f);
    si = fmaf(0x1.7d3bbcp-19f, r2, -0x1.a06bbap-13f);
    si = fmaf(si, r2, 0x1.11119ap-07f);
    si = fmaf(si, r2, -0x1.555556p-03f);
    si = fmaf(si, r2, 0.0f);
    si = fmaf(si, r, r);
    iq = (int)q;
    if (cos_op) iq += 1;
    res = (iq & 1) == 0 ? si : co;
    if ((iq & 2) == 2) res = 0.0f - res;
    return res;
}

float RegionPriors_np_cosf(float x) { return rp_np_trig(x, 1); }
float RegionPriors_np_sinf(float x) { return rp_np_trig(x, 0); }

static int rp_f32_cmp(const void *a, const void *b)
{
    const float x = *(const float *)a, y = *(const float *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static int rp_f64_cmp(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

/* np.percentile's 'linear' indices of q (0..100) over n sorted values: previous, next, gamma (a Python float: q is
 * a Python scalar). */
static void rp_quantile_at(size_t n, double q, size_t *prev, size_t *next, double *gamma)
{
    const double virt = (double)(n - 1) * (q / 100.0);
    if (virt >= (double)(n - 1)) {
        *prev = *next = n - 1;
        *gamma = virt - (double)(n - 1);
    } else if (virt < 0.0) {
        *prev = *next = 0;
        *gamma = 0.0;
    } else {
        *prev = (size_t)floor(virt);
        *next = *prev + 1;
        *gamma = virt - (double)*prev;
    }
}

/* np.percentile(float32 values, q) with q a Python int: a float32 result (numpy's _lerp in float32). v sorted. */
static float rp_percentile_f32(const float *v, size_t n, double q)
{
    size_t a = 0, b = 0;
    double g = 0.0;
    float diff = 0.0f, res = 0.0f;
    rp_quantile_at(n, q, &a, &b, &g);
    diff = v[b] - v[a];
    res = v[a] + diff * (float)g;
    if (g >= 0.5) res = v[b] - diff * (float)(1.0 - g);
    return res;
}

/* The same for float64 values (a float64 result). v sorted. */
static double rp_percentile_f64(const double *v, size_t n, double q)
{
    size_t a = 0, b = 0;
    double g = 0.0, diff = 0.0, res = 0.0;
    rp_quantile_at(n, q, &a, &b, &g);
    diff = v[b] - v[a];
    res = v[a] + diff * g;
    if (g >= 0.5) res = v[b] - diff * (1.0 - g);
    return res;
}

/* ================================================================ scipy.ndimage.gaussian_filter */

/* _gaussian_kernel1d(sigma, 0, int(truncate sigma + 0.5)) into w[0 .. 2r]; returns r. */
static int rp_kernel(double sigma, double *w, int cap)
{
    const int r = (int)(REGION_PRIORS_TRUNCATE * sigma + 0.5);
    const double coef = -0.5 / (sigma * sigma);
    double sum = 0.0;
    if (2 * r + 1 > cap) return -1;
    for (int k = -r; k <= r; k++) w[k + r] = exp(coef * (double)(k * k));
    sum = rp_pairwise(w, (size_t)(2 * r + 1));
    for (int i = 0; i < 2 * r + 1; i++) w[i] = w[i] / sum;
    return r;
}

/* correlate1d of one line (n values at stride) with the symmetric kernel, mode 'reflect', into out (ostride): in
 * double, scipy's symmetric order (the centre, then the pairs from the outermost in), rounded to float32. */
static void rp_correlate(const float *in, size_t n, size_t stride, float *out, size_t ostride, const double *w, int r,
                         double *ext)
{
    for (long i = -(long)r; i < (long)n + r; i++) {
        long j = i;
        while (j < 0 || j >= (long)n) j = j < 0 ? -j - 1 : 2 * (long)n - 1 - j;
        ext[i + r] = (double)in[(size_t)j * stride];
    }
    for (size_t i = 0; i < n; i++) {
        const double *x = ext + i + (size_t)r;
        double acc = x[0] * w[r];
        for (int k = r; k >= 1; k--) acc += (x[-k] + x[k]) * w[r - k];
        out[i * ostride] = (float)acc;
    }
}

/* gaussian_filter(in, sigma) of an h x w float32 image: axis 0 (columns), then axis 1 (rows), float32 between. */
static int rp_gaussian(const float *in, float *out, size_t h, size_t w, double sigma, float *tmp)
{
    double k[64];
    const int r = rp_kernel(sigma, k, 64);
    double *ext = NULL;
    if (r < 0) return -1;
    ext = (double *)malloc(((h > w ? h : w) + 2 * (size_t)r) * sizeof *ext);
    if (!ext) return -1;
    for (size_t x = 0; x < w; x++) rp_correlate(in + x, h, w, tmp + x, w, k, r, ext);
    for (size_t y = 0; y < h; y++) rp_correlate(tmp + y * w, w, 1, out + y * w, 1, k, r, ext);
    free(ext);
    return 0;
}

/* ================================================================ the umbilicus rows */

typedef struct {
    long z, n;
    double y, x, cond;
} RpRow;

/* region_job.raw_slab: the mean of SLAB_THICK L0 RAW slices about z over [y0, y1) x [x0, x1) (0 where no chunk);
 * only those slices of each chunk file are read. */
static int rp_raw_slab(const char *raw, long z, long y0, long y1, long x0, long x1, float *out)
{
    const long C = REGION_PRIORS_CUBE, T = REGION_PRIORS_SLAB_THICK, W = x1 - x0;
    const long zc = z / C;
    long zz0 = z - T / 2 - zc * C;
    uint8_t *buf = (uint8_t *)malloc((size_t)(T * C * C));
    int rc = 0;
    if (!buf) return -1;
    if (zz0 < 0) zz0 = 0;
    if (zz0 > C - T) zz0 = C - T;
    memset(out, 0, (size_t)((y1 - y0) * W) * sizeof *out);
    for (long cy = y0 / C; cy <= (y1 - 1) / C && !rc; cy++)
        for (long cx = x0 / C; cx <= (x1 - 1) / C && !rc; cx++) {
            char path[2200];
            FILE *f = NULL;
            snprintf(path, sizeof path, "%s/%ld/%ld/%ld", raw, zc, cy, cx);
            f = fopen(path, "rb");
            if (!f) {
                if (errno == ENOENT) continue;                   /* an absent chunk: zero */
                rc = -1;
                break;
            }
            {
#ifdef _WIN32
                struct _stat64 st;
                int ok = _fstat64(_fileno(f), &st) == 0 && st.st_size == C * C * C &&
                         _fseeki64(f, (long long)zz0 * C * C, SEEK_SET) == 0;
#else
                struct stat st;
                int ok = fstat(fileno(f), &st) == 0 && st.st_size == C * C * C &&
                         fseeko(f, (off_t)(zz0 * C * C), SEEK_SET) == 0;
#endif
                ok = ok && fread(buf, 1, (size_t)(T * C * C), f) == (size_t)(T * C * C);
                fclose(f);
                if (!ok) {
                    fprintf(stderr, "[region_priors] %s is not a %ld^3 uint8 chunk\n", path, C);
                    rc = -1;
                    break;
                }
            }
            {
                const long ys = cy * C > y0 ? cy * C : y0, ye = (cy + 1) * C < y1 ? (cy + 1) * C : y1;
                const long xs = cx * C > x0 ? cx * C : x0, xe = (cx + 1) * C < x1 ? (cx + 1) * C : x1;
                for (long y = ys; y < ye; y++)
                    for (long x = xs; x < xe; x++) {
                        unsigned s = 0;
                        for (long k = 0; k < T; k++) s += buf[(k * C + (y - cy * C)) * C + (x - cx * C)];
                        out[(y - y0) * W + (x - x0)] = (float)((double)s / (double)T);
                    }
            }
        }
    free(buf);
    return rc;
}

/* fl10_survey.normal_line_center: the IRLS point closest to the normal lines (Tukey on distance). */
static void rp_irls(const double *ys, const double *xs, const float *ny, const float *nx, const float *w, size_t n,
                    double c[2], double *cond, double *terms)
{
    double scale = REGION_PRIORS_IRLS_SCALE;
    double *e_tt = terms, *e_tx = terms + n, *e_xx = terms + 2 * n, *e_b0 = terms + 3 * n, *e_b1 = terms + 4 * n;
    *cond = NAN;
    for (int it = 0; it < REGION_PRIORS_IRLS_ITERS; it++) {
        double a00 = 0, a01 = 0, a11 = 0, b0 = 0, b1 = 0, m = 0, d = 0, ev0 = 0, ev1 = 0;
        for (size_t i = 0; i < n; i++) {
            const double ty = (double)nx[i], tx = (double)(-ny[i]);
            const double dist = (ys[i] - c[0]) * ty + (xs[i] - c[1]) * tx;
            const double u = dist / scale;
            double rw = 0.0, t = 0.0;
            if (fabs(u) < 1) {
                t = 1 - u * u;
                rw = t * t;
            }
            rw = rw * (double)w[i];
            e_tt[i] = rw * ty * ty;
            e_tx[i] = rw * ty * tx;
            e_xx[i] = rw * tx * tx;
            t = ty * ys[i] + tx * xs[i];
            e_b0[i] = rw * ty * t;
            e_b1[i] = rw * tx * t;
        }
        a00 = rp_pairwise(e_tt, n);
        a01 = rp_pairwise(e_tx, n);
        a11 = rp_pairwise(e_xx, n);
        b0 = rp_pairwise(e_b0, n);
        b1 = rp_pairwise(e_b1, n);
        m = (a00 + a11) / 2;                                   /* eigvalsh of the 2 x 2 (not LAPACK's order) */
        d = sqrt(((a00 - a11) / 2) * ((a00 - a11) / 2) + a01 * a01);
        ev0 = m - d;
        ev1 = m + d;
        if (ev0 <= 1e-9) break;
        *cond = ev0 / ev1;
        {                                                      /* solve: LU with partial pivoting */
            double p00 = a00, p01 = a01, p10 = a01, p11 = a11, q0 = b0, q1 = b1, l = 0, u11 = 0, y1 = 0;
            if (fabs(p10) > fabs(p00)) {
                double s = p00; p00 = p10; p10 = s;
                s = p01; p01 = p11; p11 = s;
                s = q0; q0 = q1; q1 = s;
            }
            l = p10 * (1.0 / p00);
            u11 = p11 - l * p01;
            y1 = q1 - l * q0;
            c[1] = y1 / u11;
            c[0] = (q0 - p01 * c[1]) / p00;
        }
        scale = REGION_PRIORS_IRLS_MIN > REGION_PRIORS_IRLS_DECAY * scale ? REGION_PRIORS_IRLS_MIN
                                                                           : REGION_PRIORS_IRLS_DECAY * scale;
    }
}

/* One slab's row: region_job.umbilicus's loop body. */
static int rp_slab_row(const char *raw, long z, const long ctx[4], const double seed[2], RpRow *row)
{
    const long y0 = ctx[0], y1 = ctx[1], x0 = ctx[2], x1 = ctx[3], H = y1 - y0, W = x1 - x0;
    const long ds = REGION_PRIORS_DOWNSAMPLE, h = H / ds, w = W / ds;
    const size_t hw = (size_t)(h * w);
    float *img = (float *)malloc((size_t)(H * W) * sizeof *img), *small = (float *)malloc(hw * sizeof *small);
    float *g = (float *)malloc(hw * sizeof(float)), *tmp = (float *)malloc(hw * sizeof(float));
    float *gy = (float *)malloc(hw * sizeof(float)), *gx = (float *)malloc(hw * sizeof(float));
    float *pyy = (float *)malloc(hw * sizeof(float)), *pxx = (float *)malloc(hw * sizeof(float));
    float *pxy = (float *)malloc(hw * sizeof(float)), *coh = (float *)malloc(hw * sizeof(float));
    float *nxv = (float *)malloc(hw * sizeof(float)), *nyv = (float *)malloc(hw * sizeof(float));
    float *pos = (float *)malloc(hw * sizeof(float));
    uint8_t *mask = (uint8_t *)malloc(hw);
    double *ys = NULL, *xs = NULL, *terms = NULL;
    float *sny = NULL, *snx = NULL, *sw = NULL;
    double c[2] = {seed[0], seed[1]}, cond = NAN;
    float thr = 0.0f;
    size_t npos = 0;
    long used = 0;
    int rc = -1;
    static const long windows[2] = {REGION_PRIORS_WINDOW_A, REGION_PRIORS_WINDOW_B};
    if (!img || !small || !g || !tmp || !gy || !gx || !pyy || !pxx || !pxy || !coh || !nxv || !nyv || !pos || !mask ||
        H % ds || W % ds || h < 2 || w < 2) goto done;
    if (rp_raw_slab(raw, z, y0, y1, x0, x1, img)) goto done;
    for (long y = 0; y < h; y++)                              /* 2 x 2 means (exact: eighths of bytes) */
        for (long x = 0; x < w; x++) {
            const float *p = img + (y * ds) * W + x * ds;
            small[y * w + x] = (p[0] + p[1] + p[W] + p[W + 1]) / 4.0f;
        }
    /* fl10_survey.structure(small, 1, 4) */
    if (rp_gaussian(small, g, (size_t)h, (size_t)w, REGION_PRIORS_SIGMA_GRAD, tmp)) goto done;
    for (long y = 0; y < h; y++)
        for (long x = 0; x < w; x++) {
            const size_t i = (size_t)(y * w + x);
            gy[i] = y == 0 ? g[i + (size_t)w] - g[i] : y == h - 1 ? g[i] - g[i - (size_t)w]
                                                                  : (g[i + (size_t)w] - g[i - (size_t)w]) / 2.0f;
            gx[i] = x == 0 ? g[i + 1] - g[i] : x == w - 1 ? g[i] - g[i - 1] : (g[i + 1] - g[i - 1]) / 2.0f;
            pyy[i] = gy[i] * gy[i];
            pxx[i] = gx[i] * gx[i];
            pxy[i] = gx[i] * gy[i];
        }
    if (rp_gaussian(pyy, gy, (size_t)h, (size_t)w, REGION_PRIORS_SIGMA_TENSOR, tmp) ||   /* gy <- jyy */
        rp_gaussian(pxx, gx, (size_t)h, (size_t)w, REGION_PRIORS_SIGMA_TENSOR, tmp) ||   /* gx <- jxx */
        rp_gaussian(pxy, g, (size_t)h, (size_t)w, REGION_PRIORS_SIGMA_TENSOR, tmp)) goto done;  /* g <- jxy */
    for (size_t i = 0; i < hw; i++) {
        const float jyy = gy[i], jxx = gx[i], jxy = g[i];
        const float tr = jyy + jxx, det = jyy * jxx - jxy * jxy;
        float disc = tr * tr / 4 - det, l1 = 0, l2 = 0, ang = 0;
        disc = sqrtf(disc > 0 ? disc : 0);                      /* np.maximum(.., 0) */
        l1 = tr / 2 + disc;
        l2 = tr / 2 - disc;
        coh[i] = tr > 1e-6f ? (l1 - l2) / (l1 + l2 > 1e-6f ? l1 + l2 : 1e-6f) : 0.0f;
        ang = 0.5f * atan2f(2 * jxy, jxx - jyy);
        nxv[i] = rp_np_trig(ang, 1);
        nyv[i] = rp_np_trig(ang, 0);
    }
    /* the papyrus: small > max(20, 0.35 x the 60th percentile of its positives), or > 1 without any */
    for (size_t i = 0; i < hw; i++) if (small[i] > 0) pos[npos++] = small[i];
    if (npos) {
        float p = 0.0f;
        qsort(pos, npos, sizeof *pos, rp_f32_cmp);
        p = REGION_PRIORS_THR_FRAC * rp_percentile_f32(pos, npos, REGION_PRIORS_THR_PCT);
        thr = p > (float)REGION_PRIORS_THR_MIN ? p : (float)REGION_PRIORS_THR_MIN;
    } else {
        thr = 1.0f;
    }
    for (size_t i = 0; i < hw; i++) mask[i] = small[i] > thr;
    ys = (double *)malloc(hw * sizeof *ys);
    xs = (double *)malloc(hw * sizeof *xs);
    sny = (float *)malloc(hw * sizeof *sny);
    snx = (float *)malloc(hw * sizeof *snx);
    sw = (float *)malloc(hw * sizeof *sw);
    terms = (double *)malloc(5 * hw * sizeof *terms);
    if (!ys || !xs || !sny || !snx || !sw || !terms) goto done;
    for (int k = 0; k < 2; k++) {
        const double rad2 = (double)(windows[k] * windows[k]), inner2 = (double)(REGION_PRIORS_INNER * REGION_PRIORS_INNER);
        size_t n = 0;
        for (long y = 0; y < h; y++) {
            const double Y = (double)(y0 + y * ds) + (double)ds / 2;
            for (long x = 0; x < w; x++) {
                const size_t i = (size_t)(y * w + x);
                const double X = (double)(x0 + x * ds) + (double)ds / 2;
                const double r2 = (Y - c[0]) * (Y - c[0]) + (X - c[1]) * (X - c[1]);
                if (mask[i] && coh[i] > REGION_PRIORS_COH_MIN && r2 < rad2 && r2 > inner2) {
                    ys[n] = Y; xs[n] = X; sny[n] = nyv[i]; snx[n] = nxv[i]; sw[n] = coh[i] * coh[i];
                    n++;
                }
            }
        }
        if (n < REGION_PRIORS_MIN_PX) break;
        rp_irls(ys, xs, sny, snx, sw, n, c, &cond, terms);
        used = (long)n;
    }
    row->z = z;
    row->y = c[0];
    row->x = c[1];
    row->n = used;
    row->cond = cond;
    rc = 0;
done:
    free(img); free(small); free(g); free(tmp); free(gy); free(gx); free(pyy); free(pxx); free(pxy);
    free(coh); free(nxv); free(nyv); free(pos); free(mask); free(ys); free(xs); free(sny); free(snx); free(sw);
    free(terms);
    if (rc) fprintf(stderr, "[region_priors] the umbilicus slab z=%ld failed\n", z);
    return rc;
}

static int rp_longs(const JsonValue *a, long *out, size_t n)
{
    if (Json_array_len(a) != n) return -1;
    for (size_t i = 0; i < n; i++) {
        const JsonValue *v = Json_array_get(a, i);
        const double d = Json_as_double(v, NAN);
        if (Json_type(v) != JSON_NUMBER || d != floor(d)) return -1;
        out[i] = (long)d;
    }
    return 0;
}

static void rp_g17(FILE *f, double v)
{
    if (v != v) fputs("NaN", f);
    else fprintf(f, "%.17g", v);
}

int RegionPriors_umbilicus(const char *job_path, const char *out_path)
{
    Arena_T arena = Arena_new_sized(1 << 20);
    const char *err = NULL, *raw = NULL;
    const JsonValue *job = Json_parse_file(arena, job_path, &err);
    long ctx[4], bz[2];
    double seed[2];
    RpRow *rows = NULL;
    long nrows = 0;
    int failed = 0, rc = 1;
    FILE *out = NULL;
    if (!job || !Json_object_get(job, "schema") ||
        strcmp(Json_as_string(Json_object_get(job, "schema")) ? Json_as_string(Json_object_get(job, "schema")) : "",
               "region-umbilicus-job-v1") ||
        !(raw = Json_as_string(Json_object_get(job, "raw"))) || rp_longs(Json_object_get(job, "context_yx"), ctx, 4) ||
        rp_longs(Json_object_get(job, "box_z"), bz, 2) || Json_array_len(Json_object_get(job, "seed_yx")) != 2 ||
        ctx[1] <= ctx[0] || ctx[3] <= ctx[2] || bz[1] <= bz[0]) {
        fprintf(stderr, "[region_priors] %s: not a region-umbilicus-job-v1 (%s)\n", job_path, err ? err : "fields");
        goto done;
    }
    seed[0] = Json_as_double(Json_array_get(Json_object_get(job, "seed_yx"), 0), NAN);
    seed[1] = Json_as_double(Json_array_get(Json_object_get(job, "seed_yx"), 1), NAN);
    for (long z = bz[0] + REGION_PRIORS_CUBE / 2; z < bz[1]; z += REGION_PRIORS_CUBE) nrows++;
    rows = (RpRow *)calloc((size_t)nrows + 1, sizeof *rows);
    if (!rows) goto done;
    {
        long i = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) reduction(|:failed)
#endif
        for (i = 0; i < nrows; i++)
            if (rp_slab_row(raw, bz[0] + REGION_PRIORS_CUBE / 2 + i * REGION_PRIORS_CUBE, ctx, seed, &rows[i])) failed = 1;
    }
    if (failed) goto done;
    out = fopen(out_path, "wb");
    if (!out) {
        fprintf(stderr, "[region_priors] cannot write %s\n", out_path);
        goto done;
    }
    fprintf(out, "{\"rows\": [");
    for (long i = 0; i < nrows; i++) {
        fprintf(out, "%s{\"z\": %ld, \"y\": ", i ? ", " : "", rows[i].z);
        rp_g17(out, rows[i].y);
        fprintf(out, ", \"x\": ");
        rp_g17(out, rows[i].x);
        fprintf(out, ", \"n\": %ld, \"cond\": ", rows[i].n);
        rp_g17(out, rows[i].cond);
        fprintf(out, "}");
    }
    fprintf(out, "]}\n");
    rc = fclose(out) == 0 ? 0 : 1;
done:
    free(rows);
    Arena_dispose(&arena);
    return rc;
}

/* ================================================================ the wrap pitch */

/* Page `page` of a multipage uint8 cube TIFF into dst (side x side). */
static int rp_cube_page(const char *path, int page, uint8_t *dst, long side)
{
    TIFF *t = TIFFOpen(path, "r");
    uint32_t w = 0, h = 0;
    int rc = -1;
    if (!t) {
        fprintf(stderr, "[region_priors] cannot open %s\n", path);
        return -1;
    }
    if (TIFFSetDirectory(t, (tdir_t)page) && TIFFGetField(t, TIFFTAG_IMAGEWIDTH, &w) &&
        TIFFGetField(t, TIFFTAG_IMAGELENGTH, &h) && (long)w == side && (long)h == side &&
        TIFFScanlineSize(t) == (tmsize_t)side) {
        rc = 0;
        for (uint32_t y = 0; y < h && !rc; y++)
            if (TIFFReadScanline(t, dst + (size_t)y * (size_t)side, y, 0) < 0) rc = -1;
    }
    if (rc) fprintf(stderr, "[region_priors] %s: no %ld x %ld uint8 page %d\n", path, side, side, page);
    TIFFClose(t);
    return rc;
}

/* The cubes a prediction grid lists in <pred>/empty.json (region_job's f0.skip_empty, 2026-11-05): known all-zero
 * predictions without a file, sorted for bsearch. */
typedef struct {
    const char **ids;
    size_t n;
} RpEmpty;

static int rp_str_cmp(const void *a, const void *b)
{
    return strcmp(*(const char *const *)a, *(const char *const *)b);
}

/* 0 when <pred>/empty.json is absent (nothing listed) or read; -1 when present but has no "cubes" array of strings */
static int rp_load_empty(Arena_T arena, const char *pred, RpEmpty *e)
{
    char path[2200];
    const char *err = NULL;
    FILE *f = NULL;
    const JsonValue *j = NULL, *cubes = NULL;
    e->ids = NULL;
    e->n = 0;
    snprintf(path, sizeof path, "%s/empty.json", pred);
    f = fopen(path, "rb");
    if (!f) return 0;
    fclose(f);
    j = Json_parse_file(arena, path, &err);
    cubes = j ? Json_object_get(j, "cubes") : NULL;
    if (!cubes || Json_type(cubes) != JSON_ARRAY) {
        fprintf(stderr, "[region_priors] %s: no \"cubes\" list (%s)\n", path, err ? err : "fields");
        return -1;
    }
    e->n = Json_array_len(cubes);
    e->ids = (const char **)ARENA_ALLOC(arena, (e->n ? e->n : 1) * sizeof *e->ids);
    for (size_t i = 0; i < e->n; i++)
        if (!(e->ids[i] = Json_as_string(Json_array_get(cubes, i)))) {
            fprintf(stderr, "[region_priors] %s: a listed cube is not a string\n", path);
            return -1;
        }
    qsort(e->ids, e->n, sizeof *e->ids, rp_str_cmp);
    return 0;
}

static int rp_is_empty(const RpEmpty *e, const char *id)
{
    return e && e->n && bsearch(&id, e->ids, e->n, sizeof *e->ids, rp_str_cmp) != NULL;
}

/* region_job.pitch's spacings of one axis row (z, ay, ax): appended to *sp (count *n, capacity *cap). A cube listed in
 * the grid's empty.json reads as zeros; any other missing cube fails, as before. */
static int rp_pitch_row(const char *pred, const RpEmpty *empty, const long box[6], long z, double ay, double ax,
                        double **sp, size_t *n, size_t *cap)
{
    const long C = REGION_PRIORS_CUBE, ny = box[3] - box[2], nx = box[5] - box[4], zc = (z / C) * C;
    const double step = (2 * 3.141592653589793) / (double)REGION_PRIORS_PITCH_RAYS;
    const long nr = (long)((REGION_PRIORS_PITCH_R1 - REGION_PRIORS_PITCH_R0) / REGION_PRIORS_PITCH_DR);
    uint8_t *sl = (uint8_t *)calloc((size_t)(ny * nx), 1), *page = (uint8_t *)malloc((size_t)(C * C));
    double *starts = (double *)malloc((size_t)nr * sizeof *starts);
    int rc = -1;
    if (!sl || !page || !starts) goto done;
    for (long y = box[2]; y < box[3]; y += C)
        for (long x = box[4]; x < box[5]; x += C) {
            char path[2200], id[32];
            snprintf(id, sizeof id, "z%05ld_y%05ld_x%05ld", zc, y, x);
            if (rp_is_empty(empty, id))
                memset(page, 0, (size_t)(C * C));                     /* listed empty: a known all-zero prediction */
            else {
                snprintf(path, sizeof path, "%s/%s.tif", pred, id);
                if (rp_cube_page(path, (int)(z - zc), page, C)) goto done;
            }
            for (long r = 0; r < C; r++)
                memcpy(sl + (size_t)((y - box[2] + r) * nx + (x - box[4])), page + (size_t)(r * C), (size_t)C);
        }
    for (int k = 0; k < REGION_PRIORS_PITCH_RAYS; k++) {
        const double t = (double)k * step, s = sin(t), c = cos(t);
        size_t ns = 0;
        int have = 0, prev = 0;
        for (long i = 0; i < nr; i++) {
            const double r = REGION_PRIORS_PITCH_R0 + (double)i * REGION_PRIORS_PITCH_DR;
            const long yy = (long)nearbyint(ay + r * s - (double)box[2]);
            const long xx = (long)nearbyint(ax + r * c - (double)box[4]);
            int v = 0;
            if (yy < 0 || yy >= ny || xx < 0 || xx >= nx) continue;
            v = sl[yy * nx + xx] > 0;
            if (have && v && !prev) starts[ns++] = r;
            prev = v;
            have = 1;
        }
        if (ns >= 3)
            for (size_t j = 1; j < ns; j++) {
                const double d = starts[j] - starts[j - 1];
                if (!(d > REGION_PRIORS_PITCH_DMIN && d < REGION_PRIORS_PITCH_DMAX)) continue;
                if (*n == *cap) {
                    double *grown = (double *)realloc(*sp, 2 * *cap * sizeof **sp);
                    if (!grown) goto done;
                    *sp = grown;
                    *cap *= 2;
                }
                (*sp)[(*n)++] = d;
            }
    }
    rc = 0;
done:
    free(sl);
    free(page);
    free(starts);
    return rc;
}

int RegionPriors_pitch(const char *job_path, const char *out_path)
{
    Arena_T arena = Arena_new_sized(1 << 20);
    const char *err = NULL, *pred = NULL;
    const JsonValue *job = Json_parse_file(arena, job_path, &err), *axis = NULL;
    long box[6];
    size_t n = 0, cap = 4096;
    double *sp = (double *)malloc(cap * sizeof *sp);
    int rc = 1;
    FILE *out = NULL;
    RpEmpty empty = { NULL, 0 };
    const char *schema = job ? Json_as_string(Json_object_get(job, "schema")) : NULL;
    if (!sp || !job || !schema || strcmp(schema, "region-pitch-job-v1") ||
        !(pred = Json_as_string(Json_object_get(job, "pred"))) || rp_longs(Json_object_get(job, "box"), box, 6) ||
        Json_type(axis = Json_object_get(job, "axis")) != JSON_ARRAY || (box[3] - box[2]) % REGION_PRIORS_CUBE ||
        (box[5] - box[4]) % REGION_PRIORS_CUBE) {
        fprintf(stderr, "[region_priors] %s: not a region-pitch-job-v1 (%s)\n", job_path, err ? err : "fields");
        goto done;
    }
    if (rp_load_empty(arena, pred, &empty)) goto done;
    for (size_t i = 0; i < Json_array_len(axis); i++) {
        const JsonValue *r = Json_array_get(axis, i);
        const double zd = Json_as_double(Json_array_get(r, 0), NAN);
        if (Json_array_len(r) != 3 || zd != floor(zd) ||
            rp_pitch_row(pred, &empty, box, (long)zd, Json_as_double(Json_array_get(r, 1), NAN),
                         Json_as_double(Json_array_get(r, 2), NAN), &sp, &n, &cap)) goto done;
    }
    out = fopen(out_path, "wb");
    if (!out) {
        fprintf(stderr, "[region_priors] cannot write %s\n", out_path);
        goto done;
    }
    fprintf(out, "{\"samples\": %zu", n);
    if (n >= REGION_PRIORS_PITCH_MIN_SAMPLES) {
        static const double qs[4] = {10, 25, 50, 75};
        static const char *names[4] = {"p10", "p25", "p50", "p75"};
        qsort(sp, n, sizeof *sp, rp_f64_cmp);
        for (int k = 0; k < 4; k++) {
            fprintf(out, ", \"%s\": ", names[k]);
            rp_g17(out, rp_percentile_f64(sp, n, qs[k]));
        }
    }
    fprintf(out, "}\n");
    rc = fclose(out) == 0 ? 0 : 1;
done:
    free(sp);
    Arena_dispose(&arena);
    return rc;
}

int RegionPriors_trig_file(const char *in_path, const char *out_path)
{
    FILE *in = fopen(in_path, "rb"), *out = NULL;
    float x = 0.0f, pair[2];
    int rc = 1;
    if (!in) return 1;
    out = fopen(out_path, "wb");
    if (out) {
        rc = 0;
        while (fread(&x, sizeof x, 1, in) == 1) {
            pair[0] = rp_np_trig(x, 1);
            pair[1] = rp_np_trig(x, 0);
            if (fwrite(pair, sizeof pair, 1, out) != 1) { rc = 1; break; }
        }
        if (fclose(out) != 0) rc = 1;
    }
    fclose(in);
    return rc;
}

/* ================================================================ selftest */

#include "region_priors_test.inc"
