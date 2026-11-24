#include "ann_level.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace ann {

/* the reference's constants (scripts/ink/ink_saturation_guard.py: SIGMA_MM, LEVEL_INNER_MM, LEVEL_BETA, LEVEL_REF_Q,
 * STEP, P_CLIP) */
static const double kSigmaMm = 1.5;       /* a zone's scale: about half a letter height */
static const double kInnerMm = 0.4;       /* how far the soft minimum looks for the level between strokes */
static const double kBeta = 2.0;          /* sharpness of the soft minimum (per unit of log-odds) */
static const double kRefQ = 0.75;         /* the sheet's reference floor: this quantile of the local floor */
static const double kDefaultVoxelUm = 9.362;
static const int kStep = 8;
static const int kMaxCells = 8192;        /* a side of the field's texture */
static const double kClip = 1.0 / 255.0;  /* log-odds are taken of p clipped to [1/255, 254/255]: the map's own resolution */

/* scipy.ndimage.gaussian_filter(a, sigma, mode='constant') in place: the kernel exp(-i^2 / (2 sigma^2)) out to
 * int(4 sigma + 0.5), normalized, zeros outside the array; along the rows' axis first, then along the columns', the
 * first pass stored in T as the reference stores it in the array's own type. */
template <class T> static void gauss(std::vector<T> &a, int w, int h, double sigma)
{
    const int r = (int)(4.0 * sigma + 0.5);
    if (r < 1 || a.empty()) return;
    std::vector<double> k((size_t)r + 1);
    double sum = 0.0;
    for (int i = 0; i <= r; i++) {
        k[(size_t)i] = std::exp(-0.5 * (double)i * (double)i / (sigma * sigma));
        sum += i ? 2.0 * k[(size_t)i] : k[(size_t)i];
    }
    for (double &v : k) v /= sum;
    std::vector<T> tmp(a.size());
#pragma omp parallel
    {
        std::vector<double> acc((size_t)w);
#pragma omp for schedule(static)
        for (int y = 0; y < h; y++) {                     /* axis 0: each output row gathers its neighbour rows */
            std::fill(acc.begin(), acc.end(), 0.0);
            const int j0 = std::max(0, y - r), j1 = std::min(h - 1, y + r);
            for (int j = j0; j <= j1; j++) {
                const double kj = k[(size_t)(j > y ? j - y : y - j)];
                const T *src = &a[(size_t)j * (size_t)w];
                for (int x = 0; x < w; x++) acc[(size_t)x] += kj * (double)src[x];
            }
            T *dst = &tmp[(size_t)y * (size_t)w];
            for (int x = 0; x < w; x++) dst[x] = (T)acc[(size_t)x];
        }
#pragma omp for schedule(static)
        for (int y = 0; y < h; y++) {                     /* axis 1 */
            const T *src = &tmp[(size_t)y * (size_t)w];
            T *dst = &a[(size_t)y * (size_t)w];
            for (int x = 0; x < w; x++) {
                const int i0 = std::max(0, x - r), i1 = std::min(w - 1, x + r);
                double s = 0.0;
                for (int i = i0; i <= i1; i++) s += k[(size_t)(i > x ? i - x : x - i)] * (double)src[i];
                dst[x] = (T)s;
            }
        }
    }
}

bool level_field(int W, int H, const std::function<void(int y, uint8_t *dst)> &row, double voxel_um, LevelField &out)
{
    out = LevelField();
    if (W <= 0 || H <= 0 || !row) return false;
    if (!(voxel_um > 0.0)) voxel_um = kDefaultVoxelUm;
    int step = kStep;
    while ((W + step - 1) / step > kMaxCells || (H + step - 1) / step > kMaxCells) step *= 2;
    const int ww = (W + step - 1) / step, hh = (H + step - 1) / step;
    const size_t n = (size_t)ww * (size_t)hh;
    float lut[256];                                       /* exp(-beta logit(p)): the soft minimum's weight of a map value */
    lut[0] = 0.0f;                                        /* 0 = off the sheet */
    for (int v = 1; v < 256; v++) {
        const double q = std::min(std::max((double)v / 255.0, kClip), 1.0 - kClip);
        lut[v] = (float)std::exp(-kBeta * std::log(q / (1.0 - q)));
    }
    std::vector<double> num(n, 0.0);                      /* per cell: the weights' sum, and the sheet pixels counted */
    std::vector<float> den(n, 0.0f);
#pragma omp parallel
    {
        std::vector<uint8_t> buf((size_t)W);
#pragma omp for schedule(dynamic, 16)
        for (int cy = 0; cy < hh; cy++) {
            double *nr = &num[(size_t)cy * (size_t)ww];
            float *dr = &den[(size_t)cy * (size_t)ww];
            const int y1 = std::min(H, (cy + 1) * step);
            for (int y = cy * step; y < y1; y++) {
                row(y, buf.data());
                for (int cx = 0; cx < ww; cx++) {
                    const int x1 = std::min(W, (cx + 1) * step);
                    float s = 0.0f;
                    int c = 0;
                    for (int x = cx * step; x < x1; x++) { const uint8_t v = buf[(size_t)x]; s += lut[v]; c += v != 0; }
                    nr[cx] += (double)s;
                    dr[cx] += (float)c;
                }
            }
        }
    }
    const double inner = kInnerMm * 1000.0 / voxel_um / (double)step, outer = kSigmaMm * 1000.0 / voxel_um / (double)step;
    std::vector<float> on(n), d1 = den;
    for (size_t i = 0; i < n; i++) on[i] = den[i] > 0.0f ? 1.0f : 0.0f;
    std::vector<double> n1 = num;
    gauss(n1, ww, hh, inner);
    gauss(d1, ww, hh, inner);
    std::vector<float> floor_(n);                         /* the level between strokes, then a zone's property */
    for (size_t i = 0; i < n; i++)
        floor_[i] = (float)(-std::log(std::max(n1[i], 1e-30) / std::max((double)d1[i], 1e-6)) / kBeta) * on[i];
    gauss(floor_, ww, hh, outer);
    gauss(on, ww, hh, outer);
    std::vector<float> sheet;
    sheet.reserve(n);
    for (size_t i = 0; i < n; i++) {
        floor_[i] = floor_[i] / std::max(on[i], 1e-6f);
        if (den[i] > 0.5f) sheet.push_back(floor_[i]);
    }
    if (sheet.empty()) return false;
    /* numpy.quantile's linear rule at (n - 1) q */
    const double pos = (double)(sheet.size() - 1) * kRefQ;
    const size_t lo = (size_t)pos;
    std::nth_element(sheet.begin(), sheet.begin() + (std::ptrdiff_t)lo, sheet.end());
    const double a = sheet[lo];
    const double b = lo + 1 < sheet.size() ? *std::min_element(sheet.begin() + (std::ptrdiff_t)lo + 1, sheet.end()) : a;
    const double b0 = a + (b - a) * (pos - (double)lo);
    out.step = step; out.w = ww; out.h = hh; out.b0 = (float)b0;
    out.excess.resize(n);
    float top = 0.0f;
    for (size_t i = 0; i < n; i++) {
        const float e = std::max(floor_[i] - (float)b0, 0.0f);
        out.excess[i] = e;
        if (e > top) top = e;
    }
    out.max_excess = top;
    return true;
}

std::vector<uint16_t> LevelField::texels() const
{
    std::vector<uint16_t> t(excess.size());
    for (size_t i = 0; i < excess.size(); i++)
        t[i] = (uint16_t)(std::min(std::max(excess[i] / kRange, 0.0f), 1.0f) * 65535.0f + 0.5f);
    return t;
}

float LevelField::at(double x, double y) const
{
    if (!ready()) return 0.0f;
    const double gx = std::min(std::max((x + 0.5) / (double)step - 0.5, 0.0), (double)(w - 1));
    const double gy = std::min(std::max((y + 0.5) / (double)step - 0.5, 0.0), (double)(h - 1));
    const int x0 = (int)gx, y0 = (int)gy, x1 = std::min(w - 1, x0 + 1), y1 = std::min(h - 1, y0 + 1);
    const double fx = gx - (double)x0, fy = gy - (double)y0;
    const float *r0 = &excess[(size_t)y0 * (size_t)w], *r1 = &excess[(size_t)y1 * (size_t)w];
    return (float)((r0[x0] * (1.0 - fx) + r0[x1] * fx) * (1.0 - fy) + (r1[x0] * (1.0 - fx) + r1[x1] * fx) * fy);
}

float level_apply(float m, float excess)
{
    const float q = std::min(std::max(m, (float)kClip), 1.0f - (float)kClip);
    return q / (q + (1.0f - q) * std::exp(excess));       /* = sigmoid(logit(q) - excess) */
}

/* ---- selftest ---------------------------------------------------------------------- */

/* the fixture map of the reference numbers below: a page, a saturated zone with strokes, an off-sheet strip and hole */
static const int kFw = 640, kFh = 448;
static uint8_t fixture_px(int x, int y)
{
    int v = 40 + (x * 7 + y * 13) % 23;
    if (x >= 160 && x < 480 && y >= 96 && y < 352) {
        v = 200 + (x * 5 + y * 3) % 31;
        if ((x / 16) % 3 == 0) v = 245;
    }
    if (x >= 600) v = 0;
    if ((x - 80) * (x - 80) + (y - 380) * (y - 380) < 900) v = 0;
    return (uint8_t)v;
}

int level_selftest()
{
    int fails = 0;
    auto near = [](double a, double b, double tol) { return std::fabs(a - b) <= tol; };
    LevelField f;
    bool ok = level_field(kFw, kFh, [](int y, uint8_t *dst) { for (int x = 0; x < kFw; x++) dst[x] = fixture_px(x, y); }, 40.0, f);
    fails += !ok || f.step != 8 || f.w != 80 || f.h != 56;
    /* scripts/ink/ink_saturation_guard.py on the same map (floor_coarse, reference_floor, level; valid = map > 0,
     * voxel 40 um): b0 0.009281, the largest excess 1.821352, and the cells and pixels below */
    if (ok && f.w == 80 && f.h == 56) {
        fails += !near(f.b0, 0.009281, 2e-3) || !near(f.max_excess, 1.821352, 2e-3);
        static const struct { int cy, cx; float e; } cells[] = {
            {28, 40, 1.821348f}, {5, 5, 0.0f}, {28, 20, 0.0f}, {28, 22, 0.344842f}, {28, 24, 0.846833f}, {28, 27, 1.408901f},
            {14, 40, 0.341196f}, {16, 40, 0.843938f}, {41, 55, 0.0f}, {13, 22, 0.0f}, {30, 58, 0.073016f}, {47, 10, 0.0f}};
        for (const auto &c : cells) fails += !near(f.excess[(size_t)c.cy * 80 + (size_t)c.cx], c.e, 2e-3);
        static const struct { int y, x, v; float e, out; } px[] = {
            {224, 320, 209, 1.821350f, 0.423687f}, {224, 190, 210, 0.679840f, 0.702787f}, {224, 200, 245, 0.969658f, 0.902825f},
            {130, 300, 245, 0.797316f, 0.916931f}, {120, 250, 245, 0.438264f, 0.940498f}, {40, 40, 58, 0.0f, 0.227451f},
            {335, 470, 207, 0.0f, 0.811765f}, {200, 215, 201, 1.300076f, 0.503561f}};
        for (const auto &p : px) {
            fails += fixture_px(p.x, p.y) != p.v;
            const float e = f.at(p.x, p.y);
            fails += !near(e, p.e, 2e-3) || !near(level_apply((float)p.v / 255.0f, e), p.out, 1e-3);
        }
        /* removal only, and nothing where the floor is the page's: every excess >= 0, a levelled value never above the map's */
        bool lower = true;
        for (float e : f.excess) lower = lower && e >= 0.0f;
        for (int v = 1; v < 256; v++) lower = lower && level_apply((float)v / 255.0f, 0.7f) <= std::min(std::max(v / 255.0f, 1 / 255.0f), 254 / 255.0f) + 1e-6f;
        fails += !lower || !near(level_apply(0.5f, 0.0f), 0.5, 1e-6) || !near(level_apply(0.0f, 0.0f), 1.0 / 255.0, 1e-6);
        /* the texture's texels keep the excess to the texture's resolution */
        std::vector<uint16_t> t = f.texels();
        bool round = t.size() == f.excess.size();
        for (size_t i = 0; round && i < t.size(); i++) round = near((double)t[i] / 65535.0 * LevelField::kRange, f.excess[i], 2.0 * LevelField::kRange / 65535.0);
        fails += !round;
        /* the map mirrored left-right (a turned piece's frame): the field mirrored */
        LevelField m;
        ok = level_field(kFw, kFh, [](int y, uint8_t *dst) { for (int x = 0; x < kFw; x++) dst[x] = fixture_px(kFw - 1 - x, y); }, 40.0, m);
        bool mirrored = ok && m.w == f.w && m.h == f.h && near(m.b0, f.b0, 1e-4);
        for (int cy = 0; mirrored && cy < f.h; cy++)
            for (int cx = 0; mirrored && cx < f.w; cx++)
                mirrored = near(m.excess[(size_t)cy * 80 + (size_t)(79 - cx)], f.excess[(size_t)cy * 80 + (size_t)cx], 1e-4);
        fails += !mirrored;
    }
    /* a sheet without a saturated zone is left alone */
    LevelField flat;
    ok = level_field(500, 300, [](int y, uint8_t *dst) { for (int x = 0; x < 500; x++) dst[x] = (uint8_t)(60 + (x + y) % 2); }, 40.0, flat);
    fails += !ok || flat.max_excess > 1e-3f;
    /* nothing on the sheet: no field */
    LevelField none;
    fails += level_field(64, 64, [](int, uint8_t *dst) { std::fill(dst, dst + 64, (uint8_t)0); }, 40.0, none) || none.ready();
    fails += level_field(0, 64, nullptr, 40.0, none) || none.ready();
    /* a map too wide for one texture at 8 px per cell takes 16 */
    LevelField wide;
    ok = level_field(8192 * 8 + 1, 16, [](int, uint8_t *dst) { std::fill(dst, dst + 8192 * 8 + 1, (uint8_t)90); }, 0.0, wide);
    fails += !ok || wide.step != 16 || wide.w != 4097 || wide.h != 1 || wide.max_excess > 1e-3f;
    std::fprintf(stderr, "  ann_level selftest: %s\n", fails ? "FAIL" : "ok");
    return fails;
}

}  // namespace ann
