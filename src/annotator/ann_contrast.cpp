#include "ann_contrast.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>

namespace ann {
namespace {
constexpr int tile = 64, bins = 256;
constexpr int limit = 2 * tile * tile / bins;

int reflected(int p, int length)
{
    if (length <= 1) return 0;
    const int period = 2 * (length - 1);
    p %= period;
    return p < length ? p : period - p;
}

float percentile(const std::array<uint64_t, bins> &h, uint64_t count, double fraction)
{
    const double index = (double)(count - 1) * fraction;
    const uint64_t lo = (uint64_t)std::floor(index), hi = (uint64_t)std::ceil(index);
    uint64_t seen = 0;
    int a = -1;
    for (int i = 0; i < bins; i++) {
        seen += h[i];
        if (a < 0 && seen > lo) a = i;
        if (seen > hi) return (float)(a + (i - a) * (index - (double)lo));
    }
    return 255.0f;
}

uint8_t byte(float value)
{
    return (uint8_t)std::clamp((int)std::nearbyint(value), 0, 255);
}
}

bool clahe_display(Gray8 &im, const Gray8 &valid, const std::atomic<bool> &cancel,
                   const std::function<void(int, int)> &progress, std::string &err)
{
    const int w = im.w, h = im.h;
    if (w <= 0 || h <= 0 || valid.w != w || valid.h != h || im.px.size() != (size_t)w*h || valid.px.size() != im.px.size()) {
        err = "CLAHE: image and valid mask dimensions differ"; return false;
    }
    std::array<uint64_t, bins> hist{};
    uint64_t count = 0;
    for (int y = 0; y < h; y++) {
        if (cancel) { err = "cancelled"; return false; }
        for (int x = 0; x < w; x++) {
            const size_t p = (size_t)y*w+x;
            if (valid.px[p]) { hist[im.px[p]]++; count++; }
        }
    }
    const float lo = count ? percentile(hist, count, .005) : 0.0f;
    const float hi = count ? percentile(hist, count, .995) : 0.0f;
    if (!count || hi <= lo) {
        for (size_t i = 0; i < im.px.size(); i++) if (!valid.px[i]) im.px[i] = 0;
        if (progress) progress(0, h);
        return true;
    }
    const float scale = 255.0f / (hi - lo);
    std::array<uint8_t, bins> window{};
    for (int i = 0; i < bins; i++) window[i] = byte((i - lo)*scale);
    std::array<uint64_t, bins> window_hist{};
    for (int i = 0; i < bins; i++) window_hist[window[i]] += hist[i];
    const uint8_t fill = (uint8_t)percentile(window_hist, count, .5);
    const int nx = (w + tile - 1)/tile, ny = (h + tile - 1)/tile;
    std::vector<std::array<uint8_t, bins>> lut((size_t)nx*ny);
    /* Compatibility target: OpenCV CLAHE's clipped-CDF and centre-aligned
     * interpolation (modules/imgproc/src/clahe.cpp). The native implementation
     * uses fixed tile sizes, independent of image extent and UI zoom. */
    for (int ty = 0; ty < ny; ty++) {
        if (cancel) { err = "cancelled"; return false; }
        for (int tx = 0; tx < nx; tx++) {
            std::array<int, bins> counts{};
            for (int dy = 0; dy < tile; dy++) {
                const size_t row = (size_t)reflected(ty*tile+dy, h)*w;
                for (int dx = 0; dx < tile; dx++) {
                    const size_t p = row + reflected(tx*tile+dx, w);
                    counts[valid.px[p] ? window[im.px[p]] : fill]++;
                }
            }
            int excess = 0;
            for (int &c : counts) { excess += std::max(0, c-limit); c = std::min(c, limit); }
            const int equal = excess / bins;
            const int residual = excess % bins;
            const int spacing = residual ? std::max(1, bins / residual) : bins;
            for (int i = 0; i < residual; i++) counts[i*spacing]++;
            int cumulative = 0;
            auto &table = lut[(size_t)ty*nx+tx];
            for (int i = 0; i < bins; i++) {
                cumulative += counts[i] + equal;
                table[i] = byte(cumulative*(255.0f/(tile*tile)));
            }
        }
    }
    /* All histograms are complete, so reading/writing one pixel in place
     * cannot feed processed pixels into neighbouring tiles. */
    for (int y = 0; y < h; y++) {
        if (cancel) { err = "cancelled"; return false; }
        const float gy = (float)y/tile - .5f;
        const int iy = (int)std::floor(gy);
        const float fy = gy-iy;
        const size_t ya = (size_t)std::max(0, iy)*nx, yb = (size_t)std::min(ny-1, iy+1)*nx;
        for (int x = 0; x < w; x++) {
            const size_t p = (size_t)y*w+x;
            if (!valid.px[p]) { im.px[p] = 0; continue; }
            const float gx = (float)x/tile - .5f;
            const int ix = (int)std::floor(gx);
            const float fx = gx-ix;
            const int xa = std::max(0, ix), xb = std::min(nx-1, ix+1), v = window[im.px[p]];
            const float top = lut[ya+xa][v]*(1.0f-fx)+lut[ya+xb][v]*fx;
            const float bottom = lut[yb+xa][v]*(1.0f-fx)+lut[yb+xb][v]*fx;
            im.px[p] = byte(top*(1.0f-fy)+bottom*fy);
        }
        if (progress && ((y+1)%128 == 0 || y+1 == h)) {
            const int first = (y/128)*128;
            progress(first, y+1-first);
        }
    }
    return true;
}

bool display_levels(const Gray8 &image, const Gray8 *valid, double q_lo, double q_hi, float &lo, float &hi, int stride)
{
    lo = 0.0f; hi = 1.0f;
    std::array<uint64_t, bins> h{};
    const bool masked = valid && valid->w == image.w && valid->h == image.h && valid->px.size() == image.px.size();
    const size_t s = (size_t)std::max(1, stride);
    if ((size_t)image.w * (size_t)image.h != image.px.size()) return false;
    for (size_t y = 0; y < (size_t)image.h; y += s)
        for (size_t x = 0, i = y * (size_t)image.w; x < (size_t)image.w; x += s, i += s)
            if (image.px[i] && (!masked || valid->px[i])) h[image.px[i]]++;
    uint64_t n = 0;
    for (uint64_t c : h) n += c;
    if (!n) return false;
    lo = percentile(h, n, q_lo / 100.0) / 255.0f;
    hi = percentile(h, n, q_hi / 100.0) / 255.0f;
    if (hi <= lo) hi = std::min(1.0f, lo + 1.0f / 255.0f);
    return true;
}

int contrast_selftest()
{
    Gray8 a, mask;
    a.w = mask.w = 137; a.h = mask.h = 93;
    a.px.resize((size_t)a.w*a.h); mask.px.assign(a.px.size(), 1);
    for (int y = 0; y < a.h; y++) for (int x = 0; x < a.w; x++) a.px[(size_t)y*a.w+x] = (uint8_t)(90+(x*7+y*3)%60);
    mask.px[0] = 0;
    Gray8 b = a;
    std::atomic<bool> cancel{false};
    std::string err;
    int rows = 0;
    bool ok = clahe_display(a, mask, cancel, [&](int, int n) { rows += n; }, err);
    int fails = !ok || a.px[0] != 0 || a.px == b.px || rows != a.h;
    cancel = true;
    fails += clahe_display(b, mask, cancel, nullptr, err) || err != "cancelled";
    cancel = false; mask.px.assign(mask.px.size(), 0);
    fails += !clahe_display(b, mask, cancel, nullptr, err) || std::any_of(b.px.begin(), b.px.end(), [](uint8_t v) { return v != 0; });
    /* the ink display's levels: numpy's linear percentiles over the nonzero pixels inside the mask.  1..100 once each:
     * np.percentile(1..100, 50) = 50.5, (.., 99.9) = 99.901, (.., 1) = 1.99, (.., 99.5) = 99.505 */
    Gray8 m, v;
    m.w = v.w = 20; m.h = v.h = 6;
    m.px.assign(120, 0); v.px.assign(120, 1);
    for (int i = 0; i < 100; i++) m.px[(size_t)i] = (uint8_t)(i + 1);
    m.px[110] = 200; v.px[110] = 0;                       /* off the sheet: not counted */
    float lo = 0, hi = 0;
    auto near = [](float a, double b) { return std::fabs((double)a * 255.0 - b) < 1e-3; };
    fails += !display_levels(m, &v, 50.0, 99.9, lo, hi) || !near(lo, 50.5) || !near(hi, 99.901);
    fails += !display_levels(m, &v, 1.0, 99.5, lo, hi) || !near(lo, 1.99) || !near(hi, 99.505);
    fails += !display_levels(m, nullptr, 50.0, 100.0, lo, hi) || !near(hi, 200.0);   /* no mask: every nonzero pixel */
    Gray8 z;
    z.w = z.h = 4; z.px.assign(16, 0);
    fails += display_levels(z, nullptr, 50.0, 99.9, lo, hi) || lo != 0.0f || hi != 1.0f;   /* nothing: the identity */
    std::fprintf(stderr, "  ann_contrast selftest: %s\n", fails ? "FAIL" : "ok");
    return fails;
}
}
