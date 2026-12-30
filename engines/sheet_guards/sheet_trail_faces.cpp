// Lift sparse reader cells in original face order. Packed UV can be millions of
// pixels wide, so preserve the half-pixel offset and interpolation in double.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif

// The float32 XYZ section precedes packed float64 UV. With an odd number
// of vertices the UV records begin on a 4-byte boundary.
#pragma pack(push, 4)
struct UV { double u, v; };
#pragma pack(pop)
static_assert(sizeof(UV) == 16 && alignof(UV) == 4);
struct Point { float a[3]; };
struct Sample { double a[3]; };
struct Face { int i[3]; };
struct Span { int first, stop; };

static Point triangle_normal(const Point &a, const Point &b, const Point &c) {
    float p[3], q[3];
    for (int d = 0; d < 3; ++d) {
        p[d] = b.a[d] - a.a[d];
        q[d] = c.a[d] - a.a[d];
    }
    Point n{{p[1]*q[2] - p[2]*q[1], p[2]*q[0] - p[0]*q[2], p[0]*q[1] - p[1]*q[0]}};
    const float length = std::sqrt(n.a[0]*n.a[0] + n.a[1]*n.a[1] + n.a[2]*n.a[2]);
    for (float &x : n.a)
        x = length > 1.e-8f ? x / length : std::numeric_limits<float>::quiet_NaN();
    return n;
}

// One head per 8x8 tile and one link per query. This avoids a full-resolution
// owner raster, and the triangle scan touches only tiles in its bounding box.
API int trail_faces(const UV *uv, const Point *xyz, int nv, const Face *tri, int nf,
                    const Span *runs, int count, int u0, int width, int height,
                    const int *u, const int *v, int queries, Sample *out, Point *normal,
                    uint8_t *conflict) try {
    if (u0 < 0 || width <= 0 || height <= 0 || nv <= 0 || nf <= 0 || count < 0 || queries < 0)
        return -1;
    constexpr int tile = 8;
    const int cols = (width - 1) / tile + 1, rows = (height - 1) / tile + 1;
    std::vector<int> heads(size_t(rows) * cols, -1), next(queries);
    for (int i = 0; i < queries; ++i) {
        if (u[i] < u0 || u[i] - u0 >= width || v[i] < 0 || v[i] >= height)
            return -2;
        int &head = heads[size_t(v[i] / tile) * cols + (u[i] - u0) / tile];
        next[i] = head;
        head = i;
    }
    for (int r = 0; r < count; ++r) {
        if (runs[r].first < 0 || runs[r].stop > nf || runs[r].first > runs[r].stop)
            return -3;
        for (int i = runs[r].first; i < runs[r].stop; ++i) {
            const int *f = tri[i].i;
            for (int k = 0; k < 3; ++k)
                if (unsigned(f[k]) >= unsigned(nv)) return -4;
            const UV a = uv[f[0]], b = uv[f[1]], c = uv[f[2]];
            const double du = b.u-a.u, dv = b.v-a.v, eu = c.u-a.u, ev = c.v-a.v;
            const double det = du*ev - dv*eu;
            if (!std::isfinite(det)) return -5;
            if (std::abs(det) < 1.e-9) continue;
            const double left = std::min({a.u,b.u,c.u}) - 1.e-8;
            const double right = std::max({a.u,b.u,c.u}) + 1.e-8;
            const double top = std::min({a.v,b.v,c.v}) - 1.e-8;
            const double bottom = std::max({a.v,b.v,c.v}) + 1.e-8;
            const double x0 = std::max(0., std::ceil(left  - u0 - .5));
            const double x1 = std::min(width - 1., std::floor(right - u0 - .5));
            const double y0 = std::max(0., std::ceil(top - .5));
            const double y1 = std::min(height - 1., std::floor(bottom - .5));
            if (x0 > x1 || y0 > y1) continue;
            for (int ty = int(y0)/tile; ty <= int(y1)/tile; ++ty) {
                for (int tx = int(x0)/tile; tx <= int(x1)/tile; ++tx) {
                    for (int j = heads[size_t(ty)*cols + tx]; j >= 0; j = next[j]) {
                        const double x = u[j] + .5, y = v[j] + .5;
                        if (conflict[j] || x < left || x > right || y < top || y > bottom) continue;
                        const double s = ((x-a.u)*ev - (y-a.v)*eu) / det;
                        const double t = (du*(y-a.v) - dv*(x-a.u)) / det;
                        const double w = 1. - s - t;
                        if (std::min({w,s,t}) < -1.e-7) continue;
                        // Match lift(dense=True): compare consecutive hits. An
                        // incompatible pair disqualifies the address permanently.
                        const bool prior = std::isfinite(out[j].a[0]);
                        double sq = 0.;
                        for (int d = 0; d < 3; ++d) {
                            const double z = w*xyz[f[0]].a[d] + s*xyz[f[1]].a[d] + t*xyz[f[2]].a[d];
                            if (!std::isfinite(z)) return -6;
                            if (prior) {
                                const double delta = z - out[j].a[d];
                                sq += delta * delta;
                            }
                            out[j].a[d] = z;
                        }
                        if (sq > .01*.01) conflict[j] = 1;
                        normal[j] = triangle_normal(xyz[f[0]], xyz[f[1]], xyz[f[2]]);
                    }
                }
            }
        }
    }
    return 0;
} catch (...) {
    // Do not unwind through ctypes on allocation failure.
    return -7;
}
