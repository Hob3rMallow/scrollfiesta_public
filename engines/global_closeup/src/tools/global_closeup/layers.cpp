// Native layers for an already validated global atlas, including rotated
// triangles and stitches. Inputs are immutable NumPy buffers owned by the
// caller. Pixel support follows verify_stitch.hpp::raster_face. No healing.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include <immintrin.h>
#include <omp.h>

#define API extern "C" __declspec(dllexport)
namespace {
using Byte = uint8_t;
struct V {
    float p[3];
};
struct UV {
    double x, y;
};
struct Face {
    int v[3];
};
constexpr int side = 128, plane = side * side;
constexpr double eps = 1.e-7;
const UV *uv;
const Face *faces;
const V *positions, *normals;
const Byte *const *volume;
int nz, ny, nx, gy, gx, wide, high;
struct Column {
    std::vector<std::vector<int>> tiles;
};
std::vector<Column> columns;

inline const Byte *chunk(int z, int y, int x) { return volume[((z >> 7) * gy + (y >> 7)) * gx + (x >> 7)]; }
inline int local(int z, int y, int x) { return ((z & 127) * 128 + (y & 127)) * 128 + (x & 127); }
inline float vox(int z, int y, int x) { return float(chunk(z, y, x)[local(z, y, x)]); }
inline float lerp1(float a, float b, float f) {
    return _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(f), _mm_set_ss(b - a), _mm_set_ss(a)));
}
// vcr_render.c ref_trilinear, specialized for contiguous level-0 chunks.
// Preserve the exact order of the seven fused multiply-adds.
inline Byte sample(float z, float y, float x) {
    const int i = int(z), j = int(y), k = int(x);
    float x0, x1, x2, x3;
    if ((i & 127) != 127 && (j & 127) != 127 && (k & 127) != 127) {
        const auto *p = chunk(i, j, k) + local(i, j, k);
        x0 = lerp1(p[0], p[1], x - k);
        x1 = lerp1(p[128], p[129], x - k);
        x2 = lerp1(p[plane], p[plane + 1], x - k);
        x3 = lerp1(p[plane + 128], p[plane + 129], x - k);
    } else {
        x0 = lerp1(vox(i, j, k), vox(i, j, k + 1), x - k);
        x1 = lerp1(vox(i, j + 1, k), vox(i, j + 1, k + 1), x - k);
        x2 = lerp1(vox(i + 1, j, k), vox(i + 1, j, k + 1), x - k);
        x3 = lerp1(vox(i + 1, j + 1, k), vox(i + 1, j + 1, k + 1), x - k);
    }
    float val = lerp1(lerp1(x0, x1, y - j), lerp1(x2, x3, y - j), z - i);
    return Byte(std::clamp(val, 0.f, 255.f));
}

inline UV operator-(UV a, UV b) { return {a.x - b.x, a.y - b.y}; }
inline double det(UV a, UV b) { return a.x * b.y - a.y * b.x; }
struct Triangle {
    const Face &f;
    UV a, b, c;
    double area, x1, y1, x2, y2;
    Triangle(int id)
        : f(faces[id]), a(uv[f.v[0]]), b(uv[f.v[1]]), c(uv[f.v[2]]), area(det(b - a, c - a)),
          x1(std::min({a.x, b.x, c.x}) - eps), y1(std::min({a.y, b.y, c.y}) - eps),
          x2(std::max({a.x, b.x, c.x}) + eps), y2(std::max({a.y, b.y, c.y}) + eps) {}
    inline bool interpolate(double x, double y, V &p, V *d) const {
        UV q{x, y};
        if (det(b - a, q - a) < -eps || det(c - b, q - b) < -eps || det(a - c, q - c) < -eps)
            return false;
        float u = float(det(q - a, c - a) / area), v = float(det(b - a, q - a) / area), w = 1.f - u - v;
        int i = f.v[0], j = f.v[1], k = f.v[2];
        for (int t = 0; t < 3; t++) {
            p.p[t] = w * positions[i].p[t] + u * positions[j].p[t] + v * positions[k].p[t];
            if (d)
                d->p[t] = w * normals[i].p[t] + u * normals[j].p[t] + v * normals[k].p[t];
        }
        return true;
    }
};
inline bool emit(V p, V d, Byte *dst) {
    const float len = sqrtf(d.p[0] * d.p[0] + d.p[1] * d.p[1] + d.p[2] * d.p[2]);
    if (!(len > .2f && len < 1.001f))
        return false;
    int low[3], hi[3], dim[3] = {nz, ny, nx};
    for (int k = 0; k < 3; k++) {
        d.p[k] /= len;
        float r = 10.f * fabsf(d.p[k]);
        if (!(p.p[k] - r >= 0 && p.p[k] + r < dim[k] - 1))
            return false;
        low[k] = int(p.p[k] - r) >> 7;
        hi[k] = (int(p.p[k] + r) + 1) >> 7;
    }
    for (int i = low[0]; i <= hi[0]; i++)
        for (int j = low[1]; j <= hi[1]; j++)
            for (int k = low[2]; k <= hi[2]; k++)
                if (!volume[(i * gy + j) * gx + k])
                    return false;
    for (int t = 0; t < 21; t++) {
        float s = float(t - 10);
        dst[t * plane] = sample(p.p[0] + s * d.p[0], p.p[1] + s * d.p[1], p.p[2] + s * d.p[2]);
    }
    return true;
}
} // namespace
// Assign a triangle to each potentially occupied tile, once and in
// source order. Duplicate only the inclusive node edge of adjacent blocks.
API int index_atlas(int nv, int nf, const UV *tex, const Face *tri, const V *xyz, const V *nrm, int w, int h,
                    int z, int y, int x, const Byte *const *ct, int *height, int *used) {
    if (nv <= 0 || nf <= 0 || w <= 0 || h <= 0 || z <= 0 || y <= 0 || x <= 0)
        return -1;
    uv = tex;
    faces = tri;
    positions = xyz;
    normals = nrm;
    volume = ct;
    wide = w;
    high = h;
    nz = z;
    ny = y;
    nx = x;
    gy = (y + 127) >> 7;
    gx = (x + 127) >> 7;
    columns.clear();
    columns.resize((w + 127) / 128);
    for (int j = 0; j < nf; j++) {
        for (int k : faces[j].v)
            if (k < 0 || k >= nv)
                return -2;
        Triangle t(j);
        if (!(t.area > 1.e-8 && t.x1 >= -2 * eps && t.y1 >= -2 * eps && t.x2 <= w + 2 * eps &&
              t.y2 <= h + 2 * eps))
            return j + 1;
        int a = std::max(0, int(t.x1) / 128), b = std::min(int(columns.size()) - 1, int(t.x2) / 128);
        int r0 = std::max(0, int(t.y1) / 128), r1 = std::min((h - 1) / 128, int(t.y2) / 128);
        for (int c = a; c <= b; c++) {
            auto &v = columns[c].tiles;
            if (r1 >= int(v.size()))
                v.resize(r1 + 1);
            height[c] = std::max(height[c], std::min(h, int(t.y2) + 1));
            for (int r = r0; r <= r1; r++) {
                if (v[r].empty())
                    used[c]++;
                v[r].push_back(j);
            }
        }
    }
    return 0;
}
// Aligned, disjoint tile interiors. The very last column and row also
// produce the far node needed by the annotator TIFXYZ window.
API int render_block(int left, int w, int h, int threads, Byte *mask, float *nodes, Byte *out, int *counts) {
    if (left % 128 || w < 1 || h < 1 || left < 0 || left + w > wide || h > high || threads <= 0 ||
        threads > 64 || (left + w < wide && w % 128))
        return -1;
    int rows = (h + 127) / 128, cols = (w + 127) / 128, total = rows * cols, bad = 0;
    size_t stride = size_t(h + 1) * (w + 1);
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads) reduction(+ : bad)
    for (int tile = 0; tile < total; tile++) {
        int col = tile / rows, row = tile % rows;
        const auto &v = columns[(left >> 7) + col].tiles;
        if (row >= int(v.size()))
            continue;
        int x0 = left + col * 128, y0 = row * 128, x1 = std::min(x0 + 128, left + w),
            y1 = std::min(y0 + 128, h);
        Byte *ct = out + size_t(tile) * plane * 21;
        int n = 0;
        for (int id : v[row]) {
            Triangle t(id);
            int l = std::max(x0, int(std::ceil(t.x1 - .5))), r = std::min(x1 - 1, int(std::floor(t.x2 - .5)));
            int b = std::max(y0, int(std::ceil(t.y1 - .5))), e = std::min(y1 - 1, int(std::floor(t.y2 - .5)));
            for (int y = b; y <= e; y++)
                for (int x = l; x <= r; x++) {
                    auto &hit = mask[size_t(y) * w + x - left];
                    if (hit)
                        continue;
                    V p, d;
                    if (!t.interpolate(x + .5, y + .5, p, &d))
                        continue;
                    hit = 255;
                    n++;
                    if (!emit(p, d, ct + (y - y0) * 128 + (x - x0)))
                        bad++;
                }
            l = std::max(x0, int(std::ceil(t.x1)));
            r = std::min(x1 - (x1 != left + w), int(std::floor(t.x2)));
            b = std::max(y0, int(std::ceil(t.y1)));
            e = std::min(y1 - (y1 != h), int(std::floor(t.y2)));
            for (int y = b; y <= e; y++)
                for (int x = l; x <= r; x++) {
                    auto *node = nodes + size_t(y) * (w + 1) + x - left;
                    V p;
                    if (*node < 0 && t.interpolate(x, y, p, nullptr)) {
                        node[0] = p.p[2];
                        node[stride] = p.p[1];
                        node[2 * stride] = p.p[0];
                    }
                }
        }
        counts[tile] = n;
    }
    return bad;
}
