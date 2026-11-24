#include "si_data.h"

#include "../annotator/ann_io.h"

#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>

namespace si {

using ann::join_path;
using ann::read_file;

static bool is_abs(const std::string &p)
{
    return (p.size() > 1 && p[1] == ':') || (!p.empty() && (p[0] == '/' || p[0] == '\\'));
}

static std::string backslashes(std::string p)
{
    std::replace(p.begin(), p.end(), '/', '\\');
    return p;
}

std::string Dataset::abs(const std::string &p) const
{
    if (p.empty()) return p;
    return backslashes(is_abs(p) ? p : root + "\\" + p);
}

std::string find_repo_root(const std::string &from)
{
    std::string dir = backslashes(from);
    for (int i = 0; i < 12; i++) {
        size_t cut = dir.find_last_of('\\');
        if (cut == std::string::npos) return std::string();
        dir = dir.substr(0, cut);
        if (ann::file_exists(dir + "\\configs\\engines.json")) return dir;
    }
    return std::string();
}

std::vector<std::string> list_datasets(const std::string &root)
{
    std::vector<std::string> out;
    std::string dir = root + "\\configs\\inspector";
    for (const std::string &n : ann::list_dir(dir, "*.json")) out.push_back(dir + "\\" + n);
    return out;
}

bool Dataset::load(const std::string &p, std::string &err)
{
    std::string text;
    orch::Json j;
    path = p;
    if (!read_file(p, text)) { err = "cannot read " + p; return false; }
    if (const char *e = orch::json_parse(text, j)) { err = p + ": " + e; return false; }
    if (j.str("schema") != "spiral-inspector-dataset-v1") { err = p + ": not a spiral-inspector-dataset-v1"; return false; }
    root = find_repo_root(p);
    if (root.empty()) { err = "no repo root (configs/engines.json) above " + p; return false; }
    id = j.str("id");
    scroll = j.str("scroll");
    box = j.str("box");
    sheet = j.str("sheet");
    prefix = j.str("line_prefix");
    voxel_um = j.num("voxel_um", 0);
    const orch::Json *b = j.get("box_l0_zyx");
    if (!b || b->a.size() != 6) { err = p + ": no box_l0_zyx"; return false; }
    bz0 = (int)b->a[0].n; bz1 = (int)b->a[1].n; by0 = (int)b->a[2].n; by1 = (int)b->a[3].n; bx0 = (int)b->a[4].n; bx1 = (int)b->a[5].n;
    context = (int)j.num("context_vox", 128);
    raw_zarr = abs(j.str("raw_zarr"));
    axis_csv = abs(j.str("axis_csv"));
    cache = abs(j.str("cache_dir"));
    busted_log = abs(j.str("busted_log"));
    workspace = abs(j.str("workspace"));
    job_dir = abs(j.str("job_dir"));
    strip_ledger = abs(j.str("strip_ledger"));
    if (const orch::Json *m = j.get("mesh")) vmesh = abs(m->str("vmesh"));
    if (const orch::Json *l = j.get("layers")) {
        layers_zarr = abs(l->str("zarr"));
        layers_depth = (int)l->num("depth", 21);
        layers_centre = (int)l->num("centre", 10);
        if (const orch::Json *hw = l->get("sheet_hw"); hw && hw->a.size() == 2) { sheet_h = (long long)hw->a[0].n; sheet_w = (long long)hw->a[1].n; }
        if (const orch::Json *r = l->get("render")) render_rule = r->str("layers");
    }
    if (const orch::Json *pr = j.get("pred"))
        for (const orch::Json &e : pr->a) {
            PredSource s;
            s.name = e.str("name");
            s.label = e.str("label");
            s.cubes = abs(e.str("cubes"));
            s.bits = cache + "\\pred_" + s.name + ".bits";
            if (!s.name.empty()) preds.push_back(s);
        }
    if (const orch::Json *bl = j.get("blocks"))
        for (const orch::Json &e : bl->a) blocks.push_back({(int)e.num("k"), (long long)e.num("col0"), (long long)e.num("col1"), abs(e.str("ledger"))});
    if (const orch::Json *rg = j.get("regions"))
        for (const orch::Json &e : rg->a) regions.push_back({e.str("name"), e.str("dir")});
    if (const orch::Json *pa = j.get("closeup_patches"))
        for (const orch::Json &e : pa->a) {
            CloseupPatch c;
            c.id = e.str("id");
            c.line = e.str("line");
            if (const orch::Json *d = e.get("drop_pieces")) for (const orch::Json &x : d->a) c.drop_pieces.push_back((int)x.n);
            patches.push_back(c);
        }
    if (const orch::Json *m = j.get("model")) {
        model_label = m->str("label");
        model_ckpt = abs(m->str("checkpoint"));
        model_sha = m->str("sha256");
        if (const orch::Json *tm = m->get("turn_mask"); tm && tm->type == orch::Json::Object) {
            std::string e;
            has_turn = turn_params_from_json(*tm, turn, e);
            if (!has_turn) { err = p + ": " + e; return false; }
        }
    }
    if (bz1 <= bz0 || by1 <= by0 || bx1 <= bx0) { err = p + ": empty box"; return false; }
    return true;
}

/* ------------------------------------------------------------------------------------------------- axis */
bool Axis::load(const std::string &path, std::string &err)
{
    std::string text;
    z.clear(); y.clear(); x.clear();
    if (!read_file(path, text)) { err = "cannot read " + path; return false; }
    size_t at = 0;
    while (at < text.size()) {
        size_t nl = text.find('\n', at);
        if (nl == std::string::npos) nl = text.size();
        std::string line = text.substr(at, nl - at);
        at = nl + 1;
        double a = 0, b = 0, c = 0;
        if (line.empty() || line[0] == '#' || std::sscanf(line.c_str(), "%lf,%lf,%lf", &a, &b, &c) != 3) continue;
        z.push_back(a); y.push_back(b); x.push_back(c);
    }
    if (z.empty()) { err = path + ": no axis rows"; return false; }
    return true;
}

void Axis::at(double zz, double &yy, double &xx) const
{
    if (z.empty()) { yy = xx = 0; return; }
    if (zz <= z.front()) { yy = y.front(); xx = x.front(); return; }
    for (size_t i = 1; i < z.size(); i++)
        if (zz <= z[i]) {
            double t = z[i] > z[i - 1] ? (zz - z[i - 1]) / (z[i] - z[i - 1]) : 0.0;
            yy = y[i - 1] + t * (y[i] - y[i - 1]);
            xx = x[i - 1] + t * (x[i] - x[i - 1]);
            return;
        }
    yy = y.back(); xx = x.back();
}

/* ------------------------------------------------------------------------------------------------- raw zarr */
static bool read_at(const std::string &path, uint64_t off, void *dst, size_t n)
{
    HANDLE h = CreateFileW(ann::widen(path).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                           OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    LARGE_INTEGER li;
    li.QuadPart = (LONGLONG)off;
    DWORD got = 0;
    bool ok = SetFilePointerEx(h, li, nullptr, FILE_BEGIN) && ReadFile(h, dst, (DWORD)n, &got, nullptr) && got == n;
    CloseHandle(h);
    return ok;
}

static bool parse_zarray(const std::string &dir, orch::Json &za, std::string &err)
{
    std::string text;
    if (!read_file(dir + "\\.zarray", text)) { err = "no .zarray in " + dir; return false; }
    if (const char *e = orch::json_parse(text, za)) { err = dir + "\\.zarray: " + e; return false; }
    const orch::Json *c = za.get("compressor");
    if (za.str("dtype") != "|u1" || (c && c->type != orch::Json::Null)) { err = dir + ": not an uncompressed uint8 zarr"; return false; }
    return true;
}

bool RawZarr::open(const std::string &root, std::string &err)
{
    orch::Json za;
    std::string d = backslashes(root) + "\\0";
    if (!parse_zarray(d, za, err)) return false;
    const orch::Json *s = za.get("shape"), *c = za.get("chunks");
    if (!s || s->a.size() != 3 || !c || c->a.size() != 3) { err = d + ": not a 3-D array"; return false; }
    for (int i = 0; i < 3; i++) { shape[i] = (long long)s->a[i].n; chunk[i] = (long long)c->a[i].n; }
    std::string sep = za.str("dimension_separator", ".");
    sep_ = sep.empty() ? '.' : sep[0];
    dir_ = d;
    return true;
}

std::string RawZarr::chunk_path(long long cz, long long cy, long long cx) const
{
    if (sep_ == '/') return dir_ + "\\" + std::to_string(cz) + "\\" + std::to_string(cy) + "\\" + std::to_string(cx);
    return dir_ + "\\" + std::to_string(cz) + "." + std::to_string(cy) + "." + std::to_string(cx);
}

bool RawZarr::read_plane(long long z, long long y0, long long x0, int h, int w, uint8_t *dst, int threads) const
{
    std::memset(dst, 0, (size_t)h * (size_t)w);
    if (dir_.empty() || z < 0 || z >= shape[0] || h <= 0 || w <= 0) return false;
    const long long CZ = chunk[0], CY = chunk[1], CX = chunk[2];
    const long long cz = z / CZ, zz = z % CZ;
    const long long ya = std::max(0LL, y0), yb = std::min(shape[1], y0 + h), xa = std::max(0LL, x0), xb = std::min(shape[2], x0 + w);
    if (ya >= yb || xa >= xb) return true;
    std::vector<std::pair<long long, long long>> jobs;
    for (long long cy = ya / CY; cy <= (yb - 1) / CY; cy++)
        for (long long cx = xa / CX; cx <= (xb - 1) / CX; cx++) jobs.push_back({cy, cx});
    std::atomic<size_t> next{0};
    std::atomic<int> errors{0};
    auto work = [&]() {
        std::vector<uint8_t> buf((size_t)(CY * CX));
        for (;;) {
            size_t i = next++;
            if (i >= jobs.size()) return;
            const long long cy = jobs[i].first, cx = jobs[i].second;
            if (!read_at(chunk_path(cz, cy, cx), (uint64_t)(zz * CY * CX), buf.data(), buf.size())) continue;   /* missing = 0 */
            const long long r0 = std::max(ya, cy * CY), r1 = std::min(yb, (cy + 1) * CY);
            const long long c0 = std::max(xa, cx * CX), c1 = std::min(xb, (cx + 1) * CX);
            for (long long r = r0; r < r1; r++)
                std::memcpy(dst + (size_t)(r - y0) * (size_t)w + (size_t)(c0 - x0), &buf[(size_t)((r - cy * CY) * CX + (c0 - cx * CX))], (size_t)(c1 - c0));
        }
    };
    int nt = std::max(1, std::min(threads, (int)jobs.size()));
    std::vector<std::thread> th;
    for (int t = 1; t < nt; t++) th.emplace_back(work);
    work();
    for (auto &t : th) t.join();
    return errors == 0;
}

std::shared_ptr<std::vector<uint8_t>> RawZarr::get_chunk(long long cz, long long cy, long long cx)
{
    const long long key = (cz << 42) | (cy << 21) | cx;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = map_.find(key);
        if (it != map_.end()) { lru_.splice(lru_.begin(), lru_, it->second); return it->second->second; }
    }
    auto data = std::make_shared<std::vector<uint8_t>>((size_t)(chunk[0] * chunk[1] * chunk[2]), 0);
    read_at(chunk_path(cz, cy, cx), 0, data->data(), data->size());     /* missing = 0 */
    std::lock_guard<std::mutex> lk(mu_);
    auto it = map_.find(key);
    if (it != map_.end()) return it->second->second;
    lru_.push_front({key, data});
    map_[key] = lru_.begin();
    while (lru_.size() > 48) { map_.erase(lru_.back().first); lru_.pop_back(); }
    return data;
}

uint8_t RawZarr::voxel(long long z, long long y, long long x)
{
    if (dir_.empty() || z < 0 || y < 0 || x < 0 || z >= shape[0] || y >= shape[1] || x >= shape[2]) return 0;
    auto c = get_chunk(z / chunk[0], y / chunk[1], x / chunk[2]);
    return (*c)[(size_t)(((z % chunk[0]) * chunk[1] + (y % chunk[1])) * chunk[2] + (x % chunk[2]))];
}

float RawZarr::sample(double z, double y, double x)
{
    const double fz = std::floor(z), fy = std::floor(y), fx = std::floor(x);
    const double tz = z - fz, ty = y - fy, tx = x - fx;
    const long long iz = (long long)fz, iy = (long long)fy, ix = (long long)fx;
    double acc = 0;
    for (int dz = 0; dz < 2; dz++)
        for (int dy = 0; dy < 2; dy++)
            for (int dx = 0; dx < 2; dx++) {
                const double wgt = (dz ? tz : 1 - tz) * (dy ? ty : 1 - ty) * (dx ? tx : 1 - tx);
                if (wgt > 0) acc += wgt * voxel(iz + dz, iy + dy, ix + dx);
            }
    return (float)acc;
}

/* ------------------------------------------------------------------------------------------------- pred bits */
bool PredBits::open(const std::string &path, std::string &err)
{
    path_.clear();
    if (!read_at(path, 0, &hd, sizeof hd) || std::memcmp(hd.magic, SPIRAL_PRED_MAGIC, 8) != 0 || hd.h <= 0 || hd.w <= 0 ||
        hd.row_bytes != (uint32_t)((hd.w + 7) / 8)) {
        err = path + ": not a spiral cache prediction file";
        return false;
    }
    path_ = path;
    return true;
}

bool PredBits::read_plane(int z, uint8_t *dst) const
{
    if (path_.empty() || z < hd.z0 || z >= hd.z0 + hd.nz) return false;
    const size_t plane = (size_t)hd.h * hd.row_bytes;
    std::vector<uint8_t> bits(plane);
    if (!read_at(path_, sizeof(SpiralPredHeader) + (uint64_t)(z - hd.z0) * plane, bits.data(), plane)) return false;
    for (int y = 0; y < hd.h; y++) {
        const uint8_t *row = &bits[(size_t)y * hd.row_bytes];
        uint8_t *o = dst + (size_t)y * hd.w;
        for (int x = 0; x < hd.w; x++) o[x] = (uint8_t)((row[x >> 3] >> (x & 7)) & 1u);
    }
    return true;
}

/* ------------------------------------------------------------------------------------------------- mesh slices */
bool MeshSlice::read(const std::string &cache_dir, int zz, double axis_y, double axis_x, std::string &err)
{
    char name[32];
    std::snprintf(name, sizeof name, "\\mesh\\z%05d.seg", zz);
    std::string text;
    z = zz;
    segs.clear();
    length = reversed_length = 0;
    seam = false;
    plane_off = SPIRAL_PLANE_OFFSET;
    if (!read_file(cache_dir + name, text)) { err = "no mesh slice " + cache_dir + name; return false; }
    if (text.size() < sizeof(SpiralSegHeader)) { err = cache_dir + name + ": truncated"; return false; }
    SpiralSegHeader hd;
    std::memcpy(&hd, text.data(), sizeof hd);
    if (std::memcmp(hd.magic, SPIRAL_SEG_MAGIC, 4) != 0 || hd.z != zz || hd.rec_bytes != sizeof(SpiralSeg) ||
        (text.size() - sizeof hd) % sizeof(SpiralSeg) != 0) {
        err = cache_dir + name + ": not a spiral cache mesh slice";
        return false;
    }
    const size_t n = (text.size() - sizeof hd) / sizeof(SpiralSeg);
    const SpiralSeg *r = (const SpiralSeg *)(text.data() + sizeof hd);
    segs.reserve(n);
    int32_t chart = -1;
    for (size_t i = 0; i < n; i++) {
        if (r[i].flags & SPIRAL_SEG_CHART) { std::memcpy(&chart, &r[i].a[0], sizeof chart); continue; }
        Seg s;
        s.ay = r[i].a[0]; s.ax = r[i].a[1]; s.by = r[i].b[0]; s.bx = r[i].b[1];
        s.ua = r[i].uva[0]; s.va = r[i].uva[1]; s.ub = r[i].uvb[0]; s.vb = r[i].uvb[1];
        for (int k = 0; k < 3; k++) s.n[k] = r[i].n[k] / 127.0f;
        s.face = r[i].face;
        s.chart = chart;
        if (r[i].flags & SPIRAL_SEG_SEAM) { seam = true; plane_off = SPIRAL_SEAM_OFFSET; }
        s.normal_ok = (r[i].flags & SPIRAL_SEG_NORMAL_OK) ? 1 : 0;
        const double my = 0.5 * ((double)s.ay + s.by), mx = 0.5 * ((double)s.ax + s.bx);
        const double ty = axis_y - my, tx = axis_x - mx;
        const double len = std::hypot((double)s.by - s.ay, (double)s.bx - s.ax);
        s.reversed = (s.normal_ok && ty * ty + tx * tx > 64.0 && s.n[1] * ty + s.n[0] * tx < 0) ? 1 : 0;
        length += len;
        if (s.reversed) reversed_length += len;
        segs.push_back(s);
    }
    return true;
}

void MeshSlice::build_grid(int y0, int x0, int h, int w)
{
    gy0 = y0; gx0 = x0;
    gh = std::max(1, (int)std::ceil(h / cell));
    gw = std::max(1, (int)std::ceil(w / cell));
    start.assign((size_t)gh * gw + 1, 0);
    auto range = [&](const Seg &s, int &ra, int &rb, int &ca, int &cb) {
        ra = std::max(0, (int)std::floor((std::min(s.ay, s.by) - gy0) / cell));
        rb = std::min(gh - 1, (int)std::floor((std::max(s.ay, s.by) - gy0) / cell));
        ca = std::max(0, (int)std::floor((std::min(s.ax, s.bx) - gx0) / cell));
        cb = std::min(gw - 1, (int)std::floor((std::max(s.ax, s.bx) - gx0) / cell));
    };
    for (const Seg &s : segs) {
        int ra, rb, ca, cb;
        range(s, ra, rb, ca, cb);
        for (int r = ra; r <= rb; r++) for (int c = ca; c <= cb; c++) start[(size_t)r * gw + c + 1]++;
    }
    for (size_t i = 1; i < start.size(); i++) start[i] += start[i - 1];
    items.assign(start.back(), 0);
    std::vector<uint32_t> fill(start.begin(), start.end() - 1);
    for (size_t i = 0; i < segs.size(); i++) {
        int ra, rb, ca, cb;
        range(segs[i], ra, rb, ca, cb);
        for (int r = ra; r <= rb; r++) for (int c = ca; c <= cb; c++) items[fill[(size_t)r * gw + c]++] = (uint32_t)i;
    }
}

int MeshSlice::nearest(float y, float x, float r, float &t, float &d2) const
{
    int best = -1;
    d2 = r * r;
    if (start.empty()) return -1;
    const int ra = std::max(0, (int)std::floor((y - r - gy0) / cell)), rb = std::min(gh - 1, (int)std::floor((y + r - gy0) / cell));
    const int ca = std::max(0, (int)std::floor((x - r - gx0) / cell)), cb = std::min(gw - 1, (int)std::floor((x + r - gx0) / cell));
    for (int gr = ra; gr <= rb; gr++)
        for (int gc = ca; gc <= cb; gc++)
            for (uint32_t q = start[(size_t)gr * gw + gc]; q < start[(size_t)gr * gw + gc + 1]; q++) {
                const Seg &s = segs[items[q]];
                const float dy = s.by - s.ay, dx = s.bx - s.ax, l2 = dy * dy + dx * dx;
                float u = l2 > 0 ? ((y - s.ay) * dy + (x - s.ax) * dx) / l2 : 0.0f;
                u = std::min(1.0f, std::max(0.0f, u));
                const float py = s.ay + u * dy - y, px = s.ax + u * dx - x, e = py * py + px * px;
                if (e < d2) { d2 = e; best = (int)items[q]; t = u; }
            }
    return best;
}

/* ------------------------------------------------------------------------------------------------- layers zarr */
bool LayersZarr::open(const std::string &dir, std::string &err)
{
    orch::Json za;
    std::string d = backslashes(dir);
    if (!parse_zarray(d, za, err)) return false;
    const orch::Json *s = za.get("shape"), *c = za.get("chunks");
    if (!s || s->a.size() != 3 || !c || c->a.size() != 3 || za.str("dimension_separator", ".") != "." || c->a[0].n != s->a[0].n) {
        err = d + ": not a [depth, rows, cols] layer volume";
        return false;
    }
    D = (long long)s->a[0].n; H = (long long)s->a[1].n; W = (long long)s->a[2].n;
    CH = (long long)c->a[1].n; CW = (long long)c->a[2].n;
    dir_ = d;
    return true;
}

std::string LayersZarr::chunk_name(long long cy, long long cx) const
{
    return "0." + std::to_string(cy) + "." + std::to_string(cx);
}

std::shared_ptr<std::vector<uint8_t>> LayersZarr::get_chunk(long long cy, long long cx)
{
    const long long key = (cy << 32) | cx;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = map_.find(key);
        if (it != map_.end()) { lru_.splice(lru_.begin(), lru_, it->second); return it->second->second; }
    }
    auto data = std::make_shared<std::vector<uint8_t>>((size_t)(D * CH * CW), 0);
    read_at(dir_ + "\\" + chunk_name(cy, cx), 0, data->data(), data->size());    /* a missing chunk = 0 (no render) */
    std::lock_guard<std::mutex> lk(mu_);
    auto it = map_.find(key);
    if (it != map_.end()) return it->second->second;
    lru_.push_front({key, data});
    map_[key] = lru_.begin();
    while (lru_.size() > 512) { map_.erase(lru_.back().first); lru_.pop_back(); }    /* 176 MB of [21, 128, 128] chunks */
    return data;
}

void LayersZarr::prefetch(const std::vector<std::pair<long long, long long>> &keys, int threads)
{
    std::vector<std::pair<long long, long long>> todo;
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto &k : keys)
            if (k.first >= 0 && k.second >= 0 && map_.find((k.first << 32) | k.second) == map_.end()) todo.push_back(k);
    }
    if (todo.empty()) return;
    std::atomic<size_t> next{0};
    auto work = [&]() {
        for (size_t i; (i = next++) < todo.size();) get_chunk(todo[i].first, todo[i].second);
    };
    const int nt = std::max(1, std::min(threads, (int)todo.size()));
    std::vector<std::thread> th;
    for (int t = 1; t < nt; t++) th.emplace_back(work);
    work();
    for (auto &t : th) t.join();
}

bool LayersZarr::read_block(long long r0, long long c0, int h, int w, uint8_t *dst)
{
    std::memset(dst, 0, (size_t)D * h * w);
    if (dir_.empty()) return false;
    const long long ra = std::max(0LL, r0), rb = std::min(H, r0 + h), ca = std::max(0LL, c0), cb = std::min(W, c0 + w);
    for (long long cy = ra / CH; ra < rb && cy <= (rb - 1) / CH; cy++)
        for (long long cx = ca / CW; ca < cb && cx <= (cb - 1) / CW; cx++) {
            auto ch = get_chunk(cy, cx);
            const long long y0 = std::max(ra, cy * CH), y1 = std::min(rb, (cy + 1) * CH);
            const long long x0 = std::max(ca, cx * CW), x1 = std::min(cb, (cx + 1) * CW);
            for (long long k = 0; k < D; k++)
                for (long long y = y0; y < y1; y++)
                    std::memcpy(dst + ((size_t)k * h + (size_t)(y - r0)) * w + (size_t)(x0 - c0),
                                &(*ch)[(size_t)((k * CH + (y - cy * CH)) * CW + (x0 - cx * CW))], (size_t)(x1 - x0));
        }
    return true;
}

/* ------------------------------------------------------------------------------------------------- sheet map */
bool SheetMap::load(const Dataset &ds, std::string &err)
{
    std::lock_guard<std::mutex> lk(mu_);
    frags_.clear();
    strip_.clear();
    blocks_ = ds.blocks;
    patches_ = ds.patches;
    root_ = ds.root;
    int read = 0;
    for (const RegionRef &r : ds.regions) {
        std::string text;
        orch::Json j;
        if (!read_file(ds.workspace + "\\" + backslashes(r.dir) + "\\region.json", text) || orch::json_parse(text, j)) continue;
        read++;
        if (const orch::Json *fr = j.get("fragments"))
            for (const orch::Json &f : fr->a) {
                const orch::Json *s = f.get("source"), *c = f.get("crop"), *p = f.get("page");
                if (!s || s->a.size() != 4 || !c || c->a.size() < 2) continue;
                Frag g;
                g.line = r.name;
                g.piece = (int)f.num("piece", -1);
                g.sx0 = (long long)s->a[0].n; g.sy0 = (long long)s->a[1].n; g.sx1 = (long long)s->a[2].n; g.sy1 = (long long)s->a[3].n;
                g.cx0 = (long long)c->a[0].n; g.cy0 = (long long)c->a[1].n;
                g.px0 = p && p->a.size() >= 2 ? (long long)p->a[0].n : 0;
                g.py0 = p && p->a.size() >= 2 ? (long long)p->a[1].n : 0;
                g.closeup = f.str("closeup");
                frags_.push_back(g);
            }
    }
    std::string text;
    orch::Json sl;
    if (!ds.strip_ledger.empty() && read_file(ds.strip_ledger, text) && !orch::json_parse(text, sl))
        if (const orch::Json *pl = sl.get("piece_list"))
            for (size_t i = 0; i < pl->a.size(); i++) {
                const orch::Json &q = pl->a[i];
                if (q.a.size() < 4) continue;
                strip_.push_back({(long long)q.a[0].n, (long long)q.a[1].n, (long long)q.a[2].n, (long long)q.a[3].n, (int)i,
                                  q.a.size() >= 7 ? (int)q.a[6].n : 0});
            }
    std::sort(strip_.begin(), strip_.end(), [](const StripPiece &a, const StripPiece &b) { return a.x0 < b.x0; });
    if (!read) { err = "no annotator line of the sheet could be read"; return false; }
    return true;
}

SheetWhere SheetMap::where(long long row, long long col)
{
    SheetWhere w;
    std::lock_guard<std::mutex> lk(mu_);
    for (const Block &b : blocks_) {
        if (col < b.col0 || col >= b.col1) continue;
        w.block = b.k;
        w.block_col0 = b.col0;
        auto it = ledgers_.find(b.k);
        if (it == ledgers_.end()) {                       /* a block's ledger, once (~100 KB) */
            std::vector<LedgerPiece> ps;
            std::string text;
            orch::Json j;
            if (read_file(b.ledger, text) && !orch::json_parse(text, j))
                if (const orch::Json *pl = j.get("pieces"))
                    for (const orch::Json &q : pl->a)
                        if (q.a.size() >= 7)
                            ps.push_back({(long long)q.a[0].n, (long long)q.a[1].n, (long long)q.a[2].n, (long long)q.a[3].n,
                                          (long long)q.a[4].n, (long long)q.a[5].n, (int)q.a[6].n});
            it = ledgers_.emplace(b.k, std::move(ps)).first;
        }
        const long long cc = col - b.col0;
        for (size_t i = 0; i < it->second.size(); i++) {
            const LedgerPiece &q = it->second[i];
            if (cc >= q.c0 && cc < q.c1 && row >= q.r0 && row < q.r1) {
                w.ledger_piece = (int)i;
                w.piece_c0 = q.c0 + b.col0; w.piece_c1 = q.c1 + b.col0; w.piece_r0 = q.r0; w.piece_r1 = q.r1;
                w.px_team = q.team; w.px_mirror = q.mirror; w.reflected = q.reflected;
                break;
            }
        }
        break;
    }
    auto sp = std::upper_bound(strip_.begin(), strip_.end(), col, [](long long c, const StripPiece &p) { return c < p.x0; });
    if (sp != strip_.begin()) {
        --sp;
        if (col < sp->x1) { w.piece = sp->id; w.piece_tray = sp->tray; w.piece_x0 = sp->x0; w.piece_x1 = sp->x1; }
    }
    for (const Frag &f : frags_)
        if (f.closeup.empty() && col >= f.sx0 && col < f.sx1 && row >= f.sy0 && row < f.sy1) {
            w.line = f.line;
            if (f.piece >= 0) w.piece = f.piece;
            w.crop_x = col - f.sx0 + f.cx0; w.crop_y = row - f.sy0 + f.cy0;
            w.page_x = col - f.sx0 + f.px0; w.page_y = row - f.sy0 + f.py0;
            break;
        }
    if (w.line.empty() && w.piece >= 0)
        for (const CloseupPatch &c : patches_)
            if (std::find(c.drop_pieces.begin(), c.drop_pieces.end(), w.piece) != c.drop_pieces.end()) { w.closeup = c.id; w.line = c.line; break; }
    return w;
}

/* ------------------------------------------------------------------------------------------------- selftest */
int data_selftest(const std::string &scratch)
{
    int fails = 0;
    auto fail = [&](const char *what) { std::fprintf(stderr, "  si_data: FAIL %s\n", what); fails++; };
    ann::make_dirs(scratch);
    /* a slice file: a chart marker then two segments, one facing the axis, one away */
    {
        std::string dir = scratch + "\\cache", mdir = dir + "\\mesh";
        ann::make_dirs(mdir);
        std::string data;
        SpiralSegHeader hd;
        std::memcpy(hd.magic, SPIRAL_SEG_MAGIC, 4);
        hd.z = 42; hd.rec_bytes = sizeof(SpiralSeg); hd.reserved = 0;
        data.append((const char *)&hd, sizeof hd);
        SpiralSeg m{}, a{}, b{};
        int32_t chart = 77;
        std::memcpy(&m.a[0], &chart, 4);
        m.flags = SPIRAL_SEG_CHART;
        a.a[0] = 100; a.a[1] = 50; a.b[0] = 101; a.b[1] = 50; a.uva[0] = 10; a.uva[1] = 42; a.uvb[0] = 11; a.uvb[1] = 42;
        a.n[0] = 127; a.flags = SPIRAL_SEG_NORMAL_OK; a.face = 5;    /* x+ : towards an axis at x = 100 */
        b = a;
        b.n[0] = -127; b.face = 6;                                   /* x- : away from it */
        data.append((const char *)&m, sizeof m).append((const char *)&a, sizeof a).append((const char *)&b, sizeof b);
        ann::write_atomic(mdir + "\\z00042.seg", data);
        MeshSlice ms;
        std::string err;
        if (!ms.read(dir, 42, 100.5, 100.0, err) || ms.segs.size() != 2) fail("mesh slice read");
        else {
            if (ms.segs[0].chart != 77 || ms.segs[0].face != 5 || ms.segs[0].reversed || !ms.segs[1].reversed) fail("mesh slice charts / reversed");
            ms.build_grid(0, 0, 256, 256);
            float t = 0, d2 = 0;
            int i = ms.nearest(100.25f, 50.4f, 3.0f, t, d2);
            if (i < 0 || std::fabs(t - 0.25f) > 1e-4f || std::fabs(d2 - 0.16f) > 1e-4f) fail("nearest segment");
            if (ms.nearest(140.0f, 50.0f, 3.0f, t, d2) != -1) fail("nothing near");
        }
    }
    /* the axis table */
    {
        Axis ax;
        std::string err;
        ann::write_atomic(scratch + "\\axis.csv", "# x\nZ_l0,y_l0,x_l0\n100,10,20\n200,30,60\n");
        double y = 0, x = 0;
        if (!ax.load(scratch + "\\axis.csv", err)) fail("axis load");
        ax.at(150, y, x);
        if (std::fabs(y - 20) > 1e-9 || std::fabs(x - 40) > 1e-9) fail("axis interpolation");
    }
    /* a layer zarr of 3 layers, 300 x 400, chunks 3 x 128 x 128: a block across four chunks */
    {
        std::string z = scratch + "\\layers.zarr\\0";
        ann::make_dirs(z);
        ann::write_atomic(z + "\\.zarray", "{\"zarr_format\": 2, \"shape\": [3, 300, 400], \"chunks\": [3, 128, 128], \"dtype\": \"|u1\", "
                                           "\"compressor\": null, \"fill_value\": 0, \"order\": \"C\", \"filters\": null, \"dimension_separator\": \".\"}");
        for (int cy = 0; cy < 3; cy++)
            for (int cx = 0; cx < 4; cx++) {
                std::string c((size_t)3 * 128 * 128, '\0');
                for (int k = 0; k < 3; k++) for (int y = 0; y < 128; y++) for (int x = 0; x < 128; x++)
                    c[((size_t)k * 128 + y) * 128 + x] = (char)((k * 50 + (cy * 128 + y) + 3 * (cx * 128 + x)) & 0xFF);
                if (cy == 2 && cx == 3) continue;                    /* a missing chunk reads as 0 */
                ann::write_atomic(z + "\\0." + std::to_string(cy) + "." + std::to_string(cx), c);
            }
        LayersZarr lz;
        std::string err;
        if (!lz.open(z, err) || lz.D != 3 || lz.H != 300 || lz.W != 400) fail("layer zarr open");
        else {
            std::vector<uint8_t> blk((size_t)3 * 40 * 50);
            lz.read_block(110, 120, 40, 50, blk.data());
            int bad = 0;
            for (int k = 0; k < 3; k++) for (int y = 0; y < 40; y++) for (int x = 0; x < 50; x++) {
                int want = (k * 50 + (110 + y) + 3 * (120 + x)) & 0xFF;
                if (blk[((size_t)k * 40 + y) * 50 + x] != want) bad++;
            }
            lz.read_block(280, 390, 40, 50, blk.data());
            for (int k = 0; k < 3; k++) for (int y = 0; y < 40; y++) for (int x = 0; x < 50; x++) {
                int r = 280 + y, c = 390 + x;
                int want = (r >= 300 || c >= 400 || (r >= 256 && c >= 384)) ? 0 : ((k * 50 + r + 3 * c) & 0xFF);
                if (blk[((size_t)k * 40 + y) * 50 + x] != want) bad++;
            }
            if (bad) fail("layer zarr blocks across chunks, missing chunks and the edge");
        }
    }
    /* a raw zarr of 256^3 in 128^3 chunks ("/" separator): planes and trilinear samples */
    {
        std::string root = scratch + "\\raw.zarr", z0 = root + "\\0";
        ann::make_dirs(z0);
        ann::write_atomic(z0 + "\\.zarray", "{\"zarr_format\": 2, \"shape\": [256, 256, 256], \"chunks\": [128, 128, 128], \"dtype\": \"|u1\", "
                                            "\"compressor\": null, \"fill_value\": 0, \"order\": \"C\", \"filters\": null, \"dimension_separator\": \"/\"}");
        for (int cz = 0; cz < 2; cz++) for (int cy = 0; cy < 2; cy++) for (int cx = 0; cx < 2; cx++) {
            if (cz == 1 && cy == 1 && cx == 1) continue;
            std::string c((size_t)128 * 128 * 128, '\0');
            for (int zz = 0; zz < 128; zz++) for (int y = 0; y < 128; y++) for (int x = 0; x < 128; x++)
                c[((size_t)zz * 128 + y) * 128 + x] = (char)(((cz * 128 + zz) + 2 * (cy * 128 + y) + (cx * 128 + x)) & 0x7F);
            std::string d = z0 + "\\" + std::to_string(cz) + "\\" + std::to_string(cy);
            ann::make_dirs(d);
            ann::write_atomic(d + "\\" + std::to_string(cx), c);
        }
        RawZarr rz;
        std::string err;
        if (!rz.open(root, err)) fail("raw zarr open");
        else {
            std::vector<uint8_t> pl((size_t)100 * 120);
            rz.read_plane(130, 100, 90, 100, 120, pl.data(), 4);
            int bad = 0;
            for (int y = 0; y < 100; y++) for (int x = 0; x < 120; x++) {
                int Y = 100 + y, X = 90 + x;
                int want = (Y >= 128 && X >= 128) ? 0 : ((130 + 2 * Y + X) & 0x7F);
                if (pl[(size_t)y * 120 + x] != want) bad++;
            }
            if (bad) fail("raw plane across chunks (a missing chunk = 0)");
            float s = rz.sample(10.5, 20.25, 30.0);                    /* linear in each axis away from the 0x7F wrap */
            if (std::fabs(s - (10.5f + 2 * 20.25f + 30.0f)) > 1e-3f) fail("trilinear sample");
        }
    }
    std::fprintf(stderr, "  si_data selftest: %s\n", fails ? "FAIL" : "ok");
    return fails;
}

}  // namespace si
