#include "ann_view.h"
#include "ann_contrast.h"

#include "ann_platform.h"
#include "../orchestrator/orch_json.h"
#include "../common/zarr_shard.h"

#include <algorithm>
#include <cmath>
#include <climits>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <new>
#include <thread>
#include <unordered_map>
#include <vector>

namespace ann {

/* ---- windowed packs (2026-10-21, lines as windows) ----------------------------------------------------------- */

/* chunk files read at once when a view needs chunks it does not hold: the HDD array is seek-bound on 344 KB files and
 * serves more of them at a deeper queue (measured 2026-10-21: see changelog "lines as windows") */
static const int WINDOW_READ_THREADS = 16;

static bool layer_metadata(const std::string &dir, int depth, int &h, int &w, int &ch, int &cw,
                           int &shard_rows, int &shard_cols, std::string &err)
{
    std::string text;
    orch::Json za;
    shard_rows = shard_cols = 0;
    if (read_file(join_path(dir, ".zarray"), text)) {
        if (!orch::json_parse(text, za)) {
            const orch::Json *shape = za.get("shape"), *chunks = za.get("chunks");
            auto dims = [](const orch::Json *v) {
                if (!v || v->a.size() != 3) return false;
                for (const auto &n : v->a)
                    if (!std::isfinite(n.n) || n.n < 1 || n.n > INT_MAX || n.n != std::floor(n.n)) return false;
                return true;
            };
            if (dims(shape) && dims(chunks) && za.str("dtype") == "|u1" &&
                (!za.get("compressor") || za.get("compressor")->type == orch::Json::Null) &&
                za.str("dimension_separator", ".") == "." && shape->a[0].n == depth && chunks->a[0].n == depth) {
                h = (int)shape->a[1].n; w = (int)shape->a[2].n;
                ch = (int)chunks->a[1].n; cw = (int)chunks->a[2].n;
                return true;
            }
        }
    } else {
        ZarrShardArray array;
        const int rc = ZarrShard_array_load(dir.c_str(), &array);
        if (!rc && depth > 0 && array.depth == (size_t)depth && array.height <= INT_MAX &&
            array.width <= INT_MAX && array.tile <= INT_MAX) {
            h = (int)array.height; w = (int)array.width;
            ch = cw = (int)array.tile;
            shard_rows = (int)array.rows; shard_cols = (int)array.cols;
            return true;
        }
    }
    err = dir + ": not a supported uncompressed uint8 [" + std::to_string(depth) + ", rows, cols] layer volume";
    return false;
}

/* 0: bytes, 1: absent/fill, -1: unreadable. Read one inner chunk, never the
 * whole shard; its bounded index is validated before any payload is used. */
static int layer_chunk(const std::string &dir, int cy, int cx, int shard_rows, int shard_cols,
                       uint8_t *out, size_t bytes, std::string &path)
{
    if (!shard_rows) {
        path = join_path(dir, "0." + std::to_string(cy) + "." + std::to_string(cx));
        return read_exact(path, out, bytes);
    }
    path = join_path(dir, "c/0/" + std::to_string(cy / shard_rows) + "/" + std::to_string(cx / shard_cols));
    ZarrShard shard;
    const int opened = ZarrShard_open(&shard, path.c_str(), bytes, (size_t)shard_rows * shard_cols);
    const size_t index = (size_t)(cy % shard_rows) * shard_cols + cx % shard_cols;
    const int rc = opened < 0 ? -1 : !opened || !shard.lengths[index] ? 1 : ZarrShard_read(&shard, index, out);
    ZarrShard_close(&shard);
    return rc;
}

struct WindowStore {
    /* a fragment: crop rect, source rect, and its turn (ann_turn.h, 2026-10-24: the crop is the source block turned;
     * for rot 90 / 270 its rows are the block's columns) */
    struct Frag {
        int c0, r0, c1, r1, u0, v0, u1, v1;
        FragTurn t;
        int sh() const { return v1 - v0; }
        int sw() const { return u1 - u0; }
        void to_source(int x, int y, int &u, int &v) const       /* crop pixel -> sheet pixel */
        {
            turn_pixel_to_source(t, x - c0, y - r0, sh(), sw(), u, v);
            u += u0; v += v0;
        }
    };
    std::string dir;                                   /* the sheet volume's array folder ('0') */
    int depth = 0, H = 0, W = 0, CH = 0, CW = 0;
    int shard_rows = 0, shard_cols = 0;
    size_t chunk_bytes = 0;
    bool overlap = false;                              /* two fragments' crops overlap: a later one is written over */
    std::vector<Frag> frags;                           /* in order: a later fragment over an earlier one */
    std::vector<long long> keys;                       /* every chunk the fragments touch, (cy << 32) | cx, ascending */
    std::unordered_map<long long, size_t> slot;
    std::vector<std::unique_ptr<uint8_t[]>> data;      /* per chunk once read: depth * CH * CW bytes */
    std::unique_ptr<std::atomic<int>[]> state;         /* per chunk: 0 unread, 1 read, 2 no file (all 0), 3 unreadable */
    std::mutex locks[1024];
    std::mutex fail_mu;
    std::string fail;                                  /* the last unreadable chunk file */

    static long long key(int cy, int cx) { return ((long long)cy << 32) | (unsigned)cx; }
    static bool settled(int st) { return st == 1 || st == 2; }
    void load(size_t i)
    {
        if (settled(state[i].load(std::memory_order_acquire))) return;
        std::lock_guard<std::mutex> g(locks[i % 1024]);
        if (settled(state[i].load(std::memory_order_relaxed))) return;
        const long long k = keys[i];
        std::string path = dir;
        std::unique_ptr<uint8_t[]> buf(new (std::nothrow) uint8_t[chunk_bytes]);   /* no throw inside the parallel reads */
        const int rc = buf ? layer_chunk(dir, (int)(k >> 32), (int)(k & 0xFFFFFFFF), shard_rows, shard_cols,
                                         buf.get(), chunk_bytes, path) : -1;
        if (rc == 0) data[i] = std::move(buf);
        if (rc < 0) {
            std::lock_guard<std::mutex> f(fail_mu);
            fail = buf ? path : path + " (out of memory)";
        }
        state[i].store(rc == 0 ? 1 : rc == 1 ? 2 : 3, std::memory_order_release);   /* 3: tried again by the next read */
    }
    /* every chunk in `need` read, WINDOW_READ_THREADS files at once; false: one is unreadable (`fail`) */
    bool ensure(std::vector<size_t> &need)
    {
        std::sort(need.begin(), need.end());
        need.erase(std::unique(need.begin(), need.end()), need.end());
        std::vector<size_t> todo;
        for (size_t i : need)
            if (!settled(state[i].load(std::memory_order_acquire))) todo.push_back(i);
        const int n = (int)todo.size();
        if (n == 1) load(todo[0]);
        else if (n > 1) {
#pragma omp parallel for num_threads(WINDOW_READ_THREADS) schedule(dynamic, 1)
            for (int t = 0; t < n; t++) load(todo[(size_t)t]);
        }
        for (size_t i : todo)
            if (state[i].load(std::memory_order_acquire) == 3) return false;
        return true;
    }
    const uint8_t *present(int cy, int cx) const       /* a read chunk's bytes; nullptr: no such file (all 0) */
    {
        auto it = slot.find(key(cy, cx));
        if (it == slot.end() || state[it->second].load(std::memory_order_acquire) != 1) return nullptr;
        return data[it->second].get();
    }
    /* fragment f's crop rows [a, b) x columns [ca, cb) on the volume: source rows [v0, v1) x columns [u0, u1), clipped;
     * false if empty (through the turn: a crop rect maps to a source rect, the bounds of its corner pixels) */
    bool source_rect(const Frag &f, int a, int b, int ca, int cb, int &v0, int &v1, int &u0, int &u1) const
    {
        if (a >= b || ca >= cb) return false;
        if (f.t.identity()) {
            v0 = std::max(0, a - f.r0 + f.v0);
            v1 = std::min(H, b - f.r0 + f.v0);
            u0 = std::max(0, ca - f.c0 + f.u0);
            u1 = std::min(W, cb - f.c0 + f.u0);
        } else {
            turn_rect_to_source(f.t, f.c0, f.r0, f.u0, f.v0, f.sh(), f.sw(), ca, a, cb, b, u0, v0, u1, v1);
            u0 = std::max(0, u0); v0 = std::max(0, v0);
            u1 = std::min(W, u1); v1 = std::min(H, v1);
        }
        return v0 < v1 && u0 < u1;
    }
    /* the chunks under crop rows [y0, y1) x columns [x0, x1) */
    void chunks_of_rect(int y0, int y1, int x0, int x1, std::vector<size_t> &out) const
    {
        for (const Frag &f : frags) {
            int v0 = 0, v1 = 0, u0 = 0, u1 = 0;
            const int a = std::max(y0, f.r0), b = std::min(y1, f.r1);
            if (!source_rect(f, a, b, std::max(x0, f.c0), std::min(x1, f.c1), v0, v1, u0, u1)) continue;
            for (int cy = v0 / CH; cy <= (v1 - 1) / CH; cy++)
                for (int cx = u0 / CW; cx <= (u1 - 1) / CW; cx++) {
                    auto it = slot.find(key(cy, cx));
                    if (it != slot.end()) out.push_back(it->second);
                }
        }
    }
    bool rows(int plane, int row0, int nrows, int w, uint8_t *dst) { return rect(plane, row0, nrows, 0, w, dst); }
    /* crop rows [row0, row0 + nrows) x columns [x0, x1) of the plane: nrows * (x1 - x0) bytes (2026-11-05: a line's box
     * reads only the chunks under the box) */
    bool rect(int plane, int row0, int nrows, int x0, int x1, uint8_t *dst)
    {
        const int ow = x1 - x0;
        std::vector<size_t> need;
        chunks_of_rect(row0, row0 + nrows, x0, x1, need);
        if (!ensure(need)) return false;
        std::memset(dst, 0, (size_t)nrows * ow);
        const size_t poff = (size_t)plane * CH * CW;
        for (const Frag &f : frags) {
            const int a = std::max(row0, f.r0), b = std::min(row0 + nrows, f.r1);
            const int ca = std::max(x0, f.c0), cb = std::min(x1, f.c1);
            if (a >= b || ca >= cb) continue;
            if (overlap)                               /* over an earlier fragment: this one's pixels, 0 where it has none */
                for (int y = a; y < b; y++) std::memset(dst + (size_t)(y - row0) * ow + (ca - x0), 0, (size_t)(cb - ca));
            int v0 = 0, v1 = 0, u0 = 0, u1 = 0;
            if (!source_rect(f, a, b, ca, cb, v0, v1, u0, u1)) continue;
            for (int cy = v0 / CH; cy <= (v1 - 1) / CH; cy++)
                for (int cx = u0 / CW; cx <= (u1 - 1) / CW; cx++) {
                    const uint8_t *c = present(cy, cx);
                    if (!c) continue;
                    const int va = std::max(v0, cy * CH), vb = std::min(v1, cy * CH + CH);
                    const int ua = std::max(u0, cx * CW), ub = std::min(u1, cx * CW + CW);
                    if (f.t.identity()) {
                        for (int v = va; v < vb; v++)
                            std::memcpy(dst + (size_t)(v - f.v0 + f.r0 - row0) * ow + (size_t)(ua - f.u0 + f.c0 - x0),
                                        c + poff + (size_t)(v - cy * CH) * CW + (size_t)(ua - cx * CW), (size_t)(ub - ua));
                    } else {                           /* turned: each source pixel of the chunk's part lands on its crop pixel */
                        const int sh = f.sh(), sw = f.sw();
                        for (int v = va; v < vb; v++) {
                            const uint8_t *src = c + poff + (size_t)(v - cy * CH) * CW + (size_t)(ua - cx * CW);
                            for (int u = ua; u < ub; u++) {
                                int x = 0, y = 0;
                                turn_pixel_to_crop(f.t, u - f.u0, v - f.v0, sh, sw, x, y);
                                x += f.c0; y += f.r0;
                                if (y < a || y >= b || x < ca || x >= cb) continue;   /* the crop and the rect clip it */
                                dst[(size_t)(y - row0) * ow + (size_t)(x - x0)] = src[u - ua];
                            }
                        }
                    }
                }
        }
        return true;
    }
    bool column(const int *xs, const int *ys, int n, uint8_t *out)
    {
        std::vector<const Frag *> hit((size_t)n, nullptr);
        std::vector<size_t> need;
        for (int i = 0; i < n; i++) {
            for (const Frag &f : frags)                /* the last fragment holding the pixel, as the build writes it */
                if (xs[i] >= f.c0 && xs[i] < f.c1 && ys[i] >= f.r0 && ys[i] < f.r1) hit[(size_t)i] = &f;
            const Frag *f = hit[(size_t)i];
            if (!f) continue;
            int u = 0, v = 0;
            f->to_source(xs[i], ys[i], u, v);
            if (u < 0 || v < 0 || u >= W || v >= H) { hit[(size_t)i] = nullptr; continue; }
            auto it = slot.find(key(v / CH, u / CW));
            if (it != slot.end()) need.push_back(it->second);
        }
        if (!ensure(need)) return false;
        std::memset(out, 0, (size_t)depth * n);
        const size_t plane = (size_t)CH * CW;
        for (int i = 0; i < n; i++) {
            const Frag *f = hit[(size_t)i];
            if (!f) continue;
            int u = 0, v = 0;
            f->to_source(xs[i], ys[i], u, v);
            const uint8_t *c = present(v / CH, u / CW);
            if (!c) continue;
            const size_t off = (size_t)(v % CH) * CW + (size_t)(u % CW);
            for (int l = 0; l < depth; l++) out[(size_t)l * n + i] = c[(size_t)l * plane + off];
        }
        return true;
    }
};

Stack::~Stack() { close(); }

void Stack::close()
{
    npy_.close();
    if (win_ && win_.use_count() == 1) {               /* the last holder: GBs freed off the caller's (UI) thread */
        try {
            std::thread([s = std::move(win_)]() mutable { s.reset(); }).detach();
        } catch (...) {
        }
    }
    win_.reset();
}

std::string Stack::error() const
{
    if (!win_) return std::string();
    std::lock_guard<std::mutex> g(win_->fail_mu);
    return win_->fail.empty() ? std::string() : "unreadable chunk file " + win_->fail;
}

bool Stack::open_pack(const std::string &region_dir, const std::string &root, int d, int hh, int ww, std::string &err)
{
    close();
    std::string text;
    orch::Json r;
    if (read_file(join_path(region_dir, "region.json"), text) && !orch::json_parse(text, r) && r.str("stack") == "window")
        return open_window(text, root, d, hh, ww, err);
    return open(join_path(region_dir, "stack.npy"), d, hh, ww, err);
}

bool Stack::open_window(const std::string &region_json, const std::string &root, int d, int hh, int ww, std::string &err)
{
    orch::Json r;
    if (orch::json_parse(region_json, r)) { err = "region.json is not JSON"; return false; }
    std::string z = r.str("zarr"), text;
    if (z.empty()) { err = "the windowed pack names no layer zarr"; return false; }
#ifdef _WIN32
    std::replace(z.begin(), z.end(), '/', '\\');
    if (!(z.size() > 1 && z[1] == ':')) z = join_path(root, z);
#else
    z = local_path(z, root, root);
#endif
    auto s = std::make_shared<WindowStore>();
    if (!layer_metadata(z, d, s->H, s->W, s->CH, s->CW, s->shard_rows, s->shard_cols, err)) return false;
    s->dir = z;
    s->depth = d;
    if (const orch::Json *fr = r.get("fragments"))
        for (const orch::Json &f : fr->a) {
            const orch::Json *c = f.get("crop"), *src = f.get("source");
            if (!c || c->a.size() != 4 || !src || src->a.size() < 2) continue;
            WindowStore::Frag g{(int)c->a[0].n, (int)c->a[1].n, (int)c->a[2].n, (int)c->a[3].n, (int)src->a[0].n, (int)src->a[1].n, 0, 0, FragTurn()};
            std::string terr;
            if (!parse_turn(f.get("turn"), g.t, terr)) { err = z + ": a fragment's turn: " + terr; return false; }
            if (src->a.size() >= 4) { g.u1 = (int)src->a[2].n; g.v1 = (int)src->a[3].n; }
            else if (g.t.identity()) { g.u1 = g.u0 + (g.c1 - g.c0); g.v1 = g.v0 + (g.r1 - g.r0); }
            else { err = z + ": a turned fragment needs its whole source rect"; return false; }
            int th = 0, tw = 0;
            turned_size(g.t, g.v1 - g.v0, g.u1 - g.u0, th, tw);
            if (g.c1 - g.c0 != tw || g.r1 - g.r0 != th) {
                err = z + ": a fragment's crop [" + std::to_string(g.c0) + ", " + std::to_string(g.r0) + ", " + std::to_string(g.c1) +
                      ", " + std::to_string(g.r1) + "] is not the turned size of its source (" + std::to_string(tw) + " x " +
                      std::to_string(th) + ")";
                return false;
            }
            /* the build reads every source rect whole (read_rect): one outside the volume means another volume */
            if (std::min(std::min(g.c0, g.r0), std::min(g.u0, g.v0)) < 0 || g.u1 > s->W || g.v1 > s->H) {
                err = z + ": a fragment's source [" + std::to_string(g.u0) + ", " + std::to_string(g.v0) + ", " +
                      std::to_string(g.u1) + ", " + std::to_string(g.v1) + "] lies outside the sheet volume (" +
                      std::to_string(s->H) + " x " + std::to_string(s->W) + "): not the volume this line was built from";
                return false;
            }
            g.c1 = std::min(ww, g.c1);
            g.r1 = std::min(hh, g.r1);
            if (g.c0 < g.c1 && g.r0 < g.r1) s->frags.push_back(g);
        }
    if (s->frags.empty()) { err = "the windowed pack has no fragments"; return false; }
    for (const auto &f : s->frags) {
        const int v0 = std::max(0, f.v0), v1 = std::min(s->H, f.v1);
        const int u0 = std::max(0, f.u0), u1 = std::min(s->W, f.u1);
        for (int cy = v0 / s->CH; v0 < v1 && cy <= (v1 - 1) / s->CH; cy++)
            for (int cx = u0 / s->CW; u0 < u1 && cx <= (u1 - 1) / s->CW; cx++) s->keys.push_back(((long long)cy << 32) | (unsigned)cx);
    }
    std::sort(s->keys.begin(), s->keys.end());
    s->keys.erase(std::unique(s->keys.begin(), s->keys.end()), s->keys.end());
    for (size_t i = 0; i < s->keys.size(); i++) s->slot[s->keys[i]] = i;
    s->data.resize(s->keys.size());
    s->state.reset(new std::atomic<int>[s->keys.size() ? s->keys.size() : 1]);
    for (size_t i = 0; i < s->keys.size(); i++) s->state[i].store(0);
    s->chunk_bytes = (size_t)d * s->CH * s->CW;
    for (size_t i = 0; i < s->frags.size() && !s->overlap; i++)
        for (size_t j = i + 1; j < s->frags.size() && !s->overlap; j++) {
            const auto &p = s->frags[i], &q = s->frags[j];
            s->overlap = std::min(p.c1, q.c1) > std::max(p.c0, q.c0) && std::min(p.r1, q.r1) > std::max(p.r0, q.r0);
        }
    depth = d;
    h = hh;
    w = ww;
    full_w_ = ww;
    full_h_ = hh;
    ox_ = oy_ = 0;
    win_ = s;
    return true;
}

std::string ViewSpec::describe() const
{
    if (filter == "sheet") return clahe ? "CT page (fixed composite, CLAHE)" : "CT page (fixed composite)";
    char b[160];
    bool banded = mode != "single" && mode != "grad";
    std::snprintf(b, sizeof b, "depth %s%d (%s%s, %s%s)", k > 0 ? "+" : "", k, mode.c_str(),
                  banded ? (" +-" + std::to_string(w)).c_str() : "", filter.c_str(), contrast == "auto" && filter == "raw" ? ", auto" : "");
    return std::string(b) + (clahe && filter == "raw" && mode != "grad" ? " (CLAHE)" : "");
}

bool Stack::open(const std::string &path, int d, int hh, int ww, std::string &err)
{
    if (!npy_.open(path, err)) return false;
    const auto &s = npy_.shape();
    if (s.size() != 3 || (int)s[0] != d || (int)s[1] != hh || (int)s[2] != ww) {
        err = path + ": shape does not match the workspace (" + std::to_string(d) + ", " + std::to_string(hh) + ", " + std::to_string(ww) + ")";
        npy_.close();
        return false;
    }
    depth = d;
    h = hh;
    w = ww;
    full_w_ = ww;
    full_h_ = hh;
    ox_ = oy_ = 0;
    return true;
}

bool Stack::crop(int x0, int y0, int x1, int y1)
{
    if (!is_open() || x0 < 0 || y0 < 0 || x1 > w || y1 > h || x0 >= x1 || y0 >= y1) return false;
    ox_ += x0;
    oy_ += y0;
    w = x1 - x0;
    h = y1 - y0;
    return true;
}

bool Stack::read_rows(int plane, int row0, int rows, uint8_t *dst) const
{
    if (win_) {                                         /* a windowed pack: its fragments' rows of the plane */
        if (plane < 0 || plane >= depth || row0 < 0 || rows < 0 || row0 + rows > h) return false;
        return win_->rect(plane, oy_ + row0, rows, ox_, ox_ + w, dst);
    }
    if (ox_ == 0 && w == full_w_)                       /* whole rows: one read */
        return npy_.read(((uint64_t)plane * full_h_ + (uint64_t)(oy_ + row0)) * (uint64_t)full_w_, (size_t)rows * w, dst);
    if (plane < 0 || plane >= depth || row0 < 0 || rows < 0 || row0 + rows > h) return false;
    for (int r = 0; r < rows; r++)                      /* a crop: its part of each row */
        if (!npy_.read(((uint64_t)plane * full_h_ + (uint64_t)(oy_ + row0 + r)) * (uint64_t)full_w_ + (uint64_t)ox_, (size_t)w,
                       dst + (size_t)r * w))
            return false;
    return true;
}

bool Stack::read_column(const int *xs, const int *ys, int n, uint8_t *out) const
{
    std::vector<int> sx, sy;                            /* a crop's pixels on the whole stack */
    if (ox_ || oy_) {
        sx.assign(xs, xs + n);
        sy.assign(ys, ys + n);
        for (size_t i = 0; i < sx.size(); i++) { sx[i] += ox_; sy[i] += oy_; }
        xs = sx.data();
        ys = sy.data();
    }
    if (win_) return win_->column(xs, ys, n, out);     /* a windowed pack: each pixel through its last fragment */
    /* consecutive pixels on one row with consecutive columns are read as one segment per layer */
    int i = 0;
    std::vector<uint8_t> seg;
    while (i < n) {
        int j = i + 1;
        while (j < n && ys[j] == ys[i] && xs[j] == xs[j - 1] + 1) j++;
        int len = j - i;
        seg.resize((size_t)len);
        for (int layer = 0; layer < depth; layer++) {
            if (!npy_.read(((uint64_t)layer * full_h_ + (uint64_t)ys[i]) * (uint64_t)full_w_ + (uint64_t)xs[i], (size_t)len, seg.data())) return false;
            std::memcpy(out + (size_t)layer * n + i, seg.data(), (size_t)len);
        }
        i = j;
    }
    return true;
}

bool LayerZarr::open(const std::string &region_dir, const std::string &root, int depth, std::string &err)
{
    dir_.clear();
    frags_.clear();
    cache_.clear();
    std::string text;
    orch::Json r;
    if (!read_file(join_path(region_dir, "region.json"), text) || orch::json_parse(text, r)) { err = "no region.json"; return false; }
    std::string z = r.str("zarr");
    if (z.empty()) { err = "the pack names no layer zarr"; return false; }
#ifdef _WIN32
    std::replace(z.begin(), z.end(), '/', '\\');
    if (!(z.size() > 1 && z[1] == ':')) z = join_path(root, z);
#else
    z = local_path(z, root, root);                       /* written elsewhere: the same tree here (ann_platform.h) */
#endif
    if (!layer_metadata(z, depth, H_, W_, CH_, CW_, shard_rows_, shard_cols_, err)) return false;
    if (const orch::Json *fr = r.get("fragments"))
        for (const orch::Json &f : fr->a) {
            const orch::Json *c = f.get("crop"), *s = f.get("source");
            if (!c || c->a.size() != 4 || !s || s->a.size() < 2) continue;
            Frag g{(int)c->a[0].n, (int)c->a[1].n, (int)c->a[2].n, (int)c->a[3].n, (int)s->a[0].n, (int)s->a[1].n, 0, 0, FragTurn()};
            std::string terr;
            if (!parse_turn(f.get("turn"), g.t, terr)) { err = "a fragment's turn: " + terr; return false; }
            if (s->a.size() >= 4) { g.u1 = (int)s->a[2].n; g.v1 = (int)s->a[3].n; }
            else if (g.t.identity()) { g.u1 = g.u0 + (g.c1 - g.c0); g.v1 = g.v0 + (g.r1 - g.r0); }
            else { err = "a turned fragment needs its whole source rect"; return false; }
            frags_.push_back(g);
        }
    if (frags_.empty()) { err = "the pack has no fragments"; return false; }
    depth_ = depth;
    dir_ = z;
    return true;
}

const uint8_t *LayerZarr::chunk(int cy, int cx)
{
    long long key = ((long long)cy << 32) | (unsigned)cx;
    for (size_t i = cache_.size(); i-- > 0;)
        if (cache_[i].first == key) {
            if (i + 1 != cache_.size()) { auto e = std::move(cache_[i]); cache_.erase(cache_.begin() + (ptrdiff_t)i); cache_.push_back(std::move(e)); }
            return cache_.back().second.data();
        }
    std::vector<uint8_t> data((size_t)depth_ * CH_ * CW_, 0);    /* a missing chunk is the fill value, 0 */
    std::string path;
    if (layer_chunk(dir_, cy, cx, shard_rows_, shard_cols_, data.data(), data.size(), path) < 0) return nullptr;
    if (cache_.size() >= 96) cache_.erase(cache_.begin());
    cache_.push_back({key, std::move(data)});
    return cache_.back().second.data();
}

bool LayerZarr::read_pixels(const int *xs, const int *ys, int n, uint8_t *out)
{
    if (dir_.empty()) return false;
    std::memset(out, 0, (size_t)depth_ * n);
    for (int i = 0; i < n; i++) {
        int x = xs[i], y = ys[i];
        const Frag *last = nullptr;                       /* the last fragment holding the pixel: the build writes a later
                                                           * fragment over an earlier one (2026-10-21; was the first) */
        for (const Frag &f : frags_) if (x >= f.c0 && x < f.c1 && y >= f.r0 && y < f.r1) last = &f;
        if (!last) continue;
        int u = 0, v = 0;                                  /* through the fragment's turn (ann_turn.h) */
        turn_pixel_to_source(last->t, x - last->c0, y - last->r0, last->v1 - last->v0, last->u1 - last->u0, u, v);
        u += last->u0; v += last->v0;
        if (u < 0 || v < 0 || u >= W_ || v >= H_) continue;
        const uint8_t *c = chunk(v / CH_, u / CW_);
        if (!c) return false;
        size_t off = (size_t)(v % CH_) * CW_ + (size_t)(u % CW_), plane = (size_t)CH_ * CW_;
        for (int l = 0; l < depth_; l++) out[(size_t)l * n + i] = c[(size_t)l * plane + off];
    }
    return true;
}

/* numpy.percentile's linear interpolation between order statistics, from a 256-bin histogram */
static float hist_percentile(const uint64_t hist[256], uint64_t n, double q)
{
    if (!n) return 0;
    double idx = q / 100.0 * (double)(n - 1);
    uint64_t lo = (uint64_t)std::floor(idx), hi = (uint64_t)std::ceil(idx);
    auto at = [&](uint64_t rank) {
        uint64_t acc = 0;
        for (int v = 0; v < 256; v++) { acc += hist[v]; if (acc > rank) return v; }
        return 255;
    };
    double a = at(lo), b = at(hi);
    return (float)(a + (b - a) * (idx - (double)lo));
}

static float sample_percentile(std::vector<float> &v, double q)
{
    if (v.empty()) return 0;
    double idx = q / 100.0 * (double)(v.size() - 1);
    size_t lo = (size_t)std::floor(idx), hi = (size_t)std::ceil(idx);
    std::nth_element(v.begin(), v.begin() + (ptrdiff_t)lo, v.end());
    float a = v[lo];
    std::nth_element(v.begin(), v.begin() + (ptrdiff_t)hi, v.end());
    float b = v[hi];
    return (float)(a + (b - a) * (idx - (double)lo));
}

bool stack_window(const Stack &s, const Gray8 &valid, float win[2])
{
    win[0] = 0;
    win[1] = 255;
    if (!s.is_open() || valid.w != s.w || valid.h != s.h) return false;
    uint64_t hist[256] = {0}, n = 0;
    int rows = std::min(64, s.h);
    std::vector<uint8_t> row((size_t)s.w);
    for (int j = 0; j < rows; j++) {
        int y = (int)(((double)j + 0.5) * s.h / rows);
        const uint8_t *vm = &valid.px[(size_t)y * s.w];
        for (int p = 0; p < s.depth; p++) {
            if (!s.read_rows(p, y, 1, row.data())) return false;
            for (int x = 0; x < s.w; x++) if (vm[x] && row[x]) { hist[row[x]]++; n++; }
        }
    }
    if (!n) return true;
    win[0] = hist_percentile(hist, n, 0.5);
    win[1] = hist_percentile(hist, n, 99.5);
    return true;
}

/* ---- the explorer's smooth(): block average, coarse Gaussian, linear interpolation back ---- */

static int reflect(int i, int n)                          /* scipy's 'reflect': d c b a | a b c d | d c b a */
{
    if (n == 1) return 0;
    while (i < 0 || i >= n) i = i < 0 ? -i - 1 : 2 * n - i - 1;
    return i;
}

static std::vector<float> gauss_kernel(double sigma, int &rad)
{
    rad = (int)(4.0 * sigma + 0.5);
    std::vector<float> k((size_t)(2 * rad + 1));
    double sum = 0;
    for (int i = -rad; i <= rad; i++) { double v = std::exp(-0.5 * i * i / (sigma * sigma)); k[(size_t)(i + rad)] = (float)v; sum += v; }
    for (float &v : k) v = (float)(v / sum);
    return k;
}

/* a separable Gaussian over a w x h float image, in place (reflect borders) */
static void gauss2d(std::vector<float> &img, int w, int h, double sigma, int threads)
{
    int rad = 0;
    std::vector<float> k = gauss_kernel(sigma, rad);
    std::vector<float> tmp(img.size());
#pragma omp parallel for num_threads(threads) schedule(static)
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            double acc = 0;
            for (int i = -rad; i <= rad; i++) acc += k[(size_t)(i + rad)] * img[(size_t)y * w + reflect(x + i, w)];
            tmp[(size_t)y * w + x] = (float)acc;
        }
#pragma omp parallel for num_threads(threads) schedule(static)
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            double acc = 0;
            for (int i = -rad; i <= rad; i++) acc += k[(size_t)(i + rad)] * tmp[(size_t)reflect(y + i, h) * w + x];
            img[(size_t)y * w + x] = (float)acc;
        }
}

struct Smooth {                                           /* the coarse field of one smooth(a, sigma) */
    int f = 1, cw = 0, ch = 0, W = 0, H = 0;
    std::vector<float> c;
    std::vector<int> i0, i1, j0, j1;
    std::vector<float> tx, ty;
    float at(int x, int y) const
    {
        const float *r0 = &c[(size_t)j0[(size_t)y] * cw], *r1 = &c[(size_t)j1[(size_t)y] * cw];
        float a = r0[i0[(size_t)x]] * (1 - tx[(size_t)x]) + r0[i1[(size_t)x]] * tx[(size_t)x];
        float b = r1[i0[(size_t)x]] * (1 - tx[(size_t)x]) + r1[i1[(size_t)x]] * tx[(size_t)x];
        return a * (1 - ty[(size_t)y]) + b * ty[(size_t)y];
    }
};

static void lin(int n_out, int n_in, int f, std::vector<int> &i0, std::vector<int> &i1, std::vector<float> &t)
{
    i0.resize((size_t)n_out); i1.resize((size_t)n_out); t.resize((size_t)n_out);
    for (int i = 0; i < n_out; i++) {
        double c = std::min(std::max((i - (f - 1) / 2.0) / f, 0.0), (double)(n_in - 1));
        int a = (int)std::floor(c);
        i0[(size_t)i] = a;
        i1[(size_t)i] = std::min(a + 1, n_in - 1);
        t[(size_t)i] = (float)(c - a);
    }
}

/* value(x, y) -> float over the W x H image; sigma >= 8 (the explorer's coarse path; f = min(8, sigma // 4)) */
template <class F>
static void build_smooth(Smooth &s, int W, int H, double sigma, F value, int threads)
{
    s.f = std::min(8, (int)(sigma / 4));
    s.W = W;
    s.H = H;
    s.cw = (W + s.f - 1) / s.f;
    s.ch = (H + s.f - 1) / s.f;
    s.c.assign((size_t)s.cw * s.ch, 0.0f);
    int f = s.f;
#pragma omp parallel for num_threads(threads) schedule(dynamic, 4)
    for (int by = 0; by < s.ch; by++) {
        std::vector<double> acc((size_t)s.cw, 0.0);
        for (int yy = 0; yy < f; yy++) {
            int y = std::min(by * f + yy, H - 1);             /* np.pad mode='edge' */
            for (int bx = 0; bx < s.cw; bx++) {
                double a = 0;
                for (int xx = 0; xx < f; xx++) a += value(std::min(bx * f + xx, W - 1), y);
                acc[(size_t)bx] += a;
            }
        }
        for (int bx = 0; bx < s.cw; bx++) s.c[(size_t)by * s.cw + bx] = (float)(acc[(size_t)bx] / (f * f));
    }
    double sc = std::sqrt(std::max(sigma * sigma - (f * f - 1) / 12.0 - f * f / 6.0, 1.0)) / f;
    gauss2d(s.c, s.cw, s.ch, sc, threads);
    lin(W, s.cw, f, s.i0, s.i1, s.tx);
    lin(H, s.ch, f, s.j0, s.j1, s.ty);
}

/* ---- the view -------------------------------------------------------------------- */

static std::vector<int> band_order(int nbands, int first)
{
    std::vector<int> order;
    first = std::min(std::max(first, 0), nbands - 1);
    order.push_back(first);
    for (int d = 1; (int)order.size() < nbands; d++) {
        if (first + d < nbands) order.push_back(first + d);
        if (first - d >= 0) order.push_back(first - d);
    }
    return order;
}

bool compute_view(const Stack &s, const Gray8 &valid, int centre, const ViewSpec &v, const float stack_win[2], Gray8 &out,
                  const std::atomic<bool> &cancel, const std::function<void(int, int)> &progress, std::string &err, int threads,
                  int first_row)
{
    const int W = s.w, H = s.h;
    if (!s.is_open() || valid.w != W || valid.h != H) { err = "no stack or valid mask"; return false; }
    out.w = W;
    out.h = H;
    out.px.assign((size_t)W * H, 0);
    int i = std::min(std::max(centre + v.k, 0), s.depth - 1);
    bool grad = v.mode == "grad";
    int lo = std::max(0, i - v.w), hi = std::min(s.depth, i + v.w + 1);
    bool single = v.mode == "single" || (!grad && hi - lo <= 1);
    std::vector<int> planes;
    if (grad) { planes.push_back(std::max(0, i - 1)); planes.push_back(std::min(s.depth - 1, i + 1)); }
    else if (single) planes.push_back(i);
    else for (int p = lo; p < hi; p++) planes.push_back(p);
    const int R = std::max(16, std::min(512, (int)((24u << 20) / std::max(W, 1))));   /* ~24 MB per plane read */
    const int nb = (H + R - 1) / R;
    std::vector<int> order = band_order(nb, first_row / R);
    std::vector<uint8_t> rowbuf((size_t)R * W);
    std::vector<uint16_t> acc((size_t)R * W);
    bool raw_direct = v.filter == "raw" && !grad;
    float wl = 0, wh = 255;
    if (raw_direct && !v.clahe && v.contrast == "auto") { wl = stack_win[0]; wh = stack_win[1]; }
    float scale = 255.0f / std::max(wh - wl, 1e-6f);
    std::vector<uint8_t> band;                            /* the reduced band, one byte per pixel (not for raw views) */
    if (!raw_direct) band.assign((size_t)W * H, 0);
    for (int b : order) {
        if (cancel) { err = "cancelled"; return false; }
        int r0 = b * R, rows = std::min(R, H - r0);
        size_t n = (size_t)rows * W;
        for (size_t q = 0; q < planes.size(); q++) {
            if (!s.read_rows(planes[q], r0, rows, rowbuf.data())) { err = "stack read failed" + (s.error().empty() ? std::string() : ": " + s.error()); return false; }
            if (q == 0) for (size_t t = 0; t < n; t++) acc[t] = rowbuf[t];
            else if (grad) for (size_t t = 0; t < n; t++) acc[t] = (uint16_t)(((int)rowbuf[t] - (int)acc[t] + 255) / 2);
            else if (v.mode == "max") for (size_t t = 0; t < n; t++) acc[t] = std::max<uint16_t>(acc[t], rowbuf[t]);
            else if (v.mode == "min") for (size_t t = 0; t < n; t++) acc[t] = std::min<uint16_t>(acc[t], rowbuf[t]);
            else for (size_t t = 0; t < n; t++) acc[t] = (uint16_t)(acc[t] + rowbuf[t]);
        }
        bool mean = !grad && !single && v.mode != "max" && v.mode != "min";
        const uint8_t *vm = &valid.px[(size_t)r0 * W];
        for (size_t t = 0; t < n; t++) {
            int val = mean ? (int)std::lround((double)acc[t] / planes.size()) : (int)acc[t];
            if (raw_direct) {
                float u = (val - wl) * scale;
                out.px[(size_t)r0 * W + t] = vm[t] ? (uint8_t)std::min(255.0f, std::max(0.0f, u)) : 0;
            } else {
                band[(size_t)r0 * W + t] = (uint8_t)std::min(255, std::max(0, val));
            }
        }
        if (raw_direct && !v.clahe && progress) progress(r0, rows);
    }
    if (raw_direct) return v.clahe ? clahe_display(out, valid, cancel, progress, err) : true;

    /* the filters: the band with the median of its valid values outside the mask (the explorer's apply_filter) */
    uint64_t hist[256] = {0}, nvalid = 0;
    for (size_t t = 0; t < band.size(); t++) if (valid.px[t]) { hist[band[t]]++; nvalid++; }
    float fill = hist_percentile(hist, nvalid, 50.0);
    auto A = [&](int x, int y) -> float {
        size_t t = (size_t)y * W + x;
        if (!valid.px[t]) return grad ? 2.0f * fill - 255.0f : fill;
        return grad ? 2.0f * band[t] - 255.0f : (float)band[t];
    };
    const std::string &f = v.filter;
    Smooth S, S2;
    if (f == "highpass" || f == "fibre") build_smooth(S, W, H, 25.0, A, threads);
    else if (f == "localnorm") {
        build_smooth(S, W, H, 16.0, A, threads);
        if (cancel) { err = "cancelled"; return false; }
        build_smooth(S2, W, H, 16.0, [&](int x, int y) { float d = A(x, y) - S.at(x, y); return d * d; }, threads);
    } else if (f != "raw" && f != "crackle") { err = "unknown filter " + f; return false; }
    if (cancel) { err = "cancelled"; return false; }
    const int halo = f == "fibre" ? 20 : f == "crackle" ? 16 : 0;
    int g1r = 0, g3r = 0;
    std::vector<float> g1 = gauss_kernel(1.0, g1r), g3 = gauss_kernel(3.0, g3r);
    /* one strip of the filtered image: rows [r0, r0 + rows) into dst (rows * W floats) */
    auto strip = [&](int r0, int rows, std::vector<float> &dst) {
        const int nt = threads;                       /* MSVC OpenMP: no captured variables in clauses */
        dst.assign((size_t)rows * W, 0.0f);
        if (f == "raw") {                                 /* grad, windowed by its own percentiles */
            for (int y = 0; y < rows; y++) for (int x = 0; x < W; x++) dst[(size_t)y * W + x] = A(x, r0 + y);
            return;
        }
        if (f == "highpass") {
#pragma omp parallel for num_threads(nt) schedule(static)
            for (int y = 0; y < rows; y++) for (int x = 0; x < W; x++) dst[(size_t)y * W + x] = A(x, r0 + y) - S.at(x, r0 + y);
            return;
        }
        if (f == "localnorm") {
#pragma omp parallel for num_threads(nt) schedule(static)
            for (int y = 0; y < rows; y++)
                for (int x = 0; x < W; x++) {
                    float d = A(x, r0 + y) - S.at(x, r0 + y);
                    dst[(size_t)y * W + x] = d / std::sqrt(S2.at(x, r0 + y) + 1.0f);
                }
            return;
        }
        int er = rows + 2 * halo;                         /* the strip with its halo rows (reflected at the edges) */
        std::vector<float> e((size_t)er * W);
#pragma omp parallel for num_threads(nt) schedule(static)
        for (int y = 0; y < er; y++) {
            int sy = reflect(r0 - halo + y, H);
            for (int x = 0; x < W; x++) e[(size_t)y * W + x] = f == "fibre" ? A(x, sy) - S.at(x, sy) : A(x, sy);
        }
        if (f == "fibre") {                               /* hp - (41-px row mean) - (41-px column mean) */
#pragma omp parallel for num_threads(nt) schedule(static)
            for (int y = 0; y < rows; y++) {
                const float *row = &e[(size_t)(y + halo) * W];
                double run = 0;
                for (int i2 = -20; i2 <= 20; i2++) run += row[reflect(i2, W)];
                for (int x = 0; x < W; x++) {
                    double colsum = 0;
                    for (int i2 = -20; i2 <= 20; i2++) colsum += e[(size_t)(y + halo + i2) * W + x];
                    dst[(size_t)y * W + x] = (float)(row[x] - run / 41.0 - colsum / 41.0);
                    run += row[reflect(x + 21, W)] - row[reflect(x - 20, W)];
                }
            }
            return;
        }
        /* crackle: dog = G1 - G3 (separable), then the 9 x 9 local standard deviation of dog */
        int dr = rows + 8;                                /* dog for rows [r0 - 4, r0 + rows + 4) */
        std::vector<float> v1((size_t)dr * W), v3((size_t)dr * W), dog((size_t)dr * W);
#pragma omp parallel for num_threads(nt) schedule(static)
        for (int y = 0; y < dr; y++) {
            int ey = y + halo - 4;
            for (int x = 0; x < W; x++) {
                double a1 = 0, a3 = 0;
                for (int k2 = -g1r; k2 <= g1r; k2++) a1 += g1[(size_t)(k2 + g1r)] * e[(size_t)(ey + k2) * W + x];
                for (int k2 = -g3r; k2 <= g3r; k2++) a3 += g3[(size_t)(k2 + g3r)] * e[(size_t)(ey + k2) * W + x];
                v1[(size_t)y * W + x] = (float)a1;
                v3[(size_t)y * W + x] = (float)a3;
            }
        }
#pragma omp parallel for num_threads(nt) schedule(static)
        for (int y = 0; y < dr; y++) {
            const float *r1 = &v1[(size_t)y * W], *r3 = &v3[(size_t)y * W];
            for (int x = 0; x < W; x++) {
                double a1 = 0, a3 = 0;
                for (int k2 = -g1r; k2 <= g1r; k2++) a1 += g1[(size_t)(k2 + g1r)] * r1[reflect(x + k2, W)];
                for (int k2 = -g3r; k2 <= g3r; k2++) a3 += g3[(size_t)(k2 + g3r)] * r3[reflect(x + k2, W)];
                dog[(size_t)y * W + x] = (float)(a1 - a3);
            }
        }
#pragma omp parallel for num_threads(nt) schedule(static)
        for (int y = 0; y < rows; y++) {
            std::vector<double> cm((size_t)W), cm2((size_t)W);
            for (int x = 0; x < W; x++) {
                double s1 = 0, s2 = 0;
                for (int k2 = 0; k2 < 9; k2++) { double d = dog[(size_t)(y + k2) * W + x]; s1 += d; s2 += d * d; }
                cm[(size_t)x] = s1;
                cm2[(size_t)x] = s2;
            }
            for (int x = 0; x < W; x++) {
                double s1 = 0, s2 = 0;
                for (int k2 = -4; k2 <= 4; k2++) { int xx = reflect(x + k2, W); s1 += cm[(size_t)xx]; s2 += cm2[(size_t)xx]; }
                double m = s1 / 81.0, m2 = s2 / 81.0;
                dst[(size_t)y * W + x] = (float)std::sqrt(std::max(m2 - m * m, 0.0));
            }
        }
    };
    /* the window: 0.5 / 99.5 percentiles of the filtered values, sampled from up to 8 strips across the image */
    const int FR = std::max(32, std::min(256, (int)((16u << 20) / std::max(W, 1))));
    const int fnb = (H + FR - 1) / FR;
    std::vector<float> samples, buf;
    int nsample = std::min(8, fnb);
    size_t want = 400000 / (size_t)std::max(1, nsample) + 1;
    for (int q = 0; q < nsample; q++) {
        if (cancel) { err = "cancelled"; return false; }
        int b = (int)(((double)q + 0.5) * fnb / nsample);
        int r0 = b * FR, rows = std::min(FR, H - r0);
        strip(r0, rows, buf);
        size_t nv = 0;
        for (int y = 0; y < rows; y++) for (int x = 0; x < W; x++) nv += valid.px[(size_t)(r0 + y) * W + x] ? 1 : 0;
        size_t step = std::max<size_t>(1, nv / want), k = 0;
        for (int y = 0; y < rows; y++)
            for (int x = 0; x < W; x++)
                if (valid.px[(size_t)(r0 + y) * W + x] && (k++ % step) == 0) samples.push_back(buf[(size_t)y * W + x]);
    }
    float flo = sample_percentile(samples, 0.5), fhi = sample_percentile(samples, 99.5);
    float fscale = 255.0f / std::max(fhi - flo, 1e-6f);
    for (int b : band_order(fnb, first_row / FR)) {
        if (cancel) { err = "cancelled"; return false; }
        int r0 = b * FR, rows = std::min(FR, H - r0);
        strip(r0, rows, buf);
        for (int y = 0; y < rows; y++) {
            const uint8_t *vm = &valid.px[(size_t)(r0 + y) * W];
            uint8_t *o = &out.px[(size_t)(r0 + y) * W];
            const float *src = &buf[(size_t)y * W];
            for (int x = 0; x < W; x++) o[x] = vm[x] ? (uint8_t)std::min(255.0f, std::max(0.0f, (src[x] - flo) * fscale)) : 0;
        }
        if (progress) progress(r0, rows);
    }
    return true;
}

/* ---- selftest -------------------------------------------------------------------- */

int view_selftest(const std::string &scratch)
{
    int fails = contrast_selftest();
    const int D = 5, H = 40, W = 50;
    std::string head = "{'descr': '|u1', 'fortran_order': False, 'shape': (5, 40, 50), }";
    while ((10 + head.size() + 1) % 64) head += ' ';
    head += '\n';
    std::string npy = std::string("\x93NUMPY\x01\x00", 8);
    npy += (char)(head.size() & 0xFF);
    npy += (char)(head.size() >> 8);
    npy += head;
    for (int p = 0; p < D; p++)
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) npy += (char)(uint8_t)(10 * p + (x % 7) + ((x / 10 + y / 10) % 2) * 100);
    std::string path = join_path(scratch, "view_test.npy");
    write_atomic(path, npy);
    Stack s;
    std::string err;
    fails += !s.open(path, D, H, W, err);
    Gray8 valid;
    valid.w = W;
    valid.h = H;
    valid.px.assign((size_t)W * H, 1);
    valid.px[0] = 0;
    std::atomic<bool> cancel{false};
    float sw[2] = {0, 255};
    ViewSpec v;
    v.clahe = false;  /* legacy reducers are tested independently of display contrast */
    v.filter = "raw";
    v.k = 0;
    v.w = 1;
    Gray8 out;
    int rows_seen = 0;
    fails += !compute_view(s, valid, 2, v, sw, out, cancel, [&](int, int n) { rows_seen += n; }, err, 2, 20);
    /* max over planes 1..3 at (x=3, y=0): 10*3 + 3 + 0 = 33; outside the mask 0 */
    fails += rows_seen != H || out.px[3] != 33 || out.px[0] != 0;
    v.mode = "single";
    fails += !compute_view(s, valid, 2, v, sw, out, cancel, nullptr, err, 2) || out.px[3] != 23;
    v.mode = "mean";
    fails += !compute_view(s, valid, 2, v, sw, out, cancel, nullptr, err, 2) || out.px[3] != 23;
    for (const char *f : {"highpass", "localnorm", "fibre", "crackle"}) {
        v.mode = "max";
        v.filter = f;
        rows_seen = 0;
        bool ok = compute_view(s, valid, 2, v, sw, out, cancel, [&](int, int n) { rows_seen += n; }, err, 2);
        int lo = 255, hi = 0;
        for (size_t t = 1; t < out.px.size(); t++) { lo = std::min<int>(lo, out.px[t]); hi = std::max<int>(hi, out.px[t]); }
        if (!ok || rows_seen != H || hi - lo < 100) { std::fprintf(stderr, "  view: filter %s range %d..%d (%s)\n", f, lo, hi, err.c_str()); fails++; }
    }
    float win[2];
    fails += !stack_window(s, valid, win) || !(win[0] >= 0 && win[1] <= 255 && win[1] > win[0]);
    uint8_t col[2 * D];
    int xs[2] = {3, 4}, ys[2] = {0, 0};
    fails += !s.read_column(xs, ys, 2, col) || col[0] != 3 || col[1] != 4 || col[2 * 4] != 43;
    {   /* a crop (2026-11-05, the close-up review's ORIGINAL: a line's request box): the whole stack's pixels in the rect --
         * rows, a band of rows, columns -- and the view of the crop is the crop of the whole view (raw: per pixel) */
        Stack c;
        const int X0 = 7, Y0 = 5, X1 = 38, Y1 = 33, cw = X1 - X0, chh = Y1 - Y0;
        bool cok = c.open(path, D, H, W, err) && c.crop(X0, Y0, X1, Y1) && c.w == cw && c.h == chh && !c.crop(0, 0, cw + 1, 1);
        std::vector<uint8_t> whole((size_t)H * W), part((size_t)chh * cw);
        for (int p = 0; cok && p < D; p++) {
            cok = s.read_rows(p, 0, H, whole.data()) && c.read_rows(p, 0, chh, part.data());
            for (int y = 0; cok && y < chh; y++) cok = std::memcmp(&part[(size_t)y * cw], &whole[(size_t)(Y0 + y) * W + X0], (size_t)cw) == 0;
            cok = cok && c.read_rows(p, 3, 4, part.data()) && std::memcmp(part.data(), &whole[(size_t)(Y0 + 3) * W + X0], (size_t)cw) == 0;
        }
        int ccx[2] = {0, 5}, ccy[2] = {0, 2}, wcx[2] = {X0, X0 + 5}, wcy[2] = {Y0, Y0 + 2};
        uint8_t cc[2 * D], wc[2 * D];
        cok = cok && c.read_column(ccx, ccy, 2, cc) && s.read_column(wcx, wcy, 2, wc) && std::memcmp(cc, wc, sizeof cc) == 0;
        Gray8 vcrop, whole_view, part_view;
        vcrop.w = cw; vcrop.h = chh; vcrop.px.assign((size_t)cw * chh, 0);
        for (int y = 0; y < chh; y++) std::memcpy(&vcrop.px[(size_t)y * cw], &valid.px[(size_t)(Y0 + y) * W + X0], (size_t)cw);
        ViewSpec rv;
        rv.clahe = false; rv.filter = "raw"; rv.mode = "max"; rv.w = 1;
        cok = cok && compute_view(s, valid, 2, rv, sw, whole_view, cancel, nullptr, err, 2) &&
              compute_view(c, vcrop, 2, rv, sw, part_view, cancel, nullptr, err, 2) && part_view.w == cw && part_view.h == chh;
        for (int y = 0; cok && y < chh; y++)
            cok = std::memcmp(&part_view.px[(size_t)y * cw], &whole_view.px[(size_t)(Y0 + y) * W + X0], (size_t)cw) == 0;
        if (!cok) { std::fprintf(stderr, "  view: a cropped stack (%s)\n", err.c_str()); fails++; }
    }
    ViewSpec a, b;
    fails += a != b || a.describe() != "CT page (fixed composite, CLAHE)";
    a.filter = "raw"; a.mode = "single"; a.k = 2;
    fails += a.describe() != "depth +2 (single, raw) (CLAHE)";
    a.mode = "max"; a.w = 3;
    fails += a.describe() != "depth +2 (max +-3, raw) (CLAHE)";
    a.mode = "grad";
    fails += a.describe() != "depth +2 (grad, raw)";
    /* the layer zarr: a fragment shifts crop (x, y) to source (x + 126, y + 1); chunk 0.0.1 holds source cols 128..255 */
    {
        std::string rdir = join_path(scratch, "zarr_region"), zdir = join_path(scratch, "zarr_region\\layers.zarr\\0");
        make_dirs(zdir);
        write_atomic(join_path(rdir, "region.json"), "{\"zarr\": \"" + std::string() + "ZPATH\", \"fragments\": [{\"crop\": [0, 0, 4, 3], \"source\": [126, 1, 130, 4]}]}");
        std::string rj;
        read_file(join_path(rdir, "region.json"), rj);
        std::string zesc;
        for (char ch : zdir) { if (ch == '\\') zesc += "\\\\"; else zesc += ch; }
        rj.replace(rj.find("ZPATH"), 5, zesc);
        write_atomic(join_path(rdir, "region.json"), rj);
        write_atomic(join_path(zdir, ".zarray"), "{\"zarr_format\": 2, \"shape\": [3, 300, 400], \"chunks\": [3, 128, 128], \"dtype\": \"|u1\", "
                                                 "\"compressor\": null, \"fill_value\": 0, \"order\": \"C\", \"filters\": null, \"dimension_separator\": \".\"}");
        std::string chunk((size_t)3 * 128 * 128, '\0');
        for (int l = 0; l < 3; l++)
            for (int r = 0; r < 128; r++)
                for (int c = 0; c < 128; c++) chunk[(size_t)l * 16384 + (size_t)r * 128 + c] = (char)(uint8_t)(l * 50 + r + c % 7);
        write_atomic(join_path(zdir, "0.0.1"), chunk);
        LayerZarr z;
        int zx[3] = {2, 3, 0}, zy[3] = {1, 1, 2};         /* source (128, 2), (129, 2), (126, 3) */
        uint8_t zo[9];
        bool ok = z.open(rdir, scratch, 3, err) && z.read_pixels(zx, zy, 3, zo);
        /* (128, 2): chunk col 0, row 2 -> l * 50 + 2 + 0; (129, 2) -> + 1; (126, 3) lies in chunk 0.0.0, missing -> 0 */
        if (!ok || zo[0] != 2 || zo[1] != 3 || zo[2] != 0 || zo[3] != 52 || zo[6] != 102) { std::fprintf(stderr, "  view: layer zarr (%s)\n", err.c_str()); fails++; }
    }
    /* The same views through v2, vertical, horizontal and rectangular v3
     * shards: overlapping/turned fragments, missing chunks and corrupt files. */
    for (int storage = 0; storage < 4; storage++) {
        const int LD = 3, LH = 60, LW = 120, ZH = 300, ZW = 400;
        const int sr = storage == 1 ? 64 : storage == 2 ? 1 : 2, sc = storage == 2 ? 64 : storage == 3 ? 2 : 1;
        std::string rdir = join_path(scratch, "window_region_" + std::to_string(storage));
        std::string zdir = join_path(rdir, "layers.zarr/0");
        make_dirs(zdir);
        if (storage) fails += ZarrShard_array_meta_grid(zdir.c_str(), LD, ZH, ZW, 128, sr, sc) != 0;
        else
        write_atomic(join_path(zdir, ".zarray"), "{\"zarr_format\": 2, \"shape\": [3, 300, 400], \"chunks\": [3, 128, 128], \"dtype\": \"|u1\", "
                                                 "\"compressor\": null, \"fill_value\": 0, \"order\": \"C\", \"filters\": null, \"dimension_separator\": \".\"}");
        const int sy = (3 + sr - 1) / sr, sx = (4 + sc - 1) / sc;
        std::vector<ZarrShardBuilder> builders((size_t)sy * sx);
        auto shard_path = [&](int y, int x) { return join_path(zdir, "c/0/" + std::to_string(y) + "/" + std::to_string(x)); };
        if (storage)
            for (int y = 0; y < sy; y++) {
                make_dirs(join_path(zdir, "c/0/" + std::to_string(y)));
                for (int x = 0; x < sx; x++)
                    fails += ZarrShard_begin(&builders[(size_t)y * sx + x], (size_t)LD * 128 * 128, (size_t)sr * sc) != 0;
            }
        auto val = [](int l, int v, int u) { return (uint8_t)(1 + (l * 50 + v * 3 + u * 7) % 250); };
        const int present[3][2] = {{0, 1}, {1, 1}, {0, 2}};    /* (cy, cx); every other chunk absent */
        for (const auto &p : present) {
            std::string ch((size_t)LD * 128 * 128, '\0');
            for (int l = 0; l < LD; l++)
                for (int r = 0; r < 128; r++)
                    for (int c = 0; c < 128; c++) ch[(size_t)l * 16384 + (size_t)r * 128 + c] = (char)val(l, p[0] * 128 + r, p[1] * 128 + c);
            if (storage)
                fails += ZarrShard_append(&builders[(size_t)(p[0] / sr) * sx + p[1] / sc],
                    shard_path(p[0] / sr, p[1] / sc).c_str(), (size_t)(p[0] % sr) * sc + p[1] % sc,
                    (const uint8_t *)ch.data()) != 0;
            else write_atomic(join_path(zdir, "0." + std::to_string(p[0]) + "." + std::to_string(p[1])), ch);
        }
        if (storage)
            for (int y = 0; y < sy; y++)
                for (int x = 0; x < sx; x++)
                    fails += ZarrShard_finish(&builders[(size_t)y * sx + x], shard_path(y, x).c_str()) != 0;
        struct F { int c0, r0, c1, r1, u0, v0; } frs[3] = {{0, 0, 60, 40, 100, 10}, {50, 20, 90, 60, 250, 110}, {95, 0, 120, 10, 10, 10}};
        std::string zesc, fj;
        for (char ch : zdir) { if (ch == '\\') zesc += "\\\\"; else zesc += ch; }
        for (const F &f : frs)
            fj += (fj.empty() ? "" : ", ") + std::string("{\"crop\": [") + std::to_string(f.c0) + ", " + std::to_string(f.r0) + ", " +
                  std::to_string(f.c1) + ", " + std::to_string(f.r1) + "], \"source\": [" + std::to_string(f.u0) + ", " + std::to_string(f.v0) +
                  ", " + std::to_string(f.u0 + f.c1 - f.c0) + ", " + std::to_string(f.v0 + f.r1 - f.r0) + "]}";
        write_atomic(join_path(rdir, "region.json"), "{\"stack\": \"window\", \"zarr\": \"" + zesc + "\", \"fragments\": [" + fj + "]}");
        std::vector<uint8_t> want((size_t)LD * LH * LW, 0);
        auto present_at = [&](int v, int u) {
            for (const auto &p : present) if (p[0] == v / 128 && p[1] == u / 128) return true;
            return false;
        };
        for (const F &f : frs)
            for (int y = f.r0; y < f.r1; y++)
                for (int x = f.c0; x < f.c1; x++) {
                    const int u = x - f.c0 + f.u0, v = y - f.r0 + f.v0;
                    for (int l = 0; l < LD; l++)
                        want[((size_t)l * LH + y) * LW + x] = (u < ZW && v < ZH && present_at(v, u)) ? val(l, v, u) : 0;
                }
        Stack ws;
        bool ok = ws.open_pack(rdir, scratch, LD, LH, LW, err) && ws.windowed();
        std::vector<uint8_t> rows((size_t)LH * LW);
        for (int l = 0; ok && l < LD; l++) {
            ok = ws.read_rows(l, 0, LH, rows.data()) && std::memcmp(rows.data(), want.data() + (size_t)l * LH * LW, rows.size()) == 0;
            ok = ok && ws.read_rows(l, 15, 30, rows.data()) &&
                 std::memcmp(rows.data(), want.data() + ((size_t)l * LH + 15) * LW, (size_t)30 * LW) == 0;
        }
        std::vector<int> cxs, cys;
        for (int y = 0; y < LH; y += 3) for (int x = 0; x < LW; x += 2) { cxs.push_back(x); cys.push_back(y); }
        std::vector<uint8_t> col((size_t)LD * cxs.size());
        ok = ok && ws.read_column(cxs.data(), cys.data(), (int)cxs.size(), col.data());
        for (size_t i = 0; ok && i < cxs.size(); i++)
            for (int l = 0; ok && l < LD; l++) ok = col[(size_t)l * cxs.size() + i] == want[((size_t)l * LH + cys[i]) * LW + cxs[i]];
        if (!ok) { std::fprintf(stderr, "  view: windowed pack (%s)\n", err.c_str()); fails++; }
        {   /* a crop of the windowed pack (2026-11-05): only the rect's chunks, the same pixels as the whole rows (the
             * overlapping fragments too), and a crop of the crop */
            Stack wc;
            const int a0 = 13, b0 = 9, a1 = 97, b1 = 41, cw = a1 - a0, chh = b1 - b0;
            bool cok = wc.open_pack(rdir, scratch, LD, LH, LW, err) && wc.crop(a0, b0, a1, b1) && wc.w == cw && wc.h == chh;
            std::vector<uint8_t> part((size_t)chh * cw);
            for (int l = 0; cok && l < LD; l++) {
                cok = wc.read_rows(l, 0, chh, part.data());
                for (int y = 0; cok && y < chh; y++)
                    cok = std::memcmp(&part[(size_t)y * cw], want.data() + ((size_t)l * LH + b0 + y) * LW + a0, (size_t)cw) == 0;
            }
            std::vector<int> pxs, pys;
            for (int y = 0; y < chh; y += 5) for (int x = 0; x < cw; x += 3) { pxs.push_back(x); pys.push_back(y); }
            std::vector<uint8_t> pc((size_t)LD * pxs.size());
            cok = cok && wc.read_column(pxs.data(), pys.data(), (int)pxs.size(), pc.data());
            for (size_t i = 0; cok && i < pxs.size(); i++)
                for (int l = 0; cok && l < LD; l++) cok = pc[(size_t)l * pxs.size() + i] == want[((size_t)l * LH + b0 + pys[i]) * LW + a0 + pxs[i]];
            cok = cok && wc.crop(4, 2, 30, 20) && wc.read_rows(1, 0, 18, part.data());
            for (int y = 0; cok && y < 18; y++)
                cok = std::memcmp(&part[(size_t)y * 26], want.data() + ((size_t)1 * LH + b0 + 2 + y) * LW + a0 + 4, 26) == 0;
            if (!cok) { std::fprintf(stderr, "  view: a cropped windowed pack (%s)\n", err.c_str()); fails++; }
        }
        {   /* turned fragments (2026-10-24): the same source blocks under every one of the eight turns, read as rows,
             * as columns and through LayerZarr, against the mapping of ann_turn.h; the pixel and point maps agree; a
             * crop of the wrong size is refused */
            bool tok = true;
            for (int rot = 0; rot < 360 && tok; rot += 90)
                for (int flip = 0; flip < 2 && tok; flip++) {
                    int uu = 0, vv = 0, xx = 0, yy = 0;
                    FragTurn t; t.rot = rot; t.flip = flip != 0;
                    for (int v = 0; v < 5 && tok; v++)
                        for (int u = 0; u < 7 && tok; u++) {
                            turn_pixel_to_crop(t, u, v, 5, 7, xx, yy);
                            turn_pixel_to_source(t, xx, yy, 5, 7, uu, vv);
                            double pu = 0, pv = 0;
                            turn_point_to_source(t, xx + 0.5, yy + 0.5, 5, 7, pu, pv);
                            tok = uu == u && vv == v && (int)std::floor(pu) == u && (int)std::floor(pv) == v;
                        }
                }
            if (!tok) { std::fprintf(stderr, "  view: the turn maps disagree\n"); fails++; }
            std::string tdir = join_path(scratch, "turned_region");
            make_dirs(tdir);
            struct T { int c0, r0, u0, v0, sh, sw, rot, flip; } tfs[4] = {{0, 0, 100, 10, 40, 60, 90, 0}, {45, 5, 250, 110, 40, 40, 270, 1},
                                                                           {90, 0, 10, 10, 10, 25, 180, 1}, {118, 15, 300, 10, 20, 20, 0, 1}};
            std::string tj;
            std::vector<uint8_t> twant((size_t)LD * LH * LW, 0);
            for (const T &f : tfs) {
                FragTurn t; t.rot = f.rot; t.flip = f.flip != 0;
                int th = 0, tw = 0;
                turned_size(t, f.sh, f.sw, th, tw);
                tj += (tj.empty() ? "" : ", ") + std::string("{\"crop\": [") + std::to_string(f.c0) + ", " + std::to_string(f.r0) + ", " +
                      std::to_string(f.c0 + tw) + ", " + std::to_string(f.r0 + th) + "], \"source\": [" + std::to_string(f.u0) + ", " +
                      std::to_string(f.v0) + ", " + std::to_string(f.u0 + f.sw) + ", " + std::to_string(f.v0 + f.sh) + "], \"turn\": {\"rot\": " +
                      std::to_string(f.rot) + ", \"flip\": " + (f.flip ? "true" : "false") + "}}";
                for (int v = 0; v < f.sh; v++)
                    for (int u = 0; u < f.sw; u++) {
                        int x = 0, y = 0;
                        turn_pixel_to_crop(t, u, v, f.sh, f.sw, x, y);
                        x += f.c0; y += f.r0;
                        if (x >= LW || y >= LH) continue;
                        const int su = f.u0 + u, sv = f.v0 + v;
                        for (int l = 0; l < LD; l++)
                            twant[((size_t)l * LH + y) * LW + x] = (su < ZW && sv < ZH && present_at(sv, su)) ? val(l, sv, su) : 0;
                    }
            }
            write_atomic(join_path(tdir, "region.json"), "{\"stack\": \"window\", \"zarr\": \"" + zesc + "\", \"fragments\": [" + tj + "]}");
            Stack ts;
            tok = ts.open_pack(tdir, scratch, LD, LH, LW, err) && ts.windowed();
            for (int l = 0; tok && l < LD; l++) {
                tok = ts.read_rows(l, 0, LH, rows.data()) && std::memcmp(rows.data(), twant.data() + (size_t)l * LH * LW, rows.size()) == 0;
                tok = tok && ts.read_rows(l, 7, 21, rows.data()) &&
                      std::memcmp(rows.data(), twant.data() + ((size_t)l * LH + 7) * LW, (size_t)21 * LW) == 0;
            }
            std::vector<uint8_t> tcol((size_t)LD * cxs.size());
            tok = tok && ts.read_column(cxs.data(), cys.data(), (int)cxs.size(), tcol.data());
            for (size_t i = 0; tok && i < cxs.size(); i++)
                for (int l = 0; tok && l < LD; l++) tok = tcol[(size_t)l * cxs.size() + i] == twant[((size_t)l * LH + cys[i]) * LW + cxs[i]];
            LayerZarr tlz;
            std::vector<uint8_t> tlzo(tcol.size());
            tok = tok && tlz.open(tdir, scratch, LD, err) && tlz.read_pixels(cxs.data(), cys.data(), (int)cxs.size(), tlzo.data()) && tlzo == tcol;
            if (!tok) { std::fprintf(stderr, "  view: turned fragments (%s)\n", err.c_str()); fails++; }
            {   /* a crop across the turned fragments (2026-11-05): every turn clipped by the rect */
                Stack tc;
                const int a0 = 21, b0 = 3, a1 = 118, b1 = 52, cw = a1 - a0, chh = b1 - b0;
                bool cok = tc.open_pack(tdir, scratch, LD, LH, LW, err) && tc.crop(a0, b0, a1, b1);
                std::vector<uint8_t> part((size_t)chh * cw);
                for (int l = 0; cok && l < LD; l++) {
                    cok = tc.read_rows(l, 0, chh, part.data());
                    for (int y = 0; cok && y < chh; y++)
                        cok = std::memcmp(&part[(size_t)y * cw], twant.data() + ((size_t)l * LH + b0 + y) * LW + a0, (size_t)cw) == 0;
                }
                if (!cok) { std::fprintf(stderr, "  view: a crop across turned fragments (%s)\n", err.c_str()); fails++; }
            }
            write_atomic(join_path(tdir, "region.json"), "{\"stack\": \"window\", \"zarr\": \"" + zesc +
                                                         "\", \"fragments\": [{\"crop\": [0, 0, 60, 40], \"source\": [100, 10, 160, 50], \"turn\": {\"rot\": 90}}]}");
            Stack wrong;
            if (wrong.open_pack(tdir, scratch, LD, LH, LW, err) || err.find("turned size") == std::string::npos) {
                std::fprintf(stderr, "  view: a crop of the unturned size was not refused (%s)\n", err.c_str());
                fails++;
            }
        }
        std::string pdir = join_path(scratch, "plain_region");
        make_dirs(pdir);
        write_atomic(join_path(pdir, "region.json"), "{\"zarr\": \"" + zesc + "\"}");
        write_atomic(join_path(pdir, "stack.npy"), npy);
        Stack ps;
        if (!ps.open_pack(pdir, scratch, D, H, W, err) || ps.windowed()) { std::fprintf(stderr, "  view: plain pack (%s)\n", err.c_str()); fails++; }
        LayerZarr lz;                                     /* cross-sections: the same pixels, overlaps included */
        std::vector<uint8_t> lzo(col.size());
        if (!lz.open(rdir, scratch, LD, err) || !lz.read_pixels(cxs.data(), cys.data(), (int)cxs.size(), lzo.data()) || lzo != col) {
            std::fprintf(stderr, "  view: layer zarr over overlapping fragments (%s)\n", err.c_str());
            fails++;
        }
        const std::string bad_path = storage ? shard_path(0, 1 / sc) : join_path(zdir, "0.0.1");
        const std::string bad_key = storage ? "c/0/0/" + std::to_string(1 / sc) : "0.0.1";
        write_atomic(bad_path, "short");  /* an unreadable chunk: the read fails and names the file */
        Stack bad;
        if (!bad.open_pack(rdir, scratch, LD, LH, LW, err) || bad.read_rows(0, 0, LH, rows.data()) ||
            bad.error().find(bad_key) == std::string::npos) {
            std::fprintf(stderr, "  view: an unreadable chunk was not reported (%s)\n", bad.error().c_str());
            fails++;
        }
        LayerZarr bad_cross_section;
        if (!bad_cross_section.open(rdir, scratch, LD, err) ||
            bad_cross_section.read_pixels(cxs.data(), cys.data(), (int)cxs.size(), lzo.data())) {
            std::fprintf(stderr, "  view: corrupt cross-section chunk was not refused\n");
            fails++;
        }
        write_atomic(join_path(rdir, "region.json"), "{\"stack\": \"window\", \"zarr\": \"" + zesc +   /* another volume */
                                                     "\", \"fragments\": [{\"crop\": [0, 0, 60, 40], \"source\": [380, 10, 440, 50]}]}");
        Stack far;
        if (far.open_pack(rdir, scratch, LD, LH, LW, err) || err.find("outside the sheet volume") == std::string::npos) {
            std::fprintf(stderr, "  view: a fragment outside the volume was not refused (%s)\n", err.c_str());
            fails++;
        }
    }
    std::fprintf(stderr, "  ann_view selftest: %s %s\n", fails ? "FAIL" : "ok", fails ? err.c_str() : "");
    return fails;
}

}  // namespace ann
