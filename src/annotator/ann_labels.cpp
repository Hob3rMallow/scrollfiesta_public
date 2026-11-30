#include "ann_labels.h"

#include "ann_io.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <thread>

namespace ann {

using orch::Json;

static const char *const kNames[LAB_COUNT] = {"", "ink", "notink", "unsure", "letter"};
static const size_t kUndoDepth = 200;

static int class_of(const std::string &name)
{
    for (int c = 1; c < LAB_COUNT; c++) if (name == kNames[c]) return c;
    return 0;
}

static double now_s()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

/* ---- runs ---------------------------------------------------------------------- */

void segment_runs(float fx0, float fy0, float fx1, float fy1, float fr, int w, int h, std::vector<Run> &out)
{
    double x0 = fx0, y0 = fy0, x1 = fx1, y1 = fy1, r = std::max(0.5f, fr);
    double dx = x1 - x0, dy = y1 - y0, L2 = dx * dx + dy * dy, L = std::sqrt(L2);
    int ya = (int)std::floor(std::min(y0, y1) - r - 0.5), yb = (int)std::ceil(std::max(y0, y1) + r);
    ya = std::max(ya, 0);
    yb = std::min(yb, h - 1);
    for (int y = ya; y <= yb; y++) {
        double cy = y + 0.5, lo = 1e300, hi = -1e300;
        auto disk = [&](double px, double py) {
            double d = cy - py;
            if (std::fabs(d) > r) return;
            double half = std::sqrt(r * r - d * d);
            lo = std::min(lo, px - half);
            hi = std::max(hi, px + half);
        };
        disk(x0, y0);
        disk(x1, y1);
        if (L > 1e-9) {                                   /* the swept band: 0 <= u <= 1 and |v| <= r, both linear in x */
            double a = -1e300, b = 1e300;
            auto bound = [&](double coef, double c, double low, double high) {   /* low <= coef * x + c <= high */
                if (std::fabs(coef) < 1e-12) { if (c < low || c > high) { a = 1; b = 0; } return; }
                double p = (low - c) / coef, q = (high - c) / coef;
                if (p > q) std::swap(p, q);
                a = std::max(a, p);
                b = std::min(b, q);
            };
            bound(dx / L2, (-x0 * dx + (cy - y0) * dy) / L2, 0.0, 1.0);
            bound(dy / L, (-x0 * dy - (cy - y0) * dx) / L, -r, r);
            if (a <= b) { lo = std::min(lo, a); hi = std::max(hi, b); }
        }
        if (lo > hi) continue;
        int xa = (int)std::ceil(lo - 0.5), xb = (int)std::floor(hi - 0.5);
        xa = std::max(xa, 0);
        xb = std::min(xb, w - 1);
        if (xa <= xb) out.push_back(Run{y, xa, xb});
    }
}

void normalize_runs(std::vector<Run> &runs)
{
    std::sort(runs.begin(), runs.end(), [](const Run &a, const Run &b) { return a.y != b.y ? a.y < b.y : a.x0 < b.x0; });
    size_t k = 0;
    for (size_t i = 0; i < runs.size(); i++) {
        if (k && runs[k - 1].y == runs[i].y && runs[i].x0 <= runs[k - 1].x1 + 1) runs[k - 1].x1 = std::max(runs[k - 1].x1, runs[i].x1);
        else runs[k++] = runs[i];
    }
    runs.resize(k);
}

void runs_through_turns(std::vector<Run> &runs, const std::vector<Turn> &turns)
{
    if (turns.empty()) { normalize_runs(runs); return; }
    std::vector<Run> out;
    out.reserve(runs.size() + 8);
    for (const Run &r : runs) {
        int x = r.x0;
        while (x <= r.x1) {
            const Turn *in = nullptr;
            int next_edge = r.x1 + 1;                     /* where this piece of the run stops */
            for (const Turn &t : turns) {
                if (r.y < t.y0 || r.y >= t.y1) continue;
                if (x >= t.x0 && x < t.x1) { in = &t; next_edge = std::min(next_edge, t.x1); }
                else if (t.x0 > x) next_edge = std::min(next_edge, t.x0);
            }
            int end = std::min(r.x1, next_edge - 1);
            if (!in) out.push_back(Run{r.y, x, end});
            else {
                int y = r.y, a = x, b = end;
                if (in->t == TURN_FLIP_LR || in->t == TURN_ROT180) { a = in->x0 + in->x1 - 1 - end; b = in->x0 + in->x1 - 1 - x; }
                if (in->t == TURN_FLIP_UD || in->t == TURN_ROT180) y = in->y0 + in->y1 - 1 - r.y;
                out.push_back(Run{y, a, b});
            }
            x = end + 1;
        }
    }
    runs.swap(out);
    normalize_runs(runs);
}

Box runs_box(const std::vector<Run> &runs)
{
    Box b;
    if (runs.empty()) return b;
    b.x0 = b.y0 = 1 << 30;
    b.x1 = b.y1 = -1;
    for (const Run &r : runs) {
        b.x0 = std::min(b.x0, r.x0); b.x1 = std::max(b.x1, r.x1 + 1);
        b.y0 = std::min(b.y0, r.y); b.y1 = std::max(b.y1, r.y + 1);
    }
    return b;
}

size_t runs_pixels(const std::vector<Run> &runs)
{
    size_t n = 0;
    for (const Run &r : runs) n += (size_t)(r.x1 - r.x0 + 1);
    return n;
}

bool pts_to_runs(const Json &pts, int w, int h, std::vector<Run> &out)
{
    out.clear();
    if (pts.type != Json::Array || pts.a.size() % 2) return false;
    for (size_t i = 0; i + 1 < pts.a.size(); i += 2) {
        const Json &p = pts.a[i], &q = pts.a[i + 1];
        if (p.a.size() != 2 || q.a.size() != 2) return false;
        long long a = std::llround(p.a[0].n), y = std::llround(p.a[1].n), e = std::llround(q.a[0].n), y2 = std::llround(q.a[1].n);
        if (y != y2 || e < a) return false;               /* the explorer's rule: one row, left to right */
        a = std::max(0LL, a);
        e = std::min((long long)w - 1, e);
        if (y >= 0 && y < h && e >= a) out.push_back(Run{(int)y, (int)a, (int)e});
    }
    return true;
}

/* ---- labels -------------------------------------------------------------------- */

static std::atomic<int> g_test_write_delay_ms{0};

void labels_set_test_write_delay(int ms) { g_test_write_delay_ms = std::max(0, ms); }

static void test_delay()
{
    int ms = g_test_write_delay_ms.load();
    if (ms > 0) sleep_ms(ms);
}

Labels::~Labels() { close(); }

std::string Labels::path(const char *suffix) const { return join_path(dir_, stem_ + suffix); }

const char *Labels::cname(int c) const
{
    if (layer_ == LAYER_BAD) return c == 1 ? "bad" : "";
    return c >= 1 && c < LAB_COUNT ? kNames[c] : "";
}

int Labels::class_code(const std::string &name) const
{
    if (layer_ == LAYER_BAD) return name == "bad" ? 1 : 0;
    return class_of(name);
}

std::string Labels::mask_name(const std::string &stem, int c) const
{
    return layer_ == LAYER_BAD ? stem + ".png" : stem + "_" + kNames[c] + ".png";
}

static std::vector<std::string> split_lines(const std::string &text)
{
    std::vector<std::string> out;
    size_t at = 0;
    while (at < text.size()) {
        size_t nl = text.find('\n', at);
        if (nl == std::string::npos) nl = text.size();
        std::string line = text.substr(at, nl - at);
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
        if (!line.empty()) out.push_back(line);
        at = nl + 1;
    }
    return out;
}

static std::vector<std::string> log_lines(const std::string &path)
{
    std::string text;
    if (!read_file(path, text)) return {};
    return split_lines(text);
}

/* the line of a log whose "t" is t, searched from the newest; lines.size() when there is none */
static size_t find_line(const std::vector<std::string> &lines, const std::string &t)
{
    for (size_t i = lines.size(); i-- > 0;) {
        if (lines[i].find(t) == std::string::npos) continue;
        Json rec;
        if (!orch::json_parse(lines[i], rec) && rec.str("t") == t) return i;
    }
    return lines.size();
}

/* a mask decoded row by row into one bit per pixel; the three are merged in class order afterwards */
struct BitPlane { std::vector<uint8_t> bits; int want_w = 0, want_h = 0, w = 0, h = 0; };

static bool plane_header(void *ctx, int w, int h)
{
    BitPlane *b = (BitPlane *)ctx;
    b->w = w;
    b->h = h;
    if (w != b->want_w || h != b->want_h) return false;
    b->bits.assign(((size_t)w * h + 7) / 8, 0);
    return true;
}

static void plane_row(void *ctx, int y, const uint8_t *px)
{
    BitPlane *b = (BitPlane *)ctx;
    size_t base = (size_t)y * b->w;
    for (int x = 0; x < b->w; x++)
        if (px[x]) { size_t i = base + (size_t)x; b->bits[i >> 3] |= (uint8_t)(1u << (i & 7)); }
}

bool Labels::open(const std::string &label_dir, const std::string &region, int w, int h, std::string &err, int layer)
{
    close();
    closing_ = false;
    elsewhere_ = false;
    dir_ = label_dir;
    region_ = region;
    layer_ = layer;
    stem_ = layer == LAYER_BAD ? region + "_bad" : region;
    size_t n = (size_t)w * h;
    BitPlane planes[LAB_COUNT];
    std::string errs[LAB_COUNT];
    bool present[LAB_COUNT] = {}, ok[LAB_COUNT];
    std::fill(std::begin(ok), std::end(ok), true);
    std::vector<std::thread> pool;
    for (int c = 1; c <= nclass(); c++) {
        std::string p = join_path(dir_, mask_name(stem_, c));
        present[c] = file_exists(p);
        planes[c].want_w = w;
        planes[c].want_h = h;
        if (present[c]) pool.emplace_back([&, c, p] { ok[c] = png_read_gray8_rows(p, plane_header, plane_row, &planes[c], errs[c]); });
    }
    for (auto &t : pool) t.join();
    std::vector<uint8_t> codes(n, 0);
    for (int c = 1; c <= nclass(); c++) {                 /* exclusive on disk; a later class wins a conflict */
        if (!present[c]) continue;
        if (!ok[c]) {
            bool size = planes[c].w > 0 && (planes[c].w != w || planes[c].h != h);
            err = mask_name(stem_, c) + ": " + (size ? std::to_string(planes[c].w) + " x " + std::to_string(planes[c].h) +
                  " is not the region's " + std::to_string(w) + " x " + std::to_string(h) : errs[c]);
            dir_.clear();
            region_.clear();
            return false;
        }
        const std::vector<uint8_t> &b = planes[c].bits;
        for (size_t k = 0; k < b.size(); k++) {
            if (!b[k]) continue;
            for (unsigned bit = 0; bit < 8; bit++) {
                size_t i = (k << 3) + bit;
                if ((b[k] >> bit) & 1u && i < n) codes[i] = (uint8_t)c;
            }
        }
        planes[c].bits = std::vector<uint8_t>();
    }
    std::vector<std::string> log = log_lines(path("_edits.jsonl")), journal = log_lines(path("_annotator_undo.jsonl"));
    /* 2026-10-09 (vesuvius-c-1f: fix2 line10's masks, saved 05:56Z, lacked eleven strokes of 05:52Z that its log holds;
     * the trainer replays the log, the screen showed the masks): the masks are a cache of the log. A log of exact-run
     * strokes only (this app's, label_port.py's, closeup_splice.py's erases) is replayed at open; where the masks
     * disagree with it the replay is taken and the masks are rewritten. A log holding brush strokes of the old explorer
     * (Pillow footprints) keeps the masks as they are. */
    masks_rebuilt_px_ = 0;
    if (!log.empty()) {
        std::vector<uint8_t> rep;
        std::string why;
        if (replay_log(log, w, h, rep, why)) {
            size_t differ = 0;
            for (size_t i = 0; i < n; i++) differ += rep[i] != codes[i];
            if (differ) {
                codes.swap(rep);
                masks_rebuilt_px_ = differ;
            }
        }
    }
    size_t cnt[LAB_COUNT] = {};
    for (uint8_t c : codes) cnt[c]++;
    uint64_t mt = 0, sz = 0;
    file_stamp(path("_edits.jsonl"), mt, sz);
    {
        std::lock_guard<std::mutex> lk(mu_);
        codes_.swap(codes);
        h_ = h;
        for (int i = 0; i < LAB_COUNT; i++) counts_[i] = cnt[i];
        undo_.clear();
        redo_.clear();
        log_.swap(log);
        journal_.swap(journal);
        dirty_ = masks_rebuilt_px_ > 0;                  /* rebuilt from the log: the masks follow on the writer */
        last_change_ = 0;
        pending_log_.clear();
        pending_undo_.clear();
        own_mtime_ = mt;
        own_size_ = sz;
        dir_made_ = false;
        w_ = w;                                           /* last: is_open() means all of the above is in place */
    }
    writer_.start();
    if (masks_rebuilt_px_) request_flush();
    return true;
}

bool Labels::replay_log(const std::vector<std::string> &log, int w, int h, std::vector<uint8_t> &codes,
                        std::string &why) const
{
    codes.assign((size_t)w * h, 0);
    for (const std::string &line : log) {
        Json rec;
        if (orch::json_parse(line, rec)) { why = "a stroke log line does not parse"; return false; }
        const Json *pts = rec.get("pts");
        if (!pts) continue;
        if (rec.num("radius") > 0) { why = "brush strokes of the old explorer"; return false; }
        std::vector<Run> runs;
        if (!pts_to_runs(*pts, w, h, runs)) { why = "a stroke's runs do not decode"; return false; }
        uint8_t code = rec.flag("erase") ? 0 : (uint8_t)class_code(rec.str("cls"));
        for (const Run &r : runs) {
            if (r.y < 0 || r.y >= h) continue;
            for (int x = std::max(0, r.x0); x <= std::min(r.x1, w - 1); x++) codes[(size_t)r.y * w + x] = code;
        }
    }
    return true;
}

void Labels::close()
{
    closing_ = true;
    if (w_ > 0) request_flush();
    writer_.stop();                                       /* every queued write, then the masks */
    if (w_ > 0 && !pending_log_.empty()) {                /* the log stayed held to the end: one last try, then a side file */
        if (!append_file(path("_edits.jsonl"), pending_log_)) append_file(path(("_edits_unsaved_" + utc_compact() + ".jsonl").c_str()), pending_log_);
        pending_log_.clear();
    }
    std::lock_guard<std::mutex> lk(mu_);
    codes_ = std::vector<uint8_t>();
    snap_ = std::vector<uint8_t>();
    w_ = 0;
    h_ = 0;
    undo_.clear();
    redo_.clear();
    log_.clear();
    journal_.clear();
    dirty_ = false;
}

void Labels::apply(const std::vector<Run> &runs, int code, std::vector<uint8_t> *prev)
{
    if (prev) prev->reserve(prev->size() + runs_pixels(runs));
    long long d[LAB_COUNT] = {};
    int w = w_;
    for (const Run &r : runs) {
        uint8_t *row = &codes_[(size_t)r.y * w];
        for (int x = r.x0; x <= r.x1; x++) {
            uint8_t old = row[x];
            if (prev) prev->push_back(old);
            if (old != code) { d[old]--; d[code]++; row[x] = (uint8_t)code; }
        }
    }
    for (int i = 0; i < LAB_COUNT; i++) if (d[i]) count_add(i, d[i]);
}

void Labels::restore(const std::vector<Run> &runs, const std::vector<uint8_t> &prev)
{
    long long d[LAB_COUNT] = {};
    int w = w_;
    size_t k = 0;
    for (const Run &r : runs) {
        uint8_t *row = &codes_[(size_t)r.y * w];
        for (int x = r.x0; x <= r.x1 && k < prev.size(); x++, k++) {
            uint8_t want = prev[k];
            if (row[x] != want) { d[row[x]]--; d[want]++; row[x] = want; }
        }
    }
    for (int i = 0; i < LAB_COUNT; i++) if (d[i]) count_add(i, d[i]);
}

bool Labels::commit(std::vector<Run> &runs, int cls, bool erase, const Json &view, std::string &err)
{
    return commit_impl(runs, cls, erase, view, false, err);
}

bool Labels::commit_impl(std::vector<Run> &runs, int cls, bool erase, const Json &view, bool keep_redo, std::string &err)
{
    if (!is_open()) { err = "no region open"; return false; }
    int w = w_;
    normalize_runs(runs);
    std::vector<Run> clipped;
    for (const Run &r : runs) {
        if (r.y < 0 || r.y >= h_) continue;
        Run c{r.y, std::max(0, r.x0), std::min(w - 1, r.x1)};
        if (c.x0 <= c.x1) clipped.push_back(c);
    }
    runs.swap(clipped);
    if (runs.empty()) return true;
    if (!erase && (cls < 1 || cls > nclass())) { err = "no label class"; return false; }
    Stroke s;
    s.t = utc_iso();
    s.runs = runs;
    {
        std::lock_guard<std::mutex> lk(mu_);
        apply(runs, erase ? 0 : cls, &s.prev);
        dirty_ = true;
        last_change_ = now_s();
    }
    Json rec = Json::object(), pts = Json::array();
    for (const Run &r : runs) {
        Json a = Json::array(), b = Json::array();
        a.push(Json::number(r.x0)); a.push(Json::number(r.y));
        b.push(Json::number(r.x1)); b.push(Json::number(r.y));
        pts.push(a);
        pts.push(b);
    }
    rec.set("t", Json::string(s.t));
    rec.set("cls", Json::string(erase ? (layer_ == LAYER_BAD ? "bad" : "ink") : cname(cls)));
    rec.set("erase", Json::boolean(erase));
    rec.set("radius", Json::number(0));
    rec.set("pts", pts);
    rec.set("view", view.type == Json::Object ? view : Json::object());
    /* the journal: the classes the stroke covered, as runs of one class */
    Json j = Json::object(), prev = Json::array();
    size_t k = 0;
    for (const Run &r : runs) {
        int x = r.x0;
        while (x <= r.x1) {
            uint8_t c = s.prev[k];
            int e = x;
            while (e + 1 <= r.x1 && s.prev[k + (size_t)(e + 1 - x)] == c) e++;
            Json seg = Json::array();
            seg.push(Json::number(r.y)); seg.push(Json::number(x)); seg.push(Json::number(e)); seg.push(Json::number(c));
            prev.push(seg);
            k += (size_t)(e - x + 1);
            x = e + 1;
        }
    }
    j.set("t", Json::string(s.t));
    j.set("prev", prev);
    std::string line = rec.dump(), jline = j.dump();
    log_.push_back(line);
    journal_.push_back(jline);
    writer_.post([this, line, jline] {
        test_delay();
        w_retry_pending();
        w_append_log(line + "\r\n");
        w_append("_annotator_undo.jsonl", jline + "\r\n");
    });
    undo_.push_back(std::move(s));
    if (undo_.size() > kUndoDepth) undo_.erase(undo_.begin());
    if (!keep_redo) redo_.clear();
    return true;
}

bool Labels::journal_find(const std::string &t, Stroke &out) const
{
    size_t i = find_line(journal_, t);
    if (i == journal_.size()) return false;
    Json j;
    if (orch::json_parse(journal_[i], j)) return false;
    const Json *prev = j.get("prev");
    if (!prev) return false;
    int w = w_;
    out = Stroke();
    out.t = t;
    for (const Json &seg : prev->a) {
        if (seg.a.size() != 4) return false;
        Run r{(int)seg.a[0].n, (int)seg.a[1].n, (int)seg.a[2].n};
        if (r.y < 0 || r.y >= h_ || r.x0 < 0 || r.x1 >= w || r.x1 < r.x0) return false;
        out.runs.push_back(r);
        out.prev.insert(out.prev.end(), (size_t)(r.x1 - r.x0 + 1), (uint8_t)seg.a[3].n);
    }
    return true;
}

bool Labels::replay_radius0(size_t n_lines, const std::vector<Run> &foot, std::vector<uint8_t> &before, std::string &why) const
{
    Box b = runs_box(foot);
    int bw = b.x1 - b.x0, bh = b.y1 - b.y0;
    std::vector<int32_t> pos((size_t)bw * bh, -1);
    int32_t k = 0;
    for (const Run &r : foot) for (int x = r.x0; x <= r.x1; x++) pos[(size_t)(r.y - b.y0) * bw + (x - b.x0)] = k++;
    before.assign((size_t)k, 0);
    for (size_t li = 0; li < n_lines && li < log_.size(); li++) {
        Json rec;
        if (orch::json_parse(log_[li], rec)) { why = "the stroke log has a line that does not parse"; return false; }
        const Json *pts = rec.get("pts");
        double radius = rec.num("radius");
        if (!pts) continue;
        if (radius > 0) {                                 /* a brush stroke of the old explorer: does it reach here? */
            double x0 = 1e300, y0 = 1e300, x1 = -1e300, y1 = -1e300;
            for (const Json &p : pts->a) if (p.a.size() == 2) {
                x0 = std::min(x0, p.a[0].n); x1 = std::max(x1, p.a[0].n); y0 = std::min(y0, p.a[1].n); y1 = std::max(y1, p.a[1].n);
            }
            double m = radius + 2;
            if (x1 + m >= b.x0 && x0 - m < b.x1 && y1 + m >= b.y0 && y0 - m < b.y1) {
                why = "an older brush stroke of the old explorer lies under this one: undo it there, or clear the line";
                return false;
            }
            continue;
        }
        std::vector<Run> runs;
        if (!pts_to_runs(*pts, w_, h_, runs)) continue;
        uint8_t code = rec.flag("erase") ? 0 : (uint8_t)class_code(rec.str("cls"));
        for (const Run &r : runs) {
            if (r.y < b.y0 || r.y >= b.y1) continue;
            for (int x = std::max(r.x0, b.x0); x <= std::min(r.x1, b.x1 - 1); x++) {
                int32_t p = pos[(size_t)(r.y - b.y0) * bw + (x - b.x0)];
                if (p >= 0) before[(size_t)p] = code;
            }
        }
    }
    return true;
}

bool Labels::undo(std::vector<Run> &changed, std::string &msg)
{
    changed.clear();
    if (!is_open()) { msg = "no region open"; return false; }
    if (elsewhere_) { msg = "this line's stroke log changed outside this app: reload the line, then undo"; return false; }
    if (log_.empty()) { msg = "nothing to undo on this line"; return false; }
    Json last;
    if (orch::json_parse(log_.back(), last)) { msg = "the stroke log's last line does not parse: not undone"; return false; }
    std::string t = last.str("t");
    Stroke s;
    bool session = !undo_.empty() && undo_.back().t == t;
    if (session) s = undo_.back();
    else if (!journal_find(t, s)) {
        if (last.num("radius") > 0) {
            msg = "this stroke was painted with the old explorer (brush radius " + std::to_string((int)last.num("radius")) +
                  "): undo it there, or clear the line";
            return false;
        }
        std::vector<Run> foot;
        if (!last.get("pts") || !pts_to_runs(*last.get("pts"), w_, h_, foot)) { msg = "the stroke's runs do not parse: not undone"; return false; }
        normalize_runs(foot);
        std::vector<uint8_t> before;
        if (!replay_radius0(log_.size() - 1, foot, before, msg)) return false;
        s.t = t;
        s.runs = foot;
        s.prev = before;
    }
    /* the masks must show the stroke where it painted, or they no longer match the log */
    uint8_t want = last.flag("erase") ? 0 : (uint8_t)class_code(last.str("cls"));
    int w = w_;
    for (const Run &r : s.runs)                           /* the UI thread is the only writer of the codes */
        for (int x = r.x0; x <= r.x1; x++)
            if (codes_[(size_t)r.y * w + x] != want) { msg = "the labels under this stroke no longer match the stroke log: not undone"; return false; }
    {
        std::lock_guard<std::mutex> lk(mu_);
        restore(s.runs, s.prev);
        dirty_ = true;
        last_change_ = now_s();
    }
    log_.pop_back();
    if (session) undo_.pop_back();
    else undo_.clear();                                   /* the session stack never reaches below an older stroke */
    Json done = last;
    done.set("undone", Json::string(utc_iso()));
    std::string dline = done.dump();
    writer_.post([this, t, dline] { w_undo(t, dline); });
    redo_.push_back(last);
    changed = s.runs;
    msg = std::string("undid the latest ") + (last.flag("erase") ? "erase" : last.str("cls")) + " stroke";
    return true;
}

bool Labels::redo(std::vector<Run> &changed, std::string &msg)
{
    changed.clear();
    if (redo_.empty()) { msg = "nothing to redo on this line"; return false; }
    Json rec = redo_.back();
    redo_.pop_back();
    std::vector<Run> runs;
    if (!rec.get("pts") || !pts_to_runs(*rec.get("pts"), w_, h_, runs)) { msg = "the stroke's runs do not parse"; return false; }
    Json view = rec.get("view") ? *rec.get("view") : Json::object();
    view.set("redo_of", Json::string(rec.str("t")));
    std::string err;
    if (!commit_impl(runs, class_code(rec.str("cls")), rec.flag("erase"), view, true, err)) { msg = err; redo_.push_back(rec); return false; }
    changed = runs;
    msg = std::string("redid the ") + (rec.flag("erase") ? "erase" : rec.str("cls")) + " stroke";
    return true;
}

bool Labels::clear(std::string &msg)
{
    if (!is_open()) { msg = "no region open"; return false; }
    std::string dest = join_path(join_path(dir_, "cleared"), region_ + "_" + utc_compact());
    bool had = !log_.empty();
    for (int c = 1; c < LAB_COUNT; c++) had = had || counts_[c];
    auto old = std::make_shared<std::vector<uint8_t>>();
    {
        std::lock_guard<std::mutex> lk(mu_);
        old->swap(codes_);
        codes_.assign(old->size(), 0);
        for (int i = 1; i < LAB_COUNT; i++) counts_[i] = 0;
        counts_[0] = codes_.size();
        dirty_ = false;
    }
    undo_.clear();
    redo_.clear();
    log_.clear();
    journal_.clear();
    writer_.post([this, dest, old] { w_clear(dest, old); });
    msg = had ? "cleared " + region_ + ": its labels are now in " + dest : region_ + " had no labels to clear";
    return true;
}

void Labels::counts(size_t out[LAB_COUNT]) const
{
    for (int i = 0; i < LAB_COUNT; i++) out[i] = counts_[i].load(std::memory_order_relaxed);
}

void Labels::request_flush()
{
    if (w_ <= 0 || !dirty_) return;
    bool expected = false;
    if (!flush_queued_.compare_exchange_strong(expected, true)) return;   /* one waiting at a time */
    writer_.post([this] { flush_queued_ = false; w_flush(); });
}

void Labels::after_writes(std::function<void()> f) { writer_.post(std::move(f)); }

void Labels::wait_writes() { writer_.wait_idle(); }

bool Labels::flush(std::string &err)
{
    request_flush();
    wait_writes();
    err = take_write_error();
    return err.empty();
}

void Labels::poll()
{
    if (w_ <= 0 || closing_ || elsewhere_ || writer_.backlog() > 0) return;
    writer_.post_if_alive([this] { w_check_elsewhere(); });
}

std::string Labels::take_write_error()
{
    std::lock_guard<std::mutex> lk(err_mu_);
    std::string e;
    e.swap(write_err_);
    return e;
}

/* ---- the writer thread ------------------------------------------------------------- */

struct MaskRows { const uint8_t *codes; int w; uint8_t cls; };

static void mask_row(void *ctx, int y, uint8_t *row)
{
    const MaskRows *m = (const MaskRows *)ctx;
    const uint8_t *c = m->codes + (size_t)y * m->w;
    for (int x = 0; x < m->w; x++) row[x] = c[x] == m->cls ? 255 : 0;
}

void Labels::w_error(const std::string &e)
{
    std::lock_guard<std::mutex> lk(err_mu_);
    write_err_ = e;
}

void Labels::w_note_own_write() { file_stamp(path("_edits.jsonl"), own_mtime_, own_size_); }

void Labels::w_retry_pending()
{
    if (!pending_log_.empty() && append_file(path("_edits.jsonl"), pending_log_)) {
        pending_log_.clear();
        w_note_own_write();
    }
    for (size_t i = 0; i < pending_undo_.size();) {
        if (w_remove_line(pending_undo_[i])) pending_undo_.erase(pending_undo_.begin() + (std::ptrdiff_t)i);
        else i++;
    }
}

void Labels::w_append_log(const std::string &text)
{
    pending_log_ += text;
    if (!dir_made_) { make_dirs(dir_); dir_made_ = true; }
    for (int attempt = 0; attempt < 6; attempt++) {
        if (append_file(path("_edits.jsonl"), pending_log_)) {
            pending_log_.clear();
            w_note_own_write();
            return;
        }
        sleep_ms((int)(100u << attempt));                 /* 0.1 .. 3.2 s: a retrain or a scanner holding the file */
    }
    size_t waiting = (size_t)std::count(pending_log_.begin(), pending_log_.end(), '\n');
    w_error("the stroke log " + path("_edits.jsonl") + " cannot be written (held open?): " + std::to_string(waiting) +
            " stroke(s) wait in memory and are written with the next stroke");
}

void Labels::w_append(const char *suffix, const std::string &text)
{
    if (!dir_made_) { make_dirs(dir_); dir_made_ = true; }
    for (int attempt = 0; attempt < 4; attempt++) {
        if (append_file(path(suffix), text)) return;
        sleep_ms((int)(100u << attempt));
    }
    w_error("could not append to " + path(suffix) + " (held open?)");
}

/* the line of time t taken off the stroke log (or off the appends still waiting in memory): true when done or
 * when there is no such line (reported), false when the file could not be rewritten (tried again later) */
bool Labels::w_remove_line(const std::string &t)
{
    std::string p = path("_edits.jsonl");
    std::vector<std::string> lines = log_lines(p);
    size_t at = find_line(lines, t);
    if (at == lines.size()) {
        std::vector<std::string> pend = split_lines(pending_log_);
        size_t pi = find_line(pend, t);
        if (pi == pend.size()) {
            elsewhere_ = true;
            w_error("the undone stroke " + t + " is no longer in " + p + " (changed outside this app?)");
            return true;
        }
        pend.erase(pend.begin() + (std::ptrdiff_t)pi);
        pending_log_.clear();
        for (const std::string &l : pend) pending_log_ += l + "\r\n";
        return true;
    }
    std::string text;
    for (size_t i = 0; i < lines.size(); i++) if (i != at) text += lines[i] + "\r\n";
    if (!write_atomic(p, text)) return false;
    w_note_own_write();
    return true;
}

void Labels::w_undo(const std::string &t, const std::string &done_line)
{
    test_delay();
    w_retry_pending();
    if (!w_remove_line(t)) {
        pending_undo_.push_back(t);
        w_error("the stroke log is held open by another program (a retrain reading it?): the undo is written when it is free");
    }
    w_append("_undone.jsonl", done_line + "\r\n");
}

bool Labels::w_write_masks(const uint8_t *codes, const std::string &dir, const std::string &stem)
{
    int w = w_, h = h_;
    bool ok[LAB_COUNT];
    std::fill(std::begin(ok), std::end(ok), true);
    std::vector<std::thread> pool;
    for (int c = 1; c <= nclass(); c++)
        pool.emplace_back([&, c] {
            MaskRows m{codes, w, (uint8_t)c};
            std::string png;
            ok[c] = png_encode_gray8_rows(w, h, 1, mask_row, &m, png) && write_atomic(join_path(dir, mask_name(stem, c)), png);
        });
    for (auto &t : pool) t.join();
    return std::all_of(std::begin(ok), std::end(ok), [](bool value) { return value; });
}

void Labels::w_flush()
{
    test_delay();
    w_retry_pending();
    int w = w_, h = h_;
    if (w <= 0 || !dirty_.exchange(false)) return;
    size_t n = (size_t)w * h;
    snap_.resize(n);
    int band = std::max(1, (int)((8u << 20) / (unsigned)w));   /* ~8 MB under the lock at a time */
    for (int y = 0; y < h; y += band) {
        int rows = std::min(band, h - y);
        std::lock_guard<std::mutex> lk(mu_);
        std::memcpy(&snap_[(size_t)y * w], &codes_[(size_t)y * w], (size_t)rows * w);
    }
    if (!dir_made_) { make_dirs(dir_); dir_made_ = true; }
    if (!w_write_masks(snap_.data(), dir_, stem_)) {
        dirty_ = true;                                    /* tried again at the next save */
        w_error("could not write the label masks of " + region_ + " (held open?): tried again at the next save");
    }
    snap_ = std::vector<uint8_t>();
}

void Labels::w_clear(const std::string &dest, const std::shared_ptr<std::vector<uint8_t>> &old)
{
    test_delay();
    std::string pend;
    pend.swap(pending_log_);                              /* strokes not on disk yet go with the rest */
    pending_undo_.clear();
    static const char *const lab_files[] = {"_ink.png", "_notink.png", "_unsure.png", "_letter.png", "_edits.jsonl", "_undone.jsonl",
                                            "_annotator_undo.jsonl"};
    static const char *const bad_files[] = {".png", "_edits.jsonl", "_undone.jsonl", "_annotator_undo.jsonl"};
    std::vector<const char *> files;
    if (layer_ == LAYER_BAD) files.assign(std::begin(bad_files), std::end(bad_files));
    else files.assign(std::begin(lab_files), std::end(lab_files));
    bool any = !pend.empty();
    for (const char *f : files) {
        std::string from = path(f);
        if (!file_exists(from)) continue;
        make_dirs(dest);
        any = true;
        if (!move_file(from, join_path(dest, stem_ + f))) w_error("could not move " + from + " to " + dest + " (held open?): it stayed");
    }
    if (!pend.empty()) append_file(join_path(dest, stem_ + "_edits.jsonl"), pend);
    bool labelled = false;
    for (uint8_t c : *old) if (c) { labelled = true; break; }
    if (labelled) {                                       /* masks of exactly what was cleared (the last save may be older) */
        make_dirs(dest);
        if (!w_write_masks(old->data(), dest, stem_)) w_error("could not write the cleared masks into " + dest);
    }
    (void)any;
    w_note_own_write();
}

void Labels::w_check_elsewhere()
{
    if (!pending_log_.empty() || !pending_undo_.empty()) return;   /* this app's own writes are still due */
    uint64_t mt = 0, sz = 0;
    file_stamp(path("_edits.jsonl"), mt, sz);
    if (mt != own_mtime_ || sz != own_size_) elsewhere_ = true;
}

/* ---- selftest ------------------------------------------------------------------ */

int labels_selftest(const std::string &scratch)
{
    int fails = 0;
    std::vector<Run> r;
    segment_runs(10.5f, 10.5f, 20.5f, 10.5f, 2.0f, 100, 100, r);
    fails += r.size() != 5 || r[0].y != 8 || r[4].y != 12 || r[2].x0 != 8 || r[2].x1 != 22;
    r.clear();
    segment_runs(5.5f, 5.5f, 5.5f, 5.5f, 0.6f, 100, 100, r);   /* a click: one pixel */
    fails += r.size() != 1 || r[0].x0 != 5 || r[0].x1 != 5 || r[0].y != 5;
    std::vector<Run> m{{3, 10, 12}, {3, 13, 15}, {2, 0, 1}, {3, 11, 20}};
    normalize_runs(m);
    fails += m.size() != 2 || m[0].y != 2 || m[1].x0 != 10 || m[1].x1 != 20;
    std::vector<Turn> turns{{10, 0, 20, 50, TURN_FLIP_LR, 1}};
    std::vector<Run> t{{4, 5, 14}};                       /* 5..9 outside, 10..14 inside -> 15..19 */
    runs_through_turns(t, turns);
    fails += t.size() != 2 || t[0].x0 != 5 || t[0].x1 != 9 || t[1].x0 != 15 || t[1].x1 != 19;
    if (fails) std::fprintf(stderr, "  labels: runs FAIL\n");
    int f0 = fails;

    std::string dir = join_path(scratch, "labels_test");
    make_dirs(dir);
    auto wipe = [&](const char *stem) {
        for (const char *f : {"_ink.png", "_notink.png", "_unsure.png", "_letter.png", "_edits.jsonl", "_undone.jsonl", "_annotator_undo.jsonl"})
            remove_file(join_path(dir, std::string(stem) + f));
    };
    wipe("R");
    Labels L;
    std::string err, msg;
    fails += !L.open(dir, "R", 64, 32, err) || L.undo_steps() != 0;
    Json view = Json::object();
    view.set("k", Json::number(0));
    view.set("f", Json::string("sheet"));
    std::vector<Run> s1{{5, 2, 9}, {6, 2, 9}};
    fails += !L.commit(s1, LAB_INK, false, view, err);
    std::vector<Run> s2{{6, 5, 12}};
    fails += !L.commit(s2, LAB_NOTINK, false, view, err);
    size_t c[LAB_COUNT];
    L.counts(c);
    fails += c[1] != 8 + 3 || c[2] != 8 || L.undo_steps() != 2;
    /* the log lines reach the file on the writer thread, and replay as the explorer reads them */
    L.wait_writes();
    std::vector<std::string> lines = log_lines(join_path(dir, "R_edits.jsonl"));
    Json rec;
    std::vector<Run> back;
    fails += lines.size() != 2 || orch::json_parse(lines[1], rec) || rec.num("radius") != 0 || rec.str("cls") != "notink" ||
             !pts_to_runs(*rec.get("pts"), 64, 32, back) || back.size() != 1 || back[0].x0 != 5 || back[0].x1 != 12;
    std::string raw;
    read_file(join_path(dir, "R_edits.jsonl"), raw);
    fails += raw.find("\r\n") == std::string::npos;
    std::vector<Run> ch;
    fails += !L.undo(ch, msg) || L.codes()[6 * 64 + 10] != 0 || L.codes()[6 * 64 + 6] != LAB_INK || L.undo_steps() != 1;
    fails += !L.redo(ch, msg) || L.codes()[6 * 64 + 10] != LAB_NOTINK || L.undo_steps() != 2;
    L.wait_writes();
    lines = log_lines(join_path(dir, "R_edits.jsonl"));
    fails += lines.size() != 2 || orch::json_parse(lines.back(), rec) || !rec.get("view") || rec.get("view")->str("redo_of").empty();
    fails += log_lines(join_path(dir, "R_undone.jsonl")).size() != 1;
    fails += !L.flush(err) || L.dirty();
    L.poll();
    L.wait_writes();
    fails += L.changed_elsewhere();                       /* only this app wrote */
    int f1 = fails;
    /* a new session: the journal undoes this app's last stroke; the masks reload the same */
    std::vector<uint8_t> before(L.codes(), L.codes() + 64 * 32);
    L.close();
    Labels M;
    fails += !M.open(dir, "R", 64, 32, err) || std::vector<uint8_t>(M.codes(), M.codes() + 64 * 32) != before || M.undo_steps() != 2;
    fails += !M.undo(ch, msg) || M.codes()[6 * 64 + 10] != 0 || M.codes()[6 * 64 + 6] != LAB_INK;
    M.wait_writes();
    fails += log_lines(join_path(dir, "R_edits.jsonl")).size() != 1;
    /* a stroke logged elsewhere: seen behind this app's writes; undo then refuses until the line is reloaded */
    append_file(join_path(dir, "R_edits.jsonl"),
                "{\"t\": \"2026-01-01T00:00:00+00:00\", \"cls\": \"unsure\", \"erase\": false, \"radius\": 0, \"pts\": [[2, 5], [4, 5]], \"view\": {}}\r\n");
    M.poll();
    M.wait_writes();
    fails += !M.changed_elsewhere() || M.undo(ch, msg) || msg.find("outside") == std::string::npos;
    /* clear: the files move to cleared/, with masks of exactly what was cleared */
    std::vector<uint8_t> cleared(M.codes(), M.codes() + 64 * 32);
    fails += !M.clear(msg) || M.undo_steps() != 0;
    M.counts(c);
    fails += c[0] != 64 * 32;
    M.wait_writes();
    fails += file_exists(join_path(dir, "R_edits.jsonl")) || file_exists(join_path(dir, "R_ink.png"));
    size_t at = msg.find(dir);
    std::string dest = at == std::string::npos ? "" : msg.substr(at);
    Gray8 ink;
    fails += dest.empty() || !png_read_gray8(join_path(dest, "R_ink.png"), ink, err) || ink.px.size() != cleared.size();
    for (size_t i = 0; i < ink.px.size() && i < cleared.size(); i++) fails += (ink.px[i] != 0) != (cleared[i] == LAB_INK) ? 1 : 0;
    fails += log_lines(join_path(dest, "R_edits.jsonl")).size() != 2;
    M.close();
    int f2 = fails;
    /* an old-explorer brush stroke as the latest line: refused */
    wipe("B");
    append_file(join_path(dir, "B_edits.jsonl"),
                "{\"t\": \"2026-01-02T00:00:00+00:00\", \"cls\": \"ink\", \"erase\": false, \"radius\": 6, \"pts\": [[30.5, 20.5]], \"view\": {}}\r\n");
    Labels B;
    fails += !B.open(dir, "B", 64, 32, err) || B.undo(ch, msg) || msg.find("old explorer") == std::string::npos;
    B.close();
    /* radius-0 strokes from elsewhere (label_port.py), masks in step: undo replays the older line under the newest */
    wipe("Q");
    std::vector<uint8_t> qink(64 * 32, 0), qnot(64 * 32, 0);
    qink[64 + 0] = qink[64 + 1] = 255;
    for (int x = 2; x <= 5; x++) qnot[64 + x] = 255;
    png_write_gray8(join_path(dir, "Q_ink.png"), qink.data(), 64, 32, err);
    png_write_gray8(join_path(dir, "Q_notink.png"), qnot.data(), 64, 32, err);
    append_file(join_path(dir, "Q_edits.jsonl"),
                "{\"t\": \"2026-01-03T00:00:00+00:00\", \"cls\": \"ink\", \"erase\": false, \"radius\": 0, \"pts\": [[0, 1], [3, 1]], \"view\": {}}\r\n"
                "{\"t\": \"2026-01-03T00:00:01+00:00\", \"cls\": \"notink\", \"erase\": false, \"radius\": 0, \"pts\": [[2, 1], [5, 1]], \"view\": {}}\r\n");
    Labels Q;
    fails += !Q.open(dir, "Q", 64, 32, err) || !Q.undo(ch, msg) || Q.codes()[64 + 3] != LAB_INK || Q.codes()[64 + 4] != 0 ||
             Q.codes()[64 + 1] != LAB_INK || Q.undo_steps() != 1;
    Q.wait_writes();
    fails += !file_exists(join_path(dir, "Q_undone.jsonl")) || log_lines(join_path(dir, "Q_edits.jsonl")).size() != 1;
    Q.close();
    int f3 = fails;
    /* a stalled disk: strokes and undo return at once while every write waits 400 ms; the log ends up complete */
    wipe("S");
    labels_set_test_write_delay(400);
    Labels S;
    fails += !S.open(dir, "S", 64, 32, err);
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 5; i++) {
        std::vector<Run> s{{i, 0, 10}};
        fails += !S.commit(s, LAB_INK, false, view, err);
    }
    fails += !S.undo(ch, msg);
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    fails += ms > 200 || S.write_backlog() == 0;
    S.wait_writes();
    labels_set_test_write_delay(0);
    fails += log_lines(join_path(dir, "S_edits.jsonl")).size() != 4 || log_lines(join_path(dir, "S_annotator_undo.jsonl")).size() != 5;
    S.close();
    fails += !file_exists(join_path(dir, "S_ink.png"));   /* close saved the masks */
    int f4 = fails;
    /* the "bad pixels" layer (2026-10-08): its own files beside the ink labels', one class "bad", erase, undo and a
     * restart; the ink labels of the same line untouched */
    {
        for (const char *f : {"_bad.png", "_bad_edits.jsonl", "_bad_undone.jsonl", "_bad_annotator_undo.jsonl"})
            remove_file(join_path(dir, std::string("R") + f));
        std::string ink_log_before = log_lines(join_path(dir, "R_edits.jsonl")).empty() ? "" : "x";
        size_t ink_lines = log_lines(join_path(dir, "R_edits.jsonl")).size();
        Labels B;
        fails += !B.open(dir, "R", 64, 32, err, LAYER_BAD) || B.layer() != LAYER_BAD || B.undo_steps() != 0;
        std::vector<Run> b1{{3, 4, 13}, {4, 4, 13}};
        fails += !B.commit(b1, 1, false, view, err);
        std::vector<Run> bx{{3, 0, 3}};
        fails += B.commit(bx, LAB_NOTINK, false, view, err);     /* the bad layer has one class */
        std::vector<Run> e1{{4, 10, 13}};
        fails += !B.commit(e1, 0, true, view, err);
        size_t bc[LAB_COUNT];
        B.counts(bc);
        fails += bc[1] != 10 + 6;
        B.wait_writes();
        std::vector<std::string> bl = log_lines(join_path(dir, "R_bad_edits.jsonl"));
        Json r0, r1;
        fails += bl.size() != 2 || orch::json_parse(bl[0], r0) || orch::json_parse(bl[1], r1) || r0.str("cls") != "bad" ||
                 r0.flag("erase") || r1.str("cls") != "bad" || !r1.flag("erase") || r0.num("radius") != 0;
        std::string fl;
        fails += !B.flush(fl);
        Gray8 g;
        std::string ge;
        fails += !png_read_gray8(join_path(dir, "R_bad.png"), g, ge) || g.w != 64 || g.h != 32 ||
                 g.px[(size_t)3 * 64 + 4] != 255 || g.px[(size_t)4 * 64 + 9] != 255 || g.px[(size_t)4 * 64 + 10] != 0 ||
                 g.px[(size_t)5 * 64 + 4] != 0;
        std::vector<Run> ch2;
        fails += !B.undo(ch2, msg);                               /* the erase undone: 4 px back */
        B.counts(bc);
        fails += bc[1] != 20;
        B.close();
        Labels B2;                                                /* a restart reads the mask back */
        fails += !B2.open(dir, "R", 64, 32, err, LAYER_BAD);
        B2.counts(bc);
        fails += bc[1] != 20 || B2.undo_steps() != 1;
        B2.close();
        fails += log_lines(join_path(dir, "R_edits.jsonl")).size() != ink_lines || file_exists(join_path(dir, "R_bad_ink.png"));
        (void)ink_log_before;
        if (fails != f4) std::fprintf(stderr, "  labels: bad layer FAIL (%s | %s)\n", err.c_str(), msg.c_str());
    }
    int f5 = fails;
    {   /* 2026-10-09: masks behind the log (fix2 line10) -- the log wins at open and the masks are rewritten */
        wipe("S");
        Labels S;
        fails += !S.open(dir, "S", 40, 20, err);
        Json v2 = Json::object();
        v2.set("f", Json::string("sheet"));
        std::vector<Run> a{{2, 3, 12}, {3, 3, 12}};
        std::vector<Run> b{{3, 8, 15}};
        fails += !S.commit(a, LAB_INK, false, v2, err) || !S.commit(b, LAB_NOTINK, false, v2, err);
        std::string fe;
        fails += !S.flush(fe);
        S.close();
        remove_file(join_path(dir, "S_ink.png"));                 /* the ink mask lost: 10 + 5 ink px behind the log */
        Labels S2;
        fails += !S2.open(dir, "S", 40, 20, err);
        size_t sc[LAB_COUNT];
        S2.counts(sc);
        fails += S2.masks_rebuilt_px() != 15 || sc[1] != 15 || sc[2] != 8;
        S2.close();                                                /* the rewrite done on close */
        Labels S3;
        fails += !S3.open(dir, "S", 40, 20, err) || S3.masks_rebuilt_px() != 0;
        S3.close();
        if (fails != f5) std::fprintf(stderr, "  labels: masks behind the log FAIL (%s)\n", err.c_str());
    }
    {   /* Old ink stays ink; letters survive overpainting, undo/redo, reopening and clear archives. */
        const int before = fails;
        const std::string letter_dir = join_path(scratch, "letter_labels");
        Labels letters;
        fails += !letters.open(letter_dir, "L", 32, 16, err);
        std::vector<Run> ink{{5, 2, 11}}, complete{{5, 7, 16}}, erase{{5, 10, 12}}, changed;
        fails += !letters.commit(ink, LAB_INK, false, view, err);
        fails += !letters.commit(complete, LAB_LETTER, false, view, err);
        size_t counts[LAB_COUNT] = {};
        letters.counts(counts);
        fails += counts[LAB_INK] != 5 || counts[LAB_LETTER] != 10;
        fails += !letters.commit(erase, LAB_INK, true, view, err);
        fails += !letters.undo(changed, msg) || letters.codes()[5 * 32 + 11] != LAB_LETTER;
        fails += !letters.redo(changed, msg) || letters.codes()[5 * 32 + 11] != LAB_NONE;
        fails += !letters.undo(changed, msg);
        letters.close();
        Labels reopened;
        fails += !reopened.open(letter_dir, "L", 32, 16, err);
        reopened.counts(counts);
        fails += counts[LAB_INK] != 5 || counts[LAB_LETTER] != 10;
        fails += !reopened.undo(changed, msg) || reopened.codes()[5 * 32 + 9] != LAB_INK;
        fails += !reopened.redo(changed, msg) || reopened.codes()[5 * 32 + 9] != LAB_LETTER;
        fails += !reopened.flush(err);
        Gray8 saved;
        fails += !png_read_gray8(join_path(letter_dir, "L_letter.png"), saved, err);
        if (saved.px.size() == 32 * 16) fails += saved.px[5 * 32 + 9] != 255 || saved.px[5 * 32 + 3] != 0;
        else fails++;
        fails += !reopened.clear(msg);
        reopened.wait_writes();
        reopened.counts(counts);
        fails += counts[LAB_INK] != 0 || counts[LAB_LETTER] != 0;
        reopened.close();
        if (fails != before) std::fprintf(stderr, "  letter labels FAIL (%s | %s)\n", err.c_str(), msg.c_str());
    }
    std::fprintf(stderr, "  ann_labels selftest: %s (runs %d, session %d, restart/elsewhere/clear %d, foreign %d, stalled disk %d, bad layer %d, replay/letters %d; 6 strokes in %.0f ms) %s\n",
                 fails ? "FAIL" : "ok", f0, f1 - f0, f2 - f1, f3 - f2, f4 - f3, f5 - f4, fails - f5, ms, fails ? (err + " | " + msg).c_str() : "");
    return fails;
}

}  // namespace ann
