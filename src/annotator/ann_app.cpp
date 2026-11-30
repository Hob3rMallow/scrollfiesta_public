#include "ann_app.h"
#include "ann_contrast.h"

#include "ann_candidates.h"
#include "ann_defects.h"
#include "ann_distort.h"
#include "ann_gpu.h"
#include "ann_frame.h"
#include "ann_poll.h"
#include "ann_io.h"
#include "ann_history.h"
#include "ann_labels.h"
#include "ann_level.h"
#include "ann_view.h"
#include "ann_workspace.h"
#include "ann_workflow.h"
#include "../orchestrator/orch_http.h"
#include "../orchestrator/orch_json.h"
#include "../orchestrator/orch_machine.h"

#include "ann_platform.h"

#include "imgui.h"
#include "imgui_internal.h"                               /* disabled-item state for offscreen UI checks */
#ifdef _WIN32
#include "imgui_impl_dx11.h"
#include "imgui_impl_win32.h"

#include <shellapi.h>
#include <dbghelp.h>
#include <psapi.h>
#else
#include "ann_glfw.h"                                     /* the window on Linux: GLFW + OpenGL 3.3 (the toolchain port) */
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <future>
#include <map>
#include <cctype>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <thread>
#include <tuple>

#ifdef _WIN32
extern IMGUI_IMPL_API LRESULT ImGui_ImplWin32_WndProcHandler(HWND hWnd, UINT msg, WPARAM wParam, LPARAM lParam);
#else
typedef void *HINSTANCE;                                  /* annotator_main's argument: unused off Windows */
/* the Win32 key codes key_action keeps as its action codes */
enum { VK_ESCAPE = 0x1B, VK_PRIOR = 0x21, VK_NEXT = 0x22 };
#endif

namespace ann {

using orch::Json;

static double now_s()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

/* %LOCALAPPDATA%\VesuviusAnnotator\annotator.log: every message the panel shows, with startup facts and timings.
 * Written by a logger thread (a WriteFile on the UI thread can stall for seconds); a crash writes directly. */
static void log_write(const std::string &line)
{
    static std::mutex mu;
    static std::string path;
    std::lock_guard<std::mutex> lk(mu);
    if (path.empty()) {
        std::string dir = app_data_dir("VesuviusAnnotator");
        make_dirs(dir);
        path = join_path(dir, "annotator.log");
        uint64_t mt = 0, sz = 0;
        if (file_stamp(path, mt, sz) && sz > (8u << 20)) move_file(path, path + ".old");
    }
    append_file(path, line);
}

static std::string log_stamp(const std::string &s)
{
#ifdef _WIN32
    return utc_iso().substr(0, 19) + " [" + std::to_string(GetCurrentProcessId()) + "] " + s + "\r\n";
#else
    return utc_iso().substr(0, 19) + " [" + std::to_string(getpid()) + "] " + s + "\r\n";
#endif
}

static TaskQueue &log_queue()
{
    static TaskQueue q;
    static std::once_flag once;
    std::call_once(once, [] { q.start(); });
    return q;
}

static void log_line(const std::string &s)
{
    std::string line = log_stamp(s);
    log_queue().post([line] { log_write(line); });
}

static void log_line_now(const std::string &s) { log_write(log_stamp(s)); }

static void log_shutdown() { log_queue().stop(); }       /* what is queued is written; later lines go directly */

static const char *const kFilters[] = {"sheet", "raw", "localnorm", "highpass", "fibre", "crackle"};
static const char *const kFilterNames[] = {"the TIFF view", "raw", "local contrast", "high-pass", "fibre", "crackle"};
static const char *const kModes[] = {"max", "min", "mean", "single", "grad"};
static const char *const kCmaps[] = {"ink over the faint CT", "ink only (page)"};   /* the ink display of record (11-02) */
#ifdef _WIN32
static const int kWakeMsg = WM_APP + 1;
static void wake_ui(HWND w) { PostMessageW(w, kWakeMsg, 0, 0); }
#else
static void wake_ui(NativeWindow) { glfw_wake(); }
#endif

/* ---- background work ------------------------------------------------------------- */

class Worker {
public:
    void start()
    {
        th_ = std::thread([this] {
            for (;;) {
                std::function<void()> f;
                {
                    std::unique_lock<std::mutex> lk(mu_);
                    cv_.wait(lk, [this] { return quit_ || !q_.empty(); });
                    if (quit_ && q_.empty()) return;
                    f = std::move(q_.front());
                    q_.pop_front();
                }
                f();
            }
        });
    }
    void post(std::function<void()> f)
    {
        { std::lock_guard<std::mutex> lk(mu_); q_.push_back(std::move(f)); }
        cv_.notify_one();
    }
    void stop()
    {
        { std::lock_guard<std::mutex> lk(mu_); quit_ = true; }
        cv_.notify_one();
        if (th_.joinable()) th_.join();
    }
private:
    std::thread th_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::function<void()>> q_;
    bool quit_ = false;
};

/* ---- label pyramid: 1 ink, 2 not ink, 4 unsure, 8 bad pixel, 16 suggested, 32 letter */

static inline uint8_t code_bits(uint8_t c) { return c == LAB_LETTER ? 32u : c ? (uint8_t)(1u << (c - 1)) : 0; }

struct LabelPyr {
    int w = 0, h = 0;
    std::vector<std::vector<uint8_t>> lv;
    int lw(int L) const { return (w + (1 << L) - 1) >> L; }
    int lh(int L) const { return (h + (1 << L) - 1) >> L; }
    /* codes: the ink labels (crop frame); bad: the bad-pixel layer's codes (crop frame, 1 = bad) or nullptr; sug: the
       distortion suggestion (crop frame, 1 = suggested) or nullptr */
    void row0(const uint8_t *codes, const uint8_t *bad, const uint8_t *sug, const std::vector<Turn> &turns, int y, int x0, int x1)
    {
        uint8_t *dst = &lv[0][(size_t)y * w];
        const uint8_t *src = codes + (size_t)y * w;
        const uint8_t *bs = bad ? bad + (size_t)y * w : nullptr;
        const uint8_t *ss = sug ? sug + (size_t)y * w : nullptr;
        for (int x = x0; x < x1; x++) dst[x] = (uint8_t)(code_bits(src[x]) | (bs && bs[x] ? 8u : 0u) | (ss && ss[x] ? 16u : 0u));
        for (const Turn &t : turns) {
            if (y < t.y0 || y >= t.y1 || t.x1 <= x0 || t.x0 >= x1) continue;
            int sy = (t.t == TURN_FLIP_UD || t.t == TURN_ROT180) ? t.y0 + t.y1 - 1 - y : y;
            bool lr = t.t == TURN_FLIP_LR || t.t == TURN_ROT180;
            const uint8_t *s = codes + (size_t)sy * w;
            const uint8_t *b2 = bad ? bad + (size_t)sy * w : nullptr;
            const uint8_t *s2 = sug ? sug + (size_t)sy * w : nullptr;
            for (int x = std::max(x0, t.x0); x < std::min(x1, t.x1); x++) {
                int sx = lr ? t.x0 + t.x1 - 1 - x : x;
                dst[x] = (uint8_t)(code_bits(s[sx]) | (b2 && b2[sx] ? 8u : 0u) | (s2 && s2[sx] ? 16u : 0u));
            }
        }
    }
    void mips(int x0, int y0, int x1, int y1)
    {
        for (int L = 1; L < (int)lv.size(); L++) {
            x0 >>= 1; y0 >>= 1; x1 = (x1 + 1) >> 1; y1 = (y1 + 1) >> 1;
            int W = lw(L), H = lh(L), Wp = lw(L - 1), Hp = lh(L - 1);
            x1 = std::min(x1, W); y1 = std::min(y1, H);
            const std::vector<uint8_t> &p = lv[(size_t)L - 1];
            std::vector<uint8_t> &c = lv[(size_t)L];
            for (int y = y0; y < y1; y++)
                for (int x = x0; x < x1; x++) {
                    int px = 2 * x, py = 2 * y;
                    uint8_t b = p[(size_t)py * Wp + px];
                    if (px + 1 < Wp) b |= p[(size_t)py * Wp + px + 1];
                    if (py + 1 < Hp) { b |= p[(size_t)(py + 1) * Wp + px]; if (px + 1 < Wp) b |= p[(size_t)(py + 1) * Wp + px + 1]; }
                    c[(size_t)y * W + x] = b;
                }
        }
    }
    void build(const uint8_t *codes, const uint8_t *bad, const uint8_t *sug, int W, int H, const std::vector<Turn> &turns)
    {
        w = W;
        h = H;
        lv.clear();
        int n = 1;
        for (int m = std::max(W, H); m > 1; m = (m + 1) >> 1) n++;
        for (int L = 0; L < n; L++) lv.emplace_back((size_t)lw(L) * lh(L), (uint8_t)0);
        for (int y = 0; y < H; y++) row0(codes, bad, sug, turns, y, 0, W);
        mips(0, 0, W, H);
    }
    void refresh(const uint8_t *codes, const uint8_t *bad, const uint8_t *sug, const std::vector<Turn> &turns, int x0, int y0, int x1, int y1)
    {
        x0 = std::max(0, x0); y0 = std::max(0, y0); x1 = std::min(w, x1); y1 = std::min(h, y1);
        if (x1 <= x0 || y1 <= y0) return;
        for (int y = y0; y < y1; y++) row0(codes, bad, sug, turns, y, x0, x1);
        mips(x0, y0, x1, y1);
    }
    /* sparse changes (a suggestion shown, dropped or accepted): level 0 under the runs, then each 256 px tile they touch
       through the mips (tiles align at every level); the tiles touched, for the upload */
    std::vector<Box> set_runs_tiled(const std::vector<Run> &runs, uint8_t mask, uint8_t bits)
    {
        std::vector<uint64_t> tiles;
        for (const Run &r : runs) {
            if (r.y < 0 || r.y >= h) continue;
            const int a = std::max(0, r.x0), b = std::min(w - 1, r.x1);
            if (a > b) continue;
            uint8_t *p = &lv[0][(size_t)r.y * w];
            for (int x = a; x <= b; x++) p[x] = (uint8_t)((p[x] & ~mask) | bits);
            for (int tx = a >> 8; tx <= b >> 8; tx++) tiles.push_back(((uint64_t)(uint32_t)(r.y >> 8) << 32) | (uint32_t)tx);
        }
        std::sort(tiles.begin(), tiles.end());
        tiles.erase(std::unique(tiles.begin(), tiles.end()), tiles.end());
        std::vector<Box> out;
        for (uint64_t t : tiles) {
            const int x0 = (int)(t & 0xffffffffu) << 8, y0 = (int)(t >> 32) << 8;
            out.push_back({x0, y0, std::min(w, x0 + 256), std::min(h, y0 + 256)});
            mips(out.back().x0, out.back().y0, out.back().x1, out.back().y1);
        }
        return out;
    }
    /* a live stroke: the bits under `mask` set to `bits` (a class stroke keeps the bad bit, a bad stroke the classes) */
    void set_runs(const std::vector<Run> &runs, uint8_t mask, uint8_t bits)
    {
        if (runs.empty()) return;
        for (const Run &r : runs)
            for (uint8_t *p = &lv[0][(size_t)r.y * w + r.x0], *e = &lv[0][(size_t)r.y * w + r.x1] + 1; p < e; p++)
                *p = (uint8_t)((*p & ~mask) | bits);
        Box b = runs_box(runs);
        mips(b.x0, b.y0, b.x1, b.y1);
    }
};

/* the display rows a range of crop rows lands on (turned pieces move rows) */
static std::vector<std::pair<int, int>> display_rows(const std::vector<Turn> &turns, int r0, int r1)
{
    std::vector<std::pair<int, int>> out{{r0, r1}};
    for (const Turn &t : turns) {
        if (t.t != TURN_FLIP_UD && t.t != TURN_ROT180) continue;
        int a = std::max(r0, t.y0), b = std::min(r1, t.y1);
        if (a < b) out.push_back({t.y0 + t.y1 - b, t.y0 + t.y1 - a});
    }
    return out;
}

/* row y of a crop-frame image as a display-frame layer shows it (turned pieces in place): img.w bytes */
static void turned_row(const Gray8 &img, const std::vector<Turn> &turns, int y, uint8_t *dst)
{
    std::memcpy(dst, &img.px[(size_t)y * img.w], (size_t)img.w);
    for (const Turn &t : turns) {
        if (y < t.y0 || y >= t.y1) continue;
        int sy = (t.t == TURN_FLIP_UD || t.t == TURN_ROT180) ? t.y0 + t.y1 - 1 - y : y;
        bool lr = t.t == TURN_FLIP_LR || t.t == TURN_ROT180;
        const uint8_t *s = &img.px[(size_t)sy * img.w];
        for (int x = t.x0; x < t.x1; x++) dst[x] = s[lr ? t.x0 + t.x1 - 1 - x : x];
    }
}

/* rows [y0, y1) of a crop-frame image to a display-frame layer */
static void upload_turned(Gpu &g, TileLayer &L, const Gray8 &img, const std::vector<Turn> &turns, int y0, int y1)
{
    y0 = std::max(0, y0);
    y1 = std::min(img.h, y1);
    std::vector<uint8_t> buf;
    for (int a = y0; a < y1; a += 256) {
        int b = std::min(y1, a + 256);
        buf.resize((size_t)(b - a) * img.w);
        for (int y = a; y < b; y++) turned_row(img, turns, y, &buf[(size_t)(y - a) * img.w]);
        L.upload_rows(g, buf.data(), a, b);
    }
}

/* ---- the ink map levelled (ann_level.h; key G) ---------------------------------------------------------------- */

/* the levelling field of a crop-frame ink map in its layer's display frame: every pixel, on the loader thread (a
   line-sized map: about a third of a second). Empty when the map has no sheet pixel. */
static std::shared_ptr<LevelField> level_of(const Gray8 &img, const std::vector<Turn> &turns, double voxel_um)
{
    auto f = std::make_shared<LevelField>();
    if (img.w > 0 && img.h > 0 && img.px.size() == (size_t)img.w * (size_t)img.h)
        level_field(img.w, img.h, [&img, &turns](int y, uint8_t *dst) { turned_row(img, turns, y, dst); }, voxel_um, *f);
    return f;
}

/* the field as the canvas's texture (the UI thread); no field, no texture: the map is then drawn as read */
static void level_upload(Gpu &g, FieldTexture &t, const LevelField *f)
{
    if (!f || !f->ready()) { t.release(); return; }
    const std::vector<uint16_t> tx = f->texels();
    t.set(g, tx.data(), f->w, f->h, (float)f->w * (float)f->step, (float)f->h * (float)f->step, LevelField::kRange);
}

/* ---- the overlay choice ('@ft' / '@base' follow the view depth, as in the explorer) ------------------------ */

static std::string depth_tag(int k)
{
    char b[16];
    std::snprintf(b, sizeof b, "_k%c%02d_", k < 0 ? '-' : '+', std::abs(k));
    return b;
}

/* the picker's words for the base model (2026-10-13, user: "make sure the annotator labels models as what they are --
 * I don't know if pherc0211 is g12k or tm3 when I select 'base model'"): the checkpoint that made THIS line's base map
 * (region.json, region_base_model), short in the picker's preview, whole in its list */
static std::string base_overlay_label(const std::string &model, bool has_map, bool whole)
{
    std::string name = !has_map ? std::string("no base map yet") : model.empty() ? std::string("checkpoint not recorded")
                     : whole ? model : base_model_short(model);
    return "@base: base model (" + name + ")";
}

static const MapItem *resolve_overlay(const std::vector<MapItem> &maps, const std::string &choice, int depth)
{
    if (choice.empty()) return nullptr;
    if (choice != "@ft" && choice != "@base") {
        for (const MapItem &m : maps) if (m.id == choice) return &m;
        return nullptr;
    }
    const MapItem *best = nullptr, *best_k0 = nullptr, *base = nullptr, *base_k0 = nullptr;
    int best_run = -1, best_run0 = -1;
    std::string tag = depth_tag(depth), tag0 = depth_tag(0);
    for (const MapItem &m : maps) {
        if (m.id.compare(0, 3, "ft:") != 0) continue;
        const std::string &s = m.id;
        bool at_k = s.find(tag) != std::string::npos, at_0 = s.find(tag0) != std::string::npos;
        if (s.find("_base_") != std::string::npos) {
            if (at_k) base = &m;
            if (at_0) base_k0 = &m;
            continue;
        }
        size_t r = s.find("ftall-r");
        if (r == std::string::npos) continue;
        int run = std::atoi(s.c_str() + r + 7);
        if (at_k && run > best_run) { best_run = run; best = &m; }
        if (at_0 && run > best_run0) { best_run0 = run; best_k0 = &m; }
    }
    if (choice == "@ft") {
        if (best) return best;
        if (best_k0) return best_k0;
    }
    if (base) return base;
    if (base_k0) return base_k0;
    // Exploration packs have a checked ink map, but no per-depth fine-tunes yet.
    for (const auto &m:maps) if (m.id=="map:ink") return &m;
    return nullptr;
}

/* ---- settings ------------------------------------------------------------------- */

struct Settings {
    std::string region;
    ViewSpec view;
    std::string overlay = "@ft";
    int cmap = 0;                                         /* black on white: 0 the ink over the faint CT, 1 ink only on the page */
    /* the map's look (the user, 2026-11-02 evening, of the black-on-white display: "I think you'd better make it a toggle.
     * (Keep the linearized probability-to-color map, though!)"): heat, the default (the hot colour map over the CT), or black
     * on white (the winners' display), both on the linear levels; key H toggles; each look keeps its own opacity */
    bool heat = true;
    bool level = false;                                   /* the map levelled (key G; ann_level.h) */
    float heat_opacity = 0.55f;                           /* the hot map's opacity since engine q */
    /* engine q (2026-10-09, user: "whatever contrast modes we are using in the ink audit, I like this *more* as default
     * settings than whatever we are doing in the annotator"): the ink audit's look -- the sheet's baked CT page (the
     * ViewSpec default), label opacity 0.7, brush 8.  The map's opacity is 1 since the ink display of record (2026-11-02,
     * the user: "Use *exactly* their threshold and also their display standards"): the winners' image exactly */
    float opacity = 1.0f;
    bool overlay_on = true;
    float gain = 1.0f, offset = 0.0f;
    float brush = 8.0f;
    float label_opacity = 0.7f;
    bool labels_on = true;
    bool aligned_lines = true;
    Json chart_rotations = Json::object();               /* personal reading orientation, keyed by workspace and chart */
    bool live_previews = true, pipeline_progress = true;
    int sidebar_tab = 1;
    std::string closeup_focus;
    int closeup_operation = 0;
    bool migrated = false;                                /* this load reset the view to the audit's look (once) */
    int cls = LAB_INK;
    int win_x = 80, win_y = 60, win_w = 1600, win_h = 1000;
    bool maximized = true;
    std::string gpu;                                      /* "" = the card that drives the monitor; else part of a card's name */

    static std::string path()
    {
        std::string dir = app_data_dir("VesuviusAnnotator");
        make_dirs(dir);
        return join_path(dir, "settings.json");
    }
    void load()
    {
        std::string text;
        Json j;
        if (!read_file(path(), text) || orch::json_parse(text, j)) return;
        region = j.str("region");
        view.k = (int)j.i64("k", 0);
        view.mode = j.str("mode", "max");
        view.w = (int)j.i64("w", 4);
        view.filter = j.str("filter", "sheet");
        view.contrast = j.str("contrast", "bake");
        view.clahe = j.flag("clahe", true);
        overlay = j.str("overlay", "@ft");
        cmap = (int)j.i64("cmap", 0);
        opacity = (float)j.num("opacity", 0.55);
        overlay_on = j.flag("overlay_on", true);
        gain = (float)j.num("gain", 1.0);
        offset = (float)j.num("offset", 0.0);
        brush = (float)j.num("brush", 8.0);
        label_opacity = (float)j.num("label_opacity", 0.7);
        labels_on = j.flag("labels_on", true);
        aligned_lines = j.flag("aligned_lines", true);
        if(const Json *turns=j.get("chart_rotations"))if(turns->type==Json::Object)chart_rotations=*turns;
        live_previews = j.flag("live_previews", true);
        pipeline_progress = j.flag("pipeline_progress", true);
        sidebar_tab=std::clamp((int)j.num("sidebar_tab",1),0,3);
        closeup_focus=j.str("closeup_focus");
        closeup_operation=std::clamp((int)j.num("closeup_operation",0),0,3);
        if (!j.flag("look_v2", false)) {                  /* a settings file from before engine q: the view and the map
                                                             go to the audit's look once; later choices persist */
            view = ViewSpec();
            overlay_on = true;
            opacity = 0.55f;
            migrated = true;
        }
        const float hot_opacity = opacity;                /* a settings file from before 11-02: the hot map's opacity */
        const bool before_record = j.str("ink_display") != "record_v1";
        if (before_record) {                              /* a settings file from before the ink display of record (11-02):
                                                             the map at full strength once, hot -> over the faint CT,
                                                             cyan / white -> ink only; later choices persist */
            opacity = 1.0f;
            cmap = cmap == 0 ? 0 : 1;
        }
        cmap = std::clamp(cmap, 0, 1);
        /* the look (11-02 evening): absent = heat, at the hot map's own opacity when the file still has it */
        heat = j.str("ink_look", "heat") != "black_on_white";
        level = j.flag("ink_level", false);               /* absent = the map as read */
        heat_opacity = std::clamp((float)j.num("heat_opacity", before_record ? hot_opacity : 0.55), 0.0f, 1.0f);
        cls = (int)j.i64("cls", LAB_INK);
        win_x = (int)j.i64("win_x", 80); win_y = (int)j.i64("win_y", 60);
        win_w = (int)j.i64("win_w", 1600); win_h = (int)j.i64("win_h", 1000);
        maximized = j.flag("maximized", true);
        gpu = j.str("gpu");
    }
    bool save() const
    {
        Json j = Json::object();
        j.set("region", Json::string(region));
        j.set("k", Json::number(view.k));
        j.set("mode", Json::string(view.mode));
        j.set("w", Json::number(view.w));
        j.set("filter", Json::string(view.filter));
        j.set("contrast", Json::string(view.contrast));
        j.set("clahe", Json::boolean(view.clahe));
        j.set("overlay", Json::string(overlay));
        j.set("cmap", Json::number(cmap));
        j.set("ink_display", Json::string("record_v1"));
        j.set("ink_look", Json::string(heat ? "heat" : "black_on_white"));
        j.set("ink_level", Json::boolean(level));
        j.set("heat_opacity", Json::number(heat_opacity));
        j.set("opacity", Json::number(opacity));
        j.set("overlay_on", Json::boolean(overlay_on));
        j.set("gain", Json::number(gain));
        j.set("offset", Json::number(offset));
        j.set("brush", Json::number(brush));
        j.set("label_opacity", Json::number(label_opacity));
        j.set("labels_on", Json::boolean(labels_on));
        j.set("aligned_lines", Json::boolean(aligned_lines));
        j.set("chart_rotations", chart_rotations);
        j.set("live_previews", Json::boolean(live_previews));
        j.set("pipeline_progress", Json::boolean(pipeline_progress));
        j.set("sidebar_tab",Json::number(sidebar_tab));
        j.set("closeup_focus",Json::string(closeup_focus));
        j.set("closeup_operation",Json::number(closeup_operation));
        j.set("cls", Json::number(cls));
        j.set("win_x", Json::number(win_x)); j.set("win_y", Json::number(win_y));
        j.set("win_w", Json::number(win_w)); j.set("win_h", Json::number(win_h));
        j.set("maximized", Json::boolean(maximized));
        j.set("gpu", Json::string(gpu));
        j.set("look_v2", Json::boolean(true));
        return write_atomic(path(), j.dump(true));
    }
};

/* ---- the orchestrator client ------------------------------------------------------- */

struct OrchJob {
    int64_t id = 0;
    std::string name, state, stage, status, summary, last_line, reason;
    double progress = -1;
    std::vector<std::string> tags;
    bool has_tag(const std::string &t) const { return std::find(tags.begin(), tags.end(), t) != tags.end(); }
    bool finished() const { return state == "succeeded" || state == "failed" || state == "cancelled" || state == "blocked"; }
    static OrchJob parse(const Json &j) {
        OrchJob o;
        o.id=j.i64("id");o.name=j.str("name");o.state=j.str("state");o.stage=j.str("stage");
        o.status=j.str("status");o.summary=j.str("summary");o.last_line=j.str("last_line");o.reason=j.str("reason");
        o.progress=j.num("progress",-1);
        if (const Json *t=j.get("tags")) for (const Json &x:t->a) o.tags.push_back(x.s);
        return o;
    }
};

static int64_t submitted_job_id(int status, const std::string &body, Json &reply)
{
    if ((status != 201 && status != 200) || orch::json_parse(body, reply)) return -1;
    /* An idempotent submission returns HTTP 200 and the existing job, including on restart when the job has
     * fallen outside the recent-job list. It is a successful submission, not a reason to ask for another job. */
    if (status == 200 && !reply.flag("duplicate")) return -1;
    int64_t id = reply.i64("id");
    return id > 0 ? id : -1;
}

class OrchClient {
public:
    void start(NativeWindow wake)
    {
        wake_ = wake;
        const char *p = std::getenv("ORCH_PORT");
        port_ = (uint16_t)(p && std::atoi(p) > 0 ? std::atoi(p) : 8790);
        orch::http_init();
        th_ = std::thread([this] { loop(); });
    }
    void stop()
    {
        { std::lock_guard<std::mutex> lk(mu_); quit_ = true; }
        cv_.notify_one();
        if (th_.joinable()) th_.join();
    }
    void submit(const Json &spec, std::function<void(int64_t, std::string)> done)
    {
        { std::lock_guard<std::mutex> lk(mu_); pending_.push_back({spec, std::move(done)}); }
        cv_.notify_one();
    }
    void snapshot(bool &up, std::vector<OrchJob> &jobs, std::string &err)
    {
        std::lock_guard<std::mutex> lk(mu_);
        up = up_;
        jobs = jobs_;
        err = err_;
    }
    void cancel(int64_t id)
    {
        std::lock_guard<std::mutex> lk(mu_);
        pending_.push_back({Json::object(), [](int64_t, std::string) {}, "/api/jobs/" + std::to_string(id) + "/cancel"});
        cv_.notify_one();
    }
    uint16_t port() const { return port_; }

private:
    struct Pending { Json spec; std::function<void(int64_t, std::string)> done; std::string path = "/api/jobs"; };
    void loop()
    {
        std::map<int64_t, OrchJob> submitted;
        for (bool first = true;; first = false) {
            std::vector<Pending> todo;
            {
                std::unique_lock<std::mutex> lk(mu_);
                if (!first) cv_.wait_for(lk, std::chrono::seconds(2), [this] { return quit_ || !pending_.empty(); });
                if (quit_) return;
                todo.swap(pending_);
            }
            for (Pending &p : todo) {
                std::string out;
                int st = orch::http_call("POST", port_, p.path, p.spec.dump(), out, 10000);
                Json r;
                int64_t id = submitted_job_id(st, out, r);
                std::string err = id > 0 ? "" : st < 0 ? "no orchestrator on 127.0.0.1:" + std::to_string(port_) : out;
                if (id > 0) {
                    OrchJob job=OrchJob::parse(p.spec);
                    job.id=id;job.state=r.str("state","queued");submitted[id]=std::move(job);
                }
                p.done(id, err);
            }
            std::string out;
            int st = orch::http_call("GET", port_, "/api/jobs?owner=annotator&limit=200", "", out, 3000);
            std::vector<OrchJob> jobs;
            Json list;
            bool parsed=st==200 && !orch::json_parse(out,list) && list.type==Json::Array;
            if (parsed) for (const Json &j:list.a) jobs.push_back(OrchJob::parse(j));
            /* A batch can submit thousands of dependent jobs in a few minutes. Its running
               stages are usually older than the recent-job window. */
            std::string active_body;
            Json active;
            if (parsed && orch::http_call("GET",port_,"/api/jobs?owner=annotator&state=running&limit=1000000","",active_body,3000)==200 &&
                !orch::json_parse(active_body,active) && active.type==Json::Array) {
                for (const Json &item:active.a) {
                    OrchJob job=OrchJob::parse(item);
                    auto it=std::find_if(jobs.begin(),jobs.end(),[&](const OrchJob &j){ return j.id==job.id; });
                    if (it==jobs.end()) jobs.push_back(std::move(job));
                    else *it=std::move(job);
                }
            }
            /* A command can fall outside the recent-job list while it waits for resources.
             * Follow submitted IDs until completion instead of leaving its canvas locked forever. */
            for (auto &entry:submitted) {
                auto found=std::find_if(jobs.begin(),jobs.end(),[&](const OrchJob &j){return j.id==entry.first;});
                if (found!=jobs.end()) { entry.second=*found;continue; }
                if (!entry.second.finished()) {
                    std::string body;Json detail;
                    if (orch::http_call("GET",port_,"/api/jobs/"+std::to_string(entry.first),"",body,3000)==200 &&
                        !orch::json_parse(body,detail)) {
                        const Json *job=detail.get("job");
                        OrchJob update=OrchJob::parse(job?*job:detail);
                        if (update.id==entry.first) entry.second=update;
                    }
                }
                jobs.push_back(entry.second);
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                up_ = parsed;
                if (parsed || !submitted.empty()) jobs_ = jobs;
                err_ = parsed ? "" : st==200 ? "invalid job response" : st < 0 ? "not running" : "HTTP " + std::to_string(st);
            }
            wake_ui(wake_);
        }
    }
    NativeWindow wake_ = nullptr;
    uint16_t port_ = 8790;
    std::thread th_;
    std::mutex mu_;
    std::condition_variable cv_;
    bool quit_ = false, up_ = false;
    std::vector<Pending> pending_;
    std::vector<OrchJob> jobs_;
    std::string err_;
};

/* the readerv2_annotate.py command of a workspace job (the explorer's ft_command); gpu = the card it asks the
 * orchestrator for: the "annotation" role of configs\machine.json (orch_machine.h), "any" without a machine file */
static Json model_job(const std::string &root, const Workspace &ws, const std::string &what, const std::string &scroll, const std::string &gpu)
{
    std::string py = venv_python(root);
    std::string script = ws.ft_script.empty() ? "scripts\\ink\\readerv2_annotate.py" : ws.ft_script;
    std::replace(script.begin(), script.end(), '/', '\\');
    Json argv = Json::array();
    argv.push(Json::string(py));
    argv.push(Json::string(join_path(root, script)));
    if (what == "retrain") {
        if (ws.ft_args.empty()) argv.push(Json::string("run"));
        for (const std::string &a : ws.ft_args) argv.push(Json::string(a));
    } else {
        argv.push(Json::string("basemaps"));
    }
    argv.push(Json::string("--workspace"));
    argv.push(Json::string(ws.dir));
    if (what == "retrain" && !scroll.empty()) { argv.push(Json::string("--scroll")); argv.push(Json::string(scroll)); }
    Json s = Json::object();
    s.set("name", Json::string(what == "retrain" ? "annotator: retrain " + scroll + " on the latest labels" : "annotator: base maps of new regions"));
    s.set("owner", Json::string("annotator"));
    s.set("argv", argv);
    s.set("cwd", Json::string(root));
    Json env = Json::object();
    env.set("PYTHONPATH", Json::string(join_path(root, "python\\src")));
    env.set("PYTHONUNBUFFERED", Json::string("1"));
    env.set("RV2A_CONFIG", Json::string(annotate_config_path(root)));
    s.set("env", env);
    Json res = Json::object();
    const bool dispatcher = what == "retrain" && !ws.ft_args.empty() && ws.ft_args[0] == "submit" &&
                            script == "scripts\\ink\\ink_round.py";
    res.set("mem_gb", Json::number(dispatcher ? 1 : 32));
    res.set("threads", Json::number(dispatcher ? 1 : 8));
    res.set("gpu", Json::string(dispatcher ? "none" : gpu)); /* the dispatcher admits its local/worker compute separately */
    s.set("resources", res);
    s.set("mem_cap", Json::boolean(false));
    s.set("priority", Json::number(5));
    Json tags = Json::array();
    tags.push(Json::string("annotator"));
    tags.push(Json::string(what));
    if (!scroll.empty()) tags.push(Json::string(scroll));
    s.set("tags", tags);
    return s;
}

/* a close-up step (scripts/first_letters/closeup_splice.py, 2026-10-09; user: "let me select a box in the annotator
 * and run ink_closeup on it. then pack it back into the strip"): request (it queues the close-up, render, ink and
 * stage jobs itself), accept or discard */
static Json closeup_job(const std::string &root, const std::vector<std::string> &args, const std::string &name, int mem_gb,
                        const char *script = "scripts\\first_letters\\closeup_splice.py")
{
    Json argv = Json::array();
    argv.push(Json::string(venv_python(root)));
    argv.push(Json::string("-u"));
    argv.push(Json::string(join_path(root, script)));
    for (const std::string &a : args) argv.push(Json::string(a));
    Json s = Json::object();
    s.set("name", Json::string(name));
    s.set("owner", Json::string("annotator"));
    s.set("argv", argv);
    s.set("cwd", Json::string(root));
    Json env = Json::object();
    env.set("PYTHONUNBUFFERED", Json::string("1"));
    s.set("env", env);
    Json res = Json::object();
    res.set("mem_gb", Json::number(mem_gb));
    res.set("threads", Json::number(4));
    res.set("gpu", Json::string("none"));
    s.set("resources", res);
    s.set("mem_cap", Json::boolean(false));
    s.set("priority", Json::number(9));
    Json tags = Json::array();
    tags.push(Json::string("annotator"));
    tags.push(Json::string("closeup"));
    if (!args.empty()) tags.push(Json::string(args[0]));
    if (args.size() > 1 && args[0] != "request") tags.push(Json::string(args[1]));   /* the close-up id */
    s.set("tags", tags);
    return s;
}

/* one close-up as its state.json (<workspace>/closeups/<id>/) says, read on the watcher thread */
struct CloseupInfo {
    std::string id, state, line, preview, error, failed_step;
    std::string operation = "closeup";
    std::string draft_preview, comparison, comparison_error, cancel_error;
    Json progress;
    std::vector<std::string> previous;
    std::map<int64_t,std::string> jobs;
    Box rect;
    int source_width = 0, source_height = 0;
    bool whole = false, hidden = false;
    bool accepted = false, finalizing = false, orienting = false; /* decision vs. preview publication */
    bool reevaluation = false;
    double grow_mm = 0;
    std::vector<int> drop;
    std::vector<std::string> lines;
    double share = -1;
    /* improve (closeup_splice.py improve): rounds of close-up variations, scored on geometry only, the best staged */
    bool imp_has = false, imp_running = false;
    int imp_rounds = 0, imp_best_k = -1;
    double imp_gain = 0, imp_budget_h = 0;
    std::string imp_ends, imp_stopped;
};

static const char *closeup_operations[]={"closeup","align","align-closeup","repair"};
static const char *closeup_operation_name(const std::string &operation)
{
    /* "snap" (closeup_place v20, 2026-11-04): the sibling draft every staged close-up gets, its surface moved onto the
     * papyrus face by label_snap (scroll-label-snap in C); the user previews both and applies one */
    return operation=="repair"?"Quadribbon repair":operation=="align"?"Align fibers":operation=="align-closeup"?"Align fibers + close-up":
           operation=="snap"?"Snapped close-up":"Close-up";
}

/* Display the existing request suffix, never a renumbered/generated identity.
 * Older requests without the six-hex suffix keep their complete stored ID. */
static std::string closeup_short_id(const std::string &id)
{
    if (id.size()==25 && id.compare(0,2,"cu")==0 && id[18]=='_' &&
        std::all_of(id.begin()+19,id.end(),[](unsigned char c){ return std::isxdigit(c)!=0; }))
        return id.substr(19);
    return id;
}

static std::vector<Json> read_explorations(const Json &catalogue)
{
    std::vector<Json> out;
    if (const Json *items=catalogue.get("explorations")) for (const Json &s:items->a)
        if (s.str("status")!="discarded" && !s.flag("discarded")) out.push_back(s);
    return out;
}

static std::vector<CloseupInfo> read_closeups(const Json &catalogue)
{
    std::vector<CloseupInfo> out;
    const Json *items=catalogue.get("closeups");
    if (!items) return out;
    for (const Json &s : items->a) {
        CloseupInfo c;
        c.id = s.str("id");
        c.state = s.str("state");
        c.operation = s.str("operation","closeup");
        c.line = s.str("line");
        c.preview = s.str("preview");
        c.error = s.str("error");
        c.finalizing = !s.str("accept_finalize").empty();
        c.orienting = s.flag("orientation_pending");
        c.accepted = s.flag("accepted");
        c.failed_step = s.str("failed_step");
        c.draft_preview = s.str("draft_preview");c.comparison=s.str("comparison");
        c.comparison_error=s.str("comparison_error");
        c.hidden = s.flag("hidden");
        if (const Json *j=s.get("jobs")) for (const auto &entry:j->o) c.jobs[(int64_t)entry.second.n]=entry.first;
        c.reevaluation = s.flag("reevaluation"); c.grow_mm = s.num("grow_mm");
        c.source_width=(int)s.num("source_width"); c.source_height=(int)s.num("source_height");
        if(const Json *errors=s.get("cancel_errors"))for(const auto &e:errors->a)c.cancel_error+=(c.cancel_error.empty()?"":"; ")+e.s;
        if(const Json *p=s.get("previous_regions")) for(const auto &entry:p->o) c.previous.push_back(entry.second.s);
        if (const Json *progress = s.get("progress")) c.progress = *progress;
        if (const Json *b = s.get("rect"); b && b->a.size() == 4) c.rect = Box{(int)b->a[0].n, (int)b->a[1].n, (int)b->a[2].n, (int)b->a[3].n};
        c.whole=c.source_width>0 && c.rect.x0==0 && c.rect.y0==0 && c.rect.x1==c.source_width && c.rect.y1==c.source_height;
        c.whole=c.whole || s.flag("whole");
        if (const Json *p = s.get("drop_pieces")) for (const Json &x : p->a) c.drop.push_back((int)x.n);
        if (const Json *l = s.get("lines")) for (const Json &x : l->a) c.lines.push_back(x.s);
        c.share = s.num("share", -1);
        if (const Json *im = s.get("improve"); im && im->type == Json::Object) {
            c.imp_has = true;
            c.imp_running = im->flag("running");
            c.imp_budget_h = im->num("budget_h", 0);
            c.imp_ends = im->str("ends_utc");
            c.imp_stopped = im->str("why_stopped");
            if (const Json *rd = im->get("rounds"); rd && rd->type == Json::Array) c.imp_rounds = (int)rd->a.size();
            if (const Json *b = im->get("best"); b && b->type == Json::Object) {
                c.imp_best_k = (int)b->num("k", -1);
                c.imp_gain = b->num("gain_vs_round0", 0);
            }
        }
        if (!c.id.empty()) out.push_back(c);
    }
    std::sort(out.begin(), out.end(), [](const CloseupInfo &a, const CloseupInfo &b) { return a.id > b.id; });   /* newest first */
    return out;
}

/* Runs on the small-command worker, never behind label PNG saves or orchestrator admission. */
static bool save_closeup_accept(const std::string &ws, const std::string &id, Json &receipt, std::string &err)
{
    std::string dir=join_path(join_path(ws,"closeups"),id), text;
    FileLease lock;
    double start=now_s();
    while (!lock.open(join_path(dir,"decision.lock"),true)) {
        if(now_s()-start>2) { err="Could not save the acceptance decision";return false; }
        sleep_ms(5);
    }
    if (read_file(join_path(dir,"accept.json"),text)) {
        if(orch::json_parse(text,receipt) || receipt.str("id")!=id) {err="Invalid saved acceptance";return false;}
        return true;
    }
    Json staged;
    if (!read_file(join_path(dir,"state.json"),text) || orch::json_parse(text,staged) ||
        staged.str("state")!="staged" || !staged.get("patch") || staged.str("preview").empty()) {
        err="This result is no longer ready for acceptance";return false;
    }
    if (!file_exists(join_path(join_path(join_path(ws,"regions"),staged.str("preview")),"region.json"))) {
        err="The checked preview is unavailable";return false;
    }
    receipt=Json::object();receipt.set("schema",Json::string("closeup-accept-v1"));
    receipt.set("id",Json::string(id));receipt.set("accepted_utc",Json::string(utc_iso()));
    receipt.set("token",Json::string(utc_iso()));receipt.set("staged",staged);
    if (!write_atomic(join_path(dir,"accept.json"),receipt.dump())) {
        err="Could not save the acceptance decision";return false;
    }
    log_line("accept decision "+id+" saved in "+std::to_string((int)((now_s()-start)*1000))+" ms");
    return true;
}

/* a fine-tune run started elsewhere and still moving (the explorer's ft_external: status.json within 15 min) */
static std::string live_external_run(const std::string &ws_dir)
{
    std::string ft = join_path(ws_dir, "finetune");
    std::string newest;
    for (const std::string &name : list_entries(ft, "r??", true)) newest = std::max(newest, name);
    if (newest.empty()) return "";
    std::string st = join_path(join_path(ft, newest), "status.json"), text;
    Json j;
    uint64_t mt = 0, sz = 0;
    if (!read_file(st, text) || orch::json_parse(text, j) || j.flag("done") || !file_stamp(st, mt, sz)) return "";
    uint64_t n = now_filetime();
    return n > mt && (n - mt) / 10000000ull < 15 * 60 ? newest : "";
}

/* ---- the app ---------------------------------------------------------------------- */

class App {
public:
    int run(HINSTANCE inst, int show);
#ifdef _WIN32
    LRESULT wndproc(HWND h, UINT m, WPARAM w, LPARAM l);
#endif

private:
    /* region data */
    struct Images {
        int gen = 0;
        Region region;
        Gray8 sheet, valid;
        std::shared_ptr<Gray8> view;                      /* displayed pixels (null: the original TIFF page) */
        ViewSpec view_spec;
        bool view_ready = false;
        Gray8 overlay;
        std::string overlay_path;
        /* the ink display of record's levels (0..1): the map's median and 99.9th percentile over its nonzero pixels, and
         * the shown view's 1st and 99.5th percentile over its on-sheet pixels (the faint CT under the ink) */
        float ink_lv[2] = {0.0f, 1.0f};
        float ct_lv[2] = {0.0f, 1.0f};
        std::shared_ptr<LevelField> level;                /* the shown map's levelling field (null or empty: none) */
        std::vector<MapItem> maps;
        uint64_t maps_stamp = 0;
        std::string base_model;                           /* the checkpoint behind this line's base map ("" = none) */
        std::shared_ptr<Stack> stack;
        std::shared_ptr<LayerZarr> zarr;                  /* the cross-sections' source (the loader thread only) */
        bool zarr_tried = false;
        float stack_win[2] = {0, 255};
        bool stack_win_ready = false;
    };
    void ui_post(std::function<void()> f);
    void drain_ui();
    void open_workspace();
    void apply_workspace(const Workspace &ws);
    void watch_loop();
    void history_loop();
    void closeup_scope(bool all_lines);
    void watch_set_labels(const std::shared_ptr<Labels> &lab);
    void open_region(const std::string &name);
    void open_region_impl(std::string name, bool force);
    void request_overlay();
    void request_view();
    void publish_view(const std::shared_ptr<Gray8> &image, const ViewSpec &spec);
    std::string view_status() const;
    void show_base_from_sheet();
    void message(const std::string &m, bool error = false);
    void fit();
    void frame();
    void panel();
    void panel_source();
    void panel_closeups();
    void panel_closeup_repair();
    void panel_new_closeup();
    /* + New (2026-11-05 night, the user: "close-ups (moving forwards; the old ones can stay) applied to entire charts (i.e.
     * just click on a box to queue it for align fibers + closeups). we should always align fibers"): a click on a chart of
     * a strip line queues Align fibers + close-up of the whole chart; nothing else to choose */
    int chart_at(float sx, float sy) const;               /* the chart (piece) under a screen point, -1 for none */
    bool chart_pick() const;                              /* + New is open on a strip line: a click queues a chart */
    void closeup_queue_chart(int piece);
    void panel_closeup_actions(const CloseupInfo *c);
    void panel_closeup_detail(const CloseupInfo &c);
    bool closeup_visible(const CloseupInfo &c) const;
    void closeup_remove(const CloseupInfo &c);
    void purge_begin();
    void purge_submit(Json spec, bool plan);
    void purge_poll();
    void purge_popup();
    void closeup_locate(const CloseupInfo &c);
    void closeup_open(const CloseupInfo &c, bool draft);
    std::string source_line() const;
    std::string source_line_for(std::string name) const;
    std::vector<const Region*> source_lines(const std::string &scroll, const std::string &rendering) const;
    const Region *line_step_target(int dir) const;
    void step_line(int dir);
    std::string closeup_title(const CloseupInfo &c) const;
    std::string closeup_status(const CloseupInfo &c, int &group) const;
    std::vector<Box> closeup_locations(const CloseupInfo &c, int &w, int &h) const;
    void closeup_minimap(const CloseupInfo &c, ImVec2 p, ImVec2 size, ImU32 color);
    void ui_mark(const std::string &id);
    bool panel_button(const char *label, const std::string &id, ImVec2 size=ImVec2(0,0));
    void canvas_input();
    void update_line_layout();
    bool can_rotate_chart() const;
    std::string rotation_key(const std::string &group) const;
    int chart_rotation(const std::string &group) const;
    std::string rotation_at(float sx, float sy) const;
    void rotate_chart(int degrees);
    void panel_chart_rotation();
    void canvas_overlays();
    void handle_keys();
    void set_depth(int k);
    void set_mode(const std::string &mode);
    void set_band(int w);
    void toggle_depth();
    void key_action(int k);
    void run_script();
    void stroke_point(double x, double y, bool first);
    void stroke_end(bool cancel);
    bool accept_hold(const Region *r, std::string &cid, bool &whole, std::vector<Box> &rects) const;
    void closeup_cmd(const std::vector<std::string> &args, const std::string &what);
    void banner(const std::string &t, bool err, double secs = 6.0);
    void keep_view_reload(const std::string &name);
    void chart_turn_submit(const Region *r, int piece, int rot, bool flip);   /* scripts/ink/chart_turn.py as an orchestrator job */
    std::string closeup_now(const CloseupInfo &c) const;
    void after_label_change(const std::vector<Run> &crop_runs);
    void do_undo(bool redo);
    void periodic();
    void submit_model_job(const std::string &what, const std::string &scroll);
    void submit_handoff(const std::string &action);
    void panel_handoff(bool up);
    Json view_record() const;
    const Region *region() const { return img_.region.width > 0 ? &img_.region : nullptr; }

    NativeWindow hwnd_ = nullptr;
    Gpu gpu_;
    Canvas canvas_;
    TileLayer base_, overlay_layer_, label_layer_;
    FieldTexture overlay_level_;                          /* the shown map's levelling field (ann_level.h) */
    LabelPyr pyr_;
    bool pyr_dirty_ = false;
    Box pyr_box_;
    std::string root_, ws_dir_;
    char handoff_path_[2048]={0};
    bool handoff_busy_=false, handoff_reading_=false, handoff_all_=true;
    int64_t handoff_job_=0;
    std::string handoff_result_, handoff_message_, handoff_config_;
    orch::MachineFile machine_;                  /* configs\machine.json: the card the "annotation" role names, for the jobs */
    Workspace ws_;
    Settings st_;
    Images img_;
    std::shared_ptr<Labels> labels_ = std::make_shared<Labels>();
    std::shared_ptr<Labels> bad_ = std::make_shared<Labels>();      /* the "bad pixels" layer (LAYER_BAD) of the line */
    std::map<std::string, std::shared_future<void>> closing_regions_;
    std::shared_future<void> labels_loaded_;
    int layer_ = LAYER_LABELS;                                      /* the layer the brush paints: 1-3 labels, 4 bad */
    std::vector<int> undo_layers_, redo_layers_;                    /* this session's strokes, in order, by layer */
    /* the distortion suggestion for the bad-pixel layer (ann_distort): the line's levels (kept in <ws>\distortion) and
       the suggestion at a sensitivity, crop frame; shown as bit 16 until accepted into the bad layer or dropped */
    struct DistortState {
        int gen = -1;                                       /* region_gen_ of the levels */
        bool busy = false;
        float sens = 1.0f, sens_shown = 1.0f;
        std::shared_ptr<const std::vector<uint8_t>> level;
        std::shared_ptr<std::vector<uint8_t>> sug;          /* the UI thread's once handed over */
        std::vector<Run> crop_runs, disp_runs;
        size_t sug_px = 0;
        std::string status;
        std::shared_ptr<std::atomic<int>> done = std::make_shared<std::atomic<int>>(0), total = std::make_shared<std::atomic<int>>(0);
        std::shared_ptr<std::atomic<bool>> cancel = std::make_shared<std::atomic<bool>>(false);
    } dist_;
    void distort_reset();
    void distort_run();
    void distort_accept(bool in_view);
    void distort_drop();
    void pyr_runs_update(const std::vector<Run> &disp, uint8_t mask, uint8_t bits);
    std::string label_dir_;
    Worker loader_, viewer_, saver_, distorter_, decisions_;
    HistoryDecisionWriter history_writer_;
    std::shared_ptr<FileLease> preview_lease_;
    std::string preview_closing_;
    OrchClient orch_;
    std::mutex uiq_mu_;
    std::vector<std::function<void()>> uiq_;
    std::atomic<int> region_gen_{0}, view_gen_{0}, ovl_gen_{0};
    std::shared_ptr<std::atomic<bool>> view_cancel_ = std::make_shared<std::atomic<bool>>(false);
    std::map<std::string, std::shared_ptr<Gray8>> view_cache_;
    std::vector<std::string> view_cache_order_;
    CanvasView cv_;
    CanvasLook look_;
    bool painting_ = false, erase_ = false, loading_ = false;
    std::atomic<int> view_rows_done_{0};
    bool view_busy_ = false, ovl_busy_ = false;
    std::string ovl_provisional_failed_;                  /* the preview whose close-up ink could not be placed (no retry) */
    std::string busy_text_;
    struct Live { bool active = false; int cls = LAB_INK; bool erase = false; int layer = LAYER_LABELS; std::vector<Run> runs; double lx = 0, ly = 0; Box box; bool held_said = false; } live_;
    void refresh_labels(const Region *r, int x0, int y0, int x1, int y1);   /* both layers into the pyramid + upload */
    std::string msg_;
    bool msg_err_ = false;
    double msg_time_ = 0, blink_until_ = 0, last_periodic_ = 0, last_flush_try_ = 0;
    int need_frames_ = 3;
    float panel_w_ = 380, dpi_ = 1;
    std::map<std::string, bool> has_labels_;

    bool confirm_clear_ = false;
    bool panning_ = false;
    bool test_offscreen_ = false;
    bool labels_elsewhere_ = false;
    std::string labels_err_;                              /* why the open line's labels did not load (painting is off) */
    /* the open line left workspace.json (retired: it no longer trains): it stays on screen, painting off */
    bool region_retired_ = false;
    /* First Letters submission candidates (ann_candidates): Q draws a rectangle, the panel lists and removes them */
    CandidateStore cands_;
    std::string cand_scroll_filter_;                     /* empty = all scrolls; independent of the open line */
    std::vector<Fragment> frags_;
    /* the chart (strip piece) under the mouse, and the turn the Tools panel is asking to confirm (2026-10-24, the
     * user: a chart of the wrong orientation turned 90 degrees, the sheet re-packed: scripts/ink/chart_turn.py) */
    int hover_piece_ = -1, turn_piece_ = -1, turn_rot_ = 0;
    bool turn_flip_ = false;
    bool rotation_pick_ = false;
    std::string rotation_group_;
    bool cand_mode_ = false, cand_square_ = false, cand_drag_ = false;
    double cand_ax_ = 0, cand_ay_ = 0, cand_bx_ = 0, cand_by_ = 0;
    std::map<std::string, std::pair<double, std::string>> voxel_cache_;
    float voxel_override_ = 0;
    std::string confirm_remove_, pending_center_region_;
    bool cands_loaded_ = false, cands_failed_ = false;   /* loaded on the loader thread; a failed save is retried */
    int cands_pending_ = 0;                               /* snapshots posted to the saver, not written yet */
    double cands_retry_at_ = 0;
    int test_slow_ms_ = 0;                                /* ANNOTATOR_TEST_SLOW_WRITES_MS: the candidate saves too */
    void cands_save();
    Box pending_center_;
    Box cand_rect(bool square) const;
    bool cand_create(const Box &rect, std::string &msg);
    struct AreaDraft { AreaPolygon outline, letters; bool closed=false; } area_draft_;
    std::vector<AreaDraft> area_undo_;
    AreaDraft area_drag_before_;
    bool area_active_=false, area_letters_=false, area_resize_=false;
    int area_drag_=-1; // vertices >=0; letters <=-2; -10000 moves the boundary; 10000..10007 resize it
    AreaPoint area_drag_origin_;
    std::string area_region_, area_parent_;
    void area_start(const Candidate *from=nullptr,bool resize=false);
    void area_remember();
    void area_undo();
    bool area_save(bool for_beauty, std::string &why);
    int area_letter_count() const;
    bool area_letter_ok(AreaPoint p) const;
    bool area_geometry_current(const Candidate &c) const;
    void area_input(bool over);
    void area_draw(ImDrawList *dl);
    void area_panel();
    /* defects (ann_defects, user 2026-10-25): D toggles the tool; a rectangle dragged on the line opens a small form
     * that asks what it is (holes, worms, distortion, other) and for an optional comment; <workspace>/defects.json
     * holds them for agents. The list here is the file as last read with this app's changes applied at once; the
     * changes go to the file in order on the saver thread, each merged into the file as it is on disk then. */
    bool defect_mode_ = false, defects_show_ = true, defects_all_lines_ = false, defects_loaded_ = false;
    std::vector<Defect> defects_;
    std::deque<std::shared_ptr<DefectOp>> defect_ops_;   /* not in the file yet, in order; the front may be in flight */
    bool defect_inflight_ = false;
    double defect_retry_at_ = 0;
    uint64_t defects_mt_ = 0;                             /* the newest file stamp the list was taken from */
    std::string defects_load_err_, defects_save_err_;     /* why the file did not load / save (the panel; a banner) */
    std::string confirm_defect_remove_;
    struct DefectForm {
        bool open = false, appearing = false, focus_comment = false;
        std::string edit_id, region;                      /* edit_id "" = a new defect, drawn on `region` */
        Box rect;                                         /* display px */
        int kind = -1;                                    /* index into kDefectKindNames; -1 = not chosen yet */
        char comment[4096] = {0};
        std::string refused;                              /* why the last Save did nothing */
    } defect_form_;
    void defect_toggle();
    bool defect_begin(const Box &rect, std::string &msg);
    void defect_edit(const Defect &d);
    bool defect_save(std::string &why);
    void defect_cancel(const std::string &why);
    bool defect_remove(std::string id, std::string &why);
    bool defect_form_frame_ = false;                      /* the form was open this frame: its keys are not the canvas's */
    void defect_queue(const std::shared_ptr<DefectOp> &op);
    void defect_pump();
    void defect_flush_on_exit();
    Json defect_view() const;
    void defect_form_window();
    void defect_panel();
    /* close-ups (closeup_splice.py, 2026-10-09): C draws a box on a strip; its close-up comes back as a PREVIEW line,
     * accepted (packed into the strip, the old pieces and their strokes gone) or discarded under Close-ups */
    bool closeup_request(const Box &rect, std::string &msg);
    void closeup_step(const std::string &step, const CloseupInfo &c);
    void closeup_rotate(const CloseupInfo &c, int degrees);
    void closeup_apply(const CloseupInfo &c);
    void closeup_finish_preview(const CloseupInfo &c);
    bool cu_mode_ = false;
    std::string cu_repair_id_, cu_repair_region_;
    /* the line catalogue's exploration states: a canvas names its exploration, whose line is the source line
       (source_line_for). The Explore tab that made, grew and opened canvases was removed in the 2026-10-25 snapshot;
       its leftover request code went 2026-11-02 (the user: "Remove it, build new annotator, switch the live version") */
    std::vector<Json> explorations_;
    void workflow_selection(bool whole);
    void workflow_select(const Box &rect);
    void workflow_start();
    void workflow_clear();
    void workflow_selection_panel();
    bool closeup_related(const CloseupInfo &c) const;
    bool workflow_selected_ = false;
    Box workflow_rect_;
    std::string workflow_line_, cu_focus_;
    bool cu_show_boxes_ = true, cu_show_history_ = true;
    int workflow_panel_target_ = 0;
    int panel_tab_ = 1, cu_filter_ = 0;
    bool cu_new_ = false;
    int cu_operation_ = 0;
    std::string cu_details_id_, cu_view_region_;
    std::map<std::string,std::string> source_last_line_;
    std::map<std::string,std::string> source_last_rendering_;
    std::map<std::string,CanvasView> source_views_;
    std::string return_line_;
    void return_to_line();
    std::map<std::string,bool> cu_hidden_;
    std::map<std::string, Box> ui_targets_;
    std::map<std::string, bool> ui_disabled_;
    ImVec2 test_mouse_;
    bool test_hover_ = false;                             /* canvas_hover: move the mouse to test_mouse_ without a click */
    int test_click_ = 0;
    int test_drag_ = 0;                                   /* canvas_drag: 4 press at a, 3 halfway, 2 at b, 1 release */
    ImVec2 test_drag_a_, test_drag_b_;
    float test_panel_scroll_ = -1;                        /* panel_scroll: the tab's content scrolled (sections below the fold) */
    ImGuiKey test_key_ = ImGuiKey_None;                   /* ui_key: a real key press (down, then up the next frame) */
    bool test_key_ctrl_ = false;                          /* ...held with Ctrl (ui_key ctrl+pagedown) */
    unsigned test_key_char_ = 0;
    int test_key_frames_ = 0;
    std::vector<Box> cu_label_bounds_;
    std::vector<std::string> cu_drawn_;
    void workflow_progress(const Json &p, const std::string &id);
    bool connection_overlay_ = true, cu_all_lines_ = false;
    int cu_piece_ = -1;
    float cu_grow_mm_ = 0;
    Json connection_markers_;
    void compare_start(const std::string &path);
    void compare_view();
    void compare_stop();
    void compare_draw();
    CompareData compare_data_;
    TileLayer compare_layer_;
    Region compare_region_;
    std::shared_ptr<Stack> compare_stack_;
    std::shared_ptr<Gray8> compare_sheet_, compare_valid_;
    std::shared_ptr<std::atomic<bool>> compare_cancel_ = std::make_shared<std::atomic<bool>>(false);
    int compare_gen_=0, compare_mode_=0, compare_k_=999;
    bool compare_busy_=false, compare_changes_=true;
    ViewSpec compare_spec_;
    std::string compare_error_, compare_note_;
    CanvasView compare_viewport_;
    bool compare_linked_=false, compare_positioned_=false;
    /* a close-up and its snapped draft side by side (2026-11-05, the user: "I need them *side by side* in the annotator,
     * and it should let me accept one or the other. The way it's done right now is terrible."): the comparison's split
     * view with the unsnapped preview on the left and the snapped one open on the right, BOTH with their ink, linked
     * pixel for pixel (one page), and one Apply per side; applying one removes the other from Review (files kept).
     * Empty ids = the ordinary before / after comparison. */
    std::string pair_unsnapped_, pair_snapped_;
    TileLayer compare_overlay_;                           /* the left preview's ink */
    FieldTexture compare_level_;                          /* and its levelling field */
    std::string compare_overlay_path_;
    std::vector<MapItem> compare_maps_;
    float compare_ink_lv_[2] = {0.0f, 1.0f};
    int compare_ovl_gen_ = 0;
    bool compare_ovl_busy_ = false;
    std::string pair_confirm_;                            /* the id the side-by-side's Apply asks about */
    const CloseupInfo *snap_partner(const CloseupInfo &c) const;
    const CloseupInfo *closeup_by_id(const std::string &id) const;
    void compare_load_before(const Region &prior, int gen, bool with_maps);
    void compare_pair_start(const CloseupInfo &unsnapped, const CloseupInfo &snapped);
    void compare_pair_overlay();
    void compare_pair_window();
    void pair_decide(const std::string &keep_id);
    /* the ORIGINAL -- the line without this close-up -- as a third panel of the close-up | snapped side by side (2026-11-05,
     * the user: "can we also show the original (pre-close-up) for regions in the annotator in the preview screen?"):
     * ORIGINAL | CLOSE-UP | SNAPPED, all linked, all inked.  The unsnapped close-up's comparison (comparison.json: its
     * verified after_to_before anchors) maps the close-up's preview onto the line; the snapped preview is one page with
     * the close-up's, so the open (snapped) view maps through compare_data_ first. */
    /* 2026-11-05 evening (the user: "I want to see the *selected region* before the close-up. not the line."; "it's showing
     * me unrelated bits of scroll" -- the panel had followed the open view's centre, which on a fitted preview is empty
     * page, and fell back to the whole line): the ORIGINAL is the request box of the line and nothing else -- its CT,
     * depth stack and ink read for the box only, framed whole in the panel.  The close-up's comparison, once read, only
     * lets it follow a zoom INTO the close-up, clamped to the box; no comparison is needed to show it. */
    struct OrigPanel {
        bool on = false, loading = false, busy = false, ovl_busy = false, linked = false, positioned = false;
        bool stale = false;                               /* the line's pieces under the box changed since the request */
        bool has_link = false, link_loading = false;      /* the close-up's comparison read (follow a zoom, the depth) */
        int gen = 0, ovl_gen = 0, link_gen = 0;
        Region region;                                    /* the line */
        Box box;                                          /* the request box on the line (its px), clipped to the line */
        std::vector<Turn> turns;                          /* the line's turned pieces inside the box, in box px */
        std::string cid, preview;                         /* the close-up, and its preview (its comparison's after) */
        double k_sign = 1, k_depth = 0;                   /* the close-up's depth -> the line's: its anchors in the box */
        /* 1:1 with the close-up (2026-11-05, the user: "the close-up panel original to be at the same size and scale as the
         * new chart... so that it's a perfect 1:1 comparison" "and offset"): line px = xs * chart px + (xtx, xty), one scale
         * and offset fitted to the close-up's own anchors (medians), so the ORIGINAL panel shows the box exactly where and
         * as large as the CLOSE-UP panel shows the chart, and pans, zooms and changes depth with it -- no jumps */
        bool has_xform = false;
        double xs = 1, xtx = 0, xty = 0, xres = 0;        /* xres: the anchors' median distance from the fit, line px */
        int xn = 0;
        std::string xform_note;                           /* why there is no 1:1 (the box is then shown whole) */
        CompareData data;
        TileLayer layer, overlay;
        FieldTexture level;                               /* the box's map levelled against the box's own floor */
        std::shared_ptr<Gray8> sheet, valid;
        std::shared_ptr<Stack> stack;
        std::shared_ptr<std::atomic<bool>> cancel = std::make_shared<std::atomic<bool>>(false);
        ViewSpec spec;
        CanvasView viewport;
        std::vector<MapItem> maps;
        std::string overlay_path, note, missing;
        float ink_lv[2] = {0.0f, 1.0f};
    } orig_;
    bool orig_show_ = true;                               /* the side by side's "Show the original" */
    /* a staged close-up WITHOUT a ready snapped twin, reviewed as ORIGINAL | CLOSE-UP (2026-11-05, the user via 28: "No
     * ORIGINAL panel" -- Previous / Next opened the bare preview, and single close-ups had no original): the open preview
     * is the close-up's, the ORIGINAL panel maps it through the close-up's own comparison; without one yet the view says
     * so and the panel appears when it is ready.  Empty = not reviewing a single close-up. */
    std::string review_cid_;
    double review_poll_at_ = 0;
    void closeup_review_open(const CloseupInfo &c);
    void review_tick();
    void review_window();
    void orig_start(const CloseupInfo &unsnapped);
    void orig_link(const CloseupInfo &unsnapped);
    void orig_stop();
    void orig_view();
    void orig_overlay();
    /* the review's small window (Show the original, Apply..., Split / Blink, Full-width preview), one for a pair and for
     * a single close-up (2026-11-05, the user via 28: "make sure I can move the little window ... it probably wants to sit
     * over the "original" panel, because that way I'm not obscuring anything"): draggable; until dragged it sits at the
     * foot of the ORIGINAL panel (the left one), so it covers neither close-up; where it is dragged it stays for the
     * session (not saved). */
    bool ctl_moved_ = false, ctl_press_ = false;
    /* its side of the panel, chosen once per review: the foot, or the head when the ORIGINAL's box (1:1, wherever the
       close-up's chart lies) fills the foot -- so it covers nothing; kept while the view pans (no jumping window) */
    bool ctl_top_ = false, ctl_side_set_ = false;
    ImVec2 ctl_anchor_{0, 0};
    float ctl_avail_ = 0;                                 /* the left panel's width: the window fits inside it */
    float ctl_rect_[4] = {0, 0, 0, 0};                    /* the window as last drawn (x0, y0, x1, y1; the scripted tests) */
    float ctl_mark_[2] = {0, 0};
    void controls_begin(const char *title);
    void controls_end();
    bool cu_improve_ = false;                             /* the next close-up box is improved (closeup_splice.py improve) */
    float cu_improve_h_ = 2.0f;
    std::vector<CloseupInfo> closeups_;                   /* cached line catalogues for the chosen review scope */
    bool history_loaded_ = false;
    std::string history_error_, history_line_;
    uint64_t history_scans_ = 0;
    std::string last_closeup_argv_;                       /* the newest request's argv (the scripted tests) */
    /* Close-ups -> Delete removed... (2026-10-30, user: "clean out the close-up history ... everything there that has been
     * removed should be deleted or cancelled"): a plan job counts them, the popup asks, a delete job deletes exactly the
     * plan (scripts/first_letters/closeup_purge.py). No file IO here: the plan and its result are read on decisions_. */
    struct PurgeRun {
        std::string phase, plan, error;                   /* phase: planning, confirm, deleting, done, error */
        int64_t plan_job = 0, apply_job = 0;              /* kTestJob: a scripted test's job, taken as succeeded */
        bool reading = false;
        long long closeups = 0, lines = 0, files = 0, live = 0, kept = 0, deleted = 0;
        double bytes = 0;
    };
    static constexpr int64_t kTestJob = -7;
    PurgeRun purge_;
    std::string confirm_closeup_;                         /* "<step>:<id>" waiting for its yes */
    /* 2026-10-09 (user: "you can accept a box for merging and then either accept or cancel it, but you shouldn't be able
     * to change your mind"): a close-up's decision, taken once; and the line to come back to when its accept is baked
     * (user: "merge the box into the strip in software temporarily while it's *actually* being baked") */
    std::map<std::string, std::string> cu_decided_;
    /* the acceptances this app saved (accept.json written).  A history scan that read a catalogue before the decision
     * worker updated it lists the close-up as not accepted; merging it must not take the flag back, or the checked preview
     * is held again until a later scan (2026-11-02: a stroke 1.5 s after "accept decision saved" was refused). */
    std::set<std::string> accepted_saved_;
    std::map<std::string, bool> accept_submitted_;
    std::map<std::string, int64_t> cu_rotation_jobs_;
    /* close-up boxes asked for here, shown on their line from the moment they are drawn until closeup_splice lists
       them (or they fail: then red, with the reason, for kCuFailedShowS) -- user 2026-10-09: "the box doesn't indicate
       that a close-up is being prepared there.. we should give automatic good feedback for all user interactions" */
    struct PendingCloseup {
        std::string line, state, error, operation;
        std::string id_floor;                             /* close-up ids are cu<UTC>: one made for this box is >= this */
        Box rect;                                         /* crop px, as the request asks it */
        double t = 0, failed_at = 0;
        int64_t job = 0;
        bool failed = false;
    };
    std::vector<PendingCloseup> cu_pending_;
    static constexpr double kCuFailedShowS = 900;
    std::vector<OrchJob> orch_jobs_;                      /* the orchestrator's jobs as periodic() last saw them */
    std::string banner_;                                  /* the canvas banner: what just happened, or what was refused */
    double banner_until_ = 0;
    bool banner_err_ = false;
    std::map<std::string, std::pair<std::string, Box>> cu_return_;
    double voxel_for(const std::string &scroll, std::string &src);
    void center_on(const Box &b);
    std::string last_ws_err_;
    /* the cross-sections through a pinned point (X, or a click): the layers along the row and down the column */
    struct XSec {
        bool pinned = false, busy = false, dirty = false;
        int x = 0, y = 0, half = 256, depth = 0, gen = 0;
        int mark[2] = {0, 0};
        std::vector<uint8_t> vals[2];                     /* [layer * n + i] */
        std::vector<int> cx[2], cy[2];                    /* the crop pixel of each position */
        RgbaTexture img[2];
        std::vector<uint8_t> rgba[2];                    /* last uploaded sections, unchanged while idle */
        int tw[2] = {0, 0}, th[2] = {0, 0};
    } xs_;
    double press_x_ = 0, press_y_ = 0;
    void xsec_pin(double x, double y);
    void xsec_compose();
    void xsec_panel();
    void xsec_release();
    /* ANNOTATOR_TEST_SCRIPT (with ANNOTATOR_TEST_OFFSCREEN=1): commands run one by one when the app is idle */
    struct Script { std::vector<std::string> lines; size_t at = 0; double wait_until = 0; uint64_t history_after = 0;
        bool active = false, waiting_writes = false; int fails = 0; } script_;
    std::string pending_capture_;
    std::vector<int64_t> watched_jobs_;
    std::map<int64_t, std::string> job_states_;
    /* the watcher thread: every file check (workspace.json, the open line's maps, which lines have labels, the stroke
     * log written elsewhere) is made there once a second and the results posted to the UI thread, which never waits on
     * a disk (2026-10-07) */
    struct WatchState {
        bool quit = false;
        bool history_all_lines = false;
        std::string ws_dir, label_dir, history_line;
        uint64_t ws_stamp = 0, ws_size = 0;
        std::vector<std::string> names;
        Region region;
        int region_gen = 0;
        uint64_t maps_stamp = 0;
        std::shared_ptr<Labels> labels;
    } watch_;
    std::mutex watch_mu_;
    std::condition_variable watch_cv_;
    std::thread watch_th_, history_th_;
    /* frames slower than this are logged with where the time went (the user's "jamups", 2026-10-07) */
    static constexpr double kSlowFrameMs = 250;
    std::string trail_;                                   /* what this frame did (open, stroke, view, key ...), for its slow-frame line */
    void note(const std::string &what) { if (trail_.size() < 240) trail_ += (trail_.empty() ? "" : ", ") + what; }
    std::vector<std::string> adapters_;
    std::string gpu_note_;
    double frame_max_ms_ = 0;                             /* the slowest frame since the script last looked */
    double last_slow_log_ = 0;
    uint64_t last_frame_fingerprint_ = 0, rendered_frames_ = 0, ui_frames_ = 0;
    bool force_redraw_ = true;
    std::atomic<uint64_t> history_reads_{0};
};

static App *g_app = nullptr;

#ifdef _WIN32
static LRESULT CALLBACK wndproc_thunk(HWND h, UINT m, WPARAM w, LPARAM l)
{
    if (ImGui_ImplWin32_WndProcHandler(h, m, w, l)) return 1;
    return g_app ? g_app->wndproc(h, m, w, l) : DefWindowProcW(h, m, w, l);
}

LRESULT App::wndproc(HWND h, UINT m, WPARAM w, LPARAM l)
{
    switch (m) {
    case WM_SIZE:
        if (w != SIZE_MINIMIZED) gpu_.resize(LOWORD(l), HIWORD(l));
        force_redraw_ = true;
        need_frames_ = 3;
        return 0;
    case WM_DPICHANGED: {
        RECT *r = (RECT *)l;
        SetWindowPos(h, nullptr, r->left, r->top, r->right - r->left, r->bottom - r->top, SWP_NOZORDER | SWP_NOACTIVATE);
        return 0;
    }
    case WM_CLOSE:
        DestroyWindow(h);
        return 0;
    case WM_DESTROY:
        PostQuitMessage(0);
        return 0;
    case WM_PAINT:
        force_redraw_ = true;
        break;
    default:
        if (m == (UINT)kWakeMsg) { need_frames_ = std::max(need_frames_, 2); return 0; }
        break;
    }
    return DefWindowProcW(h, m, w, l);
}
#endif

void App::ui_post(std::function<void()> f)
{
    { std::lock_guard<std::mutex> lk(uiq_mu_); uiq_.push_back(std::move(f)); }
    wake_ui(hwnd_);
}

void App::drain_ui()
{
    std::vector<std::function<void()>> q;
    { std::lock_guard<std::mutex> lk(uiq_mu_); q.swap(uiq_); }
    for (auto &f : q) f();
    if (!q.empty()) need_frames_ = std::max(need_frames_, 2);
}

void App::message(const std::string &m, bool error)
{
    msg_ = m;
    msg_err_ = error;
    msg_time_ = now_s();
    log_line((error ? "ERROR " : "") + m);
}

static std::string layout_group(const Fragment &f,size_t index)
{
    std::string group=f.closeup.empty()?"piece:"+std::to_string(f.piece):"closeup:"+f.closeup;
    if(!f.component.empty())group+=":component:"+f.component;
    if(f.piece<0 && f.closeup.empty())group="fragment:"+std::to_string(index);
    return group;
}

bool App::can_rotate_chart() const
{
    const Region *r=region();
    return r && !loading_ && !region_retired_ && r->line>=0 && !r->pipeline_readonly &&
           r->preview_id.empty() && r->exploration_id.empty() && !compare_mode_ && review_cid_.empty();
}

std::string App::rotation_key(const std::string &group) const
{
    const Region *r=region();
    return ws_dir_+"\n"+(r?(r->sheet.empty() || group.find("fragment:")==0?r->name:r->sheet):"")+"\n"+group;
}

int App::chart_rotation(const std::string &group) const
{
    int rot=(int)st_.chart_rotations.i64(rotation_key(group));
    return rot==90 || rot==180 || rot==270?rot:0;
}

std::string App::rotation_at(float sx,float sy) const
{
    if(!can_rotate_chart() || sx<cv_.vx || sx>=cv_.vx+cv_.vw || sy<cv_.vy || sy>=cv_.vy+cv_.vh)return {};
    double x,y;cv_.to_image(sx,sy,x,y);
    for(size_t i=frags_.size();i>0;--i) {
        const auto &f=frags_[i-1];
        if(x>=f.crop.x0 && x<f.crop.x1 && y>=f.crop.y0 && y<f.crop.y1)return layout_group(f,i-1);
    }
    return {};
}

void App::rotate_chart(int degrees)
{
    if(!can_rotate_chart() || rotation_group_.empty() || (degrees!=0 && degrees!=90 && degrees!=180 && degrees!=270))return;
    Box bounds{};bool found=false;
    for(size_t i=0;i<frags_.size();i++)if(layout_group(frags_[i],i)==rotation_group_) {
        const auto &b=frags_[i].crop;
        if(!found)bounds=b;
        else bounds={std::min(bounds.x0,b.x0),std::min(bounds.y0,b.y0),std::max(bounds.x1,b.x1),std::max(bounds.y1,b.y1)};
        found=true;
    }
    if(!found)return;
    stroke_end(false);rotation_pick_=false;
    int rotation=degrees?(chart_rotation(rotation_group_)+degrees)%360:0;
    st_.chart_rotations.set(rotation_key(rotation_group_),Json::number(rotation));
    update_line_layout();center_on(bounds);
    Settings saved=st_;
    saver_.post([this,saved] {
        if(!saved.save())ui_post([this]{banner("The chart rotation could not be saved. Check the settings folder.",true);});
    });
    message("Chart rotation: "+std::to_string(rotation)+" degrees clockwise");
}

void App::panel_chart_rotation()
{
    if(!ImGui::CollapsingHeader("Rotate chart",ImGuiTreeNodeFlags_DefaultOpen))return;
    const bool available=can_rotate_chart();
    ImGui::BeginDisabled(!available);
    if(panel_button(rotation_pick_?"Cancel selection (Esc)":"Select chart on canvas","chart_select")) {
        rotation_pick_=!rotation_pick_;
        if(rotation_pick_) {painting_=cand_mode_=cu_mode_=cand_drag_=defect_mode_=area_active_=false;stroke_end(false);}
    }
    ImGui::EndDisabled();
    if(!available)ImGui::TextWrapped("Open a source line to rotate any original chart or applied close-up.");
    else if(rotation_pick_)ImGui::TextWrapped("Click the chart you want to rotate.");
    else if(rotation_group_.empty())ImGui::TextWrapped("Select an original chart or an applied close-up.");
    if(available && !rotation_group_.empty()) {
        for(size_t i=0;i<frags_.size();i++)if(layout_group(frags_[i],i)==rotation_group_) {
            const auto &f=frags_[i];
            if(f.closeup.empty())ImGui::Text("Selected chart %d",f.piece);
            else ImGui::TextWrapped("Selected close-up %s",closeup_short_id(f.closeup).c_str());
            break;
        }
        ImGui::TextDisabled("Saved rotation: %d degrees clockwise",chart_rotation(rotation_group_));
    }
    ImGui::BeginDisabled(!available || rotation_group_.empty() || rotation_pick_);
    float width=(ImGui::GetContentRegionAvail().x-2*ImGui::GetStyle().ItemSpacing.x)/3;
    if(panel_button("90 deg","chart_rotate_90",ImVec2(width,28*dpi_)))rotate_chart(90);
    ImGui::SameLine();
    if(panel_button("180 deg","chart_rotate_180",ImVec2(width,28*dpi_)))rotate_chart(180);
    ImGui::SameLine();
    if(panel_button("270 deg","chart_rotate_270",ImVec2(width,28*dpi_)))rotate_chart(270);
    if(panel_button("Reset rotation","chart_rotate_reset"))rotate_chart(0);
    ImGui::EndDisabled();
    ImGui::TextWrapped("Turns clockwise from the current view. Saved for this chart; annotations follow the papyrus.");
}

void App::update_line_layout()
{
    cv_.layout.clear();
    const Region *r=region();
    if(!r || r->line<0 || r->pipeline_readonly || !r->preview_id.empty() || !r->exploration_id.empty())return;
    std::vector<LayoutInput> input;
    bool rotated=false;
    for(size_t i=0;i<frags_.size();i++) {
        const auto &f=frags_[i];
        Box b{std::max(0,f.crop.x0),std::max(0,f.crop.y0),std::min(r->width,f.crop.x1),std::min(r->height,f.crop.y1)};
        if(b.x0>=b.x1 || b.y0>=b.y1)continue;
        std::string group=layout_group(f,i);
        int rotation=chart_rotation(group);rotated|=rotation!=0;
        input.push_back({b,group,rotation});
    }
    if(!st_.aligned_lines && !rotated)return;
    if(!cv_.layout.build(input,cv_.rot180))banner("The line layout could not be aligned; showing its original positions.",true);
}

void App::fit()
{
    const Region *r = region();
    if (!r) return;
    int w=cv_.layout.empty()?r->width:cv_.layout.width,h=cv_.layout.empty()?r->height:cv_.layout.height;
    cv_.cx = w / 2.0;
    cv_.cy = h / 2.0;
    cv_.zoom = std::max(1e-4, 0.96 * std::min(cv_.vw / w, cv_.vh / h));
}

/* two versions of a line that put the same pixels in the same places (the GPU layers hold the turned display frame) */
static bool same_box(const Box &a, const Box &b)
{
    return a.x0 == b.x0 && a.y0 == b.y0 && a.x1 == b.x1 && a.y1 == b.y1;
}

static bool same_display(const Region &a, const Region &b)
{
    if (a.width != b.width || a.height != b.height || a.depth != b.depth || a.rotate != b.rotate || a.turns.size() != b.turns.size()) return false;
    for (size_t i = 0; i < a.turns.size(); i++) {
        const Turn &s = a.turns[i], &t = b.turns[i];
        if (s.x0 != t.x0 || s.y0 != t.y0 || s.x1 != t.x1 || s.y1 != t.y1 || s.t != t.t) return false;
    }
    return a.dir == b.dir;
}

/* the first load (the watcher thread loads every later version and hands it to apply_workspace) */
void App::open_workspace()
{
    std::string err;
    Workspace ws;
    if (!workspace_load(ws_dir_, ws, err)) {
        message(err, true);
        last_ws_err_ = err;
        std::lock_guard<std::mutex> lk(watch_mu_);
        watch_.ws_dir = ws_dir_;                          /* the watcher tries again each second */
        watch_cv_.notify_all();
        return;
    }
    apply_workspace(ws);
}

void App::watch_set_labels(const std::shared_ptr<Labels> &lab)
{
    std::lock_guard<std::mutex> lk(watch_mu_);
    watch_.labels = lab;
    watch_.region = img_.region;
    watch_.region_gen = img_.gen;
    watch_.maps_stamp = img_.maps_stamp;
}

void App::closeup_scope(bool all_lines)
{
    if (cu_all_lines_==all_lines) return;
    cu_all_lines_=all_lines;history_loaded_=false;history_error_.clear();
    {
        std::lock_guard<std::mutex> lk(watch_mu_);
        watch_.history_all_lines=all_lines;
    }
    watch_cv_.notify_all();
}

/* One small file for the selected line; All lines merges cached catalogues on this
 * worker. Neither scope visits request folders or waits behind images and labels. */
void App::history_loop()
{
    JsonPollCache cache;
    std::string workspace, line;
    bool all_lines=false;
    std::set<std::string> known_paths;
    for (;;) {
        WatchState s;
        {
            std::unique_lock<std::mutex> lk(watch_mu_);
            watch_cv_.wait_for(lk, std::chrono::milliseconds(500), [this, &workspace, &line, &all_lines] {
                return watch_.quit || watch_.ws_dir!=workspace || watch_.history_line!=line ||
                    watch_.history_all_lines!=all_lines;
            });
            if (watch_.quit) return;
            s=watch_;
        }
        history_writer_.recover(s.ws_dir);
        if (s.ws_dir.empty() || s.history_line.empty()) {
            workspace=s.ws_dir;line=s.history_line;all_lines=s.history_all_lines;continue;
        }
        if (workspace!=s.ws_dir || all_lines!=s.history_all_lines || (!all_lines && line!=s.history_line)) {
            cache=JsonPollCache();known_paths.clear();
        }
        workspace=s.ws_dir;line=s.history_line;all_lines=s.history_all_lines;
        const double started=now_s();
        cache.begin_scan();
        const char *test_history=test_offscreen_?std::getenv("ANNOTATOR_TEST_HISTORY_WORKSPACE"):nullptr;
        const std::string history_workspace=test_history && *test_history?test_history:workspace;
        const std::string current_path=history_path(history_workspace,line);
        std::string error;
        if (all_lines) {
            const std::string directory=join_path(history_workspace,"history");
            bool complete=false;
            for (const auto &name:list_entries(directory,"*.json",false,&complete))
                if (name.size()==21 && std::all_of(name.begin(),name.begin()+16,
                    [](unsigned char c){return std::isxdigit(c)!=0;})) known_paths.insert(join_path(directory,name));
            if (!complete) error="Cannot list line history: "+directory;
        }
        auto paths=known_paths;paths.insert(current_path);
        auto cl=std::make_shared<std::vector<CloseupInfo>>();
        auto ex=std::make_shared<std::vector<Json>>();
        std::map<std::string,CloseupInfo> unique;
        for (const auto &path:paths) {
            const Json *doc=cache.read(path);
            bool missing=false;uint64_t mt=0,sz=0;
            if (!doc) file_stamp(path,mt,sz,&missing);
            const bool valid=doc && doc->str("schema")=="annotator-line-history-v1" && !doc->str("line").empty() &&
                history_path(history_workspace,doc->str("line"))==path &&
                doc->get("closeups") && doc->get("closeups")->type==Json::Array &&
                doc->get("explorations") && doc->get("explorations")->type==Json::Array;
            if (!valid) {
                if (error.empty() && !(missing && !known_paths.count(path))) error="Cannot read line history: "+path;
                continue;
            }
            known_paths.insert(path);
            if (path==current_path) *ex=read_explorations(*doc);
            for (auto &c:read_closeups(*doc)) {
                /* Multi-line results occur in several catalogues. Prefer their source
                 * entry if a publisher is still updating the affected neighbours. */
                if (!unique.count(c.id) || c.line==doc->str("line")) unique[c.id]=std::move(c);
            }
        }
        cache.end_scan();history_reads_=cache.reads();
        if (!cache.error().empty()) error=cache.error();
        for (auto it=unique.rbegin();it!=unique.rend();++it) cl->push_back(std::move(it->second));
        const double elapsed=now_s()-started;
        ui_post([this,cl,ex,workspace,line,all_lines,error,elapsed] {
            if (workspace!=ws_dir_ || line!=history_line_ || all_lines!=cu_all_lines_) return;
            if (!history_loaded_ || error!=history_error_ || closeups_.size()!=cl->size())
                log_line("history: "+line+": "+std::to_string(cl->size())+" close-ups, "+std::to_string(ex->size())+
                         " explorations in "+std::to_string((int)(elapsed*1000))+
                         (all_lines?" ms (all line catalogues)":" ms (one catalogue)")+
                         (error.empty()?"":"; "+error));
            history_error_=error;++history_scans_;
            if (!error.empty()) return;
            history_loaded_=true;
            explorations_=std::move(*ex);
            /* a close-up accepted into the open line since the last look: the line as it is now (its pack and stroke
               log were rewritten under this app; 2026-10-09 the line stayed on the old papyrus and took strokes) */
            const Region *cur = region();
            std::string packed;
            if (cur && cur->preview_id.empty())
                for (const CloseupInfo &n : *cl) {
                    auto o = std::find_if(closeups_.begin(), closeups_.end(), [&](const CloseupInfo &x) { return x.id == n.id; });
                    if (n.state == "accepted" && o != closeups_.end() && o->state != "accepted" &&
                        (n.line == cur->name || std::find(n.lines.begin(), n.lines.end(), cur->name) != n.lines.end()))
                        packed = n.id;
                }
            for (CloseupInfo &n : *cl) if (accepted_saved_.count(n.id)) n.accepted = true;   /* saved here: stays accepted */
            closeups_ = std::move(*cl);
            if (cur && !cur->preview_id.empty()) {
                for (const auto &c:closeups_) if(c.id==cur->preview_id && !c.accepted) {
                    if(c.orienting) { closeup_finish_preview(c); return; }
                    /* History can arrive before workspace.json. Keep the handoff pending until its
                     * destination exists; otherwise a failed open strands the old read-only preview. */
                    if(preview_closing_==c.id && !loading_ && c.state=="staged" && ws_.find(c.preview)) {
                        preview_closing_.clear();open_region_impl(c.preview,true);return;
                    }
                }
                for (const auto &c:closeups_) if(c.id==cur->preview_id && c.accepted) {
                    if (c.state=="accepted") {
                        pending_center_region_=c.line;pending_center_=c.rect;
                        open_region_impl(c.line,true);
                        return;
                    }
                    if(c.finalizing) closeup_finish_preview(c);
                    else if(preview_closing_==c.id && !loading_ && ws_.find(c.preview)) {
                        /* A publication failed after the save. The accepted preview remains usable. */
                        preview_closing_.clear();open_region_impl(c.preview,true);return;
                    }
                }
            }
            if (cur) for (const auto &c:closeups_) if (!closeup_visible(c) &&
                (cur->name==c.preview || cur->name==c.draft_preview) && ws_.find(c.line)) {
                open_region(c.line);break;
            }
            if (!packed.empty()) {
                std::string name = cur->name;
                banner("close-up " + packed + " is packed into " + name + ": the line is reloaded as it is now", false);
                keep_view_reload(name);
            }
        });
    }
}

void App::watch_loop()
{
    double labels_at = -1e9;
    const char *delay_env = test_offscreen_ ? std::getenv("ANNOTATOR_TEST_SLOW_WATCH_MS") : nullptr;
    const int delay_ms = delay_env ? std::max(0, std::atoi(delay_env)) : 0;
    bool defects_seen = false;
    uint64_t defects_mt = 0, defects_sz = 0;
    std::string defects_ws;
    for (;;) {
        WatchState s;
        {
            std::unique_lock<std::mutex> lk(watch_mu_);
            watch_cv_.wait_for(lk, std::chrono::seconds(1), [this] { return watch_.quit; });
            if (watch_.quit) return;
            s = watch_;
        }
        if (delay_ms) {                                  /* simulate unrelated disk work blocking this worker */
            std::unique_lock<std::mutex> lk(watch_mu_);
            if (watch_cv_.wait_for(lk, std::chrono::milliseconds(delay_ms), [this] { return watch_.quit; })) return;
        }
        /* workspace.json rewritten (an intake, a retire): loaded here, applied on the UI thread */
        if (!s.ws_dir.empty()) {
            uint64_t mt = 0, sz = 0;
            if (file_stamp(join_path(s.ws_dir, "workspace.json"), mt, sz) && (mt != s.ws_stamp || sz != s.ws_size)) {
                auto ws = std::make_shared<Workspace>();
                std::string err;
                bool ok = workspace_load(s.ws_dir, *ws, err);
                if (ok) {
                    std::lock_guard<std::mutex> lk(watch_mu_);
                    watch_.ws_stamp = ws->stamp;
                    watch_.ws_size = ws->size;
                }
                ui_post([this, ws, ok, err] {
                    if (!ok) {                            /* mid-rewrite or broken: tried again each second, said once */
                        if (err != last_ws_err_) message(err, true);
                        last_ws_err_ = err;
                        return;
                    }
                    apply_workspace(*ws);
                });
            }
        }
        /* the open line's maps (a retrain or an intake writes new ones) */
        if (!s.region.name.empty() && s.region_gen > 0) {
            uint64_t st = region_maps_stamp(s.region);
            if (st != s.maps_stamp) {
                auto maps = std::make_shared<std::vector<MapItem>>(region_maps(s.region));
                /* a new base map (e.g. TM3 replacing G12k) relabels the open line's base model too */
                auto bmod = std::make_shared<std::string>(region_base_model(root_, s.region.dir));
                {
                    std::lock_guard<std::mutex> lk(watch_mu_);
                    if (watch_.region_gen == s.region_gen) watch_.maps_stamp = st;
                }
                int gen = s.region_gen;
                ui_post([this, gen, maps, bmod, st] {
                    if (gen != region_gen_ || !region()) return;
                    img_.maps = *maps;
                    img_.base_model = *bmod;
                    img_.maps_stamp = st;
                    request_overlay();
                    message("maps of " + img_.region.name + " updated (" + std::to_string(img_.maps.size()) + ")");
                });
            }
        }
        /* which lines have labels (the list's stars) */
        double t = now_s();
        /* the defects file: read at the start and again whenever it changes (another annotator or an agent writes it
           too); the UI takes a read only when it is no older than what it shows and none of its own changes wait */
        if (!s.ws_dir.empty()) {
            uint64_t mt = 0, sz = 0;
            file_stamp(defects_path(s.ws_dir), mt, sz);
            if (!defects_seen || mt != defects_mt || sz != defects_sz || s.ws_dir != defects_ws) {
                defects_seen = true;
                defects_mt = mt;
                defects_sz = sz;
                defects_ws = s.ws_dir;
                auto list = std::make_shared<std::vector<Defect>>();
                std::string err;
                const bool ok = defects_load(s.ws_dir, *list, err);
                ui_post([this, list, ok, err, mt] {
                    defects_loaded_ = true;
                    if (!ok) {
                        if (err != defects_load_err_) message("defects: " + err, true);
                        defects_load_err_ = err;
                        return;
                    }
                    defects_load_err_.clear();
                    if (defect_ops_.empty() && !defect_inflight_ && mt >= defects_mt_) {
                        defects_ = std::move(*list);
                        defects_mt_ = mt;
                    }
                });
            }
        }
        if (t - labels_at > 5.0 && !s.label_dir.empty()) {
            labels_at = t;
            auto has = std::make_shared<std::map<std::string, bool>>();
            for (const std::string &n : s.names) (*has)[n] = file_exists(join_path(s.label_dir, n + "_edits.jsonl"));
            ui_post([this, has] { for (auto &kv : *has) has_labels_[kv.first] = kv.second; });
        }
        /* the stroke log written by another program: looked at on the line's writer thread, behind this app's writes */
        if (s.labels) s.labels->poll();
    }
}

void App::apply_workspace(const Workspace &ws)
{
    last_ws_err_.clear();
    {
        std::lock_guard<std::mutex> lk(watch_mu_);
        watch_.ws_dir = ws_dir_;
        watch_.label_dir = join_path(ws_dir_, "labels");
        watch_.ws_stamp = ws.stamp;
        watch_.ws_size = ws.size;
        watch_.names.clear();
        for (const Region &r : ws.regions) watch_.names.push_back(r.name);
    }
    watch_cv_.notify_all();
    size_t before = ws_.regions.size();
    bool first = before == 0 && !region();
    ws_ = ws;
    label_dir_ = join_path(ws_dir_, "labels");
    if (first) {                                          /* the candidates read on the loader thread */
        const std::string dir = ws_dir_;
        loader_.post([this, dir] {
            auto s = std::make_shared<CandidateStore>();
            std::string cerr;
            const bool ok = s->load(dir, cerr);
            ui_post([this, s, ok, cerr] {
                cands_ = *s;
                cands_loaded_ = true;
                if (!ok) message("submission candidates: " + cerr, true);
            });
        });
    }
    if (first) {
        std::string want = st_.region;
        if (!ws_.find(want) && !ws_.regions.empty()) want = ws_.regions[0].name;
        if (!want.empty()) open_region(want);
        message("workspace: " + std::to_string(ws_.regions.size()) + " regions");
        return;
    }
    message("workspace updated: " + std::to_string(ws_.regions.size()) + " regions (was " + std::to_string(before) + ")");
    if (!region()) {
        if (!ws_.regions.empty()) open_region(ws_.regions[0].name);
        return;
    }
    const Region *r = ws_.find(img_.region.name);
    if (!r) {
        /* retired under the user: its files stay on disk, but it no longer trains -- keep what is being painted,
         * then stop painting there (strokes on a retired line are not ported to its replacement) */
        if (!region_retired_) {
            region_retired_ = true;
            if (live_.active) stroke_end(false);
            painting_ = false;
            message(img_.region.name + " was retired from the workspace: it no longer trains; its labels are kept. "
                    "Painting is off here: open another line to go on.", true);
        }
        return;
    }
    if (region_retired_) message(img_.region.name + " is back in the workspace");
    region_retired_ = false;
    if (!same_display(*r, img_.region)) {                 /* rebuilt: new size, turns or pack */
        if (live_.active) stroke_end(false);
        std::string name = r->name;
        banner(name + " was rebuilt on disk (" + std::to_string(img_.region.width) + " x " + std::to_string(img_.region.height) +
               " -> " + std::to_string(r->width) + " x " + std::to_string(r->height) + "): reloaded where you were", false);
        keep_view_reload(name);
    } else {
        img_.region = *r;                                 /* notes, verify and no-train outlines may have changed */
    }
}

void App::open_region(const std::string &name)
{
    open_region_impl(name, false);
}

void App::open_region_impl(std::string name, bool force)     /* by value: callers pass img_.region.name, reset below */
{
    const Region *r = ws_.find(name);
    if (!r) return;
    if (!force && region() && img_.region.name == name && (loading_ || base_.ready())) return;   /* already open */
    area_active_=false;area_drag_=-1;
    if (defect_form_.open && defect_form_.edit_id.empty())   /* its rectangle belongs to the line being left */
        defect_cancel("the defect drawn on " + defect_form_.region + " was not saved: the line " +
                      (defect_form_.region == name ? "was reloaded" : "changed") + " before Save -- draw it again");
    if (!loading_ && region() && source_line()==region()->name) source_views_[region()->name]=cv_;
    compare_stop();
    stroke_end(true);
    labels_elsewhere_ = false;
    labels_err_.clear();
    region_retired_ = false;
    xs_.pinned = false;
    ++xs_.gen;
    xs_.busy = false;
    xs_.vals[0].clear();
    xs_.vals[1].clear();
#ifdef _WIN32
    SetWindowTextW(hwnd_, widen("Vesuvius annotator - " + name).c_str());
#else
    glfw_set_title(hwnd_, "Vesuvius annotator - " + name);
#endif
    int gen = ++region_gen_;
    view_cancel_->store(true);
    ++view_gen_;
    ++ovl_gen_;
    std::shared_ptr<Labels> old = labels_, old_bad = bad_;
    auto old_lease=std::move(preview_lease_);
    preview_closing_.clear();
    labels_ = std::make_shared<Labels>();
    bad_ = std::make_shared<Labels>();
    undo_layers_.clear();
    redo_layers_.clear();
    distort_reset();
    auto saved = std::make_shared<std::promise<void>>();
    if (!img_.region.name.empty()) closing_regions_[img_.region.name] = saved->get_future().share();
    auto old_loaded = labels_loaded_;
    saver_.post([old, old_bad, saved, old_loaded, old_lease] {
        if (old_loaded.valid()) old_loaded.wait();
        old->close(); old_bad->close(); saved->set_value();
    });
    std::shared_future<void> prior_save;
    auto closing = closing_regions_.find(name);
    if (closing != closing_regions_.end()) prior_save = closing->second;
    view_cache_.clear();
    view_cache_order_.clear();
    base_.release();
    overlay_layer_.release();
    overlay_level_.release();
    label_layer_.release();
    img_ = Images();
    img_.gen = gen;
    img_.region = *r;
    const std::string next_history=source_line_for(name);
    if (history_line_!=next_history) {
        history_line_=next_history;explorations_.clear();
        if (!cu_all_lines_) closeups_.clear();
        history_loaded_=false;history_error_.clear();
    }
    {
        std::lock_guard<std::mutex> lk(watch_mu_);
        watch_.history_line=history_line_;
    }
    watch_cv_.notify_all();
    frags_.clear();
    cv_.layout.clear();
    if(st_.region!=name)rotation_group_.clear();
    rotation_pick_=false;
    cand_drag_ = false;
    st_.region = name;
    loading_ = true;
    busy_text_ = "opening " + name + "...";
    {
        std::lock_guard<std::mutex> lk(watch_mu_);        /* nothing for the watcher to look at until the line is open */
        watch_.labels = labels_;
        watch_.region = Region();
        watch_.region_gen = 0;
    }
    Region rr = *r;
    auto preview_lease=std::make_shared<FileLease>();
    if(!rr.preview_id.empty()) preview_lease_=preview_lease;
    std::shared_ptr<Labels> lab = labels_, bad = bad_;
    std::string ldir = label_dir_, root = root_, workspace = ws_dir_;
    bool need_voxel = voxel_cache_.find(r->scroll) == voxel_cache_.end();
    double t_open = now_s();
    auto loaded = std::make_shared<std::promise<void>>();
    labels_loaded_ = loaded->get_future().share();
    log_line("open " + name + " (" + std::to_string(r->width) + " x " + std::to_string(r->height) + ")");
    note("open " + name);
    loader_.post([this, gen, rr, lab, bad, ldir, root, workspace, need_voxel, t_open, prior_save, loaded, preview_lease] {
        auto sheet = std::make_shared<Gray8>(), valid = std::make_shared<Gray8>();
        auto frags = std::make_shared<std::vector<Fragment>>();
        auto maps = std::make_shared<std::vector<MapItem>>();
        auto connections = std::make_shared<Json>();
        auto bmod = std::make_shared<std::string>();
        auto pyr = std::make_shared<LabelPyr>();
        uint64_t mst = 0;
        double um = 0;
        std::string e1, e2, e3, usrc;
        std::thread t1([&] { if (!tiff_read_gray8(join_path(rr.dir, "sheet_ct.tif"), *sheet, e1)) sheet->px.clear(); });
        std::thread t2([&] { if (!png_read_gray8(join_path(rr.dir, "valid.png"), *valid, e2)) valid->px.clear(); });
        std::thread t3([&] {                              /* the small files: pieces, the map list, the voxel size */
            std::string ferr;
            if (!load_fragments(rr.dir, *frags, ferr)) frags->clear();
            mst = region_maps_stamp(rr);
            *maps = region_maps(rr);
            *bmod = region_base_model(root, rr.dir);
            std::string ct;
            if(read_file(join_path(rr.dir,"connections.json"),ct)) orch::json_parse(ct,*connections);
            if (need_voxel) um = scroll_voxel_um(root, rr.scroll, usrc);
        });
        if (prior_save.valid()) prior_save.wait();  /* A -> B -> A: wait for A's old masks, off the UI thread */
        bool editable=true;
        if(!rr.preview_id.empty() && !rr.pipeline_readonly) {
            std::string dir=join_path(join_path(workspace,"closeups"),rr.preview_id), text;Json state;
            editable=preview_lease->open(join_path(dir,"preview.labels.lock"));
            if(editable && read_file(join_path(dir,"state.json"),text) && !orch::json_parse(text,state))
                editable=state.str("state")!="accepted" && state.str("accept_finalize").empty() &&
                         !state.flag("orientation_pending");
            if(!editable) {preview_lease->close();e3="The accepted preview is being saved into its line";}
        }
        bool lok = editable && lab->open(ldir, rr.name, rr.width, rr.height, e3);
        std::string e4;
        bool bok = editable && bad->open(ldir, rr.name, rr.width, rr.height, e4, LAYER_BAD);
        if (!bok) log_line("  " + rr.name + ": bad pixels not read (" + e4 + ")");
        size_t rebuilt = (lok ? lab->masks_rebuilt_px() : 0) + (bok ? bad->masks_rebuilt_px() : 0);
        if (rebuilt) {                                    /* the masks were behind the stroke log: the log won */
            std::string m = rr.name + ": the saved masks were behind the stroke log (" + std::to_string(rebuilt) +
                            " px); shown and saved as the log has them";
            log_line("  " + m);
            ui_post([this, m] { message(m, false); });
        }
        {                                                 /* the label pyramid built here, not on the UI thread */
            std::vector<uint8_t> zero;
            if (!lok) zero.assign((size_t)rr.width * rr.height, 0);
            std::lock_guard<std::mutex> lk(lab->mutex());
            std::lock_guard<std::mutex> lk2(bad->mutex());
            pyr->build(lok ? lab->codes() : zero.data(), bok ? bad->codes() : nullptr, nullptr, rr.width, rr.height, rr.turns);
        }
        t1.join();
        t2.join();
        t3.join();
        loaded->set_value();
        log_line("  " + rr.name + ": page, valid mask and labels read in " + std::to_string((int)((now_s() - t_open) * 1000)) + " ms");
        ui_post([this, gen, sheet, valid, frags, maps, connections, bmod, mst, pyr, um, usrc, need_voxel, e1, e2, e3, lok] {
            if (gen != region_gen_) return;
            loading_ = false;
            const Region *r = region();
            if (!r) return;
            if (sheet->px.empty() || sheet->w != r->width || sheet->h != r->height) {
                message(r->name + ": the TIFF page did not load (" + e1 + ")", true);
                sheet->w = r->width; sheet->h = r->height; sheet->px.assign((size_t)r->width * r->height, 0);
            }
            if (valid->px.empty() || valid->w != r->width || valid->h != r->height) {
                valid->w = r->width; valid->h = r->height; valid->px.assign((size_t)r->width * r->height, 1);
            }
            img_.sheet = std::move(*sheet);
            img_.valid = std::move(*valid);
            frags_ = std::move(*frags);
            connection_markers_ = *connections;
            cu_piece_ = frags_.empty() ? -1 : fragment_selection(frags_.front());
            img_.maps = std::move(*maps);
            img_.base_model = *bmod;
            img_.maps_stamp = mst;
            if (need_voxel && !voxel_cache_.count(r->scroll)) voxel_cache_.emplace(r->scroll, std::make_pair(um, usrc));
            std::string err;
            if (!base_.create(gpu_, r->width, r->height, TileLayer::VALUE, err) ||
                !label_layer_.create(gpu_, r->width, r->height, TileLayer::BITS, err)) {
                message(err, true);
                return;
            }
            labels_err_ = lok ? std::string() : e3;
            if (!lok) banner("painting is OFF on " + r->name + ": its labels did not load -- " + e3, true, 20.0);
            pyr_ = std::move(*pyr);
            label_layer_.upload_box(gpu_, pyr_.lv, 0, 0, r->width, r->height);
            watch_set_labels(labels_);
            cv_.rot180 = r->rotate == 180;
            update_line_layout();
            fit();
            if (pending_center_region_ == r->name) { center_on(pending_center_); pending_center_region_.clear(); }
            if (return_line_==r->name) {
                auto previous=source_views_.find(r->name);
                if (previous!=source_views_.end()) {
                    double x=previous->second.cx,y=previous->second.cy;
                    previous->second.layout.to_source(x,y,true);cv_.layout.to_display(x,y);
                    cv_.cx=x;cv_.cy=y;cv_.zoom=previous->second.zoom;
                }
                return_line_.clear();
            }
            ViewSpec page;
            page.clahe = false;
            publish_view(nullptr, page);
            if (st_.view.filter == "sheet") show_base_from_sheet();
            else request_view();
            request_overlay();
            if (!lok) message("labels of " + r->name + " did not load: " + e3, true);
            else message(r->name + (r->note.empty() ? "" : ": " + r->note));
        });
    });
}

void App::publish_view(const std::shared_ptr<Gray8> &image, const ViewSpec &spec)
{
    const Region *r = region();
    if (!r || !base_.ready()) return;
    stroke_end(false);                                  /* finish any stroke with the depth actually on screen */
    img_.view = image;
    img_.view_spec = spec;
    img_.view_ready = true;
    const Gray8 &shown = image ? *image : img_.sheet;
    upload_turned(gpu_, base_, shown, r->turns, 0, r->height);
    base_.finish_uploads(gpu_);
    /* the faint CT's levels (the ink display of record): the view's 1st..99.5th percentile over the sheet, counted on a
     * lattice of at most ~16 M pixels so a depth step stays quick (display levels only) */
    const double px = (double)shown.w * shown.h;
    display_levels(shown, &img_.valid, 1.0, 99.5, img_.ct_lv[0], img_.ct_lv[1],
                   px > 16e6 ? (int)std::ceil(std::sqrt(px / 16e6)) : 1);
    request_overlay();
}

std::string App::view_status() const
{
    std::string text = img_.view_ready ? "Showing: " + img_.view_spec.describe() : "No CT view loaded";
    if (view_busy_) {
        int rows = region() ? region()->height : 1;
        int percent = std::min(100, (int)(100.0 * view_rows_done_ / std::max(1, rows)));
        text += "\nLoading: " + st_.view.describe() + " (" + std::to_string(percent) + "%)";
    }
    return text;
}

void App::show_base_from_sheet()
{
    note("TIFF page upload");
    const Region *r = region();
    if (!r || img_.sheet.px.empty() || !base_.ready()) return;
    view_cancel_->store(true);
    int gen = ++view_gen_;
    view_busy_ = false;
    if (st_.view.clahe) {
        const std::string key = "sheet|clahe64-v2";
        auto hit = view_cache_.find(key);
        if (hit != view_cache_.end()) {
            publish_view(hit->second, st_.view);
            return;
        }
        auto out = std::make_shared<Gray8>(img_.sheet);
        auto valid = std::make_shared<Gray8>(img_.valid);
        /* CT coverage and annotation eligibility are different masks. The
         * contrast toggle must preserve CT outside the annotation mask. */
        for (size_t i = 0; i < out->px.size(); i++) valid->px[i] = out->px[i] != 0;
        view_cancel_ = std::make_shared<std::atomic<bool>>(false);
        auto cancel = view_cancel_;
        ViewSpec spec = st_.view;
        view_busy_ = true;
        view_rows_done_ = 0;
        viewer_.post([this, gen, out, valid, cancel, spec, key] {
            std::string err;
            bool ok = clahe_display(*out, *valid, *cancel, [this, gen](int, int rows) {
                if (gen == view_gen_) view_rows_done_ += rows;
            }, err);
            ui_post([this, gen, out, ok, err, key, spec] {
                if (gen != view_gen_) return;
                view_busy_ = false;
                if (!ok) {
                    if (img_.view_ready) st_.view = img_.view_spec;
                    if (err != "cancelled") message("CLAHE: " + err, true);
                    return;
                }
                view_cache_[key] = out;
                view_cache_order_.push_back(key);
                /* Keep the previous texture until all transformed rows are
                 * ready: a turned piece can read rows outside a ready band. */
                publish_view(out, spec);
                log_line("view " + spec.describe() + " clip=2 tile=64 native pixels (display only)");
            });
        });
        return;
    }
    publish_view(nullptr, st_.view);
}

void App::request_view()
{
    note("view " + st_.view.describe());
    const Region *r = region();
    if (!r || !base_.ready()) return;
    st_.view.k = std::min(std::max(st_.view.k, -r->centre), r->depth - 1 - r->centre);
    if (st_.view.filter == "sheet") { show_base_from_sheet(); return; }
    std::string key = std::to_string(st_.view.k) + "|" + st_.view.mode + "|" + std::to_string(st_.view.w) + "|" + st_.view.filter + "|" + st_.view.contrast + (st_.view.clahe ? "|clahe64" : "|original");
    view_cancel_->store(true);
    int gen = ++view_gen_;
    auto hit = view_cache_.find(key);
    if (hit != view_cache_.end()) {
        view_busy_ = false;
        publish_view(hit->second, st_.view);
        return;
    }
    view_cancel_ = std::make_shared<std::atomic<bool>>(false);
    auto cancel = view_cancel_;
    auto out = std::make_shared<Gray8>();
    view_busy_ = true;
    view_rows_done_ = 0;
    ViewSpec spec = st_.view;
    Region rr = *r;
    auto valid = std::make_shared<Gray8>(img_.valid);
    int region_gen = region_gen_;
    std::shared_ptr<Stack> stack = img_.stack;
    bool win_ready = img_.stack_win_ready;
    float win[2] = {img_.stack_win[0], img_.stack_win[1]};
    double center_x=cv_.cx,cxv=cv_.cy;cv_.layout.to_source(center_x,cxv,true);
    viewer_.post([this, gen, region_gen, cancel, out, spec, rr, valid, stack, win_ready, win, cxv, key]() mutable {
        if (*cancel) return;
        double t_start = now_s();
        std::string err;
        if (!stack) {
            stack = std::make_shared<Stack>();
            if (!stack->open_pack(rr.dir, root_, rr.depth, rr.height, rr.width, err)) {   /* stack.npy or a window */
                ui_post([this, gen, err] { if (gen == view_gen_) {
                    view_busy_ = false;
                    if (img_.view_ready) st_.view = img_.view_spec;
                    message("depth views: " + err, true);
                } });
                return;
            }
            ui_post([this, stack, region_gen] { if (region_gen == region_gen_) img_.stack = stack; });
        }
        if (spec.contrast == "auto" && !win_ready) {
            stack_window(*stack, *valid, win);
            float a = win[0], b = win[1];
            ui_post([this, a, b, region_gen] {
                if (region_gen != region_gen_) return;
                img_.stack_win[0] = a; img_.stack_win[1] = b; img_.stack_win_ready = true;
            });
        }
        bool ok = compute_view(*stack, *valid, rr.centre, spec, win, *out, *cancel,
                               [this, gen](int, int rows) {
                                   if (gen == view_gen_) view_rows_done_ += rows;
                               },
                               err, 8, (int)std::max(0.0, cxv));
        double ms = (now_s() - t_start) * 1000;
        ui_post([this, gen, ok, err, out, key, ms, spec] {
            if (gen != view_gen_) return;
            view_busy_ = false;
            if (!ok) {
                if (img_.view_ready) st_.view = img_.view_spec;
                if (err != "cancelled") message("view: " + err, true);
                return;
            }
            publish_view(out, spec);
            log_line("view " + spec.describe() + " of " + std::to_string(out->w) + " x " + std::to_string(out->h) + " in " + std::to_string((int)ms) + " ms");
            view_cache_[key] = out;
            view_cache_order_.erase(std::remove(view_cache_order_.begin(), view_cache_order_.end(), key), view_cache_order_.end());
            view_cache_order_.push_back(key);
            size_t bytes = 0;
            for (auto &kv : view_cache_) bytes += kv.second->px.size();
            while (view_cache_order_.size() > 1 && bytes > (size_t)1200 << 20) {   /* at most ~1.2 GB of cached views */
                auto it = view_cache_.find(view_cache_order_.front());
                if (it != view_cache_.end()) { bytes -= it->second->px.size(); view_cache_.erase(it); }
                view_cache_order_.erase(view_cache_order_.begin());
            }
        });
    });
}

/* a checked preview whose own ink job has not finished: the close-up's ink from its chain (the CT draft's maps/ink.tif,
   made BEFORE staging) placed where the close-up's fragment sits (2026-11-05, the user: "why I'm not getting any damned ink
   half the time": a preview's ink job queues for a GPU after staging, up to ~30 min in a burst of close-ups).  The fragment
   shows the close-up's window [x0, x1) x [y0, y1) (state.json "window") at its crop; the placement is used only when the
   draft's CT there matches the preview's CT (r >= 0.9 on >= 500 samples), so a turned or moved preview never gets
   misplaced ink.  Reads files: the loader thread only. */
static const std::string kProvisionalInk = "provisional-ink:";   /* img_.overlay_path of a preview showing it */
static bool closeup_provisional_ink(const std::string &ws_dir, const Region &preview, Gray8 &out, std::string &err)
{
    if (preview.preview_id.empty() || ws_dir.empty()) return false;
    const std::string cdir = join_path(join_path(ws_dir, "closeups"), preview.preview_id);
    const std::string draft = join_path(join_path(cdir, "ct_previews"), preview.preview_id);
    const std::string ink = join_path(join_path(draft, "maps"), "ink.tif");
    if (!file_exists(ink)) return false;
    std::string text; Json st;
    if (!read_file(join_path(cdir, "state.json"), text) || orch::json_parse(text, st)) return false;
    const Json *win = st.get("window");
    if (!win || win->type != Json::Array || win->a.size() != 4) return false;
    const int wx0 = (int)win->a[0].n, wy0 = (int)win->a[1].n, wx1 = (int)win->a[2].n, wy1 = (int)win->a[3].n;
    std::vector<Fragment> frags; std::string ferr;
    if (!load_fragments(preview.dir, frags, ferr)) return false;
    const Fragment *cu = nullptr;
    for (const auto &f : frags) if (f.closeup == preview.preview_id) { cu = &f; break; }
    if (!cu) return false;
    const int cw = cu->crop.x1 - cu->crop.x0, ch = cu->crop.y1 - cu->crop.y0;
    if (cw != wx1 - wx0 || ch != wy1 - wy0 || cw <= 0 || ch <= 0) { err = "close-up window and fragment differ"; return false; }
    Gray8 src, ct_draft, ct_prev;
    if (!tiff_read_gray8(ink, src, err) || !tiff_read_gray8(join_path(draft, "sheet_ct.tif"), ct_draft, err) ||
        !tiff_read_gray8(join_path(preview.dir, "sheet_ct.tif"), ct_prev, err)) return false;
    if (ct_draft.w != src.w || ct_draft.h != src.h || ct_prev.w != preview.width || ct_prev.h != preview.height) return false;
    /* the same papyrus under both: Pearson r of the two CTs on a sample grid of the fragment */
    double n = 0, sa = 0, sb = 0, saa = 0, sbb = 0, sab = 0;
    const int step = std::max(1, (int)std::sqrt((double)cw * ch / 6000.0));
    for (int y = 0; y < ch; y += step) for (int x = 0; x < cw; x += step) {
        const int sx = wx0 + x, sy = wy0 + y, dx = cu->crop.x0 + x, dy = cu->crop.y0 + y;
        if (sx < 0 || sy < 0 || sx >= src.w || sy >= src.h || dx < 0 || dy < 0 || dx >= ct_prev.w || dy >= ct_prev.h) continue;
        const double a = ct_draft.px[(size_t)sy * ct_draft.w + sx], b = ct_prev.px[(size_t)dy * ct_prev.w + dx];
        if (a == 0 || b == 0) continue;
        n += 1; sa += a; sb += b; saa += a * a; sbb += b * b; sab += a * b;
    }
    const double va = saa - sa * sa / std::max(n, 1.0), vb = sbb - sb * sb / std::max(n, 1.0);
    const double r = n >= 500 && va > 0 && vb > 0 ? (sab - sa * sb / n) / std::sqrt(va * vb) : 0;
    if (r < 0.9) { err = "the close-up's CT does not match the preview there (r " + std::to_string(r) + ")"; return false; }
    out.w = preview.width; out.h = preview.height; out.px.assign((size_t)out.w * out.h, 0);
    for (int y = 0; y < ch; y++) {
        const int sy = wy0 + y, dy = cu->crop.y0 + y;
        if (sy < 0 || sy >= src.h || dy < 0 || dy >= out.h) continue;
        for (int x = 0; x < cw; x++) {
            const int sx = wx0 + x, dx = cu->crop.x0 + x;
            if (sx < 0 || sx >= src.w || dx < 0 || dx >= out.w) continue;
            out.px[(size_t)dy * out.w + dx] = src.px[(size_t)sy * src.w + sx];
        }
    }
    return true;
}

void App::request_overlay()
{
    note("map");
    const Region *r = region();
    if (!r) return;
    const ViewSpec &shown = img_.view_ready ? img_.view_spec : st_.view;
    int depth = shown.filter == "sheet" ? 0 : shown.k;
    const MapItem *m = st_.overlay_on ? resolve_overlay(img_.maps, st_.overlay, depth) : nullptr;
    std::string path = m ? m->path : "";
    /* a checked preview whose ink job has not finished: the close-up's own ink until then (closeup_provisional_ink) */
    const bool provisional = !m && st_.overlay_on && !r->preview_id.empty() && ovl_provisional_failed_ != r->preview_id;
    if (provisional) path = kProvisionalInk + r->preview_id;
    if (path == img_.overlay_path) return;
    img_.overlay_path = path;
    int gen = ++ovl_gen_;
    if (path.empty()) { overlay_layer_.release(); overlay_level_.release(); ovl_busy_ = false; return; }
    ovl_busy_ = true;
    int W = r->width, H = r->height;
    Region preview = provisional ? *r : Region();
    std::string ws = ws_dir_;
    /* the levelling field (ann_level.h) is the map's own: computed with it here, whatever the toggle says, so key G acts
       at once.  Its scales are physical: the scroll's voxel size, looked up on the loader thread when not yet known. */
    const std::vector<Turn> turns = r->turns;
    const std::string scroll = r->scroll, root = root_;
    std::string vsrc;
    const double um_known = voxel_for(scroll, vsrc);
    loader_.post([this, gen, path, W, H, provisional, preview, ws, turns, scroll, root, um_known] {
        auto img = std::make_shared<Gray8>();
        std::string err;
        bool ok = provisional ? closeup_provisional_ink(ws, preview, *img, err) : tiff_read_gray8(path, *img, err);
        if (provisional && !ok) {                         /* nothing to show yet: the notice says so, no retries */
            std::string id = preview.preview_id;
            ui_post([this, gen, id, err] {
                if (gen != ovl_gen_) return;
                ovl_busy_ = false;ovl_provisional_failed_ = id;img_.overlay_path.clear();overlay_layer_.release();overlay_level_.release();
                if (!err.empty()) log_line("provisional ink for " + id + ": " + err);
            });
            return;
        }
        if (ok && (img->w != W || img->h != H)) {         /* the explorer places a smaller map at the origin */
            Gray8 fit;
            fit.w = W; fit.h = H;
            fit.px.assign((size_t)W * H, 0);
            for (int y = 0; y < std::min(H, img->h); y++)
                std::memcpy(&fit.px[(size_t)y * W], &img->px[(size_t)y * img->w], (size_t)std::min(W, img->w));
            *img = std::move(fit);
        }
        /* the ink display of record's levels: the map's median and 99.9th percentile over its nonzero (on-sheet) pixels,
         * every pixel, here on the loader thread */
        float lo = 0.0f, hi = 1.0f;
        if (ok) display_levels(*img, nullptr, 50.0, 99.9, lo, hi);
        std::shared_ptr<LevelField> field;
        if (ok) {
            double um = um_known;
            if (!(um > 0) && !scroll.empty()) { std::string s; um = scroll_voxel_um(root, scroll, s); }
            field = level_of(*img, turns, um);
        }
        ui_post([this, gen, img, ok, err, path, lo, hi, field] {
            if (gen != ovl_gen_) return;
            ovl_busy_ = false;
            const Region *r = region();
            if (!r) return;
            if (!ok) { message("map: " + err, true); img_.overlay_path.clear(); overlay_level_.release(); return; }
            std::string e;
            if (!overlay_layer_.ready() && !overlay_layer_.create(gpu_, r->width, r->height, TileLayer::VALUE, e)) { message(e, true); return; }
            img_.overlay = std::move(*img);
            img_.ink_lv[0] = lo;
            img_.ink_lv[1] = hi;
            upload_turned(gpu_, overlay_layer_, img_.overlay, r->turns, 0, r->height);
            overlay_layer_.finish_uploads(gpu_);
            img_.level = field;
            level_upload(gpu_, overlay_level_, field.get());
        });
    });
}

Json App::view_record() const
{
    const ViewSpec &shown = img_.view_ready ? img_.view_spec : st_.view;
    Json v = Json::object();
    v.set("k", Json::number(shown.filter == "sheet" ? 0 : shown.k));
    v.set("m", Json::string(shown.mode));
    v.set("w", Json::number(shown.w));
    v.set("f", Json::string(shown.filter));
    v.set("c", Json::string(shown.contrast));
    v.set("clahe", Json::boolean(shown.clahe));
    v.set("g", Json::number(std::round(st_.gain * 100) / 100));
    v.set("o", Json::number(std::round(st_.offset)));
    v.set("overlay", st_.overlay_on && !st_.overlay.empty() ? Json::string(st_.overlay) : Json());
    v.set("region", Json::string(img_.region.name));
    v.set("tool", Json::string("annotator.exe"));
    return v;
}

/* ---- painting -------------------------------------------------------------------- */

/* the pixels of a run list, and the runs with every box taken out (a box: [x0, x1) x [y0, y1); runs: x1 inclusive) */
static size_t runs_px(const std::vector<Run> &runs)
{
    size_t n = 0;
    for (const Run &r : runs) n += (size_t)(r.x1 - r.x0 + 1);
    return n;
}

static void clip_runs_out(std::vector<Run> &runs, const std::vector<Box> &holes)
{
    std::vector<Run> out;
    out.reserve(runs.size());
    std::vector<std::pair<int, int>> segs, nx;
    for (const Run &r : runs) {
        segs.assign(1, {r.x0, r.x1});
        for (const Box &h : holes) {
            if (r.y < h.y0 || r.y >= h.y1) continue;
            nx.clear();
            for (const auto &sg : segs) {
                if (sg.second < h.x0 || sg.first >= h.x1) { nx.push_back(sg); continue; }
                if (sg.first < h.x0) nx.push_back({sg.first, h.x0 - 1});
                if (sg.second >= h.x1) nx.push_back({h.x1, sg.second});
            }
            segs.swap(nx);
        }
        for (const auto &sg : segs) out.push_back(Run{r.y, sg.first, sg.second});
    }
    runs.swap(out);
}

void App::stroke_point(double x, double y, bool first)
{
    const Region *r = region();
    if (!r) return;
    if(x<0 || y<0 || x>=r->width || y>=r->height) { stroke_end(false); return; }
    if(live_.active && !cv_.layout.same_group(live_.lx,live_.ly,x,y)) { stroke_end(false); first=true; }
    if(!live_.active)first=true;
    if(r->pipeline_readonly || compare_mode_) {
        if(first) banner("This is a read-only review. Open the checked result to annotate it.",false);
        return;
    }
    if (!(layer_ == LAYER_BAD ? bad_ : labels_)->is_open() || !label_layer_.ready()) {   /* never silently (user 10-09) */
        if (first) banner(loading_ ? r->name + " is still loading: paint in a moment"
                                   : "painting is OFF on " + r->name + ": its labels did not load" +
                                         (labels_err_.empty() ? std::string() : " -- " + labels_err_), true);
        return;
    }
    if (region_retired_) {
        if (first) message(r->name + " is retired from the workspace: painting is off here (open another line)", true);
        return;
    }
    /* previews take INK labels (user 2026-10-09: "as close-ups are just geometry changes we want to be able to label them
       as they can reveal new ink"): the accept carries them into the line. Bad pixels go on the line once it is in. */
    if (!r->preview_id.empty() && layer_ == LAYER_BAD) {
        if (first) banner(r->name + " is a close-up PREVIEW: mark bad pixels on the line once it is accepted (ink labels paint here)", true);
        return;
    }
    /* 2026-10-09: strokes painted on a line whose pack and stroke log were being rewritten (a close-up accept) landed on
       the old papyrus and survived the accept's erase, off the new content. Painting waits for the line as it is now. */
    if (labels_elsewhere_) {
        if (first) banner("the stroke log of " + r->name + " changed outside this app: painting is off until the line is "
                          "reloaded (\"reload this line\" in the panel)", true);
        return;
    }
    std::string hold_id;
    bool hold_whole = false;
    std::vector<Box> held;
    if (accept_hold(r, hold_id, hold_whole, held) && hold_whole) {
        if (first) banner(r->preview_id == hold_id
                              ? "close-up " + hold_id + " is being accepted: this preview's strokes go into the line -- paint on "
                                "the line once it is in"
                              : "close-up " + hold_id + " is being packed into " + r->name + " right now: painting is off for a "
                                "minute or two; the line reloads by itself", true);
        return;
    }
    std::vector<Run> runs;
    float rad = std::max(0.5f, st_.brush);
    if (first) {
        live_ = Live();
        live_.active = true;
        live_.cls = st_.cls;
        live_.erase = erase_;
        live_.layer = layer_;
        segment_runs((float)x, (float)y, (float)x, (float)y, rad, r->width, r->height, runs);
    } else {
        segment_runs((float)live_.lx, (float)live_.ly, (float)x, (float)y, rad, r->width, r->height, runs);
    }
    live_.lx = x;
    live_.ly = y;
    if(!cv_.layout.empty()) {
        int part=cv_.layout.source_part(x,y);
        std::vector<Run> clipped;
        if(part>=0)for(const auto &p:cv_.layout.parts)if(p.group==cv_.layout.parts[(size_t)part].group)
            for(const Run &run:runs)if(run.y>=p.source.y0 && run.y<p.source.y1) {
                int a=std::max(run.x0,p.source.x0),b=std::min(run.x1,p.source.x1-1);
                if(a<=b)clipped.push_back({run.y,a,b});
            }
        runs.swap(clipped);
    }
    if (!held.empty() && !runs.empty()) {                 /* a queued accept: no paint in its box, the rest of the line takes it */
        std::vector<Box> disp;
        for (const Box &b : held)
            for (const Box &d : display_to_crop_rects(b, r->turns)) disp.push_back(d);
        size_t before = runs_px(runs);
        clip_runs_out(runs, disp);
        if (runs_px(runs) < before && !live_.held_said) {
            live_.held_said = true;
            banner("close-up " + hold_id + " is waiting to be packed into this box: no paint inside it until it is in "
                   "(the rest of the line takes strokes)", true);
        }
    }
    if (runs.empty()) return;
    st_.labels_on=true;
    if(st_.label_opacity<=0)st_.label_opacity=0.7f;
    if (live_.layer == LAYER_BAD) pyr_.set_runs(runs, 8, live_.erase ? 0 : 8);
    else pyr_.set_runs(runs, 7 | 32, live_.erase ? 0 : code_bits((uint8_t)live_.cls));
    Box b = runs_box(runs);
    label_layer_.upload_box(gpu_, pyr_.lv, b.x0, b.y0, b.x1, b.y1);
    if (live_.runs.empty()) live_.box = b;
    else { live_.box.x0 = std::min(live_.box.x0, b.x0); live_.box.y0 = std::min(live_.box.y0, b.y0); live_.box.x1 = std::max(live_.box.x1, b.x1); live_.box.y1 = std::max(live_.box.y1, b.y1); }
    live_.runs.insert(live_.runs.end(), runs.begin(), runs.end());
    if (live_.runs.size() > 20000) normalize_runs(live_.runs);
}

/* what an accept pending on this region holds (closeup_splice.py accept rewrites the box's columns and takes pieces off
   the strip): queued (accepted here, its job not yet running) -- the box's columns (a patch may grow rows) and the
   leaving pieces' crops, the rest of the line paints; running ("accepting": the erase, then the blit, a minute or two)
   -- the whole line, and the close-up's PREVIEW as long as either lasts (its strokes are carried into the line by the
   accept). An accept that failed says so in its error and holds nothing. Returns false when nothing is held. */
bool App::accept_hold(const Region *r, std::string &cid, bool &whole, std::vector<Box> &rects) const
{
    cid.clear();
    whole = false;
    rects.clear();
    if (!r) return false;
    for (const CloseupInfo &c : closeups_) {
        auto d = cu_decided_.find(c.id);
        bool running = c.state == "accepting";
        bool queued = c.state == "staged" && (c.accepted || (c.error.empty() && d != cu_decided_.end() && d->second == "accept"));
        if (!running && !queued) continue;
        bool on_preview = r->preview_id == c.id;
        /* The preview stays writable while the receipt itself is being flushed too.
         * Only the publication's explicit label handoff excludes its editor. */
        if (on_preview && (c.accepted || queued) && !c.finalizing && c.state!="accepted") continue;
        bool on_line = c.line == r->name || std::find(c.lines.begin(), c.lines.end(), r->name) != c.lines.end();
        if (!on_preview && !on_line) continue;
        cid = c.id;
        if (running || on_preview || c.finalizing || (c.accepted && !c.error.empty())) { whole = true; return true; }
        if (c.line == r->name) rects.push_back(Box{c.rect.x0, 0, c.rect.x1, r->height});
        for (const Fragment &f : frags_)
            if (std::find(c.drop.begin(), c.drop.end(), f.piece) != c.drop.end()) rects.push_back(f.crop);
    }
    return !cid.empty();
}

/* a closeup_splice.py command for one close-up as an orchestrator job, answered on the canvas either way */
void App::closeup_cmd(const std::vector<std::string> &args, const std::string &what)
{
    Json job=closeup_job(root_, args, "annotator: close-up " + (args.size() > 1 ? args[1] : std::string()) + " " + what, 4);
    if(!args.empty() && args[0]=="cancel") {
        Json resources=Json::object();resources.set("mem_gb",Json::number(1));resources.set("threads",Json::number(1));
        resources.set("gpu",Json::string("none"));job.set("resources",resources);job.set("priority",Json::number(100));
    }
    orch_.submit(job,
                 [this, what](int64_t id, std::string e) {
                     ui_post([this, id, e, what] {
                         if (id > 0) {
                             watched_jobs_.push_back(id);
                             banner(what + ": queued (orchestrator job " + std::to_string(id) + ")", false);
                         } else {
                             banner(what + " NOT queued -- the orchestrator refused it: " + e, true, 12.0);
                         }
                     });
                 });
}

void App::return_to_line()
{
    std::string source=source_line();
    cu_repair_id_.clear();cu_repair_region_.clear();
    workflow_clear();compare_stop();
    if (region() && region()->name!=source && ws_.find(source)) {return_line_=source;open_region(source);}
}

void App::workflow_selection(bool whole)
{
    const Region *r=region(); if(!r) return;
    Box b=whole?Box{0,0,r->width,r->height}:workflow_piece_box(frags_,cu_piece_,r->width,r->height);
    if(b.x1<=b.x0 || b.y1<=b.y0){banner("Choose a piece on this line first.",true);return;}
    int minimum=!cu_repair_id_.empty() || cu_operation_==3?16:256;
    if(!whole) {
        if(b.x1-b.x0<minimum){int mid=(b.x0+b.x1)/2;b.x0=std::max(0,std::min(r->width-minimum,mid-minimum/2));b.x1=std::min(r->width,b.x0+minimum);}
        if(b.y1-b.y0<minimum){int mid=(b.y0+b.y1)/2;b.y0=std::max(0,std::min(r->height-minimum,mid-minimum/2));b.y1=std::min(r->height,b.y0+minimum);}
    }
    workflow_select(b);
}

void App::workflow_select(const Box &asked)
{
    const Region *r=region(); if(!r) return;
    Box b{std::max(0,asked.x0),std::max(0,asked.y0),std::min(r->width,asked.x1),std::min(r->height,asked.y1)};
    int minimum=!cu_repair_id_.empty() || cu_operation_==3?16:256;
    if(b.x1-b.x0<minimum || b.y1-b.y0<minimum) {banner("The selected box is too small.",true);return;}
    stroke_end(false); painting_=cand_drag_=cand_mode_=cu_mode_=defect_mode_=false;
    workflow_selected_=true;workflow_rect_=b;workflow_line_=r->name;
    workflow_panel_target_=2;
    cu_new_=cu_repair_id_.empty();
    banner("Close-up selected. Start it in the panel, or clear with Esc.",false);
}

void App::workflow_clear()
{
    workflow_selected_=false;workflow_line_.clear();
    cand_drag_=cand_mode_=cu_mode_=defect_mode_=false;
    confirm_closeup_.clear();
}

void App::workflow_start()
{
    if(!workflow_selected_ || !region() || region()->name!=workflow_line_) return;
    std::string msg;
    bool ok=closeup_request(workflow_rect_,msg);
    if(ok)workflow_selected_=false;
    banner(msg,!ok);
}

void App::workflow_selection_panel()
{
    if(!workflow_selected_) return;
    ImGui::PushID("closeup_selection");
    ImGui::TextWrapped("Selected: %d x %d px on %s. Not started.",workflow_rect_.x1-workflow_rect_.x0,
                       workflow_rect_.y1-workflow_rect_.y0,workflow_line_.c_str());
    ImGui::BeginDisabled(!region() || region()->name!=workflow_line_);
    std::string start=!cu_repair_id_.empty()?"Start Quadribbon repair":std::string("Start ")+closeup_operation_name(closeup_operations[cu_operation_]);
    if(panel_button(start.c_str(),"selection_start")) { workflow_start();cu_new_=false; }
    ImGui::EndDisabled();
    ImGui::SameLine();if(panel_button("Clear (Esc)","selection_clear"))workflow_clear();
    ImGui::PopID();
}

bool App::closeup_related(const CloseupInfo &c) const
{
    if (!closeup_visible(c)) return false;
    const Region *r=region();if(!r)return false;
    const std::string source=source_line();
    if(c.line==source || c.line==r->name || c.id==r->preview_id || c.line==r->preview_line || c.line==r->pipeline_source)return true;
    if(std::find(c.lines.begin(),c.lines.end(),source)!=c.lines.end())return true;
    for(const auto &s:explorations_) if(s.str("id")==r->exploration_id && s.str("line")==c.line)return true;
    return false;
}

bool App::closeup_visible(const CloseupInfo &c) const
{
    return c.state!="discarded" && !c.hidden && !cu_hidden_.count(c.id);
}

void App::closeup_remove(const CloseupInfo &c)
{
    if (c.state!="accepted") { closeup_step("discard",c);return; }
    Json review=Json::object();review.set("hidden",Json::boolean(true));
    if (!write_atomic(join_path(join_path(join_path(ws_dir_,"closeups"),c.id),"review.json"),review.dump(true))) {
        banner("Could not save the removal. This result is still listed.",true);return;
    }
    cu_hidden_[c.id]=true;
    history_writer_.post({ws_dir_,c.id,"hidden"});
    if (cu_focus_==c.id) cu_focus_.clear();
    banner("Removed from close-ups. The applied line and its saved versions are retained.",false);
}

void App::purge_begin()
{
    purge_=PurgeRun();
    purge_.phase="planning";
    purge_.plan=join_path(join_path(join_path(ws_dir_,"closeups"),"purge"),"plan_"+utc_compact()+".json");
    purge_submit(closeup_job(root_,{"purge-removed","--plan",purge_.plan},"annotator: count the removed close-ups to delete",2),true);
}

void App::purge_submit(Json spec, bool plan)
{
    Json tags=Json::array();
    for (const char *t:{"annotator","closeup","purge-removed",plan?"plan":"apply"}) tags.push(Json::string(t));
    spec.set("tags",tags);
    last_closeup_argv_.clear();
    if (const Json *argv=spec.get("argv")) for (const Json &a:argv->a) last_closeup_argv_+=a.s+" ";
    std::string path=purge_.plan;
    orch_.submit(spec,[this,plan,path](int64_t jid,std::string e) {
        ui_post([this,plan,path,jid,e] {
            if (purge_.plan!=path) return;                /* a newer run */
            if (jid<=0) { purge_.phase="error";purge_.error="The job could not be queued: "+e;return; }
            (plan?purge_.plan_job:purge_.apply_job)=jid;
            watched_jobs_.push_back(jid);
        });
    });
}

void App::purge_poll()
{
    bool plan=purge_.phase=="planning";
    int64_t jid=plan?purge_.plan_job:purge_.phase=="deleting"?purge_.apply_job:0;
    if (!jid || purge_.reading) return;
    if (jid!=kTestJob) {
        const OrchJob *job=nullptr;
        for (const auto &j:orch_jobs_) if (j.id==jid) job=&j;
        if (!job || !job->finished()) return;
        if (job->state!="succeeded") {
            purge_.phase="error";
            purge_.error="Job "+std::to_string(jid)+" "+job->state+(job->reason.empty()?"":": "+job->reason)+
                (plan?". Nothing was deleted.":". Some close-ups may be deleted; see "+purge_.plan+".done.json");
            return;
        }
    }
    purge_.reading=true;
    std::string path=plan?purge_.plan:purge_.plan+".done.json";
    decisions_.post([this,plan,path] {
        std::string text;Json doc;
        bool ok=read_file(path,text) && !orch::json_parse(text,doc);
        ui_post([this,plan,path,ok,doc] {
            if (path!=(plan?purge_.plan:purge_.plan+".done.json")) return;
            purge_.reading=false;
            if (!ok) { purge_.phase="error";purge_.error="Could not read "+path;return; }
            const Json *kept=doc.get("skipped");
            purge_.kept=kept?(long long)kept->a.size():0;
            if (plan) {
                const Json *t=doc.get("totals");
                if (!t) { purge_.phase="error";purge_.error="The plan has no totals: "+path;return; }
                purge_.closeups=t->i64("closeups");purge_.lines=t->i64("lines");purge_.files=t->i64("files");
                purge_.live=t->i64("live_jobs");purge_.bytes=t->num("bytes",0);
                purge_.phase="confirm";
            } else {
                const Json *gone=doc.get("deleted");
                purge_.deleted=gone?(long long)gone->a.size():0;purge_.bytes=0;
                if (gone) for (const Json &d:gone->a) purge_.bytes+=d.num("bytes",0);
                purge_.phase="done";
                char gb[32];std::snprintf(gb,sizeof gb,"%.1f GB",purge_.bytes/1e9);
                banner("Deleted "+std::to_string(purge_.deleted)+(purge_.deleted==1?" removed close-up (":" removed close-ups (")+gb+").",false);
            }
        });
    });
}

void App::purge_popup()
{
    purge_poll();
    ImGui::SetNextWindowSize(ImVec2(400*dpi_,0),ImGuiCond_Always);
    if (!ImGui::BeginPopupModal("Delete removed close-ups",nullptr,ImGuiWindowFlags_AlwaysAutoResize)) return;
    char gb[32];std::snprintf(gb,sizeof gb,"%.1f GB",purge_.bytes/1e9);
    int64_t jid=purge_.phase=="planning"?purge_.plan_job:purge_.apply_job;
    const OrchJob *job=nullptr;
    for (const auto &j:orch_jobs_) if (j.id==jid) job=&j;
    auto count=[](long long n,const char *one,const char *many) { return std::to_string(n)+" "+(n==1?one:many); };
    std::string kept=purge_.kept?" Kept back: "+count(purge_.kept,"removed close-up","removed close-ups")+
        " that a kept close-up names, or whose folders hold a link.":"";
    bool close=false;
    if (purge_.phase=="planning" || purge_.phase=="deleting") {
        ImGui::TextWrapped("%s%s...",purge_.phase=="planning"?"Counting the removed close-ups and their size":
                           "Deleting the removed close-ups",jid>0?(" (orchestrator job "+std::to_string(jid)+")").c_str():"");
        if (job && job->progress>=0) ImGui::ProgressBar((float)std::min(1.0,job->progress),ImVec2(-1,4*dpi_),"");
        ImGui::TextDisabled("Closing this keeps the job running.");
        close=panel_button("Close","cu_purge_close");
    } else if (purge_.phase=="confirm" && !purge_.closeups) {
        ImGui::TextWrapped("Nothing to delete: there are no removed close-ups.%s",kept.c_str());
        close=panel_button("Close","cu_purge_close");
    } else if (purge_.phase=="confirm") {
        ImGui::TextWrapped("Delete %s on %s? %s in %s.",count(purge_.closeups,"removed close-up","removed close-ups").c_str(),
                           count(purge_.lines,"line","lines").c_str(),gb,count(purge_.files,"file","files").c_str());
        if (purge_.live) ImGui::TextWrapped("%s of theirs %s cancelled first.",count(purge_.live,"unfinished job","unfinished jobs").c_str(),
                                            purge_.live==1?"is":"are");
        ImGui::TextWrapped("Each one's folders, its preview and the labels drawn on it are deleted. Accepted close-ups "
                           "stay, also those removed from the list: their lines are built from them.%s This cannot be undone.",
                           kept.c_str());
        if (panel_button(("Delete "+count(purge_.closeups,"close-up","close-ups")).c_str(),"cu_purge_apply")) {
            purge_.phase="deleting";
            purge_submit(closeup_job(root_,{"purge-removed","--apply",purge_.plan},
                                     "annotator: delete "+std::to_string(purge_.closeups)+" removed close-ups",2),false);
        }
        ImGui::SameLine();
        if (panel_button("Not now","cu_purge_keep")) { purge_.phase.clear();close=true; }
    } else if (purge_.phase=="done") {
        ImGui::TextWrapped("Deleted %s (%s).%s",count(purge_.deleted,"removed close-up","removed close-ups").c_str(),gb,kept.c_str());
        close=panel_button("Close","cu_purge_close");
    } else if (purge_.phase=="error") {
        ImGui::TextWrapped("%s",purge_.error.c_str());
        close=panel_button("Close","cu_purge_close");
    } else close=true;
    if (close) ImGui::CloseCurrentPopup();
    ImGui::EndPopup();
}

void App::workflow_progress(const Json &p,const std::string &id)
{
    if(!st_.pipeline_progress)return;
    if(const Json *steps=p.get("stages")) for(const auto &entry:steps->o) {
        const Json &v=entry.second;
        if(v.str("state")=="complete") ImGui::TextDisabled("%s: complete (%.1f min)",entry.first.c_str(),v.num("seconds")/60.);
    }
    const OrchJob *active=nullptr;
    for(const auto &j:orch_jobs_) if(j.has_tag(id) && (j.state=="running" || j.state=="queued" || j.state=="held")) {
        if(!active || j.state=="running" || (active->state!="running" && j.id<active->id)) active=&j;
    }
    if(active) {
        ImGui::TextWrapped("%s",active->summary.c_str());
        if(!active->status.empty()) ImGui::TextWrapped("%s",active->status.c_str());
        if(!active->reason.empty()) ImGui::TextWrapped("%s",active->reason.c_str());
        if(active->progress>=0) ImGui::ProgressBar((float)active->progress,ImVec2(-1,5*dpi_),"");
        bool estimated=false;
        if(const Json *estimates=p.get("estimates"))for(const auto &entry:estimates->o)if(active->has_tag(entry.first)) {
            ImGui::TextWrapped("%s: typically %.1f min (%d completed runs; approximate).",entry.first.c_str(),
                entry.second.num("seconds")/60.,(int)entry.second.num("samples"));estimated=true;
        }
        if(!estimated)ImGui::TextDisabled("No comparable completed timing yet.");
    }
}

void App::compare_stop()
{
    ++compare_gen_;compare_cancel_->store(true);compare_mode_=0;compare_busy_=false;
    compare_stack_.reset();compare_sheet_.reset();compare_valid_.reset();compare_layer_.release();compare_k_=999;
    compare_error_.clear();compare_note_.clear();compare_positioned_=compare_linked_=false;
    pair_unsnapped_.clear();pair_snapped_.clear();pair_confirm_.clear();
    ++compare_ovl_gen_;compare_ovl_busy_=false;compare_overlay_.release();compare_level_.release();compare_overlay_path_.clear();compare_maps_.clear();
    orig_stop();
    review_cid_.clear();                                  /* leaving the view ends a single close-up's review too */
}

/* the Before side's CT page, coverage and depth stack (and, for a close-up | snapped pair, its ink maps), read on the
   loader thread */
void App::compare_load_before(const Region &prior, int gen, bool with_maps)
{
    loader_.post([this,prior,gen,with_maps] {
        auto sheet=std::make_shared<Gray8>(),valid=std::make_shared<Gray8>();auto stack=std::make_shared<Stack>();
        std::string err;
        bool ok=tiff_read_gray8(join_path(prior.dir,"sheet_ct.tif"),*sheet,err) &&
                png_read_gray8(join_path(prior.dir,"valid.png"),*valid,err);
        std::string stack_error;
        if (!stack->open_pack(prior.dir,root_,prior.depth,prior.height,prior.width,stack_error)) stack.reset();
        auto maps=std::make_shared<std::vector<MapItem>>();
        if (with_maps) *maps=region_maps(prior);
        ui_post([this,gen,sheet,valid,stack,ok,err,maps] {
            if(gen!=compare_gen_)return;compare_busy_=false;
            compare_maps_=*maps;
            if(!ok) {compare_error_=err;banner("Comparison: "+err,true);return;}
            compare_sheet_=sheet;compare_valid_=valid;compare_stack_=stack;compare_view();
        });
    });
}

void App::compare_start(const std::string &path)
{
    compare_stop();int request=compare_gen_;
    loader_.post([this,path,request] {
        auto data=std::make_shared<CompareData>();std::string err;
        bool ok=data->load(path,err);
        ui_post([this,data,request,ok,err] {
            if(request!=compare_gen_)return;
            if(!ok) {banner(err,true);return;}
            const Region *before=ws_.find(data->before),*after=ws_.find(data->after);
            if(!before||!after) {banner("Both saved versions must be available to compare them.",true);return;}
            Region prior=*before;
            if(!region()||region()->name!=data->after)open_region(data->after);
            compare_data_=*data;compare_region_=prior;compare_mode_=2;compare_busy_=true;
            painting_=false;stroke_end(false);
            int gen=++compare_gen_;
            compare_load_before(prior,gen,true);          /* the original side with its ink too (2026-11-05) */
        });
    });
}

const CloseupInfo *App::closeup_by_id(const std::string &id) const
{
    for (const auto &c:closeups_) if (c.id==id) return &c;
    return nullptr;
}

/* the other half of a close-up | snapped pair: closeup_snap.py gives a snapped draft (operation "snap") its parent's line
   and box, and makes it after the parent staged, so the parent is the newest earlier close-up of that line and box that
   is not itself a snap; a parent's snapped draft is the newest later snap whose parent that is.  None when there is no
   pair (or a half was removed from Review). */
const CloseupInfo *App::snap_partner(const CloseupInfo &c) const
{
    auto same_box=[](const CloseupInfo &a,const CloseupInfo &b) {
        return a.line==b.line && a.rect.x0==b.rect.x0 && a.rect.y0==b.rect.y0 && a.rect.x1==b.rect.x1 && a.rect.y1==b.rect.y1;
    };
    auto listed=[this](const CloseupInfo &x) {
        auto d=cu_decided_.find(x.id);
        return !x.hidden && !cu_hidden_.count(x.id) && x.state!="discarded" && x.state!="discarding" &&
               !(d!=cu_decided_.end() && d->second=="discard");
    };
    auto parent_of=[&](const CloseupInfo &s) {
        const CloseupInfo *best=nullptr;
        for (const auto &p:closeups_) if (p.operation!="snap" && p.id<s.id && same_box(p,s) && (!best || p.id>best->id)) best=&p;
        return best;
    };
    if (!listed(c)) return nullptr;
    if (c.operation=="snap") { const CloseupInfo *p=parent_of(c); return p && listed(*p)?p:nullptr; }
    const CloseupInfo *best=nullptr;
    for (const auto &s:closeups_) if (s.operation=="snap" && listed(s) && same_box(s,c) && parent_of(s)==&c && (!best || s.id>best->id)) best=&s;
    return best;
}

/* the side by side: the unsnapped preview on the left (Before's place), the snapped one opened on the right */
void App::compare_pair_start(const CloseupInfo &unsnapped, const CloseupInfo &snapped)
{
    const Region *left=ws_.find(unsnapped.preview), *right=ws_.find(snapped.preview);
    if (!left || !right) {
        banner(std::string("Side by side needs both checked previews; the ")+(!left?"close-up's":"snapped draft's")+" is not ready yet.",true);
        return;
    }
    std::string unsnapped_id=unsnapped.id, snapped_id=snapped.id;   /* the references may move when Review refreshes */
    compare_stop();
    CompareData data;
    data.before=left->name;data.after=right->name;data.translate=true;
    if (left->has_page && right->has_page) { data.dx=(double)(right->page_x-left->page_x);data.dy=(double)(right->page_y-left->page_y); }
    Region prior=*left;
    if(!region()||region()->name!=right->name)open_region(right->name);
    compare_data_=data;compare_region_=prior;compare_mode_=2;compare_busy_=true;
    pair_unsnapped_=unsnapped_id;pair_snapped_=snapped_id;
    painting_=false;stroke_end(false);
    int gen=++compare_gen_;
    compare_load_before(prior,gen,true);
    orig_start(unsnapped);                                /* the ORIGINAL panel, once its comparison and line are read */
    log_line("side by side: "+prior.name+" | "+data.after);
}

/* the left preview's ink: the map the right side shows, resolved on the left preview's own maps (a map picked by name
   is matched by its name with the region swapped), at its own display levels (median .. 99.9th percentile) */
void App::compare_pair_overlay()
{
    if (!compare_mode_ || compare_busy_) return;          /* the before / after comparison's original side too */
    const ViewSpec &shown = img_.view_ready ? img_.view_spec : st_.view;
    int depth = shown.filter == "sheet" ? 0 : shown.k;
    const MapItem *m = st_.overlay_on ? resolve_overlay(compare_maps_, st_.overlay, depth) : nullptr;
    if (!m && st_.overlay_on && region()) {
        std::string swapped = st_.overlay;
        size_t at = swapped.find(region()->name);
        if (at != std::string::npos) swapped.replace(at, region()->name.size(), compare_region_.name);
        if (swapped != st_.overlay) m = resolve_overlay(compare_maps_, swapped, depth);
    }
    std::string path = m ? m->path : "";
    const bool provisional = !m && st_.overlay_on && !compare_region_.preview_id.empty();   /* its ink job is pending */
    if (provisional) path = kProvisionalInk + compare_region_.preview_id;
    if (path == compare_overlay_path_) return;
    compare_overlay_path_ = path;
    int gen = ++compare_ovl_gen_;
    if (path.empty()) { compare_overlay_.release(); compare_level_.release(); compare_ovl_busy_ = false; return; }
    compare_ovl_busy_ = true;
    int W = compare_region_.width, H = compare_region_.height;
    Region preview = compare_region_;
    std::string ws = ws_dir_;
    const std::vector<Turn> turns = compare_region_.turns;
    const std::string scroll = compare_region_.scroll, root = root_;
    std::string vsrc;
    const double um_known = scroll.empty() ? 0.0 : voxel_for(scroll, vsrc);
    loader_.post([this, gen, path, W, H, provisional, preview, ws, turns, scroll, root, um_known] {
        auto img = std::make_shared<Gray8>();
        std::string err;
        bool ok = provisional ? closeup_provisional_ink(ws, preview, *img, err) : tiff_read_gray8(path, *img, err);
        if (provisional && !ok) {                         /* nothing to show yet; the path stays, so no retries */
            ui_post([this, gen] { if (gen != compare_ovl_gen_) return; compare_ovl_busy_ = false; compare_overlay_.release(); compare_level_.release(); });
            return;
        }
        if (ok && (img->w != W || img->h != H)) {
            Gray8 fit;
            fit.w = W; fit.h = H;
            fit.px.assign((size_t)W * H, 0);
            for (int y = 0; y < std::min(H, img->h); y++)
                std::memcpy(&fit.px[(size_t)y * W], &img->px[(size_t)y * img->w], (size_t)std::min(W, img->w));
            *img = std::move(fit);
        }
        float lo = 0.0f, hi = 1.0f;
        if (ok) display_levels(*img, nullptr, 50.0, 99.9, lo, hi);
        std::shared_ptr<LevelField> field;
        if (ok) {
            double um = um_known;
            if (!(um > 0) && !scroll.empty()) { std::string s; um = scroll_voxel_um(root, scroll, s); }
            field = level_of(*img, turns, um);
        }
        ui_post([this, gen, img, ok, err, lo, hi, field] {
            if (gen != compare_ovl_gen_) return;
            compare_ovl_busy_ = false;
            if (!ok) { compare_error_ = "Close-up ink: " + err; compare_overlay_path_.clear(); compare_level_.release(); return; }
            std::string e;
            if (!compare_overlay_.ready() && !compare_overlay_.create(gpu_, compare_region_.width, compare_region_.height, TileLayer::VALUE, e)) {
                compare_error_ = e; return;
            }
            compare_ink_lv_[0] = lo; compare_ink_lv_[1] = hi;
            upload_turned(gpu_, compare_overlay_, *img, compare_region_.turns, 0, compare_region_.height);
            compare_overlay_.finish_uploads(gpu_);
            level_upload(gpu_, compare_level_, field.get());
            need_frames_ = std::max(need_frames_, 3);
        });
    });
}

/* the line's pieces under the box when the close-up was requested (request.json source_region: the line's region.json
   then) against now: a piece moved, added or gone there means the box no longer shows what was selected (another
   close-up applied over it).  Unknown (false) when the request does not record them. */
static bool box_pieces_changed(const std::string &request_json, const std::string &region_json, const Box &b)
{
    std::string t1, t2;
    Json rq, rg;
    if (!read_file(request_json, t1) || orch::json_parse(t1, rq)) return false;
    const Json *src = rq.get("source_region");
    const Json *then = src ? src->get("fragments") : nullptr;
    if (!then || then->type != Json::Array) return false;
    if (!read_file(region_json, t2) || orch::json_parse(t2, rg)) return true;
    const Json *now = rg.get("fragments");
    if (!now || now->type != Json::Array) return true;
    auto under = [&b](const Json &fs) {
        std::vector<std::string> keys;
        for (const Json &f : fs.a) {
            const Json *c = f.get("crop");
            if (!c || c->a.size() != 4 || c->a[2].n <= b.x0 || c->a[0].n >= b.x1 || c->a[3].n <= b.y0 || c->a[1].n >= b.y1) continue;
            std::string k;
            for (const char *field : {"crop", "source"})
                if (const Json *v = f.get(field)) for (const Json &e : v->a) k += std::to_string((long long)std::llround(e.n)) + ",";
            keys.push_back(k);
        }
        std::sort(keys.begin(), keys.end());
        return keys;
    };
    return under(*then) != under(*now);
}

/* the ORIGINAL panel: the close-up's request box of its line -- the CT page, coverage, depth stack and maps there only,
   read on the loader thread -- and, when it exists, the close-up's comparison (orig_link) */
void App::orig_start(const CloseupInfo &c)
{
    orig_stop();
    const Region *line = ws_.find(c.line);
    if (!line) { orig_.missing = "its line " + c.line + " is not in this workspace"; return; }
    const Box b{std::max(0, c.rect.x0), std::max(0, c.rect.y0), std::min(line->width, c.rect.x1), std::min(line->height, c.rect.y1)};
    if (b.x0 >= b.x1 || b.y0 >= b.y1) { orig_.missing = "its box lies outside its line"; return; }
    Region prior = *line;
    orig_.region = prior;
    orig_.box = b;
    orig_.cid = c.id;
    orig_.preview = c.preview;
    orig_.turns.clear();
    for (const Turn &t : prior.turns)                     /* a piece turned in place, wholly inside the box */
        if (t.x0 >= b.x0 && t.y0 >= b.y0 && t.x1 <= b.x1 && t.y1 <= b.y1) {
            Turn u = t;
            u.x0 -= b.x0; u.x1 -= b.x0; u.y0 -= b.y0; u.y1 -= b.y0;
            orig_.turns.push_back(u);
        }
    int gen = ++orig_.gen;
    orig_.loading = true;
    ctl_side_set_ = ctl_top_ = false;                     /* a new review: its window's side is chosen afresh */
    const std::string request = join_path(join_path(join_path(ws_dir_, "closeups"), c.id), "request.json");
    loader_.post([this, prior, b, gen, request] {
        auto sheet = std::make_shared<Gray8>(), valid = std::make_shared<Gray8>();
        auto stack = std::make_shared<Stack>();
        std::string err, stack_error;
        bool ok = tiff_read_gray8_rect(join_path(prior.dir, "sheet_ct.tif"), b.x0, b.y0, b.x1, b.y1, *sheet, err) &&
                  png_read_gray8_rect(join_path(prior.dir, "valid.png"), b.x0, b.y0, b.x1, b.y1, *valid, err);
        if (!stack->open_pack(prior.dir, root_, prior.depth, prior.height, prior.width, stack_error) || !stack->crop(b.x0, b.y0, b.x1, b.y1))
            stack.reset();
        auto maps = std::make_shared<std::vector<MapItem>>(region_maps(prior));
        const bool stale = box_pieces_changed(request, join_path(prior.dir, "region.json"), b);
        ui_post([this, gen, sheet, valid, stack, ok, err, maps, stale] {
            if (gen != orig_.gen) return;
            orig_.loading = false;
            if (!ok) { orig_.missing = "the line's CT under the box could not be read: " + err; return; }
            orig_.sheet = sheet; orig_.valid = valid; orig_.stack = stack; orig_.maps = *maps; orig_.stale = stale; orig_.on = true;
            need_frames_ = std::max(need_frames_, 3);
        });
    });
    orig_link(c);
}

/* the close-up's comparison (its after must be the close-up's preview, its before the line): the 1:1 fit of its chart
   onto the line, and the close-up's depth on the line (the median offset and sign of its anchors in the box).  Without
   it the ORIGINAL is the whole box at the open view's depth. */
void App::orig_link(const CloseupInfo &c)
{
    if (c.comparison.empty() || orig_.link_loading || orig_.has_link) return;
    const std::string path = c.comparison, after = c.preview, line = orig_.region.name, cid = c.id;
    const Region *pv = ws_.find(c.preview);
    const std::string pdir = pv ? pv->dir : std::string();
    const Box b = orig_.box;
    int gen = ++orig_.link_gen;
    orig_.link_loading = true;
    loader_.post([this, path, after, line, cid, pdir, b, gen] {
        auto data = std::make_shared<CompareData>();
        std::string err;
        const bool ok = data->load(path, err) && data->after == after && data->before == line;
        double ks = 1, kd = 0, xs = 1, xtx = 0, xty = 0, xres = 0;
        int xn = 0;
        std::string why;
        auto median = [](std::vector<double> &v) {
            std::nth_element(v.begin(), v.begin() + (ptrdiff_t)(v.size() / 2), v.end());
            return v[v.size() / 2];
        };
        if (ok) {
            std::vector<double> d, s;
            for (const CompareAnchor &a : data->anchors)
                if (a.bx >= b.x0 && a.bx < b.x1 && a.by >= b.y0 && a.by < b.y1) { d.push_back(a.depth); s.push_back(a.sign); }
            if (!d.empty()) { kd = median(d); ks = median(s) < 0 ? -1.0 : 1.0; }
            /* the chart: the close-up's own fragment of its preview (else the anchors that land in the box) */
            int cx0 = 0, cy0 = 0, cx1 = 0, cy1 = 0;
            bool chart = false;
            std::string text;
            Json rj;
            if (!pdir.empty() && read_file(join_path(pdir, "region.json"), text) && !orch::json_parse(text, rj))
                if (const Json *fr = rj.get("fragments"); fr && fr->type == Json::Array)
                    for (const Json &f : fr->a) {
                        const Json *cr = f.get("crop");
                        if (f.str("closeup") != cid || !cr || cr->a.size() != 4) continue;
                        cx0 = (int)cr->a[0].n; cy0 = (int)cr->a[1].n; cx1 = (int)cr->a[2].n; cy1 = (int)cr->a[3].n;
                        chart = true;
                    }
            std::vector<const CompareAnchor *> sel;
            for (const CompareAnchor &a : data->anchors)
                if (chart ? a.x >= cx0 && a.x < cx1 && a.y >= cy0 && a.y < cy1 : a.bx >= b.x0 && a.bx < b.x1 && a.by >= b.y0 && a.by < b.y1)
                    sel.push_back(&a);
            /* one scale (the median ratio of distances between anchor pairs, a spread-out subset) and its orientation (the
               median sign per axis), then one offset (medians): robust to the few anchors that matched far away */
            std::vector<const CompareAnchor *> sub;
            const size_t step = std::max<size_t>(1, sel.size() / 300);
            for (size_t i = 0; i < sel.size(); i += step) sub.push_back(sel[i]);
            std::vector<double> ratio;
            long long sxp = 0, sxn = 0, syp = 0, syn = 0;
            for (size_t i = 0; i < sub.size(); i++)
                for (size_t j = i + 1; j < sub.size(); j++) {
                    const double dx = sub[j]->x - sub[i]->x, dy = sub[j]->y - sub[i]->y;
                    const double ex = sub[j]->bx - sub[i]->bx, ey = sub[j]->by - sub[i]->by, da = std::hypot(dx, dy);
                    if (da > 200) ratio.push_back(std::hypot(ex, ey) / da);
                    if (std::fabs(dx) > 64) (dx * ex > 0 ? sxp : sxn)++;
                    if (std::fabs(dy) > 64) (dy * ey > 0 ? syp : syn)++;
                }
            if (sel.size() < 20 || ratio.empty()) why = "too few matched points between the close-up and the line";
            else if (sxp <= sxn || syp <= syn) why = "the close-up's chart is turned against the line";
            else {
                xs = median(ratio);
                if (xs < .8 || xs > 1.25) why = "the close-up's chart and the line differ in scale";
                else {
                    std::vector<double> tx, ty, r;
                    for (const CompareAnchor *a : sel) { tx.push_back(a->bx - xs * a->x); ty.push_back(a->by - xs * a->y); }
                    xtx = median(tx); xty = median(ty);
                    for (const CompareAnchor *a : sel) r.push_back(std::hypot(a->bx - (xs * a->x + xtx), a->by - (xs * a->y + xty)));
                    xres = median(r);
                    xn = (int)sel.size();
                }
            }
        }
        ui_post([this, data, ok, gen, ks, kd, xs, xtx, xty, xres, xn, why] {
            if (gen != orig_.link_gen) return;
            orig_.link_loading = false;
            if (!ok) return;
            orig_.data = *data; orig_.has_link = true; orig_.k_sign = ks; orig_.k_depth = kd;
            orig_.has_xform = why.empty(); orig_.xs = xs; orig_.xtx = xtx; orig_.xty = xty; orig_.xres = xres; orig_.xn = xn;
            orig_.xform_note = why.empty() ? std::string() : "shown whole: " + why;
            if (why.empty()) {
                char m[200];
                std::snprintf(m, sizeof m, "ORIGINAL 1:1: scale %.4f, offset %.1f %.1f, median residual %.1f px over %d anchors", xs, xtx, xty, xres, xn);
                log_line(m);
            }
            need_frames_ = std::max(need_frames_, 3);
        });
    });
}

void App::orig_stop()
{
    ++orig_.gen; ++orig_.ovl_gen; ++orig_.link_gen; orig_.cancel->store(true);
    orig_.on = orig_.loading = orig_.busy = orig_.ovl_busy = orig_.linked = orig_.positioned = orig_.stale = false;
    orig_.has_link = orig_.link_loading = orig_.has_xform = false;
    orig_.k_sign = 1; orig_.k_depth = 0; orig_.xs = 1; orig_.xtx = orig_.xty = orig_.xres = 0; orig_.xn = 0; orig_.xform_note.clear();
    orig_.box = Box(); orig_.turns.clear(); orig_.cid.clear(); orig_.preview.clear(); orig_.data = CompareData();
    orig_.layer.release(); orig_.overlay.release(); orig_.level.release();
    orig_.sheet.reset(); orig_.valid.reset(); orig_.stack.reset();
    orig_.maps.clear(); orig_.overlay_path.clear(); orig_.note.clear(); orig_.missing.clear();
}

/* where the ORIGINAL looks: the whole box, fitted in its panel; zoomed INTO the close-up (the open view's centre -> for a
   pair the close-up's page (compare_data_) -> the line, through the close-up's own comparison, landing in the box, at a
   zoom closer than the fit), the same papyrus of the box at the same scale, never past the box's edges.  Its picture at
   the matching depth, computed for the box only on the viewer thread. */
void App::orig_view()
{
    const bool pair = compare_mode_ == 2 && !pair_snapped_.empty(), single = !review_cid_.empty() && !compare_mode_;
    if (!orig_.on || !orig_show_ || !(pair || single) || !orig_.sheet || loading_) return;
    orig_overlay();
    const double bw = orig_.box.x1 - orig_.box.x0, bh = orig_.box.y1 - orig_.box.y0;
    CanvasView v = cv_;
    v.layout.clear();
    v.vx = cv_.vx - (pair ? 2 : 1) * cv_.vw; v.vy = cv_.vy; v.vw = cv_.vw; v.vh = cv_.vh;
    const double fit = .94 * std::min(v.vw / bw, v.vh / bh);
    v.cx = bw * .5; v.cy = bh * .5; v.zoom = fit; v.rot180 = cv_.rot180;      /* without the 1:1 fit: the whole box */
    bool one = false;
    orig_.note.clear();
    if (orig_.has_xform) {
        /* 1:1: the CLOSE-UP panel's centre (a pair: the snapped view's, on the close-up's page through compare_data_) through
           the chart's fit onto the line, at the close-up's zoom over the fit's scale -- so the box lies in its panel exactly
           where and as large as the chart lies in the CLOSE-UP panel, wherever the view is */
        double sx = cv_.cx, sy = cv_.cy;
        cv_.layout.to_source(sx, sy, true);
        if (region() && !region()->turns.empty()) {
            int ix = (int)std::lround(sx), iy = (int)std::lround(sy);
            turn_point(region()->turns, ix, iy);
            sx = ix; sy = iy;
        }
        ComparePoint mid;
        if (!pair || compare_data_.map(sx, sy, mid)) {
            if (pair) { sx = mid.x; sy = mid.y; }
            v.cx = orig_.xs * sx + orig_.xtx - orig_.box.x0;
            v.cy = orig_.xs * sy + orig_.xty - orig_.box.y0;
            v.zoom = cv_.zoom / orig_.xs;
            one = true;
        }
    } else if (!orig_.xform_note.empty()) orig_.note = orig_.xform_note;
    else if (!orig_.link_loading) orig_.note = "shown whole: 1:1 with the close-up once its comparison with the line is ready";
    orig_.viewport = v;
    orig_.positioned = true;
    orig_.linked = one;
    ViewSpec spec = img_.view_spec;
    spec.k = spec.filter == "sheet" ? 0 : (int)std::lround(spec.k * orig_.k_sign + orig_.k_depth);
    if (spec.filter != "sheet" && (spec.k < -orig_.region.centre || spec.k >= orig_.region.depth - orig_.region.centre)) {
        spec.k = std::clamp(spec.k, -orig_.region.centre, orig_.region.depth - orig_.region.centre - 1);
        orig_.note = "that depth is outside the line's stack: its nearest depth";
    }
    if (spec.filter != "sheet" && !orig_.stack) { spec.filter = "sheet"; spec.k = 0; orig_.note = "the line has no depth stack here: its CT page"; }
    if (orig_.busy) return;
    if (orig_.layer.ready() && orig_.spec == spec) return;
    orig_.busy = true;
    orig_.cancel->store(true);
    orig_.cancel = std::make_shared<std::atomic<bool>>(false);
    auto cancel = orig_.cancel; auto sheet = orig_.sheet, valid = orig_.valid; auto stack = orig_.stack;
    int gen = orig_.gen; const int centre = orig_.region.centre;
    viewer_.post([this, cancel, sheet, valid, stack, gen, centre, spec] {
        auto out = std::make_shared<Gray8>();
        std::string err;
        bool ok;
        if (spec.filter == "sheet") {
            *out = *sheet; Gray8 coverage = *valid;
            for (size_t i = 0; i < out->px.size(); i++) coverage.px[i] = out->px[i] != 0;
            ok = !spec.clahe || clahe_display(*out, coverage, *cancel, {}, err);
        } else {
            float win[2] = {0, 255};
            if (spec.contrast == "auto") stack_window(*stack, *valid, win);
            ok = compute_view(*stack, *valid, centre, spec, win, *out, *cancel, {}, err);
        }
        ui_post([this, gen, out, spec, ok, err] {
            if (gen != orig_.gen) return;
            orig_.busy = false;
            if (!ok) { orig_.note = err; return; }
            std::string e;
            if (!orig_.layer.ready() && !orig_.layer.create(gpu_, out->w, out->h, TileLayer::VALUE, e)) { orig_.note = e; return; }
            upload_turned(gpu_, orig_.layer, *out, orig_.turns, 0, out->h);
            orig_.layer.finish_uploads(gpu_);
            orig_.spec = spec;
            need_frames_ = std::max(need_frames_, 3);
        });
    });
}

/* the ORIGINAL's ink: the line's map that the open preview shows (by choice, or by name with the region swapped), at its
   own levels */
void App::orig_overlay()
{
    if (!orig_.on) return;
    const ViewSpec &shown = img_.view_ready ? img_.view_spec : st_.view;
    int depth = shown.filter == "sheet" ? 0 : shown.k;
    const MapItem *m = st_.overlay_on ? resolve_overlay(orig_.maps, st_.overlay, depth) : nullptr;
    if (!m && st_.overlay_on && region()) {
        std::string swapped = st_.overlay;
        size_t at = swapped.find(region()->name);
        if (at != std::string::npos) swapped.replace(at, region()->name.size(), orig_.region.name);
        if (swapped != st_.overlay) m = resolve_overlay(orig_.maps, swapped, depth);
    }
    std::string path = m ? m->path : "";
    if (path == orig_.overlay_path) return;
    orig_.overlay_path = path;
    int gen = ++orig_.ovl_gen;
    if (path.empty()) { orig_.overlay.release(); orig_.level.release(); orig_.ovl_busy = false; return; }
    orig_.ovl_busy = true;
    const Box b = orig_.box;                              /* the map under the box only (0 where the map is smaller) */
    const std::vector<Turn> oturns = orig_.turns;
    const std::string oscroll = region() ? region()->scroll : std::string(), oroot = root_;
    std::string ovsrc;
    const double oum = oscroll.empty() ? 0.0 : voxel_for(oscroll, ovsrc);
    loader_.post([this, gen, path, b, oturns, oscroll, oroot, oum] {
        auto img = std::make_shared<Gray8>();
        std::string err;
        bool ok = tiff_read_gray8_rect(path, b.x0, b.y0, b.x1, b.y1, *img, err);
        float lo = 0.0f, hi = 1.0f;                       /* the levels of what the panel shows: the box */
        if (ok) display_levels(*img, nullptr, 50.0, 99.9, lo, hi);
        std::shared_ptr<LevelField> field;                /* and its levelling: against the box's own floor */
        if (ok) {
            double um = oum;
            if (!(um > 0) && !oscroll.empty()) { std::string s; um = scroll_voxel_um(oroot, oscroll, s); }
            field = level_of(*img, oturns, um);
        }
        ui_post([this, gen, img, ok, lo, hi, field] {
            if (gen != orig_.ovl_gen) return;
            orig_.ovl_busy = false;
            if (!ok) { orig_.overlay_path.clear(); orig_.level.release(); return; }
            std::string e;
            if (!orig_.overlay.ready() && !orig_.overlay.create(gpu_, img->w, img->h, TileLayer::VALUE, e)) return;
            orig_.ink_lv[0] = lo; orig_.ink_lv[1] = hi;
            upload_turned(gpu_, orig_.overlay, *img, orig_.turns, 0, img->h);
            orig_.overlay.finish_uploads(gpu_);
            level_upload(gpu_, orig_.level, field.get());
            need_frames_ = std::max(need_frames_, 3);
        });
    });
}

/* opening a close-up to review it -- Open preview AND Previous / Next (2026-11-05, the user via 28: "No ORIGINAL panel"; Next
   had opened the bare preview): an undecided close-up | snapped pair opens side by side with its ORIGINAL; any other
   undecided close-up opens ORIGINAL | CLOSE-UP (the original once its comparison is read, or a note why not yet); a
   decided one opens its preview as before */
void App::closeup_review_open(const CloseupInfo &c)
{
    auto undecided=[&](const CloseupInfo *x) { return x && x->state=="staged" && !x->accepted && !cu_decided_.count(x->id); };
    if (!undecided(&c) || !ws_.find(c.preview)) { closeup_open(c,false); return; }
    if (const CloseupInfo *mate=snap_partner(c)) {
        const CloseupInfo *u=c.operation=="snap"?mate:&c, *s=c.operation=="snap"?&c:mate;
        if (undecided(u) && undecided(s) && ws_.find(u->preview) && ws_.find(s->preview)) { compare_pair_start(*u,*s); return; }
    }
    CloseupInfo copy=c;                                   /* the Review list may refresh under us */
    compare_stop();
    closeup_open(copy,false);
    review_cid_=copy.id;
    review_poll_at_=now_s()+2.0;
    orig_start(copy);
    log_line("review: "+copy.preview+" with its ORIGINAL, the box ["+std::to_string(copy.rect.x0)+", "+std::to_string(copy.rect.y0)+", "+
             std::to_string(copy.rect.x1)+", "+std::to_string(copy.rect.y1)+"] of "+copy.line);
}

/* each frame of a review: a single close-up's ends when another region is open; the ORIGINAL learns to follow a zoom once
   the close-up's comparison arrives (the line catalogue names it), checked every 2 s */
void App::review_tick()
{
    if (!review_cid_.empty() && !compare_mode_) {
        const CloseupInfo *c = closeup_by_id(review_cid_);
        if (!c || (!loading_ && (!region() || region()->name != c->preview))) { review_cid_.clear(); orig_stop(); return; }
    }
    if (!orig_.on || orig_.has_link || orig_.link_loading || orig_.cid.empty() || now_s() < review_poll_at_) return;
    review_poll_at_ = now_s() + 2.0;
    if (const CloseupInfo *c = closeup_by_id(orig_.cid); c && !c->comparison.empty()) orig_link(*c);
}

/* the review's small window: draggable; until the user drags it, at the foot of the left panel -- the ORIGINAL when it
   is shown -- and no wider than it, so it covers neither close-up; where it is dragged it stays for the session.  One
   window for a pair and for a single close-up (one ImGui id), so a position carries from one review to the next. */
void App::controls_begin(const char *title)
{
    ImGuiIO &io=ImGui::GetIO();
    const float x0=panel_w_, w=std::max(1.0f,io.DisplaySize.x-panel_w_);
    float pw=w;                                           /* the left panel, as frame() lays the views out */
    if(compare_mode_==2) pw=orig_.on && orig_show_ && !pair_snapped_.empty()?w/3.0f:w*.5f;
    else if(!review_cid_.empty() && orig_.on && orig_show_) pw=w*.5f;
    const float head_y=44*dpi_, foot_y=io.DisplaySize.y-58*dpi_;   /* below the captions / above the status plate */
    if(!ctl_side_set_ && orig_.on && orig_show_ && orig_.positioned && orig_.layer.ready()) {
        const CanvasView &v=orig_.viewport;
        float ax=0,ay=0,bx=0,by=0;
        v.to_screen(0,0,ax,ay);
        v.to_screen(orig_.box.x1-orig_.box.x0,orig_.box.y1-orig_.box.y0,bx,by);
        const float h=std::max(80.0f*dpi_,ctl_rect_[3]-ctl_rect_[1]);
        const float above=std::min(ay,by)-head_y, below=foot_y-std::max(ay,by);
        ctl_top_=below<h && above>below;
        ctl_side_set_=true;
    }
    ctl_anchor_=ImVec2(x0+pw*.5f,ctl_top_?head_y:foot_y);
    ctl_avail_=std::max(160.0f*dpi_,pw-24*dpi_);
    /* ImGui moves a window the user drags (its MovingWindow); while it does, and once it has, the window is the user's */
    const ImGuiContext &g=*ImGui::GetCurrentContext();
    if(g.MovingWindow && g.MovingWindow->RootWindow && g.MovingWindow->RootWindow->ID==ImHashStr("###review_controls")) ctl_press_=true;
    if(!ctl_moved_ && !ctl_press_) ImGui::SetNextWindowPos(ctl_anchor_,ImGuiCond_Always,ImVec2(.5f,ctl_top_?0.f:1.f));
    ImGui::Begin((std::string(title)+"###review_controls").c_str(),nullptr,
                 ImGuiWindowFlags_AlwaysAutoResize|ImGuiWindowFlags_NoSavedSettings|ImGuiWindowFlags_NoCollapse);
}

void App::controls_end()
{
    const ImVec2 p=ImGui::GetWindowPos(), s=ImGui::GetWindowSize();
    const ImGuiContext &g=*ImGui::GetCurrentContext();
    const bool moving=g.MovingWindow && g.MovingWindow->RootWindow==ImGui::GetCurrentWindowRead()->RootWindow;
    if(ctl_press_ && !moving && !ImGui::IsMouseDown(0)) {  /* a drag ended: away from the default place, the user's */
        ctl_press_=false;
        if(!ctl_moved_ && (std::fabs(p.x-(ctl_anchor_.x-.5f*s.x))>2 || std::fabs(p.y-(ctl_top_?ctl_anchor_.y:ctl_anchor_.y-s.y))>2)) {
            ctl_moved_=true;
            log_line("review window moved to "+std::to_string((int)p.x)+", "+std::to_string((int)p.y)+" (kept for this session)");
        }
    }
    if(ImGui::IsMouseClicked(0) && ImGui::IsWindowHovered(ImGuiHoveredFlags_ChildWindows) && test_offscreen_)
        log_line("review window pressed: moving "+std::to_string(moving)+", active id "+std::to_string(g.ActiveId)+", hovered id "+
                 std::to_string(g.HoveredId));
    ctl_rect_[0]=p.x;ctl_rect_[1]=p.y;ctl_rect_[2]=p.x+s.x;ctl_rect_[3]=p.y+s.y;
    ImGui::End();
}

/* a single close-up's review: ORIGINAL | CLOSE-UP */
void App::review_window()
{
    controls_begin("Original | close-up");
    ImGui::BeginDisabled(!orig_.on);
    ImGui::Checkbox("Show the original",&orig_show_);
    ImGui::EndDisabled();
    ImGui::SameLine();
    bool close=panel_button("Full-width preview","review_close");
    ImGui::PushTextWrapPos(ImGui::GetCursorPosX()+std::min(460*dpi_,ctl_avail_-16*dpi_));
    if(orig_.loading) ImGui::TextUnformatted("Loading the original: your box on the line, before the close-up...");
    else if(!orig_.on) ImGui::TextWrapped("No original: %s.",orig_.missing.empty()?"it could not be read":orig_.missing.c_str());
    else if(orig_.stale) ImGui::TextColored(ImVec4(1,.75f,.35f,1),"The line's pieces under this box changed since the close-up was requested: the original may not be what you selected.");
    else if(orig_.linked) ImGui::TextWrapped("Left: the box you selected, on the line before the close-up, 1:1 with the close-up: the same scale and place, and pan, zoom and depth move both. Apply or remove the close-up under Review.");
    else ImGui::TextWrapped("Left: the box you selected, on the line before the close-up, shown whole (%s). Apply or remove the close-up under Review.",
                            orig_.xform_note.empty()?"1:1 with the close-up once its comparison is ready":orig_.xform_note.substr(13).c_str());
    ImGui::PopTextWrapPos();
    controls_end();
    if(close) { review_cid_.clear(); orig_stop(); }
}

/* the side by side's own window, under the two halves: one Apply per side, Split / Blink, Close */
void App::compare_pair_window()
{
    const CloseupInfo *u=closeup_by_id(pair_unsnapped_), *s=closeup_by_id(pair_snapped_);
    controls_begin("Close-up | snapped");
    auto deciding=[&](const CloseupInfo *c) {
        if(!c) return true;
        if(c->accepted || c->state=="accepted" || c->state=="accepting" || c->state=="discarding" || c->state=="discarded" ||
           cu_decided_.count(c->id)) return true;
        for(const auto &j:orch_jobs_) if(j.has_tag(c->id) && (j.has_tag("accept") || j.has_tag("discard")) &&
            (j.state=="queued" || j.state=="running" || j.state=="held")) return true;
        return false;
    };
    auto applied=[&](const CloseupInfo *c) {
        if(!c) return false;
        auto d=cu_decided_.find(c->id);
        return c->accepted || c->state=="accepted" || c->state=="accepting" || (d!=cu_decided_.end() && d->second=="accept");
    };
    bool u_ok=u && u->state=="staged" && ws_.find(u->preview), s_ok=s && s->state=="staged" && ws_.find(s->preview);
    bool taken=deciding(u) || deciding(s);
    /* never gated on the views loading (2026-11-05, the user: "I also managed to jam a button in a state where it wouldn't
       let me accept either side"): the left view recomputes on every depth / view change, and a large preview's layers
       take long to read; a decision needs neither view.  Disabled only when a side is not ready or the pair is decided,
       and the hover says which. */
    int gs=0;
    auto why_not=[&](const CloseupInfo *c,bool ok) -> std::string {
        if(!c) return "no longer listed in Review";
        if(applied(u)) return "the close-up (not snapped) is already applied";
        if(applied(s)) return "the snapped draft is already applied";
        if(taken) return "a decision on this pair is being carried out";
        if(!ok) return "not ready: "+closeup_status(*c,gs);
        return "";
    };
    const std::string why_u=why_not(u,u_ok), why_s=why_not(s,s_ok);
    const ImGuiStyle &style=ImGui::GetStyle();            /* two buttons side by side inside the left panel */
    const float bw=std::max(110*dpi_,std::min(230*dpi_,(ctl_avail_-style.ItemSpacing.x-2*style.WindowPadding.x)*.5f));
    ImGui::BeginDisabled(!why_u.empty());
    if(panel_button("Apply close-up (left)","pair_apply_left",ImVec2(bw,32*dpi_))) {
        pair_confirm_=pair_unsnapped_;ImGui::OpenPopup("Apply one of the pair");
    }
    ImGui::EndDisabled();
    if(!why_u.empty() && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) ImGui::SetTooltip("Cannot apply: %s.",why_u.c_str());
    ImGui::SameLine();
    ImGui::BeginDisabled(!why_s.empty());
    if(panel_button("Apply snapped (right)","pair_apply_right",ImVec2(bw,32*dpi_))) {
        pair_confirm_=pair_snapped_;ImGui::OpenPopup("Apply one of the pair");
    }
    ImGui::EndDisabled();
    if(!why_s.empty() && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) ImGui::SetTooltip("Cannot apply: %s.",why_s.c_str());
    if(ImGui::RadioButton("Split",compare_mode_==2)) compare_mode_=2;
    ImGui::SameLine();if(ImGui::RadioButton("Blink",compare_mode_==1)) compare_mode_=1;
    ImGui::SameLine();
    bool close=panel_button("Close side by side","compare_close");
    ImGui::BeginDisabled(!orig_.on);
    ImGui::Checkbox("Show the original",&orig_show_);
    ImGui::EndDisabled();
    ImGui::PushTextWrapPos(ImGui::GetCursorPosX()+2*bw+style.ItemSpacing.x);
    if(orig_.loading) ImGui::TextUnformatted("Loading the original: your box on the line, before the close-up...");
    else if(!orig_.on && !orig_.missing.empty()) ImGui::TextWrapped("The original is not shown: %s.",orig_.missing.c_str());
    else if(orig_.on && orig_.stale)
        ImGui::TextColored(ImVec4(1,.75f,.35f,1),"The line's pieces under this box changed since the close-up was requested: the original may not be what you selected.");
    int g=0;
    if(!u || !s) ImGui::TextWrapped("One of the pair is no longer listed in Review.");
    else if(applied(u) || applied(s))
        ImGui::TextWrapped("%s",(std::string(applied(u)?"The close-up (not snapped)":"The snapped draft")+
                                 " is applied to this line; the other one cannot be applied too. Remove it under Review.").c_str());
    else if(taken) ImGui::TextWrapped("A decision on this pair is being carried out.");
    else if(!u_ok) ImGui::TextWrapped("The close-up (left) cannot be applied yet: %s.",closeup_status(*u,g).c_str());
    else if(!s_ok) ImGui::TextWrapped("The snapped draft (right) cannot be applied yet: %s.",closeup_status(*s,g).c_str());
    else ImGui::TextWrapped("The same box on the same page: pan, zoom and depth move both sides. Apply one; the other leaves "
                            "Review (its files are kept until Delete removed...).");
    if(compare_busy_) ImGui::TextUnformatted("Loading the close-up (left)...");
    if(!compare_error_.empty()) ImGui::TextWrapped("%s",compare_error_.c_str());
    ImGui::PopTextWrapPos();
    std::string keep;
    ImGui::SetNextWindowSize(ImVec2(400*dpi_,0),ImGuiCond_Always);
    if(ImGui::BeginPopupModal("Apply one of the pair",nullptr,ImGuiWindowFlags_AlwaysAutoResize)) {
        bool left=pair_confirm_==pair_unsnapped_;
        if(pair_confirm_.empty() || (pair_confirm_!=pair_unsnapped_ && pair_confirm_!=pair_snapped_)) ImGui::CloseCurrentPopup();
        else {
            ImGui::TextWrapped("%s",left?"Apply the close-up, NOT snapped (left), to the line?":"Apply the SNAPPED close-up (right) to the line?");
            ImGui::TextWrapped("%s",left?"The snapped draft leaves Review; its files are kept until Delete removed...":
                                         "The unsnapped close-up leaves Review; its files are kept until Delete removed...");
            ImGui::TextWrapped("The line's previous version is retained.");
            if(panel_button("Apply","pair_confirm")) { keep=pair_confirm_;pair_confirm_.clear();ImGui::CloseCurrentPopup(); }
            ImGui::SameLine();
            if(panel_button("Not yet","pair_keep")) { pair_confirm_.clear();ImGui::CloseCurrentPopup(); }
        }
        ImGui::EndPopup();
    }
    controls_end();
    if(!keep.empty()) pair_decide(keep);
    else if(close) compare_stop();
}

/* Apply one side: its acceptance (as Apply to line), then the other side removed from Review (its files are kept until
   Delete removed...), so the same papyrus is never applied twice */
void App::pair_decide(const std::string &keep_id)
{
    const CloseupInfo *keep=closeup_by_id(keep_id);
    const CloseupInfo *other=keep?snap_partner(*keep):nullptr;
    if (!keep) { banner("That close-up is no longer listed; nothing was applied.",true); return; }
    CloseupInfo k=*keep, d;
    bool drop=other && !other->accepted && other->state!="accepted" && other->state!="discarded" && !cu_decided_.count(other->id);
    if (drop) d=*other;
    compare_stop();
    if (ws_.find(k.preview) && (!region() || region()->name!=k.preview)) open_region(k.preview);   /* stay on the kept one */
    closeup_step("accept",k);
    if (!cu_decided_.count(k.id)) return;                 /* the accept was refused: keep the other one too */
    if (drop) closeup_step("discard",d);
    log_line("side by side: applied "+k.id+(drop?", removed "+d.id:""));
}

void App::compare_view()
{
    if(!compare_mode_||!compare_sheet_||loading_)return;
    compare_pair_overlay();
    ComparePoint point;
    double source_x=cv_.cx,source_y=cv_.cy;cv_.layout.to_source(source_x,source_y,true);
    int x=(int)std::lround(source_x),y=(int)std::lround(source_y);
    if(region())turn_point(region()->turns,x,y);
    compare_linked_=compare_data_.map(x,y,point);
    compare_note_.clear();
    if (!compare_linked_) {
        compare_note_="No verified match at this center. Before stays at its previous position; pan onto shared papyrus to relink.";
        if (!compare_positioned_) {
            compare_viewport_=cv_;compare_viewport_.layout.clear();compare_viewport_.cx=compare_region_.width*.5;compare_viewport_.cy=compare_region_.height*.5;
            compare_viewport_.zoom=.85*std::min(cv_.vw/compare_region_.width,cv_.vh/compare_region_.height);
            compare_viewport_.rot180=false;compare_positioned_=true;
            compare_note_="No verified match at this center. Before shows an overview; pan onto shared papyrus to link the views.";
        }
    } else {
        compare_viewport_=cv_;compare_viewport_.layout.clear();int bx=(int)std::lround(point.x),by=(int)std::lround(point.y);turn_point(compare_region_.turns,bx,by);
        compare_viewport_.cx=bx;compare_viewport_.cy=by;compare_viewport_.zoom=cv_.zoom/point.scale;
        compare_viewport_.rot180=cv_.rot180!=point.rotate;compare_positioned_=true;
    }
    compare_viewport_.vx=cv_.vx-(compare_mode_==2?cv_.vw:0);compare_viewport_.vy=cv_.vy;
    compare_viewport_.vw=cv_.vw;compare_viewport_.vh=cv_.vh;
    ViewSpec spec=img_.view_spec;
    spec.k=spec.filter=="sheet"?0:compare_linked_?(int)std::lround(spec.k*point.sign+point.depth):
           compare_layer_.ready()?compare_spec_.k:0;
    if(spec.filter!="sheet" && (spec.k < -compare_region_.centre || spec.k >= compare_region_.depth-compare_region_.centre)) {
        compare_note_="That physical depth is outside Before's stack. Showing its nearest available depth.";
        spec.k=std::clamp(spec.k,-compare_region_.centre,compare_region_.depth-compare_region_.centre);
        compare_linked_=false;
    }
    if (spec.filter!="sheet" && !compare_stack_) {
        spec.filter="sheet";spec.k=0;compare_linked_=false;
        compare_note_="Before has no depth stack. Showing its saved CT page.";
    }
    if(compare_busy_)return;
    if(compare_layer_.ready() && compare_spec_==spec)return;
    compare_error_.clear();
    compare_busy_=true;compare_cancel_->store(true);compare_cancel_=std::make_shared<std::atomic<bool>>(false);
    auto cancel=compare_cancel_;auto sheet=compare_sheet_,valid=compare_valid_;auto stack=compare_stack_;
    int gen=compare_gen_;Region prior=compare_region_;
    viewer_.post([this,cancel,sheet,valid,stack,gen,prior,spec] {
        auto out=std::make_shared<Gray8>();std::string err;bool ok;
        if(spec.filter=="sheet") {
            *out=*sheet;Gray8 coverage=*valid;
            for(size_t i=0;i<out->px.size();i++)coverage.px[i]=out->px[i]!=0;
            ok=!spec.clahe||clahe_display(*out,coverage,*cancel,{},err);
        }
        else {float win[2]={0,255};if(spec.contrast=="auto")stack_window(*stack,*valid,win);
            ok=compute_view(*stack,*valid,prior.centre,spec,win,*out,*cancel,{},err);}
        ui_post([this,gen,out,prior,spec,ok,err] {
            if(gen!=compare_gen_)return;compare_busy_=false;
            if(!ok) {compare_error_=err;return;}
            std::string e;
            if(!compare_layer_.ready() && !compare_layer_.create(gpu_,prior.width,prior.height,TileLayer::VALUE,e)) {compare_error_=e;return;}
            upload_turned(gpu_,compare_layer_,*out,prior.turns,0,prior.height);compare_layer_.finish_uploads(gpu_);
            compare_spec_=spec;compare_k_=spec.k;
        });
    });
}

void App::compare_draw()
{
    canvas_.draw(gpu_,cv_,look_,base_,&overlay_layer_,&label_layer_,&overlay_level_);
    if(((compare_mode_==2 && !pair_snapped_.empty()) || (!compare_mode_ && !review_cid_.empty())) &&
       orig_.on && orig_show_ && orig_.layer.ready() && orig_.positioned) {                         /* the ORIGINAL panel */
        CanvasLook look=look_;look.labels=false;
        look.overlay=st_.overlay_on && orig_.overlay.ready() && !orig_.overlay_path.empty() && now_s()>=blink_until_;
        look.ink_lo=orig_.ink_lv[0];look.ink_hi=orig_.ink_lv[1];
        canvas_.draw(gpu_,orig_.viewport,look,orig_.layer,look.overlay?&orig_.overlay:nullptr,nullptr,&orig_.level);
    }
    if(!compare_mode_||!compare_layer_.ready()||!compare_positioned_)return;
    if(compare_mode_==1 && ((int)(now_s()*1.4)%2)==0)return;
    CanvasLook look=look_;look.overlay=false;look.labels=false;
    /* the left side with its own ink, as the open view shows it (a close-up | snapped pair, and since 2026-11-05 the
       before / after comparison's original too) */
    if(st_.overlay_on && compare_overlay_.ready() && !compare_overlay_path_.empty() && now_s()>=blink_until_) {
        look.overlay=true;look.ink_lo=compare_ink_lv_[0];look.ink_hi=compare_ink_lv_[1];
        canvas_.draw(gpu_,compare_viewport_,look,compare_layer_,&compare_overlay_,nullptr,&compare_level_);
        return;
    }
    canvas_.draw(gpu_,compare_viewport_,look,compare_layer_,nullptr,nullptr);
}

void App::banner(const std::string &t, bool err, double secs)
{
    banner_ = t;
    banner_err_ = err;
    banner_until_ = now_s() + secs;
    message(t, err);
}

/* the open line read again from disk with the same centre and zoom (the box center_on maps back to them) */
void App::keep_view_reload(const std::string &name)
{
    double w = 0.6 * cv_.vw / cv_.zoom, h = 0.6 * cv_.vh / cv_.zoom;
    double x=cv_.cx,y=cv_.cy;cv_.layout.to_source(x,y,true);
    pending_center_ = Box{(int)std::lround(x - w / 2), (int)std::lround(y - h / 2),
                          (int)std::lround(x + w / 2), (int)std::lround(y + h / 2)};
    pending_center_region_ = name;
    open_region_impl(name, true);
}

/* what a close-up is doing now, in words, for its box on the line and its row under Close-ups: its orchestrator job
   (step, state, how long) while one runs, else its state */
std::string App::closeup_now(const CloseupInfo &c) const
{
    if(!c.cancel_error.empty())return "Cancellation incomplete: "+c.cancel_error;
    if (c.state == "failed") return "FAILED at " + c.failed_step + ": " + c.error.substr(0, 160);
    const OrchJob *now = nullptr;
    for (const OrchJob &j : orch_jobs_)
        if (j.has_tag(c.id) && (j.state == "running" || j.state == "queued" || j.state == "held") && (!now || j.state == "running"))
            now = &j;
    auto d = cu_decided_.find(c.id);
    std::string decided = d != cu_decided_.end() ? d->second : c.state == "accepting" ? "accept" : "";
    std::string s;
    if (c.state == "staged" && decided.empty()) s = "PREVIEW READY -- open it under Close-ups, then accept or discard";
    else if (decided == "accept" && c.state != "accepted") s = c.state == "accepting" ? "being packed into the strip now"
                                                                                       : "accept queued: waiting its turn";
    else if (c.state == "requested") s = "requested: the close-up chain is queued";
    else s = c.state;
    if (c.imp_has) {
        char b[200];
        if (c.imp_running)
            std::snprintf(b, sizeof b, "  |  IMPROVING (%.1f h, until %s UTC): %d rounds so far, best = round %d (%+.1f%% good papyrus)",
                          c.imp_budget_h, c.imp_ends.size() >= 16 ? c.imp_ends.substr(11, 5).c_str() : "?", c.imp_rounds,
                          c.imp_best_k, 100.0 * c.imp_gain);
        else
            std::snprintf(b, sizeof b, "  |  improve done (%s): %d rounds, best = round %d (%+.1f%% good papyrus)",
                          c.imp_stopped.empty() ? "-" : c.imp_stopped.c_str(), c.imp_rounds, c.imp_best_k, 100.0 * c.imp_gain);
        s += b;
    }
    if (now) {
        std::string step;
        for (const char *t : {"closeup", "render", "ink", "stage", "accept", "discard", "restore", "remap-ft", "improve"})
            if (now->has_tag(t)) step = t;
        s += "  |  now: " + (step.empty() ? std::string("job") : step) + " " + now->state + " -- " + now->summary.substr(0, 90);
    }
    return s;
}

void App::stroke_end(bool cancel)
{
    if (!live_.active) return;
    note(cancel ? "stroke dropped" : "stroke " + std::to_string(live_.runs.size()) + " runs");
    live_.active = false;
    const Region *r = region();
    if (!r) return;
    Box b = live_.box;
    if (cancel || live_.runs.empty() || r->pipeline_readonly || compare_mode_) {
        refresh_labels(r, b.x0, b.y0, b.x1, b.y1);
        return;
    }
    std::vector<Run> crop = live_.runs;
    runs_through_turns(crop, r->turns);
    std::string err;
    bool bad = live_.layer == LAYER_BAD;
    Labels &L = bad ? *bad_ : *labels_;
    if (!L.commit(crop, bad ? 1 : live_.cls, live_.erase, view_record(), err)) {
        message("stroke not saved: " + err, true);
        refresh_labels(r, b.x0, b.y0, b.x1, b.y1);
        return;
    }
    undo_layers_.push_back(live_.layer);
    redo_layers_.clear();
    if (!bad) has_labels_[r->name] = true;
}

/* ---- the distortion suggestion (ann_distort) ------------------------------------------------------------------ */

static std::vector<Run> mask_runs(const std::vector<uint8_t> &m, int w, int h)
{
    std::vector<Run> out;
    for (int y = 0; y < h; y++) {
        const uint8_t *p = &m[(size_t)y * (size_t)w];
        for (int x = 0; x < w;) {
            if (!p[x]) { x++; continue; }
            const int b = x;
            while (x < w && p[x]) x++;
            out.push_back({y, b, x - 1});
        }
    }
    return out;
}

void App::pyr_runs_update(const std::vector<Run> &disp, uint8_t mask, uint8_t bits)
{
    if (disp.empty() || pyr_.lv.empty()) return;
    for (const Box &b : pyr_.set_runs_tiled(disp, mask, bits)) label_layer_.upload_box(gpu_, pyr_.lv, b.x0, b.y0, b.x1, b.y1);
}

void App::distort_reset()
{
    dist_.cancel->store(true);                            /* a read in flight stops at its next piece; its result is dropped */
    dist_.cancel = std::make_shared<std::atomic<bool>>(false);
    dist_.gen = -1;
    dist_.busy = false;
    dist_.level.reset();
    dist_.sug.reset();
    dist_.crop_runs.clear();
    dist_.disp_runs.clear();
    dist_.sug_px = 0;
    dist_.status.clear();
}

void App::distort_run()
{
    const Region *r = region();
    if (!r || dist_.busy || !bad_->is_open() || region_retired_ || !r->preview_id.empty() || !label_layer_.ready()) return;
    const int gen = region_gen_;
    std::shared_ptr<const std::vector<uint8_t>> lv = dist_.gen == gen ? dist_.level : nullptr;
    dist_.busy = true;
    dist_.cancel = std::make_shared<std::atomic<bool>>(false);
    dist_.done->store(0);
    dist_.total->store(0);
    dist_.status = lv ? "suggesting" : "reading the line's geometry";
    auto cancel = dist_.cancel;
    auto done = dist_.done, total = dist_.total;
    const std::string rdir = r->dir, name = r->name, cache = join_path(ws_dir_, "distortion");
    const int w = r->width, h = r->height;
    const float sens = dist_.sens;
    const std::vector<Turn> turns = r->turns;
    char b[96];
    std::snprintf(b, sizeof b, ", sensitivity %.2f", sens);
    log_line("distortion: " + name + (lv ? " (levels in memory)" : "") + b);
    distorter_.post([this, gen, lv, cancel, done, total, rdir, name, cache, w, h, sens, turns] {
        std::shared_ptr<const std::vector<uint8_t>> levels = lv;
        std::string err, how = "in memory";
        const auto t0 = std::chrono::steady_clock::now();
        if (!levels) {
            auto v = std::make_shared<std::vector<uint8_t>>();
            const std::string stamp = distort_stamp(rdir, err);
            std::string cerr;
            if (!stamp.empty() && distort_cache_load(cache, name, stamp, w, h, *v, cerr)) {
                how = "from the cache";
            } else {
                DistortStats st;
                if (stamp.empty() || !distort_levels(rdir, w, h, *v, st, err, [done, total](int d, int t) { done->store(d); total->store(t); },
                                                     cancel.get())) {
                    ui_post([this, gen, err] {
                        if (gen != region_gen_) return;
                        dist_.busy = false;
                        dist_.status = "no suggestion: " + err;
                        message("distortion: " + err, err != "cancelled");
                    });
                    return;
                }
                char t[160];
                std::snprintf(t, sizeof t, "read in %.0f s: %d pieces, %d blocks", st.seconds, st.fragments, st.blocks);
                how = t;
                if (!distort_cache_save(cache, name, stamp, w, h, *v, st, cerr)) how += "; not kept: " + cerr;
            }
            levels = v;
        }
        if (cancel->load()) return;
        auto sug = std::make_shared<std::vector<uint8_t>>();
        const size_t n = distort_suggest(levels->data(), w, h, sens, *sug);
        std::vector<Run> crop = mask_runs(*sug, w, h), disp = crop;
        runs_through_turns(disp, turns);
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        ui_post([this, gen, levels, sug, n, crop, disp, sens, how, secs] {
            if (gen != region_gen_) return;
            if (!dist_.disp_runs.empty()) pyr_runs_update(dist_.disp_runs, 16, 0);   /* the previous suggestion off */
            dist_.gen = gen;
            dist_.level = levels;
            dist_.sug = sug;
            dist_.sug_px = n;
            dist_.crop_runs = crop;
            dist_.disp_runs = disp;
            dist_.busy = false;
            dist_.sens_shown = sens;
            pyr_runs_update(dist_.disp_runs, 16, 16);
            char t[240];
            std::snprintf(t, sizeof t, "%zu px suggested at x%.2f (levels %s; %.1f s)", n, sens, how.c_str(), secs);
            dist_.status = t;
            log_line("distortion: " + img_.region.name + ": " + t);
            message(t);
        });
    });
}

void App::distort_accept(bool in_view)
{
    const Region *r = region();
    if(r && (r->pipeline_readonly || compare_mode_))return;
    if (!r || dist_.busy || dist_.gen != region_gen_ || dist_.disp_runs.empty() || !dist_.sug || !bad_->is_open()) return;
    std::vector<Run> take, keep;
    if (in_view) {
        double ax = 0, ay = 0, bx = 0, by = 0;
        cv_.to_image(cv_.vx, cv_.vy, ax, ay);
        cv_.to_image(cv_.vx + cv_.vw, cv_.vy + cv_.vh, bx, by);
        const int x0 = (int)std::floor(std::min(ax, bx)), x1 = (int)std::ceil(std::max(ax, bx)) - 1;
        const int y0 = (int)std::floor(std::min(ay, by)), y1 = (int)std::ceil(std::max(ay, by)) - 1;
        for (const Run &q : dist_.disp_runs) {
            if (q.y < y0 || q.y > y1 || q.x1 < x0 || q.x0 > x1) { keep.push_back(q); continue; }
            const int a = std::max(q.x0, x0), b = std::min(q.x1, x1);
            take.push_back({q.y, a, b});
            if (q.x0 < a) keep.push_back({q.y, q.x0, a - 1});
            if (b < q.x1) keep.push_back({q.y, b + 1, q.x1});
        }
        if (take.empty()) { message("no suggested pixels in view"); return; }
    } else {
        take = dist_.disp_runs;
    }
    std::vector<Run> crop = take;
    runs_through_turns(crop, r->turns);
    size_t npx = 0;
    for (const Run &q : crop) npx += (size_t)(q.x1 - q.x0 + 1);
    Json view = view_record(), sg = Json::object();
    sg.set("from", Json::string("distortion"));
    sg.set("scope", Json::string(in_view ? "view" : "all"));
    sg.set("sensitivity", Json::number(dist_.sens_shown));
    sg.set("stretch", Json::number(DISTORT_STRETCH / dist_.sens_shown));
    sg.set("shear", Json::number(DISTORT_SHEAR / dist_.sens_shown));
    sg.set("window", Json::number(DISTORT_WINDOW));
    sg.set("density", Json::number(DISTORT_DENSITY));
    sg.set("min_area", Json::number(DISTORT_MIN_AREA));
    sg.set("px", Json::number((double)npx));
    view.set("suggested", sg);
    std::string err;
    if (!bad_->commit(crop, 1, false, view, err)) { message("suggestion not saved: " + err, true); return; }
    undo_layers_.push_back(LAYER_BAD);
    redo_layers_.clear();
    for (const Run &q : crop) std::fill(&(*dist_.sug)[(size_t)q.y * (size_t)r->width + (size_t)q.x0], &(*dist_.sug)[(size_t)q.y * (size_t)r->width + (size_t)q.x1] + 1, (uint8_t)0);
    pyr_runs_update(take, 8 | 16, 8);                     /* bad on, suggested off */
    dist_.disp_runs = in_view ? keep : std::vector<Run>();
    dist_.crop_runs = dist_.disp_runs;
    runs_through_turns(dist_.crop_runs, r->turns);
    dist_.sug_px = 0;
    for (const Run &q : dist_.disp_runs) dist_.sug_px += (size_t)(q.x1 - q.x0 + 1);
    char t[200];
    std::snprintf(t, sizeof t, "%zu px accepted into the bad pixels (%s); %zu px still suggested", npx, in_view ? "in view" : "all", dist_.sug_px);
    dist_.status = t;
    log_line("distortion: " + r->name + ": " + t);
    message(t);
}

void App::distort_drop()
{
    if (!dist_.disp_runs.empty()) pyr_runs_update(dist_.disp_runs, 16, 0);
    if (dist_.sug) std::fill(dist_.sug->begin(), dist_.sug->end(), (uint8_t)0);
    dist_.crop_runs.clear();
    dist_.disp_runs.clear();
    dist_.sug_px = 0;
    dist_.status = "suggestion dropped";
}

void App::refresh_labels(const Region *r, int x0, int y0, int x1, int y1)
{
    if (!r) return;
    std::lock_guard<std::mutex> lk(labels_->mutex());
    std::lock_guard<std::mutex> lk2(bad_->mutex());
    const uint8_t *sug = dist_.sug && dist_.gen == region_gen_ ? dist_.sug->data() : nullptr;
    if (labels_->is_open()) pyr_.refresh(labels_->codes(), bad_->is_open() ? bad_->codes() : nullptr, sug, r->turns, x0, y0, x1, y1);
    label_layer_.upload_box(gpu_, pyr_.lv, x0, y0, x1, y1);
}

void App::after_label_change(const std::vector<Run> &crop_runs)
{
    const Region *r = region();
    if (!r || crop_runs.empty()) return;
    std::vector<Run> disp = crop_runs;
    runs_through_turns(disp, r->turns);                   /* the turns are involutions */
    Box b = runs_box(disp);
    refresh_labels(r, b.x0, b.y0, b.x1, b.y1);
}

void App::do_undo(bool redo)
{
    if(region() && (region()->pipeline_readonly || compare_mode_))return;
    note(redo ? "redo" : "undo");
    if (live_.active) return;
    std::vector<Run> changed;
    std::string msg;
    std::vector<int> &from = redo ? redo_layers_ : undo_layers_, &to = redo ? undo_layers_ : redo_layers_;
    int layer = !from.empty() ? from.back() : layer_;    /* this session's newest stroke, else the brush's layer */
    Labels &L = layer == LAYER_BAD ? *bad_ : *labels_;
    bool ok = redo ? L.redo(changed, msg) : L.undo(changed, msg);
    if (ok) {
        if (!from.empty()) from.pop_back();
        to.push_back(layer);
        after_label_change(changed);
        if (layer == LAYER_BAD) msg = "bad pixels: " + msg;
    }
    message(msg, !ok);
}

/* ---- First Letters submission candidates -------------------------------------------- */

double App::voxel_for(const std::string &scroll, std::string &src)
{
    auto it = voxel_cache_.find(scroll);                  /* filled by the loader thread when a line of the scroll opens */
    if (it == voxel_cache_.end()) {
        if (voxel_override_ > 0) { src = "entered in the annotator"; return voxel_override_; }
        src = "reading the configs...";
        return 0;
    }
    if (it->second.first <= 0 && voxel_override_ > 0) { src = "entered in the annotator"; return voxel_override_; }
    src = it->second.second;
    return it->second.first;
}

/* the drag rectangle in display pixels: [x0, x1) x [y0, y1), clamped to the line; a square grows from the anchor */
Box App::cand_rect(bool square) const
{
    const Region *r = region();
    if (!r) return Box{};
    double ax = cand_ax_, ay = cand_ay_, bx = cand_bx_, by = cand_by_;
    if (square) {
        double s = std::max(std::fabs(bx - ax), std::fabs(by - ay));
        bx = ax + (bx >= ax ? s : -s);
        by = ay + (by >= ay ? s : -s);
    }
    Box b{(int)std::floor(std::min(ax, bx)), (int)std::floor(std::min(ay, by)), (int)std::ceil(std::max(ax, bx)), (int)std::ceil(std::max(ay, by))};
    b.x0 = std::max(0, b.x0); b.y0 = std::max(0, b.y0); b.x1 = std::min(r->width, b.x1); b.y1 = std::min(r->height, b.y1);
    return b;
}

/* the candidates' file, written on the saver thread: memory is the truth meanwhile, and a write the disk refuses is
   retried from the periodic tick (no file IO on the UI thread: a busy D: held a 20 KB write for 27 s) */
void App::cands_save()
{
    const std::string path = cands_.path(), text = cands_.snapshot();
    const int slow = test_slow_ms_;
    cands_pending_++;
    cands_failed_ = false;
    saver_.post([this, path, text, slow] {
        if (slow > 0) sleep_ms(slow);
        const bool ok = write_atomic(path, text);
        ui_post([this, ok, path] {
            cands_pending_--;
            if (ok) return;
            cands_failed_ = true;
            cands_retry_at_ = now_s() + 5.0;
            message("the submission candidates are not saved yet (" + path + " is busy or not writable): retrying", true);
        });
    });
}

bool App::cand_create(const Box &asked, std::string &msg)
{
    const Region *r = region();
    if (!r) { msg = "no line open"; return false; }
    Box rect{std::max(0, asked.x0), std::max(0, asked.y0), std::min(r->width, asked.x1), std::min(r->height, asked.y1)};   /* on the line */
    if (rect.x1 - rect.x0 < 4 || rect.y1 - rect.y0 < 4) { msg = "the candidate is smaller than 4 px: not recorded"; return false; }
    Candidate c;
    c.id = "c" + utc_compact();
    c.region = r->name;
    c.scroll = r->scroll;
    c.sheet = r->sheet;
    c.box = r->box;
    c.created = utc_iso();
    c.display = rect;
    c.crop = display_to_crop_rects(rect, r->turns);
    c.voxel_um = voxel_for(r->scroll, c.voxel_source);
    c.area_cm2=(double)(rect.x1-rect.x0)*(rect.y1-rect.y0)*c.voxel_um*c.voxel_um/1e8;
    measure_candidate(c, img_.valid, frags_);
    if (!cands_loaded_) { msg = "the submission candidates are still loading: draw it again in a moment"; return false; }
    cands_.add(c);
    cands_save();
    char b[320];
    if (c.voxel_um > 0)
        std::snprintf(b, sizeof b, "candidate on %s: %.2f x %.2f mm = %.3f cm^2 %s (papyrus inside %.3f cm^2, pieces %zu) -> %s",
                      r->name.c_str(), c.width_mm, c.height_mm, c.area_cm2, c.within_rule() ? "<= 4 cm^2: OK" : "> 4 cm^2: TOO BIG",
                      c.papyrus_cm2, c.pieces.size(), cands_.path().c_str());
    else
        std::snprintf(b, sizeof b, "candidate on %s: %d x %d px recorded, but the voxel size of %s is unknown: enter it under Submission",
                      r->name.c_str(), c.width_px, c.height_px, r->scroll.c_str());
    msg = b;
    return true;
}

/* ---- defects (D) ----------------------------------------------------------------------- */

void App::defect_toggle()
{
    defect_mode_ = !defect_mode_;
    cand_drag_ = false;
    if (!defect_mode_) { message("defect tool off"); return; }
    painting_ = cand_mode_ = cu_mode_ = false;
    area_active_ = false;
    area_drag_ = -1;
    stroke_end(false);
    banner("Defect tool: drag a rectangle around the defect, then choose holes, worms, distortion or other (D or Esc to stop)", false, 5.0);
}

bool App::defect_begin(const Box &asked, std::string &msg)
{
    const Region *r = region();
    if (!r || loading_) { msg = "open a line first: a defect is drawn on a line"; return false; }
    if (defect_form_.open) { msg = "save or cancel the open defect first (Enter / Esc)"; return false; }
    const Box rect{std::max(0, asked.x0), std::max(0, asked.y0), std::min(r->width, asked.x1), std::min(r->height, asked.y1)};
    const int w = rect.x1 - rect.x0, h = rect.y1 - rect.y0;
    if (w < kDefectMinPx || h < kDefectMinPx) {
        msg = "drag a rectangle around the defect: " + std::to_string(std::max(0, w)) + " x " + std::to_string(std::max(0, h)) +
              " px is a click, not a rectangle (at least " + std::to_string(kDefectMinPx) + " x " + std::to_string(kDefectMinPx) + ")";
        return false;
    }
    defect_form_ = DefectForm();
    defect_form_.open = defect_form_.appearing = true;
    defect_form_.region = r->name;
    defect_form_.rect = rect;
    msg = "defect on " + r->name + " (" + std::to_string(w) + " x " + std::to_string(h) + " px): choose what it is";
    return true;
}

void App::defect_edit(const Defect &d)
{
    if (defect_form_.open && defect_form_.edit_id.empty()) {
        banner("Save or cancel the open defect first (Enter / Esc)", true, 4.0);
        return;
    }
    defect_form_ = DefectForm();
    defect_form_.open = defect_form_.appearing = true;
    defect_form_.edit_id = d.id;
    defect_form_.region = d.region;
    defect_form_.rect = d.display;
    defect_form_.kind = defect_kind(d.category);          /* -1 for an agent's word: choose one of the four */
    std::snprintf(defect_form_.comment, sizeof defect_form_.comment, "%s", d.comment.c_str());
}

void App::defect_cancel(const std::string &why)
{
    if (!defect_form_.open) return;
    const bool editing = !defect_form_.edit_id.empty();
    defect_form_ = DefectForm();
    if (!why.empty()) { banner(why, true, 8.0); message(why, true); }
    else message(editing ? "defect edit cancelled: unchanged" : "defect not recorded (cancelled)");
}

/* what was on screen, in the words agents read (the stroke log's view record is terser) */
Json App::defect_view() const
{
    const ViewSpec &shown = img_.view_ready ? img_.view_spec : st_.view;
    Json v = Json::object();
    v.set("shown", Json::string(shown.describe()));
    v.set("filter", Json::string(shown.filter));
    if (shown.filter != "sheet") {
        v.set("depth", Json::number(shown.k));
        v.set("mode", Json::string(shown.mode));
        v.set("band", Json::number(shown.w));
        v.set("contrast", Json::string(shown.contrast));
    }
    v.set("clahe", Json::boolean(shown.clahe));
    v.set("gain", Json::number(std::round(st_.gain * 100) / 100));
    v.set("offset", Json::number(std::round(st_.offset)));
    v.set("map", st_.overlay_on && !img_.overlay_path.empty() ? Json::string(st_.overlay) : Json());
    return v;
}

bool App::defect_save(std::string &why)
{
    DefectForm &f = defect_form_;
    if (!f.open) { why = "no defect is open"; return false; }
    if (f.kind < 0 || f.kind >= kDefectKinds) {
        why = f.refused = "choose what it is first: holes (1), worms (2), distortion (3) or other (4)";
        return false;
    }
    std::string comment = f.comment;
    while (!comment.empty() && std::isspace((unsigned char)comment.back())) comment.pop_back();
    if (!f.edit_id.empty()) {
        auto it = std::find_if(defects_.begin(), defects_.end(), [&](const Defect &d) { return d.id == f.edit_id; });
        if (it == defects_.end()) {
            why = "this defect is no longer in the file (removed elsewhere): nothing changed";
            f = DefectForm();
            return false;
        }
        it->category = kDefectKindNames[f.kind];
        it->comment = comment;
        it->updated = utc_iso();
        auto op = std::make_shared<DefectOp>();
        op->kind = DEFECT_UPDATE;
        op->d = *it;
        why = "defect on " + it->region + " is now " + it->category + (comment.empty() ? "" : ": " + comment.substr(0, 80));
        f = DefectForm();
        defect_queue(op);
        banner(why, false, 4.0);
        return true;
    }
    const Region *r = region();
    if (!r || r->name != f.region || loading_) {
        why = "the line changed before Save: draw the defect again";
        f = DefectForm();
        return false;
    }
    Defect d;
    d.id = "d" + utc_compact();
    d.category = kDefectKindNames[f.kind];
    d.comment = comment;
    d.created = utc_iso();
    d.region = r->name;
    d.scroll = r->scroll;
    d.sheet = r->sheet;
    d.box = r->box;
    d.line = r->line;
    d.preview = r->preview_id;
    d.exploration = r->exploration_id;
    d.region_dir = r->dir;
    d.display = f.rect;
    d.voxel_um = voxel_for(r->scroll, d.voxel_source);
    measure_defect(d, r->turns, img_.valid, frags_);
    d.view = defect_view();
    auto pic = std::make_shared<DefectPicture>();         /* what the user saw, for agents that look */
    if (defect_picture(img_.view ? *img_.view : img_.sheet, r->turns, d.display, f.kind, *pic)) {
        d.picture = "defects/" + d.id + ".png";
        d.picture_rect = pic->rect;
    } else {
        pic.reset();
    }
    defects_.push_back(d);
    auto op = std::make_shared<DefectOp>();
    op->kind = DEFECT_ADD;
    op->d = d;
    op->picture = pic;
    const int w = d.display.x1 - d.display.x0, h = d.display.y1 - d.display.y0;
    char b[400];
    if (d.voxel_um > 0)
        std::snprintf(b, sizeof b, "%s recorded on %s: %d x %d px = %.2f x %.2f mm -> defects.json (for agents)", d.category.c_str(),
                      d.region.c_str(), w, h, w * d.voxel_um / 1000.0, h * d.voxel_um / 1000.0);
    else
        std::snprintf(b, sizeof b, "%s recorded on %s: %d x %d px -> defects.json (for agents)", d.category.c_str(), d.region.c_str(), w, h);
    why = b;
    f = DefectForm();
    defect_queue(op);
    banner(why, false, 5.0);
    return true;
}

bool App::defect_remove(std::string id, std::string &why)  /* by value: callers pass the id of an element erased here */
{
    auto it = std::find_if(defects_.begin(), defects_.end(), [&](const Defect &d) { return d.id == id; });
    if (it == defects_.end()) { why = "no defect " + id; return false; }
    why = "defect removed (" + it->category + " on " + it->region + "; kept in the file's \"removed\" list)";
    defects_.erase(it);
    if (defect_form_.open && defect_form_.edit_id == id) defect_form_ = DefectForm();
    auto op = std::make_shared<DefectOp>();
    op->kind = DEFECT_REMOVE;
    op->d.id = id;
    defect_queue(op);
    return true;
}

void App::defect_queue(const std::shared_ptr<DefectOp> &op)
{
    defect_ops_.push_back(op);
    defect_pump();
}

/* the oldest change not in the file yet, to the saver thread (one at a time, in order; no file IO on the UI thread). A
   change the disk or another writer refuses is retried every 5 s, and the panel and a banner say why */
void App::defect_pump()
{
    if (defect_inflight_ || defect_ops_.empty() || now_s() < defect_retry_at_) return;
    defect_inflight_ = true;
    const std::shared_ptr<DefectOp> op = defect_ops_.front();
    const std::string ws = ws_dir_;
    const int slow = test_slow_ms_;
    saver_.post([this, op, ws, slow] {
        if (slow > 0) sleep_ms(slow);
        auto now = std::make_shared<std::vector<Defect>>();
        std::string err;
        const DefectResult res = defects_apply(ws, *op, *now, err);
        uint64_t mt = 0, sz = 0;
        file_stamp(defects_path(ws), mt, sz);
        ui_post([this, op, res, now, err, mt] {
            defect_inflight_ = false;
            if (res == DEFECT_RETRY) {
                defect_retry_at_ = now_s() + 5.0;
                if (err != defects_save_err_) {
                    banner("The defects are NOT saved yet: " + err + " -- retrying every 5 s", true, 12.0);
                    message("defects not saved yet: " + err, true);
                }
                defects_save_err_ = err;
                return;
            }
            if (!defect_ops_.empty() && defect_ops_.front() == op) defect_ops_.pop_front();
            if (!defects_save_err_.empty()) message("the defects are saved again (" + defects_path(ws_dir_) + ")");
            defects_save_err_.clear();
            if (res == DEFECT_GONE) message("defects: " + err, true);
            if (defect_ops_.empty() && mt >= defects_mt_) {   /* the file's truth, with what others wrote */
                defects_ = std::move(*now);
                defects_mt_ = mt;
            }
            defect_pump();
        });
    });
}

/* at exit: the changes not in the file yet, applied in order before the saver stops (one already applied by its own
   task is harmless: an add of a listed id, an update and a remove are idempotent) */
void App::defect_flush_on_exit()
{
    if (defect_ops_.empty()) return;
    const std::vector<std::shared_ptr<DefectOp>> ops(defect_ops_.begin(), defect_ops_.end());
    const std::string ws = ws_dir_;
    saver_.post([ops, ws] {
        for (const auto &op : ops) {
            std::vector<Defect> now;
            std::string err;
            DefectResult res = DEFECT_RETRY;
            for (int attempt = 0; attempt < 3 && res == DEFECT_RETRY; attempt++) {
                if (attempt) sleep_ms(1000);
                res = defects_apply(ws, *op, now, err);
            }
            if (res == DEFECT_RETRY) log_line("ERROR a defect change was NOT saved at exit: " + err);
        }
    });
}

void App::defect_form_window()
{
    DefectForm &f = defect_form_;
    defect_form_frame_ = f.open;                          /* an Esc or Enter that closes it is not handle_keys' too */
    if (!f.open) return;
    ImGuiIO &io = ImGui::GetIO();
    const bool editing = !f.edit_id.empty();
    bool save = false, cancel = false;
    if (!ImGui::IsAnyItemActive() && !io.KeyCtrl && !io.KeyAlt) {   /* not while typing the comment */
        static const ImGuiKey digits[kDefectKinds] = {ImGuiKey_1, ImGuiKey_2, ImGuiKey_3, ImGuiKey_4};
        static const ImGuiKey pad[kDefectKinds] = {ImGuiKey_Keypad1, ImGuiKey_Keypad2, ImGuiKey_Keypad3, ImGuiKey_Keypad4};
        for (int i = 0; i < kDefectKinds; i++)
            if (ImGui::IsKeyPressed(digits[i], false) || ImGui::IsKeyPressed(pad[i], false)) {
                f.kind = i;
                f.refused.clear();
                f.focus_comment = true;
            }
        if (ImGui::IsKeyPressed(ImGuiKey_Enter, false) || ImGui::IsKeyPressed(ImGuiKey_KeypadEnter, false)) save = true;
        if (ImGui::IsKeyPressed(ImGuiKey_Escape, false)) cancel = true;
    }
    if (f.appearing) {                                    /* beside the rectangle, inside the canvas */
        const float w = 430 * dpi_, h = 260 * dpi_;
        ImVec2 pos(cv_.vx + std::max(8.0f, (cv_.vw - w) * 0.5f), cv_.vy + 60 * dpi_);
        const Region *r = region();
        if (r && r->name == f.region) {
            float ax, ay, bx, by;
            cv_.to_screen(f.rect.x0, f.rect.y0, ax, ay);
            cv_.to_screen(f.rect.x1, f.rect.y1, bx, by);
            const float left = std::min(ax, bx), right = std::max(ax, bx), top = std::min(ay, by);
            pos.x = right + 16 * dpi_ + w <= cv_.vx + cv_.vw ? right + 16 * dpi_ : left - 16 * dpi_ - w;
            pos.y = top;
        }
        pos.x = std::clamp(pos.x, cv_.vx + 8, std::max(cv_.vx + 8, cv_.vx + cv_.vw - w - 8));
        pos.y = std::clamp(pos.y, cv_.vy + 8, std::max(cv_.vy + 8, cv_.vy + cv_.vh - h - 8));
        ImGui::SetNextWindowPos(pos, ImGuiCond_Always);
        ImGui::SetNextWindowFocus();
        f.appearing = false;
    }
    ImGui::SetNextWindowBgAlpha(0.96f);
    ImGui::Begin(editing ? "Edit defect###defect_form" : "New defect###defect_form", nullptr,
                 ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoSavedSettings);
    const int w = f.rect.x1 - f.rect.x0, h = f.rect.y1 - f.rect.y0;
    const Region *g = ws_.find(f.region);
    std::string vs;
    const double um = g ? voxel_for(g->scroll, vs) : 0;
    if (um > 0) ImGui::Text("%s: %d x %d px = %.2f x %.2f mm", f.region.c_str(), w, h, w * um / 1000.0, h * um / 1000.0);
    else ImGui::Text("%s: %d x %d px", f.region.c_str(), w, h);
    ImGui::TextUnformatted("What is it?");
    for (int i = 0; i < kDefectKinds; i++) {
        if (i) ImGui::SameLine();
        uint8_t c[3];
        defect_colour(i, c);
        char label[48];
        std::snprintf(label, sizeof label, "%s (%d)", kDefectKindNames[i], i + 1);
        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(c[0] / 255.0f, c[1] / 255.0f, c[2] / 255.0f, 1));
        if (ImGui::RadioButton(label, f.kind == i)) { f.kind = i; f.refused.clear(); f.focus_comment = true; }
        ImGui::PopStyleColor();
        ui_mark(std::string("defect_kind_") + kDefectKindNames[i]);
    }
    ImGui::TextDisabled("Comment (optional). Enter saves; Ctrl+Enter starts a new line.");
    if (f.focus_comment) { ImGui::SetKeyboardFocusHere(); f.focus_comment = false; }
    if (ImGui::InputTextMultiline("##defect_comment", f.comment, sizeof f.comment,
                                  ImVec2(400 * dpi_, 3.6f * ImGui::GetTextLineHeightWithSpacing()),
                                  ImGuiInputTextFlags_EnterReturnsTrue | ImGuiInputTextFlags_CtrlEnterForNewLine))
        save = true;
    ui_mark("defect_comment");
    if (!f.refused.empty()) ImGui::TextColored(ImVec4(1, 0.45f, 0.35f, 1), "%s", f.refused.c_str());
    if (panel_button(editing ? "Save changes (Enter)" : "Save defect (Enter)", "defect_save")) save = true;
    ImGui::SameLine();
    if (panel_button("Cancel (Esc)", "defect_cancel")) cancel = true;
    ImGui::TextDisabled("Saved for agents in defects.json; edit or remove it under Annotate > Defects.");
    ImGui::End();
    if (cancel) defect_cancel("");
    else if (save) {
        std::string why;
        const bool ok = defect_save(why);
        message(why, !ok);
        if (!ok && defect_form_.open) banner(why, true, 5.0);
    }
}

void App::defect_panel()
{
    const Region *r = region();
    bool on = defect_mode_;
    ImGui::BeginDisabled(!r);
    if (ImGui::Checkbox("draw a defect (D)", &on) && on != defect_mode_) defect_toggle();
    ui_mark("defect_mode");
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::Checkbox("show##defects", &defects_show_);
    ImGui::SameLine();
    ImGui::Checkbox("all lines##defects", &defects_all_lines_);
    if (defect_mode_) ImGui::TextDisabled("drag a rectangle around the defect; then 1-4 (or click) and an optional comment");
    size_t here = 0;
    for (const Defect &d : defects_) here += r && d.region == r->name ? 1 : 0;
    if (!defects_loaded_) ImGui::TextDisabled("reading the defects...");
    else ImGui::TextDisabled("%zu on this line, %zu in the workspace", here, defects_.size());
    if (!defects_load_err_.empty()) ImGui::TextColored(ImVec4(1, 0.5f, 0.4f, 1), "%s", defects_load_err_.c_str());
    if (!defects_save_err_.empty())
        ImGui::TextColored(ImVec4(1, 0.5f, 0.4f, 1), "NOT saved yet (%zu waiting): %s -- retrying", defect_ops_.size(), defects_save_err_.c_str());
    else if (!defect_ops_.empty()) ImGui::TextDisabled("saving the defects...");
    std::string remove_id;
    const Defect *edit = nullptr;
    int shown = 0, hidden = 0;
    for (auto it = defects_.rbegin(); it != defects_.rend(); ++it) {   /* newest first */
        const Defect &d = *it;
        if (!defects_all_lines_ && (!r || d.region != r->name)) continue;
        if (shown >= 200) { hidden++; continue; }
        shown++;
        ImGui::PushID(d.id.c_str());
        uint8_t c[3];
        defect_colour(defect_kind(d.category), c);
        ImGui::TextColored(ImVec4(c[0] / 255.0f, c[1] / 255.0f, c[2] / 255.0f, 1), "%s", d.category.empty() ? "defect" : d.category.c_str());
        ImGui::SameLine();
        const int w = d.display.x1 - d.display.x0, h = d.display.y1 - d.display.y0;
        std::string when = d.created.substr(0, 16);
        if (when.size() > 10) when[10] = ' ';
        if (d.voxel_um > 0) ImGui::TextDisabled("%d x %d px (%.2f x %.2f mm)  %s UTC", w, h, w * d.voxel_um / 1000.0, h * d.voxel_um / 1000.0, when.c_str());
        else ImGui::TextDisabled("%d x %d px  %s UTC", w, h, when.c_str());
        const bool gone = !ws_.find(d.region);
        if (defects_all_lines_ || gone) ImGui::TextDisabled("  %s%s", d.region.c_str(), gone ? "  (line retired)" : "");
        ImGui::Indent();
        if (!d.comment.empty()) ImGui::TextWrapped("%s", d.comment.c_str());
        const std::string status = d.raw.str("status");    /* an agent's word on it, when one wrote one */
        if (!status.empty()) ImGui::TextColored(ImVec4(0.55f, 0.85f, 0.65f, 1), "status: %s", status.c_str());
        ImGui::Unindent();
        ImGui::BeginDisabled(gone);
        if (ImGui::SmallButton("show")) {
            if (!r || r->name != d.region) { pending_center_region_ = d.region; pending_center_ = d.display; open_region(d.region); }
            else center_on(d.display);
        }
        ImGui::EndDisabled();
        ImGui::SameLine();
        if (ImGui::SmallButton("edit")) edit = &d;
        ImGui::SameLine();
        if (confirm_defect_remove_ != d.id) { if (ImGui::SmallButton("remove...")) confirm_defect_remove_ = d.id; }
        else {
            if (ImGui::SmallButton("yes, remove it")) remove_id = d.id;
            ImGui::SameLine();
            if (ImGui::SmallButton("keep")) confirm_defect_remove_.clear();
        }
        ImGui::PopID();
    }
    if (hidden) ImGui::TextDisabled("... and %d older (all are in the file)", hidden);
    if (edit) defect_edit(*edit);
    if (!remove_id.empty()) {
        std::string why;
        const bool ok = defect_remove(remove_id, why);
        message(why, !ok);
        confirm_defect_remove_.clear();
    }
    ImGui::TextDisabled("file: %s", defects_path(ws_dir_).c_str());
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Agents read this file: each defect's category, comment, line, its rectangle on the line, in the\n"
                          "region pack and on the sheet, the view on screen, and a picture (defects/<id>.png).\n"
                          "docs/annotator.md, 'Defects'.");
}

#include "ann_area_ui.inc"

bool App::closeup_request(const Box &asked, std::string &msg)
{
    const Region *r = region();
    if (!r) { msg = "no line open"; return false; }
    if (!cu_repair_id_.empty()) {
        if (loading_ || r->name!=cu_repair_region_ || region_retired_) {
            msg="Open the selected close-up before choosing its repair area.";return false;
        }
        auto crops=display_to_crop_rects(asked,r->turns);
        if (crops.empty()) { msg="Select an area on this close-up.";return false; }
        Box b=crops[0];for (const auto &q:crops)
            b={std::min(b.x0,q.x0),std::min(b.y0,q.y0),std::max(b.x1,q.x1),std::max(b.y1,q.y1)};
        if (b.x1-b.x0<16 || b.y1-b.y0<16) { msg="Select at least 16 x 16 pixels.";return false; }
        std::vector<std::string> args={"repair",cu_repair_id_,"--region",r->name,"--rect",
            std::to_string(b.x0),std::to_string(b.y0),std::to_string(b.x1),std::to_string(b.y1)};
        last_closeup_argv_.clear();for (const auto &a:args) last_closeup_argv_+=a+" ";
        closeup_cmd(args,"Quadribbon repair");cu_repair_id_.clear();cu_repair_region_.clear();
        msg="Quadribbon repair requested. Review the new close-up before applying it to the line.";return true;
    }
    bool repair=cu_operation_==3;
    if (region_retired_ || (repair?loading_ || (r->line<0 && r->preview_id.empty()):
                          !r->preview_id.empty() || r->line<0)) {
        msg = "a close-up box goes on a strip line (not on a preview, a retired line or a control region)";
        return false;
    }
    Box rect{std::max(0, asked.x0), std::max(0, asked.y0), std::min(r->width, asked.x1), std::min(r->height, asked.y1)};
    std::vector<Box> crops = display_to_crop_rects(rect, r->turns);
    if (crops.empty()) { msg = "the box is off the line"; return false; }
    Box b = crops[0];
    for (const Box &c : crops) {
        b.x0 = std::min(b.x0, c.x0); b.y0 = std::min(b.y0, c.y0);
        b.x1 = std::max(b.x1, c.x1); b.y1 = std::max(b.y1, c.y1);
    }
    int minimum=repair?16:256;
    if (b.x1-b.x0<minimum || b.y1-b.y0<minimum) {
        msg=repair?"Select at least 16 x 16 pixels.":"a close-up box needs at least 256 x 256 px of the line";return false;
    }
    std::string operation=closeup_operations[cu_operation_], label=closeup_operation_name(operation);
    std::vector<std::string> args{"request", r->name, std::to_string(b.x0), std::to_string(b.y0), std::to_string(b.x1),
                                  std::to_string(b.y1)};
    args.insert(args.end(),{"--operation",operation});
    if(!repair && cu_grow_mm_>0) args.insert(args.end(),{"--grow-mm",std::to_string(cu_grow_mm_)});
    if (cu_operation_==0 && cu_improve_) {                 /* improve: one CPU job churns close-up variations for the hours */
        char h[32];
        std::snprintf(h, sizeof h, "%.1f", (double)cu_improve_h_);
        args.push_back("--improve");
        args.push_back(h);
    }
    last_closeup_argv_.clear();
    for (const std::string &a : args) last_closeup_argv_ += a + " ";
    if (repair) {
        closeup_cmd(args,label);
        msg="Quadribbon repair requested. Review the new close-up before applying it to the line.";return true;
    }
    std::string line = r->name, where = "[" + std::to_string(b.x0) + " " + std::to_string(b.y0) + " " +
                                        std::to_string(b.x1) + " " + std::to_string(b.y1) + "]";
    /* the box is on the line from now on, saying what happens to it (see PendingCloseup) */
    cu_pending_.erase(std::remove_if(cu_pending_.begin(), cu_pending_.end(),
                                     [&](const PendingCloseup &p) { return p.line == line && p.operation==operation && same_box(p.rect, b); }),
                      cu_pending_.end());
    PendingCloseup pc;
    pc.line = line;
    pc.operation = operation;
    pc.rect = b;
    pc.t = now_s();
    {
        char st[80];
        if (cu_operation_==0 && cu_improve_) std::snprintf(st, sizeof st, "asking the orchestrator (improve %.1f h)", (double)cu_improve_h_);
        else std::snprintf(st, sizeof st, "asking the orchestrator");
        pc.state = st;
    }
    {
        const std::string u = utc_iso();                  /* 2026-10-09T18:37:40.123456+00:00 -> cu20261009T183740Z */
        pc.id_floor = "cu" + u.substr(0, 4) + u.substr(5, 2) + u.substr(8, 2) + "T" + u.substr(11, 2) + u.substr(14, 2) +
                      u.substr(17, 2) + "Z";
    }
    cu_pending_.push_back(pc);
    orch_.submit(closeup_job(root_, args, "annotator: " + label + " of " + line + " " + where, 4),
                 [this, line, where, b, operation, label](int64_t id, std::string e) {
                     ui_post([this, id, e, line, where, b, operation, label] {
                         for (PendingCloseup &p : cu_pending_)
                             if (p.line == line && p.operation==operation && same_box(p.rect, b) && !p.failed && p.job == 0) {
                                 if (id > 0) { p.job = id; p.state = "queued as orchestrator job " + std::to_string(id); }
                                 else { p.failed = true; p.failed_at = now_s(); p.error = "the orchestrator refused it: " + e; }
                             }
                         if (id > 0) {
                             watched_jobs_.push_back(id);
                             banner(label + " requested (job " + std::to_string(id) + "). Follow progress and open the result under Close-ups / Review.", false);
                         } else {
                             banner(label + " NOT requested -- the orchestrator refused it: " + e, true, 12.0);
                         }
                     });
                 });
    msg = "Submitting " + label + " for " + line + " " + where + " ...";
    return true;
}

void App::closeup_rotate(const CloseupInfo &c, int degrees)
{
    if(c.state!="staged" || c.accepted || c.imp_running || cu_rotation_jobs_.count(c.id) ||
       cu_decided_.count(c.id) || (degrees!=90 && degrees!=180 && degrees!=270)) return;
    stroke_end(false);
    cu_rotation_jobs_[c.id]=0;
    if(!region() || region()->name!=c.preview) closeup_open(c,false);
    Json spec=closeup_job(root_,{"rotate",c.id,std::to_string(degrees),"--from-preview",c.preview},
                           "Rotate close-up reading orientation "+c.id,4);
    /* Exact label/map permutations hold several 2-D planes. Admit the expanded
     * canvas before starting; a large reading turn must not be an uncapped job. */
    const Region *preview=ws_.find(c.preview), *line=ws_.find(c.line);
    double w=preview?preview->width:0, h=preview?preview->height:0;
    double extent=w+h+32, rows=std::max(h,line?(double)line->height:h)+extent;
    double gib=(32.0*extent*rows+16.0*w*h)/(1024.0*1024.0*1024.0)+1.0;
    Json resources=Json::object();resources.set("mem_gb",Json::number(std::max(4.0,std::ceil(gib))));
    resources.set("threads",Json::number(2));resources.set("gpu",Json::string("none"));
    spec.set("resources",resources);spec.set("mem_cap",Json::boolean(true));
    spec.set("submit_key",Json::string("annotator:closeup:"+c.id+":rotate:"+c.preview+":"+std::to_string(degrees)));
    orch_.submit(spec,[this,id=c.id](int64_t job,std::string err) {
        ui_post([this,id,job,err] {
            if(job>0) { cu_rotation_jobs_[id]=job;watched_jobs_.push_back(job);
                banner("Preparing a rotated preview. Review it before applying to the line.",false); }
            else { cu_rotation_jobs_.erase(id);banner("Rotation could not be queued: "+err,true); }
        });
    });
}

void App::closeup_step(const std::string &step, const CloseupInfo &c)
{
    if (cu_decided_.count(c.id)) { message("close-up " + c.id + ": already " + cu_decided_[c.id] + "ed: no change of mind", true); return; }
    cu_decided_[c.id] = step;                             /* taken now: its buttons go */
    const Region *r = region();
    if (step == "accept") {
        /* Save the decision independently of the strip writer and scheduler. The already prepared preview stays
         * writable until publication asks for the short label handoff. */
        bool on_line = r && (r->name == c.line || std::find(c.lines.begin(), c.lines.end(), r->name) != c.lines.end());
        if (on_line && !ws_.find(c.preview)) {
            cu_decided_.erase(c.id);
            message("close-up " + c.id + ": its preview is not in the workspace yet -- try again in a moment", true);
            return;
        }
        /* The state watcher returns to the line after workspace metadata has arrived. A job-completion return
         * here also caused a second reload (and sometimes opened the old dimensions before workspace refresh). */
        stroke_end(false);
        if (on_line) open_region(c.preview);
        std::string workspace=ws_dir_;
        decisions_.post([this,c,workspace] {
            Json receipt;std::string err;
            bool ok=save_closeup_accept(workspace,c.id,receipt,err);
            ui_post([this,c,ok,err] {
                if(!ok) {cu_decided_.erase(c.id);banner(err,true);return;}
                accepted_saved_.insert(c.id);
                for(auto &item:closeups_)if(item.id==c.id)item.accepted=true;
                banner("Accepted. You can keep annotating this preview while the full line updates.",false);
                closeup_apply(c);
            });
            if(ok) history_writer_.post({workspace,c.id,"accepted"});
        });
        return;
    }
    std::string id = c.id, line = c.line;
    orch_.submit(closeup_job(root_, {step, c.id}, "annotator: close-up " + c.id + " " + step + " (" + c.line + ")",
                             step == "accept" ? 24 : 4),
                 [this, step, id, line](int64_t jid, std::string e) {
                     ui_post([this, step, id, line, jid, e] {
                         if (jid > 0) {
                             watched_jobs_.push_back(jid);
                             message("close-up " + id + ": " + step + " queued (orchestrator job " + std::to_string(jid) + ")" +
                                     (step == "accept" ? "; " + line + " is rebuilt with the close-up in" : ""));
                         } else {
                             cu_decided_.erase(id);
                             message("the orchestrator refused the " + step + ": " + e, true);
                         }
                     });
                 });
}

void App::closeup_apply(const CloseupInfo &c)
{
    accept_submitted_[c.id]=true;
    int64_t previous=0;
    for(const auto &job:orch_jobs_) if(job.has_tag(c.id) && job.has_tag("accept")) {
        if(!job.finished()) {watched_jobs_.push_back(job.id);return;}
        previous=std::max(previous,job.id);
    }
    Json spec=closeup_job(root_,{"accept",c.id},"Update accepted close-up "+c.id+" ("+c.line+")",24);
    /* HTTP retries share a key; a new attempt after a failed job must not resolve back to that failed job. */
    spec.set("submit_key",Json::string("annotator:closeup:"+c.id+":accept:after:"+std::to_string(previous)));
    orch_.submit(spec,[this,id=c.id](int64_t job,std::string err) {
        ui_post([this,id,job,err] {
            if(job>0) watched_jobs_.push_back(job);
            else banner("Acceptance saved. The strip update could not be queued: "+err+". Use Retry strip update.",true,15);
        });
    });
}

void App::closeup_finish_preview(const CloseupInfo &c)
{
    if(preview_closing_==c.id) return;
    stroke_end(false);
    preview_closing_=c.id;
    auto lab=labels_, bad=bad_;auto loaded=labels_loaded_;
    labels_=std::make_shared<Labels>();bad_=std::make_shared<Labels>();
    watch_set_labels(labels_);                          /* no UI action can race the old writers' close */
    auto lease=std::move(preview_lease_);
    auto saved=std::make_shared<std::promise<void>>();
    closing_regions_[c.preview]=saved->get_future().share();
    saver_.post([lab,bad,loaded,lease,saved] {
        if(loaded.valid())loaded.wait();
        lab->close();bad->close();saved->set_value();
        /* lease is released only after both asynchronous writers finish. */
    });
    banner(c.orienting?"Saving your strokes for the rotated preview...":
                       "The full line is ready. Saving your latest strokes and opening it...",false);
}

void App::center_on(const Box &b)
{
    auto boxes=cv_.layout.display_boxes(b);
    Box bounds=b;
    if(!boxes.empty()) {
        bounds=boxes.front();
        for(const Box &a:boxes)bounds={std::min(bounds.x0,a.x0),std::min(bounds.y0,a.y0),std::max(bounds.x1,a.x1),std::max(bounds.y1,a.y1)};
    }
    cv_.cx = (bounds.x0 + bounds.x1) / 2.0;
    cv_.cy = (bounds.y0 + bounds.y1) / 2.0;
    double w = std::max(1, bounds.x1 - bounds.x0), h = std::max(1, bounds.y1 - bounds.y0);
    cv_.zoom = std::max(1e-4, std::min(16.0, 0.6 * std::min(cv_.vw / w, cv_.vh / h)));
}

void App::set_depth(int k)
{
    const Region *r = region();
    if (!r) return;
    if (st_.view.filter == "sheet") st_.view.filter = "raw";
    st_.view.k = std::min(std::max(k, -r->centre), r->depth - 1 - r->centre);
    request_view();
    request_overlay();
}

void App::set_mode(const std::string &mode)
{
    st_.view.mode = mode;
    if (st_.view.filter == "sheet") st_.view.filter = "raw";
    request_view();
}

void App::set_band(int w)
{
    st_.view.w = std::min(8, std::max(0, w));
    if (st_.view.filter == "sheet") st_.view.filter = "raw";
    if (st_.view.mode == "single" || st_.view.mode == "grad") st_.view.mode = "max";
    request_view();
}

void App::toggle_depth()
{
    st_.view.filter = st_.view.filter == "sheet" ? "raw" : "sheet";
    request_view();
}

void App::submit_handoff(const std::string &action)
{
    if(handoff_busy_ || !handoff_path_[0])return;
    handoff_busy_=true;handoff_job_=0;handoff_config_.clear();
    const char *test_results=test_offscreen_?std::getenv("ANNOTATOR_TEST_HANDOFF_RESULTS"):nullptr;
    std::string result_dir=test_results?test_results:join_path(root_,"output/handoffs/requests");
    handoff_result_=join_path(result_dir,std::to_string((uint64_t)(now_s()*1000000))+".json");
    std::string lines=handoff_all_?"all":(region()?region()->name:"all");
    Json spec=handoff_job(root_,ws_dir_,annotate_config_path(root_),action,handoff_path_,lines,handoff_result_);
    handoff_message_="Saving annotations...";
    stroke_end(false);labels_->request_flush();bad_->request_flush();
    auto lab=labels_,bad=bad_;
    auto closing=closing_regions_;auto loaded=labels_loaded_;
    saver_.post([this,lab,bad,spec,closing,loaded] {
        if(loaded.valid())loaded.wait();
        for(const auto &entry:closing)if(entry.second.valid())entry.second.wait();
        lab->request_flush();bad->request_flush();
        lab->wait_writes();bad->wait_writes();
        std::string error=lab->take_write_error(), bad_error=bad->take_write_error();
        ui_post([this,spec,error,bad_error] {
            if(!error.empty() || !bad_error.empty()) {
                handoff_busy_=false;handoff_message_="Save failed: "+error+" "+bad_error;return;
            }
            handoff_message_="Waiting to transfer ZIP...";
            orch_.submit(spec,[this](int64_t id,std::string err) {
                ui_post([this,id,err] {
                    if(id<=0){handoff_busy_=false;handoff_message_="ZIP transfer failed: "+err;}
                    else {handoff_job_=id;watched_jobs_.push_back(id);}
                });
            });
        });
    });
}

void App::panel_handoff(bool up)
{
    if(!ImGui::CollapsingHeader("Open / save annotation ZIP",ImGuiTreeNodeFlags_DefaultOpen))return;
    ImGui::TextWrapped("Carry CT views, maps, annotations, models and saved intermediate views to another computer.");
    ImGui::InputText("ZIP or folder",handoff_path_,sizeof(handoff_path_));
    ImGui::BeginDisabled(handoff_busy_);
    if(ImGui::Button("Choose ZIP...")) {
        std::string path=choose_zip(handoff_path_,false);
        if(!path.empty())std::snprintf(handoff_path_,sizeof(handoff_path_),"%s",path.c_str());
    }
    ImGui::SameLine();
    if(ImGui::Button("Save as...")) {
        std::string path=choose_zip(handoff_path_,true);
        if(!path.empty())std::snprintf(handoff_path_,sizeof(handoff_path_),"%s",path.c_str());
    }
    ImGui::Checkbox("All workspace views",&handoff_all_);
    ImGui::BeginDisabled(!up || ws_.regions.empty() || loading_);
    if(panel_button("Save ZIP","handoff:export"))submit_handoff("export");
    ImGui::EndDisabled();ImGui::SameLine();ImGui::BeginDisabled(!up);
    if(panel_button("Open ZIP","handoff:import"))submit_handoff("import");
    ImGui::EndDisabled();ImGui::EndDisabled();
    if(!handoff_config_.empty() && ImGui::Button("Open imported workspace")) {
        std::string error;if(!open_annotator_config(handoff_config_,error))handoff_message_=error;
    }
    if(!handoff_message_.empty())ImGui::TextWrapped("%s",handoff_message_.c_str());
    if(!up)ImGui::TextWrapped("The orchestrator must be running for ZIP transfers.");
}

void App::submit_model_job(const std::string &what, const std::string &scroll)
{
    Json spec = model_job(root_, ws_, what, scroll, orch::machine_role_gpu(machine_, "annotation"));
    if (what == "retrain") {                              /* the run snapshots the masks as saved: saved first, off the UI thread */
        message("saving the masks, then asking the orchestrator to retrain " + scroll + "...");
        Labels *lab = labels_.get();                      /* runs on that line's writer thread, which outlives the call */
        std::string ws_dir = ws_dir_;
        labels_->request_flush();
        bad_->request_flush();
        std::shared_ptr<Labels> badl = bad_;
        labels_->after_writes([this, lab, badl, ws_dir, spec, scroll] {
            badl->wait_writes();                            /* the bad pixels' strokes on disk before the retrain's snapshot */
            std::string err = lab->take_write_error(), live = live_external_run(ws_dir);
            ui_post([this, err, live, spec, scroll] {
                if (!live.empty()) { message("run " + live + " is still going (its status.json moved within 15 min)", true); return; }
                if (!err.empty()) { message(err, true); return; }
                message("asking the orchestrator to retrain " + scroll + "...");
                orch_.submit(spec, [this, scroll](int64_t id, std::string e) {
                    ui_post([this, id, e, scroll] {
                        if (id > 0) { watched_jobs_.push_back(id); message("orchestrator job " + std::to_string(id) + ": retrain " + scroll + " queued"); }
                        else message("the orchestrator refused the job: " + e, true);
                    });
                });
            });
        });
        return;
    }
    message("asking the orchestrator to make the base maps...");
    orch_.submit(spec, [this, what, scroll](int64_t id, std::string err) {
        ui_post([this, id, err, what, scroll] {
            if (id > 0) {
                watched_jobs_.push_back(id);
                message("orchestrator job " + std::to_string(id) + ": " + (what == "retrain" ? "retrain " + scroll : "base maps") + " queued");
            } else {
                message("the orchestrator refused the job: " + err, true);
            }
        });
    });
}

void App::chart_turn_submit(const Region *r, int piece, int rot, bool flip)
{
    if (!r || r->sheet.empty() || piece < 0) { message("no chart to turn", true); return; }
    Json spec = chart_turn_job(root_, r->sheet, piece, rot, flip);
    message("asking the orchestrator to turn chart " + std::to_string(piece) + " of " + r->sheet + " and re-pack the sheet...");
    orch_.submit(spec, [this, piece, sheet = r->sheet](int64_t id, std::string err) {
        ui_post([this, id, err, piece, sheet] {
            if (id > 0) {
                watched_jobs_.push_back(id);
                message("orchestrator job " + std::to_string(id) + ": chart " + std::to_string(piece) + " of " + sheet +
                        " turns; the lines reload when the re-pack lands");
            } else {
                message("the orchestrator refused the job: " + err, true);
            }
        });
    });
}

/* ---- the frame ----------------------------------------------------------------------- */

void App::periodic()
{
    /* memory only: the file checks are the watcher thread's, the writes the line's writer thread's */
    double t = now_s();
    if (t - last_periodic_ < 1.0) return;
    last_periodic_ = t;
    /* the stroke log written by another program (the 8765 explorer, label_port.py): this app's masks are stale */
    if (labels_->is_open() && !loading_ && !labels_elsewhere_ && labels_->changed_elsewhere()) {
        labels_elsewhere_ = true;
        message("the labels of " + img_.region.name + " were changed outside this app (the old explorer?): reload the line before painting", true);
    }
    std::string werr = labels_->take_write_error();
    if (!werr.empty()) message(werr, true);
    /* the masks: saved on the writer thread a few seconds after the last stroke */
    if (bad_->dirty() && !live_.active && t - bad_->last_change() > 3.0) bad_->request_flush();
    if (cands_failed_ && cands_pending_ == 0 && t >= cands_retry_at_) cands_save();   /* a candidate save the disk refused */
    defect_pump();                                        /* a defect change the disk or another writer refused */
    {
        std::string berr = bad_->take_write_error();
        if (!berr.empty()) message("bad pixels: " + berr, true);
    }
    if (labels_->dirty() && !live_.active && t - labels_->last_change() > 3.0 && t - last_flush_try_ > 3.0) {
        last_flush_try_ = t;
        labels_->request_flush();
    }
    /* orchestrator jobs this app watches: a finished retrain brings new maps (seen by the stamp above) */
    bool up = false;
    std::vector<OrchJob> jobs;
    std::string err;
    orch_.snapshot(up, jobs, err);
    orch_jobs_ = jobs;
    if(handoff_busy_ && handoff_job_>0 && !handoff_reading_)for(const auto &j:jobs)if(j.id==handoff_job_) {
        handoff_message_=j.state+(j.summary.empty()?"":" - "+j.summary);
        if(j.finished()) {
            handoff_reading_=true;
            const std::string path=handoff_result_,state=j.state;
            loader_.post([this,path,state] {
                std::string text;Json result;
                bool ok=read_file(path,text) && !orch::json_parse(text,result);
                ui_post([this,result,ok,state] {
                    handoff_busy_=false;handoff_reading_=false;
                    handoff_message_=ok?result.str("message"):"ZIP transfer "+state+"; see Models and jobs for its log.";
                    handoff_config_=ok && result.str("status")=="complete"?result.str("config"):"";
                    if(!handoff_config_.empty() && !test_offscreen_) {
                        std::string err;if(!open_annotator_config(handoff_config_,err))handoff_message_+="; "+err;
                    }
                });
            });
        }
        break;
    }
    if(up) for(const auto &c:closeups_) if(c.accepted && c.state!="accepted" && c.error.empty() && !accept_submitted_.count(c.id)) {
        bool active=false;
        for(const auto &j:jobs)if(j.has_tag(c.id) && j.has_tag("accept") && !j.finished())active=true;
        if(!active)closeup_apply(c);                    /* restart between saving the decision and submitting its job */
    }
    /* the close-up boxes asked for here: their request job's fate, until closeup_splice lists them */
    for (PendingCloseup &p : cu_pending_) {
        if (p.failed || p.job <= 0) continue;
        for (const OrchJob &j : jobs) {
            if (j.id != p.job) continue;
            if (j.state == "failed" || j.state == "cancelled") {
                p.failed = true;
                p.failed_at = t;
                p.error = !j.last_line.empty() ? j.last_line : j.summary;
                banner("the close-up of " + p.line + " was NOT made: " + p.error.substr(0, 220), true, 15.0);
            } else {
                p.state = j.state == "succeeded" ? "requested: its processing steps are queued"
                                                 : "orchestrator job " + std::to_string(j.id) + " " + j.state +
                                                       (j.summary.empty() ? "" : " -- " + j.summary.substr(0, 80));
            }
        }
    }
    cu_pending_.erase(std::remove_if(cu_pending_.begin(), cu_pending_.end(), [&](const PendingCloseup &p) {
                          if (p.failed) return t - p.failed_at > kCuFailedShowS;
                          for (const CloseupInfo &c : closeups_)
                              if (c.line == p.line && c.operation==p.operation && same_box(c.rect, p.rect) &&
                                  ((c.id.size() >= p.id_floor.size() && c.id.substr(0,p.id_floor.size()) >= p.id_floor) ||
                                   (p.state.find("requested:") == 0 && c.state!="discarded" && c.state!="accepted" && c.state!="failed")))
                                  { if (panel_tab_==1 && !cu_new_) cu_focus_=c.id;return true; } /* listed: made for this box */
                          return t - p.t > 7200.0;
                      }),
                      cu_pending_.end());
    for (const OrchJob &j : jobs) {
        if(j.finished()) for(auto it=cu_rotation_jobs_.begin();it!=cu_rotation_jobs_.end();) {
            if(it->second==j.id) it=cu_rotation_jobs_.erase(it); else ++it;
        }
        std::string &was = job_states_[j.id];
        if (!was.empty() && was != j.state && (j.state == "succeeded" || j.state == "failed" || j.state == "cancelled"))
            message("orchestrator job " + std::to_string(j.id) + " " + j.state + ": " + (j.summary.empty() ? j.name : j.summary), j.state != "succeeded");
        if (!was.empty() && was != j.state && j.state == "succeeded" && j.has_tag("closeup") && j.has_tag("accept"))
            for (auto it = cu_return_.begin(); it != cu_return_.end(); ++it)
                if (j.has_tag(it->first)) {                   /* baked: back to the line, on the box, if still on its preview */
                    const Region *cur = region();
                    if (!cur || cur->preview_id == it->first || region_retired_) {
                        pending_center_region_ = it->second.first;
                        pending_center_ = it->second.second;
                        open_region_impl(it->second.first, true);
                    }
                    message("close-up " + it->first + " is packed into " + it->second.first);
                    cu_return_.erase(it);
                    break;
                }
        was = j.state;
    }
}

void App::key_action(int k)
{
    note(std::string("key ") + (char)k);
    switch (k) {
    case VK_ESCAPE: stroke_end(true); workflow_clear(); break;
    case 'W': case VK_PRIOR: set_depth(st_.view.k + 1); break;
    case 'S': case VK_NEXT: set_depth(st_.view.k - 1); break;
    case 'V': toggle_depth(); break;
    case '[': st_.brush = std::max(1.0f, st_.brush - 1.0f); break;
    case ']': st_.brush = std::min(60.0f, st_.brush + 1.0f); break;
    /* 2026-10-25 (user: "Add a new defect tool (d)"): D draws a defect; the band moved to Shift+D / Shift+A */
    case 'D': defect_toggle(); break;
    case 'd': set_band(st_.view.w + 1); break;
    case 'a': set_band(st_.view.w - 1); break;
    case 'F': {
        int i = 0;
        while (i < 6 && st_.view.filter != kFilters[i]) i++;
        st_.view.filter = kFilters[(i + 1) % 6];
        request_view();
        request_overlay();
        break;
    }
    case 'O': st_.overlay_on = !st_.overlay_on; request_overlay(); break;
    case 'M': look_.solo = !look_.solo; break;
    case 'H': st_.heat = !st_.heat; break;               /* the map's look: heat <-> black on white (11-02 evening) */
    case 'G':                                             /* the map levelled <-> as read (11-09, the user; ann_level.h) */
        st_.level = !st_.level;
        banner(st_.level ? "Ink levelled: saturated zones lose their pedestal, strokes stay (G: as read)" : "Ink as read (G: levelled)", false, 2.0);
        break;
    case 'T':                                             /* the ink: the base model's <-> the newest fine-tune (11-05, the user) */
        st_.overlay = st_.overlay == "@base" ? "@ft" : "@base";
        st_.overlay_on = true;
        request_overlay();
        banner(st_.overlay == "@base" ? "Ink: the base model (T: the newest fine-tune)" : "Ink: the newest fine-tune (T: the base model)", false, 2.0);
        break;
    case 'L':                                             /* the annotations hidden: just the ink (11-05, the user) */
        st_.labels_on = !st_.labels_on;
        banner(st_.labels_on ? "Annotations shown (L hides them)" : "Annotations hidden: just the ink (L shows them)", false, 2.0);
        break;
    case 'B': blink_until_ = now_s() + 0.35; break;
    case 'P':
        painting_ = !painting_; stroke_end(false);
        if (painting_) cu_mode_ = cand_mode_ = cand_drag_ = defect_mode_ = false;
        break;
    case '1': st_.cls = LAB_INK; erase_ = false; layer_ = LAYER_LABELS; break;
    case '2': st_.cls = LAB_NOTINK; erase_ = false; layer_ = LAYER_LABELS; break;
    case '3': st_.cls = LAB_UNSURE; erase_ = false; layer_ = LAYER_LABELS; break;
    case '4': erase_ = false; layer_ = LAYER_BAD; break;      /* bad pixels: out of training and of the maps */
    case '5': st_.cls = LAB_LETTER; erase_ = false; layer_ = LAYER_LABELS; break;
    /* 2026-10-09 (user: "E now only erases *mask* - I have no way of erasing ink annotations"): E always erases the ink
     * labels, Shift+E ('e') the bad pixels -- E used to erase on the brush's layer, so after 4 it kept erasing the mask */
    case 'E': erase_ = true; layer_ = LAYER_LABELS; break;
    case 'e': erase_ = true; layer_ = LAYER_BAD; break;
    default: break;
    }
}

void App::handle_keys()
{
    ImGuiIO &io = ImGui::GetIO();
    if (io.WantTextInput) return;
    if(rotation_pick_ && ImGui::IsKeyPressed(ImGuiKey_Escape,false)) {rotation_pick_=false;return;}
    if (defect_form_.open || defect_form_frame_) return;  /* its own keys: 1-4, Enter, Esc (defect_form_window) */
    bool ctrl = io.KeyCtrl, shift = io.KeyShift;
    if (io.KeyAlt && ImGui::IsKeyPressed(ImGuiKey_Q, false)) { area_start(); return; }
    if (area_active_) {
        if (ctrl && ImGui::IsKeyPressed(ImGuiKey_Z, false)) { area_undo(); return; }
        if (ctrl && ImGui::IsKeyPressed(ImGuiKey_Y, false)) return;
        if (ImGui::IsKeyPressed(ImGuiKey_Escape, false)) { area_active_=false; area_drag_=-1; return; }
        if (ImGui::IsKeyPressed(ImGuiKey_Enter, false) && !area_draft_.closed && area_draft_.outline.size()>=3) {
            area_remember(); area_draft_.closed=true; return;
        }
    }
    if (ctrl && ImGui::IsKeyPressed(ImGuiKey_Z, false)) { do_undo(shift); return; }
    if (ctrl && ImGui::IsKeyPressed(ImGuiKey_Y, false)) { do_undo(true); return; }
    /* the Line list's - / + (PageUp / PageDown alone stay the depth) */
    if (ctrl && !io.KeyAlt && ImGui::IsKeyPressed(ImGuiKey_PageUp, false)) { step_line(-1); return; }
    if (ctrl && !io.KeyAlt && ImGui::IsKeyPressed(ImGuiKey_PageDown, false)) { step_line(+1); return; }
    if (ctrl || io.KeyAlt) return;
    const Region *r = region();
    if (ImGui::IsKeyPressed(ImGuiKey_W)) key_action('W');
    if (ImGui::IsKeyPressed(ImGuiKey_S)) key_action('S');
    if (ImGui::IsKeyPressed(ImGuiKey_PageUp)) key_action(VK_PRIOR);
    if (ImGui::IsKeyPressed(ImGuiKey_PageDown)) key_action(VK_NEXT);
    if (ImGui::IsKeyPressed(ImGuiKey_LeftBracket)) key_action('[');
    if (ImGui::IsKeyPressed(ImGuiKey_RightBracket)) key_action(']');
    if (shift && ImGui::IsKeyPressed(ImGuiKey_D)) key_action('d');      /* the band: Shift+D wider, Shift+A narrower */
    if (shift && ImGui::IsKeyPressed(ImGuiKey_A)) key_action('a');
    if (!shift && ImGui::IsKeyPressed(ImGuiKey_D, false)) key_action('D');   /* draw a defect */
    const struct { ImGuiKey key; int k; } once[] = {{ImGuiKey_F, 'F'}, {ImGuiKey_O, 'O'}, {ImGuiKey_M, 'M'}, {ImGuiKey_B, 'B'}, {ImGuiKey_P, 'P'},
                                                    {ImGuiKey_1, '1'}, {ImGuiKey_2, '2'}, {ImGuiKey_3, '3'}, {ImGuiKey_4, '4'}, {ImGuiKey_5, '5'},
                                                    {ImGuiKey_E, 'E'}, {ImGuiKey_V, 'V'}, {ImGuiKey_H, 'H'}, {ImGuiKey_T, 'T'},
                                                    {ImGuiKey_L, 'L'}, {ImGuiKey_G, 'G'}};
    for (const auto &o : once)
        if (ImGui::IsKeyPressed(o.key, false)) key_action(o.k == 'E' && ImGui::GetIO().KeyShift ? 'e' : o.k);   /* Shift+E: bad pixels */
    if (ImGui::IsKeyPressed(ImGuiKey_Escape, false)) key_action(VK_ESCAPE);
    if (ImGui::IsKeyPressed(ImGuiKey_Q, false)) {         /* draw a First Letters submission candidate */
        area_active_=false;
        cand_mode_ = !cand_mode_;
        cu_mode_ = false;
        cand_drag_ = false;
        defect_mode_ = false;
        if (cand_mode_) { painting_ = false; stroke_end(false); }
    }
    if (ImGui::IsKeyPressed(ImGuiKey_C, false)) {         /* + New: click charts to queue their close-ups (no box drawing) */
        panel_tab_ = 1;
        cu_new_ = true;
        cu_mode_ = cand_mode_ = cand_drag_ = defect_mode_ = false;
        painting_ = false;
        stroke_end(false);
    }
    if (ImGui::IsKeyPressed(ImGuiKey_X, false)) {         /* pin the cross-sections at the mouse, or close them */
        if (xs_.pinned) xs_.pinned = false;
        else {
            double x, y;
            cv_.to_image(io.MousePos.x, io.MousePos.y, x, y);
            xsec_pin(x, y);
        }
    }
    if (io.MousePos.x >= cv_.vx && io.MousePos.x < cv_.vx + cv_.vw && io.MousePos.y >= cv_.vy && io.MousePos.y < cv_.vy + cv_.vh) {
        /* the chart under the mouse while it is over the canvas (the Tools panel's "Chart orientation" acts on the
         * last one pointed at, so moving to the panel's buttons keeps it) */
        double x = 0, y = 0;
        cv_.to_image(io.MousePos.x, io.MousePos.y, x, y);
        int cx = (int)std::floor(x), cy = (int)std::floor(y);
        if (r) turn_point(r->turns, cx, cy);
        int under = -1;
        for (const Fragment &f : frags_)
            if (f.piece >= 0 && f.closeup.empty() && cx >= f.crop.x0 && cx < f.crop.x1 && cy >= f.crop.y0 && cy < f.crop.y1) under = f.piece;
        if (under >= 0) hover_piece_ = under;
    }
    if (ImGui::IsKeyPressed(ImGuiKey_Home, false) || ImGui::IsKeyPressed(ImGuiKey_0, false)) fit();
    double step = 80.0 / cv_.zoom * (cv_.rot180 ? -1 : 1);
    if (ImGui::IsKeyPressed(ImGuiKey_LeftArrow)) cv_.cx -= step;
    if (ImGui::IsKeyPressed(ImGuiKey_RightArrow)) cv_.cx += step;
    if (ImGui::IsKeyPressed(ImGuiKey_UpArrow)) cv_.cy -= step;
    if (ImGui::IsKeyPressed(ImGuiKey_DownArrow)) cv_.cy += step;
    if (ImGui::IsKeyPressed(ImGuiKey_Equal) || ImGui::IsKeyPressed(ImGuiKey_KeypadAdd)) cv_.zoom *= 1.25;
    if (ImGui::IsKeyPressed(ImGuiKey_Minus) || ImGui::IsKeyPressed(ImGuiKey_KeypadSubtract)) cv_.zoom /= 1.25;
    (void)r;
}

void App::xsec_release()
{
    for (int s = 0; s < 2; s++) {
        xs_.img[s].release();
        xs_.rgba[s].clear();
        xs_.tw[s] = xs_.th[s] = 0;
    }
}

void App::xsec_pin(double fx, double fy)
{
    note("cross-sections");
    const Region *r = region();
    if (!r) return;
    int x = (int)std::floor(fx), y = (int)std::floor(fy);
    if (x < 0 || y < 0 || x >= r->width || y >= r->height) return;
    xs_.pinned = true;
    xs_.x = x;
    xs_.y = y;
    int gen = ++xs_.gen;
    xs_.busy = true;
    int a0 = std::max(0, x - xs_.half), a1 = std::min(r->width, x + xs_.half + 1);
    int b0 = std::max(0, y - xs_.half), b1 = std::min(r->height, y + xs_.half + 1);
    struct Lines { std::vector<int> v[4]; };
    auto lines = std::make_shared<Lines>();
    std::vector<int> *line = lines->v;
    for (int i = a0; i < a1; i++) { int px = i, py = y; turn_point(r->turns, px, py); line[0].push_back(px); line[1].push_back(py); }
    for (int j = b0; j < b1; j++) { int px = x, py = j; turn_point(r->turns, px, py); line[2].push_back(px); line[3].push_back(py); }
    std::shared_ptr<Stack> stack = img_.stack;
    std::shared_ptr<LayerZarr> zarr = img_.zarr;
    bool zarr_tried = img_.zarr_tried;
    img_.zarr_tried = true;
    Region rr = *r;
    std::string root = root_;
    int m0 = x - a0, m1 = y - b0;
    loader_.post([this, gen, lines, stack, zarr, zarr_tried, root, rr, m0, m1]() mutable {
        std::vector<int> *line = lines->v;
        std::string err;
        if (!zarr && !zarr_tried) {                       /* the chunked layer zarr: a line is a few chunk files */
            zarr = std::make_shared<LayerZarr>();
            std::string ze;
            if (zarr->open(rr.dir, root, rr.depth, ze)) ui_post([this, zarr] { img_.zarr = zarr; });
            else { log_line("cross-sections from stack.npy (" + ze + ")"); zarr.reset(); }
        }
        if (zarr) {
            auto v0 = std::make_shared<std::vector<uint8_t>>((size_t)rr.depth * line[0].size());
            auto v1 = std::make_shared<std::vector<uint8_t>>((size_t)rr.depth * line[2].size());
            bool ok = zarr->read_pixels(line[0].data(), line[1].data(), (int)line[0].size(), v0->data()) &&
                      zarr->read_pixels(line[2].data(), line[3].data(), (int)line[2].size(), v1->data());
            ui_post([this, gen, ok, v0, v1, lines, rr, m0, m1] {
                std::vector<int> *line = lines->v;
                if (gen != xs_.gen) return;
                xs_.busy = false;
                if (!ok) { message("cross-sections: the layer zarr could not be read", true); return; }
                xs_.depth = rr.depth;
                xs_.vals[0] = std::move(*v0);
                xs_.vals[1] = std::move(*v1);
                xs_.cx[0] = line[0]; xs_.cy[0] = line[1];
                xs_.cx[1] = line[2]; xs_.cy[1] = line[3];
                xs_.mark[0] = m0;
                xs_.mark[1] = m1;
            });
            return;
        }
        if (!stack) {
            stack = std::make_shared<Stack>();
            if (!stack->open_pack(rr.dir, root, rr.depth, rr.height, rr.width, err)) {
                ui_post([this, gen, err] { if (gen == xs_.gen) { xs_.busy = false; message("cross-sections: " + err, true); } });
                return;
            }
            ui_post([this, stack] { if (!img_.stack) img_.stack = stack; });
        }
        auto v0 = std::make_shared<std::vector<uint8_t>>((size_t)rr.depth * line[0].size());
        auto v1 = std::make_shared<std::vector<uint8_t>>((size_t)rr.depth * line[2].size());
        bool ok = stack->read_column(line[0].data(), line[1].data(), (int)line[0].size(), v0->data()) &&
                  stack->read_column(line[2].data(), line[3].data(), (int)line[2].size(), v1->data());
        ui_post([this, gen, ok, v0, v1, lines, rr, m0, m1] {
            std::vector<int> *line = lines->v;
            if (gen != xs_.gen) return;
            xs_.busy = false;
            if (!ok) { message("cross-sections: the stack could not be read", true); return; }
            xs_.depth = rr.depth;
            xs_.vals[0] = std::move(*v0);
            xs_.vals[1] = std::move(*v1);
            xs_.cx[0] = line[0]; xs_.cy[0] = line[1];
            xs_.cx[1] = line[2]; xs_.cy[1] = line[3];
            xs_.mark[0] = m0;
            xs_.mark[1] = m1;
            xs_.dirty = true;
        });
    });
}

/* the two sections as RGBA images (the explorer's xsec: 4 px per layer, the surface dashed yellow, the depths on
 * screen dashed cyan, the point red; under them the labels and the map along the line) */
void App::xsec_compose()
{
    const Region *r = region();
    if (!r || xs_.depth <= 0 || xs_.vals[0].empty()) return;     /* recomposed every frame: depth, look and labels show at once */
    const int D = xs_.depth, P = 4, ct = D * P, H = ct + 12;
    int lo = 0, hi = -1;
    const ViewSpec &shown = img_.view_spec;
    if (shown.filter != "sheet") {
        int i = r->centre + shown.k;
        if (shown.mode == "single") lo = hi = i;
        else if (shown.mode == "grad") { lo = i - 1; hi = i + 1; }
        else { lo = i - shown.w; hi = i + shown.w; }
    }
    for (int s = 0; s < 2; s++) {
        int n = (int)xs_.cx[s].size();
        if (n <= 0) continue;
        std::vector<uint8_t> rgba((size_t)n * H * 4, 0);
        auto put = [&](int x, int y, uint8_t R, uint8_t G, uint8_t B) {
            uint8_t *p = &rgba[((size_t)y * n + x) * 4];
            p[0] = R; p[1] = G; p[2] = B; p[3] = 255;
        };
        for (int l = 0; l < D; l++)
            for (int i = 0; i < n; i++) {
                float v = ((float)xs_.vals[s][(size_t)l * n + i] - 128.0f) * st_.gain + 128.0f + st_.offset;
                uint8_t g = (uint8_t)std::min(255.0f, std::max(0.0f, v));
                for (int q = 0; q < P; q++) put(i, l * P + q, g, g, g);
            }
        for (int i = 0; i < n; i += 1) if (i % 6 < 3) put(i, r->centre * P + 1, 255, 200, 0);
        if (hi >= lo)
            for (int l : {lo, hi})
                if (l >= 0 && l < D) for (int i = 0; i < n; i++) if (i % 4 < 2) put(i, l * P + 2, 0, 220, 255);
        int mk = xs_.mark[s];
        if (mk >= 0 && mk < n) for (int y = 0; y < ct; y++) put(mk, y, 255, 60, 60);
        bool lab = labels_->is_open();
        bool ovl = !img_.overlay.px.empty();
        for (int i = 0; i < n; i++) {
            size_t at = (size_t)xs_.cy[s][(size_t)i] * r->width + xs_.cx[s][(size_t)i];
            int c = lab ? labels_->codes()[at] : 0;
            uint8_t R = 30, G = 32, B = 38;
            if (c == LAB_INK) { R = 255; G = 40; B = 60; }
            else if (c == LAB_NOTINK) { R = 40; G = 210; B = 255; }
            else if (c == LAB_UNSURE) { R = 255; G = 220; B = 40; }
            else if (c == LAB_LETTER) { R = 70; G = 235; B = 130; }
            for (int y = ct + 1; y < ct + 6; y++) put(i, y, R, G, B);
            /* the map's row at the map's linear levels, in the canvas's look: the hot colour map (heat) or ink on the page
               (black on white); no map = black */
            float m = ovl ? img_.overlay.px[at] / 255.0f : 0.0f;
            if (ovl && img_.overlay.px[at] && st_.level && img_.level && img_.level->ready()) {
                /* levelled as the canvas shows it (key G): the field lives in the layer's display frame, turned pieces in place */
                int lx = xs_.cx[s][(size_t)i], ly = xs_.cy[s][(size_t)i];
                for (const Turn &t : r->turns)
                    if (lx >= t.x0 && lx < t.x1 && ly >= t.y0 && ly < t.y1) {
                        if (t.t == TURN_FLIP_LR || t.t == TURN_ROT180) lx = t.x0 + t.x1 - 1 - lx;
                        if (t.t == TURN_FLIP_UD || t.t == TURN_ROT180) ly = t.y0 + t.y1 - 1 - ly;
                        break;
                    }
                m = level_apply(m, img_.level->at(lx, ly));
            }
            float d = std::clamp((m - img_.ink_lv[0]) / std::max(img_.ink_lv[1] - img_.ink_lv[0], 1e-6f), 0.0f, 1.0f);
            bool off = !ovl || img_.overlay.px[at] == 0;
            uint8_t mr = 0, mg = 0, mb = 0;
            if (!off && st_.heat) {
                mr = (uint8_t)std::lround(255.0f * std::clamp(3.0f * d, 0.0f, 1.0f));
                mg = (uint8_t)std::lround(255.0f * std::clamp(3.0f * d - 1.0f, 0.0f, 1.0f));
                mb = (uint8_t)std::lround(255.0f * std::clamp(3.0f * d - 2.0f, 0.0f, 1.0f));
            } else if (!off) {
                mr = (uint8_t)std::lround(243.0f - 221.0f * d); mg = (uint8_t)std::lround(236.0f - 216.0f * d);
                mb = (uint8_t)std::lround(222.0f - 204.0f * d);
            }
            for (int y = ct + 7; y < ct + 12; y++) put(i, y, mr, mg, mb);
        }
        if (!xs_.img[s].ready() || xs_.tw[s] != n || xs_.th[s] != H || rgba != xs_.rgba[s]) {
            if (xs_.img[s].set(gpu_, rgba.data(), n, H)) xs_.rgba[s] = std::move(rgba);
        }
        xs_.tw[s] = n;
        xs_.th[s] = H;
    }
}

void App::xsec_panel()
{
    const Region *r = region();
    if (!xs_.pinned || !r) return;
    xsec_compose();
    ImGuiIO &io = ImGui::GetIO();
    float sy = 2.0f * dpi_;                               /* screen px per section px, vertically: 8 per layer */
    float img_h = (float)(xs_.depth * 4 + 12) * sy;
    bool side = cv_.vw > 1300 * dpi_;
    const ImGuiStyle &sty = ImGui::GetStyle();
    float line = ImGui::GetTextLineHeightWithSpacing();
    float h = ImGui::GetFrameHeight() + sty.WindowPadding.y * 2 + line * 2 + sty.ItemSpacing.y * 3 +
              (side ? img_h : 2 * img_h + line + sty.ItemSpacing.y);
    ImGui::SetNextWindowPos(ImVec2(cv_.vx, io.DisplaySize.y - h));
    ImGui::SetNextWindowSize(ImVec2(cv_.vw, h));
    ImGui::SetNextWindowBgAlpha(0.92f);
    ImGui::Begin("Cross-sections", nullptr, ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoCollapse |
                 ImGuiWindowFlags_NoScrollbar);
    ImGui::Text("through x %d, y %d%s   layers top (outward) to bottom (inward); yellow = the surface, cyan = the depths on screen; "
                "click a layer to view it; X to close", xs_.x, xs_.y, xs_.busy ? "  (reading...)" : "");
    float w = side ? (ImGui::GetContentRegionAvail().x - 12 * dpi_) / 2 : ImGui::GetContentRegionAvail().x;
    for (int s = 0; s < 2; s++) {
        if (s && side) ImGui::SameLine();
        ImGui::BeginGroup();
        ImGui::TextDisabled(s == 0 ? "along the row" : "down the column");
        if (xs_.img[s].ready()) {
            ImVec2 p0 = ImGui::GetCursorScreenPos();
            ImGui::Image((ImTextureID)xs_.img[s].imgui_id(), ImVec2(w, img_h));
            if (ImGui::IsItemHovered()) {
                ImVec2 mp = io.MousePos;
                int layer = (int)((mp.y - p0.y) / (4 * sy));
                int i = (int)((mp.x - p0.x) / w * xs_.tw[s]);
                if (layer >= 0 && layer < xs_.depth && i >= 0 && i < xs_.tw[s]) {
                    ImGui::SetTooltip("depth %+d   CT %d", layer - r->centre, xs_.vals[s][(size_t)layer * xs_.tw[s] + i]);
                    if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) set_depth(layer - r->centre);
                }
            }
        }
        ImGui::EndGroup();
    }
    ImGui::End();
}

void App::run_script()
{
    if (!script_.active || now_s() < script_.wait_until) return;
    if (test_click_ || test_drag_ || test_key_frames_) return;
    if (loading_ || view_busy_ || ovl_busy_ || xs_.busy || dist_.busy || !pending_capture_.empty()) return;   /* each command waits for idle */
    if (script_.waiting_writes) {                         /* wait_writes: until the line's writer thread is idle */
        if (labels_->write_backlog() > 0 || bad_->write_backlog() > 0 || cands_pending_ > 0 || !defect_ops_.empty()) return;
        script_.waiting_writes = false;
        log_line("writes done");
    }
    auto trim = [](std::string s) {
        size_t a = s.find_first_not_of(" \t\r\n"), b = s.find_last_not_of(" \t\r\n");
        return a == std::string::npos ? std::string() : s.substr(a, b - a + 1);
    };
    auto check = [&](bool ok, const std::string &what) {
        log_line(std::string(ok ? "PASS " : "FAIL ") + what);
        if (!ok) script_.fails++;
    };
    while (script_.at < script_.lines.size()) {
        std::string line = trim(script_.lines[script_.at++]);
        if (line.empty() || line[0] == '#') continue;
        std::istringstream in(line);
        std::string cmd;
        in >> cmd;
        log_line("script: " + line);
        if (cmd == "wait") { double s = 0; in >> s; script_.wait_until = now_s() + s; return; }
        if (cmd == "wait_file") {
            std::string path;in>>path;
            if (!file_exists(path)) { --script_.at;script_.wait_until=now_s()+.1;return; }
            continue;
        }
        if (cmd == "wait_history") {                    /* allow any in-flight scan, then a fresh scan after publication */
            if (!script_.history_after) script_.history_after=history_scans_+2;
            if (history_scans_<script_.history_after) { --script_.at;script_.wait_until=now_s()+.1;return; }
            script_.history_after=0;continue;
        }
        if (cmd == "handoff_path") { std::string p;std::getline(in>>std::ws,p);std::snprintf(handoff_path_,sizeof(handoff_path_),"%s",trim(p).c_str());continue; }
        if (cmd == "wait_handoff") { if(handoff_busy_){script_.at--;return;}continue; }
        if (cmd == "expect_handoff") { std::string want;in>>want;check(handoff_message_.find(want)!=std::string::npos,"handoff "+handoff_message_);continue; }
        if (cmd == "region") { std::string n; in >> n; open_region(n); return; }
        if (cmd == "region_burst") { std::string n; while (in >> n) open_region(n); return; }
        if (cmd == "view") { in >> cv_.cx >> cv_.cy >> cv_.zoom; continue; }
        if (cmd == "layout") { int on=1;in>>on;st_.aligned_lines=on!=0;update_line_layout();fit();continue; }
        if (cmd == "labels_visible") { int on=1;in>>on>>st_.label_opacity;st_.labels_on=on!=0;continue; }
        if (cmd == "expect_labels_visible") { check(st_.labels_on && st_.label_opacity>0,"paint reveals annotations");continue; }
        if (cmd == "expect_voxel") { double want;in>>want;std::string src;double got=voxel_for(region()->scroll,src);check(std::abs(got-want)<1e-6,"scan scale "+std::to_string(got)+" um: "+src);continue; }
        if (cmd == "expect_layout") { int n;in>>n;check((int)cv_.layout.parts.size()==n,"aligned fragment count "+std::to_string(cv_.layout.parts.size()));continue; }
        if (cmd == "expect_chart_rotation") {
            std::string group;int rot;in>>group>>rot;
            check(chart_rotation(group)==rot,"rotation of "+group+" = "+std::to_string(chart_rotation(group)));continue;
        }
        if (cmd == "layout_probe") {
            std::string path;in>>path;Json data=Json::object(),parts=Json::array();
            for(const auto &part:cv_.layout.parts) {
                Json p=Json::object(),source=Json::array(),screen=Json::array();
                for(int value:{part.source.x0,part.source.y0,part.source.x1,part.source.y1})source.push(Json::number(value));
                float x0,y0,x1,y1;cv_.display_to_screen(part.destination.x0,part.destination.y0,x0,y0);
                cv_.display_to_screen(part.destination.x1,part.destination.y1,x1,y1);
                for(float value:{x0,y0,x1,y1})screen.push(Json::number(value));
                p.set("source",source);p.set("screen",screen);p.set("rotation",Json::number(part.rotation));parts.push(p);
            }
            data.set("parts",parts);data.set("reverse",Json::boolean(cv_.rot180));data.set("zoom",Json::number(cv_.zoom));
            check(write_atomic(path,data.dump(true)),"layout probe saved");continue;
        }
        if (cmd == "center_source") { Box b;in>>b.x0>>b.y0>>b.x1>>b.y1;center_on(b);continue; }
        /* whole_line / whole_piece / workflow_select <mode>: closeup, the one mode left (explore went with the Explore tab) */
        if (cmd == "whole_line") { std::string mode;in>>mode;if(mode!="closeup")check(false,"workflow mode "+mode);workflow_selection(true);return; }
        if (cmd == "whole_piece") { std::string mode;in>>mode>>cu_piece_;if(mode!="closeup")check(false,"workflow mode "+mode);workflow_selection(false);return; }
        if (cmd == "workflow_start") { workflow_start();return; }
        if (cmd == "workflow_select") { std::string mode;Box b;in>>mode>>b.x0>>b.y0>>b.x1>>b.y1;if(mode!="closeup")check(false,"workflow mode "+mode);workflow_select(b);return; }
        if (cmd == "workflow_clear") { workflow_clear();return; }
        if (cmd == "expect_selection") { int selected;in>>selected;check(workflow_selected_==(selected!=0),"workflow selection "+std::to_string(selected));continue; }
        if (cmd == "expect_closeup_count") { int want,n=0;in>>want;for(const auto &c:closeups_)if(closeup_related(c))n++;check(n==want,"related close-up history "+std::to_string(n));continue; }
        if (cmd == "closeup_cancel") { std::string id;in>>id;closeup_cmd({"cancel",id},"stop work and keep results");return; }
        if (cmd == "closeup_history") { int show;in>>show;cu_show_history_=show!=0;return; }
        if (cmd == "closeup_focus") { in>>cu_focus_;return; }
        if (cmd == "workflow_panel") { in>>workflow_panel_target_;return; }
        if (cmd == "ui_click") {
            std::string id; std::getline(in >> std::ws, id);
            auto target=ui_targets_.find(id);
            check(target!=ui_targets_.end(),"visible UI action "+id);
            if (target!=ui_targets_.end()) {
                const auto &b=target->second;test_mouse_=ImVec2((b.x0+b.x1)*.5f,(b.y0+b.y1)*.5f);test_click_=2;
                script_.wait_until=now_s()+.15;
            }
            return;
        }
        if (cmd == "closeup_filter") { in>>cu_filter_;return; }
        if (cmd == "closeup_scope") { int all;in>>all;closeup_scope(all!=0);return; }
        if (cmd == "expect_sidebar") {
            int tab;std::string selected;in>>tab>>selected;
            check(panel_tab_==tab && (selected=="*" || cu_focus_==selected),"sidebar tab / selection "+selected);continue;
        }
        if (cmd == "expect_center") {
            double x,y;in>>x>>y;check(std::abs(cv_.cx-x)<1 && std::abs(cv_.cy-y)<1,"canvas centered within preview");continue;
        }
        if (cmd == "expect_closeup_status") {
            std::string id,want;in>>id;std::getline(in,want);want=trim(want);
            std::string actual;int group;
            for (const auto &c:closeups_) if (c.id==id) actual=closeup_status(c,group);
            check(actual==want,"close-up status "+id+": "+actual);continue;
        }
        if (cmd == "sidebar_snapshot") {
            std::string path;in>>path;Json snapshot=Json::object(),items=Json::array(),targets=Json::object();
            snapshot.set("source",Json::string(source_line()));snapshot.set("selected",Json::string(cu_focus_));
            snapshot.set("history_loaded",Json::boolean(history_loaded_));
            snapshot.set("history_error",Json::string(history_error_));
            snapshot.set("history_scans",Json::number((double)history_scans_));
            snapshot.set("history_line",Json::string(history_line_));
            snapshot.set("history_reads",Json::number((double)history_reads_.load()));
            snapshot.set("all_lines",Json::boolean(cu_all_lines_));
            snapshot.set("result_filter",Json::number(cu_filter_));
            snapshot.set("panel_width",Json::number(panel_w_));
            snapshot.set("region",Json::string(region()?region()->name:""));
            snapshot.set("candidate_scroll",Json::string(cand_scroll_filter_));
            size_t label_counts[LAB_COUNT] = {}; labels_->counts(label_counts);
            Json label_pixels = Json::array();
            for (size_t count : label_counts) label_pixels.push(Json::number((double)count));
            snapshot.set("label_counts", label_pixels);
            for (const auto &c:closeups_) {
                Json item=Json::object(),boxes=Json::array();int group,w,h;
                item.set("id",Json::string(c.id));item.set("title",Json::string(closeup_title(c)));
                item.set("short_id",Json::string(closeup_short_id(c.id)));
                item.set("operation",Json::string(c.operation));
                item.set("operation_label",Json::string(closeup_operation_name(c.operation)));
                item.set("status",Json::string(closeup_status(c,group)));item.set("group",Json::number(group));
                item.set("related",Json::boolean(closeup_related(c)));
                item.set("visible",Json::boolean(closeup_visible(c)));
                item.set("checked",Json::boolean(ws_.find(c.preview)!=nullptr));
                item.set("draft",Json::boolean(ws_.find(c.draft_preview)!=nullptr));
                for (const auto &b:closeup_locations(c,w,h)) {
                    Json box=Json::array();for (int x:{b.x0,b.y0,b.x1,b.y1})box.push(Json::number(x));boxes.push(box);
                }
                item.set("width",Json::number(w));item.set("height",Json::number(h));item.set("boxes",boxes);items.push(item);
            }
            for (const auto &t:ui_targets_) {
                Json box=Json::array();for (int x:{t.second.x0,t.second.y0,t.second.x1,t.second.y1})box.push(Json::number(x));targets.set(t.first,box);
            }
            Json disabled=Json::object();
            for (const auto &t:ui_disabled_) disabled.set(t.first,Json::boolean(t.second));
            snapshot.set("disabled",disabled);
            snapshot.set("items",items);snapshot.set("targets",targets);
            check(write_atomic(path,snapshot.dump(true)),"sidebar snapshot "+path);continue;
        }
        if (cmd == "expect_box") { std::string id;int want;in>>id>>want;bool found=std::find(cu_drawn_.begin(),cu_drawn_.end(),id)!=cu_drawn_.end();check(found==(want!=0),"box "+id+" visible "+std::to_string(found));continue; }
        if (cmd == "expect_box_layout") {
            bool ok=!cu_label_bounds_.empty();
            for(size_t i=0;i<cu_label_bounds_.size();i++) {const auto &a=cu_label_bounds_[i];
                ok=ok && a.x0>=cv_.vx && a.y0>=cv_.vy && a.x1<=cv_.vx+cv_.vw && a.y1<=cv_.vy+cv_.vh;
                for(size_t j=0;j<i;j++){const auto &b=cu_label_bounds_[j];ok=ok && !(a.x0<b.x1 && b.x0<a.x1 && a.y0<b.y1 && b.y0<a.y1);}}
            check(ok,"box labels fit viewport without overlap");continue;
        }
        if (cmd == "expect_explore_canvas") {          /* the line catalogue's exploration states (history_loading_test) */
            std::string sid;int want;in>>sid>>want;bool present=false;
            for (const auto &s:explorations_) if (s.str("id")==sid) present=true;
            check(present==(want!=0),"exploration state loaded "+sid);continue;
        }
        if (cmd == "expect_overlay") {
            std::string want;in>>want;const auto *m=resolve_overlay(img_.maps,st_.overlay,img_.view_spec.filter=="sheet"?0:img_.view_spec.k);
            check(m && m->id==want && !img_.overlay_path.empty(),"ink overlay resolved and loaded "+want);continue;
        }
        if (cmd == "expect_compare_linked") {
            int want;in>>want;check(compare_linked_==(want!=0) && compare_layer_.ready() && compare_positioned_,"before image remains visible, linked "+std::to_string(want));continue;
        }
        if (cmd == "compare") { std::string path;in>>path;compare_start(path);return; }
        /* a close-up | snapped pair (2026-11-05): pair <either id>; expect_twin <id> <twin id|none>;
           expect_pair <left region> <right region> (both inks loaded); pair_apply <id to keep> */
        if (cmd == "pair") {
            std::string id;in>>id;const CloseupInfo *c=closeup_by_id(id);const CloseupInfo *m=c?snap_partner(*c):nullptr;
            check(c && m,"close-up "+id+" has a snapped twin");
            if (c && m) { if (c->operation=="snap") compare_pair_start(*m,*c); else compare_pair_start(*c,*m); }
            script_.wait_until=now_s()+1.0;return;
        }
        if (cmd == "expect_twin") {
            std::string id,want;in>>id>>want;const CloseupInfo *c=closeup_by_id(id);const CloseupInfo *m=c?snap_partner(*c):nullptr;
            check(want=="none"?!m:(m && m->id==want),"twin of "+id+" = "+(m?m->id:std::string("none"))+", want "+want);continue;
        }
        if (cmd == "expect_pair") {
            std::string left,right;in>>left>>right;
            if (compare_busy_ || compare_ovl_busy_ || ovl_busy_) { --script_.at;script_.wait_until=now_s()+.2;return; }
            check(compare_mode_==2 && !pair_snapped_.empty() && compare_region_.name==left && region() && img_.region.name==right &&
                  compare_layer_.ready() && compare_positioned_ && compare_linked_ && !compare_overlay_path_.empty() &&
                  compare_overlay_.ready() && !img_.overlay_path.empty(),
                  "side by side "+compare_region_.name+" | "+img_.region.name+", left ink "+compare_overlay_path_+", right ink "+img_.overlay_path);
            continue;
        }
        if (cmd == "pair_apply") { std::string id;in>>id;pair_decide(id);return; }
        if (cmd == "expect_original_stale") {             /* expect_original_stale <0|1>: the line changed after the comparison */
            int want=0;in>>want;
            if (orig_.loading) { --script_.at;script_.wait_until=now_s()+.2;return; }
            check(orig_.on && orig_.stale==(want!=0),"original stale "+std::to_string(orig_.stale));continue;
        }
        if (cmd == "expect_review") {                     /* expect_review <id|none>: a single close-up reviewed ORIGINAL | CLOSE-UP */
            std::string want;in>>want;
            check(want=="none"?review_cid_.empty():review_cid_==want,"reviewing "+(review_cid_.empty()?std::string("none"):review_cid_));
            continue;
        }
        if (cmd == "expect_original_missing") {           /* expect_original_missing <0|1>: no ORIGINAL, and the view says why */
            int want=0;in>>want;
            if (orig_.loading) { --script_.at;script_.wait_until=now_s()+.2;return; }
            bool missing=!orig_.on && !orig_.missing.empty();
            check(missing==(want!=0),"original missing "+std::to_string(missing)+": "+orig_.missing);continue;
        }
        if (cmd == "expect_original") {                   /* expect_original <line>: the ORIGINAL panel shows its box, inked */
            std::string want;in>>want;
            if ((compare_mode_==2 || !review_cid_.empty()) && (orig_.loading || orig_.busy || orig_.ovl_busy || (orig_.on && !orig_.layer.ready()))) {
                --script_.at;script_.wait_until=now_s()+.2;return;
            }
            check(orig_.on && orig_show_ && orig_.region.name==want && orig_.layer.ready() && orig_.positioned &&
                  !orig_.overlay_path.empty() && orig_.overlay.ready(),
                  "original panel "+orig_.region.name+", following "+std::to_string(orig_.linked)+", ink "+orig_.overlay_path+
                  (orig_.missing.empty()?"":" -- "+orig_.missing));
            continue;
        }
        /* expect_original_frame <x0> <y0> <x1> <y1>: the ORIGINAL is exactly that box of the line -- its layers are the box's
           size and nothing else; the box's screen rect and the panel are logged for the caller's pixel checks (where the box
           lies on screen: expect_original_1to1 / expect_original_whole) */
        if (cmd == "expect_original_frame") {
            int x0=0,y0=0,x1=0,y1=0;in>>x0>>y0>>x1>>y1;
            if (orig_.loading || orig_.busy || orig_.ovl_busy || orig_.link_loading || (orig_.on && (!orig_.layer.ready() || !orig_.positioned))) {
                --script_.at;script_.wait_until=now_s()+.2;return;
            }
            const CanvasView &v=orig_.viewport;
            float ax=0,ay=0,bx=0,by=0;
            v.to_screen(0,0,ax,ay);v.to_screen(x1-x0,y1-y0,bx,by);
            const float sx0=std::min(ax,bx),sy0=std::min(ay,by),sx1=std::max(ax,bx),sy1=std::max(ay,by);
            const bool same=orig_.box.x0==x0 && orig_.box.y0==y0 && orig_.box.x1==x1 && orig_.box.y1==y1 &&
                            orig_.layer.w==x1-x0 && orig_.layer.h==y1-y0 && (!orig_.overlay.ready() || (orig_.overlay.w==x1-x0 && orig_.overlay.h==y1-y0));
            char b[400];
            std::snprintf(b,sizeof b,"original frame [%d, %d, %d, %d] layer %d x %d; box on screen %.1f %.1f %.1f %.1f in panel %.1f %.1f %.1f %.1f",
                          orig_.box.x0,orig_.box.y0,orig_.box.x1,orig_.box.y1,orig_.layer.w,orig_.layer.h,sx0,sy0,sx1,sy1,
                          v.vx,v.vy,v.vx+v.vw,v.vy+v.vh);
            check(orig_.on && orig_show_ && same,b);
            continue;
        }
        /* expect_original_1to1 <0|1>: the ORIGINAL at the close-up's scale and place -- its centre the CLOSE-UP panel's
           centre through the chart's fit onto the line, its zoom the close-up's over the fit's scale; logs the fit and both
           panels' left edges (the caller compares the screenshots' pixels) */
        if (cmd == "expect_original_1to1") {
            int want=0;in>>want;
            if (orig_.loading || orig_.busy || orig_.link_loading || (orig_.on && !orig_.positioned)) { --script_.at;script_.wait_until=now_s()+.2;return; }
            if (!orig_.on) { check(false,"original 1:1: no ORIGINAL panel ("+orig_.missing+")");continue; }
            const bool pair=compare_mode_==2 && !pair_snapped_.empty();
            const CanvasView &v=orig_.viewport;
            double sx=cv_.cx,sy=cv_.cy;
            cv_.layout.to_source(sx,sy,true);
            if (pair) { sx+=compare_data_.dx;sy+=compare_data_.dy; }
            const bool at=std::fabs(v.cx-(orig_.xs*sx+orig_.xtx-orig_.box.x0))<1e-6 && std::fabs(v.cy-(orig_.xs*sy+orig_.xty-orig_.box.y0))<1e-6 &&
                          std::fabs(v.zoom*orig_.xs-cv_.zoom)<=1e-9*cv_.zoom;
            char b[400];
            std::snprintf(b,sizeof b,"original 1:1 %d: scale %.4f offset %.1f %.1f, median residual %.1f px over %d anchors; zoom %.6f (close-up %.6f); "
                          "panels original %.1f close-up %.1f",(int)orig_.linked,orig_.xs,orig_.xtx,orig_.xty,orig_.xres,orig_.xn,v.zoom,cv_.zoom,
                          v.vx,pair?compare_viewport_.vx:cv_.vx);
            check(orig_.linked==(want!=0) && (!orig_.linked || at),std::string(b)+(orig_.note.empty()?"":"; "+orig_.note));
            continue;
        }
        if (cmd == "expect_original_whole") {             /* expect_original_whole <0|1>: the whole box, fitted (vs zoomed in) */
            int want=0;in>>want;
            if (orig_.loading || orig_.busy || orig_.link_loading || (orig_.on && !orig_.positioned)) { --script_.at;script_.wait_until=now_s()+.2;return; }
            const CanvasView &v=orig_.viewport;
            const double bw=orig_.box.x1-orig_.box.x0,bh=orig_.box.y1-orig_.box.y0,fit=.94*std::min(v.vw/bw,v.vh/bh);
            const bool whole=orig_.on && std::fabs(v.zoom-fit)<=1e-6*fit && std::fabs(v.cx-bw*.5)<.01 && std::fabs(v.cy-bh*.5)<.01;
            check(whole==(want!=0),"original whole box "+std::to_string(whole)+" (zoom "+std::to_string(v.zoom)+", fit "+std::to_string(fit)+
                  (orig_.note.empty()?"":"; "+orig_.note)+")");
            continue;
        }
        if (cmd == "expect_controls_in_original") {       /* the review window lies inside the ORIGINAL panel */
            if (orig_.loading || orig_.busy || (orig_.on && (!orig_.positioned || !orig_.layer.ready()))) { --script_.at;script_.wait_until=now_s()+.2;return; }
            if (!orig_.on) { check(false,"review window: no ORIGINAL panel ("+orig_.missing+")");continue; }
            const CanvasView &v=orig_.viewport;
            const bool in_panel=ctl_rect_[0]>=v.vx && ctl_rect_[2]<=v.vx+v.vw && ctl_rect_[1]>=v.vy && ctl_rect_[3]<=v.vy+v.vh;
            char b[240];
            std::snprintf(b,sizeof b,"review window %.0f %.0f %.0f %.0f in the ORIGINAL panel %.0f %.0f %.0f %.0f",ctl_rect_[0],ctl_rect_[1],
                          ctl_rect_[2],ctl_rect_[3],v.vx,v.vy,v.vx+v.vw,v.vy+v.vh);
            check(in_panel && !ctl_moved_,b);
            continue;
        }
        if (cmd == "expect_controls_clear_of_box") {      /* the review window covers none of the ORIGINAL's box on screen */
            if (orig_.loading || orig_.busy || (orig_.on && (!orig_.positioned || !orig_.layer.ready()))) { --script_.at;script_.wait_until=now_s()+.2;return; }
            const CanvasView &v=orig_.viewport;
            float ax=0,ay=0,bx=0,by=0;
            v.to_screen(0,0,ax,ay);v.to_screen(orig_.box.x1-orig_.box.x0,orig_.box.y1-orig_.box.y0,bx,by);
            const float x0=std::max(std::min(ax,bx),v.vx),x1=std::min(std::max(ax,bx),v.vx+v.vw);   /* the box's part in the panel */
            const float y0=std::max(std::min(ay,by),v.vy),y1=std::min(std::max(ay,by),v.vy+v.vh);
            const bool clear=ctl_rect_[2]<=x0 || ctl_rect_[0]>=x1 || ctl_rect_[3]<=y0 || ctl_rect_[1]>=y1;
            char b[260];
            std::snprintf(b,sizeof b,"review window %.0f %.0f %.0f %.0f (%s) clear of the box %.0f %.0f %.0f %.0f",ctl_rect_[0],ctl_rect_[1],
                          ctl_rect_[2],ctl_rect_[3],ctl_top_?"head":"foot",x0,y0,x1,y1);
            check(orig_.on && clear,b);
            continue;
        }
        if (cmd == "controls_drag") {                     /* controls_drag <dx> <dy>: a real drag of the review window's title */
            float dx=0,dy=0;in>>dx>>dy;
            test_drag_a_=ImVec2(ctl_rect_[0]+40*dpi_,ctl_rect_[1]+8*dpi_);
            test_drag_b_=ImVec2(test_drag_a_.x+dx,test_drag_a_.y+dy);
            test_drag_=4;need_frames_=std::max(need_frames_,8);script_.wait_until=now_s()+.3;
            return;
        }
        if (cmd == "expect_controls_moved") {             /* expect_controls_moved <0|1>: the user's position, kept */
            int want=0;in>>want;
            check(ctl_moved_==(want!=0),"review window moved "+std::to_string(ctl_moved_)+" at "+std::to_string((int)ctl_rect_[0])+", "+
                  std::to_string((int)ctl_rect_[1]));
            continue;
        }
        if (cmd == "controls_mark") { ctl_mark_[0]=ctl_rect_[0];ctl_mark_[1]=ctl_rect_[1];continue; }
        if (cmd == "expect_controls_kept") {              /* the review window where it was marked (another review since) */
            check(std::fabs(ctl_rect_[0]-ctl_mark_[0])<=1 && std::fabs(ctl_rect_[1]-ctl_mark_[1])<=1,
                  "review window at "+std::to_string((int)ctl_rect_[0])+", "+std::to_string((int)ctl_rect_[1])+" (marked "+
                  std::to_string((int)ctl_mark_[0])+", "+std::to_string((int)ctl_mark_[1])+")");
            continue;
        }
        if (cmd == "controls_reset") { ctl_moved_=ctl_press_=false;continue; }
        if (cmd == "expect_pair_confirm") {               /* expect_pair_confirm <id|none>: the side by side's Apply asked */
            std::string want;in>>want;
            check(want=="none"?pair_confirm_.empty():pair_confirm_==want,"side by side asks to apply "+(pair_confirm_.empty()?std::string("none"):pair_confirm_));
            continue;
        }
        if (cmd == "save_overlay") {                      /* save_overlay <png>: the shown map as loaded (crop frame) */
            std::string p, err;in>>p;
            if (ovl_busy_) { --script_.at;script_.wait_until=now_s()+.2;return; }
            check(img_.overlay.w>0 && png_write_gray8(p,img_.overlay.px.data(),img_.overlay.w,img_.overlay.h,err),"overlay saved "+p+" "+err);
            continue;
        }
        if (cmd == "expect_ink_at") {                     /* expect_ink_at <x> <y> <lo> <hi>: the shown map's value, crop px */
            int x=0,y=0,lo=0,hi=0;in>>x>>y>>lo>>hi;
            if (ovl_busy_) { --script_.at;script_.wait_until=now_s()+.2;return; }
            int v=x>=0 && y>=0 && x<img_.overlay.w && y<img_.overlay.h?img_.overlay.px[(size_t)y*img_.overlay.w+x]:-1;
            check(v>=lo && v<=hi,"ink at "+std::to_string(x)+","+std::to_string(y)+" = "+std::to_string(v));
            continue;
        }
        if (cmd == "expect_ink_provisional") {            /* expect_ink_provisional <0|1>: the close-up's own ink stands in */
            int want=0;in>>want;
            if (ovl_busy_) { --script_.at;script_.wait_until=now_s()+.2;return; }
            bool prov=img_.overlay_path.compare(0,kProvisionalInk.size(),kProvisionalInk)==0;
            check(prov==(want!=0) && (!prov || overlay_layer_.ready()),"provisional ink "+std::to_string(prov)+" on "+img_.region.name);
            continue;
        }
        if (cmd == "compare_mode") { in>>compare_mode_;continue; }
        if (cmd == "compare_close") { compare_stop();continue; }
        if (cmd == "depth") { in>>st_.view.k;st_.view.filter="raw";st_.view.mode="single";request_view();return; }
        if (cmd == "mode") { std::string mode; in >> mode; set_mode(mode); return; }
        if (cmd == "band") { int w; in >> w; set_band(w); return; }
        if (cmd == "depth_burst") { int k; while (in >> k) set_depth(k); return; }
        if (cmd == "pending_depth") {
            int k; in >> k;
            ViewSpec before = img_.view_spec;
            auto pixels = img_.view;
            Json record = view_record();
            set_depth(k);
            check(view_busy_ && img_.view_spec == before && img_.view == pixels &&
                  view_record().num("k") == record.num("k") && view_status().find("Loading:") != std::string::npos,
                  "pending depth keeps displayed pixels, indicator and stroke depth together");
            return;
        }
        if (cmd == "expect_display") {
            std::string filter, mode; int k, w, clahe;
            in >> filter >> mode >> k >> w >> clahe;
            const ViewSpec &shown = img_.view_spec;
            check(img_.view_ready && shown.filter == filter && shown.mode == mode && shown.k == k &&
                  shown.w == w && shown.clahe == (clahe != 0) && !view_busy_, view_status());
            continue;
        }
        if (cmd == "expect_compare") { int mode,k;in>>mode>>k;check(compare_mode_==mode && compare_layer_.ready() && !compare_busy_ && compare_error_.empty() && compare_k_==k,
            "physical comparison mode "+std::to_string(compare_mode_)+", depth "+std::to_string(compare_k_)+": "+compare_error_);continue; }
        if (cmd == "fit") { fit(); continue; }
        if (cmd == "reload") {                            /* the open line read again ("reload this line") */
            if (region()) open_region_impl(img_.region.name, true);
            continue;
        }
        if (cmd == "stroke") {                            /* stroke <class 1..3, 0 = erase> <radius> x0 y0 x1 y1 ... (screen frame) */
            int cls = 1;
            float rad = 6;
            in >> cls >> rad;
            std::vector<double> p;
            double v;
            while (in >> v) p.push_back(v);
            painting_ = true;
            if (cls >= 0) {                               /* -1: the brush as the keys left it */
                erase_ = cls == 0 || cls == 5;
                layer_ = cls >= 4 ? LAYER_BAD : LAYER_LABELS;      /* 4 bad pixels, 5 erase bad pixels */
                if (cls >= 1 && cls <= 3) st_.cls = cls;  /* legacy script codes 4/5 remain bad/erase-bad; use key 5 + stroke -1 for letter */
            }
            st_.brush = rad;
            for (size_t i = 0; i + 1 < p.size(); i += 2) stroke_point(p[i], p[i + 1], i == 0);
            stroke_end(false);
            painting_ = false;
            continue;
        }
        if (cmd == "replace_workspace") {                 /* the workspace changed by another program (an intake, a retire) */
            std::string src, text;
            in >> src;
            check(read_file(src, text) && write_atomic(join_path(ws_dir_, "workspace.json"), text), "workspace.json replaced by " + src);
            script_.wait_until = now_s() + 2.5;           /* the watcher looks every second */
            return;
        }
        if (cmd == "expect_retired") { int want = 0; in >> want; check(region_retired_ == (want != 0), std::string("retired ") + (region_retired_ ? "yes" : "no")); continue; }
        if (cmd == "expect_regions") { size_t want = 0; in >> want; check(ws_.regions.size() == want, "regions " + std::to_string(ws_.regions.size())); continue; }
        if (cmd == "expect_open") { std::string n; in >> n; check(region() && img_.region.name == n, "open " + img_.region.name); continue; }
        if (cmd == "candidate") {                         /* candidate x0 y0 x1 y1 (display px): as if dragged */
            Box b;
            in >> b.x0 >> b.y0 >> b.x1 >> b.y1;
            std::string msg;
            check(cand_create(b, msg), "candidate: " + msg);
            continue;
        }
        if (cmd == "area_begin") { area_start();return; }
        if (cmd == "area_refine") { if(!cands_.list().empty())area_start(&cands_.list().back());return; }
        if (cmd == "area_vertex" || cmd == "area_letter") {
            AreaPoint p;in>>p.x>>p.y;area_remember();
            (cmd=="area_vertex"?area_draft_.outline:area_draft_.letters).push_back(p);continue;
        }
        if (cmd == "area_closed") {area_remember();area_draft_.closed=true;return;}
        if (cmd == "area_move") {
            size_t i;AreaPoint p;in>>i>>p.x>>p.y;
            check(i<area_draft_.outline.size(),"polygon corner exists");
            if(i<area_draft_.outline.size()){area_remember();area_draft_.outline[i]=p;}return;
        }
        if (cmd == "area_undo") {area_undo();return;}
        if (cmd == "area_save" || cmd == "area_save_refused") {
            std::string kind,msg;in>>kind;bool ok=area_save(kind=="ready",msg);
            check(cmd=="area_save"?ok:!ok,cmd+": "+msg);return;
        }
        if (cmd == "expect_area_letters") {int n;in>>n;check(area_letter_count()==n,"polygon valid letter markers "+std::to_string(area_letter_count()));continue;}
        if (cmd == "canvas_click") {
            double x,y;in>>x>>y;cv_.to_screen(x,y,test_mouse_.x,test_mouse_.y);test_click_=2;script_.wait_until=now_s()+.15;return;
        }
        if (cmd == "canvas_hover") {                      /* canvas_hover x y (display px): the mouse there, no click */
            double x,y;in>>x>>y;cv_.to_screen(x,y,test_mouse_.x,test_mouse_.y);test_hover_=true;script_.wait_until=now_s()+.15;return;
        }
        if (cmd == "expect_ink_choice") {                 /* expect_ink_choice <@base|@ft|map id>: the ink map chosen, shown */
            std::string want;in>>want;
            check(st_.overlay==want && st_.overlay_on,"ink choice "+st_.overlay+(st_.overlay_on?"":" (hidden)"));continue;
        }
        if (cmd == "expect_labels_on") {                  /* expect_labels_on <0|1>: the annotations shown */
            int want=0;in>>want;check(st_.labels_on==(want!=0),"annotations shown "+std::to_string(st_.labels_on));continue;
        }
        if (cmd == "closeup" || cmd == "closeup_refused") {   /* closeup x0 y0 x1 y1 (display px): as if the C box were dragged */
            Box b;
            in >> b.x0 >> b.y0 >> b.x1 >> b.y1;
            std::string msg;
            bool ok = closeup_request(b, msg);
            check(cmd == "closeup" ? ok : !ok, cmd + ": " + msg);
            continue;
        }
        if (cmd == "closeup_rotate") {                   /* same route as the reading-orientation buttons */
            std::string id;int degrees=0;in>>id>>degrees;
            auto it=std::find_if(closeups_.begin(),closeups_.end(),[&](const CloseupInfo &c){return c.id==id;});
            check(it!=closeups_.end(),"rotate close-up exists");
            if(it!=closeups_.end()) { CloseupInfo c=*it;closeup_rotate(c,degrees); }
            continue;
        }
        if (cmd == "closeup_decide") {                    /* closeup_decide <accept|discard> <id>: as its button does */
            std::string step, id;
            in >> step >> id;
            auto it = std::find_if(closeups_.begin(), closeups_.end(), [&](const CloseupInfo &c) { return c.id == id; });
            check(it != closeups_.end(), "close-up " + id + " listed");
            if (it != closeups_.end()) { CloseupInfo c = *it; closeup_step(step, c); }
            return;                                       /* the line may change: frames run first */
        }
        if (cmd == "expect_closeup_decided") {            /* expect_closeup_decided <id> <accept|discard> */
            std::string id, step;
            in >> id >> step;
            std::string got = cu_decided_.count(id) ? cu_decided_.at(id) : "-";
            check(got == step, "close-up " + id + " decided " + got + " (want " + step + ")");
            continue;
        }
        if (cmd == "purge_inject") {                      /* purge_inject <plan.json>: as if the plan job had written it */
            std::string p; in >> p;
            purge_=PurgeRun();purge_.phase="planning";purge_.plan=p;purge_.plan_job=kTestJob;
            return;
        }
        if (cmd == "purge_done") { if (purge_.phase=="deleting") purge_.apply_job=kTestJob; return; }   /* its delete job ended */
        if (cmd == "expect_purge") {                      /* expect_purge <phase> [close-ups planned, or deleted when done] */
            std::string ph, ns; in >> ph >> ns;
            long long n = ns.empty() ? -1 : std::stoll(ns), have = purge_.phase=="done"?purge_.deleted:purge_.closeups;
            check(purge_.phase==ph && (n<0 || have==n), "purge " + purge_.phase + " " + std::to_string(have));
            continue;
        }
        if (cmd == "expect_closeup_argv") {               /* a token of the newest close-up request's arguments */
            std::string tok;
            in >> tok;
            check(last_closeup_argv_.find(tok) != std::string::npos, "close-up request '" + last_closeup_argv_ + "' lacks " + tok);
            continue;
        }
        if (cmd == "expect_candidates") { size_t want = 0; in >> want; check(cands_.list().size() == want, "candidates " + std::to_string(cands_.list().size())); continue; }
        if (cmd == "expect_candidate_cm2") {              /* the newest candidate's area in [lo, hi] */
            double lo = 0, hi = 0;
            in >> lo >> hi;
            double a = cands_.list().empty() ? -1 : cands_.list().back().area_cm2;
            check(a >= lo && a <= hi, "newest candidate " + std::to_string(a) + " cm2");
            continue;
        }
        if (cmd == "remove_candidate") {                  /* the newest */
            std::string err;
            const bool ok = !cands_.list().empty() && cands_.remove(cands_.list().back().id, err);
            if (ok) cands_save();
            check(ok, "candidate removed " + err);
            continue;
        }
        if (cmd == "expect_candidates_on_disk") {         /* the candidates the file holds now (a test read) */
            size_t want = 0;
            in >> want;
            std::string text;
            Json j;
            const bool ok = read_file(cands_.path(), text) && !orch::json_parse(text, j);
            const Json *c = ok ? j.get("candidates") : nullptr;
            const size_t n = c && c->type == Json::Array ? c->a.size() : 0;
            check(ok && n == want, "candidates on disk " + std::to_string(n) + " (want " + std::to_string(want) + ")");
            continue;
        }
        if (cmd == "defect" || cmd == "defect_refused") { /* defect x0 y0 x1 y1 (display px): as if dragged with D */
            Box b;
            in >> b.x0 >> b.y0 >> b.x1 >> b.y1;
            std::string msg;
            const bool ok = defect_begin(b, msg);
            check(cmd == "defect" ? ok : !ok, cmd + ": " + msg);
            continue;
        }
        if (cmd == "defect_kind") {                       /* defect_kind <holes|worms|distortion|other>: the form's choice */
            std::string k;
            in >> k;
            defect_form_.kind = defect_kind(k);
            defect_form_.refused.clear();
            check(defect_form_.open && defect_form_.kind >= 0, "defect form kind " + k);
            continue;
        }
        if (cmd == "defect_comment" || cmd == "ui_text") {
            /* defect_comment <text>: the form's comment set (the text box let go first: an active box writes its own text
               back); ui_text <text>: typed, as characters through ImGui, into the active box. \n = a new line */
            std::string t;
            std::getline(in >> std::ws, t);
            for (size_t at = t.find("\\n"); at != std::string::npos; at = t.find("\\n", at + 1)) t.replace(at, 2, "\n");
            if (cmd == "ui_text") {
                ImGui::GetIO().AddInputCharactersUTF8(t.c_str());
                need_frames_ = std::max(need_frames_, 3);
                script_.wait_until = now_s() + .15;
                return;
            }
            ImGui::ClearActiveID();
            std::snprintf(defect_form_.comment, sizeof defect_form_.comment, "%s", t.c_str());
            continue;
        }
        if (cmd == "defect_save" || cmd == "defect_save_refused") {
            std::string why;
            const bool ok = defect_save(why);
            check(cmd == "defect_save" ? ok : !ok, cmd + ": " + why);
            continue;
        }
        if (cmd == "defect_cancel") { defect_cancel(""); continue; }
        if (cmd == "defect_edit") {                       /* the newest */
            if (!defects_.empty()) defect_edit(defects_.back());
            check(defect_form_.open && !defect_form_.edit_id.empty(), "defect edit form open");
            continue;
        }
        if (cmd == "defect_remove") {                     /* the newest */
            std::string why;
            const bool ok = !defects_.empty() && defect_remove(defects_.back().id, why);
            check(ok, "defect removed: " + why);
            continue;
        }
        if (cmd == "expect_defect_form") { int want = 0; in >> want; check(defect_form_.open == (want != 0), std::string("defect form ") + (defect_form_.open ? "open" : "closed")); continue; }
        if (cmd == "expect_defect_mode") { int want = 0; in >> want; check(defect_mode_ == (want != 0), std::string("defect tool ") + (defect_mode_ ? "on" : "off")); continue; }
        if (cmd == "expect_band") { int want = 0; in >> want; check(st_.view.w == want, "band +-" + std::to_string(st_.view.w)); continue; }
        if (cmd == "expect_defects") {                    /* expect_defects <on this line> [<in the workspace>] */
            size_t want = 0, all = (size_t)-1, here = 0;
            in >> want;
            if (!(in >> all)) all = (size_t)-1;
            for (const Defect &d : defects_) here += region() && d.region == region()->name ? 1 : 0;
            check(here == want && (all == (size_t)-1 || defects_.size() == all),
                  "defects " + std::to_string(here) + " on this line, " + std::to_string(defects_.size()) + " in all");
            continue;
        }
        if (cmd == "expect_defect") {                     /* expect_defect <category> [<comment>]: the newest */
            std::string kind, comment;
            in >> kind;
            std::getline(in >> std::ws, comment);
            for (size_t at = comment.find("\\n"); at != std::string::npos; at = comment.find("\\n", at + 1)) comment.replace(at, 2, "\n");
            const Defect *d = defects_.empty() ? nullptr : &defects_.back();
            check(d && d->category == kind && (comment.empty() || d->comment == comment),
                  "newest defect " + (d ? d->category + " '" + d->comment + "'" : std::string("(none)")));
            continue;
        }
        if (cmd == "expect_defects_on_disk") {            /* expect_defects_on_disk <defects> [<removed>] (a test read) */
            size_t want = 0, want_removed = (size_t)-1;
            in >> want;
            if (!(in >> want_removed)) want_removed = (size_t)-1;
            std::string text;
            Json j;
            const bool ok = read_file(defects_path(ws_dir_), text) && !orch::json_parse(text, j);
            const Json *a = ok ? j.get("defects") : nullptr, *rm = ok ? j.get("removed") : nullptr;
            const size_t n = a && a->type == Json::Array ? a->a.size() : 0, nr = rm && rm->type == Json::Array ? rm->a.size() : 0;
            check(ok && n == want && (want_removed == (size_t)-1 || nr == want_removed),
                  "defects on disk " + std::to_string(n) + ", removed " + std::to_string(nr));
            continue;
        }
        if (cmd == "ui_key") {                            /* ui_key <1-4|enter|escape|letter>: a real key press through ImGui */
            std::string k;
            in >> k;
            test_key_char_ = 0;
            test_key_ctrl_ = false;
            if (k.size() == 1 && k[0] >= '1' && k[0] <= '5') { test_key_ = (ImGuiKey)(ImGuiKey_1 + (k[0] - '1')); test_key_char_ = (unsigned)k[0]; }
            else if (k.size() == 1 && std::isalpha((unsigned char)k[0])) {
                test_key_ = (ImGuiKey)(ImGuiKey_A + (std::tolower((unsigned char)k[0]) - 'a'));
                test_key_char_ = (unsigned)std::tolower((unsigned char)k[0]);
            } else {
                /* ctrl+pageup / ctrl+pagedown: the line steps; pageup / pagedown alone: the depth */
                test_key_ctrl_ = k.compare(0, 5, "ctrl+") == 0;
                const std::string key = test_key_ctrl_ ? k.substr(5) : k;
                test_key_ = key == "enter" ? ImGuiKey_Enter : key == "escape" ? ImGuiKey_Escape : key == "pageup" ? ImGuiKey_PageUp :
                            key == "pagedown" ? ImGuiKey_PageDown : ImGuiKey_None;
            }
            check(test_key_ != ImGuiKey_None, "ui_key " + k);
            if (test_key_ != ImGuiKey_None) { test_key_frames_ = 2; need_frames_ = std::max(need_frames_, 4); }
            script_.wait_until = now_s() + .15;
            return;
        }
        if (cmd == "panel_scroll") {                      /* panel_scroll <px>: the open tab's content scrolled (clamped) */
            in >> test_panel_scroll_;
            need_frames_ = std::max(need_frames_, 4);
            script_.wait_until = now_s() + .3;
            return;
        }
        if (cmd == "expect_class") {                      /* expect_class <1-3> <0 labels | 1 bad>: the brush, unchanged by a form */
            int cls = 0, layer = 0;
            in >> cls >> layer;
            check(st_.cls == cls && layer_ == layer && !erase_, "brush class " + std::to_string(st_.cls) + " layer " + std::to_string(layer_));
            continue;
        }
        if (cmd == "defects_file") {                      /* defects_file <src>: defects.json rewritten by another program */
            std::string src, text;
            in >> src;
            check(read_file(src, text) && write_atomic(defects_path(ws_dir_), text), "defects.json replaced by " + src);
            script_.wait_until = now_s() + 2.5;           /* the watcher looks every second */
            return;
        }
        if (cmd == "canvas_drag") {                       /* canvas_drag x0 y0 x1 y1 (display px): a real left drag */
            double ax = 0, ay = 0, bx = 0, by = 0;
            in >> ax >> ay >> bx >> by;
            cv_.to_screen(ax, ay, test_drag_a_.x, test_drag_a_.y);
            cv_.to_screen(bx, by, test_drag_b_.x, test_drag_b_.y);
            test_drag_ = 4;
            need_frames_ = std::max(need_frames_, 8);
            script_.wait_until = now_s() + .15;
            return;
        }
        if (cmd == "pin") { double x = 0, y = 0; in >> x >> y; xsec_pin(x, y); return; }
        if (cmd == "unpin") { xs_.pinned = false; continue; }
        if (cmd == "undo") { do_undo(false); continue; }
        if (cmd == "redo") { do_undo(true); continue; }
        if (cmd == "key") {                               /* key <letter> | key shift+e */
            std::string k;
            in >> k;
            key_action(k == "shift+e" ? 'e' : k == "shift+d" ? 'd' : k == "shift+a" ? 'a' : k == "pageup" ? VK_PRIOR :
                       k == "pagedown" ? VK_NEXT : k == "escape" ? VK_ESCAPE : k.empty() ? 0 : std::toupper((unsigned char)k[0]));
            return;
        }
        if (cmd == "expect_brush") { float n = 0; in >> n; check(st_.brush == n, "brush " + std::to_string(st_.brush)); continue; }
        if (cmd == "overlay") { std::string id; in >> id; st_.overlay = id == "none" ? "" : id; request_overlay(); return; }
        if (cmd == "ink_display") {                       /* ink_display <0 over the faint CT | 1 ink only> <opacity>: black on white */
            int k = 0; float op = 1.0f; in >> k >> op;
            st_.heat = false;
            st_.cmap = std::clamp(k, 0, 1); st_.opacity = std::clamp(op, 0.0f, 1.0f);
            continue;
        }
        if (cmd == "ink_heat") {                          /* ink_heat <opacity>: the heat look */
            float op = 0.55f; in >> op;
            st_.heat = true; st_.heat_opacity = std::clamp(op, 0.0f, 1.0f);
            continue;
        }
        if (cmd == "ink_level") { int on = 0; in >> on; st_.level = on != 0; continue; }   /* ink_level <0 | 1>: the map levelled */
        if (cmd == "expect_ink_level") {                  /* expect_ink_level <0 | 1> [least largest excess in log-odds] */
            int want = 0; double least = -1.0; in >> want >> least;
            if (ovl_busy_) { --script_.at; script_.wait_until = now_s() + .2; return; }
            const bool field = img_.level && img_.level->ready() && overlay_level_.ready();
            check(st_.level == (want != 0), std::string("ink level ") + (st_.level ? "on" : "off"));
            if (least >= 0) check(field && (double)img_.level->max_excess >= least,
                                  "levelling field " + std::string(field ? "max " + std::to_string(img_.level->max_excess) : "absent"));
            continue;
        }
        if (cmd == "expect_ink_look") {                   /* expect_ink_look <heat | black_on_white> */
            std::string want; in >> want;
            check(want == (st_.heat ? "heat" : "black_on_white"), std::string("ink look ") + (st_.heat ? "heat" : "black_on_white"));
            continue;
        }
        if (cmd == "capture") { std::string p; in >> p; pending_capture_ = p; need_frames_ = std::max(need_frames_, 2); return; }
        if (cmd == "expect_labels") {
            size_t a = 0, b = 0, c = 0, n[LAB_COUNT] = {};
            in >> a >> b >> c;
            labels_->counts(n);
            check(n[1] == a && n[2] == b && n[3] == c, "labels " + std::to_string(n[1]) + " " + std::to_string(n[2]) + " " + std::to_string(n[3]) +
                  " (want " + std::to_string(a) + " " + std::to_string(b) + " " + std::to_string(c) + ")");
            continue;
        }
        if (cmd == "expect_bad") {                         /* expect_bad <strokes in the bad layer's log> [pixels] */
            size_t want = 0, px = (size_t)-1, n[LAB_COUNT] = {};
            in >> want;
            if (!(in >> px)) px = (size_t)-1;
            bad_->counts(n);
            check(bad_->undo_steps() == want && (px == (size_t)-1 || n[1] == px),
                  "bad px " + std::to_string(n[1]) + " strokes " + std::to_string(bad_->undo_steps()) + " (want " + std::to_string(want) + ")");
            continue;
        }
        if (cmd == "distort_suggest") {                    /* distort_suggest [sensitivity] */
            float s = 0;
            if (in >> s) dist_.sens = s;
            distort_run();
            return;
        }
        if (cmd == "expect_suggested") {                   /* expect_suggested <min px> [max px] */
            size_t lo = 0, hi = (size_t)-1;
            in >> lo;
            if (!(in >> hi)) hi = (size_t)-1;
            check(dist_.sug_px >= lo && dist_.sug_px <= hi, "suggested " + std::to_string(dist_.sug_px) + " px: " + dist_.status);
            continue;
        }
        if (cmd == "expect_distort_status") {              /* expect_distort_status <text in the status line> */
            std::string want;
            std::getline(in, want);
            want = trim(want);
            check(dist_.status.find(want) != std::string::npos, "distortion status: " + dist_.status);
            continue;
        }
        if (cmd == "distort_accept") { std::string how; in >> how; distort_accept(how == "view"); continue; }
        if (cmd == "distort_drop") { distort_drop(); continue; }
        if (cmd == "cu_improve") {                        /* cu_improve <0|1> [hours]: the panel's "improve it" */
            int on = 0;
            float h = cu_improve_h_;
            in >> on;
            if (in >> h) cu_improve_h_ = h;
            cu_improve_ = on != 0;
            continue;
        }
        if (cmd == "expect_closeup_now") {                /* expect_closeup_now <id> <words>: what its box says */
            std::string id, want;
            in >> id;
            std::getline(in, want);
            want.erase(0, want.find_first_not_of(' '));
            auto it = std::find_if(closeups_.begin(), closeups_.end(), [&](const CloseupInfo &c) { return c.id == id; });
            std::string got = it != closeups_.end() ? closeup_now(*it) : std::string("(not listed)");
            check(got.find(want) != std::string::npos, "close-up " + id + " says '" + got + "' ('" + want + "')");
            continue;
        }
        if (cmd == "expect_banner") {                     /* expect_banner <words>: the canvas banner says them now */
            std::string want;
            std::getline(in, want);
            want.erase(0, want.find_first_not_of(' '));
            bool on = !banner_.empty() && now_s() < banner_until_;
            check(on && banner_.find(want) != std::string::npos, "banner '" + (on ? banner_ : std::string("(none)")) + "' says '" + want + "'");
            continue;
        }
        if (cmd == "expect_pending") {                    /* expect_pending <boxes asked for> <of them refused> */
            size_t want = 0, want_failed = 0, failed = 0;
            in >> want >> want_failed;
            for (const PendingCloseup &p : cu_pending_) failed += p.failed ? 1 : 0;
            check(cu_pending_.size() == want && failed == want_failed, "pending close-up boxes " + std::to_string(cu_pending_.size()) +
                  " (" + std::to_string(failed) + " refused; want " + std::to_string(want) + ", " + std::to_string(want_failed) + ")");
            continue;
        }
        if (cmd == "expect_strokes") {
            size_t want = 0;
            in >> want;
            check(labels_->undo_steps() == want, "strokes " + std::to_string(labels_->undo_steps()) + " (want " + std::to_string(want) + ")");
            continue;
        }
        if (cmd == "capture_window") {                    /* what Windows composed for the window (the cross-card present) */
            std::string p, err;
            in >> p;
            check(gpu_.save_window_png(hwnd_, p, err), "window captured " + p + " " + err);
            continue;
        }
        if (cmd == "tiffview") { st_.view.filter = "sheet"; request_view(); return; }
        if (cmd == "clahe") { int on = 1; in >> on; st_.view.clahe = on != 0; request_view(); return; }
        if (cmd == "capture_view") {
            std::string p, err; in >> p;
            const Gray8 &image = img_.view ? *img_.view : img_.sheet;
            check(png_write_gray8(p, image.px.data(), image.w, image.h, err), "display pixels captured " + p + " " + err);
            continue;
        }
        if (cmd == "rawview") { st_.view = ViewSpec(); st_.view.filter = "raw"; st_.view.mode = "single"; request_view(); return; }
        if (cmd == "expect_view_value") {
            int value = 0; in >> value;
            check(img_.view && !img_.view->px.empty() && img_.view->px[(size_t)img_.view->w * (img_.view->h / 2) + img_.view->w / 2] == value,
                  "view belongs to the current region (" + std::to_string(value) + ")");
            continue;
        }
        if (cmd == "wait_writes") { script_.waiting_writes = true; return; }
        if (cmd == "frames_reset") { frame_max_ms_ = 0; continue; }
        if (cmd == "render_stats") {
            std::string path; in >> path;
            Json stats = Json::object();
            stats.set("ui_frames", Json::number((double)ui_frames_));
            stats.set("rendered_frames", Json::number((double)rendered_frames_));
            stats.set("texture_version", Json::number((double)gpu_content_version()));
            stats.set("history_reads", Json::number((double)history_reads_.load()));
            check(write_atomic(path, stats.dump(true)), "render statistics saved");
            continue;
        }
        if (cmd == "refresh_window") { force_redraw_ = true; return; }
        if (cmd == "expect_max_frame_ms") {               /* no frame since frames_reset took longer (the post-stroke freezes) */
            double want = 0;
            in >> want;
            check(frame_max_ms_ <= want, "slowest frame " + std::to_string((int)frame_max_ms_) + " ms (limit " + std::to_string((int)want) + ")");
            continue;
        }
        if (cmd == "expect_log_lines") {                  /* lines in the open line's stroke log on disk */
            size_t want = 0;
            in >> want;
            std::string text;
            size_t n = 0;
            if (region() && read_file(join_path(label_dir_, img_.region.name + "_edits.jsonl"), text))
                for (size_t a = 0; a < text.size();) {
                    size_t nl = text.find('\n', a);
                    if (nl == std::string::npos) nl = text.size();
                    if (text.find_first_not_of(" \r", a) < nl) n++;
                    a = nl + 1;
                }
            check(n == want, "stroke log lines " + std::to_string(n) + " (want " + std::to_string(want) + ")");
            continue;
        }
        if (cmd == "expect_view") {                       /* the base layer shows a depth view (1) or the TIFF page (0) */
            int want = 0;
            in >> want;
            check(img_.view_ready && (img_.view_spec.filter != "sheet") == (want != 0), view_status());
            continue;
        }
        if (cmd == "quit") {
            log_line("script done: " + std::to_string(script_.fails) + " failure(s)");
            script_.active = false;
#ifdef _WIN32
            PostMessageW(hwnd_, WM_CLOSE, 0, 0);
#else
            glfw_request_close(hwnd_);
#endif
            return;
        }
        check(false, "unknown script command " + cmd);
    }
}

void App::canvas_input()
{
    ImGuiIO &io = ImGui::GetIO();
    ImVec2 mp = io.MousePos;
    bool over = mp.x >= cv_.vx && mp.x < cv_.vx + cv_.vw && mp.y >= cv_.vy && mp.y < cv_.vy + cv_.vh && !io.WantCaptureMouse;
    if(rotation_pick_ && (panel_tab_!=3 || painting_ || area_active_ || cand_mode_ || cu_mode_ || defect_mode_))rotation_pick_=false;
    if (over && io.MouseWheel != 0 && !live_.active) {
        double bx, by, ax, ay;
        cv_.screen_to_display(mp.x, mp.y, bx, by);
        cv_.zoom = std::min(64.0, std::max(1e-4, cv_.zoom * std::pow(1.2, io.MouseWheel)));
        cv_.screen_to_display(mp.x, mp.y, ax, ay);
        cv_.cx += bx - ax;
        cv_.cy += by - ay;
    }
    if(area_active_ && (painting_||cand_mode_||cu_mode_||defect_mode_))area_active_=false;
    if(rotation_pick_ && over && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
        std::string selected=rotation_at(mp.x,mp.y);
        if(!selected.empty()) {rotation_group_=selected;rotation_pick_=false;}
        return;
    }
    if(area_active_)area_input(over);
    if (cand_mode_ || cu_mode_ || defect_mode_) {   /* region selection: left drag */
        double x, y;
        cv_.to_image(mp.x, mp.y, x, y);
        if (defect_mode_ && defect_form_.open && over && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
            banner("Save or cancel the open defect first (Enter / Esc)", true, 4.0);   /* one form at a time */
            return;
        }
        if (over && x>=0 && y>=0 && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) { cand_drag_ = true; cand_ax_ = cand_bx_ = x; cand_ay_ = cand_by_ = y; }
        else if (cand_drag_ && ImGui::IsMouseDown(ImGuiMouseButton_Left) && x>=0 && y>=0 && cv_.layout.same_group(cand_ax_,cand_ay_,x,y)) { cand_bx_ = x; cand_by_ = y; }
        if (cand_drag_ && ImGui::IsMouseReleased(ImGuiMouseButton_Left)) {
            cand_drag_ = false;
            if(!cv_.layout.same_group(cand_ax_,cand_ay_,x,y)) {
                banner("Select within one chart, or turn off Align charts in one row to select across charts.",false);return;
            }
            std::string msg;
            if (defect_mode_) {
                if (!defect_begin(cand_rect(false), msg)) banner(msg, true, 5.0);
                else message(msg);
            } else if (cu_mode_) {
                workflow_select(cand_rect(false));
            } else {
                bool ok = cand_create(cand_rect(cand_square_ || io.KeyShift), msg);
                message(msg, !ok);
                if (ok) cand_mode_ = false;
            }
        }
    }
    bool left_pans = !painting_ && !cand_mode_ && !cu_mode_ && !area_active_ && !defect_mode_;
    bool pan_button = ImGui::IsMouseDown(ImGuiMouseButton_Middle) || ImGui::IsMouseDown(ImGuiMouseButton_Right) ||
                      (left_pans && ImGui::IsMouseDown(ImGuiMouseButton_Left));
    if (over && (ImGui::IsMouseClicked(ImGuiMouseButton_Middle) || ImGui::IsMouseClicked(ImGuiMouseButton_Right) ||
                 (left_pans && ImGui::IsMouseClicked(ImGuiMouseButton_Left))))
        panning_ = true;
    if (over && left_pans && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) { press_x_ = mp.x; press_y_ = mp.y; }
    if (left_pans && panning_ && ImGui::IsMouseReleased(ImGuiMouseButton_Left) && std::hypot(mp.x - press_x_, mp.y - press_y_) < 4) {
        if (chart_pick()) {                               /* + New: a click (not a drag) on a chart queues it */
            const int piece = chart_at(mp.x, mp.y);
            if (test_offscreen_) {
                double ix = 0, iy = 0;
                cv_.to_image(mp.x, mp.y, ix, iy);
                log_line("chart click at screen " + std::to_string((int)mp.x) + ", " + std::to_string((int)mp.y) + " = line px " +
                         std::to_string((int)ix) + ", " + std::to_string((int)iy) + ": chart " + std::to_string(piece));
            }
            if (piece >= 0) closeup_queue_chart(piece);
            else banner("Click on a chart of this line to queue it.", false);
        } else {
            double x, y;                                  /* a click, not a drag: pin the cross-sections there */
            cv_.to_image(mp.x, mp.y, x, y);
            xsec_pin(x, y);
        }
    }
    if (!pan_button) panning_ = false;
    if (panning_ && (io.MouseDelta.x != 0 || io.MouseDelta.y != 0)) {
        double s = cv_.rot180 ? -1 : 1;
        cv_.cx -= s * io.MouseDelta.x / cv_.zoom;
        cv_.cy -= s * io.MouseDelta.y / cv_.zoom;
    }
    if (painting_) {
        double x, y;
        cv_.to_image(mp.x, mp.y, x, y);
        if (over && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) stroke_point(x, y, true);
        else if (over && ImGui::IsMouseDown(ImGuiMouseButton_Left) && (io.MouseDelta.x != 0 || io.MouseDelta.y != 0)) stroke_point(x, y, !live_.active);
        if (live_.active && ImGui::IsMouseReleased(ImGuiMouseButton_Left)) stroke_end(false);
    }
}

static ImU32 class_color(int cls, bool erase, int alpha)
{
    if (erase) return IM_COL32(255, 255, 255, alpha);
    if (cls == LAB_INK) return IM_COL32(255, 40, 60, alpha);
    if (cls == LAB_NOTINK) return IM_COL32(40, 210, 255, alpha);
    if (cls == LAB_LETTER) return IM_COL32(70, 235, 130, alpha);
    return IM_COL32(255, 220, 40, alpha);
}

void App::canvas_overlays()
{
    const Region *r = region();
    cu_label_bounds_.clear();cu_drawn_.clear();
    ImDrawList *dl = ImGui::GetBackgroundDrawList();
    dl->PushClipRect(ImVec2(cv_.vx, cv_.vy), ImVec2(cv_.vx + cv_.vw, cv_.vy + cv_.vh));
    auto rect = [&](double x0, double y0, double x1, double y1, ImU32 col, float th, float dash) {
      for(const Box &part:cv_.layout.display_boxes({(int)std::floor(x0),(int)std::floor(y0),(int)std::ceil(x1),(int)std::ceil(y1)})) {
        float ax, ay, bx, by;
        cv_.display_to_screen(part.x0, part.y0, ax, ay);
        cv_.display_to_screen(part.x1, part.y1, bx, by);
        ImVec2 a(std::min(ax, bx), std::min(ay, by)), b(std::max(ax, bx), std::max(ay, by));
        if (dash <= 0) { dl->AddRect(a, b, col, 0, 0, th); continue; }
        ImVec2 p[5] = {a, ImVec2(b.x, a.y), b, ImVec2(a.x, b.y), a};
        for (int s = 0; s < 4; s++) {
            float len = std::hypot(p[s + 1].x - p[s].x, p[s + 1].y - p[s].y);
            for (float t = 0; t < len; t += 2 * dash) {
                float t1 = std::min(len, t + dash);
                ImVec2 u(p[s].x + (p[s + 1].x - p[s].x) * t / len, p[s].y + (p[s + 1].y - p[s].y) * t / len);
                ImVec2 v(p[s].x + (p[s + 1].x - p[s].x) * t1 / len, p[s].y + (p[s + 1].y - p[s].y) * t1 / len);
                dl->AddLine(u, v, col, th);
            }
        }
      }
    };
    if (r) {
        if(panel_tab_==3 && can_rotate_chart()) {
            std::string selected=rotation_pick_?rotation_at(ImGui::GetIO().MousePos.x,ImGui::GetIO().MousePos.y):rotation_group_;
            for(size_t i=0;i<frags_.size();i++)if(layout_group(frags_[i],i)==selected) {
                const auto &b=frags_[i].crop;
                rect(b.x0,b.y0,b.x1,b.y1,IM_COL32(255,205,60,255),3,0);
            }
        }
        float ax, ay, bx, by;                             /* the region's edge */
        cv_.display_to_screen(0, 0, ax, ay);
        cv_.display_to_screen(cv_.layout.empty()?r->width:cv_.layout.width, cv_.layout.empty()?r->height:cv_.layout.height, bx, by);
        dl->AddRect(ImVec2(std::min(ax, bx), std::min(ay, by)), ImVec2(std::max(ax, bx), std::max(ay, by)), IM_COL32(90, 96, 110, 255));
        for (const Box &b : r->verify) rect(b.x0, b.y0, b.x1, b.y1, IM_COL32(255, 230, 0, 230), 1.5f, 0);
        for (const Box &b : r->no_train) rect(b.x0, b.y0, b.x1, b.y1, IM_COL32(255, 140, 0, 230), 1.5f, 8);
        for (const Turn &t : r->turns) rect(t.x0, t.y0, t.x1, t.y1, IM_COL32(230, 60, 230, 200), 1.0f, 3);
        for (const Candidate &c : cands_.list()) {        /* First Letters submission candidates on this line */
            if (c.region != r->name) continue;
            if(!c.polygon.empty() || (area_active_&&area_parent_==c.id))continue; // exact outlines drawn by area_draw
            ImU32 col = c.within_rule() ? IM_COL32(60, 235, 95, 255) : IM_COL32(255, 70, 70, 255);
            rect(c.display.x0, c.display.y0, c.display.x1, c.display.y1, IM_COL32(0, 0, 0, 200), 4.5f, 0);
            rect(c.display.x0, c.display.y0, c.display.x1, c.display.y1, col, 2.5f, 0);
            float ax, ay, bx, by;
            cv_.to_screen(c.display.x0, c.display.y0, ax, ay);
            cv_.to_screen(c.display.x1, c.display.y1, bx, by);
            char t[160];
            if (c.voxel_um > 0) std::snprintf(t, sizeof t, "submission candidate  %.2f x %.2f mm  %.3f cm2%s", c.width_mm, c.height_mm, c.area_cm2, c.within_rule() ? "" : "  > 4 cm2!");
            else std::snprintf(t, sizeof t, "submission candidate  %d x %d px (voxel size unknown)", c.width_px, c.height_px);
            ImVec2 p(std::min(ax, bx), std::min(ay, by) - ImGui::GetTextLineHeight() - 3);
            p.x = std::max(p.x, cv_.vx + 4);                  /* inside the canvas: a box at its edge keeps its label */
            p.y = std::max(p.y, cv_.vy + 2);
            dl->AddRectFilled(ImVec2(p.x - 2, p.y - 1), ImVec2(p.x + ImGui::CalcTextSize(t).x + 2, p.y + ImGui::GetTextLineHeight() + 1), IM_COL32(0, 0, 0, 170));
            dl->AddText(p, col, t);
        }
        /* Compact labels stay within the viewport and never cover one another. Full job text belongs in the panel. */
        auto cu_box = [&](const Box &b, ImU32 col, const std::string &t, bool history=false, float dash=0) {
            float ax, ay, bx, by;
            cv_.to_screen(b.x0, b.y0, ax, ay);
            cv_.to_screen(b.x1, b.y1, bx, by);
            if(std::max(ax,bx)<cv_.vx || std::min(ax,bx)>cv_.vx+cv_.vw ||
               std::max(ay,by)<cv_.vy || std::min(ay,by)>cv_.vy+cv_.vh)return;
            rect(b.x0,b.y0,b.x1,b.y1,IM_COL32(0,0,0,200),history?3.f:4.5f,0);
            rect(b.x0,b.y0,b.x1,b.y1,col,history?1.f:2.5f,dash);
            float wrap=std::max(40.f,std::min(260*dpi_,cv_.vw-24));
            ImVec2 size=ImGui::CalcTextSize(t.c_str(),nullptr,false,wrap);
            if(size.y+16>=cv_.vh)return;
            float left=cv_.vx+8,top=cv_.vy+8,right=cv_.vx+cv_.vw-8,bottom=cv_.vy+cv_.vh-8;
            ImVec2 p(std::clamp(std::min(ax,bx)+5,left,std::max(left,right-size.x)),
                     std::clamp(std::min(ay,by)+5,top,std::max(top,bottom-size.y)));
            bool placed=false;
            for(int attempt=0;attempt<=(int)cu_label_bounds_.size()+1;attempt++) {
                if(p.y+size.y>bottom) {p.y=top;if(attempt)break;}
                const Box *hit=nullptr;
                for(const auto &q:cu_label_bounds_)if(p.x-3<q.x1 && p.x+size.x+3>q.x0 && p.y-2<q.y1 && p.y+size.y+2>q.y0){hit=&q;break;}
                if(!hit){placed=true;break;}
                p.y=hit->y1+5.f;
            }
            if(!placed)return;
            cu_label_bounds_.push_back({(int)std::floor(p.x-3),(int)std::floor(p.y-2),
                                       (int)std::ceil(p.x+size.x+3),(int)std::ceil(p.y+size.y+2)});
            dl->AddRectFilled(ImVec2(p.x-3,p.y-2),ImVec2(p.x+size.x+3,p.y+size.y+2),IM_COL32(0,0,0,210),3);
            dl->AddText(ImGui::GetFont(),ImGui::GetFontSize(),p,col,t.c_str(),nullptr,wrap);
        };
        /* the defects of this line (D), in their kind's colour with the first words of the comment */
        if (defects_show_)
            for (const Defect &d : defects_) {
                if (d.region != r->name || (defect_form_.open && defect_form_.edit_id == d.id)) continue;
                uint8_t c[3];
                defect_colour(defect_kind(d.category), c);
                std::string t = d.category.empty() ? std::string("defect") : d.category;
                if (!d.comment.empty()) {
                    std::string first = d.comment.substr(0, d.comment.find('\n'));
                    t += ": " + (first.size() > 60 ? first.substr(0, 57) + "..." : first);
                }
                cu_box(d.display, IM_COL32(c[0], c[1], c[2], 255), t);
            }
        if (defect_form_.open && defect_form_.region == r->name) {   /* the defect the form is about: dashed */
            uint8_t c[3];
            defect_colour(defect_form_.kind, c);
            const bool editing = !defect_form_.edit_id.empty();
            cu_box(defect_form_.rect, IM_COL32(c[0], c[1], c[2], 255), defect_form_.kind < 0 ? std::string("defect: choose what it is (1-4)")
                   : std::string(kDefectKindNames[defect_form_.kind]) + (editing ? ": editing" : ": not saved yet (Enter)"), false, 6.0f);
        }
        if(workflow_selected_ && workflow_line_==r->name)
            cu_box(workflow_rect_,IM_COL32(255,210,80,255),"Selected - not started\nStart in panel / Esc to clear");
        if(connection_overlay_ && !compare_mode_) for(const Json &item:connection_markers_.a) {
            const Json *b=item.get("rect");if(!b||b->a.size()!=4)continue;
            Box box{(int)b->a[0].n,(int)b->a[1].n,(int)b->a[2].n,(int)b->a[3].n};
            float ax,ay,bx,by;cv_.to_screen(box.x0,box.y0,ax,ay);cv_.to_screen(box.x1,box.y1,bx,by);
            if(std::max(ax,bx)<cv_.vx || std::min(ax,bx)>cv_.vx+cv_.vw || std::max(ay,by)<cv_.vy || std::min(ay,by)>cv_.vy+cv_.vh)continue;
            ImU32 color=(int)item.num("reason")==5?IM_COL32(60,235,95,180):IM_COL32(255,150,50,180);
            rect(box.x0,box.y0,box.x1,box.y1,color,1.5f,5);
            const auto mouse=ImGui::GetIO().MousePos;
            if(mouse.x>=std::min(ax,bx)&&mouse.x<=std::max(ax,bx)&&mouse.y>=std::min(ay,by)&&mouse.y<=std::max(ay,by))
                ImGui::SetTooltip("Piece %s: %s\nFit disagreement: %.2f pixels",item.str("chart").c_str(),item.str("label").c_str(),item.num("rms"));
        }
        for (int pass=0;pass<2;pass++) for (auto it=closeups_.rbegin();it!=closeups_.rend();++it) {
            const CloseupInfo &c=*it;
            bool focused=cu_focus_==c.id;
            if (focused!=(pass==1)) continue;
            bool history=c.state=="accepted" || c.state=="discarded" || c.state=="cancelled";
            if (!cu_show_boxes_ || !closeup_visible(c) || c.line != r->name || (history && !cu_show_history_)) continue;
            cu_drawn_.push_back(c.id);
            int group; std::string status=closeup_status(c,group);
            ImU32 col=group==0?IM_COL32(89,227,166,255):group==1?IM_COL32(115,194,255,255):
                      group==2?IM_COL32(255,148,102,255):IM_COL32(178,184,199,255);
            // Piece turns are involutions: the same rectangle mapper serves crop -> display.
            for(const Box &b:workflow_display_boxes(c.rect,r->turns))
                cu_box(b,col,(focused?"Selected: ":"")+closeup_title(c)+"\n"+closeup_operation_name(c.operation)+" / "+status,!focused);
        }
        double tnow = now_s();
        for (const PendingCloseup &p : cu_pending_) {
            if (!cu_show_boxes_ || p.line != r->name) continue;
            for(const Box &b:workflow_display_boxes(p.rect,r->turns))
                cu_box(b,p.failed?IM_COL32(255,70,60,255):IM_COL32(255,200,60,255),
                       std::string(closeup_operation_name(p.operation))+(p.failed?" request failed - see panel":" submitting ("+std::to_string((int)(tnow-p.t))+" s)"));
        }
        if(workflow_selected_ && workflow_line_==r->name)
            rect(workflow_rect_.x0,workflow_rect_.y0,workflow_rect_.x1,workflow_rect_.y1,IM_COL32(255,210,80,255),2.5f,0);
        if(chart_pick()) {                                /* + New: the chart a click would queue */
            const ImVec2 mp=ImGui::GetIO().MousePos;
            const int under=chart_at(mp.x,mp.y);
            if(under>=0) {
                const Box b=workflow_piece_box(frags_,under,r->width,r->height);
                for(const Box &db:workflow_display_boxes(b,r->turns))
                    cu_box(db,IM_COL32(120,220,255,255),"Click: Align fibers + close-up of chart "+std::to_string(under)+" ("+
                           std::to_string(b.x1-b.x0)+" x "+std::to_string(b.y1-b.y0)+" px)");
            }
        }
    }
    dl->PopClipRect();
    if (r) {
        std::string status = view_status();
        if (compare_mode_ && compare_layer_.ready())
            status = "After: " + img_.view_spec.describe() + "\nBefore: " + compare_spec_.describe();
        ImDrawList *fg = ImGui::GetForegroundDrawList();
        float wrap = std::max(160.0f, cv_.vw - 32.0f);
        ImVec2 size = ImGui::CalcTextSize(status.c_str(), nullptr, false, wrap);
        ImVec2 at(cv_.vx + 12, cv_.vy + cv_.vh - size.y - 14);
        fg->PushClipRect(ImVec2(cv_.vx, cv_.vy), ImVec2(cv_.vx + cv_.vw, cv_.vy + cv_.vh));
        fg->AddRectFilled(ImVec2(at.x - 6, at.y - 5), ImVec2(at.x + size.x + 6, at.y + size.y + 5), IM_COL32(0, 0, 0, 205), 4);
        fg->AddText(ImGui::GetFont(), ImGui::GetFontSize(), at, IM_COL32(245, 245, 245, 255), status.c_str(), nullptr, wrap);
        fg->PopClipRect();
    }
    /* the ORIGINAL panel's caption, and its box's edge (the panel holds the box only; its edge shows where it ends) */
    const std::string orig_title="ORIGINAL: your box before the close-up"+std::string(orig_.linked?", 1:1 with it":"")+" ("+
                                 std::to_string(orig_.box.x1-orig_.box.x0)+" x "+std::to_string(orig_.box.y1-orig_.box.y0)+" px)";
    const char *orig_stale="the line's pieces under this box changed since the request: it may not be what you selected";
    auto orig_frame=[&]() {
        const CanvasView &v=orig_.viewport;
        float ax=0,ay=0,bx=0,by=0;
        v.to_screen(0,0,ax,ay);
        v.to_screen(orig_.box.x1-orig_.box.x0,orig_.box.y1-orig_.box.y0,bx,by);
        dl->PushClipRect(ImVec2(v.vx,v.vy),ImVec2(v.vx+v.vw,v.vy+v.vh),true);
        dl->AddRect(ImVec2(std::min(ax,bx)-1,std::min(ay,by)-1),ImVec2(std::max(ax,bx)+1,std::max(ay,by)+1),IM_COL32(255,200,60,190),0,0,1.5f);
        dl->PopClipRect();
    };
    if(compare_mode_) {
        bool before_phase=compare_mode_==1 && ((int)(now_s()*1.4)%2)!=0;
        bool pair=!pair_snapped_.empty();
        const char *before_label=pair?(compare_busy_?"CLOSE-UP, NOT SNAPPED (loading...)":"CLOSE-UP, NOT SNAPPED"):
            compare_busy_?"BEFORE (updating...)":compare_linked_?"BEFORE (same physical center)":"BEFORE (unlinked view)";
        const char *after_label=pair?"SNAPPED":"AFTER";
        /* the pair's labels on a dark plate, each with its ink's state: a preview's ink job runs after it is staged */
        auto plate=[&](float x,const char *title,const std::string &ink) {
            ImVec2 a=ImGui::CalcTextSize(title),b=ImGui::CalcTextSize(ink.c_str());
            float w=std::max(a.x,b.x),h=a.y+(ink.empty()?0.0f:b.y+2);
            dl->AddRectFilled(ImVec2(x+2,4),ImVec2(x+w+14,8+h+4),IM_COL32(0,0,0,190),4);
            dl->AddText(ImVec2(x+8,8),IM_COL32(255,255,255,255),title);
            if(!ink.empty()) dl->AddText(ImVec2(x+8,8+a.y+2),IM_COL32(255,190,90,255),ink.c_str());
        };
        auto ink_state=[&](const std::string &path,bool shown,bool busy) -> std::string {
            if(!st_.overlay_on) return "";
            if(busy) return "ink: loading...";
            if(!shown) return "ink: none yet -- this preview's ink job has not finished";
            return path.compare(0,kProvisionalInk.size(),kProvisionalInk)==0?"ink: the close-up's own, until this preview's ink job finishes":"";
        };
        const std::string left_ink=ink_state(compare_overlay_path_,compare_overlay_.ready() && !compare_overlay_path_.empty(),compare_ovl_busy_);
        const std::string right_ink=ink_state(img_.overlay_path,overlay_layer_.ready() && !img_.overlay_path.empty(),ovl_busy_);
        if(pair) plate(cv_.vx,before_phase?before_label:after_label,before_phase?left_ink:right_ink);
        else dl->AddText(ImVec2(cv_.vx+8,8),IM_COL32(255,255,255,255),before_phase?before_label:"AFTER");
        if(compare_positioned_) {
            CanvasView bv=compare_viewport_;
            if(compare_mode_==2) {
                if(pair) plate(bv.vx,before_label,left_ink);
                else dl->AddText(ImVec2(bv.vx+8,8),IM_COL32(255,255,255,255),before_label);
            }
            if(compare_mode_==2 && pair && orig_.on && orig_show_ && orig_.positioned) {
                std::string sub=!orig_.layer.ready()?"loading...":
                    orig_.stale?orig_stale:
                    !orig_.note.empty()?orig_.note:
                    ink_state(orig_.overlay_path,orig_.overlay.ready() && !orig_.overlay_path.empty(),orig_.ovl_busy);
                if(orig_.layer.ready()) orig_frame();
                plate(orig_.viewport.vx,orig_title.c_str(),sub);
            }
            auto changes=[&](const std::vector<Box> &boxes,const CanvasView &v,const std::vector<Turn>&turns,ImU32 color) {
                dl->PushClipRect(ImVec2(v.vx,v.vy),ImVec2(v.vx+v.vw,v.vy+v.vh));
                for(const auto &b:boxes) {int x0=b.x0,y0=b.y0,x1=b.x1,y1=b.y1;turn_point(turns,x0,y0);turn_point(turns,x1,y1);
                    float ax,ay,bx,by;v.to_screen(x0,y0,ax,ay);v.to_screen(x1,y1,bx,by);
                    if(std::max(ax,bx)<v.vx||std::min(ax,bx)>v.vx+v.vw||std::max(ay,by)<v.vy||std::min(ay,by)>v.vy+v.vh)continue;
                    dl->AddRect(ImVec2(std::min(ax,bx),std::min(ay,by)),ImVec2(std::max(ax,bx),std::max(ay,by)),color);}
                dl->PopClipRect();
            };
            if(compare_changes_) {
                if(!before_phase && r) changes(compare_data_.added,cv_,r->turns,IM_COL32(50,240,80,130));
                if(compare_mode_==2||before_phase) {changes(compare_data_.lost,bv,compare_region_.turns,IM_COL32(255,60,60,160));
                    changes(compare_data_.annotations,bv,compare_region_.turns,IM_COL32(255,190,30,220));}
            }
        }
    }
    if(!compare_mode_ && !review_cid_.empty()) {          /* a single close-up's review: ORIGINAL | CLOSE-UP */
        auto plate=[&](float x,const char *title,const std::string &sub) {
            ImVec2 a=ImGui::CalcTextSize(title),b=sub.empty()?ImVec2(0,0):ImGui::CalcTextSize(sub.c_str());
            float w=std::max(a.x,b.x),h=a.y+(sub.empty()?0.0f:b.y+2);
            dl->AddRectFilled(ImVec2(x+2,4),ImVec2(x+w+14,8+h+4),IM_COL32(0,0,0,190),4);
            dl->AddText(ImVec2(x+8,8),IM_COL32(255,255,255,255),title);
            if(!sub.empty()) dl->AddText(ImVec2(x+8,8+a.y+2),IM_COL32(255,190,90,255),sub.c_str());
        };
        if(orig_.on && orig_show_ && orig_.positioned) {
            if(orig_.layer.ready()) orig_frame();
            plate(orig_.viewport.vx,orig_title.c_str(),!orig_.layer.ready()?"loading...":orig_.stale?orig_stale:orig_.note);
            plate(cv_.vx,"CLOSE-UP","");
        } else if(!orig_.on) {
            plate(cv_.vx,"CLOSE-UP",orig_.loading?"loading the ORIGINAL: your box on the line, before the close-up...":
                  "no ORIGINAL: "+(orig_.missing.empty()?std::string("it could not be read"):orig_.missing));
        }
    }
    /* a staged close-up's preview opens before its ink exists (the ink job runs after staging): say so instead of
       showing a bare CT that reads as "no ink" (2026-11-05, the user: "a bunch of my close-ups seem to have no ink") */
    const bool provisional_ink=img_.overlay_path.compare(0,kProvisionalInk.size(),kProvisionalInk)==0;
    if(!compare_mode_ && r && !r->preview_id.empty() && st_.overlay_on && (img_.overlay_path.empty() || provisional_ink) &&
       !ovl_busy_ && !loading_) {
        const char *t=provisional_ink?"Showing the close-up's own ink (made before staging) until this preview's ink job finishes; it then switches by itself.":
                                      "No ink on this preview yet: its ink job runs after the preview is staged and adds it by itself in a few minutes.";
        ImVec2 s=ImGui::CalcTextSize(t);
        float x=cv_.vx+std::max(8.0f,(cv_.vw-s.x)*.5f), y=cv_.vy+cv_.vh-s.y-18;
        dl->AddRectFilled(ImVec2(x-8,y-5),ImVec2(x+s.x+8,y+s.y+5),IM_COL32(0,0,0,200),4);
        dl->AddText(ImVec2(x,y),IM_COL32(255,190,90,255),t);
    }
    area_draw(dl);
    if (!banner_.empty() && now_s() < banner_until_) {    /* what just happened or was refused, where the eyes are */
        ImDrawList *fg = ImGui::GetForegroundDrawList();
        ImFont *font = ImGui::GetFont();
        float fs = ImGui::GetFontSize() * 1.45f, wrap = std::max(200.0f, cv_.vw - 60.0f);
        ImVec2 ts = font->CalcTextSizeA(fs, 1.0e9f, wrap, banner_.c_str());
        float x = cv_.vx + std::max(10.0f, (cv_.vw - ts.x) * 0.5f), y = cv_.vy + 14.0f;
        fg->AddRectFilled(ImVec2(x - 14, y - 9), ImVec2(x + ts.x + 14, y + ts.y + 9),
                          banner_err_ ? IM_COL32(160, 25, 25, 235) : IM_COL32(25, 95, 50, 235), 7.0f);
        fg->AddText(font, fs, ImVec2(x, y), IM_COL32(255, 255, 255, 255), banner_.c_str(), nullptr, wrap);
        /* The idle tick removes this when it expires; a static banner must not keep rendering at full speed. */
    }
    if (r && cand_mode_ && cand_drag_) {                  /* the rectangle being drawn, measured live */
        ImGuiIO &cio = ImGui::GetIO();
        Box b = cand_rect(cand_square_ || cio.KeyShift);
        std::string vs;
        double um = voxel_for(r->scroll, vs);
        double wmm = (b.x1 - b.x0) * um / 1000.0, hmm = (b.y1 - b.y0) * um / 1000.0, cm2 = wmm * hmm / 100.0;
        bool ok = um > 0 && cm2 <= kFirstLettersMaxCm2 + 1e-9;
        ImU32 col = um <= 0 ? IM_COL32(255, 220, 40, 255) : ok ? IM_COL32(60, 235, 95, 255) : IM_COL32(255, 70, 70, 255);
        float ax, ay, bx, by;
        cv_.to_screen(b.x0, b.y0, ax, ay);
        cv_.to_screen(b.x1, b.y1, bx, by);
        ImDrawList *fg = ImGui::GetForegroundDrawList();
        fg->AddRect(ImVec2(std::min(ax, bx), std::min(ay, by)), ImVec2(std::max(ax, bx), std::max(ay, by)), col, 0, 0, 2.0f);
        char t[128];
        if (um > 0) std::snprintf(t, sizeof t, "%.2f x %.2f mm = %.3f cm2 %s", wmm, hmm, cm2, ok ? "(<= 4)" : "(> 4 cm2!)");
        else std::snprintf(t, sizeof t, "%d x %d px (voxel size unknown)", b.x1 - b.x0, b.y1 - b.y0);
        ImVec2 p(cio.MousePos.x + 16, cio.MousePos.y + 12);
        fg->AddRectFilled(ImVec2(p.x - 3, p.y - 2), ImVec2(p.x + ImGui::CalcTextSize(t).x + 3, p.y + ImGui::GetTextLineHeight() + 2), IM_COL32(0, 0, 0, 200));
        fg->AddText(p, col, t);
    }
    if (r && cu_mode_ && cand_drag_) {                    /* region selection being drawn */
        ImGuiIO &cio = ImGui::GetIO();
        Box b = cand_rect(false);
        int minimum = !cu_repair_id_.empty() || cu_operation_==3 ? 16 : 256;
        bool big = b.x1 - b.x0 >= minimum && b.y1 - b.y0 >= minimum;
        ImU32 col = big ? IM_COL32(70, 200, 255, 255) : IM_COL32(255, 160, 60, 255);
        float ax, ay, bx, by;
        cv_.to_screen(b.x0, b.y0, ax, ay);
        cv_.to_screen(b.x1, b.y1, bx, by);
        ImDrawList *fg = ImGui::GetForegroundDrawList();
        fg->AddRect(ImVec2(std::min(ax, bx), std::min(ay, by)), ImVec2(std::max(ax, bx), std::max(ay, by)), col, 0, 0, 2.0f);
        char t[128];
        std::snprintf(t, sizeof t, "close-up %d x %d px%s", b.x1 - b.x0, b.y1 - b.y0, big ? "" : " (too small)");
        ImVec2 p(cio.MousePos.x + 16, cio.MousePos.y + 12);
        fg->AddRectFilled(ImVec2(p.x - 3, p.y - 2), ImVec2(p.x + ImGui::CalcTextSize(t).x + 3, p.y + ImGui::GetTextLineHeight() + 2), IM_COL32(0, 0, 0, 200));
        fg->AddText(p, col, t);
    }
    if (r && defect_mode_) {                              /* the defect being drawn, or what the tool does */
        ImGuiIO &cio = ImGui::GetIO();
        const bool on_canvas = cio.MousePos.x >= cv_.vx && cio.MousePos.x < cv_.vx + cv_.vw && cio.MousePos.y >= cv_.vy &&
                               cio.MousePos.y < cv_.vy + cv_.vh && !cio.WantCaptureMouse;
        char t[160] = {0};
        ImU32 col = IM_COL32(255, 255, 255, 255);
        ImDrawList *fg = ImGui::GetForegroundDrawList();
        if (cand_drag_) {
            Box b = cand_rect(false);
            const bool big = b.x1 - b.x0 >= kDefectMinPx && b.y1 - b.y0 >= kDefectMinPx;
            col = big ? IM_COL32(255, 255, 255, 255) : IM_COL32(255, 160, 60, 255);
            float ax, ay, bx, by;
            cv_.to_screen(b.x0, b.y0, ax, ay);
            cv_.to_screen(b.x1, b.y1, bx, by);
            fg->AddRect(ImVec2(std::min(ax, bx), std::min(ay, by)), ImVec2(std::max(ax, bx), std::max(ay, by)), IM_COL32(0, 0, 0, 200), 0, 0, 4.0f);
            fg->AddRect(ImVec2(std::min(ax, bx), std::min(ay, by)), ImVec2(std::max(ax, bx), std::max(ay, by)), col, 0, 0, 2.0f);
            std::string vs;
            const double um = voxel_for(r->scroll, vs);
            if (um > 0) std::snprintf(t, sizeof t, "defect %d x %d px = %.2f x %.2f mm%s", b.x1 - b.x0, b.y1 - b.y0,
                                      (b.x1 - b.x0) * um / 1000.0, (b.y1 - b.y0) * um / 1000.0, big ? "" : " (too small)");
            else std::snprintf(t, sizeof t, "defect %d x %d px%s", b.x1 - b.x0, b.y1 - b.y0, big ? "" : " (too small)");
        } else if (on_canvas && !defect_form_.open) {
            std::snprintf(t, sizeof t, "defect: drag a rectangle around it (D or Esc to stop)");
        }
        if (t[0]) {
            ImVec2 p(cio.MousePos.x + 16, cio.MousePos.y + 12);
            fg->AddRectFilled(ImVec2(p.x - 3, p.y - 2), ImVec2(p.x + ImGui::CalcTextSize(t).x + 3, p.y + ImGui::GetTextLineHeight() + 2), IM_COL32(0, 0, 0, 200));
            fg->AddText(p, col, t);
        }
    }
    ImGuiIO &io = ImGui::GetIO();
    ImVec2 mp = io.MousePos;
    bool over = mp.x >= cv_.vx && mp.x < cv_.vx + cv_.vw && mp.y >= cv_.vy && mp.y < cv_.vy + cv_.vh && !io.WantCaptureMouse;
    if (painting_ && (over || live_.active)) {
        float rad = (float)(std::max(0.5f, st_.brush) * cv_.zoom);
        ImDrawList *fg = ImGui::GetForegroundDrawList();
        fg->AddCircle(mp, std::max(2.0f, rad), IM_COL32(0, 0, 0, 160), 0, 3.0f);
        fg->AddCircle(mp, std::max(2.0f, rad), layer_ == LAYER_BAD && !erase_ ? IM_COL32(190, 110, 255, 255) : class_color(st_.cls, erase_, 255), 0, 1.5f);
    }
}

static std::string line_caption(const std::string &name)
{
    size_t at=name.rfind("_line");
    if (at==std::string::npos) return name;
    return name.substr(0,at)+" / line "+std::to_string(std::atoi(name.c_str()+at+5));
}

static ImVec4 closeup_color(int group)
{
    return group==0 ? ImVec4(.35f,.89f,.65f,1) : group==1 ? ImVec4(.45f,.76f,1,1)
         : group==2 ? ImVec4(1,.58f,.40f,1) : ImVec4(.70f,.72f,.78f,1);
}

static std::string closeup_step_name(const std::string &step)
{
    if (step=="quadribbon") return "Repairing flattening";
    if (step=="fiber_seed") return "Preparing selected surface";
    if (step=="fiber_field") return "Inferring fibers";
    if (step=="fiber_align") return "Aligning fibers";
    if (step=="fiber_reframe") return "Rebuilding aligned surface";
    if (step=="fiber_complete") return "Close-up after alignment";
    if (step=="fiber_final_seed") return "Preparing final fiber surface";
    if (step=="fiber_final_field") return "Inferring final fibers";
    if (step=="fiber_final_align") return "Aligning final fibers";
    if (step=="fiber_final_reframe") return "Rebuilding final aligned surface";
    if (step=="snap") return "Snapping to the papyrus surface";
    if (step=="closeup") return "Building surface";
    if (step=="render" || step=="preview") return "Rendering CT";
    if (step=="ink") return "Predicting ink";
    if (step=="stage") return "Checking coverage";
    if (step=="accept" || step=="accepting") return "Applying to line";
    if (step=="discard" || step=="discarding") return "Discarding";
    if (step=="requested") return "Request received";
    return step.empty() ? "Processing close-up" : step;
}

/* 2026-11-20 (the user: "close-ups should not fail waiting on the lock and call it something else!"): what a running
   step is really doing, from its job's status (closeup_splice Lock and append_*): waiting its turn at the sheet's
   closeups.lock, or writing into the sheet volume; "" otherwise (the step's own name stands) */
static std::string closeup_stage_phase(const std::string &status)
{
    if (status.rfind("Waiting for its turn at",0)==0 || status.rfind("Waiting for another workspace writer",0)==0)
        return "Waiting for the sheet lock";
    if (status.rfind("Writing into the sheet volume",0)==0) return "Writing into the sheet";
    return "";
}

/* a failure that was only a lock wait (closeup_splice Lock gave up: "still locked after" until 11-20, "gave up waiting
   for this lock" since) */
static bool closeup_lock_failure(const std::string &error)
{
    return error.find("still locked after")!=std::string::npos || error.find("gave up waiting for this lock")!=std::string::npos;
}

void App::ui_mark(const std::string &id)
{
    if (!test_offscreen_ || !ImGui::IsItemVisible()) return;
    ImVec2 a=ImGui::GetItemRectMin(), b=ImGui::GetItemRectMax();
    ImVec2 window=ImGui::GetWindowPos(), size=ImGui::GetWindowSize();
    a.y=std::max(a.y,window.y); b.y=std::min(b.y,window.y+size.y);
    ui_targets_[id]={(int)a.x,(int)a.y,(int)b.x,(int)b.y};
    ui_disabled_[id]=(ImGui::GetItemFlags()&ImGuiItemFlags_Disabled)!=0;
}

bool App::panel_button(const char *label, const std::string &id, ImVec2 size)
{
    bool clicked=ImGui::Button(label,size); ui_mark(id); return clicked;
}

std::string App::source_line() const
{
    return region()?source_line_for(region()->name):"";
}

std::string App::source_line_for(std::string name) const
{
    std::vector<std::string> seen;
    while (std::find(seen.begin(),seen.end(),name)==seen.end()) {
        seen.push_back(name);std::string next;
        const Region *r=ws_.find(name);
        for (const auto &c:closeups_) if (name==c.preview || name==c.draft_preview ||
            std::find(c.previous.begin(),c.previous.end(),name)!=c.previous.end()) { next=c.line;break; }
        if (next.empty() && r) {
            if (!r->preview_line.empty()) next=r->preview_line;
            else if (!r->pipeline_source.empty()) next=r->pipeline_source;
            else for (const auto &s:explorations_) if (s.str("id")==r->exploration_id) { next=s.str("line");break; }
        }
        /* a canvas no longer published (a retired revision, e.g. the one a child exploration was asked from): the
           exploration whose canvas it was -- its ready / active / draft region, or its <id>_rNNNN revision name -- as
           builds before 10-18 followed it (exploration_ui_test: child_canvas -> exuitest_r0002 -> strip) */
        if (next.empty() && !r)
            for (const auto &s:explorations_) {
                const std::string id=s.str("id");
                if (!id.empty() && (s.str("ready_region")==name || s.str("active_region")==name ||
                                    s.str("draft_region")==name || name.rfind(id+"_r",0)==0)) { next=s.str("line");break; }
            }
        if (next.empty() || next==name) break;
        name=next;
    }
    return name;
}

std::vector<Box> App::closeup_locations(const CloseupInfo &c, int &w, int &h) const
{
    const Region *source=ws_.find(c.line);
    w=c.source_width>0 ? c.source_width : source ? source->width : std::max(1,c.rect.x1);
    h=c.source_height>0 ? c.source_height : source ? source->height : std::max(1,c.rect.y1);
    auto boxes=source ? workflow_display_boxes(c.rect,source->turns) : std::vector<Box>{c.rect};
    if (source && source->rotate==180) for (auto &b:boxes) b={w-b.x1,h-b.y1,w-b.x0,h-b.y0};
    return boxes;
}

std::string App::closeup_title(const CloseupInfo &c) const
{
    int number=1,w,h;
    for (const auto &other:closeups_) if (other.line==c.line && other.id<c.id) number++;
    auto boxes=closeup_locations(c,w,h);
    bool whole=c.whole || (c.rect.x0==0 && c.rect.y0==0 && c.rect.x1==w && c.rect.y1==h);
    double left=1,right=0;
    for (const auto &b:boxes) { left=std::min(left,(double)b.x0/w); right=std::max(right,(double)b.x1/w); }
    std::string area=whole ? "Entire line" : right-left>.85 ? "Across the line" :
                     (left+right)*.5<.33 ? "Left side" : (left+right)*.5>.67 ? "Right side" : "Middle";
    if (c.reevaluation) area += " / More completion";
    else if (c.grow_mm>0) { char label[48];std::snprintf(label,sizeof label," / +%.0f mm",c.grow_mm);area+=label; }
    return "#"+std::to_string(number)+"  "+area;
}

std::string App::closeup_status(const CloseupInfo &c, int &group) const
{
    group=3;
    if (!c.cancel_error.empty()) { group=2; return "Cancellation incomplete"; }
    if (c.state=="accepted") return "Applied to line";
    if (c.orienting) return "Preparing reading orientation";
    if (c.accepted) return "Accepted / line update pending";
    if (c.state=="discarded") return "Discarded";
    if (c.state=="cancelled") return "Stopped";
    const OrchJob *removal=nullptr;
    for (const auto &j:orch_jobs_) if (j.has_tag(c.id) && j.has_tag("discard") && (!removal || j.id>removal->id)) removal=&j;
    if (c.state=="discarding" && removal && (removal->state=="failed" || removal->state=="blocked" || removal->state=="cancelled")) {
        group=2;return "Removal interrupted / retry";
    }
    group=1;
    auto decision=cu_decided_.find(c.id);
    if (decision!=cu_decided_.end()) return closeup_step_name(decision->second);
    if (c.state=="accepting" || c.state=="discarding") return closeup_step_name(c.state);
    for (const auto &j:orch_jobs_) if (j.has_tag(c.id) && (j.has_tag("accept") || j.has_tag("discard")) &&
        (j.state=="queued" || j.state=="running" || j.state=="held"))
        return closeup_step_name(j.has_tag("accept")?"accept":"discard");
    if (c.state=="staged") {
        group=ws_.find(c.preview)?0:2;
        return group==0 ? (c.imp_running?"Ready to review / improving":"Ready to review") : "Preview unavailable";
    }
    if (c.state=="failed") {
        group=2;
        return "Failed / "+(closeup_lock_failure(c.error)?std::string("Waiting for the sheet lock"):closeup_step_name(c.failed_step));
    }
    for (const auto &j:orch_jobs_) if (j.has_tag(c.id) &&
        (c.jobs.empty() || c.jobs.count(j.id)) &&
        (j.state=="failed" || j.state=="blocked" || j.state=="cancelled")) {
        group=2; return "Interrupted / needs retry";
    }
    for (const auto &j:orch_jobs_) if (j.has_tag(c.id) && j.state=="running" &&
        (c.jobs.empty() || c.jobs.count(j.id))) {
        std::string phase=closeup_stage_phase(j.status);
        if (!phase.empty()) return phase;
        auto step=c.jobs.find(j.id);
        if (step!=c.jobs.end()) return closeup_step_name(step->second);
    }
    const Json *order=c.progress.get("order"), *stages=c.progress.get("stages");
    if (order && !order->a.empty()) {
        std::string next;
        for (const Json &step:order->a) {
            const Json *record=stages ? stages->get(step.s.c_str()) : nullptr;
            if (record && record->str("state")=="complete") continue;
            if (record && record->str("state")=="running") return closeup_step_name(step.s);
            if (record && record->str("state")=="failed") {
                group=2;
                return "Failed / "+(closeup_lock_failure(record->str("error")) ? std::string("Waiting for the sheet lock") : closeup_step_name(step.s));
            }
            if (next.empty()) next=step.s;
        }
        return next.empty() ? "Finishing review" : "Queued / "+closeup_step_name(next);
    }
    if (c.state=="requested" && !c.jobs.empty()) return "Queued / "+closeup_step_name(c.jobs.begin()->second);
    return closeup_step_name(c.state);
}

void App::closeup_minimap(const CloseupInfo &c, ImVec2 p, ImVec2 size, ImU32 color)
{
    int w,h; auto boxes=closeup_locations(c,w,h);
    float scale=std::min(size.x/std::max(1,w),size.y/std::max(1,h));
    ImVec2 a(p.x+(size.x-w*scale)*.5f,p.y+(size.y-h*scale)*.5f), b(a.x+w*scale,a.y+h*scale);
    auto *draw=ImGui::GetWindowDrawList();
    draw->AddRectFilled(a,b,IM_COL32(26,30,36,255));
    draw->AddRect(a,b,IM_COL32(104,116,130,255));
    for (const auto &box:boxes) {
        ImVec2 lo(a.x+std::clamp(box.x0,0,w)*scale,a.y+std::clamp(box.y0,0,h)*scale);
        ImVec2 hi(a.x+std::clamp(box.x1,0,w)*scale,a.y+std::clamp(box.y1,0,h)*scale);
        draw->AddRectFilled(lo,hi,(color&0x00ffffff)|IM_COL32(0,0,0,105));
        draw->AddRect(lo,hi,color,0,0,2*dpi_);
    }
}

void App::closeup_locate(const CloseupInfo &c)
{
    cu_focus_=c.id; cu_show_boxes_=cu_show_history_=true;
    const Region *source=ws_.find(c.line); if (!source) return;
    auto boxes=workflow_display_boxes(c.rect,source->turns); if (boxes.empty()) return;
    Box b=boxes[0];
    for (const auto &q:boxes) { b.x0=std::min(b.x0,q.x0); b.y0=std::min(b.y0,q.y0); b.x1=std::max(b.x1,q.x1); b.y1=std::max(b.y1,q.y1); }
    if (!region() || region()->name!=c.line) { pending_center_region_=c.line; pending_center_=b; open_region(c.line); }
    else center_on(b);
}

void App::closeup_open(const CloseupInfo &c, bool draft)
{
    const std::string &name=draft?c.draft_preview:c.preview;
    const Region *target=ws_.find(name); if (!target) return;
    cu_focus_=c.id;
    /* Both CT drafts and checked previews own their canvas. A checked preview
       can be a narrow crop thousands of pixels from the source-line origin. */
    Box b{0,0,target->width,target->height};
    if (region() && region()->name==name) center_on(b);
    else { pending_center_region_=name; pending_center_=b; open_region(name); }
}

static std::string source_rendering(const Region &g)
{
    size_t at=g.name.rfind("_line");
    return at==std::string::npos ? (g.sheet.empty()?g.scroll:g.sheet) : g.name.substr(0,at);
}

static std::string rendering_caption(const Region &g)
{
    std::string name=source_rendering(g);
    if (name.compare(0,g.scroll.size(),g.scroll)==0) name.erase(0,g.scroll.size());
    return name.empty()?"Original":name;
}

static bool is_source_region(const Region &g)
{
    return g.preview_id.empty() && g.pipeline_kind.empty() && g.pipeline_source.empty() && g.exploration_id.empty();
}

/* the source lines of one scroll and rendering, in line order: the Line list and its - / + steps */
std::vector<const Region*> App::source_lines(const std::string &scroll, const std::string &rendering) const
{
    std::vector<const Region*> lines;
    for (const auto &g:ws_.regions)
        if (g.display_scroll()==scroll && is_source_region(g) && source_rendering(g)==rendering) lines.push_back(&g);
    std::stable_sort(lines.begin(),lines.end(),[](const Region *a,const Region *b) { return a->line<b->line; });
    return lines;
}

/* 2026-10-30 (user: "+- buttons next to the line on the annotator letting me advance one page in either direction.
 * With a hotkey, please."): the line before / after the source line in its scroll and rendering, or none at an end */
const Region *App::line_step_target(int dir) const
{
    const Region *original=ws_.find(source_line());
    if (!original || !is_source_region(*original)) return nullptr;
    auto lines=source_lines(original->display_scroll(),source_rendering(*original));
    auto at=std::find(lines.begin(),lines.end(),original);
    if (at==lines.end()) return nullptr;
    long i=(long)(at-lines.begin())+dir;
    return i>=0 && i<(long)lines.size()?lines[(size_t)i]:nullptr;
}

void App::step_line(int dir)
{
    if (const Region *target=line_step_target(dir)) open_region(target->name);
}

void App::panel_source()
{
    const Region *r=region(); std::string source=source_line();
    const Region *original=ws_.find(source);
    auto is_source=is_source_region;
    std::string scroll=original?original->display_scroll():r?r->display_scroll():"", open_name;
    std::string rendering=original?source_rendering(*original):"";
    if (original && is_source(*original)) {
        source_last_line_[rendering]=source;
        source_last_rendering_[scroll]=rendering;
    }
    ImGui::TextUnformatted("Scroll"); ImGui::SameLine(82*dpi_); ImGui::SetNextItemWidth(-1);
    bool scroll_open=ImGui::BeginCombo("##source_scroll",scroll.empty()?"Choose a scroll":scroll.c_str());
    if (!scroll_open) ui_mark("source_scroll");
    if (scroll_open) {
        for (const auto &name:ws_.source_scrolls()) {
            const Region *first=nullptr;
            for (const auto &g:ws_.regions) if (g.display_scroll()==name && is_source(g)) {
                if (!first || g.line<first->line) first=&g;
            }
            if (!first) continue;
            if (ImGui::Selectable(name.c_str(),name==scroll) && name!=scroll) {
                const Region *last=ws_.find(source_last_line_[source_last_rendering_[name]]);
                open_name=last && last->display_scroll()==name && is_source(*last)?last->name:first->name;
            }
            ui_mark("source_scroll:"+name);
        }
        ImGui::EndCombo();
    }
    std::vector<const Region*> lines=source_lines(scroll,rendering), variants;
    for (const auto &g:ws_.regions) if (g.display_scroll()==scroll && is_source(g)) {
        auto found=std::find_if(variants.begin(),variants.end(),[&](const Region *v) { return source_rendering(*v)==source_rendering(g); });
        if (found==variants.end()) variants.push_back(&g);
        else if (g.line<(*found)->line) *found=&g;
    }
    ImGui::TextUnformatted("Rendering"); ImGui::SameLine(82*dpi_); ImGui::SetNextItemWidth(-1);
    bool render_open=ImGui::BeginCombo("##source_rendering",original?rendering_caption(*original).c_str():"Choose a rendering");
    if (!render_open) ui_mark("source_rendering");
    if (render_open) {
        for (const Region *g:variants) {
            std::string key=source_rendering(*g);
            if (ImGui::Selectable((rendering_caption(*g)+"##"+key).c_str(),key==rendering) && key!=rendering) {
                const Region *last=ws_.find(source_last_line_[key]);
                open_name=last && is_source(*last) && source_rendering(*last)==key ? last->name : g->name;
            }
            ui_mark("source_rendering:"+key);
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s\n%s",key.c_str(),g->sheet.c_str());
        }
        ImGui::EndCombo();
    }
    auto caption=[](const Region &g) { return g.line>=0?"Line "+std::to_string(g.line+1):g.name; };
    const float step_w=ImGui::GetFrameHeight();           /* the square - / + buttons after the Line list */
    ImGui::TextUnformatted("Line"); ImGui::SameLine(82*dpi_);
    ImGui::SetNextItemWidth(-(2*step_w+2*ImGui::GetStyle().ItemSpacing.x));
    ImGui::BeginDisabled(lines.empty());
    bool line_open=ImGui::BeginCombo("##source_line",original?caption(*original).c_str():"Choose a line");
    if (!line_open) ui_mark("source_line");
    if (line_open) {
        for (const Region *g:lines) {
            if (ImGui::Selectable((caption(*g)+"##"+g->name).c_str(),g->name==source)) open_name=g->name;
            ui_mark("source_line:"+g->name);
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s\n%d x %d pixels",g->name.c_str(),g->width,g->height);
        }
        ImGui::EndCombo();
    }
    ImGui::EndDisabled();
    const struct { const char *label, *id, *tip; int dir; } steps[]={
        {"-##line_prev","source_line_prev","Previous line (Ctrl+PageUp)",-1},
        {"+##line_next","source_line_next","Next line (Ctrl+PageDown)",+1}};
    for (const auto &s:steps) {
        const Region *target=line_step_target(s.dir);
        ImGui::SameLine(); ImGui::BeginDisabled(!target);
        if (panel_button(s.label,s.id,ImVec2(step_w,0)) && target) open_name=target->name;
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
            ImGui::SetTooltip("%s%s",s.tip,target?("\n"+caption(*target)).c_str():"\nnone: the last line in this direction");
        ImGui::EndDisabled();
    }
    if (!open_name.empty()) open_region(open_name);
    std::string viewing="Source line";
    const CloseupInfo *shown=nullptr;
    for (const auto &c:closeups_) if (r && closeup_visible(c) && (c.preview==r->name || c.draft_preview==r->name ||
        std::find(c.previous.begin(),c.previous.end(),r->name)!=c.previous.end())) { shown=&c; break; }
    if (r && cu_view_region_!=r->name) {
        cu_view_region_=r->name;
        if (shown) { cu_focus_=shown->id;cu_filter_=0; }
    }
    if (shown) {
        viewing=closeup_title(*shown)+" / "+(r->name==shown->draft_preview?"CT draft (read-only)":
            r->name==shown->preview && shown->state=="staged"?"Checked preview":"Saved result");
    } else if (r && !r->exploration_id.empty()) viewing="Exploration / revision "+std::to_string(r->exploration_revision);
    else if (r && r->pipeline_readonly) viewing="Saved view (read-only)";
    ImGui::BeginChild("view_identity",ImVec2(0,ImGui::GetTextLineHeight()),ImGuiChildFlags_None,
                      ImGuiWindowFlags_NoScrollbar|ImGuiWindowFlags_NoScrollWithMouse);
    ImGui::Text("Viewing: %s",viewing.c_str());
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s",viewing.c_str());
    ImGui::EndChild();
    ImGui::BeginDisabled(!r || r->name==source || !original);
    if (panel_button("Back to source line","source")) return_to_line();
    ImGui::EndDisabled(); ImGui::SameLine(); ImGui::BeginDisabled(!shown);
    if (panel_button("Review result","source_review")) { cu_focus_=shown->id;panel_tab_=1;cu_new_=false; }
    ImGui::EndDisabled();
    /* Loading a different depth must not move the task tabs underneath a click. */
    ImGui::BeginChild("display_status",ImVec2(0,2*ImGui::GetTextLineHeight()),ImGuiChildFlags_None,
                      ImGuiWindowFlags_NoScrollbar|ImGuiWindowFlags_NoScrollWithMouse);
    ImGui::TextWrapped("%s",view_status().c_str());
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s",view_status().c_str());
    ImGui::EndChild();
}

void App::panel_closeup_actions(const CloseupInfo *c)
{
    int group=3; std::string status=c?closeup_status(*c,group):"Select a result below";
    bool checked=c && ws_.find(c->preview), draft=c && ws_.find(c->draft_preview);
    bool deciding=c && c->state!="accepted" && (c->accepted || cu_decided_.count(c->id) ||
        cu_rotation_jobs_.count(c->id) || c->orienting || c->state=="accepting" || c->state=="discarding");
    bool active_decision=false;
    if (c) for (const auto &j:orch_jobs_) if (j.has_tag(c->id) && (j.has_tag("accept") || j.has_tag("discard")) &&
        (j.state=="queued" || j.state=="running" || j.state=="held")) { deciding=true;active_decision=true; }
    bool retry_removal=c && c->state=="discarding" && group==2 && !active_decision;
    /* Fixed rows: selecting, opening, comparing and removing never move these controls. */
    ImGui::BeginChild("selected_result",ImVec2(0,3*ImGui::GetTextLineHeightWithSpacing()),ImGuiChildFlags_None,
                      ImGuiWindowFlags_NoScrollbar|ImGuiWindowFlags_NoScrollWithMouse);
    ImGui::TextUnformatted(c?closeup_title(*c).c_str():"No close-up selected");
    if (c) {
        ImGui::SameLine();
        if (ImGui::SmallButton(("ID "+closeup_short_id(c->id)).c_str())) ImGui::SetClipboardText(c->id.c_str());
        ui_mark("cu_copy_id");
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Copy full ID\n%s",c->id.c_str());
    }
    ImGui::TextUnformatted(c?closeup_operation_name(c->operation):"");
    /* a close-up and its snapped draft side by side, one Apply per side (2026-11-05, the user: "I need them *side by
       side* in the annotator, and it should let me accept one or the other"): on the operation's own line, so no control
       moves; Open preview opens the side by side by itself while both are undecided */
    const CloseupInfo *pair_u=nullptr, *pair_s=nullptr;
    if (const CloseupInfo *mate=c?snap_partner(*c):nullptr) {
        pair_u=c->operation=="snap"?mate:c;pair_s=c->operation=="snap"?c:mate;
        if (!ws_.find(pair_u->preview) || !ws_.find(pair_s->preview)) pair_u=pair_s=nullptr;
    }
    if (pair_u && pair_s) {
        ImGui::SameLine();
        bool open=compare_mode_ && pair_snapped_==pair_s->id;
        ImGui::BeginDisabled(open);
        ImGui::PushStyleColor(ImGuiCol_Button,ImVec4(.85f,.55f,.12f,1));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered,ImVec4(.95f,.65f,.2f,1));
        bool go=ImGui::SmallButton(open?"Side by side (open)":c->operation=="snap"?"Side by side with unsnapped":"Side by side with snapped");
        ImGui::PopStyleColor(2);
        ui_mark("cu_pair");
        ImGui::EndDisabled();
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
            ImGui::SetTooltip("The unsnapped close-up (left) and its snapped draft (right), linked; apply one of them.");
        if (go && !open) compare_pair_start(*pair_u,*pair_s);
    }
    ImGui::TextColored(closeup_color(group),"%s",status.c_str());
    ImGui::EndChild();
    float gap=ImGui::GetStyle().ItemSpacing.x, width=(ImGui::GetContentRegionAvail().x-2*gap)/3;
    ImGui::BeginDisabled(!checked && !draft);
    if (panel_button(checked?(c->accepted && c->state!="accepted"?"Open accepted preview":"Open preview"):draft?"Open CT draft":"Open preview","cu_open",ImVec2(width,30*dpi_))) {
        if (checked) closeup_review_open(*c);             /* the pair side by side, or ORIGINAL | CLOSE-UP */
        else closeup_open(*c,true);
    }
    ImGui::EndDisabled(); ImGui::SameLine(); ImGui::BeginDisabled(!c || !ws_.find(c->line));
    if (panel_button("Locate","cu_locate",ImVec2(width,30*dpi_))) closeup_locate(*c);
    ImGui::EndDisabled(); ImGui::SameLine(); ImGui::BeginDisabled(!c || c->comparison.empty());
    if (panel_button("Compare","cu_compare",ImVec2(width,30*dpi_))) compare_start(c->comparison);
    ImGui::EndDisabled();
    float half=(ImGui::GetContentRegionAvail().x-gap)/2;
    ImGui::TextUnformatted("Reading orientation");
    ImGui::BeginDisabled(!c || !checked || c->state!="staged" || deciding || c->imp_running);
    if(panel_button("Left 90","cu_rotate_left",ImVec2(width,28*dpi_))) closeup_rotate(*c,270);
    ImGui::SameLine();
    if(panel_button("180","cu_rotate_180",ImVec2(width,28*dpi_))) closeup_rotate(*c,180);
    ImGui::SameLine();
    if(panel_button("Right 90","cu_rotate_right",ImVec2(width,28*dpi_))) closeup_rotate(*c,90);
    ImGui::EndDisabled();
    /* Quadribbon repair... left the panel 2026-11-05 night (the user: "we should get rid of the quadribbon fix (for now,
       just remove from the UI) to disable it since it's not working"); its request path stays for a later return */
    /* one of a close-up | snapped pair only: the same papyrus is never applied twice */
    const CloseupInfo *twin=c?snap_partner(*c):nullptr;
    bool twin_applied=false;
    if (twin) {
        auto d=cu_decided_.find(twin->id);
        twin_applied=twin->accepted || twin->state=="accepted" || twin->state=="accepting" || (d!=cu_decided_.end() && d->second=="accept");
    }
    ImGui::BeginDisabled(!c || group!=0 || deciding || !ws_.find(c->line) || twin_applied);
    if (panel_button("Apply to line...","cu_accept",ImVec2(half,28*dpi_))) {
        confirm_closeup_="accept:"+c->id;ImGui::OpenPopup("Close-up decision");
    }
    ImGui::EndDisabled();
    if (twin_applied && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
        ImGui::SetTooltip("Its %s is already applied to this line; remove this one instead.",
                          c->operation=="snap"?"unsnapped close-up":"snapped draft");
    ImGui::SameLine(); ImGui::BeginDisabled(!c || (deciding && !retry_removal));
    if (panel_button(retry_removal?"Retry removal":"Remove...","cu_discard",ImVec2(half,28*dpi_))) {
        if (retry_removal) closeup_cmd({"discard",c->id},"finish removing close-up");
        else { confirm_closeup_="discard:"+c->id;ImGui::OpenPopup("Close-up decision"); }
    }
    ImGui::EndDisabled();
    ImGui::SetNextWindowSize(ImVec2(370*dpi_,0),ImGuiCond_Always);
    if (ImGui::BeginPopupModal("Close-up decision",nullptr,ImGuiWindowFlags_AlwaysAutoResize)) {
        bool accept=c && confirm_closeup_=="accept:"+c->id;
        if (!c || (confirm_closeup_!="discard:"+c->id && !accept)) ImGui::CloseCurrentPopup();
        else {
            ImGui::TextWrapped("%s",closeup_title(*c).c_str());
            ImGui::TextWrapped("%s",accept?"Apply this result to the line? The previous version is retained.":
                c->state=="accepted"?"Remove this entry and its box? The applied line stays as it is.":
                "Discard this close-up and remove its box? Any unfinished work will be stopped. The source line stays as it is.");
            const CloseupInfo *tw=accept?snap_partner(*c):nullptr;
            bool drop_twin=tw && !tw->accepted && tw->state!="accepted" && tw->state!="discarded" && !cu_decided_.count(tw->id);
            if (drop_twin)
                ImGui::TextWrapped("Its %s leaves Review (one of the pair only); its files are kept until Delete removed...",
                                   c->operation=="snap"?"unsnapped close-up":"snapped draft");
            if (panel_button(accept?"Apply this result":"Remove close-up","cu_confirm")) {
                if (accept) {
                    CloseupInfo mine=*c, other;
                    if (drop_twin) other=*tw;
                    closeup_step("accept",mine);
                    if (drop_twin && cu_decided_.count(mine.id)) closeup_step("discard",other);
                }
                else closeup_remove(*c);
                confirm_closeup_.clear();ImGui::CloseCurrentPopup();
            }
            ImGui::SameLine();if (panel_button("Not yet","cu_keep")) { confirm_closeup_.clear();ImGui::CloseCurrentPopup(); }
        }
        ImGui::EndPopup();
    }
}

/* + New: Align fibers + close-up of a whole chart, queued by clicking the chart on a strip line.  (The earlier choices --
   a drawn box, the entire line, a piece list, a saved submission area, and the close-up / align / repair operations --
   left the panel 2026-11-05 night; their close-ups stay under Review.) */
void App::panel_new_closeup()
{
    const Region *r=region();
    ImGui::TextWrapped("Click a chart on the line to queue Align fibers + close-up of the whole chart.");
    ui_mark("cu_pick");
    if (!r || loading_) ImGui::TextDisabled("Open a strip line to queue its charts.");
    else if (!chart_pick()) {
        ImGui::TextColored(ImVec4(1,.83f,.35f,1),"%s",!r->preview_id.empty() || r->pipeline_readonly?
            "This is a preview: go Back to source line to queue its charts.":"Charts are queued on a strip line.");
    } else {
        const ImVec2 mp=ImGui::GetIO().MousePos;
        const int under=chart_at(mp.x,mp.y);
        if (under>=0) {
            const Box b=workflow_piece_box(frags_,under,r->width,r->height);
            ImGui::Text("Under the mouse: chart %d (%d x %d px)",under,b.x1-b.x0,b.y1-b.y0);
        } else ImGui::TextDisabled("Point at a chart; it is outlined.");
    }
    ImGui::Separator();
    ImGui::TextWrapped("Each click queues one job, which appears under Review (Remove... there cancels it). A chart that "
                       "already has a close-up in progress, waiting for review or applied is not queued again.");
    ImGui::TextDisabled("Each close-up offers the original and its snapped version side by side; apply one.");
}

/* the chart under a screen point: a strip line's piece (not a close-up already packed into it) */
int App::chart_at(float sx, float sy) const
{
    const Region *r=region();
    if (!r || sx<cv_.vx || sx>=cv_.vx+cv_.vw || sy<cv_.vy || sy>=cv_.vy+cv_.vh) return -1;
    double x=0,y=0;
    cv_.to_image(sx,sy,x,y);
    int cx=(int)std::floor(x),cy=(int)std::floor(y);
    turn_point(r->turns,cx,cy);
    int under=-1;
    for (const Fragment &f:frags_)
        if (f.piece>=0 && f.closeup.empty() && cx>=f.crop.x0 && cx<f.crop.x1 && cy>=f.crop.y0 && cy<f.crop.y1) under=f.piece;
    return under;
}

bool App::chart_pick() const
{
    const Region *r=region();
    return panel_tab_==1 && cu_new_ && r && !loading_ && !region_retired_ && r->preview_id.empty() && !r->pipeline_readonly &&
           r->line>=0 && !compare_mode_ && review_cid_.empty();
}

/* a click on a chart in + New: Align fibers + close-up of its whole box (the pieces' box, at least 256 px a side, as
   "Select piece" made it), unless a close-up of the chart is already on its way, waiting for review or applied */
void App::closeup_queue_chart(int piece)
{
    const Region *r=region();
    if (!r || !chart_pick()) return;
    Box b=workflow_piece_box(frags_,piece,r->width,r->height);
    if (b.x1<=b.x0 || b.y1<=b.y0) { banner("No chart there.",true); return; }
    const int minimum=256;
    if (b.x1-b.x0<minimum) { int mid=(b.x0+b.x1)/2; b.x0=std::max(0,std::min(r->width-minimum,mid-minimum/2)); b.x1=std::min(r->width,b.x0+minimum); }
    if (b.y1-b.y0<minimum) { int mid=(b.y0+b.y1)/2; b.y0=std::max(0,std::min(r->height-minimum,mid-minimum/2)); b.y1=std::min(r->height,b.y0+minimum); }
    const std::string label="chart "+std::to_string(piece)+" ("+std::to_string(b.x1-b.x0)+" x "+std::to_string(b.y1-b.y0)+" px)";
    /* "this chart's close-up": one whose box covers at least half of the chart's, the share at which a close-up replaces a
       piece (drop_share 0.5) -- so an earlier drawn box around the chart counts too, and the papyrus is never queued twice */
    auto covers=[&b](const Box &q) {
        const double ix=std::max(0,std::min(b.x1,q.x1)-std::max(b.x0,q.x0)), iy=std::max(0,std::min(b.y1,q.y1)-std::max(b.y0,q.y0));
        return ix*iy>=.5*(double)(b.x1-b.x0)*(double)(b.y1-b.y0);
    };
    for (const PendingCloseup &p:cu_pending_)
        if (p.line==r->name && covers(p.rect) && !p.failed) { banner("The "+label+" is being queued already.",false); return; }
    for (const CloseupInfo &c:closeups_) {
        if (c.line!=r->name || !covers(c.rect) || !closeup_visible(c) || c.state=="failed" || c.state=="cancelled") continue;
        auto d=cu_decided_.find(c.id);
        if (d!=cu_decided_.end() && d->second=="discard") continue;
        int group=0;
        banner("The "+label+" already has a close-up: "+closeup_status(c,group)+". It is under Review.",false);
        return;
    }
    cu_operation_=2;                                      /* always Align fibers + close-up */
    std::string msg;
    const bool ok=closeup_request(b,msg);
    log_line(std::string(ok?"queued":"not queued")+": Align fibers + close-up of "+label+" on "+r->name+(ok?"":" -- "+msg));
    banner(ok?"Queued: Align fibers + close-up of the "+label+". It appears under Review.":msg,!ok);
}

void App::panel_closeup_detail(const CloseupInfo &c)
{
    int group; std::string status=closeup_status(c,group);
    bool done=c.state=="accepted" || c.state=="discarded";
    bool deciding=cu_decided_.count(c.id)>0 || c.state=="accepting" || c.state=="discarding";
    for (const auto &j:orch_jobs_) if (j.has_tag(c.id) && (j.has_tag("accept") || j.has_tag("discard")) &&
        (j.state=="queued" || j.state=="running" || j.state=="held")) deciding=true;
    bool checked=ws_.find(c.preview)!=nullptr, draft=ws_.find(c.draft_preview)!=nullptr;
    ImGui::TextWrapped("%s / %s",line_caption(c.line).c_str(),closeup_title(c).c_str());
    ImGui::TextDisabled("ID %s",closeup_short_id(c.id).c_str());
    ImGui::SameLine();
    if (ImGui::SmallButton("Copy full ID")) ImGui::SetClipboardText(c.id.c_str());
    ui_mark("cu_copy_id_detail");
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s",c.id.c_str());
    ImGui::TextUnformatted(closeup_operation_name(c.operation));
    if (c.operation=="snap")
        ImGui::TextWrapped("The same box's close-up with its surface snapped onto the papyrus face (label_snap). Open both "
                           "previews and apply the one that reads better; the other stays available.");
    ImGui::TextDisabled("%d x %d px selected",c.rect.x1-c.rect.x0,c.rect.y1-c.rect.y0);
    if(c.accepted && c.state!="accepted") {
        ImGui::TextWrapped("Decision saved; line update pending. Open the accepted preview to annotate the aligned result while the full line still shows its previous geometry.");
        bool updating=false;
        for(const auto &j:orch_jobs_)if(j.has_tag(c.id) && j.has_tag("accept") &&
                (j.state=="queued" || j.state=="running" || j.state=="held"))updating=true;
        if(!c.error.empty())ImGui::TextWrapped("%s",c.error.c_str());
        if(!updating && ImGui::Button("Retry strip update"))closeup_apply(c);
    }
    if (!checked && draft) {
        ImGui::TextWrapped("CT is available. A checked preview with ink is not ready.");
    } else if (!checked) ImGui::TextWrapped("No preview available yet.");
    if (checked && c.state=="staged")                     /* the preview's ink job runs after staging (2026-11-05) */
        for (const auto &j:orch_jobs_) if (j.has_tag(c.id) && j.has_tag("preview_maps") &&
                                          (j.state=="queued" || j.state=="running" || j.state=="held")) {
            ImGui::TextColored(ImVec4(1,.75f,.35f,1),"Ink for this preview is still being made (job %lld, %s); it appears by itself.",
                               (long long)j.id,j.state.c_str());
            break;
        }
    if (const CloseupInfo *mate=snap_partner(c)) {
        int g2=0;
        ImGui::TextDisabled("%s %s: %s",c.operation=="snap"?"Snapped from close-up":"Snapped twin",
                            closeup_short_id(mate->id).c_str(),closeup_status(*mate,g2).c_str());
    }
    if (checked && draft && ImGui::SmallButton("Open earlier CT draft")) closeup_open(c,true);
    if (group==2) {
        ImGui::TextWrapped("%s",(!c.cancel_error.empty()?c.cancel_error:!c.error.empty()?c.error:"Work stopped before the preview was ready. Completed files are kept.").c_str());
        if (!c.cancel_error.empty()) {
            bool removing=c.state=="discarding", busy=false;
            for (const auto &j:orch_jobs_) if (j.has_tag(c.id) && (j.has_tag("cancel") || j.has_tag("discard")) &&
                (j.state=="queued" || j.state=="running" || j.state=="held")) busy=true;
            ImGui::BeginDisabled(busy);
            if (ImGui::Button(removing?"Retry removal":"Retry cancellation")) closeup_cmd({removing?"discard":"cancel",c.id},"stop remaining workers");
            ImGui::EndDisabled();
        }
        else if (c.state=="staged") ImGui::TextWrapped("The checked result is not listed in the workspace. If it stays unavailable, regenerate a new draft below.");
        else if (!deciding && ImGui::Button("Retry unfinished work")) closeup_cmd({"retry",c.id},"resume close-up");
    }
    if (c.state=="cancelled" && c.cancel_error.empty() && ImGui::Button("Resume this close-up")) closeup_cmd({"retry",c.id},"resume close-up");
    if (group==1) {
        workflow_progress(c.progress,c.id);
        if (!done && !deciding && ImGui::Button("Stop work (keep results)")) closeup_cmd({"cancel",c.id},"stop work and keep results");
    }
    if (done) ImGui::TextWrapped("%s",c.state=="accepted"?"This result was applied. Saved versions can be opened below.":"This request was discarded. Completed results are kept.");
    if (ImGui::TreeNode("Regenerate / grow / saved versions")) {
        ImGui::SetNextItemWidth(100*dpi_);
        ImGui::InputFloat("extra context (mm)",&cu_grow_mm_,.5f,2.f,"%.1f"); cu_grow_mm_=std::clamp(cu_grow_mm_,0.f,20.f);
        ImGui::BeginDisabled(group==1 || deciding);
        if (ImGui::Button("Regenerate as a new close-up")) closeup_cmd({"regenerate",c.id,std::to_string(cu_grow_mm_)},"make a new draft");
        ImGui::EndDisabled();
        if (c.operation=="closeup" && !done && !deciding) {
            if (c.imp_running) { if (ImGui::Button("Stop improving")) closeup_cmd({"improve-stop",c.id},"stop improving"); }
            else if (group==0) {
                ImGui::SetNextItemWidth(80*dpi_); ImGui::InputFloat("hours to improve",&cu_improve_h_,0,0,"%.1f");
                cu_improve_h_=std::clamp(cu_improve_h_,.5f,24.f);
                if (ImGui::Button("Improve geometry")) closeup_cmd({"improve-job",c.id,std::to_string(cu_improve_h_)},"improve close-up");
            }
        }
        int n=0; for (const auto &previous:c.previous) if (ws_.find(previous)) {
            if (ImGui::Button(("Open previous line version "+std::to_string(++n)+"##"+previous).c_str())) open_region(previous);
        }
        if (!n) ImGui::TextDisabled("No saved line versions for this request.");
        ImGui::TreePop();
    }
    if (ImGui::TreeNode("Job details")) {
        ImGui::TextWrapped("%s\n%s",c.id.c_str(),closeup_now(c).c_str());
        ImGui::TextWrapped("Source pixels: x %d-%d, y %d-%d",c.rect.x0,c.rect.x1,c.rect.y0,c.rect.y1);
        std::string pieces; for (int p:c.drop) pieces+=(pieces.empty()?"":", ")+std::to_string(p);
        ImGui::TextWrapped("Pieces replaced on acceptance: %s",pieces.empty()?"none":pieces.c_str());
        if (c.share>=0) ImGui::Text("Source coverage: %.1f%%",100*c.share);
        if (!c.comparison_error.empty()) ImGui::TextWrapped("Comparison: %s",c.comparison_error.c_str());
        workflow_progress(c.progress,c.id); ImGui::TreePop();
    }
}

void App::panel_closeup_repair()
{
    const Region *r=region();
    ImGui::SeparatorText("Quadribbon repair");
    ImGui::TextWrapped("Draw a box around the stretching to repair, then start. The result appears here as a new close-up with Compare and Apply to line.");
    bool ready=r && r->name==cu_repair_region_ && !loading_ && !region_retired_;
    ImGui::BeginDisabled(!ready);
    if (panel_button("Draw repair area (C)","cu_repair_draw")) {
        cu_mode_=true;cand_mode_=cand_drag_=painting_=defect_mode_=false;stroke_end(false);
    }
    if (panel_button("Select entire close-up","cu_repair_whole")) workflow_selection(true);
    ImGui::EndDisabled();
    if (!ready) ImGui::TextWrapped("Opening the close-up...");
    else if (cu_mode_) ImGui::TextColored(ImVec4(1,.83f,.35f,1),"Drag on the close-up to select the repair area.");
    workflow_selection_panel();
    ImGui::TextWrapped("Repairs local flattening while preserving the original 3D material. Context expands as needed. Existing distortion elsewhere may remain.");
    if (panel_button("Back to close-up review","cu_repair_cancel")) {
        workflow_clear();cu_repair_id_.clear();cu_repair_region_.clear();
    }
}

void App::panel_closeups()
{
    if (!cu_repair_id_.empty()) { panel_closeup_repair();return; }
    const char *filters[]={"All results","Ready to review","In progress","Needs attention","History"};
    std::vector<const CloseupInfo*> visible;
    int counts[4]={};
    for (int group=0;group<4;group++) for (const auto &c:closeups_) {
        if (!closeup_visible(c)) continue;
        if (!cu_all_lines_ && !closeup_related(c)) continue;
        int g; closeup_status(c,g); if (g!=group) continue;
        counts[g]++;
        if (!cu_filter_ || cu_filter_==g+1) visible.push_back(&c);
    }
    const CloseupInfo *selected=nullptr;
    for (const auto *c:visible) if (c->id==cu_focus_) selected=c;
    if (!selected && !visible.empty()) { selected=visible[0];cu_focus_=selected->id; }
    float gap=ImGui::GetStyle().ItemSpacing.x, width=(ImGui::GetContentRegionAvail().x-3*gap)/4;
    if (panel_button("Review","cu_review",ImVec2(width,28*dpi_))) cu_new_=false;
    ImGui::SameLine();if (panel_button("+ New","cu_new",ImVec2(width,28*dpi_))) cu_new_=true;
    ImGui::BeginDisabled(cu_new_ || visible.size()<2);
    for (int direction:{-1,1}) {
        ImGui::SameLine();
        if (panel_button(direction<0?"Previous":"Next",direction<0?"cu_prev":"cu_next",ImVec2(width,28*dpi_))) {
            int at=0;for (size_t i=0;i<visible.size();i++) if (visible[i]->id==cu_focus_) at=(int)i;
            at=(at+direction+(int)visible.size())%(int)visible.size();selected=visible[at];cu_focus_=selected->id;
            if (ws_.find(selected->preview)) closeup_review_open(*selected);   /* as Open preview does (2026-11-05) */
            else if (ws_.find(selected->draft_preview)) closeup_open(*selected,true);
            else closeup_locate(*selected);
        }
    }
    ImGui::EndDisabled();
    if (cu_new_) { panel_new_closeup();return; }
    panel_closeup_actions(selected);
    bool all_lines=cu_all_lines_;
    if (ImGui::Checkbox("All lines",&all_lines)) closeup_scope(all_lines);
    ui_mark("cu_all_lines");ImGui::SameLine();
    ImGui::SetNextItemWidth(-1);
    ImGui::Combo("##result_filter",&cu_filter_,filters,5);
    if (!history_error_.empty()) {
        ImGui::TextWrapped("Some saved results are unavailable. Retrying; keeping loaded history.");
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s",history_error_.c_str());
    } else if (!history_loaded_) ImGui::TextWrapped("Loading close-ups and history...");
    ImGui::TextDisabled("%d ready   %d working   %d attention   %d past",counts[0],counts[1],counts[2],counts[3]);
    ImGui::SameLine();
    if (ImGui::SmallButton("Delete removed...")) {
        if (purge_.phase.empty() || purge_.phase=="done" || purge_.phase=="error") purge_begin();
        ImGui::OpenPopup("Delete removed close-ups");
    }
    ui_mark("cu_purge");
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Delete every removed close-up: its folders, its preview and the labels "
                                                  "drawn on it. Counts them first and asks.");
    purge_popup();
    float height=std::clamp(ImGui::GetContentRegionAvail().y*.55f,144*dpi_,290*dpi_);
    ImGui::BeginChild("result_list",ImVec2(0,height),ImGuiChildFlags_Borders);
    int last_group=-1;
    for (const auto *c:visible) {
        int group; std::string status=closeup_status(*c,group);
        if (group!=last_group) { ImGui::SeparatorText(filters[group+1]);last_group=group; }
        ImGui::PushID(c->id.c_str());
        ImVec2 pos=ImGui::GetCursorScreenPos(); float width=ImGui::GetContentRegionAvail().x;
        bool clicked=ImGui::Selectable("##result",c->id==cu_focus_,0,ImVec2(width,96*dpi_)); ui_mark("cu_row:"+c->id);
        if (clicked) { cu_focus_=c->id;selected=c;confirm_closeup_.clear(); }
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal)) ImGui::SetTooltip("%s\n%s\n%d x %d px\nFull ID: %s\nLocate shows this area on the source line.",
            line_caption(c->line).c_str(),status.c_str(),c->rect.x1-c->rect.x0,c->rect.y1-c->rect.y0,c->id.c_str());
        auto *draw=ImGui::GetWindowDrawList(); ImU32 color=ImGui::ColorConvertFloat4ToU32(closeup_color(group));
        draw->PushClipRect(pos,ImVec2(pos.x+width,pos.y+96*dpi_),true);
        draw->AddText(ImVec2(pos.x+7*dpi_,pos.y+3*dpi_),IM_COL32(236,239,244,255),closeup_title(*c).c_str());
        std::string activity=std::string(closeup_operation_name(c->operation))+" / "+status;
        draw->AddText(ImVec2(pos.x+7*dpi_,pos.y+23*dpi_),color,activity.c_str());
        std::string sub=cu_all_lines_?line_caption(c->line):c->id.size()>=18?
            c->id.substr(6,2)+"/"+c->id.substr(8,2)+"  "+c->id.substr(11,2)+":"+c->id.substr(13,2)+" UTC":"";
        std::string date=c->id.size()>=18?c->id.substr(6,2)+"/"+c->id.substr(8,2)+" "+c->id.substr(11,2)+":"+c->id.substr(13,2):"";
        float date_width=ImGui::CalcTextSize(date.c_str()).x;
        draw->AddText(ImVec2(pos.x+width-date_width-7*dpi_,pos.y+3*dpi_),IM_COL32(164,175,190,255),date.c_str());
        int w,h;auto boxes=closeup_locations(*c,w,h);double left=1,right=0;
        for (const auto &b:boxes) { left=std::min(left,(double)b.x0/w);right=std::max(right,(double)b.x1/w); }
        char area[100];std::snprintf(area,sizeof area,"%d-%d%% across  /  %d x %d px",(int)std::floor(100*left),
            (int)std::ceil(100*right),c->rect.x1-c->rect.x0,c->rect.y1-c->rect.y0);
        if (!cu_all_lines_) sub=area;
        sub="ID "+closeup_short_id(c->id)+"  /  "+sub;
        draw->AddText(ImVec2(pos.x+7*dpi_,pos.y+43*dpi_),IM_COL32(164,175,190,255),sub.c_str());
        closeup_minimap(*c,ImVec2(pos.x+7*dpi_,pos.y+66*dpi_),ImVec2(width-14*dpi_,24*dpi_),color);
        draw->PopClipRect(); ImGui::PopID();
    }
    if (visible.empty() && history_loaded_ && history_error_.empty()) {
        if (counts[0]+counts[1]+counts[2]+counts[3]>0) {
            ImGui::TextWrapped("No results match this filter.");
            if (panel_button("Show all results","cu_show_results")) cu_filter_=0;
        } else {
            ImGui::TextWrapped("%s",cu_all_lines_?"No close-ups saved in this workspace.":"No close-ups saved for this source line.");
        }
    }
    ImGui::EndChild();
    ImGui::BeginChild("result_details",ImVec2(0,0));
    ImGui::Checkbox("Boxes",&cu_show_boxes_); ImGui::SameLine(); ImGui::Checkbox("Earlier boxes",&cu_show_history_);
    ImGui::SameLine(); ImGui::Checkbox("Progress",&st_.pipeline_progress);
    for (const auto &p:cu_pending_) if (cu_all_lines_ || p.line==source_line())
        ImGui::TextWrapped("%s / %s: %s",closeup_operation_name(p.operation),p.failed?"Request failed":"Submitting",p.failed?p.error.c_str():line_caption(p.line).c_str());
    if (selected) {
        if (cu_details_id_!=selected->id) { ImGui::SetScrollY(0);cu_details_id_=selected->id; }
        ImGui::PushID(selected->id.c_str());panel_closeup_detail(*selected);ImGui::PopID();
    }
    ImGui::EndChild();
}

void App::panel()
{
    ImGuiIO &io = ImGui::GetIO();
    panel_w_ = 420 * dpi_;
    ImGui::SetNextWindowPos(ImVec2(0, 0));
    ImGui::SetNextWindowSize(ImVec2(panel_w_, io.DisplaySize.y));
    ImGui::Begin("Vesuvius annotator", nullptr, ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoCollapse |
                 ImGuiWindowFlags_NoBringToFrontOnFocus);
    const Region *r = region();
    bool up = false;
    std::vector<OrchJob> jobs;
    std::string oerr;
    orch_.snapshot(up, jobs, oerr);
    ui_targets_.clear();
    ui_disabled_.clear();
    panel_source();
    if (workflow_panel_target_) { panel_tab_=1;workflow_panel_target_=0; }
    if (panel_tab_==2) panel_tab_=1;                     /* 2 was Explore (removed): a saved sidebar_tab of 2 opens Close-ups */
    const char *tabs[]={"Annotate","Close-ups","","Tools"};
    float tab_width=(ImGui::GetContentRegionAvail().x-2*ImGui::GetStyle().ItemSpacing.x)/3;
    for (int i:{0,1,3}) {
        if (i) ImGui::SameLine();
        if (panel_tab_==i) ImGui::PushStyleColor(ImGuiCol_Button,ImVec4(.19f,.36f,.47f,1));
        bool pressed=panel_button(tabs[i],"tab:"+std::to_string(i),ImVec2(tab_width,32*dpi_));
        if (panel_tab_==i) ImGui::PopStyleColor();
        if (pressed) { panel_tab_=i;if (i==0) return_to_line(); }
    }
    ImGui::BeginChild(("task_content_"+std::to_string(panel_tab_)).c_str(),ImVec2(0,-50*dpi_),ImGuiChildFlags_None,
        panel_tab_==1 && !cu_new_ ? ImGuiWindowFlags_NoScrollbar|ImGuiWindowFlags_NoScrollWithMouse : 0);
    if (test_panel_scroll_ >= 0) { ImGui::SetScrollY(test_panel_scroll_); test_panel_scroll_ = -1; }
    ImGui::PushItemWidth(-110*dpi_);
    const bool area_panel_at_top=panel_tab_==3 && area_active_;
    if(panel_tab_==3) {if(area_panel_at_top)area_panel();else panel_chart_rotation();}
    if (panel_tab_==0) {
    if (ImGui::CollapsingHeader("View", ImGuiTreeNodeFlags_DefaultOpen)) {
        if (r) {
            ImGui::TextDisabled("%d x %d pixels / %d layers",r->width,r->height,r->depth);
            if (!r->no_train.empty()) ImGui::TextWrapped("Excluded from training: %s",r->no_train_name.c_str());
        }
        ImGui::TextWrapped("%s", view_status().c_str());
        if (ImGui::Button(st_.view.filter == "sheet" ? "Depth view (V)" : "CT page (V)")) toggle_depth();
        ImGui::SameLine();
        ImGui::TextDisabled("PgUp/PgDn or W/S");
        if (r) {
            int k = st_.view.k;
            if (ImGui::SliderInt("depth", &k, -r->centre, r->depth - 1 - r->centre, "%+d")) set_depth(k);
        }
        int mi = 0;
        while (mi < 5 && st_.view.mode != kModes[mi]) mi++;
        if (ImGui::Combo("mode", &mi, kModes, 5)) set_mode(kModes[mi]);
        int w = st_.view.w;
        if (ImGui::SliderInt("band +-", &w, 0, 8)) set_band(w);
        if (st_.view.filter == "sheet") ImGui::TextDisabled("Mode / band selection opens depth view.");
        ImGui::TextDisabled("Shift+A / Shift+D band  F filter  (D draws a defect)");
        int fi = 0;
        while (fi < 6 && st_.view.filter != kFilters[fi]) fi++;
        if (ImGui::Combo("filter", &fi, kFilterNames, 6)) { st_.view.filter = kFilters[fi]; request_view(); request_overlay(); }
        int ci = st_.view.contrast == "auto" ? 1 : 0;
        const char *cs[] = {"bake (0..255)", "auto (stack window)"};
        if (ImGui::Combo("contrast", &ci, cs, 2)) { st_.view.contrast = ci ? "auto" : "bake"; if (st_.view.filter == "raw") request_view(); }
        if (ImGui::Checkbox("CLAHE", &st_.view.clahe)) request_view();
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Study preset: local contrast, clip 2, 64-pixel tiles.\nUncheck for the original view. Applies to CT page and raw depth views.");
        ImGui::SliderFloat("gain", &st_.gain, 0.25f, 4.0f, "%.2f");
        ImGui::SliderFloat("offset", &st_.offset, -128.0f, 128.0f, "%.0f");
        if (ImGui::SmallButton("reset look")) { st_.gain = 1; st_.offset = 0; }
    }

    if (ImGui::CollapsingHeader("Ink map", ImGuiTreeNodeFlags_DefaultOpen)) {
        int depth = img_.view_spec.filter == "sheet" ? 0 : img_.view_spec.k;
        const MapItem *cur = resolve_overlay(img_.maps, st_.overlay, depth);
        bool has_base = resolve_overlay(img_.maps, "@base", depth) != nullptr;
        std::string preview = st_.overlay == "@ft" ? "@ft: newest fine-tune" : st_.overlay == "@base" ? base_overlay_label(img_.base_model, has_base, false) : cur ? cur->group + ": " + cur->label : "(none)";
        if (ImGui::BeginCombo("map", preview.c_str())) {
            if (ImGui::Selectable("(none)", st_.overlay.empty())) { st_.overlay.clear(); request_overlay(); }
            if (ImGui::Selectable("@ft: newest fine-tune (follows the depth)", st_.overlay == "@ft")) { st_.overlay = "@ft"; request_overlay(); }
            std::string base_item = base_overlay_label(img_.base_model, has_base, true) + ", follows the depth";
            if (ImGui::Selectable(base_item.c_str(), st_.overlay == "@base")) { st_.overlay = "@base"; request_overlay(); }
            std::string group;
            for (const MapItem &m : img_.maps) {
                if (m.group != group) { group = m.group; ImGui::SeparatorText(group.c_str()); }
                std::string label = m.label + "##" + m.id;
                if (ImGui::Selectable(label.c_str(), st_.overlay == m.id)) { st_.overlay = m.id; request_overlay(); }
            }
            ImGui::EndCombo();
        }
        if (cur && (st_.overlay == "@ft" || st_.overlay == "@base")) ImGui::TextDisabled("= %s", cur->label.c_str());
        ImGui::TextDisabled("T: base model <-> newest fine-tune   L: hide annotations");
        if (ovl_busy_) ImGui::TextColored(ImVec4(0.95f, 0.75f, 0.3f, 1), "loading the map...");
        if (ImGui::Checkbox("show (O)", &st_.overlay_on)) request_overlay();
        ImGui::SameLine();
        ImGui::Checkbox("map only (M)", &look_.solo);
        ImGui::SameLine();
        if (ImGui::Button("blink (B)")) blink_until_ = now_s() + 0.35;
        /* the map's look (the user, 2026-11-02 evening: "make it a toggle"), both on the linear levels; H flips it */
        if (ImGui::RadioButton("heat##ink_look", st_.heat)) st_.heat = true;
        ImGui::SameLine();
        if (ImGui::RadioButton("black on white (H)##ink_look", !st_.heat)) st_.heat = false;
        if (!st_.heat) ImGui::Combo("colours", &st_.cmap, kCmaps, 2);
        /* the map levelled (the user, 2026-11-09: "we should just level it"): display only, either look, the same levels */
        ImGui::Checkbox("level (G)##ink_level", &st_.level);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Takes the pedestal off saturated zones and keeps the strokes standing on it.\n"
                              "Display only: the map file, the labels and training are untouched.");
        if (st_.level && img_.level && img_.level->ready()) {
            ImGui::SameLine();
            ImGui::TextDisabled("up to %.1f log-odds off", (double)img_.level->max_excess);
        }
        ImGui::SliderFloat("opacity", st_.heat ? &st_.heat_opacity : &st_.opacity, 0.0f, 1.0f, "%.2f");
    }

    if (ImGui::CollapsingHeader("Labels", ImGuiTreeNodeFlags_DefaultOpen)) {
        if(r && r->line>=0 && !r->pipeline_readonly && r->preview_id.empty() && r->exploration_id.empty()) {
            bool rotated=std::any_of(cv_.layout.parts.begin(),cv_.layout.parts.end(),[](const LayoutPart &p){return p.rotation!=0;});
            bool aligned=st_.aligned_lines || rotated;
            ImGui::BeginDisabled(rotated);
            if(ImGui::Checkbox("Align charts in one row",&aligned)) { st_.aligned_lines=aligned;stroke_end(false);update_line_layout();fit(); }
            ImGui::EndDisabled();
            if(rotated && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))ImGui::SetTooltip("Rotated charts need the row layout to make room. Reset their rotations to show original positions.");
        }
        if (r && !r->preview_id.empty()) {
            ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1, 0.85f, 0.3f, 1));
            ImGui::TextWrapped("Preview: labels are kept with this result and carried into the line when you apply it. Review under Close-ups.");
            ImGui::PopStyleColor();
        }
        if (region_retired_ && r) {
            ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1, 0.5f, 0.4f, 1));
            ImGui::TextWrapped("%s was retired from the workspace: it no longer trains and painting is off. Its labels are kept. "
                               "Open a line from the list to go on.", r->name.c_str());
            ImGui::PopStyleColor();
        }
        if (labels_elsewhere_ && r) {
            ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1, 0.5f, 0.4f, 1));
            ImGui::TextWrapped("this line's stroke log changed outside this app: painting is off until you reload it");
            ImGui::PopStyleColor();
            if (ImGui::Button("reload this line")) open_region_impl(r->name, true);
        }
        bool p = painting_;
        if (ImGui::Checkbox("paint (P)", &p)) key_action('P');
        ImGui::SameLine();
        ImGui::Checkbox("show (L)", &st_.labels_on);
        ImGui::SameLine();
        ImGui::SetNextItemWidth(120 * dpi_);
        ImGui::SliderFloat("##labop", &st_.label_opacity, 0.0f, 1.0f, "%.2f");
        struct { const char *name; int cls; bool erase; ImVec4 col; } btn[] = {
            {"ink (1)", LAB_INK, false, ImVec4(1.0f, 0.16f, 0.24f, 1)},
            {"not ink (2)", LAB_NOTINK, false, ImVec4(0.16f, 0.82f, 1.0f, 1)},
            {"unsure (3)", LAB_UNSURE, false, ImVec4(1.0f, 0.86f, 0.16f, 1)},
            {"letter (5)", LAB_LETTER, false, ImVec4(70/255.0f, 235/255.0f, 130/255.0f, 1)},
        };
        for (int i = 0; i < 4; i++) {
            bool on = !erase_ && layer_ == LAYER_LABELS && st_.cls == btn[i].cls;
            if (i % 2) ImGui::SameLine(170 * dpi_);
            ImGui::PushStyleColor(ImGuiCol_Text, btn[i].col);
            if (ImGui::RadioButton(btn[i].name, on)) { erase_ = false; layer_ = LAYER_LABELS; st_.cls = btn[i].cls; }
            ui_mark("brush:" + std::to_string(btn[i].cls));
            ImGui::PopStyleColor();
            if (ImGui::IsItemHovered() && btn[i].cls == LAB_INK)
                ImGui::SetTooltip("Ink, including partial or uncertain letterforms. No automatic not-ink ring.");
            if (ImGui::IsItemHovered() && btn[i].cls == LAB_LETTER)
                ImGui::SetTooltip("Trace a complete, known letterform. Trains as ink with a surrounding not-ink ring (20-48 sheet pixels).");
        }
        if (layer_ == LAYER_LABELS && !erase_ && st_.cls == LAB_LETTER)
            ImGui::TextWrapped("Letter: complete known form; surrounding not-ink ring in training.");
        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.75f, 0.45f, 1.0f, 1));
        if (ImGui::RadioButton("bad pixels (4)", !erase_ && layer_ == LAYER_BAD)) { erase_ = false; layer_ = LAYER_BAD; }
        ImGui::PopStyleColor();
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("geometry too distorted to read: out of training (labels dropped, input zeroed)\n"
                              "and out of the maps (no prediction there). Shift+E erases them; E erases ink labels.");
        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.9f, 0.9f, 0.9f, 1));
        if (ImGui::RadioButton("erase ink labels (E)", erase_ && layer_ == LAYER_LABELS)) { erase_ = true; layer_ = LAYER_LABELS; }
        ImGui::SameLine();
        if (ImGui::RadioButton("erase bad pixels (Shift+E)", erase_ && layer_ == LAYER_BAD)) { erase_ = true; layer_ = LAYER_BAD; }
        ImGui::PopStyleColor();
        if (bad_->is_open()) {
            size_t bn[LAB_COUNT];
            bad_->counts(bn);
            if (bn[1]) { ImGui::SameLine(); ImGui::TextDisabled("%zu bad px", bn[1]); }
        }
        if (r) {                                          /* the distortion suggestion (ann_distort) */
            ImGui::BeginDisabled(dist_.busy || !bad_->is_open() || region_retired_ || (r && !r->preview_id.empty()));
            if (ImGui::Button("suggest bad pixels (distortion)")) distort_run();
            ImGui::EndDisabled();
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
                ImGui::SetTooltip("where this line's geometry is stretched or sheared (its tifxyz cells), as amber stripes:\n"
                                  "nothing is excluded until you accept it into the bad pixels (then E trims it).\n"
                                  "The first time on a line reads its tifxyz from the disk: minutes on D:; then it is kept.");
            ImGui::SameLine();
            ImGui::SetNextItemWidth(100 * dpi_);
            ImGui::SliderFloat("##dsens", &dist_.sens, 0.5f, 2.0f, "x%.2f");
            if (ImGui::IsItemDeactivatedAfterEdit() && dist_.level && dist_.gen == region_gen_ && !dist_.busy) distort_run();
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("sensitivity: the stretch (0.50) and shear (0.35) thresholds are divided by it;\n"
                                  "x1 is the calibration on the PHerc0211 piece 2012 edit against your marks");
            if (dist_.busy) {
                const int d = dist_.done->load(), t = dist_.total->load();
                const std::string what = t > 0 ? "piece " + std::to_string(d) + " of " + std::to_string(t) : dist_.status;
                ImGui::ProgressBar(t > 0 ? (float)d / (float)t : 0.0f, ImVec2(-70 * dpi_, 0), what.c_str());
                ImGui::SameLine();
                if (ImGui::Button("cancel##dist")) dist_.cancel->store(true);
            } else if (!dist_.status.empty()) {
                ImGui::TextWrapped("%s", dist_.status.c_str());
            }
            if (!dist_.busy && dist_.sug_px > 0) {
                if (ImGui::Button("accept all")) distort_accept(false);
                ImGui::SameLine();
                if (ImGui::Button("accept in view")) distort_accept(true);
                ImGui::SameLine();
                if (ImGui::Button("drop##dist")) distort_drop();
            }
        }
        ImGui::SliderFloat("brush ([ / ])", &st_.brush, 1.0f, 60.0f, "%.0f px");
        bool lok = labels_->is_open();
        ImGui::BeginDisabled(!lok);
        if (ImGui::Button("undo (Ctrl+Z)")) do_undo(false);
        ImGui::SameLine();
        if (ImGui::Button("redo (Ctrl+Y)")) do_undo(true);
        ImGui::SameLine();
        ImGui::TextDisabled("%zu strokes", lok ? labels_->undo_steps() : (size_t)0);
        if (!confirm_clear_) { if (ImGui::Button("clear this line...")) confirm_clear_ = true; }
        else {
            ImGui::TextColored(ImVec4(1, 0.5f, 0.4f, 1), "move every label of this line to labels/cleared?");
            if (ImGui::Button("yes, clear")) {
                std::string msg;
                bool ok = labels_->clear(msg);                /* the files move on the writer thread */
                message(msg, !ok);
                confirm_clear_ = false;
                if (ok && r) {
                    for (auto &lv : pyr_.lv) std::fill(lv.begin(), lv.end(), (uint8_t)0);
                    label_layer_.upload_box(gpu_, pyr_.lv, 0, 0, r->width, r->height);
                }
            }
            ImGui::SameLine();
            if (ImGui::Button("keep them")) confirm_clear_ = false;
        }
        ImGui::EndDisabled();
        if (lok) {
            size_t c[LAB_COUNT];
            labels_->counts(c);
            ImGui::TextDisabled("ink %zu px  letter %zu", c[LAB_INK], c[LAB_LETTER]);
            ImGui::TextDisabled("not ink %zu  unsure %zu  %s", c[LAB_NOTINK], c[LAB_UNSURE],
                                labels_->dirty() || labels_->write_backlog() ? "(saving...)" : "(saved)");
        }
    }

    if (ImGui::CollapsingHeader("Defects (D)", ImGuiTreeNodeFlags_DefaultOpen)) defect_panel();

    } // Annotate
    if (panel_tab_==3) {
        panel_handoff(up);
        ImGui::Checkbox("Live intermediate previews",&st_.live_previews);
        ImGui::Checkbox("Pipeline progress details",&st_.pipeline_progress);
        if (ImGui::CollapsingHeader("All workspace views (advanced)")) {
            for (const Region &g:ws_.regions) {
                if (!st_.live_previews && g.pipeline_kind=="ct") continue;
                bool hidden=false;
                for (const auto &c:closeups_) if (!closeup_visible(c) && (g.name==c.preview || g.name==c.draft_preview)) hidden=true;
                if (hidden) continue;
                if (ImGui::Selectable(g.name.c_str(),r && r->name==g.name)) open_region(g.name);
                if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s\n%d x %d pixels",g.note.c_str(),g.width,g.height);
            }
        }
    if (ImGui::CollapsingHeader("Submission (First Letters)", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::TextDisabled("rule: >= 10 legible letters within ONE 4 cm2 area (a maximum)");
        if(!area_panel_at_top)area_panel();
        if (r && !area_active_) {
            std::string vs;
            double um = voxel_for(r->scroll, vs);
            if (um > 0) ImGui::TextDisabled("%s: %.3f um per pixel (%s)", r->scroll.c_str(), um, vs.c_str());
            else {
                ImGui::TextColored(ImVec4(1, 0.8f, 0.2f, 1), "%s: voxel size unknown (%s)", r->scroll.c_str(), vs.c_str());
                ImGui::InputFloat("voxel um", &voxel_override_, 0.0f, 0.0f, "%.3f");
            }
        }
        ImGui::BeginDisabled(!r);
        bool cm = cand_mode_;
        if (ImGui::Checkbox("draw a candidate (Q)", &cm)) { cand_mode_ = cm; cand_drag_ = false; if (cm) { painting_ = defect_mode_ = false; stroke_end(false); } }
        ImGui::SameLine();
        ImGui::Checkbox("square (Shift)", &cand_square_);
        ImGui::EndDisabled();
        if (cand_mode_) ImGui::TextDisabled("drag a rectangle on the line; Esc to stop");
        const std::vector<Candidate> &cl = cands_.list();
        auto candidate_scroll = [&](const Candidate &c) {
            const Region *g = c.scroll.empty() ? ws_.find(c.region) : nullptr;
            return g ? g->scroll : c.scroll;
        };
        std::set<std::string> candidate_scrolls;
        for (const auto &name : ws_.scrolls()) if (!name.empty()) candidate_scrolls.insert(name);
        for (const Candidate &c : cl) {
            std::string name = candidate_scroll(c);
            if (!name.empty()) candidate_scrolls.insert(name);  /* include retired lines and scrolls */
        }
        if (!cand_scroll_filter_.empty()) candidate_scrolls.insert(cand_scroll_filter_);
        ImGui::TextUnformatted("Candidates by scroll");
        ImGui::SetNextItemWidth(-1);
        bool filter_open = ImGui::BeginCombo("##candidate_scroll", cand_scroll_filter_.empty() ? "All scrolls" : cand_scroll_filter_.c_str());
        if (!filter_open) ui_mark("candidate_scroll");
        if (filter_open) {
            if (ImGui::Selectable("All scrolls", cand_scroll_filter_.empty())) { cand_scroll_filter_.clear(); confirm_remove_.clear(); }
            ui_mark("candidate_scroll:all");
            for (const auto &name : candidate_scrolls) {
                if (ImGui::Selectable(name.c_str(), name == cand_scroll_filter_)) { cand_scroll_filter_ = name; confirm_remove_.clear(); }
                ui_mark("candidate_scroll:" + name);
            }
            ImGui::EndCombo();
        }
        auto matches_scroll = [&](const Candidate &c) { return cand_scroll_filter_.empty() || candidate_scroll(c) == cand_scroll_filter_; };
        const size_t shown = (size_t)std::count_if(cl.begin(), cl.end(), matches_scroll);
        if (!cands_loaded_) ImGui::TextDisabled("loading the candidates...");
        else if (cl.empty()) ImGui::TextDisabled("no candidate yet");
        else {
            ImGui::TextDisabled("Showing %zu of %zu candidates", shown, cl.size());
            if (!shown) ImGui::TextDisabled("No candidates for this scroll.");
        }
        if (cands_pending_ > 0) ImGui::TextDisabled("saving the candidates...");
        else if (cands_failed_) ImGui::TextColored(ImVec4(1, 0.5f, 0.4f, 1), "the candidates are not saved yet: retrying");
        std::string remove_id;
        for (const Candidate &c : cl) {
            if (!matches_scroll(c)) continue;
            ImGui::PushID(c.id.c_str());
            ImVec4 col = c.voxel_um <= 0 ? ImVec4(1, 0.8f, 0.2f, 1) : c.within_rule() ? ImVec4(0.3f, 0.92f, 0.4f, 1) : ImVec4(1, 0.35f, 0.35f, 1);
            if (!c.polygon.empty()) ImGui::TextColored(col,"%s  polygon %.4f cm2  %d letters%s",c.region.c_str(),c.area_cm2,c.letters_inside,
                c.voxel_um<=0?"  unmeasured":!c.within_rule()?"  OVER 4 cm2":c.beauty_ready()?"  ready":"  draft");
            else if (c.voxel_um > 0) ImGui::TextColored(col, "%s  %.2f x %.2f mm  %.3f cm2 %s", c.region.c_str(), c.width_mm, c.height_mm, c.area_cm2, c.within_rule() ? "OK" : "> 4!");
            else ImGui::TextColored(col, "%s  %d x %d px (voxel size unknown)", c.region.c_str(), c.width_px, c.height_px);
            const bool gone = !ws_.find(c.region);           /* its line was retired from the workspace */
            ImGui::TextDisabled("  papyrus inside %.3f cm2, %zu piece%s, %s%s", c.papyrus_cm2, c.pieces.size(), c.pieces.size() == 1 ? "" : "s",
                                c.created.substr(0, 16).c_str(), gone ? "  (line retired)" : "");
            ImGui::BeginDisabled(gone);
            if (ImGui::SmallButton("show")) {
                if (!r || r->name != c.region) { pending_center_region_ = c.region; pending_center_ = c.display; open_region(c.region); }
                else center_on(c.display);
            }
            ui_mark("candidate_show:" + c.id);
            ImGui::EndDisabled();
            ImGui::SameLine();
            bool can_refine=r&&r->name==c.region&&area_geometry_current(c);
            ImGui::BeginDisabled(!can_refine);
            if(ImGui::SmallButton("resize region"))area_start(&c,true);
            ui_mark("candidate_resize:"+c.id);
            ImGui::SameLine();
            if(ImGui::SmallButton("refine perimeter"))area_start(&c);
            ImGui::EndDisabled();
            if(ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)&&!can_refine)
                ImGui::SetTooltip("Open this line first. If its source geometry changed, draw a new perimeter on the current papyrus.");
            ImGui::SameLine();
            if (confirm_remove_ != c.id) {
                if (ImGui::SmallButton("remove...")) confirm_remove_ = c.id;
                ui_mark("candidate_remove:" + c.id);
            }
            else {
                if (ImGui::SmallButton("yes, remove it")) remove_id = c.id;
                ui_mark("candidate_remove_confirm:" + c.id);
                ImGui::SameLine();
                if (ImGui::SmallButton("keep")) confirm_remove_.clear();
                ui_mark("candidate_keep:" + c.id);
            }
            ImGui::PopID();
        }
        if (!remove_id.empty()) {
            std::string err;
            if (cands_.remove(remove_id, err)) {
                cands_save();
                message("candidate removed (kept in the file's \"removed\" list): " + cands_.path());
            } else {
                message("could not remove the candidate: " + err, true);
            }
            confirm_remove_.clear();
        }
    }

    } // Tools / submission

    if (panel_tab_==1) panel_closeups();
    if (panel_tab_==3) {
    if (ImGui::CollapsingHeader("Repack source sheet (advanced)")) {
        /* 2026-10-24 (the user): a chart of the wrong orientation turned 90 degrees, every chart of the sheet shuffled
         * to make room: scripts/ink/chart_turn.py (the sheet re-planned by sheet_strip --repack, its lines rebuilt as
         * windows, base maps and labels projected onto the same papyrus, the old packs kept in region_history) */
        const bool on_sheet = r && !r->sheet.empty() && r->line >= 0 && r->preview_id.empty();
        const int shown = turn_piece_ >= 0 ? turn_piece_ : hover_piece_;
        const bool known = shown >= 0 && std::any_of(frags_.begin(), frags_.end(), [&](const Fragment &f) { return f.piece == shown; });
        if (!on_sheet) ImGui::TextDisabled("open a sheet's line and point at a chart");
        else if (!known) ImGui::TextDisabled("point the mouse at a chart of %s", r->sheet.c_str());
        else {
            int piece = shown;
            ImGui::Text("chart (strip piece) %d of %s (the last one pointed at)", piece, r->sheet.c_str());
            ImGui::BeginDisabled(!up);
            if (ImGui::Button("turn 90 deg clockwise")) { turn_piece_ = piece; turn_rot_ = 90; turn_flip_ = false; ImGui::OpenPopup("Turn chart"); }
            ImGui::SameLine();
            if (ImGui::Button("turn 90 deg counter-clockwise")) { turn_piece_ = piece; turn_rot_ = 270; turn_flip_ = false; ImGui::OpenPopup("Turn chart"); }
            ImGui::SameLine();
            if (ImGui::Button("mirror left-right")) { turn_piece_ = piece; turn_rot_ = 0; turn_flip_ = true; ImGui::OpenPopup("Turn chart"); }
            ImGui::EndDisabled();
            if (!up) ImGui::TextDisabled("start the orchestrator to re-pack a sheet");
            if (ImGui::BeginPopupModal("Turn chart", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
                ImGui::TextWrapped("Turn chart %d of %s %s and re-pack the sheet?\n\nEvery line of the sheet is rebuilt in a minute or two: "
                                   "its charts shuffle to make room, labels and base maps follow their papyrus, and the previous packs are "
                                   "kept in the workspace's region_history. Accepted close-ups on the turned chart are detached and "
                                   "wait for a new close-up.", turn_piece_, r->sheet.c_str(),
                                   turn_flip_ ? "mirrored left-right" : turn_rot_ == 90 ? "90 degrees clockwise" : "90 degrees counter-clockwise");
                if (ImGui::Button("turn it")) { chart_turn_submit(r, turn_piece_, turn_rot_, turn_flip_); turn_piece_ = -1; ImGui::CloseCurrentPopup(); }
                ImGui::SameLine();
                if (ImGui::Button("keep it as it is")) { turn_piece_ = -1; ImGui::CloseCurrentPopup(); }
                ImGui::EndPopup();
            }
        }
        for (const OrchJob &j : jobs)
            if (j.has_tag("chart_turn") && (j.state == "queued" || j.state == "running" || j.state == "held"))
                ImGui::TextDisabled("re-packing: #%lld %s (%s)", (long long)j.id, j.name.c_str(), j.state.c_str());
    }
    if (ImGui::CollapsingHeader("Models and jobs", ImGuiTreeNodeFlags_DefaultOpen)) {
        std::string scroll = r ? r->scroll : "";
        bool running = false;
        for (const OrchJob &j : jobs)
            if (j.has_tag("retrain") && j.has_tag(scroll) && (j.state == "queued" || j.state == "running" || j.state == "held")) running = true;
        ImGui::BeginDisabled(!up || !r || running);
        if (ImGui::Button(("retrain " + scroll).c_str())) submit_model_job("retrain", scroll);
        ImGui::EndDisabled();
        ImGui::SameLine();
        ImGui::BeginDisabled(!up);
        if (ImGui::Button("base maps")) submit_model_job("basemaps", "");
        ImGui::EndDisabled();
        if (running) ImGui::TextDisabled("a retrain of %s is queued or running", scroll.c_str());
#ifdef _WIN32
        if (!up) ImGui::TextDisabled("start the orchestrator to run models (scripts\\orchestrator\\start_orchestrator.bat)");
#else
        if (!up) ImGui::TextDisabled("start the orchestrator to run models (scripts/orchestrator/start_orchestrator.sh)");
#endif
        for (const OrchJob &j : jobs) {
            ImVec4 col = j.state == "running" ? ImVec4(0.3f, 0.85f, 0.4f, 1) : j.state == "queued" || j.state == "held" ? ImVec4(0.9f, 0.7f, 0.3f, 1)
                       : j.state == "succeeded" ? ImVec4(0.6f, 0.65f, 0.7f, 1) : ImVec4(0.95f, 0.4f, 0.35f, 1);
            ImGui::TextColored(col, "#%lld %s", (long long)j.id, j.state.c_str());
            ImGui::SameLine();
            ImGui::TextWrapped("%s", j.name.c_str());
            if (!j.stage.empty() || !j.status.empty()) ImGui::TextWrapped("  %s%s%s", j.stage.c_str(), j.stage.empty() || j.status.empty() ? "" : ": ", j.status.c_str());
            if (j.progress >= 0) ImGui::ProgressBar((float)j.progress, ImVec2(-1, 4 * dpi_), "");
            ImGui::TextDisabled("  %s", j.summary.c_str());
            if (ImGui::IsItemHovered() && !j.last_line.empty()) ImGui::SetTooltip("%s", j.last_line.c_str());
        }
    }

    ImGui::TextDisabled("drawing on %s%s", gpu_.adapter_name.c_str(), gpu_note_.c_str());
    if (adapters_.size() > 1) {
        std::string cur = st_.gpu.empty() ? "the monitor's card" : st_.gpu;
        ImGui::SetNextItemWidth(220 * dpi_);
        if (ImGui::BeginCombo("draw on (next start)", cur.c_str())) {
            if (ImGui::Selectable("the monitor's card", st_.gpu.empty())) st_.gpu.clear();
            for (const std::string &a : adapters_)
                if (ImGui::Selectable(a.c_str(), st_.gpu == a)) st_.gpu = a;
            ImGui::EndCombo();
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("A card that CUDA jobs keep busy can stall the canvas; the other card draws it at the cost of one copy per frame.");
    }
    } // Tools
    ImGui::PopItemWidth();
    ImGui::EndChild();
    ImGui::Separator();
    ImGui::TextColored(up?ImVec4(.35f,.89f,.65f,1):ImVec4(1,.67f,.35f,1),"%s",up?"Jobs connected":"Jobs offline");
    if (ImGui::IsItemHovered() && !oerr.empty()) ImGui::SetTooltip("%s",oerr.c_str());
    ImGui::SameLine();
    if (ImGui::SmallButton("Dashboard")) open_url("http://127.0.0.1:" + std::to_string(orch_.port()) + "/");
    if (loading_) ImGui::TextWrapped("%s",busy_text_.c_str());
    else if (!msg_.empty()) {
        ImGui::TextUnformatted(msg_.substr(0,62).c_str());
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s",msg_.c_str());
    }
    ImGui::End();
    if (compare_mode_ && !pair_snapped_.empty()) compare_pair_window();
    else if (!compare_mode_ && !review_cid_.empty()) review_window();
    else if (compare_mode_) {
        ImGui::SetNextWindowPos(ImVec2(panel_w_+16*dpi_,42*dpi_),ImGuiCond_Always);
        ImGui::Begin("Before / after",nullptr,ImGuiWindowFlags_AlwaysAutoResize|ImGuiWindowFlags_NoMove|ImGuiWindowFlags_NoSavedSettings);
        if (ImGui::RadioButton("Split",compare_mode_==2)) compare_mode_=2;
        ImGui::SameLine();if (ImGui::RadioButton("Blink",compare_mode_==1)) compare_mode_=1;
        ImGui::SameLine();if (panel_button("Close comparison","compare_close")) compare_stop();
        ImGui::Checkbox("Highlight coverage changes",&compare_changes_);
        ImGui::PushTextWrapPos(ImGui::GetCursorPosX()+360*dpi_);
        if (compare_busy_) ImGui::TextUnformatted(compare_layer_.ready()?"Updating Before; previous image stays visible.":"Loading Before...");
        if (!compare_note_.empty()) ImGui::TextWrapped("%s",compare_note_.c_str());
        if (!compare_error_.empty()) ImGui::TextWrapped("%s",compare_error_.c_str());
        ImGui::PopTextWrapPos();
        ImGui::End();
    }
}

void App::frame()
{
    ++ui_frames_;
    double t0 = now_s();
    uint64_t pf0 = page_faults();
    trail_.clear();
    gpu_take_upload_ms();
    drain_ui();
    double t1 = now_s();
    periodic();
    run_script();
    double t2 = now_s();
#ifdef _WIN32
    ImGui_ImplDX11_NewFrame();
    ImGui_ImplWin32_NewFrame();
#else
    glfw_imgui_new_frame();
#endif
    if (test_offscreen_ && test_hover_) {
        ImGui::GetIO().AddMousePosEvent(test_mouse_.x,test_mouse_.y);test_hover_=false;
        need_frames_ = std::max(need_frames_, 3);
    }
    if (test_offscreen_ && test_click_) {
        ImGui::GetIO().AddMousePosEvent(test_mouse_.x,test_mouse_.y);
        ImGui::GetIO().AddMouseButtonEvent(0,test_click_==2);test_click_--;
    }
    if (test_offscreen_ && test_drag_) {                  /* one step a frame, as a hand moves the mouse */
        const float s = test_drag_ >= 4 ? 0.0f : test_drag_ == 3 ? 0.5f : 1.0f;
        ImGui::GetIO().AddMousePosEvent(test_drag_a_.x + (test_drag_b_.x - test_drag_a_.x) * s, test_drag_a_.y + (test_drag_b_.y - test_drag_a_.y) * s);
        if (test_drag_ == 4) ImGui::GetIO().AddMouseButtonEvent(0, true);
        if (test_drag_ == 1) ImGui::GetIO().AddMouseButtonEvent(0, false);
        test_drag_--;
        need_frames_ = std::max(need_frames_, 3);
    }
    if (test_offscreen_ && test_key_frames_) {
        if (test_key_ctrl_ && test_key_frames_ == 2) ImGui::GetIO().AddKeyEvent(ImGuiMod_Ctrl, true);
        ImGui::GetIO().AddKeyEvent(test_key_, test_key_frames_ == 2);
        if (test_key_ctrl_ && test_key_frames_ == 1) ImGui::GetIO().AddKeyEvent(ImGuiMod_Ctrl, false);
        if (test_key_frames_ == 2 && test_key_char_) ImGui::GetIO().AddInputCharacter(test_key_char_);
        test_key_frames_--;
        need_frames_ = std::max(need_frames_, 3);
    }
    ImGui::NewFrame();
    double ta = now_s();
    ImGuiIO &io = ImGui::GetIO();
    cv_.vx = panel_w_;
    cv_.vy = 0;
    cv_.vw = std::max(1.0f, io.DisplaySize.x - panel_w_);
    cv_.vh = std::max(1.0f, io.DisplaySize.y);
    panel();
    defect_form_window();
    if(compare_mode_==2) {
        if(orig_.on && orig_show_ && !pair_snapped_.empty()) {cv_.vw/=3.0f;cv_.vx+=2*cv_.vw;}   /* ORIGINAL | CLOSE-UP | SNAPPED */
        else {cv_.vw*=.5f;cv_.vx+=cv_.vw;}
    }
    else if(!review_cid_.empty() && orig_.on && orig_show_) {cv_.vw*=.5f;cv_.vx+=cv_.vw;}           /* ORIGINAL | CLOSE-UP */
    double tb = now_s();
    xsec_panel();
    double tc = now_s();
    handle_keys();
    canvas_input();
    compare_view();
    review_tick();
    orig_view();
    double td = now_s();
    canvas_overlays();
    ImGui::Render();
    double t3 = now_s();
    look_.gain = st_.gain;
    look_.offset = st_.offset;
    look_.overlay = st_.overlay_on && !img_.overlay_path.empty() && now_s() >= blink_until_;
    look_.heat = st_.heat;
    look_.level = st_.level;
    look_.overlay_opacity = st_.heat ? st_.heat_opacity : st_.opacity;
    look_.cmap = st_.cmap;
    look_.ink_lo = img_.ink_lv[0]; look_.ink_hi = img_.ink_lv[1];
    look_.ct_lo = img_.ct_lv[0]; look_.ct_hi = img_.ct_lv[1];
    look_.ovl_mask = img_.view_spec.filter == "sheet" || img_.view_spec.filter == "raw";
    look_.labels = st_.labels_on;
    look_.label_opacity = st_.label_opacity;
    base_.finish_uploads(gpu_);
    overlay_layer_.finish_uploads(gpu_);
    FrameFingerprint fingerprint;
    fingerprint.add(gpu_content_version());
    fingerprint.add(gpu_.width()); fingerprint.add(gpu_.height()); fingerprint.add(gpu_.scale());
    fingerprint.canvas(cv_, look_);
    fingerprint.add(compare_mode_); fingerprint.add(compare_positioned_);
    if (compare_mode_) {
        fingerprint.canvas(compare_viewport_, look_);
        fingerprint.add(compare_mode_ == 1 && ((int)(now_s()*1.4)%2) != 0);
        fingerprint.add(orig_.on && orig_show_);
        if (orig_.on && orig_show_) fingerprint.canvas(orig_.viewport, look_);
    }
    if (!review_cid_.empty()) {                           /* a single close-up's ORIGINAL | CLOSE-UP */
        fingerprint.add(orig_.on && orig_show_); fingerprint.add(orig_.loading);
        if (orig_.on && orig_show_) fingerprint.canvas(orig_.viewport, look_);
    }
    fingerprint.imgui(*ImGui::GetDrawData());
    const bool draw = force_redraw_ || !fingerprint.reusable || !pending_capture_.empty() ||
                      fingerprint.value != last_frame_fingerprint_;
    double t4 = now_s();
    if (draw) {
        gpu_.begin_frame(0.11f, 0.12f, 0.14f);
        compare_draw();
#ifdef _WIN32
        ImGui_ImplDX11_RenderDrawData(ImGui::GetDrawData());
#else
        glfw_imgui_render();
#endif
    }
    double t_cap = 0;
    if (!pending_capture_.empty()) {                      /* the scripted tests' screenshots: not counted as frame time */
        double c0 = now_s();
        std::string err;
        if (!gpu_.save_png(pending_capture_, err)) log_line("capture failed: " + err);
        else log_line("captured " + pending_capture_);
        pending_capture_.clear();
        t_cap = now_s() - c0;
    }
    double t5 = now_s();
    if (draw) {
        gpu_.present(true);
        ++rendered_frames_;
        last_frame_fingerprint_ = fingerprint.value;
        force_redraw_ = false;
    }
    double t6 = now_s();
    double ms = (t6 - t0 - t_cap) * 1000;
    frame_max_ms_ = std::max(frame_max_ms_, ms);
    if (ms > kSlowFrameMs && t6 - last_slow_log_ > 2.0) {
        last_slow_log_ = t6;
        char b[512];
        std::snprintf(b, sizeof b, "slow frame %.0f ms: posted work %.0f, checks+script %.0f, imgui frame %.0f, panel %.0f, cross-sections %.0f, "
                      "keys+input %.0f, overlays+render %.0f, mips %.0f, draw %.0f, present %.0f | gpu uploads %.0f ms, page faults %llu | %s",
                      ms, (t1 - t0) * 1000, (t2 - t1) * 1000, (ta - t2) * 1000, (tb - ta) * 1000, (tc - tb) * 1000, (td - tc) * 1000,
                      (t3 - td) * 1000, (t4 - t3) * 1000, (t5 - t4 - t_cap) * 1000, (t6 - t5) * 1000, gpu_take_upload_ms(),
                      (unsigned long long)(page_faults() - pf0), trail_.empty() ? "no action" : trail_.c_str());
        log_line(b);
    }
}

int App::run(HINSTANCE inst, int show)
{
    g_app = this;
#ifdef _WIN32
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
#endif
    st_.load();
    panel_tab_=st_.sidebar_tab;cu_focus_=st_.closeup_focus;cu_operation_=2;   /* always Align fibers + close-up (2026-11-05) */
#ifdef _WIN32
    WNDCLASSEXW wc = {sizeof wc};
    wc.style = CS_CLASSDC;
    wc.lpfnWndProc = wndproc_thunk;
    wc.hInstance = inst;
    wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
    wc.hIcon = LoadIcon(nullptr, IDI_APPLICATION);
    wc.lpszClassName = L"VesuviusAnnotator";
    RegisterClassExW(&wc);
#else
    (void)inst;
    (void)show;
#endif
    /* ANNOTATOR_TEST_OFFSCREEN=1: an agent's test run opens far off the screen, never activated or saved (the user
     * saw a test window open on 2026-10-07) */
    const char *offscreen = std::getenv("ANNOTATOR_TEST_OFFSCREEN");
    test_offscreen_ = offscreen && std::atoi(offscreen) == 1;
    int test_width=1800,test_height=1000;
    if (test_offscreen_) if (const char *size=std::getenv("ANNOTATOR_TEST_SIZE")) {
        int w=0,h=0;if (std::sscanf(size,"%dx%d",&w,&h)==2 && w>=800 && h>=600) { test_width=w;test_height=h; }
    }
    std::string err;
#ifdef _WIN32
    hwnd_ = CreateWindowExW(test_offscreen_ ? WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW : 0, wc.lpszClassName, L"Vesuvius annotator",
                            WS_OVERLAPPEDWINDOW, test_offscreen_ ? -20000 : st_.win_x, test_offscreen_ ? -20000 : st_.win_y,
                            test_offscreen_ ? test_width : st_.win_w, test_offscreen_ ? test_height : st_.win_h, nullptr, nullptr, inst, nullptr);
    if (!hwnd_) return 1;
#else
    GlfwWindowSpec spec;
    spec.title = "Vesuvius annotator";
    spec.x = st_.win_x;
    spec.y = st_.win_y;
    spec.w = test_offscreen_ ? test_width : st_.win_w;
    spec.h = test_offscreen_ ? test_height : st_.win_h;
    spec.maximized = st_.maximized;
    spec.offscreen = test_offscreen_;
    hwnd_ = glfw_open(spec, err);
    if (!hwnd_) {
        std::fprintf(stderr, "annotator: %s\n", err.c_str());
        log_line_now("start: no window: " + err);
        return 1;
    }
    {
        int fw = 0, fh = 0;
        float fs = 1;
        glfw_drawable_size(hwnd_, fw, fh, fs);
        gpu_.resize(fw, fh, fs);
    }
#endif
    const char *test_gpu = test_offscreen_ ? std::getenv("ANNOTATOR_TEST_GPU") : nullptr;
    std::string prefer = test_gpu ? test_gpu : st_.gpu;
    adapters_ = gpu_adapter_names();
    if (!gpu_.init(hwnd_, err, prefer) || !canvas_.init(gpu_, err)) {
#ifdef _WIN32
        MessageBoxW(hwnd_, widen("Direct3D 11: " + err).c_str(), L"Vesuvius annotator", MB_ICONERROR);
#else
        std::fprintf(stderr, "annotator: OpenGL: %s\n", err.c_str());
        log_line_now("start: OpenGL: " + err);
        glfw_close(hwnd_);
#endif
        return 1;
    }
#ifdef _WIN32
    ShowWindow(hwnd_, test_offscreen_ ? SW_SHOWNOACTIVATE : st_.maximized ? SW_SHOWMAXIMIZED : show);
    UpdateWindow(hwnd_);
    dpi_ = GetDpiForWindow(hwnd_) / 96.0f;
#else
    dpi_ = glfw_content_scale(hwnd_);
#endif
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO &io = ImGui::GetIO();
    io.IniFilename = nullptr;
    ImGui::StyleColorsDark();
    ImGuiStyle &style = ImGui::GetStyle();
    style.WindowRounding = 0;
    style.FrameRounding = 3;
    style.ScaleAllSizes(dpi_);
#ifdef _WIN32
    if (file_exists("C:\\Windows\\Fonts\\segoeui.ttf")) io.Fonts->AddFontFromFileTTF("C:\\Windows\\Fonts\\segoeui.ttf", 16.0f * dpi_);
    ImGui_ImplWin32_Init(hwnd_);
    ImGui_ImplDX11_Init(gpu_.device(), gpu_.context());
#else
    std::string font = ui_font_path();
    if (!font.empty()) io.Fonts->AddFontFromFileTTF(font.c_str(), 16.0f * dpi_);
    glfw_imgui_init(hwnd_);
#endif
    loader_.start();
    viewer_.start();
    saver_.start();
    decisions_.start();
    history_writer_.start([this](const std::string &error) {
        log_line("history decision retry: "+error);
        ui_post([this,error]{banner("Decision saved. History refresh needs attention: "+error,true);});
    });
    distorter_.start();
    orch_.start(hwnd_);
    watch_th_ = std::thread([this] { watch_loop(); });
    history_th_ = std::thread([this] { history_loop(); });
    if (test_offscreen_)                                  /* the scripted test of a stalled disk */
        if (const char *sw = std::getenv("ANNOTATOR_TEST_SLOW_WRITES_MS")) {
            labels_set_test_write_delay(std::atoi(sw));
            test_slow_ms_ = std::max(0, std::atoi(sw));
        }
    root_ = find_repo_root();
    set_path_root(root_);
    {
        std::string merr;                                     /* the machine file: which card the jobs ask for */
        if (orch::machine_load(root_, machine_, merr)) log_line("machine file: " + merr + " (jobs will ask for any card)");
        log_line(orch::machine_summary(machine_));
        set_path_map(machine_.path_map);                  /* data paths written on another machine (ann_platform.h) */
    }
    if (gpu_.fell_back) gpu_note_ = " (" + prefer + " could not draw)";
    if (st_.migrated) log_line("settings: the view reset once to the sheet page with the map at 0.55 (the ink audit's look; user 2026-10-09, engine q)");
    log_line("start: GPU " + gpu_.adapter_name + " (" + std::to_string(gpu_.adapter_vram >> 20) + " MB)" + (prefer.empty() ? "" : ", preferred " + prefer + (gpu_.fell_back ? " (fell back)" : "")) + ", repo " + root_ +
             (test_offscreen_ ? ", off-screen test run" : ""));
    const char *test_ws = test_offscreen_ ? std::getenv("ANNOTATOR_TEST_WORKSPACE") : nullptr;
    {
        std::string text;
        Json handoff;
        if ((read_file(join_path(root_, "configs/ink/handoff.local.json"), text) ||
             read_file(join_path(root_, "configs/ink/handoff.json"), text)) && !orch::json_parse(text, handoff)) {
            std::string folder = local_path(handoff.str("folder"), root_);
            std::snprintf(handoff_path_, sizeof(handoff_path_), "%s", folder.c_str());
        }
    }
    const char *test_script = test_offscreen_ ? std::getenv("ANNOTATOR_TEST_SCRIPT") : nullptr;
    if (test_script) {
        std::string text;
        if (read_file(test_script, text)) {
            for (size_t at = 0; at < text.size();) {
                size_t nl = text.find('\n', at);
                if (nl == std::string::npos) nl = text.size();
                script_.lines.push_back(text.substr(at, nl - at));
                at = nl + 1;
            }
            script_.active = true;
            log_line("test script " + std::string(test_script) + ": " + std::to_string(script_.lines.size()) + " lines");
        }
    }
    if (test_ws && *test_ws) { ws_dir_ = test_ws; open_workspace(); }
    else if (!workspace_dir_from_config(root_, ws_dir_, err)) message(err, true);
    else open_workspace();
    bool done = false;
    double last_frame_at = -1.0;
    while (!done) {
#ifdef _WIN32
        MSG msg;
        while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
            if (msg.message == WM_QUIT) done = true;
            if (msg.message != (UINT)kWakeMsg) need_frames_ = std::max(need_frames_, 3);
        }
        if (done) break;
#else
        bool input = false;
        if (!glfw_pump(hwnd_, input)) break;
        if (input) need_frames_ = std::max(need_frames_, 3);
        if (glfw_take_wake()) need_frames_ = std::max(need_frames_, 2);
        if (glfw_take_refresh()) { force_redraw_ = true; need_frames_ = std::max(need_frames_, 1); }
        int fw = 0, fh = 0;
        float fs = 1;
        glfw_drawable_size(hwnd_, fw, fh, fs);
        if (fw > 0 && fh > 0 && (fw != gpu_.width() || fh != gpu_.height() || fs != gpu_.scale())) {
            gpu_.resize(fw, fh, fs);
            need_frames_ = 3;
        }
#endif
        /* Swaps are not a clock: Linux compositors/software renderers may not
         * block on vsync, and unchanged frames do not swap at all. Input gets
         * 60 Hz, background progress 10 Hz, quiet housekeeping 2 Hz. */
        bool busy = loading_ || view_busy_ || ovl_busy_ || now_s() < blink_until_ + 0.1;
        double interval = (need_frames_ > 0 || live_.active || panning_) ? 1.0/60.0 : busy ? 0.1 : 0.5;
        double remaining = last_frame_at + interval - now_s();
        if (remaining <= 0) {
            last_frame_at = now_s();
            frame();
            if (need_frames_ > 0) need_frames_--;
        } else {
#ifdef _WIN32
            MsgWaitForMultipleObjects(0, nullptr, FALSE, (DWORD)std::ceil(remaining*1000), QS_ALLINPUT);
#else
            glfw_wait(remaining);
#endif
        }
    }
#ifdef _WIN32
    WINDOWPLACEMENT wp = {sizeof wp};
    if (!test_offscreen_ && GetWindowPlacement(hwnd_, &wp)) {
        st_.maximized = wp.showCmd == SW_SHOWMAXIMIZED;
        st_.win_x = wp.rcNormalPosition.left; st_.win_y = wp.rcNormalPosition.top;
        st_.win_w = wp.rcNormalPosition.right - wp.rcNormalPosition.left; st_.win_h = wp.rcNormalPosition.bottom - wp.rcNormalPosition.top;
    }
#else
    if (!test_offscreen_) glfw_placement(hwnd_, st_.win_x, st_.win_y, st_.win_w, st_.win_h, st_.maximized);
#endif
    if (!test_offscreen_) { st_.sidebar_tab=panel_tab_;st_.closeup_focus=cu_focus_;st_.closeup_operation=cu_operation_;st_.save(); }
    view_cancel_->store(true);
    {
        std::lock_guard<std::mutex> lk(watch_mu_);
        watch_.quit = true;
        watch_.labels.reset();
    }
    watch_cv_.notify_all();
    if (watch_th_.joinable()) watch_th_.join();
    if (history_th_.joinable()) history_th_.join();
    std::shared_ptr<Labels> lab = labels_;
    std::shared_ptr<Labels> badl = bad_;
    auto loaded = labels_loaded_;
    auto preview_lease=std::move(preview_lease_);
    saver_.post([lab, badl, loaded, preview_lease] {
        if (loaded.valid()) loaded.wait();
        lab->close(); badl->close();
    });
    defect_flush_on_exit();                               /* the defect changes not in the file yet */
    decisions_.stop();
    history_writer_.stop();
    orch_.stop();
    compare_cancel_->store(true);
    dist_.cancel->store(true);                            /* a geometry read in flight ends at its next piece */
    distorter_.stop();
    loader_.stop();
    viewer_.stop();
    saver_.stop();                                        /* the last masks are written before the process ends */
#ifdef _WIN32
    ImGui_ImplDX11_Shutdown();
    ImGui_ImplWin32_Shutdown();
#else
    glfw_imgui_shutdown();
#endif
    ImGui::DestroyContext();
    base_.release();
    overlay_layer_.release();
    overlay_level_.release();
    label_layer_.release();
    compare_layer_.release();
    xsec_release();
    canvas_.shutdown();
    gpu_.shutdown();
#ifndef _WIN32
    glfw_close(hwnd_);
#endif
    return 0;
}

#ifdef _WIN32
/* a crash leaves a line in the log and a minidump next to it (for the agent who reads annotator.log) */
static LONG WINAPI crash_filter(EXCEPTION_POINTERS *ep)
{
    char b[160];
    std::snprintf(b, sizeof b, "CRASH: exception 0x%08lx at %p", ep && ep->ExceptionRecord ? ep->ExceptionRecord->ExceptionCode : 0ul,
                  ep && ep->ExceptionRecord ? ep->ExceptionRecord->ExceptionAddress : nullptr);
    log_line_now(b);
    std::string path = join_path(app_data_dir("VesuviusAnnotator"), "crash_" + std::to_string(GetCurrentProcessId()) + ".dmp");
    HANDLE f = CreateFileW(widen(path).c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f != INVALID_HANDLE_VALUE) {
        MINIDUMP_EXCEPTION_INFORMATION mi = {GetCurrentThreadId(), ep, FALSE};
        MiniDumpWriteDump(GetCurrentProcess(), GetCurrentProcessId(), f, MiniDumpWithIndirectlyReferencedMemory, ep ? &mi : nullptr, nullptr, nullptr);
        CloseHandle(f);
        log_line_now("CRASH: minidump " + path);
    }
    return EXCEPTION_CONTINUE_SEARCH;
}

#endif

int annotator_main(void *hinstance, int show)
{
#ifdef _WIN32
    SetUnhandledExceptionFilter(crash_filter);
#else
    install_crash_log(log_line_now);                      /* a fatal signal: its line and a backtrace in annotator.log */
#endif
    int rc = 0;
    {
        App app;
        rc = app.run((HINSTANCE)hinstance, show);
    }
    log_line("exit: clean (" + std::to_string(rc) + ")");
    log_shutdown();
    return rc;
}

/* ---- selftest -------------------------------------------------------------------- */

int annotator_selftest(const std::string &scratch)
{
    int fails = 0;
    make_dirs(scratch);
    fails += io_selftest(scratch);
    fails += history_selftest(scratch);
    fails += workspace_selftest(scratch);
    fails += labels_selftest(scratch);
    fails += view_selftest(scratch);
    fails += candidates_selftest(scratch);
    fails += defects_selftest(scratch);
    fails += layout_selftest();
    fails += level_selftest();
    fails += distort_selftest(scratch);
    fails += platform_selftest(scratch);
    int f2 = 0;
    {   /* Stable polls perform no reads; atomic updates, missing files, broken
         * writes and removed history entries must still be discovered. */
        JsonPollCache cache;
        std::string path = join_path(scratch, "poll.json");
        auto poll = [&]() { cache.begin_scan(); const Json *j = cache.read(path); cache.end_scan(); return j; };
        remove_file(path);
        f2 += poll() != nullptr;
        f2 += !write_atomic(path, "{\"state\":\"requested\"}");
        const Json *j = poll();
        f2 += !j || j->str("state") != "requested";
        uint64_t reads = cache.reads();
        for (int i = 0; i < 5; ++i) poll();
        f2 += cache.reads() != reads;
        f2 += !write_atomic(path, "{\"state\":\"accepted\"}");
        j = poll(); f2 += !j || j->str("state") != "accepted";
        f2 += !write_atomic(path, "{broken");
        j = poll(); f2 += !j || j->str("state") != "accepted";
        reads = cache.reads(); poll(); f2 += cache.reads() != reads + 1;
        f2 += !write_atomic(path, "{\"state\":\"discarded\"}");
        j = poll(); f2 += !j || j->str("state") != "discarded";
        cache.begin_scan(); cache.end_scan();             /* its directory disappeared */
        reads = cache.reads(); poll(); f2 += cache.reads() != reads + 1;
        remove_file(path); f2 += poll() != nullptr;
        f2 += !write_atomic(path, "{\"state\":\"new\"}");
        j = poll(); f2 += !j || j->str("state") != "new";
    }
    f2 += closeup_short_id("cu20261025T193810Z_a35e86")!="a35e86";
    f2 += closeup_short_id("cu20261025T193810Z_A35E86")!="A35E86";
    f2 += closeup_short_id("cu20261025T193810Z")!="cu20261025T193810Z";
    f2 += closeup_short_id("cu_other_line")!="cu_other_line";
    f2 += closeup_short_id("cu20261025T193810Z_ghijkl")!="cu20261025T193810Z_ghijkl";
    /* 2026-11-20: a lock wait is labelled a lock wait, while it runs and when it was all that failed */
    f2 += closeup_stage_phase("Waiting for its turn at closeups.lock, held by pid 1 since 06:38:36 UTC (30 s)")!="Waiting for the sheet lock";
    f2 += closeup_stage_phase("Waiting for another workspace writer (30 s)")!="Waiting for the sheet lock";
    f2 += closeup_stage_phase("Writing into the sheet volume (one close-up at a time)")!="Writing into the sheet";
    f2 += !closeup_stage_phase("Placement: the window's new material against the neighbouring pieces").empty();
    f2 += !closeup_stage_phase("Got its turn at closeups.lock after 300 s").empty();
    f2 += !closeup_lock_failure("D:\\x\\closeups.lock: still locked after 900 s");
    f2 += !closeup_lock_failure("x: gave up waiting for this lock after 900 s (held by pid 1); the step itself did not fail");
    f2 += closeup_lock_failure("Coverage check failed. This CT draft cannot be applied to the source line.");
    Json submit_reply;
    f2 += submitted_job_id(201,"{\"id\":42}",submit_reply)!=42;
    f2 += submitted_job_id(200,"{\"id\":11094,\"duplicate\":true,\"state\":\"running\"}",submit_reply)!=11094;
    f2 += submitted_job_id(200,"{\"id\":42}",submit_reply)!=-1;
    f2 += submitted_job_id(200,"{\"duplicate\":true}",submit_reply)!=-1;
    f2 += submitted_job_id(201,"bad json",submit_reply)!=-1;
    f2 += submitted_job_id(409,"{\"id\":42,\"duplicate\":true}",submit_reply)!=-1;
    /* the label pyramid: OR mips, turned pieces, a live stroke and a refresh from the codes */
    const int W = 37, H = 23;
    std::vector<uint8_t> codes((size_t)W * H, 0);
    codes[(size_t)3 * W + 5] = LAB_INK;
    codes[(size_t)20 * W + 30] = LAB_UNSURE;
    std::vector<Turn> turns{{28, 18, 34, 23, TURN_ROT180, 1}};
    LabelPyr p;
    p.build(codes.data(), nullptr, nullptr, W, H, turns);
    /* (30, 20) is inside the rot180 piece: shown at (28 + 34 - 1 - 30, 18 + 23 - 1 - 20) = (31, 20) */
    f2 += p.lv[0][(size_t)3 * W + 5] != 1 || p.lv[0][(size_t)20 * W + 31] != 4 || p.lv[0][(size_t)20 * W + 30] != 0;
    f2 += p.lv.back().size() != 1 || p.lv.back()[0] != (1 | 4);
    std::vector<Run> runs{{10, 2, 6}};
    p.set_runs(runs, 7, 2);
    f2 += p.lv[0][(size_t)10 * W + 4] != 2 || !(p.lv.back()[0] & 2);
    p.refresh(codes.data(), nullptr, nullptr, turns, 0, 0, W, H);
    f2 += p.lv[0][(size_t)10 * W + 4] != 0 || (p.lv.back()[0] & 2);
    /* the bad-pixel layer: bit 8 beside the class bits, through the turns; a class stroke keeps it, a bad erase drops it */
    std::vector<uint8_t> bad((size_t)W * H, 0);
    bad[(size_t)3 * W + 5] = 1;                           /* on the ink pixel */
    bad[(size_t)20 * W + 30] = 1;                         /* inside the rot180 piece -> shown at (31, 20) */
    p.refresh(codes.data(), bad.data(), nullptr, turns, 0, 0, W, H);
    f2 += p.lv[0][(size_t)3 * W + 5] != (1 | 8) || p.lv[0][(size_t)20 * W + 31] != (4 | 8) || !(p.lv.back()[0] & 8);
    std::vector<Run> over{{3, 4, 6}};
    p.set_runs(over, 7, 2);                               /* a not-ink stroke over it: bad kept */
    f2 += p.lv[0][(size_t)3 * W + 5] != (2 | 8);
    p.set_runs(over, 8, 0);                               /* a bad-pixel erase: the class kept */
    f2 += p.lv[0][(size_t)3 * W + 5] != 2;
    /* the suggestion: bit 16 from its crop-frame mask through the turns; tiled runs set and clear it with the mips */
    std::vector<uint8_t> sg((size_t)W * H, 0);
    sg[(size_t)20 * W + 30] = 1;                          /* inside the rot180 piece -> shown at (31, 20) */
    p.refresh(codes.data(), nullptr, sg.data(), turns, 0, 0, W, H);
    f2 += p.lv[0][(size_t)20 * W + 31] != (4 | 16) || !(p.lv.back()[0] & 16);
    std::vector<Run> sr{{20, 31, 31}};
    std::vector<Box> tb = p.set_runs_tiled(sr, 16, 0);
    f2 += p.lv[0][(size_t)20 * W + 31] != 4 || (p.lv.back()[0] & 16) || tb.size() != 1;
    tb = p.set_runs_tiled(sr, 8 | 16, 8);                 /* accepted: bad on, suggestion off */
    f2 += p.lv[0][(size_t)20 * W + 31] != (4 | 8) || !(p.lv.back()[0] & 8);
    p.set_runs(sr, 7 | 32, code_bits(LAB_LETTER));
    f2 += p.lv[0][(size_t)20 * W + 31] != (32 | 8) || !(p.lv.back()[0] & 32);
    p.set_runs(sr, 7 | 32, 0);  /* erasing a letter preserves the independent bad-pixel layer */
    f2 += p.lv[0][(size_t)20 * W + 31] != 8 || (p.lv.back()[0] & 32);
    auto rows = display_rows(turns, 19, 21);              /* crop rows 19..20 land on display rows 20..21 in the piece */
    f2 += rows.size() != 2 || rows[1].first != 20 || rows[1].second != 22;
    /* the overlay choice follows the depth and the newest run */
    std::vector<MapItem> maps(4);
    maps[0].id = "ft:R_k+00_base_readerv2bq";
    maps[1].id = "ft:R_k+00_ftall-r07_readerv2bq";
    maps[2].id = "ft:R_k+00_ftall-r12_readerv2bq";
    maps[3].id = "ft:R_k+02_ftall-r12_readerv2bq";
    const MapItem *m = resolve_overlay(maps, "@ft", 0);
    f2 += !m || m->id != maps[2].id;
    m = resolve_overlay(maps, "@ft", 2);
    f2 += !m || m->id != maps[3].id;
    m = resolve_overlay(maps, "@base", 5);
    f2 += !m || m->id != maps[0].id;
    /* the picker names the base model this line was read with, or says there is none */
    f2 += base_overlay_label("TM3 (G12k, turn-masked both sides)", true, false) != "@base: base model (TM3)";
    f2 += base_overlay_label("TM3 (G12k, turn-masked both sides)", true, true) != "@base: base model (TM3 (G12k, turn-masked both sides))";
    f2 += base_overlay_label("G12k", true, false) != "@base: base model (G12k)";
    f2 += base_overlay_label("G12k", false, false) != "@base: base model (no base map yet)";
    f2 += base_overlay_label("", true, false) != "@base: base model (checkpoint not recorded)";
    MapItem preview;preview.id="map:ink";
    std::vector<MapItem> preview_maps{preview};
    f2 += resolve_overlay(preview_maps,"@ft",3)==nullptr || resolve_overlay(preview_maps,"@base",0)==nullptr;
    f2 += resolve_overlay(preview_maps,"",0)!=nullptr || resolve_overlay(preview_maps,"missing",0)!=nullptr;
    maps.push_back(preview);m=resolve_overlay(maps,"@ft",2);
    f2 += !m || m->id!=maps[3].id; // a real fine-tune still wins over the preview fallback
    /* the orchestrator job of a retrain: the explorer's ft_command, owned by the annotator, on the card the machine
     * file's "annotation" role names (pro6000 here), or any card without a machine file */
    Workspace ws;
    ws.dir = "D:\\ws";
    ws.ft_script = "scripts/ink/readerv2_annotate.py";
    ws.ft_args = {"run"};
    orch::MachineFile mach;
    std::string merr;
    f2 += orch::machine_parse("{\"gpus\": [{\"name\": \"pro6000\", \"index\": 1}, {\"name\": \"pro4000\", \"index\": 0}],"
                              " \"roles\": {\"annotation\": \"pro6000\", \"explain\": \"pro4000\"}}", mach, merr) != 0;
    Json spec = model_job("D:\\root", ws, "retrain", "PHerc0211", orch::machine_role_gpu(mach, "annotation"));
    const Json *argv = spec.get("argv");
    f2 += !argv || argv->a.size() != 7 || argv->a[1].s != join_path("D:\\root", "scripts\\ink\\readerv2_annotate.py") || argv->a[2].s != "run" ||
          argv->a[6].s != "PHerc0211" || spec.str("owner") != "annotator" || !spec.get("resources") ||
          spec.get("resources")->str("gpu") != "pro6000";
    Json spec_any = model_job("D:\\root", ws, "basemaps", "", orch::machine_role_gpu(orch::MachineFile(), "annotation"));
    f2 += !spec_any.get("resources") || spec_any.get("resources")->str("gpu") != "any" || spec_any.get("argv")->a[2].s != "basemaps";
    ws.ft_script = "scripts/ink/ink_round.py";
    ws.ft_args = {"submit"};
    Json dispatch = model_job("D:\\root", ws, "retrain", "PHerc1203", "pro6000");
    f2 += !dispatch.get("resources") || dispatch.get("resources")->str("gpu") != "none" ||
          dispatch.get("resources")->num("mem_gb") != 1 || dispatch.get("argv")->a[2].s != "submit";
    std::fprintf(stderr, "  ann_app selftest: %s\n", f2 ? "FAIL" : "ok");
    fails += f2;
    fails += workflow_selftest(scratch);
    std::fprintf(stderr, "annotator selftest: %d failure(s)\n", fails);
    return fails;
}

}  // namespace ann
