#include "si_app.h"

#include "si_busted.h"
#include "si_data.h"
#include "si_render.h"
#include "si_turnmask.h"

#include "../annotator/ann_io.h"
#include "../orchestrator/orch_json.h"

#include "imgui.h"
#include "imgui_impl_dx11.h"
#include "imgui_impl_win32.h"

#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dbghelp.h>
#include <shellapi.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

extern IMGUI_IMPL_API LRESULT ImGui_ImplWin32_WndProcHandler(HWND hWnd, UINT msg, WPARAM wParam, LPARAM lParam);

namespace si {

using ann::TaskQueue;

static const UINT kWakeMsg = WM_APP + 7;
static const int kPatch = 128;                     /* TM3R's patch (readerv2_annotate PATCH) */

static double now_s()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static std::string fmt(const char *f, ...)
{
    char buf[4096];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(buf, sizeof buf, f, ap);
    va_end(ap);
    return buf;
}

static std::string app_dir()
{
    const char *la = std::getenv("LOCALAPPDATA");
    std::string d = ann::join_path(la ? la : "C:\\", "VesuviusSpiralInspector");
    ann::make_dirs(d);
    return d;
}

/* ------------------------------------------------------------------------------------------------- the log */
static std::mutex g_log_mu;
static std::string g_log_path;

static void log_line_now(const std::string &s)
{
    std::lock_guard<std::mutex> lk(g_log_mu);
    if (g_log_path.empty()) g_log_path = ann::join_path(app_dir(), "spiral_inspector.log");
    ann::append_file(g_log_path, ann::utc_iso() + " " + s + "\r\n");
}

/* ------------------------------------------------------------------------------------------------- data on its way */
/* what the slice loader reads, fixed when a dataset opens: the loader never touches the UI thread's members, so a
 * dataset switch cannot pull a reader out from under a load in flight */
struct Sources {
    uint64_t epoch = 0;
    std::shared_ptr<Dataset> ds;
    std::shared_ptr<RawZarr> raw;
    std::shared_ptr<PredBits> pred[2];
    Axis axis;
    bool cache_mesh = false;
    int vy0 = 0, vx0 = 0, vh = 0, vw = 0;            /* the view region: the box and its context ring */
};

struct SliceData {
    uint64_t epoch = 0;                            /* the dataset it was read from */
    int z = 0;
    int y0 = 0, x0 = 0, h = 0, w = 0;
    std::vector<uint8_t> rgba;                     /* R CT, G first prediction, B second, A inside the box */
    MeshSlice mesh;
    bool mesh_ok = false, ct_ok = false;
    std::string mesh_err;
    std::vector<LineVertex> verts;
    bool pred_ok[2] = {false, false};
    double axis_y = 0, axis_x = 0;
    double ms = 0;
};

struct PixelMask {
    uint32_t other = 0;
    int8_t crest = -1, cut_in = -1, cut_out = -1;
    uint8_t on = 0;
};

struct StackBlock {
    uint64_t gen = 0;
    long long r0 = 0, c0 = 0;
    int h = 0, w = 0, D = 21;
    long long row = 0, col = 0;                    /* the hovered pixel */
    std::vector<uint8_t> raw;                      /* [D][h][w] */
    std::vector<PixelMask> px;                     /* [h][w] */
    TurnColumn centre;
    uint8_t stack[TM_MAX_D] = {0};
    bool has_ct = false;
    float ct[TM_MAX_D] = {0};
    float ct_r = 0;
    SheetWhere where;
    bool ok = false;
    std::string err;
    double ms = 0;
    int masked_px = 0, on_px = 0;
};

struct Hover {
    bool valid = false;
    int z = 0, seg = -1;
    float t = 0, mz_off = 0.01f;                     /* the mesh point's z = z + mz_off (0.5 on a cube-face slice) */
    double y = 0, x = 0, u = 0, v = 0, dist = 0;
    long long row = 0, col = 0;
    float n[3] = {0, 0, 0};
    int chart = -1;
    uint32_t face = 0;
    bool normal_ok = false, reversed = false;
};

struct SliceStat {
    int z = 0;
    double segs = 0, len = 0, rev = 0, pred = 0;
};

static uint32_t chart_rgba(int32_t chart)
{
    uint32_t h = (uint32_t)chart * 2654435761u;
    h ^= h >> 15;
    float hue = (float)(h % 360u), s = 0.75f, v = 1.0f;
    float c = v * s, x = c * (1 - std::fabs(std::fmod(hue / 60.0f, 2.0f) - 1)), m = v - c;
    float r = 0, g = 0, b = 0;
    if (hue < 60) { r = c; g = x; } else if (hue < 120) { r = x; g = c; } else if (hue < 180) { g = c; b = x; }
    else if (hue < 240) { g = x; b = c; } else if (hue < 300) { r = x; b = c; } else { r = c; b = x; }
    auto q = [](float f) { return (uint32_t)std::lround(std::min(1.0f, std::max(0.0f, f)) * 255); };
    return q(r + m) | (q(g + m) << 8) | (q(b + m) << 16) | (255u << 24);
}

/* ------------------------------------------------------------------------------------------------- settings */
struct Settings {
    std::string dataset;
    int z = -1;
    double cy = -1, cx = -1, zoom = -1;
    int win_x = 80, win_y = 60, win_w = 1700, win_h = 1050;
    bool maximized = false;
    int band_mode = 0;
    Look look;
    void load()
    {
        std::string text;
        orch::Json j;
        if (!ann::read_file(ann::join_path(app_dir(), "settings.json"), text) || orch::json_parse(text, j)) return;
        dataset = j.str("dataset");
        z = (int)j.num("z", -1);
        cy = j.num("cy", -1); cx = j.num("cx", -1); zoom = j.num("zoom", -1);
        win_x = (int)j.num("win_x", win_x); win_y = (int)j.num("win_y", win_y);
        win_w = (int)j.num("win_w", win_w); win_h = (int)j.num("win_h", win_h);
        maximized = j.flag("maximized", false);
        look.ct_lo = (float)j.num("ct_lo", look.ct_lo); look.ct_hi = (float)j.num("ct_hi", look.ct_hi);
        look.pred = (int)j.num("pred", look.pred); look.fixer_added = j.flag("fixer_added", look.fixer_added);
        look.pred_alpha = (float)j.num("pred_alpha", look.pred_alpha); look.mesh_mode = (int)j.num("mesh_mode", look.mesh_mode);
        look.mesh = j.flag("mesh", look.mesh); look.ct = j.flag("ct", look.ct);
        look.band_alpha = (float)j.num("band_alpha", look.band_alpha);
        band_mode = (int)j.num("band_mode", band_mode);
    }
    std::string dump() const
    {
        orch::Json j = orch::Json::object();
        j.set("dataset", orch::Json::string(dataset));
        j.set("z", orch::Json::number(z)); j.set("cy", orch::Json::number(cy)); j.set("cx", orch::Json::number(cx));
        j.set("zoom", orch::Json::number(zoom));
        j.set("win_x", orch::Json::number(win_x)); j.set("win_y", orch::Json::number(win_y));
        j.set("win_w", orch::Json::number(win_w)); j.set("win_h", orch::Json::number(win_h));
        j.set("maximized", orch::Json::boolean(maximized));
        j.set("ct_lo", orch::Json::number(look.ct_lo)); j.set("ct_hi", orch::Json::number(look.ct_hi));
        j.set("pred", orch::Json::number(look.pred)); j.set("fixer_added", orch::Json::boolean(look.fixer_added));
        j.set("pred_alpha", orch::Json::number(look.pred_alpha)); j.set("mesh_mode", orch::Json::number(look.mesh_mode));
        j.set("mesh", orch::Json::boolean(look.mesh)); j.set("ct", orch::Json::boolean(look.ct));
        j.set("band_alpha", orch::Json::number(look.band_alpha)); j.set("band_mode", orch::Json::number(band_mode));
        return j.dump(true);
    }
};

/* ------------------------------------------------------------------------------------------------- the app */
struct Opened;

class App {
public:
    int run(HINSTANCE inst, int show, const Options &opt);
    LRESULT wndproc(HWND h, UINT m, WPARAM w, LPARAM l);

private:
    /* setup */
    void open_dataset(const std::string &path);
    void apply_dataset(std::shared_ptr<Opened> o);
    /* loading */
    void request_slice(int z);
    std::shared_ptr<SliceData> build_slice(const Sources &src, int z);
    void request_stack();
    void request_view_mask();
    void warm_band(long long cz);
    void post_ui(std::function<void()> f);
    void drain_inbox();
    /* frame */
    void frame();
    void canvas_input();
    void update_hover();
    void set_hover_from(double y, double x, double radius_vox);
    void draw_overlays();
    void draw_panel();
    void draw_profile(float width, float height);
    void draw_section(float width, float height);
    void busted_dialog();
    void begin_flag();
    void finish_flag();
    void fit_view();
    void set_z(int z);
    void banner(const std::string &text, bool error = false, double secs = 7);
    void log(const std::string &s) { saver_.post([s] { log_line_now(s); }); }
    bool idle() const;
    void run_script();

    HWND hwnd_ = nullptr;
    Gfx gfx_;
    SliceRenderer rend_;
    float dpi_ = 1;
    bool offscreen_ = false;
    std::string root_, exe_;
    Settings st_;

    /* the dataset and its readers (shared with the workers) */
    std::shared_ptr<Dataset> ds_;
    std::string ds_err_;
    Axis axis_;
    std::shared_ptr<RawZarr> raw_;
    std::shared_ptr<PredBits> pred_[2];
    std::shared_ptr<LayersZarr> layers_;
    std::shared_ptr<SheetMap> sheet_;
    bool cache_mesh_ = false, cache_pred_ = false;
    std::vector<SliceStat> stats_;
    std::vector<std::string> dataset_paths_;
    int vy0_ = 0, vx0_ = 0, vh_ = 0, vw_ = 0;      /* the view region */
    std::shared_ptr<const Sources> src_;           /* the loader's snapshot of the above */
    std::atomic<uint64_t> epoch_{0};               /* a new dataset invalidates the queues' work */

    TaskQueue loader_, stacker_, saver_, warmer_;
    std::vector<long long> warmed_;                /* CT chunk rows (z / 128) already opened once */
    std::mutex inbox_mu_;
    std::deque<std::function<void()>> inbox_;

    /* slices */
    int z_ = 0, last_dir_ = 1;
    std::atomic<int> want_z_{0};
    std::shared_ptr<SliceData> cur_;
    bool slice_pending_ = false;
    std::list<std::shared_ptr<SliceData>> lru_;    /* the loader thread's recent slices */
    double pending_since_ = 0;

    /* view */
    View view_;
    Look look_;
    bool view_set_ = false;
    bool panning_ = false, pan_moved_ = false;
    float pan_x0_ = 0, pan_y0_ = 0;
    double pan_cx0_ = 0, pan_cy0_ = 0;
    double mouse_y_ = 0, mouse_x_ = 0;
    bool mouse_in_canvas_ = false;

    /* hover and the TM3R stack */
    Hover hover_;
    bool pinned_ = false;
    std::atomic<uint64_t> stack_gen_{0};
    bool stack_pending_ = false;
    std::shared_ptr<StackBlock> block_;
    std::vector<int> band_segs_;
    int band_z_ = -1;
    uint64_t band_gen_ = 0;
    bool show_band_ = true, show_axis_ = true, section_masked_ = false;
    int band_mode_ = 0;                            /* 0 the hovered patch, 1 the hovered point only, 2 every mesh point in view */
    std::atomic<uint64_t> view_gen_{0};
    bool view_pending_ = false;
    int vm_z_ = -1, vm_req_z_ = -1;
    double vm_y0_ = 0, vm_x0_ = 0, vm_y1_ = 0, vm_x1_ = 0;  /* the rect the overlay covers */
    double vr_y0_ = 0, vr_x0_ = 0, vr_y1_ = 0, vr_x1_ = 0;  /* the rect asked for */
    std::string view_note_;

    /* busted areas */
    bool flag_open_ = false, flag_request_ = false, flag_cancel_ = false;
    int flag_cat_ = 0;
    char flag_reason_[2048] = {0};
    BustedEntry flag_entry_;
    bool capture_pending_ = false;
    int capture_frames_ = 0;
    std::vector<BustedListItem> busted_;
    std::string busted_log_;

    /* feedback */
    std::string banner_;
    bool banner_err_ = false;
    double banner_until_ = 0;
    int need_frames_ = 3;
    char goto_buf_[96] = {0};

    /* the off-screen test script */
    struct Script {
        bool active = false;
        std::vector<std::string> lines;
        size_t at = 0;
        bool waiting = false;
        double wait_since = 0;
        std::string shot_path;
        int shot_frames = 0;
        int fails = 0;
        bool quit = false;
    } script_;
};

static App *g_app = nullptr;

static LRESULT CALLBACK wndproc_thunk(HWND h, UINT m, WPARAM w, LPARAM l)
{
    if (ImGui_ImplWin32_WndProcHandler(h, m, w, l)) return 1;
    if (g_app) return g_app->wndproc(h, m, w, l);
    return DefWindowProcW(h, m, w, l);
}

LRESULT App::wndproc(HWND h, UINT m, WPARAM w, LPARAM l)
{
    switch (m) {
    case WM_SIZE:
        if (gfx_.dev && w != SIZE_MINIMIZED) gfx_.resize((int)LOWORD(l), (int)HIWORD(l));
        need_frames_ = std::max(need_frames_, 2);
        return 0;
    case WM_DPICHANGED: {
        RECT *r = (RECT *)l;
        SetWindowPos(h, nullptr, r->left, r->top, r->right - r->left, r->bottom - r->top, SWP_NOZORDER | SWP_NOACTIVATE);
        return 0;
    }
    case WM_DESTROY:
        PostQuitMessage(0);
        return 0;
    default:
        break;
    }
    return DefWindowProcW(h, m, w, l);
}

void App::post_ui(std::function<void()> f)
{
    {
        std::lock_guard<std::mutex> lk(inbox_mu_);
        inbox_.push_back(std::move(f));
    }
    if (hwnd_) PostMessageW(hwnd_, kWakeMsg, 0, 0);
}

void App::drain_inbox()
{
    std::deque<std::function<void()>> q;
    {
        std::lock_guard<std::mutex> lk(inbox_mu_);
        q.swap(inbox_);
    }
    for (auto &f : q) f();
    if (!q.empty()) need_frames_ = std::max(need_frames_, 2);
}

void App::banner(const std::string &text, bool error, double secs)
{
    banner_ = text;
    banner_err_ = error;
    banner_until_ = now_s() + secs;
    need_frames_ = std::max(need_frames_, 2);
    log(std::string(error ? "ERROR " : "") + text);
}

/* ------------------------------------------------------------------------------------------------- the dataset */
static std::string jsonl_of(const std::string &md)
{
    const bool is_md = md.size() > 3 && md.compare(md.size() - 3, 3, ".md") == 0;
    return (is_md ? md.substr(0, md.size() - 3) : md) + ".jsonl";
}

/* everything a dataset needs, read on the loader thread (D: can stall a 1 KB read for seconds); the UI only adopts it */
struct Opened {
    uint64_t epoch = 0;
    std::string err;
    std::shared_ptr<Sources> src;
    std::shared_ptr<LayersZarr> layers;
    std::shared_ptr<SheetMap> sheet;
    std::vector<std::string> warnings;
    bool cache_pred = false;
    std::vector<SliceStat> stats;
    std::vector<BustedListItem> busted;
    std::string busted_log;
    size_t fragments = 0;
};

void App::open_dataset(const std::string &path)
{
    const uint64_t epoch = ++epoch_;
    cur_.reset();
    block_.reset();
    hover_ = Hover();
    pinned_ = false;
    slice_pending_ = true;
    pending_since_ = now_s();
    banner("opening " + path);
    std::string busted_override;
    if (const char *t = std::getenv("SPIRAL_TEST_BUSTED_LOG"); t && offscreen_) busted_override = t;
    loader_.post([this, path, epoch, busted_override] {
        auto o = std::make_shared<Opened>();
        o->epoch = epoch;
        auto ds = std::make_shared<Dataset>();
        std::string e;
        if (!ds->load(path, o->err)) { post_ui([this, o] { apply_dataset(o); }); return; }
        auto src = std::make_shared<Sources>();
        src->epoch = epoch;
        src->ds = ds;
        if (!src->axis.load(ds->axis_csv, e)) o->warnings.push_back("axis: " + e + " (no umbilicus shown)");
        src->raw = std::make_shared<RawZarr>();
        if (!src->raw->open(ds->raw_zarr, e)) { o->warnings.push_back("CT: " + e); src->raw.reset(); }
        for (int i = 0; i < 2 && i < (int)ds->preds.size(); i++) {
            auto p = std::make_shared<PredBits>();
            if (p->open(ds->preds[i].bits, e)) src->pred[i] = p;
        }
        o->cache_pred = src->pred[0] != nullptr;
        src->cache_mesh = ann::dir_exists(ds->cache + "\\mesh");
        src->vy0 = std::max(0, ds->by0 - ds->context);
        src->vx0 = std::max(0, ds->bx0 - ds->context);
        const long long ymax = src->raw ? src->raw->shape[1] : ds->by1 + ds->context, xmax = src->raw ? src->raw->shape[2] : ds->bx1 + ds->context;
        src->vh = (int)std::min<long long>(ymax, ds->by1 + ds->context) - src->vy0;
        src->vw = (int)std::min<long long>(xmax, ds->bx1 + ds->context) - src->vx0;
        o->src = src;
        o->layers = std::make_shared<LayersZarr>();
        if (!o->layers->open(ds->layers_zarr, e)) { o->warnings.push_back("TM3R layers: " + e); o->layers.reset(); }
        o->sheet = std::make_shared<SheetMap>();
        if (!o->sheet->load(*ds, e)) o->warnings.push_back("annotator lines: " + e);
        o->fragments = o->sheet->fragments();
        std::string text;
        orch::Json j;
        if (ann::read_file(ds->cache + "\\slices.json", text) && !orch::json_parse(text, j))
            if (const orch::Json *rows = j.get("rows"))
                for (const orch::Json &r : rows->a)
                    if (r.a.size() >= 5) o->stats.push_back({(int)r.a[0].n, r.a[1].n, r.a[2].n, r.a[3].n, r.a.size() > 5 ? r.a[5].n : 0});
        o->busted_log = busted_override.empty() ? ds->busted_log : busted_override;
        o->busted = busted_list(jsonl_of(o->busted_log));
        post_ui([this, o] { apply_dataset(o); });
    });
}

void App::apply_dataset(std::shared_ptr<Opened> o)
{
    if (o->epoch != epoch_) return;
    if (!o->src) {
        ds_.reset();
        src_.reset();
        ds_err_ = o->err;
        slice_pending_ = false;
        banner("dataset: " + o->err, true, 30);
        return;
    }
    const std::shared_ptr<Dataset> ds = o->src->ds;
    ds_ = ds;
    ds_err_.clear();
    st_.dataset = ds->path;
    src_ = o->src;
    axis_ = o->src->axis;
    raw_ = o->src->raw;
    pred_[0] = o->src->pred[0];
    pred_[1] = o->src->pred[1];
    cache_mesh_ = o->src->cache_mesh;
    cache_pred_ = o->cache_pred;
    vy0_ = o->src->vy0; vx0_ = o->src->vx0; vh_ = o->src->vh; vw_ = o->src->vw;
    layers_ = o->layers;
    sheet_ = o->sheet;
    stats_ = o->stats;
    busted_ = o->busted;
    busted_log_ = o->busted_log;
    warmed_.clear();
    if (banner_.rfind("opening ", 0) == 0) banner_until_ = 0;       /* opened: the "opening" banner has done its job */
    for (const std::string &w : o->warnings) banner(w, true, 20);
    if (!cache_mesh_ || !cache_pred_)
        banner(std::string("the slice cache is incomplete (") + (cache_mesh_ ? "" : "no mesh slices") + (!cache_mesh_ && !cache_pred_ ? ", " : "") +
                   (cache_pred_ ? "" : "no prediction planes") + " in " + ds->cache + "): the CT shows without them. Build: spiral_cache --build " + ds->path,
               true, 30);
    int z = st_.z >= ds->bz0 && st_.z < ds->bz1 ? st_.z : (ds->bz0 + ds->bz1) / 2;
    if (!view_set_) fit_view();
    log("dataset " + ds->path + ": " + ds->id + ", box z " + std::to_string(ds->bz0) + "-" + std::to_string(ds->bz1) + ", cache " +
        (cache_mesh_ ? "mesh " : "") + (cache_pred_ ? "pred " : "") + fmt("; %zu line fragments", o->fragments));
    z_ = -1;
    set_z(z);
}

void App::fit_view()
{
    if (!ds_) return;
    const float pw = 500 * dpi_;
    view_.vx = 0; view_.vy = 0;
    view_.vw = std::max(100.0f, (float)gfx_.w - pw);
    view_.vh = (float)gfx_.h;
    view_.cy = 0.5 * (ds_->by0 + ds_->by1);
    view_.cx = 0.5 * (ds_->bx0 + ds_->bx1);
    view_.zoom = 0.95 * std::min(view_.vw / (double)(ds_->bx1 - ds_->bx0), view_.vh / (double)(ds_->by1 - ds_->by0));
    view_set_ = true;
}

/* ------------------------------------------------------------------------------------------------- slices */
void App::warm_band(long long cz)
{
    if (!raw_ || !ds_ || cz < 0 || cz * raw_->chunk[0] >= raw_->shape[0]) return;
    if (std::find(warmed_.begin(), warmed_.end(), cz) != warmed_.end()) return;
    warmed_.push_back(cz);
    /* the first read of a chunk row costs ~4 s (529 files opened and scanned cold); reading one plane of each file
     * ahead of time leaves the slices of that row at ~0.1-0.5 s */
    std::shared_ptr<RawZarr> rz = raw_;
    const int y0 = vy0_, x0 = vx0_, h = vh_, w = vw_;
    const long long z = cz * rz->chunk[0] + rz->chunk[0] / 2;
    warmer_.post([rz, y0, x0, h, w, z, cz] {
        const double t0 = now_s();
        std::vector<uint8_t> tmp((size_t)h * w);
        rz->read_plane(z, y0, x0, h, w, tmp.data(), 6);
        log_line_now(fmt("warmed the CT chunk row %lld (z %lld..%lld) in %.0f ms", cz, cz * rz->chunk[0], (cz + 1) * rz->chunk[0] - 1, (now_s() - t0) * 1000));
    });
}

void App::set_z(int z)
{
    if (!ds_) return;
    z = std::max(ds_->bz0, std::min(ds_->bz1 - 1, z));
    if (z != z_) last_dir_ = z > z_ ? 1 : -1;
    z_ = z;
    st_.z = z;
    if (!pinned_) { hover_.valid = false; }
    request_slice(z);
    if (raw_) {
        const long long CZ = raw_->chunk[0], cz = z / CZ, in = z % CZ;
        if (in >= CZ - 24) warm_band(cz + 1);
        if (in < 24) warm_band(cz - 1);
    }
}

std::shared_ptr<SliceData> App::build_slice(const Sources &src, int z)
{
    auto t0 = now_s();
    const Dataset *ds = src.ds.get();
    auto sd = std::make_shared<SliceData>();
    sd->z = z;
    sd->epoch = src.epoch;
    sd->y0 = src.vy0; sd->x0 = src.vx0; sd->h = src.vh; sd->w = src.vw;
    const size_t n = (size_t)sd->h * sd->w;
    std::vector<uint8_t> ct(n, 0);
    if (src.raw) sd->ct_ok = src.raw->read_plane(z, sd->y0, sd->x0, sd->h, sd->w, ct.data(), 12);
    const double t_ct = now_s();
    sd->rgba.assign(n * 4, 0);
    for (size_t i = 0; i < n; i++) sd->rgba[4 * i] = ct[i];
    for (int p = 0; p < 2; p++) {
        if (!src.pred[p]) continue;
        const SpiralPredHeader &hd = src.pred[p]->hd;
        std::vector<uint8_t> pl((size_t)hd.h * hd.w);
        if (!src.pred[p]->read_plane(z, pl.data())) continue;
        sd->pred_ok[p] = true;
        for (int y = 0; y < hd.h; y++) {
            const int yy = hd.y0 + y - sd->y0;
            if (yy < 0 || yy >= sd->h) continue;
            for (int x = 0; x < hd.w; x++) {
                const int xx = hd.x0 + x - sd->x0;
                if (xx >= 0 && xx < sd->w && pl[(size_t)y * hd.w + x]) sd->rgba[((size_t)yy * sd->w + xx) * 4 + 1 + p] = 255;
            }
        }
    }
    for (int y = std::max(0, ds->by0 - sd->y0); y < std::min(sd->h, ds->by1 - sd->y0); y++)
        for (int x = std::max(0, ds->bx0 - sd->x0); x < std::min(sd->w, ds->bx1 - sd->x0); x++) sd->rgba[((size_t)y * sd->w + x) * 4 + 3] = 255;
    const double t_pred = now_s();
    src.axis.at(z + 0.01, sd->axis_y, sd->axis_x);
    double t_read = t_pred, t_grid = t_pred;
    if (src.cache_mesh) {
        sd->mesh_ok = sd->mesh.read(ds->cache, z, sd->axis_y, sd->axis_x, sd->mesh_err);
        t_read = now_s();
        if (sd->mesh_ok) {
            sd->mesh.build_grid(sd->y0, sd->x0, sd->h, sd->w);
            t_grid = now_s();
            sd->verts.resize(sd->mesh.segs.size() * 2);
            for (size_t i = 0; i < sd->mesh.segs.size(); i++) {
                const Seg &s = sd->mesh.segs[i];
                const uint32_t col = chart_rgba(s.chart), fl = (s.reversed ? 1u : 0u) | (s.normal_ok ? 0u : 2u);
                sd->verts[2 * i] = {s.ax, s.ay, col, fl};
                sd->verts[2 * i + 1] = {s.bx, s.by, col, fl};
            }
        }
    }
    sd->ms = (now_s() - t0) * 1000;
    log_line_now(fmt("slice %d: %.0f ms (CT %.0f, pred %.0f, mesh read %.0f, grid %.0f, lines %.0f)", z, sd->ms, (t_ct - t0) * 1000,
                     (t_pred - t_ct) * 1000, (t_read - t_pred) * 1000, (t_grid - t_read) * 1000, (now_s() - t_grid) * 1000));
    return sd;
}

void App::request_slice(int z)
{
    want_z_ = z;
    if (cur_ && cur_->z == z) { slice_pending_ = false; return; }
    slice_pending_ = true;
    pending_since_ = now_s();
    std::shared_ptr<const Sources> src = src_;
    if (!src) return;
    const uint64_t epoch = src->epoch;
    const int dir = last_dir_;
    loader_.post([this, z, epoch, dir, src] {
        if (epoch != epoch_ || z != want_z_) return;     /* scrolled past it */
        std::shared_ptr<SliceData> sd;
        for (auto it = lru_.begin(); it != lru_.end(); ++it)
            if ((*it)->z == z && (*it)->epoch == epoch) { sd = *it; lru_.erase(it); break; }
        if (!sd) sd = build_slice(*src, z);
        lru_.push_front(sd);
        while (lru_.size() > 6) lru_.pop_back();
        post_ui([this, sd, epoch] {
            if (epoch != epoch_ || sd->z != z_) return;
            cur_ = sd;
            slice_pending_ = false;
            rend_.set_image(gfx_, sd->w, sd->h, sd->y0, sd->x0, sd->rgba.data());
            rend_.set_lines(gfx_, sd->verts);
            band_z_ = -1;
            if (vm_z_ != sd->z && rend_.has_overlay()) { rend_.set_overlay(gfx_, 0, 0, 0, 0, nullptr); vm_z_ = -1; }
            if (pinned_ && hover_.valid && hover_.z != sd->z) { pinned_ = false; hover_.valid = false; }
            if (!sd->mesh_ok && cache_mesh_) banner("mesh slice " + std::to_string(sd->z) + ": " + sd->mesh_err, true);
        });
        /* the next slices in the direction of travel, while nothing newer is asked for */
        for (int k = 1; k <= 2; k++) {
            const int zn = z + dir * k;
            if (epoch != epoch_ || want_z_ != z || zn < src->ds->bz0 || zn >= src->ds->bz1) break;
            bool have = false;
            for (auto &s : lru_) have = have || (s->z == zn && s->epoch == epoch);
            if (have) continue;
            lru_.push_back(build_slice(*src, zn));
            while (lru_.size() > 6) lru_.pop_back();
        }
    });
}

/* ------------------------------------------------------------------------------------------------- the TM3R stack */
void App::request_stack()
{
    if (!hover_.valid || !layers_ || !ds_) return;
    const uint64_t gen = ++stack_gen_;
    stack_pending_ = true;
    const Hover h = hover_;
    std::shared_ptr<LayersZarr> lz = layers_;
    std::shared_ptr<RawZarr> rz = raw_;
    std::shared_ptr<SheetMap> sm = sheet_;
    const TurnParams tp = ds_->turn;
    const int D = (int)lz->D;
    stacker_.post([this, gen, h, lz, rz, sm, tp, D] {
        if (gen != stack_gen_) return;
        const double t0 = now_s();
        auto b = std::make_shared<StackBlock>();
        b->gen = gen;
        b->row = h.row; b->col = h.col;
        b->r0 = h.row - kPatch / 2; b->c0 = h.col - kPatch / 2;
        b->h = kPatch; b->w = kPatch; b->D = D;
        b->raw.resize((size_t)D * b->h * b->w);
        {
            std::vector<std::pair<long long, long long>> keys;
            for (long long cy = std::max(0LL, b->r0) / lz->CH; cy <= std::max(0LL, b->r0 + b->h - 1) / lz->CH; cy++)
                for (long long cx = std::max(0LL, b->c0) / lz->CW; cx <= std::max(0LL, b->c0 + b->w - 1) / lz->CW; cx++) keys.push_back({cy, cx});
            lz->prefetch(keys, 4);
        }
        lz->read_block(b->r0, b->c0, b->h, b->w, b->raw.data());
        if (gen != stack_gen_) return;
        b->px.resize((size_t)b->h * b->w);
        float col[TM_MAX_D];
        for (int y = 0; y < b->h; y++)
            for (int x = 0; x < b->w; x++) {
                for (int k = 0; k < D; k++) col[k] = b->raw[((size_t)k * b->h + y) * b->w + x];
                TurnColumn tc;
                turn_mask_column(col, tp, tc, NAN, NAN);
                PixelMask &pm = b->px[(size_t)y * b->w + x];
                pm.other = (uint32_t)tc.other;
                pm.crest = (int8_t)tc.crest; pm.cut_in = (int8_t)tc.in.cut; pm.cut_out = (int8_t)tc.out.cut; pm.on = tc.on;
                b->on_px += tc.on;
                b->masked_px += tc.on && tc.other;
                if (y == kPatch / 2 && x == kPatch / 2) {
                    b->centre = tc;
                    for (int k = 0; k < D; k++) b->stack[k] = (uint8_t)col[k];
                }
            }
        if (rz) {                                   /* the CT along the same normal: does the render match the CT here? */
            double sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0;
            for (int k = 0; k < D; k++) {
                const double o = k - tp.kc;
                b->ct[k] = rz->sample(h.z + h.mz_off + o * h.n[2], h.y + o * h.n[1], h.x + o * h.n[0]);
                const double a = b->ct[k], s = b->stack[k];
                sx += a; sy += s; sxx += a * a; syy += s * s; sxy += a * s;
            }
            const double cov = sxy - sx * sy / D, va = sxx - sx * sx / D, vb = syy - sy * sy / D;
            b->ct_r = (va > 1e-9 && vb > 1e-9) ? (float)(cov / std::sqrt(va * vb)) : 0.0f;
            b->has_ct = true;
        }
        if (sm) b->where = sm->where(h.row, h.col);
        b->ok = true;
        b->ms = (now_s() - t0) * 1000;
        post_ui([this, b] {
            if (b->gen != stack_gen_) return;
            block_ = b;
            stack_pending_ = false;
            band_z_ = -1;
        });
    });
}

void App::request_view_mask()
{
    if (band_mode_ != 2 || !show_band_ || !cur_ || !cur_->mesh_ok || !layers_ || !ds_ || panning_) return;
    double y0 = 0, x0 = 0, y1 = 0, x1 = 0;
    view_.to_slice(view_.vx, view_.vy, y0, x0);
    view_.to_slice(view_.vx + view_.vw, view_.vy + view_.vh, y1, x1);
    if (view_.zoom < 1.5) {
        view_note_ = "zoom in to 1.5 px/vox or more for the mask of every mesh point in view";
        if (rend_.has_overlay()) { rend_.set_overlay(gfx_, 0, 0, 0, 0, nullptr); vm_z_ = -1; }
        return;
    }
    if (vm_z_ == cur_->z && y0 >= vm_y0_ && x0 >= vm_x0_ && y1 <= vm_y1_ && x1 <= vm_x1_) return;
    if (view_pending_ && vm_req_z_ == cur_->z && y0 >= vr_y0_ && x0 >= vr_x0_ && y1 <= vr_y1_ && x1 <= vr_x1_) return;
    const double my = 0.25 * (y1 - y0), mx = 0.25 * (x1 - x0);      /* a margin: small pans need no new read */
    const int ry0 = std::max(cur_->y0, (int)std::floor(y0 - my)), rx0 = std::max(cur_->x0, (int)std::floor(x0 - mx));
    const int ry1 = std::min(cur_->y0 + cur_->h, (int)std::ceil(y1 + my)), rx1 = std::min(cur_->x0 + cur_->w, (int)std::ceil(x1 + mx));
    if (ry1 <= ry0 || rx1 <= rx0) return;
    const uint64_t gen = ++view_gen_;
    view_pending_ = true;
    vm_req_z_ = cur_->z;
    vr_y0_ = ry0; vr_x0_ = rx0; vr_y1_ = ry1; vr_x1_ = rx1;
    std::shared_ptr<SliceData> sd = cur_;
    std::shared_ptr<LayersZarr> lz = layers_;
    const TurnParams tp = ds_->turn;
    stacker_.post([this, gen, sd, lz, tp, ry0, rx0, ry1, rx1] {
        if (gen != view_gen_) return;
        const double t0 = now_s();
        const int w = rx1 - rx0, h = ry1 - ry0, D = (int)lz->D, kc = tp.kc;
        auto rgba = std::make_shared<std::vector<uint8_t>>((size_t)w * h * 4, 0);
        /* the mesh points in the rect, grouped by the layer chunk their stack lives in: each chunk read once, 12 at a
         * time, the overlay posted as the chunks arrive */
        struct Pt { long long key; uint32_t seg; };
        std::vector<Pt> pts;
        for (size_t i = 0; i < sd->mesh.segs.size(); i++) {
            const Seg &s = sd->mesh.segs[i];
            const double py = 0.5 * ((double)s.ay + s.by), px = 0.5 * ((double)s.ax + s.bx);
            if (py < ry0 - 12 || px < rx0 - 12 || py >= ry1 + 12 || px >= rx1 + 12) continue;
            const long long row = (long long)std::floor(0.5 * ((double)s.va + s.vb)), cc = (long long)std::floor(0.5 * ((double)s.ua + s.ub));
            if (row < 0 || cc < 0) continue;
            pts.push_back({((row / lz->CH) << 32) | (cc / lz->CW), (uint32_t)i});
        }
        std::sort(pts.begin(), pts.end(), [](const Pt &a, const Pt &b) { return a.key < b.key; });
        std::vector<std::pair<long long, long long>> keys;
        for (size_t i = 0; i < pts.size(); i++)
            if (i == 0 || pts[i].key != pts[i - 1].key) keys.push_back({pts[i].key >> 32, pts[i].key & 0xFFFFFFFFLL});
        int points = 0, masked = 0, off = 0;
        uint8_t col[TM_MAX_D];
        float colf[TM_MAX_D];
        static const uint8_t kKeep[4] = {40, 210, 220, 85}, kOther[4] = {255, 40, 80, 105}, kSurf[4] = {255, 255, 255, 150},
                             kOff[4] = {150, 150, 150, 45}, kCrest[4] = {255, 225, 40, 170};
        /* a voxel several columns reach shows the strongest claim: surface > crest > kept > masked > no render */
        std::vector<uint8_t> prio((size_t)w * h, 0);
        auto put = [&](double y, double x, const uint8_t c[4], uint8_t pr) {
            const long long iy = (long long)std::lround(y) - ry0, ix = (long long)std::lround(x) - rx0;
            if (iy < 0 || ix < 0 || iy >= h || ix >= w) return;
            const size_t i = (size_t)iy * w + (size_t)ix;
            if (pr < prio[i]) return;
            prio[i] = pr;
            std::memcpy(&(*rgba)[i * 4], c, 4);
        };
        size_t at = 0;
        const size_t batch = 24;
        for (size_t k0 = 0; k0 < keys.size(); k0 += batch) {
            if (gen != view_gen_) return;
            const size_t k1 = std::min(keys.size(), k0 + batch);
            lz->prefetch(std::vector<std::pair<long long, long long>>(keys.begin() + (ptrdiff_t)k0, keys.begin() + (ptrdiff_t)k1), 12);
            const long long last_key = (keys[k1 - 1].first << 32) | keys[k1 - 1].second;
            for (; at < pts.size() && pts[at].key <= last_key; at++) {
                const Seg &s = sd->mesh.segs[pts[at].seg];
                const double py = 0.5 * ((double)s.ay + s.by), px = 0.5 * ((double)s.ax + s.bx);
                const long long row = (long long)std::floor(0.5 * ((double)s.va + s.vb)), cc = (long long)std::floor(0.5 * ((double)s.ua + s.ub));
                lz->read_block(row, cc, 1, 1, col);
                for (int k = 0; k < D; k++) colf[k] = col[k];
                TurnColumn tc;
                turn_mask_column(colf, tp, tc, NAN, NAN);
                points++;
                masked += tc.on && tc.other;
                off += !tc.on;
                for (int k = 0; k < D; k++) {
                    const bool other = (tc.other >> k & 1u) != 0;
                    const uint8_t *c = !tc.on ? kOff : other ? kOther : k == kc ? kSurf : k == tc.crest ? kCrest : kKeep;
                    const uint8_t pr = !tc.on ? 1 : other ? 2 : k == kc ? 5 : k == tc.crest ? 4 : 3;
                    for (int q = -1; q <= 1; q++) {
                        const double o = k - kc + q / 3.0;
                        put(py + o * s.n[1], px + o * s.n[0], c, pr);
                    }
                }
            }
            const bool done = k1 == keys.size();
            auto snap = done ? rgba : std::make_shared<std::vector<uint8_t>>(*rgba);
            const double ms = (now_s() - t0) * 1000;
            const size_t nk = keys.size();
            post_ui([this, gen, snap, w, h, ry0, rx0, ry1, rx1, points, masked, off, ms, sd, done, k1, nk] {
                if (gen != view_gen_ || !cur_ || cur_->z != sd->z) return;
                rend_.set_overlay(gfx_, w, h, ry0, rx0, snap->data());
                if (done) {
                    view_pending_ = false;
                    vm_z_ = sd->z;
                    vm_y0_ = ry0; vm_x0_ = rx0; vm_y1_ = ry1; vm_x1_ = rx1;
                }
                view_note_ = fmt("view mask: %d mesh points, %d with another turn masked, %d with no render; %zu of %zu layer chunks, %.1f s",
                                 points, masked, off, k1, nk, ms / 1000);
            });
        }
        if (keys.empty())
            post_ui([this, gen, sd] {
                if (gen != view_gen_) return;
                view_pending_ = false;
                if (cur_ && cur_->z == sd->z) { rend_.set_overlay(gfx_, 0, 0, 0, 0, nullptr); vm_z_ = sd->z; }
                view_note_ = "view mask: no mesh in view";
            });
    });
}

/* ------------------------------------------------------------------------------------------------- hover */
void App::set_hover_from(double y, double x, double radius_vox)
{
    Hover h;
    if (cur_ && cur_->mesh_ok) {
        float t = 0, d2 = 0;
        int i = cur_->mesh.nearest((float)y, (float)x, (float)radius_vox, t, d2);
        if (i >= 0) {
            const Seg &s = cur_->mesh.segs[(size_t)i];
            h.valid = true;
            h.z = cur_->z;
            h.mz_off = cur_->mesh.plane_off;
            h.seg = i;
            h.t = t;
            h.y = s.ay + t * (s.by - s.ay);
            h.x = s.ax + t * (s.bx - s.ax);
            h.u = s.ua + t * (s.ub - s.ua);
            h.v = s.va + t * (s.vb - s.va);
            h.row = (long long)std::floor(h.v);
            h.col = (long long)std::floor(h.u);
            for (int k = 0; k < 3; k++) h.n[k] = s.n[k];
            const float nl = std::sqrt(h.n[0] * h.n[0] + h.n[1] * h.n[1] + h.n[2] * h.n[2]);
            if (nl > 1e-6f) for (int k = 0; k < 3; k++) h.n[k] /= nl;
            h.chart = s.chart;
            h.face = s.face;
            h.normal_ok = s.normal_ok != 0;
            h.reversed = s.reversed != 0;
            h.dist = std::sqrt(d2);
        }
    }
    const bool changed = h.valid != hover_.valid || (h.valid && (h.row != hover_.row || h.col != hover_.col));
    hover_ = h;
    if (changed && h.valid) request_stack();
    if (changed) need_frames_ = std::max(need_frames_, 2);
}

void App::update_hover()
{
    if (pinned_ || !mouse_in_canvas_ || panning_) return;
    set_hover_from(mouse_y_, mouse_x_, std::max(1.5, 9.0 / view_.zoom));
}

/* ------------------------------------------------------------------------------------------------- input */
void App::canvas_input()
{
    ImGuiIO &io = ImGui::GetIO();
    const bool over_ui = ImGui::IsWindowHovered(ImGuiHoveredFlags_AnyWindow) || ImGui::IsAnyItemActive();
    const float mx = io.MousePos.x, my = io.MousePos.y;
    mouse_in_canvas_ = !over_ui && mx >= view_.vx && mx < view_.vx + view_.vw && my >= view_.vy && my < view_.vy + view_.vh && !flag_open_;
    if (mouse_in_canvas_) view_.to_slice(mx, my, mouse_y_, mouse_x_);
    if (flag_open_ || !ds_) return;
    if (mouse_in_canvas_ && io.MouseWheel != 0) {
        if (io.KeyCtrl) {                             /* zoom about the cursor */
            double y0 = 0, x0 = 0;
            view_.to_slice(mx, my, y0, x0);
            view_.zoom = std::max(0.05, std::min(64.0, view_.zoom * std::pow(1.25, io.MouseWheel)));
            double y1 = 0, x1 = 0;
            view_.to_slice(mx, my, y1, x1);
            view_.cy += y0 - y1;
            view_.cx += x0 - x1;
        } else set_z(z_ + (io.MouseWheel > 0 ? 1 : -1) * (io.KeyShift ? 10 : 1));
    }
    if (mouse_in_canvas_ && (ImGui::IsMouseClicked(ImGuiMouseButton_Left) || ImGui::IsMouseClicked(ImGuiMouseButton_Middle))) {
        panning_ = true;
        pan_moved_ = false;
        pan_x0_ = mx; pan_y0_ = my;
        pan_cx0_ = view_.cx; pan_cy0_ = view_.cy;
    }
    if (panning_) {
        if (std::fabs(mx - pan_x0_) + std::fabs(my - pan_y0_) > 4) pan_moved_ = true;
        if (pan_moved_) {
            view_.cx = pan_cx0_ - (mx - pan_x0_) / view_.zoom;
            view_.cy = pan_cy0_ - (my - pan_y0_) / view_.zoom;
        }
        if (!ImGui::IsMouseDown(ImGuiMouseButton_Left) && !ImGui::IsMouseDown(ImGuiMouseButton_Middle)) {
            panning_ = false;
            if (!pan_moved_ && mouse_in_canvas_) {     /* a click: pin the mesh point under the cursor (or unpin) */
                set_hover_from(mouse_y_, mouse_x_, std::max(1.5, 9.0 / view_.zoom));
                pinned_ = hover_.valid;
                banner(pinned_ ? fmt("pinned the mesh point at z %d, y %.1f, x %.1f (Esc or right-click releases it)", hover_.z, hover_.y, hover_.x)
                               : "no mesh under the cursor to pin", !pinned_, 4);
            }
        }
    }
    if (mouse_in_canvas_ && ImGui::IsMouseClicked(ImGuiMouseButton_Right) && pinned_) { pinned_ = false; banner("released the pinned point", false, 3); }
    if (!io.WantTextInput) {
        if (ImGui::IsKeyPressed(ImGuiKey_UpArrow) || ImGui::IsKeyPressed(ImGuiKey_W)) set_z(z_ + (io.KeyShift ? 10 : 1));
        if (ImGui::IsKeyPressed(ImGuiKey_DownArrow) || ImGui::IsKeyPressed(ImGuiKey_S)) set_z(z_ - (io.KeyShift ? 10 : 1));
        if (ImGui::IsKeyPressed(ImGuiKey_PageUp)) set_z(z_ + 128);
        if (ImGui::IsKeyPressed(ImGuiKey_PageDown)) set_z(z_ - 128);
        if (ImGui::IsKeyPressed(ImGuiKey_Home)) fit_view();
        if (ImGui::IsKeyPressed(ImGuiKey_Escape) && pinned_) { pinned_ = false; banner("released the pinned point", false, 3); }
        if (ImGui::IsKeyPressed(ImGuiKey_M)) look_.mesh_mode = (look_.mesh_mode + 1) % 3;
        if (ImGui::IsKeyPressed(ImGuiKey_N)) look_.mesh = !look_.mesh;
        if (ImGui::IsKeyPressed(ImGuiKey_P)) look_.pred = (look_.pred + 1) % 3;
        if (ImGui::IsKeyPressed(ImGuiKey_T)) show_band_ = !show_band_;
        if (ImGui::IsKeyPressed(ImGuiKey_B)) begin_flag();
    }
}

/* ------------------------------------------------------------------------------------------------- drawing */
static ImU32 rgba(int r, int g, int b, int a) { return IM_COL32(r, g, b, a); }

void App::draw_overlays()
{
    ImDrawList *dl = ImGui::GetBackgroundDrawList();
    const ImVec2 c0(view_.vx, view_.vy), c1(view_.vx + view_.vw, view_.vy + view_.vh);
    dl->PushClipRect(c0, c1, true);
    if (ds_) {                                       /* the box */
        float x0, y0, x1, y1;
        view_.to_screen(ds_->by0 - 0.5, ds_->bx0 - 0.5, x0, y0);
        view_.to_screen(ds_->by1 - 0.5, ds_->bx1 - 0.5, x1, y1);
        dl->AddRect(ImVec2(x0, y0), ImVec2(x1, y1), rgba(90, 140, 255, 140), 0, 0, 1.0f);
    }
    if (show_axis_ && cur_ && !axis_.empty()) {      /* the umbilicus */
        float sx, sy;
        view_.to_screen(cur_->axis_y, cur_->axis_x, sx, sy);
        dl->AddCircle(ImVec2(sx, sy), 9 * dpi_, rgba(0, 0, 0, 200), 24, 4 * dpi_);
        dl->AddCircle(ImVec2(sx, sy), 9 * dpi_, rgba(80, 220, 255, 255), 24, 2 * dpi_);
        dl->AddLine(ImVec2(sx - 16 * dpi_, sy), ImVec2(sx + 16 * dpi_, sy), rgba(80, 220, 255, 230), 1.5f * dpi_);
        dl->AddLine(ImVec2(sx, sy - 16 * dpi_), ImVec2(sx, sy + 16 * dpi_), rgba(80, 220, 255, 230), 1.5f * dpi_);
        dl->AddText(ImVec2(sx + 12 * dpi_, sy + 8 * dpi_), rgba(80, 220, 255, 255), "umbilicus");
    }
    /* the TM3R band: every layer of the patch along its normal, kept (teal) or another turn's (red) */
    if (band_mode_ == 2 && !show_band_ && rend_.has_overlay()) { rend_.set_overlay(gfx_, 0, 0, 0, 0, nullptr); vm_z_ = -1; }
    if (band_mode_ != 2 && rend_.has_overlay()) { rend_.set_overlay(gfx_, 0, 0, 0, 0, nullptr); vm_z_ = -1; }
    if (show_band_ && cur_ && block_ && hover_.valid && cur_->z == hover_.z && view_.zoom >= 0.75) {
        if (band_z_ != cur_->z || band_gen_ != block_->gen) {
            band_segs_.clear();
            const double r0 = (double)block_->r0, r1 = r0 + block_->h, c0b = (double)block_->c0, c1b = c0b + block_->w;
            for (size_t i = 0; i < cur_->mesh.segs.size(); i++) {
                const Seg &s = cur_->mesh.segs[i];
                const double um = 0.5 * ((double)s.ua + s.ub), vm = 0.5 * ((double)s.va + s.vb);
                if (um >= c0b && um < c1b && vm >= r0 && vm < r1) band_segs_.push_back((int)i);
            }
            band_z_ = cur_->z;
            band_gen_ = block_->gen;
        }
        const float th = (float)std::max(1.0, std::min(10.0, view_.zoom * 0.85));
        const int D = block_->D, kc = ds_ ? ds_->turn.kc : 10;
        auto draw_column = [&](double py, double px, const float *n, const PixelMask &pm, float alpha_scale) {
            alpha_scale *= std::min(1.0f, look_.band_alpha * 1.25f);
            const double ny = n[1], nx = n[0];
            for (int k = 0; k < D; k++) {
                const double a = k - kc - 0.5, b = k - kc + 0.5;
                float sx0, sy0, sx1, sy1;
                view_.to_screen(py + a * ny, px + a * nx, sx0, sy0);
                view_.to_screen(py + b * ny, px + b * nx, sx1, sy1);
                const bool other = (pm.other >> k) & 1u;
                ImU32 col = !pm.on ? rgba(150, 150, 150, (int)(70 * alpha_scale))
                            : other ? rgba(255, 40, 80, (int)(150 * alpha_scale)) : rgba(40, 210, 220, (int)(95 * alpha_scale));
                if (k == kc) col = rgba(255, 255, 255, (int)(170 * alpha_scale));
                if (pm.on && k == pm.crest) col = rgba(255, 225, 40, (int)(200 * alpha_scale));
                dl->AddLine(ImVec2(sx0, sy0), ImVec2(sx1, sy1), col, th);
            }
        };
        if (band_mode_ == 0)
            for (int i : band_segs_) {
                const Seg &s = cur_->mesh.segs[(size_t)i];
                const double um = 0.5 * ((double)s.ua + s.ub), vm = 0.5 * ((double)s.va + s.vb);
                const long long rr = (long long)std::floor(vm) - block_->r0, cc = (long long)std::floor(um) - block_->c0;
                if (rr < 0 || cc < 0 || rr >= block_->h || cc >= block_->w) continue;
                draw_column(0.5 * ((double)s.ay + s.by), 0.5 * ((double)s.ax + s.bx), s.n, block_->px[(size_t)rr * block_->w + cc], 0.8f);
            }
        PixelMask centre;
        centre.other = (uint32_t)block_->centre.other;
        centre.crest = (int8_t)block_->centre.crest;
        centre.on = block_->centre.on;
        draw_column(hover_.y, hover_.x, hover_.n, centre, 1.0f);
    }
    if (hover_.valid && cur_ && cur_->z == hover_.z) {   /* the mesh point and its inward direction */
        float sx, sy, ex, ey;
        view_.to_screen(hover_.y, hover_.x, sx, sy);
        view_.to_screen(hover_.y + 10 * hover_.n[1], hover_.x + 10 * hover_.n[0], ex, ey);
        dl->AddCircle(ImVec2(sx, sy), 6 * dpi_, rgba(0, 0, 0, 220), 16, 3.5f * dpi_);
        dl->AddCircle(ImVec2(sx, sy), 6 * dpi_, pinned_ ? rgba(255, 220, 40, 255) : rgba(255, 255, 255, 255), 16, 2 * dpi_);
        if (view_.zoom < 0.75 || !show_band_) dl->AddLine(ImVec2(sx, sy), ImVec2(ex, ey), rgba(255, 255, 255, 230), 1.5f * dpi_);
    }
    /* the scale bar */
    {
        double vox = 10;
        while (vox * view_.zoom < 60 * dpi_) vox *= vox >= 100 && std::fmod(vox, 500) == 0 ? 2 : 5;
        const float L = (float)(vox * view_.zoom), bx = c0.x + 16 * dpi_, by = c1.y - 18 * dpi_;
        dl->AddRectFilled(ImVec2(bx - 6, by - 20 * dpi_), ImVec2(bx + L + 6, by + 6), rgba(0, 0, 0, 150), 3);
        dl->AddLine(ImVec2(bx, by), ImVec2(bx + L, by), rgba(255, 255, 255, 255), 2 * dpi_);
        std::string t = fmt("%.0f vox", vox);
        if (ds_ && ds_->voxel_um > 0) t += fmt(" = %.2f mm", vox * ds_->voxel_um / 1000.0);
        dl->AddText(ImVec2(bx, by - 18 * dpi_), rgba(255, 255, 255, 255), t.c_str());
    }
    /* the slice, the state of the loads, the banner */
    {
        std::string s = ds_ ? fmt("z %d", z_) : std::string("no dataset");
        if (cur_ && cur_->z == z_ && cur_->mesh.seam) s += "   cube face: no chart reaches it, the mesh is cut at z + 0.5";
        if (slice_pending_) s += fmt("   loading slice ... %.1f s", now_s() - pending_since_);
        if (stack_pending_) s += "   reading the TM3R stack ...";
        if (pinned_) s += "   [pinned]";
        dl->AddRectFilled(ImVec2(c0.x + 8, c0.y + 8), ImVec2(c0.x + 16 + ImGui::CalcTextSize(s.c_str()).x, c0.y + 12 + ImGui::GetFontSize()),
                          rgba(0, 0, 0, 170), 3);
        dl->AddText(ImVec2(c0.x + 12, c0.y + 10), slice_pending_ ? rgba(255, 210, 80, 255) : rgba(255, 255, 255, 255), s.c_str());
    }
    if (!banner_.empty() && now_s() < banner_until_) {
        const ImVec2 ts = ImGui::CalcTextSize(banner_.c_str(), nullptr, false, view_.vw - 60 * dpi_);
        const float bx = c0.x + 0.5f * (view_.vw - ts.x), by = c1.y - 60 * dpi_ - ts.y;
        dl->AddRectFilled(ImVec2(bx - 12, by - 8), ImVec2(bx + ts.x + 12, by + ts.y + 8), banner_err_ ? rgba(140, 20, 30, 230) : rgba(20, 90, 60, 230), 5);
        dl->AddText(ImGui::GetFont(), ImGui::GetFontSize(), ImVec2(bx, by), rgba(255, 255, 255, 255), banner_.c_str(), nullptr, view_.vw - 60 * dpi_);
    }
    dl->PopClipRect();
}

void App::draw_profile(float width, float height)
{
    const ImVec2 p0 = ImGui::GetCursorScreenPos();
    ImDrawList *dl = ImGui::GetWindowDrawList();
    const ImVec2 p1(p0.x + width, p0.y + height);
    dl->AddRectFilled(p0, p1, rgba(18, 18, 22, 255));
    ImGui::Dummy(ImVec2(width, height));
    if (!block_ || !ds_) return;
    const TurnColumn &c = block_->centre;
    const int D = block_->D, kc = ds_->turn.kc;
    const float padl = 30 * dpi_, padb = 16 * dpi_, padt = 6 * dpi_;
    auto X = [&](double k) { return p0.x + padl + (float)(k / (D - 1)) * (width - padl - 8 * dpi_); };
    auto Y = [&](double v) { return p1.y - padb - (float)(v / 255.0) * (height - padb - padt); };
    for (int k = 0; k < D; k++)                      /* masked layers */
        if (c.other >> k & 1u) dl->AddRectFilled(ImVec2(X(k - 0.5), p0.y + padt), ImVec2(X(k + 0.5), p1.y - padb), rgba(160, 20, 50, 110));
    for (int v = 0; v <= 255; v += 64) {
        dl->AddLine(ImVec2(X(0), Y(v)), ImVec2(X(D - 1), Y(v)), rgba(60, 60, 70, 255));
        dl->AddText(ImVec2(p0.x + 2, Y(v) - 7 * dpi_), rgba(140, 140, 150, 255), std::to_string(v).c_str());
    }
    dl->AddLine(ImVec2(X(kc), p0.y + padt), ImVec2(X(kc), p1.y - padb), rgba(255, 255, 255, 160), 1);
    if (c.on && c.crest >= 0) dl->AddLine(ImVec2(X(c.crest), p0.y + padt), ImVec2(X(c.crest), p1.y - padb), rgba(255, 225, 40, 200), 2);
    if (c.in.trough >= 0) dl->AddCircleFilled(ImVec2(X(c.in.trough), Y(c.smooth[c.in.trough])), 4 * dpi_, rgba(80, 140, 255, 255));
    if (c.out.trough >= 0) dl->AddCircleFilled(ImVec2(X(c.out.trough), Y(c.smooth[c.out.trough])), 4 * dpi_, rgba(80, 140, 255, 255));
    auto poly = [&](const float *v, int lo, int hi, ImU32 col, float t) {
        for (int k = lo; k + 1 < hi; k++) dl->AddLine(ImVec2(X(k), Y(v[k])), ImVec2(X(k + 1), Y(v[k + 1])), col, t);
    };
    float st[TM_MAX_D];
    for (int k = 0; k < D; k++) st[k] = block_->stack[k];
    if (block_->has_ct) poly(block_->ct, 0, D, rgba(80, 200, 255, 200), 1.5f * dpi_);
    poly(st, 0, D, rgba(170, 170, 170, 255), 1.5f * dpi_);
    poly(c.smooth, c.lo, c.hi, rgba(255, 255, 255, 255), 2.0f * dpi_);
    poly(c.masked, 0, D, rgba(255, 90, 110, 230), 1.0f * dpi_);
    for (int k = 0; k < D; k += 5) dl->AddText(ImVec2(X(k) - 4 * dpi_, p1.y - padb + 1), rgba(160, 160, 170, 255), std::to_string(k).c_str());
    dl->AddText(ImVec2(X(0), p0.y + padt), rgba(170, 170, 180, 255), "outer");
    dl->AddText(ImVec2(X(D - 1) - 34 * dpi_, p0.y + padt), rgba(170, 170, 180, 255), "inner");
}

void App::draw_section(float width, float height)
{
    const ImVec2 p0 = ImGui::GetCursorScreenPos();
    ImDrawList *dl = ImGui::GetWindowDrawList();
    ImGui::Dummy(ImVec2(width, height));
    if (!block_ || !ds_) return;
    const int D = block_->D, W = block_->w, row = kPatch / 2;
    const float cw = width / W, ch = height / D;
    const float lo = look_.ct_lo, hi = std::max(look_.ct_lo + 1, look_.ct_hi);
    for (int k = 0; k < D; k++)
        for (int x = 0; x < W; x++) {
            const PixelMask &pm = block_->px[(size_t)row * W + x];
            const bool other = (pm.other >> k) & 1u;
            float v = block_->raw[((size_t)k * block_->h + row) * W + x];
            if (section_masked_ && other) {             /* TM3R's view: the fill level (the trough's) */
                float col[TM_MAX_D];
                for (int q = 0; q < D; q++) col[q] = block_->raw[((size_t)q * block_->h + row) * W + x];
                TurnColumn tc;
                turn_mask_column(col, ds_->turn, tc, NAN, NAN);
                v = tc.masked[k];
            }
            int g = (int)std::lround(255 * std::min(1.0f, std::max(0.0f, (v - lo) / (hi - lo))));
            ImU32 c = other && !section_masked_ ? rgba(std::min(255, g / 2 + 110), g / 3, g / 3, 255) : rgba(g, g, g, 255);
            if (!pm.on) c = rgba(g / 3, g / 3, g / 2 + 40, 255);
            dl->AddRectFilled(ImVec2(p0.x + x * cw, p0.y + k * ch), ImVec2(p0.x + (x + 1) * cw + 0.5f, p0.y + (k + 1) * ch + 0.5f), c);
        }
    const float cx = p0.x + (kPatch / 2 + 0.5f) * cw;
    dl->AddLine(ImVec2(cx, p0.y), ImVec2(cx, p0.y + height), rgba(255, 220, 40, 220), 1.5f);
    dl->AddLine(ImVec2(p0.x, p0.y + (ds_->turn.kc + 0.5f) * ch), ImVec2(p0.x + width, p0.y + (ds_->turn.kc + 0.5f) * ch), rgba(255, 255, 255, 90), 1);
}

static void text_wrapped(const std::string &s) { ImGui::TextWrapped("%s", s.c_str()); }

void App::draw_panel()
{
    const float pw = 500 * dpi_;
    ImGui::SetNextWindowPos(ImVec2((float)gfx_.w - pw, 0));
    ImGui::SetNextWindowSize(ImVec2(pw, (float)gfx_.h));
    ImGui::Begin("##panel", nullptr, ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoCollapse |
                                         ImGuiWindowFlags_NoBringToFrontOnFocus);
    ImGui::TextColored(ImVec4(0.55f, 0.85f, 1, 1), "Spiral umbilicus inspector");
    if (!ds_) {
        ImGui::TextColored(ImVec4(1, 0.4f, 0.4f, 1), "No dataset open.");
        if (!ds_err_.empty()) text_wrapped(ds_err_);
    } else {
        text_wrapped(fmt("%s  |  %s  |  sheet %s", ds_->scroll.c_str(), ds_->box.c_str(), ds_->sheet.c_str()));
        if (!cache_mesh_ || !cache_pred_)
            ImGui::TextColored(ImVec4(1, 0.6f, 0.2f, 1), "%s", fmt("slice cache incomplete (%s%s): spiral_cache --build", cache_mesh_ ? "" : "no mesh ",
                                                                  cache_pred_ ? "" : "no pred").c_str());
    }
    if (dataset_paths_.size() > 1 && ImGui::BeginCombo("dataset", ds_ ? ds_->id.c_str() : "-")) {
        for (const std::string &p : dataset_paths_)
            if (ImGui::Selectable(ann::file_stem(p.substr(p.find_last_of('\\') + 1)).c_str(), ds_ && p == ds_->path)) open_dataset(p);
        ImGui::EndCombo();
    }
    ImGui::Separator();
    if (ds_ && ImGui::CollapsingHeader("Slice", ImGuiTreeNodeFlags_DefaultOpen)) {
        int z = z_;
        ImGui::SetNextItemWidth(-60 * dpi_);
        if (ImGui::SliderInt("z", &z, ds_->bz0, ds_->bz1 - 1)) set_z(z);
        if (ImGui::Button("-128")) set_z(z_ - 128);
        ImGui::SameLine(); if (ImGui::Button("-10")) set_z(z_ - 10);
        ImGui::SameLine(); if (ImGui::Button("-1")) set_z(z_ - 1);
        ImGui::SameLine(); if (ImGui::Button("+1")) set_z(z_ + 1);
        ImGui::SameLine(); if (ImGui::Button("+10")) set_z(z_ + 10);
        ImGui::SameLine(); if (ImGui::Button("+128")) set_z(z_ + 128);
        ImGui::SameLine(); if (ImGui::Button("fit")) fit_view();
        ImGui::SetNextItemWidth(200 * dpi_);
        if (ImGui::InputText("go to z,y,x", goto_buf_, sizeof goto_buf_, ImGuiInputTextFlags_EnterReturnsTrue)) {
            double gz = 0, gy = 0, gx = 0;
            if (std::sscanf(goto_buf_, "%lf , %lf , %lf", &gz, &gy, &gx) == 3) {
                view_.cy = gy; view_.cx = gx; view_.zoom = std::max(view_.zoom, 3.0);
                set_z((int)std::lround(gz));
                banner(fmt("went to z %.0f, y %.0f, x %.0f", gz, gy, gx), false, 3);
            } else banner("go to: type z,y,x (L0 voxels), e.g. 8421,3711,3102", true, 5);
        }
        if (cur_) {
            ImGui::Text("umbilicus  y %.1f  x %.1f", cur_->axis_y, cur_->axis_x);
            if (cur_->mesh_ok)
                ImGui::Text("mesh  %zu segments, %.0f vox, normal away from the axis on %.1f%%", cur_->mesh.segs.size(), cur_->mesh.length,
                            cur_->mesh.length > 0 ? 100 * cur_->mesh.reversed_length / cur_->mesh.length : 0.0);
            ImGui::TextDisabled("slice loaded in %.0f ms", cur_->ms);
        }
        if (!stats_.empty()) {                       /* the z overview: reversed fraction; click to go */
            static std::vector<float> rf;
            rf.resize(stats_.size());
            for (size_t i = 0; i < stats_.size(); i++) rf[i] = stats_[i].len > 0 ? (float)(stats_[i].rev / stats_[i].len) : 0.0f;
            ImGui::TextDisabled("normal away from the umbilicus, per slice (click to go):");
            const ImVec2 at = ImGui::GetCursorScreenPos();
            const float pwid = ImGui::GetContentRegionAvail().x, phei = 46 * dpi_;
            ImGui::PlotLines("##rev", rf.data(), (int)rf.size(), 0, nullptr, 0.0f, 0.15f, ImVec2(pwid, phei));
            if (ImGui::IsItemClicked()) {
                const float f = (ImGui::GetIO().MousePos.x - at.x) / pwid;
                set_z(stats_.front().z + (int)std::lround(f * (stats_.size() - 1)));
            }
            const float mx = at.x + pwid * (float)(z_ - stats_.front().z) / std::max<size_t>(1, stats_.size() - 1);
            ImGui::GetWindowDrawList()->AddLine(ImVec2(mx, at.y), ImVec2(mx, at.y + phei), rgba(255, 220, 40, 255), 1.5f);
        }
    }
    if (ds_ && ImGui::CollapsingHeader("Display", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::Checkbox("CT", &look_.ct);
        ImGui::SameLine(); ImGui::SetNextItemWidth(120 * dpi_); ImGui::DragFloatRange2("window", &look_.ct_lo, &look_.ct_hi, 0.5f, 0, 255, "%.0f", "%.0f");
        const char *pm[] = {"no prediction", ds_->preds.size() > 0 ? ds_->preds[0].label.c_str() : "prediction 1",
                            ds_->preds.size() > 1 ? ds_->preds[1].label.c_str() : "prediction 2"};
        ImGui::SetNextItemWidth(260 * dpi_);
        ImGui::Combo("pred (P)", &look_.pred, pm, 3);
        if (ds_->preds.size() > 1) { ImGui::Checkbox("fixer additions (yellow)", &look_.fixer_added); ImGui::SameLine(); }
        ImGui::SetNextItemWidth(100 * dpi_); ImGui::SliderFloat("opacity", &look_.pred_alpha, 0.05f, 0.9f, "%.2f");
        ImGui::Checkbox("mesh (N)", &look_.mesh);
        ImGui::SameLine();
        const char *mm[] = {"one colour", "inward check", "chart"};
        ImGui::SetNextItemWidth(150 * dpi_);
        ImGui::Combo("colour (M)", &look_.mesh_mode, mm, 3);
        if (look_.mesh_mode == 1) ImGui::TextDisabled("green: TM3R's inward faces the umbilicus  magenta: away  grey: no normal");
        ImGui::Checkbox("umbilicus", &show_axis_);
        ImGui::SameLine(); ImGui::Checkbox("TM3R band (T)", &show_band_);
        ImGui::SameLine();
        const char *bm[] = {"patch", "point", "view"};
        ImGui::SetNextItemWidth(80 * dpi_);
        ImGui::Combo("##bandmode", &band_mode_, bm, 3);
        ImGui::SetNextItemWidth(150 * dpi_);
        ImGui::SliderFloat("band opacity", &look_.band_alpha, 0.1f, 1.0f, "%.2f");
        if (band_mode_ == 2) {
            if (view_pending_) ImGui::TextColored(ImVec4(1, 0.8f, 0.3f, 1), "reading TM3R's stacks for every mesh point in view ...");
            else if (!view_note_.empty()) ImGui::TextDisabled("%s", view_note_.c_str());
            ImGui::TextDisabled("teal: TM3R sees it  red: masked as another turn  white: surface  yellow: crest  grey: no render");
        }
    }
    if (ds_ && ImGui::CollapsingHeader("Cursor", ImGuiTreeNodeFlags_DefaultOpen)) {
        if (mouse_in_canvas_ && cur_) {
            const long long yy = (long long)std::lround(mouse_y_), xx = (long long)std::lround(mouse_x_);
            const long long iy = yy - cur_->y0, ix = xx - cur_->x0;
            std::string v = "outside the slice";
            if (iy >= 0 && ix >= 0 && iy < cur_->h && ix < cur_->w) {
                const uint8_t *px = &cur_->rgba[((size_t)iy * cur_->w + (size_t)ix) * 4];
                v = fmt("CT %u   pred %s / %s", px[0], px[1] ? "1" : "0", px[2] ? "1" : "0");
            }
            const double dy = mouse_y_ - cur_->axis_y, dx = mouse_x_ - cur_->axis_x;
            ImGui::Text("z %d  y %.1f  x %.1f   %s", z_, mouse_y_, mouse_x_, v.c_str());
            ImGui::Text("r %.1f vox from the umbilicus, angle %.1f deg", std::hypot(dy, dx), std::atan2(dy, dx) * 180 / 3.14159265358979);
        } else ImGui::TextDisabled("(move over the slice)");
    }
    if (ds_ && ImGui::CollapsingHeader("Mesh point and TM3R's mask", ImGuiTreeNodeFlags_DefaultOpen)) {
        if (!hover_.valid) ImGui::TextDisabled("Move over the mesh (click pins a point).");
        else {
            const Hover &h = hover_;
            ImGui::Text("%s z %.2f  y %.2f  x %.2f   (%.1f vox from the cursor)", pinned_ ? "PINNED" : "mesh", h.z + h.mz_off, h.y, h.x, h.dist);
            ImGui::Text("chart %d   face %u", h.chart, h.face);
            ImGui::Text("sheet pixel  row %lld  col %lld   (u %.1f, v %.1f)", h.row, h.col, h.u, h.v);
            if (!h.normal_ok) ImGui::TextColored(ImVec4(0.8f, 0.8f, 0.8f, 1), "no render normal (degenerate UV)");
            else ImGui::TextColored(h.reversed ? ImVec4(1, 0.3f, 1, 1) : ImVec4(0.4f, 1, 0.5f, 1), "normal (x y z) %.2f %.2f %.2f: %s", h.n[0], h.n[1],
                                    h.n[2], h.reversed ? "points AWAY from the umbilicus" : "points toward the umbilicus");
            if (block_ && block_->row == h.row && block_->col == h.col) {
                const SheetWhere &w = block_->where;
                if (w.block >= 0) ImGui::Text("export block b%02d, ledger piece #%d (mirror px %lld)", w.block, w.ledger_piece, w.px_mirror);
                if (w.piece >= 0) ImGui::Text("strip piece %d%s", w.piece, w.piece_tray ? " (tray)" : "");
                if (!w.line.empty() && w.closeup.empty()) ImGui::Text("annotator %s  crop (%lld, %lld)  page (%lld, %lld)", w.line.c_str(), w.crop_x, w.crop_y, w.page_x, w.page_y);
                else if (!w.closeup.empty()) ImGui::TextColored(ImVec4(1, 0.8f, 0.3f, 1), "replaced in %s by close-up %s", w.line.c_str(), w.closeup.c_str());
                else ImGui::TextDisabled("not on a served annotator line");
                const TurnColumn &c = block_->centre;
                const int kc = ds_->turn.kc;
                ImGui::Separator();
                ImGui::Text("TM3R (%s): %s", ds_->turn.mode_name().c_str(), ds_->model_label.c_str());
                if (!c.on) ImGui::TextColored(ImVec4(0.7f, 0.7f, 1, 1), "a layer is 0 here (off the sheet / no render): not masked");
                else {
                    ImGui::Text("crest k=%d (%+d)", c.crest, c.crest - kc);
                    auto side = [&](const char *nm, const TurnSide &s, bool inner) {
                        const bool capped = (inner && ds_->turn.MODE != TM_RISE) || (!inner && ds_->turn.MODE == TM_CAP2);
                        std::string t = fmt("%s: ", nm);
                        if (s.window) t += fmt("gap %.0f grey at k=%d (%+d); ", s.depth, s.trough, s.trough - kc);
                        t += capped ? (s.gap ? "cut beyond the gap" : fmt("no gap >= %.0f: cap at crest%c%d", ds_->turn.MIN_GAP, inner ? '+' : '-', inner ? ds_->turn.CAP_IN : ds_->turn.CAP_OUT))
                                    : (s.gap ? "rise rule held" : "rise rule did not hold");
                        if (s.cut >= 0) t += inner ? fmt(" -> masked k >= %d (%+d)", s.cut, s.cut - kc) : fmt(" -> masked k <= %d (%+d)", s.cut, s.cut - kc);
                        else t += " -> nothing masked";
                        text_wrapped(t);
                    };
                    side("inner", c.in, true);
                    side("outer", c.out, false);
                    int keep_lo = 0, keep_hi = block_->D - 1;
                    while (keep_lo < block_->D && (c.other >> keep_lo & 1u)) keep_lo++;
                    while (keep_hi >= 0 && (c.other >> keep_hi & 1u)) keep_hi--;
                    ImGui::Text("TM3R sees k %d..%d (%+d..%+d) of its own turn", keep_lo, keep_hi, keep_lo - kc, keep_hi - kc);
                }
                draw_profile(ImGui::GetContentRegionAvail().x, 150 * dpi_);
                ImGui::TextDisabled("grey: stack  white: smoothed  red: as TM3R sees it  blue: CT along the normal");
                if (block_->has_ct)
                    ImGui::TextColored(block_->ct_r > 0.8f ? ImVec4(0.6f, 0.9f, 0.6f, 1) : ImVec4(1, 0.5f, 0.3f, 1), "render vs CT along the normal: r %.2f", block_->ct_r);
                ImGui::Text("depth section (row %lld, cols %lld..%lld)", h.row, block_->c0, block_->c0 + block_->w - 1);
                ImGui::SameLine();
                ImGui::Checkbox("as TM3R sees it", &section_masked_);
                draw_section(ImGui::GetContentRegionAvail().x, 21 * 5 * dpi_);
                ImGui::TextDisabled("patch: %d of %d on-sheet pixels masked somewhere; stack read in %.0f ms", block_->masked_px, block_->on_px, block_->ms);
            } else ImGui::TextColored(ImVec4(1, 0.8f, 0.3f, 1), stack_pending_ ? "reading the TM3R stack ..." : "(no stack)");
        }
    }
    if (ds_ && ImGui::CollapsingHeader("Busted areas", ImGuiTreeNodeFlags_DefaultOpen)) {
        if (ImGui::Button("Flag a busted area here (B)")) begin_flag();
        text_wrapped("log: " + busted_log_);
        for (int i = (int)busted_.size() - 1; i >= 0 && i >= (int)busted_.size() - 12; i--) {
            const BustedListItem &b = busted_[(size_t)i];
            ImGui::PushID(i);
            if (ImGui::SmallButton("go")) {
                view_.cy = b.y; view_.cx = b.x; view_.zoom = std::max(view_.zoom, 3.0);
                set_z(b.z);
            }
            ImGui::SameLine();
            text_wrapped(fmt("%s z %d: %s - %s", b.id.c_str(), b.z, b.category.c_str(), b.reason.c_str()));
            ImGui::PopID();
        }
    }
    if (ImGui::CollapsingHeader("Keys")) {
        text_wrapped("wheel / W S / arrows: slice (Shift x10; PgUp/PgDn 128)  Ctrl+wheel: zoom  drag: pan  Home: fit  click on the mesh: pin  "
                     "Esc / right-click: release  B: flag a busted area  M: mesh colour  N: mesh  P: prediction  T: TM3R band");
    }
    ImGui::End();
}

/* ------------------------------------------------------------------------------------------------- busted areas */
void App::begin_flag()
{
    if (!ds_ || flag_open_) return;
    flag_request_ = true;
    flag_reason_[0] = '\0';
}

void App::busted_dialog()
{
    if (flag_request_) { ImGui::OpenPopup("Flag a busted area"); flag_request_ = false; flag_open_ = true; }
    ImGui::SetNextWindowSize(ImVec2(620 * dpi_, 0), ImGuiCond_Appearing);
    if (ImGui::BeginPopupModal("Flag a busted area", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
        text_wrapped(fmt("z %d, cursor (y %.1f, x %.1f)%s", z_, mouse_y_, mouse_x_,
                         hover_.valid ? fmt("; mesh point (y %.1f, x %.1f), sheet row %lld col %lld", hover_.y, hover_.x, hover_.row, hover_.col).c_str() : "; no mesh point"));
        ImGui::SetNextItemWidth(-1);
        ImGui::Combo("##cat", &flag_cat_, kBustedCategories, kBustedCategoryCount);
        if (ImGui::IsWindowAppearing()) ImGui::SetKeyboardFocusHere();
        ImGui::InputTextMultiline("##why", flag_reason_, sizeof flag_reason_, ImVec2(-1, 110 * dpi_));
        ImGui::TextDisabled("why it is busted (Ctrl+Enter saves, Esc cancels)");
        const bool save = ImGui::Button("Save") || (ImGui::GetIO().KeyCtrl && ImGui::IsKeyPressed(ImGuiKey_Enter));
        ImGui::SameLine();
        const bool cancel = ImGui::Button("Cancel") || ImGui::IsKeyPressed(ImGuiKey_Escape) || flag_cancel_;
        flag_cancel_ = false;
        if (save || cancel) {
            ImGui::CloseCurrentPopup();
            flag_open_ = false;
            if (save) finish_flag();
            else banner("flag cancelled", false, 2);
        }
        ImGui::EndPopup();
    } else flag_open_ = false;
}

void App::finish_flag()
{
    BustedEntry &e = flag_entry_;
    e = BustedEntry();
    e.utc = ann::utc_iso();
    e.category = kBustedCategories[std::max(0, std::min(kBustedCategoryCount - 1, flag_cat_))];
    e.reason = flag_reason_;
    e.z = z_;
    e.cur_y = mouse_in_canvas_ || !hover_.valid ? mouse_y_ : hover_.y;
    e.cur_x = mouse_in_canvas_ || !hover_.valid ? mouse_x_ : hover_.x;
    if (cur_) {
        e.axis_y = cur_->axis_y; e.axis_x = cur_->axis_x;
        const long long iy = (long long)std::lround(e.cur_y) - cur_->y0, ix = (long long)std::lround(e.cur_x) - cur_->x0;
        if (iy >= 0 && ix >= 0 && iy < cur_->h && ix < cur_->w) {
            const uint8_t *px = &cur_->rgba[((size_t)iy * cur_->w + (size_t)ix) * 4];
            e.ct_value = px[0];
            if (cur_->pred_ok[0]) e.pred_fixed = px[1] ? 1 : 0;
            if (cur_->pred_ok[1]) e.pred_f0 = px[2] ? 1 : 0;
        }
    }
    e.r_axis = std::hypot(e.cur_y - e.axis_y, e.cur_x - e.axis_x);
    e.ang_deg = std::atan2(e.cur_y - e.axis_y, e.cur_x - e.axis_x) * 180 / 3.14159265358979;
    if (hover_.valid && cur_ && hover_.z == cur_->z) {
        const Hover &h = hover_;
        e.on_mesh = true;
        e.my = h.y; e.mx = h.x; e.mz = h.z + h.mz_off; e.mdist = std::hypot(e.cur_y - h.y, e.cur_x - h.x);
        e.u = h.u; e.v = h.v; e.row = h.row; e.col = h.col;
        e.chart = h.chart; e.face = h.face;
        for (int k = 0; k < 3; k++) e.n[k] = h.n[k];
        e.normal_ok = h.normal_ok; e.reversed = h.reversed;
        const double ty = e.axis_y - h.y, tx = e.axis_x - h.x, tl = std::hypot(ty, tx), nl = std::hypot(h.n[0], h.n[1]);
        e.inward_dot = tl > 0 && nl > 0 ? (h.n[1] * ty + h.n[0] * tx) / (tl * nl) : 0;
        if (block_ && block_->row == h.row && block_->col == h.col) {
            e.where = block_->where;
            e.has_mask = true;
            e.mask = block_->centre;
            e.depth = block_->D;
            e.kc = ds_->turn.kc;
            std::memcpy(e.stack, block_->stack, sizeof e.stack);
            e.has_ct = block_->has_ct;
            std::memcpy(e.ct, block_->ct, sizeof e.ct);
            e.ct_r = block_->ct_r;
        }
    }
    e.zoom = view_.zoom;
    capture_pending_ = true;                         /* the next frame, without the dialog, is the screenshot */
    capture_frames_ = 2;
    banner("saving the busted area ...", false, 10);
}

/* ------------------------------------------------------------------------------------------------- the frame */
bool App::idle() const
{
    const bool view_current = band_mode_ != 2 || !show_band_ || view_.zoom < 1.5 || !cur_ || !cur_->mesh_ok || vm_z_ == cur_->z;
    return !slice_pending_ && !stack_pending_ && !view_pending_ && view_current && !capture_pending_ && saver_.backlog() == 0 &&
           loader_.backlog() <= 0;
}

void App::run_script()
{
    if (!script_.active || script_.quit) return;
    if (!ds_ && ds_err_.empty()) return;              /* the dataset is still opening */
    if (script_.waiting) {
        if (idle() && cur_ && cur_->z == z_) { script_.waiting = false; }
        else if (now_s() - script_.wait_since > 120) { log_line_now("script: wait timed out"); script_.fails++; script_.waiting = false; }
        else return;
    }
    if (!script_.shot_path.empty()) {                 /* a screenshot is taken in frame() */
        return;
    }
    if (script_.at >= script_.lines.size()) { script_.quit = true; return; }
    std::string line = script_.lines[script_.at++];
    while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
    if (line.empty() || line[0] == '#') return;
    log_line_now("script: " + line);
    char cmd[64] = {0};
    std::sscanf(line.c_str(), "%63s", cmd);
    std::string c = cmd, rest = line.size() > c.size() ? line.substr(c.size() + 1) : std::string();
    double a = 0, b = 0;
    if (c == "slice") set_z(std::atoi(rest.c_str()));
    else if (c == "center" && std::sscanf(rest.c_str(), "%lf %lf", &a, &b) == 2) { view_.cy = a; view_.cx = b; }
    else if (c == "zoom") view_.zoom = std::atof(rest.c_str());
    else if (c == "wait") {
        if (!ds_) { log_line_now("script: FAIL wait: no dataset is open (" + ds_err_ + ")"); script_.fails++; script_.quit = true; }
        else { script_.waiting = true; script_.wait_since = now_s(); }
    }
    else if (c == "hover" && std::sscanf(rest.c_str(), "%lf %lf", &a, &b) == 2) {
        set_hover_from(a, b, 25.0);
        pinned_ = hover_.valid;
        mouse_y_ = a; mouse_x_ = b;
        if (!hover_.valid) log_line_now("script: no mesh within 25 vox of the hover point");
    } else if (c == "mesh_mode") look_.mesh_mode = std::atoi(rest.c_str());
    else if (c == "pred") look_.pred = std::atoi(rest.c_str());
    else if (c == "band_mode") band_mode_ = std::atoi(rest.c_str());
    else if (c == "section_masked") section_masked_ = std::atoi(rest.c_str()) != 0;
    else if (c == "open_flag") { begin_flag(); std::snprintf(flag_reason_, sizeof flag_reason_, "%s", rest.c_str()); }
    else if (c == "cancel_flag") flag_cancel_ = true;
    else if (c == "band_alpha") look_.band_alpha = (float)std::atof(rest.c_str());
    else if (c == "shot") { script_.shot_path = rest; script_.shot_frames = 3; }
    else if (c == "flag") {
        size_t bar = rest.find('|');
        std::string cat = bar == std::string::npos ? rest : rest.substr(0, bar), why = bar == std::string::npos ? "" : rest.substr(bar + 1);
        while (!cat.empty() && cat.back() == ' ') cat.pop_back();
        while (!why.empty() && why.front() == ' ') why.erase(why.begin());
        flag_cat_ = kBustedCategoryCount - 1;
        for (int i = 0; i < kBustedCategoryCount; i++) if (cat == kBustedCategories[i]) flag_cat_ = i;
        std::snprintf(flag_reason_, sizeof flag_reason_, "%s", why.c_str());
        finish_flag();
    } else if (c == "expect_hover") { if (!hover_.valid) { log_line_now("script: FAIL expect_hover"); script_.fails++; } }
    else if (c == "expect_mesh") { if (!cur_ || !cur_->mesh_ok || cur_->mesh.segs.empty()) { log_line_now("script: FAIL expect_mesh"); script_.fails++; } }
    else if (c == "expect_mask") {
        if (!block_ || !block_->ok || !block_->centre.on) { log_line_now("script: FAIL expect_mask"); script_.fails++; }
    } else if (c == "expect_busted") {
        const int want = std::atoi(rest.c_str());
        if ((int)busted_.size() != want) { log_line_now(fmt("script: FAIL expect_busted %d, have %zu", want, busted_.size())); script_.fails++; }
    } else if (c == "quit") script_.quit = true;
    else { log_line_now("script: unknown command " + c); script_.fails++; }
}

void App::frame()
{
    drain_inbox();
    ImGui_ImplDX11_NewFrame();
    ImGui_ImplWin32_NewFrame();
    ImGui::NewFrame();
    const float pw = 500 * dpi_;
    view_.vx = 0; view_.vy = 0;
    view_.vw = std::max(100.0f, (float)gfx_.w - pw);
    view_.vh = (float)gfx_.h;
    if (script_.active) run_script();
    canvas_input();
    update_hover();
    request_view_mask();
    draw_overlays();
    draw_panel();
    busted_dialog();
    ImGui::Render();
    gfx_.begin_frame(0.06f, 0.06f, 0.07f);
    rend_.draw(gfx_, view_, look_);
    ImGui_ImplDX11_RenderDrawData(ImGui::GetDrawData());
    if (capture_pending_ && --capture_frames_ <= 0) {   /* the busted area's screenshot, then its entry */
        capture_pending_ = false;
        auto px = std::make_shared<std::vector<uint8_t>>();
        int w = 0, h = 0;
        gfx_.grab_rgb(*px, w, h);
        std::shared_ptr<Dataset> ds = ds_;
        BustedEntry e = flag_entry_;
        std::shared_ptr<SheetMap> sm = sheet_;
        const std::string md = busted_log_, jsonl = jsonl_of(busted_log_);
        saver_.post([this, ds, e, px, w, h, md, jsonl, sm]() mutable {
            if (!ds) return;
            std::string dir = md.substr(0, md.find_last_of("\\/"));
            ann::make_dirs(dir + "\\busted");
            if (!ann::file_exists(dir + "\\README.md"))
                ann::write_atomic(dir + "\\README.md", "# " + ds->scroll + " inspector notes\n\nThe busted-area logs of spiral_inspector.exe "
                                  "(src/inspector/): `<dataset>_busted_areas.md` (+ `.jsonl`, `busted/<id>.png`). Written by the user's "
                                  "flags (key B) only. Tier: **KEEP** (the user's notes; agents read them to debug). Nothing else writes here.\n");
            if (e.on_mesh && !e.has_mask && sm) e.where = sm->where(e.row, e.col);
            e.id = busted_next_id(jsonl);
            std::string png = dir + "\\busted\\" + e.id + ".png", err;
            if (!px->empty() && ann::png_write_rgb(png, px->data(), w, h, err)) e.screenshot = png;
            if (!ann::file_exists(md)) ann::append_file(md, busted_header(*ds));
            const bool ok = ann::append_file(md, busted_markdown(e, *ds, ds->turn)) && ann::append_file(jsonl, busted_json(e, *ds));
            auto list = busted_list(jsonl);
            const std::string id = e.id;
            post_ui([this, ok, id, md, list] {
                busted_ = list;
                banner(ok ? id + " saved to " + md : "could not write " + md, !ok, ok ? 8 : 30);
            });
        });
    }
    if (script_.active && !script_.shot_path.empty() && --script_.shot_frames <= 0) {
        std::vector<uint8_t> px;
        int w = 0, h = 0;
        std::string err;
        if (!gfx_.grab_rgb(px, w, h) || !ann::png_write_rgb(script_.shot_path, px.data(), w, h, err)) {
            log_line_now("script: FAIL shot " + script_.shot_path + " " + err);
            script_.fails++;
        } else log_line_now("script: wrote " + script_.shot_path);
        script_.shot_path.clear();
    }
    gfx_.present(true);
}

/* ------------------------------------------------------------------------------------------------- run */
int App::run(HINSTANCE inst, int show, const Options &opt)
{
    g_app = this;
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    {
        wchar_t buf[MAX_PATH];
        GetModuleFileNameW(nullptr, buf, MAX_PATH);
        exe_ = ann::narrow(buf);
    }
    root_ = find_repo_root(exe_);
    if (root_.empty()) root_ = ".";
    const char *off = std::getenv("SPIRAL_TEST_OFFSCREEN");
    offscreen_ = (off && std::atoi(off) == 1) || !opt.shot.empty();
    if (!offscreen_) st_.load();
    look_ = st_.look;
    band_mode_ = std::max(0, std::min(2, st_.band_mode));
    std::string dataset = opt.dataset.empty() ? st_.dataset : opt.dataset;
    dataset_paths_ = list_datasets(root_);
    if (dataset.empty() && !dataset_paths_.empty()) dataset = dataset_paths_.front();
    std::string script_text;
    if (!opt.shot.empty()) {                         /* --shot <dataset> <z,y,x> <png>: a picture for an agent */
        script_text = opt.shot;
        script_.active = true;
    } else if (offscreen_) {
        if (const char *sp = std::getenv("SPIRAL_TEST_SCRIPT")) {
            if (ann::read_file(sp, script_text)) script_.active = true;
            else { log_line_now(std::string("script: cannot read ") + sp); return 2; }
        }
    }
    if (script_.active)
        for (size_t at = 0; at < script_text.size();) {
            size_t nl = script_text.find('\n', at);
            if (nl == std::string::npos) nl = script_text.size();
            script_.lines.push_back(script_text.substr(at, nl - at));
            at = nl + 1;
        }
    WNDCLASSEXW wc = {sizeof wc};
    wc.style = CS_CLASSDC;
    wc.lpfnWndProc = wndproc_thunk;
    wc.hInstance = inst;
    wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
    wc.hIcon = LoadIcon(nullptr, IDI_APPLICATION);
    wc.lpszClassName = L"VesuviusSpiralInspector";
    RegisterClassExW(&wc);
    int tw = 1800, th = 1050;
    if (const char *sz = std::getenv("SPIRAL_TEST_SIZE")) std::sscanf(sz, "%dx%d", &tw, &th);
    hwnd_ = CreateWindowExW(offscreen_ ? WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW : 0, wc.lpszClassName, L"Spiral umbilicus inspector",
                            WS_OVERLAPPEDWINDOW, offscreen_ ? -20000 : st_.win_x, offscreen_ ? -20000 : st_.win_y,
                            offscreen_ ? tw : st_.win_w, offscreen_ ? th : st_.win_h, nullptr, nullptr, inst, nullptr);
    if (!hwnd_) return 1;
    std::string err;
    if (!gfx_.init(hwnd_, err) || !rend_.init(gfx_, err)) {
        log_line_now("Direct3D 11: " + err);
        if (!offscreen_) MessageBoxW(hwnd_, ann::widen("Direct3D 11: " + err).c_str(), L"Spiral umbilicus inspector", MB_ICONERROR);
        return 1;
    }
    ShowWindow(hwnd_, offscreen_ ? SW_SHOWNOACTIVATE : st_.maximized ? SW_SHOWMAXIMIZED : show);
    UpdateWindow(hwnd_);
    dpi_ = GetDpiForWindow(hwnd_) / 96.0f;
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO &io = ImGui::GetIO();
    io.IniFilename = nullptr;
    ImGui::StyleColorsDark();
    ImGui::GetStyle().WindowRounding = 0;
    ImGui::GetStyle().FrameRounding = 3;
    ImGui::GetStyle().ScaleAllSizes(dpi_);
    if (ann::file_exists("C:\\Windows\\Fonts\\segoeui.ttf")) io.Fonts->AddFontFromFileTTF("C:\\Windows\\Fonts\\segoeui.ttf", 16.0f * dpi_);
    ImGui_ImplWin32_Init(hwnd_);
    ImGui_ImplDX11_Init(gfx_.dev, gfx_.ctx);
    loader_.start();
    stacker_.start();
    saver_.start();
    warmer_.start();
    log_line_now("start: " + exe_ + ", GPU " + gfx_.adapter + (offscreen_ ? ", off-screen" : ""));
    if (st_.zoom > 0 && opt.shot.empty()) { view_.cy = st_.cy; view_.cx = st_.cx; view_.zoom = st_.zoom; view_set_ = true; }
    if (opt.has_goto) {
        st_.z = (int)std::lround(opt.goto_z);
        view_.cy = opt.goto_y; view_.cx = opt.goto_x; view_.zoom = std::max(3.0, view_.zoom); view_set_ = true;
    }
    if (dataset.empty()) banner("no dataset: make one with scripts/inspector/spiral_dataset.py make <line prefix>", true, 60);
    else open_dataset(dataset);
    bool done = false;
    while (!done) {
        MSG msg;
        while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
            if (msg.message == WM_QUIT) done = true;
            need_frames_ = std::max(need_frames_, 2);
        }
        if (done) break;
        if (script_.active && script_.quit && saver_.backlog() == 0 && !capture_pending_) break;
        const bool busy = slice_pending_ || stack_pending_ || view_pending_ || capture_pending_ || panning_ || script_.active ||
                          now_s() < banner_until_ + 0.2;
        if (need_frames_ > 0 || busy) {
            frame();
            if (need_frames_ > 0) need_frames_--;
        } else {
            MsgWaitForMultipleObjects(0, nullptr, FALSE, 250, QS_ALLINPUT);
            need_frames_ = std::max(need_frames_, 1);
        }
    }
    if (!offscreen_) {
        WINDOWPLACEMENT wp = {sizeof wp};
        if (GetWindowPlacement(hwnd_, &wp)) {
            st_.maximized = wp.showCmd == SW_SHOWMAXIMIZED;
            st_.win_x = wp.rcNormalPosition.left; st_.win_y = wp.rcNormalPosition.top;
            st_.win_w = wp.rcNormalPosition.right - wp.rcNormalPosition.left; st_.win_h = wp.rcNormalPosition.bottom - wp.rcNormalPosition.top;
        }
        st_.cy = view_.cy; st_.cx = view_.cx; st_.zoom = view_.zoom; st_.look = look_; st_.band_mode = band_mode_;
        const std::string text = st_.dump(), path = ann::join_path(app_dir(), "settings.json");
        saver_.post([text, path] { ann::write_atomic(path, text); });
    }
    epoch_++;
    view_gen_++;
    stack_gen_++;
    loader_.stop();
    stacker_.stop();
    saver_.stop();
    warmer_.stop();
    ImGui_ImplDX11_Shutdown();
    ImGui_ImplWin32_Shutdown();
    ImGui::DestroyContext();
    rend_.shutdown();
    gfx_.shutdown();
    DestroyWindow(hwnd_);
    log_line_now(fmt("exit: %d script failure(s)", script_.fails));
    return script_.fails;
}

/* a crash leaves a line in the log and a minidump next to it (for the agent who reads spiral_inspector.log) */
static LONG WINAPI crash_filter(EXCEPTION_POINTERS *ep)
{
    char b[160];
    std::snprintf(b, sizeof b, "CRASH: exception 0x%08lx at %p", ep && ep->ExceptionRecord ? ep->ExceptionRecord->ExceptionCode : 0ul,
                  ep && ep->ExceptionRecord ? ep->ExceptionRecord->ExceptionAddress : nullptr);
    log_line_now(b);
    std::string path = ann::join_path(app_dir(), "crash_" + std::to_string(GetCurrentProcessId()) + ".dmp");
    HANDLE f = CreateFileW(ann::widen(path).c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f != INVALID_HANDLE_VALUE) {
        MINIDUMP_EXCEPTION_INFORMATION mi = {GetCurrentThreadId(), ep, FALSE};
        MiniDumpWriteDump(GetCurrentProcess(), GetCurrentProcessId(), f, MiniDumpWithIndirectlyReferencedMemory, ep ? &mi : nullptr, nullptr, nullptr);
        CloseHandle(f);
        log_line_now("CRASH: minidump " + path);
    }
    return EXCEPTION_CONTINUE_SEARCH;
}

int inspector_main(void *hinstance, int show, const Options &opt)
{
    SetUnhandledExceptionFilter(crash_filter);
    int rc = 0;
    {
        auto app = std::make_unique<App>();
        rc = app->run((HINSTANCE)hinstance, show, opt);
    }
    g_app = nullptr;
    return rc;
}

int inspector_selftest(const std::string &scratch, const std::string &root)
{
    int fails = 0;
    fails += turnmask_selftest(root + "\\tests\\spiral_inspector\\turnmask_golden.bin");
    fails += data_selftest(scratch + "\\data");
    fails += busted_selftest(scratch + "\\busted");
    /* the dataset of record parses, and its turn mask is TM3R's (cap2, era constants) */
    {
        Dataset ds;
        std::string err;
        const std::string p = root + "\\configs\\inspector\\PHerc0211_21cube_fix2.json";
        if (ann::file_exists(p)) {
            if (!ds.load(p, err) || !ds.has_turn || ds.turn.MODE != TM_CAP2 || ds.turn.CAP_OUT != 8 || ds.turn.MIN_GAP != 25.0f || ds.turn.kc != 10) {
                std::fprintf(stderr, "  inspector: the PHerc0211 dataset (%s)\n", err.c_str());
                fails++;
            }
        }
    }
    std::fprintf(stderr, "spiral_inspector selftest: %d failure(s)\n", fails);
    return fails;
}

}  // namespace si
