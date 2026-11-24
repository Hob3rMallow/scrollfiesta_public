#include "ia_app.h"
#include "ia_audit.h"

#include "../annotator/ann_gpu.h"
#include "../annotator/ann_io.h"
#include "../annotator/ann_labels.h"
#include "../annotator/ann_platform.h"
#include "../annotator/ann_workspace.h"
#include "../orchestrator/orch_http.h"
#include "../orchestrator/orch_json.h"
#include "../orchestrator/orch_machine.h"

#include "imgui.h"
#ifdef _WIN32
#include "imgui_impl_dx11.h"
#include "imgui_impl_win32.h"

#include <shellapi.h>
#include <tlhelp32.h>
#include <dbghelp.h>
#else
#include "../annotator/ann_glfw.h"                        /* the window on Linux: GLFW + OpenGL 3.3 (the toolchain port) */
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
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <thread>

#ifdef _WIN32
extern IMGUI_IMPL_API LRESULT ImGui_ImplWin32_WndProcHandler(HWND hWnd, UINT msg, WPARAM wParam, LPARAM lParam);
#else
typedef void *HINSTANCE;                                  /* inkaudit_main's argument: unused off Windows */
#endif

namespace ia {

using ann::Box;
using ann::Canvas;
using ann::CanvasLook;
using ann::CanvasView;
using ann::Gpu;
using ann::Gray8;
using ann::NativeWindow;
using ann::Region;
using ann::TaskQueue;
using ann::TileLayer;
using ann::Turn;
using ann::Workspace;
using ann::join_path;

static const char *const kEngineNames[3] = {"lastlayer", "rollback", "tracin"};
static const char *const kEngineLabels[3] = {"last layer (influence function)", "rollback (head, exact replay)",
                                            "TracIn (whole network, exact replay)"};
#ifdef _WIN32
static const int kWakeMsg = WM_APP + 1;
static void wake_ui(HWND w) { PostMessageW(w, kWakeMsg, 0, 0); }
#else
static void wake_ui(NativeWindow) { ann::glfw_wake(); }
#endif

static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

/* ---- the log: %LOCALAPPDATA%\VesuviusInkAudit\inkaudit.log, written by a logger thread ---------------------- */

static std::string app_dir()
{
    std::string dir = ann::app_data_dir("VesuviusInkAudit");
    ann::make_dirs(dir);
    return dir;
}

static void log_write(const std::string &line)
{
    static std::mutex mu;
    static std::string path;
    std::lock_guard<std::mutex> lk(mu);
    if (path.empty()) {
        path = join_path(app_dir(), "inkaudit.log");
        uint64_t mt = 0, sz = 0;
        if (ann::file_stamp(path, mt, sz) && sz > (8u << 20)) ann::move_file(path, path + ".old");
    }
    ann::append_file(path, line);
}

static std::string log_stamp(const std::string &s)
{
#ifdef _WIN32
    return ann::utc_iso().substr(0, 19) + " [" + std::to_string(GetCurrentProcessId()) + "] " + s + "\r\n";
#else
    return ann::utc_iso().substr(0, 19) + " [" + std::to_string(getpid()) + "] " + s + "\r\n";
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

/* ---- the annotator's label pyramid and turned uploads (copied from ann_app.cpp, where they are file-private) ---- */

static inline uint8_t code_bits(uint8_t c) { return c ? (uint8_t)(1u << (c - 1)) : 0; }

struct LabelPyr {
    int w = 0, h = 0;
    std::vector<std::vector<uint8_t>> lv;
    int lw(int L) const { return (w + (1 << L) - 1) >> L; }
    int lh(int L) const { return (h + (1 << L) - 1) >> L; }
    void row0(const uint8_t *codes, const std::vector<Turn> &turns, int y, int x0, int x1)
    {
        uint8_t *dst = &lv[0][(size_t)y * w];
        const uint8_t *src = codes + (size_t)y * w;
        for (int x = x0; x < x1; x++) dst[x] = code_bits(src[x]);
        for (const Turn &t : turns) {
            if (y < t.y0 || y >= t.y1 || t.x1 <= x0 || t.x0 >= x1) continue;
            int sy = (t.t == ann::TURN_FLIP_UD || t.t == ann::TURN_ROT180) ? t.y0 + t.y1 - 1 - y : y;
            bool lr = t.t == ann::TURN_FLIP_LR || t.t == ann::TURN_ROT180;
            const uint8_t *s = codes + (size_t)sy * w;
            for (int x = std::max(x0, t.x0); x < std::min(x1, t.x1); x++) dst[x] = code_bits(s[lr ? t.x0 + t.x1 - 1 - x : x]);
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
    void build(const uint8_t *codes, int W, int H, const std::vector<Turn> &turns)
    {
        w = W;
        h = H;
        lv.clear();
        int n = 1;
        for (int m = std::max(W, H); m > 1; m = (m + 1) >> 1) n++;
        for (int L = 0; L < n; L++) lv.emplace_back((size_t)lw(L) * lh(L), (uint8_t)0);
        for (int y = 0; y < H; y++) row0(codes, turns, y, 0, W);
        mips(0, 0, W, H);
    }
};

static void upload_turned(Gpu &g, TileLayer &L, const Gray8 &img, const std::vector<Turn> &turns, int y0, int y1)
{
    y0 = std::max(0, y0);
    y1 = std::min(img.h, y1);
    std::vector<uint8_t> buf;
    for (int a = y0; a < y1; a += 256) {
        int b = std::min(y1, a + 256);
        buf.resize((size_t)(b - a) * img.w);
        for (int y = a; y < b; y++) {
            uint8_t *dst = &buf[(size_t)(y - a) * img.w];
            std::memcpy(dst, &img.px[(size_t)y * img.w], (size_t)img.w);
            for (const Turn &t : turns) {
                if (y < t.y0 || y >= t.y1) continue;
                int sy = (t.t == ann::TURN_FLIP_UD || t.t == ann::TURN_ROT180) ? t.y0 + t.y1 - 1 - y : y;
                bool lr = t.t == ann::TURN_FLIP_LR || t.t == ann::TURN_ROT180;
                const uint8_t *s = &img.px[(size_t)sy * img.w];
                for (int x = t.x0; x < t.x1; x++) dst[x] = s[lr ? t.x0 + t.x1 - 1 - x : x];
            }
        }
        L.upload_rows(g, buf.data(), a, b);
    }
}

/* crop-frame runs -> display-frame runs (the turns are involutions) */
static std::vector<Run> to_display(const std::vector<Run> &crop, const std::vector<Turn> &turns)
{
    std::vector<Run> d = crop;
    ann::runs_through_turns(d, turns);
    return d;
}

/* the mean of an 8-bit map (/255) over crop runs; -1 when nothing is inside */
static double mean_under(const Gray8 &map, const std::vector<Run> &runs)
{
    if (map.px.empty()) return -1;
    double s = 0;
    long long n = 0;
    for (const Run &r : runs) {
        if (r.y < 0 || r.y >= map.h) continue;
        for (int x = std::max(0, r.x0); x <= std::min(map.w - 1, r.x1); x++) { s += map.px[(size_t)r.y * map.w + x]; n++; }
    }
    return n ? s / n / 255.0 : -1;
}

/* ---- settings: %LOCALAPPDATA%\VesuviusInkAudit\settings.json --------------------------------------------- */

struct Settings {
    std::string run, scroll, region, map = "tuned";       /* tuned | base | none */
    float opacity = 0.55f, gain = 1.0f, offset = 0.0f, label_opacity = 0.7f, brush = 8.0f;
    bool labels_on = true, marks_on = true;
    int top = 40, cmap = 0;
    bool eng[3] = {true, true, true};
    int win_x = 80, win_y = 60, win_w = 1600, win_h = 1000;
    bool maximized = true;
    std::string gpu;

    static std::string path() { return join_path(app_dir(), "settings.json"); }
    void load()
    {
        std::string text;
        Json j;
        if (!ann::read_file(path(), text) || orch::json_parse(text, j)) return;
        run = j.str("run"); scroll = j.str("scroll"); region = j.str("region"); map = j.str("map", "tuned");
        opacity = (float)j.num("opacity", 0.55); gain = (float)j.num("gain", 1); offset = (float)j.num("offset", 0);
        label_opacity = (float)j.num("label_opacity", 0.7); brush = (float)j.num("brush", 8);
        labels_on = j.flag("labels_on", true); marks_on = j.flag("marks_on", true);
        top = (int)j.i64("top", 40); cmap = (int)j.i64("cmap", 0);
        for (int i = 0; i < 3; i++) eng[i] = j.flag(std::string("eng_") + kEngineNames[i], true);
        win_x = (int)j.i64("win_x", 80); win_y = (int)j.i64("win_y", 60); win_w = (int)j.i64("win_w", 1600); win_h = (int)j.i64("win_h", 1000);
        maximized = j.flag("maximized", true);
        gpu = j.str("gpu");
    }
    void save() const
    {
        Json j = Json::object();
        j.set("run", Json::string(run)); j.set("scroll", Json::string(scroll)); j.set("region", Json::string(region));
        j.set("map", Json::string(map)); j.set("opacity", Json::number(opacity)); j.set("gain", Json::number(gain));
        j.set("offset", Json::number(offset)); j.set("label_opacity", Json::number(label_opacity)); j.set("brush", Json::number(brush));
        j.set("labels_on", Json::boolean(labels_on)); j.set("marks_on", Json::boolean(marks_on));
        j.set("top", Json::number(top)); j.set("cmap", Json::number(cmap));
        for (int i = 0; i < 3; i++) j.set(std::string("eng_") + kEngineNames[i], Json::boolean(eng[i]));
        j.set("win_x", Json::number(win_x)); j.set("win_y", Json::number(win_y)); j.set("win_w", Json::number(win_w)); j.set("win_h", Json::number(win_h));
        j.set("maximized", Json::boolean(maximized));
        j.set("gpu", Json::string(gpu));
        ann::write_atomic(path(), j.dump(true));
    }
};

/* ---- the orchestrator client (the annotator's, owner inkaudit) -------------------------------------------- */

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
    bool up() { std::lock_guard<std::mutex> lk(mu_); return up_; }
    std::map<int64_t, std::pair<std::string, std::string>> jobs()     /* id -> (state, summary) */
    {
        std::lock_guard<std::mutex> lk(mu_);
        return jobs_;
    }
    uint16_t port() const { return port_; }

private:
    struct Pending { Json spec; std::function<void(int64_t, std::string)> done; };
    void loop()
    {
        for (bool first = true;; first = false) {
            std::vector<Pending> todo;
            {
                std::unique_lock<std::mutex> lk(mu_);
                if (!first) cv_.wait_for(lk, std::chrono::seconds(3), [this] { return quit_ || !pending_.empty(); });
                if (quit_) return;
                todo.swap(pending_);
            }
            for (Pending &p : todo) {
                std::string out;
                int st = orch::http_call("POST", port_, "/api/jobs", p.spec.dump(), out, 15000);
                Json r;
                int64_t id = (st == 200 || st == 201) && !orch::json_parse(out, r) ? r.i64("id") : -1;
                std::string err = id > 0 ? "" : st < 0 ? "no orchestrator on 127.0.0.1:" + std::to_string(port_) : "HTTP " + std::to_string(st) + " " + out;
                p.done(id, err);
            }
            std::string out;
            int st = orch::http_call("GET", port_, "/api/jobs?owner=inkaudit&limit=25", "", out, 3000);
            std::map<int64_t, std::pair<std::string, std::string>> jobs;
            Json list;
            if (st == 200 && !orch::json_parse(out, list))
                for (const Json &j : list.a) jobs[j.i64("id")] = {j.str("state"), j.str("summary")};
            {
                std::lock_guard<std::mutex> lk(mu_);
                up_ = st == 200;
                if (st == 200) jobs_ = jobs;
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
    std::map<int64_t, std::pair<std::string, std::string>> jobs_;
};

/* ---- requests as the panel shows them --------------------------------------------------------------------- */

struct ReqView {
    std::string id, run, scroll, created;
    std::vector<Mark> marks;                              /* the request's queries */
    bool has_status = false;
    Status status;
    std::map<std::string, EngineResult> results;
    std::vector<LooResult> loo;
    int64_t job = 0;
    std::string note;                                     /* what the app did with it (written, submitted, refused) */
    uint64_t order = 0;                                   /* newest first */
};

static bool parse_request(const std::string &text, ReqView &rv, std::string &err)
{
    Json j;
    if (const char *e = orch::json_parse(text, j)) { err = e; return false; }
    if (j.str("format") != "inkaudit_request_v1") { err = "format"; return false; }
    rv.id = j.str("id");
    rv.run = j.str("run");
    rv.scroll = j.str("scroll");
    rv.created = j.str("created_utc");
    rv.marks.clear();
    if (const Json *qs = j.get("queries"))
        for (const Json &q : qs->a) {
            Mark m;
            m.id = q.str("qid");
            m.region = q.str("region");
            m.kind = q.str("kind") == "fn" ? MARK_FN : MARK_FP;
            m.run = rv.run;
            m.map_value = q.num("map_value", -1);
            if (const Json *p = q.get("pts")) pts_to_runs_any(*p, m.runs);
            ann::normalize_runs(m.runs);
            if (!m.runs.empty()) m.box = ann::runs_box(m.runs);
            rv.marks.push_back(std::move(m));
        }
    return true;
}

/* ---- the app ------------------------------------------------------------------------------------------------ */

class App {
public:
    int run(HINSTANCE inst, int show);
#ifdef _WIN32
    LRESULT wndproc(HWND h, UINT m, WPARAM w, LPARAM l);
#endif

private:
    struct Img {
        int gen = 0;
        Region region;
        Gray8 sheet, valid, tuned, base;
        bool has_tuned = false, has_base = false;
        std::string shown;                                /* which map is on the overlay layer */
    };
    struct Hi {                                           /* the stroke picked in the results */
        bool on = false;
        std::string region, source_region, t, cls, engine;
        int index = -1;
        double score = 0;
        std::vector<Run> crop, disp;
        Box box;
        double t0 = 0;
    };

    void ui_post(std::function<void()> f);
    void drain_ui();
    void message(const std::string &m, bool error = false);
    void load_catalog();
    void select_run(int i);
    void open_line(const std::string &name);
    void show_map();
    void fit();
    void center_on_crop_box(const Box &b, const std::vector<Turn> &turns, double min_zoom);
    void frame();
    void panel();
    void results_panel();
    void canvas_input();
    void canvas_overlays();
    void handle_keys();
    void brush_key(int delta) { st_.brush = std::max(1.0f, std::min(60.0f, st_.brush + delta)); }
    void stroke_point(double x, double y, bool first);
    void stroke_end(bool cancel);
    void explain(bool all_lines);
    void submit_request(std::vector<Mark> marks, const RunInfo &run, const std::vector<std::string> &engines, int top);
    void check_source(const std::string &request, const std::string &qid, const std::string &engine, const Source &source);
    void jump_to_source(const Source &s, const std::string &engine);
    void jump_to_mark(const Mark &m);
    void watch_loop();
    void run_script();
    const RunInfo *cur_run() const { return run_sel_ >= 0 && run_sel_ < (int)runs_.size() ? &runs_[(size_t)run_sel_] : nullptr; }
    const Region *region() const { return img_.region.width > 0 ? &img_.region : nullptr; }
    std::vector<const ReqView *> run_requests() const;

    NativeWindow hwnd_ = nullptr;
    Gpu gpu_;
    Canvas canvas_;
    TileLayer base_, overlay_, labels_layer_;
    std::string root_, ws_dir_, audit_dir_;
    orch::MachineFile machine_;                  /* configs\machine.json: the card the "explain" role names, for the jobs */
    Workspace ws_;
    Settings st_;
    std::vector<RunInfo> runs_;
    int run_sel_ = -1;
    Img img_;
    MarkStore marks_;
    std::set<int64_t> my_jobs_;                           /* the jobs this window submitted: cancelled when it closes */
    void cleanup_jobs();
    std::map<std::string, Exemplar> exemplars_;           /* the user's "good geometry" packs, by line name */
    std::map<std::string, ReqView> reqs_;
    std::string req_sel_;
    int eng_sel_ = 2;
    bool results_focus_ = false;
    std::string q_sel_;                                   /* the selected mark (qid) */
    Hi hi_;
    /* auto-kill (engine d, 2026-10-09; user: "if I flag a false positive, and it has a bunch of strokes that
     * contribute ... let me click one button to preview them all and then optionally nuke 'em in the next annotator
     * run. (and then track strokes already nuked.)"): the strokes that pushed the selected mark, chosen by a minimum
     * push, previewed together on the canvas and nuked by `inkinf.py nuke` (flipped to not-ink, or erased) in the
     * line's live stroke log, whose nuke records are the ledger (nuked_reload). */
    struct Nuke {
        float min_score = 0.1f;
        int action = 0;                                   /* 0 flip to not-ink (default), 1 erase */
        bool preview = false, confirm = false;
        std::string region, sig;                          /* the preview runs' region and the chosen set they were made for */
        std::vector<std::vector<Run>> disp;
        std::vector<Source> chosen;
        double need = 0, push = 0;
        int px = 0, skipped = 0;
        int64_t job = 0;
        std::string note;
        std::map<std::string, std::map<std::string, std::string>> nuked;   /* region -> original stroke t -> action */
        std::set<std::string> loaded;                     /* regions whose live log was read */
    } nuke_;
    void nuked_reload(const std::string &region, bool force);
    void nuke_select(const QueryResult &q, const Region *shown);
    void nuke_submit(const std::string &request, const std::string &qid, const std::string &engine);
    std::string last_nuke_argv_;
    std::string pending_jump_region_;
    Box pending_jump_box_;
    bool pending_jump_is_stroke_ = false;
    TaskQueue loader_, writer_;
    OrchClient orch_;
    std::mutex uiq_mu_;
    std::vector<std::function<void()>> uiq_;
    std::atomic<int> region_gen_{0};
    CanvasView cv_;
    CanvasLook look_;
    int tool_ = 0;                                        /* 0 pan, 1 false positive, 2 false negative */
    struct Live { bool active = false; std::vector<Run> runs; double lx = 0, ly = 0; } live_;
    bool panning_ = false, loading_ = false, catalog_busy_ = false, explain_busy_ = false;
    double hover_x_ = -1, hover_y_ = -1;
    std::string msg_;
    bool msg_err_ = false;
    double msg_time_ = 0;
    int need_frames_ = 3;
    float panel_w_ = 430, dpi_ = 1;
    bool test_offscreen_ = false, no_submit_ = false;
    std::vector<std::string> adapters_;
    /* the watcher: request / status / result files, looked at once a second off the UI thread */
    std::mutex watch_mu_;
    std::condition_variable watch_cv_;
    bool watch_quit_ = false;
    std::thread watch_th_;
    /* the scripted tests (INKAUDIT_TEST_SCRIPT with INKAUDIT_TEST_OFFSCREEN=1) */
    struct Script { std::vector<std::string> lines; size_t at = 0; double wait_until = 0, since = -1; bool active = false; int fails = 0; } script_;
    std::string pending_capture_;
    std::string last_request_;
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
        need_frames_ = 3;
        return 0;
    case WM_DPICHANGED: {
        RECT *r = (RECT *)l;
        SetWindowPos(h, nullptr, r->left, r->top, r->right - r->left, r->bottom - r->top, SWP_NOZORDER | SWP_NOACTIVATE);
        return 0;
    }
    case WM_CLOSE: DestroyWindow(h); return 0;
    case WM_DESTROY: PostQuitMessage(0); return 0;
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

/* ---- the catalog: lines and runs (a loader task) ---- */

void App::load_catalog()
{
    catalog_busy_ = true;
    std::string ws_dir = ws_dir_, audit = audit_dir_;
    loader_.post([this, ws_dir, audit] {
        auto ws = std::make_shared<Workspace>();
        std::string err, eerr;
        bool ok = ann::workspace_load(ws_dir, *ws, err);
        auto runs = std::make_shared<std::vector<RunInfo>>();
        auto exs = std::make_shared<std::vector<Exemplar>>(load_exemplars(audit, eerr));
        if (ok) {
            /* the exemplars first (the user's "good geometry", 2026-10-08), then the workspace's lines */
            std::vector<Region> all;
            for (const Exemplar &e : *exs) all.push_back(e.region);
            for (const Region &r : ws->regions) if (std::none_of(exs->begin(), exs->end(), [&](const Exemplar &e) { return e.region.name == r.name; })) all.push_back(r);
            ws->regions = all;
            std::vector<std::string> names;
            std::map<std::string, std::string> dirs;
            for (const Region &r : ws->regions) { names.push_back(r.name); dirs[r.name] = r.dir; }
            *runs = list_runs(ws_dir, names, dirs, audit);
        }
        ui_post([this, ws, runs, exs, ok, err, eerr] {
            catalog_busy_ = false;
            if (!ok) { message("workspace: " + err, true); return; }
            ws_ = *ws;
            runs_ = *runs;
            exemplars_.clear();
            for (const Exemplar &e : *exs) exemplars_[e.region.name] = e;
            if (!eerr.empty()) message("exemplars: " + eerr, true);
            message("workspace: " + std::to_string(ws_.regions.size() - exs->size()) + " lines + " + std::to_string(exs->size()) +
                    " exemplar(s), " + std::to_string(runs_.size()) + " runs with a model");
            int want = -1;
            for (size_t i = 0; i < runs_.size(); i++)
                if (runs_[i].name == st_.run && runs_[i].scroll == st_.scroll) want = (int)i;
            if (want < 0)
                for (size_t i = 0; i < runs_.size(); i++)
                    if (runs_[i].replayable && !runs_[i].regions_with_map.empty()) { want = (int)i; break; }
            if (want >= 0) select_run(want);
        });
    });
}

void App::select_run(int i)
{
    if (i < 0 || i >= (int)runs_.size()) return;
    stroke_end(true);
    run_sel_ = i;
    const RunInfo &r = runs_[(size_t)i];
    st_.run = r.name;
    st_.scroll = r.scroll;
    req_sel_.clear();
    q_sel_.clear();
    hi_ = Hi();
    std::string want = st_.region;
    if (std::find(r.regions_with_map.begin(), r.regions_with_map.end(), want) == r.regions_with_map.end())
        want = r.regions_with_map.empty() ? "" : r.regions_with_map[0];      /* exemplars are listed first */
    if (!want.empty()) open_line(want);
    else {
        img_ = Img();
        base_.release(); overlay_.release(); labels_layer_.release();
        marks_.adopt(audit_dir_, r.name, "", {});
        message(r.name + " has no map on any line of the workspace", true);
    }
    { std::lock_guard<std::mutex> lk(watch_mu_); }
    watch_cv_.notify_all();
}

/* ---- a line: CT, the run's map, the base map, the run's training labels, the marks (a loader task) ---- */

void App::open_line(const std::string &name)
{
    const Region *r = ws_.find(name);
    const RunInfo *ri = cur_run();
    if (!r || !ri) return;
    stroke_end(true);
    int gen = ++region_gen_;
    base_.release();
    overlay_.release();
    labels_layer_.release();
    img_ = Img();
    img_.gen = gen;
    img_.region = *r;
    st_.region = name;
    loading_ = true;
    marks_.adopt(audit_dir_, ri->name, name, {});
#ifdef _WIN32
    SetWindowTextW(hwnd_, ann::widen("Vesuvius ink audit - " + ri->name + " " + ri->scroll + " - " + name).c_str());
#else
    ann::glfw_set_title(hwnd_, "Vesuvius ink audit - " + ri->name + " " + ri->scroll + " - " + name);
#endif
    Region rr = *r;
    std::string run = ri->name, ws_dir = ws_dir_, audit = audit_dir_, run_dir = ri->dir;
    auto exi = exemplars_.find(name);
    Exemplar ex = exi == exemplars_.end() ? Exemplar() : exi->second;
    double t0 = now_s();
    log_line("open " + name + " (" + std::to_string(r->width) + " x " + std::to_string(r->height) + ") for " + run);
    loader_.post([this, gen, rr, run, ws_dir, audit, t0, ex, run_dir] {
        auto img = std::make_shared<Img>();
        auto pyr = std::make_shared<LabelPyr>();
        auto marks = std::make_shared<std::vector<Mark>>();
        std::string e1, e2, e3, e4, e5;
        std::thread t1([&] { if (!ann::tiff_read_gray8(join_path(rr.dir, "sheet_ct.tif"), img->sheet, e1)) img->sheet.px.clear(); });
        std::thread t2([&] { img->has_tuned = ann::tiff_read_gray8(run_map_path(rr.dir, rr.name, run), img->tuned, e2); });
        std::thread t3([&] {
            std::string bp = join_path(join_path(rr.dir, "ft_maps"), rr.name + "_k+00_base_readerv2bq.tif");
            img->has_base = ann::file_exists(bp) && ann::tiff_read_gray8(bp, img->base, e3);
        });
        if (!ann::png_read_gray8(join_path(rr.dir, "valid.png"), img->valid, e4)) img->valid.px.clear();
        /* the run's training labels: the snapshot's exclusive masks */
        std::vector<uint8_t> codes((size_t)rr.width * rr.height, 0);
        std::string snap = join_path(run_dir.empty() ? join_path(join_path(ws_dir, "finetune"), run) : run_dir, "labels_snapshot");
        const char *cls_names[3] = {"ink", "notink", "unsure"};
        for (int c = 0; c < 3; c++) {
            Gray8 m;
            if (!ex.from_region.empty()) {                /* an exemplar: its source line's masks, shifted (same sheet UV) */
                std::string p = join_path(snap, ex.from_region + "_" + cls_names[c] + ".png");
                if (!ann::file_exists(p) || !ann::png_read_gray8(p, m, e5)) continue;
                for (int y = 0; y < rr.height; y++) {
                    int sy = y + ex.dy;
                    if (sy < 0 || sy >= m.h) continue;
                    for (int x = 0; x < rr.width; x++) {
                        int sx = x + ex.dx;
                        if (sx >= 0 && sx < m.w && m.px[(size_t)sy * m.w + sx]) codes[(size_t)y * rr.width + x] = (uint8_t)(c + 1);
                    }
                }
                continue;
            }
            std::string p = join_path(snap, rr.name + "_" + cls_names[c] + ".png");
            if (!ann::file_exists(p) || !ann::png_read_gray8(p, m, e5) || m.w != rr.width || m.h != rr.height) continue;
            for (size_t i = 0; i < m.px.size(); i++) if (m.px[i]) codes[i] = (uint8_t)(c + 1);
        }
        pyr->build(codes.data(), rr.width, rr.height, rr.turns);
        std::string text, merr;
        std::string mp = marks_path(audit, run, rr.name);
        marks_.wait_writes();
        if (!read_marks(mp, run, rr.name, *marks, merr)) marks->clear();
        t1.join();
        t2.join();
        t3.join();
        double ms = (now_s() - t0) * 1000;
        ui_post([this, gen, img, pyr, marks, e1, e2, merr, ms] {
            if (gen != region_gen_) return;
            loading_ = false;
            const Region *r = region();
            const RunInfo *ri = cur_run();
            if (!r || !ri) return;
            if (img->sheet.px.empty() || img->sheet.w != r->width || img->sheet.h != r->height) {
                message(r->name + ": the CT page did not load (" + e1 + ")", true);
                img->sheet.w = r->width; img->sheet.h = r->height; img->sheet.px.assign((size_t)r->width * r->height, 0);
            }
            if (img->has_tuned && (img->tuned.w != r->width || img->tuned.h != r->height)) img->has_tuned = false;
            if (img->has_base && (img->base.w != r->width || img->base.h != r->height)) img->has_base = false;
            img_.sheet = std::move(img->sheet);
            img_.valid = std::move(img->valid);
            img_.tuned = std::move(img->tuned);
            img_.base = std::move(img->base);
            img_.has_tuned = img->has_tuned;
            img_.has_base = img->has_base;
            std::string err;
            if (!base_.create(gpu_, r->width, r->height, TileLayer::VALUE, err) ||
                !labels_layer_.create(gpu_, r->width, r->height, TileLayer::BITS, err)) { message(err, true); return; }
            upload_turned(gpu_, base_, img_.sheet, r->turns, 0, r->height);
            base_.finish_uploads(gpu_);
            labels_layer_.upload_box(gpu_, pyr->lv, 0, 0, r->width, r->height);
            show_map();
            marks_.adopt(audit_dir_, ri->name, r->name, *marks);
            cv_.rot180 = r->rotate == 180;
            fit();
            if (test_offscreen_) log_line("open-complete " + r->name + ": pending jump '" + pending_jump_region_ + "', highlight " +
                                          (hi_.on ? "on " + hi_.region : "off") + ", crop runs " + std::to_string(hi_.crop.size()));
            if (pending_jump_region_ == r->name) {
                center_on_crop_box(pending_jump_box_, r->turns, pending_jump_is_stroke_ ? 0.0 : 0.5);
                if (hi_.on && hi_.region == r->name) hi_.disp = to_display(hi_.crop, r->turns);
                pending_jump_region_.clear();
            }
            if (!img_.has_tuned) message(r->name + ": no " + ri->name + " map here (" + e2 + ")", true);
            else if (!merr.empty()) message("marks: " + merr, true);
            else message(r->name + ": " + std::to_string(marks_.marks().size()) + " mark(s); opened in " + std::to_string((int)ms) + " ms");
        });
    });
}

void App::show_map()
{
    const Region *r = region();
    if (!r) return;
    const Gray8 *m = st_.map == "tuned" && img_.has_tuned ? &img_.tuned : st_.map == "base" && img_.has_base ? &img_.base : nullptr;
    std::string want = m ? st_.map : "none";
    if (want == img_.shown && (overlay_.ready() || !m)) return;
    img_.shown = want;
    if (!m) { overlay_.release(); return; }
    std::string err;
    if (!overlay_.ready() && !overlay_.create(gpu_, r->width, r->height, TileLayer::VALUE, err)) { message(err, true); return; }
    upload_turned(gpu_, overlay_, *m, r->turns, 0, r->height);
    overlay_.finish_uploads(gpu_);
}

void App::fit()
{
    const Region *r = region();
    if (!r) return;
    cv_.cx = r->width / 2.0;
    cv_.cy = r->height / 2.0;
    cv_.zoom = std::max(1e-4, 0.96 * std::min(cv_.vw / r->width, cv_.vh / r->height));
}

void App::center_on_crop_box(const Box &b, const std::vector<Turn> &turns, double min_zoom)
{
    std::vector<Run> rr{{b.y0, b.x0, std::max(b.x0, b.x1 - 1)}, {std::max(b.y0, b.y1 - 1), b.x0, std::max(b.x0, b.x1 - 1)}};
    ann::runs_through_turns(rr, turns);
    Box d = ann::runs_box(rr);
    cv_.cx = (d.x0 + d.x1) / 2.0;
    cv_.cy = (d.y0 + d.y1) / 2.0;
    double w = std::max(64, d.x1 - d.x0), h = std::max(64, d.y1 - d.y0);
    cv_.zoom = std::min(4.0, std::max(min_zoom, 0.35 * std::min(cv_.vw / w, cv_.vh / h)));
}

/* ---- marks: painted with the brush (display frame), stored in the crop frame ---- */

void App::stroke_point(double x, double y, bool first)
{
    const Region *r = region();
    if (!r || loading_) return;
    std::vector<Run> runs;
    float rad = std::max(0.5f, st_.brush);
    if (first) {
        live_ = Live();
        live_.active = true;
        ann::segment_runs((float)x, (float)y, (float)x, (float)y, rad, r->width, r->height, runs);
    } else {
        ann::segment_runs((float)live_.lx, (float)live_.ly, (float)x, (float)y, rad, r->width, r->height, runs);
    }
    live_.lx = x;
    live_.ly = y;
    live_.runs.insert(live_.runs.end(), runs.begin(), runs.end());
    if (live_.runs.size() > 4000) ann::normalize_runs(live_.runs);
}

void App::stroke_end(bool cancel)
{
    if (!live_.active) return;
    live_.active = false;
    const Region *r = region();
    const RunInfo *ri = cur_run();
    if (cancel || !r || !ri || live_.runs.empty() || tool_ == 0) { live_.runs.clear(); return; }
    std::vector<Run> crop = live_.runs;
    ann::runs_through_turns(crop, r->turns);              /* normalizes */
    Mark m;
    m.id = new_mark_id();
    m.t = ann::utc_iso();
    m.kind = tool_ == 2 ? MARK_FN : MARK_FP;
    m.region = r->name;
    m.run = ri->name;
    m.runs = crop;
    m.box = ann::runs_box(crop);
    m.map_value = mean_under(img_.tuned, crop);
    marks_.add(m);
    q_sel_ = m.id;
    char b[160];
    std::snprintf(b, sizeof b, "%s mark: %zu px, map %.3f", m.kind == MARK_FN ? "false negative" : "false positive",
                  ann::runs_pixels(crop), m.map_value);
    message(b);
    live_.runs.clear();
}

/* ---- explain ---- */

void App::explain(bool all_lines)
{
    const RunInfo *ri = cur_run();
    if (!ri) return;
    if (!ri->replayable) { message(ri->name + " cannot be explained: " + ri->why_not, true); return; }
    const RunInfo selected_run = *ri;
    std::vector<std::string> engines;
    for (int i = 0; i < 3; i++) if (st_.eng[i]) engines.push_back(kEngineNames[i]);
    if (engines.empty()) { message("tick at least one engine", true); return; }
    const int top = st_.top;
    if (!all_lines) { submit_request(marks_.marks(), selected_run, engines, top); return; }
    explain_busy_ = true;
    std::string dir = join_path(join_path(audit_dir_, "marks"), ri->name), run = ri->name;
    std::vector<Mark> here = marks_.marks();
    std::string here_region = marks_.region();
    loader_.post([this, dir, run, here, here_region, selected_run, engines, top] {
        marks_.wait_writes();
        std::vector<Mark> all;
        std::set<std::string> regions;
        for (const std::string &f : ann::list_dir(dir, "*_marks.jsonl*")) {
            size_t end = f.rfind("_marks.jsonl");
            if (end != std::string::npos && (f.substr(end) == "_marks.jsonl" || f.substr(end) == "_marks.jsonl.pending"))
                regions.insert(f.substr(0, end));
        }
        for (const std::string &region : regions) {
            if (region == here_region) { all.insert(all.end(), here.begin(), here.end()); continue; }
            std::string text, err;
            std::vector<Mark> ms;
            if (!read_marks(join_path(dir, region + "_marks.jsonl"), run, region, ms, err)) {
                ui_post([this, err] { explain_busy_ = false; message(err, true); });
                return;
            }
            all.insert(all.end(), ms.begin(), ms.end());
        }
        if (std::none_of(all.begin(), all.end(), [&](const Mark &m) { return m.region == here_region; }))
            all.insert(all.end(), here.begin(), here.end());
        ui_post([this, all, selected_run, engines, top] { explain_busy_ = false; submit_request(all, selected_run, engines, top); });
    });
}

void App::submit_request(std::vector<Mark> marks, const RunInfo &run, const std::vector<std::string> &engines, int top)
{
    const RunInfo *ri = &run;
    if (marks.empty()) { message("no marks to explain: paint a false positive (1) or a false negative (2) first", true); return; }
    for (const Mark &m : marks) if (m.run != run.name) { message("marks belong to a different run", true); return; }
    std::string id = new_request_id();
    std::string path = join_path(requests_dir(audit_dir_), id + ".json");
    Json req = request_json(id, ws_dir_, ri->name, ri->scroll, marks, engines, top);
    ReqView rv;
    rv.id = id;
    rv.run = ri->name;
    rv.scroll = ri->scroll;
    rv.created = ann::utc_iso();
    rv.marks = marks;
    rv.note = "writing the request";
    rv.order = (uint64_t)(now_s() * 1e6);
    reqs_[id] = rv;
    const RunInfo *shown = cur_run();
    if (shown && shown->name == run.name && shown->scroll == run.scroll) {
        req_sel_ = id;
        q_sel_ = marks[0].id;
        results_focus_ = true;
        stroke_end(true);
        tool_ = 0;
    }
    last_request_ = id;
    Json spec = explain_job_spec(root_, path, id, ri->name, marks.size(), orch::machine_role_gpu(machine_, "explain"));
    bool no_submit = no_submit_;
    std::string text = req.dump(true), rdir = requests_dir(audit_dir_);
    log_line("explain " + id + ": " + ri->name + ", " + std::to_string(marks.size()) + " mark(s), engines " + std::to_string(engines.size()));
    writer_.post([this, id, path, text, rdir, spec, no_submit] {
        ann::make_dirs(rdir);
        bool ok = ann::write_atomic(path, text);
        ui_post([this, id, ok, spec, no_submit, path] {
            auto it = reqs_.find(id);
            if (it == reqs_.end()) return;
            if (!ok) { it->second.note = "the request could not be written: " + path; message(it->second.note, true); return; }
            if (no_submit) { it->second.note = "request written (test run: not submitted)"; return; }
            it->second.note = "request written; submitting the job";
            orch_.submit(spec, [this, id](int64_t job, std::string err) {
                ui_post([this, id, job, err] {
                    auto it2 = reqs_.find(id);
                    if (it2 == reqs_.end()) return;
                    if (job > 0) {
                        it2->second.job = job;
                        my_jobs_.insert(job);
                        it2->second.note = "orchestrator job " + std::to_string(job) + " (cancelled if this window closes first)";
                        message("explain " + id + ": job " + std::to_string(job));
                    }
                    else { it2->second.note = "not submitted: " + err; message("explain " + id + " not submitted: " + err, true); }
                });
            });
        });
    });
}

void App::check_source(const std::string &request, const std::string &qid, const std::string &engine, const Source &source)
{
    std::string path = join_path(requests_dir(audit_dir_), request + ".json"), id = new_request_id();
    Json spec = explain_job_spec(root_, path, id, reqs_[request].run, 1, orch::machine_role_gpu(machine_, "explain"));
    Json argv = *spec.get("argv");
    argv.a[3] = Json::string("check-stroke");
    argv.push(Json::string(engine)); argv.push(Json::string(qid)); argv.push(Json::string(source.region));
    argv.push(Json::string(std::to_string(source.index)));
    argv.push(Json::string("--result-id")); argv.push(Json::string(reqs_[request].results[engine].result_id));
    spec.set("argv", argv);
    spec.set("name", Json::string("inkaudit: leave one stroke out " + id + " (" + request + ")"));
    LooResult pending;
    pending.qid = qid; pending.region = source.region; pending.index = source.index; pending.engine = engine;
    pending.result_id = reqs_[request].results[engine].result_id;
    const std::string result_id = pending.result_id;
    pending.state = "queued";
    reqs_[request].loo.push_back(pending);
    if (no_submit_) { reqs_[request].note = "leave-one-out not submitted (test mode)"; return; }
    orch_.submit(spec, [this, request, qid, source, engine, result_id](int64_t job, std::string err) {
        ui_post([this, request, qid, source, engine, result_id, job, err] {
            if (job > 0) {
                my_jobs_.insert(job);
                for (LooResult &r : reqs_[request].loo)
                    if (r.qid == qid && r.region == source.region && r.index == source.index &&
                        r.engine == engine && r.result_id == result_id && r.state == "queued") r.job = job;
                message("leave-one-out: job " + std::to_string(job));
            } else {
                for (LooResult &r : reqs_[request].loo)
                    if (r.qid == qid && r.region == source.region && r.index == source.index &&
                        r.engine == engine && r.result_id == result_id && r.state == "queued") {
                        r.state = "failed"; r.message = err;
                    }
                message("leave-one-out not submitted: " + err, true);
            }
        });
    });
}

/* ---- auto-kill ---- */

/* the live stroke log's nuke records (inkinf.py nuke: an erase whose view names the tool and the original stroke's t)
   are the ledger of what was nuked on a line */
void App::nuked_reload(const std::string &region, bool force)
{
    if (!force && nuke_.loaded.count(region)) return;
    nuke_.loaded.insert(region);
    auto &set = nuke_.nuked[region];
    set.clear();
    std::string text;
    if (!ann::read_file(join_path(join_path(ws_dir_, "labels"), region + "_edits.jsonl"), text)) return;
    size_t at = 0;
    while (at < text.size()) {
        size_t nl = text.find('\n', at);
        std::string line = text.substr(at, nl == std::string::npos ? std::string::npos : nl - at);
        at = nl == std::string::npos ? text.size() : nl + 1;
        if (line.find("inkinf.py nuke") == std::string::npos) continue;     /* cheap filter before parsing */
        Json j;
        if (orch::json_parse(line, j)) continue;
        const Json *v = j.get("view");
        if (!j.flag("erase") || !v || v->str("tool") != "inkinf.py nuke") continue;
        std::string t = v->str("from_t");
        if (!t.empty()) set[t] = v->str("action", "flip");
    }
}

/* the chosen set for the selected mark: its 'toward' strokes with a push of at least min_score, best first, minus the
   nuked ones (and, for flip, minus the not-ink ones); the preview runs for the shown line */
void App::nuke_select(const QueryResult &q, const Region *shown)
{
    for (const Source &s : q.toward) nuked_reload(s.region, false);
    double tv = q.tuned_value >= 0 ? q.tuned_value : q.map_value;
    nuke_.need = q.kind == "fp" ? std::max(0.0, tv - 0.5) : std::max(0.0, 0.5 - tv);
    nuke_.chosen.clear();
    nuke_.push = 0; nuke_.px = 0; nuke_.skipped = 0;
    std::string sig;
    for (const Source &s : q.toward) {
        if (s.score <= 0) continue;
        auto it = nuke_.nuked.find(s.region);
        if (it != nuke_.nuked.end() && it->second.count(s.t)) { nuke_.skipped++; continue; }
        if (nuke_.action == 0 && s.cls != "ink" && s.cls != "letter") continue;
        if (s.score < nuke_.min_score) continue;
        nuke_.chosen.push_back(s);
        nuke_.push += s.score;
        nuke_.px += s.px;
        sig += s.region + "#" + std::to_string(s.index) + ";";
    }
    std::string reg = shown ? shown->name : "";
    if (sig != nuke_.sig || reg != nuke_.region) {
        nuke_.sig = sig; nuke_.region = reg;
        nuke_.disp.clear();
        if (shown) for (const Source &s : nuke_.chosen) if (s.region == reg) nuke_.disp.push_back(to_display(s.runs, shown->turns));
    }
}

/* inkinf.py nuke on the orchestrator (CPU, seconds): the records go into the live logs, then the ledger is re-read */
void App::nuke_submit(const std::string &request, const std::string &qid, const std::string &engine)
{
    std::string path = join_path(requests_dir(audit_dir_), request + ".json"), id = new_request_id();
    Json spec = explain_job_spec(root_, path, id, reqs_[request].run, 1, orch::machine_role_gpu(machine_, "explain"));
    Json argv = *spec.get("argv");
    argv.a[3] = Json::string("nuke");
    argv.push(Json::string(engine)); argv.push(Json::string(qid));
    char ms[32];
    std::snprintf(ms, sizeof ms, "%.4f", (double)nuke_.min_score);
    argv.push(Json::string("--min-score")); argv.push(Json::string(ms));
    argv.push(Json::string("--action")); argv.push(Json::string(nuke_.action == 0 ? "flip" : "erase"));
    spec.set("argv", argv);
    spec.set("name", Json::string("inkaudit: nuke " + std::to_string(nuke_.chosen.size()) + " strokes of mark " + qid.substr(0, 16) +
                                  " (" + (nuke_.action == 0 ? "flip to not-ink" : "erase") + ", " + request + ")"));
    Json res = Json::object();
    res.set("mem_gb", Json::number(8)); res.set("threads", Json::number(4)); res.set("gpu", Json::string("none"));
    spec.set("resources", res);
    last_nuke_argv_.clear();
    for (const Json &a : argv.a) last_nuke_argv_ += a.s + " ";
    if (no_submit_) { nuke_.note = "nuke not submitted (test mode): " + std::to_string(nuke_.chosen.size()) + " strokes"; return; }
    orch_.submit(spec, [this, request, qid](int64_t job, std::string err) {
        ui_post([this, request, qid, job, err] {
            if (job > 0) {
                my_jobs_.insert(job);
                nuke_.job = job;
                nuke_.note = "nuke job " + std::to_string(job) + " queued";
                message("nuke: job " + std::to_string(job) + " (the strokes are rewritten in the live logs when it ends)");
            } else {
                nuke_.note = "nuke not submitted: " + err;
                message("nuke not submitted: " + err, true);
            }
        });
    });
}

/* ---- closing: the window's jobs go with it (user, 2026-10-08: "if the annotator closes, make sure it cleans its
 * jobs") ---- */

/* other inkaudit.exe processes than this one */
static int other_inkaudit_windows()
{
    return ann::count_other_processes("inkaudit");
}

void App::cleanup_jobs()
{
    /* orphans (an earlier window's jobs) only when this is the last window, and never from a test unless it asks:
     * a test run must not cancel the user's jobs on the live orchestrator */
    const char *opt = std::getenv("INKAUDIT_TEST_CLEANUP_ORPHANS");
    bool orphans_allowed = !test_offscreen_ || (opt && std::atoi(opt) == 1);
    int others = other_inkaudit_windows();
    bool orphans = orphans_allowed && others == 0;
    if (my_jobs_.empty() && !orphans) {
        if (others) log_line("close: " + std::to_string(others) + " other inkaudit window(s) open; this one submitted no jobs");
        return;
    }
    std::string out;
    int st = orch::http_call("GET", orch_.port(), "/api/jobs?owner=inkaudit&limit=400", "", out, 3000);
    Json list;
    if (st != 200 || orch::json_parse(out, list) || list.type != Json::Array) {
        log_line("close: the orchestrator did not list its jobs (HTTP " + std::to_string(st) + "); " +
                 std::to_string(my_jobs_.size()) + " job(s) of this window may still be waiting");
        return;
    }
    std::vector<OrchJobRef> jobs;
    std::map<int64_t, std::string> names;
    for (const Json &j : list.a) {
        if (j.str("owner") != "inkaudit") continue;
        jobs.push_back({j.i64("id"), j.str("state"), j.str("name")});
        names[j.i64("id")] = j.str("name");
    }
    std::vector<int64_t> todo = jobs_to_cancel(jobs, my_jobs_, orphans);
    std::string rdir = results_dir(audit_dir_);
    for (int64_t id : todo) {
        std::string reply;
        int cs = orch::http_call("POST", orch_.port(), "/api/jobs/" + std::to_string(id) + "/cancel", "", reply, 5000);
        bool mine = my_jobs_.count(id) != 0;
        log_line("close: cancel job " + std::to_string(id) + (mine ? " (this window's)" : " (left by an earlier window)") +
                 ": HTTP " + std::to_string(cs));
        std::string req = request_of_job_name(names[id]);
        if (cs != 200 || req.empty()) continue;
        std::string text = cancelled_status_json(req, id, std::string("cancelled: the audit tool closed (") +
                                                              (mine ? "this window's job" : "an earlier window's job") + ")");
        writer_.post([rdir, req, text] {
            ann::make_dirs(rdir);
            ann::write_atomic(join_path(rdir, req + ".status.json"), text);
        });
    }
    log_line("close: " + std::to_string(todo.size()) + " unfinished job(s) cancelled" +
             (orphans ? "" : others ? " (another inkaudit window is open: only this window's)" : " (test run: only this window's)"));
}

/* ---- jumping to what the results name ---- */

void App::jump_to_source(const Source &s, const std::string &engine)
{
    results_focus_ = true;
    stroke_end(true);
    tool_ = 0;
    hi_ = Hi();
    hi_.on = true;
    hi_.region = s.region;
    hi_.source_region = s.region;
    hi_.index = s.index;
    hi_.t = s.t;
    hi_.cls = s.cls;
    hi_.engine = engine;
    hi_.score = s.score;
    hi_.crop = s.runs;
    hi_.box = s.has_bbox ? s.bbox : (s.runs.empty() ? Box{} : ann::runs_box(s.runs));
    hi_.t0 = now_s();
    const Region *r = region();
    log_line("jump to stroke " + s.region + " #" + std::to_string(s.index) + " (" + engine + ", score " + std::to_string(s.score) + ")");
    if (r && r->name == s.region && !loading_) {
        hi_.disp = to_display(hi_.crop, r->turns);
        center_on_crop_box(hi_.box, r->turns, 0.0);
        return;
    }
    /* on an exemplar, a stroke of its source line that lies on the exemplar is shown right here, shifted */
    auto exi = r && !loading_ ? exemplars_.find(r->name) : exemplars_.end();
    if (exi != exemplars_.end() && exi->second.from_region == s.region) {
        const Exemplar &e = exi->second;
        std::vector<Run> moved;
        for (const Run &q : s.runs) {
            int y = q.y - e.dy, a = std::max(0, q.x0 - e.dx), b = std::min(r->width - 1, q.x1 - e.dx);
            if (y >= 0 && y < r->height && a <= b) moved.push_back(Run{y, a, b});
        }
        if (!moved.empty()) {
            hi_.region = r->name;
            hi_.crop = moved;
            hi_.box = ann::runs_box(moved);
            hi_.disp = to_display(moved, r->turns);
            center_on_crop_box(hi_.box, r->turns, 0.0);
            message("stroke #" + std::to_string(s.index) + " of " + s.region + " shown on " + r->name + " (" +
                    std::to_string(ann::runs_pixels(moved)) + " of its " + std::to_string(ann::runs_pixels(s.runs)) + " px lie here)");
            return;
        }
    }
    const RunInfo *ri = cur_run();
    if (!ri || std::find(ri->regions_with_map.begin(), ri->regions_with_map.end(), s.region) == ri->regions_with_map.end()) {
        if (!ws_.find(s.region)) { message(s.region + " is not in the workspace", true); return; }
    }
    pending_jump_region_ = s.region;
    pending_jump_box_ = hi_.box;
    pending_jump_is_stroke_ = true;
    open_line(s.region);
}

void App::jump_to_mark(const Mark &m)
{
    q_sel_ = m.id;
    const Region *r = region();
    if (r && r->name == m.region && !loading_) { center_on_crop_box(m.box, r->turns, 0.5); return; }
    pending_jump_region_ = m.region;
    pending_jump_box_ = m.box;
    pending_jump_is_stroke_ = false;
    open_line(m.region);
}

std::vector<const ReqView *> App::run_requests() const
{
    std::vector<const ReqView *> out;
    const RunInfo *ri = cur_run();
    for (const auto &kv : reqs_) if (ri && kv.second.run == ri->name && kv.second.scroll == ri->scroll) out.push_back(&kv.second);
    std::sort(out.begin(), out.end(), [](const ReqView *a, const ReqView *b) {
        return a->order != b->order ? a->order > b->order : a->id > b->id;
    });
    return out;
}

/* ---- the watcher: requests, statuses and results on disk ---- */

void App::watch_loop()
{
    struct Seen { uint64_t mt = 0, sz = 0; };
    std::map<std::string, Seen> seen;                     /* path -> stamp of what was posted */
    for (;;) {
        {
            std::unique_lock<std::mutex> lk(watch_mu_);
            watch_cv_.wait_for(lk, std::chrono::milliseconds(1000), [this] { return watch_quit_; });
            if (watch_quit_) return;
        }
        std::string rq = requests_dir(audit_dir_), rs = results_dir(audit_dir_);
        auto changed = [&](const std::string &p) {
            uint64_t mt = 0, sz = 0;
            if (!ann::file_stamp(p, mt, sz)) return false;
            Seen &s = seen[p];
            if (s.mt == mt && s.sz == sz) return false;
            s.mt = mt;
            s.sz = sz;
            return true;
        };
        auto updates = std::make_shared<std::vector<std::function<void(std::map<std::string, ReqView> &)>>>();
        for (const std::string &f : ann::list_dir(rq, "a*.json")) {
            std::string id = f.substr(0, f.size() - 5);
            std::string p = join_path(rq, f), text, err;
            if (changed(p) && ann::read_file(p, text)) {
                auto rv = std::make_shared<ReqView>();
                uint64_t mt = 0, sz = 0;
                ann::file_stamp(p, mt, sz);
                if (parse_request(text, *rv, err)) {
                    rv->order = mt;
                    updates->push_back([rv](std::map<std::string, ReqView> &m) {
                        auto it = m.find(rv->id);
                        if (it == m.end()) { m[rv->id] = *rv; return; }
                        it->second.marks = rv->marks;     /* keep the app's notes, job and results */
                        if (!it->second.order) it->second.order = rv->order;
                    });
                }
            }
            std::string sp = join_path(rs, id + ".status.json");
            if (changed(sp) && ann::read_file(sp, text)) {
                auto st = std::make_shared<Status>();
                if (parse_status(text, *st, err))
                    updates->push_back([id, st](std::map<std::string, ReqView> &m) { m[id].has_status = true; m[id].status = *st; if (m[id].id.empty()) m[id].id = id; });
            }
            for (const char *e : kEngineNames) {
                std::string ep = join_path(rs, id + "." + e + ".json");
                if (changed(ep) && ann::read_file(ep, text)) {
                    auto er = std::make_shared<EngineResult>();
                    if (parse_result(text, *er, err))
                        updates->push_back([id, er](std::map<std::string, ReqView> &m) { m[id].results[er->engine] = *er; if (m[id].id.empty()) m[id].id = id; });
                    else log_line("result " + ep + ": " + err);
                }
            }
            std::string lp = join_path(rs, id + ".loo.json");
            if (changed(lp) && ann::read_file(lp, text)) {
                auto checks = std::make_shared<std::vector<LooResult>>();
                if (parse_loo(text, *checks, err))
                    updates->push_back([id, checks](std::map<std::string, ReqView> &m) {
                        for (const LooResult &r : *checks) {
                            auto &rows = m[id].loo;
                            rows.erase(std::remove_if(rows.begin(), rows.end(), [&](const LooResult &old) {
                                return old.qid == r.qid && old.region == r.region && old.index == r.index && old.engine == r.engine && old.result_id == r.result_id;
                            }), rows.end());
                            rows.push_back(r);
                        }
                    });
            }
        }
        if (!updates->empty())
            ui_post([this, updates] {
                for (auto &u : *updates) u(reqs_);
                need_frames_ = std::max(need_frames_, 2);
            });
    }
}

/* ---- input ---- */

void App::handle_keys()
{
    ImGuiIO &io = ImGui::GetIO();
    if (io.WantTextInput) return;
    if (!io.KeyCtrl && !io.KeyAlt) {
        if (ImGui::IsKeyPressed(ImGuiKey_LeftBracket)) brush_key(-1);
        if (ImGui::IsKeyPressed(ImGuiKey_RightBracket)) brush_key(1);
    }
    if (ImGui::IsKeyPressed(ImGuiKey_1, false)) { tool_ = 1; message("tool: false positive (paint where the map is wrong to say ink)"); }
    if (ImGui::IsKeyPressed(ImGuiKey_2, false)) { tool_ = 2; message("tool: false negative (paint ink the map misses)"); }
    if (ImGui::IsKeyPressed(ImGuiKey_Escape, false) || ImGui::IsKeyPressed(ImGuiKey_Space, false)) { stroke_end(true); tool_ = 0; }
    if (ImGui::IsKeyPressed(ImGuiKey_M, false)) { st_.map = st_.map == "none" ? "tuned" : st_.map == "tuned" ? "base" : "none"; show_map(); }
    if (ImGui::IsKeyPressed(ImGuiKey_L, false)) st_.labels_on = !st_.labels_on;
    if (ImGui::IsKeyPressed(ImGuiKey_F, false)) fit();
    if (ImGui::IsKeyPressed(ImGuiKey_Delete, false) && !q_sel_.empty()) {
        if (marks_.remove(q_sel_)) { message("mark removed"); q_sel_.clear(); }
    }
}

void App::canvas_input()
{
    ImGuiIO &io = ImGui::GetIO();
    ImVec2 mp = io.MousePos;
    bool over = mp.x >= cv_.vx && mp.x < cv_.vx + cv_.vw && mp.y >= cv_.vy && mp.y < cv_.vy + cv_.vh && !io.WantCaptureMouse;
    hover_x_ = hover_y_ = -1;
    if (over) cv_.to_image(mp.x, mp.y, hover_x_, hover_y_);
    if (over && io.MouseWheel != 0 && !live_.active) {
        double bx, by, ax, ay;
        cv_.to_image(mp.x, mp.y, bx, by);
        cv_.zoom = std::min(64.0, std::max(1e-4, cv_.zoom * std::pow(1.2, io.MouseWheel)));
        cv_.to_image(mp.x, mp.y, ax, ay);
        cv_.cx += bx - ax;
        cv_.cy += by - ay;
    }
    bool left_pans = tool_ == 0;
    bool pan_button = ImGui::IsMouseDown(ImGuiMouseButton_Middle) || ImGui::IsMouseDown(ImGuiMouseButton_Right) ||
                      (left_pans && ImGui::IsMouseDown(ImGuiMouseButton_Left));
    if (over && (ImGui::IsMouseClicked(ImGuiMouseButton_Middle) || ImGui::IsMouseClicked(ImGuiMouseButton_Right) ||
                 (left_pans && ImGui::IsMouseClicked(ImGuiMouseButton_Left))))
        panning_ = true;
    if (!pan_button) panning_ = false;
    if (panning_ && (io.MouseDelta.x != 0 || io.MouseDelta.y != 0)) {
        double s = cv_.rot180 ? -1 : 1;
        cv_.cx -= s * io.MouseDelta.x / cv_.zoom;
        cv_.cy -= s * io.MouseDelta.y / cv_.zoom;
    }
    if (tool_ != 0) {
        double x, y;
        cv_.to_image(mp.x, mp.y, x, y);
        if (over && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) stroke_point(x, y, true);
        else if (live_.active && ImGui::IsMouseDown(ImGuiMouseButton_Left) && (io.MouseDelta.x != 0 || io.MouseDelta.y != 0)) stroke_point(x, y, false);
        if (live_.active && ImGui::IsMouseReleased(ImGuiMouseButton_Left)) stroke_end(false);
    }
}

static ImU32 kind_color(int kind, int alpha) { return kind == MARK_FN ? IM_COL32(70, 255, 120, alpha) : IM_COL32(255, 60, 220, alpha); }

void App::canvas_overlays()
{
    const Region *r = region();
    if (!r) return;
    ImDrawList *dl = ImGui::GetBackgroundDrawList();
    dl->PushClipRect(ImVec2(cv_.vx, cv_.vy), ImVec2(cv_.vx + cv_.vw, cv_.vy + cv_.vh));
    auto draw_runs = [&](const std::vector<Run> &disp, ImU32 fill) {
        for (const Run &q : disp) {
            float ax, ay, bx, by;
            cv_.to_screen(q.x0, q.y, ax, ay);
            cv_.to_screen(q.x1 + 1, q.y + 1, bx, by);
            ImVec2 a(std::min(ax, bx), std::min(ay, by)), b(std::max(ax, bx), std::max(ay, by));
            if (b.x < cv_.vx || a.x > cv_.vx + cv_.vw || b.y < cv_.vy || a.y > cv_.vy + cv_.vh) continue;
            if (b.x - a.x < 1) b.x = a.x + 1;
            if (b.y - a.y < 1) b.y = a.y + 1;
            dl->AddRectFilled(a, b, fill);
        }
    };
    auto box_of = [&](const std::vector<Run> &disp, ImU32 col, float th) {
        if (disp.empty()) return;
        Box b = ann::runs_box(disp);
        float ax, ay, bx, by;
        cv_.to_screen(b.x0, b.y0, ax, ay);
        cv_.to_screen(b.x1, b.y1, bx, by);                /* runs_box: exclusive x1, y1 */
        dl->AddRect(ImVec2(std::min(ax, bx) - 3, std::min(ay, by) - 3), ImVec2(std::max(ax, bx) + 3, std::max(ay, by) + 3), col, 0, 0, th);
    };
    float ax, ay, bx, by;
    cv_.to_screen(0, 0, ax, ay);
    cv_.to_screen(r->width, r->height, bx, by);
    dl->AddRect(ImVec2(std::min(ax, bx), std::min(ay, by)), ImVec2(std::max(ax, bx), std::max(ay, by)), IM_COL32(90, 96, 110, 255));
    if (st_.marks_on)
        for (const Mark &m : marks_.marks()) {
            std::vector<Run> d = to_display(m.runs, r->turns);
            draw_runs(d, kind_color(m.kind, 120));
            box_of(d, kind_color(m.kind, m.id == q_sel_ ? 255 : 170), m.id == q_sel_ ? 3.0f : 1.5f);
        }
    /* marks of the selected request on this line that are not in the store (deleted since, or from another app) */
    if (!req_sel_.empty() && reqs_.count(req_sel_))
        for (const Mark &m : reqs_[req_sel_].marks)
            if (m.region == r->name && std::none_of(marks_.marks().begin(), marks_.marks().end(), [&](const Mark &x) { return x.id == m.id; })) {
                std::vector<Run> d = to_display(m.runs, r->turns);
                box_of(d, kind_color(m.kind, m.id == q_sel_ ? 255 : 120), m.id == q_sel_ ? 3.0f : 1.0f);
            }
    if (hi_.on && hi_.region == r->name) {
        bool blink = now_s() - hi_.t0 < 1.6 && std::fmod(now_s() - hi_.t0, 0.4) < 0.2;
        draw_runs(hi_.disp, blink ? IM_COL32(255, 255, 255, 200) : IM_COL32(255, 170, 30, 140));
        box_of(hi_.disp, IM_COL32(255, 170, 30, 255), 2.5f);
    }
    if (nuke_.preview && nuke_.region == r->name)         /* every stroke the auto-kill would take, at once */
        for (const auto &d : nuke_.disp) { draw_runs(d, IM_COL32(255, 70, 70, 100)); box_of(d, IM_COL32(255, 90, 90, 220), 1.5f); }
    if (live_.active) draw_runs(live_.runs, kind_color(tool_ == 2 ? MARK_FN : MARK_FP, 140));
    dl->PopClipRect();
    ImGuiIO &io = ImGui::GetIO();
    ImVec2 mp = io.MousePos;
    bool over = mp.x >= cv_.vx && mp.x < cv_.vx + cv_.vw && mp.y >= cv_.vy && mp.y < cv_.vy + cv_.vh && !io.WantCaptureMouse;
    if (tool_ != 0 && (over || live_.active)) {
        float rad = (float)(std::max(0.5f, st_.brush) * cv_.zoom);
        ImDrawList *fg = ImGui::GetForegroundDrawList();
        fg->AddCircle(mp, std::max(2.0f, rad), IM_COL32(0, 0, 0, 160), 0, 3.0f);
        fg->AddCircle(mp, std::max(2.0f, rad), kind_color(tool_ == 2 ? MARK_FN : MARK_FP, 255), 0, 1.5f);
    }
}

/* ---- the panel ---- */

static std::string fmt(const char *f, double v)
{
    char b[64];
    std::snprintf(b, sizeof b, f, v);
    return b;
}

void App::panel()
{
    ImGuiIO &io = ImGui::GetIO();
    panel_w_ = 470 * dpi_;
    ImGui::SetNextWindowPos(ImVec2(0, 0));
    ImGui::SetNextWindowSize(ImVec2(panel_w_, io.DisplaySize.y));
    ImGui::Begin("Vesuvius ink audit", nullptr, ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoCollapse |
                 ImGuiWindowFlags_NoBringToFrontOnFocus);
    ImGui::TextWrapped("Mark where a run's map is wrong, then Explain: the training strokes that pushed each mark toward the "
                       "mistake are listed, and a click shows the stroke.");
    ImGui::Separator();
    /* the run */
    const RunInfo *ri = cur_run();
    std::string label = ri ? ri->name + "  " + ri->scroll + "  " + ri->note : (catalog_busy_ ? "loading..." : "(no run)");
    if (ImGui::BeginCombo("run", label.c_str())) {
        for (size_t i = 0; i < runs_.size(); i++) {
            const RunInfo &r = runs_[i];
            std::string l = r.name + "  " + r.scroll + "  " + r.note + "  (" + std::to_string(r.regions_with_map.size()) + " lines)" +
                            (r.replayable ? "" : "  [cannot be explained]");
            if (r.regions_with_map.empty()) ImGui::BeginDisabled();
            if (ImGui::Selectable(l.c_str(), (int)i == run_sel_)) select_run((int)i);
            if (r.regions_with_map.empty()) ImGui::EndDisabled();
            if (!r.replayable && ImGui::IsItemHovered()) ImGui::SetTooltip("%s", r.why_not.c_str());
        }
        ImGui::EndCombo();
    }
    if (ri && !ri->replayable) ImGui::TextColored(ImVec4(1, 0.5f, 0.3f, 1), "not replayable: %s", ri->why_not.c_str());
    if (ri) ImGui::TextDisabled("started %s, recipe %s", ri->started.substr(0, 16).c_str(), ri->recipe.c_str());
    /* the line */
    const Region *r = region();
    if (ri && ImGui::BeginCombo("line", r ? r->name.c_str() : "(none)")) {
        for (const std::string &n : ri->regions_with_map)
            if (ImGui::Selectable((n + (exemplars_.count(n) ? "  (exemplar)" : "")).c_str(), r && r->name == n)) open_line(n);
        ImGui::EndCombo();
    }
    if (loading_) ImGui::TextDisabled("opening...");
    if (ImGui::RadioButton("Mark & explain", !results_focus_)) results_focus_ = false;
    ImGui::SameLine();
    if (ImGui::RadioButton("Investigate results", results_focus_)) {
        results_focus_ = true;
        stroke_end(true);
        tool_ = 0;
    }
    /* the view */
    if (!results_focus_ || ImGui::CollapsingHeader("View controls")) {
    ImGui::SeparatorText("view");
    int mi = st_.map == "tuned" ? 0 : st_.map == "base" ? 1 : 2;
    if (ImGui::RadioButton("run's map", mi == 0)) { st_.map = "tuned"; show_map(); }
    ImGui::SameLine();
    if (!img_.has_base) ImGui::BeginDisabled();
    if (ImGui::RadioButton("base map", mi == 1)) { st_.map = "base"; show_map(); }
    if (!img_.has_base) ImGui::EndDisabled();
    ImGui::SameLine();
    if (ImGui::RadioButton("no map (M)", mi == 2)) { st_.map = "none"; show_map(); }
    ImGui::SliderFloat("map opacity", &st_.opacity, 0.0f, 1.0f, "%.2f");
    ImGui::Checkbox("the run's training labels (L)", &st_.labels_on);
    ImGui::SameLine();
    ImGui::Checkbox("marks", &st_.marks_on);
    ImGui::SliderFloat("CT gain", &st_.gain, 0.3f, 3.0f, "%.2f");
    if (hover_x_ >= 0 && r) {
        int x = (int)std::floor(hover_x_), y = (int)std::floor(hover_y_);
        ann::turn_point(r->turns, x, y);
        if (x >= 0 && y >= 0 && x < r->width && y < r->height) {
            size_t i = (size_t)y * r->width + x;
            ImGui::Text("crop (%d, %d)  run's map %.3f  base %.3f", x, y, img_.has_tuned ? img_.tuned.px[i] / 255.0 : -1.0,
                        img_.has_base ? img_.base.px[i] / 255.0 : -1.0);
        }
    }
    }
    if (!results_focus_) {
    /* marks */
    ImGui::SeparatorText("marks on this line");
    if (ImGui::RadioButton("pan", tool_ == 0)) { stroke_end(true); tool_ = 0; }
    ImGui::SameLine();
    ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1.0f, 0.35f, 0.9f, 1));
    if (ImGui::RadioButton("false positive (1)", tool_ == 1)) tool_ = 1;
    ImGui::PopStyleColor();
    ImGui::SameLine();
    ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.35f, 1.0f, 0.5f, 1));
    if (ImGui::RadioButton("false negative (2)", tool_ == 2)) tool_ = 2;
    ImGui::PopStyleColor();
    ImGui::SliderFloat("brush ([ / ])", &st_.brush, 1.0f, 60.0f, "%.0f px");
    if (ImGui::BeginChild("marks", ImVec2(0, 120 * dpi_), ImGuiChildFlags_Borders)) {
        std::string remove;
        for (const Mark &m : marks_.marks()) {
            ImGui::PushID(m.id.c_str());
            char b[200];
            std::snprintf(b, sizeof b, "%s  %zu px  map %.3f  %s", m.kind == MARK_FN ? "FN" : "FP", ann::runs_pixels(m.runs), m.map_value,
                          m.t.size() >= 19 ? m.t.substr(11, 8).c_str() : "");
            ImGui::PushStyleColor(ImGuiCol_Text, m.kind == MARK_FN ? ImVec4(0.35f, 1.0f, 0.5f, 1) : ImVec4(1.0f, 0.35f, 0.9f, 1));
            if (ImGui::Selectable(b, m.id == q_sel_, 0, ImVec2(panel_w_ - 90 * dpi_, 0))) jump_to_mark(m);
            ImGui::PopStyleColor();
            ImGui::SameLine();
            if (ImGui::SmallButton("remove")) remove = m.id;
            ImGui::PopID();
        }
        if (!remove.empty() && marks_.remove(remove)) message("mark removed");
    }
    ImGui::EndChild();
    /* explain */
    ImGui::SeparatorText("explain");
    for (int i = 0; i < 3; i++) ImGui::Checkbox(kEngineLabels[i], &st_.eng[i]);
    ImGui::SliderInt("strokes per side", &st_.top, 5, 100);
    bool can = ri && ri->replayable && !explain_busy_;
    if (!can) ImGui::BeginDisabled();
    if (ImGui::Button("Explain this line's marks")) explain(false);
    ImGui::SameLine();
    if (ImGui::Button("Explain all marks of the run")) explain(true);
    if (!can) ImGui::EndDisabled();
    std::string card = orch::machine_role_gpu(machine_, "explain");
    ImGui::TextDisabled("orchestrator %s; jobs lock %s; closing this window cancels its jobs", orch_.up() ? "up" : "not reachable",
                        card == "any" ? "the card they get" : card.c_str());
    }
    std::string we = marks_.take_write_error();
    if (!we.empty()) message(we, true);
    if (results_focus_) results_panel();
    ImGui::SeparatorText("");
    if (!msg_.empty()) {
        ImGui::PushStyleColor(ImGuiCol_Text, msg_err_ ? ImVec4(1, 0.45f, 0.4f, 1) : ImVec4(0.8f, 0.85f, 0.9f, 1));
        ImGui::TextWrapped("%s", msg_.c_str());
        ImGui::PopStyleColor();
    }
    ImGui::End();
}

void App::results_panel()
{
    ImGui::SeparatorText("results");
    auto rl = run_requests();
    if (rl.empty()) { ImGui::TextDisabled("no explain requests for this run yet"); return; }
    if (std::none_of(rl.begin(), rl.end(), [&](const ReqView *r) { return r->id == req_sel_; })) {
        req_sel_ = rl[0]->id;
        q_sel_.clear();
        hi_.on = false;
    }
    const ReqView &cur = reqs_[req_sel_];
    std::string lbl = cur.id + "  (" + std::to_string(cur.marks.size()) + " marks)";
    if (ImGui::BeginCombo("request", lbl.c_str())) {
        for (const ReqView *p : rl) {
            std::string l = p->id + "  " + std::to_string(p->marks.size()) + " marks  " + (p->has_status ? p->status.state : p->note);
            if (ImGui::Selectable(l.c_str(), p->id == req_sel_)) { req_sel_ = p->id; q_sel_.clear(); }
        }
        ImGui::EndCombo();
    }
    if (cur.has_status) {
        ImGui::Text("%s: %s", cur.status.state.c_str(), cur.status.stage.c_str());
        if (cur.status.progress >= 0 && cur.status.state == "running") ImGui::ProgressBar((float)cur.status.progress, ImVec2(-1, 0));
        if (!cur.status.message.empty()) ImGui::TextColored(ImVec4(1, 0.45f, 0.4f, 1), "%s", cur.status.message.c_str());
    } else {
        ImGui::TextDisabled("%s", cur.note.empty() ? "waiting for the engine" : cur.note.c_str());
    }
    if (cur.job > 0) {
        auto jobs = orch_.jobs();
        auto it = jobs.find(cur.job);
        ImGui::TextDisabled("job %lld: %s", (long long)cur.job, it == jobs.end() ? "" : (it->second.first + " - " + it->second.second).c_str());
    }
    if (cur.results.empty()) return;
    /* the engine */
    int have[3] = {0, 0, 0};
    for (int i = 0; i < 3; i++) have[i] = cur.results.count(kEngineNames[i]) ? 1 : 0;
    if (!have[eng_sel_]) for (int i = 2; i >= 0; i--) if (have[i]) eng_sel_ = i;
    for (int i = 0; i < 3; i++) {
        if (!have[i]) continue;
        if (ImGui::RadioButton(kEngineNames[i], eng_sel_ == i)) eng_sel_ = i;
        ImGui::SameLine();
    }
    ImGui::NewLine();
    const EngineResult &er = cur.results.at(kEngineNames[eng_sel_]);
    /* the mark */
    const QueryResult *q = nullptr;
    for (const QueryResult &x : er.queries) if (x.qid == q_sel_) q = &x;
    if (!q && !er.queries.empty()) { q = &er.queries[0]; q_sel_ = q->qid; }
    if (!q) { hi_.on = false; return; }
    if (ImGui::BeginCombo("mark", (q->kind + "  " + q->region + "  " + q->qid.substr(0, 16)).c_str())) {
        for (const QueryResult &x : er.queries)
            if (ImGui::Selectable((x.kind + "  " + x.region + "  " + x.qid).c_str(), x.qid == q_sel_)) {
                q_sel_ = x.qid;
                for (const Mark &m : cur.marks) if (m.id == x.qid) jump_to_mark(m);
            }
        ImGui::EndCombo();
    }
    double original = q->run_model_value >= 0 ? q->run_model_value : q->tuned_value;
    ImGui::TextWrapped("%s, %d px: base %.3f -> original run %.3f (map %.3f)", q->kind == "fn" ? "false negative" : "false positive", q->px,
                       q->base_value, original, q->map_value);
    ImGui::TextColored(q->verified ? ImVec4(0.5f, 0.9f, 0.6f, 1) : ImVec4(1, 0.55f, 0.35f, 1),
                       "%s", q->verified ? "Inputs and replay verified" : "Unverified: ranking hidden");
    ImGui::TextWrapped("Inference inputs: %s", q->inputs_verified ? "snapshot matches" : "not verified");
    if (q->map_error >= 0) ImGui::Text("Map agreement: absolute error %.5f", q->map_error);
    if (q->replay_error >= 0) ImGui::Text("Replay agreement: absolute error %.5f", q->replay_error);
    if (er.weights_rel_diff >= 0) ImGui::Text("Replay weights: relative error %.3g", er.weights_rel_diff);
    if (q->conservation_error >= 0)
        ImGui::TextWrapped("Attribution conservation: error %.3g (limit %.3g); first-order total %+.5f",
                           q->conservation_error, q->conservation_tolerance, q->first_order_total);
    else if (er.engine == "rollback" && er.head_closure >= 0)
        ImGui::Text("Head-update conservation: relative error %.3g", er.head_closure);
    else if (er.engine == "lastlayer") ImGui::TextWrapped("Conservation: not applicable to last-layer influence estimates.");
    if (!q->verified) {
        hi_.on = false;
        ImGui::TextWrapped("%s", q->validation_message.empty() ? "Run Explain again to validate this result. Older maps need their inference inputs regenerated." : q->validation_message.c_str());
        return;
    }
    if (er.engine == "tracin" && q->has_residual)
        ImGui::TextWrapped("Replay moved it %+.4f; attributed %+.4f; nonlinear/refresh residual %+.4f",
                           q->tuned_value - q->base_value, q->explained, q->residual);
    else if (er.engine == "rollback")
        ImGui::TextWrapped("Scores remove each stroke's head update at the final features. Probability changes are not additive.");
    if (!er.note.empty() && ImGui::TreeNode("What this engine measures")) { ImGui::TextWrapped("%s", er.note.c_str()); ImGui::TreePop(); }
    const Source *selected = nullptr;
    for (const auto *rows : {&q->toward, &q->against}) for (const Source &s : *rows)
        if (hi_.on && s.region == hi_.source_region && s.index == hi_.index) selected = &s;
    if (selected) {
        const LooResult *checked = nullptr;
        for (const LooResult &r : cur.loo)
            if (r.qid == q->qid && r.region == selected->region && r.index == selected->index && r.engine == er.engine && r.result_id == er.result_id) checked = &r;
        ImGui::Separator();
        ImGui::TextWrapped("Leave one stroke out: #%d of %s", selected->index, selected->region.c_str());
        if (checked && checked->state == "done")
            ImGui::TextWrapped("Measured %.4f -> %.4f (change %+.5f); predicted removal %+.5f",
                               checked->before, checked->after, checked->actual, checked->predicted);
        else if (checked) ImGui::TextWrapped("%s%s%s", checked->state.c_str(), checked->message.empty() ? "" : ": ", checked->message.c_str());
        else ImGui::TextDisabled("Measured change: not checked");
        bool busy = checked && (checked->state == "queued" || checked->state == "running");
        if (busy && checked->job > 0) {
            auto jobs = orch_.jobs();
            auto job = jobs.find(checked->job);
            if (job != jobs.end() && (job->second.first == "failed" || job->second.first == "cancelled" || job->second.first == "lost")) {
                busy = false;
                ImGui::TextWrapped("Job %lld %s; the measurement did not complete.", (long long)checked->job, job->second.first.c_str());
            }
        }
        if (busy) ImGui::BeginDisabled();
        if (ImGui::Button("Measure removing this stroke")) check_source(cur.id, q->qid, er.engine, *selected);
        if (busy) ImGui::EndDisabled();
    }
    /* auto-kill: the strokes that pushed this mark, previewed together and nuked by inkinf.py nuke */
    if (nuke_.job > 0) {                                  /* the nuke job this window submitted: its end re-reads the ledger */
        auto jobs = orch_.jobs();
        auto job = jobs.find(nuke_.job);
        if (job != jobs.end()) {
            const std::string &st = job->second.first;
            if (st == "succeeded") {
                for (const Source &s : nuke_.chosen) nuked_reload(s.region, true);
                for (auto &kv : nuke_.nuked) nuked_reload(kv.first, true);
                nuke_.note = "nuked by job " + std::to_string(nuke_.job) + ": the live logs carry the records; reload the line in the annotator";
                message(nuke_.note);
                nuke_.job = 0;
                nuke_.preview = false;
            } else if (st == "failed" || st == "cancelled" || st == "lost") {
                nuke_.note = "nuke job " + std::to_string(nuke_.job) + " " + st + " (see the orchestrator log)";
                message(nuke_.note, true);
                nuke_.job = 0;
            }
        }
    }
    ImGui::Separator();
    ImGui::TextColored(ImVec4(1.0f, 0.6f, 0.4f, 1), "Auto-kill: the strokes that pushed this mark");
    nuke_select(*q, region());
    ImGui::SetNextItemWidth(170 * dpi_);
    ImGui::SliderFloat("min push", &nuke_.min_score, 0.0f, 1.0f, "%.3f");
    ImGui::SameLine();
    if (ImGui::SmallButton("auto")) {                     /* the top pushes whose sum brings the mark back across 0.5 */
        double acc = 0; float thr = 0;
        for (const Source &s : q->toward) {
            if (s.score <= 0) continue;
            auto it = nuke_.nuked.find(s.region);
            if (it != nuke_.nuked.end() && it->second.count(s.t)) continue;
            if (nuke_.action == 0 && s.cls != "ink" && s.cls != "letter") continue;
            thr = (float)s.score; acc += s.score;
            if (acc >= nuke_.need) break;
        }
        nuke_.min_score = std::max(0.0f, thr - 1e-6f);
    }
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("sets the threshold to the smallest set of top pushes whose sum would bring the mark under 0.5\n(a first-order estimate: pushes largely cancel, so check with 'Measure removing this stroke' before trusting it)");
    ImGui::RadioButton("flip to not-ink", &nuke_.action, 0);
    ImGui::SameLine();
    ImGui::RadioButton("erase", &nuke_.action, 1);
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("flip: the stroke's pixels become a not-ink stroke (\"there was no ink here\");\nerase: the pixels carry no label any more (the stroke teaches nothing)");
    ImGui::TextWrapped("%d strokes, %d px, push %+.4f; the mark needs %+.4f to cross 0.5%s", (int)nuke_.chosen.size(), nuke_.px, nuke_.push,
                       nuke_.need, nuke_.skipped ? (" (" + std::to_string(nuke_.skipped) + " already nuked, skipped)").c_str() : "");
    ImGui::Checkbox("preview all on the canvas", &nuke_.preview);
    bool nbusy = nuke_.job > 0;
    if (nbusy || nuke_.chosen.empty()) ImGui::BeginDisabled();
    if (!nuke_.confirm) {
        char nb[96];
        std::snprintf(nb, sizeof nb, "Nuke %d strokes (%s)", (int)nuke_.chosen.size(), nuke_.action == 0 ? "flip to not-ink" : "erase");
        if (ImGui::Button(nb)) nuke_.confirm = true;
    } else {
        ImGui::TextWrapped("Append %s of these %d strokes to the live stroke logs? The next fine-tune replays them; the annotator shows them after a reload.",
                           nuke_.action == 0 ? "an erase and a not-ink stroke" : "an erase", (int)nuke_.chosen.size());
        if (ImGui::Button("yes, nuke")) { nuke_submit(cur.id, q->qid, er.engine); nuke_.confirm = false; }
        ImGui::SameLine();
        if (ImGui::Button("not yet")) nuke_.confirm = false;
    }
    if (nbusy || nuke_.chosen.empty()) ImGui::EndDisabled();
    if (nbusy) ImGui::TextDisabled("nuke job %lld running", (long long)nuke_.job);
    if (!nuke_.note.empty()) ImGui::TextWrapped("%s", nuke_.note.c_str());
    ImGui::PushStyleColor(ImGuiCol_Text, ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled));
    ImGui::TextWrapped("%d strokes pushed toward the mistake (sum %+.4f), %d against (sum %+.4f)", q->n_toward, q->toward_total,
                       q->n_against, q->against_total);
    ImGui::PopStyleColor();
    if (!er.note.empty() && ImGui::IsItemHovered()) ImGui::SetTooltip("%s", er.note.c_str());
    auto table = [&](const char *id, const std::vector<Source> &rows, const char *title, ImVec4 col) {
        ImGui::TextColored(col, "%s", title);
        if (ImGui::BeginTable(id, 6, ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY | ImGuiTableFlags_SizingFixedFit | ImGuiTableFlags_BordersInnerV,
                              ImVec2(0, 160 * dpi_))) {
            ImGui::TableSetupScrollFreeze(0, 1);
            ImGui::TableSetupColumn("#");
            ImGui::TableSetupColumn("push");
            ImGui::TableSetupColumn("class");
            ImGui::TableSetupColumn("line");
            ImGui::TableSetupColumn("drawn");
            ImGui::TableSetupColumn("px");
            ImGui::TableHeadersRow();
            for (const Source &s : rows) {
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0);
                ImGui::PushID((std::string(id) + std::to_string(s.rank)).c_str());
                bool sel = hi_.on && hi_.source_region == s.region && hi_.index == s.index;
                if (ImGui::Selectable(std::to_string(s.rank).c_str(), sel, ImGuiSelectableFlags_SpanAllColumns)) jump_to_source(s, er.engine);
                if (ImGui::IsItemHovered())
                    ImGui::SetTooltip("stroke #%d of %s\ndrawn %s over %s\npainted %+.5f, ring %+.5f%s", s.index, s.region.c_str(), s.t.c_str(),
                                      s.overlay.c_str(), s.painted, s.ring,
                                      s.has_tracin_head ? ("\nhead TracIn " + fmt("%+.5f", s.tracin_head)).c_str() : "");
                ImGui::PopID();
                ImGui::TableSetColumnIndex(1);
                ImGui::Text("%+.5f", s.score);
                ImGui::TableSetColumnIndex(2);
                {
                    auto nk = nuke_.nuked.find(s.region);
                    bool nuked = nk != nuke_.nuked.end() && nk->second.count(s.t);
                    bool chosen = std::any_of(nuke_.chosen.begin(), nuke_.chosen.end(), [&](const Source &c) { return c.region == s.region && c.index == s.index; });
                    if (nuked) ImGui::TextDisabled("%s (nuked: %s)", s.cls.c_str(), nk->second.at(s.t).c_str());
                    else if (chosen) ImGui::TextColored(ImVec4(1.0f, 0.5f, 0.5f, 1), "%s (to nuke)", s.cls.c_str());
                    else ImGui::TextUnformatted(s.cls.c_str());
                }
                ImGui::TableSetColumnIndex(3);
                std::string ln = s.region;
                size_t p = ln.rfind("_line");
                ImGui::TextUnformatted(p == std::string::npos ? ln.c_str() : ln.substr(p + 1).c_str());
                ImGui::TableSetColumnIndex(4);
                ImGui::TextUnformatted(s.t.size() >= 16 ? s.t.substr(5, 11).c_str() : s.t.c_str());
                ImGui::TableSetColumnIndex(5);
                ImGui::Text("%d", s.px);
            }
            ImGui::EndTable();
        }
    };
    table("toward", q->toward, "pushed toward the mistake", ImVec4(1.0f, 0.55f, 0.35f, 1));
    table("against", q->against, "fought the mistake", ImVec4(0.55f, 0.8f, 1.0f, 1));
    if (hi_.on) ImGui::TextDisabled("shown: stroke #%d of %s (%s, %s %+.5f)", hi_.index, hi_.region.c_str(), hi_.cls.c_str(), hi_.engine.c_str(), hi_.score);

}

/* ---- the scripted tests ---- */

void App::run_script()
{
    if (!script_.active || now_s() < script_.wait_until) return;
    if (loading_ || catalog_busy_ || explain_busy_ || !pending_capture_.empty()) return;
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
        if (cmd == "run") {
            std::string n, sc;
            in >> n >> sc;
            int k = -1;
            for (size_t i = 0; i < runs_.size(); i++) if (runs_[i].name == n && (sc.empty() || runs_[i].scroll == sc)) k = (int)i;
            check(k >= 0, "run " + n);
            if (k >= 0) select_run(k);
            return;
        }
        if (cmd == "line") { std::string n; in >> n; open_line(n); return; }
        if (cmd == "fit") { fit(); continue; }
        if (cmd == "view") { in >> cv_.cx >> cv_.cy >> cv_.zoom; continue; }
        if (cmd == "tool") { std::string t; in >> t; tool_ = t == "fp" ? 1 : t == "fn" ? 2 : 0; continue; }
        if (cmd == "brush") { in >> st_.brush; continue; }
        if (cmd == "key") { std::string key; in >> key; if (key == "[") brush_key(-1); else if (key == "]") brush_key(1); continue; }
        if (cmd == "expect_brush") { float n = 0; in >> n; check(st_.brush == n, "brush " + std::to_string(st_.brush)); continue; }
        if (cmd == "paint") {                             /* paint x0 y0 x1 y1 ... (display frame) with the current tool */
            std::vector<double> p;
            double v;
            while (in >> v) p.push_back(v);
            for (size_t i = 0; i + 1 < p.size(); i += 2) stroke_point(p[i], p[i + 1], i == 0);
            stroke_end(false);
            continue;
        }
        if (cmd == "expect_marks") { size_t n = 0; in >> n; check(marks_.marks().size() == n, "marks " + std::to_string(marks_.marks().size()) + " (want " + std::to_string(n) + ")"); continue; }
        if (cmd == "expect_mark_value") {                 /* expect_mark_value <i> <value> <tol>: the i-th mark's map value */
            size_t i = 0;
            double v = 0, tol = 0;
            in >> i >> v >> tol;
            bool ok = i < marks_.marks().size() && std::fabs(marks_.marks()[i].map_value - v) <= tol;
            check(ok, "mark " + std::to_string(i) + " map value " + (i < marks_.marks().size() ? fmt("%.4f", marks_.marks()[i].map_value) : "?"));
            continue;
        }
        if (cmd == "expect_mark_box") {                   /* expect_mark_box <i> x0 y0 x1 y1: the i-th mark's crop box (exclusive ends) */
            size_t i = 0;
            Box w;
            in >> i >> w.x0 >> w.y0 >> w.x1 >> w.y1;
            bool ok = i < marks_.marks().size();
            Box b = ok ? marks_.marks()[i].box : Box{};
            ok = ok && b.x0 == w.x0 && b.y0 == w.y0 && b.x1 == w.x1 && b.y1 == w.y1;
            check(ok, "mark " + std::to_string(i) + " crop box " + std::to_string(b.x0) + " " + std::to_string(b.y0) + " " + std::to_string(b.x1) + " " + std::to_string(b.y1));
            continue;
        }
        if (cmd == "remove_last_mark") { check(!marks_.marks().empty() && marks_.remove(marks_.marks().back().id), "mark removed"); continue; }
        if (cmd == "wait_marks_written") { marks_.wait_writes(); continue; }
        if (cmd == "expect_marks_file_lines") {
            size_t n = 0;
            in >> n;
            marks_.wait_writes();
            std::string text;
            size_t k = 0;
            if (ann::read_file(marks_path(audit_dir_, marks_.run(), marks_.region()), text))
                for (char c : text) k += c == '\n';
            check(k == n, "marks file lines " + std::to_string(k) + " (want " + std::to_string(n) + ")");
            continue;
        }
        if (cmd == "explain") { std::string what; in >> what; explain(what == "all"); script_.wait_until = now_s() + 1.0; return; }
        if (cmd == "explain_switch") {
            std::string next; in >> next;
            explain(true);
            for (size_t i = 0; i < runs_.size(); i++) if (runs_[i].name == next) { select_run((int)i); break; }
            script_.wait_until = now_s() + 1;
            return;
        }
        if (cmd == "expect_request_run") {
            std::string want; in >> want;
            check(reqs_.count(last_request_) && reqs_[last_request_].run == want, "request run " + want);
            continue;
        }
        if (cmd == "expect_verified") {
            std::string eng; int want = 0; in >> eng >> want;
            const auto &qs = reqs_[last_request_].results[eng].queries;
            check(!qs.empty() && qs[0].verified == (want != 0), "verified " + std::to_string(want));
            continue;
        }
        if (cmd == "fake_loo") {
            std::string eng; in >> eng;
            const EngineResult &er = reqs_[last_request_].results[eng];
            Json c = Json::object(), cs = Json::array(), doc = Json::object();
            c.set("qid", Json::string(q_sel_)); c.set("region", Json::string(hi_.source_region)); c.set("index", Json::number(hi_.index));
            c.set("engine", Json::string(eng)); c.set("result_id", Json::string(er.result_id)); c.set("state", Json::string("done"));
            c.set("before", Json::number(0.7)); c.set("after", Json::number(0.65)); c.set("actual", Json::number(-0.05));
            c.set("predicted", Json::number(-hi_.score)); cs.push(c);
            doc.set("format", Json::string("inkaudit_loo_v1")); doc.set("checks", cs);
            check(ann::write_atomic(join_path(results_dir(audit_dir_), last_request_ + ".loo.json"), doc.dump()), "LOO fixture written");
            script_.wait_until = now_s() + 2.5; return;
        }
        if (cmd == "expect_loo") {
            const auto &rows = reqs_[last_request_].loo;
            check(!rows.empty() && rows.back().state == "done" && std::fabs(rows.back().actual + 0.05) < 1e-9, "measured LOO loaded");
            continue;
        }
        if (cmd == "nuke_set") {                          /* nuke_set <min push> <flip|erase>: the panel's controls */
            std::string act; in >> nuke_.min_score >> act;
            nuke_.action = act == "erase" ? 1 : 0;
            results_focus_ = true;                        /* the selection is made where the panel draws it */
            if (req_sel_.empty()) req_sel_ = last_request_;
            script_.wait_until = now_s() + 0.5;           /* the panel recomputes the selection on its next frames */
            return;
        }
        if (cmd == "expect_nuke_count") {                 /* expect_nuke_count <n> [px]: the chosen set */
            int n = 0, px = -1; in >> n >> px;
            bool ok = (int)nuke_.chosen.size() == n && (px < 0 || nuke_.px == px);
            check(ok, "nuke selection " + std::to_string(nuke_.chosen.size()) + " strokes, " + std::to_string(nuke_.px) + " px (want " +
                      std::to_string(n) + (px < 0 ? "" : ", " + std::to_string(px) + " px") + ")");
            continue;
        }
        if (cmd == "nuke_preview") { int on = 1; in >> on; nuke_.preview = on != 0; script_.wait_until = now_s() + 0.5; return; }
        if (cmd == "expect_nuke_preview") {               /* expect_nuke_preview <n>: display runs sets on the shown line */
            size_t n = 0; in >> n;
            check(nuke_.preview && nuke_.disp.size() == n, "nuke preview draws " + std::to_string(nuke_.disp.size()) + " strokes (want " + std::to_string(n) + ")");
            continue;
        }
        if (cmd == "nuke_submit") {                       /* as the confirmed button does (test mode: argv recorded, nothing submitted) */
            std::string eng = kEngineNames[eng_sel_];
            nuke_submit(last_request_, q_sel_, eng);
            continue;
        }
        if (cmd == "expect_nuke_argv") {                  /* a token of the last nuke's arguments */
            std::string tok; in >> tok;
            check(last_nuke_argv_.find(tok) != std::string::npos, "nuke argv '" + last_nuke_argv_ + "' has " + tok);
            continue;
        }
        if (cmd == "nuked_reload") { std::string reg; in >> reg; nuked_reload(reg, true); continue; }
        if (cmd == "expect_nuked") {                      /* expect_nuked <region> <n>: ledger entries read from the live log */
            std::string reg; size_t n = 0; in >> reg >> n;
            size_t have = nuke_.nuked.count(reg) ? nuke_.nuked[reg].size() : 0;
            check(have == n, "nuked ledger of " + reg + ": " + std::to_string(have) + " (want " + std::to_string(n) + ")");
            continue;
        }
        if (cmd == "expect_no_highlight") { check(!hi_.on, "unverified result has no source highlight"); continue; }
        if (cmd == "expect_request_queries") {
            size_t n = 0;
            in >> n;
            std::string text;
            ReqView rv;
            std::string err;
            bool ok = !last_request_.empty() && ann::read_file(join_path(requests_dir(audit_dir_), last_request_ + ".json"), text) &&
                      parse_request(text, rv, err) && rv.marks.size() == n;
            check(ok, "request " + last_request_ + " queries " + std::to_string(rv.marks.size()) + " (want " + std::to_string(n) + ")");
            continue;
        }
        if (cmd == "fake_results") {                      /* fake_results <template.json> <engine>: the engine's answer to the last request */
            std::string tpl, eng, text, err;
            in >> tpl >> eng;
            ReqView rv;
            bool ok = !last_request_.empty() && ann::read_file(tpl, text);
            std::string rtext;
            ok = ok && ann::read_file(join_path(requests_dir(audit_dir_), last_request_ + ".json"), rtext) && parse_request(rtext, rv, err);
            Json j;
            ok = ok && !orch::json_parse(text, j);
            if (ok) {
                j.set("request", Json::string(last_request_));
                j.set("engine", Json::string(eng));
                if (Json *qs = j.get("queries"))
                    for (size_t i = 0; i < qs->a.size() && i < rv.marks.size(); i++) {
                        qs->a[i].set("qid", Json::string(rv.marks[i].id));
                        qs->a[i].set("region", Json::string(rv.marks[i].region));
                        qs->a[i].set("kind", Json::string(kind_name(rv.marks[i].kind)));
                    }
                std::string rd = results_dir(audit_dir_);
                ann::make_dirs(rd);
                ok = ann::write_atomic(join_path(rd, last_request_ + "." + eng + ".json"), j.dump(true));
                Json st = Json::object();
                st.set("request", Json::string(last_request_));
                st.set("state", Json::string("done"));
                st.set("stage", Json::string("done"));
                st.set("progress", Json::number(1));
                ok = ok && ann::write_atomic(join_path(rd, last_request_ + ".status.json"), st.dump(true));
            }
            check(ok, "fake results written for " + last_request_);
            script_.wait_until = now_s() + 2.5;            /* the watcher looks every second */
            return;
        }
        if (cmd == "expect_state") {
            std::string s;
            in >> s;
            bool ok = reqs_.count(last_request_) && reqs_[last_request_].has_status && reqs_[last_request_].status.state == s;
            check(ok, "request state " + (reqs_.count(last_request_) ? reqs_[last_request_].status.state : std::string("?")));
            continue;
        }
        if (cmd == "wait_state") {                        /* wait_state <state> <timeout s>: until the last request's status says so */
            std::string want;
            double tmo = 60;
            in >> want >> tmo;
            const ReqView *rv = reqs_.count(last_request_) ? &reqs_[last_request_] : nullptr;
            std::string have = rv && rv->has_status ? rv->status.state : "";
            if (script_.since < 0) script_.since = now_s();
            if (have == want || have == "failed" || now_s() - script_.since > tmo) {
                check(have == want, "request state " + (have.empty() ? std::string("(none)") : have) + " after " +
                                        std::to_string((int)(now_s() - script_.since)) + " s" +
                                        (rv && !rv->status.message.empty() ? ": " + rv->status.message : ""));
                script_.since = -1;
                continue;
            }
            script_.at--;                                 /* look again in 2 s */
            script_.wait_until = now_s() + 2.0;
            return;
        }
        if (cmd == "wait_job") {                          /* wait_job <timeout s>: until the last request has its orchestrator job */
            double tmo = 30;
            in >> tmo;
            const ReqView *rv = reqs_.count(last_request_) ? &reqs_[last_request_] : nullptr;
            if (script_.since < 0) script_.since = now_s();
            if ((rv && rv->job > 0) || now_s() - script_.since > tmo) {
                check(rv && rv->job > 0, "request job " + std::to_string(rv ? rv->job : 0) + (rv ? " (" + rv->note + ")" : ""));
                script_.since = -1;
                continue;
            }
            script_.at--;
            script_.wait_until = now_s() + 0.5;
            return;
        }
        if (cmd == "expect_engines") {                    /* expect_engines <n>: result files read for the last request */
            size_t n = 0;
            in >> n;
            size_t have = reqs_.count(last_request_) ? reqs_[last_request_].results.size() : 0;
            check(have == n, "engines with results " + std::to_string(have));
            continue;
        }
        if (cmd == "expect_rows_min") {                   /* expect_rows_min <engine> <n>: at least n rows toward the error, first mark */
            std::string eng;
            size_t n = 0;
            in >> eng >> n;
            size_t have = 0;
            if (reqs_.count(last_request_) && reqs_[last_request_].results.count(eng) && !reqs_[last_request_].results[eng].queries.empty())
                have = reqs_[last_request_].results[eng].queries[0].toward.size();
            check(have >= n, eng + " rows toward the error " + std::to_string(have));
            continue;
        }
        if (cmd == "expect_rows") {                       /* expect_rows <engine> <toward> <against> for the first mark */
            std::string eng;
            size_t a = 0, b = 0;
            in >> eng >> a >> b;
            bool ok = false;
            size_t ha = 0, hb = 0;
            if (reqs_.count(last_request_) && reqs_[last_request_].results.count(eng)) {
                const EngineResult &er = reqs_[last_request_].results[eng];
                if (!er.queries.empty()) { ha = er.queries[0].toward.size(); hb = er.queries[0].against.size(); ok = ha == a && hb == b; }
            }
            check(ok, eng + " rows " + std::to_string(ha) + " / " + std::to_string(hb));
            continue;
        }
        if (cmd == "pick") {                              /* pick <engine> toward|against <i>: as if the row were clicked */
            std::string eng, side;
            size_t i = 0;
            in >> eng >> side >> i;
            bool ok = false;
            if (reqs_.count(last_request_) && reqs_[last_request_].results.count(eng)) {
                const EngineResult &er = reqs_[last_request_].results[eng];
                if (!er.queries.empty()) {
                    const auto &rows = side == "against" ? er.queries[0].against : er.queries[0].toward;
                    if (i < rows.size()) { Source s = rows[i]; jump_to_source(s, eng); ok = true; }
                }
            }
            check(ok, "picked " + eng + " " + side + " " + std::to_string(i));
            return;
        }
        if (cmd == "expect_open") { std::string n; in >> n; check(region() && img_.region.name == n, "open " + (region() ? img_.region.name : std::string("none"))); continue; }
        if (cmd == "expect_highlight") {
            std::string n;
            int idx = -1;
            size_t px = 0;
            in >> n >> idx >> px;
            bool ok = hi_.on && hi_.region == n && hi_.index == idx && !hi_.disp.empty() && ann::runs_pixels(hi_.crop) == px;
            check(ok, "highlight " + hi_.region + " #" + std::to_string(hi_.index) + " " + std::to_string(ann::runs_pixels(hi_.crop)) + " px (" +
                          std::to_string(hi_.disp.size()) + " display runs)");
            continue;
        }
        if (cmd == "expect_highlight_on") {               /* a stroke is shown, on the open line, with pixels */
            bool ok = hi_.on && region() && hi_.region == img_.region.name && !hi_.disp.empty();
            check(ok, "highlight on: " + hi_.region + " #" + std::to_string(hi_.index) + " " + std::to_string(ann::runs_pixels(hi_.crop)) + " px");
            continue;
        }
        if (cmd == "expect_center") {                     /* expect_center <display x> <display y> <tol> */
            double x = 0, y = 0, tol = 0;
            in >> x >> y >> tol;
            check(std::fabs(cv_.cx - x) <= tol && std::fabs(cv_.cy - y) <= tol, "centre " + fmt("%.1f", cv_.cx) + ", " + fmt("%.1f", cv_.cy));
            continue;
        }
        if (cmd == "map") { std::string m; in >> m; st_.map = m; show_map(); continue; }
        if (cmd == "expect_map_shown") { std::string m; in >> m; check(img_.shown == m, "map shown " + img_.shown); continue; }
        if (cmd == "capture") { std::string p; in >> p; pending_capture_ = p; need_frames_ = std::max(need_frames_, 2); return; }
        if (cmd == "quit") {
            log_line("script done: " + std::to_string(script_.fails) + " failure(s)");
            script_.active = false;
#ifdef _WIN32
            PostMessageW(hwnd_, WM_CLOSE, 0, 0);
#else
            ann::glfw_request_close(hwnd_);
#endif
            return;
        }
        check(false, "unknown script command " + cmd);
    }
}

/* ---- the frame ---- */

void App::frame()
{
    drain_ui();
    run_script();
#ifdef _WIN32
    ImGui_ImplDX11_NewFrame();
    ImGui_ImplWin32_NewFrame();
#else
    ann::glfw_imgui_new_frame();
#endif
    ImGui::NewFrame();
    ImGuiIO &io = ImGui::GetIO();
    cv_.vx = panel_w_;
    cv_.vy = 0;
    cv_.vw = std::max(1.0f, io.DisplaySize.x - panel_w_);
    cv_.vh = std::max(1.0f, io.DisplaySize.y);
    panel();
    handle_keys();
    canvas_input();
    canvas_overlays();
    ImGui::Render();
    look_.gain = st_.gain;
    look_.offset = st_.offset;
    look_.overlay = st_.map != "none" && overlay_.ready();
    look_.overlay_opacity = st_.opacity;
    look_.cmap = st_.cmap;
    look_.ink_lo = 0.25f;
    look_.ink_hi = 0.75f;
    look_.ovl_mask = true;
    look_.labels = st_.labels_on;
    look_.label_opacity = st_.label_opacity;
    base_.finish_uploads(gpu_);
    overlay_.finish_uploads(gpu_);
    gpu_.begin_frame(0.11f, 0.12f, 0.14f);
    if (base_.ready()) canvas_.draw(gpu_, cv_, look_, base_, overlay_.ready() ? &overlay_ : nullptr, labels_layer_.ready() ? &labels_layer_ : nullptr);
#ifdef _WIN32
    ImGui_ImplDX11_RenderDrawData(ImGui::GetDrawData());
#else
    ann::glfw_imgui_render();
#endif
    if (!pending_capture_.empty()) {
        std::string err;
        bool ok = gpu_.save_png(pending_capture_, err);
        log_line(ok ? "captured " + pending_capture_ : "capture failed: " + err);
        pending_capture_.clear();
    }
    gpu_.present(true);
}

int App::run(HINSTANCE inst, int show)
{
    g_app = this;
#ifdef _WIN32
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
#else
    (void)inst;
    (void)show;
#endif
    const char *offscreen = std::getenv("INKAUDIT_TEST_OFFSCREEN");
    test_offscreen_ = offscreen && std::atoi(offscreen) == 1;
    if (!test_offscreen_) st_.load();
    no_submit_ = test_offscreen_ && std::getenv("INKAUDIT_TEST_NO_SUBMIT") && std::atoi(std::getenv("INKAUDIT_TEST_NO_SUBMIT")) == 1;
    std::string err;
#ifdef _WIN32
    WNDCLASSEXW wc = {sizeof wc};
    wc.style = CS_CLASSDC;
    wc.lpfnWndProc = wndproc_thunk;
    wc.hInstance = inst;
    wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
    wc.hIcon = LoadIcon(nullptr, IDI_APPLICATION);
    wc.lpszClassName = L"VesuviusInkAudit";
    RegisterClassExW(&wc);
    hwnd_ = CreateWindowExW(test_offscreen_ ? WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW : 0, wc.lpszClassName, L"Vesuvius ink audit",
                            WS_OVERLAPPEDWINDOW, test_offscreen_ ? -20000 : st_.win_x, test_offscreen_ ? -20000 : st_.win_y,
                            test_offscreen_ ? 1800 : st_.win_w, test_offscreen_ ? 1000 : st_.win_h, nullptr, nullptr, inst, nullptr);
    if (!hwnd_) return 1;
#else
    ann::GlfwWindowSpec spec;
    spec.title = "Vesuvius ink audit";
    spec.x = st_.win_x;
    spec.y = st_.win_y;
    spec.w = test_offscreen_ ? 1800 : st_.win_w;
    spec.h = test_offscreen_ ? 1000 : st_.win_h;
    spec.maximized = st_.maximized;
    spec.offscreen = test_offscreen_;
    hwnd_ = ann::glfw_open(spec, err);
    if (!hwnd_) {
        std::fprintf(stderr, "inkaudit: %s\n", err.c_str());
        log_line("start: no window: " + err);
        return 1;
    }
    {
        int fw = 0, fh = 0;
        float fs = 1;
        ann::glfw_drawable_size(hwnd_, fw, fh, fs);
        gpu_.resize(fw, fh, fs);
    }
#endif
    const char *test_gpu = test_offscreen_ ? std::getenv("INKAUDIT_TEST_GPU") : nullptr;
    std::string prefer = test_gpu ? test_gpu : st_.gpu;
    adapters_ = ann::gpu_adapter_names();
    if (!gpu_.init(hwnd_, err, prefer) || !canvas_.init(gpu_, err)) {
#ifdef _WIN32
        if (!test_offscreen_) MessageBoxW(hwnd_, ann::widen("Direct3D 11: " + err).c_str(), L"Vesuvius ink audit", MB_ICONERROR);
        log_line("Direct3D 11: " + err);
#else
        std::fprintf(stderr, "inkaudit: OpenGL: %s\n", err.c_str());
        log_line("OpenGL: " + err);
        ann::glfw_close(hwnd_);
#endif
        return 1;
    }
#ifdef _WIN32
    ShowWindow(hwnd_, test_offscreen_ ? SW_SHOWNOACTIVATE : st_.maximized ? SW_SHOWMAXIMIZED : show);
    UpdateWindow(hwnd_);
    dpi_ = GetDpiForWindow(hwnd_) / 96.0f;
#else
    dpi_ = ann::glfw_content_scale(hwnd_);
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
    if (ann::file_exists("C:\\Windows\\Fonts\\segoeui.ttf")) io.Fonts->AddFontFromFileTTF("C:\\Windows\\Fonts\\segoeui.ttf", 16.0f * dpi_);
    ImGui_ImplWin32_Init(hwnd_);
    ImGui_ImplDX11_Init(gpu_.device(), gpu_.context());
#else
    std::string font = ann::ui_font_path();
    if (!font.empty()) io.Fonts->AddFontFromFileTTF(font.c_str(), 16.0f * dpi_);
    ann::glfw_imgui_init(hwnd_);
#endif
    loader_.start();
    writer_.start();
    orch_.start(hwnd_);
    root_ = ann::find_repo_root();
    ann::set_path_root(root_);
    log_line("start: GPU " + gpu_.adapter_name + ", repo " + root_ + (test_offscreen_ ? ", off-screen test run" : "") + (no_submit_ ? ", no submit" : ""));
    {
        std::string merr;                                     /* the machine file: which card the explain jobs ask for */
        if (orch::machine_load(root_, machine_, merr)) log_line("machine file: " + merr + " (jobs will ask for any card)");
        log_line(orch::machine_summary(machine_));
        ann::set_path_map(machine_.path_map);             /* data paths written on another machine (ann_platform.h) */
    }
    const char *test_ws = test_offscreen_ ? std::getenv("INKAUDIT_TEST_WORKSPACE") : nullptr;
    const char *test_audit = test_offscreen_ ? std::getenv("INKAUDIT_TEST_AUDIT_DIR") : nullptr;
    const char *test_script = test_offscreen_ ? std::getenv("INKAUDIT_TEST_SCRIPT") : nullptr;
    if (test_script) {
        std::string text;
        if (ann::read_file(test_script, text)) {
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
    if (test_ws && *test_ws) ws_dir_ = test_ws;
    else if (!ann::workspace_dir_from_config(root_, ws_dir_, err)) message(err, true);
    audit_dir_ = test_audit && *test_audit ? std::string(test_audit) : join_path(ws_dir_, "audit");
    log_line("workspace " + ws_dir_ + ", audit " + audit_dir_);
    if (!ws_dir_.empty()) load_catalog();
    watch_th_ = std::thread([this] { watch_loop(); });
    bool done = false;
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
        if (!ann::glfw_pump(hwnd_, input)) break;
        if (input) need_frames_ = std::max(need_frames_, 3);
        if (ann::glfw_take_wake()) need_frames_ = std::max(need_frames_, 2);
        int fw = 0, fh = 0;
        float fs = 1;
        ann::glfw_drawable_size(hwnd_, fw, fh, fs);
        if (fw > 0 && fh > 0 && (fw != gpu_.width() || fh != gpu_.height() || fs != gpu_.scale())) {
            gpu_.resize(fw, fh, fs);
            need_frames_ = 3;
        }
#endif
        bool busy = loading_ || live_.active || panning_ || (hi_.on && now_s() - hi_.t0 < 2.0) || script_.active;
        if (need_frames_ > 0 || busy) {
            frame();
            if (need_frames_ > 0) need_frames_--;
        } else {
#ifdef _WIN32
            MsgWaitForMultipleObjects(0, nullptr, FALSE, 500, QS_ALLINPUT);
#else
            ann::glfw_wait(0.5);
#endif
            need_frames_ = std::max(need_frames_, 1);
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
    if (!test_offscreen_) ann::glfw_placement(hwnd_, st_.win_x, st_.win_y, st_.win_w, st_.win_h, st_.maximized);
#endif
    if (!test_offscreen_) st_.save();
    {
        std::lock_guard<std::mutex> lk(watch_mu_);
        watch_quit_ = true;
    }
    watch_cv_.notify_all();
    if (watch_th_.joinable()) watch_th_.join();
    marks_.wait_writes();
    cleanup_jobs();
    orch_.stop();
    loader_.stop();
    writer_.stop();
#ifdef _WIN32
    ImGui_ImplDX11_Shutdown();
    ImGui_ImplWin32_Shutdown();
#else
    ann::glfw_imgui_shutdown();
#endif
    ImGui::DestroyContext();
    base_.release();
    overlay_.release();
    labels_layer_.release();
    canvas_.shutdown();
    gpu_.shutdown();
#ifndef _WIN32
    ann::glfw_close(hwnd_);
#endif
    return script_.fails ? 2 : 0;
}

#ifdef _WIN32
static LONG WINAPI crash_filter(EXCEPTION_POINTERS *ep)
{
    char b[160];
    std::snprintf(b, sizeof b, "CRASH: exception 0x%08lx at %p", ep && ep->ExceptionRecord ? ep->ExceptionRecord->ExceptionCode : 0ul,
                  ep && ep->ExceptionRecord ? ep->ExceptionRecord->ExceptionAddress : nullptr);
    log_write(log_stamp(b));
    std::string path = join_path(app_dir(), "crash_" + std::to_string(GetCurrentProcessId()) + ".dmp");
    HANDLE f = CreateFileW(ann::widen(path).c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f != INVALID_HANDLE_VALUE) {
        MINIDUMP_EXCEPTION_INFORMATION mi = {GetCurrentThreadId(), ep, FALSE};
        MiniDumpWriteDump(GetCurrentProcess(), GetCurrentProcessId(), f, MiniDumpWithIndirectlyReferencedMemory, ep ? &mi : nullptr, nullptr, nullptr);
        CloseHandle(f);
    }
    return EXCEPTION_CONTINUE_SEARCH;
}
#else
static void log_now(const std::string &s) { log_write(log_stamp(s)); }
#endif

int inkaudit_main(void *hinstance, int show)
{
#ifdef _WIN32
    SetUnhandledExceptionFilter(crash_filter);
#else
    ann::install_crash_log(log_now);                      /* a fatal signal: its line and a backtrace in inkaudit.log */
#endif
    int rc = 0;
    {
        App app;
        rc = app.run((HINSTANCE)hinstance, show);
    }
    log_line("exit (" + std::to_string(rc) + ")");
    log_queue().stop();
    return rc;
}

/* ---- selftest ---- */

int inkaudit_selftest(const std::string &scratch)
{
    int fails = 0;
    ann::make_dirs(scratch);
    fails += audit_selftest(join_path(scratch, "audit"));
    int f2 = 0;
    /* the label pyramid copy: OR mips and a turned piece */
    const int W = 37, H = 23;
    std::vector<uint8_t> codes((size_t)W * H, 0);
    codes[(size_t)3 * W + 5] = 1;
    codes[(size_t)20 * W + 30] = 3;
    std::vector<Turn> turns{{28, 18, 34, 23, ann::TURN_ROT180, 1}};
    LabelPyr p;
    p.build(codes.data(), W, H, turns);
    f2 += p.lv[0][(size_t)3 * W + 5] != 1 || p.lv[0][(size_t)20 * W + 31] != 4 || p.lv[0][(size_t)20 * W + 30] != 0;
    f2 += p.lv.back().size() != 1 || p.lv.back()[0] != (1 | 4);
    /* crop <-> display runs through the turns (an involution): a mark painted on a turned piece lands in the crop frame */
    std::vector<Run> disp{{20, 29, 31}, {5, 3, 6}};
    std::vector<Run> crop = disp;
    ann::runs_through_turns(crop, turns);
    std::vector<Run> back = to_display(crop, turns);
    ann::normalize_runs(disp);
    f2 += back.size() != disp.size();
    for (size_t i = 0; i < back.size() && i < disp.size(); i++) f2 += back[i].y != disp[i].y || back[i].x0 != disp[i].x0 || back[i].x1 != disp[i].x1;
    bool found = false;
    for (const Run &r : crop) found = found || (r.y == 20 && r.x0 == 30 && r.x1 == 32);   /* (29..31, 20) -> (32..30, 20) in the piece */
    f2 += !found;
    /* the map value under a mark */
    Gray8 m;
    m.w = 4; m.h = 2; m.px = {0, 255, 255, 0, 51, 51, 51, 51};
    f2 += std::fabs(mean_under(m, {{0, 1, 2}}) - 1.0) > 1e-12 || std::fabs(mean_under(m, {{1, 0, 3}}) - 0.2) > 1e-12 || mean_under(m, {{5, 0, 3}}) != -1;
    /* a request read back as the panel shows it */
    ReqView rv;
    std::string err;
    std::vector<Mark> ms(1);
    ms[0].id = "m1"; ms[0].region = "L"; ms[0].kind = MARK_FN; ms[0].runs = {{3, 1, 4}};
    Json req = request_json("a20261008T000000Z_0001", "W", "r07", "P", ms, {"tracin"}, 10);
    f2 += !parse_request(req.dump(true), rv, err) || rv.marks.size() != 1 || rv.marks[0].kind != MARK_FN || rv.marks[0].runs.size() != 1 ||
          rv.run != "r07";
    std::fprintf(stderr, "  ia_app selftest: %s\n", f2 ? "FAIL" : "ok");
    fails += f2;
    std::fprintf(stderr, "inkaudit selftest: %d failure(s)\n", fails);
    return fails;
}

}  // namespace ia
