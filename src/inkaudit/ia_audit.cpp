#include "ia_audit.h"

#include "../annotator/ann_platform.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/stat.h>
#include <unistd.h>
#include <chrono>
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <sstream>

namespace ia {

using ann::join_path;

const char *kind_name(int k) { return k == MARK_FN ? "fn" : "fp"; }

/* ---- pixel runs <-> pts ---------------------------------------------------------------------------------- */

Json runs_to_pts(const std::vector<Run> &runs)
{
    Json a = Json::array();
    for (const Run &r : runs) {
        Json p = Json::array();
        p.push(Json::number(r.x0));
        p.push(Json::number(r.y));
        Json q = Json::array();
        q.push(Json::number(r.x1));
        q.push(Json::number(r.y));
        a.push(p);
        a.push(q);
    }
    return a;
}

bool pts_to_runs_any(const Json &pts, std::vector<Run> &out)
{
    out.clear();
    if (pts.type != Json::Array || pts.a.size() % 2) return false;
    for (size_t i = 0; i + 1 < pts.a.size(); i += 2) {
        const Json &p = pts.a[i], &q = pts.a[i + 1];
        if (p.type != Json::Array || q.type != Json::Array || p.a.size() != 2 || q.a.size() != 2) return false;
        long long a = std::llround(p.a[0].n), y = std::llround(p.a[1].n), e = std::llround(q.a[0].n), y2 = std::llround(q.a[1].n);
        if (y != y2 || e < a) return false;
        out.push_back(Run{(int)y, (int)a, (int)e});
    }
    return true;
}

/* ---- marks ------------------------------------------------------------------------------------------------ */

std::string marks_path(const std::string &audit_dir, const std::string &run, const std::string &region)
{
    return join_path(join_path(join_path(audit_dir, "marks"), run), region + "_marks.jsonl");
}

static std::vector<std::string> lines_of(const std::string &text)
{
    std::vector<std::string> out;
    for (size_t a = 0; a < text.size();) {
        size_t nl = text.find('\n', a);
        if (nl == std::string::npos) nl = text.size();
        std::string l = text.substr(a, nl - a);
        while (!l.empty() && (l.back() == '\r' || l.back() == ' ')) l.pop_back();
        if (!l.empty()) out.push_back(l);
        a = nl + 1;
    }
    return out;
}

bool marks_replay(const std::string &text, const std::string &run, const std::string &region, std::vector<Mark> &out,
                  std::string &err)
{
    out.clear();
    int n = 0;
    for (const std::string &l : lines_of(text)) {
        n++;
        Json j;
        if (const char *e = orch::json_parse(l, j)) { err = "marks line " + std::to_string(n) + ": " + e; return false; }
        if (j.get("delete")) {
            std::string id = j.str("delete");
            out.erase(std::remove_if(out.begin(), out.end(), [&](const Mark &m) { return m.id == id; }), out.end());
            continue;
        }
        Mark m;
        m.id = j.str("id");
        m.t = j.str("t");
        m.kind = j.str("kind") == "fn" ? MARK_FN : MARK_FP;
        m.region = region;
        m.run = run;
        if (const Json *view = j.get("view")) {
            if ((!view->str("region").empty() && view->str("region") != region) ||
                (!view->str("run").empty() && view->str("run") != run)) {
                err = "marks line " + std::to_string(n) + " belongs to another region or run";
                return false;
            }
        }
        m.map_value = j.num("map_value", -1);
        const Json *pts = j.get("pts");
        if (m.id.empty() || !pts || !pts_to_runs_any(*pts, m.runs)) { err = "marks line " + std::to_string(n) + ": no id or bad pts"; return false; }
        ann::normalize_runs(m.runs);
        if (!m.runs.empty()) m.box = ann::runs_box(m.runs);
        /* A recovered pending suffix may already be in the main log. Replaying it is idempotent. */
        out.erase(std::remove_if(out.begin(), out.end(), [&](const Mark &x) { return x.id == m.id; }), out.end());
        out.push_back(std::move(m));
    }
    return true;
}

bool read_marks(const std::string &path, const std::string &run, const std::string &region, std::vector<Mark> &out,
                std::string &err)
{
    std::string text;
    for (const std::string &p : {path, path + ".pending"}) {
        std::string part;
        if (ann::file_exists(p) && !ann::read_file(p, part)) { err = "cannot read " + p; return false; }
        text += part;
    }
    return marks_replay(text, run, region, out, err);
}

std::string mark_add_line(const Mark &m)
{
    Json j = Json::object();
    j.set("t", Json::string(m.t.empty() ? ann::utc_iso() : m.t));
    j.set("id", Json::string(m.id));
    j.set("kind", Json::string(kind_name(m.kind)));
    j.set("pts", runs_to_pts(m.runs));
    j.set("radius", Json::number(0));
    if (m.map_value >= 0) j.set("map_value", Json::number(std::round(m.map_value * 1e6) / 1e6));
    Json v = Json::object();
    v.set("run", Json::string(m.run));
    v.set("region", Json::string(m.region));
    v.set("tool", Json::string("inkaudit.exe"));
    j.set("view", v);
    return j.dump() + "\n";
}

std::string mark_delete_line(const std::string &id)
{
    Json j = Json::object();
    j.set("t", Json::string(ann::utc_iso()));
    j.set("delete", Json::string(id));
    return j.dump() + "\n";
}

std::string new_mark_id()
{
    static std::mutex mu;
    static std::string last;
    static int bump = 0;
    std::lock_guard<std::mutex> lk(mu);
    std::string id = "m" + ann::utc_compact();
    if (id == last || (bump && id.compare(0, last.size(), last) == 0)) id = last + "_" + std::to_string(++bump);
    else { last = id; bump = 0; }
    return id;
}

void MarkStore::adopt(const std::string &audit_dir, const std::string &run, const std::string &region, std::vector<Mark> marks)
{
    ws_ = audit_dir;
    run_ = run;
    region_ = region;
    path_ = marks_path(audit_dir, run, region);
    marks_ = std::move(marks);
}

bool MarkStore::load(const std::string &audit_dir, const std::string &run, const std::string &region, std::string &err)
{
    ws_ = audit_dir;
    run_ = run;
    region_ = region;
    path_ = marks_path(audit_dir, run, region);
    marks_.clear();
    return read_marks(path_, run, region, marks_, err);
}

MarkStore::~MarkStore()
{
    writer_.stop();
    for (const auto &p : pending_) if (!p.second.empty()) write_pending(p.first, 1);
}

bool MarkStore::write_pending(const std::string &path, int attempts)
{
    std::string &data = pending_[path];
    if (data.empty()) return true;
    /* Write ahead: if the append or shutdown fails, the next open recovers this exact destination's suffix. */
    bool saved = ann::write_atomic(path + ".pending", data);
    if (saved) {
        for (int i = 0; i < attempts; i++) {
            if (ann::append_file(path, data)) {
                data.clear();
                /* An uncleared suffix is safe to replay; it is also read before the next append. */
                ann::write_atomic(path + ".pending", "");
                return true;
            }
            if (i + 1 < attempts) ann::sleep_ms(100);
        }
    }
    std::lock_guard<std::mutex> lk(err_mu_);
    write_err_ = "marks still pending for " + path + (saved ? "; saved in " + path + ".pending" : "; recovery file could not be written either");
    return false;
}

void MarkStore::append(const std::string &line)
{
    std::string path = path_;
    writer_.post([this, path, line] {
        std::string dir = path.substr(0, path.find_last_of("\\/"));
        ann::make_dirs(dir);
        std::string &pending = pending_[path];
        if (pending.empty()) ann::read_file(path + ".pending", pending);
        pending += line;
        write_pending(path, 20);
    });
}

void MarkStore::add(const Mark &m)
{
    marks_.push_back(m);
    append(mark_add_line(m));
}

bool MarkStore::remove(const std::string &id_ref)
{
    const std::string id = id_ref;                        /* a copy: callers pass marks().back().id, which erase() frees */
    auto it = std::find_if(marks_.begin(), marks_.end(), [&](const Mark &m) { return m.id == id; });
    if (it == marks_.end()) return false;
    marks_.erase(it);
    append(mark_delete_line(id));
    return true;
}

std::string MarkStore::take_write_error()
{
    std::lock_guard<std::mutex> lk(err_mu_);
    std::string e = write_err_;
    write_err_.clear();
    return e;
}

/* ---- runs ------------------------------------------------------------------------------------------------- */

std::vector<std::string> list_subdirs(const std::string &dir, const std::string &pattern)
{
    std::vector<std::string> out = ann::list_entries(dir, pattern, true);
    std::sort(out.begin(), out.end());
    return out;
}

std::vector<Exemplar> load_exemplars(const std::string &audit_dir, std::string &err)
{
    std::vector<Exemplar> out;
    std::string root = join_path(audit_dir, "exemplars");
    for (const std::string &sub : list_subdirs(root, "*")) {
        std::string dir = join_path(root, sub), text;
        Json j;
        if (!ann::read_file(join_path(dir, "region.json"), text) || orch::json_parse(text, j)) { err = "unreadable " + dir; continue; }
        Exemplar e;
        e.region.name = j.str("name", sub);
        e.region.dir = dir;
        e.region.width = (int)j.i64("width");
        e.region.height = (int)j.i64("height");
        e.region.depth = (int)j.i64("depth", 21);
        e.region.centre = (int)j.i64("centre", 10);
        e.region.scroll = j.str("scroll");
        e.region.note = "exemplar: " + j.str("note");
        e.region.sheet = j.str("sheet");
        e.region.box = j.str("box");
        if (const Json *lf = j.get("labels_from")) {
            e.from_region = lf->str("region");
            e.dx = (int)lf->i64("dx");
            e.dy = (int)lf->i64("dy");
        }
        if (e.region.width > 0 && e.region.height > 0) out.push_back(e);
    }
    return out;
}

std::string run_map_path(const std::string &region_dir, const std::string &region, const std::string &run)
{
    return join_path(join_path(region_dir, "ft_maps"), region + "_k+00_ftall-" + run + "_readerv2bq.tif");
}

std::vector<std::string> receipt_problems(const Json &receipt)
{
    std::vector<std::string> out;
    if (!receipt.get("windows")) out.push_back("its receipt lists no windows (a custom training loop)");
    struct W { const char *k; double v; } want[] = {{"steps", 400}, {"batch", 16}, {"lr", 1e-3}, {"momentum", 0.9}, {"weight_decay", 3e-5},
                                                    {"warmup", 40}, {"clip", 1.0}, {"label_smoothing", 0.5}, {"seed", 42}};
    for (const W &w : want) {
        const Json *v = receipt.get(w.k);
        if (!v || v->type != Json::Number) { out.push_back(std::string("no ") + w.k); continue; }
        if (std::fabs(v->n - w.v) > 1e-9 * std::max(1.0, std::fabs(w.v))) {
            char b[96];
            std::snprintf(b, sizeof b, "%s %g != %g", w.k, v->n, w.v);
            out.push_back(b);
        }
    }
    std::string rec = receipt.str("recipe");
    double aw = receipt.num("anchor_weight", -1);
    if (rec == "plain") { if (std::fabs(aw) > 1e-9) out.push_back("anchor weight of plain != 0"); }
    else if (rec == "anchored") { if (std::fabs(aw - 1.0) > 1e-9) out.push_back("anchor weight of anchored != 1"); }
    else out.push_back("recipe '" + rec + "' unknown");
    if (const Json *z = receipt.get("windows_z")) {
        bool ok = z->type == Json::Array && z->a.size() == 3 && z->a[0].n == 0 && z->a[1].n == 2 && z->a[2].n == 4;
        if (!ok) out.push_back("windows_z != [0, 2, 4]");
    }
    return out;
}

std::vector<RunInfo> list_runs(const std::string &ws_dir, const std::vector<std::string> &map_region_names,
                               const std::map<std::string, std::string> &region_dirs, const std::string &audit_dir)
{
    std::vector<RunInfo> out;
    std::vector<std::pair<std::string, std::string>> found;      /* (run, folder) */
    std::string ft = join_path(ws_dir, "finetune");
    for (const std::string &rn : list_subdirs(ft, "r*")) found.push_back({rn, join_path(ft, rn)});
    size_t n_ws = found.size();
    if (!audit_dir.empty()) {
        std::string ar = join_path(audit_dir, "runs");
        for (const std::string &rn : list_subdirs(ar, "r*")) found.push_back({rn, join_path(ar, rn)});
    }
    for (size_t k = 0; k < found.size(); k++) {
        const std::string &rn = found[k].first, &rd = found[k].second;
        if (rn.size() < 3 || !std::isdigit((unsigned char)rn[1])) continue;
        Json status, recipe;
        std::string text;
        if (ann::read_file(join_path(rd, "status.json"), text)) orch::json_parse(text, status);
        if (ann::read_file(join_path(rd, "recipe.json"), text)) orch::json_parse(text, recipe);
        for (const std::string &sc : list_subdirs(rd, "*")) {
            std::string fold = join_path(join_path(rd, sc), "fold_all");
            if (!ann::file_exists(join_path(fold, "model.pth"))) continue;
            RunInfo ri;
            ri.name = rn;
            ri.scroll = sc;
            ri.dir = rd;
            ri.audit_run = k >= n_ws;
            ri.started = status.str("started_utc");
            ri.recipe = recipe.str("recipe");
            std::string note = recipe.str("round");
            if (!recipe.str("note").empty()) note += (note.empty() ? "" : ": ") + recipe.str("note");
            ri.note = note;
            Json receipt;
            if (ann::read_file(join_path(fold, "receipt.json"), text) && !orch::json_parse(text, receipt)) {
                auto probs = receipt_problems(receipt);
                ri.replayable = probs.empty();
                for (size_t i = 0; i < probs.size(); i++) ri.why_not += (i ? "; " : "") + probs[i];
            } else {
                ri.why_not = "no readable receipt.json";
            }
            if (ri.replayable && !ann::file_exists(join_path(rd, "labels.json"))) { ri.replayable = false; ri.why_not = "no labels.json"; }
            for (const std::string &reg : map_region_names) {
                auto it = region_dirs.find(reg);
                if (it != region_dirs.end() && ann::file_exists(run_map_path(it->second, reg, rn))) ri.regions_with_map.push_back(reg);
            }
            out.push_back(ri);
        }
    }
    std::sort(out.begin(), out.end(), [](const RunInfo &a, const RunInfo &b) {
        int na = std::atoi(a.name.c_str() + 1), nb = std::atoi(b.name.c_str() + 1);
        return na != nb ? na > nb : a.scroll < b.scroll;
    });
    return out;
}

/* ---- requests --------------------------------------------------------------------------------------------- */

std::string requests_dir(const std::string &audit_dir) { return join_path(audit_dir, "requests"); }
std::string results_dir(const std::string &audit_dir) { return join_path(audit_dir, "results"); }

std::string new_request_id()
{
#ifdef _WIN32
    static std::mt19937 rng((unsigned)GetTickCount64() ^ (unsigned)GetCurrentProcessId());
#else
    static std::mt19937 rng((unsigned)std::chrono::steady_clock::now().time_since_epoch().count() ^ (unsigned)getpid());
#endif
    std::string c = ann::utc_compact();                   /* 20261008T211530123456Z */
    char b[64];
    std::snprintf(b, sizeof b, "a%sZ_%04x", c.substr(0, 15).c_str(), (unsigned)(rng() & 0xffff));
    return b;
}

Json request_json(const std::string &id, const std::string &ws_dir, const std::string &run, const std::string &scroll,
                  const std::vector<Mark> &marks, const std::vector<std::string> &engines, int top)
{
    Json j = Json::object();
    j.set("format", Json::string("inkaudit_request_v1"));
    j.set("id", Json::string(id));
    j.set("created_utc", Json::string(ann::utc_iso()));
    j.set("workspace", Json::string(ws_dir));
    j.set("run", Json::string(run));
    j.set("scroll", Json::string(scroll));
    Json e = Json::array();
    for (const std::string &s : engines) e.push(Json::string(s));
    j.set("engines", e);
    j.set("top", Json::number(top));
    Json q = Json::array();
    for (const Mark &m : marks) {
        Json o = Json::object();
        o.set("qid", Json::string(m.id));
        o.set("region", Json::string(m.region));
        o.set("kind", Json::string(kind_name(m.kind)));
        o.set("pts", runs_to_pts(m.runs));
        if (m.map_value >= 0) o.set("map_value", Json::number(m.map_value));
        q.push(o);
    }
    j.set("queries", q);
    return j;
}

Json explain_job_spec(const std::string &root, const std::string &request_path, const std::string &id,
                      const std::string &run, size_t n_marks, const std::string &gpu)
{
    Json argv = Json::array();
    argv.push(Json::string(ann::venv_python(root)));
    argv.push(Json::string("-u"));
    argv.push(Json::string(join_path(root, "scripts\\ink\\inkinf.py")));
    argv.push(Json::string("explain"));
    argv.push(Json::string(request_path));
    Json s = Json::object();
    s.set("name", Json::string("inkaudit: explain " + id + " (" + run + ", " + std::to_string(n_marks) + " mark" + (n_marks == 1 ? "" : "s") + ")"));
    s.set("owner", Json::string("inkaudit"));
    s.set("argv", argv);
    s.set("cwd", Json::string(root));
    Json env = Json::object();
    env.set("PYTHONPATH", Json::string(join_path(root, "python\\src")));
    env.set("PYTHONUNBUFFERED", Json::string("1"));
    s.set("env", env);
    Json res = Json::object();
    res.set("mem_gb", Json::number(20));                      /* measured peaks 13-17 GB on r25 (32 lines, 91 windows) */
    res.set("threads", Json::number(8));
    res.set("gpu", Json::string(gpu));                       /* the machine file's "explain" role: never the annotation card */
    res.set("gpu_lock", Json::boolean(true));                /* the card is the explainer's alone (user, 2026-10-08) */
    s.set("resources", res);
    s.set("mem_cap", Json::boolean(false));
    s.set("priority", Json::number(5));
    Json tags = Json::array();
    tags.push(Json::string("inkaudit"));
    tags.push(Json::string("explain"));
    tags.push(Json::string(run));
    s.set("tags", tags);
    s.set("submit_key", Json::string(id));
    return s;
}

/* ---- results ---------------------------------------------------------------------------------------------- */

std::vector<int64_t> jobs_to_cancel(const std::vector<OrchJobRef> &jobs, const std::set<int64_t> &mine, bool orphans)
{
    static const char *unfinished[] = {"queued", "held", "starting", "running", "stopping", "lost", "interrupted"};
    std::vector<int64_t> out;
    for (const OrchJobRef &j : jobs) {
        bool open = false;
        for (const char *s : unfinished) open = open || j.state == s;
        if (open && (mine.count(j.id) || orphans)) out.push_back(j.id);
    }
    return out;
}

std::string request_of_job_name(const std::string &name)
{
    static const std::string head = "inkaudit: explain ";
    if (name.compare(0, head.size(), head) != 0) return "";
    size_t end = name.find(' ', head.size());
    std::string id = name.substr(head.size(), end == std::string::npos ? std::string::npos : end - head.size());
    return id.size() > 1 && id[0] == 'a' ? id : "";
}

std::string cancelled_status_json(const std::string &req_id, int64_t job, const std::string &why)
{
    Json j = Json::object();
    j.set("request", Json::string(req_id));
    j.set("state", Json::string("cancelled"));
    j.set("stage", Json::string(""));
    j.set("progress", Json::number(-1));
    j.set("engines_done", Json::array());
    j.set("message", Json::string(why));
    j.set("updated_utc", Json::string(ann::utc_iso()));
    j.set("job", Json::number((double)job));
    return j.dump(true);
}

bool parse_status(const std::string &text, Status &out, std::string &err)
{
    Json j;
    if (const char *e = orch::json_parse(text, j)) { err = e; return false; }
    out.state = j.str("state");
    out.stage = j.str("stage");
    out.message = j.str("message");
    out.progress = j.num("progress", -1);
    out.engines_done.clear();
    if (const Json *d = j.get("engines_done")) for (const Json &x : d->a) out.engines_done.push_back(x.s);
    const Json *job = j.get("job");
    out.job = !job ? "" : job->type == Json::String ? job->s : job->type == Json::Number ? std::to_string((long long)job->n) : "";
    return true;
}

static bool parse_source(const Json &s, Source &o)
{
    o.rank = (int)s.i64("rank");
    o.region = s.str("region");
    o.index = (int)s.i64("index", -1);
    o.t = s.str("t");
    o.cls = s.str("cls");
    o.overlay = s.str("overlay");
    o.px = (int)s.i64("px");
    o.score = s.num("score");
    if (const Json *p = s.get("parts")) { o.painted = p->num("painted"); o.ring = p->num("ring"); }
    if (const Json *th = s.get("tracin_head")) { o.tracin_head = th->n; o.has_tracin_head = true; }
    if (const Json *b = s.get("bbox")) {
        if (b->type == Json::Array && b->a.size() == 4) {
            o.bbox = ann::Box{(int)b->a[0].n, (int)b->a[1].n, (int)b->a[2].n, (int)b->a[3].n};
            o.has_bbox = true;
        }
    }
    if (const Json *r = s.get("runs")) return pts_to_runs_any(*r, o.runs);
    return true;
}

bool parse_result(const std::string &text, EngineResult &out, std::string &err)
{
    Json j;
    if (const char *e = orch::json_parse(text, j)) { err = e; return false; }
    if (j.str("format") != "inkaudit_result_v1") { err = "format " + j.str("format"); return false; }
    out.engine = j.str("engine");
    out.run = j.str("run");
    out.note = j.str("engine_note");
    out.result_id = j.str("result_id");
    if (const Json *r = j.get("replay")) {
        out.weights_rel_diff = r->num("weights_rel_diff_vs_run", -1);
        out.head_closure = r->num("head_rollback_closure_rel_err", -1);
    }
    out.queries.clear();
    const Json *qs = j.get("queries");
    if (!qs) { err = "no queries"; return false; }
    for (const Json &q : qs->a) {
        QueryResult r;
        r.qid = q.str("qid");
        r.region = q.str("region");
        r.kind = q.str("kind");
        r.px = (int)q.i64("px");
        r.map_value = q.num("map_value", -1);
        r.base_value = q.num("base_value", -1);
        r.tuned_value = q.num("tuned_value", -1);
        r.run_model_value = q.num("run_model_value", -1);
        r.explained = q.num("explained");
        const Json *res = q.get("residual");
        r.has_residual = res && res->type == Json::Number;
        r.residual = r.has_residual ? res->n : 0;
        r.first_order_total = q.num("first_order_total");
        if (const Json *v = q.get("validation")) {
            r.validation_state = v->str("state");
            r.inputs_verified = v->flag("inputs_verified");
            r.verified = j.i64("attribution_version") >= 2 && r.inputs_verified && r.validation_state == "verified";
            r.map_error = v->num("map_error", -1);
            r.replay_error = v->num("replay_error", -1);
            r.conservation_error = v->num("conservation_error", -1);
            r.conservation_tolerance = v->num("conservation_error_tolerance", -1);
            if (const Json *reasons = v->get("reasons")) for (const Json &reason : reasons->a) {
                if (!r.validation_message.empty()) r.validation_message += "; ";
                r.validation_message += reason.s;
            }
        }
        if (const Json *t = q.get("totals")) {
            r.toward_total = t->num("strokes_toward_error");
            r.against_total = t->num("strokes_against_error");
            r.anchor = t->num("anchor");
            r.weight_decay = t->num("weight_decay");
        }
        r.n_toward = (int)q.i64("n_strokes_toward");
        r.n_against = (int)q.i64("n_strokes_against");
        for (const char *side : {"toward_error", "against_error"}) {
            if (const Json *lst = q.get(side))
                for (const Json &s : lst->a) {
                    Source o;
                    if (!parse_source(s, o)) { err = std::string("bad runs in ") + side; return false; }
                    (std::string(side) == "toward_error" ? r.toward : r.against).push_back(std::move(o));
                }
        }
        out.queries.push_back(std::move(r));
    }
    return true;
}

bool parse_loo(const std::string &text, std::vector<LooResult> &out, std::string &err)
{
    Json j;
    if (const char *e = orch::json_parse(text, j)) { err = e; return false; }
    if (j.str("format") != "inkaudit_loo_v1") { err = "leave-one-out format"; return false; }
    out.clear();
    if (const Json *checks = j.get("checks")) for (const Json &c : checks->a) {
        LooResult r;
        r.qid = c.str("qid"); r.region = c.str("region"); r.index = (int)c.i64("index", -1);
        r.engine = c.str("engine"); r.state = c.str("state"); r.message = c.str("message");
        r.result_id = c.str("result_id");
        r.job = std::atoll(c.str("job").c_str());
        r.before = c.num("before"); r.after = c.num("after"); r.actual = c.num("actual"); r.predicted = c.num("predicted");
        out.push_back(r);
    }
    return true;
}

std::string snapshot_edits_path(const std::string &ws_dir, const std::string &run, const std::string &region)
{
    std::string rd = join_path(join_path(ws_dir, "finetune"), run);
    if (!ann::file_exists(join_path(rd, "labels.json"))) {          /* an audit run (leave-one-out) */
        std::string ad = join_path(join_path(join_path(ws_dir, "audit"), "runs"), run);
        if (ann::file_exists(join_path(ad, "labels.json"))) rd = ad;
    }
    return join_path(join_path(rd, "labels_snapshot"), region + "_edits.jsonl");
}

/* ---- selftest --------------------------------------------------------------------------------------------- */

int audit_selftest(const std::string &scratch)
{
    int f = 0;
    auto check = [&](bool ok, const char *what) {
        if (!ok) { std::fprintf(stderr, "  ia_audit FAIL: %s\n", what); f++; }
    };
    ann::make_dirs(scratch);
    /* 1. runs <-> pts */
    std::vector<Run> runs{{3, 1, 5}, {4, 2, 2}, {9, 0, 10}};
    std::vector<Run> back;
    check(pts_to_runs_any(runs_to_pts(runs), back) && back.size() == 3 && back[1].y == 4 && back[1].x0 == 2 && back[1].x1 == 2,
          "runs <-> pts round trip");
    Json bad;
    orch::json_parse("[[5,1],[3,1]]", bad);
    check(!pts_to_runs_any(bad, back), "a right-to-left run refused");
    orch::json_parse("[[1,1],[3,2]]", bad);
    check(!pts_to_runs_any(bad, back), "a run across rows refused");
    orch::json_parse("[[1,1]]", bad);
    check(!pts_to_runs_any(bad, back), "an odd point list refused");
    /* 2. marks log */
    std::string ws = join_path(scratch, "ws");
    MarkStore store;
    std::string err;
    check(store.load(ws, "r07", "LINE_a", err) && store.marks().empty(), "empty marks");
    Mark a, b, c;
    a.id = new_mark_id(); a.kind = MARK_FP; a.region = "LINE_a"; a.run = "r07"; a.runs = {{10, 5, 9}, {11, 5, 9}}; a.map_value = 0.81;
    b.id = new_mark_id(); b.kind = MARK_FN; b.region = "LINE_a"; b.run = "r07"; b.runs = {{20, 1, 1}};
    c.id = new_mark_id(); c.kind = MARK_FP; c.region = "LINE_a"; c.run = "r07"; c.runs = {{30, 0, 3}};
    check(a.id != b.id && b.id != c.id && a.id[0] == 'm', "mark ids unique");
    store.add(a);
    store.add(b);
    store.add(c);
    check(store.remove(b.id) && !store.remove("nope"), "remove by id");
    /* removing through a reference into the store (the UI's 'remove the newest' path): the delete line keeps its id */
    Mark d;
    d.id = new_mark_id(); d.kind = MARK_FN; d.region = "LINE_a"; d.run = "r07"; d.runs = {{40, 2, 4}};
    store.add(d);
    check(store.remove(store.marks().back().id) && store.marks().size() == 2, "remove the newest by reference");
    store.wait_writes();
    MarkStore again;
    check(again.load(ws, "r07", "LINE_a", err) && again.marks().size() == 2 && again.marks()[0].id == a.id &&
          again.marks()[1].id == c.id && again.marks()[0].runs.size() == 2 && std::fabs(again.marks()[0].map_value - 0.81) < 1e-9 &&
          again.marks()[1].kind == MARK_FP, "marks replay (add, add, add, delete)");
    std::string text;
    ann::read_file(marks_path(ws, "r07", "LINE_a"), text);
    check(lines_of(text).size() == 6, "the log keeps 6 lines (4 adds, 2 deletes)");
    Json del;
    check(!orch::json_parse(lines_of(text)[5], del) && del.str("delete") == d.id, "the reference-removed mark's delete line names it");
    Json first;
    check(!orch::json_parse(lines_of(text)[0], first) && first.str("kind") == "fp" && first.get("view") &&
          first.get("view")->str("tool") == "inkaudit.exe" && first.num("radius", -1) == 0, "an add line's fields");
    /* 3. request + job spec */
    std::vector<Mark> ms = again.marks();
    Json req = request_json("a20261008T211530Z_3f2c", ws, "r07", "PHerc0211", ms, {"lastlayer", "rollback", "tracin"}, 40);
    check(req.str("format") == "inkaudit_request_v1" && req.get("queries")->a.size() == 2 &&
          req.get("queries")->a[0].str("qid") == a.id && req.get("queries")->a[0].str("kind") == "fp" &&
          req.get("queries")->a[0].get("pts")->a.size() == 4 && req.get("engines")->a.size() == 3 && req.num("top") == 40,
          "request json");
    Json spec = explain_job_spec("D:\\root", "D:\\ws\\audit\\requests\\x.json", "a20261008T211530Z_3f2c", "r07", 2, "pro4000");
    const Json *av = spec.get("argv");
    check(av && av->a.size() == 5 && av->a[2].s == join_path("D:\\root", "scripts\\ink\\inkinf.py") && av->a[3].s == "explain" &&
          spec.str("owner") == "inkaudit" && spec.get("resources")->str("gpu") == "pro4000" &&
          spec.str("submit_key") == "a20261008T211530Z_3f2c" && spec.get("env")->str("PYTHONPATH") == join_path("D:\\root", "python\\src") &&
          spec.get("resources")->flag("gpu_lock"),
          "explain job spec (the given card, locked)");
    Json spec_any = explain_job_spec("D:\\root", "D:\\ws\\audit\\requests\\x.json", "a20261008T211530Z_3f2d", "r07", 1, "any");
    check(spec_any.get("resources")->str("gpu") == "any" && spec_any.get("resources")->flag("gpu_lock"),
          "explain job spec without a machine file: any card, still locked");
    std::string rid = new_request_id();
    check(rid.size() == 22 && rid[0] == 'a' && rid[16] == 'Z' && rid[17] == '_', "request id format");
    /* 4. receipts */
    Json rc;
    orch::json_parse("{\"windows\": [], \"steps\": 400, \"batch\": 16, \"lr\": 0.001, \"momentum\": 0.9, \"weight_decay\": 3e-05, "
                     "\"warmup\": 40, \"clip\": 1.0, \"label_smoothing\": 0.5, \"seed\": 42, \"recipe\": \"anchored\", "
                     "\"anchor_weight\": 1.0, \"windows_z\": [0, 2, 4]}", rc);
    check(receipt_problems(rc).empty(), "a stock receipt is replayable");
    rc.set("lr", Json::number(0.01));
    check(receipt_problems(rc).size() == 1, "lr 10x is not");
    Json rc2;
    orch::json_parse("{\"steps\": 400}", rc2);
    check(receipt_problems(rc2).size() > 5, "a custom receipt is not");
    /* 5. results */
    const char *res_text =
        "{\"format\": \"inkaudit_result_v1\", \"request\": \"x\", \"engine\": \"tracin\", \"run\": \"r07\", \"scroll\": \"P\", "
        "\"model\": \"m\", \"units\": \"probability\", \"engine_note\": \"n\", \"replay\": {\"weights_rel_diff_vs_run\": 0.001, "
        "\"head_rollback_closure_rel_err\": 0.002}, \"queries\": [{\"qid\": \"m1\", \"region\": \"LINE_a\", \"kind\": \"fp\", "
        "\"px\": 812, \"map_value\": 0.83, \"base_value\": 0.78, \"tuned_value\": 0.84, \"explained\": 0.058, \"residual\": 0.002, "
        "\"totals\": {\"strokes_toward_error\": 0.051, \"strokes_against_error\": -0.009, \"anchor\": 0.004, \"weight_decay\": -0.0003}, "
        "\"toward_error\": [{\"rank\": 1, \"region\": \"LINE_a\", \"index\": 123, \"t\": \"T\", \"cls\": \"notink\", \"overlay\": \"@base\", "
        "\"px\": 6, \"bbox\": [5, 10, 9, 12], \"score\": 0.0123, \"parts\": {\"painted\": 0.0101, \"ring\": 0.0022}, "
        "\"runs\": [[5, 10], [7, 10], [6, 11], [8, 11]]}], \"against_error\": []}]}";
    EngineResult er;
    check(parse_result(res_text, er, err) && er.engine == "tracin" && er.queries.size() == 1 && er.queries[0].toward.size() == 1 &&
          er.queries[0].toward[0].index == 123 && er.queries[0].toward[0].runs.size() == 2 && er.queries[0].toward[0].has_bbox &&
          er.queries[0].toward[0].bbox.x1 == 9 && std::fabs(er.queries[0].residual - 0.002) < 1e-12 && er.queries[0].has_residual &&
          std::fabs(er.weights_rel_diff - 0.001) < 1e-12, "result parse");
    check(!parse_result("{\"format\": \"other\"}", er, err), "a foreign result refused");
    Status st;
    check(parse_status("{\"request\": \"x\", \"state\": \"running\", \"stage\": \"s\", \"progress\": 0.4, \"engines_done\": [\"lastlayer\"], \"job\": 412}", st, err) &&
          st.state == "running" && st.engines_done.size() == 1 && st.job == "412" && std::fabs(st.progress - 0.4) < 1e-12, "status parse");
    /* 6. runs listing */
    std::string fdir = join_path(join_path(ws, "finetune"), "r07");
    ann::make_dirs(join_path(join_path(fdir, "PHerc0211"), "fold_all"));
    ann::write_atomic(join_path(join_path(join_path(fdir, "PHerc0211"), "fold_all"), "model.pth"), "x");
    ann::write_atomic(join_path(join_path(join_path(fdir, "PHerc0211"), "fold_all"), "receipt.json"),
                      "{\"windows\": [], \"steps\": 400, \"batch\": 16, \"lr\": 0.001, \"momentum\": 0.9, \"weight_decay\": 3e-05, "
                      "\"warmup\": 40, \"clip\": 1.0, \"label_smoothing\": 0.5, \"seed\": 42, \"recipe\": \"anchored\", \"anchor_weight\": 1.0}");
    ann::write_atomic(join_path(fdir, "labels.json"), "{}");
    ann::write_atomic(join_path(fdir, "status.json"), "{\"started_utc\": \"2026-10-08T06:19:21+00:00\"}");
    ann::write_atomic(join_path(fdir, "recipe.json"), "{\"recipe\": \"anchored\", \"round\": \"XI ALL\"}");
    std::string f2 = join_path(join_path(ws, "finetune"), "r10");
    ann::make_dirs(join_path(join_path(f2, "PHerc0211"), "fold_all"));
    ann::write_atomic(join_path(join_path(join_path(f2, "PHerc0211"), "fold_all"), "model.pth"), "x");
    ann::write_atomic(join_path(join_path(join_path(f2, "PHerc0211"), "fold_all"), "receipt.json"), "{\"steps\": 2000}");
    std::string rdir = join_path(join_path(ws, "regions"), "LINE_a");
    ann::make_dirs(join_path(rdir, "ft_maps"));
    ann::write_atomic(run_map_path(rdir, "LINE_a", "r07"), "x");
    /* an audit run (leave-one-out, W/audit/runs): listed with its own folder, flagged */
    std::string arun = join_path(join_path(join_path(ws, "audit"), "runs"), "r07x5");
    ann::make_dirs(join_path(join_path(arun, "PHerc0211"), "fold_all"));
    ann::write_atomic(join_path(join_path(join_path(arun, "PHerc0211"), "fold_all"), "model.pth"), "x");
    ann::write_atomic(join_path(join_path(join_path(arun, "PHerc0211"), "fold_all"), "receipt.json"), "{\"steps\": 400}");
    ann::write_atomic(join_path(arun, "labels.json"), "{}");
    ann::write_atomic(join_path(arun, "recipe.json"), "{\"recipe\": \"anchored\", \"round\": \"XI ALL minus EX1\"}");
    ann::write_atomic(run_map_path(rdir, "LINE_a", "r07x5"), "x");
    auto rla = list_runs(ws, {"LINE_a"}, {{"LINE_a", rdir}}, join_path(ws, "audit"));
    const RunInfo *ar = nullptr;
    for (const RunInfo &x : rla) if (x.name == "r07x5") ar = &x;
    check(ar && ar->audit_run && ar->dir == arun && ar->note == "XI ALL minus EX1" && ar->regions_with_map.size() == 1 &&
          snapshot_edits_path(ws, "r07x5", "LINE_a") == join_path(join_path(arun, "labels_snapshot"), "LINE_a_edits.jsonl") &&
          snapshot_edits_path(ws, "r07", "LINE_a").find("finetune") != std::string::npos,
          "an audit run is listed with its own folder");
    auto rl = list_runs(ws, {"LINE_a", "LINE_b"}, {{"LINE_a", rdir}, {"LINE_b", join_path(join_path(ws, "regions"), "LINE_b")}});
    check(rl.size() == 2 && rl[0].name == "r10" && !rl[0].replayable && rl[1].name == "r07" && rl[1].replayable &&
          rl[1].regions_with_map.size() == 1 && rl[1].regions_with_map[0] == "LINE_a" && rl[1].note == "XI ALL" &&
          rl[1].started.compare(0, 10, "2026-10-08") == 0, "runs listing (newest first, replayability, maps)");
    /* 7. exemplars */
    std::string ex = join_path(join_path(ws, "exemplars"), "EX1");
    ann::make_dirs(ex);
    ann::write_atomic(join_path(ex, "region.json"), "{\"name\": \"EX1\", \"width\": 300, \"height\": 200, \"scroll\": \"PHerc0211\", "
                                                   "\"note\": \"n\", \"labels_from\": {\"region\": \"LINE_a\", \"dx\": 17, \"dy\": 3}}");
    std::string eerr;
    auto exs = load_exemplars(ws, eerr);
    check(exs.size() == 1 && exs[0].region.name == "EX1" && exs[0].region.width == 300 && exs[0].from_region == "LINE_a" &&
          exs[0].dx == 17 && exs[0].dy == 3 && exs[0].region.dir == ex, "exemplar pack parsed");
    /* 8. closing the tool cancels its unfinished jobs (and orphans only when no other window is open) */
    std::vector<OrchJobRef> jl = {{1, "queued", "inkaudit: explain a20261008T225414Z_acc8 (r25, 7 marks)"},
                                  {2, "running", "inkaudit: explain a20261008T230000Z_beef (r25, 1 mark)"},
                                  {3, "succeeded", "inkaudit: explain a20261008T231000Z_0001 (r25, 1 mark)"},
                                  {4, "interrupted", "inkaudit: explain a20261008T232000Z_0002 (r25, 2 marks)"},
                                  {5, "cancelled", "inkaudit: explain a20261008T233000Z_0003 (r25, 2 marks)"}};
    check(jobs_to_cancel(jl, {2}, false) == std::vector<int64_t>{2}, "close: only my job while another window is open");
    check(jobs_to_cancel(jl, {2}, true) == std::vector<int64_t>({1, 2, 4}), "close: mine and the orphans, never finished jobs");
    check(jobs_to_cancel(jl, {3}, false).empty(), "close: a finished job of mine is left alone");
    check(request_of_job_name(jl[0].name) == "a20261008T225414Z_acc8" && request_of_job_name("other: x").empty() &&
          request_of_job_name("inkaudit: explain ") .empty(), "close: request id from the job name");
    Status cst;
    std::string cerr;
    check(parse_status(cancelled_status_json("a20261008T225414Z_acc8", 336, "cancelled: the audit tool closed"), cst, cerr) &&
          cst.state == "cancelled" && cst.job == "336" && cst.message == "cancelled: the audit tool closed", "close: cancelled status");
    /* A held log, a region/run switch, then shutdown: neither cross-file writes nor lost marks. */
    std::string pa = marks_path(ws, "held_run", "A"), pb = marks_path(ws, "other_run", "B");
    ann::make_dirs(pa.substr(0, pa.find_last_of("\\/")));
#ifdef _WIN32
    HANDLE held = CreateFileW(ann::widen(pa).c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    check(held != INVALID_HANDLE_VALUE, "hold a mark log");
#else
    /* POSIX opens are never exclusive: a folder where the log goes refuses every append, root's too */
    bool held = ::mkdir(pa.c_str(), 0777) == 0;
    check(held, "hold a mark log");
#endif
    {
        MarkStore pending;
        Mark ma = a, mb = b;
        ma.id = "held_a"; ma.run = "held_run"; ma.region = "A";
        mb.id = "other_b"; mb.run = "other_run"; mb.region = "B";
        pending.adopt(ws, ma.run, ma.region, {});
        pending.add(ma);
        pending.wait_writes();
        check(!pending.take_write_error().empty(), "a held log reports the pending write");
        pending.adopt(ws, mb.run, mb.region, {});
        pending.add(mb);
        pending.wait_writes();
    }
#ifdef _WIN32
    if (held != INVALID_HANDLE_VALUE) CloseHandle(held);
#else
    if (held) { ::rmdir(pa.c_str()); ann::write_atomic(pa, ""); }    /* released: the empty log a closed handle leaves */
#endif
    std::vector<Mark> recovered;
    check(read_marks(pa, "held_run", "A", recovered, err) && recovered.size() == 1 && recovered[0].id == "held_a",
          "shutdown preserves the held file's mark in its own recovery journal");
    check(read_marks(pb, "other_run", "B", recovered, err) && recovered.size() == 1 && recovered[0].id == "other_b",
          "a later run's file never receives another file's pending marks");
    Mark suffix = a;
    check(marks_replay(mark_add_line(suffix) + mark_add_line(suffix), suffix.run, suffix.region, recovered, err) && recovered.size() == 1,
          "pending suffix recovery is idempotent");
    check(!marks_replay(mark_add_line(suffix), "wrong_run", suffix.region, recovered, err), "foreign mark provenance refused");
    Json verified;
    orch::json_parse(res_text, verified);
    verified.set("attribution_version", Json::number(2));
    Json v = Json::object();
    v.set("state", Json::string("verified")); v.set("inputs_verified", Json::boolean(true));
    v.set("map_error", Json::number(0.001)); v.set("replay_error", Json::number(0.002));
    v.set("conservation_error", Json::number(0.0001)); v.set("conservation_error_tolerance", Json::number(0.0005));
    Json qs = *verified.get("queries");
    qs.a[0].set("validation", v); verified.set("queries", qs);
    check(parse_result(verified.dump(), er, err) && er.queries[0].verified && er.queries[0].map_error == 0.001 &&
          er.queries[0].conservation_error == 0.0001, "verification diagnostics parsed");
    check(parse_result(res_text, er, err) && !er.queries[0].verified, "old results are unverified");
    std::vector<LooResult> loo;
    check(parse_loo("{\"format\":\"inkaudit_loo_v1\",\"checks\":[{\"qid\":\"q\",\"region\":\"A\",\"index\":2,"
                    "\"engine\":\"tracin\",\"state\":\"done\",\"before\":0.8,\"after\":0.6,\"actual\":-0.2,\"predicted\":-0.1}]}", loo, err) &&
          loo.size() == 1 && loo[0].actual == -0.2 && loo[0].predicted == -0.1, "measured vs predicted removal parsed");
    std::fprintf(stderr, "  ia_audit selftest: %s\n", f ? "FAIL" : "ok");
    return f;
}

}  // namespace ia
