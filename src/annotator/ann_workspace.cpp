#include "ann_workspace.h"

#include "ann_io.h"
#include "ann_platform.h"
#include "../orchestrator/orch_json.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace ann {

using orch::Json;

const Region *Workspace::find(const std::string &name) const
{
    for (const Region &r : regions) if (r.name == name) return &r;
    return nullptr;
}

std::vector<std::string> Workspace::scrolls() const
{
    std::vector<std::string> out;
    for (const Region &r : regions) if (std::find(out.begin(), out.end(), r.scroll) == out.end()) out.push_back(r.scroll);
    return out;
}

std::vector<std::string> Workspace::source_scrolls() const
{
    std::vector<std::string> out;
    for (const Region &r : regions) {
        const std::string &name = r.display_scroll();
        if (std::find(out.begin(), out.end(), name) == out.end()) out.push_back(name);
    }
    return out;
}

static std::vector<Box> read_boxes(const Json *v)
{
    std::vector<Box> out;
    if (!v || v->type != Json::Array) return out;
    for (const Json &r : v->a) {
        if (r.type != Json::Array || r.a.size() != 4) continue;
        Box b;
        b.x0 = (int)r.a[0].n; b.y0 = (int)r.a[1].n; b.x1 = (int)r.a[2].n; b.y1 = (int)r.a[3].n;
        if (b.x1 > b.x0 && b.y1 > b.y0) out.push_back(b);
    }
    return out;
}

bool workspace_load(const std::string &dir, Workspace &ws, std::string &err)
{
    ws = Workspace();
    std::string path = join_path(dir, "workspace.json"), text;
    if (!file_stamp(path, ws.stamp, ws.size) || !read_file(path, text)) { err = "no workspace.json in " + dir; return false; }
    Json j;
    size_t at = 0;
    if (const char *e = orch::json_parse(text, j, &at)) { err = path + ": " + e + " at byte " + std::to_string(at); return false; }
    ws.dir = dir;
    ws.title = j.str("title");
    ws.hint = j.str("hint");
    ws.surface_note = j.str("surface_note");
    ws.base_model_label = j.str("base_model_label");
    if (const Json *ft = j.get("finetune")) {
        ws.ft_script = ft->str("script");
        if (const Json *args = ft->get("args")) for (const Json &a : args->a) if (a.type == Json::String) ws.ft_args.push_back(a.s);
    }
    const Json *regions = j.get("regions");
    if (!regions || regions->type != Json::Array) { err = path + ": no regions"; return false; }
    for (const Json &r : regions->a) {
        Region g;
        g.name = r.str("name");
        std::string d = r.str("dir");
#ifdef _WIN32
        g.dir = d.size() > 1 && (d[1] == ':' || d[0] == '\\' || d[0] == '/') ? d : join_path(dir, d);
        std::replace(g.dir.begin(), g.dir.end(), '/', '\\');
#else
        g.dir = local_path(d, "", dir);                   /* written elsewhere: the same folder here (ann_platform.h) */
#endif
        g.width = (int)r.i64("width");
        g.height = (int)r.i64("height");
        g.depth = (int)r.i64("depth", 21);
        g.centre = (int)r.i64("centre", g.depth / 2);
        g.scroll = r.str("scroll");
        g.note = r.str("note");
        g.sheet = r.str("sheet");
        g.box = r.str("box");
        g.scroll_group = r.str("scroll_group");
        if (g.scroll_group.empty()) if (const Json *groups = j.get("scroll_groups"); groups && groups->type == Json::Array) {
            for (const Json &group : groups->a) {
                if (group.str("scroll") != g.scroll || group.str("name").empty()) continue;
                const Json *boxes = group.get("boxes"), *prefixes = group.get("region_prefixes");
                bool restricted = (boxes && !boxes->a.empty()) || (prefixes && !prefixes->a.empty());
                bool match = !restricted;
                if (boxes) for (const Json &box : boxes->a) if (box.s == g.box) match = true;
                if (prefixes) for (const Json &prefix : prefixes->a)
                    if (!prefix.s.empty() && g.name.compare(0, prefix.s.size(), prefix.s) == 0) match = true;
                if (match) g.scroll_group = group.str("name");
            }
        }
        g.line = (int)r.i64("line", -1);
        g.comparison = r.str("comparison");
        if (const Json *pb = r.get("page_box"); pb && pb->type == Json::Array && pb->a.size() == 4 &&
            pb->a[0].type == Json::Number && pb->a[1].type == Json::Number) {
            g.has_page = true;
            g.page_x = (long long)std::llround(pb->a[0].n);
            g.page_y = (long long)std::llround(pb->a[1].n);
        }
        g.pipeline_source = r.str("source_line");
        if (const Json *v=r.get("pipeline_preview")) {
            g.pipeline_readonly=v->flag("readonly",true);g.pipeline_kind=v->str("kind");g.pipeline_source=v->str("source");
        }
        if (const Json *v = r.get("exploration"); v && v->type == Json::Object) {
            g.exploration_id = v->str("id");
            g.exploration_revision = (int)v->i64("revision");
            g.exploration_draft = v->flag("draft", true);
        }
        if (const Json *v = r.get("view"); v && v->type == Json::Object) {
            g.rotate = (int)v->i64("rotate", 0) == 180 ? 180 : 0;
            g.view_note = v->str("note");
            if (const Json *ps = v->get("pieces"))
                for (const Json &p : ps->a) {
                    const Json *rect = p.get("rect");
                    std::string t = p.str("t");
                    if (!rect || rect->a.size() != 4) continue;
                    Turn tn;
                    tn.x0 = (int)rect->a[0].n; tn.y0 = (int)rect->a[1].n; tn.x1 = (int)rect->a[2].n; tn.y1 = (int)rect->a[3].n;
                    tn.t = t == "flip_lr" ? TURN_FLIP_LR : t == "flip_ud" ? TURN_FLIP_UD : t == "rot180" ? TURN_ROT180 : TURN_NONE;
                    tn.piece = (int)p.i64("piece", -1);
                    if (tn.t != TURN_NONE && tn.x0 >= 0 && tn.y0 >= 0 && tn.x1 <= g.width && tn.y1 <= g.height && tn.x1 > tn.x0 && tn.y1 > tn.y0)
                        g.turns.push_back(tn);
                }
        }
        if (const Json *v = r.get("preview"); v && v->type == Json::Object) {    /* closeup_splice.py's preview */
            g.preview_id = v->str("id");
            g.preview_line = v->str("line");
            if (const Json *b = v->get("rect"); b && b->a.size() == 4)
                g.preview_rect = Box{(int)b->a[0].n, (int)b->a[1].n, (int)b->a[2].n, (int)b->a[3].n};
        }
        if (const Json *v = r.get("verify"); v && v->type == Json::Object) { g.verify_name = v->str("name"); g.verify = read_boxes(v->get("rects")); }
        if (const Json *v = r.get("no_train"); v && v->type == Json::Object) { g.no_train_name = v->str("name"); g.no_train = read_boxes(v->get("rects")); }
        if (!g.name.empty() && g.width > 0 && g.height > 0) ws.regions.push_back(g);
    }
    return true;
}

bool workspace_changed(const Workspace &ws)
{
    uint64_t mt = 0, sz = 0;
    if (!file_stamp(join_path(ws.dir, "workspace.json"), mt, sz)) return false;     /* mid-rewrite: wait */
    return mt != ws.stamp || sz != ws.size;
}

std::vector<MapItem> region_maps(const Region &r)
{
    std::vector<MapItem> out;
    std::string maps = join_path(r.dir, "maps"), ft = join_path(r.dir, "ft_maps"), text;
    Json cat;
    if (read_file(join_path(maps, "catalog.json"), text) && !orch::json_parse(text, cat) && cat.type == Json::Array) {
        for (const Json &c : cat.a) {
            std::string file = c.str("file");
            if (file.empty() || !file_exists(join_path(maps, file))) continue;
            MapItem m;
            m.id = "map:" + file_stem(file);
            m.path = join_path(maps, file);
            m.group = c.str("group", "maps");
            m.label = c.str("label", file_stem(file));
            std::string lower = file;
            std::transform(lower.begin(), lower.end(), lower.begin(), [](char ch) { return (char)std::tolower((unsigned char)ch); });
            m.scale = c.str("scale", lower.find("hecate") != std::string::npos ? "prob" : "ink9um");
            out.push_back(m);
        }
    }
    for (const std::string &f : list_dir(ft, "*.tif")) {
        MapItem m;
        m.id = "ft:" + file_stem(f);
        m.path = join_path(ft, f);
        m.group = "fine-tune (follows the depth)";
        std::string stem = file_stem(f);
        m.label = stem.size() > r.name.size() + 1 && stem.compare(0, r.name.size() + 1, r.name + "_") == 0 ? stem.substr(r.name.size() + 1) : stem;
        m.scale = "ink9um";
        out.push_back(m);
    }
    return out;
}

static uint64_t dir_stamp(const std::string &path)
{
#ifdef _WIN32
    WIN32_FILE_ATTRIBUTE_DATA d;
    if (!GetFileAttributesExW(widen(path).c_str(), GetFileExInfoStandard, &d)) return 0;
    return ((uint64_t)d.ftLastWriteTime.dwHighDateTime << 32) | d.ftLastWriteTime.dwLowDateTime;
#else
    uint64_t mt = 0, sz = 0;                              /* stat answers for a folder too */
    return file_stamp(path, mt, sz) ? mt : 0;
#endif
}

uint64_t region_maps_stamp(const Region &r)
{
    uint64_t mt = 0, sz = 0;
    file_stamp(join_path(join_path(r.dir, "maps"), "catalog.json"), mt, sz);
    return mt * 31 + sz * 17 + dir_stamp(join_path(r.dir, "ft_maps")) * 7 + dir_stamp(join_path(r.dir, "maps"));
}

void turn_point(const std::vector<Turn> &turns, int &x, int &y)
{
    int x0 = x, y0 = y;
    for (const Turn &t : turns) {
        if (x0 < t.x0 || x0 >= t.x1 || y0 < t.y0 || y0 >= t.y1) continue;
        if (t.t == TURN_FLIP_LR || t.t == TURN_ROT180) x = t.x0 + t.x1 - 1 - x0;
        if (t.t == TURN_FLIP_UD || t.t == TURN_ROT180) y = t.y0 + t.y1 - 1 - y0;
    }
}

static bool root_has_workspace(const std::string &root)
{
    std::string dir, err;
    return workspace_dir_from_config(root, dir, err) && file_exists(join_path(dir, "workspace.json"));
}

std::string find_repo_root()
{
    /* the first folder above the executable whose config names a workspace that exists (a build inside a git
     * worktree finds the worktree's config first, whose workspace lives only in the main checkout) */
    std::string dir = exe_path(), first;
    for (int up = 0; up < 10; up++) {
        size_t slash = dir.find_last_of("\\/");
        if (slash == std::string::npos) break;
        dir = dir.substr(0, slash);
        if (!file_exists(join_path(dir, "configs\\ink\\readerv2_annotate.json"))) continue;
        if (root_has_workspace(dir)) return dir;
        if (first.empty()) first = dir;
    }
    const char *root = std::getenv("VESUVIUS_ROOT");
    if (root && *root) return root;
    return first.empty() ? "." : first;
}

std::string annotate_config_path(const std::string &root)
{
    const char *env = std::getenv("RV2A_CONFIG");
    if (env && *env) return env;
    std::string local = join_path(root, "configs\\ink\\readerv2_annotate.local.json");
    return file_exists(local) ? local : join_path(root, "configs\\ink\\readerv2_annotate.json");
}

bool workspace_dir_from_config(const std::string &root, std::string &dir, std::string &err)
{
    std::string path = annotate_config_path(root), text;
    Json j;
    if (!read_file(path, text) || orch::json_parse(text, j)) { err = "cannot read " + path; return false; }
    std::string w = j.str("workspace");
    if (w.empty()) { err = path + ": no \"workspace\""; return false; }
#ifdef _WIN32
    std::replace(w.begin(), w.end(), '/', '\\');
    dir = w.size() > 1 && w[1] == ':' ? w : join_path(root, w);
#else
    dir = local_path(w, root, root);
#endif
    return true;
}

std::string region_base_model(const std::string &root, const std::string &region_dir)
{
    std::string text;
    Json info;
    if (!read_file(join_path(region_dir, "region.json"), text) || orch::json_parse(text, info)) return "";
    const Json *checks = info.get("checks");
    std::string sha = checks ? checks->str("base_sha256") : std::string();
    if (sha.empty()) return "";
    Json cfg;
    if (read_file(annotate_config_path(root), text) && !orch::json_parse(text, cfg)) {
        const Json *m = cfg.get("model");
        if (m && m->str("sha256") == sha) return m->str("label", "the configured base");
        if (const Json *by = cfg.get("model_by_scroll")) {
            for (const auto &kv : by->o) {
                if (kv.second.str("sha256") == sha) return kv.second.str("label", kv.first + "'s base");
            }
        }
    }
    Json reg;
    if (read_file(join_path(root, "configs\\ink\\region_ink_all_models.json"), text) && !orch::json_parse(text, reg)) {
        if (const Json *ms = reg.get("models")) {
            for (const Json &m : ms->a) {
                if (m.str("sha256") == sha) return m.str("id", "a registered model");
            }
        }
    }
    return "unknown checkpoint " + sha.substr(0, 8);
}

std::string base_model_short(const std::string &model)
{
    size_t p = model.find(" (");
    return p == std::string::npos ? model : model.substr(0, p);
}

int workspace_selftest(const std::string &scratch)
{
    int fails = 0;
    std::string dir = join_path(scratch, "ws_test");
    make_dirs(join_path(dir, "regions\\R1\\maps"));
    make_dirs(join_path(dir, "regions\\R1\\ft_maps"));
    write_atomic(join_path(dir, "workspace.json"),
                 "{\"title\": \"t\", \"finetune\": {\"script\": \"scripts/ink/readerv2_annotate.py\", \"args\": [\"run\"]},"
                 " \"regions\": [{\"name\": \"R1\", \"dir\": \"regions/R1\", \"width\": 100, \"height\": 50, \"depth\": 21,"
                 " \"centre\": 10, \"scroll\": \"S\", \"view\": {\"rotate\": 180, \"pieces\": [{\"piece\": 3, \"rect\": [10, 0, 20, 50],"
                 " \"t\": \"flip_ud\"}, {\"piece\": 4, \"rect\": [30, 10, 40, 20], \"t\": \"rot180\"}]},"
                 " \"no_train\": {\"name\": \"nt\", \"rects\": [[1, 2, 3, 4]]}, \"page_box\": [20879, 348854, 100, 50],"
                 " \"preview\": {\"id\": \"cuT\", \"line\": \"L1\", \"rect\": [1, 2, 30, 40]}}]}");
    write_atomic(join_path(dir, "regions\\R1\\maps\\catalog.json"),
                 "[{\"id\": \"a\", \"file\": \"R1_a.tif\", \"group\": \"g\", \"label\": \"A\", \"scale\": \"ink9um\"},"
                 " {\"id\": \"b\", \"file\": \"R1_missing.tif\", \"group\": \"g\", \"label\": \"B\"}]");
    write_atomic(join_path(dir, "regions\\R1\\maps\\R1_a.tif"), "x");
    write_atomic(join_path(dir, "regions\\R1\\ft_maps\\R1_k+00_base_readerv2bq.tif"), "x");
    Workspace ws;
    std::string err;
    fails += !workspace_load(dir, ws, err) || ws.regions.size() != 1 || ws.ft_args.size() != 1 || ws.ft_args[0] != "run";
    if (!fails) {
        const Region &r = ws.regions[0];
        fails += r.rotate != 180 || r.turns.size() != 2 || r.turns[0].t != TURN_FLIP_UD || r.no_train.size() != 1 || r.depth != 21;
        fails += r.preview_id != "cuT" || r.preview_line != "L1" || r.preview_rect.x0 != 1 || r.preview_rect.y1 != 40;   /* closeup_splice.py */
        fails += !r.has_page || r.page_x != 20879 || r.page_y != 348854;   /* the page origin (close-up | snapped pairs) */
        int x = 12, y = 5;
        turn_point(r.turns, x, y);
        fails += x != 12 || y != 44;                      /* flip_ud in [0, 50) */
        turn_point(r.turns, x, y);
        fails += x != 12 || y != 5;                       /* an involution */
        x = 31; y = 11;
        turn_point(r.turns, x, y);
        fails += x != 38 || y != 18;                      /* rot180 */
        auto maps = region_maps(r);
        fails += maps.size() != 2 || maps[0].id != "map:R1_a" || maps[1].id != "ft:R1_k+00_base_readerv2bq" ||
                 maps[1].label != "k+00_base_readerv2bq";
        fails += workspace_changed(ws);
        sleep_ms(20);
        write_atomic(join_path(dir, "workspace.json"), "{\"regions\": []}");
        fails += !workspace_changed(ws);
    }
    {   /* independent browsing slabs retain one physical/model scroll */
        write_atomic(join_path(dir, "workspace.json"),
            "{\"scroll_groups\":[{\"scroll\":\"S\",\"name\":\"S slab 1\"},"
            "{\"scroll\":\"S\",\"name\":\"S slab 2\",\"boxes\":[\"B2\"]}],"
            "\"regions\":[{\"name\":\"A\",\"dir\":\"regions/R1\",\"width\":80,\"height\":40,\"scroll\":\"S\",\"box\":\"B1\"},"
            "{\"name\":\"B\",\"dir\":\"regions/R1\",\"width\":80,\"height\":40,\"scroll\":\"S\",\"box\":\"B2\"},"
            "{\"name\":\"C\",\"dir\":\"regions/R1\",\"width\":80,\"height\":40,\"scroll\":\"T\"}]}");
        fails += !workspace_load(dir, ws, err);
        fails += ws.scrolls() != std::vector<std::string>({"S", "T"});
        fails += ws.source_scrolls() != std::vector<std::string>({"S slab 1", "S slab 2", "T"});
        fails += !ws.find("B") || ws.find("B")->scroll != "S";
    }
    {   /* the base model a line was read with: named by the config's label or the ink registry's id, never guessed */
        std::string root = join_path(scratch, "base_root"), rd = join_path(scratch, "base_region");
        make_dirs(join_path(root, "configs\\ink"));
        make_dirs(rd);
        write_atomic(join_path(root, "configs\\ink\\readerv2_annotate.json"),
                     "{\"model\": {\"sha256\": \"aaa\", \"label\": \"TM3 (G12k, turn-masked both sides)\"},"
                     " \"model_by_scroll\": {\"PHercS\": {\"sha256\": \"sss\", \"label\": \"S-only (x)\"}}}");
        write_atomic(join_path(root, "configs\\ink\\region_ink_all_models.json"),
                     "{\"models\": [{\"id\": \"G12k\", \"sha256\": \"bbb\"}]}");
        const char *cases[][2] = {{"aaa", "TM3 (G12k, turn-masked both sides)"}, {"sss", "S-only (x)"}, {"bbb", "G12k"},
                                  {"cccccccccc", "unknown checkpoint cccccccc"}};
        for (const auto &c : cases) {
            write_atomic(join_path(rd, "region.json"), std::string("{\"checks\": {\"base_sha256\": \"") + c[0] + "\"}}");
            fails += region_base_model(root, rd) != c[1];
        }
        write_atomic(join_path(rd, "region.json"), "{\"checks\": {}}");
        fails += !region_base_model(root, rd).empty();                       /* no base map recorded */
        fails += !region_base_model(root, join_path(scratch, "no_such_region")).empty();
        fails += base_model_short("TM3 (G12k, turn-masked both sides)") != "TM3" || base_model_short("G12k") != "G12k";
    }
    {   /* this machine's config (2026-10-13, the toolchain port): RV2A_CONFIG, else the .local.json, else the tracked */
        std::string root = join_path(scratch, "config_root"), d, e;
        make_dirs(join_path(root, "configs\\ink"));
        write_atomic(join_path(root, "configs\\ink\\readerv2_annotate.json"), "{\"workspace\": \"output/ws_tracked\"}");
        const char *saved = std::getenv("RV2A_CONFIG");
        std::string keep = saved ? saved : "";
#ifdef _WIN32
        _putenv_s("RV2A_CONFIG", "");
#else
        unsetenv("RV2A_CONFIG");
#endif
        fails += !workspace_dir_from_config(root, d, e) || d != join_path(root, "output\\ws_tracked");
        write_atomic(join_path(root, "configs\\ink\\readerv2_annotate.local.json"), "{\"workspace\": \"output/ws_local\"}");
        fails += !workspace_dir_from_config(root, d, e) || d != join_path(root, "output\\ws_local");
        std::string other = join_path(scratch, "elsewhere.json");
        write_atomic(other, "{\"workspace\": \"output/ws_env\"}");
#ifdef _WIN32
        _putenv_s("RV2A_CONFIG", other.c_str());
#else
        setenv("RV2A_CONFIG", other.c_str(), 1);
#endif
        fails += annotate_config_path(root) != other || !workspace_dir_from_config(root, d, e) ||
                 d != join_path(root, "output\\ws_env");
#ifdef _WIN32
        _putenv_s("RV2A_CONFIG", keep.c_str());
#else
        if (saved) setenv("RV2A_CONFIG", keep.c_str(), 1); else unsetenv("RV2A_CONFIG");
#endif
    }
    std::fprintf(stderr, "  ann_workspace selftest: %s %s\n", fails ? "FAIL" : "ok", err.c_str());
    return fails;
}

}  // namespace ann
