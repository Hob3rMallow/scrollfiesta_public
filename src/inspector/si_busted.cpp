#include "si_busted.h"

#include "../annotator/ann_io.h"
#include "../orchestrator/orch_json.h"

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>

namespace si {

const char *const kBustedCategories[] = {
    "mask cuts our own sheet",          /* TM3R loses our recto / verso */
    "mask keeps another turn",          /* a neighbouring turn's papyrus inside TM3R's view */
    "mesh off the papyrus",
    "mesh jumps between turns",
    "mesh missing (pred present)",
    "pred missing (papyrus visible)",
    "pred merges turns",
    "normal reversed (inward points out)",
    "umbilicus / axis off",
    "render does not match the CT",
    "other",
};
const int kBustedCategoryCount = (int)(sizeof kBustedCategories / sizeof kBustedCategories[0]);

std::string busted_next_id(const std::string &jsonl)
{
    int best = 0;
    for (const BustedListItem &b : busted_list(jsonl))
        if (b.id.size() > 1 && b.id[0] == 'B') best = std::max(best, std::atoi(b.id.c_str() + 1));
    char buf[16];
    std::snprintf(buf, sizeof buf, "B%04d", best + 1);
    return buf;
}

static std::string fmt(const char *f, ...)
{
    char buf[2048];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(buf, sizeof buf, f, ap);
    va_end(ap);
    return buf;
}

static std::string fwd(std::string p)
{
    std::replace(p.begin(), p.end(), '\\', '/');
    return p;
}

static std::string rel_or_abs(const Dataset &ds, const std::string &p)
{
    std::string a = fwd(p), r = fwd(ds.root) + "/";
    if (a.size() > r.size() && _strnicmp(a.c_str(), r.c_str(), r.size()) == 0) return a.substr(r.size());
    return a;
}

static std::string cube_name(const Dataset &ds, int z, double y, double x)
{
    const int cz = ds.bz0 + (int)std::floor((z - ds.bz0) / 128.0) * 128;
    const int cy = ds.by0 + (int)std::floor((y - ds.by0) / 128.0) * 128;
    const int cx = ds.bx0 + (int)std::floor((x - ds.bx0) / 128.0) * 128;
    return fmt("z%05d_y%05d_x%05d.tif", cz, cy, cx);
}

std::string busted_header(const Dataset &ds)
{
    return fmt("# Busted areas: %s (spiral umbilicus inspector)\n\n"
               "One entry per area flagged in spiral_inspector.exe (key B), newest last; entries are never rewritten. Each says "
               "where the area is in every frame we use (3-D L0 voxels z, y, x; the umbilicus; the sheet pixel, export block and "
               "piece; the annotator line and strip page), what the mesh and TM3R's own-turn mask do there, and the files to open. "
               "The machine-readable copy is the .jsonl beside this file; screenshots are in busted/.\n\n"
               "Conventions: layer k of a TM3R stack sits at P + (k - %d) n, n the render's inward normal (vc_render_tifxyz: "
               "-normalize(dP/du x dP/dv)), k = 0 outermost; a slice z shows the CT plane z and the mesh cut at z + 0.01 (z + 0.5 "
               "on a cube face z0 + 128 k, which no assembled chart reaches). "
               "Scroll %s, sheet %s, dataset `%s`.\n\n",
               ds.id.c_str(), ds.layers_centre, ds.scroll.c_str(), ds.sheet.c_str(), rel_or_abs(ds, ds.path).c_str());
}

static std::string mask_line(const BustedEntry &e)
{
    std::string s;
    for (int k = 0; k < e.depth; k++) s += (e.mask.other >> k & 1u) ? 'x' : (k == e.kc ? '|' : '.');
    return s;
}

static std::string side_text(const TurnSide &s, bool inner, const TurnColumn &c, int kc, const TurnParams &p)
{
    const bool capped = (inner && (p.MODE == TM_CAP || p.MODE == TM_CAP2)) || (!inner && p.MODE == TM_CAP2);
    std::string t;
    if (s.window) t += fmt("deepest gap %.0f grey at k=%d (%+d)", (double)s.depth, s.trough, s.trough - kc);
    else t += "no layer to search";
    if (capped) {
        if (s.gap) t += fmt(" >= %.0f: cut beyond the gap", (double)p.MIN_GAP);
        else t += fmt(" < %.0f: the cap at crest %c %d", (double)p.MIN_GAP, inner ? '+' : '-', inner ? p.CAP_IN : p.CAP_OUT);
    } else t += s.gap ? " (gap + rise rule held)" : " (rise rule did not hold)";
    if (s.cut >= 0) t += inner ? fmt(" -> masked k >= %d (%+d)", s.cut, s.cut - kc) : fmt(" -> masked k <= %d (%+d)", s.cut, s.cut - kc);
    else t += " -> nothing masked";
    (void)c;
    return t;
}

std::string busted_markdown(const BustedEntry &e, const Dataset &ds, const TurnParams &tp)
{
    std::string m;
    m += fmt("## %s · %s · %s\n\n", e.id.c_str(), e.utc.c_str(), e.category.c_str());
    std::string reason = e.reason.empty() ? "(no reason given)" : e.reason;
    for (size_t at = 0; at <= reason.size();) {                /* the reason as a quote, line by line */
        size_t nl = reason.find('\n', at);
        if (nl == std::string::npos) nl = reason.size();
        m += "> " + reason.substr(at, nl - at) + "\n";
        at = nl + 1;
    }
    m += "\n";
    m += fmt("- **Where (3-D, L0 voxels, z y x):** cursor (%d, %.1f, %.1f)", e.z, e.cur_y, e.cur_x);
    if (e.on_mesh) m += fmt("; mesh point (%.2f, %.2f, %.2f), %.1f vox from the cursor", e.mz, e.my, e.mx, e.mdist);
    m += fmt("; CT %u", (unsigned)e.ct_value);
    if (e.pred_fixed >= 0) m += fmt(", pred (F0+fixer) %d", e.pred_fixed);
    if (e.pred_f0 >= 0) m += fmt(", pred (F0) %d", e.pred_f0);
    m += "\n";
    m += fmt("- **Umbilicus:** axis (y %.1f, x %.1f) at z %d (`%s`); the cursor is %.1f vox from it at %.1f deg "
             "(atan2(y - y_axis, x - x_axis), y down)\n",
             e.axis_y, e.axis_x, e.z, rel_or_abs(ds, ds.axis_csv).c_str(), e.r_axis, e.ang_deg);
    m += fmt("- **Scroll / box / sheet:** %s · %s (z %d-%d, y %d-%d, x %d-%d) · %s\n", ds.scroll.c_str(), ds.box.c_str(), ds.bz0,
             ds.bz1, ds.by0, ds.by1, ds.bx0, ds.bx1, ds.sheet.c_str());
    if (e.on_mesh) {
        const SheetWhere &w = e.where;
        m += fmt("- **Sheet pixel:** row %lld, col %lld (u %.2f, v %.2f)", e.row, e.col, e.u, e.v);
        if (w.block >= 0) m += fmt(" · export block b%02d (from sheet col %lld)", w.block, w.block_col0);
        if (w.ledger_piece >= 0)
            m += fmt(", its ledger piece #%d (sheet cols %lld-%lld, rows %lld-%lld; team px %lld, mirror px %lld, reflected %d)",
                     w.ledger_piece, w.piece_c0, w.piece_c1, w.piece_r0, w.piece_r1, w.px_team, w.px_mirror, w.reflected);
        if (w.piece >= 0) m += fmt(" · strip piece %d (sheet cols %lld-%lld%s)", w.piece, w.piece_x0, w.piece_x1, w.piece_tray ? ", tray" : "");
        m += "\n";
        if (!w.line.empty() && w.closeup.empty())
            m += fmt("- **Annotator:** line %s at crop (x %lld, y %lld) · strip page (x %lld, y %lld)\n", w.line.c_str(), w.crop_x,
                     w.crop_y, w.page_x, w.page_y);
        else if (!w.closeup.empty())
            m += fmt("- **Annotator:** this piece was replaced in %s by close-up %s (TM3R's input there is the close-up's own "
                     "surface, not this mesh)\n", w.line.c_str(), w.closeup.c_str());
        else m += "- **Annotator:** not on a served line of this sheet\n";
        m += fmt("- **Mesh:** chart %d, face %u of `%s` · render normal (inward; x, y, z) (%.2f, %.2f, %.2f)", e.chart, e.face,
                 rel_or_abs(ds, ds.vmesh).c_str(), (double)e.n[0], (double)e.n[1], (double)e.n[2]);
        if (!e.normal_ok) m += " · NO valid render normal (degenerate UV triangle)";
        else m += fmt(" · %s (in-plane dot with the direction to the axis %+.2f)",
                      e.reversed ? "points AWAY from the umbilicus" : "points toward the umbilicus", e.inward_dot);
        m += "\n";
    } else m += "- **Mesh:** no mesh under the cursor\n";
    if (e.has_mask) {
        const TurnColumn &c = e.mask;
        m += fmt("- **TM3R mask (%s, %s; layer k at P + (k - %d) n, k inward):** ", tp.mode_name().c_str(),
                 ds.model_label.empty() ? "the dataset's model" : ds.model_label.c_str(), e.kc);
        if (!c.on) m += "the stack has a 0 (off the sheet / no render): left alone\n";
        else {
            m += fmt("crest k=%d (%+d, %.0f grey)\n", c.crest, c.crest - e.kc, (double)c.crest_v);
            m += "  - inner: " + side_text(c.in, true, c, e.kc, tp) + "\n";
            m += "  - outer: " + side_text(c.out, false, c, e.kc, tp) + "\n";
        }
        std::string st, ms, ct;
        for (int k = 0; k < e.depth; k++) st += fmt("%s%u", k ? " " : "", (unsigned)e.stack[k]);
        m += "  - stack, k 0..20 (outer -> inner): `" + st + "`\n";
        m += "  - mask (x = another turn's, | = the surface layer): `" + mask_line(e) + "`\n";
        for (int k = 0; k < e.depth; k++) ms += fmt("%s%.0f", k ? " " : "", (double)c.masked[k]);
        m += "  - as TM3R sees it (masked layers at the fill level; TM3R adds N(0, 4) noise there): `" + ms + "`\n";
        if (e.has_ct) {
            for (int k = 0; k < e.depth; k++) ct += fmt("%s%.0f", k ? " " : "", (double)e.ct[k]);
            m += fmt("  - the CT along the same normal (raw zarr, trilinear): `%s` · Pearson r vs the stack %.2f\n", ct.c_str(), (double)e.ct_r);
        }
    } else if (e.on_mesh) m += "- **TM3R mask:** the stack was not loaded when this was flagged\n";
    if (!e.screenshot.empty()) m += fmt("- **View:** z %d, zoom %.2f px/vox · screenshot `%s`\n", e.z, e.zoom, fwd(e.screenshot).c_str());
    std::string files = fmt("- **Files:** raw `%s` · pred `%s` (cube `%s`)", fwd(ds.raw_zarr).c_str(),
                            ds.preds.empty() ? "-" : rel_or_abs(ds, ds.preds[0].cubes).c_str(), cube_name(ds, e.z, e.cur_y, e.cur_x).c_str());
    if (e.on_mesh) files += fmt(" · TM3R stack `%s` chunk `0.%lld.%lld`", rel_or_abs(ds, ds.layers_zarr).c_str(), e.row / 128, e.col / 128);
    files += fmt(" · slice cache `%s/mesh/z%05d.seg`\n", fwd(ds.cache).c_str(), e.z);
    m += files;
    m += fmt("- **Reopen:** `spiral_inspector.exe --dataset %s --goto %d,%.0f,%.0f` · headless picture: `spiral_inspector.exe --shot %s "
             "%d,%.0f,%.0f <out.png>`\n\n",
             rel_or_abs(ds, ds.path).c_str(), e.z, e.cur_y, e.cur_x, rel_or_abs(ds, ds.path).c_str(), e.z, e.on_mesh ? e.my : e.cur_y,
             e.on_mesh ? e.mx : e.cur_x);
    return m;
}

std::string busted_json(const BustedEntry &e, const Dataset &ds)
{
    using orch::Json;
    Json j = Json::object();
    j.set("id", Json::string(e.id));
    j.set("utc", Json::string(e.utc));
    j.set("category", Json::string(e.category));
    j.set("reason", Json::string(e.reason));
    j.set("dataset", Json::string(rel_or_abs(ds, ds.path)));
    j.set("scroll", Json::string(ds.scroll));
    j.set("box", Json::string(ds.box));
    j.set("sheet", Json::string(ds.sheet));
    j.set("z", Json::number(e.z));
    Json cur = Json::array();
    cur.push(Json::number(e.z)); cur.push(Json::number(e.cur_y)); cur.push(Json::number(e.cur_x));
    j.set("cursor_zyx", cur);
    Json ax = Json::array();
    ax.push(Json::number(e.axis_y)); ax.push(Json::number(e.axis_x));
    j.set("axis_yx", ax);
    j.set("r_axis", Json::number(e.r_axis));
    j.set("angle_deg", Json::number(e.ang_deg));
    j.set("ct", Json::number(e.ct_value));
    j.set("pred_fixed", Json::number(e.pred_fixed));
    j.set("pred_f0", Json::number(e.pred_f0));
    j.set("on_mesh", Json::boolean(e.on_mesh));
    if (e.on_mesh) {
        Json mp = Json::array();
        mp.push(Json::number(e.mz)); mp.push(Json::number(e.my)); mp.push(Json::number(e.mx));
        j.set("mesh_zyx", mp);
        j.set("u", Json::number(e.u));
        j.set("v", Json::number(e.v));
        j.set("sheet_row", Json::number((double)e.row));
        j.set("sheet_col", Json::number((double)e.col));
        j.set("chart", Json::number(e.chart));
        j.set("face", Json::number(e.face));
        Json n = Json::array();
        for (int k = 0; k < 3; k++) n.push(Json::number(e.n[k]));
        j.set("normal_xyz", n);
        j.set("normal_ok", Json::boolean(e.normal_ok));
        j.set("reversed", Json::boolean(e.reversed));
        const SheetWhere &w = e.where;
        j.set("block", Json::number(w.block));
        j.set("ledger_piece", Json::number(w.ledger_piece));
        j.set("strip_piece", Json::number(w.piece));
        j.set("line", Json::string(w.line));
        j.set("closeup", Json::string(w.closeup));
        Json crop = Json::array();
        crop.push(Json::number((double)w.crop_x)); crop.push(Json::number((double)w.crop_y));
        j.set("crop_xy", crop);
        Json page = Json::array();
        page.push(Json::number((double)w.page_x)); page.push(Json::number((double)w.page_y));
        j.set("page_xy", page);
    }
    if (e.has_mask) {
        Json mk = Json::object();
        mk.set("on", Json::boolean(e.mask.on));
        mk.set("crest", Json::number(e.mask.crest));
        mk.set("inner_cut", Json::number(e.mask.in.cut));
        mk.set("outer_cut", Json::number(e.mask.out.cut));
        mk.set("inner_gap", Json::boolean(e.mask.in.gap));
        mk.set("outer_gap", Json::boolean(e.mask.out.gap));
        mk.set("inner_depth", Json::number(e.mask.in.depth));
        mk.set("outer_depth", Json::number(e.mask.out.depth));
        Json st = Json::array(), ms = Json::array();
        for (int k = 0; k < e.depth; k++) { st.push(Json::number(e.stack[k])); ms.push(Json::number((double)((e.mask.other >> k) & 1u))); }
        mk.set("stack", st);
        mk.set("masked", ms);
        if (e.has_ct) {
            Json ct = Json::array();
            for (int k = 0; k < e.depth; k++) ct.push(Json::number(std::round(e.ct[k] * 10) / 10));
            mk.set("ct_along_normal", ct);
            mk.set("ct_r", Json::number(e.ct_r));
        }
        j.set("tm3r_mask", mk);
    }
    j.set("zoom", Json::number(e.zoom));
    j.set("screenshot", Json::string(fwd(e.screenshot)));
    return j.dump(false) + "\n";
}

std::vector<BustedListItem> busted_list(const std::string &jsonl)
{
    std::vector<BustedListItem> out;
    std::string text;
    if (!ann::read_file(jsonl, text)) return out;
    for (size_t at = 0; at < text.size();) {
        size_t nl = text.find('\n', at);
        if (nl == std::string::npos) nl = text.size();
        std::string line = text.substr(at, nl - at);
        at = nl + 1;
        orch::Json j;
        if (line.empty() || orch::json_parse(line, j)) continue;
        BustedListItem b;
        b.id = j.str("id");
        b.utc = j.str("utc");
        b.category = j.str("category");
        b.reason = j.str("reason");
        b.z = (int)j.num("z");
        if (const orch::Json *c = j.get("cursor_zyx"); c && c->a.size() == 3) { b.y = c->a[1].n; b.x = c->a[2].n; }
        out.push_back(b);
    }
    return out;
}

int busted_selftest(const std::string &scratch)
{
    int fails = 0;
    ann::make_dirs(scratch);
    Dataset ds;
    ds.root = "D:\\repo";
    ds.path = "D:\\repo\\configs\\inspector\\x.json";
    ds.id = "X"; ds.scroll = "PHercTest"; ds.box = "box"; ds.sheet = "sheet";
    ds.bz0 = 100; ds.bz1 = 228; ds.by0 = 0; ds.by1 = 128; ds.bx0 = 0; ds.bx1 = 128;
    ds.vmesh = "D:\\repo\\m.vmesh"; ds.layers_zarr = "D:\\repo\\l.zarr\\0"; ds.cache = "G:\\c"; ds.raw_zarr = "G:\\raw.zarr";
    ds.axis_csv = "D:\\repo\\axis.csv";
    TurnParams tp;
    BustedEntry e;
    e.id = busted_next_id(scratch + "\\none.jsonl");
    if (e.id != "B0001") { std::fprintf(stderr, "  busted: first id %s\n", e.id.c_str()); fails++; }
    e.utc = "2026-10-13T00:00:00Z";
    e.category = kBustedCategories[0];
    e.reason = "two\nlines";
    e.z = 150; e.cur_y = 60; e.cur_x = 70; e.on_mesh = true; e.my = 61; e.mx = 70; e.row = 5; e.col = 9;
    e.has_mask = true;
    uint8_t st[21];
    for (int k = 0; k < 21; k++) st[k] = (uint8_t)(k < 4 ? 110 : k == 9 ? 140 : (k >= 12 && k < 15) ? 60 : 120);
    std::memcpy(e.stack, st, 21);
    turn_mask_column_u8(st, tp, e.mask);
    std::string md = busted_markdown(e, ds, tp), js = busted_json(e, ds);
    if (md.find("## B0001") != 0 || md.find("> two\n> lines") == std::string::npos || md.find("configs/inspector/x.json") == std::string::npos ||
        md.find("z00228") != std::string::npos || md.find("z00100_y00000_x00000.tif") == std::string::npos) {
        std::fprintf(stderr, "  busted: markdown entry\n%s\n", md.c_str());
        fails++;
    }
    ann::write_atomic(scratch + "\\b.jsonl", js + js);
    auto items = busted_list(scratch + "\\b.jsonl");
    if (items.size() != 2 || items[0].z != 150 || items[0].reason != "two\nlines" || std::fabs(items[0].x - 70) > 1e-9) {
        std::fprintf(stderr, "  busted: jsonl round trip\n");
        fails++;
    }
    if (busted_next_id(scratch + "\\b.jsonl") != "B0002") { std::fprintf(stderr, "  busted: next id\n"); fails++; }
    std::fprintf(stderr, "  si_busted selftest: %s\n", fails ? "FAIL" : "ok");
    return fails;
}

}  // namespace si
