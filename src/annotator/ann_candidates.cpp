#include "ann_candidates.h"

#include "../orchestrator/orch_json.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <climits>
#include <map>
#include <set>

namespace ann {

using orch::Json;

static bool empty(const Box &b) { return b.x1 <= b.x0 || b.y1 <= b.y0; }

static Box intersect(const Box &a, const Box &b)
{
    return Box{std::max(a.x0, b.x0), std::max(a.y0, b.y0), std::min(a.x1, b.x1), std::min(a.y1, b.y1)};
}

bool load_fragments(const std::string &region_dir, std::vector<Fragment> &out, std::string &err)
{
    out.clear();
    std::string text;
    Json r;
    if (!read_file(join_path(region_dir, "region.json"), text) || orch::json_parse(text, r)) { err = "no region.json"; return false; }
    std::map<std::string,int> components;
    auto invalid = [&]() { out.clear(); err="Invalid component identities in region.json"; return false; };
    if (const Json *fr = r.get("fragments"))
        for (const Json &f : fr->a) {
            const Json *c = f.get("crop"), *s = f.get("source");
            if (!c || c->a.size() != 4 || !s || s->a.size() < 2) continue;
            Fragment g;
            g.piece = (int)f.i64("piece", -1);
            g.crop = Box{(int)c->a[0].n, (int)c->a[1].n, (int)c->a[2].n, (int)c->a[3].n};
            g.u0 = (int)s->a[0].n;
            g.v0 = (int)s->a[1].n;
            g.closeup = f.str("closeup");
            std::string terr;                              /* the turn (ann_turn.h, 2026-10-24) and the source rect's end */
            if (!parse_turn(f.get("turn"), g.turn, terr)) { out.clear(); err = "region.json fragment turn: " + terr; return false; }
            if (s->a.size() >= 4) { g.u1 = (int)s->a[2].n; g.v1 = (int)s->a[3].n; }
            else if (g.turn.identity()) { g.u1 = g.u0 + (g.crop.x1 - g.crop.x0); g.v1 = g.v0 + (g.crop.y1 - g.crop.y0); }
            else { out.clear(); err = "region.json: a turned fragment needs its whole source rect"; return false; }
            {
                int th = 0, tw = 0;
                turned_size(g.turn, g.v1 - g.v0, g.u1 - g.u0, th, tw);
                if (g.crop.x1 - g.crop.x0 != tw || g.crop.y1 - g.crop.y0 != th) {
                    out.clear(); err = "region.json: a fragment's crop is not the turned size of its source"; return false;
                }
            }
            const Json *parts=f.get("display_components");
            if (!parts) { out.push_back(g); continue; }
            if (parts->type!=Json::Array || g.closeup.empty() || !g.turn.identity()) return invalid();
            std::vector<Fragment> children;
            std::set<std::string> seen;
            for (const Json &part:parts->a) {
                const Json *pc=part.get("crop"), *ps=part.get("source");
                std::string id=part.str("id");
                if (id.empty() || !seen.insert(id).second || !pc || pc->a.size()!=4 || !ps || ps->a.size()!=4)
                    return invalid();
                for (const Json *box:{pc,ps}) for (const Json &v:box->a)
                    if (v.type!=Json::Number || !std::isfinite(v.n) || v.n<0 || v.n>INT_MAX || std::floor(v.n)!=v.n)
                        return invalid();
                Fragment child=g;
                child.crop={(int)pc->a[0].n,(int)pc->a[1].n,(int)pc->a[2].n,(int)pc->a[3].n};
                child.u0=(int)ps->a[0].n;child.v0=(int)ps->a[1].n;child.component=id;
                child.u1=(int)ps->a[2].n;child.v1=(int)ps->a[3].n;
                const Box &b=child.crop;
                if (empty(b) || b.x0<g.crop.x0 || b.y0<g.crop.y0 || b.x1>g.crop.x1 || b.y1>g.crop.y1 ||
                    child.u0!=(long long)g.u0+b.x0-g.crop.x0 || child.v0!=(long long)g.v0+b.y0-g.crop.y0 ||
                    ps->a[2].n!=(long long)child.u0+b.x1-b.x0 || ps->a[3].n!=(long long)child.v0+b.y1-b.y0)
                    return invalid();
                for (const Fragment &previous:children) if (!empty(intersect(b,previous.crop))) return invalid();
                std::string key=g.closeup+":"+id;
                auto it=components.find(key);
                if (it==components.end()) it=components.emplace(key,-2-(int)components.size()).first;
                child.selection=it->second;children.push_back(child);
            }
            out.insert(out.end(),children.begin(),children.end());
        }
    return true;
}

std::vector<Box> display_to_crop_rects(const Box &d, const std::vector<Turn> &turns)
{
    std::vector<Box> out, todo{d};
    if (empty(d)) return out;
    for (const Turn &t : turns) {
        Box tr{t.x0, t.y0, t.x1, t.y1};
        std::vector<Box> next;
        for (const Box &p : todo) {
            Box i = intersect(p, tr);
            if (empty(i)) { next.push_back(p); continue; }
            Box m = i;                                    /* pixel x -> t.x0 + t.x1 - 1 - x, half-open */
            if (t.t == TURN_FLIP_LR || t.t == TURN_ROT180) { m.x0 = t.x0 + t.x1 - i.x1; m.x1 = t.x0 + t.x1 - i.x0; }
            if (t.t == TURN_FLIP_UD || t.t == TURN_ROT180) { m.y0 = t.y0 + t.y1 - i.y1; m.y1 = t.y0 + t.y1 - i.y0; }
            out.push_back(m);
            if (p.y0 < i.y0) next.push_back(Box{p.x0, p.y0, p.x1, i.y0});
            if (i.y1 < p.y1) next.push_back(Box{p.x0, i.y1, p.x1, p.y1});
            if (p.x0 < i.x0) next.push_back(Box{p.x0, i.y0, i.x0, i.y1});
            if (i.x1 < p.x1) next.push_back(Box{i.x1, i.y0, p.x1, i.y1});
        }
        todo.swap(next);
    }
    out.insert(out.end(), todo.begin(), todo.end());
    return out;
}

void measure_candidate(Candidate &c, const Gray8 &valid, const std::vector<Fragment> &frags)
{
    c.width_px = std::max(0, c.display.x1 - c.display.x0);
    c.height_px = std::max(0, c.display.y1 - c.display.y0);
    double um = c.voxel_um;
    c.width_mm = c.width_px * um / 1000.0;
    c.height_mm = c.height_px * um / 1000.0;
    c.area_cm2 = (double)c.width_px * c.height_px * um * um / 1e8;    /* 1 cm^2 = 1e8 um^2 */
    c.papyrus_px = 0;
    for (const Box &b : c.crop) {
        Box v = intersect(b, Box{0, 0, valid.w, valid.h});
        for (int y = v.y0; y < v.y1; y++)
            for (int x = v.x0; x < v.x1; x++) c.papyrus_px += valid.px[(size_t)y * valid.w + x] ? 1 : 0;
    }
    c.papyrus_cm2 = (double)c.papyrus_px * um * um / 1e8;
    std::set<int> pieces;
    c.source.clear();
    for (const Box &b : c.crop)
        for (const Fragment &f : frags) {
            Box i = intersect(b, f.crop);
            if (empty(i)) continue;
            pieces.insert(f.piece);
            Candidate::Src s;
            s.piece = f.piece;
            s.rect = fragment_source_box(f, i);           /* through the fragment's turn */
            c.source.push_back(s);
        }
    c.pieces.assign(pieces.begin(), pieces.end());
}

bool measure_polygon_candidate(Candidate &c, const Gray8 &valid, const std::vector<Fragment> &frags,
                               const std::vector<Turn> &turns, std::string &why)
{
    if(!area_valid(c.polygon,valid.w,valid.h,why))return false;
    c.area_cm2=area_pixels(c.polygon)*c.voxel_um*c.voxel_um/1e8;
    if(!std::isfinite(c.voxel_um)||c.voxel_um<0){why="The scan scale is invalid";return false;}
    c.display=area_bounds(c.polygon);
    c.width_px=c.display.x1-c.display.x0;c.height_px=c.display.y1-c.display.y0;
    c.width_mm=c.width_px*c.voxel_um/1000;c.height_mm=c.height_px*c.voxel_um/1000;
    c.crop_polygons=area_to_crop(c.polygon,turns);
    AreaPolygon envelope;for(const auto &p:c.crop_polygons)envelope.insert(envelope.end(),p.begin(),p.end());
    c.crop={area_bounds(envelope)}; // conservative envelope for legacy holdout readers, including overlapping turns
    double transformed=0;for(const auto &p:c.crop_polygons)transformed+=area_pixels(p);
    if(std::fabs(transformed-area_pixels(c.polygon))>1e-5){why="The perimeter could not be mapped to source coordinates";return false;}
    c.papyrus_px=0;
    for(const auto &p:c.crop_polygons)for(const auto &s:area_spans(p,valid.w,valid.h))
        for(int x=s.x0;x<s.x1;++x)c.papyrus_px+=valid.px[(size_t)s.y*valid.w+x]?1:0;
    c.papyrus_cm2=c.papyrus_px*c.voxel_um*c.voxel_um/1e8;
    if(c.papyrus_px==0){why="The area contains no valid papyrus";return false;}
    c.source.clear();c.source_polygons.clear();std::set<int> pieces;
    for(const Box &b:c.crop)for(const auto &f:frags) {
        Box i=intersect(b,f.crop);if(empty(i))continue;
        c.source.push_back({f.piece,fragment_source_box(f,i)});   /* through the fragment's turn */
    }
    for(const auto &p:c.crop_polygons)for(const auto &f:frags) {
        auto q=area_clip(p,f.crop);if(area_pixels(q)<=1e-8)continue;
        pieces.insert(f.piece);for(auto &v:q){double u=0,w=0;fragment_point_to_source(f,v.x,v.y,u,w);v.x=u;v.y=w;}
        c.source_polygons.push_back({f.piece,std::move(q)});
    }
    c.pieces.assign(pieces.begin(),pieces.end());c.letters_inside=0;c.crop_letters.clear();
    for(size_t i=0;i<c.letters.size();++i) {
        auto p=c.letters[i];if(!std::isfinite(p.x)||!std::isfinite(p.y)||!area_contains(c.polygon,p))continue;
        bool duplicate=false;for(size_t j=0;j<i;++j)if(std::hypot(p.x-c.letters[j].x,p.y-c.letters[j].y)<1)duplicate=true;
        int x=(int)std::floor(p.x),y=(int)std::floor(p.y);turn_point(turns,x,y);
        if(!duplicate&&x>=0&&y>=0&&x<valid.w&&y<valid.h&&valid.px[(size_t)y*valid.w+x]) {
            ++c.letters_inside;c.crop_letters.push_back({x+.5,y+.5});
        }
    }
    return true;
}

static Json polygon_json(const AreaPolygon &p)
{
    Json a=Json::array();for(auto v:p){Json xy=Json::array();xy.push(Json::number(v.x));xy.push(Json::number(v.y));a.push(xy);}return a;
}
static AreaPolygon json_polygon(const Json *a)
{
    AreaPolygon p;if(a)for(const auto &v:a->a)if(v.a.size()==2)p.push_back({v.a[0].n,v.a[1].n});return p;
}

static Json box_json(const Box &b)
{
    Json a = Json::array();
    a.push(Json::number(b.x0)); a.push(Json::number(b.y0)); a.push(Json::number(b.x1)); a.push(Json::number(b.y1));
    return a;
}

static Box json_box(const Json *a)
{
    if (!a || a->a.size() != 4) return Box{};
    return Box{(int)a->a[0].n, (int)a->a[1].n, (int)a->a[2].n, (int)a->a[3].n};
}

static double r3(double v) { return std::round(v * 1000.0) / 1000.0; }

static Json to_json(const Candidate &c)
{
    Json o = Json::object();
    o.set("id", Json::string(c.id));
    o.set("region", Json::string(c.region));
    o.set("scroll", Json::string(c.scroll));
    o.set("sheet", Json::string(c.sheet));
    o.set("box", Json::string(c.box));
    o.set("created_utc", Json::string(c.created));
    o.set("display_rect", box_json(c.display));
    Json crop = Json::array();
    for (const Box &b : c.crop) crop.push(box_json(b));
    o.set("crop_rects", crop);
    o.set("voxel_um", Json::number(c.voxel_um));
    o.set("voxel_source", Json::string(c.voxel_source));
    o.set("width_px", Json::number(c.width_px));
    o.set("height_px", Json::number(c.height_px));
    o.set("width_mm", Json::number(r3(c.width_mm)));
    o.set("height_mm", Json::number(r3(c.height_mm)));
    o.set("area_cm2", Json::number(r3(c.area_cm2)));
    o.set("papyrus_px", Json::number((double)c.papyrus_px));
    o.set("papyrus_cm2", Json::number(r3(c.papyrus_cm2)));
    o.set("within_4cm2", Json::boolean(c.within_rule()));
    Json pieces = Json::array();
    for (int p : c.pieces) pieces.push(Json::number(p));
    o.set("pieces", pieces);
    Json src = Json::array();
    for (const Candidate::Src &s : c.source) {
        Json x = Json::object();
        x.set("piece", Json::number(s.piece));
        x.set("sheet_rect", box_json(s.rect));
        src.push(x);
    }
    o.set("sheet_rects", src);
    if(!c.polygon.empty()) {
        o.set("shape",Json::string("polygon"));o.set("area_measure",Json::string("enclosed polygon; gaps count; one image pixel = one scan voxel"));
        o.set("display_polygon",polygon_json(c.polygon));
        Json parts=Json::array();for(const auto &p:c.crop_polygons)parts.push(polygon_json(p));o.set("crop_polygons",parts);
        Json sources=Json::array();for(const auto &s:c.source_polygons){Json row=Json::object();row.set("piece",Json::number(s.piece));
            row.set("sheet_polygon",polygon_json(s.polygon));sources.push(row);}o.set("sheet_polygons",sources);
        o.set("letter_markers",polygon_json(c.letters));o.set("letters_inside",Json::number(c.letters_inside));
        o.set("crop_letter_markers",polygon_json(c.crop_letters));
        o.set("letter_review",Json::string("manual markers; legibility judged by the reader"));
        o.set("beauty_ready",Json::boolean(c.beauty_ready()));
        o.set("area_cm2",Json::number(c.area_cm2)); // never round an above-limit area down across the hard gate
        o.set("papyrus_cm2",Json::number(c.papyrus_cm2));
        if(!c.replaces_id.empty())o.set("replaces_candidate",Json::string(c.replaces_id));
    }
    if (!c.note.empty()) o.set("note", Json::string(c.note));
    return o;
}

static Candidate from_json(const Json &o)
{
    Candidate c;
    c.id = o.str("id");
    c.region = o.str("region");
    c.scroll = o.str("scroll");
    c.sheet = o.str("sheet");
    c.box = o.str("box");
    c.created = o.str("created_utc");
    c.display = json_box(o.get("display_rect"));
    if (const Json *cr = o.get("crop_rects")) for (const Json &b : cr->a) c.crop.push_back(json_box(&b));
    c.voxel_um = o.num("voxel_um");
    c.voxel_source = o.str("voxel_source");
    c.width_px = (int)o.i64("width_px");
    c.height_px = (int)o.i64("height_px");
    c.width_mm = o.num("width_mm");
    c.height_mm = o.num("height_mm");
    c.area_cm2 = o.num("area_cm2");
    c.papyrus_px = o.i64("papyrus_px");
    c.papyrus_cm2 = o.num("papyrus_cm2");
    if (const Json *p = o.get("pieces")) for (const Json &x : p->a) c.pieces.push_back((int)x.n);
    if (const Json *s = o.get("sheet_rects"))
        for (const Json &x : s->a) { Candidate::Src r; r.piece = (int)x.i64("piece", -1); r.rect = json_box(x.get("sheet_rect")); c.source.push_back(r); }
    c.note = o.str("note");
    c.polygon=json_polygon(o.get("display_polygon"));c.letters=json_polygon(o.get("letter_markers"));
    c.crop_letters=json_polygon(o.get("crop_letter_markers"));
    c.replaces_id=o.str("replaces_candidate");c.letters_inside=(int)o.i64("letters_inside");
    if(const Json *parts=o.get("crop_polygons"))for(const auto &p:parts->a)c.crop_polygons.push_back(json_polygon(&p));
    if(const Json *parts=o.get("sheet_polygons"))for(const auto &p:parts->a)c.source_polygons.push_back({(int)p.i64("piece",-1),json_polygon(p.get("sheet_polygon"))});
    if(!c.polygon.empty())c.area_cm2=area_pixels(c.polygon)*c.voxel_um*c.voxel_um/1e8;
    return c;
}

bool CandidateStore::load(const std::string &ws_dir, std::string &err)
{
    path_ = join_path(ws_dir, "submission_candidates.json");
    items_.clear();
    removed_json_ = "[]";
    std::string text;
    if (!read_file(path_, text)) return true;             /* none yet */
    Json j;
    if (orch::json_parse(text, j)) { err = path_ + " does not parse"; return false; }
    if (const Json *c = j.get("candidates")) for (const Json &o : c->a) items_.push_back(from_json(o));
    if (const Json *r = j.get("removed")) removed_json_ = r->dump();
    return true;
}

std::string CandidateStore::snapshot() const
{
    Json j = Json::object();
    j.set("schema", Json::string("annotator-submission-candidates-v1"));
    j.set("rule", Json::string("First Letters: >= 10 legible letters within a single 4 cm^2 area (the area is a maximum); "
                               "one sheet pixel = one voxel of the scan"));
    j.set("updated_utc", Json::string(utc_iso()));
    Json list = Json::array();
    for (const Candidate &c : items_) list.push(to_json(c));
    j.set("candidates", list);
    Json removed;
    if (orch::json_parse(removed_json_, removed) || removed.type != Json::Array) removed = Json::array();
    j.set("removed", removed);
    return j.dump(true);
}

bool CandidateStore::save(std::string &err) const
{
    if (!write_atomic(path_, snapshot())) { err = "cannot write " + path_; return false; }
    return true;
}

void CandidateStore::add(const Candidate &c) { items_.push_back(c); }

bool CandidateStore::remove(const std::string &id, std::string &err)
{
    auto it = std::find_if(items_.begin(), items_.end(), [&](const Candidate &c) { return c.id == id; });
    if (it == items_.end()) { err = "no candidate " + id; return false; }
    Json removed;
    if (orch::json_parse(removed_json_, removed) || removed.type != Json::Array) removed = Json::array();
    Json o = to_json(*it);
    o.set("removed_utc", Json::string(utc_iso()));
    removed.push(o);
    removed_json_ = removed.dump();
    items_.erase(it);
    return true;
}

double scroll_voxel_um(const std::string &root, const std::string &scroll, std::string &source)
{
    source.clear();
    std::string text;
    Json cfg;
    std::string cpath = annotate_config_path(root);
    if (read_file(cpath, text) && !orch::json_parse(text, cfg))
        if (const Json *m = cfg.get("scroll_voxel_um"))
            if (const Json *v = m->get(scroll); v && v->type == Json::Number && v->n > 0) {
                source = "configs/ink/readerv2_annotate.json scroll_voxel_um";
                return v->n;
            }
    std::set<double> seen;
    std::string jobs = join_path(root, "configs\\region_jobs");
    std::string example;
    std::vector<std::string> folders{jobs};
    for(size_t at=0;at<folders.size();++at) {
        const std::string dir=folders[at];
        for(const std::string &sub:list_entries(dir,"*",true))folders.push_back(join_path(dir,sub));
        for (const std::string &f : list_dir(dir, "*.json")) {
            Json j;
            if (!read_file(join_path(dir, f), text) || orch::json_parse(text, j)) continue;
            if (j.str("scroll") != scroll || !std::isfinite(j.num("voxel_um")) || j.num("voxel_um") <= 0) continue;
            seen.insert(j.num("voxel_um"));
            if (example.empty()) example = join_path(dir,f).substr(jobs.size()+1);
        }
    }
    if (seen.size() == 1) {
        source = "configs/region_jobs (" + example + " and the other " + scroll + " jobs agree)";
        return *seen.begin();
    }
    source = seen.empty() ? "unknown: no region job of " + scroll + " names voxel_um" : "unknown: the " + scroll + " region jobs disagree";
    return 0;
}

int candidates_selftest(const std::string &scratch)
{
    int fails = area_selftest();
    /* a rectangle across a flip_lr piece: the part inside is mirrored, the area is kept */
    std::vector<Turn> turns{{10, 0, 20, 50, TURN_FLIP_LR, 1}};
    std::vector<Box> r = display_to_crop_rects(Box{5, 2, 15, 6}, turns);
    long long area = 0;
    for (const Box &b : r) area += (long long)(b.x1 - b.x0) * (b.y1 - b.y0);
    /* inside: display x 10..14 -> crop x 15..19 */
    bool mirrored = std::any_of(r.begin(), r.end(), [](const Box &b) { return b.x0 == 15 && b.x1 == 20 && b.y0 == 2 && b.y1 == 6; });
    bool outside = std::any_of(r.begin(), r.end(), [](const Box &b) { return b.x0 == 5 && b.x1 == 10 && b.y0 == 2 && b.y1 == 6; });
    fails += area != 40 || !mirrored || !outside;
    fails += !display_to_crop_rects(Box{30, 0, 40, 10}, turns).empty() && display_to_crop_rects(Box{30, 0, 40, 10}, turns)[0].x0 != 30;
    /* the 2026-10-04 claim window A: 4515 x 1157 px at 8.64 um = 39.0 x 10.0 mm, 3.900 cm^2 */
    Candidate c;
    c.display = Box{7338, 1515, 11853, 2672};
    c.crop = {c.display};
    c.voxel_um = 8.64;
    Gray8 valid;
    valid.w = 12000; valid.h = 3000;
    valid.px.assign((size_t)valid.w * valid.h, 0);
    for (int y = 1515; y < 2672; y++) for (int x = 7338; x < 9000; x++) valid.px[(size_t)y * valid.w + x] = 1;
    std::vector<Fragment> frags{{7, Box{7000, 0, 9000, 3000}, 100, 5}, {8, Box{9000, 0, 12000, 3000}, 50000, 0}};
    measure_candidate(c, valid, frags);
    fails += std::fabs(c.width_mm - 39.0096) > 1e-3 || std::fabs(c.height_mm - 9.99648) > 1e-3 || std::fabs(c.area_cm2 - 3.8995) > 1e-3;
    fails += c.papyrus_px != (long long)(9000 - 7338) * (2672 - 1515) || !c.within_rule();
    fails += c.pieces != std::vector<int>{7, 8} || c.source.size() != 2 || c.source[0].rect.x0 != 7338 - 7000 + 100 || c.source[0].rect.y0 != 1515 + 5;
    Candidate big = c;
    big.display = Box{0, 0, 2400, 2400};
    big.crop = {big.display};
    big.voxel_um = 9.362;
    measure_candidate(big, valid, frags);
    fails += big.within_rule();                           /* 22.5 x 22.5 mm = 5.05 cm^2 */
    Candidate poly;poly.voxel_um=100;poly.polygon={{0,0},{250,0},{250,50},{50,50},{50,250},{0,250}};
    Gray8 paper;paper.w=300;paper.h=300;paper.px.assign(90000,255);
    std::string pe;
    fails+=!measure_polygon_candidate(poly,paper,{{3,{0,0,300,300},1000,2000}},{},pe);
    fails+=std::fabs(poly.area_cm2-2.25)>1e-9||poly.papyrus_px!=22500||poly.display.x1!=250||poly.beauty_ready();
    for(int i=0;i<10;++i)poly.letters.push_back({10.0+i*3,10});
    fails+=!measure_polygon_candidate(poly,paper,{{3,{0,0,300,300},1000,2000}},{},pe)||!poly.beauty_ready();
    auto restored=from_json(to_json(poly));
    fails+=!restored.beauty_ready()||restored.polygon.size()!=6||restored.source_polygons.empty()||std::fabs(restored.area_cm2-2.25)>1e-9;
    poly.polygon={{0,0},{201,0},{201,200},{0,200}};
    fails+=!measure_polygon_candidate(poly,paper,{}, {},pe)||poly.within_rule()||poly.beauty_ready(); // oversized regions save with a flag
    poly.voxel_um=0;
    fails+=!measure_polygon_candidate(poly,paper,{}, {},pe)||poly.within_rule(); // preserve an unmeasured outline
    std::string scale_root=join_path(scratch,"voxel_lookup"),scale_dir=join_path(scale_root,"configs/region_jobs/fl21"),scale_source;
    make_dirs(scale_dir);
    write_atomic(join_path(scale_dir,"scan.json"),"{\"scroll\":\"PHercTestNested\",\"voxel_um\":8.64}");
    fails+=std::fabs(scroll_voxel_um(scale_root,"PHercTestNested",scale_source)-8.64)>1e-9;
    write_atomic(join_path(scale_dir,"conflict.json"),"{\"scroll\":\"PHercTestNested\",\"voxel_um\":9.362}");
    fails+=scroll_voxel_um(scale_root,"PHercTestNested",scale_source)!=0;
    /* the store: add, reload, remove (kept under "removed") */
    std::string ws = join_path(scratch, "cand_ws");
    make_dirs(ws);
    const char *packed=R"({"fragments":[{"piece":-1,"crop":[10,20,210,220],"source":[1000,2000,1200,2200],"closeup":"c",
      "display_components":[{"id":"root:1","crop":[10,20,60,120],"source":[1000,2000,1050,2100]},
      {"id":"root:2","crop":[80,20,120,60],"source":[1070,2000,1110,2040]},
      {"id":"root:3","crop":[200,20,201,21],"source":[1190,2000,1191,2001]}]}]})";
    write_atomic(join_path(ws,"region.json"),packed);
    std::vector<Fragment> packed_parts;std::string packed_error;
    bool loaded=load_fragments(ws,packed_parts,packed_error);
    fails+=!loaded||packed_parts.size()!=3;
    if(loaded&&packed_parts.size()==3) {
        fails+=packed_parts[0].piece!=-1||packed_parts[0].selection!=-2||packed_parts[2].selection!=-4;
        Candidate kept;kept.display={200,20,201,21};kept.crop={kept.display};kept.voxel_um=8.64;
        measure_candidate(kept,valid,packed_parts);
        fails+=kept.source.size()!=1||kept.source[0].piece!=-1||kept.source[0].rect.x0!=1190;
    }
    std::string bad(packed);bad.replace(bad.find("1070,2000"),9,"1071,2000");
    write_atomic(join_path(ws,"region.json"),bad);
    fails+=load_fragments(ws,packed_parts,packed_error)||!packed_parts.empty();
    {   /* a turned fragment (2026-10-24): a 30 x 50 source block turned 90 degrees clockwise is a 50 x 30 crop; a
         * crop box maps to the sheet through the turn; a crop of the unturned size is refused */
        write_atomic(join_path(ws,"region.json"),R"({"fragments":[{"piece":4,"crop":[10,20,40,70],"source":[1000,2000,1050,2030],"turn":{"rot":90}}]})");
        std::vector<Fragment> tf;std::string terr;
        bool tok=load_fragments(ws,tf,terr)&&tf.size()==1&&tf[0].turn.rot==90&&!tf[0].turn.flip&&tf[0].u1==1050&&tf[0].v1==2030;
        if(tok) {
            /* crop-local (0, 0) = source-local (u, v) with x = h - 1 - v, y = u: u = 0, v = 29; the crop box
             * [0, 0, 30, 2) (x in 0..29, y in 0..1) = source u in 0..1, v in 0..29 */
            Box s=fragment_source_box(tf[0],Box{10,20,40,22});
            tok=s.x0==1000&&s.x1==1002&&s.y0==2000&&s.y1==2030;
            double u=0,v=0;fragment_point_to_source(tf[0],10.0,20.0,u,v);          /* the crop's top-left corner */
            tok=tok&&std::fabs(u-1000)<1e-9&&std::fabs(v-2030)<1e-9;
            Candidate tc;tc.display={10,20,40,22};tc.crop={tc.display};tc.voxel_um=8.64;
            measure_candidate(tc,valid,tf);
            tok=tok&&tc.source.size()==1&&tc.source[0].rect.x0==1000&&tc.source[0].rect.y1==2030;
        }
        write_atomic(join_path(ws,"region.json"),R"({"fragments":[{"piece":4,"crop":[10,20,60,50],"source":[1000,2000,1050,2030],"turn":{"rot":90}}]})");
        tok=tok&&!load_fragments(ws,tf,terr)&&terr.find("turned size")!=std::string::npos;
        if(!tok){std::fprintf(stderr,"  candidates: turned fragment FAIL (%s)\n",terr.c_str());fails++;}
    }
    write_atomic(join_path(ws, "submission_candidates.json"), "{\"candidates\": [], \"removed\": []}");
    CandidateStore s;
    std::string err;
    c.id = "c1";
    c.region = "R";
    fails += !s.load(ws, err);
    s.add(c);
    fails += !s.save(err);
    CandidateStore t;
    fails += !t.load(ws, err) || t.list().size() != 1 || std::fabs(t.list()[0].area_cm2 - 3.9) > 1e-3 || t.list()[0].pieces.size() != 2;
    fails += !t.remove("c1", err) || !t.list().empty() || t.remove("c1", err);
    std::string text;
    read_file(join_path(ws, "submission_candidates.json"), text);
    fails += text.find("removed_utc") != std::string::npos;   /* a remove changes memory only ... */
    fails += !t.save(err);                                  /* ... until the snapshot is written */
    read_file(join_path(ws, "submission_candidates.json"), text);
    fails += text.find("removed_utc") == std::string::npos || text.find("\"c1\"") == std::string::npos;
    CandidateStore u;
    fails += !u.load(ws, err) || !u.list().empty() || u.snapshot().find("\"c1\"") == std::string::npos;
    std::fprintf(stderr, "  ann_candidates selftest: %s %s\n", fails ? "FAIL" : "ok", err.c_str());
    return fails;
}

}  // namespace ann
