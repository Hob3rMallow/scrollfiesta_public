#include "ann_defects.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <set>

namespace ann {

using orch::Json;

const char *const kDefectKindNames[kDefectKinds] = {"holes", "worms", "distortion", "other"};

int defect_kind(const std::string &name)
{
    for (int i = 0; i < kDefectKinds; i++)
        if (name == kDefectKindNames[i]) return i;
    return -1;
}

void defect_colour(int kind, uint8_t rgb[3])
{
    /* blue, pink, amber, light grey; white for a word this app does not know (an agent's) */
    static const uint8_t c[kDefectKinds + 1][3] = {{70, 170, 255}, {255, 90, 200}, {255, 165, 40}, {215, 215, 215}, {255, 255, 255}};
    const uint8_t *p = c[kind >= 0 && kind < kDefectKinds ? kind : kDefectKinds];
    rgb[0] = p[0]; rgb[1] = p[1]; rgb[2] = p[2];
}

static bool empty(const Box &b) { return b.x1 <= b.x0 || b.y1 <= b.y0; }

static Box intersect(const Box &a, const Box &b)
{
    return Box{std::max(a.x0, b.x0), std::max(a.y0, b.y0), std::min(a.x1, b.x1), std::min(a.y1, b.y1)};
}

void measure_defect(Defect &d, const std::vector<Turn> &turns, const Gray8 &valid, const std::vector<Fragment> &frags)
{
    d.crop = display_to_crop_rects(d.display, turns);
    d.papyrus_px = 0;
    const bool has_valid = valid.w > 0 && valid.h > 0 && valid.px.size() == (size_t)valid.w * valid.h;
    for (const Box &b : d.crop) {
        if (!has_valid) break;
        Box v = intersect(b, Box{0, 0, valid.w, valid.h});
        for (int y = v.y0; y < v.y1; y++)
            for (int x = v.x0; x < v.x1; x++) d.papyrus_px += valid.px[(size_t)y * valid.w + x] ? 1 : 0;
    }
    std::set<int> pieces;
    d.source.clear();
    for (const Box &b : d.crop)
        for (const Fragment &f : frags) {
            Box i = intersect(b, f.crop);
            if (empty(i)) continue;
            pieces.insert(f.piece);
            Defect::Src s;
            s.piece = f.piece;
            s.closeup = f.closeup;
            s.turn = f.turn;
            s.rect = fragment_source_box(f, i);           /* through the fragment's turn */
            d.source.push_back(s);
        }
    d.pieces.assign(pieces.begin(), pieces.end());
}

bool defect_picture(const Gray8 &shown, const std::vector<Turn> &turns, const Box &d, int kind, DefectPicture &out)
{
    out = DefectPicture();
    const int W = shown.w, H = shown.h;
    if (W <= 0 || H <= 0 || shown.px.size() != (size_t)W * H || empty(d)) return false;
    const int m = std::max(32, std::max(d.x1 - d.x0, d.y1 - d.y0) / 2);
    const Box b{std::max(0, d.x0 - m), std::max(0, d.y0 - m), std::min(W, d.x1 + m), std::min(H, d.y1 + m)};
    if (empty(b)) return false;
    const int bw = b.x1 - b.x0, bh = b.y1 - b.y0, longest = std::max(bw, bh);
    const int s = (longest + kDefectPictureMax - 1) / kDefectPictureMax;    /* line px per picture px */
    const int up = s > 1 ? 1 : std::max(1, kDefectPictureMin / longest);     /* picture px per line px */
    const int cw = (bw + s - 1) / s, ch = (bh + s - 1) / s, k = std::min(s, 4);
    std::vector<uint8_t> g((size_t)cw * ch, 0);
    std::vector<uint32_t> sum((size_t)cw), n((size_t)cw);
    std::vector<const Turn *> on_row;
    for (int cy = 0; cy < ch; cy++) {
        std::fill(sum.begin(), sum.end(), 0u);
        std::fill(n.begin(), n.end(), 0u);
        for (int j = 0; j < k; j++) {
            const int y = b.y0 + cy * s + (2 * j + 1) * s / (2 * k);
            if (y >= b.y1) break;
            on_row.clear();
            for (const Turn &t : turns) if (y >= t.y0 && y < t.y1) on_row.push_back(&t);
            for (int cx = 0; cx < cw; cx++)
                for (int i = 0; i < k; i++) {
                    const int x = b.x0 + cx * s + (2 * i + 1) * s / (2 * k);
                    if (x >= b.x1) break;
                    int px = x, py = y;                   /* the display pixel's crop pixel, as turn_point */
                    for (const Turn *t : on_row) {
                        if (x < t->x0 || x >= t->x1) continue;
                        if (t->t == TURN_FLIP_LR || t->t == TURN_ROT180) px = t->x0 + t->x1 - 1 - x;
                        if (t->t == TURN_FLIP_UD || t->t == TURN_ROT180) py = t->y0 + t->y1 - 1 - y;
                    }
                    sum[(size_t)cx] += shown.px[(size_t)py * W + px];
                    n[(size_t)cx]++;
                }
        }
        for (int cx = 0; cx < cw; cx++)
            if (n[(size_t)cx]) g[(size_t)cy * cw + cx] = (uint8_t)((sum[(size_t)cx] + n[(size_t)cx] / 2) / n[(size_t)cx]);
    }
    out.w = cw * up;
    out.h = ch * up;
    out.rect = b;
    out.rgb.resize((size_t)out.w * out.h * 3);
    for (int y = 0; y < out.h; y++) {
        const uint8_t *src = &g[(size_t)(y / up) * cw];
        uint8_t *p = &out.rgb[(size_t)y * out.w * 3];
        for (int x = 0; x < out.w; x++, p += 3) p[0] = p[1] = p[2] = src[x / up];
    }
    /* the rectangle in picture px ([x0, x1) x [y0, y1)), outlined 2 px wide just outside it */
    auto at = [&](int v, int origin, bool hi) {
        const double p = (double)(v - origin) * up / s;
        return hi ? (int)std::ceil(p) : (int)std::floor(p);
    };
    const int x0 = at(d.x0, b.x0, false), y0 = at(d.y0, b.y0, false), x1 = at(d.x1, b.x0, true), y1 = at(d.y1, b.y0, true);
    uint8_t c[3];
    defect_colour(kind, c);
    auto fill = [&](int ax, int ay, int bx, int by) {
        ax = std::max(0, ax); ay = std::max(0, ay); bx = std::min(out.w, bx); by = std::min(out.h, by);
        for (int y = ay; y < by; y++)
            for (int x = ax; x < bx; x++) {
                uint8_t *p = &out.rgb[((size_t)y * out.w + x) * 3];
                p[0] = c[0]; p[1] = c[1]; p[2] = c[2];
            }
    };
    const int t = 2;
    fill(x0 - t, y0 - t, x1 + t, y0);                     /* above, below, left, right */
    fill(x0 - t, y1, x1 + t, y1 + t);
    fill(x0 - t, y0, x0, y1);
    fill(x1, y0, x1 + t, y1);
    return true;
}

std::string defects_path(const std::string &ws_dir) { return join_path(ws_dir, "defects.json"); }

static Json box_json(const Box &b)
{
    Json a = Json::array();
    a.push(Json::number(b.x0)); a.push(Json::number(b.y0)); a.push(Json::number(b.x1)); a.push(Json::number(b.y1));
    return a;
}

static Box json_box(const Json *a)
{
    if (!a || a->type != Json::Array || a->a.size() != 4) return Box{};
    return Box{(int)a->a[0].n, (int)a->a[1].n, (int)a->a[2].n, (int)a->a[3].n};
}

static double r3(double v) { return std::round(v * 1000.0) / 1000.0; }

static Json defect_json(const Defect &d)
{
    Json o = d.raw.type == Json::Object ? d.raw : Json::object();   /* an agent's own members stay */
    o.set("id", Json::string(d.id));
    o.set("category", Json::string(d.category));
    o.set("comment", Json::string(d.comment));
    o.set("created_utc", Json::string(d.created));
    if (!d.updated.empty()) o.set("updated_utc", Json::string(d.updated));
    o.set("region", Json::string(d.region));
    o.set("scroll", Json::string(d.scroll));
    o.set("sheet", Json::string(d.sheet));
    o.set("box", Json::string(d.box));
    o.set("line", Json::number(d.line));
    if (!d.preview.empty()) o.set("closeup_preview", Json::string(d.preview));
    if (!d.exploration.empty()) o.set("exploration", Json::string(d.exploration));
    o.set("region_dir", Json::string(d.region_dir));
    o.set("display_rect", box_json(d.display));
    Json crop = Json::array();
    for (const Box &b : d.crop) crop.push(box_json(b));
    o.set("crop_rects", crop);
    Json src = Json::array();
    for (const Defect::Src &s : d.source) {
        Json x = Json::object();
        x.set("piece", Json::number(s.piece));
        if (!s.closeup.empty()) x.set("closeup", Json::string(s.closeup));
        if (!s.turn.identity()) {
            Json t = Json::object();
            t.set("rot", Json::number(s.turn.rot));
            t.set("flip", Json::boolean(s.turn.flip));
            x.set("turn", t);
        }
        x.set("sheet_rect", box_json(s.rect));
        src.push(x);
    }
    o.set("sheet_rects", src);
    Json pieces = Json::array();
    for (int p : d.pieces) pieces.push(Json::number(p));
    o.set("pieces", pieces);
    const int w = std::max(0, d.display.x1 - d.display.x0), h = std::max(0, d.display.y1 - d.display.y0);
    o.set("width_px", Json::number(w));
    o.set("height_px", Json::number(h));
    o.set("voxel_um", Json::number(d.voxel_um));
    o.set("voxel_source", Json::string(d.voxel_source));
    if (d.voxel_um > 0) {
        o.set("width_mm", Json::number(r3(w * d.voxel_um / 1000.0)));
        o.set("height_mm", Json::number(r3(h * d.voxel_um / 1000.0)));
        o.set("area_mm2", Json::number(r3((double)w * h * d.voxel_um * d.voxel_um / 1e6)));
    }
    o.set("papyrus_px", Json::number((double)d.papyrus_px));
    if (d.view.type == Json::Object) o.set("view", d.view);
    if (!d.picture.empty()) {
        o.set("picture", Json::string(d.picture));
        o.set("picture_rect", box_json(d.picture_rect));
    }
    o.set("tool", Json::string("annotator.exe"));
    return o;
}

static Defect defect_from(const Json &o)
{
    Defect d;
    d.raw = o;
    d.id = o.str("id");
    d.category = o.str("category");
    d.comment = o.str("comment");
    d.created = o.str("created_utc");
    d.updated = o.str("updated_utc");
    d.region = o.str("region");
    d.scroll = o.str("scroll");
    d.sheet = o.str("sheet");
    d.box = o.str("box");
    d.line = (int)o.i64("line", -1);
    d.preview = o.str("closeup_preview");
    d.exploration = o.str("exploration");
    d.region_dir = o.str("region_dir");
    d.display = json_box(o.get("display_rect"));
    if (const Json *c = o.get("crop_rects"); c && c->type == Json::Array)
        for (const Json &b : c->a) d.crop.push_back(json_box(&b));
    if (const Json *s = o.get("sheet_rects"); s && s->type == Json::Array)
        for (const Json &x : s->a) {
            Defect::Src r;
            r.piece = (int)x.i64("piece", -1);
            r.closeup = x.str("closeup");
            std::string terr;
            if (!parse_turn(x.get("turn"), r.turn, terr)) r.turn = FragTurn();
            r.rect = json_box(x.get("sheet_rect"));
            d.source.push_back(r);
        }
    if (const Json *p = o.get("pieces"); p && p->type == Json::Array)
        for (const Json &x : p->a) d.pieces.push_back((int)x.n);
    d.voxel_um = o.num("voxel_um");
    d.voxel_source = o.str("voxel_source");
    d.papyrus_px = o.i64("papyrus_px");
    if (const Json *v = o.get("view")) d.view = *v;
    d.picture = o.str("picture");
    d.picture_rect = json_box(o.get("picture_rect"));
    return d;
}

static std::vector<Defect> list_of(const Json &doc)
{
    std::vector<Defect> out;
    if (const Json *a = doc.get("defects"); a && a->type == Json::Array)
        for (const Json &o : a->a)
            if (o.type == Json::Object) out.push_back(defect_from(o));
    return out;
}

/* the file as text, parsed: false + err when it exists but cannot be read, or does not parse (it is then never
 * overwritten); a missing file is an empty object */
static bool read_doc(const std::string &path, Json &doc, std::string &err)
{
    doc = Json::object();
    std::string text;
    if (!read_file(path, text)) {
        if (!file_exists(path)) return true;
        err = "cannot read " + path;
        return false;
    }
    size_t at = 0;
    if (const char *e = orch::json_parse(text, doc, &at)) {
        err = path + " does not parse (" + e + " at byte " + std::to_string(at) + "): it is not overwritten -- mend or move it";
        return false;
    }
    if (doc.type != Json::Object) { err = path + " is not a JSON object: it is not overwritten -- mend or move it"; return false; }
    return true;
}

bool defects_load(const std::string &ws_dir, std::vector<Defect> &out, std::string &err)
{
    out.clear();
    Json doc;
    if (!read_doc(defects_path(ws_dir), doc, err)) return false;
    out = list_of(doc);
    return true;
}

/* what the file says about itself: an agent opening it needs nothing else */
static void describe(Json &doc)
{
    doc.set("schema", Json::string("annotator-defects-v1"));
    doc.set("about", Json::string("Defects the user marked in the native annotator (annotator.exe, key D): a rectangle "
                                  "on a line, its category and the user's comment (docs/annotator.md, 'Defects'). One "
                                  "line pixel is one voxel of the scan."));
    Json kinds = Json::array();
    for (const char *k : kDefectKindNames) kinds.push(Json::string(k));
    doc.set("categories", kinds);
    Json f = Json::object();
    f.set("region", Json::string("the line: workspace.json regions[].name; its region pack (region.json, sheet_ct.tif, "
                                 "valid.png, stack) is region_dir"));
    f.set("display_rect", Json::string("[x0, y0, x1, y1), the rectangle as drawn: pixels of the line as the annotator "
                                       "shows it (the pieces of workspace.json view.pieces turned in place)"));
    f.set("crop_rects", Json::string("the same pixels in the region pack's own frame (sheet_ct.tif, valid.png, "
                                     "labels/<region>_*.png, the stack layers): [x0, y0, x1, y1); a piece shown turned "
                                     "gives its mirrored rectangle"));
    f.set("sheet_rects", Json::string("per piece, the same pixels on the sheet canvas the line was cut from "
                                      "(region.json fragments: crop -> source, through the fragment's turn)"));
    f.set("picture", Json::string("workspace-relative PNG of the view the user saw around the defect, the rectangle "
                                  "outlined just outside itself; picture_rect is the display-frame area it shows"));
    f.set("view", Json::string("the view on screen when it was drawn (shown: as the annotator names it)"));
    f.set("removed", Json::string("defects the user removed, with removed_utc"));
    doc.set("fields", f);
    doc.set("updated_utc", Json::string(utc_iso()));
}

static int find_id(const Json &list, const std::string &id)
{
    for (size_t i = 0; i < list.a.size(); i++)
        if (list.a[i].str("id") == id) return (int)i;
    return -1;
}

DefectResult defects_apply(const std::string &ws_dir, const DefectOp &op, std::vector<Defect> &now, std::string &err,
                           int lock_wait_ms)
{
    const std::string path = defects_path(ws_dir), dir = join_path(ws_dir, "defects"), lock = join_path(dir, "write.lock");
    if (!make_dirs(dir)) { err = "cannot make " + dir; return DEFECT_RETRY; }
    FileLease lease;
    const auto t0 = std::chrono::steady_clock::now();
    while (!lease.open(lock, true)) {
        if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(lock_wait_ms)) {
            err = "another program holds " + lock;
            return DEFECT_RETRY;
        }
        sleep_ms(20);
    }
    Json doc;
    if (!read_doc(path, doc, err)) return DEFECT_RETRY;
    Defect d = op.d;
    if (op.kind == DEFECT_ADD && op.picture && !d.picture.empty()) {
        std::string perr;                                 /* a record never points at a picture that is not there */
        if (!png_write_rgb(join_path(ws_dir, d.picture), op.picture->rgb.data(), op.picture->w, op.picture->h, perr)) d.picture.clear();
    }
    describe(doc);                                        /* the members first: the pointers below stay valid */
    if (!doc.get("defects") || doc.get("defects")->type != Json::Array) doc.set("defects", Json::array());
    if (!doc.get("removed") || doc.get("removed")->type != Json::Array) doc.set("removed", Json::array());
    Json &list = *doc.get("defects"), &removed = *doc.get("removed");
    const int at = find_id(list, d.id);
    if (op.kind == DEFECT_ADD) {
        if (at < 0) list.push(defect_json(d));            /* there already: this change was applied before */
    } else if (op.kind == DEFECT_UPDATE) {
        if (at < 0) { err = "defect " + d.id + " is no longer in " + path + " (removed elsewhere)"; return DEFECT_GONE; }
        Json &o = list.a[(size_t)at];
        o.set("category", Json::string(d.category));
        o.set("comment", Json::string(d.comment));
        o.set("updated_utc", Json::string(d.updated.empty() ? utc_iso() : d.updated));
    } else if (at >= 0) {                                 /* remove: kept under "removed" with the time */
        Json o = list.a[(size_t)at];
        o.set("removed_utc", Json::string(utc_iso()));
        removed.push(o);
        list.a.erase(list.a.begin() + at);
    }
    if (!write_atomic(path, doc.dump(true))) { err = "cannot write " + path; return DEFECT_RETRY; }
    now = list_of(doc);
    return DEFECT_WRITTEN;
}

int defects_selftest(const std::string &scratch)
{
    int fails = 0;
    auto check = [&](bool ok, const char *what) {
        if (!ok) { std::fprintf(stderr, "  defects: FAIL %s\n", what); fails++; }
    };
    check(defect_kind("holes") == 0 && defect_kind("worms") == 1 && defect_kind("distortion") == 2 && defect_kind("other") == 3,
          "the four kinds");
    check(defect_kind("Holes") == -1 && defect_kind("") == -1, "other words are no kind");
    /* a rectangle across a flip_lr piece: the part inside is mirrored in the crop frame and on the sheet */
    std::vector<Turn> turns{{10, 0, 20, 50, TURN_FLIP_LR, 1}};
    Gray8 valid;
    valid.w = 40; valid.h = 50;
    valid.px.assign((size_t)valid.w * valid.h, 0);
    for (int y = 0; y < 50; y++) for (int x = 15; x < 20; x++) valid.px[(size_t)y * valid.w + x] = 255;
    std::vector<Fragment> frags(2);
    frags[0].piece = 0; frags[0].crop = Box{0, 0, 10, 50}; frags[0].u0 = 100; frags[0].v0 = 200; frags[0].u1 = 110; frags[0].v1 = 250;
    frags[1].piece = 1; frags[1].crop = Box{10, 0, 20, 50}; frags[1].u0 = 300; frags[1].v0 = 200; frags[1].u1 = 310; frags[1].v1 = 250;
    frags[1].closeup = "cu20261025T000000Z";
    Defect d;
    d.display = Box{5, 2, 15, 6};
    measure_defect(d, turns, valid, frags);
    bool mirrored = false;
    for (const Box &b : d.crop) mirrored = mirrored || (b.x0 == 15 && b.x1 == 20 && b.y0 == 2 && b.y1 == 6);
    check(d.crop.size() == 2 && mirrored, "crop rects through the view turn");
    check(d.papyrus_px == 5 * 4, "papyrus inside (the mirrored part is on valid papyrus)");
    check(d.pieces == std::vector<int>{0, 1} && d.source.size() == 2, "pieces");
    bool sheet = false;
    for (const Defect::Src &s : d.source)
        sheet = sheet || (s.piece == 1 && s.closeup == "cu20261025T000000Z" && s.rect.x0 == 305 && s.rect.x1 == 310 && s.rect.y0 == 202);
    check(sheet, "sheet rects through the fragments");
    /* the picture: enlarged, the rectangle's own pixels as shown (through the turn), outlined just outside */
    Gray8 shown;
    shown.w = 40; shown.h = 50;
    shown.px.resize((size_t)shown.w * shown.h);
    for (int y = 0; y < 50; y++) for (int x = 0; x < 40; x++) shown.px[(size_t)y * 40 + x] = (uint8_t)(x * 5 + y);
    DefectPicture pic;
    check(defect_picture(shown, turns, Box{12, 10, 18, 20}, 0, pic), "a picture");
    const int up = kDefectPictureMin / 50;               /* the whole 40 x 50 line is the context: x5 */
    check(pic.w == 40 * up && pic.h == 50 * up && pic.rect.x0 == 0 && pic.rect.y1 == 50, "the picture's size and context");
    if (pic.w == 40 * up && pic.h == 50 * up) {
        const uint8_t *p = &pic.rgb[((size_t)(12 * up) * pic.w + 13 * up) * 3];      /* display (13, 12) = crop (16, 12) */
        check(p[0] == 16 * 5 + 12 && p[1] == p[0] && p[2] == p[0], "the rectangle's pixels through the turn");
        const uint8_t *e = &pic.rgb[((size_t)(15 * up) * pic.w + 12 * up - 1) * 3];  /* just left of x0 */
        uint8_t c[3];
        defect_colour(0, c);
        check(e[0] == c[0] && e[1] == c[1] && e[2] == c[2], "the outline just outside");
        const uint8_t *in = &pic.rgb[((size_t)(15 * up) * pic.w + 12 * up) * 3];     /* x0 itself: as shown */
        check(in[0] == in[1] && in[1] == in[2], "the rectangle's edge pixels are not painted");
    }
    Gray8 big;
    big.w = 5000; big.h = 300;
    big.px.assign((size_t)big.w * big.h, 77);
    check(defect_picture(big, {}, Box{100, 100, 4900, 200}, 2, pic) && std::max(pic.w, pic.h) <= kDefectPictureMax &&
          pic.rgb[((size_t)(pic.h / 2) * pic.w + pic.w / 2) * 3] == 77, "a long rectangle shrinks to the cap");
    check(!defect_picture(big, {}, Box{10, 10, 10, 20}, 0, pic), "no picture of an empty rectangle");
    /* the file: add, an agent's edits kept, update, remove, idempotence, a broken file never overwritten, the lock */
    const std::string ws = join_path(scratch, "defects_ws");
    make_dirs(ws);
    remove_file(defects_path(ws));
    std::vector<Defect> now;
    std::string err;
    check(defects_load(ws, now, err) && now.empty(), "no file: no defects");
    d.id = "d20261025T120000000000Z";
    d.category = "holes";
    d.comment = "two holes\nleft of the fold";
    d.created = "2026-10-25T12:00:00+00:00";
    d.region = "R1";
    d.voxel_um = 9.362;
    d.view = Json::object();
    d.view.set("shown", Json::string("the TIFF view"));
    d.picture = "defects/" + d.id + ".png";
    d.picture_rect = Box{0, 0, 40, 50};
    DefectOp add;
    add.kind = DEFECT_ADD;
    add.d = d;
    DefectPicture small;
    defect_picture(shown, turns, d.display, 0, small);
    add.picture = std::make_shared<DefectPicture>(small);
    check(defects_apply(ws, add, now, err) == DEFECT_WRITTEN && now.size() == 1, "add");
    check(file_exists(join_path(ws, d.picture)), "the picture written beside the record");
    check(defects_apply(ws, add, now, err) == DEFECT_WRITTEN && now.size() == 1, "an add applied twice is one defect");
    std::string text;
    Json doc;
    check(read_file(defects_path(ws), text) && !orch::json_parse(text, doc) && doc.str("schema") == "annotator-defects-v1" &&
          doc.get("fields") && doc.get("categories") && doc.get("categories")->a.size() == 4, "the file describes itself");
    {   /* an agent: a status on the defect, a defect of its own, a member of the file */
        Json *list = doc.get("defects");
        if (list && !list->a.empty()) list->a[0].set("status", Json::string("seen by an agent"));
        Json mine = Json::object();
        mine.set("id", Json::string("dAGENT"));
        mine.set("category", Json::string("worms"));
        mine.set("region", Json::string("R2"));
        if (list) list->push(mine);
        doc.set("agent_note", Json::string("kept"));
        write_atomic(defects_path(ws), doc.dump(true));
    }
    DefectOp upd;
    upd.kind = DEFECT_UPDATE;
    upd.d.id = d.id;
    upd.d.category = "distortion";
    upd.d.comment = "a fold, not holes";
    check(defects_apply(ws, upd, now, err) == DEFECT_WRITTEN && now.size() == 2, "update");
    check(read_file(defects_path(ws), text) && !orch::json_parse(text, doc) && doc.str("agent_note") == "kept", "the file's own members kept");
    const Defect *u = nullptr;
    for (const Defect &x : now) if (x.id == d.id) u = &x;
    check(u && u->category == "distortion" && u->comment == "a fold, not holes" && !u->updated.empty() &&
          u->raw.str("status") == "seen by an agent" && u->display.x1 == 15, "the update keeps the agent's status and the rectangle");
    check(std::any_of(now.begin(), now.end(), [](const Defect &x) { return x.id == "dAGENT" && x.category == "worms"; }),
          "the agent's defect kept");
    DefectOp rem;
    rem.kind = DEFECT_REMOVE;
    rem.d.id = d.id;
    check(defects_apply(ws, rem, now, err) == DEFECT_WRITTEN && now.size() == 1 && now[0].id == "dAGENT", "remove");
    check(defects_apply(ws, rem, now, err) == DEFECT_WRITTEN && now.size() == 1, "a remove applied twice");
    check(read_file(defects_path(ws), text) && !orch::json_parse(text, doc) && doc.get("removed") && doc.get("removed")->a.size() == 1 &&
          !doc.get("removed")->a[0].str("removed_utc").empty() && doc.get("removed")->a[0].str("status") == "seen by an agent",
          "the removed defect kept with its time");
    check(defects_apply(ws, upd, now, err) == DEFECT_GONE, "an update of a removed defect is gone");
    /* a round trip of the record */
    Defect back = defect_from(defect_json(d));
    check(back.id == d.id && back.comment == d.comment && back.crop.size() == 2 && back.source.size() == 2 &&
          back.source[0].closeup == d.source[0].closeup && back.source[1].closeup == d.source[1].closeup &&
          back.source[0].rect.x0 == d.source[0].rect.x0 && back.display.x0 == 5 && back.picture == d.picture &&
          back.view.str("shown") == "the TIFF view" && std::fabs(back.voxel_um - 9.362) < 1e-9, "a record's round trip");
    Defect turned = d;
    turned.source[0].turn.rot = 90;
    turned.source[0].turn.flip = true;
    back = defect_from(defect_json(turned));
    check(back.source[0].turn.rot == 90 && back.source[0].turn.flip && back.source[1].turn.identity(), "a turned fragment's sheet rect keeps its turn");
    /* a file that does not parse: never overwritten */
    const std::string broken = "{\"defects\": [{\"id\": \"x\"";
    write_atomic(defects_path(ws), broken);
    DefectOp again = add;
    again.d.id = "d20261025T120001000000Z";
    check(defects_apply(ws, again, now, err) == DEFECT_RETRY && read_file(defects_path(ws), text) && text == broken &&
          err.find("not overwritten") != std::string::npos, "a broken file is not overwritten");
    check(!defects_load(ws, now, err), "a broken file does not load");
    /* the lock held by another writer (scripts/ink/workspace_lock.py locked() takes the same byte lock) */
    remove_file(defects_path(ws));
    FileLease other;
    check(other.open(join_path(join_path(ws, "defects"), "write.lock"), true), "another writer's lock");
    check(defects_apply(ws, again, now, err, 60) == DEFECT_RETRY && err.find("holds") != std::string::npos && !file_exists(defects_path(ws)),
          "a held lock: retried, nothing written");
    other.close();
    check(defects_apply(ws, again, now, err, 60) == DEFECT_WRITTEN && now.size() == 1, "the lock released: written");
    std::fprintf(stderr, "  ann_defects selftest: %s\n", fails ? "FAIL" : "ok");
    return fails;
}

}  // namespace ann
