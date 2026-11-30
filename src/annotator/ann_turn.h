#ifndef ANN_TURN_H
#define ANN_TURN_H

/* A line fragment's turn (2026-10-24, the user: "specify that a given chart in a sheet is the wrong orientation and
 * must be rotated 90 degrees (and then all charts in the sheet should shuffle to make room for it)").
 *
 * region.json fragment: {"crop": [c0, r0, c1, r1], "source": [s0, t0, s1, t1], "turn": {"rot": 0|90|180|270,
 * "flip": bool}}. The source block (rows t0..t1, columns s0..s1) is mirrored left-right when flip, then turned rot
 * degrees clockwise, and that is the crop block: for rot 90 / 270 the crop is (s1 - s0) rows by (t1 - t0) columns.
 * No "turn" = the identity (every pack built before 2026-10-24). The Python side is scripts/ink/fragment_turn.py;
 * the two agree pixel for pixel (its tests, and view_selftest here). */

#include <cmath>
#include <string>

#include "../orchestrator/orch_json.h"

namespace ann {

struct FragTurn {
    int rot = 0;                                      /* 0, 90, 180, 270: clockwise, after the flip */
    bool flip = false;                                /* mirror left-right first */
    bool identity() const { return rot == 0 && !flip; }
    bool swaps() const { return rot == 90 || rot == 270; }
    bool operator==(const FragTurn &o) const { return rot == o.rot && flip == o.flip; }
};

/* the fragment's "turn" member: absent or null = identity; an object {rot, flip}; or one of the display's names
 * (rot180, flip_lr, flip_ud). false: not a turn (err says why). */
inline bool parse_turn(const orch::Json *t, FragTurn &out, std::string &err)
{
    out = FragTurn();
    if (!t || t->type == orch::Json::Null) return true;
    if (t->type == orch::Json::String) {
        if (t->s == "none") return true;
        if (t->s == "rot180") { out.rot = 180; return true; }
        if (t->s == "flip_lr") { out.flip = true; return true; }
        if (t->s == "flip_ud") { out.rot = 180; out.flip = true; return true; }
        err = "unknown turn \"" + t->s + "\"";
        return false;
    }
    if (t->type != orch::Json::Object) { err = "a turn is an object {rot, flip}"; return false; }
    double r = t->num("rot", 0);
    if (!std::isfinite(r) || std::floor(r) != r) { err = "turn rot is not a whole number"; return false; }
    long long ri = ((long long)r % 360 + 360) % 360;
    if (ri % 90) { err = "turn rot " + std::to_string((long long)r) + " is not a multiple of 90"; return false; }
    out.rot = (int)ri;
    out.flip = t->flag("flip", false);
    return true;
}

/* (rows, cols) of the turned block of a (h, w) source block */
inline void turned_size(const FragTurn &t, int h, int w, int &th, int &tw)
{
    if (t.swaps()) { th = w; tw = h; } else { th = h; tw = w; }
}

/* source-local pixel (u, v) of a (h, w) block -> crop-local (x, y) */
inline void turn_pixel_to_crop(const FragTurn &t, int u, int v, int h, int w, int &x, int &y)
{
    if (t.flip) u = w - 1 - u;
    switch (t.rot) {
    case 90: x = h - 1 - v; y = u; break;                 /* clockwise: the top-left corner goes to the top-right */
    case 180: x = w - 1 - u; y = h - 1 - v; break;
    case 270: x = v; y = w - 1 - u; break;                /* the top-left corner goes to the bottom-left */
    default: x = u; y = v; break;
    }
}

/* crop-local pixel (x, y) -> source-local (u, v) of the (h, w) source block: the inverse of turn_pixel_to_crop */
inline void turn_pixel_to_source(const FragTurn &t, int x, int y, int h, int w, int &u, int &v)
{
    switch (t.rot) {
    case 90: u = y; v = h - 1 - x; break;
    case 180: u = w - 1 - x; v = h - 1 - y; break;
    case 270: u = w - 1 - y; v = x; break;
    default: u = x; v = y; break;
    }
    if (t.flip) u = w - 1 - u;
}

/* the same for a continuous crop point (pixel i covers [i, i + 1)): the block's edges map to edges */
inline void turn_point_to_source(const FragTurn &t, double x, double y, int h, int w, double &u, double &v)
{
    switch (t.rot) {
    case 90: u = y; v = (double)h - x; break;
    case 180: u = (double)w - x; v = (double)h - y; break;
    case 270: u = (double)w - y; v = x; break;
    default: u = x; v = y; break;
    }
    if (t.flip) u = (double)w - u;
}

/* a crop-frame rectangle [x0, x1) x [y0, y1) of a fragment (crop origin c0, r0; source origin u0, v0; source block
 * h x w) -> its source rectangle [su0, su1) x [sv0, sv1) (a turn maps rectangles to rectangles: the bounds of the
 * corner pixels) */
inline void turn_rect_to_source(const FragTurn &t, int c0, int r0, int u0, int v0, int h, int w,
                                int x0, int y0, int x1, int y1, int &su0, int &sv0, int &su1, int &sv1)
{
    const int xs[4] = {x0, x1 - 1, x0, x1 - 1}, ys[4] = {y0, y0, y1 - 1, y1 - 1};
    su0 = sv0 = 1 << 30;
    su1 = sv1 = -(1 << 30);
    for (int k = 0; k < 4; k++) {
        int u = 0, v = 0;
        turn_pixel_to_source(t, xs[k] - c0, ys[k] - r0, h, w, u, v);
        u += u0; v += v0;
        if (u < su0) su0 = u;
        if (v < sv0) sv0 = v;
        if (u + 1 > su1) su1 = u + 1;
        if (v + 1 > sv1) sv1 = v + 1;
    }
}

}  // namespace ann

#endif
