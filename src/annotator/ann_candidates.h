#ifndef ANN_CANDIDATES_H
#define ANN_CANDIDATES_H

/* ann_candidates -- the First Letters submission candidates drawn in the annotator (user 2026-10-07: "give me an
 * annotation tool in there for setting the candidate submission square. make sure it also records its actual
 * physical dimensions (i.e. to ensure we clear the 4cm^2 bar); and then to remove it if I change my mind").
 *
 * The rule (First Letters, fetched 2026-10-04): ">= 10 legible letters within a single 4 cm^2 area" -- the area is a
 * MAXIMUM. A candidate is a rectangle on one line, drawn in the display frame (pieces turned); it is recorded with
 * the same pixels in the crop frame (a turned piece mirrors its part), its size in mm and its area in cm^2 at the
 * scan's voxel size (one sheet pixel = one voxel, as the claim windows of 2026-10-04: 4,515 px = 39.0 mm at
 * 8.64 um), the papyrus inside it (valid pixels), the pieces it covers and their rectangles on the sheet canvas (the
 * coordinates a submission and a later no-train area are written in). WS/submission_candidates.json holds them;
 * a removed candidate moves to its "removed" list with the time. */

#include "ann_io.h"
#include "ann_turn.h"
#include "ann_workspace.h"
#include "ann_area.h"
#include <cmath>
#include <limits>

#include <string>
#include <vector>

namespace ann {

const double kFirstLettersMaxCm2 = 4.0;

struct Fragment {
    int piece = -1; Box crop; int u0 = 0, v0 = 0; std::string closeup;
    int u1 = 0, v1 = 0;                                 /* the source rect's end (its block is v1 - v0 x u1 - u0) */
    FragTurn turn;                                      /* the crop is the source block turned (ann_turn.h) */
    std::string component;                              /* display identity; source piece is unchanged */
    int selection = std::numeric_limits<int>::min();
};
/* a crop-frame rectangle of f -> its sheet rectangle (through the turn) */
inline Box fragment_source_box(const Fragment &f, const Box &crop_sub)
{
    Box s;
    turn_rect_to_source(f.turn, f.crop.x0, f.crop.y0, f.u0, f.v0, f.v1 - f.v0, f.u1 - f.u0,
                        crop_sub.x0, crop_sub.y0, crop_sub.x1, crop_sub.y1, s.x0, s.y0, s.x1, s.y1);
    return s;
}
/* a continuous crop-frame point of f -> the sheet point (through the turn) */
inline void fragment_point_to_source(const Fragment &f, double x, double y, double &u, double &v)
{
    turn_point_to_source(f.turn, x - f.crop.x0, y - f.crop.y0, f.v1 - f.v0, f.u1 - f.u0, u, v);
    u += f.u0; v += f.v0;
}
inline int fragment_selection(const Fragment &f)
{ return f.selection == std::numeric_limits<int>::min() ? f.piece : f.selection; }
inline std::string fragment_label(const Fragment &f)
{ return f.component.empty() ? (f.piece < 0 ? "Close-up" : "Piece " + std::to_string(f.piece))
                             : "Close-up part " + std::to_string(-f.selection-1); }
bool load_fragments(const std::string &region_dir, std::vector<Fragment> &out, std::string &err);

struct Candidate {
    std::string id, region, scroll, sheet, box, created, note, voxel_source;
    Box display;                                          /* as drawn: [x0, x1) x [y0, y1), display frame */
    std::vector<Box> crop;                                /* the same pixels in the crop frame */
    double voxel_um = 0;
    int width_px = 0, height_px = 0;
    double width_mm = 0, height_mm = 0, area_cm2 = 0;
    long long papyrus_px = 0;
    double papyrus_cm2 = 0;
    std::vector<int> pieces;
    struct Src { int piece = -1; Box rect; };
    std::vector<Src> source;                              /* rectangles on the sheet canvas, per piece */
    AreaPolygon polygon, letters, crop_letters;          /* perimeter, manual pins, and pins on the unturned image */
    std::vector<AreaPolygon> crop_polygons;               /* exact perimeter parts after display turns */
    struct PolySrc { int piece = -1; AreaPolygon polygon; };
    std::vector<PolySrc> source_polygons;
    std::string replaces_id;
    int letters_inside = 0;                               /* inside perimeter AND valid papyrus at save */
    bool within_rule() const { return std::isfinite(voxel_um) && voxel_um > 0 && std::isfinite(area_cm2)
        && area_cm2 > 0 && area_cm2 <= kFirstLettersMaxCm2; }
    bool beauty_ready() const { return !polygon.empty() && within_rule() && letters_inside >= 10; }
};

/* the crop-frame rectangles of a display-frame rectangle (the part inside a turned piece is mirrored there) */
std::vector<Box> display_to_crop_rects(const Box &d, const std::vector<Turn> &turns);
/* sizes, areas, papyrus, pieces and sheet rectangles of c (c.display, c.crop and c.voxel_um set) */
void measure_candidate(Candidate &c, const Gray8 &valid, const std::vector<Fragment> &frags);
/* Validates and measures a non-box area. Unknown scale, crossing perimeters and
   areas above 4 cm2 cannot be saved. Letter markers are manual reading aids. */
bool measure_polygon_candidate(Candidate &c, const Gray8 &valid, const std::vector<Fragment> &frags,
                               const std::vector<Turn> &turns, std::string &why);

/* The store changes in memory; the app writes snapshot() on a worker thread. 2026-10-08: a remove saved on the UI
 * thread froze the annotator -- the 20 KB write took 27 s (and its rename never came back) while the box's jobs filled
 * D:'s write cache; the user saw an infinite loop. */
class CandidateStore {
public:
    bool load(const std::string &ws_dir, std::string &err);   /* reads the file: a worker thread's job */
    void add(const Candidate &c);
    bool remove(const std::string &id, std::string &err);
    std::string snapshot() const;                         /* the file's whole text as the store is now */
    bool save(std::string &err) const;                    /* snapshot() written here and now (tests, tools) */
    const std::vector<Candidate> &list() const { return items_; }
    const std::string &path() const { return path_; }
private:
    std::string path_;
    std::vector<Candidate> items_;
    std::string removed_json_;                            /* the "removed" array, kept verbatim */
};

/* a scroll's scan voxel size (um): configs/ink/readerv2_annotate.json "scroll_voxel_um" {scroll: um}, else the
 * single "voxel_um" the region jobs of that scroll agree on (configs/region_jobs/*.json); 0 when unknown */
double scroll_voxel_um(const std::string &repo_root, const std::string &scroll, std::string &source);

int candidates_selftest(const std::string &scratch_dir);

}  // namespace ann

#endif
