#ifndef ANN_WORKFLOW_H
#define ANN_WORKFLOW_H

#include "ann_candidates.h"
#include "../orchestrator/orch_json.h"

namespace ann {

Box workflow_piece_box(const std::vector<Fragment> &pieces, int piece, int width, int height);
std::vector<Box> workflow_display_boxes(const Box &crop, const std::vector<Turn> &turns);

struct CompareAnchor { double x=0,y=0,bx=0,by=0,depth=0,sign=1; };
struct ComparePoint { double x=0,y=0,depth=0,sign=1,scale=1; bool rotate=false; };
struct CompareData {
    std::string before, after;
    int spacing=64, unresolved=0;
    /* a close-up and its snapped draft side by side (2026-11-05, the user: "I need them *side by side* in the annotator,
     * and it should let me accept one or the other"): the same box on the same page, so a point of the after preview is
     * the before preview's point moved by the difference of their page origins (no anchors, no comparison job) */
    bool translate=false;
    double dx=0, dy=0;
    std::vector<CompareAnchor> anchors;
    std::vector<Box> added, lost, annotations;
    bool load(const std::string &path, std::string &err);
    bool map(double x, double y, ComparePoint &out) const;
};

int workflow_selftest(const std::string &scratch);
/* scripts/ink/chart_turn.py turn: a chart (strip piece) of a sheet turned rot degrees clockwise (and mirrored when
 * flip), the sheet re-packed, its lines rebuilt with their maps and labels projected (2026-10-24, the user: "specify
 * that a given chart in a sheet is the wrong orientation and must be rotated 90 degrees (and then all charts in the
 * sheet should shuffle to make room for it)") */
orch::Json chart_turn_job(const std::string &root, const std::string &sheet, int piece, int rot, bool flip);

orch::Json handoff_job(const std::string &root, const std::string &workspace, const std::string &config,
                      const std::string &action, const std::string &path, const std::string &lines,
                      const std::string &result);
}
#endif
