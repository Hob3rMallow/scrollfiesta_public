#ifndef ANN_DEFECTS_H
#define ANN_DEFECTS_H

/* ann_defects -- defects the user marks on a line (user 2026-10-25: "We need a way to get defects labelled from the
 * annotator. Add a new defect tool (d) and let me choose from "holes", "worms", "distortion", "other", and optionally
 * add comments when I complete drawing the rectangle containing the defect. Defects should be readable by agents.").
 *
 * D toggles the tool; a rectangle dragged on the line asks what the defect is (one of kDefectKindNames) and for an
 * optional comment. A defect is recorded with the same pixels in every frame an agent may start from: the line as drawn
 * (pieces turned), the region pack's crop frame (sheet_ct.tif, valid.png, the label masks, the stack) and, per piece,
 * the sheet canvas (region.json fragments, through each fragment's turn); with its size, the view on screen and a
 * picture of what the user saw (<ws>/defects/<id>.png). <ws>/defects.json holds them and says what its fields mean
 * (schema annotator-defects-v1); a removed defect moves to its "removed" list with the time.
 *
 * The file is shared: another annotator or an agent may write it. Each change (add, update, remove) is applied to the
 * file as it is on disk at that moment, under <ws>/defects/write.lock (the byte lock of scripts/ink/workspace_lock.py
 * locked()), on the app's saver thread, never the UI thread. Members of a record this app does not write (an agent's
 * "status", say) are kept; a file that does not parse is never overwritten; applying a change twice is harmless. */

#include "ann_candidates.h"
#include "ann_io.h"
#include "ann_workspace.h"
#include "../orchestrator/orch_json.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ann {

constexpr int kDefectKinds = 4;
extern const char *const kDefectKindNames[kDefectKinds];  /* "holes", "worms", "distortion", "other": the file's words */
int defect_kind(const std::string &name);                  /* its index, -1 for any other word */
void defect_colour(int kind, uint8_t rgb[3]);              /* the canvas's and the picture's colour of a kind */
constexpr int kDefectMinPx = 4;                            /* a smaller drag is a click, not a rectangle */
constexpr int kDefectPictureMax = 1024;                    /* px: a picture's long side at most (box-averaged) */
constexpr int kDefectPictureMin = 256;                     /* px: a smaller picture is enlarged by a whole factor */

struct Defect {
    std::string id, category, comment, created, updated;
    std::string region, scroll, sheet, box, region_dir;  /* the line (workspace.json region) and its pack folder */
    std::string preview, exploration;                    /* the close-up preview / exploration canvas it is on */
    int line = -1;                                       /* the strip line's index (-1: not a strip line) */
    Box display;                                         /* as drawn: [x0, x1) x [y0, y1), display frame */
    std::vector<Box> crop;                               /* the same pixels in the crop frame (a turned piece mirrors) */
    struct Src { int piece = -1; std::string closeup; FragTurn turn; Box rect; };
    std::vector<Src> source;                             /* the same pixels on the sheet canvas, per piece */
    std::vector<int> pieces;
    double voxel_um = 0;                                 /* one line pixel = one scan voxel; 0 = unknown */
    std::string voxel_source;
    long long papyrus_px = 0;                            /* valid.png pixels inside */
    orch::Json view;                                     /* what was on screen when it was drawn */
    std::string picture;                                 /* workspace-relative PNG, "" = none */
    Box picture_rect;                                    /* the display-frame pixels the picture shows */
    orch::Json raw;                                      /* the record as last read (members this app does not write) */
};

/* crop rects, sheet rects, pieces and papyrus of d (d.display set; turns: the region's view turns) */
void measure_defect(Defect &d, const std::vector<Turn> &turns, const Gray8 &valid, const std::vector<Fragment> &frags);

/* the picture of a rectangle for agents: the view shown (crop frame) around it with half its size of context each side
 * (32 px at least), in the display frame, at most kDefectPictureMax px long (box-averaged), smaller ones enlarged by a
 * whole factor; RGB, the rectangle outlined just outside itself in its kind's colour (its own pixels as shown).
 * Bounded work (at most 16 samples per picture pixel): it runs on the UI thread, where the view is. */
struct DefectPicture { int w = 0, h = 0; std::vector<uint8_t> rgb; Box rect; };
bool defect_picture(const Gray8 &shown, const std::vector<Turn> &turns, const Box &display, int kind, DefectPicture &out);

std::string defects_path(const std::string &ws_dir);       /* <ws>/defects.json */
/* the file's defects: true with none when there is no file; false + err when it cannot be read or does not parse */
bool defects_load(const std::string &ws_dir, std::vector<Defect> &out, std::string &err);

enum DefectOpKind { DEFECT_ADD, DEFECT_UPDATE, DEFECT_REMOVE };
struct DefectOp {
    DefectOpKind kind = DEFECT_ADD;
    Defect d;                                            /* ADD: the record; UPDATE: id, category, comment, updated;
                                                            REMOVE: id */
    std::shared_ptr<const DefectPicture> picture;        /* ADD: written to d.picture before the record */
};
enum DefectResult { DEFECT_WRITTEN, DEFECT_RETRY, DEFECT_GONE };
/* op applied to the file as it is now, under the lock (waited for up to lock_wait_ms). WRITTEN: `now` = the file's
 * defects after it. RETRY: the lock is held elsewhere, the file cannot be read or does not parse (it is never
 * overwritten then), or it cannot be written; err says why. GONE: an update of a defect no longer in the file (removed
 * elsewhere); nothing written. */
DefectResult defects_apply(const std::string &ws_dir, const DefectOp &op, std::vector<Defect> &now, std::string &err,
                           int lock_wait_ms = 5000);

int defects_selftest(const std::string &scratch_dir);

}  // namespace ann

#endif
