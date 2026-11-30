#ifndef SI_BUSTED_H
#define SI_BUSTED_H

/* si_busted -- the busted-area log (user 2026-10-13: "let me dump areas that are busted and why to a text file so that
 * I can just refer them to claude agents for debugging/inspection").
 *
 * Key B in spiral_inspector.exe asks for a category and a reason, then appends one entry to <log>.md (for people and
 * agents: every coordinate frame, the sheet / piece / annotator line / page, the mesh face, TM3R's mask decisions with
 * the stack itself, the files, the command that reopens the view) and one JSON line to <log>.jsonl (for tools), and
 * saves a screenshot beside them (<log dir>/busted/<id>.png). Entries are never rewritten: a correction is a new entry. */

#include "si_data.h"
#include "si_turnmask.h"

#include <string>
#include <vector>

namespace si {

extern const char *const kBustedCategories[];
extern const int kBustedCategoryCount;

struct BustedEntry {
    std::string id, utc, category, reason;
    int z = 0;
    double cur_y = 0, cur_x = 0;                     /* the cursor */
    double axis_y = 0, axis_x = 0, r_axis = 0, ang_deg = 0;
    bool on_mesh = false;
    double mz = 0, my = 0, mx = 0, mdist = 0;        /* the mesh point (its cut: z + 0.01, z + 0.5 on a cube face) */
    double u = 0, v = 0;
    long long row = 0, col = 0;
    int chart = -1;
    uint32_t face = 0;
    float n[3] = {0, 0, 0};
    bool normal_ok = false, reversed = false;
    double inward_dot = 0;
    SheetWhere where;
    bool has_mask = false;
    TurnColumn mask;
    uint8_t stack[TM_MAX_D] = {0};
    int depth = 21, kc = 10;
    bool has_ct = false;
    float ct[TM_MAX_D] = {0};
    float ct_r = 0;
    double zoom = 1;
    std::string screenshot;
    uint8_t ct_value = 0;
    int pred_fixed = -1, pred_f0 = -1;
};

/* the next free id (B0001, ...) given the .jsonl beside the .md */
std::string busted_next_id(const std::string &jsonl);
std::string busted_markdown(const BustedEntry &e, const Dataset &ds, const TurnParams &tp);
std::string busted_json(const BustedEntry &e, const Dataset &ds);
/* the header written once when the .md is created */
std::string busted_header(const Dataset &ds);

struct BustedListItem {
    std::string id, utc, category, reason;
    int z = 0;
    double y = 0, x = 0;
};
std::vector<BustedListItem> busted_list(const std::string &jsonl);

int busted_selftest(const std::string &scratch);

}  // namespace si

#endif
