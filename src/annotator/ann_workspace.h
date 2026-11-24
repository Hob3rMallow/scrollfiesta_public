#ifndef ANN_WORKSPACE_H
#define ANN_WORKSPACE_H

/* ann_workspace -- the annotation workspace (readerv2_annotate.py's workspace.json): its regions (one strip line
 * each: size, layer depth, scroll, note, how it is shown -- a 0/180 rotation of the view and pieces turned in place
 * -- and its verify / no-train outlines), each region's ink maps (maps/catalog.json + ft_maps/*.tif), and the stamps
 * that tell the app a sheet or a map arrived without a restart. */

#include <cstdint>
#include <string>
#include <vector>

namespace ann {

enum TurnKind { TURN_NONE = 0, TURN_FLIP_LR = 1, TURN_FLIP_UD = 2, TURN_ROT180 = 3 };

struct Turn { int x0 = 0, y0 = 0, x1 = 0, y1 = 0, t = TURN_NONE, piece = -1; };
struct Box { int x0 = 0, y0 = 0, x1 = 0, y1 = 0; };

struct MapItem {
    std::string id;                       /* "map:<stem>" | "ft:<stem>" (the explorer's overlay ids) */
    std::string path, group, label;
    std::string scale;                    /* "ink9um" | "prob": recorded only; since 2026-11-02 every map is drawn at its own levels
                                           * (the ink display of record), so the 0.25..0.75 label-smoothing window is gone */
};

struct Region {
    std::string name, dir, scroll, note, sheet, box;
    std::string scroll_group;             /* optional browsing group; scroll remains the model/physical identity */
    const std::string &display_scroll() const { return scroll_group.empty() ? scroll : scroll_group; }
    int width = 0, height = 0, depth = 0, centre = 0, line = -1;
    int rotate = 0;                       /* the whole view turned 0 or 180 degrees */
    std::string view_note;
    std::vector<Turn> turns;              /* pieces shown turned in place; data and labels keep the crop frame */
    std::string verify_name, no_train_name;
    std::vector<Box> verify, no_train;    /* crop px */
    /* a close-up PREVIEW (scripts/first_letters/closeup_splice.py): the strip as it would be with the close-up packed
     * in; read-only, never trained on; accepted or discarded under Close-ups. Empty for every other region. */
    std::string preview_id, preview_line;
    std::string exploration_id;
    int exploration_revision = 0;
    bool exploration_draft = false;
    bool pipeline_readonly = false;
    std::string pipeline_kind, pipeline_source, comparison;
    Box preview_rect;                     /* the box on preview_line, crop px */
    /* where the region's crop sits on its sheet's page (workspace.json "page_box" [x, y, w, h]); a close-up and its
     * snapped draft share one page, so this lines their previews up pixel for pixel (2026-11-05) */
    bool has_page = false;
    long long page_x = 0, page_y = 0;
};

struct Workspace {
    std::string dir, title, hint, surface_note, base_model_label;
    std::string ft_script;                /* repo-relative, e.g. scripts/ink/readerv2_annotate.py */
    std::vector<std::string> ft_args;     /* e.g. ["run"] */
    std::vector<Region> regions;
    uint64_t stamp = 0, size = 0;         /* workspace.json when loaded */
    const Region *find(const std::string &name) const;
    std::vector<std::string> scrolls() const;
    std::vector<std::string> source_scrolls() const;
};

bool workspace_load(const std::string &dir, Workspace &ws, std::string &err);
bool workspace_changed(const Workspace &ws);
std::vector<MapItem> region_maps(const Region &r);
uint64_t region_maps_stamp(const Region &r);
/* the checkpoint that made a region's base map (2026-10-13, user: "make sure the annotator labels models as what they
 * are"): region.json checks.base_sha256, named from the repo's model lists (configs\ink\readerv2_annotate.json model /
 * model_by_scroll: 'label'; configs\ink\region_ink_all_models.json models: 'id'); "" when none is recorded. Reads
 * files: off the UI thread. */
std::string region_base_model(const std::string &root, const std::string &region_dir);
/* its short name, the label up to " (": "TM3 (G12k, turn-masked both sides)" -> "TM3" */
std::string base_model_short(const std::string &model);
/* a screen (turned) pixel <-> its crop pixel; turns are involutions, so one function serves both ways */
void turn_point(const std::vector<Turn> &turns, int &x, int &y);
/* the repository root: the first folder above the executable holding configs\ink\readerv2_annotate.json */
std::string find_repo_root();
/* the annotation config this machine uses (2026-10-13, the toolchain port; = scripts/toolchain_env.py config_file):
 * the file RV2A_CONFIG names, else configs\ink\readerv2_annotate.local.json (gitignored: a new box's own workspace and
 * sheets) when it exists, else the tracked configs\ink\readerv2_annotate.json (SPICYBOY's live workspace) */
std::string annotate_config_path(const std::string &root);
/* the workspace folder named by that config ("workspace", repo-relative or absolute) */
bool workspace_dir_from_config(const std::string &root, std::string &dir, std::string &err);

int workspace_selftest(const std::string &scratch_dir);

}  // namespace ann

#endif
