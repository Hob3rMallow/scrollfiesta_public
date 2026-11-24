#ifndef IA_AUDIT_H
#define IA_AUDIT_H

/* ia_audit -- the ink audit's files, without a window (docs/inkaudit.md is the contract):
 *
 * A = the audit root: W\audit (a test points it elsewhere with INKAUDIT_TEST_AUDIT_DIR).
 *
 *   marks     A/marks/<run>/<region>_marks.jsonl: the user's false positive / false negative marks on one run's
 *             map, an append-only log ({t, id, kind, pts, radius 0, map_value, view} adds; {t, delete} removes),
 *             written on a writer thread (never the UI's);
 *   runs      W/finetune/rNN with a <scroll>/fold_all model: which ones the engine can replay (the stock recipe in
 *             the receipt) and which lines carry the run's map;
 *   requests  A/requests/<req>.json (atomic) + the orchestrator job spec of `inkinf.py explain`;
 *   results   A/results/<req>.status.json and <req>.<engine>.json, parsed into rows the panel lists;
 *   strokes   the run's labels_snapshot/<region>_edits.jsonl (what the run trained on), for jumping to a stroke. */

#include "../annotator/ann_io.h"
#include "../annotator/ann_labels.h"
#include "../orchestrator/orch_json.h"

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <set>
#include <vector>

namespace ia {

using ann::Run;
using orch::Json;

/* ---- marks ---- */
enum MarkKind { MARK_FP = 0, MARK_FN = 1 };
const char *kind_name(int k);                 /* "fp" | "fn" */

struct Mark {
    std::string id, t, region, run;
    int kind = MARK_FP;
    std::vector<Run> runs;                    /* crop frame, normalized */
    double map_value = -1;                    /* the run's map (/255) under the mark when drawn; -1 unknown */
    ann::Box box;
};

/* pixel runs <-> the contract's pts ([[x0, y], [x1, y], ...]) */
Json runs_to_pts(const std::vector<Run> &runs);
bool pts_to_runs_any(const Json &pts, std::vector<Run> &out);   /* unclipped (the engine's result footprints) */

std::string marks_path(const std::string &audit_dir, const std::string &run, const std::string &region);
/* the log replayed: adds in order, deletes by id */
bool marks_replay(const std::string &text, const std::string &run, const std::string &region, std::vector<Mark> &out,
                  std::string &err);
bool read_marks(const std::string &path, const std::string &run, const std::string &region, std::vector<Mark> &out,
                std::string &err);
std::string mark_add_line(const Mark &m);
std::string mark_delete_line(const std::string &id);
std::string new_mark_id();                    /* m<UTC compact with micros>Z, unique within the process */

/* one line's marks of one run, the log appended on a writer thread */
class MarkStore {
public:
    MarkStore() { writer_.start(); }
    ~MarkStore();
    /* loads (call off the UI thread); replaces what is held */
    bool load(const std::string &audit_dir, const std::string &run, const std::string &region, std::string &err);
    /* marks read elsewhere (a loader thread) installed without touching a file */
    void adopt(const std::string &audit_dir, const std::string &run, const std::string &region, std::vector<Mark> marks);
    const std::vector<Mark> &marks() const { return marks_; }
    void add(const Mark &m);
    bool remove(const std::string &id);
    void wait_writes() { writer_.wait_idle(); }
    std::string take_write_error();
    std::string run() const { return run_; }
    std::string region() const { return region_; }

private:
    void append(const std::string &line);
    bool write_pending(const std::string &path, int attempts);
    std::string ws_, run_, region_, path_;
    std::vector<Mark> marks_;
    ann::TaskQueue writer_;
    std::mutex err_mu_;
    std::map<std::string, std::string> pending_;  /* writer-owned, always tied to the original destination */
    std::string write_err_;
};

/* sub-folders of dir matching a wildcard (ann::list_dir lists files only) */
std::vector<std::string> list_subdirs(const std::string &dir, const std::string &pattern);

/* ---- exemplars (scripts/inkaudit/make_exemplar.py): extra lines in <audit>/exemplars/<name>/, outside workspace.json ---- */
struct Exemplar {
    ann::Region region;                       /* dir = the pack; no turns */
    std::string from_region;                  /* whose labels it shows: canvas (r, c) = from (r + dy, c + dx) */
    int dx = 0, dy = 0;
};
std::vector<Exemplar> load_exemplars(const std::string &audit_dir, std::string &err);

/* ---- runs ---- */
struct RunInfo {
    std::string name, scroll, started, note, recipe;
    std::string dir;                          /* the run's folder: W/finetune/<run>, or W/audit/runs/<run> */
    bool audit_run = false;                   /* made by the audit (inkinf.py loo: a leave-one-out run) */
    bool replayable = false;
    std::string why_not;                      /* the receipt's departures from the stock recipe */
    std::vector<std::string> regions_with_map;
};
/* every run of the workspace with a fold_all model, and the audit's own (audit_dir/runs: leave-one-out runs, which
 * the annotator never lists), newest first; map_region_names: the lines to look for maps on */
std::vector<RunInfo> list_runs(const std::string &ws_dir, const std::vector<std::string> &map_region_names,
                               const std::map<std::string, std::string> &region_dirs, const std::string &audit_dir = "");
std::string run_map_path(const std::string &region_dir, const std::string &region, const std::string &run);
/* the receipt's departures from readerv2_annotate.train's stock recipe (inkinf.standard_recipe_problems) */
std::vector<std::string> receipt_problems(const Json &receipt);

/* ---- requests ---- */
std::string new_request_id();                 /* a<yyyymmddThhmmss>Z_<4 hex> */
Json request_json(const std::string &id, const std::string &ws_dir, const std::string &run, const std::string &scroll,
                  const std::vector<Mark> &marks, const std::vector<std::string> &engines, int top);
/* gpu = the card the job asks for: the "explain" role of configs\machine.json (orch_machine.h; pro4000 on SPICYBOY,
 * never the annotation card), "any" without a machine file; the job locks whichever card it gets */
Json explain_job_spec(const std::string &root, const std::string &request_path, const std::string &id,
                      const std::string &run, size_t n_marks, const std::string &gpu);
std::string requests_dir(const std::string &audit_dir);
std::string results_dir(const std::string &audit_dir);

/* ---- closing the tool (user, 2026-10-08: "if the annotator closes, make sure it cleans its jobs") ---- */
struct OrchJobRef { int64_t id = 0; std::string state, name; };
/* the unfinished jobs to cancel: every one this window submitted (mine), and, when `orphans` (no other inkaudit
 * window is open), every other one an earlier window left behind; finished jobs never */
std::vector<int64_t> jobs_to_cancel(const std::vector<OrchJobRef> &jobs, const std::set<int64_t> &mine, bool orphans);
std::string request_of_job_name(const std::string &name);       /* "inkaudit: explain <id> (...)" -> <id>, else "" */
/* <results>/<id>.status.json for a request whose job the closing tool cancelled (parse_status reads it) */
std::string cancelled_status_json(const std::string &req_id, int64_t job, const std::string &why);

/* ---- results ---- */
struct Source {
    int rank = 0, index = -1, px = 0;
    std::string region, t, cls, overlay;
    double score = 0, painted = 0, ring = 0, tracin_head = 0;
    bool has_tracin_head = false;
    ann::Box bbox;
    bool has_bbox = false;
    std::vector<Run> runs;
};
struct QueryResult {
    std::string qid, region, kind;
    int px = 0;
    double map_value = -1, base_value = -1, tuned_value = -1, run_model_value = -1, explained = 0, residual = 0;
    bool has_residual = false;
    std::string validation_state, validation_message;
    double map_error = -1, replay_error = -1, conservation_error = -1, conservation_tolerance = -1;
    double first_order_total = 0;
    bool verified = false, inputs_verified = false;
    double toward_total = 0, against_total = 0, anchor = 0, weight_decay = 0;
    int n_toward = 0, n_against = 0;
    std::vector<Source> toward, against;
};
struct LooResult {
    std::string qid, region, engine, state, message, result_id;
    int64_t job = 0;
    int index = -1;
    double before = 0, after = 0, actual = 0, predicted = 0;
};
bool parse_loo(const std::string &text, std::vector<LooResult> &out, std::string &err);
struct EngineResult {
    std::string engine, run, note, result_id;
    std::vector<QueryResult> queries;
    double weights_rel_diff = -1, head_closure = -1;
};
struct Status {
    std::string state, stage, message;
    double progress = -1;
    std::vector<std::string> engines_done;
    std::string job;
};
bool parse_status(const std::string &text, Status &out, std::string &err);
bool parse_result(const std::string &text, EngineResult &out, std::string &err);

/* ---- the run's training strokes ---- */
struct SnapshotStroke {
    int index = -1;
    std::string t, cls;
    bool erase = false;
};
std::string snapshot_edits_path(const std::string &ws_dir, const std::string &run, const std::string &region);

int audit_selftest(const std::string &scratch_dir);

}  // namespace ia

#endif
