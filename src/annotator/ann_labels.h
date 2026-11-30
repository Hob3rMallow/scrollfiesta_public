#ifndef ANN_LABELS_H
#define ANN_LABELS_H

/* ann_labels -- the user's ink labels, kept exactly as the 8765 explorer and the trainer read them.
 *
 * On disk (WS/labels): <R>_{ink,notink,unsure,letter}.png -- exclusive 0/255 masks in the crop frame, a cache -- and the
 * real record, <R>_edits.jsonl: one JSON line per stroke {t, cls, erase, radius, pts, view} (CRLF, as Python writes
 * it). This app logs every stroke as EXACT PIXEL RUNS (radius 0: pts pairs [x0, y], [x1, y] paint row y from x0 to
 * x1 inclusive, crop frame, no turns), which fl10_ink_explorer.footprint and readerv2_annotate.replay rasterize
 * without Pillow, so what the trainer replays is exactly what was painted here. Erase strokes carry cls "ink".
 *
 * Nothing here writes a file on the caller's thread (2026-10-07: the UI froze for seconds in WriteFile after each
 * stroke while the box's jobs filled the system cache). A stroke, an undo, a redo and a clear change the codes and
 * the in-memory copies of the stroke log and the journal at once; the files follow on the line's writer thread, in
 * order: log lines appended (kept in memory and retried while the file is held), the undo rewrite, the clear's moves,
 * and the masks, rewritten from a snapshot of the codes taken one row band at a time.
 *
 * Undo takes the stroke's line off the log (on disk: that line, found by its time, in an atomic rewrite retried
 * while a retrain holds the file), moves it to <R>_undone.jsonl with "undone", and restores what the stroke covered:
 * from this session's stack, or from <R>_annotator_undo.jsonl (this app's journal of each stroke's previous classes,
 * so its strokes stay undoable after a restart). A radius-0 stroke from elsewhere (label_port.py) is replayed from
 * the log when every older stroke under it is radius 0 too; a brush stroke of the old explorer is refused (its
 * footprint is Pillow's). Redo (this session) puts a stroke back as a new line marked redo_of. Clear moves the
 * region's label files to labels/cleared/<R>_<UTC>/ with masks of exactly what was cleared. */

#include "ann_io.h"
#include "ann_workspace.h"
#include "../orchestrator/orch_json.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace ann {

/* Existing codes stay unchanged. Letter is a complete known letterform, positive
 * ink in training with a derived not-ink ring; ordinary ink never generates a ring. */
enum LabelClass { LAB_NONE = 0, LAB_INK = 1, LAB_NOTINK = 2, LAB_UNSURE = 3, LAB_LETTER = 4, LAB_COUNT = 5 };
/* a line's label LAYERS: the ink labels (above), and the "bad pixels" mask -- geometry too distorted to read (user
 * 2026-10-08: "add a tool to the annotator to mask 'bad pixels' and then take them out of training AND inference").
 * The bad layer is the same machinery on its own files: <R>_bad_edits.jsonl (strokes, cls "bad", radius-0 runs, erase),
 * <R>_bad.png (the 0/255 mask, a cache), <R>_bad_annotator_undo.jsonl, <R>_bad_undone.jsonl; one class, 1 = bad. */
enum LabelLayer { LAYER_LABELS = 0, LAYER_BAD = 1 };

struct Run { int y = 0, x0 = 0, x1 = 0; };  /* row y, columns x0..x1 inclusive */

/* the runs (screen frame, clipped to w x h) of the pixels whose centres lie within r of segment (x0,y0)-(x1,y1) */
void segment_runs(float x0, float y0, float x1, float y1, float r, int w, int h, std::vector<Run> &out);
/* sorted by (y, x0), overlaps and touching runs merged */
void normalize_runs(std::vector<Run> &runs);
/* screen -> crop frame through the region's turns (runs split at turn rectangles); normalized */
void runs_through_turns(std::vector<Run> &runs, const std::vector<Turn> &turns);
Box runs_box(const std::vector<Run> &runs);
size_t runs_pixels(const std::vector<Run> &runs);

class Labels {
public:
    Labels() = default;
    Labels(const Labels &) = delete;
    Labels &operator=(const Labels &) = delete;
    ~Labels();
    /* reads the masks, the log and the journal (a loader thread), then starts the line's writer thread */
    bool open(const std::string &label_dir, const std::string &region, int w, int h, std::string &err,
              int layer = LAYER_LABELS);
    int layer() const { return layer_; }
    /* every queued write done and the masks saved, then the memory freed (the App runs it on its saver thread) */
    void close();
    bool is_open() const { return w_ > 0; }
    const std::string &region() const { return region_; }
    int width() const { return w_; }
    int height() const { return h_; }
    const uint8_t *codes() const { return codes_.data(); }   /* crop frame, LAB_*; changed only on the UI thread */
    std::mutex &mutex() { return mu_; }

    /* the UI thread's side: memory only, the files follow on the writer thread */
    bool commit(std::vector<Run> &runs, int cls, bool erase, const orch::Json &view, std::string &err);   /* runs come back normalized */
    bool undo(std::vector<Run> &changed, std::string &msg);
    bool redo(std::vector<Run> &changed, std::string &msg);
    bool clear(std::string &msg);
    size_t undo_steps() const { return log_.size(); }     /* lines in the stroke log */
    size_t redo_steps() const { return redo_.size(); }
    void counts(size_t out[LAB_COUNT]) const;             /* pixels per class (no lock) */
    bool dirty() const { return dirty_.load(); }
    /* px whose saved masks disagreed with the stroke log at open (the log won; the masks are being rewritten) */
    size_t masks_rebuilt_px() const { return masks_rebuilt_px_; }
    double last_change() const { return last_change_.load(); }   /* seconds (steady clock) */

    /* the masks rewritten on the writer thread (queued once; nothing when they are saved already) */
    void request_flush();
    /* f runs on the writer thread after every write queued so far (a retrain waits for the masks this way) */
    void after_writes(std::function<void()> f);
    void wait_writes();                                   /* blocks until the writer is idle (tests, close) */
    size_t write_backlog() const { return writer_.backlog(); }
    /* the masks saved now (the selftest): request_flush + wait_writes; false with the writer's error */
    bool flush(std::string &err);
    /* the stroke log changed outside this app (the old explorer, label_port.py): poll() queues a look behind this
     * app's own writes; changed_elsewhere() reads the answer */
    void poll();
    bool changed_elsewhere() const { return elsewhere_.load(); }
    /* the newest failed write since the last call ("" if none); a failed log append stays queued and is retried */
    std::string take_write_error();

private:
    struct Stroke { std::string t; std::vector<Run> runs; std::vector<uint8_t> prev; };  /* prev: per pixel of runs */
    std::string path(const char *suffix) const;
    int nclass() const { return layer_ == LAYER_BAD ? 1 : LAB_COUNT - 1; }
    const char *cname(int c) const;                       /* the record's / the mask's class name */
    int class_code(const std::string &name) const;
    std::string mask_name(const std::string &stem, int c) const;   /* <stem>_<class>.png; the bad layer: <stem>.png */
    void apply(const std::vector<Run> &runs, int code, std::vector<uint8_t> *prev);
    void restore(const std::vector<Run> &runs, const std::vector<uint8_t> &prev);
    bool journal_find(const std::string &t, Stroke &out) const;
    bool replay_radius0(size_t n_lines, const std::vector<Run> &foot, std::vector<uint8_t> &before, std::string &why) const;
    bool replay_log(const std::vector<std::string> &log, int w, int h, std::vector<uint8_t> &codes, std::string &why) const;
    bool commit_impl(std::vector<Run> &runs, int cls, bool erase, const orch::Json &view, bool keep_redo, std::string &err);
    void count_add(int code, long long n) { counts_[code].fetch_add((size_t)n, std::memory_order_relaxed); }
    /* the writer thread */
    void w_retry_pending();
    void w_append_log(const std::string &text);
    void w_append(const char *suffix, const std::string &text);
    bool w_remove_line(const std::string &t);
    void w_undo(const std::string &t, const std::string &done_line);
    void w_clear(const std::string &dest, const std::shared_ptr<std::vector<uint8_t>> &old);
    void w_flush();
    bool w_write_masks(const uint8_t *codes, const std::string &dir, const std::string &stem);
    void w_note_own_write();
    void w_check_elsewhere();
    void w_error(const std::string &e);

    std::string dir_, region_, stem_;                    /* stem_: the files' prefix, <R> or <R>_bad */
    int layer_ = LAYER_LABELS;
    std::atomic<int> w_{0};
    int h_ = 0;
    std::vector<uint8_t> codes_;
    std::atomic<size_t> counts_[LAB_COUNT] = {};
    std::vector<Stroke> undo_;                            /* this session, newest last (at most 200) */
    std::vector<orch::Json> redo_;
    std::vector<std::string> log_, journal_;              /* the stroke log and the journal as they will stand on disk */
    std::atomic<bool> dirty_{false}, elsewhere_{false}, flush_queued_{false}, closing_{false};
    std::atomic<double> last_change_{0};
    mutable std::mutex mu_;                               /* codes_ against the writer's snapshot */
    mutable TaskQueue writer_;
    /* the writer thread's own */
    std::string pending_log_;                             /* appends not on disk yet (the file was held) */
    std::vector<std::string> pending_undo_;               /* undone lines still in the file (its rewrite failed) */
    uint64_t own_mtime_ = 0, own_size_ = 0;
    size_t masks_rebuilt_px_ = 0;
    bool dir_made_ = false;
    std::vector<uint8_t> snap_;
    std::mutex err_mu_;
    std::string write_err_;
};

/* a radius-0 record's pts -> runs (the explorer's footprint rules: pairs on one row, left to right, clipped) */
bool pts_to_runs(const orch::Json &pts, int w, int h, std::vector<Run> &out);

/* ANNOTATOR_TEST_SLOW_WRITES_MS: every writer task waits this long first (the scripted test of a stalled disk) */
void labels_set_test_write_delay(int ms);

int labels_selftest(const std::string &scratch_dir);

}  // namespace ann

#endif
