#ifndef CLOSEUP_PLACE_INCLUDED
#define CLOSEUP_PLACE_INCLUDED

/* The close-up stage's placement, native (2026-10-28; the user: "We'd best do the close-up stage, yes" -- generation
 * code in C, not Python -- and "make sure results match our python outputs").
 *
 * sheet_strip --closeup-place <job.json> does what scripts/first_letters/closeup_splice.py cmd_stage did in Python
 * between reading the close-up's grid and its window: the box's papyrus sampled on the strip and found in 3-D on
 * the sheet (box_samples), matched to the close-up's cells (match_offset), the physical coverage check when the
 * offset fit does not carry a leaving piece (RegionIndex.match), the whole-line placement (place_whole_canvas), the
 * turn or mirror against the strip (canvas_turn) with its second placement, the coverage gate (uncarried) and the
 * window grown to the close-up's material and planned among the strip's stationary fragments (finish_window, the
 * closeup_window planner in process).  Python writes the job (paths and the request) and reads the result:
 *   {"schema": "closeup-place-v1", "status": "placed", "rot", "window", "page", "fit", "log"}
 *   {"schema": "closeup-place-v1", "status": "refused", "refusal", "log"}       (exit 0; the stage stops)
 *   {"schema": "closeup-place-v1", "status": "error", "error"}                  (exit 1; the step fails, retryable)
 * The fit record, refusal texts and log lines are the Python stage's, value for value. */
int CloseupPlace_run(const char *job);
int CloseupPlace_selftest(void);

/* sheet_strip --closeup-duplication <job.json>: the stage's duplication check on the placed window (phase 2 of the
 * port, closeup_place_dup.inc) -- what the paste would show besides the box's own papyrus, the cells of regions
 * another line already shows (trimmed), and the gate above DUP_MAX; duplication.json written as the Python did. */
int CloseupPlace_duplication(const char *job);

/* sheet_strip --closeup-audit <job.json>: the stage's signal audit on the appended window (phase 3,
 * closeup_place_audit.inc) -- the box's papyrus on the strip against the close-up at the same 3-D points: the paste's
 * scale, the cells' stretches and local distortion, the layer stacks' contrast and depth scale and the CT page / map
 * at the same pixels; signal_audit.json written and its problems listed as the Python did. */
int CloseupPlace_audit(const char *job);

/* sheet_strip --closeup-append <job.json>: the stage's append (phase 4, closeup_place_append.inc) -- append_block: the
 * placed window as chunk files past the sheet volume's columns, its mask / CT / map blocks with their sidecars, its
 * tifxyz block and ledger, the report's new block. The caller holds the sheet's closeups.lock. */
int CloseupPlace_append(const char *job);

/* sheet_strip --closeup-blit <job.json>: the accept's blit_line in place on one strip's pack (closeup_place_blit.inc):
 * stack.npy, valid.png, sheet_ct.tif, the maps, base_prob.npy and region.json, through annotator_pack's writers. */
int CloseupPlace_blit(const char *job);

/* sheet_strip --closeup-basefit <job.json>: the accept's carried base map for a rebuilt line (closeup_place_basefit.inc,
 * 2026-10-31; closeup_splice.fit_base_map): the map before the accept at every staying fragment, the changed crops
 * cleared, each arrived close-up from its checked preview's map (else its ink-step window: an interim map), 0 off the
 * papyrus; base_prob.npy and the layer-reversed control likewise; region.json's checks recording what was carried. */
int CloseupPlace_basefit(const char *job);

/* sheet_strip --closeup-ftfit <job.json>: a rebuilt line's fine-tune and audit maps (closeup_place_ftfit.inc,
 * 2026-10-31; closeup_splice.fit_ft_maps): every ft_maps map but the base map's at the line's size, the clear rects
 * zeroed, each run's close-up windows written into that run's maps, 0 off the papyrus where a map changed. */
int CloseupPlace_ftfit(const char *job);

/* sheet_strip --closeup-labels <job.json>: the accept's label work (closeup_place_labels.inc, 2026-10-31;
 * closeup_splice.erase_labels / pad_labels / merge_preview_labels): exact-run stroke logs replayed into the masks;
 * brush or turned strokes are "unsupported" (Python does them). */
int CloseupPlace_labels(const char *job);

/* sheet_strip --closeup-records <job.json>: the native controllers' record layer (closeup_place_records.inc,
 * 2026-10-31): workspace_lock's byte locks, write_json_atomic and its annotator_history hook, set_state. */
int CloseupPlace_records(const char *job);

/* sheet_strip --closeup-accept <job.json>: closeup_splice.accept_locked in C (closeup_place_accept.inc, 2026-10-31):
 * the accept of a staged close-up through the native steps; "unsupported" before any write for what stays in Python
 * (assembly and depth-restoration requests, lines the accept would rebuild, label logs the label steps do not take). */
int CloseupPlace_accept(const char *job);

#endif
