/* ============================================================================
 * closeup_window.h -- how far a close-up may grow over a sheet that is laid
 * out in windows.
 *
 * The assembler lays a large sheet out in windows (sheet_windows: cuts made for
 * the display, no tear of the papyrus), and each window is one piece of the
 * layout.  A completion takes in every chart that continues its surface, so on
 * such a sheet it has no end: it goes on over its own window and over the
 * windows beside it (the 799 cm2 sheet of PHerc0139, 2026-12-26: +32, +18, +19
 * and +17 % a pass, stopped by hand).  A window's edge is no edge of the
 * papyrus, and what lies beyond it has a line of its own in the review.
 *
 * The rule (the user, 2026-12-26: the close-up's own window, "with the 256-vox
 * limit"), over whole charts:
 *
 *   - a chart of a piece that lies under the request's box is left out when its
 *     box in the layout does not come within margin_vox of the request's box;
 *   - a chart of any other window of a cut sheet is left out;
 *   - every other chart (a loose piece, a chart in no piece) stays available.
 *
 * It reads the review's own tables: region_pack.csv ("chart",
 * "protected_region": the piece a chart is laid out in, -1 for none) and
 * sheet_windows_charts.csv ("chart", "window": the charts of cut sheets; not
 * there when the assembler cut none), and the charts' layout boxes from the
 * mesh's chart index (mesh_chart_index.h).
 * ==========================================================================*/
#ifndef CLOSEUP_WINDOW_H
#define CLOSEUP_WINDOW_H

#include <stddef.h>
#include <stdint.h>

#include "../common/arena.h"

typedef struct CloseupWindow *CloseupWindow_T;

typedef struct CloseupWindowStats {
    size_t charts;           /* the layout's charts with faces */
    size_t window_pieces;    /* pieces that are windows of a cut sheet */
    size_t own_pieces;       /* pieces under the request's box */
    size_t own_windows;      /* of them, windows of a cut sheet */
    size_t own_near;         /* charts of the pieces under the box within the margin: available */
    size_t own_far;          /* ... beyond it: left out */
    size_t other_windows;    /* charts of the other windows: left out */
} CloseupWindowStats;

/* The rule for one request: review, the folder of the two tables; vmesh, the layout's mesh with its chart index; box,
 * the request's box in the layout (u0, v0, u1, v1).  *out lives in the arena.  0; 1 when the mesh has no current chart
 * index (nothing said: a reader that then reads the whole mesh writes it); -1 (said on stderr) when a table cannot be
 * read, when a value is out of range, or when no piece lies under the box: a rule that cannot be told is an error, never
 * "no limit". */
int CloseupWindow_load(Arena_T arena, const char *review, const char *vmesh, const double box[4], double margin_vox,
                       CloseupWindow_T *out);

/* 1: the rule leaves this chart of the layout out; 0: it may be taken in (also an id the layout does not hold). */
int CloseupWindow_leaves_out(CloseupWindow_T w, int32_t chart);

/* The same by chart id, for a reader that leaves those charts unread: [*n], nonzero = left out. */
const uint8_t *CloseupWindow_table(CloseupWindow_T w, size_t *n);

const CloseupWindowStats *CloseupWindow_stats(CloseupWindow_T w);

int CloseupWindow_selftest(void);

#endif /* CLOSEUP_WINDOW_H */
