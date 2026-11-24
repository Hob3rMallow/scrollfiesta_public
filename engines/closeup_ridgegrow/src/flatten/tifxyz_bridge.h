#ifndef TIFXYZ_BRIDGE_INCLUDED
#define TIFXYZ_BRIDGE_INCLUDED

#include <stddef.h>
#include <stdint.h>
#include "../common/arena.h"

/* ============================================================================
 * tifxyz_bridge.h -- the crack bridge of record (the user, 2026-11-02: "for the
 * remaining cracks we should adopt whatever standard growpatch used to patch
 * cracks and be done with it" ... "and patch this into the close-up mode too!").
 *
 * GrowPatch (VC3D) grows ONE continuous sheet on a grid of 20-vox steps and
 * renders it bilinearly, so nothing inside its outline is ever a hole: a crack
 * is spanned by the sheet's own smooth continuation, whatever the CT holds
 * (measured on the PHerc0306B winners' surface: CT 79 on their surface over our
 * holes against 99 on the sheet).  The same on a tifxyz grid:
 *   - every EMPTY cell the sheet encloses (no path of empty cells to the grid
 *     border) is bridged, whatever its size;
 *   - an empty cell open to the border is bridged when it lies in the closing of
 *     the sheet by a disk of close_px cells (TIFXYZ_BRIDGE_CLOSE_VOX, one
 *     GrowPatch step): notches and bays narrower than two steps;
 *   - CONTESTED cells (two sheets on one UV pixel) are never bridged and never
 *     feed a bridge;
 *   - a bridge continues ONE piece: when the cells carry piece labels (a canvas
 *     of separately packed pieces), a component whose bordering sheet cells
 *     belong to two pieces stays empty (GrowPatch grows one sheet; it never joins
 *     two);
 *   - a bridge is the sheet's harmonic continuation: Laplace on the grid's
 *     4-neighbourhood with the bordering sheet cells as Dirichlet values and
 *     contested or open cells as no-flux, one sparse Cholesky per bridge
 *     component through sparse_solve (TAUCS).  A plane is continued exactly.
 * Geometry only: a bridge claims no material.  The writer marks bridged cells in
 * bridge.tif and meta.json "bridge".
 * ==========================================================================*/

/* the writer's cell states (tifxyz_write.c) and the bridge's */
enum { TIFXYZ_CELL_EMPTY = 0, TIFXYZ_CELL_SHEET = 1, TIFXYZ_CELL_CONTESTED = 2, TIFXYZ_CELL_BRIDGED = 3 };

typedef struct {
    size_t cells_bridged;        /* enclosed + notch cells that were solved */
    size_t enclosed_cells;       /* candidates enclosed by the sheet */
    size_t notch_cells;          /* candidates open to the border, inside the closing */
    size_t components;           /* bridge components solved */
    size_t components_unsolved;  /* components with no sheet neighbour, or a failed solve: left empty */
    size_t components_mixed;     /* components bordering two pieces: left empty */
} TifXYZBridgeStats;

/* xg/yg/zg: the grid's world coordinates (W x H, row-major; invalid -1).  state: per cell one of
 * TIFXYZ_CELL_EMPTY / SHEET / CONTESTED; on return bridged cells hold their positions and
 * TIFXYZ_CELL_BRIDGED.  label: per cell the piece of its sheet (read at sheet cells only), or NULL
 * when the grid holds one piece.  close_px: the closing radius in grid cells (<= 0: enclosed holes
 * only).  Returns 0, or -1 when an allocation or a run count failed (nothing is changed then). */
int TifXYZ_bridge(Arena_T arena, float *xg, float *yg, float *zg, uint8_t *state, const int32_t *label, int W,
                  int H, double close_px, TifXYZBridgeStats *out);

/* In-process tests (enclosed holes continue a plane exactly, notches inside the closing fill and
 * wider bays do not, contested cells stay and feed nothing, an all-contested hole stays empty,
 * empty and trivial grids).  Returns the number of failures; logs to stderr. */
int TifXYZ_bridge_selftest(void);

#endif
