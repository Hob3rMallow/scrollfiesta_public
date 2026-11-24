#ifndef DC_LEDGER_INCLUDED
#define DC_LEDGER_INCLUDED

/* ============================================================================
 * dc_ledger.h -- what sheet_decouple writes beside the cubes: decisions.csv
 * (one row per region), ports.csv, stacks.csv, sheet_colours.json (the marker
 * the mesher reads; policy, constants, counts) and decouple_summary.json.
 * Coordinates are grid voxels (window origin added).
 * ==========================================================================*/

#include "dc_types.h"
#include "dc_fields.h"
#include "dc_tangle.h"
#include "dc_stack.h"
#include "dc_match.h"
#include "dc_solve.h"
#include "dc_paint.h"

typedef struct { double load, fields, tangle, stack, match, solve, layers, paint, write, total; } DcLedgerTimes;

/* write_marker: also <out_dir>/cubes_PRED/sheet_colours.json (a single window); a tile's ledger passes 0 and the tiled
 * run writes one marker with DcLedger_tile_marker */
int DcLedger_write(const char *out_dir, const char *in_dir, const DcWin *win, const DcFields *f, const DcTangle *tg,
                   const DcStack *st, const DcMatch *mt, const DcSolve *sv, const DcLayers *ly, const DcPaint *pt, const DcLedgerTimes *tm,
                   int write_marker);

/* the marker of a tiled run: <grid_dir>/cubes_PRED/sheet_colours.json, written atomically (temp + rename) */
int DcLedger_tile_marker(const char *grid_dir, const char *in_dir, int n_tiles, int core_cubes, int halo_cubes, int class_colours);

/* the marker of a grid without foreground (its cubes written unchanged, no ledgers): 0 ok */
int DcLedger_empty_marker(const char *grid_dir, const char *in_dir);

/* the marker of a STITCHED grid (dc_stitch: colours continue across the tile faces of in_dir): 0 ok */
int DcLedger_stitch_marker(const char *grid_dir, const char *in_dir, int n_tiles, int core_cubes, size_t n_components,
                           size_t n_sheets, size_t n_unions, size_t n_refused, int n_colours, double min_overlap_frac, int contact_vox);

#endif
