#ifndef DC_PAINT_INCLUDED
#define DC_PAINT_INCLUDED

/* ============================================================================
 * dc_paint.h -- the decisions painted back: sheet ids per voxel, then colours.
 *
 * Sheets: union-find over the segments joined by the chosen matchings. Region
 * voxels: with K matched pairs, lanes through the band thickness (tau = the
 * through-thickness coordinate along the region normal) in the pairs' stacking
 * order, each lane painted with its pair's sheet; an ending port keeps a stub
 * of DC_END_STUB_VOX; without pairs, every voxel goes to the nearest port's
 * sheet (geodesic), or to the region's own sheet when there is no port.
 * Colours: a greedy proper colouring (largest sheets first) of the graph of
 * sheets that are 26-adjacent anywhere or stacked within 3 vox; > DC_MAX_COLOURS
 * is a failure (-1). The lab volume of DcTangle is overwritten with sheet ids.
 * out_colours: [N] 0 background, else the sheet's colour.
 * ==========================================================================*/

#include "dc_types.h"
#include "dc_fields.h"
#include "dc_tangle.h"
#include "dc_stack.h"
#include "dc_match.h"
#include "dc_solve.h"
#include "dc_layers.h"
#include "../common/arena.h"

typedef struct {
    int32_t *sheet_of_seg;      /* [n_segs + 1] (1-based segments); with layers: the sheet of the segment's largest patch
                                 * (the ledger's summary -- a segment can hold several sheets) */
    int32_t *sheet_of_port;     /* [n_ports] the sheet each port's branch belongs to (0: none) */
    int32_t *sheet_of_patch;    /* [n_patches] the sheet of each patch (its layer's, or its segment's) */
    int32_t  n_units;           /* the sheet units: the layers (clusters) when given, else the segments */
    int32_t  n_sheets, n_colours, n_ended_ports, n_matched_pairs, n_lane_regions, n_nearest_regions, n_gap_regions, n_port_lane_regions;
    size_t   n_erased, n_region_vox;
    uint8_t *colour_of_sheet;   /* [n_units + n_regions + 1] */
    int32_t *sheet_size;        /* [n_units + n_regions + 1] voxels */
} DcPaint;

/* ly: the layers of the clean segments (dc_layers; NULL = whole segments are the sheet units). With layers the segment
 * voxels are painted by their PATCH's cluster (st->patch_of, read before the shared scratch is reused). */
int DcPaint_run(Arena_T arena, const DcWin *win, const DcFields *f, DcTangle *tg, const DcStack *st, const DcMatch *mt,
                const DcSolve *sv, const DcLayers *ly, DcPaint *out, uint8_t **out_colours);

int DcPaint_selftest(void);

#endif
