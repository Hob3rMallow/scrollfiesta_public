#ifndef DC_TANGLE_INCLUDED
#define DC_TANGLE_INCLUDED

/* ============================================================================
 * dc_tangle.h -- where the prediction is tangled, and what is clean around it.
 *
 * From the fields of one window: the MERGED set (the inscribed sphere exceeds
 * DC_MERGE_RATIO x t_med / 2, dilated), the JUNCTION set (2-D skeleton
 * junctions in the three axis directions with slice support, dilated), the
 * collar around both, CLEAN SEGMENTS (6-connected components of the rest of
 * the foreground, tiny ones and skins returned to the tangled set), REGIONS
 * (components of the tangled set) and PORTS (segment/region contacts with a
 * frame: contact centroid, normal, outward tangent, thickness, side, rank).
 *
 * DcTangle_run(arena, win, f, out): fills *out from `arena`. lab[v] > 0 is the
 * segment id, lab[v] < 0 is -(region id), 0 background. Ports are sorted by
 * region; region r owns ports[port0 .. port0 + n_ports). Returns 0.
 * ==========================================================================*/

#include "dc_types.h"
#include "dc_fields.h"
#include "../common/arena.h"

typedef struct {
    int32_t   *lab;             /* [N] */
    uint8_t   *tangled;         /* [N] bit 1 merged, bit 2 junction, bit 4 collar/returned */
    DcSegment *segs;  int32_t n_segs;      /* segs[id - 1] */
    DcRegion  *regions; int32_t n_regions; /* regions[id - 1] */
    DcPort    *ports; int32_t n_ports;
    DcVox     *port_contact;    /* each port's own contact voxels (segment voxels 6-adjacent to its region, of its branch):
                                 * port k owns port_contact[port_contact0[k] .. port_contact0[k + 1]) */
    size_t    *port_contact0;   /* [n_ports + 1] */
    DcVox     *medial_by_lab;   /* medial voxel indices bucketed by segment (seg.medial0) then region (region.medial0) */
    /* counts for the ledger */
    size_t n_fg, n_merged, n_junction_vox, n_junction_seeds, n_bridges, n_bridge_vox, n_collar, n_tiny_returned, n_skins;
    float  t_med;
} DcTangle;

int DcTangle_run(Arena_T arena, const DcWin *win, const DcFields *f, DcTangle *out);

int DcTangle_selftest(void);

#endif
