#ifndef DC_STITCH_INCLUDED
#define DC_STITCH_INCLUDED

/* ============================================================================
 * dc_stitch.h -- one sheet colour per sheet across the TILE faces of a tiled
 * decoupled grid (vesuvius-c-42, 2026-11-03).
 *
 * A tiled run gives neighbouring tiles disjoint colour ranges (dc_tiles.h), so
 * the mesher's colour-aware labelling splits every sheet at a tile face. On the
 * PHerc0358 10^3 box that cost the largest piece 29% against the single window.
 * DcStitch_run rewrites a tiled grid (read-only) into a new grid whose colours
 * continue across tile faces, changing no decision of the decoupler:
 *
 *  pass 1, per tile core (the cubes the tile wrote): the 6-connected components
 *    of equal colour (exactly the mesher's units; inside a tile equal colour +
 *    adjacency is one decoupled sheet, the paint's colouring being proper), the
 *    two voxel planes at each tile face, and the CONTACTS: pairs of components
 *    of DIFFERENT colours within DC_STITCH_CONTACT_VOX (what the decoupler kept
 *    apart).
 *  across each face of two tiles: face-adjacent foreground voxel pairs count the
 *    overlap of each (a, b); a and b are one sheet when each is the other's best
 *    partner and the overlap covers DC_STITCH_MIN_OVERLAP_FRAC of the smaller
 *    cross-section on that face. Unions run in decreasing overlap; a union that
 *    would put two components in contact into one sheet is REFUSED, so the
 *    stitch never re-merges sheets the decoupler separated. Other pairs within
 *    DC_STITCH_CONTACT_VOX across the face are contacts.
 *  a greedy proper colouring of the sheets over the contacts (by voxel count,
 *    descending; colours 1..DC_MAX_COLOURS).
 *  pass 2, per tile core: the same components (the labelling is deterministic)
 *    recoloured and written to out_dir, with the sidecars and the marker.
 *
 * The tile layout is read from the input marker (cubes_PRED/sheet_colours.json,
 * "core_cubes"). Deterministic: two runs write identical bytes.
 * ==========================================================================*/

#include <stddef.h>

typedef struct {
    int n_tiles, n_faces, n_colours;
    size_t n_components, n_sheets, n_unions, n_refused, n_contacts;
    double seconds;
} DcStitchReport;

/* 0 ok, 1 IO / not a tiled grid, 2 more than DC_MAX_COLOURS colours needed */
int DcStitch_run(const char *in_dir, const char *out_dir, DcStitchReport *rep);

int DcStitch_selftest(void);

#endif
