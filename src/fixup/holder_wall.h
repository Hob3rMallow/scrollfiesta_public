#ifndef HOLDER_WALL_INCLUDED
#define HOLDER_WALL_INCLUDED
/*
 * holder_wall -- remove the scroll HOLDER from surface predictions (user 2026-10-14: "make sure we reject any portion of
 * the cube that is the scroll holder (solid gray plastic on the CT scans)"; the examples "are in pherc0211").
 *
 * PHerc0211 is wrapped in a thin plastic wall: ~12-16 vox thick, as bright as papyrus (~140), with an air gap inside it and
 * ~50 vox of air then the provider's mask (exactly 0) outside it. F0 predicts that wall as a sheet, so it reaches meshes,
 * the assembly and the sheets. Per z-plane:
 *   1. outside air = air (grey < air_max) connected to the mask (grey 0), flooded only through air at least seal_px from
 *      any bright pixel (a hole in the wall narrower than ~2*seal_px does not leak) and at most reach_px from the mask;
 *      then grown back by seal_px over air;
 *   2. holder wall = bright pixels within wall_px of the outside air (the first bright layer met coming in from outside);
 *   3. remove = (outside air or holder wall), dilated by pred_px.
 * Papyrus behind the wall is never reached: the wall seals it from the outside air. Where the scroll touches the wall, the
 * outermost ~wall_px - wall thickness of papyrus goes with it. In a scan WITHOUT a wall the first bright layer is the
 * outermost wrap, so this is enabled per scan after an eyes check, never by default.
 * Distances are 3-4 chamfer (3 per pixel step). Pure function of the plane; deterministic.
 */
#include "../common/arena.h"
#include <stddef.h>
#include <stdint.h>

typedef struct {
    int air_max;   /* grey below this is air; 0 is the provider's mask */
    int seal_px;   /* the outside air keeps this far from bright pixels while flooding */
    int reach_px;  /* the outside air is followed at most this far from the mask */
    int wall_px;   /* bright pixels within this of the outside air are the holder */
    int pred_px;   /* predictions within this of the holder or the outside air are removed */
} HolderWallParams;

/* Calibrated on PHerc0211 (9.362 um, 113 keV, "-masked" volume; 2026-10-14): air ~50, papyrus and wall ~100-160, the
 * wall's bright core 12-14 px above 80, 40-60 px of air between the wall and the mask. */
void HolderWall_defaults(HolderWallParams *p);

/* One plane raw[h*w] -> remove[h*w] (1 = remove predictions here). Scratch ~11 bytes per pixel from `scratch`.
 * Returns 0, or -1 on bad arguments. */
int HolderWall_plane(Arena_T scratch, const uint8_t *raw, int h, int w, const HolderWallParams *p, uint8_t *remove);

/* Synthetic planes: a walled scroll (wall predictions removed, papyrus kept), a pinhole in the wall (still sealed), the
 * mask edge (predictions in the outside air removed). Returns the number of failures. */
int HolderWall_selftest(void);

#endif
