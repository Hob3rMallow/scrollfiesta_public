/*
 * sheet_cut.h -- the one layer that continues a trusted sheet across a hole (2026-11-10).
 *
 * The user, on the PHerc0358 line-135 bay fill grown cell by cell along pred_ridge's band: "the cracks are EXTREMELY
 * bad ... there is *no* alignment between neighbouring pieces of fiber; instead, it is a giant criss-cross jigsaw
 * puzzle, which indicates incorrect construction".  A front that grows by local rules among layers 4-10 vox apart
 * settles on a neighbouring layer here and there, and every such step leaves a fault line.  This module asks one
 * global question instead: a trusted sheet separates the voxels above it from those below it; which surface separates
 * them EVERYWHERE in the box at the least cost, when a face through the layer-centre band is cheap, a face through
 * papyrus off the band dearer and a face across the dark gap between two layers dearest?  The answer (a minimum cut)
 * follows one layer, bridges that layer's own holes, has no cracks and cannot lie on two layers at once.
 *
 * A hierarchy of levels, one machinery (no voxel graph of the whole box):
 *   first level: the voxels off the band are split into 6-connected pieces per block (SHEET_CUT_BLOCK_0 voxels a
 *           side); the pieces are the nodes, band voxels join the nearest piece of their block.  Two pieces are joined
 *           by the sum of their shared faces' costs.  The cut can only run along the band or round a block.
 *   each next level: the same at a smaller block inside the shell of the previous level's blocks round its cut; the
 *           pieces outside the shell are contracted into the two terminals (exact for the shell).  Where the cut
 *           presses on the shell's rim the shell is widened and the level repeated.
 * The first level is the only global problem, and the coarsest (MEASURED 11-10 on the whole accepted PHerc0358 sheet,
 * 22.8 G voxels: at blocks of 16 it is 11.9 M pieces whose augmenting paths run through hundreds of blocks of open gap,
 * and Dinic took 1,607 s; a shell level's paths are a few blocks long).
 * Max flow: Boykov-Kolmogorov augmenting paths on a CSR graph with implicit terminals.  The source side reached from
 * the seeds in the residual graph of a maximum flow is the same for every maximum flow, so the result does not depend
 * on thread count, arc order or solver; the selftest checks it against Dinic and a push-relabel solver.
 *
 * Seeds are voxel sets (bits): "source" above the trusted sheet, "sink" below it.  A thin seed layer invites the
 * degenerate cut that wraps the seeds (the sheet plus the next layer under it); the caller seeds a slab (the tool:
 * SHEET_CUT_SEED_*) so that such a wrap has to cross many layers along the sheet's whole boundary.
 *
 * Coordinates are (z, y, x) voxels; a position p is in voxel lround(p).  Cubes are 128^3; the band is bits, the CT
 * bytes.  The constants: SHEET_CUT_* (pipeline_constants.h).
 */
#ifndef SHEET_CUT_INCLUDED
#define SHEET_CUT_INCLUDED

#include <stddef.h>
#include <stdint.h>

#define SHEET_CUT_CUBE 128
#define SHEET_CUT_MAX_LEVELS 4

typedef struct SheetCutOpts {
    int nlevels;                            /* 1..SHEET_CUT_MAX_LEVELS */
    int block[SHEET_CUT_MAX_LEVELS];        /* block side per level, each dividing the one before: 64, 32, 16, 8, 4, 2 or 1 */
    int tiny_a, tiny_b;                     /* a gap piece under this many voxels in its block counts as band: at every level
                                             * but the last (tiny_a), at the last (tiny_b) */
    int cost_band, cost_bright, cost_dark;  /* a face through the band; between two off-band voxels, bright .. dark */
    int ct_bright, ct_dark;                 /* the CT values of that ramp (the mean of the face's two voxels) */
    int shell_blocks, press_rounds;         /* a shell level's shell (blocks of the level before) and its widening */
} SheetCutOpts;

typedef struct SheetCutVolume {
    long box[6];          /* z0, z1, y0, y1, x0, x1: whole cubes */
    long n[3];            /* cubes along z, y, x */
    const uint8_t *mask;  /* per cube ((cz * n[1] + cy) * n[2] + cx): 0 = not part of the problem; NULL = every cube is */
    uint8_t **band;       /* per cube: NULL (no band) or 128^3 bits, bit (z * 128 + y) * 128 + x */
    uint8_t **ct;         /* per cube: NULL (all 0) or 128^3 bytes */
    uint8_t **seed_source, **seed_sink;   /* per cube: NULL (none) or 128^3 bits */
} SheetCutVolume;

typedef struct SheetCutLevelStats {
    size_t cubes, nodes, edges, hard_source, hard_sink, hard_both;
    int64_t flow;
    int phases;                             /* the solver's own count: augmentations in thousands */
    double seconds;
} SheetCutLevelStats;

typedef struct SheetCutStats {
    int nlevels;
    SheetCutLevelStats level[SHEET_CUT_MAX_LEVELS];        /* a shell level: its last round */
    int rounds[SHEET_CUT_MAX_LEVELS];                      /* 1 for the first level */
    size_t shell_blocks[SHEET_CUT_MAX_LEVELS];             /* the last round's shell */
    size_t press_faces[SHEET_CUT_MAX_LEVELS];              /* faces where the level's cut still lies on its shell's rim */
    size_t level_faces[SHEET_CUT_MAX_LEVELS], level_faces_band[SHEET_CUT_MAX_LEVELS];   /* the surface after the level */
    int64_t level_cost[SHEET_CUT_MAX_LEVELS];
    size_t faces, faces_band, faces_dark;   /* the final surface; dark: off-band faces in the darker half of the ramp */
    int64_t cost;
} SheetCutStats;

void SheetCutOpts_default(SheetCutOpts *o);

/* The cut.  *side_out: per cube NULL (a masked cube) or 128^3 bits (1 = the source side, above the sheet), allocated
 * here (SheetCut_free).  0 ok; -1 memory; -2 bad options or box; -3 no usable seed on one of the two sides. */
int SheetCut_run(const SheetCutVolume *vol, const SheetCutOpts *o, uint8_t ***side_out, SheetCutStats *st);

/* 1 source side, 0 sink side, -1 outside the box or in a masked cube */
int SheetCut_side(const SheetCutVolume *vol, uint8_t *const *side, long z, long y, long x);

/* The layer: the voxels the cut runs along.  At a face through the band, the band voxels of the two; at a face between
 * two off-band voxels in the brighter half of the CT ramp (the layer's band has a hole, the papyrus is there), both
 * voxels, marked in *bridge_out as well; at a face across darker gap, nothing (the papyrus is missing, or the cut steps
 * between layers there).  *layer_out, *bridge_out: per cube NULL (none) or 128^3 bits (SheetCut_free).  keep (per cube
 * bits, or NULL): when given, only the 26-connected components of the layer that touch a keep voxel stay (an island
 * reached only across dark gap is another layer); *dropped counts the rest. */
int SheetCut_layer_band(const SheetCutVolume *vol, uint8_t *const *side, const SheetCutOpts *o, uint8_t *const *keep, uint8_t ***layer_out,
                        uint8_t ***bridge_out, size_t *nvox, size_t *nbridge, size_t *dropped);

void SheetCut_free(const SheetCutVolume *vol, uint8_t **cubes);

int SheetCut_selftest(void);

#endif
