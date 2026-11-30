#ifndef DC_LAYERS_INCLUDED
#define DC_LAYERS_INCLUDED

/* ============================================================================
 * dc_layers.h -- the clean segments cut into LAYERS: a multicut of the patch graph.
 *
 * Measured 2026-11-02 on C4 (the v4 ledger; output/pherc0358_touching_layers_20261102/unwrap_probe.py, multicut_probe.py):
 * 67.5% of the hard stacked patch pairs lie inside ONE clean segment -- parallel normals, one pitch apart, 98% not winding
 * about the umbilicus -- so the F0 prediction bridges neighbouring wraps all over, away from the tangles the matching
 * decides, and the matching alone leaves 68.6% of the hard stacks inside one painted sheet.
 *
 * A signed graph over the patches: intra edges ATTRACT (DC_LAYERS_W_INTRA x the voxel faces they share across the cell
 * face), hard stacked pairs REPEL (-DC_LAYERS_REPULSE x probe hits). Greedy additive edge contraction (Keuper et al.,
 * ICCV 2015): contract the cluster pair of the largest summed weight while that sum is positive. The clusters are the
 * LAYERS: patches of one segment in different clusters belong to different sheets (dc_paint). Deterministic (ties by
 * edge index). The probe on C4: 1.4% of the intra edges cut, hard stacks inside one sheet 36,432 -> 1,925.
 *
 * DcLayers_run(arena, st, out): out->cluster_of_patch [n_patches] in 0 .. n_clusters - 1. 0 on success, -1 out of memory.
 * ==========================================================================*/

#include "dc_stack.h"
#include "../common/arena.h"

typedef struct {
    int32_t *cluster_of_patch;   /* [n_patches] */
    int32_t  n_clusters, n_merges;
    int32_t  n_intra_cut;        /* intra edges whose patches ended in different clusters */
    int32_t  n_stack_inside;     /* hard stacked pairs left inside one cluster */
    int32_t  n_stack_inside_seg; /* ... and inside one segment (before the cut) */
} DcLayers;

int DcLayers_run(Arena_T arena, const DcStack *st, DcLayers *out);

/* the core on a bare graph (patches 0 .. n - 1): intra edges (2 n_intra ints, weights), repelling pairs (2 n_rep ints,
 * weights >= 0); out_cluster [n]; returns the cluster count, -1 out of memory */
int32_t DcLayers_gaec(int32_t n, const int32_t *intra_e, const double *intra_w, size_t n_intra,
                      const int32_t *rep_e, const double *rep_w, size_t n_rep, int32_t *out_cluster, int32_t *out_merges);

int DcLayers_selftest(void);

#endif
