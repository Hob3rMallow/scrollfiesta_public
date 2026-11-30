#ifndef DC_STACK_INCLUDED
#define DC_STACK_INCLUDED

/* ============================================================================
 * dc_stack.h -- the evidence graph's nodes and stacking edges.
 *
 * Nodes are PATCHES (one segment inside one DC_PATCH_CELL cell), so that a
 * walk along a sheet is bounded in space and a sheet can be stacked on another
 * part of itself (a wrap over its next turn). Intra edges join 6-adjacent
 * patches of one segment (label (+1, 0)); the sheet is continuous across them.
 *
 * First the normals of every segment are sign-propagated over its voxels (one
 * gauge per segment; the normal field of DcFields is updated in place and the
 * ports' gsign set). Then probes march from sampled medial voxels along +-n
 * from DC_STACK_PROBE_MIN_VOX to DC_STACK_PROBE_MAX_PITCHES x pitch; a hit is a
 * voxel of another PATCH whose normal agrees (|n.n'| >= DC_STACK_NORMAL_COS);
 * tangled voxels and gaps are transparent; crossings are counted in order. Per
 * patch pair (a < b): hits, median distance, the majority signed order k of b
 * relative to a in a's gauge, rho = sign(n_a . n_b), and `hard` when the counts
 * and the agreements pass (DC_STACK_MIN_HITS, DC_STACK_SIGN_AGREE, reciprocity).
 *
 * The group label of the edge a -> b is (rho, k); b -> a is (rho, -rho * k).
 * ==========================================================================*/

#include "dc_types.h"
#include "dc_fields.h"
#include "dc_tangle.h"
#include "../common/arena.h"

typedef struct {
    DcPatch *patches; int32_t n_patches;
    int32_t *port_patch;            /* [n_ports] the patch of each valid port's seed voxel (-1 otherwise) */
    int32_t *intra_off, *intra_adj; /* CSR over patches: the 6-adjacent patches of the same segment */
    int32_t *intra_e;               /* [2 n_intra] the intra edges (lo, hi) */
    int32_t *intra_w;               /* [n_intra] voxel-face contacts across the cell face (the continuity's strength) */
    const int32_t *patch_of;        /* [N] the patch of every segment voxel (-1 elsewhere): it lives in DcFields.scratch and is
                                     * valid until the scratch is reused (dc_paint reads it first, then takes the scratch) */
    DcStackPair *pairs; int32_t n_pairs, n_hard;
    int32_t *adj_off;               /* [n_patches + 1]: stack pairs touching patch p = adj[adj_off[p] .. adj_off[p+1]) */
    int32_t *adj;                   /* pair indices (each pair listed under both patches) */
    float    pitch;
    size_t   n_probes, n_rays_hit;
    int32_t  n_intra;
} DcStack;

int DcStack_run(Arena_T arena, const DcWin *win, DcFields *f, DcTangle *tg, DcStack *out);

/* label of the edge from patch `from` across pair p: rho and k as seen from `from` */
static inline void DcStack_label(const DcStackPair *p, int32_t from, int *rho, int *k)
{
    *rho = p->rho;
    *k = (from == p->a) ? p->k : -p->rho * p->k;
}

int DcStack_selftest(void);

#endif
