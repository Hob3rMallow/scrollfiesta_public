/* ============================================================================
 * closeup_trailface.h -- the papyrus face of one sheet, found in the scan across a gap
 *
 * A fill that is solved from the edges of a gap (closeup_trailfill.h) lies near its sheet, not on it.  Here the scan says
 * where the sheet's face is: the step from papyrus behind to the gap ahead, as the measured sheet beside the gap shows
 * it.  On every node of a lattice a line runs through the stack.  The face may lie anywhere on it between the next
 * sheets on both sides (the walls), and one choice is made for all nodes of a gap together:
 *
 *   rule    on the measured nodes beside the gaps: how far ahead of the surface the face lies, how strong it is, and the mean
 *           profile of the papyrus about it.  Which way it looks is the caller's to say: a sheet is thin, and its back is a
 *           face as strong as its front
 *   cost    of a height on a node: the step and the profile's likeness there count for it, and the sheet's own mesh counts
 *           more, where the caller knows it to run on into the gap; distance from the caller's first
 *           guess, by how far that guess is to be trusted there, and lying beyond a wall count against it
 *   cut     the heights of least total cost, where the difference of two neighbours costs by the voxel and is bounded and
 *           the measured nodes hold the nodes beside them: one minimum cut per connected gap (label_snap.h), exact
 *   face    the sheet's own mesh at the chosen height, or the strongest step next to it, and how clear it is (0 .. 1), for
 *           the caller to weigh
 *
 * Nothing is moved here.  Heights are in voxels along the lines, those of the surface (not of its face, which lies the
 * rule's offset ahead).
 * ==========================================================================*/
#ifndef CLOSEUP_TRAILFACE_INCLUDED
#define CLOSEUP_TRAILFACE_INCLUDED

#include <stddef.h>
#include <stdint.h>

#include "../common/arena.h"

/* Lines at some nodes of an ni x nj lattice, with the scan's grey levels at every voxel from -half to half (0: no scan). */
typedef struct TrailFaceLines {
    size_t ni, nj;
    size_t n, ng;
    double half;
    const int32_t *of;                   /* [ni*nj] line of a node, -1 */
    const int32_t *node;                 /* [n] node of a line */
    const uint8_t *grey;                 /* [n*ng] */
    const float *mesh;                   /* [ni*nj] height of the sheet's own mesh on a node, NAN without it; NULL: none */
} TrailFaceLines;

typedef struct TrailFaceOpts {
    int sense;                           /* the face looks along the lines (+1) or against them (-1); 0: the stronger way */
    double smooth;                       /* cost of a voxel's difference between two neighbours of the cut */
    double profile;                      /* weight of the profile's likeness beside the step's 1 */
    double prior;                        /* cost of lying one spread from the first guess */
    double clear_vox;                    /* the sheet keeps this far from the next sheets */
    double sigma_nodes;                  /* the lines are blurred along the sheet by this */
    double mesh;                         /* weight of lying on the sheet's own mesh beside the step's 1; 0: not asked */
} TrailFaceOpts;

typedef struct TrailFaceStats {
    size_t measured;                     /* measured lines that gave the rule */
    double sense;                        /* the face looks along the lines (+1) or against them (-1) */
    double offset, contrast;             /* vox; grey levels */
    size_t solved, clear;                /* solved nodes; of these with a clear face (over one half) */
    size_t on_mesh;                      /* of these on the sheet's own mesh */
    size_t gaps, largest;                /* connected gaps cut, samples of the largest */
    double moved_p50, moved_p90;         /* distance of the faces from the present surface, vox */
    double seconds;
} TrailFaceStats;

void TrailFaceOpts_default(TrailFaceOpts *o);

/* ref [nn]: the present surface's height on every line; lo, hi [nn]: the next sheets inside and outside, NAN where not
 * known (the search then stays near the surface).  guess, spread [nn]: where the surface is expected, and within how many
 * voxels (> 0).  solve [nn]: 1 on the nodes asked for; the other nodes with a line are
 * measured.  face [nn] gets the height of the surface whose face the scan shows (NAN: none), clear [nn] 0 .. 1.  Scratch
 * from arena, given back.  0 on success, 1 when the measured lines give no rule (face and clear are then empty), -1 on
 * failure. */
int TrailFace_find(Arena_T arena, const TrailFaceLines *L, const uint8_t *solve, const float *ref, const float *lo,
                   const float *hi, const float *guess, const float *spread, const TrailFaceOpts *o, float *face, float *clear,
                   TrailFaceStats *st);

int TrailFace_selftest(void);

#endif
