#ifndef ASM_CONTACT_SPLIT_INCLUDED
#define ASM_CONTACT_SPLIT_INCLUDED

#include <stddef.h>
#include <stdint.h>

#include "../common/arena.h"
#include "asm_types.h"

/*
 * asm_contact_split -- charts that cross a contact (2026-10-21).
 *
 * Two charts that share a seam AND lie stacked on each other cannot both be one sheet: one of them runs from its own
 * wrap onto the other's band where the two wraps touch -- a prediction-level merge, two bands becoming one (PHerc0358
 * centred 4x5x5, relation 829: chart 1304 starts on one wrap and ends on the merged band beside chart 1289).  On that
 * box 134 of the layer assembly's 246 refused joins had it and none of its 1,372 joins.  The user's rule: attach the
 * part to the sheet it fits and put the leftovers elsewhere.  Two native passes:
 *   plan   (the layer assembly, after its grouping): for every refused join whose two charts are also stacked, each
 *          chart in turn is tested as the crossing one.  Its vertices are STACKED where the other piece's surface lies
 *          along their normal, ASM_CONTACT_STACK_MIN_VOX up to ASM_CONTACT_STACK_REACH local layer spacings away (the
 *          inventory's chart_layer_d, else the run's: no scroll's scale is built in); a graph Voronoi between the stacked vertices
 *          and the seam's witnesses gives its FREE part (faces whose three vertices are nearer the seam).  The chart
 *          whose free part is the larger share of it is the one that crosses (a parallel layer is free only in a sliver
 *          by the seam); at least ASM_CONTACT_MIN_FREE_FRACTION of it must be free.  Its free faces go to the piece
 *          that owns the rest of the contact, and the rest stays with its wrap.
 *   apply  (the next inventory, before relate): every planned chart is split into its free part, a new chart flagged
 *          ASM_CHART_CONTACT_CHILD with parent = the chart, and the rest, which keeps the chart's id.  Both keep the
 *          chart's flattening (a restriction of a valid map stays valid); the layer grouping never joins a contact
 *          child to its parent (AsmContactSplit_pair).
 */

/* Write <dir>/contact_split_plan.csv (one row per planned chart) and <dir>/contact_split_faces.txt (the machine
 * plan: "chart chart_faces n f1 .. fn" per line).  decision[] is the layer grouping's (3 = refused stacked);
 * root[c] is chart c's final piece (any id shared by its charts).  Returns the planned charts, or -1 on an I/O error. */
long AsmContactSplit_plan(Arena_T scratch, const AsmRun *run, const uint8_t *decision, const size_t *root,
                          const char *dir);

/* Apply a contact_split_faces.txt to a freshly cleaned run, before relate.  A line whose chart is missing, out of the
 * layout or has a different face count is skipped and counted.  Returns the charts split, or -1 on a read error. */
long AsmContactSplit_apply(AsmRun *run, const char *plan_path, size_t *skipped);

/* The relation joins a contact child to the chart it was split from. */
static inline int AsmContactSplit_pair(const AsmRun *run, const AsmRelation *r)
{
    if (r->a < 0 || r->b < 0 || (size_t)r->a >= run->n_charts || (size_t)r->b >= run->n_charts) return 0;
    const AsmChart *a = run->charts + r->a, *b = run->charts + r->b;
    return ((a->flags & ASM_CHART_CONTACT_CHILD) && a->parent == r->b) ||
           ((b->flags & ASM_CHART_CONTACT_CHILD) && b->parent == r->a);
}

/* Partition one chart: stacked[v] marks its stacked vertices, witness[] its seam witnesses.  free_face[f] = 1 for
 * the free part (the connected free component with the most witnesses).  Returns its face count. Exposed for tests. */
size_t AsmContactSplit_partition(Arena_T scratch, const AsmChart *c, const uint8_t *stacked,
                                 const int32_t *witness, size_t n_witness, uint8_t *free_face);

/* Fill out with the faces of src where take[f] == want (vertices compacted, boundary recomputed from the subset,
 * areas, centroid, box and singular values measured on the subset).  Returns 0, or -1 when no face is taken. */
int AsmContactSplit_subset(Arena_T arena, const AsmChart *src, const uint8_t *take, uint8_t want, AsmChart *out);

/* (2026-11-18, lqa23) The cut between a contact child and the chart it was cut from: the child's boundary edges whose two
 * ends are source vertices the parent's faces use too (a refined parent's midpoints carry no source vertex and are
 * skipped).  *edges and their 3-D *length; both 0 when the two share no edge.  Returns 0. */
int AsmContactSplit_cut(Arena_T scratch, const AsmChart *child, const AsmChart *parent, size_t *edges, double *length);

/* (lqa23) Mark the run's last n charts ASM_CHART_TRIM_CHILD: a stored layer assembly made before lqa23 (its
 * layer_assembly.json's trim_children.children).  -1, nothing marked, unless each is a contact child of an earlier chart. */
int AsmContactSplit_mark_trims(AsmRun *run, size_t n);

int AsmContactSplit_selftest(void);

#endif
