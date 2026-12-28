/* Local relabeling of the face partition before separation duplicates vertices. */
#ifndef OVERLAP_RECUT_INCLUDED
#define OVERLAP_RECUT_INCLUDED

#include "../common/arena.h"
#include "../common/mesh_types.h"

typedef struct {
    int32_t junction;
    int32_t target;
    int32_t moved;
    int32_t fewer_xy;
    double removed, inserted;
} OverlapRecutStats;

/* Internal to the separator. Requires the complete face adjacency of an
 * edge-manifold input. All triangles in a projected conflict are immutable.
 * Returns 1 on an accepted change, 0 with labels unchanged otherwise. */
int OverlapRecut_refine(Arena_T arena, const ComponentMesh *mesh,
                        size_t n_adj, const int32_t *fa, const int32_t *fb,
                        size_t n_pairs, const int32_t *pa, const int32_t *pb,
                        int32_t n_labels, int32_t *labels, OverlapRecutStats *out);

#endif
