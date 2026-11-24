#ifndef JOIN_SELECT_INCLUDED
#define JOIN_SELECT_INCLUDED
#include "slice_match.h"

/* Maximum evidence-weight compatible set in each local conflict component.
 * Hard conflicts: shared endpoints, continuous crossings, raster touching.
 * Exact up to 24 candidates / 100000 search nodes. Larger/harder components
 * retain a safe incumbent and bounded two-for-one improvements. No global
 * region stitching or cross-plane combinatorial solve. Input sorted by score. */
void JoinSelect_run(Arena_T arena, const SliceMatchJoin *candidates, int n,
                     int radius, uint8_t *selected, int *exact, int *bounded);
int JoinSelect_selftest(void);
#endif
