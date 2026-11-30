#ifndef BKFLOW_INCLUDED
#define BKFLOW_INCLUDED

#include <stdint.h>
#include <stddef.h>
#include "arena.h"

/* ============================================================================
 * bkflow.h -- s-t max-flow / min-cut by Boykov-Kolmogorov (search trees, augment,
 * adopt orphans; "An Experimental Comparison of Min-Cut/Max-Flow Algorithms for
 * Energy Minimization in Vision", PAMI 2004) with DOUBLE capacities, for the
 * large layered graphs of an Ishikawa labelling (~4e5 nodes, ~5e6 arcs a
 * scroll-label-snap tile). common/maxflow.h (Dinic, int64) stays for its small
 * binary-move graphs.
 *
 * The cut read back is the SINK side = the nodes that can reach the sink in the
 * residual graph at maximum flow (a breadth-first search after the flow). For
 * exact arithmetic that set is the same for every maximum flow, so a labelling
 * built from it does not depend on the algorithm or the arc order -- what
 * scroll-label-snap's solve_shifts reads from PyMaxflow (Graph[float], BK, whose
 * sink tree at termination is that set).
 *
 * Nodes 0..n-1; the source and sink are implicit. Capacities >= 0.
 * ==========================================================================*/

typedef struct BKFlow_T *BKFlow_T;

/* A graph over n nodes with room for arc_pairs pairwise edges (each edge = an
 * arc and its reverse); more are refused. Arena-allocated. NULL on bad sizes. */
BKFlow_T BKFlow_new(Arena_T arena, int32_t n, size_t arc_pairs);

/* Edge u -> v of capacity cap and v -> u of capacity rcap (PyMaxflow add_edge).
 * Returns 0, or -1 when the arc room is used up or an index is out of range. */
int BKFlow_add_edge(BKFlow_T g, int32_t u, int32_t v, double cap, double rcap);

/* Terminal capacities source -> v of cap_s and v -> sink of cap_t, accumulated
 * (PyMaxflow add_tedge: the common part is flow already). */
void BKFlow_add_tedge(BKFlow_T g, int32_t v, double cap_s, double cap_t);

/* Run the flow. Returns the max-flow value. */
double BKFlow_maxflow(BKFlow_T g);

/* After maxflow: sink_side[v] = 1 when v can reach the sink in the residual
 * graph, else 0 (the source side). Returns the number of sink-side nodes. */
int32_t BKFlow_sink_side(BKFlow_T g, uint8_t *sink_side);

/* In-process tests: hand-built cuts; random graphs against a brute-force
 * minimum cut (value) and an independent augmenting-path flow (value and the
 * residual sink set). Returns 0 if all pass. */
int BKFlow_selftest(void);

#endif
