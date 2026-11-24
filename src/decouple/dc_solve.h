#ifndef DC_SOLVE_INCLUDED
#define DC_SOLVE_INCLUDED

/* ============================================================================
 * dc_solve.h -- the search: one candidate matching per region, chosen so that
 * the sheets they imply are consistent with the stacking evidence elsewhere.
 *
 * Constraint graph over segments: match edges (a chosen pair's two segments,
 * label (rho = gsign_p * gsign_q, k = 0)) and hard stack edges (rho, k). A
 * walk carries a state (sigma, phi): orientation gauge and layer potential;
 * across an edge (sigma, phi) -> (sigma * rho, phi + sigma * k). For a region
 * and a candidate, each of the candidate's pairs seeds a bounded breadth-first
 * walk (both segments at phi 0 in the region gauge, reach DC_EVIDENCE_REACH_VOX
 * along the sheets); a node reached with two different states is a violation.
 * Objective J = sum of local scores - DC_VIOLATION_PENALTY x violations.
 * Search: greedy (best local score) -> exact enumeration of small clusters of
 * regions sharing a port segment -> simulated annealing over (region,
 * candidate) moves -> first-improvement polish. Deterministic (DC_SEED).
 *
 * Writes region.chosen / runner_up / scores / v_greedy / v_chosen /
 * decided_by_evidence; `chosen` is an index within the region's candidates.
 * ==========================================================================*/

#include "dc_types.h"
#include "dc_tangle.h"
#include "dc_stack.h"
#include "dc_match.h"
#include "../common/arena.h"

typedef struct {
    int32_t v_greedy_total, v_final_total;
    int32_t n_decided_by_evidence, n_exact_clusters, n_annealed, n_polish_moves;
    int32_t conflicts_sign, conflicts_1, conflicts_2plus;   /* at the final state, by |delta phi| */
    int32_t *evidence_pair;     /* per region: a stack pair index on a conflicting walk of the greedy matching, or -1 */
} DcSolve;

int DcSolve_run(Arena_T arena, DcTangle *tg, const DcStack *st, const DcMatch *mt, DcSolve *out);

int DcSolve_selftest(void);

#endif
