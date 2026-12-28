/*
 * l1sync.h -- exact weighted-L1 integer synchronisation on a relation graph, as a min-cost circulation.
 *
 *     minimise  sum_e w_e | x[b_e] - x[a_e] - t_e |   over integer x
 *
 * Formulation, dual, recovery of the labels from the circulation's potentials and the integrality argument:
 * docs/wrap-index-l1-sync-mincost-flow-2026-10-13.md.  Solved with LEMON's NetworkSimplex (deps/src/lemon-1.3.1,
 * C++17 behind this C interface, like gco_wrap).  Deterministic: a fixed arc order gives byte-identical labels.
 *
 * Every connected component of the relation graph has its own gauge: x[lowest site id of the component] = 0.
 * Sites without any relation get x = 0.  Weights are scaled to integer capacities W_e = round(weight_scale * w_e);
 * a relation whose capacity rounds to 0 is ignored.
 */
#ifndef L1SYNC_INCLUDED
#define L1SYNC_INCLUDED

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct L1SyncStats {
    int64_t objective;      /* sum_e W_e |residual_e| at the optimum (integer units of weight_scale) */
    int64_t dual;           /* -totalCost of the circulation; equals objective (strong duality) when the build is right */
    int32_t sites;          /* sites with at least one relation */
    int32_t relations;      /* relations used (capacity > 0) */
    int32_t components;     /* connected components of the used relation graph */
    int32_t violated;       /* relations with a nonzero residual */
    int32_t saturated;      /* relations whose flow sits at +-W_e (every violated one does) */
    double  seconds;
} L1SyncStats;

/* n sites, m relations (a[e] -> b[e], integer target t[e], weight w[e] > 0).  x: [n] integer labels out.
 * flow: optional [m] out, the circulation on each relation (f_e = g(e+) - g(e-), |f_e| <= W_e).
 * Returns 0 on success, 1 on bad input, 2 when the network simplex did not report OPTIMAL (cannot happen for a
 * finite-capacity circulation), 3 when the primal objective and the dual disagree (a build error). */
int L1Sync_solve(int32_t n, int32_t m, const int32_t *a, const int32_t *b, const int32_t *t, const double *w,
                 double weight_scale, int32_t *x, int64_t *flow, L1SyncStats *st);

/* (2026-12-25) The same with a cost for each side of the target:
 *     minimise  sum_e up_e max(0, x[b_e] - x[a_e] - t_e) + dn_e max(0, t_e - x[b_e] + x[a_e])      (up, dn >= 0)
 * "at least t" is up = 0, "exactly t" up = dn; the arcs b -> a and a -> b of the circulation carry up and dn as capacities.  A
 * relation whose two capacities round to 0 is ignored. */
int L1Sync_solve_sides(int32_t n, int32_t m, const int32_t *a, const int32_t *b, const int32_t *t, const double *up, const double *dn,
                       double weight_scale, int32_t *x, L1SyncStats *st);

/* (2026-12-25) L1Sync_solve_sides for a million sites (l1sync_large.inc): sites that one relation holds as strongly as all their others together follow
 * it first; the rest is solved by the network simplex up to simplex_up_to sites (below 0: 100,000), by cost scaling above.  The cost is the same optimum;
 * among equally cheap answers it may choose another one.  left: optional, the sites and relations that remained for the flow solver. */
int L1Sync_solve_large(int32_t n, int32_t m, const int32_t *a, const int32_t *b, const int32_t *t, const double *up, const double *dn,
                       double weight_scale, int32_t simplex_up_to, int32_t *x, L1SyncStats *st, int32_t left[2]);

/* label[v] (its group's lowest site): the largest groups that hold together by `least` on their own, i.e. every way of splitting a group cuts relations
 * between its own sites that weigh at least `least` together.  rounds: optional. */
int L1Sync_tied(int32_t n, int32_t m, const int32_t *a, const int32_t *b, const double *w, double weight_scale, double least, int32_t *label, int32_t *rounds);

/* Parts (label[], as L1Sync_tied leaves them) whose sites' size[] adds up to less than `small` join the part they are tied to most strongly, strongest tie
 * first, ties of joined parts added up; two parts of `small` or more never join.  joined: optional, how many parts went. */
int L1Sync_attach(int32_t n, int32_t m, const int32_t *a, const int32_t *b, const double *w, double weight_scale, const double *size, double small, int32_t *label, int32_t *joined);
int L1Sync_large_selftest(void);

/* Fixtures with hand-computed optima, random graphs against brute force, determinism.  Returns failures. */
int L1Sync_selftest(void);

#ifdef __cplusplus
}
#endif

#endif
