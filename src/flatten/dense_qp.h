#ifndef VES_DENSE_QP_INCLUDED
#define VES_DENSE_QP_INCLUDED
#include <stddef.h>
#include "../common/arena.h"
/* Exact dual active-set QP (Goldfarb-Idnani) for few unknowns and many
 * inequality rows: minimize 1/2 x'Hx - target'x subject to A x <= upper.
 * Same arguments as ConvexQp_solve: H is lower COO, A general COO, duplicate
 * entries sum. The work is dense in n (two n x n matrices) and linear in the
 * nonzeros of A per iteration, so it suits the reduced-space steps (a few
 * coefficients per moving chart, tens of thousands of cutting planes).
 * Returns 1 with the minimizer in result, 0 when the rows are infeasible, and
 * -1 when it does not apply (H not positive definite, invalid input or the
 * iteration limit): the caller then uses another solver. Scratch comes from
 * `arena` and is released before returning. */
int DenseQp_solve(Arena_T arena,int n,int hn,const int *hr,const int *hc,const double *hv,
    const double *target,int m,int an,const int *ar,const int *ac,const double *av,
    const double *upper,double *result);
/* Scratch bytes DenseQp_solve takes from its arena (size a dedicated arena with it). */
size_t DenseQp_bytes(int n,int m,int an);
int DenseQp_selftest(void);
#endif
