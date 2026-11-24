#ifndef TLC_UNTANGLE_INCLUDED
#define TLC_UNTANGLE_INCLUDED

#include <stddef.h>
#include <stdint.h>

/* Total Lifted Content (Du, Aigerman, Zhou, Kovalsky, Yan, Kaufman, Ju, "Lifting Simplices to Find Injectivity",
 * ACM TOG 39(4), SIGGRAPH 2020) untangling of a 2-D triangle patch whose rim keeps its position.  Each triangle is
 * lifted to 4-D by appending its rest coordinates scaled by sqrt(alpha); the energy is the total area of the lifted
 * triangles, sum_t 1/2 sqrt(det(E^T E + alpha R^T R)) (E, R: the triangle's edge vectors in the map and at rest).  It is
 * smooth through inversions and at least the total |signed area|, which a fixed rim holds constant -- so its minimizers
 * for small alpha are maps with every triangle positively oriented.  Minimized by Gauss-Seidel sweeps of per-vertex
 * Newton steps; stops as soon as every face is strictly oriented.
 *
 * faces: [3 nf] local triples; rest: [nf] pointers to (length, along, height) (vertex 0 at the origin, vertex 1 at
 * (length, 0), vertex 2 at (along, height)); pos: [2 nv], moved in place for the vertices movable[] marks. */

typedef struct TlcStats { int sweeps, injective; size_t inverted_before, inverted_after; double energy_before, energy_after; } TlcStats;

/* Returns 0 when every face ends strictly oriented, 1 when max_sweeps ran out first (pos holds the last iterate), -1 on
 * error. */
int TlcUntangle_patch(size_t nv, size_t nf, const int32_t *faces, const double *const *rest, double *pos,
                      const uint8_t *movable, double alpha, int max_sweeps, TlcStats *st);

/* Unit tests: returns the number of failures. */
int TlcUntangle_selftest(void);

#endif
