/* uv_untangle.h -- a foldover-free 2-D layout of a triangle mesh with pinned vertices (2026-12-01).
 *
 * The user's "4. yes" (2026-12-01) to a 2-D untangler for sheet_fuse's bridges: their harmonic layout folds over in a
 * strongly concave hole, and v10d dropped the nodes of every turned face (col27 mid window: 8,644 bridged nodes lost
 * to the layout).  SLIM cannot start from a turned face, so the layout must be made fold-free first.
 *
 * Method: Garanzha, Kaporin, Kudryavtseva, Protais, Ray, Sokolov, "Foldover-free maps in 50 lines of code" (SIGGRAPH
 * 2021).  Per face, with J the Jacobian of the map from the face's REFERENCE shape (its 3-D triangle laid flat,
 * isometric) to its layout:
 *     A_ref ((1 - theta) |J|_F^2 + theta (1 + det J^2)) / chi_eps(det J),   chi_eps(D) = (D + sqrt(eps^2 + D^2)) / 2,
 * minimised over the free vertices while eps shrinks (the paper's continuation).  For eps > 0 a turned face (det <= 0)
 * costs a finite amount, so the minimiser can carry a fold through to the right side; as eps -> 0 the energy becomes a
 * barrier that keeps every face positive and pulls each towards an isometry of its 3-D shape (|J|^2 / det >= 2 with
 * equality for a similarity, (1 + det^2) / det >= 2 with equality at det 1).  Each eps: Newton steps, every face's 4x4
 * Hessian in J projected to positive semi-definite (eigenvalues clamped), assembled over the free vertices and solved
 * by TAUCS (sparse_solve's repeated-pattern factor), with an Armijo back-tracking line search on the energy.  The work
 * is bounded by step counts and measured progress (CLAUDE.md), never by wall time.
 *
 * A fixed boundary can make a fold-free layout impossible (a rim that overlaps itself): then the solve ends with turned
 * faces and says so; freeing a ring of vertices around the free set (the caller's choice) gives it room.
 */
#ifndef UV_UNTANGLE_H
#define UV_UNTANGLE_H

#include "../common/arena.h"

#include <stddef.h>
#include <stdint.h>

typedef struct UvUntangleOpts {
    int    max_outer;      /* eps continuation steps (the paper's outer loop) */
    int    max_newton;     /* Newton steps per eps */
    double theta;          /* weight of the area term (the paper: 1/128) */
    double rel_tol;        /* converged: every face positive and the energy's relative change under this */
} UvUntangleOpts;

typedef struct UvUntangleStats {
    size_t faces;          /* faces with a free vertex (the only ones the energy sees) */
    size_t free_verts;     /* free vertices in such faces */
    size_t turned_before, turned_after;   /* faces with det J <= 0 */
    double min_det_before, min_det_after; /* over those faces */
    double energy_after;   /* per unit reference area (2 + 2 theta... = 2 for an isometry at eps 0) */
    int    outer, newton;  /* steps taken */
    int    converged;      /* 1: every face positive and the energy settled */
} UvUntangleStats;

void UvUntangle_default_opts(UvUntangleOpts *o);

/* Lay out the free vertices of the mesh fold-free.
 *   ref [nv*3]: reference 3-D positions (each face's shape is its 3-D triangle, laid flat isometrically);
 *   uv  [nv*2]: the layout, in/out (only free vertices move; a free vertex must start finite);
 *   faces [nf*3]: triangles oriented so that a positive signed layout area is the right side up;
 *   fixed [nv]: nonzero = pinned (a vertex in no face is never moved).
 * Returns 0 when every face that has a free vertex ends with det J > 0, 1 when some stay turned (the layout is still
 * the solver's best, finite), -1 on bad input or no memory (uv unchanged).  Scratch from the arena (restored). */
int UvUntangle_solve(Arena_T arena, const float *ref, double *uv, size_t nv, const int32_t *faces, size_t nf,
                     const uint8_t *fixed, const UvUntangleOpts *o, UvUntangleStats *st);

/* Unit tests: a scrambled grid with a fixed square rim, a harmonic fill that folds in a star-shaped hole, a rim that
 * turns over (impossible: must say so, finite), a curved reference (a cylinder) laid flat, empty input.  0 on pass. */
int UvUntangle_selftest(void);

#endif
