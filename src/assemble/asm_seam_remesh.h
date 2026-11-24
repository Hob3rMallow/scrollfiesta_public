#ifndef ASM_SEAM_REMESH_INCLUDED
#define ASM_SEAM_REMESH_INCLUDED

#include <stddef.h>
#include <stdint.h>

#include "../common/arena.h"
#include "asm_types.h"

/* (2026-10-29, the user: when injectivity repair fails, "remesh! In particular, if the seam *is* a real seam you should
 * do identical edge collapses on both sides (or quasi-identical) in order to get everything to the highest quality while
 * not destroying evidence, and then try again.")
 *
 * The slivers of the charts member[] marks are removed by half-edge collapses -- no vertex ever moves; a collapsed vertex
 * is orphaned, so every per-vertex array and correspondence keeps its index.  A sliver's short edge on the boundary of a
 * REAL SEAM (a relation real_seam[] marks, with witnesses) is collapsed together with its counterpart across the seam:
 * the partner chart's boundary edge between the two vertices that witness, or lie nearest to, the edge's ends.  The
 * collapse is IDENTICAL when that edge exists and may collapse, QUASI-IDENTICAL when the partner already has a single
 * vertex there, and skipped when the partner cannot follow (so the two sides never drift apart).  The survivor of a
 * collapse is the end that carries more witnesses; witnesses of the removed end move to the survivor.  A collapse must
 * keep the link condition, fold no face in 3-D (normal turn) and fold no face in the chart's current layout.  The
 * interior is then cleaned by the mesher's post-weld pass (src/remesh/weld_cleanup.c: Surazhsky-Gotsman min-angle flips,
 * guarded interior collapses), and the trims of every correspondence of a changed chart are rebuilt
 * (AsmContinuity_retrim). */

typedef struct AsmSeamRemeshParams {
    double sliver_alt;        /* a face whose smallest 3-D altitude is under this (vox) is a sliver */
    double max_collapse_vox;  /* no collapsed edge is longer than this (the surface moves by at most that) */
    double match_vox;         /* a partner vertex this far from a collapsing end does not witness it */
    double normal_dot;        /* a re-pointed face's normal keeps at least this cosine with its old one */
} AsmSeamRemeshParams;

typedef struct AsmSeamRemeshStats {
    size_t charts_changed, slivers_before, slivers_after;
    size_t collapses, boundary_identical, boundary_quasi, boundary_skipped, interior;
    size_t weld_flips, weld_collapses, corr_moved, trims;
    double seconds;
} AsmSeamRemeshStats;

void AsmSeamRemesh_default_params(AsmSeamRemeshParams *p);

/* Remeshes the member charts in place (faces, boundary flags, area); real_seam (nullable, [n_rels]): the relations whose
 * witnesses make a boundary edge collapse a matched pair (NULL: every relation with witnesses between two member charts).
 * Returns -1 on failure. */
int AsmSeamRemesh_charts(Arena_T arena, AsmRun *run, const uint8_t *member, const uint8_t *real_seam,
                         const AsmSeamRemeshParams *p, AsmSeamRemeshStats *st);

/* Unit tests: returns the number of failures. */
int AsmSeamRemesh_selftest(void);

#endif
