#ifndef ASM_RECLOSE_INCLUDED
#define ASM_RECLOSE_INCLUDED
#include "asm_field.h"

/* ============================================================================
 * asm_reclose.h -- seam re-closure inside one certified root (2026-10-12).
 *
 * A bottom-up merge certifies the seams between its two children when they
 * meet; later corrections of ancestor merges move charts inside the root, so a
 * seam that closes a loop can drift past the seam tolerance by the end. At
 * selection such a required seam splits the root into separate pieces (a
 * tear) or, inside one piece, makes the cover remove a chart (82% of the tears
 * of the PHerc1218 10^3 run lay inside one root). The re-closure moves every
 * chart of a field by one rigid motion (a rotation about the chart's centroid
 * and a translation), solved by robust (Cauchy IRLS) Gauss-Newton over the
 * witness rows of every complete required seam between two of its charts, so
 * the drift spreads over the loop instead of sitting on one seam. Each chart's
 * own map is unchanged (rigid), so its metric certificate holds. The chart with
 * the most vertices is the gauge. Whether a motion is kept is the caller's
 * judgement (selection, contacts); this module only proposes it.
 * ==========================================================================*/

typedef struct AsmRecloseStats {
    size_t charts, seams;                  /* charts of the field; complete required two-chart seams used */
    size_t failing_before, failing_after;  /* of those seams, at the field's coordinates and at the proposal */
    size_t iterations;                     /* Gauss-Newton rounds taken */
    double max_move;                       /* largest vertex displacement of the proposal (vox) */
    double seconds;
} AsmRecloseStats;

/* Propose the re-closure motion of the field's charts. uv_out [2*field->nv] receives the moved coordinates (a copy of
 * field->uv when no seam fails); field->uv is not changed. Returns 0, or -1 on an input or solver failure. */
int AsmReclose_solve(Arena_T scratch, const AsmField *field, double *uv_out, AsmRecloseStats *st);

/* The field's material contacts at its own coordinates (before) and at uv (after); builds field->contacts when absent.
 * Returns 0 when both answers are complete, -1 otherwise (a caller must then refuse the motion). */
int AsmReclose_contacts(AsmField *field, const double *uv, AsmContactStats *before, AsmContactStats *after);

int AsmReclose_selftest(void);

#endif
