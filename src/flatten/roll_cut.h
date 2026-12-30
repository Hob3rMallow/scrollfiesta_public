#ifndef ROLL_CUT_INCLUDED
#define ROLL_CUT_INCLUDED

#include <stdint.h>
#include <stdio.h>
#include "../common/arena.h"
#include "roll_turns.h"
#include "unroll_plan.h"

/* ============================================================================
 * roll_cut.h -- cut the pieces of a packed comparison strip where they change to
 * another layer of the roll.
 *
 * In:  a table and an owner page (unroll_plan.h).
 * Out: the same two with every part as a piece of its own: <prefix>.tab and
 *      <prefix>_owner.tif, and <prefix>.csv, the list of cuts, for people.
 *
 * roll_turns.h gives every cell of a piece its turn.  The cells of a piece with one
 * number are one part.  A part keeps its shape and its angle; the parts of a piece
 * only move apart, by whole turns.  A pixel goes with the measured point of its
 * piece nearest to it.  A body attached to a piece is other papyrus and is not cut:
 * it goes with the part that has most of it.  Nothing is dropped.
 *
 * In the new table the numbers are the ones the pieces bring, so a plan made from it
 * uses them.  Two sections are new: "part" (int32 per piece: 0 = the largest part of
 * piece `id`, or all of it) and "torn" (RollTorn: the joins of the mesh that were cut).
 * ==========================================================================*/

typedef struct RollTorn { int32_t a, b; float length; } RollTorn;       /* patches; voxels */

typedef struct RollCutReport {
    RollTurnsReport turns;
    int32_t pieces, cut, parts;         /* pieces before; of these cut; pieces after */
    size_t  joins, torn;                /* joins of the mesh inside the pieces; of these cut */
    double  length, torn_length;        /* the same in voxels */
    double  area, apart;                /* voxels^2: all patches; those that are not in the largest part of their piece */
} RollCutReport;

/* The numbers alone: writes section "patch" (int32 per patch). */
int RollCut_turns(Arena_T arena, const char *table, double hold_area, const char *out, FILE *log, RollTurnsReport *report);

/* Pieces of at least hold_area (voxels^2) keep the number they bring and are not cut.  0; -1 on bad input or a failed step (the
 * message is on stderr).  Its test is the one of unroll_page.h: two pieces there swap layers half way. */
int RollCut_make(Arena_T arena, const char *table, const char *owner_page, double hold_area, const char *prefix, FILE *log, RollCutReport *report);

#endif
