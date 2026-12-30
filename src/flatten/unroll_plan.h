#ifndef UNROLL_PLAN_INCLUDED
#define UNROLL_PLAN_INCLUDED

#include <stdint.h>
#include <stdio.h>
#include "../common/arena.h"
#include "roll_turns.h"
#include "strip_unroll.h"

/* ============================================================================
 * unroll_plan.h -- where every piece of a packed comparison strip belongs when
 * the strip follows the roll.
 *
 * In:  a table file (roll_table.h) with what was measured, and the owner page: a
 *      uint16 page like the strip's top rows that says for every pixel which
 *      piece it moves with.
 * Out: <prefix>.tab (sections "place", "cut", "gap"), read by unroll_page.h, and
 *      <prefix>.csv for people.
 *
 * Steps: whole turn of every piece (roll_turns.h); pieces shown turned are set
 * upright by their own scan height, then by their neighbours; one fit places all
 * of them (strip_unroll.h); a piece that lies mostly under larger ones, or whose
 * turn nothing tells, is parked in a band below the roll, at its own angle; long
 * stretches without papyrus are shortened when the strip would not fit otherwise;
 * the strip is cut into rows where the least papyrus is.
 * Pieces are only moved, or moved and turned as a whole.  None is dropped, cut or
 * stretched.
 * ==========================================================================*/

/* Sections of the table: "piece", "patch" (RollPatch, own = the layout's number), "join" (RollJoin), "layer" (RollLayer),
 * "sample", "contact", "owner", "row", "box" (one double: the height of the box, voxels). */

typedef struct PlanPiece {      /* a piece shown on the old strip */
    int32_t id;
    float   u, v;               /* its centre, px of the piece as shown */
    float   x, y;               /* where that centre lies on the old strip (one long row) ... */
    float   angle;              /* ... and how far the piece was turned there, radians */
    float   area;               /* px of papyrus */
} PlanPiece;

typedef struct PlanSample {     /* a measured point of a piece */
    int32_t piece;
    float   psi, z, radius;     /* angle followed along the piece, turns; voxels from the top; voxels from the axis */
    float   u, v;
} PlanSample;

typedef struct PlanContact {    /* rims of two pieces that lie next to each other in the scan */
    int32_t p, q, step;         /* the same place of the sheet when number[q] - number[p] = step */
    float   pu, pv, qu, qv;     /* where on each piece */
    float   gap_u, gap_v;       /* from p's rim to q's along the sheet, in p's px */
} PlanContact;

typedef struct PlanOwner { int32_t id, piece; } PlanOwner;      /* owner code -> the piece its pixels move with, -1 none */

typedef struct PlanRow { int32_t start, end, left, top; } PlanRow;  /* old strip columns [start, end) begin at page column left, line top */

/* A pixel of the owner page: code 0 = nothing there. */
enum { PLAN_CODE_MASK = 16383, PLAN_CLASS_SHIFT = 14 };
enum { PLAN_MEASURED = 0, PLAN_ATTACHED = 1, PLAN_GROWN = 2, PLAN_CLASSES = 3 };    /* papyrus of the piece itself; another
                                 * piece's, attached to it by inference; grown from it into a gap */

typedef struct PlanPlace {
    int32_t  id, turn;          /* whole turns: turn of a point = psi + turn */
    double   x, y;              /* the piece's centre on the new strip, px; y from the top of its row */
    double   angle;             /* how far the piece as shown is turned there, radians */
    double   misfit;            /* mean distance of its points from the common frame, px */
    uint32_t cells, hidden;     /* its papyrus in cells of UNROLL_CELL_PX; of these under larger pieces */
    int32_t  parked;            /* 0; 1 = mostly under larger pieces; 2 = nothing tells its turn */
    int32_t  rank;              /* 0 = largest, lies on top */
} PlanPlace;

/* How far the pixels of a piece turn from the old strip to the new one; 0 = they only move, by whole pixels. */
double UnrollPlan_spin(const PlanPiece *piece, const PlanPlace *to);

typedef struct PlanGap { int32_t at, taken; } PlanGap;  /* px on the new strip; px of empty strip taken out there */

typedef struct PlanReport {
    RollTurnsReport turns;
    UnrollReport    place;
    int32_t pieces, turned, parked, unknown;
    double  turned_area, parked_area;   /* share of the papyrus */
    double  hidden_before, hidden;      /* share of the papyrus under other pieces: all on the strip; after parking */
    int32_t columns, taken, gaps;       /* px of new strip; px of empty strip taken out, in so many places */
    double  offset_y;                   /* page line of the top of the box, from the top of a row */
} PlanReport;

/* The turn numbers alone: writes section "piece" (int32 per piece). */
int UnrollPlan_turns(Arena_T arena, const char *table, const char *out, FILE *log, RollTurnsReport *report);

/* Pieces of at least hold_area (voxels^2) keep the turn number they bring.  0; -1 on bad input or a failed step (the message
 * is on stderr). */
int UnrollPlan_make(Arena_T arena, const char *table, const char *owner_page, double hold_area, const char *prefix, FILE *log, PlanReport *report);

#endif
