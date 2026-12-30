#ifndef ROLL_TURNS_INCLUDED
#define ROLL_TURNS_INCLUDED

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include "../common/arena.h"
#include "turn_fit.h"

/* ============================================================================
 * roll_turns.h -- which turn of the roll every place of a wound sheet in pieces
 * lies on.
 *
 * A piece's angle can be followed along the piece, so all its patches know their
 * turn up to one whole number.  Evidence between pieces fixes it:
 *   - layers: a ray to the axis meets one layer of the mesh after the other.  The
 *     scan shows how many sheets of papyrus lie between two of them, but a sheet
 *     may lack: where a piece faces itself two turns on and nothing of the mesh
 *     lies between, one sheet is missing in half the cases, in four of five if the
 *     contact is wide.  So a contact brings the chances of 0, 1, 2 ... turns;
 *     Only the next layer tells its number: chances added up over several gaps say
 *     nothing new, and with them the fit agreed with 84% of the fibre links it was
 *     not given, without them with 87% (PHerc0139 42^3, 12-29);
 *   - joins: the rim of one piece goes on as the rim of another, or a bundle of
 *     fibres runs from the one to the other, d = m;
 *   - patterns: across a gap in the sheet the same fibres go on, so their order,
 *     distances and strengths over the height come back on the other rim.  That
 *     speaks for or against d = m and tells nothing about any other d: such votes
 *     cost the same however far off a number is (with the cost of the joins, which
 *     grows, the many rims that happen to look a little alike pulled the outer
 *     turns together).  Votes against m first use up the joins that claim it.
 * A contact counts by its rays: many narrow ones do not outvote a wide one.
 * Two layers that lie on each other are never one turn, but for faults of the
 * mesh, while a sheet may well lack between two layers that touch.  It then lacks
 * over a whole hole; still every cell of the hole pays.  With a rebate for wide
 * holes a whole ring of missing sheets came almost free, and the fit opened one
 * that the scan does not show (PHerc0139, 12-29).
 * A join that would put two pieces on one turn where they lie on top of each
 * other fades: the mesh lets one of them fill holes of the other, and along the
 * rims of these islands the joins say "same turn" although the pieces are two
 * layers (a fit without joins agrees with one in nine of them, and with six in ten
 * of the joins between pieces that do not face each other).
 *
 * Contacts and joins count once for every two cells (a cell: the part of a piece
 * inside 1/16 turn and 256 voxels of height), however many patches bring them.
 *
 * Every cell gets a number.  A piece holds together, so a change of the number
 * inside it costs by the length of mesh between the cells; but meshes do change to
 * another layer on the way, and with one number a piece the whole of it stands
 * wrong then on one side.  roll_cut.h cuts the pieces there.  The fit is
 * turn_fit.h, once from nothing and once from the numbers the pieces bring, and
 * then the best mix of the two.  The largest pieces keep the number they bring,
 * whole; to the others theirs is only that start.  Constants: ROLL_TURNS_* in
 * pipeline_constants.h.
 * ==========================================================================*/

#define ROLL_NO_TURN INT32_MIN

typedef struct RollPatch {
    int32_t piece;
    int32_t own;                /* a number the piece brings (turn = psi + own), or ROLL_NO_TURN */
    float   psi;                /* angle followed along the piece, in turns */
    float   z;                  /* height, voxels from the top of the box */
    float   area;               /* voxels^2 */
} RollPatch;

typedef enum RollJoinKind {
    ROLL_JOIN_OPEN = 0,         /* a seam the mesh left open, or a bundle of fibres that runs across */
    ROLL_JOIN_MESH = 1,         /* a join the mesh made, inside a piece */
    ROLL_JOIN_PATTERN = 2       /* the fibres at two rims compared */
} RollJoinKind;

typedef struct RollJoin {       /* number[b] - number[a] = m if the join is right */
    int32_t a, b, m;            /* patches */
    int32_t kind;               /* RollJoinKind */
    float   weight;             /* log odds that the join is right, >= 0; of a pattern: below 0 speaks against it */
    float   length;             /* seam length, voxels */
} RollJoin;

enum { ROLL_LAYER_TURNS = 12 };

typedef struct RollLayer {      /* a contact: rays that meet the cell of patch p and, `hit` layers further in, that of q */
    int32_t p, q;
    int32_t step;               /* turns the angles add: turns between them = number[q] - number[p] + step */
    int32_t hit;                /* 1 = the next layer of the mesh; 2 = the next but one: tells only that the pieces face each other */
    float   rays;
    float   chance[ROLL_LAYER_TURNS];   /* of 0, 1, 2 ... turns between them; the last: that many or more */
} RollLayer;

typedef struct RollTurnsReport {
    int32_t       cells, held;  /* cells of all pieces; pieces that kept their number */
    size_t        ties;
    TurnFitReport fresh, brought, best;     /* the try from nothing, the one from the numbers brought, the best mix: the result */
    double        joins_kept;   /* share of the joins between two pieces that hold, by weight */
    double        patterns[2];  /* shares, by weight, of the votes for one turn that hold, and of those against */
    double        layers[4];    /* wide contacts of two pieces with the next layer that must be one turn, by rays: one turn
                                 * apart, the same turn or the wrong side, two, more */
} RollTurnsReport;

/* turn[n_patches]: the number of every patch, one for all patches of a cell; ROLL_NO_TURN where no chain of evidence leads to
 * a piece that keeps its number.  Pieces of at least hold_area keep their own number; if there is none, the largest piece with
 * a number does.  Returns 0, -1 on bad input or a fit that did not finish. */
int RollTurns_solve(Arena_T arena, int32_t n_pieces, const RollPatch *patch, int32_t n_patches, const RollJoin *join,
                    size_t n_joins, const RollLayer *layer, size_t n_layers, double hold_area, FILE *log, int32_t *turn,
                    RollTurnsReport *report);

/* turn[n_pieces]: the number that most of each piece's area brings (RollPatch.own), ROLL_NO_TURN where it brings none. */
void RollTurns_of_pieces(Arena_T arena, const RollPatch *patch, int32_t n_patches, int32_t n_pieces, int32_t *turn);

/* A synthetic roll in pieces comes back right, patch by patch, although a fourth of the joins, all joins of one island and the
 * numbers the small pieces bring are wrong and layers are missing; a piece that changes layer on the way is cut there and no other
 * is; patterns against a join turn a close decision; bad input is refused.
 * 0 = pass. */
int RollTurns_selftest(void);

#endif
