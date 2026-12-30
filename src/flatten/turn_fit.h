#ifndef TURN_FIT_INCLUDED
#define TURN_FIT_INCLUDED

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include "../common/arena.h"

/* ============================================================================
 * turn_fit.h -- one whole number of turns per body of sheet, fitted to all ties
 * between the bodies at once.
 *
 * A body is a patch or a piece of the wound sheet whose own angle is already
 * followed (unwrapped); only its whole number of turns is unknown.  A tie says
 * what n[q] - n[p] should be:
 *   join          up = down = w   q goes on where p ends: the difference is m
 *   radial order  up = 0, down=w  q lies further in on a ray: at least m
 *   layer count   up = down = w   q is the next layer in, m turns further on
 *   not there     at = w          whatever the difference is, it is not m
 *   there or not  at = -w         it is m, but if not, how far off tells nothing
 * Cost of a tie: up * max(0, d - m) + down * max(0, m - d), d = n[q] - n[p]; at > 0 is the cost of m itself, at < 0 that of
 * everything but m.
 *
 * Without the votes for or against one difference (`at`: the rounds leave them out,
 * only TurnFit_improve and the cost reported count them) that sum is convex over the
 * whole numbers (L-natural convex), so moving the
 * best group of bodies by one turn, up or down, until no group helps reaches
 * its global minimum; the best group is an exact minimum cut (common/bkflow.h).
 * A tie two turns off is hardly worse evidence against a numbering than a tie
 * one turn off: one mistake explains both.  So the fit goes on with the cost
 * weight * log2(1 + turns off), which is 1 x the weight at one turn: each round
 * solves the convex problem again with every tie weighted by 1 / (1 + turns off)
 * (the tangent of that cost, so a round never raises it) and stops when nothing
 * more is gained.
 * No order of the input matters beyond the start values: the moved group is the
 * smallest one among the best.
 * ==========================================================================*/

enum { TURN_FIXED = -1 };   /* p of a tie to the reference, which stands at 0 and never moves */

typedef struct TurnTie {
    int32_t p, q;           /* the two bodies; p may be TURN_FIXED */
    int32_t m;              /* wanted (or smallest allowed) n[q] - n[p] */
    float   up, down;       /* cost per turn above and below m, >= 0 */
    float   at;             /* above 0: cost of m itself; below 0: cost, -at, of any other difference */
} TurnTie;

typedef struct TurnFitReport {
    int32_t moves;          /* minimum cuts that moved something */
    int32_t rounds;         /* rounds with new weights that lowered the cost */
    double  cost_start;     /* cost of the start values: weight * log2(1 + turns off) */
    double  cost_convex;    /* the same cost at the convex optimum */
    double  cost;           /* the same cost of the result */
    size_t  broken;         /* ties that do not hold in the result */
    int     stopped_early;  /* 1 = max_moves reached before the optimum: not finished */
} TurnFitReport;

/* turn[n]: start values in, fitted values out.  max_rounds = 0: the convex
 * optimum only.  max_moves bounds the minimum cuts (work, not a convergence
 * test: the report says when it was reached).  log: a line per stage, NULL = quiet.  Returns 0, or -1 on a tie with a
 * body out of range or a cost that is negative or not finite. */
int TurnFit_solve(Arena_T arena, int32_t n, const TurnTie *ties, size_t n_ties,
                  int32_t first_step, int32_t max_rounds,
                  int32_t max_moves, FILE *log, int32_t *turn, TurnFitReport *report);

/* From given values to ones that no body alone and no group found by a minimum cut betters by moving one, two or three turns in
 * or out (a vote against a turn may stand in the way of a single one), at the cost weight * log2(1 + turns off) itself.  The rounds above can stop short of that, and values put together by hand always do.  Ties between
 * the same two bodies should follow each other: each run of them is priced as one.  Never raises the cost.
 * other: the values of another try, or NULL; then groups may also take over its values, shifted by a turn or not. */
int TurnFit_improve(Arena_T arena, int32_t n, const TurnTie *ties, size_t n_ties, const int32_t *other, int32_t max_moves, FILE *log,
                    int32_t *turn, TurnFitReport *report);

/* 1 when the tie holds: no cost at these values. */
static inline int TurnTie_holds(const TurnTie *t, const int32_t *turn)
{
    const int32_t d = turn[t->q] - (t->p < 0 ? 0 : turn[t->p]);
    if (d == t->m) return !(t->at > 0.0f);
    return !(t->at < 0.0f) && !((d > t->m ? t->up : t->down) > 0.0f);
}

/* Random small problems against every assignment (convex optimum), the rounds
 * and improvements never cost more, a synthetic roll with wrong joins comes back right, empty
 * and invalid input.  0 = pass. */
int TurnFit_selftest(void);

#endif
