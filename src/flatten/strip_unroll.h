#ifndef STRIP_UNROLL_INCLUDED
#define STRIP_UNROLL_INCLUDED

#include <stddef.h>
#include <stdint.h>
#include "../common/arena.h"

/* ============================================================================
 * strip_unroll.h -- lay the pieces of a wound sheet on a strip by where they are
 * in the roll: across = turns counted inwards along the sheet, down = height in
 * the scan.
 *
 * Packing the pieces one after the other to save paper puts pieces from opposite
 * sides of the roll next to each other and true neighbours far apart.  Here every
 * piece gets one shift, never a stretch, and is told how far it stands turned
 * against its neighbours (the caller turns it and fits again), all from one
 * least-squares fit of
 *   - a smooth frame X(turn, height), Y(turn, height) shared by all pieces: a
 *     measured point of a piece must lie where the frame puts its turn and
 *     height;
 *   - every contact between two pieces that meet at the same turn: their rims
 *     must meet on the strip too;
 *   - where no papyrus is left, a step along the sheet is as long as the pieces
 *     measure it at the same angle on the turns nearby, or as the circle where
 *     nothing is known (weak: only empty stretches feel it).
 * Points and contacts that do not fit lose their pull smoothly and completely
 * (no threshold; a small rest would squeeze the empty stretches).  The
 * whole number of turns of a piece comes from turn_fit.h.
 * Solves: sparse_solve.h (SPD), one pattern for both axes and all rounds.
 * ==========================================================================*/

typedef struct UnrollSample {   /* a measured point of a piece */
    int32_t piece;
    float   turn;               /* turns inwards along the sheet, the piece's whole number included */
    float   z;                  /* height, voxels from the top of the box */
    float   radius;             /* voxels from the roll's axis */
    float   u, v;               /* the point on the piece as shown, px from its top left corner */
} UnrollSample;

typedef struct UnrollContact {  /* rims of two pieces that meet at the same turn */
    int32_t p, q;
    float   dx, dy;             /* corner of q minus corner of p that makes them meet, px */
    float   spread;             /* rms px of that offset along the contact */
    float   count;              /* contact samples behind it */
} UnrollContact;

typedef struct UnrollPlace {
    double  x, y;               /* where (u, v) = (0, 0) of the piece lies on the strip, px; the strip starts at 0 */
    double  misfit;             /* mean distance of the piece's points from the frame, px, far ones as UNROLL_FAR_PX */
    double  angle;              /* the turn about the middle of its points that fits the frame best, radians ... */
    double  misfit_turned;      /* ... and the misfit it would leave.  Not applied: the caller turns the points */
    int32_t samples;            /* 0 = the piece had no usable point and is not placed */
} UnrollPlace;

typedef struct UnrollReport {
    int32_t rounds;             /* weight rounds */
    int     converged;          /* 1 = the last round lowered the cost by less than UNROLL_DONE_SHARE */
    double  cost;
    double  last_move;          /* largest move of the last round, px */
    double  length;             /* strip length up to the last placed point, px */
    double  first_turn, last_turn;
    double  rise;               /* px of piece height per voxel of scan height */
    double  contact_median;     /* distance of the two sides of a contact, px, by contact length */
    double  contact_p90;
    size_t  contacts;
} UnrollReport;

/* place[n_pieces] out.  height_vox: height of the box.  Returns 0; -1 on bad input
 * (an index out of range, a value that is not finite) or a failed solve. */
int StripUnroll_place(Arena_T arena, int32_t n_pieces, const UnrollSample *samples, size_t n_samples,
                      const UnrollContact *contacts, size_t n_contacts, double height_vox,
                      UnrollPlace *place, UnrollReport *report);

/* The turn that makes scan height run straight down on each piece, from its own points only: angle[n_pieces] out,
 * radians, 0 where they do not tell (too few, or height does not rise steadily across the piece).  A piece that is alone
 * at its place bends the frame after itself, so a turned one shows no misfit there: this finds it. */
void StripUnroll_upright(Arena_T arena, int32_t n_pieces, const UnrollSample *samples, size_t n_samples, double *angle);

/* Break a strip of `columns` columns into n_rows rows of at most row_width columns: near each even share the column
 * with the least papyrus within +-reach.  papyrus[columns] = covered pixels per column.  cut[n_rows + 1] out, cut[0] =
 * 0, cut[n_rows] = columns.  Returns 0; -1 when the strip does not fit. */
int StripUnroll_rows(const uint32_t *papyrus, int32_t columns, int32_t row_width, int32_t n_rows, int32_t reach,
                     int32_t *cut);

/* A piece's coverage at reduced scale, for the overlap rule. */
typedef struct UnrollMask {
    const uint8_t *on;          /* h x w, 1 = papyrus */
    int32_t w, h;
    int32_t x, y;               /* corner on the strip at that scale */
} UnrollMask;

/* Shorten the stretches without papyrus: of a run of more than `longest` empty columns the middle is taken out.
 * moved[columns + 1] out: the new column of every old one (one that is taken out maps to where the cut is).  Returns the
 * new number of columns. */
int32_t StripUnroll_shorten(const uint32_t *papyrus, int32_t columns, int32_t longest, int32_t *moved);

/* Pieces that claim the same place.  Largest first (rank[] = the pieces in that order), a piece stays unless more than
 * `share` of it lies under pieces that stay.  parked[] in: 1 = the piece does not belong on the strip at all; out: 1 =
 * it does not stay.  A piece wider or taller than max_w x max_h always stays (it could not be parked).  hidden[i] out:
 * its cells under pieces that stay.  Returns the number of pieces that do not stay. */
int32_t StripUnroll_overlaps(Arena_T arena, const UnrollMask *mask, int32_t n, const int32_t *rank, int32_t columns,
                             int32_t rows, double share, int32_t max_w, int32_t max_h, uint8_t *parked, uint32_t *hidden);

/* Give every piece with parked[i] = 1 a free place in the band of rows [band_top, band_end) under the strip, as near as
 * possible to its own column, never on another piece and never across a row break (cut[0..n_rows]).  mask[i].x / .y =
 * its new corner.  Returns 0, or -1 when one does not fit. */
int StripUnroll_park(Arena_T arena, UnrollMask *mask, int32_t n, const int32_t *rank, int32_t columns, int32_t rows,
                     int32_t band_top, int32_t band_end, const int32_t *cut, int32_t n_rows, const uint8_t *parked);

/* A synthetic roll cut into pieces, with points, contacts and some wrong contacts: positions must come back; row
 * breaks; shortening; overlaps and parking.  0 = pass. */
int StripUnroll_selftest(void);

#endif
