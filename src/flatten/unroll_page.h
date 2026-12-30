#ifndef UNROLL_PAGE_INCLUDED
#define UNROLL_PAGE_INCLUDED

#include <stdint.h>
#include <stdio.h>
#include "../common/arena.h"
#include "unroll_plan.h"

/* ============================================================================
 * unroll_page.h -- the comparison page with its top rows laid out by a plan
 * (unroll_plan.h).
 *
 * The old page's own pixels are moved, never rendered again: every coloured pixel
 * of the top rows goes with the piece the owner page names, by whole pixels, or
 * by the nearest pixel for the few pieces the plan turns.  Where pixels meet, a
 * piece's own papyrus lies over attached pieces, those over grown pixels, and
 * the larger piece over the smaller.  What lies directly under another piece can
 * go to a second page of the same size.  What lies under two or more is on neither
 * page, and the strip begins and ends on a cell of UNROLL_CELL_PX, so a few columns
 * of the first and last piece can fall off: the report counts both.  The rows below
 * the plan's keep every pixel.
 * ==========================================================================*/

typedef struct PageReport {
    uint64_t pixels[PLAN_CLASSES];      /* coloured pixels of the old top rows, by class (measured, attached, grown) */
    uint64_t shown[PLAN_CLASSES];       /* on the new page */
    uint64_t covered[PLAN_CLASSES];     /* directly under another piece: on the second page */
    uint64_t deeper[PLAN_CLASSES];      /* under two or more: on neither */
    uint64_t outside[PLAN_CLASSES];     /* of the pieces that only move: beyond the edge of a row */
    uint64_t turned;                    /* coloured pixels of the pieces the plan turns ... */
    int64_t  turning;                   /* ... and how many more (+) or fewer (-) the nearest pixel draws of them */
    uint64_t no_owner;                  /* coloured on the old page but owned by nothing: lost, should be 0 */
    uint64_t owned_black;               /* owned but black on the old page */
    uint64_t rest;                      /* coloured pixels of the rows below */
} PageReport;

/* The new page is out_page; covered_page may be NULL.  description: text for the page's ImageDescription, or NULL for a JSON
 * text that says how the page is laid out: rows (strip columns start..end begin at page column left, line top), from which old
 * page and which plan.  0; -1 on bad input or a failed step (message on stderr). */
int UnrollPage_make(Arena_T arena, const char *table, const char *plan, const char *owner_page, const char *old_page,
                    const char *out_page, const char *covered_page, const char *description, FILE *log, PageReport *report);

/* A drawn roll is packed at random on a page, one piece turned, then planned and laid out again: every pixel is back
 * at its place on the sheet.  Scratch in dir.  0 = pass. */
int UnrollPage_selftest(const char *dir);

#endif
