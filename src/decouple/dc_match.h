#ifndef DC_MATCH_INCLUDED
#define DC_MATCH_INCLUDED

/* ============================================================================
 * dc_match.h -- the candidate decisions of every region: non-crossing partial
 * matchings between its ports on different sides, each with a local score.
 *
 * DcMatch_run(arena, tg, out): for every region, the decidable ports are the
 * valid ones with a side; candidate edges join ports of different sides with a
 * score >= DC_SCORE_MIN (tangent, normal, stacking-offset and thickness
 * agreement, DC_SCORE_W_*); a candidate matching uses every port at most once,
 * at most `capacity` pairs, and no two pairs cross (on every side they share,
 * their ranks are in the same order). The empty matching (every port ends) is
 * always a candidate. A region with more than DC_REGION_MAX_PORTS decidable
 * ports, or more than DC_REGION_MAX_MATCHINGS matchings, is `too_complex` and
 * keeps the empty and the greedy matching only. Sets region.cand0 / n_cand /
 * greedy (the index of the best local score, within the region).
 * ==========================================================================*/

#include "dc_types.h"
#include "dc_tangle.h"
#include "../common/arena.h"

typedef struct {
    DcMatching *cand; int32_t n_cand;
    int32_t n_decidable, n_too_complex;
} DcMatch;

int   DcMatch_run(Arena_T arena, DcTangle *tg, DcMatch *out);
float DcMatch_edge_score(const DcPort *p, const DcPort *q);

int DcMatch_selftest(void);

#endif
