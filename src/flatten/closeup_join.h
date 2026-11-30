#ifndef CLOSEUP_JOIN_INCLUDED
#define CLOSEUP_JOIN_INCLUDED

/* ============================================================================
 * closeup_join.h -- which close-ups are one sheet, and the stitch jobs that make each such group one surface
 * (2026-11-06, vesuvius-c-0f: the native port of the PHerc0358 10^3 close-up-all run's join rule; the user: "close-up
 * and then run another join phase (i.e. join close-ups)", goal "a very interesting 10^3 box which correctly joins
 * close-ups").  Each rule was learned on that run and its 5x5x5 pilot (output/closeup_all_*_20261106):
 *   - candidates: close-ups with a data point in one 8-vox block (each point and its +-1 vox neighbour), then at least
 *     min_pairs of B's data points within 1 vox of A's;
 *   - one layer in 3-D, both ways (big close-ups have no single rigid motion between their two flattenings): each data
 *     point of B takes A's nearest within reach + tang vox; A covers it when it lies within tang_vox beside A's normal
 *     there, and it is on A's layer within layer_vox across it.  Agreement = the smaller of the two ways' same / covered,
 *     at least agree over at least min_overlap covered points;
 *   - groups merge greedily by shared points, never across a pair that overlaps on another layer (no chaining of
 *     wraps through a third close-up), and never across the inventory's stacked-layer certificate: a chart of one group
 *     seen across the normal of a chart of the other (charts a group holds whole: seed + placed, less split ones);
 *   - per group, the members' tifxyz grids are placed on one canvas by rigid motions of their grids fitted on 3-D
 *     matches (within 1 vox) along the group's spanning tree (closeup_stitch then cuts, blends and checks the seams).
 * Writes <out>/join_b10.json (every pair tested, every merge, the groups; the 10^3 run's file shape) and
 * <out>/stitch/stitch_g<k>.json (closeup-stitch-v1) per group of >= 2.
 * ==========================================================================*/

#include <stddef.h>

typedef struct CloseupJoinStats {
    size_t closeups, candidates, sharing, joins, groups_multi, refused_layer, refused_certified;
} CloseupJoinStats;

/* Job (schema closeup-join-v1):
 *   {"closeups": [{"cid", "final" (the surface stem: <final>_surface.vmesh, _surface_attr.u8), "segment" (its tifxyz),
 *                  "seed_chart", "seed_attr" (the seed surface's chart.i32 / attr.u8), "adopt_csvs": [paths]}, ...],
 *    "certificate": stage2_layer_hits.csv, "min_hits": 3, "out": dir,
 *    "rule": {"min_pairs": 200, "layer_vox": 3, "tang_vox": 2, "reach_vox": 25, "agree": 0.97, "min_overlap": 500}}
 * 0 = written. */
int CloseupJoin_run(const char *job_path, CloseupJoinStats *st);

/* Consensus (2026-11-06; the user, on joined close-ups: "we *can* have overlaps ... it just means we need to resolve the
 * overlaps"): close-ups grown from different seeds over one territory mostly agree and part where one of them left the
 * others' wrap.  Clusters: close-ups joined by pairs on one layer over >= cons_min of their overlap (a join's
 * join_b10.json).  Inside a cluster every close-up votes on every other's data points by the 3-D test; a point some
 * voter places on another layer and none on its own is dropped (both versions of a one-to-one conflict go).  Writes
 * <out>/clean/<cid>_surface_attr.u8 (the dropped points no longer data), <out>/clean/<cid>/ (the tifxyz with the pixels
 * of dropped points masked), <out>/consensus.json (per cluster: what each member lost; the union before and after: its
 * cells and its stacking across members) and <out>/join_job.json (the join job over the cleaned close-ups, out = <out>):
 * the strict join then decides on what is left.  The job may name "attr" per close-up (its attributes instead of
 * <final>_surface_attr.u8).
 * FUSED JUNCTIONS (2026-11-06): with "charts" (the review sheet) and "certificate" in the job, each cluster's members then
 * give up a minimum-weight vertex cover of the certified pairs that cross them (per pair of members: the charts only one
 * holds by geometry over its kept points, linked when the certificate places them a layer apart; weight = the chart's
 * review vertices; a min cut) -- the cover's points (kept data within 1.5 vox of the chart's review vertices) are dropped
 * too, so no certified pair crosses the cleaned members; consensus.json counts them (junction_*), and join_job.json carries
 * "charts" on.  Every member of a cluster also gets <out>/clean/<cid>_charts.i32: the review charts it holds as cleaned
 * (by geometry over its kept points; int32, ascending) -- the adopt_only list of a join by adoption (ink_closeup) -- and
 * <out>/clean/<cid>_held_ids.i32: the review charts it holds by its OWN LABELS over its kept points (decoded through its
 * passes' first_chart_id and audits), every chart it holds any part of -- a join's certificate held_ids. */
typedef struct CloseupConsensusStats {
    size_t clusters, members, points, dropped;
    size_t junction_conflicts, junction_charts, junction_points;
    size_t self_pairs, self_charts, self_points;   /* each close-up's own certified pairs, the charts and points given up */
    size_t singles, singles_cleaned;               /* close-ups in no cluster holding own pairs / cleaned */
} CloseupConsensusStats;

int CloseupJoin_consensus(const char *job_path, const char *join_json, const char *out_dir, double cons_min,
                          CloseupConsensusStats *st);

/* The certificate's pairs with >= min_hits hits, one row each (chart_a,chart_b,hits): the same pairs any reader of the full
 * stage2_layer_hits.csv keeps at min_hits.  Every certificate reader (closeup_join's, ink_closeup's gate) counts a row's
 * "hits" column, so the compact form is read with the same min_hits as the full one.  0 = written. */
int CloseupJoin_certificate_pairs(const char *hits_csv, int min_hits, const char *out_csv);

/* A join member's REMAINDER: its data points (attributes 1 or 3 of member_attr, or of <member_final>_surface_attr.u8 when
 * member_attr is NULL or "-") that the joined surface does not hold -- farther than vox from its data vertices and its
 * data faces' centroids -- stay data; the rest become 0 in out_attr.  A refit pass on the member with out_attr is then the
 * part of its papyrus the join did not take, kept in the box as its own sheet.  *kept / *taken: data points.  0 = written. */
int CloseupJoin_remainder(const char *joined_stem, const char *member_final, const char *member_attr, const char *out_attr,
                          double vox, size_t *kept, size_t *taken);

int CloseupJoin_selftest(void);

#endif
