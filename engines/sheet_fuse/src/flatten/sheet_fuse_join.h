/* ============================================================================
 * sheet_fuse_join.h -- placement for sheet_fuse: regions of one sheet joined the way a close-up places its
 * neighbours, by their 3-D contact with a fused surface.
 *
 * The user, 2026-11-30 (goal): "get initial meshing stage to match quality of close-up stage: correct placement, no
 * gaps, etc".  Measured on PHerc0358 col27's grow-join (the mid window, 8,080 regions): after every region was fused
 * (sheet_fuse.h) the holes left were almost all where ANOTHER region's papyrus lies on the hole's own plane -- 621,135
 * of 842,414 guarded fill nodes: pieces of the same sheet the grow-join left apart.  A close-up never leaves them apart:
 * ink_closeup's adoption (closeup_adopt.h) places a neighbouring chart by its 3-D contact with the fused surface (the
 * contacts are correspondences between the chart's own flattening and the surface's frame; a 2-D Procrustes places it).
 * Here the same is done for whole regions, on their fused SKINS (the valid nodes of each region's fused grid):
 *
 *   contacts    a node of region B within SHEET_FUSE_JOIN_CONTACT_VOX of a node of region A, on A's tangent plane
 *               (|offset along A's normal| <= SHEET_FUSE_JOIN_PLANE_VOX), normals within SHEET_FUSE_JOIN_NORMAL_DEG:
 *               B's frame point and its first-order foot in A's frame (ca_project's projection) -- the same papyrus
 *               shown twice, or B's edge continuing A's across a crack;
 *   placement   per region pair, the proper 2-D rigid motion of B's frame onto A's over the contacts (Procrustes,
 *               the worst SHEET_FUSE_JOIN_TRIM dropped, refitted); kept when it leaves at most SHEET_FUSE_JOIN_RMS_PX,
 *               the contacts span SHEET_FUSE_JOIN_EXTENT_PX, at least SHEET_FUSE_JOIN_MIN_CORR of them, their normals
 *               agree in sign (the same face of the sheet), and the reflected motion fits no better (a mirror: two
 *               faces of a fold, never one sheet in the reading handedness);
 *   merge       strongest pairs first, by union-find with motions; refused when the merged group would hold a pair of
 *               charts the inventory's certificate puts on different layers (stage2_layer_pairs, the close-ups' gate
 *               closeup_layer_gate_v1), or when it would lay papyrus over other papyrus: the close-up adoption's
 *               conflict gate for groups -- every group keeps its skin's frame occupancy (SHEET_FUSE_JOIN_OCC_PX cells
 *               in its root's frame); of the joining group's nodes that land on an occupied cell at least
 *               SHEET_FUSE_JOIN_AGREE_FRAC must lie within SHEET_FUSE_JOIN_AGREE_VOX of it in 3-D (the same papyrus shown
 *               twice; the close-up's agree_frac), and at most SHEET_FUSE_JOIN_STACK_FRAC of all its nodes may not
 *               ("stacked": a junction of two sheets, or a fold laid over the group); and a pair inside one group whose
 *               motions disagree by more than
 *               SHEET_FUSE_JOIN_LOOP_PX (a loop that does not close) is counted, never forced.
 * The caller fuses each merged group from its members' input faces carried by their motions into the group's frame
 * (the frame of its largest region).
 * ==========================================================================*/
#ifndef SHEET_FUSE_JOIN_H
#define SHEET_FUSE_JOIN_H

#include <stddef.h>
#include <stdint.h>

/* One region's fused skin: the valid nodes of its fused grid (sheet_fuse.h, SheetFuse_region). */
typedef struct SheetFuseSkin {
    size_t n;
    float  *pos;        /* [n*3] world (z, y, x) */
    float  *nrm;        /* [n*3] unit normal, normalize(tu x tv) in the region's frame */
    float  *tu, *tv;    /* [n*3] dX/du, dX/dv per px of uv's layout */
    double *uv;         /* [n*2] the node's place in the region's OUTPUT layout (v12c: the flattened layout the placement
                         * moves; the region's frame where no flattening reached it) */
    /* (v12d) the region's KEPT input faces' vertices (the no-drop rule's other layers, carried in the output layout): they
     * never make a contact, but they occupy the layout and land in the stacking gate like papyrus does */
    size_t kn;
    float  *kpos;       /* [kn*3] world (z, y, x) */
    double *kuv;        /* [kn*2] their places in the same layout as uv */
} SheetFuseSkin;
void SheetFuseSkin_free(SheetFuseSkin *s);

/* a 2-D rigid motion p -> R(c, s) p + t (proper: det +1) */
typedef struct SheetFuseMotion { double c, s, tx, ty; } SheetFuseMotion;
void SheetFuseMotion_identity(SheetFuseMotion *m);
void SheetFuseMotion_apply(const SheetFuseMotion *m, double u, double v, double *ou, double *ov);

enum {   /* a pair's verdict */
    SHEET_FUSE_JOIN_JOINED = 0, SHEET_FUSE_JOIN_FEW, SHEET_FUSE_JOIN_SHORT, SHEET_FUSE_JOIN_RMS, SHEET_FUSE_JOIN_MIRROR,
    SHEET_FUSE_JOIN_FACES, SHEET_FUSE_JOIN_CERTIFIED, SHEET_FUSE_JOIN_STACKED, SHEET_FUSE_JOIN_LOOP_OK,
    SHEET_FUSE_JOIN_LOOP_BAD,
    SHEET_FUSE_JOIN_VERDICTS
};
extern const char *const SheetFuseJoin_verdict_name[SHEET_FUSE_JOIN_VERDICTS];

typedef struct SheetFuseEdge {
    int32_t a, b;            /* region ids: b's frame -> a's frame */
    size_t contacts, kept;   /* contacts; kept by the trim */
    size_t opposite;         /* contacts whose normals disagree in sign */
    size_t landed, stacked;  /* the merge's stacking gate: the joining group's nodes on occupied cells; disagreeing */
    SheetFuseMotion m;       /* b -> a */
    double rms, rms_mirror, extent;
    double cu, cv;           /* the contacts' centroid in b's frame */
    double loop_px;          /* a pair inside one group: its two routes into the root differ by this over the span */
    int verdict;
} SheetFuseEdge;

/* the inventory's certificate: chart pairs on different layers (sorted keys lo << 32 | hi) */
typedef struct SheetFuseCert { uint64_t *key; size_t n; } SheetFuseCert;
/* "chart_a,chart_b,hits" (the compact certificate) or stage2_layer_hits.csv (one row a hit: a pair's rows counted);
 * pairs with at least min_hits.  A hit file with a `distance` column counts only hits farther than
 * SHEET_FUSE_JOIN_CERT_MIN_VOX (nearer, the probe met the same papyrus meshed twice, not another layer); the compact form
 * has no distances and cannot tell the two apart (warned).  0 on success (an empty path: no certificate, 0). */
int  SheetFuseCert_load(const char *csv, int min_hits, SheetFuseCert *c);
void SheetFuseCert_free(SheetFuseCert *c);

typedef struct SheetFuseJoinStats {
    size_t nodes, contacts, pairs, verdict[SHEET_FUSE_JOIN_VERDICTS], groups, grouped_regions, largest_group;
    double seconds;
} SheetFuseJoinStats;

/* The contact pairs of nreg regions (skins[k] belongs to region ids[k]) and their placements, sorted strongest first.
 * *edges malloc'd.  0 on success, -1 on no memory. */
int SheetFuseJoin_edges(const SheetFuseSkin *skins, const int32_t *ids, size_t nreg, SheetFuseEdge **edges,
                        size_t *nedges, SheetFuseJoinStats *st);

/* Merge the placed pairs (edges as SheetFuseJoin_edges sorted them; verdicts updated in place): group[k] = the index
 * (into ids) of region k's group root, motion[k] its frame into the root's frame.  The certificate (nullable) is read
 * through chart_region (the chart ids of the certificate -> region id) and region_index (region id -> index into ids,
 * -1 when absent).  The largest region (area[k]) of each pair's two groups stays the root.  0, -1 on no memory. */
int SheetFuseJoin_merge(const int32_t *ids, size_t nreg, const double *area, const SheetFuseSkin *skins,
                        SheetFuseEdge *edges, size_t nedges,
                        const SheetFuseCert *cert, const int32_t *chart_region, size_t nchart,
                        const int32_t *region_index, size_t nregion_ids, int32_t *group, SheetFuseMotion *motion,
                        SheetFuseJoinStats *st);

int SheetFuseJoin_selftest(void);

#endif /* SHEET_FUSE_JOIN_H */
