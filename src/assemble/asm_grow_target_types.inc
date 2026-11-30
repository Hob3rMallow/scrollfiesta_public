/* asm_grow_target_types.inc -- CANDIDATE FILL MODE (2026-10-24): the types the growth and the fill see of ONE user-tagged
 * target rectangle.  The user: "for a given square submission, we use every hook and crook to fill every pixel with good,
 * high-quality, distortion-free papyrus in that area; pixels should only be black if, legitimately, no material exists on
 * the CT to fill them (i.e. it is a *real* material edge, rather than just 'hey we stopped connecting here')".
 * The logic lives in asm_grow_target.inc (included before alf_run_growjoin, asm_grow_join.inc); these types come first,
 * so asm_piece_grow.inc and the fill (asm_repair_layer_fill.inc) can hold a pointer to the round's hook.
 * Nothing here changes a run without a target: every hook pointer is NULL then. */

/* one sample of the candidate's covered pixels on the SOURCE sheet: its sheet px (u, v) (= that ribbon's UV, 1 px a vox),
 * its 3-D point and inward normal (from the sheet's tifxyz) and, after the resolution, its ANCHOR -- the nearest registered
 * source vertex within ASM_TARGET_MATCH_VOX (chart, vert; -1 none) and that distance */
typedef struct AgtSample { double u, v, p[3], n[3]; int32_t chart, vert; float d; } AgtSample;

/* the target JSON (the driver's candidate_fill.py locate): the candidate id, its sheet, the rect [u0, v0, u1, v1) in sheet
 * px, the voxel size (um, for the record's cm^2), the samples */
typedef struct AgtTargetIn { char candidate[128], sheet[256], path[1024]; double rect[4], voxel_um; AgtSample *s; size_t n; } AgtTargetIn;

/* the 2-D similarity SOURCE (u, v) -> a group's LAYOUT: (x, y) = (a u' - b v + tx, b u' + a v + ty), u' = m ? -u : u
 * (m: the source frame is the layout's mirror image); scale = hypot(a, b); rms over the anchors kept by the trimmed fit */
typedef struct AgtSim { double a, b, tx, ty, scale, rms; size_t anchors; int m; } AgtSim;

/* a rim node of the target group inside the rect, UNSTRIDED (every one; grow_rims.csv keeps every 16th): its last predicted
 * 3-D point and the band's last reason (asm_piece_grow.inc's why codes 1..11) */
typedef struct AgtRow { float z, y, x; uint8_t why; } AgtRow;
typedef struct AgtRows { AgtRow *r; size_t n, cap; } AgtRows;

/* What the growth and the fill of the TARGET GROUP see of the target this round.  Set serially before the parallel phases
 * (alf_run_growjoin), read inside them (apg_piece's phase 1 reads ct_band / absorb_prov / rect / sim only); its out arrays
 * are written only in apg_piece's serial phases, on the target group's own thread. */
typedef struct AgtHook {
    size_t root;                 /* the target group's root piece this round (its group id in the hash) */
    double rect[4];              /* the rect in the SOURCE frame, [u0, u1) x [v0, v1) as rect_px [u0, v0, u1, v1) */
    AgtSim sim;                  /* source -> the group's CURRENT layout frame (re-fitted from the anchors this round) */
    double box[4];               /* B's bbox [u_lo, u_hi, v_lo, v_hi] in that frame */
    int ct_band, absorb_prov;    /* the hooks on for this group (ASM_TARGET_CT_BAND, ASM_TARGET_ABSORB_PROVISIONAL) */
    AgtRows rows;                /* out: this round's unstrided why rows inside the rect */
    float *absorbed; size_t n_abs, cap_abs;   /* out: xyz of grown nodes accepted over another group's provisional material */
    float box3[6]; int has_box3;              /* the GROWTH WINDOW: the samples' 3-D box (z lo, z hi, y lo, y hi, x lo, x hi) widened by
                                               * ASM_TARGET_GROW_MARGIN_VOX; every active piece opens seeds only beside known nodes inside it */
} AgtHook;

/* (fill mode) is the 3-D point p (z, y, x) inside the growth window?  1 without a window (no target, or the margin <= 0) */
static inline int agt_hook_near3(const AgtHook *h, const float p[3])
{
    if (!h || !h->has_box3) return 1;
    return p[0] >= h->box3[0] && p[0] <= h->box3[1] && p[1] >= h->box3[2] && p[1] <= h->box3[3] && p[2] >= h->box3[4] && p[2] <= h->box3[5];
}

/* one verdict of a pair touching the target group (the joins' ledger row, for the record) */
typedef struct AgtJoinNote { int32_t other_piece; size_t other_group; char verdict[40]; int round, action; } AgtJoinNote;

/* the target as the rounds see it (asm_grow_target.inc holds the logic; the join round needs the type: it keeps `root`
 * current across the merges and notes the target's pairs' verdicts) */
typedef struct AgtState {
    const AgtTargetIn *in;
    int resolved;                     /* 1 once a target group is found */
    size_t root;                      /* the target group's root piece (follows the merges; agj_join_round updates it) */
    int32_t root_chart0;              /* its root chart at the resolution (a stable id for the record) */
    size_t n_pieces, n_anch, n_anch_root, votes_other;   /* samples anchored; of them in g*; other groups holding anchors */
    uint8_t *piece_active;            /* [n_pieces] 1 = a piece of g*'s group or of another anchored group */
    uint8_t *gactive;                 /* [n_pieces] by group root, recomputed by agt_group_active */
    AgtHook hook;                     /* what the growth sees (root, rect, sim, box, the hooks' switches) */
    double cover_inside, cover0, cover_prev, cover_now;   /* px of B inside the rect; covered before the rounds / last / now */
    double cover_round[ASM_GROWJOIN_ROUNDS+2]; int round_of[ASM_GROWJOIN_ROUNDS+2]; int n_cover;
    int stalled;                      /* rounds in a row under the stall gain */
    AgtJoinNote *jn; size_t n_jn, cap_jn;
    size_t absorbed_total, trimmed_faces; double trimmed_area;
    size_t piece_nv, piece_nf; double piece_area[5];      /* the target piece written: vertices, faces, area by provenance 1..4 */
    double piece_shift[2], piece_box[4];                  /* its uv shift to the origin (added to the layout's uv) and its bbox before it */
    char state[32];                   /* resolved / unresolved / few_anchors / fit / grid_too_large */
    double *fit_src, *fit_dst; uint8_t *fit_keep;         /* the fit's scratch (n samples) */
} AgtState;

static int agt_note_join(AgtState *st, int32_t other_piece, size_t other_group, const char *verdict, int round, int action);

static inline void agt_sim_apply(const AgtSim *s, double u, double v, double *x, double *y)
{
    if (s->m) u = -u;
    *x = s->a*u-s->b*v+s->tx; *y = s->b*u+s->a*v+s->ty;
}

/* (u, v) of a layout point: conj(c) (z - t) / |c|^2, then the mirror; -1 for a degenerate similarity */
static inline int agt_sim_invert(const AgtSim *s, double x, double y, double *u, double *v)
{
    double d = s->a*s->a+s->b*s->b;
    if (!(d > 1e-18)) return -1;
    x -= s->tx; y -= s->ty;
    *u = (s->a*x+s->b*y)/d; *v = (-s->b*x+s->a*y)/d;
    if (s->m) *u = -*u;
    return 0;
}

/* 1 when the layout point (x, y) lies inside the target rect (through the inverse similarity) */
static inline int agt_hook_inside(const AgtHook *h, double x, double y)
{
    double u = 0, v = 0;
    if (agt_sim_invert(&h->sim, x, y, &u, &v)) return 0;
    return u >= h->rect[0] && u < h->rect[2] && v >= h->rect[1] && v < h->rect[3];
}

static inline int agt_rows_push(AgtRows *rs, const float p[3], uint8_t why)
{
    if (rs->n == rs->cap) {
        size_t cap = rs->cap ? 2*rs->cap : 4096; AgtRow *nr = realloc(rs->r, cap*sizeof *nr);
        if (!nr) return -1;
        rs->r = nr; rs->cap = cap;
    }
    AgtRow *r = rs->r+rs->n++;
    r->z = p[0]; r->y = p[1]; r->x = p[2]; r->why = why;
    return 0;
}

static inline int agt_absorbed_push(AgtHook *h, const float p[3])
{
    if (h->n_abs == h->cap_abs) {
        size_t cap = h->cap_abs ? 2*h->cap_abs : 4096; float *na = realloc(h->absorbed, 3*cap*sizeof *na);
        if (!na) return -1;
        h->absorbed = na; h->cap_abs = cap;
    }
    memcpy(h->absorbed+3*h->n_abs, p, 3*sizeof *p); h->n_abs++;
    return 0;
}
