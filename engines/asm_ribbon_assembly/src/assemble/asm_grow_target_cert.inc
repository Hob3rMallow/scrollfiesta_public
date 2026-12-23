#include "common/ves_png.h"   /* the certificate rasters (VesPng_write_gray / _rgb) */
/* asm_grow_target_cert.inc -- the CERTIFICATE of the candidate fill mode (2026-10-24): why every pixel of the target rect
 * is what it is, re-measured in the target group's FINAL frame after the rounds.
 *
 * The user: "pixels should only be black if, legitimately, no material exists on the CT to fill them (i.e. it is a *real*
 * material edge, rather than just 'hey we stopped connecting here')".  A carried verdict goes stale (a node refused for
 * "another piece" whose piece has since joined) and would have to follow every non-rigid move, so nothing is carried: every
 * refusal is a deterministic function of (a point, a normal, the evidence, the surfaces), measured here once more with the
 * growth's own functions (apg_snap_w, apg_ct_band, apg_hash_conflict_dup), from
 *   - the group's final faces (MATERIAL: source / growth / fill / membrane, from the charts' provenance);
 *   - the enclosed HOLES after the fill's closing: a harmonic membrane over each (alf_harmonic, the fill's), probed at the
 *     membrane's point along its normal;
 *   - the empty pixels OUTSIDE the rim: the FRONTIER (an empty node beside a known one) is predicted from its known
 *     neighbours' frames as the band is (apg_jacobian / apg_polar), and the pixels behind it take the frontier's frame up
 *     to ASM_TARGET_PROBE_REACH_PX away; farther out the plane is a guess: UNREACHED, with the distance to the frontier.
 * The classes: a LEGITIMATE edge (no material: F0 silent and the CT band dark, chunks present; an adjacent wrap within the
 * contact bound but off the target's sheet; the group's own fold; left-out material off the sheet; outside the scan) or a
 * BLOCK the lane did not get past (another group's surface ON the sheet, source or provisional; an F0 ridge present but not
 * grown; F0 too far / ambiguous / merged / a CT gap; F0 silent but the CT band bright; a hole past the fill's cap; a MISSING
 * chunk of the probability or the scan).  The surfaces are the USED vertices only (the dedup's, trims' and cuts' dropped
 * faces leave orphan vertices in agj_hash_build's hash).
 * Written beside the exports: fill_verdict_<id>.png (the class byte over B's bbox, the layout frame, 1 px a vox),
 * fill_verdict_<id>_rgb.png (a fixed palette), fill_verdict_<id>_stop.png (the growth's last refusal code 1..11 near the
 * pixel's probe point, from the unstrided rim rows), fill_verdict_<id>_source.png / _source_rgb.png (the rect in the SOURCE
 * sheet's frame through the inverse similarity), fill_verdict_<id>.json (the histograms in px and cm^2, both frames). */

enum {
    AGT_C_NONE = 0,                                                /* a pixel of B's bbox outside the rect */
    AGT_C_SOURCE = 1, AGT_C_GROWN = 2, AGT_C_FILLED = 3, AGT_C_MEMBRANE = 4,
    AGT_C_EDGE_NO_MATERIAL = 10, AGT_C_EDGE_OTHER_WRAP = 11, AGT_C_EDGE_OWN_FOLD = 12, AGT_C_EDGE_OUTSIDE_SCAN = 13, AGT_C_EDGE_LEFT_OUT = 14,
    AGT_C_BLOCKED_SAME_SOURCE = 20, AGT_C_BLOCKED_SAME_PROV = 21,
    AGT_C_F0_PRESENT = 30, AGT_C_F0_FAR = 31, AGT_C_F0_AMBIGUOUS = 32, AGT_C_F0_MERGED = 33, AGT_C_F0_CT_GAP = 34, AGT_C_F0_NONE_CT_BRIGHT = 35,
    AGT_C_TOO_LARGE = 40,
    AGT_C_MISSING_PROB = 50, AGT_C_MISSING_CT = 51,
    AGT_C_UNREACHED = 60,
    AGT_C_COUNT = 64
};

static const char *agt_class_name(int c)
{
    switch (c) {
        case AGT_C_NONE: return "outside_rect";
        case AGT_C_SOURCE: return "material_source"; case AGT_C_GROWN: return "material_grown"; case AGT_C_FILLED: return "material_filled";
        case AGT_C_MEMBRANE: return "material_membrane";
        case AGT_C_EDGE_NO_MATERIAL: return "edge_no_material"; case AGT_C_EDGE_OTHER_WRAP: return "edge_other_wrap";
        case AGT_C_EDGE_OWN_FOLD: return "edge_own_fold"; case AGT_C_EDGE_OUTSIDE_SCAN: return "edge_outside_scan"; case AGT_C_EDGE_LEFT_OUT: return "edge_left_out_material";
        case AGT_C_BLOCKED_SAME_SOURCE: return "blocked_same_sheet_source"; case AGT_C_BLOCKED_SAME_PROV: return "blocked_same_sheet_provisional";
        case AGT_C_F0_PRESENT: return "blocked_f0_present_not_grown"; case AGT_C_F0_FAR: return "blocked_f0_ridge_too_far";
        case AGT_C_F0_AMBIGUOUS: return "blocked_f0_ambiguous"; case AGT_C_F0_MERGED: return "blocked_f0_merged_band"; case AGT_C_F0_CT_GAP: return "blocked_f0_ct_gap";
        case AGT_C_F0_NONE_CT_BRIGHT: return "blocked_f0_silent_ct_bright";
        case AGT_C_TOO_LARGE: return "blocked_hole_past_cap";
        case AGT_C_MISSING_PROB: return "missing_probability_chunk"; case AGT_C_MISSING_CT: return "missing_scan_chunk";
        case AGT_C_UNREACHED: return "unreached";
        default: return "unused";
    }
}

/* legitimately black: a real edge */
static int agt_class_legit(int c) { return c >= 10 && c <= 19; }
static int agt_class_material(int c) { return c >= 1 && c <= 4; }

static void agt_class_rgb(int c, uint8_t rgb[3])
{
    static const uint8_t tab[][4] = {
        {AGT_C_NONE, 0, 0, 0}, {AGT_C_SOURCE, 200, 200, 200}, {AGT_C_GROWN, 120, 200, 120}, {AGT_C_FILLED, 90, 160, 220}, {AGT_C_MEMBRANE, 160, 120, 220},
        {AGT_C_EDGE_NO_MATERIAL, 40, 40, 40}, {AGT_C_EDGE_OTHER_WRAP, 30, 60, 120}, {AGT_C_EDGE_OWN_FOLD, 60, 30, 100}, {AGT_C_EDGE_OUTSIDE_SCAN, 20, 20, 60},
        {AGT_C_EDGE_LEFT_OUT, 50, 80, 110},
        {AGT_C_BLOCKED_SAME_SOURCE, 255, 60, 60}, {AGT_C_BLOCKED_SAME_PROV, 255, 140, 60},
        {AGT_C_F0_PRESENT, 255, 255, 0}, {AGT_C_F0_FAR, 240, 200, 60}, {AGT_C_F0_AMBIGUOUS, 220, 170, 90}, {AGT_C_F0_MERGED, 200, 140, 40},
        {AGT_C_F0_CT_GAP, 160, 110, 40}, {AGT_C_F0_NONE_CT_BRIGHT, 255, 200, 160},
        {AGT_C_TOO_LARGE, 180, 60, 180}, {AGT_C_MISSING_PROB, 255, 0, 255}, {AGT_C_MISSING_CT, 200, 0, 200}, {AGT_C_UNREACHED, 90, 90, 90},
    };
    for (size_t k = 0; k < sizeof tab/sizeof tab[0]; k++) if (tab[k][0] == (uint8_t)c) { rgb[0] = tab[k][1]; rgb[1] = tab[k][2]; rgb[2] = tab[k][3]; return; }
    rgb[0] = rgb[1] = rgb[2] = 128;
}

/* the hash of the USED vertices of every registered chart (a face uses them), by group; the left-out charts absorbable */
static int agt_hash_build_used(const AsmRun *run, const int32_t *piece_of, const size_t *group, size_t n_source, ApgHash *hash)
{
    size_t nc = run->n_charts, expect = 0; int rc = -1; uint8_t *used = NULL; size_t cap_used = 0;
    apg_hash_free(hash);
    for (size_t c = 0; c < nc; c++) if (run->charts[c].xyz) expect += run->charts[c].nv;
    if (apg_hash_init(hash, expect+1, ASM_GROW_HASH_CELL)) return -1;
    for (size_t c = 0; c < nc; c++) {
        const AsmChart *ch = run->charts+c;
        if (!ch->xyz || !ch->nv) continue;
        if (ch->nv > cap_used) { uint8_t *nu = realloc(used, ch->nv); if (!nu) goto done; used = nu; cap_used = ch->nv; }
        memset(used, 0, ch->nv);
        for (size_t t = 0; t < 3*ch->nf; t++) used[ch->faces[t]] = 1;
        if (piece_of[c] >= 0 && AsmChart_registered(ch)) {
            int32_t g = (int32_t)group[piece_of[c]];
            for (size_t v = 0; v < ch->nv; v++) {
                if (!used[v]) continue;
                double uv[2]; AsmChart_point(ch, v, uv);
                if (apg_hash_add(hash, ch->xyz+3*v, uv[0], uv[1], g)) goto done;
                hash->grown[hash->n-1] = (uint8_t)(c >= n_source);
            }
        } else if (c < n_source && !AsmChart_registered(ch)) {
            for (size_t v = 0; v < ch->nv; v++) if (used[v] && apg_hash_add(hash, ch->xyz+3*v, 0, 0, APG_ABSORBABLE)) goto done;
        }
    }
    rc = 0;
done:
    free(used);
    return rc;
}

/* the nearest point of h within r of q: its index, or SIZE_MAX */
static size_t agt_hash_nearest(const ApgHash *h, const double q[3], double r)
{
    long a0 = (long)floor((q[0]-r)/h->cell), a1 = (long)floor((q[0]+r)/h->cell), b0 = (long)floor((q[1]-r)/h->cell), b1 = (long)floor((q[1]+r)/h->cell);
    long c0 = (long)floor((q[2]-r)/h->cell), c1 = (long)floor((q[2]+r)/h->cell);
    size_t best = SIZE_MAX; double bd = r*r;
    for (long a = a0; a <= a1; a++) for (long b = b0; b <= b1; b++) for (long c = c0; c <= c1; c++)
        for (size_t end = 0, i = apg_hash_range(h, apg_cell_key(h, a, b, c), &end); i != SIZE_MAX; i = apg_hash_step(h, i, end)) {
            const float *p = h->xyz+3*i; double d2 = (p[0]-q[0])*(p[0]-q[0])+(p[1]-q[1])*(p[1]-q[1])+(p[2]-q[2])*(p[2]-q[2]);
            if (d2 <= bd) { bd = d2; best = i; }
        }
    return best;
}

/* The class of an empty pixel from its probe point p and unit normal n (its layout point (u, v) for the own-fold test):
 * the scan's and the probability's chunks, the surfaces within the contact bound (the same sheet when the hit lies within
 * ASM_TARGET_SAME_SHEET_VOX of the probe along n), then F0 along n, then the CT band where F0 is silent. */
static int agt_probe_class(const ApgEvidence *ev, const ApgHash *hash, int32_t root, const double p[3], const double n[3], double u, double v,
                           double ct_ref)
{
    long iz = (long)floor(p[0]+0.5), iy = (long)floor(p[1]+0.5), ix = (long)floor(p[2]+0.5);
    if (iz < 0 || iy < 0 || ix < 0 || iz >= ev->prob->shape[0] || iy >= ev->prob->shape[1] || ix >= ev->prob->shape[2]) return AGT_C_EDGE_OUTSIDE_SCAN;
    if (!ZarrU8_present(ev->prob, iz, iy, ix)) return AGT_C_MISSING_PROB;
    if (ev->ct && !ZarrU8_present(ev->ct, iz, iy, ix)) return AGT_C_MISSING_CT;
    size_t hit = SIZE_MAX;
    int c = apg_hash_conflict_dup(hash, p, n, root, u, v, ASM_GROW_OTHER_VOX, ASM_GROW_SELF_VOX, ASM_GROW_SELF_UV, ASM_GROW_DUP_RATIO, &hit);
    if (c == 2) return AGT_C_EDGE_OWN_FOLD;
    if (c == 1 && hit != SIZE_MAX) {
        const float *q = hash->xyz+3*hit; double off = fabs((q[0]-p[0])*n[0]+(q[1]-p[1])*n[1]+(q[2]-p[2])*n[2]);
        if (hash->piece[hit] == APG_ABSORBABLE) return AGT_C_EDGE_LEFT_OUT;   /* a left-out chart's point off the plane */
        if (off <= ASM_TARGET_SAME_SHEET_VOX) return hash->grown[hit] ? AGT_C_BLOCKED_SAME_PROV : AGT_C_BLOCKED_SAME_SOURCE;
        return AGT_C_EDGE_OTHER_WRAP;
    }
    double s = 0, prom = 0;
    int w = apg_snap_w(ev, p, n, ASM_GROW_BAND_SNAP_VOX, &s, &prom);
    if (w == APG_OK) return AGT_C_F0_PRESENT;
    if (w == APG_FAR) return AGT_C_F0_FAR;
    if (w == APG_AMBIG) return AGT_C_F0_AMBIGUOUS;
    if (w == APG_THICK) return AGT_C_F0_MERGED;
    if (w == APG_GAP) return AGT_C_F0_CT_GAP;
    if (ev->ct && ct_ref > 0) { double sb = 0; if (apg_ct_band(ev, p, n, ct_ref, &sb)) return AGT_C_F0_NONE_CT_BRIGHT; }
    return AGT_C_EDGE_NO_MATERIAL;
}

/* a known node's frame from its known neighbours (apg_jacobian / apg_polar); 0 ok */
static int agt_known_frame(const AgGeo *g, const AgLayer *P, const AgLayer *state, size_t y, double h, double R[2][3], double n[3])
{
    double J[2][3];
    if (apg_jacobian(g, P, state, y, h, J)) return -1;
    return apg_polar(J, R, n);
}

/* the group's CT reference for the certificate: the median CT peak (within ASM_SOLID_CT_REACH_VOX along the normal) over
 * up to ASM_SOLID_CT_SAMPLES covered nodes whose scan chunk is PRESENT (a node outside the scan's coverage reads 0 and would
 * drag the fill's ag_ct_reference down); -1 without any */
static double agt_ct_reference(ZarrU8 *ct, const AgGeo *g, const AgLayer *P, const AgLayer *state, double *scratch)
{
    size_t n_cov = 0, m = 0, seen = 0;
    for (size_t p = 0; p < g->npages; p++) {
        size_t k0 = 0, n = ag_page_nodes(g, p, &k0); if (!ag_own(state, p)) continue;
        for (size_t t = 0; t < n; t++) n_cov += ag_u8(state, k0+t) == 1;
    }
    if (!n_cov) return -1;
    size_t step = n_cov > ASM_SOLID_CT_SAMPLES ? n_cov/ASM_SOLID_CT_SAMPLES : 1;
    for (size_t p = 0; p < g->npages && m <= ASM_SOLID_CT_SAMPLES; p++) {
        size_t k0 = 0, n = ag_page_nodes(g, p, &k0); if (!ag_own(state, p)) continue;
        for (size_t t = 0; t < n && m <= ASM_SOLID_CT_SAMPLES; t++) {
            size_t k = k0+t;
            if (ag_u8(state, k) != 1 || seen++%step) continue;
            const float *pn = ag_p3(P, k);
            if (!ZarrU8_present(ct, (long)floor(pn[0]+0.5), (long)floor(pn[1]+0.5), (long)floor(pn[2]+0.5))) continue;
            double c = ag_ct_peak(ct, g, P, state, k);
            if (c > 0) scratch[m++] = c;
        }
    }
    if (!m) return -1;
    qsort(scratch, m, sizeof *scratch, alf_double_cmp);
    return scratch[m/2];
}

typedef struct AgtCert {
    size_t W, H; long bx0, by0;                /* B's bbox raster: pixel (ix, iy) at layout (bx0 + ix, by0 + iy) */
    uint8_t *cls, *stop, *front; uint16_t *dist; /* the class, the growth's last refusal near the probe, the frontier pixel's class an UNREACHED
                                                 * pixel lies behind, the distance past the frontier */
    size_t hist[AGT_C_COUNT], shist[AGT_C_COUNT], stop_hist[16], unreached_by[AGT_C_COUNT];
    size_t inside, src_inside, src_w, src_h;
    size_t holes, holes_spanned, holes_large, frontier, probed;
    double ct_ref, seconds;
} AgtCert;

/* The certificate (the header above).  0 ok (also when B is past the raster bound: then nothing is written and *cert says so),
 * -1 on allocation failure. */
static int agt_certify(AgtState *st, const AsmRun *run, const int32_t *piece_of, const size_t *group, const AgjSurface *surf, size_t n_source,
                       const ApgEvidence *ev, const char *dir, AgtCert *cert)
{
    double t0 = ves_clock_sec(); int rc = -1; const double h = ASM_FILL_GRID_VOX;
    memset(cert, 0, sizeof *cert);
    if (!ev || !ev->prob) return 0;
    size_t nc = run->n_charts, n_mem = 0; size_t *mem = malloc((nc ? nc : 1)*sizeof *mem);
    ApgHash hash; memset(&hash, 0, sizeof hash); ApgHash rows; memset(&rows, 0, sizeof rows);
    AgGeo g; memset(&g, 0, sizeof g); AgLayer P, state, kind, bay; memset(&P, 0, sizeof P); memset(&state, 0, sizeof state); memset(&kind, 0, sizeof kind); memset(&bay, 0, sizeof bay);
    ApgNodes hq; memset(&hq, 0, sizeof hq);
    int32_t *src = NULL; uint16_t *depth = NULL; float *fp = NULL; double *fR = NULL; size_t *fifo = NULL, *fpix = NULL; size_t *ct_nodes = NULL; double *ct_vals = NULL;
    ApgEvidence *clones = NULL; int nthreads = ASM_GROW_TARGET_THREADS;
    if (!mem) goto done;
    for (size_t c = 0; c < nc; c++) if (piece_of[c] >= 0 && group[piece_of[c]] == st->root && AsmChart_registered(run->charts+c)) mem[n_mem++] = c;
    if (!n_mem) { rc = 0; goto done; }
    /* B's bbox raster */
    const double *b = st->hook.box;
    if (!isfinite(b[0]) || !isfinite(b[1]) || !isfinite(b[2]) || !isfinite(b[3])) { rc = 0; goto done; }
    cert->bx0 = (long)floor(b[0]); cert->by0 = (long)floor(b[2]);
    cert->W = (size_t)((long)ceil(b[1])-cert->bx0+1); cert->H = (size_t)((long)ceil(b[3])-cert->by0+1);
    if (cert->W*cert->H > (size_t)ASM_TARGET_MAX_PX) { fprintf(stderr, "[target] certificate: B %zux%zu px past the raster bound\n", cert->W, cert->H); rc = 0; goto done; }
    size_t NB = cert->W*cert->H;
    cert->cls = calloc(NB, 1); cert->stop = calloc(NB, 1); cert->front = calloc(NB, 1); cert->dist = calloc(NB, sizeof *cert->dist);
    src = malloc(NB*sizeof *src); depth = calloc(NB, sizeof *depth);
    if (!cert->cls || !cert->stop || !cert->front || !cert->dist || !src || !depth) goto done;
    for (size_t k = 0; k < NB; k++) src[k] = -1;
    /* 1. the group's grid (the layout box with B and the fill's margin), the final faces rasterized with their provenance */
    size_t W = 0, H = 0; double u0 = 0, v0 = 0;
    int dims = alf_grid_dims(run, mem, n_mem, 1, 1, &W, &H, &u0, &v0, st->hook.box);
    if (dims != 1) { fprintf(stderr, "[target] certificate: the group's grid %zux%zu is past the node bound\n", W, H); rc = 0; goto done; }
    ag_geo_init(&g, W, H);
    {
        const float pz[3] = {0, 0, 0}; const uint8_t empty = 0, outside = 2, k0 = 0;
        if (ag_layer_init(&P, &g, 3*sizeof(float), pz, NULL) || ag_layer_init(&state, &g, 1, &empty, &outside) || ag_layer_init(&kind, &g, 1, &k0, NULL)) goto done;
    }
    for (size_t k = 0; k < n_mem; k++) {
        size_t c = mem[k]; const AsmChart *ch = run->charts+c;
        uint8_t kd = (uint8_t)(c < n_source ? AGT_C_SOURCE : surf[c-n_source].kind == 2 ? AGT_C_GROWN : surf[c-n_source].kind == 3 ? AGT_C_MEMBRANE : AGT_C_FILLED);
        for (size_t t = 0; t < ch->nf; t++) {
            const int32_t *f = ch->faces+3*t; double q[3][2];
            for (int a = 0; a < 3; a++) AsmChart_point(ch, (size_t)f[a], q[a]);
            double det = (q[1][0]-q[0][0])*(q[2][1]-q[0][1])-(q[2][0]-q[0][0])*(q[1][1]-q[0][1]);
            if (!(fabs(det) > 1e-12)) continue;
            double bu0 = fmin(q[0][0], fmin(q[1][0], q[2][0])), bu1 = fmax(q[0][0], fmax(q[1][0], q[2][0]));
            double bv0 = fmin(q[0][1], fmin(q[1][1], q[2][1])), bv1 = fmax(q[0][1], fmax(q[1][1], q[2][1]));
            long i0 = (long)ceil((bu0-u0)/h), i1 = (long)floor((bu1-u0)/h), j0 = (long)ceil((bv0-v0)/h), j1 = (long)floor((bv1-v0)/h);
            for (long j = j0 < 0 ? 0 : j0; j <= j1 && j < (long)H; j++) for (long i = i0 < 0 ? 0 : i0; i <= i1 && i < (long)W; i++) {
                double x = u0+(double)i*h, y = v0+(double)j*h;
                double l1 = ((x-q[0][0])*(q[2][1]-q[0][1])-(q[2][0]-q[0][0])*(y-q[0][1]))/det;
                double l2 = ((q[1][0]-q[0][0])*(y-q[0][1])-(x-q[0][0])*(q[1][1]-q[0][1]))/det;
                double l0 = 1-l1-l2;
                if (l0 < -1e-9 || l1 < -1e-9 || l2 < -1e-9) continue;
                size_t node = ag_at(&g, (size_t)i, (size_t)j); if (ag_u8(&state, node)) continue;
                float *pn = ag_p3w(&P, node);
                for (int d = 0; d < 3; d++) pn[d] = (float)(l0*ch->xyz[3*(size_t)f[0]+(size_t)d]+l1*ch->xyz[3*(size_t)f[1]+(size_t)d]+l2*ch->xyz[3*(size_t)f[2]+(size_t)d]);
                ag_set_u8(&state, node, 1); ag_set_u8(&kind, node, kd);
            }
        }
    }
    /* 2. the closing and the outside flood, as the fill's (alf_piece 1b, 2); the enclosed holes spanned by a membrane */
    {
        const uint8_t z8 = 0; double close_r = ASM_FILL_CLOSE_VOX/h;
        if (ag_layer_init(&bay, &g, 1, &z8, NULL) || ag_closing(&g, &state, close_r, &bay)) goto done;
        for (size_t p = 0; p < g.npages; p++) {
            size_t k0 = 0, np = ag_page_nodes(&g, p, &k0); if (!ag_own(&bay, p)) continue;
            for (size_t t = 0; t < np; t++) if (ag_u8(&bay, k0+t) && ag_u8(&state, k0+t)) ag_set_u8(&bay, k0+t, 0);
        }
        if (ag_flood_outside(&g, &state, &bay)) goto done;
    }
    if (agt_hash_build_used(run, piece_of, group, n_source, &hash)) goto done;
    ct_nodes = malloc((ASM_SOLID_CT_SAMPLES+2)*sizeof *ct_nodes); ct_vals = malloc((ASM_SOLID_CT_SAMPLES+2)*sizeof *ct_vals);
    if (!ct_nodes || !ct_vals) goto done;
    cert->ct_ref = ev->ct ? agt_ct_reference(ev->ct, &g, &P, &state, ct_vals) : -1;
    {   /* the holes: each enclosed component of empty nodes; up to the fill's cap a harmonic membrane over its rim (state 3),
         * past it state 9 (no membrane, no probe) */
        for (size_t p = 0; p < g.npages; p++) {
            size_t k0 = 0, np = ag_page_nodes(&g, p, &k0);
            if (state.pg[p] == state.imp[1]) continue;
            for (size_t t = 0; t < np; t++) {
                size_t seed = k0+t;
                if (ag_u8(&state, seed)) continue;
                size_t qt = hq.n, head = hq.n, rim = 0;
                ag_set_u8(&state, seed, 3); if (apg_nodes_push(&hq, seed)) goto done;
                while (head < hq.n) {
                    size_t node = hq.v[head++], nb[4]; int m = ag_nb4(&g, node, nb);
                    for (int k = 0; k < m; k++) {
                        uint8_t sk = ag_u8(&state, nb[k]);
                        if (!sk) { ag_set_u8(&state, nb[k], 3); if (apg_nodes_push(&hq, nb[k])) goto done; }
                        else if (sk == 1) rim++;
                    }
                }
                size_t tail = hq.n, n_hole = tail-qt; cert->holes++;
                double area = (double)n_hole*h*h;
                if (area > ASM_FILL_MAX_AREA_CLOSED || !rim) {
                    for (size_t q = qt; q < tail; q++) ag_set_u8(&state, hq.v[q], 9);
                    cert->holes_large++; continue;
                }
                /* the membrane: the rim mean, then the exact harmonic continuation (the pages made first, serially) */
                double mean[3] = {0, 0, 0}; size_t nm = 0;
                for (size_t q = qt; q < tail; q++) {
                    size_t node = hq.v[q], nb[4]; int m = ag_nb4(&g, node, nb);
                    for (int k = 0; k < m; k++) if (ag_u8(&state, nb[k]) == 1) { const float *pk = ag_p3(&P, nb[k]); for (int d = 0; d < 3; d++) mean[d] += pk[d]; nm++; }
                }
                for (size_t q = qt; q < tail; q++) { float *pq = ag_p3w(&P, hq.v[q]); for (int d = 0; d < 3; d++) pq[d] = (float)(mean[d]/(double)(nm ? nm : 1)); }
                if (alf_harmonic(&g, &P, &state, alf_held_covered, hq.v+qt, n_hole)) { for (size_t q = qt; q < tail; q++) ag_set_u8(&state, hq.v[q], 9); cert->holes_large++; continue; }
                cert->holes_spanned++;
            }
        }
    }
    /* 3. the frontier: an outside node (state 2) beside a known one, predicted from its known neighbours' frames; the BFS
     *    behind it over the outside nodes of B's bbox, each pixel keeping its nearest frontier pixel and the distance */
    {
        size_t nf = 0, cap_f = 4096;
        fp = malloc(3*cap_f*sizeof *fp); fR = malloc(6*cap_f*sizeof *fR); fifo = malloc(NB*sizeof *fifo); fpix = malloc(cap_f*sizeof *fpix);
        if (!fp || !fR || !fifo || !fpix) goto done;
        size_t qh = 0, qt = 0;
        for (size_t iy = 0; iy < cert->H; iy++) for (size_t ix = 0; ix < cert->W; ix++) {
            long i = lround(((double)(cert->bx0+(long)ix)-u0)/h), j = lround(((double)(cert->by0+(long)iy)-v0)/h);
            if (i < 0 || j < 0 || i >= (long)W || j >= (long)H) continue;
            size_t node = ag_at(&g, (size_t)i, (size_t)j); if (ag_u8(&state, node) != 2) continue;
            size_t nb[4]; int m = ag_nb4(&g, node, nb); double pred[3] = {0, 0, 0}, Rs[2][3] = {{0, 0, 0}, {0, 0, 0}}; int used = 0;
            for (int k = 0; k < m; k++) {
                size_t y = nb[k]; if (ag_u8(&state, y) != 1) continue;
                double R[2][3], n[3]; if (agt_known_frame(&g, &P, &state, y, h, R, n)) continue;
                double du = ((double)ag_ci(&g, node)-(double)ag_ci(&g, y))*h, dv = ((double)ag_cj(&g, node)-(double)ag_cj(&g, y))*h;
                const float *py = ag_p3(&P, y);
                for (int d = 0; d < 3; d++) { pred[d] += (double)py[d]+R[0][d]*du+R[1][d]*dv; Rs[0][d] += R[0][d]; Rs[1][d] += R[1][d]; }
                used++;
            }
            if (!used) continue;
            if (nf == cap_f) {
                size_t cap2 = 2*cap_f;
                float *nfp = realloc(fp, 3*cap2*sizeof *nfp); if (nfp) fp = nfp;
                double *nfR = realloc(fR, 6*cap2*sizeof *nfR); if (nfR) fR = nfR;
                size_t *nfx = realloc(fpix, cap2*sizeof *nfx); if (nfx) fpix = nfx;
                if (!nfp || !nfR || !nfx) goto done;
                cap_f = cap2;
            }
            for (int d = 0; d < 3; d++) { fp[3*nf+(size_t)d] = (float)(pred[d]/used); fR[6*nf+(size_t)d] = Rs[0][d]/used; fR[6*nf+3+(size_t)d] = Rs[1][d]/used; }
            size_t k = iy*cert->W+ix; src[k] = (int32_t)nf; depth[k] = 1; fpix[nf] = k; fifo[qt++] = k; nf++;
        }
        cert->frontier = nf;
        /* every outside pixel's NEAREST frontier pixel (Euclidean): the seed propagates over 8 neighbours with re-relaxation
         * (Danielsson's transform, exact to about a pixel); depth = 1 + that distance in px. A plain FIFO BFS handed every
         * column the seed straight below it (the 4x5x5 synth certificate's vertical streaks, 2026-10-24). */
        {
            static const int dx8[8] = {-1, 1, 0, 0, -1, 1, -1, 1}, dy8[8] = {0, 0, -1, 1, -1, -1, 1, 1};
            uint8_t *inq = calloc(NB, 1); if (!inq) goto done;
            size_t qn = qt; qh = 0;                      /* fifo[NB] as a circular queue: qt = tail, qn = members */
            for (size_t q = 0; q < qn; q++) inq[fifo[q]] = 1;
            while (qn) {
                size_t k = fifo[qh]; qh = (qh+1 == NB) ? 0 : qh+1; qn--; inq[k] = 0;
                long ix = (long)(k%cert->W), iy = (long)(k/cert->W);
                size_t fk = fpix[(size_t)src[k]]; long fx = (long)(fk%cert->W), fy = (long)(fk/cert->W);
                for (int e = 0; e < 8; e++) {
                    long nx = ix+dx8[e], nyy = iy+dy8[e];
                    if (nx < 0 || nyy < 0 || nx >= (long)cert->W || nyy >= (long)cert->H) continue;
                    size_t k2 = (size_t)nyy*cert->W+(size_t)nx;
                    double d2 = (double)(nx-fx)*(double)(nx-fx)+(double)(nyy-fy)*(double)(nyy-fy);
                    if (src[k2] >= 0) {
                        size_t ok = fpix[(size_t)src[k2]]; long ox = (long)(ok%cert->W), oy = (long)(ok/cert->W);
                        double o2 = (double)(nx-ox)*(double)(nx-ox)+(double)(nyy-oy)*(double)(nyy-oy);
                        if (o2 <= d2) continue;
                    } else {
                        long i = lround(((double)(cert->bx0+nx)-u0)/h), j = lround(((double)(cert->by0+nyy)-v0)/h);
                        if (i < 0 || j < 0 || i >= (long)W || j >= (long)H) continue;
                        if (ag_u8(&state, ag_at(&g, (size_t)i, (size_t)j)) != 2) continue;
                    }
                    src[k2] = src[k];
                    { double dd = 1.0+sqrt(d2); depth[k2] = (uint16_t)(dd >= 65535.0 ? 65535 : lround(dd)); }
                    if (!inq[k2]) { inq[k2] = 1; fifo[qt] = k2; qt = (qt+1 == NB) ? 0 : qt+1; qn++; }
                }
            }
            free(inq);
        }
    }
    /* the unstrided rim rows (the growth's last refusals) as a 3-D hash: piece = the why code */
    if (apg_hash_init(&rows, st->hook.rows.n+1, 2.0)) goto done;
    for (size_t k = 0; k < st->hook.rows.n; k++) { const AgtRow *r = st->hook.rows.r+k; float p3[3] = {r->z, r->y, r->x}; if (apg_hash_add(&rows, p3, 0, 0, (int32_t)r->why)) goto done; }
    /* 4. every pixel of B inside the rect: its class (the probes in parallel, each thread its own evidence handles) */
    clones = calloc((size_t)nthreads, sizeof *clones); if (!clones) goto done;
    {
        int bad = 0; long ny = (long)cert->H, iy = 0;
#pragma omp parallel num_threads(ASM_GROW_TARGET_THREADS)
        {
            int t = omp_get_thread_num(); ApgEvidence *e = clones+t; int mine_bad = 0;
            if (apg_evidence_clone(ev, e)) mine_bad = 1;
            size_t probed = 0;
#pragma omp for schedule(dynamic, 8)
            for (iy = 0; iy < ny; iy++) {
                if (mine_bad || bad) continue;
                for (size_t ix = 0; ix < cert->W; ix++) {
                    size_t k = (size_t)iy*cert->W+ix; double x = (double)(cert->bx0+(long)ix), y = (double)(cert->by0+(long)iy);
                    if (!agt_hook_inside(&st->hook, x, y)) { cert->cls[k] = AGT_C_NONE; continue; }
                    long i = lround((x-u0)/h), j = lround((y-v0)/h);
                    if (i < 0 || j < 0 || i >= (long)W || j >= (long)H) { cert->cls[k] = AGT_C_UNREACHED; continue; }
                    size_t node = ag_at(&g, (size_t)i, (size_t)j); uint8_t s = ag_u8(&state, node); int cls = AGT_C_UNREACHED;
                    double p[3] = {0, 0, 0}, n[3] = {0, 0, 0}; int have = 0;
                    if (s == 1) cls = ag_u8(&kind, node);
                    else if (s == 9) cls = AGT_C_TOO_LARGE;
                    else if (s == 3) {                              /* a hole: the membrane's point and normal */
                        const float *pn = ag_p3(&P, node); for (int d = 0; d < 3; d++) p[d] = pn[d];
                        have = ag_normal(&g, &P, &state, node, n) == 0;
                        if (!have) { n[0] = 1; n[1] = n[2] = 0; have = 1; }
                    } else if (s == 2 && src[k] >= 0 && depth[k] <= ASM_TARGET_PROBE_REACH_PX) {   /* behind the frontier: its frame */
                        size_t f = (size_t)src[k], fk = fpix[f];
                        const float *pf = fp+3*f; const double *R = fR+6*f;
                        double du = ((double)(k%cert->W)-(double)(fk%cert->W))*h, dv = ((double)(k/cert->W)-(double)(fk/cert->W))*h;
                        double n0[3] = {R[1]*R[5]-R[2]*R[4], R[2]*R[3]-R[0]*R[5], R[0]*R[4]-R[1]*R[3]};
                        double ln = sqrt(n0[0]*n0[0]+n0[1]*n0[1]+n0[2]*n0[2]);
                        if (ln > 1e-9) {
                            for (int d = 0; d < 3; d++) { n[d] = n0[d]/ln; p[d] = (double)pf[d]+R[d]*du+R[3+d]*dv; }
                            have = 1;
                        }
                    }
                    if (have) {
                        cls = agt_probe_class(e, &hash, (int32_t)st->root, p, n, x, y, cert->ct_ref); probed++;
                        size_t nr = agt_hash_nearest(&rows, p, 2.0);   /* (not `near`: a legacy Windows keyword) */
                        if (nr != SIZE_MAX) cert->stop[k] = (uint8_t)rows.piece[nr];
                    }
                    if (s == 2 && src[k] >= 0) cert->dist[k] = depth[k];
                    cert->cls[k] = (uint8_t)cls;
                }
            }
#pragma omp critical(agt_cert_sum)
            { cert->probed += probed; if (mine_bad) bad = 1; }
            apg_evidence_free(e);
        }
        if (bad) goto done;
    }
    /* an UNREACHED pixel lies behind its frontier pixel: that pixel's class (and its stop code) is what stopped the growth there */
    for (size_t k = 0; k < NB; k++) {
        if (cert->cls[k] != AGT_C_UNREACHED || src[k] < 0) continue;
        size_t fk = fpix[(size_t)src[k]];
        cert->front[k] = cert->cls[fk]; if (!cert->stop[k]) cert->stop[k] = cert->stop[fk];
    }
    for (size_t k = 0; k < NB; k++) {
        int c = cert->cls[k];
        if (c == AGT_C_NONE) continue;
        cert->inside++; cert->hist[c & 63]++;
        if (c == AGT_C_UNREACHED) cert->unreached_by[cert->front[k] & 63]++;
        if (c >= 10 && cert->stop[k] < 16) cert->stop_hist[cert->stop[k]]++;
    }
    /* 5. the rasters: the layout frame (B's bbox) and the source frame (the rect through the inverse similarity) */
    /* (v22fill4) an UNREACHED pixel keeps its own neutral colour: no dimmed inheritance of the frontier's class in the pictures
     * (the key must hold every colour that appears; the nearest frontier class is in the JSON and the class raster) */
    {
        char name[160], path[2048]; agt_safe_name(st->in->candidate, name, sizeof name);
        uint8_t *rgb = malloc(3*NB); if (!rgb) goto done;
        for (size_t k = 0; k < NB; k++) {
            agt_class_rgb(cert->cls[k], rgb+3*k);
        }
        snprintf(path, sizeof path, "%s/fill_verdict_%s.png", dir, name); if (VesPng_write_gray(path, cert->cls, (int)cert->W, (int)cert->H)) { free(rgb); goto done; }
        snprintf(path, sizeof path, "%s/fill_verdict_%s_rgb.png", dir, name); if (VesPng_write_rgb(path, rgb, (int)cert->W, (int)cert->H)) { free(rgb); goto done; }
        snprintf(path, sizeof path, "%s/fill_verdict_%s_stop.png", dir, name); if (VesPng_write_gray(path, cert->stop, (int)cert->W, (int)cert->H)) { free(rgb); goto done; }
        free(rgb);
        const double *rect = st->in->rect;
        size_t sw = (size_t)ceil(rect[2]-rect[0]), sh = (size_t)ceil(rect[3]-rect[1]);
        if (sw*sh <= (size_t)ASM_TARGET_MAX_PX) {
            uint8_t *scls = calloc(sw*sh, 1), *srgb = malloc(3*sw*sh);
            if (!scls || !srgb) { free(scls); free(srgb); goto done; }
            for (size_t sy = 0; sy < sh; sy++) for (size_t sx = 0; sx < sw; sx++) {
                double x, y; agt_sim_apply(&st->hook.sim, rect[0]+(double)sx+0.5, rect[1]+(double)sy+0.5, &x, &y);
                long ix = lround(x)-cert->bx0, iy = lround(y)-cert->by0; int c = AGT_C_NONE, fr = 0;
                if (ix >= 0 && iy >= 0 && ix < (long)cert->W && iy < (long)cert->H) { size_t kk = (size_t)iy*cert->W+(size_t)ix; c = cert->cls[kk]; fr = cert->front[kk]; }
                scls[sy*sw+sx] = (uint8_t)c; cert->shist[c & 63]++; cert->src_inside += c != AGT_C_NONE;
                agt_class_rgb(c, srgb+3*(sy*sw+sx));
            }
            cert->src_w = sw; cert->src_h = sh;
            snprintf(path, sizeof path, "%s/fill_verdict_%s_source.png", dir, name); int w1 = VesPng_write_gray(path, scls, (int)sw, (int)sh);
            snprintf(path, sizeof path, "%s/fill_verdict_%s_source_rgb.png", dir, name); int w2 = VesPng_write_rgb(path, srgb, (int)sw, (int)sh);
            free(scls); free(srgb);
            if (w1 || w2) goto done;
        }
        /* the JSON */
        snprintf(path, sizeof path, "%s/fill_verdict_%s.json", dir, name);
        FILE *fj = fopen(path, "wb"); if (!fj) goto done;
        double px_cm2 = st->in->voxel_um > 0 ? (st->in->voxel_um/10000.0)*(st->in->voxel_um/10000.0) : 0;
        size_t material = 0, legit = 0, blocked = 0, unreached = 0;
        for (int c = 0; c < AGT_C_COUNT; c++) {
            if (agt_class_material(c)) material += cert->hist[c]; else if (agt_class_legit(c)) legit += cert->hist[c];
            else if (c == AGT_C_UNREACHED) unreached += cert->hist[c]; else if (c) blocked += cert->hist[c];
        }
        fprintf(fj, "{\"schema\":\"native-candidate-fill-verdict-v1\",\"doc\":\"every pixel of the target rect in the target group's final layout frame "
                    "(1 px a vox), re-measured after the rounds: material by provenance; a legitimate edge (no material on the CT, an adjacent wrap within "
                    "the contact bound off the sheet, the group's own fold, left-out material off the sheet, outside the scan); a block the lane did "
                    "not get past (another group's surface on the sheet, an F0 ridge not grown, F0 too far / ambiguous / merged / a CT gap, F0 silent "
                    "but the CT band bright, a hole past the fill's cap, a missing chunk); unreached = past the probe reach behind the frontier\",");
        fprintf(fj, "\"candidate\":"); agt_json_str(fj, st->in->candidate);
        fprintf(fj, ",\"frame\":{\"bx0\":%ld,\"by0\":%ld,\"width\":%zu,\"height\":%zu,\"source_width\":%zu,\"source_height\":%zu},", cert->bx0, cert->by0, cert->W, cert->H, cert->src_w, cert->src_h);
        fprintf(fj, "\"inside_px\":%zu,\"material_px\":%zu,\"legit_black_px\":%zu,\"blocked_px\":%zu,\"unreached_px\":%zu,\"inside_cm2\":%.6f,\"material_cm2\":%.6f,"
                    "\"legit_black_cm2\":%.6f,\"blocked_cm2\":%.6f,\"unreached_cm2\":%.6f,", cert->inside, material, legit, blocked, unreached,
                cert->inside*px_cm2, material*px_cm2, legit*px_cm2, blocked*px_cm2, unreached*px_cm2);
        fprintf(fj, "\"holes\":%zu,\"holes_spanned\":%zu,\"holes_past_cap\":%zu,\"frontier_px\":%zu,\"probed_px\":%zu,\"ct_reference\":%.3f,\"probe_reach_px\":%d,"
                    "\"same_sheet_vox\":%g,\"seconds\":%.3f,", cert->holes, cert->holes_spanned, cert->holes_large, cert->frontier, cert->probed, cert->ct_ref,
                (int)ASM_TARGET_PROBE_REACH_PX, (double)ASM_TARGET_SAME_SHEET_VOX, ves_clock_sec()-t0);
        fprintf(fj, "\"classes\":[");
        int first = 1;
        for (int c = 0; c < AGT_C_COUNT; c++) {
            if (!cert->hist[c] && !cert->shist[c] && c != AGT_C_NONE) continue;
            uint8_t rgb3[3]; agt_class_rgb(c, rgb3);
            fprintf(fj, "%s{\"id\":%d,\"name\":\"%s\",\"kind\":\"%s\",\"layout_px\":%zu,\"layout_cm2\":%.6f,\"source_px\":%zu,\"rgb\":[%d,%d,%d]}", first ? "" : ",", c,
                    agt_class_name(c), agt_class_material(c) ? "material" : agt_class_legit(c) ? "legit_edge" : c == AGT_C_UNREACHED ? "unreached" : c ? "blocked" : "outside",
                    cert->hist[c], cert->hist[c]*px_cm2, cert->shist[c], rgb3[0], rgb3[1], rgb3[2]);
            first = 0;
        }
        fprintf(fj, "],\"unreached_by_frontier_class\":[");
        first = 1;
        for (int c = 0; c < AGT_C_COUNT; c++) {
            if (!cert->unreached_by[c]) continue;
            fprintf(fj, "%s{\"id\":%d,\"name\":\"%s\",\"px\":%zu,\"cm2\":%.6f}", first ? "" : ",", c, agt_class_name(c), cert->unreached_by[c], cert->unreached_by[c]*px_cm2);
            first = 0;
        }
        fprintf(fj, "],\"stop_codes\":{\"doc\":\"the growth's last refusal (grow_rims.csv why: 1 no ridge, 2 too far, 3 ambiguous, 4 merged band, 5 CT gap, 6 fibre turn, 7 other piece, "
                    "8 own fold, 9 stretch, 10 strips far, 11 CT band no fibre) nearest the probe point of a black pixel, 0 none within 2 vox\",\"hist\":[");
        for (int k = 0; k < 16; k++) fprintf(fj, "%s%zu", k ? "," : "", cert->stop_hist[k]);
        fprintf(fj, "]},\"files\":{\"class_png\":\"fill_verdict_%s.png\",\"rgb_png\":\"fill_verdict_%s_rgb.png\",\"stop_png\":\"fill_verdict_%s_stop.png\","
                    "\"source_png\":\"fill_verdict_%s_source.png\",\"source_rgb_png\":\"fill_verdict_%s_source_rgb.png\"}}\n", name, name, name, name, name);
        int ok = !ferror(fj);
        if (fclose(fj)) ok = 0;
        if (!ok) goto done;
        cert->seconds = ves_clock_sec()-t0;
        fprintf(stderr, "[target] certificate: %zu px inside the rect: material %zu (%.1f%%), legitimate black %zu (%.1f%%), blocked %zu (%.1f%%), unreached %zu "
                        "(%.1f%%); %zu holes (%zu spanned, %zu past the cap), %zu frontier px, %zu probes, CT reference %.1f; %.1f s -> %s\n",
                cert->inside, material, cert->inside ? 100.0*material/cert->inside : 0.0, legit, cert->inside ? 100.0*legit/cert->inside : 0.0, blocked,
                cert->inside ? 100.0*blocked/cert->inside : 0.0, unreached, cert->inside ? 100.0*unreached/cert->inside : 0.0, cert->holes, cert->holes_spanned,
                cert->holes_large, cert->frontier, cert->probed, cert->ct_ref, cert->seconds, path);
        for (int c = 0; c < AGT_C_COUNT; c++) if (cert->hist[c]) fprintf(stderr, "[target]   %-34s %10zu px  %8.4f cm^2\n", agt_class_name(c), cert->hist[c], cert->hist[c]*px_cm2);
        for (int c = 0; c < AGT_C_COUNT; c++) if (cert->unreached_by[c]) fprintf(stderr, "[target]   unreached behind %-25s %10zu px\n", agt_class_name(c), cert->unreached_by[c]);
    }
    rc = 0;
done:
    free(mem); free(src); free(depth); free(fp); free(fR); free(fifo); free(fpix); free(ct_nodes); free(ct_vals); free(clones);
    apg_nodes_free(&hq); apg_hash_free(&hash); apg_hash_free(&rows);
    ag_layer_free(&P); ag_layer_free(&state); ag_layer_free(&kind); ag_layer_free(&bay);
    return rc;                                   /* the rasters stay with the caller (agt_cert_free): the selftest reads them */
}

static void agt_cert_free(AgtCert *c)
{
    free(c->cls); free(c->stop); free(c->front); free(c->dist); c->cls = c->stop = c->front = NULL; c->dist = NULL;
}
