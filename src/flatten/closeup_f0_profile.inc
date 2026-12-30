/* Shared by the single-grid bridge and the multi-frame ownership sweep.
 * Each supplies its own lossless CloseupF0_at implementation. */
/* Papyrus at p or one of its 6 face neighbours (a medial point read 1 vox off the band still counts): 1, 0, -1. */
static int cf_near(const CloseupF0 f, const double p[3])
{
    static const int d6[7][3] = { {0, 0, 0}, {1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1} };
    int k = 0, any = 0;
    for (k = 0; k < 7; k++) {
        int r = CloseupF0_at(f, p[0] + d6[k][0], p[1] + d6[k][1], p[2] + d6[k][2]);
        if (r > 0) return 1;
        if (r == 0) any = 1;
    }
    return any ? 0 : -1;
}

/* ------------------------------------------------------------------ the bridge */

static void cf_profile_defaults(CloseupF0BridgeOpts *o)
{
    o->window_vox = CLOSEUP_F0_WINDOW_VOX;
    o->step_vox = 0.5;
    o->shift_vox = CLOSEUP_F0_SHIFT_VOX;
    o->max_run_vox = CLOSEUP_F0_MAX_RUN_VOX;
    o->depth_px = CLOSEUP_F0_DEPTH_PX;
    o->dup_vox = CLOSEUP_F0_DUP_VOX;
    o->dup_margin_px = CLOSEUP_F0_DUP_MARGIN_PX;
    o->ambig_vox = CLOSEUP_F0_AMBIG_VOX;
    o->layer_vox = CLOSEUP_F0_LAYER_VOX;
    o->accept = NULL;
    o->accept_context = NULL;
    o->rings = CLOSEUP_F0_RINGS;
    o->box[0] = o->box[1] = -INFINITY;
    o->box[2] = o->box[3] = INFINITY;
}

enum { CF_OK = 1, CF_NO_CUBE, CF_NO_RUN, CF_SHIFTED, CF_THICK, CF_BROKEN, CF_DUP, CF_AMBIG, CF_LAYER, CF_OWNED };

/* The snap of node n from its anchor a (pa: the anchor's point) with the prediction pred and unit normal nrm:
 * CF_OK and *out, or the reason. */
static int cf_snap(const CloseupF0 f0, const CloseupF0BridgeOpts *o, const double pred[3], const double nrm[3],
                   const double pa[3], double out[3])
{
    const int K = (int)floor(o->window_vox / o->step_vox + 0.5), ns = 2 * K + 1;
    int vals[257], k = 0, best_s = -1, best_e = -1, s = -1;
    double best_c = 1e300, second_c = 1e300, c = 0.0, len = 0.0, seg = 0.0;
    int nseg = 0, bad = 0;
    if (ns > 257) return CF_NO_CUBE;
    for (k = 0; k < ns; k++) {
        const double t = o->step_vox * (double)(k - K);
        vals[k] = CloseupF0_at(f0, pred[0] + t * nrm[0], pred[1] + t * nrm[1], pred[2] + t * nrm[2]);
        if (vals[k] < 0) return CF_NO_CUBE;
    }
    for (k = 0; k <= ns; k++) {
        const int on = k < ns && vals[k] > 0;
        if (on && s < 0) s = k;
        if (!on && s >= 0) {
            c = o->step_vox * (0.5 * (double)(s + k - 1) - (double)K);
            if (fabs(c) < fabs(best_c)) { second_c = best_c; best_c = c; best_s = s; best_e = k - 1; }
            else if (fabs(c) < fabs(second_c)) second_c = c;
            s = -1;
        }
    }
    if (best_s < 0) return CF_NO_RUN;
    if (fabs(best_c) > o->shift_vox) return CF_SHIFTED;
    len = o->step_vox * (double)(best_e - best_s + 1);
    if (len > o->max_run_vox || best_s == 0 || best_e == ns - 1) return CF_THICK;   /* touching the window: unbounded */
    if (o->ambig_vox > 0.0 && second_c < 1e299 && fabs(second_c) - fabs(best_c) < o->ambig_vox) return CF_AMBIG;
    for (k = 0; k < 3; k++) out[k] = pred[k] + best_c * nrm[k];
    /* the same sheet: the segment from the anchor's point stays on the papyrus (one miss allowed: aliasing) */
    for (k = 0; k < 3; k++) seg += (out[k] - pa[k]) * (out[k] - pa[k]);
    seg = sqrt(seg);
    nseg = (int)ceil(seg / 0.5);
    for (k = 1; k < nseg; k++) {
        const double t = (double)k / (double)nseg;
        double p[3];
        int q = 0;
        for (q = 0; q < 3; q++) p[q] = pa[q] + t * (out[q] - pa[q]);
        if (cf_near(f0, p) != 1) bad++;
    }
    return bad > 1 ? CF_BROKEN : CF_OK;
}

/* A read-only global reservation is tested before the node can seed another ring.
 * Same-ring and previous-ring duplicate checks in the caller are still required. */
static int cf_owned_snap(const CloseupF0 f0, const CloseupF0BridgeOpts *o, const double pred[3],
                         const double nrm[3], const double pa[3], double u, double v, double out[3])
{
    int result = cf_snap(f0, o, pred, nrm, pa, out);
    if (result == CF_OK && o->accept && !o->accept(o->accept_context, out, nrm, u, v))
        return CF_OWNED;
    return result;
}
