/* closeup_ridgegrow_ordered.inc -- the ordered growth (2026-11-09; the user: "finish the bay extension work").
 * Included by closeup_ridgegrow.c: it uses that file's static helpers (cr_fit, cr_chords, the stacking hash).
 *
 * WHY.  The ring tracer (cr_run_rings) lays whole plates of fill on a neighbouring wrap: on Codex's masked controls
 * (docs/pherc0358-bay-research-2026-11-07.md, 38 hidden patches of bc1467) it recovers 78% of the hidden cells within
 * 1.5 vox and leaves 92k cells more than 2.5 vox off.  Measured causes (output/pherc0358_bay_extension_20261109):
 * (1) its tilt rule (the band's PCA normal in a 3-vox ball) refuses the true front along whole lines right beside
 * trusted cells, the band being porous and ragged there, so the papyrus beyond is reached by a detour; (2) where two
 * wraps touch, F0 shows one ridge, and where they part the nearest-voxel snap sends some cells along each branch;
 * (3) every such error then spreads as a plate, because a ring grows from whatever lies behind it.
 *
 * WHAT.  A cell is placed only when the band says which sheet is its own:
 *   - the PROFILE: the band's occupancy in a small disc across the fit's normal, at offsets -scan..scan along it (a
 *     projection of the local stack onto the normal: porosity and specks average out, each sheet is a peak);
 *   - its sheet is the peak nearest the step-consistent point (the mean of neighbour + expected step), no further
 *     than ord_snap; the MARGIN is how much nearer it is than the next peak.  Below ord_margin the cell is
 *     AMBIGUOUS (two sheets in reach: a prediction between layers) and waits; a peak wider than ord_wide is FUSED
 *     (F0 did not separate the layers) and waits;
 *   - the STACK beside every placed cell is kept: how far the next sheet lies above and below its own.  A sheet that
 *     comes close gradually was seen coming (the cell knows which is its own); a sheet that APPEARS beside the cell
 *     (within ord_appear_near) more than ord_appear nearer than any placed 4-neighbour had one is two touching wraps
 *     parting, seen from the side where F0 showed them as one ridge: either branch may be the cell's sheet, and it
 *     waits.  A far sheet coming and going with gaps in its own band is not that;
 *   - a RAMP: a cell whose own sheet moves ACROSS the stack -- the sheet above coming nearer while the sheet below
 *     falls behind by as much, or the reverse -- is following a ridge that runs from one layer to the next (F0 joins
 *     wraps where they touch; the accepted close-ups hold such steps too).  The motion relative to both neighbours is
 *     summed along the growth with a memory of about ten cells (ord_ramp_keep); beyond ord_ramp the cell waits.  A sheet
 *     that only one neighbour moves against is that neighbour's affair, and a stack that breathes (both gaps opening
 *     or closing) is no ramp;
 *   - a waiting cell is evaluated again whenever a neighbour is placed.  Once it has placed cells on opposite sides
 *     its prediction is an interpolation: the smaller ord_margin_in is asked and the appearance rule is not.  The
 *     papyrus beyond a parting is reached the long way round, on evidence, and the parting then closes between its
 *     own two sides;
 *   - cells are placed best first (a max-heap on the margin less the snap distance, with a bonus per known
 *     4-neighbour), so a weak step is taken only after every stronger one, and never below the margins;
 *   - in BANDS (ord_band > 0): the canvas distance from the surface, in bands of ord_band cells, comes before the
 *     quality.  Best-first alone lets a front that has got onto a neighbouring wrap run on along it, at full quality,
 *     under everything not yet grown (fresh00_one_side: 88% of the first tenth of the cells placed were on the wrong
 *     wrap); in bands every front keeps pace with the others, and such a front meets them early.
 * Nothing is moved after it is placed (no relaxation), and a cell that cannot be placed stays empty: a hole on
 * evidence, never a guess (CLAUDE.md: "a fill must follow measured material"; the standing threshold rule: remove a
 * cell outright rather than move it part-way).
 * The step tests are the ring tracer's, split by direction: along the sheet every step within STEP_TOL of its
 * expected vector and advancing by ADVANCE; across it within `lateral` of every known 4-neighbour's expectation.
 * Serial and deterministic: the result does not depend on the thread count.  g->ring holds the ORDER of placement. */

#define CRO_MAX_BINS 96
#define CRO_MAX_PEAKS 16
#define CRO_DISC_MAX 32

typedef struct CroPeak { double t, height, lo, hi; } CroPeak;   /* a sheet across the normal: its centre (vox from the base
                                                                  * point), the occupancy there, its half-height edges */
typedef struct CroCand { double q[3], n[3], quality, up, dn, across; int code; } CroCand;   /* code: 0 placeable, else
                                                                  * CloseupRidgegrowGrid.why; up / dn: the stack beside it;
                                                                  * across: its summed motion across the stack */
typedef struct CroEntry { double quality; float q[3], n[3], up, dn, across; uint32_t cell, ver; } CroEntry;
typedef struct CroHeap { CroEntry *e; size_t n, cap; } CroHeap;
typedef struct CroStack { float *up, *dn, *across; const uint32_t *dist; } CroStack;   /* per cell: the next sheet above / below its own (vox;
                                                         * ord_scan when none in the scan; nan: not known), and its summed
                                                         * motion across the stack (vox, + toward the sheet above) */

/* a before b: the higher quality, then the lower cell (a total order: the run is deterministic) */
static int cro_before(const CroEntry *a, const CroEntry *b)
{
    if (a->quality > b->quality) return 1;
    if (a->quality < b->quality) return 0;
    return a->cell < b->cell;
}

static int cro_push(CroHeap *h, const CroEntry *x)
{
    size_t i = 0;
    if (h->n == h->cap) {
        const size_t cap = h->cap ? 2 * h->cap : 4096;
        CroEntry *e = (CroEntry *)realloc(h->e, cap * sizeof *e);
        if (!e) return -1;
        h->e = e; h->cap = cap;
    }
    i = h->n++;
    while (i > 0) {
        const size_t p = (i - 1) / 2;
        if (!cro_before(x, &h->e[p])) break;
        h->e[i] = h->e[p]; i = p;
    }
    h->e[i] = *x;
    return 0;
}

static void cro_pop(CroHeap *h, CroEntry *out)
{
    CroEntry last;
    size_t i = 0;
    *out = h->e[0];
    last = h->e[--h->n];
    while (2 * i + 1 < h->n) {
        size_t c = 2 * i + 1;
        if (c + 1 < h->n && cro_before(&h->e[c + 1], &h->e[c])) c++;
        if (!cro_before(&h->e[c], &last)) break;
        h->e[i] = h->e[c]; i = c;
    }
    if (h->n) h->e[i] = last;
}

/* the band's profile across the sheet at b: the occupancy of a disc of radius ord_disc (a unit lattice in the plane
 * across n) at t = -scan..scan in half-voxel bins, smoothed (1 2 1); its sheets are the local maxima of at least
 * ord_occ, two maxima being one sheet when the valley between them stays above ord_valley x the lower of them.
 * Returns the number of sheets in pk (<= CRO_MAX_PEAKS), sorted by t */
static int cro_profile(CloseupRidgegrowBand band, void *ctx, const CloseupRidgegrowOpts *o, const double b[3], const double n[3],
                       CroPeak *pk)
{
    const double bin = 0.5;
    double e1[3], e2[3], h[CRO_MAX_BINS], hs[CRO_MAX_BINS], da[CRO_DISC_MAX], db[CRO_DISC_MAX], len = 0.0;
    int mx[CRO_MAX_PEAKS], nb = (int)(2.0 * o->ord_scan / bin) + 1, nd = 0, k = 0, c = 0, nm = 0, a = 0, ia = 0, ib = 0;
    const int rd = (int)floor(o->ord_disc);
    if (nb > CRO_MAX_BINS) nb = CRO_MAX_BINS;
    if (nb < 3) return 0;
    /* a basis across n: e1 from the axis n leans on least */
    a = fabs(n[0]) <= fabs(n[1]) && fabs(n[0]) <= fabs(n[2]) ? 0 : fabs(n[1]) <= fabs(n[2]) ? 1 : 2;
    for (c = 0; c < 3; c++) e1[c] = (c == a ? 1.0 : 0.0) - n[a] * n[c];
    len = sqrt(e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]);
    if (!(len > 1e-9)) return 0;
    for (c = 0; c < 3; c++) e1[c] /= len;
    e2[0] = n[1] * e1[2] - n[2] * e1[1]; e2[1] = n[2] * e1[0] - n[0] * e1[2]; e2[2] = n[0] * e1[1] - n[1] * e1[0];
    for (ia = -rd; ia <= rd; ia++)
        for (ib = -rd; ib <= rd; ib++)
            if ((double)(ia * ia + ib * ib) <= o->ord_disc * o->ord_disc + 1e-9 && nd < CRO_DISC_MAX) { da[nd] = ia; db[nd] = ib; nd++; }
    for (k = 0; k < nb; k++) {
        const double t = -o->ord_scan + bin * k;
        int cnt = 0, d = 0;
        for (d = 0; d < nd; d++)
            cnt += band(ctx, lround(b[0] + t * n[0] + da[d] * e1[0] + db[d] * e2[0]), lround(b[1] + t * n[1] + da[d] * e1[1] + db[d] * e2[1]),
                        lround(b[2] + t * n[2] + da[d] * e1[2] + db[d] * e2[2])) != 0;
        h[k] = (double)cnt / (double)nd;
    }
    for (k = 0; k < nb; k++) hs[k] = 0.25 * h[k > 0 ? k - 1 : k] + 0.5 * h[k] + 0.25 * h[k + 1 < nb ? k + 1 : k];
    /* local maxima (a plateau gives its first bin; its extent comes back through the half-height edges) */
    for (k = 0; k < nb && nm < CRO_MAX_PEAKS; k++) {
        const double l = k > 0 ? hs[k - 1] : -1.0, r = k + 1 < nb ? hs[k + 1] : -1.0;
        if (hs[k] >= o->ord_occ && hs[k] > l && hs[k] >= r) mx[nm++] = k;
    }
    /* two maxima with a shallow valley between them are one sheet: keep the higher */
    for (k = 0; k + 1 < nm;) {
        double valley = 1e300;
        int j = 0;
        for (j = mx[k]; j <= mx[k + 1]; j++) if (hs[j] < valley) valley = hs[j];
        if (valley >= o->ord_valley * fmin(hs[mx[k]], hs[mx[k + 1]])) {
            if (hs[mx[k + 1]] > hs[mx[k]]) mx[k] = mx[k + 1];
            for (j = k + 1; j + 1 < nm; j++) mx[j] = mx[j + 1];
            nm--;
        } else k++;
    }
    for (k = 0; k < nm; k++) {
        const double half = 0.5 * hs[mx[k]];
        const int left = k > 0 ? mx[k - 1] : -1, right = k + 1 < nm ? mx[k + 1] : nb;
        double sw = 0.0, st = 0.0;
        int j0 = mx[k], j1 = mx[k], j = 0;
        while (j0 - 1 > left && hs[j0 - 1] >= half) j0--;      /* its bins down to half height, never past the next sheet's top */
        while (j1 + 1 < right && hs[j1 + 1] >= half) j1++;
        for (j = j0; j <= j1; j++) { sw += hs[j]; st += hs[j] * (-o->ord_scan + bin * j); }
        pk[k].t = st / sw; pk[k].height = hs[mx[k]];
        pk[k].lo = -o->ord_scan + bin * ((double)j0 - 0.5); pk[k].hi = -o->ord_scan + bin * ((double)j1 + 0.5);
    }
    return nm;
}

/* the stack beside sheet `best` of a profile: the next sheet above (*up) and below (*dn) it, ord_scan when none */
static void cro_beside(const CroPeak *pk, int npk, int best, double scan, double *up, double *dn)
{
    int c = 0;
    *up = scan; *dn = scan;
    for (c = 0; c < npk; c++) {
        const double d = pk[c].t - pk[best].t;
        if (c == best) continue;
        if (d > 0.0 && d < *up) *up = d;
        if (d < 0.0 && -d < *dn) *dn = -d;
    }
}

/* the stack beside a placed cell k of the surface (a rim cell: the growth starts from these): its own sheet is the
 * peak nearest it along its fit normal.  nan when it has no fit or no sheet within ord_snap (a cell in the gap between
 * ridges: the surface itself steps there, and it says nothing about its neighbours' stack) */
static void cro_rim_stack(const CloseupRidgegrowGrid *g, CloseupRidgegrowBand band, void *ctx, const CloseupRidgegrowOpts *o,
                          size_t k, float *up, float *dn)
{
    const size_t i = k % g->W, j = k / g->W;
    double coef[6][3], n[3], d1 = 1e300, u = 0.0, d = 0.0;
    const double p[3] = { g->pos[3 * k], g->pos[3 * k + 1], g->pos[3 * k + 2] };
    CroPeak pk[CRO_MAX_PEAKS];
    int npk = 0, c = 0, best = -1;
    *up = (float)NAN; *dn = (float)NAN;
    if (i < (size_t)o->rho || j < (size_t)o->rho || i + (size_t)o->rho >= g->W || j + (size_t)o->rho >= g->H) return;
    if (cr_fit(g, i, j, o->rho, o->min_known, coef, n) != 0) return;
    npk = cro_profile(band, ctx, o, p, n, pk);
    for (c = 0; c < npk; c++) if (fabs(pk[c].t) < d1) { d1 = fabs(pk[c].t); best = c; }
    if (best < 0 || d1 > o->ord_snap) return;
    cro_beside(pk, npk, best, o->ord_scan, &u, &d);
    *up = (float)u; *dn = (float)d;
}

/* the candidate placement of empty cell k from its placed neighbours (see the head of this file) */
static void cro_eval(const CloseupRidgegrowGrid *g, CloseupRidgegrowBand band, void *ctx, const CloseupRidgegrowOpts *o,
                     const CroStack *sk, size_t k, CroCand *r)
{
    const size_t i = k % g->W, j = k / g->W;
    double coef[6][3], n[3], step[4][3], rawlen[4], b[3] = { 0.0, 0.0, 0.0 }, d1 = 1e300, d2 = 1e300, margin = 0.0;
    size_t nb[4];
    CroPeak pk[CRO_MAX_PEAKS];
    int m = 0, c = 0, a = 0, npk = 0, best = -1, why = 0, enclosed = 0;
    r->code = 1; r->quality = 0.0; r->up = 0.0; r->dn = 0.0; r->across = 0.0;
    if (cr_fit(g, i, j, o->rho, o->min_known, coef, n) != 0) return;
    m = cr_chords(g, i, j, coef, nb, step, rawlen);
    if (m == 0) return;
    why = cr_steps_sane(o, g->cell, rawlen, m);
    if (why) { r->code = why == 1 ? 4 : 5; return; }
    for (c = 0; c < m; c++) for (a = 0; a < 3; a++) b[a] += ((double)g->pos[3 * nb[c] + (size_t)a] + step[c][a]) / (double)m;
    npk = cro_profile(band, ctx, o, b, n, pk);
    for (c = 0; c < npk; c++) if (fabs(pk[c].t) < d1) { d1 = fabs(pk[c].t); best = c; }
    if (best < 0 || d1 > o->ord_snap) { r->code = 2; return; }
    for (c = 0; c < npk; c++) if (c != best && fabs(pk[c].t) < d2) d2 = fabs(pk[c].t);
    margin = d2 >= 1e299 ? o->ord_scan : d2 - d1;      /* no second sheet in the scan: as clear as the scan can say */
    if (pk[best].hi - pk[best].lo > o->ord_wide) { r->code = 10; return; }
    enclosed = (g->state[k - 1] && g->state[k + 1]) || (g->state[k - g->W] && g->state[k + g->W]);
    if (margin < (enclosed ? o->ord_margin_in : o->ord_margin)) { r->code = 9; return; }
    cro_beside(pk, npk, best, o->ord_scan, &r->up, &r->dn);
    if (!enclosed && o->ord_appear > 0.0) {      /* a sheet beside the cell that no placed 4-neighbour had so near */
        double rup = 1e300, rdn = 1e300;
        for (c = 0; c < m; c++) {
            const float u = sk->up[nb[c]], d = sk->dn[nb[c]];
            if (!isnan(u) && (double)u < rup) rup = u;
            if (!isnan(d) && (double)d < rdn) rdn = d;
        }
        if ((rup < 1e299 && r->up <= o->ord_appear_near && r->up < rup - o->ord_appear) ||
            (rdn < 1e299 && r->dn <= o->ord_appear_near && r->dn < rdn - o->ord_appear)) { r->code = 13; return; }
    }
    {   /* the motion across the stack since the placed neighbours: only where a sheet lies on BOTH sides, here and there */
        double su = 0.0, sd = 0.0, sa = 0.0;
        int nu = 0, na = 0;
        for (c = 0; c < m; c++) {
            const float u = sk->up[nb[c]], d = sk->dn[nb[c]], ac = sk->across[nb[c]];
            if (!isnan(ac)) { sa += ac; na++; }
            if (!isnan(u) && !isnan(d) && (double)u < o->ord_scan && (double)d < o->ord_scan) { su += u; sd += d; nu++; }
        }
        if (na) r->across = o->ord_ramp_keep * sa / (double)na;
        if (nu && r->up < o->ord_scan && r->dn < o->ord_scan) {
            const double du = r->up - su / (double)nu, dd = r->dn - sd / (double)nu;
            if (du * dd < 0.0) r->across += 0.5 * (dd - du) * (fmin(fabs(du), fabs(dd)) / (0.5 * (fabs(du) + fabs(dd))));
        }
        if (!enclosed && o->ord_ramp > 0.0 && fabs(r->across) > o->ord_ramp) { r->code = 14; return; }
    }
    for (a = 0; a < 3; a++) { r->q[a] = b[a] + pk[best].t * n[a]; r->n[a] = n[a]; }
    for (c = 0; c < m; c++) {      /* the step tests, along the sheet and across it */
        const float *P = &g->pos[3 * nb[c]];
        const double d[3] = { r->q[0] - P[0], r->q[1] - P[1], r->q[2] - P[2] };
        const double res[3] = { d[0] - step[c][0], d[1] - step[c][1], d[2] - step[c][2] };
        const double e2 = step[c][0] * step[c][0] + step[c][1] * step[c][1] + step[c][2] * step[c][2];
        const double el = sqrt(e2), unit = el > g->cell ? el : g->cell;
        const double rn = res[0] * n[0] + res[1] * n[1] + res[2] * n[2];
        const double rt2 = res[0] * res[0] + res[1] * res[1] + res[2] * res[2] - rn * rn;
        const double adv = (d[0] * step[c][0] + d[1] * step[c][1] + d[2] * step[c][2]) / (el * unit);
        if (rt2 > CLOSEUP_RIDGEGROW_STEP_TOL * CLOSEUP_RIDGEGROW_STEP_TOL * e2) { r->code = 3; return; }
        if (adv < CLOSEUP_RIDGEGROW_ADVANCE) { r->code = 6; return; }
        if (fabs(rn) > o->lateral) { r->code = 12; return; }
    }
    r->quality = fmin(margin, o->ord_scan) - d1 + 0.25 * (double)(m - 1);
    if (o->ord_band > 0 && sk->dist) r->quality -= 1000.0 * (double)(sk->dist[k] / (uint32_t)o->ord_band);   /* the nearer band first */
    r->code = 0;
}

static void cro_entry(CroEntry *e, const CroCand *r, size_t cell, uint32_t ver)
{
    int a = 0;
    e->quality = r->quality; e->cell = (uint32_t)cell; e->ver = ver;
    for (a = 0; a < 3; a++) { e->q[a] = (float)r->q[a]; e->n[a] = (float)r->n[a]; }
    e->up = (float)r->up; e->dn = (float)r->dn; e->across = (float)r->across;
}

static int cro_run(CloseupRidgegrowGrid *g, CloseupRidgegrowBand band, void *ctx, const CloseupRidgegrowOpts *o,
                   CloseupRidgegrowStats *st)
{
    const size_t W = g->W, H = g->H, n = W * H;
    const long mr = (long)o->rho + 1;
    uint32_t *ver = (uint32_t *)calloc(n ? n : 1, sizeof *ver);
    size_t *first = (size_t *)malloc((n ? n : 1) * sizeof *first), *rim = (size_t *)malloc((n ? n : 1) * sizeof *rim);
    CroCand *res = NULL;
    uint8_t *why = g->why;          /* the last refusal of every waiting cell: the caller's map, else a private one */
    uint32_t *dist = NULL;          /* ord_band: every cell's 4-neighbour distance (cells) from the surface */
    size_t k = 0, nf = 0, nrim = 0, nput = 0;
    long t = 0;
    int rc = -1;
    CloseupRidgegrowStats s;
    CrHash hash;
    CroHeap heap;
    CroStack sk;
    memset(&s, 0, sizeof s); memset(&hash, 0, sizeof hash); memset(&heap, 0, sizeof heap); memset(&sk, 0, sizeof sk);
    if (!why) why = (uint8_t *)calloc(n ? n : 1, 1);
    sk.up = (float *)malloc((n ? n : 1) * sizeof *sk.up); sk.dn = (float *)malloc((n ? n : 1) * sizeof *sk.dn);
    sk.across = (float *)malloc((n ? n : 1) * sizeof *sk.across);
    if (!ver || !first || !rim || !why || !sk.up || !sk.dn || !sk.across) goto out;
    for (k = 0; k < n; k++) { sk.up[k] = (float)NAN; sk.dn[k] = (float)NAN; sk.across[k] = g->state[k] ? 0.0f : (float)NAN; }
    for (k = 0; k < n; k++) nput += g->state[k] != 0 || g->target[k] != 0;
    for (hash.cap = 1024; hash.cap < 2 * nput; hash.cap *= 2) {}
    hash.key = (int64_t *)malloc(hash.cap * sizeof *hash.key); hash.head = (int64_t *)malloc(hash.cap * sizeof *hash.head);
    hash.next = (int64_t *)malloc((n ? n : 1) * sizeof *hash.next);
    if (!hash.key || !hash.head || !hash.next) goto out;
    for (k = 0; k < hash.cap; k++) hash.key[k] = -1;
    for (k = 0; k < n; k++) if (g->state[k]) cr_hput(&hash, &g->pos[3 * k], k);
    for (k = 0; k < n; k++) {                                   /* the first frontier; cells too near the grid edge never grow */
        const size_t i = k % W, j = k / W;
        if (!g->target[k]) continue;
        s.target++;
        if ((long)i < mr || (long)j < mr || i + (size_t)mr >= W || j + (size_t)mr >= H) { g->target[k] = 0; continue; }
        if (g->state[k]) continue;
        if (g->state[k - 1] || g->state[k + 1] || g->state[k - W] || g->state[k + W]) first[nf++] = k;
    }
    for (k = 0; k < n; k++) {                                   /* the rim: placed cells beside an empty target cell */
        const size_t i = k % W, j = k / W;
        if (!g->state[k] || i == 0 || j == 0 || i + 1 >= W || j + 1 >= H) continue;
        if ((g->target[k - 1] && !g->state[k - 1]) || (g->target[k + 1] && !g->state[k + 1]) ||
            (g->target[k - W] && !g->state[k - W]) || (g->target[k + W] && !g->state[k + W])) rim[nrim++] = k;
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 64)
#endif
    for (t = 0; t < (long)nrim; t++) cro_rim_stack(g, band, ctx, o, rim[t], &sk.up[rim[t]], &sk.dn[rim[t]]);
    if (o->ord_band > 0) {          /* a breadth-first distance from the surface's cells, over the whole raster */
        size_t head = 0, tail = 0, *queue = (size_t *)malloc((n ? n : 1) * sizeof *queue);
        dist = (uint32_t *)malloc((n ? n : 1) * sizeof *dist);
        if (!queue || !dist) { free(queue); goto out; }
        for (k = 0; k < n; k++) { dist[k] = g->state[k] ? 0u : UINT32_MAX; if (g->state[k]) queue[tail++] = k; }
        while (head < tail) {
            const size_t q = queue[head++], i = q % W, j = q / W;
            const size_t nb4[4] = { q - 1, q + 1, q - W, q + W };
            const int okn[4] = { i > 0, i + 1 < W, j > 0, j + 1 < H };
            int c = 0;
            for (c = 0; c < 4; c++)
                if (okn[c] && dist[nb4[c]] == UINT32_MAX) { dist[nb4[c]] = dist[q] + 1u; queue[tail++] = nb4[c]; }
        }
        free(queue);
        sk.dist = dist;
    }
    res = (CroCand *)malloc((nf ? nf : 1) * sizeof *res);
    if (!res) goto out;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 64)
#endif
    for (t = 0; t < (long)nf; t++) cro_eval(g, band, ctx, o, &sk, first[t], &res[t]);   /* independent: nothing is placed yet */
    s.evaluated += nf;
    for (k = 0; k < nf; k++) {
        CroEntry e;
        why[first[k]] = (uint8_t)res[k].code;
        if (res[k].code != 0) continue;
        cro_entry(&e, &res[k], first[k], 0);
        if (cro_push(&heap, &e) != 0) goto out;
    }
    while (heap.n) {
        CroEntry e;
        size_t q = 0;
        int c = 0, bad = 0;
        cro_pop(&heap, &e);
        q = e.cell;
        if (g->state[q] || e.ver != ver[q]) continue;                 /* placed since, or evaluated again since */
        {
            const double qq[3] = { e.q[0], e.q[1], e.q[2] };
            const size_t nb4[4] = { q - 1, q + 1, q - W, q + W };
            if (cr_stacked(g, &hash, qq, q % W, q / W)) { s.stacked++; why[q] = 11; continue; }
            for (c = 0; c < 4 && !bad; c++) {                         /* across the sheet from every placed 4-neighbour */
                double dn = 0.0;
                int a = 0;
                if (!g->state[nb4[c]]) continue;
                for (a = 0; a < 3; a++) dn += ((double)g->pos[3 * nb4[c] + (size_t)a] - qq[a]) * (double)e.n[a];
                if (fabs(dn) > o->lateral) bad = 1;
            }
            if (bad) { s.lateral++; why[q] = 12; continue; }
        }
        g->state[q] = 2; g->ring[q] = (int32_t)s.rings;               /* the order of placement (this method has no rings) */
        s.rings++;
        g->pos[3 * q] = e.q[0]; g->pos[3 * q + 1] = e.q[1]; g->pos[3 * q + 2] = e.q[2];
        sk.up[q] = e.up; sk.dn[q] = e.dn; sk.across[q] = e.across;
        why[q] = 0;
        cr_hput(&hash, &g->pos[3 * q], q);
        {   /* its empty target neighbours are evaluated again on the new support */
            const size_t nb8[8] = { q - 1, q + 1, q - W, q + W, q - W - 1, q - W + 1, q + W - 1, q + W + 1 };
            for (c = 0; c < 8; c++) {
                const size_t x = nb8[c];
                CroCand r;
                CroEntry ne;
                if (!g->target[x] || g->state[x]) continue;
                ver[x]++;
                cro_eval(g, band, ctx, o, &sk, x, &r);
                s.evaluated++;
                why[x] = (uint8_t)r.code;
                if (r.code != 0) continue;
                cro_entry(&ne, &r, x, ver[x]);
                if (cro_push(&heap, &ne) != 0) goto out;
            }
        }
    }
    for (k = 0; k < n; k++) {
        s.grown += g->state[k] == 2;
        if (g->target[k] && !g->state[k]) {                          /* what the empty cells last waited for */
            const int w = why[k];
            s.nofit += w == 1; s.noband += w == 2; s.metric += w == 3; s.short_steps += w == 4; s.long_steps += w == 5;
            s.advance += w == 6; s.ambiguous += w == 9; s.fused += w == 10; s.appeared += w == 13; s.ramp += w == 14;
        }
    }
    rc = 0;
out:
    if (why != g->why) free(why);
    free(ver); free(first); free(rim); free(res); free(heap.e); free(hash.key); free(hash.head); free(hash.next);
    free(sk.up); free(sk.dn); free(sk.across); free(dist);
    if (st) *st = s;
    return rc;
}
