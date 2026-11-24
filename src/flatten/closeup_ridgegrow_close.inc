#define CR_CLOSE_BINS 2001   /* pair lengths per cell in steps of 0.01; the last bin holds everything longer */

/* the tangent planes of the positioned cells (state 1..3), from their positioned 4-neighbours (central where both sides
 * are positioned, one-sided otherwise): nrm[3k..] the unit normal, has[k] 1 when cell k has a neighbour along each axis */
static void cr_close_normals(const CloseupRidgegrowGrid *g, float *nrm, uint8_t *has)
{
    const size_t W = g->W, H = g->H;
    size_t i = 0, j = 0;
    memset(has, 0, W * H);
    for (j = 0; j < H; j++)
        for (i = 0; i < W; i++) {
            const size_t k = j * W + i;
            const int l = i > 0 && g->state[k - 1], r = i + 1 < W && g->state[k + 1];
            const int d = j > 0 && g->state[k - W], u = j + 1 < H && g->state[k + W];
            double tu[3], tv[3], nx[3], len = 0.0;
            int c = 0;
            if (!g->state[k] || !(l || r) || !(d || u)) continue;
            for (c = 0; c < 3; c++) {
                tu[c] = (double)g->pos[3 * (r ? k + 1 : k) + (size_t)c] - g->pos[3 * (l ? k - 1 : k) + (size_t)c];
                tv[c] = (double)g->pos[3 * (u ? k + W : k) + (size_t)c] - g->pos[3 * (d ? k - W : k) + (size_t)c];
            }
            nx[0] = tu[1] * tv[2] - tu[2] * tv[1]; nx[1] = tu[2] * tv[0] - tu[0] * tv[2]; nx[2] = tu[0] * tv[1] - tu[1] * tv[0];
            len = sqrt(nx[0] * nx[0] + nx[1] * nx[1] + nx[2] * nx[2]);
            if (len < 1e-9) continue;
            for (c = 0; c < 3; c++) nrm[3 * k + (size_t)c] = (float)(nx[c] / len);
            has[k] = 1;
        }
}

/* cell b's distance from cell a's tangent plane, in cells; -1 when a has none */
static double cr_close_off(const CloseupRidgegrowGrid *g, const float *nrm, const uint8_t *has, size_t a, size_t b)
{
    double dn = 0.0;
    int c = 0;
    if (!has[a]) return -1.0;
    for (c = 0; c < 3; c++) dn += ((double)g->pos[3 * b + (size_t)c] - g->pos[3 * a + (size_t)c]) * nrm[3 * a + (size_t)c];
    return fabs(dn) / g->cell;
}

/* the 4-neighbour pairs of positioned cells against the slope bound (max_slope <= 0: none counted).  A pair of a sheet
 * cell (state 1..3) and a membrane cell is over it when the membrane cell lies more than max_slope cells off the sheet
 * cell's plane: rel marks the sheet cell.  A pair of two sheet cells is over it when either lies that far off the other's
 * plane: rel marks both.  A cell with no plane is judged by the pair's length.  rel is W*H, zeroed here.
 * hist[CR_CLOSE_BINS] counts the pairs with a membrane cell by 3-D length per cell, *longest = the longest of those.
 * Returns the pairs over the bound */
static size_t cr_close_steep(const CloseupRidgegrowGrid *g, const float *nrm, const uint8_t *has, double max_slope, uint8_t *rel,
                             size_t *hist, double *longest)
{
    const size_t W = g->W, H = g->H;
    const double max_len = sqrt(1.0 + max_slope * max_slope);
    size_t i = 0, j = 0, over = 0;
    memset(rel, 0, W * H);
    memset(hist, 0, CR_CLOSE_BINS * sizeof *hist);
    *longest = 0.0;
    for (j = 0; j < H; j++)
        for (i = 0; i < W; i++) {
            const size_t a = j * W + i;
            int t = 0;
            if (!g->state[a]) continue;
            for (t = 0; t < 2; t++) {
                const size_t b = t == 0 ? a + 1 : a + W;
                const int ma = g->state[a] == 4, mb = g->state[b < W * H ? b : a] == 4;
                double d = 0.0, off = 0.0;
                int c = 0, steep = 0;
                if ((t == 0 && i + 1 >= W) || (t == 1 && j + 1 >= H) || !g->state[b]) continue;
                for (c = 0; c < 3; c++) {
                    const double e = (double)g->pos[3 * a + (size_t)c] - g->pos[3 * b + (size_t)c];
                    d += e * e;
                }
                d = sqrt(d) / g->cell;
                if (ma || mb) {
                    const double bin = d * 100.0;
                    hist[bin < (double)(CR_CLOSE_BINS - 1) ? (size_t)bin : (size_t)(CR_CLOSE_BINS - 1)]++;
                    if (d > *longest) *longest = d;
                }
                if (!(max_slope > 0.0) || (ma && mb)) continue;
                /* Relax only the requested repair and its expanding membrane rim.
                 * An unrelated step elsewhere in the accepted sheet is not a repair target. */
                if (!ma && !mb && !g->target[a] && !g->target[b]) continue;
                if (ma || mb) {                                   /* a sheet cell and a membrane cell */
                    const size_t sc = ma ? b : a, mc = ma ? a : b;
                    off = cr_close_off(g, nrm, has, sc, mc);
                    steep = off < 0.0 ? d > max_len : off > max_slope;
                    if (steep) { rel[sc] = 1; over++; }
                } else {                                          /* two sheet cells */
                    const double oa = cr_close_off(g, nrm, has, a, b), ob = cr_close_off(g, nrm, has, b, a);
                    steep = (oa < 0.0 && ob < 0.0) ? d > max_len : (oa > max_slope || ob > max_slope);
                    if (steep) { rel[a] = 1; rel[b] = 1; over++; }
                }
            }
        }
    return over;
}

int CloseupRidgegrow_close(CloseupRidgegrowGrid *g, double max_slope, int max_rounds, uint8_t *released,
                           CloseupRidgegrowCloseStats *st)
{
    size_t W = 0, H = 0, n = 0;
    CloseupRidgegrowCloseStats s = {0};
    int saved = 0;
    if (st) *st = s;
    if (!g || !isfinite(max_slope) || max_slope < 0.0 || max_rounds < 0 ||
        !isfinite(g->cell) || g->cell <= 0.0 || g->W > INT32_MAX || g->H > INT32_MAX ||
        (g->H && g->W > SIZE_MAX / g->H)) return -1;
    W = g->W; H = g->H; n = W * H;
    if (!n) { s.complete = 1; if (st) *st = s; return 0; }
    if (n > SIZE_MAX / (3 * sizeof(float)) || !g->state || !g->target || !g->pos) return -1;
    float *xg = (float *)malloc((n ? n : 1) * sizeof *xg), *yg = (float *)malloc((n ? n : 1) * sizeof *yg);
    float *zg = (float *)malloc((n ? n : 1) * sizeof *zg), *pos0 = (float *)malloc((n ? n : 1) * 3 * sizeof *pos0);
    float *nrm = (float *)calloc((n ? n : 1) * 3, sizeof *nrm);
    uint8_t *sst = (uint8_t *)malloc(n ? n : 1), *rel = (uint8_t *)malloc(n ? n : 1), *has = (uint8_t *)malloc(n ? n : 1);
    uint8_t *state0 = (uint8_t *)malloc(n ? n : 1), *target0 = (uint8_t *)malloc(n ? n : 1);
    size_t *hist = (size_t *)malloc(CR_CLOSE_BINS * sizeof *hist);
    size_t k = 0, total = 0, acc = 0;
    int round = 0, rc = -1, have50 = 0, b = 0;
    double longest = 0.0;
    if (!xg || !yg || !zg || !pos0 || !nrm || !sst || !rel || !has || !state0 || !target0 || !hist) goto out;
    memcpy(state0, g->state, n); memcpy(target0, g->target, n); memcpy(pos0, g->pos, n * 3 * sizeof *pos0);
    saved = 1;
    for (k = 0; k < n; k++) {
        if (g->state[k] > 5) goto out;
        if (g->state[k] && (!isfinite(g->pos[3*k]) || !isfinite(g->pos[3*k+1]) || !isfinite(g->pos[3*k+2]))) goto out;
    }
    memset(hist, 0, CR_CLOSE_BINS * sizeof *hist);
    cr_close_normals(g, nrm, has);   /* the measured sheet's planes, before any membrane */
    for (k = 0; k < n; k++) s.empty += g->target[k] && !g->state[k];
    /* Zero means solve to the measured stop. Each continuation releases at least
     * one fixed cell, so the active set is finite. A positive limit is a work budget. */
    for (round = 0; ; round++) {
        TifXYZBridgeStats bs;
        Arena_T arena = Arena_new();
        size_t nrel = 0;
        int brc = 0;
        memset(&bs, 0, sizeof bs);
        for (k = 0; k < n; k++) {
            if (g->state[k] && g->state[k] != 4) {
                sst[k] = TIFXYZ_CELL_SHEET; xg[k] = g->pos[3 * k]; yg[k] = g->pos[3 * k + 1]; zg[k] = g->pos[3 * k + 2];
            } else {   /* the target's empty cells (and its membrane, solved again); every other empty cell is a wall */
                sst[k] = g->target[k] ? TIFXYZ_CELL_EMPTY : TIFXYZ_CELL_CONTESTED;
                xg[k] = yg[k] = zg[k] = -1.0f;
            }
        }
        brc = TifXYZ_bridge(arena, xg, yg, zg, sst, NULL, (int)W, (int)H, 0.0, &bs);
        Arena_dispose(&arena);
        if (brc != 0) goto out;
        s.closed = 0;
        for (k = 0; k < n; k++) {
            if (sst[k] == TIFXYZ_CELL_BRIDGED) {
                g->pos[3 * k] = xg[k]; g->pos[3 * k + 1] = yg[k]; g->pos[3 * k + 2] = zg[k];
                g->state[k] = 4;
                s.closed++;
            } else if (g->state[k] == 4) g->state[k] = 0;   /* a membrane cell this solve left out */
        }
        s.rounds = round + 1; s.components = bs.components; s.components_unsolved = bs.components_unsolved;
        s.steep = cr_close_steep(g, nrm, has, max_slope, rel, hist, &longest);
        if (round == 0) s.steep_first = s.steep;
        fprintf(stderr, "[closeup_ridgegrow] closing solve %d: membrane=%zu steep=%zu unsolved=%zu\n",
                s.rounds, s.closed, s.steep, s.components_unsolved);
        fflush(stderr);
        if (s.steep == 0) break;
        if ((max_rounds > 0 && round + 1 >= max_rounds) || round == INT_MAX - 1) {
            s.work_limit_reached = 1; break;
        }
        for (k = 0; k < n; k++) {
            if (!rel[k]) continue;
            if (g->state[k] == 1 || g->state[k] == 5) { s.released_known++; if (released) released[k] = 1; }
            else s.released_grown++;
            g->state[k] = 0; g->target[k] = 1;
            nrel++;
        }
        if (!nrel) { s.stalled = 1; break; }
    }
    for (k = 0; k < n; k++) {   /* the rim: the known cells next to the membrane are meshed again by the patch */
        const size_t i = k % W, j = k / W;
        long di = 0, dj = 0;
        int beside = 0;
        if (g->state[k] != 1) continue;
        for (dj = -1; dj <= 1 && !beside; dj++)
            for (di = -1; di <= 1 && !beside; di++) {
                const long ii = (long)i + di, jj = (long)j + dj;
                if (ii >= 0 && jj >= 0 && ii < (long)W && jj < (long)H) beside = g->state[(size_t)jj * W + (size_t)ii] == 4;
            }
        if (beside) rel[k] = 2; else rel[k] = 0;
    }
    for (k = 0; k < n; k++)
        if (g->state[k] == 1 && rel[k] == 2) { g->state[k] = 5; s.rim++; if (released) released[k] = 1; }
    for (b = 0; b < CR_CLOSE_BINS; b++) total += hist[b];
    for (b = 0; b < CR_CLOSE_BINS && total; b++) {
        acc += hist[b];
        if (!have50 && 2 * acc >= total) { s.stretch_p50 = 0.01 * (double)b; have50 = 1; }
        if (100 * acc >= 99 * total) { s.stretch_p99 = 0.01 * (double)b; break; }
    }
    s.stretch_max = longest;
    for (k = 0; k < n; k++) s.remaining += g->target[k] && !g->state[k];
    s.complete = s.remaining == 0 && s.steep == 0 && s.components_unsolved == 0;
    rc = s.complete ? 0 : 1;
out:
    if (rc < 0 && saved) {
        memcpy(g->state, state0, n); memcpy(g->target, target0, n); memcpy(g->pos, pos0, n * 3 * sizeof *pos0);
        if (released) memset(released, 0, n);
    }
    free(xg); free(yg); free(zg); free(pos0); free(nrm); free(sst); free(rel); free(has); free(state0); free(target0); free(hist);
    if (st && rc >= 0) *st = s;
    return rc;
}

