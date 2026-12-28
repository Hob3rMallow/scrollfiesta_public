




























#include <assert.h>

typedef struct AlaPoseSeam {       /* one seam's witness rows between slots a and b, by their weighted sums */
    size_t a, b;
    double w, p[2], q[2];          /* the weight; the mean of the points on a's side and of their partners on b's side */
    double vp, vq, dot, cross;     /* about the means: a's and b's square sums, their inner product and p x q */
} AlaPoseSeam;

static int ala_pose_steps = ASM_LAYER_POSE_STEPS;   /* at most, at each bound; the unit test lowers it */
/* A bound is done when a step takes less than this share off the cost: [0] at every bound but the last (the next one only carries on from there), [1] at the last.
 * With 1e-2 and 1e-5 the three groups of PHerc0175A close as many seams (to 0.3%) as with 30 steps at every bound, in 32 to 119 steps instead of 112 to 180. */
static double ala_pose_gain[2] = {ASM_LAYER_POSE_GAIN_ON, ASM_LAYER_POSE_GAIN};
typedef struct AlaPoseAt { double m[2], ua[2], ub[2], dot, cross, cost; } AlaPoseAt;

typedef struct AlaPoseStats { size_t charts, seams, open_before, open_after, apart; int steps, kept, straight, capped, unordered; double cost_before, cost_after, weight, moved, seconds, high[2]; } AlaPoseStats;   /* high: the rms height error before and after */

/* One seam in the poses turn[], shift[] (each slot turns about centre[]): the gap m of the means, the means' motion per turn, the
 * turned sums and the cost, the sum of weight x squared gap over its rows. */
static AlaPoseAt ala_pose_at(const AlaPoseSeam *s, const double *centre, const double *turn, const double *shift)
{
    AlaPoseAt at; const double *mean[2] = {s->p, s->q}; const size_t slot[2] = {s->a, s->b}; double arm[2][2], x[2][2];
    for (int e = 0; e < 2; e++) {
        size_t c = slot[e]; double co = cos(turn[c]), si = sin(turn[c]), dx = mean[e][0]-centre[2*c], dy = mean[e][1]-centre[2*c+1];
        arm[e][0] = co*dx-si*dy; arm[e][1] = si*dx+co*dy;
        for (int d = 0; d < 2; d++) x[e][d] = arm[e][d]+centre[2*c+(size_t)d]+shift[2*c+(size_t)d];
    }
    double psi = turn[s->b]-turn[s->a], co = cos(psi), si = sin(psi);
    at.m[0] = x[0][0]-x[1][0]; at.m[1] = x[0][1]-x[1][1];
    at.ua[0] = -arm[0][1]; at.ua[1] = arm[0][0]; at.ub[0] = -arm[1][1]; at.ub[1] = arm[1][0];
    at.dot = s->dot*co-s->cross*si; at.cross = s->cross*co+s->dot*si;
    at.cost = s->w*(at.m[0]*at.m[0]+at.m[1]*at.m[1])+s->vp+s->vq-2*at.dot;
    return at;
}

/* How much of its weight a seam of that cost keeps at the bound (INFINITY: all of it). */
static double ala_pose_share(const AlaPoseSeam *s, double cost, double bound)
{ double limit = s->w*bound*bound; return cost > limit ? limit/cost : 1; }

static double ala_pose_cost(const AlaPoseSeam *seam, size_t ns, const double *centre, const double *turn, const double *shift, double bound)
{
    double e = 0;
    for (size_t s = 0; s < ns; s++) {
        double cost = ala_pose_at(seam+s, centre, turn, shift).cost, limit = seam[s].w*bound*bound;
        e += cost > limit ? limit*(1+log(cost/limit)) : cost;
    }
    return e;
}

/* with the pull on the height (L; NULL = none) */
static double ala_pose_cost_all(const AlaPoseSeam *seam, size_t ns, const AlaLevelRigid *L, const double *centre, const double *turn, const double *shift, double bound)
{ double e = ala_pose_cost(seam, ns, centre, turn, shift, bound); return L ? e+L->fit.weight/ASM_LAYER_SEAM_WEIGHT*ala_level_rigid_sum(L, centre, turn, shift) : e; }

/* the same layout turned and shifted as a whole, so that slot root is where it was given */
static void ala_pose_home(size_t n, size_t root, const double *centre, double *turn, double *shift)
{
    double back = turn[root], co = cos(back), si = sin(back), x0 = centre[2*root]+shift[2*root], y0 = centre[2*root+1]+shift[2*root+1];
    for (size_t c = 0; c < n; c++) {
        double x = centre[2*c]+shift[2*c]-x0, y = centre[2*c+1]+shift[2*c+1]-y0; turn[c] -= back;
        shift[2*c] = co*x+si*y+centre[2*root]-centre[2*c]; shift[2*c+1] = co*y-si*x+centre[2*root+1]-centre[2*c+1];
    }
    turn[root] = 0; shift[2*root] = shift[2*root+1] = 0;
}

/* turn1[], shift1[]: the poses `scale` steps x[] away from turn[], shift[].  Returns how far the farthest vertex goes; a NaN stays one. */
static double ala_pose_go(size_t n, size_t root, const double *radius, const double *x, double scale, const double *turn, const double *shift, double *turn1, double *shift1)
{
    double moved = 0;
    for (size_t v = 0; v < n; v++) {
        double dt = 0, dx = 0, dy = 0;
        if (v != root) { size_t i = 3*(v < root ? v : v-1); dt = scale*x[i]; dx = scale*x[i+1]; dy = scale*x[i+2]; }
        turn1[v] = turn[v]+dt; shift1[2*v] = shift[2*v]+dx; shift1[2*v+1] = shift[2*v+1]+dy;
        double went = hypot(dx, dy)+fabs(dt)*radius[v]; if (!(went <= moved)) moved = went;
    }
    return moved;
}

/* turn[n] and shift[2 n] from what they hold (0 = the layout given) to the least cost at each of bound[nb] in turn; slot root stays.  L: the pull on the height, or NULL.
 * (Doubling a step while the cost falls saved no step on the three groups of PHerc0175A, and is not done.)
 * radius[]: how far a slot's vertices lie from its centre, for the size of a step.  st: the cost at the last bound before and after.
 * Returns 0; -1 when a system could not be solved (the best poses so far). */
static int ala_pose_solve(Arena_T arena, size_t n, size_t root, const double *centre, const double *radius, const AlaPoseSeam *seam,
                          size_t ns, AlaLevelRigid *L, const double *bound, int nb, double *turn, double *shift, AlaPoseStats *st)
{
    size_t home = root; if (L) { root = n; ala_level_rigid_fit(arena, L, centre, turn, shift); }   /* root = n: no slot is fixed */
    st->charts = n; st->seams = ns; st->steps = st->capped = 0; st->moved = 0;
    st->cost_before = st->cost_after = ala_pose_cost_all(seam, ns, L, centre, turn, shift, bound[nb-1]);
    if (n < 2 || !ns || n > (size_t)INT_MAX/16 || ns > (size_t)INT_MAX/16) return 0;
    Arena_Mark mark = Arena_save(arena);
    size_t loose = n-(root < n), unknowns = 3*loose, nt = (L ? 6 : 5)*loose+7*ns; SparseRepeat_T cache = NULL; int status = 0;
    int *row = ARENA_ALLOC(arena, nt*sizeof *row), *col = ARENA_ALLOC(arena, nt*sizeof *col);
    double *val = ARENA_ALLOC(arena, nt*sizeof *val), *diag = ARENA_ALLOC(arena, 5*n*sizeof *diag), *g = ARENA_ALLOC(arena, 3*n*sizeof *g);
    double *rhs = ARENA_ALLOC(arena, unknowns*sizeof *rhs), *x = ARENA_ALLOC(arena, unknowns*sizeof *x);
    double *turn1 = ARENA_ALLOC(arena, n*sizeof *turn1), *shift1 = ARENA_ALLOC(arena, 2*n*sizeof *shift1), *skew = L ? ARENA_ALLOC(arena, n*sizeof *skew) : NULL, pull = L ? L->fit.weight/ASM_LAYER_SEAM_WEIGHT : 0;
#define ALA_POSE_AT(c) (3*((c) < root ? (c) : (c)-1))
    for (int at_bound = 0; at_bound < nb && !status; at_bound++) {
    double c = bound[at_bound], cost = ala_pose_cost_all(seam, ns, L, centre, turn, shift, c); st->capped = 1;   /* the last bound's word counts */
    for (int step = 0; step < ala_pose_steps; step++) {
        size_t k = 0; memset(diag, 0, 5*n*sizeof *diag); memset(g, 0, 3*n*sizeof *g);   /* diag: turn-turn, turn-x, turn-y, x-x, y-y */
        for (size_t s = 0; s < ns; s++) {
            const AlaPoseSeam *q = seam+s; AlaPoseAt at = ala_pose_at(q, centre, turn, shift); double part = ala_pose_share(q, at.cost, c), w = part*q->w; size_t a = q->a, b = q->b;
            at.dot *= part; at.cross *= part;
            double *da = diag+5*a, *db = diag+5*b;
            da[0] += w*(at.ua[0]*at.ua[0]+at.ua[1]*at.ua[1])+part*q->vp; da[1] += w*at.ua[0]; da[2] += w*at.ua[1]; da[3] += w; da[4] += w;
            db[0] += w*(at.ub[0]*at.ub[0]+at.ub[1]*at.ub[1])+part*q->vq; db[1] += w*at.ub[0]; db[2] += w*at.ub[1]; db[3] += w; db[4] += w;
            g[3*a] += w*(at.ua[0]*at.m[0]+at.ua[1]*at.m[1])-at.cross; g[3*a+1] += w*at.m[0]; g[3*a+2] += w*at.m[1];
            g[3*b] -= w*(at.ub[0]*at.m[0]+at.ub[1]*at.m[1])-at.cross; g[3*b+1] -= w*at.m[0]; g[3*b+2] -= w*at.m[1];
            if (a == root || b == root) continue;
            const double block[7] = {-(w*(at.ua[0]*at.ub[0]+at.ua[1]*at.ub[1])+at.dot), -w*at.ua[0], -w*at.ua[1], -w*at.ub[0], -w*at.ub[1], -w, -w};
            const int ra[7] = {0, 0, 0, 1, 2, 1, 2}, rb[7] = {0, 1, 2, 0, 0, 1, 2};
            for (int e = 0; e < 7; e++, k++) {
                int i = (int)ALA_POSE_AT(a)+ra[e], j = (int)ALA_POSE_AT(b)+rb[e];
                row[k] = i > j ? i : j; col[k] = i > j ? j : i; val[k] = block[e];
            }
        }
        for (size_t v = 0; L && v < n; v++) {   /* the pull on the height; skew: x-y, which the seams do not have */
            double at[5], x0 = L->fit.up[0], y0 = L->fit.up[1], *d = diag+5*v; ala_level_rigid_at(L, v, centre, turn, shift, at); for (int e = 0; e < 5; e++) at[e] *= pull;
            d[0] += at[2]; d[1] += at[3]*x0; d[2] += at[3]*y0; d[3] += at[4]*x0*x0; d[4] += at[4]*y0*y0; skew[v] = at[4]*x0*y0; g[3*v] += at[0]; g[3*v+1] += at[1]*x0; g[3*v+2] += at[1]*y0;
        }
        double mean[2] = {0, 0};
        for (size_t v = 0; v < n; v++) if (v != root) { mean[0] += diag[5*v]; mean[1] += diag[5*v+3]; }
        mean[0] /= (double)loose; mean[1] /= (double)loose;
        for (size_t v = 0; v < n; v++) if (v != root) {
            int i = (int)ALA_POSE_AT(v); const double *d = diag+5*v;
            const int di[5] = {0, 1, 2, 1, 2}, dj[5] = {0, 0, 0, 1, 2};
            const double dv[5] = {d[0]+ASM_LAYER_POSE_RIDGE*(d[0]+mean[0]), d[1], d[2], d[3]+ASM_LAYER_POSE_RIDGE*(d[3]+mean[1]), d[4]+ASM_LAYER_POSE_RIDGE*(d[4]+mean[1])};
            for (int e = 0; e < 5; e++, k++) { row[k] = i+di[e]; col[k] = i+dj[e]; val[k] = dv[e]; }
            if (L) { row[k] = i+2; col[k] = i+1; val[k++] = skew[v]; }
            for (int e = 0; e < 3; e++) { rhs[i+e] = -g[3*v+(size_t)e]; x[i+e] = 0; }
        }
        if (Sparse_repeat_solve(&cache, (int)unknowns, (int)k, row, col, val, rhs, x)) { status = -1; st->capped = 0; break; }
        double scale = 1, trial = cost, moved = 0; int better = 0;
        for (int half = 0; half < 12 && !better; half++, scale *= better ? 1 : .5) {
            moved = ala_pose_go(n, root, radius, x, scale, turn, shift, turn1, shift1);
            trial = ala_pose_cost_all(seam, ns, L, centre, turn1, shift1, c); better = isfinite(moved) && trial <= cost;
        }
        if (!better) { st->capped = 0; break; }
        memcpy(turn, turn1, n*sizeof *turn); memcpy(shift, shift1, 2*n*sizeof *shift);
        double gain = cost-trial; cost = trial; st->steps++; st->moved = fmax(st->moved, moved);
        if (L) { ala_level_rigid_fit(arena, L, centre, turn, shift); cost = ala_pose_cost_all(seam, ns, L, centre, turn, shift, c); gain += trial-cost; }   /* the heights that fit best now */
        if (moved <= ASM_LAYER_POSE_MOVED_VOX || gain <= ala_pose_gain[at_bound+1 == nb]*fabs(cost+gain)) { st->capped = 0; break; }
    }
    }
#undef ALA_POSE_AT
    if (L && home < n) { ala_pose_home(n, home, centre, turn, shift); ala_level_rigid_fit(arena, L, centre, turn, shift); }
    st->cost_after = ala_pose_cost_all(seam, ns, L, centre, turn, shift, bound[nb-1]); Sparse_repeat_free(&cache); Arena_restore(arena, mark); return status;
}

/* What stays open: the sum of weight x squared gap, a seam no more than at the bound. */
static double ala_pose_open(const AlaPoseSeam *seam, size_t ns, const double *centre, const double *turn, const double *shift, double bound)
{ double e = 0; for (size_t s = 0; s < ns; s++) e += fmin(ala_pose_at(seam+s, centre, turn, shift).cost, seam[s].w*bound*bound); return e; }

/* How well the seams within `bound` (vox, rms) hold the slots together: the area of the part a slot lies in, averaged over the area (area NULL: every slot
 * counts 1).  most: optional, the share of the largest part. */
static double ala_pose_held(Arena_T arena, size_t n, const double *area, const AlaPoseSeam *seam, size_t ns, const double *centre, const double *turn, const double *shift, double bound, double *most)
{
    Arena_Mark mark = Arena_save(arena); size_t *up = ARENA_ALLOC(arena, n*sizeof *up); double *sum = ARENA_CALLOC(arena, n, sizeof *sum), all = 0, held = 0, big = 0; for (size_t c = 0; c < n; c++) up[c] = c;
    for (size_t s = 0; s < ns; s++) {
        if (!(ala_pose_at(seam+s, centre, turn, shift).cost <= seam[s].w*bound*bound)) continue;
        size_t end[2] = {seam[s].a, seam[s].b};
        for (int e = 0; e < 2; e++) while (up[end[e]] != end[e]) { up[end[e]] = up[up[end[e]]]; end[e] = up[end[e]]; }
        if (end[0] != end[1]) { size_t low = end[0] < end[1] ? 0 : 1; up[end[1-low]] = end[low]; }
    }
    for (size_t c = 0; c < n; c++) { size_t r = c; while (up[r] != r) r = up[r]; double a = area ? area[c] : 1; sum[r] += a; all += a; }
    for (size_t c = 0; c < n; c++) { held += sum[c]*sum[c]; big = fmax(big, sum[c]); }
    if (most) *most = all > 0 ? big/all : 0;
    Arena_restore(arena, mark); return all > 0 ? held/all : 0;
}

typedef struct AlaPoseWays {
    size_t n, root, ns; const double *centre, *radius, *bound; const AlaPoseSeam *seam; int nb; double *turn[2], *shift[2]; AlaPoseStats st[2]; int status[2]; const AlaLevelRigid *level; double off[2];
} AlaPoseWays;

static void ala_pose_way(void *ctx, size_t begin, size_t end, int slot)
{
    AlaPoseWays *w = ctx; (void)slot;
    for (size_t k = begin; k < end; k++) {
        Arena_T arena = Arena_new(); int from = (int)k;                                     /* 0: through every bound; 1: through all but the first */
        AlaLevelRigid own, *L = NULL; if (w->level) { own = ala_level_rigid_own(arena, w->level); L = &own; }
        w->status[k] = ala_pose_solve(arena, w->n, w->root, w->centre, w->radius, w->seam, w->ns, L, w->bound+from, w->nb-from, w->turn[k], w->shift[k], w->st+k);
        w->off[k] = ala_level_rigid_sum(L, w->centre, w->turn[k], w->shift[k]); Arena_dispose(&arena);
    }
}

/* Which of two layouts is better, 0 or 1, by what each leaves open (ala_pose_open) and what its closed seams hold together (ala_pose_held).  The one that leaves
 * a tenth less open; when they leave about the same, the one that holds more than a hundredth more together; else the one that leaves less open.  What holds
 * together does not count alone: a rigid seed closes a tree of seams, holds everything together by it and leaves half the seams open. */
static int ala_pose_second(const double open[2], const double held[2])
{
    if (open[1] <= .9*open[0]) return 1;
    if (open[0] <= .9*open[1]) return 0;
    return fabs(held[1]-held[0]) > .01*fmax(held[0], held[1]) ? held[1] > held[0] : open[1] <= open[0];
}

/* The better (ala_pose_second) of two solves from the poses given: through every bound, and through all but the first (the plain fit); both at once when a core
 * is idle.  area[], hold: what is held together, by area and by the seams within so many vox.  st->straight: 1 when it was the second; the costs become
 * ala_pose_open's, with the pull on the height. */
static int ala_pose_best(Arena_T arena, size_t n, size_t root, const double *centre, const double *radius, const double *area, double hold, const AlaPoseSeam *seam,
                         size_t ns, AlaLevelRigid *L, const double *bound, int nb, double *turn, double *shift, AlaPoseStats *st)
{
    Arena_Mark mark = Arena_save(arena); double *turn1 = ARENA_ALLOC(arena, n*sizeof *turn1), *shift1 = ARENA_ALLOC(arena, 2*n*sizeof *shift1);
    memcpy(turn1, turn, n*sizeof *turn); memcpy(shift1, shift, 2*n*sizeof *shift);
    double open0 = ala_pose_open(seam, ns, centre, turn, shift, bound[nb-1]), pull = L ? L->fit.weight/ASM_LAYER_SEAM_WEIGHT : 0, off = 0, papyrus = 0;
    if (L) { ala_level_rigid_fit(arena, L, centre, turn, shift); off = ala_level_rigid_sum(L, centre, turn, shift); open0 += pull*off; for (size_t c = 0; c < n; c++) papyrus += L->sum[6*c]; }
    AlaPoseWays w = {n, root, ns, centre, radius, bound, seam, nb, {turn, turn1}, {shift, shift1}, {*st, *st}, {0, -1}, L, {0, 0}};
    VesPool_run(nb > 1 ? 2 : 1, 1, ala_pose_way, &w, VesPool_share()); int status = w.status[0]; *st = w.st[0];
    st->straight = 0; st->cost_before = open0; st->cost_after = ala_pose_open(seam, ns, centre, turn, shift, bound[nb-1])+pull*w.off[0];
    if (nb > 1) { st->steps += w.st[1].steps; w.st[1].cost_after = ala_pose_open(seam, ns, centre, turn1, shift1, bound[nb-1])+pull*w.off[1]; }
    double open[2] = {st->cost_after, w.st[1].cost_after}, held[2] = {0, 0};
    if (nb > 1) { held[0] = ala_pose_held(arena, n, area, seam, ns, centre, turn, shift, hold, NULL); held[1] = ala_pose_held(arena, n, area, seam, ns, centre, turn1, shift1, hold, NULL); }
    if (nb > 1 && ala_pose_second(open, held)) {
        memcpy(turn, turn1, n*sizeof *turn); memcpy(shift, shift1, 2*n*sizeof *shift); st->cost_after = w.st[1].cost_after; st->moved = w.st[1].moved; st->capped = w.st[1].capped; st->straight = 1; status = w.status[1];
    }
    st->high[0] = papyrus > 0 ? sqrt(off/papyrus) : 0; st->high[1] = papyrus > 0 ? sqrt(w.off[st->straight]/papyrus) : 0;
    Arena_restore(arena, mark); return status;
}

/* Seam s's rows by their sums, from the layout in f->uv; 0 when no row counts. */
static int ala_pose_seam(const AsmField *f, size_t s, AlaPoseSeam *out)
{
    const AsmFieldSeam *seam = f->seams+s; memset(out, 0, sizeof *out);
    for (int pass = 0; pass < 2; pass++) {   /* the weight and the means, then the sums about them */
        for (size_t k = 0; k < seam->count; k++) {
            const AsmWitness *w = f->witness+seam->first+k; double half = .5*w->weight;
            if (!w->valid || !(half > 0)) continue;
            for (int dir = 0; dir < 2; dir++) {   /* direction 0: a's face against b's vertex; 1: b's face against a's vertex */
                double face[2] = {0, 0}; const double *vert = f->uv+2*(size_t)w->vertex[dir][3];
                for (int c = 0; c < 3; c++) for (int d = 0; d < 2; d++) face[d] += w->coefficient[dir][c]*f->uv[2*(size_t)w->vertex[dir][c]+(size_t)d];
                const double *p = dir ? vert : face, *q = dir ? face : vert;
                if (!pass) { out->w += half; for (int d = 0; d < 2; d++) { out->p[d] += half*p[d]; out->q[d] += half*q[d]; } continue; }
                double px = p[0]-out->p[0], py = p[1]-out->p[1], qx = q[0]-out->q[0], qy = q[1]-out->q[1];
                out->vp += half*(px*px+py*py); out->vq += half*(qx*qx+qy*qy); out->dot += half*(px*qx+py*qy); out->cross += half*(px*qy-py*qx);
            }
        }
        if (!(out->w > 0)) return 0;
        if (!pass) for (int d = 0; d < 2; d++) { out->p[d] /= out->w; out->q[d] /= out->w; }
    }
    return 1;
}

/* The poses of a group's seated charts (order[0..count) ascending) solved as a whole from the seed in f->uv, and applied when the cost
 * got smaller; the root stays.  out[] (n_seams; NULL: not) marks the seams then more than `apart` vox open (rms; 0 = none); level: the weight
 * of the pull on the height, 0 = none.  0, or -1 when a system could not be solved (the best layout so far stands). */
static int ala_pose_group(Arena_T arena, AsmField *f, const size_t *order, size_t count, size_t root, const uint8_t *active,
                          const uint8_t *placed, double apart, double level, uint8_t *out, AlaPoseStats *st)
{
    double begin = ves_clock_sec(); memset(st, 0, sizeof *st);
    for (size_t k = 1; k < count; k++) if (order[k-1] >= order[k]) { st->unordered = 1; return 0; }   /* the slots are found by bisection */
    if (count < 3 || count > (size_t)INT_MAX/16) return 0;
    Arena_Mark mark = Arena_save(arena);
    size_t *slot = ARENA_ALLOC(arena, count*sizeof *slot), *chart = ARENA_ALLOC(arena, count*sizeof *chart), n = 0, ns = 0, at = SIZE_MAX;
    for (size_t k = 0; k < count; k++) {
        size_t c = order[k]; slot[k] = SIZE_MAX;
        if (!placed[c] || f->vertex_offset[c] == SIZE_MAX || !f->run->charts[c].nv) continue;
        if (c == root) at = n;
        slot[k] = n; chart[n++] = c;
    }
    AlaPoseSeam *seam = ARENA_ALLOC(arena, (f->n_seams ? f->n_seams : 1)*sizeof *seam); size_t *id = ARENA_ALLOC(arena, (f->n_seams ? f->n_seams : 1)*sizeof *id);
    for (size_t s = 0; s < f->n_seams; s++) {
        const AsmFieldSeam *q = f->seams+s; if (!active[s] || q->a == q->b || q->a < 0 || q->b < 0) continue;
        size_t a = ala_group_slot(order, count, (size_t)q->a), b = ala_group_slot(order, count, (size_t)q->b);
        if (a == SIZE_MAX || b == SIZE_MAX || slot[a] == SIZE_MAX || slot[b] == SIZE_MAX || !ala_pose_seam(f, s, seam+ns)) continue;
        seam[ns].a = slot[a]; seam[ns].b = slot[b]; id[ns++] = s;
    }
    if (at == SIZE_MAX || n < 3 || !ns) { Arena_restore(arena, mark); return 0; }
    double *centre = ARENA_CALLOC(arena, 2*n, sizeof *centre), *radius = ARENA_CALLOC(arena, n, sizeof *radius), *area = ARENA_ALLOC(arena, n*sizeof *area);
    double *turn = ARENA_CALLOC(arena, n, sizeof *turn), *shift = ARENA_CALLOC(arena, 2*n, sizeof *shift);
    for (size_t c = 0; c < n; c++) {
        area[c] = f->run->charts[chart[c]].area3d;
        size_t v0 = f->vertex_offset[chart[c]], nv = f->run->charts[chart[c]].nv;
        for (size_t v = v0; v < v0+nv; v++) for (int d = 0; d < 2; d++) centre[2*c+(size_t)d] += f->uv[2*v+(size_t)d]/(double)nv;
        for (size_t v = v0; v < v0+nv; v++) radius[c] = fmax(radius[c], hypot(f->uv[2*v]-centre[2*c], f->uv[2*v+1]-centre[2*c+1]));
    }
    AsmSeamMeasure m;
    for (size_t s = 0; s < ns; s++) { AsmField_seam(f, id[s], f->uv, &m); st->open_before += !m.pass; st->weight += seam[s].w; }
    static const double bound[] = {INFINITY, ASM_LAYER_POSE_LADDER}; AlaLevelRigid R, *L = level > 0 && !ala_level_rigid_open(arena, &R, f, chart, n, centre, level) ? &R : NULL;
    int status = ala_pose_best(arena, n, at, centre, radius, area, apart > 0 ? apart : ASM_SEAM_TOLERANCE_VOX, seam, ns, L, bound, (int)(sizeof bound/sizeof *bound), turn, shift, st);
    if (st->cost_after < st->cost_before) {
        st->kept = 1;
        for (size_t c = 0; c < n; c++) if (c != at) {
            size_t v0 = f->vertex_offset[chart[c]], nv = f->run->charts[chart[c]].nv; double co = cos(turn[c]), si = sin(turn[c]);
            for (size_t v = v0; v < v0+nv; v++) {
                double x = f->uv[2*v]-centre[2*c], y = f->uv[2*v+1]-centre[2*c+1];
                f->uv[2*v] = co*x-si*y+centre[2*c]+shift[2*c]; f->uv[2*v+1] = si*x+co*y+centre[2*c+1]+shift[2*c+1];
            }
        }
    }
    for (size_t s = 0; s < ns; s++) {
        AsmField_seam(f, id[s], f->uv, &m); st->open_after += !m.pass;
        if (out && apart > 0 && !(m.rms <= apart)) { out[id[s]] = 1; st->apart++; }
    }
    st->seconds = ves_clock_sec()-begin; Arena_restore(arena, mark); return status;
}

/* read once per case; the run's totals (under the critical section below) */
static int ala_pose_on = 0; static double ala_pose_apart = 0;
static struct { size_t groups, charts, seams, open_before, open_after, apart, closed_later, unsolved, capped, small, unordered; double seconds; } ala_pose_total;

/* The group's start, from the rigid seed.  Returns the seams that take no part in the flattening, marked in an array of f->n_seams on
 * `arena` (they are out of active[] until ala_pose_back), or NULL when there are none. */
static uint8_t *ala_pose_job(Arena_T arena, AsmField *f, const size_t *order, size_t count, size_t root, uint8_t *active, const uint8_t *placed)
{
    uint8_t *out = ala_pose_apart > 0 ? ARENA_CALLOC(arena, f->n_seams ? f->n_seams : 1, 1) : NULL;
    AlaPoseStats st; int bad = ala_pose_group(arena, f, order, count, root, active, placed, ala_pose_apart, ala_blocks_use(f->nv) ? ala_level_weight : 0, out, &st) != 0; char high[80] = "";
    assert(!st.unordered);   /* the engine sorts a group's charts; without that the group keeps its seed, and is counted */
    if (!st.seams) {
#pragma omp critical(ala_pose)
        { ala_pose_total.small += !st.unordered; ala_pose_total.unordered += st.unordered != 0; }
        return NULL;
    }
    for (size_t s = 0; st.apart && s < f->n_seams; s++) if (out[s]) active[s] = 0;
#pragma omp critical(ala_pose)
    {
        ala_pose_total.groups++; ala_pose_total.charts += st.charts; ala_pose_total.seams += st.seams; ala_pose_total.unsolved += (size_t)bad; ala_pose_total.capped += st.capped != 0; ala_pose_total.apart += st.apart;
        ala_pose_total.open_before += st.open_before; ala_pose_total.open_after += st.open_after; ala_pose_total.seconds += st.seconds;
    }
    if (st.high[0] > 0) snprintf(high, sizeof high, ", height off by %.1f vox (rms) before, %.1f after", st.high[0], st.high[1]);
    if (f->nv >= ASM_LAYER_SLIM_LOG_VERTICES)
        fprintf(stderr, "[layer pose] %zu charts, %zu vertices: %zu of %zu seams open in the seed, %zu after the rigid fit of all charts at once, %zu of them left out of the flattening "
                "(%d steps, the better %s, farthest %.1f vox%s, %.2f s%s)\n", st.charts, f->nv, st.open_before, st.seams, st.open_after, st.apart, st.steps, st.straight ? "straight from the seed" : "by way of the plain fit", st.moved, high, st.seconds,
                bad ? "; a system could not be solved" : st.capped ? "; ended at the step limit" : "");
    return st.apart ? out : NULL;
}

/* After the flattening: the seams left out are active again and measured with the others. */
static void ala_pose_back(const AsmField *f, const uint8_t *out, uint8_t *active)
{
    size_t closed = 0; AsmSeamMeasure m;
    for (size_t s = 0; out && s < f->n_seams; s++) if (out[s]) { active[s] = 1; AsmField_seam((AsmField *)f, s, f->uv, &m); closed += m.pass != 0; }
#pragma omp critical(ala_pose)
    ala_pose_total.closed_later += closed;
}
