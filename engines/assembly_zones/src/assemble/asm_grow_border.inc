
















enum { AGB_REACH = 12, AGB_WINDOW = 8, AGB_SAMPLES = 300, AGB_CELLS = (2*AGB_WINDOW+1)*(2*AGB_WINDOW+1), AGB_LEAST = 12, AGB_ROWS = 15 };
#define AGB_WIDTH 3.0            /* squares */
#define AGB_SPREAD .5            /* squares^2: a rim thinner than this carries no plane */
#define AGB_SLIP 24.0            /* vox */
#define AGB_LAYER 4.0            /* vox: a step up to this is one layer (the seam tolerance) */

typedef struct AgbStep {
    size_t squares[2];                    /* of a and of b */
    size_t border, rows, apart, rest;     /* rim squares that look at the other group; places compared; ... of them with too much slip; ... counted, beyond the contact */
    size_t level;                         /* (asm_grow_number.inc) about how many of the border's squares lie on one layer, the contact's with them */
    double step, step_rest;               /* vox: the median step, of all counted places and of those beyond the contact; NAN: none */
    double flat_rest, over_rest, gap;     /* shares of the rest: within AGB_LAYER; beyond it on the median's side.  The mean gap, vox */
    float at[3];                          /* the place beyond the contact whose step is the median (0: none) */
} AgbStep;

static double agb_vox; static size_t agb_least = AGB_ROWS;   /* the switch; 0 = off */
static size_t agb_refused, agb_asked; static FILE *agb_csv;

/* "vox[,rows]"; anything else is off */
static void agb_read(const char *env)
{
    double v = 0; long n = AGB_ROWS; int a = 0, b = 0; agb_vox = 0; agb_least = AGB_ROWS;
    if (!env || sscanf(env, "%lf%n", &v, &a) != 1) return;
    if (env[a] == ',') { if (sscanf(env+a+1, "%ld%n", &n, &b) != 1) return; a += 1+b; }
    if (env[a] || !(v > 0) || !isfinite(v) || n < 1 || n > 1000000) return;
    agb_vox = v; agb_least = (size_t)n;
}

/* the first square of row i at column j or after it: columns run 0, 1, ... and then the negative ones, as the keys do */
static size_t agb_from(const AgjCellPts *s, int64_t key)
{
    size_t lo = 0, hi = s->n; while (lo < hi) { size_t m = lo+(hi-lo)/2; if (s->k[m] < key) lo = m+1; else hi = m; }
    return lo;
}

/* The plane of a group near its square (ci, cj), continued to the point x of its frame: the place p there and its slopes along the frame's axes (vox per vox).  0, or 1 when too
 * little lies there to carry one. */
static int agb_plane(const AgjCellPts *s, long ci, long cj, const double x[2], double p[3], double du[3], double dv[3])
{
    const double h = ASM_JOIN_CELL_VOX; size_t at[AGB_CELLS], n = 0; double least = INFINITY;
    for (long i = ci-AGB_WINDOW; i <= ci+AGB_WINDOW; i++) for (int part = 0; part < 2; part++) {   /* columns below 0, then the others: two runs of keys */
        long j0 = part ? (cj-AGB_WINDOW > 0 ? cj-AGB_WINDOW : 0) : cj-AGB_WINDOW, j1 = part ? cj+AGB_WINDOW : (cj+AGB_WINDOW < -1 ? cj+AGB_WINDOW : -1);
        if (j0 > j1) continue;
        const int64_t end = agj_key(i, j1);
        for (size_t k = agb_from(s, agj_key(i, j0)); k < s->n && s->k[k] <= end && n < AGB_CELLS; k++) at[n++] = k;
    }
    if (n < AGB_LEAST) return 1;
#define AGB_U(k) ((((double)agj_key_i(s->k[at[k]])+.5)*h-x[0])/h)
#define AGB_V(k) ((((double)agj_key_j(s->k[at[k]])+.5)*h-x[1])/h)
    for (size_t k = 0; k < n; k++) { double u = AGB_U(k), v = AGB_V(k); least = fmin(least, u*u+v*v); }
    double w = 0, mu = 0, mv = 0, uu = 0, uv = 0, vv = 0, m[3] = {0, 0, 0}, pu[3] = {0, 0, 0}, pv[3] = {0, 0, 0};
    for (int pass = 0; pass < 2; pass++) for (size_t k = 0; k < n; k++) {   /* the means, then the moments about them */
        double u = AGB_U(k), v = AGB_V(k), e = exp(-(u*u+v*v-least)/(2*AGB_WIDTH*AGB_WIDTH)); const float *q = s->p+3*at[k];
        if (!pass) { w += e; mu += e*u; mv += e*v; for (int d = 0; d < 3; d++) m[d] += e*q[d]; if (k+1 == n) { mu /= w; mv /= w; for (int d = 0; d < 3; d++) m[d] /= w; } continue; }
        u -= mu; v -= mv; uu += e*u*u; uv += e*u*v; vv += e*v*v; for (int d = 0; d < 3; d++) { pu[d] += e*u*(q[d]-m[d]); pv[d] += e*v*(q[d]-m[d]); }
    }
#undef AGB_U
#undef AGB_V
    uu /= w; uv /= w; vv /= w; double det = uu*vv-uv*uv, small = (uu+vv-hypot(uu-vv, 2*uv))/2; if (!(small >= AGB_SPREAD) || !(det > 0)) return 1;
    for (int d = 0; d < 3; d++) {
        double a = (vv*pu[d]-uv*pv[d])/(w*det), b = (uu*pv[d]-uv*pu[d])/(w*det); p[d] = m[d]-a*mu-b*mv; du[d] = a/h; dv[d] = b/h;
    }
    return 0;
}

/* the rim of the walked group looks at the other one: from its square k, `away` squares off along one axis */
typedef struct AgbSight { size_t k; double x[2], y[2]; long ci, cj; int away; } AgbSight;   /* x, y: the middle, in the walked frame and in the other one; ci, cj: the other's square */
typedef struct AgbPlace { double step; int rest; float at[3]; } AgbPlace;
static int agb_place_order(const void *x, const void *y)
{
    const AgbPlace *a = x, *b = y; if (a->step < b->step || a->step > b->step) return a->step < b->step ? -1 : 1;
    for (int d = 0; d < 3; d++) if (a->at[d] < b->at[d] || a->at[d] > b->at[d]) return a->at[d] < b->at[d] ? -1 : 1;
    return 0;
}

/* Every rim square of `s` that sees the other group when m lays s's frame onto o's, the nearest sight of each; *n of them, NULL when there are none (*n = SIZE_MAX: no memory). */
static AgbSight *agb_sights(const AgjCellPts *s, const AgjCellPts *o, const AgjMotion *m, size_t *n)
{
    const double h = ASM_JOIN_CELL_VOX; const int64_t row = (int64_t)1 << 32; AgbSight *out = NULL; size_t cap = 0, up = 0, down = 0; *n = 0;
    for (size_t k = 0; k < s->n; k++) {
        const int64_t key = s->k[k]; const long ci = agj_key_i(key), cj = agj_key_j(key); int open = 0;
        while (up < s->n && s->k[up] < key+row) up++;
        while (down < s->n && s->k[down] < key-row) down++;
        if (!(up < s->n && s->k[up] == key+row)) open |= 1;
        if (!(down < s->n && s->k[down] == key-row)) open |= 2;
        if (agj_pts_find(s, agj_key(ci, cj+1)) < 0) open |= 4;
        if (agj_pts_find(s, agj_key(ci, cj-1)) < 0) open |= 8;
        if (!open) continue;
        AgbSight best; memset(&best, 0, sizeof best); best.away = AGB_REACH+1;
        for (int side = 0; side < 4; side++) {
            if (!(open >> side & 1)) continue;
            const long di = side == 0 ? 1 : side == 1 ? -1 : 0, dj = side == 2 ? 1 : side == 3 ? -1 : 0;
            for (int r = 0; r < best.away; r++) {
                if (r && agj_pts_find(s, agj_key(ci+r*di, cj+r*dj)) >= 0) break;   /* its own papyrus again: a hole, not the border */
                double x[2] = {((double)(ci+r*di)+.5)*h, ((double)(cj+r*dj)+.5)*h}, y[2]; agj_apply(m, x, y);
                const long oi = (long)floor(y[0]/h), oj = (long)floor(y[1]/h); if (agj_pts_find(o, agj_key(oi, oj)) < 0) continue;
                best.k = k; best.ci = oi; best.cj = oj; best.away = r; best.x[0] = ((double)ci+.5*r*(double)di+.5)*h; best.x[1] = ((double)cj+.5*r*(double)dj+.5)*h; break;
            }
        }
        if (best.away > AGB_REACH) continue;
        agj_apply(m, best.x, best.y);
        if (*n == cap) { size_t more = cap ? 2*cap : 256; AgbSight *grown = realloc(out, more*sizeof *grown); if (!grown) { free(out); *n = SIZE_MAX; return NULL; } out = grown; cap = more; }
        out[(*n)++] = best;
    }
    return out;
}

/* The steps along the border of groups a and b when t lays b's frame into a's; `contact`: the squares of a's frame around the contact.  0, or -1 out of memory. */
static int agb_measure(const AgjCellPts *a, const AgjCellPts *b, const AgjMotion *t, const AgjCells *contact, AgbStep *out)
{
    memset(out, 0, sizeof *out); out->step = out->step_rest = out->flat_rest = out->over_rest = out->gap = NAN; out->squares[0] = a->n; out->squares[1] = b->n; if (!a->n || !b->n) return 0;
    const double h = ASM_JOIN_CELL_VOX; const int turned = b->n > a->n; const AgjCellPts *s = turned ? a : b, *o = turned ? b : a; const AgjMotion m = turned ? agj_inverse(t) : *t;
    size_t n = 0; AgbSight *sight = agb_sights(s, o, &m, &n); if (!sight) return n == SIZE_MAX ? -1 : 0;
    const size_t take = n < AGB_SAMPLES ? n : AGB_SAMPLES; size_t np = 0; double gap = 0; AgbPlace place[AGB_SAMPLES]; out->border = n;
    const double r00 = m.m ? -m.c : m.c, r01 = -m.s, r10 = m.m ? -m.s : m.s, r11 = m.c;   /* s's axes in o's frame: agj_apply's matrix */
    for (size_t j = 0; j < take; j++) {
        const AgbSight *e = sight+(size_t)((uint64_t)j*(uint64_t)n/(uint64_t)take); double p[3], pu[3], pv[3], q[3], qu[3], qv[3], u[3], v[3], c[3], len = 0, step = 0, slip = 0;
        if (agb_plane(s, agj_key_i(s->k[e->k]), agj_key_j(s->k[e->k]), e->x, p, pu, pv) || agb_plane(o, e->ci, e->cj, e->y, q, qu, qv)) continue;
        for (int d = 0; d < 3; d++) { u[d] = r00*pu[d]+r01*pv[d]+qu[d]; v[d] = r10*pu[d]+r11*pv[d]+qv[d]; }   /* the slopes of both along o's axes */
        c[0] = u[1]*v[2]-u[2]*v[1]; c[1] = u[2]*v[0]-u[0]*v[2]; c[2] = u[0]*v[1]-u[1]*v[0]; len = sqrt(c[0]*c[0]+c[1]*c[1]+c[2]*c[2]); if (!(len > 1e-6)) continue;
        for (int d = 0; d < 3; d++) step += (p[d]-q[d])*c[d]/len;
        for (int d = 0; d < 3; d++) { double off = p[d]-q[d]-step*c[d]/len; slip += off*off; }
        out->rows++; gap += e->away*h; if (sqrt(slip) > e->away*h+AGB_SLIP) { out->apart++; continue; }
        const double *w = turned ? e->x : e->y; AgbPlace *l = place+np++; l->step = turned ? -step : step;   /* b's side seen from a, in either order */
        l->rest = !agj_cells_has(contact, agj_key((long)floor(w[0]/h), (long)floor(w[1]/h))); for (int d = 0; d < 3; d++) l->at[d] = (float)((p[d]+q[d])/2);
    }
    free(sight); if (out->rows) out->gap = gap/(double)out->rows; if (!np) return 0;
    size_t flat = 0, over = 0, nr = 0; for (size_t j = 0; j < np; j++) flat += fabs(place[j].step) <= AGB_LAYER;
    out->level = (size_t)((uint64_t)flat*(uint64_t)n/(uint64_t)take); flat = 0;
    qsort(place, np, sizeof *place, agb_place_order); out->step = np%2 ? place[np/2].step : (place[np/2-1].step+place[np/2].step)/2;
    for (size_t j = 0; j < np; j++) if (place[j].rest) place[nr++] = place[j];
    if (!(out->rest = nr)) return 0;
    out->step_rest = nr%2 ? place[nr/2].step : (place[nr/2-1].step+place[nr/2].step)/2; for (int d = 0; d < 3; d++) out->at[d] = place[nr/2].at[d];
    for (size_t j = 0; j < nr; j++) { flat += fabs(place[j].step) <= AGB_LAYER; over += place[j].step*(out->step_rest < 0 ? -1 : 1) > AGB_LAYER; }
    out->flat_rest = (double)flat/(double)nr; out->over_rest = (double)over/(double)nr; return 0;
}

static int agb_refuses(const AgbStep *b) { return agb_vox > 0 && b->rest >= agb_least && fabs(b->step_rest) > agb_vox; }

/* one row of grow_borders.csv; a run resumed inside a round writes that round's rows again */
static int agb_row(int round, int32_t pa, int32_t pb, size_t records, double rms, double extent, const char *verdict, const AgbStep *b)
{
    if (!agb_csv) return 0;
    return fprintf(agb_csv, "%d,%d,%d,%zu,%zu,%zu,%.4f,%.2f,%zu,%zu,%zu,%zu,%.4f,%.4f,%.4f,%.4f,%.2f,%.1f,%.1f,%.1f,%s\n", round, pa, pb, b->squares[0], b->squares[1], records, rms, extent, b->border, b->rows, b->apart, b->rest,
                   b->step, b->step_rest, b->flat_rest, b->over_rest, b->gap, (double)b->at[0], (double)b->at[1], (double)b->at[2], verdict) < 0 ? -1 : 0;
}
static int agb_open(const char *dir, int more)
{
    char path[1024]; if (agb_csv) { fclose(agb_csv); agb_csv = NULL; }
    if (!(agb_vox > 0)) return 0;
    fprintf(stderr, "[grow join] borders: a rigid join is refused where at least %zu places of its border beyond the contact step by more than %.4g vox in the median (VESUVIUS_GJ_BORDER); grow_borders.csv\n", agb_least, agb_vox);
    snprintf(path, sizeof path, "%s/grow_borders.csv", dir); if (!(agb_csv = fopen(path, more ? "ab" : "wb"))) return -1;
    return more || fprintf(agb_csv, "round,a,b,squares_a,squares_b,records,rms,extent,border_squares,places,apart,beyond,step,step_beyond,flat_beyond,over_beyond,gap,z,y,x,verdict\n") > 0 ? 0 : -1;
}
static int agb_close(void) { int bad = agb_csv && fclose(agb_csv); agb_csv = NULL; return bad ? -1 : 0; }

/* ---- unit tests ---- */

/* the squares of the rectangle [u0, u1) x [v0, v1) of a sheet, given in the group's own frame (`to`: from the sheet's frame to it).  The sheet: a cylinder of radius 400 about the
 * z axis, u around it and v along it, `lift` vox further out beyond v = from (0 before it) */
static int agb_test_squares(AgjCellPts *c, double u0, double u1, double v0, double v1, const AgjMotion *to, double lift, double from)
{
    for (int i = 0; u0+i < u1; i++) for (int j = 0; v0+j < v1; j++) {
        double p[2] = {u0+i, v0+j}, q[2], r = 400+(p[1] > from ? lift : 0), g = p[0]/400; agj_apply(to, p, q); float at[3] = {(float)(r*cos(g)), (float)(r*sin(g)), (float)p[1]};
        if (agj_pts_push(c, agj_key((long)floor(q[0]/ASM_JOIN_CELL_VOX), (long)floor(q[1]/ASM_JOIN_CELL_VOX)), at)) return -1;
    }
    return agj_pts_unique(c);
}

static int agb_selftest(void)
{
    int fails = 0, first = 0; static const char *const off[] = {NULL, "", "0", "-3", "nan", "inf", "5,", "5,0", "5x", "5,7x", "x"}; const double vox = agb_vox; const size_t least = agb_least;
#define AGB_BAD(x) ((x) ? (first = first ? first : __LINE__, 1) : 0)
    for (size_t k = 0; k < sizeof off/sizeof *off; k++) { agb_read(off[k]); fails += AGB_BAD(agb_vox > 0); }
    agb_read("5"); fails += AGB_BAD(fabs(agb_vox-5) > 0 || agb_least != AGB_ROWS); agb_read("6.5,8"); fails += AGB_BAD(fabs(agb_vox-6.5) > 0 || agb_least != 8);
    /* two sheets side by side along u = 0 with a gap, each in its own frame, one of them larger; the contact lies at v < 40 */
    AgjMotion fa = agj_identity(), fb = agj_identity(); fa.c = cos(.7); fa.s = sin(.7); fa.tx = -310; fa.ty = 45; fb.c = cos(-2.1); fb.s = sin(-2.1); fb.tx = 77; fb.ty = -900;
    AgjMotion ib = agj_inverse(&fb), t = agj_compose(&fa, &ib), back = agj_inverse(&t); AgjCells contact = {0}, none = {0}; double worst[2] = {0, 0};
    for (int i = -40; i < 40; i++) for (int j = -20; j < 40; j++) { double p[2] = {i, j}, q[2]; agj_apply(&fa, p, q); fails += AGB_BAD(agj_cells_push(&contact, agj_key((long)floor(q[0]/ASM_JOIN_CELL_VOX), (long)floor(q[1]/ASM_JOIN_CELL_VOX)))); }
    agj_cells_unique(&contact);
    static const double lift[] = {0, 11, -11, 8, 3}, gap[] = {2, 14, 30};
    for (size_t l = 0; l < sizeof lift/sizeof *lift; l++) for (size_t g = 0; g < sizeof gap/sizeof *gap; g++) {
        AgjCellPts a = {0}, b = {0}; AgbStep s, r, q; fails += AGB_BAD(agb_test_squares(&a, -260, 0, 0, 300, &fa, 0, 40) || agb_test_squares(&b, gap[g], gap[g]+120, 0, 300, &fb, lift[l], 40));
        fails += AGB_BAD(agb_measure(&a, &b, &t, &contact, &s) || agb_measure(&b, &a, &back, &none, &r) || agb_measure(&a, &b, &t, &none, &q));
        /* the outer side of the cylinder is where the frame's normal points when both frames keep the hand: the sign is that of the lift or its opposite, the same for all */
        const double e = fabs(fabs(s.step_rest)-fabs(lift[l])); worst[0] = fmax(worst[0], e); worst[1] = fmax(worst[1], fabs(s.gap-gap[g]));
        fails += AGB_BAD(!(e < 1.2) || s.rest < 40 || s.rest >= s.rows || s.apart || s.border < 60 || fabs(s.gap-gap[g]) > 6+.25*gap[g]);   /* the gap is taken along an axis of the walked frame, up to 45 degrees off */
        fails += AGB_BAD(fabs(lift[l]) > 7 ? !(s.over_rest > .95) || !(s.flat_rest < .05) : !(s.flat_rest > .95));
        fails += AGB_BAD(fabs(lift[l]) > 7 ? s.level < 6 || s.level > 24 : s.level < s.border*9/10 || s.level > s.border);   /* the contact's 40 vox, or the whole border */
        fails += AGB_BAD(!(fabs(r.step_rest+q.step_rest) < .8) || r.rest != r.rows-r.apart);       /* a and b the other way round: the other sign, nothing near a contact */
        agb_vox = 5; agb_least = AGB_ROWS; fails += AGB_BAD(agb_refuses(&s) != (fabs(lift[l]) > 5)); agb_vox = 1e9; fails += AGB_BAD(agb_refuses(&s)); agb_vox = 0; fails += AGB_BAD(agb_refuses(&s)); agb_vox = 5; agb_least = 1000; fails += AGB_BAD(agb_refuses(&s));
        if (!l && !g) {   /* b shifted along the sheet by 60 vox in the scroll: every place slips, none is counted */
            AgjCellPts c = {0}; fails += AGB_BAD(agb_test_squares(&c, 62, 182, 0, 300, &fb, 0, 40)); AgjMotion by = agj_identity(); by.tx = -60; AgjMotion to_sheet = agj_compose(&by, &ib), n = agj_compose(&fa, &to_sheet); AgbStep w;
            fails += AGB_BAD(agb_measure(&a, &c, &n, &contact, &w) || w.rows < 60 || w.apart < w.rows*9/10 || agb_refuses(&w)); agj_pts_free(&c);
        }
        agj_pts_free(&a); agj_pts_free(&b);
    }
    {   /* a loose piece in a hole of a sheet, over the frame's axes (squares left of and below 0); too thin a piece; far apart; nothing at all */
        AgjMotion id = agj_identity(); AgjCellPts a = {0}, hole = {0}, b = {0}, thin = {0}, empty = {0}; AgbStep s; int bad = agb_test_squares(&a, -200, 200, -200, 200, &id, 0, 1e9);
        for (size_t k = 0; !bad && k < a.n; k++) if (labs(2*agj_key_i(a.k[k])+1) > 31 || labs(2*agj_key_j(a.k[k])+1) > 31) bad = agj_pts_push(&hole, a.k[k], a.p+3*k);
        bad = bad || agb_test_squares(&b, -48, 48, -48, 48, &id, 9, -1e9) || agb_test_squares(&thin, 204, 208, -200, 200, &id, 9, -1e9); fails += AGB_BAD(bad);
        fails += AGB_BAD(agb_measure(&hole, &b, &id, &none, &s) || s.border != 92 || s.rest != 92 || s.rows != 92 || fabs(fabs(s.step_rest)-9) > 1.2);
        fails += AGB_BAD(agb_measure(&a, &thin, &id, &none, &s) || s.rows || !s.border || isfinite(s.step) || agb_refuses(&s));
        AgjMotion off_by = agj_identity(); off_by.tx = 5000; fails += AGB_BAD(agb_measure(&a, &b, &off_by, &none, &s) || s.border || agb_measure(&a, &empty, &id, &none, &s) || s.border || agb_measure(&empty, &a, &id, &none, &s) || s.border);
        agj_pts_free(&a); agj_pts_free(&hole); agj_pts_free(&b); agj_pts_free(&thin);
    }
#undef AGB_BAD
    free(contact.k); agb_vox = vox; agb_least = least;
    fprintf(stderr, "  grow-join borders (VESUVIUS_GJ_BORDER): the switch; two sheets on one layer and a layer apart, in frames of their own, both ways round, with gaps up to 30 vox: steps off by %.2f vox at most, gaps by %.1f: %s (%d failed, the first at line %d)\n",
            worst[0], worst[1], fails ? "FAIL" : "ok", fails, first);
    return fails;
}
