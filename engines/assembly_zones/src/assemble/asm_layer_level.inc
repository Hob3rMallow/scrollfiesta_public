
















typedef struct AlaLevel { double weight, up[2], z0, step, *h; size_t n; } AlaLevel;   /* h[k]: the layout's height at the scan height z0+k step, linear between */

static double ala_level_weight = 0;   /* read once per case */
static struct { size_t groups; double area, before, after; } ala_level_total;   /* the flattenings with the pull: papyrus, and area x squared height error */

/* the node at or below the scan height z; part: the share of the next one */
static size_t ala_level_node(const AlaLevel *L, double z, double *part)
{ double x = (z-L->z0)/L->step, k = fmin(fmax(floor(x), 0), (double)(L->n-2)); *part = x-k; return (size_t)k; }
static double ala_level_at(const AlaLevel *L, double z) { double p; size_t k = ala_level_node(L, z, &p); return (1-p)*L->h[k]+p*L->h[k+1]; }

/* Nodes over the scan heights of a group's charts, no heights yet.  0, or -1 when there is nothing to measure. */
static int ala_level_open(Arena_T arena, AlaLevel *L, const AsmField *f, const size_t *chart, size_t count, double weight)
{
    double lo = INFINITY, hi = -INFINITY; memset(L, 0, sizeof *L); if (!f->xyz || !f->mass) return -1;
    for (size_t k = 0; k < count; k++) {
        size_t v0 = f->vertex_offset[chart[k]]; if (v0 == SIZE_MAX) continue;
        for (size_t v = v0; v < v0+f->run->charts[chart[k]].nv; v++) { double z = f->xyz[3*v]; lo = fmin(lo, z); hi = fmax(hi, z); }
    }
    if (!isfinite(lo) || !isfinite(hi)) return -1;
    L->weight = weight; L->up[1] = 1; L->z0 = lo; L->step = ASM_LAYER_LEVEL_STEP_VOX; L->n = (size_t)floor((hi-lo)/L->step)+2; L->h = ARENA_CALLOC(arena, L->n, sizeof *L->h);
    return 0;
}

/* The direction and the heights that fit a layout best, from sums over its papyrus: mass[2 n], every node with itself and with the next one; p[2 n], the flat
 * coordinates gathered at the nodes, and pp, their second moments xx, xy, yy, both about `mid`.  For any direction the best heights are the mean height at every z.
 * What they leave is a quadratic form in the direction, so the best direction is its lesser axis; it points the way the scan height grows.  work[3 n]. */
static void ala_level_solve(AlaLevel *L, const double *mass, const double *p, const double pp[3], const double mid[2], double *work)
{
    size_t n = L->n; double *d = work, *x = work+n, sum = 0, left[3] = {pp[0], pp[1], pp[2]}, middle = 0, rise = 0;
    for (size_t k = 0; k < n; k++) { sum += mass[2*k]; middle += (double)k*mass[2*k]; }
    middle = sum > 0 ? middle/sum : 0; double tie = 1e-9*sum/(double)n+1e-300;   /* a node without papyrus lies between its neighbours */
    for (size_t k = 0; k < n; k++) {
        double own = mass[2*k]+(k ? tie : 0)+(k+1 < n ? tie : 0), off = k ? mass[2*k-1]-tie : 0, m = k ? off/d[k-1] : 0; d[k] = own-m*off;
        for (size_t e = 0; e < 2; e++) x[2*k+e] = p[2*k+e]-(k ? m*x[2*k-2+e] : 0);
    }
    for (size_t k = n; k-- > 0; ) for (size_t e = 0; e < 2; e++) x[2*k+e] = (x[2*k+e]-(k+1 < n ? (mass[2*k+1]-tie)*x[2*k+2+e] : 0))/d[k];
    for (size_t k = 0; k < n; k++) { left[0] -= x[2*k]*p[2*k]; left[1] -= x[2*k]*p[2*k+1]; left[2] -= x[2*k+1]*p[2*k+1]; }
    double axis = .5*atan2(2*left[1], left[0]-left[2]); L->up[0] = -sin(axis); L->up[1] = cos(axis);
    for (size_t k = 0; k < n; k++) rise += mass[2*k]*((double)k-middle)*(L->up[0]*x[2*k]+L->up[1]*x[2*k+1]);
    if (rise < 0) { L->up[0] = -L->up[0]; L->up[1] = -L->up[1]; }
    for (size_t k = 0; k < n; k++) L->h[k] = L->up[0]*(x[2*k]+mid[0])+L->up[1]*(x[2*k+1]+mid[1]);
}

/* the same from the layout in f->uv; work[7 n] */
static void ala_level_fit(AlaLevel *L, const AsmField *f, const size_t *chart, size_t count, double *work)
{
    size_t n = L->n; double *mass = work, *p = work+2*n, pp[3] = {0, 0, 0}, mid[2] = {0, 0}; int found = 0; memset(work, 0, 4*n*sizeof *work);
    for (size_t k = 0; k < count; k++) {
        size_t v0 = f->vertex_offset[chart[k]], nv = v0 == SIZE_MAX ? 0 : f->run->charts[chart[k]].nv; if (!nv) continue;
        if (!found) { mid[0] = f->uv[2*v0]; mid[1] = f->uv[2*v0+1]; found = 1; }
        for (size_t v = v0; v < v0+nv; v++) {
            double t, a = f->mass[v], x = f->uv[2*v]-mid[0], y = f->uv[2*v+1]-mid[1]; size_t q = ala_level_node(L, f->xyz[3*v], &t);
            mass[2*q] += a*(1-t)*(1-t); mass[2*q+1] += a*t*(1-t); mass[2*q+2] += a*t*t;
            p[2*q] += a*(1-t)*x; p[2*q+1] += a*(1-t)*y; p[2*q+2] += a*t*x; p[2*q+3] += a*t*y; pp[0] += a*x*x; pp[1] += a*x*y; pp[2] += a*y*y;
        }
    }
    ala_level_solve(L, mass, p, pp, mid, work+4*n);
}

/* chart c: the sum of papyrus area x squared height error, without the weight */
static double ala_level_chart(const AlaLevel *L, const AsmField *f, size_t c)
{
    double e = 0; size_t v0 = f->vertex_offset[c];
    for (size_t v = v0; v < v0+f->run->charts[c].nv; v++) { double r = L->up[0]*f->uv[2*v]+L->up[1]*f->uv[2*v+1]-ala_level_at(L, f->xyz[3*v]); e += f->mass[v]*r*r; }
    return e;
}

/* ---- rigid charts --------------------------------------------------------------- */

/* What the pull needs of a rigid chart are sums about its centre, the same at every step.  A chart's entries are the nodes it reaches. */
typedef struct AlaLevelRigid {
    AlaLevel fit; size_t charts;
    size_t *at, *first;            /* the entries at[c] .. at[c+1] of chart c, for the nodes from first[c] on */
    double *sum, *part, *mass;     /* [6 charts]: area, x, y, xx, xy, yy; [5 entries], p = the node's share of a point: p, p x, p y, p p, p (the next node's p); [2 n]: ala_level_solve */
} AlaLevelRigid;

/* chart[s] is the chart at slot s, turning about centre[s]; the layout in f->uv.  0, or -1. */
static int ala_level_rigid_open(Arena_T arena, AlaLevelRigid *R, const AsmField *f, const size_t *chart, size_t count, const double *centre, double weight)
{
    memset(R, 0, sizeof *R); if (ala_level_open(arena, &R->fit, f, chart, count, weight)) return -1;
    R->charts = count; R->at = ARENA_ALLOC(arena, (count+1)*sizeof *R->at); R->first = ARENA_ALLOC(arena, (count+1)*sizeof *R->first); R->at[0] = 0; double t;
    for (size_t c = 0; c < count; c++) {
        size_t lo = SIZE_MAX, hi = 0, v0 = f->vertex_offset[chart[c]];
        for (size_t v = v0; v < v0+f->run->charts[chart[c]].nv; v++) { size_t k = ala_level_node(&R->fit, f->xyz[3*v], &t); if (k < lo) lo = k; if (k > hi) hi = k; }
        R->first[c] = lo; R->at[c+1] = R->at[c]+(lo == SIZE_MAX ? 0 : hi-lo+2);
    }
    R->sum = ARENA_CALLOC(arena, 6*count, sizeof *R->sum); R->part = ARENA_CALLOC(arena, 5*(R->at[count] ? R->at[count] : 1), sizeof *R->part); R->mass = ARENA_CALLOC(arena, 2*R->fit.n, sizeof *R->mass);
    for (size_t c = 0; c < count; c++) {
        size_t v0 = f->vertex_offset[chart[c]]; double *s = R->sum+6*c;
        for (size_t v = v0; v < v0+f->run->charts[chart[c]].nv; v++) {
            double a = f->mass[v], x = f->uv[2*v]-centre[2*c], y = f->uv[2*v+1]-centre[2*c+1]; size_t k = ala_level_node(&R->fit, f->xyz[3*v], &t); double *p = R->part+5*(R->at[c]+k-R->first[c]);
            s[0] += a; s[1] += a*x; s[2] += a*y; s[3] += a*x*x; s[4] += a*x*y; s[5] += a*y*y;
            p[0] += a*(1-t); p[1] += a*(1-t)*x; p[2] += a*(1-t)*y; p[3] += a*(1-t)*(1-t); p[4] += a*t*(1-t); p[5] += a*t; p[6] += a*t*x; p[7] += a*t*y; p[8] += a*t*t;
        }
        for (size_t e = R->at[c]; e < R->at[c+1]; e++) { size_t k = R->first[c]+e-R->at[c]; R->mass[2*k] += R->part[5*e+3]; R->mass[2*k+1] += R->part[5*e+4]; }
    }
    return 0;
}

/* a copy with heights of its own, for a fit that runs beside another one */
static AlaLevelRigid ala_level_rigid_own(Arena_T arena, const AlaLevelRigid *R)
{ AlaLevelRigid own = *R; own.fit.h = ARENA_ALLOC(arena, R->fit.n*sizeof *own.fit.h); memcpy(own.fit.h, R->fit.h, R->fit.n*sizeof *own.fit.h); return own; }

/* the direction and the heights for the poses turn[], shift[] */
static void ala_level_rigid_fit(Arena_T arena, AlaLevelRigid *R, const double *centre, const double *turn, const double *shift)
{
    if (!R->charts) return;
    Arena_Mark mark = Arena_save(arena); size_t n = R->fit.n; double *p = ARENA_CALLOC(arena, 2*n, sizeof *p), *work = ARENA_ALLOC(arena, 3*n*sizeof *work), pp[3] = {0, 0, 0}, mid[2] = {centre[0]+shift[0], centre[1]+shift[1]};
    for (size_t c = 0; c < R->charts; c++) {
        const double *s = R->sum+6*c; double co = cos(turn[c]), si = sin(turn[c]), x = centre[2*c]+shift[2*c]-mid[0], y = centre[2*c+1]+shift[2*c+1]-mid[1], mx = co*s[1]-si*s[2], my = si*s[1]+co*s[2];
        pp[0] += s[0]*x*x+2*x*mx+co*co*s[3]-2*co*si*s[4]+si*si*s[5]; pp[1] += s[0]*x*y+x*my+y*mx+co*si*(s[3]-s[5])+(co*co-si*si)*s[4]; pp[2] += s[0]*y*y+2*y*my+si*si*s[3]+2*co*si*s[4]+co*co*s[5];
        for (size_t e = R->at[c]; e < R->at[c+1]; e++) { const double *q = R->part+5*e; size_t k = R->first[c]+e-R->at[c]; p[2*k] += q[0]*x+co*q[1]-si*q[2]; p[2*k+1] += q[0]*y+si*q[1]+co*q[2]; }
    }
    ala_level_solve(&R->fit, R->mass, p, pp, mid, work); Arena_restore(arena, mark);
}

/* Slot c in its pose: the sum of area x squared height error.  out (NULL: not): half its derivatives by the turn and by the height, then the halves of the second ones
 * of the linear model: turn-turn, turn-height, height-height. */
static double ala_level_rigid_at(const AlaLevelRigid *R, size_t c, const double *centre, const double *turn, const double *shift, double out[5])
{
    const double *s = R->sum+6*c, *up = R->fit.up; double co = cos(turn[c]), si = sin(turn[c]), ax = co*up[0]+si*up[1], ay = -si*up[0]+co*up[1];   /* `up` in the chart's own frame; its derivative by the turn is (ay, -ax) */
    double base = up[0]*(centre[2*c]+shift[2*c])+up[1]*(centre[2*c+1]+shift[2*c+1]), e = ax*ax*s[3]+2*ax*ay*s[4]+ay*ay*s[5], by_turn = ax*ay*s[3]+(ay*ay-ax*ax)*s[4]-ax*ay*s[5], by_height = ax*s[1]+ay*s[2];
    for (size_t k = R->at[c]; k < R->at[c+1]; k++) {
        const double *p = R->part+5*k; double g = base-R->fit.h[R->first[c]+k-R->at[c]], next = k+1 < R->at[c+1] ? base-R->fit.h[R->first[c]+k-R->at[c]+1] : 0;
        e += p[3]*g*g+2*p[4]*g*next+2*g*(ax*p[1]+ay*p[2]); by_turn += g*(ay*p[1]-ax*p[2]); by_height += g*p[0];
    }
    if (out) { out[0] = by_turn; out[1] = by_height; out[2] = ay*ay*s[3]-2*ax*ay*s[4]+ax*ax*s[5]; out[3] = ay*s[1]-ax*s[2]; out[4] = s[0]; }
    return e;
}
static double ala_level_rigid_sum(const AlaLevelRigid *R, const double *centre, const double *turn, const double *shift)
{ double e = 0; for (size_t c = 0; R && c < R->charts; c++) e += ala_level_rigid_at(R, c, centre, turn, shift, NULL); return e; }

/* ---- one face of the smooth step -------------------------------------------------- */

/* The second derivatives of a face's energy A (|J|^2 + |J^-1|^2), halved, without what is negative.  The flattening's own matrix counts every turn of a face as
 * if it cost energy, so a slow bend, which is all turning, hardly moves in its steps.  Here a turn is free where the face is undistorted.
 * J = U diag(s1, s2) V^T; for a displacement d (x or y) of a node with the gradient g: in the axes of U with a = v1 . g, b = v2 . g. */
typedef struct AlaBendFace { double u[2], v[2], own[2], shear, swap, pull[2]; } AlaBendFace;

static int ala_bend_face(const double j[4], double A, AlaBendFace *z)
{
    double E = .5*(j[0]+j[3]), F = .5*(j[0]-j[3]), G = .5*(j[2]+j[1]), H = .5*(j[2]-j[1]), Q = hypot(E, H), R = hypot(F, G), s1 = Q+R, s2 = Q-R; if (!(s2 > 0)) return -1;
    double a1 = atan2(G, F), a2 = atan2(H, E), u = .5*(a2+a1), v = u-a2, both = s1*s2, cube = both*both*both;
    double flip = .5*A*(1+(s1*s1+both+s2*s2)/cube), twist = .5*A*fmax(1-(s1*s1-both+s2*s2)/cube, 0);
    z->u[0] = cos(u); z->u[1] = sin(u); z->v[0] = cos(v); z->v[1] = sin(v); z->own[0] = A*(1+3/(s1*s1*s1*s1)); z->own[1] = A*(1+3/(s2*s2*s2*s2)); z->shear = flip+twist; z->swap = flip-twist;
    z->pull[0] = -A*(s1-1/(s1*s1*s1)); z->pull[1] = -A*(s2-1/(s2*s2*s2)); return 0;
}
/* the gradient g in the axes of V */
static void ala_bend_axes(const AlaBendFace *z, const double g[2], double at[2]) { at[0] = z->v[0]*g[0]+z->v[1]*g[1]; at[1] = z->v[0]*g[1]-z->v[1]*g[0]; }
/* out += the 2 x 2 block between two nodes with the gradients p (its rows) and q (its columns), both in the axes of V */
static void ala_bend_pair(const AlaBendFace *z, const double p[2], const double q[2], double out[4])
{
    double a = z->own[0]*p[0]*q[0]+z->shear*p[1]*q[1], b = z->swap*p[1]*q[0], c = z->swap*p[0]*q[1], d = z->own[1]*p[1]*q[1]+z->shear*p[0]*q[0], co = z->u[0], si = z->u[1];
    double r[4] = {co*a-si*c, co*b-si*d, si*a+co*c, si*b+co*d};   /* U times it, then times U^T */
    out[0] += r[0]*co-r[1]*si; out[1] += r[0]*si+r[1]*co; out[2] += r[2]*co-r[3]*si; out[3] += r[2]*si+r[3]*co;
}
/* side += half of what the face pulls the node with that gradient (in the axes of V) by */
static void ala_bend_pull(const AlaBendFace *z, const double p[2], double side[2])
{ double a = z->pull[0]*p[0], b = z->pull[1]*p[1]; side[0] += z->u[0]*a-z->u[1]*b; side[1] += z->u[1]*a+z->u[0]*b; }
