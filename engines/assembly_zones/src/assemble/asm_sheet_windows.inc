/* asm_sheet_windows.inc -- a large sheet cut into straight windows before the ribbon is packed.
 * (2026-12-25, vesuvius-c-a0; EXPERIMENT, off: VESUVIUS_RIBBON_WINDOWS="bend degrees,area vox^2[,length vox]")
 *
 * Why.  A sheet joined over many turns is no rectangle in the plane.  The papyrus bends a little in every turn (a cone, a roll that was
 * not quite straight), so its flat layout is an arc: PHerc0139's largest sheet is forecast at 1,442 cm^2, 48 turns and up to 248 degrees
 * from end to end.  Such a piece fits no line of the reading strip and has no single fibre frame, and growing it whole (the growth holds
 * 0.5 to 1 KB for every covered vox^2) would take more memory than any machine here has.
 *
 * What.  Before the ribbon is packed, every piece past a limit is cut into windows that follow each other along the sheet.  Each bends by
 * at most BEND, holds at most AREA and is at most LENGTH long.  The windows are then packed, turned to their fibres, filled and grown as
 * pieces of their own, side by side in reading order, and the grow-join does not put two windows of one sheet back together
 * (asm_grow_windows.inc).  The cuts are for display and computing only.  No chart, face or join is removed: a join across a cut keeps its
 * record and is marked ASM_REL_WINDOW, which is neither a tear nor an obligation, and the tables (sheet_windows.csv, _charts.csv,
 * _cuts.csv, _holes.csv, .json) say which window of which sheet every chart is in, so the sheet can be put back.
 *
 * How.
 *   1. The sheets: charts joined by the rule the pack itself uses (asv_piece_owners).
 *   2. Where a chart lies along its sheet: its angle about the scroll's axis, continued from chart to chart through the joins, all joins
 *      at once by least squares.  A loop of joins that does not close is spread over the sheet instead of deciding at one place.
 *   3. Which way the sheet runs in the plane: the gradient of the height along the axis, summed over 1/ASM_WINDOW_BINS turn and smoothed.
 *   4. The places to cut: the fewest windows within the limits and, among those, the most even ones (a dynamic programme).
 *   5. Each cut line: the minimum cut of the joins in a band about its place, every join priced by its length, a chart on the far side of
 *      the place by how far it lies from it.  Every hole the sheet encloses there is a node of its own, tied to the charts on its rim up to
 *      ASM_WINDOW_HOLE_WEIGHT times as firmly: a hole stays whole in one window, where the fill can close it, unless going around it costs
 *      more.  The weight grows with the hole's width without a step; a crack between two charts hardly counts.
 *   6. Every window is one part of the sheet that joins in force hold together.  The pack also counts a join that is not in force when its
 *      two sides happen to lie well; such a pair stays in place only as long as the rest of the sheet keeps it there.  What hangs on its
 *      window through another one goes to the neighbour it shares the longest joins with, or becomes a window of its own.
 *
 * VESUVIUS_RIBBON_PARTS=<the assembly's layer_self.csv> (off when unset or 0): before 4., a sheet is taken apart where its own joins speak
 * against it.  The table has the price (log odds) of every join offered to the assembly's numbering, those it opened too.  An open join
 * inside a sheet says that its two sides belong a turn or more away from where they lie.  So all joins of a sheet, kept and open, are asked
 * once more on their own, without the patches lying over each other that the numbering also went by: every patch gets a whole number of
 * turns, a join costs its price for every turn by which its two sides miss the step around the axis between them, and the numbers that cost
 * least are found exactly (L1Sync_solve_large).  A kept join they do not fit is one where the evidence contradicts itself; what still hangs
 * together without those joins is a part, and the parts become windows of their own, each cut further by 3. to 6. if it is too large.
 * Nothing is moved and no part is called wrong; sheet_parts.csv and sheet_parts_joins.csv list the parts and what spoke for and against
 * each pair of them.
 * MEASURED, KEEP IT OFF.  On a spiral the rule cuts about one weak line a turn, wherever that lies, and says nothing about where the sheet is
 * wrong.  Open joins between neighbouring layers are nearly all wrong the same way, one turn off; without the patches over each other the
 * cheapest answer is to fold the spiral onto itself and pay for one line a turn.  PHerc0139's largest sheet in the first grouping of job
 * 166815 (1,556 cm^2, 48 turns) falls into 45 rings of 1 to 59 cm^2 by 0.11% of the joins.  That separates 114 of the 144 places where a
 * hand-traced fibre changes its turn, but cutting once a turn at an arbitrary angle separates 131 to 135 of them (scripts/c42_turn_links.py),
 * and two points of a fibre a full turn apart in that sheet are right in 92% of cases, as two points 1 cm apart are.  Putting the parts
 * together again by the open joins that fit the rule's numbers raises the wrong share a turn apart from 5.6% to 42% (c42_rejoin.py). */

#include "../common/maxflow.h"
#include "../common/l1sync.h"

#define ASW_TAU 6.28318530717958647692
#define ASW_PRICE_UNITS 1000.0                                               /* of the solver a unit of log odds */
typedef struct AswLimits { double bend, area, length; } AswLimits;
typedef struct AswEdge { int32_t a, b; double length; int fits; } AswEdge;   /* a join of one sheet, between its members a and b; fits: not in force, its sides only lie well */
typedef struct AswHole { size_t cut; double area, rim, p[2]; int near_cut, crossed; } AswHole;   /* a hole in the drawing about a cut: its size, its middle in the layout */
typedef struct AswRim { size_t hole; int32_t member; } AswRim;               /* one cell edge between a hole and a member */
typedef struct AswHoles { AswHole *hole; AswRim *rim; size_t n, cap, n_rim, cap_rim; } AswHoles;
typedef struct AswWindow { size_t charts, faces; double area, turn_lo, turn_hi, length, bend; } AswWindow;
typedef struct AswSheet {
    size_t n, ne, windows, loose; size_t *chart; AswEdge *edge;   /* loose: parts of a window that no join in force ties to it */
    double *theta, *radius, *axial, *area, *grad;   /* a member's angle (turns), radius, height, area and its height's gradient over its faces */
    double *turn; int32_t *window; AswWindow *row;  /* its place along the sheet (turns, growing outward) and its window */
    double worst, turns, bend; AswHoles holes;
    double *price; AswEdge *open; size_t no; int32_t *part; size_t parts;   /* the price of every join in edge[]; the open joins inside the sheet (length = the price); a member's part */
} AswSheet;

static double asw_wrap(double x) { return x-floor(x+.5); }
static int asw_key_order(const void *x, const void *y)
{ const double *a = x, *b = y; return a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : (a[1] > b[1])-(a[1] < b[1]); }

/* 1 with the limits, 0 when the switch is off, -1 when it cannot be read */
static int asw_limits(const char *env, AswLimits *l)
{
    l->bend = l->area = 0; l->length = ASM_WINDOW_LENGTH_VOX;
    if (!env || !*env || !strcmp(env, "0")) return 0;
    char *end = NULL; const char *at = env; int okay = 0;
    l->bend = strtod(at, &end);
    if (end != at && *end == ',') {
        at = end+1; l->area = strtod(at, &end); okay = end != at;
        if (okay && *end == ',') { at = end+1; l->length = strtod(at, &end); okay = end != at; }
        okay = okay && !*end && l->bend > 0 && l->bend <= 180 && l->area > 0 && isfinite(l->area) && l->length > 0 && isfinite(l->length);
    }
    if (!okay) fprintf(stderr, "[sheet windows] VESUVIUS_RIBBON_WINDOWS=%s is not \"bend degrees,area vox^2[,length vox]\"\n", env);
    return okay ? 1 : -1;
}

static void asw_open(Arena_T arena, AswSheet *s, size_t n, size_t ne)
{
    memset(s, 0, sizeof *s); s->n = n; s->windows = 1;
    s->chart = ARENA_CALLOC(arena, n, sizeof *s->chart); s->edge = ARENA_CALLOC(arena, ne+1, sizeof *s->edge);
    s->theta = ARENA_CALLOC(arena, n, sizeof(double)); s->radius = ARENA_CALLOC(arena, n, sizeof(double)); s->axial = ARENA_CALLOC(arena, n, sizeof(double));
    s->area = ARENA_CALLOC(arena, n, sizeof(double)); s->grad = ARENA_CALLOC(arena, 2*n, sizeof(double)); s->turn = ARENA_CALLOC(arena, n, sizeof(double));
    s->window = ARENA_CALLOC(arena, n, sizeof(int32_t)); s->part = ARENA_CALLOC(arena, n, sizeof(int32_t)); s->price = ARENA_CALLOC(arena, ne+1, sizeof(double)); s->parts = 1;
}

static void asw_measure(const AsmRun *run, const AsmAxis *axis, AswSheet *s)
{
    long n = (long)s->n, k = 0;
#pragma omp parallel for schedule(dynamic, 64) num_threads(alf_threads()) if(s->n >= 256)
    for (k = 0; k < n; k++) {
        const AsmChart *c = run->charts+s->chart[k]; double frame[3], dir[3], foot[3], g[2] = {0, 0};
        AsmAxis_frame(axis, c->centroid, frame); AsmAxis_project(axis, c->centroid, NULL, NULL, dir, foot);
        s->theta[k] = atan2(frame[2], frame[1])/ASW_TAU; s->radius[k] = hypot(frame[1], frame[2]); s->axial[k] = frame[0];
        s->area[k] = c->area3d > 0 && isfinite(c->area3d) ? c->area3d : 0;
        for (size_t f = 0; f < c->nf; f++) {
            const int32_t *t = c->faces+3*f; double p[3][2], h[3] = {0, 0, 0};
            for (int q = 0; q < 3; q++) {
                AsmChart_point(c, (size_t)t[q], p[q]);
                for (int d = 0; d < 3; d++) h[q] += dir[d]*(double)c->xyz[3*(size_t)t[q]+(size_t)d];
            }
            double u = p[1][0]-p[0][0], v = p[1][1]-p[0][1], a = p[2][0]-p[0][0], b = p[2][1]-p[0][1], det = u*b-v*a;
            double dh = h[1]-h[0], eh = h[2]-h[0], sign = det > 0 ? 1 : -1;
            if (fabs(det) > 1e-20) { g[0] += .5*sign*(dh*b-eh*v); g[1] += .5*sign*(eh*u-dh*a); }
        }
        s->grad[2*k] = isfinite(g[0]) ? g[0] : 0; s->grad[2*k+1] = isfinite(g[1]) ? g[1] : 0;
    }
}

/* The place of every member along the sheet, in turns (s->turn): over the joins, the squared misfit against the step in angle across each,
 * weighted by the join's length, is as small as can be; member 0 is held at 0.  s->worst = the largest misfit left.  0, or -1. */
static int asw_phase(Arena_T arena, AswSheet *s)
{
    size_t n = s->n, ne = s->ne; double *w = s->turn; s->worst = 0;
    if (!n || n > (size_t)INT32_MAX || ne > (size_t)INT32_MAX-n) return -1;
    if (n == 1) { w[0] = 0; return 0; }
    Arena_Mark mark = Arena_save(arena); int rc = -1, nt = (int)n;
    int *row = ARENA_ALLOC(arena, (n+ne)*sizeof *row), *col = ARENA_ALLOC(arena, (n+ne)*sizeof *col);
    double *val = ARENA_CALLOC(arena, n+ne, sizeof *val), *b = ARENA_CALLOC(arena, n, sizeof *b);
    for (size_t k = 0; k < n; k++) { row[k] = col[k] = (int)k; w[k] = 0; }
    for (size_t e = 0; e < ne; e++) {
        int32_t x = s->edge[e].a, y = s->edge[e].b; double k = fmax(1, s->edge[e].length), d = asw_wrap(s->theta[y]-s->theta[x]);
        if (x == y) continue;
        val[x] += k; val[y] += k; b[y] += k*d; b[x] -= k*d;
        row[nt] = x > y ? x : y; col[nt] = x > y ? y : x; val[nt++] = -k;
    }
    for (size_t k = 0; k < n; k++) val[k] = (k ? 1 : 2)*val[k]*(1+1e-12)+(val[k] > 0 ? 0 : 1);
    if (!Sparse_solve_sym((int)n, nt, row, col, val, b, w, SPARSE_SPD)) {
        rc = 0;
        for (size_t k = 0; k < n && !rc; k++) if (!isfinite(w[k])) rc = -1;
        for (size_t e = 0; e < ne && !rc; e++) {
            const AswEdge *j = s->edge+e; s->worst = fmax(s->worst, fabs(w[j->b]-w[j->a]-asw_wrap(s->theta[j->b]-s->theta[j->a])));
        }
    }
    Arena_restore(arena, mark); return rc;
}

/* > 0 when the angle grows outward along this sheet, < 0 when inward, 0 when the sheet is too short to tell: the radius regressed on the
 * place along the sheet and the height, the answer weighted by the sheet's size and turns */
static double asw_outward(const AswSheet *s)
{
    const double *w = s->turn; double m = 0, q = 0, z = 0, r = 0, qq = 0, zz = 0, qz = 0, qr = 0, zr = 0, lo = INFINITY, hi = -INFINITY;
    for (size_t k = 0; k < s->n; k++) {
        double a = s->area[k]; lo = fmin(lo, w[k]); hi = fmax(hi, w[k]);
        m += a; q += a*w[k]; z += a*s->axial[k]; r += a*s->radius[k];
    }
    if (!(m > 0) || !(hi-lo >= ASM_WINDOW_SENSE_TURNS)) return 0;
    q /= m; z /= m; r /= m;
    for (size_t k = 0; k < s->n; k++) {
        double a = s->area[k], dq = w[k]-q, dz = s->axial[k]-z, dr = s->radius[k]-r;
        qq += a*dq*dq; zz += a*dz*dz; qz += a*dq*dz; qr += a*dq*dr; zr += a*dz*dr;
    }
    double det = qq*zz-qz*qz, slope = det > 1e-9*qq*zz ? (qr*zz-zr*qz)/det : qq > 0 ? qr/qq : 0;
    return slope > 0 ? m*(hi-lo) : slope < 0 ? -m*(hi-lo) : 0;
}

/* The sheet from its outer end inward, in steps of 1/ASM_WINDOW_BINS turn: area, length and radius of a step and the direction, in degrees,
 * in which the height grows there */
typedef struct AswBins { size_t n; double lo, *area, *length, *radius, *way; } AswBins;

static void asw_bins(Arena_T arena, const AswSheet *s, AswBins *b)
{
    double lo = INFINITY, hi = -INFINITY;
    for (size_t k = 0; k < s->n; k++) { lo = fmin(lo, -s->turn[k]); hi = fmax(hi, -s->turn[k]); }
    b->lo = lo; b->n = (size_t)floor((hi-lo)*ASM_WINDOW_BINS)+1;
    b->area = ARENA_CALLOC(arena, b->n, sizeof *b->area); b->length = ARENA_CALLOC(arena, b->n, sizeof *b->length);
    b->radius = ARENA_CALLOC(arena, b->n, sizeof *b->radius); b->way = ARENA_CALLOC(arena, b->n, sizeof *b->way);
    double *g = ARENA_CALLOC(arena, 2*b->n, sizeof *g), last_r = 0, last_way = 0; int seen = 0;
    for (size_t k = 0; k < s->n; k++) {
        size_t i = (size_t)floor((-s->turn[k]-lo)*ASM_WINDOW_BINS); if (i >= b->n) i = b->n-1;
        b->area[i] += s->area[k]; b->radius[i] += s->area[k]*s->radius[k]; g[2*i] += s->grad[2*k]; g[2*i+1] += s->grad[2*k+1];
    }
    for (size_t i = 0; i < b->n; i++) if (b->area[i] > 0) { last_r = b->radius[i]/b->area[i]; break; }
    for (size_t i = 0; i < b->n; i++) {
        if (b->area[i] > 0) last_r = b->radius[i]/b->area[i];
        b->radius[i] = last_r; b->length[i] = ASW_TAU*last_r/ASM_WINDOW_BINS;
        double u = 0, v = 0;
        for (size_t j = i > ASM_WINDOW_SMOOTH ? i-ASM_WINDOW_SMOOTH : 0; j < b->n && j <= i+ASM_WINDOW_SMOOTH; j++) { u += g[2*j]; v += g[2*j+1]; }
        if (u*u+v*v > 0) {
            double way = atan2(v, u)*360/ASW_TAU;
            last_way = seen ? last_way+360*asw_wrap((way-last_way)/360) : way;
            if (!seen) for (size_t j = 0; j < i; j++) b->way[j] = way;
            seen = 1;
        }
        b->way[i] = last_way;
    }
}

static double asw_spread(const AswBins *b, size_t from, size_t to)      /* how far the direction turns over the steps from .. to-1 */
{
    double lo = INFINITY, hi = -INFINITY;
    for (size_t i = from; i < to; i++) if (b->area[i] > 0) { lo = fmin(lo, b->way[i]); hi = fmax(hi, b->way[i]); }
    return hi > lo ? hi-lo : 0;
}

/* cut[k] = the first step of window k+1.  The fewest windows within the limits and, among those, the smallest sum of squared loads (the
 * largest of area, length and bend against its limit); a single step may pass a limit.  Returns the number of cuts. */
static size_t asw_divide(Arena_T arena, const AswBins *b, const AswLimits *l, size_t *cut)
{
    size_t n = b->n, made = 0; Arena_Mark mark = Arena_save(arena);
    size_t *count = ARENA_CALLOC(arena, n+1, sizeof *count), *from = ARENA_CALLOC(arena, n+1, sizeof *from);
    double *sum = ARENA_CALLOC(arena, n+1, sizeof *sum);
    for (size_t j = 1; j <= n; j++) {
        double area = 0, length = 0, lo = INFINITY, hi = -INFINITY; count[j] = SIZE_MAX;
        for (size_t i = j; i-- > 0;) {
            area += b->area[i]; length += b->length[i];
            if (b->area[i] > 0) { lo = fmin(lo, b->way[i]); hi = fmax(hi, b->way[i]); }
            double load = fmax(area/l->area, fmax(length/l->length, hi > lo ? (hi-lo)/l->bend : 0));
            if (load > 1 && i+1 < j) break;
            size_t c = count[i]+1; double v = sum[i]+load*load;
            if (c < count[j] || (c == count[j] && v < sum[j])) { count[j] = c; sum[j] = v; from[j] = i; }
        }
    }
    for (size_t j = n; from[j] > 0; j = from[j]) made++;
    { size_t k = made; for (size_t j = n; from[j] > 0; j = from[j]) cut[--k] = from[j]; }
    Arena_restore(arena, mark); return made;
}

static int asw_rim_order(const void *x, const void *y)
{
    const AswRim *a = x, *b = y;
    return a->hole != b->hole ? (a->hole > b->hole)-(a->hole < b->hole) : (a->member > b->member)-(a->member < b->member);
}

/* The holes the sheet encloses near one cut, appended to *all: the strip's charts drawn on cells of ASM_WINDOW_CELL_VOX, upright; the empty
 * cells that no way of empty cells leads out of.  Their rims by hole and member.  0, or -1. */
static int asw_holes(Arena_T arena, const AsmRun *run, const AswSheet *s, const size_t *strip, size_t n_strip, const double up[2], size_t cut, AswHoles *all)
{
    double box[4] = {INFINITY, -INFINITY, INFINITY, -INFINITY}, h = ASM_WINDOW_CELL_VOX; size_t first_rim = all->n_rim;
    for (size_t m = 0; m < n_strip; m++) {
        const AsmChart *c = run->charts+s->chart[strip[m]];
        for (size_t v = 0; v < c->nv; v++) {
            double p[2]; AsmChart_point(c, v, p); double x = p[0]*up[1]-p[1]*up[0], y = p[0]*up[0]+p[1]*up[1];
            box[0] = fmin(box[0], x); box[1] = fmax(box[1], x); box[2] = fmin(box[2], y); box[3] = fmax(box[3], y);
        }
    }
    if (!(box[1] >= box[0]) || !isfinite(box[1]-box[0]) || !isfinite(box[3]-box[2])) return 0;
    while (((box[1]-box[0])/h+5)*((box[3]-box[2])/h+5) > 5e7) h *= 2;                 /* a coarser drawing before too large a one */
    size_t W = (size_t)ceil((box[1]-box[0])/h)+4, H = (size_t)ceil((box[3]-box[2])/h)+4, top = 0;
    double x0 = box[0]-2*h, y0 = box[2]-2*h;
    int32_t *cell = ARENA_CALLOC(arena, W*H, sizeof *cell); uint32_t *stack = ARENA_ALLOC(arena, W*H*sizeof *stack);
    for (size_t m = 0; m < n_strip; m++) {
        const AsmChart *c = run->charts+s->chart[strip[m]]; int32_t mark = (int32_t)strip[m]+1;
        for (size_t f = 0; f < c->nf; f++) {
            double q[3][2];
            for (int k = 0; k < 3; k++) {
                double p[2]; AsmChart_point(c, (size_t)c->faces[3*f+(size_t)k], p);
                q[k][0] = (p[0]*up[1]-p[1]*up[0]-x0)/h; q[k][1] = (p[0]*up[0]+p[1]*up[1]-y0)/h;
                size_t at = (size_t)floor(q[k][1])*W+(size_t)floor(q[k][0]); if (!cell[at]) cell[at] = mark;
            }
            double det = (q[1][0]-q[0][0])*(q[2][1]-q[0][1])-(q[2][0]-q[0][0])*(q[1][1]-q[0][1]); if (!(fabs(det) > 1e-12)) continue;
            long i0 = (long)ceil(fmin(q[0][0], fmin(q[1][0], q[2][0]))-.5), i1 = (long)floor(fmax(q[0][0], fmax(q[1][0], q[2][0]))-.5);
            long j0 = (long)ceil(fmin(q[0][1], fmin(q[1][1], q[2][1]))-.5), j1 = (long)floor(fmax(q[0][1], fmax(q[1][1], q[2][1]))-.5);
            for (long j = j0; j <= j1; j++) for (long i = i0; i <= i1; i++) {
                double x = (double)i+.5-q[0][0], y = (double)j+.5-q[0][1];
                double a = (x*(q[2][1]-q[0][1])-(q[2][0]-q[0][0])*y)/det, b = ((q[1][0]-q[0][0])*y-x*(q[1][1]-q[0][1]))/det;
                if (a < -1e-9 || b < -1e-9 || a+b > 1+1e-9) continue;
                size_t at = (size_t)j*W+(size_t)i; if (!cell[at]) cell[at] = mark;
            }
        }
    }
    /* the flood from outside first: the drawing has an empty border of two cells all round */
    size_t seed = 0, hole = SIZE_MAX; cell[0] = -1; stack[top++] = 0;
    for (;;) {
        double count = 0, mx = 0, my = 0; size_t rim = 0;
        while (top) {
            size_t k = stack[--top], i = k%W, j = k/W, near4[4] = {i ? k-1 : SIZE_MAX, i+1 < W ? k+1 : SIZE_MAX, j ? k-W : SIZE_MAX, j+1 < H ? k+W : SIZE_MAX};
            count++; mx += (double)i+.5; my += (double)j+.5;
            for (int q = 0; q < 4; q++) {
                size_t o = near4[q]; if (o == SIZE_MAX) continue;
                if (!cell[o]) { cell[o] = -1; stack[top++] = (uint32_t)o; continue; }
                if (cell[o] < 0 || hole == SIZE_MAX) continue;
                if (all->n_rim == all->cap_rim) {
                    size_t more = all->cap_rim ? 2*all->cap_rim : 4096; AswRim *r = realloc(all->rim, more*sizeof *r); if (!r) return -1;
                    all->rim = r; all->cap_rim = more;
                }
                AswRim *r = all->rim+all->n_rim++; r->hole = hole; r->member = cell[o]-1; rim++;
            }
        }
        if (hole != SIZE_MAX) {
            AswHole *a = all->hole+hole; double x = x0+h*mx/count, y = y0+h*my/count;
            a->cut = cut; a->area = count*h*h; a->rim = (double)rim*h; a->near_cut = a->crossed = 0; a->p[0] = x*up[1]+y*up[0]; a->p[1] = y*up[1]-x*up[0];
        }
        while (seed < W*H && cell[seed]) seed++;
        if (seed == W*H) break;
        if (all->n == all->cap) {
            size_t more = all->cap ? 2*all->cap : 256; AswHole *a = realloc(all->hole, more*sizeof *a); if (!a) return -1;
            all->hole = a; all->cap = more;
        }
        hole = all->n++; cell[seed] = -1; stack[top++] = (uint32_t)seed;
    }
    if (all->n_rim > first_rim) qsort(all->rim+first_rim, all->n_rim-first_rim, sizeof *all->rim, asw_rim_order);
    return 0;
}

static size_t asw_lower(const double *q, const size_t *order, size_t n, double x)      /* the first of order (by q) at or past x */
{
    size_t lo = 0, hi = n;
    while (lo < hi) { size_t mid = lo+(hi-lo)/2; if (q[order[mid]] < x) lo = mid+1; else hi = mid; }
    return lo;
}

/* One cut line at `at` (turns, from the outer end).  The members within half of it are free; side[m] = -1 when m stays before the cut, +1
 * after it, 0 for a member that was not free. */
static int asw_line(Arena_T arena, const AsmRun *run, AswSheet *s, const double *q, const size_t *order, double at, double half,
                    double margin, const double up[2], size_t cut, double hole_weight, int32_t *id, int8_t *side)
{
    Arena_Mark mark = Arena_save(arena); int rc = -1; AswHoles *all = &s->holes; size_t first = all->n, first_rim = all->n_rim; const double scale = 64;
    size_t lo = asw_lower(q, order, s->n, at-half), hi = asw_lower(q, order, s->n, at+half);
    size_t lo2 = asw_lower(q, order, s->n, at-half-margin), hi2 = asw_lower(q, order, s->n, at+half+margin), nf = hi-lo;
    if (!nf) return 0;
    for (size_t m = lo; m < hi; m++) id[order[m]] = (int32_t)(m-lo);
    if (asw_holes(arena, run, s, order+lo2, hi2-lo2, up, cut, all) || nf+all->n-first > (size_t)INT32_MAX) goto done;
    Maxflow_T mf = Maxflow_new(arena, (int32_t)(nf+all->n-first), 8*(nf+all->n-first));
    for (size_t e = 0; e < s->ne; e++) {
        int32_t a = s->edge[e].a, b = s->edge[e].b; if (a == b || (id[a] < 0 && id[b] < 0)) continue;
        int64_t cap = llround(scale*fmax(1, s->edge[e].length));
        if (id[a] >= 0 && id[b] >= 0) { Maxflow_add_edge(mf, id[a], id[b], cap, cap); continue; }
        int32_t f = id[a] >= 0 ? id[a] : id[b], o = id[a] >= 0 ? b : a; int before = q[o] < at;
        Maxflow_add_terminal(mf, f, before ? cap : 0, before ? 0 : cap);
    }
    for (size_t m = lo; m < hi; m++) {
        size_t k = order[m]; int before = q[k] < at; int64_t cap = llround(scale*ASM_WINDOW_STRAIGHT*sqrt(s->area[k])*fabs(q[k]-at)/half);
        if (cap > 0) Maxflow_add_terminal(mf, id[k], before ? cap : 0, before ? 0 : cap);
    }
    for (size_t r = first_rim; r < all->n_rim;) {
        size_t end = r; int32_t f = (int32_t)(nf+all->rim[r].hole-first), o = all->rim[r].member; const AswHole *h = all->hole+all->rim[r].hole; double wide = h->area/h->rim;
        while (end < all->n_rim && all->rim[end].hole == all->rim[r].hole && all->rim[end].member == o) end++;
        int64_t cap = llround(scale*hole_weight*wide/(wide+ASM_WINDOW_HOLE_WIDE_VOX)*ASM_WINDOW_CELL_VOX*(double)(end-r));
        if (id[o] >= 0) all->hole[all->rim[r].hole].near_cut = 1;
        if (cap > 0 && id[o] >= 0) Maxflow_add_edge(mf, f, id[o], cap, cap);
        else if (cap > 0) Maxflow_add_terminal(mf, f, q[o] < at ? cap : 0, q[o] < at ? 0 : cap);
        r = end;
    }
    (void)Maxflow_solve(mf);
    for (size_t m = lo; m < hi; m++) side[order[m]] = Maxflow_in_source_side(mf, id[order[m]]) ? -1 : 1;
    rc = 0;
done:
    for (size_t m = lo; m < hi; m++) id[order[m]] = -1;
    Arena_restore(arena, mark); return rc;
}

/* how much of the limits a stretch of the sheet takes: the largest of its area, its length and its bend against their limit */
static double asw_load(const AswBins *b, const AswLimits *l, double area, size_t from, size_t to)
{
    double length = 0; for (size_t i = from; i < to; i++) length += b->length[i];
    return fmax(area/l->area, fmax(length/l->length, asw_spread(b, from, to)/l->bend));
}

/* Every window becomes one part of the sheet that joins in force hold together.  A part that hangs on its window only through another window goes to
 * the neighbour it shares the longest joins with, or becomes a window of its own when that costs less, by asw_divide's measure: a window costs one,
 * a load its square; what the part adds to the neighbour's load counts by its area against the part that stays.  first[w] .. last[w]-1: the steps of window w; first, last and after have room for s->windows+s->n of them; after[w] of a new
 * window: the one it was part of.  Returns the parts nothing in force ties to the rest of the sheet (0 where the assembly joined the sheet). */
static size_t asw_gather(Arena_T arena, AswSheet *s, const AswBins *b, const AswLimits *l, size_t *first, size_t *last, size_t *after)
{
    Arena_Mark mark = Arena_save(arena); size_t n = s->n, room = s->windows+n, left = 0;
    size_t *root = ARENA_ALLOC(arena, n*sizeof *root), *best = ARENA_ALLOC(arena, n*sizeof *best), *lo = ARENA_ALLOC(arena, n*sizeof *lo), *hi = ARENA_ALLOC(arena, n*sizeof *hi), *main_of = ARENA_ALLOC(arena, room*sizeof *main_of);
    double *size = ARENA_ALLOC(arena, n*sizeof *size), *share = ARENA_ALLOC(arena, n*sizeof *share), *tie = ARENA_ALLOC(arena, n*sizeof *tie), *held = ARENA_ALLOC(arena, room*sizeof *held);
    for (size_t pass = 0, moved = 1; moved && pass < n; pass++) {
        size_t loose = 0; moved = 0;
        for (size_t k = 0; k < n; k++) { root[k] = k; size[k] = 0; best[k] = lo[k] = SIZE_MAX; hi[k] = 0; share[k] = 0; }
        for (size_t e = 0; e < s->ne; e++) if (!s->edge[e].fits && s->window[s->edge[e].a] == s->window[s->edge[e].b]) {
            size_t x = apr_root(root, (size_t)s->edge[e].a), y = apr_root(root, (size_t)s->edge[e].b); if (x != y) root[x > y ? x : y] = x < y ? x : y;
        }
        for (size_t k = 0; k < n; k++) {
            size_t q = root[k] = apr_root(root, k), step = (size_t)floor(fmax(0, (-s->turn[k]-b->lo)*ASM_WINDOW_BINS)); if (step >= b->n) step = b->n-1;
            size[q] += s->area[k]+1e-9; if (step < lo[q]) lo[q] = step;
            if (step+1 > hi[q]) hi[q] = step+1;
        }
        for (size_t w = 0; w < s->windows; w++) { main_of[w] = SIZE_MAX; held[w] = 0; }
        for (size_t k = 0; k < n; k++) if (root[k] == k) {
            size_t w = (size_t)s->window[k]; loose += main_of[w] != SIZE_MAX; if (main_of[w] == SIZE_MAX || size[k] > size[main_of[w]]) { main_of[w] = k; held[w] = size[k]; }
        }
        for (size_t w = 0; loose && w < s->windows; w++) {       /* the loose parts' joins with the main part of window w */
            if (main_of[w] == SIZE_MAX) continue;
            for (size_t k = 0; k < n; k++) tie[k] = 0;
            for (size_t e = 0; e < s->ne; e++) {
                size_t x = root[s->edge[e].a], y = root[s->edge[e].b]; if (x == y || s->edge[e].fits) continue;
                if (x == main_of[w] && main_of[s->window[y]] != y) tie[y] += fmax(1, s->edge[e].length);
                if (y == main_of[w] && main_of[s->window[x]] != x) tie[x] += fmax(1, s->edge[e].length);
            }
            for (size_t k = 0; k < n; k++) if (tie[k] > share[k]) { share[k] = tie[k]; best[k] = w; }
        }
        for (size_t k = 0; loose && k < n; k++) if (root[k] == k && best[k] != SIZE_MAX) {
            size_t w = best[k], from = first[w] < lo[k] ? first[w] : lo[k], to = last[w] > hi[k] ? last[w] : hi[k]; moved++;
            double now = asw_load(b, l, held[w], first[w], last[w]), both = asw_load(b, l, held[w]+size[k], from, to), own = asw_load(b, l, size[k], lo[k], hi[k]);
            if ((both*both-now*now)*(size[k]/size[main_of[s->window[k]]]) > 1+own*own) { w = s->windows++; after[w] = (size_t)s->window[k]; held[w] = 0; from = lo[k]; to = hi[k]; }
            held[w] += size[k]; first[w] = from; last[w] = to; best[k] = w;
        }
        for (size_t k = 0; moved && k < n; k++) if (best[root[k]] != SIZE_MAX) s->window[k] = (int32_t)best[root[k]];
        left = loose-moved;
    }
    Arena_restore(arena, mark); return left;
}

/* The windows' numbers without gaps: a window without a chart gives its steps to the one before it (the first ones to the next), a window split off
 * from another (from number `old` on) comes right after it.  Returns the windows left; first and last follow. */
static size_t asw_number(Arena_T arena, AswSheet *s, size_t old, size_t *first, size_t *last, const size_t *after)
{
    size_t all = s->windows, kept = 0, begin = SIZE_MAX, *count = ARENA_CALLOC(arena, all, sizeof *count), *from = ARENA_ALLOC(arena, all*sizeof *from), *to = ARENA_ALLOC(arena, all*sizeof *to);
    int32_t *number = ARENA_CALLOC(arena, all, sizeof *number); for (size_t k = 0; k < s->n; k++) count[s->window[k]]++;
    for (size_t w = 0; w < old; w++) {
        if (count[w]) { from[kept] = begin < first[w] ? begin : first[w]; to[kept] = last[w]; number[w] = (int32_t)kept++; begin = SIZE_MAX; }
        else if (kept) to[kept-1] = to[kept-1] > last[w] ? to[kept-1] : last[w];
        else if (begin == SIZE_MAX) begin = first[w];
        for (size_t x = old; x < all; x++) if (after[x] == w) { from[kept] = first[x]; to[kept] = last[x]; number[x] = (int32_t)kept++; }
    }
    for (size_t w = 0; w < kept; w++) { first[w] = from[w]; last[w] = to[w]; }
    for (size_t k = 0; k < s->n; k++) s->window[k] = number[s->window[k]];
    s->windows = kept; return kept;
}

static void asw_rows(Arena_T arena, const AsmRun *run, AswSheet *s, const AswBins *b, const size_t *first, const size_t *last)      /* what every window holds */
{
    s->row = ARENA_CALLOC(arena, s->windows, sizeof *s->row);
    for (size_t w = 0; w < s->windows; w++) {
        AswWindow *r = s->row+w; r->turn_lo = INFINITY; r->turn_hi = -INFINITY; r->bend = asw_spread(b, first[w], last[w]); for (size_t i = first[w]; i < last[w]; i++) r->length += b->length[i];
    }
    for (size_t k = 0; k < s->n; k++) {
        AswWindow *r = s->row+s->window[k]; r->charts++; r->faces += run->charts[s->chart[k]].nf; r->area += s->area[k];
        r->turn_lo = fmin(r->turn_lo, s->turn[k]); r->turn_hi = fmax(r->turn_hi, s->turn[k]);
    }
}

/* A sheet whose members' places are known: its windows (s->windows = 1: it stays whole).  0, or -1. */
static int asw_sheet(Arena_T arena, const AsmRun *run, AswSheet *s, const AswLimits *l, double hole_weight)
{
    AswBins b; asw_bins(arena, s, &b); size_t n = s->n, *cut = ARENA_ALLOC(arena, (b.n+1)*sizeof *cut), cuts = asw_divide(arena, &b, l, cut);
    s->turns = (double)b.n/ASM_WINDOW_BINS; s->bend = asw_spread(&b, 0, b.n); s->windows = cuts+1; memset(s->window, 0, n*sizeof *s->window);
    size_t *first = ARENA_CALLOC(arena, cuts+1+n, sizeof *first), *last = ARENA_CALLOC(arena, cuts+1+n, sizeof *last), *part_of = ARENA_CALLOC(arena, cuts+1+n, sizeof *part_of);
    for (size_t w = 0; w <= cuts; w++) { first[w] = w ? cut[w-1] : 0; last[w] = w < cuts ? cut[w] : b.n; }
    if (!cuts) { asw_rows(arena, run, s, &b, first, last); return 0; }
    double *q = ARENA_ALLOC(arena, n*sizeof *q), *key = ARENA_ALLOC(arena, 2*n*sizeof *key); size_t *order = ARENA_ALLOC(arena, n*sizeof *order);
    int8_t *side = ARENA_ALLOC(arena, n); int32_t *id = ARENA_ALLOC(arena, n*sizeof *id);
    for (size_t k = 0; k < n; k++) { q[k] = key[2*k] = -s->turn[k]; key[2*k+1] = (double)k; id[k] = -1; }
    qsort(key, n, 2*sizeof *key, asw_key_order);
    for (size_t k = 0; k < n; k++) order[k] = (size_t)key[2*k+1];
    for (size_t c = 0; c < cuts; c++) {
        size_t i = cut[c], before = i-(c ? cut[c-1] : 0), after = (c+1 < cuts ? cut[c+1] : b.n)-i;
        double at = b.lo+(double)i/ASM_WINDOW_BINS, vox = 1/(ASW_TAU*fmax(b.radius[i], 1)), way = b.way[i]*ASW_TAU/360, up[2] = {cos(way), sin(way)};
        double half = fmin(ASM_WINDOW_BAND_VOX*vox, ASM_WINDOW_BAND_SHARE*(double)(before < after ? before : after)/ASM_WINDOW_BINS);
        memset(side, 0, n);
        if (asw_line(arena, run, s, q, order, at, half, ASM_WINDOW_MARGIN_VOX*vox, up, c, hole_weight, id, side)) return -1;
        for (size_t k = 0; k < n; k++) s->window[k] += side[k] ? side[k] > 0 : q[k] >= at;
    }
    s->loose = asw_gather(arena, s, &b, l, first, last, part_of);
    (void)asw_number(arena, s, cuts+1, first, last, part_of); asw_rows(arena, run, s, &b, first, last);
    for (size_t r = 1; r < s->holes.n_rim; r++) {
        const AswRim *a = s->holes.rim+r-1, *c = a+1; if (a->hole == c->hole && s->window[a->member] != s->window[c->member]) s->holes.hole[c->hole].crossed = 1;
    }
    return 0;
}

static FILE *asw_table(const char *dir, const char *name)
{ char path[2048]; int n = snprintf(path, sizeof path, "%s/%s", dir, name); return n > 0 && (size_t)n < sizeof path ? fopen(path, "wb") : NULL; }

/* ---- the parts of a sheet its joins hold together (VESUVIUS_RIBBON_PARTS) ---- */

typedef struct AswPartKey { double place; size_t root; } AswPartKey;
static int asw_part_order(const void *x, const void *y)
{ const AswPartKey *a = x, *b = y; return a->place < b->place ? -1 : a->place > b->place ? 1 : (a->root > b->root)-(a->root < b->root); }

/* how many turns the two sides of a join lie apart beyond what the join says; way = -1 when s->turn was turned round (asw_outward) */
static int32_t asw_off(const AswSheet *s, const AswEdge *e, double way) { return (int32_t)llround(way*(s->turn[e->b]-s->turn[e->a])-asw_wrap(s->theta[e->b]-s->theta[e->a])); }

/* s->part[] and s->parts: every part one connected piece of the sheet, numbered from the outer end inward; the places of its members then fit the
 * joins that hold it together (a kept join that does not fit can still lie inside a part, when its two sides hang together another way round).
 * 0, or -1. */
static int asw_parts(Arena_T arena, AswSheet *s, double way)
{
    size_t n = s->n, ne = s->ne, m = ne+s->no; s->parts = 1; memset(s->part, 0, n*sizeof *s->part); if (!s->open || (!s->no && !(s->worst > 1e-6))) return 0;
    if (n > (size_t)INT32_MAX || m > (size_t)INT32_MAX/2) return -1;
    Arena_Mark mark = Arena_save(arena); L1SyncStats st; int rc = -1;
    int32_t *a = ARENA_ALLOC(arena, m*sizeof *a), *b = ARENA_ALLOC(arena, m*sizeof *b), *want = ARENA_ALLOC(arena, m*sizeof *want), *x = ARENA_ALLOC(arena, n*sizeof *x); double *w = ARENA_ALLOC(arena, m*sizeof *w);
    for (size_t e = 0; e < m; e++) {                                       /* x[]: how many whole turns to add to every member's angle; a join asks for the smaller step around the axis */
        const AswEdge *j = e < ne ? s->edge+e : s->open+(e-ne); double d = s->theta[j->b]-s->theta[j->a];
        a[e] = j->a; b[e] = j->b; want[e] = (int32_t)llround(asw_wrap(d)-d); w[e] = e < ne ? fmax(s->price[e], ASM_WINDOW_LEAST_PRICE) : j->length;
    }
    if (!L1Sync_solve_large((int32_t)n, (int32_t)m, a, b, want, w, w, ASW_PRICE_UNITS, -1, x, &st, NULL)) {
        size_t *root = ARENA_ALLOC(arena, n*sizeof *root), *number = ARENA_ALLOC(arena, n*sizeof *number), parts = 0; double *area = ARENA_CALLOC(arena, n, sizeof *area), *place = ARENA_CALLOC(arena, n, sizeof *place), *shift = ARENA_CALLOC(arena, n, sizeof *shift);
        for (size_t k = 0; k < n; k++) root[k] = k;
        for (size_t e = 0; e < ne; e++) if (x[b[e]]-x[a[e]] == want[e]) { size_t u = apr_root(root, (size_t)a[e]), v = apr_root(root, (size_t)b[e]); if (u != v) root[u > v ? u : v] = u < v ? u : v; }
        for (size_t k = 0; k < n; k++) {
            double size = s->area[k]+1e-9; root[k] = apr_root(root, k); parts += root[k] == k; area[root[k]] += size; shift[root[k]] += size*(s->turn[k]-way*(s->theta[k]+x[k]));
        }
        const double at = shift[root[0]]/area[root[0]];                      /* every part stays where it lies, to the nearest whole turn from the first member's */
        for (size_t k = 0; k < n; k++) { s->turn[k] = way*(s->theta[k]+x[k])+at+(double)llround(shift[root[k]]/area[root[k]]-at); place[root[k]] -= (s->area[k]+1e-9)*s->turn[k]; }
        AswPartKey *key = ARENA_ALLOC(arena, parts*sizeof *key); size_t i = 0;
        for (size_t k = 0; k < n; k++) if (root[k] == k) { key[i].place = place[k]/area[k]; key[i++].root = k; }
        qsort(key, parts, sizeof *key, asw_part_order); for (i = 0; i < parts; i++) number[key[i].root] = i;
        for (size_t k = 0; k < n; k++) s->part[k] = (int32_t)number[root[k]];
        s->parts = parts; rc = 0;
    }
    Arena_restore(arena, mark); return rc;
}

/* A sheet in parts: each part cut into windows as a sheet of its own, the windows numbered part by part.  0, or -1. */
static int asw_apart(Arena_T arena, const AsmRun *run, AswSheet *s, const AswLimits *l, double hole_weight)
{
    size_t np = s->parts, n = s->n, cuts = 0; AswBins whole; asw_bins(arena, s, &whole); s->turns = (double)whole.n/ASM_WINDOW_BINS; s->bend = asw_spread(&whole, 0, whole.n); int rc = 0;
    AswSheet *sub = ARENA_CALLOC(arena, np, sizeof *sub); size_t *count = ARENA_CALLOC(arena, np, sizeof *count), *edges = ARENA_CALLOC(arena, np, sizeof *edges), *at = ARENA_ALLOC(arena, n*sizeof *at);
    for (size_t k = 0; k < n; k++) at[k] = count[s->part[k]]++;
    for (size_t e = 0; e < s->ne; e++) if (s->part[s->edge[e].a] == s->part[s->edge[e].b]) edges[s->part[s->edge[e].a]]++;
    for (size_t p = 0; p < np; p++) asw_open(arena, sub+p, count[p], edges[p]);
    for (size_t k = 0; k < n; k++) {
        AswSheet *q = sub+s->part[k]; size_t i = at[k]; q->chart[i] = s->chart[k]; q->theta[i] = s->theta[k]; q->radius[i] = s->radius[k]; q->axial[i] = s->axial[k]; q->area[i] = s->area[k];
        q->grad[2*i] = s->grad[2*k]; q->grad[2*i+1] = s->grad[2*k+1]; q->turn[i] = s->turn[k];
    }
    for (size_t e = 0; e < s->ne; e++) if (s->part[s->edge[e].a] == s->part[s->edge[e].b]) {
        AswSheet *q = sub+s->part[s->edge[e].a]; AswEdge *j = q->edge+q->ne++; j->a = (int32_t)at[s->edge[e].a]; j->b = (int32_t)at[s->edge[e].b]; j->length = s->edge[e].length; j->fits = s->edge[e].fits;
    }
    s->windows = 0;
    for (size_t p = 0; p < np && !rc; p++) { rc = asw_sheet(arena, run, sub+p, l, hole_weight); s->windows += sub[p].windows; s->loose += sub[p].loose; }
    if (!rc) s->row = ARENA_CALLOC(arena, s->windows, sizeof *s->row);
    for (size_t p = 0, first = 0; p < np; p++) {
        AswSheet *q = sub+p; AswHoles *h = &s->holes;
        if (!rc) for (size_t w = 0; w < q->windows; w++) s->row[first+w] = q->row[w];
        if (!rc && q->holes.n) {
            AswHole *more = realloc(h->hole, (h->n+q->holes.n)*sizeof *more); if (!more) rc = -1;
            else { h->hole = more; for (size_t k = 0; k < q->holes.n; k++) { more[h->n+k] = q->holes.hole[k]; more[h->n+k].cut += cuts; } h->n += q->holes.n; h->cap = h->n; }
        }
        for (size_t k = 0; k < n && !rc; k++) if ((size_t)s->part[k] == p) s->window[k] = (int32_t)first+q->window[at[k]];
        free(q->holes.hole); free(q->holes.rim); first += q->windows; cuts += q->windows-1;
    }
    return rc;
}

/* What every pair of parts of one sheet had to say to each other */
typedef struct AswTalk { int32_t a, b, move; size_t kept, open; double length, kept_price, open_price; } AswTalk;
static int asw_talk_order(const void *x, const void *y)
{ const AswTalk *a = x, *b = y; return a->a != b->a ? (a->a > b->a)-(a->a < b->a) : a->b != b->b ? (a->b > b->b)-(a->b < b->b) : (a->move > b->move)-(a->move < b->move); }

static int asw_part_tables(Arena_T arena, const char *dir, const AswSheet *sheet, size_t ns, double way)
{
    FILE *fp = asw_table(dir, "sheet_parts.csv"); if (!fp) return -1;
    int okay = fprintf(fp, "sheet,part,charts,area_vox2,turn_lo,turn_hi,first_window,windows\n") > 0;
    for (size_t s = 0; okay && s < ns; s++) if (sheet[s].parts > 1) {
        const AswSheet *q = sheet+s; Arena_Mark mark = Arena_save(arena); size_t *charts = ARENA_CALLOC(arena, q->parts, sizeof *charts); double *of = ARENA_CALLOC(arena, 3*q->parts, sizeof *of); int32_t *window = ARENA_ALLOC(arena, 2*q->parts*sizeof *window);
        for (size_t p = 0; p < q->parts; p++) { of[3*p+1] = INFINITY; of[3*p+2] = -INFINITY; window[2*p] = INT32_MAX; window[2*p+1] = -1; }
        for (size_t k = 0; k < q->n; k++) {
            size_t p = (size_t)q->part[k]; int32_t w = q->window[k]; charts[p]++; of[3*p] += q->area[k]; of[3*p+1] = fmin(of[3*p+1], q->turn[k]); of[3*p+2] = fmax(of[3*p+2], q->turn[k]);
            if (w < window[2*p]) window[2*p] = w;
            if (w > window[2*p+1]) window[2*p+1] = w;
        }
        for (size_t p = 0; okay && p < q->parts; p++)
            okay = fprintf(fp, "%zu,%zu,%zu,%.1f,%.4f,%.4f,%d,%d\n", q->chart[0], p, charts[p], of[3*p], of[3*p+1], of[3*p+2], (int)window[2*p], (int)(window[2*p+1]-window[2*p]+1)) > 0;
        Arena_restore(arena, mark);
    }
    if (fclose(fp) || !okay || !(fp = asw_table(dir, "sheet_parts_joins.csv"))) return -1;
    okay = fprintf(fp, "sheet,part_a,part_b,turns_b_would_move,kept_joins,kept_length_vox,kept_price,open_joins,open_price\n") > 0;
    for (size_t s = 0; okay && s < ns; s++) if (sheet[s].parts > 1) {
        const AswSheet *q = sheet+s; Arena_Mark mark = Arena_save(arena); size_t all = q->ne+q->no, n = 0; AswTalk *t = ARENA_CALLOC(arena, all+1, sizeof *t);
        for (size_t e = 0; e < all; e++) {
            const AswEdge *j = e < q->ne ? q->edge+e : q->open+(e-q->ne); int32_t a = q->part[j->a], b = q->part[j->b]; if (a == b) continue;
            AswTalk *x = t+n++; int32_t off = asw_off(q, j, way); x->a = a < b ? a : b; x->b = a < b ? b : a; x->move = a < b ? -off : off;      /* off turns too far: it would have to move back */
            if (e < q->ne) { x->kept = 1; x->length = j->length; x->kept_price = q->price[e]; } else { x->open = 1; x->open_price = j->length; }
        }
        qsort(t, n, sizeof *t, asw_talk_order);
        for (size_t i = 0, end; okay && i < n; i = end) {
            AswTalk sum = t[i]; for (end = i+1; end < n && !asw_talk_order(t+i, t+end); end++) { sum.kept += t[end].kept; sum.open += t[end].open; sum.length += t[end].length; sum.kept_price += t[end].kept_price; sum.open_price += t[end].open_price; }
            okay = fprintf(fp, "%zu,%d,%d,%d,%zu,%.2f,%.3f,%zu,%.3f\n", q->chart[0], (int)sum.a, (int)sum.b, (int)sum.move, sum.kept, sum.length, sum.kept_price, sum.open, sum.open_price) > 0;
        }
        Arena_restore(arena, mark);
    }
    return fclose(fp) || !okay ? -1 : 0;
}

/* price[] of every relation from the table the assembly's numbering wrote (layer_self.csv: columns relation, a, b and odds), 0 .. ASM_WINDOW_MOST_PRICE; -1: not in it.
 * Its patches must be this run's.  0, or -1. */
static int asw_prices(const AsmRun *run, const char *path, double *price)
{
    static const char *const want[4] = {"relation", "a", "b", "odds"}; char line[4096]; int column[4] = {-1, -1, -1, -1}, okay = 1; size_t rows = 0; FILE *fp = fopen(path, "rb");
    for (size_t i = 0; i < run->n_rels; i++) price[i] = -1;
    if (!fp || !fgets(line, sizeof line, fp)) { fprintf(stderr, "[sheet windows] VESUVIUS_RIBBON_PARTS: cannot read %s\n", path); if (fp) fclose(fp); return -1; }
    int c = 0; for (char *at = line, *end = NULL; at; at = end ? end+1 : NULL, c++) { end = strchr(at, ','); size_t n = end ? (size_t)(end-at) : strcspn(at, "\r\n"); for (int k = 0; k < 4; k++) if (strlen(want[k]) == n && !strncmp(at, want[k], n)) column[k] = c; }
    for (int k = 0; k < 4; k++) okay = okay && column[k] >= 0;
    while (okay && fgets(line, sizeof line, fp)) {
        double v[4] = {-1, -1, -1, NAN}; c = 0; if (line[0] == '\r' || line[0] == '\n') continue;
        for (char *at = line, *end = NULL; at; at = end ? end+1 : NULL, c++) { end = strchr(at, ','); for (int k = 0; k < 4; k++) if (column[k] == c) { char *stop = NULL; v[k] = strtod(at, &stop); if (stop == at) v[k] = NAN; } }
        okay = v[0] >= 0 && v[0] < (double)run->n_rels && isfinite(v[3]); if (!okay) break;
        const AsmRelation *r = run->rels+(size_t)v[0]; okay = (double)r->a == v[1] && (double)r->b == v[2]; price[(size_t)v[0]] = fmin(fmax(v[3], 0), ASM_WINDOW_MOST_PRICE); rows++;
    }
    fclose(fp); okay = okay && rows > 0;
    if (!okay) fprintf(stderr, "[sheet windows] VESUVIUS_RIBBON_PARTS: %s is not the table of this layout's joins (row %zu)\n", path, rows);
    else fprintf(stderr, "[sheet windows] the prices of %zu of %zu joins from %s\n", rows, run->n_rels, path);
    return okay ? 0 : -1;
}


static int asw_tables(const AsmRun *run, const char *dir, const AswSheet *sheet, size_t ns, const AswLimits *l, const AsmSeamMeasure *m, const int32_t *rel_sheet,
                      size_t joins, double joined, const uint8_t *doubt)
{
    size_t cut_sheets = 0, windows = 0, loose = 0, across = 0, crossed = 0, parted = 0, parts = 0, doubts = 0; double cut = 0, beside = 0, crossed_area = 0, largest = 0, papyrus = 0, doubted = 0;
    FILE *fp = asw_table(dir, "sheet_windows.csv"); if (!fp) return -1;
    int okay = fprintf(fp, "sheet,window,charts,faces,area_vox2,turn_lo,turn_hi,length_vox,bend_deg\n") > 0;
    for (size_t s = 0; s < ns; s++) if (sheet[s].windows > 1) {
        cut_sheets++; windows += sheet[s].windows; loose += sheet[s].loose; if (sheet[s].parts > 1) { parted++; parts += sheet[s].parts; }
        for (size_t w = 0; okay && w < sheet[s].windows; w++) {
            const AswWindow *r = sheet[s].row+w; papyrus += r->area;
            okay = fprintf(fp, "%zu,%zu,%zu,%zu,%.1f,%.4f,%.4f,%.1f,%.3f\n", sheet[s].chart[0], w, r->charts, r->faces, r->area, r->turn_lo, r->turn_hi, r->length, r->bend) > 0;
        }
    }
    if (fclose(fp) || !okay || !(fp = asw_table(dir, "sheet_windows_charts.csv"))) return -1;
    okay = fprintf(fp, "chart,sheet,window,turn\n") > 0;
    for (size_t s = 0; s < ns; s++) if (sheet[s].windows > 1)
        for (size_t k = 0; okay && k < sheet[s].n; k++) okay = fprintf(fp, "%zu,%zu,%d,%.5f\n", sheet[s].chart[k], sheet[s].chart[0], (int)sheet[s].window[k], sheet[s].turn[k]) > 0;
    if (fclose(fp) || !okay || !(fp = asw_table(dir, "sheet_windows_holes.csv"))) return -1;
    okay = fprintf(fp, "sheet,cut,area_vox2,rim_vox,u,v,crossed\n") > 0;
    for (size_t s = 0; s < ns; s++) if (sheet[s].windows > 1) for (size_t k = 0; okay && k < sheet[s].holes.n; k++) {
        const AswHole *h = sheet[s].holes.hole+k; if (!h->near_cut && !h->crossed) continue;
        beside += h->area; if (h->crossed) { crossed++; crossed_area += h->area; largest = fmax(largest, h->area); }
        okay = fprintf(fp, "%zu,%zu,%.0f,%.0f,%.2f,%.2f,%d\n", sheet[s].chart[0], h->cut, h->area, h->rim, h->p[0], h->p[1], h->crossed) > 0;
    }
    if (fclose(fp) || !okay || !(fp = asw_table(dir, "sheet_windows_cuts.csv"))) return -1;
    okay = fprintf(fp, "relation,chart_a,chart_b,sheet,window_a,window_b,correspondences,length_vox,cut_by\n") > 0;
    for (size_t i = 0; okay && i < run->n_rels; i++) if (run->rels[i].flags & ASM_REL_WINDOW) {
        const AsmRelation *r = run->rels+i; across++; cut += m[i].mass; if (doubt[i]) { doubts++; doubted += m[i].mass; }
        okay = fprintf(fp, "%zu,%d,%d,%zu,%d,%d,%d,%.2f,%s\n", i, (int)r->a, (int)r->b, sheet[rel_sheet[i]].chart[0], (int)run->window_number[r->a], (int)run->window_number[r->b],
                       (int)r->corr_count, m[i].mass, doubt[i] ? "evidence" : "line") > 0;
    }
    if (fclose(fp) || !okay || !(fp = asw_table(dir, "sheet_windows.json"))) return -1;
    okay = fprintf(fp, "{\"schema\":\"native-sheet-windows-v1\",\"bend_limit_deg\":%.17g,\"area_limit_vox2\":%.17g,\"length_limit_vox\":%.17g,\"hole_weight\":%.17g,"
                       "\"sheets_cut\":%zu,\"windows\":%zu,\"loose_parts\":%zu,\"windows_area_vox2\":%.17g,\"joins_across_windows\":%zu,\"joins_across_windows_length_vox\":%.17g,\"joins\":%zu,"
                       "\"joins_length_vox\":%.17g,\"sheets_parted\":%zu,\"parts\":%zu,\"joins_across_parts\":%zu,\"joins_across_parts_length_vox\":%.17g,\"holes_beside_cuts_area_vox2\":%.17g,\"holes_crossed\":%zu,\"holes_crossed_area_vox2\":%.17g,\"largest_hole_crossed_vox2\":%.17g,"
                       "\"policy\":\"Display and computing windows of joined sheets. The joins across windows stay joins (ASM_REL_WINDOW): no tear, no chart or face removed; sheet = the sheet's first chart.\"}\n",
                   l->bend, l->area, l->length, (double)ASM_WINDOW_HOLE_WEIGHT, cut_sheets, windows, loose, papyrus, across, cut, joins, joined, parted, parts, doubts, doubted, beside, crossed, crossed_area, largest) > 0;
    if (fclose(fp)) okay = 0;
    fprintf(stderr, "[sheet windows] %zu sheets cut into %zu windows (at most %.3g degrees, %.4g vox^2, %.4g vox long): %zu of %zu joins run across two windows, %.1f of %.1f vox (%.3f%%); "
                    "they stay joins. Of %.0f vox^2 of holes beside the cuts, %.0f vox^2 are crossed by one (%zu holes, the largest %.0f vox^2)\n", cut_sheets, windows, l->bend, l->area,
            l->length, across, joins, cut, joined, joined > 0 ? 100*cut/joined : 0, beside, crossed_area, crossed, largest);
    if (parted) fprintf(stderr, "[sheet windows] of them where a sheet's own open joins outweigh the kept ones: %zu joins, %.1f vox (%.3f%%); %zu sheets in %zu parts\n", doubts, doubted, joined > 0 ? 100*doubted/joined : 0, parted, parts);
    return okay ? 0 : -1;
}

/* The step on a run: the sheets past a limit cut, their joins across windows marked, run->window_sheet and window_number set (only when a
 * sheet was cut), the tables written into dir (nullable: a test).  price (nullable): what every relation is worth, below 0 = not known; with it
 * the sheets are first taken apart where their own joins speak against them.  0, or -1. */
static int asw_cut(AsmRun *run, const AsmAxis *axis, const AswLimits *l, const double *price, const char *dir)
{
    double t0 = ves_clock_sec(), joined = 0, outward = 0; int rc = -1; Arena_T arena = Arena_new(); size_t nc = run->n_charts, nr = run->n_rels, ns = 0, joins = 0, cut_sheets = 0;
    AswSheet *sheet = NULL; AsmSeamMeasure *m = ARENA_CALLOC(arena, nr+1, sizeof *m); if (AsmField_measure_source_seams(run, m)) goto done;
    size_t *root = ARENA_ALLOC(arena, (nc+1)*sizeof *root), *index = ARENA_ALLOC(arena, (nc+1)*sizeof *index), *at = ARENA_ALLOC(arena, (nc+1)*sizeof *at);
    size_t *count = ARENA_CALLOC(arena, nc+1, sizeof *count), *edges = ARENA_CALLOC(arena, nc+1, sizeof *edges);
    double *area = ARENA_CALLOC(arena, nc+1, sizeof *area); int32_t *rel_sheet = ARENA_ALLOC(arena, (nr+1)*sizeof *rel_sheet);
    for (size_t c = 0; c < nc; c++) { root[c] = c; index[c] = SIZE_MAX; }
    for (size_t i = 0; i < nr; i++) {
        const AsmRelation *r = run->rels+i; rel_sheet[i] = -1;
        if (r->a < 0 || r->b < 0 || r->a == r->b || (size_t)r->a >= nc || (size_t)r->b >= nc || !(AsmField_relation_required(r) || m[i].pass) ||
            !AsmChart_registered(run->charts+r->a) || !AsmChart_registered(run->charts+r->b)) continue;
        size_t a = apr_root(root, (size_t)r->a), b = apr_root(root, (size_t)r->b); if (a != b) root[a > b ? a : b] = a < b ? a : b;
        rel_sheet[i] = 0; joins++; joined += m[i].mass;
    }
    for (size_t c = 0; c < nc; c++) root[c] = apr_root(root, c);
    for (size_t c = 0; c < nc; c++) if (AsmChart_registered(run->charts+c)) {
        count[root[c]]++; if (run->charts[c].area3d > 0 && isfinite(run->charts[c].area3d)) area[root[c]] += run->charts[c].area3d;
    }
    for (size_t i = 0; i < nr; i++) if (!rel_sheet[i]) edges[root[run->rels[i].a]]++;
    for (size_t c = 0; c < nc; c++) if (count[c] > 1 && area[c] >= ASM_WINDOW_LEAST_SHARE*l->area) index[c] = ns++;
    if (!ns || ns > (size_t)INT32_MAX) { fprintf(stderr, "[sheet windows] no sheet of %.4g vox^2 or more: nothing cut\n", ASM_WINDOW_LEAST_SHARE*l->area); rc = 0; goto done; }
    sheet = ARENA_CALLOC(arena, ns, sizeof *sheet); size_t *fill = ARENA_CALLOC(arena, ns, sizeof *fill);
    for (size_t c = 0; c < nc; c++) if (index[c] != SIZE_MAX) asw_open(arena, sheet+index[c], count[c], edges[c]);
    for (size_t c = 0; c < nc; c++) if (AsmChart_registered(run->charts+c) && index[root[c]] != SIZE_MAX) { size_t s = index[root[c]]; at[c] = fill[s]; sheet[s].chart[fill[s]++] = c; }
    for (size_t i = 0; i < nr; i++) if (!rel_sheet[i]) {
        const AsmRelation *r = run->rels+i; size_t s = index[root[r->a]]; rel_sheet[i] = s == SIZE_MAX ? -1 : (int32_t)s; if (s == SIZE_MAX) continue;
        AswEdge *e = sheet[s].edge+sheet[s].ne++; e->a = (int32_t)at[r->a]; e->b = (int32_t)at[r->b]; e->length = isfinite(m[i].mass) ? m[i].mass : 0; e->fits = !AsmField_relation_required(r);
        if (price) sheet[s].price[sheet[s].ne-1] = fmax(price[i], 0);
    }
    for (int pass = 0; price && pass < 2; pass++) {                              /* the open joins inside each sheet: counted, then listed */
        for (size_t s = 0; pass && s < ns; s++) { sheet[s].open = ARENA_ALLOC(arena, (sheet[s].no+1)*sizeof *sheet[s].open); sheet[s].no = 0; }
        for (size_t i = 0; i < nr; i++) {
            const AsmRelation *r = run->rels+i; if (!(price[i] > 0) || rel_sheet[i] >= 0 || r->a < 0 || r->b < 0 || r->a == r->b || (size_t)r->a >= nc || (size_t)r->b >= nc) continue;
            size_t s = index[root[r->a]]; if (s == SIZE_MAX || root[r->a] != root[r->b] || !AsmChart_registered(run->charts+r->a) || !AsmChart_registered(run->charts+r->b)) continue;
            if (pass) { AswEdge *e = sheet[s].open+sheet[s].no; e->a = (int32_t)at[r->a]; e->b = (int32_t)at[r->b]; e->length = price[i]; }
            sheet[s].no++;
        }
    }
    for (size_t s = 0; s < ns; s++) { asw_measure(run, axis, sheet+s); if (asw_phase(arena, sheet+s)) goto done; outward += asw_outward(sheet+s); }
    for (size_t s = 0; s < ns; s++) {
        if (outward < 0) for (size_t k = 0; k < sheet[s].n; k++) sheet[s].turn[k] = -sheet[s].turn[k];
        if (asw_parts(arena, sheet+s, outward < 0 ? -1 : 1) || (sheet[s].parts > 1 ? asw_apart(arena, run, sheet+s, l, ASM_WINDOW_HOLE_WEIGHT) : asw_sheet(arena, run, sheet+s, l, ASM_WINDOW_HOLE_WEIGHT))) goto done;
        if (sheet[s].windows < 2) continue;
        cut_sheets++; if (sheet[s].parts > 1) fprintf(stderr, "[sheet windows] sheet %zu: %zu open joins inside it; its joins hold %zu parts\n", sheet[s].chart[0], sheet[s].no, sheet[s].parts);
        fprintf(stderr, "[sheet windows] sheet %zu: %zu charts, %.4g vox^2, %.2f turns, bends %.1f degrees (its joins fit its turns within %.3f turn): %zu windows\n", sheet[s].chart[0],
                sheet[s].n, area[sheet[s].chart[0]], sheet[s].turns, sheet[s].bend, sheet[s].worst, sheet[s].windows);
        if (sheet[s].loose) fprintf(stderr, "[sheet windows] sheet %zu: %zu parts of its windows are tied to the rest by no join in force\n", sheet[s].chart[0], sheet[s].loose);
    }
    fprintf(stderr, "[sheet windows] %zu sheets of %.4g vox^2 or more looked at, %zu cut; %.1f s\n", ns, ASM_WINDOW_LEAST_SHARE*l->area, cut_sheets, ves_clock_sec()-t0);
    if (!cut_sheets) { rc = 0; goto done; }
    run->window_sheet = ARENA_ALLOC(run->arena, nc*sizeof *run->window_sheet); run->window_number = ARENA_ALLOC(run->arena, nc*sizeof *run->window_number);
    for (size_t c = 0; c < nc; c++) run->window_sheet[c] = run->window_number[c] = -1;
    for (size_t s = 0; s < ns; s++) if (sheet[s].windows > 1) for (size_t k = 0; k < sheet[s].n; k++) {
        run->window_sheet[sheet[s].chart[k]] = (int32_t)sheet[s].chart[0]; run->window_number[sheet[s].chart[k]] = sheet[s].window[k];
    }
    for (size_t i = 0; i < nr; i++) if (rel_sheet[i] >= 0 && run->window_number[run->rels[i].a] != run->window_number[run->rels[i].b]) run->rels[i].flags |= ASM_REL_WINDOW;
    uint8_t *doubt = ARENA_CALLOC(arena, nr+1, sizeof *doubt); size_t parted = 0; for (size_t s = 0; s < ns; s++) parted += sheet[s].parts > 1;
    for (size_t i = 0; i < nr; i++) if (rel_sheet[i] >= 0) doubt[i] = sheet[rel_sheet[i]].part[at[run->rels[i].a]] != sheet[rel_sheet[i]].part[at[run->rels[i].b]];
    rc = dir ? asw_tables(run, dir, sheet, ns, l, m, rel_sheet, joins, joined, doubt) : 0;
    if (!rc && dir && parted) rc = asw_part_tables(arena, dir, sheet, ns, outward < 0 ? -1 : 1);
done:
    for (size_t s = 0; sheet && s < ns; s++) { free(sheet[s].holes.hole); free(sheet[s].holes.rim); }
    if (rc) fprintf(stderr, "[sheet windows] failed\n");
    Arena_dispose(&arena); return rc;
}

static int asw_windows(AsmRun *run, const AsmAxis *axis, const char *dir)
{
    AswLimits l; int on = asw_limits(getenv("VESUVIUS_RIBBON_WINDOWS"), &l), rc = -1; const char *table = getenv("VESUVIUS_RIBBON_PARTS"); double *price = NULL;
    if (table && (!*table || !strcmp(table, "0"))) table = NULL;
    if (!on && table) { fprintf(stderr, "[sheet windows] VESUVIUS_RIBBON_PARTS needs VESUVIUS_RIBBON_WINDOWS\n"); return -1; }
    if (on <= 0) return on;
    if (!table || ((price = malloc((run->n_rels+1)*sizeof *price)) != NULL && !asw_prices(run, table, price))) rc = asw_cut(run, axis, &l, price, dir);
    free(price); return rc;
}

/* VESUVIUS_RIBBON_WINDOWS_ONLY=1 (off by default): the case ends once the tables are written; nothing is packed, filled or grown.  So the cuts of a
 * large layout can be read and judged before the long run that would follow them. */
static int asw_only(void)
{
    const char *env = getenv("VESUVIUS_RIBBON_WINDOWS_ONLY"); if (!env || strcmp(env, "1")) return 0;
    fprintf(stderr, "[sheet windows] VESUVIUS_RIBBON_WINDOWS_ONLY: the tables are written; nothing is packed or grown\n"); return 1;
}
