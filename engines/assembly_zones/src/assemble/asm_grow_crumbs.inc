/* ---- (2026-11-24, pherc1545 fragmentation) THE CRUMB PASS ---------------------------------------------------------------
 * The PHerc1545 32^3 grow-join (record sheet_assemble_20261123_slab_grow_join) ended with 172,956 regions.  132,277 of them
 * held under 1,000 vox^2 of source (0.74% of the material): mostly the per-cube meshes' clipping slivers at cube faces
 * (148,365 of its 794,136 source charts are under 1 vox^2), each its own piece.  A crumb has too few boundary vertices for
 * the join gates' record minimum (8), so no round can join it.  119,784 of them touch another region IN-PLANE within
 * 4 vox (85,054 exactly one); only 1,359 touch nothing but stacked layers (output/pherc1545_fragmentation_20261124).
 *
 * After the rounds a CRUMB -- a group of at most ASM_GJ_CRUMB_MAX_AREA vox^2, all its charts -- joins the one larger group
 * whose surface it continues.  A sliver's own faces give no reliable plane (needles), so every plane below is the
 * CANDIDATE's, fitted to its many points around the crumb:
 *   1. candidates: the groups past the crumb size with a hash point within ASM_GJ_CRUMB_REACH_VOX of a crumb vertex, the
 *      ASM_GJ_CRUMB_CANDIDATES most touched;
 *   2. each candidate's local plane: its points within the crumb's radius + the reach of the crumb's centre, by principal
 *      axes, refitted on the points within ASM_GJ_CRUMB_FIT_PLANE_VOX of it; a crumb vertex touches it IN PLANE when it lies
 *      within the reach of one of its points and within ASM_GJ_CRUMB_PLANE_VOX of that plane.  The candidate most crumb
 *      vertices touch in plane is the target; refused: none (stacked only, or nothing), or a second candidate touched by
 *      ASM_GJ_CRUMB_AMBIGUOUS as many vertices;
 *   3. the target's layout around the crumb: its points within ASM_GJ_CRUMB_FIT_VOX past the crumb and the fit plane band,
 *      projected onto its plane, fitted to their layout by the nearest isometry of either handedness; refused when they are
 *      too few or along a line (no handedness), or that fit's rms passes ASM_GJ_CRUMB_LOCAL_RMS_VOX;
 *   4. a crumb the target's points SURROUND (ASM_GJ_CRUMB_SURROUND_BINS of 12 directions) with ASM_GJ_CRUMB_DUP_FRAC of its
 *      vertices within 1 vox of one is refused: a DUPLICATE over source, COVERED over the target's fill or growth;
 *   5. the isometry carried over the crumb's projected vertices places each in the target's frame; the crumb's own layout
 *      is fitted onto those places by a proper and by a reflected rigid motion, the better one taken (a reflection only when
 *      it beats the proper fit by more than the tie ASM_GJ_CRUMB_MIRROR_TIE: the crumb's faces wound against the target's,
 *      the parity the layer assembly gives a chart by ASM_CHART_MIRROR -- here the motion's own reflection, as a fold
 *      join's, which region_pack.csv composes into the chart's mirror bit); refused when its rms passes ASM_GJ_CRUMB_RMS_VOX;
 *   6. else its charts move by that motion into the target's frame and its pieces join the target's group (a ledger row
 *      'crumb_joined', round = the last round + 1); the target stays still.  A crumb never takes a crumb, so the
 *      evaluations are independent (on the team) and their order changes no answer.
 * Measured (v3g) on two 6x6x6-cube crops of the PHerc1545 32^3: regions 1,713 -> 1,072 (-37.4%) and 1,703 -> 945
 * (-44.5%); each crop's ten biggest regions kept whole; join loops unchanged; the joined crumbs continue their sheets'
 * texture in vc_render_tifxyz (output/pherc1545_fragmentation_20261124/REPORT.html).  ADOPTED (the user, 2026-11-25:
 * "Yes, adopt it"): ON by default (ASM_GJ_CRUMB_PASS 1); VESUVIUS_GJ_CRUMBS=0 turns it off for an A/B, and
 * VESUVIUS_GJ_CRUMB_MAX_AREA=<vox^2> sets the crumb size for one. */
#ifndef ASM_GJ_CRUMB_PASS
#define ASM_GJ_CRUMB_PASS 1
#endif
#define ASM_GJ_CRUMB_MAX_AREA 4000.0      /* vox^2: a group at most this big is a crumb (the A/B's setting) */
#define ASM_GJ_CRUMB_REACH_VOX 4.0        /* the touch: the material contact bound (ASM_MATERIAL_CONTACT_TOLERANCE_VOX) */
#define ASM_GJ_CRUMB_PLANE_VOX 1.5        /* ... at most this far off the candidate's local plane */
#define ASM_GJ_CRUMB_CANDIDATES 3
#define ASM_GJ_CRUMB_AMBIGUOUS 0.5        /* a second candidate touched by this share of the first's vertices: ambiguous */
#define ASM_GJ_CRUMB_FIT_VOX 12.0         /* the target's layout fitted over its points this far past the crumb */
#define ASM_GJ_CRUMB_FIT_PLANE_VOX 3.0    /* ... and this near its plane */
#define ASM_GJ_CRUMB_MIN_POINTS 6
#define ASM_GJ_CRUMB_MIN_SPREAD_VOX 1.5   /* the fit points' smaller principal spread (rms): a line has no handedness */
#define ASM_GJ_CRUMB_LOCAL_RMS_VOX ASM_SEAM_TOLERANCE_VOX   /* the target's local isometry: within the seam bound (v3g; v3f 1.5) */
#define ASM_GJ_CRUMB_RMS_VOX ASM_SEAM_TOLERANCE_VOX         /* the crumb's whole error, hypot(local fit, its motion's fit): the seam bound, the strict join's rms gate (v3g; v3f 1.0 on the motion alone) */
#define ASM_GJ_CRUMB_MIRROR_TIE 0.9       /* a reflection better by under this share of the proper fit is a tie (a needle) */
#define ASM_GJ_CRUMB_DUP_FRAC 0.8
#define ASM_GJ_CRUMB_SURROUND_BINS 10     /* of 12 (30 deg each): the target's points around the crumb */
#define ASM_GJ_CRUMB_ISLAND_VOX 16.0      /* an island: a group's points this far past the crumb surround it ... */
#define ASM_GJ_CRUMB_ISLAND_ON_PLANE 0.8  /* ... this share of the crumb's vertices on that group's plane */

static int agj_crumb_pass_on = ASM_GJ_CRUMB_PASS;
static double agj_crumb_max_area = ASM_GJ_CRUMB_MAX_AREA;   /* VESUVIUS_GJ_CRUMB_MAX_AREA=<vox^2> for the A/B */

enum { AGJ_CRUMB_JOINED = 1, AGJ_CRUMB_NONE, AGJ_CRUMB_STACKED, AGJ_CRUMB_AMBIGUOUS, AGJ_CRUMB_FEW, AGJ_CRUMB_LINE, AGJ_CRUMB_LOCAL,
       AGJ_CRUMB_MIRROR, AGJ_CRUMB_FIT, AGJ_CRUMB_DUPLICATE, AGJ_CRUMB_COVERED, AGJ_CRUMB_UNPLACED, AGJ_CRUMB_KINDS };
static const char *const agj_crumb_name[AGJ_CRUMB_KINDS] = {"-", "crumb_joined", "crumb_none", "crumb_stacked", "crumb_ambiguous",
    "crumb_few", "crumb_line", "crumb_local", "crumb_mirror", "crumb_fit", "crumb_duplicate", "crumb_covered", "crumb_unplaced"};

typedef struct AgjCrumbStats {
    size_t crumbs, verdict[AGJ_CRUMB_KINDS], vertices, mirrored_joined, sweeps, islands_joined;
    double area, area_joined, seconds;
} AgjCrumbStats;

typedef struct AgjCrumbProp {
    size_t crumb, target, touched, points; AgjMotion t; double rms, rms_m, local_rms, area, spread; int verdict, surround, island;
} AgjCrumbProp;

/* the isometry q ~ R M p + t (M: u -> -u when mirror) best in least squares, and its rms */
static AgjMotion agj_crumb_fit(const double *p, const double *q, size_t n, int mirror, double *rms)
{
    AgjMotion m = agj_identity(); double cp[2] = {0, 0}, cq[2] = {0, 0}, dot = 0, cross = 0, s2 = 0;
    m.m = mirror;
    if (!n) { *rms = INFINITY; return m; }
    for (size_t i = 0; i < n; i++) {
        cp[0] += mirror ? -p[2*i] : p[2*i]; cp[1] += p[2*i+1]; cq[0] += q[2*i]; cq[1] += q[2*i+1];
    }
    cp[0] /= (double)n; cp[1] /= (double)n; cq[0] /= (double)n; cq[1] /= (double)n;
    for (size_t i = 0; i < n; i++) {
        double x = (mirror ? -p[2*i] : p[2*i])-cp[0], y = p[2*i+1]-cp[1], u = q[2*i]-cq[0], v = q[2*i+1]-cq[1];
        dot += x*u+y*v; cross += x*v-y*u;
    }
    double th = atan2(cross, dot);
    m.c = cos(th); m.s = sin(th);
    m.tx = cq[0]-(m.c*cp[0]-m.s*cp[1]); m.ty = cq[1]-(m.s*cp[0]+m.c*cp[1]);
    for (size_t i = 0; i < n; i++) {
        double w[2]; agj_apply(&m, p+2*i, w);
        s2 += (w[0]-q[2*i])*(w[0]-q[2*i])+(w[1]-q[2*i+1])*(w[1]-q[2*i+1]);
    }
    *rms = sqrt(s2/(double)n);
    return m;
}

/* the smaller principal rms spread of n 2-D points */
static double agj_crumb_spread(const double *p, size_t n)
{
    if (n < 2) return 0;
    double mx = 0, my = 0, sxx = 0, sxy = 0, syy = 0;
    for (size_t i = 0; i < n; i++) { mx += p[2*i]; my += p[2*i+1]; }
    mx /= (double)n; my /= (double)n;
    for (size_t i = 0; i < n; i++) {
        double x = p[2*i]-mx, y = p[2*i+1]-my; sxx += x*x; sxy += x*y; syy += y*y;
    }
    sxx /= (double)n; sxy /= (double)n; syy /= (double)n;
    double tr = sxx+syy, det = sxx*syy-sxy*sxy, disc = sqrt(fmax(0, 0.25*tr*tr-det));
    return sqrt(fmax(0, 0.5*tr-disc));
}

/* a growable list of doubles (per thread) */
typedef struct AgjCrumbBuf { double *v; size_t n, cap; } AgjCrumbBuf;
static int agj_crumb_push(AgjCrumbBuf *b, double x, double y)
{
    if (b->n+2 > b->cap) {
        size_t cap = b->cap ? 2*b->cap : 1024; double *nv = realloc(b->v, cap*sizeof *nv);
        if (!nv) return -1;
        b->v = nv; b->cap = cap;
    }
    b->v[b->n++] = x; b->v[b->n++] = y;
    return 0;
}

/* a group's local plane around o: its hash points within r of o by principal axes (centre c, unit normal n), refitted on
 * those within band of the first plane; 0 when it holds at least ASM_GJ_CRUMB_MIN_POINTS points, else 1 */
static int agj_crumb_plane(const ApgHash *h, int32_t grp, const double o[3], double r, double band, double c[3], double n[3])
{
    for (int pass = 0; pass < 2; pass++) {
        double s[3] = {0, 0, 0}, m[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}}; size_t k = 0;
        long a0 = (long)floor((o[0]-r)/h->cell), a1 = (long)floor((o[0]+r)/h->cell);
        long b0 = (long)floor((o[1]-r)/h->cell), b1 = (long)floor((o[1]+r)/h->cell);
        long c0 = (long)floor((o[2]-r)/h->cell), c1 = (long)floor((o[2]+r)/h->cell);
        for (int sweep = 0; sweep < 2; sweep++) {                      /* sweep 0 the centre, sweep 1 the scatter about it */
            for (long a = a0; a <= a1; a++) for (long b = b0; b <= b1; b++) for (long cc = c0; cc <= c1; cc++)
                for (size_t hend = 0, i = apg_hash_range(h, apg_cell_key(h, a, b, cc), &hend); i != SIZE_MAX; i = apg_hash_step(h, i, hend)) {
                    if (h->piece[i] != grp) continue;
                    const float *p = h->xyz+3*i;
                    double d[3] = {p[0]-o[0], p[1]-o[1], p[2]-o[2]};
                    if (d[0]*d[0]+d[1]*d[1]+d[2]*d[2] > r*r) continue;
                    if (pass && fabs((p[0]-c[0])*n[0]+(p[1]-c[1])*n[1]+(p[2]-c[2])*n[2]) > band) continue;
                    if (!sweep) { s[0] += p[0]; s[1] += p[1]; s[2] += p[2]; k++; continue; }
                    double e[3] = {p[0]-s[0], p[1]-s[1], p[2]-s[2]};
                    for (int x = 0; x < 3; x++) for (int y = 0; y < 3; y++) m[x][y] += e[x]*e[y];
                }
            if (!sweep) {
                if (k < ASM_GJ_CRUMB_MIN_POINTS) return 1;
                s[0] /= (double)k; s[1] /= (double)k; s[2] /= (double)k;
            }
        }
        double ev[3], vec[3][3]; Eig3_sym(m, ev, vec);
        c[0] = s[0]; c[1] = s[1]; c[2] = s[2]; n[0] = vec[0][0]; n[1] = vec[1][0]; n[2] = vec[2][0];
        double l = sqrt(n[0]*n[0]+n[1]*n[1]+n[2]*n[2]); if (!(l > 0)) return 1;
        n[0] /= l; n[1] /= l; n[2] /= l;
    }
    return 0;
}

/* An ISLAND (a crumb with no in-plane touch): the groups past the crumb size with points within the crumb's radius +
 * ASM_GJ_CRUMB_ISLAND_VOX of its centre o (the most such points first, ASM_GJ_CRUMB_CANDIDATES of them), each with its plane
 * there; one SURROUNDS the crumb when ASM_GJ_CRUMB_ISLAND_ON_PLANE of the crumb's vertices lie within ASM_GJ_CRUMB_PLANE_VOX
 * of that plane and its points near the plane lie in ASM_GJ_CRUMB_SURROUND_BINS of 12 directions about o.  *n_out: how many
 * candidates surround it (the first's id in g_out[0], its plane in c, n).  Returns -1 on allocation failure only. */
static int agj_crumb_island(const AsmRun *run, const size_t *mem, size_t nm, size_t g, const double *garea, const ApgHash *h,
                            const double o[3], double radius, size_t **tally_g, size_t **tally_n, size_t *tally_cap, size_t *n_out,
                            size_t g_out[2], double c_out[3], double n_out_v[3])
{
    const double F = radius+ASM_GJ_CRUMB_ISLAND_VOX;
    size_t nt = 0, nv = 0; *n_out = 0;
    for (size_t k = 0; k < nm; k++) nv += run->charts[mem[k]].nv;
    long a0 = (long)floor((o[0]-F)/h->cell), a1 = (long)floor((o[0]+F)/h->cell);
    long b0 = (long)floor((o[1]-F)/h->cell), b1 = (long)floor((o[1]+F)/h->cell);
    long c0 = (long)floor((o[2]-F)/h->cell), c1 = (long)floor((o[2]+F)/h->cell);
    for (long a = a0; a <= a1; a++) for (long b = b0; b <= b1; b++) for (long cc = c0; cc <= c1; cc++)
        for (size_t hend = 0, i = apg_hash_range(h, apg_cell_key(h, a, b, cc), &hend); i != SIZE_MAX; i = apg_hash_step(h, i, hend)) {
            int32_t pg = h->piece[i];
            if (pg < 0 || (size_t)pg == g || garea[pg] <= agj_crumb_max_area) continue;
            const float *p = h->xyz+3*i;
            double dx = p[0]-o[0], dy = p[1]-o[1], dz = p[2]-o[2];
            if (dx*dx+dy*dy+dz*dz > F*F) continue;
            size_t s = 0; while (s < nt && (*tally_g)[s] != (size_t)pg) s++;
            if (s == nt) {
                if (nt == *tally_cap) {
                    size_t cap = *tally_cap ? 2*(*tally_cap) : 16;
                    size_t *ng2 = realloc(*tally_g, cap*sizeof *ng2); if (!ng2) return -1; *tally_g = ng2;
                    size_t *nn2 = realloc(*tally_n, cap*sizeof *nn2); if (!nn2) return -1; *tally_n = nn2;
                    *tally_cap = cap;
                }
                (*tally_g)[nt] = (size_t)pg; (*tally_n)[nt] = 0; nt++;
            }
            (*tally_n)[s]++;
        }
    for (int pick = 0; pick < ASM_GJ_CRUMB_CANDIDATES && nt; pick++) {
        size_t top = SIZE_MAX;
        for (size_t s = 0; s < nt; s++) if ((*tally_n)[s] && (top == SIZE_MAX || (*tally_n)[s] > (*tally_n)[top])) top = s;
        if (top == SIZE_MAX) break;
        size_t cand = (*tally_g)[top]; (*tally_n)[top] = 0;
        double c[3], n[3];
        if (agj_crumb_plane(h, (int32_t)cand, o, F, ASM_GJ_CRUMB_FIT_PLANE_VOX, c, n)) continue;
        size_t on = 0;
        for (size_t k = 0; k < nm; k++) {
            const AsmChart *ch = run->charts+mem[k];
            for (size_t v = 0; v < ch->nv; v++) {
                const float *q = ch->xyz+3*v;
                on += fabs((q[0]-c[0])*n[0]+(q[1]-c[1])*n[1]+(q[2]-c[2])*n[2]) <= ASM_GJ_CRUMB_PLANE_VOX;
            }
        }
        if ((double)on < ASM_GJ_CRUMB_ISLAND_ON_PLANE*(double)nv) continue;
        double t1[3] = {fabs(n[0]) < 0.9 ? 1.0 : 0.0, fabs(n[0]) < 0.9 ? 0.0 : 1.0, 0}, d1 = t1[0]*n[0]+t1[1]*n[1];
        double e1[3] = {t1[0]-d1*n[0], t1[1]-d1*n[1], t1[2]-d1*n[2]}, l1 = sqrt(e1[0]*e1[0]+e1[1]*e1[1]+e1[2]*e1[2]);
        e1[0] /= l1; e1[1] /= l1; e1[2] /= l1;
        double e2[3] = {n[1]*e1[2]-n[2]*e1[1], n[2]*e1[0]-n[0]*e1[2], n[0]*e1[1]-n[1]*e1[0]};
        unsigned bins = 0; const double core = 0.6*radius;
        for (long a = a0; a <= a1; a++) for (long b = b0; b <= b1; b++) for (long cc = c0; cc <= c1; cc++)
            for (size_t hend = 0, i = apg_hash_range(h, apg_cell_key(h, a, b, cc), &hend); i != SIZE_MAX; i = apg_hash_step(h, i, hend)) {
                if (h->piece[i] != (int32_t)cand) continue;
                const float *p = h->xyz+3*i;
                double d[3] = {p[0]-o[0], p[1]-o[1], p[2]-o[2]};
                if (d[0]*d[0]+d[1]*d[1]+d[2]*d[2] > F*F) continue;
                if (fabs((p[0]-c[0])*n[0]+(p[1]-c[1])*n[1]+(p[2]-c[2])*n[2]) > ASM_GJ_CRUMB_FIT_PLANE_VOX) continue;
                double x = d[0]*e1[0]+d[1]*e1[1]+d[2]*e1[2], y = d[0]*e2[0]+d[1]*e2[1]+d[2]*e2[2];
                if (x*x+y*y <= core*core) continue;
                int bb = (int)floor((atan2(y, x)+AGJ_PI)/(2*AGJ_PI)*12); if (bb < 0) bb = 0; if (bb > 11) bb = 11;
                bins |= 1u << bb;
            }
        int nb = 0; for (int bb = 0; bb < 12; bb++) nb += (int)((bins >> bb) & 1u);
        if (nb < ASM_GJ_CRUMB_SURROUND_BINS) continue;
        if (*n_out < 2) g_out[*n_out] = cand;
        if (!*n_out) { memcpy(c_out, c, 3*sizeof *c); memcpy(n_out_v, n, 3*sizeof *n); }
        (*n_out)++;
    }
    return 0;
}

/* One crumb's proposal: charts mem[0..nm) of group g, group areas garea[] (by group id), the hash of every laid-out
 * surface by its group.  Returns -1 on allocation failure only. */
static int agj_crumb_eval(const AsmRun *run, const size_t *mem, size_t nm, size_t g, const double *garea, const ApgHash *h,
                          AgjCrumbBuf *own, AgjCrumbBuf *place, AgjCrumbBuf *fit_s, AgjCrumbBuf *fit_u, size_t **tally_g,
                          size_t **tally_n, size_t *tally_cap, AgjCrumbProp *pr)
{
    memset(pr, 0, sizeof *pr); pr->crumb = g; pr->target = SIZE_MAX; pr->t = agj_identity(); pr->rms = pr->rms_m = pr->local_rms = INFINITY;
    double o[3] = {0, 0, 0}; size_t nv = 0;
    for (size_t k = 0; k < nm; k++) {
        const AsmChart *ch = run->charts+mem[k];
        pr->area += ch->area3d;
        if (!ch->xyz || !ch->placed_uv) { pr->verdict = AGJ_CRUMB_UNPLACED; return 0; }
        for (size_t v = 0; v < ch->nv; v++) { o[0] += ch->xyz[3*v]; o[1] += ch->xyz[3*v+1]; o[2] += ch->xyz[3*v+2]; nv++; }
    }
    if (!nv) { pr->verdict = AGJ_CRUMB_UNPLACED; return 0; }
    o[0] /= (double)nv; o[1] /= (double)nv; o[2] /= (double)nv;
    double radius = 0;
    for (size_t k = 0; k < nm; k++) {
        const AsmChart *ch = run->charts+mem[k];
        for (size_t v = 0; v < ch->nv; v++) {
            double dx = ch->xyz[3*v]-o[0], dy = ch->xyz[3*v+1]-o[1], dz = ch->xyz[3*v+2]-o[2];
            radius = fmax(radius, sqrt(dx*dx+dy*dy+dz*dz));
        }
    }
    /* 1. the candidates: groups past the crumb size with a point within the reach of a crumb vertex, by vertices touched */
    const double R = ASM_GJ_CRUMB_REACH_VOX;
    size_t nt = 0;
    for (size_t k = 0; k < nm; k++) {
        const AsmChart *ch = run->charts+mem[k];
        for (size_t v = 0; v < ch->nv; v++) {
            const float *q = ch->xyz+3*v; int32_t seen[ASM_GJ_CRUMB_CANDIDATES*4]; int ns = 0;
            long a0 = (long)floor((q[0]-R)/h->cell), a1 = (long)floor((q[0]+R)/h->cell);
            long b0 = (long)floor((q[1]-R)/h->cell), b1 = (long)floor((q[1]+R)/h->cell);
            long c0 = (long)floor((q[2]-R)/h->cell), c1 = (long)floor((q[2]+R)/h->cell);
            for (long a = a0; a <= a1; a++) for (long b = b0; b <= b1; b++) for (long c = c0; c <= c1; c++)
                for (size_t hend = 0, i = apg_hash_range(h, apg_cell_key(h, a, b, c), &hend); i != SIZE_MAX; i = apg_hash_step(h, i, hend)) {
                    int32_t pg = h->piece[i];
                    if (pg < 0 || (size_t)pg == g || garea[pg] <= agj_crumb_max_area) continue;
                    const float *p = h->xyz+3*i;
                    double dx = p[0]-q[0], dy = p[1]-q[1], dz = p[2]-q[2];
                    if (dx*dx+dy*dy+dz*dz > R*R) continue;
                    int dup = 0; for (int s = 0; s < ns; s++) dup |= seen[s] == pg;
                    if (dup) continue;
                    if (ns < ASM_GJ_CRUMB_CANDIDATES*4) seen[ns++] = pg;
                    size_t s = 0; while (s < nt && (*tally_g)[s] != (size_t)pg) s++;
                    if (s == nt) {
                        if (nt == *tally_cap) {
                            size_t cap = *tally_cap ? 2*(*tally_cap) : 16;
                            size_t *ng2 = realloc(*tally_g, cap*sizeof *ng2); if (!ng2) return -1; *tally_g = ng2;
                            size_t *nn2 = realloc(*tally_n, cap*sizeof *nn2); if (!nn2) return -1; *tally_n = nn2;
                            *tally_cap = cap;
                        }
                        (*tally_g)[nt] = (size_t)pg; (*tally_n)[nt] = 0; nt++;
                    }
                    (*tally_n)[s]++;
                }
        }
    }
    /* 2. the candidates' planes and in-plane touches (the most touched first, at most ASM_GJ_CRUMB_CANDIDATES) */
    size_t best_n[2] = {0, 0}, best_g[2] = {SIZE_MAX, SIZE_MAX}; double bc[3] = {0, 0, 0}, bn[3] = {0, 0, 1};
    size_t best_dsrc = 0, best_dgrown = 0;
    for (int pick = 0; pick < ASM_GJ_CRUMB_CANDIDATES && nt; pick++) {
        size_t top = SIZE_MAX;
        for (size_t s = 0; s < nt; s++) if ((*tally_n)[s] && (top == SIZE_MAX || (*tally_n)[s] > (*tally_n)[top])) top = s;
        if (top == SIZE_MAX) break;
        size_t cand = (*tally_g)[top]; (*tally_n)[top] = 0;                /* taken */
        double c[3], n[3];
        if (agj_crumb_plane(h, (int32_t)cand, o, radius+R+2, ASM_GJ_CRUMB_FIT_PLANE_VOX, c, n)) continue;
        size_t touch = 0, dsrc = 0, dgrown = 0;
        for (size_t k = 0; k < nm; k++) {
            const AsmChart *ch = run->charts+mem[k];
            for (size_t v = 0; v < ch->nv; v++) {
                const float *q = ch->xyz+3*v;
                if (fabs((q[0]-c[0])*n[0]+(q[1]-c[1])*n[1]+(q[2]-c[2])*n[2]) > ASM_GJ_CRUMB_PLANE_VOX) continue;
                double best = INFINITY; size_t bi = SIZE_MAX;
                long a0 = (long)floor((q[0]-R)/h->cell), a1 = (long)floor((q[0]+R)/h->cell);
                long b0 = (long)floor((q[1]-R)/h->cell), b1 = (long)floor((q[1]+R)/h->cell);
                long c0 = (long)floor((q[2]-R)/h->cell), c1 = (long)floor((q[2]+R)/h->cell);
                for (long a = a0; a <= a1; a++) for (long b = b0; b <= b1; b++) for (long cc = c0; cc <= c1; cc++)
                    for (size_t hend = 0, i = apg_hash_range(h, apg_cell_key(h, a, b, cc), &hend); i != SIZE_MAX; i = apg_hash_step(h, i, hend)) {
                        if (h->piece[i] != (int32_t)cand) continue;
                        const float *p = h->xyz+3*i;
                        double d2 = (p[0]-q[0])*(p[0]-q[0])+(p[1]-q[1])*(p[1]-q[1])+(p[2]-q[2])*(p[2]-q[2]);
                        if (d2 < best) { best = d2; bi = i; }
                    }
                if (!(best <= R*R)) continue;
                touch++;
                if (best <= 1.0) { if (h->grown[bi]) dgrown++; else dsrc++; }
            }
        }
        if (touch > best_n[0]) {
            best_n[1] = best_n[0]; best_g[1] = best_g[0];
            best_n[0] = touch; best_g[0] = cand; memcpy(bc, c, sizeof bc); memcpy(bn, n, sizeof bn); best_dsrc = dsrc; best_dgrown = dgrown;
        } else if (touch > best_n[1]) { best_n[1] = touch; best_g[1] = cand; }
    }
    if (!best_n[0]) {   /* 2b. no in-plane touch: an ISLAND in a larger group's hole -- that group's points within the island reach
                         * around the crumb in 10+ of 12 directions of their own plane, the crumb on that plane */
        int verdict = nt ? AGJ_CRUMB_STACKED : AGJ_CRUMB_NONE; size_t nisl = 0;
        if (agj_crumb_island(run, mem, nm, g, garea, h, o, radius, tally_g, tally_n, tally_cap, &nisl, best_g, bc, bn)) return -1;
        if (!nisl) { pr->verdict = verdict; return 0; }
        if (nisl > 1) { pr->target = best_g[0]; pr->verdict = AGJ_CRUMB_AMBIGUOUS; return 0; }
        pr->island = 1; best_n[0] = 0; best_n[1] = 0;
    }
    pr->target = best_g[0]; pr->touched = best_n[0];
    if (!pr->island && (double)best_n[1] >= ASM_GJ_CRUMB_AMBIGUOUS*(double)best_n[0]) { pr->verdict = AGJ_CRUMB_AMBIGUOUS; return 0; }
    /* 3. the target's layout around the crumb, on its plane's frame */
    double t1[3] = {fabs(bn[0]) < 0.9 ? 1.0 : 0.0, fabs(bn[0]) < 0.9 ? 0.0 : 1.0, 0}, d1 = t1[0]*bn[0]+t1[1]*bn[1];
    double e1[3] = {t1[0]-d1*bn[0], t1[1]-d1*bn[1], t1[2]-d1*bn[2]}, l1 = sqrt(e1[0]*e1[0]+e1[1]*e1[1]+e1[2]*e1[2]);
    e1[0] /= l1; e1[1] /= l1; e1[2] /= l1;
    double e2[3] = {bn[1]*e1[2]-bn[2]*e1[1], bn[2]*e1[0]-bn[0]*e1[2], bn[0]*e1[1]-bn[1]*e1[0]};
    fit_s->n = fit_u->n = 0;
    const double F = radius+(pr->island ? ASM_GJ_CRUMB_ISLAND_VOX : ASM_GJ_CRUMB_FIT_VOX);
    {
        long a0 = (long)floor((o[0]-F)/h->cell), a1 = (long)floor((o[0]+F)/h->cell);
        long b0 = (long)floor((o[1]-F)/h->cell), b1 = (long)floor((o[1]+F)/h->cell);
        long c0 = (long)floor((o[2]-F)/h->cell), c1 = (long)floor((o[2]+F)/h->cell);
        for (long a = a0; a <= a1; a++) for (long b = b0; b <= b1; b++) for (long c = c0; c <= c1; c++)
            for (size_t hend = 0, i = apg_hash_range(h, apg_cell_key(h, a, b, c), &hend); i != SIZE_MAX; i = apg_hash_step(h, i, hend)) {
                if (h->piece[i] != (int32_t)pr->target) continue;
                const float *p = h->xyz+3*i;
                double d[3] = {p[0]-o[0], p[1]-o[1], p[2]-o[2]};
                if (d[0]*d[0]+d[1]*d[1]+d[2]*d[2] > F*F) continue;
                if (fabs((p[0]-bc[0])*bn[0]+(p[1]-bc[1])*bn[1]+(p[2]-bc[2])*bn[2]) > ASM_GJ_CRUMB_FIT_PLANE_VOX) continue;
                if (agj_crumb_push(fit_s, d[0]*e1[0]+d[1]*e1[1]+d[2]*e1[2], d[0]*e2[0]+d[1]*e2[1]+d[2]*e2[2]) ||
                    agj_crumb_push(fit_u, h->uv[2*i], h->uv[2*i+1])) return -1;
            }
    }
    size_t np = fit_s->n/2; pr->points = np;
    {   /* 4. surrounded: the target's points outside the crumb's own footprint, by direction in the plane */
        unsigned bins = 0; const double core = 0.6*radius;
        for (size_t i = 0; i < np; i++) {
            double x = fit_s->v[2*i], y = fit_s->v[2*i+1];
            if (x*x+y*y <= core*core) continue;
            int b = (int)floor((atan2(y, x)+AGJ_PI)/(2*AGJ_PI)*12); if (b < 0) b = 0; if (b > 11) b = 11;
            bins |= 1u << b;
        }
        for (int b = 0; b < 12; b++) pr->surround += (int)((bins >> b) & 1u);
        if (pr->surround >= ASM_GJ_CRUMB_SURROUND_BINS && (double)(best_dsrc+best_dgrown) >= ASM_GJ_CRUMB_DUP_FRAC*(double)nv) {
            pr->verdict = best_dsrc >= best_dgrown ? AGJ_CRUMB_DUPLICATE : AGJ_CRUMB_COVERED; return 0;
        }
    }
    if (np < ASM_GJ_CRUMB_MIN_POINTS) { pr->verdict = AGJ_CRUMB_FEW; return 0; }
    pr->spread = agj_crumb_spread(fit_s->v, np);
    if (pr->spread < ASM_GJ_CRUMB_MIN_SPREAD_VOX) { pr->verdict = AGJ_CRUMB_LINE; return 0; }
    double lr0 = INFINITY, lr1 = INFINITY;
    AgjMotion L0 = agj_crumb_fit(fit_s->v, fit_u->v, np, 0, &lr0), L1 = agj_crumb_fit(fit_s->v, fit_u->v, np, 1, &lr1);
    AgjMotion L = lr1 < lr0 ? L1 : L0; pr->local_rms = fmin(lr0, lr1);
    if (!(pr->local_rms <= ASM_GJ_CRUMB_LOCAL_RMS_VOX)) { pr->verdict = AGJ_CRUMB_LOCAL; return 0; }
    /* 5. the crumb's places in the target's frame (its vertices projected onto the target's plane), its motion onto them */
    own->n = place->n = 0;
    for (size_t k = 0; k < nm; k++) {
        const AsmChart *ch = run->charts+mem[k];
        for (size_t v = 0; v < ch->nv; v++) {
            double d[3] = {ch->xyz[3*v]-o[0], ch->xyz[3*v+1]-o[1], ch->xyz[3*v+2]-o[2]};
            double s[2] = {d[0]*e1[0]+d[1]*e1[1]+d[2]*e1[2], d[0]*e2[0]+d[1]*e2[1]+d[2]*e2[2]}, w[2], uv[2];
            agj_apply(&L, s, w); AsmChart_point(ch, v, uv);
            if (agj_crumb_push(place, w[0], w[1]) || agj_crumb_push(own, uv[0], uv[1])) return -1;
        }
    }
    size_t n_own = own->n/2;
    double r0 = INFINITY, r1 = INFINITY;
    AgjMotion T0 = agj_crumb_fit(own->v, place->v, n_own, 0, &r0), T1 = agj_crumb_fit(own->v, place->v, n_own, 1, &r1);
    int reflect = r1 < ASM_GJ_CRUMB_MIRROR_TIE*r0;
    pr->rms = reflect ? r1 : r0; pr->rms_m = reflect ? r0 : r1; pr->t = reflect ? T1 : T0;
    if (!(hypot(pr->local_rms, pr->rms) <= ASM_GJ_CRUMB_RMS_VOX)) { pr->verdict = reflect ? AGJ_CRUMB_MIRROR : AGJ_CRUMB_FIT; return 0; }
    pr->verdict = AGJ_CRUMB_JOINED;
    return 0;
}

/* The pass (the header above): SWEEPS over every crumb, each on the groups as the last left them -- a crumb whose only
 * neighbours were crumbs takes the sheet they joined (its points now that group's, in its frame) -- until a sweep joins
 * none or ASM_GJ_CRUMB_SWEEPS have run; each sweep's merges in crumb order.  The stats: the first sweep's crumbs, every
 * sweep's joins, the last sweep's refusals.  gver (nullable) counts the groups' versions; ledger (nullable) gets a row per
 * crumb with a candidate a sweep (round: round + the sweep - 1).  Returns -1 on allocation failure only. */
#define ASM_GJ_CRUMB_SWEEPS 4
static int agj_crumb_pass(AsmRun *run, const int32_t *piece_of, size_t n_pieces, size_t n_source, size_t *group, AgjMotion *motion,
                          uint32_t *gver, ApgHash *hash, FILE *ledger, int round, AgjCrumbStats *cs)
{
    double t0 = ves_clock_sec(); int rc = -1;
    memset(cs, 0, sizeof *cs);
    size_t nc = run->n_charts, cap_crumbs = 0;
    size_t *count = calloc(n_pieces+1, sizeof *count), *first = malloc((n_pieces+1)*sizeof *first), *members = malloc((nc ? nc : 1)*sizeof *members);
    size_t *fill = malloc((n_pieces+1)*sizeof *fill), *crumbs = NULL; double *garea = calloc(n_pieces+1, sizeof *garea);
    size_t *pcount = calloc(n_pieces+1, sizeof *pcount), *pfirst = malloc((n_pieces+1)*sizeof *pfirst);
    size_t *plist = malloc((n_pieces ? n_pieces : 1)*sizeof *plist);
    AgjCrumbProp *props = NULL;
    AgwMarks windows; memset(&windows, 0, sizeof windows);       /* (2026-12-25) */
    if (!count || !first || !members || !fill || !garea || !pcount || !pfirst || !plist || agw_marks(run, piece_of, n_pieces, group, &windows) ||
        agw_own_cells(run, piece_of, n_pieces, n_source, group, &windows) || agw_frames(run, piece_of, n_pieces, group, motion, windows.own, &windows, round)) goto done;
    for (int sweep = 1; sweep <= ASM_GJ_CRUMB_SWEEPS; sweep++) {
    memset(count, 0, (n_pieces+1)*sizeof *count); memset(garea, 0, (n_pieces+1)*sizeof *garea); memset(pcount, 0, (n_pieces+1)*sizeof *pcount);
    for (size_t p = 0; p < n_pieces; p++) pcount[group[p]]++;            /* each group's pieces (a crumb's move) */
    pfirst[0] = 0; for (size_t p = 0; p < n_pieces; p++) pfirst[p+1] = pfirst[p]+pcount[p];
    memcpy(fill, pfirst, n_pieces*sizeof *fill);
    for (size_t p = 0; p < n_pieces; p++) plist[fill[group[p]]++] = p;
    for (size_t c = 0; c < nc; c++) if (piece_of[c] >= 0 && AsmChart_registered(run->charts+c)) {
        size_t g = group[piece_of[c]]; count[g]++; garea[g] += run->charts[c].area3d;
    }
    first[0] = 0; for (size_t p = 0; p < n_pieces; p++) first[p+1] = first[p]+count[p];
    memcpy(fill, first, n_pieces*sizeof *fill);
    for (size_t c = 0; c < nc; c++) if (piece_of[c] >= 0 && AsmChart_registered(run->charts+c)) members[fill[group[piece_of[c]]]++] = c;
    size_t n_crumbs = 0;
    for (size_t p = 0; p < n_pieces; p++) if (count[p] && group[p] == p && garea[p] <= agj_crumb_max_area) n_crumbs++;
    if (n_crumbs > cap_crumbs) {
        free(crumbs); free(props); cap_crumbs = n_crumbs;
        crumbs = malloc(cap_crumbs*sizeof *crumbs); props = calloc(cap_crumbs, sizeof *props);
        if (!crumbs || !props) goto done;
    }
    if (!n_crumbs) break;
    n_crumbs = 0;
    for (size_t p = 0; p < n_pieces; p++) if (count[p] && group[p] == p && garea[p] <= agj_crumb_max_area) crumbs[n_crumbs++] = p;
    if (agj_hash_build(run, piece_of, group, n_source, hash, 1)) goto done;   /* (gw3) compact: no points are added after it */
    int bad = 0; long ln = (long)n_crumbs, q = 0;
#pragma omp parallel num_threads(alf_threads())
    {
        AgjCrumbBuf own = {0}, place = {0}, fs = {0}, fu = {0}; size_t *tg = NULL, *tn = NULL, tcap = 0;
#pragma omp for schedule(dynamic, 64)
        for (q = 0; q < ln; q++) {
            if (bad) continue;
            size_t g = crumbs[q];
            if (agj_crumb_eval(run, members+first[g], count[g], g, garea, hash, &own, &place, &fs, &fu, &tg, &tn, &tcap, props+q)) {
#pragma omp atomic
                bad |= 1;
            }
        }
        free(own.v); free(place.v); free(fs.v); free(fu.v); free(tg); free(tn);
    }
    if (bad) goto done;
    /* the merges, in crumb order: a crumb's pieces into its target's group, its charts by the motion */
    size_t joined_now = 0;
    for (int k2 = 0; k2 < AGJ_CRUMB_KINDS; k2++) if (k2 != AGJ_CRUMB_JOINED) cs->verdict[k2] = 0;   /* the last sweep's refusals */
    for (size_t k = 0; k < n_crumbs; k++) {
        AgjCrumbProp *pr = props+k; size_t g = pr->crumb;
        if (pr->verdict == AGJ_CRUMB_JOINED && windows.windows) {     /* (2026-12-25) */
            int no = agw_crumb_refused(&windows, run, members+first[g], count[g], n_source, g, pr->target, &pr->t); if (no < 0) goto done;
            if (no) pr->verdict = AGJ_CRUMB_COVERED;
        }
        if (sweep == 1) {
            cs->crumbs++; cs->area += pr->area;
            for (size_t m = 0; m < count[g]; m++) cs->vertices += run->charts[members[first[g]+m]].nv;
        }
        cs->verdict[pr->verdict]++; joined_now += pr->verdict == AGJ_CRUMB_JOINED;
        if (pr->target != SIZE_MAX && ledger &&
            /* the crumb's row: records = its vertices touching the target in plane, rms / rms_mirror = the taken motion's and
             * the other handedness's, unimodal_vox = the target's local isometry rms, unimodal_deg = its points' smaller
             * spread, overlap_cells = the directions (of 12) its points surround the crumb from, b_cells = those points,
             * theta/tx/ty = the crumb's motion (layer_off: 1 reflected), extent_vox = the crumb's area */
            fprintf(ledger, "%d,%zu,%zu,%zu,%.4f,%.4f,%.4f,%.4f,%d,%zu,%.6f,%.4f,%.4f,%s,-,0,0,0,0,0,0,0,0,0,-,0,0,0,0,0,0,0,0,0,0,0,-1,%d,-1,%.4f\n",
                    round+sweep-1, g, pr->target, pr->touched, isfinite(pr->rms) ? pr->rms : -1.0, isfinite(pr->rms_m) ? pr->rms_m : -1.0,
                    isfinite(pr->local_rms) ? pr->local_rms : -1.0, pr->spread, pr->surround, pr->points, atan2(pr->t.s, pr->t.c)*180/AGJ_PI,
                    pr->t.tx, pr->t.ty, agj_crumb_name[pr->verdict], pr->t.m, pr->area) < 0) goto done;
        if (pr->verdict != AGJ_CRUMB_JOINED) continue;
        size_t tgt = pr->target;
        agw_merge(&windows, tgt, g);
        for (size_t m = 0; m < count[g]; m++) {
            AsmChart *ch = run->charts+members[first[g]+m]; if (!ch->placed_uv) continue;
            for (size_t v = 0; v < ch->nv; v++) { double p[2] = {ch->placed_uv[2*v], ch->placed_uv[2*v+1]}; agj_apply(&pr->t, p, ch->placed_uv+2*v); }
        }
        for (size_t m = pfirst[g]; m < pfirst[g]+pcount[g]; m++) {   /* g's own pieces (its list from the pass's start) */
            size_t p = plist[m]; motion[p] = agj_compose(&pr->t, motion+p); group[p] = tgt;
        }
        if (gver) gver[tgt]++;
        cs->area_joined += pr->area; cs->mirrored_joined += (size_t)pr->t.m; cs->islands_joined += (size_t)pr->island;
    }
    cs->sweeps = (size_t)sweep;
    fprintf(stderr, "[grow join] crumb pass sweep %d: %zu crumbs, %zu joined\n", sweep, n_crumbs, joined_now);
    if (!joined_now) break;
    }
    rc = 0;
done:
    cs->seconds = ves_clock_sec()-t0; agw_free(&windows);
    free(count); free(first); free(members); free(fill); free(crumbs); free(garea); free(props); free(pcount); free(pfirst); free(plist);
    return rc;
}

/* The crumb pass on crumbs around a 61 x 61 sheet (its layout turned 20 deg and moved), each its own piece and layout
 * (turned and moved its own way): IN-PLANE beside the sheet's edge -> joined, its layout continuing the sheet's to a
 * hundredth of a vox; the same 5 vox over the sheet -> not joined; beside it wound the other way (its layout mirrored)
 * -> joined by a reflected motion, continuing the sheet the same; a sub-voxel SLIVER beside the edge (two needles, its
 * own plane meaningless) -> joined; one lying ON the sheet -> a duplicate.  The sheet never moves. */
static int agj_selftest_crumbs(void)
{
    enum { K = 61, C = 6, N = 6 };
    int fails = 0;
    const double area_was = agj_crumb_max_area; agj_crumb_max_area = 1000.0;   /* the test's own crumb size */
    Arena_T arena = Arena_new();
    AsmChart ch[N];
    agj_test_grid(arena, ch+0, K, 20, 0, 0, 20*AGJ_PI/180, 1, 1, 300, -40);              /* the sheet: x, y in [0, 60] */
    agj_test_grid(arena, ch+1, C, 20, 10, 61, -75*AGJ_PI/180, 1, 1, 900, 700);           /* beside its x = 60 edge */
    agj_test_grid(arena, ch+2, C, 25, 10, 30, 10*AGJ_PI/180, 1, 1, -500, 200);           /* 5 vox over its middle */
    agj_test_grid(arena, ch+3, C, 20, 40, 61, 33*AGJ_PI/180, 1, 1, 70, 1200);            /* beside, wound the other way */
    for (size_t v = 0; v < ch[3].nv; v++) ch[3].placed_uv[2*v] = -ch[3].placed_uv[2*v];
    for (size_t q = 0; q < ch[3].nf; q++) { int32_t x = ch[3].faces[3*q+1]; ch[3].faces[3*q+1] = ch[3].faces[3*q+2]; ch[3].faces[3*q+2] = x; }
    agj_test_grid(arena, ch+4, C, 20, 20.3f, 20.4f, 50*AGJ_PI/180, 1, 1, 4000, 4000);    /* on the sheet */
    agj_test_grid(arena, ch+5, 2, 20, 50, 60.4f, 0, 1, 1, -2000, 900);                   /* a sliver: 2 x 2 grid, squashed */
    for (size_t v = 0; v < ch[5].nv; v++) {                     /* 0.3 vox across x, 5 vox along y (both 3-D and layout) */
        ch[5].xyz[3*v+2] = 60.4f+0.3f*(float)(v%2); ch[5].xyz[3*v+1] = 50.0f+5.0f*(float)(v/2);
        ch[5].placed_uv[2*v] = -2000+0.3*(double)(v%2); ch[5].placed_uv[2*v+1] = 900+5.0*(double)(v/2);
    }
    for (int c = 0; c < N; c++) {
        double a = 0;
        for (size_t f = 0; f < ch[c].nf; f++) {
            const float *p = ch[c].xyz+3*(size_t)ch[c].faces[3*f], *s = ch[c].xyz+3*(size_t)ch[c].faces[3*f+1], *t = ch[c].xyz+3*(size_t)ch[c].faces[3*f+2];
            double e1[3] = {s[0]-p[0], s[1]-p[1], s[2]-p[2]}, e2[3] = {t[0]-p[0], t[1]-p[1], t[2]-p[2]};
            double x = e1[1]*e2[2]-e1[2]*e2[1], y = e1[2]*e2[0]-e1[0]*e2[2], z = e1[0]*e2[1]-e1[1]*e2[0];
            a += 0.5*sqrt(x*x+y*y+z*z);
        }
        ch[c].area3d = a;
    }
    AsmRun run; memset(&run, 0, sizeof run); run.arena = arena; run.charts = ch; run.n_charts = N;
    int32_t piece_of[N]; size_t group[N]; uint32_t gver[N]; AgjMotion motion[N];
    for (int p = 0; p < N; p++) { piece_of[p] = p; group[p] = (size_t)p; gver[p] = 0; motion[p] = agj_identity(); }
    double sheet0[2] = {ch[0].placed_uv[0], ch[0].placed_uv[1]};
    ApgHash hash; memset(&hash, 0, sizeof hash);
    AgjCrumbStats cs;
    if (agj_crumb_pass(&run, piece_of, N, N, group, motion, gver, &hash, NULL, 7, &cs)) fails++;
    if (group[0] != 0 || group[1] != 0 || group[2] != 2 || group[3] != 0 || group[4] != 4 || group[5] != 0) fails++;
    if (cs.verdict[AGJ_CRUMB_JOINED] != 3 || cs.mirrored_joined != 1 || cs.verdict[AGJ_CRUMB_DUPLICATE] != 1 ||
        cs.verdict[AGJ_CRUMB_STACKED]+cs.verdict[AGJ_CRUMB_NONE] != 1) fails++;
    if (ch[0].placed_uv[0] != sheet0[0] || ch[0].placed_uv[1] != sheet0[1]) fails++;
    /* each joined crumb continues the sheet's layout: its vertex at 3-D (y, x) lies where the sheet's map puts that point */
    double c20 = cos(20*AGJ_PI/180), s20 = sin(20*AGJ_PI/180), worst = 0;
    int joined[3] = {1, 3, 5};
    for (int j = 0; j < 3; j++) {
        const AsmChart *x = ch+joined[j];
        for (size_t v = 0; v < x->nv; v++) {
            double xx = x->xyz[3*v+2], yy = x->xyz[3*v+1], u = c20*xx-s20*yy+300, w = s20*xx+c20*yy-40;
            worst = fmax(worst, hypot(x->placed_uv[2*v]-u, x->placed_uv[2*v+1]-w));
        }
    }
    if (!(worst < 0.01)) fails++;
    if (motion[1].m || !motion[3].m || motion[0].m) fails++;
    fprintf(stderr, "[grow join selftest] crumbs: %zu crumbs, %zu joined (%zu by a reflection; continuing the sheet to %.2e vox), %zu stacked "
                    "or alone, %zu duplicates -> %d failure(s)\n", cs.crumbs, cs.verdict[AGJ_CRUMB_JOINED], cs.mirrored_joined, worst,
            cs.verdict[AGJ_CRUMB_STACKED]+cs.verdict[AGJ_CRUMB_NONE], cs.verdict[AGJ_CRUMB_DUPLICATE], fails);
    apg_hash_free(&hash); Arena_dispose(&arena);
    agj_crumb_max_area = area_was;
    return fails;
}

/* An ISLAND: a sheet of eight 20-vox squares around a 20-vox hole (one layout map over all of them, turned 35 deg and
 * moved), a 5 x 5 vox crumb in the middle of the hole (8 vox from its rim: no touch) with its own layout -> joined, its
 * layout continuing the sheet's map to a hundredth of a vox; the same crumb 5 vox over the hole -> not joined. */
static int agj_selftest_crumb_island(void)
{
    enum { S = 8, N = S+2 };
    int fails = 0;
    const double area_was = agj_crumb_max_area; agj_crumb_max_area = 1000.0;   /* the test's own crumb size */
    Arena_T arena = Arena_new();
    AsmChart ch[N];
    const double th = 35*AGJ_PI/180, ct = cos(th), st = sin(th), T[2] = {-700, 250};
    int k = 0;
    for (int j = 0; j < 3; j++) for (int i = 0; i < 3; i++) {
        if (i == 1 && j == 1) continue;                            /* the hole */
        double x0 = 20.0*i, y0 = 20.0*j;
        agj_test_grid(arena, ch+k, 21, 20, (float)y0, (float)x0, th, 1, 1, ct*x0-st*y0+T[0], st*x0+ct*y0+T[1]); k++;
    }
    agj_test_grid(arena, ch+S, 6, 20, 28, 28, -110*AGJ_PI/180, 1, 1, 5000, -3000);         /* the island */
    agj_test_grid(arena, ch+S+1, 6, 25, 28, 28, 70*AGJ_PI/180, 1, 1, -5000, 3000);         /* 5 vox over the hole */
    for (int c = 0; c < N; c++) {
        double a = 0;
        for (size_t f = 0; f < ch[c].nf; f++) {
            const float *p = ch[c].xyz+3*(size_t)ch[c].faces[3*f], *s = ch[c].xyz+3*(size_t)ch[c].faces[3*f+1], *t = ch[c].xyz+3*(size_t)ch[c].faces[3*f+2];
            double e1[3] = {s[0]-p[0], s[1]-p[1], s[2]-p[2]}, e2[3] = {t[0]-p[0], t[1]-p[1], t[2]-p[2]};
            double x = e1[1]*e2[2]-e1[2]*e2[1], y = e1[2]*e2[0]-e1[0]*e2[2], z = e1[0]*e2[1]-e1[1]*e2[0];
            a += 0.5*sqrt(x*x+y*y+z*z);
        }
        ch[c].area3d = a;
    }
    AsmRun run; memset(&run, 0, sizeof run); run.arena = arena; run.charts = ch; run.n_charts = N;
    int32_t piece_of[N]; size_t group[3] = {0, 1, 2}; uint32_t gver[3] = {0, 0, 0}; AgjMotion motion[3];
    for (int c = 0; c < N; c++) piece_of[c] = c < S ? 0 : c-S+1;
    for (int p = 0; p < 3; p++) motion[p] = agj_identity();
    ApgHash hash; memset(&hash, 0, sizeof hash);
    AgjCrumbStats cs;
    if (agj_crumb_pass(&run, piece_of, 3, N, group, motion, gver, &hash, NULL, 7, &cs)) fails++;
    if (group[1] != 0 || group[2] != 2 || cs.islands_joined != 1 || cs.verdict[AGJ_CRUMB_JOINED] != 1) fails++;
    double worst = 0;
    for (size_t v = 0; v < ch[S].nv; v++) {
        double x = ch[S].xyz[3*v+2], y = ch[S].xyz[3*v+1], u = ct*x-st*y+T[0], w = st*x+ct*y+T[1];
        worst = fmax(worst, hypot(ch[S].placed_uv[2*v]-u, ch[S].placed_uv[2*v+1]-w));
    }
    if (!(worst < 0.01) || motion[1].m) fails++;
    fprintf(stderr, "[grow join selftest] crumb island: %zu joined (%zu islands; continuing the sheet to %.2e vox), the crumb over the hole "
                    "%s -> %d failure(s)\n", cs.verdict[AGJ_CRUMB_JOINED], cs.islands_joined, worst, group[2] == 2 ? "kept apart" : "JOINED", fails);
    apg_hash_free(&hash); Arena_dispose(&arena);
    agj_crumb_max_area = area_was;
    return fails;
}
