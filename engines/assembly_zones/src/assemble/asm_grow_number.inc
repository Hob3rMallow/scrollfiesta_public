/* asm_grow_number.inc -- may two groups of the grow step be one sheet by the layout's own count of turns?
 * (2026-12-26, vesuvius-c-a0; EXPERIMENT, off by default)
 *
 * Why: the grow step judges a pair at its contact.  The layout has weighed much more: there every patch has a turn number (layer_place.csv: one solve over all joins and all pairs
 * of patches measured over each other), and no join of the layout contradicts it.  On the PHerc0139 full box (214,750 joins of rounds 0 to 5, judged afterwards by three published
 * numberings) the two sides had the same number at 28,605 right joins and 349 wrong ones, and different numbers at 2,258 right joins and 1,918 wrong ones.  Among the right ones of
 * the latter: a region that the layout counted one turn off as a whole.  There the two sheets meet on one layer over a long way, which wrong pairs do not: of the 239 joins against the
 * numbers with 100 or more facing rim points on one layer, 14 were wrong.
 *
 * How: at the contact each side is spoken for by the numbered patch nearest to it, one of the piece that made the contact.  Two patches a and b side by side in one sheet have
 * number[b]-number[a]+sense*(whole turns of the angle about the axis from a to b) = 0; the sense is read off the layout's own joins.  A join against the numbers is made only when
 * at least `places` rim squares of the common border (asm_grow_border.inc) lie on one layer.  The number only withholds: it makes no join, and a pair with a side that has none is
 * judged as before.  A piece without a number takes the one of the group that it is joined to, so a crumb between two sheets hides nothing.
 *
 * VESUVIUS_GJ_NUMBER=places, or "measure" (nothing is refused); unset or 0 = off, anything else stops the run.  The tables are those beside the layout's proposal.asr.
 * grow_numbers.csv has a row for every pair against the numbers that all other gates let through. */

#define AGN_AGREE .99            /* the share of the layout's joins that must keep the numbers, else the tables are not this layout's */
enum { AGN_UNASKED, AGN_NONE, AGN_SAME, AGN_OTHER };

typedef struct AgnAsk { int says; int32_t chart[2], off; } AgnAsk;   /* the patches that spoke (-1: none); how many turns apart they put the two sides */

typedef struct AgnTable {
    size_t n;                    /* the layout's patches */
    int32_t *number; double *turn; uint8_t *known;   /* the number; the mean angle about the axis in turns (NAN: none); 1 by the layout, 2 taken over in this round, 0 none */
    uint8_t *bare;               /* by group: nobody in it has a number */
    int sense;
} AgnTable;

static AgnTable agn; static int agn_on; static size_t agn_least;   /* the switch: on; the squares that a join against the numbers needs, 0: only measure */
static char agn_folder[2048], agn_axis[2048];
static size_t agn_same, agn_none, agn_against, agn_refused; static FILE *agn_csv;

/* 0, or -1 for a value that means nothing */
static int agn_read(const char *env)
{
    long n = 0; int a = 0; agn_on = 0; agn_least = 0; if (!env || !*env || !strcmp(env, "0")) return 0;
    if (!strcmp(env, "measure")) { agn_on = 1; return 0; }
    if (sscanf(env, "%ld%n", &n, &a) != 1 || env[a] || n < 1 || n > 1000000000) return -1;
    agn_on = 1; agn_least = (size_t)n; return 0;
}

/* the file `name` beside the layout `input` */
static int agn_beside(const char *input, const char *name, char *path, size_t len)
{
    size_t cut = 0; for (size_t k = 0; input && input[k]; k++) if (input[k] == '/' || input[k] == '\\') cut = k+1;
    const int n = snprintf(path, len, "%.*s%s", (int)cut, input ? input : "", name); return n < 0 || (size_t)n >= len ? -1 : 0;
}

/* at the start of a case, before anything is laid out: the switch, and whether the tables are there */
static int agn_start(const char *input, const char *axis)
{
    if (agn_read(getenv("VESUVIUS_GJ_NUMBER"))) { fprintf(stderr, "[grow join] VESUVIUS_GJ_NUMBER=%s is neither a number of squares nor \"measure\"\n", getenv("VESUVIUS_GJ_NUMBER")); return -1; }
    if (!agn_on) return 0;
    if (agn_beside(input, "", agn_folder, sizeof agn_folder) || !axis || snprintf(agn_axis, sizeof agn_axis, "%s", axis) >= (int)sizeof agn_axis) return -1;
    char path[2100]; if (agn_beside(input, "layer_place.csv", path, sizeof path)) return -1;
    FILE *f = fopen(path, "rb"); if (!f) { fprintf(stderr, "[grow join] VESUVIUS_GJ_NUMBER needs the layout's numbers, and %s is not there\n", path); return -1; }
    fclose(f); return 0;
}

static void agn_free(void) { free(agn.number); free(agn.turn); free(agn.known); free(agn.bare); memset(&agn, 0, sizeof agn); }

/* the mean angle of a patch about the axis, in turns; NAN when it has none (a patch around the axis itself) */
static double agn_angle(const AsmChart *C, const AlaAxis *ax)
{
    double sc = 0, ss = 0; size_t n = 0; if (!C->xyz) return NAN;
    for (size_t v = 0; v < C->nv; v += 4) {
        double cy = 0, cx = 0; ala_axis_at(ax, C->xyz[3*v], &cy, &cx); const double g = atan2((double)C->xyz[3*v+1]-cy, (double)C->xyz[3*v+2]-cx); sc += cos(g); ss += sin(g); n++;
    }
    return n && hypot(sc, ss) > .1*(double)n ? atan2(ss, sc)/(2*ALA_PI) : NAN;
}

/* a join of the layout: one that made a piece, or one that was opened to cut a sheet into windows */
static int agn_joined(const AsmRelation *r, size_t n)
{ return r->a >= 0 && r->b >= 0 && r->a != r->b && (size_t)r->a < n && (size_t)r->b < n && ((r->flags & ASM_REL_WINDOW) || AsmField_relation_required(r)); }

/* The two tables.  layer_place.csv gives 0 to patches on turn 0 and to those that nothing joins: the latter have no number.  A patch that the layout cut off another one
 * (layer_split_children.csv) and that has no row of its own speaks with that one's number and angle.  0, or -1. */
static int agn_tables(const AsmRun *run, const char *folder, size_t *own, size_t *cut_off)
{
    char path[2100], line[1024]; size_t n = agn.n, at = 0; int bad = 0; *own = *cut_off = 0;
    uint8_t *tied = calloc(n ? n : 1, 1); if (!tied) return -1;
    for (size_t i = 0; i < run->n_rels; i++) if (agn_joined(run->rels+i, n)) tied[run->rels[i].a] = tied[run->rels[i].b] = 1;
    snprintf(path, sizeof path, "%slayer_place.csv", folder); FILE *f = fopen(path, "rb");
    if (!f || !fgets(line, sizeof line, f) || strncmp(line, "chart,number,", 13)) bad = 1;
    while (!bad && fgets(line, sizeof line, f)) {
        size_t c = 0; long k = 0; at++; if (sscanf(line, "%zu,%ld,", &c, &k) != 2 || k < -1000000 || k > 1000000) { bad = 1; break; }
        if (c >= n) continue;                                               /* a patch that this run does not have */
        if ((!k && !tied[c]) || !isfinite(agn.turn[c])) { agn.known[c] = 3; continue; }   /* its row says that it has none */
        agn.number[c] = (int32_t)k; agn.known[c] = 1; ++*own;
    }
    if (f) fclose(f);
    free(tied); if (bad || !*own) { fprintf(stderr, "[grow join] %s: %s (line %zu)\n", path, bad ? "not a table chart,number,area" : "no number for any patch of this layout", at+1); return -1; }
    snprintf(path, sizeof path, "%slayer_split_children.csv", folder); f = fopen(path, "rb");
    if (f && fgets(line, sizeof line, f)) while (fgets(line, sizeof line, f)) {
        size_t c = 0, p = 0; if (sscanf(line, "%zu,%zu,", &c, &p) != 2 || c >= n || p >= n || agn.known[c] || agn.known[p] != 1) continue;
        agn.number[c] = agn.number[p]; agn.turn[c] = agn.turn[p]; agn.known[c] = 1; ++*cut_off;
    }
    if (f) fclose(f);
    for (size_t c = 0; c < n; c++) if (agn.known[c] == 3) agn.known[c] = 0;
    return 0;
}

/* The numbers of the run's first n patches, once a run.  0, or -1: no tables, or tables of another layout. */
static int agn_load(const AsmRun *run, size_t n)
{
    agn_free(); agn_same = agn_none = agn_against = agn_refused = 0; if (!agn_on) return 0;
    Arena_T arena = Arena_new(); AlaAxis ax; size_t own = 0, cut_off = 0, joins = 0, keep[2] = {0, 0}; int rc = -1;
    agn.n = n; agn.number = calloc(n ? n : 1, sizeof *agn.number); agn.turn = malloc((n ? n : 1)*sizeof *agn.turn); agn.known = calloc(n ? n : 1, 1);
    if (!agn.number || !agn.turn || !agn.known) goto done;
    if (ala_axis_load(arena, agn_axis, &ax)) { fprintf(stderr, "[grow join] VESUVIUS_GJ_NUMBER: no axis in %s\n", agn_axis); goto done; }
    {
        long ln = (long)n, c = 0;
#pragma omp parallel for schedule(dynamic, 256) num_threads(alf_threads())
        for (c = 0; c < ln; c++) agn.turn[c] = agn_angle(run->charts+c, &ax);
    }
    if (agn_tables(run, agn_folder, &own, &cut_off)) goto done;
    for (size_t i = 0; i < run->n_rels; i++) {
        const AsmRelation *r = run->rels+i; if (!agn_joined(r, n) || !agn.known[r->a] || !agn.known[r->b]) continue;
        const long d = (long)agn.number[r->b]-agn.number[r->a], w = lround(agn.turn[r->b]-agn.turn[r->a]); joins++; keep[0] += d+w == 0; keep[1] += d-w == 0;
    }
    agn.sense = keep[1] > keep[0] ? -1 : 1; const size_t most = keep[1] > keep[0] ? keep[1] : keep[0];
    fprintf(stderr, "[grow join] turn numbers: %zu of the layout's %zu patches have one, %zu more by the patch they were cut off; %zu of %zu joins of the layout keep them (sense %+d)\n",
            own, n, cut_off, most, joins, agn.sense);
    if ((double)most < AGN_AGREE*(double)joins) { fprintf(stderr, "[grow join] VESUVIUS_GJ_NUMBER: these are not this layout's numbers\n"); goto done; }
    if (agn_least) fprintf(stderr, "[grow join] a join against the numbers needs %zu squares of common border on one layer (VESUVIUS_GJ_NUMBER)\n", agn_least);
    else fprintf(stderr, "[grow join] joins against the numbers are only listed (VESUVIUS_GJ_NUMBER=measure)\n");
    rc = 0;
done:
    Arena_dispose(&arena); if (rc) agn_free();
    return rc;
}

/* the number that patch c has when it lies in one sheet with patch b, less than half a turn from it */
static int32_t agn_follow(int32_t b, size_t c) { return agn.number[b]-(int32_t)(agn.sense*lround(agn.turn[c]-agn.turn[b])); }

/* At the start of a round's joins: which groups have nobody with a number; in the others a patch without one takes it from the nearest patch of its group that has one.  Made
 * anew from the layout's numbers every round, so a run that is resumed there finds the same.  chart_box: every patch's box in its group's frame.  0, or -1 out of memory. */
static int agn_round(const int32_t *piece_of, size_t n_pieces, const size_t *group, const double *chart_box)
{
    if (!agn_on) return 0;
    const size_t n = agn.n; size_t known = 0, ask = 0; int rc = -1; free(agn.bare); agn.bare = malloc(n_pieces+1);
    size_t *first = calloc(n_pieces+2, sizeof *first), *who = malloc((n+1)*sizeof *who), *todo = malloc((n+1)*sizeof *todo); double *at = malloc(2*(n+1)*sizeof *at); int32_t *from = malloc((n+1)*sizeof *from);
    if (!agn.bare || !first || !who || !todo || !at || !from) goto done;
    memset(agn.bare, 1, n_pieces+1);
    for (size_t c = 0; c < n; c++) {
        if (agn.known[c] == 2) agn.known[c] = 0;
        if (piece_of[c] < 0 || !agn.known[c]) continue;
        const size_t g = group[piece_of[c]]; agn.bare[g] = 0; first[g+2]++; known++;
    }
    for (size_t g = 0; g < n_pieces; g++) first[g+2] += first[g+1];           /* first[g+1]: where the next of g goes; in the end first[g]..first[g+1] is g */
    for (size_t c = 0; c < n; c++) {
        if (piece_of[c] < 0) continue;
        const size_t g = group[piece_of[c]]; const double *b = chart_box+4*c;
        if (agn.known[c]) { const size_t k = first[g+1]++; who[k] = c; at[2*k] = (b[0]+b[1])/2; at[2*k+1] = (b[2]+b[3])/2; }
        else if (!agn.bare[g] && isfinite(agn.turn[c]) && b[0] <= b[1]) todo[ask++] = c;
    }
    {
        long ln = (long)ask, q = 0;
#pragma omp parallel for schedule(dynamic, 64) num_threads(alf_threads())
        for (q = 0; q < ln; q++) {
            const size_t c = todo[q], g = group[piece_of[c]]; const double x = (chart_box[4*c]+chart_box[4*c+1])/2, y = (chart_box[4*c+2]+chart_box[4*c+3])/2; double least = INFINITY; from[q] = -1;
            for (size_t k = first[g]; k < first[g+1]; k++) { const double u = at[2*k]-x, v = at[2*k+1]-y, d = u*u+v*v; if (d < least) { least = d; from[q] = (int32_t)who[k]; } }
        }
    }
    for (size_t q = 0; q < ask; q++) if (from[q] >= 0) { agn.number[todo[q]] = agn_follow(from[q], todo[q]); agn.known[todo[q]] = 2; }
    rc = 0;
done:
    free(first); free(who); free(todo); free(at); free(from); return rc;
}

/* the numbered patch of a piece nearest to the point (x, y) of its group's frame, -1: none */
static int32_t agn_near(size_t piece, double x, double y, const double *chart_box)
{
    int32_t best = -1; double least = INFINITY;
    for (size_t k = agj_member_index.start[piece]; k < agj_member_index.start[piece+1]; k++) {
        const size_t c = agj_member_index.list[k]; if (c >= agn.n || !agn.known[c]) continue;
        const double *b = chart_box+4*c, u = (b[0]+b[1])/2-x, v = (b[2]+b[3])/2-y, d = u*u+v*v; if (d < least) { least = d; best = (int32_t)c; }
    }
    return best;
}

/* what the numbers say of a pair: pieces pa and pb of groups ga and gb, which touch at the n points qa of ga's frame = qb of gb's */
static void agn_ask(AgnAsk *k, size_t pa, size_t pb, size_t ga, size_t gb, const double *qa, const double *qb, size_t n, const double *chart_box)
{
    memset(k, 0, sizeof *k); k->chart[0] = k->chart[1] = -1; if (!agn_on || !agn.bare || !n) return;
    double x = 0, y = 0, least = INFINITY; size_t mid = 0; for (size_t i = 0; i < n; i++) { x += qa[2*i]; y += qa[2*i+1]; }
    x /= (double)n; y /= (double)n;
    for (size_t i = 0; i < n; i++) { const double u = qa[2*i]-x, v = qa[2*i+1]-y, d = u*u+v*v; if (d < least) { least = d; mid = i; } }   /* a point of the contact, not the middle of a bent one */
    if (!agn.bare[ga]) k->chart[0] = agn_near(pa, qa[2*mid], qa[2*mid+1], chart_box);
    if (!agn.bare[gb]) k->chart[1] = agn_near(pb, qb[2*mid], qb[2*mid+1], chart_box);
    k->says = AGN_NONE; if (k->chart[0] < 0 || k->chart[1] < 0) return;
    k->off = agn.number[k->chart[1]]-agn_follow(k->chart[0], (size_t)k->chart[1]); k->says = k->off ? AGN_OTHER : AGN_SAME;
}

static int agn_refuses(const AgnAsk *k, const AgbStep *border) { return agn_on && k->says == AGN_OTHER && border->level < agn_least; }

/* Groups ga and gb become one, before their lists do: when nobody in one of them has a number, its patches take it from the patch that spoke for the other. */
static void agn_merge(const AgnAsk *k, size_t ga, size_t gb)
{
    if (!agn_on || !agn.bare || agn.bare[ga] == agn.bare[gb]) return;
    const size_t g = agn.bare[ga] ? ga : gb; const int32_t from = k->chart[agn.bare[ga] ? 1 : 0]; agn.bare[ga] = agn.bare[gb] = 0; if (from < 0) return;
    for (size_t p = g; p != SIZE_MAX; p = agj_member_index.gnext[p]) for (size_t i = agj_member_index.start[p]; i < agj_member_index.start[p+1]; i++) {
        const size_t c = agj_member_index.list[i]; if (c < agn.n && !agn.known[c] && isfinite(agn.turn[c])) { agn.number[c] = agn_follow(from, c); agn.known[c] = 2; }
    }
}

/* counts a pair that all other gates let through; one against the numbers gets a row (a run resumed inside a round writes that round's rows again) */
static int agn_row(int round, int32_t pa, int32_t pb, size_t records, double rms, double extent, int made, const char *verdict, const AgnAsk *k, const AgbStep *b)
{
    if (k->says == AGN_UNASKED) return 0;
    if (made) { agn_same += k->says == AGN_SAME; agn_none += k->says == AGN_NONE; agn_against += k->says == AGN_OTHER; } else agn_refused++;
    if (k->says != AGN_OTHER || !agn_csv) return 0;
    return fprintf(agn_csv, "%d,%d,%d,%zu,%.4f,%.2f,%zu,%zu,%d,%d,%d,%d,%.4f,%.4f,%d,%zu,%zu,%zu,%.4f,%s\n", round, pa, pb, records, rms, extent, b->squares[0], b->squares[1], k->chart[0], k->chart[1],
                   agn.number[k->chart[0]], agn.number[k->chart[1]], agn.turn[k->chart[0]], agn.turn[k->chart[1]], k->off, b->border, b->rows, b->level, b->step, verdict) < 0 ? -1 : 0;
}
static int agn_open(const char *dir, int more)
{
    char path[2100]; if (agn_csv) { fclose(agn_csv); agn_csv = NULL; }
    if (!agn_on) return 0;
    snprintf(path, sizeof path, "%s/grow_numbers.csv", dir); if (!(agn_csv = fopen(path, more ? "ab" : "wb"))) return -1;
    return more || fprintf(agn_csv, "round,a,b,records,rms,extent,squares_a,squares_b,chart_a,chart_b,number_a,number_b,turn_a,turn_b,turns_apart,border_squares,places,level_squares,step,verdict\n") > 0 ? 0 : -1;
}
static int agn_close(void) { int bad = agn_csv && fclose(agn_csv); agn_csv = NULL; agn_free(); return bad ? -1 : 0; }

/* ---- unit test ---- */

/* A spiral of 24 patches, 45 degrees each: three turns, wound the way `sense` says.  The angle's cut lies between patches 3|4, 11|12 and 19|20, where the number steps up.  Patches
 * 0..11 are joined in a chain (at 3|4 by a cut between two windows), 12..22 in a second one, 23 is alone.  Patch 24 was cut off patch 9; patch 25, beside 4, has no row anywhere. */
enum { AGN_T_PATCHES = 26, AGN_T_JOINS = 21 };
typedef struct AgnTest { AsmRun run; AsmChart chart[AGN_T_PATCHES]; AsmRelation rel[AGN_T_JOINS]; float xyz[AGN_T_PATCHES][12]; int32_t number[AGN_T_PATCHES]; char folder[1100]; } AgnTest;

static void agn_test_run(AgnTest *t, int sense)
{
    memset(&t->run, 0, sizeof t->run); memset(t->chart, 0, sizeof t->chart); memset(t->rel, 0, sizeof t->rel); int nr = 0;
    for (int p = 0; p < AGN_T_PATCHES; p++) {
        const int at = p == 24 ? 9 : p == 25 ? 4 : p; const double g = sense*(at+.5)*ALA_PI/4+(p == 24 ? .02 : 0), r = 300+12*g*sense/(2*ALA_PI);   /* the angle runs with the number, or against it */
        for (int k = 0; k < 4; k++) { t->xyz[p][3*k] = (float)(10*k); t->xyz[p][3*k+1] = (float)(50+r*sin(g)); t->xyz[p][3*k+2] = (float)(70+r*cos(g)); }
        t->chart[p].id = p; t->chart[p].nv = 4; t->chart[p].xyz = t->xyz[p]; double turn = remainder(g/(2*ALA_PI), 1); t->number[p] = (int32_t)lround(sense*(g/(2*ALA_PI)-turn));
    }
    for (int p = 0; p < 22; p++) if (p != 11) { AsmRelation *q = t->rel+nr++; q->a = p; q->b = p+1; q->continuity = ASM_CONT_REQUIRED; if (p == 3) { q->continuity = 0; q->flags = ASM_REL_WINDOW|ASM_REL_DROPPED; } }
    t->run.charts = t->chart; t->run.n_charts = AGN_T_PATCHES; t->run.rels = t->rel; t->run.n_rels = (size_t)nr;
}

static int agn_test_file(const char *folder, const char *name, const char *text)
{
    char path[1200]; snprintf(path, sizeof path, "%s%s", folder, name); FILE *f = fopen(path, "wb"); if (!f) return -1;
    int bad = fputs(text, f) < 0; return fclose(f) || bad ? -1 : 0;
}

/* the table of the test's numbers, patch `off` told `by` turns wrong; patch 23 has the 0 of a patch that nothing joins */
static int agn_test_place(const AgnTest *t, int off, int by)
{
    char text[2048]; int at = snprintf(text, sizeof text, "chart,number,area\n");
    for (int p = 0; p < 24; p++) at += snprintf(text+at, sizeof text-(size_t)at, "%d,%d,10.5\n", p, p == 23 ? 0 : (int)t->number[p]+(p == off ? by : 0));
    at += snprintf(text+at, sizeof text-(size_t)at, "900,3,1\n"); return agn_test_file(t->folder, "layer_place.csv", text);
}

static int agn_selftest(void)
{
    int fails = 0, first = 0; const int on = agn_on; const size_t least = agn_least; char folder[1024]; AgnTest t; memset(&t, 0, sizeof t);
#define AGN_BAD(x) ((x) ? (first = first ? first : __LINE__, 1) : 0)
    static const char *const off[] = {NULL, "", "0"}, *const no[] = {"-3", "5,2", "5x", "x", "1.5", "2000000000", "measured"};
    for (size_t k = 0; k < sizeof off/sizeof *off; k++) fails += AGN_BAD(agn_read(off[k]) || agn_on);
    for (size_t k = 0; k < sizeof no/sizeof *no; k++) fails += AGN_BAD(!agn_read(no[k]) || agn_on);
    fails += AGN_BAD(agn_read("measure") || !agn_on || agn_least); fails += AGN_BAD(agn_read("80") || !agn_on || agn_least != 80);
    char path[1200]; fails += AGN_BAD(agn_beside("a/b\\c/x.asr", "t.csv", path, sizeof path) || strcmp(path, "a/b\\c/t.csv") || agn_beside("x.asr", "t.csv", path, sizeof path) || strcmp(path, "t.csv") || !agn_beside("a/b/x.asr", "t.csv", path, 6));
    if (ves_selftest_dir(folder, sizeof folder, "grow_number")) { fprintf(stderr, "  grow-join turn numbers: no scratch: FAIL\n"); agn_on = on; agn_least = least; return fails+1; }
    snprintf(t.folder, sizeof t.folder, "%s/", folder); snprintf(agn_folder, sizeof agn_folder, "%s/", folder); snprintf(agn_axis, sizeof agn_axis, "%s/axis.csv", folder);
    fails += AGN_BAD(agn_test_file(t.folder, "axis.csv", "z,y,x\n-100,50,70\n1000,50,70\n")); AgjMemberIndex was = agj_member_index;
    for (int sense = -1; sense <= 1; sense += 2) {
        agn_test_run(&t, sense); fails += AGN_BAD(agn_test_place(&t, -1, 0) || agn_test_file(t.folder, "layer_split_children.csv", "child,parent,kind\n24,9,trim\n3,9,trim\n25,23,trim\n77,1,trim\n"));
        fails += AGN_BAD(t.number[0] != t.number[1] || abs(t.number[20]-t.number[4]) != 2);
        if (agn_load(&t.run, AGN_T_PATCHES)) { fails += AGN_BAD(1); break; }
        fails += AGN_BAD(agn.sense != sense || agn.known[23] || agn.known[25] || !agn.known[24] || agn.number[24] != t.number[9] || agn.number[3] != t.number[3]);
        for (int p = 0; p < 23; p++) fails += AGN_BAD(!agn.known[p] || agn.number[p] != t.number[p]);
        /* pieces: 0 = patches 0..3, 1 = 4..11 with 24, 2 = 12..22, 3 = 23, 4 = 25; laid out with patch p at x = 100 p (24 beside 9, 25 beside 4) */
        int32_t piece_of[AGN_T_PATCHES]; double box[4*AGN_T_PATCHES]; size_t group[5] = {0, 1, 2, 3, 4}, start[6] = {0, 0, 0, 0, 0, 0}, list[AGN_T_PATCHES], gnext[5], n = 0; for (int p = 0; p < 5; p++) gnext[p] = SIZE_MAX;
        for (int p = 0; p < AGN_T_PATCHES; p++) {
            piece_of[p] = p < 4 ? 0 : p < 12 || p == 24 ? 1 : p < 23 ? 2 : p == 23 ? 3 : 4; const double x = p == 24 ? 900 : p == 25 ? 400 : 100*p, y = p == 24 ? 60 : p == 25 ? 80 : 0;
            box[4*p] = x-40; box[4*p+1] = x+40; box[4*p+2] = y-20; box[4*p+3] = y+20;
        }
        for (int g = 0; g < 5; g++) { start[g] = n; for (size_t p = 0; p < AGN_T_PATCHES; p++) if (piece_of[p] == g) list[n++] = p; }
        start[5] = n; agj_member_index.gnext = gnext; agj_member_index.start = start; agj_member_index.list = list;
        fails += AGN_BAD(agn_round(piece_of, 5, group, box) || agn.bare[0] || agn.bare[1] || agn.bare[2] || !agn.bare[3] || !agn.bare[4] || agn.known[23] || agn.known[25]);
        /* a contact of three points, the middle one at patch a of one side and patch b of the other */
        AgnAsk k; AgbStep b; memset(&b, 0, sizeof b); double qa[6] = {0, 0, 0, 5, 0, 9}, qb[6] = {0, 0, 0, 5, 0, 9};
#define AGN_ASK(pa, ga, a, pb, gb, b_) (qa[2] = 100.*(a)+30, qa[0] = qa[2]-44, qa[4] = qa[2]+45, qb[2] = 100.*(b_)-30, qb[0] = qb[2]-44, qb[4] = qb[2]+45, agn_ask(&k, pa, pb, ga, gb, qa, qb, 3, box))
        AGN_ASK(1, 1, 11, 2, 2, 12); fails += AGN_BAD(k.says != AGN_SAME || k.chart[0] != 11 || k.chart[1] != 12 || agn_refuses(&k, &b));      /* the next patch of the sheet, over the angle's cut */
        AGN_ASK(1, 1, 10, 2, 2, 13); fails += AGN_BAD(k.says != AGN_SAME || k.chart[0] != 10 || k.chart[1] != 13);
        AGN_ASK(1, 1, 10, 2, 2, 18); fails += AGN_BAD(k.says != AGN_OTHER || k.chart[0] != 10 || k.chart[1] != 18 || abs(k.off) != 1);         /* one turn on */
        b.level = 79; fails += AGN_BAD(!agn_refuses(&k, &b)); b.level = 80; fails += AGN_BAD(agn_refuses(&k, &b)); b.level = 0; agn_least = 0; fails += AGN_BAD(agn_refuses(&k, &b)); agn_least = 80;
        AGN_ASK(1, 1, 4, 2, 2, 19); fails += AGN_BAD(k.says != AGN_OTHER || abs(k.off) != 2);                                                   /* 1 7/8 turns on, over the cut: the second turn above */
        /* patch 23 has no number: the pair is judged as before; joined to 22 it is the next one of the sheet, and through it patch 8 is two turns away */
        AGN_ASK(1, 1, 8, 3, 3, 23); fails += AGN_BAD(k.says != AGN_NONE || k.chart[0] != 8 || k.chart[1] != -1 || agn_refuses(&k, &b));
        AGN_ASK(2, 2, 22, 3, 3, 23); fails += AGN_BAD(k.says != AGN_NONE || k.chart[0] != 22); agn_merge(&k, 2, 3); gnext[2] = 3; group[3] = 2;
        fails += AGN_BAD(agn.bare[2] || agn.bare[3] || agn.known[23] != 2 || agn.number[23] != t.number[23]);
        AGN_ASK(1, 1, 8, 3, 2, 23); fails += AGN_BAD(k.says != AGN_OTHER || k.chart[1] != 23 || abs(k.off) != 2 || !agn_refuses(&k, &b));
        /* two loose patches joined first, then to a sheet: both have its number; the next round finds the same from the layout alone */
        size_t apart[5] = {0, 1, 2, 3, 4}; gnext[2] = SIZE_MAX; fails += AGN_BAD(agn_round(piece_of, 5, apart, box) || agn.known[23] || !agn.bare[3]);
        AGN_ASK(3, 3, 23, 4, 4, 4); fails += AGN_BAD(k.says != AGN_NONE || k.chart[0] != -1 || k.chart[1] != -1); agn_merge(&k, 3, 4); gnext[3] = 4; fails += AGN_BAD(!agn.bare[3] || !agn.bare[4]);
        AGN_ASK(0, 0, 3, 3, 3, 23); fails += AGN_BAD(k.says != AGN_NONE || k.chart[0] != 3); agn_merge(&k, 0, 3);
        fails += AGN_BAD(agn.bare[3] || agn.known[25] != 2 || agn.number[25] != t.number[25] || agn.known[23] != 2);
#undef AGN_ASK
        size_t one[5] = {0, 1, 2, 3, 0}; fails += AGN_BAD(agn_round(piece_of, 5, one, box) || agn.known[25] != 2 || agn.number[25] != t.number[25] || agn.known[23] || agn.bare[0]);
        box[4*25] = INFINITY; box[4*25+1] = -INFINITY; fails += AGN_BAD(agn_round(piece_of, 5, one, box) || agn.known[25]);             /* a patch outside the layout */
    }
    agj_member_index = was; agn_test_run(&t, 1);
    fails += AGN_BAD(agn_test_place(&t, 9, 1) || !agn_load(&t.run, AGN_T_PATCHES) || agn.n);                                           /* numbers that the layout's joins do not keep */
    fails += AGN_BAD(agn_test_file(t.folder, "layer_place.csv", "chart,number,area\n0,1,2\n1,x,2\n") || !agn_load(&t.run, AGN_T_PATCHES)); fails += AGN_BAD(agn_test_file(t.folder, "layer_place.csv", "") || !agn_load(&t.run, AGN_T_PATCHES));
    fails += AGN_BAD(agn_test_file(t.folder, "layer_place.csv", "chart,number,area\n900,1,2\n") || !agn_load(&t.run, AGN_T_PATCHES));
    snprintf(path, sizeof path, "%slayer_place.csv", t.folder); remove(path); fails += AGN_BAD(!agn_load(&t.run, AGN_T_PATCHES)); agn_on = 0; fails += AGN_BAD(agn_load(&t.run, AGN_T_PATCHES) || agn.n);
#undef AGN_BAD
    agn_free(); agn_same = agn_none = agn_against = agn_refused = 0; agn_on = on; agn_least = least; agn_folder[0] = agn_axis[0] = 0; if (!fails) ves_selftest_clean(folder);
    fprintf(stderr, "  grow-join turn numbers (VESUVIUS_GJ_NUMBER): the switch and the tables; three turns of a sheet wound either way, across the angle's cut; pieces that take a number over: %s (%d failed, the first at line %d)\n",
            fails ? "FAIL" : "ok", fails, first);
    return fails;
}
