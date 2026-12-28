/* asm_layer_firm.inc -- (2026-12-25, vesuvius-c-a0; EXPERIMENT, off by default) a free solve that ends outside the chart certificate goes on instead of
 * starting again.
 *
 * The free solve of a group takes 6 to 10 full steps.  Its result is often refused for a handful of faces: at 32^3 cubes for 1 to 113 of them, 0.02% of the
 * area at most, nearly all on a chart's border, with every seam closed (note of 2026-10-29 in ala_source_solve_work).  The record then hands over to the
 * guarded solve, whose every step ends where the first face of the group meets its bound: 64 steps at a hundredth of their length on a sheet of a million
 * vertices, and the seams that are open at the end are dropped.
 *
 * Here such faces weigh more from then on and the free solve goes on from where it stands, the rule the engine uses for single pieces outside the certificate
 * (ala_free_solve_work): weights only grow, a sliver counts as a face of the mean area.  The distortion goes to the faces around, which have room for it.
 * When every chart passes, the layout stands; a seam that is open in it is open for good, since nothing holds the solve back.
 *
 * VESUVIUS_LAYER_FIRM=n: at most n rounds; 0 = off, the record.  The neighbourhoods (asm_layer_blocks.inc) always work this way. */

static int ala_firm_rounds = 0;   /* read once per case */
typedef struct AlaFirmTotal { size_t groups, stood, rounds, steps; } AlaFirmTotal;
static AlaFirmTotal ala_firm_total;

static void ala_firm_read(const char *env)
{
    int n = 0, end = 0; ala_firm_rounds = 0;
    if (env && sscanf(env, "%d%n", &n, &end) == 1 && !env[end] && n > 0 && n <= 100) ala_firm_rounds = n;
}

static double ala_firm_mean(const AsmField *f)
{ double sum = 0; for (size_t t = 0; t < f->nf; t++) sum += f->metric[t].area; return f->nf ? sum/(double)f->nf : 0; }

/* The faces that keep chart c outside its certificate weigh more from now on: w[] by the field's faces.  Their number; 0: the chart passes. */
static size_t ala_firm_chart(const AsmField *f, size_t c, double mean, double *w)
{
    if (apa_chart_metric(f, c)) return 0;
    size_t t0 = f->face_offset[c], n = f->run->charts[c].nf, out = 0; double total = 0, good = 0, j[4], lo, hi, det; if (t0 == SIZE_MAX) return 1;
    for (size_t t = t0; t < t0+n; t++) { AsmField_face(f, t, f->uv, j, &lo, &hi, &det); total += f->metric[t].area; if (AsmMetric_within10(lo, hi)) good += f->metric[t].area; }
    int ten = !(fmax(f->connection_metric_ratio, AsmMetric_chart_connection_ratio(f->run->charts+c)) > 1) && good < ASM_CHART_WITHIN10_MIN_FRACTION*total;
    for (size_t t = t0; t < t0+n; t++) {
        AsmField_face(f, t, f->uv, j, &lo, &hi, &det);
        if (lo >= 1-ASM_LAYER_FIX_FACE_BAND && hi <= 1+ASM_LAYER_FIX_FACE_BAND && !(ten && !AsmMetric_within10(lo, hi))) continue;
        double least = mean > 0 ? fmax(1, mean/fmax(f->metric[t].area, 1e-12)) : 1;
        w[t] = fmin(ASM_LAYER_FIRM_FACTOR*fmax(w[t], least), ASM_LAYER_REFINE_WEIGHT_CAP*least); out++;
    }
    return out ? out : 1;
}

/* The group's free solve goes on from uv (= the field's) until every chart passes: 1, or 0 with uv where the last round left it.  st: the steps are added. */
static int ala_firm_solve(Arena_T arena, AlaSystem *plain, double *uv, const AlaQualification *q, double tolerance, AlaSlimStats *st, SparseFactor_T *shared)
{
    AsmField *f = q->field; double mean = ala_firm_mean(f), *w = ARENA_ALLOC(arena, (f->nf ? f->nf : 1)*sizeof *w); size_t fewest = SIZE_MAX; int stall = 0, passes = 0, rounds = 0; const double *kept = plain->weight;
    if (uv != f->uv || plain->nf != f->nf) return 0;
    for (size_t t = 0; t < f->nf; t++) w[t] = kept ? kept[t] : 1;
    plain->weight = w; int steps = st->iterations;
    for (;;) {
        size_t out = 0; for (size_t k = 0; k < q->count; k++) out += ala_firm_chart(f, q->charts[k], mean, w);
        passes = !out; if (passes || rounds == ala_firm_rounds) break;
        if (out < fewest) { fewest = out; stall = 0; } else if (++stall >= 3) break;
        Arena_Mark mark = Arena_save(arena); AlaSlimStats next; int rc = ala_slim_work(arena, plain, uv, ASM_LAYER_SLIM_ITERS, tolerance, &next, shared); Arena_restore(arena, mark);
        if (rc) { if (shared && *shared) Sparse_factor_free(shared); break; }
        double before = st->energy_before; steps += next.iterations; *st = next; st->energy_before = before; st->iterations = steps; rounds++;
    }
    if (f->nv >= ASM_LAYER_SLIM_LOG_VERTICES) fprintf(stderr, "[layer firm] %zu charts, %zu vertices: %d rounds, %d steps in all, %s\n", q->count, f->nv, rounds, steps, passes ? "every chart passes" : "charts are still outside");
    plain->weight = kept;
#pragma omp critical(ala_firm)
    { ala_firm_total.groups++; ala_firm_total.stood += passes != 0; ala_firm_total.rounds += (size_t)rounds; ala_firm_total.steps += (size_t)(steps > 0 ? steps : 0); }
    return passes;
}
