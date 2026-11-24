/* Research only: geometric V-cycles for a rectangular harmonic extension with a held outer boundary.
 * This does NOT handle arbitrary interior Dirichlet masks and is never called by production joins.
 * The fine operator is unchanged (4*x - four neighbours). Full weighting, bilinear prolongation,
 * two red/black Gauss-Seidel pre/post sweeps, and a TAUCS coarse solve through sparse_solve.h.
 * These constants define the experiment, not pipeline policy. */
typedef struct AgjMGLevel {
    size_t w, n;
    double *x, *b, *r, *cb, *cx;
    struct AgjMGLevel *coarse;
    SparseFactor_T factor;
} AgjMGLevel;

static int agj_mg_new(Arena_T arena, size_t w, AgjMGLevel **out)
{
    AgjMGLevel *l = ARENA_CALLOC(arena, 1, sizeof *l); *out = l;
    l->w = w; l->n = w*w;
    l->x = ARENA_CALLOC(arena, 2*l->n, sizeof *l->x);
    l->b = ARENA_CALLOC(arena, 2*l->n, sizeof *l->b);
    l->r = ARENA_CALLOC(arena, 2*l->n, sizeof *l->r);
    if (w > 9) return agj_mg_new(arena, (w+1)/2, &l->coarse);
    size_t inner = w-2, count = inner*inner, nt = 0;
    int *row = ARENA_ALLOC(arena, 3*count*sizeof *row), *col = ARENA_ALLOC(arena, 3*count*sizeof *col);
    double *a = ARENA_ALLOC(arena, 3*count*sizeof *a);
    l->cb = ARENA_ALLOC(arena, 2*count*sizeof *l->cb); l->cx = ARENA_ALLOC(arena, 2*count*sizeof *l->cx);
    for (size_t j = 0; j < inner; j++) for (size_t i = 0; i < inner; i++) {
        int v = (int)(j*inner+i); row[nt] = col[nt] = v; a[nt++] = 4;
        if (i) { row[nt] = v; col[nt] = v-1; a[nt++] = -1; }
        if (j) { row[nt] = v; col[nt] = v-(int)inner; a[nt++] = -1; }
    }
    return Sparse_factor_spd((int)count, (int)nt, row, col, a, &l->factor);
}

static void agj_mg_free(AgjMGLevel *l)
{
    if (!l) return;
    agj_mg_free(l->coarse); Sparse_factor_free(&l->factor);
}

static void agj_mg_smooth(AgjMGLevel *l)
{
    size_t w = l->w;
    for (int sweep = 0; sweep < 2; sweep++) for (int color = 0; color < 2; color++)
        for (size_t d = 0; d < 2; d++) {
            double *x = l->x+d*l->n; const double *b = l->b+d*l->n;
            for (size_t j = 1; j+1 < w; j++) for (size_t i = 1; i+1 < w; i++) if ((int)((i+j)%2) == color) {
                size_t k = j*w+i; x[k] = .25*(b[k]+x[k-1]+x[k+1]+x[k-w]+x[k+w]);
            }
        }
}

static double agj_mg_residual(AgjMGLevel *l)
{
    double norm = 0; size_t w = l->w;
    for (size_t d = 0; d < 2; d++) {
        const double *x = l->x+d*l->n, *b = l->b+d*l->n; double *r = l->r+d*l->n;
        for (size_t j = 1; j+1 < w; j++) for (size_t i = 1; i+1 < w; i++) {
            size_t k = j*w+i; r[k] = b[k]-4*x[k]+x[k-1]+x[k+1]+x[k-w]+x[k+w]; norm = fmax(norm, fabs(r[k]));
        }
    }
    return norm;
}

static int agj_mg_cycle(AgjMGLevel *l)
{
    size_t w = l->w;
    if (!l->coarse) {
        size_t inner = w-2, count = inner*inner;
        for (size_t d = 0; d < 2; d++) for (size_t j = 1; j+1 < w; j++) for (size_t i = 1; i+1 < w; i++)
            l->cb[d*count+(j-1)*inner+i-1] = l->b[d*l->n+j*w+i];
        if (Sparse_factor_solve_multi(l->factor, l->cb, l->cx, 2)) return -1;
        for (size_t d = 0; d < 2; d++) for (size_t j = 1; j+1 < w; j++) for (size_t i = 1; i+1 < w; i++)
            l->x[d*l->n+j*w+i] = l->cx[d*count+(j-1)*inner+i-1];
        return 0;
    }
    agj_mg_smooth(l); agj_mg_residual(l);
    AgjMGLevel *c = l->coarse; size_t cw = c->w;
    memset(c->x, 0, 2*c->n*sizeof *c->x);
    for (size_t d = 0; d < 2; d++) {
        const double *r = l->r+d*l->n; double *b = c->b+d*c->n;
        for (size_t j = 1; j+1 < cw; j++) for (size_t i = 1; i+1 < cw; i++) {
            size_t k = 2*j*w+2*i;
            /* 4 * full weighting: the dimensionless coarse Laplacian represents a cell twice as wide. */
            b[j*cw+i] = r[k]+.5*(r[k-1]+r[k+1]+r[k-w]+r[k+w])+
                         .25*(r[k-w-1]+r[k-w+1]+r[k+w-1]+r[k+w+1]);
        }
    }
    if (agj_mg_cycle(c)) return -1;
    for (size_t d = 0; d < 2; d++) {
        double *x = l->x+d*l->n; const double *y = c->x+d*c->n;
        for (size_t j = 1; j+1 < w; j++) for (size_t i = 1; i+1 < w; i++) {
            size_t a = (j/2)*cw+i/2; double u = .5*(double)(i%2), v = .5*(double)(j%2);
            x[j*w+i] += (1-u)*(1-v)*y[a]+u*(1-v)*y[a+1]+(1-u)*v*y[a+cw]+u*v*y[a+cw+1];
        }
    }
    agj_mg_smooth(l); return 0;
}

static double agj_mg_exact(size_t i, size_t j, size_t w, size_t d)
{
    double x = (double)i/(double)(w-1), y = (double)j/(double)(w-1);
    if (d) return -5*y+3*x*y;
    double theta = AGJ_PI/(double)(w-1), lambda = acosh(2-cos(theta));
    return 24*x+8*sin(AGJ_PI*x)*sinh(lambda*(double)j)/sinh(lambda*(double)(w-1));
}

int AsmRepair_growjoin_multigrid_bench(const char *report)
{
    FILE *fp = fopen(report, "wb"); if (!fp) return -1;
    int failures = 0;
    fprintf(fp, "{\"schema\":\"growjoin-multigrid-probe-v1\",\"scope\":\"rectangular Dirichlet harmonic extension only; no production solver changed\",\"cases\":[\n");
    for (int test = 0; test < 3; test++) {
        size_t w = ((size_t)128 << test)+1, n = w*w, nv = 4*(w-1);
        AgjProxy px = {0}; px.W = px.H = w; px.nv = nv;
        px.vid = malloc(n*sizeof *px.vid); px.uv0 = calloc(2*nv, sizeof *px.uv0); px.uvn = malloc(2*nv*sizeof *px.uvn);
        if (!px.vid || !px.uv0 || !px.uvn) { agj_proxy_free(&px); failures++; break; }
        for (size_t k = 0; k < n; k++) px.vid[k] = -1;
        size_t at = 0;
        for (size_t j = 0; j < w; j++) for (size_t i = 0; i < w; i++) if (!i || !j || i+1 == w || j+1 == w) {
            px.vid[j*w+i] = (int32_t)at;
            for (size_t d = 0; d < 2; d++) px.uvn[2*at+d] = (double)(float)agj_mg_exact(i, j, w, d);
            at++;
        }
        double start = ves_clock_sec(); int bad = agj_proxy_extend(&px, NULL);
        double sor_seconds = ves_clock_sec()-start;
        Arena_T arena = Arena_new(); AgjMGLevel *mg = NULL;
        start = ves_clock_sec(); bad |= agj_mg_new(arena, w, &mg); int cycles = 0;
        if (!bad) {
            for (size_t k = 0; k < n; k++) if (px.vid[k] >= 0) for (size_t d = 0; d < 2; d++)
                mg->x[d*n+k] = px.uvn[2*(size_t)px.vid[k]+d];
            while (cycles < 60 && agj_mg_residual(mg) > 1e-10) { bad |= agj_mg_cycle(mg); cycles++; if (bad) break; }
        }
        double mg_seconds = ves_clock_sec()-start, mg_residual = agj_mg_residual(mg);
        double sor_residual = 0, sor_error = 0, mg_error = 0, boundary_error = 0;
        if (!bad) for (size_t j = 0; j < w; j++) for (size_t i = 0; i < w; i++) for (size_t d = 0; d < 2; d++) {
            size_t k = j*w+i; double exact = agj_mg_exact(i,j,w,d), value = px.disp[2*k+d];
            sor_error = fmax(sor_error, fabs(value-exact)); mg_error = fmax(mg_error, fabs(mg->x[d*n+k]-exact));
            if (px.vid[k] >= 0) boundary_error = fmax(boundary_error, fabs(mg->x[d*n+k]-px.uvn[2*(size_t)px.vid[k]+d]));
            else sor_residual = fmax(sor_residual, fabs(4*value-px.disp[2*(k-1)+d]-px.disp[2*(k+1)+d]-
                                                      px.disp[2*(k-w)+d]-px.disp[2*(k+w)+d]));
        }
        if (bad || mg_residual > 1e-9 || mg_error > 1e-4 || boundary_error != 0) failures++;
        fprintf(fp, "%s{\"side\":%zu,\"nodes\":%zu,\"sor_seconds\":%.9g,\"mg_seconds_including_setup\":%.9g,\"mg_cycles\":%d,"
            "\"sor_max_residual\":%.9g,\"mg_max_residual\":%.9g,\"sor_max_error_vox\":%.9g,\"mg_max_error_vox\":%.9g,\"mg_boundary_error\":%.9g}",
            test ? ",\n" : "",w,n,sor_seconds,mg_seconds,cycles,sor_residual,mg_residual,sor_error,mg_error,boundary_error);
        fprintf(stderr, "[grow join] multigrid probe %zux%zu: SOR %.3f s error %.6g; MG %.3f s (%d cycles) error %.6g residual %.3g\n",
                w,w,sor_seconds,sor_error,mg_seconds,cycles,mg_error,mg_residual);
        agj_mg_free(mg); Arena_dispose(&arena); agj_proxy_free(&px);
    }
    fprintf(fp, "\n],\"failures\":%d}\n", failures); if (fclose(fp)) failures++;
    return failures ? -1 : 0;
}
