/* (2026-10-28, relax pilot) selftests: the round-keyed levels and gates; the fine budget; the harmonic completion of a chart's
 * displacement (the fixed vertices kept, the rest continuous, a chart without a fixed vertex moved rigidly); the seam welds
 * (an internal seam found and closed by the SOLID SLIM, a fold's two layers never welded). */

/* a proxy of one or two flat patches of (cols x rows) nodes, h apart: patch 0 at layout u 0.., 3-D x = u; patch 1 (when
 * gap_cells > 0) at layout u (cols-1+gap_cells) h.., its 3-D x continuing patch 0's (+1: x from patch 0's last column on) or
 * folding back over it (-1) -- every patch at z 0, the faces wound alike in the layout */
static void agj_relax_test_proxy(AgjProxy *px, size_t cols, size_t rows, double h, double gap_cells, int dir)
{
    int two = gap_cells > 0; size_t per = cols*rows, nv = (two ? 2 : 1)*per, cells = (cols-1)*(rows-1), nf = (two ? 2 : 1)*2*cells;
    memset(px, 0, sizeof *px);
    px->nv = nv; px->nf = nf; px->c = h;
    px->xyz = calloc(3*nv, sizeof *px->xyz); px->faces = malloc(3*nf*sizeof *px->faces); px->fixed = calloc(nv, 1);
    px->uv0 = malloc(2*nv*sizeof *px->uv0); px->uvn = malloc(2*nv*sizeof *px->uvn);
    size_t f = 0;
    for (int p = 0; p < (two ? 2 : 1); p++) {
        double u0 = p ? ((double)cols-1+gap_cells)*h : 0;
        for (size_t j = 0; j < rows; j++) for (size_t i = 0; i < cols; i++) {
            size_t v = (size_t)p*per+j*cols+i;
            px->uv0[2*v] = u0+(double)i*h; px->uv0[2*v+1] = (double)j*h;
            double x = p ? ((double)cols-1)*h+dir*(double)i*h : (double)i*h;
            px->xyz[3*v] = (float)x; px->xyz[3*v+1] = (float)((double)j*h); px->xyz[3*v+2] = 0;
        }
        for (size_t j = 0; j+1 < rows; j++) for (size_t i = 0; i+1 < cols; i++) {
            int32_t a = (int32_t)((size_t)p*per+j*cols+i), b = a+1, c = a+(int32_t)cols+1, d = a+(int32_t)cols;
            int32_t t[6] = {a, b, c, a, c, d};
            for (int q = 0; q < 6; q++) px->faces[3*f+(size_t)(q%3)+(q/3)*3] = t[q];
            f += 2;
        }
    }
    memcpy(px->uvn, px->uv0, 2*nv*sizeof *px->uvn);
}

static int agj_selftest_relax_pilot(void)
{
    int fails = 0;
    /* levels: strict before ASM_RELAX_FROM_ROUND, then 1, 2, 3, 3; off when disabled */
    if (agj_relax_level_for(ASM_RELAX_FROM_ROUND-1, 1) != 0 || agj_relax_level_for(ASM_RELAX_FROM_ROUND, 1) != 1 ||
        agj_relax_level_for(ASM_RELAX_FROM_ROUND+1, 1) != 2 || agj_relax_level_for(ASM_RELAX_FROM_ROUND+2, 1) != 3 ||
        agj_relax_level_for(ASM_RELAX_FROM_ROUND+5, 1) != ASM_RELAX_LEVELS || agj_relax_level_for(ASM_RELAX_FROM_ROUND+1, 0) != 0) fails++;
    int saved = agj_relax_level;
    agj_relax_level = 0;
    if (agj_gate_rms() != ASM_JOIN_RMS_VOX || agj_gate_uni_vox() != ASM_JOIN_UNIMODAL_VOX || agj_gate_uni_deg() != ASM_JOIN_UNIMODAL_DEG ||
        agj_gate_overlap() != ASM_JOIN_OVERLAP_FRAC || agj_relax_fine_frac() != 0 || agj_relax_bad_frac() != 0) fails++;
    for (int l = 1; l <= ASM_RELAX_LEVELS; l++) {                  /* relaxed: looser than strict, never tighter than the level below */
        agj_relax_level = l;
        double r = agj_gate_rms(), o = agj_gate_overlap();
        if (!(r > ASM_JOIN_RMS_VOX) || !(o > ASM_JOIN_OVERLAP_FRAC) || !(agj_gate_uni_deg() > ASM_JOIN_UNIMODAL_DEG)) fails++;
        if (l > 1) { agj_relax_level = l-1; if (agj_gate_rms() > r || agj_gate_overlap() > o) fails++; agj_relax_level = l; }
    }
    {   /* the fine budget: band / certificate regressions within floor(frac x faces) only; never a reversal or a seam */
        AgjFineStats s; memset(&s, 0, sizeof s); s.faces = 100000; s.metric_new_bad = 1;
        agj_relax_level = 0; if (agj_fine_within_budget(&s)) fails++;
        agj_relax_level = 1; if (!agj_fine_within_budget(&s)) fails++;                      /* 1 <= floor(2e-5 x 1e5) = 2 */
        s.metric_new_bad = 3; if (agj_fine_within_budget(&s)) fails++;
        agj_relax_level = 3; if (!agj_fine_within_budget(&s)) fails++;                      /* 3 <= 10 */
        s.new_bad = 1; if (agj_fine_within_budget(&s)) fails++;
        s.new_bad = 0; s.seams_regressed = 1; if (agj_fine_within_budget(&s)) fails++;
        s.seams_regressed = 0; s.limited = 1; if (agj_fine_within_budget(&s)) fails++;
    }
    agj_relax_level = saved;
    {   /* the harmonic completion: a 10 x 10 grid, the left half fixed on a smooth field, the right half's fallbacks noise */
        Arena_T arena = Arena_new(); size_t W = 10, H = 10, nv = W*H, nf = 2*(W-1)*(H-1), f = 0;
        int32_t *faces = malloc(3*nf*sizeof *faces); double *d = malloc(2*nv*sizeof *d), *d0 = malloc(2*nv*sizeof *d0);
        uint8_t *fixed = malloc(nv);
        for (size_t j = 0; j+1 < H; j++) for (size_t i = 0; i+1 < W; i++) {
            int32_t a = (int32_t)(j*W+i), b = a+1, c = a+(int32_t)W+1, e = a+(int32_t)W;
            faces[3*f] = a; faces[3*f+1] = b; faces[3*f+2] = c; f++;
            faces[3*f] = a; faces[3*f+1] = c; faces[3*f+2] = e; f++;
        }
        for (size_t j = 0; j < H; j++) for (size_t i = 0; i < W; i++) {
            size_t v = j*W+i; fixed[v] = i < W/2;
            d[2*v] = fixed[v] ? 0.01*(double)i : ((i+j)%2 ? 5.0 : -5.0); d[2*v+1] = fixed[v] ? 0.02*(double)j : ((i*j)%3 ? 3.0 : -4.0);
        }
        memcpy(d0, d, 2*nv*sizeof *d);
        agj_chart_harmonic(arena, nv, faces, nf, fixed, d);
        double worst = 0; int moved_fixed = 0, finite = 1;
        for (size_t v = 0; v < nv; v++) {
            if (fixed[v] && (d[2*v] != d0[2*v] || d[2*v+1] != d0[2*v+1])) moved_fixed = 1;
            if (!isfinite(d[2*v]) || !isfinite(d[2*v+1])) finite = 0;
        }
        for (size_t t = 0; t < nf; t++) for (int e = 0; e < 3; e++) {
            size_t a = (size_t)faces[3*t+(size_t)e], b = (size_t)faces[3*t+(size_t)((e+1)%3)];
            worst = fmax(worst, hypot(d[2*a]-d[2*b], d[2*a+1]-d[2*b+1]));
        }
        if (moved_fixed || !finite || !(worst < 0.05)) fails++;          /* noise of +-5 vox -> within the fixed field's own steps */
        for (size_t v = 0; v < nv; v++) fixed[v] = 0;                   /* no fixed vertex: the mean, rigidly */
        memcpy(d, d0, 2*nv*sizeof *d);
        agj_chart_harmonic(arena, nv, faces, nf, fixed, d);
        double mu = 0; for (size_t v = 0; v < nv; v++) mu += d0[2*v]; mu /= (double)nv;
        for (size_t v = 0; v < nv; v++) if (fabs(d[2*v]-mu) > 1e-12 || d[2*v+1] != d[1]) { fails++; break; }
        for (size_t v = 0; v < nv; v++) fixed[v] = 1;                   /* all fixed: untouched */
        memcpy(d, d0, 2*nv*sizeof *d);
        agj_chart_harmonic(arena, nv, faces, nf, fixed, d);
        if (memcmp(d, d0, 2*nv*sizeof *d)) fails++;
        free(faces); free(d); free(d0); free(fixed); Arena_dispose(&arena);
    }
    {   /* the seam welds: two patches, one 3-D sheet, 3 cells apart in the layout: rows found, and the SLIM closes the seam */
        Arena_T arena = Arena_new(); AgjProxy px; double h = 4; size_t cols = 6, rows = 6;
        agj_relax_test_proxy(&px, cols, rows, h, 3, +1);
        uint8_t *mat = malloc(px.nv); memset(mat, 1, px.nv);
        AlaRow *wr = NULL; size_t nw = 0; double p50 = 0;
        if (agj_weld_rows(arena, &px, mat, h, &wr, &nw, &p50)) fails++;
        if (nw < 2*rows || !(fabs(p50-3*h) < 1e-6)) fails++;           /* each seam node both ways, 3 cells to close */
        double gap0 = px.uvn[2*cols]-px.uvn[2*(cols-1)];                /* nothing: patch 1's first node vs patch 0's last */
        (void)gap0;
        AgjProxy *one = &px; AlaSlimStats sl; int solved = 0;
        if (agj_slim(arena, &one, 1, wr, nw, 16, &sl, &solved, NULL) || solved != 1) fails++;
        else {
            double worst = 0;                                           /* patch 0's last column onto patch 1's first */
            for (size_t j = 0; j < rows; j++) {
                size_t a = j*cols+cols-1, b = cols*rows+j*cols;
                worst = fmax(worst, hypot(px.uvn[2*a]-px.uvn[2*b], px.uvn[2*a+1]-px.uvn[2*b+1]));
            }
            if (!(worst < 0.25*h)) fails++;                              /* 3 cells -> under a quarter cell */
        }
        free(wr); free(mat); agj_proxy_free(&px);
        agj_relax_test_proxy(&px, cols, rows, h, 3, -1);                 /* a fold: patch 1 back over patch 0, facing apart */
        mat = malloc(px.nv); memset(mat, 1, px.nv); wr = NULL; nw = 0;
        if (agj_weld_rows(arena, &px, mat, h, &wr, &nw, &p50) || nw != 0) fails++;
        free(wr); free(mat); agj_proxy_free(&px);
        agj_relax_test_proxy(&px, cols, rows, h, 0, +1);                 /* one patch: nothing to weld */
        mat = malloc(px.nv); memset(mat, 1, px.nv); wr = NULL; nw = 0;
        if (agj_weld_rows(arena, &px, mat, h, &wr, &nw, &p50) || nw != 0) fails++;
        free(wr); free(mat); agj_proxy_free(&px);
        Arena_dispose(&arena);
    }
    {   /* the C1 field: Catmull-Rom interpolates and sums to 1; the field reproduces an affine displacement; its gradient is
         * continuous across a node column (the piecewise-affine field's kinks there break slivers) */
        double w[4];
        agj_catmull_rom(0, w); if (fabs(w[1]-1) > 1e-15 || fabs(w[0])+fabs(w[2])+fabs(w[3]) > 1e-15) fails++;
        agj_catmull_rom(1, w); if (fabs(w[2]-1) > 1e-15 || fabs(w[0])+fabs(w[1])+fabs(w[3]) > 1e-15) fails++;
        agj_catmull_rom(.37, w); if (fabs(w[0]+w[1]+w[2]+w[3]-1) > 1e-15) fails++;
        AgjProxy px; memset(&px, 0, sizeof px); px.W = 8; px.H = 8; px.c = 4; px.u0 = 10; px.v0 = -6;
        px.disp = malloc(2*px.W*px.H*sizeof *px.disp);
        for (size_t j = 0; j < px.H; j++) for (size_t i = 0; i < px.W; i++) {
            double x = px.u0+(double)i*px.c, y = px.v0+(double)j*px.c;
            px.disp[2*(j*px.W+i)] = (float)(0.01*x-0.02*y+1); px.disp[2*(j*px.W+i)+1] = (float)(0.03*x+0.005*y-2);
        }
        double worst = 0;
        for (int k = 0; k < 50; k++) {                                  /* interior points, away from the clamped border */
            double p[2] = {px.u0+4+0.37*k, px.v0+4+0.29*k}, d[2];
            agj_proxy_disp_c1(&px, p, d);
            worst = fmax(worst, fmax(fabs(d[0]-(0.01*p[0]-0.02*p[1]+1)), fabs(d[1]-(0.03*p[0]+0.005*p[1]-2))));
        }
        if (!(worst < 1e-5)) fails++;
        for (size_t j = 0; j < px.H; j++) for (size_t i = 0; i < px.W; i++) {
            double x = (double)i*px.c; px.disp[2*(j*px.W+i)] = (float)(0.002*x*x); px.disp[2*(j*px.W+i)+1] = 0;
        }
        double e = 1e-4, xk = px.u0+3*px.c, yk = px.v0+3.5*px.c, a[2], b[2], c[2], dd[2];
        double pa[2] = {xk-2*e, yk}, pb[2] = {xk-e, yk}, pc[2] = {xk+e, yk}, pd[2] = {xk+2*e, yk};
        agj_proxy_disp_c1(&px, pa, a); agj_proxy_disp_c1(&px, pb, b); agj_proxy_disp_c1(&px, pc, c); agj_proxy_disp_c1(&px, pd, dd);
        if (!(fabs((b[0]-a[0])/e-(dd[0]-c[0])/e) < 1e-3)) fails++;
        free(px.disp);
    }
    {   /* the recovered strain: a 6 x 6 grid on z = 0 laid out isometrically, vertex (2,2) dragged to 0.01 vox from (2,1) (two
         * needles); its apex nudged 0.005 vox across the short edge: the per-face check flags the needles, the recovered one
         * does not; a smooth 5% stretch passes, a 40% stretch fails */
        size_t W = 6, nv = W*W, nf = 2*(W-1)*(W-1), f = 0;
        float *xyz = calloc(3*nv, sizeof *xyz); int32_t *faces = malloc(3*nf*sizeof *faces);
        double *uv = malloc(2*nv*sizeof *uv), *tr = malloc(2*nv*sizeof *tr);
        for (size_t j = 0; j < W; j++) for (size_t i = 0; i < W; i++) {
            size_t v = j*W+i; double x = (double)i, y = (double)j;
            if (i == 2 && j == 2) { x = 2.0; y = 1.01; }
            xyz[3*v] = 0; xyz[3*v+1] = (float)y; xyz[3*v+2] = (float)x; uv[2*v] = (double)xyz[3*v+2]; uv[2*v+1] = (double)xyz[3*v+1];
        }
        for (size_t j = 0; j+1 < W; j++) for (size_t i = 0; i+1 < W; i++) {
            int32_t a = (int32_t)(j*W+i), b = a+1, c = a+(int32_t)W+1, d = a+(int32_t)W;
            faces[3*f] = a; faces[3*f+1] = b; faces[3*f+2] = c; f++;
            faces[3*f] = a; faces[3*f+1] = c; faces[3*f+2] = d; f++;
        }
        AsmChart ch; memset(&ch, 0, sizeof ch); ch.nv = nv; ch.nf = nf; ch.xyz = xyz; ch.faces = faces; ch.placed_uv = uv;
        int was = agj_relax_level; AgjFineStats s;
        memcpy(tr, uv, 2*nv*sizeof *tr); tr[2*(2*W+2)] += 0.005;      /* the needles' apex, across the short edge */
        agj_relax_level = 0; memset(&s, 0, sizeof s);
        if (!agj_fine_check(&ch, tr, 0, &s) || !(s.metric_new_bad+s.metric_worsened)) fails++;   /* per face: the needles */
        agj_relax_level = 1; memset(&s, 0, sizeof s);
        if (agj_fine_check(&ch, tr, 0, &s)) fails++;                   /* recovered: nothing measurable moved */
        for (size_t v = 0; v < nv; v++) { tr[2*v] = 1.05*uv[2*v]; tr[2*v+1] = uv[2*v+1]; }
        memset(&s, 0, sizeof s); if (agj_fine_check(&ch, tr, 0, &s)) fails++;
        for (size_t v = 0; v < nv; v++) { tr[2*v] = 1.4*uv[2*v]; tr[2*v+1] = uv[2*v+1]; }
        memset(&s, 0, sizeof s); if (!agj_fine_check(&ch, tr, 0, &s) || !s.metric_new_bad) fails++;
        agj_relax_level = was;
        free(xyz); free(faces); free(uv); free(tr);
    }
    {   /* the mesh-quality pass: the needle grid as a registered chart of one piece -- its slivers collapse (fewer faces, no
         * sliver left), nothing folds in the layout, the chart is reported changed; an isometric clean grid is left alone */
        for (int arm = 0; arm < 2; arm++) {
            size_t W = 6, nv = W*W, nf = 2*(W-1)*(W-1), f = 0;
            float *xyz = calloc(3*nv, sizeof *xyz), *uvf = calloc(2*nv, sizeof *uvf); int32_t *faces = malloc(3*nf*sizeof *faces);
            double *uv = malloc(2*nv*sizeof *uv);
            for (size_t j = 0; j < W; j++) for (size_t i = 0; i < W; i++) {
                size_t v = j*W+i; double x = (double)i, y = (double)j;
                if (arm == 0 && i == 2 && j == 2) { x = 2.0; y = 1.01; }
                xyz[3*v+1] = (float)y; xyz[3*v+2] = (float)x; uv[2*v] = x; uv[2*v+1] = y; uvf[2*v] = (float)x; uvf[2*v+1] = (float)y;
            }
            for (size_t j = 0; j+1 < W; j++) for (size_t i = 0; i+1 < W; i++) {
                int32_t a = (int32_t)(j*W+i), b = a+1, c = a+(int32_t)W+1, d = a+(int32_t)W;
                faces[3*f] = a; faces[3*f+1] = b; faces[3*f+2] = c; f++;
                faces[3*f] = a; faces[3*f+1] = c; faces[3*f+2] = d; f++;
            }
            AsmChart ch; memset(&ch, 0, sizeof ch); ch.nv = nv; ch.nf = nf; ch.xyz = xyz; ch.faces = faces; ch.placed_uv = uv; ch.uv = uvf;
            ch.placed = 1; ch.placement_state = ASM_PLACE_ROOT;
            AsmRun run; memset(&run, 0, sizeof run); run.charts = &ch; run.n_charts = 1;
            int32_t piece_of[1] = {0}; size_t changed = 0;
            if (agj_relax_mesh_quality(&run, piece_of, 1, 0, &changed)) fails++;
            size_t slivers = 0, reversed = 0;
            for (size_t t = 0; t < ch.nf; t++) {
                double tol = 0, d = agj_fine_det(uv, ch.faces+3*t, &tol); reversed += !(d > tol);
                const float *p0 = xyz+3*(size_t)ch.faces[3*t], *p1 = xyz+3*(size_t)ch.faces[3*t+1], *p2 = xyz+3*(size_t)ch.faces[3*t+2];
                double e[3], g[3], c3[3], lmax = 0;
                for (int q = 0; q < 3; q++) { e[q] = (double)p1[q]-p0[q]; g[q] = (double)p2[q]-p0[q]; }
                for (int q = 0; q < 3; q++) c3[q] = e[(q+1)%3]*g[(q+2)%3]-e[(q+2)%3]*g[(q+1)%3];
                double ar2 = sqrt(c3[0]*c3[0]+c3[1]*c3[1]+c3[2]*c3[2]);
                const float *pp[3] = {p0, p1, p2};
                for (int k = 0; k < 3; k++) {
                    double s = 0; for (int q = 0; q < 3; q++) { double dd = (double)pp[(k+1)%3][q]-pp[k][q]; s += dd*dd; }
                    lmax = fmax(lmax, sqrt(s));
                }
                slivers += lmax > 0 && ar2/lmax < ASM_RELAX_QUALITY_SLIVER_ALT;
            }
            if (arm == 0 && (changed != 1 || !(ch.nf < nf) || slivers || reversed)) fails++;
            if (arm == 1 && (changed != 0 || ch.nf != nf)) fails++;
            free(xyz); free(uvf); free(faces); free(uv);
        }
    }
    fprintf(stderr, "  relax pilot selftests (levels, gates, fine budget, harmonic rims, seam welds and folds, C1 field, recovered strain, mesh quality): %d failures\n", fails);
    return fails;
}
