/* asm_layer_outward_test.inc -- (2026-12-26, vesuvius-c-a0) the unit tests of asm_layer_outward.inc. */
static int ala_selftest_outward(void)
{
    Arena_T arena = Arena_new(); int one = 0, two = 0, three = 0, four = 0; AlaOutward keep = ala_outward;
    {   /* the settings */
        static const char *const wrong[] = {"-1", "x", "101", ".02,", ".02,-1", ".02,101", ".02,.03,4", "nan", ".02 "};
        for (size_t k = 0; k < sizeof wrong/sizeof *wrong; k++) one |= ala_outward_read(wrong[k]) != -1 || ala_outward.u > 0;
        one |= ala_outward_read(NULL) || ala_outward.u > 0 || ala_outward_read("") || ala_outward_read("0") || ala_outward.u > 0 || ala_outward_read(".05") || ala_outward.u != .05 || ala_outward.w != ALA_OUTWARD_PAIRS || ala_outward_read(".02,0") || ala_outward.u != .02 || ala_outward.w != 0;
    }
    {   /* a row of six and a seventh alone; the radius says nothing at 2 and the wrong side at 3 and 4; the normal of 3 is drawn the other way */
        static const int32_t a[5] = {0, 1, 2, 3, 4}, b[5] = {1, 2, 3, 4, 5}; static const double w[5] = {1, 1, -1, -1, 1}, g[7] = {.02, .02, .02, .02, .02, .02, .02}, o[7] = {1, .8, 0, .3, -.3, .9, -.4}; double x[7]; int levels = 0, steps = 0; memcpy(x, o, sizeof x);
        if (ala_outward_solve(arena, 7, 5, a, b, w, g, o, x, 1, &levels, &steps) || levels != 1) two |= 1;
        for (int c = 0; c < 6; c++) if (c == 3 ? !(x[c] < -.2) : !(x[c] > .2)) two |= 2;
        for (int c = 0; c < 7; c++) { double s = g[c]*(x[c]-o[c]); for (int e = 0; e < 5; e++) { if (a[e] == c) s += x[c]-w[e]*x[b[e]]; if (b[e] == c) s += x[c]-w[e]*x[a[e]]; } if (fabs(s) > 1e-9) two |= 4; }   /* the least there is */
        if (fabs(x[6]+.4) > 1e-12) two |= 8;                                                               /* alone: as the radius says */
        if (ala_outward_solve(arena, 0, 0, a, b, w, g, o, x, 1, &levels, &steps) || levels) two |= 16;
    }
    {   /* 20,000 patches at random in a box, tied to their neighbours along a curve and across, some couplings turned over, some patches without any: several levels, and what TAUCS finds alone; the same bytes with one
         * worker and with three; a start that is the solution needs no step */
        size_t n = 20000, m = 0; int32_t *a = ARENA_ALLOC(arena, 4*n*sizeof *a), *b = ARENA_ALLOC(arena, 4*n*sizeof *b); double *w = ARENA_ALLOC(arena, 4*n*sizeof *w), *g = ARENA_ALLOC(arena, n*sizeof *g), *o = ARENA_ALLOC(arena, n*sizeof *o), *x = ARENA_ALLOC(arena, n*sizeof *x), *y = ARENA_ALLOC(arena, n*sizeof *y), *z = ARENA_CALLOC(arena, n, sizeof *z);
        uint32_t seed = 12345; int levels = 0, steps = 0, more = 0;
#define ALA_OUTWARD_DRAW() (seed = seed*1664525u+1013904223u, (double)(seed >> 8)/16777216.)
        for (size_t c = 0; c < n; c++) { g[c] = .02*(.1+2*ALA_OUTWARD_DRAW()); o[c] = 2*ALA_OUTWARD_DRAW()-1; }
        for (size_t c = 0; c < n; c++) {
            if (c%97 == 0) continue;
            for (int k = 0; k < 3; k++) { size_t d = c+(k == 0 ? 1 : k == 1 ? 27 : 733); if (d >= n || d%97 == 0) continue; double turned = ALA_OUTWARD_DRAW(), size = ALA_OUTWARD_DRAW(); a[m] = (int32_t)c; b[m] = (int32_t)d; w[m++] = (turned < .1 ? -1 : 1)*(.05+size); }
        }
#undef ALA_OUTWARD_DRAW
        memcpy(x, o, n*sizeof *x); memcpy(y, o, n*sizeof *y);
        if (ala_outward_solve(arena, n, m, a, b, w, g, o, x, 1, &levels, &steps) || levels < 3 || steps > 60 || ala_outward_solve(arena, n, m, a, b, w, g, o, y, 3, &levels, &more) || more != steps || memcmp(x, y, n*sizeof *x)) three |= 1;
        int *r = ARENA_ALLOC(arena, (n+m)*sizeof *r), *c_ = ARENA_ALLOC(arena, (n+m)*sizeof *c_); double *v = ARENA_ALLOC(arena, (n+m)*sizeof *v), *rhs = ARENA_ALLOC(arena, n*sizeof *rhs), off = 0;
        for (size_t c = 0; c < n; c++) { r[c] = c_[c] = (int)c; v[c] = g[c]; rhs[c] = g[c]*o[c]; }
        for (size_t e = 0; e < m; e++) { v[a[e]] += fabs(w[e]); v[b[e]] += fabs(w[e]); r[n+e] = b[e]; c_[n+e] = a[e]; v[n+e] = -w[e]; }
        if (Sparse_solve_sym((int)n, (int)(n+m), r, c_, v, rhs, z, SPARSE_SPD)) three |= 2;
        for (size_t c = 0; c < n; c++) off = fmax(off, fabs(x[c]-z[c]));
        if (!(off < 1e-7)) three |= 4;
        if (ala_outward_solve(arena, n, m, a, b, w, g, o, z, 2, &levels, &more) || more > 2) three |= 8;
        if (three) fprintf(stderr, "  outer side: %d levels, %d steps, %.3g off what TAUCS finds\n", levels, steps, off);
    }
    {   /* two layers that run away from the axis along x, 12 vox apart, seven patches each; the last two of both lean over, so that the radius takes their inner side for the outer one.  By the radius two pairs contradict
         * the five others and the joins; handed on along the layers nothing is contradicted (k 1), nor when one normal is drawn the other way (k 2) */
        static const double price[ALA_ODDS] = {6, 5, 5, 4, 4, 4, 1, 0, 0, 0}; double zero[14] = {0}; static const uint8_t flip[14] = {0};
        for (int k = 0; k < 3; k++) {
            AlaPlaceTest q; ala_place_make(arena, &q, 14, 12, 7, zero, zero, flip); uint8_t leaf[14], allowed[12]; int32_t number[14]; AlaPlace st; memset(&st, 0, sizeof st); st.stack = 1; memset(leaf, 1, sizeof leaf); memset(allowed, 1, sizeof allowed);
            for (int c = 0; c < 14; c++) {
                AsmChart *C = q.t.ch+c; int leans = c%7 > 4; double up = k == 2 && c == 12 ? -1 : 1; C->xyz[1] = (float)(60+12*(c/7)); C->xyz[2] = (float)(5+30*(c%7)); C->nrm[0] = 0; C->nrm[1] = (float)(up*(leans ? .6 : 1)); C->nrm[2] = (float)(up*(leans ? -.8 : 0));
            }
            for (int i = 0; i < 12; i++) ala_regroup_join(q.t.rel+i, i < 6 ? i : i+1, i < 6 ? i+1 : i+2, 0, 6, 100);
            for (int c = 0; c < 7; c++) { ala_place_over(&q, c, c, c+7, 12, 1, flip); if (k == 2 && c == 5) q.t.layer[c].nsign = q.t.run.layer_hits[c].nsign = -1; }
            ala_outward_read(k ? ".002,.03" : "0");
            if (ala_place_cuts(arena, &q.t.run, leaf, &q.ax, price, 1, allowed, number, &st)) { four |= 1; continue; }
            int right = 1; for (int c = 0; c < 7; c++) right &= number[c+7]-number[c] == 1 && number[c] == number[0];
            if (k ? !right || st.short_of || st.opened || st.pairs != 7 || ala_outward.turned != 4 || ala_outward.pairs != 7 || ala_outward.now_unsure : st.short_of == 0 && st.opened == 0) {
                four |= 2 << k; fprintf(stderr, "  outer side: layers that lean over, %d: numbers %s, %zu pairs, %zu short, %zu joins opened, %zu turned, %zu unsure\n", k, right ? "right" : "wrong", st.pairs, st.short_of, st.opened, ala_outward.turned, ala_outward.now_unsure);
            }
        }
    }
    ala_outward = keep; int fails = !!one+!!two+!!three+!!four; if (fails) fprintf(stderr, "  outer side: steps %d %d %d %d fail\n", one, two, three, four);
    fprintf(stderr, "  layer assembly outer side handed on along the sheets (OUTWARD), off by default: settings %s, a row %s, many against TAUCS %s, layers that lean over %s\n", one ? "FAIL" : "ok", two ? "FAIL" : "ok", three ? "FAIL" : "ok", four ? "FAIL" : "ok");
    Arena_dispose(&arena); return fails;
}
