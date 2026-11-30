/* asm_grow_target_test.inc -- the candidate fill mode's selftests (asm_grow_target.inc), run from agj_selftest.
 *   T1 the target JSON: a good file read back, a file without a rect refused;
 *   T2 the resolution: two grid charts (pieces 0 and 1), samples of chart 0 in a SOURCE frame turned 30 deg and shifted,
 *      three samples of chart 1 -> the vote picks group 0, chart 1's group is active too, the similarity is recovered to
 *      1e-6, the rect's pixels inside the layout are covered by chart 0's faces (the coverage), the order puts the target
 *      first (and only the active groups), a mirrored source frame is recognized;
 *   T3 the grid: alf_grid_dims unions the target's box, the inside test round-trips through the similarity. */

static int agt_test_json(const char *dir)
{
    char path[700]; int fails = 0; Arena_T arena = Arena_new(); AgtTargetIn t;
    snprintf(path, sizeof path, "%s/target_good.json", dir);
    FILE *fp = fopen(path, "wb");
    if (!fp) { Arena_dispose(&arena); return 1; }
    fprintf(fp, "{\"candidate\":\"c1\",\"sheet\":\"S\",\"rect_px\":[10,20,74,84],\"voxel_um\":9.362,\"samples\":[");
    for (int k = 0; k < 10; k++) fprintf(fp, "%s{\"u\":%d,\"v\":%d,\"z\":%d.5,\"y\":%d,\"x\":%d,\"nz\":1,\"ny\":0,\"nx\":0}", k ? "," : "", 10+k, 20+k, 40+k, 100+k, 200+k);
    fprintf(fp, "]}\n"); fclose(fp);
    int rc = agt_read(arena, path, &t);
    int ok = rc == 0 && !strcmp(t.candidate, "c1") && !strcmp(t.sheet, "S") && t.n == 10 && t.rect[0] == 10 && t.rect[1] == 20 && t.rect[2] == 74 &&
             t.rect[3] == 84 && fabs(t.voxel_um-9.362) < 1e-12 && t.s[3].u == 13 && t.s[3].v == 23 && t.s[3].p[0] == 43.5 && t.s[3].p[1] == 103 &&
             t.s[3].p[2] == 203 && t.s[3].n[0] == 1 && t.s[3].chart == -1;
    fails += !ok;
    snprintf(path, sizeof path, "%s/target_bad.json", dir);
    fp = fopen(path, "wb");
    if (fp) { fprintf(fp, "{\"candidate\":\"c2\",\"samples\":[{\"u\":1,\"v\":2,\"z\":3,\"y\":4,\"x\":5}]}\n"); fclose(fp); }
    int rc2 = agt_read(arena, path, &t);
    fails += rc2 == 0;
    snprintf(path, sizeof path, "%s/target_few.json", dir);
    fp = fopen(path, "wb");
    if (fp) { fprintf(fp, "{\"candidate\":\"c3\",\"rect_px\":[0,0,10,10],\"samples\":[{\"u\":1,\"v\":2,\"z\":3,\"y\":4,\"x\":5}]}\n"); fclose(fp); }
    int rc3 = agt_read(arena, path, &t);
    fails += rc3 == 0;
    fprintf(stderr, "  [target selftest] JSON: good read %s (%zu samples), no rect refused %s, too few samples refused %s: %s\n", ok ? "yes" : "NO",
            t.n, rc2 ? "yes" : "NO", rc3 ? "yes" : "NO", fails ? "FAIL" : "ok");
    Arena_dispose(&arena);
    return fails;
}

static int agt_test_resolve(void)
{
    int fails = 0; Arena_T arena = Arena_new();
    AsmChart ch[2]; memset(ch, 0, sizeof ch);
    agj_test_grid(arena, ch+0, 60, 40, 100, 100, 0, 1, 1, 0, 0);      /* piece 0: layout [0, 59]^2, 3-D (40, 100 + j, 100 + i) */
    agj_test_grid(arena, ch+1, 30, 40, 100, 300, 0, 1, 1, 400, 0);    /* piece 1: layout [400, 429] x [0, 29], 3-D x 300.. */
    for (int c = 0; c < 2; c++) { ch[c].id = c; ch[c].placed = 1; ch[c].placement_state = ASM_PLACE_ROOT; ch[c].area3d = (double)((c ? 29 : 59)*(c ? 29 : 59)); }
    AsmRun run = {0}; run.arena = arena; run.charts = ch; run.n_charts = 2;
    int32_t piece_of[2] = {0, 1}; size_t group[2] = {0, 1}, root_chart[2] = {0, 1};
    /* the SOURCE frame: layout = R(30 deg) source + (10, -5), so source = R(-30) (layout - t) */
    const double th = 30*AGJ_PI/180, c0 = cos(th), s0 = sin(th), tx = 10, ty = -5;
    AgtTargetIn in; memset(&in, 0, sizeof in); snprintf(in.candidate, sizeof in.candidate, "t2"); in.voxel_um = 10000;   /* 1 px = 1 cm: cm^2 = px */
    in.s = ARENA_CALLOC(arena, 128, sizeof *in.s);
    for (int j = 0; j < 60; j += 8) for (int i = 0; i < 60; i += 8) {
        AgtSample *a = in.s+in.n++; size_t v = (size_t)(j*60+i);
        double lx = ch[0].placed_uv[2*v]-tx, ly = ch[0].placed_uv[2*v+1]-ty;
        a->u = c0*lx+s0*ly; a->v = -s0*lx+c0*ly;
        a->p[0] = ch[0].xyz[3*v]; a->p[1] = ch[0].xyz[3*v+1]+0.3; a->p[2] = ch[0].xyz[3*v+2];   /* 0.3 vox off the vertex */
        a->chart = -1; a->vert = -1;
    }
    size_t n0 = in.n;
    for (int k = 0; k < 3; k++) {                                       /* three samples on piece 1 (another anchored group) */
        AgtSample *a = in.s+in.n++; size_t v = (size_t)(5*30+5+k);
        a->u = 1000+k; a->v = 1000; a->p[0] = ch[1].xyz[3*v]; a->p[1] = ch[1].xyz[3*v+1]; a->p[2] = ch[1].xyz[3*v+2]; a->chart = -1; a->vert = -1;
    }
    /* the rect: the source bbox of the layout square [15, 45]^2 (its layout image stays inside chart 0) */
    { double cu[4] = {15, 45, 45, 15}, cv[4] = {15, 15, 45, 45}; in.rect[0] = in.rect[1] = INFINITY; in.rect[2] = in.rect[3] = -INFINITY;
      for (int k = 0; k < 4; k++) { double lx = cu[k]-tx, ly = cv[k]-ty, u = c0*lx+s0*ly, v = -s0*lx+c0*ly;
          in.rect[0] = fmin(in.rect[0], u); in.rect[2] = fmax(in.rect[2], u); in.rect[1] = fmin(in.rect[1], v); in.rect[3] = fmax(in.rect[3], v); } }
    AgtState st; memset(&st, 0, sizeof st); st.in = &in;
    int rr = agt_resolve(&st, &run, piece_of, group, root_chart, 2, 2);
    int ok = rr == 0 && st.resolved && st.root == 0 && st.root_chart0 == 0 && st.n_anch == in.n && st.n_anch_root == n0 && st.votes_other == 1 &&
             st.piece_active[0] && st.piece_active[1];
    const AgtSim *s = &st.hook.sim;
    int ok_sim = ok && !s->m && fabs(s->a-c0) < 1e-6 && fabs(s->b-s0) < 1e-6 && fabs(s->tx-tx) < 1e-5 && fabs(s->ty-ty) < 1e-5 && s->rms < 1e-5 &&
                 fabs(s->scale-1) < 1e-6;
    fails += !ok || !ok_sim;
    fprintf(stderr, "  [target selftest] resolve: rc %d, root %zu (chart %d), %zu/%zu anchored (%zu in the target), %zu other groups; similarity a %.6f b %.6f "
                    "t (%.4f, %.4f) rms %.2e scale %.6f: %s\n", rr, st.root, st.root_chart0, st.n_anch, in.n, st.n_anch_root, st.votes_other, s->a, s->b,
            s->tx, s->ty, s->rms, s->scale, ok && ok_sim ? "ok" : "FAIL");
    if (ok) {
        agt_group_active(&st, group, 2);
        double ins = 0, cov = 0; int cr = agt_coverage(&st, &run, piece_of, group, &ins, &cov);
        int ok_cov = cr == 0 && ins > 1500 && cov >= 0.99*ins;        /* ~41^2 px inside, every one on chart 0's faces */
        fails += !ok_cov;
        fprintf(stderr, "  [target selftest] coverage: %.0f px inside the rect, %.0f covered (%.1f%%), box [%.1f, %.1f] x [%.1f, %.1f]: %s\n", ins, cov,
                ins > 0 ? 100*cov/ins : 0.0, st.hook.box[0], st.hook.box[1], st.hook.box[2], st.hook.box[3], ok_cov ? "ok" : "FAIL");
        double order[4] = {3481, 0, 841, 1}, out[4] = {0, 0, 0, 0};
        size_t m = agt_order(&st, order, 2, out);
        int ok_o = m == 2 && out[1] == 0 && out[3] == 1;
        st.root = 1; m = agt_order(&st, order, 2, out);
        ok_o = ok_o && m == 2 && out[1] == 1 && out[3] == 0;
        st.root = 0; st.gactive[1] = 0; m = agt_order(&st, order, 2, out);
        ok_o = ok_o && (ASM_TARGET_SCOPE_ACTIVE ? (m == 1 && out[1] == 0) : (m == 2));
        fails += !ok_o;
        fprintf(stderr, "  [target selftest] order: the target first, the frozen group left out: %s\n", ok_o ? "ok" : "FAIL");
        /* the inside test round-trips: a layout point of the rect's centre is inside, one 2000 px away is not */
        double cx, cy; agt_sim_apply(&st.hook.sim, .5*(in.rect[0]+in.rect[2]), .5*(in.rect[1]+in.rect[3]), &cx, &cy);
        int ok_in = agt_hook_inside(&st.hook, cx, cy) && !agt_hook_inside(&st.hook, cx+2000, cy);
        fails += !ok_in;
        fprintf(stderr, "  [target selftest] inside test through the similarity: %s\n", ok_in ? "ok" : "FAIL");
    }
    agt_state_free(&st);
    /* a MIRRORED source frame (u -> -u before the turn) is recognized */
    for (size_t k = 0; k < in.n; k++) in.s[k].u = -in.s[k].u;
    { double a = in.rect[0]; in.rect[0] = -in.rect[2]; in.rect[2] = -a; }
    memset(&st, 0, sizeof st); st.in = &in;
    rr = agt_resolve(&st, &run, piece_of, group, root_chart, 2, 2);
    int ok_m = rr == 0 && st.hook.sim.m && st.hook.sim.rms < 1e-5 && fabs(st.hook.sim.scale-1) < 1e-6;
    fails += !ok_m;
    fprintf(stderr, "  [target selftest] mirrored source frame: rc %d, mirror %d, rms %.2e: %s\n", rr, st.hook.sim.m, st.hook.sim.rms, ok_m ? "ok" : "FAIL");
    agt_state_free(&st);
    Arena_dispose(&arena);
    return fails;
}

static int agt_test_grid_union(void)
{
    int fails = 0; Arena_T arena = Arena_new();
    AsmChart ch; memset(&ch, 0, sizeof ch);
    agj_test_grid(arena, &ch, 40, 40, 100, 100, 0, 1, 1, 0, 0); ch.placed = 1; ch.placement_state = ASM_PLACE_ROOT;
    AsmRun run = {0}; run.arena = arena; run.charts = &ch; run.n_charts = 1;
    size_t only = 0, W0 = 0, H0 = 0, W1 = 0, H1 = 0; double u0a = 0, v0a = 0, u0b = 0, v0b = 0;
    double box[4] = {-100, 10, -50, 20};
    int d0 = alf_grid_dims(&run, &only, 1, 0, 0, &W0, &H0, &u0a, &v0a, NULL);
    int d1 = alf_grid_dims(&run, &only, 1, 0, 0, &W1, &H1, &u0b, &v0b, box);
    int ok = d0 == 1 && d1 == 1 && W1 >= W0+100 && H1 >= H0+50 && u0b <= -100 && v0b <= -50 && u0a > -10;
    fails += !ok;
    fprintf(stderr, "  [target selftest] grid union: %zux%zu at (%.0f, %.0f) -> %zux%zu at (%.0f, %.0f) with the box: %s\n", W0, H0, u0a, v0a, W1, H1, u0b, v0b,
            ok ? "ok" : "FAIL");
    Arena_dispose(&arena);
    return fails;
}

/* a [128, 256, 128] uint8 zarr in 128^3 chunks with only chunk (0, 0, 0) written: every voxel of y >= 128 is MISSING */
static int agt_test_zarr_sparse(const char *root, const uint8_t *vol)
{
    char path[1024];
    ves_mkdir(root);
    snprintf(path, sizeof path, "%s/0", root); ves_mkdir(path);
    snprintf(path, sizeof path, "%s/0/.zarray", root);
    FILE *f = fopen(path, "wb"); if (!f) return -1;
    fprintf(f, "{\"shape\":[128,256,128],\"chunks\":[128,128,128],\"dtype\":\"|u1\",\"fill_value\":0,\"order\":\"C\",\"filters\":null,"
               "\"dimension_separator\":\"/\",\"compressor\":null,\"zarr_format\":2}");
    fclose(f);
    snprintf(path, sizeof path, "%s/0/0", root); ves_mkdir(path);
    snprintf(path, sizeof path, "%s/0/0/0", root); ves_mkdir(path);
    snprintf(path, sizeof path, "%s/0/0/0/0", root);
    f = fopen(path, "wb"); if (!f) return -1;
    int ok = fwrite(vol, 1, (size_t)128*128*128, f) == (size_t)128*128*128;
    if (fclose(f)) ok = 0;
    return ok ? 0 : -1;
}

/* the share of the certificate's pixels in the layout rect [u0, u1) x [v0, v1) (shrunk by `inset`) of class `want` */
static double agt_test_share(const AgtCert *cert, const uint8_t *cls, double u0, double u1, double v0, double v1, int inset, int want)
{
    size_t n = 0, m = 0;
    for (long y = (long)v0+inset; y < (long)v1-inset; y++) for (long x = (long)u0+inset; x < (long)u1-inset; x++) {
        long ix = x-cert->bx0, iy = y-cert->by0;
        if (ix < 0 || iy < 0 || ix >= (long)cert->W || iy >= (long)cert->H) continue;
        n++; m += cls[(size_t)iy*cert->W+(size_t)ix] == (uint8_t)want;
    }
    return n ? (double)m/(double)n : 0;
}

/* T8: the certificate on a plane chart (layout (i, j) = 3-D (x - 30, y - 100), z 40): hole A (x 50..60, y 105..115) with F0 silent
 * and the CT dark -> no material; hole B (x 70..80) with F0 silent and the CT bright -> blocked, CT bright; beyond the rim
 * (u >= 61): an on-plane source chart of another group at y 100..108 -> blocked same sheet; a wrap 3.5 vox above at y 120..128
 * -> an edge; the free band y 108..120 with the F0 ridge -> blocked, ridge present not grown; y >= 128 lies in a MISSING chunk
 * -> missing probability.  The rasters and the JSON are written to dir. */
static int agt_test_certify(const char *dir)
{
    enum { K = 61, Z0 = 40 };
    int fails = 0; Arena_T arena = Arena_new(); char proot[700], croot[700];
    uint8_t *vol = calloc((size_t)128*128*128, 1), *ct = calloc((size_t)128*128*128, 1);
    if (!vol || !ct) { free(vol); free(ct); Arena_dispose(&arena); return 1; }
    for (int z = 0; z < 128; z++) for (int y = 0; y < 128; y++) for (int x = 0; x < 128; x++) {
        size_t k = ((size_t)z*128+(size_t)y)*128+(size_t)x;
        int holeA = x >= 50 && x < 60 && y >= 105 && y < 115, holeB = x >= 70 && x < 80 && y >= 105 && y < 115;
        double dz = z-(double)Z0;
        vol[k] = (uint8_t)(holeA || holeB ? 0 : lrint(255.0*0.27*exp(-dz*dz/(2*1.2*1.2))));
        ct[k] = (uint8_t)(holeA ? 60 : lrint(60.0+80.0*exp(-dz*dz/(2*2.5*2.5))));
    }
    snprintf(proot, sizeof proot, "%s/cert_prob.zarr", dir); snprintf(croot, sizeof croot, "%s/cert_ct.zarr", dir);
    if (agt_test_zarr_sparse(proot, vol) || agt_test_zarr_sparse(croot, ct)) fails++;
    free(vol); free(ct);
    /* chart 0: the K x K plane with the two holes cut out; chart 1 (piece 1): on the plane beyond the rim; chart 2 (piece 2): the wrap */
    AsmChart ch[3]; memset(ch, 0, sizeof ch);
    agj_test_grid(arena, ch+0, K, Z0, 100, 30, 0, 1, 1, 0, 0);
    {
        size_t nf = 0;
        for (size_t t = 0; t < ch[0].nf; t++) {
            const int32_t *f = ch[0].faces+3*t; int i = f[0]%K, j = f[0]/K;   /* a cell's first corner (its lower-left) */
            int inA = i >= 20 && i < 30 && j >= 5 && j < 15, inB = i >= 40 && i < 50 && j >= 5 && j < 15;
            if (inA || inB) continue;
            if (nf != t) memcpy(ch[0].faces+3*nf, f, 3*sizeof *f);
            nf++;
        }
        ch[0].nf = nf;
    }
    agj_test_grid(arena, ch+1, 9, Z0, 100, 91, 0, 1, 1, 300, 0);          /* x 91..99, y 100..108, on the plane */
    agj_test_grid(arena, ch+2, 9, (float)(Z0+3.5), 120, 91, 0, 1, 1, 300, 100); /* x 91..99, y 120..128, 3.5 vox above */
    for (int c = 0; c < 3; c++) { ch[c].id = c; ch[c].placed = 1; ch[c].placement_state = ASM_PLACE_ROOT; ch[c].area3d = (double)ch[c].nf*0.5; }
    AsmRun run = {0}; run.arena = arena; run.charts = ch; run.n_charts = 3;
    int32_t piece_of[3] = {0, 1, 2}; size_t group[3] = {0, 1, 2};
    ZarrU8 zp, zc; ApgEvidence ev; memset(&ev, 0, sizeof ev);
    if (ZarrU8_open(&zp, proot) || ZarrU8_open(&zc, croot)) { Arena_dispose(&arena); return fails+1; }
    ev.prob = &zp; ev.ct = &zc;
    AgtTargetIn in; memset(&in, 0, sizeof in); snprintf(in.candidate, sizeof in.candidate, "t8"); in.voxel_um = 10000;
    in.rect[0] = 0; in.rect[1] = 0; in.rect[2] = 70; in.rect[3] = 61;
    AgtState st; memset(&st, 0, sizeof st); st.in = &in; st.resolved = 1; st.root = 0;
    st.hook.sim.a = 1; st.hook.sim.scale = 1; memcpy(st.hook.rect, in.rect, sizeof in.rect);
    agt_box_of(&st.hook.sim, in.rect, st.hook.box);
    AgtCert cert; memset(&cert, 0, sizeof cert);
    int rc = agt_certify(&st, &run, piece_of, group, NULL, 3, &ev, dir, &cert);   /* the rasters stay for the shares below */
    int ok = rc == 0 && cert.inside > 0 && cert.cls != NULL;
    double s_src = 0, s_a = 0, s_b = 0, s_same = 0, s_wrap = 0, s_f0 = 0, s_miss = 0;
    if (ok) {
        s_src = agt_test_share(&cert, cert.cls, 0, 20, 20, 60, 2, AGT_C_SOURCE);          /* the plane left of hole A */
        s_a = agt_test_share(&cert, cert.cls, 20, 30, 5, 15, 2, AGT_C_EDGE_NO_MATERIAL);
        s_b = agt_test_share(&cert, cert.cls, 40, 50, 5, 15, 2, AGT_C_F0_NONE_CT_BRIGHT);
        s_same = agt_test_share(&cert, cert.cls, 61, 70, 0, 8, 1, AGT_C_BLOCKED_SAME_SOURCE);
        s_wrap = agt_test_share(&cert, cert.cls, 61, 70, 20, 28, 1, AGT_C_EDGE_OTHER_WRAP);
        s_f0 = agt_test_share(&cert, cert.cls, 61, 70, 12, 17, 1, AGT_C_F0_PRESENT);
        s_miss = agt_test_share(&cert, cert.cls, 61, 70, 32, 60, 1, AGT_C_MISSING_PROB);
        ok = s_src >= 0.95 && s_a >= 0.85 && s_b >= 0.85 && s_same >= 0.7 && s_wrap >= 0.7 && s_f0 >= 0.7 && s_miss >= 0.9;
        if (!ok) {   /* the diagnosis: hole B's dominant class, and the band / F0 verdicts at its centre */
            size_t cnt[AGT_C_COUNT] = {0}; int dom = 0;
            for (long y = 7; y < 13; y++) for (long x = 42; x < 48; x++) {
                long ix = x-cert.bx0, iy = y-cert.by0;
                if (ix >= 0 && iy >= 0 && ix < (long)cert.W && iy < (long)cert.H) cnt[cert.cls[(size_t)iy*cert.W+(size_t)ix] & 63]++;
            }
            for (int c = 0; c < AGT_C_COUNT; c++) if (cnt[c] > cnt[dom]) dom = c;
            double pB[3] = {Z0, 110, 75}, nB[3] = {1, 0, 0}, sB = 0, sP = 0, prom = 0;
            int band = apg_ct_band(&ev, pB, nB, cert.ct_ref > 0 ? cert.ct_ref : 140, &sB), w = apg_snap_w(&ev, pB, nB, ASM_GROW_BAND_SNAP_VOX, &sP, &prom);
            fprintf(stderr, "  [target selftest] hole B: dominant class %d (%s), ct_ref %.1f, CT band at its centre %d (s %.2f), F0 %d (%d = none), CT at the centre %d\n",
                    dom, agt_class_name(dom), cert.ct_ref, band, sB, w, (int)APG_NONE, (int)ZarrU8_get(&zc, Z0, 110, 75));
        }
    }
    fails += !ok;
    fprintf(stderr, "  [target selftest] certificate: rc %d, %zu px inside, %zu holes (%zu spanned), %zu frontier px; shares source %.2f, hole A no-material %.2f, "
                    "hole B CT-bright %.2f, same-sheet source %.2f, other wrap %.2f, F0 present %.2f, missing chunk %.2f: %s\n", rc, cert.inside, cert.holes,
            cert.holes_spanned, cert.frontier, s_src, s_a, s_b, s_same, s_wrap, s_f0, s_miss, ok ? "ok" : "FAIL");
    agt_cert_free(&cert);
    ZarrU8_close(&zp); ZarrU8_close(&zc);
    Arena_dispose(&arena);
    return fails;
}

static int agt_test_hash_nearest(void)
{
    static const float points[4][3] = {{0,0,0}, {0,0,2}, {0,8,0}, {0,0,0}};
    static const double query[5][3] = {{0,0,1.9}, {0,0,3}, {0,0,1}, {0,8,0}, {100,100,100}};
    const size_t expected[5] = {1,1,SIZE_MAX,2,SIZE_MAX}; /* equidistant query uses dense ordering as its reference */
    ApgHash dense, sparse; memset(&dense,0,sizeof dense); memset(&sparse,0,sizeof sparse);
    int bad = apg_hash_init_mode(&dense,16,ASM_GROW_HASH_CELL,0) || apg_hash_init_mode(&sparse,16,ASM_GROW_HASH_CELL,1);
    if (!bad) for (size_t k = 0; k < 4; k++)
        if (apg_hash_add(&dense,points[k],0,0,0) || apg_hash_add(&sparse,points[k],0,0,0)) { bad = 1; break; }
    for (int sealed = 0; !bad && sealed < 2; sealed++) {
        if (sealed && apg_hash_seal(&sparse)) { bad = 1; break; }
        bad |= sparse.head != NULL || (sealed ? sparse.bucket_bits == NULL : sparse.bucket_key == NULL);
        for (size_t k = 0; k < 5; k++) {
            size_t a = agt_hash_nearest(&dense,query[k],1), b = agt_hash_nearest(&sparse,query[k],1);
            bad |= a != b || (k != 2 && a != expected[k]) || (k == 2 && a == SIZE_MAX);
        }
    }
    apg_hash_free(&dense); apg_hash_free(&sparse);
    fprintf(stderr,"  [target selftest] nearest surface: dense / sparse / sealed, exact radius, equal distances and missing hit: %s\n",
            bad ? "FAIL" : "ok");
    return bad;
}

static int agt_selftest(void)
{
    char dir[512]; int fails = 0;
    if (ves_selftest_dir(dir, sizeof dir, "asm_grow_target")) return 1;
    fails += agt_test_json(dir);
    fails += agt_test_resolve();
    fails += agt_test_grid_union();
    fails += agt_test_hash_nearest();
    fails += agt_test_certify(dir);
    if (!fails) ves_selftest_clean(dir);
    fprintf(stderr, "[target selftest] %d failure(s)\n", fails);
    return fails;
}
