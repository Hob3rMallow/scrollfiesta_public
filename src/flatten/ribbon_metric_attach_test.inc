static int rma_precise_input_selftest(Arena_T arena)
{
    enum { W=5, N=W*W+1, F=2*(W-1)*(W-1) };
    float xyz[3*N]={0}, legacy[2*N]={0};
    double source[2*N], saved[2*N], seed[2*N], output[2*N], last[2*N];
    int32_t faces[3*F];uint8_t pins[N]={0};size_t nf=0;
    int failures=0;
    for(int y=0;y<W;y++)for(int x=0;x<W;x++){
        size_t v=(size_t)(y*W+x);xyz[3*v]=(float)x;xyz[3*v+1]=(float)y;
        pins[v]=(uint8_t)(x==0 || y==0 || x+1==W || y+1==W);
        if(x+1<W && y+1<W){
            int32_t a=y*W+x;
            faces[3*nf]=a;faces[3*nf+1]=a+1;faces[3*nf+2]=a+W;nf++;
            faces[3*nf]=a+1;faces[3*nf+1]=a+W+1;faces[3*nf+2]=a+W;nf++;
        }
    }
    MeshBinData mesh={0};mesh.verts=xyz;mesh.uv64=source;mesh.faces=faces;mesh.nv=N;mesh.nf=F;
    RibbonAttachOpts opts={0};opts.fixed_vertices=pins;opts.iterations=200000;opts.seconds=10;
    opts.diagnostic_uv64=last;
    for(int translated=0;translated<2;translated++)for(int polar=0;polar<2;polar++)for(int seeded=0;seeded<2;seeded++){
        double offset=translated?100000000.03125:.03125;
        for(size_t v=0;v<N-1;v++){source[2*v]=offset+xyz[3*v];source[2*v+1]=offset+xyz[3*v+1];}
        source[2*(2*W+2)]+=1.3;source[2*(N-1)]=-0.0;source[2*(N-1)+1]=.123456789123456;
        memcpy(saved,source,sizeof source);
        RibbonMetricSeedReport seed_report={0};RibbonAttachReport report={0};
        int rc=RibbonMetric_project_seed_uv64(arena,&mesh,seed,&seed_report);
        int bad=rc || !UvGuard_mesh(seed,faces,F) || memcmp(seed+2*(N-1),source+2*(N-1),2*sizeof(double));
        opts.initial_uv64=seeded?seed:NULL;opts.fixed_polar=polar;
        if(!rc)rc=RibbonMetric_attach_uv64(arena,&mesh,&opts,output,&report);
        bad|=rc || !report.converged || report.metric_failures || report.nonpositive_faces ||
             report.boundary_intersections || report.maximum_rounding_reserve!=0 || memcmp(saved,source,sizeof source);
        if(!seeded)bad|=report.iterations<1;
        if(!rc){
            for(size_t v=0;v<N;v++)if(pins[v] || v+1==N)
                bad|=memcmp(output+2*v,source+2*v,2*sizeof(double))!=0;
            bad|=memcmp(last,output,sizeof output)!=0;
            for(size_t f=0;f<F;f++){
                RmaFace frame={0};double j[4],low=0,high=0;
                if(rma_frame(&mesh,faces+3*f,1,&frame)){bad=1;break;}
                rma_jacobian(&frame,faces+3*f,output,j);rma_singular(j,&low,&high);
                bad|=low<QS_ATTACH_METRIC_MIN-ASM_METRIC_ROUNDOFF || high>QS_ATTACH_METRIC_MAX+ASM_METRIC_ROUNDOFF;
            }
        }
        for(size_t i=0;i<2*N;i++)legacy[i]=42;
        bad|=RibbonMetric_attach(arena,&mesh,&opts,legacy,&report)!=-1;
        bad|=RibbonMetric_project_seed(arena,&mesh,legacy,&seed_report)!=-1;
        for(size_t i=0;i<2*N;i++)bad|=legacy[i]!=42;
        if(bad)fprintf(stderr,"[attach precise test] translation %d polar %d seed %d status %d failed\n",translated,polar,seeded,rc);
        failures+=bad!=0;
    }
    /* A fully pinned precise source cannot be quantized to make it feasible;
     * errors leave both the output and captured coordinates untouched. */
    memset(pins,1,sizeof pins);opts.initial_uv64=NULL;
    RibbonAttachReport report={0};
    for(size_t i=0;i<2*N;i++)output[i]=42;
    failures+=RibbonMetric_attach_uv64(arena,&mesh,&opts,output,&report)!=2;
    for(size_t i=0;i<2*N;i++)failures+=output[i]!=42;
    mesh.uv=legacy;
    failures+=RibbonMetric_attach_uv64(arena,&mesh,&opts,output,&report)!=-1;mesh.uv=NULL;
    opts.initial_uv=legacy;opts.initial_uv64=seed;
    failures+=RibbonMetric_attach_uv64(arena,&mesh,&opts,output,&report)!=-1;
    opts.initial_uv=NULL;opts.initial_uv64=NULL;
    source[0]=NAN;failures+=RibbonMetric_attach_uv64(arena,&mesh,&opts,output,&report)!=-1;
    fprintf(stderr,"[selftest] precise source attachment: %s (%d failures)\n",failures?"FAIL":"ok",failures);
    return failures;
}

static int rma_selftest(void)
{
    enum { W = 7, N = W * W + 1, F = 2 * (W - 1) * (W - 1) };
    float xyz[3 * N] = {0}, original[2 * N] = {0}, output[2 * N] = {0};
    float saved[2 * N] = {0}, translated[3 * N] = {0};
    int32_t faces[3 * F] = {0}; uint8_t pins[N] = {0}, context[F] = {0};
    int failures = 0; size_t nf = 0;
    Arena_T arena = Arena_new();
    failures += rma_precise_input_selftest(arena);
    MeshBinData mesh = {0}; mesh.verts = xyz; mesh.uv = original; mesh.faces = faces;
    mesh.nv = N; mesh.nf = F;
    for (int y = 0; y < W; y++) for (int x = 0; x < W; x++) {
        size_t v = (size_t)(y * W + x);
        xyz[3 * v] = (float)x; xyz[3 * v + 1] = (float)y;
        original[2 * v] = (float)x; original[2 * v + 1] = (float)y;
        pins[v] = (uint8_t)(x == 0 || y == 0 || x + 1 == W || y + 1 == W);
    }
    original[2 * (N - 1)] = 123; original[2 * (N - 1) + 1] = -17;
    original[0] = -0.0f; /* Exact pins preserve the encoding, including signed zero. */
    for (int y = 0; y + 1 < W; y++) for (int x = 0; x + 1 < W; x++) {
        int32_t a = y * W + x;
        faces[3 * nf] = a; faces[3 * nf + 1] = a + 1; faces[3 * nf + 2] = a + W; nf++;
        faces[3 * nf] = a + 1; faces[3 * nf + 1] = a + W + 1; faces[3 * nf + 2] = a + W; nf++;
    }
    RibbonAttachOpts opts = {0}; opts.fixed_vertices = pins; opts.iterations = 1280; opts.seconds = 30;
    RibbonAttachReport report = {0};
    int rc = RibbonMetric_attach(arena, &mesh, &opts, output, &report);
    failures += rc != 0 || report.iterations != 0 || memcmp(output, original, sizeof original) != 0;
    /* Positive and inverted initial faces both have the identity as a known
     * attached solution, with the entire source boundary held exactly. */
    for (int polar = 0; polar < 2; polar++) for (int folded = 0; folded < 2; folded++) {
        opts.fixed_polar = polar;
        original[2 * (3 * W + 3)] = folded ? 4.3f : 3.8f;
        memcpy(saved, original, sizeof original);
        rc = RibbonMetric_attach(arena, &mesh, &opts, output, &report);
        int bad = rc != 0 || report.iterations < 1 || report.metric_failures || report.nonpositive_faces ||
            report.boundary_intersections || memcmp(saved, original, sizeof original);
        for (size_t v = 0; v < N; v++) if (pins[v] || v + 1 == N)
            bad |= memcmp(output + 2 * v, original + 2 * v, 2 * sizeof(float)) != 0;
        failures += bad != 0;
        if (bad) fprintf(stderr, "[attach test] %s repair, polar %d failed: status %d metric %zu orientation %zu excess %.12g\n",
                         folded ? "folded" : "positive", polar, rc, report.metric_failures, report.nonpositive_faces, report.maximum_violation);
        if (!rc && folded) {
            for (size_t i = 0; i < 3 * N; i++) translated[i] = xyz[i] + 1000000;
            float again[2 * N] = {0}; mesh.verts = translated;
            failures += RibbonMetric_attach(arena, &mesh, &opts, again, &report) != 0;
            failures += memcmp(output, again, sizeof output) != 0; mesh.verts = xyz;
        }
        double precise[2*N] = {0}, last_precise[2*N] = {0};
        opts.diagnostic_uv64 = last_precise;
        int precise_rc = RibbonMetric_attach_uv64(arena,&mesh,&opts,precise,&report);
        int precise_bad = precise_rc || report.metric_failures || report.nonpositive_faces || report.boundary_intersections;
        for (size_t v=0;v<N;v++) if (pins[v] || v+1==N) for (size_t d=0;d<2;d++) {
            double expected = original[2*v+d];
            precise_bad |= memcmp(precise+2*v+d,&expected,sizeof expected)!=0;
        }
        precise_bad |= memcmp(precise,last_precise,sizeof precise)!=0;
        precise_bad |= memcmp(saved,original,sizeof original)!=0;
        failures += precise_bad != 0;
        opts.diagnostic_uv64 = NULL;
        if (!precise_bad && polar && folded) {
            /* The authoritative file roundtrip retains solved precision;
             * legacy float readers must refuse, never silently quantize it. */
            char directory[4096] = {0}, path[4096] = {0};
            int disk_bad = ves_selftest_dir(directory,sizeof directory,"attached_uv64") != 0;
            int length = snprintf(path,sizeof path,"%s/solved.vmesh",directory);
            if (length<0 || (size_t)length>=sizeof path) disk_bad=1;
            MeshBinData stored={0}, legacy={0};
            if (!disk_bad) disk_bad |= MeshBin_write_uv64(path,xyz,N,faces,F,precise)!=0;
            if (!disk_bad) disk_bad |= MeshBin_read_precise_arena(arena,path,&stored)!=0;
            if (!disk_bad) {
                disk_bad |= !stored.uv64 || stored.uv || stored.nv!=N || stored.nf!=F;
                if (stored.uv64) disk_bad |= memcmp(stored.uv64,precise,sizeof precise)!=0;
                disk_bad |= memcmp(stored.verts,xyz,sizeof xyz)!=0 || memcmp(stored.faces,faces,sizeof faces)!=0;
                disk_bad |= MeshBin_read_arena(arena,path,&legacy)==0;
                size_t finer=0;
                for(size_t i=0;i<2*N;i++) finer += (size_t)(precise[i]!=(double)(float)precise[i]);
                disk_bad |= !finer;
            }
            failures += disk_bad != 0;
            if (!disk_bad) (void)ves_selftest_clean(directory);
        }
    }
    /* Fully pinned invalid edges prove infeasibility without a solve or write. */
    memset(pins, 1, sizeof pins);
    for (size_t i = 0; i < 2 * N; i++) output[i] = 42;
    rc = RibbonMetric_attach(arena, &mesh, &opts, output, &report);
    failures += rc != 2 || !report.infeasible_fixed_face_edges || report.iterations != 0;
    for (size_t i = 0; i < 2 * N; i++) failures += output[i] != 42;
    {
        double precise[2*N]; for(size_t i=0;i<2*N;i++) precise[i]=42;
        failures += RibbonMetric_attach_uv64(arena,&mesh,&opts,precise,&report)!=2;
        for(size_t i=0;i<2*N;i++) failures += precise[i]!=42;
    }
    /* A pre-existing anisotropic context is a valid fixed point; do not
     * silently demand nominal distortion on every surrounding face. */
    original[2 * (3 * W + 3)] = 3;
    for (int y = 0; y < W; y++) for (int x = 0; x < W; x++) original[2 * (y * W + x)] = .5f * x;
    opts.core_faces = context;
    rc = RibbonMetric_attach(arena, &mesh, &opts, output, &report);
    failures += rc != 0 || memcmp(output, original, sizeof output) != 0;
    /* A compressed context held along three sides can stay unchanged while
     * the free right-hand core expands. A valid explicit map is .5*x up to
     * x=4, then 2+(x-4), with V=y. Asking every interior context face to
     * strictly improve its lower bound would exclude that fixed context. */
    for (int y = 0; y < W; y++) for (int x = 0; x < W; x++) {
        size_t v = (size_t)(y * W + x);
        pins[v] = (uint8_t)(x == 0 || (x <= 4 && (y == 0 || y + 1 == W)));
    }
    for (int y = 0; y + 1 < W; y++) for (int x = 0; x + 1 < W; x++) {
        size_t f = 2 * (size_t)(y * (W - 1) + x);
        context[f] = context[f + 1] = (uint8_t)(x >= 4);
    }
    for (int polar = 0; polar < 2; polar++) {
        opts.fixed_polar = polar;
        opts.iterations = INT_MAX; opts.seconds = 2;
        rc = RibbonMetric_attach(arena, &mesh, &opts, output, &report);
        int bad = rc != 0 || report.metric_failures || report.nonpositive_faces;
        for (size_t v = 0; v < N; v++) if (pins[v])
            bad |= memcmp(output + 2*v, original + 2*v, 2*sizeof(float)) != 0;
        failures += bad != 0;
        if (bad) fprintf(stderr,"[attach test] compressed context polar %d failed: status %d metric %zu excess %.12g double %.12g primal %.12g\n",
                         polar,rc,report.metric_failures,report.maximum_violation,report.double_maximum_violation,report.primal_rms);
    }
    opts.iterations = 1280; opts.seconds = 30;
    mesh.nf = 0; failures += RibbonMetric_attach(arena, &mesh, &opts, output, &report) != -1; mesh.nf = F;
    faces[0] = -1; failures += RibbonMetric_attach(arena, &mesh, &opts, output, &report) != -1; faces[0] = 0;
    faces[1] = 0; failures += RibbonMetric_attach(arena, &mesh, &opts, output, &report) != -1 || report.degenerate_faces != 1;
    /* Projection invariance under output rotation, reflection repair, and
     * closed-bound fixed points independently exercise the local operation. */
    for (int k = 0; k < 20; k++) {
        double angle = .37 * k, c = cos(angle), s = sin(angle);
        double j[4] = {.9 * c, -1.1 * s, .9 * s, 1.1 * c}, z[4] = {0}, lo = 0, hi = 0;
        failures += rma_project(j, .75, 1.25, z) != 0;
        for (size_t d = 0; d < 4; d++) failures += fabs(j[d] - z[d]) > 1e-12;
        j[2] = -j[2]; j[3] = -j[3];
        failures += rma_project(j, .75, 1.25, z) != 0;
        rma_singular(z, &lo, &hi);
        failures += lo < .75 - 1e-12 || hi > 1.25 + 1e-12 || z[0] * z[3] - z[1] * z[2] <= 0;
    }
    /* The derived encoding reserve bounds actual face-Jacobian rounding at
     * different rotations and canvas magnitudes, including float bin edges. */
    faces[1] = 1;
    RmaFace frame = {0}; failures += rma_frame(&mesh, faces, 1, &frame) != 0;
    {
        double lower = 0, upper = 0;
        frame.fixed_edge_min = .750002; frame.fixed_edge_max = 1.249998;
        rma_projection_bounds(&frame, .0002, &lower, &upper);
        failures += !(lower > .75 && lower < frame.fixed_edge_min &&
                      upper < 1.25 && upper > frame.fixed_edge_max);
        frame.fixed_edge_min = .75; frame.fixed_edge_max = 1.25;
        rma_projection_bounds(&frame, .0002, &lower, &upper);
        failures += lower != .75 || upper != 1.25;
        frame.fixed_edge_min = DBL_MAX; frame.fixed_edge_max = 0;
        /* The optional margin must contain the original context even at an
         * active no-worsening bound, without loosening either hard bound. */
        failures += rma_frame(&mesh, faces, 0, &frame) != 0;
        rma_projection_bounds(&frame, .0002, &lower, &upper);
        failures += fabs(lower - .5) > 1e-14 || upper < 1 || upper > 1.25;
    }
    int32_t free_map[N]; for (size_t i = 0; i < N; i++) free_map[i] = (int32_t)i;
    for (int trial = 0; trial < 60; trial++) {
        double precise_uv[2 * N] = {0}, rounded[2 * N] = {0};
        double offset = trial < 20 ? 1024 : trial < 40 ? 4096 : 1000000;
        double c = cos(.17 * trial), s = sin(.17 * trial);
        for (size_t v = 0; v < N; v++) {
            precise_uv[2*v] = offset + .81*c*xyz[3*v] - 1.1*s*xyz[3*v+1];
            precise_uv[2*v+1] = offset + .81*s*xyz[3*v] + 1.1*c*xyz[3*v+1];
            rounded[2*v] = (float)precise_uv[2*v]; rounded[2*v+1] = (float)precise_uv[2*v+1];
        }
        double reserve = rma_rounding_reserve(&frame, faces, precise_uv, free_map);
        double a[4] = {0}, b[4] = {0}, error = 0;
        rma_jacobian(&frame, faces, precise_uv, a); rma_jacobian(&frame, faces, rounded, b);
        for (size_t k = 0; k < 4; k++) error += (a[k]-b[k])*(a[k]-b[k]);
        failures += sqrt(error) > reserve + 1e-12;
    }
    /* Convex projection: feasibility, idempotence, and its variational
     * inequality against independently constructed feasible matrices. */
    for (int trial = 0; trial < 400; trial++) {
        double angle = .13 * trial, c = cos(angle), s = sin(angle);
        double base[4] = {c,-s,s,c};
        double input[4] = {2.3*sin(.37*trial),2.1*cos(.31*trial),
                           1.9*sin(.71*trial+.2),2.5*cos(.53*trial+.1)};
        double out[4] = {0}, again[4] = {0}, low = 0, high = 0;
        failures += MetricCone_project(input, base, .75, 1.25, 0, out) != 0;
        double a = c*out[0]+s*out[2], b = c*out[1]+s*out[3];
        double cc = -s*out[0]+c*out[2], d = -s*out[1]+c*out[3];
        double symmetric_min = .5*(a+d-hypot(a-d,b+cc));
        rma_singular(out,&low,&high);
        failures += symmetric_min < .75-1e-11 || low < .75-1e-11 || high > 1.25+1e-11;
        failures += MetricCone_project(out,base,.75,1.25,0,again) != 0;
        for (size_t k=0;k<4;k++) failures += fabs(again[k]-out[k]) > 1e-10;
        for (int witness=0;witness<17;witness++) {
            double t=.15+.02*sin(witness), p=1+.05*cos(witness), q=.1*sin(2*witness);
            double r=t*cos(.7*witness), v=t*sin(.7*witness);
            double aa=p+r, bb=v-q, gg=v+q, dd=p-r;
            double feasible[4]={c*aa-s*gg,c*bb-s*dd,s*aa+c*gg,s*bb+c*dd};
            double inner=0;
            for (size_t k=0;k<4;k++) inner+=(input[k]-out[k])*(feasible[k]-out[k]);
            failures += inner > 1e-10;
        }
    }
    /* Nearest float rounding violates an active context bound; the other
     * enclosing U float is exactly the original feasible coordinate. */
    {
        float points[9] = {0,0,0,1,0,0,0,1,0};
        float old[6] = {4096,4096,4097,4096,4096,4096.5f};
        int32_t triangle[3] = {0,1,2}, mapping[3] = {-1,-1,0};
        double exact[6] = {4096,4096,4097,4096,4096,4096.5}, encoded[6] = {0};
        double ulp = (double)nextafterf(4096,INFINITY)-4096;
        exact[4] += .6*ulp; exact[5] += ulp*ulp;
        for (size_t i=0;i<6;i++) encoded[i]=(float)exact[i];
        MeshBinData small={0}; small.verts=points;small.uv=old;small.faces=triangle;small.nv=3;small.nf=1;
        RmaFace s={0}; RibbonAttachReport before={0}, after={0}; size_t sweeps=0;
        failures += rma_frame(&small,triangle,0,&s)!=0;
        uint8_t obstruction=255;
        rma_measure(&small,&s,exact,&before,&obstruction); failures += before.metric_failures!=0 || obstruction!=0;
        rma_measure(&small,&s,encoded,&before,&obstruction); failures += before.metric_failures!=1 || obstruction!=RIBBON_ATTACH_METRIC;
        size_t updates=rma_encode(arena,&small,&s,mapping,exact,encoded,0,ves_clock_sec()+1,&sweeps);
        rma_measure(&small,&s,encoded,&after,NULL);
        failures += updates==0 || sweeps==0 || after.metric_failures || after.nonpositive_faces;
        for(size_t i=0;i<4;i++) failures += encoded[i]!=(double)old[i];
        for(size_t i=4;i<6;i++) failures += fabs(encoded[i]-exact[i])>ulp;
        double saved_encoding[6];memcpy(saved_encoding,encoded,sizeof encoded);
        failures += rma_encode(arena,&small,&s,mapping,exact,encoded,0,ves_clock_sec()-1,&sweeps)!=0;
        failures += memcmp(saved_encoding,encoded,sizeof encoded)!=0;
        /* No feasible value occurs in the enclosing U pair, while adjacent
         * lattice descent can recover the exact no-shear lower-bound map.
         * Keep the whole pinned base edge byte-exact in both search modes. */
        old[5] = 4096.75f;
        exact[4] = 4096 + 1.6*ulp; exact[5] = old[5];
        for (size_t i=0;i<6;i++) encoded[i]=(float)exact[i];
        failures += rma_frame(&small,triangle,1,&s)!=0;
        rma_encode(arena,&small,&s,mapping,exact,encoded,0,ves_clock_sec()+1,&sweeps);
        rma_measure(&small,&s,encoded,&before,NULL); failures += before.metric_failures!=1;
        size_t star[1] = {0};
        double previous_cost = rma_encoding_cost(&small,&s,encoded,star,1);
        updates = rma_encode(arena,&small,&s,mapping,exact,encoded,1,ves_clock_sec()+1,&sweeps);
        rma_measure(&small,&s,encoded,&after,NULL);
        failures += !updates || after.metric_failures || after.nonpositive_faces;
        failures += rma_encoding_cost(&small,&s,encoded,star,1) >= previous_cost;
        for(size_t i=0;i<4;i++) failures += encoded[i]!=(double)old[i];
        memcpy(saved_encoding,encoded,sizeof encoded);
        failures += rma_encode(arena,&small,&s,mapping,exact,encoded,1,ves_clock_sec()-1,&sweeps)!=0;
        failures += memcmp(saved_encoding,encoded,sizeof encoded)!=0;
    }
    Arena_dispose(&arena);
    fprintf(stderr, "[selftest] attached source UV: %s (%d failures)\n", failures ? "FAIL" : "ok", failures);
    return failures;
}
