static int ams_selftest(void)
{
    enum {N=9, NV=N*N, NF=2*(N-1)*(N-1)}; int failures = 0;
    for (int test = 0; test < 9; test++) {
        Arena_T arena = Arena_new(); AsmRun run = {0}; run.arena = arena;
        AsmChart charts[2] = {{0}}; float xyz[2][3*(NV+1)], uv[2][2*(NV+1)]; int32_t faces[2][3*(NF+1)], vid[2][NV+1];
        AsmCorr corr = {0}; corr.va = 4*N+N-1; corr.vb = test == 1 ? corr.va : 4*N; corr.valid = 3;
        if (test == 4) corr.va = 4*N+4;
        for (int c = 0; c < 2; c++) {
            for (int y = 0; y < N; y++) for (int x = 0; x < N; x++) {
                int v = y*N+x; vid[c][v] = v;
                xyz[c][3*v] = (float)(10*c+x); xyz[c][3*v+1] = (float)y; xyz[c][3*v+2] = 0;
                uv[c][2*v] = (float)x; uv[c][2*v+1] = (float)y;
                if (x+1 < N && y+1 < N) { int32_t tri[] = {v,v+1,v+N+1,v,v+N+1,v+N}; memcpy(faces[c]+6*(y*(N-1)+x),tri,sizeof tri); }
            }
            AsmChart *ch = charts+c; ch->id = c; ch->nv = NV; ch->nf = NF; ch->xyz = xyz[c]; ch->uv = uv[c];
            ch->faces = faces[c]; ch->vid = vid[c]; ch->placed = 1; ch->placement_state = ASM_PLACE_ROOT;
            if (test == 7 || (test == 8 && c == 1)) ch->flags = ASM_CHART_MIRROR;
            ch->pose_x = test == 7 ? 1e9 : 0; ch->pose_y = test == 7 ? -1e9 : 0;
        }
        if (test == 2) for (int t = 0; t < NF; t++) {
            int32_t v = faces[1][3*t+1]; faces[1][3*t+1] = faces[1][3*t+2]; faces[1][3*t+2] = v;
        }
        if (test == 3 || test == 5) {
            vid[0][NV] = corr.va; memcpy(xyz[0]+3*NV,xyz[0]+3*corr.va,3*sizeof(float)); memcpy(uv[0]+2*NV,uv[0]+2*corr.va,2*sizeof(float));
            charts[0].nv++;
            for (int k = 0; k < 3*NF; k++) if (faces[0][k] == corr.va) { faces[0][k] = NV; break; }
            if (test == 5) xyz[0][3*NV] += .25f;
        }
        if (test == 6) { memcpy(faces[0]+3*NF,faces[0],3*sizeof(int32_t)); charts[0].nf++; }
        run.charts = charts; run.n_charts = 2;
        AsmField *f = AsmField_new_local(arena,&run,NULL,NULL); AmsSide a = {0}, b = {0};
        int valid = f && ams_sides(arena,f,0,&corr,1,0,&a) && ams_sides(arena,f,1,&corr,1,1,&b);
        double source = 0, mapped = 0;
        for (int d = 0; d < 3; d++) source += a.source[d]*b.source[d];
        for (int d = 0; d < 2; d++) mapped += a.uv[d]*b.uv[d];
        int okay = test == 5 || test == 6 ? !valid : test == 4 ? valid && !a.valid :
            valid && a.valid && b.valid && fabs(source-(test == 1 ? 1 : -1)) < 1e-12 && fabs(mapped-(test == 1 || test == 8 ? 1 : -1)) < 1e-12;
        fprintf(stderr,"  native source boundary sides %d: %s\n",test,okay?"ok":"FAIL"); failures += !okay;
        Arena_dispose(&arena);
    }
    return failures;
}
