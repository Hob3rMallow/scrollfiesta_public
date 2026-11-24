/* Fine material acceptance shares the contact transaction's immutable before
 * and complete trial. Source25/chart95/seams keep their stronger guards.
 * Generated faces retain the native membrane [0.5,2] envelope; a face already
 * outside it has no additional distortion budget. This does not certify a bad
 * birth surface, unknown signal, or an initially misaligned reading frame. */
typedef struct AgjMaterialChart { size_t id; int side; AftChart fibre; } AgjMaterialChart;
typedef struct AgjMaterialTransfer {
    const AsmRun *run;size_t n_source,n;AgjMaterialChart *chart;
} AgjMaterialTransfer;
typedef struct AgjMaterialStats {
    size_t faces,unchanged_charts,metric_bad_before,metric_bad_after,metric_worsened;
    size_t orientation_worsened,invalid_geometry,invalid_trial;
    size_t fibre_measured,fibre_unknown,fibre_regressed,fibre_invalid;
} AgjMaterialStats;

/* (2026-10-27, join_fast_v1) ASM_GJ_JOIN_FIBRE as a variable, so the fibre transaction's selftest still runs it */
static int agj_join_fibre = ASM_GJ_JOIN_FIBRE;

static int agj_material_new(Arena_T arena,const AsmRun *run,const size_t *one,size_t n_one,
                            const size_t *two,size_t n_two,size_t n_source,const ApgEvidence *e,
                            AgjMaterialTransfer *out)
{
    memset(out,0,sizeof *out);out->run=run;out->n_source=n_source;
    if(n_one>SIZE_MAX-n_two || n_one+n_two>SIZE_MAX/sizeof *out->chart)return -1;
    out->n=n_one+n_two;out->chart=ARENA_CALLOC(arena,out->n?out->n:1,sizeof *out->chart);
    /* Later transactions retain the established baseline physical family. A
     * rigid join rotation is measured, never transported out of the baseline. */
    AftEvidence evidence={e?e->fp:NULL,e?e->fx:NULL,e?e->fy:NULL,NULL};
    for(size_t k=0;k<out->n;k++){
        AgjMaterialChart *c=out->chart+k;c->side=k>=n_one;c->id=c->side?two[k-n_one]:one[k];
        if(c->id>=run->n_charts)return -1;
        /* (2026-10-27, join_fast_v1) ASM_GJ_JOIN_FIBRE 0: no SD2 samples -- fibre alignment is restored after the joins */
        if(agj_join_fibre && aft_prepare(arena,run->charts+c->id,&evidence,&c->fibre))return -1;
    }
    return 0;
}

static int agj_material_face_changed(const double *before,const double *trial,const int32_t *f)
{
    for(int k=0;k<3;k++)if(memcmp(before+2*(size_t)f[k],trial+2*(size_t)f[k],2*sizeof(double)))return 1;
    return 0;
}

static void agj_material_geometry(const AsmChart *ch,const double *before,const double *trial,
                                  int mirror,AgjMaterialStats *s)
{
    for(size_t t=0;t<ch->nf;t++){
        const int32_t *f=ch->faces+3*t;double tol0=0,tol1=0;
        s->faces++;
        double d0=agj_fine_det(before,f,&tol0),d1=agj_fine_det(trial,f,&tol1);
        int changed=agj_material_face_changed(before,trial,f);
        if(!isfinite(d1)){s->invalid_trial++;continue;}
        if(isfinite(d0) && fabs(d0)>tol0){
            double sign=d0<0?-1:1;if(mirror)sign=-sign;
            if(sign*d1<=tol1)s->orientation_worsened++;
            if(!mirror && agj_fine_face_step(before,trial,f)<1)s->orientation_worsened++;
        }else if(changed)s->invalid_trial++;
        AsmChart one=*ch;AsmMetricFace ref;one.nf=1;one.faces=(int32_t *)f;
        double lo0=0,hi0=0,lo1=0,hi1=0;
        int valid=AsmMetric_prepare(&one,&ref)==0;
        int a=valid && agj_fine_sigma(before,f,&ref,&lo0,&hi0);
        int b=valid && agj_fine_sigma(trial,f,&ref,&lo1,&hi1);
        s->metric_bad_before+=!a || !AsmMetric_in_band(lo0,hi0,.5,2);
        s->metric_bad_after+=!b || !AsmMetric_in_band(lo1,hi1,.5,2);
        if(!valid){s->invalid_geometry+=changed;continue;}
        if(!b || (!a && changed)){s->invalid_trial++;continue;}
        if(a && (lo1+ASM_METRIC_ROUNDOFF<fmin(.5,lo0) || hi1-ASM_METRIC_ROUNDOFF>fmax(2,hi0)))s->metric_worsened++;
    }
}

static int agj_material_check(const AgjMaterialTransfer *m,const AgjContactTransfer *c,int mirror_second,
                              AgjMaterialStats *s)
{
    memset(s,0,sizeof *s);
    for(size_t k=0;k<m->n;k++){
        const AgjMaterialChart *mc=m->chart+k;const AsmChart *ch=m->run->charts+mc->id;
        if(mc->id>=c->n_charts || c->offset[mc->id]==SIZE_MAX){s->invalid_trial++;continue;}
        const double *before=c->before+2*c->offset[mc->id],*trial=c->trial+2*c->offset[mc->id];
        if(!memcmp(before,trial,2*ch->nv*sizeof *before)){s->unchanged_charts++;continue;}
        for(size_t v=0;v<2*ch->nv;v++)s->invalid_trial+=!isfinite(trial[v]);
        if(mc->id>=m->n_source)agj_material_geometry(ch,before,trial,mc->side && mirror_second,s);
        if(!agj_join_fibre)continue;
        AftStats fibre={0};int rc=aft_check(&mc->fibre,before,trial,&fibre);
        s->fibre_measured+=fibre.measured;
        s->fibre_unknown+=fibre.unknown_missing+fibre.unknown_presence+fibre.unknown_tangent;
        s->fibre_regressed+=fibre.regressed;
        s->fibre_invalid+=fibre.invalid_geometry+fibre.invalid_uv+(rc<0);
    }
    return s->metric_worsened || s->orientation_worsened || s->invalid_geometry || s->invalid_trial ||
           s->fibre_regressed || s->fibre_invalid;
}

static void agj_material_report(const char *phase,const AgjMaterialStats *s,int refused)
{
#pragma omp critical(agj_fine_log)
    fprintf(stderr,"[fine material] %s: %zu generated faces, outside native[.5,2] %zu -> %zu, %zu worsened, %zu winding/path, %zu invalid geometry, %zu invalid trial; fibre %zu observed, %zu unknown, %zu regressed, %zu invalid; %zu unchanged charts; %s (non-regression only)\n",
        phase,s->faces,s->metric_bad_before,s->metric_bad_after,s->metric_worsened,s->orientation_worsened,s->invalid_geometry,s->invalid_trial,
        s->fibre_measured,s->fibre_unknown,s->fibre_regressed,s->fibre_invalid,s->unchanged_charts,refused?"refused; all faces retained":"accepted");
}

/* (2026-11-02, flex4) the generated-material polish against the material check itself: a 12 x 12 generated grid (unit cells)
 * whose join displacement moves its centre 1.6 in u (its faces stretched past the native [0.5, 2] envelope): the check counts
 * them; agj_gen_polish polishes; the check then passes (no worsened, flipped or invalid face); vertices past the rings stay; the
 * override table re-applied to the unpolished trial gives the polished one bit for bit; the mirrored second side the same; an
 * unchanged chart is left alone. */
static int agj_selftest_gen_polish(void)
{
    enum { K = 12, NV = K*K, NF = 2*(K-1)*(K-1) };
    static float xyz[3*NV]; static int32_t faces[3*NF]; static double before[2*NV], trial[2*NV], keep[2*NV], again[2*NV];
    for (int j = 0; j < K; j++) for (int i = 0; i < K; i++) {
        size_t v = (size_t)(j*K+i); xyz[3*v] = 0; xyz[3*v+1] = (float)j; xyz[3*v+2] = (float)i;
    }
    for (int j = 0, t = 0; j < K-1; j++) for (int i = 0; i < K-1; i++) {
        int32_t a = j*K+i, b = a+1, c = a+K+1, d = a+K;
        faces[3*t] = a; faces[3*t+1] = b; faces[3*t+2] = c; t++;
        faces[3*t] = a; faces[3*t+1] = c; faces[3*t+2] = d; t++;
    }
    const size_t centre = (size_t)(6*K+6), far_v = 0;
    int fails = 0, was = agj_gen_polish_on; agj_gen_polish_on = 1;
    Arena_T arena = Arena_new(); AgjProxy px; memset(&px, 0, sizeof px);
    AsmChart ch; memset(&ch, 0, sizeof ch); ch.nv = NV; ch.nf = NF; ch.xyz = xyz; ch.faces = faces;
    for (int mirror = 0; mirror < 2; mirror++) {
        double sgn = mirror ? -1 : 1;                             /* a mirrored join lays the second side reflected */
        for (size_t v = 0; v < NV; v++) {
            before[2*v] = (double)(v%K); before[2*v+1] = (double)(v/K);
            trial[2*v] = sgn*(double)(v%K); trial[2*v+1] = (double)(v/K);
        }
        trial[2*centre] = sgn*7.6;                                /* 1.6 along u: its faces past 2x */
        AgjMaterialStats s; memset(&s, 0, sizeof s); agj_material_geometry(&ch, before, trial, mirror, &s);
        if (!s.metric_worsened) fails++;
        memcpy(keep, trial, sizeof keep); px.n_ovr = 0;
        long moved = agj_gen_polish(arena, &ch, before, trial, mirror, 9, &px);
        memset(&s, 0, sizeof s); agj_material_geometry(&ch, before, trial, mirror, &s);
        if (moved <= 0 || s.metric_worsened || s.orientation_worsened || s.invalid_trial || s.invalid_geometry) fails++;
        if (trial[2*far_v] != keep[2*far_v] || trial[2*far_v+1] != keep[2*far_v+1]) fails++;
        if (px.n_ovr != (size_t)moved) fails++;
        qsort(px.ovr, px.n_ovr, sizeof *px.ovr, agj_ovr_cmp);
        memcpy(again, keep, sizeof again); agj_fine_ovr_apply(&px, 9, again);
        if (memcmp(again, trial, sizeof again)) fails++;
    }
    for (size_t v = 0; v < NV; v++) { before[2*v] = (double)(v%K); before[2*v+1] = (double)(v/K); }   /* unchanged: nothing */
    memcpy(trial, before, sizeof trial); px.n_ovr = 0;
    if (agj_gen_polish(arena, &ch, before, trial, 0, 9, &px) != 0 || memcmp(trial, before, sizeof trial) || px.n_ovr) fails++;
    agj_proxy_free(&px); Arena_dispose(&arena); agj_gen_polish_on = was;
    memset(&agj_gen_polish_tally, 0, sizeof agj_gen_polish_tally);
    fprintf(stderr, "  generated-material polish (faces past [0.5, 2] polished then the material check passes, far vertices fixed, "
                    "override table bit for bit, mirrored second side, unchanged chart untouched): %s\n", fails ? "FAIL" : "ok");
    return fails;
}
