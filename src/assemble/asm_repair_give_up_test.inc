/* (2026-11-03, vesuvius-c-4c) The closure stall (apr_closure_stalled, opts.closure_stall) on the PHerc1203 core
 * crop's own closure trajectories (violations: the worst residual's excess over 4 vox): a hopeless one (a144793_c133699,
 * an excess of 84.5 vox, 0.02% per iteration from its third; 800 s more in the engine) stalls after its fourth iteration;
 * the qualified one that slowed at an excess of 0.46 vox (below the stall's 4-vox floor) and then closed (a143844_c143229)
 * never stalls; a steady descent never stalls; a rejected or fast iteration resets the run. */
static int apr_closure_stall_control(void)
{
    const double hopeless[]={84.5056627,81.8636168,81.2235735,81.2037394,81.1839048,81.1770109,81.1439375,81.14004,81.1235945};
    const double closed[]={15.1288,.825405,.619372,.464689,.464235,.464008,0};
    const double steady[]={50,45,40.5,36.45,32.8,29.5,26.6,23.9,21.5,19.4};
    const struct {const double *v;size_t n;int expect;} cases[]={{hopeless,9,4},{closed,7,0},{steady,10,0}};
    int failures=0;
    for(size_t c=0;c<sizeof cases/sizeof *cases;c++){
        int run=0,at=0;
        for(size_t i=1;i<cases[c].n && !at;i++)if(apr_closure_stalled(cases[c].v[i-1],cases[c].v[i],&run))at=(int)i;
        if(at!=cases[c].expect)failures++;
    }
    int run=1;if(apr_closure_stalled(50,40,&run) || run)failures++;            /* a fast iteration resets the run */
    run=1;if(!apr_closure_stalled(50,49.99,&run) || run!=2)failures++;          /* a second slow one above the floor stalls */
    run=1;if(apr_closure_stalled(3,2.999,&run) || run)failures++;               /* an excess below the floor never counts */
    fprintf(stderr,"  seam closure stall at an excess above the seam tolerance (crop trajectories: hopeless stops after 4, qualified never): %s (%d failures)\n",
        failures?"FAIL":"ok",failures);
    return failures;
}

/* (2026-11-04, vesuvius-c-4c, the overlap fix) opts.give_up_stalled_clearance on the give-up's fixture (a bar between
 * two fixed walls that no motion separates): the clearance before source closure ends with contacts left (by its stall
 * rule or with no step accepted), and the solve ends there: no source restoration (no separation tried), no
 * closure, contacts left, the walls never move. Off, the same solve runs its source restoration. */
static int apr_give_up_stalled_clearance_control(void)
{
    Arena_T arena=Arena_new();AsmRun run={0};run.arena=arena;run.n_charts=3;
    AsmChart charts[3]={{0}};float xyz[3][12],uv[3][8];int32_t faces[]={0,1,2,0,2,3};
    const double box[3][4]={{0,0,32,64},{20,24,52,40},{40,0,72,64}};
    run.charts=charts;
    for(int c=0;c<3;c++){
        AsmChart *ch=charts+c;ch->id=c;ch->parent=-1;ch->nv=4;ch->nf=2;ch->xyz=xyz[c];ch->uv=uv[c];ch->faces=faces;
        ch->placed=1;ch->placement_state=ASM_PLACE_ROOT;
        for(int k=0;k<4;k++){
            double x=box[c][k==1 || k==2?2:0],y=box[c][k>=2?3:1];
            uv[c][2*k]=(float)x;uv[c][2*k+1]=(float)y;
            xyz[c][3*k]=(float)x;xyz[c][3*k+1]=(float)y;xyz[c][3*k+2]=(float)(20*c);
        }
    }
    AsmField *f=AsmField_new(arena,&run);if(!f){Arena_dispose(&arena);return 1;}
    double saved[24];memcpy(saved,f->uv,sizeof saved);uint8_t fixed[]={1,0,1};
    int failures=0;size_t gave_up[2]={0,0},skipped[2]={0,0},closure[2]={0,0},pairs[2]={0,0},stalls[2]={0,0},stuck[2]={0,0};
    for(int on=0;on<2;on++){
        memcpy(f->uv,saved,sizeof saved);
        if(AsmContacts_rebuild(f->contacts,f->uv)){failures++;break;}
        AsmRepairOpts opts;AsmRepair_defaults(&opts);opts.fixed_charts=fixed;opts.give_up_stalled_clearance=on;
        opts.clearance_first=1;opts.stall_steps=ASM_REPAIR_HIERARCHY_STALL_STEPS;opts.stall_ratio=ASM_REPAIR_HIERARCHY_STALL_RATIO;
        opts.deadline=ves_clock_sec()+60;
        AsmRepairStats stats={0};stats.first_metric_chart=-1;AsmContactStats after={0};
        if(apr_solve(f,&opts,&stats) || AsmContacts_measure(f->contacts,f->uv,NULL,NULL,NULL,&after) || !after.complete){failures++;continue;}
        gave_up[on]=stats.restoration_gave_up;skipped[on]=stats.restoration_skipped_contacts;stalls[on]=stats.stall_stops;
        stuck[on]=stats.clearance_stuck_stops;
        closure[on]=stats.closure_steps+stats.post_closure_clearance_steps;pairs[on]=after.pairs;
        if(!after.pairs)failures++;                                                  /* nothing separates the bar */
        if(memcmp(saved,f->uv,8*sizeof(double)) || memcmp(saved+16,f->uv+16,8*sizeof(double)))failures++;   /* walls fixed */
        for(size_t k=0;k<24;k++)if(!isfinite(f->uv[k]))failures++;
    }
    /* on: the clearance stalled or accepted no step, one give-up, no separation tried, no closure; off: the source
     * restoration ran */
    if(!(stalls[1] || stuck[1]) || gave_up[1]!=1 || skipped[1] || closure[1])failures++;
    if(gave_up[0] || !skipped[0])failures++;
    fprintf(stderr,"  give-up after a stalled or stuck clearance (the overlap fix): stalls %zu/%zu, stuck %zu/%zu, gave up %zu/%zu "
        "(off/on), separations tried %zu/%zu, closure steps %zu/%zu, contacts left %zu/%zu: %s (%d failures)\n",stalls[0],stalls[1],
        stuck[0],stuck[1],gave_up[0],gave_up[1],skipped[0],skipped[1],closure[0],closure[1],pairs[0],pairs[1],failures?"FAIL":"ok",failures);
    Arena_dispose(&arena);return failures;
}

/* (2026-11-03, vesuvius-c-4c) The give-up (opts.give_up_unseparated): a restoration whose contact separation
 * failed with contacts left ends there, skipping closure and the post-closure clearance, and restores its
 * retained archive as on any other end. A movable bar overlaps two fixed walls from opposite sides; the gap
 * between the walls (8) is narrower than the bar in every orientation (16 x 32), so no translation separates
 * it, its overlap is flat under translation (the general phase has no force to slide it out) and the metric
 * bounds forbid squeezing it through. Rule on: one give-up, no closure, contacts left. Rule off: the same
 * failed separation and the full path. Both end on the same retained field; the walls never move. */
static int apr_give_up_control(void)
{
    Arena_T arena=Arena_new();AsmRun run={0};run.arena=arena;run.n_charts=3;
    AsmChart charts[3]={{0}};float xyz[3][12],uv[3][8];int32_t faces[]={0,1,2,0,2,3};
    const double box[3][4]={{0,0,32,64},{20,24,52,40},{40,0,72,64}};   /* wall, bar, wall: 12 overlap each side */
    run.charts=charts;
    for(int c=0;c<3;c++){
        AsmChart *ch=charts+c;ch->id=c;ch->parent=-1;ch->nv=4;ch->nf=2;ch->xyz=xyz[c];ch->uv=uv[c];ch->faces=faces;
        ch->placed=1;ch->placement_state=ASM_PLACE_ROOT;
        for(int k=0;k<4;k++){
            double x=box[c][k==1 || k==2?2:0],y=box[c][k>=2?3:1];
            uv[c][2*k]=(float)x;uv[c][2*k+1]=(float)y;
            xyz[c][3*k]=(float)x;xyz[c][3*k+1]=(float)y;xyz[c][3*k+2]=(float)(20*c);
        }
    }
    AsmField *f=AsmField_new(arena,&run);if(!f){Arena_dispose(&arena);return 1;}
    double saved[24],result[2][24];memcpy(saved,f->uv,sizeof saved);uint8_t fixed[]={1,0,1};
    int failures=0;size_t gave_up[2]={0,0},skipped[2]={0,0},closure[2]={0,0},pairs[2]={0,0};
    AsmContactStats before={0};
    if(AsmContacts_measure(f->contacts,f->uv,NULL,NULL,NULL,&before) || !before.complete || before.pairs<2)failures++;
    for(int on=0;on<2;on++){
        memcpy(f->uv,saved,sizeof saved);
        if(AsmContacts_rebuild(f->contacts,f->uv)){failures++;break;}
        AsmRepairOpts opts;AsmRepair_defaults(&opts);opts.fixed_charts=fixed;opts.give_up_unseparated=on;
        opts.deadline=ves_clock_sec()+60;
        AsmRepairStats stats={0};stats.first_metric_chart=-1;
        AsmContactStats after={0};
        if(apr_solve(f,&opts,&stats) || AsmContacts_measure(f->contacts,f->uv,NULL,NULL,NULL,&after) || !after.complete){failures++;continue;}
        gave_up[on]=stats.restoration_gave_up;skipped[on]=stats.restoration_skipped_contacts;
        closure[on]=stats.closure_steps+stats.post_closure_clearance_steps;pairs[on]=after.pairs;
        if(!after.pairs || !stats.restoration_skipped_contacts)failures++;      /* the separation was tried and failed */
        if(stats.restoration_gave_up!=(size_t)on)failures++;
        if(on && closure[on])failures++;                                          /* closure skipped */
        if(memcmp(saved,f->uv,8*sizeof(double)) || memcmp(saved+16,f->uv+16,8*sizeof(double)))failures++;   /* walls fixed */
        for(size_t k=0;k<24;k++)if(!isfinite(f->uv[k]))failures++;
        memcpy(result[on],f->uv,sizeof result[on]);
    }
    /* the retained archive is restored: the give-up ends on the field the full path ends on */
    if(!failures && memcmp(result[0],result[1],sizeof result[0]))failures++;
    fprintf(stderr,"  restoration give-up after a failed contact separation: gave up %zu/%zu (off/on), failed separations %zu/%zu, "
        "closure steps %zu/%zu, contacts %zu -> %zu/%zu pairs, retained field identical: %s (%d failures)\n",
        gave_up[0],gave_up[1],skipped[0],skipped[1],closure[0],closure[1],before.pairs,pairs[0],pairs[1],failures?"FAIL":"ok",failures);
    Arena_dispose(&arena);return failures;
}
