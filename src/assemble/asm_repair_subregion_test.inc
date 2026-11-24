/* Subregion controls: the verdict rules on measured pieces, and the pass on
 * the 3x3 grid (arl_fixture) cut into two pieces by three cross-wrap vetoes
 * between its first and second rows. */

static int ahs_verdict(const AhsPiece *p,const AhsOpts *o,unsigned want,unsigned want_why,const char *want_class)
{
    AhsPiece q=*p;unsigned why=0;q.decision=ahs_classify(&q,o,&why);
    if(q.decision==want && why==want_why && !strcmp(ahs_class(&q,o),want_class))return 0;
    fprintf(stderr,"  subregion verdict FAIL: area %.0f charts %zu fitted %zu spread %.1f arch %.0f extent %.0f dislocated %zu soft %.0f "
        "unplaced %.0f -> decision %u why %u class %s (want %u %u %s)\n",p->area,p->charts,p->fitted,p->spread_deg,p->arch,p->extent,
        p->dislocated_corr,p->soft_area,p->unplaced_area,q.decision,why,ahs_class(&q,o),want,want_why,want_class);
    return 1;
}

static int ahs_verdict_control(void)
{
    int failures=0;AhsOpts o;ahs_defaults(&o,40000);
    AhsPiece clean;memset(&clean,0,sizeof clean);
    clean.area=1e6;clean.charts=50;clean.fitted=50;clean.spread_deg=3;clean.arch=40;clean.extent=20000;clean.group=SIZE_MAX;
    AhsPiece p=clean;
    failures+=ahs_verdict(&p,&o,0,0,"clean_sheet");
    p=clean;p.area=39999;p.spread_deg=40;p.dislocated_corr=1000;            /* kibble, however messy */
    failures+=ahs_verdict(&p,&o,0,0,"kibble");
    p=clean;p.charts=7;p.fitted=7;p.spread_deg=40;p.dislocated_corr=1000;   /* an individual sheet */
    failures+=ahs_verdict(&p,&o,0,0,"individual_sheet");
    p=clean;p.spread_deg=20;                                                /* a sprawl by its spread */
    failures+=ahs_verdict(&p,&o,AHS_STRAIGHTEN,AHS_WHY_SPRAWL,"candidate");
    p=clean;p.arch=585;p.extent=40724;                                      /* z-tall region 700: a sprawl by its bend */
    failures+=ahs_verdict(&p,&o,AHS_STRAIGHTEN,AHS_WHY_SPRAWL,"candidate");
    p=clean;p.arch=300;p.extent=40724;                                      /* under 1% of its extent */
    failures+=ahs_verdict(&p,&o,0,0,"clean_sheet");
    p=clean;p.fitted=7;p.spread_deg=40;                                     /* too few fitted charts to judge the shape */
    failures+=ahs_verdict(&p,&o,0,0,"clean_sheet");
    p=clean;p.area=5e5;p.spread_deg=40;p.arch=5000;                         /* a sprawl, but not a big piece */
    failures+=ahs_verdict(&p,&o,0,0,"clean_sheet");
    p=clean;p.dislocated_corr=24;                                           /* both sides of one edge, dislocated */
    failures+=ahs_verdict(&p,&o,AHS_TIGHTEN,AHS_WHY_DISLOCATED,"candidate");
    p=clean;p.area=5e5;p.dislocated_corr=24;                                /* ... at any size above kibble */
    failures+=ahs_verdict(&p,&o,AHS_TIGHTEN,AHS_WHY_DISLOCATED,"candidate");
    p=clean;p.dislocated_corr=23;
    failures+=ahs_verdict(&p,&o,0,0,"clean_sheet");
    p=clean;p.soft=3;p.soft_area=5e4;                                       /* a big piece's soft neighbours, 5% of it */
    failures+=ahs_verdict(&p,&o,AHS_TIGHTEN,AHS_WHY_SOFT,"candidate");
    p=clean;p.soft=3;p.soft_area=4.9e4;
    failures+=ahs_verdict(&p,&o,0,0,"clean_sheet");
    p=clean;p.area=5e5;p.soft=3;p.soft_area=4e5;                            /* a small piece's soft neighbours: no */
    failures+=ahs_verdict(&p,&o,0,0,"clean_sheet");
    p=clean;p.area=2e7;p.soft=3;p.soft_area=3.9e4;                          /* 5% of nothing much: at least the minimum */
    failures+=ahs_verdict(&p,&o,0,0,"clean_sheet");
    p=clean;p.unplaced=12;p.unplaced_area=6e5;                              /* unplaced charts alone: no trigger */
    failures+=ahs_verdict(&p,&o,0,0,"clean_sheet");
    p=clean;p.spread_deg=30;p.dislocated_corr=500;p.soft=9;p.soft_area=3e5; /* a big sprawly mess */
    failures+=ahs_verdict(&p,&o,AHS_TIGHTEN|AHS_STRAIGHTEN,AHS_WHY_SPRAWL|AHS_WHY_DISLOCATED|AHS_WHY_SOFT,"candidate");
    fprintf(stderr,"  subregion verdicts: cumulative failures %d\n",failures);
    return failures;
}

/* The grid as a finished run in two pieces: rows 1-2 joined, row 0 apart
 * behind three cross-wrap vetoes. An empty certificate (no layer pairs)
 * stands in for relate's tables. */
static int ahs_grid(Arena_T arena,Arena_T scratch,AsmRun *run,AsmWinding *w,const AsmAxis **axis)
{
    if(arl_fixture(arena,run))return -1;
    for(size_t i=0;i<run->n_rels;i++){
        AsmRelation *r=run->rels+i;
        if(r->a<3 && r->b==r->a+3){r->flags|=ASM_REL_CROSSWRAP;r->continuity=ASM_CONT_SOURCE;}
    }
    ahb_test_scramble(run);
    AhbState s;if(ahb_init(&s,run,arena))return -1;
    ahb_test_tune(&s,.5);
    if(ahb_test_leaves(&s,scratch) || ahb_reduce(&s,ves_clock_sec()+30) || ahb_test_roots(&s)!=2)return -1;
    memset(w,0,sizeof *w);w->n_charts=run->n_charts;w->n_rels=run->n_rels;w->axis[0]=1;w->e1[1]=1;w->e2[2]=1;
    w->cross=ARENA_CALLOC(arena,run->n_rels?run->n_rels:1,sizeof *w->cross);
    w->pair_first=ARENA_CALLOC(arena,run->n_charts+1,sizeof *w->pair_first);w->pair_list=ARENA_CALLOC(arena,1,sizeof *w->pair_list);
    double point[3]={0,30,-100},dir[3]={1,0,0};*axis=AsmAxis_line(arena,point,dir,-100,200);
    return *axis?0:-1;
}

/* The dislocation measure: a closed seam whose correspondences carry a 5 vox
 * measured gap reads about 0, not 5; the same seam pulled 12 px apart reads
 * about 12. Two charts and one seam, so the merge realizes the whole gap (in
 * the grid's loops it can realize only part of it). */
static int ahs_gap_control(void)
{
    int failures=0;Arena_T arena=Arena_new(),scratch=Arena_new();AsmRun run={0};AhbState s;run.arena=arena;
    ahb_test_chart(arena,&run,0,0,0,400);ahb_test_chart(arena,&run,20,0,0,400);
    ahb_test_relation(&run,0,1,0,5,0,0);run.continuity_ready=1;ahb_test_scramble(&run);
    if(ahb_init(&s,&run,arena)){Arena_dispose(&scratch);Arena_dispose(&arena);return 1;}
    ahb_test_tune(&s,.5);
    if(ahb_test_leaves(&s,scratch) || ahb_reduce(&s,ves_clock_sec()+30) || ahb_test_roots(&s)!=1)failures++;
    size_t rel=run.n_rels==1?0:SIZE_MAX;
    double *frame=ARENA_ALLOC(arena,4*run.n_charts*sizeof *frame),buf[64],closed=-1,apart=-1;size_t n=0,m=0;
    if(rel==SIZE_MAX || run.rels[rel].corr_count>64)failures++;
    else{
        ahs_frames(&run,frame);closed=ahs_gap(&run,frame,run.rels+rel,buf,&n);
        AsmChart *ch=run.charts+1;for(size_t v=0;v<ch->nv;v++)ch->placed_uv[2*v]+=12;
        ahs_frames(&run,frame);apart=ahs_gap(&run,frame,run.rels+rel,buf,&m);
        if(n!=9 || m!=9 || !(closed<1.0) || !(fabs(apart-12)<1.5))failures++;
    }
    fprintf(stderr,"  subregion dislocation measure: closed seam with a 5 vox gap %.3f px, pulled 12 px apart %.3f px%s\n",closed,apart,failures?" FAIL":"");
    Arena_dispose(&scratch);Arena_dispose(&arena);return failures;
}

static int ahs_selftest(void)
{
    int failures=ahs_verdict_control();
    failures+=ahs_gap_control();
    char temp[400],dir[512];
    if(ves_temp_dir(temp,sizeof temp))return failures+1;
    for(int arm=0;arm<3;arm++){
        /* arm 0: the tightener joins the two pieces (and straightening is tried on every piece);
         * arm 1: every group refused (an impossible area rule): both pieces come back exactly;
         * arm 2: no certificate: nothing is tightened */
        Arena_T arena=Arena_new(),scratch=Arena_new();AsmRun run={0};AsmWinding w;const AsmAxis *axis=NULL;
        if(ahs_grid(arena,scratch,&run,&w,&axis)){failures++;Arena_dispose(&scratch);Arena_dispose(&arena);continue;}
        double *before[9]={NULL};
        for(size_t c=0;c<9;c++){
            before[c]=ARENA_ALLOC(arena,2*run.charts[c].nv*sizeof(double));memcpy(before[c],run.charts[c].placed_uv,2*run.charts[c].nv*sizeof(double));
        }
        AhsOpts o;ahs_defaults(&o,100);o.min_charts=2;o.min_fitted=2;o.big_area=100;
        if(arm==0)o.spread_deg=0;
        if(arm==1)o.area_loss=-1;
        snprintf(dir,sizeof dir,"%sasm_subregion_selftest_%d_%d",temp,ves_getpid(),arm);ves_mkdir(dir);
        AhsResult res;
        int rc=ahs_run(&run,axis,arm==2?NULL:&w,dir,120,1,&o,&res);
        int bad=rc!=0 || res.pieces!=2 || res.tighten!=(arm==2?2u:2u) || res.groups!=(arm==2?0u:1u) || res.finish.kept_charts!=9;
        if(arm==0)bad|=res.groups_kept!=1 || res.finish.kept_components!=1 || res.merges<1;
        else bad|=res.groups_kept!=0 || res.finish.kept_components!=2;
        if(arm==1 && !rc){
            /* refused: every chart's coordinates and handedness exactly as the first run left them, before packing moved
             * whole pieces -- so compare shapes up to each piece's translation */
            for(size_t c=0;c<9 && !bad;c++){
                const AsmChart *ch=run.charts+c;
                if(!ch->placed_uv){bad=1;break;}
                double du=ch->placed_uv[0]-before[c][0],dv=ch->placed_uv[1]-before[c][1];
                for(size_t v=0;v<ch->nv;v++)
                    if(fabs(ch->placed_uv[2*v]-before[c][2*v]-du)>1e-9 || fabs(ch->placed_uv[2*v+1]-before[c][2*v+1]-dv)>1e-9){bad=1;break;}
            }
        }
        if(bad)failures++;
        fprintf(stderr,"  subregion grid arm %d: rc %d, %zu pieces, %zu to tighten, %zu groups (%zu kept), %zu merges, %zu straightened (%zu refused), "
            "%zu charts kept in %zu pieces, qualified %d%s\n",arm,rc,res.pieces,res.tighten,res.groups,res.groups_kept,res.merges,res.straightened,
            res.straighten_refused,res.finish.kept_charts,res.finish.kept_components,res.finish.geometry_qualified,bad?" FAIL":"");
        Arena_dispose(&scratch);Arena_dispose(&arena);
    }
    return failures;
}
