#include "asm_repair_split_reference_test.inc"
#include "asm_repair_split_index_test.inc"

/* Native controls for the bottom-up hierarchy. The 3x3 source grid of
 * arl_fixture has 20x20 charts and required seams on every shared edge. */

static uint32_t ahb_box_test_random(uint32_t *state)
{*state^=*state<<13;*state^=*state>>17;*state^=*state<<5;return *state;}

static int ahb_box_selftest(void)
{
    Arena_T arena=Arena_new();int failures=0;uint32_t seed=3519147;
    for(int trial=0;trial<48;trial++){
        size_t n=trial?(trial<16?(size_t)trial:511):0;AhbBox box[511];uint8_t actual[511]={0},expected[511]={0};
        for(size_t i=0;i<n;i++){
            int side=trial==1?0:(trial==2 || trial==19)?(i==0):(int)(ahb_box_test_random(&seed)&1);
            double x=(double)(ahb_box_test_random(&seed)%200)-100,y=(double)(ahb_box_test_random(&seed)%200)-100;
            double w=(double)(ahb_box_test_random(&seed)%12),h=(double)(ahb_box_test_random(&seed)%12);
            if(trial==3 || trial==16){x=y=0;w=h=1;} /* every pair overlaps */
            if(trial==4 || trial==17){x=(double)(i%2);y=0;w=h=1;} /* closed-interval touching */
            box[i]=(AhbBox){{x,y},{x+w,y+h},i,side};
            actual[i]=expected[i]=(uint8_t)(trial==5 || trial==18 || (trial>4 && ahb_box_test_random(&seed)%5==0));
        }
        for(size_t i=0;i<n;i++)for(size_t j=i+1;j<n;j++)if(box[i].side!=box[j].side &&
            box[i].lo[0]<=box[j].hi[0] && box[j].lo[0]<=box[i].hi[0] && box[i].lo[1]<=box[j].hi[1] && box[j].lo[1]<=box[i].hi[1])
                expected[i]=expected[j]=1;
        ahb_overlap(arena,box,n,actual);failures+=memcmp(actual,expected,n)!=0;
    }
    /* All u intervals coincide, but alternating v stripes never touch. The
     * old sweep scans O(n^2) live intervals; count work instead of asserting
     * a fragile wall-clock limit. Shuffled chart order defeats id locality. */
    size_t n=8192;AhbBox *box=ARENA_ALLOC(arena,n*sizeof *box);uint8_t *hit=ARENA_CALLOC(arena,n,1);
    for(size_t i=0;i<n;i++){
        size_t k=(i*4093)%n;double y=3*(double)k;
        box[i]=(AhbBox){{-1000000,y},{1000000,y+1},i,(int)(k&1)};
    }
    AhbBoxStats st;ahb_overlap_tree(arena,box,n,hit,&st);
    for(size_t i=0;i<n;i++)failures+=hit[i]!=0;
    failures+=st.tests>16*n || st.visits>64*n;
    fprintf(stderr,"  bottom-up box hierarchy: 48 exact controls; %zu stripe boxes, %zu visits, %zu tests; %d failures\n",
        n,st.visits,st.tests,failures);
    Arena_dispose(&arena);return failures;
}

static void ahb_test_tune(AhbState *s,double seconds)
{
    s->min_seconds=seconds;s->seconds_per_mface=0;
    s->work_budget=0; /* Explicit legacy time-budget controls; production uses numerical work. */
}

static int ahb_test_leaves(AhbState *s,Arena_T scratch)
{
    int failures=0;
    for(size_t c=0;c<s->run->n_charts;c++){
        if(!AsmChart_in_layout(s->run->charts+c))continue;
        Arena_Mark mark=Arena_save(scratch);const char *reason="";
        if(!ahb_leaf(s,scratch,c,&reason))failures++;
        Arena_restore(scratch,mark);
    }
    return failures;
}

/* Scrambled incumbent frames: the hierarchy must rebuild the layout from
 * the source witnesses alone. */
static void ahb_test_scramble(AsmRun *run)
{
    for(size_t c=0;c<run->n_charts;c++){
        run->charts[c].pose_x=10000+73*(double)c;run->charts[c].pose_y=-2000-37*(double)c;
        run->charts[c].pose_theta=.31*(double)c;
    }
}

/* One more 9x9-vertex fixture chart at (x0,y0,z0), unplaced. */
static void ahb_test_chart(Arena_T arena,AsmRun *run,double x0,double y0,double z0,double area)
{
    enum {N=9,NV=N*N,NF=2*(N-1)*(N-1)};
    AsmChart *charts=ARENA_CALLOC(arena,run->n_charts+1,sizeof *charts);
    memcpy(charts,run->charts,run->n_charts*sizeof *charts);run->charts=charts;
    AsmChart *ch=charts+run->n_charts;ch->id=(int32_t)run->n_charts;run->n_charts++;run->cap_charts=run->n_charts;
    ch->parent=-1;ch->nv=NV;ch->nf=NF;ch->area3d=area;
    ch->xyz=ARENA_ALLOC(arena,3*NV*sizeof(float));ch->uv=ARENA_ALLOC(arena,2*NV*sizeof(float));
    ch->vid=ARENA_ALLOC(arena,NV*sizeof(int32_t));ch->faces=ARENA_ALLOC(arena,3*NF*sizeof(int32_t));
    ch->boundary=ARENA_ALLOC(arena,NV);ch->placed=0;ch->placement_state=ASM_PLACE_NONE;
    for(int y=0;y<N;y++)for(int x=0;x<N;x++){
        int v=y*N+x;ch->vid[v]=v;ch->boundary[v]=(uint8_t)(!x || !y || x==N-1 || y==N-1);
        ch->xyz[3*v]=(float)(x0+2.5*x);ch->xyz[3*v+1]=(float)(y0+2.5*y);ch->xyz[3*v+2]=(float)z0;
        ch->uv[2*v]=(float)(2.5*x);ch->uv[2*v+1]=(float)(2.5*y);
        if(x+1<N && y+1<N){int32_t t[]={v,v+1,v+N+1,v,v+N+1,v+N};memcpy(ch->faces+6*(y*(N-1)+x),t,sizeof t);}
    }
}

/* A required source seam on a shared edge: a's right column to b's left
 * column, or a's bottom row to b's top row, with a measured B-A gap. */
static void ahb_test_relation(AsmRun *run,int a,int b,int vertical,float gap_x,float gap_y,uint32_t flags)
{
    enum {N=9};
    AsmRelation r={0};r.a=a;r.b=b;r.corr_first=(int32_t)run->n_corr;r.corr_count=N;r.n_corr=N;
    r.flags=ASM_REL_WEAK|flags;r.continuity=ASM_CONT_SOURCE|ASM_CONT_REQUIRED;
    for(int k=0;k<N;k++){
        AsmCorr w={0};w.va=vertical?(N-1)*N+k:k*N+N-1;w.vb=vertical?k:k*N;w.valid=3;
        w.gap_a[0]=w.gap_b[0]=gap_x;w.gap_a[1]=w.gap_b[1]=gap_y;
        w.trim_a=apr_test_trim(run->charts+a,w.va);w.trim_b=apr_test_trim(run->charts+b,w.vb);
        AsmRun_push_corr(run,&w);
    }
    AsmRun_push_rel(run,&r);
}

static void ahb_test_gap(AsmRun *run,int a,int b,float gap_x)
{
    for(size_t i=0;i<run->n_rels;i++)if(run->rels[i].a==a && run->rels[i].b==b)
        for(int32_t k=0;k<run->rels[i].corr_count;k++){AsmCorr *w=run->corr+run->rels[i].corr_first+k;w->gap_a[0]=w->gap_b[0]=gap_x;}
}

/* Every active node must pass the full certificate from scratch. */
static int ahb_test_certified(const AhbState *s,Arena_T scratch)
{
    int failures=0;size_t nc=s->run->n_charts;Arena_T eval=Arena_new_sized((size_t)1<<20);
    size_t *local=ARENA_ALLOC(eval,nc*sizeof *local);
    for(size_t c=0;c<nc;c++)local[c]=SIZE_MAX;
    for(size_t n=0;n<s->nodes;n++)if(ahb_active(s,n)){
        Arena_Mark mark=Arena_save(scratch),emark=Arena_save(eval);
        size_t *chart=ARENA_ALLOC(scratch,s->node[n].charts*sizeof *chart),k=ahb_node_charts(s,n,chart);
        qsort(chart,k,sizeof *chart,ahb_index_order);
        AhbLocal L;AhbMeasure m;
        int bad=ahb_local_build(scratch,s,chart,k,SIZE_MAX,NULL,NULL,local,1,0,&L) || ahb_measure(eval,&L,&m) ||
            !m.complete || m.edges || m.forced;
        ahb_local_clear(&L,local);failures+=bad;
        Arena_restore(eval,emark);Arena_restore(scratch,mark);
    }
    Arena_dispose(&eval);return failures;
}

static size_t ahb_test_roots(const AhbState *s)
{
    size_t roots=0;for(size_t n=0;n<s->nodes;n++)roots+=(size_t)ahb_active(s,n);
    return roots;
}

/* Grid plus Z (chart 9, right of chart 2) and X (chart 10, hanging from Z by
 * a seam whose measured gap lands it squarely on chart 5). */
static int ahb_test_eject_fixture(Arena_T arena,AsmRun *run)
{
    if(arl_fixture(arena,run))return -1;
    ahb_test_chart(arena,run,60,0,0,400);ahb_test_chart(arena,run,40,20,30,100);
    ahb_test_relation(run,2,9,0,0,0,0);ahb_test_relation(run,9,10,1,-20,0,0);
    ahb_test_scramble(run);return 0;
}

typedef struct AhbTestRun {size_t nodes,roots,merges,ejected;int failures;} AhbTestRun;

static AhbTestRun ahb_test_eject_run(Arena_T arena,Arena_T scratch,AsmRun *run,AhbState *s,size_t workers)
{
    AhbTestRun out={0};
    if(ahb_test_eject_fixture(arena,run) || ahb_init(s,run,arena)){out.failures=1;return out;}
    /* Z and X form their cluster first, so X meets established material as
     * part of a cluster whose rest (Z) can still join. */
    s->workers=workers;ahb_test_tune(s,.5);
    for(int phase=0;phase<2;phase++){
        for(size_t c=0;c<run->n_charts;c++){
            if((c>=9)!=!phase)continue;
            const char *reason="";Arena_Mark mark=Arena_save(scratch);
            if(!ahb_leaf(s,scratch,c,&reason))out.failures++;
            Arena_restore(scratch,mark);
        }
        if(ahb_reduce(s,ves_clock_sec()+30))out.failures++;
    }
    out.nodes=s->nodes;out.roots=ahb_test_roots(s);out.merges=s->merges;out.ejected=s->ejected;
    return out;
}

/* (2026-11-05) ASM_REPAIR_HIERARCHY_HELD_NO_EJECT: the ejection fixture, the rule set to rule and, when mark, Z's seam to
 * the grid (2-9) marked as one the hold made an obligation. */
static AhbTestRun ahb_test_held_eject_run(Arena_T arena,Arena_T scratch,AsmRun *run,AhbState *s,int rule,int mark)
{
    AhbTestRun out={0};
    if(ahb_test_eject_fixture(arena,run) || ahb_init(s,run,arena)){out.failures=1;return out;}
    s->workers=1;ahb_test_tune(s,.5);
    s->held_no_eject=rule;
    if(mark){
        s->held_n=run->n_rels;s->held_rel=ARENA_CALLOC(arena,run->n_rels,1);
        for(size_t i=0;i<run->n_rels;i++){const AsmRelation *r=run->rels+i;if((r->a==2 && r->b==9) || (r->a==9 && r->b==2))s->held_rel[i]=1;}
    }
    for(int phase=0;phase<2;phase++){
        for(size_t c=0;c<run->n_charts;c++){
            if((c>=9)!=!phase)continue;
            const char *reason="";Arena_Mark m=Arena_save(scratch);
            if(!ahb_leaf(s,scratch,c,&reason))out.failures++;
            Arena_restore(scratch,m);
        }
        if(ahb_reduce(s,ves_clock_sec()+30))out.failures++;
    }
    out.nodes=s->nodes;out.roots=ahb_test_roots(s);out.merges=s->merges;out.ejected=s->ejected;
    return out;
}

/* Source-only winding fixtures: every seam carries zero normal turn, and
 * one measured layer pair can either be fused or an honest full turn. */
static AsmWinding *ahb_test_winding(Arena_T arena,const AsmRun *run,int a,int b,float turn)
{
    AsmWinding *w=ARENA_CALLOC(arena,1,sizeof *w);
    w->n_charts=run->n_charts;w->n_rels=run->n_rels;w->n_pairs=1;
    w->cross=ARENA_CALLOC(arena,run->n_rels,sizeof *w->cross);
    for(size_t i=0;i<run->n_rels;i++)w->cross[i].valid=1;
    w->pair=ARENA_CALLOC(arena,1,sizeof *w->pair);
    w->pair[0]=(AsmWindingPair){a,b,0,turn,10,1,1};
    w->pair_first=ARENA_ALLOC(arena,(run->n_charts+1)*sizeof *w->pair_first);
    w->pair_list=ARENA_CALLOC(arena,2,sizeof *w->pair_list);
    size_t n=0;
    for(size_t c=0;c<run->n_charts;c++){w->pair_first[c]=n;n+=(c==(size_t)a || c==(size_t)b);}
    w->pair_first[run->n_charts]=n;return w;
}

static int ahb_test_layer_preflight(void)
{
    int failures=0;
    {   /* Compare the dual bound with the EXACT minimum cover on small
         * random graphs, including stars, duplicate edges and self edges. */
        unsigned long long seed=20261009;int bad=0;
        for(size_t trial=0;trial<256;trial++){
            size_t nc=2+trial%8,ne=1+trial%23;AsmChart chart[9]={0};int32_t pair[46];
            AsmRun run={0};run.charts=chart;run.n_charts=nc;
            for(size_t c=0;c<nc;c++){seed=seed*6364136223846793005ULL+1;chart[c].area3d=(double)((seed>>32)%31);}
            for(size_t i=0;i<2*ne;i++){seed=seed*6364136223846793005ULL+1;pair[i]=(int32_t)((seed>>32)%nc);}
            double optimum=DBL_MAX;
            for(size_t mask=0;mask<((size_t)1<<nc);mask++){
                int cover=1;double cost=0;
                for(size_t e=0;e<ne;e++)if(!(mask&((size_t)1<<pair[2*e])) && !(mask&((size_t)1<<pair[2*e+1])))cover=0;
                if(!cover)continue;
                for(size_t c=0;c<nc;c++)if(mask&((size_t)1<<c))cost+=chart[c].area3d;
                if(cost<optimum)optimum=cost;
            }
            double bound=ahb_layer_loss_bound(&run,pair,ne);
            if(bound<0 || bound>optimum)bad=1;
        }
        AsmChart chart[4]={0};AsmRun run={0};run.charts=chart;run.n_charts=4;
        for(size_t c=0;c<4;c++)chart[c].area3d=c?100:3;
        int32_t star[]={0,1,0,2,0,3,0,1};
        if(ahb_layer_loss_bound(&run,star,4)!=3)bad=1;
        if(ahb_layer_loss_impossible(1000,400,400,0) || !ahb_layer_loss_impossible(1000,400,401,0) ||
           ahb_layer_loss_impossible(1000,400,8,1) || !ahb_layer_loss_impossible(1000,400,9,1))bad=1;
        failures+=bad;fprintf(stderr,"  bottom-up source loss bound vs 256 exhaustive covers: %s\n",bad?"FAIL":"ok");
    }
    if(ASM_WINDING_EJECT){
        /* A fused join needing the whole smaller child ejected is refused
         * before geometry is loaded; the otherwise identical full-turn join
         * must still pass. An affordable ejection still goes to the judge. */
        Arena_T arena=Arena_new(),scratch=Arena_new();AsmRun run={0};run.arena=arena;AhbState s={0};int bad=0;
        ahb_test_chart(arena,&run,0,0,0,400);ahb_test_chart(arena,&run,20,0,0,400);
        ahb_test_chart(arena,&run,40,0,0,1);
        ahb_test_relation(&run,0,1,0,0,0,0);ahb_test_relation(&run,1,2,0,0,0,0);
        if(ahb_init(&s,&run,arena) || ahb_test_leaves(&s,scratch))bad=1;
        if(!bad){
            s.no_eject=1;AsmWinding *w=ahb_test_winding(arena,&run,0,1,0);s.winding=w;
            AhbWork work=ahb_work(arena,run.n_charts);AhbPlan p={0};p.x=0;p.y=1;
            ahb_survey(&s,&p,&work,ves_clock_sec()+30,1,0);
            if(p.status!=2 || strcmp(p.reason,"refused_layer_loss") || p.local_faces || p.verdict.arena)bad=1;
            ahb_verdict_free(&p.verdict);
            w->pair[0].lift_b=(float)(2*3.141592653589793);
            ahb_survey(&s,&p,&work,ves_clock_sec()+30,1,0);
            if(p.status!=0 || p.fused || !p.local_faces)bad=1;
            ahb_verdict_free(&p.verdict);
            s.winding=NULL;
            if(ahb_attempt(&s,1,2,ves_clock_sec()+30,NULL)!=1)bad=1;
            s.winding=ahb_test_winding(arena,&run,0,2,0);memset(&p,0,sizeof p);p.x=0;p.y=s.owner[1];
            ahb_survey(&s,&p,&work,ves_clock_sec()+30,1,0);
            if(p.status!=1 || !p.fused || p.verdict.edges || p.verdict.n_forced)bad=1;
            AhbFix fix;ahb_fix_compute(&s,&p,&work,ves_clock_sec()+30,1,&fix);
            if(!fix.computed || fix.out.levels || !ahb_fix_accepted(&s,&p,&fix) ||
               fix.out.best.removed_area!=1 || fix.out.best.parent_area!=800)bad=1;
            ahb_fix_free(&fix);ahb_verdict_free(&p.verdict);
        }
        failures+=bad;fprintf(stderr,"  bottom-up source preflight preserves turns and affordable joins: %s\n",bad?"FAIL":"ok");
        Arena_dispose(&scratch);Arena_dispose(&arena);
    }
    return failures;
}

static int ahb_source_recovery_selftest(void)
{
    int failures=0;
    for(int fused=0;fused<2;fused++){
        Arena_T arena=Arena_new(),scratch=Arena_new();AsmRun run={0};AhbState state={0};
        size_t before=0,after=0,marked=0,sole=0,internal=SIZE_MAX,contact=SIZE_MAX,torn=SIZE_MAX;
        int bad=arl_fixture(arena,&run)!=0;AhbFinish finish={0};
        if(!bad){
            for(size_t c=0;c<run.n_charts;c++){run.charts[c].placed=0;run.charts[c].placement_state=ASM_PLACE_NONE;}
            for(size_t i=0;i<run.n_rels;i++){
                AsmRelation *r=run.rels+i;
                if(r->b!=r->a+3)continue;
                r->continuity&=~(uint32_t)ASM_CONT_REQUIRED;
                r->flags|=r->a<3?ASM_REL_DROPPED|ASM_REL_LAYER_CUT:ASM_REL_CROSSWRAP;
                /* One contradictory optional observation must remain deferred;
                 * the two good seams still establish the connected sheet. */
                if(r->a==1)for(int k=0;k<r->corr_count;k++){
                    AsmCorr *w=run.corr+r->corr_first+k;w->vb=(int32_t)(8*9+k);w->trim_b=apr_test_trim(run.charts+r->b,w->vb);
                }
            }
            size_t nr=run.n_rels;
            for(size_t i=0;i<nr;i++)if(run.rels[i].a==0 && run.rels[i].b==1){
                AsmRelation r=run.rels[i];r.flags|=ASM_REL_CROSSWRAP;r.continuity&=~(uint32_t)ASM_CONT_REQUIRED;
                internal=run.n_rels;AsmRun_push_rel(&run,&r);break;
            }
            for(size_t i=0;i<nr;i++)if(run.rels[i].a==0 && run.rels[i].b==3){
                AsmRelation r=run.rels[i];r.flags|=ASM_REL_CONTACT;
                contact=run.n_rels;AsmRun_push_rel(&run,&r);
                r.flags&=~(uint32_t)ASM_REL_CONTACT;r.flags|=ASM_REL_TORN;
                torn=run.n_rels;AsmRun_push_rel(&run,&r);break;
            }
            bad=internal==SIZE_MAX || contact==SIZE_MAX || torn==SIZE_MAX || ahb_init(&state,&run,arena)!=0;
        }
        if(!bad){
            ahb_test_tune(&state,3);bad=ahb_test_leaves(&state,scratch)!=0;
            if(!bad)bad=ahb_reduce(&state,ves_clock_sec()+30)!=0;
            before=ahb_test_roots(&state);
            AsmRelation *base=ARENA_ALLOC(arena,run.n_rels*sizeof *base);memcpy(base,run.rels,run.n_rels*sizeof *base);
            state.winding=ahb_test_winding(arena,&run,0,3,fused?0:(float)(2*3.141592653589793));
            marked=ahb_join_proposals(&state,&sole,1,0);state.no_eject=1;ahb_index(&state);
            bad|=before!=3 || marked!=6 || sole || !state.join_marked;
            if(state.join_marked)for(size_t i=0;i<run.n_rels;i++){
                int added=run.rels[i].continuity!=base[i].continuity;
                bad|=state.join_marked[i]!=added;
                if(AsmField_relation_required(base+i))bad|=added;
            }
            bad|=memcmp(run.rels+internal,base+internal,sizeof *base)!=0 ||
                 memcmp(run.rels+contact,base+contact,sizeof *base)!=0 || memcmp(run.rels+torn,base+torn,sizeof *base)!=0;
            if(!bad)bad=ahb_reduce(&state,ves_clock_sec()+30)!=0;
            after=ahb_test_roots(&state);bad|=state.ejected!=0 || (fused?after<2:after!=1);
            if(!bad)bad=ahb_test_certified(&state,scratch)!=0;
            uint8_t *mirror=ARENA_CALLOC(arena,run.n_charts,1);
            if(!bad)bad=ahb_select(scratch,&run,base,100,mirror,NULL,state.owner,1,&finish)!=0;
            bad|=finish.torn_seams!=0 || finish.kept_charts!=9;
            for(size_t i=0;i<run.n_rels;i++)if(AsmField_relation_required(base+i))
                bad|=!AsmField_relation_required(run.rels+i) || run.rels[i].flags!=base[i].flags;
        }
        failures+=bad;
        fprintf(stderr,"  pre-growth source recovery %s: %zu roots -> %zu, %zu proposals, %zu new tears, %zu kept charts: %s\n",
            fused?"physical fusion veto":"optional contradiction",before,after,marked,finish.torn_seams,finish.kept_charts,bad?"FAIL":"ok");
        Arena_dispose(&scratch);Arena_dispose(&arena);
    }
    return failures;
}

#include "asm_repair_hierarchy_preserve_test.inc"

static int ahb_lazy_selftest(void)
{
    int failures=0;
    for(int distant=0;distant<2;distant++){
        Arena_T arena=Arena_new(),scratch=Arena_new();AsmRun run={0};AhbState state={0};int okay=1;
        if(arl_fixture(arena,&run) || ahb_init(&state,&run,arena) || ahb_test_leaves(&state,scratch)){
            failures++;Arena_dispose(&scratch);Arena_dispose(&arena);continue;
        }
        AsmChart *ch=run.charts;size_t bytes=2*ch->nv*sizeof(double);
        if(distant)for(size_t i=0;i<2*ch->nv;i++)ch->placed_uv[i]+=1e9;
        ahb_chart_box(&state,0);ahb_lazy_enable(&state);
        double *saved=ARENA_ALLOC(arena,bytes),*expected=ARENA_ALLOC(arena,bytes);
        memcpy(saved,ch->placed_uv,bytes);memcpy(expected,saved,bytes);
        for(int step=0;step<200;step++){
            AhbMotion m={0};m.reflect=step%11==0;m.rigid=1;
            m.pose.cosine=cos(.017);m.pose.sine=sin(.017);
            m.pose.origin[0]=distant?1e9:0;m.pose.origin[1]=distant?1e9:0;
            m.pose.target[0]=.15;m.pose.target[1]=-.27;
            ahb_chart_move(&state,0,&m);
            for(size_t v=0;v<ch->nv;v++){
                ahb_move(&m,expected+2*v,expected+2*v);double actual[2];ahb_current_point(&state,0,v,actual);
                for(int d=0;d<2;d++){
                    okay=okay && fabs(actual[d]-expected[2*v+d])<(distant?5e-4:1e-9);
                    okay=okay && actual[d]>=state.box[d] && actual[d]<=state.box[d+2];
                }
            }
        }
        okay=okay && !memcmp(saved,ch->placed_uv,bytes) && state.lazy[0].pending && state.lazy_moves==200;
        double *placed=ahb_current_uv(scratch,&state,0);
        for(size_t v=0;v<ch->nv;v++){
            double q[2];ahb_current_point(&state,0,v,q);okay=okay && !memcmp(q,placed+2*v,sizeof q);
        }
        ahb_lazy_flush(&state);okay=okay && !state.lazy[0].pending && state.lazy_flushed==ch->nv;
        okay=okay && !memcmp(ch->placed_uv,placed,bytes);
        /* A local deformation installs a new immutable reference, and a save
         * boundary carries current UV bytes even without an intervening reduce. */
        ch->placed_uv[0]+=.01;ahb_chart_box(&state,0);memcpy(expected,ch->placed_uv,bytes);
        AhbMotion m={0};m.pose.cosine=1;m.pose.target[0]=3;m.pose.target[1]=-2;
        ahb_chart_move(&state,0,&m);
        for(size_t v=0;v<ch->nv;v++)ahb_move(&m,expected+2*v,expected+2*v);
        okay=okay && !ahb_save(&state) && !state.lazy[0].pending;
        for(size_t i=0;i<2*ch->nv;i++)okay=okay && fabs(ch->placed_uv[i]-expected[i])<(distant?1e-5:1e-10);
        fprintf(stderr,"  lazy rigid placements %d: composition, conservative bounds, replacement and checkpoint %s\n",distant,okay?"ok":"FAIL");
        failures+=!okay;Arena_dispose(&scratch);Arena_dispose(&arena);
    }
    return failures;
}

static int ahb_split_index_selftest(void)
{
    int failures=0;
    for(int variant=0;variant<4;variant++){
        Arena_T a[2]={Arena_new(),Arena_new()};AsmRun run[2]={{0}};char digest[2][65];int okay=1;
        for(int mode=0;mode<2;mode++){
            if(arl_fixture(a[mode],run+mode)){okay=0;continue;}
            AsmRun *r=run+mode;size_t nc=r->n_charts;r->cap_charts=nc;
            /* Include an intrachart obligation and a relation without rows. */
            AsmRelation cut=r->rels[0];cut.a=cut.b=2;cut.continuity|=ASM_CONT_INTRACHART_CUT;
            cut.corr_first=(int32_t)r->n_corr;
            size_t original=(size_t)r->rels[0].corr_first;
            for(int32_t k=0;k<cut.corr_count;k++){AsmCorr row=r->corr[original+(size_t)k];AsmRun_push_corr(r,&row);}
            AsmRun_push_rel(r,&cut);
            AsmRelation empty={0};empty.a=0;empty.b=(int32_t)(nc-1);empty.corr_first=-1;AsmRun_push_rel(r,&empty);
            AhbSplit *split=ARENA_CALLOC(a[mode],nc,sizeof *split);size_t *list=ARENA_ALLOC(a[mode],nc*sizeof *list);
            uint8_t *changed=ARENA_CALLOC(a[mode],nc,1);
            for(size_t k=0;k<nc;k++){
                size_t c=variant&1?nc-1-k:k;list[k]=c;AsmChart *ch=r->charts+c;
                split[k].pieces=2;split[k].ok=variant<2 || c%2==0;
                split[k].piece=ARENA_ALLOC(a[mode],ch->nf*sizeof(int32_t));split[k].uv=ch->uv;
                for(size_t f=0;f<ch->nf;f++)split[k].piece[f]=f<ch->nf/3?0:f<2*ch->nf/3?1:-1;
            }
            if(mode)ahb_split_apply_all(r,list,nc,split,a[mode],changed);
            else for(size_t k=0;k<nc;k++)if(split[k].ok)ahb_split_apply_reference(r,list[k],split+k,a[mode],NULL,0);
            ahb_dependency(r,digest[mode]);
        }
        okay=okay && run[0].n_charts==run[1].n_charts && run[0].n_rels==run[1].n_rels && run[0].n_corr==run[1].n_corr;
        if(okay)okay=!strcmp(digest[0],digest[1]) &&
            !memcmp(run[0].rels,run[1].rels,run[0].n_rels*sizeof(AsmRelation)) &&
            !memcmp(run[0].corr,run[1].corr,run[0].n_corr*sizeof(AsmCorr));
        for(size_t c=0;c<run[0].n_charts && okay;c++){
            const AsmChart *x=run[0].charts+c,*y=run[1].charts+c;
            okay=x->nv==y->nv && x->nf==y->nf && x->flags==y->flags;
            if(x->vid)okay=okay && y->vid && !memcmp(x->vid,y->vid,x->nv*sizeof *x->vid);
        }
        fprintf(stderr,"  indexed split remapping %d: %zu charts, %zu relations, both witness ends byte-identical %s\n",
            variant,run[0].n_charts,run[0].n_rels,okay?"ok":"FAIL");failures+=!okay;
        Arena_dispose(a);Arena_dispose(a+1);
    }
    return failures;
}

#include "asm_repair_hierarchy_restore_test.inc"

static int ahb_selftest(void)
{
    int failures=ahb_test_layer_preflight()+ahb_source_recovery_selftest()+ahb_preserve_roots_selftest()+ahb_box_selftest()+ahb_lazy_selftest()+ahb_split_index_selftest()+ahb_split_geometry_selftest()+ahb_split_corner_selftest();
    failures+=ahb_restore_selftest();
    {   /* Removal costs by one articulation DFS equal the per-candidate
         * re-linking they replace (E21): random graphs with trees, cycles,
         * parallel links, isolated and removed charts. */
        unsigned long long state=99;int bad=0;
        for(int trial=0;trial<60 && !bad;trial++){
            size_t nc=5+(size_t)(trial%23)*3,nl=0;
            AsmChart *ch=calloc(nc,sizeof *ch);size_t (*link)[2]=malloc(4*nc*sizeof *link);
            size_t *chart=malloc(nc*sizeof *chart),*parent=malloc(nc*sizeof *parent),*slot=malloc(nc*sizeof *slot);
            uint8_t *removed=calloc(nc,1);double *loss=malloc(nc*sizeof *loss),*sum=malloc(nc*sizeof *sum);
            if(!ch || !link || !chart || !parent || !slot || !removed || !loss || !sum){bad=1;}
            else{
                for(size_t c=0;c<nc;c++){
                    state=state*6364136223846793005ULL+1442695040888963407ULL;ch[c].area3d=1+(double)(state>>40)/1e3;chart[c]=c;
                    removed[c]=(uint8_t)((state>>13)%11==0);
                }
                for(size_t c=1;c<nc;c++){                 /* a random forest, some extra edges, a parallel one */
                    state=state*6364136223846793005ULL+1442695040888963407ULL;
                    if((state>>20)%7){link[nl][0]=(size_t)((state>>30)%c);link[nl][1]=c;nl++;}
                    if((state>>9)%5==0){link[nl][0]=(size_t)((state>>35)%nc);link[nl][1]=c;nl++;}
                    if((state>>17)%13==0 && nl){link[nl][0]=link[nl-1][0];link[nl][1]=link[nl-1][1];nl++;}
                }
                AsmRun run={0};run.charts=ch;run.n_charts=nc;
                AhbGraph g={&run,chart,nc,(const size_t (*)[2])link,nl};
                Arena_T arena=Arena_new_sized((size_t)1<<20);
                ahb_removal_costs(arena,&g,removed,slot,loss);
                for(size_t c=0;c<nc && !bad;c++){
                    if(removed[c])continue;
                    ahb_link(&g,removed,SIZE_MAX,parent);size_t base=apr_root(parent,c);double whole=0;
                    for(size_t d=0;d<nc;d++)if(!removed[d] && apr_root(parent,d)==base)whole+=ch[d].area3d;
                    size_t *comp=malloc(nc*sizeof *comp);if(!comp){bad=1;break;}
                    for(size_t d=0;d<nc;d++)comp[d]=removed[d]?SIZE_MAX:apr_root(parent,d);
                    ahb_link(&g,removed,c,parent);double largest=0;
                    for(size_t d=0;d<nc;d++)sum[d]=0;
                    for(size_t d=0;d<nc;d++){
                        if(d==c || comp[d]!=base)continue;
                        size_t r=apr_root(parent,d);sum[r]+=ch[d].area3d;if(sum[r]>largest)largest=sum[r];
                    }
                    free(comp);
                    if(fabs(loss[slot[c]]-(whole-largest))>1e-9*fmax(1,whole))bad=1;
                }
                Arena_dispose(&arena);
            }
            free(ch);free(link);free(chart);free(parent);free(slot);free(removed);free(loss);free(sum);
        }
        failures+=bad;
        fprintf(stderr,"  bottom-up removal costs by articulation DFS: %s\n",bad?"FAIL":"ok");
    }
    {   /* The cover spares a chart certified in the input when a newcomer can
         * resolve the conflict, and only then weighs certified charts. */
        AsmChart three[3];memset(three,0,sizeof three);three[0].area3d=100;three[1].area3d=10;three[2].area3d=100;
        AsmRun run={0};run.charts=three;run.n_charts=3;
        size_t chart[3]={0,1,2},link[1][2]={{0,1}};AhbConflict edge[1]={{1,2,1}};
        AhbGraph g={&run,chart,3,(const size_t (*)[2])link,1};
        Arena_T arena=Arena_new_sized((size_t)1<<16);
        uint8_t one[3]={0,1,0},both[3]={0,1,1},removed[3];
        memset(removed,0,3);if(ahb_cover_greedy(arena,&g,edge,1,NULL,SIZE_MAX,NULL,removed) || !removed[1] || removed[2])failures++;
        memset(removed,0,3);if(ahb_cover_greedy(arena,&g,edge,1,NULL,SIZE_MAX,one,removed) || removed[1] || !removed[2])failures++;
        memset(removed,0,3);if(ahb_cover_greedy(arena,&g,edge,1,NULL,SIZE_MAX,both,removed) || !removed[1] || removed[2])failures++;
        fprintf(stderr,"  bottom-up cover protects certified input charts: cumulative failures %d\n",failures);
        Arena_dispose(&arena);
    }
    {   /* (2026-11-02, flex8) conflict edges leaving the graph: a kept verdict naming charts an ejection took out of the
         * union.  The cover resolves the in-graph conflict (1,2) by the cheaper chart 1, drops (1,4) and (3,4) whose
         * endpoints 3 and 4 are not graph charts, removes nothing outside the graph, and counts the two dropped edges. */
        AsmChart five[5];memset(five,0,sizeof five);for(int c=0;c<5;c++)five[c].area3d=c==1?10:100;
        AsmRun run={0};run.charts=five;run.n_charts=5;
        size_t chart[3]={0,1,2},link[1][2]={{0,1}};AhbConflict edge[3]={{1,2,1},{1,4,1},{3,4,1}};
        AhbGraph g={&run,chart,3,(const size_t (*)[2])link,1};
        Arena_T arena=Arena_new_sized((size_t)1<<16);uint8_t removed[5]={0};
        size_t before=ahb_cover_dropped_edges;
        int bad=ahb_cover(arena,&g,edge,3,NULL,SIZE_MAX,NULL,removed)!=0;
        if(!removed[1] || removed[2] || removed[0] || removed[3] || removed[4] || ahb_cover_dropped_edges-before!=2)bad=1;
        ahb_cover_dropped_edges=before;
        failures+=bad;fprintf(stderr,"  bottom-up cover drops conflict edges leaving the graph (in-graph conflict resolved, nothing "
            "outside removed, 2 counted): %s\n",bad?"FAIL":"ok");
        Arena_dispose(&arena);
    }
    {   /* The heap cover picks exactly what the scan picks (hotfix 2026-10-06): random conflict graphs with
         * removal-cost links, pre-removed and protected charts, owner preference, duplicate and self conflicts;
         * then a large graph the scan would take minutes on. */
        unsigned long long state=2026100605ULL;size_t mismatched=0,trials=0;
        for(int trial=0;trial<200;trial++){
            size_t nc=4+(size_t)(trial%37)*5,nl=0,ne=0,ce=(size_t)(trial%5+1)*nc;
            AsmChart *ch=calloc(nc,sizeof *ch);size_t (*link)[2]=malloc(3*nc*sizeof *link),*chart=malloc(nc*sizeof *chart);
            size_t *own=malloc(nc*sizeof *own);AhbConflict *ed=malloc((ce?ce:1)*sizeof *ed);
            uint8_t *prot=calloc(nc,1),*r1=calloc(nc,1),*r2=calloc(nc,1);
            if(!ch || !link || !chart || !own || !ed || !prot || !r1 || !r2){failures++;}
            else{
                for(size_t c=0;c<nc;c++){
                    state=state*6364136223846793005ULL+1442695040888963407ULL;
                    ch[c].area3d=(trial%4==0)?10.0:1+(double)((state>>40)%1000)/10.0;   /* every fourth: ties everywhere */
                    chart[c]=c;own[c]=(size_t)((state>>20)%3);prot[c]=(uint8_t)((state>>27)%5==0);
                    r1[c]=r2[c]=(uint8_t)((state>>33)%17==0);
                }
                for(size_t c=1;c<nc;c++){
                    state=state*6364136223846793005ULL+1442695040888963407ULL;
                    if((state>>21)%4){link[nl][0]=(size_t)((state>>31)%c);link[nl][1]=c;nl++;}
                    if((state>>11)%6==0){link[nl][0]=(size_t)((state>>36)%nc);link[nl][1]=c;nl++;}
                }
                for(size_t k=0;k<ce;k++){
                    state=state*6364136223846793005ULL+1442695040888963407ULL;
                    size_t u=(size_t)((state>>18)%nc),v=(size_t)((state>>38)%nc);
                    if(u==v && (state>>9)%3)v=(v+1)%nc;      /* mostly distinct, a few self conflicts */
                    ed[ne].u=u;ed[ne].v=v;ed[ne].weight=1;ne++;
                    if((state>>45)%11==0 && ne<ce){ed[ne]=ed[ne-1];ne++;k++;}   /* a duplicate */
                }
                AsmRun run={0};run.charts=ch;run.n_charts=nc;
                AhbGraph g={&run,chart,nc,(const size_t (*)[2])link,nl};
                Arena_T arena=Arena_new_sized((size_t)1<<20);
                const uint8_t *pp=(trial%3)?prot:NULL;const size_t *oo=(trial%2)?own:NULL;
                if(ahb_cover_scan(arena,&g,ed,ne,oo,1,pp,r1) || ahb_cover_greedy(arena,&g,ed,ne,oo,1,pp,r2))failures++;
                if(memcmp(r1,r2,nc))mismatched++;
                trials++;
                Arena_dispose(&arena);
            }
            free(ch);free(link);free(chart);free(own);free(ed);free(prot);free(r1);free(r2);
        }
        if(mismatched)failures++;
        /* the stress: 40,000 charts, 400,000 conflicts, a chain of removal-cost links */
        size_t nc=40000,ne=400000;double seconds=-1;int stress_ok=0;
        AsmChart *ch=calloc(nc,sizeof *ch);size_t (*link)[2]=malloc(nc*sizeof *link),*chart=malloc(nc*sizeof *chart);
        AhbConflict *ed=malloc(ne*sizeof *ed);uint8_t *rm=calloc(nc,1);
        if(ch && link && chart && ed && rm){
            for(size_t c=0;c<nc;c++){state=state*6364136223846793005ULL+1442695040888963407ULL;ch[c].area3d=1+(double)((state>>40)%997);chart[c]=c;}
            for(size_t c=1;c<nc;c++){link[c-1][0]=c-1;link[c-1][1]=c;}
            for(size_t k=0;k<ne;k++){
                state=state*6364136223846793005ULL+1442695040888963407ULL;
                ed[k].u=(size_t)((state>>18)%nc);ed[k].v=(size_t)((state>>38)%nc);ed[k].weight=1;
            }
            AsmRun run={0};run.charts=ch;run.n_charts=nc;
            AhbGraph g={&run,chart,nc,(const size_t (*)[2])link,nc-1};
            Arena_T arena=Arena_new();
            double t0=ves_clock_sec();
            int rc=ahb_cover_greedy(arena,&g,ed,ne,NULL,SIZE_MAX,NULL,rm);
            seconds=ves_clock_sec()-t0;
            size_t uncovered=0;for(size_t k=0;k<ne;k++)uncovered+=!rm[ed[k].u] && !rm[ed[k].v];
            stress_ok=!rc && !uncovered && seconds<30;
            Arena_dispose(&arena);
        }
        if(!stress_ok)failures++;
        free(ch);free(link);free(chart);free(ed);free(rm);
        fprintf(stderr,"  bottom-up heap cover: %zu of %zu random graphs differ from the scan; 40k charts x 400k conflicts covered in %.2f s (%s); cumulative failures %d\n",
            mismatched,trials,seconds,stress_ok?"ok":"FAIL",failures);
    }
    {   /* The exact cover (VES_ASSEMBLY_EXACT_COVER, 2026-10-13): on random bipartite conflict graphs with removal-cost
         * links and pre-removed charts it covers every conflict, never costs more than the greedy, equals the brute-force
         * optimum (<= 12 charts) and costs less somewhere; an odd cycle keeps the greedy's picks; a newcomer goes before a
         * protected chart, two protected charts weigh their costs; a self-conflict removes its chart. */
        unsigned long long state=2026101301ULL;int bad=0;size_t cheaper=0,trials=0;
        for(int trial=0;trial<400;trial++){
            size_t nc=4+(size_t)(trial%9),half=nc/2,nl=0,ne=0;
            AsmChart ch[12];size_t link[24][2],chart[12];AhbConflict ed[40];uint8_t pre[12],re[12],rg[12];
            memset(ch,0,sizeof ch);
            for(size_t c=0;c<nc;c++){
                state=state*6364136223846793005ULL+1442695040888963407ULL;
                ch[c].area3d=1+(double)((state>>40)%20);chart[c]=c;pre[c]=(uint8_t)((state>>33)%23==0);
            }
            for(size_t c=1;c<nc;c++){
                state=state*6364136223846793005ULL+1442695040888963407ULL;
                if((state>>21)%3){link[nl][0]=(size_t)((state>>31)%c);link[nl][1]=c;nl++;}
            }
            size_t want=nc+(size_t)(trial%7);
            for(size_t k=0;k<want && ne<40;k++){
                state=state*6364136223846793005ULL+1442695040888963407ULL;
                ed[ne].u=(size_t)((state>>18)%half);ed[ne].v=half+(size_t)((state>>38)%(nc-half));ed[ne].weight=1;ne++;
            }
            AsmRun run={0};run.charts=ch;run.n_charts=nc;
            AhbGraph g={&run,chart,nc,(const size_t (*)[2])link,nl};
            Arena_T arena=Arena_new_sized((size_t)1<<18);
            memcpy(re,pre,nc);memcpy(rg,pre,nc);
            if(ahb_cover_exact(arena,&g,ed,ne,NULL,SIZE_MAX,NULL,re) || ahb_cover_greedy(arena,&g,ed,ne,NULL,SIZE_MAX,NULL,rg))bad++;
            size_t slot[12];double loss[12],ce=0,cg=0,best=1e300;
            ahb_removal_costs(arena,&g,pre,slot,loss);
            for(size_t c=0;c<nc;c++){if(re[c] && !pre[c])ce+=loss[slot[c]];if(rg[c] && !pre[c])cg+=loss[slot[c]];}
            for(size_t k=0;k<ne;k++)if(!re[ed[k].u] && !re[ed[k].v])bad++;
            for(unsigned mask=0;mask<(1u<<nc);mask++){
                int ok=1;double cost=0;
                for(size_t c=0;c<nc && ok;c++)if(mask>>c&1u){if(pre[c])ok=0;else cost+=loss[slot[c]];}
                for(size_t k=0;k<ne && ok;k++){
                    size_t u=ed[k].u,v=ed[k].v;
                    if(!pre[u] && !pre[v] && !(mask>>u&1u) && !(mask>>v&1u))ok=0;
                }
                if(ok && cost<best)best=cost;
            }
            if(fabs(ce-best)>1e-9 || ce>cg+1e-9)bad++;
            cheaper+=ce<cg-1e-9;trials++;
            Arena_dispose(&arena);
        }
        if(!cheaper)bad++;
        {   /* an odd cycle keeps the greedy; the protected cases; a self-conflict */
            AsmChart three[3];memset(three,0,sizeof three);three[0].area3d=5;three[1].area3d=6;three[2].area3d=7;
            AsmRun run={0};run.charts=three;run.n_charts=3;
            size_t chart[3]={0,1,2};AhbConflict tri[3]={{0,1,1},{1,2,1},{2,0,1}};
            AhbGraph g={&run,chart,3,NULL,0};
            Arena_T arena=Arena_new_sized((size_t)1<<16);
            uint8_t re[3]={0,0,0},rg[3]={0,0,0};
            if(ahb_cover_exact(arena,&g,tri,3,NULL,SIZE_MAX,NULL,re) || ahb_cover_greedy(arena,&g,tri,3,NULL,SIZE_MAX,NULL,rg) || memcmp(re,rg,3))bad++;
            three[0].area3d=100;three[1].area3d=10;three[2].area3d=100;
            size_t link[1][2]={{0,1}};AhbConflict one_edge[1]={{1,2,1}},self[1]={{2,2,1}};
            AhbGraph h={&run,chart,3,(const size_t (*)[2])link,1};
            uint8_t one[3]={0,1,0},both[3]={0,1,1},removed[3];
            memset(removed,0,3);if(ahb_cover_exact(arena,&h,one_edge,1,NULL,SIZE_MAX,NULL,removed) || !removed[1] || removed[2])bad++;
            memset(removed,0,3);if(ahb_cover_exact(arena,&h,one_edge,1,NULL,SIZE_MAX,one,removed) || removed[1] || !removed[2])bad++;
            memset(removed,0,3);if(ahb_cover_exact(arena,&h,one_edge,1,NULL,SIZE_MAX,both,removed) || !removed[1] || removed[2])bad++;
            memset(removed,0,3);if(ahb_cover_exact(arena,&h,self,1,NULL,SIZE_MAX,NULL,removed) || !removed[2] || removed[1])bad++;
            Arena_dispose(&arena);
        }
        failures+=bad;
        fprintf(stderr,"  bottom-up exact cover: %zu random bipartite graphs at the brute-force optimum, %zu cheaper than the greedy; %s\n",
                trials,cheaper,bad?"FAIL":"ok");
    }
    {   /* The exact field/audit predicate, including a readmitted historical veto. */
        AsmRelation r={0};r.continuity=ASM_CONT_SOURCE;r.flags=ASM_REL_CROSSWRAP|ASM_REL_WEAK;
        if(ahb_edge(&r))failures++;
        r.continuity|=ASM_CONT_REQUIRED;r.flags|=ASM_REL_READMIT;
        if(!ahb_edge(&r))failures++;
        r.flags=0;r.continuity=ASM_CONT_VERIFIED;
        if(!ahb_edge(&r))failures++;
        r.flags=ASM_REL_CONTACT;r.continuity=ASM_CONT_REQUIRED;
        if(ahb_edge(&r))failures++;
        r.continuity=ASM_CONT_INTRACHART_CUT;
        if(!ahb_edge(&r))failures++;
    }
    for(int conflict=0;conflict<2;conflict++){
        /* Free frames rebuild the grid through four loops. A flipped parity
         * on one seam makes a frustrated cycle: some interface then carries
         * contradictory parity and is refused, so the grid cannot close. */
        Arena_T arena=Arena_new(),scratch=Arena_new();AsmRun run={0};AhbState state={0};
        if(arl_fixture(arena,&run) || ahb_init(&state,&run,arena)){Arena_dispose(&scratch);Arena_dispose(&arena);return failures+1;}
        ahb_test_tune(&state,.5);ahb_test_scramble(&run);failures+=ahb_test_leaves(&state,scratch);
        run.rels[0].flags|=ASM_REL_CROSSWRAP|ASM_REL_READMIT;
        if(conflict)run.rels[0].flags^=ASM_REL_PARITY;
        AsmRelation *saved=ARENA_ALLOC(arena,run.n_rels*sizeof *saved);memcpy(saved,run.rels,run.n_rels*sizeof *saved);
        if(ahb_reduce(&state,ves_clock_sec()+30))failures++;
        size_t roots=ahb_test_roots(&state);
        if(state.leaves!=9 || roots!=state.roots || (!conflict && (roots!=1 || state.merges!=8 || state.ejected)) || (conflict && roots<2))failures++;
        if(memcmp(saved,run.rels,run.n_rels*sizeof *saved))failures++;
        failures+=ahb_test_certified(&state,scratch);
        if(!conflict){
            /* The presentation gauge leaves a component that keeps its input
             * handedness alone and restores a reflected one bit for bit. */
            size_t nc=run.n_charts;Arena_Mark mark=Arena_save(scratch);
            uint8_t *keep=ARENA_ALLOC(scratch,nc);size_t *label=ARENA_ALLOC(scratch,nc*sizeof *label);
            double **before=ARENA_ALLOC(scratch,nc*sizeof *before);uint32_t *flags=ARENA_ALLOC(scratch,nc*sizeof *flags);
            for(size_t c=0;c<nc;c++){
                keep[c]=1;label[c]=0;flags[c]=run.charts[c].flags;
                before[c]=ARENA_ALLOC(scratch,2*run.charts[c].nv*sizeof(double));
                memcpy(before[c],run.charts[c].placed_uv,2*run.charts[c].nv*sizeof(double));
            }
            AhbFinish kept={0},restored_gauge={0};
            ahb_orient(scratch,&run,state.input_mirror,keep,label,&kept);
            for(size_t c=0;c<nc;c++){
                run.charts[c].flags^=ASM_CHART_MIRROR;
                for(size_t v=0;v<run.charts[c].nv;v++)run.charts[c].placed_uv[2*v]=-run.charts[c].placed_uv[2*v];
            }
            ahb_orient(scratch,&run,state.input_mirror,keep,label,&restored_gauge);
            int same=kept.reflected_components==0 && restored_gauge.reflected_components==1;
            for(size_t c=0;c<nc;c++)same&=run.charts[c].flags==flags[c] &&
                !memcmp(before[c],run.charts[c].placed_uv,2*run.charts[c].nv*sizeof(double));
            if(!same)failures++;
            Arena_restore(scratch,mark);
        }
        if(ahb_save(&state))failures++;
        AhbState restored={0};
        if(ahb_init(&restored,&run,arena) || ahb_load(&restored)!=1 || restored.nodes!=state.nodes || restored.roots!=state.roots ||
           restored.refusals!=state.refusals || memcmp(restored.owner,state.owner,run.n_charts*sizeof(size_t)) ||
           memcmp(restored.node,state.node,state.nodes*sizeof(AhbNode)))failures++;
        /* A different current layout invalidates the saved hierarchy. */
        run.charts[0].placed_uv[0]+=.25;
        AhbState stale={0};if(ahb_init(&stale,&run,arena) || ahb_load(&stale)!=-1)failures++;
        run.charts[0].placed_uv[0]-=.25;
        fprintf(stderr,"  bottom-up source grid %s: %zu roots, %zu parents, %zu refusals, cumulative failures %d\n",
            conflict?"with a contradictory loop":"from free frames",roots,state.merges,state.refusals,failures);
        Arena_dispose(&scratch);Arena_dispose(&arena);
    }
    {   /* A newcomer chart that lands on established material is ejected;
         * the rest of its cluster still joins, and the ejected chart keeps its
         * certified shape as a new root. Its retry is final, persists, and
         * changes neither side. Two identical runs give identical bytes. */
        Arena_T arena[2]={Arena_new(),Arena_new()},scratch=Arena_new();AsmRun run[2]={{0},{0}};AhbState state[2];
        memset(state,0,sizeof state);AhbTestRun result[2];
        for(int k=0;k<2;k++){run[k].arena=arena[k];result[k]=ahb_test_eject_run(arena[k],scratch,run+k,state+k,k?4:1);failures+=result[k].failures;}
        AhbState *s=state;size_t x_node=s->owner[10],z_node=s->owner[9];
        if(result[0].roots!=2 || result[0].ejected<1 || x_node==SIZE_MAX || s->node[x_node].kind!=AHB_EJECTED ||
           s->node[x_node].charts!=1 || z_node==SIZE_MAX || s->node[z_node].charts!=10 || x_node<run[0].n_charts)failures++;
        failures+=ahb_test_certified(s,scratch);
        AhbRefusal *final=x_node!=SIZE_MAX && z_node!=SIZE_MAX?ahb_refusal(s,x_node<z_node?x_node:z_node,x_node<z_node?z_node:x_node):NULL;
        if(!final || !final->terminal)failures++;
        int same=result[0].nodes==result[1].nodes && result[0].merges==result[1].merges &&
            !memcmp(state[0].owner,state[1].owner,run[0].n_charts*sizeof(size_t)) &&
            !memcmp(state[0].node,state[1].node,state[0].nodes*sizeof(AhbNode));
        for(size_t c=0;c<run[0].n_charts && same;c++){
            const AsmChart *p=run[0].charts+c,*q=run[1].charts+c;
            same=p->flags==q->flags && !!p->placed_uv==!!q->placed_uv &&
                (!p->placed_uv || !memcmp(p->placed_uv,q->placed_uv,2*p->nv*sizeof(double)));
        }
        if(!same)failures++;
        if(x_node!=SIZE_MAX && z_node!=SIZE_MAX){
            /* Re-running the refused pair is still a refusal and byte-neutral. */
            size_t nc=run[0].n_charts;double **before=ARENA_ALLOC(scratch,nc*sizeof *before);uint32_t *flags=ARENA_ALLOC(scratch,nc*sizeof *flags);
            for(size_t c=0;c<nc;c++){
                flags[c]=run[0].charts[c].flags;before[c]=NULL;
                if(run[0].charts[c].placed_uv){before[c]=ARENA_ALLOC(scratch,2*run[0].charts[c].nv*sizeof(double));memcpy(before[c],run[0].charts[c].placed_uv,2*run[0].charts[c].nv*sizeof(double));}
            }
            size_t nodes=s->nodes;
            if(ahb_attempt(s,x_node,z_node,ves_clock_sec()+30,NULL)!=0 || s->nodes!=nodes)failures++;
            for(size_t c=0;c<nc;c++)if(run[0].charts[c].flags!=flags[c] ||
               (before[c] && memcmp(before[c],run[0].charts[c].placed_uv,2*run[0].charts[c].nv*sizeof(double))))failures++;
            if(ahb_save(s))failures++;
            AhbState restored={0};size_t queued=1;
            if(ahb_init(&restored,run,arena[0]) || ahb_load(&restored)!=1)failures++;
            else{AhbPair *queue=ahb_queue(scratch,&restored,&queued);(void)queue;if(queued)failures++;}
            /* The finisher keeps the grid and Z. X's failing seam to Z must
             * not cost the kept sheet Z even when X is the more expensive
             * endpoint: X is dropped, or under the tear policy kept as a piece
             * of its own with that seam recorded as a tear. */
            run[0].charts[10].area3d=1000;
            char dir[512];char temp[400];
            if(ves_temp_dir(temp,sizeof temp))failures++;
            else{
                snprintf(dir,sizeof dir,"%sasm_hierarchy_selftest_%d",temp,ves_getpid());ves_mkdir(dir);
                AhbFinish finish;
                int tears=ASM_REPAIR_HIERARCHY_TEARS;
                if(ahb_finish(s,dir,ves_clock_sec()+3,s->run->rels,1,1,0,&finish) || finish.kept_charts!=(tears?11u:10u) ||
                   finish.kept_components!=(tears?2u:1u) || finish.torn_seams!=(tears?1u:0u) || finish.roots!=2)failures++;
                fprintf(stderr,"  bottom-up finisher: %zu roots, %zu joins of %zu attempts, %zu kept charts in %zu pieces, %zu tears, qualified %d\n",
                    finish.roots,finish.joins,finish.join_attempts,finish.kept_charts,finish.kept_components,finish.torn_seams,finish.geometry_qualified);
                char handoff[600],path[700];snprintf(handoff,sizeof handoff,"%s/checkpoint_only",dir);ves_mkdir(handoff);
                AhbFinish lean;int bad=ahb_finish(s,handoff,ves_clock_sec()+3,s->run->rels,1,1,1,&lean)!=0;
                Arena_T verify=Arena_new();AsmRun saved={0};saved.arena=verify;
                snprintf(path,sizeof path,"%s/proposal.asr",handoff);
                bad|=AsmStore_read_run(path,&saved)!=0 || lean.kept_charts!=finish.kept_charts || lean.kept_components!=finish.kept_components;
                const char *absent[]={"stage6_repaired.vmesh","stage6_repaired_chart.i32","stage7_audit.json"};
                for(size_t k=0;k<sizeof absent/sizeof *absent;k++){
                    snprintf(path,sizeof path,"%s/%s",handoff,absent[k]);FILE *fp=fopen(path,"rb");
                    if(fp){bad=1;fclose(fp);}
                }
                failures+=bad;Arena_dispose(&verify);
                fprintf(stderr,"  checkpoint-only finisher: readable checkpoint and same selection without mesh/labels/audit: %s\n",bad?"FAIL":"ok");
            }
        }
        fprintf(stderr,"  bottom-up ejection: %zu roots, %zu parents, %zu ejected, repeatable %s, cumulative failures %d\n",
            result[0].roots,result[0].merges,result[0].ejected,same?"yes":"NO",failures);
        Arena_dispose(&scratch);Arena_dispose(arena);Arena_dispose(arena+1);
    }
    {   /* (2026-11-05) HELD NO-EJECT (ASM_REPAIR_HIERARCHY_HELD_NO_EJECT): the ejection fixture with Z's seam to the grid
         * held. Off, X is ejected as before; on, the merge resting on the held seam alone is refused and nothing is
         * ejected (Z and X stay a piece apart from the grid); on with the seam not held, nothing changes. */
        int bad=0;size_t ejected[3]={0,0,0},roots[3]={0,0,0},refusals[3]={0,0,0};
        for(int k=0;k<3;k++){
            Arena_T arena=Arena_new(),scratch=Arena_new();AsmRun run={0};run.arena=arena;AhbState s;memset(&s,0,sizeof s);
            AhbTestRun r=ahb_test_held_eject_run(arena,scratch,&run,&s,k>=1,k!=2);
            bad|=r.failures!=0;ejected[k]=r.ejected;roots[k]=r.roots;refusals[k]=s.held_no_eject_refusals;
            if(k==1)bad|=s.owner[9]!=s.owner[10] || s.owner[9]==s.owner[2];
            Arena_dispose(&scratch);Arena_dispose(&arena);
        }
        bad|=ejected[0]<1 || ejected[1]!=0 || ejected[2]!=ejected[0] || refusals[0] || refusals[1]<1 || refusals[2] || roots[1]!=2;
        failures+=bad;
        fprintf(stderr,"  held no-eject: off ejects %zu; on refuses the merge on the held seam (%zu ejected, %zu refusals, %zu roots); "
                "an unheld seam is unchanged (%zu ejected): %s\n",ejected[0],ejected[1],refusals[1],roots[1],ejected[2],bad?"FAIL":"ok");
    }
    {   /* A loop that drifts: the top row carries 5 vox of measured gap per
         * seam, so rigid closure misses by about 5 vox on each closing seam.
         * The widening joint correction closes it without ejecting anything. */
        Arena_T arena=Arena_new(),scratch=Arena_new();AsmRun run={0};AhbState state={0};
        if(arl_fixture(arena,&run)){Arena_dispose(&scratch);Arena_dispose(&arena);return failures+1;}
        run.charts[4].flags|=ASM_CHART_TINY;ahb_test_gap(&run,0,1,5);ahb_test_gap(&run,1,2,5);ahb_test_scramble(&run);
        if(ahb_init(&state,&run,arena))failures++;
        ahb_test_tune(&state,2);failures+=ahb_test_leaves(&state,scratch);
        if(ahb_reduce(&state,ves_clock_sec()+30))failures++;
        size_t roots=ahb_test_roots(&state);
        if(roots!=1 || state.merges!=7 || state.ejected)failures++;
        failures+=ahb_test_certified(&state,scratch);
        fprintf(stderr,"  bottom-up drifting loop: %zu roots, %zu parents, %zu ejected, cumulative failures %d\n",roots,state.merges,state.ejected,failures);
        Arena_dispose(&scratch);Arena_dispose(&arena);
    }
    {   /* Two pairs whose shapes disagree (charts scaled by 0.97 and 1.03, as
         * below) need their corrections in the same wave. Four workers compute
         * them concurrently and must give the bytes of one worker. */
        Arena_T arena[3]={Arena_new(),Arena_new(),Arena_new()},scratch=Arena_new();AsmRun run[3];AhbState state[3];
        memset(run,0,sizeof run);memset(state,0,sizeof state);
        const size_t pair[4]={0,1,6,7};
        for(int k=0;k<3;k++){
            if(arl_fixture(arena[k],run+k)){failures++;continue;}
            apr_test_scale(run+k,32);
            for(size_t c=0;c<run[k].n_charts;c++){run[k].charts[c].placed=0;run[k].charts[c].placement_state=ASM_PLACE_NONE;}
            for(size_t i=0;i<4;i++){
                AsmChart *ch=run[k].charts+pair[i];float scale=i%2?1.03f:.97f;
                for(size_t v=0;v<ch->nv;v++)for(int d=0;d<2;d++)ch->uv[2*v+(size_t)d]*=scale;
            }
            if(ahb_init(state+k,run+k,arena[k])){failures++;continue;}
            state[k].workers=k?4:1;state[k].dataflow=k==2;ahb_test_tune(state+k,3);
            for(size_t i=0;i<4;i++){
                const char *reason="";Arena_Mark mark=Arena_save(scratch);
                if(!ahb_leaf(state+k,scratch,pair[i],&reason))failures++;
                Arena_restore(scratch,mark);
            }
            if(ahb_reduce(state+k,ves_clock_sec()+30))failures++;
            if(ahb_test_roots(state+k)!=2 || state[k].merges!=2 || state[k].ejected || state[k].corrections!=2 || state[k].widest!=2)failures++;
            failures+=ahb_test_certified(state+k,scratch);
        }
        int same=1;
        for(int k=1;k<3 && same;k++){   /* (2026-11-05) k=2: four workers as a canonicalized dataflow */
        same=state[0].nodes==state[k].nodes && state[0].merges==state[k].merges && state[0].rounds==state[k].rounds &&
            state[0].waves==state[k].waves && state[0].attempts==state[k].attempts && state[0].stamp==state[k].stamp &&
            !memcmp(state[0].owner,state[k].owner,run[0].n_charts*sizeof(size_t)) &&
            !memcmp(state[0].node,state[k].node,state[0].nodes*sizeof(AhbNode));
        for(size_t c=0;c<run[0].n_charts && same;c++){
            const AsmChart *p=run[0].charts+c,*q=run[k].charts+c;
            same=p->flags==q->flags && !!p->placed_uv==!!q->placed_uv &&
                (!p->placed_uv || !memcmp(p->placed_uv,q->placed_uv,2*p->nv*sizeof(double)));
        }
        }
        if(!same)failures++;
        fprintf(stderr,"  bottom-up concurrent corrections: %zu roots, %zu parents, %zu corrections in one wave, 1 and 4 workers (waves and dataflow) identical %s, cumulative failures %d\n",
            ahb_test_roots(state+1),state[1].merges,state[1].widest,same?"yes":"NO",failures);
        Arena_dispose(&scratch);Arena_dispose(arena);Arena_dispose(arena+1);Arena_dispose(arena+2);
    }
    {   /* An anchor row of five charts takes two cores whose shapes disagree
         * with its two ends (scaled by 0.97) in one wave. The second correction
         * is validated against the first's changes and published onto the new
         * successor. One and four workers give the same bytes. */
        Arena_T arena[3]={Arena_new(),Arena_new(),Arena_new()},scratch=Arena_new();AsmRun run[3];AhbState state[3];
        memset(run,0,sizeof run);memset(state,0,sizeof state);size_t onto[3]={0,0,0};
        for(int k=0;k<3;k++){
            run[k].arena=arena[k];run[k].continuity_ready=1;
            for(int c=0;c<5;c++)ahb_test_chart(arena[k],run+k,20*c,0,0,c==2?1000:400);
            ahb_test_chart(arena[k],run+k,-20,0,0,400);ahb_test_chart(arena[k],run+k,100,0,0,400);
            for(int c=0;c<4;c++)ahb_test_relation(run+k,c,c+1,0,0,0,0);
            ahb_test_relation(run+k,5,0,0,0,0,0);ahb_test_relation(run+k,4,6,0,0,0,0);
            apr_test_scale(run+k,32);
            for(size_t c=5;c<7;c++){AsmChart *ch=run[k].charts+c;for(size_t v=0;v<ch->nv;v++)for(int d=0;d<2;d++)ch->uv[2*v+(size_t)d]*=.97f;}
            if(ahb_init(state+k,run+k,arena[k])){failures++;continue;}
            state[k].workers=k?4:1;state[k].dataflow=k==2;ahb_test_tune(state+k,3);
            for(size_t c=0;c<7;c++){
                if(c==5 && (ahb_reduce(state+k,ves_clock_sec()+30) || ahb_test_roots(state+k)!=1))failures++;
                const char *reason="";Arena_Mark mark=Arena_save(scratch);
                if(!ahb_leaf(state+k,scratch,c,&reason))failures++;
                Arena_restore(scratch,mark);
            }
            size_t merges=state[k].merges;
            if(ahb_reduce(state+k,ves_clock_sec()+30))failures++;
            onto[k]=state[k].onto;
            if(ahb_test_roots(state+k)!=1 || state[k].merges!=merges+2 || state[k].ejected || state[k].onto!=1)failures++;
            failures+=ahb_test_certified(state+k,scratch);
        }
        int same=1;
        for(int k=1;k<3 && same;k++){   /* (2026-11-05) k=2: four workers as a canonicalized dataflow */
        same=state[0].nodes==state[k].nodes && state[0].merges==state[k].merges && state[0].waves==state[k].waves &&
            state[0].attempts==state[k].attempts && state[0].stamp==state[k].stamp && onto[0]==onto[k] &&
            !memcmp(state[0].owner,state[k].owner,run[0].n_charts*sizeof(size_t)) &&
            !memcmp(state[0].node,state[k].node,state[0].nodes*sizeof(AhbNode));
        for(size_t c=0;c<run[0].n_charts && same;c++){
            const AsmChart *p=run[0].charts+c,*q=run[k].charts+c;
            same=p->flags==q->flags && !!p->placed_uv==!!q->placed_uv &&
                (!p->placed_uv || !memcmp(p->placed_uv,q->placed_uv,2*p->nv*sizeof(double)));
        }
        }
        if(!same)failures++;
        fprintf(stderr,"  bottom-up concurrent corrections on one anchor: %zu roots, %zu/%zu published onto the successor, 1 and 4 workers (waves and dataflow) identical %s, cumulative failures %d\n",
            ahb_test_roots(state+1),onto[0],onto[1],same?"yes":"NO",failures);
        Arena_dispose(&scratch);Arena_dispose(arena);Arena_dispose(arena+1);Arena_dispose(arena+2);
    }
    {   /* One anchor takes several cores in a round. The grid is reduced to a
         * single root first; then B1 (right of chart 2, large), B2 (right of
         * chart 5, with a seam to B1) and S (below chart 6) are certified. B1
         * and S join the grid in the first wave. B2's survey saw only its seam
         * to chart 5; its seam to B1, which joined in that wave, makes it
         * stale, so it is surveyed again in the next wave of the same round
         * and joins over both seams without waiting for another round. */
        Arena_T arena=Arena_new(),scratch=Arena_new();AsmRun run={0};AhbState state={0};
        if(arl_fixture(arena,&run)){Arena_dispose(&scratch);Arena_dispose(&arena);return failures+1;}
        ahb_test_chart(arena,&run,60,0,0,2000);ahb_test_chart(arena,&run,60,20,0,100);ahb_test_chart(arena,&run,0,60,0,100);
        ahb_test_relation(&run,2,9,0,0,0,0);ahb_test_relation(&run,5,10,0,0,0,0);
        ahb_test_relation(&run,9,10,1,0,0,0);ahb_test_relation(&run,6,11,1,0,0,0);
        for(size_t i=run.n_rels-4;i<run.n_rels;i++)run.rels[i].seam_len=20;
        ahb_test_scramble(&run);
        if(ahb_init(&state,&run,arena))failures++;
        ahb_test_tune(&state,.5);
        for(size_t c=0;c<run.n_charts;c++){
            if(c==9){
                if(ahb_reduce(&state,ves_clock_sec()+30) || ahb_test_roots(&state)!=1)failures++;
            }
            const char *reason="";Arena_Mark mark=Arena_save(scratch);
            if(!ahb_leaf(&state,scratch,c,&reason))failures++;
            Arena_restore(scratch,mark);
        }
        size_t rounds=state.rounds,merges=state.merges,deferred=state.deferred,resurveys=state.resurveys;
        if(ahb_reduce(&state,ves_clock_sec()+30))failures++;
        size_t roots=ahb_test_roots(&state);
        if(roots!=1 || state.merges!=merges+3 || state.rounds!=rounds+1 || state.deferred!=deferred || state.resurveys!=resurveys+1 ||
           state.ejected)failures++;
        failures+=ahb_test_certified(&state,scratch);
        fprintf(stderr,"  bottom-up anchor with several cores: %zu roots, %zu parents in %zu rounds, %zu surveyed again, %zu deferred, cumulative failures %d\n",
            roots,state.merges-merges,state.rounds-rounds,state.resurveys-resurveys,state.deferred-deferred,failures);
        Arena_dispose(&scratch);Arena_dispose(&arena);
    }
    for(int contradictory=0;contradictory<2;contradictory++){
        /* A mirrored chart's orientation gauge follows its interface parity.
         * Two interface seams that disagree on parity are refused. */
        Arena_T arena=Arena_new(),scratch=Arena_new();AsmRun run={0};AhbState state={0};
        if(arl_fixture(arena,&run)){Arena_dispose(&scratch);Arena_dispose(&arena);return failures+1;}
        run.charts[4].flags|=ASM_CHART_MIRROR;ahb_test_scramble(&run);
        if(contradictory)ahb_test_relation(&run,0,1,0,0,0,ASM_REL_PARITY);
        if(ahb_init(&state,&run,arena))failures++;
        ahb_test_tune(&state,.5);failures+=ahb_test_leaves(&state,scratch);
        if(ahb_reduce(&state,ves_clock_sec()+30))failures++;
        size_t roots=ahb_test_roots(&state),refused=0;
        for(size_t k=0;k<state.refusals;k++)refused+=!strcmp(state.refusal[k].reason,"contradictory_interface_parity");
        if(contradictory?(roots<2 || !refused || state.owner[0]==state.owner[1]):(roots!=1 || state.merges!=8))failures++;
        failures+=ahb_test_certified(&state,scratch);
        fprintf(stderr,"  bottom-up parity %s: %zu roots, %zu contradictory refusals, cumulative failures %d\n",
            contradictory?"contradiction":"reflection",roots,refused,failures);
        Arena_dispose(&scratch);Arena_dispose(&arena);
    }
    {   /* The global deadline makes a refusal retryable by a resumed pass,
         * never within the pass that recorded it. */
        Arena_T arena=Arena_new(),scratch=Arena_new();AsmRun run={0};AhbState state={0};
        if(arl_fixture(arena,&run) || ahb_init(&state,&run,arena)){Arena_dispose(&scratch);Arena_dispose(&arena);return failures+1;}
        ahb_test_tune(&state,.5);failures+=ahb_test_leaves(&state,scratch);
        if(ahb_attempt(&state,0,1,ves_clock_sec()-1,NULL)!=0 || !ahb_skip(&state,0,1))failures++;
        AhbRefusal *r=ahb_refusal(&state,0,1);if(!r || r->terminal || strcmp(r->reason,"deadline"))failures++;
        if(ahb_save(&state))failures++;
        AhbState resumed={0};if(ahb_init(&resumed,&run,arena) || ahb_load(&resumed)!=1 || ahb_skip(&resumed,0,1))failures++;
        if(ahb_reduce(&resumed,ves_clock_sec()+30) || ahb_test_roots(&resumed)!=1)failures++;
        fprintf(stderr,"  bottom-up retryable deadline refusal: cumulative failures %d\n",failures);
        Arena_dispose(&scratch);Arena_dispose(&arena);
    }
    {   /* Both children deform when their shapes disagree (charts scaled
         * by 0.97 and 1.03): the correction reopens both frames. */
        Arena_T arena=Arena_new(),scratch=Arena_new();AsmRun run={0};AhbState state={0};
        if(arl_fixture(arena,&run)){Arena_dispose(&scratch);Arena_dispose(&arena);return failures+1;}
        apr_test_scale(&run,32);
        for(size_t c=0;c<run.n_charts;c++){
            run.charts[c].placed=0;run.charts[c].placement_state=ASM_PLACE_NONE;
            if(c<2)for(size_t v=0;v<run.charts[c].nv;v++)for(int d=0;d<2;d++)run.charts[c].uv[2*v+(size_t)d]*=c?1.03f:.97f;
        }
        if(ahb_init(&state,&run,arena))failures++;
        ahb_test_tune(&state,3);
        for(size_t c=0;c<2;c++){
            const char *reason="";Arena_Mark mark=Arena_save(scratch);
            if(!ahb_leaf(&state,scratch,c,&reason))failures++;
            Arena_restore(scratch,mark);
        }
        double old_length[2];
        for(int c=0;c<2;c++){const double *uv=run.charts[c].placed_uv;old_length[c]=hypot(uv[16]-uv[0],uv[17]-uv[1]);}
        int accepted=ahb_attempt(&state,0,1,ves_clock_sec()+30,NULL);
        if(accepted!=1 || state.merges!=1 || state.ejected)failures++;
        for(int c=0;c<2;c++){
            const double *uv=run.charts[c].placed_uv;double length=hypot(uv[16]-uv[0],uv[17]-uv[1]);
            if(fabs(length-old_length[c])<.01)failures++;
        }
        failures+=ahb_test_certified(&state,scratch);
        fprintf(stderr,"  bottom-up parent reopens both child shapes: accepted %d, cumulative failures %d\n",accepted,failures);
        Arena_dispose(&scratch);Arena_dispose(&arena);
    }
    {   /* A survey measures its pose in the interface field the fit was built in
         * when that field is the whole rigid set: its verdict equals one measured
         * in a fresh field. A correction started from the survey's kept verdict
         * equals one that measures the rigid state itself. */
        Arena_T arena=Arena_new(),scratch=Arena_new();AsmRun run={0};AhbState state={0};
        if(arl_fixture(arena,&run)){Arena_dispose(&scratch);Arena_dispose(&arena);return failures+1;}
        apr_test_scale(&run,32);
        for(size_t c=0;c<run.n_charts;c++){
            run.charts[c].placed=0;run.charts[c].placement_state=ASM_PLACE_NONE;
            if(c<2)for(size_t v=0;v<run.charts[c].nv;v++)for(int d=0;d<2;d++)run.charts[c].uv[2*v+(size_t)d]*=c?1.03f:.97f;
        }
        int same=0,fixes=0;
        if(!ahb_init(&state,&run,arena)){
            ahb_test_tune(&state,3);
            for(size_t c=0;c<2;c++){const char *reason="";Arena_Mark mark=Arena_save(scratch);if(!ahb_leaf(&state,scratch,c,&reason))failures++;Arena_restore(scratch,mark);}
            AhbWork w=ahb_work(arena,run.n_charts);AhbPlan p;memset(&p,0,sizeof p);p.x=0;p.y=1;
            ahb_survey(&state,&p,&w,ves_clock_sec()+30,1,state.waves);p.origin=p.anchor;
            Arena_T a2=Arena_new_sized((size_t)1<<22),s2=Arena_new_sized((size_t)1<<20);AhbUnion U;
            AhbVerdict fresh;memset(&fresh,0,sizeof fresh);fresh.arena=Arena_new_sized((size_t)1<<16);size_t faces=0;
            same=p.status==1 && p.verdict.arena && p.verdict.complete && !ahb_union(a2,&state,p.anchor,p.core,&U) &&
                !ahb_survey_measure(&state,&p,&p.motion,&U,&w,a2,s2,1,NULL,&fresh,&faces) &&
                fresh.complete==p.verdict.complete && fresh.edges==p.verdict.edges && fresh.n_forced==p.verdict.n_forced &&
                fresh.n_failing==p.verdict.n_failing && fresh.violation==p.verdict.violation && fresh.n_set==p.verdict.n_set &&
                (!fresh.edges || !memcmp(fresh.edge,p.verdict.edge,fresh.edges*sizeof *fresh.edge)) && fresh.edges>0;
            AhbFix a,b;ahb_fix_compute(&state,&p,&w,ves_clock_sec()+30,1,&a);
            AhbVerdict kept=p.verdict;memset(&p.verdict,0,sizeof p.verdict);
            ahb_fix_compute(&state,&p,&w,ves_clock_sec()+30,4,&b);p.verdict=kept;
            fixes=a.computed && b.computed && a.U.charts==b.U.charts && ahb_conflicts(&a.out.best)==ahb_conflicts(&b.out.best) &&
                a.out.best.parent_area==b.out.best.parent_area && a.out.levels==b.out.levels && !ahb_conflicts(&a.out.best);
            for(size_t k=0;k<a.U.charts && fixes;k++){
                size_t c=a.U.chart[k];
                fixes=!!a.uv[k]==!!b.uv[k] && (!a.uv[k] || !memcmp(a.uv[k],b.uv[k],2*run.charts[c].nv*sizeof(double)));
            }
            /* Decided on the rigid state: no band solve, no moved chart, the
             * rigid verdict's conflicts and parent (the correction above
             * certified the same pair). */
            {
                AhbFix r;p.rigid_only=1;ahb_fix_compute(&state,&p,&w,ves_clock_sec()+30,1,&r);p.rigid_only=0;
                int rigid=r.computed && r.rigid_only && r.out.levels==0 && ahb_conflicts(&r.out.best)>0 &&
                    ahb_conflicts(&r.out.best)==ahb_conflicts(&r.out.rigid) && r.out.best.parent_area==r.out.rigid.parent_area;
                for(size_t k=0;k<r.U.charts && rigid;k++)rigid=!r.uv[k];
                if(!rigid)fixes=0;
                fprintf(stderr,"  bottom-up rigid decision skips the band solves: %s\n",rigid?"ok":"FAIL");
                ahb_fix_free(&r);
            }
            ahb_fix_free(&a);ahb_fix_free(&b);ahb_verdict_free(&fresh);ahb_verdict_free(&p.verdict);
            /* A failed rigid survey is pending work, never a geometric
             * refusal. Its exact pair survives a checkpoint and becomes
             * eligible when the cheap frontier drains. */
            state.cheap_only=1;memset(&p,0,sizeof p);p.x=0;p.y=1;
            ahb_survey(&state,&p,&w,ves_clock_sec()+30,1,state.waves);
            AhbPublish pub=ahb_publish_scratch(arena,run.n_charts);size_t old_nodes=state.nodes;
            int pending=p.status==4 && !strcmp(p.reason,"deferred_correction") &&
                !ahb_commit(&state,&p,NULL,&pub,0,NULL) && state.nodes==old_nodes && ahb_skip(&state,0,1);
            state.cheap_only=0;pending=pending && !ahb_skip(&state,0,1);
            AhbState restored={0};pending=pending && !ahb_save(&state) && !ahb_init(&restored,&run,arena) && ahb_load(&restored)==1;
            if(pending){restored.cheap_only=1;pending=ahb_skip(&restored,0,1);restored.cheap_only=0;pending=pending && !ahb_skip(&restored,0,1);}
            if(!pending)fixes=0;
            fprintf(stderr,"  bottom-up deferred correction survives resume without becoming a refusal: %s\n",pending?"ok":"FAIL");
            Arena_dispose(&pub.scratch);ahb_verdict_free(&p.verdict);
            Arena_dispose(&s2);Arena_dispose(&a2);
        }
        if(!same || !fixes)failures++;
        fprintf(stderr,"  bottom-up survey field reuse %s, correction from the kept verdict %s, cumulative failures %d\n",
            same?"exact":"DIFFERS",fixes?"exact":"DIFFERS",failures);
        Arena_dispose(&scratch);Arena_dispose(&arena);
    }
    {   /* One interface seam that disagrees with the rest (a 30-vox measured gap
         * on 3-4) fails every seam of the joint fit of chart 4 into the ring;
         * a single-pair fit finds the pose that fails only that seam. */
        Arena_T arena=Arena_new(),scratch=Arena_new();AsmRun run={0};AhbState state={0};
        if(arl_fixture(arena,&run)){Arena_dispose(&scratch);Arena_dispose(&arena);return failures+1;}
        ahb_test_gap(&run,3,4,30);ahb_test_scramble(&run);
        int refit=0;size_t seams=0;
        if(!ahb_init(&state,&run,arena)){
            ahb_test_tune(&state,.5);
            for(size_t c=0;c<run.n_charts;c++){
                if(c==4)continue;
                const char *reason="";Arena_Mark mark=Arena_save(scratch);if(!ahb_leaf(&state,scratch,c,&reason))failures++;Arena_restore(scratch,mark);
            }
            if(ahb_reduce(&state,ves_clock_sec()+30) || ahb_test_roots(&state)!=1)failures++;
            const char *reason="";Arena_Mark mark=Arena_save(scratch);if(!ahb_leaf(&state,scratch,4,&reason))failures++;Arena_restore(scratch,mark);
            AhbWork w=ahb_work(arena,run.n_charts);AhbPlan p;memset(&p,0,sizeof p);p.x=state.owner[0];p.y=4;
            ahb_survey(&state,&p,&w,ves_clock_sec()+30,1,state.waves);
            refit=p.status==1 && p.refit;seams=p.eval.seam_edges;
            ahb_verdict_free(&p.verdict);
            if(ASM_WINDING_EJECT){
                /* Releasing the disagreeing candidate leaves a geometrically
                 * clean single-pair pose. It must NOT erase the independent
                 * source-layer conflict and publish a fused rigid parent. */
                state.join_marked=ARENA_CALLOC(arena,run.n_rels,1);
                for(size_t r=0;r<run.n_rels;r++)if(run.rels[r].a==3 && run.rels[r].b==4)state.join_marked[r]=1;
                state.winding=ahb_test_winding(arena,&run,0,4,0);
                ahb_survey(&state,&p,&w,ves_clock_sec()+30,1,state.waves);
                int guarded=p.refit && p.fused==1 && p.status==1 && !p.verdict.edges && !p.verdict.n_forced;
                if(!guarded)failures++;
                fprintf(stderr,"  bottom-up refit retains source-layer conflict: %s (status %d, fused %zu, edges %zu)\n",
                    guarded?"ok":"FAIL",p.status,p.fused,p.verdict.edges);
                /* A released seam is still useful work: closing it can keep
                 * the remainder connected after resolving the layer conflict. */
                AhbFix fix;ahb_test_tune(&state,1);
                ahb_fix_compute(&state,&p,&w,ves_clock_sec()+30,1,&fix);
                if(!fix.out.levels)failures++;
                fprintf(stderr,"  bottom-up source conflict with a released seam still refines: %s\n",fix.out.levels?"ok":"FAIL");
                ahb_fix_free(&fix);
                ahb_verdict_free(&p.verdict);
            }
        }
        if(!refit || seams!=1)failures++;
        fprintf(stderr,"  bottom-up single-pair survey fit: adopted %s, %zu failing seam(s), cumulative failures %d\n",refit?"yes":"NO",seams,failures);
        Arena_dispose(&scratch);Arena_dispose(&arena);
    }
    {
        /* A parent with no remaining seam/metric defect must reach contact
         * clearing immediately, even with a long fitting allowance. */
        Arena_T arena=Arena_new();AsmRun run={0};
        if(arl_fixture(arena,&run)){Arena_dispose(&arena);return failures+1;}
        run.n_rels=0;run.charts[0].pose_x=0;run.charts[1].pose_x=6;
        uint8_t member[9]={1,1,0,0,0,0,0,0,0};
        AsmField *f=AsmField_new_local(arena,&run,member,NULL);AsmContactStats before={0},after={0};
        AsmRepairOpts opts;AsmRepair_defaults(&opts);opts.compact=opts.admission_incident_sources=opts.finish_clearance=1;
        opts.iterations=opts.pose_iterations=opts.clearance_iterations=64;opts.pose_seconds=1;opts.deadline=ves_clock_sec()+5;
        opts.closure_iterations=0;AsmRepairStats stats={0};
        int okay=f && !AsmField_build_contacts(f) && !AsmContacts_measure(f->contacts,f->uv,NULL,NULL,NULL,&before) && before.pairs;
        if(okay)okay=apr_solve(f,&opts,&stats)==0 && stats.iterations==0 && stats.pose_phase_steps==0 && stats.clearance_steps &&
            !AsmContacts_measure(f->contacts,f->uv,NULL,NULL,NULL,&after) && after.complete && !after.pairs &&
            apa_chart_metric(f,0) && apa_chart_metric(f,1);
        failures+=!okay;
        fprintf(stderr,"  bottom-up contact completion before further fitting: %s, %zu steps, %zu pairs\n",okay?"ok":"FAIL",stats.clearance_steps,after.pairs);
        Arena_dispose(&arena);
    }
    {   /* Selection by the regions before the finisher. Region A is {0,1,3}
         * (seams 0-1 and 0-3 required), region B is {6}, and seam 3-6 is
         * optional. A finisher join along 3-6 (made required) links A's lesser
         * piece {3} to B. A's largest piece {0,1} must survive although the
         * joined piece {3,6} is larger, B keeps 6, and the join is reverted
         * with its dropped side. When 0-3 passes, the join links two kept
         * pieces and survives. */
        Arena_T arena=Arena_new(),scratch=Arena_new();
        size_t kept[2]={0},pieces[2]={0},reverted[2]={0};uint32_t continuity[2]={0};int registered[2][4]={{0}};
        for(int apart=1;apart>=0;apart--){
            AsmRun run={0};
            if(arl_fixture(arena,&run)){failures++;continue;}
            for(size_t c=0;c<run.n_charts;c++){
                AsmChart *ch=run.charts+c;int use=c==0 || c==1 || c==3 || c==6;
                ch->placed=use;ch->placement_state=use?ASM_PLACE_ROOT:ASM_PLACE_NONE;ch->placed_uv=NULL;
                if(!use)continue;
                double dx=apart && (c==3 || c==6)?100:0;
                ch->placed_uv=ARENA_ALLOC(arena,2*ch->nv*sizeof(double));
                for(size_t v=0;v<ch->nv;v++){ch->placed_uv[2*v]=ch->xyz[3*v]+dx;ch->placed_uv[2*v+1]=ch->xyz[3*v+1];}
            }
            run.charts[6].area3d=1000;
            size_t joined=SIZE_MAX;
            for(size_t i=0;i<run.n_rels;i++){
                AsmRelation *r=run.rels+i;
                if(!(r->a==0 && (r->b==1 || r->b==3)))r->continuity&=~(uint32_t)ASM_CONT_REQUIRED;
                if(r->a==3 && r->b==6)joined=i;
            }
            AsmRelation *base=ARENA_ALLOC(arena,run.n_rels*sizeof *base);memcpy(base,run.rels,run.n_rels*sizeof *base);
            if(joined==SIZE_MAX){failures++;continue;}
            run.rels[joined].continuity|=ASM_CONT_REQUIRED;
            uint8_t mirror[9]={0},protect[9]={0};AhbFinish fin;memset(&fin,0,sizeof fin);
            if(ahb_select(scratch,&run,base,1,mirror,protect,NULL,0,&fin))failures++;
            kept[apart]=fin.kept_charts;pieces[apart]=fin.kept_components;reverted[apart]=fin.joins_reverted;
            continuity[apart]=run.rels[joined].continuity^base[joined].continuity;
            const size_t probe[4]={0,1,3,6};
            for(int k=0;k<4;k++)registered[apart][k]=AsmChart_registered(run.charts+probe[k]);
        }
        if(kept[1]!=3 || pieces[1]!=2 || reverted[1]!=1 || continuity[1] ||
           !registered[1][0] || !registered[1][1] || registered[1][2] || !registered[1][3])failures++;
        if(kept[0]!=4 || pieces[0]!=1 || reverted[0] || continuity[0]!=ASM_CONT_REQUIRED ||
           !registered[0][0] || !registered[0][1] || !registered[0][2] || !registered[0][3])failures++;
        fprintf(stderr,"  bottom-up selection by base regions: joined apart %zu charts in %zu pieces (%zu reverted), joined together %zu in %zu (%zu reverted), cumulative failures %d\n",
            kept[1],pieces[1],reverted[1],kept[0],pieces[0],reverted[0],failures);
        Arena_dispose(&scratch);Arena_dispose(&arena);
    }
    {   /* A leaf whose own map fails the chart metric (chart 0 stretched by
         * 18% along u) is recovered by the admission's metric-band refinement
         * and certified; the refinement stops once the metric holds, so the
         * stretch shrinks toward the 10% band rather than vanishing. The
         * chart's intrinsic map is left as it was. An unstrained leaf
         * (chart 1) is certified without recovery. */
        Arena_T arena=Arena_new(),scratch=Arena_new();AsmRun run={0};AhbState state={0};
        const char *reason[2]={"",""};int certified[2]={0,0},unchanged=0;double area=0;
        if(!arl_fixture(arena,&run)){
            for(size_t c=0;c<run.n_charts;c++){run.charts[c].placed=0;run.charts[c].placement_state=ASM_PLACE_NONE;}
            AsmChart *ch=run.charts;size_t bytes=2*ch->nv*sizeof(float);
            float *stretched=ARENA_ALLOC(arena,bytes),*copy=ARENA_ALLOC(arena,bytes);
            for(size_t v=0;v<ch->nv;v++){stretched[2*v]=1.18f*ch->uv[2*v];stretched[2*v+1]=ch->uv[2*v+1];}
            ch->uv=stretched;memcpy(copy,stretched,bytes);
            if(!ahb_init(&state,&run,arena)){
                for(size_t c=0;c<2;c++){
                    double *uv=ARENA_ALLOC(arena,2*run.charts[c].nv*sizeof(double));Arena_Mark mark=Arena_save(scratch);
                    certified[c]=ahb_leaf_certify(&state,scratch,c,uv,reason+c);Arena_restore(scratch,mark);
                    if(!c && certified[c])for(size_t t=0;t<ch->nf;t++){
                        const int32_t *tri=ch->faces+3*t;const double *p=uv+2*tri[0],*q=uv+2*tri[1],*r=uv+2*tri[2];
                        area+=.5*fabs((q[0]-p[0])*(r[1]-p[1])-(q[1]-p[1])*(r[0]-p[0]));
                    }
                }
                unchanged=!memcmp(ch->uv,copy,bytes);
            }
        }
        if(!certified[0] || strcmp(reason[0],"certified_recovered_leaf") || !certified[1] ||
           strcmp(reason[1],"certified_local_leaf") || !unchanged || !(area<.98*1.18*400 && area>.9*400))failures++;
        fprintf(stderr,"  bottom-up leaf metric recovery: stretched leaf %s (%s), plain leaf %s (%s), uv area %.1f of 400, intrinsic map unchanged %s, cumulative failures %d\n",
            certified[0]?"certified":"REFUSED",reason[0],certified[1]?"certified":"REFUSED",reason[1],area,unchanged?"yes":"NO",failures);
        Arena_dispose(&scratch);Arena_dispose(&arena);
    }
    {   /* News for a refused core (ahb_no_news). Anchor node 9 holds charts 0
         * and 1 in frame 0; leaf 2 was refused there, landing over chart 0.
         * A later change far away (chart 1) is no news; a change at chart 0,
         * another frame, or no refusal record is always worth a try. */
        Arena_T arena=Arena_new();AsmRun run={0};AhbState state={0};int news[7]={-1,-1,-1,-1,-1,-1,-1};
        if(!arl_fixture(arena,&run) && !ahb_init(&state,&run,arena)){
            AhbState *s=&state;s->nodes=10;
            s->node[9]=(AhbNode){{0,1},SIZE_MAX,0,1,2,0,1,0,AHB_PARENT,800};s->next[0]=1;s->next[1]=SIZE_MAX;
            s->node[2]=(AhbNode){{SIZE_MAX,SIZE_MAX},SIZE_MAX,2,2,1,0,0,0,AHB_LEAF,400};
            s->frame[9]=0;s->frame[2]=2;
            const double b0[4]={0,0,10,10},b1[4]={200,0,210,10},land[4]={8,0,18,10};
            memcpy(s->box,b0,sizeof b0);memcpy(s->box+4,b1,sizeof b1);memcpy(s->refused_box+8,land,sizeof land);
            s->refused_frame[2]=0;s->refused_stamp[2]=5;s->stamp_of[0]=3;s->stamp_of[1]=7;
            news[0]=!ahb_no_news(s,9,2);                  /* only far away changed: no news */
            s->stamp_of[0]=6;news[1]=!ahb_no_news(s,9,2);  /* the landing site changed */
            s->stamp_of[0]=3;s->frame[9]=4;news[2]=!ahb_no_news(s,9,2);s->frame[9]=0;   /* another frame */
            s->refused_frame[2]=SIZE_MAX;news[3]=!ahb_no_news(s,9,2);                   /* never refused */
            s->refused_frame[2]=0;s->box[0]=-60;s->box[2]=-25;s->stamp_of[0]=6;news[4]=!ahb_no_news(s,9,2); /* changed, 33 vox off */
            /* A budget-limited refusal holds at its own budget and is news once the budget rises. */
            s->refused_level[2]=0;s->budget_level=0;news[5]=!ahb_no_news(s,9,2);
            s->budget_level=1;news[6]=!ahb_no_news(s,9,2);s->budget_level=0;s->refused_level[2]=SIZE_MAX;
        }
        if(news[0]!=0 || news[1]!=1 || news[2]!=1 || news[3]!=1 || news[4]!=0 || news[5]!=0 || news[6]!=1)failures++;
        fprintf(stderr,"  bottom-up news for refused cores: far change %d, landing change %d, other frame %d, unrefused %d, beyond the margin %d, "
            "limited at its budget %d, limited after the budget rose %d, cumulative failures %d\n",
            news[0],news[1],news[2],news[3],news[4],news[5],news[6],failures);
        Arena_dispose(&arena);
    }
    {   /* The join phase. The grid's rows meet only along optional source
         * seams (the vertical seams lose their requirement), so the reduction
         * leaves one root per row; the join phase makes the six vertical seams
         * required and merges the rows into one certified root, nothing
         * ejected, every joined seam passing. */
        Arena_T arena=Arena_new(),scratch=Arena_new();AsmRun run={0};AhbState state={0};
        size_t before=0,after=0,marked=0;int bad=1;
        if(!arl_fixture(arena,&run)){
            for(size_t c=0;c<run.n_charts;c++){run.charts[c].placed=0;run.charts[c].placement_state=ASM_PLACE_NONE;}
            for(size_t i=0;i<run.n_rels;i++)if(run.rels[i].b==run.rels[i].a+3)run.rels[i].continuity&=~(uint32_t)ASM_CONT_REQUIRED;
            if(!ahb_init(&state,&run,arena)){
                ahb_test_tune(&state,3);bad=ahb_test_leaves(&state,scratch)!=0;
                if(!bad)bad=ahb_reduce(&state,ves_clock_sec()+30)!=0;
                before=ahb_test_roots(&state);
                size_t sole=0;state.budget_level=2;state.no_escalate=1;marked=ahb_join_prepare(&state,&sole);if(state.budget_level || state.no_escalate || sole)bad++;
                if(!bad)bad=ahb_reduce(&state,ves_clock_sec()+30)!=0;
                after=ahb_test_roots(&state);
                bad+=ahb_test_certified(&state,scratch);
                for(size_t i=0;i<run.n_rels;i++)if(run.rels[i].b==run.rels[i].a+3 && !(run.rels[i].continuity&ASM_CONT_REQUIRED))bad++;
                if(state.ejected)bad++;
            }
        }
        if(bad || before!=3 || marked!=6 || after!=1)failures++;
        /* (2026-11-02, flex6) the no-escalation switch's values: only a nonzero number turns escalation off */
        if(ahb_no_escalate_value(NULL) || ahb_no_escalate_value("") || ahb_no_escalate_value("0") || ahb_no_escalate_value("x") ||
           !ahb_no_escalate_value("1") || !ahb_no_escalate_value("2"))failures++;
        /* (2026-11-02, flex7) the join phase prepared by the test: the escalation is skipped only by the switch, never by
         * no_escalate (phase 1's handover rule stays out of the join phase) */
        if(state.no_escalate || state.skip_escalation)failures++;
        /* the join-eject value: unset, empty, garbage, 0, negative or over 0.5 keep the constant; a fraction replaces it */
        {
            const double d=ASM_REPAIR_HIERARCHY_JOIN_EJECT_FRACTION;
            if(ahb_join_eject_value(NULL)!=d || ahb_join_eject_value("")!=d || ahb_join_eject_value("x")!=d ||
               ahb_join_eject_value("0")!=d || ahb_join_eject_value("-0.1")!=d || ahb_join_eject_value("0.9")!=d ||
               ahb_join_eject_value("0.1")!=0.1 || ahb_join_eject_value("0.5")!=0.5)failures++;
            /* the pre-check and the acceptance follow the value: 10% of a 400 vox^2 child admits a 39 vox^2 bound and
             * a 39 vox^2 ejection, refuses 41; the constant again after */
            AhbState e;memset(&e,0,sizeof e);AhbNode en[2];memset(en,0,sizeof en);en[0].area=1000;en[1].area=400;e.node=en;e.no_eject=1;
            AhbPlan ep;memset(&ep,0,sizeof ep);ep.anchor=0;ep.core=1;
            AhbEval ev;memset(&ev,0,sizeof ev);ev.parent_area=1361;ev.removed_area=39;
            AhbEval ev2=ev;ev2.parent_area=1359;ev2.removed_area=41;
            int at_d=ahb_eject_ok(&e,&ep,&ev);
            ahb_join_eject_fraction=0.1;
            int ok10=ahb_eject_ok(&e,&ep,&ev),no10=ahb_eject_ok(&e,&ep,&ev2);
            int pre_ok=!ahb_layer_loss_impossible(1000,400,39,1),pre_no=ahb_layer_loss_impossible(1000,400,41,1);
            ahb_join_eject_fraction=d;
            if(at_d!=(d*400>=39) || !ok10 || no10 || !pre_ok || !pre_no || ahb_layer_loss_impossible(1000,400,8,1))failures++;
            fprintf(stderr,"  bottom-up join-eject switch (VESUVIUS_BU_JOIN_EJECT values; 10%% admits 39 of 400, refuses 41, "
                "pre-check alike; the constant restored) and the no-escalation switch kept out of the handover rule: %s\n",
                failures?"FAIL (cumulative)":"ok");
        }
        fprintf(stderr,"  bottom-up join phase: %zu roots after the required reduction, %zu optional seams made required, %zu root(s) after joins, cumulative failures %d\n",
            before,marked,after,failures);
        Arena_dispose(&scratch);Arena_dispose(&arena);
    }
    {   /* Deadlines (ahb_deadlines). PHerc0139 10^3: 1,800 s over 53 Mfaces
         * keeps the fixed 170 s reserve; the join window is the larger of the
         * fixed window, 2 s per Mface and the join share of the 1,630 s of
         * work. A 1,000 Mface source grows the reserve to 3,000 s. */
        double reduce=0,join=0,share=ASM_REPAIR_HIERARCHY_JOIN_SHARE*(1800-170);
        ahb_deadlines(0,1800,53,&reduce,&join);
        double window=fmax(fmax(1630-(acf_growth_deadline(0,1800)),2.0*53),share);
        int bad=fabs(join-1630)>1e-9 || fabs((join-reduce)-window)>1e-9 || !(reduce>0);
        ahb_deadlines(0,7200,1000,&reduce,&join);bad|=fabs(join-(7200-ASM_REPAIR_HIERARCHY_FINALIZE_SEC_PER_MFACE*1000))>1e-9;
        /* A resume starts its clock AFTER loading, gives all 18,000 s to work,
         * and moving the start (load time) never shortens that allowance. */
        double r2=0,j2=0;ahb_work_deadlines(1234,18000,1108,&reduce,&join);
        ahb_work_deadlines(5678,18000,1108,&r2,&j2);
        bad|=fabs(join-19234)>1e-9 || fabs((j2-join)-4444)>1e-9 || fabs((r2-reduce)-4444)>1e-9;
        ahb_work_deadlines(100,1,1108,&reduce,&join);bad|=reduce!=100 || join!=101;
        failures+=bad;
        fprintf(stderr,"  bottom-up deadlines: 1,800 s over 53 Mfaces reduces until %.1f s and joins until %.1f s, cumulative failures %d\n",
            1630-window,1630.0,failures);
    }
    {   /* Minimum piece (ahb_min_piece). Pieces are charts joined by passing
         * required seams: charts 0-1 are one piece (800 vox^2); charts 2 and 3
         * are displaced pieces of 400 each, and seams 1-2 and 0-3 are tears.
         * A minimum of 500 drops 2 and 3 and clears both tears; 300 keeps
         * all three pieces and both tears. */
        for(int pass=0;pass<4;pass++){
            Arena_T arena=Arena_new(),scratch=Arena_new();AsmRun run={0};AhbMinPiece st;memset(&st,0,sizeof st);
            int bad=1,reg[4]={0,0,0,0};size_t torn=0;
            if(!arl_fixture(arena,&run)){
                for(size_t c=0;c<run.n_charts;c++){
                    AsmChart *ch=run.charts+c;int use=c<4;
                    ch->placed=use;ch->placement_state=use?ASM_PLACE_ROOT:ASM_PLACE_NONE;ch->placed_uv=NULL;
                    if(!use)continue;
                    double shift=c==2?200:c==3?100:0;
                    ch->placed_uv=ARENA_ALLOC(arena,2*ch->nv*sizeof(double));
                    for(size_t v=0;v<ch->nv;v++){ch->placed_uv[2*v]=ch->xyz[3*v]+shift;ch->placed_uv[2*v+1]=ch->xyz[3*v+1];}
                }
                for(size_t i=0;i<run.n_rels;i++){AsmRelation *r=run.rels+i;if((r->a==1 && r->b==2) || (r->a==0 && r->b==3))r->flags|=ASM_REL_TORN;}
                /* Pass 2: the base relations say seam 2-5 was no source
                 * obligation (a join-phase mark); chart 2 is dropped, so its
                 * continuity reverts, while seam 0-1 (both kept) keeps its own. */
                AsmRelation *base=NULL;size_t s25=SIZE_MAX,s01=SIZE_MAX;uint32_t c01=0;
                if(pass==2){
                    base=ARENA_ALLOC(arena,run.n_rels*sizeof *base);memcpy(base,run.rels,run.n_rels*sizeof *base);
                    for(size_t i=0;i<run.n_rels;i++){
                        if(run.rels[i].a==2 && run.rels[i].b==5){s25=i;base[i].continuity&=~(uint32_t)ASM_CONT_REQUIRED;}
                        if(run.rels[i].a==0 && run.rels[i].b==1){s01=i;c01=run.rels[i].continuity;base[i].continuity&=~(uint32_t)ASM_CONT_REQUIRED;}
                    }
                }
                AsmChart *saved_charts=ARENA_ALLOC(arena,run.n_charts*sizeof *saved_charts);
                AsmRelation *saved_rels=ARENA_ALLOC(arena,run.n_rels*sizeof *saved_rels);
                memcpy(saved_charts,run.charts,run.n_charts*sizeof *saved_charts);
                memcpy(saved_rels,run.rels,run.n_rels*sizeof *saved_rels);
                bad=pass==3?ahb_min_piece_measure(scratch,&run,500,NULL,&st,0)!=0:
                    ahb_min_piece(scratch,&run,pass==1?300:500,base,&st)!=0;
                if(pass==2)bad|=s25==SIZE_MAX || s01==SIZE_MAX || run.rels[s25].continuity!=base[s25].continuity ||
                                run.rels[s01].continuity!=c01 || st.joins_reverted!=1;
                for(size_t i=0;i<run.n_rels;i++)torn+=!!(run.rels[i].flags&ASM_REL_TORN);
                for(int c=0;c<4;c++)reg[c]=AsmChart_registered(run.charts+c)!=0;
                if(pass==3)bad|=st.pieces!=3 || st.kept!=1 || st.dropped!=2 || st.dropped_charts!=2 || st.tears_cleared || torn!=2 ||
                    memcmp(saved_charts,run.charts,run.n_charts*sizeof *saved_charts) || memcmp(saved_rels,run.rels,run.n_rels*sizeof *saved_rels);
                else if(pass!=1)bad|=st.pieces!=3 || st.kept!=1 || st.dropped!=2 || st.dropped_charts!=2 || st.tears_cleared!=2 || torn || !reg[0] || !reg[1] || reg[2] || reg[3];
                else bad|=st.pieces!=3 || st.kept!=3 || st.dropped || st.tears_cleared || torn!=2 || !reg[2] || !reg[3];
            }
            failures+=bad;
            fprintf(stderr,"  bottom-up minimum piece %d%s: %zu pieces, %zu kept, %zu dropped, %zu tears left, %zu join marks reverted, cumulative failures %d\n",
                pass==1?300:500,pass==2?" with base relations":pass==3?" inventory only":"",st.pieces,st.kept,st.dropped,torn,st.joins_reverted,failures);
            Arena_dispose(&scratch);Arena_dispose(&arena);
        }
    }
    {   /* Released join seams. As in the join phase above, the rows are
         * three roots after the required reduction, but vertical seam 1-4
         * corresponds to the top of chart 4, 20 vox off: no pose makes it
         * pass. The survey's single-pair fits land row 1 on row 0 by seams
         * 0-3 and 2-5; 1-4 fails. With ASM_REPAIR_HIERARCHY_JOIN_RELEASE it
         * is released (it was optional before the join phase) and the rows
         * join into one root, certified apart from it; without, 1-4 is a
         * conflict and rows 0 and 1 stay apart. */
        Arena_T arena=Arena_new(),scratch=Arena_new();AsmRun run={0};AhbState state={0};
        size_t before=0,after=0,marked=0,sole=0,released=0;int bad=1;
        if(!arl_fixture(arena,&run)){
            for(size_t c=0;c<run.n_charts;c++){run.charts[c].placed=0;run.charts[c].placement_state=ASM_PLACE_NONE;}
            for(size_t i=0;i<run.n_rels;i++){
                AsmRelation *r=run.rels+i;if(r->b!=r->a+3)continue;
                r->continuity&=~(uint32_t)ASM_CONT_REQUIRED;
                if(r->a==1)for(int k=0;k<r->corr_count;k++){
                    AsmCorr *w=run.corr+r->corr_first+k;w->vb=(int32_t)(8*9+k);w->trim_b=apr_test_trim(run.charts+r->b,w->vb);
                }
            }
            if(!ahb_init(&state,&run,arena)){
                ahb_test_tune(&state,3);bad=ahb_test_leaves(&state,scratch)!=0;
                if(!bad)bad=ahb_reduce(&state,ves_clock_sec()+30)!=0;
                before=ahb_test_roots(&state);
                marked=ahb_join_prepare(&state,&sole);
                if(!bad)bad=ahb_reduce(&state,ves_clock_sec()+30)!=0;
                after=ahb_test_roots(&state);
                bad+=ahb_test_certified(&state,scratch);
                if(state.join_marked)for(size_t i=0;i<run.n_rels;i++)released+=state.join_marked[i] && run.rels[i].a==1 && run.rels[i].b==4;
            }
        }
        size_t want=ASM_REPAIR_HIERARCHY_JOIN_RELEASE?1:2;
        if(bad || before!=3 || marked!=6 || after!=want || released!=(size_t)ASM_REPAIR_HIERARCHY_JOIN_RELEASE)failures++;
        fprintf(stderr,"  bottom-up released join seams: %zu roots, %zu marked, %zu root(s) after joins (want %zu), cumulative failures %d\n",
            before,marked,after,want,failures);
        Arena_dispose(&scratch);Arena_dispose(&arena);
    }
    {   /* Sole dropped links (ahb_join_mark). The grid's rows are three roots.
         * Rows 0 and 1 meet only along legacy-dropped seams, rows 1 and 2 along
         * plain seams and one dropped seam (4-7). The plain seams become
         * required; of the dropped seams exactly one between rows 0 and 1 does
         * (the sole link), and 4-7 does not. A cross-wrap dropped seam never. */
        Arena_T arena=Arena_new(),scratch=Arena_new();AsmRun run={0};size_t marked=0,sole=0,up=0,down=0;int bad=1;
        if(!arl_fixture(arena,&run) && run.n_charts>=9){
            size_t *owner=ARENA_ALLOC(arena,run.n_charts*sizeof *owner);
            for(size_t c=0;c<run.n_charts;c++)owner[c]=c<9?c/3:SIZE_MAX;
            for(size_t i=0;i<run.n_rels;i++){
                AsmRelation *r=run.rels+i;if(r->b!=r->a+3)continue;
                r->continuity&=~(uint32_t)ASM_CONT_REQUIRED;
                if(r->a<3 || r->a==4)r->flags|=ASM_REL_DROPPED;
                if(r->a==2)r->flags|=ASM_REL_CROSSWRAP;
            }
            marked=ahb_join_mark(&run,owner,scratch,&sole,NULL,NULL,0);bad=0;
            for(size_t i=0;i<run.n_rels;i++){
                const AsmRelation *r=run.rels+i;if(r->b!=r->a+3)continue;
                int req=AsmField_relation_required(r)!=0;
                if(r->a<3)up+=(size_t)req;else down+=(size_t)req;
                if((r->a==2 || r->a==4) && req)bad++;
                if((r->a==3 || r->a==5) && !req)bad++;
            }
        }
        int on=ASM_REPAIR_HIERARCHY_JOIN_DROPPED_SOLE && !ASM_REPAIR_HIERARCHY_JOIN_DROPPED;
        if(bad || up!=(size_t)on || down!=2 || sole!=(size_t)on || marked!=2+(size_t)on)failures++;
        fprintf(stderr,"  bottom-up sole dropped links: %zu required between rows 0-1, %zu between rows 1-2, %zu sole, %zu marked, cumulative failures %d\n",
            up,down,sole,marked,failures);
        Arena_dispose(&scratch);Arena_dispose(&arena);
    }
    {   /* The layer-cut guard. The same grid, but rows 0 and 1 meet only along
         * the layer cut's own drops (ASM_REL_LAYER_CUT): no sole link returns,
         * both candidates are withheld, rows 1-2 are unchanged. Then the
         * ledger of an inventory written before the bit: a matching row marks
         * its relation; a row naming other charts or no relation does not. */
        Arena_T arena=Arena_new(),scratch=Arena_new();AsmRun run={0};size_t marked=0,sole=0,up=0,down=0,withheld=0;int bad=1;
        int32_t first=-1;
        if(!arl_fixture(arena,&run) && run.n_charts>=9){
            size_t *owner=ARENA_ALLOC(arena,run.n_charts*sizeof *owner);
            for(size_t c=0;c<run.n_charts;c++)owner[c]=c<9?c/3:SIZE_MAX;
            for(size_t i=0;i<run.n_rels;i++){
                AsmRelation *r=run.rels+i;if(r->b!=r->a+3)continue;
                r->continuity&=~(uint32_t)ASM_CONT_REQUIRED;
                if(r->a<3 || r->a==4)r->flags|=ASM_REL_DROPPED;
                if(r->a<2)r->flags|=ASM_REL_LAYER_CUT;
                if(r->a==2)r->flags|=ASM_REL_CROSSWRAP;
                if(r->a==0 && first<0)first=(int32_t)i;
            }
            marked=ahb_join_mark(&run,owner,scratch,&sole,NULL,&withheld,0);bad=0;
            for(size_t i=0;i<run.n_rels;i++){
                const AsmRelation *r=run.rels+i;if(r->b!=r->a+3)continue;
                int req=AsmField_relation_required(r)!=0;
                if(r->a<3)up+=(size_t)req;else down+=(size_t)req;
            }
        }
        int on=ASM_REPAIR_HIERARCHY_JOIN_DROPPED_SOLE && !ASM_REPAIR_HIERARCHY_JOIN_DROPPED && ASM_REPAIR_HIERARCHY_LAYER_CUT_GUARD;
        if(bad || up!=0 || down!=2 || sole!=0 || marked!=2 || withheld!=(on?2u:0u))failures++;
        /* the ledger */
        size_t ledger_ok=0;
        if(!bad && first>=0){
            char dir[256],path[320];snprintf(dir,sizeof dir,VES_SELFTEST_DIR "/asm_layer_cut_ledger_%d",ves_getpid());ves_mkdir(VES_SELFTEST_DIR);ves_mkdir(dir);
            for(size_t i=0;i<run.n_rels;i++)run.rels[i].flags&=~(uint32_t)ASM_REL_LAYER_CUT;
            AsmRelation *r=run.rels+first;
            snprintf(path,sizeof path,"%s/stage2b_layer_cut.csv",dir);FILE *f=fopen(path,"wb");
            if(f){
                fprintf(f,"pass,relation,a,b,witnesses,radial_step,seam_len,rms,n_corr,normal_gap\n");
                fprintf(f,"1,%d,%d,%d,39,29.46,101.3,1.445,17,0.027\n",first,r->a,r->b);        /* matches */
                fprintf(f,"1,%d,%d,%d,5,1.0,40.0,1.0,8,0.01\n",first,r->a,r->b+1);               /* other charts */
                fprintf(f,"2,%zu,0,1,5,1.0,40.0,1.0,8,0.01\n",run.n_rels+5);                     /* no such relation */
                fclose(f);
                AhbLedger lg;snprintf(path,sizeof path,"%s/stage4_inventory.asr",dir);
                int rc=ahb_layer_cut_ledger(&run,path,&lg);
                size_t bits=0;for(size_t i=0;i<run.n_rels;i++)bits+=(run.rels[i].flags&ASM_REL_LAYER_CUT)!=0;
                ledger_ok=!rc && lg.rows==3 && lg.marked==1 && lg.mismatched==2 && bits==1 && (r->flags&ASM_REL_LAYER_CUT);
                snprintf(path,sizeof path,"%s/missing/stage4_inventory.asr",dir);
                if(ahb_layer_cut_ledger(&run,path,&lg)!=-1)ledger_ok=0;
            }
            if(ledger_ok)ves_selftest_clean(dir);
        }
        if(!ledger_ok)failures++;
        fprintf(stderr,"  bottom-up layer-cut guard: %zu required between rows 0-1 (want 0), %zu between rows 1-2, %zu sole, %zu withheld; ledger %s; cumulative failures %d\n",
            up,down,sole,withheld,ledger_ok?"ok":"FAIL",failures);
        Arena_dispose(&scratch);Arena_dispose(&arena);
    }
    for(int crosswrap=0;crosswrap<2;crosswrap++){
        /* Soft seams from the start: the layer cut's source drop becomes an
         * obligation; a cross-wrap veto only when cross-wrap vetoes are taken
         * back too; a drop without a source run, the cleaning loop's own drop
         * and a seam already required are left as they are. */
        Arena_T arena=Arena_new();AsmRun run={0};size_t n=0,x=0;int bad=1,want[9]={0};
        if(!arl_fixture(arena,&run) && run.n_charts>=9){
            bad=0;
            for(size_t i=0;i<run.n_rels;i++){
                AsmRelation *r=run.rels+i;if(r->b!=r->a+3)continue;
                if(r->a<4){r->continuity&=~(uint32_t)ASM_CONT_REQUIRED;r->flags|=ASM_REL_DROPPED;}
                if(r->a<3)r->flags|=ASM_REL_LAYER_CUT;
                if(r->a==0)r->continuity|=ASM_CONT_SOURCE;
                if(r->a==1){r->flags|=ASM_REL_CROSSWRAP;r->continuity|=ASM_CONT_SOURCE;}
                if(r->a==2)r->continuity&=~(uint32_t)(ASM_CONT_SOURCE|ASM_CONT_CUT|ASM_CONT_VERIFIED);
                if(r->a<6)want[r->a]=r->a==0 || r->a>=4 || (r->a==1 && crosswrap) ? 1 : 0;
            }
            n=ahb_rejoin_start(&run,1,crosswrap,&x);
            for(size_t i=0;i<run.n_rels;i++){
                const AsmRelation *r=run.rels+i;if(r->b!=r->a+3 || r->a>=6)continue;
                if((AsmField_relation_required(r)!=0)!=want[r->a])bad=1;
            }
        }
        if(bad || n!=1 || x!=(size_t)crosswrap)failures++;
        fprintf(stderr,"  bottom-up soft seams from the start (cross-wrap %s): %zu layer-cut drop(s) (want 1), %zu cross-wrap veto(es) (want %d) made required, %s; cumulative failures %d\n",
            crosswrap?"on":"off",n,x,crosswrap,bad?"FAIL":"ok",failures);
        Arena_dispose(&arena);
    }
    {   /* The reconstruction re-gate's two outcomes close the join phase's door: a withdrawn reconstruction
         * (no SOURCE) and a vetoed one (CROSSWRAP) are neither join candidates nor obligations; a kept one is
         * a candidate, as before. And the inventory's sibling path. */
        AsmRelation kept={0},withdrawn={0},vetoed={0};
        kept.flags=ASM_REL_WEAK;kept.continuity=ASM_CONT_SOURCE|ASM_CONT_RECONSTRUCTED;
        withdrawn.flags=ASM_REL_WEAK|ASM_REL_RECON_GATED;withdrawn.continuity=ASM_CONT_RECONSTRUCTED;
        vetoed.flags=ASM_REL_WEAK|ASM_REL_CROSSWRAP|ASM_REL_RECON_GATED;vetoed.continuity=ASM_CONT_SOURCE|ASM_CONT_RECONSTRUCTED;
        char sib[64];
        int sib_ok=!ahb_sibling_path("a/b\\inv.asr","stage2_pairs.csv",sib,sizeof sib) && !strcmp(sib,"a/b\\stage2_pairs.csv") &&
                   !ahb_sibling_path("inv.asr","stage2_pairs.csv",sib,sizeof sib) && !strcmp(sib,"stage2_pairs.csv") &&
                   ahb_sibling_path("inv.asr","stage2_pairs.csv",sib,8)!=0;
        int ok=ahb_join_seam(&kept) && !ahb_join_seam(&withdrawn) && !ahb_join_seam(&vetoed) &&
               !AsmField_relation_required(&withdrawn) && !AsmField_relation_required(&vetoed) && sib_ok;
        if(!ok)failures++;
        fprintf(stderr,"  bottom-up reconstruction re-gate: join candidates kept %d withdrawn %d vetoed %d, sibling path %s; cumulative failures %d\n",
            ahb_join_seam(&kept),ahb_join_seam(&withdrawn),ahb_join_seam(&vetoed),sib_ok?"ok":"FAIL",failures);
    }
    {   /* The minimum area judges the piece. Region {0,1} (seam 0-1 required,
         * 400 vox^2 each) meets the minimum of 100; chart 2 (50 vox^2) is a
         * region of its own that the join phase attached by seam 1-2 (made
         * required, passing); chart 3 (50 vox^2) stayed alone. 0, 1 and 2
         * are kept, 3 is dropped, and the join survives. */
        Arena_T arena=Arena_new(),scratch=Arena_new();AsmRun run={0};int kept[4]={-1,-1,-1,-1},joined=0;
        if(!arl_fixture(arena,&run)){
            for(size_t c=0;c<run.n_charts;c++){
                AsmChart *ch=run.charts+c;int use=c<4;
                ch->placed=use;ch->placement_state=use?ASM_PLACE_ROOT:ASM_PLACE_NONE;ch->placed_uv=NULL;
                if(!use)continue;
                ch->placed_uv=ARENA_ALLOC(arena,2*ch->nv*sizeof(double));
                for(size_t v=0;v<ch->nv;v++){ch->placed_uv[2*v]=ch->xyz[3*v]+(c==3?100:0);ch->placed_uv[2*v+1]=ch->xyz[3*v+1];}
            }
            run.charts[2].area3d=run.charts[3].area3d=50;
            size_t link=SIZE_MAX;
            for(size_t i=0;i<run.n_rels;i++){
                AsmRelation *r=run.rels+i;
                if(!(r->a==0 && r->b==1))r->continuity&=~(uint32_t)ASM_CONT_REQUIRED;
                if(r->a==1 && r->b==2)link=i;
            }
            AsmRelation *base=ARENA_ALLOC(arena,run.n_rels*sizeof *base);memcpy(base,run.rels,run.n_rels*sizeof *base);
            if(link!=SIZE_MAX){
                run.rels[link].continuity|=ASM_CONT_REQUIRED;
                uint8_t mirror[9]={0},protect[9]={0};AhbFinish fin;memset(&fin,0,sizeof fin);
                if(!ahb_select(scratch,&run,base,100,mirror,protect,NULL,0,&fin)){
                    for(int c=0;c<4;c++)kept[c]=AsmChart_registered(run.charts+c);
                    joined=!!(run.rels[link].continuity&ASM_CONT_REQUIRED);
                }
            }
        }
        if(kept[0]!=1 || kept[1]!=1 || kept[2]!=1 || kept[3]!=0 || !joined)failures++;
        fprintf(stderr,"  bottom-up minimum area by piece: kept %d%d%d%d, join kept %d, cumulative failures %d\n",
            kept[0],kept[1],kept[2],kept[3],joined,failures);
        Arena_dispose(&scratch);Arena_dispose(&arena);
    }
    {   /* Cut leaves. Chart 0 is a small cone (apex angle sum 1.49 rad, a proved
         * orientation obstruction): it is refused whole as needing a cut, then
         * opened on its private run, spliced back and certified. Chart 1 (a
         * flat triangle) has no obstruction, so its cut is refused and it is
         * left as it was. The witnesses of the relation between them keep
         * their source vertex on their own face after the splice. */
        enum {N=8};Arena_T arena=Arena_new(),scratch=Arena_new();AsmRun run={0};run.arena=arena;AhbState state={0};
        float xyz[3*(N+1)]={0},uv[2*(N+1)]={0};int32_t vid[N+1],faces[3*N];
        float other_xyz[]={100,100,0,101,100,0,100,101,0},other_uv[]={100,100,101,100,100,101};int32_t other_faces[]={0,1,2},other_vid[]={0,1,2};
        xyz[2]=1;
        for(int v=0;v<=N;v++)vid[v]=v;
        for(int k=0;k<N;k++){
            double angle=2*acos(-1.)*k/N;
            xyz[3*(k+1)]=uv[2*(k+1)]=(float)(.25*cos(angle));xyz[3*(k+1)+1]=uv[2*(k+1)+1]=(float)(.25*sin(angle));
            faces[3*k]=0;faces[3*k+1]=k+1;faces[3*k+2]=(k+1)%N+1;
        }
        AsmChart charts[2];memset(charts,0,sizeof charts);
        charts[0].id=0;charts[0].parent=-1;charts[0].nv=N+1;charts[0].nf=N;charts[0].xyz=xyz;charts[0].uv=uv;charts[0].vid=vid;charts[0].faces=faces;
        charts[1].id=1;charts[1].parent=-1;charts[1].nv=3;charts[1].nf=1;charts[1].xyz=other_xyz;charts[1].uv=other_uv;charts[1].vid=other_vid;charts[1].faces=other_faces;
        AsmRelation relation={0};relation.a=0;relation.b=1;relation.flags=ASM_REL_WEAK;relation.continuity=ASM_CONT_SOURCE;
        relation.corr_count=N;relation.n_corr=N;AsmCorr corr[N];memset(corr,0,sizeof corr);
        for(int k=0;k<N;k++){
            corr[k].va=k+1;corr[k].vb=k%3;corr[k].valid=3;corr[k].trim_a.valid=corr[k].trim_b.valid=1;
            corr[k].trim_a.face=k;corr[k].trim_b.face=0;
        }
        run.charts=charts;run.n_charts=2;run.rels=&relation;run.n_rels=1;run.corr=corr;run.n_corr=N;
        const char *reason[2]={"",""};int whole[2]={-1,-1},certified=0,bad=0;size_t n=SIZE_MAX,obligations=0;
        const float *kept_xyz=charts[1].xyz;
        if(!ahb_init(&state,&run,arena)){
            for(size_t c=0;c<2;c++){
                double *leaf=ARENA_ALLOC(arena,2*run.charts[c].nv*sizeof(double));Arena_Mark mark=Arena_save(scratch);
                whole[c]=ahb_leaf_certify(&state,scratch,c,leaf,reason+c);Arena_restore(scratch,mark);
            }
            uint8_t candidate[2]={1,1},opened[2]={0,0};Arena_T pool[2]={Arena_new_sized((size_t)1<<20),Arena_new_sized((size_t)1<<20)};
            const char *ledger_path="ahb_cut_leaves_selftest.csv";FILE *ledger=fopen(ledger_path,"wb");
            /* The leaf repairs' deadline: spent, nothing is opened or changed. */
            size_t late=SIZE_MAX,late_obligations=0,late_torn=0;uint8_t late_opened[2]={0,0};
            if(ledger){late=ahb_cut_leaves(&run,arena,scratch,candidate,pool,2,ves_clock_sec()-1,late_opened,ledger,&late_obligations,&late_torn);}
            if(late || late_opened[0] || late_opened[1] || late_obligations || run.charts[1].xyz!=kept_xyz)bad++;
            if(ledger){size_t torn_cuts=0;n=ahb_cut_leaves(&run,arena,scratch,candidate,pool,2,ves_clock_sec()+1e9,opened,ledger,&obligations,&torn_cuts);if(torn_cuts)n=SIZE_MAX;fclose(ledger);remove(ledger_path);}
            if(n==1 && opened[0] && !opened[1]){
                const AsmChart *ch=run.charts;
                bad+=ch->nv<=N+1 || ch->placed || run.n_rels!=1+obligations || run.n_corr!=N+2*obligations || !obligations;
                for(size_t i=1;i<run.n_rels;i++)bad+=run.rels[i].a!=0 || run.rels[i].b!=0 || !(run.rels[i].continuity&ASM_CONT_INTRACHART_CUT);
                for(int k=0;k<N;k++){
                    const AsmCorr *w=run.corr+run.rels[0].corr_first+k;int on=0;
                    for(int j=0;j<3;j++)on|=ch->faces[3*(size_t)w->trim_a.face+j]==w->va;
                    bad+=!on || w->va<0 || (size_t)w->va>=ch->nv || ch->vid[w->va]!=k+1 || w->vb!=k%3;
                }
                bad+=run.charts[1].nv!=3 || run.charts[1].xyz!=kept_xyz;
                if(!ahb_init(&state,&run,arena)){
                    double *leaf=ARENA_ALLOC(arena,2*ch->nv*sizeof(double));const char *why="";
                    certified=ahb_leaf_certify(&state,scratch,0,leaf,&why) && !strcmp(why,"certified_local_leaf");
                }
            }
            Arena_dispose(pool);Arena_dispose(pool+1);
        }
        if(whole[0]!=0 || strcmp(reason[0],"leaf_needs_cut") || whole[1]!=1 || n!=1 || bad || !certified)failures++;
        fprintf(stderr,"  bottom-up cut leaves: cone %s (%s), %zu opened with %zu cut obligations, witnesses and partner kept %s, cut leaf %s, cumulative failures %d\n",
            whole[0]?"certified whole":"refused whole",reason[0],n,obligations,bad?"NO":"yes",certified?"certified":"REFUSED",failures);
        Arena_dispose(&scratch);Arena_dispose(&arena);
    }
    {   /* Roots are frames. Charts 0 and 1 (one required-source region) lie in
         * one coordinate frame with their seam passing, but belong to two
         * roots, as an ejected chart and its former parent do. By geometry
         * alone they are one piece; by roots, the region keeps the larger
         * root (chart 0, 400 vox^2) and drops chart 1 (300 vox^2); under the
         * tear policy both stay and their seam is recorded as a tear. */
        Arena_T arena=Arena_new(),scratch=Arena_new();AsmRun run={0};int geometry[2]={-1,-1},frames[2]={-1,-1},torn[3]={-1,-1,-1};
        if(!arl_fixture(arena,&run)){
            AsmRelation *base=ARENA_ALLOC(arena,run.n_rels*sizeof *base);
            for(size_t i=0;i<run.n_rels;i++){
                AsmRelation *r=run.rels+i;
                if(!(r->a==0 && r->b==1))r->continuity&=~(uint32_t)ASM_CONT_REQUIRED;
            }
            memcpy(base,run.rels,run.n_rels*sizeof *base);
            size_t owner[9];for(size_t c=0;c<9;c++)owner[c]=c;owner[1]=9;
            for(int pass=0;pass<3;pass++){
                for(size_t c=0;c<run.n_charts;c++){
                    AsmChart *ch=run.charts+c;int use=c<2;
                    ch->placed=use;ch->placement_state=use?ASM_PLACE_ROOT:ASM_PLACE_NONE;ch->placed_uv=NULL;
                    if(!use)continue;
                    ch->placed_uv=ARENA_ALLOC(arena,2*ch->nv*sizeof(double));
                    for(size_t v=0;v<ch->nv;v++){ch->placed_uv[2*v]=ch->xyz[3*v];ch->placed_uv[2*v+1]=ch->xyz[3*v+1];}
                }
                run.charts[1].area3d=300;memcpy(run.rels,base,run.n_rels*sizeof *base);
                uint8_t mirror[9]={0},protect[9]={0};AhbFinish fin;memset(&fin,0,sizeof fin);
                if(!ahb_select(scratch,&run,base,1,mirror,protect,pass?owner:NULL,pass==2,&fin)){
                    int *kept=pass==2?torn:pass?frames:geometry;
                    for(int c=0;c<2;c++)kept[c]=AsmChart_registered(run.charts+c);
                    if(pass==2){
                        torn[2]=0;
                        for(size_t i=0;i<run.n_rels;i++){
                            int tear=!!(run.rels[i].flags&ASM_REL_TORN),link=run.rels[i].a==0 && run.rels[i].b==1;
                            if(tear!=link)torn[2]=-1;else if(tear && torn[2]>=0)torn[2]++;
                        }
                        if(fin.torn_seams!=1)torn[2]=-1;
                    }
                }
            }
        }
        if(geometry[0]!=1 || geometry[1]!=1 || frames[0]!=1 || frames[1]!=0 || torn[0]!=1 || torn[1]!=1 || torn[2]!=1)failures++;
        fprintf(stderr,"  bottom-up roots are frames: by geometry kept %d%d, by roots kept %d%d, with tears kept %d%d and %d tear, cumulative failures %d\n",
            geometry[0],geometry[1],frames[0],frames[1],torn[0],torn[1],torn[2],failures);
        Arena_dispose(&scratch);Arena_dispose(&arena);
    }
    {   /* Torn cuts. A cone of apex angle sum 2.81 rad (height 12, rim radius 6)
         * develops into a sector whose slit edges end 26 vox apart: its cut
         * cannot close within the 4 vox seam tolerance, and with the cut
         * seams recorded as tears the chart flattens and qualifies. */
        enum {N=16,RINGS=4};Arena_T arena=Arena_new();AsmRun run={0};run.arena=arena;
        size_t nv=1+(size_t)N*RINGS,nf=(size_t)N*(2*RINGS-1),face=0;
        float *xyz=ARENA_CALLOC(arena,3*nv,sizeof(float)),*uv=ARENA_CALLOC(arena,2*nv,sizeof(float));
        int32_t *vid=ARENA_ALLOC(arena,nv*sizeof(int32_t)),*faces=ARENA_ALLOC(arena,3*nf*sizeof(int32_t));
        xyz[2]=12;vid[0]=0;
        for(int ring=1;ring<=RINGS;ring++)for(int k=0;k<N;k++){
            int32_t v=1+(ring-1)*N+k;double radius=1.5*ring,angle=2*acos(-1.)*k/N;
            vid[v]=v;xyz[3*v]=uv[2*v]=(float)(radius*cos(angle));xyz[3*v+1]=uv[2*v+1]=(float)(radius*sin(angle));
            xyz[3*v+2]=(float)(12-3*ring);
            if(ring==1){faces[3*face]=0;faces[3*face+1]=v;faces[3*face+2]=1+(k+1)%N;face++;}
            else{
                int32_t a=v-N,b=1+(ring-2)*N+(k+1)%N,c=1+(ring-1)*N+(k+1)%N;
                int32_t tri[]={a,v,c,a,c,b};memcpy(faces+3*face,tri,sizeof tri);face+=2;
            }
        }
        AsmChart ch={0};ch.id=0;ch.parent=-1;ch.nv=nv;ch.nf=nf;ch.xyz=xyz;ch.uv=uv;ch.vid=vid;ch.faces=faces;
        ch.placed=1;ch.placement_state=ASM_PLACE_ROOT;run.charts=&ch;run.n_charts=1;
        AsmRepairOpts opts;AsmRepair_defaults(&opts);opts.compact=1;
        const char *closed="",*opened_reason="";int prepared=-1,made=-1,torn=0,seams=-1;
        opts.deadline=ves_clock_sec()+3;
        int closed_ok=api_cut_recover_from(&run,0,&opts,1,0,&closed,NULL,&prepared);
        opts.deadline=ves_clock_sec()+10;
        int open_ok=api_cut_recover_from(&run,0,&opts,1,1,&opened_reason,NULL,&made);
        if(open_ok){
            for(size_t i=0;i<run.n_rels;i++)torn+=!!(run.rels[i].flags&ASM_REL_TORN);
            AsmField *f=AsmField_new_local(arena,&run,NULL,NULL);seams=f?(int)f->n_seams:-1;
            if(f && !apa_chart_metric(f,0))open_ok=0;
        }
        if(closed_ok || prepared!=1 || !open_ok || made!=1 || !torn || torn!=(int)run.n_rels || seams!=0 || strcmp(opened_reason,"intrinsic_torn_cut_qualified"))failures++;
        fprintf(stderr,"  bottom-up torn cone cut: closed %s (%s), torn %s (%s), %d torn cut seams, %d field seams, cumulative failures %d\n",
            closed_ok?"QUALIFIED":"refused",closed,open_ok?"qualified":"REFUSED",opened_reason,torn,seams,failures);
        Arena_dispose(&arena);
    }
    {   /* Split leaves. Chart 0 is a strip of four unit quads (x 0..4) split
         * into piece 0 (quads 0-1), a remainder (quad 2) and piece 1 (quad 3).
         * Its relation to chart 1 has five witnesses: two on piece 0, one on
         * the remainder, two on piece 1. The split keeps every face owned
         * once, piece 0 in the slot, and each witness on the chart that owns
         * its face, at the same source vertex and on a face that holds it. */
        Arena_T arena=Arena_new();AsmRun run={0};run.arena=arena;int bad=0;size_t appended=0;
        float xyz[30],uv[20];int32_t vid[10],faces[24],piece[8]={0,0,0,0,-1,-1,1,1};
        for(int x=0;x<5;x++)for(int y=0;y<2;y++){int v=2*x+y;vid[v]=100+v;xyz[3*v]=(float)(4*x);xyz[3*v+1]=(float)(4*y);xyz[3*v+2]=0;uv[2*v]=(float)(4*x);uv[2*v+1]=(float)(4*y);}
        for(int q=0;q<4;q++){int32_t a=2*q,b=2*q+2,c=2*q+3,e=2*q+1,tri[]={a,b,c,a,c,e};memcpy(faces+6*q,tri,sizeof tri);}
        float other_xyz[]={100,100,0,101,100,0,100,101,0},other_uv[]={0,0,1,0,0,1};int32_t other_faces[]={0,1,2},other_vid[]={0,1,2};
        run.n_charts=2;run.cap_charts=2;run.charts=ARENA_CALLOC(arena,2,sizeof(AsmChart));
        AsmChart *ch=run.charts;ch->id=0;ch->parent=-1;ch->nv=10;ch->nf=8;ch->xyz=xyz;ch->uv=uv;ch->vid=vid;ch->faces=faces;ch->flags=ASM_CHART_SUSPECT;
        run.charts[1]=*ch;run.charts[1].id=1;run.charts[1].nv=3;run.charts[1].nf=1;run.charts[1].xyz=other_xyz;run.charts[1].uv=other_uv;
        run.charts[1].vid=other_vid;run.charts[1].faces=other_faces;run.charts[1].flags=0;
        const int32_t wv[5]={0,2,4,9,6},wf[5]={0,2,4,7,6},owner[5]={0,0,3,2,2};
        run.n_corr=run.cap_corr=5;run.corr=ARENA_CALLOC(arena,5,sizeof(AsmCorr));
        for(int k=0;k<5;k++){AsmCorr *w=run.corr+k;w->va=wv[k];w->vb=k%3;w->valid=3;w->trim_a.valid=w->trim_b.valid=1;w->trim_a.face=wf[k];w->trim_b.face=0;}
        run.n_rels=run.cap_rels=1;run.rels=ARENA_CALLOC(arena,1,sizeof(AsmRelation));
        run.rels->a=0;run.rels->b=1;run.rels->flags=ASM_REL_WEAK;run.rels->continuity=ASM_CONT_SOURCE;run.rels->corr_first=0;run.rels->corr_count=5;run.rels->n_corr=5;run.rels->seam_len=10;
        AhbSplit sp;memset(&sp,0,sizeof sp);sp.piece=piece;sp.uv=uv;sp.pieces=2;sp.ok=1;
        appended=ahb_split_apply(&run,0,&sp,arena);
        size_t faces_total=0;for(size_t c=0;c<run.n_charts;c++)if(c!=1)faces_total+=run.charts[c].nf;
        bad+=appended!=2 || run.n_charts!=4 || faces_total!=8 || run.charts[0].nf!=4 || run.charts[2].nf!=2 || run.charts[3].nf!=2;
        bad+=(run.charts[0].flags&ASM_CHART_SUSPECT)!=0 || !(run.charts[2].flags&ASM_CHART_CUT_CHILD) || run.charts[2].parent!=-1 || run.charts[3].parent!=-1 ||
             !(run.charts[3].flags&ASM_CHART_FLAT_FAILED) || AsmChart_in_layout(run.charts+3) || !AsmChart_in_layout(run.charts+2);
        bad+=run.n_rels!=3;
        size_t seen=0;
        for(size_t i=0;i<run.n_rels;i++){
            const AsmRelation *r=run.rels+i;const AsmChart *a=run.charts+r->a;if(r->b!=1){bad++;continue;}
            for(int32_t k=0;k<r->corr_count;k++){
                const AsmCorr *w=run.corr+r->corr_first+k;int on=0,found=-1;
                for(int q=0;q<3;q++)on|=a->faces[3*(size_t)w->trim_a.face+(size_t)q]==w->va;
                for(int j=0;j<5;j++)if(a->vid[w->va]==100+wv[j] && owner[j]==r->a)found=j;
                bad+=!on || found<0;seen++;
            }
        }
        bad+=seen!=5;
        if(bad)failures++;
        fprintf(stderr,"  bottom-up split leaves: %zu charts appended, %zu relations, %zu witnesses placed, cumulative failures %d\n",
            appended,run.n_rels,seen,failures);
        Arena_dispose(&arena);
    }
    failures+=AsmRepair_contact_progress_selftest();
    {   /* (2026-11-04) Held distortion vetoes (ahb_hold_distortion_vetoes). The grid's 12 seams, one case each: relate's
         * unimodality veto and its isometry veto, both on a 3-D source run with the witnesses edge to edge, become
         * obligations; a distortion veto without a source run, or with its witnesses 4.5 vox apart or 2 vox off the
         * surface, stays vetoed; a short seam, a tangency contact, a tear, a layer-cut drop and a cleaning-loop drop are
         * not this class; an accepted seam and an already required veto are left as they are. Then: idempotent, and
         * without the stacked-layer certificate nothing is held. */
        Arena_T arena=Arena_new();AsmRun run={0};int bad=1;AhbHoldStats st,again,guard;
        memset(&st,0,sizeof st);memset(&again,0,sizeof again);memset(&guard,0,sizeof guard);
        static const int want_required[12]={1,1,0,0,0,0,0,0,0,0,1,1};
        if(!arl_fixture(arena,&run) && run.n_rels==12){
            AsmRun copy=run;copy.rels=ARENA_ALLOC(arena,run.n_rels*sizeof *copy.rels);
            for(size_t i=0;i<run.n_rels;i++){
                AsmRelation *r=run.rels+i;r->continuity=ASM_CONT_SOURCE;r->mean_gap=0.6;r->normal_gap=0.02;
                switch(i){
                case 0:r->flags=ASM_REL_CROSSWRAP|ASM_REL_WEAK;break;
                case 1:r->flags=ASM_REL_WEAK;break;
                case 2:r->flags=ASM_REL_WEAK;r->continuity=0;break;
                case 3:r->flags=ASM_REL_SHORT;break;
                case 4:r->flags=ASM_REL_CROSSWRAP|ASM_REL_WEAK|ASM_REL_CONTACT;break;
                case 5:r->flags=ASM_REL_WEAK|ASM_REL_TORN;break;
                case 6:r->flags=ASM_REL_WEAK|ASM_REL_DROPPED|ASM_REL_LAYER_CUT;break;
                case 7:r->flags=ASM_REL_WEAK|ASM_REL_DROPPED;break;
                case 8:r->flags=ASM_REL_WEAK;r->mean_gap=4.5;break;
                case 9:r->flags=ASM_REL_WEAK;r->normal_gap=2.0;break;
                case 10:r->flags=0;break;
                default:r->flags=ASM_REL_CROSSWRAP|ASM_REL_WEAK;r->continuity|=ASM_CONT_REQUIRED;break;
                }
            }
            memcpy(copy.rels,run.rels,run.n_rels*sizeof *copy.rels);
            /* the guard first, on the copy: no certificate, nothing held, nothing touched */
            AhbState none;memset(&none,0,sizeof none);
            size_t held_without=ahb_hold_distortion_start(&none,&copy,1,&guard);
            bad=held_without!=0 || guard.held!=0 || memcmp(copy.rels,run.rels,run.n_rels*sizeof *copy.rels)!=0;
            size_t held=ahb_hold_distortion_vetoes(&run,&st,NULL);
            for(size_t i=0;i<run.n_rels;i++)bad+=(AsmField_relation_required(run.rels+i)!=0)!=want_required[i];
            bad+=held!=2 || st.held!=2 || st.unimodality!=1 || st.isometry!=1 || st.no_source_run!=1 || st.apart_in_3d!=2 ||
                 st.already_required!=1;
            bad+=ahb_hold_distortion_vetoes(&run,&again,NULL)!=0 || again.already_required!=3;
            bad+=ahb_distortion_veto_class(run.rels+3)!=0 || ahb_distortion_veto_class(run.rels+2)!=-1 ||
                 ahb_distortion_veto_class(run.rels+8)!=-2 || ahb_distortion_veto_class(run.rels+0)!=1 ||
                 ahb_distortion_veto_class(run.rels+1)!=2;
        }
        bad+=ASM_REPAIR_HIERARCHY_HOLD_DISTORTION_VETOES!=1;
        if(bad)failures++;
        fprintf(stderr,"  bottom-up holds distortion vetoes with a 3-D source run (%zu held: %zu unimodality, %zu isometry; %zu "
            "without a source run, %zu apart in 3-D stay vetoed; idempotent; nothing without the certificate): %s\n",
            st.held,st.unimodality,st.isometry,st.no_source_run,st.apart_in_3d,bad?"FAIL":"ok");
        Arena_dispose(&arena);
    }
    {   /* (2026-11-03) a finished run drops its pre-join checkpoint; any run that may still resume or be reused keeps it */
        int bad=ahb_keep_state(0,1,0,0,0)!=0 || ahb_keep_state(1,1,0,0,0)!=1 || ahb_keep_state(0,0,0,0,0)!=1 ||
                ahb_keep_state(0,1,1,0,0)!=1 || ahb_keep_state(0,1,0,1,0)!=1 || ahb_keep_state(0,1,0,0,1)!=1 ||
                ASM_REPAIR_KEEP_STATE!=0;
        fprintf(stderr,"  bottom-up finished runs drop the pre-join checkpoint (kept when asked, unfinished, stopped, "
                "checkpoint-only, batch-preparing): %s\n",bad?"FAIL":"ok");
        failures+=bad;
    }
    {   /* Join-phase ejection is minor or nothing: anchor 1000 and core 400
         * vox^2; a 5 vox^2 ejection that leaves a parent of 1395 passes, a
         * 200 vox^2 one does not, and in phase 1 both do. */
        AhbState s;memset(&s,0,sizeof s);AhbNode nodes[2];memset(nodes,0,sizeof nodes);
        nodes[0].area=1000;nodes[1].area=400;s.node=nodes;AhbPlan p;memset(&p,0,sizeof p);p.anchor=0;p.core=1;
        AhbEval minor;memset(&minor,0,sizeof minor);minor.parent_area=1395;minor.removed_area=5;
        AhbEval major=minor;major.parent_area=1200;major.removed_area=200;
        AhbEval small=minor;small.parent_area=900;small.removed_area=5;
        int ok[6];s.no_eject=0;ok[0]=ahb_eject_ok(&s,&p,&minor);ok[1]=ahb_eject_ok(&s,&p,&major);ok[2]=ahb_eject_ok(&s,&p,&small);
        s.no_eject=1;ok[3]=ahb_eject_ok(&s,&p,&minor);ok[4]=ahb_eject_ok(&s,&p,&major);ok[5]=ahb_eject_ok(&s,&p,&small);
        int want3=ASM_REPAIR_HIERARCHY_JOIN_EJECT_FRACTION*400>=5;
        if(ok[0]!=1 || ok[1]!=1 || ok[2]!=0 || ok[3]!=want3 || ok[4]!=0 || ok[5]!=0)failures++;
        fprintf(stderr,"  bottom-up join-phase ejection is minor: phase 1 %d%d%d, joins %d%d%d, cumulative failures %d\n",
            ok[0],ok[1],ok[2],ok[3],ok[4],ok[5],failures);
        /* A stacked join (contact over a quarter of the smaller side) is
         * refused without a correction in the join phase only. */
        int st[4]={ahb_join_stacked(1000,400,150,1),ahb_join_stacked(1000,400,50,1),ahb_join_stacked(1000,400,150,0),ahb_join_stacked(400,1000,150,1)};
        int want=ASM_REPAIR_HIERARCHY_JOIN_STACKED*400<150;
        if(st[0]!=want || st[1] || st[2] || st[3]!=want)failures++;
        fprintf(stderr,"  bottom-up stacked joins refused early: %d%d%d%d, cumulative failures %d\n",st[0],st[1],st[2],st[3],failures);
        /* A fit stacked past the rigid-decision fraction of the smaller side
         * (either phase) is decided on its rigid state. */
        int sr[3]={ahb_stacked_rigid(1000,400,41),ahb_stacked_rigid(1000,400,39),ahb_stacked_rigid(400,1000,41)};
        int wr=ASM_REPAIR_HIERARCHY_STACKED_RIGID>0 && ASM_REPAIR_HIERARCHY_STACKED_RIGID*400<41,wr2=ASM_REPAIR_HIERARCHY_STACKED_RIGID>0 && ASM_REPAIR_HIERARCHY_STACKED_RIGID*400<39;
        if(sr[0]!=wr || sr[1]!=wr2 || sr[2]!=wr)failures++;
        fprintf(stderr,"  bottom-up stacked fits decided rigidly: %d%d%d, cumulative failures %d\n",sr[0],sr[1],sr[2],failures);
        /* The join phase caps a correction's base allowance; phase 1 and the
         * escalation levels scale as before. Two million faces: phase 1
         * 4 + 120 s, the join phase the cap, 4x the cap one level up. */
        AhbState b;memset(&b,0,sizeof b);b.min_seconds=ASM_REPAIR_HIERARCHY_MIN_SEC;b.seconds_per_mface=ASM_REPAIR_HIERARCHY_SEC_PER_MFACE;
        double full=ASM_REPAIR_HIERARCHY_MIN_SEC+2*ASM_REPAIR_HIERARCHY_SEC_PER_MFACE,cap=fmin(full,ASM_REPAIR_HIERARCHY_JOIN_ATTEMPT_SEC);
        double al[4];al[0]=ahb_allowance(&b,2000000);b.no_eject=1;al[1]=ahb_allowance(&b,2000000);
        al[2]=ahb_allowance(&b,1000);b.budget_level=1;al[3]=ahb_allowance(&b,2000000);
        double lean=fmin(ASM_REPAIR_HIERARCHY_MIN_SEC+ASM_REPAIR_HIERARCHY_SEC_PER_MFACE*1e-3,ASM_REPAIR_HIERARCHY_JOIN_ATTEMPT_SEC);
        if(fabs(al[0]-full)>1e-9 || fabs(al[1]-cap)>1e-9 || fabs(al[2]-lean)>1e-9 || fabs(al[3]-4*cap)>1e-9)failures++;
        fprintf(stderr,"  bottom-up join corrections capped: %.1f %.1f %.2f %.1f s, cumulative failures %d\n",al[0],al[1],al[2],al[3],failures);
    }
    fprintf(stderr,"  bottom-up certified reduction, ejection, loops, parity and resume: %s (%d failures)\n",failures?"FAIL":"ok",failures);
    return failures;
}
