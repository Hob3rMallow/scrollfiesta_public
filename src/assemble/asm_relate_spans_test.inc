typedef struct ArSpanTestFixture {
    size_t n;
    const float *a,*b,*xa,*xb,*dist,*gap;
    int64_t source_a,source_b;
    int old_a,old_b,new_a,new_b;
    double iso,uni,legacy_iso[2],legacy_uni[2];
    size_t spans;
} ArSpanTestFixture;

static int ar_span_test_checks,ar_span_test_failures;
static void ar_span_test_check(int condition,const char *what)
{
    ar_span_test_checks++;
    if(!condition){ar_span_test_failures++;fprintf(stderr,"[stable spans] FAIL %s\n",what);}
}

static int ar_span_test_equal(const ArSpanStats *a,const ArSpanStats *b)
{
    return a->iso==b->iso&&a->unimodal==b->unimodal&&a->tried==b->tried&&
           a->checked==b->checked&&a->agree==b->agree;
}

static int ar_span_test_selftest(void)
{
    ar_span_test_checks=ar_span_test_failures=0;
    ArSpanTestFixture fixtures[]={
      {11,ar_span_test_0_a_uv,ar_span_test_0_b_uv,ar_span_test_0_a_xyz,ar_span_test_0_b_xyz,ar_span_test_0_dist,ar_span_test_0_gap,606957,608039,103,145,579,648,
       .03400901332497597,35.0/42,{.030188515782356262,.03278235346078873},{23.0/24,21.0/25},42},
      {12,ar_span_test_1_a_uv,ar_span_test_1_b_uv,ar_span_test_1_a_xyz,ar_span_test_1_b_xyz,ar_span_test_1_dist,ar_span_test_1_gap,606957,607001,103,125,579,601,
       .12748503684997559,47.0/51,{.1323462426662445,.09043050557374954},{34.0/37,30.0/31},51},
      {10,ar_span_test_2_a_uv,ar_span_test_2_b_uv,ar_span_test_2_a_xyz,ar_span_test_2_b_xyz,ar_span_test_2_dist,ar_span_test_2_gap,608039,608064,145,160,648,663,
       .0361768901348114,26.0/30,{.04317910224199295,.03347029164433479},{19.0/21,20.0/22},30}
    };
    for(size_t f=0;f<sizeof fixtures/sizeof *fixtures;f++){
        ArSpanTestFixture *v=fixtures+f;Arena_T arena=Arena_new();
        AsmRelateOpts o;AsmRelate_default_opts(&o);
        AsmChart ch[3]={{0}};double a[24],b[24];
        for(size_t k=0;k<2*v->n;k++){a[k]=v->a[k];b[k]=v->b[k];}
        double theta=0,tx=0,ty=0,rms=0;
        ar_span_test_check(!AsmRelate_rigid_fit(a,b,NULL,v->n,&theta,&tx,&ty,&rms),"captured raw fit");
        for(int pass=0;pass<2;pass++){
            ch[0].id=pass?v->new_a:v->old_a;ch[1].id=pass?v->new_b:v->old_b;
            ArSpanStats s;
            ar_span_test_check(!ar_span_statistics(arena,ch,ch+1,&o,a,b,NULL,v->n,theta,&s),"legacy captured measurement");
            ar_span_test_check(s.iso==v->legacy_iso[pass]&&s.unimodal==v->legacy_uni[pass],"legacy values byte/value compatible");
        }
        int64_t source_ids[3]={v->source_a,v->source_b,9999999};
        o.span_sampling_model=1;o.span_source_ids=source_ids;o.span_source_count=2;
        ch[0].id=0;ch[1].id=1;
        ArSpanStats baseline={0};
        for(int permutation=0;permutation<3;permutation++){
            double pa[24],pb[24];ArSpanKey keys[12];
            for(size_t k=0;k<v->n;k++){
                size_t i=permutation==0?k:(permutation==1?v->n-1-k:(k+3)%v->n);
                for(int d=0;d<2;d++){pa[2*k+d]=a[2*i+d];pb[2*k+d]=b[2*i+d];}
                keys[k]=(ArSpanKey){(int32_t)i,(int32_t)i,k};
            }
            ArSpanStats s;ar_span_test_check(!ar_span_statistics(arena,ch,ch+1,&o,pa,pb,keys,v->n,theta,&s),"complete captured measurement");
            ar_span_test_check(s.iso==v->iso&&s.unimodal==v->uni&&s.tried==v->spans&&s.checked==v->spans,"complete population agrees with independent audit");
            if(!permutation)baseline=s;
            else ar_span_test_check(ar_span_test_equal(&baseline,&s),"captured correspondence permutation invariant");
            for(size_t k=0;k<v->n;k++){
                size_t i=permutation==0?k:(permutation==1?v->n-1-k:(k+3)%v->n);
                keys[k]=(ArSpanKey){(int32_t)i,(int32_t)i,k};
            }
            ar_span_test_check(!ar_span_statistics(arena,ch+1,ch,&o,pb,pa,keys,v->n,-theta,&s)&&ar_span_test_equal(&baseline,&s),"captured swapped pair has canonical source denominator");
        }
        /* Same captured physical vertices enter both real gate call paths. */
        ch[0].nv=ch[1].nv=v->n;ch[0].xyz=(float *)v->xa;ch[1].xyz=(float *)v->xb;
        ch[0].uv=(float *)v->a;ch[1].uv=(float *)v->b;
        ch[0].area3d=ch[1].area3d=10000;
        ArCand cand[12];AsmCorr corr[12]={{0}};
        for(size_t k=0;k<v->n;k++){
            cand[k]=(ArCand){0,1,(int32_t)k,(int32_t)k,v->dist[k],v->gap[k],1};
            corr[k].va=corr[k].vb=(int32_t)k;
        }
        AsmRun run={0};run.arena=arena;run.charts=ch;run.n_charts=2;run.corr=corr;run.n_corr=v->n;
        AsmRelation rel={0};AsmRelateStats st={0};double uni=0;
        int verdict=ar_group_relation(&run,cand,v->n,NULL,&o,arena,&rel,&st,&uni);
        ar_span_test_check(verdict==(f==1?2:1)&&uni==v->uni,"captured group gate preserves ordinary thresholds");
        rel.corr_first=0;rel.corr_count=(int32_t)v->n;
        AsmRelateGate gate;
        ar_span_test_check(!AsmRelate_gate_relation(arena,&run,&rel,&o,&gate)&&gate.verdict==verdict&&gate.iso_disc==v->iso&&gate.unimodal==v->uni,"regate uses same population and verdict");
        if(f!=1){
            run.rels=&rel;run.n_rels=1;size_t corroborated=0,leaves=0;
            ar_span_test_check(ar_bridge_premium(&run,&uni,.95,0,1,arena,&corroborated,&leaves)==1&&!AsmRel_is_join(&rel),"captured lone marginal bridge remains refused");
            AsmRelation triangle[3]={rel,{0},{0}};triangle[0].flags=0;
            triangle[1].a=0;triangle[1].b=2;triangle[1].n_corr=20;
            triangle[2].a=1;triangle[2].b=2;triangle[2].n_corr=20;
            double us[3]={uni,1,1};run.rels=triangle;run.n_rels=3;run.n_charts=3;
            ar_span_test_check(ar_bridge_premium(&run,us,.95,0,1,arena,&corroborated,&leaves)==0&&AsmRel_is_join(triangle),"existing graph corroboration still preserves marginal nonbridge");
        }
        Arena_dispose(&arena);
    }
    /* Above the complete-pair budget, test nontrivial sampled spans with
     * unrelated chart padding, correspondence permutation and pair reversal. */
    {
        enum {N=40};Arena_T arena=Arena_new();AsmChart ch[10]={{0}};
        int64_t ids[10];for(int i=0;i<10;i++){ids[i]=1000+i;ch[i].id=i;}
        ids[2]=100000;ids[7]=200000;
        AsmRelateOpts o;AsmRelate_default_opts(&o);o.span_sampling_model=1;o.span_source_ids=ids;o.span_source_count=10;
        double a[2*N],b[2*N];
        for(int i=0;i<N;i++){
            double x=4*i,y=.015*i*i;
            a[2*i]=x;a[2*i+1]=y;
            b[2*i]=cos(.23)*x+sin(.23)*y+.7*sin(.6*i);
            b[2*i+1]=-sin(.23)*x+cos(.23)*y+.9*cos(.41*i);
        }
        ArSpanStats baseline={0};
        for(int p=0;p<3;p++)for(int swap=0;swap<2;swap++){
            double pa[2*N],pb[2*N];ArSpanKey keys[N];
            for(int k=0;k<N;k++){
                int i=p==0?k:(p==1?N-1-k:(k+7)%N);
                for(int d=0;d<2;d++){pa[2*k+d]=a[2*i+d];pb[2*k+d]=b[2*i+d];}
                keys[k]=(ArSpanKey){i,i,(size_t)k};
            }
            ArSpanStats s;
            ar_span_test_check(!ar_span_statistics(arena,ch+(swap?7:2),ch+(swap?2:7),&o,swap?pb:pa,swap?pa:pb,keys,N,0,&s),"large stable sample returns");
            if(!p&&!swap)baseline=s;
            ar_span_test_check(ar_span_test_equal(&baseline,&s),"large canonical sample order and pair reversal invariant");
        }
        AsmChart small[2]={{0}};small[1].id=1;int64_t two[]={100000,200000};
        o.span_source_ids=two;o.span_source_count=2;ArSpanKey keys[N];for(int k=0;k<N;k++)keys[k]=(ArSpanKey){k,k,(size_t)k};
        ArSpanStats s;
        ar_span_test_check(!ar_span_statistics(arena,small,small+1,&o,a,b,keys,N,0,&s)&&ar_span_test_equal(&baseline,&s),"unrelated compact chart padding invariant");
        ar_span_test_check(baseline.tried>8&&baseline.checked>8&&baseline.iso>0,"large nontrivial measurements exercised");
        AsmRun run={0};run.arena=arena;run.n_charts=2;run.charts=small;
        ar_span_test_check(ar_span_options_valid(arena,&run,&o),"valid identities accepted");
        o.span_source_count=1;ar_span_test_check(!ar_span_options_valid(arena,&run,&o),"identity count mismatch refused");
        o.span_source_count=2;two[1]=two[0];ar_span_test_check(!ar_span_options_valid(arena,&run,&o),"duplicate identity refused");
        two[1]=-1;ar_span_test_check(!ar_span_options_valid(arena,&run,&o),"negative identity refused");
        two[1]=200000;o.span_source_ids=NULL;ar_span_test_check(!ar_span_options_valid(arena,&run,&o),"missing identity refused");
        AsmRelateStats st;ar_span_test_check(AsmRelate_run(&run,&o,1,&st)==-1&&run.rels==NULL,"invalid identity fails before relation mutation");
        o.span_sampling_model=2;ar_span_test_check(!ar_span_options_valid(arena,&run,&o),"unknown model refused");
        o.span_sampling_model=0;ar_span_test_check(ar_span_options_valid(arena,&run,&o),"legacy mode does not require source metadata");
        Arena_dispose(&arena);
    }
    fprintf(stderr,"[stable spans] %d checks, %d failures; legacy and source_canonical_complete_small_v1 explicit\n",ar_span_test_checks,ar_span_test_failures);
    return ar_span_test_failures;
}
