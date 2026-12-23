/* The ribbon's display cutoff must not erase a source fragment before the
 * join-first pass. Shared by the ordinary ribbon and the grow-join engine. */
static int asv_small_piece_selftest(void)
{
    char dir[1024],path[1200],report[4096]={0};int fail=0;
    if(ves_selftest_dir(dir,sizeof dir,"ribbon_small_pieces"))return 1;
    Arena_T arena=Arena_new();AsmRun run={0};run.arena=arena;
    float xyz[]={0,0,0,1,0,0,0,1,0},uv[]={0,0,1,0,0,1};int32_t faces[]={0,1,2};
    AsmChart ch={0};ch.id=0;ch.cube=-1;ch.nv=3;ch.nf=1;ch.xyz=xyz;ch.uv=uv;ch.faces=faces;
    ch.placed=1;ch.placement_state=ASM_PLACE_ROOT;ch.area3d=.5;
    uint8_t resume[]={1,2,3};run.repair_resume=resume;run.repair_resume_size=sizeof resume;
    run.charts=&ch;run.n_charts=1;AsmRun saved_run=run;AsmChart saved_ch=ch;
    fail|=asv_min_piece(&run,40000,dir)!=0 || memcmp(&saved_run,&run,sizeof run) || memcmp(&saved_ch,&ch,sizeof ch);
    snprintf(path,sizeof path,"%s/min_piece.json",dir);FILE *fp=fopen(path,"rb");
    if(!fp)fail=1;
    else{
        size_t n=fread(report,1,sizeof report-1,fp);report[n]=0;fclose(fp);
        fail|=!strstr(report,"\"selection_applied\":false") || !strstr(report,"\"kept\":1,\"dropped\":0") ||
            !strstr(report,"\"below_display_minimum_pieces\":1") || !strstr(report,"\"kept_area\":0.5");
    }
    fprintf(stderr,"  ribbon cutoff preserves source and resume state, reports inventory: %s\n",fail?"FAIL":"ok");
    Arena_dispose(&arena);
#ifdef ASM_GROWJOIN_ROUNDS
    /* Large 60x60 sheet and small 40x40 fragment meet along x=60. The
     * fragment is below the 2,000-voxel display cutoff. The parallel-layer
     * control is only 3 vox away: within contact range, outside the tangent
     * plane. Pass 2 reproduces the old destructive filtering as a control. */
    for(int pass=0;pass<3;pass++){
        arena=Arena_new();AsmChart charts[2];AsmRun g={0};g.arena=arena;g.charts=charts;g.n_charts=2;
        agj_test_grid(arena,charts,61,20,0,0,0,1,1,0,0);
        agj_test_grid(arena,charts+1,41,pass==1?23:20,10,60,0,1,1,200,100);
        for(int c=0;c<2;c++){
            AsmChart *s=charts+c;int K=c?41:61;s->id=c;s->cube=-1;s->area3d=(double)((K-1)*(K-1));
            s->boundary=ARENA_CALLOC(arena,s->nv,1);s->nrm=ARENA_CALLOC(arena,3*s->nv,sizeof *s->nrm);
            for(int j=0;j<K;j++)for(int i=0;i<K;i++){
                size_t v=(size_t)(j*K+i);s->boundary[v]=!i || !j || i==K-1 || j==K-1;s->nrm[3*v]=1;
            }
        }
        int bad=asv_min_piece(&g,2000,dir)!=0;
        if(pass==2){AhbMinPiece st;bad|=ahb_min_piece(arena,&g,2000,NULL,&st)!=0 || st.dropped!=1;}
        int32_t piece_of[2]={0,AsmChart_registered(charts+1)?1:-1};size_t group[2]={0,1};
        AgjMotion motion[2]={agj_identity(),agj_identity()};uint32_t gver[2]={0,0};
        ApgHash hash={0};ApgFronts fr={0};AgjStats js={0};AgjMemo memo={0};size_t nv=0,nh=0;
        bad|=agj_hash_build(&g,piece_of,group,2,&hash,1)!=0;
        if(!bad)bad|=agj_boundary_fronts(&g,piece_of,group,2,&hash,&fr,&nv,&nh,NULL)!=0;   /* (fill fork) gactive NULL = every group active */
        if(!bad && fr.n)bad|=agj_join_round(arena,&g,piece_of,2,2,group,motion,&fr,0,NULL,&js,&memo,gver,&hash,NULL,NULL)!=0;   /* no target/evidence */
        if(pass==0)bad|=!nh || js.joined!=1 || group[0]!=group[1];
        else bad|=nh!=0 || js.joined!=0 || group[0]==group[1];
        fprintf(stderr,"  ribbon small-piece %s: %zu fronts, %zu joins: %s\n",
            pass==0?"same sheet attaches":pass==1?"nearby wrap stays separate":"old filter loses attachment",nh,js.joined,bad?"FAIL":"ok");
        fail|=bad;free(memo.row);apg_fronts_free(&fr);apg_hash_free(&hash);Arena_dispose(&arena);
    }
#endif
    if(!fail)ves_selftest_clean(dir);
    return fail;
}
