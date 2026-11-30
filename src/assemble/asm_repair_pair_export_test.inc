static int ahb_pair_export_selftest(void)
{
    Arena_T arena=Arena_new();AsmRun run={0};AhbState state={0};AhbPlan plan={0};int failed=0;
    char dir[2048];size_t global[9];
    if(ves_selftest_dir(dir,sizeof dir,"assembly_pair_export")){Arena_dispose(&arena);return 1;}
    if(arl_fixture(arena,&run)){failed=1;goto done;}
    for(size_t c=0;c<run.n_charts;c++){
        AsmChart *ch=run.charts+c;global[c]=100+c;
        ch->placed=1;ch->placement_state=ASM_PLACE_ROOT;ch->placement_group=(int32_t)(c/3);
        double *uv=ARENA_ALLOC(arena,2*ch->nv*sizeof(double));
        for(size_t v=0;v<ch->nv;v++)AsmChart_point(ch,v,uv+2*v);
        ch->placed_uv=uv;
    }
    /* An optional relation survives in the saved source even though the
     * hierarchy's local field contains only its required relations. */
    run.rels[0].continuity&=~(uint32_t)ASM_CONT_REQUIRED;
    if(ahb_init(&state,&run,arena)){failed=1;goto done;}
    for(size_t c=0;c<run.n_charts;c++)ahb_leaf_register(&state,c,run.charts[c].placed_uv);
    plan.core=8;plan.motion.rigid=1;plan.motion.pose.cosine=1;plan.motion.pose.target[0]=3;
    double *original=run.charts[8].placed_uv;float source_xyz=run.charts[8].xyz[0];
    if(ahb_pair_export(&state,&plan,NULL,global,dir,10,20,"rigid"))failed++;
    if(run.charts[8].placed_uv!=original || run.charts[8].xyz[0]!=source_xyz ||
       (run.rels[0].continuity&ASM_CONT_REQUIRED))failed++;
    /* Replays may not overwrite an earlier case. */
    if(!ahb_pair_export(&state,&plan,NULL,global,dir,10,20,"rigid"))failed++;
done:
    fprintf(stderr,"  pair export source, optional relations, witness/UV readback and overwrite guard: %s\n",failed?"FAIL":"ok");
    if(!failed)ves_selftest_clean(dir);Arena_dispose(&arena);return failed;
}
