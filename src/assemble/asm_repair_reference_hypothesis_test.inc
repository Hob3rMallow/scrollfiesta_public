/* Two individually valid intrinsic maps meet with a bent/sheared junction.
 * A rigid fit cannot close the original boundary within the seam tolerance.
 * The joined field must deform before it can be accepted. */
static int hbs_hypothesis_bend_selftest(void)
{
    Arena_T arena=Arena_new(),scratch=Arena_new();AsmRun run={0};run.arena=arena;AhbState s={0};int bad=1;
    ahb_test_chart(arena,&run,0,0,0,400);ahb_test_chart(arena,&run,20,0,0,400);
    ahb_test_relation(&run,0,1,0,0,0,0);apr_test_scale(&run,32);
    AsmChart *ch=run.charts+1;
    for(size_t v=0;v<ch->nv;v++){
        double u=ch->uv[2*v],y=ch->uv[2*v+1];
        ch->uv[2*v]=(float)(u+.24*(y-320)*(1-u/640));
    }
    run.rels[0].flags|=ASM_REL_CROSSWRAP;run.rels[0].continuity=ASM_CONT_SOURCE;
    float *source[2];
    for(size_t c=0;c<2;c++){
        source[c]=ARENA_ALLOC(arena,3*run.charts[c].nv*sizeof **source);
        memcpy(source[c],run.charts[c].xyz,3*run.charts[c].nv*sizeof **source);
    }
    if(ahb_init(&s,&run,arena) || ahb_test_leaves(&s,scratch))goto done;
    s.winding=ahb_test_winding(arena,&run,0,1,(float)(2*3.141592653589793));
    AsmWindingChartSpan spans[2]={{0}};HbsRow row={0};
    if(hbs_hypothesis(&s,0,1,spans,30,1,&row)!=1 || !row.accepted || !row.levels ||
       !row.conflicts_before || row.conflicts_after || s.roots!=1 || row.removed ||
       row.output_end-row.output_first!=1 || hbs_check(&s,(size_t[]){0,1},2,spans,scratch))goto done;
    for(size_t c=0;c<2;c++)if(memcmp(source[c],run.charts[c].xyz,3*run.charts[c].nv*sizeof **source))goto done;
    bad=0;
done:
    fprintf(stderr,"  bent source junction: initially distorted join relaxes with SLIM before full certification: %s\n",bad?"FAIL":"passed");
    Arena_dispose(&scratch);Arena_dispose(&arena);return bad;
}

static int hbs_hypothesis_selftest(void)
{
    int failures=0;
    for(int mode=0;mode<3;mode++){
        Arena_T arena=Arena_new(),scratch=Arena_new();AsmRun run={0};run.arena=arena;AhbState s={0};int bad=1;
        ahb_test_chart(arena,&run,0,0,0,400);ahb_test_chart(arena,&run,20,0,0,400);
        ahb_test_relation(&run,0,1,0,0,0,0);
        AsmRelation *rel=run.rels;rel->flags|=ASM_REL_CROSSWRAP|ASM_REL_WEAK;
        rel->continuity=ASM_CONT_SOURCE;
        if(ahb_init(&s,&run,arena) || ahb_test_leaves(&s,scratch))goto done;
        s.winding=ahb_test_winding(arena,&run,0,1,mode==1?0:(float)(2*3.141592653589793));
        /* Protected or unsupported links are never reopened. */
        if(!hbs_hypothesis_relation(&s,rel,0,1))goto done;
        uint32_t flags[]={ASM_REL_TORN,ASM_REL_CONTACT,ASM_REL_DROPPED,ASM_REL_LAYER_CUT,ASM_REL_RECON_GATED};
        for(size_t k=0;k<sizeof flags/sizeof *flags;k++){
            AsmRelation protected_rel=*rel;protected_rel.flags|=flags[k];
            if(hbs_hypothesis_relation(&s,&protected_rel,0,1))goto done;
        }
        AsmRelation unsupported=*rel;unsupported.continuity=0;
        if(hbs_hypothesis_relation(&s,&unsupported,0,1) || hbs_hypothesis_relation(&s,rel,1,2))goto done;
        unsupported=*rel;unsupported.corr_count=0;if(hbs_hypothesis_relation(&s,&unsupported,0,1))goto done;
        unsupported=*rel;unsupported.a=-1;if(hbs_hypothesis_relation(&s,&unsupported,0,1))goto done;
        size_t owner[2]={s.owner[0],s.owner[1]},nodes=s.nodes,roots=s.roots;
        AsmRelation original=*rel;double *uv[2];float *xyz[2],*raw_uv[2];
        for(size_t c=0;c<2;c++){
            AsmChart *ch=run.charts+c;
            uv[c]=ARENA_ALLOC(arena,2*ch->nv*sizeof **uv);memcpy(uv[c],ch->placed_uv,2*ch->nv*sizeof **uv);
            xyz[c]=ARENA_ALLOC(arena,3*ch->nv*sizeof **xyz);memcpy(xyz[c],ch->xyz,3*ch->nv*sizeof **xyz);
            raw_uv[c]=ARENA_ALLOC(arena,2*ch->nv*sizeof **raw_uv);memcpy(raw_uv[c],ch->uv,2*ch->nv*sizeof **raw_uv);
        }
        size_t *index=s.rel_first,*list=s.rel_list;AsmWindingChartSpan spans[2]={{0}};HbsRow row={0};
        int rc=hbs_hypothesis(&s,0,1,spans,mode==2?-1:15,1,&row);
        if(mode==0){
            if(rc!=1 || !row.accepted || row.hypothesis_seams!=1 || row.hypothesis_rolled_back ||
               s.roots!=1 || row.removed || row.output_end-row.output_first!=1 ||
               !(rel->continuity&ASM_CONT_REQUIRED) || rel->flags!=original.flags ||
               hbs_check(&s,(size_t[]){0,1},2,spans,scratch))goto done;
        }else{
            if(rc!=0 || row.accepted || row.hypothesis_seams!=1 || !row.hypothesis_rolled_back ||
               s.nodes!=nodes || s.roots!=roots || memcmp(owner,s.owner,sizeof owner) ||
               memcmp(rel,&original,sizeof original) || s.rel_first!=index || s.rel_list!=list)goto done;
            for(size_t c=0;c<2;c++)if(memcmp(uv[c],run.charts[c].placed_uv,2*run.charts[c].nv*sizeof **uv))goto done;
        }
        for(size_t c=0;c<2;c++)if(memcmp(xyz[c],run.charts[c].xyz,3*run.charts[c].nv*sizeof **xyz) ||
            memcmp(raw_uv[c],run.charts[c].uv,2*run.charts[c].nv*sizeof **raw_uv))goto done;
        bad=0;
done:
        failures+=bad;Arena_dispose(&scratch);Arena_dispose(&arena);
    }
    fprintf(stderr,"  source hypothesis transaction: complete join, protected vetoes, layer refusal and atomic rollback: %s (%d failures)\n",
        failures?"FAIL":"passed",failures);
    return failures+hbs_hypothesis_bend_selftest();
}
