/* Read-only comparison of the seam gate's two rotation reference frames.
 * Raw boundary rotations are currently compared with the transported fit.
 * Repeating the same native gate without transport changes only that reference
 * angle, not the boundary observations, RNG, noise allowance or raw fit error.
 * This diagnostic never changes a relation, obligation, owner or geometry. */
int AsmRepair_reference_gate_review_case(const char *dir,const char *chain,const char *output)
{
    Arena_T arena=Arena_new(),aux=Arena_new(),field=Arena_new(),scratch=Arena_new();
    AsmRun run={0};AhbState state={0};HbmResume resume={0};HbrReader reader={0};
    char parent[65],path[2048],temp[2048],report[2048];FILE *fp=NULL;int rc=-1;
    size_t examined=0,untestable=0,cleared=0,new_veto=0;double started=ves_clock_sec();
    if(hbm_path(report,output,"gate-review.json"))goto done;
    fp=fopen(report,"rb");if(fp){fclose(fp);fp=NULL;goto done;}
    if(hbr_restore(dir,chain,arena,aux,&run,&state,&resume,&reader,parent) ||
       hbr_cache_init(&reader,256*1048576))goto done;
    ves_mkdir(output);
    if(hbm_path(path,output,"gate-frames.csv") || snprintf(temp,sizeof temp,"%s.tmp",path)>=(int)sizeof temp)goto done;
    fp=fopen(temp,"wb");if(!fp)goto done;
    fputs("relation,a,b,owner_a,owner_b,flags,correspondences,testable,old_verdict,old_crosswrap,old_unimodal,raw_reference_verdict,raw_reference_crosswrap,raw_reference_unimodal,checked,raw_rms,iso_disc,seam_length,transported\n",fp);
    AsmRelateOpts opts;AsmRelate_default_opts(&opts);
    for(size_t i=0;i<run.n_rels;i++){
        const AsmRelation *r=run.rels+i;
        if(r->a<0 || r->b<0 || (size_t)r->a>=run.n_charts || (size_t)r->b>=run.n_charts)goto done;
        size_t a=state.owner[r->a],b=state.owner[r->b];
        if(a==SIZE_MAX || b==SIZE_MAX || a==b || r->corr_count<=0)continue;
        AsmChart charts[2];AsmRun local=run;AsmRelation relation=*r;AsmRelateGate old={0},raw={0};int valid=0;
        if(hbr_read_chart(&reader,(size_t)r->a,field,charts) ||
           hbr_read_chart(&reader,(size_t)r->b,field,charts+1))goto done;
        local.charts=charts;local.n_charts=2;relation.a=0;relation.b=1;
        int first=AsmRelate_gate_relation(scratch,&local,&relation,&opts,&old);
        if(!first){
            size_t n=(size_t)r->corr_count;
            AsmCorr *corr=ARENA_ALLOC(field,n*sizeof *corr);
            memcpy(corr,run.corr+r->corr_first,n*sizeof *corr);
            for(size_t k=0;k<n;k++)corr[k].valid=0;
            local.corr=corr;local.n_corr=n;relation.corr_first=0;
            if(AsmRelate_gate_relation(scratch,&local,&relation,&opts,&raw))goto done;
            if(old.n!=raw.n || old.uni_checked!=raw.uni_checked || old.iso_tried!=raw.iso_tried ||
               old.raw_rms!=raw.raw_rms || old.iso_disc!=raw.iso_disc || old.seam_len!=raw.seam_len)goto done;
            valid=1;cleared+=(size_t)(old.crosswrap && !raw.crosswrap);
            new_veto+=(size_t)(!old.crosswrap && raw.crosswrap);
        }else untestable++;
        fprintf(fp,"%zu,%d,%d,%zu,%zu,%u,%d,%d,%d,%d,%.17g,%d,%d,%.17g,%zu,%.17g,%.17g,%.17g,%d\n",
            i,r->a,r->b,a,b,r->flags,r->corr_count,valid,old.verdict,old.crosswrap,old.unimodal,
            raw.verdict,raw.crosswrap,raw.unimodal,old.uni_checked,old.raw_rms,old.iso_disc,old.seam_len,old.transported);
        examined++;Arena_free(scratch);Arena_free(field);
        if(examined%1000==0)fprintf(stderr,"[orch] status Seam reference review: %zu interfaces, %zu cleared, %zu newly vetoed\n",examined,cleared,new_veto);
    }
    if(reader.failed || hbm_commit_file(fp,!ferror(fp),temp,path)){fp=NULL;goto done;}fp=NULL;
    if(snprintf(temp,sizeof temp,"%s.tmp",report)>=(int)sizeof temp)goto done;
    fp=fopen(temp,"wb");if(!fp)goto done;
    fprintf(fp,"{\"schema\":\"native-seam-reference-review-v1\",\"checkpoint_sha256\":\"%s\","
        "\"interfaces\":%zu,\"untestable\":%zu,\"crosswrap_cleared\":%zu,\"crosswrap_added\":%zu,"
        "\"charts_read\":%zu,\"seconds\":%.17g,\"geometry_changed\":false,\"admission_changed\":false,"
        "\"scope\":\"All supported frontier relations; identical raw observations, RMS, isometry, seam length, RNG and thresholds, two rotation reference frames. No recovery authorized by this diagnostic alone.\"}\n",
        parent,examined,untestable,cleared,new_veto,reader.reads,ves_clock_sec()-started);
    rc=hbm_commit_file(fp,!ferror(fp),temp,report);fp=NULL;
done:
    if(fp)fclose(fp);hbr_cache_dispose(&reader);Arena_dispose(&scratch);Arena_dispose(&field);
    Arena_dispose(&aux);Arena_dispose(&arena);return rc;
}
