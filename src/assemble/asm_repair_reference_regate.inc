/* Re-evaluate legacy frontier flags after correcting the raw rotation frame.
 * This writes a private metadata checkpoint, never a merged mesh. Recorded
 * tears, contact, layer cuts and withdrawn source hypotheses stay excluded.
 * Newly eligible seams still need the complete recovery transaction. */
static int hbg_update(AsmRelation *r,const AsmRelateGate *g)
{
    if(r->flags&(ASM_REL_TORN|ASM_REL_CONTACT|ASM_REL_LAYER_CUT|ASM_REL_DROPPED))return 0;
    if(g->crosswrap){
        int changed=!(r->flags&ASM_REL_CROSSWRAP) || (r->continuity&ASM_CONT_REQUIRED);
        r->flags|=ASM_REL_CROSSWRAP|ASM_REL_WEAK;r->continuity&=~ASM_CONT_REQUIRED;
        return changed?-1:0;
    }
    if((r->flags&ASM_REL_CROSSWRAP) && (r->continuity&ASM_CONT_SOURCE) &&
       !(r->flags&ASM_REL_RECON_GATED) && g->verdict==1 && g->uni_checked>=8 &&
       g->unimodal>=0.8 && isfinite(r->normal_gap) && r->normal_gap<=ASM_TANGENCY_MAX_VOX){
        r->flags&=~(ASM_REL_CROSSWRAP|ASM_REL_WEAK);
        r->continuity|=ASM_CONT_REQUIRED;return 1;
    }
    return 0;
}

static void hbg_ownership_hash(const AhbState *s,const HbrReader *reader,char digest[65])
{
    VesSha256 sha;VesSha256_init(&sha);
    VesSha256_update(&sha,s->owner,s->run->n_charts*sizeof *s->owner);
    VesSha256_update(&sha,s->next,s->run->n_charts*sizeof *s->next);
    VesSha256_update(&sha,s->node,s->nodes*sizeof *s->node);
    VesSha256_update(&sha,s->run->charts,s->run->n_charts*sizeof *s->run->charts);
    VesSha256_update(&sha,reader->patch,s->run->n_charts*sizeof *reader->patch);
    VesSha256_hex(&sha,digest);
}

static int hbg_regate_case(const char *dir,const char *chain,const char *roots,const char *output)
{
    Arena_T arena=Arena_new(),aux=Arena_new(),field=Arena_new(),scratch=Arena_new();
    AsmRun run={0};AhbState state={0};HbmResume resume={0};HbrReader reader={0};
    char parent[65],before[65],after[65],digest[65],csv[2048],temp[2048],report[2048],delta[2048],path[2048];
    FILE *fp=NULL;int rc=-1;size_t examined=0,opened=0,closed=0,selected_count=0;double started=ves_clock_sec();
    if(hbm_path(report,output,"regate.json") || hbm_path(delta,output,"regate.ahbr"))goto done;
    fp=fopen(report,"rb");if(fp){fclose(fp);fp=NULL;goto done;}
    fp=fopen(delta,"rb");if(fp){fclose(fp);fp=NULL;goto done;}
    if(hbr_restore(dir,chain,arena,aux,&run,&state,&resume,&reader,parent) ||
       hbr_cache_init(&reader,256*1048576))goto done;
    uint8_t *selected=NULL;
    if(roots){
        selected=ARENA_CALLOC(arena,state.nodes,1);char line[128];
        fp=fopen(roots,"rb");if(!fp)goto done;
        while(fgets(line,sizeof line,fp)){
            if(!strcmp(line,"root\n") || !strcmp(line,"root\r\n") || strspn(line," \t\r\n")==strlen(line))continue;
            unsigned long long id;char extra;
            if(sscanf(line,"%llu %c",&id,&extra)!=1 || id>=state.nodes || !ahb_active(&state,(size_t)id) || selected[id])goto done;
            selected[id]=1;selected_count++;
        }
        if(ferror(fp) || !selected_count)goto done;
        if(fclose(fp)){fp=NULL;goto done;}fp=NULL;
    }
    hbg_ownership_hash(&state,&reader,before);ves_mkdir(output);
    if(hbm_path(csv,output,"regate.csv") || snprintf(temp,sizeof temp,"%s.tmp",csv)>=(int)sizeof temp)goto done;
    fp=fopen(temp,"wb");if(!fp)goto done;
    fputs("relation,a,b,owner_a,owner_b,flags_before,flags_after,continuity_before,continuity_after,verdict,crosswrap,unimodal,raw_rms,iso_disc,action\n",fp);
    AsmRelateOpts opts;AsmRelate_default_opts(&opts);
    for(size_t i=0;i<run.n_rels;i++){
        AsmRelation *r=run.rels+i;
        if(r->a<0 || r->b<0 || (size_t)r->a>=run.n_charts || (size_t)r->b>=run.n_charts)goto done;
        size_t a=state.owner[r->a],b=state.owner[r->b];
        if(a==SIZE_MAX || b==SIZE_MAX || a==b || r->corr_count<=0)continue;
        if(selected && !selected[a] && !selected[b])continue;
        AsmChart charts[2];AsmRun local=run;AsmRelation relation=*r;AsmRelateGate gate={0};
        if(hbr_read_chart(&reader,(size_t)r->a,field,charts) ||
           hbr_read_chart(&reader,(size_t)r->b,field,charts+1))goto done;
        local.charts=charts;local.n_charts=2;relation.a=0;relation.b=1;
        if(AsmRelate_gate_relation(scratch,&local,&relation,&opts,&gate))goto done;
        uint32_t flags=r->flags,continuity=r->continuity;int action=hbg_update(r,&gate);
        opened+=(size_t)(action>0);closed+=(size_t)(action<0);
        if(action>0 && !AsmField_relation_required(r))goto done;
        fprintf(fp,"%zu,%d,%d,%zu,%zu,%u,%u,%u,%u,%d,%d,%.17g,%.17g,%.17g,%s\n",
            i,r->a,r->b,a,b,flags,r->flags,continuity,r->continuity,gate.verdict,gate.crosswrap,
            gate.unimodal,gate.raw_rms,gate.iso_disc,action>0?"eligible_for_geometry_review":action<0?"vetoed":"unchanged");
        examined++;Arena_free(scratch);Arena_free(field);
    }
    hbg_ownership_hash(&state,&reader,after);
    if(reader.failed || strcmp(before,after) || hbm_commit_file(fp,!ferror(fp),temp,csv)){fp=NULL;goto done;}fp=NULL;
    double elapsed=ves_clock_sec()-started;
    resume.h.step_work=resume.h.step_wall=elapsed;resume.h.step_seconds=elapsed;
    resume.h.step_plans=0;resume.h.step_workers=1;resume.h.step_waves=0;
    if(hbr_delta_write(delta,&state,&reader,&resume,parent) || hbm_tail(delta,digest) ||
       hbm_step_receipt(delta,&state,&resume,elapsed,elapsed) || hbm_path(path,output,"chain.txt"))goto done;
    FILE *input=fopen(chain,"rb"),*out=fopen(path,"wb");int okay=input && out;
    if(okay){int ch;while((ch=fgetc(input))!=EOF)if(fputc(ch,out)==EOF){okay=0;break;}
        if(ferror(input) || fprintf(out,"\n%s\n",delta)<0)okay=0;}
    if(input && fclose(input))okay=0;if(out && fclose(out))okay=0;if(!okay)goto done;
    if(snprintf(temp,sizeof temp,"%s.tmp",report)>=(int)sizeof temp)goto done;
    fp=fopen(temp,"wb");if(!fp)goto done;
    fprintf(fp,"{\"schema\":\"raw-boundary-regate-v1\",\"parent_sha256\":\"%s\",\"delta_sha256\":\"%s\","
        "\"examined\":%zu,\"eligible_for_geometry_review\":%zu,\"vetoed\":%zu,\"selected_roots\":%zu,\"geometry_changed\":false,"
        "\"ownership_unchanged\":true,\"seconds\":%.17g,\"published\":false,"
        "\"scope\":\"Raw seam quality only; all source, layer, metric, overlap and contact checks remain required before any join.\"}\n",
        parent,digest,examined,opened,closed,selected_count,elapsed);
    rc=hbm_commit_file(fp,!ferror(fp),temp,report);fp=NULL;
done:
    if(fp)fclose(fp);hbr_cache_dispose(&reader);Arena_dispose(&scratch);Arena_dispose(&field);
    Arena_dispose(&aux);Arena_dispose(&arena);return rc;
}

int AsmRepair_reference_regate_case(const char *dir,const char *chain,const char *output)
{return hbg_regate_case(dir,chain,NULL,output);}

int AsmRepair_reference_regate_roots_case(const char *dir,const char *chain,const char *roots,const char *output)
{return hbg_regate_case(dir,chain,roots,output);}

static int hbg_policy_selftest(void)
{
    AsmRelateGate gate={0};gate.verdict=1;gate.uni_checked=100;gate.unimodal=1;
    AsmRelation original={0};original.flags=ASM_REL_CROSSWRAP|ASM_REL_WEAK;original.continuity=ASM_CONT_SOURCE;
    AsmRelation relation=original;
    if(hbg_update(&relation,&gate)!=1 || (relation.flags&ASM_REL_CROSSWRAP) || !(relation.continuity&ASM_CONT_REQUIRED))return -1;
    const uint32_t protected_flags[]={ASM_REL_TORN,ASM_REL_CONTACT,ASM_REL_LAYER_CUT,ASM_REL_DROPPED,ASM_REL_RECON_GATED};
    for(size_t k=0;k<sizeof protected_flags/sizeof *protected_flags;k++){
        relation=original;relation.flags|=protected_flags[k];AsmRelation saved=relation;
        if(hbg_update(&relation,&gate) || memcmp(&relation,&saved,sizeof saved))return -1;
    }
    relation=original;relation.continuity=0;if(hbg_update(&relation,&gate))return -1;
    relation=original;gate.verdict=2;if(hbg_update(&relation,&gate))return -1;
    relation=original;relation.flags=0;relation.continuity|=ASM_CONT_REQUIRED;gate.crosswrap=1;
    if(hbg_update(&relation,&gate)!=-1 || !(relation.flags&ASM_REL_CROSSWRAP) || (relation.continuity&ASM_CONT_REQUIRED))return -1;
    return 0;
}
