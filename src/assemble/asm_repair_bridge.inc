/* Admit a missing source bridge while moving one complete passing piece.
 * The bridge and piece each have a proper rigid pose. All other material
 * stays fixed, including the full immutable exterior outside the local field. */
typedef struct AbrResult {
    size_t moving_charts,moving_faces,field_faces,bridge_faces,passing_before,passing_after;
    size_t bridge_seams,bridge_passing,local_pairs,external_pairs,contact_regressions;
    double local_area,external_area,seconds;
    int kept,expired,local_checked,external_checked,exported,exterior_exported;
    size_t exterior_export_faces;
    AgpPose bridge_pose,piece_pose;
    const char *reason;
} AbrResult;

typedef struct AbrContacts {
    const AsmField *field,*reference;
    const double *before;
    const size_t *query,*original;
    size_t bridge,regressions;
    FILE *csv;
    int okay;
    uint8_t *owners;
} AbrContacts;

static void abr_contacts(void *context,size_t a,size_t b,double area)
{
    AbrContacts *s=context;size_t local_a=s->query?s->query[a]:a;
    int32_t ca=s->field->face_chart[local_a],cb=s->reference->face_chart[b];
    if(s->owners)s->owners[cb]=1;
    size_t old_a=s->original?s->original[a]:a;double old=0;
    if(old_a!=SIZE_MAX && ca!=(int32_t)s->bridge && cb!=(int32_t)s->bridge){
        old=AsmContacts_pair_faces(s->reference->contacts,s->before,old_a,b,NULL,NULL);
    }
    int regression=!(old>0) || area>old+1e-9*fmax(1,old);s->regressions+=regression;
    if(s->csv)s->okay&=fprintf(s->csv,"%s,%d,%zu,%d,%zu,%.17g,%.17g,%d\n",s->query?"exterior":"local",
        ca,local_a-s->field->face_offset[ca],cb,b-s->reference->face_offset[cb],old,area,regression)>=0;
}

static int abr_export(AsmField *f,const double *before,const char *dir)
{
    if(!dir)return 1;
    char path[2048];double *candidate=f->uv;
    snprintf(path,sizeof path,"%s/before",dir);ves_mkdir(path);f->uv=(double *)before;
    int rc=AsmField_write(f,path) || AsmField_verify(f,path);f->uv=candidate;
    if(rc)return 0;
    snprintf(path,sizeof path,"%s/candidate",dir);ves_mkdir(path);
    return !AsmField_write(f,path) && !AsmField_verify(f,path);
}

static int abr_attempt(AsmRun *run,const AsmField *parent,size_t bridge,size_t moving,
                       const AsmRepairOpts *opts,AbrResult *out,FILE *trace,FILE *contacts,const char *dir)
{
    double started=ves_clock_sec();memset(out,0,sizeof *out);out->reason="invalid_bridge";
    Arena_T arena=Arena_new();size_t nc=run->n_charts;
    if(apr_expired(opts)){out->reason="deadline";goto done;}
    if(bridge>=nc || moving>=nc || bridge==moving || AsmChart_registered(run->charts+bridge) ||
       !AsmChart_registered(run->charts+moving))goto done;
    const AsmChart *source=run->charts+bridge;out->bridge_faces=source->nf;
    if(!source->xyz || !source->uv || !source->faces || !source->boundary || !source->nv || !source->nf ||
       (source->flags&(ASM_CHART_BLOB|ASM_CHART_NONMANIFOLD|ASM_CHART_TINY)))goto done;
    for(size_t c=0;c<nc;c++)if(run->charts[c].parent==(int32_t)bridge){out->reason="replaced_parent";goto done;}
    for(size_t i=0;i<run->n_rels;i++)if(run->rels[i].a<0 || run->rels[i].b<0 ||
        (size_t)run->rels[i].a>=nc || (size_t)run->rels[i].b>=nc)goto done;
    size_t *group=ARENA_ALLOC(arena,nc*sizeof *group);
    for(size_t c=0;c<nc;c++)group[c]=c;
    for(size_t i=0;i<parent->n_seams;i++){
        AsmSeamMeasure m;AsmField_seam(parent,i,parent->uv,&m);
        if(m.pass){size_t a=apr_root(group,parent->seams[i].a),b=apr_root(group,parent->seams[i].b);group[a>b?a:b]=a<b?a:b;}
    }
    size_t root=apr_root(group,moving);
    uint8_t *piece=ARENA_CALLOC(arena,nc,1),*changed=ARENA_CALLOC(arena,nc,1),*member=ARENA_CALLOC(arena,nc,1);
    uint8_t *one=ARENA_CALLOC(arena,nc,1),*anchors=ARENA_CALLOC(arena,nc,1);
    one[bridge]=changed[bridge]=member[bridge]=1;
    for(size_t c=0;c<nc;c++)if(parent->vertex_offset[c]!=SIZE_MAX && apr_root(group,c)==root){
        piece[c]=changed[c]=member[c]=1;out->moving_charts++;out->moving_faces+=run->charts[c].nf;
    }
    if(out->moving_faces+source->nf>opts->patch_faces){out->reason="moving_resource_cap";goto done;}
    int parity=-1;size_t fixed_anchors=0,moving_anchors=0;
    for(size_t i=0;i<run->n_rels;i++){
        const AsmRelation *r=run->rels+i;
        if(changed[r->a] || changed[r->b]){
            if(AsmChart_registered(run->charts+r->a))member[r->a]=1;
            if(AsmChart_registered(run->charts+r->b))member[r->b]=1;
        }
        if(!apa_required_source(r) || (r->a!=(int32_t)bridge && r->b!=(int32_t)bridge))continue;
        size_t other=(size_t)(r->a==(int32_t)bridge?r->b:r->a);
        if(!AsmChart_registered(run->charts+other))continue;
        int p=!!(run->charts[other].flags&ASM_CHART_MIRROR)^!!(r->flags&ASM_REL_PARITY);
        if(parity>=0 && parity!=p){out->reason="contradictory_bridge_parity";goto done;}parity=p;
        if(piece[other])moving_anchors++;else{anchors[other]=1;fixed_anchors++;}
    }
    if(!fixed_anchors || !moving_anchors){out->reason="needs_separate_required_anchors";goto done;}
    for(size_t c=0;c<nc;c++)if(member[c])out->field_faces+=run->charts[c].nf;
    if(out->field_faces>opts->patch_field_faces){out->reason="halo_resource_cap";goto done;}
    AsmRun trial=*run;trial.arena=arena;trial.charts=ARENA_ALLOC(arena,nc*sizeof(AsmChart));
    memcpy(trial.charts,run->charts,nc*sizeof(AsmChart));AsmChart *ch=trial.charts+bridge;
    ch->flags&=~(ASM_CHART_EXTRAS|ASM_CHART_FLAT_FAILED|ASM_CHART_MIRROR);
    if(parity)ch->flags|=ASM_CHART_MIRROR;
    ch->placed=1;ch->placement_state=ASM_PLACE_SEAM;ch->placed_uv=NULL;
    ch->pose_theta=ch->pose_x=ch->pose_y=0;
    size_t oversize=0;AsmRepairOpts local=*opts;local.compact=1;
    if(!apa_intrinsic(&trial,one,&oversize,&local,&out->reason,NULL))goto done;
    if(apr_expired(opts)){out->reason="deadline";goto done;}
    AsmField *f=AsmField_new_local(arena,&trial,member,parent);
    if(!f){out->reason="field_failed";goto done;}
    double *before=ARENA_ALLOC(arena,2*f->nv*sizeof(double));memcpy(before,f->uv,2*f->nv*sizeof(double));
    if(!agp_fit(f,one,anchors,&out->bridge_pose)){out->reason="bridge_fit_failed";goto done;}
    agp_apply(f,one,&out->bridge_pose);
    if(!agp_fit(f,piece,one,&out->piece_pose)){out->reason="piece_fit_failed";goto done;}
    agp_apply(f,piece,&out->piece_pose);
    if(!abr_export(f,before,dir)){out->reason="export_failed";goto done;}out->exported=dir!=NULL;
    int metrics=1,fixed=1,seams=1,old_seams=1;
    for(size_t c=0;c<nc;c++)if(f->vertex_offset[c]!=SIZE_MAX){
        if(changed[c])metrics&=apa_chart_metric(f,c);
        else fixed&=memcmp(before+2*f->vertex_offset[c],f->uv+2*f->vertex_offset[c],2*run->charts[c].nv*sizeof(double))==0;
    }
    for(size_t i=0;i<f->n_seams;i++){
        const AsmFieldSeam *s=f->seams+i;if(!changed[s->a] && !changed[s->b])continue;
        AsmSeamMeasure old,next;AsmField_seam(f,i,before,&old);AsmField_seam(f,i,f->uv,&next);
        int was_present=parent->vertex_offset[s->a]!=SIZE_MAX && parent->vertex_offset[s->b]!=SIZE_MAX;
        int present=f->vertex_offset[s->a]!=SIZE_MAX && f->vertex_offset[s->b]!=SIZE_MAX;
        if(was_present){
            out->passing_before+=old.pass;out->passing_after+=next.pass;
            if(old.pass && !next.pass)old_seams=0;
            if(s->required && !old.pass && (next.invalid>old.invalid ||
                next.energy>old.energy+1e-8*fmax(1,old.energy)))old_seams=0;
        }
        if(s->required && present && (s->a==(int32_t)bridge || s->b==(int32_t)bridge)){
            out->bridge_seams++;out->bridge_passing+=next.pass;seams&=next.pass;
        }
        if(trace)fprintf(trace,"{\"relation\":%zu,\"required\":%s,\"was_present\":%s,\"initial_pass\":%s,\"final_pass\":%s,\"initial_rms\":%.17g,\"final_rms\":%.17g}\n",
            s->relation,s->required?"true":"false",was_present?"true":"false",was_present && old.pass?"true":"false",next.pass?"true":"false",
            was_present && isfinite(old.rms)?old.rms:-1,isfinite(next.rms)?next.rms:-1);
    }
    if(!metrics || !fixed){out->reason=!fixed?"fixed_context_changed":"original_metric_failed";goto done;}
    if(!seams || !old_seams){out->reason=!old_seams?"incumbent_seam_regression":"required_bridge_seam_failed";goto done;}
    if(apr_expired(opts)){out->reason="deadline";goto done;}
    if(AsmField_build_contacts(f)){out->reason="contact_tree_failed";goto done;}
    uint8_t *active=ARENA_CALLOC(arena,f->nf,1);
    size_t nf=out->moving_faces+source->nf;
    for(size_t c=0;c<nc;c++)if(changed[c])memset(active+f->face_offset[c],1,run->charts[c].nf);
    AsmContacts_active_faces(f->contacts,active);
    AbrContacts inside={f,f,before,NULL,NULL,bridge,0,contacts,1,NULL};AsmContactStats measured={0};
    if(AsmContacts_measure(f->contacts,f->uv,NULL,abr_contacts,&inside,&measured)){out->reason="local_walk_incomplete";goto done;}
    out->local_checked=1;out->local_pairs=measured.pairs;out->local_area=measured.area;
    out->contact_regressions=inside.regressions;
    if(apr_expired(opts)){out->reason="deadline";goto done;}
    size_t *query=ARENA_ALLOC(arena,nf*sizeof(size_t)),*original=ARENA_ALLOC(arena,nf*sizeof(size_t)),at=0;
    uint8_t *exclude=ARENA_CALLOC(arena,parent->nf,1);
    for(size_t c=0;c<nc;c++){
        if(member[c] && parent->face_offset[c]!=SIZE_MAX)memset(exclude+parent->face_offset[c],1,run->charts[c].nf);
        if(changed[c])for(size_t k=0;k<run->charts[c].nf;k++){
            query[at]=f->face_offset[c]+k;original[at++]=c==bridge?SIZE_MAX:parent->face_offset[c]+k;
        }
    }
    uint8_t *owners=dir?ARENA_CALLOC(arena,nc,1):NULL;
    AbrContacts outside={f,parent,parent->uv,query,original,bridge,0,contacts,1,owners};AsmContactStats exterior={0};
    if(AsmContacts_probe_mesh_prepared(parent->contacts,f->contacts,f->uv,nf,query,exclude,abr_contacts,&outside,&exterior)){
        out->reason="exterior_walk_incomplete";goto done;
    }
    out->external_checked=1;out->external_pairs=exterior.pairs;out->external_area=exterior.area;
    out->contact_regressions+=outside.regressions;
    if(!inside.okay || !outside.okay){out->reason="contact_report_failed";goto done;}
    if(dir && exterior.pairs){
        size_t faces=0;for(size_t c=0;c<nc;c++)if(owners[c])faces+=run->charts[c].nf;
        if(faces<=opts->patch_field_faces){
            AsmField *obstacles=AsmField_new_local(arena,run,owners,parent);char path[2048];
            snprintf(path,sizeof path,"%s/exterior",dir);ves_mkdir(path);
            if(!obstacles || AsmField_write(obstacles,path) || AsmField_verify(obstacles,path)){out->reason="exterior_export_failed";goto done;}
            out->exterior_exported=1;out->exterior_export_faces=faces;
        }
    }
    if(out->contact_regressions){out->reason="contact_regression";goto done;}
    if(apr_expired(opts)){out->reason="deadline";goto done;}
    /* Source aliases and their obligations acquire persistent ownership only
     * after the complete bridge certificate succeeds. */
    AsmRun staged;
    if(!api_cut_stage(run,&trial,one,&staged)){out->reason="cut_commit_source_mismatch";goto done;}
    *run=staged;
    AsmChart *kept=run->charts+bridge;const AsmChart *proposed=trial.charts+bridge;
    if(kept->uv!=proposed->uv){
        size_t bytes=2*proposed->nv*sizeof(float);float *seed=ARENA_ALLOC(run->arena,bytes);
        memcpy(seed,proposed->uv,bytes);kept->uv=seed;
    }
    kept->flags=proposed->flags;kept->placed=proposed->placed;kept->placement_state=proposed->placement_state;
    kept->pose_theta=proposed->pose_theta;kept->pose_x=proposed->pose_x;kept->pose_y=proposed->pose_y;
    run->charts[bridge].placement_parent=-1;
    run->charts[bridge].placement_support=0;run->charts[bridge].placement_rms=0;
    for(size_t i=0;i<f->n_seams;i++){
        const AsmFieldSeam *s=f->seams+i;
        if(!s->required || !s->complete || (s->a!=(int32_t)bridge && s->b!=(int32_t)bridge))continue;
        AsmSeamMeasure m;AsmField_seam(f,i,f->uv,&m);
        run->charts[bridge].placement_support+=m.observations;
        run->charts[bridge].placement_rms=fmax(run->charts[bridge].placement_rms,m.rms);
        size_t other=(size_t)(s->a==(int32_t)bridge?s->b:s->a);
        if(other!=bridge && !piece[other])run->charts[bridge].placement_parent=(int32_t)other;
    }
    for(size_t c=0;c<nc;c++)if(changed[c]){
        size_t bytes=2*run->charts[c].nv*sizeof(double);double *uv=ARENA_ALLOC(run->arena,bytes);
        memcpy(uv,f->uv+2*f->vertex_offset[c],bytes);run->charts[c].placed_uv=uv;
    }
    out->kept=1;out->reason="kept";
done:
    out->expired=apr_expired(opts);out->seconds=ves_clock_sec()-started;
    Arena_dispose(&arena);return out->kept;
}

static void abr_pose_report(FILE *fp,const AgpPose *p)
{
    fprintf(fp,"{\"origin\":[%.17g,%.17g],\"center\":[%.17g,%.17g],\"target\":[%.17g,%.17g],\"cosine\":%.17g,\"sine\":%.17g,\"rows\":%zu}",
        p->origin[0],p->origin[1],p->center[0],p->center[1],p->target[0],p->target[1],p->cosine,p->sine,p->rows);
}

int AsmRepair_bridge_case(const char *input,const char *dir,int chart,int moving,double seconds)
{
    if(!input || !dir || chart<0 || moving<0 || !(seconds>0) || !isfinite(seconds))return -1;
    double started=ves_clock_sec();Arena_T arena=Arena_new();AsmRun run={0};run.arena=arena;int rc=-1;
    FILE *trace=NULL,*contacts=NULL,*report=NULL;char path[2048];
    if(AsmStore_read_run(input,&run))goto done;
    AsmField_threads(24);AsmField *parent=AsmField_new(arena,&run);
    if(!parent || AsmContacts_refit(parent->contacts,parent->uv))goto done;
    ves_mkdir(dir);snprintf(path,sizeof path,"%s/bridge_seams.jsonl",dir);trace=fopen(path,"wb");
    snprintf(path,sizeof path,"%s/bridge_contacts.csv",dir);contacts=fopen(path,"wb");
    if(!trace || !contacts)goto done;
    if(fputs("scope,chart_a,original_face_a,chart_b,original_face_b,before_area,candidate_area,regression\n",contacts)<0)goto done;
    AsmRepairOpts opts;AsmRepair_defaults(&opts);opts.patch_faces=1000000;opts.patch_field_faces=2000000;
    opts.deadline=ves_clock_sec()+seconds;AbrResult result;
    abr_attempt(&run,parent,(size_t)chart,(size_t)moving,&opts,&result,trace,contacts,dir);
    if(fclose(trace)){trace=NULL;goto done;}trace=NULL;
    if(fclose(contacts)){contacts=NULL;goto done;}contacts=NULL;
    AsmAuditStats audit={0};
    if(result.kept){
        snprintf(path,sizeof path,"%s/proposal.asr",dir);
        if(AsmStore_write_run(path,&run) || AsmAudit_checkpoint(&run,dir,&audit))goto done;
    }
    snprintf(path,sizeof path,"%s/bridge_admission.json",dir);report=fopen(path,"wb");if(!report)goto done;
    fprintf(report,"{\"schema\":\"native-source-bridge-pose-v1\",\"diagnostic_only\":true,\"bridge\":%d,\"moving_seed\":%d,"
        "\"kept\":%s,\"reason\":\"%s\",\"moving_charts\":%zu,\"moving_faces\":%zu,\"bridge_faces\":%zu,\"field_faces\":%zu,"
        "\"passing_before\":%zu,\"passing_after\":%zu,\"bridge_seams\":%zu,\"bridge_passing\":%zu,"
        "\"local_checked\":%s,\"local_pairs\":%zu,\"local_area\":%.17g,\"external_checked\":%s,\"external_pairs\":%zu,\"external_area\":%.17g,"
        "\"contact_regressions\":%zu,\"candidate_seconds\":%.17g,\"deadline_reached\":%s,\"field_exported\":%s,\"exterior_exported\":%s,\"exterior_export_faces\":%zu,\"wall_seconds\":%.17g,"
        "\"audit_performed\":%s,\"geometry_qualified\":%s,\"bridge_pose\":",
        chart,moving,result.kept?"true":"false",result.reason,result.moving_charts,result.moving_faces,result.bridge_faces,result.field_faces,
        result.passing_before,result.passing_after,result.bridge_seams,result.bridge_passing,result.local_checked?"true":"false",result.local_pairs,result.local_area,
        result.external_checked?"true":"false",result.external_pairs,result.external_area,result.contact_regressions,result.seconds,
        result.expired?"true":"false",result.exported?"true":"false",result.exterior_exported?"true":"false",result.exterior_export_faces,
        ves_clock_sec()-started,result.kept?"true":"false",audit.geometry_qualified?"true":"false");
    abr_pose_report(report,&result.bridge_pose);fputs(",\"piece_pose\":",report);abr_pose_report(report,&result.piece_pose);fputs("}\n",report);
    int okay=!ferror(report);if(fclose(report))okay=0;report=NULL;if(okay)rc=0;
done:
    if(trace)fclose(trace);if(contacts)fclose(contacts);if(report)fclose(report);Arena_dispose(&arena);return rc;
}
