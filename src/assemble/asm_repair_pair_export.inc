/* A replayable diagnostic of the surveyed or retained full pair. All source
 * charts/relations survive; this never publishes an accepted assembly. The
 * caller's global winding receipt remains the layer authority for the case. */
static int ahb_pair_field_write(const AsmRun *source,const AhbLocal *local,const size_t *global,const char *dir)
{
    Arena_T arena=Arena_new();const AsmField *f=local->field;AsmRun saved=*source,read={0};
    char path[2048];FILE *fp=NULL;int rc=-1;
    if(local->charts!=source->n_charts || f->charts!=source->n_charts)goto done;
    if(snprintf(path,sizeof path,"%s/case.asr",dir)>=(int)sizeof path)goto done;
    fp=fopen(path,"rb");if(fp){fclose(fp);fp=NULL;goto done;}
    ves_ensure_parent_dir(path);saved.arena=arena;
    saved.charts=ARENA_ALLOC(arena,source->n_charts*sizeof *saved.charts);
    for(size_t c=0;c<source->n_charts;c++){
        if(local->global[c]!=c || f->vertex_offset[c]==SIZE_MAX)goto done;
        saved.charts[c]=local->run.charts[c];
        saved.charts[c].placed_uv=f->uv+2*f->vertex_offset[c];
        saved.charts[c].flags|=AsmMetric_connection_flags(f->connection_metric_ratio);
    }
    saved.repair_resume=NULL;saved.repair_resume_size=0;
    if(AsmStore_write_run(path,&saved))goto done;
    read.arena=arena;if(AsmStore_read_run(path,&read) || read.n_charts!=saved.n_charts ||
        read.n_rels!=saved.n_rels || read.n_corr!=saved.n_corr)goto done;
    for(size_t c=0;c<read.n_charts;c++){
        const AsmChart *a=saved.charts+c,*b=read.charts+c;
        if(a->nv!=b->nv || a->nf!=b->nf || a->flags!=b->flags || !b->placed_uv ||
           memcmp(a->xyz,b->xyz,3*a->nv*sizeof(float)) || memcmp(a->faces,b->faces,3*a->nf*sizeof(int32_t)) ||
           memcmp(a->vid,b->vid,a->nv*sizeof(int32_t)) || memcmp(a->uv,b->uv,2*a->nv*sizeof(float)) ||
           memcmp(a->placed_uv,b->placed_uv,2*a->nv*sizeof(double)))goto done;
    }
    AsmField *check=AsmField_new(arena,&read);
    if(!check || check->nv!=f->nv || check->nf!=f->nf ||
       memcmp(check->xyz,f->xyz,3*f->nv*sizeof(float)) || memcmp(check->uv,f->uv,2*f->nv*sizeof(double)) ||
       memcmp(check->faces,f->faces,3*f->nf*sizeof(int32_t)))goto done;
    for(size_t i=0;i<f->n_seams;i++){
        const AsmFieldSeam *sm=f->seams+i;size_t relation=local->relation[sm->relation],j=0;
        while(j<check->n_seams && check->seams[j].relation!=relation)j++;
        if(j==check->n_seams)goto done;
        const AsmFieldSeam *to=check->seams+j;
        if(sm->a!=to->a || sm->b!=to->b || sm->count!=to->count || sm->required!=to->required ||
           sm->complete!=to->complete || sm->parity!=to->parity || sm->source_run!=to->source_run ||
           sm->original_cut!=to->original_cut)goto done;
        for(size_t k=0;k<sm->count;k++){
            const AsmWitness *a=f->witness+sm->first+k,*b=check->witness+to->first+k;
            if(a->valid!=b->valid || a->required!=b->required || a->weight!=b->weight ||
               memcmp(a->vertex,b->vertex,sizeof a->vertex) || memcmp(a->coefficient,b->coefficient,sizeof a->coefficient))goto done;
        }
    }
    if(AsmField_write(check,dir) || AsmField_verify(check,dir))goto done;
    AsmAuditStats audit={0};if(AsmAudit_checkpoint(&read,dir,&audit))goto done;
    if(snprintf(path,sizeof path,"%s/charts.csv",dir)>=(int)sizeof path || !(fp=fopen(path,"wb")))goto done;
    int okay=fputs("local,source,placement_group,vertices,faces\n",fp)>=0;
    for(size_t c=0;c<read.n_charts;c++)if(fprintf(fp,"%zu,%zu,%d,%zu,%zu\n",c,global[c],
        source->charts[c].placement_group,read.charts[c].nv,read.charts[c].nf)<0)okay=0;
    if(fclose(fp))okay=0;fp=NULL;if(!okay)goto done;
    if(snprintf(path,sizeof path,"%s/witnesses.csv",dir)>=(int)sizeof path || !(fp=fopen(path,"wb")))goto done;
    okay=fputs("relation,chart_a,chart_b,sample,direction,valid,required,weight,uv_u,uv_v,world_z,world_y,world_x,raw_distance,max_abs_coefficient\n",fp)>=0;
    for(size_t i=0;i<check->n_seams;i++){
        const AsmFieldSeam *sm=check->seams+i;const AsmRelation *rel=read.rels+sm->relation;
        for(size_t k=0;k<sm->count;k++){
            const AsmWitness *w=check->witness+sm->first+k;double raw=NAN;
            if(rel->corr_first>=0 && k<(size_t)rel->corr_count && (size_t)rel->corr_first+k<read.n_corr){
                const AsmCorr *q=read.corr+(size_t)rel->corr_first+k;
                const AsmChart *a=read.charts+sm->a,*b=read.charts+sm->b;
                if(q->va>=0 && q->vb>=0 && (size_t)q->va<a->nv && (size_t)q->vb<b->nv){
                    raw=0;for(int d=0;d<3;d++){double dx=(double)a->xyz[3*(size_t)q->va+d]-b->xyz[3*(size_t)q->vb+d];raw+=dx*dx;}raw=sqrt(raw);
                }
            }
            for(int side=0;side<2;side++){
                double uv[2]={NAN,NAN},world[3]={NAN,NAN,NAN},largest=0;
                if(w->valid){
                    AsmField_residual(w,side,check->uv,uv);
                    size_t origin=(size_t)w->vertex[side][3];
                    for(int d=0;d<3;d++){
                        world[d]=0;for(int q=0;q<4;q++)world[d]+=w->coefficient[side][q]*
                            ((double)check->xyz[3*(size_t)w->vertex[side][q]+d]-check->xyz[3*origin+d]);
                    }
                    for(int q=0;q<4;q++)largest=fmax(largest,fabs(w->coefficient[side][q]));
                }
                if(fprintf(fp,"%zu,%zu,%zu,%zu,%d,%d,%d,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n",
                    sm->relation,global[sm->a],global[sm->b],k,side,w->valid,w->required,w->weight,
                    uv[0],uv[1],world[0],world[1],world[2],raw,largest)<0)okay=0;
            }
        }
    }
    if(fclose(fp))okay=0;fp=NULL;if(!okay)goto done;
    if(snprintf(path,sizeof path,"%s/export.json",dir)>=(int)sizeof path || !(fp=fopen(path,"wb")))goto done;
    okay=fprintf(fp,"{\"schema\":\"assembly-pair-export-v1\",\"charts\":%zu,\"vertices\":%zu,\"faces\":%zu,"
        "\"source_and_uv_readback_exact\":true,\"represented_witness_readback_exact\":true,"
        "\"full_global_layer_context_required\":true,\"published\":false}\n",read.n_charts,check->nv,check->nf)>=0;
    if(fclose(fp))okay=0;fp=NULL;if(okay)rc=0;
done:
    if(fp)fclose(fp);Arena_dispose(&arena);return rc;
}

static int ahb_pair_export(const AhbState *s,const AhbPlan *p,const AhbFix *fix,const size_t *global,
                           const char *base,unsigned long long left,unsigned long long right,const char *stage)
{
    Arena_T arena=Arena_new();size_t nc=s->run->n_charts;int rc=-1;AhbLocal local={0};char dir[2048];
    size_t *all=ARENA_ALLOC(arena,nc*sizeof *all),*map=ARENA_ALLOC(arena,nc*sizeof *map);
    double **override=ARENA_CALLOC(arena,nc,sizeof *override);
    for(size_t c=0;c<nc;c++){all[c]=c;map[c]=SIZE_MAX;}
    if(fix){
        if(!fix->computed || fix->U.charts!=nc)goto done;
        for(size_t k=0;k<fix->U.charts;k++)override[fix->U.chart[k]]=fix->uv[k];
    }
    if(snprintf(dir,sizeof dir,"%s/%llu_%llu/%s",base,left,right,stage)>=(int)sizeof dir ||
       ahb_local_build(arena,s,all,nc,p->core,&p->motion,override,map,1,1,&local))goto done;
    rc=ahb_pair_field_write(s->run,&local,global,dir);
    if(!rc)fprintf(stderr,"[pair export] %llu + %llu %s: %zu charts, %zu original faces; exact readback\n",
        left,right,stage,nc,local.field->nf);
done:
    Arena_dispose(&arena);return rc;
}
