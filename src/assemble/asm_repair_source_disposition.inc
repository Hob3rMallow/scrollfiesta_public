/* Original chart disposition before generated growth/fill exists.
 * Cut parents and their children are explicit; rows are not additive material counts. */
/* (2026-11-03, vesuvius-c-92) defined in asm_repair_batches.inc, included later in this translation unit: declared here so the
 * call below is not an implicit declaration (GCC 14 on the worker rejects it; MSVC warned C4013 + C4211). */
static int hbm_commit_file(FILE *fp,int okay,const char *tmp,const char *path);
static int ahb_source_disposition(const AhbState *s,const AsmRun *selected,const AsmRelation *base,const char *dir)
{
    const AsmRun *run=s->run;size_t nc=run->n_charts;Arena_T a=Arena_new();int rc=-1;
    size_t *children=ARENA_CALLOC(a,nc,sizeof *children),*cross=ARENA_CALLOC(a,nc,sizeof *cross);
    size_t *attached=ARENA_CALLOC(a,nc,sizeof *attached);char path[2048],tmp[2048];FILE *fp=NULL;
    size_t *soft=ARENA_CALLOC(a,nc,sizeof *soft),*soft_attached=ARENA_CALLOC(a,nc,sizeof *soft_attached);
    for(size_t c=0;c<nc;c++)if(run->charts[c].parent>=0 && (size_t)run->charts[c].parent<nc)
        children[run->charts[c].parent]++;
    if(snprintf(path,sizeof path,"%s/assembly_deferred_source.csv",dir)>=(int)sizeof path ||
       snprintf(tmp,sizeof tmp,"%s.tmp",path)>=(int)sizeof tmp || !(fp=fopen(tmp,"wb")))goto done;
    int ok=fputs("relation,a,b,a_root,b_root,a_selected,b_selected,source_flags,source_continuity,reason\n",fp)>=0;
    size_t pending=0;
    for(size_t i=0;i<run->n_rels;i++){
        const AsmRelation *r=base+i;
        int required=AsmField_relation_required(r) || AsmField_relation_torn(r);
        int candidate=!required && (ahb_rejoinable_layer_cut(r) || ahb_rejoinable_crosswrap(r));
        if(!required && !candidate)continue;
        if(r->a<0 || r->b<0 || (size_t)r->a>=nc || (size_t)r->b>=nc)goto done;
        size_t x=(size_t)r->a,y=(size_t)r->b;
        if(x==y)continue;
        int kept_x=AsmChart_registered(selected->charts+x),kept_y=AsmChart_registered(selected->charts+y);
        int separate=s->owner[x]!=s->owner[y] || s->owner[x]==SIZE_MAX;
        if(required){
            if(separate){cross[x]++;cross[y]++;}
            if(kept_x)attached[y]++;
            if(kept_y)attached[x]++;
        }else if(separate || !kept_x || !kept_y ||
                 (s->join_marked && s->join_marked[i] && !AsmField_relation_required(selected->rels+i))){
            /* A deferred proposal is evidence to inspect before growth, not a
             * proved tear or permission to bridge a physical layer boundary. */
            soft[x]++;soft[y]++;pending++;
            if(kept_x)soft_attached[y]++;
            if(kept_y)soft_attached[x]++;
            if(fprintf(fp,"%zu,%zu,%zu,%zu,%zu,%d,%d,%u,%u,%s\n",i,x,y,s->owner[x],s->owner[y],
                kept_x,kept_y,r->flags,r->continuity,separate?"separate_roots":
                !kept_x || !kept_y?"omitted_source":"unclosed_recovery_proposal")<0)ok=0;
        }
    }
    rc=hbm_commit_file(fp,ok,tmp,path);fp=NULL;if(rc)goto done;rc=-1;
    if(snprintf(path,sizeof path,"%s/assembly_source_disposition.csv",dir)>=(int)sizeof path ||
       snprintf(tmp,sizeof tmp,"%s.tmp",path)>=(int)sizeof tmp || !(fp=fopen(tmp,"wb")))goto done;
    ok=fputs("chart,cube,parent,source_vertices,source_faces,source_area,flags,replacement_children,assembly_root,assembly_root_area,selected,required_cross_root_edges,required_links_to_selected,deferred_soft_source_edges,deferred_soft_links_to_selected\n",fp)>=0;
    size_t missing=0,separate=0,soft_missing=0;
    for(size_t c=0;c<nc;c++){
        const AsmChart *ch=run->charts+c;size_t root=s->owner[c];int kept=AsmChart_registered(selected->charts+c);
        double area=root<s->nodes?s->node[root].area:0;
        if(fprintf(fp,"%zu,%d,%d,%zu,%zu,%.17g,%u,%zu,%zu,%.17g,%d,%zu,%zu,%zu,%zu\n",
            c,ch->cube,ch->parent,ch->nv,ch->nf,ch->area3d,ch->flags,children[c],root,area,kept,cross[c],attached[c],soft[c],soft_attached[c])<0)ok=0;
        if(!children[c]){missing+=!kept && attached[c]>0;separate+=kept && cross[c]>0;soft_missing+=!kept && soft_attached[c]>0;}
    }
    rc=hbm_commit_file(fp,ok,tmp,path);fp=NULL;
    if(!rc)fprintf(stderr,"[source disposition before growth] %zu omitted leaf charts with required links to selected material; %zu selected leaf charts with cross-root requirements; see assembly_source_disposition.csv\n",missing,separate);
    if(!rc)fprintf(stderr,"[source disposition before growth] %zu deferred soft source proposals; %zu omitted leaf charts linked to selected material by those proposals; see assembly_deferred_source.csv\n",pending,soft_missing);
done:
    if(fp)fclose(fp);Arena_dispose(&a);return rc;
}
