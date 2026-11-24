/* Read-only comparison of the winding certificate before and after each
 * retained merge. Geometry is never loaded or altered. A historical linked
 * list can have changed after ejection; report that explicitly instead of
 * pretending it reconstructs the old admission. */
static int hbw_members(const AhbState *s,size_t n,size_t *chart,uint8_t *seen)
{
    size_t nc=s->run->n_charts;
    if(n>=s->nodes || !s->node[n].charts || s->node[n].charts>nc)return -1;
    memset(seen,0,nc);size_t c=s->node[n].head;
    for(size_t k=0;k<s->node[n].charts;k++){
        if(c>=nc || seen[c])return -1;
        seen[c]=1;chart[k]=c;
        if(k+1==s->node[n].charts){if(c!=s->node[n].tail)return -1;}
        else if(c==s->node[n].tail)return -1;
        c=s->next[c];
    }
    qsort(chart,s->node[n].charts,sizeof *chart,ahb_index_order);return 0;
}

static void hbw_verdict(FILE *fp,const AsmWindingVerdict *v)
{
    fprintf(fp,"{\"tested\":%zu,\"fused\":%zu,\"duplicates\":%zu,\"folds\":%zu,"
        "\"cancelled_folds\":%zu,\"turns\":%zu,\"cycles\":%zu,\"unreached\":%zu,"
        "\"first_a\":%d,\"first_b\":%d,\"first_turn\":%.17g}",v->tested,v->fused,v->double_surface,
        v->folds,v->cancelled_folds,v->turns,v->cycles,v->unreached,v->fused_a,v->fused_b,v->fused_turn);
}

static void hbw_number(FILE *fp,double value)
{
    if(isfinite(value))fprintf(fp,"%.17g",value);else fputs("null",fp);
}

static int hbw_trace(Arena_T arena,const AhbState *s,size_t selected,const char *key,FILE *fp)
{
    if(!s->winding || !ahb_active(s,selected) || !fp)return -1;
    Arena_Mark mark=Arena_save(arena);Arena_T eval=Arena_new();int rc=-1;
    size_t nc=s->run->n_charts,*owner=ARENA_ALLOC(arena,nc*sizeof *owner);
    size_t *chart=ARENA_ALLOC(arena,nc*sizeof *chart),*child=ARENA_ALLOC(arena,nc*sizeof *child);
    uint8_t *member=ARENA_CALLOC(arena,nc,1),*seen=ARENA_CALLOC(arena,nc,1);
    uint8_t *descendant=ARENA_CALLOC(arena,s->nodes,1);
    for(size_t c=0;c<nc;c++)owner[c]=SIZE_MAX;
    descendant[selected]=1;
    for(size_t at=selected+1;at>0;){
        size_t n=--at;if(!descendant[n])continue;
        for(int k=0;k<2;k++){
            size_t c=s->node[n].child[k];if(c==SIZE_MAX)continue;
            if(c>=n)goto done;descendant[c]=1;
        }
    }
    if(hbw_members(s,selected,chart,seen))goto done;
    for(size_t k=0;k<s->node[selected].charts;k++)member[chart[k]]=1;
    fprintf(fp,"{\"schema\":\"assembly-reference-winding-trace-v1\",\"checkpoint_sha256\":\"%s\","
        "\"root\":%zu,\"axis_zyx\":[%.17g,%.17g,%.17g],\"nodes\":[",key,selected,
        s->winding->axis[0],s->winding->axis[1],s->winding->axis[2]);
    int comma=0;
    for(size_t n=0;n<=selected;n++){
        if(!descendant[n])continue;
        const AhbNode *p=s->node+n;int valid=!hbw_members(s,n,chart,seen);
        AsmWindingVerdict whole={0},pair={0};int paired=0;
        if(valid){
            for(size_t k=0;k<p->charts;k++)owner[chart[k]]=n;
            if(AsmWinding_union(s->winding,s->run,eval,chart,p->charts,owner,n,n,s->rel_first,s->rel_list,&whole))goto done;
            if(p->child[0]!=SIZE_MAX && p->child[1]!=SIZE_MAX && p->kind==AHB_PARENT){
                size_t a=p->child[0],b=p->child[1],total=0;
                paired=s->node[a].charts<=p->charts && s->node[b].charts==p->charts-s->node[a].charts;
                for(int side=0;side<2 && paired;side++){
                    size_t c=p->child[side];
                    if(hbw_members(s,c,child,seen)){paired=0;break;}
                    for(size_t k=0;k<s->node[c].charts;k++){
                        if(owner[child[k]]!=n){paired=0;break;}
                        owner[child[k]]=c;total++;
                    }
                }
                paired=paired && total==p->charts;
                if(paired && AsmWinding_union(s->winding,s->run,eval,chart,p->charts,owner,a,b,
                    s->rel_first,s->rel_list,&pair))goto done;
            }
        }
        fprintf(fp,"%s{\"id\":%zu,\"kind\":%zu,\"children\":[",comma?",":"",n,p->kind);comma=1;
        for(int k=0;k<2;k++){
            if(k)fputc(',',fp);if(p->child[k]==SIZE_MAX)fputs("null",fp);else fprintf(fp,"%zu",p->child[k]);
        }
        fprintf(fp,"],\"count\":%zu,\"membership_valid\":%s,\"members\":[",p->charts,valid?"true":"false");
        if(valid)for(size_t k=0;k<p->charts;k++)fprintf(fp,"%s%zu",k?",":"",chart[k]);
        fputs("],\"whole\":",fp);if(valid)hbw_verdict(fp,&whole);else fputs("null",fp);
        fputs(",\"pair\":",fp);if(paired)hbw_verdict(fp,&pair);else fputs("null",fp);fputc('}',fp);
        for(size_t k=0;valid && k<p->charts;k++)owner[chart[k]]=SIZE_MAX;
        Arena_free(eval);
    }
    fputs("],\"root_charts\":[",fp);comma=0;
    for(size_t c=0;c<nc;c++)if(member[c]){
        const AsmChart *p=s->run->charts+c;
        fprintf(fp,"%s{\"id\":%zu,\"flags\":%u,\"vertices\":%zu,\"faces\":%zu,\"area3d\":",
            comma?",":"",c,p->flags,p->nv,p->nf);comma=1;hbw_number(fp,p->area3d);
        fputs(",\"centroid_zyx\":[",fp);
        for(int k=0;k<3;k++){if(k)fputc(',',fp);hbw_number(fp,p->centroid[k]);}fputs("]}",fp);
    }
    fputs("],\"relations\":[",fp);comma=0;
    for(size_t r=0;r<s->run->n_rels;r++){
        const AsmRelation *p=s->run->rels+r;
        if(p->a<0 || p->b<0 || (size_t)p->a>=nc || (size_t)p->b>=nc || !member[p->a] || !member[p->b])continue;
        if(r>=s->winding->n_rels)goto done;const AsmWindingCross *c=s->winding->cross+r;
        fprintf(fp,"%s{\"id\":%zu,\"a\":%d,\"b\":%d,\"flags\":%u,\"continuity\":%u,\"seam_length\":",
            comma?",":"",r,p->a,p->b,p->flags,p->continuity);comma=1;hbw_number(fp,p->seam_len);
        fputs(",\"normal_gap\":",fp);hbw_number(fp,p->normal_gap);
        fputs(",\"mean_gap\":",fp);hbw_number(fp,p->mean_gap);
        fprintf(fp,",\"required\":%s,\"valid\":%s,\"lift_a\":",ahb_edge(p)?"true":"false",c->valid?"true":"false");
        hbw_number(fp,c->valid?(double)c->lift_a:NAN);fputs(",\"lift_b\":",fp);
        hbw_number(fp,c->valid?(double)c->lift_b:NAN);fputs(",\"cross\":",fp);
        hbw_number(fp,c->valid?(double)c->cross:NAN);fputc('}',fp);
    }
    fputs("],\"layer_pairs\":[",fp);comma=0;
    for(size_t i=0;i<s->winding->n_pairs;i++){
        const AsmWindingPair *p=s->winding->pair+i;
        if(!p->valid || p->a<0 || p->b<0 || (size_t)p->a>=nc || (size_t)p->b>=nc || !member[p->a] || !member[p->b])continue;
        fprintf(fp,"%s{\"id\":%zu,\"a\":%d,\"b\":%d,\"wall\":%s,\"distance\":%.17g,"
            "\"lift_a\":%.17g,\"lift_b\":%.17g,\"via\":%d,\"via_valid\":%s,\"lift_via\":",
            comma?",":"",i,p->a,p->b,p->wall?"true":"false",(double)p->d_median,(double)p->lift_a,(double)p->lift_b,
            p->via,p->via_valid?"true":"false");
        if(p->via_valid)fprintf(fp,"%.17g",(double)p->lift_via);else fputs("null",fp);
        fputc('}',fp);comma=1;
    }
    fputs("],\"scope\":\"Read-only cached winding and reconstructible hierarchy membership; no geometry or admission changed.\"}\n",fp);
    rc=ferror(fp)?-1:0;
done:
    Arena_dispose(&eval);Arena_restore(arena,mark);return rc;
}

int AsmRepair_reference_winding_case(const char *dir,const char *chain,size_t selected,const char *output)
{
    Arena_T arena=Arena_new(),aux=Arena_new();AsmRun run={0};AhbState state={0};HbmResume resume={0};HbrReader reader={0};
    char parent[65],tmp[2048];int rc=-1;FILE *fp=NULL;double started=ves_clock_sec();
    if(hbr_restore(dir,chain,arena,aux,&run,&state,&resume,&reader,parent) ||
       selected>=state.nodes || !ahb_active(&state,selected) || !state.winding ||
       snprintf(tmp,sizeof tmp,"%s.tmp",output)>=(int)sizeof tmp)goto done;
    ves_ensure_parent_dir(output);fp=fopen(tmp,"wb");if(!fp)goto done;
    int okay=!hbw_trace(aux,&state,selected,parent,fp) && !reader.reads && !reader.failed;
    rc=hbm_commit_file(fp,okay,tmp,output);fp=NULL;
    fprintf(stderr,"[assembly winding trace] root %zu, %zu charts, %zu geometry reads, %.3f seconds: %s\n",
        selected,state.node[selected].charts,reader.reads,ves_clock_sec()-started,rc?"failed":"complete");
done:
    if(fp)fclose(fp);hbr_cache_dispose(&reader);Arena_dispose(&aux);Arena_dispose(&arena);return rc;
}

static int hbw_selftest(const char *dir)
{
    Arena_T arena=Arena_new();int rc=-1;char path[2048];FILE *fp=NULL;
    AsmRelation relation[2]={0};relation[0].a=relation[1].a=0;relation[0].b=relation[1].b=1;relation[0].seam_len=1;
    AsmChart chart[2]={0};AsmRun run={0};run.n_charts=run.n_rels=2;run.rels=relation;run.charts=chart;
    size_t owner[2]={2,2},next[2]={1,SIZE_MAX},first[3]={0,2,4},list[4]={0,1,0,1};
    size_t pair_first[3]={0,1,2},pair_list[2]={0,0};
    AsmWindingCross cross[2]={0};cross[0].valid=1;cross[1].lift_a=cross[1].lift_b=cross[1].cross=NAN;
    AsmWindingPair pair={0};pair.a=0;pair.b=1;pair.via=-1;pair.lift_via=NAN;pair.valid=pair.wall=1;pair.d_median=10;
    AsmWinding w={0};w.n_charts=w.n_rels=2;w.n_pairs=1;w.cross=cross;w.pair=&pair;
    w.pair_first=pair_first;w.pair_list=pair_list;w.axis[2]=1;
    AhbNode node[3]={0};
    for(size_t n=0;n<3;n++){
        node[n].child[0]=node[n].child[1]=SIZE_MAX;node[n].parent=2;
        node[n].head=node[n].tail=n;node[n].charts=1;
    }
    node[2].child[0]=0;node[2].child[1]=1;node[2].parent=SIZE_MAX;
    node[2].head=0;node[2].tail=1;node[2].charts=2;node[2].kind=AHB_PARENT;
    AhbState s={0};s.run=&run;s.nodes=3;s.node=node;s.owner=owner;s.next=next;
    s.rel_first=first;s.rel_list=list;s.winding=&w;
    AhbNode before[3];memcpy(before,node,sizeof before);
    hbm_path(path,dir,"reference_winding_trace.json");fp=fopen(path,"wb");
    if(!fp || hbw_trace(arena,&s,2,"selftest",fp))goto done;
    if(fclose(fp)){fp=NULL;goto done;}fp=NULL;
    if(memcmp(before,node,sizeof node) || owner[0]!=2 || owner[1]!=2 || next[0]!=1 || next[1]!=SIZE_MAX)goto done;
    fp=fopen(path,"rb");if(!fp)goto done;
    char *text=ARENA_CALLOC(arena,8192,1);size_t bytes=fread(text,1,8191,fp);
    if(ferror(fp) || bytes==8191 || !strstr(text,"\"root\":2") || !strstr(text,"\"members\":[0,1]") ||
       !strstr(text,"\"lift_via\":null") || !strstr(text,"\"valid\":false,\"lift_a\":null,\"lift_b\":null,\"cross\":null"))goto done;
    size_t fused=0;const char *p=text;
    while((p=strstr(p,"\"fused\":1"))!=NULL){fused++;p++;}
    if(fused!=2)goto done;
    size_t members[2];uint8_t seen[2];
    next[0]=0;if(!hbw_members(&s,2,members,seen))goto done;next[0]=1;
    node[2].tail=0;if(!hbw_members(&s,2,members,seen))goto done;node[2].tail=1;
    rc=0;
done:
    if(fp)fclose(fp);if(!rc)remove(path);Arena_dispose(&arena);
    fprintf(stderr,"  read-only winding ownership trace: %s\n",rc?"FAIL":"passed");return rc;
}
