/* Independent pre-optimization split oracle. Used only by selftests.
 * Keep whole-chart scans here so sparse production indexing has a separate
 * implementation for geometry, numbering and witness-order parity. */
static void *ahb_subset(Arena_T arena,const void *source,size_t width,const int32_t *map,size_t n,size_t count)
{
    if(!source)return NULL;
    uint8_t *copy=ARENA_ALLOC(arena,width*(count?count:1));const uint8_t *from=source;
    for(size_t v=0;v<n;v++)if(map[v]>=0)memcpy(copy+width*(size_t)map[v],from+width*v,width);
    return copy;
}

static size_t ahb_split_apply_reference(AsmRun *run,size_t c,const AhbSplit *sp,Arena_T arena,
                                       const size_t *incident,size_t incident_count)
{
    const AsmChart old=run->charts[c];size_t nf=old.nf,nv=old.nv,np=sp->pieces,rest=0;
    for(size_t f=0;f<nf;f++)rest+=sp->piece[f]<0;
    size_t parts=np+(rest?1:0);
    size_t *index=ARENA_ALLOC(arena,parts*sizeof *index);
    int32_t *vmap=ARENA_ALLOC(arena,parts*(nv?nv:1)*sizeof *vmap),*fmap=ARENA_ALLOC(arena,(nf?nf:1)*sizeof *fmap);
    /* the part a vertex's witness belongs to when it names no face: a piece
     * that holds the vertex, else the remainder */
    size_t *vpart=ARENA_ALLOC(arena,(nv?nv:1)*sizeof *vpart);
    for(size_t v=0;v<nv;v++)vpart[v]=SIZE_MAX;
    for(size_t f=0;f<nf;f++){
        size_t part=sp->piece[f]>=0?(size_t)sp->piece[f]:np;
        for(int k=0;k<3;k++){size_t v=(size_t)old.faces[3*f+(size_t)k];if(vpart[v]==SIZE_MAX || vpart[v]==np)vpart[v]=part;}
    }
    for(size_t k=0;k<parts;k++){
        int32_t tag=k<np?(int32_t)k:-1,*vm=vmap+k*nv;size_t pf=0,pv=0;
        for(size_t v=0;v<nv;v++)vm[v]=-1;
        for(size_t f=0;f<nf;f++)if(sp->piece[f]==tag){fmap[f]=(int32_t)pf++;for(int q=0;q<3;q++)vm[old.faces[3*f+(size_t)q]]=0;}
        for(size_t v=0;v<nv;v++)if(vm[v]>=0)vm[v]=(int32_t)pv++;
        AsmChart ch=old;ch.nv=pv;ch.nf=pf;
        int32_t *faces=ARENA_ALLOC(arena,3*(pf?pf:1)*sizeof *faces);
        for(size_t f=0;f<nf;f++)if(sp->piece[f]==tag)for(int q=0;q<3;q++)faces[3*(size_t)fmap[f]+(size_t)q]=vm[old.faces[3*f+(size_t)q]];
        ch.faces=faces;
        ch.vid=ahb_subset(arena,old.vid,sizeof *old.vid,vm,nv,pv);
        ch.xyz=ahb_subset(arena,old.xyz,3*sizeof *old.xyz,vm,nv,pv);
        ch.nrm=ahb_subset(arena,old.nrm,3*sizeof *old.nrm,vm,nv,pv);
        ch.repaired=ahb_subset(arena,old.repaired,1,vm,nv,pv);
        ch.uv=ahb_subset(arena,k<np?sp->uv:old.uv,2*sizeof(float),vm,nv,pv);
        ch.boundary=ARENA_ALLOC(arena,pv?pv:1);ahb_mark_boundary(arena,faces,pf,pv,ch.boundary);
        ch.placed=0;ch.placement_state=ASM_PLACE_NONE;ch.placed_uv=NULL;ch.pose_x=ch.pose_y=ch.pose_theta=0;
        ch.flags&=~(uint32_t)ASM_CHART_SUSPECT;
        /* Every part keeps the chart's own lineage: the audit takes a chart
         * named as a parent to be replaced by its children, and the slot
         * still holds piece 0 (as the clean stage's rescue leaves it). */
        if(k)ch.flags|=ASM_CHART_CUT_CHILD;
        if(k==np)ch.flags|=ASM_CHART_FLAT_FAILED;
        double area=0,centroid[3]={0,0,0};
        for(int d=0;d<3;d++){ch.bbox_lo[d]=FLT_MAX;ch.bbox_hi[d]=-FLT_MAX;}
        for(size_t f=0;f<pf;f++){
            const float *a=ch.xyz+3*(size_t)faces[3*f],*b=ch.xyz+3*(size_t)faces[3*f+1],*e=ch.xyz+3*(size_t)faces[3*f+2];
            double u[3],w[3];for(int d=0;d<3;d++){u[d]=(double)b[d]-a[d];w[d]=(double)e[d]-a[d];}
            area+=.5*sqrt(pow(u[1]*w[2]-u[2]*w[1],2)+pow(u[2]*w[0]-u[0]*w[2],2)+pow(u[0]*w[1]-u[1]*w[0],2));
        }
        for(size_t v=0;v<pv;v++)for(int d=0;d<3;d++){
            float x=ch.xyz[3*v+(size_t)d];centroid[d]+=x;
            if(x<ch.bbox_lo[d])ch.bbox_lo[d]=x;
            if(x>ch.bbox_hi[d])ch.bbox_hi[d]=x;
        }
        for(int d=0;d<3;d++)ch.centroid[d]=pv?centroid[d]/(double)pv:0;
        ch.area3d=area;
        if(!k){ch.id=old.id;run->charts[c]=ch;index[k]=c;}
        else{index[k]=AsmRun_push_chart(run,&ch);run->charts[index[k]].id=(int32_t)index[k];}
    }
    /* Witnesses follow the part that owns their face; a relation whose
     * witnesses land in several parts is split, the largest group in place. */
    size_t nr=incident?incident_count:run->n_rels;
    for(size_t at_relation=0;at_relation<nr;at_relation++){
        size_t i=incident?incident[at_relation]:at_relation;
        AsmRelation r=run->rels[i];int sa=(size_t)r.a==c,sb=(size_t)r.b==c;
        if(!sa && !sb)continue;
        size_t n=r.corr_count>0?(size_t)r.corr_count:0,first=r.corr_first>=0?(size_t)r.corr_first:0;
        if(!n){if(sa)r.a=(int32_t)index[0];if(sb)r.b=(int32_t)index[0];run->rels[i]=r;continue;}
        size_t *key=ARENA_ALLOC(arena,n*sizeof *key);AsmCorr *moved=ARENA_ALLOC(arena,n*sizeof *moved);
        for(size_t k=0;k<n;k++){
            AsmCorr w=run->corr[first+k];size_t pa=0,pb=0;
            for(int side=0;side<2;side++){
                if(!(side?sb:sa))continue;
                AsmTrim *t=side?&w.trim_b:&w.trim_a;int32_t *v=side?&w.vb:&w.va;size_t part;
                if(t->valid && t->face>=0 && (size_t)t->face<nf){
                    part=sp->piece[t->face]>=0?(size_t)sp->piece[t->face]:np;t->face=fmap[t->face];
                }else part=*v>=0 && (size_t)*v<nv?vpart[*v]:0;
                if(part==SIZE_MAX)part=0;
                if(*v>=0 && (size_t)*v<nv && vmap[part*nv+(size_t)*v]>=0)*v=vmap[part*nv+(size_t)*v];
                if(side)pb=part;else pa=part;
            }
            key[k]=pa*(parts+1)+pb;moved[k]=w;
        }
        /* the largest group stays in this relation's range */
        size_t best=key[0],best_count=0;
        for(size_t k=0;k<n;k++){size_t m=0;for(size_t j=0;j<n;j++)m+=key[j]==key[k];if(m>best_count){best_count=m;best=key[k];}}
        size_t at=0;
        for(size_t k=0;k<n;k++)if(key[k]==best)run->corr[first+at++]=moved[k];
        AsmRelation base=r;
        r.corr_count=(int32_t)at;r.n_corr=at;r.seam_len=base.seam_len*(double)at/(double)n;
        if(sa)r.a=(int32_t)index[best/(parts+1)];if(sb)r.b=(int32_t)index[best%(parts+1)];
        run->rels[i]=r;
        uint8_t *done=ARENA_CALLOC(arena,n,1);
        for(size_t k=0;k<n;k++){
            if(key[k]==best || done[k])continue;
            AsmRelation extra=base;size_t count=0,start=run->n_corr;
            for(size_t j=k;j<n;j++)if(key[j]==key[k]){done[j]=1;AsmRun_push_corr(run,moved+j);count++;}
            extra.corr_first=(int32_t)start;extra.corr_count=(int32_t)count;extra.n_corr=count;
            extra.seam_len=base.seam_len*(double)count/(double)n;
            if(sa)extra.a=(int32_t)index[key[k]/(parts+1)];if(sb)extra.b=(int32_t)index[key[k]%(parts+1)];
            AsmRun_push_rel(run,&extra);
        }
    }
    return parts-1;
}

