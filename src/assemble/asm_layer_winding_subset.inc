/* Restrict a measured global certificate without estimating a new local axis
 * or pitch. In particular, removing a wall neighbour must never turn a nearby
 * duplicated surface into a wall. */
int AsmWinding_subset(Arena_T arena,const AsmWinding *source,const AsmRun *whole,
                      const AsmRun *part,const size_t *global,AsmWinding *out)
{
    if(!arena || !source || !whole || !part || !out || source==out ||
       source->n_charts!=whole->n_charts || source->n_rels!=whole->n_rels ||
       whole->n_charts>INT32_MAX || part->n_charts>whole->n_charts ||
       part->n_rels>whole->n_rels || part->n_rels>SIZE_MAX/sizeof(AsmWindingCross) ||
       (part->n_charts && (!global || !part->charts)) ||
       (whole->n_charts && !whole->charts) ||
       (whole->n_rels && (!whole->rels || !source->cross)) ||
       (part->n_rels && !part->rels) || (source->n_pairs && !source->pair))return -1;
    memset(out,0,sizeof *out);Arena_Mark mark=Arena_save(arena);AsmWinding w={0};
    size_t nc=whole->n_charts,pc=part->n_charts,nr=0,np=0;
    int32_t *map=ARENA_ALLOC(arena,(nc?nc:1)*sizeof *map);
    for(size_t c=0;c<nc;c++)map[c]=-1;
    for(size_t c=0;c<pc;c++){
        size_t g=global[c];
        if(g>=nc || map[g]>=0 || part->charts[c].nv!=whole->charts[g].nv ||
           part->charts[c].nf!=whole->charts[g].nf)goto fail;
        map[g]=(int32_t)c;
    }
    w.n_charts=pc;w.n_rels=part->n_rels;
    memcpy(w.axis,source->axis,sizeof w.axis);memcpy(w.e1,source->e1,sizeof w.e1);memcpy(w.e2,source->e2,sizeof w.e2);
    w.cross=ARENA_ALLOC(arena,(w.n_rels?w.n_rels:1)*sizeof *w.cross);
    for(size_t r=0;r<whole->n_rels;r++){
        const AsmRelation *a=whole->rels+r;
        if(a->a<0 || a->b<0 || (size_t)a->a>=nc || (size_t)a->b>=nc)goto fail;
        if(map[a->a]<0 || map[a->b]<0)continue;
        if(nr>=part->n_rels)goto fail;
        const AsmRelation *b=part->rels+nr;
        if(b->a!=map[a->a] || b->b!=map[a->b] || b->corr_count!=a->corr_count || a->corr_count<0)goto fail;
        size_t n=(size_t)a->corr_count;
        if(n){
            if(!whole->corr || !part->corr || a->corr_first<0 || b->corr_first<0 ||
               (size_t)a->corr_first>whole->n_corr || n>whole->n_corr-(size_t)a->corr_first ||
               (size_t)b->corr_first>part->n_corr || n>part->n_corr-(size_t)b->corr_first ||
               n>SIZE_MAX/sizeof *whole->corr ||
               memcmp(whole->corr+a->corr_first,part->corr+b->corr_first,n*sizeof *whole->corr))goto fail;
        }
        w.cross[nr++]=source->cross[r];
    }
    if(nr!=part->n_rels)goto fail;
    for(size_t p=0;p<source->n_pairs;p++){
        const AsmWindingPair *a=source->pair+p;
        if(!a->valid)continue;
        if(a->a<0 || a->b<0 || (size_t)a->a>=nc || (size_t)a->b>=nc)goto fail;
        np+=(size_t)(map[a->a]>=0 && map[a->b]>=0);
    }
    if(np>SIZE_MAX/(2*sizeof(size_t)) || np>SIZE_MAX/sizeof *w.pair)goto fail;
    w.n_pairs=np;w.pair=ARENA_ALLOC(arena,(np?np:1)*sizeof *w.pair);
    w.pair_first=ARENA_CALLOC(arena,pc+1,sizeof *w.pair_first);
    w.pair_list=ARENA_ALLOC(arena,(np?2*np:1)*sizeof *w.pair_list);
    size_t next=0;
    for(size_t p=0;p<source->n_pairs;p++){
        AsmWindingPair a=source->pair[p];
        if(!a.valid || map[a.a]<0 || map[a.b]<0)continue;
        if(a.via_valid){
            if(a.via<0 || (size_t)a.via>=nc)goto fail;
            a.via=map[a.via];
            if(a.via<0){a.via_valid=0;a.lift_via=NAN;}
        }
        a.a=map[a.a];a.b=map[a.b];w.pair[next++]=a;
        w.pair_first[(size_t)a.a+1]++;w.pair_first[(size_t)a.b+1]++;
    }
    for(size_t c=0;c<pc;c++)w.pair_first[c+1]+=w.pair_first[c];
    size_t *fill=ARENA_CALLOC(arena,pc?pc:1,sizeof *fill);
    for(size_t p=0;p<np;p++){
        const AsmWindingPair *a=w.pair+p;
        w.pair_list[w.pair_first[a->a]+fill[a->a]++]=p;
        w.pair_list[w.pair_first[a->b]+fill[a->b]++]=p;
    }
    *out=w;return 0;
fail:
    Arena_restore(arena,mark);return -1;
}
