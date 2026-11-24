/* Re-certify the connected components already delivered by a kept-shape
 * checkpoint, then register each as one hierarchy root without changing UVs.
 * Fresh/unplaced source charts retain the normal leaf recovery path. */
static int ahb_seed_incumbent_roots(AhbState *s,Arena_T scratch)
{
    Arena_Mark mark=Arena_save(scratch);const AsmRun *run=s->run;size_t nc=run->n_charts;int rc=-1;
    size_t *parent=ARENA_ALLOC(scratch,nc*sizeof *parent),*first=ARENA_CALLOC(scratch,nc+1,sizeof *first);
    size_t *chart=ARENA_ALLOC(scratch,nc*sizeof *chart),*local=ARENA_ALLOC(scratch,nc*sizeof *local);
    for(size_t c=0;c<nc;c++){parent[c]=c;local[c]=SIZE_MAX;}
    for(size_t i=0;i<run->n_rels;i++){
        const AsmRelation *r=run->rels+i;if(!AsmField_relation_required(r) || !s->incumbent[r->a] || !s->incumbent[r->b])continue;
        size_t a=apr_root(parent,(size_t)r->a),b=apr_root(parent,(size_t)r->b);parent[a>b?a:b]=a<b?a:b;
    }
    for(size_t c=0;c<nc;c++)if(s->incumbent[c]){
        if(s->owner[c]==SIZE_MAX || !AsmChart_registered(run->charts+c))goto done;
        parent[c]=apr_root(parent,c);first[parent[c]+1]++;
    }
    for(size_t c=0;c<nc;c++)first[c+1]+=first[c];
    size_t *fill=ARENA_ALLOC(scratch,nc*sizeof *fill);memcpy(fill,first,nc*sizeof *fill);
    for(size_t c=0;c<nc;c++)if(s->incumbent[c])chart[fill[parent[c]]++]=c;
    Arena_T field=Arena_new(),eval=Arena_new();size_t roots=0;
    double ratio=s->connection_metric_ratio;s->connection_metric_ratio=0;
    for(size_t c=0;c<nc;c++)if(first[c+1]>first[c]){
        size_t n=first[c+1]-first[c],*group=chart+first[c];AhbLocal L={0};AhbMeasure m={0};
        int bad=ahb_local_build(field,s,group,n,SIZE_MAX,NULL,NULL,local,1,0,&L) ||
                ahb_measure(eval,&L,&m) || !m.complete || m.edges || m.forced;
        ahb_local_clear(&L,local);
        if(bad){fprintf(stderr,"[bottom up] incumbent piece %zu failed its complete geometry/seam certificate\n",c);break;}
        size_t root=group[0];
        for(size_t k=1;k<n;k++){
            AhbPlan p={0};p.x=p.anchor=root;p.y=p.core=group[k];
            root=ahb_publish_rigid(s,&p);if(root==SIZE_MAX){bad=1;break;}
        }
        Arena_free(field);Arena_free(eval);if(bad)break;
        roots++;
        if(first[c+1]==first[nc])rc=0;
    }
    s->connection_metric_ratio=ratio;Arena_dispose(&eval);Arena_dispose(&field);
    if(rc==0)fprintf(stderr,"[bottom up] retained %zu certified incumbent connected pieces (%zu charts) in their existing frames\n",roots,first[nc]);
done:
    Arena_restore(scratch,mark);return rc;
}
