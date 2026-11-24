/* Step-16 attachment discovery. Included beside source reconstruction so that
 * original tangent frames, ordered boundary witnesses and fit arithmetic are
 * shared. It proposes relations; the source winding and geometry audits still
 * decide whether they can belong to one sheet.
 *
 * The inventory searches same-cube / face-neighbour pairs within four voxels.
 * Detached pieces also need edge/corner neighbours and longer facing cracks.
 * Search all 27 neighbouring cubes within eight source voxels. Keep the normal
 * gap, facing-front and ordered-run requirements unchanged. Never reopen an
 * explicitly recorded rejection by replacing its samples. */
#include "asm_domains.h"
#include "asm_field.h"

typedef struct AdnGeometry {
    size_t count;
    int32_t *vertex;
    float *xyz;
    ActFrame *frame;
    AsmTrim *trim;
    AsrFront *front;
    KDTree_T tree;
    int ready;
} AdnGeometry;

typedef struct AdnPair {
    int32_t a,b;
    double lower_distance;
} AdnPair;

static int adn_pair_order(const void *left,const void *right)
{
    const AdnPair *a=left,*b=right;
    if(a->lower_distance!=b->lower_distance)return a->lower_distance<b->lower_distance?-1:1;
    if(a->a!=b->a)return a->a<b->a?-1:1;
    return a->b<b->b?-1:a->b>b->b;
}

static size_t adn_root(size_t *p,size_t c)
{while(p[c]!=c){p[c]=p[p[c]];c=p[c];}return c;}

static int adn_geometry(Arena_T scratch,Arena_T keep,const AsmChart *c,AdnGeometry *out)
{
    if(out->ready)return 0;
    Arena_Mark mark=Arena_save(scratch);
    uint8_t *valid=ARENA_CALLOC(scratch,c->nv,1);
    ActFrame *frames=act_vertex_frames(scratch,c,valid);
    AsmTrim *trim=act_trim_bases(scratch,c,frames,valid);
    AsrFront *front=asr_front_geometry(scratch,c);
    int rc=-1;if(!trim || !front)goto done;
    size_t n=0;for(size_t v=0;v<c->nv;v++)if(c->boundary[v] && valid[v] && front[v].valid && trim[v].valid)n++;
    out->vertex=ARENA_ALLOC(keep,(n?n:1)*sizeof *out->vertex);
    out->xyz=ARENA_ALLOC(keep,3*(n?n:1)*sizeof *out->xyz);
    out->frame=ARENA_ALLOC(keep,(n?n:1)*sizeof *out->frame);
    out->trim=ARENA_ALLOC(keep,(n?n:1)*sizeof *out->trim);
    out->front=ARENA_ALLOC(keep,(n?n:1)*sizeof *out->front);
    for(size_t v=0,k=0;v<c->nv;v++)if(c->boundary[v] && valid[v] && front[v].valid && trim[v].valid){
        out->vertex[k]=(int32_t)v;memcpy(out->xyz+3*k,c->xyz+3*v,3*sizeof(float));
        out->frame[k]=frames[v];out->trim[k]=trim[v];out->front[k]=front[v];k++;
    }
    out->count=n;out->tree=n?KDTree_new(keep,out->xyz,n):NULL;out->ready=1;rc=0;
done:
    Arena_restore(scratch,mark);return rc;
}

static int adn_measure(Arena_T scratch,AsmRun *run,const AdnPair *pair,
                       const AdnGeometry *a,const AdnGeometry *b,FILE *ledger)
{
    Arena_Mark mark=Arena_save(scratch);int rc=0;
    AsmChart *ca=run->charts+pair->a,*cb=run->charts+pair->b;
    size_t close=0,mutual=0,facing=0,count=0;double gap=0,normal_gap=0,min_gap=DBL_MAX;
    int parity=-1,inconsistent=0;
    AsmBoundaryStats ordered={0};AsmRelation r={0};
    AsmCorr *samples=ARENA_CALLOC(scratch,a->count?a->count:1,sizeof *samples);
    if(a->count<6 || b->count<6)goto report;
    for(size_t i=0;i<a->count;i++){
        float d2;size_t j=KDTree_nearest(b->tree,a->xyz+3*i,&d2);
        if(j==SIZE_MAX)continue;
        min_gap=fmin(min_gap,sqrt(d2));
        if(d2>64.00001f)continue;
        close++;
        if(KDTree_nearest(a->tree,b->xyz+3*j,NULL)!=i)continue;
        mutual++;
        double delta[3],ndot=0,ng_a=0,ng_b=0,opposed=0,toward_a=0,toward_b=0;
        for(int d=0;d<3;d++){
            delta[d]=(double)b->xyz[3*j+d]-a->xyz[3*i+d];
            ndot+=a->front[i].normal[d]*b->front[j].normal[d];
            ng_a+=delta[d]*a->front[i].normal[d];ng_b+=delta[d]*b->front[j].normal[d];
            opposed-=a->front[i].outward[d]*b->front[j].outward[d];
            toward_a+=a->front[i].outward[d]*delta[d];toward_b-=b->front[j].outward[d]*delta[d];
        }
        if(!(opposed>0) || toward_a<0 || toward_b<0)continue;
        facing++;
        if(fabs(ndot)<.75 || fmax(fabs(ng_a),fabs(ng_b))>1)continue;
        double na[3],nb[3],dot=0;asr_normal(a->frame+i,na);asr_normal(b->frame+j,nb);
        for(int d=0;d<3;d++)dot+=na[d]*nb[d];
        int p=dot<0;if(parity<0)parity=p;else if(parity!=p)inconsistent=1;
        AsmCorr c={0};c.va=a->vertex[i];c.vb=b->vertex[j];c.run=-1;
        c.trim_a=a->trim[i];c.trim_b=b->trim[j];
        if(!act_frame_gap(a->frame+i,delta,c.gap_a) || !act_frame_gap(b->frame+j,delta,c.gap_b)){
            inconsistent=1;continue;
        }
        c.valid=3;samples[count++]=c;gap+=sqrt(d2);normal_gap+=fmax(fabs(ng_a),fabs(ng_b));
    }
    if(count<6 || inconsistent)goto report;
    if(AsmBoundary_order_scaled(scratch,ca,cb,samples,count,&ordered)){rc=-1;goto report;}
    if(!ordered.supported_runs)goto report;
    double *weights=ARENA_ALLOC(scratch,count*sizeof *weights);
    if(AsmBoundary_weights(scratch,ca,cb,samples,count,weights)){rc=-1;goto report;}
    double mass=0;for(size_t k=0;k<count;k++)mass+=weights[k];
    if(!(mass>0) || !isfinite(mass)){rc=-1;goto report;}
    r.a=pair->a;r.b=pair->b;r.flags=ASM_REL_WEAK|(parity?ASM_REL_PARITY:0);
    r.continuity=ASM_CONT_SOURCE|ASM_CONT_RECONSTRUCTED;
    if(!asr_fit(scratch,ca,cb,samples,weights,count,parity,&r)){rc=-1;goto report;}
    if(count>INT32_MAX || run->n_corr>INT32_MAX-count){rc=-1;goto report;}
    r.corr_first=(int32_t)run->n_corr;r.corr_count=(int32_t)count;r.n_corr=count;
    r.seam_len=mass;r.mean_gap=gap/count;r.normal_gap=normal_gap/count;r.robust_w=1;
    r.w_xy=r.w_theta=mass;
    for(size_t k=0;k<count;k++)AsmRun_push_corr(run,samples+k);
    AsmRun_push_rel(run,&r);rc=1;
report:
    if(ledger)fprintf(ledger,"%d,%d,%.17g,%zu,%zu,%zu,%zu,%d,%.17g,%.17g,%.17g,%d,%zu,%.17g\n",
        pair->a,pair->b,pair->lower_distance,mutual,facing,count,ordered.supported_runs,
        inconsistent,count?gap/count:0,count?normal_gap/count:0,r.rms,rc,close,min_gap==DBL_MAX?-1:min_gap);
    Arena_restore(scratch,mark);return rc;
}

int AsmDomains_discover(AsmRun *run,const char *ledger_path)
{
    if(!run || !run->arena || !run->pile || !(run->cube_size>0))return -1;
    Arena_T arena=Arena_new(),scratch=Arena_new();size_t nc=run->n_charts;
    size_t *parent=ARENA_ALLOC(arena,nc*sizeof *parent);
    double *area=ARENA_CALLOC(arena,nc,sizeof *area);
    for(size_t c=0;c<nc;c++)parent[c]=c;
    for(size_t k=0;k<run->n_rels;k++)if(AsmField_relation_required(run->rels+k)){
        size_t a=adn_root(parent,(size_t)run->rels[k].a),b=adn_root(parent,(size_t)run->rels[k].b);
        if(a!=b)parent[a>b?a:b]=a<b?a:b;
    }
    for(size_t c=0;c<nc;c++){parent[c]=adn_root(parent,c);if(AsmChart_in_layout(run->charts+c))area[parent[c]]+=run->charts[c].area3d;}
    size_t old_rels=run->n_rels;
    int64_t *keys=ARENA_ALLOC(arena,(old_rels?old_rels:1)*sizeof *keys);
    for(size_t k=0;k<old_rels;k++)keys[k]=asr_pair_key(run->rels[k].a,run->rels[k].b);
    qsort(keys,old_rels,sizeof *keys,asr_int64_order);
    size_t *first=ARENA_CALLOC(arena,run->n_cubes+1,sizeof *first);
    for(size_t c=0;c<nc;c++){int q=run->charts[c].cube;if(q>=0 && (size_t)q<run->n_cubes)first[q+1]++;}
    for(size_t q=0;q<run->n_cubes;q++)first[q+1]+=first[q];
    size_t *at=ARENA_ALLOC(arena,run->n_cubes*sizeof *at);memcpy(at,first,run->n_cubes*sizeof *at);
    int32_t *members=ARENA_ALLOC(arena,nc*sizeof *members);
    for(size_t c=0;c<nc;c++){int q=run->charts[c].cube;if(q>=0 && (size_t)q<run->n_cubes)members[at[q]++]=(int32_t)c;}
    AsrOrigin *origin=ARENA_ALLOC(arena,run->n_cubes*sizeof *origin);size_t no=0;
    for(size_t q=0;q<run->n_cubes;q++)if(run->pile[q].has_id){
        const MeshPileEntry *p=run->pile+q;origin[no++]=(AsrOrigin){p->oz,p->oy,p->ox,(int32_t)q};
    }
    qsort(origin,no,sizeof *origin,asr_origin_order);
    long step=(long)llround(run->cube_size);int rc=-1;
    size_t capacity=1024,count=0;AdnPair *pairs=malloc(capacity*sizeof *pairs);
    FILE *ledger=ledger_path?fopen(ledger_path,"wb"):NULL;
    if(!pairs || (ledger_path && !ledger))goto done;
    if(ledger)fputs("a,b,source_bbox_gap,mutual,facing,normal_supported,ordered_runs,inconsistent_parity,mean_gap,normal_gap,rigid_rms,proposed,near_boundary_samples,min_boundary_gap\n",ledger);
    for(size_t a=0;a<nc;a++){
        const AsmChart *ca=run->charts+a;
        if(!AsmChart_in_layout(ca) || !ca->boundary || ca->cube<0 || (size_t)ca->cube>=run->n_cubes)continue;
        const MeshPileEntry *pa=run->pile+ca->cube;if(!pa->has_id)continue;
        for(int dz=-1;dz<=1;dz++)for(int dy=-1;dy<=1;dy++)for(int dx=-1;dx<=1;dx++){
            size_t last,o=asr_origin_range(origin,no,pa->oz+dz*step,pa->oy+dy*step,pa->ox+dx*step,&last);
            for(;o<last;o++)for(size_t k=first[origin[o].cube];k<first[origin[o].cube+1];k++){
                int32_t b=members[k];const AsmChart *cb=run->charts+b;
                if((size_t)b<=a || parent[a]==parent[b] || !AsmChart_in_layout(cb) || !cb->boundary ||
                   (area[parent[a]]>=10000 && area[parent[b]]>=10000))continue;
                int64_t key=asr_pair_key((int32_t)a,b);
                if(bsearch(&key,keys,old_rels,sizeof *keys,asr_int64_order))continue;
                double d2=0;
                for(int d=0;d<3;d++){double gap=fmax(0,fmax(ca->bbox_lo[d]-cb->bbox_hi[d],cb->bbox_lo[d]-ca->bbox_hi[d]));d2+=gap*gap;}
                if(d2>64)continue;
                if(count==capacity){capacity*=2;AdnPair *grown=realloc(pairs,capacity*sizeof *pairs);if(!grown)goto done;pairs=grown;}
                pairs[count++]=(AdnPair){(int32_t)a,b,sqrt(d2)};
            }
        }
    }
    qsort(pairs,count,sizeof *pairs,adn_pair_order);
    AdnGeometry *geo=ARENA_CALLOC(arena,nc,sizeof *geo);
    for(size_t k=0;k<count;k++){
        const AdnPair *p=pairs+k;
        if(adn_geometry(scratch,arena,run->charts+p->a,geo+p->a) ||
           adn_geometry(scratch,arena,run->charts+p->b,geo+p->b) ||
           adn_measure(scratch,run,p,geo+p->a,geo+p->b,ledger)<0)goto done;
        if(k%256==0)fprintf(stderr,"[orch] status source-neighbour discovery %zu/%zu pairs, %zu proposals\n",k,count,run->n_rels-old_rels);
    }
    fprintf(stderr,"[orch] status source-neighbour discovery complete: %zu pairs, %zu new ordered facing-boundary proposals\n",count,run->n_rels-old_rels);
    rc=0;
done:
    if(ledger && fclose(ledger))rc=-1;
    free(pairs);Arena_dispose(&scratch);Arena_dispose(&arena);return rc;
}

static size_t adn_vertex(const AdnGeometry *g,int32_t v)
{
    size_t lo=0,hi=g->count;
    while(lo<hi){size_t m=lo+(hi-lo)/2;if(g->vertex[m]<v)lo=m+1;else hi=m;}
    return lo<g->count && g->vertex[lo]==v?lo:SIZE_MAX;
}

/* Reconsider the original source witnesses, not a new, easier subset. These
 * relations were withdrawn by rigid isometry/rotation/unimodality tests.
 * Source normals and boundary walks are independent of those UV tests.
 * Revalidation alone never admits a relation: the source winding certificate
 * must separately pass the proposed union. All original flags/samples survive.
 */
static int adn_revalidate_pair(Arena_T scratch,const AsmRun *run,size_t index,
                               const AdnGeometry *a,const AdnGeometry *b,FILE *ledger)
{
    Arena_Mark mark=Arena_save(scratch);int pass=0;
    const AsmRelation *r=run->rels+index;
    const AsmChart *ca=run->charts+r->a,*cb=run->charts+r->b;
    const char *reason="invalid_witnesses";double total=0,supported=0;
    size_t good=0;AsmBoundaryStats ordered={0};
    if(r->corr_first<0 || r->corr_count<6 ||
       (size_t)r->corr_first>run->n_corr || (size_t)r->corr_count>run->n_corr-(size_t)r->corr_first)goto done;
    size_t n=(size_t)r->corr_count;
    const AsmCorr *samples=run->corr+r->corr_first;
    AsmCorr *copy=ARENA_ALLOC(scratch,n*sizeof *copy);memcpy(copy,samples,n*sizeof *copy);
    if(AsmBoundary_order_scaled(scratch,ca,cb,copy,n,&ordered) || !ordered.supported_runs){
        reason="unordered_source_boundary";goto done;}
    double *weights=ARENA_ALLOC(scratch,n*sizeof *weights);
    if(AsmBoundary_weights(scratch,ca,cb,samples,n,weights))goto done;
    int axis=-1;double plane=0;
    int across=asr_domain(run,ca,cb,&axis,&plane) && axis>=0;
    for(size_t k=0;k<n;k++){
        const AsmCorr *c=samples+k;double weight=weights[k];
        if(!(weight>0) || !isfinite(weight))goto done;
        total+=weight;
        size_t i=adn_vertex(a,c->va),j=adn_vertex(b,c->vb);
        if(i==SIZE_MAX || j==SIZE_MAX || c->valid!=3 || !c->trim_a.valid || !c->trim_b.valid)continue;
        double na[3],nb[3],delta[3],ndot=0,ng_a=0,ng_b=0,d2=0;
        double opposed=0,toward_a=0,toward_b=0,frame_dot=0;
        asr_normal(a->frame+i,na);asr_normal(b->frame+j,nb);
        for(int d=0;d<3;d++)frame_dot+=na[d]*nb[d];
        if((frame_dot<0)!=!!(r->flags&ASM_REL_PARITY))continue;
        if(!across)for(int d=0;d<3;d++){na[d]=a->front[i].normal[d];nb[d]=b->front[j].normal[d];}
        for(int d=0;d<3;d++){
            delta[d]=(double)b->xyz[3*j+d]-a->xyz[3*i+d];d2+=delta[d]*delta[d];
            ndot+=na[d]*nb[d];ng_a+=delta[d]*na[d];ng_b+=delta[d]*nb[d];
            opposed-=a->front[i].outward[d]*b->front[j].outward[d];
            toward_a+=a->front[i].outward[d]*delta[d];toward_b-=b->front[j].outward[d]*delta[d];
        }
        if(d2>64.00001 || fabs(ndot)<.75 || fmax(fabs(ng_a),fabs(ng_b))>1.000001)continue;
        if(across){
            if(fabs(a->xyz[3*i+axis]-plane)>2 || fabs(b->xyz[3*j+axis]-plane)>2)continue;
        }else if(!(opposed>0) || toward_a<0 || toward_b<0)continue;
        supported+=weight;good++;
    }
    pass=good>=6 && total>0 && supported>=.9*total;
    reason=pass?"source_supported_numerical_refusal":"insufficient_physical_support";
done:
    if(ledger)fprintf(ledger,"%zu,%d,%d,%u,%u,%d,%zu,%zu,%.17g,%.17g,%.17g,%d,%s\n",
        index,r->a,r->b,r->flags,r->continuity,r->corr_count,ordered.supported_runs,good,
        total,supported,total>0?supported/total:0,pass,reason);
    Arena_restore(scratch,mark);return pass;
}

int AsmDomains_revalidate(AsmRun *run,const char *ledger_path,uint8_t **eligible)
{
    if(!run || !run->arena || !eligible)return -1;
    *eligible=NULL;Arena_T arena=Arena_new(),scratch=Arena_new();int rc=-1;
    size_t nc=run->n_charts,nr=run->n_rels;
    size_t *parent=ARENA_ALLOC(arena,nc*sizeof *parent);
    double *area=ARENA_CALLOC(arena,nc,sizeof *area);
    uint8_t *result=ARENA_CALLOC(run->arena,nr?nr:1,1);
    AdnGeometry *geo=ARENA_CALLOC(arena,nc,sizeof *geo);
    for(size_t c=0;c<nc;c++)parent[c]=c;
    for(size_t k=0;k<nr;k++)if(AsmField_relation_required(run->rels+k)){
        size_t a=adn_root(parent,run->rels[k].a),b=adn_root(parent,run->rels[k].b);
        if(a!=b)parent[a>b?a:b]=a<b?a:b;
    }
    for(size_t c=0;c<nc;c++){parent[c]=adn_root(parent,c);if(AsmChart_in_layout(run->charts+c))area[parent[c]]+=run->charts[c].area3d;}
    FILE *ledger=ledger_path?fopen(ledger_path,"wb"):NULL;
    if(ledger_path && !ledger)goto done;
    if(ledger)fputs("relation,a,b,original_flags,original_continuity,samples,ordered_runs,supported_samples,total_length,supported_length,supported_fraction,revalidated,reason\n",ledger);
    size_t tested=0,passed=0;
    for(size_t k=0;k<nr;k++){
        const AsmRelation *r=run->rels+k;
        if(!(r->flags&ASM_REL_RECON_GATED) || !(r->continuity&ASM_CONT_RECONSTRUCTED) ||
           r->flags&(ASM_REL_DROPPED|ASM_REL_CONTACT|ASM_REL_TORN|ASM_REL_LAYER_CUT) ||
           AsmField_relation_required(r))continue;
        if(r->a<0 || r->b<0 || (size_t)r->a>=nc || (size_t)r->b>=nc)goto done;
        if(parent[r->a]==parent[r->b] || (area[parent[r->a]]>=10000 && area[parent[r->b]]>=10000) ||
           !AsmChart_in_layout(run->charts+r->a) || !AsmChart_in_layout(run->charts+r->b))continue;
        if(adn_geometry(scratch,arena,run->charts+r->a,geo+r->a) ||
           adn_geometry(scratch,arena,run->charts+r->b,geo+r->b))goto done;
        result[k]=(uint8_t)adn_revalidate_pair(scratch,run,k,geo+r->a,geo+r->b,ledger);
        tested++;passed+=result[k]!=0;
    }
    fprintf(stderr,"[orch] status source revalidation: %zu/%zu historical numerical refusals physically supported; topology admission remains pending\n",passed,tested);
    *eligible=result;rc=0;
done:
    if(ledger && fclose(ledger))rc=-1;
    Arena_dispose(&scratch);Arena_dispose(&arena);return rc;
}

int AsmDomains_discovery_selftest(void)
{
    enum {N=9,NV=81,NF=128};
    int failures=0;
    for(int variant=0;variant<5;variant++){
        Arena_T arena=Arena_new();AsmRun run={0};run.arena=arena;run.cube_size=128;
        MeshPileEntry cubes[2]={{0}};cubes[0].has_id=cubes[1].has_id=1;
        cubes[1].oz=cubes[1].oy=128;run.pile=cubes;run.n_cubes=2;
        float xyz[2][3*NV],uv[2][2*NV];uint8_t boundary[NV];int32_t faces[3*NF];
        for(int y=0;y<N;y++)for(int x=0;x<N;x++){
            int v=y*N+x;boundary[v]=!x || !y || x==N-1 || y==N-1;
            for(int c=0;c<2;c++){
                xyz[c][3*v]=(float)(x+(c?(variant==1 || variant==2?0:14):0));
                xyz[c][3*v+1]=(float)(2*y);xyz[c][3*v+2]=(float)(c?(variant==1?.25:variant==3?1.5:0):0);
                uv[c][2*v]=(float)x;uv[c][2*v+1]=(float)(2*y);
            }
            if(x+1<N && y+1<N){int32_t f[6]={v,v+1,v+N+1,v,v+N+1,v+N};memcpy(faces+6*(y*(N-1)+x),f,sizeof f);}
        }
        for(int c=0;c<2;c++){
            AsmChart ch={0};ch.id=c;ch.cube=c;ch.parent=-1;ch.nv=NV;ch.nf=NF;
            ch.xyz=xyz[c];ch.uv=uv[c];ch.faces=faces;ch.boundary=boundary;ch.area3d=128;
            for(int d=0;d<3;d++){ch.bbox_lo[d]=xyz[c][d];ch.bbox_hi[d]=xyz[c][3*(NV-1)+d];}
            AsmRun_push_chart(&run,&ch);
        }
        if(variant==4){AsmRelation r={0};r.a=0;r.b=1;r.flags=ASM_REL_CONTACT;AsmRun_push_rel(&run,&r);}
        float original[2][3*NV],original_uv[2][2*NV];memcpy(original,xyz,sizeof xyz);memcpy(original_uv,uv,sizeof uv);
        int bad=AsmDomains_discover(&run,NULL)!=0;
        size_t expected=variant==0 || variant==4?1:0;
        bad|=run.n_rels!=expected;
        if(variant==0 && run.n_rels==1)bad|=run.rels[0].corr_count<6 || !(run.rels[0].continuity&ASM_CONT_SOURCE) || AsmRel_is_join(run.rels);
        size_t corr=run.n_corr;
        bad|=AsmDomains_discover(&run,NULL)!=0 || run.n_rels!=expected || run.n_corr!=corr ||
            memcmp(xyz,original,sizeof xyz) || memcmp(uv,original_uv,sizeof uv);
        if(variant==4)bad|=run.rels[0].flags!=ASM_REL_CONTACT;
        if(variant==0 && run.n_rels==1){
            run.rels[0].flags|=ASM_REL_RECON_GATED|ASM_REL_CROSSWRAP;
            run.rels[0].continuity&=~ASM_CONT_SOURCE;
            AsmRelation before=run.rels[0];
            AsmCorr *witness=ARENA_ALLOC(arena,run.n_corr*sizeof *witness);
            memcpy(witness,run.corr,run.n_corr*sizeof *witness);
            uint8_t *eligible=NULL;
            bad|=AsmDomains_revalidate(&run,NULL,&eligible)!=0 || !eligible || !eligible[0] ||
                memcmp(&before,run.rels,sizeof before) || memcmp(witness,run.corr,run.n_corr*sizeof *witness);
            /* A physically separated layer cannot be rescued by the same
             * historical UV flag. No samples may be replaced or dropped. */
            for(int v=0;v<NV;v++)xyz[1][3*v+2]=2;
            bad|=AsmDomains_revalidate(&run,NULL,&eligible)!=0 || !eligible || eligible[0];
            for(int v=0;v<NV;v++)xyz[1][3*v+2]=0;
            run.rels[0].flags|=ASM_REL_CONTACT;
            bad|=AsmDomains_revalidate(&run,NULL,&eligible)!=0 || !eligible || eligible[0] ||
                memcmp(witness,run.corr,run.n_corr*sizeof *witness);
        }
        fprintf(stderr,"  step16 source-neighbour recovery fixture %d: %s\n",variant,bad?"FAIL":"passed");
        failures+=bad;Arena_dispose(&arena);
    }
    return failures;
}
