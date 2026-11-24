/* Bottom-up source assembly (docs/scroll-bottom-up-assembly-2026-09-25.md).
 *
 * A node owns a set of charts whose per-chart placed_uv share one private
 * frame. Every active node is CERTIFIED: each chart passes the original
 * metric, every required seam with both ends inside passes, and the complete
 * material-contact walk finds no pair. Only required source seams pair two
 * clusters, and every internal obligation (loops included) is re-measured.
 *
 * One attempt per pair of node ids. Node ids are never reused, so a pair is
 * new information exactly when one side has changed; a geometric refusal is
 * final for that pair and only a budget refusal (the global deadline or
 * process memory) may be repeated by a resumed pass.
 *
 * An attempt fits the smaller cluster (core) onto the larger (anchor) over
 * the whole interface. A rigid motion changes nothing inside either child,
 * so the rigid certificate is measured only where it can fail: on the
 * interface charts and on every pair of charts whose boxes meet. Those
 * surveys read the state only, so each round's pairs are surveyed
 * concurrently and committed in queue order. In a round every core has one
 * anchor and an anchor may take several cores; a later core is committed
 * against the anchor's successor only while nothing its survey measured has
 * changed, and otherwise waits for the next round. A pair with a conflict gets a
 * widening band of joint correction around it (a wider band only after the
 * previous one made progress), both sides movable, measured
 * in a local field (band, its seam neighbours and every chart whose box
 * meets the band, the rest fixed) and verified against the whole union.
 * A conflict that cannot be cleared no longer blocks the merge: a
 * minimum-loss set of conflict charts is ejected (each keeps its certified
 * shape as a new singleton root) and the merge is accepted iff the largest
 * remaining component is larger than either child; other remaining
 * components become new roots. Otherwise both children are byte-unchanged.
 * An accepted merge raises the descending vector of root areas
 * lexicographically, so the reduction terminates and cannot cycle. */

#ifdef _OPENMP
#include <omp.h>
#endif

enum { AHB_LEAF=0, AHB_PARENT=1, AHB_REMNANT=2, AHB_EJECTED=3 };
static const char *const ahb_kind_name[4]={"leaf","parent","remnant","ejected"};

/* Written verbatim into the checkpoint: every member is 8 bytes (no padding). */
typedef struct AhbNode {
    size_t child[2],parent,head,tail,charts,faces,level,attempt,kind;
    double area;
} AhbNode;

typedef struct AhbPair {
    size_t a,b,relation,relations,demoted;
    double mass,priority;
} AhbPair;

/* One refused pair of node ids. terminal=0 marks a budget refusal that a
 * resumed pass may repeat; within the pass that recorded it, it is final. */
typedef struct AhbRefusal {
    uint64_t a,b,attempt,terminal,conflicts,ejectable;
    uint64_t limited,level; /* the correction ran out of its budget; the budget level it had */
    double seconds,violation,parent_area,larger_area;
    char reason[48];
} AhbRefusal;

typedef struct AhbState {
    AsmRun *run;
    Arena_T arena;
    AhbNode *node;
    size_t *owner,*next,*source_group;
    uint8_t *input_mirror; /* each chart's MIRROR bit as first read: the presentation gauge */
    uint8_t *incumbent;    /* certified in a kept-shape input checkpoint: ejected only for conflicts among themselves */
    size_t *rel_first,*rel_list; /* required relations between distinct charts, per chart */
    size_t *cut_first,*cut_rel;  /* each chart's required cut seams (a == b) */
    double *box;                 /* [4*nc] placed_uv bounds: umin, vmin, umax, vmax */
    size_t nodes,capacity,leaves,roots,merges,attempts,ejected,first_attempt,limited,stalled,workers;
    double leaf_area,merged_area;
    AhbRefusal *refusal;
    size_t refusals,refusal_capacity;
    size_t *slot,slots;
    double min_seconds,seconds_per_mface; /* per-attempt allowance; tests shorten it */
    size_t *changed,n_changed;   /* charts the last publish moved or re-owned (a round's buffer, else NULL) */
    size_t rounds,deferred;      /* reduction rounds run; plans that waited for the next round */
    const AsmWinding *winding;   /* the stacked-layer certificate's tables (NULL = off) */
    int duplicates;              /* v4: duplicated surfaces are conflicts too (ASM_WINDING_EJECT_DUPLICATES; the subregion tightener sets it) */
    size_t refused_stacked_layers,refused_winding_cycles;
    size_t stacked_layer_plans;  /* v3: plans routed to correction by fused layer pairs */
    size_t onto;                 /* corrections published onto a lineage that changed in their wave */
    size_t resurveys,refits,refit_rigid; /* surveys taken again in a round; single-pair poses committed, and of those rigid */
    size_t budget_level;         /* corrections get 4^level times their allowance; raised when the reduction converges */
    int no_escalate;             /* converge at the current budget without raising it (phase 1 before the join phase) */
    size_t waves,corrections,widest; /* commit waves, corrections computed, most corrections in one wave */
    size_t *frame;               /* [capacity] each node's frame lineage: a parent keeps its anchor's */
    size_t *refused_frame,*refused_stamp; /* [capacity] a core's last geometric refusal: that anchor's frame, the stamp then */
    size_t *refused_level;       /* [capacity] the budget level of that refusal when it was budget-limited, else SIZE_MAX */
    double *refused_box;         /* [4*capacity] where that refusal's pose landed the core, in the anchor's frame */
    size_t *stamp_of,stamp;      /* [nc] the publish stamp of each chart's last move or arrival; publishes so far */
    size_t news_skipped;         /* plans not made: nothing near a refused core had changed */
    size_t layer_cut_withheld;   /* sole-link candidates withheld because the layer cut dropped them */
    int no_eject;                /* the join phase: only a minor ejection (ahb_eject_ok) */
    uint8_t *join_marked;        /* [n_rels] seams the join phase made required; failing, they are released (ahb_measure) */
    FILE *ledger,*ejections,*conflicts;
} AhbState;

static void ahb_note(AhbState *s,size_t c)
{
    if(s->changed)s->changed[s->n_changed++]=c;
    s->stamp_of[c]=s->stamp;
}

static size_t ahb_slot_of(size_t a,size_t b,size_t capacity)
{
    uint64_t key=((uint64_t)a<<32)^(uint64_t)b;
    key^=key>>30;key*=UINT64_C(0xbf58476d1ce4e5b9);key^=key>>27;key*=UINT64_C(0x94d049bb133111eb);key^=key>>31;
    return (size_t)key&(capacity-1);
}

static AhbRefusal *ahb_refusal(const AhbState *s,size_t a,size_t b)
{
    if(!s->slots)return NULL;
    for(size_t at=ahb_slot_of(a,b,s->slots);;at=(at+1)&(s->slots-1)){
        size_t k=s->slot[at];if(k==SIZE_MAX)return NULL;
        AhbRefusal *r=s->refusal+k;if(r->a==a && r->b==b)return r;
    }
}

/* Find or add one pair's record. Both arrays grow by doubling in the state arena. */
static AhbRefusal *ahb_refusal_add(AhbState *s,size_t a,size_t b)
{
    AhbRefusal *found=ahb_refusal(s,a,b);if(found)return found;
    if(s->refusals==s->refusal_capacity){
        size_t capacity=s->refusal_capacity?2*s->refusal_capacity:64;
        AhbRefusal *grown=ARENA_CALLOC(s->arena,capacity,sizeof *grown);
        if(s->refusals)memcpy(grown,s->refusal,s->refusals*sizeof *grown);
        s->refusal=grown;s->refusal_capacity=capacity;
    }
    if(2*(s->refusals+1)>s->slots){
        size_t slots=s->slots?2*s->slots:128;
        while(2*(s->refusals+1)>slots)slots*=2;
        size_t *slot=ARENA_ALLOC(s->arena,slots*sizeof *slot);
        for(size_t k=0;k<slots;k++)slot[k]=SIZE_MAX;
        for(size_t k=0;k<s->refusals;k++){
            size_t at=ahb_slot_of((size_t)s->refusal[k].a,(size_t)s->refusal[k].b,slots);
            while(slot[at]!=SIZE_MAX)at=(at+1)&(slots-1);
            slot[at]=k;
        }
        s->slot=slot;s->slots=slots;
    }
    size_t k=s->refusals++;AhbRefusal *r=s->refusal+k;memset(r,0,sizeof *r);r->a=a;r->b=b;
    size_t at=ahb_slot_of(a,b,s->slots);
    while(s->slot[at]!=SIZE_MAX)at=(at+1)&(s->slots-1);
    s->slot[at]=k;return r;
}

/* Refused in this pass, or refused for a geometric reason at any time. */
static int ahb_skip(const AhbState *s,size_t a,size_t b)
{
    const AhbRefusal *r=ahb_refusal(s,a,b);
    if(!r)return 0;
    /* A correction that ran out of its budget is tried again once the
     * reduction has converged and raised the budget (ahb_reduce). */
    if(r->limited && r->level<s->budget_level)return 0;
    return r->terminal || r->attempt>=s->first_attempt;
}

static int ahb_edge(const AsmRelation *r)
{
    return AsmField_relation_required(r);
}

static size_t ahb_other(const AsmRelation *r,size_t c)
{
    return (size_t)(r->a==(int32_t)c?r->b:r->a);
}

static int ahb_active(const AhbState *s,size_t n)
{
    return n<s->nodes && s->node[n].charts && s->owner[s->node[n].head]==n;
}

static size_t ahb_node_charts(const AhbState *s,size_t n,size_t *out)
{
    const AhbNode *node=s->node+n;size_t c=node->head;
    for(size_t k=0;k<node->charts;k++){
        out[k]=c;if(c==node->tail)return node->charts;
        c=s->next[c];
    }
    return node->charts;
}

static void ahb_mark(const AhbState *s,size_t n,uint8_t *member)
{
    const AhbNode *node=s->node+n;size_t c=node->head;
    for(size_t k=0;k<node->charts;k++){
        member[c]=1;if(c==node->tail)break;
        c=s->next[c];
    }
}

static int ahb_reserve(AhbState *s,size_t needed)
{
    if(needed<=s->capacity)return 0;
    if(needed>(size_t)INT32_MAX)return -1;
    size_t capacity=s->capacity<=(size_t)INT32_MAX/2?2*s->capacity:(size_t)INT32_MAX;
    if(capacity<needed)capacity=needed;
    AhbNode *nodes=ARENA_CALLOC(s->arena,capacity,sizeof *nodes);
    size_t *frame=ARENA_ALLOC(s->arena,capacity*sizeof *frame),*rframe=ARENA_ALLOC(s->arena,capacity*sizeof *rframe);
    size_t *rstamp=ARENA_CALLOC(s->arena,capacity,sizeof *rstamp);double *rbox=ARENA_CALLOC(s->arena,4*capacity,sizeof *rbox);
    size_t *rlevel=ARENA_ALLOC(s->arena,capacity*sizeof *rlevel);
    if(s->nodes){
        memcpy(nodes,s->node,s->nodes*sizeof *nodes);memcpy(frame,s->frame,s->nodes*sizeof *frame);
        memcpy(rframe,s->refused_frame,s->nodes*sizeof *rframe);memcpy(rstamp,s->refused_stamp,s->nodes*sizeof *rstamp);
        memcpy(rbox,s->refused_box,4*s->nodes*sizeof *rbox);memcpy(rlevel,s->refused_level,s->nodes*sizeof *rlevel);
    }
    for(size_t n=s->nodes;n<capacity;n++){frame[n]=n;rframe[n]=SIZE_MAX;rlevel[n]=SIZE_MAX;}
    s->node=nodes;s->frame=frame;s->refused_frame=rframe;s->refused_stamp=rstamp;s->refused_box=rbox;s->refused_level=rlevel;
    s->capacity=capacity;return 0;
}

static void ahb_bounds(const double *uv,size_t nv,double b[4])
{
    b[0]=b[1]=DBL_MAX;b[2]=b[3]=-DBL_MAX;
    for(size_t v=0;v<nv;v++){
        double x=uv[2*v],y=uv[2*v+1];
        if(x<b[0])b[0]=x;
        if(y<b[1])b[1]=y;
        if(x>b[2])b[2]=x;
        if(y>b[3])b[3]=y;
    }
}

static void ahb_chart_box(AhbState *s,size_t c)
{
    const AsmChart *ch=s->run->charts+c;double *b=s->box+4*c;
    if(ch->placed_uv)ahb_bounds(ch->placed_uv,ch->nv,b);
    else{b[0]=b[1]=DBL_MAX;b[2]=b[3]=-DBL_MAX;}
}

/* Required relations between distinct charts per chart (both endpoints) and
 * each chart's required cut seams (a == b), in relation order. */
static void ahb_index(AhbState *s)
{
    const AsmRun *run=s->run;size_t nc=run->n_charts;
    s->rel_first=ARENA_CALLOC(s->arena,nc+1,sizeof *s->rel_first);
    s->cut_first=ARENA_CALLOC(s->arena,nc+1,sizeof *s->cut_first);
    for(size_t i=0;i<run->n_rels;i++){
        const AsmRelation *r=run->rels+i;if(!ahb_edge(r))continue;
        if(r->a==r->b)s->cut_first[(size_t)r->a+1]++;
        else{s->rel_first[(size_t)r->a+1]++;s->rel_first[(size_t)r->b+1]++;}
    }
    for(size_t c=0;c<nc;c++){s->rel_first[c+1]+=s->rel_first[c];s->cut_first[c+1]+=s->cut_first[c];}
    s->rel_list=ARENA_ALLOC(s->arena,(s->rel_first[nc]?s->rel_first[nc]:1)*sizeof *s->rel_list);
    s->cut_rel=ARENA_ALLOC(s->arena,(s->cut_first[nc]?s->cut_first[nc]:1)*sizeof *s->cut_rel);
    size_t *fill=ARENA_ALLOC(s->arena,2*nc*sizeof *fill);
    memcpy(fill,s->rel_first,nc*sizeof *fill);memcpy(fill+nc,s->cut_first,nc*sizeof *fill);
    for(size_t i=0;i<run->n_rels;i++){
        const AsmRelation *r=run->rels+i;if(!ahb_edge(r))continue;
        if(r->a==r->b)s->cut_rel[fill[nc+(size_t)r->a]++]=i;
        else{s->rel_list[fill[(size_t)r->a]++]=i;s->rel_list[fill[(size_t)r->b]++]=i;}
    }
}

/* Leaf shape may retain a previously certified per-chart deformation, but no
 * chart keeps its incumbent translation or rotation. Fresh charts use the
 * intrinsic map. The chart's own required cut seams (a == b) are measured
 * too, so a leaf is certified by exactly the rule every parent meets. */
static int ahb_leaf_certify(const AhbState *s,Arena_T scratch,size_t c,double *uv,const char **reason)
{
    const AsmRun *run=s->run;AsmChart candidate=run->charts[c];
    if(!AsmChart_in_layout(&candidate)){*reason="excluded_source_chart";return 0;}
    candidate.id=0;candidate.placed=1;candidate.placement_state=ASM_PLACE_ROOT;
    AsmRun one={0};one.arena=scratch;one.charts=&candidate;one.n_charts=1;one.corr=run->corr;one.n_corr=run->n_corr;
    size_t cuts=s->cut_first[c+1]-s->cut_first[c];
    if(cuts){
        one.rels=ARENA_ALLOC(scratch,cuts*sizeof *one.rels);one.n_rels=cuts;
        for(size_t k=0;k<cuts;k++){one.rels[k]=run->rels[s->cut_rel[s->cut_first[c]+k]];one.rels[k].a=one.rels[k].b=0;}
    }
    AsmField *f=AsmField_new_local(scratch,&one,NULL,NULL);
    *reason="leaf_field_failed";if(!f || !f->nv || !f->nf)return 0;
    size_t a=(size_t)f->faces[0],b=(size_t)f->faces[1];
    double ox=f->uv[2*a],oy=f->uv[2*a+1],dx=f->uv[2*b]-ox,dy=f->uv[2*b+1]-oy,length=hypot(dx,dy);
    *reason="leaf_degenerate_frame";if(!(length>0) || !isfinite(length))return 0;
    double cosine=dx/length,sine=-dy/length;
    for(size_t v=0;v<f->nv;v++){
        double x=f->uv[2*v]-ox,y=f->uv[2*v+1]-oy;
        f->uv[2*v]=cosine*x-sine*y;f->uv[2*v+1]=sine*x+cosine*y;
    }
    int recovered=0;
    *reason="leaf_original_metric";
    if(!apa_chart_metric(f,0)){
        /* The aligned admission's compact recovery (api_recover): the
         * metric-band refinement of the whole chart in its own field, kept
         * only when its float-rounded coordinates qualify. It runs on this
         * leaf's copy of the chart, so the chart and its intrinsic map are
         * unchanged; only the leaf's certified shape is the refined one. */
        AsmRepairOpts opts;AsmRepair_defaults(&opts);opts.compact=1;
        opts.deadline=ves_clock_sec()+ASM_REPAIR_HIERARCHY_LEAF_RECOVER_SEC;
        const char *why=NULL;
        if(!api_recover(f,&candidate,scratch,&opts,&why,NULL) || !apa_chart_metric(f,0)){
            /* A proved orientation obstruction: no map of the whole chart
             * inside the band exists; the case opens it (ahb_cut_leaves). */
            if(why && !strcmp(why,"intrinsic_source_needs_cut"))*reason="leaf_needs_cut";
            return 0;
        }
        recovered=1;
    }
    *reason="leaf_cut_seam";
    for(size_t i=0;i<f->n_seams;i++)if(f->seams[i].required){
        AsmSeamMeasure m;AsmField_seam(f,i,f->uv,&m);if(!m.pass)return 0;
    }
    *reason="leaf_contact_tree";if(AsmField_build_contacts(f))return 0;
    AsmContactStats contacts={0};*reason="leaf_self_contact";
    if(AsmContacts_measure(f->contacts,f->uv,NULL,NULL,NULL,&contacts) || !contacts.complete || contacts.pairs)return 0;
    memcpy(uv,f->uv,2*run->charts[c].nv*sizeof(double));
    *reason=recovered?"certified_recovered_leaf":"certified_local_leaf";return 1;
}

/* Registers a certified chart as a leaf root with the coordinates `uv`. */
static void ahb_leaf_register(AhbState *s,size_t c,double *uv)
{
    AsmChart *ch=s->run->charts+c;
    ch->placed_uv=uv;ch->placed=1;ch->placement_state=ASM_PLACE_ROOT;ch->placement_group=(int32_t)c;ch->placement_parent=-1;
    ch->placement_support=0;ch->placement_rms=0;ch->pose_x=ch->pose_y=ch->pose_theta=0;
    s->node[c]=(AhbNode){{SIZE_MAX,SIZE_MAX},SIZE_MAX,c,c,1,ch->nf,0,0,AHB_LEAF,ch->area3d};
    s->owner[c]=c;s->next[c]=SIZE_MAX;s->leaves++;s->roots++;s->leaf_area+=ch->area3d;
    ahb_chart_box(s,c);
}

/* Certify and register one leaf (serial callers and tests). */
static int ahb_leaf(AhbState *s,Arena_T scratch,size_t c,const char **reason)
{
    const AsmChart *ch=s->run->charts+c;
    if(!AsmChart_in_layout(ch)){*reason="excluded_source_chart";return 0;}
    double *uv=ARENA_ALLOC(s->run->arena,2*(ch->nv?ch->nv:1)*sizeof *uv);
    if(!ahb_leaf_certify(s,scratch,c,uv,reason))return 0;
    ahb_leaf_register(s,c,uv);return 1;
}

static int ahb_pair_key(const void *a,const void *b)
{
    const AhbPair *x=a,*y=b;
    if(x->a!=y->a)return x->a<y->a?-1:1;
    return x->b<y->b?-1:x->b>y->b;
}

static int ahb_pair_relation(const void *a,const void *b)
{
    int key=ahb_pair_key(a,b);if(key)return key;
    const AhbPair *x=a,*y=b;return x->relation<y->relation?-1:x->relation>y->relation;
}

/* Pairs of roots in order, the most correspondences (-mass) first, then the
 * lowest relation index (ahb_join_mark's sole dropped links). */
static int ahb_pair_sole(const void *a,const void *b)
{
    int key=ahb_pair_key(a,b);if(key)return key;
    const AhbPair *x=a,*y=b;
    if(x->mass!=y->mass)return x->mass<y->mass?-1:1;
    return x->relation<y->relation?-1:x->relation>y->relation;
}

/* Fresh material first; a chart already ejected by a merge retries last. */
static int ahb_pair_order(const void *a,const void *b)
{
    const AhbPair *x=a,*y=b;
    if(x->demoted!=y->demoted)return x->demoted<y->demoted?-1:1;
    if(x->priority!=y->priority)return x->priority>y->priority?-1:1;
    return ahb_pair_key(a,b);
}

/* Aggregate the complete interface of every pair of active roots that share
 * a required source seam. No wall-clock quantity enters the order. */
static AhbPair *ahb_queue(Arena_T arena,const AhbState *s,size_t *count)
{
    const AsmRun *run=s->run;size_t n=0;*count=0;
    AhbPair *pairs=ARENA_ALLOC(arena,(run->n_rels?run->n_rels:1)*sizeof *pairs);
    for(size_t i=0;i<run->n_rels;i++){
        const AsmRelation *r=run->rels+i;if(!ahb_edge(r) || r->a==r->b)continue;
        size_t a=s->owner[r->a],b=s->owner[r->b];
        if(a==SIZE_MAX || b==SIZE_MAX || a==b)continue;
        if(a>b){size_t t=a;a=b;b=t;}
        if(ahb_skip(s,a,b))continue;
        pairs[n++]=(AhbPair){a,b,i,1,0,fmax(0,r->seam_len),0};
    }
    qsort(pairs,n,sizeof *pairs,ahb_pair_relation);
    for(size_t i=0;i<n;i++){
        if(*count && !ahb_pair_key(pairs+*count-1,pairs+i)){pairs[*count-1].relations++;pairs[*count-1].mass+=pairs[i].mass;}
        else pairs[(*count)++]=pairs[i];
    }
    for(size_t i=0;i<*count;i++){
        const AhbNode *a=s->node+pairs[i].a,*b=s->node+pairs[i].b;
        double balance=2*fmin(a->area,b->area)/fmax(DBL_MIN,a->area+b->area);
        pairs[i].priority=pairs[i].mass*balance/sqrt(fmax(1,(double)a->faces+(double)b->faces));
        pairs[i].demoted=a->kind==AHB_EJECTED || b->kind==AHB_EJECTED;
    }
    qsort(pairs,*count,sizeof *pairs,ahb_pair_order);return pairs;
}

/* ---- conflicts and their minimum-loss cover ---------------------------- */

typedef struct AhbConflict {size_t u,v;double weight;} AhbConflict;

static int ahb_conflict_order(const void *a,const void *b)
{
    const AhbConflict *x=a,*y=b;
    if(x->u!=y->u)return x->u<y->u?-1:1;
    return x->v<y->v?-1:x->v>y->v;
}

/* A chart set, the passing required seams joining them, and chart areas. */
typedef struct AhbGraph {
    const AsmRun *run;
    const size_t *chart;
    size_t charts;
    const size_t (*link)[2];
    size_t links;
} AhbGraph;

static void ahb_link(const AhbGraph *g,const uint8_t *removed,size_t skip,size_t *parent)
{
    for(size_t k=0;k<g->charts;k++)parent[g->chart[k]]=g->chart[k];
    for(size_t i=0;i<g->links;i++){
        size_t u=g->link[i][0],v=g->link[i][1];
        if(removed[u] || removed[v] || u==skip || v==skip)continue;
        u=apr_root(parent,u);v=apr_root(parent,v);
        if(u!=v)parent[u>v?u:v]=u<v?u:v;
    }
}

/* Components of the kept charts (label = lowest chart id of the component)
 * and the largest one; ties keep the lower id. */
static double ahb_largest(const AhbGraph *g,const uint8_t *removed,size_t *parent,double *sum,
                          size_t *label,size_t *root,size_t *components)
{
    ahb_link(g,removed,SIZE_MAX,parent);
    for(size_t k=0;k<g->charts;k++)sum[g->chart[k]]=0;
    for(size_t k=0;k<g->charts;k++){
        size_t c=g->chart[k];
        if(removed[c]){if(label)label[c]=SIZE_MAX;continue;}
        size_t r=apr_root(parent,c);if(label)label[c]=r;
        sum[r]+=g->run->charts[c].area3d;
    }
    double best=0;size_t winner=SIZE_MAX,count=0;
    for(size_t k=0;k<g->charts;k++){
        size_t c=g->chart[k];if(removed[c] || apr_root(parent,c)!=c)continue;
        count++;if(winner==SIZE_MAX || sum[c]>best){best=sum[c];winner=c;}
    }
    if(root)*root=winner;
    if(components)*components=count;
    return best;
}

/* The area each chart's removal takes from its component (the component's
 * area less its largest remaining piece), for every chart the graph keeps:
 * articulation points by one iterative DFS (Tarjan low-links) with subtree
 * areas, O(charts + links). Re-linking the graph once per candidate was
 * O(candidates x (charts + links)) and held one PHerc0343 dragon wave for
 * 25+ minutes on one thread (engine of record, 2026-10-05). slot is a
 * run-chart scratch (it receives each graph chart's index); loss[k] belongs
 * to g->chart[k]. A parallel link changes no vertex cut, so the tree edge
 * may count as a back edge here. */
static void ahb_removal_costs(Arena_T arena,const AhbGraph *g,const uint8_t *removed,size_t *slot,double *loss)
{
    size_t m=g->charts;if(!m)return;
    Arena_Mark mark=Arena_save(arena);
    for(size_t k=0;k<m;k++){slot[g->chart[k]]=k;loss[k]=0;}
    size_t *first=ARENA_CALLOC(arena,m+1,sizeof *first);
    for(size_t i=0;i<g->links;i++){
        size_t u=g->link[i][0],v=g->link[i][1];
        if(u==v || removed[u] || removed[v])continue;
        first[slot[u]+1]++;first[slot[v]+1]++;
    }
    for(size_t k=0;k<m;k++)first[k+1]+=first[k];
    size_t *adj=ARENA_ALLOC(arena,(first[m]?first[m]:1)*sizeof *adj),*cursor=ARENA_ALLOC(arena,m*sizeof *cursor);
    memcpy(cursor,first,m*sizeof *cursor);
    for(size_t i=0;i<g->links;i++){
        size_t u=g->link[i][0],v=g->link[i][1];
        if(u==v || removed[u] || removed[v])continue;
        size_t a=slot[u],b=slot[v];adj[cursor[a]++]=b;adj[cursor[b]++]=a;
    }
    size_t *disc=ARENA_ALLOC(arena,m*sizeof *disc),*low=ARENA_ALLOC(arena,m*sizeof *low),*up=ARENA_ALLOC(arena,m*sizeof *up);
    size_t *stack=ARENA_ALLOC(arena,m*sizeof *stack),*order=ARENA_ALLOC(arena,m*sizeof *order);
    double *area=ARENA_ALLOC(arena,m*sizeof *area),*sub=ARENA_ALLOC(arena,m*sizeof *sub);
    double *sep_sum=ARENA_ALLOC(arena,m*sizeof *sep_sum),*sep_max=ARENA_ALLOC(arena,m*sizeof *sep_max);
    for(size_t k=0;k<m;k++){disc[k]=SIZE_MAX;area[k]=g->run->charts[g->chart[k]].area3d;cursor[k]=first[k];}
    size_t clock=0,seen=0;
    for(size_t r=0;r<m;r++){
        if(disc[r]!=SIZE_MAX || removed[g->chart[r]])continue;
        size_t top=0,start=seen;
        disc[r]=low[r]=clock++;up[r]=SIZE_MAX;sub[r]=area[r];sep_sum[r]=sep_max[r]=0;stack[top++]=r;order[seen++]=r;
        while(top){
            size_t v=stack[top-1];
            if(cursor[v]<first[v+1]){
                size_t w=adj[cursor[v]++];
                if(disc[w]==SIZE_MAX){
                    disc[w]=low[w]=clock++;up[w]=v;sub[w]=area[w];sep_sum[w]=sep_max[w]=0;stack[top++]=w;order[seen++]=w;
                }else if(disc[w]<low[v])low[v]=disc[w];
            }else{
                top--;size_t p=up[v];
                if(p==SIZE_MAX)continue;
                if(low[v]<low[p])low[p]=low[v];
                sub[p]+=sub[v];
                if(low[v]>=disc[p]){sep_sum[p]+=sub[v];if(sub[v]>sep_max[p])sep_max[p]=sub[v];}
            }
        }
        double component=sub[r];
        for(size_t i=start;i<seen;i++){
            size_t v=order[i];double rest=component-area[v]-sep_sum[v],largest=sep_max[v];
            if(rest>largest)largest=rest;
            loss[v]=component-largest;
        }
    }
    Arena_restore(arena,mark);
}

/* Greedy weighted vertex cover of the conflict edges. A chart's weight is the
 * area its removal takes from its component: itself plus anything only it
 * connected. Charts marked in protect[] (certified in the input checkpoint)
 * are chosen only for conflicts between two of them: every conflict with a
 * newcomer is covered by newcomers first. Ties prefer charts owned by node
 * `prefer` (the core), then the lower id. Charts already in removed[] are forced. */
static int ahb_cover_scan(Arena_T arena,const AhbGraph *g,const AhbConflict *edge,size_t edges,
                          const size_t *owner,size_t prefer,const uint8_t *protect,uint8_t *removed)
{
    size_t nc=g->run->n_charts,live=0,n=0;Arena_Mark mark=Arena_save(arena);
    uint8_t *covered=ARENA_CALLOC(arena,edges?edges:1,1);
    for(size_t e=0;e<edges;e++){if(removed[edge[e].u] || removed[edge[e].v])covered[e]=1;else live++;}
    if(!live){Arena_restore(arena,mark);return 0;}
    size_t *parent=ARENA_ALLOC(arena,nc*sizeof *parent);
    size_t *index=ARENA_ALLOC(arena,nc*sizeof *index),*candidate=ARENA_ALLOC(arena,2*live*sizeof *candidate);
    for(size_t k=0;k<g->charts;k++)index[g->chart[k]]=SIZE_MAX;
    for(size_t e=0;e<edges;e++)if(!covered[e]){
        size_t end[2]={edge[e].u,edge[e].v};
        for(int d=0;d<2;d++)if(index[end[d]]==SIZE_MAX){index[end[d]]=n;candidate[n++]=end[d];}
    }
    double *cost=ARENA_ALLOC(arena,n*sizeof *cost);size_t *degree=ARENA_CALLOC(arena,n,sizeof *degree);
    for(size_t e=0;e<edges;e++)if(!covered[e]){degree[index[edge[e].u]]++;degree[index[edge[e].v]]++;}
    {
        double *loss=ARENA_ALLOC(arena,(g->charts?g->charts:1)*sizeof *loss);
        ahb_removal_costs(arena,g,removed,parent,loss);   /* parent: a run-chart scratch here */
        for(size_t j=0;j<n;j++)cost[j]=loss[parent[candidate[j]]];
    }
    for(int pass=protect?0:1;pass<2 && live;pass++)while(live){
        size_t pick=SIZE_MAX;
        for(size_t j=0;j<n;j++){
            if(!degree[j] || (!pass && protect[candidate[j]]))continue;
            if(pick==SIZE_MAX){pick=j;continue;}
            double x=cost[j]*(double)degree[pick],y=cost[pick]*(double)degree[j];
            if(x!=y){if(x<y)pick=j;continue;}
            int pj=owner && owner[candidate[j]]==prefer,pp=owner && owner[candidate[pick]]==prefer;
            if(pj!=pp){if(pj)pick=j;continue;}
            if(candidate[j]<candidate[pick])pick=j;
        }
        if(pick==SIZE_MAX)break; /* only conflicts between protected charts remain */
        size_t c=candidate[pick];removed[c]=1;
        for(size_t e=0;e<edges;e++){
            if(covered[e] || (edge[e].u!=c && edge[e].v!=c))continue;
            covered[e]=1;live--;degree[index[edge[e].u]]--;degree[index[edge[e].v]]--;
        }
    }
    Arena_restore(arena,mark);return 0;
}

/* The same greedy without its quadratic scans (hotfix 2026-10-06): the PHerc1203 z-tall bottom-up held one thread
 * for hours in ahb_cover <- ahb_judge <- ahb_fix_compute on one correction (engines coverfix+q1 and e21kq alike, the
 * same merge), because each pick re-scanned every candidate and every conflict edge. Here each candidate keeps its
 * live conflicts (incidence lists) and the next pick comes from a min-heap with lazy deletion, ordered exactly as
 * the scan orders (cost x degree cross-products, then the `prefer` owner, then the lower chart id): the same picks
 * (ahb_cover_scan is the selftest reference), O(E log E). */
typedef struct AhbCoverKey {size_t j,degree;} AhbCoverKey;

static int ahb_cover_before(const AhbCoverKey *a,const AhbCoverKey *b,const double *cost,const size_t *candidate,
                            const size_t *owner,size_t prefer)
{
    double x=cost[a->j]*(double)b->degree,y=cost[b->j]*(double)a->degree;
    if(x!=y)return x<y;
    int pa=owner && owner[candidate[a->j]]==prefer,pb=owner && owner[candidate[b->j]]==prefer;
    if(pa!=pb)return pa;
    return candidate[a->j]<candidate[b->j];
}

static void ahb_cover_push(AhbCoverKey *heap,size_t *n,AhbCoverKey key,const double *cost,const size_t *candidate,
                           const size_t *owner,size_t prefer)
{
    size_t i=(*n)++;heap[i]=key;
    while(i){
        size_t p=(i-1)/2;
        if(!ahb_cover_before(heap+i,heap+p,cost,candidate,owner,prefer))break;
        AhbCoverKey t=heap[i];heap[i]=heap[p];heap[p]=t;i=p;
    }
}

static AhbCoverKey ahb_cover_pop(AhbCoverKey *heap,size_t *n,const double *cost,const size_t *candidate,
                                 const size_t *owner,size_t prefer)
{
    AhbCoverKey top=heap[0];heap[0]=heap[--(*n)];size_t i=0;
    for(;;){
        size_t l=2*i+1,r=l+1,m=i;
        if(l<*n && ahb_cover_before(heap+l,heap+m,cost,candidate,owner,prefer))m=l;
        if(r<*n && ahb_cover_before(heap+r,heap+m,cost,candidate,owner,prefer))m=r;
        if(m==i)break;
        AhbCoverKey t=heap[i];heap[i]=heap[m];heap[m]=t;i=m;
    }
    return top;
}

static int ahb_cover(Arena_T arena,const AhbGraph *g,const AhbConflict *edge,size_t edges,
                     const size_t *owner,size_t prefer,const uint8_t *protect,uint8_t *removed)
{
    size_t nc=g->run->n_charts,live=0,n=0;Arena_Mark mark=Arena_save(arena);
    uint8_t *covered=ARENA_CALLOC(arena,edges?edges:1,1);
    for(size_t e=0;e<edges;e++){if(removed[edge[e].u] || removed[edge[e].v])covered[e]=1;else live++;}
    if(!live){Arena_restore(arena,mark);return 0;}
    size_t *parent=ARENA_ALLOC(arena,nc*sizeof *parent);
    size_t *index=ARENA_ALLOC(arena,nc*sizeof *index),*candidate=ARENA_ALLOC(arena,2*live*sizeof *candidate);
    for(size_t k=0;k<g->charts;k++)index[g->chart[k]]=SIZE_MAX;
    for(size_t e=0;e<edges;e++)if(!covered[e]){
        size_t end[2]={edge[e].u,edge[e].v};
        for(int d=0;d<2;d++)if(index[end[d]]==SIZE_MAX){index[end[d]]=n;candidate[n++]=end[d];}
    }
    double *cost=ARENA_ALLOC(arena,n*sizeof *cost);size_t *degree=ARENA_CALLOC(arena,n,sizeof *degree);
    for(size_t e=0;e<edges;e++)if(!covered[e]){degree[index[edge[e].u]]++;degree[index[edge[e].v]]++;}
    {
        double *loss=ARENA_ALLOC(arena,(g->charts?g->charts:1)*sizeof *loss);
        ahb_removal_costs(arena,g,removed,parent,loss);   /* parent: a run-chart scratch here */
        for(size_t j=0;j<n;j++)cost[j]=loss[parent[candidate[j]]];
    }
    size_t *first=ARENA_CALLOC(arena,n+1,sizeof *first),*fill=ARENA_CALLOC(arena,n?n:1,sizeof *fill);
    size_t *inc=ARENA_ALLOC(arena,2*live*sizeof *inc);
    for(size_t e=0;e<edges;e++)if(!covered[e]){first[index[edge[e].u]+1]++;first[index[edge[e].v]+1]++;}
    for(size_t j=0;j<n;j++)first[j+1]+=first[j];
    for(size_t e=0;e<edges;e++)if(!covered[e]){
        size_t a=index[edge[e].u],b=index[edge[e].v];
        inc[first[a]+fill[a]++]=e;inc[first[b]+fill[b]++]=e;
    }
    AhbCoverKey *heap=ARENA_ALLOC(arena,(n+2*live)*sizeof *heap);
    for(int pass=protect?0:1;pass<2 && live;pass++){
        size_t hn=0;
        for(size_t j=0;j<n;j++)if(degree[j] && (pass || !protect[candidate[j]])){
            AhbCoverKey key={j,degree[j]};ahb_cover_push(heap,&hn,key,cost,candidate,owner,prefer);
        }
        while(live && hn){   /* an empty heap in pass 0: only conflicts between protected charts remain */
            AhbCoverKey top=ahb_cover_pop(heap,&hn,cost,candidate,owner,prefer);
            if(!top.degree || top.degree!=degree[top.j])continue;   /* stale: a conflict was covered since */
            removed[candidate[top.j]]=1;
            for(size_t t=first[top.j];t<first[top.j+1];t++){
                size_t e=inc[t];
                if(covered[e])continue;
                covered[e]=1;live--;
                size_t a=index[edge[e].u],b=index[edge[e].v];degree[a]--;degree[b]--;
                size_t o=a==top.j?b:a;
                if(o!=top.j && degree[o] && (pass || !protect[candidate[o]])){
                    AhbCoverKey key={o,degree[o]};ahb_cover_push(heap,&hn,key,cost,candidate,owner,prefer);
                }
            }
        }
    }
    Arena_restore(arena,mark);return 0;
}

typedef struct AhbEval {
    int complete;
    size_t forced,seam_edges,contact_edges,contact_pairs,removed,components,parent_root;
    double violation,contact_area,parent_area,removed_area;
    size_t released;   /* failing seams released by the join phase: the parent needs one component */
} AhbEval;

static size_t ahb_conflicts(const AhbEval *e){return e->forced+e->seam_edges+e->contact_edges;}

/* Deterministic preference: a complete measurement, then the larger certified
 * parent, then fewer conflicts. No residual magnitude breaks a tie, so a
 * deadline-bounded solve cannot replace an equally good earlier state. */
static int ahb_better(const AhbEval *x,const AhbEval *y)
{
    if(x->complete!=y->complete)return x->complete>y->complete;
    if(x->parent_area!=y->parent_area)return x->parent_area>y->parent_area;
    return ahb_conflicts(x)<ahb_conflicts(y);
}

/* ---- the core's motion and local fields -------------------------------- */

/* The core's placement: optional reflection (u -> -u), then agp's proper
 * rigid motion (exactly agp_apply). */
typedef struct AhbMotion {AgpPose pose;int reflect,rigid;} AhbMotion;

/* agp's proper rigid motion of one point (out may alias in). */
static void ahb_pose_point(const AgpPose *p,const double in[2],double out[2])
{
    double dx=(in[0]-p->origin[0])-p->center[0],dy=(in[1]-p->origin[1])-p->center[1];
    out[0]=p->origin[0]+(p->cosine*dx-p->sine*dy+p->target[0]);
    out[1]=p->origin[1]+(p->sine*dx+p->cosine*dy+p->target[1]);
}

static void ahb_move(const AhbMotion *m,const double in[2],double out[2])
{
    double x[2]={m->reflect?-in[0]:in[0],in[1]};
    if(!m->rigid){out[0]=x[0];out[1]=x[1];return;}
    ahb_pose_point(&m->pose,x,out);
}

/* The exact bounds of a moved box: the image of its four corners. */
static void ahb_move_box(const AhbMotion *m,const double in[4],double out[4])
{
    out[0]=out[1]=DBL_MAX;out[2]=out[3]=-DBL_MAX;
    for(int k=0;k<4;k++){
        double p[2]={in[(k&1)?2:0],in[(k&2)?3:1]},q[2];ahb_move(m,p,q);
        if(q[0]<out[0])out[0]=q[0];
        if(q[1]<out[1])out[1]=q[1];
        if(q[0]>out[2])out[2]=q[0];
        if(q[1]>out[3])out[3]=q[1];
    }
}

/* A mini run over selected charts of the state and its field. */
typedef struct AhbLocal {
    AsmRun run;
    AsmField *field;
    size_t *global,*relation,charts;
    const uint8_t *releasable;   /* run-relation indexed: the state's join_marked, or NULL */
} AhbLocal;

static int ahb_index_order(const void *a,const void *b)
{
    size_t x=*(const size_t *)a,y=*(const size_t *)b;return x<y?-1:x>y;
}

/* chart[0..k) (run ids, ascending) become local charts 0..k-1. Charts owned
 * by core_node are placed by `motion`; override[c], when set, replaces a
 * chart's coordinates (already in the parent frame). The relations are every
 * required relation between two selected charts and their required cut
 * seams. local[] (nc-sized, SIZE_MAX outside) is filled for the selection;
 * ahb_local_clear restores it, also after a failure. */
static int ahb_local_build(Arena_T arena,const AhbState *s,const size_t *chart,size_t k,size_t core_node,
                           const AhbMotion *motion,double *const *override,size_t *local,int contacts,int threads,AhbLocal *out)
{
    const AsmRun *run=s->run;memset(out,0,sizeof *out);out->releasable=s->join_marked;
    out->global=ARENA_ALLOC(arena,(k?k:1)*sizeof *out->global);out->charts=k;
    for(size_t i=0;i<k;i++){local[chart[i]]=i;out->global[i]=chart[i];}
    size_t n=0;
    for(size_t i=0;i<k;i++){
        size_t c=chart[i];
        for(size_t j=s->rel_first[c];j<s->rel_first[c+1];j++){size_t o=ahb_other(run->rels+s->rel_list[j],c);if(c<o && local[o]!=SIZE_MAX)n++;}
        n+=s->cut_first[c+1]-s->cut_first[c];
    }
    out->relation=ARENA_ALLOC(arena,(n?n:1)*sizeof *out->relation);n=0;
    for(size_t i=0;i<k;i++){
        size_t c=chart[i];
        for(size_t j=s->rel_first[c];j<s->rel_first[c+1];j++){size_t o=ahb_other(run->rels+s->rel_list[j],c);if(c<o && local[o]!=SIZE_MAX)out->relation[n++]=s->rel_list[j];}
        for(size_t j=s->cut_first[c];j<s->cut_first[c+1];j++)out->relation[n++]=s->cut_rel[j];
    }
    if(n)qsort(out->relation,n,sizeof *out->relation,ahb_index_order);
    AsmRun *m=&out->run;m->arena=arena;m->continuity_ready=1;m->corr=run->corr;m->n_corr=m->cap_corr=run->n_corr;
    m->charts=ARENA_ALLOC(arena,(k?k:1)*sizeof *m->charts);m->n_charts=m->cap_charts=k;
    m->rels=ARENA_ALLOC(arena,(n?n:1)*sizeof *m->rels);m->n_rels=m->cap_rels=n;
    for(size_t i=0;i<n;i++){
        AsmRelation r=run->rels[out->relation[i]];
        r.a=(int32_t)local[(size_t)r.a];r.b=(int32_t)local[(size_t)r.b];m->rels[i]=r;
    }
    for(size_t i=0;i<k;i++){
        size_t c=chart[i];AsmChart *ch=m->charts+i;*ch=run->charts[c];
        ch->id=(int32_t)i;ch->placed=1;ch->placement_state=ASM_PLACE_ROOT;
        int core=motion && s->owner[c]==core_node;
        if(override && override[c])ch->placed_uv=override[c];
        else if(core){
            double *uv=ARENA_ALLOC(arena,2*ch->nv*sizeof *uv);
            for(size_t v=0;v<ch->nv;v++)ahb_move(motion,run->charts[c].placed_uv+2*v,uv+2*v);
            ch->placed_uv=uv;
        }
        if(core && motion->reflect)ch->flags^=ASM_CHART_MIRROR;
    }
    out->field=AsmField_new_local(arena,m,NULL,NULL);
    if(!out->field)return -1;
    if(contacts){
        if(AsmField_build_contacts(out->field))return -1;
        if(threads>0)AsmContacts_threads(out->field->contacts,threads);
    }
    return 0;
}

static void ahb_local_clear(const AhbLocal *L,size_t *local)
{
    for(size_t i=0;i<L->charts;i++)local[L->global[i]]=SIZE_MAX;
}

static size_t ahb_local_relation(const AhbLocal *L,size_t relation)
{
    size_t lo=0,hi=L->run.n_rels;
    while(lo<hi){size_t mid=lo+(hi-lo)/2;if(L->relation[mid]<relation)lo=mid+1;else hi=mid;}
    return lo<L->run.n_rels && L->relation[lo]==relation?lo:SIZE_MAX;
}

/* Boxes of two sides; every chart whose box meets a box of the other side
 * gets hit[chart]=1 (closed intervals, so touching counts). */
typedef struct AhbBox {double lo[2],hi[2];size_t chart;int side;} AhbBox;

static int ahb_box_order(const void *a,const void *b)
{
    const AhbBox *x=a,*y=b;
    if(x->lo[0]!=y->lo[0])return x->lo[0]<y->lo[0]?-1:1;
    if(x->side!=y->side)return x->side<y->side?-1:1;
    return x->chart<y->chart?-1:x->chart>y->chart;
}

static void ahb_overlap(Arena_T arena,AhbBox *box,size_t n,uint8_t *hit)
{
    Arena_Mark mark=Arena_save(arena);
    qsort(box,n,sizeof *box,ahb_box_order);
    size_t *active[2]={ARENA_ALLOC(arena,(n?n:1)*sizeof(size_t)),ARENA_ALLOC(arena,(n?n:1)*sizeof(size_t))},count[2]={0,0};
    for(size_t i=0;i<n;i++){
        const AhbBox *b=box+i;
        for(int d=0;d<2;d++){
            size_t keep=0;
            for(size_t j=0;j<count[d];j++)if(box[active[d][j]].hi[0]>=b->lo[0])active[d][keep++]=active[d][j];
            count[d]=keep;
        }
        int other=1-b->side;
        for(size_t j=0;j<count[other];j++){
            const AhbBox *o=box+active[other][j];
            if(o->lo[1]<=b->hi[1] && b->lo[1]<=o->hi[1]){hit[o->chart]=1;hit[b->chart]=1;}
        }
        active[b->side][count[b->side]++]=i;
    }
    Arena_restore(arena,mark);
}

/* ---- measurement --------------------------------------------------------- */

typedef struct AhbCollect {
    const AsmField *field;
    uint8_t *forced;
    AhbConflict *pair;
    size_t count,capacity;
    int failed;
} AhbCollect;

static void ahb_collect(void *context,size_t a,size_t b,double area)
{
    AhbCollect *c=context;
    size_t u=(size_t)c->field->face_chart[a],v=(size_t)c->field->face_chart[b];
    if(u==v){c->forced[u]=1;return;}
    if(u>v){size_t t=u;u=v;v=t;}
    if(c->count && c->pair[c->count-1].u==u && c->pair[c->count-1].v==v){c->pair[c->count-1].weight+=area;return;}
    if(c->count==c->capacity){
        size_t capacity=c->capacity?2*c->capacity:256;
        AhbConflict *grown=realloc(c->pair,capacity*sizeof *grown);
        if(!grown){c->failed=1;return;}
        c->pair=grown;c->capacity=capacity;
    }
    c->pair[c->count++]=(AhbConflict){u,v,area};
}

/* Everything the certificate measures in a local field: each chart's
 * original metric, each required seam (relation_pass per local relation),
 * and the complete material-contact walk. Conflict edges carry run ids.
 * `arena` is scratch restored by the caller; it must never own the field. */
typedef struct AhbMeasure {
    int complete;
    size_t seam_edges,contact_edges,edges,forced,contact_pairs,released;
    double contact_area,violation;
    AhbConflict *edge;
    uint8_t *forced_local,*relation_pass;
} AhbMeasure;

static int ahb_measure(Arena_T arena,const AhbLocal *L,AhbMeasure *m)
{
    const AsmField *f=L->field;size_t k=L->charts;memset(m,0,sizeof *m);
    m->forced_local=ARENA_CALLOC(arena,k?k:1,1);
    m->relation_pass=ARENA_CALLOC(arena,L->run.n_rels?L->run.n_rels:1,1);
    for(size_t i=0;i<k;i++)if(!apa_chart_metric(f,i))m->forced_local[i]=1;
    AhbConflict *seam=ARENA_ALLOC(arena,(f->n_seams?f->n_seams:1)*sizeof *seam);
    for(size_t i=0;i<f->n_seams;i++){
        const AsmFieldSeam *sm=f->seams+i;if(!sm->required)continue;
        size_t a=(size_t)sm->a,b=(size_t)sm->b;
        AsmSeamMeasure q;AsmField_seam(f,i,f->uv,&q);
        m->relation_pass[sm->relation]=(uint8_t)(q.pass!=0);
        if(q.pass)continue;
        /* A failing seam that only the join phase made required is released,
         * not a conflict: it fails as the optional seam it was, and the join
         * holds by the pair's passing seams (ahb_join_connected). Selection
         * reverts it to optional. */
        if(L->releasable && L->releasable[L->relation[sm->relation]] && sm->a!=sm->b){m->released++;continue;}
        m->violation+=1+fmax(0,(isfinite(q.rms)?q.rms:1e9)/ASM_SEAM_TOLERANCE_VOX-1);
        if(a==b){m->forced_local[a]=1;continue;}
        size_t ga=L->global[a],gb=L->global[b];
        seam[m->seam_edges++]=(AhbConflict){ga<gb?ga:gb,ga<gb?gb:ga,1};
    }
    AhbCollect collect={0};collect.field=f;collect.forced=m->forced_local;
    AsmContactStats stats={0};
    if(f->contacts){
        int walk=AsmContacts_measure(f->contacts,f->uv,NULL,ahb_collect,&collect,&stats);
        if(collect.failed){free(collect.pair);return -1;}
        if(walk || !stats.complete){free(collect.pair);return 0;}
    }
    m->complete=1;m->contact_pairs=stats.pairs;m->contact_area=stats.area;m->violation+=stats.area;
    for(size_t j=0;j<collect.count;j++){
        size_t ga=L->global[collect.pair[j].u],gb=L->global[collect.pair[j].v];
        collect.pair[j].u=ga<gb?ga:gb;collect.pair[j].v=ga<gb?gb:ga;
    }
    if(collect.count)qsort(collect.pair,collect.count,sizeof *collect.pair,ahb_conflict_order);
    m->edge=ARENA_ALLOC(arena,(m->seam_edges+collect.count+1)*sizeof *m->edge);
    for(size_t j=0;j<m->seam_edges;j++)m->edge[m->edges++]=seam[j];
    for(size_t j=0;j<collect.count;j++){
        if(m->contact_edges && m->edge[m->edges-1].u==collect.pair[j].u && m->edge[m->edges-1].v==collect.pair[j].v){
            m->edge[m->edges-1].weight+=collect.pair[j].weight;continue;
        }
        m->edge[m->edges++]=collect.pair[j];m->contact_edges++;
    }
    free(collect.pair);
    for(size_t i=0;i<k;i++)m->forced+=m->forced_local[i];
    return 0;
}

/* The two children of an attempt; chart lists ascending. */
typedef struct AhbUnion {
    size_t anchor,core;
    size_t *chart,charts;
} AhbUnion;

/* A measured state in run ids: what a judge needs, without the local field it
 * was measured in. A survey keeps the one its correction starts from. */
/* A join-phase rigid fit that stacks the core on the anchor: contact over
 * ASM_REPAIR_HIERARCHY_JOIN_STACKED of the smaller side. A join may eject only
 * a minor share (ahb_eject_ok), so no correction can make such a fit a join
 * (PHerc0139 10^3 r51: these attempts took 55% of the join phase's attempt
 * time, and no accepted join started from more than 989 vox^2 of contact). */
static int ahb_join_stacked(double anchor_area,double core_area,double contact_area,int join_phase)
{return join_phase && contact_area>ASM_REPAIR_HIERARCHY_JOIN_STACKED*fmin(anchor_area,core_area);}

/* A rigid fit stacked past ASM_REPAIR_HIERARCHY_STACKED_RIGID of the smaller
 * side is decided on its rigid state (both phases): its band solves did not
 * change the conflict set in the measured runs. */
static int ahb_stacked_rigid(double anchor_area,double core_area,double contact_area)
{return ASM_REPAIR_HIERARCHY_STACKED_RIGID>0 && contact_area>ASM_REPAIR_HIERARCHY_STACKED_RIGID*fmin(anchor_area,core_area);}

typedef struct AhbVerdict {
    Arena_T arena;                 /* owns the lists when kept by a plan; NULL otherwise */
    int complete;
    size_t seam_edges,contact_edges,contact_pairs;
    double contact_area,violation;
    AhbConflict *edge;size_t edges;
    size_t *forced,n_forced;       /* charts whose own obligations fail */
    size_t *failing,n_failing;     /* ascending relation ids measured failing */
    size_t *set,n_set;             /* the measured charts, ascending */
    size_t released;               /* failing seams released by the join phase (ahb_measure) */
} AhbVerdict;

static void ahb_verdict_free(AhbVerdict *v)
{
    if(v->arena)Arena_dispose(&v->arena);
    memset(v,0,sizeof *v);
}

/* Copies a local measurement into `arena` (the verdict's own arena is left
 * to the caller). */
static void ahb_verdict_take(Arena_T arena,const AhbLocal *L,const AhbMeasure *m,AhbVerdict *v)
{
    Arena_T keep=v->arena;memset(v,0,sizeof *v);v->arena=keep;
    v->complete=m->complete;v->seam_edges=m->seam_edges;v->contact_edges=m->contact_edges;v->contact_pairs=m->contact_pairs;
    v->contact_area=m->contact_area;v->violation=m->violation;v->edges=m->edges;v->released=m->released;
    v->edge=ARENA_ALLOC(arena,(m->edges?m->edges:1)*sizeof *v->edge);
    if(m->edges)memcpy(v->edge,m->edge,m->edges*sizeof *v->edge);
    v->forced=ARENA_ALLOC(arena,(L->charts?L->charts:1)*sizeof *v->forced);
    v->set=ARENA_ALLOC(arena,(L->charts?L->charts:1)*sizeof *v->set);
    for(size_t i=0;i<L->charts;i++){v->set[v->n_set++]=L->global[i];if(m->forced_local && m->forced_local[i])v->forced[v->n_forced++]=L->global[i];}
    v->failing=ARENA_ALLOC(arena,(L->run.n_rels?L->run.n_rels:1)*sizeof *v->failing);
    for(size_t i=0;i<L->run.n_rels;i++)if(m->relation_pass && !m->relation_pass[i])v->failing[v->n_failing++]=L->relation[i];
}

static int ahb_verdict_failing(const AhbVerdict *v,size_t relation)
{
    size_t lo=0,hi=v->n_failing;
    while(lo<hi){size_t mid=lo+(hi-lo)/2;if(v->failing[mid]<relation)lo=mid+1;else hi=mid;}
    return lo<v->n_failing && v->failing[lo]==relation;
}

/* Judge one state of the union from a measured verdict: relations the verdict
 * measured failing fail; every other relation passed in the previous state
 * and did not move. Conflicts are covered by the minimum-loss cover and the
 * components give the certified parent. conflict[], removed[], label[] are
 * indexed by run chart (only the union's entries are written). */
static int ahb_judge(Arena_T arena,const AhbState *s,const AhbUnion *U,const AhbVerdict *v,
                     const AhbConflict *extra,size_t n_extra,uint8_t *conflict,uint8_t *removed,size_t *label,AhbEval *e)
{
    const AsmRun *run=s->run;Arena_Mark mark=Arena_save(arena);int rc=-1;
    memset(e,0,sizeof *e);e->parent_root=SIZE_MAX;
    for(size_t k=0;k<U->charts;k++){size_t c=U->chart[k];conflict[c]=removed[c]=0;label[c]=SIZE_MAX;}
    if(!v->complete){Arena_restore(arena,mark);return 0;}
    e->complete=1;
    for(size_t i=0;i<v->n_forced;i++){size_t c=v->forced[i];removed[c]=conflict[c]=1;e->forced++;}
    size_t n_edges=v->edges+n_extra;
    AhbConflict *edge=ARENA_ALLOC(arena,(n_edges?n_edges:1)*sizeof *edge);
    if(v->edges)memcpy(edge,v->edge,v->edges*sizeof *edge);
    if(n_extra)memcpy(edge+v->edges,extra,n_extra*sizeof *edge);
    if(s->winding && ASM_WINDING_EJECT){
        /* the stacked-layer certificate: a fused wall pair is a conflict the cover resolves by ejecting the
         * cheaper of its two charts (v3) */
        int32_t *fp=ARENA_ALLOC(arena,2*ASM_WINDING_FUSED_CAP*sizeof *fp);AsmWindingVerdict wv;size_t nf=0;
        if(!AsmWinding_union_fused(s->winding,run,arena,U->chart,U->charts,s->owner,U->anchor,U->core,s->rel_first,s->rel_list,
                                   &wv,fp,ASM_WINDING_FUSED_CAP,s->duplicates,&nf) && nf){
            AhbConflict *grown=ARENA_ALLOC(arena,(n_edges+nf)*sizeof *grown);
            if(n_edges)memcpy(grown,edge,n_edges*sizeof *edge);
            for(size_t i=0;i<nf;i++){grown[n_edges+i].u=(size_t)fp[2*i];grown[n_edges+i].v=(size_t)fp[2*i+1];grown[n_edges+i].weight=1;}
            edge=grown;n_edges+=nf;n_extra+=nf;
        }
    }
    for(size_t k=0;k<n_edges;k++)conflict[edge[k].u]=conflict[edge[k].v]=1;
    e->seam_edges=v->seam_edges;e->contact_edges=v->contact_edges+n_extra;e->contact_pairs=v->contact_pairs;
    e->contact_area=v->contact_area;e->violation=v->violation;e->released=v->released;
    size_t cap=0;
    for(size_t k=0;k<U->charts;k++){size_t c=U->chart[k];cap+=s->rel_first[c+1]-s->rel_first[c];}
    size_t (*link)[2]=ARENA_ALLOC(arena,(cap?cap:1)*sizeof *link),links=0;
    for(size_t k=0;k<U->charts;k++){
        size_t c=U->chart[k];
        for(size_t j=s->rel_first[c];j<s->rel_first[c+1];j++){
            size_t r=s->rel_list[j],o=ahb_other(run->rels+r,c);
            if(o<c || (s->owner[o]!=U->anchor && s->owner[o]!=U->core))continue;
            if(!ahb_verdict_failing(v,r)){link[links][0]=c;link[links][1]=o;links++;}
        }
    }
    AhbGraph g={run,U->chart,U->charts,(const size_t (*)[2])link,links};
    if(ahb_cover(arena,&g,edge,n_edges,s->owner,U->core,s->incumbent,removed))goto done;
    size_t *parent=ARENA_ALLOC(arena,run->n_charts*sizeof *parent);double *sum=ARENA_ALLOC(arena,run->n_charts*sizeof *sum);
    e->parent_area=ahb_largest(&g,removed,parent,sum,label,&e->parent_root,&e->components);
    for(size_t k=0;k<U->charts;k++){size_t c=U->chart[k];if(removed[c]){e->removed++;e->removed_area+=run->charts[c].area3d;}}
    rc=0;
done:
    Arena_restore(arena,mark);return rc;
}

/* ---- one merge: rigid survey, then correction when needed ---------------- */

/* Thread-local work maps (run-chart indexed; kept all SIZE_MAX / zero). */
typedef struct AhbWork {size_t *local;uint8_t *mark;} AhbWork;

typedef struct AhbPlan {
    size_t x,y,anchor,core,interface,local_charts,local_faces;
    size_t origin; /* the round-start anchor; anchor may become its successor */
    size_t surveyed_wave; /* s->waves before the state its survey measured */
    int resurvey,refit;   /* survey again this wave; the pose came from a single-pair fit */
    int rigid_only;       /* stacked: the correction decides on the rigid state (ahb_stacked_rigid) */
    size_t fused;         /* fused wall layer pairs the survey found across the merge (the certificate) */
    AhbVerdict verdict;   /* the survey's measurement, kept when a correction follows */
    int status; /* 0 rigid certificate, 1 needs correction, 2 refused, 3 not attempted */
    const char *reason;
    AhbMotion motion;
    AhbEval eval;
    double seconds;
} AhbPlan;

/* Diagnostic capture: the attempt's best union state, never published. */
typedef struct AhbCapture {
    Arena_T arena;
    double *uv;
    uint8_t *member,*core,*removed;
    size_t nv;
    AhbEval eval;
    int reflected;
} AhbCapture;

static void ahb_order_pair(const AhbState *s,AhbPlan *p)
{
    size_t x=p->x,y=p->y;const AhbNode *nx=s->node+x,*ny=s->node+y;
    int x_anchor=nx->area>ny->area || (nx->area==ny->area && (nx->faces>ny->faces || (nx->faces==ny->faces && x<y)));
    p->anchor=x_anchor?x:y;p->core=x_anchor?y:x;
}

/* Current boxes of the union's charts: anchor charts as placed, core charts
 * under the motion, and moved charts from their override coordinates. */
static void ahb_current_box(const AhbState *s,const AhbPlan *p,double *const *override,size_t c,double out[4])
{
    const AsmChart *ch=s->run->charts+c;
    if(override && override[c]){ahb_bounds(override[c],ch->nv,out);return;}
    if(s->owner[c]==p->core){ahb_move_box(&p->motion,s->box+4*c,out);return;}
    memcpy(out,s->box+4*c,4*sizeof(double));
}

/* The rigid state's local charts: every interface endpoint and every chart
 * whose box meets a box of the other child. Returns the ascending list. */
static size_t ahb_rigid_set(Arena_T scratch,const AhbState *s,const AhbPlan *p,const AhbUnion *U,
                            double *const *override,uint8_t *mark,size_t *out)
{
    const AsmRun *run=s->run;Arena_Mark keep=Arena_save(scratch);
    for(size_t k=0;k<U->charts;k++){
        size_t c=U->chart[k];if(s->owner[c]!=p->core)continue;
        for(size_t j=s->rel_first[c];j<s->rel_first[c+1];j++){
            size_t o=ahb_other(run->rels+s->rel_list[j],c);
            if(s->owner[o]==p->anchor){mark[c]=1;mark[o]=1;}
        }
    }
    AhbBox *box=ARENA_ALLOC(scratch,(U->charts?U->charts:1)*sizeof *box);
    for(size_t k=0;k<U->charts;k++){
        size_t c=U->chart[k];double b[4];ahb_current_box(s,p,override,c,b);
        box[k]=(AhbBox){{b[0],b[1]},{b[2],b[3]},c,s->owner[c]==p->core};
    }
    ahb_overlap(scratch,box,U->charts,mark);
    size_t n=0;
    for(size_t k=0;k<U->charts;k++){size_t c=U->chart[k];if(mark[c]){out[n++]=c;mark[c]=0;}}
    Arena_restore(scratch,keep);return n;
}

static int ahb_union(Arena_T arena,const AhbState *s,size_t anchor,size_t core,AhbUnion *U)
{
    U->anchor=anchor;U->core=core;U->charts=s->node[anchor].charts+s->node[core].charts;
    U->chart=ARENA_ALLOC(arena,(U->charts?U->charts:1)*sizeof *U->chart);
    size_t n=ahb_node_charts(s,anchor,U->chart);n+=ahb_node_charts(s,core,U->chart+n);
    if(n!=U->charts)return -1;
    qsort(U->chart,U->charts,sizeof *U->chart,ahb_index_order);return 0;
}

/* One rigid pose of the core, measured on its rigid set into `v` (whose
 * arena the caller owns). `reuse` is the interface field built for the fit
 * (core reflected, not moved); when it holds exactly the rigid set, the pose
 * is applied to it in place instead of building the same field again.
 * Returns 0, -1 when the measurement ran out of memory, -2 when the field
 * could not be built. */
static int ahb_survey_measure(const AhbState *s,const AhbPlan *p,const AhbMotion *motion,const AhbUnion *U,AhbWork *w,
                              Arena_T arena,Arena_T scratch,int threads,AhbLocal *reuse,AhbVerdict *v,size_t *faces)
{
    AhbPlan q=*p;q.motion=*motion;*faces=0;
    size_t *set=ARENA_ALLOC(arena,(U->charts?U->charts:1)*sizeof *set),n=ahb_rigid_set(scratch,s,&q,U,NULL,w->mark,set);
    AhbLocal L;int built=-1;
    if(reuse && reuse->charts==n && !memcmp(reuse->global,set,n*sizeof *set)){
        AsmField *f=reuse->field;
        for(size_t i=0;i<reuse->charts;i++){
            size_t c=reuse->global[i];if(s->owner[c]!=p->core)continue;
            double *uv=f->uv+2*f->vertex_offset[i];
            for(size_t k=0;k<s->run->charts[c].nv;k++)ahb_pose_point(&motion->pose,uv+2*k,uv+2*k);
        }
        built=AsmField_build_contacts(f)?-1:0;
        if(!built && threads>0)AsmContacts_threads(f->contacts,threads);
        L=*reuse;
    }
    else built=ahb_local_build(arena,s,set,n,p->core,motion,NULL,w->local,1,threads,&L);
    int rc=built?-2:0;
    if(!built){
        AhbMeasure m;memset(&m,0,sizeof m);*faces=L.field->nf;
        if(ahb_measure(scratch,&L,&m))rc=-1;
        else ahb_verdict_take(v->arena,&L,&m,v);
    }
    ahb_local_clear(&L,w->local);return rc;
}

typedef struct AhbFitPair {size_t core,anchor;double mass;} AhbFitPair;

static int ahb_fit_pair_order(const void *a,const void *b)
{
    const AhbFitPair *x=a,*y=b;
    if(x->core!=y->core)return x->core<y->core?-1:1;
    return x->anchor<y->anchor?-1:x->anchor>y->anchor;
}

static int ahb_fit_pair_mass(const void *a,const void *b)
{
    const AhbFitPair *x=a,*y=b;
    if(x->mass!=y->mass)return x->mass>y->mass?-1:1;
    return ahb_fit_pair_order(a,b);
}

/* A join that released seams (ahb_measure) holds only by a passing
 * interface seam: the core's relations to the anchor, one of which the
 * verdict did not measure failing. */
static int ahb_join_connected(const AhbState *s,const AhbPlan *p,const AhbUnion *U,const AhbVerdict *v)
{
    const AsmRun *run=s->run;
    for(size_t k=0;k<U->charts;k++){
        size_t c=U->chart[k];if(s->owner[c]!=p->core)continue;
        for(size_t j=s->rel_first[c];j<s->rel_first[c+1];j++){
            size_t r=s->rel_list[j];
            if(s->owner[ahb_other(run->rels+r,c)]==p->anchor && !ahb_verdict_failing(v,r))return 1;
        }
    }
    return 0;
}

/* The rigid survey of one pair: interface parity, the interface fit, and the
 * rigid certificate where it can fail. When the least-squares fit over the
 * whole interface leaves conflicts, fits on single interface chart pairs are
 * tried too, heaviest first (ASM_REPAIR_HIERARCHY_SURVEY_FITS): one seam that
 * disagrees with the others fails every seam of a joint fit. Reads the state
 * only, so many run at once; `threads` is the contact-walk width inside this
 * survey and `wave` the last commit wave its state includes. A plan that
 * needs a correction keeps the measurement of its pose (p->verdict). */
static void ahb_survey(const AhbState *s,AhbPlan *p,AhbWork *w,double deadline,int threads,size_t wave)
{
    double started=ves_clock_sec();ahb_verdict_free(&p->verdict);ahb_order_pair(s,p);
    p->status=2;p->reason="parent_field_failed";p->interface=0;p->refit=0;p->rigid_only=0;p->surveyed_wave=wave;p->fused=0;
    memset(&p->eval,0,sizeof p->eval);memset(&p->motion,0,sizeof p->motion);p->local_charts=p->local_faces=0;
    if(ves_clock_sec()>=deadline){p->status=3;p->reason="deadline";p->seconds=0;return;}
    const AsmRun *run=s->run;
    Arena_T arena=Arena_new_sized((size_t)1<<22),scratch=Arena_new_sized((size_t)1<<20);
    AhbVerdict best;memset(&best,0,sizeof best);
    AhbUnion U;if(ahb_union(arena,s,p->anchor,p->core,&U)){p->reason="node_list";goto done;}
    size_t agree=0,disagree=0,ends=0,pairs=0;
    size_t *end=ARENA_ALLOC(arena,U.charts*sizeof *end);
    AhbFitPair *pair=NULL;
    for(size_t k=0;k<U.charts;k++){
        size_t c=U.chart[k];if(s->owner[c]!=p->core)continue;
        for(size_t j=s->rel_first[c];j<s->rel_first[c+1];j++)if(s->owner[ahb_other(run->rels+s->rel_list[j],c)]==p->anchor)p->interface++;
    }
    pair=ARENA_ALLOC(arena,(p->interface?p->interface:1)*sizeof *pair);
    for(size_t k=0;k<U.charts;k++){
        size_t c=U.chart[k];if(s->owner[c]!=p->core)continue;
        for(size_t j=s->rel_first[c];j<s->rel_first[c+1];j++){
            const AsmRelation *r=run->rels+s->rel_list[j];size_t o=ahb_other(r,c);
            if(s->owner[o]!=p->anchor)continue;
            int mirrored=!!((run->charts[c].flags^run->charts[o].flags)&ASM_CHART_MIRROR);
            if(mirrored==!!(r->flags&ASM_REL_PARITY))agree++;else disagree++;
            w->mark[c]=w->mark[o]=1;pair[pairs++]=(AhbFitPair){c,o,fmax(0,r->seam_len)};
        }
    }
    for(size_t k=0;k<U.charts;k++){size_t c=U.chart[k];if(w->mark[c]){end[ends++]=c;w->mark[c]=0;}}
    if(!p->interface){p->reason="no_required_interface";goto done;}
    if(agree && disagree){p->reason="contradictory_interface_parity";goto done;}
    if(s->winding){
        /* the stacked-layer certificate: two charts relate measured one wrap apart along the normal must stay a
         * turn apart along the union's seams; it needs no field, so a fused union is refused before any fit */
        AsmWindingVerdict wv;
        if(!AsmWinding_union(s->winding,run,scratch,U.chart,U.charts,s->owner,p->anchor,p->core,s->rel_first,s->rel_list,&wv)){
            /* wrap-crossing interface seams (wv.cycles) are left to the seam and contact certificates; v3: a fused
             * merge goes to correction, where ahb_judge carries the fused pairs as conflicts */
            if(wv.fused && !ASM_WINDING_EJECT){p->reason="refused_stacked_layers";goto done;}
            p->fused=wv.fused+(s->duplicates?wv.double_surface:0);
        }
    }
    if(pairs){
        size_t merged=0;qsort(pair,pairs,sizeof *pair,ahb_fit_pair_order);
        for(size_t k=0;k<pairs;k++){
            if(merged && !ahb_fit_pair_order(pair+merged-1,pair+k))pair[merged-1].mass+=pair[k].mass;
            else pair[merged++]=pair[k];
        }
        pairs=merged;qsort(pair,pairs,sizeof *pair,ahb_fit_pair_mass);
    }
    p->motion.reflect=disagree>0;p->motion.rigid=0;
    AhbMotion reflect=p->motion;
    AhbLocal L1;int built=ahb_local_build(arena,s,end,ends,p->core,&p->motion,NULL,w->local,0,0,&L1);
    int fit=0;AgpPose pose;memset(&pose,0,sizeof pose);
    if(!built){
        uint8_t *lc=ARENA_CALLOC(arena,L1.charts?L1.charts:1,1),*la=ARENA_CALLOC(arena,L1.charts?L1.charts:1,1);
        for(size_t i=0;i<L1.charts;i++){if(s->owner[L1.global[i]]==p->core)lc[i]=1;else la[i]=1;}
        fit=agp_fit(L1.field,lc,la,&pose);
    }
    ahb_local_clear(&L1,w->local);
    if(built){p->reason="parent_field_failed";goto done;}
    if(!fit){p->reason="source_interface_fit";goto done;}
    p->motion.pose=pose;p->motion.rigid=1;
    best.arena=Arena_new_sized((size_t)1<<16);size_t best_faces=0;
    int measured=ahb_survey_measure(s,p,&p->motion,&U,w,arena,scratch,threads,&L1,&best,&best_faces);
    p->local_faces=best_faces;
    if(measured==-2){p->reason="parent_field_failed";goto done;}
    if(measured==-1){p->status=1;p->reason="needs_correction";goto done;}
    if(!best.complete){p->reason="incomplete_contacts";goto done;}
    size_t conflicts=best.edges+best.n_forced+p->fused;
    /* Single-pair fits address seams that disagree; a pose change cannot
     * clear a chart's own metric failure, and contacts alone go to the
     * correction. */
    for(size_t t=0;(conflicts || best.released) && (best.seam_edges || best.released) && pairs>1 && t<pairs && t<ASM_REPAIR_HIERARCHY_SURVEY_FITS && ves_clock_sec()<deadline;t++){
        size_t two[2]={pair[t].core<pair[t].anchor?pair[t].core:pair[t].anchor,pair[t].core<pair[t].anchor?pair[t].anchor:pair[t].core};
        AhbLocal L2;if(ahb_local_build(arena,s,two,2,p->core,&reflect,NULL,w->local,0,0,&L2)){ahb_local_clear(&L2,w->local);continue;}
        uint8_t lc[2]={0,0},la[2]={0,0};
        for(size_t i=0;i<2;i++){if(s->owner[L2.global[i]]==p->core)lc[i]=1;else la[i]=1;}
        AgpPose single;memset(&single,0,sizeof single);int ok=agp_fit(L2.field,lc,la,&single);
        ahb_local_clear(&L2,w->local);
        if(!ok)continue;
        AhbMotion motion=reflect;motion.pose=single;motion.rigid=1;
        AhbVerdict trial;memset(&trial,0,sizeof trial);trial.arena=Arena_new_sized((size_t)1<<16);size_t faces=0;
        if(ahb_survey_measure(s,p,&motion,&U,w,arena,scratch,threads,NULL,&trial,&faces) || !trial.complete){ahb_verdict_free(&trial);continue;}
        size_t count=trial.edges+trial.n_forced;
        /* Released seams (the join phase) are failures a refit may clear too. */
        if(count<conflicts || (count==conflicts && (trial.released<best.released || (trial.released==best.released && trial.violation<best.violation)))){
            ahb_verdict_free(&best);best=trial;best_faces=faces;p->motion=motion;conflicts=count;p->refit=1;
        }
        else ahb_verdict_free(&trial);
    }
    p->local_charts=best.n_set;p->local_faces=best_faces;
    p->eval.complete=1;p->eval.forced=best.n_forced;p->eval.seam_edges=best.seam_edges;p->eval.contact_edges=best.contact_edges;
    p->eval.contact_pairs=best.contact_pairs;p->eval.contact_area=best.contact_area;p->eval.violation=best.violation;
    p->eval.parent_area=s->node[p->anchor].area+s->node[p->core].area;p->eval.released=best.released;
    if(!conflicts && best.released && !ahb_join_connected(s,p,&U,&best)){p->status=2;p->reason="refused_seam";}
    else if(conflicts && ahb_join_stacked(s->node[p->anchor].area,s->node[p->core].area,best.contact_area,s->no_eject)){p->status=2;p->reason="refused_stacked";}
    else if(conflicts){
        p->status=1;p->reason="needs_correction";p->verdict=best;memset(&best,0,sizeof best);
        p->rigid_only=ahb_stacked_rigid(s->node[p->anchor].area,s->node[p->core].area,p->verdict.contact_area);
    }
    else{p->status=0;p->reason="certified_parent";}
done:
    ahb_verdict_free(&best);
    p->seconds=ves_clock_sec()-started;
    Arena_dispose(&scratch);Arena_dispose(&arena);
}

/* A rigid certificate: the core joins the anchor unchanged in shape. */
static size_t ahb_publish_rigid(AhbState *s,const AhbPlan *p)
{
    if(ahb_reserve(s,s->nodes+1))return SIZE_MAX;
    size_t n=s->nodes++,x=p->x<p->y?p->x:p->y,y=p->x<p->y?p->y:p->x;
    AhbNode *A=s->node+p->anchor,*B=s->node+p->core;
    s->node[n]=(AhbNode){{x,y},SIZE_MAX,A->head,B->tail,A->charts+B->charts,A->faces+B->faces,
        1+(A->level>B->level?A->level:B->level),s->attempts,AHB_PARENT,A->area+B->area};
    s->frame[n]=s->frame[p->anchor];s->refused_frame[n]=SIZE_MAX;
    size_t c=A->head;
    for(size_t k=0;k<A->charts;k++){
        s->owner[c]=n;s->run->charts[c].placement_group=(int32_t)n;
        if(c==A->tail)break;
        c=s->next[c];
    }
    size_t tail=A->tail;c=B->head;
    for(size_t k=0;k<B->charts;k++){
        AsmChart *ch=s->run->charts+c;
        for(size_t v=0;v<ch->nv;v++){double q[2];ahb_move(&p->motion,ch->placed_uv+2*v,q);ch->placed_uv[2*v]=q[0];ch->placed_uv[2*v+1]=q[1];}
        if(p->motion.reflect)ch->flags^=ASM_CHART_MIRROR;
        s->owner[c]=n;ch->placement_group=(int32_t)n;ahb_chart_box(s,c);ahb_note(s,c);
        if(c==B->tail)break;
        c=s->next[c];
    }
    s->next[tail]=B->head;A->parent=B->parent=n;
    s->roots--;s->merges++;if(s->node[n].area>s->merged_area)s->merged_area=s->node[n].area;
    return n;
}

/* A corrected state: moved charts take their override coordinates, other core
 * charts the motion; ejected charts keep their certified coordinates and flags. */
static size_t ahb_publish(AhbState *s,Arena_T scratch,const AhbUnion *U,const AhbPlan *p,double *const *override,
                          const uint8_t *removed,const size_t *label,size_t parent_root,size_t *remnants)
{
    AsmRun *run=s->run;size_t components=0,removals=0;
    for(size_t k=0;k<U->charts;k++){size_t c=U->chart[k];if(removed[c])removals++;else if(label[c]==c)components++;}
    if(!components || parent_root==SIZE_MAX || ahb_reserve(s,s->nodes+components+removals))return SIZE_MAX;
    size_t x=p->x<p->y?p->x:p->y,y=p->x<p->y?p->y:p->x;
    size_t base=s->nodes,parent=base,following=base+1,level=s->node[x].level>s->node[y].level?s->node[x].level:s->node[y].level;
    size_t *node_of=ARENA_ALLOC(scratch,run->n_charts*sizeof *node_of);
    node_of[parent_root]=parent;
    for(size_t k=0;k<U->charts;k++){size_t c=U->chart[k];if(!removed[c] && label[c]==c && c!=parent_root)node_of[c]=following++;}
    for(size_t k=0;k<U->charts;k++){size_t c=U->chart[k];if(removed[c])node_of[c]=following++;}
    for(size_t n=base;n<following;n++){
        size_t kind=n==parent?AHB_PARENT:n<base+components?AHB_REMNANT:AHB_EJECTED;
        s->node[n]=(AhbNode){{x,y},SIZE_MAX,SIZE_MAX,SIZE_MAX,0,0,
            kind==AHB_PARENT?level+1:kind==AHB_REMNANT?level:0,s->attempts,kind,0};
        s->frame[n]=s->frame[p->anchor];s->refused_frame[n]=SIZE_MAX;
    }
    for(size_t k=0;k<U->charts;k++){
        size_t c=U->chart[k],n=removed[c]?node_of[c]:node_of[label[c]];
        AhbNode *node=s->node+n;AsmChart *ch=run->charts+c;int core=s->owner[c]==p->core;
        if(!node->charts)node->head=c;else s->next[node->tail]=c;
        node->tail=c;s->next[c]=SIZE_MAX;node->charts++;node->faces+=ch->nf;node->area+=ch->area3d;
        s->owner[c]=n;ch->placement_group=(int32_t)n;if(removed[c] && core)s->frame[n]=s->frame[p->core];
        if(removed[c] || n!=parent || core || override[c])ahb_note(s,c);
        if(removed[c])continue;
        if(override[c])memcpy(ch->placed_uv,override[c],2*ch->nv*sizeof(double));
        else if(core)for(size_t v=0;v<ch->nv;v++){double q[2];ahb_move(&p->motion,ch->placed_uv+2*v,q);ch->placed_uv[2*v]=q[0];ch->placed_uv[2*v+1]=q[1];}
        if(core && p->motion.reflect)ch->flags^=ASM_CHART_MIRROR;
        if(core || override[c])ahb_chart_box(s,c);
    }
    s->nodes=following;s->node[x].parent=s->node[y].parent=parent;
    s->roots=s->roots+(following-base)-2;s->merges++;s->ejected+=removals;
    if(s->node[parent].area>s->merged_area)s->merged_area=s->node[parent].area;
    *remnants=components-1;return parent;
}

static void ahb_refuse(AhbState *s,size_t x,size_t y,const char *reason,int terminal,int limited,double seconds,
                       const AhbEval *e,double larger)
{
    AhbRefusal *r=ahb_refusal_add(s,x<y?x:y,x<y?y:x);
    r->attempt=s->attempts;r->terminal=(uint64_t)!!terminal;r->seconds=seconds;r->larger_area=larger;
    r->limited=(uint64_t)!!limited;r->level=s->budget_level;
    r->conflicts=e?ahb_conflicts(e):0;r->ejectable=e?e->removed:0;
    r->violation=e?e->violation:INFINITY;r->parent_area=e?e->parent_area:0;
    snprintf(r->reason,sizeof r->reason,"%s",reason);
}

typedef struct AhbOutcome {
    int accepted,terminal,limited,stalled;
    const char *reason;
    size_t levels,band_max,parent,remnants;
    AhbEval rigid,best;
} AhbOutcome;

/* Breadth-first hops through the union's required relations. */
static size_t ahb_band(const AhbState *s,const AhbUnion *U,const uint8_t *seed,size_t hops,size_t *depth,size_t *queue)
{
    const AsmRun *run=s->run;size_t head=0,tail=0,inside=0;
    for(size_t k=0;k<U->charts;k++){size_t c=U->chart[k];depth[c]=SIZE_MAX;if(seed[c]){depth[c]=0;queue[tail++]=c;}}
    while(head<tail){
        size_t c=queue[head++];if(depth[c]>=hops)continue;
        for(size_t j=s->rel_first[c];j<s->rel_first[c+1];j++){
            size_t o=ahb_other(run->rels+s->rel_list[j],c);
            if(depth[o]!=SIZE_MAX || (s->owner[o]!=U->anchor && s->owner[o]!=U->core))continue;
            depth[o]=depth[c]+1;queue[tail++]=o;
        }
    }
    for(size_t k=0;k<U->charts;k++)inside+=depth[U->chart[k]]!=SIZE_MAX;
    return inside;
}

/* A correction's result, held from its computation (concurrent with the other
 * corrections of its wave) to its serial publication. Union-indexed; all of
 * it lives in its own arena. */
typedef struct AhbFix {
    Arena_T arena;
    AhbUnion U;
    double **uv;                 /* [U.charts] coordinates of moved charts, else NULL */
    uint8_t *removed,*conflict;  /* [U.charts] the best state's cover and conflict charts */
    size_t *label;               /* [U.charts] root chart of each chart's component */
    AhbOutcome out;              /* an early exit's reason, or the ladder's levels and states */
    double seconds;
    size_t *touched,n_touched;   /* every chart of the union that entered one of its local fields */
    int computed,cut_short;
    int rigid_only;              /* decided on the rigid state (no band solves) */
} AhbFix;

static void ahb_fix_free(AhbFix *fix)
{
    if(fix->arena)Arena_dispose(&fix->arena);
    memset(fix,0,sizeof *fix);
}

/* A correction's allowance: ASM_REPAIR_HIERARCHY_MIN_SEC plus
 * ASM_REPAIR_HIERARCHY_SEC_PER_MFACE per million faces of its first band's
 * field, times 4 per escalation level. In the join phase the base allowance is
 * capped at ASM_REPAIR_HIERARCHY_JOIN_ATTEMPT_SEC: a commit wave ends with its
 * slowest correction, and on PHerc0139 10^3 (r55) all 819 accepted joins took
 * at most 15.2 s while 49 refusals ran 20-128 s (2,259 s) on fields of up to
 * two million faces and held their waves. A capped refusal is budget-limited,
 * so the escalation retries it at 4x and 16x once the joins converge. */
static double ahb_allowance(const AhbState *s,size_t faces)
{
    double base=s->min_seconds+s->seconds_per_mface*(double)faces/1e6;
    if(s->no_eject)base=fmin(base,ASM_REPAIR_HIERARCHY_JOIN_ATTEMPT_SEC);
    return (double)((size_t)1<<(2*s->budget_level))*base;
}

/* Joint correction of a pair whose rigid certificate failed: widening bands
 * (1, 2, 4, ... hops) around the best state's conflicts, both sides movable,
 * in a local field of the band, its seam neighbours and every chart whose box
 * meets the band; the rest of the union is fixed and verified by boxes.
 * Reads the state only and writes only its own arenas and the thread's work
 * maps, so the corrections of disjoint unions run concurrently. */
static void ahb_fix_compute(const AhbState *s,const AhbPlan *p,AhbWork *w,double deadline,int threads,AhbFix *fix)
{
    const AsmRun *run=s->run;size_t nc=run->n_charts;double started=ves_clock_sec();
    memset(fix,0,sizeof *fix);AhbOutcome *out=&fix->out;out->rigid=out->best=p->eval;out->parent=SIZE_MAX;
    if(started>=deadline){out->reason="deadline";return;}
    fix->arena=Arena_new_sized((size_t)1<<16);
    Arena_T arena=Arena_new_sized((size_t)1<<22),scratch=Arena_new_sized((size_t)1<<20),level=NULL;
    AhbUnion U;if(ahb_union(fix->arena,s,p->anchor,p->core,&U)){out->reason="node_list";out->terminal=1;goto done;}
    double **override=ARENA_ALLOC(arena,nc*sizeof *override);
    uint8_t *conflict=ARENA_ALLOC(arena,nc),*removed=ARENA_ALLOC(arena,nc),*best_conflict=ARENA_ALLOC(arena,nc);
    uint8_t *best_removed=ARENA_ALLOC(arena,nc),*in_band=ARENA_ALLOC(arena,nc);
    size_t *label=ARENA_ALLOC(arena,nc*sizeof *label),*best_label=ARENA_ALLOC(arena,nc*sizeof *best_label);
    size_t *depth=ARENA_ALLOC(arena,nc*sizeof *depth),*queue=ARENA_ALLOC(arena,U.charts*sizeof *queue);
    size_t *local2=ARENA_ALLOC(arena,nc*sizeof *local2),*set=ARENA_ALLOC(arena,U.charts*sizeof *set);
    uint8_t *seen=ARENA_CALLOC(arena,nc,1);
    for(size_t k=0;k<U.charts;k++){size_t c=U.chart[k];override[c]=NULL;local2[c]=SIZE_MAX;in_band[c]=0;}
    AhbEval best;AhbLocal L;AhbMeasure m;memset(&best,0,sizeof best);memset(&m,0,sizeof m);
    AprWorkspace workspace={0};workspace.measured=apr_process_bytes(&workspace.entry);
    AsmRepairOpts base;AsmRepair_defaults(&base);base.workspace=&workspace;base.compact=1;base.patch_bytes=ASM_REPAIR_HIERARCHY_BYTES;
    /* The rigid state, judged over the whole union: from the survey's own
     * measurement when the plan kept it (ahb_stale confirmed nothing it
     * measured has changed since), else measured here. */
    size_t n=0;int capped=0,bad=0; /* capped: a level's allowance was cut by the global deadline */
    if(p->verdict.arena){
        for(size_t i=0;i<p->verdict.n_set;i++)seen[p->verdict.set[i]]=1;
        bad=ahb_judge(scratch,s,&U,&p->verdict,NULL,0,conflict,removed,label,&best);
    }else{
        n=ahb_rigid_set(scratch,s,p,&U,override,w->mark,set);
        level=Arena_new_sized((size_t)1<<24);
        if(ahb_local_build(level,s,set,n,p->core,&p->motion,override,w->local,1,threads,&L)){
            ahb_local_clear(&L,w->local);out->reason="parent_field_failed";out->terminal=1;goto done;
        }
        for(size_t i=0;i<n;i++)seen[set[i]]=1;
        AhbVerdict v0;memset(&v0,0,sizeof v0);
        bad=ahb_measure(scratch,&L,&m);
        if(!bad){ahb_verdict_take(scratch,&L,&m,&v0);bad=ahb_judge(scratch,s,&U,&v0,NULL,0,conflict,removed,label,&best);}
        ahb_local_clear(&L,w->local);Arena_dispose(&level);level=NULL;
    }
    if(bad){out->reason="evaluation_memory";goto done;}
    if(!best.complete){out->reason="incomplete_contacts";out->terminal=1;goto done;}
    out->rigid=best;
    for(size_t k=0;k<U.charts;k++){size_t c=U.chart[k];best_conflict[c]=conflict[c];best_removed[c]=removed[c];best_label[c]=label[c];}
    size_t hops=1,previous=0;int last=0;
    double stop=0; /* the correction's one budget, sized by its first band's field */
    fix->rigid_only=p->rigid_only;
    while(ahb_conflicts(&best) && !last && !p->rigid_only && ves_clock_sec()<(stop>0?stop:deadline)){
        size_t band=0;ahb_band(s,&U,best_conflict,hops+1,depth,queue);
        for(size_t k=0;k<U.charts;k++){size_t c=U.chart[k];in_band[c]=(uint8_t)(depth[c]<=hops);band+=in_band[c];}
        last=band==U.charts || 2*hops>ASM_REPAIR_HIERARCHY_BAND_HOPS;
        if(band==previous && !last){hops*=2;continue;}
        previous=band;if(band>out->band_max)out->band_max=band;
        /* Local field: the band, its seam neighbours and every chart whose
         * current box meets a band chart's current box. */
        {
            Arena_Mark keep=Arena_save(scratch);
            AhbBox *box=ARENA_ALLOC(scratch,U.charts*sizeof *box);
            for(size_t k=0;k<U.charts;k++){
                size_t c=U.chart[k];double b[4];ahb_current_box(s,p,override,c,b);
                box[k]=(AhbBox){{b[0],b[1]},{b[2],b[3]},c,in_band[c]?0:1};
            }
            ahb_overlap(scratch,box,U.charts,w->mark);
            n=0;
            for(size_t k=0;k<U.charts;k++){size_t c=U.chart[k];if(depth[c]!=SIZE_MAX || w->mark[c])set[n++]=c;w->mark[c]=0;}
            Arena_restore(scratch,keep);
        }
        level=Arena_new_sized((size_t)1<<24);
        if(ahb_local_build(level,s,set,n,p->core,&p->motion,override,w->local,1,threads,&L)){
            ahb_local_clear(&L,w->local);Arena_dispose(&level);level=NULL;break;
        }
        for(size_t i=0;i<n;i++)seen[set[i]]=1;
        uint8_t *fixed=ARENA_CALLOC(level,L.charts?L.charts:1,1);size_t fixed_count=0;
        for(size_t i=0;i<L.charts;i++){fixed[i]=(uint8_t)!in_band[L.global[i]];fixed_count+=fixed[i];}
        /* One budget per correction, sized by its first band's field: the
         * first level may use all of it (a band's setup and fitting must not
         * starve its clearance), a wider level only what remains. Per-level
         * budgets let one 5-level ladder run 494 s and hold its whole wave
         * (PHerc0139 10^3, 2026-09-26). Contact-only conflicts are cleared
         * before fitting, as admission does. */
        double now=ves_clock_sec();
        if(!(stop>0)){
            stop=now+ahb_allowance(s,L.field->nf);if(stop>=deadline){stop=deadline;capped=1;}
        }
        double level_stop=stop;
        AsmRepairOpts opts=base;opts.deadline=level_stop;opts.threads=threads>0?threads:1;
        opts.iterations=opts.clearance_iterations=ASM_REGION_REFINE_ITERATIONS;opts.closure_iterations=0;
        opts.regional=opts.admission=opts.source_trials=0;opts.admission_incident_sources=1;opts.finish_clearance=1;
        opts.pose_iterations=ASM_REPAIR_LOOP_POSE_ITERATIONS;opts.pose_seconds=.25*(level_stop-now);
        opts.fixed_charts=fixed_count?fixed:NULL;opts.clearance_first=best.contact_edges && !best.seam_edges && !best.forced;
        /* A phase that stops making material progress ends early (most
         * 21^3 corrections that ran to their deadline had stalled).
         * Escalated retries buy time for corrections still progressing, so
         * they keep the rule too: on 2026-10-04/05 the escalation levels
         * (no rule) took 990 of 1,586 s for 2 of 1,976 merges (PHerc1203
         * 8x5x6), 21,168 attempt-seconds for 29 merges (PHerc0343 12x10x12)
         * and 382,193 for 102 merges (dragon 21x10x12): stalled retries ran
         * to their 4x / 16x deadlines. */
        opts.stall_steps=ASM_REPAIR_HIERARCHY_STALL_STEPS;opts.stall_ratio=ASM_REPAIR_HIERARCHY_STALL_RATIO;
        if(!apr_workspace_check(&base,apr_workspace_estimate(L.field->nv,L.field->nf,L.field->n_witness,L.charts))){
            ahb_local_clear(&L,w->local);Arena_dispose(&level);level=NULL;
            if(!out->levels){out->reason="workspace_memory";goto done;}
            break;
        }
        AsmRepairStats stats={0};int solved=apr_solve(L.field,&opts,&stats);out->levels++;
        if(stats.deadline_reached)out->limited=1;
        if(stats.stall_stops)out->stalled=1;
        if(solved<0){ahb_local_clear(&L,w->local);Arena_dispose(&level);level=NULL;break;}
        AhbEval trial;int failed=ahb_measure(scratch,&L,&m);
        /* Verification: a moved band chart must not reach any chart of the
         * union outside this local field. */
        AhbConflict *extra=NULL;size_t n_extra=0;
        if(!failed && m.complete){
            Arena_Mark keep=Arena_save(scratch);
            AhbBox *box=ARENA_ALLOC(scratch,U.charts*sizeof *box);size_t nb=0,outside=0;
            for(size_t i=0;i<L.charts;i++){
                size_t c=L.global[i];if(!in_band[c])continue;
                double b[4];ahb_bounds(L.field->uv+2*L.field->vertex_offset[i],run->charts[c].nv,b);
                box[nb++]=(AhbBox){{b[0],b[1]},{b[2],b[3]},c,0};
            }
            for(size_t k=0;k<U.charts;k++){
                size_t c=U.chart[k];if(w->local[c]!=SIZE_MAX)continue;
                double b[4];ahb_current_box(s,p,override,c,b);box[nb++]=(AhbBox){{b[0],b[1]},{b[2],b[3]},c,1};outside++;
            }
            if(outside)ahb_overlap(scratch,box,nb,w->mark);
            size_t nv_=0;
            for(size_t k=0;k<U.charts;k++){size_t c=U.chart[k];if(w->mark[c]){queue[nv_++]=c;w->mark[c]=0;}}
            Arena_restore(scratch,keep);
            if(nv_){
                double **moved=ARENA_ALLOC(level,nc*sizeof *moved);
                for(size_t k=0;k<nv_;k++){
                    size_t c=queue[k];moved[c]=override[c];
                    if(w->local[c]!=SIZE_MAX)moved[c]=L.field->uv+2*L.field->vertex_offset[w->local[c]];
                }
                AhbLocal V;
                for(size_t i=0;i<nv_;i++)seen[queue[i]]=1;
                if(!ahb_local_build(level,s,queue,nv_,p->core,&p->motion,moved,local2,1,threads,&V)){
                    AhbMeasure vm;
                    if(!ahb_measure(scratch,&V,&vm) && vm.complete){
                        extra=ARENA_ALLOC(level,(vm.contact_edges?vm.contact_edges:1)*sizeof *extra);
                        for(size_t j=vm.seam_edges;j<vm.edges;j++){
                            const AhbConflict *e=vm.edge+j;
                            if(in_band[e->u]!=in_band[e->v] && (w->local[e->u]==SIZE_MAX || w->local[e->v]==SIZE_MAX))extra[n_extra++]=*e;
                        }
                    }else failed=1;
                }else failed=1;
                ahb_local_clear(&V,local2);
            }
        }
        int improved=0;
        AhbVerdict lv;memset(&lv,0,sizeof lv);if(!failed)ahb_verdict_take(scratch,&L,&m,&lv);
        if(!failed && !ahb_judge(scratch,s,&U,&lv,extra,n_extra,conflict,removed,label,&trial) && ahb_better(&trial,&best)){
            best=trial;improved=1;
            for(size_t k=0;k<U.charts;k++){size_t c=U.chart[k];best_conflict[c]=conflict[c];best_removed[c]=removed[c];best_label[c]=label[c];}
            for(size_t i=0;i<L.charts;i++){
                size_t c=L.global[i];if(!in_band[c])continue;
                size_t count=2*run->charts[c].nv;double *copy=ARENA_ALLOC(fix->arena,count*sizeof *copy);
                memcpy(copy,L.field->uv+2*L.field->vertex_offset[i],count*sizeof *copy);override[c]=copy;
            }
        }
        ahb_local_clear(&L,w->local);Arena_dispose(&level);level=NULL;
        /* A wider band is tried only after this one made progress: on real
         * material a correction that succeeds does so in its first band. */
        if(!improved)break;
        hops*=2;
    }
    out->best=best;
    fix->cut_short=ahb_conflicts(&best) && capped && ves_clock_sec()>=deadline;
    fix->U=U;
    fix->uv=ARENA_ALLOC(fix->arena,(U.charts?U.charts:1)*sizeof *fix->uv);
    fix->removed=ARENA_ALLOC(fix->arena,U.charts?U.charts:1);fix->conflict=ARENA_ALLOC(fix->arena,U.charts?U.charts:1);
    fix->label=ARENA_ALLOC(fix->arena,(U.charts?U.charts:1)*sizeof *fix->label);
    for(size_t k=0;k<U.charts;k++){
        size_t c=U.chart[k];fix->uv[k]=override[c];fix->removed[k]=best_removed[c];
        fix->conflict[k]=best_conflict[c];fix->label[k]=best_label[c];
    }
    fix->touched=ARENA_ALLOC(fix->arena,(U.charts?U.charts:1)*sizeof *fix->touched);
    for(size_t k=0;k<U.charts;k++)if(seen[U.chart[k]])fix->touched[fix->n_touched++]=U.chart[k];
    fix->computed=1;
done:
    if(level)Arena_dispose(&level);
    Arena_dispose(&scratch);Arena_dispose(&arena);fix->seconds=ves_clock_sec()-started;
}

/* Diagnostic capture of a computed attempt: its best union state, never
 * published. */
static int ahb_fix_capture(const AhbState *s,const AhbPlan *p,const AhbFix *fix,AhbCapture *capture,AhbOutcome *out)
{
    const AsmRun *run=s->run;size_t nc=run->n_charts,total=0;int rc=0;const AhbUnion *U=&fix->U;
    *out=fix->out;
    if(!fix->computed)return 0;
    double larger=fmax(s->node[p->anchor].area,s->node[p->core].area);
    capture->member=ARENA_CALLOC(capture->arena,nc,1);capture->core=ARENA_CALLOC(capture->arena,nc,1);
    capture->removed=ARENA_CALLOC(capture->arena,nc,1);
    for(size_t k=0;k<U->charts;k++){
        size_t c=U->chart[k];capture->member[c]=1;capture->core[c]=(uint8_t)(s->owner[c]==p->core);
        capture->removed[c]=fix->removed[k];total+=run->charts[c].nv;
    }
    capture->uv=ARENA_ALLOC(capture->arena,2*(total?total:1)*sizeof *capture->uv);capture->nv=total;
    size_t at=0;
    for(size_t k=0;k<U->charts;k++){
        size_t c=U->chart[k];const AsmChart *ch=run->charts+c;
        if(fix->uv[k])memcpy(capture->uv+2*at,fix->uv[k],2*ch->nv*sizeof(double));
        else if(capture->core[c])for(size_t v=0;v<ch->nv;v++)ahb_move(&p->motion,ch->placed_uv+2*v,capture->uv+2*(at+v));
        else memcpy(capture->uv+2*at,ch->placed_uv,2*ch->nv*sizeof(double));
        at+=ch->nv;
    }
    capture->eval=fix->out.best;capture->reflected=p->motion.reflect;
    if(s->conflicts){
        if(fputs("chart,side,in_conflict,ejectable\n",s->conflicts)<0)rc=-1;
        for(size_t k=0;k<U->charts && !rc;k++){
            size_t c=U->chart[k];if(!fix->conflict[k] && !fix->removed[k])continue;
            if(fprintf(s->conflicts,"%zu,%s,%d,%d\n",c,capture->core[c]?"core":"anchor",fix->conflict[k],fix->removed[k])<0)rc=-1;
        }
    }
    out->reason=!ahb_conflicts(&fix->out.best)?"would_certify":fix->out.best.parent_area>larger?"would_eject":"would_refuse";
    return rc;
}

/* Chart-indexed publication scratch, kept clear between uses. */
typedef struct AhbPublish {
    Arena_T scratch;
    double **override;
    uint8_t *removed;
    size_t *label;
} AhbPublish;

static AhbPublish ahb_publish_scratch(Arena_T arena,size_t nc)
{
    AhbPublish pub;pub.scratch=Arena_new_sized((size_t)1<<20);
    pub.override=ARENA_CALLOC(arena,nc?nc:1,sizeof *pub.override);pub.removed=ARENA_CALLOC(arena,nc?nc:1,1);
    pub.label=ARENA_ALLOC(arena,(nc?nc:1)*sizeof *pub.label);
    return pub;
}

/* An ejection is accepted when it leaves a parent larger than either child.
 * In the join phase it must also be minor: at most
 * ASM_REPAIR_HIERARCHY_JOIN_EJECT_FRACTION of the smaller child's area, so a
 * join between two large pieces that meet with a small overlap goes through
 * while a stacked join (one piece laid over the other) never does (PHerc0139
 * 10^3 r51: 24 of 25 joins between roots of 20+ charts refused on contact,
 * four of them over less than 2% of the larger child). */
static int ahb_eject_ok(const AhbState *s,const AhbPlan *p,const AhbEval *best)
{
    double anchor=s->node[p->anchor].area,core=s->node[p->core].area;
    if(!(best->parent_area>fmax(anchor,core)))return 0;
    return !s->no_eject || best->removed_area<=ASM_REPAIR_HIERARCHY_JOIN_EJECT_FRACTION*fmin(anchor,core);
}

/* Publication of a computed correction: accepted when it certifies, or when
 * its ejection is accepted (ahb_eject_ok). */
static int ahb_fix_publish(AhbState *s,AhbPublish *pub,const AhbPlan *p,const AhbFix *fix,AhbOutcome *out)
{
    const AsmRun *run=s->run;const AhbUnion *U=&fix->U;int rc=0;
    *out=fix->out;
    if(!fix->computed)return 0;
    const AhbEval *best=&fix->out.best;
    if(!ahb_conflicts(best) && best->released && best->components!=1){out->reason="refused_seam";out->terminal=1;return 0;}
    if(ahb_conflicts(best) && !ahb_eject_ok(s,p,best)){
        if(fix->cut_short)out->reason="deadline";
        else{out->reason=fix->rigid_only?"refused_stacked":best->contact_edges?"refused_contact":best->seam_edges?"refused_seam":"refused_metric";out->terminal=1;}
        return 0;
    }
    if(s->ejections && best->removed)
        for(size_t k=0;k<U->charts && !rc;k++){
            size_t c=U->chart[k];if(!fix->removed[k])continue;
            if(fprintf(s->ejections,"%zu,%zu,%s,%.17g\n",s->attempts,c,s->owner[c]==p->core?"core":"anchor",run->charts[c].area3d)<0)rc=-1;
        }
    for(size_t k=0;k<U->charts;k++){size_t c=U->chart[k];pub->override[c]=fix->uv[k];pub->removed[c]=fix->removed[k];pub->label[c]=fix->label[k];}
    Arena_Mark mark=Arena_save(pub->scratch);
    out->parent=ahb_publish(s,pub->scratch,U,p,pub->override,pub->removed,pub->label,best->parent_root,&out->remnants);
    Arena_restore(pub->scratch,mark);
    for(size_t k=0;k<U->charts;k++){size_t c=U->chart[k];pub->override[c]=NULL;pub->removed[c]=0;}
    if(out->parent==SIZE_MAX){out->reason="node_capacity";out->terminal=1;return rc;}
    out->accepted=1;
    out->reason=!ahb_conflicts(best)?"certified_parent_after_correction":fix->rigid_only?"certified_parent_after_rigid_ejection":"certified_parent_after_ejection";
    return rc;
}

/* Whether a computed correction would be accepted against the anchor it was
 * computed with: it certifies, or its ejection leaves a larger parent. */
static int ahb_fix_accepted(const AhbState *s,const AhbPlan *p,const AhbFix *fix)
{
    if(!fix->computed)return 0;
    const AhbEval *best=&fix->out.best;
    return (!ahb_conflicts(best) && (!best->released || best->components==1)) || ahb_eject_ok(s,p,best);
}

/* A clean correction (nothing ejected) published onto the lineage's current
 * successor: the core joins by its motion, then every chart the correction
 * moved takes its computed coordinates. */
static size_t ahb_publish_onto(AhbState *s,const AhbPlan *p,const AhbFix *fix)
{
    size_t n=ahb_publish_rigid(s,p);if(n==SIZE_MAX)return n;
    for(size_t k=0;k<fix->U.charts;k++){
        size_t c=fix->U.chart[k];if(!fix->uv[k] || s->owner[c]!=n)continue;
        AsmChart *ch=s->run->charts+c;memcpy(ch->placed_uv,fix->uv[k],2*ch->nv*sizeof(double));
        ahb_chart_box(s,c);ahb_note(s,c);
    }
    s->onto++;return n;
}

static void ahb_report(const AhbState *s,const AhbPlan *p,const AhbOutcome *out,double seconds)
{
    fprintf(stderr,"[bottom up] %zu: %zu + %zu (%zu anchor + %zu core charts, %zu interface, %zu local): %s; conflicts %zu -> %zu over %zu level(s), ejected %zu, %.3f s%s\n",
        s->attempts,p->anchor,p->core,s->node[p->anchor].charts,s->node[p->core].charts,p->interface,p->local_charts,out->reason,
        ahb_conflicts(&out->rigid),ahb_conflicts(&out->best),out->levels,out->accepted?out->best.removed:0,seconds,out->limited?" (solve deadline-limited)":out->stalled?" (solve stalled)":"");
}

/* Commit or refuse one surveyed pair (serial, in queue order): a rigid
 * certificate publishes directly, a correction publishes its computed fix
 * (onto: a clean fix validated against its wave, onto the successor named by
 * p->anchor), anything else is a refusal. Returns 1 when a certified parent
 * replaced both children, 0 on a refusal, -1 on a failed ledger write. */
/* NEWS. A pair of node ids is attempted at most once, but an anchor takes a
 * new id with every core it absorbs, however far away, so a core refused on
 * geometry was measured again against each successor: on PHerc0139 21^3,
 * 830 of round 9's 1,347 plans repeated a refused core and 36 of them passed
 * (2026-09-27). A geometric refusal records where the survey's pose landed
 * the core in the anchor's frame. A successor in the same frame lineage is
 * paired with that core again only when one of its charts that meets the
 * landing box (grown by ASM_REPAIR_HIERARCHY_NEWS_MARGIN) has moved or
 * arrived since; any other anchor, or a new frame, is always tried. */
static void ahb_refused_here(AhbState *s,const AhbPlan *p,int limited)
{
    double *b=s->refused_box+4*p->core;b[0]=b[1]=DBL_MAX;b[2]=b[3]=-DBL_MAX;
    const AhbNode *B=s->node+p->core;size_t c=B->head;
    for(size_t k=0;k<B->charts;k++){
        double q[4];ahb_move_box(&p->motion,s->box+4*c,q);
        for(int d=0;d<2;d++){b[d]=b[d]<q[d]?b[d]:q[d];b[2+d]=b[2+d]>q[2+d]?b[2+d]:q[2+d];}
        if(c==B->tail)break;
        c=s->next[c];
    }
    s->refused_frame[p->core]=s->frame[p->anchor];s->refused_stamp[p->core]=s->stamp;
    s->refused_level[p->core]=limited?s->budget_level:SIZE_MAX;
}

static int ahb_no_news(const AhbState *s,size_t anchor,size_t core)
{
    if(s->refused_frame[core]==SIZE_MAX || s->refused_frame[core]!=s->frame[anchor])return 0;
    /* A raised correction budget is news for a budget-limited refusal. */
    if(s->refused_level[core]!=SIZE_MAX && s->refused_level[core]<s->budget_level)return 0;
    const double *b=s->refused_box+4*core,m=ASM_REPAIR_HIERARCHY_NEWS_MARGIN;
    const AhbNode *A=s->node+anchor;size_t c=A->head;
    for(size_t k=0;k<A->charts;k++){
        const double *q=s->box+4*c;
        if(s->stamp_of[c]>s->refused_stamp[core] && q[0]<=b[2]+m && b[0]<=q[2]+m && q[1]<=b[3]+m && b[1]<=q[3]+m)return 0;
        if(c==A->tail)break;
        c=s->next[c];
    }
    return 1;
}

static int ahb_commit(AhbState *s,const AhbPlan *p,const AhbFix *fix,AhbPublish *pub,int onto,size_t *parent)
{
    double started=ves_clock_sec();s->attempts++;s->stamp++;int okay=1;
    if(parent)*parent=SIZE_MAX;
    AhbOutcome out;memset(&out,0,sizeof out);out.rigid=out.best=p->eval;out.parent=SIZE_MAX;
    double larger=fmax(s->node[p->anchor].area,s->node[p->core].area);
    if(p->status==3){out.reason="deadline";}
    else if(p->status==2){out.reason=p->reason;out.terminal=1;}
    else if(p->status==0){
        out.parent=ahb_publish_rigid(s,p);out.accepted=out.parent!=SIZE_MAX;
        out.reason=out.accepted?"certified_parent":"node_capacity";out.terminal=!out.accepted;
    }
    else if(fix && onto){
        out=fix->out;out.parent=ahb_publish_onto(s,p,fix);out.accepted=out.parent!=SIZE_MAX;out.remnants=0;
        out.reason=out.accepted?"certified_parent_after_correction":"node_capacity";out.terminal=!out.accepted;
    }
    else if(fix){if(ahb_fix_publish(s,pub,p,fix,&out))okay=0;}
    else out.reason="deadline";
    double seconds=p->seconds+(fix?fix->seconds:0)+ves_clock_sec()-started;s->limited+=(size_t)out.limited;s->stalled+=(size_t)out.stalled;
    if(!out.accepted)ahb_refuse(s,p->x,p->y,out.reason,out.terminal,out.limited,seconds,out.best.complete?&out.best:NULL,larger);
    if(!out.accepted && p->status==2 && p->reason){
        if(!strcmp(p->reason,"refused_stacked_layers"))s->refused_stacked_layers++;
        else if(!strcmp(p->reason,"refused_winding_cycle"))s->refused_winding_cycles++;
    }
    if(p->fused)s->stacked_layer_plans++;
    /* Remember where a refused core landed (ahb_no_news): after a correction
     * refused for contact or a seam -- also when it ran out of its budget,
     * which repeats at the same budget unless something changed there -- and
     * after a rigid survey refused as stacked or for a seam (2026-10-05: on
     * the PHerc0343 boxes 24-33% of correction time re-ran budget-limited
     * refusals against an anchor that had only absorbed a chart elsewhere). */
    if(!out.accepted && (out.terminal || out.limited) && (fix || p->status==2) &&
       (!strcmp(out.reason,"refused_contact") || !strcmp(out.reason,"refused_seam") || !strcmp(out.reason,"refused_stacked")))
        ahb_refused_here(s,p,out.limited);
    if(s->ledger && okay)okay=fprintf(s->ledger,"%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%d,%zu,%zu,%zu,%zu,%.17g,%.17g,%.17g,%d,%s,%zu,%zu,%zu,%.17g,%.17g,%.17g,%.17g,%.17g,%d,%d,%.17g,%zu,%zu,%zu,%d,%d,%zu,%.17g,%zu\n",
        s->attempts,p->x<p->y?p->x:p->y,p->x<p->y?p->y:p->x,p->anchor,p->core,s->node[p->anchor].charts,s->node[p->core].charts,
        p->interface,p->motion.reflect,out.levels,out.band_max,ahb_conflicts(&out.rigid),ahb_conflicts(&out.best),
        out.rigid.parent_area,out.best.parent_area,larger,out.accepted,out.reason,out.parent,out.remnants,
        out.accepted?out.best.removed:0,out.accepted?out.best.removed_area:0,out.rigid.violation,out.best.violation,
        out.best.contact_area,seconds,out.limited,!out.terminal,p->seconds,p->local_charts,p->local_faces,s->rounds,p->refit,out.stalled,out.best.complete?out.best.released:0,
        out.rigid.contact_area,out.rigid.contact_pairs)>=0 && !fflush(s->ledger);
    if(s->ejections && fflush(s->ejections))okay=0;
    ahb_report(s,p,&out,seconds);
    if(parent && out.accepted)*parent=out.parent;
    return okay?out.accepted:-1;
}

static AhbWork ahb_work(Arena_T arena,size_t nc)
{
    AhbWork w;w.local=ARENA_ALLOC(arena,(nc?nc:1)*sizeof *w.local);w.mark=ARENA_CALLOC(arena,nc?nc:1,1);
    for(size_t c=0;c<nc;c++)w.local[c]=SIZE_MAX;
    return w;
}

/* One pair outside the rounds. Returns 1 when a certified parent replaced
 * both children, 0 on a refusal, -1 on a failed ledger write. A capture runs
 * the same attempt, returns its best state and changes neither the tree nor
 * its ledgers. */
static int ahb_attempt(AhbState *s,size_t x,size_t y,double deadline,AhbCapture *capture)
{
    size_t nc=s->run->n_charts;Arena_T arena=Arena_new_sized((size_t)1<<20);AhbWork w=ahb_work(arena,nc);
    AhbPlan p;memset(&p,0,sizeof p);p.x=x;p.y=y;
    ahb_survey(s,&p,&w,deadline,ASM_REGION_REFINE_CONTACT_THREADS,s->waves);p.origin=p.anchor;
    AhbFix fix;memset(&fix,0,sizeof fix);int rc=0;
    if(capture){
        AhbOutcome out;memset(&out,0,sizeof out);out.rigid=out.best=p.eval;out.reason=p.reason;
        if(p.status==0 || p.status==1){ahb_fix_compute(s,&p,&w,deadline,ASM_REGION_REFINE_CONTACT_THREADS,&fix);rc=ahb_fix_capture(s,&p,&fix,capture,&out);}
        ahb_report(s,&p,&out,p.seconds+fix.seconds);
    }else{
        if(p.status==1)ahb_fix_compute(s,&p,&w,deadline,ASM_REGION_REFINE_CONTACT_THREADS,&fix);
        AhbPublish pub=ahb_publish_scratch(arena,nc);
        rc=ahb_commit(s,&p,p.status==1?&fix:NULL,&pub,0,NULL);
        Arena_dispose(&pub.scratch);
    }
    ahb_fix_free(&fix);ahb_verdict_free(&p.verdict);Arena_dispose(&arena);return rc;
}

static int ahb_init(AhbState *s,AsmRun *run,Arena_T arena)
{
    size_t nc=run->n_charts;if(!nc || nc>(size_t)INT32_MAX/2)return -1;
    memset(s,0,sizeof *s);s->run=run;s->arena=arena;s->nodes=nc;s->first_attempt=1;s->workers=1;
    s->min_seconds=ASM_REPAIR_HIERARCHY_MIN_SEC;s->seconds_per_mface=ASM_REPAIR_HIERARCHY_SEC_PER_MFACE;
    s->duplicates=ASM_WINDING_EJECT_DUPLICATES;
    s->capacity=2*nc;s->node=ARENA_CALLOC(arena,s->capacity,sizeof *s->node);
    s->frame=ARENA_ALLOC(arena,s->capacity*sizeof *s->frame);s->refused_frame=ARENA_ALLOC(arena,s->capacity*sizeof *s->refused_frame);
    s->refused_stamp=ARENA_CALLOC(arena,s->capacity,sizeof *s->refused_stamp);s->refused_box=ARENA_CALLOC(arena,4*s->capacity,sizeof *s->refused_box);
    s->refused_level=ARENA_ALLOC(arena,s->capacity*sizeof *s->refused_level);
    for(size_t n=0;n<s->capacity;n++){s->frame[n]=n;s->refused_frame[n]=SIZE_MAX;s->refused_level[n]=SIZE_MAX;}
    s->stamp_of=ARENA_CALLOC(arena,nc,sizeof *s->stamp_of);
    s->owner=ARENA_ALLOC(arena,nc*sizeof *s->owner);s->next=ARENA_ALLOC(arena,nc*sizeof *s->next);
    s->source_group=ARENA_ALLOC(arena,nc*sizeof *s->source_group);s->input_mirror=ARENA_ALLOC(arena,nc);s->incumbent=ARENA_CALLOC(arena,nc,1);
    s->box=ARENA_ALLOC(arena,4*nc*sizeof *s->box);
    for(size_t c=0;c<nc;c++){
        s->owner[c]=s->next[c]=SIZE_MAX;s->source_group[c]=c;s->input_mirror[c]=(uint8_t)!!(run->charts[c].flags&ASM_CHART_MIRROR);
        s->node[c]=(AhbNode){{SIZE_MAX,SIZE_MAX},SIZE_MAX,SIZE_MAX,SIZE_MAX,0,0,0,0,AHB_LEAF,0};
        s->box[4*c]=s->box[4*c+1]=DBL_MAX;s->box[4*c+2]=s->box[4*c+3]=-DBL_MAX;
    }
    for(size_t i=0;i<run->n_rels;i++){
        const AsmRelation *r=run->rels+i;
        if(r->a<0 || r->b<0 || (size_t)r->a>=nc || (size_t)r->b>=nc)return -1;
        if(ahb_edge(r)){size_t a=apr_root(s->source_group,(size_t)r->a),b=apr_root(s->source_group,(size_t)r->b);s->source_group[a>b?a:b]=a<b?a:b;}
    }
    for(size_t c=0;c<nc;c++)s->source_group[c]=apr_root(s->source_group,c);
    ahb_index(s);
    return 0;
}

/* ---- rounds ---------------------------------------------------------------- */

/* One round's commit state. A round-start anchor that merged has a
 * successor, and the charts that joined or moved in its lineage during the
 * round are listed, so a later plan on the same anchor can tell whether what
 * its survey measured still holds. */
typedef struct AhbRound {
    size_t nodes;          /* node ids below this existed when the round began */
    size_t *succ,*head;    /* [nodes] successor of a round-start anchor; its first changed chart */
    size_t *link;          /* [nc] next changed chart of the same lineage */
    uint8_t *dirty;        /* [nc] changed this round (kept all zero between rounds) */
    size_t *wave;          /* [nc] the commit wave (s->waves) that last changed the chart */
} AhbRound;

/* A plan whose anchor already merged this round is committed against the
 * successor only when nothing its survey measured has changed since the
 * survey (commit waves after p->surveyed_wave): at least one core relation
 * still ends in the successor, none ends at a chart that joined or moved
 * there since, and (when the survey fitted a motion) no moved core box meets
 * the box of such a chart. Returns 0 when the survey holds, 1 when the plan
 * must be surveyed again, 2 when no core relation ends in the successor any
 * more (the plan waits for the next round). Neither is an attempt or a
 * refusal. */
static int ahb_stale(const AhbState *s,const AhbRound *R,Arena_T scratch,uint8_t *hit,const AhbPlan *p,size_t *successor)
{
    size_t a0=p->origin,succ=R->succ[a0],since=p->surveyed_wave;
    *successor=succ==SIZE_MAX?a0:succ;
    if(succ==SIZE_MAX)return 0;
    if(!ahb_active(s,succ))return 1;
    const AsmRun *run=s->run;const AhbNode *B=s->node+p->core;size_t interface=0,changed=0;
    for(size_t k=0,c=B->head;k<B->charts;k++){
        for(size_t j=s->rel_first[c];j<s->rel_first[c+1];j++){
            size_t o=ahb_other(run->rels+s->rel_list[j],c);
            if(s->owner[o]!=succ)continue;
            if(R->dirty[o] && R->wave[o]>since)return 1;
            interface++;
        }
        if(c==B->tail)break;
        c=s->next[c];
    }
    if(!interface)return 2;
    if(!p->motion.rigid)return 0;
    for(size_t d=R->head[a0];d!=SIZE_MAX;d=R->link[d])changed+=s->owner[d]==succ && R->wave[d]>since;
    if(!changed)return 0;
    Arena_Mark mark=Arena_save(scratch);
    AhbBox *box=ARENA_ALLOC(scratch,(changed+B->charts)*sizeof *box);size_t n=0;
    for(size_t d=R->head[a0];d!=SIZE_MAX;d=R->link[d])if(s->owner[d]==succ && R->wave[d]>since){
        const double *b=s->box+4*d;box[n++]=(AhbBox){{b[0],b[1]},{b[2],b[3]},d,0};
    }
    for(size_t k=0,c=B->head;k<B->charts;k++){
        double b[4];ahb_move_box(&p->motion,s->box+4*c,b);box[n++]=(AhbBox){{b[0],b[1]},{b[2],b[3]},c,1};
        if(c==B->tail)break;
        c=s->next[c];
    }
    ahb_overlap(scratch,box,n,hit);
    int stale=0;
    for(size_t i=0;i<n;i++){if(box[i].side==1 && hit[box[i].chart])stale=1;hit[box[i].chart]=0;}
    Arena_restore(scratch,mark);return stale;
}

/* The union of a core's boxes under its survey motion. */
static void ahb_core_box(const AhbState *s,const AhbPlan *p,double out[4])
{
    const AhbNode *B=s->node+p->core;out[0]=out[1]=DBL_MAX;out[2]=out[3]=-DBL_MAX;
    for(size_t k=0,c=B->head;k<B->charts;k++){
        double b[4];ahb_move_box(&p->motion,s->box+4*c,b);
        out[0]=fmin(out[0],b[0]);out[1]=fmin(out[1],b[1]);out[2]=fmax(out[2],b[2]);out[3]=fmax(out[3],b[3]);
        if(c==B->tail)break;
        c=s->next[c];
    }
}

/* A clean correction computed against its lineage as the wave began stays
 * valid after an earlier publication of the same wave on that lineage when
 * nothing it measured has changed: no chart of its local fields changed in
 * this wave, and neither the charts it moves nor its core relate to or
 * overlap (by box) a chart of the successor that changed in this wave. */
static int ahb_fix_valid(const AhbState *s,const AhbRound *R,Arena_T scratch,uint8_t *hit,const AhbPlan *p,
                         const AhbFix *fix,size_t succ,size_t wave)
{
    const AsmRun *run=s->run;const AhbUnion *U=&fix->U;
    for(size_t i=0;i<fix->n_touched;i++)if(R->wave[fix->touched[i]]==wave)return 0;
    size_t changed=0,moving=0;
    for(size_t k=0;k<U->charts;k++){
        size_t c=U->chart[k];if(s->owner[c]!=p->core && !fix->uv[k])continue;
        moving++;
        for(size_t j=s->rel_first[c];j<s->rel_first[c+1];j++){
            size_t o=ahb_other(run->rels+s->rel_list[j],c);
            if(R->wave[o]==wave && s->owner[o]==succ)return 0;
        }
    }
    for(size_t d=R->head[p->origin];d!=SIZE_MAX;d=R->link[d])changed+=R->wave[d]==wave && s->owner[d]==succ;
    if(!changed || !moving)return 1;
    Arena_Mark mark=Arena_save(scratch);
    AhbBox *box=ARENA_ALLOC(scratch,(changed+moving)*sizeof *box);size_t n=0;
    for(size_t d=R->head[p->origin];d!=SIZE_MAX;d=R->link[d])if(R->wave[d]==wave && s->owner[d]==succ){
        const double *b=s->box+4*d;box[n++]=(AhbBox){{b[0],b[1]},{b[2],b[3]},d,0};
    }
    for(size_t k=0;k<U->charts;k++){
        size_t c=U->chart[k];double b[4];
        if(fix->uv[k])ahb_bounds(fix->uv[k],run->charts[c].nv,b);
        else if(s->owner[c]==p->core)ahb_move_box(&p->motion,s->box+4*c,b);
        else continue;
        box[n++]=(AhbBox){{b[0],b[1]},{b[2],b[3]},c,1};
    }
    ahb_overlap(scratch,box,n,hit);
    int valid=1;
    for(size_t i=0;i<n;i++){if(box[i].side==1 && hit[box[i].chart])valid=0;hit[box[i].chart]=0;}
    Arena_restore(scratch,mark);return valid;
}

/* Graceful stop (ASM_REPAIR_STOP_FILE, see pipeline_constants.h): armed by the
 * case with its output directory; a stop file whose time is not older than the
 * arming counts. Once seen it stays seen, and every deadline of the case reads
 * as passed (ahb_past, ahb_reduce), so the leaf repairs and the rounds wind
 * down through their ordinary deadline paths and the case finalizes the state
 * reached. Polled at most every ASM_REPAIR_STOP_POLL_SEC, under a critical
 * section, from serial code and from the leaf repairs' parallel loops. */
static char ahb_stop_path[2048];
static int64_t ahb_stop_armed;               /* wall clock (s) when the case started */
static double ahb_stop_polled=-1e300;         /* ves_clock_sec() of the last look */
static double ahb_stop_seen_at=0;             /* ves_clock_sec() when it was seen */
static volatile int ahb_stop_seen;

static void ahb_stop_arm(const char *dir)
{
    ahb_stop_path[0]=0;ahb_stop_seen=0;ahb_stop_polled=-1e300;ahb_stop_seen_at=0;ahb_stop_armed=(int64_t)time(NULL);
    if(dir && snprintf(ahb_stop_path,sizeof ahb_stop_path,"%s/%s",dir,ASM_REPAIR_STOP_FILE)>=(int)sizeof ahb_stop_path)
        ahb_stop_path[0]=0;
}

static void ahb_stop_disarm(void){ahb_stop_path[0]=0;ahb_stop_seen=0;}

/* 1 once a stop file newer than the arming exists (see above). */
static int ahb_stop_requested(void)
{
    int seen=0;
    if(ahb_stop_seen)return 1;
    if(!ahb_stop_path[0])return 0;
#pragma omp critical(ahb_stop)
    {
        double now=ves_clock_sec();
        if(!ahb_stop_seen && now-ahb_stop_polled>=ASM_REPAIR_STOP_POLL_SEC){
            int64_t mtime=-1;
            ahb_stop_polled=now;
#ifdef _WIN32
            {struct __stat64 st;if(_stat64(ahb_stop_path,&st)==0)mtime=(int64_t)st.st_mtime;}
#else
            {struct stat st;if(stat(ahb_stop_path,&st)==0)mtime=(int64_t)st.st_mtime;}
#endif
            if(mtime>=ahb_stop_armed){
                ahb_stop_seen_at=now;ahb_stop_seen=1;
                fprintf(stderr,"[bottom up] %s found: every deadline now counts as passed; the case winds down at its "
                               "next deadline check, saves %s and finalizes the state reached\n",
                        ahb_stop_path,ASM_REPAIR_STOP_CHECKPOINT);
            }
        }
        seen=ahb_stop_seen;
    }
    return seen;
}

/* A deadline check that a stop file also ends. */
static int ahb_past(double deadline)
{return ves_clock_sec()>=deadline || ahb_stop_requested();}

/* The deadline a survey or correction starts with: now once a stop file is
 * seen, so a job started after it ends at its deadline path (a retryable,
 * deadline-limited refusal) instead of spending its whole budget. */
static double ahb_live_deadline(double deadline)
{return ahb_stop_requested()?ves_clock_sec():deadline;}

static void ahb_stop_check(int ok,const char *what,int *fail)
{
    if(ok)return;
    fprintf(stderr,"  bottom-up graceful stop file: FAILED %s\n",what);(*fail)++;
}

/* The stop file: none, one older than the case (ignored), one made after the
 * case started (seen, and every deadline passed), disarmed. */
static int ahb_stop_selftest(void)
{
    int fail=0;char dir[]="ahb_stop_selftest_dir",path[300];FILE *fp=NULL;
    ves_mkdir(dir);snprintf(path,sizeof path,"%s/%s",dir,ASM_REPAIR_STOP_FILE);remove(path);
    ahb_stop_arm(dir);
    ahb_stop_check(!ahb_stop_requested(),"no file: not requested",&fail);
    ahb_stop_check(!ahb_past(1e300),"no file: a far deadline has not passed",&fail);
    ahb_stop_check(ahb_live_deadline(1e300)==1e300,"no file: the live deadline is the deadline",&fail);
    fp=fopen(path,"wb");if(fp){fputs("stop\n",fp);fclose(fp);}
    ahb_stop_check(fp!=NULL,"the stop file is written",&fail);
    ahb_stop_armed=(int64_t)time(NULL)+1000;ahb_stop_polled=-1e300;   /* the file predates the case */
    ahb_stop_check(!ahb_stop_requested(),"a file older than the case is ignored",&fail);
    /* the last look is within the poll interval (set ahead, so a loaded machine's scheduling cannot age it) */
    ahb_stop_armed=(int64_t)time(NULL)-1;ahb_stop_polled=ves_clock_sec()+1000;
    ahb_stop_check(!ahb_stop_requested(),"no second look within the poll interval",&fail);
    ahb_stop_polled=-1e300;
    ahb_stop_check(ahb_stop_requested(),"a file made after the case started is seen",&fail);
    ahb_stop_check(ahb_past(1e300) && ahb_stop_seen,"once seen, every deadline has passed",&fail);
    ahb_stop_check(ahb_live_deadline(1e300)<=ves_clock_sec(),"once seen, the live deadline is now",&fail);
    remove(path);
    ahb_stop_check(ahb_stop_requested(),"once seen, it stays seen",&fail);
    ahb_stop_disarm();
    ahb_stop_check(!ahb_stop_requested() && !ahb_past(1e300),"disarmed: nothing requested",&fail);
    ves_rmdir(dir);
    fprintf(stderr,"  bottom-up graceful stop file: %s\n",fail?"FAIL":"ok");
    return fail;
}

static void ahb_escalation_report(const AhbState *s,size_t waiting)
{
    fprintf(stderr,"[bottom up] converged; %zu budget-limited refusals retried with %zux the correction budget\n",
        waiting,(size_t)1<<(2*s->budget_level));
}

/* The reduction has converged: when corrections refused only because they
 * ran out of budget remain, raise the budget (4x per level, up to
 * ASM_REPAIR_HIERARCHY_BUDGET_LEVELS) so the remaining time retries them in
 * parallel rounds rather than in the serial finisher. On PHerc0139 and
 * PHerc1447 10^3, 196 of 197 and 237 of 241 refusals were budget-limited
 * while the reduction converged with 7-15 minutes left (2026-09-26). */
static int ahb_escalate(AhbState *s)
{
    if(s->no_escalate || s->budget_level>=ASM_REPAIR_HIERARCHY_BUDGET_LEVELS || ahb_stop_requested())return 0;
    size_t waiting=0;
    for(size_t k=0;k<s->refusals;k++)waiting+=(size_t)(s->refusal[k].limited && s->refusal[k].level<=s->budget_level);
    if(!waiting)return 0;
    s->budget_level++;ahb_escalation_report(s,waiting);return 1;
}

/* One plan's work in a wave: a fresh survey when its last one went stale,
 * then its correction when the rigid certificate fails. */
static void ahb_wave_job(const AhbState *s,AhbPlan *p,AhbWork *w,double deadline,AhbFix *fix,int threads,size_t wave)
{
    if(p->resurvey){ahb_survey(s,p,w,deadline,threads,wave);p->resurvey=0;}
    if(p->status==1)ahb_fix_compute(s,p,w,deadline,threads,fix);
}

/* Rounds in priority order until the deadline or until no pair of active
 * roots remains unrefused. A round gives every core one anchor; an anchor
 * may take several cores, since a root ringed by small neighbours would
 * otherwise absorb one per round. A node is never both anchor and core in a
 * round. The rigid surveys run on s->workers threads against the round's
 * starting state. Each anchor's plans then form a chain in queue order and
 * the chains advance in waves: a wave takes, per chain, up to
 * ASM_REPAIR_HIERARCHY_WAVE_CORES pending plans whose surveys still hold
 * (ahb_stale) and whose cores do not overlap by box, computes all their
 * corrections on s->workers threads against the state as the wave began
 * (the unions of different chains are disjoint and each computation reads
 * the state only), then publishes the wave serially in queue order. The
 * first publication of a chain in a wave is the plain commit; a later one of
 * the same chain is published onto the new successor only when it is rigid
 * and still unstale, or a clean correction that ahb_fix_valid accepts, and
 * otherwise stays pending for the next wave. Node ids, ledgers and the tree
 * therefore do not depend on the thread count. */
typedef struct AhbJob {size_t faces,k;} AhbJob;

static int ahb_job_order(const void *a,const void *b)
{
    const AhbJob *x=a,*y=b;
    if(x->faces!=y->faces)return x->faces>y->faces?-1:1;
    return x->k<y->k?-1:x->k>y->k;
}

static int ahb_reduce(AhbState *s,double deadline)
{
    size_t nc=s->run->n_charts;int workers=s->workers>1?(int)s->workers:1,rc=0;
    /* The cores a wave's finished jobs leave idle are lent to the contact
     * walks of the jobs still running (ves_pool.h; walks stay bit-identical). */
    VesPool_configure(workers);
    Arena_T arena=Arena_new(),scratch=Arena_new_sized((size_t)1<<20);
    AhbWork *work=ARENA_ALLOC(arena,(size_t)workers*sizeof *work);
    for(int t=0;t<workers;t++)work[t]=ahb_work(arena,nc);
    size_t *changed=ARENA_ALLOC(arena,2*(nc?nc:1)*sizeof *changed);
    AhbPublish pub=ahb_publish_scratch(arena,nc);
    AhbRound R;R.link=ARENA_ALLOC(arena,(nc?nc:1)*sizeof *R.link);R.dirty=ARENA_CALLOC(arena,nc?nc:1,1);
    R.wave=ARENA_CALLOC(arena,nc?nc:1,sizeof *R.wave);
    /* A stop file ends the deadline now: no new round starts, and a round in
     * progress drains through its ordinary deadline paths. */
    if(ahb_stop_requested())deadline=ves_clock_sec();
    while(ves_clock_sec()<deadline){
        if(ahb_stop_requested()){deadline=ves_clock_sec();break;}
        Arena_Mark mark=Arena_save(arena);size_t count=0,m=0,anchors=0,accepted=0,deferred=0,waves=0,corrections=0,retried=0,resurveyed=0,skipped=s->news_skipped;
        double round_started=ves_clock_sec(),correcting=0;
        AhbPair *queue=ahb_queue(arena,s,&count);
        if(!count){Arena_restore(arena,mark);if(ahb_escalate(s))continue;break;}
        R.nodes=s->nodes;
        uint8_t *role=ARENA_CALLOC(arena,R.nodes,1); /* 1 anchor, 2 core */
        AhbPlan *plan=ARENA_CALLOC(arena,count,sizeof *plan);AhbJob *job=ARENA_ALLOC(arena,count*sizeof *job);
        R.succ=ARENA_ALLOC(arena,R.nodes*sizeof *R.succ);R.head=ARENA_ALLOC(arena,R.nodes*sizeof *R.head);
        size_t *group=ARENA_ALLOC(arena,R.nodes*sizeof *group);
        for(size_t n=0;n<R.nodes;n++)R.succ[n]=R.head[n]=group[n]=SIZE_MAX;
        for(size_t i=0;i<count;i++){
            const AhbPair *q=queue+i;
            if(!ahb_active(s,q->a) || !ahb_active(s,q->b) || ahb_skip(s,q->a,q->b))continue;
            AhbPlan t;memset(&t,0,sizeof t);t.x=q->a;t.y=q->b;ahb_order_pair(s,&t);
            if(role[t.core] || role[t.anchor]==2)continue;
            if(ahb_no_news(s,t.anchor,t.core)){s->news_skipped++;continue;}
            anchors+=!role[t.anchor];role[t.anchor]=1;role[t.core]=2;plan[m].x=q->a;plan[m].y=q->b;m++;
        }
        if(!m){Arena_restore(arena,mark);if(ahb_escalate(s))continue;break;}
        s->rounds++;
        /* A lone survey or job runs outside the parallel region with every
         * worker in its contact walks (walks are thread-count invariant). */
        int total=(int)m,i=0,width=workers>1?1:ASM_REGION_REFINE_CONTACT_THREADS;size_t round_wave=s->waves;
        int lone=workers>ASM_REGION_REFINE_CONTACT_THREADS?workers:ASM_REGION_REFINE_CONTACT_THREADS;
        if(total==1)ahb_survey(s,plan,work,ahb_live_deadline(deadline),lone,round_wave);
        else{
            /* Largest unions first, so the round does not wait on one. */
            for(size_t k=0;k<m;k++)job[k]=(AhbJob){s->node[plan[k].x].faces+s->node[plan[k].y].faces,k};
            qsort(job,m,sizeof *job,ahb_job_order);
#pragma omp parallel for schedule(dynamic,1) num_threads(workers)
            for(i=0;i<total;i++){
                int t=0;
#ifdef _OPENMP
                t=omp_get_thread_num();
#endif
                VesPool_job_enter();
                ahb_survey(s,plan+job[i].k,work+t,ahb_live_deadline(deadline),width,round_wave);
                VesPool_job_leave();
            }
        }
        double surveyed=ves_clock_sec();
        /* Each round-start anchor's plans, a chain in queue order. */
        size_t chains=0,*first=ARENA_ALLOC(arena,m*sizeof *first),*length=ARENA_CALLOC(arena,m,sizeof *length);
        size_t *order=ARENA_ALLOC(arena,m*sizeof *order);
        for(size_t k=0;k<m;k++){
            AhbPlan *p=plan+k;p->origin=p->anchor;
            if(group[p->origin]==SIZE_MAX)group[p->origin]=chains++;
            length[group[p->origin]]++;
        }
        for(size_t g=0,at=0;g<chains;g++){first[g]=at;at+=length[g];length[g]=0;}
        for(size_t k=0;k<m;k++){size_t g=group[plan[k].origin];order[first[g]+length[g]++]=k;}
        uint8_t *pending=ARENA_ALLOC(arena,m),*published=ARENA_CALLOC(arena,chains,1);memset(pending,1,m);
        size_t *wave=ARENA_ALLOC(arena,m*sizeof *wave),*need=ARENA_ALLOC(arena,m*sizeof *need);
        AhbFix *fix=ARENA_CALLOC(arena,m,sizeof *fix);
        double *taken=ARENA_ALLOC(arena,4*ASM_REPAIR_HIERARCHY_WAVE_CORES*sizeof *taken);
        s->changed=changed;
        while(!rc){
            if(ahb_stop_requested())deadline=ves_clock_sec();   /* the remaining waves end at their deadline paths */
            size_t n=0,needed=0,wave_id=++s->waves;
            for(size_t g=0;g<chains;g++){
                size_t picked=0;
                for(size_t j=first[g];j<first[g]+length[g] && picked<ASM_REPAIR_HIERARCHY_WAVE_CORES;j++){
                    size_t k=order[j];if(!pending[k])continue;
                    AhbPlan *p=plan+k;size_t successor=p->anchor;
                    int stale=ahb_stale(s,&R,scratch,work[0].mark,p,&successor);
                    if(stale==2){deferred++;ahb_verdict_free(&p->verdict);pending[k]=0;continue;}
                    double b[4];ahb_core_box(s,p,b);int clash=0;
                    for(size_t t=0;t<picked && !clash;t++){
                        const double *o=taken+4*t;clash=b[0]<=o[2] && o[0]<=b[2] && b[1]<=o[3] && o[1]<=b[3];
                    }
                    if(clash)continue;
                    /* A stale survey is taken again in this wave, against the
                     * successor, instead of waiting for the next round. */
                    if(stale){p->x=successor;p->y=p->core;p->resurvey=1;resurveyed++;}
                    else if(successor!=p->anchor){p->x=successor;p->y=p->core;p->anchor=successor;}
                    memcpy(taken+4*picked,b,sizeof b);picked++;wave[n++]=k;
                }
            }
            if(!n){s->waves--;break;}
            waves++;qsort(wave,n,sizeof *wave,ahb_index_order);
            for(size_t k=0;k<n;k++)if(plan[wave[k]].resurvey || plan[wave[k]].status==1)need[needed++]=k;
            /* Largest local fields first: a wave ends with its slowest job, so
             * the long corrections start first. Commits keep queue order. */
            for(size_t j=0;j<needed;j++)job[j]=(AhbJob){plan[wave[need[j]]].local_faces,need[j]};
            qsort(job,needed,sizeof *job,ahb_job_order);
            for(size_t j=0;j<needed;j++)need[j]=job[j].k;
            /* A lone job keeps the solver's own contact-walk threads, which a
             * parallel region would serialize. */
            double started=ves_clock_sec();int jobs=(int)needed,j=0;
            if(jobs==1)ahb_wave_job(s,plan+wave[need[0]],work,ahb_live_deadline(deadline),fix+need[0],lone,wave_id-1);
            else{
#pragma omp parallel for schedule(dynamic,1) num_threads(workers)
                for(j=0;j<jobs;j++){
                    int t=0;
#ifdef _OPENMP
                    t=omp_get_thread_num();
#endif
                    size_t k=need[j];VesPool_job_enter();
                    ahb_wave_job(s,plan+wave[k],work+t,ahb_live_deadline(deadline),fix+k,1,wave_id-1);
                    VesPool_job_leave();
                }
            }
            correcting+=ves_clock_sec()-started;
            size_t fixes=0;for(size_t k=0;k<n;k++)fixes+=plan[wave[k]].status==1;
            corrections+=fixes;s->corrections+=fixes;if(fixes>s->widest)s->widest=fixes;
            for(size_t k=0;k<n;k++){
                AhbPlan *p=plan+wave[k];AhbFix *f=p->status==1?fix+k:NULL;size_t g=group[p->origin],parent=SIZE_MAX;
                int got=0,retry=0;
                s->n_changed=0;
                if(rc){ahb_fix_free(fix+k);continue;}
                if(!published[g])got=ahb_commit(s,p,f,&pub,0,&parent);
                else{
                    size_t succ=R.succ[p->origin];
                    if(p->status==0){
                        size_t successor=succ;
                        if(ahb_stale(s,&R,scratch,work[0].mark,p,&successor))retry=1;
                        else{p->x=successor;p->y=p->core;p->anchor=successor;got=ahb_commit(s,p,NULL,&pub,0,&parent);}
                    }
                    else if(f && ahb_fix_accepted(s,p,f)){
                        if(!ahb_conflicts(&f->out.best) && ahb_fix_valid(s,&R,scratch,work[0].mark,p,f,succ,wave_id)){
                            p->x=succ;p->y=p->core;p->anchor=succ;got=ahb_commit(s,p,f,&pub,1,&parent);
                        }else retry=1;
                    }
                    else got=ahb_commit(s,p,f,&pub,0,&parent);
                }
                ahb_fix_free(fix+k);
                if(retry){retried++;continue;}
                pending[wave[k]]=0;ahb_verdict_free(&p->verdict);
                if(p->refit){s->refits++;s->refit_rigid+=(size_t)(got>0 && p->status==0);}
                if(got<0){rc=-1;continue;}
                if(!got)continue;
                accepted++;published[g]=1;R.succ[p->origin]=parent;
                for(size_t q=0;q<s->n_changed;q++){
                    size_t c=changed[q];R.wave[c]=wave_id;
                    if(!R.dirty[c]){R.dirty[c]=1;R.link[c]=R.head[p->origin];R.head[p->origin]=c;}
                }
            }
            for(size_t k=0;k<n;k++)published[group[plan[wave[k]].origin]]=0;
        }
        s->changed=NULL;s->n_changed=0;s->deferred+=deferred;s->resurveys+=resurveyed;
        for(size_t k=0;k<m;k++)ahb_verdict_free(&plan[k].verdict);
        for(size_t n=0;n<R.nodes;n++)for(size_t d=R.head[n];d!=SIZE_MAX;d=R.link[d])R.dirty[d]=0;
        fprintf(stderr,"[bottom up] round %zu: %zu plans on %zu anchors in %zu waves, %zu accepted, %zu deferred, %zu surveyed again, %zu corrections, %zu retried, %zu skipped without news; "
            "survey %.1f s, corrections %.1f s, commits %.1f s\n",s->rounds,m,anchors,waves,accepted,deferred,resurveyed,corrections,retried,s->news_skipped-skipped,
            surveyed-round_started,correcting,ves_clock_sec()-surveyed-correcting);
        Arena_restore(arena,mark);
        /* Before a join phase, a round that accepts under
         * ASM_REPAIR_HIERARCHY_HANDOVER_ACCEPT of its plans hands over: its
         * pairs stay in the join phase's queue, and joins pay far better
         * (PHerc0139 10^3 r47: rounds 9-14 took 1,465 attempt-seconds for 18
         * merges, the first join round 1,475 for 670). */
        if(s->no_escalate && (double)accepted<ASM_REPAIR_HIERARCHY_HANDOVER_ACCEPT*(double)m){
            fprintf(stderr,"[bottom up] round %zu accepted %zu of %zu plans: handing over to the join phase\n",s->rounds,accepted,m);
            break;
        }
    }
    {
        long long c[11];ConvexQp_counts(c);size_t pr=0,ph=0;VesPool_counts(&pr,&ph);
        fprintf(stderr,"[bottom up] OSQP so far: %lld solves, %lld iterations (%.0f per solve), %lld at max_iter, %lld polished, %.1f s (setup %.1f s); "
            "solved in <100/<300/<1000/<2000/more iterations: %lld/%lld/%lld/%lld/%lld; pooled walks %zu borrowing %zu helpers\n",
            c[0],c[1],c[0]?(double)c[1]/(double)c[0]:0.0,c[2],c[3],1e-6*(double)c[4],1e-6*(double)c[5],c[6],c[7],c[8],c[9],c[10],pr,ph);
    }
    Arena_dispose(&pub.scratch);Arena_dispose(&scratch);Arena_dispose(&arena);return rc;
}
