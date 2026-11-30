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

/* (2026-11-02, hybrid re-flatten; docs/hybrid-bottom-up-reflatten-2026-11-02.md) the joint re-flatten of one local
 * field by the layer assembly's seed and SLIM, defined in asm_repair_hierarchy_reflatten.inc (included after the
 * layer assembly it composes); ahb_reflatten_join below measures and judges it as a ladder level. */
typedef struct AhbReflattenReport {
    int solved,work_expired,pace_stopped,qualified_stop,ordinary_accepted;
    size_t seams,rows,held,seeded,unseated,iterations,evaluations,factorizations,failing_seams,bad_charts;
    double energy_before,energy_after,violation_before,violation_after,seconds;
} AhbReflattenReport;
static int ahb_reflatten_field(Arena_T arena,AsmField *f,const uint8_t *fixed,int reseed,int iterations,
                               double connection_ratio,double work_limit,double *work_used,AhbReflattenReport *rep);

enum { AHB_LEAF=0, AHB_PARENT=1, AHB_REMNANT=2, AHB_EJECTED=3 };
static const char *const ahb_kind_name[4]={"leaf","parent","remnant","ejected"};

/* Why a reduction pass returned. Only CONVERGED means no eligible pair is
 * left (after escalation); HANDOVER is phase 1's early hand-over to the join
 * phase; the rest are bounded ends (a deadline, a stop file, a scheduler
 * slice's yield or wave bound) that leave work behind (2026-10-12: PHerc1218's
 * 18,000 s case ran out of time before its first merge and still exited 0). */
enum { AHB_END_NONE=0, AHB_END_CONVERGED, AHB_END_HANDOVER, AHB_END_DEADLINE, AHB_END_STOP, AHB_END_YIELD,
       AHB_END_WAVES, AHB_END_ERROR, AHB_END_COUNT };
static const char *ahb_end_name(int reason)
{
    static const char *const name[AHB_END_COUNT]={"unknown","converged","handover","deadline","stop_file","slice_yield",
                                                   "slice_waves","error"};
    return reason>=0 && reason<AHB_END_COUNT?name[reason]:"unknown";
}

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

/* A chart's immutable UV buffer can be referenced through a composed rigid
 * placement until a local field or a durable checkpoint needs coordinates. */
typedef struct AhbLazyPose {
    double origin[2],target[2],matrix[4],box[4];
    int pending;
} AhbLazyPose;
typedef int (*AhbGeometryReader)(void *context,size_t chart,Arena_T arena,AsmChart *out);

enum { AHB_JOIN_PROPOSED=1,AHB_JOIN_TORN=2,AHB_JOIN_ORIGINAL_REQUIRED=4 };

typedef struct AhbState {
    AsmRun *run;
    Arena_T arena;
    AhbNode *node;
    size_t *owner,*next,*source_group;
    uint8_t *input_mirror; /* each chart's MIRROR bit as first read: the presentation gauge */
    uint8_t *incumbent;    /* certified in a kept-shape input checkpoint: ejected only for conflicts among themselves */
    int preserve_roots;   /* recovery preserves whole input pieces and every accepted connection */
    int contact_progress; /* ahb_better's contact-area tie-break (ASM_REPAIR_HIERARCHY_CONTACT_PROGRESS_PREFERENCE) */
    size_t *rel_first,*rel_list; /* required relations between distinct charts, per chart */
    size_t *cut_first,*cut_rel;  /* each chart's required cut seams (a == b) */
    double *box;                 /* [4*nc] placed_uv bounds: umin, vmin, umax, vmax */
    size_t nodes,capacity,leaves,roots,merges,attempts,ejected,first_attempt,limited,stalled,workers;
    double leaf_area,merged_area;
    AhbRefusal *refusal;
    size_t refusals,refusal_capacity;
    size_t *slot,slots;
    double min_seconds,seconds_per_mface; /* per-attempt allowance; tests shorten it */
    double restoration_seconds; /* transient explicit join allowance; 0 uses the campaign default */
    double connection_metric_ratio; /* explicit recovery policy, persisted on accepted charts */
    double join_attempt_sec;     /* the join phase's cap on it (ASM_REPAIR_HIERARCHY_JOIN_ATTEMPT_SEC; VES_ASSEMBLY_JOIN_ATTEMPT_SEC) */
    double work_rate;            /* (2026-11-02) VES_ASSEMBLY_WORK_ALLOWANCE: evaluated faces per allowance second; 0 = off */
    double restore_work_rate;    /* ... and in complete-component join restorations */
    int union_order;             /* (2026-11-02) VES_ASSEMBLY_ESCALATION_ORDER=1: escalated waves start jobs by union faces */
    /* (2026-11-02, hybrid re-flatten) VES_ASSEMBLY_REFLATTEN=<mode>[,<reseed>[,<hops>[,<max faces>[,<widen>]]]], else the
     * constants: mode 0 off, 1 the re-flatten before the restoration, 2 after it; totals accumulated at commit (serial) */
    int reflatten_mode,reflatten_reseed,reflatten_widen;size_t reflatten_hops,reflatten_max_faces;
    size_t reflatten_tried,reflatten_adopted,reflatten_levels,reflatten_expired,reflatten_hopeless,reflatten_stacked;
    double reflatten_seconds,reflatten_work;
    FILE *reflatten_ledger;      /* hierarchy_reflatten.csv: one row per attempt that ran a re-flatten */
    int work_budget;             /* deterministic numerical attempts; scheduler wall limits apply between attempts */
    size_t *changed,n_changed;   /* charts the last publish moved or re-owned (a round's buffer, else NULL) */
    size_t rounds,deferred;      /* reduction rounds run; plans that waited for the next round */
    const AsmWinding *winding;   /* the stacked-layer certificate's tables (NULL = off) */
    int duplicates;              /* v4: duplicated surfaces are conflicts too (ASM_WINDING_EJECT_DUPLICATES; the subregion tightener sets it) */
    size_t refused_stacked_layers,refused_winding_cycles,refused_layer_loss;
    /* (2026-11-04) the overlap fix (ASM_REPAIR_HIERARCHY_OVERLAP_FIX; VES_ASSEMBLY_OVERLAP_FIX): AHB_OVERLAP_* bits; and the
     * join-phase rigid fits it sent to the correction instead of refusing them as stacked (counted at commit) */
    int overlap_fix;size_t stacked_deferred;
    int held_no_eject;size_t held_n,held_no_eject_refusals;uint8_t *held_rel; /* (2026-11-05) ASM_REPAIR_HIERARCHY_HELD_NO_EJECT:
                           * the relations the hold made obligations (the first held_n indexed), the merges it refused */
    size_t stacked_layer_plans;  /* v3: plans routed to correction by fused layer pairs */
    size_t onto;                 /* corrections published onto a lineage that changed in their wave */
    size_t resurveys,refits,refit_rigid; /* surveys taken again in a round; single-pair poses committed, and of those rigid */
    size_t budget_level;         /* corrections get 4^level times their allowance; raised when the reduction converges */
    int no_escalate;             /* converge at the current budget without raising it (phase 1 before the join phase) */
    int skip_escalation;         /* (2026-11-02, flex7) VESUVIUS_BU_NO_ESCALATE: the join phase converges at its base allowance,
                                    without the escalation round and without phase 1's handover rule */
    size_t waves,corrections,widest; /* commit waves, corrections computed, most corrections in one wave */
    size_t *frame;               /* [capacity] each node's frame lineage: a parent keeps its anchor's */
    size_t *refused_frame,*refused_stamp; /* [capacity] a core's last geometric refusal: that anchor's frame, the stamp then */
    size_t *refused_level;       /* [capacity] the budget level of that refusal when it was budget-limited, else SIZE_MAX */
    double *refused_box;         /* [4*capacity] where that refusal's pose landed the core, in the anchor's frame */
    size_t *stamp_of,stamp;      /* [nc] the publish stamp of each chart's last move or arrival; publishes so far */
    size_t news_skipped;         /* plans not made: nothing near a refused core had changed */
    /* This pass only: summed attempt wall seconds, NOT elapsed or CPU time.
     * Discarded surveys/fixes are charged even if a later retry succeeds. */
    double accepted_work,refused_work,discarded_work;
    size_t layer_cut_withheld;   /* sole-link candidates withheld because the layer cut dropped them */
    int no_eject;                /* the join phase: only a minor ejection (ahb_eject_ok) */
    uint8_t *join_marked;        /* [n_rels] AHB_JOIN_*; accepted links lock, deferred links restore their original status */
    size_t batch_plans,batch_waves; /* 0 keeps the legacy uninterrupted reduction */
    int batch_done;              /* true only on convergence/handover, never on a bounded yield */
    int end_reason;              /* why the last ahb_reduce returned (AHB_END_*); only CONVERGED exhausts the frontier */
    int widen;                   /* extra band levels after one that did not improve (VES_ASSEMBLY_WIDEN, else the constant) */
    size_t widened_levels,widened_accepts; /* this process: levels so taken; accepted merges that took one */
    /* this process, corrections [0] refused / [1] accepted: contact edges, of them seam-joined, wall layer
     * pairs, duplicate layer pairs, other; and the attempts counted (AhbOutcome ce_*) */
    size_t contact_anatomy[2][6];
    int cheap_only;              /* transient rigid frontier; deferred pairs persist in refusal records */
    AhbLazyPose *lazy;            /* optional composed placements, never authority to accept a join */
    size_t lazy_moves,lazy_vertices,lazy_flushed;
    AhbGeometryReader geometry_reader;
    void *geometry_context;
    const uint8_t *has_uv,*has_placed; /* verified presence in reference storage; no placeholder pointers */
    FILE *ledger,*ejections,*conflicts;
    struct AhbLcap *lcap;
    int dataflow;          /* (2026-11-05) VES_ASSEMBLY_DATAFLOW: rounds as a dataflow, canonicalized (AhbDataflow) */   /* (2026-11-05) the dataflow round's ledger capture (AhbLcap), NULL otherwise */
} AhbState;

/* Trial source joins are not durable obligations. A recorded tear is cleared
 * only while its proposal is evaluated, then either locked by the complete
 * parent certificate or restored before export/checkpoint. */
static void ahb_release_join_proposals(const AhbState *s,AsmRun *run)
{
    if(!s->preserve_roots || !s->join_marked)return;
    for(size_t i=0;i<run->n_rels;i++)if(s->join_marked[i]){
        AsmRelation *r=run->rels+i;uint8_t mark=s->join_marked[i];
        r->continuity&=~(uint32_t)ASM_CONT_REQUIRED;
        if(mark&AHB_JOIN_TORN)r->flags|=ASM_REL_TORN;
        if(mark&AHB_JOIN_ORIGINAL_REQUIRED)r->continuity|=ASM_CONT_REQUIRED;
    }
}

static int ahb_registered(const AhbState *s,size_t c)
{
    if(!s->geometry_reader)return AsmChart_registered(s->run->charts+c);
    const AsmChart *ch=s->run->charts+c;
    return s->has_uv[c] && !(ch->flags&ASM_CHART_EXCLUDED_MASK) && ch->placed && ch->placement_state!=ASM_PLACE_NONE;
}
static int ahb_placed(const AhbState *s,size_t c)
{return s->geometry_reader?s->has_placed[c]!=0:s->run->charts[c].placed_uv!=NULL;}

/* (2026-11-05, vesuvius-c-4c) While a dataflow round runs, the commit-time ledger rows (0 hierarchy_merges, 1 hierarchy_reflatten,
 * 2 hierarchy_ejected) go to memory; ahb_df_canonical writes them in the wave schedule's order. Otherwise they go to the file. */
#include <stdarg.h>
typedef struct AhbLcap { char *buf[3]; size_t len[3],cap[3]; } AhbLcap;
static int ahb_lprintf(AhbState *s,FILE *fp,int which,const char *fmt,...)
{
    va_list ap;va_start(ap,fmt);int n;
    if(s->lcap){
        AhbLcap *c=s->lcap;va_list aq;va_copy(aq,ap);int need=vsnprintf(NULL,0,fmt,aq);va_end(aq);
        if(need<0){va_end(ap);return -1;}
        if(c->len[which]+(size_t)need+1>c->cap[which]){
            size_t want=c->cap[which]?2*c->cap[which]:65536;while(want<c->len[which]+(size_t)need+1)want*=2;
            char *b=realloc(c->buf[which],want);if(!b){va_end(ap);return -1;}c->buf[which]=b;c->cap[which]=want;
        }
        n=vsnprintf(c->buf[which]+c->len[which],(size_t)need+1,fmt,ap);if(n>0)c->len[which]+=(size_t)n;
    }else n=vfprintf(fp,fmt,ap);
    va_end(ap);return n;
}
static int ahb_lflush(const AhbState *s,FILE *fp){return s->lcap?0:fflush(fp);}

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
    if(!strcmp(r->reason,"deferred_correction"))return s->cheap_only;
    /* A scheduler slice ending is not evidence against the geometry. */
    if(s->batch_plans && !r->terminal && !strcmp(r->reason,"deadline"))return 0;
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
    if(s->lazy){
        s->lazy[c].pending=0; /* caller just installed explicit current UV */
        if(s->geometry_reader && ch->placed_uv && ch->nv){
            memcpy(s->lazy[c].origin,ch->placed_uv,2*sizeof(double));memcpy(s->lazy[c].box,b,4*sizeof(double));
        }
    }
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
/* (2026-11-02, vesuvius-c-4c) Set by the bottom-up case (ahb_case): its leaf recoveries and cut leaves are bounded by
 * solver work like its corrections, not by ASM_REPAIR_HIERARCHY_LEAF_RECOVER_SEC / _CUT_SEC of wall time, so a loaded
 * machine cannot change which leaves certify. Other callers of these helpers keep their wall allowances. */
static int ahb_leaf_work_budget=0;
static int ahb_leaf_certify_relations(const AsmRun *run,Arena_T scratch,size_t c,const size_t *cut_rel,size_t cuts,double *uv,const char **reason)
{
    AsmChart candidate=run->charts[c];
    if(!AsmChart_in_layout(&candidate)){*reason="excluded_source_chart";return 0;}
    candidate.id=0;candidate.placed=1;candidate.placement_state=ASM_PLACE_ROOT;
    AsmRun one={0};one.arena=scratch;one.charts=&candidate;one.n_charts=1;one.corr=run->corr;one.n_corr=run->n_corr;
    if(cuts){
        one.rels=ARENA_ALLOC(scratch,cuts*sizeof *one.rels);one.n_rels=cuts;
        for(size_t k=0;k<cuts;k++){one.rels[k]=run->rels[cut_rel[k]];one.rels[k].a=one.rels[k].b=0;}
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
        if(ahb_leaf_work_budget)opts.work_budget=1;
        else opts.deadline=ves_clock_sec()+ASM_REPAIR_HIERARCHY_LEAF_RECOVER_SEC;
        const char *why=NULL;
        int api_ok=api_recover(f,&candidate,scratch,&opts,&why,NULL);
        if(!api_ok || !apa_chart_metric(f,0)){
            /* A proved orientation obstruction: no map of the whole chart
             * inside the band exists; the case opens it (ahb_cut_leaves). */
            if(why && !strcmp(why,"intrinsic_source_needs_cut"))*reason="leaf_needs_cut";
            /* (2026-11-05) the refusal's sub-reason, so a run's log shows why a leaf kept its original metric */
            else fprintf(stderr,"[bottom up] leaf %zu: leaf_original_metric (%s)\n",c,
                         !api_ok?(why?why:"recovery refused"):"the recovered map is outside the metric band");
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

static int ahb_leaf_certify(const AhbState *s,Arena_T scratch,size_t c,double *uv,const char **reason)
{return ahb_leaf_certify_relations(s->run,scratch,c,s->cut_rel+s->cut_first[c],s->cut_first[c+1]-s->cut_first[c],uv,reason);}

/* Registers a certified chart as a leaf root with the coordinates `uv`. */
static void ahb_chart_leaf(AsmChart *ch,size_t c)
{
    ch->placed=1;ch->placement_state=ASM_PLACE_ROOT;ch->placement_group=(int32_t)c;ch->placement_parent=-1;
    ch->placement_support=0;ch->placement_rms=0;ch->pose_x=ch->pose_y=ch->pose_theta=0;
}

static void ahb_leaf_register_summary(AhbState *s,size_t c)
{
    AsmChart *ch=s->run->charts+c;ahb_chart_leaf(ch,c);
    s->node[c]=(AhbNode){{SIZE_MAX,SIZE_MAX},SIZE_MAX,c,c,1,ch->nf,0,0,AHB_LEAF,ch->area3d};
    s->owner[c]=c;s->next[c]=SIZE_MAX;s->leaves++;s->roots++;s->leaf_area+=ch->area3d;
}

static void ahb_leaf_register(AhbState *s,size_t c,double *uv)
{s->run->charts[c].placed_uv=uv;ahb_leaf_register_summary(s,c);ahb_chart_box(s,c);}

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

static int ahb_cover_greedy(Arena_T arena,const AhbGraph *g,const AhbConflict *edge,size_t edges,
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

/* The exact cover (2026-10-13; the user: "Do both those potential side opportunities"). VES_ASSEMBLY_EXACT_COVER=1, else
 * ASM_REPAIR_HIERARCHY_EXACT_COVER, replaces the greedy pick on every connected component of the live conflicts that is
 * bipartite with the minimum total removal cost -- the greedy's weights (ahb_removal_costs, from the input state) -- as
 * a minimum s-t cut (Konig-Egervary; Dinic, common/maxflow): one side's charts on source arcs, the other side's on sink
 * arcs, the conflicts uncuttable between them. A component with an odd cycle keeps the greedy. The greedy's passes stay:
 * pass 0 removes a newcomer in conflict with a protected chart and leaves conflicts between two protected charts to
 * pass 1; a self-conflict removes its chart; ties lean to removing charts of `prefer`, as the greedy's do. */
static int ahb_exact_cover_on(void)
{
    const char *e=getenv("VES_ASSEMBLY_EXACT_COVER");
    return e && *e?strtol(e,NULL,10)!=0:ASM_REPAIR_HIERARCHY_EXACT_COVER;
}

static int ahb_cover_exact(Arena_T arena,const AhbGraph *g,const AhbConflict *edge,size_t edges,
                           const size_t *owner,size_t prefer,const uint8_t *protect,uint8_t *removed)
{
    size_t nc=g->run->n_charts;Arena_Mark mark=Arena_save(arena);int rc=0;
    size_t *slot=ARENA_ALLOC(arena,(nc?nc:1)*sizeof *slot);
    double *loss=ARENA_ALLOC(arena,(g->charts?g->charts:1)*sizeof *loss);
    ahb_removal_costs(arena,g,removed,slot,loss);           /* the greedy's weights, from the input state */
    size_t *index=ARENA_ALLOC(arena,(nc?nc:1)*sizeof *index);
    for(size_t k=0;k<g->charts;k++)index[g->chart[k]]=SIZE_MAX;
    size_t *live=ARENA_ALLOC(arena,(edges?edges:1)*sizeof *live),*node=ARENA_ALLOC(arena,(edges?2*edges:1)*sizeof *node);
    AhbConflict *rest=ARENA_ALLOC(arena,(edges?edges:1)*sizeof *rest);
    for(int pass=protect?0:1;pass<2 && !rc;pass++){
        Arena_Mark pass_mark=Arena_save(arena);
        for(size_t e=0;e<edges;e++){                        /* forced: a self-conflict; a newcomer against a protected chart */
            size_t u=edge[e].u,v=edge[e].v;
            if(removed[u] || removed[v])continue;
            int pu=protect && protect[u],pv=protect && protect[v];
            if(!pass && pu && pv)continue;                  /* waits for pass 1 */
            if(u==v){removed[u]=1;continue;}
            if(!pass && pu!=pv)removed[pu?v:u]=1;
        }
        size_t nl=0,n=0;
        for(size_t e=0;e<edges;e++){
            size_t u=edge[e].u,v=edge[e].v;
            if(removed[u] || removed[v] || u==v)continue;
            if(!pass && protect && (protect[u] || protect[v]))continue;
            live[nl++]=e;
            if(index[u]==SIZE_MAX){index[u]=n;node[n++]=u;}
            if(index[v]==SIZE_MAX){index[v]=n;node[n++]=v;}
        }
        if(nl){
            /* the live conflicts' adjacency; each component 2-coloured (BFS), an odd cycle marks it */
            size_t *first=ARENA_CALLOC(arena,n+1,sizeof *first),*fill=ARENA_CALLOC(arena,n,sizeof *fill);
            size_t *adj=ARENA_ALLOC(arena,2*nl*sizeof *adj),*comp=ARENA_ALLOC(arena,n*sizeof *comp),*queue=ARENA_ALLOC(arena,n*sizeof *queue);
            int8_t *colour=ARENA_ALLOC(arena,n);uint8_t *odd=ARENA_CALLOC(arena,n,1);
            for(size_t k=0;k<nl;k++){first[index[edge[live[k]].u]+1]++;first[index[edge[live[k]].v]+1]++;}
            for(size_t j=0;j<n;j++)first[j+1]+=first[j];
            for(size_t k=0;k<nl;k++){
                size_t a=index[edge[live[k]].u],b=index[edge[live[k]].v];
                adj[first[a]+fill[a]++]=b;adj[first[b]+fill[b]++]=a;
            }
            size_t ncomp=0;
            for(size_t j=0;j<n;j++)colour[j]=-1;
            for(size_t s0=0;s0<n;s0++){
                if(colour[s0]>=0)continue;
                size_t head=0,tail=0;colour[s0]=0;comp[s0]=ncomp;queue[tail++]=s0;
                while(head<tail){
                    size_t a=queue[head++];
                    for(size_t t=first[a];t<first[a+1];t++){
                        size_t b=adj[t];
                        if(colour[b]<0){colour[b]=(int8_t)(1-colour[a]);comp[b]=ncomp;queue[tail++]=b;}
                        else if(colour[b]==colour[a])odd[ncomp]=1;
                    }
                }
                ncomp++;
            }
            /* the bipartite components: one min cut; integer capacities, ties toward removing `prefer`'s charts */
            Maxflow_T mf=Maxflow_new(arena,(int32_t)n,nl);
            const int64_t inf=(int64_t)1<<60;
            size_t exact_nodes=0,nrest=0;
            for(size_t j=0;j<n;j++){
                if(odd[comp[j]])continue;
                size_t c=node[j];
                int64_t cap=2*(int64_t)llround(loss[slot[c]]*256.0)+(owner && owner[c]==prefer?0:1);
                if(colour[j]==0)Maxflow_add_terminal(mf,(int32_t)j,cap,0);else Maxflow_add_terminal(mf,(int32_t)j,0,cap);
                exact_nodes++;
            }
            for(size_t k=0;k<nl;k++){
                size_t a=index[edge[live[k]].u],b=index[edge[live[k]].v];
                if(odd[comp[a]]){rest[nrest++]=edge[live[k]];continue;}
                if(colour[a]==0)Maxflow_add_edge(mf,(int32_t)a,(int32_t)b,inf,0);else Maxflow_add_edge(mf,(int32_t)b,(int32_t)a,inf,0);
            }
            if(exact_nodes){
                Maxflow_solve(mf);
                for(size_t j=0;j<n;j++){
                    if(odd[comp[j]])continue;
                    int source=Maxflow_in_source_side(mf,(int32_t)j);
                    if((colour[j]==0 && !source) || (colour[j]==1 && source))removed[node[j]]=1;
                }
            }
            for(size_t j=0;j<n;j++)index[node[j]]=SIZE_MAX;
            /* the components with an odd cycle: the greedy, both ends removable in this pass */
            if(nrest && ahb_cover_greedy(arena,g,rest,nrest,owner,prefer,NULL,removed))rc=-1;
        }
        Arena_restore(arena,pass_mark);
    }
    Arena_restore(arena,mark);
    return rc;
}

/* (2026-11-02, flex8) conflict edges with an endpoint outside the graph's charts, dropped by ahb_cover (a guard: a kept
 * survey verdict naming charts an ejection took out of the union -- ahb_stale now resurveys those plans) */
static size_t ahb_cover_dropped_edges=0;

static int ahb_cover(Arena_T arena,const AhbGraph *g,const AhbConflict *edge,size_t edges,
                     const size_t *owner,size_t prefer,const uint8_t *protect,uint8_t *removed)
{
    size_t nc=g->run->n_charts,kept=0;Arena_Mark mark=Arena_save(arena);
    uint8_t *in=ARENA_CALLOC(arena,nc?nc:1,1);
    for(size_t k=0;k<g->charts;k++)if(g->chart[k]<nc)in[g->chart[k]]=1;
    AhbConflict *keep=ARENA_ALLOC(arena,(edges?edges:1)*sizeof *keep);
    for(size_t e=0;e<edges;e++)if(edge[e].u<nc && edge[e].v<nc && in[edge[e].u] && in[edge[e].v])keep[kept++]=edge[e];
    if(kept<edges){
        size_t total=0;
#pragma omp critical(ahb_cover_dropped)
        {ahb_cover_dropped_edges+=edges-kept;total=ahb_cover_dropped_edges;}
        if(total<=edges-kept+16)fprintf(stderr,"[bottom up] cover: %zu conflict edge(s) leaving the union's %zu charts dropped (%zu so far)\n",
            edges-kept,g->charts,total);
    }
    int rc=ahb_exact_cover_on()?ahb_cover_exact(arena,g,keep,kept,owner,prefer,protect,removed)
                               :ahb_cover_greedy(arena,g,keep,kept,owner,prefer,protect,removed);
    Arena_restore(arena,mark);return rc;
}

typedef struct AhbEval {
    int complete;
    size_t forced,seam_edges,contact_edges,contact_pairs,removed,components,parent_root;
    double violation,contact_area,parent_area,removed_area;
    size_t released;   /* failing seams released by the join phase: the parent needs one component */
} AhbEval;

static size_t ahb_conflicts(const AhbEval *e){return e->forced+e->seam_edges+e->contact_edges;}

/* Keep measured progress as the next correction's starting point. One chart
 * pair can contain many overlapping faces: reducing its area does not change
 * the conflict count until the very last overlap is cleared. Discarding that
 * progress reset PHerc1203's missing-chart retries to their rigid placement.
 * This orders working iterates only; publication still requires the ordinary
 * source/metric/seam/contact certificate or the existing ejection rules.
 * The tie-break is gated (contact_progress = ASM_REPAIR_HIERARCHY_CONTACT_PROGRESS_PREFERENCE,
 * default off): off, the order is complete, larger certified parent, fewer
 * conflicts, and no residual magnitude breaks a tie. */
static int ahb_better(const AhbEval *x,const AhbEval *y,int contact_progress)
{
    if(x->complete!=y->complete)return x->complete>y->complete;
    if(x->parent_area!=y->parent_area)return x->parent_area>y->parent_area;
    if(ahb_conflicts(x)!=ahb_conflicts(y))return ahb_conflicts(x)<ahb_conflicts(y);
    /* A smaller residual cannot pay for new metric failures, released seams,
     * different cut counts, or an incomplete contact walk. */
    return contact_progress && x->complete && x->contact_edges && x->forced==y->forced && x->seam_edges==y->seam_edges &&
        x->contact_edges==y->contact_edges && x->released==y->released && x->removed==y->removed &&
        x->components==y->components && isfinite(x->contact_area) && isfinite(y->contact_area) &&
        x->contact_area>=0 && y->contact_area>0 &&
        x->contact_area<y->contact_area*(1.0-ASM_REPAIR_HIERARCHY_CONTACT_PROGRESS);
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

#include "asm_repair_hierarchy_lazy.inc"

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
    double connection_metric_ratio;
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
    out->connection_metric_ratio=s->connection_metric_ratio;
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
        size_t c=chart[i];AsmChart *ch=m->charts+i;if(ahb_read_current(arena,s,c,ch))return -1;
        ch->id=(int32_t)i;ch->placed=1;ch->placement_state=ASM_PLACE_ROOT;
        int core=motion && s->owner[c]==core_node;
        if(override && override[c])ch->placed_uv=override[c];
        else if(core){
            double *uv=ARENA_ALLOC(arena,2*ch->nv*sizeof *uv);
            for(size_t v=0;v<ch->nv;v++)ahb_move(motion,ch->placed_uv+2*v,uv+2*v);
            ch->placed_uv=uv;
        }
        if(core && motion->reflect)ch->flags^=ASM_CHART_MIRROR;
    }
    out->field=AsmField_new_local(arena,m,NULL,NULL);
    if(!out->field)return -1;
    out->connection_metric_ratio=fmax(out->connection_metric_ratio,out->field->connection_metric_ratio);
    out->field->connection_metric_ratio=out->connection_metric_ratio;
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

#include "asm_repair_hierarchy_boxes.inc"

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
    for(size_t i=0;i<k;i++){
        if(!(L->connection_metric_ratio>1)){if(!apa_chart_metric(f,i))m->forced_local[i]=1;continue;}
        size_t first=f->face_offset[i];
        if(first==SIZE_MAX || !f->run->charts[i].nf){m->forced_local[i]=1;continue;}
        for(size_t j=0;j<f->run->charts[i].nf;j++){
            size_t t=first+j;double jac[4],lo,hi,det;AsmField_face(f,t,f->uv,jac,&lo,&hi,&det);
            if(!UvGuard_positive(f->uv,f->faces+3*t) || !AsmMetric_connection_bound(lo,hi,L->connection_metric_ratio))m->forced_local[i]=1;
        }
    }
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

/* A lower bound on the area any cover of the source-layer conflicts must
 * eject. Assign weight to an edge only from the remaining area capacity of
 * BOTH endpoints: this is a feasible weighted-vertex-cover dual, including
 * stars and duplicate edges (summing min(area[a],area[b]) is not a bound).
 * A truncated list only weakens the bound. These conflicts come from source
 * normals and the required-seam graph; moving UVs cannot clear them. */
static double ahb_layer_loss_bound(const AsmRun *run,const int32_t *pair,size_t n)
{
    size_t chart[2*ASM_WINDING_FUSED_CAP],used=0;
    double left[2*ASM_WINDING_FUSED_CAP],bound=0;
    if(n>ASM_WINDING_FUSED_CAP)n=ASM_WINDING_FUSED_CAP;
    for(size_t i=0;i<n;i++){
        size_t slot[2];
        for(size_t j=0;j<2;j++){
            int32_t c=pair[2*i+j];
            if(c<0 || (size_t)c>=run->n_charts)return 0;
            size_t k=0;while(k<used && chart[k]!=(size_t)c)k++;
            if(k==used){
                double a=run->charts[c].area3d;
                if(!isfinite(a) || a<0)return 0;
                chart[used]=(size_t)c;left[used++]=a;
            }
            slot[j]=k;
        }
        double take=fmin(left[slot[0]],left[slot[1]]);
        bound+=take;left[slot[0]]-=take;
        if(slot[1]!=slot[0])left[slot[1]]-=take;
    }
    return bound;
}

/* (2026-11-02, flex7) the join phase's ejection limit: ASM_REPAIR_HIERARCHY_JOIN_EJECT_FRACTION, or VESUVIUS_BU_JOIN_EJECT
 * (a fraction in (0, 0.5]) read once by the case at the join phase (ahb_join_prepare); used by the layer-loss pre-check and
 * by ahb_eject_ok alike. */
static double ahb_join_eject_fraction=ASM_REPAIR_HIERARCHY_JOIN_EJECT_FRACTION;

static double ahb_join_eject_value(const char *e)
{
    if(!e || !*e)return ASM_REPAIR_HIERARCHY_JOIN_EJECT_FRACTION;
    char *end=NULL;double v=strtod(e,&end);
    return end!=e && isfinite(v) && v>0 && v<=0.5?v:ASM_REPAIR_HIERARCHY_JOIN_EJECT_FRACTION;
}

static int ahb_layer_loss_impossible(double anchor,double core,double bound,int join_phase)
{
    double limit=fmin(anchor,core);
    if(join_phase)limit*=ahb_join_eject_fraction;
    /* Borderline bounds go to the existing full judge; reject only with a
     * margin against accumulation/subtraction roundoff. */
    return isfinite(bound) && isfinite(limit) && bound>limit+1e-9*fmax(1,fmax(anchor,core));
}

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

enum { AHB_OVERLAP_REFLATTEN=1,AHB_OVERLAP_STACKED=2 };

/* (2026-11-04, the overlap fix) Contact edges of a verdict whose two charts are a relate layer pair (a wall or a duplicated
 * surface in the stacked-layer certificate's tables): 3-D evidence that the overlap is stacked material. */
static size_t ahb_contact_layer_pairs(const AsmWinding *w,const AhbVerdict *v)
{
    size_t n=0;
    if(!w || !v->edge)return 0;
    for(size_t j=v->seam_edges;j<v->edges;j++){
        size_t a=v->edge[j].u,b=v->edge[j].v;
        if(a>=w->n_charts)continue;
        for(size_t i=w->pair_first[a];i<w->pair_first[a+1];i++){
            const AsmWindingPair *q=w->pair+w->pair_list[i];
            if(q->valid && ((size_t)q->a==b || (size_t)q->b==b)){n++;break;}
        }
    }
    return n;
}

/* (2026-11-04, the overlap fix, AHB_OVERLAP_STACKED) A join-phase rigid fit stacked past ASM_REPAIR_HIERARCHY_JOIN_STACKED
 * of its smaller side is refused on that 2-D overlap only when 3-D does not contradict it: without the certificate, or
 * with a fused wall or duplicated surface in the union (fused), or with a contacting chart pair that is a layer pair.
 * Otherwise the overlap is the flat layout's, and the fit goes to the correction. */
static int ahb_stacked_overlap_deferred(int overlap_fix,const AsmWinding *w,size_t fused,const AhbVerdict *v)
{
    return (overlap_fix&AHB_OVERLAP_STACKED) && w && !fused && v->complete && !ahb_contact_layer_pairs(w,v);
}

/* (2026-11-04, the overlap fix, AHB_OVERLAP_REFLATTEN) A re-flatten ladder whose band level did not improve and may not widen
 * further goes straight to the complete union's joint SLIM, once, while the union is under the face cap: the band levels
 * re-lay the conflicts' neighbourhood, the complete union spreads a loop's drift over all of it ("flatten once"). Without the
 * bit, a stall after the allowed widening ends the ladder (the 11-02 hybrid's rule). */
static int ahb_reflatten_jump_complete(int overlap_fix,size_t forced,int complete_tried,size_t hops,size_t max_hops,
                                       size_t union_faces,size_t max_faces)
{
    return (overlap_fix&AHB_OVERLAP_REFLATTEN) && !forced && !complete_tried && hops<=max_hops && union_faces<=max_faces;
}

/* (2026-11-04, the overlap fix, AHB_OVERLAP_REFLATTEN) The re-flatten's contact completion ends like a join restoration:
 * the give-up after a failed contact separation with contacts left, and the closure stall, under the restoration's own
 * switches (VES_ASSEMBLY_RESTORE_GIVE_UP, VES_ASSEMBLY_CLOSURE_STALL). Without the bit the options are left as they were. */
static void ahb_overlap_cleanup_opts(int overlap_fix,AsmRepairOpts *o)
{
    if(!(overlap_fix&AHB_OVERLAP_REFLATTEN))return;
    const char *g=getenv("VES_ASSEMBLY_RESTORE_GIVE_UP"),*c=getenv("VES_ASSEMBLY_CLOSURE_STALL");
    o->give_up_unseparated=g && *g?*g!='0':ASM_REPAIR_RESTORE_GIVE_UP;
    o->closure_stall=c && *c?*c!='0':ASM_REPAIR_CLOSURE_STALL;
    /* ... and its closure ladder keeps the join restoration's measured pace (ASM_RESTORATION_PROGRESS_*; the same
     * VES_ASSEMBLY_RESTORE_PROGRESS=0 control): carried at its recent geometric pace through the ladder's remaining
     * iterations, a closure that would still miss ASM_RESTORATION_PROGRESS_VOX ends (PHerc1203 crop: a completion's
     * closure at ~490 s per QP and 0.06% per step on a 126,661-face union). MEASURED WORSE and left off: ending the
     * completion when its clearance stalled or was stuck (opts.give_up_stalled_clearance) -- on C4 the source
     * restoration it skipped had been finishing those contacts (overlap refusals 12 -> 16, ejected area 14k -> 27k). */
    const char *rp=getenv("VES_ASSEMBLY_RESTORE_PROGRESS");
    o->restore_progress=rp && *rp?strtol(rp,NULL,10)!=0:ASM_RESTORATION_PROGRESS_STOP;
    o->restore_progress_window=ASM_RESTORATION_PROGRESS_WINDOW;o->restore_progress_min_steps=ASM_RESTORATION_PROGRESS_MIN_STEPS;
    o->restore_progress_vox=ASM_RESTORATION_PROGRESS_VOX;
    o->restore_work_stop=ars_work_stop_setting();   /* (2026-11-05) and a step-work-capped closure QP ends its ladder */
    o->give_up_stalled_clearance=0;
}

/* (2026-11-04, the overlap fix, AHB_OVERLAP_REFLATTEN) In every phase, a correction whose best state still has contact edges
 * is re-flattened before it is refused or ejects charts: the union complete and unfused under a live certificate. */
static int ahb_overlap_reflatten_eligible(int overlap_fix,const AsmWinding *w,int cheap_only,int rigid_only,size_t fused,
                                          const AhbEval *best,double now,double deadline)
{
    return (overlap_fix&AHB_OVERLAP_REFLATTEN) && w && !cheap_only && !rigid_only && !fused && best->complete &&
           best->contact_edges>0 && now<deadline;
}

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
    size_t interface_held; /* (2026-11-05) interface seams the hold made obligations (ASM_REPAIR_HIERARCHY_HELD_NO_EJECT) */
    size_t origin; /* the round-start anchor; anchor may become its successor */
    size_t surveyed_wave; /* s->waves before the state its survey measured */
    int resurvey,refit;   /* survey again this wave; the pose came from a single-pair fit */
    int rigid_only;       /* stacked: the correction decides on the rigid state (ahb_stacked_rigid) */
    int stacked_deferred; /* (2026-11-04) a join-phase stacked fit sent to the correction by the overlap fix */
    size_t fused;         /* fused wall layer pairs the survey found across the merge (the certificate) */
    double layer_loss_bound; /* minimum source area any cover must eject */
    AhbVerdict verdict;   /* the survey's measurement, kept when a correction follows */
    int status; /* 0 rigid certificate, 1 correction, 2 refused, 3 deadline, 4 deferred correction */
    const char *reason;
    AhbMotion motion;
    AhbEval eval;
    double seconds,discarded_seconds;
} AhbPlan;

/* Diagnostic capture: the attempt's best union state, never published. */
typedef struct AhbCapture {
    Arena_T arena;
    double *uv;
    uint8_t *member,*core,*removed;
    size_t nv;
    AhbEval eval;
    int reflected;
    const char *reason;int rf_tried,rf_adopted;size_t rf_levels;   /* (2026-11-02) the attempt's outcome, for attempt.json */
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

#include "asm_repair_hierarchy_surface.inc"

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
    double started=ves_clock_sec();p->discarded_seconds+=p->seconds;p->seconds=0;
    ahb_verdict_free(&p->verdict);ahb_order_pair(s,p);
    p->status=2;p->reason="parent_field_failed";p->interface=0;p->interface_held=0;p->refit=0;p->rigid_only=0;p->surveyed_wave=wave;p->fused=0;p->layer_loss_bound=0;
    p->stacked_deferred=0;
    memset(&p->eval,0,sizeof p->eval);memset(&p->motion,0,sizeof p->motion);p->local_charts=p->local_faces=0;
    if(ves_clock_sec()>=deadline){p->status=3;p->reason="deadline";p->seconds=0;return;}
    if(s->work_budget)deadline=DBL_MAX;
    const AsmRun *run=s->run;
    Arena_T arena=Arena_new_sized((size_t)1<<22),scratch=Arena_new_sized((size_t)1<<20);
    AhbVerdict best;memset(&best,0,sizeof best);
    AhbUnion U;if(ahb_union(arena,s,p->anchor,p->core,&U)){p->reason="node_list";goto done;}
    size_t agree=0,disagree=0,ends=0,pairs=0;
    size_t *end=ARENA_ALLOC(arena,U.charts*sizeof *end);
    AhbFitPair *pair=NULL;
    for(size_t k=0;k<U.charts;k++){
        size_t c=U.chart[k];if(s->owner[c]!=p->core)continue;
        for(size_t j=s->rel_first[c];j<s->rel_first[c+1];j++)if(s->owner[ahb_other(run->rels+s->rel_list[j],c)]==p->anchor){
            p->interface++;
            if(s->held_rel && s->rel_list[j]<s->held_n && s->held_rel[s->rel_list[j]])p->interface_held++;
        }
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
        AsmWindingVerdict wv;int32_t fp[2*ASM_WINDING_FUSED_CAP];size_t nf=0;
        if(!AsmWinding_union_fused(s->winding,run,scratch,U.chart,U.charts,s->owner,p->anchor,p->core,s->rel_first,s->rel_list,
                                   &wv,fp,ASM_WINDING_FUSED_CAP,s->duplicates,&nf)){
            /* wrap-crossing interface seams (wv.cycles) are left to the seam and contact certificates; v3: a fused
             * merge goes to correction, where ahb_judge carries the fused pairs as conflicts */
            if(wv.fused && !ASM_WINDING_EJECT){p->reason="refused_stacked_layers";goto done;}
            p->fused=wv.fused+(s->duplicates?wv.double_surface:0);
            if(ASM_WINDING_EJECT && nf)p->layer_loss_bound=ahb_layer_loss_bound(run,fp,nf);
            if(ASM_WINDING_EJECT && nf && ahb_layer_loss_impossible(s->node[p->anchor].area,s->node[p->core].area,
                                                                  p->layer_loss_bound,s->no_eject)){
                p->reason="refused_layer_loss";goto done;
            }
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
        size_t count=trial.edges+trial.n_forced+p->fused;
        /* Released seams (the join phase) are failures a refit may clear too. */
        if(count<conflicts || (count==conflicts && (trial.released<best.released || (trial.released==best.released && trial.violation<best.violation)))){
            ahb_verdict_free(&best);best=trial;best_faces=faces;p->motion=motion;conflicts=count;p->refit=1;
        }
        else ahb_verdict_free(&trial);
    }
    if(conflicts && !p->fused && ahb_surface_enabled() && ves_clock_sec()<deadline){
        double started_surface=ves_clock_sec();AhbMotion motion;
        int proposed=ahb_surface_pose(s,p,end,ends,&motion),taken=0;size_t before=conflicts;
        if(proposed && ves_clock_sec()<deadline){
            AhbVerdict trial={0};trial.arena=Arena_new_sized((size_t)1<<16);size_t faces=0;
            if(!ahb_survey_measure(s,p,&motion,&U,w,arena,scratch,threads,NULL,&trial,&faces) && trial.complete){
                size_t count=trial.edges+trial.n_forced;
                if(count<conflicts || (count==conflicts && (trial.released<best.released ||
                    (trial.released==best.released && trial.violation<best.violation)))){
                    ahb_verdict_free(&best);best=trial;memset(&trial,0,sizeof trial);
                    best_faces=faces;p->motion=motion;conflicts=count;p->refit=1;taken=1;
                }
            }
            ahb_verdict_free(&trial);
        }
        fprintf(stderr,"[surface proposal] %zu + %zu: fitted %d, selected %d, conflicts %zu -> %zu, %.4f s\n",
            p->anchor,p->core,proposed,taken,before,conflicts,ves_clock_sec()-started_surface);
    }
    p->local_charts=best.n_set;p->local_faces=best_faces;
    p->eval.complete=1;p->eval.forced=best.n_forced;p->eval.seam_edges=best.seam_edges;p->eval.contact_edges=best.contact_edges;
    p->eval.contact_pairs=best.contact_pairs;p->eval.contact_area=best.contact_area;p->eval.violation=best.violation;
    p->eval.parent_area=s->node[p->anchor].area+s->node[p->core].area;p->eval.released=best.released;
    /* (2026-11-04, the overlap fix) a stacked join-phase fit is refused on its 2-D overlap only when 3-D does not contradict it */
    int stacked_fit=conflicts && ahb_join_stacked(s->node[p->anchor].area,s->node[p->core].area,best.contact_area,s->no_eject);
    p->stacked_deferred=stacked_fit && ahb_stacked_overlap_deferred(s->overlap_fix,s->winding,p->fused,&best);
    if(!conflicts && best.released && !ahb_join_connected(s,p,&U,&best)){p->status=2;p->reason="refused_seam";}
    else if(stacked_fit && !p->stacked_deferred){p->status=2;p->reason="refused_stacked";}
    else if(conflicts){
        p->status=1;p->reason="needs_correction";p->verdict=best;memset(&best,0,sizeof best);
        /* UV overlap alone does not prove a physical layer fusion. Under the
         * explicit connection policy, the global source certificate permits a
         * deformable attempt; all faces, contacts and seams must still pass. */
        p->rigid_only=ahb_stacked_rigid(s->node[p->anchor].area,s->node[p->core].area,p->verdict.contact_area) &&
            !(s->connection_metric_ratio>1 && s->winding && !p->fused);
    }
    else{p->status=0;p->reason="certified_parent";}
done:
    if(p->status==1 && s->cheap_only){p->status=4;p->reason="deferred_correction";}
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
        s->run->charts[c].flags|=AsmMetric_connection_flags(s->connection_metric_ratio);
        if(c==A->tail)break;
        c=s->next[c];
    }
    size_t tail=A->tail;c=B->head;
    for(size_t k=0;k<B->charts;k++){
        AsmChart *ch=s->run->charts+c;
        ahb_chart_move(s,c,&p->motion);
        if(p->motion.reflect)ch->flags^=ASM_CHART_MIRROR;
        s->owner[c]=n;ch->placement_group=(int32_t)n;ahb_note(s,c);
        ch->flags|=AsmMetric_connection_flags(s->connection_metric_ratio);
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
        if(override[c])ahb_chart_replace(s,c,override[c]);
        else if(core)ahb_chart_move(s,c,&p->motion);
        if(core && p->motion.reflect)ch->flags^=ASM_CHART_MIRROR;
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
    size_t widened;              /* levels taken after a level that did not improve (ASM_REPAIR_HIERARCHY_WIDEN_ON_STALL) */
    /* Anatomy of the rigid state's contact conflicts (2026-10-12, M4): each
     * contacting chart pair is joined by a required seam (the same sheet: a
     * loop closure or a sliver), is a relate layer pair (a wall = another wrap,
     * else a duplicated surface), or neither; and their centroids' 3-D
     * distance (median over the pairs). */
    size_t ce_edges,ce_seam,ce_wall,ce_dup,ce_other;
    double ce_dist_p50;
    /* (2026-11-02, hybrid re-flatten) this attempt's re-flatten: levels run, of them ended by the work allowance or the
     * pace rule; tried, adopted (the best state came from one), stacked (a re-flattened state met as a stacked fit),
     * widened levels; its work and seconds; the last level's report, band and field size */
    size_t rf_levels,rf_expired,rf_hopeless,rf_widened;int rf_tried,rf_adopted,rf_stacked;double rf_work,rf_seconds;
    AhbReflattenReport rf_last;size_t rf_band_charts,rf_field_faces;
    AhbEval rigid,best;
} AhbOutcome;

static int ahb_double_order(const void *a,const void *b)
{const double x=*(const double *)a,y=*(const double *)b;return x<y?-1:x>y;}

/* Classify a verdict's contact edges (AhbOutcome's ce_* fields). */
static void ahb_contact_anatomy(const AhbState *s,const AhbVerdict *v,AhbOutcome *out,Arena_T scratch)
{
    const AsmRun *run=s->run;size_t n=v->edges>v->seam_edges?v->edges-v->seam_edges:0,k=0;
    out->ce_edges=n;out->ce_seam=out->ce_wall=out->ce_dup=out->ce_other=0;out->ce_dist_p50=0;
    if(!n || !v->edge)return;
    Arena_Mark mark=Arena_save(scratch);double *dist=ARENA_ALLOC(scratch,n*sizeof *dist);
    for(size_t j=v->seam_edges;j<v->edges;j++){
        size_t a=v->edge[j].u,b=v->edge[j].v;int kind=0;   /* 0 other, 1 seam, 2 wall, 3 duplicate */
        if(a>=run->n_charts || b>=run->n_charts)continue;
        for(size_t i=s->rel_first[a];i<s->rel_first[a+1] && !kind;i++)if(ahb_other(run->rels+s->rel_list[i],a)==b)kind=1;
        if(!kind && s->winding && a<s->winding->n_charts){
            const AsmWinding *w=s->winding;
            for(size_t i=w->pair_first[a];i<w->pair_first[a+1];i++){
                const AsmWindingPair *q=w->pair+w->pair_list[i];
                if(q->valid && ((size_t)q->a==b || (size_t)q->b==b)){kind=q->wall?2:3;break;}
            }
        }
        if(kind==1)out->ce_seam++;else if(kind==2)out->ce_wall++;else if(kind==3)out->ce_dup++;else out->ce_other++;
        const double *p=run->charts[a].centroid,*q=run->charts[b].centroid;
        dist[k++]=sqrt((p[0]-q[0])*(p[0]-q[0])+(p[1]-q[1])*(p[1]-q[1])+(p[2]-q[2])*(p[2]-q[2]));
    }
    if(k){qsort(dist,k,sizeof *dist,ahb_double_order);out->ce_dist_p50=dist[k/2];}
    Arena_restore(scratch,mark);
}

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
    double seconds,connection_metric_ratio;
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
    if(s->no_eject)base=fmin(base,s->join_attempt_sec>0?s->join_attempt_sec:ASM_REPAIR_HIERARCHY_JOIN_ATTEMPT_SEC);
    return (double)((size_t)1<<(2*s->budget_level))*base;
}

#include "asm_repair_hierarchy_restore.inc"

/* Joint correction of a pair whose rigid certificate failed: widening bands
 * (1, 2, 4, ... hops) around the best state's conflicts, both sides movable,
 * in a local field of the band, its seam neighbours and every chart whose box
 * meets the band; the rest of the union is fixed and verified by boxes.
 * Reads the state only and writes only its own arenas and the thread's work
 * maps, so the corrections of disjoint unions run concurrently. */
/* (2026-11-02, hybrid re-flatten; docs/hybrid-bottom-up-reflatten-2026-11-02.md) In the join phase's escalation
 * round (budget level 1 or more, where the complete-component restoration runs), a seam-dominated plan whose
 * correction ladder left conflicts is re-flattened: the band of charts within 1, 2, 4, ... seam hops of the
 * conflicts, then the complete union once under reflatten_max_faces, is re-laid by the layer assembly's joint SLIM
 * (ahb_reflatten_field) with every chart outside the band held, and each level is measured, verified against the
 * whole union and judged exactly as a correction ladder level (ahb_measure, the box verification, ahb_judge,
 * ahb_better). Mode 1 runs it before the restoration, mode 2 after it; the two share the restoration's work
 * allowance through target->work_spent. Nothing is adopted that the union judge does not certify as better. */
static int ahb_reflatten_eligible(const AhbState *s,const AhbPlan *p,const AhbEval *best,double now,double deadline)
{
    if(!s->reflatten_mode)return 0;
    /* (2026-11-04) the overlap fix: an overlap is answered by re-flattening in every phase */
    if(ahb_overlap_reflatten_eligible(s->overlap_fix,s->winding,s->cheap_only,p->rigid_only,p->fused,best,now,deadline))return 1;
    if(!s->budget_level)return 0;
    if(!ahb_restore_needed(s,p,best,now,deadline))return 0;
    /* seam-dominated: failing seams or chart metrics, or contact edges without a stacked fit */
    if(best->seam_edges+best->forced>0)return 1;
    return best->contact_edges>0 && !ahb_join_stacked(s->node[p->anchor].area,s->node[p->core].area,best->contact_area,1);
}

static void ahb_reflatten_join(const AhbState *s,const AhbPlan *p,AhbWork *w,const AsmRepairOpts *base,double deadline,
                               int threads,AhbFix *fix,AhbRestore *target)
{
    double started=ves_clock_sec();
    if(!ahb_reflatten_eligible(s,p,target->best,started,deadline))return;
    const AsmRun *run=s->run;size_t nc=run->n_charts;const AhbUnion *U=target->component;AhbOutcome *out=&fix->out;
    double **override=target->uv;AhbEval *best=target->best;
    Arena_T arena=Arena_new_sized((size_t)1<<22),scratch=Arena_new_sized((size_t)1<<20),level=NULL;
    size_t *depth=ARENA_ALLOC(arena,nc*sizeof *depth),*queue=ARENA_ALLOC(arena,(U->charts?U->charts:1)*sizeof *queue);
    size_t *set=ARENA_ALLOC(arena,(U->charts?U->charts:1)*sizeof *set),*local2=ARENA_ALLOC(arena,nc*sizeof *local2);
    size_t *label=ARENA_ALLOC(arena,nc*sizeof *label);
    uint8_t *in_band=ARENA_ALLOC(arena,nc),*conflict=ARENA_ALLOC(arena,nc),*removed=ARENA_ALLOC(arena,nc);
    for(size_t k=0;k<U->charts;k++){size_t c=U->chart[k];local2[c]=SIZE_MAX;in_band[c]=0;}
    double work_limit=0,work_used=0;   /* the restoration's allowance (s->work_rate), shared with it through target->work_spent */
    if(s->work_rate>0){work_limit=(s->restoration_seconds>0?s->restoration_seconds:ASM_REPAIR_HIERARCHY_RESTORE_SECONDS)*s->restore_work_rate;work_used=target->work_spent;}
    double stop=ahb_restore_deadline(s,started,deadline),work_before=work_used;
    out->rf_tried=1;
    size_t hops=1,previous=0;int last=0,complete_tried=0;
    while(ahb_conflicts(best) && ves_clock_sec()<stop && !(work_limit>0 && work_used>=work_limit)){
        size_t band=0;ahb_band(s,U,target->conflict,hops+1,depth,queue);
        for(size_t k=0;k<U->charts;k++){size_t c=U->chart[k];in_band[c]=(uint8_t)(depth[c]<=hops);band+=in_band[c];}
        last=band==U->charts;
        if(!last && hops>s->reflatten_hops){
            /* the complete union, once, under the face cap (on the 1203 crop restorations of 400k+ faces qualified 0 of 57) */
            if(complete_tried || s->node[p->anchor].faces+s->node[p->core].faces>s->reflatten_max_faces)break;
            for(size_t k=0;k<U->charts;k++){size_t c=U->chart[k];in_band[c]=1;depth[c]=0;}
            band=U->charts;last=1;
        }
        if(last)complete_tried=1;
        if(band==previous && !last){hops*=2;continue;}
        previous=band;
        size_t n=0;
        {   /* the local field: the band, its seam neighbours and every chart whose current box meets a band chart's (as the ladder) */
            Arena_Mark keep=Arena_save(scratch);
            AhbBox *box=ARENA_ALLOC(scratch,(U->charts?U->charts:1)*sizeof *box);
            for(size_t k=0;k<U->charts;k++){
                size_t c=U->chart[k];double b[4];ahb_current_box(s,p,override,c,b);
                box[k]=(AhbBox){{b[0],b[1]},{b[2],b[3]},c,in_band[c]?0:1};
            }
            ahb_overlap(scratch,box,U->charts,w->mark);
            for(size_t k=0;k<U->charts;k++){size_t c=U->chart[k];if(depth[c]!=SIZE_MAX || w->mark[c])set[n++]=c;w->mark[c]=0;}
            Arena_restore(scratch,keep);
        }
        level=Arena_new_sized((size_t)1<<24);AhbLocal L;
        if(ahb_local_build(level,s,set,n,p->core,&p->motion,override,w->local,1,threads,&L)){
            ahb_local_clear(&L,w->local);Arena_dispose(&level);level=NULL;break;
        }
        for(size_t i=0;i<n;i++)target->seen[set[i]]=1;
        uint8_t *fixed=ARENA_CALLOC(level,L.charts?L.charts:1,1);size_t fixed_count=0;
        for(size_t i=0;i<L.charts;i++){fixed[i]=(uint8_t)!in_band[L.global[i]];fixed_count+=fixed[i];}
        if(!apr_workspace_check(base,apr_workspace_estimate(L.field->nv,L.field->nf,L.field->n_witness,L.charts))){
            ahb_local_clear(&L,w->local);Arena_dispose(&level);level=NULL;break;
        }
        AhbReflattenReport rep;double t0=ves_clock_sec();
        int solved=ahb_reflatten_field(level,L.field,fixed,s->reflatten_reseed,ASM_REPAIR_HIERARCHY_REFLATTEN_ITERS,
                                       base->connection_metric_ratio,work_limit,work_limit>0?&work_used:NULL,&rep);
        /* Reparameterization can close every source seam while temporarily
         * increasing contact. Finish that private proposal before comparing it
         * with the incumbent; otherwise the only useful start for clearance is
         * discarded (PHerc1203 chart 197713, 113-chart union). */
        if(!solved && !rep.failing_seams && (base->connection_metric_ratio>1 || !rep.bad_charts)){
            AsmRepairOpts cleanup=*base;AsmRepairStats cleaned={0};cleaned.first_metric_chart=-1;
            cleanup.fixed_charts=fixed;cleanup.regional=cleanup.admission=cleanup.source_trials=0;
            cleanup.deadline=stop;cleanup.threads=threads>0?threads:1;
            cleanup.finish_clearance=cleanup.admission_incident_sources=cleanup.clearance_first=1;
            cleanup.clearance_iterations=ASM_REGION_REFINE_ITERATIONS;
            cleanup.stall_steps=ASM_REPAIR_HIERARCHY_STALL_STEPS;cleanup.stall_ratio=ASM_REPAIR_HIERARCHY_STALL_RATIO;
            cleanup.work_limit=work_limit;cleanup.work_used=work_limit>0?&work_used:NULL;
            /* (2026-11-04, the overlap fix) the contact completion ends like a join restoration: after a failed contact
             * separation with contacts left (the give-up: a result with contacts is never certified, and the closure that
             * followed ran ~280 s per step on a 126,661-face crop union at 0.02% gain), and when its seam closure stalls
             * above the tolerance. The same switches as the restoration (VES_ASSEMBLY_RESTORE_GIVE_UP, VES_ASSEMBLY_CLOSURE_STALL). */
            ahb_overlap_cleanup_opts(s->overlap_fix,&cleanup);
            if(apr_solve(L.field,&cleanup,&cleaned))solved=-1;
            fprintf(stderr,"[hybrid contact completion] %zu original faces, contacts %zu -> %zu, area %.9g -> %.9g; union certificate follows\n",
                L.field->nf,cleaned.contacts_before,cleaned.contacts_after,cleaned.overlap_before,cleaned.overlap_after);
        }
        rep.seconds=ves_clock_sec()-t0;
        out->rf_levels++;out->rf_last=rep;out->rf_band_charts=band;out->rf_field_faces=L.field->nf;
        out->rf_expired+=(size_t)rep.work_expired;out->rf_hopeless+=(size_t)rep.pace_stopped;
        int improved=0,stacked=0;
        if(!solved && rep.rows){
            AhbMeasure m;int failed=ahb_measure(scratch,&L,&m);
            /* Verification: a moved band chart must not reach any chart of the union outside this local field. */
            AhbConflict *extra=NULL;size_t n_extra=0;
            if(!failed && m.complete){
                Arena_Mark keep=Arena_save(scratch);
                AhbBox *box=ARENA_ALLOC(scratch,(U->charts?U->charts:1)*sizeof *box);size_t nb=0,outside=0;
                for(size_t i=0;i<L.charts;i++){
                    size_t c=L.global[i];if(!in_band[c])continue;
                    double b[4];ahb_bounds(L.field->uv+2*L.field->vertex_offset[i],run->charts[c].nv,b);
                    box[nb++]=(AhbBox){{b[0],b[1]},{b[2],b[3]},c,0};
                }
                for(size_t k=0;k<U->charts;k++){
                    size_t c=U->chart[k];if(w->local[c]!=SIZE_MAX)continue;
                    double b[4];ahb_current_box(s,p,override,c,b);box[nb++]=(AhbBox){{b[0],b[1]},{b[2],b[3]},c,1};outside++;
                }
                if(outside)ahb_overlap(scratch,box,nb,w->mark);
                size_t nv_=0;
                for(size_t k=0;k<U->charts;k++){size_t c=U->chart[k];if(w->mark[c]){queue[nv_++]=c;w->mark[c]=0;}}
                Arena_restore(scratch,keep);
                if(nv_){
                    double **moved=ARENA_ALLOC(level,nc*sizeof *moved);
                    for(size_t k=0;k<nv_;k++){
                        size_t c=queue[k];moved[c]=override[c];
                        if(w->local[c]!=SIZE_MAX)moved[c]=L.field->uv+2*L.field->vertex_offset[w->local[c]];
                    }
                    AhbLocal V;
                    for(size_t i=0;i<nv_;i++)target->seen[queue[i]]=1;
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
            AhbVerdict lv;memset(&lv,0,sizeof lv);if(!failed)ahb_verdict_take(scratch,&L,&m,&lv);
            AhbEval trial;
            if(!failed && !ahb_judge(scratch,s,U,&lv,extra,n_extra,conflict,removed,label,&trial) && ahb_better(&trial,best,s->contact_progress)){
                *best=trial;improved=1;out->rf_adopted=1;
                for(size_t k=0;k<U->charts;k++){size_t c=U->chart[k];target->conflict[c]=conflict[c];target->removed[c]=removed[c];target->label[c]=label[c];}
                for(size_t i=0;i<L.charts;i++){
                    size_t c=L.global[i];if(!in_band[c])continue;
                    size_t count=2*run->charts[c].nv;double *copy=ARENA_ALLOC(fix->arena,count*sizeof *copy);
                    memcpy(copy,L.field->uv+2*L.field->vertex_offset[i],count*sizeof *copy);override[c]=copy;
                }
            }
            if(!failed && m.complete && ahb_join_stacked(s->node[p->anchor].area,s->node[p->core].area,m.contact_area,1))stacked=1;
        }
        fprintf(stderr,"[assemble join reflatten] %zu + %zu: level %zu, band %zu of %zu charts (%zu held), %zu faces, %zu rows: %s, %zu iterations, "
            "violation %.4g -> %.4g, failing seams %zu, charts outside the metric %zu, conflicts %zu, %s, %.3f s%s%s%s\n",
            p->anchor,p->core,out->rf_levels,band,U->charts,fixed_count,L.field->nf,rep.rows,
            solved?"solve failed":rep.qualified_stop?"qualified stop":rep.ordinary_accepted?"ordinary certificate":"ended",rep.iterations,
            rep.violation_before,rep.violation_after,rep.failing_seams,rep.bad_charts,ahb_conflicts(best),improved?"ADOPTED":"not better",
            rep.seconds,rep.work_expired?" (work allowance)":"",rep.pace_stopped?" (hopeless pace)":"",stacked?" (stacked)":"");
        ahb_local_clear(&L,w->local);Arena_dispose(&level);level=NULL;
        if(stacked){out->rf_stacked=1;break;}
        /* A complete union can need another joint parameterization after
         * contact completion. Continue only from a genuinely better retained
         * field; the same union judge and progress threshold end a stall. */
        if(last && improved && ahb_conflicts(best)){
            complete_tried=0;hops=(size_t)s->reflatten_hops+1;continue;
        }
        if(last)break;
        if(!improved){
            if(out->rf_widened>=(size_t)s->reflatten_widen || best->forced){
                /* (2026-11-04, the overlap fix) a band that did not improve goes straight to the complete union once */
                if(ahb_reflatten_jump_complete(s->overlap_fix,best->forced,complete_tried,hops,s->reflatten_hops,
                                               s->node[p->anchor].faces+s->node[p->core].faces,s->reflatten_max_faces)){
                    hops=(size_t)s->reflatten_hops+1;continue;
                }
                break;
            }
            out->rf_widened++;
        }
        hops*=2;
    }
    out->rf_work=work_used-work_before;if(s->work_rate>0)target->work_spent=work_used;
    out->rf_seconds=ves_clock_sec()-started;
    if(level)Arena_dispose(&level);
    Arena_dispose(&scratch);Arena_dispose(&arena);
}

static void ahb_fix_compute(const AhbState *s,const AhbPlan *p,AhbWork *w,double deadline,int threads,AhbFix *fix)
{
    const AsmRun *run=s->run;size_t nc=run->n_charts;double started=ves_clock_sec();
    memset(fix,0,sizeof *fix);AhbOutcome *out=&fix->out;out->rigid=out->best=p->eval;out->parent=SIZE_MAX;
    if(started>=deadline && !s->work_budget){out->reason="deadline";return;}
    if(s->work_budget)deadline=DBL_MAX;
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
    /* (2026-11-02) the correction's own workspace, deterministic (apr_thread_bytes); VES_ASSEMBLY_PROCESS_WORKSPACE=1
     * samples the process as before, for an A/B */
    AprWorkspace workspace={0};
    {const char *pw=getenv("VES_ASSEMBLY_PROCESS_WORKSPACE");workspace.thread_bytes=!(pw && *pw && strtol(pw,NULL,10)!=0);}
    workspace.measured=workspace.thread_bytes?apr_thread_bytes(&workspace.entry):apr_process_bytes(&workspace.entry);
    AsmRepairOpts base;AsmRepair_defaults(&base);base.workspace=&workspace;base.compact=1;base.patch_bytes=ASM_REPAIR_HIERARCHY_BYTES;
    base.work_budget=s->work_budget;
    base.connection_metric_ratio=s->connection_metric_ratio;
    for(size_t k=0;k<U.charts;k++)base.connection_metric_ratio=fmax(base.connection_metric_ratio,
        AsmMetric_chart_connection_ratio(run->charts+U.chart[k]));
    fix->connection_metric_ratio=base.connection_metric_ratio;
    AhbState policy=*s;policy.connection_metric_ratio=base.connection_metric_ratio;s=&policy;
    /* The rigid state, judged over the whole union: from the survey's own
     * measurement when the plan kept it (ahb_stale confirmed nothing it
     * measured has changed since), else measured here. */
    size_t n=0;int capped=0,bad=0; /* capped: a level's allowance was cut by the global deadline */
    if(p->verdict.arena){
        for(size_t i=0;i<p->verdict.n_set;i++)seen[p->verdict.set[i]]=1;
        bad=ahb_judge(scratch,s,&U,&p->verdict,NULL,0,conflict,removed,label,&best);
        if(!bad)ahb_contact_anatomy(s,&p->verdict,out,scratch);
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
        if(!bad)ahb_contact_anatomy(s,&v0,out,scratch);
        ahb_local_clear(&L,w->local);Arena_dispose(&level);level=NULL;
    }
    if(bad){out->reason="evaluation_memory";goto done;}
    if(!best.complete){out->reason="incomplete_contacts";out->terminal=1;goto done;}
    out->rigid=best;
    for(size_t k=0;k<U.charts;k++){size_t c=U.chart[k];best_conflict[c]=conflict[c];best_removed[c]=removed[c];best_label[c]=label[c];}
    size_t hops=1,previous=0;int last=0;
    double stop=0; /* the correction's one budget, sized by its first band's field */
    double work_used=0,work_limit=0; /* (2026-11-02) the same budget in deterministic work (s->work_rate) */
    size_t work_faces=0;             /* its first band's field faces (diagnostic) */
    fix->rigid_only=p->rigid_only;
    /* If only the source-layer certificate failed, the rigid state already
     * passes every UV obligation. Decide its cover directly: a UV solve
     * cannot improve the same immutable source conflict graph. */
    int source_only=p->fused && p->verdict.complete && !p->verdict.edges && !p->verdict.n_forced && !p->verdict.released;
    while(ahb_conflicts(&best) && !last && !p->rigid_only && !source_only && ves_clock_sec()<(stop>0?stop:deadline) &&
          !(work_limit>0 && work_used>=work_limit)){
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
            stop=s->work_budget?DBL_MAX:started+ahb_allowance(s,L.field->nf);if(stop>=deadline){stop=deadline;capped=!s->work_budget;}
            if(s->work_rate>0){work_limit=ahb_allowance(s,L.field->nf)*s->work_rate;work_faces=L.field->nf;}
        }
        if(work_limit>0 && work_used>=work_limit){out->limited=1;ahb_local_clear(&L,w->local);Arena_dispose(&level);level=NULL;break;}
        if(now>=stop){out->limited=1;ahb_local_clear(&L,w->local);Arena_dispose(&level);level=NULL;break;}
        double level_stop=stop;
        /* Widening keeps part of the budget for wider bands: a first level that
         * stalls or runs out on a narrow band is the common refusal. */
        if(s->widen>0 && !out->levels && !best.forced && !last)
            level_stop=now+ASM_REPAIR_HIERARCHY_WIDEN_FIRST_SHARE*(stop-now);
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
        opts.stall_steps=ahb_stall_steps();opts.stall_ratio=ASM_REPAIR_HIERARCHY_STALL_RATIO;
        if(work_limit>0){opts.work_limit=work_limit;opts.work_used=&work_used;}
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
        if(!failed && !ahb_judge(scratch,s,&U,&lv,extra,n_extra,conflict,removed,label,&trial) && ahb_better(&trial,&best,s->contact_progress)){
            best=trial;improved=1;
            for(size_t k=0;k<U.charts;k++){size_t c=U.chart[k];best_conflict[c]=conflict[c];best_removed[c]=removed[c];best_label[c]=label[c];}
            for(size_t i=0;i<L.charts;i++){
                size_t c=L.global[i];if(!in_band[c])continue;
                size_t count=2*run->charts[c].nv;double *copy=ARENA_ALLOC(fix->arena,count*sizeof *copy);
                memcpy(copy,L.field->uv+2*L.field->vertex_offset[i],count*sizeof *copy);override[c]=copy;
            }
        }
        ahb_local_clear(&L,w->local);Arena_dispose(&level);level=NULL;
        /* A wider band after progress; after none, only while widening allows
         * (ASM_REPAIR_HIERARCHY_WIDEN_ON_STALL). Without widening, a correction
         * whose first band stalled was refused (PHerc0800: 88% of the
         * refused_contact corrections), so the wider bands it needed never ran.
         * The next level starts from the same best state around the same
         * conflicts, with more of the union free. */
        if(!improved){
            if(out->widened>=(size_t)s->widen || last || best.forced || ves_clock_sec()>=stop)break;
            out->widened++;
        }
        hops*=2;
    }
    if(s->work_rate>0)   /* (2026-11-02) calibration of VES_ASSEMBLY_WORK_ALLOWANCE: work against seconds per correction */
        fprintf(stderr,"[bottom up work] band faces %zu, level %zu, work %.0f of %.0f, %.3f s, levels %zu, limited %d, conflicts %zu\n",
            work_faces,s->budget_level,work_used,work_limit,ves_clock_sec()-started,out->levels,out->limited,ahb_conflicts(&best));
    AhbRestore restore={&U,override,&best,best_conflict,best_removed,seen,best_label,0};
    if(s->reflatten_mode==1)ahb_reflatten_join(s,p,w,&base,deadline,threads,fix,&restore);   /* (2026-11-02) hybrid re-flatten */
    ahb_restore_join(s,p,w,&base,deadline,threads,fix,&restore);
    if(s->reflatten_mode==2)ahb_reflatten_join(s,p,w,&base,deadline,threads,fix,&restore);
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
        size_t c=U->chart[k];AsmChart current;
        if(ahb_read_current(capture->arena,s,c,&current))return -1;
        const AsmChart *ch=&current;
        if(fix->uv[k])memcpy(capture->uv+2*at,fix->uv[k],2*ch->nv*sizeof(double));
        else for(size_t v=0;v<ch->nv;v++){
            const double *q=ch->placed_uv+2*v;
            if(capture->core[c])ahb_move(&p->motion,q,capture->uv+2*(at+v));
            else{capture->uv[2*(at+v)]=q[0];capture->uv[2*(at+v)+1]=q[1];}
        }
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
/* (2026-11-05) ASM_REPAIR_HIERARCHY_HELD_NO_EJECT: the merge rests on held distortion vetoes alone. */
static int ahb_eject_held(const AhbState *s,const AhbPlan *p)
{
    return s->held_no_eject && s->held_rel && p->interface && p->interface_held==p->interface;
}

static int ahb_eject_ok(const AhbState *s,const AhbPlan *p,const AhbEval *best)
{
    double anchor=s->node[p->anchor].area,core=s->node[p->core].area;
    if(!(best->parent_area>fmax(anchor,core)))return 0;
    if(ahb_eject_held(s,p))return 0;   /* the 3-D conflict confirms the veto: both children keep their joins */
    return !s->no_eject || best->removed_area<=ahb_join_eject_fraction*fmin(anchor,core);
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
        else if(ahb_eject_held(s,p) && best->parent_area>fmax(s->node[p->anchor].area,s->node[p->core].area)){
            out->reason="refused_held_interface";out->terminal=1;s->held_no_eject_refusals++;
        }
        else{out->reason=fix->rigid_only?"refused_stacked":best->contact_edges?"refused_contact":best->seam_edges?"refused_seam":"refused_metric";out->terminal=1;}
        /* (2026-11-04, the overlap fix; diagnostics only) VES_ASSEMBLY_CONTACT_TRACE=1: the charts still in conflict when a
         * correction is refused for contact, for the offline 3-D check of what the flat layout could not resolve */
        const char *trace=getenv("VES_ASSEMBLY_CONTACT_TRACE");
        if(!fix->cut_short && best->contact_edges && trace && *trace && strtol(trace,NULL,10)!=0){
            fprintf(stderr,"[contact trace] attempt %zu: %zu + %zu, %zu contact edges, %.3f vox^2; conflict charts:",s->attempts,p->anchor,p->core,
                best->contact_edges,best->contact_area);
            for(size_t k=0;k<U->charts;k++)if(fix->conflict[k])fprintf(stderr," %zu%s",U->chart[k],s->owner[U->chart[k]]==p->core?"c":"a");
            fprintf(stderr,"\n");
        }
        return 0;
    }
    if(s->ejections && best->removed)
        for(size_t k=0;k<U->charts && !rc;k++){
            size_t c=U->chart[k];if(!fix->removed[k])continue;
            if(ahb_lprintf(s,s->ejections,2,"%zu,%zu,%s,%.17g\n",s->attempts,c,s->owner[c]==p->core?"core":"anchor",run->charts[c].area3d)<0)rc=-1;
        }
    for(size_t k=0;k<U->charts;k++){size_t c=U->chart[k];pub->override[c]=fix->uv[k];pub->removed[c]=fix->removed[k];pub->label[c]=fix->label[k];}
    Arena_Mark mark=Arena_save(pub->scratch);
    out->parent=ahb_publish(s,pub->scratch,U,p,pub->override,pub->removed,pub->label,best->parent_root,&out->remnants);
    Arena_restore(pub->scratch,mark);
    for(size_t k=0;k<U->charts;k++){size_t c=U->chart[k];pub->override[c]=NULL;pub->removed[c]=0;}
    if(out->parent==SIZE_MAX){out->reason="node_capacity";out->terminal=1;return rc;}
    for(size_t k=0;k<U->charts;k++)if(!fix->removed[k])
        s->run->charts[U->chart[k]].flags|=AsmMetric_connection_flags(fix->connection_metric_ratio);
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

int AsmRepair_contact_progress_selftest(void)
{
    int failures=0;
    AhbEval original={0};original.complete=1;original.parent_area=1000;original.removed_area=100;
    original.removed=1;original.components=1;original.contact_edges=1;original.contact_pairs=65;original.contact_area=119.267544;
    AhbEval improved=original;improved.contact_area=55.868646;improved.contact_pairs=34;
    /* the tie-break on (VES_ASSEMBLY_CONTACT_PROGRESS_PREFERENCE=1) */
    failures+=!ahb_better(&improved,&original,1) || ahb_better(&original,&improved,1) || ahb_better(&original,&original,1);
    AhbEval trial=improved;trial.complete=0;failures+=ahb_better(&trial,&original,1);
    trial=improved;trial.parent_area=999;failures+=ahb_better(&trial,&original,1);
    trial=improved;trial.forced=1;trial.contact_edges=0;failures+=ahb_better(&trial,&original,1);
    trial=improved;trial.seam_edges=1;trial.contact_edges=0;failures+=ahb_better(&trial,&original,1);
    trial=improved;trial.released=1;failures+=ahb_better(&trial,&original,1);
    trial=improved;trial.removed=2;failures+=ahb_better(&trial,&original,1);
    trial=improved;trial.contact_area=NAN;failures+=ahb_better(&trial,&original,1);
    trial=original;trial.contact_area*=1.0-.5*ASM_REPAIR_HIERARCHY_CONTACT_PROGRESS;failures+=ahb_better(&trial,&original,1);
    /* the tie-break off (VES_ASSEMBLY_CONTACT_PROGRESS_PREFERENCE=0, the u6 order): a tie at equal counts stays a tie in both
     * directions, whatever the residual; the ordering before the tie (complete, certified parent, conflicts) is unchanged.
     * The default is on (the A/B of 2026-11-03). */
    int gate=ahb_better(&improved,&original,0) || ahb_better(&original,&improved,0) ||
        ASM_REPAIR_HIERARCHY_CONTACT_PROGRESS_PREFERENCE!=1;
    trial=original;trial.complete=0;gate+=!ahb_better(&original,&trial,0);
    trial=original;trial.parent_area=999;gate+=!ahb_better(&original,&trial,0);
    trial=original;trial.forced=1;gate+=!ahb_better(&original,&trial,0) || ahb_better(&trial,&original,0);
    fprintf(stderr,"  bottom-up contact-area tie-break gated, default on (=0 restores the u6 order): %s\n",gate?"FAIL":"ok");
    failures+=gate;
    /* Lower area is unfinished work. It cannot admit the missing chart. */
    AhbState state={0};AhbNode nodes[2]={{0}};AhbPlan plan={0};AhbFix fix={0};
    nodes[0].area=1000;nodes[1].area=100;state.node=nodes;state.no_eject=1;plan.anchor=0;plan.core=1;
    fix.computed=1;fix.out.best=improved;failures+=ahb_fix_accepted(&state,&plan,&fix);
    fix.out.best.contact_edges=fix.out.best.contact_pairs=fix.out.best.removed=0;
    fix.out.best.contact_area=fix.out.best.removed_area=0;fix.out.best.parent_area=1100;
    failures+=!ahb_fix_accepted(&state,&plan,&fix);
    fprintf(stderr,"  bottom-up measured contact progress, no incomplete admission: %s (%d failures)\n",failures?"FAIL":"ok",failures);
    return failures;
}

/* A clean correction (nothing ejected) published onto the lineage's current
 * successor: the core joins by its motion, then every chart the correction
 * moved takes its computed coordinates. */
static size_t ahb_publish_onto(AhbState *s,const AhbPlan *p,const AhbFix *fix)
{
    size_t n=ahb_publish_rigid(s,p);if(n==SIZE_MAX)return n;
    for(size_t k=0;k<fix->U.charts;k++){
        size_t c=fix->U.chart[k];if(!fix->uv[k] || s->owner[c]!=n)continue;
        s->run->charts[c].flags|=AsmMetric_connection_flags(fix->connection_metric_ratio);
        ahb_chart_replace(s,c,fix->uv[k]);ahb_note(s,c);
    }
    s->onto++;return n;
}

static void ahb_report(const AhbState *s,const AhbPlan *p,const AhbOutcome *out,double seconds)
{
    fprintf(stderr,"[bottom up] %zu: %zu + %zu (%zu anchor + %zu core charts, %zu interface, %zu local): %s; conflicts %zu -> %zu over %zu level(s), ejected %zu, %.3f s%s%s\n",
        s->attempts,p->anchor,p->core,s->node[p->anchor].charts,s->node[p->core].charts,p->interface,p->local_charts,out->reason,
        ahb_conflicts(&out->rigid),ahb_conflicts(&out->best),out->levels,out->accepted?out->best.removed:0,seconds,out->limited?" (solve deadline-limited)":out->stalled?" (solve stalled)":"",
        out->widened?(out->widened>1?" (widened twice or more)":" (widened)"):"");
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

#include "asm_repair_hierarchy_preserve.inc"

static int ahb_commit(AhbState *s,const AhbPlan *p,const AhbFix *fix,AhbPublish *pub,int onto,size_t *parent)
{
    double started=ves_clock_sec();s->attempts++;s->stamp++;int okay=1;
    Arena_Mark preserve_mark=Arena_save(pub->scratch);size_t *lock=NULL,locks=0;
    if(parent)*parent=SIZE_MAX;
    AhbOutcome out;memset(&out,0,sizeof out);out.rigid=out.best=p->eval;out.parent=SIZE_MAX;
    double larger=fmax(s->node[p->anchor].area,s->node[p->core].area);
    if(s->preserve_roots && (p->status==0 || (p->status==1 && fix && fix->computed)) &&
       !ahb_preserve_proposal(s,p,fix,pub,&lock,&locks)){
        out.reason="refused_connected_piece";out.terminal=1;
    }
    else if(p->status==3){out.reason="deadline";}
    else if(p->status==4){out.reason="deferred_correction";}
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
    s->widened_levels+=out.widened;s->widened_accepts+=(size_t)(out.accepted && out.widened);
    if(out.rf_tried){   /* (2026-11-02) hybrid re-flatten totals and ledger (serial, at commit) */
        s->reflatten_tried++;s->reflatten_adopted+=(size_t)out.rf_adopted;s->reflatten_levels+=out.rf_levels;s->reflatten_expired+=out.rf_expired;
        s->reflatten_hopeless+=out.rf_hopeless;s->reflatten_stacked+=(size_t)out.rf_stacked;s->reflatten_seconds+=out.rf_seconds;s->reflatten_work+=out.rf_work;
        if(s->reflatten_ledger && (ahb_lprintf(s,s->reflatten_ledger,1,"%zu,%zu,%zu,%zu,%d,%d,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%.17g,%.17g,%zu,%zu,%zu,%zu,%zu,%zu,%d,%d,%zu,%zu,%.17g,%.17g,%d,%d,%s\n",
            s->attempts,p->anchor,p->core,s->budget_level,s->reflatten_mode,s->reflatten_reseed,out.rf_levels,out.rf_widened,out.rf_band_charts,out.rf_field_faces,
            out.rf_last.held,out.rf_last.rows,out.rf_last.seeded,out.rf_last.iterations,out.rf_last.violation_before,out.rf_last.violation_after,
            out.rf_last.failing_seams,out.rf_last.bad_charts,ahb_conflicts(&out.rigid),ahb_conflicts(&out.best),out.rf_expired,out.rf_hopeless,
            out.rf_last.qualified_stop,out.rf_last.ordinary_accepted,out.rf_last.evaluations,out.rf_last.factorizations,out.rf_work,out.rf_seconds,
            out.rf_adopted,out.rf_stacked,out.accepted?"accepted":out.reason)<0 || ahb_lflush(s,s->reflatten_ledger)))okay=0;
    }
    if(fix && out.ce_edges){
        size_t *t=s->contact_anatomy[out.accepted?1:0];
        t[0]+=out.ce_edges;t[1]+=out.ce_seam;t[2]+=out.ce_wall;t[3]+=out.ce_dup;t[4]+=out.ce_other;t[5]++;
    }
    if(out.accepted)s->accepted_work+=seconds;else s->refused_work+=seconds;
    s->discarded_work+=p->discarded_seconds;
    if(!out.accepted)ahb_refuse(s,p->x,p->y,out.reason,out.terminal,out.limited,seconds,out.best.complete?&out.best:NULL,larger);
    if(!out.accepted && p->status==2 && p->reason){
        if(!strcmp(p->reason,"refused_stacked_layers"))s->refused_stacked_layers++;
        else if(!strcmp(p->reason,"refused_winding_cycle"))s->refused_winding_cycles++;
        else if(!strcmp(p->reason,"refused_layer_loss"))s->refused_layer_loss++;
    }
    if(p->fused)s->stacked_layer_plans++;
    if(p->stacked_deferred)s->stacked_deferred++;
    /* Remember where a refused core landed (ahb_no_news): after a correction
     * refused for contact or a seam -- also when it ran out of its budget,
     * which repeats at the same budget unless something changed there -- and
     * after a rigid survey refused as stacked or for a seam (2026-10-05: on
     * the PHerc0343 boxes 24-33% of correction time re-ran budget-limited
     * refusals against an anchor that had only absorbed a chart elsewhere). */
    if(!out.accepted && (out.terminal || out.limited) && (fix || p->status==2) &&
       (!strcmp(out.reason,"refused_contact") || !strcmp(out.reason,"refused_seam") || !strcmp(out.reason,"refused_stacked")))
        ahb_refused_here(s,p,out.limited);
    if(s->ledger && okay)okay=ahb_lprintf(s,s->ledger,0,"%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%d,%zu,%zu,%zu,%zu,%.17g,%.17g,%.17g,%d,%s,%zu,%zu,%zu,%.17g,%.17g,%.17g,%.17g,%.17g,%d,%d,%.17g,%zu,%zu,%zu,%d,%d,%zu,%.17g,%zu,%.17g,%zu,%.17g,%zu,%zu,%zu,%zu,%zu,%zu,%.17g\n",
        s->attempts,p->x<p->y?p->x:p->y,p->x<p->y?p->y:p->x,p->anchor,p->core,s->node[p->anchor].charts,s->node[p->core].charts,
        p->interface,p->motion.reflect,out.levels,out.band_max,ahb_conflicts(&out.rigid),ahb_conflicts(&out.best),
        out.rigid.parent_area,out.best.parent_area,larger,out.accepted,out.reason,out.parent,out.remnants,
        out.accepted?out.best.removed:0,out.accepted?out.best.removed_area:0,out.rigid.violation,out.best.violation,
        out.best.contact_area,seconds,out.limited,!out.terminal,p->seconds,p->local_charts,p->local_faces,s->rounds,p->refit,out.stalled,out.best.complete?out.best.released:0,
        out.rigid.contact_area,out.rigid.contact_pairs,p->discarded_seconds,p->fused,p->layer_loss_bound,
        out.widened,out.ce_edges,out.ce_seam,out.ce_wall,out.ce_dup,out.ce_other,out.ce_dist_p50)>=0 && !ahb_lflush(s,s->ledger);
    if(s->ejections && ahb_lflush(s,s->ejections))okay=0;
    ahb_report(s,p,&out,seconds);
    if(out.accepted && s->join_marked)for(size_t k=0;k<locks;k++)s->join_marked[lock[k]]=0;
    Arena_restore(pub->scratch,preserve_mark);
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
        capture->reason=out.reason;capture->rf_tried=out.rf_tried;capture->rf_adopted=out.rf_adopted;capture->rf_levels=out.rf_levels;
        ahb_report(s,&p,&out,p.seconds+fix.seconds);
    }else{
        if(p.status==1)ahb_fix_compute(s,&p,&w,deadline,ASM_REGION_REFINE_CONTACT_THREADS,&fix);
        AhbPublish pub=ahb_publish_scratch(arena,nc);
        rc=ahb_commit(s,&p,p.status==1?&fix:NULL,&pub,0,NULL);
        Arena_dispose(&pub.scratch);
    }
    ahb_fix_free(&fix);ahb_verdict_free(&p.verdict);Arena_dispose(&arena);return rc;
}

/* The widening setting: VES_ASSEMBLY_WIDEN (0..4 extra levels; 0 = the
 * ladder before 2026-10-12) else ASM_REPAIR_HIERARCHY_WIDEN_ON_STALL. */
/* The correction stall window (ASM_REPAIR_HIERARCHY_STALL_STEPS; VES_ASSEMBLY_STALL_STEPS=1..16 overrides it
 * for an A/B: refused contact corrections cost ~7 s each, most of it in the window). */
static int ahb_stall_steps(void)
{
    const char *e=getenv("VES_ASSEMBLY_STALL_STEPS");long v=e && *e?strtol(e,NULL,10):0;
    return v>=1 && v<=16?(int)v:ASM_REPAIR_HIERARCHY_STALL_STEPS;
}

/* An on/off constant with an A/B override: VES_ASSEMBLY_LAYER_CUT_REJOIN and VES_ASSEMBLY_EJECT_DUPLICATES = 0|1
 * (the production v4rejoin build, bins/cert_v4_rejoin 2026-10-08, has both on; these constants are 0). */
/* (2026-11-02, flex6) VESUVIUS_BU_NO_ESCALATE: set and a nonzero number = the join phase does not escalate (see
 * ahb_join_prepare); unset, empty, 0 or not a number = it does, as before. */
static int ahb_no_escalate_value(const char *e)
{
    return e && *e && strtol(e,NULL,10)!=0;
}

static int ahb_env_switch(const char *name,int fallback)
{
    const char *e=getenv(name);
    return e && *e?strtol(e,NULL,10)!=0:fallback;
}

static int ahb_widen_setting(void)
{
    const char *option=getenv("VES_ASSEMBLY_WIDEN");
    if(option && *option){
        char *end=NULL;long v=strtol(option,&end,10);
        if(end!=option && !*end && v>=0 && v<=4)return (int)v;
        fprintf(stderr,"[bottom up] VES_ASSEMBLY_WIDEN=%s ignored (0..4)\n",option);
    }
    return ASM_REPAIR_HIERARCHY_WIDEN_ON_STALL;
}

static int ahb_init(AhbState *s,AsmRun *run,Arena_T arena)
{
    size_t nc=run->n_charts;if(!nc || nc>(size_t)INT32_MAX/2)return -1;
    memset(s,0,sizeof *s);s->run=run;s->arena=arena;s->nodes=nc;s->first_attempt=1;s->workers=1;
    s->widen=ahb_widen_setting();
    s->preserve_roots=ahb_env_switch("VES_ASSEMBLY_PRESERVE_ROOTS",0);
    s->dataflow=ahb_env_switch("VES_ASSEMBLY_DATAFLOW",ASM_REPAIR_HIERARCHY_DATAFLOW);
    s->contact_progress=ahb_env_switch("VES_ASSEMBLY_CONTACT_PROGRESS_PREFERENCE",ASM_REPAIR_HIERARCHY_CONTACT_PROGRESS_PREFERENCE);
    if(s->contact_progress!=ASM_REPAIR_HIERARCHY_CONTACT_PROGRESS_PREFERENCE)   /* a run that overrides the default says so */
        fprintf(stderr,"[bottom up] contact-area tie-break %s (VES_ASSEMBLY_CONTACT_PROGRESS_PREFERENCE overrides the default)\n",
                s->contact_progress?"ON":"OFF");
    s->min_seconds=ASM_REPAIR_HIERARCHY_MIN_SEC;s->seconds_per_mface=ASM_REPAIR_HIERARCHY_SEC_PER_MFACE;
    s->work_budget=1;
    s->duplicates=ahb_env_switch("VES_ASSEMBLY_EJECT_DUPLICATES",ASM_WINDING_EJECT_DUPLICATES);
    {   /* VES_ASSEMBLY_JOIN_ATTEMPT_SEC=1..64 for an A/B: refused contact corrections are 75-79% of attempt time on the
         * 1218 rungs, and the slowest accepted ones need 7.7 s (6b) / 15 s at p99 (10^3) */
        const char *e=getenv("VES_ASSEMBLY_JOIN_ATTEMPT_SEC");double v=e && *e?strtod(e,NULL):0;
        s->join_attempt_sec=v>=1 && v<=64?v:ASM_REPAIR_HIERARCHY_JOIN_ATTEMPT_SEC;
    }
    /* (2026-11-02, bottom-up speed lane; EXPERIMENT ONLY) VES_ASSEMBLY_WORK_BUDGET=0 restores the wall-clock correction
     * allowances (ahb_allowance) to measure what the 10-19 work budgets cost; production keeps work budgets. */
    /* (2026-11-02, bottom-up speed lane; EXPERIMENT, off by default) VES_ASSEMBLY_WORK_ALLOWANCE=<rate>: a correction may
     * evaluate ahb_allowance(...) x rate faces (objective and restoration-energy evaluations) before it ends as
     * budget-limited -- the wall allowances of the work-budget-free engines, made deterministic; the escalation
     * retries it at 4x as before. A complete-component restoration gets ASM_REPAIR_HIERARCHY_RESTORE_SECONDS x its own
     * rate, "<rate>,<restore rate>" or by default 0.18 x rate: on the PHerc1203 core crop restorations evaluated 353k
     * faces per second against 1.9M for band corrections (their QPs, factors and contact walks are not counted). */
    {const char *e=getenv("VES_ASSEMBLY_WORK_ALLOWANCE");char *end=NULL;double v=e && *e?strtod(e,&end):0;s->work_rate=v>0 && isfinite(v)?v:0;
     double r=end && *end==','?strtod(end+1,NULL):0;s->restore_work_rate=r>0 && isfinite(r)?r:0.18*s->work_rate;
     /* Off by default: with the process-wide workspace measurement (apr_workspace_check reads the process's growth),
      * starting the largest unions together raises concurrent memory and changes which restorations trip it (PHerc1203
      * crop round 31: 3 qualifying restorations stopped before their ladder). Exact only under a per-job measurement. */
     s->union_order=ahb_env_switch("VES_ASSEMBLY_ESCALATION_ORDER",0);
     if(s->work_rate>0)fprintf(stderr,"[bottom up] EXPERIMENT: deterministic work allowance, %.6g evaluated faces per allowance second, %.6g in restorations\n",
                               s->work_rate,s->restore_work_rate);}
    /* (2026-11-02, hybrid re-flatten; EXPERIMENT, off by default = byte-identical; docs/hybrid-bottom-up-reflatten-2026-11-02.md) */
    {const char *e=getenv("VES_ASSEMBLY_CONNECTION_RATIO");
     if(e && *e){char *end=NULL;double ratio=strtod(e,&end);
         if(end==e || *end || (ratio!=0 && ratio!=ASM_CONNECTION_METRIC_RATIO)){
             fprintf(stderr,"[bottom up] VES_ASSEMBLY_CONNECTION_RATIO requires 0 or %.17g\n",(double)ASM_CONNECTION_METRIC_RATIO);return -1;
         }
         s->connection_metric_ratio=ratio;
     }}
    s->reflatten_mode=ASM_REPAIR_HIERARCHY_REFLATTEN;s->reflatten_reseed=ASM_REPAIR_HIERARCHY_REFLATTEN_RESEED;
    s->reflatten_hops=ASM_REPAIR_HIERARCHY_REFLATTEN_HOPS;s->reflatten_max_faces=ASM_REPAIR_HIERARCHY_REFLATTEN_MAX_FACES;
    s->reflatten_widen=ASM_REPAIR_HIERARCHY_REFLATTEN_WIDEN;
    {const char *e=getenv("VES_ASSEMBLY_REFLATTEN");
     if(e && *e){
        char *end=NULL;long mode=strtol(e,&end,10);
        if(end!=e && mode>=0 && mode<=2){
            s->reflatten_mode=(int)mode;
            if(*end==','){long v=strtol(end+1,&end,10);if(v==0 || v==1)s->reflatten_reseed=(int)v;}
            if(*end==','){long v=strtol(end+1,&end,10);if(v>=1 && v<=ASM_REPAIR_HIERARCHY_BAND_HOPS)s->reflatten_hops=(size_t)v;}
            if(*end==','){long v=strtol(end+1,&end,10);if(v>=0)s->reflatten_max_faces=(size_t)v;}
            if(*end==','){long v=strtol(end+1,&end,10);if(v>=0 && v<=8)s->reflatten_widen=(int)v;}
        }else fprintf(stderr,"[bottom up] VES_ASSEMBLY_REFLATTEN=%s ignored (<0|1|2>[,<reseed>[,<hops>[,<max faces>[,<widen>]]]])\n",e);
     }
     if(s->reflatten_mode)fprintf(stderr,"[bottom up] EXPERIMENT: hybrid re-flatten mode %d (reseed %d, band up to %zu hops, widen %d, complete union under %zu faces)\n",
                                  s->reflatten_mode,s->reflatten_reseed,s->reflatten_hops,s->reflatten_widen,s->reflatten_max_faces);}
    s->overlap_fix=ASM_REPAIR_HIERARCHY_OVERLAP_FIX;s->stacked_deferred=0;
    {const char *e=getenv("VES_ASSEMBLY_OVERLAP_FIX");
     if(e && *e){
        char *end=NULL;long v=strtol(e,&end,10);
        if(end!=e && !*end && v>=0 && v<=3)s->overlap_fix=(int)v;
        else fprintf(stderr,"[bottom up] VES_ASSEMBLY_OVERLAP_FIX=%s ignored (0..3: 1 re-flatten overlaps in every phase, 2 the stacked refusal defers to 3-D)\n",e);
     }
     fprintf(stderr,"[bottom up] overlap fix %d%s: %s; %s\n",s->overlap_fix,s->overlap_fix!=ASM_REPAIR_HIERARCHY_OVERLAP_FIX?" (VES_ASSEMBLY_OVERLAP_FIX)":"",
         (s->overlap_fix&AHB_OVERLAP_REFLATTEN)?(s->reflatten_mode?"overlaps are re-flattened in every phase":"overlap re-flatten asked, but the re-flatten is off"):"re-flatten in the escalation only",
         (s->overlap_fix&AHB_OVERLAP_STACKED)?"a stacked join-phase fit defers to the 3-D certificate":"a stacked join-phase fit is refused on its 2-D overlap");}
    s->held_no_eject=ahb_env_switch("VES_ASSEMBLY_HELD_NO_EJECT",ASM_REPAIR_HIERARCHY_HELD_NO_EJECT);s->held_rel=NULL;s->held_n=0;
    s->held_no_eject_refusals=0;
    if(s->held_no_eject)fprintf(stderr,"[bottom up] %sheld no-eject: a merge resting on held distortion vetoes alone is refused "
        "instead of ejecting charts%s\n",ASM_REPAIR_HIERARCHY_HELD_NO_EJECT?"":"EXPERIMENT: ",
        ASM_REPAIR_HIERARCHY_HELD_NO_EJECT?"":" (VES_ASSEMBLY_HELD_NO_EJECT)");
    if(getenv("VES_ASSEMBLY_WORK_BUDGET") && !strcmp(getenv("VES_ASSEMBLY_WORK_BUDGET"),"0")){
        s->work_budget=0;fprintf(stderr,"[bottom up] EXPERIMENT: wall-clock correction allowances (VES_ASSEMBLY_WORK_BUDGET=0)\n");
    }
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
    /* (2026-11-02, flex8) an earlier wave's ejection can take charts out of the anchor's lineage: a kept survey verdict
     * that measured a chart now owned by neither the successor nor the core judged a union that no longer exists (its
     * conflict edges name charts outside the union; PHerc0358 32^3, join-eject 0.15: SIGSEGV in ahb_cover_greedy) */
    if(p->verdict.arena)for(size_t i=0;i<p->verdict.n_set;i++){
        size_t o=s->owner[p->verdict.set[i]];
        if(o!=succ && o!=p->core)return 1;
    }
    /* This refusal belongs to the source seam graph, whose winding lift can
     * change when the anchor grows even outside the UV landing box. */
    if(p->status==2 && p->reason && !strcmp(p->reason,"refused_layer_loss") && p->anchor!=succ)return 1;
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
    if(s->no_escalate || s->skip_escalation || s->budget_level>=ASM_REPAIR_HIERARCHY_BUDGET_LEVELS || ahb_stop_requested())return 0;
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

/* (2026-11-05, vesuvius-c-4c, LANE DIAGNOSTIC; the user via vesuvius-c-28: "pay the damned nanosecond") The premise
 * audit for computing a chain's next wave while a straggler of ANOTHER chain still runs (VES_ASSEMBLY_WAVE_AUDIT=N:
 * every Nth eligible job; unset or 0 = off, results unchanged). A chain's first plan in a wave, computed against the
 * state as the wave began, is computed AGAIN just before its publication -- after every earlier publication of other
 * chains in the wave, its own chain untouched -- and the two results are compared bit for bit (all but timings).
 * Equal everywhere = a correction reads nothing another chain's publication changes. Plans the job surveyed again
 * this wave are not eligible (the survey rewrote the plan). */
static int ahb_audit_every=-1;
static size_t ahb_audit_seen=0,ahb_audit_n=0,ahb_audit_bad=0;
static int ahb_audit_setting(void)
{
    if(ahb_audit_every<0){const char *e=getenv("VES_ASSEMBLY_WAVE_AUDIT");long v=e && *e?strtol(e,NULL,10):0;ahb_audit_every=v>0?(int)v:0;}
    return ahb_audit_every;
}
static int ahb_audit_eval_equal(const AhbEval *a,const AhbEval *b)
{
    return a->complete==b->complete && a->forced==b->forced && a->seam_edges==b->seam_edges && a->contact_edges==b->contact_edges &&
        a->contact_pairs==b->contact_pairs && a->removed==b->removed && a->components==b->components && a->parent_root==b->parent_root &&
        !memcmp(&a->violation,&b->violation,sizeof a->violation) && !memcmp(&a->contact_area,&b->contact_area,sizeof a->contact_area) &&
        !memcmp(&a->parent_area,&b->parent_area,sizeof a->parent_area) && !memcmp(&a->removed_area,&b->removed_area,sizeof a->removed_area) &&
        a->released==b->released;
}
static const char *ahb_audit_diff(const AhbState *s,const AhbFix *a,const AhbFix *b)
{
    if(a->computed!=b->computed)return "computed";
    if(a->cut_short!=b->cut_short)return "cut_short";
    if(a->rigid_only!=b->rigid_only)return "rigid_only";
    if(memcmp(&a->connection_metric_ratio,&b->connection_metric_ratio,sizeof(double)))return "connection_metric_ratio";
    if(a->U.charts!=b->U.charts || a->U.anchor!=b->U.anchor || a->U.core!=b->U.core)return "union";
    if(a->U.charts && (!a->U.chart || !b->U.chart || memcmp(a->U.chart,b->U.chart,a->U.charts*sizeof *a->U.chart)))return "union charts";
    const AhbOutcome *x=&a->out,*y=&b->out;
    if(x->accepted!=y->accepted || x->terminal!=y->terminal || x->limited!=y->limited || x->stalled!=y->stalled)return "outcome flags";
    if((x->reason==NULL)!=(y->reason==NULL) || (x->reason && strcmp(x->reason,y->reason)))return "reason";
    if(x->levels!=y->levels || x->band_max!=y->band_max || x->widened!=y->widened)return "levels";
    if(x->ce_edges!=y->ce_edges || x->ce_seam!=y->ce_seam || x->ce_wall!=y->ce_wall || x->ce_dup!=y->ce_dup || x->ce_other!=y->ce_other ||
       memcmp(&x->ce_dist_p50,&y->ce_dist_p50,sizeof(double)))return "contact anatomy";
    if(x->rf_levels!=y->rf_levels || x->rf_expired!=y->rf_expired || x->rf_hopeless!=y->rf_hopeless || x->rf_widened!=y->rf_widened ||
       x->rf_tried!=y->rf_tried || x->rf_adopted!=y->rf_adopted || x->rf_stacked!=y->rf_stacked || memcmp(&x->rf_work,&y->rf_work,sizeof(double)) ||
       x->rf_band_charts!=y->rf_band_charts || x->rf_field_faces!=y->rf_field_faces)return "re-flatten";
    {   const AhbReflattenReport *r=&x->rf_last,*q=&y->rf_last;
        if(r->solved!=q->solved || r->work_expired!=q->work_expired || r->pace_stopped!=q->pace_stopped || r->qualified_stop!=q->qualified_stop ||
           r->ordinary_accepted!=q->ordinary_accepted || r->seams!=q->seams || r->rows!=q->rows || r->held!=q->held || r->seeded!=q->seeded ||
           r->unseated!=q->unseated || r->iterations!=q->iterations || r->evaluations!=q->evaluations || r->factorizations!=q->factorizations ||
           r->failing_seams!=q->failing_seams || r->bad_charts!=q->bad_charts || memcmp(&r->energy_before,&q->energy_before,sizeof(double)) ||
           memcmp(&r->energy_after,&q->energy_after,sizeof(double)) || memcmp(&r->violation_before,&q->violation_before,sizeof(double)) ||
           memcmp(&r->violation_after,&q->violation_after,sizeof(double)))return "re-flatten report";
    }
    if(!ahb_audit_eval_equal(&x->rigid,&y->rigid))return "rigid eval";
    if(!ahb_audit_eval_equal(&x->best,&y->best))return "best eval";
    if(a->n_touched!=b->n_touched || (a->n_touched && memcmp(a->touched,b->touched,a->n_touched*sizeof *a->touched)))return "touched charts";
    for(size_t k=0;k<a->U.charts;k++){
        if((a->removed?a->removed[k]:0)!=(b->removed?b->removed[k]:0))return "removed";
        if((a->conflict?a->conflict[k]:0)!=(b->conflict?b->conflict[k]:0))return "conflict";
        if((a->label?a->label[k]:0)!=(b->label?b->label[k]:0))return "label";
        const double *u=a->uv?a->uv[k]:NULL,*v=b->uv?b->uv[k]:NULL;
        if((u==NULL)!=(v==NULL))return "moved charts";
        if(u && memcmp(u,v,2*s->run->charts[a->U.chart[k]].nv*sizeof *u))return "chart coordinates";
    }
    return NULL;
}
static void ahb_audit_job(const AhbState *s,const AhbPlan *p,AhbWork *w,double deadline,int threads,const AhbFix *done,size_t wave_id)
{
    AhbFix again;memset(&again,0,sizeof again);
    ahb_fix_compute(s,p,w,deadline,threads,&again);
    const char *diff=ahb_audit_diff(s,done,&again);ahb_audit_n++;
    if(diff){ahb_audit_bad++;fprintf(stderr,"[wave audit] MISMATCH round %zu wave %zu (anchor %zu core %zu): %s\n",s->rounds,wave_id,p->anchor,p->core,diff);}
    ahb_fix_free(&again);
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

/* (2026-11-05, vesuvius-c-4c, LANE PROTOTYPE; the user via vesuvius-c-28: "pay the damned nanosecond") VES_ASSEMBLY_DATAFLOW=1:
 * a round's chains advance independently instead of in lock-step waves. Each chain forms its waves exactly as the wave loop
 * does (the same picks, stale checks, box clashes, publication rules and global wave numbers: chain g's w-th wave is
 * s->waves + w at the round's start, as in the wave schedule, where every chain takes part in consecutive waves until it is
 * done). Its jobs go to one ready queue (largest first); when a chain's jobs of a wave are done, that wave publishes at
 * once under one lock and the chain forms its next wave, while other chains' stragglers still run. The premise -- a chain's
 * correction and publication read nothing another chain's publication changes -- is checked by VES_ASSEMBLY_WAVE_AUDIT.
 * NOT YET CANONICAL: publications run in completion order, so node ids, attempt and stamp numbers and ledger order differ
 * from the wave schedule (the geometry must not); the round-end renumbering comes after the speed is measured. */
/* (2026-11-05, vesuvius-c-4c) The dataflow round's canonical form. Publications ran in completion order; the wave schedule
 * publishes in (wave, plan index) order. Every order-dependent label is renumbered into that order at the round's end:
 * the round's new node ids (records, children, parents, owners, placement groups), attempt and stamp numbers (node records,
 * refusal records, stamp_of, refused_stamp), the round's new refusal records (their order and keys; the hash rebuilt), and
 * the commit-time ledger rows (hierarchy_merges / _reflatten / _ejected), captured in memory during the round and written
 * in canonical order with remapped ids. Frames, boxes, levels and every geometric value are order-free (a lineage's frame
 * is an older node's id; a chain reads only its own lineage). */
typedef struct AhbDfEvent {
    size_t wave,k,attempt,stamp,node0,node1,ref0,ref1;
    size_t off0[3],off1[3];
} AhbDfEvent;

typedef struct AhbDfKey {size_t wave,k,i;} AhbDfKey;
static int ahb_df_key_order(const void *a,const void *b)
{
    const AhbDfKey *x=a,*y=b;
    if(x->wave!=y->wave)return x->wave<y->wave?-1:1;
    if(x->k!=y->k)return x->k<y->k?-1:1;
    return x->i<y->i?-1:x->i>y->i;
}

/* one row of a captured ledger with its attempt column and node-id columns remapped */
static void ahb_df_row(FILE *fp,const char *row,size_t len,size_t attempt,const int *idcol,int nid,
                       size_t N0,size_t N1,const size_t *nmap,int *ok)
{
    char field[64];size_t at=0;int col=0;
    while(at<=len){
        size_t end=at;while(end<len && row[end]!=',')end++;
        size_t flen=end-at;int is_id=0;for(int q=0;q<nid;q++)is_id|=idcol[q]==col;
        if(col==0 || is_id){
            size_t v=0;if(flen<sizeof field){memcpy(field,row+at,flen);field[flen]=0;v=(size_t)strtoull(field,NULL,10);}
            if(col==0)v=attempt;else if(v>=N0 && v<N1)v=nmap[v-N0];
            if(fprintf(fp,"%zu",v)<0)*ok=0;
        }else if(flen && fwrite(row+at,1,flen,fp)!=flen)*ok=0;
        if(end<len){if(fputc(',',fp)==EOF)*ok=0;}
        at=end+1;col++;
    }
    if(fputc('\n',fp)==EOF)*ok=0;
}

static int ahb_df_canonical(AhbState *s,const AhbDfEvent *ev,size_t ne,size_t A0,size_t S0,size_t N0,size_t R0,AhbLcap *cap)
{
    const size_t N1=s->nodes,R1=s->refusals,nc=s->run->n_charts;int ok=1;
    size_t *ord=malloc((ne?ne:1)*sizeof *ord),*amap=malloc((ne?ne:1)*sizeof *amap),*smap=malloc((ne?ne:1)*sizeof *smap);
    size_t *nmap=malloc((N1>N0?N1-N0:1)*sizeof *nmap);
    AhbNode *tn=malloc((N1>N0?N1-N0:1)*sizeof *tn);
    size_t *tf=malloc((N1>N0?N1-N0:1)*sizeof *tf),*trf=malloc((N1>N0?N1-N0:1)*sizeof *trf),*trs=malloc((N1>N0?N1-N0:1)*sizeof *trs);
    size_t *trl=malloc((N1>N0?N1-N0:1)*sizeof *trl);double *trb=malloc(4*(N1>N0?N1-N0:1)*sizeof *trb);
    AhbRefusal *tr=malloc((R1>R0?R1-R0:1)*sizeof *tr);
    if(!ord || !amap || !smap || !nmap || !tn || !tf || !trf || !trs || !trl || !trb || !tr){ok=0;goto done;}
    {   AhbDfKey *key=malloc((ne?ne:1)*sizeof *key);if(!key){ok=0;goto done;}
        for(size_t i=0;i<ne;i++){key[i].wave=ev[i].wave;key[i].k=ev[i].k;key[i].i=i;}
        qsort(key,ne,sizeof *key,ahb_df_key_order);
        for(size_t i=0;i<ne;i++)ord[i]=key[i].i;
        free(key);
    }
    {   size_t next=N0;
        for(size_t c=0;c<ne;c++){
            const AhbDfEvent *e=ev+ord[c];
            if(e->attempt<=A0 || e->attempt>A0+ne || e->stamp<=S0 || e->stamp>S0+ne){ok=0;goto done;}
            amap[e->attempt-A0-1]=A0+1+c;smap[e->stamp-S0-1]=S0+1+c;
            for(size_t n=e->node0;n<e->node1;n++)nmap[n-N0]=next++;
        }
        if(next!=N1){ok=0;goto done;}
    }
#define AHB_DF_N(id) (((id)>=N0 && (id)<N1)?nmap[(id)-N0]:(id))
    /* node records and the per-node arrays of the round's new nodes, permuted */
    for(size_t n=N0;n<N1;n++){
        size_t i=n-N0;tn[i]=s->node[n];tf[i]=s->frame[n];trf[i]=s->refused_frame[n];trs[i]=s->refused_stamp[n];
        trl[i]=s->refused_level[n];memcpy(trb+4*i,s->refused_box+4*n,4*sizeof *trb);
    }
    for(size_t n=N0;n<N1;n++){
        size_t i=n-N0,t=nmap[i];s->node[t]=tn[i];s->frame[t]=tf[i];s->refused_frame[t]=trf[i];s->refused_stamp[t]=trs[i];
        s->refused_level[t]=trl[i];memcpy(s->refused_box+4*t,trb+4*i,4*sizeof *trb);
    }
    for(size_t n=0;n<N1;n++){
        AhbNode *q=s->node+n;
        q->child[0]=AHB_DF_N(q->child[0]);q->child[1]=AHB_DF_N(q->child[1]);q->parent=AHB_DF_N(q->parent);
        if(q->attempt>A0 && q->attempt<=A0+ne)q->attempt=amap[q->attempt-A0-1];
        if(s->refused_stamp[n]>S0 && s->refused_stamp[n]<=S0+ne)s->refused_stamp[n]=smap[s->refused_stamp[n]-S0-1];
    }
    for(size_t c=0;c<nc;c++){
        s->owner[c]=AHB_DF_N(s->owner[c]);
        int32_t g=s->run->charts[c].placement_group;
        if(g>=0 && (size_t)g>=N0 && (size_t)g<N1)s->run->charts[c].placement_group=(int32_t)nmap[(size_t)g-N0];
        if(s->stamp_of[c]>S0 && s->stamp_of[c]<=S0+ne)s->stamp_of[c]=smap[s->stamp_of[c]-S0-1];
    }
    /* refusal records: the round's new ones in canonical order, keys and attempts remapped; the hash rebuilt */
    for(size_t r=R0;r<R1;r++)tr[r-R0]=s->refusal[r];
    {   size_t next=R0;
        for(size_t c=0;c<ne;c++){
            const AhbDfEvent *e=ev+ord[c];
            for(size_t r=e->ref0;r<e->ref1;r++)s->refusal[next++]=tr[r-R0];
        }
        if(next!=R1){ok=0;goto done;}
    }
    for(size_t r=0;r<R1;r++){
        AhbRefusal *x=s->refusal+r;size_t a=AHB_DF_N((size_t)x->a),b=AHB_DF_N((size_t)x->b);
        x->a=a<b?a:b;x->b=a<b?b:a;
        if(x->attempt>A0 && x->attempt<=A0+ne)x->attempt=amap[x->attempt-A0-1];
    }
    if(s->slots){
        for(size_t k=0;k<s->slots;k++)s->slot[k]=SIZE_MAX;
        for(size_t k=0;k<R1;k++){
            size_t at=ahb_slot_of((size_t)s->refusal[k].a,(size_t)s->refusal[k].b,s->slots);
            while(s->slot[at]!=SIZE_MAX)at=(at+1)&(s->slots-1);
            s->slot[at]=k;
        }
    }
    /* the captured ledger rows, in canonical order */
    {
        FILE *fp[3]={s->ledger,s->reflatten_ledger,s->ejections};
        static const int merges_ids[]={1,2,3,4,18},reflatten_ids[]={1,2};
        for(int w=0;w<3;w++){
            if(!fp[w])continue;
            for(size_t c=0;c<ne;c++){
                const AhbDfEvent *e=ev+ord[c];const char *b=cap->buf[w];size_t at=e->off0[w];
                while(at<e->off1[w]){
                    size_t end=at;while(end<e->off1[w] && b[end]!='\n')end++;
                    ahb_df_row(fp[w],b+at,end-at,amap[e->attempt-A0-1],w==0?merges_ids:reflatten_ids,w==0?5:w==1?2:0,N0,N1,nmap,&ok);
                    at=end+1;
                }
            }
            if(fflush(fp[w]))ok=0;
        }
    }
#undef AHB_DF_N
done:
    free(ord);free(amap);free(smap);free(nmap);free(tn);free(tf);free(trf);free(trs);free(trl);free(trb);free(tr);
    return ok?0:-1;
}

typedef struct AhbDataflow {
    AhbState *s;AhbRound *R;Arena_T scratch;AhbWork *pubwork;AhbPublish *pub;size_t *changed;double deadline;
    AhbPlan *plan;size_t m,chains,*first,*length,*order,*group;uint8_t *pending,*accounted;AhbFix *fix;double *taken;
    size_t base_wave,max_wave,*cw,*pick,*npick,*open;uint8_t *done;size_t chains_left;
    size_t *queue,*qcost,*qwave,nq,running;
    size_t *deferred,*resurveyed,*accepted,*corrections,*retried;int *rc;
    AhbDfEvent *ev;size_t nev;AhbLcap *cap;size_t *wave_fixes;   /* the round's commits, its captured ledgers, fixes per wave */
} AhbDataflow;


/* ahb_commit with its event recorded (ahb_df_canonical). Caller holds the lock. */
static int ahb_df_commit(AhbDataflow *D,size_t wave_id,size_t k,const AhbPlan *p,const AhbFix *f,int onto,size_t *parent)
{
    AhbState *s=D->s;AhbDfEvent *e=D->ev+D->nev;
    e->wave=wave_id;e->k=k;e->node0=s->nodes;e->ref0=s->refusals;for(int w=0;w<3;w++)e->off0[w]=D->cap->len[w];
    int got=ahb_commit(s,p,f,D->pub,onto,parent);
    e->attempt=s->attempts;e->stamp=s->stamp;e->node1=s->nodes;e->ref1=s->refusals;for(int w=0;w<3;w++)e->off1[w]=D->cap->len[w];
    D->nev++;return got;
}

/* Chain g's wave publication: the wave loop's publication rules for one lineage (first pick plain, later picks onto the
 * successor when still valid, else retried next wave). Caller holds the lock. */
static void ahb_df_publish(AhbDataflow *D,size_t g,size_t wave_id)
{
    AhbState *s=D->s;AhbRound *R=D->R;int published=0;size_t fixes=0;const size_t W=ASM_REPAIR_HIERARCHY_WAVE_CORES;
    for(size_t t=0;t<D->npick[g];t++)fixes+=D->plan[D->pick[g*W+t]].status==1;
    *D->corrections+=fixes;s->corrections+=fixes;D->wave_fixes[wave_id-D->base_wave]+=fixes;
    for(size_t t=0;t<D->npick[g];t++){
        size_t k=D->pick[g*W+t];AhbPlan *p=D->plan+k;AhbFix *f=p->status==1?D->fix+k:NULL;size_t parent=SIZE_MAX;
        int got=0,retry=0;
        s->n_changed=0;
        if(*D->rc){p->discarded_seconds+=D->fix[k].seconds;ahb_fix_free(D->fix+k);continue;}
        if(!published)got=ahb_df_commit(D,wave_id,k,p,f,0,&parent);
        else{
            size_t succ=R->succ[p->origin];
            if(p->status==0){
                size_t successor=succ;
                if(ahb_stale(s,R,D->scratch,D->pubwork->mark,p,&successor))retry=1;
                else{p->x=successor;p->y=p->core;p->anchor=successor;got=ahb_df_commit(D,wave_id,k,p,NULL,0,&parent);}
            }
            else if(f && ahb_fix_accepted(s,p,f)){
                if(!ahb_conflicts(&f->out.best) && ahb_fix_valid(s,R,D->scratch,D->pubwork->mark,p,f,succ,wave_id)){
                    p->x=succ;p->y=p->core;p->anchor=succ;got=ahb_df_commit(D,wave_id,k,p,f,1,&parent);
                }else retry=1;
            }
            else got=ahb_df_commit(D,wave_id,k,p,f,0,&parent);
        }
        if(retry)p->discarded_seconds+=D->fix[k].seconds;
        ahb_fix_free(D->fix+k);
        if(retry){(*D->retried)++;continue;}
        D->accounted[k]=1;
        D->pending[k]=0;ahb_verdict_free(&p->verdict);
        if(p->refit){s->refits++;s->refit_rigid+=(size_t)(got>0 && p->status==0);}
        if(got<0){*D->rc=-1;continue;}
        if(!got)continue;
        (*D->accepted)++;published=1;R->succ[p->origin]=parent;
        for(size_t q=0;q<s->n_changed;q++){
            size_t c=D->changed[q];R->wave[c]=wave_id;
            if(!R->dirty[c]){R->dirty[c]=1;R->link[c]=R->head[p->origin];R->head[p->origin]=c;}
        }
    }
}

/* Forms chain g's next wave (the wave loop's per-chain pick) and queues its jobs; a wave with nothing to compute publishes
 * at once and the next is formed. Caller holds the lock. */
static void ahb_df_form(AhbDataflow *D,size_t g)
{
    AhbState *s=D->s;const size_t W=ASM_REPAIR_HIERARCHY_WAVE_CORES;
    for(;;){
        if(D->done[g])return;
        if(*D->rc){D->done[g]=1;D->chains_left--;return;}
        if(ahb_stop_requested())D->deadline=ves_clock_sec();
        size_t wave_id=D->base_wave+(++D->cw[g]),picked=0;
        for(size_t j=D->first[g];j<D->first[g]+D->length[g] && picked<W;j++){
            size_t k=D->order[j];if(!D->pending[k])continue;
            AhbPlan *p=D->plan+k;size_t successor=p->anchor;
            int stale=ahb_stale(s,D->R,D->scratch,D->pubwork->mark,p,&successor);
            if(stale==2){(*D->deferred)++;ahb_verdict_free(&p->verdict);D->pending[k]=0;continue;}
            double b[4];ahb_core_box(s,p,b);int clash=0;
            for(size_t t=0;t<picked && !clash;t++){
                const double *o=D->taken+4*t;clash=b[0]<=o[2] && o[0]<=b[2] && b[1]<=o[3] && o[1]<=b[3];
            }
            if(clash)continue;
            if(stale){p->x=successor;p->y=p->core;p->resurvey=1;(*D->resurveyed)++;}
            else if(successor!=p->anchor){p->x=successor;p->y=p->core;p->anchor=successor;}
            memcpy(D->taken+4*picked,b,sizeof b);D->pick[g*W+picked]=k;picked++;
        }
        D->npick[g]=picked;
        if(!picked){D->cw[g]--;D->done[g]=1;D->chains_left--;return;}
        if(D->cw[g]>D->max_wave)D->max_wave=D->cw[g];
        D->open[g]=0;
        for(size_t t=0;t<picked;t++){
            size_t k=D->pick[g*W+t];const AhbPlan *q=D->plan+k;
            if(!q->resurvey && q->status!=1)continue;
            size_t cost=s->budget_level && s->union_order?s->node[q->x].faces+s->node[q->y].faces:q->local_faces;
            D->queue[D->nq]=k;D->qcost[D->nq]=cost;D->qwave[D->nq]=wave_id;D->nq++;D->open[g]++;
        }
        if(D->open[g])return;
        ahb_df_publish(D,g,wave_id);
    }
}

/* The round's waves as a dataflow: every worker takes the largest ready job; the thread finishing a chain's last job of a
 * wave publishes that wave and forms the chain's next one. */
static void ahb_df_run(AhbDataflow *D,AhbWork *work,int workers)
{
    AhbState *s=D->s;
    for(size_t g=0;g<D->chains;g++)ahb_df_form(D,g);
#pragma omp parallel num_threads(workers)
    {
        int t=0;
#ifdef _OPENMP
        t=omp_get_thread_num();
#endif
        int idle=0;
        for(;;){
            size_t k=SIZE_MAX,wave_id=0;int finished=0;
#pragma omp critical(ahb_dataflow)
            {
                if(D->nq){
                    size_t best=0;
                    for(size_t i=1;i<D->nq;i++)if(D->qcost[i]>D->qcost[best] || (D->qcost[i]==D->qcost[best] && D->queue[i]<D->queue[best]))best=i;
                    k=D->queue[best];wave_id=D->qwave[best];D->nq--;
                    D->queue[best]=D->queue[D->nq];D->qcost[best]=D->qcost[D->nq];D->qwave[best]=D->qwave[D->nq];D->running++;
                }
                else if(!D->running)finished=1;
            }
            if(finished)break;
            if(k==SIZE_MAX){ves_sleep_ms(++idle<64?0:1);continue;}
            idle=0;
            VesPool_job_enter();
            ahb_wave_job(s,D->plan+k,work+t,ahb_live_deadline(D->deadline),D->fix+k,1,wave_id-1);
            VesPool_job_leave();
#pragma omp critical(ahb_dataflow)
            {
                size_t g=D->group[D->plan[k].origin];D->running--;
                if(--D->open[g]==0){ahb_df_publish(D,g,D->base_wave+D->cw[g]);ahb_df_form(D,g);}
            }
        }
    }
}

static int ahb_reduce(AhbState *s,double deadline)
{
    size_t nc=s->run->n_charts;int workers=s->workers>1?(int)s->workers:1,rc=0;
    const char *rigid_option=getenv("VES_ASSEMBLY_RIGID_FIRST");
    int rigid_first=rigid_option && !strcmp(rigid_option,"1");s->cheap_only=rigid_first;
    const char *lazy_option=getenv("VES_ASSEMBLY_LAZY_RIGID");
    if(lazy_option && !strcmp(lazy_option,"1"))ahb_lazy_enable(s);
    size_t entry_waves=s->waves;s->batch_done=0;s->end_reason=AHB_END_NONE;
    /* The cores a wave's finished jobs leave idle are lent to the contact
     * walks of the jobs still running (ves_pool.h; walks stay bit-identical). */
    VesPool_configure(workers);
    /* (2026-11-02) idle cores also run the restoration QPs' backward sweeps (Sparse_factor_solve_need; bit-identical) */
    Sparse_set_runner(VesPool_run,VesPool_share,VesPool_cores());
    Arena_T arena=Arena_new(),scratch=Arena_new_sized((size_t)1<<20);
    AhbWork *work=ARENA_ALLOC(arena,(size_t)workers*sizeof *work);
    for(int t=0;t<workers;t++)work[t]=ahb_work(arena,nc);
    AhbWork pubwork=ahb_work(arena,nc);   /* (2026-11-05) the dataflow publisher's own scratch (VES_ASSEMBLY_DATAFLOW) */
    size_t *changed=ARENA_ALLOC(arena,2*(nc?nc:1)*sizeof *changed);
    AhbPublish pub=ahb_publish_scratch(arena,nc);
    AhbRound R;R.link=ARENA_ALLOC(arena,(nc?nc:1)*sizeof *R.link);R.dirty=ARENA_CALLOC(arena,nc?nc:1,1);
    R.wave=ARENA_CALLOC(arena,nc?nc:1,sizeof *R.wave);
    /* A stop file ends the deadline now: no new round starts, and a round in
     * progress drains through its ordinary deadline paths. */
    if(ahb_stop_requested())deadline=ves_clock_sec();
    while(ves_clock_sec()<deadline){
        if(ahb_stop_requested()){deadline=ves_clock_sec();s->end_reason=AHB_END_STOP;break;}
        Arena_Mark mark=Arena_save(arena);size_t count=0,m=0,anchors=0,accepted=0,deferred=0,waves=0,corrections=0,retried=0,resurveyed=0,skipped=s->news_skipped;
        double round_started=ves_clock_sec(),correcting=0;int cheap_round=s->cheap_only;
        AhbPair *queue=ahb_queue(arena,s,&count);
        if(!count){Arena_restore(arena,mark);
            if(s->cheap_only){s->cheap_only=0;continue;}
            if(ahb_escalate(s))continue;s->batch_done=1;s->end_reason=AHB_END_CONVERGED;break;}
        R.nodes=s->nodes;
        uint8_t *role=ARENA_CALLOC(arena,R.nodes,1); /* 1 anchor, 2 core */
        size_t plan_count=s->batch_plans && count>s->batch_plans?s->batch_plans:count;
        AhbPlan *plan=ARENA_CALLOC(arena,plan_count,sizeof *plan);AhbJob *job=ARENA_ALLOC(arena,plan_count*sizeof *job);
        R.succ=ARENA_ALLOC(arena,R.nodes*sizeof *R.succ);R.head=ARENA_ALLOC(arena,R.nodes*sizeof *R.head);
        size_t *group=ARENA_ALLOC(arena,R.nodes*sizeof *group);
        for(size_t n=0;n<R.nodes;n++)R.succ[n]=R.head[n]=group[n]=SIZE_MAX;
        int truncated=0,yielded=0;
        for(size_t i=0;i<count;i++){
            const AhbPair *q=queue+i;
            if(!ahb_active(s,q->a) || !ahb_active(s,q->b) || ahb_skip(s,q->a,q->b))continue;
            AhbPlan t;memset(&t,0,sizeof t);t.x=q->a;t.y=q->b;ahb_order_pair(s,&t);
            if(role[t.core] || role[t.anchor]==2)continue;
            if(ahb_no_news(s,t.anchor,t.core)){s->news_skipped++;continue;}
            if(s->batch_plans && m>=s->batch_plans){truncated=1;break;}
            anchors+=!role[t.anchor];role[t.anchor]=1;role[t.core]=2;plan[m].x=q->a;plan[m].y=q->b;m++;
        }
        if(!m){Arena_restore(arena,mark);
            if(s->cheap_only){s->cheap_only=0;continue;}
            if(ahb_escalate(s))continue;s->batch_done=1;s->end_reason=AHB_END_CONVERGED;break;}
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
        uint8_t *pending=ARENA_ALLOC(arena,m),*published=ARENA_CALLOC(arena,chains,1),*accounted=ARENA_CALLOC(arena,m,1);memset(pending,1,m);
        size_t *wave=ARENA_ALLOC(arena,m*sizeof *wave),*need=ARENA_ALLOC(arena,m*sizeof *need);
        AhbFix *fix=ARENA_CALLOC(arena,m,sizeof *fix);
        uint8_t *audit_ok=ARENA_CALLOC(arena,m?m:1,1);int audit_threads=1;   /* (2026-11-05) VES_ASSEMBLY_WAVE_AUDIT */
        double *taken=ARENA_ALLOC(arena,4*ASM_REPAIR_HIERARCHY_WAVE_CORES*sizeof *taken);
        s->changed=changed;
        if(s->dataflow && !s->batch_plans){   /* (2026-11-05) LANE PROTOTYPE, see AhbDataflow */
            AhbDataflow D;memset(&D,0,sizeof D);
            D.s=s;D.R=&R;D.scratch=scratch;D.pubwork=&pubwork;D.pub=&pub;D.changed=changed;D.deadline=deadline;
            D.plan=plan;D.m=m;D.chains=chains;D.first=first;D.length=length;D.order=order;D.group=group;
            D.pending=pending;D.accounted=accounted;D.fix=fix;D.taken=taken;D.base_wave=s->waves;D.chains_left=chains;
            D.cw=ARENA_CALLOC(arena,chains?chains:1,sizeof *D.cw);D.npick=ARENA_CALLOC(arena,chains?chains:1,sizeof *D.npick);
            D.open=ARENA_CALLOC(arena,chains?chains:1,sizeof *D.open);D.done=ARENA_CALLOC(arena,chains?chains:1,1);
            D.pick=ARENA_ALLOC(arena,(chains?chains:1)*ASM_REPAIR_HIERARCHY_WAVE_CORES*sizeof *D.pick);
            D.queue=ARENA_ALLOC(arena,(m?m:1)*sizeof *D.queue);D.qcost=ARENA_ALLOC(arena,(m?m:1)*sizeof *D.qcost);
            D.qwave=ARENA_ALLOC(arena,(m?m:1)*sizeof *D.qwave);
            D.deferred=&deferred;D.resurveyed=&resurveyed;D.accepted=&accepted;D.corrections=&corrections;D.retried=&retried;D.rc=&rc;
            D.ev=ARENA_ALLOC(arena,(m?m:1)*sizeof *D.ev);D.wave_fixes=ARENA_CALLOC(arena,m+2,sizeof *D.wave_fixes);
            AhbLcap lcap;memset(&lcap,0,sizeof lcap);D.cap=&lcap;
            const size_t df_A0=s->attempts,df_S0=s->stamp,df_N0=s->nodes,df_R0=s->refusals;
            {   /* nodes for every publication of the round, so no reallocation races a running job */
                size_t bound=0;for(size_t k=0;k<m;k++)bound+=s->node[plan[k].x].charts+s->node[plan[k].y].charts;
                (void)ahb_reserve(s,s->nodes+bound);
            }
            s->lcap=&lcap;
            double df_started=ves_clock_sec();
            ahb_df_run(&D,work,workers);
            correcting+=ves_clock_sec()-df_started;s->waves=D.base_wave+D.max_wave;waves+=D.max_wave;deadline=D.deadline;
            s->lcap=NULL;
            if(ahb_df_canonical(s,D.ev,D.nev,df_A0,df_S0,df_N0,df_R0,&lcap))rc=-1;
            for(int w=0;w<3;w++)free(lcap.buf[w]);
            for(size_t w=0;w<=D.max_wave;w++)if(D.wave_fixes[w]>s->widest)s->widest=D.wave_fixes[w];
        }
        else
        while(!rc){
            if(ahb_stop_requested())deadline=ves_clock_sec();   /* the remaining waves end at their deadline paths */
            if(s->batch_plans && (ves_clock_sec()>=deadline ||
               (s->batch_waves && s->waves-entry_waves>=s->batch_waves))){yielded=1;break;}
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
             * the long corrections start first. Commits keep queue order.
             * (2026-11-02) An escalated round's corrections end in a complete-
             * component restoration (ahb_restore_join), whose cost follows the
             * whole union's faces, not the first band's: order by those. Only
             * the start order changes; every job reads the wave's state. */
            for(size_t j=0;j<needed;j++){
                const AhbPlan *q=plan+wave[need[j]];
                size_t cost=s->budget_level && s->union_order?s->node[q->x].faces+s->node[q->y].faces:q->local_faces;
                job[j]=(AhbJob){cost,need[j]};
            }
            qsort(job,needed,sizeof *job,ahb_job_order);
            for(size_t j=0;j<needed;j++)need[j]=job[j].k;
            /* A lone job keeps the solver's own contact-walk threads, which a
             * parallel region would serialize. */
            for(size_t k=0;k<n;k++)audit_ok[k]=(uint8_t)!plan[wave[k]].resurvey;
            audit_threads=needed==1?lone:1;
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
            size_t wave_published=0;   /* (2026-11-05) accepted publications so far this wave (VES_ASSEMBLY_WAVE_AUDIT) */
            for(size_t k=0;k<n;k++){
                AhbPlan *p=plan+wave[k];AhbFix *f=p->status==1?fix+k:NULL;size_t g=group[p->origin],parent=SIZE_MAX;
                int got=0,retry=0;
                s->n_changed=0;
                if(rc){p->discarded_seconds+=fix[k].seconds;ahb_fix_free(fix+k);continue;}
                if(!published[g] && wave_published && f && f->computed && audit_ok[k] && ahb_audit_setting() &&
                   (ahb_audit_seen++%(size_t)ahb_audit_setting())==0)
                    ahb_audit_job(s,p,work,ahb_live_deadline(deadline),audit_threads,f,wave_id);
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
                if(retry)p->discarded_seconds+=fix[k].seconds;
                ahb_fix_free(fix+k);
                if(retry){retried++;continue;}
                accounted[wave[k]]=1;
                pending[wave[k]]=0;ahb_verdict_free(&p->verdict);
                if(p->refit){s->refits++;s->refit_rigid+=(size_t)(got>0 && p->status==0);}
                if(got<0){rc=-1;continue;}
                if(!got)continue;
                accepted++;published[g]=1;R.succ[p->origin]=parent;wave_published++;
                for(size_t q=0;q<s->n_changed;q++){
                    size_t c=changed[q];R.wave[c]=wave_id;
                    if(!R.dirty[c]){R.dirty[c]=1;R.link[c]=R.head[p->origin];R.head[p->origin]=c;}
                }
            }
            for(size_t k=0;k<n;k++)published[group[plan[wave[k]].origin]]=0;
        }
        s->changed=NULL;s->n_changed=0;s->deferred+=deferred;s->resurveys+=resurveyed;
        for(size_t k=0;k<m;k++){
            if(!accounted[k])s->discarded_work+=plan[k].seconds+plan[k].discarded_seconds;
            ahb_verdict_free(&plan[k].verdict);
        }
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
        if(!cheap_round && !truncated && !yielded && s->no_escalate && (double)accepted<ASM_REPAIR_HIERARCHY_HANDOVER_ACCEPT*(double)m){
            fprintf(stderr,"[bottom up] round %zu accepted %zu of %zu plans: handing over to the join phase\n",s->rounds,accepted,m);
            s->batch_done=1;s->end_reason=AHB_END_HANDOVER;break;
        }
        if(rc)break;                             /* a failed publish fails the pass; no further round */
        if(rigid_first && !cheap_round && accepted)s->cheap_only=1;
        if(yielded || (s->batch_waves && s->waves-entry_waves>=s->batch_waves)){
            s->end_reason=s->batch_waves && s->waves-entry_waves>=s->batch_waves?AHB_END_WAVES:AHB_END_YIELD;break;
        }
    }
    /* The loop's own condition ended it: the deadline (or a stop file, which
     * pulls the deadline in) came before the frontier was exhausted. */
    if(rc)s->end_reason=AHB_END_ERROR;
    else if(s->end_reason==AHB_END_NONE)s->end_reason=ahb_stop_requested()?AHB_END_STOP:AHB_END_DEADLINE;
    {
        double total=s->accepted_work+s->refused_work+s->discarded_work;
        fprintf(stderr,"[bottom up] attempt work this pass: accepted %.3f s, refused %.3f s, discarded %.3f s; "
            "unproductive %.2f%% (target 5%%; summed attempt wall time, not elapsed); widening %d: %zu widened levels, "
            "%zu accepted merges widened; ended: %s\n",
            s->accepted_work,s->refused_work,s->discarded_work,total>0?100*(s->refused_work+s->discarded_work)/total:0,
            s->widen,s->widened_levels,s->widened_accepts,ahb_end_name(s->end_reason));
        if(s->overlap_fix)fprintf(stderr,"[bottom up] overlap fix %d: %zu re-flattens tried, %zu adopted (every phase); %zu stacked "
            "join-phase fits sent to the correction instead of refused (no layer pair and no fused wall in 3-D)\n",
            s->overlap_fix,s->reflatten_tried,s->reflatten_adopted,s->stacked_deferred);
        for(int a=0;a<2;a++){
            const size_t *t=s->contact_anatomy[a];
            if(t[5])fprintf(stderr,"[bottom up] contact anatomy, %s corrections: %zu attempts, %zu contact edges: %zu seam-joined (same sheet), "
                "%zu wall layer pairs (another wrap), %zu duplicate layer pairs, %zu other\n",a?"accepted":"refused",t[5],t[0],t[1],t[2],t[3],t[4]);
        }
        long long c[11];ConvexQp_counts(c);size_t pr=0,ph=0;VesPool_counts(&pr,&ph);
        if(ahb_audit_setting())fprintf(stderr,"[wave audit] %zu jobs recomputed after other chains' publications, %zu mismatches\n",ahb_audit_n,ahb_audit_bad);
        fprintf(stderr,"[bottom up] OSQP so far: %lld solves, %lld iterations (%.0f per solve), %lld at max_iter, %lld polished, %.1f s (setup %.1f s); "
            "solved in <100/<300/<1000/<2000/more iterations: %lld/%lld/%lld/%lld/%lld; pooled walks %zu borrowing %zu helpers\n",
            c[0],c[1],c[0]?(double)c[1]/(double)c[0]:0.0,c[2],c[3],1e-6*(double)c[4],1e-6*(double)c[5],c[6],c[7],c[8],c[9],c[10],pr,ph);
        long long probe[APC_PROBE_COUNTS];AsmRepair_probe_counts(probe);
        fprintf(stderr,"[bottom up] feasibility probes so far: %lld, %lld ended by the last violator, %lld pooled; cut sweeps %lld",
            probe[0],probe[1],probe[2],probe[5]);
        if(probe[3] || probe[6])fprintf(stderr,"; audited %lld probes, MISMATCHES %lld, %lld cut sweeps, CUT MISMATCHES %lld",probe[3],probe[4],probe[6],probe[7]);
        {long long pool[2];AsmRepair_pool_audit_counts(pool);if(pool[0])fprintf(stderr,"; audited %lld pooled face loops, POOL MISMATCHES %lld",pool[0],pool[1]);}
        fprintf(stderr,"; bisections broken %lld\n",AsmRepair_bisect_broken());
    }
    s->cheap_only=0;
    /* Existing ASR/delta consumers see explicit UVs. A later persistent
     * reference format can carry these poses across this boundary too. */
    ahb_lazy_flush(s);
    if(s->lazy)fprintf(stderr,"[bottom up] lazy placements: %zu rigid chart moves, %zu deferred vertex updates, %zu vertices materialized at boundaries\n",
        s->lazy_moves,s->lazy_vertices,s->lazy_flushed);
    Arena_dispose(&pub.scratch);Arena_dispose(&scratch);Arena_dispose(&arena);return rc;
}
