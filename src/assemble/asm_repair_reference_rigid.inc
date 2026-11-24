static int ahb_pair_field_write(const AsmRun *source,const AhbLocal *local,const size_t *global,const char *dir);   /* aarch64 build: declared before its first use */
/* Private recovery trials. Complete source-normal bounds establish the layer
 * decision before the ordinary survey. Correction is available only in a
 * SLIM-qualified build. The optional retained-remnant trial preserves every
 * chart under the native minor-separation policy. Every resulting piece is
 * checked against the original geometry; no failing seam is released. */
typedef struct HbsRow {
    size_t a,b,parent,charts;
    AsmWindingVerdict layers;
    int accepted,status;
    const char *reason;
    double seconds;
    size_t conflicts_before,conflicts_after,levels;
    int limited,rigid_only_screen,contact_shortcut_bypassed,partition_layers_checked;
    size_t removed,components,output_first,output_end;
    size_t hypothesis_seams;
    int hypothesis_rolled_back;
    double area_a,area_b,parent_area,separated_area,moment_before,moment_after,covered_before,covered_after;
} HbsRow;

static int hbs_connectivity_gain(double before,double after)
{
    return isfinite(before) && isfinite(after) && after>before+1e-12*fmax(1,before);
}

/* A close-up joins a complete seed. An improved area moment can still mean
 * that seed was cut into dozens of remnants; it is not a single-sheet test. */
static int hbs_single_output(const AhbFix *fix)
{
    if(!fix || !fix->U.charts || !fix->removed || !fix->label)return 0;
    size_t label=fix->label[0];if(label==SIZE_MAX)return 0;
    for(size_t k=0;k<fix->U.charts;k++)
        if(fix->removed[k] || fix->label[k]!=label)return 0;
    return 1;
}

static double hbs_proposed_moment(const AhbState *s,const AhbFix *fix,Arena_T scratch)
{
    Arena_Mark mark=Arena_save(scratch);double moment=0;
    double *area=ARENA_CALLOC(scratch,s->run->n_charts,sizeof *area);
    for(size_t k=0;k<fix->U.charts;k++){
        size_t c=fix->U.chart[k];double a=s->run->charts[c].area3d;
        if(fix->removed[k])moment+=a*a;
        else if(fix->label[k]<s->run->n_charts)area[fix->label[k]]+=a;
        else{moment=-1;goto done;}
    }
    for(size_t c=0;c<s->run->n_charts;c++)moment+=area[c]*area[c];
done:
    Arena_restore(scratch,mark);return moment;
}

static int hbs_check(const AhbState *s,const size_t *chart,size_t n,const AsmWindingChartSpan *span,Arena_T scratch)
{
    Arena_Mark mark=Arena_save(scratch);size_t *local=ARENA_ALLOC(scratch,s->run->n_charts*sizeof *local);
    for(size_t c=0;c<s->run->n_charts;c++)local[c]=SIZE_MAX;
    AhbLocal field={0};AhbMeasure measure={0};AsmWindingVerdict layers={0};size_t root=s->owner[chart[0]];
    int bad=ahb_local_build(scratch,s,chart,n,SIZE_MAX,NULL,NULL,local,1,0,&field) ||
        ahb_measure(scratch,&field,&measure) || !measure.complete || measure.edges || measure.forced || measure.released ||
        AsmWinding_union_chart_barrier(s->winding,s->run,scratch,chart,n,s->owner,root,root,
            s->rel_first,s->rel_list,span,&layers) || layers.fused || layers.unreached;
    ahb_local_clear(&field,local);Arena_restore(scratch,mark);return bad?-1:0;
}

/* A retained cover is not one union: separated material remains separate.
 * Certify each proposed output before committing anything. This permits a
 * rigid cover to retain a genuine other layer as a separate piece, but never
 * to place that layer inside its joined parent. Every output is checked again
 * with its full geometry and actual committed ownership in hbs_outputs. */
static int hbs_proposed_layers(const AhbState *s,const AhbFix *fix,
                               const AsmWindingChartSpan *span,Arena_T scratch)
{
    Arena_Mark mark=Arena_save(scratch);size_t nc=s->run->n_charts,n=fix->U.charts;int bad=1;
    if(!s->winding || !span || !n || !fix->removed || !fix->label)goto done;
    size_t *head=ARENA_ALLOC(scratch,nc*sizeof *head),*next=ARENA_ALLOC(scratch,n*sizeof *next);
    size_t *owner=ARENA_ALLOC(scratch,nc*sizeof *owner),*members=ARENA_ALLOC(scratch,n*sizeof *members);
    for(size_t c=0;c<nc;c++)head[c]=owner[c]=SIZE_MAX;
    for(size_t k=0;k<n;k++){
        size_t c=fix->U.chart[k];if(c>=nc || owner[c]!=SIZE_MAX)goto done;owner[c]=0;
        if(fix->removed[k])continue;
        size_t label=fix->label[k];if(label>=nc)goto done;next[k]=head[label];head[label]=k;
    }
    for(size_t k=0;k<n;k++)if(fix->removed[k]){
        size_t c=fix->U.chart[k];AsmWindingVerdict v={0};
        if(AsmWinding_union_chart_barrier(s->winding,s->run,scratch,&c,1,owner,0,0,
            s->rel_first,s->rel_list,span,&v) || v.fused || v.unreached)goto done;
    }
    for(size_t label=0;label<nc;label++)if(head[label]!=SIZE_MAX){
        size_t count=0;for(size_t k=head[label];k!=SIZE_MAX;k=next[k])members[count++]=fix->U.chart[k];
        AsmWindingVerdict v={0};
        if(AsmWinding_union_chart_barrier(s->winding,s->run,scratch,members,count,owner,0,0,
            s->rel_first,s->rel_list,span,&v) || v.fused || v.unreached)goto done;
    }
    bad=0;
done:
    Arena_restore(scratch,mark);return bad?-1:0;
}

/* Check a disjoint, complete cover of the original union, in each output's
 * own UV frame. Separate charts are retained material, not absent faces.
 * Ownership and linked membership must agree in both directions. */
static int hbs_outputs(const AhbState *s,const size_t *chart,size_t n,
                       const AsmWindingChartSpan *span,size_t first,size_t end,
                       double before,double *moment,Arena_T scratch)
{
    Arena_Mark mark=Arena_save(scratch);int bad=1;
    uint8_t *selected=ARENA_CALLOC(scratch,s->run->n_charts,1);
    uint8_t *seen=ARENA_CALLOC(scratch,s->run->n_charts,1);
    size_t *members=ARENA_ALLOC(scratch,(n?n:1)*sizeof *members),count=0;
    double area_before=0,area_after=0;*moment=0;
    if(first>=end || end>s->nodes)goto done;
    for(size_t k=0;k<n;k++){
        size_t c=chart[k];
        if(c>=s->run->n_charts || selected[c] || s->owner[c]<first || s->owner[c]>=end)goto done;
        selected[c]=1;area_before+=s->run->charts[c].area3d;
    }
    for(size_t root=first;root<end;root++){
        if(!ahb_active(s,root) || !s->node[root].charts || s->node[root].charts>n)goto done;
        size_t c=s->node[root].head;double area=0;
        for(size_t k=0;k<s->node[root].charts;k++){
            if(c>=s->run->n_charts || !selected[c] || seen[c] || s->owner[c]!=root)goto done;
            seen[c]=1;members[k]=c;count++;area+=s->run->charts[c].area3d;
            if(k+1==s->node[root].charts && c!=s->node[root].tail)goto done;
            c=s->next[c];
        }
        if(c!=SIZE_MAX || fabs(area-s->node[root].area)>1e-10*fmax(1,area) ||
           hbs_check(s,members,s->node[root].charts,span,scratch))goto done;
        area_after+=area;*moment+=area*area;
    }
    if(count!=n || fabs(area_after-area_before)>1e-10*fmax(1,area_before) ||
       !hbs_connectivity_gain(before,*moment))goto done;
    bad=0;
done:
    Arena_restore(scratch,mark);return bad?-1:0;
}

static int hbs_attempt(AhbState *s,size_t a,size_t b,const AsmWindingChartSpan *span,
                       int correction,double seconds,int threads,HbsRow *row)
{
    memset(row,0,sizeof *row);row->a=a;row->b=b;row->parent=SIZE_MAX;row->status=2;row->reason="layer_barrier_refused";
    if(!s->winding || !span || a==b || !ahb_active(s,a) || !ahb_active(s,b) || ahb_surface_enabled())return -1;
    Arena_T arena=Arena_new(),scratch=Arena_new();AhbUnion u={0};AhbPlan p={0};AhbFix fix={0};
    int rc=-1,single=correction==9,retained=correction>=3 && !single,partition=correction==7 || correction==8;
    double started=ves_clock_sec(),deadline=started+seconds;
    if(!(seconds>0)){row->reason="budget_interrupted";rc=0;goto done;}
    row->area_a=s->node[a].area;row->area_b=s->node[b].area;
    row->moment_before=row->area_a*row->area_a+row->area_b*row->area_b;
    row->covered_before=(row->area_a>=40000?row->area_a:0)+(row->area_b>=40000?row->area_b:0);
    if(ahb_union(arena,s,a,b,&u))goto done;row->charts=u.charts;
    size_t *owner=ARENA_ALLOC(arena,s->run->n_charts*sizeof *owner);
    for(size_t c=0;c<s->run->n_charts;c++)owner[c]=SIZE_MAX;
    for(size_t k=0;k<u.charts;k++)owner[u.chart[k]]=a;
    if(AsmWinding_union_chart_barrier(s->winding,s->run,scratch,u.chart,u.charts,owner,a,a,
        s->rel_first,s->rel_list,span,&row->layers))goto done;
    int layer_conflict=row->layers.fused || row->layers.unreached;
    if(layer_conflict && !partition){rc=0;goto done;}
    /* The complete layer check above replaces only the old frame-dependent
     * layer predicate. All fine-mesh metric, seam and material-contact tests
     * remain in the normal survey. Its status-0 path never invokes a solver. */
    int unfold=correction==2 || (correction>=3 && row->layers.cancelled_folds>0);
    /* The survey's join-phase overlap cap is an expense heuristic. In the
     * single-output mode, let it retain the complete verdict for SLIM; the
     * source-layer preflight above and the no-remnant commit gate below are
     * authoritative. The survey never publishes or removes source charts. */
    AhbState view=*s;view.winding=NULL;view.cheap_only=!correction;view.no_eject=!single && !(unfold || partition);
    if(correction && !view.budget_level)view.budget_level=1;
    AhbWork work=ahb_work(arena,s->run->n_charts);p.x=a;p.y=b;
    ahb_survey(&view,&p,&work,deadline,threads,s->waves);p.origin=p.anchor;
    view.no_eject=single || correction<5;row->rigid_only_screen=p.rigid_only;
    /* An explicitly budgeted close-up may need the full original component
     * solve. Do not silently truncate it to the bulk campaign's restoration
     * cap; its shared deadline and measured stall checks still apply. */
    if(single)view.restoration_seconds=seconds;
    /* Stacked UV is an efficiency heuristic, not a source-layer proof. The
     * explicit unfold trial may try SLIM after the source-layer preflight,
     * including a separated chart whose original fold partner is elsewhere.
     * Every final piece still has to pass the complete geometry checks. */
    if(unfold){row->contact_shortcut_bypassed=1;p.rigid_only=0;}
    if(correction==4 || correction==6 || correction==7)p.rigid_only=1; /* Native rigid cover, without deformation. */
    /* Mode 8 spends solver work despite the UV-overlap shortcut. That shortcut
     * predicts expense, not physical layer identity. The complete proposed
     * partition and each committed output still pass the source-layer barrier
     * and all fine-face metric, seam and material-contact checks below. */
    if(correction==8){row->contact_shortcut_bypassed=1;p.rigid_only=0;}
    if(single){row->contact_shortcut_bypassed=1;p.rigid_only=0;}
    row->status=p.status;row->reason=p.reason;
    row->conflicts_before=row->conflicts_after=ahb_conflicts(&p.eval);
    if(correction && p.status==1){
#ifdef VES_ASSEMBLY_SLIM_ONLY
        ahb_fix_compute(&view,&p,&work,deadline,threads,&fix);
        row->levels=fix.out.levels;row->limited=fix.out.limited;
        row->conflicts_after=ahb_conflicts(&fix.out.best);
        row->removed=fix.out.best.removed;row->components=fix.out.best.components;
        row->parent_area=fix.out.best.parent_area;row->separated_area=fix.out.best.removed_area;
        row->reason=fix.out.best.contact_edges?"slim_contact_refused":fix.out.best.seam_edges?"slim_seam_refused":"slim_metric_refused";
        if(p.rigid_only && !row->levels)row->reason="overlap_heuristic_rigid_only";
        if(!fix.computed || !fix.out.best.complete || fix.out.best.released ||
           (!retained && (row->conflicts_after || fix.out.best.removed || fix.out.best.removed_area)) ||
           !ahb_fix_accepted(&view,&p,&fix)){rc=0;goto done;}
        if(single && !hbs_single_output(&fix)){
            row->reason="fragmented_closeup_refused";rc=0;goto done;
        }
        if(retained){
            row->moment_after=hbs_proposed_moment(s,&fix,scratch);
            if(!hbs_connectivity_gain(row->moment_before,row->moment_after)){
                row->reason="no_connectivity_gain";rc=0;goto done;
            }
        }
        if(partition){
            if(hbs_proposed_layers(s,&fix,span,scratch)){
                row->reason="resulting_piece_layer_refused";rc=0;goto done;
            }
            row->partition_layers_checked=1;
        }
#else
        row->reason="slim_build_required";rc=0;goto done;
#endif
    }else if(p.status!=0 || p.eval.released){if(p.eval.released)row->reason="released_seam_refused";rc=0;goto done;}
    else if(layer_conflict){row->reason="layer_barrier_refused";rc=0;goto done;}
    AhbPublish publish=ahb_publish_scratch(arena,s->run->n_charts);
    row->output_first=s->nodes;
    int saved_no_eject=s->no_eject;s->no_eject=view.no_eject;
    rc=ahb_commit(s,&p,p.status==1?&fix:NULL,&publish,0,&row->parent);
    s->no_eject=saved_no_eject;Arena_dispose(&publish.scratch);
    if(rc!=1 || row->parent==SIZE_MAX){rc=-1;goto done;}
    row->output_end=s->nodes;
    if(hbs_outputs(s,u.chart,u.charts,span,row->output_first,row->output_end,
                   row->moment_before,&row->moment_after,scratch)){
        fprintf(stderr,"[barrier trial] output partition failed complete geometry, ownership or connectivity check\n");rc=-1;goto done;
    }
    row->accepted=1;row->parent_area=s->node[row->parent].area;
    for(size_t root=row->output_first;root<row->output_end;root++)
        if(s->node[root].area>=40000)row->covered_after+=s->node[root].area;
    row->reason=row->removed?"retained_remnants_full_geometry_and_normal_barrier":
        p.status==1?"slim_full_geometry_and_normal_barrier":"rigid_full_geometry_and_normal_barrier";
done:
    row->seconds=ves_clock_sec()-started;ahb_fix_free(&fix);ahb_verdict_free(&p.verdict);
    Arena_dispose(&scratch);Arena_dispose(&arena);return rc;
}

static int hbs_try(AhbState *s,size_t a,size_t b,const AsmWindingChartSpan *span,HbsRow *row)
{
    return hbs_attempt(s,a,b,span,0,120,1,row);
}

#include "asm_repair_reference_hypothesis.inc"

/* Reuse the native exact-readback exporter with the selected run's own ids.
 * The separate charts.csv maps those local ids back to the immutable input.
 * Only accepted unions are exported; failed trials retain small receipts. */
static int hbs_export(const AhbState *s,size_t root,const char *output)
{
    Arena_T arena=Arena_new();AhbLocal local={0};int rc=-1;char path[2048];size_t nc=s->run->n_charts;
    size_t *chart=ARENA_ALLOC(arena,nc*sizeof *chart),*map=ARENA_ALLOC(arena,nc*sizeof *map);
    uint8_t *seen=ARENA_ALLOC(arena,nc);
    for(size_t c=0;c<nc;c++)map[c]=SIZE_MAX;
    if(!ahb_active(s,root) || hbw_members(s,root,chart,seen) ||
       ahb_local_build(arena,s,chart,s->node[root].charts,SIZE_MAX,NULL,NULL,map,1,1,&local))goto done;
    AhbLocal view=local;
    view.global=ARENA_ALLOC(arena,local.charts*sizeof *view.global);
    view.relation=ARENA_ALLOC(arena,(local.run.n_rels?local.run.n_rels:1)*sizeof *view.relation);
    for(size_t c=0;c<local.charts;c++)view.global[c]=c;
    AsmRun source=local.run;source.cube_size=s->run->cube_size;source.layer_d_global=s->run->layer_d_global;
    /* Preserve the actual original cube provenance, bounded to this subset. */
    if(s->run->n_cubes){
        size_t *cubes=ARENA_ALLOC(arena,s->run->n_cubes*sizeof *cubes);
        for(size_t i=0;i<s->run->n_cubes;i++)cubes[i]=SIZE_MAX;
        source.pile=ARENA_ALLOC(arena,local.charts*sizeof *source.pile);source.n_cubes=0;
        for(size_t c=0;c<local.charts;c++){
            int32_t cube=source.charts[c].cube;if(cube<0 || (size_t)cube>=s->run->n_cubes)goto done;
            if(cubes[cube]==SIZE_MAX){cubes[cube]=source.n_cubes;source.pile[source.n_cubes++]=s->run->pile[cube];}
            source.charts[c].cube=(int32_t)cubes[cube];
        }
    }
    /* Keep optional as well as required selected relations. Compact their
     * correspondence arrays so a small export cannot copy the entire scroll. */
    size_t *relations=ARENA_ALLOC(arena,(s->run->n_rels?s->run->n_rels:1)*sizeof *relations),nr=0,nw=0;
    for(size_t r=0;r<s->run->n_rels;r++){
        const AsmRelation *p=s->run->rels+r;relations[r]=SIZE_MAX;
        if(p->a<0 || p->b<0 || (size_t)p->a>=nc || (size_t)p->b>=nc || map[p->a]==SIZE_MAX || map[p->b]==SIZE_MAX)continue;
        if(p->corr_count<0 || (p->corr_count && (p->corr_first<0 || (size_t)p->corr_first>s->run->n_corr ||
           (size_t)p->corr_count>s->run->n_corr-(size_t)p->corr_first)) || !apr_bytes_add(&nw,(size_t)p->corr_count,1))goto done;
        relations[r]=nr++;
    }
    if(nw>INT32_MAX)goto done;
    source.rels=ARENA_ALLOC(arena,(nr?nr:1)*sizeof *source.rels);source.n_rels=source.cap_rels=nr;
    source.corr=ARENA_ALLOC(arena,(nw?nw:1)*sizeof *source.corr);source.n_corr=source.cap_corr=nw;nw=0;
    for(size_t r=0;r<s->run->n_rels;r++)if(relations[r]!=SIZE_MAX){
        AsmRelation rel=s->run->rels[r];rel.a=(int32_t)map[rel.a];rel.b=(int32_t)map[rel.b];
        if(rel.corr_count){memcpy(source.corr+nw,s->run->corr+rel.corr_first,(size_t)rel.corr_count*sizeof *source.corr);rel.corr_first=(int32_t)nw;nw+=(size_t)rel.corr_count;}
        else rel.corr_first=-1;
        source.rels[relations[r]]=rel;
    }
    for(size_t r=0;r<local.run.n_rels;r++){
        view.relation[r]=relations[local.relation[r]];if(view.relation[r]==SIZE_MAX)goto done;
    }
    if(snprintf(path,sizeof path,"%s/root_%zu",output,root)>=(int)sizeof path)goto done;
    rc=ahb_pair_field_write(&source,&view,chart,path);
done:
    ahb_local_clear(&local,map);Arena_dispose(&arena);return rc;
}

/* Select two original pieces into a diagnostic packet without transforming
 * either field. Only copied ownership/link metadata is combined. This supplies
 * a genuine before checkpoint for the separate preservation evaluator. */
static int hbs_export_inputs(const AhbState *s,size_t a,size_t b,const char *output,size_t *tag)
{
    if(a==b || !ahb_active(s,a) || !ahb_active(s,b))return -1;
    Arena_T arena=Arena_new();AhbUnion u={0};AhbState view=*s;int rc=-1;size_t nc=s->run->n_charts,root=s->nodes;
    if(root==SIZE_MAX || root+1>SIZE_MAX/sizeof *view.node || ahb_union(arena,s,a,b,&u) || !u.charts)goto done;
    view.node=ARENA_ALLOC(arena,(root+1)*sizeof *view.node);memcpy(view.node,s->node,root*sizeof *view.node);
    view.owner=ARENA_ALLOC(arena,nc*sizeof *view.owner);memcpy(view.owner,s->owner,nc*sizeof *view.owner);
    view.next=ARENA_ALLOC(arena,nc*sizeof *view.next);memcpy(view.next,s->next,nc*sizeof *view.next);
    qsort(u.chart,u.charts,sizeof *u.chart,ahb_index_order);
    AhbNode *node=view.node+root;memset(node,0,sizeof *node);
    node->child[0]=a;node->child[1]=b;node->parent=SIZE_MAX;node->head=u.chart[0];node->tail=u.chart[u.charts-1];node->charts=u.charts;
    for(size_t k=0;k<u.charts;k++){
        size_t c=u.chart[k];view.owner[c]=root;view.next[c]=k+1<u.charts?u.chart[k+1]:SIZE_MAX;
        node->faces+=s->run->charts[c].nf;node->area+=s->run->charts[c].area3d;
    }
    view.nodes=root+1;view.roots=s->roots-1;
    rc=hbs_export(&view,root,output);if(!rc && tag)*tag=root;
done:
    Arena_dispose(&arena);return rc;
}

int AsmRepair_reference_before_export_case(const char *dir,const char *chain,size_t a,size_t b,const char *output)
{
    Arena_T arena=Arena_new(),aux=Arena_new();AsmRun run={0};AhbState state={0};HbmResume resume={0};HbrReader reader={0};
    char parent[65],path[2048];size_t tag=SIZE_MAX;int rc=-1;
    if(hbr_restore(dir,chain,arena,aux,&run,&state,&resume,&reader,parent) ||
       hbr_cache_init(&reader,256*1048576) || hbs_export_inputs(&state,a,b,output,&tag) || reader.failed)goto done;
    if(snprintf(path,sizeof path,"%s/before_export.json",output)>=(int)sizeof path)goto done;
    FILE *fp=fopen(path,"wb");if(!fp)goto done;
    int okay=fprintf(fp,"{\"source_checkpoint_sha256\":\"%s\",\"original_roots\":[%zu,%zu],\"export_tag\":%zu,"
        "\"original_geometry_and_uv\":true,\"state_unchanged\":true,\"published\":false,"
        "\"scope\":\"Two original private frames listed in one diagnostic packet; no fit, deformation or assembly commit.\"}\n",parent,a,b,tag)>0;
    if(fclose(fp))okay=0;if(okay)rc=0;
done:
    hbr_cache_dispose(&reader);Arena_dispose(&aux);Arena_dispose(&arena);return rc;
}

static int hbs_source_normals(Arena_T arena,AhbState *state,HbrReader *reader,const uint8_t *selected,
                              AsmWinding *measured,AsmWindingChartSpan **spans)
{
    const AsmRun *run=state->run;AsmRun support=*run;AsmWindingStats stats={0};
    support.rels=ARENA_ALLOC(arena,(run->n_rels?run->n_rels:1)*sizeof *support.rels);
    memcpy(support.rels,run->rels,run->n_rels*sizeof *support.rels);
    for(size_t r=0;r<run->n_rels;r++){
        AsmRelation *rel=support.rels+r;
        if(rel->a<0 || rel->b<0 || (size_t)rel->a>=run->n_charts || (size_t)rel->b>=run->n_charts ||
           !selected[rel->a] || !selected[rel->b])rel->corr_count=0;
    }
    if(hbr_cache_init(reader,256*1048576) ||
       AsmWinding_remeasure_crosses(arena,&support,state->winding,hbr_read_chart,reader,measured,&stats) ||
       AsmWinding_measure_chart_spans(arena,run,measured,selected,hbr_read_chart,reader,spans))return -1;
    return 0;
}

typedef struct HbsPair {
    size_t a,b,source_a,source_b,order;
    double support;
} HbsPair;

static int hbs_pair_order(const void *left,const void *right)
{
    const HbsPair *a=left,*b=right;
    if(a->a!=b->a)return a->a<b->a?-1:1;
    return a->b<b->b?-1:a->b>b->b;
}

static int hbs_edge_order(const void *left,const void *right)
{
    const HbsPair *a=left,*b=right;
    if(a->order!=b->order)return a->order<b->order?-1:1;
    if(a->support!=b->support)return a->support>b->support?-1:1;
    if(a->source_a!=b->source_a)return a->source_a<b->source_a?-1:1;
    return a->source_b<b->source_b?-1:a->source_b>b->source_b;
}

/* A retained partition can retire a node's head into a tiny remnant. Future
 * requests must follow every actual source interface, not that arbitrary head.
 * Save endpoints before ownership changes, then resolve their owners at use. */
static int hbs_source_pairs(Arena_T arena,const AhbState *s,HbsPair *input,size_t count,
                            HbsPair **out,size_t *n)
{
    qsort(input,count,sizeof *input,hbs_pair_order);
    for(size_t k=1;k<count;k++)if(!hbs_pair_order(input+k-1,input+k))return -1;
    HbsPair *edges=ARENA_ALLOC(arena,(s->run->n_rels?s->run->n_rels:1)*sizeof *edges);size_t used=0;
    for(size_t r=0;r<s->run->n_rels;r++){
        const AsmRelation *rel=s->run->rels+r;
        if(rel->corr_count<=0 || rel->a<0 || rel->b<0 ||
           (size_t)rel->a>=s->run->n_charts || (size_t)rel->b>=s->run->n_charts)continue;
        size_t ca=(size_t)rel->a,cb=(size_t)rel->b,a=s->owner[ca],b=s->owner[cb];
        if(a==SIZE_MAX || b==SIZE_MAX || a==b)continue;
        if(a>b){size_t t=a;a=b;b=t;t=ca;ca=cb;cb=t;}
        HbsPair key={0};key.a=a;key.b=b;
        const HbsPair *match=bsearch(&key,input,count,sizeof *input,hbs_pair_order);
        if(!match)continue;
        edges[used++]=(HbsPair){a,b,ca,cb,match->order,isfinite(rel->seam_len)?rel->seam_len:0};
    }
    if(!used)return -1;
    qsort(edges,used,sizeof *edges,hbs_edge_order);*out=edges;*n=used;return 0;
}

typedef struct HbsTried {size_t a,b;int used;} HbsTried;

static int hbs_seen_pair(HbsTried *table,size_t capacity,size_t a,size_t b)
{
    if(a>b){size_t t=a;a=b;b=t;}
    size_t at=(size_t)((uint64_t)a*UINT64_C(11400714819323198485)^
                       (uint64_t)b*UINT64_C(14029467366897019727))&(capacity-1);
    while(table[at].used){
        if(table[at].a==a && table[at].b==b)return 1;
        at=(at+1)&(capacity-1);
    }
    table[at]=(HbsTried){a,b,1};return 0;
}

static int hbs_case(const char *dir,const char *chain,const char *pairs,const char *output,
                    int correction,double seconds,int threads,int export_geometry,int source_edges)
{
    Arena_T arena=Arena_new(),aux=Arena_new(),scratch=Arena_new();AsmRun run={0};AhbState state={0};
    HbmResume resume={0};HbrReader reader={0};char parent[65],report[2048],temp[2048],delta[2048],path[2048];
    FILE *in=NULL,*fp=NULL;int rc=-1;size_t count=0,accepted=0;double started=ves_clock_sec();
    if(!(seconds>0) || !isfinite(seconds) || threads<1)return -1;
#ifndef VES_ASSEMBLY_SLIM_ONLY
    if(correction){fprintf(stderr,"[barrier recovery] SLIM-only build required\n");goto done;}
#endif
    if(hbr_restore(dir,chain,arena,aux,&run,&state,&resume,&reader,parent) || !state.winding || ahb_surface_enabled())goto done;
    if(snprintf(report,sizeof report,"%s/%s-recovery.json",output,correction==10?"hypothesis":correction==9?"join":correction==8?"partition-slim":correction==7?"partition-cover":correction==6?"cover-native":correction==5?"retained-native":correction==4?"cover":correction==3?"retained":correction==2?"unfold":correction?"slim":"rigid")>=(int)sizeof report ||
       snprintf(temp,sizeof temp,"%s.tmp",report)>=(int)sizeof temp ||
       snprintf(delta,sizeof delta,"%s/recovery.ahbr",output)>=(int)sizeof delta)goto done;
    fp=fopen(report,"rb");if(fp){fclose(fp);fp=NULL;goto done;}
    fp=fopen(delta,"rb");if(fp){fclose(fp);fp=NULL;goto done;}
    in=fopen(pairs,"rb");if(!in)goto done;char line[256];
    while(fgets(line,sizeof line,in))if(strncmp(line,"left,right",10) && strspn(line," \t\r\n")!=strlen(line))count++;
    if(ferror(in) || !count || count>run.n_rels)goto done;rewind(in);
    HbsPair *rows=ARENA_CALLOC(arena,count,sizeof *rows);uint8_t *selected=ARENA_CALLOC(arena,run.n_charts,1);size_t used=0;
    while(fgets(line,sizeof line,in)){
        if(!strncmp(line,"left,right",10) || strspn(line," \t\r\n")==strlen(line))continue;
        unsigned long long a,b;char extra;
        if(sscanf(line,"%llu,%llu %c",&a,&b,&extra)!=2 || a>=state.nodes || b>=state.nodes || a==b || used>=count ||
           !ahb_active(&state,(size_t)a) || !ahb_active(&state,(size_t)b))goto done;
        if(source_edges && a>b){unsigned long long t=a;a=b;b=t;}
        rows[used]=(HbsPair){(size_t)a,(size_t)b,state.node[a].head,state.node[b].head,used,0};used++;
        AhbUnion u={0};if(ahb_union(scratch,&state,(size_t)a,(size_t)b,&u))goto done;
        for(size_t k=0;k<u.charts;k++)selected[u.chart[k]]=1;Arena_free(scratch);
    }
    if(used!=count || ferror(in))goto done;if(fclose(in)){in=NULL;goto done;}in=NULL;
    size_t input_pairs=count,capacity=1;HbsTried *tried=NULL;
    if(source_edges){
        if(hbs_source_pairs(arena,&state,rows,count,&rows,&count) || count>SIZE_MAX/4)goto done;
        while(capacity<2*count)capacity*=2;
        tried=ARENA_CALLOC(arena,capacity,sizeof *tried);
    }
    AsmWindingChartSpan *spans=NULL;AsmWinding measured={0};
    /* Remeasure every relation inside the selected material. A copied graph
     * with other correspondence counts disabled bounds the source reads;
     * the immutable run and its obligations are not modified. */
    if(hbs_source_normals(arena,&state,&reader,selected,&measured,&spans))goto done;
    state.winding=&measured;
    size_t roots_before=state.roots,first_created=state.nodes;int64_t root_change=0;state.batch_done=0;
    ves_ensure_parent_dir(report);fp=fopen(temp,"wb");if(!fp)goto done;
    fprintf(fp,"{\"schema\":\"reference-barrier-recovery-v2\",\"parent_sha256\":\"%s\","
        "\"solver\":\"%s\",\"source_geometry_unchanged\":true,\"retained_policy\":\"%s\",\"roots_before\":%zu,"
        "\"input_pairs\":%zu,\"tracks_source_interfaces\":%s,\"cases\":[",
        parent,correction && correction!=4 && correction!=6 && correction!=7?"SLIM-symmetric-Dirichlet":"none-rigid-only",
        correction>=9?"complete-single-component":correction>=5?"native-first-pass-larger-parent":correction>=3?"native-minor-two-percent":"complete-union",roots_before,
        input_pairs,source_edges?"true":"false");
    for(size_t k=0;k<count;k++){
        size_t oa=rows[k].a,ob=rows[k].b,a=state.owner[rows[k].source_a],b=state.owner[rows[k].source_b];HbsRow row={0};
        if(a==SIZE_MAX || b==SIZE_MAX || !ahb_active(&state,a) || !ahb_active(&state,b))goto done;
        if(a==b){row.a=a;row.b=b;row.parent=SIZE_MAX;row.reason="already_joined";row.status=2;}
        else if(source_edges && hbs_seen_pair(tried,capacity,a,b)){
            row.a=a;row.b=b;row.parent=SIZE_MAX;row.reason="unchanged_pair_already_checked";row.status=2;
        }
        else if((correction==10?hbs_hypothesis(&state,a,b,spans,seconds,threads,&row):
                 hbs_attempt(&state,a,b,spans,correction,seconds,threads,&row))<0)goto done;
        if(row.accepted){
            root_change+=(int64_t)(row.output_end-row.output_first)-2;
        }
        accepted+=(size_t)row.accepted;
        fprintf(fp,"%s{\"original_a\":%zu,\"original_b\":%zu,\"source_a\":%zu,\"source_b\":%zu,\"a\":%zu,\"b\":%zu,\"charts\":%zu,"
            "\"accepted\":%s,\"status\":%d,\"reason\":\"%s\",\"parent\":%zu,\"seconds\":%.17g,"
            "\"flag_fold_extent_review\":%s,\"conflicts_before\":%zu,\"conflicts_after\":%zu,"
            "\"levels\":%zu,\"limited\":%s,\"rigid_only_screen\":%s,\"contact_shortcut_bypassed\":%s,\"partition_layers_checked\":%s,"
            "\"retained_separate_charts\":%zu,\"components\":%zu,\"area_a\":%.17g,\"area_b\":%.17g,"
            "\"parent_area\":%.17g,\"separated_area\":%.17g,\"area_moment_before\":%.17g,\"area_moment_after\":%.17g,"
            "\"area_ge_40000_before\":%.17g,\"area_ge_40000_after\":%.17g,"
            "\"output_first\":%zu,\"output_end\":%zu,\"hypothesis_seams\":%zu,\"hypothesis_rolled_back\":%s,\"layers\":",k?",":"",oa,ob,rows[k].source_a,rows[k].source_b,row.a,row.b,row.charts,
            row.accepted?"true":"false",row.status,row.reason,row.parent,row.seconds,row.layers.cancelled_folds?"true":"false",
            row.conflicts_before,row.conflicts_after,row.levels,row.limited?"true":"false",
            row.rigid_only_screen?"true":"false",row.contact_shortcut_bypassed?"true":"false",row.partition_layers_checked?"true":"false",
            row.removed,row.components,row.area_a,row.area_b,row.parent_area,row.separated_area,
            row.moment_before,row.moment_after,row.covered_before,row.covered_after,row.output_first,row.output_end,
            row.hypothesis_seams,row.hypothesis_rolled_back?"true":"false");
        hbw_verdict(fp,&row.layers);fputc('}',fp);fflush(fp);
        fprintf(stderr,"[barrier trial] %zu/%zu: %zu + %zu: %s; conflicts %zu -> %zu; %.3f s\n",
            k+1,count,a,b,row.reason,row.conflicts_before,row.conflicts_after,row.seconds);
    }
    if(reader.failed || (int64_t)state.roots!=(int64_t)roots_before+root_change)goto done;
    char digest[65]="";
    if(accepted){
        /* Later joins retire intermediate parents. Export only the final
         * active partition; the delta retains the complete ownership history.
         * This avoids repeated full geometry dumps during multi-pair trials. */
        if(export_geometry)for(size_t root=first_created;root<state.nodes;root++)
            if(ahb_active(&state,root) && hbs_export(&state,root,output))goto done;
        double elapsed=ves_clock_sec()-started;resume.h.step_work=resume.h.step_wall=elapsed;resume.h.step_seconds=elapsed;
        resume.h.step_plans=count;resume.h.step_workers=(size_t)threads;resume.h.step_waves=0;resume.h.work_seconds[resume.h.phase]+=elapsed;
        if(hbr_delta_write(delta,&state,&reader,&resume,parent) || hbm_tail(delta,digest) ||
           hbm_step_receipt(delta,&state,&resume,elapsed,elapsed))goto done;
        /* A new branch references the complete immutable predecessor chain. */
        if(snprintf(path,sizeof path,"%s/chain.txt",output)>=(int)sizeof path)goto done;
        FILE *chain_in=fopen(chain,"rb"),*chain_out=fopen(path,"wb");int okay=chain_in && chain_out;
        if(okay){int ch;while((ch=fgetc(chain_in))!=EOF)if(fputc(ch,chain_out)==EOF){okay=0;break;}
            if(ferror(chain_in) || fprintf(chain_out,"\n%s\n",delta)<0)okay=0;}
        if(chain_in && fclose(chain_in))okay=0;if(chain_out && fclose(chain_out))okay=0;if(!okay)goto done;
    }
    fprintf(fp,"],\"accepted\":%zu,\"roots_after\":%zu,\"delta_sha256\":\"%s\",\"converged\":false,"
        "\"geometry_exported\":%s,\"final_created_roots\":[",
        accepted,state.roots,digest,export_geometry?"true":"false");
    int comma=0;
    for(size_t root=first_created;root<state.nodes;root++)if(ahb_active(&state,root)){
        fprintf(fp,"%s%zu",comma?",":"",root);comma=1;
    }
    fprintf(fp,"],"
        "\"charts_read\":%zu,\"wall_seconds\":%.17g,\"published\":false,"
        "\"scope\":\"Private recovery; every source chart retained exactly once. Each resulting piece rechecked on all source faces. Geometry export is optional; independent replay and visual review remain.\"}\n",
        reader.reads,ves_clock_sec()-started);
    rc=hbm_commit_file(fp,!ferror(fp),temp,report);fp=NULL;
done:
    if(in)fclose(in);if(fp)fclose(fp);hbr_cache_dispose(&reader);Arena_dispose(&scratch);Arena_dispose(&aux);Arena_dispose(&arena);return rc;
}

int AsmRepair_reference_rigid_case(const char *dir,const char *chain,const char *pairs,const char *output)
{
    return hbs_case(dir,chain,pairs,output,0,120,1,1,0);
}

int AsmRepair_reference_rigid_ledger_case(const char *dir,const char *chain,const char *pairs,const char *output)
{
    return hbs_case(dir,chain,pairs,output,0,120,1,0,0);
}

int AsmRepair_reference_recover_case(const char *dir,const char *chain,const char *pairs,const char *output,double seconds,int threads)
{
    return hbs_case(dir,chain,pairs,output,1,seconds,threads,1,0);
}

int AsmRepair_reference_unfold_case(const char *dir,const char *chain,const char *pairs,const char *output,double seconds,int threads)
{
    return hbs_case(dir,chain,pairs,output,2,seconds,threads,1,0);
}

int AsmRepair_reference_retained_case(const char *dir,const char *chain,const char *pairs,const char *output,double seconds,int threads,int mode)
{
    if(mode<0 || mode>4)return -1;
    return hbs_case(dir,chain,pairs,output,3+mode,seconds,threads,1,0);
}

int AsmRepair_reference_partition_edges_case(const char *dir,const char *chain,const char *pairs,const char *output,
                                             double seconds,int threads)
{
    return hbs_case(dir,chain,pairs,output,7,seconds,threads,0,1);
}

int AsmRepair_reference_partition_slim_edges_case(const char *dir,const char *chain,const char *pairs,const char *output,
                                                  double seconds,int threads)
{
    return hbs_case(dir,chain,pairs,output,8,seconds,threads,0,1);
}

int AsmRepair_reference_join_edges_case(const char *dir,const char *chain,const char *pairs,const char *output,
                                       double seconds,int threads)
{
    return hbs_case(dir,chain,pairs,output,9,seconds,threads,0,1);
}

int AsmRepair_reference_hypothesis_edges_case(const char *dir,const char *chain,const char *pairs,const char *output,
                                              double seconds,int threads)
{
    return hbs_case(dir,chain,pairs,output,10,seconds,threads,0,1);
}

/* Independently reopen a saved branch, reconstruct the selected roots from
 * its ownership ledger and recompute its certificate from original sources.
 * The field digest matches AsmAudit's exact native XYZ/UV/face digest, so the
 * replay can be compared directly with an earlier native export. */
static int hbs_normal_check(const char *dir,const char *chain,const char *roots,const char *output,const char *export_dir)
{
    Arena_T arena=Arena_new(),aux=Arena_new(),scratch=Arena_new(),eval=Arena_new();
    AsmRun run={0};AhbState state={0};HbmResume resume={0};HbrReader reader={0};
    AsmWinding measured={0};AsmWindingChartSpan *span=NULL;char parent[65],temp[2048],line[128];
    FILE *in=NULL,*fp=NULL;int rc=-1;size_t count=0,violations=0;double started=ves_clock_sec();
    if(hbr_restore(dir,chain,arena,aux,&run,&state,&resume,&reader,parent) || !state.winding ||
       snprintf(temp,sizeof temp,"%s.tmp",output)>=(int)sizeof temp)goto done;
    fp=fopen(output,"rb");if(fp){fclose(fp);fp=NULL;goto done;}
    in=fopen(roots,"rb");if(!in)goto done;
    uint8_t *selected=ARENA_CALLOC(arena,run.n_charts,1),*seen=ARENA_CALLOC(arena,state.nodes,1);
    size_t *root=ARENA_ALLOC(arena,state.nodes*sizeof *root),*chart=ARENA_ALLOC(arena,run.n_charts*sizeof *chart);
    size_t *local=ARENA_ALLOC(arena,run.n_charts*sizeof *local);
    for(size_t c=0;c<run.n_charts;c++)local[c]=SIZE_MAX;
    while(fgets(line,sizeof line,in)){
        if(!strcmp(line,"root\n") || !strcmp(line,"root\r\n") || strspn(line," \t\r\n")==strlen(line))continue;
        unsigned long long id;char extra;
        if(sscanf(line,"%llu %c",&id,&extra)!=1 || id>=state.nodes || !ahb_active(&state,(size_t)id) || seen[id])goto done;
        seen[id]=1;root[count++]=(size_t)id;size_t n=ahb_node_charts(&state,(size_t)id,chart);
        if(n!=state.node[id].charts)goto done;
        for(size_t k=0;k<n;k++)selected[chart[k]]=1;
    }
    if(ferror(in) || !count)goto done;if(fclose(in)){in=NULL;goto done;}in=NULL;
    if(hbs_source_normals(arena,&state,&reader,selected,&measured,&span))goto done;
    const AsmWinding *cached=state.winding;state.winding=&measured;
    ves_ensure_parent_dir(output);fp=fopen(temp,"wb");if(!fp)goto done;
    fprintf(fp,"{\"schema\":\"reference-source-normal-check-v1\",\"checkpoint_sha256\":\"%s\","
        "\"scope\":\"selected complete roots after independent replay; other roots unchanged and not checked here\",\"roots\":[",parent);
    for(size_t i=0;i<count;i++){
        size_t id=root[i],n=ahb_node_charts(&state,id,chart);qsort(chart,n,sizeof *chart,ahb_index_order);
        AhbLocal field={0};AhbMeasure measure={0};AsmWindingVerdict old={0},layers={0};
        if(ahb_local_build(scratch,&state,chart,n,SIZE_MAX,NULL,NULL,local,1,1,&field) ||
           ahb_measure(eval,&field,&measure) ||
           AsmWinding_union(cached,&run,eval,chart,n,state.owner,id,id,state.rel_first,state.rel_list,&old) ||
           AsmWinding_union_chart_barrier(&measured,&run,eval,chart,n,state.owner,id,id,state.rel_first,state.rel_list,span,&layers))goto done;
        int passed=measure.complete && !measure.edges && !measure.forced && !measure.released && !layers.fused && !layers.unreached;
        violations+=(size_t)!passed;AsmField *f=field.field;VesSha256 sha;char digest[65];
        uint64_t dimensions[2]={(uint64_t)f->nv,(uint64_t)f->nf};VesSha256_init(&sha);VesSha256_update(&sha,dimensions,sizeof dimensions);
        if(f->nv){VesSha256_update(&sha,f->xyz,3*f->nv*sizeof(float));VesSha256_update(&sha,f->uv,2*f->nv*sizeof(double));}
        if(f->nf){VesSha256_update(&sha,f->faces,3*f->nf*sizeof(int32_t));VesSha256_update(&sha,f->face_chart,f->nf*sizeof(int32_t));}
        VesSha256_hex(&sha,digest);
        fprintf(fp,"%s{\"root\":%zu,\"charts\":%zu,\"faces\":%zu,\"area\":%.17g,\"passed\":%s,"
            "\"physical_complete\":%s,\"physical_edges\":%zu,\"forced\":%zu,\"released\":%zu,"
            "\"field_sha256\":\"%s\",\"cached_layers\":",i?",":"",id,n,f->nf,state.node[id].area,
            passed?"true":"false",measure.complete?"true":"false",measure.edges,measure.forced,measure.released,digest);
        hbw_verdict(fp,&old);fputs(",\"remeasured_layers\":",fp);hbw_verdict(fp,&layers);fputc('}',fp);
        if(passed && export_dir && hbs_export(&state,id,export_dir))goto done;
        fprintf(stderr,"[source-normal replay] root %zu: %zu charts, %zu original faces, %s\n",id,n,f->nf,passed?"passed":"refused");
        ahb_local_clear(&field,local);Arena_free(eval);Arena_free(scratch);
    }
    if(reader.failed)goto done;
    fprintf(fp,"],\"passed\":%s,\"violations\":%zu,\"charts_read\":%zu,\"wall_seconds\":%.17g}\n",
        violations?"false":"true",violations,reader.reads,ves_clock_sec()-started);
    rc=hbm_commit_file(fp,!ferror(fp),temp,output);fp=NULL;if(!rc && violations)rc=-1;
done:
    if(in)fclose(in);if(fp)fclose(fp);hbr_cache_dispose(&reader);
    Arena_dispose(&eval);Arena_dispose(&scratch);Arena_dispose(&aux);Arena_dispose(&arena);return rc;
}

int AsmRepair_reference_normal_check_case(const char *dir,const char *chain,const char *roots,const char *output)
{
    return hbs_normal_check(dir,chain,roots,output,NULL);
}

int AsmRepair_reference_normal_export_case(const char *dir,const char *chain,const char *roots,const char *output)
{
    char report[2048];if(snprintf(report,sizeof report,"%s/normal-check.json",output)>=(int)sizeof report)return -1;
    return hbs_normal_check(dir,chain,roots,report,output);
}
