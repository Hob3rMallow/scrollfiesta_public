typedef struct HbfTestReader {HbfPlan *plan;size_t fail;} HbfTestReader;
static int hbf_test_reader(void *context,size_t c,Arena_T arena,AsmChart *out)
{HbfTestReader *r=context;return c==r->fail?-1:hbf_chart(r->plan,c,arena,out);}

/* finished: the chain's join phase converged (the reference reducer test);
 * otherwise (a bare leaf base) every finishing command needs allow_partial,
 * and is first shown to refuse without it. */
static int hba_test(const char *dir)
{
    Arena_T arena=Arena_new(),scratch=Arena_new();AsmRun original={0},run={0};original.arena=arena;
    AhbState state={0};HbmResume resume={0};HbrReader reader={0};
    char source[2048],pack[2048],out[2048],chain[2048],parent[65],invalid[2048],badpack[2048];int rc=-1;
#define HBA_CHECK(ok,what) do{if(!(ok)){fprintf(stderr,"  served adoption FAIL: %s (line %d)\n",what,__LINE__);goto done;}}while(0)
    hbm_path(source,dir,"proposal.asr");hbm_path(pack,dir,"region_pack.csv");hbm_path(out,dir,"adopted_served");
    HBA_CHECK(!AsmStore_read_run(source,&original) && !original.repair_resume_size,"final proposal has no pre-join resume");
    HBA_CHECK(!AsmRepair_reference_adopt_case(source,pack,out),"adopt exact final packed ownership");
    hbm_path(chain,out,"empty-chain.txt");
    HBA_CHECK(!hbr_restore(out,chain,arena,scratch,&run,&state,&resume,&reader,parent),"adopted ownership restores");
    HBA_CHECK(run.n_charts==original.n_charts,"all original chart records remain");
    size_t *group=ARENA_ALLOC(arena,run.n_charts*sizeof *group);
    HBA_CHECK(!hba_pack_groups(&state,pack,group),"packed ownership covers exactly registered charts");
    for(size_t c=0;c<run.n_charts;c++){
        AsmChart ch;const AsmChart *old=original.charts+c;
        HBA_CHECK(!ahb_read_current(scratch,&state,c,&ch),"original geometry reads");
        HBA_CHECK(ch.nv==old->nv && ch.nf==old->nf && ch.flags==old->flags &&
            !memcmp(ch.xyz,old->xyz,3*ch.nv*sizeof(float)) && !memcmp(ch.faces,old->faces,3*ch.nf*sizeof(int32_t)),"world geometry is exact");
        HBA_CHECK((state.owner[c]!=SIZE_MAX)==(AsmChart_registered(old)!=0),"selection is unchanged");
        if(old->placed_uv)HBA_CHECK(ch.placed_uv && !memcmp(ch.placed_uv,old->placed_uv,2*ch.nv*sizeof(double)),"placed UV is exact");
        for(size_t b=0;b<c;b++)if(group[c]!=SIZE_MAX && group[b]!=SIZE_MAX)
            HBA_CHECK((group[c]==group[b])==(state.owner[c]==state.owner[b]),"final groups neither split nor combined");
        Arena_free(scratch);
    }
    HBA_CHECK(AsmRepair_reference_adopt_case(source,pack,out)!=0,"immutable adopted baseline cannot be overwritten");
    hbm_path(badpack,dir,"incomplete_pack.csv");FILE *in=fopen(pack,"rb"),*bad=fopen(badpack,"wb");
    HBA_CHECK(in && bad,"missing row fixture");char line[4096];
    HBA_CHECK(fgets(line,sizeof line,in) && fputs(line,bad)>=0 && fgets(line,sizeof line,in),"omit first selected chart");
    while(fgets(line,sizeof line,in))fputs(line,bad);
    int error=ferror(in)||ferror(bad);if(fclose(in))error=1;if(fclose(bad))error=1;
    HBA_CHECK(!error,"finish missing row fixture");hbm_path(invalid,dir,"adopted_incomplete");
    HBA_CHECK(AsmRepair_reference_adopt_case(source,badpack,invalid)!=0,"missing served chart rejected");rc=0;
done:
    fprintf(stderr,"  final served proposal adoption: exact geometry, UV, groups and selection: %s\n",rc?"FAIL":"passed");
    Arena_dispose(&scratch);Arena_dispose(&arena);return rc;
#undef HBA_CHECK
}

static int hbf_test(const char *dir,const char *chain,AhbState *dense,int finished)
{
    int allow=!finished;
    Arena_T arena=Arena_new(),aux=Arena_new(),scratch=Arena_new();AsmRun run={0};AhbState state={0};
    HbmResume resume={0};HbrReader reader={0};HbfPlan p={0};AhbFinish finish={0};int rc=-1;
    char parent[65],reference[2048],control[2048],output[2048],path[2048],a[65],b[65];
#define HBF_CHECK(ok,what) do{if(!(ok)){fprintf(stderr,"  reference finish FAIL: %s (line %d)\n",what,__LINE__);goto done;}}while(0)
    HBF_CHECK(!hbr_restore(dir,chain,arena,aux,&run,&state,&resume,&reader,parent),"restore metadata state");
    hbf_init(arena,&state,&p);
    AsmSeamMeasure *old=ARENA_ALLOC(scratch,(run.n_rels?run.n_rels:1)*sizeof *old),*next=ARENA_ALLOC(scratch,(run.n_rels?run.n_rels:1)*sizeof *next);
    HBF_CHECK(!AsmField_measure_source_seams(dense->run,old) &&
        !AsmField_measure_source_seams_reader(&p.run,p.present,hbf_chart,&p,next) && !memcmp(old,next,run.n_rels*sizeof *old),
        "bounded seam certificate equals independent dense field byte for byte");
    uint8_t *mask=ARENA_CALLOC(scratch,run.n_rels?run.n_rels:1,1);
    for(size_t i=0;i<run.n_rels;i++)mask[i]=(uint8_t)(i%2);
    HBF_CHECK(!AsmField_measure_source_seams_subset(&p.run,p.present,mask,hbf_chart,&p,next),"bounded subset measurement");
    AsmSeamMeasure zero={0};
    for(size_t i=0;i<run.n_rels;i++)HBF_CHECK(!memcmp(next+i,mask[i]?old+i:&zero,sizeof zero),"subset retains exact requested certificates");
    HbfTestReader fault={&p,SIZE_MAX};for(size_t c=0;c<run.n_charts;c++)if(p.present[c]){fault.fail=c;break;}
    HBF_CHECK(fault.fail!=SIZE_MAX && AsmField_measure_source_seams_reader(&p.run,p.present,hbf_test_reader,&fault,next)!=0,
        "geometry reader failure is not a missing seam");
    Arena_free(scratch);
    hbm_path(reference,dir,"reference_finish");hbm_path(control,dir,"dense_finish");ves_mkdir(control);
    HBF_CHECK(!ahb_finish(dense,control,ves_clock_sec(),resume.base_rels,0,.0001,1,&finish),"independent dense finalizer");
    HBF_CHECK(!hba_test(control),"final served proposal adoption");
    if(!finished){
        HBF_CHECK(AsmRepair_reference_finish_case(dir,chain,reference,.0001,0)==ASM_REPAIR_FINISH_REFUSED,
            "unfinished chain refused by the reference finisher");
        hbm_path(path,reference,"proposal.layout");FILE *none=fopen(path,"rb");
        if(none){fclose(none);HBF_CHECK(0,"a refused finish writes no layout");}
    }
    HBF_CHECK(!AsmRepair_reference_finish_case(dir,chain,reference,.0001,allow),"bounded finalizer writes layout without geometry");
    hbm_path(path,reference,"proposal.asr");FILE *unexpected=fopen(path,"rb");if(unexpected){fclose(unexpected);HBF_CHECK(0,"no implicit full geometry export");}
    hbm_path(path,reference,"proposal.layout");
    HBF_CHECK(!hbm_tail(path,a) && !AsmRepair_reference_finish_case(dir,chain,reference,.0001,allow) && !hbm_tail(path,b) && !strcmp(a,b),
        "retry preserves exact committed layout");
    char receipt[2048];snprintf(receipt,sizeof receipt,"%s.json",path);
    {   char text[1024]={0};FILE *rf=fopen(receipt,"rb");HBF_CHECK(rf,"layout receipt");size_t got=fread(text,1,sizeof text-1,rf);fclose(rf);text[got]=0;
        HBF_CHECK(strstr(text,finished?"\"converged\":true,\"partial\":false":"\"converged\":false,\"partial\":true")!=NULL,
            "layout receipt states whether the chain converged");
    }
    HBF_CHECK(!remove(receipt) && !AsmRepair_reference_finish_case(dir,chain,reference,.0001,allow),"retry after receipt loss reuses committed layout");
    HBF_CHECK(AsmRepair_reference_finish_case(dir,chain,reference,2,allow)!=0 && !hbm_tail(path,b) && !strcmp(a,b),
        "changed selection cannot overwrite a committed layout");
    HBF_CHECK(!hbf_read(path,&state,scratch,parent,.0001,&p) && !p.run.repair_resume,"layout restores with no geometry or reducer payload");
    for(size_t c=0;c<run.n_charts;c++)HBF_CHECK(!p.run.charts[c].xyz && !p.run.charts[c].uv && !p.run.charts[c].placed_uv &&
        !p.run.charts[c].faces,"layout graph has no global vertex arrays");
    hbm_path(output,reference,"export.asr");
    if(!finished)HBF_CHECK(AsmRepair_reference_proposal_case(dir,chain,reference,output,0)==ASM_REPAIR_FINISH_REFUSED,
        "unfinished chain refused by the proposal export");
    HBF_CHECK(!AsmRepair_reference_proposal_case(dir,chain,reference,output,allow) && !hbm_tail(output,a),"stream final proposal");
    hbm_path(path,control,"proposal.asr");HBF_CHECK(!hbm_tail(path,b) && !strcmp(a,b),"entire final proposal byte-identical to dense finalizer");
    /* Compare a presentation-only handoff with independently compacting the
     * dense control; omitted charts must not trigger any geometry read. */
    char dense_index[2048],selected_path[2048],selected_control[2048];
    hbm_path(dense_index,control,"proposal.asri");hbm_path(selected_control,control,"selected.asr");
    hbm_path(selected_path,reference,"selected.asr");
    AsmRun control_graph={0},control_subset={0};control_graph.arena=control_subset.arena=arena;
    HBF_CHECK(!AsmStore_index_only(path,dense_index,&control_graph,NULL),"independently index dense presentation control");
    const AsmStoreIndex *control_source=AsmStore_open_index(arena,path,dense_index);
    uint8_t *selected_mask=ARENA_ALLOC(arena,control_graph.n_charts);
    for(size_t c=0;c<control_graph.n_charts;c++)selected_mask[c]=(uint8_t)(control_graph.charts[c].placed &&
        control_graph.charts[c].placement_state!=ASM_PLACE_NONE && !(control_graph.charts[c].flags&ASM_CHART_EXCLUDED_MASK));
    if(!finished)HBF_CHECK(AsmRepair_reference_selected_proposal_case(dir,chain,reference,selected_path,0)==ASM_REPAIR_FINISH_REFUSED,
        "unfinished chain refused by the presentation handoff");
    HBF_CHECK(control_source && !AsmStore_index_subset(control_source,&control_graph,selected_mask,&control_subset,NULL) &&
        !AsmStore_write_run(selected_control,&control_subset) &&
        !AsmRepair_reference_selected_proposal_case(dir,chain,reference,selected_path,allow) &&
        !hbm_tail(selected_control,a) && !hbm_tail(selected_path,b) && !strcmp(a,b),
        "selected presentation bytes equal compacted independent dense finalizer");
    /* Selection's reflection stays a separate operation from the composed
     * reducer pose and the pack transform. Compare its final encoded bytes. */
    for(size_t c=0;c<run.n_charts;c++){state.input_mirror[c]^=1;dense->input_mirror[c]^=1;}
    hbf_init(arena,&state,&p);
    HBF_CHECK(!hbf_select(&p,resume.base_rels,.0001) && !hbf_pack(&p),"deferred component reflection and pack");
    hbm_path(control,dir,"dense_finish_reflected");ves_mkdir(control);
    HBF_CHECK(!ahb_finish(dense,control,ves_clock_sec(),resume.base_rels,0,.0001,1,&finish),"dense reflected component control");
    HBF_CHECK(p.finish.reflected_components==finish.reflected_components,"same component handedness votes");
    char reflected[2048];hbm_path(reflected,dir,"reference_finish_reflected");ves_mkdir(reflected);hbm_path(path,reflected,"proposal.layout");
    HBF_CHECK(!hbf_write(path,&p,parent),"write reflected layout");hbm_path(output,reflected,"export.asr");
    HBF_CHECK(!AsmRepair_reference_proposal_case(dir,chain,reflected,output,allow) && !hbm_tail(output,a),"stream reflected layout");
    hbm_path(path,control,"proposal.asr");HBF_CHECK(!hbm_tail(path,b) && !strcmp(a,b),"reflected packed proposal byte-identical to dense control");
    for(size_t c=0;c<run.n_charts;c++){state.input_mirror[c]^=1;dense->input_mirror[c]^=1;}
    hbm_path(path,reference,"proposal.layout");HBF_CHECK(!hbm_test_flip(path,-65),"damage committed layout");
    int rejected=AsmRepair_reference_finish_case(dir,chain,reference,.0001,allow)!=0;
    HBF_CHECK(!hbm_test_flip(path,-65) && rejected,"corrupt layout is rejected without replacement");
    parent[0]=parent[0]=='0'?'1':'0';
    HBF_CHECK(hbf_read(path,&state,scratch,parent,.0001,&p)!=0,"layout cannot attach to a different reducer chain");
    rc=0;
done:
    Arena_dispose(&scratch);Arena_dispose(&aux);Arena_dispose(&arena);
    fprintf(stderr,"  bounded selection, packing and final layout references: %s\n",rc?"FAIL":"passed");return rc;
#undef HBF_CHECK
}

static int hbi_test(const char *parent,const char *input)
{
    Arena_T arena=Arena_new(),aux=Arena_new();AsmRun dense={0},run={0};dense.arena=arena;
    AhbState state={0};HbmResume resume={0};HbrReader reader={0};int rc=-1;
    char out[2048],chain[2048],path[2048],key[65],a[65],b[65];hbm_path(out,parent,"imported_checkpoint");
#define HBI_CHECK(ok,what) do{if(!(ok)){fprintf(stderr,"  reference import FAIL: %s (line %d)\n",what,__LINE__);goto done;}}while(0)
    HBI_CHECK(!AsmRepair_reference_import_case(input,out),"adopt existing certified checkpoint");hbm_path(chain,out,"empty-chain.txt");
    HBI_CHECK(!hbr_restore(out,chain,arena,aux,&run,&state,&resume,&reader,key) && reader.reads==0 && reader.sources.ref,
        "imported graph restores without geometry");
    for(size_t c=0;c<run.n_charts;c++)HBI_CHECK(reader.sources.ref[c].kind==0 && !reader.sources.ref[c].map_uv,
        "all geometry and placements remain in the original checkpoint");
    hbm_path(path,out,"leaf.references");HBI_CHECK(!hbm_tail(path,a) && !AsmRepair_reference_import_case(input,out) &&
        !hbm_tail(path,b) && !strcmp(a,b),"import retry preserves certified references");
    hbm_path(path,out,"export.asr");HBI_CHECK(!AsmRepair_reference_export_case(out,chain,path) && !hbm_tail(path,a) &&
        !hbm_tail(input,b) && !strcmp(a,b),"entire imported hierarchy exports byte-identically");
    size_t prior_attempts=state.attempts;
    hbm_path(path,out,"step.ahbr");HBI_CHECK(!AsmRepair_reference_step_case(out,chain,path,30,3,1,2,0),"imported state enters bounded reducer directly");
    FILE *fp=fopen(chain,"ab");HBI_CHECK(fp,"open imported chain");
    fprintf(fp,"%s\n",path);HBI_CHECK(!fclose(fp),"append first imported slice");
    {
        Arena_T replay=Arena_new(),temp=Arena_new();AsmRun saved={0};AhbState rs={0};
        HbmResume rt={0};HbrReader rr={0};int bad=hbr_restore(out,chain,replay,temp,&saved,&rs,&rt,&rr,key);
        if(!bad){
            /* Import retains any prior attempts but starts a fresh epoch.
             * This suite also imports unmerged leaves with no prior attempts. */
            bad=rt.h.stamp+prior_attempts!=rt.h.attempts;
            rt.h.attempts++;bad|=hbm_runtime_restore(&rs,&rt)==0;rt.h.attempts--;
            rt.h.roots++;bad|=hbm_runtime_restore(&rs,&rt)==0;rt.h.roots--;
            rt.h.merges++;bad|=hbm_runtime_restore(&rs,&rt)==0;rt.h.merges--;
            size_t stamp=rt.stamp_of[0];rt.stamp_of[0]=(size_t)rt.h.stamp+1;
            bad|=hbm_runtime_restore(&rs,&rt)==0;rt.stamp_of[0]=stamp;
            bad|=hbm_runtime_restore(&rs,&rt)!=0;
        }
        Arena_dispose(&temp);Arena_dispose(&replay);
        HBI_CHECK(!bad,"imported slice restores its own stamp epoch and rejects inconsistent counters");
    }
    hbm_path(path,out,"step2.ahbr");
    HBI_CHECK(!AsmRepair_reference_step_case(out,chain,path,30,3,1,2,1),"imported history continues into join phase");
    HBI_CHECK(!AsmRepair_reference_step_case(out,chain,path,30,3,1,2,1),"second imported checkpoint restores on retry");
    /* A fresh file checksum alone is insufficient: changing a chart while
     * keeping the old hierarchy payload must fail its geometry dependency. */
    HBI_CHECK(!AsmStore_read_run(input,&dense),"read stale-dependency control");dense.charts[0].flags^=ASM_CHART_MIRROR;
    hbm_path(path,parent,"stale_hierarchy.asr");HBI_CHECK(!AsmStore_write_run(path,&dense),"write checksum-valid stale hierarchy");
    char invalid[2048];hbm_path(invalid,parent,"imported_stale");
    HBI_CHECK(AsmRepair_reference_import_case(path,invalid)!=0,"stale hierarchy cannot be re-certified by import");rc=0;
done:
    Arena_dispose(&aux);Arena_dispose(&arena);fprintf(stderr,"  bounded legacy checkpoint import: %s\n",rc?"FAIL":"passed");return rc;
#undef HBI_CHECK
}
