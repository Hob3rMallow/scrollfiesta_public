/* Independent process-style loads compare every original geometry array and
 * current UV against the children, then audit and continue the complete parent. */
static int hbc_test(const char *base,const char *partition,const AhbState *original)
{
    Arena_T arena=Arena_new(),aux=Arena_new(),geometry=Arena_new(),parent_arena=Arena_new(),parent_aux=Arena_new();int rc=-1;
    char children[2048],out[2048],child[2048],chain[2048],step[2048],pose[2048],path[2048],key[65],before[65],after[65];
    size_t count=original->run->n_charts>1?2:1,roots=0,merges=0,attempts=0;FILE *list=NULL;
#define HBC_CHECK(ok,why) do{if(!(ok)){fprintf(stderr,"  child composition FAIL: %s (line %d)\n",why,__LINE__);goto done;}}while(0)
    hbm_path(children,partition,"compose-children.tsv");list=fopen(children,"wb");HBC_CHECK(list,"child list");
    for(size_t part=0;part<count;part++){
        snprintf(child,sizeof child,"%s/child%zu",partition,part);hbm_path(chain,child,"compose-chain.txt");
        hbm_path(step,child,"step.ahbr");FILE *fp=fopen(chain,"wb");HBC_CHECK(fp,"child chain");
        int okay=fprintf(fp,"%s\n",step)>0;if(fclose(fp))okay=0;HBC_CHECK(okay,"child chain written");
        AsmRun run={0};AhbState state={0};HbrReader reader={0};HbmResume resume={0};
        HBC_CHECK(!hbr_restore(child,chain,arena,aux,&run,&state,&resume,&reader,key),"load independently reduced child");
        size_t root=SIZE_MAX;
        for(size_t n=0;n<state.nodes;n++)if(ahb_active(&state,n)){root=n;break;}
        HBC_CHECK(root!=SIZE_MAX,"a retained child root");
        /* An explicit changed UV buffer followed by a pending rigid placement
         * exercises both storage paths without changing the child's metric. */
        for(size_t c=0;c<run.n_charts;c++)if(state.owner[c]==root){
            AsmChart current;HBC_CHECK(!ahb_read_current(geometry,&state,c,&current),"read controlled UV correction");
            for(size_t v=0;v<current.nv;v++){current.placed_uv[2*v]+=16;current.placed_uv[2*v+1]-=32;}
            ahb_chart_replace(&state,c,current.placed_uv);
            AhbMotion motion={0};motion.rigid=1;motion.pose.cosine=0;motion.pose.sine=1;
            motion.pose.target[0]=8;motion.pose.target[1]=24;ahb_chart_move(&state,c,&motion);Arena_free(geometry);
        }
        state.batch_done=0;
        HBC_CHECK(!ahb_test_certified(&state,geometry),"controlled child still independently certifies");Arena_free(geometry);
        hbm_path(pose,child,"compose-pose.ahbr");HBC_CHECK(!hbr_delta_write(pose,&state,&reader,&resume,key),"commit UV patch and lazy pose");
        fp=fopen(chain,"ab");HBC_CHECK(fp,"append child checkpoint");okay=fprintf(fp,"%s\n",pose)>0;if(fclose(fp))okay=0;
        HBC_CHECK(okay && fprintf(list,"%s\t%s\n",child,chain)>0,"complete child chain and manifest");
        roots+=state.roots;merges+=state.merges;attempts+=state.attempts;Arena_free(aux);Arena_free(arena);
    }
    {int okay=fclose(list)==0;list=NULL;HBC_CHECK(okay,"close child manifest");}
    hbm_path(out,partition,"composed");
    HBC_CHECK(!AsmRepair_reference_compose_case(base,children,out),"compose independent child certificates");
    hbm_path(path,out,"compose.ahbr");HBC_CHECK(!hbm_tail(path,before),"composed checkpoint digest");
    HBC_CHECK(!AsmRepair_reference_compose_case(base,children,out) && !hbm_tail(path,after) && !strcmp(before,after),
        "replay preserves committed parent bytes");
    hbm_path(path,out,"compose.json");HBC_CHECK(!remove(path) && !AsmRepair_reference_compose_case(base,children,out),
        "replay recovers missing composition provenance receipt");
    AsmRun parent_run={0};AhbState parent={0};HbrReader parent_reader={0};HbmResume parent_resume={0};
    hbm_path(chain,out,"chain.txt");
    HBC_CHECK(!hbr_restore(base,chain,parent_arena,parent_aux,&parent_run,&parent,&parent_resume,&parent_reader,key) &&
        parent_reader.reads==0 && parent.roots==roots && parent.merges==merges && parent.attempts==attempts,
        "parent restores inherited trees without loading geometry");
    HBC_CHECK(parent_run.n_charts==original->run->n_charts && parent_run.n_rels==original->run->n_rels &&
        parent_run.n_corr==original->run->n_corr && parent_run.n_layers==original->run->n_layers &&
        parent_run.n_layer_hits==original->run->n_layer_hits &&
        !memcmp(parent_run.corr,original->run->corr,parent_run.n_corr*sizeof *parent_run.corr) &&
        !memcmp(parent_run.layers,original->run->layers,parent_run.n_layers*sizeof *parent_run.layers) &&
        !memcmp(parent_run.layer_hits,original->run->layer_hits,parent_run.n_layer_hits*sizeof *parent_run.layer_hits),
        "all parent boundary witnesses and layer observations survive unchanged");
    for(size_t part=0;part<count;part++){
        snprintf(child,sizeof child,"%s/child%zu",partition,part);hbm_path(chain,child,"compose-chain.txt");
        AsmRun run={0};AhbState state={0};HbrReader reader={0};HbmResume resume={0};HbcMap map={0};
        HBC_CHECK(!hbc_map_read(child,base,original,&parent_reader,arena,&map) &&
            !hbr_restore(child,chain,arena,aux,&run,&state,&resume,&reader,key),"reload independent child and provenance");
        for(size_t c=0;c<run.n_charts;c++){
            size_t g=map.chart[c];AsmChart a,b;
            HBC_CHECK(!ahb_read_current(geometry,&state,c,&a) && !ahb_read_current(geometry,&parent,g,&b),"materialize matching child/parent charts");
            HBC_CHECK(a.nv==b.nv && a.nf==b.nf && a.flags==b.flags && b.parent==original->run->charts[g].parent &&
                b.cube==original->run->charts[g].cube,"chart scalars and global ancestry retained");
#define HBC_ARRAY(name,n) HBC_CHECK((a.name!=NULL)==(b.name!=NULL) && (!a.name || !memcmp(a.name,b.name,(n)*sizeof *a.name)),"exact child/parent " #name)
            HBC_ARRAY(xyz,3*a.nv);HBC_ARRAY(faces,3*a.nf);HBC_ARRAY(uv,2*a.nv);HBC_ARRAY(placed_uv,2*a.nv);
            HBC_ARRAY(vid,a.nv);HBC_ARRAY(nrm,3*a.nv);HBC_ARRAY(boundary,a.nv);HBC_ARRAY(repaired,a.nv);
#undef HBC_ARRAY
            Arena_free(geometry);
        }
        Arena_free(aux);Arena_free(arena);
    }
    HBC_CHECK(!ahb_test_certified(&parent,geometry),"composed roots pass independent full-face metric/seam/contact checks");Arena_free(geometry);
    hbm_path(chain,out,"chain.txt");hbm_path(path,out,"independent-check.json");
    HBC_CHECK(!AsmRepair_reference_check_case(base,chain,path),"parent's full negative layer certificate remains valid");
    hbm_path(path,out,"boundary-step.ahbr");
    HBC_CHECK(!AsmRepair_reference_step_case(base,chain,path,30,3,1,2,0),"complete parent can resume boundary work");
    /* A changed child list and corrupt committed outputs must never be treated
     * as a successful retry or silently overwrite the existing parent. */
    hbm_path(path,out,"compose.ahbr");HBC_CHECK(!hbm_test_flip(path,-65),"damage composed manifest");
    int rejected=AsmRepair_reference_compose_case(base,children,out)!=0;
    HBC_CHECK(!hbm_test_flip(path,-65) && rejected,"corrupt composed checkpoint refused without replacement");
    hbm_path(path,out,"compose.ahbr.uv");HBC_CHECK(!hbm_test_flip(path,-65),"damage composed UV patch");
    rejected=AsmRepair_reference_compose_case(base,children,out)!=0;
    HBC_CHECK(!hbm_test_flip(path,-65) && rejected,"corrupt composed UV record refused without replacement");
    hbm_path(path,partition,"bad-children.tsv");FILE *fp=fopen(path,"wb");HBC_CHECK(fp,"bad child list");
    snprintf(child,sizeof child,"%s/child0",partition);hbm_path(chain,child,"empty-chain.txt");
    int okay=fprintf(fp,"%s\t%s\n",child,chain)>0;if(fclose(fp))okay=0;
    HBC_CHECK(okay && AsmRepair_reference_compose_case(base,path,out)!=0,"incomplete or changed children cannot replace committed parent");
    hbm_path(path,out,"compose.ahbr");HBC_CHECK(!hbm_tail(path,after) && !strcmp(before,after),"parent remains byte-identical after all failed retries");
    rc=0;
done:
    if(list)fclose(list);Arena_dispose(&parent_aux);Arena_dispose(&parent_arena);
    Arena_dispose(&geometry);Arena_dispose(&aux);Arena_dispose(&arena);
    fprintf(stderr,"  assembly spatial child composition: %s\n",rc?"FAIL":"passed");return rc;
#undef HBC_CHECK
}
