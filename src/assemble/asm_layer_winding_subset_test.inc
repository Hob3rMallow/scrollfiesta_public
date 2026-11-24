/* The external wall determines the duplicate's pitch class. A locally rebuilt
 * certificate would lose that evidence when selecting only charts 0 and 16. */
static int aw_subset_selftest(const AsmRun *whole,const AsmWinding *source)
{
    Arena_T arena=Arena_new();int okay=1;
    uint8_t *keep=ARENA_CALLOC(arena,whole->n_charts,1);keep[0]=keep[16]=1;
    AsmRun part={0};part.arena=arena;size_t *global=NULL;AsmWinding w={0};
    okay=!AsmStore_graph_subset(whole,keep,&part,&global) &&
         !AsmWinding_subset(arena,source,whole,&part,global,&w) &&
         w.n_charts==2 && w.n_rels==1 && w.n_pairs==1 &&
         !memcmp(w.axis,source->axis,sizeof w.axis) && !memcmp(w.e1,source->e1,sizeof w.e1) &&
         !memcmp(w.e2,source->e2,sizeof w.e2) && !memcmp(w.cross,source->cross+16,sizeof *w.cross) &&
         w.pair[0].valid && !w.pair[0].wall && w.pair[0].a==1 && w.pair[0].b==0 &&
         w.pair_first[0]==0 && w.pair_first[1]==1 && w.pair_first[2]==2 &&
         w.pair_list[0]==0 && w.pair_list[1]==0;
    if(okay){
        size_t owner[2]={1,2},charts[2]={0,1},first[3]={0,1,2},list[2]={0,0};
        AsmWindingVerdict v={0};
        okay=!AsmWinding_union(&w,&part,arena,charts,2,owner,1,2,first,list,&v) &&
             v.tested==1 && v.double_surface==1 && !v.fused;
        size_t old=global[1];global[1]=global[0];
        AsmWinding bad={0};okay=okay && AsmWinding_subset(arena,source,whole,&part,global,&bad)==-1;
        global[1]=old;part.n_rels=0;
        okay=okay && AsmWinding_subset(arena,source,whole,&part,global,&bad)==-1;part.n_rels=1;
        int32_t old_vertex=part.corr[0].va;part.corr[0].va++;
        okay=okay && AsmWinding_subset(arena,source,whole,&part,global,&bad)==-1;part.corr[0].va=old_vertex;
    }
    /* A non-identity chart order still carries the same fused-wall verdict. */
    if(okay){
        AsmRun reverse={0};AsmChart charts[2]={whole->charts[8],whole->charts[0]};
        AsmRelation relation=whole->rels[15];relation.a=1;relation.b=0;relation.corr_first=0;
        size_t ids[2]={8,0},owners[2]={2,1},selection[2]={0,1},first[3]={0,1,2},list[2]={0,0};
        reverse.charts=charts;reverse.n_charts=2;reverse.rels=&relation;reverse.n_rels=1;
        reverse.corr=whole->corr+whole->rels[15].corr_first;reverse.n_corr=(size_t)relation.corr_count;
        AsmWinding subset={0};AsmWindingVerdict v={0};
        okay=!AsmWinding_subset(arena,source,whole,&reverse,ids,&subset) &&
             !AsmWinding_union(&subset,&reverse,arena,selection,2,owners,1,2,first,list,&v) &&
             v.tested==1 && v.fused==1 && global[0]==0 && subset.pair[0].wall;
    }
    fprintf(stderr,"  asm_layer_winding subset preserves global pitch and winding: %s\n",okay?"passed":"FAIL");
    Arena_dispose(&arena);return !okay;
}
