/* Exercise the real growth commit against a foreign provisional plane, then
 * round-trip its continuation record. A count without coordinates used to
 * make the first checkpoint after absorption fail. */
static int agc_absorption_selftest(const ApgEvidence *ev)
{
    enum { K=41 };int bad=0;size_t absorbed=0;
    Arena_T arena=Arena_new();AgGeo g;ag_geo_init(&g,K,K);
    ApgHash hash={0},local={0};AgLayer P={0},state={0},owner={0};
    ApgStats st={0};AgtTargetIn in={0};AgtState target={0},restored={0};
    AgcState saved={0},loaded={0};AsmRun run={0};AsmChart chart={0};uint8_t *blob=NULL;
    int32_t piece_of=0,owner_map=0;size_t group=0,root_chart=0;
    AgjMotion motion={0};AgjPackRow pack={0};uint32_t gver=0;
    const uint8_t zero=0;const int32_t minus1=-1;const float zero3[3]={0};
    target.in=restored.in=&in;target.hook.root=0;target.hook.absorb_prov=1;
    target.n_pieces=1;target.piece_active=calloc(1,1);target.gactive=calloc(1,1);
    if(!target.piece_active || !target.gactive){bad=1;goto done;}
    target.hook.sim.a=target.hook.sim.scale=1;st.target=&target.hook;
    if(ag_layer_init(&P,&g,3*sizeof(float),zero3,NULL) ||
       ag_layer_init(&state,&g,1,&zero,NULL) ||
       ag_layer_init(&owner,&g,sizeof(int32_t),&minus1,NULL) ||
       apg_hash_init(&hash,K*K,ASM_GROW_HASH_CELL) ||
       apg_hash_init(&local,K*K,ASM_GROW_HASH_CELL)){bad=1;goto done;}
    for(int y=0;y<K;y++)for(int x=0;x<K;x++){
        const float p[3]={40,(float)(20+y),(float)(20+x)};
        if(apg_hash_add(&hash,p,x,y,1)){bad=1;goto done;}
        hash.grown[hash.n-1]=1;
        if(x>=16 && x<=24 && y>=16 && y<=24){
            size_t k=ag_at(&g,(size_t)x,(size_t)y);
            memcpy(ag_p3w(&P,k),p,sizeof p);ag_set_u8(&state,k,1);ag_set_i32(&owner,k,0);
        }
    }
    if(apg_piece(arena,ev,&hash,&local,0,&g,0,0,1,&P,&state,&owner,&st,NULL,NULL,NULL)){
        bad=1;goto done;
    }
    absorbed=target.hook.n_abs;
    if(!absorbed || !target.hook.absorbed || target.hook.cap_abs<absorbed){bad=1;goto done;}
    for(size_t k=0;k<absorbed;k++){
        int found=0;
        for(size_t j=0;j<local.n && !found;j++)
            found=!memcmp(target.hook.absorbed+3*k,local.xyz+3*j,3*sizeof(float));
        if(!found){bad=1;goto done;}
    }
    run.charts=&chart;run.n_charts=1;
    saved.h.loop=1;saved.h.phase=AGC_GROWTH;saved.h.target_present=1;
    saved.h.n_source=saved.h.n_pieces=1;
    saved.piece_of=&piece_of;saved.owner_map=&owner_map;saved.group=&group;saved.root_chart=&root_chart;
    saved.motion=&motion;saved.rows=&pack;saved.gver=&gver;
    saved.h.n_records=alf_n_piece_recs;saved.target=&target;
    AgcIo io={0};agc_payload(&io,&run,&saved);
    if(io.bad || !(blob=malloc(io.at))){bad=1;goto done;}
    size_t bytes=io.at;io=(AgcIo){blob,0,bytes,1,0};agc_payload(&io,&run,&saved);
    if(io.bad || io.at!=bytes){bad=1;goto done;}
    loaded.h=saved.h;loaded.target=&restored;io=(AgcIo){blob,0,bytes,2,0};
    agc_payload(&io,&run,&loaded);
    if(io.bad || io.at!=bytes || restored.hook.n_abs!=absorbed ||
       restored.hook.cap_abs!=absorbed || !restored.hook.absorbed ||
       memcmp(target.hook.absorbed,restored.hook.absorbed,3*absorbed*sizeof(float))){bad=1;goto done;}
    /* A resumed run appends after the restored allocation, preserving its prefix. */
    const float next[3]={40,62,62};
    if(agt_absorbed_push(&restored.hook,next) || restored.hook.n_abs!=absorbed+1 ||
       memcmp(restored.hook.absorbed,target.hook.absorbed,3*absorbed*sizeof(float)) ||
       memcmp(restored.hook.absorbed+3*absorbed,next,sizeof next))bad=1;
done:
    fprintf(stderr,"[checkpoint selftest] real provisional absorption: %zu nodes, coordinates preserved and restart append: %s\n",
        absorbed,bad?"FAIL":"ok");
    free(blob);free(loaded.surf);free(loaded.memo.row);free(loaded.fronts.f);
    free(loaded.piece_of);free(loaded.owner_map);free(loaded.group);free(loaded.root_chart);
    free(loaded.motion);free(loaded.rows);free(loaded.gver);
    agt_state_free(&restored);agt_state_free(&target);
    ag_layer_free(&P);ag_layer_free(&state);ag_layer_free(&owner);
    apg_hash_free(&hash);apg_hash_free(&local);Arena_dispose(&arena);return bad;
}
