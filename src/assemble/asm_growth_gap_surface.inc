/* A gap component is a proposed fine surface, not a missing-data average.
 * The adapter provides actual retained source/growth triangle frames. */
static int alf_growth_continue(const ApgEvidence *ev,const AgGeo *g,AgLayer *P,AgLayer *state,
                               AgLayer *candidate,AgLayer *mark,const size_t *nodes,size_t n,
                               double u0,double v0,double h,double ct_ref,const AlfSurfaceRefs *original,
                               int32_t piece,ApgStats *gst)
{
    if(!n)return 0;
    AlfSurfaceAdapter adapter;int rc=alf_surface_adapter_init(&adapter,g);if(rc)return -1;
    ApgNodes component={0};size_t measured=0,unknown=0,dark=0,unsupported=0,frame_unknown=0;
    int failed=0;
    for(size_t q=0;q<n&&!failed;q++){
        size_t seed=nodes[q];if(ag_u8(mark,seed)!=2 || ag_u8(candidate,seed)!=1)continue;
        component.n=0;ag_set_u8(candidate,seed,2);
        if(apg_nodes_push(&component,seed)){failed=1;break;}
        for(size_t at=0;at<component.n&&!failed;at++){
            size_t adjacent[8];int count=alf_cell_neighbors(g,component.v[at],adjacent);
            for(int k=0;k<count;k++)if(ag_u8(mark,adjacent[k])==2 && ag_u8(candidate,adjacent[k])==1){
                ag_set_u8(candidate,adjacent[k],2);if(apg_nodes_push(&component,adjacent[k])){failed=1;break;}
            }
        }
        if(failed)break;
        size_t m=component.n;uint8_t *previous=malloc(m?m:1),*status=malloc(m?m:1);
        if(!previous||!status){free(previous);free(status);failed=1;break;}
        for(size_t k=0;k<m;k++){previous[k]=ag_u8(state,component.v[k]);ag_set_u8(state,component.v[k],3);}
        int built=alf_surface_adapter_build(&adapter,g,P,state,alf_held_known,component.v,m,h,u0,v0,original);
        AlfSurfaceStats frame={0};
        int continued=built?built:alf_surface_continue(g,P,state,alf_held_known,component.v,m,h,&adapter.refs,&frame);
        if(continued<0)failed=1;
        if(continued){
            frame_unknown+=m;
            for(size_t k=0;k<m;k++)ag_set_u8(mark,component.v[k],0);
        }else{
            AlfSignalSource source={alf_signal_zarr,ev?ev->ct:NULL,ct_ref};AlfSignalStats signal;
            if(alf_signal_fit(g,P,state,alf_held_known,component.v,m,h,&source,status,&signal))failed=1;
            else{
                measured+=signal.measured;unknown+=signal.unknown;dark+=signal.dark;unsupported+=signal.unsupported;
                for(size_t k=0;k<m;k++)if(status[k]!=ALF_SIGNAL_MEASURED)ag_set_u8(mark,component.v[k],0);
            }
        }
        for(size_t k=0;k<m;k++)ag_set_u8(state,component.v[k],previous[k]);
        free(previous);free(status);
    }
    gst->gap_refused+=frame_unknown+unknown+dark+unsupported;
#pragma omp critical(alf_surface_log)
    fprintf(stderr,"[growth gap signal] piece %d: %zu measured, %zu frame unknown, %zu signal unknown, %zu observed dark, %zu unsupported; held material unchanged\n",
        piece,measured,frame_unknown,unknown,dark,unsupported);
    apg_nodes_free(&component);alf_surface_adapter_dispose(&adapter);return failed?-1:0;
}
