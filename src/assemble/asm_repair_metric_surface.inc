/* A bounded proposal from the CURRENT close-up fitter/flattening, lifted onto
 * every original vertex. It never replaces the original metric or topology.
 * A useful, still-imperfect metric can seed the fine solver; only its ordinary
 * complete metric/seam/contact certificate can terminate refinement early.
 * OFF by default until real-data trials justify changing production ordering. */
static int amb_surface_seed_legacy(AsmField *f,const AsmRepairOpts *opts,double deadline)
{
    enum { MAX_FACES=200000, MAX_VERTICES=200000, MAX_OBS=524288, MAX_GRID=32768 };
    if(f->run->n_charts!=1 || f->charts!=1 || !f->nv || f->nv>MAX_VERTICES ||
       !f->nf || f->nf>MAX_FACES || ves_clock_sec()>=deadline || apr_expired(opts))return 0;
    double lo[2]={DBL_MAX,DBL_MAX},hi[2]={-DBL_MAX,-DBL_MAX};
    for(size_t v=0;v<f->nv;v++)for(int d=0;d<2;d++){
        double x=f->uv[2*v+d];if(!isfinite(x))return 0;lo[d]=fmin(lo[d],x);hi[d]=fmax(hi[d],x);
    }
    /* Shift before the float observation raster; keep the seed's coordinate
     * origin independent of a distant parent placement. Pad the boundary so
     * the coarse cells can reach the original boundary vertices. */
    double width=hi[0]-lo[0]+24,height=hi[1]-lo[1]+24;
    if(!(width>24 && height>24) || !isfinite(width*height) ||
       width>MAX_GRID || height>MAX_GRID || (ceil(width/2)+1)*(ceil(height/2)+1)>MAX_GRID)return 0;
    size_t estimate=apr_workspace_estimate(f->nv,f->nf,f->n_witness,1);
    apr_bytes_add(&estimate,f->nv,4*sizeof(double));
    apr_bytes_add(&estimate,MAX_OBS,32);
    apr_bytes_add(&estimate,MAX_GRID,256);
    if(!apr_workspace_check(opts,estimate))return 0;
    double *frame=malloc(2*f->nv*sizeof *frame),*saved=malloc(2*f->nv*sizeof *saved),*flat=NULL;
    CloseupObs obs={0};CloseupGrid grid={0};int kept=0;
    if(!frame || !saved)goto done;
    memcpy(saved,f->uv,2*f->nv*sizeof *saved);
    for(size_t v=0;v<f->nv;v++)for(int d=0;d<2;d++)frame[2*v+d]=saved[2*v+d]-lo[d];
    /* Raster allocations must be bounded BEFORE CloseupObs_add_faces. This
     * upper bound counts every pixel in each triangle's integer bounding box,
     * including duplicated/overlapping observations and boundary tolerance. */
    double raster=0;
    for(size_t t=0;t<f->nf;t++){
        const int32_t *tri=f->faces+3*t;double a[2]={DBL_MAX,DBL_MAX},b[2]={-DBL_MAX,-DBL_MAX};
        for(int k=0;k<3;k++)for(int d=0;d<2;d++){
            double x=frame[2*(size_t)tri[k]+d];a[d]=fmin(a[d],x);b[d]=fmax(b[d],x);
        }
        double nx=fmax(0,floor(b[0]-.5+1e-9)-ceil(a[0]-.5-1e-9)+1);
        double ny=fmax(0,floor(b[1]-.5+1e-9)-ceil(a[1]-.5-1e-9)+1);
        raster+=nx*ny;
        if(raster>MAX_OBS)goto done;
    }
    CloseupObsGate gate;CloseupObsGate_default(&gate);size_t used=0,gated=0;
    if(CloseupObs_add_faces(&obs,f->xyz,frame,f->faces,f->nf,NULL,NULL,&gate,&used,&gated) ||
       !obs.n || obs.n>MAX_OBS || ves_clock_sec()>=deadline || apr_expired(opts))goto done;
    if(CloseupGrid_alloc(&grid,-12,width-12,-12,height-12,2))goto done;
    if(grid.ni*grid.nj>MAX_GRID)goto done;
    CloseupFitOpts fit;CloseupFitOpts_default(&fit);fit.fill_px=8;
    CloseupFitStats fs={0};CloseupFlatStats fl={0};
    if(CloseupSurface_fit(&grid,&obs,&fit,&fs) || ves_clock_sec()>=deadline || apr_expired(opts))goto done;
    flat=malloc(2*grid.ni*grid.nj*sizeof *flat);if(!flat)goto done;
    if(CloseupSurface_flatten(&grid,8,60,1e-7,flat,&fl) || ves_clock_sec()>=deadline || apr_expired(opts))goto done;
    /* No nearest-node extrapolation: four finite fitted corners are required
     * for every original vertex. Filled pixels propose coordinates only. */
    for(size_t v=0;v<f->nv;v++){
        double x=(frame[2*v]-grid.u0)/grid.h,y=(frame[2*v+1]-grid.v0)/grid.h;
        if(!(x>=0 && y>=0 && x<grid.ni-1 && y<grid.nj-1))goto restore;
        size_t i=(size_t)floor(x),j=(size_t)floor(y),a=j*grid.ni+i;
        size_t nodes[4]={a,a+1,a+grid.ni,a+grid.ni+1};double u=x-i,w=y-j;
        double weights[4]={(1-u)*(1-w),u*(1-w),(1-u)*w,u*w};
        for(int d=0;d<2;d++){
            double value=0;
            for(int k=0;k<4;k++){
                if(!grid.state[nodes[k]] || !isfinite(flat[2*nodes[k]+d]))goto restore;
                value+=weights[k]*flat[2*nodes[k]+d];
            }
            f->uv[2*v+d]=value+lo[d];
        }
    }
    AmrMetric before=amr_metric(f,0,saved),after=amr_metric(f,0,f->uv);
    if(after.invalid || after.bad>before.bad || after.within10+1e-10*after.area<before.within10 ||
       (after.bad==before.bad && after.within10<=before.within10+1e-10*after.area) || !amb_cuts_pass(f))goto restore;
    for(size_t s=0;s<f->n_seams;s++)if(f->seams[s].required){
        AsmSeamMeasure m;AsmField_seam(f,s,f->uv,&m);if(!m.pass)goto restore;
    }
    if(ves_clock_sec()>=deadline || apr_expired(opts) || (!f->contacts && AsmField_build_contacts(f)))goto restore;
    AsmContactStats contact={0};
    if(AsmContacts_measure(f->contacts,f->uv,NULL,NULL,NULL,&contact) || !contact.complete || contact.pairs ||
       ves_clock_sec()>=deadline || apr_expired(opts) || !apr_workspace_check(opts,0))goto restore;
    kept=amr_qualified(&after)?2:1;goto done;
restore:
    memcpy(f->uv,saved,2*f->nv*sizeof *saved);
done:
    free(frame);free(saved);free(flat);CloseupGrid_free(&grid);CloseupObs_free(&obs);return kept;
}

static int amb_surface_seed(AsmField *f,const AsmRepairOpts *opts,double deadline)
{
    (void)f;(void)opts;(void)deadline;
    fprintf(stderr,"[assembly coarse intrinsic] legacy non-SLIM proposal disabled; prior map retained\n");
    return 0;
}
