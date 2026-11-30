typedef struct AlfSignalFixture { int mode; double centre; } AlfSignalFixture;
static int alf_signal_fixture_sample(void *context,const double p[3],double *value)
{
    AlfSignalFixture *f=context;
    if(f->mode==1 || (f->mode==4 && p[0]>1.5 && p[0]<2.5))return 0;
    *value=f->mode==2?0:f->mode==3?160:fabs(p[2]-f->centre)<=2?160:40;
    return 1;
}

static int alf_signal_selftest(void)
{
    enum{W=5,H=5,N=W*H,U=9};int fails=0;
    float xyz[3*N],before[3*N];uint8_t state[N],saved[N],status[U],held[256]={0};size_t nodes[U];
    AgGeo g;AgLayer P,S;ag_geo_flat(&g,W,H);held[1]=1;
    ag_layer_flat(&P,&g,xyz,3*sizeof(float));ag_layer_flat(&S,&g,state,1);
    for(int mode=0;mode<6;mode++){
        size_t n=0;
        for(size_t j=0;j<H;j++)for(size_t i=0;i<W;i++){
            size_t k=j*W+i;xyz[3*k]=(float)(i*(mode==5?10:1));xyz[3*k+1]=(float)j;xyz[3*k+2]=0;
            state[k]=(i&&j&&i+1<W&&j+1<H)?3:1;if(state[k]==3)nodes[n++]=k;
        }
        memcpy(before,xyz,sizeof xyz);memcpy(saved,state,sizeof state);
        AlfSignalFixture fixture={mode,.75};AlfSignalSource source={alf_signal_fixture_sample,&fixture,160};AlfSignalStats st;
        int bad=alf_signal_fit(&g,&P,&S,held,nodes,n,1,&source,status,&st)!=0 || memcmp(state,saved,sizeof state);
        for(size_t k=0;k<N;k++)if(state[k]==1)bad|=memcmp(xyz+3*k,before+3*k,3*sizeof(float))!=0;
        if(mode==0){
            bad|=st.measured!=U||st.max_residual>ASM_GROW_FIT_TOL||st.max_shift<.5;
            for(size_t q=0;q<U;q++)bad|=fabs(xyz[3*nodes[q]+2]-.75)>1e-6;
        }else if(mode==1)bad|=st.unknown!=U||st.dark||st.measured||memcmp(xyz,before,sizeof xyz);
        else if(mode==2)bad|=st.dark!=U||st.unknown||st.measured||memcmp(xyz,before,sizeof xyz);
        else if(mode==3)bad|=st.unsupported!=U||st.measured||memcmp(xyz,before,sizeof xyz);
        else if(mode==4)bad|=st.unknown!=3||st.measured!=6||st.dark;
        else bad|=st.geometry_refused!=U||st.measured||memcmp(xyz,before,sizeof xyz);
        if(bad){fprintf(stderr,"  surface signal control %d FAIL (measured %zu, unknown %zu, dark %zu, unsupported %zu, geometry %zu)\n",
            mode,st.measured,st.unknown,st.dark,st.unsupported,st.geometry_refused);fails++;}
    }
    {
        /* Two four-connected holes can be diagonal corners of one emitted
         * cell. Separate checks miss both; the shared cell transaction must
         * catch their mutually incompatible measured displacement. */
        AgGeo small;AgLayer Q,T;ag_geo_flat(&small,2,2);
        float p[]={0,0,0,1,0,0,0,1,0,1,1,0},trial[]={0,0,3,1,1,-3};
        uint8_t s[]={3,1,1,3},ok[]={ALF_SIGNAL_MEASURED,ALF_SIGNAL_MEASURED};
        size_t unk[]={0,3},sorted[]={0,0,3,1},one[]={0,0},two[]={3,0},neighbors[8];
        ag_layer_flat(&Q,&small,p,3*sizeof(float));ag_layer_flat(&T,&small,s,1);
        int old_a=alf_signal_geometry(&small,&Q,&T,held,unk,1,one,trial,ok,1);
        int old_b=alf_signal_geometry(&small,&Q,&T,held,unk+1,1,two,trial+3,ok,1);
        int together=alf_signal_geometry(&small,&Q,&T,held,unk,2,sorted,trial,ok,1),found=0;
        int count=alf_cell_neighbors(&small,0,neighbors);for(int k=0;k<count;k++)found|=neighbors[k]==3;
        int bad=old_a||old_b||!together||!found;fails+=bad;
        fprintf(stderr,"  diagonal birth domains: separate checks miss, shared exact cell refuses: %s\n",bad?"FAIL":"ok");
    }
    fprintf(stderr,"  surface signal: observed sheet fit, missing/dark distinction, ambiguous band, partial support, strict birth metric and immutable DATA: %s\n",fails?"FAIL":"ok");
    return fails;
}
