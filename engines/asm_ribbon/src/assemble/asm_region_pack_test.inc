/* Packing controls protect connectivity through absent source charts, as
 * well as passing deferred joins that are not in the required graph. */
static int anp_ribbon_selftest(void)
{
    int fail=0;
    for(int test=0;test<3;test++){
        Arena_T arena=Arena_new();AsmRun run={0};run.arena=arena;run.continuity_ready=1;run.layer_d_global=test==1?0:10;
        AsmChart ch[3]={{0}};float xyz[3][12],uv[3][8];int32_t tri[]={0,1,2,0,2,3};uint8_t boundary[]={1,1,1,1};
        const double radius[]={300,100,200},height[]={20,10,30};
        for(size_t c=0;c<3;c++){
            ch[c].id=(int32_t)c;ch[c].nv=4;ch[c].nf=2;ch[c].area3d=4*height[c];ch[c].xyz=xyz[c];ch[c].uv=uv[c];
            ch[c].faces=tri;ch[c].boundary=boundary;ch[c].placed=1;ch[c].placement_state=ASM_PLACE_ROOT;
            ch[c].pose_theta=.4*(double)(c+1);ch[c].pose_x=1000*(double)c;
            for(int v=0;v<4;v++){
                double x=v==1 || v==2?2:-2,z=v>=2?height[c]:0;
                xyz[c][3*v]=(float)z;xyz[c][3*v+1]=(float)sqrt(radius[c]*radius[c]-4);xyz[c][3*v+2]=(float)x;
                uv[c][2*v]=(float)x;uv[c][2*v+1]=(float)z;
                for(int d=0;d<3;d++)ch[c].centroid[d]+=xyz[c][3*v+d]/4.0;
            }
        }
        run.charts=ch;run.n_charts=3;double origin[]={0,0,0},direction[]={1,0,0};
        AsmAxis *axis=AsmAxis_line(arena,origin,direction,0,100);
        AsmField *f=AsmField_new_local(arena,&run,NULL,NULL);AnpStats stats;
        if(!f){fail++;Arena_dispose(&arena);continue;}
        double saved[24];memcpy(saved,f->uv,sizeof saved);AsmChart old[3];memcpy(old,ch,sizeof old);
        int kept=anp_pack_layout(&run,f,8,test==2?ves_clock_sec()-1:0,&stats,NULL,1,axis,NULL,NULL,NULL);
        int okay=test?(!kept && !memcmp(saved,f->uv,sizeof saved) && !memcmp(old,ch,sizeof old)):kept;
        if(!test){
            double lo[3]={DBL_MAX,DBL_MAX,DBL_MAX},hi[3]={-DBL_MAX,-DBL_MAX,-DBL_MAX};
            for(size_t c=0;c<3;c++)for(size_t v=0;v<4;v++){
                size_t at=f->vertex_offset[c]+v;lo[c]=fmin(lo[c],f->uv[2*at]);hi[c]=fmax(hi[c],f->uv[2*at]);
                for(size_t w=0;w<v;w++){
                    size_t other=f->vertex_offset[c]+w;
                    double a=hypot(saved[2*at]-saved[2*other],saved[2*at+1]-saved[2*other+1]);
                    double b=hypot(f->uv[2*at]-f->uv[2*other],f->uv[2*at+1]-f->uv[2*other+1]);
                    okay=okay && fabs(a-b)<1e-9;
                }
            }
            /* reading order: from the outer end (radius 300, 200, 100); every region turned the same way, so
             * the rows of all three run one scan-Z way (vertex 3 is vertex 0 raised by the chart's height) */
            double rows[3];
            for(size_t c=0;c<3;c++){
                size_t a=f->vertex_offset[c],b=f->vertex_offset[c]+3;rows[c]=f->uv[2*b+1]-f->uv[2*a+1];
            }
            okay=okay && stats.regions==3 && fabs(stats.width-28)<1e-3 && fabs(stats.height-30)<1e-3 &&
                fabs(lo[0])<1e-9 && fabs(lo[2]-hi[0]-8)<1e-9 && fabs(lo[1]-hi[2]-8)<1e-9 && stats.turned==3 &&
                fabs(fabs(rows[0])-20)<1e-9 && fabs(fabs(rows[1])-10)<1e-9 && fabs(fabs(rows[2])-30)<1e-9 &&
                rows[0]*rows[1]>0 && rows[0]*rows[2]>0;
        }
        fprintf(stderr,"  winding ribbon packing %d: %s, %s\n",test,stats.reason,okay?"ok":"FAIL");
        fail+=!okay;Arena_dispose(&arena);
    }
    {   /* the reading turn: regions whose rows run the majority's scan-Z way (or are unmeasured) turn half round,
         * a minority region keeps its frame, and the turned rows run the other way */
        AnpRegion r[5];memset(r,0,sizeof r);
        const double g[5][2]={{0,10},{0,5},{0,-3},{0,0},{7,0}},cs[5][2]={{1,0},{1,0},{1,0},{1,0},{0,1}};
        for(int i=0;i<5;i++){r[i].gradient[0]=g[i][0];r[i].gradient[1]=g[i][1];r[i].cosine=cs[i][0];r[i].sine=cs[i][1];}
        size_t turned=anp_reading_turn(r,5);
        int okay=turned==4 && r[0].cosine==-1 && anp_rows_z(r)==-10 && anp_rows_z(r+1)==-5 && r[2].cosine==1 &&
                 anp_rows_z(r+2)==-3 && r[3].cosine==-1 && r[4].sine==-1 && anp_rows_z(r+4)==-7;
        r[1].gradient[1]=NAN;
        okay=okay && anp_reading_turn(r,5)==SIZE_MAX;
        fprintf(stderr,"  winding ribbon reading turn: %s\n",okay?"ok":"FAIL");
        fail+=!okay;
    }
    return fail;
}

/* (v22c) the seam rounding bound: a rigid move's rounding on a wide layout is no regression, a real shift is */
static int anp_rounding_selftest(void)
{
    int failures=0;AsmSeamMeasure old={0},next={0};
    old.mass=1000;old.energy=2.37990936;old.pass=1;old.observations=40;
    struct {const char *name;double extent,energy;int pass,invalid,same,required,expect;} cases[]={
        {"32^3 pack: +3e-8 on a 270k layout, required",2.7e5,2.37990936+3e-8,1,0,1,1,0},
        {"the same rise on a unit layout keeps the bare 1e-8 rule",1,2.37990936+3e-8,1,0,1,1,1},
        {"a real shift (+1e-3) on the wide layout",2.7e5,2.37990936+1e-3,1,0,1,1,1},
        {"a pass lost within rounding (a tie at 4 vox)",2.7e5,2.37990936+1e-9,0,0,1,0,0},
        {"a pass lost with the energy up by 1",2.7e5,3.37990936,0,0,1,0,1},
        {"a required seam turning invalid",2.7e5,2.37990936,1,1,1,1,1},
        {"a different-region, not required seam losing its pass is nobody's",2.7e5,9,0,0,0,0,0},
    };
    for(size_t i=0;i<sizeof cases/sizeof *cases;i++){
        next=old;next.energy=cases[i].energy;next.pass=cases[i].pass;next.invalid=(size_t)cases[i].invalid;
        int got=anp_seam_regressed(&old,&next,cases[i].same,cases[i].required,cases[i].extent);
        int okay=got==cases[i].expect;failures+=!okay;
        fprintf(stderr,"  region pack seam rounding %zu (%s): %s (regressed %d, tolerance %.3g)\n",i,cases[i].name,okay?"ok":"FAIL",got,
                anp_seam_tolerance(cases[i].extent,&old));
    }
    return failures;
}

/* (v22d) the witness rounding bound.  A seam whose witnesses extrapolate across sliver trim faces (aff_trim's weights,
 * the inverse of the face times its gap) is moved rigidly by anp_frame and a slot shift onto a ~1.5e7 vox layout, as the
 * winding ribbon of a 42^3 slab is.  Weights in the hundreds stay inside the v22c bound (measured: 0 of 200 moves with
 * weights up to ~3e3), so each seam carries one near-degenerate face (height 1e-5..6e-5 vox, weights ~1e4..3e5): the
 * PHerc0175A slab 01 seam's +6.9e-6 needs about that.  The v22c bound must refuse some of these pure rounding moves, the
 * witness bound none, and no energy change may exceed the witness bound; a vertex moved 1 vox along a moderate witness's
 * residual after the move must still be refused. */
static uint64_t anp_test_rng(uint64_t *s){*s^=*s<<13;*s^=*s>>7;*s^=*s<<17;return *s;}
static double anp_test_unit(uint64_t *s){return (double)(anp_test_rng(s)>>11)*(1.0/9007199254740992.0);}
static int anp_witness_rounding_selftest(void)
{
    enum {NW=24,NV=8*NW,TRIALS=200};
    static AsmWitness wit[NW];static double uv[2*NV],moved[2*NV];
    int failures=0,real_refused=0;size_t refused_v22c=0,refused_v22d=0;double worst=0,worst_weight=0;
    uint64_t seed=0x9E3779B97F4A7C15ull;
    for(int trial=0;trial<=TRIALS;trial++){
        AsmFieldSeam seam;AsmField field;
        memset(wit,0,sizeof wit);memset(&seam,0,sizeof seam);memset(&field,0,sizeof field);
        seam.count=NW;seam.complete=seam.parity=seam.source_run=1;seam.required=1;
        field.seams=&seam;field.n_seams=1;field.witness=wit;field.n_witness=NW;
        const double bx=1.2e7+1e5*anp_test_unit(&seed),by=3.4e6+1e5*anp_test_unit(&seed);
        for(int k=0;k<NW;k++){
            AsmWitness *w=wit+k;w->valid=1;w->weight=.5+anp_test_unit(&seed);
            for(int d=0;d<2;d++){
                /* p0,p1,p2: a sliver trim face (height h); p3: the other side's vertex, across the gap g, off by <= .3 */
                int v0=8*k+4*d;
                double th=6.283185307179586*anp_test_unit(&seed),c=cos(th),s=sin(th);
                double h=k==0 && d==0?1e-5+5e-5*anp_test_unit(&seed):.002+.008*anp_test_unit(&seed),g=1+2*anp_test_unit(&seed);
                double p0[2]={bx+100*anp_test_unit(&seed),by+100*anp_test_unit(&seed)};
                double e1[2]={c,s},e2[2]={.5*c-h*s,.5*s+h*c},gap[2]={-g*s,g*c};
                double det=e1[0]*e2[1]-e1[1]*e2[0];
                double a=(gap[0]*e2[1]-gap[1]*e2[0])/det,b=(e1[0]*gap[1]-e1[1]*gap[0])/det;
                double off[2]={.6*anp_test_unit(&seed)-.3,.6*anp_test_unit(&seed)-.3};
                uv[2*v0]=p0[0];uv[2*v0+1]=p0[1];
                uv[2*(v0+1)]=p0[0]+e1[0];uv[2*(v0+1)+1]=p0[1]+e1[1];
                uv[2*(v0+2)]=p0[0]+e2[0];uv[2*(v0+2)+1]=p0[1]+e2[1];
                uv[2*(v0+3)]=p0[0]+gap[0]+off[0];uv[2*(v0+3)+1]=p0[1]+gap[1]+off[1];
                for(int j=0;j<4;j++)w->vertex[d][j]=v0+j;
                w->coefficient[d][0]=1-a-b;w->coefficient[d][1]=a;w->coefficient[d][2]=b;
                w->coefficient[d][3]=-(w->coefficient[d][0]+w->coefficient[d][1]+w->coefficient[d][2]);
                worst_weight=fmax(worst_weight,fabs(1-a-b)+fabs(a)+fabs(b));
            }
        }
        AnpRegion r;memset(&r,0,sizeof r);
        double th=6.283185307179586*anp_test_unit(&seed);
        r.cosine=cos(th);r.sine=sin(th);r.mirror=(int)(anp_test_rng(&seed)&1);r.origin[0]=bx;r.origin[1]=by;
        const double shift[2]={1.4e7+1e6*anp_test_unit(&seed),2e5*anp_test_unit(&seed)};
        double extent=0;
        for(int v=0;v<NV;v++){
            double p[2];anp_frame(&r,uv+2*v,p);
            moved[2*v]=p[0]+shift[0];moved[2*v+1]=p[1]+shift[1];
            extent=fmax(extent,fmax(fmax(fabs(uv[2*v]),fabs(uv[2*v+1])),fmax(fabs(moved[2*v]),fabs(moved[2*v+1]))));
        }
        if(trial==TRIALS){   /* a real move: witness 1's far vertex (row 0) 1 vox along its residual after the move */
            double res[2];AsmField_residual(wit+1,0,moved,res);double n=hypot(res[0],res[1]);size_t tip=(size_t)wit[1].vertex[0][3];
            if(n>0){moved[2*tip]-=res[0]/n;moved[2*tip+1]-=res[1]/n;}
        }
        AsmSeamMeasure old,next;AsmField_seam(&field,0,uv,&old);AsmField_seam(&field,0,moved,&next);
        double bound=anp_seam_witness_tolerance(&field,0,uv,extent,&old);
        int v22c=anp_seam_regressed(&old,&next,1,1,extent),v22d=v22c && anp_seam_regressed_within(&old,&next,1,1,bound);
        if(trial<TRIALS){
            double ratio=fabs(next.energy-old.energy)/bound;worst=fmax(worst,ratio);
            refused_v22c+=(size_t)v22c;refused_v22d+=(size_t)v22d;
            if(!old.pass || !next.pass || !(ratio<=1))failures++;
        }else real_refused=v22d;
    }
    int okay=!failures && refused_v22c>0 && !refused_v22d && real_refused;
    fprintf(stderr,"  region pack witness rounding (v22d): %d rigid moves at extent ~1.5e7 (weights up to %.0f): v22c refused %zu, "
                   "the witness bound %zu, worst |dE|/bound %.3g; a 1 vox real move refused %d: %s\n",
            TRIALS,worst_weight,refused_v22c,refused_v22d,worst,real_refused,okay?"ok":"FAIL");
    return !okay;
}

static int anp_selftest(void)
{
    enum {N=9,NV=N*N,NF=2*(N-1)*(N-1),NC=5};int failures=anp_ribbon_selftest()+anp_rounding_selftest()+anp_witness_rounding_selftest();
    for(int test=0;test<25;test++){
        Arena_T arena=Arena_new();AsmRun run={0};run.arena=arena;run.continuity_ready=1;
        AsmChart charts[NC]={{0}};AsmRelation rels[3]={{0}};AsmCorr corr[3*N]={{0}};
        float xyz[NC][3*NV],uv[NC][2*NV];int32_t faces[3*NF];uint8_t boundary[NV];
        int align=test>=16 && test<21;double common=test==4 || test==18?1e9:0,sign=test==5 || test==17?-1:1;
        for(int y=0;y<N;y++)for(int x=0;x<N;x++){
            int v=y*N+x;boundary[v]=(uint8_t)(!x || !y || x==N-1 || y==N-1);
            for(int c=0;c<NC;c++){
                xyz[c][3*v]=(float)(10*c+x);xyz[c][3*v+1]=(float)y;xyz[c][3*v+2]=(float)(c==4?20:0);
                if(test==19 && c==4){xyz[c][3*v]=0;xyz[c][3*v+1]=(float)(10*c+x);xyz[c][3*v+2]=(float)(y+20);}
                uv[c][2*v]=(float)x;uv[c][2*v+1]=(float)y;
            }
            if(x+1<N && y+1<N){int32_t tri[]={v,v+1,v+N+1,v,v+N+1,v+N};memcpy(faces+6*(y*(N-1)+x),tri,sizeof tri);}
        }
        if(test==13)for(int v=0;v<NV;v++)uv[4][2*v]*=1.5f;
        if(test==14 || test==20)uv[4][2*(4*N+4)]+=3;
        for(int c=0;c<NC;c++){
            AsmChart *ch=charts+c;ch->id=c;ch->parent=-1;ch->nv=NV;ch->nf=NF;
            ch->xyz=xyz[c];ch->uv=uv[c];ch->faces=faces;ch->boundary=boundary;ch->area3d=64;
            if(sign<0)ch->flags|=ASM_CHART_MIRROR;
            if(test!=15 && (test!=1 || c!=1)){ch->placed=1;ch->placement_state=ASM_PLACE_ROOT;}
            ch->pose_x=common+100+sign*(c==4?0:10*c);ch->pose_y=common+200;
            if(align){double x=ch->pose_x-(common+100);ch->pose_x=common+100+cos(.37)*x;ch->pose_y=common+200+sin(.37)*x;ch->pose_theta=.37;}
        }
        if(test==3)charts[3].pose_x+=1000;
        for(int i=0;i<3;i++){
            AsmRelation *r=rels+i;r->a=i;r->b=i+1;r->continuity=ASM_CONT_SOURCE;
            r->corr_first=i*N;r->corr_count=N;r->n_corr=N;
            if(i==2 && (test==2 || test==3 || test==21 || test>=23))r->flags=ASM_REL_WEAK;
            for(int y=0;y<N;y++){
                AsmCorr *w=corr+i*N+y;w->va=y*N+N-1;w->vb=y*N;w->valid=3;
                w->gap_a[0]=w->gap_b[0]=2;
                w->trim_a=apr_test_trim(charts+i,w->va);w->trim_b=apr_test_trim(charts+i+1,w->vb);
            }
        }
        run.charts=charts;run.n_charts=NC;run.rels=rels;run.n_rels=3;run.corr=corr;run.n_corr=3*N;
        uint8_t member[NC]={1,1,1,1,0};
        AsmField *field=AsmField_new_local(arena,&run,test==11?member:NULL,NULL);
        if(!field){failures++;Arena_dispose(&arena);continue;}
        if(test==9)field->uv[0]=NAN;
        if(test==10 && AsmField_build_contacts(field)){failures++;Arena_dispose(&arena);continue;}
        size_t bytes=2*field->nv*sizeof(double);double *saved=ARENA_ALLOC(arena,bytes?bytes:sizeof(double));
        memcpy(saved,field->uv,bytes);
        AsmChart old_charts[NC];AsmRelation old_rels[3];AsmCorr old_corr[3*N];
        float old_xyz[NC][3*NV],old_uv[NC][2*NV];int32_t old_faces[3*NF];
        memcpy(old_charts,charts,sizeof charts);memcpy(old_rels,rels,sizeof rels);memcpy(old_corr,corr,sizeof corr);
        memcpy(old_xyz,xyz,sizeof xyz);memcpy(old_uv,uv,sizeof uv);memcpy(old_faces,faces,sizeof faces);
        double gap=test==7?0:test==8?NAN:test==12?DBL_MAX:10;
        size_t owners[NC]={0,0,0,3,4};
        if(test==23)owners[3]=NC;
        if(test==24){owners[0]=1;owners[1]=0;}
        AnpStats stats;int kept=anp_pack_layout(&run,field,gap,ves_clock_sec()+(test==6?-1:5),&stats,NULL,align,NULL,test>=21?owners:NULL,NULL,NULL);
        int expect=test<6 || test==13 || (test>=16 && test<20) || test==21;
        int okay=kept==expect && !memcmp(old_rels,rels,sizeof rels) && !memcmp(old_corr,corr,sizeof corr) &&
            !memcmp(old_xyz,xyz,sizeof xyz) && !memcmp(old_uv,uv,sizeof uv) && !memcmp(old_faces,faces,sizeof faces);
        if(expect){
            okay=okay && stats.regions==(size_t)(test==3 || test==21?3:2) && stats.charts==(size_t)(test==1?4:5) &&
                stats.faces==stats.charts*NF && stats.passing_before==stats.passing_after &&
                stats.passing_before==(size_t)(test==1?1:test==3 || test==21?2:3);
            double group_shift[2]={0,0};
            for(int c=0;c<NC;c++){
                AsmChart expected=old_charts[c];size_t first=field->vertex_offset[c];
                if(first!=SIZE_MAX){
                    expected.placed_uv=field->uv+2*first;
                    if(align){
                        size_t start=2*first;double tolerance=test==18?2e-6:1e-9;
                        for(int v=0;v<NV;v++){
                            size_t at=2*(first+(size_t)v);
                            double old=hypot(saved[at]-saved[start],saved[at+1]-saved[start+1]);
                            double next=hypot(field->uv[at]-field->uv[start],field->uv[at+1]-field->uv[start+1]);
                            okay=okay && fabs(old-next)<tolerance;
                            if(test==19 && c==4)for(int d=0;d<2;d++)okay=okay &&
                                fabs((field->uv[at+(size_t)d]-field->uv[start+(size_t)d])-(saved[at+(size_t)d]-saved[start+(size_t)d]))<tolerance;
                        }
                        if(test!=19 || c<4)okay=okay && fabs(field->uv[start+2*(N-1)]-field->uv[start])<tolerance;
                        if(c<4){
                            double old=hypot(saved[start]-saved[0],saved[start+1]-saved[1]);
                            double next=hypot(field->uv[start]-field->uv[0],field->uv[start+1]-field->uv[1]);
                            okay=okay && fabs(old-next)<tolerance;
                        }
                    }else for(int d=0;d<2;d++){
                        double shift=field->uv[2*first+d]-saved[2*first+d];
                        if(!c)group_shift[d]=shift;
                        if(c<3 || (c==3 && test!=3 && test!=21))okay=okay && shift==group_shift[d];
                        for(int v=0;v<NV;v++)okay=okay && field->uv[2*(first+(size_t)v)+d]-saved[2*(first+(size_t)v)+d]==shift;
                    }
                }
                okay=okay && !memcmp(&expected,charts+c,sizeof expected);
            }
            AsmContactStats before={0},after={0};
            AsmContacts *contacts=AsmContacts_new_threads(arena,field->nv,field->faces,field->nf,saved,1e-7,1);
            if(!contacts || AsmContacts_measure(contacts,saved,NULL,NULL,NULL,&before) ||
               AsmContacts_measure(contacts,field->uv,NULL,NULL,NULL,&after))okay=0;
            else okay=okay && before.pairs>0 && after.complete && !after.pairs;
        }else okay=okay && !memcmp(saved,field->uv,bytes) && !memcmp(old_charts,charts,sizeof charts);
        const char *reason=test==6?"deadline":test==9?"nonfinite_uv":test==11?"incomplete_field":
            test==12?"nonfinite_layout":test==14 || test==20?"metric_regression":
            test==22?"required_cross_frame":test>=23?"invalid_ownership":expect?"kept":"invalid_input";
        okay=okay && !strcmp(stats.reason,reason);
        fprintf(stderr,"  native source region packing %d: %s, %zu regions, seams %zu/%zu, %s\n",
            test,stats.reason,stats.regions,stats.passing_before,stats.passing_after,okay?"ok":"FAIL");
        failures+=!okay;Arena_dispose(&arena);
    }
    return failures;
}
