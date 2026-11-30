static int qf_test_regularized_affine(void)
{
    Arena_T arena=Arena_new();
    const QuadFieldCell cells[10]={
        {0,0,0,2},{0,2,0,1},{0,3,0,1},{0,2,1,1},{0,3,1,1},
        {1,0,0,2},{1,2,0,1},{1,3,0,1},{1,2,1,1},{1,3,1,1}};
    const QuadFieldRegularization regularization={0,2};
    QuadField_T field=NULL;
    QuadFieldReport report={0};
    int fail=0;
    double worst=0;
    if (QuadField_new(arena,cells,10,1,&field)!=0) { fail++; goto done; }
    for (size_t c=0;c<10;c++) for (int y=0;y<3;y++) for (int x=0;x<3;x++) {
        double u=cells[c].x+cells[c].size*x*.5,v=cells[c].y+cells[c].size*y*.5;
        double chart=cells[c].chart;
        double target[3]={1e6+(1+chart)*u+2*v,2e6-2*u+(1+chart)*v,3e6+7*chart+u-(1+2*chart)*v};
        fail+=QuadField_observe(field,c,u,v,target,1)!=0;
    }
    if (QuadField_solve_regularized(field,NULL,&regularization,&report)!=0) { fail++; goto done; }
    fail+=report.hanging_nodes!=2;
    for (size_t i=0;i<field->nn;i++) {
        double u=field->node[i].x,v=field->node[i].y;
        double chart=field->node[i].chart;
        double expected[3]={1e6+(1+chart)*u+2*v,2e6-2*u+(1+chart)*v,3e6+7*chart+u-(1+2*chart)*v};
        for (int k=0;k<3;k++) worst=fmax(worst,fabs(field->value[3*i+k]-expected[k]));
    }
    fail+=worst>2e-7;
done:
    fprintf(stderr,"[selftest] quad bending affine / hanging / chart identity: worst %.9g, %d failures\n",worst,fail);
    Arena_dispose(&arena);return fail;
}

static int qf_test_regularized_scaling(void)
{
    Arena_T arena=Arena_new();
    const QuadFieldCell cells[4]={{0,0,0,1},{0,1,0,1},{0,0,1,1},{0,1,1,1}};
    QuadField_T field[3]={NULL,NULL,NULL};
    int fail=0;
    double worst=0;
    for (int mode=0;mode<3;mode++) {
        double step=mode==1 ? 3 : 1;
        QuadFieldRegularization regularization={.15,.7*step*step};
        QuadFieldReport report={0};
        if (QuadField_new(arena,cells,4,step,field+mode)!=0) { fail++; goto done; }
        for (size_t c=0;c<4;c++) for (int y=0;y<3;y++) for (int x=0;x<3;x++) {
            double u=cells[c].x+x*.5,v=cells[c].y+y*.5;
            double target[3]={u,v,u*u+v*v+.3*u*v};
            if (mode==2) for (int k=0;k<3;k++) target[k]+=1e6*(k+1);
            fail+=QuadField_observe(field[mode],c,u*step,v*step,target,1)!=0;
        }
        if (QuadField_solve_regularized(field[mode],NULL,&regularization,&report)!=0) { fail++; goto done; }
    }
    for (int mode=1;mode<3;mode++) for (size_t i=0;i<field[0]->nn;i++) for (int k=0;k<3;k++) {
        double value=field[mode]->value[3*i+k]-(mode==2 ? 1e6*(k+1) : 0);
        worst=fmax(worst,fabs(value-field[0]->value[3*i+k]));
    }
    fail+=worst>2e-7;
    {
        QuadField_T crease=NULL;
        QuadFieldReport report={0};
        const QuadFieldRegularization on={0,1};
        fail+=QuadField_new(arena,cells,1,1,&crease)!=0;
        if (crease) {
            fail+=QuadField_set_element(crease,0,1)!=0;
            fail+=QuadField_solve_regularized(crease,NULL,&on,&report)==0;
        }
    }
done:
    fprintf(stderr,"[selftest] quad bending physical scale / translation: worst %.9g, %d failures\n",worst,fail);
    Arena_dispose(&arena);return fail;
}

/* A known connected cylindrical fold with a whole interior observation band
 * removed. Both fits receive identical domain and exact outside observations.
 * Interior truth is used only AFTER the solve. z==0 is a distractor plane
 * through the endpoint chord, for geometric evaluation, not a CT oracle.
 * This control does not infer missing topology or free observation addresses. */
static int qf_test_regularized_fold(FILE *csv)
{
    Arena_T arena=Arena_new();
    QuadFieldCell cells[96]={{0}};
    QuadField_T field[2]={NULL,NULL};
    const double pi=3.14159265358979323846,radius=16/pi;
    double error[2]={0,0},maximum[2]={0,0},center[2]={0,0},attach[2]={0,0};
    size_t measured[2]={0,0};
    int fail=0;
    for (int y=0;y<4;y++) for (int x=0;x<24;x++) cells[24*y+x]=(QuadFieldCell){0,x,y,1};
    if (csv) fprintf(csv,"mode,u,v,observed,z,y,x,true_z,true_y,true_x,error,distractor_distance\n");
    for (int mode=0;mode<2;mode++) {
        QuadFieldRegularization regularization={mode==0 ? 1 : 0,mode==1 ? 1 : 0};
        QuadFieldReport report={0};
        if (QuadField_new(arena,cells,96,1,field+mode)!=0) { fail++; goto done; }
        for (size_t i=0;i<field[mode]->nn;i++) {
            const QfNode *node=field[mode]->node+i;
            if (node->x<=4 || node->x>=20) {
                double theta=(node->x-12)/radius;
                double target[3]={radius*cos(theta),node->y,radius*sin(theta)};
                fail+=QuadField_fix_node(field[mode],i,target)!=0;
            }
        }
        if (QuadField_solve_regularized(field[mode],NULL,&regularization,&report)!=0) { fail++; goto done; }
        fail+=report.samples!=0 || report.fixed_nodes!=50 || report.unknowns!=75;
        for (size_t i=0;i<field[mode]->nn;i++) {
            const QfNode *node=field[mode]->node+i;
            const double *p=field[mode]->value+3*i;
            double theta=(node->x-12)/radius,target[3]={radius*cos(theta),node->y,radius*sin(theta)};
            double sum=0;
            int observed=node->x<=4 || node->x>=20;
            for (int k=0;k<3;k++) sum+=(p[k]-target[k])*(p[k]-target[k]);
            if (observed) attach[mode]=fmax(attach[mode],sqrt(sum));
            else { error[mode]+=sum;maximum[mode]=fmax(maximum[mode],sqrt(sum));measured[mode]++; }
            if (node->x==12 && node->y==2) center[mode]=p[0];
            if (csv) fprintf(csv,"%s,%d,%d,%d,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n",
                mode ? "bending" : "harmonic",node->x,node->y,observed,p[0],p[1],p[2],target[0],target[1],target[2],sqrt(sum),fabs(p[0]));
        }
        error[mode]=sqrt(error[mode]/(double)measured[mode]);
    }
    fail+=attach[0]!=0 || attach[1]!=0;
    fail+=!(error[1]<.5*error[0]) || !(center[1]>3) || fabs(center[0])>1e-7;
done:
    fprintf(stderr,"[selftest] held-out fold: harmonic rms %.9g max %.9g center %.9g; bending rms %.9g max %.9g center %.9g; attach %.9g %.9g; %d failures\n",
        error[0],maximum[0],center[0],error[1],maximum[1],center[1],attach[0],attach[1],fail);
    Arena_dispose(&arena);return fail;
}

static int qf_test_regularization(void)
{
    int fail=qf_test_regularized_affine();
    fail+=qf_test_regularized_scaling();
    fail+=qf_test_regularized_fold(NULL);
    return fail;
}

static int qf_test_regularized_dirichlet_translation(void)
{
    Arena_T arena=Arena_new();
    QuadFieldCell cells[96]={{0}};
    QuadField_T field[2]={NULL,NULL};
    const QuadFieldRegularization regularization={0,1};
    double worst=0;
    int fail=0;
    for (int y=0;y<4;y++) for (int x=0;x<24;x++) cells[24*y+x]=(QuadFieldCell){0,x,y,1};
    for (int mode=0;mode<2;mode++) {
        QuadFieldReport report={0};
        if (QuadField_new(arena,cells,96,1,field+mode)!=0) { fail++;goto done; }
        for (size_t i=0;i<field[mode]->nn;i++) {
            const QfNode *node=field[mode]->node+i;
            if (node->x<=4 || node->x>=20) {
                double target[3]={5*cos((node->x-12)*.2),node->y,5*sin((node->x-12)*.2)};
                for (int k=0;k<3;k++) target[k]+=mode*1e6*(k+1);
                if (QuadField_fix_node(field[mode],i,target)!=0) { fail++;goto done; }
            }
        }
        if (QuadField_solve_regularized(field[mode],NULL,&regularization,&report)!=0) { fail++;goto done; }
    }
    for (size_t i=0;i<field[0]->nn;i++) for (int k=0;k<3;k++)
        worst=fmax(worst,fabs(field[1]->value[3*i+k]-1e6*(k+1)-field[0]->value[3*i+k]));
    fail+=worst>2e-7;
done:
    fprintf(stderr,"[selftest] quad bending exact-boundary translation: worst %.12g, %d failures\n",worst,fail);
    Arena_dispose(&arena);return fail;
}
