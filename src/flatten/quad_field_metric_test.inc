static int qf_test_metric_affine(void)
{
    Arena_T arena=Arena_new();
    const QuadFieldCell cells[10]={
        {0,0,0,2},{0,2,0,1},{0,3,0,1},{0,2,1,1},{0,3,1,1},
        {1,0,0,2},{1,2,0,1},{1,3,0,1},{1,2,1,1},{1,3,1,1}};
    const QuadFieldRegularization regularization={0,1};
    const QuadFieldMetricOptions options={1,1e-10,30,100};
    double worst=0;
    int fail=0;
    for (int variant=0;variant<2;variant++) {
        QuadField_T field=NULL;
        QuadFieldMetricSample samples[40]={{0}};
        QuadFieldMetricReport report={0};
        double step=variant ? 3 : 1;
        if (QuadField_new(arena,cells,10,step,&field)!=0) { fail++;goto done; }
        for (size_t c=0;c<10;c++) {
            double chart=cells[c].chart;
            double uvec[3]={1+chart,-2,1},vvec[3]={2,1+chart,-(1+2*chart)},gram[3]={0};
            for (int k=0;k<3;k++) {
                gram[0]+=uvec[k]*uvec[k]/(step*step);
                gram[1]+=uvec[k]*vvec[k]/(step*step);
                gram[2]+=vvec[k]*vvec[k]/(step*step);
            }
            for (int y=0;y<3;y++) for (int x=0;x<3;x++) {
                double u=cells[c].x+cells[c].size*x*.5,v=cells[c].y+cells[c].size*y*.5;
                double target[3]={1e6+(1+chart)*u+2*v,2e6-2*u+(1+chart)*v,3e6+7*chart+u-(1+2*chart)*v};
                fail+=QuadField_observe(field,c,u*step,v*step,target,1)!=0;
            }
            for (int q=0;q<4;q++) {
                QuadFieldMetricSample *s=samples+4*c+q;
                s->cell=c;s->u=(cells[c].x+cells[c].size*(.25+.5*(q%2)))*step;
                s->v=(cells[c].y+cells[c].size*(.25+.5*(q/2)))*step;
                memcpy(s->gram,gram,sizeof gram);s->weight=cells[c].size*cells[c].size*.25;
            }
        }
        if (QuadField_solve_metric(field,&regularization,samples,40,&options,&report)!=0) { fail++;goto done; }
        fail+=report.linear.hanging_nodes!=2 || !report.converged;
        for (size_t i=0;i<field->nn;i++) {
            double u=field->node[i].x,v=field->node[i].y,chart=field->node[i].chart;
            double expected[3]={1e6+(1+chart)*u+2*v,2e6-2*u+(1+chart)*v,3e6+7*chart+u-(1+2*chart)*v};
            for (int k=0;k<3;k++) worst=fmax(worst,fabs(field->value[3*i+k]-expected[k]));
        }
    }
    {
        QuadField_T invalid=NULL;
        QuadFieldMetricSample sample={0,.5,.5,{1,2,1},1};
        QuadFieldMetricReport report={0};
        fail+=QuadField_new(arena,cells,1,1,&invalid)!=0;
        if (invalid) {
            fail+=QuadField_solve_metric(invalid,&regularization,&sample,1,&options,&report)!=-1;
            fail+=invalid->solved;
            sample.gram[1]=0;sample.u=3;
            fail+=QuadField_solve_metric(invalid,&regularization,&sample,1,&options,&report)!=-1;
            fail+=invalid->solved;
        }
    }
    {
        const QuadFieldCell separate[2]={{0,0,0,1},{1,0,0,1}};
        const QuadFieldRegularization smoothing={1,0};
        QuadField_T incomplete=NULL;
        QuadFieldMetricSample *estimated=NULL;
        size_t count=0,known=0;
        fail+=QuadField_new(arena,separate,2,1,&incomplete)!=0;
        if (incomplete) {
            for (size_t i=0;i<incomplete->nn;i++) if (!incomplete->node[i].chart) {
                double xyz[3]={incomplete->node[i].x,incomplete->node[i].y,0};
                fail+=QuadField_fix_node(incomplete,i,xyz)!=0;
            }
            fail+=QuadField_estimate_metric(arena,incomplete,&smoothing,&estimated,&count,&known)!=-1;
            fail+=estimated!=NULL || count!=0 || known!=0;
        }
    }
    fail+=worst>2e-7;
done:
    fprintf(stderr,"[selftest] quad metric affine / units / hanging / chart identity: worst %.12g, %d failures\n",worst,fail);
    Arena_dispose(&arena);return fail;
}

static int qf_test_metric_fold(FILE *csv)
{
    Arena_T arena=Arena_new();
    QuadFieldCell cells[96]={{0}};
    QuadField_T fields[3]={NULL,NULL,NULL};
    const QuadFieldRegularization regularization={0,1};
    const QuadFieldMetricOptions options={1,1e-9,45,500};
    const double pi=3.14159265358979323846,radius=16/pi;
    double rms[3]={0},maximum[3]={0},attach[3]={0},worst_translation=0;
    int fail=0;
    /* The metric comes from the known outside edge (u=0 to u=1), which is
     * available to every fit. No withheld position enters this reference. */
    double ax=radius*cos(-12/radius),az=radius*sin(-12/radius);
    double bx=radius*cos(-11/radius),bz=radius*sin(-11/radius);
    double guu=(bx-ax)*(bx-ax)+(bz-az)*(bz-az);
    for (int y=0;y<4;y++) for (int x=0;x<24;x++) {
        size_t c=(size_t)(24*y+x);cells[c]=(QuadFieldCell){0,x,y,1};
    }
    if (csv) fprintf(csv,"mode,u,v,observed,z,y,x,true_z,true_y,true_x,error\n");
    for (int mode=0;mode<3;mode++) {
        QuadField_T f=NULL;
        QuadFieldReport linear={0};
        QuadFieldMetricReport report={0};
        size_t held=0;
        if (QuadField_new(arena,cells,96,1,&f)!=0) { fail++;goto done; }
        fields[mode]=f;
        for (size_t i=0;i<f->nn;i++) {
            const QfNode *n=f->node+i;
            if (n->x<=4 || n->x>=20) {
                double theta=(n->x-12)/radius,p[3]={radius*cos(theta),n->y,radius*sin(theta)};
                for (int k=0;k<3;k++) if (mode==2) p[k]+=1e6*(k+1);
                fail+=QuadField_fix_node(f,i,p)!=0;
            }
        }
        if (!mode) {
            if (QuadField_solve_regularized(f,NULL,&regularization,&linear)!=0) { fail++;goto done; }
        } else {
            const QuadFieldRegularization smoothing={1,0};
            QuadFieldMetricSample *estimated=NULL;
            size_t count=0,known=0;
            if (QuadField_estimate_metric(arena,f,&smoothing,&estimated,&count,&known)!=0) { fail++;goto done; }
            if (mode==1) {
                QuadFieldMetricSample *second=NULL;
                size_t second_count=0,second_known=0;
                /* Unobserved coordinates must not leak into the inferred
                 * metric, including if the caller has filled a prior draft. */
                for (size_t i=0;i<3*f->nn;i++) f->value[i]=(i%2 ? -1 : 1)*1e30;
                if (QuadField_estimate_metric(arena,f,&smoothing,&second,&second_count,&second_known)!=0) { fail++;goto done; }
                fail+=second_count!=count || second_known!=known;
                if (second_count==count) for (size_t i=0;i<count;i++)
                    fail+=memcmp(second[i].gram,estimated[i].gram,3*sizeof(double))!=0;
            }
            fail+=count!=384 || known!=32;
            for (size_t i=0;i<count;i++) {
                fail+=fabs(estimated[i].gram[0]-guu)>1e-7 || fabs(estimated[i].gram[1])>1e-7 ||
                    fabs(estimated[i].gram[2]-1)>1e-7;
            }
            int status=QuadField_solve_metric(f,&regularization,estimated,count,&options,&report);
            fprintf(stderr,"[selftest] quad metric fold solve %d: status %d, iterations %zu, energy %.12g -> %.12g, metric deviation %.9g\n",
                mode,status,report.iterations,report.initial_energy,report.final_energy,report.maximum_metric_deviation);
            if (status!=0) { fail++;goto done; }
            fail+=!(report.final_energy<report.initial_energy) || report.linear.fixed_nodes!=50;
        }
        for (size_t i=0;i<f->nn;i++) {
            const QfNode *n=f->node+i;
            double theta=(n->x-12)/radius,truth[3]={radius*cos(theta),n->y,radius*sin(theta)};
            double p[3]={0},square=0;
            int observed=n->x<=4 || n->x>=20;
            for (int k=0;k<3;k++) {
                p[k]=f->value[3*i+k]-(mode==2 ? 1e6*(k+1) : 0);
                square+=(p[k]-truth[k])*(p[k]-truth[k]);
                if (mode==2) worst_translation=fmax(worst_translation,fabs(p[k]-fields[1]->value[3*i+k]));
            }
            if (observed) attach[mode]=fmax(attach[mode],sqrt(square));
            else { held++;rms[mode]+=square;maximum[mode]=fmax(maximum[mode],sqrt(square)); }
            if (csv && mode<2) fprintf(csv,"%s,%d,%d,%d,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n",
                mode ? "metric" : "bending",n->x,n->y,observed,p[0],p[1],p[2],truth[0],truth[1],truth[2],sqrt(square));
        }
        rms[mode]=sqrt(rms[mode]/(double)held);
    }
    fail+=!(rms[1]<.8*rms[0]) || attach[0]>1e-8 || attach[1]>1e-8 || attach[2]>1e-8;
    fail+=worst_translation>2e-6;
    {
        QuadField_T limited=NULL;
        QuadFieldMetricOptions bounded=options;
        QuadFieldMetricSample *estimated=NULL;
        QuadFieldMetricReport report={0};
        const QuadFieldRegularization smoothing={1,0};
        size_t count=0,known=0;
        bounded.maximum_iterations=1;
        if (QuadField_new(arena,cells,96,1,&limited)!=0) { fail++;goto done; }
        for (size_t i=0;i<limited->nn;i++) if (limited->node[i].x<=4 || limited->node[i].x>=20)
            fail+=QuadField_fix_node(limited,i,fields[0]->value+3*i)!=0;
        if (QuadField_estimate_metric(arena,limited,&smoothing,&estimated,&count,&known)!=0) { fail++;goto done; }
        fail+=QuadField_solve_metric(limited,&regularization,estimated,count,&bounded,&report)!=1;
        fail+=report.converged || report.iterations!=1 || !limited->solved;
        for (size_t i=0;i<limited->nn;i++) if (limited->node[i].x<=4 || limited->node[i].x>=20)
            fail+=memcmp(limited->value+3*i,fields[0]->value+3*i,3*sizeof(double))!=0;
    }
done:
    fprintf(stderr,"[selftest] quad metric held-out fold: rms %.9g -> %.9g, maximum %.9g -> %.9g, translation %.12g; %d failures\n",
        rms[0],rms[1],maximum[0],maximum[1],worst_translation,fail);
    Arena_dispose(&arena);return fail;
}
