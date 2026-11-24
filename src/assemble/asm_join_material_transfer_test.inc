static int agj_selftest_material_transfer(void)
{
    float xyz[9]={0,0,0,20,0,0,0,20,0},local[6]={0,0,20,0,0,20};
    int32_t faces[3]={0,1,2};double before[6]={0,0,20,0,0,20},trial[6];
    AsmChart chart={0};chart.xyz=xyz;chart.uv=local;chart.placed_uv=before;chart.faces=faces;chart.nv=3;chart.nf=1;
    AgjMaterialStats s;int fails=0,fibre_was=agj_join_fibre;
    agj_join_fibre=1;   /* (join_fast_v1) the fibre transaction is measured here, whatever production does */
    memcpy(trial,before,sizeof trial);trial[4]=60;
    memset(&s,0,sizeof s);agj_material_geometry(&chart,before,trial,0,&s);
    fails+=s.metric_worsened!=1 || s.orientation_worsened!=0;
    double old_bad[6]={0,0,60,0,0,60};memcpy(trial,old_bad,sizeof trial);trial[2]=trial[5]=80;
    memset(&s,0,sizeof s);agj_material_geometry(&chart,old_bad,trial,0,&s);fails+=s.metric_worsened!=1;
    trial[2]=trial[5]=50;memset(&s,0,sizeof s);agj_material_geometry(&chart,old_bad,trial,0,&s);
    fails+=s.metric_worsened!=0 || s.metric_bad_after!=1;
    memcpy(trial,before,sizeof trial);trial[5]=-20;
    memset(&s,0,sizeof s);agj_material_geometry(&chart,before,trial,0,&s);fails+=s.orientation_worsened==0;
    memset(&s,0,sizeof s);agj_material_geometry(&chart,before,trial,1,&s);fails+=s.orientation_worsened!=0;
    /* The shared transaction retains a second group's actual pre-join axes.
     * Transporting its baseline by the trial rotation would hide this error. */
    AsmRun run={0};run.charts=&chart;run.n_charts=1;
    AftSample samples[4];for(int k=0;k<4;k++)samples[k]=(AftSample){255,128,128,1};
    AgjMaterialChart member={0};member.id=0;member.side=1;member.fibre=(AftChart){&chart,NULL,samples};
    AgjMaterialTransfer material={&run,1,1,&member};size_t offset=0;
    AgjContactTransfer contact={0};contact.before=before;contact.trial=trial;contact.offset=&offset;contact.n_charts=1;
    const double c=sqrt(.5);
    for(int v=0;v<3;v++){trial[2*v]=c*(before[2*v]-before[2*v+1]);trial[2*v+1]=c*(before[2*v]+before[2*v+1]);}
    fails+=!agj_material_check(&material,&contact,0,&s) || !s.fibre_regressed || !s.fibre_measured;
    for(int v=0;v<3;v++){trial[2*v]=before[2*v]+91;trial[2*v+1]=before[2*v+1]-27;}
    fails+=agj_material_check(&material,&contact,0,&s)!=0 || !s.fibre_measured;
    for(int k=0;k<4;k++)samples[k].available=0;
    for(int v=0;v<3;v++){trial[2*v]=c*(before[2*v]-before[2*v+1]);trial[2*v+1]=c*(before[2*v]+before[2*v+1]);}
    fails+=agj_material_check(&material,&contact,0,&s)!=0 || s.fibre_measured || s.fibre_unknown!=4;
    trial[0]=NAN;fails+=!agj_material_check(&material,&contact,0,&s) || !s.invalid_trial || s.fibre_measured;
    agj_join_fibre=fibre_was;
    fprintf(stderr,"  Fine generated metric and fixed-gauge fibre transactions: %d failures\n",fails);
    return fails;
}
