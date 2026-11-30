/* Repeated WHOLE proposals must release their seam field on both acceptance
 * and refusal, without invalidating the returned proxy. Padding represents a
 * large run with only two charts participating in this transaction. */
static void agj_test_proxy_digest(VesSha256 *sha,const AgjProxy *p)
{
    VesSha256_update(sha,&p->nv,sizeof p->nv);
    VesSha256_update(sha,&p->nf,sizeof p->nf);
    if(p->nv)VesSha256_update(sha,p->uvn,2*p->nv*sizeof *p->uvn);
    if(p->nf)VesSha256_update(sha,p->faces,3*p->nf*sizeof *p->faces);
    if(p->disp)VesSha256_update(sha,p->disp,2*p->W*p->H*sizeof *p->disp);
}

static int agj_selftest_memory(void)
{
    enum { K=121 };
    int stress=getenv("ASM_JOIN_MEMORY_STRESS")!=NULL,repeat=stress?64:6;
    size_t nc=stress?(size_t)524288:64;
    Arena_T geometry=Arena_new(),work=Arena_new();int fails=0,escaped=0;
    AsmChart *ch=calloc(nc,sizeof *ch);double *q=malloc(12*K*sizeof *q);
    if(!ch || !q){free(ch);free(q);Arena_dispose(&work);Arena_dispose(&geometry);return 1;}
    agj_test_grid(geometry,ch,K,20,0,0,0,1,1,0,0);
    agj_test_grid(geometry,ch+1,K,20,0,120,30*AGJ_PI/180,1,1.12,700,300);
    AsmRelation rel={0};rel.a=0;rel.b=1;rel.corr_first=-1;
    AsmRun run={0};run.arena=geometry;run.charts=ch;run.n_charts=nc;run.rels=&rel;run.n_rels=1;
    double *qa=q,*qb=q+2*K,*scratch=q+4*K;
    for(size_t j=0;j<K;j++){
        memcpy(qa+2*j,ch[0].placed_uv+2*(j*K+K-1),2*sizeof *qa);
        memcpy(qb+2*j,ch[1].placed_uv+2*j*K,2*sizeof *qb);
    }
    AgjMotion motion;double rms=0;size_t ca=0,cb=1;
    if(agj_fit(qa,qb,K,0,&motion,&rms,scratch))fails++;
    char expected[2][65]={{0}},digest[65];double peak=0,before=alf_mem_resident(&peak);
    VesSha256 all;VesSha256_init(&all);
    for(int i=0;i<repeat && !fails;i++){
        int refusing=i%2;
        /* The missing required witness must refuse; an unrelated optional
         * relation still allocates membership scratch but changes no result. */
        rel.continuity=refusing?(ASM_CONT_SOURCE|ASM_CONT_REQUIRED):0;
        Arena_Mark begin=Arena_save(work);
        AgjProxy a={0},b={0};AgjFlex fx;
        int rc=agj_flex_join(work,&run,&ca,1,&cb,1,2,NULL,NULL,qa,qb,K,&motion,&a,&b,&fx,1);
        Arena_Mark end=Arena_save(work);
        escaped+=end.chunk!=begin.chunk || end.avail!=begin.avail;
        if(rc || !!fx.ok==refusing)fails++;
        VesSha256 sha;VesSha256_init(&sha);
        agj_test_proxy_digest(&sha,&a);agj_test_proxy_digest(&sha,&b);
        VesSha256_update(&sha,&fx.ok,sizeof fx.ok);
        VesSha256_update(&sha,&fx.rms,sizeof fx.rms);VesSha256_update(&sha,&fx.p90,sizeof fx.p90);
        VesSha256_update(&sha,fx.verdict,strlen(fx.verdict));VesSha256_hex(&sha,digest);
        if(!expected[refusing][0])memcpy(expected[refusing],digest,sizeof digest);
        else if(strcmp(expected[refusing],digest))fails++;
        VesSha256_update(&all,digest,64);
        agj_proxy_free(&a);agj_proxy_free(&b);
    }
    double after=alf_mem_resident(&peak);VesSha256_hex(&all,digest);
    fprintf(stderr,"[join memory selftest] %d attempts, %zu chart slots: %d escaped scratch scopes, %d result failures; "
                   "RSS %.3f -> %.3f MiB, peak %.3f MiB; geometry %s\n",
            repeat,nc,escaped,fails,before/1048576,after/1048576,peak/1048576,digest);
    free(ch);free(q);Arena_dispose(&work);Arena_dispose(&geometry);
    return fails+(escaped!=0);
}
